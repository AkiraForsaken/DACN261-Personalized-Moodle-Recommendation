"""The engine service (api/): auth, events, refresh and full runs, bundles, JSON reads.

Real collector-format data and real model stages (subprocess), a fake collector,
no Moodle: Moodle's side is downloading the zip and importing it.
"""

import io
import json
import sys
import threading
import time
import zipfile

import pandas as pd
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.app import create_app  # noqa: E402
from api.jobs import KIND_REFRESH, JobManager, default_run_job  # noqa: E402
from api.settings import Settings  # noqa: E402
from course_workspace import CourseWorkspace  # noqa: E402
from tests.course_fixture import COURSE_ID, write_course_export  # noqa: E402

TOKEN = "t" * 24
HEADERS = {"X-API-Token": TOKEN}


def fake_collect(course_id, site, output_dir, learners):
    write_course_export(output_dir, learners=learners)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    CourseWorkspace.of(COURSE_ID).base.mkdir(parents=True)
    manager = JobManager(run_job=default_run_job(collect=fake_collect, python=sys.executable))
    app = create_app(Settings(api_token=TOKEN, wait_seconds=120), manager)
    return TestClient(app)


def _unzip(content):
    archive = zipfile.ZipFile(io.BytesIO(content))
    return {name: archive.read(name) for name in archive.namelist()}


def test_every_route_but_health_needs_the_token(client):
    # Liveness for anyone; which courses the engine serves only with the token.
    assert "courses" not in client.get("/health").json()
    assert client.get("/health", headers=HEADERS).json()["courses"] == [COURSE_ID]
    for method, path in [
        ("post", f"/v1/courses/{COURSE_ID}/runs"),
        ("post", f"/v1/courses/{COURSE_ID}/learners/8/refresh"),
        ("get", f"/v1/courses/{COURSE_ID}/cohort"),
        ("get", "/v1/jobs/abc"),
    ]:
        assert getattr(client, method)(path).status_code == 401
        assert getattr(client, method)(path, headers={"X-API-Token": "wrong" * 5}).status_code == 401
    assert client.get("/docs").status_code == 404


def test_short_tokens_are_refused(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "short")
    with pytest.raises(RuntimeError, match="at least"):
        Settings.from_env()


def test_full_run_then_refresh_give_bundles_moodle_can_import(client):
    run = client.post(f"/v1/courses/{COURSE_ID}/runs?wait=1", headers=HEADERS)
    assert run.status_code == 200, run.text
    snapshot = run.json()["result"]["bundle"]
    assert snapshot["kind"] == "snapshot" and snapshot["rows"]["profiles.csv"] == 5

    files = _unzip(client.get(f"/v1/courses/{COURSE_ID}/bundles/{snapshot['bundle_id']}.zip",
                              headers=HEADERS).content)
    manifest = json.loads(files["manifest.json"])
    assert manifest["kind"] == "snapshot" and set(manifest["files"]) <= set(files)

    refresh = client.post(f"/v1/courses/{COURSE_ID}/learners/8/refresh?wait=1", headers=HEADERS)
    assert refresh.status_code == 200, refresh.text
    update = refresh.json()["result"]["bundle"]
    assert update["kind"] == "learner_update" and update["learners"] == [8]
    files = _unzip(client.get(f"/v1/courses/{COURSE_ID}/bundles/{update['bundle_id']}.zip",
                              headers=HEADERS).content)
    assert set(pd.read_csv(io.BytesIO(files["profiles.csv"]))["userid"]) == {8}

    # The learner's JSON comes from the refresh, the cohort from the full run.
    profile = client.get(f"/v1/courses/{COURSE_ID}/learners/8/profile", headers=HEADERS).json()
    assert profile["source"] == "refresh" and profile["kcs"]
    recs = client.get(f"/v1/courses/{COURSE_ID}/learners/8/recommendations", headers=HEADERS).json()
    assert recs["queue"][0]["rank"] == 1 and all(r["trigger_cmid"] for r in recs["failure_branches"])
    assert client.get(f"/v1/courses/{COURSE_ID}/cohort", headers=HEADERS).json()["learners"] == 5


def test_delete_course_workspace_removes_folder(client):
    assert COURSE_ID in client.get("/health", headers=HEADERS).json()["courses"]
    resp = client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS)
    assert resp.status_code == 200 and resp.json() == {"deleted": True, "course_id": COURSE_ID}
    assert COURSE_ID not in client.get("/health", headers=HEADERS).json()["courses"]
    assert client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS).status_code == 404


def test_delete_course_workspace_returns_409_while_job_active(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    space = CourseWorkspace.of(COURSE_ID)
    space.base.mkdir(parents=True)
    release, started = threading.Event(), threading.Event()

    def run_job(workspace, job):
        started.set()
        release.wait(10)
        return {"learners": sorted(job.learners)}

    manager = JobManager(run_job=run_job)
    client = TestClient(create_app(Settings(api_token=TOKEN), manager))
    submitted = client.post(f"/v1/courses/{COURSE_ID}/learners/8/refresh", headers=HEADERS)
    assert submitted.status_code == 202
    assert started.wait(5)
    try:
        resp = client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS)
        assert resp.status_code == 409
        assert space.base.is_dir()
    finally:
        release.set()
        deadline = time.time() + 5
        while manager.active() and time.time() < deadline:
            time.sleep(0.02)
    deleted = client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS)
    assert deleted.status_code == 200 and not space.base.exists()


def test_a_replaced_or_unknown_bundle_is_gone(client):
    response = client.get(f"/v1/courses/{COURSE_ID}/bundles/{'0' * 20}.zip", headers=HEADERS)
    assert response.status_code == 410
    assert client.get(f"/v1/courses/{COURSE_ID}/bundles/x.zip", headers=HEADERS).status_code == 422


def test_unknown_course_and_event_type_are_refused(client):
    assert client.post("/v1/courses/999/learners/8/refresh", headers=HEADERS).status_code == 404
    assert client.get("/v1/courses/999/cohort", headers=HEADERS).status_code == 404
    bad = client.post(f"/v1/courses/{COURSE_ID}/events", headers=HEADERS,
                      json={"userid": 8, "type": "clicked"})
    assert bad.status_code == 422


def test_events_for_several_learners_join_one_queued_refresh(tmp_path, monkeypatch):
    """While a job runs, new requests wait in one batched job (the worker's behaviour)."""
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    CourseWorkspace.of(COURSE_ID).base.mkdir(parents=True)
    release, started, runs = threading.Event(), threading.Event(), []

    def run_job(workspace, job):
        runs.append(sorted(job.learners))
        started.set()
        release.wait(10)
        return {"learners": sorted(job.learners)}

    manager = JobManager(run_job=run_job)
    client = TestClient(create_app(Settings(api_token=TOKEN), manager))
    post = lambda user, kind: client.post(f"/v1/courses/{COURSE_ID}/events", headers=HEADERS,
                                          json={"userid": user, "type": kind}).json()
    first = post(7, "new_learner")
    assert started.wait(10)  # the first job is running
    second, third = post(8, "list_done"), post(11, "quiz_failed")
    assert second["job_id"] == third["job_id"] != first["job_id"]
    assert third["learners"] == [8, 11]
    release.set()
    job = manager.job(third["job_id"])
    assert job.finished.wait(10) and job.state == "done"
    assert runs == [[7], [8, 11]]
    assert job.reasons == {8: "list_done", 11: "quiz_failed"} and job.kind == KIND_REFRESH


def test_a_failing_job_is_reported_not_swallowed(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    CourseWorkspace.of(COURSE_ID).base.mkdir(parents=True)

    def run_job(workspace, job):
        raise RuntimeError("collector cannot reach the database")

    client = TestClient(create_app(Settings(api_token=TOKEN), JobManager(run_job=run_job)))
    response = client.post(f"/v1/courses/{COURSE_ID}/learners/8/refresh?wait=1", headers=HEADERS)
    assert response.status_code == 502
    assert "cannot reach the database" in response.json()["detail"]["error"]


def test_dashboard_routes_need_the_token(client):
    for method, path in [
        ("get", "/v1/jobs"),
        ("get", f"/v1/courses/{COURSE_ID}/status"),
        ("post", f"/v1/courses/{COURSE_ID}/train"),
    ]:
        assert getattr(client, method)(path).status_code == 401


def test_status_reports_readiness_and_the_recorded_decision(client):
    write_course_export(CourseWorkspace.of(COURSE_ID).data)
    status = client.get(f"/v1/courses/{COURSE_ID}/status", headers=HEADERS).json()
    assert status["course_id"] == COURSE_ID
    assert status["training_population"] in status["readiness_by_population"]
    assert status["active_model"]["phase"] == 1  # nothing trained yet
    assert status["active_model"]["gate"] is None
    assert status["pending_refresh"] == []


def test_status_without_collected_data_is_unavailable(client):
    assert client.get(f"/v1/courses/{COURSE_ID}/status", headers=HEADERS).status_code == 503


def test_training_is_refused_when_the_course_is_not_ready(client):
    write_course_export(CourseWorkspace.of(COURSE_ID).data)
    response = client.post(f"/v1/courses/{COURSE_ID}/train", headers=HEADERS)
    assert response.status_code == 409
    assert response.json()["detail"]["unmet"]


def test_training_runs_as_a_job_and_is_listed(tmp_path, monkeypatch):
    """A ready course trains in its own job; the job list shows it, newest first."""
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    CourseWorkspace.of(COURSE_ID).base.mkdir(parents=True)
    import api.app as app_module

    ready = {"ready": True, "unmet": []}
    monkeypatch.setattr(app_module, "_course_status", lambda space: {
        "training_population": "simulated", "readiness_by_population": {"simulated": ready}})
    seen = []

    def run_job(workspace, job):
        seen.append((job.kind, job.options))
        return {"phase": 2}

    client = TestClient(create_app(Settings(api_token=TOKEN), JobManager(run_job=run_job)))
    job = client.post(f"/v1/courses/{COURSE_ID}/train?wait=1", headers=HEADERS).json()
    assert job["state"] == "done" and job["kind"] == "train"
    assert seen == [("train", {"population": "simulated"})]
    assert client.post(f"/v1/courses/{COURSE_ID}/train?population=moodle_collector",
                       headers=HEADERS).status_code == 422
    listed = client.get(f"/v1/jobs?course_id={COURSE_ID}", headers=HEADERS).json()
    assert [entry["job_id"] for entry in listed["jobs"]] == [job["job_id"]]


def test_status_names_the_training_population_not_the_data_mix(client):
    """A mixed course trained on its simulated learners reports 'simulated'."""
    space = CourseWorkspace.of(COURSE_ID)
    write_course_export(space.data)
    space.active_model_file.parent.mkdir(parents=True, exist_ok=True)
    space.active_model_file.write_text(json.dumps({
        "phase": 2, "estimator": "bkt", "cohort": "mixed", "training_population": "simulated",
        "gate": {"deep": {"auc": 0.6}, "bkt": {"auc": 0.6}, "n_targets": 10}}))
    status = client.get(f"/v1/courses/{COURSE_ID}/status", headers=HEADERS).json()
    assert status["active_model"]["population"] == "simulated"


def test_the_first_run_of_a_new_course_is_accepted(client):
    """A course without a workspace yet: its first full run creates it (no 404)."""
    response = client.post("/v1/courses/999/runs", headers=HEADERS)
    assert response.status_code in (200, 202, 502)
    assert response.status_code != 404


def test_status_tolerates_corrupt_or_incomplete_build_manifest(client):
    space = CourseWorkspace.of(COURSE_ID)
    write_course_export(space.data)
    space.learner_model.mkdir(parents=True, exist_ok=True)
    manifest = space.learner_model / "build_manifest.json"
    for payload in ("{ truncated", "[]", json.dumps({"other": 1})):
        manifest.write_text(payload, encoding="utf-8")
        response = client.get(f"/v1/courses/{COURSE_ID}/status", headers=HEADERS)
        assert response.status_code == 200, response.text
        assert response.json()["last_full_run"] is None
    manifest.write_text(json.dumps({"generated_at": "2026-12-27T00:00:00+00:00"}), encoding="utf-8")
    assert client.get(f"/v1/courses/{COURSE_ID}/status", headers=HEADERS).json()["last_full_run"] == (
        "2026-12-27T00:00:00+00:00"
    )


def test_slow_train_does_not_block_refresh_on_same_course(tmp_path, monkeypatch):
    """KIND_TRAIN runs without holding course_lock, so refreshes keep completing."""
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    CourseWorkspace.of(COURSE_ID).base.mkdir(parents=True)
    import api.app as app_module

    ready = {"ready": True, "unmet": []}
    monkeypatch.setattr(app_module, "_course_status", lambda space: {
        "training_population": "simulated", "readiness_by_population": {"simulated": ready}})

    train_started = threading.Event()
    train_release = threading.Event()

    def run_job(workspace, job):
        if job.kind == "train":
            train_started.set()
            assert train_release.wait(10), "train was never released"
            return {"phase": 2}
        return {"learners": sorted(job.learners)}

    manager = JobManager(run_job=run_job)
    client = TestClient(create_app(Settings(api_token=TOKEN, wait_seconds=5), manager))

    train_resp = client.post(f"/v1/courses/{COURSE_ID}/train", headers=HEADERS)
    assert train_resp.status_code == 202
    train_job_id = train_resp.json()["job_id"]
    assert train_started.wait(5)

    # Refresh completes immediately even while training is still running.
    refresh_resp = client.post(f"/v1/courses/{COURSE_ID}/learners/8/refresh?wait=1", headers=HEADERS)
    assert refresh_resp.status_code == 200, refresh_resp.text
    assert refresh_resp.json()["result"] == {"learners": [8]}

    # Active jobs still reports the running training job, and DELETE returns 409.
    assert any(j["job_id"] == train_job_id for j in manager.active())
    assert client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS).status_code == 409

    train_release.set()
    assert manager.job(train_job_id).finished.wait(5)
    assert manager.job(train_job_id).state == "done"
    assert not manager.active()


def test_concurrent_train_requests_coalesce_and_serialize(tmp_path, monkeypatch):
    """Same-option train joins the active job; different-option train waits its turn."""
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    CourseWorkspace.of(COURSE_ID).base.mkdir(parents=True)
    import api.app as app_module

    ready = {"ready": True, "unmet": []}
    monkeypatch.setattr(app_module, "_course_status", lambda space: {
        "training_population": "simulated",
        "readiness_by_population": {"simulated": ready, "real": ready},
    })

    first_started = threading.Event()
    first_release = threading.Event()
    state_lock = threading.Lock()
    active_trains = 0
    max_concurrent = 0
    order = []

    def run_job(workspace, job):
        nonlocal active_trains, max_concurrent
        pop = job.options["population"]
        with state_lock:
            active_trains += 1
            max_concurrent = max(max_concurrent, active_trains)
            order.append(pop)
        try:
            if pop == "simulated":
                first_started.set()
                assert first_release.wait(10)
            return {"population": pop}
        finally:
            with state_lock:
                active_trains -= 1

    manager = JobManager(run_job=run_job)
    client = TestClient(create_app(Settings(api_token=TOKEN, wait_seconds=5), manager))

    t1 = client.post(f"/v1/courses/{COURSE_ID}/train?population=simulated", headers=HEADERS).json()
    assert first_started.wait(5)
    # Identical options while running: returns the same job id.
    t1_dup = client.post(f"/v1/courses/{COURSE_ID}/train?population=simulated", headers=HEADERS).json()
    assert t1_dup["job_id"] == t1["job_id"]

    # Different options: queued behind the active training job (never runs concurrently).
    t2 = client.post(f"/v1/courses/{COURSE_ID}/train?population=real", headers=HEADERS).json()
    assert t2["job_id"] != t1["job_id"]
    assert t2["state"] == "queued"

    first_release.set()
    assert manager.job(t1["job_id"]).finished.wait(5)
    assert manager.job(t2["job_id"]).finished.wait(5)
    assert max_concurrent == 1
    assert order == ["simulated", "real"]


def test_delete_course_workspace_respects_external_lock_and_stops_runner(tmp_path, monkeypatch):
    from moodle_sync.worker import course_lock

    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    space = CourseWorkspace.of(COURSE_ID)
    space.base.mkdir(parents=True)
    manager = JobManager(run_job=lambda ws, job: {"ok": True})
    client = TestClient(create_app(Settings(api_token=TOKEN, wait_seconds=5), manager))

    # Start a runner by running a quick job.
    assert client.post(f"/v1/courses/{COURSE_ID}/learners/8/refresh?wait=1", headers=HEADERS).status_code == 200
    runner = manager.runner(COURSE_ID)
    assert runner._thread.is_alive()

    # External worker holds course_lock -> DELETE returns 409 and leaves folder/runner intact.
    with course_lock(space):
        assert client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS).status_code == 409
    assert space.base.is_dir()

    # Once unlocked and idle -> DELETE removes folder and cleanly stops the runner thread.
    resp = client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS)
    assert resp.status_code == 200
    assert not space.base.exists()
    assert not runner._thread.is_alive()
    assert COURSE_ID not in manager._runners


def test_submissions_return_409_while_course_is_being_deleted(tmp_path, monkeypatch):
    """No train/event/refresh/run sneaks in between begin_delete and rmtree finishing."""
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    space = CourseWorkspace.of(COURSE_ID)
    space.base.mkdir(parents=True)
    import api.app as app_module

    ready = {"ready": True, "unmet": []}
    monkeypatch.setattr(app_module, "_course_status", lambda ws: {
        "training_population": "simulated", "readiness_by_population": {"simulated": ready}})

    manager = JobManager(run_job=lambda ws, job: {"ok": True})
    client = TestClient(create_app(Settings(api_token=TOKEN, wait_seconds=5), manager))

    assert manager.begin_delete(COURSE_ID) is True
    try:
        # A second concurrent delete is also rejected with 409.
        assert client.delete(f"/v1/courses/{COURSE_ID}", headers=HEADERS).status_code == 409
        for path, kwargs in [
            (f"/v1/courses/{COURSE_ID}/train", {}),
            (f"/v1/courses/{COURSE_ID}/events", {"json": {"userid": 8, "type": "manual"}}),
            (f"/v1/courses/{COURSE_ID}/learners/8/refresh", {}),
            (f"/v1/courses/{COURSE_ID}/runs", {}),
        ]:
            resp = client.post(path, headers=HEADERS, **kwargs)
            assert resp.status_code == 409, f"{path} returned {resp.status_code}: {resp.text}"
    finally:
        manager.end_delete(COURSE_ID)

    # Once deletion ends (e.g. after WorkerBusy), submissions succeed again.
    ok = client.post(f"/v1/courses/{COURSE_ID}/learners/8/refresh?wait=1", headers=HEADERS)
    assert ok.status_code == 200
