"""Unit tests for the read-only course_workspace doctor diagnostic CLI."""

import json

import pytest

from course_workspace import CourseWorkspace
from course_workspace.__main__ import main as cli_main
from course_workspace.doctor import FAIL, OK, WARN, format_report, inspect_workspace
from course_workspace.snapshot import sha256_file


@pytest.fixture()
def home(tmp_path, monkeypatch):
    root = tmp_path / "courses"
    monkeypatch.setenv("MICROLEARNING_HOME", str(root))
    monkeypatch.delenv("MOODLE_COURSE_ID", raising=False)
    monkeypatch.delenv("MICROLEARNING_SITE", raising=False)
    return root


def _make_healthy_workspace(course_id=13, site="local"):
    ws = CourseWorkspace.of(course_id, site=site)
    for folder in (ws.data, ws.learner_model, ws.recommendations, ws.kt):
        folder.mkdir(parents=True, exist_ok=True)
    (ws.data / "collection_manifest.json").write_text(
        json.dumps({"course_id": course_id, "collected_at": 1700000000}),
        encoding="utf-8",
    )
    (ws.data / "learner_roster.csv").write_text(
        "learner_id,course_id,enrol_start_unix,enrol_end_unix,is_simulated\n"
        "7,13,0,0,0\n"
        "8,13,0,0,1\n",
        encoding="utf-8",
    )
    (ws.data / "question_answer_mapping_report.csv").write_text(
        "status,total_scored_question_attempts,mapped_question_attempts,"
        "unmapped_question_attempts,mapping_version\n"
        "complete,10,10,0,map-v1\n",
        encoding="utf-8",
    )
    build_manifest = ws.learner_model / "build_manifest.json"
    build_manifest.write_text(
        json.dumps({
            "learner_count": 2,
            "source_population": "mixed",
            "mapping": {"version": "map-v1"},
        }),
        encoding="utf-8",
    )
    (ws.recommendations / "recommendation_manifest.json").write_text(
        json.dumps({
            "recommender_version": "1.6.0",
            "configuration": {"prerequisite_relation": "same_dimension_earlier_unit"},
            "summary": {"learners": 2},
            "inputs": {"build_manifest": {"sha256": sha256_file(build_manifest)}},
        }),
        encoding="utf-8",
    )
    return ws


def _checks_by_name(report):
    return {c["name"]: c for c in report["checks"]}


def test_healthy_cold_start_workspace_passes(home):
    ws = _make_healthy_workspace()
    report = inspect_workspace(ws)
    assert report["ok"] is True
    assert report["summary"][FAIL] == 0
    assert report["summary"][WARN] == 0
    checks = _checks_by_name(report)
    assert checks["active_model"]["status"] == OK
    assert "cold-start" in checks["active_model"]["detail"]
    assert checks["learner_roster"]["status"] == OK
    assert "moodle_collector=1" in checks["learner_roster"]["detail"]
    assert "simulated=1" in checks["learner_roster"]["detail"]
    assert "Summary:" in format_report(report)


def test_missing_workspace_exits_nonzero(home, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["doctor", "--course", "99"])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "fail" in out
    assert "not found" in out


def test_fitted_bkt_with_missing_params_file_fails(home):
    ws = _make_healthy_workspace()
    ws.knowledge.mkdir(parents=True, exist_ok=True)
    ws.active_model_file.write_text(
        json.dumps({
            "phase": 2,
            "estimator": "bkt_fitted",
            "training_population": "simulated",
            "mapping_version": "map-v1",
            "bkt_parameters_file": "artifacts/bkt_fitted.json",
        }),
        encoding="utf-8",
    )
    report = inspect_workspace(ws)
    assert report["ok"] is False
    checks = _checks_by_name(report)
    assert checks["active_model"]["status"] == OK
    assert checks["model_artifacts"]["status"] == FAIL
    assert "bkt_parameters_file" in checks["model_artifacts"]["detail"]


def test_phase3_missing_selected_model_fails(home):
    ws = _make_healthy_workspace()
    ws.knowledge.mkdir(parents=True, exist_ok=True)
    ws.active_model_file.write_text(
        json.dumps({
            "phase": 3,
            "estimator": "akt",
            "training_population": "moodle_collector",
            "mapping_version": "map-v1",
            "deep_model": {"checkpoint": "artifacts/akt/model.ckpt"},
        }),
        encoding="utf-8",
    )
    report = inspect_workspace(ws)
    assert report["ok"] is False
    assert _checks_by_name(report)["model_artifacts"]["status"] == FAIL
    assert "selected_model.json" in _checks_by_name(report)["model_artifacts"]["detail"]


def test_stale_mapping_version_and_population_mismatch_warn(home):
    ws = _make_healthy_workspace()
    ws.knowledge.mkdir(parents=True, exist_ok=True)
    (ws.kt / "artifacts").mkdir(parents=True, exist_ok=True)
    (ws.kt / "artifacts" / "bkt_fitted.json").write_text("{}", encoding="utf-8")
    # Roster has only real learners now, while model was trained on simulated + old map.
    (ws.data / "learner_roster.csv").write_text(
        "learner_id,course_id,enrol_start_unix,enrol_end_unix,is_simulated\n7,13,0,0,0\n",
        encoding="utf-8",
    )
    ws.active_model_file.write_text(
        json.dumps({
            "phase": 2,
            "estimator": "bkt_fitted",
            "training_population": "simulated",
            "mapping_version": "old-map-v0",
            "bkt_parameters_file": "artifacts/bkt_fitted.json",
        }),
        encoding="utf-8",
    )
    report = inspect_workspace(ws)
    assert report["ok"] is True
    active = _checks_by_name(report)["active_model"]
    assert active["status"] == WARN
    assert "stale mapping_version=old-map-v0" in active["detail"]
    assert "training_population=simulated not present in roster" in active["detail"]


def test_corrupt_json_manifests_fail(home):
    ws = _make_healthy_workspace()
    ws.knowledge.mkdir(parents=True, exist_ok=True)
    (ws.data / "collection_manifest.json").write_text("{bad json", encoding="utf-8")
    ws.active_model_file.write_text("[]", encoding="utf-8")
    (ws.learner_model / "build_manifest.json").write_text("{oops", encoding="utf-8")
    (ws.recommendations / "recommendation_manifest.json").write_text("{nope", encoding="utf-8")
    report = inspect_workspace(ws)
    assert report["ok"] is False
    checks = _checks_by_name(report)
    for name in (
        "collection_manifest",
        "active_model",
        "learner_model_manifest",
        "recommendation_manifest",
    ):
        assert checks[name]["status"] == FAIL, name


def test_offline_only_warns_and_json_cli_works(home, capsys):
    ws = _make_healthy_workspace()
    (ws.data / "collection_manifest.json").write_text(
        json.dumps({"course_id": 13, "offline_only": True}),
        encoding="utf-8",
    )
    cli_main(["doctor", "--course", "13", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    col = _checks_by_name(payload)["collection_manifest"]
    assert col["status"] == WARN
    assert "offline_only=true" in col["detail"]
    assert "None" not in col["detail"]


def test_worker_state_is_read_only_and_reports_last_error(home):
    ws = _make_healthy_workspace()
    ws.worker.mkdir(parents=True, exist_ok=True)
    lock_file = ws.worker / "lock"
    lock_file.write_text("", encoding="utf-8")
    (ws.worker / "state.json").write_text(
        json.dumps({
            "last_refresh": {"completed_at": "2026-12-01T10:00:00Z"},
            "last_error": {"at": "2026-12-01T11:00:00Z", "error": "boom\ntrace"},
        }),
        encoding="utf-8",
    )
    before_mtime = lock_file.stat().st_mtime_ns
    report = inspect_workspace(ws)
    worker = _checks_by_name(report)["worker"]
    assert worker["status"] == WARN
    assert "lock=present" in worker["detail"]
    assert "last_refresh=2026-12-01T10:00:00Z" in worker["detail"]
    assert "last_error=boom" in worker["detail"]
    assert lock_file.stat().st_mtime_ns == before_mtime
