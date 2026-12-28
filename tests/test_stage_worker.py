"""Persistent warm stage worker: protocol, stdout isolation, recovery, timeouts, parity."""

import io
import json
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from course_workspace import CourseWorkspace
from moodle_sync import refresh as refresh_module
from moodle_sync.bundle import KIND_LEARNER_UPDATE, KIND_SNAPSHOT
from moodle_sync.refresh import close_warm_clients, run_stages
from moodle_sync.stage_worker import WarmStageClient, serve_stage_requests
from tests.course_fixture import COURSE_ID, write_course_export

GENERATED = "2026-12-27T00:00:00+00:00"


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    return CourseWorkspace.of(COURSE_ID)


def _script_command(tmp_path, code):
    script = tmp_path / "fake_worker.py"
    script.write_text(textwrap.dedent(code), encoding="utf-8")
    return [sys.executable, "-u", str(script)]


def test_serve_stage_requests_isolates_stdout_and_keeps_serving(workspace, capsys):
    calls = []

    def fake_runner(layout, ws, kind, generated_at=None):
        calls.append((ws.course_id, Path(layout.base), kind, generated_at))
        print("stray stdout noise from stage")
        if kind == "boom":
            raise ValueError("bad stage input")
        return {"kind": kind, "files": {"profiles.csv": {"rows": 1}}}

    requests = "\n".join([
        json.dumps({"course_id": COURSE_ID, "site": workspace.site, "run_dir": str(workspace.base),
                    "kind": KIND_SNAPSHOT, "generated_at": GENERATED}),
        "",
        json.dumps({"course_id": COURSE_ID, "site": workspace.site, "kind": "boom"}),
        "{not json",
        json.dumps({"course_id": COURSE_ID, "site": workspace.site, "kind": KIND_LEARNER_UPDATE}),
    ]) + "\n"
    out = io.StringIO()
    serve_stage_requests(stdin=io.StringIO(requests), stdout=out, runner=fake_runner)

    lines = [json.loads(line) for line in out.getvalue().strip().splitlines()]
    assert len(lines) == 4
    assert lines[0] == {"ok": True, "manifest": {"kind": KIND_SNAPSHOT, "files": {"profiles.csv": {"rows": 1}}}}
    assert lines[1]["ok"] is False and "ValueError: bad stage input" in lines[1]["error"]
    assert lines[2]["ok"] is False and "JSONDecodeError" in lines[2]["error"]
    assert lines[3]["ok"] is True and lines[3]["manifest"]["kind"] == KIND_LEARNER_UPDATE
    assert len(calls) == 3
    captured = capsys.readouterr()
    assert "stray stdout noise from stage" in captured.err
    assert captured.out == ""


def test_client_reuses_worker_process_and_closes_cleanly(workspace, tmp_path):
    command = _script_command(tmp_path, """
        import json, os, sys
        for line in sys.stdin:
            req = json.loads(line)
            sys.stderr.write("diagnostic noise\\n")
            sys.stderr.flush()
            sys.stdout.write(json.dumps({"ok": True, "manifest": {"pid": os.getpid(), "kind": req["kind"]}}) + "\\n")
            sys.stdout.flush()
    """)
    client = WarmStageClient(command=command, timeout=10, register_atexit=False)
    try:
        first = client.run(workspace, workspace.base, KIND_SNAPSHOT)
        second = client.run(workspace, workspace.base, KIND_LEARNER_UPDATE)
        assert first["pid"] == second["pid"] == client.pid
        assert second["kind"] == KIND_LEARNER_UPDATE
    finally:
        client.close()
        client.close()  # idempotent
    assert client.closed and client.pid is None
    with pytest.raises(RuntimeError, match="closed"):
        client.run(workspace, workspace.base, KIND_SNAPSHOT)


def test_client_propagates_stage_errors_without_killing_worker(workspace, tmp_path):
    command = _script_command(tmp_path, """
        import json, os, sys
        for line in sys.stdin:
            req = json.loads(line)
            if req["kind"] == "bad":
                resp = {"ok": False, "error": "RuntimeError: exploded"}
            else:
                resp = {"ok": True, "manifest": {"pid": os.getpid()}}
            sys.stdout.write(json.dumps(resp) + "\\n")
            sys.stdout.flush()
    """)
    client = WarmStageClient(command=command, timeout=10, register_atexit=False)
    try:
        ok1 = client.run(workspace, workspace.base, KIND_SNAPSHOT)
        with pytest.raises(RuntimeError, match="exploded"):
            client.run(workspace, workspace.base, "bad")
        ok2 = client.run(workspace, workspace.base, KIND_SNAPSHOT)
        assert ok1["pid"] == ok2["pid"]
    finally:
        client.close()


def test_client_respawns_once_after_crash(workspace, tmp_path):
    flag = tmp_path / "crashed_once"
    command = _script_command(tmp_path, f"""
        import json, os, pathlib, sys
        flag = pathlib.Path({str(flag)!r})
        for line in sys.stdin:
            req = json.loads(line)
            if not flag.exists():
                flag.write_text("yes")
                sys.stderr.write("fatal crash\\n")
                sys.stderr.flush()
                os._exit(2)
            sys.stdout.write(json.dumps({{"ok": True, "manifest": {{"recovered": True}}}}) + "\\n")
            sys.stdout.flush()
    """)
    client = WarmStageClient(command=command, timeout=10, register_atexit=False)
    try:
        assert client.run(workspace, workspace.base, KIND_SNAPSHOT) == {"recovered": True}
    finally:
        client.close()


def test_client_gives_up_after_second_consecutive_crash(workspace, tmp_path):
    command = _script_command(tmp_path, """
        import os, sys
        sys.stdin.readline()
        sys.stderr.write("always dies\\n")
        sys.stderr.flush()
        os._exit(3)
    """)
    client = WarmStageClient(command=command, timeout=10, register_atexit=False)
    try:
        with pytest.raises(RuntimeError, match="always dies"):
            client.run(workspace, workspace.base, KIND_SNAPSHOT)
    finally:
        client.close()


def test_client_times_out_and_recovers_on_next_request(workspace, tmp_path):
    flag = tmp_path / "slept_once"
    command = _script_command(tmp_path, f"""
        import json, pathlib, sys, time
        flag = pathlib.Path({str(flag)!r})
        for line in sys.stdin:
            json.loads(line)
            if not flag.exists():
                flag.write_text("yes")
                time.sleep(5)
            sys.stdout.write(json.dumps({{"ok": True, "manifest": {{"ok": 1}}}}) + "\\n")
            sys.stdout.flush()
    """)
    client = WarmStageClient(command=command, timeout=0.5, register_atexit=False)
    try:
        with pytest.raises(RuntimeError, match="did not finish within"):
            client.run(workspace, workspace.base, KIND_SNAPSHOT)
        assert client.pid is None
        assert client.run(workspace, workspace.base, KIND_SNAPSHOT) == {"ok": 1}
    finally:
        client.close()


def test_client_matches_cold_run_stages_on_synthetic_workspace(workspace, tmp_path):
    """End-to-end parity: real ``python -m moodle_sync stage-worker`` vs cold ``run_stages``."""
    write_course_export(workspace.data)
    cold_manifest = run_stages(workspace, workspace.base, KIND_SNAPSHOT, python=sys.executable)
    cold_files = {
        name: pd.read_csv(workspace.bundle / name)
        for name in sorted(cold_manifest["files"])
    }

    # Run identical inputs through a warm stage-worker subprocess.
    warm_run = workspace.refresh_run("warm-parity")
    write_course_export(warm_run.data)
    client = WarmStageClient(python=sys.executable, timeout=60, register_atexit=False)
    try:
        warm_manifest = client.run(workspace, warm_run.base, KIND_SNAPSHOT, generated_at=GENERATED)
        # Re-run a cold snapshot pinned to the same generated_at for exact frame parity.
        cold_pinned = refresh_module.run_model_stages(
            workspace, workspace, KIND_SNAPSHOT, generated_at=GENERATED
        )
        assert warm_manifest["files"].keys() == cold_pinned["files"].keys()
        for name in sorted(cold_pinned["files"]):
            cold_df = pd.read_csv(workspace.bundle / name)
            warm_df = pd.read_csv(warm_run.bundle / name)
            pd.testing.assert_frame_equal(cold_df, warm_df, check_dtype=False, obj=name)
        assert client.pid is not None
    finally:
        client.close()
    assert set(cold_files) == set(warm_manifest["files"])


def test_run_stages_supports_runner_and_warm_worker_env(workspace, monkeypatch):
    seen = []

    def fake_runner(ws, run_dir, kind):
        seen.append((ws.course_id, str(run_dir), kind))
        return {"via": "runner"}

    assert run_stages(workspace, workspace.base, KIND_SNAPSHOT, runner=fake_runner) == {"via": "runner"}
    assert seen == [(COURSE_ID, str(workspace.base), KIND_SNAPSHOT)]

    monkeypatch.setenv("ENGINE_WARM_WORKER", "1")
    write_course_export(workspace.data)
    try:
        manifest = run_stages(workspace, workspace.base, KIND_SNAPSHOT, python=sys.executable)
        assert manifest["kind"] == KIND_SNAPSHOT
    finally:
        close_warm_clients()


def test_client_handles_invalid_json_response(workspace, tmp_path):
    command = _script_command(tmp_path, """
        import sys
        sys.stdin.readline()
        sys.stdout.write("not-json-at-all\\n")
        sys.stdout.flush()
    """)
    client = WarmStageClient(command=command, timeout=10, register_atexit=False)
    try:
        with pytest.raises(RuntimeError, match="invalid JSON"):
            client.run(workspace, workspace.base, KIND_SNAPSHOT)
        assert client.pid is None
    finally:
        client.close()
