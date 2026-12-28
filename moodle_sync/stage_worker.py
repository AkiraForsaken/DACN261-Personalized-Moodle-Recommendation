"""Persistent warm worker for model stages (keeps Python/NumPy/PyTorch loaded).

Protocol (one JSON object per line over stdin/stdout):

    -> {"course_id": 13, "site": "local", "run_dir": "/path/to/run",
        "kind": "learner_update", "generated_at": null}
    <- {"ok": true,  "manifest": {...}}
    <- {"ok": false, "error": "ValueError: ..."}

Any stray ``print()`` during model stage execution is redirected to stderr so
the JSON-lines stream on stdout stays uncorrupted.
"""

import atexit
import contextlib
import json
import os
import select
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from course_workspace import PROJECT_ROOT, CourseWorkspace, RunLayout

from .bundle import KIND_SNAPSHOT


def _handle_request(request, runner):
    if not isinstance(request, dict):
        raise ValueError("stage request must be a JSON object")
    if "course_id" not in request:
        raise ValueError("stage request is missing 'course_id'")
    course_id = int(request["course_id"])
    site = request.get("site")
    workspace = CourseWorkspace.of(course_id, site)
    run_dir = request.get("run_dir")
    layout = RunLayout(Path(run_dir)) if run_dir else workspace
    kind = request.get("kind") or KIND_SNAPSHOT
    generated_at = request.get("generated_at")
    with contextlib.redirect_stdout(sys.stderr):
        return runner(layout, workspace, kind, generated_at=generated_at)


def serve_stage_requests(stdin=None, stdout=None, runner=None):
    """Serve JSON-line stage requests from ``stdin``, writing responses to ``stdout``."""
    input_stream = sys.stdin if stdin is None else stdin
    protocol_out = sys.stdout if stdout is None else stdout
    if runner is None:
        from .refresh import run_model_stages

        runner = run_model_stages

    for raw in input_stream:
        line = raw.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            manifest = _handle_request(request, runner)
            response = {"ok": True, "manifest": manifest}
        except Exception as error:  # noqa: BLE001 - report error and stay alive for next request
            response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        try:
            payload = json.dumps(response) + "\n"
        except (TypeError, ValueError) as error:
            payload = json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"}) + "\n"
        try:
            sys.stderr.flush()
            protocol_out.write(payload)
            protocol_out.flush()
        except (BrokenPipeError, OSError):
            return


def _drain_stderr(stream, tail):
    """Continuously drain child stderr into a bounded buffer to prevent pipe deadlocks."""
    try:
        for line in iter(stream.readline, b""):
            tail.append(line.decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


class WarmStageClient:
    """Thread-safe client owning one persistent ``moodle_sync stage-worker`` subprocess."""

    def __init__(self, python=None, timeout=None, command=None, cwd=None, register_atexit=True):
        from .refresh import STAGES_TIMEOUT_SECONDS, model_python

        self.python = model_python(python) if command is None else python
        self.timeout = STAGES_TIMEOUT_SECONDS if timeout is None else timeout
        self.command = list(command) if command is not None else [
            self.python, "-u", "-m", "moodle_sync", "stage-worker"
        ]
        self.cwd = PROJECT_ROOT if cwd is None else cwd
        self._lock = threading.Lock()
        self._process = None
        self._stderr_tail = None
        self._stderr_thread = None
        self._closed = False
        if register_atexit:
            atexit.register(self.close)

    @property
    def closed(self):
        return self._closed

    @property
    def pid(self):
        proc = self._process
        return proc.pid if proc is not None and proc.poll() is None else None

    def _ensure_process(self):
        if self._process is not None and self._process.poll() is None:
            return self._process, self._stderr_tail
        self._kill_process()
        proc = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        tail = deque(maxlen=200)
        thread = threading.Thread(
            target=_drain_stderr,
            args=(proc.stderr, tail),
            name=f"stage-worker-stderr-{proc.pid}",
            daemon=True,
        )
        thread.start()
        self._process = proc
        self._stderr_tail = tail
        self._stderr_thread = thread
        return proc, tail

    def _readline_with_timeout(self, proc, timeout):
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        buf = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out after {timeout} s")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError(f"timed out after {timeout} s")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError("stage worker exited before sending a response")
            buf.extend(chunk)
            newline = buf.find(b"\n")
            if newline != -1:
                return bytes(buf[:newline]).decode("utf-8")

    def _kill_process(self):
        proc = self._process
        tail = self._stderr_tail
        thread = self._stderr_thread
        self._process = None
        self._stderr_tail = None
        self._stderr_thread = None
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        return "".join(tail).strip()[-2000:] if tail is not None else ""

    def run(self, workspace, run_dir, kind, generated_at=None, timeout=None):
        """Execute one stage request in the warm worker, respawning once on crash/EOF."""
        request = {
            "course_id": int(workspace.course_id),
            "site": workspace.site,
            "run_dir": str(run_dir),
            "kind": kind,
            "generated_at": generated_at,
        }
        payload = (json.dumps(request) + "\n").encode("utf-8")
        wait = self.timeout if timeout is None else timeout
        with self._lock:
            if self._closed:
                raise RuntimeError("WarmStageClient is closed")
            for attempt in range(2):
                proc, _ = self._ensure_process()
                try:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    line = self._readline_with_timeout(proc, wait)
                    break
                except TimeoutError:
                    self._kill_process()
                    raise RuntimeError(
                        f"model stages did not finish within {wait} s "
                        "(ENGINE_STAGES_TIMEOUT_SECONDS)"
                    ) from None
                except (BrokenPipeError, EOFError, OSError) as error:
                    tail = self._kill_process()
                    if attempt == 1:
                        detail = f"\n{tail}" if tail else ""
                        raise RuntimeError(
                            f"warm stage worker failed after restart: {error}{detail}"
                        ) from None
            try:
                response = json.loads(line)
            except ValueError as error:
                tail = self._kill_process()
                detail = f"\n{tail}" if tail else ""
                raise RuntimeError(
                    f"warm stage worker sent invalid JSON: {error}{detail}"
                ) from None
            if not isinstance(response, dict) or not response.get("ok"):
                message = response.get("error") if isinstance(response, dict) else str(response)
                raise RuntimeError(f"model stages failed: {message}")
            return response["manifest"]

    def close(self):
        """Close stdin so the worker exits cleanly, terminating it only if it does not."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            proc = self._process
            thread = self._stderr_thread
            self._process = None
            self._stderr_tail = None
            self._stderr_thread = None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
