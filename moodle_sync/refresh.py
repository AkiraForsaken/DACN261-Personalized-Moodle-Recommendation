"""Refresh named learners only, or the whole course, and publish the result.

    refresh_learners  collector --learners -> model stages (learner_update) -> push
    full_run          collector            -> model stages (snapshot)       -> push
    run_model_stages  knowledge_engine -> learner_model -> recommender -> bundle

The collector runs here (it needs the MariaDB driver, .venv); the model stages
run as ``python -m moodle_sync stages`` in the PyTorch environment
(``model_python``, default .venv-kt), the same split as run_pipeline.sh.
A per-learner run happens in ``refresh/<stamp>/`` of the course workspace and
reuses the course's estimator decision and trained model; it never trains.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from course_workspace import PROJECT_ROOT

from .bundle import KIND_LEARNER_UPDATE, KIND_SNAPSHOT, build_bundle

DEFAULT_MODEL_PYTHON = PROJECT_ROOT / ".venv-kt" / "bin" / "python"
KEEP_REFRESH_RUNS = 20


def cohort_clock(workspace):
    """The ``reference_times`` of the course's last full run ({} without one)."""
    from recommender import config as recommender_config

    path = Path(workspace.recommendations) / recommender_config.MANIFEST_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("reference_times") or {}


def run_model_stages(layout, workspace, kind=KIND_SNAPSHOT, generated_at=None):
    """Estimate, build profiles, recommend and bundle the export in ``layout.data``.

    Returns the bundle manifest. ``workspace`` supplies the course-level
    estimator decision and model; ``layout`` is where this run reads and writes.
    """
    from knowledge_engine.estimate import estimate
    from learner_model.builder import build_complete_learner_model
    from recommender.generate import generate

    data = Path(layout.data)
    if not (data / "learner_roster.csv").is_file():
        raise FileNotFoundError(f"No collector export in {data}")
    estimate(
        data,
        layout.knowledge_states,
        active_model_file=workspace.active_model_file,
        kt_dir=workspace.kt,
        inference_timestamp=generated_at,
    )
    build_complete_learner_model(
        data_dir=data,
        output_dir=layout.learner_model,
        knowledge_state_file=layout.knowledge_state_file,
        generated_at=generated_at,
    )
    generate(
        layout.learner_model, data, layout.recommendations, generated_at=generated_at,
        # A refresh holds a few learners: each population keeps the "now" of
        # the full run, so absence is measured as the full run measures it.
        cohort_clock=cohort_clock(workspace) if kind == KIND_LEARNER_UPDATE else None,
    )
    return build_bundle(
        layout.learner_model, layout.recommendations, data, layout.bundle, kind
    )


def model_python(path=None):
    """The interpreter that runs the model stages (needs PyTorch if a deep model is promoted)."""
    if path:
        return str(path)
    return str(DEFAULT_MODEL_PYTHON) if DEFAULT_MODEL_PYTHON.is_file() else sys.executable


# A hung stage must not hold the course lock forever.
STAGES_TIMEOUT_SECONDS = int(os.getenv("ENGINE_STAGES_TIMEOUT_SECONDS", "1800"))
WARM_WORKER_ENV = "ENGINE_WARM_WORKER"

_warm_clients = {}
_warm_clients_lock = threading.Lock()


def _warm_worker_enabled():
    return os.getenv(WARM_WORKER_ENV, "").strip().lower() in ("1", "true", "yes")


def get_warm_client(python=None):
    """Return the cached ``WarmStageClient`` for ``python``."""
    key = model_python(python)
    with _warm_clients_lock:
        client = _warm_clients.get(key)
        if client is None or client.closed:
            from .stage_worker import WarmStageClient

            client = WarmStageClient(python=key)
            _warm_clients[key] = client
        return client


def close_warm_clients():
    """Shut down all cached warm stage workers."""
    with _warm_clients_lock:
        clients = list(_warm_clients.values())
        _warm_clients.clear()
    for client in clients:
        client.close()


def run_stages(workspace, run_dir, kind, python=None, runner=None):
    """Run the model stages for ``run_dir``; return the bundle manifest.

    Uses a cold subprocess by default. Set ``ENGINE_WARM_WORKER=1`` (or pass
    ``runner``) to reuse a persistent ``stage-worker`` process.
    """
    if runner is not None:
        return runner(workspace, run_dir, kind)
    if _warm_worker_enabled():
        return get_warm_client(python).run(workspace, run_dir, kind)
    command = [
        model_python(python), "-m", "moodle_sync", "stages",
        "--course", str(workspace.course_id), "--site", workspace.site,
        "--run-dir", str(run_dir), "--kind", kind,
    ]
    try:
        result = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=STAGES_TIMEOUT_SECONDS
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"model stages did not finish within {STAGES_TIMEOUT_SECONDS} s "
            "(ENGINE_STAGES_TIMEOUT_SECONDS)"
        ) from None
    if result.returncode != 0:
        raise RuntimeError(
            f"model stages failed (exit {result.returncode}):\n{result.stderr.strip()[-2000:]}"
        )
    return json.loads((Path(run_dir) / "bundle" / "manifest.json").read_text(encoding="utf-8"))


def _prune(workspace, keep=KEEP_REFRESH_RUNS):
    runs = sorted(path for path in workspace.refresh.glob("*") if path.is_dir())
    for old in runs[:-keep] if keep else runs:
        shutil.rmtree(old, ignore_errors=True)


def _rostered(data_dir):
    """Moodle user ids in a collected roster (empty when there is none)."""
    path = Path(data_dir) / "learner_roster.csv"
    if not path.is_file():
        return set()
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return {int(row["learner_id"]) for row in csv.DictReader(handle)
                if str(row.get("learner_id", "")).strip().isdigit()}


def refresh_learners(workspace, learners, transport, python=None, collect=None, log=print, runner=None):
    """Recompute and publish the recommendations of ``learners`` only.

    Returns a summary: learners, timings, bundle row counts and the plugin's
    import result. ``collect`` is the collector entry point (replaced in tests).
    """
    if collect is None:
        from collector import collect
    learners = sorted({int(learner) for learner in learners})
    if not learners:
        raise ValueError("No learners to refresh")
    started = time.monotonic()
    run = workspace.refresh_run()
    try:
        collect(workspace.course_id, workspace.site, run.data, learners)
        collected = time.monotonic()
        # The collector exports students only: a teacher, or someone unenrolled
        # since the request, is not in the roster and gets no update.
        rostered = _rostered(run.data)
        not_learners = [learner for learner in learners if learner not in rostered]
        if len(not_learners) == len(learners):
            log(f"no learners to refresh: {not_learners} are not students of course {workspace.course_id}")
            return {"kind": KIND_LEARNER_UPDATE, "learners": [], "not_learners": not_learners,
                    "run_dir": str(run.base)}
        manifest = (
            run_stages(workspace, run.base, KIND_LEARNER_UPDATE, python, runner=runner)
            if runner is not None
            else run_stages(workspace, run.base, KIND_LEARNER_UPDATE, python)
        )
        modelled = time.monotonic()
        imported = transport.push(run.bundle, workspace.course_id)
        finished = time.monotonic()
    finally:
        # Failed runs too: their folders must not pile up.
        _prune(workspace)
    summary = {
        "kind": KIND_LEARNER_UPDATE,
        "learners": [learner for learner in learners if learner not in not_learners],
        "not_learners": not_learners,
        "run_dir": str(run.base),
        "seconds": {
            "collect": round(collected - started, 2),
            "model": round(modelled - collected, 2),
            "import": round(finished - modelled, 2),
            "total": round(finished - started, 2),
        },
        "rows": {name: entry["rows"] for name, entry in manifest["files"].items()},
        "import": imported,
    }
    log(f"refreshed learners {learners} in {summary['seconds']['total']} s "
        f"(collect {summary['seconds']['collect']}, model {summary['seconds']['model']}, "
        f"import {summary['seconds']['import']})")
    return summary


def full_run(workspace, transport, python=None, collect=None, log=print, runner=None):
    """Collect the whole course, rebuild everything and publish a new snapshot."""
    if collect is None:
        from collector import collect
    started = time.monotonic()
    collect(workspace.course_id, workspace.site, workspace.data, None)
    manifest = (
        run_stages(workspace, workspace.base, KIND_SNAPSHOT, python, runner=runner)
        if runner is not None
        else run_stages(workspace, workspace.base, KIND_SNAPSHOT, python)
    )
    imported = transport.push(workspace.bundle, workspace.course_id)
    seconds = round(time.monotonic() - started, 2)
    log(f"full run of course {workspace.course_id} in {seconds} s")
    return {
        "kind": KIND_SNAPSHOT,
        "seconds": {"total": seconds},
        "rows": {name: entry["rows"] for name, entry in manifest["files"].items()},
        "import": imported,
    }
