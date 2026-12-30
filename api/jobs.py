"""Background jobs: one runner per course, one job at a time, refresh requests batched.

A refresh request for a learner joins the course's queued refresh job if
there is one (several learners are recomputed in one run, as the worker did);
a full run joins a queued full run. Jobs run under the course's file lock
(``moodle_sync.worker.course_lock``), so the API and a running worker never
write the same workspace at once.
"""

import os
import subprocess
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timezone

from course_workspace import CourseWorkspace
from course_workspace import PROJECT_ROOT
from moodle_sync.refresh import full_run, model_python, refresh_learners
from moodle_sync.worker import WorkerBusy, course_lock

from .bundles import PublishTransport

KIND_REFRESH = "refresh"
KIND_FULL = "full_run"
# Training is deliberate: only an administrator's explicit request (the dashboard's
# "Train course model" or the CLI) creates this job; refreshes and full runs never train.
KIND_TRAIN = "train"
QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
KEEP_JOBS = 500
LOCK_RETRY_SECONDS = 2.0
LOCK_TIMEOUT_SECONDS = 900.0
# Training a deep model takes long, but never holds the course lock forever.
TRAIN_TIMEOUT_SECONDS = int(os.getenv("ENGINE_TRAIN_TIMEOUT_SECONDS", str(6 * 3600)))


def _now():
    return datetime.now(timezone.utc).isoformat()


class CourseDeletingError(RuntimeError):
    """Raised when a job is submitted for a course workspace being deleted."""


class Job:
    def __init__(self, course_id, kind, learners=()):
        self.id = uuid.uuid4().hex[:16]
        self.course_id, self.kind = int(course_id), kind
        self.learners = set(int(learner) for learner in learners)
        self.reasons = {}
        self.options = {}
        self.state, self.result, self.error = QUEUED, None, None
        self.created_at, self.started_at, self.finished_at = _now(), None, None
        self.finished = threading.Event()
        # Guards learners/reasons: requests add to a queued job while others read it.
        self.lock = threading.Lock()

    def describe(self):
        with self.lock:
            learners, reasons = sorted(self.learners), dict(self.reasons)
        return {
            "job_id": self.id,
            "course_id": self.course_id,
            "kind": self.kind,
            "learners": learners if self.kind == KIND_REFRESH else None,
            "reasons": reasons or None,
            "options": self.options or None,
            "state": self.state,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
        }


class CourseRunner:
    """The queue and worker threads of one course.

    Refreshes and full runs share a FIFO queue guarded by ``course_lock``.
    Training runs on its own single-slot lane without holding ``course_lock``
    so per-learner refreshes keep serving against the current active model.
    """

    def __init__(self, workspace, run_job):
        self.workspace, self._run_job = workspace, run_job
        self._queue, self._lock = deque(), threading.Lock()
        self._wake = threading.Event()
        self._stopping = False
        self._train_queue, self._train_lock = deque(), threading.Lock()
        self._train_thread = None
        self._thread = threading.Thread(
            target=self._loop, name=f"course-{workspace.course_id}", daemon=True
        )
        self._thread.start()

    def submit(self, kind, learners=(), reason=None, options=None):
        """Queue work; join a matching queued job (or active train job). Returns the job."""
        opts = dict(options or {})
        if kind == KIND_TRAIN:
            return self._submit_train(opts)
        with self._lock:
            for job in self._queue:
                if job.kind == kind and job.state == QUEUED and job.options == opts:
                    break
            else:
                job = Job(self.workspace.course_id, kind)
                job.options = opts
                self._queue.append(job)
            with job.lock:
                job.learners |= {int(learner) for learner in learners}
                if reason:
                    for learner in learners:
                        job.reasons[int(learner)] = reason
        self._wake.set()
        return job

    def _submit_train(self, options):
        """Run at most one training job per course; coalesce identical active/queued requests."""
        with self._train_lock:
            for job in self._train_queue:
                if job.options == options:
                    return job
            job = Job(self.workspace.course_id, KIND_TRAIN)
            job.options = options
            self._train_queue.append(job)
            if self._train_thread is None or not self._train_thread.is_alive():
                self._train_thread = threading.Thread(
                    target=self._train_loop,
                    name=f"course-{self.workspace.course_id}-train",
                    daemon=True,
                )
                self._train_thread.start()
            return job

    def has_active(self):
        with self._lock:
            if self._queue:
                return True
        with self._train_lock:
            return bool(self._train_queue)

    def stop(self, timeout=2.0):
        """Stop the idle course worker thread cleanly."""
        with self._lock:
            self._stopping = True
        self._wake.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout)

    def pending_learners(self):
        with self._lock:
            jobs = list(self._queue)
        learners = set()
        for job in jobs:
            with job.lock:
                learners |= job.learners
        return sorted(learners)

    def _loop(self):
        while True:
            self._wake.wait()
            while True:
                with self._lock:
                    if not self._queue:
                        self._wake.clear()
                        if self._stopping:
                            return
                        break
                    job = self._queue[0]
                    job.state, job.started_at = RUNNING, _now()
                try:
                    job.result = self._locked(job)
                    job.state = DONE
                except Exception as error:  # reported to the client, never kills the thread
                    job.state, job.error = FAILED, f"{type(error).__name__}: {error}"
                finally:
                    job.finished_at = _now()
                    with self._lock:
                        self._queue.popleft()
                    job.finished.set()

    def _train_loop(self):
        while True:
            with self._train_lock:
                if not self._train_queue:
                    self._train_thread = None
                    return
                job = self._train_queue[0]
                job.state, job.started_at = RUNNING, _now()
            try:
                job.result = self._run_job(self.workspace, job)
                job.state = DONE
            except Exception as error:  # reported to the client, never kills the service
                job.state, job.error = FAILED, f"{type(error).__name__}: {error}"
            finally:
                job.finished_at = _now()
                with self._train_lock:
                    self._train_queue.popleft()
                job.finished.set()

    def _locked(self, job):
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        while True:
            try:
                with course_lock(self.workspace):
                    return self._run_job(self.workspace, job)
            except WorkerBusy:
                if time.monotonic() > deadline:
                    raise
                time.sleep(LOCK_RETRY_SECONDS)


def train_course(workspace, population=None, python=None):
    """Train the course's deep model and apply the promotion gate (knowledge_engine train).

    Runs in the PyTorch environment like the model stages; returns the new
    active-model record's decision. Never forced: a course that is not ready fails.
    """
    command = [model_python(python), "-m", "knowledge_engine", "train",
               "--course", str(workspace.course_id), "--site", workspace.site]
    if population:
        command += ["--population", population]
    try:
        result = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=TRAIN_TIMEOUT_SECONDS
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"training did not finish within {TRAIN_TIMEOUT_SECONDS} s (ENGINE_TRAIN_TIMEOUT_SECONDS)"
        ) from None
    if result.returncode != 0:
        raise RuntimeError(f"training failed (exit {result.returncode}):\n{result.stderr.strip()[-2000:]}")
    from knowledge_engine.phase import load_active_model

    model = load_active_model(workspace.active_model_file) or {}
    gate = model.get("gate") or {}
    return {
        "phase": model.get("phase"),
        "estimator": model.get("estimator"),
        "population": model.get("training_population") or model.get("cohort"),
        "deep_auc": (gate.get("deep") or {}).get("auc"),
        "bkt_auc": (gate.get("bkt") or {}).get("auc"),
        "n_targets": gate.get("n_targets"),
    }


def default_run_job(collect=None, python=None):
    """How a job is executed: the refresh/full-run code, publishing instead of pushing."""

    def run(workspace, job):
        if job.kind == KIND_TRAIN:
            return train_course(workspace, job.options.get("population"), python=python)
        transport = PublishTransport()
        if job.kind == KIND_REFRESH:
            summary = refresh_learners(workspace, job.learners, transport, python=python, collect=collect)
        else:
            summary = full_run(workspace, transport, python=python, collect=collect)
        # None when nobody of a refresh was a student: there is nothing to import.
        bundle = summary.pop("import", None)
        return {**summary, "bundle": bundle}

    return run


class JobManager:
    """Every course's runner and the recent jobs, by id."""

    def __init__(self, site=None, run_job=None):
        self.site = site
        self._run_job = run_job or default_run_job()
        self._runners, self._jobs = {}, OrderedDict()
        self._deleting = set()
        self._lock = threading.Lock()

    def workspace(self, course_id):
        return CourseWorkspace.of(course_id, self.site)

    def runner(self, course_id):
        with self._lock:
            if course_id not in self._runners:
                self._runners[course_id] = CourseRunner(self.workspace(course_id), self._run_job)
            return self._runners[course_id]

    def submit(self, course_id, kind, learners=(), reason=None, options=None):
        course_id = int(course_id)
        with self._lock:
            if course_id in self._deleting:
                raise CourseDeletingError(f"Course {course_id} is being deleted")
            if course_id not in self._runners:
                self._runners[course_id] = CourseRunner(self.workspace(course_id), self._run_job)
            job = self._runners[course_id].submit(kind, learners, reason, options)
            self._jobs[job.id] = job
            self._jobs.move_to_end(job.id)
            # Forget the oldest finished jobs; a queued or running one stays.
            for old_id in [i for i, j in self._jobs.items() if j.state in (DONE, FAILED)]:
                if len(self._jobs) <= KEEP_JOBS:
                    break
                del self._jobs[old_id]
        return job

    def drop_runner(self, course_id, timeout=2.0):
        """Evict and stop an idle course runner. Returns False if any job is active."""
        course_id = int(course_id)
        with self._lock:
            if any(j.course_id == course_id and j.state in (QUEUED, RUNNING) for j in self._jobs.values()):
                return False
            runner = self._runners.get(course_id)
            if runner is not None and runner.has_active():
                return False
            if runner is not None:
                del self._runners[course_id]
        if runner is not None:
            runner.stop(timeout=timeout)
        return True

    def begin_delete(self, course_id, timeout=2.0):
        """Block new submissions for a course and stop its idle runner.

        Returns False if any job is active or deletion is already underway.
        Always pair a True return with ``end_delete(course_id)`` in a finally block.
        """
        course_id = int(course_id)
        with self._lock:
            if course_id in self._deleting:
                return False
            if any(j.course_id == course_id and j.state in (QUEUED, RUNNING) for j in self._jobs.values()):
                return False
            runner = self._runners.get(course_id)
            if runner is not None and runner.has_active():
                return False
            self._deleting.add(course_id)
            if runner is not None:
                del self._runners[course_id]
        if runner is not None:
            runner.stop(timeout=timeout)
        return True

    def is_deleting(self, course_id):
        with self._lock:
            return int(course_id) in self._deleting

    def end_delete(self, course_id):
        """Release the deletion guard set by ``begin_delete``."""
        with self._lock:
            self._deleting.discard(int(course_id))

    def job(self, job_id):
        with self._lock:
            return self._jobs.get(job_id)

    def _snapshot(self):
        with self._lock:
            return list(self._jobs.values())

    def recent(self, course_id=None, limit=50):
        """The most recent jobs, newest first, optionally of one course."""
        jobs = [job for job in reversed(self._snapshot())
                if course_id is None or job.course_id == int(course_id)]
        return [job.describe() for job in jobs[:limit]]

    def active(self):
        return [job.describe() for job in self._snapshot() if job.state in (QUEUED, RUNNING)]

    def pending_learners(self, course_id):
        """Learners waiting for a refresh, without starting a runner for the course."""
        with self._lock:
            runner = self._runners.get(int(course_id))
        return runner.pending_learners() if runner is not None else []
