from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Event, Lock
from typing import Any, Dict, Optional
from uuid import uuid4


class TaskCancelledError(Exception):
    """Raised at a cooperative cancellation checkpoint."""


class CancellationToken:
    def __init__(self):
        self._event = Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.is_cancelled:
            raise TaskCancelledError()


@dataclass
class TaskRecord:
    task_id: str
    name: str
    status: str = "pending"
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: Optional[str] = None

    def snapshot(self) -> Dict[str, Any]:
        return {key: value for key, value in vars(self).items() if key != "result"}


@dataclass
class _Job:
    record: TaskRecord
    token: CancellationToken
    future: Any = None
    on_done: Any = None


class TaskRunner:
    """Run fn(token, report_progress) in a pool. Callbacks receive a TaskRecord
    copy on the notifying thread. UI clients should poll get() on their own thread.
    """

    def __init__(self, max_workers=2):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="PlanningTask")
        self._jobs = {}
        self._lock = Lock()
        self._closed = False

    @property
    def closed(self):
        with self._lock:
            return self._closed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()

    def submit(self, name, fn, *, on_progress=None, on_done=None) -> str:
        task_id = uuid4().hex
        job = _Job(TaskRecord(task_id, str(name)), CancellationToken(), on_done=on_done)
        with self._lock:
            if self._closed:
                raise RuntimeError("TaskRunner has been shut down")
            job.future = self._pool.submit(self._run, job, fn, on_progress)
            self._jobs[task_id] = job
        return task_id

    def _finish(self, job, status, result=None, error=None):
        with self._lock:
            rec = job.record
            if status == "succeeded":
                if job.token.is_cancelled:
                    status, result = "cancelled", None
                else:
                    rec.progress = 1.0
            rec.status, rec.result, rec.error = status, result, error
            completed = replace(rec)
        if job.on_done is not None:
            job.on_done(completed)

    def _run(self, job, fn, on_progress):
        def report_progress(progress, message=""):
            job.token.check()
            with self._lock:
                rec = job.record
                rec.progress = min(1.0, max(0.0, float(progress)))
                rec.message = str(message)
                current = replace(rec)
            if on_progress is not None:
                on_progress(current)

        with self._lock:
            job.record.status = "running"
        try:
            job.token.check()
            result = fn(job.token, report_progress)
        except TaskCancelledError:
            self._finish(job, "cancelled")
        except Exception as exc:
            self._finish(job, "failed", error=f"{type(exc).__name__}: {exc}")
        else:
            self._finish(job, "succeeded", result=result)

    def cancel(self, task_id) -> bool:
        with self._lock:
            job = self._jobs.get(task_id)
            if (job is None or job.record.status not in ("pending", "running")
                    or job.token.is_cancelled):
                return False
            job.token.cancel()
            queued = job.future.cancel()
            if queued:
                job.record.status = "cancelled"
                completed = replace(job.record)
        if queued and job.on_done is not None:
            job.on_done(completed)
        return True

    def get(self, task_id) -> TaskRecord:
        with self._lock:
            return replace(self._jobs[task_id].record)

    def wait(self, task_id, timeout=None) -> TaskRecord:
        with self._lock:
            job = self._jobs[task_id]
        try:
            job.future.result(timeout=timeout)
        except CancelledError:
            pass
        return self.get(task_id)

    def discard(self, task_id) -> None:
        """Release a consumed result, which can own a large image volume."""
        with self._lock:
            if self._jobs[task_id].record.status in ("pending", "running"):
                raise RuntimeError("task is still active")
            del self._jobs[task_id]

    def shutdown(self, wait=True) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=wait)
