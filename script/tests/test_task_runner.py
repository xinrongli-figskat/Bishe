from __future__ import annotations

import json
from threading import Event
from unittest import TestCase

from app.task_runner import CancellationToken, TaskCancelledError, TaskRunner


def test_token_and_explicit_cancellation():
    token = CancellationToken()
    token.check()
    token.cancel()
    assert token.is_cancelled
    with TestCase().assertRaises(TaskCancelledError):
        token.check()


def test_runner_clamps_progress_and_snapshots_exclude_result():
    seen, done = [], []
    value = object()

    def task(token, progress):
        progress(-5, "first")
        progress(3, "last")
        return value

    with TaskRunner() as runner:
        key = runner.submit("test", task, on_progress=seen.append, on_done=done.append)
        record = runner.wait(key, 5)
        assert record.status == "succeeded" and record.result is value
        assert [r.progress for r in seen] == [0., 1.] and seen[0].message == "first"
        assert done == [record]
        assert "result" not in json.loads(json.dumps(record.snapshot(), allow_nan=False))
        record.progress = 0.
        assert runner.get(key).progress == 1. and not runner.cancel(key)
        runner.discard(key)
    assert runner.closed
    with TestCase().assertRaises(RuntimeError):
        runner.submit("closed", task)


def test_runner_fails_without_stopping_other_jobs():
    def fail(token, progress):
        raise ValueError("bad input")

    with TaskRunner() as runner:
        record = runner.wait(runner.submit("bad", fail), 5)
        assert record.status == "failed" and "bad input" in record.error
        assert runner.wait(runner.submit("ok", lambda t, p: 42), 5).result == 42


def test_runner_cancels_queued_and_running_jobs():
    started, release, calls = Event(), Event(), []

    def task(token, progress):
        started.set()
        assert release.wait(5)
        token.check()

    with TaskRunner(max_workers=1) as runner:
        first = runner.submit("first", task, on_done=calls.append)
        try:
            assert started.wait(5) and runner.get(first).status == "running"
            second = runner.submit("second", task, on_done=calls.append)
            assert runner.get(second).status == "pending"
            assert runner.cancel(second) and not runner.cancel(second)
            assert runner.wait(second, 1).status == "cancelled"
            assert runner.cancel(first)
        finally:
            release.set()
        assert runner.wait(first, 5).status == "cancelled"
    assert [r.task_id for r in calls] == [second, first]
