"""Cleanup that runs after a call has built its result: scratch removal and the last sweep for detached helpers.

A helper stopped at a deadline is stopped in one bounded step (its process
group); what remains is bookkeeping a result does not need: removing the
helper's scratch directory and sweeping for a descendant that left the group.
`defer` queues such a task for a daemon worker, off the caller's thread. A task
queued with `after_calls=True` (the process sweep, which reads the whole process
table) goes to a second worker that also waits until no timed call is running,
at most `_MAX_DEFER_SEC` after the task was queued, so a busy process still runs
it; scratch removal never waits behind it. Process exit runs whatever is left,
so nothing leaks when the process ends right after a call. `drain` runs both
queues now.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import queue
import threading
import time
from collections.abc import Callable

_MAX_DEFER_SEC = 10.0
"""Longest a task queued with `after_calls` waits for the timed calls running at the time to end."""


class _State:
    """The queues, workers and timed-call count of one process (a forked child starts a fresh one)."""

    def __init__(self) -> None:
        self.queues: dict[bool, queue.Queue[tuple[float, Callable[[], object]]]] = {
            False: queue.Queue(),
            True: queue.Queue(),
        }
        self.workers: dict[bool, threading.Thread] = {}
        self.lock = threading.Lock()
        self.idle = threading.Condition()
        self.active_calls = 0
        self.draining = False


_state = _State()


def call_started() -> None:
    """Record that a timed call began: tasks queued with `after_calls` wait until it ends."""
    with _state.idle:
        _state.active_calls += 1


def call_ended() -> None:
    """Record that a timed call ended, waking the waiting worker when none is left."""
    with _state.idle:
        _state.active_calls = max(0, _state.active_calls - 1)
        if _state.active_calls == 0:
            _state.idle.notify_all()


def _run(task: Callable[[], object]) -> None:
    # Cleanup is best effort: a failed task must not stop the others.
    with contextlib.suppress(Exception):
        task()


def _work(state: _State, after_calls: bool) -> None:
    tasks = state.queues[after_calls]
    while True:
        queued_at, task = tasks.get()
        if after_calls:
            with state.idle:
                state.idle.wait_for(
                    lambda: state.active_calls == 0 or state.draining,
                    timeout=max(0.0, queued_at + _MAX_DEFER_SEC - time.monotonic()),
                )
        _run(task)
        tasks.task_done()


def defer(task: Callable[[], object], *, after_calls: bool = False) -> None:
    """Queue `task` for a cleanup worker; with `after_calls`, it also waits for the running timed calls to end.

    Process exit runs it at the latest.
    """
    state = _state
    state.queues[after_calls].put((time.monotonic(), task))
    with state.lock:
        worker = state.workers.get(after_calls)
        if worker is None or not worker.is_alive():
            worker = threading.Thread(
                target=_work, args=(state, after_calls), name="autkit-deferred-cleanup", daemon=True
            )
            state.workers[after_calls] = worker
            worker.start()


def drain() -> None:
    """Run every queued task now, in the calling thread, and wait for the ones the workers are running."""
    state = _state
    with state.idle:
        state.draining = True
        state.idle.notify_all()
    try:
        for tasks in state.queues.values():
            while True:
                try:
                    _queued_at, task = tasks.get_nowait()
                except queue.Empty:
                    break
                _run(task)
                tasks.task_done()
            tasks.join()
    finally:
        with state.idle:
            state.draining = False


def _reset_after_fork() -> None:
    """A forked child owns none of its parent's scratch or helpers: it starts with empty queues and no workers."""
    global _state
    _state = _State()


atexit.register(drain)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)

__all__ = ["call_ended", "call_started", "defer", "drain"]
