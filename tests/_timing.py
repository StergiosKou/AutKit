"""One rule for tests that hold a call to its timer on a host other work may load."""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

ATTEMPTS = 2
"""Consecutive attempts a call must overrun to fail: a loaded host can deschedule one call for a few hundred ms (one
timed call in 276 under pytest -n 3 at load 21-35), while a call that runs past its timer does so every time."""

NO_WORK_TIMER = 1e-3
"""The timer of a no-work call: it is reached at once, so the call's time is its own setup, stop and return."""

OVERHEAD_CAP = 0.5
"""Most seconds the measured overhead may add to a bound: a call slower than that with nothing to do is late, not
loaded (no-work calls took at most 0.25 s under pytest -n 3 at load 21-35)."""


def wall_seconds(call: Callable[[], object]) -> tuple[object, float]:
    """`call()`'s result and its wall seconds."""
    started = time.perf_counter()
    result = call()
    return result, time.perf_counter() - started


def assert_ends_by_timer(
    timed_call: Callable[[], float],
    timer: float,
    *,
    slack: float,
    no_work: Callable[[], float] | None = None,
    label: str = "",
) -> None:
    """Fail only when `timed_call` overruns `timer` + the measured overhead + `slack` on ATTEMPTS attempts in a row.

    `timed_call()` runs the timed call, checks its result and returns its wall seconds. `no_work()`, run just before
    it, makes the same call with NO_WORK_TIMER and returns its wall seconds: what this host adds to the call right now,
    counted up to OVERHEAD_CAP. That call must itself end within `timer` + `slack`, so a call that ignores its timer
    fails on the first attempt.
    """
    overruns: list[tuple[float, float]] = []
    for _attempt in range(ATTEMPTS):
        overhead = 0.0
        if no_work is not None:
            overhead = float(no_work())
            assert overhead <= timer + slack, (label, "no-work call", overhead)
        elapsed = float(timed_call())
        if elapsed <= timer + min(overhead, OVERHEAD_CAP) + slack:
            return
        overruns.append((round(elapsed, 3), round(overhead, 3)))
    pytest.fail(f"{label} ran past {timer} s + overhead + {slack} s on every attempt (wall, overhead): {overruns}")
