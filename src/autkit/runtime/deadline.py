"""Share a wall-clock deadline across nested search stages.

Python stages poll remaining_sec; subprocesses use the time left.
The owning call converts DeadlineExceeded to its public timeout result.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

from . import deferred_cleanup

T = TypeVar("T")

# (monotonic deadline, total seconds of the outermost bound)
_DEADLINE: ContextVar[tuple[float, float] | None] = ContextVar("autkit_call_deadline", default=None)
# Set while in-process work spends the helper reserve itself (`in_helper_reserve`).
_IN_HELPER_RESERVE: ContextVar[bool] = ContextVar("autkit_in_helper_reserve", default=False)
# The memory budget of the current top-level call, once measured (empty before).
_CALL_MEMORY_BUDGET: ContextVar[list[int] | None] = ContextVar("autkit_call_memory_budget", default=None)


class DeadlineExceeded(Exception):
    """A stage did not finish before the call deadline."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.evidence: dict[str, object] = {}


def _is_numpy_real(value: object) -> bool:
    """Whether `value` is a NumPy integer or floating scalar (not a NumPy bool)."""
    import numpy as np

    return isinstance(value, (np.integer, np.floating))


@contextmanager
def call_deadline(timeout_sec: float | None) -> Iterator[None]:
    """Bound every stage started inside the block by `timeout_sec` (`None` = unbounded).

    A nested deadline never extends an outer one. A negative, infinite or NaN
    `timeout_sec` raises `ValueError`.
    """
    if timeout_sec is not None and (
        isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)) and not _is_numpy_real(timeout_sec)
    ):
        # A bool or a string is not read as a number of seconds.
        raise ValueError(f"timeout_sec must be a nonnegative finite number of seconds; got {timeout_sec!r}")
    total = 0.0 if timeout_sec is None else float(timeout_sec)
    if not math.isfinite(total) or total < 0.0:
        raise ValueError(f"timeout_sec must be a nonnegative finite number of seconds; got {timeout_sec!r}")
    if total == 0.0:
        yield
        return
    deadline = time.monotonic() + total
    outer = _DEADLINE.get()
    token = _DEADLINE.set((deadline, total) if outer is None or deadline < outer[0] else outer)
    if outer is None:
        # Cleanup a helper left behind (its scratch, a last sweep) waits until the outermost timed call ends.
        deferred_cleanup.call_started()
    try:
        yield
    finally:
        _DEADLINE.reset(token)
        if outer is None:
            deferred_cleanup.call_ended()


@contextmanager
def without_call_deadline() -> Iterator[None]:
    """Run the block outside the call deadline, for bounded bookkeeping that a finished result needs."""
    token = _DEADLINE.set(None)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def remaining_sec() -> float | None:
    """Seconds left before the call deadline, or `None` when no deadline is set.

    Raises `DeadlineExceeded` once the deadline has passed.
    """
    bound = _DEADLINE.get()
    if bound is None:
        return None
    left = bound[0] - time.monotonic()
    if left <= 0.0:
        raise DeadlineExceeded(f"call deadline of {bound[1]:g} s passed")
    return left


HELPER_RESERVE_FRACTION = 0.05
"""Share of a call's timer kept back from every helper process: a helper stops at the deadline less
`min(max(HELPER_RESERVE_FRACTION * timeout_sec, HELPER_RESERVE_MIN_SEC), 0.25 * timeout_sec)`, leaving time
to stop it and build the timed-out result while still giving short deadlines usable helper time."""

HELPER_RESERVE_MIN_SEC = 0.05
"""Least time a call's timer keeps back from every helper process (`HELPER_RESERVE_FRACTION`)."""


def helper_time_left() -> float | None:
    """Seconds a helper process may still take: the time left before the call deadline less the helper reserve.

    `None` without a deadline. Raises `DeadlineExceeded` once the deadline,
    or the reserve before it, has been reached.
    """
    bound = _DEADLINE.get()
    if bound is None:
        return None
    left = remaining_sec()
    assert left is not None
    # Keep at most 25% of a tiny call deadline as helper reserve so short deadlines
    # (e.g. 0.05 s) still give fast helpers usable time instead of timing out immediately.
    reserve = min(max(HELPER_RESERVE_FRACTION * float(bound[1]), HELPER_RESERVE_MIN_SEC), 0.25 * float(bound[1]))
    if _IN_HELPER_RESERVE.get():
        reserve = 0.0  # in-process work spending the reserve itself (`in_helper_reserve`)
    usable = left - reserve
    if usable <= 0.0:
        raise DeadlineExceeded(f"call deadline of {bound[1]:g} s leaves no time for a helper")
    return usable


@contextmanager
def in_helper_reserve() -> Iterator[None]:
    """Run in-process work in the helper reserve: its stages may take the time left up to the deadline itself.

    Only for work that starts no helper process (a graph solved in process):
    the reserve is the time a call keeps to build its timed-out result, and
    this work is part of that result.
    """
    token = _IN_HELPER_RESERVE.set(True)
    try:
        yield
    finally:
        _IN_HELPER_RESERVE.reset(token)


def subprocess_timeout(own_sec: float) -> tuple[float, bool]:
    """Combine a helper's own timeout (`0` = none) with the call deadline less the helper reserve.

    Returns `(timeout, deadline_bound)`; `deadline_bound` says the call
    deadline is the binding limit, so killing the helper at `timeout` raises
    `DeadlineExceeded`.
    """
    own = max(0.0, float(own_sec))
    left = helper_time_left()
    if left is None or (own > 0.0 and own < left):
        return own, False
    return left, True


def low_weight_share(own_sec: float) -> float:
    """A low-weight search budget (`0` = none) capped at half the time left before the call deadline.

    The exact stage that follows always gets the other half.
    """
    own = max(0.0, float(own_sec))
    left = remaining_sec()
    if left is None:
        return own
    return left / 2.0 if own <= 0.0 else min(own, left / 2.0)


class DeadlinePoll:
    """The call deadline for a long loop: `deadline` says whether one is set, `check()` raises once it passed.

    A loop without a deadline skips its polls by testing `deadline` once.
    """

    __slots__ = ("deadline",)

    def __init__(self) -> None:
        self.deadline = remaining_sec() is not None

    def check(self) -> None:
        """Raise `DeadlineExceeded` once the call deadline has passed."""
        remaining_sec()


# Not the in-process Desauto solver's own limit (IN_PROCESS_DESAUTO_MAX_DEGREE, 256, from the engine): this one
# decides where an exact stage runs under a deadline, that one which solver runs it.
IN_PROCESS_EXACT_MAX_DEGREE = 128
"""Largest width (code columns, vertices, or qubits) of an exact native stage run in process.

Under a deadline a wider Desauto stage runs as a killable helper process. A
stage of at most this width is short, so it stays in process and saves the
helper launch; the deadline is checked before and after it. An in-process
dense nauty search also stops at the deadline itself, between search-tree
nodes (Traces is not cut, so it runs to its end), and a wider graph is searched
in the helper, timer or not. The
CSS-logical kernels do not use this limit: under a deadline they always run as
a helper.
"""


def exact_stage_in_process(width: int) -> bool:
    """Whether an uninterruptible native stage of this width runs in process: no deadline, or a small width."""
    return remaining_sec() is None or int(width) <= IN_PROCESS_EXACT_MAX_DEGREE


@contextmanager
def own_deadline(timeout_sec: float | None) -> Iterator[bool]:
    """`call_deadline(timeout_sec)` that yields whether this call reports a passed deadline itself.

    A call with its own `timeout_sec` turns any passed deadline, its own or
    an enclosing caller's earlier one, into its timeout result. A call without
    one (`None` or `0`) lets `DeadlineExceeded` propagate to the
    enclosing caller.
    """
    token = _CALL_MEMORY_BUDGET.set([]) if _CALL_MEMORY_BUDGET.get() is None else None
    try:
        with call_deadline(timeout_sec):
            yield bool(timeout_sec)
    finally:
        if token is not None:
            _CALL_MEMORY_BUDGET.reset(token)


def call_memory_budget(measure: Callable[[], int]) -> int:
    """The memory budget of the current top-level call: `measure()` once per call, then reused.

    Outside a top-level call every request measures afresh.
    """
    cached = _CALL_MEMORY_BUDGET.get()
    if cached:
        return cached[0]
    value = int(measure())
    if cached is not None:
        cached.append(value)
    return value


def record_call_memory_budget(value: int) -> None:
    """Make `value`, a memory budget the current top-level call resolved, its budget for later stages."""
    cached = _CALL_MEMORY_BUDGET.get()
    if cached is not None:
        cached[:] = [int(value)]


def run_bounded(timeout_sec: float | None, run: Callable[[], T], on_timeout: Callable[[str], T]) -> T:
    """Run `run()` under `own_deadline`; a passed deadline it reports returns `on_timeout(message)`."""
    with own_deadline(timeout_sec) as own:
        try:
            return run()
        except DeadlineExceeded as exc:
            if not own:
                raise
            message = str(exc)
    # Outside the expired deadline: the callback may reduce or re-read its inputs.
    return on_timeout(message)


def default_low_weight_timeout() -> float:
    """The low-weight budget when the caller names none: half of the call's `timeout_sec`.

    Without a deadline it is `0.0`: no cutoff, the search stops at its own stop.
    """
    from .._defaults import low_weight_timeout

    bound = _DEADLINE.get()
    return low_weight_timeout(None if bound is None else bound[1])


def timeout_payload(message: str, timeout_sec: float | None) -> dict[str, object]:
    """`status="timeout"` with no group: the shape every route reports for a passed deadline."""
    return {
        "status": "timeout",
        "order": None,
        "generators": [],
        "generator_count": 0,
        "complete_code_automorphism_result": False,
        "return_code": 124,
        "timeout_sec": float(timeout_sec or 0.0),
        "message": message,
    }


__all__ = [
    "IN_PROCESS_EXACT_MAX_DEGREE",
    "DeadlineExceeded",
    "DeadlinePoll",
    "call_deadline",
    "call_memory_budget",
    "record_call_memory_budget",
    "default_low_weight_timeout",
    "exact_stage_in_process",
    "low_weight_share",
    "own_deadline",
    "remaining_sec",
    "run_bounded",
    "subprocess_timeout",
    "helper_time_left",
    "in_helper_reserve",
    "HELPER_RESERVE_FRACTION",
    "HELPER_RESERVE_MIN_SEC",
    "timeout_payload",
]
