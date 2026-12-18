"""Shared seed, timeout and retained-class defaults."""

from __future__ import annotations

DEFAULT_SEED = 7
"""Seed for every stochastic stage when the caller does not pass `seed`."""

DEFAULT_LOW_WEIGHT_CLASS_COUNT = 0
"""Default `low_weight_class_count`: keep the lightest whole classes that span the code."""

DEFAULT_TRACES_MIN_N = 256
"""Smallest code length `n` (coordinates or qubits) eligible for automatic `Traces` selection when `backend=None`."""

DEFAULT_TRACES_MIN_COLUMNS = 512
"""Smallest effective search width (`n` classical, `2n` two-block, `3n` tripled) for automatic `Traces` selection."""

DEFAULT_TIMEOUT_SEC = 30.0
"""Reference call deadline in seconds; public entry points default to `timeout_sec=None` (unbounded)."""


def low_weight_timeout(timeout_sec: float | None, low_weight_timeout_sec: float | None = None) -> float:
    """The low-weight search budget of a call: half of `timeout_sec` unless given explicitly.

    An explicit `low_weight_timeout_sec` is returned unchanged. Otherwise the
    budget is `timeout_sec / 2`, or `0.0` (no cutoff: the search stops at its
    own stop) when the call runs without a deadline. Under a deadline the
    search also never takes more than half of the time left
    (`autkit.runtime.deadline.low_weight_share`).
    """
    if low_weight_timeout_sec is not None:
        return low_weight_timeout_sec
    total = float(timeout_sec or 0.0)
    return total / 2.0 if total > 0.0 else 0.0


API_VERSION = 3
"""Version of the facade result schema; a reused autkit result must carry it."""
