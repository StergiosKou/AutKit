"""The certification attempt a search makes before its sampler runs.

Within its work caps (`search_policy`: `bz_max_combinations` for its BZ steps
together, `count_max_states` for the count), and under a timer within its
share of the low-weight time as well, the attempt tries, in order:

0. on a tripled code with a CSS presentation, BZ on its two classical sides
   paired into the Pauli classes (`css_bz`);
1. BZ on the code (`run_bz_feed`), stopping early once its projected
   enumeration cannot fit;
2. BZ reduced by the defining-row group, when unreduced BZ did not fit and that
   group is nontrivial (the reduction only shortens the enumeration, and the
   certificate stays as sound as plain BZ);
3. the weight-enumerator count (policy `count_certificate`, off by default),
   when the walked side (the smaller of the code and its dual) has at most
   `COUNT_MAX_DIMENSION` dimensions and the walk fits. Walking the code itself
   collects every codeword up to the frontier bound BZ found, so the classes
   are complete by enumeration; otherwise the exact distribution stays in the
   call's cache and certifies the sampler's classes later if they reach their
   counted sizes.

A certified attempt returns the classes it proved and nothing else; an
uncertified one returns no rows, so sampler rows never mix with a
certificate's classes. Every step is optional: a resource or helper failure
(plain BZ's included) is recorded in the disclosure and the sampler runs.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import cast

import numpy as np

from .._linalg.gf2_rref import PackedRankScan
from .._linalg.packing import PackedRows
from ..low_weight.bz_low_weight import BZ_TRANSPORT, run_bz_feed
from ..low_weight.weight_count import (
    COUNT_LW_MODE,
    COUNT_MAX_DIMENSION,
    COUNT_TRANSPORT,
    weight_distribution,
)
from ..runtime.deadline import DeadlineExceeded, call_deadline
from .search_policy import current_policy

# Under a timer, skip a walk whose estimated duration at this per-thread state
# rate exceeds COUNT_START_FACTOR times the remaining budget; without a timer,
# enforce `count_max_states` instead.
_COUNT_STATES_PER_SEC = 7.0e8
_COUNT_START_FACTOR = 4.0
# The count walk admits one worker per 2^16 states (`weight_count.cpp`); its chunks never admit fewer.
_COUNT_STATE_BITS_PER_WORKER = 16


def _count_workers(threads: int, walked: int) -> int:
    """The workers the native count walk runs for `threads` on a walk of 2^`walked` states."""
    from ..runtime._thread_budget import _resolve_worker_threads

    return min(_resolve_worker_threads(threads), max(1, (1 << int(walked)) >> _COUNT_STATE_BITS_PER_WORKER))


# Collected rows may take this share of the memory budget, and at most this many rows.
_COUNT_COLLECT_SHARE = 0.25
_COUNT_COLLECT_MAX_ROWS = 1 << 24


def _count_row_cap(budget_bytes: int, cols: int) -> int:
    """The rows the count may hold under `budget_bytes`: its share of the budget at about three copies per row (the
    rows, their keys and their sorted keys), and at most `_COUNT_COLLECT_MAX_ROWS`."""
    row_bytes = 8 * ((int(cols) + 63) // 64)
    return min(_COUNT_COLLECT_MAX_ROWS, int(int(budget_bytes) * _COUNT_COLLECT_SHARE) // max(1, 3 * row_bytes))


# Failures of a step beyond plain BZ, which the attempt records and passes over.
_OPTIONAL_ERRORS = (RuntimeError, MemoryError, OSError, ImportError)


class _Work:
    """The BZ combinations an attempt has left under its cap, and the time left under a timer (`seconds`, 0: none)."""

    def __init__(self, seconds: float, combinations: int) -> None:
        self.seconds = float(seconds)
        self.cap = int(combinations)  # 0: none
        self.spent = 0
        self.started = time.monotonic()

    @property
    def timed(self) -> bool:
        return self.seconds > 0.0

    def time_left(self) -> float:
        """Seconds left under the timer; infinite without one."""
        return self.seconds - (time.monotonic() - self.started) if self.timed else float("inf")

    def timeout(self, share: float = 1.0) -> float:
        """A BZ run's `timeout_sec`: `share` of the time left (at least 1 ms), or 0 (none) without a timer."""
        return max(self.time_left() * share, 1e-3) if self.timed else 0.0

    def combinations_left(self) -> int:
        """Combinations left under the cap (at least 1, since 0 is unbounded to BZ); 0 without a cap."""
        return max(self.cap - self.spent, 1) if self.cap > 0 else 0

    def exhausted(self) -> bool:
        return (self.cap > 0 and self.spent >= self.cap) or self.time_left() <= 0.0

    def charge(self, payload: Mapping[str, object]) -> None:
        self.spent += int(cast(int, payload.get("bz_combinations") or 0))


@dataclass
class Attempt:
    """What the attempt certified (`payload`, `rows`, `transport`), or `None`, and its disclosure."""

    payload: dict[str, object] | None
    rows: PackedRows | None
    transport: str | None
    disclosure: dict[str, object] = field(default_factory=dict)


def frontier_weight(rows: PackedRows, weights: np.ndarray, rank: int) -> int | None:
    """The heaviest weight of the lightest classes of `rows` that span rank `rank`, or `None`."""
    if rank <= 0:
        return 0
    scan = PackedRankScan(int(rows.words.shape[1]), target_rank=int(rank))
    for weight in np.unique(weights[weights > 0]):
        scan.add(rows.words[weights == weight])
        if scan.done:
            return int(weight)
    return None


def retained_classes(rows: PackedRows, *, rank: int, class_count: int) -> PackedRows | None:
    """The classes of complete rows up to the rank frontier, extended to `class_count` classes.

    `None` when the rows do not span rank `rank` or hold fewer than `class_count` classes.
    """
    weights = rows.hamming_weights()
    frontier = frontier_weight(rows, weights, rank)
    if frontier is None:
        return None
    classes = np.unique(weights[weights > 0])
    if class_count > 0:
        if int(classes.size) < int(class_count):
            return None  # the requested classes are not all among the rows
        frontier = max(frontier, int(classes[int(class_count) - 1]))
    keep = (weights > 0) & (weights <= frontier)
    order = np.argsort(weights[keep], kind="stable")
    return rows[np.flatnonzero(keep)[order]]


def _count_payload(
    rows: PackedRows, *, tb: int, rank: int, cols: int, disclosure: dict[str, object]
) -> dict[str, object]:
    """A producer payload claiming the counted classes complete (the finalizer checks the claim)."""
    weights = rows.hamming_weights()
    values, counts = np.unique(weights, return_counts=True)
    return {
        "status": "ok",
        "method": COUNT_LW_MODE,
        "low_weight_method": COUNT_LW_MODE,
        "rank": int(rank),
        "cols": int(cols),
        "tb": int(tb),
        "low_weight_used": True,
        "low_weight_stop_reason": "certified",
        "low_weight_result_transport": COUNT_TRANSPORT,
        "completion_attempted": True,
        "completion_exact": True,
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
        "weight_counts": {str(int(w)): int(c) for w, c in zip(values, counts, strict=True)},
        "count_certificate": disclosure,
    }


def count_attempt(
    matrix: np.ndarray,
    *,
    tb: int,
    rank: int,
    threads: int,
    memory_budget_mb: int,
    seconds: float,
    class_count: int,
    frontier_bound: int | None,
    stop_when_infeasible: bool,
) -> Attempt:
    """The count step: certified complete classes, or the distribution left in the call's cache."""
    from .binary_code_helpers import memory_budget_bytes

    metric = "tripled" if int(tb) == 3 else "hamming"
    cols = int(matrix.shape[1])
    length = cols // 3 * 2 if metric == "tripled" else cols
    # The walk takes the smaller of the code and its (symplectic) dual, as `weight_distribution` does.
    walked = min(int(rank), length - int(rank))
    disclosure: dict[str, object] = {"applied": False, "walked_dimension": walked}
    if walked > COUNT_MAX_DIMENSION:
        disclosure.update(reason=f"walked dimension {walked} above {COUNT_MAX_DIMENSION}", refused=True)
        return Attempt(None, None, None, disclosure)
    max_states = current_policy().count_cap(timed=seconds > 0.0)
    if max_states > 0 and (1 << walked) > max_states:
        disclosure.update(reason=f"walk of 2^{walked} states above count_max_states={max_states}", refused=True)
        return Attempt(None, None, None, disclosure)
    workers = _count_workers(threads, walked)
    projected = float(1 << walked) / (_COUNT_STATES_PER_SEC * workers)
    if seconds > 0.0 and projected > _COUNT_START_FACTOR * seconds:
        disclosure["reason"] = f"projected walk {projected:.3g} s does not fit {seconds:.3g} s"
        return Attempt(None, None, None, disclosure)
    max_rows = _count_row_cap(memory_budget_bytes(memory_budget_mb), cols)
    collect = -1
    if frontier_bound is not None and frontier_bound > 0:
        collect = int(frontier_bound) // 2 if metric == "tripled" else int(frontier_bound)
    started = time.monotonic()
    result = weight_distribution(
        matrix,
        metric=metric,
        threads=threads,
        memory_budget_mb=memory_budget_mb,
        timeout_sec=max(seconds, 1e-3) if seconds > 0.0 else 0.0,
        stop_when_infeasible=stop_when_infeasible,
        collect_weight=collect,
        max_collect_rows=max_rows,
    )
    disclosure.update(
        applied=True,
        status=result.status,
        walked=result.payload.get("walked"),
        collect_weight=collect,
        collected=result.collected,
        time_sec=time.monotonic() - started,
    )
    if result.distribution is None:
        return Attempt(None, None, None, disclosure)
    disclosure["distribution"] = result.distribution.disclosure()
    if not result.collected or result.rows is None:
        return Attempt(None, None, None, disclosure)
    nonzero_classes = sum(1 for weight, count in enumerate(result.distribution.counts) if weight and count)
    kept = retained_classes(result.rows, rank=int(rank), class_count=min(int(class_count), nonzero_classes))
    if kept is None:
        disclosure["reason"] = "the collected classes do not hold the requested classes"
        return Attempt(None, None, None, disclosure)
    disclosure["certified"] = True
    kept = _canonical_order(kept)
    return Attempt(
        _count_payload(kept, tb=tb, rank=rank, cols=cols, disclosure=disclosure), kept, COUNT_TRANSPORT, disclosure
    )


def _unique_union(parts: list[PackedRows], cols: int) -> PackedRows:
    """The distinct nonzero rows of `parts`, first occurrence kept."""
    rows = PackedRows.concat([part for part in parts if len(part)], cols) if parts else PackedRows.empty(cols)
    if not len(rows):
        return rows
    keys = rows.void_keys()
    _unique, first = np.unique(keys, return_index=True)
    rows = rows[np.sort(first)]
    return rows[rows.nonzero()]


def _canonical_order(rows: PackedRows) -> PackedRows:
    """`rows` sorted by weight, then by packed contents: the same rows give the same order whatever found them."""
    if len(rows) < 2:
        return rows
    order = np.lexsort((*(rows.words[:, i] for i in range(rows.words.shape[1] - 1, -1, -1)), rows.hamming_weights()))
    return rows[order]


# Doubling rounds in a row that add no row before the count search stops: the sampler cannot reach the missing words
# (random-GE returns basis-like rows, and closure keeps weights).
_COUNT_STALLED_ROUNDS = 4

# Sampler rounds the count search runs without a timer: each runs to the sampler's own stop, so the same rounds run
# on every machine, and a sampler that keeps finding rows cannot keep the search going.
_COUNT_UNTIMED_MAX_ROUNDS = 32


def count_search(
    matrix: np.ndarray,
    *,
    tb: int,
    rank: int,
    threads: int,
    memory_budget_mb: int,
    seconds: float,
    class_count: int,
    seed: int,
    sample: Callable[[float, int], PackedRows] | None,
    tmp_dir: str | None = None,
) -> tuple[dict[str, object], PackedRows]:
    """`low_weight_method="count"`: the exact distribution, then complete classes.

    The walk collects every codeword up to the frontier of the defining rows
    when it walks the code itself. Otherwise (the dual walked, or too many
    rows to collect) `sample(seconds, seed)` rounds of random-GE, each twice
    as long as the last and closed under the defining-row group, run until
    every retained class holds its counted size. Returns the payload (a
    completeness claim the finalizer checks against the counts, or rows
    found when time ran out) and the rows.

    The rows the rounds gather stay within `count_attempt`'s row cap (a
    quarter of the memory budget): a round that would pass it is not merged
    and the search stops with `low_weight_stop_reason="memory-budget"`.
    Without a timer at most `_COUNT_UNTIMED_MAX_ROUNDS` rounds run
    (`"round-cap"`).
    """
    from ..low_weight.weight_count import cached_hamming_counts
    from .._linalg.gf2_rref import gf2_rref_basis
    from .binary_code_helpers import memory_budget_bytes
    from .orbit_closure import close_rows, defining_group

    started = time.monotonic()
    cols = int(matrix.shape[1])

    def left() -> float:
        return float(seconds) - (time.monotonic() - started) if seconds > 0.0 else float("inf")

    defining = _unique_union([PackedRows.from_dense(np.asarray(matrix, dtype=np.uint8))], cols)
    bound = frontier_weight(defining, defining.hamming_weights(), rank)
    attempt = count_attempt(
        matrix,
        tb=tb,
        rank=rank,
        threads=threads,
        memory_budget_mb=memory_budget_mb,
        seconds=seconds,
        class_count=class_count,
        frontier_bound=bound,
        stop_when_infeasible=False,
    )
    disclosure = dict(attempt.disclosure)
    if attempt.payload is not None and attempt.rows is not None:
        return attempt.payload, attempt.rows
    if disclosure.get("refused") is True:
        # Refuse an explicit count when the walk exceeds its dimension or state cap.
        raise ValueError(f"low_weight_method='count' cannot walk this code: {disclosure['reason']}")
    rows = defining
    counted = None
    if "distribution" in disclosure:
        canonical = np.asarray(gf2_rref_basis(np.asarray(matrix, dtype=np.int8))[0], dtype=np.int8)
        counted = cached_hamming_counts(canonical, tripled=int(tb) == 3)
    rounds = 0
    # Without a timer only the walk's work cap can leave the classes uncounted.
    stop_reason = "timeout" if seconds > 0.0 else "projected-over-budget"
    if counted is not None and sample is not None:
        group: list[list[int]] | None = []
        if current_policy().orbit_closure:
            # Optional: bounded by the search's time and passed over when it fails.
            try:
                with call_deadline(max(left() / 4.0, 1e-3) if seconds > 0.0 else None):
                    group = defining_group(matrix, tb=int(tb), threads=int(threads), tmp_dir=tmp_dir)
            except DeadlineExceeded:
                disclosure["closure"] = "skipped: the defining-row group did not fit in a quarter of the time"
                group = []
            except _OPTIONAL_ERRORS as exc:
                disclosure["closure"] = f"skipped: {type(exc).__name__}: {str(exc)[:200]}"
                group = []
        closure_bytes = memory_budget_bytes(memory_budget_mb) // 4
        # The same cap `close_rows` applies within closure_bytes (three copies per row).
        max_rows = _count_row_cap(memory_budget_bytes(memory_budget_mb), cols)
        # A request for more classes than the code has means all of them.
        classes = sum(1 for k, v in counted.items() if k != "0" and int(v) > 0)
        slice_sec = 0.25
        stalled = 0
        while left() > 0.0 and stalled < _COUNT_STALLED_ROUNDS:
            if seconds <= 0.0 and rounds >= _COUNT_UNTIMED_MAX_ROUNDS:
                disclosure["reason"] = f"{rounds} sampler rounds, the most an untimed count search runs"
                stop_reason = "round-cap"
                break
            # Without a timer each round runs to the sampler's own stop (saturation), the same on every machine.
            round_sec = min(slice_sec, max(left(), 1e-3)) if seconds > 0.0 else 0.0
            found = sample(round_sec, (int(seed) + rounds) % (1 << 64))
            rounds += 1
            if len(rows) + len(found) > max_rows:
                # The union copies both: the round's rows are dropped and the rows so far kept.
                disclosure["reason"] = (
                    f"{len(rows)} rows and a round's {len(found)} would pass the {max_rows} rows a quarter of the "
                    "memory budget holds"
                )
                stop_reason = "memory-budget"
                del found
                break
            before = len(rows)
            rows = _unique_union([rows, found], cols)
            if group:
                rows = close_rows(rows, group, max_bytes=closure_bytes).rows
            stalled = stalled + 1 if len(rows) == before else 0
            kept = retained_classes(rows, rank=rank, class_count=min(class_count, classes))
            if kept is not None:
                weights = kept.hamming_weights()
                heaviest = int(weights.max()) if weights.size else 0
                sizes = dict(zip(*(v.tolist() for v in np.unique(weights, return_counts=True)), strict=True))
                # Every nonempty counted class up to the heaviest kept one, each whole.
                if all(
                    int(sizes.get(int(w), 0)) == int(c)
                    for w, c in ((int(k), int(v)) for k, v in counted.items())
                    if 0 < w <= heaviest and c > 0
                ):
                    disclosure.update(certified=True, rounds=rounds, time_sec=time.monotonic() - started)
                    kept = _canonical_order(kept)
                    return _count_payload(kept, tb=tb, rank=rank, cols=cols, disclosure=disclosure), kept
            slice_sec *= 2.0
        if stalled >= _COUNT_STALLED_ROUNDS:
            disclosure["reason"] = f"{stalled} sampler rounds in a row found no new row"
            stop_reason = "stalled"
    disclosure.update(certified=False, rounds=rounds, time_sec=time.monotonic() - started)
    kept = retained_classes(rows, rank=rank, class_count=class_count)
    out_rows = _canonical_order(rows if kept is None else kept)
    payload = _count_payload(out_rows, tb=tb, rank=rank, cols=cols, disclosure=disclosure)
    payload.update(
        low_weight_stop_reason=stop_reason,
        completion_exact=False,
        desauto_invariant_rows_complete=False,
        desauto_invariant_rows_scope="supplied_or_sampled_rows",
        desauto_invariant_reason_not_complete="the count search stopped before every retained class reached its count",
        result_truncated=True,
    )
    return payload, out_rows


def certification_attempt(
    matrix: np.ndarray,
    *,
    tb: int,
    rank: int,
    threads: int,
    memory_budget_mb: int,
    seconds: float,
    class_count: int,
    tmp_dir: str | None = None,
) -> Attempt:
    """BZ, then group-reduced BZ, then the count, within the policy's work caps and `seconds` (0: no timer).

    See the module docstring.
    """
    policy = current_policy()
    started = time.monotonic()
    work = _Work(seconds, policy.bz_cap(timed=float(seconds) > 0.0))

    def left() -> float:
        return work.time_left()

    disclosure: dict[str, object] = {"applied": True, "bz_max_combinations": work.cap}
    if left() <= 0.0:
        # An exhausted allowance runs nothing: zero would mean unbounded below.
        disclosure.update(certified=False, stop_reason="timeout")
        return Attempt(None, None, None, disclosure)
    css_side_failed = False
    frontier_bound: int | None = None
    if int(tb) == 3 and int(class_count) == 0 and policy.css_bz:
        from .css_bz import CSS_BZ_TRANSPORT, css_bz_attempt

        try:
            css_payload, css_rows, css_disclosure = css_bz_attempt(
                matrix,
                threads=threads,
                memory_budget_mb=memory_budget_mb,
                seconds=work.timeout(),
                combinations=work.combinations_left(),
                orbit_bz=policy.orbit_bz,
                tmp_dir=tmp_dir,
            )
        except _OPTIONAL_ERRORS as exc:
            css_payload, css_rows = None, None
            css_disclosure = {"applied": True, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        if css_disclosure.get("applied"):
            disclosure["css_bz"] = css_disclosure
        work.spent += int(cast(int, css_disclosure.get("combinations") or 0))
        if css_payload is not None and css_rows is not None:
            disclosure.update(
                certified=True, certificate="css-bz", combinations=work.spent, time_sec=time.monotonic() - started
            )
            return Attempt(css_payload, css_rows, CSS_BZ_TRANSPORT, disclosure)
        if css_disclosure.get("applied") is True and (
            css_disclosure.get("stop_reason") is not None
            or "did not certify" in str(css_disclosure.get("reason") or "")
            or "time cutoff" in str(css_disclosure.get("reason") or "")
        ):
            # A CSS side already failed BZ (and side-level orbit BZ when enabled) on a third of the columns:
            # plain tripled BZ on the full 3n-wide code is strictly harder, so skip straight to the optional count.
            css_side_failed = True
            disclosure.update(
                certified=False,
                stop_reason=css_disclosure.get("stop_reason")
                or ("timeout" if left() <= 0.0 else "projected-over-budget"),
                combinations=work.spent,
            )
            side_frontiers = css_disclosure.get("side_frontiers")
            if isinstance(side_frontiers, Mapping) and side_frontiers:
                best_side = max(int(cast(int, w)) for w in side_frontiers.values() if isinstance(w, int) and w > 0)
                if best_side > 0:
                    frontier_bound = 2 * best_side
    if not css_side_failed and work.exhausted():
        disclosure.update(
            certified=False,
            stop_reason="timeout" if left() <= 0.0 else "projected-over-budget",
            combinations=work.spent,
            time_sec=time.monotonic() - started,
        )
        return Attempt(None, None, None, disclosure)
    if not css_side_failed:
        try:
            payload, rows = run_bz_feed(
                matrix,
                tb=int(tb),
                threads=int(threads),
                memory_budget_mb=int(memory_budget_mb),
                low_weight_timeout_sec=work.timeout(),
                class_count=int(class_count),
                stop_when_infeasible=True,
                max_combinations=work.combinations_left(),
            )
        except _OPTIONAL_ERRORS as exc:
            # Plain BZ is optional too: the sampler runs, as it would without the attempt.
            disclosure.update(
                certified=False, error=f"{type(exc).__name__}: {str(exc)[:200]}", time_sec=time.monotonic() - started
            )
            return Attempt(None, None, None, disclosure)
        work.charge(payload)
        disclosure.update(
            certified=payload.get("bz_certified") is True,
            stop_reason=payload.get("low_weight_stop_reason"),
            combinations=work.spent,
        )
        if payload.get("bz_certified") is True:
            disclosure["certificate"] = "bz"
            disclosure["time_sec"] = time.monotonic() - started
            return Attempt(payload, rows, BZ_TRANSPORT, disclosure)
        target = payload.get("bz_target_weight")
        frontier_bound = int(target) if isinstance(target, int) and target > 0 else None
        if policy.bz_reuse:
            disclosure["partial_classes"] = remember_partial_classes(matrix, payload, rows)
        del rows
        orbit = None
        if policy.orbit_bz and not work.exhausted() and _images_could_fit(payload, work):
            try:
                orbit = _orbit_bz(
                    matrix,
                    tb=tb,
                    threads=threads,
                    memory_budget_mb=memory_budget_mb,
                    work=work,
                    class_count=class_count,
                    tmp_dir=tmp_dir,
                )
            except _OPTIONAL_ERRORS as exc:
                disclosure["orbit_bz"] = {"applied": True, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        if orbit is not None:
            disclosure["orbit_bz"] = orbit.disclosure
            disclosure["combinations"] = work.spent
            if orbit.payload is not None:
                disclosure.update(certified=True, certificate="orbit-bz", time_sec=time.monotonic() - started)
                return Attempt(orbit.payload, orbit.rows, BZ_TRANSPORT, disclosure)
            bound = orbit.disclosure.get("target_weight")
            if isinstance(bound, int) and bound > 0:
                frontier_bound = bound if frontier_bound is None else min(frontier_bound, bound)
        plain_projected = float(cast(float, payload.get("bz_projected_combinations") or 0.0))
        plain_combinations = float(cast(float, payload.get("bz_combinations") or 0.0))
        plain_elapsed = float(cast(float, payload.get("time_sec") or 0.0))
        plain_rate = (
            plain_combinations / plain_elapsed if plain_combinations >= 65536.0 and plain_elapsed >= 1e-3 else 0.0
        )
        remember_attempt_meta(
            matrix,
            None if disclosure.get("stop_reason") is None else str(disclosure["stop_reason"]),
            frontier_bound,
            projected_combinations=plain_projected,
            rate=plain_rate,
        )
    # The BZ steps are done: a seeded rerun later in the call shares what they left of the cap.
    remember_attempt_combinations(matrix, work.spent)
    if policy.count_certificate and left() > 0.0:
        try:
            counted = count_attempt(
                matrix,
                tb=tb,
                rank=rank,
                threads=threads,
                memory_budget_mb=memory_budget_mb,
                seconds=work.timeout(),
                class_count=class_count,
                frontier_bound=frontier_bound,
                stop_when_infeasible=True,
            )
        except _OPTIONAL_ERRORS as exc:
            counted = Attempt(None, None, None, {"applied": True, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        disclosure["count"] = counted.disclosure
        if counted.payload is not None:
            disclosure.update(certified=True, certificate="count", time_sec=time.monotonic() - started)
            return Attempt(counted.payload, counted.rows, COUNT_TRANSPORT, disclosure)
    disclosure["time_sec"] = time.monotonic() - started
    return Attempt(None, None, None, disclosure)


def lifted_certification_attempt(
    matrix: np.ndarray,
    *,
    rank: int,
    threads: int,
    memory_budget_mb: int,
    seconds: float,
    class_count: int,
    tmp_dir: str | None = None,
) -> Attempt:
    """The attempt for `[X|Z]` rows (tb=2), run on their tripled lift `[X|Z|X+Z]`.

    The lift is a linear isometry onto the tripled code that turns Pauli weight `w` into Hamming weight `2w`, so the
    classes a certificate proves complete there are complete Pauli-weight (block-support) classes of the `[X|Z]` code.
    Those are invariant under every qubit permutation and local Clifford that keeps the code, so under the
    two-block and qubit-permutation groups, and the lightest that span the code prove either group whole. The
    certified rows come back as their `[X|Z]` columns; the certificate stays the lift's, and the finalizer checks it
    on the lift (`completion._LiftedProofView`).
    """
    from ..low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

    attempt = certification_attempt(
        lift_symplectic_rows_to_tripled(matrix),
        tb=3,
        rank=rank,
        threads=threads,
        memory_budget_mb=memory_budget_mb,
        seconds=seconds,
        class_count=class_count,
        tmp_dir=tmp_dir,
    )
    disclosure = {**attempt.disclosure, "layout": "tripled-lift"}
    if attempt.payload is None or attempt.rows is None:
        return Attempt(attempt.payload, attempt.rows, attempt.transport, disclosure)
    payload, rows = from_tripled_lift(attempt.payload, attempt.rows, int(np.asarray(matrix).shape[1]))
    return Attempt(payload, rows, attempt.transport, disclosure)


def from_tripled_lift(
    payload: Mapping[str, object], rows: PackedRows, width: int
) -> tuple[dict[str, object], PackedRows]:
    """A run on the tripled lift of `[X|Z]` rows `width` columns wide, brought back to those rows.

    The rows keep their `[X|Z]` columns and the payload counts their Pauli weight. A run that claims its classes
    complete is marked certified on the lift, with the complete block-support scope: the certificate stays the
    lift's, and the finalizer checks it there. A stopped run's rows stay sampled rows.
    """
    from .completion import BLOCK_SUPPORT_COMPLETE_SCOPE, CERTIFIED_ON_TRIPLED_LIFT, _producer_claims_complete

    out_rows, half = rows.prefix(width), width // 2
    weights = PackedRows(out_rows.column_block(0, half) | out_rows.column_block(half, half), half).hamming_weights()
    values, counts = np.unique(weights[weights > 0], return_counts=True)
    out = dict(payload)
    out.update(
        {
            "tb": 2,
            "cols": width,
            "weight_counts": {str(int(w)): int(c) for w, c in zip(values, counts, strict=True)},
            "desauto_invariant_metric": "block-support",
            # The key the samplers set for the same lift.
            "lw_internal_search_representation": "tripled-isometry",
        }
    )
    if _producer_claims_complete(payload):
        out.update({CERTIFIED_ON_TRIPLED_LIFT: True, "desauto_invariant_rows_scope": BLOCK_SUPPORT_COMPLETE_SCOPE})
    return out, out_rows


def on_tripled_lift(
    matrix: np.ndarray, run: Callable[[np.ndarray], tuple[dict[str, object], PackedRows]]
) -> tuple[dict[str, object], PackedRows]:
    """`run` on the tripled lift `[X|Z|X+Z]` of `[X|Z]` rows (tb=2), its rows brought back by `from_tripled_lift`.

    An explicit `low_weight_method` (`"bz"`, `"count"`) runs here on the two-block layout, as the attempt does.
    """
    from ..low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

    if not isinstance(matrix, np.ndarray):
        raise ValueError("[X|Z] rows run on their tripled lift, which reads them dense; sparse input is not supported")
    payload, rows = run(lift_symplectic_rows_to_tripled(matrix))
    return from_tripled_lift(payload, rows, int(matrix.shape[1]))


def _partial_key(matrix: np.ndarray) -> tuple[str, str]:
    import hashlib

    from .._linalg.packing import pack_rows

    rows = np.ascontiguousarray(np.asarray(matrix, dtype=np.uint8))
    digest = hashlib.blake2b(pack_rows(rows).tobytes(), digest_size=20)
    digest.update(np.asarray(rows.shape, dtype=np.int64).tobytes())
    return "bz-partial-classes", digest.hexdigest()


def remember_partial_classes(matrix: np.ndarray, payload: Mapping[str, object], rows: PackedRows) -> dict[str, object]:
    """Keep, in the call's cache, the classes a stopped BZ run enumerated completely.

    BZ stopped with bound `LB` has produced every codeword of weight at most
    `LB - 1` (the bound's argument holds after every completed step) and
    kept those up to its target, so its rows of weight at most both are whole
    classes, unless it withheld its rows for memory; they are codewords of
    the code the run read. Returns the disclosure.
    """
    from .search_policy import call_cache

    certificate = payload.get("bz_certificate")
    weight = int(cast(int, certificate.get("certified_weight", 0))) if isinstance(certificate, Mapping) else 0
    raw_target = payload.get("bz_target_weight")
    target = int(cast(int, raw_target)) if raw_target is not None else -1
    if target >= 0:
        # Rows above the target were never kept, so no class above it is whole.
        weight = min(weight, target)
    if payload.get("bz_rows_withheld") is True:
        # The run kept rows it could not return for memory: the rows it returned hold no whole class.
        weight = 0
    weights = rows.hamming_weights()
    keep = (weights > 0) & (weights <= weight)
    exact = rows[np.flatnonzero(keep)]
    cache = call_cache()
    if cache is not None:
        cache[_partial_key(matrix)] = (weight, exact)
    return {"certified_weight": weight, "rows": int(len(exact)), "classes": int(np.unique(weights[keep]).size)}


def remember_attempt_combinations(matrix: np.ndarray, spent: int) -> None:
    """Keep, in the call's cache, the BZ combinations the attempt spent on this code (`attempt_combinations`)."""
    from .search_policy import call_cache

    cache = call_cache()
    if cache is not None:
        cache[("bz-attempt-combinations", _partial_key(matrix)[1])] = int(spent)


def remember_attempt_meta(
    matrix: np.ndarray,
    stop_reason: str | None,
    target_weight: int | None,
    *,
    projected_combinations: float = 0.0,
    rate: float = 0.0,
) -> None:
    """Keep, in the call's cache, the uncertified BZ attempt's stop reason, target weight, projection and rate."""
    from .search_policy import call_cache

    cache = call_cache()
    if cache is not None:
        cache[("bz-attempt-meta", _partial_key(matrix)[1])] = (
            stop_reason,
            target_weight,
            float(projected_combinations),
            float(rate),
        )


def attempt_meta(matrix: np.ndarray) -> tuple[str | None, int | None, float, float]:
    """The uncertified BZ attempt's `(stop_reason, target_weight, projected_combinations, rate)` for this code."""
    from .search_policy import call_cache

    cache = call_cache()
    found = None if cache is None else cache.get(("bz-attempt-meta", _partial_key(matrix)[1]))
    if isinstance(found, tuple) and len(found) == 4:
        return cast("tuple[str | None, int | None, float, float]", found)
    return None, None, 0.0, 0.0


def attempt_combinations(matrix: np.ndarray) -> int:
    """The BZ combinations the running call's certification attempt spent on this code; 0 when none ran."""
    from .search_policy import call_cache

    cache = call_cache()
    found = None if cache is None else cache.get(("bz-attempt-combinations", _partial_key(matrix)[1]))
    return int(cast(int, found)) if found is not None else 0


def carry_attempt(source: np.ndarray, target: np.ndarray) -> None:
    """Let a search of `target`, the dual of `source` its sampler chose, share the attempt `source` did not certify.

    The stopped run's rows are codewords of `source`, so `target` starts with
    no enumerated class; its seeded rerun has the combinations the attempt
    left (`attempt_combinations`). Nothing is kept when no attempt ran.
    """
    from .search_policy import call_cache

    cache = call_cache()
    if cache is None or partial_classes(source) is None:
        return
    cache[_partial_key(target)] = (0, PackedRows.empty(int(np.asarray(target).shape[1])))
    remember_attempt_combinations(target, attempt_combinations(source))


def partial_classes(matrix: np.ndarray) -> tuple[int, PackedRows] | None:
    """The classes `remember_partial_classes` kept for this code in the running call, with their weight bound."""
    from .search_policy import call_cache

    cache = call_cache()
    found = None if cache is None else cache.get(_partial_key(matrix))
    return cast("tuple[int, PackedRows] | None", found)


def _images_could_fit(payload: Mapping[str, object], work: _Work) -> bool:
    """Whether BZ with images could finish where plain BZ projected it would not.

    An image replaces an enumerated set, so the enumeration shrinks at most
    by the number of information sets; when the plain projection divided by
    that still needs more than twice the combinations left under the cap, or
    under a timer, at the rate plain BZ measured, more than twice the time
    left, the group cannot make the certificate fit.
    """
    if payload.get("low_weight_stop_reason") != "projected-over-budget":
        return True
    certificate = payload.get("bz_certificate")
    sets = len(certificate.get("information_sets", [])) if isinstance(certificate, Mapping) else 0
    if sets <= 1:
        return False
    projected = float(cast(float, payload.get("bz_projected_combinations") or 0))
    if work.cap > 0 and projected / sets > 2.0 * work.combinations_left():
        return False
    if not work.timed:
        return True
    combinations = float(cast(float, payload.get("bz_combinations") or 0))
    elapsed = float(cast(float, payload.get("time_sec") or 0.0))
    if combinations <= 0.0 or elapsed <= 0.0:
        return True
    rate = combinations / elapsed
    return projected / sets <= 2.0 * rate * max(work.time_left(), 0.0)


def _orbit_bz(
    matrix: np.ndarray,
    *,
    tb: int,
    threads: int,
    memory_budget_mb: int,
    work: _Work,
    class_count: int,
    tmp_dir: str | None,
) -> Attempt | None:
    """BZ reduced by the defining-row group; `None` when that group is unavailable or trivial."""
    from ..low_weight.bz_low_weight import bz_supports_images
    from .orbit_closure import defining_group

    if not bz_supports_images():
        return None
    started = time.monotonic()
    try:
        # Without a timer the group runs to completion, as the exact stage does.
        with call_deadline(work.timeout() if work.timed else None):
            generators = defining_group(matrix, tb=int(tb), threads=int(threads), tmp_dir=tmp_dir)
    except DeadlineExceeded:
        return Attempt(None, None, None, {"applied": False, "reason": "the defining-row group did not fit"})
    if not generators:
        return None
    spent = time.monotonic() - started
    if work.exhausted():
        return Attempt(None, None, None, {"applied": False, "reason": "the defining-row group used the time left"})
    payload, rows = run_bz_feed(
        matrix,
        tb=int(tb),
        threads=int(threads),
        memory_budget_mb=int(memory_budget_mb),
        low_weight_timeout_sec=work.timeout(),
        class_count=int(class_count),
        stop_when_infeasible=True,
        image_generators=generators,
        max_combinations=work.combinations_left(),
    )
    work.charge(payload)
    certificate = payload.get("bz_certificate")
    disclosure: dict[str, object] = {
        "applied": True,
        "group_generators": len(generators),
        "group_sec": spent,
        "image_sets": len(certificate.get("image_sets", [])) if isinstance(certificate, dict) else 0,
        "certified": payload.get("bz_certified") is True,
        "stop_reason": payload.get("low_weight_stop_reason"),
        "target_weight": payload.get("bz_target_weight"),
        "combinations": payload.get("bz_combinations"),
        "group_time_sec": spent,
        "time_sec": time.monotonic() - started,
    }
    if payload.get("bz_certified") is True:
        return Attempt(payload, rows, BZ_TRANSPORT, disclosure)
    return Attempt(None, None, None, disclosure)


__all__ = ["Attempt", "certification_attempt", "count_attempt", "count_search", "frontier_weight", "retained_classes"]
