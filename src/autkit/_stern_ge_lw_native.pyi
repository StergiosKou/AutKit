"""Typed surface for the optional Stern-GE low-weight nanobind extension."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

_MatrixLike = npt.NDArray[Any]

def default_memory_budget_bytes() -> int:
    """Return the shared default low-weight memory budget in bytes.

    About 75% of the memory available to the process (the tighter of
    available physical RAM and the cgroup-v2 `memory.max` headroom),
    MiB-aligned with a 64 MiB floor. Raises `RuntimeError` when a finite
    cgroup headroom cannot hold that floor. A positive
    `AUTKIT_MEMORY_BUDGET_MB` environment value overrides it.
    """

def plan_stern_ge_memory(
    rows: int,
    cols: int,
    rank: int,
    *,
    result_transport: int = ...,
    seed: int = ...,
    seed_count: int = ...,
    iter_count: int = ...,
    threads: int = ...,
    max_vectors: int = ...,
    memory_budget_mb: int = ...,
    unsafe_unbounded_memory: bool = ...,
    memory_guard_rows: int = ...,
    p1: int = ...,
    p2: int = ...,
    window: int = ...,
    windows_per_eval: int = ...,
    adaptive_window: bool = ...,
    window_target_matches: int = ...,
    pq_feasibility_bound: float = ...,
    unsafe_unbounded_work: bool = ...,
    prune_by_best: bool = ...,
    weight_floor: int = ...,
    weight_ceiling: int = ...,
    stab_trials: int = ...,
    stab_target: int = ...,
    unique_target: int = ...,
    unique_target_weight: int = ...,
    saturation_target: float = ...,
    saturation_min_hits: int = ...,
    windowed_hits: bool = ...,
    cc_confirmation_batches: int = ...,
    cc_restart_interval: int = ...,
    stable_cw: bool = ...,
    low_weight_class_count: int = ...,
    tb: int = ...,
    rank_aware_exit: bool = ...,
    input_rank: int = ...,
    low_weight_timeout_sec: float = ...,
    include_basis_rows: bool = ...,
    cc_walk: bool = ...,
    progress: bool = ...,
    rigorous_sampler: int = ...,
    rigorous_subset: int = ...,
    rigorous_window: int = ...,
    rigorous_deficiency_cap: int = ...,
    bound_target: float = ...,
    bound_stop: bool = ...,
    bound_data_slack: float = ...,
) -> dict[str, Any]:
    """Return the authoritative saturating native live-set plan without allocating a matrix.

    The plan includes input/RREF, bucket/subset, row-store, timeline/rank,
    result-transport, and JSON/Python payload-coexistence components.
    It raises before matrix materialization when the serial minimum cannot fit,
    so a caller can size a run without building the matrix. The search options
    have the meaning and default of `run_stern_ge_low_weight_packed`; the plan
    charges exactly the components that configuration would allocate.

    Args:
        rows: Row count of the matrix that would be searched. No array is allocated.
        cols: Column count of that matrix.
        rank: Rank of that matrix, which sets the RREF basis size the plan charges
            for.
        result_transport: How rows would leave the search: `0` for streamed/store output and
            `1` for packed rows (the default). Each charges a different
            result-side component.

    Returns:
        The per-component byte plan and its serial minimum.

    Raises:
        ValueError: When that minimum exceeds the resolved budget.
    """
    ...

def run_stern_ge_low_weight_packed(
    matrix: _MatrixLike,
    *,
    seed: int = ...,
    seed_count: int = ...,
    iter_count: int = ...,
    threads: int = ...,
    max_vectors: int = ...,
    memory_budget_mb: int = ...,
    unsafe_unbounded_memory: bool = ...,
    memory_guard_rows: int = ...,
    p1: int = ...,
    p2: int = ...,
    window: int = ...,
    windows_per_eval: int = ...,
    adaptive_window: bool = ...,
    window_target_matches: int = ...,
    pq_feasibility_bound: float = ...,
    unsafe_unbounded_work: bool = ...,
    prune_by_best: bool = ...,
    weight_floor: int = ...,
    weight_ceiling: int = ...,
    stab_trials: int = ...,
    stab_target: int = ...,
    unique_target: int = ...,
    unique_target_weight: int = ...,
    saturation_target: float = ...,
    saturation_min_hits: int = ...,
    windowed_hits: bool = ...,
    cc_confirmation_batches: int = ...,
    cc_restart_interval: int = ...,
    stable_cw: bool = ...,
    low_weight_class_count: int = ...,
    tb: int = ...,
    rank_aware_exit: bool = ...,
    input_rank: int = ...,
    low_weight_timeout_sec: float = ...,
    include_basis_rows: bool = ...,
    cc_walk: bool = ...,
    progress: bool = ...,
    rigorous_sampler: int = ...,
    rigorous_subset: int = ...,
    rigorous_window: int = ...,
    rigorous_deficiency_cap: int = ...,
    bound_target: float = ...,
    bound_stop: bool = ...,
    bound_data_slack: float = ...,
) -> tuple[dict[str, Any], npt.NDArray[Any]]:
    """
    Run the Stern-family low-weight search and return little-endian uint64-packed rows.

    `p1` and `p2` choose the two row-sum list sizes (`1,1` for Stern,
    larger values for generalized row-sum searches). `window` is the redundancy-window
    width whose XOR must vanish, and `windows_per_eval` samples multiple
    sliding windows per permutation/RREF evaluation. `adaptive_window` moves
    the effective window length in either direction to the length where
    expected matches are near `window_target_matches`. `prune_by_best` is
    fast for minimum-class searches and keeps equal-best rows, and should be
    disabled when retaining several weight classes. `weight_floor` and
    `weight_ceiling` are optional search-metric (block-support for `tb > 1`)
    weight filters.
    This is the low-level native helper: `low_weight_class_count` keeps the
    lowest discovered positive search-metric weight classes, with `0` keeping the
    lightest whole-class prefix spanning the input rank (rank-support frontier). Public Python adapters may further
    reduce stable runs to the rank-supporting auto frontier. The retained
    classes are reported through `retained_weight_classes`. `max_vectors` is a
    soft result-row budget that keeps retained classes whole. Independently,
    the finite memory planner may stop before a new row allocation and report
    `stern_memory_capacity_reached`; that result is explicitly incomplete.
    `stable_cw` stops after
    `stab_target` stable `stab_trials` batches. Under the opt-in
    `cc_walk=True` Canteaut-Chabaud walk, `cc_confirmation_batches` is the
    number of independent no-growth full-RREF batches required to accept that
    stop: `0` inherits `stab_target` and a larger request is clamped to it, so
    the control only lowers confirmation cost. `cc_restart_interval` is the
    walk's swap cadence between full random re-eliminations; `0` uses
    `max(64, 2 * rows)`. When `low_weight_class_count > 0`,
    the native helper prunes rows outside the retained class window before Python
    transfer and reports `native_stream_retention_enabled`,
    `native_stream_pruned_rows`, `native_stream_rows_seen_before_prune`, and
    `native_stream_max_rows_held`. When `threads > 1` and seed-level
    parallelism is not already consuming the worker budget, larger
    per-window Stern-family loops can use intra-seed workers; payloads
    report `stern_inner_threads` and `stern_inner_parallel_windows`.
    `memory_budget_mb=0` selects the RAM-derived native safety cap. A
    positive value is authoritative. Native allocation is unbounded only when
    zero is paired with the explicit `unsafe_unbounded_memory=True` opt-out.
    `pq_feasibility_bound` follows the same convention for birthday-match work:
    zero selects a finite automatic bound above which the requested `p1`/`p2`
    are refused before the search starts, a positive value is authoritative,
    and the guard is removed only when zero is paired with the explicit
    `unsafe_unbounded_work=True` opt-out.
    `tb` is the column block layout already present in `matrix`: 1 for flat
    rows, 2 for block-major `[X | Z]`, and 3 for block-major `[X | Z | X+Z]`;
    it controls the helper's block-support weight accounting.

    Args:
        matrix: Binary generator or check matrix with strict 0/1 values, passed
            without conversion. An RREF basis of its rowspace drives the search.
        seed: Base RNG seed for the permutation schedule. Default `7`.
        seed_count: Independently seeded searches run from `seed`, whose retained rows are
            unioned. `0` (the default) draws every evaluation from one shared
            counter seeded by `(seed, index)`, scheduled on one stream per
            resolved worker thread; `iter_count` is then the shared total.
        iter_count: Stern evaluations per seed, each one packed GE plus its windowed
            birthday match. Default `2**31 - 1`: unbounded, the time cutoff
            stops the search.
        threads: Worker budget; `0` (the default) resolves from the available CPUs.
            Seed-level parallelism is filled first, then intra-seed windows.
        max_vectors: Soft result-row budget; `0` (the default) is unbounded. Retained
            classes stay whole.
        memory_budget_mb: Admission and planning budget in MiB over the modeled native live
            set; `0` (the default) selects the finite RAM-derived safety cap. It
            refuses an infeasible plan and bounds the retained-row store. Process
            RSS can exceed it several-fold.
        unsafe_unbounded_memory: Paired with `memory_budget_mb=0`, remove the allocation bound
            entirely. Default `False`.
        memory_guard_rows: Row guard at which the heaviest whole classes are evicted, counted in
            rows. `0` (the default) places it an eighth below the budget-derived
            row capacity; an explicit guard can only lower it.
        p1: Rows combined on the left side of the two-list search. Default `1`, the
            classic Stern setting.
        p2: Rows combined on the right side of the two-list search. Default `1`.
        window: Redundancy-window width in bits whose XOR must vanish. Default `12`. The
            width is capped at one less than the free-column count; a width above
            63 skips the birthday match and sets `stern_window_exceeds_key_width`.
        windows_per_eval: Independent redundancy windows sampled per evaluation. Default `1`.
        adaptive_window: Move the effective window in either direction toward the length where
            expected matches are near `window_target_matches`. Default `False`.
        window_target_matches: Target list-match count for that adaptive control. Default `256`.
        pq_feasibility_bound: Ceiling on estimated birthday-match work per window; `0.0` (the
            default) selects a finite automatic bound.
        unsafe_unbounded_work: Paired with `pq_feasibility_bound=0.0`, remove that work bound
            entirely. Default `False`.
        prune_by_best: Skip a window's subset enumeration when its subset-size lower bound
            exceeds the current best weight. Default `True`; disable it when
            retaining several classes.
        weight_floor: Inclusive lower search-weight bound in the emitted metric; `0` (the
            default) is unbounded.
        weight_ceiling: Inclusive upper search-weight bound; `0` (the default) is unbounded.
        stab_trials: Evaluations in one stability batch. Default `0`.
        stab_target: Consecutive stable batches required before stopping. Default `0`.
        unique_target: Stop once the class at `unique_target_weight` holds this many distinct rows;
            `0` (the default) disables it. Needs `threads=1` and one merged store: several CC walks or seed
            streams are refused.
        unique_target_weight: Weight class that `unique_target` counts. Default `0`.
        saturation_target: Stop once the one-more test, summed over the retained classes (the lightest
            `low_weight_class_count`, or every class up to the rank frontier when that is `0`), falls below
            this; checked every `stab_trials` evaluations. A heuristic
            stop that assumes uniform sampling; several CC walks or seed streams merge their stores into one at
            every round and decide there (the rigorous sampler and `stable_cw` refuse it). Default `0.0` (off).
        saturation_min_hits: Hits every retained row of those classes needs before the saturation stop may
            fire, from 1 to 255; supplied rows start at 0 empirical hits and must gather this many hits too.
            Default `6`.
        windowed_hits: On a CC walk, count a row at most once per walk window for both saturation conditions
            (the per-row minimum and the one-more test's hits). Default `True`.
        cc_confirmation_batches: CC1 walk confirmation batches, described above. Default `0`.
        cc_restart_interval: CC1 walk restart interval, described above. Default `0`.
        stable_cw: Enable the stable-codeword stopping policy. Default `False`.
        low_weight_class_count: Lowest positive classes to retain; `0` keeps the lightest whole-class
            prefix spanning the input rank (rank-support frontier). Default `1`.
        tb: Column block layout, as described above. Default `1`.
        rank_aware_exit: Permit rank-support completion evidence to stop the search early. It is
            evaluated at stability batches (requires `stable_cw`) for
            `low_weight_class_count > 0` and stops once the lightest class spans
            `input_rank`. Default `False`.
        input_rank: Rank target for the rank-support frontier, stability window and
            rank-aware exit; `0` (the default) computes it from the basis.
        low_weight_timeout_sec: Absolute search duration in seconds; defaults to the shared
            low-weight time cutoff and `0.0` is unbounded.
        include_basis_rows: Include the verified generator-basis rows in the retained frontier.
            Default `True`.
        cc_walk: Use the opt-in Canteaut-Chabaud walk in place of a fresh random RREF
            per trial (the Python `geUpdate="cc1"` method parameter). Default `False`.
        progress: Draw a throttled progress bar on stderr. Default `False`.

    Returns:
        The payload and the retained rows as a read-only `(rows, words)`
        array of little-endian uint64 words (column `c` is bit `c % 64` of
        word `c // 64`), handed over without a copy. The payload gives the
        word count as `packed_row_words` and reports the resolved options,
        `retained_weight_classes`, the `native_stream_*` and `stern_inner_*`
        diagnostics, and `stern_memory_capacity_reached` when the planner
        stopped early.
    """
    ...

def run_stern_ge_low_weight_packed_input(
    words: npt.NDArray[Any],
    cols: int,
    *,
    seed: int = ...,
    seed_count: int = ...,
    iter_count: int = ...,
    threads: int = ...,
    max_vectors: int = ...,
    memory_budget_mb: int = ...,
    unsafe_unbounded_memory: bool = ...,
    memory_guard_rows: int = ...,
    p1: int = ...,
    p2: int = ...,
    window: int = ...,
    windows_per_eval: int = ...,
    adaptive_window: bool = ...,
    window_target_matches: int = ...,
    pq_feasibility_bound: float = ...,
    unsafe_unbounded_work: bool = ...,
    prune_by_best: bool = ...,
    weight_floor: int = ...,
    weight_ceiling: int = ...,
    stab_trials: int = ...,
    stab_target: int = ...,
    unique_target: int = ...,
    unique_target_weight: int = ...,
    saturation_target: float = ...,
    saturation_min_hits: int = ...,
    windowed_hits: bool = ...,
    cc_confirmation_batches: int = ...,
    cc_restart_interval: int = ...,
    stable_cw: bool = ...,
    low_weight_class_count: int = ...,
    tb: int = ...,
    rank_aware_exit: bool = ...,
    input_rank: int = ...,
    low_weight_timeout_sec: float = ...,
    include_basis_rows: bool = ...,
    cc_walk: bool = ...,
    progress: bool = ...,
    rigorous_sampler: int = ...,
    rigorous_subset: int = ...,
    rigorous_window: int = ...,
    rigorous_deficiency_cap: int = ...,
    bound_target: float = ...,
    bound_stop: bool = ...,
    bound_data_slack: float = ...,
) -> tuple[dict[str, Any], npt.NDArray[Any]]:
    """Run `run_stern_ge_low_weight_packed` on rows that arrive packed.

    Args:
        words: C-contiguous `(rows, ceil(cols / 64))` uint64 array, passed
            without conversion: column `c` of a row is bit `c % 64` of word
            `c // 64`, and bits past `cols` must be zero.
        cols: Column count of the packed rows.

    Returns:
        The payload and the packed rows of `run_stern_ge_low_weight_packed`.

    Raises:
        ValueError: When the word count does not match `cols` or a row sets
            a bit past its last column.
    """
    ...

def run_stern_ge_low_weight_store(
    matrix: _MatrixLike,
    output_path: str,
    *,
    seed: int = ...,
    seed_count: int = ...,
    iter_count: int = ...,
    threads: int = ...,
    max_vectors: int = ...,
    memory_budget_mb: int = ...,
    unsafe_unbounded_memory: bool = ...,
    memory_guard_rows: int = ...,
    p1: int = ...,
    p2: int = ...,
    window: int = ...,
    windows_per_eval: int = ...,
    adaptive_window: bool = ...,
    window_target_matches: int = ...,
    pq_feasibility_bound: float = ...,
    unsafe_unbounded_work: bool = ...,
    prune_by_best: bool = ...,
    weight_floor: int = ...,
    weight_ceiling: int = ...,
    stab_trials: int = ...,
    stab_target: int = ...,
    unique_target: int = ...,
    unique_target_weight: int = ...,
    saturation_target: float = ...,
    saturation_min_hits: int = ...,
    windowed_hits: bool = ...,
    cc_confirmation_batches: int = ...,
    cc_restart_interval: int = ...,
    stable_cw: bool = ...,
    low_weight_class_count: int = ...,
    tb: int = ...,
    rank_aware_exit: bool = ...,
    input_rank: int = ...,
    low_weight_timeout_sec: float = ...,
    include_basis_rows: bool = ...,
    cc_walk: bool = ...,
    progress: bool = ...,
    rigorous_sampler: int = ...,
    rigorous_subset: int = ...,
    rigorous_window: int = ...,
    rigorous_deficiency_cap: int = ...,
    bound_target: float = ...,
    bound_stop: bool = ...,
    bound_data_slack: float = ...,
) -> dict[str, Any]:
    """Run Stern-family search and stream a packed `.cw.npz` store in C++.

    No row list or packed row byte string is returned, so this path avoids
    Python row transfer when callers only need a reversible store. The native
    writer packs rows into a small per-row buffer before writing `packed.npy`.
    The search options have the meaning and default of
    `run_stern_ge_low_weight_packed`.

    Args:
        matrix: Binary generator or check matrix with strict 0/1 values, passed
            without conversion.
        output_path: Destination `.cw.npz` path the native writer streams into.

    Returns:
        The payload with `codeword_output_*` store metadata and the same
        `stern_inner_*` diagnostics as the row-returning helper.
    """
    ...

def run_stern_ge_low_weight_store_packed_input(
    words: npt.NDArray[Any],
    cols: int,
    output_path: str,
    *,
    seed: int = ...,
    seed_count: int = ...,
    iter_count: int = ...,
    threads: int = ...,
    max_vectors: int = ...,
    memory_budget_mb: int = ...,
    unsafe_unbounded_memory: bool = ...,
    memory_guard_rows: int = ...,
    p1: int = ...,
    p2: int = ...,
    window: int = ...,
    windows_per_eval: int = ...,
    adaptive_window: bool = ...,
    window_target_matches: int = ...,
    pq_feasibility_bound: float = ...,
    unsafe_unbounded_work: bool = ...,
    prune_by_best: bool = ...,
    weight_floor: int = ...,
    weight_ceiling: int = ...,
    stab_trials: int = ...,
    stab_target: int = ...,
    unique_target: int = ...,
    unique_target_weight: int = ...,
    saturation_target: float = ...,
    saturation_min_hits: int = ...,
    windowed_hits: bool = ...,
    cc_confirmation_batches: int = ...,
    cc_restart_interval: int = ...,
    stable_cw: bool = ...,
    low_weight_class_count: int = ...,
    tb: int = ...,
    rank_aware_exit: bool = ...,
    input_rank: int = ...,
    low_weight_timeout_sec: float = ...,
    include_basis_rows: bool = ...,
    cc_walk: bool = ...,
    progress: bool = ...,
    rigorous_sampler: int = ...,
    rigorous_subset: int = ...,
    rigorous_window: int = ...,
    rigorous_deficiency_cap: int = ...,
    bound_target: float = ...,
    bound_stop: bool = ...,
    bound_data_slack: float = ...,
) -> dict[str, Any]:
    """Run `run_stern_ge_low_weight_store` on rows that arrive packed.

    Args:
        words: Packed rows, as for `run_stern_ge_low_weight_packed_input`.
        cols: Column count of the packed rows.
        output_path: Destination `.cw.npz` path the native writer streams into.

    Returns:
        The payload of `run_stern_ge_low_weight_store`.
    """
    ...

def rigorous_trial_probe(
    words: npt.NDArray[np.uint64],
    cols: int,
    *,
    tb: int,
    sampler: int,
    subset: int = ...,
    window: int = ...,
    p1: int = ...,
    p2: int = ...,
    deficiency_cap: int = ...,
    weight_cap: int = ...,
    seed: int = ...,
    index: int = ...,
) -> dict[str, Any]:
    """Run one rigorous-sampler trial and return its coordinate parts, produced rows and per-weight detections."""

def rigorous_detection_probability(n: int, s1: int, s2: int, l: int, p1: int, p2: int, w: int) -> float:  # noqa: E741
    """A lower bound, within a relative 1e-9, on the probability that one rigorous trial detects a weight-w codeword."""
