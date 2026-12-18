"""Stern low-weight search through the native packed-row kernel.

Each evaluation matches subset sums on a redundancy window.
"""

from __future__ import annotations

import math
import operator
import time
from collections.abc import Mapping
from typing import Any, cast

import numpy as np

from .._defaults import DEFAULT_SEED
from .._linalg.gf2_rref import gf2_rref_basis
from .._linalg.packing import PackedRows
from ..automorphism._value_contract import normalize_json_value
from ..automorphism.binary_code_helpers import (
    _nonnegative_finite_real,
    _nonnegative_index,
    _positive_index,
    _strict_bool,
    default_memory_budget_bytes,
)
from ..automorphism.direct_sum import _unpack_int_rows
from ..automorphism.plan import PreparedCode, ThreadBudget
from ..automorphism.preparation import _sparse_packed_rref
from ..bindings._runtime import (
    STERN_NATIVE_NOT_BUILT,
    call_native_extension,
    load_native,
)
from ..matrix_io import _is_scipy_sparse, as_bin_matrix
from ..runtime.matrix_runtime_io import _pack_csr_words
from ..runtime._thread_budget import _resolve_worker_threads, _thread_count_control
from ._low_weight_common import (
    DEFAULT_LOW_WEIGHT_STAB_TRIALS,
    DEFAULT_SATURATION_MIN_HITS,
    DEFAULT_WINDOWED_HITS,
    bound_stop_requested,
    resolve_saturation_target,
    EXHAUSTIVE_MAX_RANK,
    LOW_WEIGHT_TRANSPORT_NOT_EXECUTED,
    _as_bool,
    _completion_combination_limit,
    _default_iter_count_for_shape,
    _finish_native_low_weight_payload,
    _param_value,
    _seed_list,
    _verify_rows,
    attach_diagnostics_level,
    attach_validation_level,
    canonical_ge_update,
    effective_low_weight_timeout,
    native_seeds_run,
    resolve_generation_validation,
    revoke_truncated_completion_claims,
    validate_sparse_tb_layout,
    validate_tb_layout,
)
from .finalization import (
    _finish_verified_search,
    completion_fits,
    _fused_candidates_from_packed,
    _fused_candidates_from_rows,
    _fused_row_views,
    _metric_row_weights,
    resolve_diagnostics,
    resolve_weight_metric,
)
from .symplectic_representation import lift_symplectic_rows_to_tripled

# Stern trials use uniform column permutations, grouped by qubit at tb > 1.
# p1, p2 and window select the subset sizes and redundancy match.
STERN_LW_MODES = frozenset({"stern"})
_STERN_NATIVE_KEY_WIDTH_BITS = 63
"""Widest redundancy window the native Stern kernel packs into a 64-bit key."""


STERN_GE_DEFAULT_PARAMS: dict[str, int | float | bool] = {
    "p1": 1,
    "p2": 1,
    "window": 12,
    "windowsPerEval": 1,
    "adaptiveWindow": False,
    "windowTargetMatches": 256,
    "pruneByBest": True,
}

STERN_PARAM_KEYS: frozenset[str] = frozenset(STERN_GE_DEFAULT_PARAMS) | frozenset(
    {
        "autkitCompleteCombinationLimit",
        "autkitCompleteRank",
        "ccConfirmationBatches",
        "ccRestartInterval",
        "geUpdate",
        "includeBasisRows",
        "inputRank",
        "saturationTarget",
        "saturationMinHits",
        "windowedHits",
        "pqFeasibilityBound",
        "rankAwareExit",
        "rigorousSampler",
        "rigorousSubset",
        "rigorousWindow",
        "rigorousDeficiencyCap",
        "boundTarget",
        "boundStop",
        "boundDataSlack",
        "uniqueTarget",
        "uniqueTargetWeight",
        "weightCeiling",
        "weightFloor",
        "weightMetric",
    }
)


_STERN_POSITIVE_INTEGER_PARAMS = frozenset({"windowsPerEval", "windowTargetMatches"})
_STERN_NONNEGATIVE_INTEGER_PARAMS = frozenset(
    {
        "rigorousSubset",
        "rigorousWindow",
        "rigorousDeficiencyCap",
        "autkitCompleteCombinationLimit",
        "autkitCompleteRank",
        "ccConfirmationBatches",
        "ccRestartInterval",
        "inputRank",
        "p1",
        "p2",
        "uniqueTarget",
        "uniqueTargetWeight",
        "weightCeiling",
        "weightFloor",
        "window",
    }
)
_STERN_BOOLEAN_PARAMS = frozenset(
    {
        "adaptiveWindow",
        "includeBasisRows",
        "pruneByBest",
        "rankAwareExit",
        "boundStop",
        "windowedHits",
    }
)
_STERN_NONNEGATIVE_REAL_PARAMS = frozenset({"saturationTarget", "pqFeasibilityBound", "boundTarget", "boundDataSlack"})
RIGOROUS_SAMPLERS: dict[str, int] = {"ge": 1, "stern": 2}
_RIGOROUS_ONLY_KEYS = frozenset(
    {"rigorousSubset", "rigorousWindow", "rigorousDeficiencyCap", "boundTarget", "boundStop", "boundDataSlack"}
)
"""`rigorousSampler` values: the subset trial of the rigorous miss-probability bound (GE, or Stern's split)."""
DEFAULT_BOUND_TARGET = 0.01
"""`boundTarget` of a rigorous search that sets none: the bound it reports reaching (and, with boundStop, stops at)."""


def separate_stern_stores(seed_count: int, params: Mapping[str, Any] | None, *, threads: int | None = None) -> bool:
    """Whether a Stern search keeps several stores: CC walks (with no explicit count, 16) or explicit seed streams.

    The saturation stop runs such a search in rounds merged into one store (the native epoch lane); the unique-count
    stop, and the saturation stop on the rigorous sampler's walks, still need one store and refuse it. On the
    rigorous sampler with automatic seed count (`seed_count == 0`), C++ runs one CC walk per worker, so
    `threads == 1` keeps one merged store.
    """
    cc_walk = canonical_ge_update((params or {}).get("geUpdate", "uniform")) == "cc1"
    if int(seed_count) == 0 and cc_walk and (params or {}).get("rigorousSampler") is not None and threads == 1:
        return False
    return int(seed_count) > 1 or (int(seed_count) == 0 and cc_walk)


def validate_stern_stops(
    params: Mapping[str, Any], *, seed_count: int | None, threads: int | None = None, stable_cw: bool = False
) -> None:
    """Refuse the Stern stop combinations the native search refuses, before any search runs.

    Mirrors the native checks so a request is refused whether or not a
    certification attempt answers it first: the rigorous controls (a bound stop
    whose target does not exceed its confidence slack), a unique-count stop
    off one worker (checked when `threads` is given), the rigorous sampler
    with explicit seed streams, and a unique-count stop (or the rigorous sampler's saturation stop)
    over several stores (`separate_stern_stores`); the saturation stop otherwise runs such a search
    in rounds merged into one store.
    """
    _rigorous_native_controls(params)
    unique = int(params.get("uniqueTarget", 0) or 0)
    if unique > 0 and threads is not None and (int(threads) != 1 or int(params.get("uniqueTargetWeight", 0) or 0) < 1):
        raise ValueError(
            "low_weight_params['uniqueTarget'] needs threads=1 and a positive low_weight_params['uniqueTargetWeight']"
        )
    seeds = int(seed_count or 0)
    if params.get("rigorousSampler") is not None and seeds != 0:
        raise ValueError(
            "the rigorous sampler credits one indexed trial sequence; it needs seed_count=0 (the shared counter, or "
            "the CC walks' shared restart counter)"
        )
    saturates = float(params.get("saturationTarget", 0.0) or 0.0) > 0.0
    stops = int(params.get("uniqueTarget", 0) or 0) > 0 or (
        saturates and _keeps_separate_stores(params, stable_cw=stable_cw)
    )
    separate = separate_stern_stores(seeds, params, threads=threads)
    if separate and seeds == 0 and params.get("rigorousSampler") is not None and threads is None:
        # Without a resolved worker count, wait until the native call resolves threads.
        return
    if stops and separate:
        raise ValueError(
            "low_weight_params['uniqueTarget'], and low_weight_params['saturationTarget'] with the rigorous sampler "
            "or a stab_target stop, need one merged Stern store: several CC walks or seed streams keep separate "
            "stores; use one walk or stream (engine_options={'stern_seed_count': 1})"
        )


def stable_cw_implied(params: Mapping[str, Any], *, stab_target: int | None, low_weight_class_count: int) -> bool:
    """Whether the stability resolution will run the stable-codeword stop.

    It mirrors the resolution after the default stop is chosen, taking stability batches to run (a saturation stop
    gives them): with no stab_target the stop stays off; a zero target turns it on only for rankAwareExit at class
    count zero (as a target of 5); a positive one turns it on. `stab_target` is the resolved target, None when the
    call gave none.
    """
    if stab_target is None:
        return False
    if int(stab_target) <= 0:
        return int(low_weight_class_count) == 0 and _as_bool(params.get("rankAwareExit"), default=False)
    return True


def _keeps_separate_stores(params: Mapping[str, Any], *, stable_cw: bool) -> bool:
    """Whether several Stern stores stay separate instead of merging in rounds: the rigorous sampler credits its walks'
    restarts as one sequence, and the stable-codeword stop (`stable_cw`, from stable_cw_implied) keeps a monitor, and a
    CC walk's confirmation, per stream."""
    return params.get("rigorousSampler") is not None or bool(stable_cw)


def apply_default_saturation(
    params_eff: dict[str, Any], *, trial_budget: bool, separate_stores: bool, stable_cw: bool = False
) -> None:
    """Resolve `saturationTarget` once the search's own cutoff `lowWeightTimeoutSec` is known.

    Several stores (`separate_stern_stores`) take the stop in rounds merged into one store, except on the rigorous
    sampler and with the stable-codeword stop (`_keeps_separate_stores`), which keep their own stops there.
    """
    params_eff["saturationTarget"] = resolve_saturation_target(
        params_eff,
        trial_budget=trial_budget,
        fixed_duration=separate_stores and _keeps_separate_stores(params_eff, stable_cw=stable_cw),
    )


def _saturation_min_hits(value: object) -> int:
    """The saturationMinHits parameter: an exact int from 1 to 255."""
    from ..automorphism._value_contract import _exact_int

    return _exact_int(value, name="saturationMinHits", minimum=1, maximum=255)


# Independent CC walks per search: the native kCcWalkCount.
_CC_WALK_COUNT = 16


def is_stern_ge_mode(mode: object) -> bool:
    """Return true for the Stern low-weight mode (spelled exactly, as every selector)."""
    return str(mode) in STERN_LW_MODES


def _positive_thread_field(payload: Mapping[str, object], key: str, fallback: int) -> int:
    """Read one native thread-budget field without accepting bogus telemetry."""
    raw = payload.get(key)
    if raw is None:
        return max(1, int(fallback))
    if isinstance(raw, bool):
        raise RuntimeError(f"native Stern payload has invalid {key} telemetry")
    try:
        value = int(raw)
    except (TypeError, ValueError) as ex:
        raise RuntimeError(f"native Stern payload has invalid {key} telemetry") from ex
    if value < 1:
        raise RuntimeError(f"native Stern payload has invalid {key} telemetry")
    return value


def _stern_thread_budget(
    payload: Mapping[str, object],
    *,
    requested_threads: int,
    seed_count: int,
) -> ThreadBudget:
    """Resolve one authoritative phased budget for the native search."""
    requested = int(requested_threads)
    fallback_total = _resolve_worker_threads(requested)
    total = _positive_thread_field(payload, "thread_budget_total", fallback_total)
    fallback_seed_workers = min(total, max(1, int(seed_count)))
    # The phase-specific ceiling is authoritative when present.
    seed_workers_fallback = fallback_seed_workers
    if payload.get("thread_budget_seed_workers") is None:
        seed_workers_fallback = _positive_thread_field(
            payload,
            "effective_threads",
            fallback_seed_workers,
        )
    seed_workers = _positive_thread_field(
        payload,
        "thread_budget_seed_workers",
        seed_workers_fallback,
    )
    inner_workers = _positive_thread_field(
        payload,
        "thread_budget_inner_workers",
        total if seed_workers == 1 else 1,
    )
    if seed_workers * inner_workers > total:
        raise RuntimeError("native Stern payload nests seed_workers * inner_workers beyond its thread total")
    return ThreadBudget(
        total=total,
        seed_workers=seed_workers,
        inner_workers=inner_workers,
    )


def _stern_seed_candidate_block(
    generator: np.ndarray | PackedRows,
    keep_mask: np.ndarray,
    *,
    cols: int,
) -> np.ndarray | PackedRows:
    """Return selected seed-frontier rows as one owner or a view, in the generator's form.

    The native Stern kernel inserts supplied generator rows into its bounded
    packed store. The Python adapter also uses this block when search pruning
    may discard heavier seed classes needed by the public rank-support
    frontier. This path avoids one allocation per row and reuses `generator`
    when every row is selected.
    """

    keep = np.asarray(keep_mask, dtype=np.bool_).reshape(-1)
    if int(keep.shape[0]) != int(generator.shape[0]):
        raise ValueError("internal Stern seed mask does not match generator rows")
    kept = int(np.count_nonzero(keep))
    if kept == 0:
        return np.zeros((0, int(cols)), dtype=np.int8)
    if kept == int(generator.shape[0]):
        return generator
    if isinstance(generator, PackedRows):
        return generator[keep]
    return np.ascontiguousarray(generator[keep], dtype=np.int8)


def _packed_sparse_rows(csr: Any) -> PackedRows:
    """The rows of a canonical binary CSR matrix, packed without a dense copy."""
    return PackedRows(_pack_csr_words(csr), int(csr.shape[1]))


def _lift_sparse_symplectic_rows_to_tripled(csr: Any) -> PackedRows:
    """`lift_symplectic_rows_to_tripled` of canonical binary CSR `[X | Z]` rows, packed."""
    from scipy import sparse  # type: ignore[import-untyped]

    n = int(csr.shape[1]) // 2
    sum_block = (csr[:, :n] + csr[:, n:]).tocsr()
    sum_block.data = np.asarray(sum_block.data, dtype=np.uint8) & np.uint8(1)
    sum_block.eliminate_zeros()
    return _packed_sparse_rows(sparse.hstack([csr, sum_block], format="csr"))


def _stern_ge_lw_native_module():
    module = load_native("_stern_ge_lw_native")
    if module is None:
        raise ImportError(STERN_NATIVE_NOT_BUILT)
    return module


STERN_UNBOUNDED_ITER_COUNT = (1 << 31) - 1
"""Per-seed evaluation budget when only the time cutoff should stop Stern."""


def _merged_stern_params(
    *,
    params: dict[str, Any] | None,
    trials: int | None,
    threads: int,
    rank: int,
    cols: int,
    tb: int = 1,
    low_weight_class_count: int = 0,
    min_row_weight: int = 0,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(params or {})
    # `weightMetric` is a Python-tail knob (class grouping/stopping/completion
    # metric) with no native counterpart, so strip it before the merged
    # dict is forwarded to the C++ Stern helper.
    merged.pop("weightMetric", None)
    window_explicit = "window" in merged
    adaptive_window_explicit = "adaptiveWindow" in merged
    prune_by_best_explicit = "pruneByBest" in merged
    trials_explicit = trials is not None
    weight_bounds_explicit = "weightCeiling" in merged or "weightFloor" in merged
    one_class_prefix_requested = max(0, int(low_weight_class_count)) == 1
    for key, value in STERN_GE_DEFAULT_PARAMS.items():
        merged.setdefault(key, value)
    # When neither `window` nor `adaptiveWindow` is specified, size the birthday
    # window adaptively against L1*L2 so small/medium codes are not starved by a
    # fixed 12-bit window and larger (p1, p2) runs scale their buckets up.
    if not window_explicit and not adaptive_window_explicit:
        merged["adaptiveWindow"] = True
    # The automatic wide-input ceiling prunes stochastic rows at twice the
    # lightest generator weight. Keep generator seeds separately for spanning.
    # Explicit weight bounds apply to both rows and seeds.
    if not weight_bounds_explicit and one_class_prefix_requested and int(cols) >= 1024 and int(min_row_weight) > 0:
        merged["weightCeiling"] = 2 * int(min_row_weight)
        merged["sternWeightCeilingAuto"] = True
    if not one_class_prefix_requested and not prune_by_best_explicit:
        merged["pruneByBest"] = False
    if trials_explicit:
        merged["iterCount"] = max(1, int(trials))
    else:
        # The time cutoff is the default stop, or the cap of the default saturation stop (apply_default_saturation).
        merged["iterCount"] = STERN_UNBOUNDED_ITER_COUNT
    merged.setdefault("nThreads", int(threads))
    limit = stern_window_limit(rank=int(rank), search_cols=int(cols), tb=int(tb))
    if window_explicit:
        refuse_unhostable_stern_window(merged, rank=int(rank), search_cols=int(cols), tb=int(tb))
    else:
        # The default window adapts to what the free columns host.
        merged["window"] = min(int(merged.get("window", 12)), limit)
        if limit == 0 and not adaptive_window_explicit:
            merged["adaptiveWindow"] = False
    return merged


def stern_search_cols(cols: int, tb: int) -> int:
    """The columns Stern searches: `[X|Z]` rows (tb=2) are searched on their tripled lift."""
    return (3 * int(cols)) // 2 if int(tb) == 2 else int(cols)


def _stern_independent_cols(*, search_cols: int, tb: int) -> int:
    """Independent columns available to Stern (`2*(cols//3)` on tripled `tb=3` / lifted `tb=2`)."""
    cols_i, tb_i = int(search_cols), int(tb)
    return (2 * (cols_i // 3)) if tb_i in (2, 3) and cols_i % 3 == 0 else cols_i


def stern_window_limit(*, rank: int, search_cols: int, tb: int = 1) -> int:
    """The widest redundancy window a code of this rank and searched width hosts.

    The window must be a strict, non-empty subset of the independent free
    (non-pivot) columns: on tripled `tb=3` layouts (including lifted `tb=2`),
    each qubit's dependent 3rd column is excluded (`2 * (search_cols // 3) - rank`
    independent free columns). A window covering every free column forces the
    XOR window to match only identical rows, which is degenerate, and a window
    wider than the free set makes the kernel skip the trial entirely. It is at
    most half of them, and at most the native key's 63 usable bits. With one or
    zero free columns no proper subset exists, so windowing is disabled (0).
    """
    indep_cols = _stern_independent_cols(search_cols=search_cols, tb=tb)
    free_cols = max(0, indep_cols - int(rank))
    if free_cols <= 1:
        return 0
    return min(free_cols - 1, max(1, free_cols // 2), _STERN_NATIVE_KEY_WIDTH_BITS)


def refuse_unhostable_stern_window(
    params: Mapping[str, Any] | None, *, rank: int, search_cols: int, tb: int = 1
) -> None:
    """Raise `ValueError` for an explicit Stern `window` wider than the code hosts (`stern_window_limit`)."""
    if not params or "window" not in params:
        return
    indep_cols = _stern_independent_cols(search_cols=search_cols, tb=tb)
    limit = stern_window_limit(rank=rank, search_cols=search_cols, tb=tb)
    window = int(params["window"])
    if window > limit:
        col_kind = "independent columns" if indep_cols != int(search_cols) else "columns"
        raise ValueError(
            f"low_weight_params['window']={window} is wider than this code hosts: rank {int(rank)} leaves "
            f"{max(0, indep_cols - int(rank))} free columns of {indep_cols} {col_kind}, which host a window of at "
            f"most {limit} (fewer than the free columns, at most half of them and at most 63); pass a window of at "
            f"most {limit}, or leave it unset to use the default"
        )


# Conservative upper bound on how many subset-table entries (one packed
# 64-bit key per subset) the native kernel could build per second of
# wall-clock budget. Generous (real throughput is far lower once
# hashing/matching is included) so the deadline check below only fires when a
# configuration cannot finish.
_STERN_PREFLIGHT_TABLE_OPS_PER_SEC = 2.0e8
# Optimistic match-processing throughput used only to reject an extreme first
# evaluation with no deadline. The native match count is data-dependent, so
# this is a conservative admission bound.
_STERN_PREFLIGHT_MATCH_OPS_PER_SEC = 1.0e8
_STERN_PREFLIGHT_EXTREME_FIRST_TRIAL_SEC = 600.0
_STERN_MEMORY_SATURATED = (1 << 64) - 1
_STERN_SEARCH_STATE_ACCOUNTING_BYTES = 4096
_STERN_SIGNED_INDEX_MAX = (1 << 31) - 1


def _strict_stern_tb(value: object) -> int:
    tb = _nonnegative_index(value, name="tb")
    if tb not in {1, 2, 3}:
        raise ValueError("tb must be one of 1, 2, or 3")
    return int(tb)


def _stern_sat_add(left: int, right: int) -> int:
    left_eff, right_eff = max(0, int(left)), max(0, int(right))
    if left_eff >= _STERN_MEMORY_SATURATED - right_eff:
        return _STERN_MEMORY_SATURATED
    return left_eff + right_eff


def _stern_sat_mul(left: int, right: int) -> int:
    left_eff, right_eff = max(0, int(left)), max(0, int(right))
    if left_eff == 0 or right_eff == 0:
        return 0
    if left_eff > _STERN_MEMORY_SATURATED // right_eff:
        return _STERN_MEMORY_SATURATED
    return left_eff * right_eff


def _stern_combination_saturating(n: int, p: int) -> int:
    """Return `min(C(n,p), UINT64_MAX)` without constructing a huge bigint."""
    n_eff, p_eff = max(0, int(n)), int(p)
    if p_eff < 0 or p_eff > n_eff:
        return 0
    k = min(p_eff, n_eff - p_eff)
    if k > 64:
        return _STERN_MEMORY_SATURATED
    value = 1
    for i in range(1, k + 1):
        value = value * (n_eff - k + i) // i
        if value >= _STERN_MEMORY_SATURATED:
            return _STERN_MEMORY_SATURATED
    return int(value)


def _stern_native_memory_plan_evidence(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Extract authoritative C++ Stern memory-plan evidence.

    Both the standalone planner binding and a live Stern search expose the
    same `stern_memory_*` record.  Keeping this promotion in one owner makes
    every run report the live C++ plan at the public top level.
    """
    required = {
        "stern_memory_budget_bytes",
        "stern_memory_plan_feasible",
        "stern_memory_plan_total_bytes",
    }
    if not required.issubset(payload):
        return {}
    evidence = {str(key): value for key, value in payload.items() if str(key).startswith("stern_memory_")}
    return evidence


def _resolve_stern_native_memory_budget(
    memory_budget_mb: object,
    *,
    unsafe_unbounded_memory: object,
) -> tuple[int, int, str, bool]:
    requested_mb = _nonnegative_index(memory_budget_mb, name="memory_budget_mb")
    unsafe = _strict_bool(unsafe_unbounded_memory, name="unsafe_override_stern_feasibility")
    if requested_mb > 0:
        return requested_mb, requested_mb * 1024 * 1024, "explicit", False
    if unsafe:
        return requested_mb, 0, "explicit-unsafe-unbounded", True
    return requested_mb, default_memory_budget_bytes(), "default-safety-cap", False


def _stern_shape_without_materialization(matrix: object) -> tuple[int, int]:
    """Read a two-dimensional shape without copying a dense matrix payload."""
    shape = getattr(matrix, "shape", None)
    if shape is None:
        shape = np.shape(matrix)
    try:
        if len(shape) != 2:
            raise ValueError("matrix must be 2D")
        rows = operator.index(shape[0])
        cols = operator.index(shape[1])
    except (TypeError, IndexError) as ex:
        raise ValueError("matrix must be 2D") from ex
    if rows < 0 or cols < 0:
        raise ValueError("matrix dimensions must be non-negative")
    return int(rows), int(cols)


def _admit_stern_dimensions_before_materialization(
    matrix: object,
    *,
    tb: int,
    seed_count: int,
    memory_budget_bytes: int,
) -> tuple[int, int]:
    """Apply the native dimension/live-set floor before dense copy or RREF."""
    if tb not in {1, 2, 3}:
        raise ValueError("tb must be one of 1, 2, or 3")
    rows, cols = _stern_shape_without_materialization(matrix)
    if rows > _STERN_SIGNED_INDEX_MAX or cols > _STERN_SIGNED_INDEX_MAX:
        raise ValueError("Stern matrix dimensions exceed the signed-int permutation/pivot index limit")
    if tb > 1 and cols % tb:
        raise ValueError(f"matrix column count must be divisible by tb={tb}; got {cols}")
    # The public tb=2 route materializes the support-preserving tripled
    # isometry before native dispatch, so admit the dimensions of the matrix
    # that is copied/RREF'd by the Stern engine.
    search_cols = (3 * cols) // 2 if tb == 2 else cols
    if search_cols > _STERN_SIGNED_INDEX_MAX:
        raise ValueError("Stern matrix dimensions exceed the signed-int permutation/pivot index limit")
    # Zero-rank/zero-width public inputs return without dispatch; every matrix
    # that can reach a native copy or elimination is admitted here.
    if rows == 0 or search_cols == 0:
        return rows, cols
    words = search_cols // 64 + (1 if search_cols % 64 else 0)
    dense = _stern_sat_mul(rows, search_cols)
    packed = _stern_sat_mul(_stern_sat_mul(rows, words), 8)
    minimum = _stern_sat_add(dense, _stern_sat_mul(3, packed))
    minimum = _stern_sat_add(
        minimum,
        _stern_sat_mul(max(1, seed_count) + 1, _STERN_SEARCH_STATE_ACCOUNTING_BYTES),
    )
    if memory_budget_bytes > 0 and minimum > memory_budget_bytes:
        raise ValueError(
            "Stern matrix dimensions require at least "
            f"{minimum} bytes for input/RREF admission, exceeding the resolved "
            f"memory budget of {memory_budget_bytes} bytes before matrix copy or elimination"
        )
    return rows, cols


def _resolve_stern_stability_request(
    params: Mapping[str, Any] | None,
    *,
    stab_trials: int | None,
    stab_target: int | None,
) -> tuple[int, int]:
    """Resolve and validate the public stability pair before matrix work."""
    requested: dict[str, Any] = dict(params or {})
    trials = (
        int(stab_trials)
        if stab_trials is not None
        else _nonnegative_index(requested.get("stabTrials", 0), name="stabTrials")
    )
    target_raw = (
        int(stab_target)
        if stab_target is not None
        else _nonnegative_index(requested.get("stabTarget", 0), name="stabTarget")
    )
    target = int(target_raw)
    if target > 0 and trials == 0:
        raise ValueError("stab_trials must be positive when stab_target > 0")
    return int(trials), int(target)


def _stern_effective_window(
    *,
    configured: int,
    n_free: int,
    left_entries: int,
    right_entries: int,
    adaptive: bool,
    target_matches: int,
) -> int:
    configured_eff = 0 if n_free <= 1 else min(max(0, configured), n_free - 1)
    if not adaptive or configured_eff <= 0 or left_entries <= 0 or right_entries <= 0:
        return configured_eff
    product = _stern_sat_mul(left_entries, right_entries)
    target = max(1, int(target_matches))
    ratio_ceil = (product + target - 1) // target
    needed = 0 if ratio_ceil <= 1 else int((ratio_ceil - 1).bit_length())
    cap = max(0, min(20 if configured_eff <= 20 else 63, n_free - 1, 63))
    return max(min(1, cap), min(needed, cap))


def _stern_native_controls(
    params: Mapping[str, Any],
    *,
    seed: int,
    seed_count: int,
    threads: int,
    max_vectors: int,
    low_weight_class_count: int,
    memory_budget_mb: int,
    unsafe_unbounded_memory: bool,
    unsafe_unbounded_work: bool,
    tb: int,
) -> dict[str, object]:
    """Build the single validated option map shared by planning and execution."""
    return {
        "seed": _nonnegative_index(seed, name="seed"),
        "seed_count": _nonnegative_index(seed_count, name="seed_count"),
        "iter_count": _positive_index(params.get("iterCount", 1), name="iterCount"),
        "threads": _thread_count_control(threads),
        "max_vectors": _nonnegative_index(max_vectors, name="max_vectors"),
        "memory_budget_mb": _nonnegative_index(memory_budget_mb, name="memory_budget_mb"),
        "unsafe_unbounded_memory": _strict_bool(unsafe_unbounded_memory, name="unsafe_unbounded_memory"),
        "memory_guard_rows": _nonnegative_index(params.get("memoryGuardRows", 0), name="memoryGuardRows"),
        "p1": _nonnegative_index(params.get("p1", 1), name="p1"),
        "p2": _nonnegative_index(params.get("p2", 1), name="p2"),
        "window": _nonnegative_index(params.get("window", 12), name="window"),
        "windows_per_eval": _positive_index(params.get("windowsPerEval", 1), name="windowsPerEval"),
        "adaptive_window": _strict_bool(params.get("adaptiveWindow", False), name="adaptiveWindow"),
        "window_target_matches": _positive_index(params.get("windowTargetMatches", 256), name="windowTargetMatches"),
        "pq_feasibility_bound": _nonnegative_finite_real(
            params.get("pqFeasibilityBound", 0.0), name="pqFeasibilityBound"
        ),
        "unsafe_unbounded_work": _strict_bool(unsafe_unbounded_work, name="unsafe_unbounded_work"),
        "prune_by_best": _strict_bool(params.get("pruneByBest", True), name="pruneByBest"),
        "weight_floor": _nonnegative_index(params.get("weightFloor", 0), name="weightFloor"),
        "weight_ceiling": _nonnegative_index(params.get("weightCeiling", 0), name="weightCeiling"),
        "stab_trials": _nonnegative_index(params.get("stabTrials", 0), name="stabTrials"),
        "stab_target": _nonnegative_index(params.get("stabTarget", 0), name="stabTarget"),
        "unique_target": _nonnegative_index(params.get("uniqueTarget", 0), name="uniqueTarget"),
        "unique_target_weight": _nonnegative_index(params.get("uniqueTargetWeight", 0), name="uniqueTargetWeight"),
        "saturation_target": _nonnegative_finite_real(params.get("saturationTarget", 0.0), name="saturationTarget"),
        "saturation_min_hits": _saturation_min_hits(params.get("saturationMinHits", DEFAULT_SATURATION_MIN_HITS)),
        "windowed_hits": bool(params.get("windowedHits", DEFAULT_WINDOWED_HITS)),
        "cc_confirmation_batches": _nonnegative_index(
            params.get("ccConfirmationBatches", 0), name="ccConfirmationBatches"
        ),
        "cc_restart_interval": _nonnegative_index(params.get("ccRestartInterval", 0), name="ccRestartInterval"),
        "stable_cw": _strict_bool(params.get("stableCw", False), name="stableCw"),
        "low_weight_class_count": _nonnegative_index(low_weight_class_count, name="low_weight_class_count"),
        "low_weight_timeout_sec": _nonnegative_finite_real(
            params.get("lowWeightTimeoutSec", 0.0), name="lowWeightTimeoutSec"
        ),
        "tb": _strict_stern_tb(tb),
        "rank_aware_exit": _strict_bool(params.get("rankAwareExit", False), name="rankAwareExit"),
        "input_rank": _nonnegative_index(params.get("inputRank", 0), name="inputRank"),
        "include_basis_rows": _strict_bool(params.get("includeBasisRows", True), name="includeBasisRows"),
        "cc_walk": canonical_ge_update(params.get("geUpdate", "uniform")) == "cc1",
        **_rigorous_native_controls(params),
    }


def _checked_sampler_bound(cpp_payload: Mapping[str, Any], fragment: Mapping[str, Any], native_metric: str) -> object:
    """The native `sampler_bound`, voided when the returned rows lost a class it counts as kept.

    The bound covers the native store's classes up to its frontier. Python retention (another weight metric, a row
    limit) may drop some of them; the returned classes must then hold at least the native counts at every weight of
    the bound, or the bound is invalidated on the returned rows.
    """
    bound = normalize_json_value(cpp_payload.get("sampler_bound"))
    if not isinstance(bound, dict) or not bound.get("valid"):
        return bound
    native = {int(w): int(c) for w, c in dict(cpp_payload.get("weight_counts") or {}).items()}
    final = {int(w): int(c) for w, c in dict(fragment.get("weight_counts") or {}).items()}
    frontier = int(bound.get("frontier_weight") or 0)
    if str(fragment.get("resolved_weight_metric")) != str(native_metric) or any(
        final.get(w, 0) < c for w, c in native.items() if w <= frontier
    ):
        bound = dict(bound)
        bound.update(
            {
                "valid": False,
                "invalid_reason": "python-retention",
                "miss_probability_bound": 1.0,
                "target_reached": False,
            }
        )
    return bound


def _rigorous_native_controls(params: Mapping[str, Any]) -> dict[str, object]:
    """The rigorous sampler's native options; all off unless `rigorousSampler` is set.

    The bound target defaults to 1%, the data-driven slack to a quarter of the target (0.0025 with a zero target)
    and the stop to off.
    """
    sampler = params.get("rigorousSampler")
    if sampler is None:
        orphans = sorted(key for key in _RIGOROUS_ONLY_KEYS if key in params)
        if orphans:
            raise ValueError(f"{', '.join(orphans)} need rigorousSampler")
        return {}
    if sampler not in RIGOROUS_SAMPLERS:
        raise ValueError(f"rigorousSampler must be one of {sorted(RIGOROUS_SAMPLERS)}")
    target = float(params.get("boundTarget", DEFAULT_BOUND_TARGET))
    if not 0.0 <= target < 1.0:
        raise ValueError("boundTarget must be in [0, 1)")
    slack = float(params.get("boundDataSlack", target / 4.0 if target > 0.0 else 0.0025))
    if not 0.0 <= slack < 1.0:
        raise ValueError("boundDataSlack must be in [0, 1)")
    stop = _strict_bool(params.get("boundStop", False), name="boundStop")
    if stop and not target > 0.0:
        raise ValueError("boundStop needs a positive boundTarget")
    capped_slack = (slack if slack > 0.0 else 0.0025) if int(params.get("rigorousDeficiencyCap", 0) or 0) > 0 else 0.0
    if stop and not target > slack + capped_slack:
        raise ValueError(
            "boundTarget must exceed the bound's confidence slack (boundDataSlack, doubled under a "
            "deficiency cap), or boundStop can never fire"
        )
    return {
        "rigorous_sampler": RIGOROUS_SAMPLERS[sampler],
        "rigorous_subset": _nonnegative_index(params.get("rigorousSubset", 0), name="rigorousSubset"),
        "rigorous_window": (
            -1
            if "rigorousWindow" not in params
            else _nonnegative_index(params["rigorousWindow"], name="rigorousWindow")
        ),
        "rigorous_deficiency_cap": _nonnegative_index(
            params.get("rigorousDeficiencyCap", 0), name="rigorousDeficiencyCap"
        ),
        "bound_target": target,
        "bound_stop": stop,
        "bound_data_slack": slack,
    }


def _estimate_stern_feasibility(
    *,
    rank: int,
    cols: int = 0,
    params_eff: dict[str, Any],
    memory_budget_mb: int,
    input_rows: int | None = None,
    seed_count: int = 1,
    threads: int = 1,
    result_transport: str = "packed",
    unsafe_unbounded_memory: bool = False,
    unsafe_unbounded_work: bool = False,
) -> dict[str, object]:
    """Plan the branch-accurate Stern live set using saturating arithmetic."""
    transport_codes = {"stream": 0, "packed": 1}
    try:
        result_transport_code = transport_codes[result_transport]
    except KeyError as ex:
        raise ValueError("result_transport must be 'stream' or 'packed'") from ex
    k = max(0, int(rank))
    k1 = max(1, min(k - 1, k // 2)) if k > 0 else 0
    k2 = max(0, k - k1)
    p1 = max(0, int(params_eff.get("p1", 1) or 0))
    p2 = max(0, int(params_eff.get("p2", 1) or 0))
    configured_window = max(0, int(params_eff.get("window", 0) or 0))
    table1 = _stern_combination_saturating(k1, p1)
    table2 = _stern_combination_saturating(k2, p2)
    total_entries = _stern_sat_add(table1, table2)
    windows_per_eval = max(1, int(params_eff.get("windowsPerEval", 1) or 1))
    tb_eff = int(params_eff.get("tb", 1) or 1)
    free_cols = max(0, _stern_independent_cols(search_cols=int(cols), tb=tb_eff) - k)
    effective_window = _stern_effective_window(
        configured=configured_window,
        n_free=free_cols,
        left_entries=table1,
        right_entries=table2,
        adaptive=bool(params_eff.get("adaptiveWindow", False)),
        target_matches=max(1, int(params_eff.get("windowTargetMatches", 256) or 256)),
    )
    # Preflight prediction of the same predicate the run reports afterwards as
    # `stern_birthday_executed`: below it the estimated match work is zero
    # because the kernel enumerates no matches at all. The two must stay
    # aligned -- a preflight that predicts matching where the kernel skips it
    # would price work that never happens.
    match_active = 0 < effective_window <= _STERN_NATIVE_KEY_WIDTH_BITS and free_cols > 1 and table1 > 0 and table2 > 0
    expected_matches = (table1 * table2) / float(2**effective_window) if match_active else 0.0
    estimated_match_sec = (
        expected_matches * windows_per_eval / _STERN_PREFLIGHT_MATCH_OPS_PER_SEC if match_active else 0.0
    )
    estimated_build_sec = total_entries / _STERN_PREFLIGHT_TABLE_OPS_PER_SEC
    astronomical = table1 == _STERN_MEMORY_SATURATED or table2 == _STERN_MEMORY_SATURATED
    requested_budget_mb, budget_bytes, _, unbounded = _resolve_stern_native_memory_budget(
        memory_budget_mb,
        unsafe_unbounded_memory=unsafe_unbounded_memory,
    )
    timeout_eff = max(0.0, float(params_eff.get("lowWeightTimeoutSec", 0.0) or 0.0))
    exceeds_deadline = timeout_eff > 0.0 and estimated_build_sec > timeout_eff
    rows_eff = max(0, k if input_rows is None else int(input_rows))
    native_controls = _stern_native_controls(
        params_eff,
        seed=1,
        seed_count=seed_count,
        threads=threads,
        max_vectors=0,
        low_weight_class_count=int(params_eff.get("lowWeightClassCount", 0) or 0),
        memory_budget_mb=memory_budget_mb,
        unsafe_unbounded_memory=unsafe_unbounded_memory,
        unsafe_unbounded_work=unsafe_unbounded_work,
        tb=int(params_eff.get("tb", 1) or 1),
    )
    native_plan: dict[str, object] | None = None
    native_refusal = ""
    try:
        native_module = _stern_ge_lw_native_module()
        native_planner = getattr(native_module, "plan_stern_ge_memory", None)
        if native_planner is not None:
            native_plan = dict(
                native_planner(
                    rows_eff,
                    max(0, int(cols)),
                    k,
                    result_transport=result_transport_code,
                    **native_controls,
                )
            )
    except ImportError:
        # Without the extension the conservative allocation-free estimate
        # below still rejects an infeasible request before dispatch.
        pass
    except (MemoryError, ValueError, OverflowError) as ex:
        native_refusal = str(ex)

    overrideable_reasons_native: list[str] = []
    if astronomical:
        overrideable_reasons_native.append(f"subset-table size is astronomical (k1={k1},p1={p1} or k2={k2},p2={p2})")
    if exceeds_deadline:
        overrideable_reasons_native.append(
            f"estimated subset-table build time {estimated_build_sec:.3e}s exceeds "
            f"low_weight_timeout_sec={timeout_eff:.3e}"
        )
    if (
        timeout_eff <= 0.0
        and math.isfinite(estimated_match_sec)
        and estimated_match_sec > _STERN_PREFLIGHT_EXTREME_FIRST_TRIAL_SEC
    ):
        overrideable_reasons_native.append(
            f"estimated first-trial match-processing time {estimated_match_sec:.3e}s exceeds "
            f"{_STERN_PREFLIGHT_EXTREME_FIRST_TRIAL_SEC:.3e}s with no low_weight_timeout_sec set"
        )
    advisories_native: list[str] = []
    if int(params_eff.get("tb", 1) or 1) == 3 and free_cols > 0 and configured_window / free_cols < 0.1:
        advisories_native.append(
            "tripled input has a small Stern window/free-column ratio; random-ge is recommended for this shape"
        )
    if native_plan is not None or native_refusal:
        hard_reasons_native = [native_refusal] if native_refusal else []
        reasons_native = [*hard_reasons_native, *overrideable_reasons_native]
        raw_plan_payload = native_plan or {}
        # The planner is a separate native call.  Only namespaced planning
        # telemetry may flow into a live-run payload; generic planner fields
        # such as method/status/binding_transport would otherwise overwrite
        # the provenance of the search that executed.
        plan_payload = _stern_native_memory_plan_evidence(raw_plan_payload)
        packed_estimate = int(plan_payload.get("stern_memory_plan_bucket_slab_bytes", 0) or 0) + int(
            plan_payload.get("stern_memory_plan_subset_plan_bytes", 0) or 0
        )
        return {
            "stern_preflight_k1": int(k1),
            "stern_preflight_k2": int(k2),
            "stern_preflight_p1": int(p1),
            "stern_preflight_p2": int(p2),
            "stern_preflight_table1_combinations": table1,
            "stern_preflight_table2_combinations": table2,
            "stern_preflight_expected_matches": expected_matches,
            "stern_preflight_effective_window": int(effective_window),
            "stern_preflight_dense_bucket": bool(match_active and effective_window <= 20),
            "stern_preflight_windows_per_eval": int(windows_per_eval),
            "stern_preflight_match_seconds_estimate": estimated_match_sec,
            "stern_preflight_packed_bytes_estimate": packed_estimate,
            "stern_preflight_build_seconds_estimate": estimated_build_sec,
            **plan_payload,
            "stern_preflight_feasible": not reasons_native,
            "stern_preflight_reasons": reasons_native,
            "stern_preflight_hard_reasons": hard_reasons_native,
            "stern_preflight_overrideable_reasons": overrideable_reasons_native,
            "stern_preflight_advisories": advisories_native,
        }
    # The C++ planner above is authoritative.  Without it this estimate cannot
    # reproduce its branch lifetimes without duplicating the implementation,
    # so it performs only a conservative, allocation-free dimension admission.
    cols_eff = max(0, int(cols))
    words = (cols_eff + 63) // 64
    row_payload = _stern_sat_mul(words, 8)
    packed_input = _stern_sat_mul(rows_eff, row_payload)
    input_basis_bytes = _stern_sat_add(
        _stern_sat_mul(rows_eff, cols_eff),
        _stern_sat_add(
            _stern_sat_add(_stern_sat_mul(2, packed_input), _stern_sat_mul(k, row_payload)),
            _stern_sat_mul(rows_eff, 8),
        ),
    )
    fallback_seeds = int(seed_count) if int(seed_count) > 0 else max(1, int(_resolve_worker_threads(int(threads))))
    search_state_bytes = _stern_sat_mul(
        _stern_sat_add(fallback_seeds, 1),
        _STERN_SEARCH_STATE_ACCOUNTING_BYTES,
    )
    dense_bucket = bool(match_active and effective_window <= 20)
    if dense_bucket:
        # Dense heads + tails.  This is the irreducible slab only; native
        # planning also accounts entries, subset caches, row slabs and workers.
        bucket_floor_bytes = _stern_sat_mul(8, 1 << effective_window)
    elif match_active:
        # Sparse values/order/index lower bound, used for fast overflow
        # rejection.
        bucket_floor_bytes = _stern_sat_mul(table1, 16)
    else:
        bucket_floor_bytes = 0
    minimum_bytes = _stern_sat_add(
        input_basis_bytes,
        _stern_sat_add(search_state_bytes, bucket_floor_bytes),
    )

    hard_reasons: list[str] = []
    if not unbounded and minimum_bytes > budget_bytes:
        hard_reasons.append(
            "Stern dimension-admission lower bound exceeds the resolved memory "
            f"budget ({minimum_bytes} > {budget_bytes} bytes)"
        )
    reasons = [*hard_reasons, *overrideable_reasons_native]
    return {
        "stern_preflight_k1": int(k1),
        "stern_preflight_k2": int(k2),
        "stern_preflight_p1": int(p1),
        "stern_preflight_p2": int(p2),
        "stern_preflight_table1_combinations": table1,
        "stern_preflight_table2_combinations": table2,
        "stern_preflight_expected_matches": expected_matches,
        "stern_preflight_effective_window": int(effective_window),
        "stern_preflight_dense_bucket": dense_bucket,
        "stern_preflight_windows_per_eval": int(windows_per_eval),
        "stern_preflight_match_seconds_estimate": estimated_match_sec,
        "stern_preflight_packed_bytes_estimate": int(bucket_floor_bytes),
        "stern_preflight_build_seconds_estimate": estimated_build_sec,
        "stern_memory_budget_requested_mb": int(requested_budget_mb),
        "stern_memory_budget_bytes": int(budget_bytes),
        "stern_memory_budget_unbounded": bool(unbounded),
        "stern_memory_plan_total_bytes": int(minimum_bytes),
        "stern_memory_plan_input_basis_bytes": int(input_basis_bytes),
        "stern_memory_plan_search_state_bytes": int(search_state_bytes),
        "stern_memory_plan_rref_seed_scratch_bytes": 0,
        "stern_memory_plan_subset_plan_bytes": 0,
        "stern_memory_plan_bucket_slab_bytes": int(bucket_floor_bytes),
        "stern_memory_plan_retained_row_store_bytes": 0,
        "stern_memory_plan_stability_bytes": 0,
        "stern_memory_plan_timeline_bytes": 0,
        "stern_memory_plan_payload_serialization_bytes": 0,
        "stern_memory_plan_rank_frontier_drain_bytes": 0,
        "stern_memory_plan_result_transport_bytes": 0,
        "stern_memory_plan_post_search_bytes": 0,
        "stern_memory_plan_worker_row_capacity": 0,
        "stern_memory_plan_active_seed_row_capacity": 0,
        "stern_memory_plan_merged_row_capacity": 0,
        "stern_memory_plan_seed_workers": 0,
        "stern_memory_plan_inner_workers": 0,
        "stern_memory_plan_concurrency_reduced": False,
        "stern_memory_plan_saturated": minimum_bytes >= _STERN_MEMORY_SATURATED,
        "stern_memory_plan_feasible": not hard_reasons,
        "stern_preflight_feasible": not reasons,
        "stern_preflight_reasons": reasons,
        "stern_preflight_hard_reasons": hard_reasons,
        "stern_preflight_overrideable_reasons": overrideable_reasons_native,
        "stern_preflight_advisories": advisories_native,
    }


def _raise_if_stern_infeasible(feasibility: dict[str, object], *, unsafe_override: bool) -> None:
    """Raise for infeasibility; unsafe never bypasses a finite memory cap."""
    if bool(feasibility.get("stern_preflight_feasible", True)):
        return
    hard_reasons = list(feasibility.get("stern_preflight_hard_reasons") or [])
    overrideable = list(feasibility.get("stern_preflight_overrideable_reasons") or [])
    if unsafe_override and not hard_reasons:
        return
    reasons = [*hard_reasons, *([] if unsafe_override else overrideable)]
    if not reasons:
        reasons = list(feasibility.get("stern_preflight_reasons") or [])
    raise ValueError(
        "Stern low-weight search parameters look infeasible before dispatch: "
        + "; ".join(str(reason) for reason in reasons)
        + ". Choose smaller p1/p2 in low_weight_params, set low_weight_timeout_sec, or use random-ge."
    )


def _run_stern_ge_cpp(
    matrix: np.ndarray | PackedRows,
    *,
    params: dict[str, Any],
    seed: int,
    seed_count: int,
    threads: int,
    max_vectors: int,
    low_weight_class_count: int = 0,
    low_weight_timeout_sec: float = 0.0,
    memory_budget_mb: int = 0,
    unsafe_unbounded_memory: bool = False,
    unsafe_unbounded_work: bool = False,
    tb: int = 1,
    _canonical_binary: bool = False,
) -> tuple[dict[str, object], PackedRows]:
    module = _stern_ge_lw_native_module()
    matrix_bin: np.ndarray | PackedRows
    if isinstance(matrix, PackedRows):
        # Packed rows are binary by construction; the native entry checks
        # their width and padding.
        matrix_bin = matrix
    elif _canonical_binary:
        # The public wrapper already performed the only full 0/1 scan and owns
        # this contiguous int8 allocation. Check constant-time representation
        # facts at the private boundary, then give nanobind its synchronous
        # const view without another min/max pass or full dense copy.
        matrix_probe = np.asarray(matrix)
        if not (matrix_probe.ndim == 2 and matrix_probe.dtype == np.dtype(np.int8) and matrix_probe.flags.c_contiguous):
            raise ValueError("internal canonical Stern matrix must be a C-contiguous 2-D int8 array")
        matrix_bin = matrix_probe
    else:
        # Direct internal calls are not certificate-gated, so normalize them
        # here at their native boundary.
        matrix_bin = as_bin_matrix(matrix)
    native_params = dict(params)
    native_params["lowWeightTimeoutSec"] = effective_low_weight_timeout(low_weight_timeout_sec, params)
    native_kwargs = _stern_native_controls(
        native_params,
        seed=seed,
        seed_count=seed_count,
        threads=threads,
        max_vectors=max_vectors,
        low_weight_class_count=low_weight_class_count,
        memory_budget_mb=memory_budget_mb,
        unsafe_unbounded_memory=unsafe_unbounded_memory,
        unsafe_unbounded_work=unsafe_unbounded_work,
        tb=tb,
    )
    _, resolved_budget_bytes, _, native_unbounded = _resolve_stern_native_memory_budget(
        memory_budget_mb,
        unsafe_unbounded_memory=unsafe_unbounded_memory,
    )
    postprocess_budget_mb = 0 if native_unbounded else resolved_budget_bytes // (1024 * 1024)
    t0 = time.perf_counter()
    if isinstance(matrix_bin, PackedRows):
        result_raw = call_native_extension(
            module.run_stern_ge_low_weight_packed_input,
            matrix_bin.words,
            matrix_bin.cols,
            extension_name="autkit._stern_ge_lw_native",
            **native_kwargs,
        )
    else:
        result_raw = call_native_extension(
            module.run_stern_ge_low_weight_packed,
            matrix_bin,
            extension_name="autkit._stern_ge_lw_native",
            **native_kwargs,
        )
    payload_raw, rows_raw = cast(tuple[object, object], result_raw)
    elapsed = float(time.perf_counter() - t0)
    matrix_cols = int(matrix_bin.shape[1])
    del matrix_bin
    payload, vectors = _finish_native_low_weight_payload(
        payload_raw,
        rows_raw,
        params=params,
        cols=matrix_cols,
        elapsed_sec=elapsed,
        max_vectors=int(max_vectors),
        memory_budget_mb=postprocess_budget_mb,
        tb=int(tb),
    )
    del payload_raw, rows_raw
    return payload, vectors


def _run_stern_low_weight_impl(
    matrix: np.ndarray,
    *,
    params: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    seed_count: int | None = None,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    threads: int = 0,
    max_vectors: int | None = None,
    low_weight_class_count: int = 0,
    low_weight_timeout_sec: float | None = None,
    memory_budget_mb: int = 0,
    tb: int = 1,
    unsafe_override_stern_feasibility: bool = False,
    weight_metric: str | None = None,
    diagnostics: str | None = None,
    validation: str | None = None,
    memory_guard_rows: int | None = None,
    _prepared_code: PreparedCode | None = None,
) -> tuple[dict[str, object], PackedRows]:
    """Implement `run_stern_low_weight` plus the internal handoff.

    The rows come back packed; `run_stern_low_weight` decodes them for
    its caller.

    `_prepared_code` accepts an already prepared `PreparedCode` for the very
    same `matrix` object. It is internal; the public parameters carry the
    contract documented on the wrapper.
    """
    from .method_params import canonicalize_method_params

    params = canonicalize_method_params("stern", params) or None
    if memory_guard_rows is not None:
        # The `memory_guard_rows` engine option, sent to the kernel as its native parameter.
        params = dict(params or {})
        params["memoryGuardRows"] = _nonnegative_index(memory_guard_rows, name="memory_guard_rows")
    diagnostics_level = resolve_diagnostics(diagnostics)
    validation_level = resolve_generation_validation(validation, context="the Stern low-weight adapter")
    seed = _nonnegative_index(seed, name="seed")
    threads = _thread_count_control(threads)
    if trials is not None:
        trials = _positive_index(trials, name="trials")
    # Zero asks the native engine for its thread-independent indexed streams
    # (one per resolved worker, one shared total budget); an explicit count
    # keeps independent per-seed budgets. The stateful CC walk cannot share
    # the indexed counter: it runs a fixed number of walks (independent of
    # `threads` and the host) that split the total budget.
    seed_count_native = 0 if seed_count is None else _positive_index(seed_count, name="seed_count")
    cc_walk = canonical_ge_update((params or {}).get("geUpdate", "uniform")) == "cc1"
    seed_count = seed_count_native or (
        min(_CC_WALK_COUNT, trials or _CC_WALK_COUNT) if cc_walk else max(1, int(_resolve_worker_threads(int(threads))))
    )
    tb = _strict_stern_tb(tb)
    prepared_basis: np.ndarray | None = None
    prepared_pivots: tuple[int, ...] = ()
    if _prepared_code is not None:
        prepared_basis, prepared_pivots = _prepared_code.basis, _prepared_code.pivots
    low_weight_class_count = _nonnegative_index(low_weight_class_count, name="low_weight_class_count")
    memory_budget_mb = _nonnegative_index(memory_budget_mb, name="memory_budget_mb")
    unsafe_override_stern_feasibility = _strict_bool(
        unsafe_override_stern_feasibility,
        name="unsafe_override_stern_feasibility",
    )
    if stab_trials is not None:
        stab_trials = _nonnegative_index(stab_trials, name="stab_trials")
    if stab_target is not None:
        stab_target = _nonnegative_index(stab_target, name="stab_target")
    if max_vectors is not None:
        max_vectors = _nonnegative_index(max_vectors, name="max_vectors")
    requested_memory_budget_mb, native_memory_budget_bytes, native_memory_budget_source, native_unbounded = (
        _resolve_stern_native_memory_budget(
            memory_budget_mb,
            unsafe_unbounded_memory=unsafe_override_stern_feasibility,
        )
    )
    # Measure the default once for the whole call: the native search, the
    # preflight and the completion tail all plan against this one value.
    resolved_memory_budget_mb = 0 if native_unbounded else int(native_memory_budget_bytes) >> 20
    resolved_stab_trials, resolved_stab_target = _resolve_stern_stability_request(
        params,
        stab_trials=stab_trials,
        stab_target=stab_target,
    )
    _admit_stern_dimensions_before_materialization(
        matrix,
        tb=int(tb),
        seed_count=int(seed_count),
        memory_budget_bytes=int(native_memory_budget_bytes),
    )
    # A SciPy sparse input is packed straight from its CSR rows and never
    # densified; the native search receives those packed rows.
    sparse_csr: Any = None
    generator: np.ndarray | PackedRows
    if _is_scipy_sparse(matrix):
        # Preparation already validated and owns the canonical binary CSR.
        sparse_csr = matrix if _prepared_code is not None else validate_sparse_tb_layout(matrix, tb)
        generator = _packed_sparse_rows(sparse_csr)
    else:
        # validate_tb_layout owns and normalizes its result; avoid feeding it a
        # second owned _as_bin_matrix copy first.
        generator = validate_tb_layout(
            matrix,
            tb,
            # Preparation already normalized and owns the prepared int8 matrix, so reuse it.
            _canonical_readonly=_prepared_code is not None,
        ).view(np.int8)
    rows_in, cols = generator.shape
    tb_eff = int(tb)
    completion_memory_budget_bytes = 0 if native_unbounded else int(native_memory_budget_bytes)
    completion_memory_budget_source = (
        "unsafe-override-unbounded"
        if native_unbounded
        else ("default-safety-cap" if native_memory_budget_source == "default-safety-cap" else "memory_budget_mb")
    )
    completion_memory_budget_report: dict[str, object] = {
        "completion_memory_budget_source": str(completion_memory_budget_source),
        "completion_memory_budget_defaulted": completion_memory_budget_source == "default-safety-cap",
    }
    max_vectors_eff = 0 if max_vectors is None else int(max_vectors)
    # A prepared code supplies its basis and pivots, so preparation is neither
    # copied nor recomputed; direct public calls take the factorization branch.
    if prepared_basis is not None:
        basis = prepared_basis
        rowspace_pivots = np.asarray(prepared_pivots, dtype=np.int64)
    elif sparse_csr is not None:
        # The verification and retention tail reads the canonical RREF basis
        # (rank x cols) as 0/1 bytes; the input rows stay packed.
        packed_basis, sparse_pivots = (
            (_prepared_code.packed_basis, _prepared_code.pivots)
            if _prepared_code is not None
            else _sparse_packed_rref(sparse_csr)
        )
        basis = np.ascontiguousarray(_unpack_int_rows(packed_basis, int(cols)), dtype=np.uint8).view(np.int8)
        rowspace_pivots = np.asarray(sparse_pivots, dtype=np.int64)
    else:
        basis_rows, basis_pivots = gf2_rref_basis(generator)
        basis = basis_rows.view(np.int8)
        rowspace_pivots = np.asarray(basis_pivots, dtype=np.int64)
    rank = int(basis.shape[0])
    low_weight_class_count_eff = int(low_weight_class_count)
    # Resolve completion settings for the degenerate result.
    # The search path resolves them again after parameter merging.
    completion_rank = int(
        _param_value(
            params,
            "autkitCompleteRank",
            EXHAUSTIVE_MAX_RANK,
        )
    )
    thread_budget = _stern_thread_budget(
        {},
        requested_threads=int(threads),
        seed_count=int(seed_count),
    )
    completion_combination_limit = _completion_combination_limit(params)
    # Public weightMetric knob: explicit kwarg wins, else the `weightMetric`
    # advanced-params key, else `None` (tb-derived: Hamming for tb=1,
    # block-support/Pauli for tb in {2,3}). The resolved value is echoed in the
    # payload by `_finish_verified_search`.
    weight_metric_req = weight_metric if weight_metric is not None else _param_value(params, "weightMetric", None)
    if weight_metric_req is not None:
        # Validate eagerly so a bad label fails before the search.
        resolve_weight_metric(weight_metric_req, int(tb_eff))
    if rank == 0 or cols == 0:
        # Degenerate rowspace: route through the same retain -> complete ->
        # dedup -> weight-count tail as the normal path (on an empty candidate
        # list) so this payload carries the identical schema; only
        # method-specific top-level keys are kept inline.
        vectors, fragment = _finish_verified_search(
            [],
            basis=basis,
            cols=int(cols),
            rank=int(rank),
            class_count=int(low_weight_class_count_eff),
            completion_rank=int(completion_rank),
            completion_combination_limit=int(completion_combination_limit),
            max_vectors_eff=int(max_vectors_eff),
            tb_eff=int(tb_eff),
            candidate_rows=0,
            completion_cache=None,
            completion_max_bytes=int(completion_memory_budget_bytes),
            weight_metric=weight_metric_req,
            diagnostics=diagnostics_level,
        )
        payload: dict[str, object] = {
            "status": "ok",
            "method": "autkit-stern-ge-cpp",
            "backend": "autkit-cpp",
            "rows_h": int(rows_in),
            "cols": int(cols),
            "tb": int(tb_eff),
            "input_rank": int(rank),
            "candidate_rows": 0,
            "thread_budget": thread_budget.as_dict(),
            "low_weight_timeout_sec": effective_low_weight_timeout(low_weight_timeout_sec, params),
            "search_matrix": "rowspace-generator",
            "low_weight_stop_reason": "zero-rank",
            "effective_threads": 1,
            # This return happens before any dispatch: no transport ran.
            "low_weight_result_transport": LOW_WEIGHT_TRANSPORT_NOT_EXECUTED,
            "stern_memory_budget_requested_mb": int(requested_memory_budget_mb),
            "stern_memory_budget_bytes": int(native_memory_budget_bytes),
            "stern_memory_budget_defaulted": native_memory_budget_source == "default-safety-cap",
            "stern_memory_budget_unbounded": bool(native_unbounded),
            **fragment,
            **completion_memory_budget_report,
        }
        attach_diagnostics_level(payload, diagnostics_level)
        attach_validation_level(payload, validation_level)
        return payload, vectors

    # Lift symplectic rows to the tripled isometry for Stern window matching.
    # Distinct Pauli symbols then share an axis bit. Project before verification
    # and publication to retain the input width.
    internal_tripled_lift = int(tb_eff) == 2
    search_cols = stern_search_cols(int(cols), int(tb_eff))
    search_tb = 3 if internal_tripled_lift else int(tb_eff)

    # The lightest generator upper-bounds the code minimum weight.
    # Compute it in the search metric for the automatic ceiling.
    native_search_weight_metric = resolve_weight_metric(None, int(tb_eff))
    if isinstance(generator, PackedRows):
        _row_weights = _fused_row_views(
            generator.byte_rows(),
            cols=int(cols),
            weight_metric=native_search_weight_metric,
            tb=int(tb_eff),
        )[1]
    else:
        _row_weights = _metric_row_weights(
            generator,
            weight_metric=native_search_weight_metric,
            tb=int(tb_eff),
        )
    _nonzero_row_weights = _row_weights[_row_weights > 0]
    min_row_weight = int(_nonzero_row_weights.min()) if _nonzero_row_weights.size else 0
    params_eff = _merged_stern_params(
        params=params,
        trials=None if trials is None else int(trials),
        threads=int(threads),
        rank=int(rank),
        cols=int(search_cols),
        tb=int(search_tb),
        low_weight_class_count=low_weight_class_count_eff,
        min_row_weight=min_row_weight,
    )
    if (
        trials is None
        and 0 < int(rank) <= int(completion_rank)
        and completion_fits(int(rank), int(cols), int(completion_memory_budget_bytes))
    ):
        # Exact class completion covers this rowspace, so the
        # search only seeds it: a finite shape-derived budget, split across
        # the seed streams, replaces the time-only default. Direct calls reach
        # this; pipeline callers enumerate such a rowspace natively.
        shape_budget = _default_iter_count_for_shape(rank=int(rank), cols=int(search_cols))
        shape_budget = max(256, int(shape_budget * max(1, int(rank)) / max(1, int(search_cols))))
        params_eff["iterCount"] = (
            shape_budget if seed_count_native == 0 else max(1, -(-shape_budget // int(seed_count_native)))
        )
    params_eff["lowWeightClassCount"] = low_weight_class_count_eff
    params_eff["lowWeightTimeoutSec"] = effective_low_weight_timeout(low_weight_timeout_sec, params_eff)
    implied_stable_cw = stable_cw_implied(
        params_eff,
        stab_target=(int(resolved_stab_target) if stab_target is not None or "stabTarget" in params_eff else None),
        low_weight_class_count=int(low_weight_class_count_eff),
    )
    apply_default_saturation(
        params_eff,
        trial_budget=trials is not None,
        separate_stores=separate_stern_stores(seed_count_native, params, threads=int(threads)),
        stable_cw=implied_stable_cw,
    )
    params_eff["tb"] = int(tb_eff)
    if stab_trials is not None or "stabTrials" in params_eff:
        params_eff["stabTrials"] = int(resolved_stab_trials)
    # Where the default saturation stop would have applied (no trial budget, no explicit target or bound stop,
    # and stab_trials left to the default), an implied stability stop replaces it and needs the batches that
    # stop would have brought: stable_cw_implied takes them to run. Explicit budgets and stab_trials=0 keep their own.
    default_stop_replaced = (
        implied_stable_cw
        and trials is None
        and "saturationTarget" not in (params or {})
        and not bound_stop_requested(params_eff)
        and stab_trials is None
    )
    if (float(params_eff.get("saturationTarget", 0.0)) > 0.0 or default_stop_replaced) and int(
        params_eff.get("stabTrials", 0) or 0
    ) <= 0:
        # The saturation stop, or the stability stop that replaces it, is checked once per stability batch: an unset
        # stab_trials takes the default batch, and an explicit 0 cannot run it.
        if stab_trials is not None:
            raise ValueError(
                "stab_trials=0 cannot run the saturation stop, which is checked once per stability batch: pass a "
                "positive stab_trials (default 40), or end the search another way (trials, or "
                "low_weight_params={'saturationTarget': 0} with another stop)"
            )
        params_eff["stabTrials"] = DEFAULT_LOW_WEIGHT_STAB_TRIALS
    if stab_target is not None or "stabTarget" in params_eff:
        # An explicit stab_target counts consecutive stable batches.
        # The monitor tests retained classes; completeness is checked separately.
        params_eff["stabTarget"] = int(resolved_stab_target)
    if "stabTarget" in params_eff and int(params_eff.get("stabTarget", 0) or 0) <= 0:
        if (
            low_weight_class_count_eff == 0
            and _as_bool(params_eff.get("rankAwareExit"), default=False)
            and int(params_eff.get("stabTrials", 0) or 0) > 0
        ):
            params_eff["stabTarget"] = 5
            params_eff["stableCw"] = True
            if cc_walk and "ccConfirmationBatches" not in params_eff:
                params_eff["ccConfirmationBatches"] = 1
        else:
            # Zero disables stability on every route.
            params_eff["stabTarget"] = 0
            # A positive saturationTarget runs the native monitor on its own.
            params_eff["stableCw"] = False
    elif int(params_eff.get("stabTrials", 0) or 0) > 0 and int(params_eff.get("stabTarget", 0) or 0) > 0:
        params_eff["stableCw"] = True
    if (
        low_weight_class_count_eff == 0
        and _as_bool(params_eff.get("stableCw"), default=False)
        and "rankAwareExit" not in params_eff
    ):
        # A requested stability window in class-count-0 mode remains decisive
        # alongside the rank-support exit; both stay opt-in.
        params_eff["rankAwareExit"] = True
    # Forward input rowspace rank so the kernel can rank-aware-exit.
    if "inputRank" not in params_eff:
        params_eff["inputRank"] = int(rank)
    search_params_eff = dict(params_eff)
    search_params_eff["tb"] = int(search_tb)

    # Cheap preflight feasibility estimate -- microseconds, no allocation --
    # BEFORE any native dispatch, so a misconfigured p1/p2/window fails fast
    # with a clear error.
    stern_preflight = _estimate_stern_feasibility(
        rank=int(rank),
        cols=int(search_cols),
        params_eff=search_params_eff,
        memory_budget_mb=int(resolved_memory_budget_mb),
        input_rows=int(rows_in),
        seed_count=int(seed_count_native),
        threads=int(threads),
        result_transport="packed",
        unsafe_unbounded_memory=bool(unsafe_override_stern_feasibility),
        unsafe_unbounded_work=bool(unsafe_override_stern_feasibility),
    )
    _raise_if_stern_infeasible(stern_preflight, unsafe_override=bool(unsafe_override_stern_feasibility))

    cpp_kwargs: dict[str, Any] = {
        "params": search_params_eff,
        "seed": int(seed),
        "seed_count": int(seed_count_native),
        "threads": int(threads),
        # The retained-row cap is applied Python-side after
        # class filtering (the native value would cap before retention);
        # in-search memory is bounded by the kernel row-store guard.
        "max_vectors": 0,
        "low_weight_class_count": int(low_weight_class_count_eff),
        "low_weight_timeout_sec": float(params_eff["lowWeightTimeoutSec"]),
        "memory_budget_mb": int(resolved_memory_budget_mb),
        "tb": int(search_tb),
    }
    if unsafe_override_stern_feasibility:
        cpp_kwargs["unsafe_unbounded_memory"] = True
        # The public override says "run this anyway". Leaving the native
        # automatic work bound armed would refuse the very configuration the
        # caller just accepted responsibility for, on a route whose own
        # preflight has already been waived.
        cpp_kwargs["unsafe_unbounded_work"] = True
    search_generator: np.ndarray | PackedRows = generator
    if internal_tripled_lift:
        search_generator = (
            lift_symplectic_rows_to_tripled(generator)
            if sparse_csr is None
            else _lift_sparse_symplectic_rows_to_tripled(sparse_csr)
        )
    cpp_kwargs["_canonical_binary"] = True
    cpp_payload, result_rows = _run_stern_ge_cpp(
        search_generator,
        **cpp_kwargs,
    )
    del search_generator
    native_output_rows = int(result_rows.shape[0])
    # Native helpers disclose every positive, in-range row offered
    # to their deduper.  Substituted runners that omit the counter fall back
    # to the returned unique-row count, which is also the floor of the
    # reported value.
    native_raw_candidate_rows = max(
        native_output_rows,
        int(cpp_payload.get("candidate_rows", native_output_rows) or 0),
    )
    native_duplicate_rows = max(0, int(cpp_payload.get("native_duplicate_rows", 0) or 0))
    if internal_tripled_lift:
        if result_rows.ndim != 2 or int(result_rows.shape[1]) != int(search_cols):
            raise RuntimeError("native Stern helper returned rows with the wrong width for the internal tripled search")
        # Projection is the first 2n columns.
        result_rows = (
            result_rows.prefix(int(cols)) if isinstance(result_rows, PackedRows) else result_rows[:, : int(cols)]
        )

    include_generator_rows = _as_bool(params_eff.get("includeBasisRows"), default=True)
    weight_floor = max(0, int(params_eff.get("weightFloor", 0) or 0))
    weight_ceiling = max(0, int(params_eff.get("weightCeiling", 0) or 0))
    auto_search_ceiling = _as_bool(params_eff.get("sternWeightCeilingAuto"), default=False)
    native_stream_retention = _as_bool(
        cpp_payload.get("native_stream_retention_enabled"),
        default=False,
    )
    # Carry generator rows through retention to preserve the spanning frontier.
    # Apply explicit weight bounds below.
    preserve_seed_frontier_in_python = bool(
        include_generator_rows
        and int(low_weight_class_count_eff) > 0
        and (native_stream_retention or auto_search_ceiling)
    )
    seed_weight_ceiling = 0 if auto_search_ceiling else int(weight_ceiling)
    # `_row_weights` was already computed for native search setup, so reuse
    # it to count/filter seeds without another full matrix scan. Only the
    # internal automatic *search* ceiling is omitted here; an explicit
    # caller ceiling remains authoritative.
    seed_keep = _row_weights > 0
    if weight_floor > 0:
        seed_keep &= _row_weights >= int(weight_floor)
    if seed_weight_ceiling > 0:
        seed_keep &= _row_weights <= int(seed_weight_ceiling)
    input_generator_seed_rows = int(np.count_nonzero(seed_keep)) if include_generator_rows else 0
    python_seed_keep = seed_keep
    if preserve_seed_frontier_in_python:
        # Do not send supplied seeds that the final native class store
        # already owns through verification/deduplication a second time.
        # A truncated/cap-limited transport cannot prove that ownership, so
        # the conservative path retains the full explicitly bounded block.
        native_seed_output_complete = not (
            _as_bool(cpp_payload.get("result_truncated"), default=False)
            or _as_bool(cpp_payload.get("postprocess_memory_limited"), default=False)
            or _as_bool(cpp_payload.get("stern_memory_capacity_reached"), default=False)
        )
        native_retained_classes = cpp_payload.get("retained_weight_classes")
        if native_seed_output_complete and isinstance(native_retained_classes, (list, tuple)):
            native_class_values = np.asarray(
                [int(weight) for weight in native_retained_classes],
                dtype=np.int64,
            )
            if native_class_values.size:
                python_seed_keep = seed_keep & ~np.isin(_row_weights, native_class_values)
    seed_block: np.ndarray | PackedRows
    if not preserve_seed_frontier_in_python:
        # When no native prune can hide a required seed class, the
        # kernel's verified packed result remains authoritative.
        seed_block = np.zeros((0, int(cols)), dtype=np.int8)
    else:
        # One block preserves the rank-frontier seeds hidden by native
        # search pruning.
        seed_block = _stern_seed_candidate_block(
            generator,
            python_seed_keep,
            cols=int(cols),
        )
    # In-process kernel rows are XOR combinations of generator rows and belong
    # to the rowspace by construction; rows from external runners are checked
    # against `rowspace_pivots` in the same weight/dedup pass.
    kernel_rows_in_process = str(cpp_payload.get("binding_transport", "")).startswith("nanobind")
    tail_weight_metric = resolve_weight_metric(weight_metric_req, int(tb_eff))
    verified, zero_rows, invalid_rows = _verify_rows(
        result_rows,
        basis=basis,
        rowspace_pivots=None if kernel_rows_in_process else rowspace_pivots,
        cols=int(cols),
        weight_metric=tail_weight_metric,
        tb=int(tb_eff),
    )
    del result_rows
    if invalid_rows:
        raise RuntimeError(
            f"the Stern kernel returned {int(invalid_rows)} non-binary row(s) or row(s) "
            "outside the input GF(2) rowspace"
        )
    if int(seed_block.shape[0]):
        # Supplied seeds were already filtered to positive weight in this
        # same metric, so the join only owes them their views.
        seeds = (
            _fused_candidates_from_packed(seed_block, weight_metric=tail_weight_metric, tb=int(tb_eff))
            if isinstance(seed_block, PackedRows)
            else _fused_candidates_from_rows(
                seed_block,
                cols=int(cols),
                weight_metric=tail_weight_metric,
                tb=int(tb_eff),
            )
        )
        verified = seeds.extend(verified) if len(verified) else seeds
    python_seed_rows_added = int(seed_block.shape[0])
    candidate_rows_for_tail = int(native_raw_candidate_rows + python_seed_rows_added)
    del seed_block

    # Seeds requested vs seeds spent: a time cutoff can stop a run before every
    # requested seed has started. The native engine resolves the automatic
    # seed count (it caps CC walks at the trial budget), so its echo is
    # authoritative.
    seed_count = int(cpp_payload.get("seed_count") or seed_count)
    seeds_planned = _seed_list(seed, seed_count)
    seeds_run = native_seeds_run(cpp_payload, seeds_planned)

    completion_rank = int(
        _param_value(
            params_eff,
            "autkitCompleteRank",
            EXHAUSTIVE_MAX_RANK,
        )
    )
    thread_budget = _stern_thread_budget(
        cpp_payload,
        requested_threads=int(threads),
        seed_count=int(seed_count),
    )
    reported_effective_threads = _positive_thread_field(cpp_payload, "effective_threads", thread_budget.seed_workers)
    completion_combination_limit = _completion_combination_limit(params_eff)
    params_eff["autkitCompleteCombinationLimit"] = int(completion_combination_limit)
    vectors, fragment = _finish_verified_search(
        verified,
        basis=basis,
        cols=int(cols),
        rank=int(rank),
        class_count=int(low_weight_class_count_eff),
        completion_rank=int(completion_rank),
        completion_combination_limit=int(completion_combination_limit),
        max_vectors_eff=int(max_vectors_eff),
        tb_eff=int(tb_eff),
        candidate_rows=int(candidate_rows_for_tail),
        completion_max_bytes=int(completion_memory_budget_bytes),
        weight_metric=weight_metric_req,
        weight_floor=weight_floor,
        weight_ceiling=seed_weight_ceiling,
        diagnostics=diagnostics_level,
    )
    # The packed native row store drops duplicate attempts before Python
    # receives the unique result block.  Add that exact counter to the shared
    # tail's own completion/dedup count.
    fragment["duplicate_rows"] = int(fragment.get("duplicate_rows", 0) or 0) + int(native_duplicate_rows)
    payload = {
        "status": "ok",
        "method": "autkit-stern-ge-cpp",
        "backend": "autkit-cpp",
        "binding_transport": str(
            cpp_payload.get(
                "binding_transport",
                "nanobind",
            )
        ),
        "rows_h": int(rows_in),
        "cols": int(cols),
        "tb": int(tb_eff),
        "input_rank": int(rank),
        "zero_rows": int(zero_rows),
        "candidate_rows": int(candidate_rows_for_tail),
        "native_candidate_rows": int(native_output_rows),
        "native_raw_candidate_rows": int(native_raw_candidate_rows),
        "native_duplicate_rows": int(native_duplicate_rows),
        "input_generator_seed_rows": int(input_generator_seed_rows),
        "input_generator_seed_source": "supplied-generator-rows" if include_generator_rows else "disabled",
        "input_generator_seed_owner": (
            "disabled"
            if not include_generator_rows
            else (
                "python-rank-support-frontier"
                if preserve_seed_frontier_in_python and python_seed_rows_added > 0
                else "native-kernel"
            )
        ),
        "input_generator_seed_rows_python_added": int(python_seed_rows_added),
        "stern_auto_search_ceiling_seed_frontier_bypass": bool(
            auto_search_ceiling and preserve_seed_frontier_in_python and python_seed_rows_added > 0
        ),
        "native_best_permutation_rows": int(cpp_payload.get("native_best_permutation_rows", native_output_rows) or 0),
        "native_stream_retention_enabled": _as_bool(
            cpp_payload.get("native_stream_retention_enabled"),
            default=False,
        ),
        "native_stream_pruned_rows": int(cpp_payload.get("native_stream_pruned_rows", 0) or 0),
        "native_stream_rows_seen_before_prune": int(
            cpp_payload.get("native_stream_rows_seen_before_prune", native_output_rows) or 0
        ),
        "native_stream_max_rows_held": int(cpp_payload.get("native_stream_max_rows_held", native_output_rows) or 0),
        "native_row_store_memory_guard_rows": int(cpp_payload.get("native_row_store_memory_guard_rows", 0) or 0),
        "native_row_store_guard_pruned_rows": int(cpp_payload.get("native_row_store_guard_pruned_rows", 0) or 0),
        # The common fields every sampler fills, with the same meaning as random-GE's.
        "rank_frontier_weight": int(cpp_payload.get("rank_frontier_weight", 0) or 0),
        "low_weight_trials_done": int(cpp_payload.get("low_weight_trials_done", 0) or 0),
        "native_rank_frontier_checks": int(cpp_payload.get("native_rank_frontier_checks", 0) or 0),
        "result_truncated": _as_bool(cpp_payload.get("result_truncated"), default=False),
        "postprocess_memory_limited": _as_bool(
            cpp_payload.get("postprocess_memory_limited"),
            default=False,
        ),
        "native_search_sec": cpp_payload.get("native_search_sec"),
        "native_drain_sec": cpp_payload.get("native_drain_sec"),
        "native_timing_complete": _as_bool(
            cpp_payload.get("native_timing_complete"),
            default=(
                cpp_payload.get("native_search_sec") is not None and cpp_payload.get("native_drain_sec") is not None
            ),
        ),
        "stern_best_weight_trial_count": int(cpp_payload.get("stern_best_weight_trial_count", 0) or 0),
        "low_weight_stability_enabled": _as_bool(
            cpp_payload.get("low_weight_stability_enabled"),
            default=_as_bool(params_eff.get("stableCw"), default=False),
        ),
        "low_weight_batches_done": int(cpp_payload.get("low_weight_batches_done", 0) or 0),
        "low_weight_stable_batches": int(cpp_payload.get("low_weight_stable_batches", 0) or 0),
        "low_weight_stop_reason": str(cpp_payload.get("low_weight_stop_reason", "disabled") or "disabled"),
        "low_weight_timeout_sec": float(params_eff.get("lowWeightTimeoutSec", 0.0) or 0.0),
        "stern_pair_candidates": int(cpp_payload.get("stern_pair_candidates", 0) or 0),
        "stern_window_matches": int(cpp_payload.get("stern_window_matches", 0) or 0),
        "stern_prune_skipped_pairs": int(cpp_payload.get("stern_prune_skipped_pairs", 0) or 0),
        "stern_memory_capacity_reached": _as_bool(cpp_payload.get("stern_memory_capacity_reached"), default=False),
        "stern_memory_capacity_rejected_rows": int(cpp_payload.get("stern_memory_capacity_rejected_rows", 0) or 0),
        "stern_memory_unsafe_override_requested": _as_bool(
            cpp_payload.get("stern_memory_unsafe_override_requested"),
            default=False,
        ),
        "stern_cc_walk_used": _as_bool(cpp_payload.get("stern_cc_walk_used"), default=False),
        "stern_cc_confirmation_used": _as_bool(cpp_payload.get("stern_cc_confirmation_used"), default=False),
        "stern_cc_confirmation_completed": _as_bool(cpp_payload.get("stern_cc_confirmation_completed"), default=False),
        "stern_cc_confirmation_passed": _as_bool(cpp_payload.get("stern_cc_confirmation_passed"), default=False),
        "stern_cc_confirmation_batches": int(cpp_payload.get("stern_cc_confirmation_batches", 0) or 0),
        # Applied CC1 budget and cadence, and the phase-separated cost they
        # buy. The walk trades independence for cheaper trials and pays that
        # back in full-RREF confirmation, so a single duration cannot attribute
        # the run; these separate the two phases.
        "stern_cc_confirmation_target": int(cpp_payload.get("stern_cc_confirmation_target", 0) or 0),
        "stern_cc_restart_interval": int(cpp_payload.get("stern_cc_restart_interval", 0) or 0),
        "stern_cc_walk_evaluations": int(cpp_payload.get("stern_cc_walk_evaluations", 0) or 0),
        "stern_cc_walk_seconds": float(cpp_payload.get("stern_cc_walk_seconds", 0.0) or 0.0),
        "stern_cc_confirmation_rrefs": int(cpp_payload.get("stern_cc_confirmation_rrefs", 0) or 0),
        "stern_cc_confirmation_seconds": float(cpp_payload.get("stern_cc_confirmation_seconds", 0.0) or 0.0),
        "stern_cc_restarts": int(cpp_payload.get("stern_cc_restarts", 0) or 0),
        "stern_inner_threads": int(cpp_payload.get("stern_inner_threads", 0) or 0),
        "stern_inner_parallel_windows": int(cpp_payload.get("stern_inner_parallel_windows", 0) or 0),
        "stern_subset_plan_cache_hits": int(cpp_payload.get("stern_subset_plan_cache_hits", 0) or 0),
        "stern_subset_plan_cache_builds": int(cpp_payload.get("stern_subset_plan_cache_builds", 0) or 0),
        "stern_subset_plan_cached_entries": int(cpp_payload.get("stern_subset_plan_cached_entries", 0) or 0),
        "stern_adaptive_window_raises": int(cpp_payload.get("stern_adaptive_window_raises", 0) or 0),
        "stern_adaptive_window_lowers": int(cpp_payload.get("stern_adaptive_window_lowers", 0) or 0),
        "stern_effective_window_min": int(cpp_payload.get("stern_effective_window_min", 0) or 0),
        "stern_effective_window_max": int(cpp_payload.get("stern_effective_window_max", 0) or 0),
        # The kernel emits the feasibility estimate and its inputs. Expose
        # them at the public level with stable numeric types; native C++ doubles
        # may otherwise arrive as int or float depending on magnitude.
        "stern_estimated_window_matches": float(cpp_payload.get("stern_estimated_window_matches", 0.0) or 0.0),
        "stern_window_left_entries": float(cpp_payload.get("stern_window_left_entries", 0.0) or 0.0),
        "stern_window_right_entries": float(cpp_payload.get("stern_window_right_entries", 0.0) or 0.0),
        "stern_estimated_window_bits": int(cpp_payload.get("stern_estimated_window_bits", 0) or 0),
        # Applied provenance of the bound the estimate above is measured
        # against. `stern_feasibility_bound_requested` is what the caller
        # declared and `..._applied` is what the engine enforced, which differ
        # exactly when the automatic bound supplied it; zero applied means the
        # unsafe opt-out disabled the guard.
        "stern_feasibility_bound_requested": float(cpp_payload.get("stern_feasibility_bound_requested", 0.0) or 0.0),
        "stern_feasibility_bound_applied": float(cpp_payload.get("stern_feasibility_bound_applied", 0.0) or 0.0),
        "stern_feasibility_bound_defaulted": _as_bool(
            cpp_payload.get("stern_feasibility_bound_defaulted"),
            default=False,
        ),
        "stern_feasibility_unsafe_override_requested": _as_bool(
            cpp_payload.get("stern_feasibility_unsafe_override_requested"),
            default=False,
        ),
        "stern_window_exceeds_key_width": _as_bool(cpp_payload.get("stern_window_exceeds_key_width"), default=False),
        # An explicit window the free columns could not host: the request, beside the applied params["window"].
        # Record whether native window matching executed.
        "stern_birthday_executed": _as_bool(cpp_payload.get("stern_birthday_executed"), default=False),
        # Keep the requested worker count beside the native effective count.
        # The native count describes actual seed workers.
        "requested_threads": int(threads),
        "effective_threads": int(reported_effective_threads),
        "thread_budget": thread_budget.as_dict(),
        "seed_count": int(seed_count),
        "seed_runs": int(len(seeds_run)),
        "seeds": [int(x) for x in seeds_run],
        "planned_seeds": [int(x) for x in seeds_planned],
        "memory_budget_mb": int(resolved_memory_budget_mb),
        "params": normalize_json_value(params_eff),
        # The native side's own applied-config echo, forwarded only when the
        # native payload disclosed it.
        **(
            {"native_params": dict(cpp_payload["native_params"])}
            if isinstance(cpp_payload.get("native_params"), dict)
            else {}
        ),
        **cast(dict[str, object], normalize_json_value(stern_preflight)),
        "search_matrix": "rowspace-generator",
        "low_weight_result_transport": str(
            cpp_payload.get("low_weight_result_transport", "autkit-cpp-nanobind-packed")
        ),
        # The kernel's own weight counts, before the shared retention and completion tail.
        "native_weight_counts": normalize_json_value(cpp_payload.get("weight_counts", {})),
        "occurrence_weight_counts": normalize_json_value(cpp_payload.get("occurrence_weight_counts", {})),
        "occurrence_weight_counts_exact_to": int(cpp_payload.get("occurrence_weight_counts_exact_to", 0) or 0),
        "generated_rows": int(cpp_payload.get("generated_rows", 0) or 0),
        "trial_generated_rows": int(cpp_payload.get("trial_generated_rows", 0) or 0),
        "seed_rows_replayed": int(cpp_payload.get("seed_rows_replayed", 0) or 0),
        "candidate_generated_rows": int(cpp_payload.get("candidate_generated_rows", 0) or 0),
        "incomplete_estimate": float(cpp_payload.get("incomplete_estimate", -1.0)),
        "coupon_estimate": float(cpp_payload.get("coupon_estimate", -1.0)),
        "missing_estimate": float(cpp_payload.get("missing_estimate", -1.0)),
        # The rigorous sampler's miss-probability bound (None when it did not run).
        "sampler_bound": _checked_sampler_bound(cpp_payload, fragment, resolve_weight_metric(None, int(tb_eff))),
        "low_weight_rows_below_min_hits": int(cpp_payload.get("low_weight_rows_below_min_hits", 0)),
        # The saturation stop's inputs at its last check, to recompute incomplete_estimate, and the stop itself,
        # as a random-GE search reports them.
        "windowed_hits": bool(cpp_payload.get("windowed_hits", False)),
        "saturation_classes": normalize_json_value(cpp_payload.get("saturation_classes", {})),
        "saturation_target": float(params_eff.get("saturationTarget", 0.0) or 0.0),
        "saturation_min_hits": _saturation_min_hits(params_eff.get("saturationMinHits", DEFAULT_SATURATION_MIN_HITS)),
        # Seed streams and CC walks merged in rounds: the rounds run and the share of worker time no stream ran.
        "stern_rounds": int(cpp_payload.get("stern_rounds", 0) or 0),
        "stern_round_idle_share": float(cpp_payload.get("stern_round_idle_share", 0.0) or 0.0),
        "unique_target_reached_sec": float(cpp_payload.get("unique_target_reached_sec", -1.0)),
        "unique_target_reached_evaluations": int(cpp_payload.get("unique_target_reached_evaluations", 0) or 0),
        "occurrence_weight_count_metric": str(
            cpp_payload.get("occurrence_weight_count_metric", "block-support" if int(tb_eff) > 1 else "hamming")
        ),
        # Shared retention -> completion -> dedup -> weight-count fragment
        # (incl. the low_weight_* report keys); see `_finish_verified_search`.
        **fragment,
        **completion_memory_budget_report,
    }
    if internal_tripled_lift:
        # The key random-GE sets for the same lift.
        payload["lw_internal_search_representation"] = "tripled-isometry"
    # The C++ search repeats the branch-accurate plan before worker launch.
    # Its live evidence replaces the preflight estimate.
    live_memory_plan = _stern_native_memory_plan_evidence(cpp_payload)
    if live_memory_plan:
        payload.update(live_memory_plan)
    # The native plan saw the one resolved budget as a positive request; the
    # caller's provenance is what decides whether it was the default.
    if native_memory_budget_source == "default-safety-cap":
        payload["stern_memory_budget_defaulted"] = True
        payload["stern_memory_budget_requested_mb"] = int(requested_memory_budget_mb)
    if "lw_search_representation" in cpp_payload:
        payload["lw_search_representation"] = (
            "block-support-tb2" if internal_tripled_lift else str(cpp_payload["lw_search_representation"])
        )
    # The engine's own stop disclosure (a time cutoff reports
    # `low_weight_timeout_status="search-cutoff"`), copied without a default
    # so a missing key reads as "unstated". `low_weight_stop_detail`
    # is the same closed vocabulary random-GE publishes, and `deadline_exceeded`
    # is the same native field random-GE carries through.
    for key in (
        "low_weight_timeout_status",
        "low_weight_class_complete",
        "low_weight_stop_detail",
        "deadline_exceeded",
    ):
        if key in cpp_payload:
            payload[key] = cpp_payload[key]
    if _as_bool(cpp_payload.get("stern_memory_capacity_reached"), default=False):
        payload["native_search_incomplete"] = True
        payload["result_truncated"] = True
        if str(cpp_payload.get("low_weight_stop_reason", "")) != "timeout":
            payload["low_weight_stop_reason"] = "memory-budget"
        if payload.get("completion_exact") is not True:
            payload["low_weight_class_complete"] = False
    for key in (
        "low_weight_timeout_scope",
        "search_timeline_scope",
        "search_timeline",
        "search_timelines",
    ):
        if key in cpp_payload:
            payload[key] = cpp_payload[key]
    # A truncated search never certifies its retained classes complete, however
    # completion described the rows it could reach.
    if payload.get("result_truncated") is True:
        revoke_truncated_completion_claims(payload)
    # Last, and after every native echo has been merged: the level owns which
    # views this payload publishes, so a key the C++ summarizer reported for
    # its own pre-retention row set cannot reintroduce a withheld view.
    attach_diagnostics_level(payload, diagnostics_level)
    attach_validation_level(payload, validation_level)
    return payload, vectors


def run_stern_low_weight(
    matrix: np.ndarray,
    *,
    params: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    seed_count: int | None = None,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    threads: int = 0,
    max_vectors: int | None = None,
    low_weight_class_count: int = 0,
    low_weight_timeout_sec: float | None = None,
    memory_budget_mb: int = 0,
    memory_guard_rows: int | None = None,
    tb: int = 1,
    unsafe_override_stern_feasibility: bool = False,
    weight_metric: str | None = None,
    diagnostics: str | None = None,
    validation: str | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    """Search a binary rowspace with the Stern kernel.

    Two-block `[X|Z]` inputs are searched on their tripled lift and projected
    back before return. See `docs/low_weight_params.md` for `params` keys.

    Args:
        matrix: Binary generator rows.
        params: Stern parameter dictionary (`docs/low_weight_params.md`).
        seed: Random seed.
        seed_count: Independent seed streams (`None` or `0` uses the shared counter).
        trials: Evaluation budget (`None` runs until saturation or cutoff).
        stab_trials: Evaluations per stability batch.
        stab_target: Consecutive stable batches to stop (`0` disables stability stopping).
        threads: Worker ceiling (`0` uses available CPUs, `-1` all hardware threads).
        max_vectors: Soft retained-row cap (`None` is unbounded; whole classes are kept).
        low_weight_class_count: Lightest classes to retain (`0` keeps the rank frontier).
        low_weight_timeout_sec: Native search cutoff in seconds.
        memory_budget_mb: Allocation budget in MiB (`0` derives from available memory).
        memory_guard_rows: Row count triggering whole-class eviction (`None` or `0` derives from budget).
        tb: Column block count (`1` binary, `2` symplectic, `3` tripled).
        unsafe_override_stern_feasibility: Bypass preflight work and automatic birthday-match caps.
        weight_metric: `"hamming"`, `"block-support"` or `None` to infer from `tb`.
        diagnostics: `"minimal"`, `"summary"` (default) or `"full"`.
        validation: `"certified"` (default); `"trusted-store"` raises without a store.

    Returns:
        (payload, rows), with binary rows in the input layout. Payload contains
        the shared low-weight fields from find_low_weight_codewords, plus
        resolved_weight_metric, native parameters, stern_preflight_* estimates,
        stern_birthday_executed, stern_window_exceeds_key_width, stern_feasibility_bound_applied,
        max_vectors_class_cap_bypassed, stern_memory_capacity_reached,
        requested_threads, effective_threads and stern_inner_threads.

    Raises:
        ValueError: Parameters, layout or resource estimates reject the run.
    """

    payload, rows = _run_stern_low_weight_impl(
        matrix,
        params=params,
        seed=seed,
        seed_count=seed_count,
        trials=trials,
        stab_trials=stab_trials,
        stab_target=stab_target,
        threads=threads,
        max_vectors=max_vectors,
        low_weight_class_count=low_weight_class_count,
        low_weight_timeout_sec=low_weight_timeout_sec,
        memory_budget_mb=memory_budget_mb,
        memory_guard_rows=memory_guard_rows,
        tb=tb,
        unsafe_override_stern_feasibility=unsafe_override_stern_feasibility,
        weight_metric=weight_metric,
        diagnostics=diagnostics,
        validation=validation,
    )
    return payload, rows.dense()


def _run_stern_low_weight_prepared(
    matrix: np.ndarray,
    *,
    prepared_code: PreparedCode | None,
    **kwargs: Any,
) -> tuple[dict[str, object], PackedRows]:
    """Run Stern on `matrix`, reusing `prepared_code` (identity-checked) when given."""

    return _run_stern_low_weight_impl(
        matrix,
        _prepared_code=prepared_code,
        **kwargs,
    )


__all__ = [
    "STERN_GE_DEFAULT_PARAMS",
    "STERN_LW_MODES",
    "STERN_PARAM_KEYS",
    "is_stern_ge_mode",
    "run_stern_low_weight",
]
