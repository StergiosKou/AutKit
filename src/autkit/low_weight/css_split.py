"""Search CSS sides and complete mixed pairs by global Pauli-weight class."""

from __future__ import annotations

import operator
import time
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np

from .._linalg.gf2_matmul import gf2_matmul_is_zero
from .._linalg.gf2_rref import gf2_rref_rows
from .._linalg.packing import bitwise_population_count
from ..automorphism.binary_code_helpers import dedup_binary_rows, sorted_unique_binary_rows
from ..matrix_io import coerce_binary_matrix
from ..runtime.deadline import remaining_sec
from ._low_weight_common import PYTHON_COMPLETION_MAX_RANK, _resolve_completion_memory_budget
from .exceptions import RepresentationNotApplicableError
from .finalization import (
    COMPLETION_SECONDS_CACHE_KEY,
    WEIGHT_METRIC_HAMMING,
    _complete_rows_for_weights_with_report_cached,
    _rank_of_row_list,
    _weight_counts_dict,
)
from .symplectic_representation import lift_symplectic_rows_to_tripled

CSS_SPLIT_PAIR_TILE_BYTES = 32 * 1024 * 1024
CSS_SPLIT_PAIR_MAX_CANDIDATES = 2_000_000_000
CSS_SPLIT_PAIR_MAX_OUTPUT_BYTES = 1 << 30


class CssSplitOutputLimitError(MemoryError):
    """Exact pair output cannot be materialized or stored within its byte ceiling."""

    def __init__(self, message: str, *, report: Mapping[str, object]) -> None:
        super().__init__(message)
        self.report = dict(report)


def _resolve_output_byte_cap(value: int | None) -> int:
    """Validate the dense pair-output ceiling, resolving the default late."""
    if value is None:
        return int(CSS_SPLIT_PAIR_MAX_OUTPUT_BYTES)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("css-split output_byte_cap must be a non-negative integer or None")
    resolved = int(value)
    if resolved < 0:
        raise ValueError("css-split output_byte_cap must be >= 0")
    return resolved


def _strict_weight_interval(value: object) -> list[int]:
    """Return a sorted positive integer interval without lossy coercion."""
    try:
        raw = list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError("css-split weights_keep must be an iterable of positive integers") from exc
    weights: set[int] = set()
    for item in raw:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError("css-split weights_keep entries must be positive integers")
        try:
            weight = operator.index(item)
        except TypeError as exc:
            raise TypeError("css-split weights_keep entries must be positive integers") from exc
        if weight <= 0:
            raise ValueError("css-split weights_keep entries must be > 0")
        weights.add(int(weight))
    keep = sorted(weights)
    if keep and keep != list(range(int(keep[0]), int(keep[-1]) + 1)):
        raise ValueError("css-split pair completion requires a contiguous inclusive weight interval")
    return keep


def _strict_block_rows(value: object) -> int:
    """Validate the positive pair-scan row tile count without bool/float coercion."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("css-split block_rows must be a positive integer")
    try:
        resolved = operator.index(value)
    except TypeError as exc:
        raise TypeError("css-split block_rows must be a positive integer") from exc
    if resolved <= 0:
        raise ValueError("css-split block_rows must be > 0")
    return int(resolved)


# One classical side search: `run_side(matrix, side=..., seed=...,
# low_weight_class_count=..., weight_ceiling=...) -> (payload, rows)`.
CssSplitSideRunner = Callable[..., tuple[dict[str, object], np.ndarray]]

# Applied-budget quantities and the payload spellings that carry them,
# preferred spelling first. Both routes emit three of the four verbatim; the
# trials cap is `iterCount` on Stern and `trials` on random-GE.
_SIDE_BUDGET_PARAM_SPELLINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("trials_cap", ("iterCount", "trials")),
    ("timeout_sec", ("lowWeightTimeoutSec",)),
    ("stab_trials", ("stabTrials",)),
    ("stab_target", ("stabTarget",)),
)

# The evaluation counter every route publishes: a side that discloses none has
# not proved what it spent.
_SIDE_EVALUATION_COUNTER = "low_weight_trials_done"

# Read the searched basis rank: input_rank for Stern, rows_basis for random-GE.
# Check it against the basis used by the ceiling walk.
_SIDE_INPUT_RANK_SPELLINGS: tuple[str, ...] = ("input_rank", "rows_basis")

# Capacity options and their payload spellings, most preferred first. Record a
# value only when the route discloses and applies it: Stern reports all three,
# while random-GE reports only its active limits.
_SIDE_CAPACITY_SPELLINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("max_vectors", ("max_vectors",)),
    ("memory_guard_rows", ("native_row_store_memory_guard_rows", "memory_guard_rows")),
    ("memory_budget_mb", ("memory_budget_mb",)),
)


_EXHAUSTIVE_ROWSPACE_STOP_REASON = "exhaustive-rowspace"


def _proved_by_rowspace_enumeration(payload: Mapping[str, object]) -> bool:
    """Return true only for a side that enumerated its rowspace and proved it.

    Every clause is required, and together they are unreachable by a bounded
    search: an iterative route names its stop, spends trials, and does not claim
    an exhaustive completion mode. The trial count must be a disclosed zero,
    so an absent counter fails the check.
    """
    return (
        payload.get("completion_mode") == _EXHAUSTIVE_ROWSPACE_STOP_REASON
        and payload.get("completion_exact") is True
        and payload.get("low_weight_trials_done") == 0
        and not isinstance(payload.get("low_weight_trials_done"), bool)
    )


def _side_search_evidence(
    payload: Mapping[str, object],
    *,
    input_rank: int,
) -> dict[str, object]:
    """Extract one side's applied search budget and exact evaluation counter."""
    if input_rank == 0:
        return {
            "search_applied": False,
            "nonapplication_reason": "zero-rank",
            "applied_budget": None,
            "evaluations": 0,
            "evaluation_counter": None,
            "stop_reason": "zero-rank",
            "engine_evidence": dict(payload),
        }

    params = payload.get("native_params")
    if not isinstance(params, Mapping):
        raise ValueError("css-split side payload is missing its native applied-params echo")
    resolved_params: dict[str, object] = {}
    missing_params: list[str] = []
    for option, spellings in _SIDE_BUDGET_PARAM_SPELLINGS:
        present = [key for key in spellings if key in params]
        if not present:
            missing_params.append(spellings[0])
            continue
        resolved_params[option] = params[present[0]]
    if missing_params:
        raise ValueError(f"css-split side payload is missing applied budget keys: {missing_params!r}")
    if _SIDE_EVALUATION_COUNTER not in payload:
        raise ValueError("css-split side payload must disclose one evaluation count")
    counter = _SIDE_EVALUATION_COUNTER
    evaluations = payload[counter]
    if isinstance(evaluations, bool) or not isinstance(evaluations, int) or evaluations < 0:
        raise ValueError("css-split side evaluation count must be a non-negative integer")
    stability_enabled = payload.get("low_weight_stability_enabled")
    if not isinstance(stability_enabled, bool):
        raise ValueError("css-split side payload must disclose whether stability was applied")
    stop_reason = payload.get("low_weight_stop_reason")
    if isinstance(stop_reason, str) and not stop_reason and _proved_by_rowspace_enumeration(payload):
        # Normalize an enumerated side's empty stop field to exhaustive-rowspace.
        # Keep the applied-search flag and configured budget.
        stop_reason = _EXHAUSTIVE_ROWSPACE_STOP_REASON
    if not isinstance(stop_reason, str) or not stop_reason:
        raise ValueError("css-split side payload must disclose its stop reason")
    capacity: dict[str, object] = {}
    for option, spellings in _SIDE_CAPACITY_SPELLINGS:
        disclosed = [key for key in spellings if key in payload]
        if disclosed:
            capacity[option] = payload[disclosed[0]]
    if "memoryGuardRows" in params:
        # Stern's row store reports the guard it derived below its planned
        # capacity; the configured guard is the native parameter echo.
        capacity["memory_guard_rows"] = params["memoryGuardRows"]
    return {
        "search_applied": True,
        "applied_budget": {
            "trials_cap": resolved_params["trials_cap"],
            "timeout_sec": resolved_params["timeout_sec"],
            "stab_trials": resolved_params["stab_trials"],
            "stab_target": resolved_params["stab_target"],
            "stability_enabled": stability_enabled,
            "capacity": capacity,
        },
        "evaluations": int(evaluations),
        "evaluation_counter": counter,
        "stop_reason": stop_reason,
        "engine_evidence": dict(payload),
    }


def _as_unique_nonzero_rows(rows: object, cols: int) -> np.ndarray:
    """Normalize search output to unique nonzero binary rows of width `cols`."""
    arr = coerce_binary_matrix(rows, allow_1d_row=True)
    if arr.size == 0:
        return np.zeros((0, int(cols)), dtype=np.int8)
    if int(arr.shape[1]) != int(cols):
        raise ValueError(f"css-split side rows must have {int(cols)} columns, got {int(arr.shape[1])}")
    arr = arr[arr.any(axis=1)]
    if arr.shape[0] == 0:
        return np.zeros((0, int(cols)), dtype=np.int8)
    return sorted_unique_binary_rows(arr)


def css_rowspace_decompose(symplectic_rows: object) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Decompose the rowspace `S` of `[X | Z]` rows into its pure subgroups.

    Returns `(Hx, Hz, s, a, b)`: deterministic RREF bases of
    `S_X = S n (F_2^n x {0})` (`Hx`: the X halves, `a` rows) and
    `S_Z = S n ({0} x F_2^n)` (`Hz`: the Z halves, `b` rows), plus
    `s = dim S`. Because a common element of `S_X` and `S_Z` has both
    halves zero, `S_X + S_Z` is always a direct sum inside `S`, so `S` is
    CSS-decomposable -- `S = S_X (+) S_Z` -- exactly when `a + b == s`;
    the defect `r = s - a - b` measures how far from CSS the rowspace is.

    Zero-block extraction: in the RREF of `[X | Z]` with the X columns
    leading, the rows whose X block vanishes span exactly `S n {x = 0}`
    (any `v` in `S` with `x = 0` cannot involve an X-pivot row, whose
    unique X pivot column would stay lit in the combination). The symmetric
    elimination on `[Z | X]` yields `S_X`. Both bases depend only on the
    rowspace.
    """
    arr = coerce_binary_matrix(symplectic_rows, allow_1d_row=True)
    if arr.ndim != 2 or int(arr.shape[1]) % 2 != 0 or int(arr.shape[1]) <= 0:
        raise ValueError("css_rowspace_decompose expects a 2-D [X | Z] matrix with 2n columns")
    n = int(arr.shape[1]) // 2
    if int(arr.shape[0]) == 0 or not arr.any():
        empty = np.zeros((0, n), dtype=np.int8)
        return empty, empty.copy(), 0, 0, 0
    rref_xz = gf2_rref_rows(arr)
    s = int(rref_xz.shape[0])
    z_rows = rref_xz[~rref_xz[:, :n].any(axis=1)]
    hz = np.ascontiguousarray(z_rows[:, n:]).astype(np.int8, copy=False)
    rref_zx = gf2_rref_rows(np.hstack([arr[:, n:], arr[:, :n]]))
    x_rows = rref_zx[~rref_zx[:, :n].any(axis=1)]
    hx = np.ascontiguousarray(x_rows[:, n:]).astype(np.int8, copy=False)
    return hx, hz, s, int(hx.shape[0]), int(hz.shape[0])


def require_css_presentation(matrix_bin: object) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Split a certified tripled QPCM into commuting X and Z rowspaces.

    Pure rows split directly. Mixed rows use an exact rowspace decomposition.
    A CSS rowspace is rebuilt from canonical pure bases.

    Returns:
        (Hx, Hz, purification), with distinct nonzero n-column int8 side rows.
        purification is {"applied": False} for pure input, or applied=True with
        mixed_generator_rows and ranks s, a, b for the whole, X and Z rowspaces.
        Purified canonical bases span exactly the source rowspace.

    Raises:
        RepresentationNotApplicableError: The stabilizer rowspace has a CSS defect.
        ValueError: The matrix or stabilizer presentation is invalid.
    """
    arr = coerce_binary_matrix(matrix_bin, allow_1d_row=True)
    if arr.ndim != 2 or int(arr.shape[1]) % 3 != 0 or int(arr.shape[1]) <= 0:
        raise ValueError("css-split presentation check expects a 2-D tripled matrix with 3n columns")
    n = int(arr.shape[1]) // 3
    x = arr[:, :n]
    z = arr[:, n : 2 * n]
    x_any = x.any(axis=1)
    z_any = z.any(axis=1)
    mixed = np.flatnonzero(x_any & z_any)
    purification: dict[str, object] = {"applied": False}
    if mixed.size:
        hx_pure, hz_pure, s, a, b = css_rowspace_decompose(arr[:, : 2 * n])
        r = s - a - b
        if r != 0:
            raise RepresentationNotApplicableError(
                "low_weight_representation='css-split' requires a CSS-decomposable stabilizer "
                "rowspace, but the projected [X | Z] rowspace is not CSS-decomposable: "
                f"dim S_X + dim S_Z = {a} + {b} = {a + b} < {s} = dim S (defect r = {r}). "
                "The defect counts the stabilizer-group dimensions no pure-X/pure-Z basis can "
                "reach, so no generator presentation of this code is css-split-searchable; use "
                "low_weight_representation='symplectic' (fast for any certified QPCM) or "
                "'tripled'"
            )
        hx = _as_unique_nonzero_rows(hx_pure, n)
        hz = _as_unique_nonzero_rows(hz_pure, n)
        purification = {
            "applied": True,
            "mixed_generator_rows": int(mixed.size),
            "s": int(s),
            "a": int(a),
            "b": int(b),
        }
    else:
        hx = _as_unique_nonzero_rows(x[x_any], n)
        hz = _as_unique_nonzero_rows(z[z_any], n)
    if hx.shape[0] and hz.shape[0] and not gf2_matmul_is_zero(hx, hz.T):
        raise ValueError(
            "low_weight_representation='css-split' requires commuting CSS sides: "
            "Hx @ Hz^T must vanish over GF(2), but the supplied X and Z generator "
            "blocks anticommute on at least one pair of rows; the input is not a "
            "valid CSS stabilizer presentation"
        )
    return hx, hz, purification


def pair_complete_css_rows(
    x_rows: object,
    z_rows: object,
    *,
    weights_keep: object,
    block_rows: int = 256,
    output_byte_cap: int | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Enumerate mixed CSS rows in a contiguous Pauli-weight interval.

    Each [x|z] row combines nonzero rows from x_rows and z_rows with union
    weight in weights_keep. Sparse weight targets are rejected; a singleton
    is one incremental ceiling step. Bucket bounds [max(a,b), min(a+b,n)]
    skip impossible union weights for side weights a and b.
    Equal supports use a hash join; other pairs use tiled OR and popcount.

    Returns:
        Every qualifying mixed row, untruncated, and candidate/survivor counts,
        packed-deduplication, output-byte, fast-path, peak-tile and timing statistics.

    Raises:
        CssSplitOutputLimitError: Dense int8 output exceeds output_byte_cap,
            independently of the candidate guard; no partial class is returned.
        ValueError: Weight targets or input shapes are invalid.
    """
    t0 = time.perf_counter()
    keep = _strict_weight_interval(weights_keep)
    resolved_output_cap = _resolve_output_byte_cap(output_byte_cap)
    resolved_block_rows = _strict_block_rows(block_rows)
    x_arr = coerce_binary_matrix(x_rows, allow_1d_row=True)
    z_arr = coerce_binary_matrix(z_rows, allow_1d_row=True)
    if int(x_arr.shape[1]) != int(z_arr.shape[1]):
        raise ValueError("pair completion requires equal-width X and Z rows")
    n = int(x_arr.shape[1])
    stats: dict[str, object] = {
        "candidates": 0,
        "survivors": 0,
        "x_rows": 0,
        "z_rows": 0,
        "bucket_pairs_scanned": 0,
        "bucket_pairs_skipped": 0,
        "equal_support_hash_buckets": 0,
        "candidate_guard": int(CSS_SPLIT_PAIR_MAX_CANDIDATES),
        "output_byte_guard": int(resolved_output_cap),
        "output_bytes": 0,
        "output_materialization_cap_hit": False,
        "packed_survivor_key_bytes": 0,
        "tile_byte_budget": int(CSS_SPLIT_PAIR_TILE_BYTES),
        "peak_tile_bytes": 0,
        "exact": True,
        "target_weight_min": int(keep[0]) if keep else 0,
        "target_weight_max": int(keep[-1]) if keep else 0,
        "time_sec": 0.0,
    }

    if not keep or x_arr.size == 0 or z_arr.size == 0:
        stats["time_sec"] = round(time.perf_counter() - t0, 6)
        return np.zeros((0, 2 * n), dtype=np.int8), stats
    w_max = max(keep)
    x_bool = dedup_binary_rows(x_arr, drop_zero=True)
    z_bool = dedup_binary_rows(z_arr, drop_zero=True)
    x_weights = x_bool.sum(axis=1, dtype=np.int64)
    z_weights = z_bool.sum(axis=1, dtype=np.int64)
    if np.any(x_weights > w_max):
        x_bool = x_bool[x_weights <= w_max]
    if np.any(z_weights > w_max):
        z_bool = z_bool[z_weights <= w_max]
    del x_weights, z_weights
    stats["x_rows"] = int(x_bool.shape[0])
    stats["z_rows"] = int(z_bool.shape[0])
    if x_bool.shape[0] == 0 or z_bool.shape[0] == 0:
        stats["time_sec"] = round(time.perf_counter() - t0, 6)
        return np.zeros((0, 2 * n), dtype=np.int8), stats

    def _weight_buckets(rows: np.ndarray) -> dict[int, np.ndarray]:
        weights = rows.sum(axis=1)
        return {int(w): rows[weights == w] for w in np.unique(weights)}

    x_buckets = _weight_buckets(x_bool)
    z_buckets = _weight_buckets(z_bool)
    # Each side's rows are distinct and sit in one weight bucket, and every
    # (x, z) pair is visited once, so the survivors [x | z] are distinct.
    survivor_keys: list[bytes] = []
    candidates = 0
    skipped = 0
    plans: list[tuple[int, np.ndarray, int, np.ndarray, list[int], bool]] = []
    for a, xa in sorted(x_buckets.items()):
        for b, zb in sorted(z_buckets.items()):
            lo = max(a, b)
            hi = min(a + b, n)
            targets = [w for w in keep if lo <= w <= hi]
            if not targets:
                skipped += 1
                continue
            candidates += int(xa.shape[0]) * int(zb.shape[0])
            plans.append((a, xa, b, zb, targets, a == b and targets == [lo]))
    if candidates > CSS_SPLIT_PAIR_MAX_CANDIDATES:
        raise MemoryError(
            "css-split pair completion candidate guard exceeded: "
            f"{candidates} admissible pairs > {CSS_SPLIT_PAIR_MAX_CANDIDATES}; "
            "the exact join is never silently truncated"
        )
    scanned = len(plans)
    hash_buckets = 0
    block = int(resolved_block_rows)
    packed_bytes = (n + 7) // 8
    padded_bytes = (packed_bytes + 7) & ~7
    packed_words = padded_bytes // 8

    def _packed_bytes(rows: np.ndarray) -> np.ndarray:
        packed = np.packbits(rows, axis=1, bitorder="little")
        if int(packed.shape[1]) < padded_bytes:
            packed = np.pad(packed, ((0, 0), (0, padded_bytes - int(packed.shape[1]))))
        return np.ascontiguousarray(packed)

    def _retain_packed_pair(x_packed: np.ndarray, z_packed: np.ndarray) -> None:
        survivor_count = len(survivor_keys)
        proposed_output_bytes = (survivor_count + 1) * 2 * n
        if proposed_output_bytes > resolved_output_cap:
            report = {
                **stats,
                "candidates": int(candidates),
                "survivors": int(survivor_count),
                "output_bytes": int(survivor_count * 2 * n),
                "output_materialization_cap_hit": True,
                "packed_survivor_key_bytes": int(survivor_count * 2 * padded_bytes),
                "bucket_pairs_scanned": int(scanned),
                "bucket_pairs_skipped": int(skipped),
                "equal_support_hash_buckets": int(hash_buckets),
                "peak_tile_bytes": int(peak_tile_bytes),
                "time_sec": round(time.perf_counter() - t0, 6),
                "exact": False,
            }
            raise CssSplitOutputLimitError(
                "css-split pair completion output materialization guard exceeded: "
                f"the next complete-row output needs {proposed_output_bytes} bytes > "
                f"{resolved_output_cap}; the certified weight class is never silently split",
                report=report,
            )
        survivor_keys.append(x_packed.tobytes() + z_packed.tobytes())

    peak_tile_bytes = 0

    def _scan_and_finish() -> np.ndarray:
        nonlocal hash_buckets, peak_tile_bytes
        for _a, xa, _b, zb, targets, equal_support_hash in plans:
            remaining_sec()
            xa_bytes = _packed_bytes(xa)
            zb_bytes = _packed_bytes(zb)
            if equal_support_hash:
                # The only admissible union weight equals both Hamming weights,
                # so supp(z) == supp(x): a support-bitmask hash join replaces
                # the Cartesian scan (the all-Y minimum-frontier case).
                hash_buckets += 1
                z_index = {zb_bytes[j].tobytes(): j for j in range(zb.shape[0])}
                for i in range(xa.shape[0]):
                    if i and not (i & 1023):
                        remaining_sec()
                    j = z_index.get(xa_bytes[i].tobytes())
                    if j is not None:
                        _retain_packed_pair(xa_bytes[i], zb_bytes[j])
                del z_index, xa_bytes, zb_bytes
                continue
            target_arr = np.asarray(targets, dtype=np.int64)
            xa_packed = xa_bytes.view(np.uint64).reshape(int(xa.shape[0]), packed_words)
            zb_packed = zb_bytes.view(np.uint64).reshape(int(zb.shape[0]), packed_words)
            for start in range(0, xa.shape[0], block):
                remaining_sec()
                xp = xa_packed[start : start + block]
                z_tile_rows = max(
                    1,
                    CSS_SPLIT_PAIR_TILE_BYTES
                    // max(1, int(xp.shape[0]) * max(1, packed_words) * np.dtype(np.uint64).itemsize),
                )
                for z_start in range(0, zb.shape[0], z_tile_rows):
                    remaining_sec()
                    zp = zb_packed[z_start : z_start + z_tile_rows]
                    union = xp[:, None, :] | zp[None, :, :]
                    peak_tile_bytes = max(peak_tile_bytes, int(union.nbytes))
                    union_weight = bitwise_population_count(union).sum(axis=2, dtype=np.int64)
                    ii, jj = np.nonzero(np.isin(union_weight, target_arr))
                    for i, j in zip(ii, jj, strict=True):
                        _retain_packed_pair(xa_bytes[start + int(i)], zb_bytes[z_start + int(j)])
                    del union, union_weight, ii, jj
            del xa_packed, zb_packed, xa_bytes, zb_bytes
        if survivor_keys:
            result = np.empty((len(survivor_keys), 2 * n), dtype=np.int8)
            decode_rows = max(1, min(4096, CSS_SPLIT_PAIR_TILE_BYTES // max(1, 2 * padded_bytes)))
            for start in range(0, len(survivor_keys), decode_rows):
                stop = min(start + decode_rows, len(survivor_keys))
                packed_block = np.frombuffer(b"".join(survivor_keys[start:stop]), dtype=np.uint8).reshape(
                    stop - start, 2 * padded_bytes
                )
                result[start:stop, :n] = np.unpackbits(
                    packed_block[:, :padded_bytes], axis=1, count=n, bitorder="little"
                )
                result[start:stop, n:] = np.unpackbits(
                    packed_block[:, padded_bytes:], axis=1, count=n, bitorder="little"
                )
        else:
            result = np.zeros((0, 2 * n), dtype=np.int8)
        return result

    mixed = _scan_and_finish()
    plans.clear()
    del x_buckets, z_buckets, x_bool, z_bool
    stats.update(
        {
            "candidates": int(candidates),
            "survivors": int(len(survivor_keys)),
            "bucket_pairs_scanned": int(scanned),
            "bucket_pairs_skipped": int(skipped),
            "equal_support_hash_buckets": int(hash_buckets),
            "output_bytes": int(mixed.nbytes),
            "packed_survivor_key_bytes": int(len(survivor_keys) * 2 * padded_bytes),
            "peak_tile_bytes": int(peak_tile_bytes),
            "time_sec": round(time.perf_counter() - t0, 6),
        }
    )
    return mixed, stats


def _side_stratum_certificate(
    basis: np.ndarray,
    *,
    lane_rows: np.ndarray,
    lane_weights: np.ndarray | None = None,
    lane_completion_exact: bool,
    lane_prefix_exact: bool = False,
    lane_exhaustive_counts: Mapping[int, int] | None = None,
    weight: int,
    completion_rank: int,
    completion_combination_limit: int | None,
    completion_max_bytes: int | None,
    completion_memory_budget_bytes: int,
    completion_memory_budget_source: str,
    completion_memory_budget_defaulted: bool,
    completion_cache: dict[object, object],
) -> tuple[np.ndarray, bool, dict[str, object]]:
    """Certify and materialize one side's exact Hamming-weight stratum.

    A route is recall-only for global depth. Its `completion_exact` flag may
    certify a nonempty class that it retained, but it cannot prove an
    undiscovered stratum empty. Every other requested stratum is therefore
    completed (or proved empty) from the side RREF basis. Calling this once for
    each successive weight makes the accumulated side rows a certified
    contiguous prefix.
    """
    rank = int(basis.shape[0])
    target = int(weight)
    memory_disclosure: dict[str, object] = {
        "completion_memory_budget_bytes": int(completion_memory_budget_bytes),
        "completion_memory_budget_source": str(completion_memory_budget_source),
        "completion_memory_budget_defaulted": bool(completion_memory_budget_defaulted),
        "completion_memory_candidate_cap": 0,
        "completion_peak_bytes_estimate": 0,
        "completion_memory_limited": False,
    }
    if target <= 0:
        return (
            np.zeros((0, int(basis.shape[1])), dtype=np.int8),
            True,
            {
                "weight": int(target),
                "source": "empty-prefix",
                "completion_mode": "not-needed",
                "completion_exact": True,
                "rows": 0,
                **memory_disclosure,
            },
        )
    if lane_weights is None:
        lane_weights = lane_rows.sum(axis=1, dtype=np.int64) if lane_rows.size else np.asarray([], dtype=np.int64)
    lane_at_weight = (
        lane_rows[lane_weights == target] if lane_rows.size else np.zeros((0, int(basis.shape[1])), dtype=np.int8)
    )
    if rank == 0:
        if lane_at_weight.shape[0]:
            raise AssertionError("rank-zero css-split side produced a nonzero lane row")
        return (
            lane_at_weight,
            True,
            {
                "weight": int(target),
                "source": "rank-zero",
                "completion_mode": "not-needed",
                "completion_exact": True,
                "rows": 0,
                **memory_disclosure,
            },
        )
    if bool(lane_completion_exact) and lane_at_weight.shape[0]:
        rows_u = _as_unique_nonzero_rows(lane_at_weight, int(basis.shape[1]))
        return (
            rows_u,
            True,
            {
                "weight": int(target),
                "source": "lane-retained-class",
                "completion_mode": "lane-retained-class",
                "completion_exact": True,
                "rows": int(rows_u.shape[0]),
                **memory_disclosure,
            },
        )
    if bool(lane_prefix_exact) and (
        (lane_weights.size > 0 and target < int(lane_weights.min()))
        or (lane_exhaustive_counts is not None and int(lane_exhaustive_counts.get(int(target), 0)) == 0)
    ):
        # A full-rowspace exhaustive side lane always retains the minimum positive weight class d,
        # proving every stratum 1 <= w < d empty; when its full histogram is present, any zero-count
        # stratum is likewise proved empty without re-enumerating in Python.
        return (
            np.zeros((0, int(basis.shape[1])), dtype=np.int8),
            True,
            {
                "weight": int(target),
                "source": "lane-certified-prefix",
                "completion_mode": "lane-certified-prefix",
                "completion_exact": True,
                "rows": 0,
                **memory_disclosure,
            },
        )

    rows, completion_report = _complete_rows_for_weights_with_report_cached(
        completion_cache,
        basis,
        {int(target)},
        rank_limit=int(completion_rank),
        combination_limit=completion_combination_limit,
        max_bytes=completion_max_bytes,
        weight_metric=WEIGHT_METRIC_HAMMING,
        tb=1,
    )
    rows_u = _as_unique_nonzero_rows(rows, int(basis.shape[1]))
    certified = completion_report.get("completion_exact") is True
    report = {
        "weight": int(target),
        "source": "rref-completion",
        "completion_mode": str(completion_report.get("completion_mode", "none")),
        "completion_exact": bool(certified),
        "completion_candidate_space": int(completion_report.get("completion_candidate_space", 0) or 0),
        "completion_combination_limit": int(completion_report.get("completion_combination_limit", 0) or 0),
        "completion_attempted_weight_classes": [
            int(value) for value in completion_report.get("completion_attempted_weight_classes", [])
        ],
        "completion_skipped_weight_classes": [
            int(value) for value in completion_report.get("completion_skipped_weight_classes", [])
        ],
        "completion_memory_budget_bytes": int(
            completion_report.get("completion_memory_budget_bytes", completion_memory_budget_bytes) or 0
        ),
        "completion_memory_budget_source": str(completion_memory_budget_source),
        "completion_memory_budget_defaulted": bool(completion_memory_budget_defaulted),
        "completion_memory_candidate_cap": int(completion_report.get("completion_memory_candidate_cap", 0) or 0),
        "completion_peak_bytes_estimate": int(completion_report.get("completion_peak_bytes_estimate", 0) or 0),
        "completion_memory_limited": bool(completion_report.get("completion_memory_limited", False)),
        "rows": int(rows_u.shape[0]),
    }
    if not certified and lane_at_weight.shape[0]:
        rows_u = _as_unique_nonzero_rows(np.vstack([rows_u, lane_at_weight]), int(basis.shape[1]))
        report["rows"] = int(rows_u.shape[0])
        report["recall_rows_included"] = int(lane_at_weight.shape[0])
    return rows_u, certified, report


def _unique_binary_rows(parts: list[np.ndarray], cols: int) -> np.ndarray:
    """Stack binary row blocks and keep the first occurrence of each row."""
    blocks = [np.asarray(part, dtype=np.int8).reshape((-1, int(cols))) & 1 for part in parts if np.asarray(part).size]
    if not blocks:
        return np.zeros((0, int(cols)), dtype=np.int8)
    return dedup_binary_rows(*blocks, drop_zero=False)


def _rank_supporting_pure_weights(
    pure_classes: dict[int, np.ndarray],
    *,
    target_rank: int,
    cols: int,
) -> list[int]:
    """Select the fallback rank frontier without materializing mixed pairs.

    For a recalled mixed row `(x, z)` of Pauli weight `w`, both pure
    components `(x, 0)` and `(0, z)` have weight at most `w`. Induction
    over ascending weights therefore gives the same rank-increase decisions
    from the pure recalled classes as from the full recalled Cartesian product.
    """
    selected: list[int] = []
    selected_rows = np.zeros((0, int(cols)), dtype=np.int8)
    selected_rank = 0
    for weight in sorted(pure_classes):
        candidate_rows = _unique_binary_rows([selected_rows, pure_classes[weight]], int(cols))
        candidate_rank = _rank_of_row_list(candidate_rows, int(cols))
        if candidate_rank > selected_rank:
            selected.append(int(weight))
            selected_rows = candidate_rows
            selected_rank = int(candidate_rank)
        if selected_rank >= int(target_rank):
            break
    return selected


def _aggregate_pair_rounds(
    rounds: list[dict[str, object]],
    *,
    x_rows: int,
    z_rows: int,
    certified_through: int,
    exact: bool,
) -> dict[str, object]:
    """Aggregate disjoint incremental target rounds into one join report."""
    summed = (
        "candidates",
        "survivors",
        "output_bytes",
        "packed_survivor_key_bytes",
        "bucket_pairs_scanned",
        "bucket_pairs_skipped",
        "equal_support_hash_buckets",
    )
    return {
        **{key: int(sum(int(round_.get(key, 0) or 0) for round_ in rounds)) for key in summed},
        "x_rows": int(x_rows),
        "z_rows": int(z_rows),
        "candidate_guard": int(CSS_SPLIT_PAIR_MAX_CANDIDATES),
        "output_byte_guard": int(
            min(
                (int(round_.get("output_byte_guard", CSS_SPLIT_PAIR_MAX_OUTPUT_BYTES)) for round_ in rounds),
                default=CSS_SPLIT_PAIR_MAX_OUTPUT_BYTES,
            )
        ),
        "output_materialization_cap_hit": bool(
            any(bool(round_.get("output_materialization_cap_hit", False)) for round_ in rounds)
        ),
        "tile_byte_budget": int(CSS_SPLIT_PAIR_TILE_BYTES),
        "peak_tile_bytes": int(max((int(round_.get("peak_tile_bytes", 0) or 0) for round_ in rounds), default=0)),
        "exact": bool(exact and all(round_.get("exact") is True for round_ in rounds)),
        "target_weight_min": 1 if int(certified_through) > 0 else 0,
        "target_weight_max": int(certified_through),
        "incremental_rounds": rounds,
        "time_sec": round(sum(float(round_.get("time_sec", 0.0) or 0.0) for round_ in rounds), 6),
    }


def generate_css_split_low_weight(
    hx: np.ndarray,
    hz: np.ndarray,
    *,
    run_side: CssSplitSideRunner,
    seed: int,
    low_weight_class_count: int,
    completion_rank: int = PYTHON_COMPLETION_MAX_RANK,
    completion_combination_limit: int | None = None,
    memory_budget_mb: int = 0,
    pair_block_rows: int = 256,
    pair_output_byte_cap: int | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    """Build global Pauli classes from separately searched CSS sides.

    Each weight step completes X and Z strata, then their mixed pairs.
    Certified classes accumulate through the requested count or rank frontier.
    An unproved stratum falls back to discovered rows with completeness unset.
    Both classical sides run once with class_count=0 for recall; the caller's
    count applies only to global classes. Each ceiling B certifies side strata
    through B and adds mixed weight B, covering the contiguous prefix [1,B].
    Positive counts stop at the first certified ceiling containing that many
    global classes; zero uses the rank frontier; negative counts raise.
    Fallback freezes recall rows and selects classes before materializing mixed
    members, clearing every completeness claim. memory_budget_mb=0 uses the
    shared finite completion cap; a positive value bounds each exact stratum.
    """
    class_count = int(low_weight_class_count)
    completion_memory_budget_bytes, completion_memory_budget_source = _resolve_completion_memory_budget(
        memory_budget_mb=memory_budget_mb
    )
    completion_memory_budget_defaulted = completion_memory_budget_source == "default-safety-cap"
    completion_max_bytes = None if completion_memory_budget_defaulted else int(completion_memory_budget_bytes)
    resolved_output_cap = _resolve_output_byte_cap(pair_output_byte_cap)
    pair_output_kwargs = {} if pair_output_byte_cap is None else {"output_byte_cap": int(resolved_output_cap)}
    if class_count < 0:
        raise ValueError("low_weight_class_count must be non-negative")
    hx_arr = coerce_binary_matrix(hx, allow_1d_row=True)
    hz_arr = coerce_binary_matrix(hz, allow_1d_row=True)
    if hx_arr.shape[1] != hz_arr.shape[1]:
        raise ValueError("css-split requires Hx and Hz with identical column counts")
    n = int(hx_arr.shape[1])
    t_total = time.perf_counter()
    side_specs = (("x", hx_arr, int(seed)), ("z", hz_arr, int(seed) + 1))
    bases = {
        side: gf2_rref_rows(matrix) if matrix.size else np.zeros((0, n), dtype=np.int8)
        for side, matrix, _side_seed in side_specs
    }
    target_rank = int(bases["x"].shape[0]) + int(bases["z"].shape[0])
    side_rows: dict[str, np.ndarray] = {}
    lane_completion: dict[str, bool] = {}
    lane_prefix_exact: dict[str, bool] = {}
    lane_exhaustive_counts: dict[str, Mapping[int, int] | None] = {}
    side_meta: dict[str, dict[str, object]] = {}
    # A side that stopped on a bound (time cutoff, row capacity, memory) is a
    # truncated recall source; its stop disclosure reaches the top level.
    truncated_side_stops: list[dict[str, object]] = []
    for side, matrix, side_seed in side_specs:
        t0 = time.perf_counter()
        payload_side, rows = run_side(
            matrix,
            side=side,
            seed=int(side_seed),
            low_weight_class_count=0,
            weight_ceiling=None,
        )
        side_truncated = (
            payload_side.get("result_truncated") is True or payload_side.get("stern_memory_capacity_reached") is True
        )
        if side_truncated:
            truncated_side_stops.append(
                {
                    key: payload_side[key]
                    for key in ("low_weight_stop_reason", "low_weight_timeout_status", "low_weight_stop_detail")
                    if key in payload_side
                }
            )
        elapsed = time.perf_counter() - t0
        rows_u = _as_unique_nonzero_rows(rows, n)
        del rows
        side_rows[side] = rows_u
        input_rank = int(bases[side].shape[0])
        # The rank cross-check catches a side runner that searched a different
        # matrix from the one whose basis drives the ceiling walk. Either
        # spelling is accepted; a side disclosing neither name, or a wrong value
        # under either, is refused.
        disclosed_rank = [key for key in _SIDE_INPUT_RANK_SPELLINGS if key in payload_side]
        payload_input_rank = payload_side.get(disclosed_rank[0]) if disclosed_rank else None
        if (
            isinstance(payload_input_rank, bool)
            or not isinstance(payload_input_rank, int)
            or payload_input_rank != input_rank
        ):
            raise ValueError(f"css-split side {side} payload input_rank does not match the actual side rowspace")
        lane_completion[side] = payload_side.get("completion_exact") is True
        lane_prefix_exact[side] = bool(
            lane_completion[side]
            and not side_truncated
            and payload_side.get("completion_mode") == "exhaustive-rowspace"
            and int(cast(Any, payload_side.get("weight_floor") or 0)) <= 1
        )
        raw_counts = payload_side.get("exhaustive_weight_counts")
        norm_counts: dict[int, int] | None = None
        if (
            lane_prefix_exact[side]
            and isinstance(raw_counts, Mapping)
            and payload_side.get("exhaustive_weight_count_metric", "hamming") == "hamming"
        ):
            try:
                parsed = {int(k): int(v) for k, v in raw_counts.items()}
            except (TypeError, ValueError):
                parsed = {}
            total_counted = sum(parsed.values())
            full_space = 1 << input_rank
            if total_counted == full_space or (0 not in parsed and total_counted == full_space - 1):
                norm_counts = parsed
        lane_exhaustive_counts[side] = norm_counts
        weights = sorted({int(w) for w in rows_u.sum(axis=1, dtype=np.int64)}) if rows_u.size else []
        side_meta[side] = {
            "seed": int(side_seed),
            "time_sec": round(elapsed, 6),
            "rows": int(rows_u.shape[0]),
            "retained_weights": weights,
            "lane_completion_exact": bool(lane_completion[side]),
            "result_truncated": bool(side_truncated),
            "lane_role": "recall-only",
            "lane_class_count": 0,
            "lane_class_atomic": bool(lane_completion[side]),
            "input_rank": input_rank,
            "completion_memory_budget_bytes": int(completion_memory_budget_bytes),
            "completion_memory_budget_source": str(completion_memory_budget_source),
            "completion_memory_budget_defaulted": bool(completion_memory_budget_defaulted),
            **_side_search_evidence(payload_side, input_rank=input_rank),
        }
        del payload_side, rows_u
    weights_x = {int(w) for w in side_meta["x"]["retained_weights"]}  # type: ignore[union-attr]
    weights_z = {int(w) for w in side_meta["z"]["retained_weights"]}  # type: ignore[union-attr]
    w_star = max(weights_x | weights_z) if (weights_x | weights_z) else 0

    prefix_rows = {
        "x": np.zeros((0, n), dtype=np.int8),
        "z": np.zeros((0, n), dtype=np.int8),
    }
    partial_rows = {
        "x": np.zeros((0, n), dtype=np.int8),
        "z": np.zeros((0, n), dtype=np.int8),
    }
    completion_caches: dict[str, dict[object, object]] = {"x": {}, "z": {}}
    side_reports: dict[str, list[dict[str, object]]] = {"x": [], "z": []}
    escalation_steps: list[dict[str, object]] = []
    pair_rounds: list[dict[str, object]] = []
    global_rows_by_weight: dict[int, np.ndarray] = {}
    selected_weights: list[int] = []
    selected_rank_rows = np.zeros((0, 2 * n), dtype=np.int8)
    selected_rank = 0
    initial_ceiling = 0
    certified_through = 0
    certification_failure: dict[str, object] | None = None
    stop_reason = ""

    if class_count == 0 and target_rank == 0:
        stop_reason = "rank-complete"
    else:
        side_lane_weights = {
            side: (rows.sum(axis=1, dtype=np.int64) if rows.size else np.asarray([], dtype=np.int64))
            for side, rows in side_rows.items()
        }
        for ceiling in range(1, int(n) + 1):
            remaining_sec()
            previous_ceiling = int(ceiling) - 1
            step_reports: dict[str, dict[str, object]] = {}
            step_new: dict[str, np.ndarray] = {}
            step_certified: dict[str, bool] = {}
            for side, _matrix, _side_seed in side_specs:
                remaining_sec()
                new_rows, is_certified, report = _side_stratum_certificate(
                    bases[side],
                    lane_rows=side_rows[side],
                    lane_weights=side_lane_weights[side],
                    lane_completion_exact=bool(lane_completion[side]),
                    lane_prefix_exact=bool(lane_prefix_exact[side]),
                    lane_exhaustive_counts=lane_exhaustive_counts[side],
                    weight=int(ceiling),
                    completion_rank=int(completion_rank),
                    completion_combination_limit=completion_combination_limit,
                    completion_max_bytes=completion_max_bytes,
                    completion_memory_budget_bytes=int(completion_memory_budget_bytes),
                    completion_memory_budget_source=str(completion_memory_budget_source),
                    completion_memory_budget_defaulted=bool(completion_memory_budget_defaulted),
                    completion_cache=completion_caches[side],
                )
                step_reports[side] = report
                side_reports[side].append(report)
                step_new[side] = new_rows
                step_certified[side] = bool(is_certified)

            if not (step_certified["x"] and step_certified["z"]):
                for side in ("x", "z"):
                    # Preserve every useful row materialized at the failing
                    # step, including the peer side whose stratum did certify.
                    # The degrade rebuild clears all proof claims, but should
                    # not discard available best-effort recall.
                    partial_rows[side] = step_new[side]
                certification_failure = {
                    "weight": int(ceiling),
                    "sides": [side for side in ("x", "z") if not step_certified[side]],
                }
                escalation_steps.append(
                    {
                        "previous_ceiling": int(previous_ceiling),
                        "ceiling": int(ceiling),
                        "side_strata_certified": False,
                    }
                )
                break

            for side in ("x", "z"):
                prefix_rows[side] = _unique_binary_rows([prefix_rows[side], step_new[side]], n)

            if initial_ceiling == 0 and (step_new["x"].shape[0] or step_new["z"].shape[0]):
                initial_ceiling = int(ceiling)
            if initial_ceiling == 0:
                # Both certified side strata are empty, so the pair theorem
                # proves the global stratum empty without invoking the join.
                certified_through = int(ceiling)
                escalation_steps.append(
                    {
                        "previous_ceiling": int(previous_ceiling),
                        "ceiling": int(ceiling),
                        "new_side_rows_x": 0,
                        "new_side_rows_z": 0,
                        "global_class_rows": 0,
                        "visible_global_classes": 0,
                        "side_strata_certified": True,
                    }
                )
                continue

            mixed_step, round_stats = pair_complete_css_rows(
                prefix_rows["x"],
                prefix_rows["z"],
                weights_keep={int(ceiling)},
                block_rows=int(pair_block_rows),
                **pair_output_kwargs,
            )
            round_stats = dict(round_stats)
            round_stats["previous_ceiling"] = int(previous_ceiling)
            round_stats["ceiling"] = int(ceiling)
            pair_rounds.append(round_stats)

            pure_x_step = (
                np.hstack([step_new["x"], np.zeros_like(step_new["x"])])
                if step_new["x"].size
                else np.zeros((0, 2 * n), dtype=np.int8)
            )
            pure_z_step = (
                np.hstack([np.zeros_like(step_new["z"]), step_new["z"]])
                if step_new["z"].size
                else np.zeros((0, 2 * n), dtype=np.int8)
            )
            class_rows = _unique_binary_rows([pure_x_step, pure_z_step, mixed_step], 2 * n)
            del mixed_step
            if class_rows.shape[0]:
                global_rows_by_weight[int(ceiling)] = class_rows
            certified_through = int(ceiling)
            escalation_steps.append(
                {
                    "previous_ceiling": int(previous_ceiling),
                    "ceiling": int(ceiling),
                    "new_side_rows_x": int(step_new["x"].shape[0]),
                    "new_side_rows_z": int(step_new["z"].shape[0]),
                    "global_class_rows": int(class_rows.shape[0]),
                    "visible_global_classes": int(len(global_rows_by_weight)),
                    "side_strata_certified": True,
                }
            )

            if class_count > 0:
                if len(global_rows_by_weight) >= class_count:
                    stop_reason = "requested-global-classes"
                    break
            elif class_rows.shape[0]:
                candidate_rank_rows = _unique_binary_rows([selected_rank_rows, class_rows], 2 * n)
                candidate_rank = _rank_of_row_list(candidate_rank_rows, 2 * n)
                if candidate_rank > selected_rank:
                    selected_weights.append(int(ceiling))
                    selected_rank_rows = candidate_rank_rows
                    selected_rank = int(candidate_rank)
                if selected_rank >= target_rank:
                    stop_reason = "rank-complete"
                    break

    exact_path = certification_failure is None
    if exact_path and not stop_reason:
        if class_count > 0:
            stop_reason = "all-global-classes"
        elif selected_rank >= target_rank:
            stop_reason = "rank-complete"
        else:  # At B=n the certified global rows are the whole group and span it.
            raise AssertionError("certified full CSS group did not reach the input rank")

    materialized_join_untruncated = True
    if exact_path:
        global_classes = global_rows_by_weight
        if class_count > 0:
            selected_weights = sorted(global_classes)[:class_count]
        else:
            selected_weights = sorted({int(w) for w in selected_weights})
        pair_stats = _aggregate_pair_rounds(
            pair_rounds,
            x_rows=int(prefix_rows["x"].shape[0]),
            z_rows=int(prefix_rows["z"].shape[0]),
            certified_through=int(certified_through),
            exact=True,
        )
        pair_completion_exact = pair_stats.get("exact") is True
        side_prefix_complete_x = True
        side_prefix_complete_z = True
        completion_exact = bool(pair_completion_exact)
        if class_count > 0:
            global_prefix_complete = bool(completion_exact)
        else:
            global_prefix_complete = bool(completion_exact and selected_weights == sorted(global_classes))
    else:
        # Freeze discovered side rows after a certification failure.
        # Rebuild the fallback frontier before materializing its mixed classes.
        # A later recall row can create additional lower-weight pairs.
        recall_rows = {
            side: _unique_binary_rows([side_rows[side], prefix_rows[side], partial_rows[side]], n)
            for side in ("x", "z")
        }
        pure_x = (
            np.hstack([recall_rows["x"], np.zeros_like(recall_rows["x"])])
            if recall_rows["x"].size
            else np.zeros((0, 2 * n), dtype=np.int8)
        )
        pure_z = (
            np.hstack([np.zeros_like(recall_rows["z"]), recall_rows["z"]])
            if recall_rows["z"].size
            else np.zeros((0, 2 * n), dtype=np.int8)
        )
        pure_rows = _unique_binary_rows([pure_x, pure_z], 2 * n)
        pure_classes: dict[int, np.ndarray] = {}
        if pure_rows.size:
            pure_weights = (pure_rows[:, :n].astype(bool) | pure_rows[:, n:].astype(bool)).sum(axis=1, dtype=np.int64)
            for weight in sorted({int(w) for w in pure_weights}):
                pure_classes[int(weight)] = pure_rows[pure_weights == int(weight)]

        max_x = int(recall_rows["x"].sum(axis=1).max()) if recall_rows["x"].size else 0
        max_z = int(recall_rows["z"].sum(axis=1).max()) if recall_rows["z"].size else 0
        discovered_through = min(int(n), int(max_x) + int(max_z))
        selected_weights = (
            []
            if class_count > 0
            else _rank_supporting_pure_weights(
                pure_classes,
                target_rank=int(target_rank),
                cols=2 * n,
            )
        )
        if class_count > 0:
            first_possible_weight = min(pure_classes, default=int(discovered_through) + 1)
            target_weights = list(range(int(first_possible_weight), int(discovered_through) + 1))
        else:
            target_weights = list(selected_weights)

        global_classes: dict[int, np.ndarray] = {}
        degrade_rounds: list[dict[str, object]] = []
        attempted_weights: list[int] = []
        for weight in target_weights:
            attempted_weights.append(int(weight))
            try:
                mixed_at_weight, degrade_stats = pair_complete_css_rows(
                    recall_rows["x"],
                    recall_rows["z"],
                    weights_keep={int(weight)},
                    block_rows=int(pair_block_rows),
                    **pair_output_kwargs,
                )
                degrade_stats = dict(degrade_stats)
            except CssSplitOutputLimitError as exc:
                degrade_stats = dict(exc.report)
                degrade_stats["guard_message"] = str(exc)
                materialized_join_untruncated = False
            except MemoryError as exc:
                degrade_stats = {
                    "candidates": 0,
                    "survivors": 0,
                    "output_bytes": 0,
                    "output_byte_guard": int(resolved_output_cap),
                    "output_materialization_cap_hit": False,
                    "packed_survivor_key_bytes": 0,
                    "bucket_pairs_scanned": 0,
                    "bucket_pairs_skipped": 0,
                    "equal_support_hash_buckets": 0,
                    "peak_tile_bytes": 0,
                    "time_sec": 0.0,
                    "guard_message": str(exc),
                }
                materialized_join_untruncated = False
            degrade_stats["exact"] = False
            degrade_stats["target_weight_min"] = int(weight)
            degrade_stats["target_weight_max"] = int(weight)
            degrade_rounds.append(degrade_stats)
            if not materialized_join_untruncated:
                break

            class_rows = _unique_binary_rows(
                [
                    pure_classes.get(int(weight), np.zeros((0, 2 * n), dtype=np.int8)),
                    mixed_at_weight,
                ],
                2 * n,
            )
            del mixed_at_weight
            if not class_rows.size:
                continue
            global_classes[int(weight)] = class_rows
            if class_count > 0:
                selected_weights.append(int(weight))
                if len(selected_weights) >= class_count:
                    break

        if not materialized_join_untruncated:
            # The preflight guard raises before emitting a round. Discard mixed
            # rows from earlier rounds and select only from the recalled pure
            # rows.
            global_classes = dict(pure_classes)
            if class_count > 0:
                selected_weights = sorted(global_classes)[:class_count]
            else:
                selected_weights = _rank_supporting_pure_weights(
                    pure_classes,
                    target_rank=int(target_rank),
                    cols=2 * n,
                )
        pair_stats = _aggregate_pair_rounds(
            degrade_rounds,
            x_rows=int(recall_rows["x"].shape[0]),
            z_rows=int(recall_rows["z"].shape[0]),
            certified_through=max(attempted_weights, default=0),
            exact=False,
        )
        pair_stats["target_weight_min"] = min(attempted_weights, default=0)
        pair_stats["target_weight_max"] = max(attempted_weights, default=0)
        pair_stats["target_weights"] = [int(weight) for weight in attempted_weights]
        pair_stats["materialized_join_untruncated"] = bool(materialized_join_untruncated)
        pair_stats["truncated"] = bool(not materialized_join_untruncated)
        certified_through = 0
        pair_completion_exact = False
        side_prefix_complete_x = False
        side_prefix_complete_z = False
        completion_exact = False
        global_prefix_complete = False
        stop_reason = "certification-unavailable"

        # The degrade disclosure has one all-false exactness surface. Rows
        # from successful local strata are kept, with their nested exactness
        # flags cleared in a globally uncertified result.
        for side in ("x", "z"):
            for report in side_reports[side]:
                if "completion_exact" in report:
                    report["completion_exact"] = False

    pair_stats["output_byte_guard"] = int(resolved_output_cap)
    selected_parts = [global_classes[weight] for weight in selected_weights]
    selected_output_bytes = int(sum(int(part.nbytes) for part in selected_parts))
    pair_stats["selected_output_bytes"] = int(selected_output_bytes)
    pair_stats["selected_output_materialization_cap_hit"] = False
    if selected_output_bytes > resolved_output_cap:
        report = {
            **pair_stats,
            "output_materialization_cap_hit": True,
            "selected_output_materialization_cap_hit": True,
            "exact": False,
        }
        raise CssSplitOutputLimitError(
            "css-split selected output materialization guard exceeded: "
            f"{selected_output_bytes} bytes > {resolved_output_cap}; "
            "the selected weight classes are never silently split",
            report=report,
        )
    selected_2n = _unique_binary_rows(selected_parts, 2 * n)
    if selected_2n.size:
        emitted_x = selected_2n[:, :n].any(axis=1)
        emitted_z = selected_2n[:, n:].any(axis=1)
        x_final = selected_2n[emitted_x & ~emitted_z, :n]
        z_final = selected_2n[~emitted_x & emitted_z, n:]
        mixed_2n = selected_2n[emitted_x & emitted_z]
    else:
        x_final = np.zeros((0, n), dtype=np.int8)
        z_final = np.zeros((0, n), dtype=np.int8)
        mixed_2n = np.zeros((0, 2 * n), dtype=np.int8)
    pure_x_rows = int(x_final.shape[0])
    pure_z_rows = int(z_final.shape[0])
    mixed_rows = int(mixed_2n.shape[0])
    assembled_2n = np.zeros((pure_x_rows + pure_z_rows + mixed_rows, 2 * n), dtype=np.int8)
    assembled_2n[:pure_x_rows, :n] = x_final
    assembled_2n[pure_x_rows : pure_x_rows + pure_z_rows, n:] = z_final
    assembled_2n[pure_x_rows + pure_z_rows :] = mixed_2n
    # `assembled_2n` owns every retained row; release side, pair, and selection
    # buffers before the wider 3n lift.
    del x_final, z_final, mixed_2n, selected_2n, selected_parts
    side_rows.clear()
    del side_rows
    before_dedup = int(assembled_2n.shape[0])
    if assembled_2n.shape[0]:
        assembled_2n = dedup_binary_rows(assembled_2n, drop_zero=False)
    assembled_rows = int(assembled_2n.shape[0])
    global_pauli_classes = {str(int(weight)): int(global_classes[weight].shape[0]) for weight in sorted(global_classes)}
    frontier = max(selected_weights) if selected_weights else 0
    selection_policy = "global-prefix" if class_count > 0 else "rank-supporting"
    delivered_count = int(len(selected_weights))
    rank_support_span_rank = _rank_of_row_list(assembled_2n, 2 * n) if selection_policy == "rank-supporting" else 0
    for side in ("x", "z"):
        side_meta[side]["prefix_rows"] = int(prefix_rows[side].shape[0])
        side_meta[side]["prefix_certified_through"] = int(certified_through) if exact_path else 0

    depth_extensions: dict[str, object] = {
        "x": {"strata": side_reports["x"]},
        "z": {"strata": side_reports["z"]},
    }
    escalation: dict[str, object] = {
        "initial_ceiling": int(initial_ceiling),
        "termination_cap": int(n),
        "growth": "unit",
        "stop_reason": str(stop_reason),
        "recalled_side_frontier_weight": int(w_star),
        "steps": escalation_steps,
    }
    if certification_failure is not None:
        escalation["certification_failure"] = certification_failure

    # Only the owned assembly must overlap the 3n lift. The certified class
    # rows remain available for disclosure, but the recall/prefix buffers and
    # direct pair owners have all been consumed.
    prefix_rows.clear()
    partial_rows.clear()
    # Both side caches accumulated their own enumeration time; read them before
    # the release so the split payload reports the same measured completion cost
    # the flat routes report.
    completion_seconds_total = sum(
        max(0.0, float(cache.get(COMPLETION_SECONDS_CACHE_KEY, 0.0))) for cache in completion_caches.values()
    )
    completion_caches.clear()
    if not exact_path:
        recall_rows.clear()
    tripled_rows = (
        lift_symplectic_rows_to_tripled(assembled_2n) if assembled_2n.shape[0] else np.zeros((0, 3 * n), dtype=np.int8)
    )
    del assembled_2n

    support_weights = (
        np.sum(tripled_rows, axis=1, dtype=np.int64) // 2 if tripled_rows.size else np.asarray([], dtype=np.int64)
    )
    support_weight_counts = _weight_counts_dict(support_weights)
    completion_reports_flat = [report for reports in side_reports.values() for report in reports]
    completion_memory_limited = any(
        bool(report.get("completion_memory_limited", False)) for report in completion_reports_flat
    )
    completion_attempted_weights = sorted(
        {
            int(weight)
            for report in completion_reports_flat
            for weight in report.get("completion_attempted_weight_classes", [])
        }
    )
    completion_skipped_weights = sorted(
        {
            int(weight)
            for report in completion_reports_flat
            for weight in report.get("completion_skipped_weight_classes", [])
        }
    )
    payload: dict[str, object] = {
        "status": "ok",
        "method": "autkit-css-split",
        "backend": "autkit-cpp",
        "cols": int(3 * n),
        "tb": 3,
        "input_rank": int(target_rank),
        "rows_v": int(tripled_rows.shape[0]),
        "low_weight_class_count": int(class_count),
        "completion_attempted": True,
        "completion_exact": bool(completion_exact),
        "completion_truncated": bool(not materialized_join_untruncated),
        "completion_mode": "skipped-memory-budget" if completion_memory_limited else "css-side-strata",
        "completion_candidate_space": max(
            (int(report.get("completion_candidate_space", 0) or 0) for report in completion_reports_flat),
            default=0,
        ),
        "completion_combination_limit": max(
            (int(report.get("completion_combination_limit", 0) or 0) for report in completion_reports_flat),
            default=0,
        ),
        "completion_attempted_weight_classes": completion_attempted_weights,
        "completion_skipped_weight_classes": completion_skipped_weights,
        "completion_memory_budget_bytes": int(completion_memory_budget_bytes),
        "completion_memory_budget_source": str(completion_memory_budget_source),
        "completion_memory_budget_defaulted": bool(completion_memory_budget_defaulted),
        "completion_memory_candidate_cap": max(
            (int(report.get("completion_memory_candidate_cap", 0) or 0) for report in completion_reports_flat),
            default=0,
        ),
        "completion_peak_bytes_estimate": max(
            (int(report.get("completion_peak_bytes_estimate", 0) or 0) for report in completion_reports_flat),
            default=0,
        ),
        "completion_memory_limited": bool(completion_memory_limited),
        "completion_seconds": completion_seconds_total,
        "min_weight": int(support_weights.min()) if support_weights.size else 0,
        "max_weight": int(support_weights.max()) if support_weights.size else 0,
        "weight_counts": support_weight_counts,
        "weight_count_metric": "block-support",
        "weight_classes_found": [int(w) for w in sorted({int(w) for w in support_weights})],
        "tb_weight_counts": dict(support_weight_counts),
        "tb_weight_count_metric": "block-support",
        "tb_weight_classes_found": [int(w) for w in sorted({int(w) for w in support_weights})],
        "requested_weight_metric": "tb-derived",
        "resolved_weight_metric": "block-support",
        "headline_weight_metric": "block-support",
        "retained_weight_classes": [int(w) for w in selected_weights],
        "rank_supporting_weight_classes": (
            [int(w) for w in selected_weights] if selection_policy == "rank-supporting" else []
        ),
        "rank_support_span_rank": int(rank_support_span_rank),
        "css_split": {
            "qubits": int(n),
            "scheduling": "sequential-hx-then-hz",
            "sides": side_meta,
            "depth_extensions": depth_extensions,
            "escalation": escalation,
            "pair_completion": pair_stats,
            "pure_rows_x": int(pure_x_rows),
            "pure_rows_z": int(pure_z_rows),
            "mixed_rows": int(mixed_rows),
            "assembled_rows": int(assembled_rows),
            "row_composition_scope": "css-split-generation-run",
            "duplicate_rows_removed": int(before_dedup - assembled_rows),
            "global_pauli_frontier_weight": int(frontier),
            "global_pauli_certified_through": int(certified_through),
            "global_pauli_classes": global_pauli_classes,
            "global_prefix_complete": bool(global_prefix_complete),
            "side_prefix_complete_x": bool(side_prefix_complete_x),
            "side_prefix_complete_z": bool(side_prefix_complete_z),
            "pair_completion_exact": bool(pair_completion_exact),
            "completion_memory_budget_bytes": int(completion_memory_budget_bytes),
            "completion_memory_budget_source": str(completion_memory_budget_source),
            "completion_memory_budget_defaulted": bool(completion_memory_budget_defaulted),
            "selection_policy": str(selection_policy),
            "requested_class_count": int(class_count),
            "delivered_class_count": int(delivered_count),
            "time_sec": round(time.perf_counter() - t_total, 6),
        },
    }
    if truncated_side_stops:
        payload["result_truncated"] = True
        payload["low_weight_result_truncated"] = True
        payload["low_weight_class_complete"] = False
        # The first truncated side names the stop; a time cutoff on either
        # side outranks a capacity stop on the other.
        stops = sorted(truncated_side_stops, key=lambda stop: stop.get("low_weight_stop_reason") != "timeout")
        payload.update(stops[0])
    return payload, tripled_rows


__all__ = [
    "CSS_SPLIT_PAIR_MAX_OUTPUT_BYTES",
    "CssSplitOutputLimitError",
    "CssSplitSideRunner",
    "css_rowspace_decompose",
    "generate_css_split_low_weight",
    "pair_complete_css_rows",
    "require_css_presentation",
]
