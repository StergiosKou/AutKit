"""Verified low-weight row finalization, exact class completion and retention."""

from __future__ import annotations

import itertools
import math
import operator
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from .._linalg.gf2_rref import PackedRankScan, gf2_rank, packed_rank_scan
from .._linalg.packing import (
    LITTLE_U64,
    PackedRows,
    bitwise_population_count,
    pack_rows,
    packed_column_block,
    popcount_fallback_scratch_bytes,
)
from ..automorphism.binary_code_helpers import (
    _nonnegative_index,
    _positive_index,
    rowspace_slabs,
    default_memory_budget_bytes,
    packed_row_first_occurrence_indices,
    packed_rows_strictly_ascending,
    stream_binary_codeword_weight_histograms,
)
from ..matrix_io import as_bin_matrix
from ..runtime._decoded import int_or_none
from ..runtime.deadline import remaining_sec


def _strict_integer_control(value: object, *, name: str, minimum: int) -> int:
    """Resolve an exact integer control without bool/string/float coercion."""

    resolved = _positive_index(value, name=name) if minimum == 1 else _nonnegative_index(value, name=name)
    if resolved < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(resolved)


def _strict_positive_weight_classes(weights: object, *, name: str = "weights") -> set[int]:
    """Return exact positive classes without lossy semantic coercion."""

    if isinstance(weights, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be an iterable of exact positive integers")
    try:
        iterator = iter(weights)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable of exact positive integers") from exc
    classes: set[int] = set()
    for raw_weight in iterator:
        weight = _strict_integer_control(raw_weight, name=f"{name} entries", minimum=1)
        classes.add(weight)
    return classes


COMPLETION_SECONDS_CACHE_KEY = "completion-seconds"
"""Reserved accumulator key inside a completion cache.

Memoized results are addressed by tuple keys, so this string key cannot
collide with one. It carries the measured enumeration seconds across every
retention decision and completion pass that shares one cache, which is what
lets the caller attribute completion cost without threading a timer through
each of them.
"""


LOW_WEIGHT_OBJECTIVE_RANK_FRONTIER = "rank-frontier"
LOW_WEIGHT_OBJECTIVE_MINIMUM_CLASS = "minimum-class"
LOW_WEIGHT_OBJECTIVE_LOWEST_CLASSES = "lowest-q-classes"


def low_weight_objective(class_count: int) -> str:
    """Name the retention target `low_weight_class_count` selects.

    The default objective is a rank-supporting frontier: it stops once the
    retained rows span the input rank, so it may hold part of a class it
    touched and skip a class that adds no rank. A positive `q` asks for the
    lowest `q` classes, with `q = 1` the minimum-class special case. `q` itself is not repeated
    here; it is the `low_weight_class_count` the objective is derived from.

    Whether the selected classes are closed is reported separately by
    `completion_exact`; the objective names the target only.
    """
    requested = int(class_count)
    if requested <= 0:
        return LOW_WEIGHT_OBJECTIVE_RANK_FRONTIER
    return LOW_WEIGHT_OBJECTIVE_MINIMUM_CLASS if requested == 1 else LOW_WEIGHT_OBJECTIVE_LOWEST_CLASSES


DIAGNOSTICS_MINIMAL = "minimal"
DIAGNOSTICS_SUMMARY = "summary"
DIAGNOSTICS_FULL = "full"


LOW_WEIGHT_DIAGNOSTICS_LEVELS: tuple[str, ...] = (
    DIAGNOSTICS_MINIMAL,
    DIAGNOSTICS_SUMMARY,
    DIAGNOSTICS_FULL,
)
"""How much of the finalized low-weight result is published, cheapest first."""


def resolve_diagnostics(value: object, *, default: str = DIAGNOSTICS_SUMMARY) -> str:
    """Resolve the requested result-diagnostics level.

    `None` selects `default` -- `summary` for every public entry point --
    which publishes the standard payload.
    `minimal` withholds `LOW_WEIGHT_AUXILIARY_VIEW_KEYS` and skips the
    passes that would have produced them; `full` publishes every auxiliary
    view unconditionally, derived from the rows the call returns.
    """
    requested = str(default) if value is None else str(value)
    if requested not in LOW_WEIGHT_DIAGNOSTICS_LEVELS:
        choices = ", ".join(LOW_WEIGHT_DIAGNOSTICS_LEVELS)
        raise ValueError(f"unknown diagnostics {value!r}; choose one of: {choices}")
    return requested


DEFAULT_COMPLETION_COMBINATION_LIMIT = 0
"""Default exact pivot-subset candidates allowed beyond the full-rank cap."""


def _resolve_completion_max_bytes(max_bytes: int | None) -> tuple[int, str, bool]:
    """Resolve the core completion cap; only explicit zero is unbounded."""
    if max_bytes is None:
        return default_memory_budget_bytes(), "default-safety-cap", True
    if isinstance(max_bytes, (bool, np.bool_)):
        raise ValueError("max_bytes must be a non-negative integer or None")
    try:
        resolved = operator.index(max_bytes)
    except TypeError as exc:
        raise ValueError("max_bytes must be a non-negative integer or None") from exc
    if resolved < 0:
        raise ValueError("max_bytes must be non-negative")
    if resolved == 0:
        return 0, "unsafe-override-unbounded", False
    return resolved, "explicit-max-bytes", False


def _tb_block_count(value: object, *, name: str) -> int:
    """Normalize one public block-count argument without lossy coercion."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be one of 1, 2, or 3")
    try:
        blocks = operator.index(value)
    except TypeError as ex:
        raise ValueError(f"{name} must be one of 1, 2, or 3") from ex
    if blocks not in {1, 2, 3}:
        raise ValueError(f"{name} must be one of 1, 2, or 3")
    return blocks


def qpcm_tripled_third_block_matches(arr: np.ndarray | PackedRows) -> bool:
    """Return whether a `3n`-column matrix satisfies `[X | Z | X+Z]` over GF(2)."""
    cols = int(arr.shape[1])
    if cols % 3 != 0:
        return False
    n = cols // 3
    if isinstance(arr, PackedRows):
        for start in range(0, len(arr), _RANK_SUPPORT_CHUNK_ROWS):
            chunk = arr.words[start : start + _RANK_SUPPORT_CHUNK_ROWS]
            x_block = packed_column_block(chunk, 0, n)
            x_block ^= packed_column_block(chunk, n, n)
            if not np.array_equal(packed_column_block(chunk, 2 * n, n), x_block):
                return False
        return True
    x_block = arr[:, :n]
    z_block = arr[:, n : 2 * n]
    y_block = arr[:, 2 * n : 3 * n]
    return bool(np.array_equal(y_block & 1, (x_block ^ z_block) & 1))


def _weight_counts_dict(weights: object) -> dict[str, int]:
    """Return compact string-keyed weight counts in one pass."""
    arr = np.asarray(weights, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return {}
    if np.any(arr < 0):
        vals, counts = np.unique(arr, return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(vals.tolist(), counts.tolist(), strict=True)}
    counts = np.bincount(arr)
    return {str(i): int(c) for i, c in enumerate(counts.tolist()) if int(c) > 0}


def _tb_weight_counts_dict(rows: object, tb: int) -> dict[str, int]:
    """Return block-support weight counts for aligned `tb` column bundles."""
    return _weight_counts_dict(_block_support_row_weights(rows, tb))


WEIGHT_METRIC_HAMMING = "hamming"
WEIGHT_METRIC_BLOCK_SUPPORT = "block-support"


WEIGHT_METRIC_AUTO = "auto"
WEIGHT_METRIC_CHOICES = (WEIGHT_METRIC_AUTO, WEIGHT_METRIC_HAMMING, WEIGHT_METRIC_BLOCK_SUPPORT)


def weight_metric_label(weight_metric: object) -> str:
    """Return the requested metric label: `None` and `"auto"` are `"auto"`."""
    text = WEIGHT_METRIC_AUTO if weight_metric is None else weight_metric
    if text not in WEIGHT_METRIC_CHOICES:
        raise ValueError(f"unknown weight_metric {weight_metric!r}; choose one of: {', '.join(WEIGHT_METRIC_CHOICES)}")
    return str(text)


def resolve_weight_metric(weight_metric: object, tb: int) -> str:
    """Resolve the effective low-weight metric label from a request and `tb`.

    `None`/`"auto"` derive the metric from the column layout: `tb=1`
    searches Hamming weight, `tb in {2,3}` the block-support (Pauli) metric.
    `"hamming"` and `"block-support"` force a metric explicitly. Retention,
    completion, stopping, and count-reporting stages share this resolution.
    """
    label = weight_metric_label(weight_metric)
    if label == WEIGHT_METRIC_AUTO:
        return WEIGHT_METRIC_BLOCK_SUPPORT if _tb_block_count(tb, name="tb") > 1 else WEIGHT_METRIC_HAMMING
    return label


def _block_support_row_weights(words: object, tb: int) -> np.ndarray:
    """Return the OR-over-`tb`-blocks support weight for every row.

    For `tb=2` (`[X | Z]`) and `tb=3` (`[X | Z | X+Z]`) this equals the
    Pauli support weight `popcount(x OR z ...)`, the number of non-identity
    qubits. At `tb=2` Hamming weight counts a
    `Y` (`x=z=1`) twice. In a valid tripled `tb=3` layout no Pauli is
    ever triple-counted: `X=(1,0,1)`, `Z=(0,1,1)`, and `Y=(1,1,0)` each
    light exactly two columns, so tripled Hamming weight is exactly twice the
    support weight.
    """
    if isinstance(words, PackedRows):
        if not len(words) or not words.cols:
            return np.zeros((len(words),), dtype=np.int64)
        return _packed_block_support_weights(words.byte_rows(), cols=words.cols, tb=tb)
    raw = np.asarray(words)
    if raw.dtype in {np.dtype(np.int8), np.dtype(np.uint8)} and (
        raw.size == 0 or (int(raw.min()) >= 0 and int(raw.max()) <= 1)
    ):
        arr = raw
    else:
        arr = np.asarray(words, dtype=np.uint8) & np.uint8(1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    tb_eff = _tb_block_count(tb, name="tb")
    if arr.size == 0:
        return np.zeros((int(arr.shape[0]),), dtype=np.int64)
    if tb_eff <= 1:
        return np.sum(arr, axis=1, dtype=np.int64)
    cols = int(arr.shape[1])
    if cols <= 0 or (cols % tb_eff) != 0:
        raise ValueError(f"matrix column count must be divisible by tb={tb_eff}; got {cols}")
    block_cols = cols // tb_eff
    support = np.zeros((int(arr.shape[0]), block_cols), dtype=bool)
    for block in range(tb_eff):
        np.logical_or(
            support,
            arr[:, block * block_cols : (block + 1) * block_cols],
            out=support,
        )
    return np.sum(support, axis=1, dtype=np.int64)


def _hamming_row_weights(words: object) -> np.ndarray:
    """Return the raw per-row Hamming weight, normalizing non-binary input.

    Single owner of the Hamming half of the row-weight reduction, so that every
    full-width weight pass in this module is one call to exactly one of this and
    `_block_support_row_weights`, so the number of passes over a block is
    countable at the call sites.
    """
    if isinstance(words, PackedRows):
        return words.hamming_weights()
    raw = np.asarray(words)
    if raw.dtype in {np.dtype(np.int8), np.dtype(np.uint8)} and (
        raw.size == 0 or (int(raw.min()) >= 0 and int(raw.max()) <= 1)
    ):
        arr = raw
    else:
        arr = np.asarray(words, dtype=np.uint8) & np.uint8(1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.sum(arr, axis=1, dtype=np.int64)


def _metric_row_weights(words: object, *, weight_metric: str, tb: int) -> np.ndarray:
    """Return per-row weights under the selected metric (Hamming or block-support)."""
    if weight_metric == WEIGHT_METRIC_BLOCK_SUPPORT:
        return _block_support_row_weights(words, tb)
    return _hamming_row_weights(words)


def _completion_subset_size_factor(
    weight_metric: str,
    tb: int,
    basis: np.ndarray | None = None,
) -> int:
    """Return the multiplier from metric weight to a safe RREF subset-size bound.

    `_completion_rows_for_pivot_subsets` enumerates sums of at most `k` RREF
    basis rows, exhaustive when `k >= the underlying Hamming weight` of every
    target codeword (each pivot column in the support needs one basis row). Under
    the Hamming metric the target weight *is* the Hamming weight, so the factor
    is `1`. At `tb=2` a `Y` lights both blocks, giving factor `2`. A
    generic three-block grouping needs the conservative factor `3` because a
    triplet may have pattern `111`. When `basis` satisfies the tripled
    `[X | Z | X+Z]` invariant, however, that invariant holds throughout its
    rowspace and every non-identity Pauli lights exactly two columns. Thus
    `wt_H = 2 * wt_P` exactly and factor `2` is exhaustive. For an RREF
    basis the representation of a word uses at most one row per pivot in its
    Hamming support, so no subset larger than this bound can produce a missing
    target-weight word.
    """
    if weight_metric != WEIGHT_METRIC_BLOCK_SUPPORT:
        return 1
    blocks = _tb_block_count(tb, name="tb")
    if blocks == 3 and basis is not None and qpcm_tripled_third_block_matches(np.asarray(basis)):
        return 2
    return max(1, blocks)


def _mapping_int(mapping: Mapping[str, object], key: str, default: int = 0) -> int:
    """Read an integer-valued payload field with a stable fallback."""
    return int(cast(Any, mapping.get(key, default)) or default)


def _mapping_list(mapping: Mapping[str, object], key: str) -> list[Any]:
    """Read a list-like payload field without treating strings as sequences."""
    value = mapping.get(key, [])
    return list(value) if isinstance(value, (list, tuple)) else []


def _weight_classes_list(weight_counts: Mapping[str, object]) -> list[int]:
    """Return sorted, strictly-positive weight classes from a count map.

    The weight-0 (all-zero) bucket is excluded even when its count is
    positive. The raw `"0"` count remains
    available in the unfiltered `*_weight_counts` maps for inspection.
    """
    classes: list[int] = []
    for key, value in weight_counts.items():
        count = int_or_none(value)
        weight = int_or_none(key)
        if count is None or weight is None:
            continue
        if count > 0 and weight > 0:
            classes.append(weight)
    return sorted(classes)


def _attach_low_weight_vector_report(
    payload: dict[str, object],
    vectors: object,
    *,
    candidate_rows: int | None = None,
    verified_rows: int | None = None,
    kept_rows_before_completion: int | None = None,
    row_weights: object = None,
    row_weight_counts: Mapping[str, object] | None = None,
    publish_weight_views: bool = True,
    _canonical_binary_int8: bool = False,
) -> dict[str, object]:
    """Attach candidate, verified, retained and output row counts.

    Precomputed row_weights or row_weight_counts reuse completed reductions.
    publish_weight_views controls auxiliary histograms.
    The canonical flag accepts validated internal int8 blocks.

    candidate_rows counts raw producer rows before verification; verified_rows
    counts nonzero members before filtering; kept_rows_before_completion counts
    class-retained rows before exact completion. Output rows are final, after
    completion, deduplication and store/append merges.
    Precomputed weights use Hamming weight and histogram totals must equal the
    output row count. Withholding views forbids precomputed weights and counts.
    The canonical flag skips the binary-value rescan, not shape/dtype checks.
    """
    if not publish_weight_views and (row_weights is not None or row_weight_counts is not None):
        raise ValueError("withheld output weight views cannot be given precomputed row weights")
    arr: np.ndarray | PackedRows
    if isinstance(vectors, PackedRows):
        arr = vectors
    elif _canonical_binary_int8:
        if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or vectors.dtype != np.int8:
            raise ValueError("canonical low-weight vectors must be a two-dimensional int8 array")
        arr = vectors
    elif (
        isinstance(vectors, np.ndarray)
        and vectors.ndim == 2
        and vectors.dtype == np.int8
        and (vectors.size == 0 or (int(vectors.min()) >= 0 and int(vectors.max()) <= 1))
    ):
        arr = vectors
    else:
        arr = as_bin_matrix(vectors)
    output_rows = int(arr.shape[0])
    weight_counts: dict[str, int] | None
    if not publish_weight_views:
        weight_counts = None
    elif row_weight_counts is not None:
        weight_counts = {str(key): int(value) for key, value in row_weight_counts.items()}
        if sum(weight_counts.values()) != output_rows:
            raise ValueError("row_weight_counts total does not match output row count")
    elif row_weights is None:
        weight_counts = _weight_counts_dict(_hamming_row_weights(arr))
    else:
        supplied = np.asarray(row_weights, dtype=np.int64).reshape(-1)
        if int(supplied.size) != output_rows:
            raise ValueError(f"row_weights has {int(supplied.size)} entries for {output_rows} output rows")
        weight_counts = _weight_counts_dict(supplied)

    candidate_default = payload.get("low_weight_candidate_rows", payload.get("candidate_rows", output_rows))
    verified_default = payload.get(
        "low_weight_verified_rows",
        payload.get("accepted_rows_before_class_filter", output_rows),
    )
    kept_default = payload.get(
        "low_weight_kept_rows_before_completion",
        payload.get(
            "accepted_rows_before_completion",
            payload.get("accepted_rows_after_class_filter", output_rows),
        ),
    )
    payload["low_weight_candidate_rows"] = int(candidate_default if candidate_rows is None else candidate_rows)
    payload["low_weight_verified_rows"] = int(verified_default if verified_rows is None else verified_rows)
    payload["low_weight_kept_rows_before_completion"] = int(
        kept_default if kept_rows_before_completion is None else kept_rows_before_completion
    )
    payload["low_weight_output_rows"] = output_rows
    if weight_counts is not None:
        payload["low_weight_output_weight_counts"] = weight_counts
        payload["low_weight_output_weight_classes"] = _weight_classes_list(weight_counts)
    return payload


def _rank_of_row_list(rows: Sequence[np.ndarray] | PackedRows, cols: int) -> int:
    """Return the GF(2) rank of binary rows."""
    if len(rows) == 0:
        return 0
    if isinstance(rows, PackedRows):
        return packed_rank_scan(rows, chunk_rows=_RANK_SUPPORT_CHUNK_ROWS).rank
    work = np.asarray(rows, dtype=np.int8).reshape((len(rows), int(cols))) & 1
    return gf2_rank(work)


def _retained_low_weight_classes_for_rows(
    rows: Sequence[np.ndarray] | PackedRows,
    weights: Sequence[int],
    *,
    class_count: int,
    input_rank: int,
    cols: int,
    basis: np.ndarray,
    completion_rank: int,
    completion_combination_limit: int | None = None,
    completion_cache: dict[Any, Any] | None = None,
    completion_max_bytes: int | None = None,
    weight_metric: str = WEIGHT_METRIC_HAMMING,
    tb: int = 1,
    lowest_rank_precomputed: int | None = None,
) -> tuple[set[int], bool, int]:
    """Choose retained weight classes without splitting class membership.

    Which question this answers is set by `class_count`:

    * `class_count <= 0` asks for the rank-supporting frontier. The lightest
      discovered class is the whole frontier when exact completion shows that
      class spans the input rowspace; otherwise every discovered class is
      returned and the caller narrows it.
    * `class_count > 0` asks for the `class_count` lowest classes, which
      the caller then unions with the whole-class rank-supporting frontier.
      A spanning lowest class narrows that frontier to the lowest class --
      already the first entry of the prefix -- so the full requested prefix
      is returned; the span proof is published as telemetry.
    """
    weight_arr = np.asarray(weights, dtype=np.int64).reshape(-1)
    classes = [int(weight) for weight in np.unique(weight_arr[weight_arr > 0]).tolist()]
    if not classes:
        return set(), False, 0
    lowest = int(classes[0])
    lowest_completion_exact = False
    completed_lowest_rows: list[np.ndarray] = []
    if int(completion_rank) > 0:
        completed_lowest_rows, _completion_report = _complete_rows_for_weights_with_report_cached(
            completion_cache,
            basis,
            {lowest},
            rank_limit=int(completion_rank),
            combination_limit=completion_combination_limit,
            max_bytes=completion_max_bytes,
            weight_metric=weight_metric,
            tb=tb,
        )
        if completed_lowest_rows:
            lowest_completion_exact = True
    if not completed_lowest_rows and lowest_rank_precomputed is not None:
        lowest_span_rank = int(lowest_rank_precomputed)
    else:
        lowest_index = np.flatnonzero(weight_arr == lowest)
        lowest_rows: Sequence[np.ndarray] | PackedRows = (
            rows[lowest_index]
            if isinstance(rows, PackedRows) or (isinstance(rows, np.ndarray) and rows.ndim == 2)
            else [np.asarray(rows[int(index)], dtype=np.int8) for index in lowest_index.tolist()]
        )
        if completed_lowest_rows and isinstance(lowest_rows, PackedRows):
            completed_packed = PackedRows.from_dense(np.asarray(completed_lowest_rows, dtype=np.uint8))
            lowest_span_rank = _rank_of_row_list(
                PackedRows.concat([lowest_rows, completed_packed], int(cols)), int(cols)
            )
        elif completed_lowest_rows:
            lowest_span_rank = _rank_of_row_list([*list(lowest_rows), *completed_lowest_rows], int(cols))
        else:
            lowest_span_rank = _rank_of_row_list(lowest_rows, int(cols))
    lowest_class_spans = bool(lowest_completion_exact and int(input_rank) > 0 and lowest_span_rank >= int(input_rank))
    if int(class_count) <= 0:
        if lowest_class_spans:
            return {lowest}, True, int(lowest_span_rank)
        return set(classes), False, int(lowest_span_rank)
    return set(classes[: int(class_count)]), lowest_class_spans, int(lowest_span_rank)


# Rows per packed chunk of the rank-support scan.
_RANK_SUPPORT_CHUNK_ROWS = 16384


def _rank_supporting_frontier(
    rows: Sequence[np.ndarray] | np.ndarray | PackedRows,
    weights: Sequence[int] | np.ndarray,
    *,
    cols: int,
    input_rank: int,
    packed_keys: np.ndarray | None = None,
    rank_gains: dict[int, int] | None = None,
) -> tuple[set[int], int, int]:
    """Return lowest-weight classes that contribute independent rows.

    Once callers ask for the auto-selected frontier (`class_count=0` on the
    heuristic generators), a weight class is retained only when at least one
    row from that class expands the rowspace generated by lower-weight rows.
    The whole class is then kept by the caller so the invariant set remains
    class-atomic. Positive class requests use the same frontier as a
    correctness-preserving union with their requested prefix.

    One greedy independence scan runs over the positive rows, lightest class
    first, and stops at `input_rank`. Only the SET of contributing classes
    and the span rank are public, and neither depends on the order inside one
    class, so rows keep their order within a class. `packed_keys` are the
    little-endian packed rows of `rows` when the caller already holds them.
    When requested, `rank_gains` records how much each weight increases the rank.

    Returns:
        `(classes, span_rank, lowest_class_rank)`. The scan reads the lightest
        class first, so its rank there is the lowest class's own span rank:
        member rows never exceed `input_rank`, where the scan stops.
    """
    weight_arr = np.asarray(weights, dtype=np.int64).reshape(-1)
    cols_eff = int(cols)
    if packed_keys is None and isinstance(rows, PackedRows):
        packed_keys = rows.byte_rows()
    if packed_keys is not None and int(packed_keys.shape[0]) == int(weight_arr.shape[0]):
        positive = np.flatnonzero(weight_arr > 0)
        packed_source: np.ndarray | None = packed_keys
    elif isinstance(rows, np.ndarray) and rows.shape == (len(weight_arr), cols_eff):
        positive = np.flatnonzero(weight_arr > 0)
        packed_source = None
    else:
        positive = np.asarray(
            [
                idx
                for idx in np.flatnonzero(weight_arr > 0).tolist()
                if int(np.asarray(rows[idx]).reshape(-1).shape[0]) == cols_eff
            ],
            dtype=np.int64,
        )
        packed_source = None
    if not positive.size:
        return set(), 0, 0
    order = positive[np.argsort(weight_arr[positive], kind="stable")]
    sorted_weights = weight_arr[order]
    class_starts = np.flatnonzero(np.diff(sorted_weights)) + 1
    class_bounds = zip(
        np.concatenate(([0], class_starts)).tolist(),
        np.concatenate((class_starts, [int(order.size)])).tolist(),
        strict=True,
    )
    # One growing basis, lightest class first: a class contributes when it
    # raises the rank of the classes before it. Each chunk is packed on demand,
    # so no reordered copy of the block exists, and rows past the input rank
    # are never touched.
    words = (cols_eff + 63) // 64
    scan = PackedRankScan(words, target_rank=max(0, int(input_rank)))
    retained: set[int] = set()
    lowest_class_rank: int | None = None
    dense_block = isinstance(rows, np.ndarray) and rows.ndim == 2
    for class_start, class_stop in class_bounds:
        if scan.done:
            break
        rank_before = scan.rank
        for start in range(class_start, class_stop, _RANK_SUPPORT_CHUNK_ROWS):
            chunk_order = order[start : min(class_stop, start + _RANK_SUPPORT_CHUNK_ROWS)]
            if packed_source is not None:
                chunk_bytes = packed_source[chunk_order]
                padding = words * 8 - int(chunk_bytes.shape[1])
                if padding:
                    chunk_bytes = np.pad(chunk_bytes, ((0, 0), (0, padding)))
                chunk_packed = np.ascontiguousarray(chunk_bytes).view(LITTLE_U64)
            else:
                dense = (
                    rows[chunk_order]
                    if dense_block
                    else np.asarray([np.asarray(rows[idx]).reshape(-1) for idx in chunk_order.tolist()])
                )
                chunk_packed = pack_rows(np.bitwise_and(dense, 1).astype(np.uint8, copy=False))
                del dense
            scan.add(chunk_packed)
            if scan.done:
                break
        if lowest_class_rank is None:
            lowest_class_rank = scan.rank
        if scan.rank > rank_before:
            weight = int(sorted_weights[class_start])
            retained.add(weight)
            if rank_gains is not None:
                rank_gains[weight] = scan.rank - rank_before
    return retained, scan.rank, int(lowest_class_rank or 0)


def _packed_block_support_weights(
    byte_rows: np.ndarray,
    *,
    cols: int,
    tb: int,
) -> np.ndarray:
    """Count aligned block support directly from little-endian packed rows."""
    rows = int(byte_rows.shape[0])
    cols_eff = _positive_index(cols, name="cols")
    tb_eff = _tb_block_count(tb, name="tb")
    if cols_eff % tb_eff != 0:
        raise ValueError(f"matrix has {cols_eff} columns, not divisible by tb={tb_eff}")
    if tb_eff == 1:
        word_view = byte_rows.view(LITTLE_U64) if int(byte_rows.shape[1]) % 8 == 0 else byte_rows
        return bitwise_population_count(word_view).sum(axis=1, dtype=np.int64)
    block_cols = cols_eff // tb_eff
    support_words = block_cols // 64 + (1 if block_cols % 64 else 0)
    if support_words == 0:
        return np.zeros(rows, dtype=np.int64)
    packed_words = byte_rows.view(np.dtype("<u8")).reshape(rows, -1)
    support = np.zeros((rows, support_words), dtype=np.uint64)
    source_words = int(packed_words.shape[1])
    for block in range(tb_eff):
        start = block * block_cols
        source_word = start // 64
        shift = start % 64
        for target_word in range(support_words):
            index = source_word + target_word
            values = packed_words[:, index] >> np.uint64(shift)
            if shift and index + 1 < source_words:
                values |= packed_words[:, index + 1] << np.uint64(64 - shift)
            support[:, target_word] |= values
    tail = block_cols % 64
    if tail:
        support[:, -1] &= np.uint64((1 << tail) - 1)
    return bitwise_population_count(support).sum(axis=1, dtype=np.int64)


def _completion_subset_candidate_count(rank: int, max_subset_size: int) -> int:
    rank_eff = max(0, int(rank))
    max_size = min(rank_eff, max(0, int(max_subset_size)))
    total = 0
    for size in range(1, max_size + 1):
        total += math.comb(rank_eff, size)
    return int(total)


_COMPLETION_ESTIMATE_FIXED_BYTES = 4096
_COMPLETION_ESTIMATE_ROW_OVERHEAD_BYTES = 256
_COMPLETION_ESTIMATE_SAFETY_FACTOR = 4


def _completion_peak_bytes_estimate(*, rank: int, cols: int, candidate_space: int) -> int:
    """Conservatively size Python completion output and peak scratch.

    A candidate can exist simultaneously in the dense enumeration scratch and
    in the returned row list.  Pivot-combination batches additionally carry
    coefficient/index storage, while every returned NumPy row has Python object
    overhead. The safety factor overcounts these representations as an
    upper-bound refusal guard.
    """
    candidates = max(0, int(candidate_space))
    if candidates == 0:
        return 0
    per_candidate = max(0, int(cols)) + 8 * max(0, int(rank)) + _COMPLETION_ESTIMATE_ROW_OVERHEAD_BYTES
    return int(
        _COMPLETION_ESTIMATE_FIXED_BYTES + _COMPLETION_ESTIMATE_SAFETY_FACTOR * candidates * max(1, per_candidate)
    )


def _completion_memory_candidate_cap(*, rank: int, cols: int, max_bytes: int) -> int:
    """Return the largest candidate space admitted by the completion budget."""
    budget = max(0, int(max_bytes))
    if budget <= _COMPLETION_ESTIMATE_FIXED_BYTES:
        return 0
    per_candidate = max(0, int(cols)) + 8 * max(0, int(rank)) + _COMPLETION_ESTIMATE_ROW_OVERHEAD_BYTES
    return max(
        0,
        (budget - _COMPLETION_ESTIMATE_FIXED_BYTES) // (_COMPLETION_ESTIMATE_SAFETY_FACTOR * max(1, per_candidate)),
    )


def _completion_rows_for_pivot_subsets(
    basis: np.ndarray,
    weights_clean: set[int],
    *,
    weight_metric: str = WEIGHT_METRIC_HAMMING,
    tb: int = 1,
) -> list[np.ndarray]:
    """Enumerate weight-filtered sums of RREF basis rows by subset size.

    Under the Hamming metric every codeword of weight `w` is the sum of at
    most `w` RREF basis rows (one per pivot column in its support), so
    enumerating subset sizes `1..max(weights_clean)` is exhaustive. Under the
    block-support (Pauli) metric the safe multiplier is selected by
    `_completion_subset_size_factor`: two for `tb=2` and for a certified
    tripled `tb=3` basis, but three for a generic three-block grouping. The
    combination stream is XOR-reduced in deterministic vectorized batches.
    """
    rank = int(basis.shape[0])
    if rank <= 0 or not weights_clean:
        return []
    factor = _completion_subset_size_factor(weight_metric, tb, basis=basis)
    max_weight = min(rank, factor * max(weights_clean))
    gen = (np.asarray(basis, dtype=np.uint8) & 1).astype(np.uint8, copy=False)
    weights_requested = np.asarray(sorted(weights_clean), dtype=np.int64)
    batch_combos = 8192
    rows: list[np.ndarray] = []
    for subset_size in range(1, max_weight + 1):
        combo_iter = itertools.combinations(range(rank), subset_size)
        while True:
            block = list(itertools.islice(combo_iter, batch_combos))
            if not block:
                break
            remaining_sec()
            indices = np.asarray(block, dtype=np.int64)
            words = gen[indices[:, 0]].astype(np.uint8, copy=True)
            for position in range(1, subset_size):
                words ^= gen[indices[:, position]]
            word_weights = _metric_row_weights(words, weight_metric=weight_metric, tb=tb)
            keep = np.isin(word_weights, weights_requested)
            if np.any(keep):
                rows.extend(np.asarray(row, dtype=np.int8) for row in words[keep])
    return rows


# The packed rowspace kernel spends about this many times less per candidate
# than the Python pivot-subset enumerator; it is chosen unless the subset
# candidate space is smaller by more than this factor.
_PACKED_ROWSPACE_SPEEDUP = 32
_PACKED_CHUNK_ROWS = 1 << 16
_UNPACK_CHUNK_BYTES = 4 << 20
# Per returned row: its index and one NumPy row view.
_PACKED_ROW_OVERHEAD_BYTES = 8 + 112


def _packed_rowspace_bytes(rank: int, cols: int) -> int:
    """Bytes the packed kernel holds besides its output: word table, one slab, weights, mask, unpack scratch."""
    words = max(1, (int(cols) + 63) // 64)
    slab = min(1 << int(rank), _PACKED_CHUNK_ROWS)
    unpack = 2 * min(_UNPACK_CHUNK_BYTES, slab * int(cols))
    return slab * (17 * words + 16) + popcount_fallback_scratch_bytes(8) + unpack


def _packed_output_bytes(rows: int, cols: int) -> int:
    """Bytes of `rows` returned `int8` rows."""
    return int(rows) * (int(cols) + _PACKED_ROW_OVERHEAD_BYTES)


def completion_fits(rank: int, cols: int, max_bytes: int) -> bool:
    """Whether exact completion of a rank-`rank` code fits `max_bytes` (`0` = unbounded) for any weight classes.

    The bound holds even when every nonzero word is returned, so a search
    that relies on completion can stop early knowing completion will run.
    """
    return int(max_bytes) <= 0 or _packed_rowspace_bytes(rank, cols) + _packed_output_bytes(
        (1 << int(rank)) - 1, cols
    ) <= int(max_bytes)


def _packed_rowspace_rows(
    basis: np.ndarray,
    weights_clean: set[int],
    *,
    weight_metric: str,
    tb: int,
    max_bytes: int,
) -> tuple[list[np.ndarray] | None, int]:
    """All nonzero rowspace words whose metric weight is in `weights_clean`, and the peak bytes.

    The rowspace streams in slabs (`rowspace_slabs`), so only the
    selected rows are held. The rows are `None` as soon as the selected
    output would exceed `max_bytes` (`0` = unbounded).
    """
    rank, cols = (int(value) for value in basis.shape)
    targets = np.asarray(sorted(weights_clean), dtype=np.int64)
    working = _packed_rowspace_bytes(rank, cols)
    selected: list[np.ndarray] = []
    kept = 0
    for states in rowspace_slabs(pack_rows(np.asarray(basis, dtype=np.uint8)), _PACKED_CHUNK_ROWS):
        remaining_sec()
        if weight_metric == WEIGHT_METRIC_BLOCK_SUPPORT:
            weights = _packed_block_support_weights(states.view(np.uint8), cols=cols, tb=tb)
        else:
            weights = bitwise_population_count(states).sum(axis=1, dtype=np.int64)
        keep = np.isin(weights, targets)
        count = int(np.count_nonzero(keep))
        if not count:
            continue
        kept += count
        if int(max_bytes) > 0 and working + _packed_output_bytes(kept, cols) > int(max_bytes):
            return None, working + _packed_output_bytes(kept, cols)
        selected.extend(np.unpackbits(states[keep].view(np.uint8), axis=1, count=cols, bitorder="little").view(np.int8))
    return selected, working + _packed_output_bytes(kept, cols)


def _complete_rows_for_weights_with_report(
    basis: np.ndarray,
    weights_requested: set[int],
    *,
    rank_limit: int,
    combination_limit: int | None = None,
    max_bytes: int | None = None,
    weight_metric: str = WEIGHT_METRIC_HAMMING,
    tb: int = 1,
) -> tuple[list[np.ndarray], dict[str, object]]:
    """Complete requested classes under the shared finite memory policy.

    `max_bytes=None` selects the package-wide RAM-derived safety cap. Only an
    explicit `max_bytes=0` opts into unsafe unbounded materialization; every
    finite refusal occurs before an enumeration kernel is entered.
    """
    weights_clean = _strict_positive_weight_classes(weights_requested, name="weights_requested")
    rank_limit = _strict_integer_control(rank_limit, name="rank_limit", minimum=0)
    rank = int(basis.shape[0])
    subset_factor = _completion_subset_size_factor(weight_metric, tb, basis=basis)
    limit = (
        DEFAULT_COMPLETION_COMBINATION_LIMIT
        if combination_limit is None
        else _strict_integer_control(combination_limit, name="combination_limit", minimum=0)
    )
    memory_budget_bytes, memory_budget_source, memory_budget_defaulted = _resolve_completion_max_bytes(max_bytes)
    memory_candidate_cap = (
        _completion_memory_candidate_cap(
            rank=int(rank),
            cols=int(basis.shape[1]),
            max_bytes=int(memory_budget_bytes),
        )
        if memory_budget_bytes > 0
        else 0
    )
    report: dict[str, object] = {
        "completion_exact": False,
        "completion_mode": "none",
        "completion_candidate_space": 0,
        "completion_combination_limit": int(limit),
        "completion_attempted_weight_classes": [],
        "completion_skipped_weight_classes": [],
        "completion_memory_budget_bytes": int(memory_budget_bytes),
        "completion_memory_budget_source": str(memory_budget_source),
        "completion_memory_budget_defaulted": bool(memory_budget_defaulted),
        "completion_memory_candidate_cap": int(memory_candidate_cap),
        "completion_peak_bytes_estimate": 0,
        "completion_memory_limited": False,
        "completion_truncated": False,
    }

    if not weights_clean:
        return [], report
    if int(rank_limit) <= 0:
        report["completion_mode"] = "disabled-rank-limit"
        return [], report
    remaining_sec()  # completion starts only inside the call deadline
    if rank <= int(rank_limit):
        # Both kernels are exact here. A weight-w codeword is a sum of at most
        # w RREF basis rows, so the pivot-subset enumeration visits
        # sum_{s<=max(w)} C(rank, s) candidates; the packed kernel visits all
        # 2^rank - 1 codewords at a far lower cost per candidate. Take the
        # cheaper one that fits the memory budget.
        cols = int(basis.shape[1])
        subset_count = _completion_subset_candidate_count(rank, min(rank, subset_factor * max(weights_clean)))
        mask_count = max(0, (1 << rank) - 1)
        subset_bytes = _completion_peak_bytes_estimate(rank=int(rank), cols=cols, candidate_space=int(subset_count))
        packed_bytes = _packed_rowspace_bytes(rank, cols)
        subset_fits = memory_budget_bytes <= 0 or subset_bytes <= memory_budget_bytes
        packed_fits = memory_budget_bytes <= 0 or packed_bytes <= memory_budget_bytes
        use_subsets = subset_fits and (not packed_fits or subset_count * _PACKED_ROWSPACE_SPEEDUP < mask_count)
        use_packed = packed_fits and not use_subsets
        if use_packed or (not use_subsets and packed_bytes < subset_bytes):
            report["completion_candidate_space"] = int(mask_count)
            report["completion_peak_bytes_estimate"] = int(packed_bytes)
        else:
            report["completion_candidate_space"] = int(subset_count)
            report["completion_peak_bytes_estimate"] = int(subset_bytes)
        rows: list[np.ndarray] | None = None
        if use_subsets:
            rows = _completion_rows_for_pivot_subsets(
                basis,
                weights_clean,
                weight_metric=weight_metric,
                tb=tb,
            )
            mode = "pivot-combinations"
        elif use_packed:
            rows, peak = _packed_rowspace_rows(
                basis, weights_clean, weight_metric=weight_metric, tb=tb, max_bytes=int(memory_budget_bytes)
            )
            report["completion_peak_bytes_estimate"] = int(peak)
            mode = "packed-rowspace"
        if rows is None:
            report.update(
                {
                    "completion_mode": "skipped-memory-budget",
                    "completion_attempted_weight_classes": [],
                    "completion_skipped_weight_classes": [int(weight) for weight in sorted(weights_clean)],
                    "completion_memory_limited": True,
                }
            )
            return [], report
        report.update(
            {
                "completion_exact": True,
                "completion_mode": mode,
                "completion_attempted_weight_classes": [int(weight) for weight in sorted(weights_clean)],
                "completion_skipped_weight_classes": [],
            }
        )
        return rows, report

    if limit <= 0:
        report["completion_mode"] = "skipped-combination-limit"
        report["completion_skipped_weight_classes"] = [int(weight) for weight in sorted(weights_clean)]
        return [], report

    attempted_weights: list[int] = []
    skipped_weights: list[int] = []
    candidate_count = 0
    for weight in sorted(weights_clean):
        weight_candidate_count = _completion_subset_candidate_count(rank, min(rank, subset_factor * int(weight)))
        if int(weight_candidate_count) <= int(limit):
            attempted_weights.append(int(weight))
            candidate_count = int(weight_candidate_count)
            continue
        skipped_weights = [int(w) for w in sorted(weights_clean) if int(w) >= int(weight)]
        if not attempted_weights:
            candidate_count = int(weight_candidate_count)
        break

    report["completion_candidate_space"] = int(candidate_count)
    report["completion_peak_bytes_estimate"] = _completion_peak_bytes_estimate(
        rank=int(rank),
        cols=int(basis.shape[1]),
        candidate_space=int(candidate_count),
    )
    report["completion_attempted_weight_classes"] = list(attempted_weights)
    report["completion_skipped_weight_classes"] = list(skipped_weights)
    if not attempted_weights:
        report["completion_mode"] = "skipped-combination-limit"
        return [], report

    if memory_budget_bytes > 0 and int(report["completion_peak_bytes_estimate"]) > memory_budget_bytes:
        report.update(
            {
                "completion_mode": "skipped-memory-budget",
                "completion_attempted_weight_classes": [],
                "completion_skipped_weight_classes": [int(weight) for weight in sorted(weights_clean)],
                "completion_memory_limited": True,
            }
        )
        return [], report

    rows = _completion_rows_for_pivot_subsets(
        basis,
        set(attempted_weights),
        weight_metric=weight_metric,
        tb=tb,
    )
    report.update(
        {
            "completion_exact": not skipped_weights,
            "completion_mode": "pivot-combinations" if not skipped_weights else "partial-pivot-combinations",
        }
    )
    return rows, report


def _completion_row_report(
    retained_rows: Sequence[np.ndarray] | np.ndarray | PackedRows,
    completion_rows: Sequence[np.ndarray] | np.ndarray | PackedRows,
    *,
    cols: int,
    weight_metric: str = WEIGHT_METRIC_HAMMING,
    tb: int = 1,
) -> dict[str, object]:
    """Summarize completed rows and additions beyond the retained search rows."""
    if len(completion_rows) == 0:
        # No completion rows: the report is empty whatever was retained, so
        # the retained key set is not built.
        return {
            "completion_total_rows": 0,
            "completion_rows_added": 0,
            "completion_weight_classes": [],
        }
    cols_eff = int(cols)

    def keys(rows: Sequence[np.ndarray] | np.ndarray | PackedRows) -> np.ndarray:
        """Packed keys of the nonzero rows (one `void` value per row)."""
        if isinstance(rows, PackedRows):
            packed_rows = rows
        else:
            dense = np.asarray(rows, dtype=np.int8).reshape(len(rows), cols_eff) & 1
            packed_rows = PackedRows.from_dense(dense.view(np.uint8))
        return packed_rows[packed_rows.nonzero()].void_keys()

    remaining_sec()
    added = int(np.count_nonzero(~np.isin(np.unique(keys(completion_rows)), keys(retained_rows))))
    weights: set[int] = set()
    rows_per_chunk = max(1, (1 << 22) // max(1, cols_eff))
    for start in range(0, len(completion_rows), rows_per_chunk):
        remaining_sec()
        chunk = completion_rows[start : start + rows_per_chunk]
        if isinstance(chunk, PackedRows):
            chunk = chunk[chunk.nonzero()]
        else:
            chunk = np.asarray(chunk, dtype=np.int8) & 1
            chunk = chunk[chunk.any(axis=1)]
        if chunk.shape[0]:
            metric_values = _metric_row_weights(chunk, weight_metric=weight_metric, tb=int(tb))
            weights.update(int(value) for value in np.unique(metric_values).tolist())

    return {
        "completion_total_rows": int(len(completion_rows)),
        "completion_rows_added": int(added),
        "completion_weight_classes": [int(weight) for weight in sorted(weights)],
    }


@dataclass(frozen=True, slots=True)
class _FusedCandidates:
    """Validated packed rows carried together with the views that pass produced.

    The fused verification pass streams shape -> membership -> metric -> dedup
    key in one chunked pass over the candidates. This is what that pass hands
    to retention, completion and deduplication so none of them re-reduces the
    same block: `rows` are the accepted candidates in input order, packed
    (their byte rows are the dedup keys), and the two weight vectors the
    Hamming and resolved-metric reductions of the same rows (the same object
    whenever the resolved metric IS Hamming).
    """

    rows: PackedRows
    hamming_weights: np.ndarray
    metric_weights: np.ndarray
    weight_metric: str
    tb: int

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def packed(self) -> np.ndarray:
        """Little-endian byte rows of `rows`: the dedup keys."""
        return self.rows.byte_rows()

    def select(self, mask: np.ndarray, *, rows: PackedRows | None = None) -> _FusedCandidates:
        """Keep the masked rows and every view of them, in the same order.

        `rows` is the gather a caller has already performed under this exact
        mask; supplying it keeps one owner of the kept block.
        """
        if bool(np.all(mask)) and (rows is None or rows is self.rows):
            return self
        hamming = self.hamming_weights[mask]
        return _FusedCandidates(
            self.rows[mask] if rows is None else rows,
            hamming,
            hamming if self.metric_weights is self.hamming_weights else self.metric_weights[mask],
            self.weight_metric,
            self.tb,
        )

    def extend(self, other: _FusedCandidates, *, rows: PackedRows | None = None) -> _FusedCandidates:
        """Append another bundle, preserving row order across the join.

        `rows` is the same stacked block the caller already built, for the
        same single-owner reason as `select`.
        """
        if rows is None and not len(other):
            return self
        hamming = np.concatenate((self.hamming_weights, other.hamming_weights))
        metric = (
            hamming
            if self.metric_weights is self.hamming_weights and other.metric_weights is other.hamming_weights
            else np.concatenate((self.metric_weights, other.metric_weights))
        )
        return _FusedCandidates(
            PackedRows.concat([self.rows, other.rows], self.rows.cols) if rows is None else rows,
            hamming,
            metric,
            self.weight_metric,
            self.tb,
        )


def _fused_row_views(
    packed: np.ndarray,
    *,
    cols: int,
    weight_metric: str,
    tb: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(hamming, metric)` weights read off one packed block."""
    if not int(packed.shape[0]):
        empty = np.zeros((0,), dtype=np.int64)
        return empty, empty
    word_view = packed.view(LITTLE_U64) if int(packed.shape[1]) % 8 == 0 else packed
    hamming = bitwise_population_count(word_view).sum(axis=1, dtype=np.int64)
    if weight_metric != WEIGHT_METRIC_BLOCK_SUPPORT or int(tb) <= 1:
        # `_block_support_row_weights` degenerates to the Hamming sum at
        # tb <= 1, so the two views are the same reduction and share one array.
        return hamming, hamming
    return hamming, _packed_block_support_weights(packed, cols=int(cols), tb=int(tb))


def _fused_candidates_from_packed(
    rows: PackedRows,
    *,
    weight_metric: str,
    tb: int,
) -> _FusedCandidates:
    """Bundle canonical packed rows with their weight views."""
    hamming, metric = _fused_row_views(rows.byte_rows(), cols=rows.cols, weight_metric=str(weight_metric), tb=int(tb))
    return _FusedCandidates(rows, hamming, metric, str(weight_metric), int(tb))


def _fused_candidates_from_rows(
    rows: object,
    *,
    cols: int,
    weight_metric: str,
    tb: int,
) -> _FusedCandidates:
    """Pack a verified 0/1 block and bundle it with its weight views.

    The caller has settled membership (verified search rows, exact-completion
    output); only the views the fused tail reads are computed here.
    """
    block = np.asarray(rows, dtype=np.int8)
    block = block.reshape((block.size // int(cols) if int(cols) else 0, int(cols)))
    return _fused_candidates_from_packed(
        PackedRows.from_dense(block.view(np.uint8)), weight_metric=weight_metric, tb=tb
    )


def _unique_ranked_rows_fused(
    fused: _FusedCandidates,
    cols: int,
) -> tuple[PackedRows, np.ndarray, np.ndarray, int]:
    """Deduplicate from the keys and weights the fused pass already produced.

    The canonical result is the first occurrence of every distinct row, ordered
    by Hamming weight with the packed-key order breaking ties -- reached
    without re-packing or re-reducing the block. The ordered weight views are
    returned with the rows because the finalizer publishes exactly those.
    """
    cols_eff = int(cols)
    source_count = len(fused)
    empty = np.zeros((0,), dtype=np.int64)
    if source_count <= 0:
        return PackedRows.empty(cols_eff), empty, empty, 0
    if packed_rows_strictly_ascending(fused.packed, fused.hamming_weights):
        # Distinct rows already in canonical order (native output is): no sort or index allocation.
        return fused.rows, fused.hamming_weights, fused.metric_weights, 0
    first_idx = packed_row_first_occurrence_indices(fused.packed)
    unique_hamming = fused.hamming_weights[first_idx]
    order = np.argsort(unique_hamming, kind="stable")
    final_idx = first_idx[order]
    weights = unique_hamming[order]
    del first_idx, unique_hamming, order
    duplicate_count = source_count - int(final_idx.size)
    # Rows already distinct and in canonical order keep their buffer.
    in_order = bool(np.all(final_idx == np.arange(final_idx.size)))
    unique_block = fused.rows[: final_idx.size] if in_order else fused.rows[final_idx]
    metric = weights if fused.metric_weights is fused.hamming_weights else fused.metric_weights[final_idx]
    return unique_block, weights, metric, duplicate_count


def _complete_rows_for_weights_with_report_cached(
    cache: dict[Any, Any] | None,
    basis: np.ndarray,
    weights_requested: set[int],
    *,
    rank_limit: int,
    combination_limit: int | None = None,
    max_bytes: int | None = None,
    weight_metric: str = WEIGHT_METRIC_HAMMING,
    tb: int = 1,
) -> tuple[list[np.ndarray], dict[str, object]]:
    """Cache deterministic class completion by weights, limits and layout.

    The key is (weights, rank_limit, combination_limit, max_bytes policy,
    weight_metric, tb); a hit copies byte-identical rows without enumeration.
    cache=None disables memoization. Enabled completion time, including cache
    hits, accumulates in cache[COMPLETION_SECONDS_CACHE_KEY].
    A nonpositive rank limit skips completion.
    That disabled pass is not charged as completion time.
    """
    counted = cache is not None and int(rank_limit) > 0
    started = time.perf_counter()
    try:
        return _complete_rows_for_weights_with_report_uncounted(
            cache,
            basis,
            weights_requested,
            rank_limit=rank_limit,
            combination_limit=combination_limit,
            max_bytes=max_bytes,
            weight_metric=weight_metric,
            tb=tb,
        )
    finally:
        if counted:
            assert cache is not None
            cache[COMPLETION_SECONDS_CACHE_KEY] = float(cache.get(COMPLETION_SECONDS_CACHE_KEY, 0.0)) + max(
                0.0, time.perf_counter() - started
            )


def _complete_rows_for_weights_with_report_uncounted(
    cache: dict[Any, Any] | None,
    basis: np.ndarray,
    weights_requested: set[int],
    *,
    rank_limit: int,
    combination_limit: int | None,
    max_bytes: int | None,
    weight_metric: str,
    tb: int,
) -> tuple[list[np.ndarray], dict[str, object]]:
    """Memoization body of `_complete_rows_for_weights_with_report_cached`."""
    if cache is None:
        return _complete_rows_for_weights_with_report(
            basis,
            weights_requested,
            rank_limit=rank_limit,
            combination_limit=combination_limit,
            max_bytes=max_bytes,
            weight_metric=weight_metric,
            tb=tb,
        )
    key = (
        frozenset(int(weight) for weight in weights_requested),
        int(rank_limit),
        None if combination_limit is None else int(combination_limit),
        ("default", default_memory_budget_bytes()) if max_bytes is None else ("explicit", max(0, int(max_bytes))),
        str(weight_metric),
        int(tb),
    )
    hit = cache.get(key)
    if hit is None:
        hit = _complete_rows_for_weights_with_report(
            basis,
            weights_requested,
            rank_limit=rank_limit,
            combination_limit=combination_limit,
            max_bytes=max_bytes,
            weight_metric=weight_metric,
            tb=tb,
        )
        width = int(basis.shape[1])
        cache[key] = (np.array(hit[0], dtype=np.int8).reshape(len(hit[0]), width), dict(hit[1]))
        return hit
    cached_rows, cached_report = hit
    return list(cached_rows.copy()), dict(cached_report)


def _finish_verified_search(
    accepted: Sequence[np.ndarray] | np.ndarray | _FusedCandidates,
    *,
    basis: np.ndarray,
    cols: int,
    rank: int,
    class_count: int,
    completion_rank: int,
    completion_combination_limit: int,
    max_vectors_eff: int,
    tb_eff: int,
    candidate_rows: int,
    completion_cache: dict[Any, Any] | None = None,
    completion_max_bytes: int | None = None,
    weight_metric: object = None,
    weight_floor: int = 0,
    weight_ceiling: int = 0,
    diagnostics: str = DIAGNOSTICS_SUMMARY,
) -> tuple[PackedRows, dict[str, object]]:
    """Retain, complete, deduplicate and count verified Stern rows.

    The resolved metric governs retention and class completion.
    None derives Hamming at tb_eff=1 and Pauli block support at tb_eff=2 or 3;
    the fragment echoes it. Dense accepted rows are packed once on entry.
    Packed candidates reuse their stored weights and keys.
    diagnostics controls auxiliary views.

    Returns:
        Packed rows and the shared payload fragment, over which the caller
        merges its method-specific keys without collisions.
    """
    level = resolve_diagnostics(diagnostics)
    resolved_weight_metric = resolve_weight_metric(weight_metric, int(tb_eff))
    requested_weight_metric = "tb-derived" if weight_metric is None else str(weight_metric)
    if isinstance(accepted, _FusedCandidates):
        fused = accepted
        if fused.weight_metric != resolved_weight_metric or int(fused.tb) != int(tb_eff):
            raise ValueError("fused candidates were reduced under a different weight metric")
    else:
        # Dense rows are packed once here; the whole tail then runs on packed rows.
        block = np.asarray(accepted, dtype=np.int8)
        if block.ndim != 2:
            block = block.reshape(len(accepted), int(cols))
        if isinstance(accepted, list):
            accepted.clear()
        fused = _fused_candidates_from_rows(block, cols=int(cols), weight_metric=resolved_weight_metric, tb=int(tb_eff))
        del block

    completion_cache_eff: dict[Any, Any] = {} if completion_cache is None else completion_cache
    completion_seconds_total = 0.0

    def harvest_completion_seconds() -> float:
        """Drain the shared cache's completion timer into the local total."""
        nonlocal completion_seconds_total
        completion_seconds_total += max(0.0, float(completion_cache_eff.pop(COMPLETION_SECONDS_CACHE_KEY, 0.0)))
        return completion_seconds_total

    def discard_completion_cache() -> None:
        """Release memoized rows while keeping the measured completion time."""
        harvest_completion_seconds()
        completion_cache_eff.clear()

    def retain_candidates() -> tuple[np.ndarray | PackedRows, dict[str, object], dict[str, object]]:
        views: dict[str, object] = {}
        retained, report = _retain_low_weight_class_candidates(
            fused.rows,
            fused.metric_weights,
            class_count=int(class_count),
            input_rank=int(rank),
            cols=int(cols),
            basis=basis,
            completion_rank=int(completion_rank),
            completion_combination_limit=int(completion_combination_limit),
            completion_cache=completion_cache_eff,
            completion_max_bytes=completion_max_bytes,
            weight_metric=resolved_weight_metric,
            tb=int(tb_eff),
            retention=views,
            packed_keys=fused.packed,
            _canonical_binary_int8=True,
        )
        return retained, report, views

    retained, class_report, retention_out = retain_candidates()
    search_class_report = class_report
    keep_mask = retention_out.get("keep_mask")
    if not isinstance(keep_mask, np.ndarray):
        raise RuntimeError("fused retention returned no keep mask to subset its views by")
    # `retained` is the gather this mask selects, so the bundle adopts it
    # without a second copy.
    fused = fused.select(keep_mask, rows=retained)
    accepted = retained
    accepted_rows_before_completion = int(accepted.shape[0])

    # `accepted` is the retention output: uniform width-`cols` int8 rows, so one
    # vectorized pass over the stacked block replaces a per-row np.sum/np.any
    # comprehension over the whole (up to ~10^5-row) candidate set. Discovered
    # classes are read in the resolved metric so completion targets the same
    # (Pauli-support) weight the rows were retained under.
    if accepted_rows_before_completion:
        # Already reduced under this very metric; zero rows have weight 0.
        _acc_weights = fused.metric_weights
        discovered_weights = {int(weight) for weight in np.unique(_acc_weights[_acc_weights > 0])}
        del _acc_weights
    else:
        discovered_weights = set()
    reselect_prefix = False
    prefix_discovery_refusal: str | None = None
    discover_prefix = int(class_count) > 0 and 0 < int(rank) <= int(completion_rank)
    bound_scale = 1
    if (
        discover_prefix
        and resolved_weight_metric == WEIGHT_METRIC_HAMMING
        and int(tb_eff) > 1
        and (weight_floor or weight_ceiling)
    ):
        # Stern bounds use native support weight, even when the caller groups
        # output by raw Hamming weight. Only certified tripling has a fixed ratio.
        if int(tb_eff) == 3 and qpcm_tripled_third_block_matches(basis):
            bound_scale = 2
        else:
            prefix_discovery_refusal = "skipped-prefix-metric"
    if discover_prefix and prefix_discovery_refusal is None:
        # Class closure cannot discover a class absent from the native feed.
        # Within the opt-in small-rank policy, find the true prefix first, then
        # use the existing bounded completion kernels to materialize its rows.
        started = time.perf_counter()
        try:
            budget, _, _ = _resolve_completion_max_bytes(completion_max_bytes)
            histogram = stream_binary_codeword_weight_histograms(
                basis,
                tb=int(tb_eff) if resolved_weight_metric == WEIGHT_METRIC_BLOCK_SUPPORT else 1,
                max_bytes=budget or sys.maxsize,
            )
            counts = cast(
                dict[str, int],
                histogram[
                    "block_weight_counts"
                    if resolved_weight_metric == WEIGHT_METRIC_BLOCK_SUPPORT and int(tb_eff) > 1
                    else "weight_counts"
                ],
            )
            prefix = set(
                sorted(
                    int(weight)
                    for weight in counts
                    if int(weight) >= max(1, bound_scale * int(weight_floor))
                    and (int(weight_ceiling) <= 0 or int(weight) <= bound_scale * int(weight_ceiling))
                )[: int(class_count)]
            )
            reselect_prefix = prefix != discovered_weights
            discovered_weights = prefix | set(_mapping_list(class_report, "rank_supporting_weight_classes"))
        except ValueError:
            # Exact discovery obeys the same finite memory/state limits. Keep
            # verified search rows when that additional proof is unaffordable.
            prefix_discovery_refusal = "skipped-prefix-resource"
        finally:
            completion_seconds_total += max(0.0, time.perf_counter() - started)
    completion_rows, completion_meta = _complete_rows_for_weights_with_report_cached(
        completion_cache_eff,
        basis,
        discovered_weights,
        rank_limit=int(completion_rank),
        combination_limit=int(completion_combination_limit),
        max_bytes=completion_max_bytes,
        weight_metric=resolved_weight_metric,
        tb=int(tb_eff),
    )
    completion_attempted = bool(discovered_weights)
    completion_exact = bool(
        completion_attempted and completion_meta.get("completion_exact") is True and prefix_discovery_refusal is None
    )
    completed_rows = len(completion_rows)
    completion_report = _completion_row_report(
        accepted,
        completion_rows,
        cols=int(cols),
        weight_metric=resolved_weight_metric,
        tb=int(tb_eff),
    )
    if completion_rows:
        completion_block = np.asarray(completion_rows, dtype=np.int8)
        # Exact-completion output is canonical binary by construction, so the
        # join only owes the packed rows their missing views.
        fused = fused.extend(
            _fused_candidates_from_rows(
                completion_block,
                cols=int(cols),
                weight_metric=resolved_weight_metric,
                tb=int(tb_eff),
            )
        )
        accepted = fused.rows
        del completion_block
        completion_rows.clear()
    if reselect_prefix and completion_exact:
        # Lighter classes found by completion can make the selected spanning
        # frontier unnecessary.
        # Apply the same whole-class policy to the completed union.
        accepted, class_report, retention_out = retain_candidates()
        fused = fused.select(retention_out["keep_mask"], rows=accepted)
    discard_completion_cache()

    vectors, hamming_weights, weights, duplicate_rows = _unique_ranked_rows_fused(fused, int(cols))
    fused = None
    if reselect_prefix and completion_exact:
        # Count only completed rows that ship after the new class selection.
        # `completed_rows` above still records all kernel-produced work.
        completion_report = _completion_row_report(
            retained,
            vectors,
            cols=int(cols),
            weight_metric=resolved_weight_metric,
            tb=int(tb_eff),
        )
    max_vectors_class_cap_bypassed = bool(int(max_vectors_eff) > 0 and int(vectors.shape[0]) > int(max_vectors_eff))
    vectors_nonempty = int(vectors.shape[0]) > 0 and int(vectors.shape[1]) > 0
    # The dedup gathered the Hamming and metric views by the same index it
    # gathered the rows by, so both published distributions are in hand. The
    # metric view IS the Hamming view under the Hamming metric and at tb <= 1.
    hamming_metric = resolved_weight_metric == WEIGHT_METRIC_HAMMING
    metric_is_hamming_reduction = hamming_metric or int(tb_eff) <= 1
    publish_auxiliary_views = level != DIAGNOSTICS_MINIMAL
    weight_counts = _weight_counts_dict(weights)
    auxiliary_views: dict[str, object] = {}
    hamming_weight_counts: dict[str, int] | None = None
    if publish_auxiliary_views:
        # Equal values, separate dict objects: a consumer that mutates one
        # published view must not change another.
        hamming_weight_counts = (
            dict(weight_counts) if metric_is_hamming_reduction else _weight_counts_dict(hamming_weights)
        )
        if vectors_nonempty and (not hamming_metric or int(tb_eff) <= 1):
            tb_weight_counts = dict(weight_counts)
        else:
            # A Hamming-metric run above tb=1 is the one case needing a second
            # reduction. The `vectors_nonempty` guard also preserves the degenerate
            # zero-column block, where `_tb_weight_counts_dict` reports one row at
            # weight 0 while the empty-array views report nothing.
            tb_weight_counts = _tb_weight_counts_dict(vectors, int(tb_eff))
        auxiliary_views = {
            "hamming_min_weight": int(hamming_weights.min()) if hamming_weights.size else 0,
            "hamming_max_weight": int(hamming_weights.max()) if hamming_weights.size else 0,
            "hamming_weight_counts": hamming_weight_counts,
            "tb_weight_counts": tb_weight_counts,
            "tb_weight_count_metric": "block-support" if int(tb_eff) > 1 else "hamming",
            "tb_weight_classes_found": _weight_classes_list(tb_weight_counts),
        }

    fragment: dict[str, object] = {
        "rows_v": int(vectors.shape[0]),
        "completed_rows": int(completed_rows),
        **completion_report,
        "completion_attempted": bool(completion_attempted),
        "completion_exact": bool(completion_exact),
        "completion_truncated": bool(completion_meta.get("completion_truncated", False)),
        "completion_rank_limit": int(completion_rank),
        "completion_combination_limit": _mapping_int(
            completion_meta, "completion_combination_limit", completion_combination_limit
        ),
        "completion_candidate_space": _mapping_int(completion_meta, "completion_candidate_space"),
        "completion_mode": prefix_discovery_refusal or str(completion_meta.get("completion_mode", "none") or "none"),
        "completion_attempted_weight_classes": [
            int(weight) for weight in _mapping_list(completion_meta, "completion_attempted_weight_classes")
        ],
        "completion_skipped_weight_classes": [
            int(weight) for weight in _mapping_list(completion_meta, "completion_skipped_weight_classes")
        ],
        "completion_memory_budget_bytes": _mapping_int(completion_meta, "completion_memory_budget_bytes"),
        "completion_memory_budget_source": str(
            completion_meta.get("completion_memory_budget_source", "default-safety-cap") or "default-safety-cap"
        ),
        "completion_memory_budget_defaulted": bool(completion_meta.get("completion_memory_budget_defaulted", False)),
        "completion_memory_candidate_cap": _mapping_int(completion_meta, "completion_memory_candidate_cap"),
        "completion_peak_bytes_estimate": _mapping_int(completion_meta, "completion_peak_bytes_estimate"),
        "completion_memory_limited": bool(completion_meta.get("completion_memory_limited", False)),
        # Measured across the retention decision and the completion pass, which
        # share one memo cache: the second is a cache hit whenever the first
        # already enumerated the same class, so only the accumulated total is a
        # faithful completion cost.
        "completion_seconds": completion_seconds_total,
        "duplicate_rows": int(duplicate_rows),
        "discarded_non_retained_weight_rows": _mapping_int(search_class_report, "discarded_non_retained_weight_rows"),
        "low_weight_class_count": int(class_count),
        # Named retention objective for low_weight_class_count; completion_exact records completeness.
        "objective": low_weight_objective(int(class_count)),
        "retained_weight_classes": _mapping_list(class_report, "retained_weight_classes"),
        "completed_lowest_class_spans_input_rank": bool(class_report["completed_lowest_class_spans_input_rank"]),
        "lowest_class_span_rank": _mapping_int(class_report, "lowest_class_span_rank"),
        "stable_rank_support_applied": bool(class_report["stable_rank_support_applied"]),
        "rank_supporting_weight_classes": _mapping_list(class_report, "rank_supporting_weight_classes"),
        "rank_support_span_rank": _mapping_int(class_report, "rank_support_span_rank"),
        "max_vectors_class_cap_bypassed": bool(max_vectors_class_cap_bypassed),
        "accepted_rows_before_class_filter": _mapping_int(search_class_report, "accepted_rows_before_class_filter"),
        "accepted_rows_after_class_filter": _mapping_int(search_class_report, "accepted_rows_after_class_filter"),
        "accepted_rows_before_completion": int(accepted_rows_before_completion),
        "max_vectors": int(max_vectors_eff),
        "min_weight": int(weights.min()) if weights.size else 0,
        "max_weight": int(weights.max()) if weights.size else 0,
        "weight_counts": weight_counts,
        "weight_classes_found": _weight_classes_list(weight_counts),
        **auxiliary_views,
        "requested_weight_metric": str(requested_weight_metric),
        "resolved_weight_metric": str(resolved_weight_metric),
        "headline_weight_metric": str(resolved_weight_metric),
    }
    _attach_low_weight_vector_report(
        fragment,
        vectors,
        candidate_rows=int(candidate_rows),
        verified_rows=_mapping_int(search_class_report, "accepted_rows_before_class_filter"),
        kept_rows_before_completion=int(accepted_rows_before_completion),
        # `low_weight_output_weight_counts` is the raw Hamming view of this very
        # block, which was already reduced above; passing it in avoids a
        # further pass over the block. Withheld on the degenerate zero-column block,
        # where `hamming_weights` is empty while the report counts one row.
        row_weight_counts=hamming_weight_counts,
        publish_weight_views=publish_auxiliary_views,
        _canonical_binary_int8=True,
    )
    return vectors, fragment


def _retain_low_weight_class_candidates(
    rows: Sequence[np.ndarray] | np.ndarray | PackedRows,
    weights: Sequence[int] | None = None,
    *,
    class_count: int,
    input_rank: int,
    cols: int,
    basis: np.ndarray | None,
    completion_rank: int,
    completion_combination_limit: int | None = None,
    completion_cache: dict[Any, Any] | None = None,
    completion_max_bytes: int | None = None,
    weight_metric: str | None = None,
    tb: int = 1,
    retention: dict[str, object] | None = None,
    packed_keys: np.ndarray | None = None,
    _canonical_binary_int8: bool = False,
) -> tuple[np.ndarray | PackedRows, dict[str, object]]:
    """Retain discovered rows by whole positive-weight class.

    Zero rows pass through outside the class budget.
    Precomputed weights and packed keys reuse prior reductions.
    retention receives the keep_mask for associated row views.
    The caller performs exact completion and final deduplication.
    _canonical_binary_int8 is an internal claim that skips the binary rescan;
    it defaults to False and does not change retention.
    """
    cols_eff = int(cols)
    try:
        source_rows = int(rows.shape[0]) if isinstance(rows, (np.ndarray, PackedRows)) else len(rows)
    except (TypeError, IndexError) as exc:
        raise ValueError("low-weight rows must be a sized row collection") from exc

    # Keep one owner through weights, retention and deduplication to avoid
    # creating and restacking a Python array object for every row.
    block: np.ndarray | PackedRows
    if isinstance(rows, PackedRows):
        if rows.cols != cols_eff:
            raise ValueError("low-weight vector column count mismatch")
        raw_block = rows
    elif isinstance(rows, np.ndarray):
        if rows.ndim != 2 or int(rows.shape[1]) != cols_eff:
            raise ValueError("low-weight vector column count mismatch")
        raw_block = np.asarray(rows, dtype=np.int8)
    else:
        rows_list = rows if isinstance(rows, list) else list(rows)
        uniform = all(
            isinstance(row, np.ndarray) and row.ndim == 1 and int(row.shape[0]) == cols_eff for row in rows_list
        )
        if uniform:
            raw_block = np.asarray(rows_list, dtype=np.int8).reshape((len(rows_list), cols_eff))
        else:
            raw_block = np.empty((len(rows_list), cols_eff), dtype=np.int8)
            for index, row in enumerate(rows_list):
                arr = np.asarray(row, dtype=np.int8).reshape(-1)
                if int(arr.shape[0]) != cols_eff:
                    raise ValueError("low-weight vector column count mismatch")
                raw_block[index] = arr
    if (
        not isinstance(raw_block, PackedRows)
        and not _canonical_binary_int8
        and raw_block.size
        and (int(raw_block.min()) < 0 or int(raw_block.max()) > 1)
    ):
        block = np.bitwise_and(raw_block, np.int8(1))
    else:
        block = raw_block

    resolved_metric = resolve_weight_metric(weight_metric, int(tb))
    if isinstance(weights, np.ndarray) and weights.dtype == np.dtype(np.int64) and weights.ndim == 1:
        # An already-reduced view of these rows: adopt it as-is.
        weights_eff = weights
        if int(weights_eff.shape[0]) != source_rows:
            raise ValueError("row and weight counts differ")
    elif weights is None:
        if resolved_metric == WEIGHT_METRIC_BLOCK_SUPPORT:
            # Group by Pauli support weight (OR across the tb column blocks), not
            # raw Hamming, so a Y-heavy class is not spuriously split off as a
            # heavier class and dropped.
            weights_eff = _block_support_row_weights(block, tb)
        elif isinstance(block, PackedRows):
            weights_eff = block.hamming_weights()
        else:
            weights_eff = block.sum(axis=1, dtype=np.int64)
    else:
        weights_eff = np.asarray([int(weight) for weight in weights], dtype=np.int64)
        if int(weights_eff.shape[0]) != source_rows:
            raise ValueError("row and weight counts differ")

    retained_weight_classes: set[int] = set()
    completed_lowest_class_spans_input_rank = False
    lowest_class_span_rank = 0
    stable_rank_support_applied = False
    rank_supporting_weight_classes: set[int] = set()
    rank_support_span_rank = 0
    if bool(np.any(weights_eff > 0)):
        if basis is None:
            classes = [int(weight) for weight in np.unique(weights_eff[weights_eff > 0]).tolist()]
            rank_supporting_weight_classes, rank_support_span_rank, lowest_class_span_rank = _rank_supporting_frontier(
                block,
                weights_eff,
                cols=cols_eff,
                input_rank=int(input_rank),
                packed_keys=packed_keys,
            )
            if int(class_count) <= 0:
                # The lightest whole classes that span the discovered rowspace.
                retained_weight_classes = set(rank_supporting_weight_classes)
                stable_rank_support_applied = True
            else:
                # A requested minimum class can be rank-deficient. Retain its
                # rank-supporting frontier as whole classes so invariant rows
                # still span the input.
                retained_weight_classes = set(classes[: int(class_count)]) | rank_supporting_weight_classes
        elif int(completion_rank) <= 0:
            # Exact completion is disabled, so run the rank-supporting frontier once
            # and reuse its lowest-class rank instead of scanning the lightest class twice.
            rank_supporting_weight_classes, rank_support_span_rank, _lowest_rank = _rank_supporting_frontier(
                block,
                weights_eff,
                cols=cols_eff,
                input_rank=int(input_rank),
                packed_keys=packed_keys,
            )
            (
                retained_weight_classes,
                completed_lowest_class_spans_input_rank,
                lowest_class_span_rank,
            ) = _retained_low_weight_classes_for_rows(
                block,
                weights_eff,
                class_count=int(class_count),
                input_rank=int(input_rank),
                cols=cols_eff,
                basis=basis,
                completion_rank=0,
                completion_combination_limit=completion_combination_limit,
                completion_cache=completion_cache,
                completion_max_bytes=completion_max_bytes,
                weight_metric=resolved_metric,
                tb=tb,
                lowest_rank_precomputed=int(_lowest_rank),
            )
            if int(class_count) <= 0:
                retained_weight_classes = set(rank_supporting_weight_classes)
            else:
                retained_weight_classes |= rank_supporting_weight_classes
            stable_rank_support_applied = int(class_count) <= 0
        else:
            (
                retained_weight_classes,
                completed_lowest_class_spans_input_rank,
                lowest_class_span_rank,
            ) = _retained_low_weight_classes_for_rows(
                block,
                weights_eff,
                class_count=int(class_count),
                input_rank=int(input_rank),
                cols=cols_eff,
                basis=basis,
                completion_rank=int(completion_rank),
                completion_combination_limit=completion_combination_limit,
                completion_cache=completion_cache,
                completion_max_bytes=completion_max_bytes,
                weight_metric=resolved_metric,
                tb=tb,
            )
            if int(class_count) <= 0 and completed_lowest_class_spans_input_rank:
                # Exact completion already proved the lowest class spans: it is
                # the complete frontier and its completed span is accurate.
                rank_supporting_weight_classes = set(retained_weight_classes)
                rank_support_span_rank = int(lowest_class_span_rank)
            else:
                rank_supporting_weight_classes, rank_support_span_rank, _lowest_rank = _rank_supporting_frontier(
                    block,
                    weights_eff,
                    cols=cols_eff,
                    input_rank=int(input_rank),
                    packed_keys=packed_keys,
                )
                if int(class_count) <= 0:
                    retained_weight_classes = set(rank_supporting_weight_classes)
                else:
                    retained_weight_classes |= rank_supporting_weight_classes
            stable_rank_support_applied = int(class_count) <= 0

    keep_mask = weights_eff == 0
    if retained_weight_classes:
        keep_mask |= np.isin(weights_eff, np.asarray(sorted(retained_weight_classes), dtype=np.int64))
    discarded_non_retained = int(np.count_nonzero((weights_eff > 0) & ~keep_mask))
    kept = block if bool(np.all(keep_mask)) else block[keep_mask]
    if retention is not None:
        retention["keep_mask"] = keep_mask

    report: dict[str, object] = {
        "discarded_non_retained_weight_rows": int(discarded_non_retained),
        "retained_weight_classes": [int(weight) for weight in sorted(retained_weight_classes)],
        "completed_lowest_class_spans_input_rank": bool(completed_lowest_class_spans_input_rank),
        "lowest_class_span_rank": int(lowest_class_span_rank),
        "stable_rank_support_applied": bool(stable_rank_support_applied),
        "rank_supporting_weight_classes": [int(weight) for weight in sorted(rank_supporting_weight_classes)],
        "rank_support_span_rank": int(rank_support_span_rank),
        "accepted_rows_before_class_filter": int(source_rows),
        "accepted_rows_after_class_filter": int(kept.shape[0]),
    }
    return kept, report
