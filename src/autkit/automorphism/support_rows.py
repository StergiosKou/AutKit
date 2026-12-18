"""Support-row preparation for graph automorphism workflows."""

from __future__ import annotations

import numpy as np

from .._linalg.gf2_rref import packed_rank_scan
from .._linalg.packing import PackedRows, bitwise_population_count
from ..low_weight._low_weight_common import validate_tb_layout
from ..low_weight.finalization import _block_support_row_weights, resolve_weight_metric
from .binary_code_helpers import (
    _as_dense_binary_rows,
    stable_unique_packed_rows,
)

MAX_ROWSPACE_STABILIZER_ZERO_COLS = 64
"""Largest count of all-zero columns in a non-spanning row set solved directly via `rowspace_stabilizer`."""


def count_zero_columns(rows: np.ndarray | PackedRows, cols: int) -> int:
    """Number of columns in `0..cols-1` that have no 1 in any row of `rows`."""
    width = int(cols)
    if width <= 0:
        return 0
    if isinstance(rows, PackedRows):
        if len(rows) == 0:
            return width
        needed_words = (width + 63) // 64
        or_words = np.bitwise_or.reduce(rows.words[:, :needed_words], axis=0)
        if width & 63:
            or_words[-1] &= np.uint64((1 << (width & 63)) - 1)
        active = int(bitwise_population_count(or_words).sum())
        return width - active
    arr = np.asarray(rows)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return width
    return width - int(np.count_nonzero(arr[:, :width].any(axis=0)))


def _distinct_nonzero_rows(rows: PackedRows) -> tuple[PackedRows, int, np.ndarray]:
    """First-seen distinct nonzero rows, the number of zero rows dropped, and their Hamming weights."""
    nonzero = rows.nonzero()
    zero_rows = int(np.count_nonzero(~nonzero))
    kept, _duplicates, hamming = stable_unique_packed_rows(rows if zero_rows == 0 else rows[nonzero])
    return kept, zero_rows, hamming


def _contained_rows(members: PackedRows, queries: PackedRows) -> np.ndarray:
    """Mask of the nonzero `queries` rows that occur among nonzero `members`."""
    if not len(members) or not len(queries):
        return np.zeros(len(queries), dtype=bool)
    keys = np.sort(members.void_keys())
    wanted = queries.void_keys()
    positions = np.minimum(np.searchsorted(keys, wanted), int(keys.size) - 1)
    return np.asarray(keys[positions] == wanted, dtype=bool)


def _completion_flag(payload: dict[str, object], key: str) -> bool | None:
    if key not in payload:
        return None
    value = payload.get(key)
    return value if type(value) is bool else None


def prepare_graph_support_rows(
    original_matrix: np.ndarray,
    generated_rows: np.ndarray | PackedRows | None,
    generated_payload: dict[str, object] | None = None,
    *,
    tb: int = 1,
    require_span: bool = True,
    require_class_completion: bool = False,
    preserve_supplied: bool = False,
    original_rank: int | None = None,
) -> tuple[np.ndarray | PackedRows, dict[str, object]]:
    """Return graph support rows plus a report describing the safety policy.

    The rows come back packed when `generated_rows` is packed and as dense
    `int8` otherwise. `preserve_supplied` disables augmentation for a
    deliberate no-search feed. Deduplication and removal of inert zero rows
    leave its stabilizer unchanged. Callers handle supplied rows that do
    not span the code and validate the returned code automorphisms.
    `original_rank` is the rank of `original_matrix` when the caller has it.
    """
    # Validate the block layout up front so a bad tb/column count (e.g. a tb=3
    # graph whose variable count is not divisible by 3) raises here, before any
    # constraint graph is built.
    validate_tb_layout(original_matrix, int(tb))
    original_dense = _as_dense_binary_rows(original_matrix)
    n_cols = int(original_dense.shape[1])
    original = PackedRows.from_dense(original_dense)
    packed_output = isinstance(generated_rows, PackedRows)
    if generated_rows is None:
        generated = PackedRows.empty(n_cols)
    elif isinstance(generated_rows, PackedRows):
        generated = generated_rows
    else:
        generated = PackedRows.from_dense(_as_dense_binary_rows(generated_rows))
    if generated.cols != n_cols:
        raise ValueError(
            "generated support rows must have the same column count as the original matrix "
            f"({generated.cols} != {n_cols})"
        )

    original_clean, original_zero_rows, original_weights = _distinct_nonzero_rows(original)
    generated_clean, generated_zero_rows, generated_weights = _distinct_nonzero_rows(generated)
    if original_rank is None:
        original_rank = packed_rank_scan(original_clean).rank
    scan = packed_rank_scan(generated_clean)
    generated_rank = scan.rank
    scan.add(original_clean.words)
    union_rank = scan.rank
    original_is_contained = union_rank == generated_rank
    del scan

    generated_spans = bool(len(generated_clean) > 0 and generated_rank >= original_rank and original_is_contained)
    payload = dict(generated_payload or {})
    completion_exact = _completion_flag(payload, "completion_exact")
    completion_truncated = _completion_flag(payload, "completion_truncated")
    generated_marked_incomplete = completion_truncated is True or completion_exact is False
    if require_class_completion and completion_exact is not True:
        generated_marked_incomplete = True

    weight_matched_original_rows_added = 0
    if preserve_supplied:
        policy = "supplied-rows-unchanged"
        final_rows = generated_clean
        original_rows_added = 0
        generated_rows_used = len(generated_clean)
    elif len(generated_clean) == 0:
        policy = "original-only-no-generated-rows"
        final_rows = original_clean
        original_rows_added = len(original_clean)
        generated_rows_used = 0
    elif (not require_span or generated_spans) and (not generated_marked_incomplete or not require_class_completion):
        # Spanning rows already constrain the code. Add defining rows only at
        # retained weights when a heuristic feed missed them. Exact classes already
        # contain these rows.
        missing = original_clean[:0]
        if completion_exact is not True:
            # The retained classes are classes of the search's metric: block support above tb=1 unless the search
            # asked for Hamming weight. A defining row whose Hamming weight matches a retained class can belong to a
            # heavier class of that metric, and adding it would break the classes' invariance.
            requested = payload.get("resolved_weight_metric", payload.get("weight_count_metric"))
            metric = resolve_weight_metric(requested, tb)
            if metric == "block-support" and int(tb) > 1:
                generated_weights = _block_support_row_weights(generated_clean, int(tb))
                original_weights = _block_support_row_weights(original_clean, int(tb))
            retained_class_weights = {int(value) for value in np.unique(generated_weights)}
            payload_classes = payload.get("retained_weight_classes")
            if isinstance(payload_classes, (list, tuple)):
                for value in payload_classes:
                    try:
                        weight_value = int(value)
                    except (TypeError, ValueError):
                        continue
                    if weight_value > 0:
                        retained_class_weights.add(weight_value)
            candidates = original_clean[
                np.isin(original_weights, np.asarray(sorted(retained_class_weights), dtype=np.int64))
            ]
            missing = candidates[~_contained_rows(generated_clean, candidates)]
        if len(missing):
            policy = "generated-spans-input-with-weight-matched-original-rows"
            final_rows = PackedRows.concat([generated_clean, missing], n_cols)
            original_rows_added = len(missing)
            weight_matched_original_rows_added = len(missing)
        else:
            policy = "generated-spans-input"
            final_rows = generated_clean
            original_rows_added = 0
        generated_rows_used = len(generated_clean)
    else:
        policy = "appended-original-input-rows"
        missing = original_clean[~_contained_rows(generated_clean, original_clean)]
        final_rows = PackedRows.concat([generated_clean, missing], n_cols) if len(missing) else generated_clean
        original_rows_added = len(missing)
        generated_rows_used = len(generated_clean)

    report = {
        "graph_support_policy": policy,
        "graph_support_original_rows": len(original),
        "graph_support_generated_rows": len(generated),
        "graph_support_final_rows": len(final_rows),
        "graph_support_original_rank": int(original_rank),
        "graph_support_generated_rank": int(generated_rank),
        "graph_support_union_rank": int(union_rank),
        "graph_support_original_rows_added": int(original_rows_added),
        "graph_support_generated_rows_used": int(generated_rows_used),
        "graph_support_generated_spans_input_rank": bool(generated_spans),
        "graph_support_completion_exact": completion_exact,
        "graph_support_completion_truncated": completion_truncated,
        "graph_support_zero_rows_removed": int(original_zero_rows + generated_zero_rows),
        "graph_support_weight_matched_original_rows_added": int(weight_matched_original_rows_added),
        "support_rows_include_original_input": policy not in {"generated-spans-input", "supplied-rows-unchanged"},
    }
    return (final_rows if packed_output else final_rows.dense()), report


__all__ = [
    "prepare_graph_support_rows",
]
