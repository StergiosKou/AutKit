"""Low-weight rows feeding the exact backends, and codeword-store input/output.

Deduplicates and retains low-weight rows by weight class, completes classes
when the rank allows it, prepares the Desauto invariant rows, and loads,
filters, saves and completes canonical codeword stores.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from .._defaults import DEFAULT_SEED
from .._linalg.gf2_rref import (
    gf2_packed_rowspace_membership_mask,
    gf2_rowspace_membership_mask,
    gf2_rref_pivots,
    gf2_rref_rows,
)
from .._linalg.packing import PackedRows, pack_rows
from ..bindings import _payload as _binding_payload
from ..bindings import _runtime as _binding_runtime
from ..bindings import _transport as _binding_transport
from ..low_weight._low_weight_common import (
    PYTHON_COMPLETION_MAX_RANK,
    VALIDATION_CERTIFIED,
    VALIDATION_TRUSTED_STORE,
    _as_bool,
    _completion_combination_limit,
    _param_value,
    _retained_low_weight_classes,
    canonical_ge_update,
    normalize_low_weight_mode,
    resolve_validation,
    validate_sparse_tb_layout,
    validate_tb_layout,
)
from ..low_weight.bz_low_weight import BZ_LW_MODE
from ..low_weight.exceptions import LowWeightValidationError
from ..low_weight.finalization import (
    completion_fits,
    COMPLETION_SECONDS_CACHE_KEY,
    DIAGNOSTICS_FULL,
    DIAGNOSTICS_MINIMAL,
    DIAGNOSTICS_SUMMARY,
    WEIGHT_METRIC_HAMMING,
    _attach_low_weight_vector_report,
    _block_support_row_weights,
    _complete_rows_for_weights_with_report,
    _complete_rows_for_weights_with_report_cached,
    _completion_row_report,
    _fused_candidates_from_packed,
    _hamming_row_weights,
    _metric_row_weights,
    _resolve_completion_max_bytes,
    _retain_low_weight_class_candidates,
    _unique_ranked_rows_fused,
    _weight_counts_dict,
    qpcm_tripled_third_block_matches,
    resolve_diagnostics,
    resolve_weight_metric,
)
from ..low_weight.stern_ge_low_weight import (
    _merged_stern_params,
    _rigorous_native_controls,
    _stern_native_controls,
    apply_default_saturation,
    separate_stern_stores,
    stable_cw_implied,
    stern_search_cols,
    _stern_ge_lw_native_module,
    _stern_thread_budget,
    is_stern_ge_mode,
)
from ..matrix_io import _is_scipy_sparse, _validated_dense_binary_view, as_bin_matrix
from ..quantum import codeword_store as _codeword_store
from ..quantum.codeword_store import _save_canonical_low_weight_codewords, merge_low_weight_codeword_rows
from ..runtime.matrix_runtime_io import matrix_binary_blob, pack_bin_matrix_words_sparse
from ..runtime import runtime_paths as _runtime_paths
from ..runtime.runtime_paths import scratch_dir
from . import native_runtime
from .binary_code_helpers import (
    dedup_binary_rows,
    exact_enumeration_memory_budget_bytes,
    has_novel_nonzero_rows,
    stable_unique_packed_rows,
)
from .completion import BLOCK_SUPPORT_COMPLETE_SCOPE, CERTIFIED_ON_TRIPLED_LIFT, _safe_payload_value
from .desauto import _build_automorphisms_argv
from .native_runtime import _effective_threads_for_parallel_jobs, _stamp_thread_telemetry
from .plan import function_defaults
from .preparation import _sparse_packed_rref
from .search_options import (
    _DESAUTO_COMPLETION_ROW_OVERHEAD_BYTES,
    _RANDOM_GE_LW_MODES,
    KERNEL_TUNING_DEFAULTS,
    LOW_WEIGHT_TUNING_KEYS,
    _annotate_low_weight_payload,
    _attach_low_weight_budget,
    _expand_kernel_tuning,
    _native_low_weight_mode,
    _non_default_option_names,
    _reject_incompatible_method_options,
    _resolve_low_weight_budget,
    _resolve_native_search_memory_budget,
    _stern_enumeration_rank_limit,
    _validate_low_weight_public_scalars,
    _validate_method_param_channels,
    _validate_public_low_weight_mode,
    _weight_classes_from_counts,
)


# The store lane's flags that may be held as 0/1 integers, with their defaults: resolved to booleans before the shared
# option builder, which accepts booleans only.
_STORE_BOOL_PARAMS = {
    "pruneByBest": True,
    "adaptiveWindow": False,
    "stableCw": False,
    "rankAwareExit": False,
    "includeBasisRows": True,
    "windowedHits": True,
}


def _binary_rows_view_or_owned(rows: object) -> np.ndarray:
    """Reuse canonical retained rows; otherwise return one owned normalization."""
    if (
        isinstance(rows, np.ndarray)
        and rows.ndim == 2
        and rows.dtype == np.int8
        and (rows.size == 0 or (int(rows.min()) >= 0 and int(rows.max()) <= 1))
    ):
        return rows
    return as_bin_matrix(rows)


def _dedup_binary_matrix_rows(rows: object) -> tuple[np.ndarray, int]:
    """Return binary rows with duplicate rows removed while preserving order.

    Thin adapter over the canonical exact-bytes deduplicator
    `binary_code_helpers.dedup_binary_rows` (`drop_zero=False` keeps
    all-zero rows); the duplicate count is the row-count delta.
    """
    arr = _binary_rows_view_or_owned(rows)
    deduped = dedup_binary_rows(arr, drop_zero=False)
    return deduped, int(arr.shape[0]) - int(deduped.shape[0])


def _dedup_low_weight_payload_rows(
    payload: dict[str, object],
    vectors: object,
    *,
    tb: int,
) -> tuple[dict[str, object], np.ndarray | PackedRows]:
    """Deduplicate low-weight rows and keep row-count metadata synchronized."""
    hamming_precomputed: np.ndarray | None = None
    if isinstance(vectors, PackedRows):
        vectors_out, duplicate_count, hamming_precomputed = stable_unique_packed_rows(vectors)
    else:
        vectors_out, duplicate_count = _dedup_binary_matrix_rows(vectors)
    return _report_low_weight_payload_rows(
        payload,
        vectors_out,
        tb=int(tb),
        duplicate_count=duplicate_count,
        hamming_row_weights=hamming_precomputed,
    )


def _report_low_weight_payload_rows(
    payload: dict[str, object],
    vectors_out: np.ndarray | PackedRows,
    *,
    tb: int,
    duplicate_count: int = 0,
    tripled_rows: bool = False,
    hamming_row_weights: np.ndarray | None = None,
) -> tuple[dict[str, object], np.ndarray | PackedRows]:
    """Synchronize row statistics for one already-distinct retained buffer.

    `tripled_rows` marks `[X|Z|X+Z]` rows, whose Pauli support is half
    their Hamming weight.
    """
    payload_out = dict(payload)
    resolved_metric = resolve_weight_metric(None, int(tb))
    payload_out.setdefault("requested_weight_metric", "auto")
    payload_out.setdefault("resolved_weight_metric", str(resolved_metric))
    payload_out.setdefault("headline_weight_metric", str(resolved_metric))
    payload_out["rows_v"] = int(vectors_out.shape[0])
    payload_out["cols"] = int(vectors_out.shape[1]) if vectors_out.ndim == 2 else 0
    if hamming_row_weights is None:
        hamming_row_weights = _hamming_row_weights(vectors_out)
    if tripled_rows and int(tb) == 3:
        tb_row_weights = hamming_row_weights // 2
    elif int(tb) > 1:
        tb_row_weights = _block_support_row_weights(vectors_out, int(tb))
    else:
        tb_row_weights = hamming_row_weights
    hamming_weight_counts = _weight_counts_dict(hamming_row_weights)
    tb_weight_counts = _weight_counts_dict(tb_row_weights)
    use_block_support = int(tb) > 1 and str(payload_out.get("headline_weight_metric", "hamming")) == "block-support"
    weight_counts = tb_weight_counts if use_block_support else hamming_weight_counts
    row_weights = tb_row_weights if use_block_support else hamming_row_weights
    payload_out["min_weight"] = int(row_weights.min()) if row_weights.size else 0
    payload_out["max_weight"] = int(row_weights.max()) if row_weights.size else 0
    payload_out["weight_counts"] = dict(weight_counts)
    payload_out["weight_count_metric"] = "block-support" if use_block_support else "hamming"
    payload_out["weight_classes_found"] = _weight_classes_from_counts(weight_counts)
    payload_out["tb_weight_counts"] = dict(tb_weight_counts)
    payload_out["tb_weight_count_metric"] = "block-support" if int(tb) > 1 else "hamming"
    payload_out["tb_weight_classes_found"] = _weight_classes_from_counts(tb_weight_counts)
    if use_block_support:
        payload_out["hamming_min_weight"] = int(hamming_row_weights.min()) if hamming_row_weights.size else 0
        payload_out["hamming_max_weight"] = int(hamming_row_weights.max()) if hamming_row_weights.size else 0
        payload_out["hamming_weight_counts"] = dict(hamming_weight_counts)
    _attach_low_weight_vector_report(
        payload_out,
        vectors_out,
        row_weight_counts=hamming_weight_counts,
        _canonical_binary_int8=True,
    )
    if duplicate_count:
        payload_out["duplicate_rows_removed"] = int(
            duplicate_count + int(payload_out.get("duplicate_rows_removed", 0) or 0)
        )
    return payload_out, vectors_out


def _prepare_desauto_invariant_feed(
    matrix: np.ndarray,
    payload: dict[str, object],
    vectors: np.ndarray | PackedRows,
    *,
    tb: int,
    memory_budget_mb: int,
    block_constraint_applied: bool,
    input_basis: np.ndarray | None = None,
) -> tuple[dict[str, object], np.ndarray | PackedRows]:
    """Prepare codeword rows whose set action is valid for Leon/desauto.

    The rows accepted by Leon's code-automorphism interface must themselves be
    invariant under every candidate column permutation. A union of complete
    raw-Hamming classes has that property; spanning the input code is
    insufficient, and at `tb=2` a completed block-support class is not generally a
    completed Hamming class.

    This helper handles *codeword rows only*.  Native `B` rows are auxiliary
    qubit-label constraints and are appended later; they stay outside the
    class certificate.  At `tb=2` every represented Hamming class is
    completed from the source basis under bounded cost;
    sampled rows from any class that could not be completed are removed before
    the backend runs.  At certified `tb=3`, block-support completion may be
    reused only after mechanically checking every prepared row satisfies
    `[X | Z | X+Z]` and `wt_H = 2 wt_P`.
    """
    checks = as_bin_matrix(matrix)
    basis = gf2_rref_rows(checks) if input_basis is None else np.asarray(input_basis, dtype=np.int8)
    valid_rows = vectors if isinstance(vectors, PackedRows) else np.asarray(vectors, dtype=np.int8)
    if valid_rows.ndim != 2 or int(valid_rows.shape[1]) != int(checks.shape[1]):
        raise ValueError(
            "generated Desauto invariant rows must have the same column count "
            f"as the original code ({valid_rows.shape} vs {checks.shape[1]} columns)"
        )

    report = dict(payload)
    report["desauto_invariant_codeword_rows_input"] = int(valid_rows.shape[0])
    report["desauto_auxiliary_b_rows"] = (
        int(checks.shape[1]) // int(tb)
        if int(tb) > 1 and block_constraint_applied and int(checks.shape[1]) % int(tb) == 0
        else 0
    )
    report["desauto_auxiliary_rows_excluded_from_class_certificate"] = True
    upstream_complete = bool(
        report.get("completion_exact") is True
        and ("completion_truncated" not in report or report.get("completion_truncated") is False)
    )
    invariant_scope = "supplied_or_sampled_rows"
    invariant_complete = False
    invariant_metric = "hamming"

    # Complete Pauli-weight (block-support) classes: certified on the rows' tripled lift
    # (`certification_first.lifted_certification_attempt`), labelled so by their producer or store, or completed
    # exactly by the search itself (an enumerated rowspace), whose classes at tb=2 are block-support classes.
    scope_claim = report.get("desauto_invariant_rows_scope")
    block_support_complete = (
        report.get(CERTIFIED_ON_TRIPLED_LIFT) is True
        or (scope_claim == BLOCK_SUPPORT_COMPLETE_SCOPE and report.get("desauto_invariant_metric") == "block-support")
        or (scope_claim is None and report.get("resolved_weight_metric") == "block-support")
    )
    if int(tb) == 2 and block_constraint_applied and upstream_complete and block_support_complete:
        # They are invariant under every map that keeps the code and the qubit
        # blocks, which the B rows hold Leon to, so they are its feed as they
        # are: no Hamming-class closure, whose bounds would drop every class
        # above them. The finalizer proves the classes (the lift's
        # certificate, the code's block-support histogram or the count).
        invariant_complete = True
        invariant_scope = BLOCK_SUPPORT_COMPLETE_SCOPE
        invariant_metric = "block-support"
        report["desauto_hamming_completion_attempted"] = False
    elif int(tb) == 2:
        hamming_weights = (
            _hamming_row_weights(valid_rows) if int(valid_rows.shape[0]) else np.asarray([], dtype=np.int64)
        )
        target_weights = {int(weight) for weight in np.unique(hamming_weights).tolist() if int(weight) > 0}
        try:
            # The shared threshold controls low-weight generation. It must not
            # disable the distinct Hamming-class closure required before an
            # exact tb=2 backend. An explicit method parameter can still tune
            # or disable that feed closure.
            shared_generation_limit = report.get("completion_rank_limit_source") == "shared-max-exhaustive-rows"
            configured_rank_raw = (
                PYTHON_COMPLETION_MAX_RANK
                if shared_generation_limit
                else report.get(
                    "completion_rank_limit",
                    PYTHON_COMPLETION_MAX_RANK,
                )
            )
            configured_rank_limit = int(
                PYTHON_COMPLETION_MAX_RANK if configured_rank_raw is None else configured_rank_raw
            )
        except (TypeError, ValueError):
            configured_rank_limit = PYTHON_COMPLETION_MAX_RANK
        try:
            configured_combination_limit = int(report.get("completion_combination_limit", 0) or 0)
        except (TypeError, ValueError):
            configured_combination_limit = 0
        rank = int(basis.shape[0])
        cols = int(checks.shape[1])
        default_cap_mb = exact_enumeration_memory_budget_bytes(0) >> 20
        budget_mb = (
            default_cap_mb
            if int(memory_budget_mb) <= 0
            else min(
                default_cap_mb,
                max(1, int(memory_budget_mb) // 4),
            )
        )
        memory_candidate_cap = max(
            1,
            (int(budget_mb) * 1024 * 1024) // max(1, cols + _DESAUTO_COMPLETION_ROW_OVERHEAD_BYTES),
        )
        combination_limit = (
            min(max(0, int(configured_combination_limit)), int(memory_candidate_cap))
            if int(configured_combination_limit) > 0
            else 0
        )
        effective_rank_limit = max(0, int(configured_rank_limit))
        memory_preflight_ok = rank < 63 and completion_fits(rank, cols, int(budget_mb) << 20)
        if rank <= effective_rank_limit and not memory_preflight_ok:
            # Fall back to the bounded pivot-combination route (skipped when combination_limit is 0).
            effective_rank_limit = max(0, rank - 1)

        completion_rows, completion_report = _complete_rows_for_weights_with_report(
            basis,
            target_weights,
            rank_limit=int(effective_rank_limit),
            combination_limit=max(0, int(combination_limit)),
            max_bytes=int(budget_mb) * (1 << 20),
            weight_metric="hamming",
            tb=1,
        )
        attempted = {int(weight) for weight in completion_report.get("completion_attempted_weight_classes", [])}
        skipped = {int(weight) for weight in completion_report.get("completion_skipped_weight_classes", [])}
        # Some disabled/guarded helper exits report no attempted classes but
        # leave the skipped list empty.  For feed preparation, every requested
        # class not affirmatively completed is skipped and its sampled rows
        # must be removed.
        skipped.update(target_weights - attempted)
        # The zero word is its own complete invariant class.  Every positive
        # sampled class is replaced by the helper's completed class; skipped
        # samples are excluded from Leon's input.
        zero_rows = valid_rows[hamming_weights == 0]
        if isinstance(zero_rows, PackedRows):
            zero_rows = zero_rows.dense()
        completed_matrix = (
            np.asarray(completion_rows, dtype=np.int8).reshape((-1, cols))
            if completion_rows
            else np.zeros((0, cols), dtype=np.int8)
        )
        prepared = (
            np.vstack([zero_rows, completed_matrix]).astype(np.int8, copy=False)
            if int(zero_rows.shape[0]) or int(completed_matrix.shape[0])
            else np.zeros((0, cols), dtype=np.int8)
        )
        dropped_sampled = int(np.count_nonzero(np.isin(hamming_weights, sorted(skipped)))) if skipped else 0
        prepared_classes_exact = bool(attempted) or int(basis.shape[0]) == 0
        all_sampled_classes_exact = bool(
            target_weights == attempted and not skipped and (bool(target_weights) or int(basis.shape[0]) == 0)
        )
        report.update(
            {
                "desauto_hamming_completion_attempted": bool(target_weights),
                # Exactness applies to the rows that will reach
                # Desauto.  Unaffordable sampled classes have been removed;
                # disclose separately whether every original sample class was
                # retained after completion.
                "desauto_hamming_completion_exact": bool(prepared_classes_exact),
                "desauto_hamming_completion_all_sampled_classes_exact": bool(all_sampled_classes_exact),
                "desauto_hamming_completion_rank": int(rank),
                "desauto_hamming_completion_rank_limit": int(effective_rank_limit),
                "desauto_hamming_completion_configured_rank_limit": int(configured_rank_limit),
                "desauto_hamming_completion_combination_limit": int(combination_limit),
                "desauto_hamming_completion_configured_combination_limit": int(configured_combination_limit),
                "desauto_hamming_completion_memory_candidate_cap": int(memory_candidate_cap),
                "desauto_hamming_completion_candidate_space": int(
                    completion_report.get("completion_candidate_space", 0) or 0
                ),
                "desauto_hamming_completion_mode": str(completion_report.get("completion_mode", "none")),
                "desauto_hamming_completion_target_classes": sorted(target_weights),
                "desauto_hamming_completion_completed_classes": sorted(attempted),
                "desauto_hamming_completion_skipped_classes": sorted(skipped),
                "desauto_hamming_completion_sampled_rows_dropped": int(dropped_sampled),
                "desauto_hamming_completion_memory_cap_mb": int(budget_mb),
                "desauto_hamming_completion_memory_budget_bytes": int(
                    completion_report.get("completion_memory_budget_bytes", 0) or 0
                ),
                "desauto_hamming_completion_memory_budget_source": str(
                    completion_report.get("completion_memory_budget_source", "explicit-max-bytes")
                    or "explicit-max-bytes"
                ),
                "desauto_hamming_completion_memory_budget_defaulted": bool(
                    completion_report.get("completion_memory_budget_defaulted", False)
                ),
                "desauto_hamming_completion_peak_bytes_estimate": int(
                    completion_report.get("completion_peak_bytes_estimate", 0) or 0
                ),
                "desauto_hamming_completion_memory_limited": bool(
                    completion_report.get("completion_memory_limited", False)
                ),
                "desauto_hamming_completion_memory_preflight_ok": bool(memory_preflight_ok),
            }
        )
        invariant_complete = bool(prepared_classes_exact)
        if invariant_complete:
            invariant_scope = "completed_hamming_weight_classes"
        retained_positive = bool(target_weights) and bool(np.any(prepared != 0))
        if int(basis.shape[0]) > 0 and not retained_positive and target_weights:
            # No sampled class fits the completion bounds. An empty feed would
            # send Desauto down its fallback-basis path, so the sampled rows
            # stay as an uncertified feed: the group found is then a subgroup.
            report["desauto_hamming_completion_sampled_rows_kept_uncertified"] = True
            report["desauto_hamming_completion_sampled_rows_dropped"] = 0
            invariant_complete = False
        else:
            valid_rows = prepared
        if int(basis.shape[0]) > 0 and not (
            bool(np.any(valid_rows.words != 0)) if isinstance(valid_rows, PackedRows) else bool(np.any(valid_rows != 0))
        ):
            raise RuntimeError(
                "tb=2 Desauto feed preparation has no positive codeword row; exact-backend dispatch was "
                "refused because an empty external feed would trigger the native fallback-basis path"
            )
        del completion_rows, completion_report, completed_matrix, zero_rows
    elif int(tb) == 3:
        # The rows are members of the input rowspace, so a tripled input makes
        # every row [X|Z|X+Z] with Hamming weight twice its Pauli support.
        tripled_matches = qpcm_tripled_third_block_matches(basis)
        weights_equivalent = tripled_matches
        tripled_certified = bool(tripled_matches)
        report["tripled_rows_checked"] = int(valid_rows.shape[0])
        report["tripled_rows_certified"] = bool(tripled_certified)
        report["tripled_third_block_matches"] = bool(tripled_matches)
        report["tripled_hamming_equals_twice_pauli"] = bool(weights_equivalent)
        report["tripled_completion_reused_for_hamming"] = bool(upstream_complete and tripled_certified)
        invariant_complete = bool(
            upstream_complete and tripled_certified and (int(valid_rows.shape[0]) > 0 or int(basis.shape[0]) == 0)
        )
        if invariant_complete:
            invariant_scope = "completed_hamming_weight_classes_via_tripled_equivalence"
    else:
        invariant_complete = bool(upstream_complete and (int(valid_rows.shape[0]) > 0 or int(basis.shape[0]) == 0))
        if invariant_complete:
            invariant_scope = "completed_hamming_weight_classes"

    # The span is published once, by the invariant finalizer.
    report, prepared_rows = _report_low_weight_payload_rows(
        report,
        valid_rows,
        tb=int(tb),
        tripled_rows=int(tb) == 3 and bool(report.get("tripled_rows_certified")),
    )
    report["desauto_invariant_metric"] = invariant_metric
    report["desauto_invariant_rows_complete"] = bool(invariant_complete)
    report["desauto_invariant_rows_scope"] = str(invariant_scope)
    report["desauto_invariant_codeword_rows_prepared"] = int(prepared_rows.shape[0])
    return report, prepared_rows


def _prepare_direct_tb2_desauto_feed(
    matrix: np.ndarray,
    payload: dict[str, object],
    vectors: np.ndarray,
    *,
    memory_budget_mb: int,
    block_constraint_applied: bool,
    input_basis: np.ndarray | None = None,
    input_pivots: Sequence[int] | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    """Separate direct codewords from explicitly supplied auxiliary structure.

    Public `vectors=` can carry both low-weight codewords and
    deliberate non-codeword constraints (such as per-qubit `[I|I]` block
    rows).  Only the former can be Hamming-class completed.  The
    latter remain in the exact stabilizer input, but force the full-code
    certificate off and stay labeled as non-codeword rows.
    """
    checks = as_bin_matrix(matrix)
    basis = gf2_rref_rows(checks) if input_basis is None else np.asarray(input_basis, dtype=np.int8)
    pivots = gf2_rref_pivots(basis) if input_pivots is None else np.asarray(tuple(input_pivots), dtype=np.int64)
    arr, duplicate_count = _dedup_binary_matrix_rows(vectors)
    nonzero = np.any(arr != 0, axis=1)
    membership = gf2_rowspace_membership_mask(basis, pivots, arr) if int(arr.shape[0]) else np.zeros((0,), dtype=bool)
    codeword_mask = ~nonzero | membership
    codeword_rows = arr[codeword_mask].astype(np.int8, copy=True)
    auxiliary_rows = arr[nonzero & ~membership].astype(np.int8, copy=True)
    del arr, nonzero, membership, codeword_mask

    has_positive_codeword = bool(int(codeword_rows.shape[0]) and np.any(codeword_rows != 0))
    if has_positive_codeword or int(basis.shape[0]) == 0:
        report, prepared_codewords = _prepare_desauto_invariant_feed(
            checks,
            payload,
            codeword_rows,
            tb=2,
            memory_budget_mb=int(memory_budget_mb),
            block_constraint_applied=bool(block_constraint_applied),
            input_basis=basis,
        )
    else:
        report = dict(payload)
        prepared_codewords = np.zeros((0, int(checks.shape[1])), dtype=np.int8)
        report["desauto_invariant_metric"] = "hamming"
        report["desauto_invariant_rows_complete"] = False
        report["desauto_invariant_rows_span_input_rank"] = False
        report["desauto_invariant_rows_scope"] = "supplied_or_sampled_rows"
        report["desauto_invariant_codeword_rows_input"] = int(codeword_rows.shape[0])
        report["desauto_invariant_codeword_rows_prepared"] = 0

    if int(auxiliary_rows.shape[0]):
        combined = (
            np.vstack([prepared_codewords, auxiliary_rows]).astype(np.int8, copy=False)
            if int(prepared_codewords.shape[0])
            else auxiliary_rows
        )
        report, combined = _report_low_weight_payload_rows(
            report,
            combined,
            tb=2,
            duplicate_count=int(duplicate_count),
        )
        report["desauto_external_auxiliary_rows"] = int(auxiliary_rows.shape[0])
        report["desauto_external_auxiliary_rows_scope"] = "supplied-invariant-structure"
        report["desauto_auxiliary_rows_excluded_from_class_certificate"] = True
        report["desauto_invariant_codeword_rows_outside_original_rowspace"] = 0
        report["desauto_invariant_codeword_rows_all_in_original_rowspace"] = True
        report["desauto_invariant_codeword_rows_prepared"] = int(prepared_codewords.shape[0])
        report["desauto_invariant_rows_complete"] = False
        report["desauto_invariant_metric"] = "hamming"
        report["desauto_invariant_rows_scope"] = "supplied_or_sampled_rows"
        return report, combined

    if int(basis.shape[0]) > 0 and not np.any(prepared_codewords != 0):
        raise RuntimeError(
            "tb=2 Desauto feed preparation could not retain any completed "
            "positive Hamming class within the configured rank, combination, "
            "and memory bounds; exact-backend dispatch was refused because an "
            "empty external feed would trigger the native fallback-basis path"
        )
    return report, prepared_codewords


def _attach_resolved_headline_weight_metric(payload: dict[str, object], *, tb: int) -> None:
    """Set the public headline metric before payload row statistics are derived."""
    if "resolved_weight_metric" in payload:
        resolved_metric = str(payload["resolved_weight_metric"])
        payload.setdefault("requested_weight_metric", resolved_metric)
        payload.setdefault("headline_weight_metric", resolved_metric)
        return
    resolved_metric = resolve_weight_metric(None, int(tb))
    payload["requested_weight_metric"] = "auto"
    payload["resolved_weight_metric"] = str(resolved_metric)
    payload["headline_weight_metric"] = str(resolved_metric)


def _apply_low_weight_class_retention_to_payload_rows(
    payload: dict[str, object],
    vectors: np.ndarray | PackedRows,
    *,
    low_weight_class_count: int,
    max_vectors: int,
    tb: int,
    completion_basis: np.ndarray | None = None,
    completion_rank: int = 0,
    completion_combination_limit: int | None = 0,
    completion_max_bytes: int | None = None,
    diagnostics: str = DIAGNOSTICS_SUMMARY,
) -> tuple[dict[str, object], np.ndarray | PackedRows]:
    """Apply class-atomic retention to native low-weight rows after transport.

    `diagnostics` selects how much of the finalized result is published; it
    changes no row, no retention decision and no certificate. `minimal` skips
    the auxiliary reductions and withholds their views, and `full` republishes
    every auxiliary view from the rows this call returns, replacing the native
    summarizer's echo of its pre-retention row set.
    """
    level = resolve_diagnostics(diagnostics)
    completion_owned = completion_basis is not None and int(completion_rank) > 0
    completion_memory_policy = _resolve_completion_max_bytes(completion_max_bytes) if completion_owned else None
    cols = int(vectors.shape[1]) if vectors.ndim == 2 else int(payload.get("cols", 0) or 0)
    arr = vectors if isinstance(vectors, PackedRows) else _binary_rows_view_or_owned(vectors)
    try:
        input_rank = int(payload.get("input_rank", payload.get("rows_basis", 0)) or 0)
    except (TypeError, ValueError):
        input_rank = 0
    completion_cache: dict[object, object] = {}
    kept_rows, report = _retain_low_weight_class_candidates(
        arr,
        class_count=max(0, int(low_weight_class_count)),
        input_rank=input_rank,
        cols=cols,
        basis=completion_basis,
        completion_rank=int(completion_rank),
        completion_combination_limit=completion_combination_limit,
        completion_cache=completion_cache,
        completion_max_bytes=completion_max_bytes,
        tb=int(tb),
    )

    completion_rows: list[np.ndarray] = []
    completion_meta: dict[str, object] | None = None
    completion_report: dict[str, object] | None = None
    completion_attempted = False
    if completion_basis is not None and int(completion_rank) > 0 and int(kept_rows.shape[0]) > 0:
        resolved_metric = resolve_weight_metric(None, int(tb))
        kept_weights = _metric_row_weights(kept_rows, weight_metric=resolved_metric, tb=int(tb))
        discovered = {int(weight) for weight in np.unique(kept_weights) if int(weight) > 0}
        del kept_weights
        completion_attempted = bool(discovered)
        completion_rows, completion_meta = _complete_rows_for_weights_with_report_cached(
            completion_cache,
            completion_basis,
            discovered,
            rank_limit=int(completion_rank),
            combination_limit=completion_combination_limit,
            max_bytes=completion_max_bytes,
            weight_metric=resolved_metric,
            tb=int(tb),
        )
        completion_report = _completion_row_report(kept_rows, completion_rows, cols=cols)
    # Both the retention decision and the completion pass enumerate through the
    # same memo cache, so its accumulated timer records
    # this route's completion cost.
    completion_seconds = max(0.0, float(completion_cache.get(COMPLETION_SECONDS_CACHE_KEY, 0.0)))
    completion_cache.clear()

    completed_rows_count = len(completion_rows)
    if completion_rows:
        completion_block = np.asarray(completion_rows, dtype=np.int8)
        if isinstance(kept_rows, PackedRows):
            kept_rows = PackedRows.concat([kept_rows, PackedRows.from_dense(completion_block)], cols)
        else:
            kept_rows = np.vstack((kept_rows, completion_block))
        del completion_block
        completion_rows.clear()
    del arr
    if not isinstance(kept_rows, PackedRows):
        kept_rows = PackedRows.from_dense(np.asarray(kept_rows, dtype=np.int8).reshape(-1, cols).view(np.uint8))
    fused = _fused_candidates_from_packed(kept_rows, weight_metric=WEIGHT_METRIC_HAMMING, tb=1)
    vectors_out, _hamming, _metric, duplicate_rows = _unique_ranked_rows_fused(fused, cols)
    del fused, kept_rows

    payload_out = dict(payload)
    payload_out["rows_v"] = int(vectors_out.shape[0])
    payload_out["cols"] = int(cols)
    payload_out["completion_seconds"] = (
        max(0.0, float(payload_out.get("completion_seconds", 0.0) or 0.0)) + completion_seconds
    )
    payload_out["low_weight_class_count"] = max(0, int(low_weight_class_count))
    payload_out["discarded_non_retained_weight_rows"] = int(report["discarded_non_retained_weight_rows"])
    payload_out["retained_weight_classes"] = list(report["retained_weight_classes"])
    payload_out["completed_lowest_class_spans_input_rank"] = bool(report["completed_lowest_class_spans_input_rank"])
    payload_out["lowest_class_span_rank"] = int(report["lowest_class_span_rank"])
    payload_out["stable_rank_support_applied"] = bool(report["stable_rank_support_applied"])
    payload_out["rank_supporting_weight_classes"] = list(report["rank_supporting_weight_classes"])
    payload_out["rank_support_span_rank"] = int(report["rank_support_span_rank"])
    payload_out["accepted_rows_before_class_filter"] = int(report["accepted_rows_before_class_filter"])
    payload_out["accepted_rows_after_class_filter"] = int(report["accepted_rows_after_class_filter"])
    payload_out["accepted_rows_before_completion"] = int(report["accepted_rows_after_class_filter"])
    payload_out["max_vectors_class_cap_bypassed"] = bool(
        int(max_vectors) > 0 and int(vectors_out.shape[0]) > int(max_vectors)
    )
    if completion_memory_policy is not None:
        resolved_bytes, resolved_source, resolved_defaulted = completion_memory_policy
        payload_out["completion_memory_budget_bytes"] = int(resolved_bytes)
        payload_out["completion_memory_budget_source"] = str(resolved_source)
        payload_out["completion_memory_budget_defaulted"] = bool(resolved_defaulted)
        payload_out["completion_memory_candidate_cap"] = 0
        payload_out["completion_peak_bytes_estimate"] = 0
        payload_out["completion_memory_limited"] = False
    if completion_meta is not None and completion_report is not None:
        payload_out.update(completion_report)
        payload_out["completed_rows"] = int(completed_rows_count)
        payload_out["completion_attempted"] = bool(completion_attempted)
        payload_out["completion_exact"] = bool(completion_attempted and completion_meta.get("completion_exact") is True)
        payload_out["completion_truncated"] = bool(completion_meta.get("completion_truncated", False))
        payload_out["completion_rank_limit"] = int(completion_rank)
        payload_out["completion_combination_limit"] = int(
            completion_meta.get("completion_combination_limit", completion_combination_limit or 0) or 0
        )
        payload_out["completion_candidate_space"] = int(completion_meta.get("completion_candidate_space", 0) or 0)
        payload_out["completion_mode"] = str(completion_meta.get("completion_mode", "none") or "none")
        attempted_classes = completion_meta.get("completion_attempted_weight_classes", [])
        skipped_classes = completion_meta.get("completion_skipped_weight_classes", [])
        payload_out["completion_attempted_weight_classes"] = (
            [int(weight) for weight in attempted_classes] if isinstance(attempted_classes, (list, tuple)) else []
        )
        payload_out["completion_skipped_weight_classes"] = (
            [int(weight) for weight in skipped_classes] if isinstance(skipped_classes, (list, tuple)) else []
        )
        payload_out["completion_memory_budget_bytes"] = int(
            completion_meta.get("completion_memory_budget_bytes", 0) or 0
        )
        payload_out["completion_memory_budget_source"] = str(
            completion_meta.get("completion_memory_budget_source", "default-safety-cap") or "default-safety-cap"
        )
        payload_out["completion_memory_budget_defaulted"] = bool(
            completion_meta.get("completion_memory_budget_defaulted", False)
        )
        payload_out["completion_memory_candidate_cap"] = int(
            completion_meta.get("completion_memory_candidate_cap", 0) or 0
        )
        payload_out["completion_peak_bytes_estimate"] = int(
            completion_meta.get("completion_peak_bytes_estimate", 0) or 0
        )
        payload_out["completion_memory_limited"] = bool(completion_meta.get("completion_memory_limited", False))
        payload_out["duplicate_rows"] = int(duplicate_rows)
    resolved_metric = resolve_weight_metric(None, int(tb))
    use_block_support = resolved_metric == "block-support"
    publish_auxiliary_views = level != DIAGNOSTICS_MINIMAL
    # The Hamming reduction is the headline one unless the metric is block
    # support; `minimal` pays it exactly in that case and declines it as an
    # auxiliary view otherwise.
    hamming_row_weights = (
        _hamming_row_weights(vectors_out)
        if publish_auxiliary_views or not use_block_support
        else np.asarray([], dtype=np.int64)
    )
    hamming_weight_counts = (
        _weight_counts_dict(hamming_row_weights) if publish_auxiliary_views or not use_block_support else {}
    )
    if int(tb) > 1 and (publish_auxiliary_views or use_block_support):
        tb_row_weights = _block_support_row_weights(vectors_out, int(tb))
        tb_weight_counts = _weight_counts_dict(tb_row_weights)
    else:
        tb_row_weights = hamming_row_weights
        tb_weight_counts = hamming_weight_counts
    weight_counts = tb_weight_counts if use_block_support else hamming_weight_counts
    row_weights = tb_row_weights if use_block_support else hamming_row_weights
    payload_out["min_weight"] = int(row_weights.min()) if row_weights.size else 0
    payload_out["max_weight"] = int(row_weights.max()) if row_weights.size else 0
    payload_out["weight_counts"] = dict(weight_counts)
    payload_out["weight_count_metric"] = str(resolved_metric)
    payload_out["weight_classes_found"] = _weight_classes_from_counts(weight_counts)
    if publish_auxiliary_views:
        payload_out["tb_weight_counts"] = dict(tb_weight_counts)
        payload_out["tb_weight_count_metric"] = "block-support" if int(tb) > 1 else "hamming"
        payload_out["tb_weight_classes_found"] = _weight_classes_from_counts(tb_weight_counts)
    payload_out["requested_weight_metric"] = "auto"
    payload_out["resolved_weight_metric"] = str(resolved_metric)
    payload_out["headline_weight_metric"] = str(resolved_metric)
    # `summary` republishes the Hamming view only when block-support is the headline,
    # leaving the native summarizer's echo in place otherwise. `full` republishes
    # every auxiliary view, so each published view describes the rows this call
    # returns. `minimal` publishes none of them, and must not substitute the
    # empty reduction it skipped for the view it is withholding.
    if publish_auxiliary_views and (use_block_support or level == DIAGNOSTICS_FULL):
        payload_out["hamming_min_weight"] = int(hamming_row_weights.min()) if hamming_row_weights.size else 0
        payload_out["hamming_max_weight"] = int(hamming_row_weights.max()) if hamming_row_weights.size else 0
        payload_out["hamming_weight_counts"] = dict(hamming_weight_counts)
    _attach_low_weight_vector_report(
        payload_out,
        vectors_out,
        candidate_rows=int(report["accepted_rows_before_class_filter"]),
        verified_rows=int(report["accepted_rows_before_class_filter"]),
        kept_rows_before_completion=int(report["accepted_rows_after_class_filter"]),
        row_weight_counts=hamming_weight_counts if publish_auxiliary_views else None,
        publish_weight_views=publish_auxiliary_views,
        _canonical_binary_int8=True,
    )
    return payload_out, vectors_out


def _metric_reretention_basis_for_payload(
    matrix: object,
    payload: dict[str, object],
    *,
    tb: int,
) -> np.ndarray | None:
    """Build a bounded basis for the tb=2 exact-backend Hamming closure.

    Native retention already uses the resolved search metric for every valid
    layout. The remaining tb=2 pass completes the retained Pauli-support prefix
    into the Hamming invariant
    required by the exact column-permutation backend.
    """
    if int(tb) != 2:
        return None
    try:
        rank_hint = int(payload.get("input_rank", payload.get("rows_basis", 0)) or 0)
    except (TypeError, ValueError):
        rank_hint = 0
    if rank_hint > PYTHON_COMPLETION_MAX_RANK:
        return None
    basis = gf2_rref_rows(as_bin_matrix(matrix))
    if int(basis.shape[0]) > PYTHON_COMPLETION_MAX_RANK:
        return None
    return basis


@dataclass(frozen=True, slots=True)
class _RandomGeCompletionRequest:
    """One resolved opt-in request for random-GE rowspace class completion."""

    enabled: bool
    rank_limit: int
    combination_limit: int


def _random_ge_completion_request(params: dict[str, Any] | None) -> _RandomGeCompletionRequest:
    """Read the opt-in completion knobs out of a random-GE parameter map.

    The two keys are Stern's, verbatim: `autkitCompleteRank` and
    `autkitCompleteCombinationLimit`. Only an explicit `autkitCompleteRank`
    turns the pass on, so the completion pass is opt-in.
    """
    if not params or "autkitCompleteRank" not in params:
        return _RandomGeCompletionRequest(enabled=False, rank_limit=0, combination_limit=0)
    try:
        rank_limit = int(_param_value(params, "autkitCompleteRank", 0) or 0)
    except (TypeError, ValueError):
        rank_limit = 0
    if rank_limit <= 0:
        # An explicit zero is the documented "off" spelling on the other routes.
        return _RandomGeCompletionRequest(enabled=False, rank_limit=0, combination_limit=0)
    return _RandomGeCompletionRequest(
        enabled=True,
        rank_limit=rank_limit,
        combination_limit=_completion_combination_limit(params),
    )


def _random_ge_completion_plan(
    matrix: object,
    payload: dict[str, object],
    *,
    request: _RandomGeCompletionRequest,
    native_lw_mode: str,
    input_basis: np.ndarray | None = None,
) -> tuple[np.ndarray | None, bool]:
    """Return `(basis, above_exhaustive_ceiling)` for an opt-in completion pass.

    Applies to the heuristic route only. Both exhaustive and heuristic kernels
    apply native class retention, so `heuristic_ge_backend` identifies which
    route ran; the exhaustive route already enumerated the rowspace and needs
    no completion basis.

    No basis is built unless the caller's rank limit or combination limit
    admits a candidate space. Whether a weight class fits is decided per class
    inside the shared completion helper.

    The second element records whether the input rank is above the caller's
    exhaustive-completion ceiling. Above it the only available strategy is
    pivot-subset enumeration under a combination limit, and the resulting claim
    is bounded (see `_apply_random_ge_completion_proof_gate`).
    """
    if not request.enabled:
        return None, False
    if str(native_lw_mode) != "random-ge":
        return None, False
    if str(payload.get("heuristic_ge_backend", "")).strip().lower() == "exhaustive":
        return None, False
    if not bool(payload.get("native_class_retention_applied", False)):
        # The search fell back to the input basis.
        return None, False
    basis = gf2_rref_rows(as_bin_matrix(matrix)) if input_basis is None else np.asarray(input_basis, dtype=np.int8)
    rank = int(basis.shape[0])
    if rank <= 0:
        return None, False
    above_ceiling = rank > int(request.rank_limit)
    if above_ceiling and int(request.combination_limit) <= 0:
        # Above the ceiling with no combination budget there is no strategy at
        # all, so build nothing.
        return None, True
    return basis, above_ceiling


def _apply_random_ge_completion_proof_gate(
    payload: dict[str, object],
    *,
    above_ceiling: bool,
) -> None:
    """Withhold the exactness claim above the exhaustive-completion ceiling.

    Below the ceiling the completion pass enumerates the rowspace, so the
    helper's exactness verdict stands. Above it the pass enumerates only
    bounded pivot subsets on heuristically discovered classes, so exactness is
    withheld and its downgrade reason is recorded.
    """
    if not above_ceiling:
        return
    payload["completion_exact"] = False
    payload["completion_exact_downgrade_reason"] = "random-ge-heuristic-above-completion-rank"


def _rowspace_offending_row_count(
    matrix: np.ndarray,
    rows: object,
    *,
    input_basis: np.ndarray | None = None,
    input_pivots: Sequence[int] | None = None,
) -> int:
    """Count nonzero rows that fall outside the GF(2) rowspace of `matrix`."""
    if isinstance(rows, PackedRows):
        nonzero_rows: np.ndarray | PackedRows = rows[rows.nonzero()]
    else:
        rows_bin = np.asarray(_validated_dense_binary_view(rows, label="codeword rows"), dtype=np.int8)
        nonzero = rows_bin.any(axis=1)
        nonzero_rows = rows_bin if bool(nonzero.all()) else rows_bin[nonzero]
    if not int(nonzero_rows.shape[0]):
        return 0
    basis = gf2_rref_rows(as_bin_matrix(matrix)) if input_basis is None else np.asarray(input_basis, dtype=np.int8)
    pivots = gf2_rref_pivots(basis) if input_pivots is None else np.asarray(tuple(input_pivots), dtype=np.int64)
    if isinstance(nonzero_rows, PackedRows):
        membership = gf2_packed_rowspace_membership_mask(
            pack_rows(np.asarray(basis, dtype=np.uint8)), pivots, nonzero_rows.words
        )
    else:
        membership = gf2_rowspace_membership_mask(basis, pivots, nonzero_rows)
    return int(np.count_nonzero(~membership))


def _partition_rows_by_original_rowspace(
    rows: np.ndarray,
    *,
    input_basis: np.ndarray,
    input_pivots: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Separate codeword rows from explicit auxiliary invariant structure."""
    rows_bin = np.asarray(_validated_dense_binary_view(rows, label="invariant rows"), dtype=np.int8)
    if not int(rows_bin.shape[0]):
        empty = np.zeros((0, int(rows_bin.shape[1])), dtype=np.int8)
        return empty, empty.copy()
    nonzero = rows_bin.any(axis=1)
    membership = np.ones(int(rows_bin.shape[0]), dtype=bool)
    if bool(nonzero.any()):
        all_nonzero = bool(nonzero.all())
        membership[nonzero] = gf2_rowspace_membership_mask(
            np.asarray(input_basis, dtype=np.int8),
            np.asarray(tuple(input_pivots), dtype=np.int64),
            rows_bin if all_nonzero else rows_bin[nonzero],
        )
    if bool(membership.all()):
        return rows_bin, rows_bin[:0]
    return rows_bin[membership], rows_bin[~membership]


def _codeword_store_stored_tb(meta: Mapping[str, object] | None) -> int:
    """Return the stored-row `tb`, falling back to the `tb` of the embedded search payload."""
    if meta:
        try:
            stored_tb = int(meta.get("tb", 0) or 0)
        except (TypeError, ValueError):
            stored_tb = 0
        if stored_tb > 0:
            return stored_tb
    payload = meta.get("payload") if meta else None
    if isinstance(payload, Mapping):
        try:
            return int(payload.get("tb", 0) or 0)
        except (TypeError, ValueError):
            return 0
    return 0


def _check_codeword_store_tb(
    meta: Mapping[str, object] | None,
    *,
    path: str | Path,
    tb: int,
    strict: bool = True,
) -> None:
    """Raise (or warn when not `strict`) on a recorded store/run `tb` mismatch."""
    stored_tb = _codeword_store_stored_tb(meta)
    if stored_tb <= 0 or stored_tb == int(tb):
        return
    message = (
        f"codeword store {str(path)!r} was written with tb={stored_tb}; "
        f"pass tb={stored_tb} instead of tb={int(tb)} so block-support "
        "weight metadata matches the rows"
    )
    if strict:
        raise ValueError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _load_codeword_store_for_matrix(
    path: str | Path,
    *,
    cols: int,
    matrix: np.ndarray | None = None,
    tb: int | None = None,
    validate: bool = True,
    validation: str = VALIDATION_CERTIFIED,
) -> tuple[dict[str, object], np.ndarray]:
    """Load a codeword store under the requested validation level.

    `certified` (the default, and the only level any certificate-bearing call
    reaches) re-derives every stored row against the caller's own GF(2)
    rowspace. `trusted-store` admits the rows on the store's own recorded
    identity -- producer stamp, version, shape, distinctness, and the
    per-weight distribution the writer recorded over these exact rows -- and
    refuses the load outright on any mismatch.
    """
    level = resolve_validation(validation)
    if isinstance(path, _codeword_store.LoadedCodewordStore):
        meta, vectors = copy.deepcopy(dict(path.meta)), np.asarray(path.rows, dtype=np.int8)
    else:
        meta, vectors = _codeword_store.load_low_weight_codewords(path)
    if int(vectors.shape[1]) != int(cols):
        raise ValueError(f"codeword store column mismatch: {vectors.shape[1]} stored vs {int(cols)} matrix columns")
    if tb is not None:
        _check_codeword_store_tb(meta, path=path, tb=int(tb), strict=bool(validate))
    if level == VALIDATION_TRUSTED_STORE:
        mismatches = _codeword_store.low_weight_store_identity_mismatches(meta, vectors)
        if mismatches:
            raise LowWeightValidationError(
                f"codeword store {str(path)!r} does not match its own recorded identity: " + "; ".join(mismatches),
                level=level,
                context="codeword store load",
            )
        return meta, vectors
    if validate and matrix is not None:
        offending = _rowspace_offending_row_count(matrix, vectors)
        if offending:
            raise ValueError(
                f"codeword store {str(path)!r} has {int(offending)} row(s) outside the "
                "GF(2) rowspace of the input matrix; it belongs to another code"
            )
    return meta, vectors


def _filter_codeword_store_classes(
    vectors: np.ndarray,
    *,
    class_count: int,
) -> tuple[np.ndarray, list[int] | None]:
    """Keep only the `class_count` lowest positive Hamming-weight classes.

    `class_count <= 0` returns the loaded rows as given and `None` for the
    retained-class list, signaling that no filter ran. For `class_count > 0` the selection is class-atomic: reusing
    the low-weight `_retained_low_weight_classes` helper, a positive weight
    class is retained in full or dropped in full, and weight-0 rows are always
    kept (mirroring the low-weight class filter).
    """
    if int(class_count) <= 0:
        return vectors, None
    arr = as_bin_matrix(vectors)
    weights = [int(weight) for weight in np.sum(arr, axis=1, dtype=np.int64).tolist()]
    retained = _retained_low_weight_classes(weights, int(class_count))
    if int(arr.shape[0]):
        keep_mask = np.asarray([weight == 0 or weight in retained for weight in weights], dtype=bool)
        arr = arr[keep_mask]
    return arr, [int(weight) for weight in sorted(retained)]


def _attach_codeword_input_payload(
    payload: dict[str, object],
    *,
    path: str | Path | None,
    meta: Mapping[str, object] | None,
    rows: int,
    duplicate_rows_removed: int = 0,
    rows_after_class_filter: int | None = None,
    retained_classes: list[int] | None = None,
) -> None:
    if path is None:
        return
    payload["codeword_input_path"] = str(path)
    payload["codeword_input_rows"] = int(rows)
    if meta:
        payload["codeword_input_storage"] = str(meta.get("storage", ""))
        payload["codeword_input_bytes"] = int(meta.get("bytes", 0) or 0)
        # Surface generating-run provenance for disclosure. Only an explicit
        # exact-completion certificate can prove a loaded invariant feed;
        # stability counters and stop reasons remain heuristic evidence.
        stored_payload = meta.get("payload")
        if isinstance(stored_payload, Mapping):
            provenance: dict[str, object] = {}
            if stored_payload.get("low_weight_stable_batches") is not None:
                provenance["low_weight_stable_batches"] = int(stored_payload.get("low_weight_stable_batches") or 0)
            stored_stop_reason = _safe_payload_value(stored_payload, "low_weight_stop_reason")
            if type(stored_stop_reason) is str:
                provenance["low_weight_stop_reason"] = stored_stop_reason
            # A store written by a run that hit its search cutoff holds a truncated
            # prefix of the frontier. That is the provenance fact a consumer
            # most needs, and the one a bare success label cannot express.
            stored_timeout_status = _safe_payload_value(stored_payload, "low_weight_timeout_status")
            if type(stored_timeout_status) is str:
                provenance["low_weight_timeout_status"] = stored_timeout_status
            # Only the NEGATIVE claim propagates: a loaded store is proved
            # complete only by `completion_exact` and the scoped desauto
            # evidence below.
            if stored_payload.get("low_weight_class_complete") is False:
                provenance["low_weight_class_complete"] = False
            if type(stored_payload.get("completion_exact")) is bool:
                provenance["completion_exact"] = stored_payload.get("completion_exact")
            for key in (
                "desauto_invariant_rows_complete",
                "desauto_invariant_rows_span_input_rank",
                "tripled_rows_certified",
                "tripled_hamming_equals_twice_pauli",
            ):
                if key in stored_payload and type(stored_payload.get(key)) is bool:
                    provenance[key] = stored_payload.get(key)
            for key in (
                "desauto_invariant_metric",
                "desauto_invariant_rows_scope",
            ):
                if stored_payload.get(key):
                    provenance[key] = str(stored_payload.get(key))
            stored_classes = stored_payload.get("retained_weight_classes")
            if isinstance(stored_classes, (list, tuple)) and stored_classes:
                provenance["retained_weight_classes"] = [int(weight) for weight in stored_classes]
            if stored_payload.get("low_weight_method"):
                provenance["low_weight_method"] = str(stored_payload.get("low_weight_method"))
            if provenance:
                payload["codeword_input_provenance"] = provenance
    if int(duplicate_rows_removed) > 0:
        payload["codeword_input_duplicate_rows_removed"] = int(duplicate_rows_removed)
    if retained_classes is not None:
        payload["codeword_input_retained_classes"] = [int(weight) for weight in retained_classes]
        payload["codeword_input_rows_after_class_filter"] = int(
            rows if rows_after_class_filter is None else rows_after_class_filter
        )


def _attach_codeword_output_payload(
    payload: dict[str, object],
    *,
    path: str | Path,
    meta: dict[str, object],
    rows: int,
    append: bool,
) -> None:
    payload["codeword_output_path"] = str(path)
    payload["codeword_output_rows"] = int(rows)
    payload["codeword_output_storage"] = str(meta.get("storage", ""))
    payload["codeword_output_bytes"] = int(meta.get("bytes", 0) or 0)
    payload["codeword_output_append"] = bool(append)
    payload["codeword_output_duplicate_rows_removed"] = int(meta.get("duplicate_rows_removed", 0) or 0)
    if append:
        payload["codeword_output_previous_rows"] = int(meta.get("previous_rows", 0) or 0)
        payload["codeword_output_appended_rows"] = int(meta.get("appended_rows", 0) or 0)


def _copy_codeword_output_payload_keys(
    payload: dict[str, object],
    lw_payload: dict[str, object],
) -> None:
    """Mirror the inner low-weight payload's `codeword_output_*` keys top level."""
    payload.update({key: value for key, value in lw_payload.items() if key.startswith("codeword_output_")})


def _copy_desauto_feed_evidence(
    payload: dict[str, object],
    low_weight_payload: dict[str, object],
) -> None:
    """Lift the prepared codeword-feed proof beside the final group result."""
    prefixes = (
        "desauto_hamming_completion_",
        "desauto_invariant_codeword_",
        "desauto_auxiliary_",
        "desauto_external_auxiliary_",
        "tripled_",
    )
    exact_keys = {
        "desauto_invariant_completeness_verification",
        "desauto_invariant_completeness_verified",
        "desauto_invariant_metric",
        "desauto_invariant_reason_not_complete",
        "desauto_invariant_rows_complete",
        "desauto_invariant_rows_source",
        "desauto_invariant_rows_scope",
        "desauto_invariant_rows_span_input_rank",
    }
    payload.update(
        {key: value for key, value in low_weight_payload.items() if key in exact_keys or key.startswith(prefixes)}
    )


_EXACT_STAGE_KEYS = frozenset(
    {
        "status",
        "order",
        "generator_count",
        "generators",
        "generator_capture_complete",
        "generators_preserve_original_code",
        "validated_result",
        "returned_generator_order_exact",
        "complete_code_automorphism_result",
        "full_code_automorphism_certified",
        "backend",
        "backend_method",
        "binding_transport",
        "method",
        "native_binary_path",
        "time_total_sec",
    }
)
# The exact stage owns its backend, generator and order fields; the feed
# evidence among the `desauto_` fields is carried by `_copy_desauto_feed_evidence`.
_EXACT_STAGE_PREFIXES = (
    "backend_result_",
    "block_augmentation_",
    "code_generators_",
    "desauto_",
    "order_",
    "time_desauto",
    "time_backend",
)


def merge_generation_payload(
    payload: dict[str, object], generation: dict[str, object], *, replace: bool = True
) -> None:
    """Carry a generation run's fields into the exact-stage payload that consumed its rows.

    The exact stage reruns the native engine on the generated rows as external
    vectors, so its own low-weight fields are empty. Every generation field
    replaces it except the group, the backend identity and the exact-stage
    timings; `time_total_sec` is set by the caller that owns the wall clock.
    `replace=False` only adds the fields `payload` does not have (for a
    payload from a different backend, such as a graph fallback).
    """
    for key, value in generation.items():
        if key in _EXACT_STAGE_KEYS or key.startswith(_EXACT_STAGE_PREFIXES):
            continue
        if replace or key not in payload:
            payload[key] = value


def _save_codeword_output_for_payload(
    payload: dict[str, object],
    vectors: np.ndarray | PackedRows,
    *,
    path: str | Path | None,
    storage: str,
    append: bool,
    tb: int,
    preserve_backend_feed: bool = False,
    original_matrix: np.ndarray | None = None,
    rows_verified: bool = False,
) -> tuple[dict[str, object], np.ndarray | PackedRows]:
    """Persist rows to a codeword store; with `original_matrix`, rows not
    already finalizer-verified (`rows_verified`) and the rows of an existing
    store being appended to are checked against its rowspace first. Packed
    rows are decoded once for the store writer.
    """
    if path is None:
        return payload, vectors
    if isinstance(vectors, PackedRows):
        vectors = vectors.dense()
    if original_matrix is not None:
        if not rows_verified:
            offending = _rowspace_offending_row_count(original_matrix, vectors)
            if offending:
                raise ValueError(
                    f"refusing to persist {int(offending)} codeword-output row(s) outside the original GF(2) rowspace"
                )
        path_obj = Path(path)
        if append and path_obj.exists():
            _previous_meta, previous_rows = _codeword_store.load_low_weight_codewords(path_obj)
            previous_offending = _rowspace_offending_row_count(original_matrix, previous_rows)
            del _previous_meta, previous_rows
            if previous_offending:
                raise ValueError(
                    f"refusing to append to a codeword store containing "
                    f"{int(previous_offending)} row(s) outside the original GF(2) rowspace"
                )
    store_metadata: dict[str, object] = {"tb": int(tb)}
    try:
        search_tb = int(payload.get("tb", 0) or 0)
    except (TypeError, ValueError):
        search_tb = 0
    if search_tb > 0 and search_tb != int(tb):
        store_metadata["search_tb"] = int(search_tb)
    if append:
        payload_for_store = {key: value for key, value in payload.items() if key != "generators"}
        meta, vectors_out = _codeword_store.append_low_weight_codewords(
            path,
            vectors,
            storage=storage,
            payload=payload_for_store,
            metadata=store_metadata,
        )
        persisted_payload = meta.get("payload")
        if isinstance(persisted_payload, dict) and not preserve_backend_feed:
            # The store writer owns merged-row exactness downgrades, including
            # css-split's nested prefix fields. Mirror that authoritative
            # payload back to the caller before recomputing row counters.
            payload = {**payload, **persisted_payload}
        if preserve_backend_feed:
            # Persistence is an output side effect, separate from the invariant
            # structure already prepared for this exact-backend invocation.
            # Feeding arbitrary pre-existing store rows back into Leon can turn a
            # complete Hamming class into a non-invariant partial union.
            payload_out, vectors_out = _dedup_low_weight_payload_rows(payload, vectors, tb=int(tb))
            payload_out["codeword_output_feed_preserved"] = True
            if isinstance(persisted_payload, dict):
                payload_out["codeword_output_completion_exact"] = persisted_payload.get("completion_exact") is True
                payload_out["codeword_output_invariant_rows_complete"] = (
                    persisted_payload.get("desauto_invariant_rows_complete") is True
                )
                payload_out["codeword_output_invariant_rows_scope"] = str(
                    persisted_payload.get("desauto_invariant_rows_scope", "") or ""
                )
        else:
            payload_out, vectors_out = _report_low_weight_payload_rows(payload, vectors_out, tb=int(tb))
    else:
        payload_out, vectors_out = _dedup_low_weight_payload_rows(payload, vectors, tb=int(tb))
        payload_for_store = {key: value for key, value in payload_out.items() if key != "generators"}
        meta = _save_canonical_low_weight_codewords(
            path,
            vectors_out.view(np.uint8),
            storage=storage,
            payload=payload_for_store,
            metadata={
                **store_metadata,
                "duplicate_rows_removed": int(payload_out.get("duplicate_rows_removed", 0) or 0),
            },
        )
    _attach_codeword_output_payload(
        payload_out,
        path=path,
        meta=meta,
        rows=int(meta.get("rows", vectors_out.shape[0]) or 0),
        append=append,
    )
    return payload_out, vectors_out


def _save_codeword_output_metadata_only(
    payload: dict[str, object],
    vectors: np.ndarray,
    *,
    path: str | Path | None,
    storage: str,
    append: bool,
) -> None:
    if path is None:
        return
    if append:
        payload_for_store = {key: value for key, value in payload.items() if key != "generators"}
        meta, saved_vectors = _codeword_store.append_low_weight_codewords(
            path,
            vectors,
            storage=storage,
            payload=payload_for_store,
        )
    else:
        saved_vectors, duplicate_count = _dedup_binary_matrix_rows(vectors)
        if duplicate_count:
            payload["duplicate_rows_removed"] = int(
                duplicate_count + int(payload.get("duplicate_rows_removed", 0) or 0)
            )
        payload_for_store = {key: value for key, value in payload.items() if key != "generators"}
        meta = _save_canonical_low_weight_codewords(
            path,
            saved_vectors.view(np.uint8),
            storage=storage,
            payload=payload_for_store,
            metadata={
                "duplicate_rows_removed": int(payload.get("duplicate_rows_removed", 0) or 0),
            },
        )
    _attach_codeword_output_payload(
        payload,
        path=path,
        meta=meta,
        rows=int(meta.get("rows", saved_vectors.shape[0]) or 0),
        append=append,
    )


def _finalize_generated_codeword_store(
    payload: dict[str, object],
    vectors: np.ndarray | PackedRows,
    *,
    tb: int,
    store_in: str | Path | None,
    codeword_input_meta: dict[str, object] | None,
    codeword_input_vectors: np.ndarray | None,
    codeword_input_rows_loaded: int | None = None,
    codeword_input_retained_classes: list[int] | None = None,
) -> tuple[dict[str, object], np.ndarray | PackedRows]:
    if isinstance(vectors, PackedRows) and codeword_input_vectors is not None:
        # Merging a loaded store is dense; packed rows otherwise pass through.
        vectors = vectors.dense()
    vectors_out = vectors if isinstance(vectors, PackedRows) else _binary_rows_view_or_owned(vectors)
    input_duplicate_rows_removed = 0
    if codeword_input_vectors is not None:
        # Exactness was earned for the run's own enumerated classes. Any novel
        # merged-in store row is either outside those classes or outside the
        # rowspace, so `completion_exact` over the merged set would be false.
        if payload.get("completion_exact") is True and has_novel_nonzero_rows(
            as_bin_matrix(codeword_input_vectors), vectors_out
        ):
            payload = dict(payload)
            payload["completion_exact"] = False
            payload["completion_exact_downgrade_reason"] = "codeword-input-rows-outside-completed-enumeration"
        vectors_out, input_duplicate_rows_removed = merge_low_weight_codeword_rows(
            codeword_input_vectors,
            vectors_out,
        )
    payload_out = dict(payload)
    filtered_input_rows = 0 if codeword_input_vectors is None else int(codeword_input_vectors.shape[0])
    _attach_codeword_input_payload(
        payload_out,
        path=store_in,
        meta=codeword_input_meta,
        rows=filtered_input_rows if codeword_input_rows_loaded is None else int(codeword_input_rows_loaded),
        duplicate_rows_removed=input_duplicate_rows_removed,
        rows_after_class_filter=filtered_input_rows,
        retained_classes=codeword_input_retained_classes,
    )
    # The typed transport stage persists the rows once its invariant
    # finalizer has accepted the complete returned row set.
    return _dedup_low_weight_payload_rows(
        payload_out,
        vectors_out,
        tb=int(tb),
    )


def _finalize_store_only_payload(
    payload: dict[str, object],
    *,
    output_path: Path,
    lw_mode_norm: str,
    native_lw_mode: str,
    low_weight_budget: dict[str, object],
) -> dict[str, object]:
    """Stamp public metadata for native store-only low-weight runs."""
    _binding_payload.require_ok_payload(payload, command="native low-weight codeword-store binding")
    payload["codeword_store_only"] = True
    payload["codeword_store_only_scope"] = "native-helper-frontier"
    payload.setdefault("codeword_output_path", str(output_path))
    payload.setdefault("codeword_output_rows", int(payload.get("rows_v", 0) or 0))
    payload.setdefault("codeword_output_storage", "packed")
    payload.setdefault("codeword_output_compression", "zip-stored")
    payload["codeword_output_append"] = False
    payload["codeword_output_native_direct"] = True
    _annotate_low_weight_payload(
        payload,
        requested_lw_mode=lw_mode_norm,
        native_lw_mode=native_lw_mode,
    )
    _attach_low_weight_budget(payload, budget=low_weight_budget)
    return payload


def _generate_low_weight_codeword_store_impl(
    matrix: np.ndarray,
    output_path: str | Path,
    *,
    tmp_dir: str | None = None,
    max_exhaustive_rows: int | None = None,
    max_vectors: int | None = None,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    low_weight_timeout_sec: float | None = None,
    threads: int = 0,
    tb: int = 1,
    seed: int = DEFAULT_SEED,
    low_weight_method: str = "random-ge",
    memory_budget_mb: int = 0,
    profile: bool = False,
    progress: bool | None = None,
    stern_params: dict[str, Any] | None = None,
    stern_seed_count: int | None = None,
    random_ge_params: dict[str, Any] | None = None,
    low_weight_class_count: int = 0,
    engine_options: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Stream the native low-weight frontier straight to a packed store.

    Reached through `find_low_weight_codewords(engine_options={"store_only": True})`.
    """
    tmp_dir = scratch_dir(tmp_dir)
    supplied_values = dict(locals())
    supplied_values = _expand_kernel_tuning(
        supplied_values, keys=LOW_WEIGHT_TUNING_KEYS, function="find_low_weight_codewords"
    )
    validated_values = _validate_low_weight_public_scalars(supplied_values)
    max_exhaustive_rows = validated_values["max_exhaustive_rows"]
    max_vectors = validated_values["max_vectors"]
    trials = validated_values["trials"]
    stab_trials = validated_values["stab_trials"]
    stab_target = validated_values["stab_target"]
    low_weight_timeout_sec = validated_values["low_weight_timeout_sec"]
    threads = validated_values["threads"]
    tb = validated_values["tb"]
    seed = validated_values["seed"]
    memory_budget_mb = validated_values["memory_budget_mb"]
    memory_guard_rows = validated_values["memory_guard_rows"]
    adaptive_weight_trials = validated_values["adaptive_weight_trials"]
    profile = validated_values["profile"]
    progress = validated_values["progress"]
    stern_seed_count = validated_values["stern_seed_count"]
    low_weight_class_count = validated_values["low_weight_class_count"]
    (
        native_memory_budget_mb,
        _native_memory_budget_bytes,
        _native_memory_budget_source,
        native_memory_budget_defaulted,
    ) = _resolve_native_search_memory_budget(memory_budget_mb)
    store_defaults = {
        **function_defaults(_generate_low_weight_codeword_store_impl, exclude="engine_options"),
        **{key: KERNEL_TUNING_DEFAULTS[key] for key in LOW_WEIGHT_TUNING_KEYS},
    }
    lw_mode_norm = normalize_low_weight_mode(low_weight_method)
    _validate_public_low_weight_mode(lw_mode_norm)
    canonical_stern, canonical_random_ge = _validate_method_param_channels(
        lw_mode_norm,
        stern_params=stern_params,
        random_ge_params=random_ge_params,
        tb=tb,
    )
    stern_params = canonical_stern
    random_ge_params = canonical_random_ge
    _reject_incompatible_method_options(
        lw_mode_norm,
        _non_default_option_names(supplied_values, store_defaults),
    )
    low_weight_budget, low_weight_explicit_keys = _resolve_low_weight_budget(
        max_exhaustive_rows=max_exhaustive_rows,
        max_vectors=max_vectors,
        trials=trials,
        stab_trials=stab_trials,
        stab_target=stab_target,
        low_weight_timeout_sec=low_weight_timeout_sec,
        adaptive_weight_trials=adaptive_weight_trials,
    )
    if lw_mode_norm in (BZ_LW_MODE, "count"):
        raise ValueError(
            f"store_only streams a search's native store; low_weight_method={lw_mode_norm!r} stores its rows "
            "after the certificate check, so omit store_only"
        )
    _runtime_paths.ensure_dir(tmp_dir)
    sparse_binary_lane = _is_scipy_sparse(matrix) and (
        lw_mode_norm in _RANDOM_GE_LW_MODES or is_stern_ge_mode(lw_mode_norm)
    )
    matrix_bin = (
        validate_sparse_tb_layout(matrix, tb)
        if sparse_binary_lane
        else validate_tb_layout(as_bin_matrix(matrix), tb).astype(np.int8, copy=False)
    )
    tb = int(tb)
    output = Path(output_path)
    max_exhaustive_rows_eff = int(low_weight_budget["max_exhaustive_rows"])
    max_vectors_eff = int(low_weight_budget["max_vectors"])
    trials_eff = int(low_weight_budget["trials"])
    trials_for_external_helper = trials_eff if "trials" in low_weight_explicit_keys and trials_eff > 0 else None
    stab_trials_eff = int(low_weight_budget["stab_trials"])
    stab_target_eff = int(low_weight_budget["stab_target"])
    from ..runtime.deadline import remaining_sec

    left_sec = remaining_sec()
    low_weight_timeout_sec_eff = float(low_weight_budget["low_weight_timeout_sec"])
    if left_sec is not None:
        bounded_left = max(1e-3, float(left_sec))
        low_weight_timeout_sec_eff = (
            bounded_left if low_weight_timeout_sec_eff <= 0.0 else min(low_weight_timeout_sec_eff, bounded_left)
        )
    adaptive_weight_trials_eff = bool(low_weight_budget["adaptive_weight_trials"])
    threads_eff = _effective_threads_for_parallel_jobs(int(threads), app_parallel_jobs=1)
    from .search_policy import refuse_stopless_sampler

    refuse_stopless_sampler(
        lw_mode_norm,
        stern_params if is_stern_ge_mode(lw_mode_norm) else random_ge_params,
        cutoff_sec=low_weight_timeout_sec_eff,
        trials=int(trials_for_external_helper or 0),
        stab_trials=stab_trials_eff,
        stab_target=stab_target_eff,
        fixed_duration=bool(validated_values.get("fixed_duration", False)),
        stern_seed_count=stern_seed_count,
        threads=int(threads_eff),
        low_weight_class_count=max(0, int(low_weight_class_count)),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    from .storage import staged_store_write

    def run_native_store(native_mode: str) -> dict[str, object]:
        """Run the native core in store mode with transport token `native_mode`."""
        native_argv = _build_automorphisms_argv(
            show_progress=progress,
            backend_effective="none",
            desauto_cmd=_binding_runtime.resolve_cmd_path("desauto"),
            desauto_base_size=0,
            timeout_sec=0.0,
            tmp_dir=tmp_dir,
            seed=int(seed),
            max_exhaustive_rows=int(max_exhaustive_rows_eff),
            max_vectors=int(max_vectors_eff),
            low_weight_class_count=max(0, int(low_weight_class_count)),
            trials=int(trials_eff),
            stab_trials=int(stab_trials_eff),
            stab_target=int(stab_target_eff),
            low_weight_timeout_sec=float(low_weight_timeout_sec_eff),
            threads=int(threads),
            tb=int(tb),
            low_weight_method=native_mode,
            max_generators=0,
            add_b=False,
            add_b_to_checks=False,
            memory_budget_mb=int(native_memory_budget_mb),
            memory_budget_defaulted=bool(native_memory_budget_defaulted),
            random_ge_params=random_ge_params,
            trial_budget=trials_for_external_helper is not None,
            profile=bool(profile),
            dump_vectors_path=None,
            tuning={
                **{key: validated_values[key] for key in LOW_WEIGHT_TUNING_KEYS},
                "desauto_strong_gens": 0,
                "desauto_reduce_threshold": 0,
                "desauto_max_word_length": 0,
                "desauto_known_subgroup_cols": None,
                "adaptive_weight_trials": adaptive_weight_trials_eff,
            },
        )

        class _StoreAborted(Exception):
            pass

        payload: dict[str, object] = {}
        try:
            with staged_store_write(output) as staged_path:
                payload = _binding_transport.run_native_low_weight_store_nanobind(
                    native_runtime._automorphism_native,
                    matrix_bin=matrix_bin,
                    output_path=str(staged_path),
                    argv=native_argv,
                    matrix_binary_blob=matrix_binary_blob,
                )
                if (
                    str(payload.get("status", "")).lower() != "ok"
                    or int(cast(Any, payload.get("binding_rc", 0)) or 0) != 0
                ):
                    if native_mode == "exhaustive" and payload.get("exhaustive_preflight_feasible") is False:
                        raise _StoreAborted()
                    _binding_payload.require_ok_payload(payload, command="native low-weight codeword-store binding")
        except _StoreAborted:
            pass
        payload.setdefault("binding_transport", "nanobind")
        payload["low_weight_result_transport"] = "native-store"
        _stamp_thread_telemetry(
            payload,
            requested_threads=int(threads),
            resolved_threads=int(threads_eff),
            preserve_native_effective=True,
        )
        return dict(payload)

    if is_stern_ge_mode(lw_mode_norm):
        # A sparse input stays packed: its rank comes from the packed RREF and
        # the native store search receives packed rows.
        rank = (
            len(_sparse_packed_rref(matrix_bin)[0]) if sparse_binary_lane else int(gf2_rref_rows(matrix_bin).shape[0])
        )
        # At or below the shared threshold every method writes the same exact
        # rank-frontier classes from the native streamed enumeration.
        if (
            0 < rank <= _stern_enumeration_rank_limit(stern_params, max_exhaustive_rows_eff)
            and native_runtime._automorphism_native_extension_available()
        ):
            payload = run_native_store("exhaustive")
            if payload.get("status") == "ok" or payload.get("exhaustive_preflight_feasible") is not False:
                return _finalize_store_only_payload(
                    payload,
                    output_path=output,
                    lw_mode_norm=lw_mode_norm,
                    native_lw_mode="exhaustive",
                    low_weight_budget=low_weight_budget,
                )
        module = _stern_ge_lw_native_module()
        if not hasattr(module, "run_stern_ge_low_weight_store"):
            raise ImportError("Stern-family native store binding is not available")
        # Zero asks the native engine for its thread-independent indexed
        # streams; an explicit count keeps per-seed budgets.
        seed_count_eff = 0 if stern_seed_count is None else int(stern_seed_count)
        stern_params = dict(stern_params or {}) or None
        search_cols = stern_search_cols(int(matrix_bin.shape[1]), int(tb))
        search_tb = 3 if int(tb) == 2 else int(tb)
        packed_sparse_words = pack_bin_matrix_words_sparse(matrix_bin) if sparse_binary_lane else None
        weight_source: np.ndarray | PackedRows = (
            PackedRows(packed_sparse_words, int(matrix_bin.shape[1])) if packed_sparse_words is not None else matrix_bin
        )
        row_weights = _metric_row_weights(
            weight_source,
            weight_metric=resolve_weight_metric(None, int(tb)),
            tb=int(tb),
        )
        nonzero_row_weights = row_weights[row_weights > 0]
        min_row_weight = int(nonzero_row_weights.min()) if nonzero_row_weights.size else 0
        params_eff = _merged_stern_params(
            params=stern_params,
            trials=trials_for_external_helper,
            threads=int(threads),
            rank=rank,
            cols=int(search_cols),
            tb=int(search_tb),
            low_weight_class_count=max(0, int(low_weight_class_count)),
            min_row_weight=min_row_weight,
        )
        params_eff["lowWeightClassCount"] = max(0, int(low_weight_class_count))
        params_eff["lowWeightTimeoutSec"] = max(0.0, float(low_weight_timeout_sec_eff))
        apply_default_saturation(
            params_eff,
            trial_budget=trials_for_external_helper is not None,
            separate_stores=separate_stern_stores(seed_count_eff, stern_params, threads=int(threads_eff)),
            # This lane always sends a stab_target (zero included).
            stable_cw=stable_cw_implied(
                params_eff,
                stab_target=max(0, int(stab_target_eff)),
                low_weight_class_count=max(0, int(low_weight_class_count)),
            ),
        )
        params_eff["tb"] = int(tb)
        params_eff["stabTrials"] = max(1, int(stab_trials_eff))
        params_eff["stabTarget"] = max(0, int(stab_target_eff))
        if int(params_eff["stabTarget"]) == 0:
            if (
                max(0, int(low_weight_class_count)) == 0
                and _as_bool(params_eff.get("rankAwareExit"), default=False)
                and int(params_eff.get("stabTrials", 0) or 0) > 0
            ):
                params_eff["stabTarget"] = 5
                params_eff["stableCw"] = 1
                if (
                    canonical_ge_update(params_eff.get("geUpdate", "uniform")) == "cc1"
                    and "ccConfirmationBatches" not in params_eff
                ):
                    params_eff["ccConfirmationBatches"] = 1
            else:
                params_eff["stableCw"] = 0
        elif int(params_eff.get("stabTrials", 0) or 0) > 0 and int(params_eff.get("stabTarget", 0) or 0) > 0:
            params_eff["stableCw"] = 1
        if (
            max(0, int(low_weight_class_count)) == 0
            and _as_bool(params_eff.get("stableCw"), default=False)
            and "rankAwareExit" not in params_eff
        ):
            params_eff["rankAwareExit"] = True
        if "inputRank" not in params_eff:
            params_eff["inputRank"] = int(rank)
        # The one validated option map ordinary Stern runs with (unique-count stop included); this lane's flags are
        # resolved to booleans first, and its row guard, cutoff and rank are its own.
        builder_params = {
            **params_eff,
            **{
                key: _as_bool(params_eff.get(key), default=default)
                for key, default in _STORE_BOOL_PARAMS.items()
                if key in params_eff
            },
            "memoryGuardRows": max(0, int(memory_guard_rows or 0)),
            "lowWeightTimeoutSec": max(0.0, float(low_weight_timeout_sec_eff)),
            "inputRank": max(0, int(params_eff.get("inputRank", rank) or 0)),
        }
        _rigorous_native_controls(params_eff)
        native_controls = _stern_native_controls(
            builder_params,
            seed=int(seed),
            seed_count=int(seed_count_eff),
            threads=int(threads),
            max_vectors=max(0, int(max_vectors_eff)),
            low_weight_class_count=max(0, int(low_weight_class_count)),
            memory_budget_mb=int(native_memory_budget_mb),
            unsafe_unbounded_memory=False,
            unsafe_unbounded_work=False,
            tb=int(tb),
        )
        with staged_store_write(output) as staged_path:
            store_entry, store_args = (
                (
                    module.run_stern_ge_low_weight_store_packed_input,
                    (packed_sparse_words, int(matrix_bin.shape[1]), str(staged_path)),
                )
                if packed_sparse_words is not None
                else (module.run_stern_ge_low_weight_store, (matrix_bin, str(staged_path)))
            )
            store_payload = _binding_runtime.call_native_extension(
                store_entry,
                *store_args,
                extension_name="autkit._stern_ge_lw_native",
                **native_controls,
            )
            if str(cast(Mapping[str, object], store_payload).get("status", "ok")).lower() != "ok":
                raise RuntimeError(
                    str(cast(Mapping[str, object], store_payload).get("message", "native Stern store write failed"))
                )
        payload = dict(cast(Mapping[str, object], store_payload))
        if _native_memory_budget_source == "default-safety-cap":
            payload["stern_memory_budget_defaulted"] = True
            payload["stern_memory_budget_requested_mb"] = int(memory_budget_mb)
        payload["thread_budget"] = _stern_thread_budget(
            payload,
            requested_threads=int(threads),
            seed_count=int(payload.get("seed_count", 1) or 1),
        ).as_dict()
        return _finalize_store_only_payload(
            payload,
            output_path=output,
            lw_mode_norm=lw_mode_norm,
            native_lw_mode="external-store",
            low_weight_budget=low_weight_budget,
        )

    if not native_runtime._automorphism_native_extension_available() or not hasattr(
        native_runtime._automorphism_native,
        "run_native_low_weight_store_binary",
    ):
        raise ImportError("automorphisms native random-GE store binding is not available")
    payload = run_native_store(_native_low_weight_mode(lw_mode_norm))
    return _finalize_store_only_payload(
        payload,
        output_path=output,
        lw_mode_norm=lw_mode_norm,
        native_lw_mode="random-ge-store",
        low_weight_budget=low_weight_budget,
    )


__all__ = []
