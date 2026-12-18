"""Configure invariant rows, verify them and run the exact automorphism stage."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from .._defaults import DEFAULT_SEED
from .._linalg.gf2_rref import gf2_rank, gf2_rows_form_complete_rowspace
from .._linalg.packing import PackedRows
from ..low_weight._low_weight_common import (
    PYTHON_COMPLETION_MAX_RANK,
    COMPLETION_MODE_AUTO_SMALL,
    COMPLETION_MODE_OFF,
    VALIDATION_CERTIFIED,
    _completion_combination_limit,
    _param_value,
    attach_diagnostics_level,
    attach_validation_level,
    enforce_completion_policy,
    normalize_low_weight_mode,
    resolve_completion_mode,
    resolve_saturation_target,
    validate_tb_layout,
)
from ..low_weight.bz_low_weight import (
    BZ_LW_MODE,
    BZ_TRANSPORT,
    bz_first,
    bz_first_enabled,
    bz_first_rank_applies,
    run_bz_feed,
)
from ..low_weight.weight_count import COUNT_LW_MODE, COUNT_TRANSPORT
from .css_bz import CSS_BZ_TRANSPORT
from ..low_weight.css_split import css_rowspace_decompose, generate_css_split_low_weight, require_css_presentation
from ..low_weight.exceptions import RepresentationNotApplicableError
from ..low_weight.finalization import _block_support_row_weights, qpcm_tripled_third_block_matches
from ..low_weight.lc_css import LC_CSS_MISS_PREFIX, detect_lc_css_axis_maps
from ..low_weight.method_params import select_method_params
from ..low_weight.stern_ge_low_weight import is_stern_ge_mode
from ..low_weight.symplectic_representation import (
    LW_SEARCH_REPRESENTATION_CSS_SPLIT,
    LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT,
    LW_SEARCH_REPRESENTATION_SYMPLECTIC,
    LW_SEARCH_REPRESENTATION_TRIPLED,
    apply_axis_maps,
    axis_map_id_string,
    lift_packed_symplectic_rows,
    lift_symplectic_rows_to_tripled,
    project_tripled_to_symplectic,
    require_certified_tripled_for_symplectic,
    require_certified_tripled_representation,
    resolve_lw_search_representation,
    select_axis_canonicalization,
)
from ..matrix_io import _is_scipy_sparse, _validate_binary_matrix_input, coerce_binary_matrix
from ..quantum.codeword_store import merge_low_weight_codeword_rows
from ..runtime.matrix_runtime_io import (
    read_matrix_binary_packed,
    write_native_matrix,
)
from ..runtime.deadline import (
    DeadlineExceeded,
    call_deadline,
    own_deadline,
    low_weight_share,
    remaining_sec,
    timeout_payload,
)
from ..runtime import runtime_paths as _runtime_paths
from ..runtime.runtime_paths import scratch_dir
from . import direct_sum, generation_pipeline, native_runtime, search_options
from .certification import (
    _annotate_desauto_invariant_scope,
    _codeword_input_completion_exact,
    _codeword_input_invariant_labels,
    _codeword_input_tripled_evidence,
    _finalize_desauto_generators_and_order,
)
from .completion import (
    InvariantFinalizer,
    VerifiedInvariantSet,
    _disclose_defaulted_memory_budget,
    _safe_payload_value,
    native_exhaustive_counts,
)
from .desauto import (
    _DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE,
    _desauto_failure_summary,
    _desauto_helper_failure,
    _desauto_source_for_direct_vectors,
    _resolve_backend_policy,
)

from .low_weight_feed import (
    _attach_resolved_headline_weight_metric,
    _copy_codeword_output_payload_keys,
    _copy_desauto_feed_evidence,
    _dedup_binary_matrix_rows,
    _filter_codeword_store_classes,
    _load_codeword_store_for_matrix,
    _partition_rows_by_original_rowspace,
    _prepare_desauto_invariant_feed,
    _prepare_direct_tb2_desauto_feed,
    _random_ge_completion_request,
    _rowspace_offending_row_count,
    _save_codeword_output_for_payload,
    merge_generation_payload,
)
from .native_runtime import (
    _effective_threads_for_parallel_jobs,
    _stamp_thread_telemetry,
    _validate_worker_thread_budget,
)
from .permutation_validation import validate_image_permutation
from .plan import (
    FindAutomorphismsConfig,
    InvariantRowSink,
    PreparedCode,
    SearchPlan,
    function_defaults,
)
from .preparation import prepare_code
from .result import CODE_PREDICATE_INVARIANT_SCOPE, RawLowWeightResult, require_automorphism_result
from .sampler_side import choose_side, sampler_side, sampler_side_enabled
from .search_options import (
    _RANDOM_GE_LW_MODES,
    KERNEL_TUNING_DEFAULTS,
    _admit_dense_configuration_matrix_before_copy,
    _annotate_low_weight_payload,
    _attach_low_weight_budget,
    _configuration_matrix_shape_metadata,
    _expand_kernel_tuning,
    _invariant_rows_span_input_rank,
    _low_weight_method_family,
    _low_weight_method_label,
    _make_search_plan,
    _mark_incomplete_external_low_weight_used,
    _native_low_weight_mode,
    _normalize_automorphism_low_weight_mode,
    _reported_or_computed_invariant_span,
    _require_css_split_capable_lane,
    _resolve_low_weight_budget,
    _run_stern_family_low_weight,
    _stamp_completion_policy,
    _validate_low_weight_public_scalars,
    _validate_method_param_channels,
    _validate_option_dependencies,
    _validate_public_low_weight_mode,
    nest_kernel_tuning,
    resolve_block_constraint,
)
from .generation_pipeline import (
    _derive_low_weight_plan,
    _merge_generation_store_append,
    _raw_low_weight_search_representation,
)
from .storage import persist_verified_invariants, publication_boundary


def _find_automorphisms_configuration_stage(
    values: dict[str, Any],
    *,
    prepared_code: PreparedCode | None = None,
) -> SearchPlan:
    """Normalize matrix, stores, budgets, modes, threads, and backend policy."""
    defaults = _FIND_AUTOMORPHISM_DEFAULTS
    values = _expand_kernel_tuning(values, function="find_automorphisms")
    # The call deadline owns `timeout_sec`; the plan does not carry it.
    values.pop("timeout_sec", None)
    values = _validate_low_weight_public_scalars(values)
    lw_mode_requested = _normalize_automorphism_low_weight_mode(values.get("low_weight_method"))
    values["low_weight_method"] = lw_mode_requested
    if values.get("supplied_rows_stabilizer") and lw_mode_requested != "none":
        raise ValueError("supplied_rows_stabilizer=True requires low_weight_method='none' or supplied rows")
    if lw_mode_requested == "none" and str(values.get("backend")) != "none":
        # No retry may replace a fixed invariant set with sampled rows.
        if values.get("desauto_vector_retry") is True:
            raise ValueError(
                "desauto_vector_retry=True retries Desauto with more low-weight vectors, and "
                "low_weight_method='none' (or supplied rows) runs no low-weight search"
            )
        values["desauto_vector_retry"] = False
    elif values.get("desauto_vector_retry") is None and str(values.get("backend")) != "none":
        # Auto: retry with more vectors whenever a low-weight search supplies them (no backend, no retry).
        values["desauto_vector_retry"] = True
    external_vectors_supplied = values.get("vectors") is not None
    if not (lw_mode_requested == "external" and external_vectors_supplied):
        _validate_public_low_weight_mode(lw_mode_requested, automorphisms=True)
    canonical_stern, canonical_random_ge = _validate_method_param_channels(
        lw_mode_requested,
        stern_params=values.get("stern_params"),
        random_ge_params=values.get("random_ge_params"),
        external_vectors_supplied=external_vectors_supplied,
        tb=values.get("tb"),
    )
    values["stern_params"] = canonical_stern
    values["random_ge_params"] = canonical_random_ge
    raw_call = FindAutomorphismsConfig(**values)
    if raw_call.desauto_known_subgroup_cols is not None:
        matrix_shape = _configuration_matrix_shape_metadata(
            values["matrix"],
            label="binary matrix",
        )
        if matrix_shape is None:
            matrix_for_degree = np.asarray(values["matrix"])
            if matrix_for_degree.ndim != 2:
                raise ValueError(f"binary matrix must be 2D; got shape {matrix_for_degree.shape}")
            subgroup_degree = int(matrix_for_degree.shape[1])
        else:
            subgroup_degree = int(matrix_shape[1])
        validated_known_subgroup = _validated_known_subgroup_generators(
            raw_call.desauto_known_subgroup_cols,
            degree=subgroup_degree,
        )
        # Canonicalize once before any helper/path/temp I/O. This also prevents
        # a one-shot iterable from being consumed differently by configuration
        # and the transport's independent trust-boundary revalidation.
        values["desauto_known_subgroup_cols"] = validated_known_subgroup
        raw_call = replace(
            raw_call,
            desauto_known_subgroup_cols=validated_known_subgroup,
        )
    # Explicit helper paths are trust-boundary assertions.
    # Resolve them before option incompatibilities or matrix admission, but
    # only after strict known-subgroup validation: invalid permutation input
    # is rejected before any helper/path/temp I/O.
    if raw_call.desauto_path is not None:
        native_runtime.resolve_working_desauto_path(raw_call.desauto_path, tmp_dir=raw_call.tmp_dir)
    backend_requested_early = str(raw_call.backend)
    if backend_requested_early not in {"desauto", "none"}:
        raise ValueError(f"unknown backend {raw_call.backend!r}; choose one of: desauto, none")
    _validate_option_dependencies(
        raw_call,
        defaults=defaults,
        backend_effective=("none" if backend_requested_early == "none" else "desauto"),
    )
    # Reject an unknown representation spelling before any matrix work.
    resolve_lw_search_representation(raw_call.low_weight_representation)
    # Exact-workflow default: the certificate model withholds full-code scope,
    # so an automorphism search applies automatic small-rank completion to its
    # invariant rows.
    completion_policy, completion_threshold = resolve_completion_mode(
        values.get("completion_mode"),
        default=COMPLETION_MODE_OFF if lw_mode_requested == "none" else COMPLETION_MODE_AUTO_SMALL,
        max_exhaustive_rows=values.get("max_exhaustive_rows"),
    )
    validated_budget = _resolve_low_weight_budget(
        max_exhaustive_rows=values.get("max_exhaustive_rows"),
        max_vectors=values.get("max_vectors"),
        trials=values.get("trials"),
        stab_trials=values.get("stab_trials"),
        stab_target=values.get("stab_target"),
        low_weight_timeout_sec=values.get("low_weight_timeout_sec"),
        adaptive_weight_trials=values.get("adaptive_weight_trials"),
        completion_threshold_override=completion_threshold,
    )
    matrix_requires_preparation = prepared_code is None or values["matrix"] is not prepared_code.matrix
    _admit_dense_configuration_matrix_before_copy(
        values["matrix"],
        memory_budget_mb=values["memory_budget_mb"],
        tb=values["tb"],
        vectors=values.get("vectors"),
        materialize_dense=matrix_requires_preparation,
    )
    if matrix_requires_preparation:
        values["matrix"] = _validate_binary_matrix_input(values["matrix"])
        if isinstance(values["matrix"], np.ndarray):
            values["matrix"].setflags(write=False)
    vectors_value = values.get("vectors")
    values["vectors"] = None if vectors_value is None else coerce_binary_matrix(vectors_value)
    if isinstance(values["vectors"], np.ndarray):
        values["vectors"].setflags(write=False)
    sparse_input_densified = _is_scipy_sparse(values.get("matrix"))
    if sparse_input_densified:
        dense_input = validate_tb_layout(
            values["matrix"],
            int(values["tb"]),
        ).astype(np.int8, copy=False)
        dense_input.setflags(write=False)
        values["matrix"] = dense_input
    call = FindAutomorphismsConfig(**values)
    _runtime_paths.ensure_dir(call.tmp_dir)
    tb = int(call.tb)
    reuse_prepared = bool(
        prepared_code is not None and prepared_code.matrix is call.matrix and int(prepared_code.tb) == int(tb)
    )
    if reuse_prepared:
        assert prepared_code is not None
        matrix = prepared_code.matrix
    elif sparse_input_densified:
        matrix = call.matrix
        prepared_code = prepare_code(matrix, tb=tb)
    else:
        matrix = validate_tb_layout(
            call.matrix,
            call.tb,
            _canonical_readonly=True,
        )
        prepared_code = prepare_code(matrix, tb=tb)
    matrix = prepared_code.matrix
    vectors = call.vectors
    codeword_input_meta: dict[str, object] | None = None
    codeword_input_vectors: np.ndarray | None = None
    codeword_input_duplicate_rows_removed = 0
    codeword_input_used_unchanged = False
    codeword_input_rows_loaded = 0
    codeword_input_retained_classes: list[int] | None = None
    codeword_input_rows_after_class_filter = 0
    if call.store_in is not None:
        codeword_input_meta, codeword_input_vectors = _load_codeword_store_for_matrix(
            call.store_in,
            cols=int(matrix.shape[1]),
            matrix=matrix,
            tb=tb,
            validate=bool(call.store_validate),
            # An automorphism search states no level: these rows become the
            # invariant set its certificate is derived from.
            validation=VALIDATION_CERTIFIED,
        )
        codeword_input_rows_loaded = int(codeword_input_vectors.shape[0])
        codeword_input_vectors, codeword_input_retained_classes = _filter_codeword_store_classes(
            codeword_input_vectors,
            class_count=call.store_class_count,
        )
        codeword_input_rows_after_class_filter = int(codeword_input_vectors.shape[0])
        if vectors is None:
            vectors = codeword_input_vectors
            codeword_input_used_unchanged = True
        else:
            vectors, codeword_input_duplicate_rows_removed = merge_low_weight_codeword_rows(
                codeword_input_vectors,
                vectors,
            )
    if vectors is None and lw_mode_requested == "none":
        vectors = matrix
    low_weight_used = vectors is None
    budget, explicit_keys = validated_budget
    trials_for_external_helper = int(budget["trials"]) if "trials" in explicit_keys and budget["trials"] > 0 else None
    vectors_bin: np.ndarray | None = None
    vectors_duplicate_rows_removed = 0
    if vectors is not None:
        vectors_bin, vectors_duplicate_rows_removed = _dedup_binary_matrix_rows(vectors)
    if (
        lw_mode_requested == "none"
        and vectors_bin is not None
        and int(vectors_bin.shape[0]) == 0
        and prepared_code.rank is not None
        and prepared_code.rank > 0
    ):
        raise ValueError(
            "supplied invariant rows must contain at least one row for a nonzero code; "
            "use one zero vector for code-only search"
        )
    direct_vectors_complete = _codeword_input_completion_exact(
        codeword_input_meta,
        used_unchanged=codeword_input_used_unchanged,
        tb=int(tb),
    )
    direct_vectors_complete_basis = ""
    if vectors_bin is not None and gf2_rows_form_complete_rowspace(
        cast(np.ndarray, prepared_code.basis), prepared_code.pivots, vectors_bin
    ):
        direct_vectors_complete = True
        direct_vectors_complete_basis = "supplied-complete-binary-rowspace"
    elif (
        lw_mode_requested == "none"
        and vectors_bin is not None
        and not np.any(vectors_bin)
        and str(call.desauto_mode or "code") == "code"
        and not call.supplied_rows_stabilizer
    ):
        # Zero is fixed by every coordinate permutation; no class search is
        # needed. Desauto's code predicate alone determines the code group.
        direct_vectors_complete = True
        direct_vectors_complete_basis = "supplied-zero-invariant"
    # Store rows outside the rowspace, counted at most once for both decisions below.
    offending_cache: list[int] = []

    def codeword_input_offending() -> int:
        if not offending_cache:
            offending_cache.append(
                0
                if codeword_input_vectors is None
                else _rowspace_offending_row_count(
                    matrix,
                    codeword_input_vectors,
                    input_basis=prepared_code.basis,
                    input_pivots=prepared_code.pivots,
                )
            )
        return offending_cache[0]

    if direct_vectors_complete and codeword_input_offending():
        direct_vectors_complete = False
    if bool(direct_vectors_complete) and not direct_vectors_complete_basis and int(tb) == 3 and vectors_bin is not None:
        tripled_matches = qpcm_tripled_third_block_matches(vectors_bin)
        hamming_weights = np.sum(vectors_bin, axis=1, dtype=np.int64)
        pauli_weights = _block_support_row_weights(vectors_bin, 3)
        if not bool(tripled_matches and np.array_equal(hamming_weights, 2 * pauli_weights)):
            direct_vectors_complete = False
    backend_requested, backend_effective = _resolve_backend_policy(call.backend)
    desauto_base_size = call.desauto_base_size
    low_weight_method = normalize_low_weight_mode(call.low_weight_method)
    direct_vectors_evidence: dict[str, object] = {}
    direct_codeword_rows = vectors_bin
    direct_auxiliary_rows: np.ndarray | None = None
    direct_metric, direct_scope = (
        (
            "hamming",
            CODE_PREDICATE_INVARIANT_SCOPE
            if direct_vectors_complete_basis == "supplied-zero-invariant"
            else "complete_binary_rowspace",
        )
        if direct_vectors_complete_basis
        else (_codeword_input_invariant_labels(codeword_input_meta) if bool(direct_vectors_complete) else ("", ""))
    )

    def generic_vectors_evidence() -> dict[str, object]:
        # The finalizer verifies these claims on every exact route.
        return {
            "desauto_invariant_rows_source": _desauto_source_for_direct_vectors(store_in=call.store_in),
            "desauto_invariant_rows_complete": bool(direct_vectors_complete),
            "desauto_invariant_metric": direct_metric or None,
            "desauto_invariant_rows_scope": direct_scope or "supplied_or_sampled_rows",
            "desauto_invariant_rows_completeness_basis": direct_vectors_complete_basis or None,
            **(
                _codeword_input_tripled_evidence(codeword_input_meta)
                if int(tb) == 3 and bool(direct_vectors_complete)
                else {}
            ),
        }

    if vectors_bin is not None and str(backend_effective) == "none":
        # The graph lanes take a store's or the supplied rows' completeness claim
        # through the same finalizer as Desauto.
        direct_vectors_evidence = generic_vectors_evidence()
    if vectors_bin is not None and str(backend_effective) == "desauto":
        if int(tb) == 1 and prepared_code.rank > 0 and int(vectors_bin.shape[0]) == 0:
            raise ValueError(
                "supplied invariant rows must contain at least one row for a nonzero code; "
                "pass vectors=matrix to use its defining rows, or omit vectors to generate codewords"
            )
        if codeword_input_offending():
            raise ValueError(
                f"codeword store {call.store_in} has {codeword_input_offending()} row(s) outside the code's "
                "GF(2) rowspace; supplied structure goes in vectors"
            )
        if int(tb) == 2 and not bool(direct_vectors_complete) and low_weight_method != "none":
            completion_params = select_method_params(
                low_weight_method,
                stern_params=call.stern_params,
                random_ge_params=call.random_ge_params,
            )
            try:
                direct_rank_limit = int(
                    _param_value(
                        completion_params,
                        "autkitCompleteRank",
                        PYTHON_COMPLETION_MAX_RANK,
                    )
                    or 0
                )
            except (TypeError, ValueError):
                direct_rank_limit = PYTHON_COMPLETION_MAX_RANK
            direct_vectors_evidence, vectors_bin = _prepare_direct_tb2_desauto_feed(
                matrix,
                {
                    "completion_exact": False,
                    "completion_rank_limit": max(0, int(direct_rank_limit)),
                    "completion_combination_limit": _completion_combination_limit(completion_params),
                },
                vectors_bin,
                memory_budget_mb=int(call.memory_budget_mb),
                block_constraint_applied=resolve_block_constraint(
                    call.add_b,
                    tb=int(tb),
                    backend=str(backend_effective),
                ),
                input_basis=prepared_code.basis,
                input_pivots=prepared_code.pivots,
            )
            direct_vectors_complete = direct_vectors_evidence.get("desauto_invariant_rows_complete") is True
            direct_metric = str(direct_vectors_evidence.get("desauto_invariant_metric", "") or "")
            direct_scope = str(direct_vectors_evidence.get("desauto_invariant_rows_scope", "") or "")
        else:
            direct_vectors_evidence = generic_vectors_evidence()
    if vectors_bin is not None:
        # Rows outside the rowspace are supplied structure, never codewords.
        assert prepared_code.basis is not None
        direct_codeword_rows, auxiliary = _partition_rows_by_original_rowspace(
            vectors_bin,
            input_basis=prepared_code.basis,
            input_pivots=prepared_code.pivots,
        )
        if int(auxiliary.shape[0]):
            if call.vectors is None:
                raise ValueError(
                    f"codeword store {call.store_in} has {int(auxiliary.shape[0])} row(s) outside the code's "
                    "GF(2) rowspace; supplied structure goes in vectors"
                )
            direct_auxiliary_rows = auxiliary
            direct_vectors_complete = False
            direct_vectors_evidence.update(
                {
                    "desauto_external_auxiliary_rows": int(auxiliary.shape[0]),
                    "desauto_external_auxiliary_rows_scope": ("supplied-invariant-structure"),
                    "desauto_auxiliary_rows_excluded_from_class_certificate": True,
                    "desauto_invariant_rows_complete": False,
                }
            )
        if str(backend_effective) == "desauto" and call.desauto_mode == "matrix" and not call.supplied_rows_stabilizer:
            from .support_rows import MAX_ROWSPACE_STABILIZER_ZERO_COLS, count_zero_columns

            spans = direct_auxiliary_rows is None and bool(
                _invariant_rows_span_input_rank(
                    prepared_code.matrix,
                    direct_codeword_rows,
                    input_basis=prepared_code.basis,
                    input_pivots=prepared_code.pivots,
                )
            )
            if not spans:
                combined_supplied = (
                    np.vstack([direct_codeword_rows, direct_auxiliary_rows])
                    if direct_auxiliary_rows is not None and int(direct_auxiliary_rows.shape[0]) > 0
                    else direct_codeword_rows
                )
                if (
                    int(combined_supplied.shape[0]) == 0
                    or count_zero_columns(combined_supplied, int(prepared_code.cols))
                    > MAX_ROWSPACE_STABILIZER_ZERO_COLS
                ):
                    raise ValueError(
                        "desauto_mode='matrix' with non-spanning supplied rows leaving >64 all-zero columns cannot "
                        "bound Stab(V); pass supplied_rows_stabilizer=True for Stab(V) or use desauto_mode='code' "
                        "for Aut(C) ∩ Stab(V)"
                    )
    native_lw_mode = "external" if vectors_bin is not None else _native_low_weight_mode(low_weight_method)
    threads_resolved = _effective_threads_for_parallel_jobs(int(call.threads), app_parallel_jobs=1)
    worker_thread_budget = _validate_worker_thread_budget(call.threads, call.worker_thread_budget)
    if worker_thread_budget is not None and vectors_bin is None and low_weight_method not in _RANDOM_GE_LW_MODES:
        raise ValueError("worker_thread_budget is only valid with random-ge or explicit vectors")
    return _make_search_plan(
        call=call,
        matrix=matrix,
        vectors=vectors_bin,
        tb=tb,
        budget=budget,
        explicit_keys=explicit_keys,
        low_weight_method=low_weight_method,
        native_lw_mode=native_lw_mode,
        completion_policy=completion_policy,
        backend_requested=backend_requested,
        backend_effective=backend_effective,
        desauto_base_size=desauto_base_size,
        threads_resolved=(worker_thread_budget if worker_thread_budget is not None else threads_resolved),
        resolved={
            "trials_for_external_helper": trials_for_external_helper,
            "codeword_input_meta": codeword_input_meta,
            "codeword_input_vectors": codeword_input_vectors,
            "codeword_input_duplicate_rows_removed": (codeword_input_duplicate_rows_removed),
            "codeword_input_rows_loaded": codeword_input_rows_loaded,
            "codeword_input_retained_classes": codeword_input_retained_classes,
            "codeword_input_rows_after_class_filter": (codeword_input_rows_after_class_filter),
            "low_weight_used": low_weight_used,
            "vectors_duplicate_rows_removed": vectors_duplicate_rows_removed,
            "direct_vectors_complete": bool(direct_vectors_complete),
            "direct_vectors_evidence": direct_vectors_evidence,
            "direct_codeword_rows": direct_codeword_rows,
            "direct_auxiliary_rows": direct_auxiliary_rows,
        },
        prepared_code=prepared_code,
    )


def _verified_invariants_from_rows(
    plan: SearchPlan,
    payload: Mapping[str, object],
    rows: np.ndarray | PackedRows,
    *,
    transport: str,
    rows_verified: bool,
    auxiliary_rows: np.ndarray | None = None,
    source_counts: tuple[Mapping[str, int] | None, str] = (None, ""),
) -> VerifiedInvariantSet:
    evidence = dict(payload)
    if plan.vectors is not None:
        evidence.update(dict(plan.direct_vectors_evidence))
    raw = RawLowWeightResult(
        payload=evidence,
        rows=rows if isinstance(rows, PackedRows) else np.asarray(rows, dtype=np.int8),
        auxiliary_rows=auxiliary_rows,
        transport=str(transport),
        rows_verified=bool(rows_verified),
        source_weight_counts=source_counts[0],
        source_weight_metric=source_counts[1],
    )
    return InvariantFinalizer().verify(plan, raw)


def _validated_known_subgroup_generators(
    value: object,
    *,
    degree: int,
) -> tuple[np.ndarray, ...]:
    """Validate one-or-many strict image permutations without prior coercion."""
    if isinstance(value, (str, bytes)):
        raise TypeError("desauto_known_subgroup_cols must be a permutation row or a sequence of rows")
    if isinstance(value, np.ndarray):
        if value.ndim == 1:
            candidates: list[object] = [value]
        elif value.ndim == 2:
            candidates = [value[index] for index in range(int(value.shape[0]))]
        else:
            raise ValueError(
                "desauto_known_subgroup_cols must have rank one (one generator) or rank two (many generators)"
            )
    else:
        try:
            outer = list(cast(Any, value))
        except TypeError as exc:
            raise TypeError("desauto_known_subgroup_cols must be a permutation row or a sequence of rows") from exc
        if not outer:
            return ()

        def is_nested(item: object) -> bool:
            if isinstance(item, (str, bytes)):
                return False
            if isinstance(item, np.ndarray):
                return item.ndim != 0
            try:
                iter(cast(Any, item))
            except TypeError:
                return False
            return True

        nested = [is_nested(item) for item in outer]
        if any(nested) and not all(nested):
            raise ValueError("desauto_known_subgroup_cols is ragged or mixes generator rows with scalar images")
        candidates = outer if all(nested) else [outer]

    validated: list[np.ndarray] = []
    for index, candidate in enumerate(candidates):
        validated.append(
            validate_image_permutation(
                candidate,
                degree=int(degree),
                name=f"desauto_known_subgroup_cols generator {index}",
            )
        )
    return tuple(validated)


def _derive_exact_plan(
    plan: SearchPlan,
    invariants: VerifiedInvariantSet,
    *,
    desauto_base_size: int | None = None,
    desauto_vector_retry: bool | None = None,
) -> SearchPlan:
    """Derive an exact-only plan without replaying the public signature."""
    call = plan.call
    if not isinstance(call, FindAutomorphismsConfig):
        raise TypeError("an exact plan can only derive from an automorphism plan")
    base_size = int(plan.exact_backend.base_size) if desauto_base_size is None else int(desauto_base_size)
    vector_retry = bool(plan.exact_backend.vector_retry) if desauto_vector_retry is None else bool(desauto_vector_retry)
    backend_rows = invariants.rows
    codeword_rows = invariants.rows
    invariants_span = bool(invariants.invariant_rows_span_input_rank)
    invariants_complete = bool(invariants.invariant_rows_complete)
    if (
        call.desauto_mode == "matrix"
        and not call.supplied_rows_stabilizer
        and not invariants_span
        and invariants.auxiliary_rows is None
    ):
        from .support_rows import MAX_ROWSPACE_STABILIZER_ZERO_COLS, count_zero_columns

        # When the searched rows leave too many columns untouched, unioning the
        # defining rows bounds Stab(rows); otherwise `rowspace_stabilizer`
        # intersects Stab(rows) with Aut(C) without polluting the invariant classes.
        n_rows = len(backend_rows) if isinstance(backend_rows, PackedRows) else int(backend_rows.shape[0])
        if (
            n_rows == 0
            or count_zero_columns(backend_rows, int(plan.prepared_code.cols)) > MAX_ROWSPACE_STABILIZER_ZERO_COLS
        ):
            dense_rows = backend_rows.dense() if isinstance(backend_rows, PackedRows) else backend_rows
            backend_rows, _ = search_options._union_low_weight_vectors(
                dense_rows, plan.prepared_code.matrix, cols=int(plan.prepared_code.cols)
            )
            codeword_rows = backend_rows
            invariants_complete = False
    if invariants.auxiliary_rows is not None and int(invariants.auxiliary_rows.shape[0]):
        # A split feed (codeword plus auxiliary rows) is dense end to end.
        if isinstance(codeword_rows, PackedRows):
            codeword_rows = codeword_rows.dense()
        backend_rows = np.vstack([codeword_rows, invariants.auxiliary_rows]).astype(np.int8, copy=False)
    derived_call = replace(
        call,
        matrix=plan.prepared_code.matrix,
        vectors=backend_rows,
        desauto_base_size=base_size,
        desauto_vector_retry=vector_retry,
        low_weight_method="external",
        max_vectors=0,
        low_weight_class_count=0,
        perm_schedule_path=None,
        stern_params=None,
        stern_seed_count=None,
        random_ge_params=None,
        store_out=None,
        store_format="auto",
        store_append=False,
        dump_vectors_path=None,
        dump_vectors_sink=None,
        decompose=False,
    )
    exact = replace(plan.exact_backend, base_size=base_size, vector_retry=vector_retry)
    exact_budget = dict(plan.low_weight.budget)
    exact_budget["max_vectors"] = 0
    low_weight = replace(
        plan.low_weight,
        method="external",
        native_method="external",
        budget=exact_budget,
        class_count=0,
    )
    has_auxiliary = invariants.auxiliary_rows is not None and int(invariants.auxiliary_rows.shape[0]) > 0
    return replace(
        plan,
        call=derived_call,
        vectors=backend_rows,
        low_weight=low_weight,
        exact_backend=exact,
        output=replace(
            plan.output,
            output_path=None,
            storage="auto",
            append=False,
            dump_vectors_path=None,
            dump_vectors_sink=None,
        ),
        low_weight_used=False,
        direct_vectors_complete=invariants_complete,
        direct_vectors_evidence={
            "desauto_invariant_rows_source": str(
                invariants.payload.get(
                    "desauto_invariant_rows_source",
                    "verified-invariant-set",
                )
            ),
            "desauto_invariant_rows_complete": invariants_complete,
            "desauto_invariant_rows_span_input_rank": invariants_span,
            "desauto_invariant_metric": invariants.invariant_metric or None,
            "desauto_invariant_rows_scope": (invariants.invariant_scope or "supplied_or_sampled_rows"),
            **(
                {
                    "desauto_external_auxiliary_rows": int(invariants.auxiliary_rows.shape[0]),
                    "desauto_external_auxiliary_rows_scope": ("supplied-invariant-structure"),
                    "desauto_auxiliary_rows_excluded_from_class_certificate": True,
                }
                if invariants.auxiliary_rows is not None and int(invariants.auxiliary_rows.shape[0])
                else {}
            ),
        },
        # Without auxiliary rows the plan's vectors are the codeword rows;
        # only a split feed carries the two blocks separately.
        direct_codeword_rows=codeword_rows if has_auxiliary and isinstance(codeword_rows, np.ndarray) else None,
        direct_auxiliary_rows=invariants.auxiliary_rows if has_auxiliary else None,
        vectors_duplicate_rows_removed=0,
    )


def _row_free_backend_result(invariants: VerifiedInvariantSet) -> tuple[dict[str, object], VerifiedInvariantSet]:
    """Convert one row-free truncated search into the canonical backend-free result.

    A search cut off before it found any row gives Desauto nothing to
    stabilize, so no exact backend runs and nothing is known about the group:
    the order is `None` and no exactness claim is published.
    """
    payload = dict(invariants.payload)
    payload["order"] = None
    payload["generators"] = []
    payload["generator_count"] = 0
    payload["exact_backend"] = False
    payload["returned_generator_order_exact"] = False
    return payload, invariants


def _certify_exact_backend_payload(
    plan: SearchPlan,
    payload: dict[str, object],
    invariants: VerifiedInvariantSet,
) -> dict[str, object]:
    """Stamp the full-code certificate of one finalized Desauto result.

    The group is the full-code group only when every proof obligation below
    holds; otherwise the payload names the failed obligations and the scope
    is the stabilizer of the invariant rows.
    """
    invariant_complete = bool(invariants.invariant_rows_complete and plan.direct_vectors_complete)
    gates: Mapping[str, bool] = {
        "backend_ok": str(payload.get("status", "")) == "ok",
        "invariant_complete": invariant_complete,
        "invariant_spans": invariants.invariant_rows_span_input_rank,
        "no_auxiliary_constraints": (invariants.auxiliary_rows is None or int(invariants.auxiliary_rows.shape[0]) == 0),
        "generators_valid": payload.get("generators_preserve_original_code") is True,
        "capture_complete": payload.get("generator_capture_complete") is True,
        "no_rejections": int(cast(Any, payload.get("code_generators_rejected", 0) or 0)) == 0,
        "order_exact": payload.get("returned_generator_order_exact") is True,
        "order_uncapped": payload.get("order_schreier_sims_capped") is False,
        "order_matches": payload.get("order_matches_backend_reported_order") is True,
        "block_verified": (
            not plan.exact_backend.block_constraint or payload.get("desauto_block_constraint_verified") is True
        ),
    }
    if not all(gates.values()):
        failed = [name for name, passed in gates.items() if not passed]
        payload["desauto_complete_code_automorphism_result"] = False
        payload["complete_code_automorphism_result"] = False
        payload["full_code_automorphism_certified"] = False
        payload["desauto_result_scope"] = "invariant-row-stabilizer"
        payload["reason_not_complete"] = "failed proof obligation(s): " + ", ".join(failed)
    payload["desauto_invariant_rows_complete"] = invariant_complete
    payload["desauto_invariant_rows_span_input_rank"] = bool(invariants.invariant_rows_span_input_rank)
    payload["desauto_invariant_metric"] = invariants.invariant_metric or None
    payload["desauto_invariant_rows_scope"] = invariants.invariant_scope or "supplied_or_sampled_rows"
    return payload


# Verified low-weight rows handed to the exact backend, collected for a caller
# that reuses them (the fold search's frame detection).
_INVARIANT_ROWS_SINK: ContextVar[list[np.ndarray | PackedRows] | None] = ContextVar(
    "_INVARIANT_ROWS_SINK", default=None
)


@contextmanager
def capture_invariant_rows() -> Iterator[list[np.ndarray | PackedRows]]:
    """Collect the verified low-weight rows each exact-backend run of the block receives."""
    rows: list[np.ndarray | PackedRows] = []
    token = _INVARIANT_ROWS_SINK.set(rows)
    try:
        yield rows
    finally:
        _INVARIANT_ROWS_SINK.reset(token)


def _run_verified_exact_backend(
    plan: SearchPlan,
    invariants: VerifiedInvariantSet,
    *,
    desauto_base_size: int | None = None,
    desauto_vector_retry: bool | None = None,
) -> tuple[dict[str, object], VerifiedInvariantSet]:
    """Run Desauto after phase-one verification has succeeded."""
    # native_stage imports this module; its retries recurse into this function.
    from .native_stage import _run_native_stage

    if invariants.payload.get("result_truncated") is True and int(invariants.rows.shape[0]) == 0:
        return _row_free_backend_result(invariants)
    sink = _INVARIANT_ROWS_SINK.get()
    if sink is not None:
        sink.append(invariants.rows)
    requested_base_size = int(plan.exact_backend.base_size) if desauto_base_size is None else int(desauto_base_size)
    effective_base_size = requested_base_size
    base_size_preflight = bool(0 < requested_base_size < _DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE)
    if base_size_preflight:
        # Normalize positive base-size requests to the compiled floor before retries.
        # Zero retains the binary default.
        effective_base_size = _DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE
    invariants = _persist_verified_invariant_set(plan, invariants)
    invariant_payload = dict(invariants.payload)
    exact_plan = _derive_exact_plan(
        plan,
        invariants,
        desauto_base_size=effective_base_size,
        desauto_vector_retry=desauto_vector_retry,
    )
    payload = dict(_run_native_stage(exact_plan, invariants))
    _finalize_desauto_generators_and_order(
        exact_plan.prepared_code.matrix,
        payload,
        tb=int(exact_plan.prepared_code.tb),
        block_constraint_applied=bool(exact_plan.exact_backend.block_constraint),
        input_basis=plan.prepared_code.basis,
        input_pivots=plan.prepared_code.pivots,
        supplied_rows_stabilizer=bool(getattr(exact_plan.call, "supplied_rows_stabilizer", False)),
        intersect_code_rowspace=str(getattr(exact_plan.call, "desauto_mode", "code") or "code") == "matrix",
    )
    finalized = _certify_exact_backend_payload(exact_plan, payload, invariants)
    if base_size_preflight:
        retry = finalized.get("desauto_base_size_retry")
        retry_info = dict(retry) if isinstance(retry, Mapping) else {}
        ladder_value = retry_info.get("ladder", [])
        ladder = list(ladder_value) if isinstance(ladder_value, list) else []
        ladder.insert(
            0,
            {
                "previous_desauto_base_size": int(requested_base_size),
                "retry_desauto_base_size": int(effective_base_size),
                "preflight": True,
            },
        )
        if retry_info:
            retry_info["preflight_applied"] = True
            retry_info["preflight_reason"] = (
                "explicit Desauto base-size caps below the compiled-safe "
                f"floor of {_DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE} are unsafe"
            )
            retry_info["ladder"] = ladder
        else:
            retry_info = {
                "trigger": "desauto-base-size-preflight",
                "reason": (
                    "explicit Desauto base-size cap was below the "
                    f"compiled-safe floor of {_DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE}"
                ),
                "ladder": ladder,
                "preflight_applied": True,
            }
        finalized["desauto_base_size_retry"] = retry_info
    _copy_desauto_feed_evidence(finalized, invariant_payload)
    _copy_codeword_output_payload_keys(finalized, invariant_payload)
    # The exact transport must receive an external-feed execution budget
    # (with `max_vectors=0`), but public telemetry describes the
    # caller's original low-weight request. Reapply that request after the
    # exact-only plan has finished so an internal bypass value cannot be
    # mistaken for user input or generation evidence.
    recovered_after_desauto_abort = bool(
        finalized.get("desauto_vector_fallback") == "expanded-after-desauto-abort"
        and finalized.get("low_weight_used") is True
    )
    if not recovered_after_desauto_abort:
        _attach_low_weight_budget(
            finalized,
            budget=dict(plan.low_weight.budget),
            low_weight_used=plan.low_weight_used,
            explicit_keys=plan.low_weight.explicit_budget_keys,
            replace_reported=True,
        )
    if invariant_payload.get("result_truncated") is True:
        # The feed came from a truncated search (time cutoff or capacity):
        # the order is exact for the stabilizer of the rows found and is
        # marked truncated.
        finalized["result_truncated"] = True
        finalized["low_weight_result_truncated"] = True
        for key in ("low_weight_stop_reason", "low_weight_timeout_status"):
            if key in invariant_payload:
                finalized[key] = invariant_payload[key]
        finalized["complete_code_automorphism_result"] = False
    return finalized, invariants


def _persist_verified_invariant_set(
    plan: SearchPlan,
    invariants: VerifiedInvariantSet,
) -> VerifiedInvariantSet:
    """Persist only finalizer-approved original-frame rows, atomically.

    A backend-free append merges the existing store rows into the store and
    the returned set. The dump and an in-process consumer (the sink, whose
    caller also receives the returned set) keep the call's own rows.
    """
    preserve_backend_feed = plan.exact_backend.effective != "none" or plan.low_weight.method == "none"
    feed = invariants
    append_disclosure: dict[str, object] = {}
    if (
        not preserve_backend_feed
        and bool(plan.output.append)
        and plan.output.output_path is not None
        and Path(plan.output.output_path).is_file()
    ):
        merged_raw, previous_count, incoming_count, duplicate_rows = _merge_generation_store_append(
            plan,
            RawLowWeightResult(
                payload=invariants.payload,
                rows=invariants.rows,
                auxiliary_rows=invariants.auxiliary_rows,
                transport=invariants.transport,
            ),
            plan.output.output_path,
        )
        append_disclosure = {
            "codeword_output_append": True,
            "codeword_output_previous_rows": previous_count,
            "codeword_output_appended_rows": incoming_count,
            "codeword_output_duplicate_rows_removed": int(duplicate_rows),
        }
        invariants = InvariantFinalizer().verify(plan, merged_raw)
    invariant_payload = dict(invariants.payload)
    invariant_rows = invariants.rows
    if plan.output.output_path is not None:
        invariant_payload["codeword_output_path"] = str(plan.output.output_path)
    invariant_payload.update(append_disclosure)

    def write_store(path: Path, verified: VerifiedInvariantSet) -> None:
        nonlocal invariant_payload, invariant_rows
        next_payload, next_rows = _save_codeword_output_for_payload(
            invariant_payload,
            verified.rows,
            path=path,
            storage=plan.output.storage,
            # Backend-free appends were merged and re-verified above. Exact
            # searches keep pre-existing store rows out of the backend feed, so
            # their staged writer still performs the append internally.
            append=bool(plan.output.append and preserve_backend_feed),
            tb=int(plan.prepared_code.tb),
            preserve_backend_feed=preserve_backend_feed,
            original_matrix=plan.prepared_code.matrix,
            rows_verified=True,
        )
        # Backend-free appends were already merged above, so the staged writer
        # sees one unique union and correctly reports zero *new* duplicates.
        # Preserve the merge's overlap telemetry without rescanning or copying
        # either row block. Exact-backend appends leave this mapping empty and
        # retain the store writer's own authoritative metadata.
        next_payload.update(append_disclosure)
        invariant_payload, invariant_rows = next_payload, next_rows

    persist_verified_invariants(
        plan,
        invariants,
        writer=write_store,
        dump_writer=lambda path, _stored: write_native_matrix(str(path), feed.rows),
        seed_output_from_existing=bool(plan.output.append and preserve_backend_feed),
        feed=feed,
    )
    if feed is not invariants and plan.output.dump_vectors_sink is not None:
        store_fields = {key: value for key, value in invariant_payload.items() if key.startswith("codeword_output")}
        return replace(feed, payload=MappingProxyType({**feed.payload, **store_fields}))
    return replace(
        invariants,
        rows=invariant_rows
        if isinstance(invariant_rows, PackedRows)
        else np.ascontiguousarray(invariant_rows, dtype=np.int8),
        payload=MappingProxyType(invariant_payload),
    )


def _find_automorphisms_transport_stage(config: SearchPlan) -> dict[str, object]:
    """Execute the configured native pipeline."""
    if config.call.decompose and config.low_weight.method == "none" and config.exact_backend.effective == "desauto":
        return _defining_rows_components_payload(config)
    if config.vectors is not None and config.exact_backend.effective != "none":
        direct_codeword_rows = config.direct_codeword_rows
        codeword_rows = np.asarray(
            config.vectors if direct_codeword_rows is None else direct_codeword_rows,
            dtype=np.int8,
        )
        auxiliary_value = config.direct_auxiliary_rows
        auxiliary_rows = None if auxiliary_value is None else np.asarray(auxiliary_value, dtype=np.int8)
        invariants = _verified_invariants_from_rows(
            config,
            dict(config.direct_vectors_evidence),
            codeword_rows,
            transport="supplied-vectors",
            # Desauto plans partition supplied rows by rowspace membership.
            rows_verified=config.exact_backend.effective == "desauto",
            auxiliary_rows=auxiliary_rows,
        )
        return _run_verified_exact_backend(config, invariants)[0]
    if config.call.decompose:
        split, _ = direct_sum.plan_split(config)
        if split is not None:
            if config.exact_backend.effective == "desauto":
                assembled = _component_groups_payload(config, split, trigger=None)
                if assembled is not None:
                    return assembled
            return _decomposed_backend_payload(config, direct_sum.decomposed_low_weight(config, split))
        return _bz_first_or_search(config)
    try:
        return _bz_first_or_search(config)
    except RuntimeError as exc:
        recovered = _component_groups_after_desauto_failure(config, exc)
        if recovered is None:
            raise
        return recovered


def _defining_rows_components_payload(config: SearchPlan) -> dict[str, object]:
    """Run Desauto on each component's defining rows without a codeword search.

    Args:
        config: Search plan with defining rows in `vectors`.

    Returns:
        The assembled component payload, or a whole-code result when the
        rows cannot split or component assembly declines. The `direct_sum`
        block records the fallback reason.
    """
    assert config.vectors is not None
    call = config.call
    assert isinstance(call, FindAutomorphismsConfig)
    defining_rows = call.vectors is None and call.store_in is None
    split, reason = direct_sum.split_rows(
        np.asarray(config.vectors),
        int(config.prepared_code.tb),
        config.prepared_code.component_labels if defining_rows else None,
    )
    if split is not None:
        base = {item.name: getattr(call, item.name) for item in fields(call)}
        base.update(
            vectors=None,
            decompose=False,
            max_generators=-1,
            memory_budget_mb=int(config.resources.memory_budget_mb),
            dump_vectors_path=None,
            dump_vectors_sink=None,
        )

        def run(matrix: np.ndarray, _joint: bool, _share: float) -> dict[str, object]:
            # Search component rows and joint candidate copies without decomposition.
            return _find_automorphisms_impl(**nest_kernel_tuning({**base, "matrix": matrix}))

        assembled = _component_groups_payload(config, split, trigger=None, run=run)
        if assembled is not None:
            assembled["direct_sum"]["route"] = "component-defining-rows"  # type: ignore[index]
            return assembled
        reason = (
            "the components are pairwise different local codes of one size and rank: the whole code is the joint run"
        )
    payload = _find_automorphisms_transport_stage(replace(config, call=replace(config.call, decompose=False)))
    payload["direct_sum"] = {
        **direct_sum.direct_sum_summary(config, requested=True),
        "applied": False,
        "reason": reason,
    }
    return payload


def _call_values(plan: SearchPlan) -> dict[str, Any]:
    """The plan's call as the options of a run on another matrix: no supplied rows, no row dump, its memory budget."""
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    base = {item.name: getattr(call, item.name) for item in fields(call)}
    base.update(
        vectors=None,
        memory_budget_mb=int(plan.resources.memory_budget_mb),
        dump_vectors_path=None,
        dump_vectors_sink=None,
    )
    return base


def _component_run(plan: SearchPlan) -> direct_sum.ComponentRun:
    """Run this plan's search and Desauto on one local code under the call's deadline.

    The local search keeps every option of the call except the rows it was
    given, the call-level timeout (the enclosing deadline still applies) and
    the row dump; a joint `decompose=True` run searches the tripled
    representation.
    """
    base = _call_values(plan)
    base["max_generators"] = -1

    def run(matrix: np.ndarray, decompose: bool, low_weight_timeout_sec: float) -> dict[str, object]:
        values = {**base, "matrix": matrix, "decompose": decompose, "low_weight_timeout_sec": low_weight_timeout_sec}
        if decompose:  # a joint run searches each component in the tripled representation
            values["low_weight_representation"] = None
        return _find_automorphisms_impl(**nest_kernel_tuning(values))

    return run


def _component_groups_payload(
    plan: SearchPlan,
    split: direct_sum.DirectSumSplit,
    *,
    trigger: str | None,
    run: direct_sum.ComponentRun | None = None,
) -> dict[str, object] | None:
    """The Desauto result assembled from exact runs on the components (`direct_sum.component_groups`).

    `run` replaces the call's search on each local code (`_component_run`).
    """
    assembled = direct_sum.component_groups(
        split,
        run or _component_run(plan),
        low_weight_timeout_sec=float(plan.resources.low_weight_timeout_sec),
        blocks=_plan_block_constraint(plan),
        summary=direct_sum.direct_sum_summary(plan, requested=plan.call.decompose),
        trigger=trigger,
    )
    if assembled is None:
        return None
    payload, certified = assembled
    payload.update(
        backend="desauto",
        desauto_invariant_rows_source="direct-sum-component-groups",
        desauto_invariant_rows_complete=certified,
        desauto_invariant_rows_span_input_rank=True,
        desauto_invariant_metric="hamming",
        desauto_invariant_rows_scope=direct_sum.DIRECT_SUM_COMPONENT_GROUPS_SCOPE,
    )
    return payload


def _component_groups_after_desauto_failure(plan: SearchPlan, failure: RuntimeError) -> dict[str, object] | None:
    """Solve a decomposable code by its components after the whole-code Desauto run failed.

    Applies to searches (no supplied rows or stores) whose failure came from
    the Desauto helper; `None` leaves the failure to the caller.
    """
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    if (
        plan.exact_backend.effective != "desauto"
        or plan.vectors is not None
        or call.store_in is not None
        or call.store_out is not None
        or call.dump_vectors_path is not None
        or call.desauto_known_subgroup_cols is not None
        or call.perm_schedule_path is not None
        or (int(call.tb) > 1 and not _plan_block_constraint(plan))
        or not _desauto_helper_failure(failure)
    ):
        return None
    split, _ = direct_sum.plan_split(plan)
    if split is None:
        return None
    trigger = f"whole-code Desauto failed: {_desauto_failure_summary(failure)}"
    return _component_groups_payload(plan, split, trigger=trigger)


def _decomposed_backend_payload(plan: SearchPlan, raw: RawLowWeightResult) -> dict[str, object]:
    """Run the unchanged exact stage on the union of the components' canonical classes."""
    remaining_sec()  # a passed deadline stops before the feed verification and the exact stage
    invariants = _verified_invariants_from_rows(
        plan, raw.payload, raw.rows, transport=raw.transport, rows_verified=raw.rows_verified
    )
    if plan.exact_backend.effective == "none":
        return _backend_free_generated_payload(plan, invariants)
    payload, lw_payload, rows = _generated_backend_payload(
        plan, invariants, desauto_vector_retry=False, native_lw_mode=plan.low_weight.native_method
    )
    _annotate_exact_backend_payload(
        payload, lw_payload, plan=plan, vectors_generated=rows, low_weight_representation=None
    )
    payload["direct_sum"] = dict(cast(Mapping[str, object], lw_payload["direct_sum"]))
    direct_sum.annotate_isomorphism_classes(payload, lw_payload.get("components"))
    return payload


def _find_automorphisms_result_contract_stage(
    payload: object,
    *,
    config: SearchPlan | None = None,
) -> dict[str, object]:
    """Attach route-independent search evidence and check the public contract."""
    if not isinstance(payload, dict):
        return require_automorphism_result(payload)

    result = require_automorphism_result(payload)
    if config is not None and config.resources.memory_budget_defaulted:
        _disclose_defaulted_memory_budget(result)
    if config is not None:
        result.setdefault(
            "direct_sum",
            direct_sum.direct_sum_summary(config, requested=config.call.decompose),
        )
    raw_tb = int(config.prepared_code.tb) if config is not None else _safe_payload_value(result, "tb", 1)
    tb = raw_tb if type(raw_tb) is int and raw_tb > 0 else 1
    if "resolved_weight_metric" not in result:
        _attach_resolved_headline_weight_metric(result, tb=tb)
    result.setdefault(
        "lw_search_representation",
        _raw_low_weight_search_representation(tb),
    )
    if config is not None:
        _stamp_completion_policy(result, config.low_weight.completion_policy)
        if config.low_weight.method == "none":
            result["low_weight_method"] = "none"
            result["low_weight_used"] = False
    if config is not None and str(config.exact_backend.effective) == "desauto":
        block_constraint_applied = resolve_block_constraint(
            config.call.add_b,
            tb=int(config.prepared_code.tb),
            backend=str(config.exact_backend.effective),
        )
        _finalize_desauto_generators_and_order(
            config.prepared_code.matrix,
            result,
            tb=int(config.prepared_code.tb),
            block_constraint_applied=bool(block_constraint_applied),
            input_basis=config.prepared_code.basis,
            input_pivots=config.prepared_code.pivots,
            supplied_rows_stabilizer=bool(getattr(config.call, "supplied_rows_stabilizer", False)),
            intersect_code_rowspace=str(getattr(config.call, "desauto_mode", "code") or "code") == "matrix",
        )
        source = str(result.get("desauto_invariant_rows_source", "") or "")
        if not source:
            source = (
                _desauto_source_for_direct_vectors(store_in=config.call.store_in)
                if config.vectors is not None
                else _low_weight_method_label(config.low_weight.method)
            )
        span_evidence = result.get("desauto_invariant_rows_span_input_rank")
        if span_evidence is None:
            span_evidence = (
                _invariant_rows_span_input_rank(
                    config.prepared_code.matrix,
                    config.vectors,
                    input_basis=config.prepared_code.basis,
                    input_pivots=config.prepared_code.pivots,
                )
                if config.vectors is not None
                else bool(result.get("completion_spans_input_rank", False))
            )
        _annotate_desauto_invariant_scope(
            result,
            backend_effective=config.exact_backend.effective,
            source=source,
            invariant_rows_complete=bool(result.get("desauto_invariant_rows_complete", False)),
            invariant_rows_span_input_rank=bool(span_evidence),
            invariant_metric=str(result.get("desauto_invariant_metric", "") or ""),
            invariant_rows_scope=str(result.get("desauto_invariant_rows_scope", "") or ""),
            tb=int(config.prepared_code.tb),
            block_constraint_applied=bool(block_constraint_applied),
        )
    # Reapply the requested diagnostics level after invariant feeds or
    # per-side reporters update auxiliary views.
    if config is not None:
        attach_diagnostics_level(result, config.transport.diagnostics)
        # And the last word on the evidence behind them: an automorphism
        # result is a certificate, so this states `certified` on every
        # route.
        attach_validation_level(result, config.transport.validation)
    return result


def _find_automorphisms_impl(
    matrix: np.ndarray,
    *,
    vectors: np.ndarray | None = None,
    desauto_path: str | None = None,
    desauto_base_size: int = 0,
    timeout_sec: float = 0.0,
    desauto_vector_retry: bool | None = None,
    backend: str = "desauto",
    tmp_dir: str | None = None,
    seed: int = DEFAULT_SEED,
    completion_mode: str | None = None,
    max_exhaustive_rows: int | None = None,
    max_vectors: int | None = None,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    low_weight_timeout_sec: float | None = None,
    threads: int = 0,
    worker_thread_budget: int | None = None,
    tb: int = 1,
    # `None` derives the block-identity constraint from `tb` (off at tb=1, on at
    # tb>1); an explicit bool is honored. See `resolve_block_constraint`.
    add_b: bool | None = None,
    add_b_to_checks: bool = False,
    low_weight_method: str | None = "random-ge",
    low_weight_representation: str = "tripled",
    memory_budget_mb: int = 0,
    profile: bool = False,
    progress: bool | None = None,
    diagnostics: str | None = None,
    max_generators: int = -1,
    dump_vectors_path: str | None = None,
    dump_vectors_sink: InvariantRowSink | None = None,
    stern_params: dict[str, Any] | None = None,
    stern_seed_count: int | None = None,
    random_ge_params: dict[str, Any] | None = None,
    low_weight_class_count: int = 0,
    store_in: str | Path | None = None,
    store_validate: bool = True,
    store_class_count: int = 0,
    store_out: str | Path | None = None,
    store_format: str = "auto",
    store_append: bool = False,
    supplied_rows_stabilizer: bool = False,
    decompose: bool = False,
    engine_options: Mapping[str, Any] | None = None,
    prepared_code: PreparedCode | None = None,
) -> dict[str, object]:
    """Run the automorphism pipeline on the internal option vocabulary.

    `find_automorphisms` is the public entry point. Internal callers that
    feed rows produced by their own search use `low_weight_method="external"`,
    which may complete those rows; that method is reserved for this function.
    An in-process consumer of the final invariant rows passes
    `dump_vectors_sink` instead of a `dump_vectors_path` file. A caller that
    already prepared `matrix` passes it as `prepared_code` (whose `matrix`
    is `matrix` itself), and its reduction is reused.
    `desauto_vector_retry` None (auto) retries Desauto with more vectors
    unless `low_weight_method="none"`; an explicit True with `"none"` raises.
    """
    tmp_dir = scratch_dir(tmp_dir)
    values = dict(locals())
    del values["prepared_code"]
    started = time.perf_counter()
    config: SearchPlan | None = None
    timed_out: str | None = None
    # `timeout_sec` is one deadline for the whole call, from configuration to
    # the validated result; the call that sets it reports its expiry. Stores
    # are published only after the final deadline check.
    with own_deadline(timeout_sec) as own, publication_boundary() as publications:
        try:
            config = _find_automorphisms_configuration_stage(values, prepared_code=prepared_code)
            payload = _find_automorphisms_result_contract_stage(
                _find_automorphisms_transport_stage(config), config=config
            )
            if payload.get("status") == "ok":
                remaining_sec()
                publications.commit()
        except DeadlineExceeded as exc:
            if config is not None:
                exc.evidence["direct_sum"] = direct_sum.direct_sum_summary(config, requested=config.call.decompose)
            if not own:
                raise  # the enclosing caller owns the deadline
            timed_out = str(exc)
    if timed_out is not None:
        payload = _find_automorphisms_result_contract_stage(timeout_payload(timed_out, timeout_sec), config=config)
    if config is not None:
        enforce_completion_policy(payload, policy=config.low_weight.completion_policy)
    payload["time_total_sec"] = time.perf_counter() - started
    return payload


def _backend_free_terminal_payload(
    invariants: VerifiedInvariantSet,
    *,
    low_weight_method: str,
    budget: dict[str, object],
    low_weight_used: bool,
    explicit_keys: frozenset[str],
) -> dict[str, object]:
    """Publish the `backend="none"` result for one settled invariant set."""
    payload = dict(invariants.payload)
    payload["backend"] = "none"
    # The method that produced the rows when the stage names one (certification or the enumeration), else the request.
    payload["low_weight_method"] = payload.get("low_weight_method") or low_weight_method
    _attach_low_weight_budget(
        payload,
        budget=budget,
        low_weight_used=low_weight_used,
        explicit_keys=explicit_keys,
    )
    return payload


def _plan_block_constraint(plan: SearchPlan) -> bool:
    """Whether the plan's exact search applies the block-identity constraint."""
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    return bool(resolve_block_constraint(call.add_b, tb=plan.prepared_code.tb, backend=plan.exact_backend.effective))


def _verified_generated_feed(
    plan: SearchPlan,
    lw_payload: dict[str, object],
    rows: np.ndarray | PackedRows,
    *,
    transport: str,
    rows_verified: bool,
    incomplete_helper: str | None,
    source_counts: tuple[Mapping[str, int] | None, str] = (None, ""),
) -> VerifiedInvariantSet:
    """Prepare rows generated in Python as the exact backend's feed and verify them.

    `source_counts` is the source histogram an in-process exhaustive
    enumeration of the same rowspace counted (`native_exhaustive_counts`).
    """
    if str(plan.exact_backend.effective) == "desauto":
        lw_payload, rows = _prepare_desauto_invariant_feed(
            plan.prepared_code.matrix,
            lw_payload,
            rows,
            tb=int(plan.prepared_code.tb),
            memory_budget_mb=int(plan.resources.memory_budget_mb),
            block_constraint_applied=_plan_block_constraint(plan),
            input_basis=plan.prepared_code.basis,
        )
    if (
        incomplete_helper is not None
        and plan.exact_backend.effective != "none"
        and not bool(lw_payload.get("desauto_invariant_rows_complete", False))
    ):
        _mark_incomplete_external_low_weight_used(lw_payload, helper_name=incomplete_helper)
    remaining_sec()  # a passed deadline stops before the feed verification and the exact stage
    return _verified_invariants_from_rows(
        plan, lw_payload, rows, transport=transport, rows_verified=rows_verified, source_counts=source_counts
    )


def _backend_free_generated_payload(plan: SearchPlan, invariants: VerifiedInvariantSet) -> dict[str, object]:
    """The terminal payload of a generation-only plan (`backend="none"`)."""
    return _backend_free_terminal_payload(
        _persist_verified_invariant_set(plan, invariants),
        low_weight_method=plan.low_weight.method,
        budget=plan.low_weight.budget,
        low_weight_used=plan.low_weight_used,
        explicit_keys=plan.low_weight.explicit_budget_keys,
    )


def _generated_backend_payload(
    plan: SearchPlan,
    invariants: VerifiedInvariantSet,
    *,
    desauto_vector_retry: bool,
    native_lw_mode: str,
    generation_started: float | None = None,
) -> tuple[dict[str, object], dict[str, object], np.ndarray | PackedRows]:
    """Run the exact backend over generated rows; returns `(payload, lw_payload, rows)`.

    `generation_started` is when the row generation began: the time up to the
    exact backend is reported as `time_heuristic_sec`.
    """
    generation_sec = None if generation_started is None else time.perf_counter() - generation_started
    payload, backend_invariants = _run_verified_exact_backend(
        plan, invariants, desauto_vector_retry=desauto_vector_retry
    )
    if generation_sec is not None:
        payload["time_heuristic_sec"] = generation_sec
    lw_payload = dict(backend_invariants.payload)
    lw_mode = plan.low_weight.method
    payload["lw_mode_requested"] = lw_mode
    payload["low_weight_method"] = lw_payload.get("low_weight_method", _low_weight_method_label(lw_mode))
    payload["method_family"] = lw_payload.get("method_family", _low_weight_method_family(lw_mode))
    payload["native_lw_mode"] = lw_payload.get("native_lw_mode", native_lw_mode)
    return payload, lw_payload, backend_invariants.rows


# A closure re-solve starts only when the time left holds this many times
# the first exact stage, plus a second.
_CLOSURE_RESOLVE_FACTOR = 3.0


# Failures an optional stage (closure, a certified solve after the sampler,
# seeded BZ) records instead of raising: the result it would replace stands.
_OPTIONAL_STAGE_ERRORS = (RuntimeError, MemoryError, OSError, subprocess.TimeoutExpired)


def _plan_persists(plan: SearchPlan) -> bool:
    """Whether the plan's exact stage stages a store or a row dump, which a second solve would stage again."""
    output = plan.output
    return bool(output.output_path is not None or output.dump_vectors_path or output.dump_vectors_sink is not None)


def _group_holds(generators: list[list[int]], others: list[list[int]], degree: int) -> bool:
    """Whether the group of `generators` contains every permutation of `others` (equal orders of the join)."""
    from .certification import _subgroup_order_entry_limit
    from .graph_automorphism_backends import _perm_group_order_from_generators

    limit = _subgroup_order_entry_limit()
    if not generators:
        return False
    own, own_capped = _perm_group_order_from_generators(generators, degree, max_permutation_entries=limit)
    joined, joined_capped = _perm_group_order_from_generators(
        generators + others, degree, max_permutation_entries=limit
    )
    return not (own_capped or joined_capped) and int(joined) == int(own)


def _with_orbit_closure(
    plan: SearchPlan,
    invariants: VerifiedInvariantSet,
    generation_payload: Mapping[str, object],
    solved: tuple[dict[str, object], dict[str, object], np.ndarray | PackedRows],
    *,
    transport: str,
    backend_sec: float,
    desauto_vector_retry: bool,
    native_lw_mode: str,
    generation_started: float,
) -> tuple[dict[str, object], dict[str, object], np.ndarray | PackedRows]:
    """Close uncertified sampler rows under the known automorphisms and solve the closed set.

    The known automorphisms are the solved group and the defining-row group
    (with the uniform axis maps on the tripled layout). The rows are closed
    until no image is new (`close_rows`); when that added rows, the closed set
    is verified like any feed (its classes may now reach their counted sizes)
    and solved again. The closed set is invariant under every applied
    automorphism, so the new group contains the old one; the old result is
    kept when the closure or its solve does not fit.
    """
    from .orbit_closure import CLOSURE_MAX_BYTES, close_rows, defining_group
    from .search_policy import current_policy

    payload, lw_payload, vectors = solved
    if (
        not current_policy().orbit_closure
        or invariants.invariant_rows_complete
        or not invariants.invariant_rows_span_input_rank
        or payload.get("status") != "ok"
        or payload.get("generators_preserve_original_code") is not True
        or plan.exact_backend.effective == "none"
        or not isinstance(invariants.rows, PackedRows)
        or not len(invariants.rows)
        # The first solve already staged its store or dump; a re-solve would stage it twice.
        or _plan_persists(plan)
    ):
        return solved
    started = time.perf_counter()
    record: dict[str, object] = {"applied": True, "rows_before": int(len(invariants.rows))}
    payload["orbit_closure"] = record
    order_before = payload.get("order")
    record["order_before"] = str(order_before)
    left = remaining_sec()
    try:
        with call_deadline(None if left is None else left / 2.0):
            seed = defining_group(
                plan.prepared_code.matrix,
                tb=int(plan.prepared_code.tb),
                threads=int(plan.resources.effective_threads),
                tmp_dir=plan.call.tmp_dir,
            )
            searched = [list(map(int, g)) for g in cast("list[list[int]]", payload.get("generators") or [])]
            # The solved group maps the rows onto themselves: when it already
            # holds the defining-row group, the rows are closed.
            if not seed or _group_holds(searched, seed, int(plan.prepared_code.cols)):
                record.update(
                    status="contained", seed_generators=len(seed or []), time_sec=time.perf_counter() - started
                )
                return solved
            closure = close_rows(
                invariants.rows,
                searched + list(seed),
                max_bytes=min(CLOSURE_MAX_BYTES, int(plan.resources.memory_budget_bytes) // 4),
            )
    except DeadlineExceeded:
        record.update(status="skipped", reason="the closure did not fit in half the time left")
        return solved
    except _OPTIONAL_STAGE_ERRORS as exc:
        remaining_sec()  # the caller's own deadline propagates
        record.update(status="skipped", reason=f"the closure failed: {type(exc).__name__}: {str(exc)[:200]}")
        return solved
    record.update(closure.disclosure(), seed_generators=len(seed or []))
    if not closure.added or not closure.complete:
        record["status"] = "unchanged" if closure.complete else "stopped"
        record["time_sec"] = time.perf_counter() - started
        return solved
    left = remaining_sec()
    if left is not None and left < _CLOSURE_RESOLVE_FACTOR * backend_sec + 1.0:
        record.update(status="skipped", reason="the re-solve did not fit in the time left")
        return solved
    try:
        with call_deadline(None if left is None else left / 2.0):
            closed = _verified_generated_feed(
                plan,
                dict(generation_payload),
                closure.rows,
                transport=transport,
                rows_verified=False,
                incomplete_helper=None,
            )
            again = _generated_backend_payload(
                plan,
                closed,
                desauto_vector_retry=desauto_vector_retry,
                native_lw_mode=native_lw_mode,
                generation_started=generation_started,
            )
    except DeadlineExceeded:
        record.update(status="skipped", reason="the re-solve did not fit in half the time left")
        return solved
    except _OPTIONAL_STAGE_ERRORS as exc:
        # The re-solve is optional: the first solve stands, and the failure is recorded.
        remaining_sec()  # the caller's own deadline propagates
        record.update(status="skipped", reason=f"the re-solve failed: {str(exc)[:200]}")
        return solved
    new_payload = again[0]
    order_after = new_payload.get("order")
    try:
        grew = int(str(order_after)) >= int(str(order_before))
    except ValueError:
        grew = False
    if new_payload.get("status") != "ok" or not grew:
        record.update(status="rejected", order_after=str(order_after))
        return solved
    record.update(
        status="closed",
        order_after=str(order_after),
        certified=closed.invariant_rows_complete,
        time_sec=time.perf_counter() - started,
    )
    new_payload["orbit_closure"] = record
    return again


def _join_saturated_classes(
    plan: SearchPlan,
    payload: dict[str, object],
    lw_payload: Mapping[str, object],
    rows: np.ndarray | PackedRows,
) -> None:
    """Join an uncertified sampler's annotated group with the group of its saturated classes.

    A search that was cut, or that kept classes beyond those it watched,
    solves classes that may miss rows; the classes that had passed the stop
    give a group at least as large (`seed_join.join_saturated_classes`),
    recorded in the result as `saturated_classes_join`. It runs on the
    annotated result, as the defining-row seed join does, so a joined group
    keeps its own scope.
    """
    from .orbit_closure import CLOSURE_MAX_BYTES
    from .seed_join import join_saturated_classes

    prepared = plan.prepared_code
    if plan.exact_backend.effective == "none" or prepared.basis is None or _plan_persists(plan):
        return
    join_saturated_classes(
        payload,
        lw_payload,
        rows,
        prepared.matrix,
        tb=int(prepared.tb),
        basis=prepared.basis,
        pivots=prepared.pivots,
        max_bytes=min(CLOSURE_MAX_BYTES, int(plan.resources.memory_budget_bytes) // 4),
        threads=int(plan.resources.effective_threads),
        tmp_dir=plan.call.tmp_dir,
    )


def _annotate_exact_backend_payload(
    payload: dict[str, object],
    lw_payload: dict[str, object],
    *,
    plan: SearchPlan,
    vectors_generated: np.ndarray | PackedRows,
    low_weight_representation: str | None,
    carry_keys: tuple[str, ...] = (),
) -> None:
    """Stamp the shared external-generation provenance onto an exact result.

    Every generation-then-backend route copies the same codeword output and
    feed evidence, optionally records the lifted search
    representation, carries route-specific keys, and then attaches the budget,
    validated generators, native order, and invariant scope in that fixed order.
    """
    matrix_bin = plan.prepared_code.matrix
    tb = int(plan.prepared_code.tb)
    block_constraint_applied = _plan_block_constraint(plan)
    merge_generation_payload(payload, lw_payload)
    _copy_codeword_output_payload_keys(payload, lw_payload)
    _copy_desauto_feed_evidence(payload, lw_payload)
    if low_weight_representation is not None:
        payload["lw_search_representation"] = low_weight_representation
        payload["lw_rows_lifted_to_tripled"] = True
    for key in carry_keys:
        if key in lw_payload:
            payload[key] = lw_payload[key]
    payload.setdefault("vectors_input_rows", int(vectors_generated.shape[0]))
    _attach_low_weight_budget(
        payload,
        budget=plan.low_weight.budget,
        low_weight_used=plan.low_weight_used,
        explicit_keys=plan.low_weight.explicit_budget_keys,
    )
    _finalize_desauto_generators_and_order(
        matrix_bin,
        payload,
        tb=tb,
        block_constraint_applied=block_constraint_applied,
        input_basis=plan.prepared_code.basis,
        input_pivots=plan.prepared_code.pivots,
        supplied_rows_stabilizer=bool(getattr(plan.call, "supplied_rows_stabilizer", False)),
        intersect_code_rowspace=str(getattr(plan.call, "desauto_mode", "code") or "code") == "matrix",
    )
    _annotate_desauto_invariant_scope(
        payload,
        backend_effective=plan.exact_backend.effective,
        source=_low_weight_method_label(plan.low_weight.method),
        invariant_rows_complete=bool(lw_payload.get("desauto_invariant_rows_complete", False)),
        invariant_rows_span_input_rank=_reported_or_computed_invariant_span(
            lw_payload,
            plan.prepared_code,
            vectors_generated,
        ),
        invariant_metric=str(lw_payload.get("desauto_invariant_metric", "") or ""),
        invariant_rows_scope=str(lw_payload.get("desauto_invariant_rows_scope", "") or ""),
        tb=tb,
        block_constraint_applied=block_constraint_applied,
    )


def _minimal_certified_feed(plan: SearchPlan, invariants: VerifiedInvariantSet) -> VerifiedInvariantSet:
    """Certified complete classes reduced to the minimal words of the classes that raise the rank.

    The certificate rests on the complete classes, which were verified
    first; the exact stage then needs only an invariant set that spans the
    code, and the minimal words of whole classes are one
    (`minimal_words`): every exact backend returns the same group on it.
    Rows no exact backend consumes (a generation-only plan), supplied
    auxiliary rows, a store or a row dump the caller asked for keep the
    certified classes as they are, as does a set the reduction would not
    shrink. `invariants.payload["minimal_word_feed"]` records it.
    """
    from .minimal_words import minimal_rank_building_feed

    basis = plan.prepared_code.basis
    # An exact backend consumes the rows: Desauto here, or a graph backend through the row sink.
    exact_consumer = plan.exact_backend.effective != "none" or plan.output.dump_vectors_sink is not None
    if (
        not exact_consumer
        or not invariants.invariant_rows_complete
        or not invariants.invariant_rows_span_input_rank
        or basis is None
        or invariants.auxiliary_rows is not None
        or plan.output.output_path is not None
        or plan.output.dump_vectors_path
    ):
        return invariants
    rank = int(np.asarray(basis).shape[0])
    cols = int(np.asarray(basis).shape[1])
    if len(invariants.rows) <= rank:
        return invariants  # a feed of `rank` rows is already as small as any spanning set
    # The reduction holds the dense parity checks, (cols - rank) x cols bytes: past a quarter of the call's budget the
    # certified classes go to the exact stage as they are.
    if (cols - rank) * cols > int(plan.resources.memory_budget_bytes) // 4:
        return invariants
    rows = (
        invariants.rows
        if isinstance(invariants.rows, PackedRows)
        else PackedRows.from_dense(np.asarray(invariants.rows, dtype=np.uint8))
    )
    started = time.perf_counter()
    left = remaining_sec()
    try:
        # Optional: within a quarter of the call's budget and, under a timer, of the time left; past either, or on a
        # MemoryError, the certified classes go to the exact stage as they are.
        with call_deadline(None if left is None else left / 4.0):
            reduced = minimal_rank_building_feed(
                rows,
                np.asarray(basis),
                class_weights=rows.hamming_weights(),
                max_bytes=int(plan.resources.memory_budget_bytes) // 4,
            )
    except (MemoryError, DeadlineExceeded) as exc:
        remaining_sec()  # the call's own deadline propagates
        skipped = {"applied": False, "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}
        return replace(invariants, payload=MappingProxyType({**dict(invariants.payload), "minimal_word_feed": skipped}))
    if reduced is None or len(reduced[0]) == len(rows):
        return invariants
    feed, disclosure = reduced
    disclosure["time_sec"] = time.perf_counter() - started
    payload = {**dict(invariants.payload), "minimal_word_feed": disclosure}
    return replace(invariants, rows=feed, payload=MappingProxyType(payload))


def _bz_generated_payload(
    plan: SearchPlan,
    lw_payload: dict[str, object],
    rows: PackedRows,
    *,
    generation_started: float,
    transport: str = BZ_TRANSPORT,
    rows_verified: bool = True,
) -> dict[str, object]:
    """Verify certified rows (BZ, or the count), which certify their classes on the code itself, and solve them."""
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    _annotate_low_weight_payload(lw_payload, requested_lw_mode=plan.low_weight.method, native_lw_mode="external")
    lw_payload["low_weight_method"] = COUNT_LW_MODE if transport == COUNT_TRANSPORT else BZ_LW_MODE
    remaining_sec()  # a passed deadline stops before the feed preparation
    invariants = _verified_generated_feed(
        plan,
        lw_payload,
        rows,
        transport=transport,
        rows_verified=rows_verified,
        incomplete_helper="count" if transport == COUNT_TRANSPORT else "BZ",
    )
    invariants = _minimal_certified_feed(plan, invariants)
    if plan.exact_backend.effective == "none":
        return _backend_free_generated_payload(plan, invariants)
    payload, lw_payload, vectors_generated = _generated_backend_payload(
        plan,
        invariants,
        desauto_vector_retry=bool(call.desauto_vector_retry),
        native_lw_mode="external",
        generation_started=generation_started,
    )
    _annotate_exact_backend_payload(
        payload,
        lw_payload,
        plan=plan,
        vectors_generated=vectors_generated,
        low_weight_representation=None,
        carry_keys=("bz_certificate", "count_certificate", "css_bz_certificate", "minimal_word_feed"),
    )
    return payload


_REUSE_MIN_SEC = 0.5
"""Least sampler time left over for a BZ run seeded with the sampler's rows."""


def _sampler_bound_counts(lw_payload: Mapping[str, object]) -> dict[int, int] | None:
    """The sampler's class sizes a valid `sampler_bound` describes, taken before any row joins them."""
    bound = lw_payload.get("sampler_bound")
    if not isinstance(bound, Mapping) or bound.get("valid") is not True:
        return None
    frontier = int(cast(int, bound.get("frontier_weight") or 0))
    counts = cast("Mapping[object, object]", lw_payload.get("weight_counts") or {})
    return {int(cast(int, w)): int(cast(int, c)) for w, c in counts.items() if 0 < int(cast(int, w)) <= frontier}


def _recheck_sampler_bound(
    payload: dict[str, object], counts: dict[int, int] | None, rows: np.ndarray | PackedRows, *, tb: int
) -> None:
    """Void `payload["sampler_bound"]` when the returned rows lost a class size it covers.

    The bound counts trials only, so rows that joined after the sampler (BZ's
    partial classes, a seeded BZ run, the orbit closure) never enter it; they
    are codewords, so on the bound's event the returned classes up to its
    frontier still hold at least the sampler's sizes. A later stage that
    dropped rows invalidates the bound on the returned rows.
    """
    bound = payload.get("sampler_bound")
    if counts is None or not isinstance(bound, dict) or bound.get("valid") is not True:
        return
    weights = (
        _block_support_row_weights(rows, int(tb))
        if int(tb) > 1
        else (rows.hamming_weights() if isinstance(rows, PackedRows) else np.asarray(rows, dtype=np.int64).sum(axis=1))
    )
    values, sizes = np.unique(np.asarray(weights, dtype=np.int64), return_counts=True)
    final = dict(zip(values.tolist(), sizes.tolist(), strict=True))
    if all(int(final.get(w, 0)) >= c for w, c in counts.items()):
        return
    payload["sampler_bound"] = {
        **bound,
        "valid": False,
        "invalid_reason": "feed-retention",
        "miss_probability_bound": 1.0,
        "target_reached": False,
    }


def _reuse_bz_work(
    plan: SearchPlan,
    lw_payload: dict[str, object],
    rows: np.ndarray | PackedRows,
    *,
    generation_started: float,
) -> tuple[dict[str, object] | None, np.ndarray | PackedRows]:
    """Reuse the certification attempt's work in a sampler's feed, and the sampler's rows in BZ.

    Only after an uncertified attempt in this call. The classes the stopped
    BZ run enumerated completely (every codeword up to its bound) join the
    sampler's rows. BZ then runs again with the sampler's rows (verified
    codewords) beside the defining rows, so its target starts at the
    sampler's frontier: without a timer within `bz_max_combinations` of its
    own, under one only when the sampler stopped with at least
    `_REUSE_MIN_SEC` of its cutoff left, in that time; a certificate still
    rests on BZ's own enumeration. Returns `(certified payload or None, rows)`.
    """
    from .certification_first import attempt_combinations, attempt_meta, frontier_weight, partial_classes
    from .completion import _packed_membership_mask
    from .search_policy import current_policy

    matrix = plan.prepared_code.matrix
    # [X|Z] rows are certified on their lift, whose partial classes are tripled rows: no seeded rerun there.
    entry = None if int(plan.prepared_code.tb) == 2 else partial_classes(matrix)
    if entry is None or not current_policy().bz_reuse:
        return None, rows
    weight, exact = entry
    record: dict[str, object] = {"partial_certified_weight": int(weight), "partial_rows": int(len(exact))}
    lw_payload["bz_reuse"] = record
    # Optional: a failure here (memory, say) keeps the sampler's rows as they are.
    try:
        packed = rows if isinstance(rows, PackedRows) else PackedRows.from_dense(np.asarray(rows, dtype=np.uint8))
        if len(exact):
            merged = PackedRows.concat([exact, packed], int(packed.cols))
            _keys, first = np.unique(merged.void_keys(), return_index=True)
            merged = merged[np.sort(first)]
            record["partial_rows_added"] = int(len(merged) - len(packed))
            packed = merged
    except _OPTIONAL_STAGE_ERRORS as exc:
        record["merge_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return None, rows
    if len(exact):
        rows = packed
    cutoff = float(plan.resources.low_weight_timeout_sec)
    left = remaining_sec()
    timed = cutoff > 0.0 or left is not None
    leftover_opt: float | None = cutoff - (time.perf_counter() - generation_started) if cutoff > 0.0 else None
    if left is not None:
        # The exact stage keeps at least two thirds of the call's time left.
        leftover_opt = left / 3.0 if leftover_opt is None else min(leftover_opt, left / 3.0)
    leftover = 0.0 if leftover_opt is None else leftover_opt
    if timed:
        record["sampler_time_left_sec"] = max(0.0, leftover)
    if (timed and leftover < _REUSE_MIN_SEC) or plan.prepared_code.basis is None or _plan_persists(plan):
        return None, rows
    # The rerun shares the attempt's cap: it may enumerate what the attempt left of it, at least one combination.
    cap = current_policy().bz_cap(timed=timed)
    max_combinations = max(cap - attempt_combinations(matrix), 1) if cap > 0 else 0
    attempt_stop, attempt_target, attempt_projected, attempt_rate = attempt_meta(matrix)
    effective_rate = attempt_rate if attempt_rate > 0.0 else 4.0e9 * max(1, int(plan.resources.effective_threads))
    infeasible_under_rerun_budget = attempt_stop == "combination-limit" or (
        attempt_stop == "projected-over-budget"
        and (
            (max_combinations > 0 and attempt_projected > float(max_combinations))
            or (not timed and max_combinations > 0)
            or (timed and attempt_projected > 2.0 * effective_rate * max(leftover, 0.0))
        )
    )
    if (
        infeasible_under_rerun_budget
        and isinstance(attempt_target, int)
        and attempt_target > 0
        and int(cast(int, plan.call.low_weight_class_count)) == 0
    ):
        # If the first attempt already proved `attempt_target` infeasible under the rerun's remaining combination or
        # time budget and the sampler did not lower the rank frontier below it, seeding BZ cannot certify.
        seed_frontier = frontier_weight(packed, packed.hamming_weights(), int(plan.prepared_code.rank or 0))
        if seed_frontier is None or seed_frontier >= attempt_target:
            record["seeded_skipped"] = "frontier-unchanged"
            return None, rows
    record["seeded_max_combinations"] = max_combinations
    started = time.perf_counter()
    try:
        seeds = packed[packed.nonzero()]
        members = _packed_membership_mask(
            plan.prepared_code.basis, tuple(int(p) for p in plan.prepared_code.pivots), seeds, None
        )
        seeds = seeds[np.flatnonzero(members)]
        payload, bz_rows = run_bz_feed(
            np.vstack([np.asarray(matrix, dtype=np.int8), seeds.dense()]),
            tb=int(plan.prepared_code.tb),
            threads=int(plan.resources.effective_threads),
            memory_budget_mb=int(plan.resources.memory_budget_mb),
            low_weight_timeout_sec=leftover if timed else 0.0,
            class_count=int(cast(int, plan.call.low_weight_class_count)),
            stop_when_infeasible=True,
            max_combinations=max_combinations,
        )
    except _OPTIONAL_STAGE_ERRORS as exc:
        record["seeded_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return None, rows
    record.update(
        seeded_rows=int(len(seeds)),
        seeded_certified=payload.get("bz_certified") is True,
        seeded_stop_reason=payload.get("low_weight_stop_reason"),
        seeded_combinations=payload.get("bz_combinations"),
        seeded_target_weight=payload.get("bz_target_weight"),
        seeded_time_sec=time.perf_counter() - started,
    )
    if payload.get("bz_certified") is not True:
        return None, rows
    payload["bz_reuse"] = record
    from .certification_first import Attempt

    certified = _solve_certified(
        plan,
        Attempt(payload, bz_rows, BZ_TRANSPORT),
        started=generation_started,
        record=record,
    )
    if certified is None:
        record["seeded_solve"] = "did not fit; the sampler's rows stand"
        return None, rows
    if "sampler_bound" in lw_payload:
        # The sampler's disclosure, as its trials left it, checked against the certified rows returned instead.
        certified["sampler_bound"] = lw_payload["sampler_bound"]
        _recheck_sampler_bound(certified, _sampler_bound_counts(lw_payload), bz_rows, tb=int(plan.prepared_code.tb))
    return certified, rows


def _certification_applies(plan: SearchPlan) -> bool:
    """Whether a search of this plan tries to certify its classes before its sampler runs."""
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    rank = plan.prepared_code.rank
    method = plan.low_weight.method
    return bool(
        bz_first_enabled()
        and plan.vectors is None
        and (method in _RANDOM_GE_LW_MODES or is_stern_ge_mode(method))
        and plan.low_weight.completion_policy != COMPLETION_MODE_OFF
        and int(plan.prepared_code.tb) in (1, 2, 3)
        and plan.prepared_code.basis is not None
        and rank is not None
        and bz_first_rank_applies(int(rank), int(plan.low_weight.budget["max_exhaustive_rows"]))
        and resolve_lw_search_representation(call.low_weight_representation) == LW_SEARCH_REPRESENTATION_TRIPLED
    )


def _solve_certified(
    plan: SearchPlan, attempt: Any, *, started: float, record: dict[str, object] | None = None
) -> dict[str, object] | None:
    """The exact result on certified classes, with all the time the call has left, or `None` when it fails.

    A failing solve (a helper fault, memory) leaves the sampler to decide,
    and a lasting fault (a full disk, say) raises from the sampler's own
    exact stage; the failure is recorded in `record` as
    `certified_solve_error`. A passed call deadline propagates: the call ends
    at its timer. A plan that stages a store or a dump cannot stage it twice,
    so it solves without a fallback.
    """

    def solve() -> dict[str, object]:
        return _bz_generated_payload(
            plan,
            attempt.payload,
            attempt.rows,
            generation_started=started,
            transport=attempt.transport,
            # The side searches' pairs are checked against the code like imported rows.
            rows_verified=attempt.transport != CSS_BZ_TRANSPORT,
        )

    if _plan_persists(plan):
        return solve()
    try:
        payload = solve()
    except _OPTIONAL_STAGE_ERRORS as exc:
        remaining_sec()  # the caller's own deadline propagates
        if record is not None:
            record["certified_solve_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return None
    if payload.get("status") != "ok" or payload.get("order") is None:
        if record is not None:
            record["certified_solve_error"] = f"the exact stage returned status {payload.get('status')!r}"
        return None
    return payload


def _bz_first_attempt(
    plan: SearchPlan,
) -> tuple[dict[str, object] | None, dict[str, object], SearchPlan] | None:
    """Try to certify the classes ahead of the sampler; `None` when the call does not.

    The attempt (CSS-side BZ, BZ, group-reduced BZ, the count:
    `certification_attempt`) runs within its work caps, and under a timer
    within what the side probes left of `BZ_FIRST_SHARE` of the low-weight
    share. Certified classes are solved at once with the time the call has
    left, and the sampler does not run. Returns `(payload, disclosure,
    plan)`: the certified result; or `None` and the plan whose sampler runs
    on the low-weight time the attempt left.
    """
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    if not _certification_applies(plan):
        return None
    # A request the sampler refuses was refused when the plan was made (`refuse_unrunnable_sampler`).
    ran = generation_pipeline.run_certification_attempt(plan)
    if ran is None:
        return None
    attempt, disclosure, started = ran
    # The sampler's remainder is the cutoff less the attempt itself, never
    # less the time a certified solve that did not fit took.
    attempt_spent = time.perf_counter() - started
    if attempt.payload is not None and attempt.rows is not None and attempt.transport is not None:
        certified = _solve_certified(plan, attempt, started=started, record=disclosure)
        if certified is not None:
            return certified, disclosure, plan
        disclosure["certified_solve"] = "the exact stage on the certified classes failed; the sampler ran"
        disclosure["certified"] = False
    return None, disclosure, generation_pipeline.with_low_weight_remainder(plan, attempt_spent)


def _sampler_side_applies(plan: SearchPlan) -> bool:
    """Whether this plan's sampler may run on the dual code instead (`sampler_side`).

    The facade allows it for a classical search at its defaults; here the
    plan must be one whose random-GE sampler runs to its saturation stop on
    every class up to the rank frontier and hands its rows to an exact
    backend, with no store or dump of the code's own rows. A positive
    `low_weight_class_count` watches that many lightest classes of the code
    given, which need not span and are not the dual's: it keeps the code.
    """
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    rank = plan.prepared_code.rank
    budget = plan.low_weight.budget
    return bool(
        sampler_side_enabled()
        and plan.vectors is None
        and int(plan.prepared_code.tb) == 1
        and plan.low_weight.method in _RANDOM_GE_LW_MODES
        and plan.exact_backend.effective != "none"
        and call.store_in is None
        and call.store_out is None
        and call.dump_vectors_path is None
        and call.dump_vectors_sink is None
        and plan.prepared_code.basis is not None
        and rank is not None
        and int(rank) > int(budget["max_exhaustive_rows"])
        and int(budget["trials"]) == 0
        and int(call.low_weight_class_count) == 0
        and resolve_saturation_target(call.random_ge_params, trial_budget=False, fixed_duration=call.fixed_duration)
        > 0.0
    )


def _on_sampler_side(
    plan: SearchPlan,
) -> tuple[SearchPlan, dict[str, object] | None, tuple[dict[str, object], PackedRows] | None]:
    """The plan whose sampler runs, on this plan's code or on its dual, the record of the choice, and any
    already-saturated probe `(payload, rows)` ready for reuse without restarting from trial 0.

    `(plan, None, None)` when the rule does not apply. Otherwise both sides are
    probed (`sampler_side.choose_side`) with the call's own sampler and stop,
    and the search runs from its start on the side chosen (or reuses its
    already-saturated probe rows directly), on the cutoff the probes left.
    """
    from .._linalg.gf2_matmul import GF2MatmulResourceError, gf2_matmul_is_zero
    from ..low_weight.bz_low_weight import dual_admission_bytes
    from ..quantum.css_code import gf2_kernel_basis
    from .certification_first import carry_attempt

    if not _sampler_side_applies(plan):
        return plan, None, None
    call = plan.call
    assert isinstance(call, FindAutomorphismsConfig)
    prepared = plan.prepared_code
    rank, cols = int(cast(int, prepared.rank)), int(prepared.cols)
    started = time.perf_counter()
    if rank >= cols:
        return plan, None, None  # the dual is the zero code
    if dual_admission_bytes(cols) + rank * cols > int(plan.resources.memory_budget_bytes):
        return plan, {"side": "given", "reason": "memory", "rounds": 0, "readings": {}, "probe_sec": 0.0}, None
    try:
        if 2 * rank == cols and gf2_matmul_is_zero(prepared.basis, prepared.basis.T):
            return plan, {"side": "given", "reason": "self-dual", "rounds": 0, "readings": {}, "probe_sec": 0.0}, None
    except GF2MatmulResourceError:
        return plan, {"side": "given", "reason": "memory", "rounds": 0, "readings": {}, "probe_sec": 0.0}, None
    dual = np.asarray(gf2_kernel_basis(prepared.basis, width=cols), dtype=np.int8)
    base = _call_values(plan)
    matrices = {"given": prepared.matrix, "dual": dual}
    target = resolve_saturation_target(call.random_ge_params, trial_budget=False, fixed_duration=call.fixed_duration)
    impl_defaults = function_defaults(_find_automorphisms_impl, exclude="prepared_code")
    probe_options = {
        **{key: impl_defaults[key] for key in search_options._EXACT_BACKEND_OPTIONS if key in impl_defaults},
        "backend": "none",
        "desauto_vector_retry": None,
        "max_generators": -1,
        "max_exhaustive_rows": 0,
        "completion_mode": COMPLETION_MODE_OFF,
        "decompose": False,
        # A trial budget turns the default stop off; the probe keeps the stop the search runs to.
        "random_ge_params": {**dict(call.random_ge_params or {}), "saturationTarget": target},
    }
    saturated_probes: dict[str, tuple[dict[str, object], PackedRows]] = {}

    _PROBE_LW_KEYS = frozenset(
        {
            "status",
            "weight_counts",
            "weight_count_metric",
            "tb_weight_counts",
            "tb_weight_count_metric",
            "hamming_weight_counts",
            "retained_weight_classes",
            "requested_threads",
            "resolved_threads",
            "effective_threads",
            "params",
            "native_params",
            "random_ge_pair_scan",
            "completion_exact",
            "completion_mode",
            "completion_truncated",
            "result_truncated",
        }
    )

    def probe(side: str, trials: int, seconds: float) -> dict[str, object]:
        sink = InvariantRowSink()
        values = {**base, **probe_options, "matrix": matrices[side], "trials": trials, "dump_vectors_sink": sink}
        values["low_weight_timeout_sec"] = seconds
        with sampler_side(False), bz_first(False):
            payload = _find_automorphisms_impl(**nest_kernel_tuning(values))
        if (
            payload.get("status") == "ok"
            and payload.get("low_weight_stop_reason") == "saturated"
            and sink.rows is not None
            and sink.auxiliary_rows is None
        ):
            packed = (
                sink.rows
                if isinstance(sink.rows, PackedRows)
                else PackedRows.from_dense(np.ascontiguousarray(sink.rows, dtype=np.uint8))
            )
            lw_only = {
                k: v for k, v in payload.items() if k in _PROBE_LW_KEYS or k.startswith(("low_weight_", "saturation_"))
            }
            saturated_probes[side] = (lw_only, packed)
        return payload

    cutoff = float(plan.resources.low_weight_timeout_sec)
    try:
        record = choose_side(probe, {"given": rank, "dual": cols - rank}, cutoff_sec=low_weight_share(cutoff))
    except _OPTIONAL_STAGE_ERRORS as exc:
        # A probe that cannot run (a memory refusal, say) decides nothing: the search runs where it would have,
        # and reports its own refusal.
        remaining_sec()  # the caller's own deadline propagates
        failure = f"{type(exc).__name__}: {str(exc)[:200]}"
        record = {"side": "given", "reason": "probe-failed", "rounds": 0, "readings": {}, "error": failure}
    record["probe_sec"] = time.perf_counter() - started
    remainder = generation_pipeline.with_low_weight_remainder(plan, cast(float, record["probe_sec"]))
    chosen_side = str(record["side"])
    reusable = saturated_probes.get(chosen_side) if record.get("reason") == "saturated" else None
    if chosen_side == "given":
        return remainder, record, reusable
    values = {
        **function_defaults(_find_automorphisms_impl, exclude="prepared_code"),
        **nest_kernel_tuning(
            {**base, "matrix": dual, "low_weight_timeout_sec": float(remainder.resources.low_weight_timeout_sec)}
        ),
    }
    chosen = _find_automorphisms_configuration_stage(values)
    carry_attempt(prepared.matrix, chosen.prepared_code.matrix)
    return chosen, record, reusable


def _bz_first_or_search(plan: SearchPlan) -> dict[str, object]:
    """The certified result of a search, or its sampler's result after an uncertified attempt.

    The sampler runs on the plan's code or on its dual (`_on_sampler_side`);
    the payload names the choice as `sampler_side`. The low-weight stage of
    such a search began with the attempt: `time_heuristic_sec` counts the
    attempt and the side rounds with the rows' generation.
    """
    started = time.perf_counter()
    attempt = _bz_first_attempt(plan)
    disclosure: dict[str, object] | None = None
    if attempt is not None:
        payload, disclosure, plan = attempt
        if payload is not None:
            payload["bz_first"] = disclosure
            return payload
    plan, side, saturated_probe = _on_sampler_side(plan)
    if saturated_probe is not None:
        plan = replace(plan, precomputed_saturated=saturated_probe)
    before = time.perf_counter() - started
    with bz_first(False) if disclosure is not None else nullcontext():
        payload = _find_automorphisms_transport_impl(plan)
    if disclosure is not None:
        payload["bz_first"] = disclosure
    if side is not None:
        payload["sampler_side"] = side
    if (disclosure is not None or side is not None) and isinstance(payload.get("time_heuristic_sec"), float):
        payload["time_heuristic_sec"] += before
    return payload


def _find_automorphisms_transport_impl(_prepared: SearchPlan) -> dict[str, object]:
    """Execute one automorphism search from a prepared `SearchPlan`.

    When the plan generates its invariant rows in Python (Stern, css-split and
    the routed random-GE routes), they are generated, verified and handed to
    the exact backend here; every other plan is backend-free and runs the
    native low-weight search (`_run_native_stage`). A backend result is a full-code group only
    when its completeness fields certify that scope; otherwise it is the
    validated stabilizer or subgroup described by the payload.
    """
    from .native_stage import _run_native_stage

    call = _prepared.call
    assert isinstance(call, FindAutomorphismsConfig)
    generation_started = time.perf_counter()
    matrix_bin = _prepared.prepared_code.matrix
    vectors_bin = _prepared.vectors
    tb = _prepared.prepared_code.tb
    backend_effective = _prepared.exact_backend.effective
    desauto_vector_retry = call.desauto_vector_retry
    tmp_dir = call.tmp_dir
    seed = call.seed
    threads = call.threads
    threads_eff = _prepared.resources.effective_threads
    max_exhaustive_rows = _prepared.low_weight.budget["max_exhaustive_rows"]
    max_vectors = _prepared.low_weight.budget["max_vectors"]
    stab_trials = _prepared.low_weight.budget["stab_trials"]
    stab_target = _prepared.low_weight.budget["stab_target"]
    low_weight_timeout_sec = _prepared.resources.low_weight_timeout_sec
    low_weight_representation = call.low_weight_representation
    # One budget per call, measured when the plan was built: every stage gets
    # the same positive value.
    memory_budget_mb = int(_prepared.resources.memory_budget_mb)
    memory_guard_rows = _prepared.resources.memory_guard_rows
    diagnostics_level = _prepared.transport.diagnostics
    stern_params = call.stern_params
    stern_seed_count = call.stern_seed_count
    random_ge_params = call.random_ge_params
    low_weight_class_count = call.low_weight_class_count
    trials_for_external_helper = _prepared.trials_for_external_helper
    lw_mode_norm = _prepared.low_weight.method
    native_lw_mode = _prepared.low_weight.native_method
    native_random_ge_generation = vectors_bin is None and lw_mode_norm in _RANDOM_GE_LW_MODES
    # Search symplectic rows under a reversible axis map. Restore the original
    # axes and tripled layout before stores, rank checks and the exact backend.
    lw_search_representation_norm = resolve_lw_search_representation(low_weight_representation)
    lw_search_matrix = matrix_bin
    lw_search_tb = int(tb)
    lw_axis_map_ids: np.ndarray | None = None
    lw_projection_active = False
    lw_css_split_active = False
    lw_css_split_hx: np.ndarray | None = None
    lw_css_split_hz: np.ndarray | None = None
    lw_css_split_purification: dict[str, object] | None = None
    lw_lc_axis_ids: np.ndarray | None = None
    lw_lc_detection_stats: dict[str, object] | None = None
    random_ge_symplectic_generation_only = bool(
        vectors_bin is None
        and str(backend_effective) == "none"
        and native_lw_mode == "random-ge"
        and lw_search_representation_norm == LW_SEARCH_REPRESENTATION_SYMPLECTIC
    )
    random_ge_saturating = (
        native_lw_mode == "random-ge"
        and resolve_saturation_target(
            random_ge_params,
            trial_budget=(
                "trials" in _prepared.low_weight.explicit_budget_keys and int(trials_for_external_helper or 0) > 0
            ),
            fixed_duration=bool(call.fixed_duration),
        )
        > 0.0
    )
    random_ge_exact_backend_feed = bool(
        vectors_bin is None
        and str(backend_effective) == "desauto"
        and native_lw_mode == "random-ge"
        and (
            # Every generated tb=2 feed must pass through the Python Hamming
            # closure/drop gate before Leon.  The native producer retains by
            # block support, which is not an invariant class for a binary
            # column-permutation backend.
            int(tb) == 2
            or (
                int(low_weight_class_count) <= 0
                and int(stab_trials) > 0
                and (int(stab_target) > 0 or random_ge_saturating)
            )
        )
    )
    random_ge_verified_exact_backend_route = bool(
        vectors_bin is None and str(backend_effective) == "desauto" and native_lw_mode == "random-ge"
    )
    # Route pivot-subset completion through generation so completed rows reach
    # Desauto. Exhaustive generation performs its own exact class retention.
    completion_input_rank = (
        int(_prepared.prepared_code.rank or 0) if lw_search_matrix is matrix_bin else gf2_rank(lw_search_matrix)
    )
    random_ge_completion_opt_in_route = bool(
        native_random_ge_generation
        and native_lw_mode == "random-ge"
        and _random_ge_completion_request(random_ge_params).enabled
        and completion_input_rank > int(max_exhaustive_rows)
    )
    # An exact backend fed by a code of rank at most `max_exhaustive_rows`
    # reads the enumerated rowspace: the representation names how a search
    # runs, and none runs. Its requirements are still checked below so a
    # request is accepted or refused on any rank. Row generation alone
    # (`backend="none"`) keeps the requested representation.
    exact_enumeration = bool(
        vectors_bin is None
        and str(backend_effective) != "none"
        and 0 < completion_input_rank <= int(max_exhaustive_rows)
    )
    if lw_search_representation_norm == LW_SEARCH_REPRESENTATION_SYMPLECTIC:
        require_certified_tripled_for_symplectic(matrix_bin, tb)
        if vectors_bin is None:
            supported_lane = (
                is_stern_ge_mode(lw_mode_norm) or random_ge_symplectic_generation_only or random_ge_exact_backend_feed
            )
            if not supported_lane:
                raise RepresentationNotApplicableError(
                    "low_weight_representation='symplectic' runs with low_weight_method='stern'; "
                    "with 'random-ge' it runs with backend='none', or with backend='desauto', "
                    "low_weight_class_count=0, stab_trials>0 and stab_target>0"
                )
        if vectors_bin is None and not exact_enumeration:
            projected = project_tripled_to_symplectic(matrix_bin)
            lw_axis_map_ids = select_axis_canonicalization(projected)
            lw_search_matrix = apply_axis_maps(projected, lw_axis_map_ids)
            del projected
            lw_search_tb = 2
            lw_projection_active = True
    elif lw_search_representation_norm == LW_SEARCH_REPRESENTATION_CSS_SPLIT:
        # Split a certified tripled CSS rowspace. Mixed presentations use canonical
        # pure bases of the same rowspace. Validate the requested representation
        # even when the row source bypasses generation.
        require_certified_tripled_representation(matrix_bin, tb, representation=LW_SEARCH_REPRESENTATION_CSS_SPLIT)
        lw_css_split_hx, lw_css_split_hz, lw_css_split_purification = require_css_presentation(matrix_bin)
        if vectors_bin is None:
            _require_css_split_capable_lane(lw_mode_norm, representation=LW_SEARCH_REPRESENTATION_CSS_SPLIT)
            lw_css_split_active = not exact_enumeration
    elif lw_search_representation_norm == LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT:
        # Verify a detected local-Clifford CSS frame before using it. Generated rows
        # return to the input frame before lifting. A bounded detection miss raises.
        require_certified_tripled_representation(matrix_bin, tb, representation=LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT)
        if vectors_bin is None:
            _require_css_split_capable_lane(lw_mode_norm, representation=LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT)
        if vectors_bin is None and not exact_enumeration:
            from ..low_weight.lc_css import LcCssBudget

            lc_projected = project_tripled_to_symplectic(matrix_bin)
            lc_detection = detect_lc_css_axis_maps(
                lc_projected,
                seed=int(seed),
                threads=max(1, int(threads_eff)),
                budget=LcCssBudget(memory_budget_mb=float(memory_budget_mb)),
            )
            lw_lc_detection_stats = dict(lc_detection.stats)
            if not lc_detection.found:
                _stats = lc_detection.stats
                _truncation = _stats.get("truncation") or {}
                _bounds = sorted(str(key) for key, value in dict(_truncation).items() if key != "any" and value)
                raise RepresentationNotApplicableError(
                    "low_weight_representation='lc-css-split': a per-qubit axis relabeling onto a "
                    f"CSS-decomposable rowspace was {LC_CSS_MISS_PREFIX} -- the bounded "
                    "harvest-then-color search reports harvest "
                    f"{_stats.get('harvest', 'none')}, pool {_stats.get('pool', 0)}, best "
                    f"dim S_X + dim S_Z = {_stats.get('f_best', 0)} of dim S = {_stats.get('s', 0)}, "
                    f"bounds that bit: {', '.join(_bounds) if _bounds else 'none'}; "
                    f"the observed defect {_stats.get('defect_best', 0)} is an upper bound on the "
                    "true minimum defect, NOT a certificate that the code is outside the LC-CSS "
                    "class. Use low_weight_representation='symplectic' (fast for any certified "
                    "QPCM) or 'tripled'"
                )
            assert lc_detection.map_ids is not None
            lw_lc_axis_ids = np.asarray(lc_detection.map_ids, dtype=np.uint8)
            del lc_detection
            lc_canonical_2n = apply_axis_maps(lc_projected, lw_lc_axis_ids)
            del lc_projected
            lc_hx, lc_hz, lc_s, lc_a, lc_b = css_rowspace_decompose(lc_canonical_2n)
            if lc_a + lc_b != lc_s:  # pragma: no cover - the detection already verified exactness
                raise ValueError("lc-css-split detection returned an unverified axis map")
            lc_n = int(lc_canonical_2n.shape[1]) // 2
            lc_purified_2n = np.zeros((lc_hx.shape[0] + lc_hz.shape[0], 2 * lc_n), dtype=np.int8)
            lc_purified_2n[: lc_hx.shape[0], :lc_n] = lc_hx
            lc_purified_2n[lc_hx.shape[0] :, lc_n:] = lc_hz
            # The purified split presentation re-runs the full css-split guards
            # (the commutation check) on the canonical-frame sides.
            lc_purified_tripled = lift_symplectic_rows_to_tripled(lc_purified_2n)
            del lc_purified_2n, lc_hx, lc_hz
            lw_css_split_hx, lw_css_split_hz, _ = require_css_presentation(lc_purified_tripled)
            del lc_purified_tripled
            lc_mixed_rows = int((lc_canonical_2n[:, :lc_n].any(axis=1) & lc_canonical_2n[:, lc_n:].any(axis=1)).sum())
            del lc_canonical_2n
            lw_css_split_purification = {
                "applied": True,
                "mixed_generator_rows": lc_mixed_rows,
                "s": int(lc_s),
                "a": int(lc_a),
                "b": int(lc_b),
            }
            lw_css_split_active = True

    def _lift_generated_low_weight_rows(
        lw_payload: dict[str, object],
        rows_owner: list[np.ndarray | PackedRows],
    ) -> np.ndarray | PackedRows:
        """Consume projected rows, restore their axes, and lift before use; packed rows stay packed."""
        assert lw_axis_map_ids is not None
        rows = rows_owner.pop()
        lifted: np.ndarray | PackedRows
        if isinstance(rows, PackedRows):
            lifted = lift_packed_symplectic_rows(rows, lw_axis_map_ids, inverse=True)
        else:
            restored = apply_axis_maps(rows, lw_axis_map_ids, inverse=True)
            lifted = lift_symplectic_rows_to_tripled(restored)
            del restored
        del rows
        lw_payload["lw_search_representation"] = "symplectic-tb2"
        lw_payload["lw_rows_lifted_to_tripled"] = True
        lw_payload["lw_axis_canonicalization"] = axis_map_id_string(lw_axis_map_ids)
        return lifted

    vectors_generated: np.ndarray | PackedRows
    if vectors_bin is None and lw_css_split_active:
        # Search X and Z sides sequentially as recall providers. The global generator
        # certifies a common weight ceiling, completes pairs and lifts to tripled rows.
        assert lw_css_split_hx is not None and lw_css_split_hz is not None
        # One search budget covers both sides: X gets half of what remains,
        # Z everything X left. Finalization of each side's rows is unbounded.
        css_search_started = time.monotonic()
        css_search_total = low_weight_share(float(low_weight_timeout_sec))

        def _css_side_timeout(side: str) -> float:
            total = css_search_total
            if total <= 0.0:
                return 0.0
            remaining = total - (time.monotonic() - css_search_started)
            share = remaining / 2.0 if side == "x" else remaining
            # Zero means "unbounded" to the engines; an exhausted budget still
            # gets a positive cutoff so the side returns what it finds at once.
            return max(share, 1e-9)

        def _run_css_side(
            side_matrix: np.ndarray,
            *,
            side: str,
            seed: int,
            low_weight_class_count: int,
            weight_ceiling: int | None,
        ) -> tuple[dict[str, object], np.ndarray]:
            side_timeout_sec = _css_side_timeout(side)
            if str(lw_mode_norm) in _RANDOM_GE_LW_MODES:
                # Use the shared native generation path for random-GE budgets and capacities.
                # The weight_ceiling argument is unused by this method.
                side_plan = _derive_low_weight_plan(
                    _prepared,
                    matrix=side_matrix,
                    trials=trials_for_external_helper,
                    tb=1,
                    seed=int(seed),
                    low_weight_class_count=int(low_weight_class_count),
                    low_weight_timeout_sec=float(side_timeout_sec),
                    store_in=None,
                    store_validate=True,
                    store_class_count=0,
                    store_out=None,
                    store_format="auto",
                    store_append=False,
                )
                # A side is sampled, as a Stern side is: the split representations take no certification
                # attempt (`_certification_applies`), and a certified side carries no search budget to check.
                with bz_first(False):
                    side_raw = generation_pipeline._run_low_weight_plan(side_plan)
                side_payload = side_raw.payload
                assert side_raw.rows is not None
                side_rows = side_raw.rows
                if isinstance(side_rows, PackedRows):
                    side_rows = side_rows.dense()
                side_payload = dict(side_payload)
                side_payload["low_weight_method"] = lw_mode_norm
                return side_payload, side_rows
            if is_stern_ge_mode(lw_mode_norm):
                side_params = stern_params
                if weight_ceiling is not None:
                    side_params = dict(stern_params or {})
                    side_params["weightCeiling"] = int(weight_ceiling)
                side_payload, side_rows = _run_stern_family_low_weight(
                    side_matrix,
                    lw_mode_norm=lw_mode_norm,
                    stern_params=side_params,
                    max_exhaustive_rows=int(max_exhaustive_rows),
                    stern_seed_count=stern_seed_count,
                    seed=int(seed),
                    trials=trials_for_external_helper,
                    stab_trials=stab_trials,
                    stab_target=stab_target,
                    threads_requested=int(threads),
                    max_vectors=int(max_vectors),
                    memory_budget_mb=int(memory_budget_mb),
                    memory_guard_rows=memory_guard_rows,
                    low_weight_class_count=int(low_weight_class_count),
                    low_weight_timeout_sec=float(side_timeout_sec),
                    tb=1,
                    exact_feed=backend_effective != "none",
                    diagnostics=diagnostics_level,
                    tmp_dir=tmp_dir,
                )
                return side_payload, side_rows.dense()
            raise AssertionError(f"unexpected low-weight method: {lw_mode_norm!r}")

        css_split_params = select_method_params(
            lw_mode_norm,
            stern_params=stern_params,
            random_ge_params=random_ge_params,
        )
        css_completion_rank = int(_param_value(css_split_params, "autkitCompleteRank", PYTHON_COMPLETION_MAX_RANK) or 0)
        lw_payload, vectors_generated = generate_css_split_low_weight(
            lw_css_split_hx,
            lw_css_split_hz,
            run_side=_run_css_side,
            seed=int(seed),
            low_weight_class_count=int(low_weight_class_count),
            completion_rank=max(0, css_completion_rank),
            completion_combination_limit=_completion_combination_limit(css_split_params),
            memory_budget_mb=int(memory_budget_mb),
        )
        del lw_css_split_hx, lw_css_split_hz
        css_split_disclosure = lw_payload.get("css_split")
        if isinstance(css_split_disclosure, dict) and lw_css_split_purification is not None:
            css_split_disclosure["purification"] = dict(lw_css_split_purification)
        if lw_lc_axis_ids is not None:
            # Restore the input axis frame before the tripled lift.
            # Axis maps preserve Pauli support and its weight counts.
            lc_qubits = int(np.asarray(matrix_bin).shape[1]) // 3
            if vectors_generated.size:
                restored_2n = apply_axis_maps(vectors_generated[:, : 2 * lc_qubits], lw_lc_axis_ids, inverse=True)
                del vectors_generated
                vectors_generated = lift_symplectic_rows_to_tripled(restored_2n)
                del restored_2n
            _lc_stats = dict(lw_lc_detection_stats or {})
            lw_payload["lc_css_split"] = {
                "detection": _lc_stats,
                "budget": dict(_lc_stats.get("budget") or {}),
                # Truncation is surfaced next to the verdict, so a bounded
                # miss reads as a budget limit.
                "truncation": dict(_lc_stats.get("truncation") or {}),
                "memory": dict(_lc_stats.get("memory") or {}),
                "axis_maps": axis_map_id_string(lw_lc_axis_ids),
                "rows_inverse_mapped_to_original_frame": True,
                "verified": True,
            }
        _annotate_low_weight_payload(lw_payload, requested_lw_mode=lw_mode_norm, native_lw_mode="external")
        lw_payload["lw_search_representation"] = lw_search_representation_norm
        lw_payload["lw_rows_lifted_to_tripled"] = True
        invariants = _verified_generated_feed(
            _prepared,
            lw_payload,
            vectors_generated,
            transport="generation-then-backend",
            rows_verified=True,
            incomplete_helper="LC-CSS-split" if lw_lc_axis_ids is not None else "CSS-split",
        )
        if backend_effective == "none":
            return _backend_free_generated_payload(_prepared, invariants)
        payload, lw_payload, vectors_generated = _generated_backend_payload(
            _prepared,
            invariants,
            desauto_vector_retry=False,
            native_lw_mode="external",
            generation_started=generation_started,
        )
        _annotate_exact_backend_payload(
            payload,
            lw_payload,
            plan=_prepared,
            vectors_generated=vectors_generated,
            low_weight_representation=lw_search_representation_norm,
            carry_keys=("css_split", "lc_css_split") if lw_lc_axis_ids is not None else ("css_split",),
        )
        return payload

    if vectors_bin is None and lw_mode_norm == COUNT_LW_MODE:
        lw_payload, vectors_generated = generation_pipeline.run_count_plan(_prepared)
        return _bz_generated_payload(
            _prepared,
            lw_payload,
            vectors_generated,
            generation_started=generation_started,
            transport=COUNT_TRANSPORT,
            rows_verified=False,
        )
    if vectors_bin is None and lw_mode_norm == BZ_LW_MODE:
        lw_payload, vectors_generated = generation_pipeline.run_bz_plan(_prepared)
        return _bz_generated_payload(_prepared, lw_payload, vectors_generated, generation_started=generation_started)
    if vectors_bin is None and is_stern_ge_mode(lw_mode_norm):
        # Stern runs the windowing kernel directly.
        lw_payload, vectors_generated = _run_stern_family_low_weight(
            lw_search_matrix,
            lw_mode_norm=lw_mode_norm,
            stern_params=stern_params,
            max_exhaustive_rows=int(max_exhaustive_rows),
            stern_seed_count=stern_seed_count,
            seed=int(seed),
            trials=trials_for_external_helper,
            stab_trials=stab_trials,
            stab_target=stab_target,
            threads_requested=int(threads),
            max_vectors=int(max_vectors),
            memory_budget_mb=int(memory_budget_mb),
            memory_guard_rows=memory_guard_rows,
            low_weight_class_count=low_weight_class_count,
            low_weight_timeout_sec=float(low_weight_timeout_sec),
            tb=int(lw_search_tb),
            exact_feed=backend_effective != "none",
            diagnostics=diagnostics_level,
            prepared_code=(_prepared.prepared_code if lw_search_matrix is matrix_bin else None),
            tmp_dir=tmp_dir,
        )
        remaining_sec()  # a passed deadline stops before the feed preparation
        if lw_projection_active:
            rows_owner: list[np.ndarray | PackedRows] = [vectors_generated]
            del vectors_generated, lw_search_matrix
            vectors_generated = _lift_generated_low_weight_rows(lw_payload, rows_owner)
            del rows_owner
        bound_counts = _sampler_bound_counts(lw_payload)
        reused, vectors_generated = _reuse_bz_work(
            _prepared, lw_payload, vectors_generated, generation_started=generation_started
        )
        if reused is not None:
            return reused
        invariants = _verified_generated_feed(
            _prepared,
            lw_payload,
            vectors_generated,
            transport="stern-generation-then-backend",
            rows_verified=True,
            incomplete_helper="Stern",
            # The search rowspace is the input's or its [X|Z] projection, as on random-GE.
            source_counts=native_exhaustive_counts(lw_payload, str(lw_payload.get("low_weight_result_transport", ""))),
        )
        if backend_effective == "none":
            terminal = _backend_free_generated_payload(_prepared, invariants)
            _recheck_sampler_bound(terminal, bound_counts, invariants.rows, tb=int(_prepared.prepared_code.tb))
            return terminal
        backend_started = time.perf_counter()
        solved = _generated_backend_payload(
            _prepared,
            invariants,
            desauto_vector_retry=bool(desauto_vector_retry),
            native_lw_mode="external",
            generation_started=generation_started,
        )
        payload, lw_payload, vectors_generated = _with_orbit_closure(
            _prepared,
            invariants,
            lw_payload,
            solved,
            transport="stern-generation-then-backend",
            backend_sec=time.perf_counter() - backend_started,
            desauto_vector_retry=bool(desauto_vector_retry),
            native_lw_mode="external",
            generation_started=generation_started,
        )
        _annotate_exact_backend_payload(
            payload,
            lw_payload,
            plan=_prepared,
            vectors_generated=vectors_generated,
            low_weight_representation="symplectic-tb2" if lw_projection_active else None,
            carry_keys=("orbit_closure",),
        )
        _join_saturated_classes(_prepared, payload, lw_payload, vectors_generated)
        _recheck_sampler_bound(payload, bound_counts, vectors_generated, tb=int(_prepared.prepared_code.tb))
        return payload
    if (
        random_ge_symplectic_generation_only
        or random_ge_verified_exact_backend_route
        or random_ge_completion_opt_in_route
    ):
        generation_plan = _derive_low_weight_plan(
            _prepared,
            matrix=lw_search_matrix,
            tb=lw_search_tb,
            store_in=None,
            store_validate=True,
            store_class_count=0,
            # Persistence belongs to the outer original-frame stage.  Clearing
            # only the path leaves a contradictory non-default storage policy;
            # forwarding it can also write projected/uncompleted rows before
            # inversion and completion.
            store_out=None,
            store_format="auto",
            store_append=False,
        )
        if _prepared.precomputed_saturated is not None and not lw_projection_active:
            generation_plan = replace(generation_plan, precomputed_saturated=_prepared.precomputed_saturated)
        generation_raw = generation_pipeline._run_low_weight_plan(generation_plan)
        generation_rows_verified = generation_raw.rows_verified
        lw_payload = generation_raw.payload
        assert generation_raw.rows is not None
        vectors_generated = generation_raw.rows
        if lw_projection_active:
            rows_owner = [vectors_generated]
            del vectors_generated, lw_search_matrix
            vectors_generated = _lift_generated_low_weight_rows(lw_payload, rows_owner)
            del rows_owner
        _annotate_low_weight_payload(lw_payload, requested_lw_mode=lw_mode_norm, native_lw_mode=native_lw_mode)
        reused, vectors_generated = _reuse_bz_work(
            _prepared, lw_payload, vectors_generated, generation_started=generation_started
        )
        if reused is not None:
            return reused
        invariants = _verified_generated_feed(
            _prepared,
            lw_payload,
            vectors_generated,
            transport="random-ge-generation-then-backend",
            rows_verified=generation_rows_verified,
            incomplete_helper=None,
            # The generation rowspace is the input's or its [X|Z] projection, whose
            # block-support classes are the input's Pauli-support classes.
            source_counts=(generation_raw.source_weight_counts, generation_raw.source_weight_metric),
        )
        if str(backend_effective) == "none":
            if random_ge_symplectic_generation_only:
                return _backend_free_generated_payload(_prepared, invariants)
            # Completion-only routing runs the native engine over the completed
            # rows as an automorphism transport.
            invariants = _persist_verified_invariant_set(_prepared, invariants)
            lw_payload = dict(invariants.payload)
            vectors_generated = invariants.rows
            payload = _run_native_stage(_derive_exact_plan(_prepared, invariants), invariants)
            payload["lw_mode_requested"] = lw_mode_norm
            payload["low_weight_method"] = lw_payload.get("low_weight_method", _low_weight_method_label(lw_mode_norm))
            payload["method_family"] = lw_payload.get("method_family", _low_weight_method_family(lw_mode_norm))
            payload["native_lw_mode"] = lw_payload.get("native_lw_mode", native_lw_mode)
        else:
            backend_started = time.perf_counter()
            solved = _generated_backend_payload(
                _prepared,
                invariants,
                desauto_vector_retry=bool(desauto_vector_retry),
                native_lw_mode=native_lw_mode,
                generation_started=generation_started,
            )
            payload, lw_payload, vectors_generated = _with_orbit_closure(
                _prepared,
                invariants,
                lw_payload,
                solved,
                transport="random-ge-generation-then-backend",
                backend_sec=time.perf_counter() - backend_started,
                desauto_vector_retry=bool(desauto_vector_retry),
                native_lw_mode=native_lw_mode,
                generation_started=generation_started,
            )
        if "effective_threads" in lw_payload:
            payload["effective_threads"] = lw_payload["effective_threads"]
        _stamp_thread_telemetry(
            payload,
            requested_threads=int(threads),
            resolved_threads=int(threads_eff),
            preserve_native_effective=True,
        )
        _annotate_exact_backend_payload(
            payload,
            lw_payload,
            plan=_prepared,
            vectors_generated=vectors_generated,
            low_weight_representation="symplectic-tb2" if lw_projection_active else None,
            carry_keys=("orbit_closure",),
        )
        _join_saturated_classes(_prepared, payload, lw_payload, vectors_generated)
        return payload
    payload = _run_native_stage(_prepared, None)
    dump_path = _prepared.output.dump_vectors_path
    sink = _prepared.output.dump_vectors_sink
    if str(backend_effective) == "none" and (dump_path or sink is not None):
        # The dumped rows are the caller's invariant set: the finalizer's
        # proofs turn the kernel's completion claim, or a store's, into the
        # certificate every exact route reads. The store and the sink take the
        # verified set.
        if vectors_bin is None:
            native_rows = read_matrix_binary_packed(str(dump_path)) if dump_path else cast(InvariantRowSink, sink).rows
            rows: np.ndarray | PackedRows = cast(PackedRows, native_rows)
        else:
            # The plan split the supplied rows by rowspace membership.
            rows = np.asarray(_prepared.direct_codeword_rows, dtype=np.int8)
        verified = _verified_invariants_from_rows(
            _prepared,
            payload,
            rows,
            transport="native-low-weight" if vectors_bin is None else "supplied-vectors",
            rows_verified=True,
            auxiliary_rows=_prepared.direct_auxiliary_rows,
            source_counts=native_exhaustive_counts(payload, str(payload.get("low_weight_result_transport", ""))),
        )
        payload = dict(_persist_verified_invariant_set(_prepared, verified).payload)
    return payload


# Capture the real public contracts once.  Tests and applications may
# monkeypatch the callables to observe routing; plan validation uses the
# published signatures captured here.
_FIND_AUTOMORPHISM_DEFAULTS = MappingProxyType(
    {**function_defaults(_find_automorphisms_impl, exclude="engine_options"), **KERNEL_TUNING_DEFAULTS}
)
