"""Configure, generate, verify and store low-weight codeword rows."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from .._defaults import DEFAULT_SEED
from .._linalg.packing import PackedRows
from ..bindings import _payload as _binding_payload
from ..bindings import _runtime as _binding_runtime
from ..bindings import _transport as _binding_transport
from ..low_weight._low_weight_common import (
    PYTHON_COMPLETION_MAX_RANK,
    COMPLETION_MODE_AUTO_SMALL,
    COMPLETION_MODE_OFF,
    VALIDATION_CERTIFIED,
    attach_diagnostics_level,
    attach_validation_level,
    enforce_completion_policy,
    normalize_low_weight_mode,
    resolve_completion_mode,
    resolve_validation,
    revoke_truncated_completion_claims,
    validate_sparse_tb_layout,
    validate_tb_layout,
)
from ..low_weight.bz_low_weight import (
    BZ_LW_MODE,
    bz_first,
    bz_first_attempt_seconds,
    bz_first_enabled,
    bz_first_rank_applies,
    run_bz_feed,
)
from ..low_weight.finalization import DIAGNOSTICS_SUMMARY
from ..low_weight.weight_count import COUNT_LW_MODE, COUNT_TRANSPORT
from .css_bz import CSS_BZ_TRANSPORT
from ..low_weight.stern_ge_low_weight import is_stern_ge_mode
from ..matrix_io import _is_scipy_sparse, _validate_binary_matrix_input
from ..quantum.codeword_store import _downgrade_appended_payload, merge_low_weight_codeword_rows
from ..runtime.matrix_runtime_io import (
    matrix_binary_blob,
    read_matrix_binary_blob_packed,
)
from ..runtime.deadline import low_weight_share, remaining_sec
from ..runtime import runtime_paths as _runtime_paths
from ..runtime.runtime_paths import scratch_dir
from . import direct_sum, native_runtime
from .binary_code_helpers import _restore_rank_zero_codeword_width, has_novel_nonzero_rows
from .completion import (
    InvariantFinalizer,
    native_exhaustive_counts,
    VerifiedInvariantSet,
    _disclose_defaulted_memory_budget,
)
from .desauto import _build_automorphisms_argv, annotate_auto_ge_merge
from .low_weight_feed import (
    _apply_low_weight_class_retention_to_payload_rows,
    _apply_random_ge_completion_proof_gate,
    _attach_resolved_headline_weight_metric,
    _dedup_low_weight_payload_rows,
    _filter_codeword_store_classes,
    _finalize_generated_codeword_store,
    _load_codeword_store_for_matrix,
    _metric_reretention_basis_for_payload,
    _random_ge_completion_plan,
    _random_ge_completion_request,
    _save_codeword_output_for_payload,
)
from .native_runtime import (
    _effective_threads_for_parallel_jobs,
    _stamp_thread_telemetry,
    _validate_worker_thread_budget,
)
from .plan import GenerateLowWeightCodewordsConfig, PreparedCode, SearchPlan, function_defaults
from .preparation import prepare_code
from .result import RawLowWeightResult, require_low_weight_result
from .search_options import (
    _RANDOM_GE_LW_MODES,
    KERNEL_TUNING_DEFAULTS,
    LOW_WEIGHT_TUNING_KEYS,
    _admit_dense_configuration_matrix_before_copy,
    _annotate_low_weight_payload,
    _attach_low_weight_budget,
    _expand_kernel_tuning,
    _make_search_plan,
    _native_low_weight_mode,
    _resolve_low_weight_budget,
    _run_stern_family_low_weight,
    _stamp_completion_policy,
    _validate_low_weight_public_scalars,
    _validate_method_param_channels,
    _validate_option_dependencies,
    _validate_public_low_weight_mode,
)
from .storage import StagedStore, persist_verified_invariants, publication_boundary


def _derive_low_weight_plan(
    plan: SearchPlan,
    *,
    matrix: object | None = None,
    **overrides: Any,
) -> SearchPlan:
    """Derive a producer plan by intersecting real config fields mechanically."""
    names = {field.name for field in fields(GenerateLowWeightCodewordsConfig)}
    values = {name: getattr(plan.call, name) for name in names if hasattr(plan.call, name)}
    # A derived producer inherits the RESOLVED completion policy. Re-reading the
    # raw kwarg would apply the generation-only default to a search that already
    # resolved its own, silently disabling completion inside an exact workflow.
    values["completion_mode"] = plan.low_weight.completion_policy
    # `find_automorphisms` states no validation level, because its result is a
    # certificate: a derived producer inherits the asserted `certified` rather
    # than a level the caller could have chosen.
    values.setdefault("validation", VALIDATION_CERTIFIED)
    derived_matrix = plan.prepared_code.matrix if matrix is None else matrix
    values["matrix"] = derived_matrix
    values.update(overrides)
    missing = sorted(names.difference(values))
    if missing:
        raise RuntimeError("cannot derive low-weight plan; missing field(s): " + ", ".join(missing))
    reuse_prepared = (
        plan.prepared_code
        if derived_matrix is plan.prepared_code.matrix
        and int(values.get("tb", plan.prepared_code.tb)) == int(plan.prepared_code.tb)
        else None
    )
    return _generate_low_weight_codewords_configuration_stage(
        values,
        prepared_code=reuse_prepared,
    )


def _bz_generation_result(
    plan: SearchPlan, payload: dict[str, object], rows: PackedRows, *, transport: str | None = None
) -> tuple[dict[str, object], np.ndarray]:
    """Annotate certified rows (BZ, or the count) and apply the plan's store policy; the rows stay packed."""
    _annotate_low_weight_payload(payload, requested_lw_mode=plan.low_weight.method, native_lw_mode="external")
    payload["low_weight_method"] = COUNT_LW_MODE if transport == COUNT_TRANSPORT else BZ_LW_MODE
    _attach_low_weight_budget(payload, budget=dict(plan.low_weight.budget))
    finalized = _finalize_generated_codeword_store(
        payload,
        rows,
        tb=int(plan.prepared_code.tb),
        store_in=plan.call.store_in,
        codeword_input_meta=plan.codeword_input_meta,
        codeword_input_vectors=plan.codeword_input_vectors,
        codeword_input_rows_loaded=plan.codeword_input_rows_loaded,
        codeword_input_retained_classes=plan.codeword_input_retained_classes,
    )
    return cast("tuple[dict[str, object], np.ndarray]", finalized)


def run_certification_attempt(plan: SearchPlan) -> tuple[Any, dict[str, object], float] | None:
    """The certification attempt on the plan's code, within the policy's work caps.

    Under a low-weight cutoff the attempt also takes at most what the side
    probes left of `BZ_FIRST_SHARE` of it; without one (zero) it is bounded by
    the caps alone, so its outcome is the same on every machine and at every
    load, and the sampler after it stays unbounded
    (`with_low_weight_remainder`). Returns the `certification_first.Attempt`,
    its disclosure with `time_sec`, and the attempt's `time.perf_counter()`
    start; `None` when a timed share left is empty.
    """
    from .certification_first import certification_attempt, lifted_certification_attempt

    started = time.perf_counter()
    low_weight_sec = low_weight_share(float(plan.resources.low_weight_timeout_sec))
    attempt_share = bz_first_attempt_seconds(low_weight_sec) if low_weight_sec > 0.0 else 0.0
    if low_weight_sec > 0.0 and attempt_share <= 0.0:
        return None
    common = {
        "rank": int(plan.prepared_code.rank or 0),
        "threads": int(plan.resources.effective_threads),
        "memory_budget_mb": int(plan.resources.memory_budget_mb),
        "seconds": attempt_share,
        "class_count": int(plan.call.low_weight_class_count),
        "tmp_dir": plan.call.tmp_dir,
    }
    # [X|Z] rows are certified on their tripled lift; the certified rows come back as [X|Z] rows.
    attempt = (
        lifted_certification_attempt(plan.prepared_code.matrix, **common)
        if int(plan.prepared_code.tb) == 2
        else certification_attempt(plan.prepared_code.matrix, tb=int(plan.prepared_code.tb), **common)
    )
    disclosure = dict(attempt.disclosure)
    disclosure["time_sec"] = time.perf_counter() - started
    return attempt, disclosure, started


def with_low_weight_remainder(plan: SearchPlan, spent: float) -> SearchPlan:
    """The plan whose search runs on its low-weight cutoff less `spent` seconds; an unbounded cutoff stays so."""
    low_weight_sec = float(plan.resources.low_weight_timeout_sec)
    remaining = max(low_weight_sec - spent, 1e-3) if low_weight_sec > 0.0 else 0.0
    # Producers derived from the plan re-read the call, so it carries the remainder too.
    call = replace(plan.call, low_weight_timeout_sec=remaining)
    resources = replace(plan.resources, low_weight_timeout_sec=remaining)
    return replace(plan, call=call, resources=resources)


def _generate_with_bz_first(plan: SearchPlan) -> tuple[dict[str, object], np.ndarray]:
    """The plan's rows, from certification first when the call lets a search try it.

    The attempt (`run_certification_attempt`) takes what the side probes left
    of `BZ_FIRST_SHARE` of the low-weight share; random-GE then searches on
    the time left.
    """
    rank = plan.prepared_code.rank
    applies = bool(
        bz_first_enabled()
        and (plan.low_weight.method in _RANDOM_GE_LW_MODES or is_stern_ge_mode(plan.low_weight.method))
        and plan.call.store_in is None
        and plan.low_weight.completion_policy != COMPLETION_MODE_OFF
        and int(plan.prepared_code.tb) in (1, 2, 3)
        and plan.prepared_code.basis is not None
        and rank is not None
        and bz_first_rank_applies(int(rank), int(plan.low_weight.budget["max_exhaustive_rows"]))
    )
    if not applies:
        return _generate_low_weight_codewords_transport_impl(plan)
    # A request the sampler refuses was refused when the plan was made (`refuse_unrunnable_sampler`).
    ran = run_certification_attempt(plan)
    if ran is None:
        return _generate_low_weight_codewords_transport_impl(plan)
    attempt, disclosure, started = ran
    if attempt.payload is not None and attempt.rows is not None:
        payload, generated = _bz_generation_result(plan, attempt.payload, attempt.rows, transport=attempt.transport)
    else:
        with bz_first(False):
            payload, generated = _generate_low_weight_codewords_transport_impl(
                with_low_weight_remainder(plan, time.perf_counter() - started)
            )
    payload["bz_first"] = disclosure
    return payload, generated


def run_bz_plan(plan: SearchPlan) -> tuple[dict[str, object], PackedRows]:
    """`low_weight_method="bz"` on the plan's code under its low-weight cutoff (`run_bz_feed`).

    `[X|Z]` rows (tb=2) run on their tripled lift (`certification_first.on_tripled_lift`), as the
    certification attempt does. A caller's `bz_max_combinations` bounds it too; without one it is unbounded.
    """
    from .certification_first import on_tripled_lift
    from .search_policy import current_policy

    cap = current_policy().bz_max_combinations

    def bz(matrix: Any, tb: int) -> tuple[dict[str, object], PackedRows]:
        return run_bz_feed(
            matrix,
            tb=tb,
            threads=int(plan.resources.effective_threads),
            memory_budget_mb=int(plan.resources.memory_budget_mb),
            low_weight_timeout_sec=float(plan.resources.low_weight_timeout_sec),
            class_count=int(plan.call.low_weight_class_count),
            max_combinations=0 if cap is None else int(cap),
        )

    matrix, tb = plan.prepared_code.matrix, int(plan.prepared_code.tb)
    return on_tripled_lift(matrix, lambda lifted: bz(lifted, 3)) if tb == 2 else bz(matrix, tb)


def run_count_plan(plan: SearchPlan) -> tuple[dict[str, object], PackedRows]:
    """`low_weight_method="count"` on the plan's code (`certification_first.count_search`).

    The tripled layout counts Pauli weight, and `[X|Z]` rows (tb=2) are counted on their tripled lift
    (`certification_first.on_tripled_lift`), as the certification attempt does. Its random-GE rounds run
    under the plan's budgets with the stores of the outer stage cleared.
    """
    from ..low_weight._low_weight_common import effective_low_weight_timeout
    from ..low_weight.symplectic_representation import lift_packed_symplectic_rows
    from .certification_first import count_search, on_tripled_lift

    tb = int(plan.prepared_code.tb)
    rank = plan.prepared_code.rank
    if rank is None or plan.prepared_code.basis is None:
        raise ValueError("low_weight_method='count' reads the code dense; sparse no-densify input is not supported")
    rank_value = int(rank)

    def sample(seconds: float, seed: int) -> PackedRows:
        derived = _derive_low_weight_plan(
            plan,
            low_weight_method="random-ge",
            low_weight_timeout_sec=float(seconds),
            seed=int(seed),
            store_in=None,
            store_validate=True,
            store_class_count=0,
            store_out=None,
            store_format="auto",
            store_append=False,
        )
        with bz_first(False):
            payload, rows = _generate_low_weight_codewords_transport_impl(derived)
        del payload
        if not isinstance(rows, PackedRows):
            rows = PackedRows.from_dense(np.asarray(rows, dtype=np.uint8))
        # The two-block sampler's [X|Z] rows join the count on the lift.
        return lift_packed_symplectic_rows(rows, np.zeros(int(rows.cols) // 2, dtype=np.int64)) if tb == 2 else rows

    def count(matrix: np.ndarray, layout: int) -> tuple[dict[str, object], PackedRows]:
        return count_search(
            matrix,
            tb=layout,
            rank=rank_value,
            threads=int(plan.resources.effective_threads),
            memory_budget_mb=int(plan.resources.memory_budget_mb),
            seconds=effective_low_weight_timeout(float(plan.resources.low_weight_timeout_sec)),
            class_count=int(plan.call.low_weight_class_count),
            seed=int(plan.call.seed),
            sample=sample,
            tmp_dir=plan.call.tmp_dir,
        )

    matrix = np.asarray(plan.prepared_code.matrix, dtype=np.int8)
    return on_tripled_lift(matrix, lambda lifted: count(lifted, 3)) if tb == 2 else count(matrix, tb)


def _run_low_weight_plan(
    plan: SearchPlan,
) -> RawLowWeightResult:
    """Execute one backend-free producer plan through the typed transport."""
    if plan.exact_backend.effective != "none":
        raise RuntimeError("low-weight transport plan must have backend=none")
    if plan.precomputed_saturated is not None:
        probe_payload, probe_rows = plan.precomputed_saturated
        if int(probe_rows.cols) == int(plan.prepared_code.cols):
            return RawLowWeightResult(
                payload=dict(probe_payload),
                rows=cast("Any", probe_rows),
                transport="sampler-side-probe-reuse",
                rows_verified=False,
            )
    payload, rows = _generate_with_bz_first(plan)
    if not isinstance(rows, PackedRows):
        rows = _restore_rank_zero_codeword_width(
            rows,
            expected_cols=int(plan.prepared_code.cols),
            input_rank=int(plan.prepared_code.rank or 0),
        )
    # The producers settle membership where rows enter (the in-process kernel
    # by construction, stores on a certified load). A trusted-store load checks only the
    # store's own consistency, so its rows still go through the finalizer.
    call = plan.call
    rows_verified = not (
        isinstance(call, GenerateLowWeightCodewordsConfig)
        and call.store_in is not None
        and not (call.store_validate and resolve_validation(call.validation) == VALIDATION_CERTIFIED)
    )
    transport = str(payload.get("low_weight_result_transport", "low-weight"))
    if transport in (CSS_BZ_TRANSPORT, COUNT_TRANSPORT):
        # Paired side words and count rounds are checked against the code like imported rows.
        rows_verified = False
    # The in-process enumeration counted the plan's own rowspace, so its
    # histogram certifies the represented classes without a second pass.
    source_counts, source_metric = native_exhaustive_counts(payload, transport)
    return RawLowWeightResult(
        payload=payload,
        rows=rows,
        transport=transport,
        rows_verified=rows_verified,
        source_weight_counts=source_counts,
        source_weight_metric=source_metric,
    )


def _raw_low_weight_search_representation(tb: int) -> str:
    """Name the layout consumed directly by an unprojected native search."""
    if int(tb) <= 1:
        return "flat"
    if int(tb) == 2:
        return "block-support-tb2"
    if int(tb) == 3:
        return "tripled"
    return f"block-support-tb{int(tb)}"


def _plan_tuning(plan: SearchPlan) -> dict[str, Any]:
    """Return the kernel tuning of `plan`: the call's switches with the plan-resolved row budgets."""
    tuning = {key: getattr(plan.call, key, default) for key, default in KERNEL_TUNING_DEFAULTS.items()}
    tuning.update(
        memory_guard_rows=plan.resources.memory_guard_rows,
        adaptive_weight_trials=bool(plan.low_weight.budget["adaptive_weight_trials"]),
        fixed_duration=bool(getattr(plan.call, "fixed_duration", False)),
        ge_merge=getattr(plan.call, "ge_merge", None),
    )
    return tuning


def _generate_low_weight_codewords_configuration_stage(
    values: dict[str, Any],
    *,
    prepared_code: PreparedCode | None = None,
) -> SearchPlan:
    """Normalize matrix, stores, budgets, modes, threads, and IO policy."""
    defaults = _GENERATE_LOW_WEIGHT_DEFAULTS
    values = _expand_kernel_tuning(values, keys=LOW_WEIGHT_TUNING_KEYS, function="find_low_weight_codewords")
    values = _validate_low_weight_public_scalars(values)
    lw_mode_requested = normalize_low_weight_mode(values.get("low_weight_method"))
    _validate_public_low_weight_mode(lw_mode_requested)
    canonical_stern, canonical_random_ge = _validate_method_param_channels(
        lw_mode_requested,
        stern_params=values.get("stern_params"),
        random_ge_params=values.get("random_ge_params"),
        tb=values.get("tb"),
    )
    values["stern_params"] = canonical_stern
    values["random_ge_params"] = canonical_random_ge
    raw_call = GenerateLowWeightCodewordsConfig(**values)
    _validate_option_dependencies(
        raw_call,
        defaults=defaults,
        backend_effective="none",
    )
    completion_policy, completion_threshold = resolve_completion_mode(
        values.get("completion_mode"),
        default=COMPLETION_MODE_AUTO_SMALL,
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
    sparse_binary_lane_requested = (
        _is_scipy_sparse(values["matrix"])
        and (lw_mode_requested in _RANDOM_GE_LW_MODES or is_stern_ge_mode(lw_mode_requested))
        and not (values.get("store_in") is not None and bool(values.get("store_validate")))
    )
    matrix_requires_preparation = prepared_code is None or values["matrix"] is not prepared_code.matrix
    _admit_dense_configuration_matrix_before_copy(
        values["matrix"],
        memory_budget_mb=values["memory_budget_mb"],
        tb=values["tb"],
        materialize_dense=matrix_requires_preparation and not sparse_binary_lane_requested,
    )
    if matrix_requires_preparation:
        values["matrix"] = _validate_binary_matrix_input(values["matrix"])
        if isinstance(values["matrix"], np.ndarray):
            values["matrix"].setflags(write=False)
    call = GenerateLowWeightCodewordsConfig(**values)
    _runtime_paths.ensure_dir(call.tmp_dir)
    low_weight_method = lw_mode_requested
    sparse_binary_lane = sparse_binary_lane_requested
    tb = int(call.tb)
    reuse_prepared = bool(
        prepared_code is not None and prepared_code.matrix is call.matrix and int(prepared_code.tb) == int(tb)
    )
    if reuse_prepared:
        assert prepared_code is not None
        matrix = prepared_code.matrix
    else:
        matrix = (
            validate_sparse_tb_layout(call.matrix, call.tb)
            if sparse_binary_lane
            else validate_tb_layout(
                call.matrix,
                call.tb,
                _canonical_readonly=not _is_scipy_sparse(call.matrix),
            ).astype(np.int8, copy=False)
        )
        prepared_code = prepare_code(matrix, tb=tb)
    matrix = prepared_code.matrix
    codeword_input_meta: dict[str, object] | None = None
    codeword_input_vectors: np.ndarray | None = None
    codeword_input_rows_loaded: int | None = None
    codeword_input_retained_classes: list[int] | None = None
    if call.store_in is not None:
        codeword_input_meta, codeword_input_vectors = _load_codeword_store_for_matrix(
            call.store_in,
            cols=int(matrix.shape[1]),
            matrix=matrix,
            tb=tb,
            validate=bool(call.store_validate),
            validation=resolve_validation(call.validation),
        )
        codeword_input_rows_loaded = int(codeword_input_vectors.shape[0])
        codeword_input_vectors, codeword_input_retained_classes = _filter_codeword_store_classes(
            codeword_input_vectors,
            class_count=call.store_class_count,
        )
    budget, explicit_keys = validated_budget
    threads_resolved = _effective_threads_for_parallel_jobs(int(call.threads), app_parallel_jobs=1)
    worker_thread_budget = _validate_worker_thread_budget(call.threads, call.worker_thread_budget)
    if worker_thread_budget is not None and low_weight_method not in _RANDOM_GE_LW_MODES:
        raise ValueError("worker_thread_budget is only valid with random-ge")
    native_lw_mode = _native_low_weight_mode(low_weight_method)
    return _make_search_plan(
        call=call,
        matrix=matrix,
        vectors=None,
        tb=tb,
        budget=budget,
        explicit_keys=explicit_keys,
        low_weight_method=low_weight_method,
        native_lw_mode=native_lw_mode,
        completion_policy=completion_policy,
        backend_requested="none",
        backend_effective="none",
        desauto_base_size=0,
        threads_resolved=(worker_thread_budget if worker_thread_budget is not None else threads_resolved),
        resolved={
            "trials_for_external_helper": (
                int(budget["trials"]) if "trials" in explicit_keys and budget["trials"] > 0 else None
            ),
            "codeword_input_meta": codeword_input_meta,
            "codeword_input_vectors": codeword_input_vectors,
            "codeword_input_rows_loaded": codeword_input_rows_loaded,
            "codeword_input_retained_classes": codeword_input_retained_classes,
        },
        prepared_code=prepared_code,
    )


def _merge_generation_store_append(
    config: SearchPlan,
    raw: RawLowWeightResult,
    output_path: str | Path,
) -> tuple[RawLowWeightResult, int, int, int]:
    """Merge one pre-existing generation store before final verification."""
    _previous_meta, previous_rows = _load_codeword_store_for_matrix(
        output_path,
        cols=int(config.prepared_code.cols),
        matrix=config.prepared_code.matrix,
        tb=int(config.prepared_code.tb),
        validate=True,
    )
    del _previous_meta
    # Validate in the producer's original dtype before narrowing.  The append
    # path runs before `InvariantFinalizer` and therefore must not turn, for
    # example, uint16(256) into int8(0) or int64(-1) into int8(-1) before the
    # finalizer has a chance to reject it.
    if raw.rows is None:
        incoming_rows = np.zeros((0, int(config.prepared_code.cols)), dtype=np.int8)
    elif isinstance(raw.rows, PackedRows):
        incoming_rows = raw.rows.dense()
    else:
        incoming_source = np.asarray(raw.rows)
        if incoming_source.ndim != 2:
            raise ValueError("generated append rows returned a non-matrix row buffer")
        if incoming_source.size and (
            incoming_source.dtype.kind not in "bui" or int(incoming_source.min()) < 0 or int(incoming_source.max()) > 1
        ):
            raise ValueError("generated append rows returned non-binary rows")
        incoming_rows = np.ascontiguousarray(incoming_source, dtype=np.int8)
    previous_count = int(previous_rows.shape[0])
    incoming_count = int(incoming_rows.shape[0])
    payload = dict(raw.payload)
    payload_was_exact = bool(
        payload.get("completion_exact", False)
        or payload.get("desauto_invariant_rows_complete", False)
        or payload.get("tripled_rows_certified", False)
    )
    refresh_payload = bool(payload and previous_count and not payload_was_exact)
    if payload_was_exact and previous_count:
        refresh_payload = has_novel_nonzero_rows(incoming_rows, previous_rows)
    merged_rows, duplicate_count = merge_low_weight_codeword_rows(previous_rows, incoming_rows)
    if refresh_payload:
        payload = _downgrade_appended_payload(payload, merged_rows)
    payload.update(
        {
            "codeword_output_append": True,
            "codeword_output_previous_rows": previous_count,
            "codeword_output_appended_rows": incoming_count,
            "codeword_output_duplicate_rows_removed": int(duplicate_count),
        }
    )
    return replace(raw, payload=payload, rows=merged_rows), previous_count, incoming_count, int(duplicate_count)


def _generate_low_weight_codewords_transport_stage(
    config: SearchPlan,
) -> tuple[dict[str, object], np.ndarray]:
    """Execute the configured low-weight native pipeline."""
    split = direct_sum.plan_split(config)[0] if config.call.decompose else None
    raw = None
    if split is not None:
        # The whole code's classes, exact from its components; otherwise the whole code is searched.
        raw, declined = direct_sum.whole_code_classes(config, split)
        if raw is None:
            raw = _run_low_weight_plan(config)
            raw.payload["direct_sum"] = {
                **direct_sum.direct_sum_summary(config, requested=True),
                "applied": False,
                "reason": declined,
            }
    if raw is None:
        raw = _run_low_weight_plan(config)
    append_previous_rows = 0
    append_incoming_rows = 0 if raw.rows is None else int(raw.rows.shape[0])
    append_duplicates = 0
    output_path = config.output.output_path
    if output_path is not None and bool(config.output.append) and Path(output_path).is_file():
        raw, append_previous_rows, append_incoming_rows, append_duplicates = _merge_generation_store_append(
            config,
            raw,
            output_path,
        )

    verified = InvariantFinalizer().verify(config, raw)
    persisted_payload = dict(verified.payload)
    persisted_rows = verified.rows

    def write_store(path: Path, finalized: VerifiedInvariantSet) -> None:
        nonlocal persisted_payload, persisted_rows
        persisted_payload, persisted_rows = _save_codeword_output_for_payload(
            persisted_payload,
            finalized.rows,
            path=path,
            storage=config.output.storage,
            append=False,
            tb=int(config.prepared_code.tb),
            original_matrix=config.prepared_code.matrix,
            rows_verified=True,
        )

    persist_verified_invariants(config, verified, writer=write_store)
    if output_path is not None:
        persisted_payload["codeword_output_path"] = str(output_path)
        if bool(config.output.append):
            persisted_payload.update(
                {
                    "codeword_output_append": True,
                    "codeword_output_previous_rows": append_previous_rows,
                    "codeword_output_appended_rows": append_incoming_rows,
                    "codeword_output_duplicate_rows_removed": int(append_duplicates),
                }
            )
    if isinstance(persisted_rows, PackedRows):
        persisted_rows = persisted_rows.dense()
    return persisted_payload, np.ascontiguousarray(persisted_rows, dtype=np.int8)


def _generate_low_weight_codewords_result_contract_stage(
    result: object,
    *,
    expected_cols: int,
    tb: int,
    completion_policy: str,
    diagnostics: str = DIAGNOSTICS_SUMMARY,
    validation: str = VALIDATION_CERTIFIED,
    memory_budget_defaulted: bool = False,
) -> tuple[dict[str, object], np.ndarray]:
    """Attach the public input-layout representation and check the contract."""
    payload, rows = require_low_weight_result(result, expected_cols=expected_cols)
    # The last word, after every producer stage (a tb=2 metric
    # re-retention or an opt-in completion pass can stamp its own
    # narrower certificate): a truncated search certifies nothing.
    if payload.get("result_truncated") is True:
        revoke_truncated_completion_claims(payload)
    if memory_budget_defaulted:
        _disclose_defaulted_memory_budget(payload)
    payload.setdefault(
        "lw_search_representation",
        _raw_low_weight_search_representation(int(tb)),
    )
    _stamp_completion_policy(payload, completion_policy)
    # Last word on the published views; see the automorphism contract stage.
    attach_diagnostics_level(payload, diagnostics)
    attach_validation_level(payload, validation)
    return payload, rows


def _generate_low_weight_codewords_impl(
    matrix: np.ndarray,
    *,
    tmp_dir: str | None = None,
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
    seed: int = DEFAULT_SEED,
    low_weight_method: str = "random-ge",
    memory_budget_mb: int = 0,
    profile: bool = False,
    progress: bool | None = None,
    diagnostics: str | None = None,
    validation: str | None = None,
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
    decompose: bool = False,
    engine_options: Mapping[str, Any] | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    """Generate verified low-weight rows on the internal option vocabulary.

    `find_low_weight_codewords` is the public entry point.
    """
    tmp_dir = scratch_dir(tmp_dir)
    values = dict(locals())
    with publication_boundary() as publications:
        config = _generate_low_weight_codewords_configuration_stage(values)
        transport_result = _generate_low_weight_codewords_transport_stage(config)
        payload, rows = _generate_low_weight_codewords_result_contract_stage(
            transport_result,
            expected_cols=int(config.prepared_code.cols),
            tb=int(config.prepared_code.tb),
            completion_policy=config.low_weight.completion_policy,
            diagnostics=config.transport.diagnostics,
            validation=config.transport.validation,
            memory_budget_defaulted=config.resources.memory_budget_defaulted,
        )
        payload.setdefault(
            "direct_sum",
            direct_sum.direct_sum_summary(config, requested=config.call.decompose),
        )
        if payload.get("status") == "ok":
            remaining_sec()  # the validated rows are returned and stored only inside the call deadline
            publications.commit()
    # Refuse the result and keep the run's outputs: any store this call wrote stays on disk
    # described by its own payload, so a `required` refusal keeps that
    # evidence available for inspection.
    enforce_completion_policy(payload, policy=config.low_weight.completion_policy)
    return payload, rows


def _generate_low_weight_codewords_transport_impl(
    _prepared: SearchPlan,
) -> tuple[dict[str, object], np.ndarray]:
    """Execute the low-weight phase for a prepared `SearchPlan`.

    The plan owns normalized input, resolved budgets, method configuration
    and storage policy. This phase dispatches the selected native adapter,
    validates and finalizes the returned rows, and applies codeword-store
    policy.

    Returns `(payload, vectors)` with original-frame verified binary rows.
    """
    call = _prepared.call
    assert isinstance(call, GenerateLowWeightCodewordsConfig)
    tmp_dir = call.tmp_dir
    max_exhaustive_rows = _prepared.low_weight.budget["max_exhaustive_rows"]
    max_vectors = _prepared.low_weight.budget["max_vectors"]
    trials = _prepared.low_weight.budget["trials"]
    stab_trials = _prepared.low_weight.budget["stab_trials"]
    stab_target = _prepared.low_weight.budget["stab_target"]
    low_weight_timeout_sec = _prepared.resources.low_weight_timeout_sec
    threads = call.threads
    worker_thread_budget = call.worker_thread_budget
    tb = _prepared.prepared_code.tb
    seed = call.seed
    # One budget per call, measured when the plan was built: every stage gets
    # the same positive value.
    memory_budget_mb = int(_prepared.resources.memory_budget_mb)
    native_memory_budget_mb = memory_budget_mb
    native_memory_budget_defaulted = _prepared.resources.memory_budget_defaulted
    completion_max_bytes = int(memory_budget_mb) * (1 << 20)
    memory_guard_rows = _prepared.resources.memory_guard_rows
    profile = call.profile
    progress = call.progress
    diagnostics_level = _prepared.transport.diagnostics
    validation_level = _prepared.transport.validation
    stern_params = call.stern_params
    stern_seed_count = call.stern_seed_count
    random_ge_params = call.random_ge_params
    low_weight_class_count = call.low_weight_class_count
    store_in = call.store_in
    store_out = call.store_out
    store_format = call.store_format
    store_append = call.store_append
    # ------------------------------------------------------------------
    # Phase 1: normalize the input matrix and build the low-weight-only argv.
    # ------------------------------------------------------------------
    matrix_bin = _prepared.prepared_code.matrix
    codeword_input_meta = _prepared.codeword_input_meta
    codeword_input_vectors = _prepared.codeword_input_vectors
    codeword_input_rows_loaded = _prepared.codeword_input_rows_loaded
    codeword_input_retained_classes = _prepared.codeword_input_retained_classes
    low_weight_budget = _prepared.low_weight.budget
    low_weight_explicit_keys = _prepared.low_weight.explicit_budget_keys
    trials_for_external_helper = _prepared.trials_for_external_helper
    threads_eff = _prepared.resources.effective_threads
    lw_mode_norm = _prepared.low_weight.method
    native_lw_mode = _prepared.low_weight.native_method
    if lw_mode_norm == COUNT_LW_MODE:
        payload, count_rows = run_count_plan(_prepared)
        return _bz_generation_result(_prepared, payload, count_rows, transport=COUNT_TRANSPORT)
    if lw_mode_norm == BZ_LW_MODE:
        payload, bz_rows = run_bz_plan(_prepared)
        return _bz_generation_result(_prepared, payload, bz_rows)
    if is_stern_ge_mode(lw_mode_norm):
        # Stern runs the windowing kernel directly.
        payload, vectors_out = _run_stern_family_low_weight(
            matrix_bin,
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
            tb=int(tb),
            diagnostics=diagnostics_level,
            validation=validation_level,
            prepared_code=_prepared.prepared_code,
            tmp_dir=tmp_dir,
        )
        stern_budget = dict(low_weight_budget)
        stern_params_resolved = payload.get("params", {})
        if isinstance(stern_params_resolved, dict):
            stern_budget["trials"] = int(stern_params_resolved.get("iterCount", stern_budget["trials"]))
        if stern_params_resolved or payload.get("heuristic_ge_backend") == "exhaustive":
            _attach_low_weight_budget(payload, budget=stern_budget)
        else:
            payload["low_weight_skipped_reason"] = "zero-rank or zero-column matrix"
            _attach_low_weight_budget(
                payload,
                budget=stern_budget,
                low_weight_used=False,
                explicit_keys=low_weight_explicit_keys,
            )
        payload, vectors_out = _finalize_generated_codeword_store(
            payload,
            vectors_out,
            tb=int(tb),
            store_in=store_in,
            codeword_input_meta=codeword_input_meta,
            codeword_input_vectors=codeword_input_vectors,
            codeword_input_rows_loaded=codeword_input_rows_loaded,
            codeword_input_retained_classes=codeword_input_retained_classes,
        )
        return payload, vectors_out
    # Resolve the finite native cap once: the direct-result and native-store
    # transports consume the same budget; only the transport label differs.
    direct_result_memory_budget_mb = int(native_memory_budget_mb)
    direct_result_accumulation_bounded = bool(native_memory_budget_defaulted)
    native_tuning = _plan_tuning(_prepared)
    native_argv = _build_automorphisms_argv(
        show_progress=progress,
        backend_effective="none",
        desauto_cmd=_binding_runtime.resolve_cmd_path("desauto"),
        desauto_base_size=0,
        timeout_sec=0.0,
        tmp_dir=tmp_dir,
        seed=int(seed),
        max_exhaustive_rows=int(max_exhaustive_rows),
        max_vectors=int(max_vectors),
        low_weight_class_count=low_weight_class_count,
        trials=int(trials),
        stab_trials=int(stab_trials),
        stab_target=int(stab_target),
        low_weight_timeout_sec=float(low_weight_timeout_sec),
        threads=int(threads),
        worker_thread_budget=worker_thread_budget,
        tb=int(tb),
        low_weight_method=str(native_lw_mode),
        max_generators=0,
        add_b=False,
        add_b_to_checks=False,
        memory_budget_mb=int(direct_result_memory_budget_mb),
        memory_budget_defaulted=bool(native_memory_budget_defaulted),
        random_ge_params=random_ge_params,
        trial_budget="trials" in low_weight_explicit_keys and int(trials) > 0,
        profile=bool(profile),
        dump_vectors_path=None,
        tuning=native_tuning,
    )  # direct-result native argv (memory_budget_mb bounded above)
    # Native random-GE retention is keyed by the resolved tb-derived metric on
    # every valid layout. Exact-backend completeness remains separately gated
    # by the native class-retention certificate and the tb=2 Hamming closure.
    # Opt-in rowspace class completion for random-GE, resolved once for both
    # transports.
    completion_request = _random_ge_completion_request(random_ge_params)

    def finish_generated_rows(payload: dict[str, object], rows: Any) -> tuple[dict[str, object], np.ndarray]:
        """Retain and complete, annotate and store the rows of the direct-result transport."""
        metric_reretention_basis = (
            None
            if _prepared.low_weight.completion_policy == COMPLETION_MODE_OFF
            else _metric_reretention_basis_for_payload(matrix_bin, payload, tb=int(tb))
        )
        native_metric_completion_needed = metric_reretention_basis is not None
        opt_in_basis, opt_in_above_ceiling = _random_ge_completion_plan(
            matrix_bin,
            payload,
            request=completion_request,
            native_lw_mode=native_lw_mode,
            input_basis=_prepared.prepared_code.basis,
        )
        _attach_resolved_headline_weight_metric(payload, tb=int(tb))
        if (
            not bool(payload.get("native_class_retention_applied", False))
            or native_metric_completion_needed
            or opt_in_basis is not None
        ):
            payload, rows = _apply_low_weight_class_retention_to_payload_rows(
                payload,
                rows,
                low_weight_class_count=low_weight_class_count,
                max_vectors=max_vectors,
                tb=int(tb),
                completion_basis=(opt_in_basis if metric_reretention_basis is None else metric_reretention_basis),
                completion_rank=(
                    PYTHON_COMPLETION_MAX_RANK
                    if native_metric_completion_needed
                    else (completion_request.rank_limit if opt_in_basis is not None else 0)
                ),
                completion_combination_limit=(completion_request.combination_limit if opt_in_basis is not None else 0),
                completion_max_bytes=completion_max_bytes,
                diagnostics=diagnostics_level,
            )
            if opt_in_basis is not None:
                payload["random_ge_completion_opt_in"] = True
                _apply_random_ge_completion_proof_gate(payload, above_ceiling=opt_in_above_ceiling)
        _annotate_low_weight_payload(payload, requested_lw_mode=lw_mode_norm, native_lw_mode=native_lw_mode)
        _attach_low_weight_budget(payload, budget=low_weight_budget)
        return _finalize_generated_codeword_store(
            payload,
            rows,
            tb=int(tb),
            store_in=store_in,
            codeword_input_meta=codeword_input_meta,
            codeword_input_vectors=codeword_input_vectors,
            codeword_input_rows_loaded=codeword_input_rows_loaded,
            codeword_input_retained_classes=codeword_input_retained_classes,
        )

    native_runtime._require_automorphism_native_extension()

    # ------------------------------------------------------------------
    # Phase 2A: the native-store fast path writes a packed store directly.
    # ------------------------------------------------------------------
    native_store_allowed = (
        store_out is not None
        and codeword_input_vectors is None
        and not bool(store_append)
        and str(store_format).strip().lower() == "packed"
        and str(native_lw_mode) == "random-ge"
        # The native-store fast path returns the kernel's own rows and skips
        # the retention/completion stage below, so an explicit completion
        # request disables the shortcut and takes the direct-result roundtrip.
        and not completion_request.enabled
        and hasattr(native_runtime._automorphism_native, "run_native_low_weight_store_binary")
    )
    if native_store_allowed:
        assert store_out is not None
        native_stage = StagedStore.create(store_out)
        native_stage.temporary.unlink()
        try:
            payload = _binding_transport.run_native_low_weight_store_nanobind(
                native_runtime._automorphism_native,
                matrix_bin=matrix_bin,
                output_path=str(native_stage.temporary),
                argv=native_argv,
                matrix_binary_blob=matrix_binary_blob,
            )
            payload.setdefault("binding_transport", "nanobind")
            payload["low_weight_result_transport"] = "native-store"
            annotate_auto_ge_merge(payload, native_tuning)
            _stamp_thread_telemetry(
                payload,
                requested_threads=int(threads),
                resolved_threads=int(threads_eff),
                preserve_native_effective=True,
            )
            if direct_result_accumulation_bounded:
                payload["direct_result_accumulation_bounded"] = True
                payload["direct_result_accumulation_budget_mb"] = int(direct_result_memory_budget_mb)
            _binding_payload.require_ok_payload(
                payload,
                command="native low-weight store binding",
            )
            # A store written without class retention takes the direct-result
            # roundtrip below, which retains the classes in Python.
            if bool(payload.get("native_class_retention_applied", False)):
                _store_meta, vectors_out = _load_codeword_store_for_matrix(
                    native_stage.temporary,
                    cols=int(matrix_bin.shape[1]),
                    matrix=matrix_bin,
                    tb=int(tb),
                    validate=True,
                )
                _attach_resolved_headline_weight_metric(
                    payload,
                    tb=int(tb),
                )
                payload, vectors_out = _dedup_low_weight_payload_rows(
                    payload,
                    vectors_out,
                    tb=int(tb),
                )
                payload["native_store_staged_bytes"] = int(_store_meta.get("bytes", 0) or 0)
                payload["native_store_validated_before_persistence"] = True
                payload["codeword_output_native_direct"] = True
                _annotate_low_weight_payload(
                    payload,
                    requested_lw_mode=lw_mode_norm,
                    native_lw_mode=native_lw_mode,
                )
                _attach_low_weight_budget(
                    payload,
                    budget=low_weight_budget,
                )
                return payload, vectors_out
        finally:
            native_stage.discard()

    # ------------------------------------------------------------------
    # Phase 2B: the direct-result path returns the discovered rows in memory.
    # ------------------------------------------------------------------
    payload, vectors_blob = _binding_transport.run_native_low_weight_nanobind(
        native_runtime._automorphism_native,
        matrix_bin=matrix_bin,
        argv=native_argv,
        matrix_binary_blob=matrix_binary_blob,
    )
    remaining_sec()  # a passed deadline stops before the rows are parsed and reported
    payload.setdefault("binding_transport", "nanobind")
    payload["low_weight_result_transport"] = "direct_result"
    annotate_auto_ge_merge(payload, native_tuning)
    if direct_result_accumulation_bounded:
        payload["direct_result_accumulation_bounded"] = True
        payload["direct_result_accumulation_budget_mb"] = int(direct_result_memory_budget_mb)
    _stamp_thread_telemetry(
        payload,
        requested_threads=int(threads),
        resolved_threads=int(threads_eff),
        preserve_native_effective=True,
    )
    _binding_payload.require_ok_payload(payload, command="native low-weight binding")
    try:
        vectors_out = read_matrix_binary_blob_packed(vectors_blob)
    finally:
        del vectors_blob
    return finish_generated_rows(payload, vectors_out)


# Captured once from the real signature: plan validation uses the published
# defaults even when a test or application monkeypatches the callable.
_GENERATE_LOW_WEIGHT_DEFAULTS = MappingProxyType(
    {
        **function_defaults(_generate_low_weight_codewords_impl, exclude="engine_options"),
        **{key: KERNEL_TUNING_DEFAULTS[key] for key in LOW_WEIGHT_TUNING_KEYS},
    }
)
