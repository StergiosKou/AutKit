"""Execute a prepared automorphism plan through the native engine and Desauto.

In-process and subprocess routes share arguments.
Retries handle helper aborts and base-size exhaustion.
"""

from __future__ import annotations

import contextlib
import tempfile
import time

from .._linalg.packing import PackedRows
from ..bindings import _runtime as _binding_runtime
from ..bindings import _transport as _binding_transport
from ..runtime.matrix_runtime_io import (
    matrix_binary_blob,
    read_matrix_binary_blob_packed,
    read_native_matrix,
    write_matrix_binary,
)
from ..runtime.deadline import (
    DeadlineExceeded,
    exact_stage_in_process,
    helper_time_left,
    low_weight_share,
    remaining_sec,
)
from ..runtime import runtime_paths as _runtime_paths
from ..runtime.runtime_paths import private_scratch, scratch_dir
from . import generation_pipeline, native_runtime
from .certification import _annotate_desauto_invariant_scope, _finalize_desauto_generators_and_order
from .completion import VerifiedInvariantSet, _safe_payload_value, _safe_text_field, _safe_timeout_duration
from .desauto import (
    _build_automorphisms_argv,
    _desauto_abort_retry_trigger,
    _desauto_base_size_exhausted_trigger,
    _desauto_base_size_retry_value,
    _desauto_failure_summary,
    _desauto_source_for_direct_vectors,
    _desauto_timeout_result,
)
from .low_weight_feed import (
    merge_generation_payload,
    _attach_codeword_input_payload,
    _copy_desauto_feed_evidence,
    _prepare_desauto_invariant_feed,
    _save_codeword_output_for_payload,
    _save_codeword_output_metadata_only,
)
from .native_runtime import _NativeCommandError, _stamp_thread_telemetry
from .plan import FindAutomorphismsConfig, SearchPlan
from .storage import staged_store_write
from .search_options import (
    _RANDOM_GE_LW_MODES,
    _annotate_low_weight_payload,
    _attach_low_weight_budget,
    _low_weight_method_label,
    _reported_or_computed_invariant_span,
    _union_low_weight_vectors,
    resolve_block_constraint,
)
from .generation_pipeline import _derive_low_weight_plan, _plan_tuning
from .search_pipeline import (
    _run_verified_exact_backend,
    _validated_known_subgroup_generators,
    _verified_invariants_from_rows,
)


def _retry_failed_exact_stage(
    prepared: SearchPlan,
    verified: VerifiedInvariantSet | None,
    failure: object,
) -> dict[str, object] | None:
    """Apply the Desauto recovery policy to one failed result, in order.

    A Desauto abort on supplied rows is retried with those rows unioned with a
    random-GE search; base-size exhaustion is retried with the next `-mb` rung.
    Returns `None` when neither applies.
    """
    trigger = _desauto_abort_retry_trigger(failure)
    if trigger:
        retried = _retry_external_vectors_after_desauto_abort(prepared, verified, failure, trigger)
        if retried is not None:
            return retried
    trigger = _desauto_base_size_exhausted_trigger(failure)
    if trigger:
        return _retry_after_desauto_base_size_exhausted(prepared, verified, failure, trigger)
    return None


def _exact_stage_timeout(*, native_low_weight_sec: float) -> float:
    """Desauto's timeout (`0` = unbounded): the time left before the call deadline, less the helper reserve.

    The native low-weight budget the helper spends first is taken off. With
    no time left it raises `DeadlineExceeded` before starting Desauto.
    """
    left = helper_time_left()
    if left is None:
        return 0.0
    exact = left - max(0.0, native_low_weight_sec)
    if exact <= 0.0:
        raise DeadlineExceeded("call deadline passed before the exact stage")
    return exact


def _retry_external_vectors_after_desauto_abort(
    _prepared: SearchPlan,
    _verified: VerifiedInvariantSet | None,
    failure: object,
    trigger: str,
) -> dict[str, object] | None:
    """Retry once after a Desauto abort with the supplied rows unioned with a random-GE search."""
    call = _prepared.call
    assert isinstance(call, FindAutomorphismsConfig)
    backend_effective = _prepared.exact_backend.effective
    vectors_bin = _prepared.vectors
    if (
        not bool(call.desauto_vector_retry)
        or not _runtime_paths.desauto_needed_for_backend(backend=str(backend_effective))
        or str(backend_effective) != "desauto"
        or vectors_bin is None
    ):
        return None
    matrix_bin = _prepared.prepared_code.matrix
    tb = _prepared.prepared_code.tb
    threads_eff = _prepared.resources.effective_threads
    add_b = resolve_block_constraint(call.add_b, tb=tb, backend=backend_effective)
    if _verified is None:
        raise RuntimeError("Desauto vector retry lost verified invariants")

    retry_class_count = max(2, int(call.low_weight_class_count))
    recovery_plan = _derive_low_weight_plan(
        _prepared,
        matrix=matrix_bin,
        low_weight_method="random-ge",
        stern_params=None,
        stern_seed_count=None,
        max_vectors=0,
        low_weight_class_count=retry_class_count,
        store_in=None,
        store_validate=True,
        store_class_count=0,
        store_out=None,
        store_format="auto",
        store_append=False,
    )
    recovery_raw = generation_pipeline._run_low_weight_plan(recovery_plan)
    native_payload = recovery_raw.payload
    assert recovery_raw.rows is not None
    native_vectors = recovery_raw.rows
    if isinstance(native_vectors, PackedRows):
        native_vectors = native_vectors.dense()
    expanded_vectors, _ = _union_low_weight_vectors(
        _verified.rows.dense() if isinstance(_verified.rows, PackedRows) else _verified.rows,
        native_vectors,
        cols=int(matrix_bin.shape[1]),
    )
    if int(expanded_vectors.shape[0]) <= int(_verified.rows.shape[0]):
        return None

    retry_feed_payload, expanded_vectors = _prepare_desauto_invariant_feed(
        matrix_bin,
        dict(native_payload),
        expanded_vectors,
        tb=int(tb),
        memory_budget_mb=int(_prepared.resources.memory_budget_mb),
        block_constraint_applied=bool(add_b),
        input_basis=_prepared.prepared_code.basis,
    )
    expanded_invariants = _verified_invariants_from_rows(
        _prepared,
        retry_feed_payload,
        expanded_vectors,
        transport="desauto-vector-retry",
        rows_verified=recovery_raw.rows_verified,
        auxiliary_rows=_verified.auxiliary_rows,
    )
    retry_payload, _ = _run_verified_exact_backend(
        _prepared,
        expanded_invariants,
        desauto_vector_retry=False,
    )
    merge_generation_payload(retry_payload, native_payload)
    timeout_duration = _safe_timeout_duration(_safe_payload_value(native_payload, "low_weight_timeout_sec"))
    if timeout_duration is not None:
        # The recovery search owns this finite budget.  Preserve its
        # scalar duration even when expiry occurs while constructing the
        # exact-backend feed and the finalizer replaces the proof payload.
        retry_payload.setdefault("low_weight_timeout_sec", timeout_duration)
    # The caller supplied the original invariant rows, but this recovery
    # route really did execute a new low-weight search.  Stamp that fact
    # before returning through the outer exact-backend finalizer so its
    # normal direct-vector telemetry cannot erase the recovery budget.
    _attach_low_weight_budget(
        retry_payload,
        budget=dict(recovery_plan.low_weight.budget),
        low_weight_used=True,
        explicit_keys=recovery_plan.low_weight.explicit_budget_keys,
    )
    retry_payload["desauto_vector_fallback"] = "expanded-after-desauto-abort"
    retry_payload["desauto_vector_fallback_reason"] = (
        f"desauto aborted on the supplied invariant rows ({trigger}: {_desauto_failure_summary(failure)}); "
        "retried once with those rows unioned with a random-GE search within the low-weight time budget"
    )
    if "effective_threads" in native_payload:
        retry_payload["effective_threads"] = native_payload["effective_threads"]
    _stamp_thread_telemetry(
        retry_payload,
        requested_threads=int(call.threads),
        resolved_threads=int(threads_eff),
        preserve_native_effective=True,
    )
    retry_payload["vectors_input_rows"] = int(expanded_vectors.shape[0])
    _attach_codeword_input_payload(
        retry_payload,
        path=call.store_in,
        meta=_prepared.codeword_input_meta,
        rows=_prepared.codeword_input_rows_loaded,
        duplicate_rows_removed=_prepared.codeword_input_duplicate_rows_removed,
        rows_after_class_filter=_prepared.codeword_input_rows_after_class_filter,
        retained_classes=_prepared.codeword_input_retained_classes,
    )
    return retry_payload


def _retry_after_desauto_base_size_exhausted(
    _prepared: SearchPlan,
    _verified: VerifiedInvariantSet | None,
    failure: object,
    trigger: str,
) -> dict[str, object] | None:
    """Retry the same search with the next `-mb` ladder rung.

    Each level strictly increases `desauto_base_size` up to a bound on Leon's
    permutation degree, so the recursion is bounded. Under the block constraint
    Leon sees the block-row mark and each block row once, or (with a coordinate
    outside every check row) each block row twice and the invariant ones three
    times; twice the block rows bounds both. Returns `None` once the bound was
    reached, so the caller raises the original failure.
    """
    if _verified is None:
        raise RuntimeError("Desauto base-size retry lost verified invariants")
    call = _prepared.call
    assert isinstance(call, FindAutomorphismsConfig)
    add_b = resolve_block_constraint(call.add_b, tb=int(_prepared.prepared_code.tb), backend="desauto")
    matrix_gadget_headroom = 16 if _plan_tuning(_prepared).get("desauto_mode") == "matrix" else 0
    fed = max(_fed_rows(_verified), int(_prepared.vectors.shape[0]) if _prepared.vectors is not None else 0)
    degree = (
        int(_prepared.prepared_code.cols)
        + fed
        + 2 * _engine_block_rows(_prepared, add_b=add_b)
        + matrix_gadget_headroom
    )
    # The engine may have chosen the size itself (a doubled block-row layout); the failed run reports it.
    reported = _safe_payload_value(failure, "desauto_base_size", 0)
    previous_base_size = (
        reported if type(reported) is int and reported > 0 else int(max(0, _prepared.exact_backend.base_size))
    )
    next_base_size = _desauto_base_size_retry_value(failure, previous_base_size, degree)
    if next_base_size <= 0:
        return None
    retry_payload, _ = _run_verified_exact_backend(
        _prepared,
        _verified,
        desauto_base_size=next_base_size,
        desauto_vector_retry=bool(_prepared.call.desauto_vector_retry),
    )
    ladder = list(retry_payload.get("desauto_base_size_retry", {}).get("ladder", []))
    ladder.insert(
        0,
        {
            "previous_desauto_base_size": int(previous_base_size),
            "retry_desauto_base_size": int(next_base_size),
        },
    )
    retry_payload["desauto_base_size_retry"] = {
        "trigger": str(trigger),
        "reason": _desauto_failure_summary(failure),
        "ladder": ladder,
    }
    return retry_payload


def _annotate_native_backend_payload(
    payload: dict[str, object],
    _prepared: SearchPlan,
    *,
    desauto_cmd: str,
    desauto_note: str,
    dump_vectors_path_effective: str | None,
) -> dict[str, object]:
    """Stamp the shared post-run provenance onto one native backend payload.

    The in-process engine and the killable helper publish the same
    telemetry, backend resolution, codeword-store, budget, generator, and
    invariant-scope annotations; only their transport stamps differ.
    """
    call = _prepared.call
    assert isinstance(call, FindAutomorphismsConfig)
    matrix_bin = _prepared.prepared_code.matrix
    vectors_bin = _prepared.vectors
    tb = _prepared.prepared_code.tb
    threads = call.threads
    threads_eff = _prepared.resources.effective_threads
    backend_effective = _prepared.exact_backend.effective
    lw_mode_norm = _prepared.low_weight.method
    store_in = call.store_in
    store_out = call.store_out
    add_b = resolve_block_constraint(call.add_b, tb=tb, backend=backend_effective)
    need_desauto = _runtime_paths.desauto_needed_for_backend(backend=str(backend_effective))
    native_thread_telemetry_authoritative = (
        vectors_bin is None and lw_mode_norm in _RANDOM_GE_LW_MODES
    ) or vectors_bin is not None
    direct_vectors_evidence = _prepared.direct_vectors_evidence
    _stamp_thread_telemetry(
        payload,
        requested_threads=int(threads),
        resolved_threads=int(threads_eff),
        preserve_native_effective=native_thread_telemetry_authoritative,
    )
    _annotate_low_weight_payload(
        payload,
        requested_lw_mode=lw_mode_norm,
        native_lw_mode=_prepared.low_weight.native_method,
    )
    if need_desauto:
        _runtime_paths.attach_desauto_resolution(
            payload,
            requested=str(call.desauto_path) if call.desauto_path is not None else "desauto",
            resolved=str(desauto_cmd),
            note=str(desauto_note),
        )
    if _prepared.vectors_duplicate_rows_removed:
        payload["external_duplicate_rows_removed"] = int(_prepared.vectors_duplicate_rows_removed)
    _attach_codeword_input_payload(
        payload,
        path=store_in,
        meta=_prepared.codeword_input_meta,
        rows=_prepared.codeword_input_rows_loaded,
        duplicate_rows_removed=_prepared.codeword_input_duplicate_rows_removed,
        rows_after_class_filter=_prepared.codeword_input_rows_after_class_filter,
        retained_classes=_prepared.codeword_input_retained_classes,
    )
    if vectors_bin is not None:
        _copy_desauto_feed_evidence(payload, direct_vectors_evidence)
    # A backend-free run with a row destination stores its finalized rows afterwards.
    finalized_later = backend_effective == "none" and (
        _prepared.output.dump_vectors_sink is not None or bool(_prepared.output.dump_vectors_path)
    )
    if store_out is not None and not finalized_later and (vectors_bin is not None or dump_vectors_path_effective):
        # Staged: inside the call's publication boundary the store waits for its commit.
        with staged_store_write(store_out, append=bool(call.store_append)) as staged_path:
            if vectors_bin is not None:
                payload, _saved_vectors = _save_codeword_output_for_payload(
                    payload,
                    vectors_bin,
                    path=staged_path,
                    storage=call.store_format,
                    append=bool(call.store_append),
                    tb=int(tb),
                    preserve_backend_feed=True,
                    original_matrix=matrix_bin,
                )
            else:
                _save_codeword_output_metadata_only(
                    payload,
                    read_native_matrix(str(dump_vectors_path_effective)),
                    path=staged_path,
                    storage=call.store_format,
                    append=bool(call.store_append),
                )
        payload["codeword_output_path"] = str(store_out)
    _attach_low_weight_budget(
        payload,
        budget=_prepared.low_weight.budget,
        low_weight_used=_prepared.low_weight_used,
        explicit_keys=_prepared.low_weight.explicit_budget_keys,
    )
    _finalize_desauto_generators_and_order(
        matrix_bin,
        payload,
        tb=int(tb),
        block_constraint_applied=bool(add_b),
        input_basis=_prepared.prepared_code.basis,
        input_pivots=_prepared.prepared_code.pivots,
        supplied_rows_stabilizer=bool(getattr(call, "supplied_rows_stabilizer", False)),
        intersect_code_rowspace=str(getattr(call, "desauto_mode", "code") or "code") == "matrix",
    )
    _annotate_desauto_invariant_scope(
        payload,
        backend_effective=backend_effective,
        source=(
            _desauto_source_for_direct_vectors(store_in=store_in)
            if vectors_bin is not None
            else _low_weight_method_label(lw_mode_norm)
        ),
        invariant_rows_complete=_prepared.direct_vectors_complete if vectors_bin is not None else None,
        invariant_rows_span_input_rank=(
            _reported_or_computed_invariant_span(payload, _prepared.prepared_code, vectors_bin)
            if vectors_bin is not None
            else bool(payload.get("completion_spans_input_rank", False))
        ),
        invariant_metric=(
            str(direct_vectors_evidence.get("desauto_invariant_metric", "") or "")
            if vectors_bin is not None
            else str(payload.get("desauto_invariant_metric", "") or "")
        ),
        invariant_rows_scope=(
            str(direct_vectors_evidence.get("desauto_invariant_rows_scope", "") or "")
            if vectors_bin is not None
            else str(payload.get("desauto_invariant_rows_scope", "") or "")
        ),
        tb=int(tb),
        block_constraint_applied=bool(add_b),
    )
    return payload


def _count_desauto_attempt(payload: dict[str, object], wall_sec: float) -> dict[str, object]:
    """Add one Desauto attempt, and the wall time of its native run, to `payload`'s running totals.

    The totals cover the runs behind this payload's group: an exact stage and its base-size retries. A
    successful run that never reached Desauto (an analytic group, or no exact backend) adds nothing, and a
    timeout, which reports no group, carries no totals.
    """
    if _safe_text_field(payload, "status") != "ok" or _safe_text_field(payload, "backend_method") != "desauto":
        return payload
    attempts = payload.get("desauto_attempts")
    total_sec = payload.get("time_desauto_total_sec")
    payload["desauto_attempts"] = (attempts if isinstance(attempts, int) else 0) + 1
    payload["time_desauto_total_sec"] = (total_sec if isinstance(total_sec, float) else 0.0) + float(wall_sec)
    return payload


def _fed_rows(verified: VerifiedInvariantSet) -> int:
    """The rows the exact stage is fed: the verified codeword rows and any supplied auxiliary rows."""
    auxiliary = verified.auxiliary_rows
    return int(verified.rows.shape[0]) + (0 if auxiliary is None else int(auxiliary.shape[0]))


def _engine_block_rows(prepared: SearchPlan, *, add_b: bool) -> int:
    """The block rows the engine adds under the block constraint: one per coordinate block, none for `tb <= 1`."""
    tb = int(prepared.prepared_code.tb)
    return int(prepared.prepared_code.cols) // tb if add_b and tb > 1 else 0


def _leon_only_as_fallback(
    _prepared: SearchPlan,
    _verified: VerifiedInvariantSet | None,
    *,
    add_b: bool,
    known_generators: int,
) -> bool:
    """Whether the exact stage tries the in-process solver first, so Leon runs only if it declines.

    It predicts the engine's gate (`try_run_in_process_desauto`) from the
    limits the engine exports: a code of at most `IN_PROCESS_DESAUTO_MAX_DEGREE`
    columns and `IN_PROCESS_DESAUTO_MAX_INVARIANT_ROWS` rows (the fed rows and
    each block row once, an upper bound on what the engine counts), with no
    Leon tuning option, known-subgroup seed or explicit helper. The solver can
    still decline on its node or memory budget; the engine then hands an
    unchecked run back. Without the in-process engine (a run through the
    `automorphisms` helper alone) the limits are unknown here, so the binary
    is checked up front.
    """
    call = _prepared.call
    assert isinstance(call, FindAutomorphismsConfig)
    if call.desauto_path is not None or known_generators or int(_prepared.exact_backend.base_size) > 0:
        return False
    tuning = _plan_tuning(_prepared)
    if tuning.get("desauto_mode", "code") != "code":
        return False
    if any(
        int(tuning[key]) > 0 for key in ("desauto_strong_gens", "desauto_reduce_threshold", "desauto_max_word_length")
    ):
        return False
    limits = native_runtime.in_process_desauto_limits()
    cols = int(_prepared.prepared_code.cols)
    if limits is None or _verified is None or not 0 < cols <= limits[0]:
        return False
    return _fed_rows(_verified) + _engine_block_rows(_prepared, add_b=add_b) <= limits[1]


# The engine's stop when the in-process solver declines a --desauto-unchecked run
# (automorphisms.cpp kDesautoNeedsCheckMessage): it launched no helper.
_NEEDS_CHECKED_HELPER = "desauto needs a checked helper"


def _needs_checked_helper(failure: object) -> bool:
    return isinstance(failure, dict) and _safe_text_field(failure, "message") == _NEEDS_CHECKED_HELPER


def _run_native_stage(
    _prepared: SearchPlan,
    _verified: VerifiedInvariantSet | None,
    *,
    check_desauto: bool = False,
) -> dict[str, object]:
    """Run the native automorphism engine on a prepared plan.

    With `_verified` the engine runs the exact backend over that verified
    invariant set; without it, a backend-free native low-weight search (or
    external-vector pass). The engine runs in process. Desauto cannot stop
    mid-search, so under a call deadline an exact stage wider than
    `IN_PROCESS_EXACT_MAX_DEGREE` runs as the killable `automorphisms` helper.

    The Desauto binary is smoke-checked only when Leon can run up front (or
    `check_desauto`). When the in-process solver goes first, the first
    candidate goes unchecked with `--desauto-unchecked`: the engine never
    launches it, and if the solver declines it hands the run back, which then
    reruns once with a checked (recorded or freshly probed) binary.
    """
    call = _prepared.call
    assert isinstance(call, FindAutomorphismsConfig)
    matrix_bin = _prepared.prepared_code.matrix
    vectors_bin = _prepared.vectors
    tb = _prepared.prepared_code.tb
    backend_effective = _prepared.exact_backend.effective
    add_b = resolve_block_constraint(call.add_b, tb=tb, backend=backend_effective)
    add_b_to_checks = call.add_b_to_checks
    desauto_path = call.desauto_path
    desauto_base_size = _prepared.exact_backend.base_size
    desauto_known_subgroup_cols = call.desauto_known_subgroup_cols
    tmp_dir = call.tmp_dir
    seed = call.seed
    threads = call.threads
    threads_eff = _prepared.resources.effective_threads
    worker_thread_budget = call.worker_thread_budget
    max_exhaustive_rows = _prepared.low_weight.budget["max_exhaustive_rows"]
    max_vectors = _prepared.low_weight.budget["max_vectors"]
    trials = _prepared.low_weight.budget["trials"]
    stab_trials = _prepared.low_weight.budget["stab_trials"]
    stab_target = _prepared.low_weight.budget["stab_target"]
    low_weight_timeout_sec = _prepared.resources.low_weight_timeout_sec
    memory_budget_mb = int(_prepared.resources.memory_budget_mb)
    native_memory_budget_defaulted = _prepared.resources.memory_budget_defaulted
    profile = call.profile
    progress = call.progress
    max_generators = call.max_generators
    dump_vectors_path = call.dump_vectors_path
    random_ge_params = call.random_ge_params
    low_weight_class_count = call.low_weight_class_count
    store_out = call.store_out
    lw_mode_norm = _prepared.low_weight.method
    native_lw_mode = _prepared.low_weight.native_method
    native_random_ge_generation = vectors_bin is None and lw_mode_norm in _RANDOM_GE_LW_MODES
    native_thread_telemetry_authoritative = native_random_ge_generation or vectors_bin is not None
    need_desauto = _runtime_paths.desauto_needed_for_backend(backend=str(backend_effective))
    if need_desauto and _verified is None:
        raise RuntimeError(
            "exact backend dispatch requires a VerifiedInvariantSet; generation/completion must finish before Desauto"
        )
    known_gens = (
        ()
        if desauto_known_subgroup_cols is None
        else _validated_known_subgroup_generators(
            desauto_known_subgroup_cols,
            degree=int(matrix_bin.shape[1]),
        )
    )
    desauto_note = ""
    desauto_unchecked = False
    if desauto_path is not None or need_desauto:
        deferrable = (
            need_desauto
            and not check_desauto
            and _leon_only_as_fallback(_prepared, _verified, add_b=bool(add_b), known_generators=len(known_gens))
        )
        known = native_runtime.known_checked_desauto_path(desauto_path, tmp_dir=tmp_dir) if deferrable else None
        desauto_unchecked = deferrable and known is None
        desauto_cmd, desauto_note = (
            known
            if known is not None
            else native_runtime.resolve_working_desauto_path(desauto_path, tmp_dir=tmp_dir, smoke=not desauto_unchecked)
        )
    else:
        desauto_cmd = _binding_runtime.resolve_cmd_path("desauto")
    # Share one argument list between in-process and helper execution.
    # Create a private scratch directory only when the call can write sidecars
    # or invoke an external helper; pure in-process calls never touch the disk.
    in_process_exact = exact_stage_in_process(int(matrix_bin.shape[1])) if need_desauto else True
    need_owned_dump = (
        store_out is not None
        and vectors_bin is None
        and not dump_vectors_path
        and _prepared.output.dump_vectors_sink is None
    )
    need_private_scratch = (
        (need_desauto and (not desauto_unchecked or not in_process_exact)) or need_owned_dump or bool(known_gens)
    )
    native_scratch = contextlib.ExitStack()
    native_tmp_dir = (
        native_scratch.enter_context(private_scratch(tmp_dir, "autkit_automorphisms_"))
        if need_private_scratch
        else scratch_dir(tmp_dir)
    )
    failure: object = None
    error: RuntimeError | None = None
    started = time.perf_counter()
    try:
        owned_codeword_dump_path: str | None = None
        dump_vectors_path_effective = dump_vectors_path
        if need_owned_dump:
            with tempfile.NamedTemporaryFile(mode="wb", suffix=".bmat", delete=False, dir=native_tmp_dir) as tf_cw:
                owned_codeword_dump_path = tf_cw.name
            dump_vectors_path_effective = owned_codeword_dump_path
        # Known-subgroup seeding: validated column generators are
        # written one-per-line and handed to the native engine, which extends them
        # by their induced action on the generated invariant rows and passes the
        # resulting group to Leon desauto via -k: for L-coset pruning.
        known_subgroup_cols_path: str | None = None
        if known_gens:
            with tempfile.NamedTemporaryFile("w", suffix=".perms", delete=False, dir=native_tmp_dir) as tf_known:
                for known_row in known_gens:
                    tf_known.write(" ".join(str(int(x)) for x in known_row) + "\n")
                known_subgroup_cols_path = tf_known.name

        if backend_effective == "none":
            left = remaining_sec()
            if vectors_bin is None and left is not None:
                own_lw = float(low_weight_timeout_sec)
                bounded_left = max(1e-3, float(left))
                low_weight_timeout_sec = bounded_left if own_lw <= 0.0 else min(own_lw, bounded_left)
            desauto_timeout_sec = 0.0
        else:
            if vectors_bin is None:
                usable = helper_time_left()
                lw_share = low_weight_share(float(low_weight_timeout_sec))
                if usable is not None:
                    lw_cap = max(1e-3, float(usable) / 2.0)
                    lw_share = lw_cap if lw_share <= 0.0 else min(lw_share, lw_cap)
                low_weight_timeout_sec = lw_share
            desauto_timeout_sec = _exact_stage_timeout(
                native_low_weight_sec=float(low_weight_timeout_sec) if vectors_bin is None else 0.0,
            )
        argv = _build_automorphisms_argv(
            show_progress=progress,
            backend_effective=backend_effective,
            desauto_cmd=desauto_cmd,
            desauto_bundled=desauto_path is None,
            desauto_unchecked=desauto_unchecked,
            desauto_base_size=int(desauto_base_size),
            timeout_sec=desauto_timeout_sec,
            tmp_dir=native_tmp_dir,
            seed=int(seed),
            max_exhaustive_rows=int(max_exhaustive_rows),
            max_vectors=int(max_vectors),
            low_weight_class_count=low_weight_class_count,
            trials=int(trials),
            stab_trials=int(stab_trials),
            stab_target=int(stab_target),
            low_weight_timeout_sec=float(low_weight_timeout_sec),
            threads=int(threads if native_thread_telemetry_authoritative else threads_eff),
            worker_thread_budget=worker_thread_budget if native_random_ge_generation else None,
            tb=int(tb),
            low_weight_method=str(native_lw_mode),
            max_generators=int(max_generators),
            add_b=bool(add_b),
            add_b_to_checks=bool(add_b_to_checks),
            memory_budget_mb=int(memory_budget_mb),
            memory_budget_defaulted=bool(native_memory_budget_defaulted),
            random_ge_params=random_ge_params,
            trial_budget="trials" in _prepared.low_weight.explicit_budget_keys and int(trials) > 0,
            profile=bool(profile),
            dump_vectors_path=dump_vectors_path_effective,
            known_subgroup_cols_path=known_subgroup_cols_path,
            tuning=_plan_tuning(_prepared),
        )

        if need_desauto and not exact_stage_in_process(int(matrix_bin.shape[1])):
            # ------------------------------------------------------------------
            # Desauto cannot stop mid-search: under a call deadline a wide exact
            # stage runs as the killable helper with the same argv, its inputs
            # written as `.bmat` files.
            # ------------------------------------------------------------------
            native_cmd = _binding_runtime.resolve_cmd_path("automorphisms")
            _binding_runtime.assert_executable_available(
                tool="automorphisms",
                requested="automorphisms",
                resolved=native_cmd,
            )
            with tempfile.NamedTemporaryFile(mode="wb", suffix=".bmat", delete=False, dir=native_tmp_dir) as tf_g:
                g_path = tf_g.name
            write_matrix_binary(g_path, matrix_bin)
            cmd = [native_cmd, "--matrix", g_path]
            if vectors_bin is not None:
                with tempfile.NamedTemporaryFile(mode="wb", suffix=".bmat", delete=False, dir=native_tmp_dir) as tf_v:
                    v_path = tf_v.name
                write_matrix_binary(v_path, vectors_bin)
                cmd.extend(["--vectors", v_path])
            # Desauto stops itself at its timeout; the watchdog is the call deadline.
            cmd.extend(argv)
            try:
                # The native planner enforces allocation admission. This budget
                # excludes loader, allocator and solver-child RSS.
                # The helper watches the runner's caller lifeline: if this process dies, it stops Desauto,
                # removes its scratch directory and exits.
                payload = native_runtime._run_json_cmd(cmd)
            except RuntimeError as ex:
                failure = ex
                error = ex
                if isinstance(ex, _NativeCommandError) and ex.payload:
                    _stamp_thread_telemetry(
                        ex.payload,
                        requested_threads=int(threads),
                        resolved_threads=int(threads_eff),
                        preserve_native_effective=native_thread_telemetry_authoritative,
                    )
                    failure = ex.payload
            else:
                payload.setdefault("binding_transport", "subprocess")
                payload["native_binary_path"] = _binding_runtime.canonical_executable_path(native_cmd)
                return _count_desauto_attempt(
                    _annotate_native_backend_payload(
                        payload,
                        _prepared,
                        desauto_cmd=desauto_cmd,
                        desauto_note=desauto_note,
                        dump_vectors_path_effective=dump_vectors_path_effective,
                    ),
                    time.perf_counter() - started,
                )
        else:
            native_runtime._require_automorphism_native_extension()
            sink = _prepared.output.dump_vectors_sink
            if sink is not None and not need_desauto:
                # The same core run, returning its rows to the in-process sink
                # instead of writing a dump file.
                payload, rows_blob = _binding_transport.run_native_low_weight_nanobind(
                    native_runtime._automorphism_native,
                    matrix_bin=matrix_bin,
                    argv=argv,
                    matrix_binary_blob=matrix_binary_blob,
                    vectors_bin=vectors_bin,
                )
                payload = dict(payload)
                payload["low_weight_result_transport"] = "direct_result"
                if rows_blob:
                    sink.rows = read_matrix_binary_blob_packed(rows_blob)
                del rows_blob
            else:
                payload = _binding_transport.run_native_automorphisms_nanobind(
                    native_runtime._automorphism_native,
                    matrix_bin=matrix_bin,
                    vectors_bin=vectors_bin,
                    argv=argv,
                    matrix_binary_blob=matrix_binary_blob,
                )
            payload.setdefault("binding_transport", "nanobind")
            payload = _annotate_native_backend_payload(
                payload,
                _prepared,
                desauto_cmd=desauto_cmd,
                desauto_note=desauto_note,
                dump_vectors_path_effective=dump_vectors_path_effective,
            )
            if _safe_text_field(payload, "status") == "ok":
                return _count_desauto_attempt(payload, time.perf_counter() - started) if need_desauto else payload
            native_runtime.raise_if_helper_memory_stop(payload)
            failure = payload
            error = _NativeCommandError(
                f"status!=ok for native automorphisms binding; payload={payload}",
                returncode=1,
                stdout="",
                stderr="",
                payload=payload,
            )
    finally:
        native_scratch.close()
    # The failed run's scratch is gone before a retry starts its own.
    failed_sec = time.perf_counter() - started
    if desauto_unchecked and _needs_checked_helper(failure):
        left = remaining_sec()
        if left is not None and left <= 0.0:
            raise DeadlineExceeded("the call deadline passed before Desauto could run")
        return _run_native_stage(_prepared, _verified, check_desauto=True)
    retry_payload = _retry_failed_exact_stage(_prepared, _verified, failure)
    if retry_payload is not None:
        return _count_desauto_attempt(retry_payload, failed_sec)
    timed_out = _desauto_timeout_result(failure)
    if timed_out is not None:
        return timed_out
    raise error
