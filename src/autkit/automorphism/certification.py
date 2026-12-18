"""Generator validation and group-scope certification for exact backend results.

Every reported generator is checked against the input rowspace (and the block
structure when blocks are constrained); the group order and its scope
(full code group or subgroup) are derived only from validated generators.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np

from .._finder.group_intersection import _max_entries, block_stabilizer, rowspace_stabilizer
from .._linalg.gf2_rref import gf2_permutations_preserve_rowspace, gf2_rref_pivots, gf2_rref_rows
from .._linalg.packing import pack_rows
from ..matrix_io import as_bin_matrix
from ..runtime.deadline import remaining_sec
from .binary_code_helpers import _standard_block_wreath_generators, _standard_symmetric_generators
from .completion import BLOCK_SUPPORT_COMPLETE_SCOPE, _safe_text_field
from .leon_compat import _is_ascii_decimal, order_from_text
from .graph_automorphism_backends import _perm_group_order_from_generators, graph_constraint_is_canonical
from .permutation_validation import block_projection, validate_image_permutation
from .plan import PreparedCode
from .result import COMPLETE_DESAUTO_FEED_SCOPES

# The full quantum action combines qubit permutations and phase-free local
# Cliffords on a tripled QPCM. Restricted actions retain subgroup scope.
QUANTUM_FULL_GROUP_ACTION = "qpcm-local-clifford"
_ENCODING_ACTIONS = {
    "qpcm": ("qpcm-local-clifford", 3),
    "two_block": ("two-block-symplectic", 2),
    "qubit_permutation": ("qubit-permutation", 2),
    "classical_block_permutation": ("qubit-permutation", 3),
}


def quantum_search_action(payload: Mapping[str, object], n: int) -> tuple[str, int]:
    """Return `(action, degree)` of the group a quantum search computed.

    The action follows the effective search encoding and block layout reported
    by the engine (`search_encoding`, `tb`), and on a graph lane the
    constraint the graph search enumerated (`graph_constraint_group`): the
    full tripled action needs a constraint on the qubit triples.
    """
    encoding = str(payload.get("search_encoding") or "qpcm")
    action, blocks = _ENCODING_ACTIONS.get(encoding, ("unknown", 0))
    tb = payload.get("tb")
    if action == QUANTUM_FULL_GROUP_ACTION and tb is not None and int(str(tb)) != 3:
        action, blocks = f"tb{tb}-block", int(str(tb))
    constraint = payload.get("graph_constraint_group")
    if (
        action == QUANTUM_FULL_GROUP_ACTION
        and constraint is not None
        and not graph_constraint_is_canonical(str(constraint), tb=3)
    ):
        action = f"{constraint}-constrained"
    return action, blocks * int(n)


def restrict_quantum_scope(block: dict[str, object], *, kind: str, payload: Mapping[str, object], n: int) -> str | None:
    """Downgrade a normalized block whose group is narrower than the quantum full code group.

    The group counts as the full code group only when the effective action is
    the tripled QPCM local-Clifford action and every generator has degree 3n.
    A downgraded certificate carries no full-group proof fields. Returns the
    narrower action, or `None` when nothing changed.
    """
    if kind not in {"css", "qpcm"}:
        return None
    action, degree = quantum_search_action(payload, n)
    raw_generators = block.get("generators")
    generators = raw_generators if isinstance(raw_generators, list) else []
    if action == QUANTUM_FULL_GROUP_ACTION and all(len(g) == 3 * int(n) for g in generators):
        return None
    if action == QUANTUM_FULL_GROUP_ACTION:
        action = "non-qpcm-degree"
    certificate = block.get("certificate")
    if isinstance(certificate, dict) and certificate.get("full_code_automorphism_certified") is True:
        reason = f"{action} action (degree {degree}) is a subgroup of the qubit-permutation x local-Clifford group"
        certificate.update(
            full_code_automorphism_certified=False,
            scope=f"{action}-subgroup",
            reason_not_complete=reason,
            mathematical_object=f"{action} automorphism group of the quantum code",
            exact_scope=f"{action}-subgroup-of-quantum-code-automorphism-group",
            completeness_proof=None,
        )
    exactness = block.get("exactness")
    if isinstance(exactness, dict):
        exactness["complete_code_automorphism_result"] = False
    return action


# The facade action of each embedded generator action: the group it names and
# the proof that certifies it when the embedded search is complete.
EMBEDDED_ACTIONS: dict[str, tuple[str, str, str | None]] = {
    "embedded-qubits": (
        "embedded-code-permutation",
        "CSS permutation automorphism group of the embedded code",
        "certified-x-and-z-feeds+exact-group-intersection+validated-generators+exact-order",
    ),
    "embedded-local-clifford": (
        "embedded-local-clifford",
        "local-Clifford automorphism group of the embedded code",
        "certified-tripled-qpcm-search+validated-generators+exact-order",
    ),
    "all-pairs-vertices": (
        "all-pairs-vertex-permutation",
        "all-pairs vertex subgroup of the embedded code's CSS permutation automorphism group",
        None,
    ),
}


def restrict_embedded_scope(block: dict[str, object], *, payload: Mapping[str, object]) -> None:
    """State the embedded-code group of a normalized embedded block in its certificate.

    The certificate names the embedded group that was searched (CSS
    permutation, local-Clifford, or the all-pairs vertex subgroup) and, when
    certified, the proof of that group, in place of the binary-code wording
    of the shared normalizer.
    """
    embedded = payload.get("embedded")
    generator_action = embedded.get("generator_action") if isinstance(embedded, Mapping) else None
    action, group, proof = EMBEDDED_ACTIONS.get(str(generator_action), EMBEDDED_ACTIONS["embedded-qubits"])
    certificate = block.get("certificate")
    if not isinstance(certificate, dict):
        return
    if certificate.get("full_code_automorphism_certified") is True:
        certificate.update(mathematical_object=group, exact_scope=f"{action}-group", completeness_proof=proof)
    else:
        certificate.update(
            mathematical_object=f"validated subgroup of the {group}",
            exact_scope=f"{action}-subgroup",
            completeness_proof=None,
        )


def _subgroup_order_entry_limit() -> int:
    """Stored-entry bound of a subgroup order that filtering or a representation change requires.

    Intact exact backend groups reuse their order. The native chain is bounded
    by the run's memory budget and the call deadline; a memory stop leaves a
    lower bound.
    """
    return _max_entries(None, 0)


def _finalize_desauto_generators_and_order(
    matrix: np.ndarray,
    payload: dict[str, object],
    *,
    tb: int,
    block_constraint_applied: bool,
    input_basis: np.ndarray | None = None,
    input_pivots: Sequence[int] | None = None,
    supplied_rows_stabilizer: bool = False,
    intersect_code_rowspace: bool = False,
) -> None:
    """Validate generators and retain the native order for an intact capture.

    Original-rowspace and block-action checks remain mandatory. If filtering,
    truncation or a representation change affects the captured group, its order
    is calculated by the native permutation engine; an unfinished calculation
    yields only a lower bound. An intact complete Desauto capture needs no
    second group-order calculation.
    """
    # A timed-out backend produced no group; skip rowspace reduction and Schreier-Sims.
    if _safe_text_field(payload, "status") == "timeout":
        return
    # Recursive generation-then-backend branches finalize the inner public call
    # before attaching their low-weight proof to the outer payload.
    if payload.get("desauto_generator_order_finalized") is True:
        return

    checks = as_bin_matrix(matrix)
    degree = int(checks.shape[1])
    raw_generators = payload.get("generators")
    generators = list(raw_generators) if isinstance(raw_generators, (list, tuple)) else []
    try:
        declared_count = int(payload.get("generator_count", len(generators)) or 0)
    except (TypeError, ValueError):
        declared_count = len(generators)
    capture_truncated = bool(
        payload.get("generators_truncated") is not False
        or type(payload.get("generator_count")) is not int
        or declared_count != len(generators)
    )

    basis = gf2_rref_rows(checks) if input_basis is None else np.asarray(input_basis, dtype=np.int8)
    pivots = gf2_rref_pivots(basis) if input_pivots is None else np.asarray(tuple(input_pivots), dtype=np.int64)
    blocks_required = int(tb) > 1
    block_shape_valid = not blocks_required or degree % int(tb) == 0
    n = degree // int(tb) if block_shape_valid else 0
    kept: list[np.ndarray] = []
    invalid_shape = 0
    invalid_code = 0
    invalid_blocks = 0
    rejected_generators = 0
    shaped: list[np.ndarray] = []
    for generator_index, generator in enumerate(generators):
        try:
            shaped.append(
                validate_image_permutation(
                    generator,
                    degree,
                    name=f"backend permutation generator {generator_index}",
                )
            )
        except (TypeError, ValueError):  # noqa: PERF203 - each generator is validated and counted on its own
            invalid_shape += 1
            rejected_generators += 1
    code_preserved = _validated_permutations_preserving_binary_rowspace(
        basis, pivots, list(enumerate(shaped)), len(shaped), rows=checks
    )
    for arr, code_ok in zip(shaped, code_preserved, strict=True):
        block_action_ok = bool(
            not blocks_required or (block_shape_valid and block_projection(arr, n=n, tb=int(tb)) is not None)
        )
        if not code_ok:
            invalid_code += 1
        if not block_action_ok:
            invalid_blocks += 1
        block_ok = not blocks_required or not block_constraint_applied or block_action_ok
        keep = bool(block_ok if supplied_rows_stabilizer else (code_ok and block_ok))
        if keep:
            kept.append(arr)
        else:
            rejected_generators += 1

    # A representation-changing wrapper (the classical-block -> tripled lift)
    # clears the finalization marker and runs this check again.
    # Preserve the original backend token/count across that second pass.
    backend_order = payload.get(
        "desauto_backend_reported_order",
        payload.get("order"),
    )
    backend_declared_count = payload.get(
        "desauto_backend_generator_count",
        declared_count,
    )
    backend_order_text = str(backend_order).strip()
    # A decimal order too long for Python's integer-to-text limit raises; any
    # other token states no exact backend order.
    backend_order_int = order_from_text(backend_order_text) if _is_ascii_decimal(backend_order_text) else None
    backend_nonidentity = any(any(int(image) != source for source, image in enumerate(arr)) for arr in shaped)
    if backend_order_int is not None and backend_order_int > 1 and not backend_nonidentity:
        capture_truncated = True
    native_rejected = payload.get("generators_rejected", 0)
    exact_rowspace_subgroup = False
    rowspace_order = 0
    if (
        intersect_code_rowspace
        and not supplied_rows_stabilizer
        and not capture_truncated
        and invalid_shape == 0
        and invalid_blocks == 0
        and invalid_code > 0
        and type(native_rejected) is int
        and native_rejected == 0
    ):
        try:
            rs = rowspace_stabilizer(
                shaped,
                degree,
                packed_basis=pack_rows(basis),
                pivots=pivots.tolist(),
                max_nodes=10_000_000,
            )
        except RuntimeError:
            rs = None
        if rs is not None:
            kept = [np.asarray(row, dtype=np.int64) for row in cast(list[list[int]], rs["generators"])]
            rowspace_order = int(str(rs["order"]))
            invalid_code = 0
            rejected_generators = 0
            exact_rowspace_subgroup = True
            payload["rowspace_stabilizer"] = {
                "method": str(rs["method"]),
                "group_order": str(rs["group_order"]),
                "order": str(rs["order"]),
                "nodes": int(cast(int, rs["nodes"])),
            }
    nonidentity = any(any(int(image) != source for source, image in enumerate(arr)) for arr in kept)
    if not exact_rowspace_subgroup and backend_order_int is not None and backend_order_int > 1 and not nonidentity:
        capture_truncated = True
    native_order_reused = bool(
        not exact_rowspace_subgroup
        and payload.get("status") == "ok"
        and all(key not in payload or payload[key] is True for key in ("exact", "exact_backend"))
        and not capture_truncated
        and rejected_generators == 0
        and type(native_rejected) is int
        and native_rejected == 0
        and all(key not in payload or payload[key] is False for key in ("order_is_approx", "order_lower_bound_only"))
        and backend_order_int is not None
        and backend_order_int > 0
        and (backend_order_int > 1) == nonidentity
    )
    backend_method = str(payload.get("backend_method", ""))
    analytic_symmetric_proof = bool(
        backend_method == "analytic-symmetric"
        and int(basis.shape[0]) == 0
        and not bool(block_constraint_applied)
        and invalid_shape == 0
        and invalid_code == 0
        and [[int(value) for value in arr.tolist()] for arr in kept] == _standard_symmetric_generators(degree)
        and backend_order_int == math.factorial(degree)
    )
    wreath_candidate = bool(
        backend_method == "analytic-block-wreath"
        and int(basis.shape[0]) == 0
        and blocks_required
        and block_shape_valid
        and bool(block_constraint_applied)
    )
    wreath_order = math.factorial(int(tb)) ** n * math.factorial(n) if wreath_candidate else 0
    analytic_block_wreath_proof = bool(
        wreath_candidate
        and invalid_shape == 0
        and invalid_code == 0
        and invalid_blocks == 0
        and [[int(value) for value in arr.tolist()] for arr in kept]
        == _standard_block_wreath_generators(degree, int(tb))
        and backend_order_int == wreath_order
    )
    entry_limit: int | None = None
    if analytic_symmetric_proof or analytic_block_wreath_proof:
        # The standard full cycle plus adjacent transposition is an exact
        # constant-size proof of S_n.  The canonical lifted and local families
        # are likewise an exact proof of S_tb wr S_n.  A generic bounded
        # Schreier--Sims pass would unnecessarily fail at larger degrees.
        generated_order = wreath_order if analytic_block_wreath_proof else math.factorial(degree)
        capped = False
    elif exact_rowspace_subgroup:
        generated_order, capped = rowspace_order, False
    elif native_order_reused:
        assert backend_order_int is not None
        generated_order, capped = backend_order_int, False
    else:
        entry_limit = _subgroup_order_entry_limit()
        generated_order, capped = _perm_group_order_from_generators(kept, degree, max_permutation_entries=entry_limit)

    rejected = int(rejected_generators + invalid_code if supplied_rows_stabilizer else rejected_generators)
    code_validation_ok = bool(invalid_shape == 0 and invalid_code == 0)
    spans_input_rank = bool(payload.get("desauto_invariant_rows_span_input_rank", False))
    auxiliary_rows = int(payload.get("desauto_external_auxiliary_rows", 0) or 0)
    if supplied_rows_stabilizer and (not code_validation_ok or not spans_input_rank or auxiliary_rows > 0):
        payload["graph_supplied_rows_stabilizer"] = True
    if blocks_required:
        if not block_constraint_applied:
            block_verified: bool | None = False
        elif capture_truncated and not generators:
            block_verified = None
        else:
            block_verified = bool(invalid_shape == 0 and invalid_blocks == 0)
    else:
        block_verified = True
    order_matches = bool(
        exact_rowspace_subgroup
        or (not capped and backend_order_int is not None and int(backend_order_int) == int(generated_order))
    )

    payload["desauto_generator_order_finalized"] = True
    payload["desauto_backend_reported_order"] = None if backend_order is None else str(backend_order)
    try:
        payload["desauto_backend_generator_count"] = int(backend_declared_count)
    except (TypeError, ValueError):
        payload["desauto_backend_generator_count"] = int(declared_count)
    payload["generators_truncated"] = bool(capture_truncated)
    payload["generator_capture_complete"] = not bool(capture_truncated)
    payload["code_generators_checked"] = int(len(generators))
    payload["code_generators_invalid_shape"] = int(invalid_shape)
    payload["code_generators_rejected"] = int(rejected)
    payload["code_generators_validated"] = bool(code_validation_ok)
    payload["generators_preserve_original_code"] = bool(code_validation_ok)
    payload["validated_result"] = bool(code_validation_ok)
    payload["desauto_block_constraint_violating_generators"] = int(invalid_blocks)
    payload["desauto_block_constraint_verified"] = block_verified
    payload["generators"] = [[int(value) for value in arr.tolist()] for arr in kept]
    payload["generator_count"] = int(len(kept))
    payload["order_from_returned_generators"] = str(int(generated_order))
    payload["returned_generator_order_exact"] = not bool(capped)
    payload["order_basis"] = (
        "analytic-standard-block-wreath-generators"
        if analytic_block_wreath_proof
        else "analytic-standard-symmetric-generators"
        if analytic_symmetric_proof
        else "native-backend"
        if native_order_reused
        else "native-generators"
        if not capped
        else "capped-native-generators-lower-bound"
    )
    if analytic_symmetric_proof or analytic_block_wreath_proof:
        # Rank zero is discharged by the independently checked canonical group
        # proof.  Its
        # only codeword is zero, so completeness and rank span are analytic and
        # remain true even when exhaustive completion was explicitly disabled.
        payload["analytic_group_proof_validated"] = True
        payload["desauto_invariant_rows_complete"] = True
        payload["desauto_invariant_rows_span_input_rank"] = True
        payload["desauto_invariant_metric"] = "hamming"
        payload["desauto_invariant_rows_scope"] = "analytic_universal_binary_code"
    payload["order_matches_backend_reported_order"] = bool(order_matches)
    payload["order_schreier_sims_capped"] = bool(capped)
    if entry_limit is not None:
        payload["subgroup_order_max_entries"] = entry_limit
    if capped:
        payload["order"] = None
        payload["order_lower_bound"] = str(int(generated_order))
        payload["order_lower_bound_only"] = True
    else:
        # The canonical order always describes the returned generator list.
        payload["order"] = str(int(generated_order))
        if capture_truncated or rejected_generators or not order_matches:
            payload["order_lower_bound_only"] = True
    if rejected_generators:
        payload["desauto_order_before_generator_filter"] = None if backend_order is None else str(backend_order)
    if invalid_blocks and block_constraint_applied:
        payload["desauto_order_before_block_filter"] = None if backend_order is None else str(backend_order)


def _annotate_desauto_invariant_scope(
    payload: dict[str, object],
    *,
    backend_effective: object,
    source: str,
    invariant_rows_complete: bool | None = None,
    invariant_rows_span_input_rank: bool | None = None,
    invariant_metric: str | None = None,
    invariant_rows_scope: str | None = None,
    tb: int = 1,
    block_constraint_applied: bool = False,
) -> None:
    """Record what exact desauto solved.

    Leon/desauto is exact for the code plus invariant rows it receives. These
    fields keep that backend exactness separate from the stronger claim that
    the invariant rows prove the full code automorphism group.

    Row completeness and rank span are not sufficient for that stronger claim at
    `tb>1`. Without the `B` block-identity rows the backend may permute all
    `tb*n` columns freely, so it returns column maps that do not act qubit-wise
    and the group is not the code automorphism group at all -- the certificate
    would otherwise be emitted on exactly the runs that answer a different
    question. At `tb=1` there are no blocks to preserve, so the term is
    vacuously satisfied.
    """
    if str(backend_effective) != "desauto":
        return
    if payload.get("analytic_group_proof_validated") is True:
        invariant_rows_complete = True
        invariant_rows_span_input_rank = True
        invariant_metric = "hamming"
        invariant_rows_scope = "analytic_universal_binary_code"
    if invariant_rows_complete is None:
        if "desauto_invariant_rows_complete" in payload:
            invariant_rows_complete = payload.get("desauto_invariant_rows_complete") is True
        elif int(tb) <= 1 and "completion_exact" in payload:
            # Generic completion evidence is Hamming evidence only in the flat
            # layout.  At tb=2 it describes block support, and at tb=3 it needs
            # the separate mechanical tripled-equivalence certificate.
            invariant_rows_complete = payload.get("completion_exact") is True
        else:
            invariant_rows_complete = False
    complete = invariant_rows_complete is True
    spans_input_rank = bool(invariant_rows_span_input_rank)
    blocked = bool(block_constraint_applied)
    verified = payload.get("desauto_block_constraint_verified")
    block_semantics_ok = int(tb) <= 1 or (blocked and verified is True)
    metric = str(
        invariant_metric or payload.get("desauto_invariant_metric") or ("hamming" if int(tb) <= 1 and complete else "")
    ).strip()
    scope = str(invariant_rows_scope or payload.get("desauto_invariant_rows_scope") or "").strip()
    if complete and not scope and int(tb) <= 1:
        scope = "completed_hamming_weight_classes"
    generators_ok = bool(payload.get("code_generators_validated") is True)
    generator_capture_complete = (
        payload.get("generators_truncated") is False and payload.get("generator_capture_complete") is True
    )
    order_exact = payload.get("returned_generator_order_exact") is True
    order_matches = payload.get("order_matches_backend_reported_order") is True
    order_uncapped = payload.get("order_schreier_sims_capped") is False
    no_rejected_generators = int(payload.get("code_generators_rejected", 0) or 0) == 0
    # Complete Hamming classes are invariant under every action; complete
    # block-support classes under the two-block action (qubit permutations and X/Z exchanges).
    invariant_classes_ok = (metric == "hamming" and scope in COMPLETE_DESAUTO_FEED_SCOPES) or (
        int(tb) == 2 and metric == "block-support" and scope == BLOCK_SUPPORT_COMPLETE_SCOPE
    )
    full_code_complete = bool(
        complete
        and spans_input_rank
        and invariant_classes_ok
        and block_semantics_ok
        and generators_ok
        and generator_capture_complete
        and no_rejected_generators
        and order_exact
        and order_matches
        and order_uncapped
    )
    payload.setdefault("exact_backend", True)
    payload["desauto_invariant_rows_source"] = str(source)
    payload["desauto_invariant_rows_complete"] = complete
    payload["desauto_invariant_rows_span_input_rank"] = spans_input_rank
    payload["desauto_invariant_metric"] = metric or None
    payload["desauto_block_constraint_applied"] = blocked
    payload["desauto_block_semantics_scope"] = (
        "flat_no_blocks"
        if int(tb) <= 1
        else ("qubit_blocks_constrained" if blocked else "unconstrained_column_permutation")
    )
    if complete:
        payload["desauto_invariant_rows_scope"] = scope or "unscoped-completed-invariant"
        if full_code_complete:
            payload["desauto_result_scope"] = "complete_code_automorphism_candidate"
        elif not block_semantics_ok:
            payload["desauto_result_scope"] = "stabilizer_of_unconstrained_column_permutations"
        else:
            payload["desauto_result_scope"] = "stabilizer_of_completed_invariant_rows"
    else:
        from .seed_join import SEED_JOIN_SCOPE

        payload["desauto_invariant_rows_scope"] = scope or "supplied_or_sampled_rows"
        # A joined group need not stabilize the solved rows (`seed_join._adopt_joined_group`).
        if payload.get("desauto_result_scope") != SEED_JOIN_SCOPE:
            payload["desauto_result_scope"] = (
                "stabilizer_of_unconstrained_column_permutations"
                if not block_semantics_ok
                else "stabilizer_of_supplied_invariant_rows"
            )
    payload["complete_code_automorphism_result"] = full_code_complete


def _codeword_input_completion_exact(
    meta: Mapping[str, object] | None,
    *,
    used_unchanged: bool,
    tb: int,
) -> bool | None:
    if not bool(used_unchanged) or not meta:
        return None
    embedded = meta.get("payload")
    evidence = embedded if isinstance(embedded, Mapping) else meta
    complete = evidence.get("desauto_invariant_rows_complete")
    metric = str(evidence.get("desauto_invariant_metric", "") or "").strip()
    scope = str(evidence.get("desauto_invariant_rows_scope", "") or "").strip()
    allowed_scopes = {
        "completed_hamming_weight_classes",
        "completed_hamming_weight_classes_via_tripled_equivalence",
        "analytic_universal_binary_code",
        "complete_binary_rowspace",
    }
    if complete is True and int(tb) == 2 and metric == "block-support" and scope == BLOCK_SUPPORT_COMPLETE_SCOPE:
        return True  # the finalizer proves the classes against the code's block-support histogram
    if complete is not True or metric != "hamming" or scope not in allowed_scopes:
        return False
    if int(tb) == 3 and scope == "completed_hamming_weight_classes_via_tripled_equivalence":
        return bool(
            evidence.get("tripled_rows_certified") is True
            and evidence.get("tripled_hamming_equals_twice_pauli") is True
        )
    return True


def _codeword_input_invariant_labels(
    meta: Mapping[str, object] | None,
) -> tuple[str, str]:
    """Return scoped invariant labels embedded in a canonical codeword store."""
    if not meta:
        return "", ""
    embedded = meta.get("payload")
    evidence = embedded if isinstance(embedded, Mapping) else meta
    return (
        str(evidence.get("desauto_invariant_metric", "") or "").strip(),
        str(evidence.get("desauto_invariant_rows_scope", "") or "").strip(),
    )


def _codeword_input_tripled_evidence(
    meta: Mapping[str, object] | None,
) -> dict[str, bool]:
    """Return mechanically scoped tripled evidence embedded in a store."""
    if not meta:
        return {}
    embedded = meta.get("payload")
    evidence = embedded if isinstance(embedded, Mapping) else meta
    return {
        key: bool(evidence.get(key))
        for key in (
            "tripled_rows_certified",
            "tripled_third_block_matches",
            "tripled_hamming_equals_twice_pauli",
            "tripled_completion_reused_for_hamming",
        )
        if key in evidence
    }


def _mark_cut_generators(payload: dict[str, object], *, found: object) -> None:
    """Restate every field that describes the returned generators of a list cut from `found` generators.

    The order stays the order of every generator found, kept on its own in `generators_found_order` (`None` when
    the found generators did not carry an exact order). The returned generators are a subset, so their capture is
    incomplete, the order is not theirs, and they certify no direct-sum classes. The group claims
    (`complete_code_automorphism_result`) are about the group found and stay; a certificate needs the whole list.
    """
    order_exact = (
        payload.get("returned_generator_order_exact") is True and payload.get("generators_truncated") is not True
    )
    if "generators_found_order" not in payload:
        payload["generators_found_order"] = payload.get("order") if order_exact else None
    payload.update(
        generators_found=found,
        generators_truncated=True,
        generators_possibly_truncated=True,
        generator_capture_complete=False,
        returned_generator_order_exact=False,
    )
    block = payload.get("direct_sum")
    if isinstance(block, dict) and "isomorphism_classes_certified" in block:
        payload["direct_sum"] = {**block, "isomorphism_classes_certified": False}


def _cap_returned_generators(payload: dict[str, object], max_generators: int) -> dict[str, object]:
    """Apply the caller's generator cap to the returned list only.

    Engines capture, validate and order the complete generator set; the cap
    shortens only what is returned (`-1` returns all); validation and the
    order computation use the complete set. When entries are removed the payload says so
    (`_mark_cut_generators`): `generator_count` is the returned count, `generators_found`
    is every generator the run used, the order is unchanged and also kept in
    `generators_found_order`, and every field describing the returned generators
    says they are a cut list.
    """
    if isinstance(max_generators, bool) or int(max_generators) < -1:
        raise ValueError("max_generators must be -1 (unlimited) or a non-negative integer")
    cap = int(max_generators)
    if cap < 0:
        return payload
    generators = payload.get("generators")
    if not isinstance(generators, list) or len(generators) <= cap:
        return payload
    out = dict(payload)
    out["generators"] = generators[:cap]
    out["generator_count"] = cap
    _mark_cut_generators(out, found=len(generators))
    return out


def _coerce_projected_variable_generators(raw_generators: object, *, cols: int) -> np.ndarray:
    """Project graph generators onto the leading variable vertices."""
    degree = int(cols)
    if raw_generators is None:
        return np.zeros((0, degree), dtype=np.int64)
    try:
        arr = np.asarray(raw_generators, dtype=object)
    except (TypeError, ValueError) as ex:
        raise TypeError("graph permutation generators must form a rectangular array") from ex
    if arr.size == 0:
        return np.zeros((0, degree), dtype=np.int64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or int(arr.shape[1]) < degree:
        raise ValueError(f"expected graph permutation rows of width at least {degree}, got {arr.shape}")
    out: list[list[int]] = []
    for idx, row in enumerate(arr):
        remaining_sec()
        # The graph backend validated each whole-graph row as a colour- and
        # edge-preserving bijection (natively in process, in Python for helper
        # output); the variable prefix must itself permute the columns.
        perm = validate_image_permutation(
            row[:degree],
            degree,
            name=f"projected variable permutation generator {idx}",
        )
        out.append(perm.tolist())
    return np.asarray(out, dtype=np.int64).reshape((len(out), degree))


def _graph_payload_order_trivial(payload: dict[str, object]) -> bool:
    """Whether the graph search reported the trivial group (order `1`)."""
    text = str(payload.get("order", "")).strip()
    try:
        return int(text) == 1
    except ValueError:
        return False


def _permutations_preserving_binary_rowspace(
    basis: np.ndarray,
    pivots: np.ndarray,
    perms: Sequence[object],
) -> list[bool]:
    """Return, per permutation, whether it maps the rowspace onto itself.

    Malformed permutations map to `False`.
    """
    degree = int(basis.shape[1]) if basis.ndim == 2 else 0
    valid: list[tuple[int, np.ndarray]] = []
    for index, perm in enumerate(perms):
        try:
            checked = validate_image_permutation(
                perm, degree or int(np.asarray(perm).size), name="rowspace permutation"
            )
        except (TypeError, ValueError):
            continue
        valid.append((index, checked))
    return _validated_permutations_preserving_binary_rowspace(basis, pivots, valid, len(perms))


def _validated_permutations_preserving_binary_rowspace(
    basis: np.ndarray,
    pivots: np.ndarray,
    valid: Sequence[tuple[int, np.ndarray]],
    count: int,
    *,
    rows: np.ndarray | None = None,
) -> list[bool]:
    """Rowspace check of `(index, permutation)` pairs already validated as image permutations.

    `basis` is the RREF of the rowspace and `rows` any rows spanning it
    (default: `basis`); a permutation preserves the rowspace exactly when it
    maps every row into it. Sparse defining rows make the native test cheap.
    """
    degree = int(basis.shape[1]) if basis.ndim == 2 else 0
    rank = int(basis.shape[0]) if basis.ndim == 2 else 0
    results = [False] * int(count)
    if rank == 0:
        for index, _checked in valid:
            results[index] = True
        return results
    if not valid:
        return results
    spanning = basis if rows is None else rows
    preserved = gf2_permutations_preserve_rowspace(
        pack_rows(np.asarray(spanning)),
        pack_rows(np.asarray(basis)),
        np.asarray(pivots, dtype=np.int64),
        np.stack([np.asarray(checked, dtype=np.int64) for _index, checked in valid]).reshape(len(valid), degree),
    )
    for (index, _checked), kept in zip(valid, preserved, strict=True):
        results[index] = bool(kept)
    return results


def _annotate_graph_code_generator_validation(
    prepared: PreparedCode,
    payload: dict[str, object],
    *,
    capture_generators: bool,
) -> None:
    """Validate the captured graph generators against the rowspace of the prepared code.

    Each generator must map every defining row into the rowspace.
    """
    if not bool(capture_generators):
        payload["code_generators_checked"] = 0
        payload["code_generators_rejected"] = 0
        payload["code_generators_validated"] = False
        payload["code_generators_validation_incomplete"] = True
        return

    n_cols = int(prepared.cols)
    basis = cast(np.ndarray, prepared.basis)
    pivots = np.asarray(prepared.pivots, dtype=np.int64)
    order_trivial = _graph_payload_order_trivial(payload)
    checked = 0
    rejected = 0
    raw_gens = payload.get("generators", [])
    already_projected = isinstance(raw_gens, list) and (
        payload.get("order_basis") == "coordinate-image-generators"
        or (
            isinstance(payload.get("variable_order_validation"), dict)
            and payload.get("variable_order_validation_incomplete") is False
        )
    )
    if already_projected:
        gens = (
            np.asarray(raw_gens, dtype=np.int64).reshape(len(raw_gens), n_cols)
            if raw_gens
            else np.zeros((0, n_cols), dtype=np.int64)
        )
    else:
        try:
            gens = _coerce_projected_variable_generators(raw_gens, cols=n_cols)
        except (TypeError, ValueError) as exc:
            gens = np.zeros((0, n_cols), dtype=np.int64)
            rejected = 1
            payload["code_generators_validation_error"] = f"{type(exc).__name__}: {exc}"
    projected = list(enumerate(gens))
    for preserved in _validated_permutations_preserving_binary_rowspace(
        basis, pivots, projected, len(projected), rows=prepared.matrix
    ):
        if preserved:
            checked += 1
        else:
            rejected += 1
    payload["code_generators_checked"] = int(checked)
    payload["code_generators_rejected"] = int(rejected)
    payload["code_generators_validation_rank"] = int(basis.shape[0])
    payload["code_generators_validated"] = bool(rejected == 0 and (checked > 0 or order_trivial))
    payload["code_generators_validation_incomplete"] = bool(checked == 0 and not order_trivial)


def validate_permutation_group_with_identity_blocks(
    generators: object,
    *,
    raw_order: object,
    cols: int,
    tb: int,
) -> tuple[np.ndarray, str, dict[str, object]]:
    """The subgroup of a variable-permutation group preserving the `tb`-blocks: `G ∩ Aut([I|...|I])`.

    `raw_order` belongs to the full graph action, whose projection can have a
    kernel, so the order is recomputed from the projected generators. When
    every generator preserves the blocks the answer is the group itself;
    otherwise the block stabilizer is searched inside it.
    """
    tb_eff = int(tb)
    degree = int(cols)
    if tb_eff <= 1 or degree <= 0 or degree % tb_eff != 0:
        raise ValueError(f"identity-block validation requires tb dividing cols, got tb={tb_eff}, cols={degree}")
    gens = _coerce_projected_variable_generators(generators, cols=degree)
    validation: dict[str, object] = {
        "method": "block-stabilizer",
        "exact": True,
        "tb": tb_eff,
        "identity_matrix": f"[{'|'.join(['I'] * tb_eff)}]",
        "raw_order": str(raw_order),
        "raw_generator_count": int(gens.shape[0]),
    }
    if gens.shape[0] == 0:
        validation.update(search="trivial", order="1", generator_count=0, corrected_order=str(raw_order) != "1")
        return gens, "1", validation
    result = block_stabilizer(gens, degree, n_blocks=degree // tb_eff, fix_blocks=False)
    corrected_order = str(result["order"])
    corrected = _coerce_projected_variable_generators(result["generators"], cols=degree)
    validation.update(
        search=str(result["method"]),
        order=corrected_order,
        generator_count=int(corrected.shape[0]),
        corrected_order=str(raw_order) != corrected_order,
    )
    return corrected, corrected_order, validation


def _apply_identity_block_order_validation(
    payload: dict[str, object],
    *,
    cols: int,
    tb: int,
) -> dict[str, object]:
    """Correct the graph order to the induced coordinate group for `tb > 1`.

    The graph's own order is kept as `graph_order_raw` and the block
    validation is recorded as `variable_order_validation`. Without a complete
    generator capture the validation is inconclusive; when it fails, no order
    is published in place of the raw graph order.
    """
    tb_eff = int(tb)
    degree = int(cols)
    if tb_eff <= 1 or degree <= 0 or degree % tb_eff != 0 or _safe_text_field(payload, "status") not in {"", "ok"}:
        return payload
    out = dict(payload)
    raw_order = out.get("order", "1")
    captured_generators = out.get("generators", [])
    capture_incomplete = bool(out.get("generators_possibly_truncated", False))
    if not capture_incomplete:
        try:
            captured_count = int(np.asarray(captured_generators).shape[0])
        except (TypeError, ValueError):
            captured_count = 0
        capture_incomplete = captured_count == 0 and str(raw_order).strip() not in {"", "1"}
    out["graph_order_raw"] = str(raw_order)
    if capture_incomplete:
        out["variable_order_validation"] = {
            "status": "inconclusive_generator_capture",
            "tb": tb_eff,
            "identity_matrix": f"[{'|'.join(['I'] * tb_eff)}]",
            "raw_order": str(raw_order),
            "order": None,
            "generator_capture_complete": False,
        }
        out["variable_order_validation_incomplete"] = True
        return out
    try:
        corrected_gens, corrected_order, validation = validate_permutation_group_with_identity_blocks(
            captured_generators,
            raw_order=raw_order,
            cols=degree,
            tb=tb_eff,
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        # No validated order: the raw graph order counts the full graph
        # action and is not published in its place.
        message = f"{type(exc).__name__}: {exc}"
        out["order"] = None
        out["variable_order_validation"] = {"status": "error", "message": message}
        out["variable_order_validation_error"] = message
        out["variable_order_validation_incomplete"] = True
        return out
    out["generators"] = [[int(x) for x in row] for row in corrected_gens.tolist()]
    out["generator_count_parsed"] = int(corrected_gens.shape[0])
    # The block stabilizer order is exact; the graph order is floating point.
    out["order"] = corrected_order
    out["order_is_approx"] = False
    out["variable_order_validation"] = validation
    out["variable_order_validation_incomplete"] = False
    return out


def _apply_graph_rowspace_stabilizer(
    prepared: PreparedCode,
    payload: dict[str, object],
    *,
    cols: int,
) -> dict[str, object]:
    """Intersect a projected graph group with `Aut(C)` when some generator fails code membership."""
    if (
        _safe_text_field(payload, "status") not in {"", "ok"}
        or bool(payload.get("generators_possibly_truncated", False))
        or bool(payload.get("variable_order_validation_incomplete", False))
        or int(cast(int, payload.get("code_generators_rejected", 0)) or 0) == 0
    ):
        return payload
    basis = gf2_rref_rows(as_bin_matrix(prepared.matrix)) if prepared.basis is None else np.asarray(prepared.basis)
    pivots = gf2_rref_pivots(basis) if prepared.pivots is None else np.asarray(prepared.pivots, dtype=np.int64)
    gens = _coerce_projected_variable_generators(payload.get("generators", []), cols=int(cols))
    try:
        rs = rowspace_stabilizer(
            gens,
            int(cols),
            packed_basis=pack_rows(basis),
            pivots=pivots.tolist(),
            max_nodes=10_000_000,
        )
    except RuntimeError:
        return payload
    out = dict(payload)
    new_gens = cast(list[list[int]], rs["generators"])
    out["generators"] = [[int(x) for x in row] for row in new_gens]
    out["generator_count"] = len(new_gens)
    out["generator_count_parsed"] = len(new_gens)
    out["order"] = str(rs["order"])
    out["order_is_approx"] = False
    out["rowspace_stabilizer"] = {
        "method": str(rs["method"]),
        "group_order": str(rs["group_order"]),
        "order": str(rs["order"]),
        "nodes": int(cast(int, rs["nodes"])),
    }
    _annotate_graph_code_generator_validation(prepared, out, capture_generators=True)
    return out


def _filter_graph_code_preserving_generators(
    prepared: PreparedCode,
    payload: dict[str, object],
    *,
    cols: int,
) -> None:
    """Drop non-code-preserving graph generators in place unless `supplied_rows_stabilizer` is active."""
    if payload.get("graph_supplied_rows_stabilizer") is True:
        return
    if int(cast(int, payload.get("code_generators_rejected", 0)) or 0) <= 0:
        return
    basis = gf2_rref_rows(as_bin_matrix(prepared.matrix)) if prepared.basis is None else np.asarray(prepared.basis)
    pivots = gf2_rref_pivots(basis) if prepared.pivots is None else np.asarray(prepared.pivots, dtype=np.int64)
    try:
        gens = _coerce_projected_variable_generators(payload.get("generators", []), cols=int(cols))
    except (TypeError, ValueError):
        payload["generators"] = []
        payload["generator_count"] = 0
        payload["generator_count_parsed"] = 0
        return
    preserved = _validated_permutations_preserving_binary_rowspace(
        basis, pivots, list(enumerate(gens)), len(gens), rows=prepared.matrix
    )
    kept = [[int(x) for x in row] for row, ok in zip(gens.tolist(), preserved, strict=True) if ok]
    payload["generators"] = kept
    payload["generator_count"] = len(kept)
    payload["generator_count_parsed"] = len(kept)


__all__ = [
    "validate_permutation_group_with_identity_blocks",
]
