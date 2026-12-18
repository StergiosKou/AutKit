"""Verify invariant rows and attach class-completeness evidence.

Exact backends consume the resulting VerifiedInvariantSet.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from .._linalg.gf2_factor import PackedIntRowSpace
from .._linalg.gf2_rref import gf2_packed_rowspace_membership_mask, packed_rank_scan
from .._linalg.packing import PackedRows, pack_rows
from ..low_weight.bz_low_weight import BZ_COMPLETENESS_PROOF, BZ_TRANSPORT, verify_bz_certificate
from ..low_weight.weight_count import WEIGHT_COUNT_PROOF, cached_hamming_counts
from .css_bz import CSS_BZ_PROOF, CSS_BZ_TRANSPORT, verify_css_bz_certificate
from ..low_weight.finalization import _block_support_row_weights, qpcm_tripled_third_block_matches
from .direct_sum import DIRECT_SUM_COMPONENT_CLASSES_SCOPE, publish_component_proof, verify_component_classes
from .binary_code_helpers import (
    _restore_rank_zero_codeword_width,
    dedup_binary_rows,
    stable_unique_packed_rows,
    stream_binary_codeword_weight_histograms,
)
from ..low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK
from ..runtime.deadline import remaining_sec
from .plan import SearchPlan
from .result import BLOCK_SUPPORT_COMPLETE_SCOPE, CODE_PREDICATE_INVARIANT_SCOPE, RawLowWeightResult


def _component_proof_label(evidence: Mapping[str, object]) -> str:
    """How a decomposed feed's components were proved: their exact histograms, their own BZ certificates, or both."""
    verdicts = evidence.get("verdicts")
    proofs = {
        "certificate" if isinstance(verdict, Mapping) and verdict.get("proof") else "histogram"
        for verdict in (verdicts if isinstance(verdicts, list) else [])
    }
    if proofs == {"certificate"}:
        return "component-bz-certificates"
    if proofs == {"certificate", "histogram"}:
        return "exact-component-hamming-histograms-and-bz-certificates"
    return "exact-component-hamming-histograms"


# Set by the certification attempt on `[X|Z]` rows (tb=2), which runs on their tripled lift `[X|Z|X+Z]`: the
# certificate belongs to the lift, and the finalizer checks it there (`_LiftedProofView`).
CERTIFIED_ON_TRIPLED_LIFT = "certified_on_tripled_lift"
"""Scope of complete two-block block-support classes, invariant under the two-block action only."""

_MAPPING_PROXY_TYPE: type[object] = type(MappingProxyType({}))


def _safe_payload_value(
    payload: object,
    key: str,
    default: object = None,
) -> object:
    """Read one field without invoking producer-defined mapping methods."""
    if type(payload) is dict:
        return dict.get(payload, key, default)
    if type(payload) is _MAPPING_PROXY_TYPE:
        return cast(Mapping[str, object], payload).get(key, default)
    return default


def _safe_timeout_duration(value: object) -> int | float | None:
    """Retain only a finite non-negative exact built-in timeout value."""
    if type(value) is int:
        return value if value >= 0 else None
    if type(value) is float:
        return value if bool(np.isfinite(value)) and value >= 0.0 else None
    return None


_EXPLICIT_MEMORY_BUDGET_SOURCES = frozenset({"explicit", "memory_budget_mb", "explicit-max-bytes"})


def _disclose_defaulted_memory_budget(payload: dict[str, object]) -> None:
    """Restore default-budget provenance after stages received the resolved value.

    A call that asked for the default measured it once and forwarded that one
    positive value to every stage, each of which then reports it as explicit.
    The value is the default all the same, so relabel its provenance.
    """
    pending: list[dict[str, object]] = [payload]
    seen: set[int] = set()
    while pending:
        block = pending.pop()
        if id(block) in seen:
            continue
        seen.add(id(block))
        for key, value in list(block.items()):
            # Only a text source or a False flag is relabelled, so the key is read for those values alone.
            if isinstance(value, str):
                if value in _EXPLICIT_MEMORY_BUDGET_SOURCES and key.endswith("memory_budget_source"):
                    block[key] = "default-safety-cap"
            elif value is False:
                if key.endswith("memory_budget_defaulted"):
                    block[key] = True
            elif type(value) is dict:
                pending.append(value)


def _safe_text_field(payload: object, key: str) -> str:
    """Normalize one exact built-in text field without arbitrary `__str__`."""
    value = _safe_payload_value(payload, key, "")
    if type(value) is not str:
        return ""
    return value.strip().lower().replace("_", "-")


def _counts(weights: np.ndarray) -> Mapping[str, int]:
    if not weights.size:
        return MappingProxyType({})
    classes, class_counts = np.unique(weights.astype(np.int64, copy=False), return_counts=True)
    return MappingProxyType({str(int(weight)): int(count) for weight, count in zip(classes, class_counts, strict=True)})


def _packed_input_rows(rows: object, plan: SearchPlan) -> PackedRows:
    """Admit transport rows and pack dense ones once.

    Packed rows are binary by construction: the native kernels emit them and
    the `.bmat` reader rejects set padding bits. Dense rows are checked for
    shape and binary values first.
    """
    cols = int(plan.prepared_code.cols)
    if rows is None:
        return PackedRows.empty(cols)
    if isinstance(rows, PackedRows):
        row_cols = int(rows.cols)
    else:
        dense = _restore_rank_zero_codeword_width(
            np.asarray(rows),
            expected_cols=cols,
            input_rank=int(plan.prepared_code.rank or 0),
        )
        if dense.ndim != 2:
            raise ValueError("low-weight transport returned a non-matrix row buffer")
        row_cols = int(dense.shape[1])
    if row_cols != cols:
        raise ValueError(f"low-weight rows have {row_cols} columns; expected {cols}")
    if isinstance(rows, PackedRows):
        return rows
    if dense.size and (dense.dtype.kind not in "bui" or int(dense.min()) < 0 or int(dense.max()) > 1):
        raise ValueError("low-weight transport returned non-binary rows")
    return PackedRows.from_dense(dense.astype(np.uint8, copy=False))


def _packed_membership_mask(
    basis: np.ndarray | None,
    pivots: tuple[int, ...],
    rows: PackedRows,
    sparse_space: PackedIntRowSpace | None,
    *,
    chunk_rows: int = 65536,
) -> np.ndarray:
    """Rowspace membership of packed rows against the prepared source basis."""
    if sparse_space is not None:
        member = np.zeros(len(rows), dtype=bool)
        for start in range(0, len(rows), chunk_rows):
            remaining_sec()  # a wide sparse membership pass stops at the call deadline
            chunk = rows[start : start + chunk_rows].dense()
            member[start : start + chunk_rows] = sparse_space.contains_many(chunk, prevalidated=True)
        return member
    assert basis is not None
    return gf2_packed_rowspace_membership_mask(
        pack_rows(np.asarray(basis, dtype=np.uint8)), np.asarray(pivots, dtype=np.int64), rows.words
    )


def _payload_text(payload: Mapping[str, object], *keys: str) -> str:
    """Return the first non-empty exact-string payload field.

    Producer objects are untrusted evidence to validate.
    Restricting this read to exact strings avoids invoking arbitrary `__str__`
    implementations while finalizing a result.
    """
    for key in keys:
        value = payload.get(key)
        if type(value) is str:
            normalized = value.strip()
            if normalized:
                return normalized
    return ""


def _producer_claims_complete(payload: Mapping[str, object]) -> bool:
    """Read the producer's completeness claim without accepting general truthiness."""
    if "desauto_invariant_rows_complete" in payload:
        return payload.get("desauto_invariant_rows_complete") is True
    return payload.get("completion_exact") is True


def native_exhaustive_counts(payload: Mapping[str, object], transport: str) -> tuple[Mapping[str, int] | None, str]:
    """The source histogram an in-process exhaustive enumeration published, with its metric.

    Only a payload that came straight from the in-process kernel
    (`transport="direct_result"`) qualifies; a subprocess dump or a store
    keeps the independent proof. Returns `(None, "")` otherwise.
    """
    counts = payload.get("exhaustive_weight_counts")
    metric = payload.get("exhaustive_weight_count_metric")
    in_process = transport == "direct_result"
    if not in_process or not isinstance(counts, Mapping) or metric not in ("hamming", "block-support"):
        return None, ""
    return MappingProxyType({str(key): int(value) for key, value in counts.items()}), str(metric)


def _represented_classes_match(
    counts: Mapping[str, int], source_counts: Mapping[str, int], *, metric: str
) -> tuple[bool, str | None]:
    """Whether every represented weight class holds all source words of its weight."""
    represented = {str(key): int(value) for key, value in counts.items() if int(value) > 0}
    if not represented:
        return False, f"no represented {metric} class was available to certify"
    mismatched = [w for w, observed in represented.items() if int(source_counts.get(w, 0)) != observed]
    if mismatched:
        return False, f"represented {metric} class counts differ from the source code histogram: " + ", ".join(
            mismatched
        )
    return True, None


def _verify_complete_classes(
    plan: SearchPlan,
    *,
    counts: Mapping[str, int],
    source_counts: Mapping[str, int] | None = None,
    metric: str = "Hamming",
) -> tuple[bool, str | None]:
    """Independently prove every represented weight class is complete.

    A producer's Boolean is only a request to verify.  The trust boundary
    streams the source code's exact `metric` histogram (`"Hamming"`, or
    `"block-support"` over the code's blocks) under the prepared rank,
    state and memory limits, then compares every represented class
    count.  Sparse preparation fails closed: proving a histogram keeps a
    no-densify input sparse. `source_counts` is the source histogram an
    in-process exhaustive enumeration already counted; it replaces the
    stream.
    """
    if source_counts is not None:
        return _represented_classes_match(counts, source_counts, metric=metric)
    basis = plan.prepared_code.basis
    rank = plan.prepared_code.rank
    if basis is None or rank is None:
        return False, "complete-class proof is unavailable for sparse no-densify input"
    rank_limit_value = plan.low_weight.budget.get("max_exhaustive_rows")
    configured_rank_limit = int(rank_limit_value) if type(rank_limit_value) is int else 0
    # Generation controls may be zero while a later exact-feed
    # adapter independently closes a small class. Verification is a
    # mandatory trust-boundary obligation, so retain the package's finite
    # default proof ceiling and only raise it when the plan explicitly
    # admitted a larger exhaustive rank.
    rank_limit = max(EXHAUSTIVE_MAX_RANK, configured_rank_limit)
    if int(rank) > rank_limit:
        return False, f"source rank {int(rank)} exceeds the trusted exact-proof limit {rank_limit}"
    if not any(int(value) > 0 for value in counts.values()):
        return False, f"no represented {metric} class was available to certify"
    block_metric = metric == "block-support"
    try:
        exact = stream_binary_codeword_weight_histograms(
            basis,
            tb=int(plan.prepared_code.tb) if block_metric else 1,
            max_bytes=int(plan.resources.memory_budget_bytes),
            max_states=1 << int(rank),
        )
    except (MemoryError, ValueError) as exc:
        return False, f"independent complete-class proof was not admitted: {exc}"
    source = exact.get("block_weight_counts" if block_metric else "weight_counts")
    if not isinstance(source, Mapping):  # pragma: no cover - guarded helper contract
        return False, "independent complete-class proof returned no histogram"
    return _represented_classes_match(counts, {str(key): int(value) for key, value in source.items()}, metric=metric)


@dataclass(frozen=True, slots=True)
class TripledRowCertificate:
    """Mechanical proof that all rows obey `[X|Z|X+Z]` and weight doubling."""

    applicable: bool
    third_block_is_xor: bool
    hamming_is_twice_pauli: bool

    @property
    def valid(self) -> bool:
        """Return whether the certificate applies and both obligations hold."""
        return self.applicable and self.third_block_is_xor and self.hamming_is_twice_pauli


@dataclass(frozen=True, slots=True)
class VerifiedInvariantSet:
    """Original-frame codeword rows (dense `int8` or packed) safe for an exact backend."""

    rows: np.ndarray | PackedRows
    auxiliary_rows: np.ndarray | None
    payload: Mapping[str, object]
    transport: str
    zero_rows: int
    duplicate_rows_removed: int
    rowspace_rows_checked: int
    hamming_weight_counts: Mapping[str, int]
    invariant_metric: str
    invariant_scope: str
    invariant_rows_complete: bool
    invariant_rows_span_input_rank: bool
    reason_not_complete: str | None


def _source_hamming_counts(raw: RawLowWeightResult, *, input_tripled: bool, tb: int) -> Mapping[str, int] | None:
    """The producer's source histogram as Hamming counts, when it determines them.

    A flat Hamming histogram is taken as it is; a block-support histogram
    determines the Hamming one only for a tripled `[X|Z|X+Z]` code, whose
    Hamming weight is twice its Pauli support.
    """
    counts = raw.source_weight_counts
    if counts is None:
        return None
    if raw.source_weight_metric == "hamming" and tb <= 1:
        return counts
    if raw.source_weight_metric == "block-support" and input_tripled:
        return MappingProxyType({str(2 * int(weight)): int(count) for weight, count in counts.items()})
    return None


@dataclass(frozen=True, slots=True)
class _LiftedProofView:
    """The tripled lift `[X|Z|X+Z]` of a two-block plan's basis, rows and defining rows, for a lift certificate.

    Lifting is the linear isometry `[x|z] -> [x|z|x+z]`: it maps the `[X|Z]` code onto the tripled code and each
    row's Pauli weight `w` to Hamming weight `2w`, so a class complete on the lift is a complete Pauli-weight
    (block-support) class of the `[X|Z]` code.
    """

    basis: np.ndarray
    rows: PackedRows
    hamming: np.ndarray
    defining_rows: np.ndarray

    @classmethod
    def of(
        cls,
        basis: np.ndarray,
        rows: PackedRows,
        defining_rows: np.ndarray,
        *,
        lifted_basis: np.ndarray | None = None,
    ) -> _LiftedProofView:
        from .._linalg.gf2_rref import gf2_rref_basis
        from ..low_weight.symplectic_representation import lift_packed_symplectic_rows, lift_symplectic_rows_to_tripled

        # The identity axis map (id 0) on every qubit: the plain lift, without unpacking the rows.
        lifted_rows = lift_packed_symplectic_rows(rows, np.zeros(int(rows.cols) // 2, dtype=np.int64))
        basis_out = (
            lifted_basis
            if lifted_basis is not None
            else np.asarray(gf2_rref_basis(lift_symplectic_rows_to_tripled(np.asarray(basis)))[0], dtype=np.int8)
        )
        return cls(
            basis=basis_out,
            rows=lifted_rows,
            hamming=np.asarray(lifted_rows.hamming_weights(), dtype=np.int64),
            defining_rows=lift_symplectic_rows_to_tripled(np.asarray(defining_rows)),
        )


class InvariantFinalizer:
    """Single owner of phase-one row proof obligations.

    Membership is checked for rows not already verified where they entered
    (see `RawLowWeightResult.rows_verified`); uniqueness, the tripled
    certificate, completeness proofs and the span are settled here.
    """

    def verify(
        self,
        plan: SearchPlan,
        raw: RawLowWeightResult,
    ) -> VerifiedInvariantSet:
        """Return a VerifiedInvariantSet after the phase-one checks.

        Restored producer rows undergo binary/shape validation, canonical
        deduplication, membership checks and metric recounting. Span and class
        completeness are separate decisions; prior boundary membership evidence
        avoids a second check. Exact backends consume only this verified result.
        """
        rows = _packed_input_rows(raw.rows, plan)
        rows, duplicate_rows_removed, hamming = stable_unique_packed_rows(rows)
        nonzero = hamming > 0
        zero_rows = int(np.count_nonzero(~nonzero))

        basis = plan.prepared_code.basis
        sparse_source_space: PackedIntRowSpace | None = None
        pivots_tuple = tuple(int(value) for value in plan.prepared_code.pivots)
        if basis is None:
            sparse_source_space = PackedIntRowSpace(
                int(plan.prepared_code.cols),
                pivots=pivots_tuple,
                basis_words=plan.prepared_code.packed_basis,
            )
        checked_rows = rows[:0]
        if not raw.rows_verified:
            # Rows whose membership was not settled where they entered.
            checked_rows = rows if zero_rows == 0 else rows[nonzero]
            membership = _packed_membership_mask(basis, pivots_tuple, checked_rows, sparse_source_space)
            rejected = int((~membership).sum())
            if rejected:
                raise ValueError(
                    f"low-weight transport returned {rejected} nonzero row(s) outside the original GF(2) rowspace"
                )
        auxiliary: np.ndarray | None = None
        if raw.auxiliary_rows is not None:
            auxiliary = np.asarray(raw.auxiliary_rows)
            if auxiliary.ndim != 2:
                raise ValueError("auxiliary invariant rows must be a matrix")
            if int(auxiliary.shape[1]) != int(plan.prepared_code.cols):
                raise ValueError(
                    f"auxiliary invariant rows have {int(auxiliary.shape[1])} "
                    f"columns; expected {int(plan.prepared_code.cols)}"
                )
            if auxiliary.size and (
                auxiliary.dtype.kind not in "bui" or int(auxiliary.min()) < 0 or int(auxiliary.max()) > 1
            ):
                raise ValueError("auxiliary invariant rows must be binary")
            auxiliary = np.asarray(dedup_binary_rows(np.asarray(auxiliary, dtype=np.int8), drop_zero=False))
            if bool(np.any(~np.asarray(auxiliary.any(axis=1), dtype=bool))):
                raise ValueError("zero rows belong to the codeword set, not auxiliary structure")
            if int(auxiliary.shape[0]):
                auxiliary_membership = _packed_membership_mask(
                    basis, pivots_tuple, PackedRows.from_dense(auxiliary.view(np.uint8)), sparse_source_space
                )
                if bool(np.any(auxiliary_membership)):
                    raise ValueError("auxiliary invariant rows must be disjoint from the original GF(2) rowspace")

        tripled_applicable = int(plan.prepared_code.tb) == 3
        # Every member of a tripled [X|Z|X+Z] rowspace is itself tripled, and
        # for tripled rows Hamming weight is twice Pauli support: once the rows
        # are members, checking the input's own layout settles both.
        input_tripled = bool(
            tripled_applicable
            and plan.prepared_code.basis is not None
            and qpcm_tripled_third_block_matches(plan.prepared_code.basis)
        )
        if input_tripled:
            block = hamming // 2
        elif int(plan.prepared_code.tb) > 1:
            block = _block_support_row_weights(rows, int(plan.prepared_code.tb))
        else:
            block = hamming
        third_matches = bool(input_tripled or (tripled_applicable and qpcm_tripled_third_block_matches(rows)))
        doubled = bool(input_tripled or (tripled_applicable and np.array_equal(hamming, 2 * block)))
        tripled = TripledRowCertificate(
            applicable=tripled_applicable,
            third_block_is_xor=third_matches,
            hamming_is_twice_pauli=doubled,
        )
        if tripled_applicable and not tripled.valid:
            raise ValueError("tb=3 invariant rows failed the [X|Z|X+Z] or Hamming=2*Pauli certificate")

        # Count each metric exactly once. In the flat layout block support is
        # Hamming weight, so both public views share one immutable
        # count mapping as well as one metric vector.
        hamming_counts = _counts(hamming)
        block_counts = hamming_counts if block is hamming else _counts(block)

        payload = dict(raw.payload)
        if plan.resources.memory_budget_defaulted:
            _disclose_defaulted_memory_budget(payload)
        claim_declared = "desauto_invariant_rows_complete" in payload or "completion_exact" in payload
        publish_desauto_evidence = bool(
            claim_declared
            or plan.exact_backend.effective != "none"
            or "desauto_invariant_rows_scope" in payload
            or "desauto_invariant_metric" in payload
        )
        claimed_complete = _producer_claims_complete(payload)
        metric = _payload_text(
            payload,
            "desauto_invariant_metric",
            "resolved_weight_metric",
            "weight_count_metric",
        )
        scope = _payload_text(
            payload,
            "desauto_invariant_rows_scope",
            "completion_scope",
        )
        if claimed_complete and not metric:
            raise ValueError("complete invariant evidence requires metric and scope")
        if claimed_complete and not scope:
            scope = "completed-retained-weight-classes"
        complete = False
        proof_reason: str | None = None
        no_search_proof = False
        direct_sum_claim = scope == DIRECT_SUM_COMPONENT_CLASSES_SCOPE
        bz_certificate = payload.get("bz_certificate")
        # Only the in-process BZ kernel's rows carry its bound; it is
        # rechecked here against the prepared code.
        bz_claim = bool(claimed_complete and raw.transport == BZ_TRANSPORT and isinstance(bz_certificate, Mapping))
        css_bz_certificate = payload.get("css_bz_certificate")
        # Only the in-process side searches' rows carry their certificate.
        css_bz_claim = bool(
            claimed_complete
            and raw.transport == CSS_BZ_TRANSPORT
            and isinstance(css_bz_certificate, Mapping)
            and tripled_applicable
        )
        # A two-block plan's certificate from its tripled lift is checked on the lift, by the same proofs.
        lifted = (
            _LiftedProofView.of(np.asarray(basis), rows, np.asarray(plan.prepared_code.matrix))
            if claimed_complete
            and int(plan.prepared_code.tb) == 2
            and payload.get(CERTIFIED_ON_TRIPLED_LIFT) is True
            and basis is not None
            else None
        )
        if lifted is not None:
            css_bz_claim = bool(
                claimed_complete and raw.transport == CSS_BZ_TRANSPORT and isinstance(css_bz_certificate, Mapping)
            )
        proof_basis = None if basis is None else np.asarray(basis) if lifted is None else lifted.basis
        proof_rows, proof_hamming = (rows, hamming) if lifted is None else (lifted.rows, lifted.hamming)
        proof_tripled = input_tripled or lifted is not None
        direct_sum_evidence: dict[str, object] = {}
        if direct_sum_claim:
            # Each component is proven on its own, whatever the producers
            # claimed; a component that is not proven withholds the scope.
            complete, proof_reason, direct_sum_evidence = verify_component_classes(
                plan, rows, hamming, block, payload.get("components")
            )
            publish_component_proof(payload, direct_sum_evidence)
        elif claimed_complete and (plan.low_weight.method == "none" or plan.prepared_code.rank == 0):
            # Membership and uniqueness were checked above. These two proofs
            # need no enumeration of source codewords or weight classes; a
            # rank-0 rowspace has no nonzero word for any search to return.
            rank = plan.prepared_code.rank
            code_predicate_zero_proof = (
                zero_rows == len(rows)
                and str(getattr(plan.call, "desauto_mode", "code") or "code") == "code"
                and not bool(getattr(plan.call, "supplied_rows_stabilizer", False))
            )
            no_search_proof = code_predicate_zero_proof or (
                rank is not None and len(rows) - zero_rows == (1 << int(rank)) - 1
            )
            complete = no_search_proof
        elif css_bz_claim:
            assert isinstance(css_bz_certificate, Mapping)
            if proof_basis is None or not proof_tripled:
                proof_reason = "the CSS BZ certificate is checked against a dense tripled prepared basis"
            else:
                complete, proof_reason = verify_css_bz_certificate(
                    proof_basis,
                    css_bz_certificate,
                    proof_rows,
                    max_bytes=int(plan.resources.memory_budget_bytes),
                )
        elif bz_claim:
            assert isinstance(bz_certificate, Mapping)
            if proof_basis is None:
                proof_reason = "the BZ certificate is checked against a dense prepared basis"
            else:
                complete, proof_reason = verify_bz_certificate(
                    proof_basis,
                    bz_certificate,
                    proof_rows,
                    proof_hamming,
                    defining_rows=(np.asarray(plan.prepared_code.matrix) if lifted is None else lifted.defining_rows),
                )
        count_proof = False
        count_search_complete = False
        if (
            not complete
            and not direct_sum_claim
            and proof_basis is not None
            and (
                int(plan.prepared_code.tb) == 1
                or (input_tripled and tripled.valid)
                or lifted is not None
                or int(plan.prepared_code.tb) == 2
            )
        ):
            # An exact weight distribution this process computed for the code:
            # a class holding A_w distinct verified codewords is every codeword
            # of weight w, whatever produced the rows.
            count_lifted = lifted
            if int(plan.prepared_code.tb) == 2 and not proof_tripled:
                # `proof_tripled` is True whenever `lifted` is already set, so `count_lifted` is None here.
                from .._linalg.gf2_rref import gf2_rref_basis
                from ..low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

                lifted_basis = np.asarray(
                    gf2_rref_basis(lift_symplectic_rows_to_tripled(np.asarray(proof_basis)))[0], dtype=np.int8
                )
                counted = cached_hamming_counts(lifted_basis, tripled=True)
                if counted is not None and int(rows.cols) == int(proof_basis.shape[1]):
                    count_lifted = _LiftedProofView.of(
                        np.asarray(proof_basis),
                        rows,
                        np.asarray(plan.prepared_code.matrix),
                        lifted_basis=lifted_basis,
                    )
                else:
                    counted = None
            else:
                counted = cached_hamming_counts(proof_basis, tripled=proof_tripled)
            if counted is not None:
                proof_counts = hamming_counts if count_lifted is None else _counts(count_lifted.hamming)
                count_proof, count_reason = _represented_classes_match(proof_counts, counted, metric="Hamming")
                if count_proof:
                    complete, proof_reason = True, None
                    payload["count_certificate_class_counts"] = dict(proof_counts)
                    represented = [int(w) for w, c in proof_counts.items() if int(c) > 0 and int(w) > 0]
                    heaviest = max(represented, default=0)
                    # The represented classes are complete; the search itself is
                    # complete only when no counted class lighter than its
                    # heaviest one is missing and the requested number of
                    # classes (at most as many as the code has) is reached.
                    prefix = all(
                        int(proof_counts.get(w, 0)) == int(c)
                        for w, c in counted.items()
                        if 0 < int(w) <= heaviest and int(c) > 0
                    )
                    available = sum(1 for w, c in counted.items() if int(w) > 0 and int(c) > 0)
                    wanted = min(max(0, int(plan.low_weight.class_count)), available)
                    count_search_complete = bool(prefix and len(represented) >= wanted)
                elif proof_reason is None:
                    proof_reason = f"weight-enumerator count: {count_reason}"
        block_support_proof = False
        if claimed_complete and not complete and not direct_sum_claim and not bz_claim and not css_bz_claim:
            # Supplied rows (for example a store of completed classes) that are
            # not the whole rowspace are certified only by the independent
            # bounded Hamming-class proof; no new rows are generated.
            if int(plan.prepared_code.tb) == 2 and metric == "block-support":
                # Qubit permutations and X/Z exchanges preserve block support,
                # so complete block-support classes are invariant under the
                # two-block action. The enumeration's own histogram proves
                # them, and stored rows are proven against the code's histogram.
                complete, proof_reason = _verify_complete_classes(
                    plan,
                    counts=block_counts,
                    source_counts=(raw.source_weight_counts if raw.source_weight_metric == "block-support" else None),
                    metric="block-support",
                )
                block_support_proof = complete
            elif metric != "hamming" and not (
                int(plan.prepared_code.tb) == 3 and tripled.valid and metric == "block-support"
            ):
                proof_reason = f"metric {metric!r} is not certified as a Hamming-class invariant"
            else:
                complete, proof_reason = _verify_complete_classes(
                    plan,
                    counts=hamming_counts,
                    source_counts=_source_hamming_counts(
                        raw, input_tripled=input_tripled, tb=int(plan.prepared_code.tb)
                    ),
                )
        if lifted is not None and complete and (bz_claim or css_bz_claim or count_proof):
            # Proved on the lift (its certificate or its count): complete Pauli-weight classes of the [X|Z] code, the
            # two-block metric. Classes the histogram proved keep the metric it proved them in.
            block_support_proof = True
            metric = "block-support"
        if block_support_proof:
            scope = BLOCK_SUPPORT_COMPLETE_SCOPE
        elif complete and not direct_sum_claim:
            # The finalizer's independent histogram comparison is stronger
            # than producer terminology: publish one canonical certificate.
            metric = "hamming"
            scope = (
                (
                    "complete_binary_rowspace"
                    if plan.prepared_code.rank == 0 or zero_rows != len(rows)
                    else CODE_PREDICATE_INVARIANT_SCOPE
                )
                if no_search_proof
                else "completed_hamming_weight_classes"
            )
        if publish_desauto_evidence:
            payload["desauto_invariant_rows_complete"] = bool(complete)
            payload["desauto_invariant_metric"] = metric or None
            payload["desauto_invariant_rows_scope"] = scope or "supplied_or_sampled_rows"
        if claimed_complete or direct_sum_claim or count_proof:
            payload["desauto_invariant_completeness_verified"] = bool(complete)
            payload["desauto_invariant_completeness_verification"] = (
                "structural-no-search"
                if no_search_proof
                else WEIGHT_COUNT_PROOF
                if count_proof
                else CSS_BZ_PROOF
                if css_bz_claim
                else BZ_COMPLETENESS_PROOF
                if bz_claim
                else _component_proof_label(direct_sum_evidence)
                if direct_sum_claim
                else "exact-source-block-support-histogram"
                if block_support_proof
                else "exact-source-hamming-histogram"
            )
        # Rows are scanned in their verified order and the scan stops once the
        # input rank is reached; only the span decision is published.
        # Only whether the rows reach the input rank is published, so the scan
        # stops at the first chunk that reaches it.
        span_rank = packed_rank_scan(rows, target_rank=plan.prepared_code.rank).rank
        span = bool(plan.prepared_code.rank is not None and span_rank >= int(plan.prepared_code.rank))
        if count_proof:
            payload["count_certificate_lightest_classes"] = bool(count_search_complete and span)
            if count_search_complete and span:
                # The finalizer's proof supersedes the producer's own statements.
                payload["completion_exact"] = True
                payload["completion_attempted"] = True
                for stale in ("desauto_invariant_reason_not_complete", "completion_exact_downgrade_reason"):
                    payload.pop(stale, None)
                if payload.get("result_truncated") is True:
                    # The rows a stopped search found are proved complete all the same.
                    payload["result_truncated"] = False
                    payload["count_certificate_completed_truncated_search"] = True
        if claimed_complete and not complete:
            # A completeness claim the finalizer could not prove is withdrawn.
            payload["completion_exact"] = False
        reason = None
        if not complete:
            reason = (
                proof_reason
                or _payload_text(
                    payload,
                    "completion_exact_downgrade_reason",
                    "desauto_invariant_reason_not_complete",
                )
                or "invariant classes were not certified complete"
            )
            if publish_desauto_evidence:
                payload["desauto_invariant_reason_not_complete"] = reason

        owned_rows = rows if isinstance(rows, PackedRows) else np.ascontiguousarray(rows, dtype=np.int8)
        owned_auxiliary = None if auxiliary is None else np.ascontiguousarray(auxiliary, dtype=np.int8)
        payload["low_weight_output_rows"] = int(owned_rows.shape[0])
        payload["low_weight_output_weight_counts"] = dict(hamming_counts)
        if int(plan.prepared_code.tb) > 1 or "hamming_weight_counts" in payload:
            payload["hamming_weight_counts"] = dict(hamming_counts)
        if int(plan.prepared_code.tb) > 1 or "tb_weight_counts" in payload:
            payload["tb_weight_counts"] = dict(block_counts)
        if duplicate_rows_removed:
            payload["duplicate_rows_removed"] = int(
                duplicate_rows_removed
                + int(
                    cast(
                        Any,
                        payload.get("duplicate_rows_removed", 0) or 0,
                    )
                )
            )
        if plan.exact_backend.effective != "none":
            payload["desauto_invariant_rows_span_input_rank"] = bool(span)
        if auxiliary is not None and int(auxiliary.shape[0]):
            payload["desauto_external_auxiliary_rows"] = int(auxiliary.shape[0])
            payload["desauto_external_auxiliary_rows_scope"] = "supplied-invariant-structure"
            payload["desauto_auxiliary_rows_excluded_from_class_certificate"] = True
        return VerifiedInvariantSet(
            rows=owned_rows,
            auxiliary_rows=owned_auxiliary,
            payload=MappingProxyType(payload),
            transport=raw.transport,
            zero_rows=zero_rows,
            duplicate_rows_removed=duplicate_rows_removed,
            rowspace_rows_checked=int(checked_rows.shape[0]),
            hamming_weight_counts=hamming_counts,
            invariant_metric=metric,
            invariant_scope=scope,
            invariant_rows_complete=complete,
            invariant_rows_span_input_rank=span,
            reason_not_complete=reason,
        )


__all__ = [
    "InvariantFinalizer",
    "native_exhaustive_counts",
    "TripledRowCertificate",
    "VerifiedInvariantSet",
]
