"""Engine payload and exactness contracts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, cast

import numpy as np


_FULL_CODE_SCOPE = "complete-code-automorphism-group"
# Supplied rows of zero words alone (no search): Desauto's code predicate is then the only constraint, so its exact
# group is the code's, yet the rows do not span the code and earn no whole-group scope. The invariant scope, and
# the certificate scope naming the proof (`code_predicate_proves_group`).
CODE_PREDICATE_INVARIANT_SCOPE = "code_predicate_with_zero_invariant"
CODE_PREDICATE_GROUP_SCOPE = "code-predicate-group"
# A feed made of each direct-sum component's canonical retained classes.
DIRECT_SUM_COMPONENT_CLASSES_SCOPE = "complete_direct_sum_component_classes"
# A group assembled from each direct-sum component's certified group.
DIRECT_SUM_COMPONENT_GROUPS_SCOPE = "complete_direct_sum_component_groups"
HAMMING_COMPLETE_INVARIANT_SCOPES = frozenset(
    {
        "analytic_universal_binary_code",
        "completed_hamming_weight_classes",
        "completed_hamming_weight_classes_via_tripled_equivalence",
        DIRECT_SUM_COMPONENT_CLASSES_SCOPE,
        "complete_binary_rowspace",
        CODE_PREDICATE_INVARIANT_SCOPE,
    }
)
# Complete block-support (Pauli-weight) classes of a two-block `[X|Z]` code: invariant under the two-block action
# (qubit permutations and X/Z exchanges), so complete only in the block-support metric.
BLOCK_SUPPORT_COMPLETE_SCOPE = "completed_block_support_weight_classes"
# An embedded-code group whose component searches (the X and Z feeds and their
# exact intersection, or the tripled-QPCM search of the embedded code) are all certified.
EMBEDDED_CERTIFIED_SEARCHES_SCOPE = "embedded_code_certified_searches"
# Complete Hamming scopes plus an assembled direct-sum group: every scope that certifies a Desauto feed.
COMPLETE_DESAUTO_FEED_SCOPES = HAMMING_COMPLETE_INVARIANT_SCOPES | {DIRECT_SUM_COMPONENT_GROUPS_SCOPE}
# The restricted quantum actions an engine names as its result scope on every backend.
TWO_BLOCK_SUBGROUP_SCOPE = "two-block-subgroup-of-code-automorphisms"
QUBIT_PERMUTATION_SUBGROUP_SCOPE = "qubit-permutation-subgroup-of-code-automorphisms"
CLASSICAL_BLOCK_SUBGROUP_SCOPE = "classical_block_permutation_subgroup"
# A restricted action's whole group, proved by complete classes that span the code. It is still a subgroup of the
# code's full (local-Clifford) group, which `full-code-group` keeps naming.
COMPLETE_TWO_BLOCK_GROUP_SCOPE = "complete-two-block-group"
COMPLETE_QUBIT_PERMUTATION_GROUP_SCOPE = "complete-qubit-permutation-group"
RESTRICTED_ACTION_SCOPES = frozenset(
    {
        TWO_BLOCK_SUBGROUP_SCOPE,
        QUBIT_PERMUTATION_SUBGROUP_SCOPE,
        CLASSICAL_BLOCK_SUBGROUP_SCOPE,
        COMPLETE_TWO_BLOCK_GROUP_SCOPE,
        COMPLETE_QUBIT_PERMUTATION_GROUP_SCOPE,
    }
)
# Each restricted whole-group scope: the `search_encoding` whose group it names, and its scope when not proved whole.
COMPLETE_RESTRICTED_GROUP_SCOPES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        COMPLETE_TWO_BLOCK_GROUP_SCOPE: ("two_block", TWO_BLOCK_SUBGROUP_SCOPE),
        COMPLETE_QUBIT_PERMUTATION_GROUP_SCOPE: ("qubit_permutation", QUBIT_PERMUTATION_SUBGROUP_SCOPE),
    }
)
_GRAPH_COMPLETE_INVARIANT_SCOPE = "complete-graph-support-invariant"


def _require_exact_str_dict_keys(value: dict[Any, Any], *, label: str) -> None:
    """Reject producer key subclasses before any hash/equality lookup."""
    for key in dict.keys(value):
        if type(key) is not str:
            raise TypeError(f"{label} keys must be exact built-in str objects")


def complete_invariant_scope_matches_metric(scope: str | None, metric: str | None) -> bool:
    """Return whether a canonical complete scope is compatible with its metric."""
    if scope in HAMMING_COMPLETE_INVARIANT_SCOPES:
        return metric == "hamming"
    if scope == BLOCK_SUPPORT_COMPLETE_SCOPE:
        return metric == "block-support"
    return scope in {
        _GRAPH_COMPLETE_INVARIANT_SCOPE,
        DIRECT_SUM_COMPONENT_GROUPS_SCOPE,
        EMBEDDED_CERTIFIED_SEARCHES_SCOPE,
    } and metric in {
        "hamming",
        "block-support",
    }


class SearchOutcome(str, Enum):
    """Canonical outcome vocabulary for normalized searches.

    `OK` is a result the engine completed within its budgets; `PARTIAL` a
    result stopped by a bound, so any order it carries is a lower bound;
    `TIMEOUT` a wall-clock expiry; `FAILED` an engine error; and
    `NOT_APPLICABLE` a route that does not apply to the supplied input. It
    subclasses `str`, so members compare equal to their payload spelling.
    """

    OK = "ok"
    PARTIAL = "partial"
    TIMEOUT = "timeout"
    FAILED = "failed"
    NOT_APPLICABLE = "not-applicable"


def _whole_group_errors(certificate: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the proof obligations a certificate naming a whole group violates.

    Every scope that names a group proved whole (`certifies_whole_group`) rests on these: an exact backend for the
    supplied structure, generators validated against the original code, complete invariant classes spanning the input
    rank, a retention metric matching the invariant scope, a block constraint that is both required and verified (or
    absent when not required), and an exact order for the complete returned generator list.
    """
    errors: list[str] = []
    if certificate.get("backend_exact_for_supplied_structure") is not True:
        errors.append("exact backend")
    if certificate.get("generators_preserve_original_code") is not True:
        errors.append("generator validation")
    if certificate.get("invariant_rows_complete") is not True:
        errors.append("complete invariants")
    if certificate.get("invariant_rows_span_input_rank") is not True:
        errors.append("input-rank span")
    if not complete_invariant_scope_matches_metric(
        certificate.get("invariant_rows_scope"), certificate.get("invariant_metric")
    ):
        errors.append("compatible complete invariant scope and metric")
    required = certificate.get("block_constraint_required")
    if required is None:
        errors.append("known block semantics")
    elif required is True and (
        certificate.get("block_constraint_applied") is not True
        or certificate.get("block_constraint_verified") is not True
    ):
        errors.append("verified block constraint")
    elif required is False and certificate.get("block_constraint_applied") is not False:
        errors.append("absence of an unrequired block constraint")
    if (
        certificate.get("returned_generator_order_exact") is not True
        or certificate.get("generators_truncated") is not False
    ):
        errors.append("exact returned-generator order")
    return tuple(errors)


def _full_code_errors(certificate: SearchCertificate) -> tuple[str, ...]:
    """Return the proof obligations a claimed full-code certificate violates: `_whole_group_errors` and its scope."""
    errors = list(_whole_group_errors(certificate))
    if certificate.scope != _FULL_CODE_SCOPE:
        errors.append("canonical full-code scope")
    return tuple(errors)


def code_predicate_proves_group(certificate: Mapping[str, Any]) -> bool:
    """Whether a certificate's evidence is Desauto's code predicate on zero rows, every other obligation proved.

    Its group is the code's whole group, but its rows do not span the code, so it is named
    `CODE_PREDICATE_GROUP_SCOPE`, neither `full-code-group` nor a `complete-*-group`.
    """
    return certificate.get("invariant_rows_scope") == CODE_PREDICATE_INVARIANT_SCOPE and _whole_group_errors(
        certificate
    ) == ("input-rank span",)


def certifies_whole_group(certificate: Mapping[str, Any], *, search_encoding: str | None) -> bool:
    """Whether a certificate proves the requested group whole.

    The requested group is the full code group, or under `search_encoding="two_block"` or `"qubit_permutation"` that
    action's group (`COMPLETE_RESTRICTED_GROUP_SCOPES`). Either scope needs every obligation of
    `_whole_group_errors`; the full code group also needs `full_code_automorphism_certified`.
    """
    scope = certificate.get("scope")
    if scope == _FULL_CODE_SCOPE:
        return certificate.get("full_code_automorphism_certified") is True and not _whole_group_errors(certificate)
    restricted = COMPLETE_RESTRICTED_GROUP_SCOPES.get(scope) if type(scope) is str else None
    return restricted is not None and restricted[0] == search_encoding and not _whole_group_errors(certificate)


@dataclass(frozen=True, slots=True)
class RawSearchResult:
    """Untrusted output returned by one transport.

    Raw payloads and row buffers remain transport-owned and
    mutable.  They acquire proof meaning only when the invariant finalizer
    returns a `VerifiedInvariantSet`.
    """

    payload: dict[str, object]
    rows: np.ndarray | None
    transport: str
    error: str = ""


@dataclass(frozen=True, slots=True)
class RawLowWeightResult(RawSearchResult):
    """Raw producer rows before representation inversion or row verification.

    `rows_verified` marks codeword rows whose rowspace membership is already
    settled where they entered: rows the in-process kernels or the completion
    enumerate from the input basis, subprocess dumps checked on read, stores
    validated on load and supplied vectors partitioned at planning. The
    finalizer checks membership only for rows without that mark.
    `source_weight_counts` is the source code's exact class histogram in
    `source_weight_metric` (`"hamming"` or `"block-support"`) when an
    in-process exhaustive enumeration counted every codeword; the finalizer
    then compares the represented classes with it instead of enumerating the
    code again.
    """

    auxiliary_rows: np.ndarray | None = None
    rows_verified: bool = False
    source_weight_counts: Mapping[str, int] | None = None
    source_weight_metric: str = ""


def require_automorphism_result(payload: object) -> dict[str, object]:
    """Enforce the public mapping contract without adding undeclared keys."""
    if not isinstance(payload, dict):
        raise TypeError(f"automorphism result must be a dict, got {type(payload).__name__}")
    return payload


def require_low_weight_result(
    result: object,
    *,
    expected_cols: int,
) -> tuple[dict[str, object], np.ndarray]:
    """Enforce the low-weight tuple and shape contract.

    The engines own the stop status: a search stopped by its time cutoff is the
    normal time-only result (`status="ok"`,
    `low_weight_timeout_status="search-cutoff"`, `result_truncated`) and is
    published as is.
    """
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError("low-weight result must be a (payload, vectors) tuple")
    payload, vectors = result
    if not isinstance(payload, dict):
        raise TypeError(f"low-weight payload must be a dict, got {type(payload).__name__}")
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise TypeError("low-weight vectors must be a two-dimensional numpy array")
    if int(vectors.shape[1]) != int(expected_cols):
        raise ValueError(f"low-weight vectors have {int(vectors.shape[1])} columns; expected {int(expected_cols)}")
    return payload, vectors


@dataclass(frozen=True, slots=True)
class SearchCertificate(Mapping[str, Any]):
    """Proof obligations for a normalized automorphism result.

    Evidence covers backend exactness, invariant completeness and span,
    block constraints, generator validity and returned-generator order.
    None records an unproved obligation.
    full_code_automorphism_certified requires the applicable obligations.
    scope names the resulting group and reason_not_complete lists open checks.

    Attributes:
        backend_exact_for_supplied_structure: Backend exactness for its feed.
        generators_preserve_original_code: Every returned generator preserves the code.
        invariant_rows_complete: Retained classes or the stated invariant scope are complete.
        invariant_rows_span_input_rank: Invariant rows span the input code.
        invariant_metric: Retention metric.
        invariant_rows_scope: Mathematical scope covered by the invariant rows.
        block_constraint_applied: The block constraint was enabled.
        block_constraint_required: The layout needs a block constraint.
        block_constraint_verified: Generator block preservation was checked.
        returned_generator_order_exact: The stated order belongs to the returned generators.
        full_code_automorphism_certified: Aggregate full-group verdict.
        scope: Full group, validated subgroup or stabilizer described by the proof.
        reason_not_complete: Open proof obligations, or None.
        generators_truncated: Whether a cap cut the returned list; None is unknown.
        invariant_completeness_proof: How the invariant classes were proved
            complete (for example "exact-source-hamming-histogram" or
            "brouwer-zimmermann-information-set-bound"), or None.
    """

    backend_exact_for_supplied_structure: bool | None
    generators_preserve_original_code: bool | None
    invariant_rows_complete: bool | None
    invariant_rows_span_input_rank: bool | None
    invariant_metric: str | None
    invariant_rows_scope: str | None
    block_constraint_applied: bool | None
    block_constraint_required: bool | None
    block_constraint_verified: bool | None
    returned_generator_order_exact: bool | None
    full_code_automorphism_certified: bool
    scope: str
    reason_not_complete: str | None
    generators_truncated: bool | None = None
    invariant_completeness_proof: str | None = None

    _CORE_KEYS = (
        "backend_exact_for_supplied_structure",
        "generators_preserve_original_code",
        "invariant_rows_complete",
        "invariant_rows_span_input_rank",
        "invariant_metric",
        "invariant_rows_scope",
        "block_constraint_applied",
        "block_constraint_required",
        "block_constraint_verified",
        "returned_generator_order_exact",
        "full_code_automorphism_certified",
        "scope",
        "reason_not_complete",
        "generators_truncated",
        "invariant_completeness_proof",
    )
    _EXPLANATION_KEYS = (
        "mathematical_object",
        "exact_scope",
        "validated_scope",
        "completeness_proof",
        "order_scope",
    )

    _OPTIONAL_BOOL_FIELDS = (
        "backend_exact_for_supplied_structure",
        "generators_preserve_original_code",
        "invariant_rows_complete",
        "invariant_rows_span_input_rank",
        "block_constraint_applied",
        "block_constraint_required",
        "block_constraint_verified",
        "returned_generator_order_exact",
        "generators_truncated",
    )
    _OPTIONAL_TEXT_FIELDS = (
        "invariant_metric",
        "invariant_rows_scope",
        "reason_not_complete",
        "invariant_completeness_proof",
    )

    def __post_init__(self) -> None:
        """Reject lossy proof fields and contradictory full-code claims."""
        for field_name in self._OPTIONAL_BOOL_FIELDS:
            value = getattr(self, field_name)
            if value is not None and type(value) is not bool:
                raise TypeError(f"certificate {field_name} must be bool or None")
        if type(self.full_code_automorphism_certified) is not bool:
            raise TypeError("certificate full_code_automorphism_certified must be a bool")
        for field_name in self._OPTIONAL_TEXT_FIELDS:
            value = getattr(self, field_name)
            if value is not None and type(value) is not str:
                raise TypeError(f"certificate {field_name} must be str or None")
        if type(self.scope) is not str or not self.scope.strip():
            raise TypeError("certificate scope must be a non-empty str")
        if self.full_code_automorphism_certified:
            errors = _full_code_errors(self)
            if errors:
                raise ValueError(
                    "a full-code certificate requires every proof obligation to be true: " + ", ".join(errors)
                )
            if self.reason_not_complete is not None:
                raise ValueError("a full-code certificate cannot carry reason_not_complete")
        else:
            if self.scope == _FULL_CODE_SCOPE:
                raise ValueError("the canonical full-code scope is reserved for a complete certificate")
            errors = _whole_group_errors(self) if self.scope in COMPLETE_RESTRICTED_GROUP_SCOPES else ()
            if errors:
                raise ValueError(
                    f"the scope {self.scope!r} requires every proof obligation to be true: " + ", ".join(errors)
                )
            if self.scope == CODE_PREDICATE_GROUP_SCOPE and not code_predicate_proves_group(self):
                raise ValueError(f"the scope {self.scope!r} requires the code predicate on zero rows and its proof")
            if self.reason_not_complete is None or not self.reason_not_complete.strip():
                raise ValueError("an incomplete certificate requires a non-empty reason_not_complete")

    @property
    def mathematical_object(self) -> str:
        """Return the group object whose scope this certificate describes."""
        if self.full_code_automorphism_certified:
            return "coordinate-automorphism group of the original binary linear code"
        if self.backend_exact_for_supplied_structure is True:
            return "stabilizer of the supplied invariant structure"
        if self.generators_preserve_original_code is True:
            return "validated subgroup of the original code automorphism group"
        return "candidate coordinate-permutation group"

    @property
    def exact_scope(self) -> str:
        """Return the largest scope whose exactness is established."""
        if self.full_code_automorphism_certified:
            return "original-code-automorphism-group"
        if self.backend_exact_for_supplied_structure is True:
            return "supplied-invariant-structure-stabilizer"
        return "not-established"

    @property
    def validated_scope(self) -> str:
        """Return what was validated independently of completeness."""
        if self.generators_preserve_original_code is True:
            return "returned-generators-preserve-original-code"
        if self.generators_preserve_original_code is False:
            return "returned-generators-failed-original-code-validation"
        return "not-established"

    @property
    def completeness_proof(self) -> str | None:
        """Name the full-code proof, or return `None` when none was earned."""
        if not self.full_code_automorphism_certified:
            return None
        return "complete-scoped-invariants+exact-backend+validated-generators+exact-order"

    @property
    def order_scope(self) -> str:
        """Classify the published order as exact, a lower bound, or unknown."""
        if self.returned_generator_order_exact is True and self.generators_truncated is False:
            return "exact-returned-generator-group"
        if self.generators_preserve_original_code is True and self.generators_truncated is False:
            return "returned-generator-group-lower-bound"
        return "not-established"

    def __getitem__(self, key: str) -> Any:
        if type(key) is not str:
            raise TypeError("certificate lookup keys must be exact built-in str objects")
        if key in self._CORE_KEYS or key in self._EXPLANATION_KEYS:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter((*self._CORE_KEYS, *self._EXPLANATION_KEYS))

    def __len__(self) -> int:
        return len(self._CORE_KEYS) + len(self._EXPLANATION_KEYS)

    @classmethod
    def from_public_dict(cls, value: Mapping[str, Any]) -> SearchCertificate:
        """Rebuild a certificate without truthiness or producer callbacks."""
        if type(value) is not dict:
            raise TypeError("public certificate must be a built-in dict")

        value_dict = cast(dict[str, Any], value)
        _require_exact_str_dict_keys(value_dict, label="public certificate")
        missing = object()

        def optional_bool(key: str, fallback: str | None = None) -> bool | None:
            raw = dict.get(value_dict, key, missing)
            fallback_raw = missing if fallback is None else dict.get(value_dict, fallback, missing)
            for field_name, candidate in ((key, raw), (fallback, fallback_raw)):
                if candidate is not missing and candidate is not None and type(candidate) is not bool:
                    raise TypeError(f"public certificate {field_name} must be bool or None")
            if raw is not missing and fallback_raw is not missing and raw is not fallback_raw:
                raise ValueError(f"public certificate fields {key} and {fallback} disagree")
            if raw is missing:
                raw = None if fallback_raw is missing else fallback_raw
            return cast(bool | None, raw)

        def optional_text(key: str) -> str | None:
            raw = dict.get(value_dict, key, None)
            if raw is not None and type(raw) is not str:
                raise TypeError(f"public certificate {key} must be str or None")
            return raw

        full = dict.get(value_dict, "full_code_automorphism_certified", False)
        if type(full) is not bool:
            raise TypeError("public certificate full_code_automorphism_certified must be a bool")
        scope = dict.get(value_dict, "scope", "unclassified-search-result")
        if type(scope) is not str:
            raise TypeError("public certificate scope must be a str")
        return cls(
            backend_exact_for_supplied_structure=optional_bool("backend_exact_for_supplied_structure"),
            generators_preserve_original_code=optional_bool("generators_preserve_original_code"),
            invariant_rows_complete=optional_bool("invariant_rows_complete"),
            invariant_rows_span_input_rank=optional_bool("invariant_rows_span_input_rank"),
            invariant_metric=optional_text("invariant_metric"),
            invariant_rows_scope=optional_text("invariant_rows_scope"),
            block_constraint_applied=optional_bool("block_constraint_applied"),
            block_constraint_required=optional_bool("block_constraint_required"),
            block_constraint_verified=optional_bool("block_constraint_verified"),
            returned_generator_order_exact=optional_bool("returned_generator_order_exact"),
            full_code_automorphism_certified=full,
            scope=scope,
            reason_not_complete=optional_text("reason_not_complete"),
            generators_truncated=optional_bool("generators_truncated", "truncated"),
            invariant_completeness_proof=optional_text("invariant_completeness_proof"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON-compatible certificate block."""
        return dict(self)


__all__ = [
    "CODE_PREDICATE_GROUP_SCOPE",
    "CODE_PREDICATE_INVARIANT_SCOPE",
    "COMPLETE_RESTRICTED_GROUP_SCOPES",
    "RawLowWeightResult",
    "RawSearchResult",
    "SearchCertificate",
    "SearchOutcome",
    "certifies_whole_group",
    "code_predicate_proves_group",
    "complete_invariant_scope_matches_metric",
    "require_automorphism_result",
    "require_low_weight_result",
]
