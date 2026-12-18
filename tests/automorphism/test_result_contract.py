"""Focused tests for the immutable facade result contract."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import CODE_422, steane

from autkit import find_code_automorphisms
from autkit.automorphism.result import SearchCertificate, SearchOutcome
from autkit.automorphism.result_normalization import _normalize_automorphisms, _order_exact, _search_outcome


@pytest.mark.parametrize(
    ("payload", "expected"),
    (
        ({"status": "ok"}, SearchOutcome.OK),
        ({"status": "inconclusive"}, SearchOutcome.PARTIAL),
        ({"status": "error"}, SearchOutcome.FAILED),
        ({"status": "not_requested"}, SearchOutcome.NOT_APPLICABLE),
        ({"status": "timeout"}, SearchOutcome.TIMEOUT),
        # A low-weight search cutoff is a truncated but usable result.
        (
            {"status": "ok", "low_weight_stop_reason": "timeout", "low_weight_timeout_status": "search-cutoff"},
            SearchOutcome.OK,
        ),
    ),
)
def test_engine_statuses_map_to_one_outcome_vocabulary(payload, expected):
    assert _search_outcome(payload) is expected


def test_full_certificate_rejects_missing_proof_obligations():
    with pytest.raises(ValueError, match="every proof obligation"):
        SearchCertificate(
            backend_exact_for_supplied_structure=True,
            generators_preserve_original_code=True,
            invariant_rows_complete=True,
            invariant_rows_span_input_rank=True,
            invariant_metric="hamming",
            invariant_rows_scope="completed_hamming_weight_classes",
            block_constraint_applied=False,
            block_constraint_required=False,
            block_constraint_verified=None,
            returned_generator_order_exact=None,
            full_code_automorphism_certified=True,
            scope="complete-code-automorphism-group",
            reason_not_complete=None,
        )


_CERTIFIED = {
    "status": "ok",
    "order": "1",
    "generators": [],
    "exact_backend": True,
    "validated_result": True,
    "desauto_invariant_rows_complete": True,
    "desauto_invariant_rows_span_input_rank": True,
    "desauto_invariant_metric": "hamming",
    "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
    "returned_generator_order_exact": True,
    "generator_capture_complete": True,
    "complete_code_automorphism_result": True,
    "tb": 1,
}


@pytest.mark.parametrize(
    ("changes", "removed", "reasons"),
    [
        # tb > 1 requires the verified block constraint.
        (
            {"tb": 2, "desauto_block_constraint_applied": False, "desauto_block_constraint_verified": False},
            (),
            ["required block constraint"],
        ),
        # Generic completion flags do not establish the scoped invariant completeness.
        (
            {"completion_exact": True, "completion_spans_input_rank": True, "resolved_weight_metric": "hamming"},
            (
                "validated_result",
                "desauto_invariant_rows_complete",
                "desauto_invariant_rows_span_input_rank",
                "desauto_invariant_metric",
                "desauto_invariant_rows_scope",
                "returned_generator_order_exact",
            ),
            ["certified backend scope"],
        ),
        # Incomplete scope, and a merely requested metric.
        (
            {"desauto_invariant_rows_scope": "supplied_or_sampled_rows", "requested_weight_metric": "hamming"},
            ("desauto_invariant_metric",),
            ["certified backend scope", "metric is not established"],
        ),
        # The unqualified completed scope.
        ({"desauto_invariant_rows_scope": "completed_retained_weight_classes"}, (), ["certified backend scope"]),
        # A Hamming-complete scope contradicts a block-support metric.
        ({"desauto_invariant_metric": "block-support"}, (), ["metric contradicts"]),
        # The Desauto metric is never inferred from the producer headline.
        ({"resolved_weight_metric": "hamming"}, ("desauto_invariant_metric",), ["metric is not established"]),
    ],
    ids=[
        "block-constraint",
        "generic-completion",
        "incomplete-scope",
        "unqualified-scope",
        "metric-contradiction",
        "headline",
    ],
)
def test_normalized_certificate_withholds_full_scope_without_every_proof(changes, removed, reasons) -> None:
    payload = {k: v for k, v in {**_CERTIFIED, **changes}.items() if k not in removed}
    certificate = _normalize_automorphisms(payload)["certificate"]
    assert certificate["full_code_automorphism_certified"] is False
    for reason in reasons:
        assert reason in certificate["reason_not_complete"]
    assert _normalize_automorphisms(_CERTIFIED)["certificate"]["full_code_automorphism_certified"] is True


@pytest.mark.parametrize(
    "incomplete_evidence",
    (
        {"generators_possibly_truncated": True},
        {"generators_truncated": True},
        {"generator_capture_complete": False},
        {"order_schreier_sims_capped": True},
    ),
)
def test_truncated_or_capped_generator_evidence_overrides_explicit_order_claim(incomplete_evidence):
    payload = {
        "order": "2",
        "generators": [[1, 0]],
        "returned_generator_order_exact": True,
        **incomplete_evidence,
    }
    assert _order_exact(payload, payload["order"], payload["generators"]) is False


def test_nontrivial_order_requires_returned_generators_and_consistent_count():
    empty = {"order": "2", "generators": [], "order_basis": "generators"}
    assert _order_exact(empty, empty["order"], empty["generators"]) is False

    mismatch = {
        "order": "2",
        "generators": [[1, 0]],
        "generator_count": 2,
        "returned_generator_order_exact": True,
    }
    assert _order_exact(mismatch, mismatch["order"], mismatch["generators"]) is False


def test_generator_capture_requires_literal_explicit_completeness() -> None:
    base = {
        "status": "ok",
        "order": "1",
        "generators": [],
        "generator_count": 0,
        "order_schreier_sims_capped": False,
    }
    unknown = _normalize_automorphisms(base)["certificate"]
    assert unknown["generators_truncated"] is None

    complete = _normalize_automorphisms({**base, "generator_capture_complete": True})["certificate"]
    assert complete["generators_truncated"] is False

    unrelated = _normalize_automorphisms({**base, "low_weight": {"generator_capture_complete": True}})["certificate"]
    assert unrelated["generators_truncated"] is None


def test_string_and_numeric_truth_values_cannot_earn_a_certificate() -> None:
    certificate = _normalize_automorphisms(
        {
            "status": "ok",
            "order": "1",
            "generators": [],
            "exact_backend": "true",
            "validated_result": 1,
            "desauto_invariant_rows_complete": "true",
            "desauto_invariant_rows_span_input_rank": np.bool_(True),
            "desauto_invariant_metric": "hamming",
            "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
            "desauto_block_constraint_applied": "false",
            "returned_generator_order_exact": "true",
            "complete_code_automorphism_result": "true",
            "generator_capture_complete": "true",
            "tb": 1.9,
        }
    )["certificate"]

    assert certificate["full_code_automorphism_certified"] is False
    assert certificate["backend_exact_for_supplied_structure"] is None
    assert certificate["generators_truncated"] is None
    assert certificate["block_constraint_required"] is None


def test_public_certificate_aliases_must_agree_exactly() -> None:
    with pytest.raises(ValueError, match="disagree"):
        SearchCertificate.from_public_dict(
            {
                "full_code_automorphism_certified": False,
                "scope": "unclassified-search-result",
                "reason_not_complete": "missing proof",
                "generators_truncated": None,
                "truncated": False,
            }
        )


def test_incomplete_certificate_cannot_claim_the_full_scope_or_omit_reason() -> None:
    kwargs = dict(
        backend_exact_for_supplied_structure=None,
        generators_preserve_original_code=None,
        invariant_rows_complete=None,
        invariant_rows_span_input_rank=None,
        invariant_metric=None,
        invariant_rows_scope=None,
        block_constraint_applied=None,
        block_constraint_required=None,
        block_constraint_verified=None,
        returned_generator_order_exact=None,
        full_code_automorphism_certified=False,
        generators_truncated=None,
    )
    with pytest.raises(ValueError, match="reserved"):
        SearchCertificate(
            **kwargs,
            scope="complete-code-automorphism-group",
            reason_not_complete="not complete",
        )
    with pytest.raises(ValueError, match="reason_not_complete"):
        SearchCertificate(
            **kwargs,
            scope="unclassified-search-result",
            reason_not_complete=None,
        )


def test_certificate_keys_and_lookups_reject_str_subclasses_without_callbacks() -> None:
    class HostileKey(str):
        calls = 0

        def __eq__(self, other: object) -> bool:
            type(self).calls += 1
            raise AssertionError("hostile key equality callback executed")

        __hash__ = str.__hash__

    public = {
        "full_code_automorphism_certified": False,
        "scope": "unclassified-search-result",
        "reason_not_complete": "x",
    }
    with pytest.raises(TypeError, match="public certificate keys"):
        SearchCertificate.from_public_dict({HostileKey(k) if k == "scope" else k: v for k, v in public.items()})
    certificate = SearchCertificate.from_public_dict(public)
    with pytest.raises(TypeError, match="lookup keys"):
        certificate[HostileKey("scope")]
    assert HostileKey.calls == 0


FULL_ORDER = {"steane": 1008, "422": 144}
CODES = {"steane": steane(), "422": CODE_422}
LANES = [(backend, feed) for backend in ("desauto", "traces", "nauty") for feed in ("none", "random-ge", "stern")]


@pytest.mark.parametrize("name", sorted(CODES))
@pytest.mark.parametrize(("backend", "feed"), LANES)
@pytest.mark.parametrize("exact", [False, True])
def test_full_code_group_label_requires_the_full_order(name: str, backend: str, feed: str, exact: bool) -> None:
    kwargs = {"kind": "css", "backend": backend, "low_weight_method": feed, "seed": 1, "threads": 1, "exact": exact}
    block = find_code_automorphisms(CODES[name], **kwargs)["automorphisms"]
    full = block["certificate"]["full_code_automorphism_certified"] is True
    assert (block["group_scope"] == "full-code-group") == (full and block["order"] is not None)
    if full:
        assert block["order_int"] == FULL_ORDER[name]
        assert block["exactness"]["complete_code_automorphism_result"] is True
    elif block["order"] is not None:
        assert block["group_scope"] == "uncertified"
        assert FULL_ORDER[name] % int(block["order"]) == 0
    else:
        assert exact and block["order_int"] is None


EMPTY_QUBIT = np.zeros((0, 2), dtype=np.int8)
ENCODING_CODES = {
    "empty-1-qubit": (EMPTY_QUBIT, "qpcm", 6),
    "steane": (steane(), "css", 1008),
    "422": (CODE_422, "css", 144),
}


@pytest.mark.parametrize(
    ("name", "encoding", "exact"),
    [
        ("422", "qpcm", False),
        ("steane", "qpcm", True),
        ("empty-1-qubit", "two_block", False),
        ("422", "two_block", True),
    ],
)
def test_effective_search_encoding_decides_the_scope(name: str, encoding: str, exact: bool) -> None:
    code, kind, full_order = ENCODING_CODES[name]
    result = find_code_automorphisms(
        code,
        kind=kind,
        backend="desauto",
        exact=exact,
        low_weight_method="none" if name == "empty-1-qubit" else "random-ge",
        seed=1,
        threads=1,
        search_encoding=encoding,
    )
    block = result["automorphisms"]
    full = block["certificate"]["full_code_automorphism_certified"] is True
    if encoding == "qpcm":
        assert full and block["order_int"] == full_order
    else:
        assert not full and block["group_scope"] != "full-code-group"
        assert result["resolved"]["action"] != "qpcm-local-clifford"
    restricted_whole = block["certificate"].get("scope") in {
        "complete-two-block-group",
        "complete-qubit-permutation-group",
    }
    if exact and not full and not restricted_whole:
        assert block["order"] is None and block["order_int"] is None
        assert block["orders"] == {} and block["order_scopes"] == {} and block["generators"] == []
    if exact and restricted_whole:
        # exact=True returns a restricted group proved whole, as the encoding requested it.
        assert block["order_int"] is not None and block["generators"]


@pytest.mark.parametrize(
    ("name", "encoding", "backend", "message"),
    [
        ("422", "classical_block_permutation", "desauto", "unknown search_encoding"),
        ("422", "tripled", "traces", "unknown search_encoding"),
    ],
)
def test_search_encoding_refusals_are_typed(name: str, encoding: str, backend: str, message: str) -> None:
    code, kind, _order = ENCODING_CODES[name]
    with pytest.raises(ValueError, match=message):
        find_code_automorphisms(code, kind=kind, backend=backend, seed=1, threads=1, search_encoding=encoding)


@pytest.mark.parametrize("name", ["422", "steane"])
def test_two_block_encoding_agrees_across_backends(name: str) -> None:
    code, kind, _order = ENCODING_CODES[name]
    results = {
        backend: find_code_automorphisms(
            code,
            kind=kind,
            backend=backend,
            low_weight_method="none",
            seed=1,
            threads=1,
            search_encoding="two_block",
        )
        for backend in ("desauto", "traces", "nauty")
    }
    orders = {backend: result["automorphisms"]["order_int"] for backend, result in results.items()}
    assert len(set(orders.values())) == 1, orders
    for result in results.values():
        assert result["resolved"]["action"] == "two-block-symplectic"
        assert result["automorphisms"]["group_scope"] != "full-code-group"


@pytest.mark.parametrize("backend", ["desauto", "traces", "nauty"])
def test_two_block_raw_flags_claim_no_full_group(backend: str) -> None:
    result = find_code_automorphisms(
        EMPTY_QUBIT, kind="qpcm", backend=backend, low_weight_method="none", search_encoding="two_block"
    )
    raw = result["raw"]
    # The two-block group is proved whole and labelled so; nothing claims the code's full local-Clifford group.
    assert result["automorphisms"]["order"] == "2"
    assert result["automorphisms"]["group_scope"] == "complete-two-block-group"
    assert raw["complete_code_automorphism_result"] is False and raw["full_code_automorphism_certified"] is False
    assert raw["two_block_group_complete"] is True


@pytest.mark.parametrize("name", ["422", "steane"])
@pytest.mark.parametrize("backend", ["traces", "nauty"])
def test_two_block_exhaustive_classes_complete_the_two_block_group(name: str, backend: str) -> None:
    """An enumerated rowspace keeps complete block-support classes; the graph lanes certify them."""
    result = find_code_automorphisms(
        CODES[name], kind="css", backend=backend, search_encoding="two_block", seed=1, threads=1
    )
    assert result["automorphisms"]["order_int"] == {"422": 48, "steane": 336}[name]
    assert result["raw"]["two_block_group_complete"] is True


def test_gate_stage_rejects_a_search_encoding() -> None:
    from autkit import find_code_gates

    with pytest.raises(ValueError, match="tripled QPCM"):
        find_code_gates(
            CODE_422, families="transversal-clifford", strict=True, engine_options={"search_encoding": "qpcm"}
        )


def test_a_restricted_whole_group_scope_needs_its_proof() -> None:
    """A payload naming `complete-qubit-permutation-group` without the evidence keeps the subgroup scope.

    A timeout payload with order 24, an empty cut generator list and an inexact order loses the whole-group scope
    through normalization and through `exact=True`.
    """
    from autkit.api import _withhold_unproven_group
    from autkit.runtime.deadline import timeout_payload

    payload = timeout_payload("deadline", 1.0)
    payload.update(
        order="24",
        generators=[],
        generators_truncated=True,
        returned_generator_order_exact=False,
        result_scope="complete-qubit-permutation-group",
        search_encoding="qubit_permutation",
    )
    block = _normalize_automorphisms(payload)
    assert block["certificate"]["scope"] == "qubit-permutation-subgroup-of-code-automorphisms"
    forged = {
        **block,
        "order": "24",
        "certificate": {**block["certificate"], "scope": "complete-qubit-permutation-group"},
    }
    assert _withhold_unproven_group(forged, search_encoding="qubit_permutation") is True
    assert forged["order"] is None and forged["exact_withheld_order"] == "24"
    with pytest.raises(ValueError, match="requires every proof obligation"):
        SearchCertificate.from_public_dict(forged["certificate"])


@pytest.mark.parametrize("encoding", ["two_block", "qubit_permutation"])
def test_exact_keeps_a_restricted_group_only_for_its_own_encoding(encoding: str) -> None:
    from autkit.api import _withhold_unproven_group

    result = find_code_automorphisms(
        CODE_422, kind="css", backend="traces", search_encoding=encoding, seed=1, threads=1
    )
    block = result["automorphisms"]
    assert block["certificate"]["scope"] == f"complete-{encoding.replace('_', '-')}-group"
    other = "qubit_permutation" if encoding == "two_block" else "two_block"
    for requested, withheld in ((encoding, False), (other, True), ("qpcm", True), (None, True)):
        copy = {**block, "certificate": dict(block["certificate"])}
        assert _withhold_unproven_group(copy, search_encoding=requested) is withheld
    exact = find_code_automorphisms(
        CODE_422, kind="css", backend="traces", search_encoding=encoding, seed=1, threads=1, exact=True
    )
    assert exact["automorphisms"]["order"] == block["order"] is not None


def _code_predicate_certificate(**changes: object) -> dict:
    fields = {
        "backend_exact_for_supplied_structure": True,
        "generators_preserve_original_code": True,
        "invariant_rows_complete": True,
        "invariant_rows_span_input_rank": False,
        "invariant_metric": "hamming",
        "invariant_rows_scope": "code_predicate_with_zero_invariant",
        "block_constraint_applied": False,
        "block_constraint_required": False,
        "block_constraint_verified": None,
        "returned_generator_order_exact": True,
        "generators_truncated": False,
        "full_code_automorphism_certified": False,
        "scope": "code-predicate-group",
        "reason_not_complete": "invariant-row rank span is not established",
    }
    return {**fields, **changes}


def test_zero_rows_never_earn_the_full_code_scope() -> None:
    """The code predicate on zero rows proves the code's group, but zero rows do not span: no full-code certificate."""
    from autkit.automorphism.result import certifies_whole_group

    with pytest.raises(ValueError, match="input-rank span"):
        SearchCertificate.from_public_dict(
            _code_predicate_certificate(
                full_code_automorphism_certified=True,
                scope="complete-code-automorphism-group",
                reason_not_complete=None,
            )
        )
    certificate = SearchCertificate.from_public_dict(_code_predicate_certificate())
    assert certificate.scope == "code-predicate-group"
    assert not certifies_whole_group(certificate, search_encoding=None)
    with pytest.raises(ValueError, match="code predicate on zero rows"):
        SearchCertificate.from_public_dict(_code_predicate_certificate(generators_truncated=True))
