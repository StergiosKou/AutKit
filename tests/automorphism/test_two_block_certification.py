"""The certification attempt on `[X|Z]` rows (tb=2) runs on their tripled lift `[X|Z|X+Z]`.

The lift turns Pauli weight `w` into Hamming weight `2w`, so the classes it certifies are complete Pauli-weight
classes of the `[X|Z]` code, which every two-block and qubit-permutation automorphism keeps; spanning the code, they
prove both groups whole above the enumeration rank. The finalizer checks the lift's certificate on the lift.
"""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import _five_qubit_code, _split_symp, pauli_rows, repo_code, rotated_surface

import autkit
from autkit import find_code_automorphisms
from autkit.automorphism import certification_first

ROUTES = [("qubit_permutation", "traces"), ("two_block", "traces"), ("two_block", "desauto")]
FLAG = {"qubit_permutation": "qubit_permutation_group_complete", "two_block": "two_block_group_complete"}
SCOPE = {"qubit_permutation": "complete-qubit-permutation-group", "two_block": "complete-two-block-group"}


@pytest.fixture(scope="module")
def n31k0() -> np.ndarray:
    # A k=0 code-table code of rank 31, above the enumeration rank (28).
    return np.asarray(repo_code("codetables_qecc/n31k0")["s"], dtype=np.int8)


@pytest.fixture(scope="module")
def surface_48() -> tuple[np.ndarray, np.ndarray]:
    # The [[48,6]] hyperbolic surface code (rank 42), whose lift BZ on its CSS sides certifies.
    code = repo_code("hyperbolic/surface_n48_k6")
    return np.asarray(code["hx"], np.uint8), np.asarray(code["hz"], np.uint8)


def _search(code: object, kind: str, encoding: str, backend: str, **options: object) -> dict:
    return find_code_automorphisms(
        code, kind=kind, search_encoding=encoding, backend=backend, seed=1, threads=1, **options
    )


def _assert_proved(result: dict, encoding: str, order: int) -> None:
    assert result["status"] == "ok"
    assert result["automorphisms"]["order_int"] == order
    assert result["raw"][FLAG[encoding]] is True
    assert result["automorphisms"]["certificate"]["scope"] == SCOPE[encoding]
    # The restricted group is whole and labelled as its certificate names it; it is still a subgroup of the code's
    # full local-Clifford group, which only `full-code-group` names.
    assert result["automorphisms"]["group_scope"] == SCOPE[encoding]


@pytest.mark.parametrize(("encoding", "backend"), ROUTES)
def test_the_lift_proves_a_k0_code_table_group_above_the_enumeration_rank(n31k0, encoding: str, backend: str) -> None:
    _assert_proved(_search(n31k0, "qpcm", encoding, backend), encoding, 62)


@pytest.mark.parametrize(("encoding", "backend"), ROUTES)
def test_the_lift_proves_a_css_code_group_above_the_enumeration_rank(surface_48, encoding: str, backend: str) -> None:
    # 192 qubit permutations keep the code; its two-block group adds no X/Z exchange.
    _assert_proved(_search(surface_48, "css", encoding, backend), encoding, 192)


@pytest.mark.parametrize(("encoding", "backend"), ROUTES)
def test_certify_false_leaves_the_group_unproved(n31k0, encoding: str, backend: str) -> None:
    result = _search(n31k0, "qpcm", encoding, backend, engine_options={"certify": False})
    assert result["status"] == "ok"
    assert result["raw"][FLAG[encoding]] is False


def test_a_tampered_lift_feed_is_not_proved(monkeypatch, n31k0) -> None:
    # The finalizer checks the lift's certificate against the rows it is given: one row fewer, and nothing is proved.
    real = certification_first.lifted_certification_attempt

    def tampered(*args, **kwargs):
        attempt = real(*args, **kwargs)
        if attempt.rows is None:
            return attempt
        return certification_first.Attempt(attempt.payload, attempt.rows[1:], attempt.transport, attempt.disclosure)

    monkeypatch.setattr(certification_first, "lifted_certification_attempt", tampered)
    result = _search(n31k0, "qpcm", "qubit_permutation", "traces")
    assert result["raw"]["qubit_permutation_group_complete"] is False


def test_desauto_keeps_the_lifted_classes_as_its_two_block_feed(n31k0) -> None:
    # Above the rank the Hamming-class closure reaches, closing the certified classes would drop every row; Desauto
    # takes them as they are and agrees with Traces.
    desauto = _search(n31k0, "qpcm", "two_block", "desauto")
    traces = _search(n31k0, "qpcm", "two_block", "traces")
    assert desauto["automorphisms"]["order_int"] == traces["automorphisms"]["order_int"] == 62
    assert desauto["raw"]["desauto_invariant_rows_scope"] == "completed_block_support_weight_classes"
    assert desauto["raw"]["desauto_invariant_metric"] == "block-support"


def test_the_minimal_word_feed_reduces_a_lifted_certificate(surface_48) -> None:
    # The minimal words of the certified Pauli classes are an invariant spanning set on [X|Z] too.
    result = _search(surface_48, "css", "two_block", "desauto")
    feed = result["raw"]["minimal_word_feed"]
    assert feed["applied"] is True and 0 < int(feed["fed_rows"]) < int(feed["certified_rows"])
    assert result["automorphisms"]["order_int"] == 192


def test_low_weight_rows_of_a_two_block_code_follow_the_other_layouts(n31k0) -> None:
    # find_low_weight_codewords tries no certification first on any layout; within a call that does (here through
    # bz_first), [X|Z] rows are certified on their lift and come back as complete Pauli-weight classes.
    from autkit.low_weight.bz_low_weight import bz_first

    plain, _ = autkit.find_low_weight_codewords(n31k0, tb=2, threads=1)
    assert plain.get("bz_first") is None
    with bz_first(True):
        payload, rows = autkit.find_low_weight_codewords(n31k0, tb=2, threads=1)
    assert payload["bz_first"]["certified"] is True and payload["bz_first"]["layout"] == "tripled-lift"
    assert payload["completion_exact"] is True
    assert payload["desauto_invariant_rows_scope"] == "completed_block_support_weight_classes"
    assert payload["weight_counts"] == {"10": 1209, "11": 7192}
    assert rows.shape == (8401, 62)


def test_a_rank_the_enumeration_proves_gives_the_same_group_either_way() -> None:
    # Rank 24, inside the enumeration's reach: certified on the lift with certify on, enumerated with it off.
    rows = np.asarray(repo_code("codetables_qecc/n24k0")["s"], dtype=np.int8)
    on = _search(rows, "qpcm", "qubit_permutation", "traces")
    off = _search(rows, "qpcm", "qubit_permutation", "traces", engine_options={"certify": False})
    assert on["automorphisms"]["order_int"] == off["automorphisms"]["order_int"]
    assert on["raw"]["qubit_permutation_group_complete"] is True
    assert off["raw"]["qubit_permutation_group_complete"] is True


def test_a_css_split_code_on_xz_rows_is_certified(surface_48) -> None:
    # The same code given as one [X|Z] stabilizer matrix (kind="qpcm") takes the lift's CSS-side BZ as well.
    rows = _split_symp(*(np.asarray(m, dtype=np.int8) for m in surface_48))
    _assert_proved(_search(rows, "qpcm", "qubit_permutation", "traces"), "qubit_permutation", 192)


@pytest.mark.parametrize("encoding", ["two_block", "qubit_permutation"])
def test_explicit_bz_runs_on_the_lift(n31k0, encoding: str) -> None:
    # low_weight_method="bz" runs on the lift as the attempt does; its certificate, checked on the lift, proves the
    # group above the enumeration rank.
    result = _search(n31k0, "qpcm", encoding, "traces", low_weight_method="bz")
    _assert_proved(result, encoding, 62)
    proof = result["automorphisms"]["certificate"]["invariant_completeness_proof"]
    assert proof == "brouwer-zimmermann-information-set-bound"


def test_explicit_count_runs_on_the_lift() -> None:
    rows = np.asarray(repo_code("codetables_qecc/n24k0")["s"], dtype=np.int8)
    counted = _search(rows, "qpcm", "two_block", "traces", low_weight_method="count")
    enumerated = _search(rows, "qpcm", "two_block", "traces", engine_options={"certify": False})
    assert counted["raw"]["two_block_group_complete"] is True
    assert counted["automorphisms"]["certificate"]["invariant_completeness_proof"] == "weight-enumerator-count"
    assert counted["automorphisms"]["order_int"] == enumerated["automorphisms"]["order_int"]


def test_explicit_bz_on_xz_rows_returns_complete_pauli_classes(n31k0) -> None:
    payload, rows = autkit.find_low_weight_codewords(n31k0, tb=2, low_weight_method="bz", threads=1)
    assert payload["completion_exact"] is True
    assert payload["desauto_invariant_rows_scope"] == "completed_block_support_weight_classes"
    assert payload["desauto_invariant_completeness_verification"] == "brouwer-zimmermann-information-set-bound"
    assert payload["weight_counts"] == {"10": 1209, "11": 7192}
    assert payload["lw_internal_search_representation"] == "tripled-isometry"
    assert rows.shape == (8401, 62)


def test_an_explicit_count_that_cannot_walk_the_lift_is_refused() -> None:
    # Rank 50: neither the lift nor its dual is walkable, so the explicit count refuses instead of running a sampler.
    rows = np.asarray(repo_code("codetables_qecc/n50k0")["s"], dtype=np.int8)
    with pytest.raises(ValueError, match="cannot walk this code: walked dimension 50 above 48"):
        autkit.find_low_weight_codewords(rows, tb=2, low_weight_method="count", threads=1)


@pytest.mark.parametrize("backend", ["desauto", "traces", "nauty"])
def test_enumerated_block_support_classes_prove_the_two_block_group_on_every_backend(backend: str) -> None:
    # The d=5 rotated surface code has rank 24: enumerated, its Pauli-weight classes are complete, and Desauto takes
    # them as its feed as the lift's classes, above the rank (20) its Hamming-class closure reaches.
    code = rotated_surface(5)
    result = _search((code["hx"], code["hz"]), "css", "two_block", backend, engine_options={"certify": False})
    _assert_proved(result, "two_block", 1024)


@pytest.mark.parametrize("encoding", ["qubit_permutation", "two_block"])
def test_exact_returns_a_restricted_group_proved_whole(encoding: str) -> None:
    # exact=True withholds only an unproved group: the five-qubit code's restricted groups are proved by enumeration.
    result = _search(_five_qubit_code(), "qpcm", encoding, "traces", exact=True)
    assert result["automorphisms"]["certificate"]["scope"] == SCOPE[encoding]
    assert result["automorphisms"]["order_int"] == {"qubit_permutation": 10, "two_block": 20}[encoding]


def test_exact_withholds_an_unproved_restricted_group(n31k0) -> None:
    result = _search(n31k0, "qpcm", "qubit_permutation", "traces", exact=True, engine_options={"certify": False})
    assert result["raw"]["qubit_permutation_group_complete"] is False
    assert result["automorphisms"]["order"] is None and result["automorphisms"]["exact_withheld_order"] is not None


def test_a_hamming_metric_on_xz_rows_is_refused() -> None:
    # [X|Z] rows are searched on their tripled lift, in Pauli weight: a Hamming request was converted silently.
    params = {"weightMetric": "hamming"}
    code = pauli_rows("YII", "IXI", "IIX")
    with pytest.raises(ValueError, match="weightMetric='hamming' isn't supported at tb=2"):
        autkit.find_low_weight_codewords(code, tb=2, low_weight_method="stern", low_weight_params=params)
    for backend in ("desauto", "traces"):
        with pytest.raises(ValueError, match="weightMetric='hamming' isn't supported at tb=2"):
            _search(code, "qpcm", "two_block", backend, low_weight_method="stern", low_weight_params=params)
    # Tripled rows and flat rows keep both metrics.
    payload, _ = autkit.find_low_weight_codewords(
        np.eye(3, dtype=np.int8), low_weight_method="stern", low_weight_params=params
    )
    assert payload["resolved_weight_metric"] == "hamming"
