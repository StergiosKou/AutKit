"""Certified binary code isomorphism and direct-sum component detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import _qgpu, direct_sum
from _test_paths import ROOT

import autkit
from autkit._finder import leon as leon_helpers
from autkit._finder.leon import run_leon_code_isomorphism
from autkit.advanced import code_components
from autkit.automorphism import code_isomorphism_search as code_iso
from autkit.automorphism.binary_code_helpers import enumerate_binary_codewords
from autkit.bindings import _transport as transport_helpers

DESAUTO = ROOT / "third_party" / "leon" / "desauto"
requires_desauto = pytest.mark.skipif(
    not (DESAUTO.exists() and transport_helpers._InvocationOwnership.tracking_available()),
    reason="safe bounded desauto transport unavailable",
)


def _asymmetric_equivalent_pair() -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    left = np.asarray([[0, 1, 1, 0, 1], [1, 1, 1, 0, 0], [0, 1, 0, 1, 0]], dtype=np.int8)
    right_to_left = [4, 2, 1, 0, 3]
    return left, left[:, right_to_left], right_to_left, [3, 2, 1, 4, 0]


# --- certified binary code isomorphism ----------------------------------------------------------------


@pytest.mark.parametrize("representation", ("int8", "bool", "list", "csr"))
def test_validate_code_isomorphism_preserves_direction_across_representations(representation: str) -> None:
    left, right, right_to_left, left_to_right = _asymmetric_equivalent_pair()
    left = np.vstack([left, left[0], np.zeros(5, dtype=np.int8)])
    right = np.vstack([right, right[0], np.zeros(5, dtype=np.int8)])
    if representation == "bool":
        left, right = left.astype(bool), right.astype(bool)
    elif representation == "list":
        left, right = left.tolist(), right.tolist()
    elif representation == "csr":
        sparse = pytest.importorskip("scipy.sparse")
        left, right = sparse.csr_matrix(left), sparse.csr_matrix(right)
    assert autkit.validate_code_isomorphism(left, right, right_to_left) is True
    assert autkit.validate_code_isomorphism(left, right, left_to_right) is False


@pytest.mark.parametrize(
    ("call", "error"),
    [
        *[
            (
                lambda value=value, side=side: autkit.find_code_isomorphism(
                    *([[[value, 0]], [[1, 0]]][:: 1 - 2 * side])
                ),
                ValueError,
            )
            for value in (1.5, 2, np.nan, "1")
            for side in (0, 1)
        ],
        (lambda: autkit.validate_code_isomorphism([[2, 0]], [[1, 0]], [0, 1]), ValueError),
        *[
            (lambda p=p: autkit.validate_code_isomorphism(np.eye(5, dtype=np.int8), np.eye(5, dtype=np.int8), p), err)
            for p, err in (
                ([0, 1], ValueError),
                ([0, 1, 2, 3, 3], ValueError),
                ([0, 1, 2, 3, 5], ValueError),
                ([0, 1, 2, 3, -1], ValueError),
                ([0, 1, 2, 3, 4.0], TypeError),
                ([0, 1, 2, 3, True], TypeError),
            )
        ],
        *[
            (
                lambda kw=kw: autkit.find_code_isomorphism(
                    np.eye(2, dtype=np.int8), np.eye(2, dtype=np.int8)[:, ::-1], **kw
                ),
                err,
            )
            for kw, err in (
                ({"max_enumeration_rank": True}, TypeError),
                ({"max_enumeration_rank": -1}, ValueError),
                ({"max_invariant_bytes": 1.5}, TypeError),
                ({"max_invariant_bytes": -1}, ValueError),
                ({"timeout_sec": "1"}, TypeError),
                ({"timeout_sec": float("nan")}, ValueError),
                ({"timeout_sec": float("inf")}, ValueError),
            )
        ],
    ],
)
def test_code_isomorphism_inputs_are_strict(call, error) -> None:
    with pytest.raises(error):
        call()


@pytest.mark.parametrize(("cols", "rows_left", "rows_right"), [(0, 0, 0), (1, 0, 3), (5, 2, 4)])
def test_find_code_isomorphism_certifies_rank_zero_with_redundant_rows(cols, rows_left, rows_right, tmp_path) -> None:
    payload = autkit.find_code_isomorphism(
        np.zeros((rows_left, cols), dtype=np.int8), np.zeros((rows_right, cols), dtype=np.int8)
    )
    assert (payload["status"], payload["outcome"], payload["method"]) == ("ok", "isomorphic", "analytic-zero-code")
    assert payload["permutation_right_to_left"] == list(range(cols))
    assert payload["mapping_verified"] is True and payload["positive_result_certified"] is True
    zero = run_leon_code_isomorphism(
        np.zeros((0, cols), dtype=np.int8),
        np.zeros((3, cols), dtype=np.int8),
        np.zeros((1, cols), dtype=np.int8),
        np.zeros((2, cols), dtype=np.int8),
        desauto_path="must-not-be-resolved",
        tmp_dir=str(tmp_path),
    )
    assert zero["method"] == "analytic-zero-code-isomorphism" and zero["mapping_verified"] is True
    with pytest.raises(ValueError, match="rank-zero codes require"):
        run_leon_code_isomorphism(
            np.zeros((2, 3), dtype=np.int8),
            np.zeros((0, 3), dtype=np.int8),
            np.asarray([[1, 0, 0]], dtype=np.int8),
            np.zeros((1, 3), dtype=np.int8),
            desauto_path="must-not-be-resolved",
            tmp_dir=str(tmp_path),
        )


def test_find_code_isomorphism_certifies_full_space_and_cheap_mismatches() -> None:
    full = np.eye(4, dtype=np.int8)
    positive = autkit.find_code_isomorphism(full, np.vstack([full[[2, 0, 3, 1]], full[0] ^ full[1]]))
    assert (positive["method"], positive["isomorphic"], positive["mapping_verified"]) == (
        "analytic-full-space",
        True,
        True,
    )
    for left, right, method in (
        (np.zeros((0, 3), np.int8), np.zeros((0, 4), np.int8), "analytic-width-mismatch"),
        (np.zeros((0, 4), np.int8), full[:1], "analytic-rank-mismatch"),
        (
            np.eye(2, 4, dtype=np.int8),
            np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], np.int8),
            "analytic-weight-enumerator-mismatch",
        ),
    ):
        payload = autkit.find_code_isomorphism(left, right)
        assert (payload["method"], payload["isomorphic"], payload["negative_result_certified"]) == (method, False, True)


@requires_desauto
def test_find_code_isomorphism_leon_certifies_positive_and_negative_results(tmp_path: Path) -> None:
    left, right, planted, _ = _asymmetric_equivalent_pair()
    payload = autkit.find_code_isomorphism(left, right, desauto_path=str(DESAUTO), tmp_dir=str(tmp_path))
    assert (payload["outcome"], payload["method"], payload["mapping_verified"]) == (
        "isomorphic",
        "leon-code-isomorphism",
        True,
    )
    assert payload["certificate"]["invariant_rows_scope"] == "complete-binary-rowspace"
    assert autkit.validate_code_isomorphism(left, right, payload["permutation_right_to_left"])
    permutation = np.asarray(payload["permutation_right_to_left"])
    assert np.array_equal(np.asarray(payload["permutation_left_to_right"])[permutation], np.arange(5))

    capped = autkit.find_code_isomorphism(
        left, right, max_invariant_bytes=0, desauto_path=str(DESAUTO), tmp_dir=str(tmp_path)
    )
    assert capped["outcome"] == "isomorphic" and capped["weight_enumerator_checked"] is False
    assert "max_invariant_bytes=0" in capped["weight_enumerator_skip_reason"]
    # Above the enumeration byte cap the complete lightest classes (streamed) are the feed.
    assert capped["certificate"]["invariant_rows_scope"] == "complete-lightest-classes"

    # Same weight enumerator, non-isomorphic: only Leon can certify the negative.
    same_enumerator = (
        np.asarray([[1, 0, 0, 0, 0, 1], [0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0]], dtype=np.int8),
        np.asarray([[1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 1, 1, 1]], dtype=np.int8),
    )
    negative = autkit.find_code_isomorphism(*same_enumerator, desauto_path=str(DESAUTO), tmp_dir=str(tmp_path))
    assert negative["weight_enumerator_checked"] is True
    assert (negative["outcome"], negative["negative_result_certified"]) == ("non-isomorphic", True)

    # The direct Leon runner reduces redundant rows first.
    vectors = enumerate_binary_codewords(left)
    direct = run_leon_code_isomorphism(
        np.vstack([left, left[0], np.zeros(5, dtype=np.int8)]),
        np.vstack([right, right[0], np.zeros(5, dtype=np.int8)]),
        vectors,
        vectors[:, planted],
        desauto_path=str(DESAUTO),
        tmp_dir=str(tmp_path),
    )
    assert direct["isomorphic"] is True and direct["rank_left"] == direct["rank_right"] == 3
    assert direct["mapping_verified"] is True

    # A base overflow climbs the -mb ladder (the repetition code's group S_16 needs a base of 15).
    repetition, zero = np.ones((1, 16), dtype=np.int8), np.zeros((1, 16), dtype=np.int8)
    climbed = run_leon_code_isomorphism(
        repetition,
        repetition[:, ::-1],
        zero,
        zero,
        desauto_base_size=4,
        desauto_path=str(DESAUTO),
        tmp_dir=str(tmp_path),
    )
    assert climbed["isomorphic"] is True and climbed["desauto_base_size"] == 17


def test_find_code_isomorphism_preflights_large_rank_before_enumeration(monkeypatch) -> None:
    left = np.pad(np.eye(64, dtype=np.int8), ((0, 0), (0, 1)))
    permutation = np.r_[64, np.arange(1, 64), 0]
    captured: dict[str, np.ndarray] = {}

    def fake_leon(_left, _right, vectors_left, vectors_right, **_kwargs):
        captured["shapes"] = (np.asarray(vectors_left).shape, np.asarray(vectors_right).shape)
        return {"status": "ok", "isomorphic": True, "permutation_right_to_left": permutation.tolist()}

    monkeypatch.setattr(code_iso, "enumerate_binary_codewords", lambda _b: pytest.fail("enumerated past the preflight"))
    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", fake_leon)
    payload = autkit.find_code_isomorphism(left, left[:, permutation], max_enumeration_rank=64, max_invariant_bytes=1)
    assert payload["outcome"] == "isomorphic" and payload["mapping_verified"] is True
    assert payload["weight_enumerator_checked"] is False
    assert captured["shapes"] == ((1, 65), (1, 65))


def test_find_code_isomorphism_never_certifies_without_a_backend_verdict(monkeypatch) -> None:
    left, right, _, _ = _asymmetric_equivalent_pair()

    def unavailable(*_args, **_kwargs):
        raise FileNotFoundError("desauto missing")

    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", unavailable)
    payload = autkit.find_code_isomorphism(left, right)
    assert (payload["status"], payload["outcome"], payload["isomorphic"]) == ("inconclusive", "inconclusive", None)
    assert payload["search_complete"] is False and "desauto missing" in payload["reason"]
    with pytest.raises(FileNotFoundError, match="desauto missing"):
        autkit.find_code_isomorphism(left, right, desauto_path="asserted-desauto")
    monkeypatch.setattr(
        leon_helpers, "run_leon_code_isomorphism", lambda *_a, **_k: {"status": "inconclusive", "isomorphic": None}
    )
    payload = autkit.find_code_isomorphism(left, right)
    assert (payload["outcome"], payload["isomorphic"], payload["negative_result_certified"]) == (
        "inconclusive",
        None,
        False,
    )


# --- native qubit-permutation lane ----------------------------------------------------------------------


# --- direct-sum components --------------------------------------------------------------------------

A = np.array([[1, 0, 1, 1], [0, 1, 1, 1]], dtype=np.int8)
B = A[:, [0, 2, 1, 3]]


def test_components_depend_on_rowspace_families_and_physical_positions() -> None:
    matrix = direct_sum(A, B, np.zeros((0, 1), dtype=np.int8))
    mixed = matrix.copy()
    mixed[0] ^= mixed[-1]
    mixed = np.vstack((mixed, mixed, np.zeros(9, dtype=np.int8)))
    original = mixed.copy()
    expected = ((0, 1, 2, 3), (4, 5, 6, 7), (8,))
    assert code_components(mixed) == expected
    np.testing.assert_array_equal(mixed, original)
    permutation = np.array([8, 3, 5, 0, 6, 2, 4, 1, 7])
    relabeled = tuple(sorted(tuple(np.flatnonzero(np.isin(permutation, part))) for part in expected))
    assert code_components(mixed[:, permutation]) == relabeled
    # CSS families are preserved separately instead of reducing their stack.
    hx, hz = np.array([[1, 1, 1, 1]], dtype=np.int8), np.array([[1, 1, 0, 0]], dtype=np.int8)
    assert code_components(hx, hz) == ((0, 1, 2, 3),)
    assert code_components(np.vstack((hx, hz))) == ((0, 1), (2, 3))
    # Physical positions are joined across paired and tripled blocks.
    x = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.int8)
    z = np.array([[0, 0, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    for block_matrix, tb in ((np.hstack((x, z)), 2), (np.hstack((x, z, x ^ z)), 3)):
        block_matrix[0] ^= block_matrix[1]
        assert code_components(block_matrix, tb=tb) == ((0, 1), (2, 3))
    # Universal spaces keep singleton factors.
    for rank in (0, 4):
        assert code_components(np.eye(4, dtype=np.int8)[:rank]) == ((0,), (1,), (2,), (3,))
        assert code_components(np.zeros((rank, 0), dtype=np.int8)) == ()


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        *[((A,), {"tb": tb}, None) for tb in (True, 0, 1.5, "2", 3)],
        ((A, np.zeros((0, 5), dtype=np.int8)), {}, "same width"),
        ((np.array([[2, 0]], dtype=np.int8),), {}, "binary"),
        (([1, 0],), {}, "2D"),
    ],
)
def test_code_components_rejects_invalid_inputs(args, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        code_components(*args, **kwargs)


def test_complete_lightest_classes_feed_codes_above_the_enumeration_rank() -> None:
    sx = _qgpu("56_8_7")[0]  # rank 24
    perm = np.random.default_rng(1).permutation(sx.shape[1])
    result = autkit.find_code_isomorphism(sx, sx[:, perm])
    assert (
        result["outcome"] == "isomorphic"
        and result["certificate"]["invariant_rows_scope"] == "complete-lightest-classes"
    )
