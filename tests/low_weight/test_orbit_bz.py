"""BZ with images of its information sets under known code automorphisms."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from autkit._linalg.gf2_rref import gf2_rref_basis
from autkit.low_weight.bz_low_weight import run_bz_low_weight, verify_bz_certificate
from autkit.low_weight.weight_count import weight_distribution


def _quadratic_residue_code(n: int) -> tuple[np.ndarray, list[int]]:
    """A cyclic code spanned by the shifts of the quadratic-residue idempotent, and the shift."""
    residues = sorted({(i * i) % n for i in range(1, n)})
    word = np.zeros(n, dtype=np.int8)
    word[residues] = 1
    rows = np.asarray([np.roll(word, s) for s in range(n)], dtype=np.int8)
    return rows, [(j + 1) % n for j in range(n)]


def _check(rows_matrix: np.ndarray, payload: dict, rows: object) -> None:
    basis = np.asarray(gf2_rref_basis(rows_matrix)[0], dtype=np.int8)
    ok, reason = verify_bz_certificate(
        basis, payload["bz_certificate"], rows, rows.hamming_weights(), defining_rows=rows_matrix
    )
    assert ok, reason


@pytest.mark.parametrize("n", [47, 71, 79])
def test_images_reach_the_same_classes_with_fewer_combinations(n: int) -> None:
    code, shift = _quadratic_residue_code(n)
    plain, plain_rows = run_bz_low_weight(code, threads=2)
    reduced, reduced_rows = run_bz_low_weight(code, threads=2, image_generators=[shift])
    assert plain["bz_certified"] is reduced["bz_certified"] is True
    assert reduced["bz_certificate"]["image_sets"]
    assert reduced["bz_combinations"] < plain["bz_combinations"]
    assert plain_rows.words.tobytes() == reduced_rows.words.tobytes()
    _check(code, reduced, reduced_rows)
    if n == 47:
        # The classes are every codeword of their weights: the exact distribution says so.
        distribution = weight_distribution(code).distribution
        assert distribution is not None
        for weight, count in reduced["weight_counts"].items():
            assert distribution.counts[int(weight)] == count


@pytest.mark.parametrize("seed", range(6))
def test_images_match_plain_bz_and_enumeration_on_symmetric_codes(seed: int) -> None:
    # Three copies of a random [m, k0] code: block permutations are automorphisms.
    rng = np.random.default_rng(seed)
    m = int(rng.integers(5, 9))
    k0 = int(rng.integers(2, 6))
    block = rng.integers(0, 2, (k0, m), dtype=np.int8)
    code = np.kron(np.eye(3, dtype=np.int8), block)
    cycle = [((j // m + 1) % 3) * m + j % m for j in range(3 * m)]
    swap = [((1 - j // m) % 2 if j // m < 2 else 2) * m + j % m for j in range(3 * m)]
    plain, plain_rows = run_bz_low_weight(code, threads=1)
    reduced, reduced_rows = run_bz_low_weight(code, threads=3, image_generators=[cycle, swap])
    assert plain["bz_certified"] is reduced["bz_certified"] is True
    assert plain_rows.words.tobytes() == reduced_rows.words.tobytes()
    _check(code, reduced, reduced_rows)
    words = weight_distribution(code, allow_dual=False, collect_weight=3 * m, max_collect_rows=1 << 20)
    assert words.rows is not None
    heaviest = int(reduced_rows.hamming_weights().max())
    weights = words.rows.hamming_weights()
    expected = {row.tobytes() for row in words.rows.words[weights <= heaviest]}
    assert {row.tobytes() for row in reduced_rows.words} == expected


def test_images_are_deterministic_across_threads() -> None:
    code, shift = _quadratic_residue_code(71)
    outcomes = {
        (
            run[0]["bz_combinations"],
            str(run[0]["bz_certificate"].get("image_sets")),
            run[1].words.tobytes(),
        )
        for run in (run_bz_low_weight(code, threads=t, image_generators=[shift]) for t in (1, 2, 4))
    }
    assert len(outcomes) == 1


def test_the_verifier_rejects_a_tampered_image_certificate() -> None:
    code, shift = _quadratic_residue_code(47)
    payload, rows = run_bz_low_weight(code, threads=1, image_generators=[shift])
    basis = np.asarray(gf2_rref_basis(code)[0], dtype=np.int8)
    weights = rows.hamming_weights()
    certificate = payload["bz_certificate"]
    assert verify_bz_certificate(basis, certificate, rows, weights)[0]
    swapped = copy.deepcopy(certificate)
    element = list(range(47))
    element[0], element[1] = 1, 0  # a transposition: not an automorphism of the code
    swapped["image_elements"] = [element]
    assert verify_bz_certificate(basis, swapped, rows, weights) == (
        False,
        "BZ certificate has an image element that is not a code automorphism",
    )
    early = copy.deepcopy(certificate)
    early["image_sets"][0]["after"] = 0  # an image before its base set
    assert verify_bz_certificate(basis, early, rows, weights)[0] is False
    dropped = rows[1:]
    assert verify_bz_certificate(basis, certificate, dropped, dropped.hamming_weights())[0] is False


def test_image_generators_must_be_code_automorphisms() -> None:
    code, _shift = _quadratic_residue_code(47)
    element = list(range(47))
    element[0], element[1] = 1, 0
    with pytest.raises(ValueError, match="automorphisms"):
        run_bz_low_weight(code, image_generators=[element])


@pytest.mark.parametrize("images", [[[1.9, 0.9]], [[True, False]]], ids=["floats", "bools"])
def test_image_generators_are_validated_as_given(images: list) -> None:
    with pytest.raises(TypeError):
        run_bz_low_weight(np.array([[1, 1]], dtype=np.int8), image_generators=images)
