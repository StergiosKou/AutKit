"""The SL_2 structure check of `benchmarking/_apm_structure.py` against compiled stabilizer chains."""

from __future__ import annotations

import numpy as np
import pytest

from autkit.logical.group import LogicalGroup
from benchmarking._apm_structure import factorization, fold_group_structure, poly_text, sl2_order


def _multiplication(poly: int, m: int) -> np.ndarray:
    """Multiplication by `poly` on `F2[x]/(x^m - 1)` in the basis `x^0..x^(m-1)` (row `j` is `x^j poly`)."""
    out = np.zeros((m, m), dtype=np.uint8)
    for j in range(m):
        for i in range(m):
            if (poly >> i) & 1:
                out[j, (i + j) % m] ^= 1
    return out


def _model(m: int, uppers: list[int], lowers: list[int]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Logical actions on one free module `R = F2[x]/(x^m - 1)`: a translation, a ZX reflection and fold gates.

    The translation is `diag(S, S)` with `S` the cyclic shift, the reflection
    `[[0, J], [J, 0]]` with `J` the reversal, and the fold gates
    `[[I, b(S) J], [0, I]]` and `[[I, 0], [J c(S), I]]` (symmetric blocks:
    circulants are persymmetric).
    """
    shift = _multiplication(0b10, m)
    flip = np.eye(m, dtype=np.uint8)[::-1]
    zero, one = np.zeros((m, m), dtype=np.uint8), np.eye(m, dtype=np.uint8)
    translation = np.block([[shift, zero], [zero, shift]])
    reflection = np.block([[zero, flip], [flip, zero]])
    folds = [np.block([[one, (_multiplication(b, m) @ flip) % 2], [zero, one]]) for b in uppers]
    folds += [np.block([[one, zero], [(flip @ _multiplication(c, m)) % 2, one]]) for c in lowers]
    return translation, reflection, [f.astype(np.uint8) for f in folds]


@pytest.mark.parametrize(
    ("m", "uppers", "lowers", "verified"),
    [
        (4, [0b1, 0b10], [0b1], True),
        (5, [0b1], [0b1], True),
        (6, [0b1, 0b10], [0b11], True),
        (6, [0b1], [0b1], False),
        (6, [0b101], [0b101], False),
    ],
)
def test_structure_order_is_the_compiled_order(m: int, uppers: list[int], lowers: list[int], verified: bool) -> None:
    """When the spans reach the ring the order is |SL_2(R)|, which the stabilizer chain confirms; else it is smaller."""
    translation, reflection, folds = _model(m, uppers, lowers)
    found = fold_group_structure(translation, reflection, [translation, reflection], folds)
    compiled = LogicalGroup(np.array([translation, reflection, *folds]), k=m)
    assert found["minimal_polynomial"] == poly_text((1 << m) | 1)
    assert found["verified"] is verified
    if verified:
        assert found["order"] == compiled.order == sl2_order((1 << m) | 1)
    else:
        assert compiled.order < sl2_order((1 << m) | 1)
    # Every element other than the identity moves at least r_min dimensions.
    elements = compiled.elements(limit=200_000)
    identity = np.eye(2 * m, dtype=np.uint8)
    from autkit._linalg.gf2_rref import gf2_rank

    least = min(gf2_rank(g ^ identity) for g in elements if not np.array_equal(g, identity))
    assert found["r_min"] <= least


def test_sl2_orders_and_factorizations() -> None:
    assert factorization((1 << 6) | 1) == [(0b11, 2), (0b111, 2)]
    assert sl2_order(0b11) == 6 and sl2_order((1 << 4) | 1) == 3072 and sl2_order((1 << 5) | 1) == 6 * 4080
    # The [[1104,556]] ring F2[Z_46]: x^46 - 1 = (x + 1)^2 (x^11 + ...)^2 (x^11 + ...)^2.
    assert sl2_order((1 << 46) | 1) == 261336733180170990384480038338984874606592
