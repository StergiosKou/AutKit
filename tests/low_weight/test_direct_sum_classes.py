"""find_low_weight_codewords on a direct sum returns the whole code's classes, formed exactly from its components."""

from __future__ import annotations

import numpy as np
import pytest

import autkit

# Generator rows: the [7,4] Hamming code (weights 3, 4, 7; its weight-3 words span it) and repetition codes.
HAMMING = np.array([np.roll([1, 1, 0, 1, 0, 0, 0], shift) for shift in range(4)], dtype=np.int8)


def _rep(n: int) -> np.ndarray:
    return np.ones((1, n), dtype=np.int8)


def test_component_sums_report_the_rank_reached_by_a_capped_search() -> None:
    from autkit._linalg.gf2_rref import gf2_rank

    # Each component has one weight-2 word. Its other independent generator has weight 4.
    part = np.array([[1, 1, 0, 0, 0], [0, 1, 1, 1, 1]], dtype=np.int8)
    code = block_diag(part, part)
    result, rows = autkit.find_low_weight_codewords(
        code,
        decompose=True,
        low_weight_method="stern",
        low_weight_params={"weightCeiling": 2},
        max_exhaustive_rows=0,
        threads=1,
        trials=10,
    )
    assert result["direct_sum"]["route"] == "component-sums"
    assert result["rows_basis"] == 4
    assert result["rank_support_span_rank"] == result["lowest_class_span_rank"] == gf2_rank(rows) == 2
    assert result["completion_spans_input_rank"] is False
    assert result["rank_frontier_weight"] == 0


def test_a_mixed_class_does_not_raise_the_rank_of_its_summands() -> None:
    result, _ = autkit.find_low_weight_codewords(block_diag(_rep(2), _rep(2), _rep(6)), decompose=True, threads=1)
    assert result["retained_weight_classes"] == [2, 4, 6]
    assert result["rank_supporting_weight_classes"] == [2, 6]
    assert result["lowest_class_span_rank"] == 2
    assert result["rank_support_span_rank"] == 3


def block_diag(*blocks: np.ndarray) -> np.ndarray:
    """The direct sum of the blocks (NumPy alone: the development environment has no SciPy)."""
    total = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)), dtype=np.int8)
    row = column = 0
    for block in blocks:
        total[row : row + block.shape[0], column : column + block.shape[1]] = block
        row, column = row + block.shape[0], column + block.shape[1]
    return total


CODES = {
    "hamming+rep3": lambda: block_diag(HAMMING, _rep(3)),
    # The whole frontier is 4: Hamming's classes up to 4 lie past its own frontier of 3.
    "hamming+rep4": lambda: block_diag(HAMMING, _rep(4)),
    # Three components: the sum of the two weight-2 words lands on the whole frontier, 4.
    "rep2+rep2+rep4": lambda: block_diag(_rep(2), _rep(2), _rep(4)),
    "hamming+rep2+rep4": lambda: block_diag(HAMMING, _rep(2), _rep(4)),
}


def _rows(rows: np.ndarray) -> set[bytes]:
    return {bytes(np.asarray(row, dtype=np.uint8)) for row in rows}


@pytest.mark.parametrize("class_count", [0, 1])
@pytest.mark.parametrize("name", list(CODES))
def test_the_decomposed_classes_equal_the_whole_code_search(name: str, class_count: int) -> None:
    code = np.asarray(CODES[name](), dtype=np.uint8)
    split, split_rows = autkit.find_low_weight_codewords(code, low_weight_class_count=class_count, threads=1)
    whole, whole_rows = autkit.find_low_weight_codewords(
        code, low_weight_class_count=class_count, threads=1, decompose=False
    )
    assert split["direct_sum"]["applied"] is True and split["direct_sum"]["route"] == "component-sums"
    assert _rows(split_rows) == _rows(whole_rows)
    assert split["weight_counts"] == whole["weight_counts"]


@pytest.mark.parametrize(
    ("name", "counts"),
    [
        ("hamming+rep4", {"3": 7, "4": 8}),  # Hamming's weight-4 class, searched past its own frontier
        ("rep2+rep2+rep4", {"2": 2, "4": 2}),  # the rep4 word and the sum of the two weight-2 words
    ],
)
def test_the_classes_reach_the_whole_code_frontier(name: str, counts: dict[str, int]) -> None:
    payload, _rows_out = autkit.find_low_weight_codewords(np.asarray(CODES[name](), dtype=np.uint8), threads=1)
    assert payload["weight_counts"] == counts
