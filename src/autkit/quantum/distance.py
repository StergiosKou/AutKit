"""Exact Hamming distances from memory-bounded rowspace enumeration."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from .._linalg.gf2_rref import gf2_rref_rows
from ..automorphism.binary_code_helpers import (
    _positive_index,
    exact_enumeration_memory_budget_bytes,
    stream_binary_codeword_weight_histograms,
)
from ..low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK
from ..matrix_io import _resolve_code_matrix, _validate_binary_matrix_input
from ..runtime.deadline import run_bounded

if TYPE_CHECKING:
    from ..types import BinaryCodeInput


def _weight_counts(basis: np.ndarray, *, max_rank: int, memory_budget_mb: int) -> np.ndarray:
    """Hamming weight counts of the span of an independent `basis` (zero word included), indexed by weight."""
    rank, cols = (int(value) for value in basis.shape)
    if rank > max_rank:
        raise ValueError(f"exact distance enumeration needs rank <= max_rank={max_rank}; got rank {rank}")
    counts = np.zeros(cols + 1, dtype=np.int64)
    if rank == 0:
        counts[0] = 1
        return counts
    histogram = stream_binary_codeword_weight_histograms(
        basis,
        max_bytes=exact_enumeration_memory_budget_bytes(memory_budget_mb),
        max_states=1 << rank,
    )
    for weight, count in cast(dict[str, int], histogram["weight_counts"]).items():
        counts[int(weight)] = int(count)
    return counts


def code_distance(
    generators: BinaryCodeInput,
    stabilizers: BinaryCodeInput | None = None,
    *,
    max_rank: int = EXHAUSTIVE_MAX_RANK,
    memory_budget_mb: int = 0,
    timeout_sec: float | None = None,
) -> int | None:
    """Find the minimum Hamming weight in `span(generators, stabilizers)` outside `span(stabilizers)`.

    Pass `stabilizers=None` for a classical code's minimum distance, or `(LX, HX)` / `(LZ, HZ)`
    for CSS X/Z logical distances.

    Args:
        generators: Binary generator or logical-operator matrix (or corpus input).
        stabilizers: Same-width stabilizer rows quotiented out (`None` quotients nothing).
        max_rank: Maximum joint rank to enumerate (`2**rank` states).
        memory_budget_mb: Working memory budget in MiB (`0` derives from available memory).
        timeout_sec: Enumeration deadline in seconds (`None` or `0` is unbounded).

    Returns:
        Minimum nonzero weight outside `span(stabilizers)`, `0` if trivial, or `None` on timeout.

    Raises:
        ValueError: Matrix widths differ or rank/memory limits are exceeded.
    """
    rank_limit = _positive_index(max_rank, name="max_rank")
    generator_rows = _validate_binary_matrix_input(_resolve_code_matrix(generators))
    width = int(generator_rows.shape[1])
    stabilizer_rows = (
        np.zeros((0, width), dtype=np.int8)
        if stabilizers is None
        else _validate_binary_matrix_input(_resolve_code_matrix(stabilizers))
    )
    if int(stabilizer_rows.shape[1]) != width:
        raise ValueError("generators and stabilizers must have the same column count")

    def run() -> int | None:
        stabilizer_basis = gf2_rref_rows(stabilizer_rows)
        joint_basis = gf2_rref_rows(np.vstack([stabilizer_basis, generator_rows]))
        if int(joint_basis.shape[0]) == int(stabilizer_basis.shape[0]):
            return 0
        joint = _weight_counts(joint_basis, max_rank=rank_limit, memory_budget_mb=memory_budget_mb)
        inside = _weight_counts(stabilizer_basis, max_rank=rank_limit, memory_budget_mb=memory_budget_mb)
        return int(np.flatnonzero(joint > inside)[0])

    return run_bounded(timeout_sec, run, lambda _message: None)


__all__ = ["code_distance"]
