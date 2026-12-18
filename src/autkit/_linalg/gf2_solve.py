"""Reusable canonical solve plans for dense row systems over GF(2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import ModuleType
from typing import cast

import numpy as np

from ..runtime.deadline import DeadlinePoll, remaining_sec
from .gf2_factor import GF2RowSpace, _as_binary_matrix, _as_binary_vector, _factor_source_rows, _validate_batch_rows
from .gf2_matmul import _gf2_native_module
from .packing import DEFAULT_BATCH_ROWS, pack_rows


def _reduce_native() -> ModuleType | None:
    """The native extension when it has the packed basis reduction, else `None`."""
    module = _gf2_native_module()
    return module if module is not None and hasattr(module, "_gf2_reduce_by_basis_u64") else None


@dataclass(frozen=True, slots=True, eq=False)
class GF2SolvePlan:
    """Factor source rows once and solve canonical coefficients in batches.

    A rank-deficient source has many possible coefficient vectors. Source rows
    are scanned in input order, dependent rows are free variables fixed to
    zero, and returned
    tuples therefore use only the first greedily independent source indices.
    Packed target/coefficient scratch is limited to `max_batch_rows` rows.
    """

    _source_rows: np.ndarray = field(repr=False)
    independent_source_indices: tuple[int, ...]
    row_space: GF2RowSpace = field(repr=False)
    max_batch_rows: int = field(repr=False)
    _packed_basis: np.ndarray = field(repr=False)
    _packed_augmented: np.ndarray = field(repr=False)
    _pivots: np.ndarray = field(repr=False)

    def __init__(self, source_rows: np.ndarray, *, max_batch_rows: int = DEFAULT_BATCH_ROWS) -> None:
        limit = _validate_batch_rows(max_batch_rows)
        factor = _factor_source_rows(source_rows, track_transform=True)
        object.__setattr__(self, "_source_rows", factor.source_rows)
        object.__setattr__(self, "independent_source_indices", factor.independent_source_indices)
        object.__setattr__(self, "row_space", GF2RowSpace._from_factor(factor, max_batch_rows=limit))
        object.__setattr__(self, "max_batch_rows", limit)
        # Source factorisations are frozen without a deadline: one contiguous array.
        packed_basis = cast(np.ndarray, factor.packed_basis_storage.array)
        object.__setattr__(self, "_packed_basis", packed_basis)
        # Each basis row carries its transform row, so one reduction yields the coefficients.
        transform = cast(np.ndarray, factor.packed_transform)
        augmented = np.ascontiguousarray(np.hstack([packed_basis, transform]), dtype="<u8")
        augmented.flags.writeable = False
        object.__setattr__(self, "_packed_augmented", augmented)
        pivots = np.ascontiguousarray(np.asarray(self.row_space.pivots, dtype=np.int64))
        pivots.flags.writeable = False
        object.__setattr__(self, "_pivots", pivots)

    @property
    def rank(self) -> int:
        """Rank of the factored source-row matrix."""
        return self.row_space.rank

    @property
    def source_rows(self) -> np.ndarray:
        """Return a detached read-only snapshot of the canonical source rows."""
        payload = self._source_rows.tobytes(order="C")
        return np.frombuffer(payload, dtype=self._source_rows.dtype).reshape(self._source_rows.shape)

    @property
    def source_row_count(self) -> int:
        """Number of source rows retained by this solve plan."""
        return int(self._source_rows.shape[0])

    @property
    def column_count(self) -> int:
        """Width of every source and target row."""
        return int(self._source_rows.shape[1])

    def solve_one(self, target: np.ndarray) -> tuple[int, ...] | None:
        """Return the canonical source-row tuple for one target, if it exists."""
        width = self.column_count
        dense = _as_binary_vector(target, width=width, name="target")
        return self._solve_dense_many_validated(dense.reshape(1, width))[0]

    def solve_many(self, targets: np.ndarray) -> list[tuple[int, ...] | None]:
        """Solve many targets while reusing this plan's single factorisation."""
        dense = _as_binary_matrix(targets, name="targets", copy=False)
        width = self.column_count
        if int(dense.shape[1]) != width:
            raise ValueError(f"targets column count {dense.shape[1]} != source column count {width}")
        return self._solve_dense_many_validated(dense)

    def _solve_dense_many_validated(self, dense: np.ndarray) -> list[tuple[int, ...] | None]:
        """Solve a shape-checked owned/view batch without repeating validation."""
        member, offsets, indices = self._solve_indices_validated(dense)
        bounds = offsets.tolist()
        flat = indices.tolist()
        return [
            tuple(flat[bounds[t] : bounds[t + 1]]) if is_member else None for t, is_member in enumerate(member.tolist())
        ]

    def _solve_indices_validated(self, dense: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        members: list[np.ndarray] = []
        rows: list[np.ndarray] = []
        positions: list[np.ndarray] = []
        for start in range(0, int(dense.shape[0]), self.max_batch_rows):
            remaining_sec()
            stop = min(start + self.max_batch_rows, int(dense.shape[0]))
            member, coefficient_bits = self._solve_batch(dense[start:stop])
            batch_rows, batch_positions = np.nonzero(coefficient_bits)
            members.append(member)
            rows.append(batch_rows + start)
            positions.append(batch_positions)
        member = np.concatenate(members) if members else np.zeros(0, dtype=bool)
        row_ids = np.concatenate(rows) if rows else np.zeros(0, dtype=np.intp)
        independent = np.asarray(self.independent_source_indices, dtype=np.int64)
        indices = independent[np.concatenate(positions)] if positions else np.zeros(0, dtype=np.int64)
        offsets = np.zeros(int(dense.shape[0]) + 1, dtype=np.int64)
        np.cumsum(np.bincount(row_ids, minlength=int(dense.shape[0])), out=offsets[1:])
        return member, offsets, indices

    def _solve_batch(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Membership and coefficient bits (zero for a non-member) of one batch."""
        remaining_sec()
        rank = self.rank
        target_count = int(targets.shape[0])
        words = int(self._packed_basis.shape[1])
        coefficient_words = (rank + 63) // 64
        work = np.zeros((target_count, words + coefficient_words), dtype="<u8")
        work[:, :words] = pack_rows(targets)
        native = _reduce_native()
        if native is not None:
            native._gf2_reduce_by_basis_u64(work, self._packed_augmented, self._pivots)
        else:
            poll = DeadlinePoll()
            for basis_index, pivot in enumerate(self.row_space.pivots):
                if poll.deadline and (basis_index & 15) == 0:
                    poll.check()
                hits = (work[:, pivot >> 6] & np.uint64(1 << (pivot & 63))) != 0
                if bool(np.any(hits)):
                    work[hits] ^= self._packed_augmented[basis_index]
        members = ~np.any(work[:, :words] != 0, axis=1)
        coefficients = np.ascontiguousarray(work[:, words:])
        coefficients[~members] = 0
        coefficient_bits = np.unpackbits(
            coefficients.view(np.uint8).reshape(target_count, coefficient_words * 8),
            axis=1,
            count=rank,
            bitorder="little",
        )
        return members, coefficient_bits


__all__ = ["GF2SolvePlan"]
