"""Canonical-basis preparation of the code a search plan owns."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from .._linalg.gf2_rref import gf2_packed_rowspace_membership_mask, gf2_rref_basis, rref_packed_inplace
from .._linalg.packing import LITTLE_U64
from ..matrix_io import _is_scipy_sparse
from ..runtime.deadline import remaining_sec
from ..runtime.matrix_runtime_io import _pack_csr_words
from .direct_sum import component_labels, packed_int_component_labels
from .plan import PreparedCode

# Packed bytes of one batch of new sparse rows; the batch also grows with the basis.
_SPARSE_RREF_BATCH_BYTES = 1 << 17


def _sparse_packed_rref(matrix: object) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the canonical RREF of a scipy-sparse matrix as Python-int rows and their pivots.

    Rows are packed straight from the CSR arrays (no dense byte matrix)
    in batches at least as large as the basis so far, and each batch is
    reduced together with that basis by the native packed kernel under the
    call deadline. Peak memory is about twice the basis plus one batch.
    """
    csr = cast(Any, matrix).tocsr()
    rows, cols = (int(value) for value in csr.shape)
    words = (cols + 63) // 64
    basis = np.zeros((0, words), dtype=LITTLE_U64)
    pivots: tuple[int, ...] = ()
    start = 0
    while start < rows:
        remaining_sec()
        stop = min(rows, start + max(int(basis.shape[0]), _SPARSE_RREF_BATCH_BYTES // max(1, 8 * words), 1))
        batch = _pack_csr_words(csr[start:stop])
        start = stop
        if basis.shape[0] > 0 and batch.shape[0] > 0:
            batch = batch[~gf2_packed_rowspace_membership_mask(basis, np.asarray(pivots, dtype=np.int64), batch)]
        if batch.shape[0] == 0:
            continue
        work = np.zeros((int(basis.shape[0]) + int(batch.shape[0]), words), dtype=LITTLE_U64)
        work[: basis.shape[0]] = basis
        work[basis.shape[0] :] = batch
        rank, pivots = rref_packed_inplace(work, columns=cols)
        basis = work[:rank].copy()
        if rank == cols:
            break
    return tuple(int.from_bytes(row.tobytes(), "little") for row in basis), tuple(pivots)


def prepare_code(matrix: object, *, tb: int) -> PreparedCode:
    """Compute the canonical basis of the prepared matrix exactly once.

    The configuration stage hands over its own validated copy: a dense
    `int8` matrix, made read-only here, or a SciPy sparse matrix that stays
    sparse for the native pass-through route. A sparse matrix's canonical
    basis is computed as packed rows (`packed_basis`), and the dense
    `basis` is `None` to keep the route's memory contract.
    """
    if _is_scipy_sparse(matrix):
        rows, cols = (int(value) for value in cast(Any, matrix).shape)
        packed_basis, pivots = _sparse_packed_rref(matrix)
        return PreparedCode(
            matrix=matrix,
            basis=None,
            rank=len(packed_basis),
            pivots=pivots,
            rows=rows,
            cols=cols,
            tb=int(tb),
            packed_basis=packed_basis,
            component_labels=packed_int_component_labels(packed_basis, cols, int(tb)).astype(np.int32, copy=False),
        )

    owned = np.ascontiguousarray(matrix, dtype=np.int8)
    if owned.ndim != 2:
        raise ValueError(f"binary matrix must be 2-D, got shape {owned.shape}")
    owned.setflags(write=False)
    basis_rows, basis_pivots = gf2_rref_basis(owned)
    basis = np.ascontiguousarray(basis_rows.view(np.int8))
    return PreparedCode(
        matrix=owned,
        basis=basis,
        rank=int(basis.shape[0]),
        pivots=tuple(basis_pivots),
        rows=int(owned.shape[0]),
        cols=int(owned.shape[1]),
        tb=int(tb),
        component_labels=np.asarray(component_labels((basis,), int(tb)), dtype=np.int32),
    )


__all__ = ["prepare_code"]
