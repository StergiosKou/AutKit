"""GF(2) row reduction, rank, inversion and membership.

Packed elimination uses leftmost pivots in input row order.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import cast

import numpy as np

from ..matrix_io import _packable_binary_rows, as_bin_matrix
from ..runtime.deadline import DeadlineExceeded, remaining_sec
from .gf2_matmul import _gf2_native_module
from .packing import (
    CHECK_CHUNK_VALUES,
    DEFAULT_BATCH_ROWS,
    LITTLE_U64,
    DeadlineCheck,
    PackedRows,
    pack_rows,
    unpack_rows,
)

# Rows per native membership call between call-deadline checks.
_NATIVE_MEMBERSHIP_CHUNK_ROWS = 16384
# Packed row words mapped per rowspace-preservation call between call-deadline checks.
_PERMUTATION_SLAB_WORDS = 1 << 24


def rref_packed_inplace(
    work: np.ndarray,
    *,
    columns: int | Iterable[int],
    start_row: int = 0,
    transform: np.ndarray | None = None,
    check: DeadlineCheck | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Reduce packed rows in place over `columns`; return the next pivot row and the pivots.

    `work` and `transform` are reduced in place and must be writable.
    `columns` is a column count (columns `0..n-1` in order) or an explicit
    column order. Pivots are searched from `start_row` down, and every other
    row is cleared, including rows above `start_row`. `transform` (packed,
    one row per `work` row) receives the same row operations. `check`
    replaces the default stop, which is the call deadline.
    Each pivot is the first remaining row with a set bit in that column.

    The native Four-Russians kernel does the reduction when the extension is
    built, polling the stop at coarse intervals; `_rref_packed_python`
    is the pure-Python implementation of the same contract.
    """
    native = _gf2_native_module()
    if native is None:
        return _rref_packed_python(work, columns=columns, start_row=start_row, transform=transform, check=check)
    if check is not None:
        check()
        timeout = 0.0
    else:
        timeout = remaining_sec() or 0.0
    # The kernel reduces C-contiguous buffers in place; a non-contiguous one
    # goes through a contiguous copy that is written back.
    target = np.ascontiguousarray(work)
    target_transform = None if transform is None else np.ascontiguousarray(transform)
    if isinstance(columns, int):
        order, column_count = None, max(0, columns)
    else:
        order = np.fromiter((int(c) for c in columns), dtype=np.int64)
        if bool(np.any(order < 0)):
            raise ValueError("column_order indices must be non-negative")
        column_count = 0
    pivot_row, pivots, timed_out = native._gf2_rref_u64(
        target.view(np.uint64),
        None if target_transform is None else target_transform.view(np.uint64),
        order,
        column_count,
        int(start_row),
        timeout,
        check,
    )
    if timed_out:
        remaining_sec()
        raise DeadlineExceeded("call deadline passed during a GF(2) row reduction")
    if target is not work:
        work[...] = target
    if transform is not None and target_transform is not transform:
        transform[...] = target_transform
    if check is not None:
        check()
    else:
        remaining_sec()
    return int(pivot_row), tuple(int(c) for c in pivots)


def _rref_packed_python(
    work: np.ndarray,
    *,
    columns: int | Iterable[int],
    start_row: int = 0,
    transform: np.ndarray | None = None,
    check: DeadlineCheck | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Pure-Python `rref_packed_inplace`, polling the stop once per column."""
    row_count = int(work.shape[0])
    pivots: list[int] = []
    pivot_row = int(start_row)
    # With columns taken in order, a pivot row is zero left of its pivot word,
    # so each elimination XORs only the words from the pivot word on.
    in_order = isinstance(columns, int)
    max_bits = int(work.shape[1]) * 64
    for raw_column in range(min(max(0, columns), max_bits)) if isinstance(columns, int) else columns:
        column = int(raw_column)
        if column < 0 or (not in_order and column >= max_bits):
            raise ValueError("column_order index is outside the packed matrix width")
        if check is not None:
            check()
        else:
            remaining_sec()  # one pivot sweep is the longest uninterrupted step
        if pivot_row >= row_count:
            break
        word = column >> 6
        lead = word if in_order else 0
        mask = np.uint64(1 << (column & 63))
        selected: int | None = None
        if check is None:
            candidates = np.flatnonzero(work[pivot_row:, word] & mask)
            if candidates.size:
                selected = pivot_row + int(candidates[0])
        else:
            for start in range(pivot_row, row_count, DEFAULT_BATCH_ROWS):
                check()
                stop = min(row_count, start + DEFAULT_BATCH_ROWS)
                candidates = np.flatnonzero((work[start:stop, word] & mask) != 0)
                if candidates.size:
                    selected = start + int(candidates[0])
                    break
        if selected is None:
            continue
        if selected != pivot_row:
            work[[pivot_row, selected]] = work[[selected, pivot_row]]
            if transform is not None:
                transform[[pivot_row, selected]] = transform[[selected, pivot_row]]
        if check is None:
            eliminate = np.flatnonzero(work[:, word] & mask)
            eliminate = eliminate[eliminate != pivot_row]
            if eliminate.size:
                work[eliminate, lead:] ^= work[pivot_row, lead:]
                if transform is not None:
                    transform[eliminate] ^= transform[pivot_row]
        else:
            words = max(1, int(work.shape[1]))
            eliminate_chunk = max(1, min(DEFAULT_BATCH_ROWS, CHECK_CHUNK_VALUES // words))
            for start in range(0, row_count, eliminate_chunk):
                check()
                stop = min(row_count, start + eliminate_chunk)
                eliminate = np.flatnonzero((work[start:stop, word] & mask) != 0) + start
                eliminate = eliminate[eliminate != pivot_row]
                if eliminate.size:
                    work[eliminate, lead:] ^= work[pivot_row, lead:]
                    if transform is not None:
                        transform[eliminate] ^= transform[pivot_row]
        pivots.append(column)
        pivot_row += 1
    if check is not None:
        check()
    return pivot_row, tuple(pivots)


def binary_rows_rank(rows: np.ndarray) -> int:
    """Return the GF(2) rank of trusted 0/1 integer rows (no validation or copy of the input)."""
    if rows.ndim != 2:
        raise ValueError(f"rows must be a two-dimensional matrix; got shape {rows.shape}")
    rank, _pivots = rref_packed_inplace(pack_rows(rows), columns=int(rows.shape[1]))
    return rank


def gf2_rank(matrix: object) -> int:
    """Return the row rank of a binary matrix over GF(2)."""
    return binary_rows_rank(_packable_binary_rows(matrix))


def gf2_rref_basis(matrix: object) -> tuple[np.ndarray, list[int]]:
    """Return the nonzero RREF rows (`uint8`) and their pivot columns."""
    dense = _packable_binary_rows(matrix)
    column_count = int(dense.shape[1])
    remaining_sec()  # validation and packing each pass over the whole matrix
    work = pack_rows(dense)
    rank, pivots = rref_packed_inplace(work, columns=column_count)
    return unpack_rows(work[:rank], column_count=column_count), list(pivots)


def gf2_rref_rows(matrix: object) -> np.ndarray:
    """Return the nonzero RREF rows as `int8`."""
    basis, _pivots = gf2_rref_basis(matrix)
    return basis.view(np.int8)


def gf2_reduce(
    matrix: object,
    *,
    columns: int | Iterable[int],
    start_row: int = 0,
    transform: object | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[int]]:
    """Reduce `matrix` over `columns` and return `(rows, transform_rows, pivots)`.

    All rows are returned (zero rows included) as `int8`; `transform`
    receives the same row operations when given.
    """
    dense = _packable_binary_rows(matrix)
    row_count, column_count = (int(value) for value in dense.shape)
    remaining_sec()  # validation and packing each pass over the whole matrix
    work = pack_rows(dense)
    del dense
    transform_dense = None if transform is None else as_bin_matrix(transform, dtype=np.uint8)
    if transform_dense is not None and int(transform_dense.shape[0]) != row_count:
        raise ValueError("matrix and transform must have the same row count")
    transform_columns = 0 if transform_dense is None else int(transform_dense.shape[1])
    packed_transform = None if transform_dense is None else pack_rows(transform_dense)
    del transform_dense
    _rank, pivots = rref_packed_inplace(work, columns=columns, start_row=start_row, transform=packed_transform)
    reduced = unpack_rows(work, column_count=column_count).view(np.int8)
    reduced_transform = (
        None
        if packed_transform is None
        else unpack_rows(packed_transform, column_count=transform_columns).view(np.int8)
    )
    return reduced, reduced_transform, list(pivots)


def gf2_inverse(matrix: object) -> np.ndarray:
    """Return the inverse of a square binary matrix over GF(2) as `int8`."""
    square = as_bin_matrix(matrix, dtype=np.uint8)
    if square.shape[0] != square.shape[1]:
        raise ValueError("binary inverse expects a square matrix")
    size = int(square.shape[0])
    _reduced, inverse, pivots = gf2_reduce(square, columns=size, transform=np.eye(size, dtype=np.uint8))
    if len(pivots) != size or inverse is None:
        raise ValueError("matrix is not invertible over GF(2)")
    return inverse


def gf2_independent_row_mask(matrix: np.ndarray, *, target_rank: int = 0) -> np.ndarray:
    """Mark the rows that expand the GF(2) rowspace, scanning in row order.

    Returns a boolean mask where `mask[i]` is True exactly when row `i` is
    independent of rows `0..i-1` over GF(2) — the same greedy basis an
    incremental echelon insertion produces, but computed pivot-by-pivot on
    bit-packed rows so the Python-level work scales with the rank.  When
    `target_rank` is positive the scan stops as soon as that many
    independent rows have been found; later rows stay unmarked.
    """
    work_dense = _packable_binary_rows(matrix)
    if int(work_dense.shape[0]) == 0 or int(work_dense.shape[1]) == 0:
        return np.zeros(int(work_dense.shape[0]), dtype=bool)
    return gf2_independent_packed_row_mask(
        np.packbits(work_dense, axis=1, bitorder="little"),
        target_rank=target_rank,
    )


class _GreedyPackedBasis:
    """Streaming greedy GF(2) basis over little-endian packed rows.

    `scan` marks, in row order, the rows of each chunk that are
    independent of every row seen before them, across chunks. Each chunk is
    reduced against the pivots already found (one vectorized XOR per pivot)
    and then eliminated pivot-by-pivot inside the chunk, so the work scales
    with the rows scanned. Once `target_rank` pivots exist further
    rows are left unmarked and never copied.
    """

    def __init__(self, *, target_rank: int = 0) -> None:
        self.target_rank = max(0, int(target_rank))
        self.rank = 0
        self._rows: list[np.ndarray] = []
        self._bytes: list[int] = []
        self._bits: list[int] = []

    @property
    def done(self) -> bool:
        """Whether the requested rank has been reached."""
        return bool(self.target_rank) and self.rank >= self.target_rank

    def scan(self, packed: np.ndarray) -> np.ndarray:
        """Mark the rows of `packed` that expand the basis, in row order."""
        chunk = np.asarray(packed, dtype=np.uint8)
        if chunk.ndim != 2:
            raise ValueError("packed rows must be a two-dimensional matrix")
        chosen: np.ndarray = np.zeros(int(chunk.shape[0]), dtype=bool)
        if self.done or int(chunk.shape[0]) == 0 or int(chunk.shape[1]) == 0:
            return chosen
        remaining_sec()  # a passed call deadline stops here
        work = np.array(chunk, dtype=np.uint8, copy=True, order="C")
        for row, byte_idx, bit in zip(self._rows, self._bytes, self._bits, strict=True):
            hits = ((work[:, byte_idx] >> bit) & 1).astype(bool)
            if hits.any():
                work[hits] ^= row
        nonzero: np.ndarray = np.asarray(work.any(axis=1), dtype=bool)
        while not self.done:
            candidates = np.flatnonzero(nonzero)
            if candidates.size == 0:
                break
            pivot = int(candidates[0])
            chosen[pivot] = True
            nonzero[pivot] = False
            self.rank += 1
            row = work[pivot].copy()
            byte_idx = int(np.flatnonzero(row)[0])
            byte_val = int(row[byte_idx])
            bit = (byte_val & -byte_val).bit_length() - 1
            self._rows.append(row)
            self._bytes.append(byte_idx)
            self._bits.append(bit)
            # Eliminate the new pivot column from the still-unchosen rows of
            # this chunk only; chosen rows keep their own pivot columns, and
            # later chunks are reduced on entry.
            hits = ((work[:, byte_idx] >> bit) & 1).astype(bool)
            hits &= ~chosen
            if hits.any():
                work[hits] ^= row
                nonzero[hits] = work[hits].any(axis=1)
        return chosen


class PackedRankScan:
    """GF(2) rank of a growing set of packed rows.

    Each added chunk (`uint64` words, little-endian bits) is reduced by the
    basis of the rows added before it and only its independent remainder is
    eliminated, natively when the GF(2) kernels are built. Once
    `target_rank` is reached further chunks are not read.
    """

    def __init__(self, words: int, *, target_rank: int = 0) -> None:
        self.target_rank = max(0, int(target_rank))
        self._basis = np.zeros((0, int(words)), dtype=LITTLE_U64)

    @property
    def rank(self) -> int:
        """The rank of the rows added so far."""
        return int(self._basis.shape[0])

    @property
    def done(self) -> bool:
        """Whether the requested rank has been reached."""
        return bool(self.target_rank) and self.rank >= self.target_rank

    def add(self, packed: np.ndarray) -> int:
        """Add packed rows; return the rank of every row added so far."""
        if self.done or int(packed.shape[0]) == 0:
            return self.rank
        remaining_sec()  # a passed call deadline stops here
        work = np.concatenate((self._basis, np.asarray(packed, dtype=LITTLE_U64)))
        native = _gf2_native_module()
        if native is not None:
            rank = int(native._gf2_extend_basis_u64(work, self.rank))
        else:
            rank, _pivots = rref_packed_inplace(work, columns=64 * int(work.shape[1]))
        self._basis = work[:rank].copy()
        return rank

    def add_in_chunks(self, packed: np.ndarray, chunk_rows: int = 16384) -> int:
        """Add packed rows `chunk_rows` at a time, stopping once the target rank is reached."""
        step = max(1, int(chunk_rows))
        for start in range(0, int(packed.shape[0]), step):
            if self.done:
                break
            self.add(packed[start : start + step])
        return self.rank


def packed_rank_scan(rows: PackedRows, *, target_rank: int | None = None, chunk_rows: int = 16384) -> PackedRankScan:
    """The rank scan of packed rows, added `chunk_rows` at a time until `target_rank` (default: full column rank)."""
    scan = PackedRankScan(int(rows.words.shape[1]), target_rank=rows.cols if target_rank is None else int(target_rank))
    scan.add_in_chunks(rows.words, chunk_rows)
    return scan


def gf2_independent_packed_row_mask(
    packed: np.ndarray,
    *,
    target_rank: int = 0,
    chunk_rows: int = 4096,
) -> np.ndarray:
    """Greedy independence scan over rows already packed little-endian.

    `mask[i]` is True exactly when row `i` is independent of rows
    `0..i-1`. Rows are scanned in bounded chunks by one
    `_GreedyPackedBasis`, which stops at the first chunk that reaches
    `target_rank`; later rows are never copied. Trailing all-zero padding
    bytes cannot change the result: they contribute no pivot and no set bit.
    """
    source = np.asarray(packed, dtype=np.uint8)
    if source.ndim != 2:
        raise ValueError("packed rows must be a two-dimensional matrix")
    n_rows = int(source.shape[0])
    mask: np.ndarray = np.zeros(n_rows, dtype=bool)
    basis = _GreedyPackedBasis(target_rank=target_rank)
    step = max(1, int(chunk_rows))
    for start in range(0, n_rows, step):
        if basis.done:
            break
        mask[start : start + step] = basis.scan(source[start : start + step])
    return mask


def gf2_rref_pivots(basis: np.ndarray) -> np.ndarray:
    """Return the pivot columns of a GF(2) RREF basis."""
    basis_bin = as_bin_matrix(basis)
    if basis_bin.shape[1] == 0:
        return np.zeros(0, dtype=np.int64)
    first = np.argmax(basis_bin, axis=1)  # the first 1 of a 0/1 row
    return np.asarray(first[basis_bin[np.arange(basis_bin.shape[0]), first] != 0], dtype=np.int64)


def gf2_rowspace_membership_mask(
    basis: np.ndarray,
    pivots: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    """Mark rows that belong to a row space represented by an RREF basis.

    The candidates are packed; the native kernel reduces each row in cache,
    and without it each pivot applies one vectorized XOR over all rows.
    """
    rows_arr = np.asarray(rows)
    basis_arr = np.asarray(basis)
    if rows_arr.ndim != 2:
        raise ValueError("rows must be a two-dimensional matrix")
    if basis_arr.ndim != 2:
        raise ValueError("basis must be a two-dimensional matrix")
    if int(rows_arr.shape[1]) != int(basis_arr.shape[1]):
        raise ValueError("basis and rows must have the same column count")
    if int(rows_arr.shape[0]) == 0:
        return np.zeros((0,), dtype=bool)
    remaining_sec()  # a passed call deadline stops here

    pivot_arr = np.asarray(pivots, dtype=np.int64).reshape(-1)
    if int(pivot_arr.size) != int(basis_arr.shape[0]):
        raise ValueError("pivots must contain one column for every basis row")
    cols = int(rows_arr.shape[1])
    if np.any(pivot_arr < 0) or np.any(pivot_arr >= cols):
        raise ValueError("pivot column is outside the matrix")

    rows_bits = (
        rows_arr
        if rows_arr.dtype.kind in "bui"
        and (rows_arr.size == 0 or (int(rows_arr.min()) >= 0 and int(rows_arr.max()) <= 1))
        else np.asarray(rows_arr, dtype=np.uint8) & 1
    )
    basis_bits = (
        basis_arr
        if basis_arr.dtype.kind in "bui"
        and (basis_arr.size == 0 or (int(basis_arr.min()) >= 0 and int(basis_arr.max()) <= 1))
        else np.asarray(basis_arr, dtype=np.uint8) & 1
    )
    packed_rows = pack_rows(rows_bits)
    packed_basis = pack_rows(basis_bits)
    del rows_bits, basis_bits
    return gf2_packed_rowspace_membership_mask(packed_basis, pivot_arr, packed_rows)


def gf2_packed_rowspace_membership_mask(
    packed_basis: np.ndarray,
    pivots: np.ndarray,
    packed_rows: np.ndarray,
) -> np.ndarray:
    """`gf2_rowspace_membership_mask` on rows and an RREF basis already packed.

    `packed_rows` is read, never modified.
    """
    pivot_arr = np.ascontiguousarray(np.asarray(pivots, dtype=np.int64).reshape(-1))
    if int(pivot_arr.size) != int(packed_basis.shape[0]):
        raise ValueError("pivots must contain one column for every basis row")
    if int(packed_rows.shape[0]) == 0:
        return np.zeros((0,), dtype=bool)
    remaining_sec()  # a passed call deadline stops here
    native = _gf2_native_module()
    if native is not None:
        # Each row is reduced in cache by the native kernel; chunks keep the
        # call deadline observable between them.
        member = np.empty(int(packed_rows.shape[0]), dtype=np.uint8)
        packed_basis = np.ascontiguousarray(packed_basis, dtype=LITTLE_U64)
        packed_rows = np.ascontiguousarray(packed_rows, dtype=LITTLE_U64)
        for start in range(0, int(packed_rows.shape[0]), _NATIVE_MEMBERSHIP_CHUNK_ROWS):
            remaining_sec()
            stop = start + _NATIVE_MEMBERSHIP_CHUNK_ROWS
            native._gf2_rowspace_membership_u64(packed_rows[start:stop], packed_basis, pivot_arr, member[start:stop])
        return member.view(bool)
    work = np.array(packed_rows, dtype=LITTLE_U64, copy=True)
    one = np.uint64(1)
    for basis_row, pivot in enumerate(pivot_arr):
        remaining_sec()  # one pivot sweep is the longest uninterrupted step
        word, bit = divmod(int(pivot), 64)
        hit = ((work[:, word] >> np.uint64(bit)) & one) != 0
        if hit.any():
            work[hit] ^= packed_basis[basis_row]
    return np.asarray(~work.any(axis=1), dtype=bool)


def gf2_permutations_preserve_rowspace(
    packed_rows: np.ndarray, packed_basis: np.ndarray, pivots: np.ndarray, perms: np.ndarray
) -> np.ndarray:
    """Mark the column permutations that map every packed row into the rowspace of a reduced packed basis.

    `perms` holds one permutation per row in image form (column `c` moves to
    `perm[c]`), already validated. When the rows span the rowspace, a marked
    permutation maps the rowspace onto itself. The native kernel tests one
    slab of permutations per call (about `_PERMUTATION_SLAB_WORDS` row words
    mapped), and the call deadline is polled between slabs.
    """
    count = int(perms.shape[0])
    member = np.zeros(count, dtype=np.uint8)
    if count == 0:
        return member.view(bool)
    native = _gf2_native_module()
    rows = np.ascontiguousarray(packed_rows, dtype=LITTLE_U64)
    basis = np.ascontiguousarray(packed_basis, dtype=LITTLE_U64)
    pivot_arr = np.ascontiguousarray(np.asarray(pivots, dtype=np.int64).reshape(-1))
    images = np.ascontiguousarray(perms, dtype=np.int64)
    degree = int(images.shape[1])
    per_slab = max(1, _PERMUTATION_SLAB_WORDS // max(1, int(rows.size)))
    dense = None if native is not None else unpack_rows(rows, column_count=degree)
    for start in range(0, count, per_slab):
        remaining_sec()
        stop = min(count, start + per_slab)
        if native is not None:
            native._gf2_permutations_preserve_rowspace_u64(
                rows, basis, pivot_arr, images[start:stop], member[start:stop]
            )
            continue
        assert dense is not None
        for index in range(start, stop):
            mapped = np.zeros_like(dense)
            mapped[:, images[index]] = dense
            member[index] = gf2_packed_rowspace_membership_mask(basis, pivot_arr, pack_rows(mapped)).all()
    remaining_sec()
    return member.view(bool)


def gf2_rows_form_complete_rowspace(basis: np.ndarray, pivots: Sequence[int], rows: np.ndarray | PackedRows) -> bool:
    """Return whether `rows` are all words of the rowspace of the RREF `basis` (pivot columns `pivots`).

    The zero word may be present or absent: every coordinate permutation fixes
    it, so both sets have the same stabilizer. The check is a counting proof:
    a rank-`r` binary rowspace has exactly
    `2**r - 1` nonzero members, so if that many distinct nonzero supplied
    rows all reduce into the input basis, no member can be missing.
    """
    dense: np.ndarray | None = None
    if isinstance(rows, PackedRows):
        row_count, cols = len(rows), int(rows.cols)
    else:
        dense = _packable_binary_rows(rows)
        row_count, cols = int(dense.shape[0]), int(dense.shape[1])
    if cols != int(basis.shape[1]) or row_count == 0:
        return False
    rank = int(basis.shape[0])
    # Avoid constructing an exponentially large integer when the supplied row
    # count already proves that a rank-r rowspace cannot be complete.
    if rank > row_count.bit_length():
        return False
    expected_nonzero = (1 << rank) - 1
    if row_count < expected_nonzero:
        return False
    packed = rows if isinstance(rows, PackedRows) else PackedRows.from_dense(cast(np.ndarray, dense))
    nonzero_rows = packed[packed.nonzero()]
    _keys, first = np.unique(nonzero_rows.void_keys(), return_index=True)
    if int(first.size) != expected_nonzero:
        return False
    if expected_nonzero == 0:
        return True
    packed_basis = pack_rows(np.asarray(basis, dtype=np.uint8))
    return bool(
        gf2_packed_rowspace_membership_mask(
            packed_basis, np.asarray(pivots, dtype=np.int64), nonzero_rows[first].words
        ).all()
    )


def gf2_rref_key(matrix: np.ndarray) -> tuple[int, int, tuple[int, ...], bytes]:
    """Canonical GF(2) row-space key `(n_cols, rank, pivots, packed_basis)`.

    Two matrices share a row space iff their keys are equal. The key omits the
    row *count*, which is not a row-space invariant, so it matches
    across matrices with different numbers of rows (e.g. embedded vs reference
    stabilizers). Callers compare keys for equality only.
    """
    A = as_bin_matrix(matrix)
    n = int(A.shape[1])
    if A.shape[0] == 0 or n == 0:
        return n, 0, (), b""
    basis, pivot_list = gf2_rref_basis(A)
    rank = int(basis.shape[0])
    if rank == 0:
        return n, 0, (), b""
    packed = np.packbits(basis, axis=1, bitorder="little").tobytes()
    return n, rank, tuple(pivot_list), packed
