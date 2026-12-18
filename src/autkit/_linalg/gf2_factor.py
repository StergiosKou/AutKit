"""Immutable packed GF(2) rowspace factorizations.

The packed layout is defined in autkit._linalg.packing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import cast

import numpy as np

from ..matrix_io import _validated_dense_binary_view
from .gf2_rref import gf2_independent_packed_row_mask, rref_packed_inplace
from .packing import CHECK_CHUNK_VALUES, DEFAULT_BATCH_ROWS, LITTLE_U64, DeadlineCheck, pack_rows, unpack_rows


@dataclass(frozen=True, slots=True)
class _FrozenArray:
    """Immutable array storage with a portable chunked fallback.

    `array` is present only on the deadline-disabled fast path, where its
    owner is immutable `bytes`.  Finite paths always store bounded immutable
    `bytes` chunks.  No file descriptor or writable mapping is ever created:
    Python tracing can inspect construction frames, so even an unpublished
    Python-level mmap would be a reversible publication window.
    """

    shape: tuple[int, ...]
    dtype: np.dtype
    array: np.ndarray | None = field(repr=False)
    chunks: tuple[bytes, ...] = field(repr=False)
    chunk_bytes: int

    @property
    def size(self) -> int:
        result = 1
        for extent in self.shape:
            result *= int(extent)
        return result

    @property
    def nbytes(self) -> int:
        return self.size * int(self.dtype.itemsize)

    def iter_byte_slices(
        self,
        start: int,
        stop: int,
        *,
        max_bytes: int = CHECK_CHUNK_VALUES,
    ) -> Iterator[memoryview]:
        """Yield immutable/read-only contiguous slices of `[start, stop)`."""
        if start < 0 or stop < start or stop > self.nbytes:
            raise IndexError("immutable byte range is out of bounds")
        if start == stop:
            return
        limit = max(1, int(max_bytes))
        if self.array is not None:
            raw = self.array.data.cast("B")
            for offset in range(start, stop, limit):
                yield raw[offset : min(stop, offset + limit)]
            return
        chunk_bytes = self.chunk_bytes
        offset = start
        while offset < stop:
            chunk_index, within = divmod(offset, chunk_bytes)
            chunk = self.chunks[chunk_index]
            count = min(stop - offset, len(chunk) - within, limit)
            yield memoryview(chunk)[within : within + count]
            offset += count

    def copy(self, *, check: DeadlineCheck | None = None) -> np.ndarray:
        """Return a detached contiguous copy using bounded materialization."""
        if self.array is not None and check is None:
            return self.array.copy(order="C")
        result = np.empty(self.shape, dtype=self.dtype, order="C")
        if self.nbytes == 0:
            if check is not None:
                check()
            return result
        target = result.data.cast("B")
        offset = 0
        for piece in self.iter_byte_slices(0, self.nbytes):
            if check is not None:
                check()
            stop = offset + len(piece)
            target[offset:stop] = piece
            offset = stop
        if check is not None:
            check()
        return result

    def public_array(self, *, check: DeadlineCheck | None = None) -> np.ndarray:
        """Return a detached read-only array with no mutable metadata alias."""
        if self.array is not None and check is None:
            payload = self.array.tobytes(order="C")
        else:
            payload = self.copy(check=check).tobytes(order="C")
        return np.frombuffer(payload, dtype=self.dtype, count=self.size).reshape(self.shape)

    def flat_slice(
        self,
        start: int,
        stop: int,
        *,
        check: DeadlineCheck | None = None,
    ) -> np.ndarray:
        """Return a read-only flat value slice, copying only across chunks."""
        if start < 0 or stop < start or stop > self.size:
            raise IndexError("immutable value range is out of bounds")
        if self.array is not None:
            return self.array.reshape(-1)[start:stop]
        if start == stop:
            result = np.empty(0, dtype=self.dtype)
            result.flags.writeable = False
            if check is not None:
                check()
            return result
        itemsize = int(self.dtype.itemsize)
        byte_start = start * itemsize
        byte_stop = stop * itemsize
        pieces = tuple(self.iter_byte_slices(byte_start, byte_stop))
        if len(pieces) == 1:
            return np.frombuffer(pieces[0], dtype=self.dtype, count=stop - start)
        result = np.empty(stop - start, dtype=self.dtype)
        target = result.data.cast("B")
        offset = 0
        for piece in pieces:
            if check is not None:
                check()
            next_offset = offset + len(piece)
            target[offset:next_offset] = piece
            offset = next_offset
        result.flags.writeable = False
        if check is not None:
            check()
        return result


def _freeze_array(
    array: np.ndarray,
    *,
    check: DeadlineCheck | None = None,
) -> _FrozenArray:
    """Freeze an array without publishing any reversible mutable owner."""
    source = np.asarray(array)
    shape = tuple(int(extent) for extent in source.shape)
    dtype = source.dtype
    if check is None:
        contiguous = np.ascontiguousarray(source)
        immutable = np.frombuffer(contiguous.tobytes(order="C"), dtype=dtype).reshape(shape)
        return _FrozenArray(shape, dtype, immutable, (), CHECK_CHUNK_VALUES)
    check()
    if int(source.nbytes) == 0:
        check()
        return _FrozenArray(shape, dtype, None, (), CHECK_CHUNK_VALUES)
    chunks: list[bytes] = []
    if source.flags.c_contiguous:
        raw = source.data.cast("B")
        for start in range(0, int(source.nbytes), CHECK_CHUNK_VALUES):
            check()
            stop = min(int(source.nbytes), start + CHECK_CHUNK_VALUES)
            chunks.append(bytes(raw[start:stop]))
    else:
        values_per_chunk = max(1, CHECK_CHUNK_VALUES // max(1, int(dtype.itemsize)))
        for start in range(0, int(source.size), values_per_chunk):
            check()
            stop = min(int(source.size), start + values_per_chunk)
            chunk = np.ascontiguousarray(source.flat[start:stop])
            chunks.append(bytes(chunk.data.cast("B")))
    check()
    return _FrozenArray(shape, dtype, None, tuple(chunks), CHECK_CHUNK_VALUES)


class _ImmutableByteChunks:
    """Hashable exact byte content independent of immutable chunk layout."""

    __slots__ = ("_chunks", "_length")
    _chunks: tuple[bytes, ...]
    _length: int

    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        normalized = tuple(chunk for chunk in chunks if chunk)
        object.__setattr__(self, "_chunks", normalized)
        object.__setattr__(self, "_length", sum(len(chunk) for chunk in normalized))

    def __setattr__(self, _name: str, _value: object) -> None:
        raise AttributeError("canonical byte content is immutable")

    @property
    def nbytes(self) -> int:
        return self._length

    def _content_digest(self) -> bytes:
        state = hashlib.blake2b(digest_size=32)
        for chunk in self._chunks:
            view = memoryview(chunk)
            for start in range(0, len(view), CHECK_CHUNK_VALUES):
                state.update(view[start : start + CHECK_CHUNK_VALUES])
        return state.digest()

    def content_equals(self, other: _ImmutableByteChunks | bytes | memoryview) -> bool:
        """Compare the exact bytes: equal digests do not prove equal contents."""
        if isinstance(other, _ImmutableByteChunks):
            if self._chunks == other._chunks:
                return True
            if self._length != other._length:
                return False
            left_index = right_index = left_offset = right_offset = 0
            while left_index < len(self._chunks):
                left = self._chunks[left_index]
                right = other._chunks[right_index]
                count = min(len(left) - left_offset, len(right) - right_offset)
                if left[left_offset : left_offset + count] != right[right_offset : right_offset + count]:
                    return False
                left_offset += count
                right_offset += count
                if left_offset == len(left):
                    left_index += 1
                    left_offset = 0
                if right_offset == len(right):
                    right_index += 1
                    right_offset = 0
            return right_index == len(other._chunks)
        view = memoryview(other).cast("B")
        if self._length != len(view):
            return False
        offset = 0
        for chunk in self._chunks:
            stop = offset + len(chunk)
            if memoryview(chunk) != view[offset:stop]:
                return False
            offset = stop
        return True

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _ImmutableByteChunks):
            return NotImplemented
        return self.content_equals(other)

    def __hash__(self) -> int:
        return hash((self._length, self._content_digest()))


def _validate_batch_rows(value: int, *, name: str = "max_batch_rows") -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _as_binary_matrix(
    value: np.ndarray,
    *,
    name: str,
    copy: bool,
    check: DeadlineCheck | None = None,
) -> np.ndarray:
    if check is None:
        raw = _validated_dense_binary_view(value, label=name)
        if copy:
            return np.array(raw, dtype=np.uint8, order="C", copy=True)
        return np.ascontiguousarray(raw, dtype=np.uint8)

    raw = np.asarray(value)
    if raw.ndim != 2:
        raise ValueError(f"{name} must be 2D; got shape {raw.shape}")
    check()
    reuse = raw.dtype == np.dtype(np.uint8) and raw.flags.c_contiguous and not copy
    bits = raw if reuse else np.empty(raw.shape, dtype=np.uint8, order="C")
    for start in range(0, int(raw.size), CHECK_CHUNK_VALUES):
        check()
        stop = min(int(raw.size), start + CHECK_CHUNK_VALUES)
        chunk = np.asarray(raw.flat[start:stop])
        try:
            valid = np.asarray((chunk == 0) | (chunk == 1), dtype=bool)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain only binary 0/1 values") from exc
        if valid.shape != chunk.shape or not bool(np.all(valid)):
            raise ValueError(f"{name} must contain only binary 0/1 values")
        if not reuse:
            bits.flat[start:stop] = chunk
    check()
    return bits


def _as_binary_vector(
    value: np.ndarray,
    *,
    width: int,
    name: str,
    check: DeadlineCheck | None = None,
) -> np.ndarray:
    raw = np.asarray(value)
    if raw.shape != (width,):
        raise ValueError(f"{name} shape {raw.shape} != source column count {width}")
    if check is not None:
        validated = _as_binary_matrix(raw.reshape(1, width), name=name, copy=False, check=check)
        return np.ascontiguousarray(validated[0], dtype=np.uint8)
    validated = _validated_dense_binary_view(raw.reshape(1, width), label=name)
    return np.ascontiguousarray(validated[0], dtype=np.uint8)


def _readonly(array: np.ndarray, *, check: DeadlineCheck | None = None) -> np.ndarray:
    storage = _freeze_array(array, check=check)
    if storage.array is not None:
        return storage.array
    result = storage.copy(check=check)
    result.flags.writeable = False
    return result


@dataclass(frozen=True, slots=True)
class _PackedFactor:
    source_rows: np.ndarray | None = field(repr=False, compare=False)
    column_count: int
    independent_source_indices: tuple[int, ...]
    basis_storage: _FrozenArray | None = field(repr=False, compare=False)
    packed_basis_storage: _FrozenArray = field(repr=False, compare=False)
    pivots: tuple[int, ...]
    packed_transform: np.ndarray | None = field(repr=False, compare=False)


def _factor_source_rows(source_rows: np.ndarray, *, track_transform: bool) -> _PackedFactor:
    """Factor source rows once, retaining their canonical coefficient map."""
    source = _as_binary_matrix(source_rows, name="source_rows", copy=True)
    source_packed = pack_rows(source)
    independent = tuple(
        int(index) for index in np.flatnonzero(gf2_independent_packed_row_mask(source_packed.view(np.uint8)))
    )
    rank = len(independent)
    column_count = int(source.shape[1])
    word_count = (column_count + 63) // 64
    coefficient_word_count = (rank + 63) // 64

    if rank:
        work = source_packed[np.asarray(independent, dtype=np.intp)].copy()
        transform = pack_rows(np.eye(rank, dtype=np.uint8)) if track_transform else None
    else:
        work = np.zeros((0, word_count), dtype=LITTLE_U64)
        transform = np.zeros((0, coefficient_word_count), dtype=LITTLE_U64) if track_transform else None

    _pivot_row, pivots = rref_packed_inplace(
        work,
        columns=column_count,
        transform=transform,
    )

    source_readonly = _readonly(source)
    packed_storage = _freeze_array(work)
    transform_readonly = None if transform is None else _readonly(transform)
    basis_storage = _freeze_array(unpack_rows(work, column_count=column_count))
    return _PackedFactor(
        source_rows=source_readonly,
        column_count=column_count,
        independent_source_indices=independent,
        basis_storage=basis_storage,
        packed_basis_storage=packed_storage,
        pivots=pivots,
        packed_transform=transform_readonly,
    )


def _factor_row_space(
    source_rows: np.ndarray,
    *,
    check: DeadlineCheck | None = None,
) -> _PackedFactor:
    """Factor a row space without coefficient-only source retention or passes."""
    source = _as_binary_matrix(source_rows, name="rows", copy=False, check=check)
    column_count = int(source.shape[1])
    work = pack_rows(source, check=check)
    del source
    rank, pivots = rref_packed_inplace(
        work,
        columns=column_count,
        check=check,
    )
    packed_storage = _freeze_array(work[:rank], check=check)
    # A finite factor has one canonical immutable owner.  Dense basis rows are
    # materialized from these packed chunks on demand; storing a second snapshot
    # would let a trace mutate `work` between the two freezes and split public
    # basis data from membership/canonical identity.
    basis_storage = _freeze_array(unpack_rows(work[:rank], column_count=column_count)) if check is None else None
    return _PackedFactor(
        source_rows=None,
        column_count=column_count,
        independent_source_indices=(),
        basis_storage=basis_storage,
        packed_basis_storage=packed_storage,
        pivots=pivots,
        packed_transform=None,
    )


def _canonical_key(
    column_count: int,
    pivots: tuple[int, ...],
    storage: _FrozenArray,
    *,
    check: DeadlineCheck | None = None,
) -> tuple[int, int, tuple[int, ...], _ImmutableByteChunks]:
    rank = len(pivots)
    if rank == 0:
        return column_count, 0, (), _ImmutableByteChunks(())
    byte_count = (column_count + 7) // 8
    if not byte_count:
        payload = _ImmutableByteChunks(())
    elif check is None:
        # Storage frozen without a deadline always holds one contiguous array.
        packed = cast(np.ndarray, storage.array)
        packed_bytes = packed.view(np.uint8).reshape(rank, int(packed.shape[1]) * 8)
        payload = _ImmutableByteChunks((packed_bytes[:, :byte_count].tobytes(),))
    else:
        row_stride = int(storage.shape[1]) * int(storage.dtype.itemsize)
        chunks: list[bytes] = []
        pending = bytearray()
        for row in range(rank):
            row_start = row * row_stride
            for piece in storage.iter_byte_slices(row_start, row_start + byte_count):
                offset = 0
                while offset < len(piece):
                    check()
                    count = min(len(piece) - offset, CHECK_CHUNK_VALUES - len(pending))
                    pending.extend(piece[offset : offset + count])
                    offset += count
                    if len(pending) == CHECK_CHUNK_VALUES:
                        check()
                        chunks.append(bytes(pending))
                        pending = bytearray()
        if pending:
            check()
            chunks.append(bytes(pending))
        check()
        payload = _ImmutableByteChunks(tuple(chunks))
    return column_count, rank, pivots, payload


def _contains_packed_many(
    packed_rows: np.ndarray,
    *,
    packed_basis: _FrozenArray,
    pivots: tuple[int, ...],
    check: DeadlineCheck | None = None,
) -> np.ndarray:
    """Membership of each packed row; `packed_rows` is caller-owned scratch reduced in place."""
    work = packed_rows
    word_count = int(packed_rows.shape[1])
    contiguous_basis = packed_basis.array
    for basis_index, pivot in enumerate(pivots):
        if check is not None:
            check()
        word = pivot >> 6
        mask = np.uint64(1 << (pivot & 63))
        hits = (work[:, word] & mask) != 0
        if bool(np.any(hits)):
            if contiguous_basis is not None:
                work[hits] ^= contiguous_basis[basis_index]
            else:
                hit_count = max(1, int(np.count_nonzero(hits)))
                words_per_chunk = max(1, CHECK_CHUNK_VALUES // hit_count)
                row_start = basis_index * word_count
                for start in range(0, word_count, words_per_chunk):
                    if check is not None:
                        check()
                    stop = min(word_count, start + words_per_chunk)
                    basis_piece = packed_basis.flat_slice(
                        row_start + start,
                        row_start + stop,
                        check=check,
                    )
                    work[hits, start:stop] ^= basis_piece
    if check is not None:
        check()
    return np.asarray(~np.any(work != 0, axis=1), dtype=bool)


def _contains_int_basis_many(
    rows: np.ndarray,
    *,
    pivots: tuple[int, ...],
    basis_words: tuple[int, ...],
) -> np.ndarray:
    """Reduce dense rows against a sparse Python-int RREF basis."""
    result = np.ones(int(rows.shape[0]), dtype=bool)
    for start in range(0, int(rows.shape[0]), DEFAULT_BATCH_ROWS):
        stop = min(int(rows.shape[0]), start + DEFAULT_BATCH_ROWS)
        packed = np.packbits(rows[start:stop], axis=1, bitorder="little")
        for offset, packed_row in enumerate(packed):
            word = int.from_bytes(packed_row.tobytes(), "little")
            for pivot, basis_word in zip(pivots, basis_words, strict=True):
                if (word >> pivot) & 1:
                    word ^= basis_word
            result[start + offset] = word == 0
    return result


@dataclass(frozen=True, slots=True)
class PackedIntRowSpace:
    """Exact no-densify row space backed by canonical Python integers.

    Sparse input preparation stores one Python integer per RREF row
    (packed little-endian, bit `c` is column `c`). This owner replays
    membership against that representation without growing a dense basis. Query rows are dense binary matrices.
    """

    n_cols: int
    pivots: tuple[int, ...]
    basis_words: tuple[int, ...] = field(repr=False)

    @property
    def rank(self) -> int:
        """Return the exact rank encoded by the canonical basis."""
        return len(self.pivots)

    def contains_many(
        self,
        rows: np.ndarray,
        *,
        prevalidated: bool = False,
    ) -> np.ndarray:
        """Check row-space membership with bounded sparse-basis scratch.

        `prevalidated` skips the binary scan for rows decoded from trusted
        `PackedRows`.
        """
        if prevalidated:
            dense = np.asarray(rows)
            if dense.ndim != 2:
                raise ValueError(f"rows must be 2D; got shape {dense.shape}")
        else:
            dense = _as_binary_matrix(rows, name="rows", copy=False)
        if int(dense.shape[1]) != self.n_cols:
            raise ValueError(f"rows column count {dense.shape[1]} != row-space column count {self.n_cols}")
        return _contains_int_basis_many(dense, pivots=self.pivots, basis_words=self.basis_words)


@dataclass(frozen=True, slots=True, eq=False)
class GF2RowSpace:
    """Immutable canonical factorisation of a dense binary row space.

    `basis` is a read-only uint8 RREF matrix with one bit per entry.
    `pivots` are its leftmost pivot columns in increasing order.
    Membership is processed in chunks no larger than
    `max_batch_rows` so packed reduction scratch is bounded.
    """

    pivots: tuple[int, ...]
    rank: int
    n_cols: int
    max_batch_rows: int = field(repr=False)
    _basis_storage: _FrozenArray | None = field(repr=False)
    _packed_basis_storage: _FrozenArray = field(repr=False)
    _check: DeadlineCheck | None = field(repr=False, compare=False)
    _canonical_key_cache: tuple[int, int, tuple[int, ...], _ImmutableByteChunks] | None = field(
        repr=False, compare=False
    )

    def __init__(
        self,
        rows: np.ndarray,
        *,
        max_batch_rows: int = DEFAULT_BATCH_ROWS,
        check: DeadlineCheck | None = None,
    ) -> None:
        limit = _validate_batch_rows(max_batch_rows)
        if check is not None:
            check()
        factor = _factor_row_space(rows, check=check)
        self._initialize_from_factor(factor, max_batch_rows=limit, check=check)

    @classmethod
    def _from_factor(cls, factor: _PackedFactor, *, max_batch_rows: int) -> GF2RowSpace:
        result = object.__new__(cls)
        result._initialize_from_factor(factor, max_batch_rows=max_batch_rows, check=None)
        return result

    def _initialize_from_factor(
        self,
        factor: _PackedFactor,
        *,
        max_batch_rows: int,
        check: DeadlineCheck | None,
    ) -> None:
        object.__setattr__(self, "pivots", factor.pivots)
        object.__setattr__(self, "rank", len(factor.pivots))
        object.__setattr__(self, "n_cols", factor.column_count)
        object.__setattr__(self, "max_batch_rows", int(max_batch_rows))
        object.__setattr__(self, "_basis_storage", factor.basis_storage)
        object.__setattr__(self, "_packed_basis_storage", factor.packed_basis_storage)
        object.__setattr__(self, "_check", check)
        object.__setattr__(self, "_canonical_key_cache", None)

    @property
    def canonical_key(self) -> tuple[int, int, tuple[int, ...], _ImmutableByteChunks]:
        """The hashable identity (n_cols, rank, pivots, packed RREF bytes), cached on first use.

        Its bytes are independent of host byte order and NumPy's default packbits order.
        """
        key = self._canonical_key_cache
        if key is None:
            key = _canonical_key(self.n_cols, self.pivots, self._packed_basis_storage, check=self._check)
            object.__setattr__(self, "_canonical_key_cache", key)
        return key

    @property
    def basis(self) -> np.ndarray:
        """Return a read-only basis that cannot mutate the stored factor.

        The returned array is always detached. Undoing its NumPy write flag or
        changing its shape/dtype metadata therefore cannot change membership,
        canonical identity, or a later public basis snapshot.
        """
        storage = self._basis_storage
        if storage is not None:
            return storage.public_array(check=self._check)
        packed = self._packed_basis_storage.copy(check=self._check)
        basis = unpack_rows(
            packed,
            column_count=self.n_cols,
            check=self._check,
        )
        basis.flags.writeable = False
        return basis

    def _basis_for_internal_use(self) -> np.ndarray:
        """Return dense basis data for package internals without public aliasing."""
        storage = self._basis_storage
        if storage is not None and storage.array is not None:
            return storage.array
        return self.basis

    def contains_many(self, rows: np.ndarray) -> np.ndarray:
        """Vectorise row-space membership with bounded packed scratch."""
        dense = _as_binary_matrix(rows, name="rows", copy=False, check=self._check)
        if int(dense.shape[1]) != self.n_cols:
            raise ValueError(f"rows column count {dense.shape[1]} != row-space column count {self.n_cols}")
        return self._contains_dense_many_validated(dense)

    def _contains_dense_many_validated(self, dense: np.ndarray) -> np.ndarray:
        """Check a shape-validated dense batch without repeating its boundary scan."""
        result = np.zeros(int(dense.shape[0]), dtype=bool)
        batch_rows = self.max_batch_rows
        if self._check is not None:
            packed_words = max(1, (self.n_cols + 63) // 64)
            batch_rows = max(1, min(batch_rows, CHECK_CHUNK_VALUES // packed_words))
        for start in range(0, int(dense.shape[0]), batch_rows):
            if self._check is not None:
                self._check()
            stop = min(start + batch_rows, int(dense.shape[0]))
            packed = pack_rows(dense[start:stop], check=self._check)
            result[start:stop] = _contains_packed_many(
                packed,
                packed_basis=self._packed_basis_storage,
                pivots=self.pivots,
                check=self._check,
            )
        if self._check is not None:
            self._check()
        return result


__all__ = ["GF2RowSpace", "PackedIntRowSpace"]
