"""Pack binary rows into little-endian 64-bit words.

Column c is bit c % 64 of word c // 64.
Python algebra, native kernels and .bmat transport share this layout.
Chunked conversions can poll an optional deadline check.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

import numpy as np

DEFAULT_BATCH_ROWS: Final = 4096
CHECK_CHUNK_VALUES: Final = 1 << 20
LITTLE_U64: Final = np.dtype("<u8")

DeadlineCheck = Callable[[], None]


# Elements per chunk of the NumPy 1.26 popcount fallback: its scratch is two
# chunks of the input's width, whatever the input size.
POPCOUNT_FALLBACK_CHUNK = 1 << 16


def popcount_fallback_scratch_bytes(itemsize: int) -> int:
    """Scratch bytes `bitwise_population_count` holds besides its `uint8` output.

    `np.bitwise_count` (NumPy 2) needs none; the NumPy 1.26 fallback holds
    two chunks.
    """
    return 0 if callable(getattr(np, "bitwise_count", None)) else 2 * POPCOUNT_FALLBACK_CHUNK * int(itemsize)


def bitwise_population_count(values: object) -> np.ndarray:
    """Per-element popcounts as `uint8`, like `np.bitwise_count` (NumPy 1.26 and newer).

    The NumPy 1.26 fallback works chunk by chunk in two bounded scratch
    arrays (`popcount_fallback_scratch_bytes`).
    """
    native = getattr(np, "bitwise_count", None)
    if callable(native):
        return np.asarray(native(values))
    source = np.asarray(values)
    if source.dtype.kind != "u":
        raise TypeError("population count expects an unsigned integer array")
    out = np.empty(source.shape, dtype=np.uint8)
    flat_in = source.reshape(-1)
    flat_out = out.reshape(-1)
    byte_width = int(source.dtype.itemsize)
    dtype = source.dtype

    def constant(byte: bytes) -> np.ndarray:
        return np.asarray(int.from_bytes(byte * byte_width, "little"), dtype=dtype)

    mask1, mask2, mask4, byte_sum = constant(b"\x55"), constant(b"\x33"), constant(b"\x0f"), constant(b"\x01")
    work = np.empty(min(int(flat_in.size), POPCOUNT_FALLBACK_CHUNK), dtype=dtype)
    temporary = np.empty_like(work)
    for start in range(0, int(flat_in.size), POPCOUNT_FALLBACK_CHUNK):
        stop = min(int(flat_in.size), start + POPCOUNT_FALLBACK_CHUNK)
        w, t = work[: stop - start], temporary[: stop - start]
        w[:] = flat_in[start:stop]
        np.right_shift(w, 1, out=t)
        t &= mask1
        w -= t
        np.bitwise_and(w, mask2, out=t)
        w >>= 2
        w &= mask2
        w += t
        np.right_shift(w, 4, out=t)
        w += t
        w &= mask4
        w *= byte_sum
        w >>= 8 * byte_width - 8
        flat_out[start:stop] = w
    return out


def pack_rows(
    rows: np.ndarray,
    *,
    check: DeadlineCheck | None = None,
) -> np.ndarray:
    """Pack dense rows using little-endian bits within little-endian words."""
    row_count, column_count = rows.shape
    byte_count = (int(column_count) + 7) // 8
    word_count = (int(column_count) + 63) // 64
    if word_count == 0:
        return np.zeros((int(row_count), 0), dtype=LITTLE_U64)
    padded_byte_count = word_count * 8
    if check is None:
        packed_bytes = np.packbits(rows, axis=1, bitorder="little")
        if byte_count != padded_byte_count:
            # Zero padding to whole words; a plain copy, since np.pad's general setup dominates small packs.
            padded = np.zeros((int(row_count), padded_byte_count), dtype=np.uint8)
            padded[:, :byte_count] = packed_bytes
            packed_bytes = padded
        return np.ascontiguousarray(packed_bytes).view(LITTLE_U64).reshape(int(row_count), word_count)

    packed_bytes = np.zeros((int(row_count), padded_byte_count), dtype=np.uint8)
    column_chunk = 8192
    row_chunk = max(1, min(DEFAULT_BATCH_ROWS, CHECK_CHUNK_VALUES // max(1, column_chunk)))
    for row_start in range(0, int(row_count), row_chunk):
        row_stop = min(int(row_count), row_start + row_chunk)
        for column_start in range(0, int(column_count), column_chunk):
            check()
            column_stop = min(int(column_count), column_start + column_chunk)
            byte_start = column_start // 8
            packed = np.packbits(
                rows[row_start:row_stop, column_start:column_stop],
                axis=1,
                bitorder="little",
            )
            packed_bytes[row_start:row_stop, byte_start : byte_start + int(packed.shape[1])] = packed
    check()
    return np.ascontiguousarray(packed_bytes).view(LITTLE_U64).reshape(int(row_count), word_count)


def packed_column_block(words: np.ndarray, start: int, width: int) -> np.ndarray:
    """Columns `[start, start + width)` of packed rows, shifted to column 0.

    Returns `(rows, ceil(width / 64))` little-endian words whose bits past
    `width` are zero.
    """
    rows = int(words.shape[0])
    out_words = (int(width) + 63) // 64
    out = np.zeros((rows, out_words), dtype=LITTLE_U64)
    source_words = int(words.shape[1])
    first_word, shift = divmod(int(start), 64)
    for target in range(out_words):
        index = first_word + target
        if index >= source_words:
            break
        out[:, target] = words[:, index] >> np.uint64(shift)
        if shift and index + 1 < source_words:
            out[:, target] |= words[:, index + 1] << np.uint64(64 - shift)
    tail = int(width) % 64
    if tail and out_words:
        out[:, -1] &= np.uint64((1 << tail) - 1)
    return out


def packed_hconcat(blocks: tuple[np.ndarray, ...] | list[np.ndarray], width: int) -> np.ndarray:
    """Join packed column blocks of `width` columns each side by side.

    Each block is `(rows, ceil(width / 64))` little-endian words with no bit
    set past `width` (as `packed_column_block` returns); block `k` becomes
    columns `[k * width, (k + 1) * width)` of the result.
    """
    rows = int(blocks[0].shape[0]) if blocks else 0
    out_words = (int(width) * len(blocks) + 63) // 64
    out = np.zeros((rows, out_words), dtype=LITTLE_U64)
    for k, block in enumerate(blocks):
        first_word, shift = divmod(k * int(width), 64)
        for j in range(int(block.shape[1])):
            target = first_word + j
            if target >= out_words:
                break
            out[:, target] |= block[:, j] << np.uint64(shift)
            if shift and target + 1 < out_words:
                out[:, target + 1] |= block[:, j] >> np.uint64(64 - shift)
    return out


class PackedRows:
    """GF(2) rows held as little-endian 64-bit words (the `.bmat` row layout).

    `words` is a C-contiguous `(rows, ceil(cols / 64))` `<u8` array whose
    bits past `cols` are zero. Row selection (`rows[index]`) returns packed
    rows; `dense` decodes to `int8` once, for a consumer that needs
    dense rows.
    """

    __slots__ = ("cols", "words")
    ndim = 2

    def __init__(self, words: np.ndarray, cols: int) -> None:
        words = np.ascontiguousarray(words, dtype=LITTLE_U64)
        if words.ndim != 2 or int(words.shape[1]) != (int(cols) + 63) // 64:
            raise ValueError(f"packed rows of shape {words.shape} do not hold {int(cols)} columns")
        self.words = words
        self.cols = int(cols)

    @classmethod
    def from_dense(cls, rows: np.ndarray) -> PackedRows:
        """Pack validated dense 0/1 rows."""
        return cls(pack_rows(rows), int(rows.shape[1]))

    @classmethod
    def from_untrusted_words(cls, words: np.ndarray, cols: int) -> PackedRows:
        """Adopt words read across a trust boundary, rejecting set padding bits."""
        packed = cls(words, cols)
        tail = int(cols) % 64
        if tail and int(packed.words.shape[0]) and bool(np.any(packed.words[:, -1] >> np.uint64(tail))):
            raise ValueError("packed rows have bits set past the column count")
        return packed

    @classmethod
    def empty(cls, cols: int) -> PackedRows:
        """Zero rows of `cols` columns."""
        return cls(np.zeros((0, (int(cols) + 63) // 64), dtype=LITTLE_U64), cols)

    @classmethod
    def concat(cls, parts: list[PackedRows], cols: int) -> PackedRows:
        """Stack packed blocks of the same width in order."""
        if any(int(part.cols) != int(cols) for part in parts):
            raise ValueError("packed blocks have different column counts")
        if len(parts) == 1:
            return parts[0]
        if not parts:
            return cls.empty(cols)
        return cls(np.concatenate([part.words for part in parts]), cols)

    @property
    def shape(self) -> tuple[int, int]:
        """`(rows, cols)`, as for a dense matrix."""
        return int(self.words.shape[0]), self.cols

    def __len__(self) -> int:
        return int(self.words.shape[0])

    def __array__(self, *_args: object, **_kwargs: object) -> np.ndarray:
        raise TypeError("packed rows are not a dense array; decode them with dense()")

    def __getitem__(self, index: object) -> PackedRows:
        """Rows selected by a slice, integer array or boolean mask."""
        if isinstance(index, tuple):
            raise IndexError("packed rows select rows only; columns are bits, not array axes")
        selected = self.words[index]  # type: ignore[call-overload]
        if selected.ndim != 2:
            raise IndexError("packed row selection must keep the row axis")
        return PackedRows(selected, self.cols)

    def byte_rows(self) -> np.ndarray:
        """`uint8` view of the words: one little-endian `np.packbits` row per row, zero padded."""
        return self.words.view(np.uint8).reshape(len(self), int(self.words.shape[1]) * 8)

    def void_keys(self) -> np.ndarray:
        """One `void` key per row, ordered bytewise like the canonical dedup."""
        width = int(self.words.shape[1]) * 8
        if width == 0:
            return np.zeros(len(self), dtype=np.dtype((np.void, 1)))
        return self.byte_rows().view(np.dtype((np.void, width))).reshape(-1)

    def dense(self) -> np.ndarray:
        """Decode to a new `int8` 0/1 matrix."""
        return unpack_rows(self.words, column_count=self.cols).view(np.int8)

    def nonzero(self) -> np.ndarray:
        """Boolean mask of the rows with a set bit."""
        return np.asarray(self.words.any(axis=1), dtype=bool)

    def hamming_weights(self) -> np.ndarray:
        """Per-row Hamming weight as `int64`."""
        if not len(self):
            return np.zeros(0, dtype=np.int64)
        return np.asarray(bitwise_population_count(self.words).sum(axis=1, dtype=np.int64), dtype=np.int64)

    def column_block(self, start: int, width: int) -> np.ndarray:
        """Words of columns `[start, start + width)`; see `packed_column_block`."""
        return packed_column_block(self.words, start, width)

    def prefix(self, cols: int) -> PackedRows:
        """The first `cols` columns."""
        return PackedRows(self.column_block(0, cols), cols)


def unpack_rows(
    packed: np.ndarray,
    *,
    column_count: int,
    check: DeadlineCheck | None = None,
) -> np.ndarray:
    """Unpack little-endian 64-bit row words into dense `uint8` rows."""
    if column_count == 0:
        return np.zeros((int(packed.shape[0]), 0), dtype=np.uint8)
    if packed.dtype != LITTLE_U64:
        packed = np.ascontiguousarray(packed, dtype=LITTLE_U64)
    byte_count = (int(column_count) + 7) // 8
    packed_bytes = packed.view(np.uint8).reshape(int(packed.shape[0]), int(packed.shape[1]) * 8)
    if check is None:
        return np.unpackbits(
            packed_bytes[:, :byte_count],
            axis=1,
            count=int(column_count),
            bitorder="little",
        ).astype(np.uint8, copy=False)

    row_count = int(packed.shape[0])
    out = np.empty((row_count, int(column_count)), dtype=np.uint8)
    byte_chunk = 1024
    row_chunk = max(1, min(DEFAULT_BATCH_ROWS, CHECK_CHUNK_VALUES // max(1, 8 * byte_chunk)))
    for row_start in range(0, row_count, row_chunk):
        row_stop = min(row_count, row_start + row_chunk)
        for byte_start in range(0, byte_count, byte_chunk):
            check()
            byte_stop = min(byte_count, byte_start + byte_chunk)
            column_start = byte_start * 8
            column_stop = min(int(column_count), byte_stop * 8)
            out[row_start:row_stop, column_start:column_stop] = np.unpackbits(
                packed_bytes[row_start:row_stop, byte_start:byte_stop],
                axis=1,
                count=column_stop - column_start,
                bitorder="little",
            )
    check()
    return out


def rows_to_ints(rows: np.ndarray) -> list[int]:
    """Read each dense 0/1 row as one Python integer, column `c` in bit `c`.

    Small GF(2) matrices are cheapest to reduce row by row on Python
    integers: one XOR or AND acts on a whole row. `rows` must be a 2D integer
    or boolean array of 0/1 values (nonzero entries read as 1).
    """
    packed = np.packbits(rows, axis=1, bitorder="little")
    width = int(packed.shape[1])
    if width == 0:
        return [0] * int(packed.shape[0])
    if width <= 8:
        # One 64-bit word per row: let NumPy produce the integers.
        words = np.zeros((int(packed.shape[0]), 8), dtype=np.uint8)
        words[:, :width] = packed
        values: list[int] = words.view(LITTLE_U64).ravel().tolist()
        return values
    data = packed.tobytes()
    return [int.from_bytes(data[start : start + width], "little") for start in range(0, len(data), width)]


def ints_to_rows(values: Sequence[int], column_count: int) -> np.ndarray:
    """Inverse of `rows_to_ints`: dense `uint8` rows of `column_count` columns.

    Bits at or above `column_count` must be clear.
    """
    width = (int(column_count) + 7) // 8
    if width <= 8:
        packed = np.array(values, dtype=LITTLE_U64).view(np.uint8).reshape(len(values), 8)
    else:
        data = b"".join(int(value).to_bytes(width, "little") for value in values)
        packed = np.frombuffer(data, dtype=np.uint8).reshape(len(values), width)
    return np.unpackbits(packed, axis=1, count=int(column_count), bitorder="little")
