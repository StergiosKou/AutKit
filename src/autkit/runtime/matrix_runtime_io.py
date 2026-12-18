"""Normalize binary matrices and encode native matrix transport files."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

from .._linalg.packing import PackedRows, pack_rows, unpack_rows
from ..matrix_io import _bin_sparse_csr, _is_scipy_sparse, _packable_binary_rows, as_bin_matrix

_BINARY_MATRIX_MAGIC = b"CBM1BMAT"
_BINARY_MATRIX_HEADER = struct.Struct("<8sQQQ")


def _shape_2d(matrix: object) -> tuple[int, int]:
    """Return a checked 2D shape without densifying a sparse operand."""
    shape = getattr(matrix, "shape", None)
    if shape is None:
        shape = np.asarray(matrix).shape
    if len(shape) != 2:
        raise ValueError("GF(2) matrix operands must be two-dimensional")
    return int(shape[0]), int(shape[1])


def path_prefers_binary_matrix(path: str) -> bool:
    """Return whether a path should use the compact binary `.bmat` transport."""
    return str(path).strip().lower().endswith(".bmat")


def pack_bin_matrix_words_sparse(matrix: object) -> np.ndarray:
    """Pack a SciPy sparse GF(2) matrix without constructing a dense matrix."""
    return _pack_csr_words(_bin_sparse_csr(matrix))


def _pack_csr_words(csr: Any) -> np.ndarray:
    """Pack a validated canonical binary CSR matrix."""
    rows, cols = (int(value) for value in csr.shape)
    words = (cols + 63) // 64
    packed = np.zeros((rows, words), dtype="<u8")
    if rows == 0 or words == 0 or int(csr.nnz) == 0:
        return packed

    columns = np.asarray(csr.indices, dtype=np.int64)
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    row_ids = np.repeat(np.arange(rows, dtype=np.int64), indptr[1:] - indptr[:-1])
    flat = row_ids * words + (columns >> 6)
    bits = np.left_shift(np.uint64(1), np.asarray(columns & 63, dtype=np.uint64))
    if flat.size > 1 and not bool(np.all(flat[1:] >= flat[:-1])):
        order = np.argsort(flat, kind="stable")
        flat = flat[order]
        bits = bits[order]
    starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
    packed.reshape(-1)[flat[starts]] = np.bitwise_or.reduceat(bits, starts)
    return packed


def unpack_bin_matrix_words(rows: int, cols: int, packed: object, *, dtype: Any = np.int8) -> np.ndarray:
    """Unpack little-endian 64-bit row words into one GF(2) matrix."""
    rows_i = int(rows)
    cols_i = int(cols)
    if rows_i <= 0:
        return np.zeros((0, max(0, cols_i)), dtype=dtype)
    if cols_i <= 0:
        return np.zeros((rows_i, 0), dtype=dtype)
    words = (cols_i + 63) // 64
    packed_words = np.ascontiguousarray(np.asarray(packed, dtype="<u8").reshape(rows_i, words))
    dense = unpack_rows(packed_words, column_count=cols_i)
    # 0/1 bytes are the same values as int8: reinterpret without copying.
    return dense.view(np.int8) if np.dtype(dtype) == np.dtype(np.int8) else dense.astype(dtype, copy=False)


def _matrix_shape_and_words(matrix: object) -> tuple[int, int, np.ndarray]:
    """Normalize once and pack a dense or sparse binary matrix; packed rows pass through."""
    if isinstance(matrix, PackedRows):
        return len(matrix), matrix.cols, matrix.words
    if _is_scipy_sparse(matrix):
        packed = pack_bin_matrix_words_sparse(matrix)
        rows, cols = _shape_2d(matrix)
    else:
        arr = _packable_binary_rows(matrix)
        rows, cols = arr.shape
        packed = pack_rows(arr)
    return int(rows), int(cols), packed


def write_matrix_binary(path: str, matrix: object) -> None:
    """Write one GF(2) matrix to the compact binary `.bmat` transport format."""
    rows, cols, packed = _matrix_shape_and_words(matrix)
    words = int(packed.shape[1])
    with open(path, "wb") as handle:
        handle.write(_BINARY_MATRIX_HEADER.pack(_BINARY_MATRIX_MAGIC, int(rows), int(cols), words))
        if rows > 0 and words > 0:
            handle.write(memoryview(np.ascontiguousarray(packed, dtype="<u8")).cast("B"))


def matrix_binary_blob(matrix: object) -> np.ndarray:
    """Return one in-memory `.bmat` payload suitable for native buffer transport."""
    rows, cols, packed = _matrix_shape_and_words(matrix)
    words = int(packed.shape[1])
    payload_bytes = int(rows) * words * 8
    out = np.empty(_BINARY_MATRIX_HEADER.size + payload_bytes, dtype=np.uint8)
    out[: _BINARY_MATRIX_HEADER.size] = np.frombuffer(
        _BINARY_MATRIX_HEADER.pack(_BINARY_MATRIX_MAGIC, int(rows), int(cols), words),
        dtype=np.uint8,
    )
    if payload_bytes:
        out[_BINARY_MATRIX_HEADER.size :] = np.asarray(packed, dtype="<u8").view(np.uint8).reshape(-1)
    return out


def _matrix_binary_blob_words(blob: object) -> tuple[int, np.ndarray]:
    """`(cols, words)` of one in-memory `.bmat` payload, viewed without a copy."""
    view = memoryview(blob).cast("B")  # type: ignore[arg-type]
    if view.nbytes < _BINARY_MATRIX_HEADER.size:
        raise ValueError("binary matrix blob is too small")
    magic, rows, cols, words = _BINARY_MATRIX_HEADER.unpack_from(view, 0)
    if magic != _BINARY_MATRIX_MAGIC:
        raise ValueError("binary matrix blob has invalid magic")
    rows_i = int(rows)
    cols_i = int(cols)
    words_i = int(words)
    expect_words = (cols_i + 63) // 64 if cols_i > 0 else 0
    if words_i != expect_words:
        raise ValueError("binary matrix blob has invalid word count")
    payload = view[_BINARY_MATRIX_HEADER.size :]
    expect_bytes = rows_i * words_i * 8
    if payload.nbytes != expect_bytes:
        raise ValueError("binary matrix blob has invalid payload length")
    return cols_i, np.frombuffer(payload, dtype="<u8", count=rows_i * words_i).reshape(rows_i, words_i)


def read_matrix_binary_blob_packed(blob: object) -> PackedRows:
    """Read one in-memory `.bmat` payload as packed rows, without decoding them."""
    cols, packed = _matrix_binary_blob_words(blob)
    return PackedRows.from_untrusted_words(packed, cols)


def _read_matrix_binary_words(path: str) -> tuple[int, np.ndarray] | None:
    """`(cols, words)` of one `.bmat` file, or `None` when it is not one."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(_BINARY_MATRIX_HEADER.size)
            if len(header) != _BINARY_MATRIX_HEADER.size:
                return None
            magic, rows, cols, words = _BINARY_MATRIX_HEADER.unpack(header)
            if magic != _BINARY_MATRIX_MAGIC:
                return None
            rows_i = int(rows)
            cols_i = int(cols)
            words_i = int(words)
            expect_words = (cols_i + 63) // 64 if cols_i > 0 else 0
            if words_i != expect_words:
                raise ValueError(f"invalid binary matrix word count in {path}")
            payload = handle.read()
    except OSError:
        return None
    expect_bytes = rows_i * words_i * 8
    if len(payload) != expect_bytes:
        raise ValueError(f"invalid binary matrix payload length in {path}")
    return cols_i, np.frombuffer(payload, dtype="<u8", count=rows_i * words_i).reshape(rows_i, words_i)


def try_read_matrix_binary(path: str, *, dtype: Any = np.int8) -> np.ndarray | None:
    """Read one `.bmat` file when present, otherwise return `None`."""
    read = _read_matrix_binary_words(path)
    if read is None:
        return None
    cols, packed = read
    return unpack_bin_matrix_words(int(packed.shape[0]), cols, packed, dtype=dtype)


def read_matrix_binary_packed(path: str) -> PackedRows:
    """Read one `.bmat` file as packed rows, without decoding them."""
    read = _read_matrix_binary_words(path)
    if read is None:
        raise ValueError(f"{path} is not a binary matrix file")
    cols, packed = read
    return PackedRows.from_untrusted_words(packed, cols)


def write_native_matrix(path: str, matrix: object, *, prefer_binary_suffix: bool = True) -> None:
    """Write one matrix in automorphisms text or `.bmat` format."""
    if prefer_binary_suffix and path_prefers_binary_matrix(path):
        write_matrix_binary(path, matrix)
        return
    arr = matrix.dense() if isinstance(matrix, PackedRows) else as_bin_matrix(matrix)
    rows, cols = arr.shape
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{rows} {cols}\n")
        for row in arr:
            handle.write(" ".join(str(int(value)) for value in row))
            handle.write("\n")


def read_native_matrix(path: str, *, dtype: Any = np.int8) -> np.ndarray:
    """Read automorphisms text or .bmat using the shared packing layout.

    A text header's row count must parse, but the body determines returned rows.
    """
    binary = try_read_matrix_binary(path, dtype=dtype)
    if binary is not None:
        return binary
    with open(path, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle.readlines() if line.strip()]
    if not lines:
        return np.zeros((0, 0), dtype=dtype)
    header = lines[0].split()
    if len(header) != 2:
        raise ValueError(f"invalid matrix header in {path}")
    int(header[0])  # the header row count must parse; the body defines the rows
    col_count = int(header[1])
    rows = []
    for line in lines[1:]:
        tokens = line.replace(",", " ").split()
        if len(tokens) == 0:
            continue
        if len(tokens) != col_count:
            raise ValueError(f"inconsistent row length in {path}")
        row = [int(token) for token in tokens]
        if any(value not in (0, 1) for value in row):
            raise ValueError(f"matrix in {path} must contain only binary 0/1 values")
        rows.append(row)
    if len(rows) == 0:
        return np.zeros((0, col_count), dtype=dtype)
    return np.asarray(rows, dtype=dtype)


def extract_last_json_object(text: str) -> dict[str, object]:
    """Return the last JSON object line from mixed log + payload stdout."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                raise ValueError("last JSON payload must be an object")
            return dict(obj)
    raise ValueError("No JSON payload found in process output")
