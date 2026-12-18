"""Strict public binary-matrix input and file-format helpers.

This module owns public matrix coercion and parsing. Inputs are
binary by validation: values outside `{0, 1}` raise `ValueError` and are
never reduced modulo two implicitly.
"""

from __future__ import annotations

import functools
import io
import json
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    import zipfile

    from .types import LoadedCode

_VALIDATION_CHUNK_VALUES = 1 << 18


def _is_scipy_sparse(matrix: object) -> bool:
    """Return whether an object is a SciPy sparse instance without importing SciPy for dense inputs."""
    if not any(base.__module__.startswith("scipy.sparse") for base in type(matrix).__mro__):
        return False
    try:
        from scipy import sparse  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - requires an orphaned sparse instance
        raise ImportError("SciPy is required to pass a sparse matrix; install autkit with scipy") from exc
    return bool(sparse.issparse(matrix))


def _bin_sparse_csr(matrix: object) -> Any:
    """Return a canonical binary CSR copy without constructing a dense matrix.

    Values outside `{0, 1}` (after duplicate coordinates are summed) raise
    `ValueError`.
    """
    if not _is_scipy_sparse(matrix):
        raise TypeError("matrix must be a SciPy sparse matrix")
    validated: Any = _validate_binary_matrix_input(matrix, materialize_dense=False)
    csr = validated.tocsr(copy=True)
    csr.data = np.asarray(csr.data, dtype=np.uint8)
    csr.eliminate_zeros()
    csr.sort_indices()
    return csr


def as_bin_matrix(matrix: object, *, dtype: Any = np.int8) -> np.ndarray:
    """Return one owned dense 2D binary matrix, accepting optional SciPy sparse input.

    Values outside `{0, 1}` raise `ValueError`; there is no modulo-two
    reduction. `dtype=None` keeps the input dtype.
    """
    source = _validate_binary_matrix_input(matrix, materialize_dense=False)
    if _is_scipy_sparse(source):
        dense = np.asarray(source.toarray())
        target = dense.dtype if dtype is None else np.dtype(dtype)
        if dense.dtype == target and dense.flags.owndata and dense.flags.c_contiguous:
            return dense
        return np.array(dense, dtype=target, copy=True, order="C")
    target_dtype = source.dtype if dtype is None else np.dtype(dtype)
    return np.array(source, dtype=target_dtype, copy=True, order="C")


def _binary_value_error(value: object, *, label: str) -> ValueError:
    """Return a compact error identifying the first non-binary values."""
    array = np.asarray(value)
    examples: list[str] = []
    for start in range(0, int(array.size), _VALIDATION_CHUNK_VALUES):
        chunk = np.asarray(
            array.flat[start : start + _VALIDATION_CHUNK_VALUES],
        )
        try:
            valid = np.asarray((chunk == 0) | (chunk == 1), dtype=bool)
        except (TypeError, ValueError):
            valid = np.zeros(chunk.shape, dtype=bool)
        for index in np.flatnonzero(~valid.reshape(-1)):
            examples.append(repr(chunk.reshape(-1)[int(index)]))
            if len(examples) >= 4:
                break
        if len(examples) >= 4:
            break
    suffix = f"; examples: {', '.join(examples)}" if examples else ""
    return ValueError(f"{label} must contain only binary 0/1 values{suffix}")


def _binary_values_valid(value: np.ndarray) -> bool:
    """Return strict binary membership with bounded temporary memory."""
    if not int(value.size) or value.dtype.kind == "b":
        return True
    if value.dtype.kind in {"i", "u"}:
        return bool(np.min(value) >= 0 and np.max(value) <= 1)
    for start in range(0, int(value.size), _VALIDATION_CHUNK_VALUES):
        chunk = np.asarray(
            value.flat[start : start + _VALIDATION_CHUNK_VALUES],
        )
        try:
            valid = np.asarray((chunk == 0) | (chunk == 1), dtype=bool)
        except (TypeError, ValueError):
            return False
        if valid.shape != chunk.shape or not bool(np.all(valid)):
            return False
    return True


def _validated_dense_binary_view(
    value: object,
    *,
    allow_1d_row: bool = False,
    label: str = "binary matrix",
) -> np.ndarray:
    """Validate a dense binary input and return a non-owning view when possible."""
    source = np.asarray(value)
    if source.ndim == 1 and allow_1d_row:
        source = source.reshape(1, -1)
    if source.ndim != 2:
        raise ValueError(f"{label} must be 2D; got shape {source.shape}")
    if not _binary_values_valid(source):
        raise _binary_value_error(source, label=label)
    return source


def _packable_binary_rows(value: object) -> np.ndarray:
    """Validated 0/1 rows ready for `np.packbits`, copied only when needed.

    Dense integer and bool arrays are validated in place and returned as is;
    other dense dtypes (float, object) convert once; sparse and non-array
    inputs go through `as_bin_matrix`.
    """
    if not isinstance(value, np.ndarray):
        return as_bin_matrix(value)
    view = _validated_dense_binary_view(value)
    return view if view.dtype.kind in "biu" else view.astype(np.uint8)


def coerce_binary_matrix(
    value: object,
    *,
    allow_1d_row: bool = False,
) -> np.ndarray:
    """Return an owned contiguous `int8` binary matrix.

    Values outside `{0, 1}` raise `ValueError`. One-dimensional rows are
    rejected unless the caller explicitly opts in with `allow_1d_row=True`.
    """
    if _is_scipy_sparse(value):
        sparse_value: Any = _validate_binary_matrix_input(value, materialize_dense=False)
        return np.ascontiguousarray(sparse_value.toarray(), dtype=np.int8)
    source = _validated_dense_binary_view(
        value,
        allow_1d_row=allow_1d_row,
        label="binary matrix",
    )
    return np.array(source, dtype=np.int8, copy=True, order="C")


def _validate_binary_matrix_input(
    value: object,
    *,
    materialize_dense: bool = True,
) -> Any:
    """Validate an engine input while preserving a SciPy sparse layout.

    Canonical sparse matrices are validated without copying or densifying.
    Noncanonical matrices are copied at sparse-storage scale and duplicate
    coordinates are summed before validation. Dense inputs are validated in
    place and copied to C-contiguous `int8` when `materialize_dense` is true.
    """
    if not _is_scipy_sparse(value):
        source = _validated_dense_binary_view(value, label="binary matrix")
        if not materialize_dense:
            return source
        return np.array(source, dtype=np.int8, copy=True, order="C")
    sparse_value: Any = value
    shape = tuple(int(part) for part in sparse_value.shape)
    if len(shape) != 2:
        raise ValueError(f"binary matrix must be 2D; got shape {shape}")
    if sparse_value.format not in {"csr", "csc", "coo"}:
        sparse_value = sparse_value.tocoo(copy=False)
    if sparse_value.format in {"csr", "csc"}:
        sparse_value.check_format(full_check=True)
    raw_data = np.asarray(sparse_value.data)
    if not _binary_values_valid(raw_data):
        raise _binary_value_error(raw_data, label="binary matrix")
    if bool(getattr(sparse_value, "has_canonical_format", False)):
        return sparse_value
    # Widen before duplicate-coordinate summation so many binary entries
    # cannot wrap in a narrow sparse dtype and masquerade as 0 or 1.
    prepared: Any = sparse_value.astype(np.int64, copy=True)
    prepared.sum_duplicates()
    data = np.asarray(prepared.data)
    if not _binary_values_valid(data):
        raise _binary_value_error(data, label="binary matrix")
    return prepared.astype(np.int8, copy=False)


def _data_lines(text: object) -> list[str]:
    """Return nonempty, non-comment matrix text lines."""
    return [
        line.strip() for line in str(text).splitlines() if line.strip() and not line.lstrip().startswith(("#", "%"))
    ]


def _parse_headerless_rows(
    lines: list[str],
    *,
    strip_separators: bool,
) -> np.ndarray:
    """Parse already-filtered headerless rows."""
    rows: list[list[int]] = []
    for raw_line in lines:
        line = raw_line.replace("|", "") if strip_separators else raw_line
        tokens = line.replace(",", " ").split()
        if len(tokens) == 1 and tokens[0] and set(tokens[0]).issubset({"0", "1"}):
            rows.append([int(char) for char in tokens[0]])
            continue
        parsed: list[int] = []
        for token in tokens:
            try:
                number = int(token)
            except ValueError as exc:
                raise ValueError(f"invalid binary matrix token {token!r}") from exc
            if number not in (0, 1):
                raise ValueError(f"binary matrix text must contain only 0/1 values; got {token!r}")
            parsed.append(number)
        rows.append(parsed)
    if not rows:
        return np.zeros((0, 0), dtype=np.int8)
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("inconsistent binary matrix row lengths")
    return np.asarray(rows, dtype=np.int8)


def _header_shape(line: str) -> tuple[int, int] | None:
    """The `(rows, cols)` of a two-integer header line, or `None`."""
    tokens = line.replace(",", " ").split()
    if len(tokens) != 2:
        return None
    try:
        rows, cols = (int(token) for token in tokens)
    except ValueError:
        return None
    return (rows, cols) if rows >= 0 and cols >= 0 else None


def parse_binary_matrix_text(
    text: object,
    *,
    strip_separators: bool = False,
) -> np.ndarray:
    """Parse strict binary matrix text: one row per line, optionally after a header.

    Rows are written as `0101` or `0 1 0 1` (commas also separate);
    blank lines and lines starting with `#` or `%` are skipped. An optional
    first line of two integers `<rows> <cols>` is a header when the rows
    below it have exactly that shape. `strip_separators=True` also accepts
    compact block rows such as `101|011`.
    """
    lines = _data_lines(text)
    shape = _header_shape(lines[0]) if len(lines) > 1 else None
    if shape is not None:
        try:
            body = _parse_headerless_rows(lines[1:], strip_separators=strip_separators)
        except ValueError:
            body = None
        if body is not None and body.shape == shape:
            return body
        try:
            return _parse_headerless_rows(lines, strip_separators=strip_separators)
        except ValueError:
            if body is None:
                raise
            raise ValueError(
                f"matrix header '{shape[0]} {shape[1]}' does not match the "
                f"{body.shape[0]}x{body.shape[1]} rows below it"
            ) from None
    return _parse_headerless_rows(lines, strip_separators=strip_separators)


def _read_alist_matrix(path: str | Path) -> np.ndarray:
    """Read a binary parity-check matrix in MacKay ALIST format."""
    source = Path(path)
    lines: list[list[int]] = []
    with source.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith(("#", "%")):
                continue
            try:
                lines.append([int(token) for token in line.split()])
            except ValueError as exc:
                raise ValueError(f"invalid integer in alist file: {source}") from exc
    if len(lines) < 4 or len(lines[0]) != 2:
        raise ValueError(f"invalid alist header: {source}")
    columns, rows = (int(value) for value in lines[0])
    if columns < 0 or rows < 0:
        raise ValueError(f"invalid negative alist dimensions: {source}")
    adjacency_start = 4
    if len(lines) < adjacency_start + columns:
        raise ValueError(f"alist missing column adjacency section: {source}")
    matrix = np.zeros((rows, columns), dtype=np.int8)
    for column in range(columns):
        for raw_row in lines[adjacency_start + column]:
            row = int(raw_row)
            if row <= 0:
                continue
            if row > rows:
                raise ValueError(f"row index out of range in {source}: {row}>{rows}")
            matrix[row - 1, column] = 1
    return matrix


def _read_mtx_coordinates(path: Path) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a Matrix Market `coordinate integer|pattern general` file.

    Returns:
        `(rows, cols, row_index, col_index, values)` with zero-based indices.
        A coordinate listed more than once keeps its last value.

    Raises:
        ValueError: If the banner names another format, field or symmetry, an
            entry line has the wrong number of fields, or an index lies
            outside the declared shape.
    """
    text_lines = path.read_text(encoding="utf-8").splitlines()
    banner = text_lines[0].split() if text_lines else []
    if (
        len(banner) != 5
        or banner[0] != "%%MatrixMarket"
        or [token.lower() for token in banner[1:3]] != ["matrix", "coordinate"]
        or banner[3].lower() not in {"integer", "pattern"}
        or banner[4].lower() != "general"
    ):
        raise ValueError(
            f"unsupported Matrix Market header in {path}: expected "
            "'%%MatrixMarket matrix coordinate integer|pattern general'"
        )
    width = 2 if banner[3].lower() == "pattern" else 3
    lines = [line.split() for line in text_lines[1:] if line.strip() and not line.startswith("%")]
    if not lines or len(lines[0]) != 3:
        raise ValueError(f"invalid Matrix Market size line in {path}")
    rows, cols, entry_count = (int(token) for token in lines[0])
    if rows < 0 or cols < 0 or entry_count < 0 or len(lines) - 1 != entry_count:
        raise ValueError(f"invalid Matrix Market shape or entry count in {path}")
    if any(len(fields) != width for fields in lines[1:]):
        raise ValueError(f"Matrix Market entries in {path} must have {width} fields")
    entries = np.asarray(lines[1:], dtype=np.int64).reshape(-1, width)
    row_index = entries[:, 0] - 1
    col_index = entries[:, 1] - 1
    if bool(np.any((row_index < 0) | (row_index >= rows) | (col_index < 0) | (col_index >= cols))):
        raise ValueError(f"Matrix Market entry index outside the declared {rows}x{cols} shape in {path}")
    values = np.ones(len(entries), dtype=np.int64) if width == 2 else entries[:, 2]
    # The last occurrence of a repeated coordinate wins, as in a dense assignment.
    order = np.lexsort((col_index, row_index))
    last = np.ones(len(order), dtype=bool)
    last[:-1] = (row_index[order[:-1]] != row_index[order[1:]]) | (col_index[order[:-1]] != col_index[order[1:]])
    keep = np.sort(order[last])
    return rows, cols, row_index[keep], col_index[keep], values[keep]


def _read_mtx_matrix(path: Path) -> np.ndarray:
    """Read a Matrix Market `coordinate integer|pattern general` file of binary entries.

    Raises:
        ValueError: If the header or an entry is malformed, or a value is not 0 or 1.
    """
    rows, cols, row_index, col_index, values = _read_mtx_coordinates(path)
    if not _binary_values_valid(values):
        raise _binary_value_error(values, label="binary matrix")
    matrix = np.zeros((rows, cols), dtype=np.int8)
    matrix[row_index, col_index] = values
    return matrix


def _read_mtx_sparse(path: Path) -> Any:
    """Read the same Matrix Market file as `_read_mtx_matrix` into a canonical binary CSR matrix.

    No dense matrix is built.

    Raises:
        ValueError: If the header or an entry is malformed, or a value is not 0 or 1.
    """
    from scipy import sparse

    rows, cols, row_index, col_index, values = _read_mtx_coordinates(path)
    if not _binary_values_valid(values):
        raise _binary_value_error(values, label="binary matrix")
    nonzero = values != 0
    data = np.ones(int(np.count_nonzero(nonzero)), dtype=np.uint8)
    csr = sparse.csr_matrix((data, (row_index[nonzero], col_index[nonzero])), shape=(rows, cols))
    csr.sort_indices()
    return csr


def read_binary_matrix_file(path: str | Path) -> np.ndarray:
    """Read one strict binary matrix file.

    Supported formats are `.npy`, `.alist`, Matrix Market coordinate
    `.mtx`, native `.bmat`, and any other suffix as text in the
    `parse_binary_matrix_text` convention (rows, optional
    `<rows> <cols>` header).
    """
    source = Path(path).expanduser()
    suffix = source.suffix.lower()
    if suffix == ".npy":
        return coerce_binary_matrix(np.load(source, allow_pickle=False))
    if suffix == ".alist":
        return _read_alist_matrix(source)
    if suffix == ".mtx":
        return _read_mtx_matrix(source)
    if suffix == ".bmat":
        from .runtime.matrix_runtime_io import try_read_matrix_binary

        matrix = try_read_matrix_binary(str(source))
        if matrix is None:
            if not source.exists():
                raise FileNotFoundError(source)
            raise ValueError(f"invalid .bmat matrix file: {source}")
        return matrix
    return parse_binary_matrix_text(source.read_text(encoding="utf-8"))


_CODE_MATRIX_SUFFIXES = frozenset({".npy", ".mtx", ".alist", ".bmat"})


@functools.lru_cache(maxsize=16)
def _family_meta(meta_path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta


@functools.lru_cache(maxsize=4)
def _packed_family(archive: Path) -> tuple[zipfile.ZipFile, dict[str, np.ndarray], threading.Lock]:
    """In-memory ZipFile and lazy decoded-array cache for one packed family archive."""
    import zipfile  # only a packed family needs it

    zf = zipfile.ZipFile(io.BytesIO(archive.read_bytes()))
    return zf, {}, threading.Lock()


def _packed_family_case(archive: Path, name: str) -> np.ndarray | None:
    """Return one case matrix from a packed family archive, decoding on first access."""
    zf, cache, lock = _packed_family(archive)
    arr = cache.get(name)
    if arr is not None:
        return arr
    entry = f"{name}.npy"
    with lock:
        arr = cache.get(name)
        if arr is not None:
            return arr
        if entry not in zf.NameToInfo:
            return None
        arr = coerce_binary_matrix(np.load(io.BytesIO(zf.read(entry)), allow_pickle=False))
        arr.setflags(write=False)
        cache[name] = arr
        return arr


def load_code(path: str | os.PathLike[str]) -> LoadedCode:
    """Load a corpus case as a dictionary of matrices and circuit paths.

    Args:
        path: Case directory (`.npy`, `.mtx`, `.alist`, `.bmat`, `.stim` files),
            family alias or packed-family case path.

    Returns:
        Dictionary mapping role names (`h`, `g`, `hx`, `hz`, `lx`, `lz`, `s`) to
        binary NumPy arrays and `.stim` stems to `Path` objects.

    Raises:
        FileNotFoundError: No corpus directory or packed family exists at `path`.
        ValueError: The directory contains no code matrices.

    Example:
        >>> import autkit
        >>> code = autkit.load_code("codes/qgpu/n24_k8_d3")
        >>> result = autkit.find_code_automorphisms(code, kind="css")
    """
    case = Path(path).expanduser()
    if case.is_dir():
        roles: dict[str, np.ndarray | Path] = {}
        for item in sorted(case.iterdir()):
            if item.suffix in _CODE_MATRIX_SUFFIXES:
                roles[item.stem] = read_binary_matrix_file(item)
            elif item.suffix == ".stim":
                roles[item.stem] = item
        if not roles:
            raise ValueError(f"no code matrices in {case}")
        return cast("LoadedCode", roles)
    meta_path = case.parent / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"no code directory or packed family case at {case}")
    meta = _family_meta(meta_path.resolve())
    alias = meta.get("aliases", {}).get(case.name)
    if alias is not None:
        return load_code(case.parent.parent / alias)
    container = meta.get("container")
    if not container:
        raise FileNotFoundError(f"no case {case.name!r} in {case.parent}")
    arr = _packed_family_case((case.parent / container).resolve(), case.name)
    if arr is None:
        raise FileNotFoundError(f"no case {case.name!r} in {case.parent / container}")
    return cast("LoadedCode", {meta.get("container_role", "s"): arr.copy()})


_MATRIX_TEXT_CHARACTERS = frozenset("01|, \t")


def _single_line(value: object) -> str | None:
    """The stripped text of a one-line `str`/path, or `None` for other values."""
    if not isinstance(value, (str, os.PathLike)):
        return None
    text = str(value).strip()
    return None if "\n" in text or "\r" in text else text


def _missing_path(value: object) -> str | None:
    """The one-line text of `value` when it can only be a path and names nothing on disk, else `None`."""
    line = _single_line(value)
    if not line:
        return None
    try:
        exists = Path(line).expanduser().exists()
    except OSError:
        exists = False
    if exists or not (isinstance(value, os.PathLike) or not set(line).issubset(_MATRIX_TEXT_CHARACTERS)):
        return None
    return line


def _is_code_path(value: object) -> bool:
    """Whether `value` names a code `load_code` reads: a directory or a packed-family case."""
    text = _single_line(value)
    if not text:
        return False
    path = Path(text).expanduser()
    try:
        return path.is_dir() or (not path.exists() and (path.parent / "meta.json").is_file())
    except OSError:
        return False


def _resolve_binary_matrix_input(
    value: object,
    *,
    allow_none: bool = False,
) -> np.ndarray:
    """Resolve an array, a matrix file path or inline matrix text to one binary matrix.

    Paths and text use the `read_binary_matrix_file` and
    `parse_binary_matrix_text` conventions. A one-line string that is
    neither an existing file nor matrix text is reported as a missing file.
    """
    if value is None:
        if allow_none:
            return np.zeros((0, 0), dtype=np.int8)
        raise TypeError("binary matrix input cannot be None")
    if not isinstance(value, (str, os.PathLike)):
        return coerce_binary_matrix(value, allow_1d_row=True)
    text = str(value).strip()
    if not text:
        return np.zeros((0, 0), dtype=np.int8)
    line = _single_line(value)
    if line is not None:
        path = Path(line).expanduser()
        try:
            is_file = path.is_file()
        except OSError:
            is_file = False
        if is_file:
            return read_binary_matrix_file(path)
        if path.is_dir():
            raise ValueError(f"{line} is a directory but holds no code; expected a matrix file or a code directory")
        if isinstance(value, os.PathLike) or not set(line).issubset(_MATRIX_TEXT_CHARACTERS):
            raise FileNotFoundError(f"matrix file not found: {line}")
    return parse_binary_matrix_text(text, strip_separators=True)


def _code_matrix(code: dict[str, Any]) -> np.ndarray:
    """The generator rows of the code a `load_code` dictionary names.

    `g` is used as is, `h` gives its kernel basis (the code it checks) and
    `s` the `[X|Z]` stabilizer rows. A CSS dictionary names two matrices,
    so it is refused.
    """
    if "g" in code:
        return coerce_binary_matrix(code["g"])
    if "h" in code:
        from .quantum.css_code import gf2_kernel_basis

        checks = coerce_binary_matrix(code["h"])
        return gf2_kernel_basis(checks, width=int(checks.shape[1]))
    if "s" in code:
        return coerce_binary_matrix(code["s"])
    roles = sorted(key for key in code if key != "circuit")
    raise ValueError(
        f"a code with roles {roles} has no single binary matrix; pass the matrices this function takes explicitly"
    )


def _sparse_mtx_path(value: object) -> Path | None:
    """The Matrix Market file `value` names when SciPy can hold it sparsely, else `None`."""
    line = _single_line(value)
    if not line or not line.lower().endswith(".mtx"):
        return None
    path = Path(line).expanduser()
    try:
        if not path.is_file():
            return None
        import scipy.sparse  # type: ignore[import-untyped]  # noqa: F401
    except (ImportError, OSError):
        return None
    return path


def _resolve_code_matrix(value: object, *, sparse_mtx: bool = False) -> Any:
    """Resolve one matrix argument given as a code or as a matrix.

    A `load_code` dictionary, a code directory or a packed-family case
    path gives the code's generator rows (`_code_matrix`); a matrix file
    path or inline text gives that matrix. Arrays and sparse matrices are
    returned unchanged for the caller's own validation.

    `sparse_mtx=True` reads a Matrix Market file path into a canonical
    SciPy CSR matrix instead of a dense array when SciPy is installed.
    """
    if isinstance(value, Mapping):
        return _code_matrix(dict(value))
    if _is_code_path(value):
        return _code_matrix(dict(load_code(cast(str, value))))
    if sparse_mtx:
        mtx_path = _sparse_mtx_path(value)
        if mtx_path is not None:
            return _read_mtx_sparse(mtx_path)
    if isinstance(value, (str, os.PathLike)):
        return _resolve_binary_matrix_input(value)
    return value


__all__ = [
    "coerce_binary_matrix",
    "load_code",
    "parse_binary_matrix_text",
    "read_binary_matrix_file",
]
