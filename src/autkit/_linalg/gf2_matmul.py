"""Exact GF(2) matrix products under a temporary-memory budget.

`gf2_matmul` and `gf2_matmul_is_zero` choose the native kernel, packed
popcount tiles, a float BLAS product or a sparse product from the operand
shapes and densities, and raise `GF2MatmulResourceError` before a kernel whose
temporaries exceed `max_temp_bytes`.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import numpy as np

from ..matrix_io import _bin_sparse_csr, _is_scipy_sparse, as_bin_matrix
from ..runtime._optional_imports import optional_native_package_module
from ..runtime.deadline import call_memory_budget, remaining_sec
from ..runtime.matrix_runtime_io import _shape_2d
from .packing import bitwise_population_count, pack_rows, popcount_fallback_scratch_bytes

_GF2_MATMUL_BLAS_INNER_MIN = 96


_GF2_MATMUL_BLAS_WORK_MIN = 4096


# Smallest temporary-byte cap without an explicit `max_temp_bytes`; a product
# that needs more may use a quarter of the call's memory budget.
_GF2_MATMUL_DEFAULT_MAX_TEMP_BYTES = 256 << 20


_GF2_MATMUL_PACKED_MAX_BLOCK = 128


_GF2_MATMUL_NATIVE_WORK_MIN = 1 << 15


_GF2_MATMUL_NATIVE_NARROW_INNER_MAX = 256


_GF2_MATMUL_NATIVE_NARROW_OUTPUT_CELLS = 1 << 10


_GF2_MATMUL_NATIVE_LARGE_OUTPUT_CELLS = 1 << 14


_GF2_MATMUL_NATIVE_SPARSE_OUTPUT_CELLS = 1 << 10


_GF2_MATMUL_NATIVE_VERY_SPARSE_OUTPUT_CELLS = 1 << 7


_GF2_MATMUL_NATIVE_SPARSE_DENSITY = 0.125


_GF2_MATMUL_NATIVE_VERY_SPARSE_DENSITY = 0.02


_GF2_MATMUL_NATIVE_ZERO_WORK_MIN = 1 << 15


# Bit operations per native call between call-deadline checks (about 10 ms).
_GF2_MATMUL_DEADLINE_CHUNK_OPS = 1 << 33


_GF2_NATIVE_UNCHECKED = object()


_gf2_native_module_cache: object | ModuleType | None = _GF2_NATIVE_UNCHECKED


class GF2MatmulResourceError(MemoryError):
    """The requested product cannot honor its function-owned temporary-byte cap."""


def _gf2_native_module() -> ModuleType | None:
    """Cache native GF(2) kernels when every required entry point is available."""
    global _gf2_native_module_cache
    if _gf2_native_module_cache is _GF2_NATIVE_UNCHECKED:
        module = optional_native_package_module(__package__, "_automorphism_native")
        if module is not None and not (
            callable(getattr(module, "_gf2_matmul_u8_into", None))
            and callable(getattr(module, "_gf2_matmul_u8_is_zero", None))
            and callable(getattr(module, "_gf2_pack_rows_u8_into", None))
            and callable(getattr(module, "_gf2_matmul_u8_packed_right_into", None))
            and callable(getattr(module, "_gf2_matmul_u8_packed_right_is_zero", None))
            and callable(getattr(module, "_gf2_rowspace_membership_u64", None))
            and callable(getattr(module, "_gf2_extend_basis_u64", None))
            and callable(getattr(module, "_gf2_rref_u64", None))
            and callable(getattr(module, "_gf2_permutations_preserve_rowspace_u64", None))
        ):
            module = None
        _gf2_native_module_cache = module
    cached = _gf2_native_module_cache
    return cached if isinstance(cached, ModuleType) else None


def _binary_density(matrix: np.ndarray) -> float:
    """Return exact density for one normalized dense binary operand."""
    cells = int(matrix.size)
    return 0.0 if cells == 0 else float(np.count_nonzero(matrix)) / float(cells)


def _native_matmul_preferred(
    *,
    rows: int,
    inner: int,
    cols: int,
    left_density: float,
) -> bool:
    """Apply the frozen native-vs-packed calibration envelope."""
    if _native_matmul_shape_preferred(rows=rows, inner=inner, cols=cols):
        return True
    operations = int(rows) * int(inner) * int(cols)
    if operations < _GF2_MATMUL_NATIVE_WORK_MIN:
        return False
    output_cells = int(rows) * int(cols)
    return bool(
        (left_density <= _GF2_MATMUL_NATIVE_SPARSE_DENSITY and output_cells >= _GF2_MATMUL_NATIVE_SPARSE_OUTPUT_CELLS)
        or (
            left_density <= _GF2_MATMUL_NATIVE_VERY_SPARSE_DENSITY
            and output_cells >= _GF2_MATMUL_NATIVE_VERY_SPARSE_OUTPUT_CELLS
        )
    )


def _native_matmul_shape_preferred(*, rows: int, inner: int, cols: int) -> bool:
    """Return whether shape alone selects native, without scanning density."""
    operations = int(rows) * int(inner) * int(cols)
    output_cells = int(rows) * int(cols)
    return bool(
        operations >= _GF2_MATMUL_NATIVE_WORK_MIN
        and (
            (inner <= _GF2_MATMUL_NATIVE_NARROW_INNER_MAX and output_cells >= _GF2_MATMUL_NATIVE_NARROW_OUTPUT_CELLS)
            or output_cells >= _GF2_MATMUL_NATIVE_LARGE_OUTPUT_CELLS
        )
    )


def _matmul_budget(value: int | None) -> int:
    if value is None:
        return _GF2_MATMUL_DEFAULT_MAX_TEMP_BYTES
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("max_temp_bytes must be a nonnegative integer")
    try:
        budget = operator.index(value)
    except TypeError as exc:
        raise ValueError("max_temp_bytes must be a nonnegative integer") from exc
    if budget < 0:
        raise ValueError("max_temp_bytes must be a nonnegative integer")
    return int(budget)


def _default_budget_retry(max_temp_bytes: int | None, error: GF2MatmulResourceError) -> int:
    """The larger default cap to retry a product with, or re-raise `error` when there is none.

    Without an explicit `max_temp_bytes` the cap is the larger of
    `_GF2_MATMUL_DEFAULT_MAX_TEMP_BYTES` and a quarter of the call's memory
    budget: the one it resolved, else measured once per top-level call.
    """
    if max_temp_bytes is not None:
        raise error
    from ..automorphism.binary_code_helpers import default_memory_budget_bytes

    try:
        budget = call_memory_budget(default_memory_budget_bytes) // 4
    except ImportError:  # no native budget probe: the fixed cap stands
        raise error from None
    if budget <= _GF2_MATMUL_DEFAULT_MAX_TEMP_BYTES:
        raise error
    return budget


def _raise_matmul_resource_error(*, required: int, budget: int, kernel: str) -> None:
    """Fail before entering a kernel whose owned arrays exceed the cap."""
    raise GF2MatmulResourceError(
        "GF(2) matmul temporary-byte cap is too small for "
        f"the {kernel} kernel: requires at least {int(required)} bytes, "
        f"max_temp_bytes={int(budget)} (the returned output array is excluded when one exists)"
    )


def _normalized_dense_u8(matrix: np.ndarray) -> np.ndarray:
    """Return one owned, validated binary uint8 copy."""
    return as_bin_matrix(matrix, dtype=np.uint8)


def _binary_u8_view(matrix: np.ndarray) -> np.ndarray | None:
    """A uint8 view of a C-contiguous binary `int8`/`uint8`/`bool` operand, or `None` when a copy is needed.

    The kernels only read their operands, so a binary operand is used in
    place: no normalization copy is made or charged to the budget.
    """
    if matrix.dtype not in (np.int8, np.uint8, np.bool_) or not matrix.flags.c_contiguous:
        return None
    view = matrix.view(np.uint8)
    return view if view.size == 0 or int(view.max()) <= 1 else None


def _sparse_normalization_upper_bytes(matrix: object) -> int:
    """Conservatively bound owned arrays needed to normalize one sparse operand."""
    if _is_scipy_sparse(matrix):
        visible = int(getattr(getattr(matrix, "data", None), "nbytes", 0))
        for name in ("indices", "indptr", "row", "col"):
            visible += int(getattr(getattr(matrix, name, None), "nbytes", 0))
        if bool(getattr(matrix, "has_canonical_format", False)):
            # CSR/CSC conversion plus the normalized data plane.
            return max(1, 3 * visible)
        rows = int(getattr(matrix, "shape", (0, 0))[0])
        nnz = int(getattr(matrix, "nnz", 0))
        # Noncanonical normalization keeps vectorized COO, stable-sort,
        # boundary, accumulation and final CSR planes. 256 bytes/nonzero is a
        # conservative allowance for all visible NumPy planes plus sort work.
        return max(1, visible + 256 * nnz + 16 * (rows + 1))
    arr = np.asarray(matrix)
    if arr.ndim != 2:
        raise ValueError("GF(2) matrix operands must be two-dimensional")
    rows, cols = (int(part) for part in arr.shape)
    cells = rows * cols
    # One normalized dense byte plane plus worst-case CSR data/index storage.
    return int(cells + cells * (1 + np.dtype(np.int64).itemsize) + (rows + 1) * 8)


def _csr_owned_bytes(matrix: object) -> int:
    """Return bytes held by one canonical CSR matrix's owned arrays."""
    return int(
        getattr(getattr(matrix, "data", None), "nbytes", 0)
        + getattr(getattr(matrix, "indices", None), "nbytes", 0)
        + getattr(getattr(matrix, "indptr", None), "nbytes", 0)
    )


def _packed_matmul_plan(
    *,
    rows: int,
    inner: int,
    cols: int,
    input_bytes: int,
    budget: int,
) -> tuple[int, int, int] | None:
    """Return packed output tile sizes and a conservative peak estimate."""
    if rows == 0 or cols == 0 or inner == 0:
        return None
    output_cells = int(rows) * int(cols)
    # Restrict the packed candidate to shapes with high bit compression or a
    # one-word inner dimension and a large output plane. The middle square
    # regime remains with the cache-blocked matrix-multiply candidates.
    preferred = bool(
        (inner >= 4096 and output_cells >= 32)
        or (inner >= 1024 and output_cells >= 256)
        or (inner <= 64 and output_cells >= 16_384)
    )
    if not preferred:
        return None
    words = (int(inner) + 63) // 64
    packed_inputs = (int(rows) + int(cols)) * words * 8
    # The returned int8 output is not part of max_temp_bytes.
    # Packing can transiently retain an unpadded byte plane alongside the
    # final uint64 view, so count two packed-input planes conservatively.
    base_bytes = int(input_bytes) + 2 * packed_inputs + popcount_fallback_scratch_bytes(8)
    # One uint64 AND tile, one uint8 popcount tile, and reduced parity scratch;
    # the factor is conservative about ufunc temporaries.
    scratch_per_cell = max(32, words * 16 + 16)
    available = int(budget) - base_bytes
    if available < scratch_per_cell:
        return None
    max_cells = min(output_cells, available // scratch_per_cell)
    if max_cells <= 0:
        return None
    aspect = float(rows) / float(max(1, cols))
    block_rows = min(
        int(rows),
        _GF2_MATMUL_PACKED_MAX_BLOCK,
        max(1, int(math.sqrt(float(max_cells) * aspect))),
    )
    block_cols = min(
        int(cols),
        _GF2_MATMUL_PACKED_MAX_BLOCK,
        max(1, int(max_cells) // block_rows),
    )
    peak = base_bytes + block_rows * block_cols * scratch_per_cell
    if peak > int(budget):  # defensive against rounding in the tile calculation
        return None
    return block_rows, block_cols, int(peak)


def _packed_popcount_parity_tiles(
    left: np.ndarray,
    right: np.ndarray,
    *,
    block_rows: int,
    block_cols: int,
) -> Iterator[tuple[int, int, int, int, np.ndarray]]:
    """Yield `(row_start, row_stop, col_start, col_stop, counts)` product tiles.

    `counts` holds the raw `uint64` AND/popcount sums of one little-endian
    packed tile; the consumer reduces them modulo two. Packing and the popcount
    probe happen once per product, and a consumer that stops early releases
    the remaining tiles without computing them.
    """
    packed_left = pack_rows(left)
    packed_right_columns = pack_rows(right.T)
    rows = int(left.shape[0])
    cols = int(right.shape[1])
    for row_start in range(0, rows, int(block_rows)):
        row_stop = min(rows, row_start + int(block_rows))
        left_tile = packed_left[row_start:row_stop, None, :]
        for col_start in range(0, cols, int(block_cols)):
            col_stop = min(cols, col_start + int(block_cols))
            intersections = np.bitwise_and(
                left_tile,
                packed_right_columns[None, col_start:col_stop, :],
            )
            counts = bitwise_population_count(intersections)
            del intersections
            parity = np.sum(counts, axis=2, dtype=np.uint64)
            del counts
            yield row_start, row_stop, col_start, col_stop, parity
            del parity


def _packed_popcount_matmul(
    left: np.ndarray,
    right: np.ndarray,
    *,
    block_rows: int,
    block_cols: int,
) -> np.ndarray:
    """Multiply binary matrices through little-endian AND/popcount tiles."""
    out = np.empty((int(left.shape[0]), int(right.shape[1])), dtype=np.int8)
    for row_start, row_stop, col_start, col_stop, parity in _packed_popcount_parity_tiles(
        left,
        right,
        block_rows=block_rows,
        block_cols=block_cols,
    ):
        np.bitwise_and(parity, np.uint64(1), out=parity)
        out[row_start:row_stop, col_start:col_stop] = parity
    return out


def _packed_popcount_is_zero(
    left: np.ndarray,
    right: np.ndarray,
    *,
    block_rows: int,
    block_cols: int,
) -> bool:
    """Test a packed product without materializing its output plane."""
    for _row_start, _row_stop, _col_start, _col_stop, parity in _packed_popcount_parity_tiles(
        left,
        right,
        block_rows=block_rows,
        block_cols=block_cols,
    ):
        remaining_sec()
        np.bitwise_and(parity, np.uint64(1), out=parity)
        if bool(np.any(parity)):
            return False
    return True


def _dense_exact_kernel_plan(
    left: np.ndarray,
    right: np.ndarray,
    *,
    rows: int,
    inner: int,
    cols: int,
    operations: int,
    normalization_bytes: int,
    budget: int,
    output_excluded: bool,
) -> tuple[str, int, int, int] | None:
    """Select the dense exact kernel that fits `budget` after the native probe.

    Returns `("packed-popcount", block_rows, block_cols, temporary_bytes)`
    when the tiled AND/popcount plan fits, `("float64-blas", 0, 0,
    temporary_bytes)` when only the BLAS route fits, and `None` when the
    caller must fall back to its integer kernel. The float64 estimate is
    computed only after the packed plan is rejected, so a fitting packed tile
    is chosen without touching the BLAS bookkeeping.
    """
    packed_plan = _packed_matmul_plan(
        rows=rows,
        inner=inner,
        cols=cols,
        input_bytes=int(left.nbytes + right.nbytes),
        budget=budget,
    )
    if packed_plan is not None:
        block_rows, block_cols, packed_temporary = packed_plan
        return "packed-popcount", block_rows, block_cols, packed_temporary
    float_temporary = _float_temporary_bytes(
        left,
        right,
        rows=rows,
        inner=inner,
        cols=cols,
        normalization_bytes=normalization_bytes,
        output_excluded=output_excluded,
    )
    use_blas = (
        inner <= (1 << 53)
        and inner >= _GF2_MATMUL_BLAS_INNER_MIN
        and operations >= _GF2_MATMUL_BLAS_WORK_MIN
        and float_temporary <= budget
    )
    if use_blas:
        return "float64-blas", 0, 0, float_temporary
    return None


def _float_product_parity(product: np.ndarray, *, inner: int) -> np.ndarray:
    """Reduce an exact integral float64 product modulo two without float division.

    Converting to the narrowest unsigned type that can hold every dot product
    is substantially faster than a floating `remainder` pass on current
    NumPy, while remaining exact because every entry is in `[0, inner]`.
    """
    if inner <= np.iinfo(np.uint8).max:
        dtype: np.dtype[Any] = np.dtype(np.uint8)
    elif inner <= np.iinfo(np.uint16).max:
        dtype = np.dtype(np.uint16)
    elif inner <= np.iinfo(np.uint32).max:
        dtype = np.dtype(np.uint32)
    else:
        dtype = np.dtype(np.uint64)
    parity = product.astype(dtype)
    del product
    np.bitwise_and(parity, np.array(1, dtype=dtype), out=parity)
    if dtype == np.dtype(np.uint8):
        return parity.view(np.int8)
    return parity.astype(np.int8)


def _float_temporary_bytes(
    left: np.ndarray,
    right: np.ndarray,
    *,
    rows: int,
    inner: int,
    cols: int,
    normalization_bytes: int,
    output_excluded: bool,
) -> int:
    """Return the peak owned-array estimate for the float64 BLAS route."""
    if output_excluded and inner <= np.iinfo(np.uint8).max:
        parity_itemsize = 0
    elif inner <= np.iinfo(np.uint8).max:
        parity_itemsize = np.dtype(np.uint8).itemsize
    elif inner <= np.iinfo(np.uint16).max:
        parity_itemsize = np.dtype(np.uint16).itemsize
    elif inner <= np.iinfo(np.uint32).max:
        parity_itemsize = np.dtype(np.uint32).itemsize
    else:
        parity_itemsize = np.dtype(np.uint64).itemsize
    product_cells = int(rows) * int(cols)
    return int(
        normalization_bytes
        + max(
            8 * (left.size + right.size + product_cells),
            8 * product_cells + parity_itemsize * product_cells,
        )
    )


def _matmul_shape(a: object, b: object) -> tuple[int, int, int]:
    left_rows, left_cols = _shape_2d(a)
    right_rows, right_cols = _shape_2d(b)
    if left_cols != right_rows:
        raise ValueError(f"GF(2) matrix inner dimensions differ: {left_cols} != {right_rows}")
    return left_rows, left_cols, right_cols


def _normalized_dense_operands(
    a: object,
    b: object,
    *,
    budget: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]:
    """Validate, budget and normalize a pair of dense operands once."""
    raw_left = np.asarray(a)
    raw_right = np.asarray(b)
    m, inner, n = _matmul_shape(raw_left, raw_right)
    left = _binary_u8_view(raw_left)
    right = _binary_u8_view(raw_right)
    normalization_bytes = int((raw_left.size if left is None else 0) + (raw_right.size if right is None else 0))
    if normalization_bytes > budget:
        _raise_matmul_resource_error(required=normalization_bytes, budget=budget, kernel="dense-normalization")
    return (
        _normalized_dense_u8(raw_left) if left is None else left,
        _normalized_dense_u8(raw_right) if right is None else right,
        (m, inner, n),
        normalization_bytes,
    )


def _normalized_sparse_operands(
    a: object,
    b: object,
    *,
    budget: int,
) -> tuple[Any, Any, tuple[int, int, int], int, int, int, float, float]:
    """Normalize sparse-front-end operands and preflight a bounded row tile."""
    try:
        from scipy import sparse
    except ImportError as exc:  # pragma: no cover - sparse instance without its provider
        raise ImportError("SciPy is required for sparse GF(2) multiplication") from exc
    m, inner, n = _matmul_shape(a, b)
    normalization_upper = _sparse_normalization_upper_bytes(a) + _sparse_normalization_upper_bytes(b)
    if normalization_upper > budget:
        _raise_matmul_resource_error(required=normalization_upper, budget=budget, kernel="sparse-normalization")

    left = _bin_sparse_csr(a) if _is_scipy_sparse(a) else sparse.csr_matrix(_normalized_dense_u8(np.asarray(a)))
    right = _bin_sparse_csr(b) if _is_scipy_sparse(b) else sparse.csr_matrix(_normalized_dense_u8(np.asarray(b)))

    persistent = _csr_owned_bytes(left) + _csr_owned_bytes(right)
    # Bound one CSR slice, one worst-case sparse product tile, and (for the
    # materializing route) its dense parity tile. The predicate route reuses
    # this conservative envelope.
    scratch_per_row = max(1, 16 * (inner + n) + n + 64)
    available = int(budget) - max(int(normalization_upper), int(persistent))
    if m and n and available < scratch_per_row:
        _raise_matmul_resource_error(
            required=max(int(normalization_upper), int(persistent)) + scratch_per_row,
            budget=budget,
            kernel="sparse-tiled",
        )
    block_rows = max(1, min(128, m if m else 1, available // scratch_per_row if available else 1))
    left_cells = int(m) * int(inner)
    right_cells = int(inner) * int(n)
    left_density = 0.0 if left_cells == 0 else float(left.nnz) / float(left_cells)
    right_density = 0.0 if right_cells == 0 else float(right.nnz) / float(right_cells)
    return (
        left,
        right,
        (m, inner, n),
        int(normalization_upper),
        int(persistent),
        int(block_rows),
        left_density,
        right_density,
    )


def _sparse_matmul_dispatch(
    a: object,
    b: object,
    *,
    budget: int,
    predicate_only: bool,
) -> tuple[np.ndarray | bool, tuple[int, int, int], int, float, float]:
    """Run the shared bounded sparse-product loop in value or predicate mode."""
    left, right, shape, normalization, persistent, block_rows, left_density, right_density = (
        _normalized_sparse_operands(a, b, budget=budget)
    )
    m, _inner, n = shape
    out_u8 = None if predicate_only else np.empty((m, n), dtype=np.uint8)
    peak = max(normalization, persistent)
    for start in range(0, m, block_rows):
        stop = min(m, start + block_rows)
        left_tile = left[start:stop]
        product_tile = left_tile @ right
        tile_owned = persistent + _csr_owned_bytes(left_tile) + _csr_owned_bytes(product_tile)
        if predicate_only:
            peak = max(peak, tile_owned)
            if peak > budget:
                _raise_matmul_resource_error(required=peak, budget=budget, kernel="sparse-tiled")
            data = np.asarray(product_tile.data, dtype=np.uint8)
            if data.size and int(np.bitwise_or.reduce(data)) & 1:
                return False, shape, peak, left_density, right_density
        else:
            dense_tile = product_tile.toarray()
            np.bitwise_and(dense_tile, np.uint8(1), out=dense_tile)
            assert out_u8 is not None
            out_u8[start:stop] = dense_tile
            peak = max(peak, tile_owned + int(dense_tile.nbytes))
            del dense_tile
            if peak > budget:  # stop at the first tile over the cap
                _raise_matmul_resource_error(required=peak, budget=budget, kernel="sparse-tiled")
        del left_tile, product_tile
    if peak > budget:
        _raise_matmul_resource_error(required=peak, budget=budget, kernel="sparse-tiled")
    if predicate_only:
        return True, shape, peak, left_density, right_density
    assert out_u8 is not None
    return out_u8.view(np.int8), shape, peak, left_density, right_density


def _native_matmul_plan(
    *, rows: int, inner: int, cols: int, normalization_bytes: int, budget: int
) -> tuple[int, int, int, int]:
    """Return `(words, base_native_temp, max_table_bytes, native_temporary)` for native XOR-row kernels."""
    words = (cols + 63) // 64
    left_words = (inner + 63) // 64
    base_native_temp = normalization_bytes + left_words * 8 + (inner + 1) * words * 8
    m4ri_blocks = (inner + 3) // 4
    m4ri_full = m4ri_blocks * 16 * words * 8 if (rows >= 16 and inner >= 16) else 0
    max_table_bytes = min(2 * 1024 * 1024, max(0, budget - base_native_temp)) if m4ri_full > 0 else 0
    m4ri_used = m4ri_full if (0 < m4ri_full <= max_table_bytes) else 0
    return words, base_native_temp, max_table_bytes, base_native_temp + m4ri_used


def _pack_right_chunked(native: Any, right: np.ndarray, *, inner: int, words: int, pack_step: int) -> np.ndarray:
    """Pack `right` into `(inner, words)` uint64 words while polling active deadlines between chunks."""
    packed_right = np.empty((inner, words), dtype=np.uint64)
    for r_start in range(0, inner, pack_step):
        if r_start:
            remaining_sec()
        native._gf2_pack_rows_u8_into(right[r_start : r_start + pack_step], packed_right[r_start : r_start + pack_step])
    return packed_right


def _gf2_matmul_impl(
    a: object,
    b: object,
    *,
    max_temp_bytes: int | None,
    profiling: bool,
) -> tuple[np.ndarray, str, tuple[int, int, int], int, int, float, float]:
    budget = _matmul_budget(max_temp_bytes)
    if _is_scipy_sparse(a) or _is_scipy_sparse(b):
        result, shape, peak, left_density, right_density = _sparse_matmul_dispatch(
            a,
            b,
            budget=budget,
            predicate_only=False,
        )
        assert isinstance(result, np.ndarray)
        return result, "sparse-tiled", shape, peak, budget, left_density, right_density

    deadline_active = remaining_sec() is not None
    left, right, shape, normalization_bytes = _normalized_dense_operands(a, b, budget=budget)
    m, inner, n = shape
    operations = int(m) * int(inner) * int(n)
    native_by_shape = _native_matmul_shape_preferred(rows=m, inner=inner, cols=n)
    left_density = (
        _binary_density(left)
        if profiling or (operations >= _GF2_MATMUL_NATIVE_WORK_MIN and not native_by_shape)
        else 0.0
    )
    right_density = _binary_density(right) if profiling else 0.0
    words, base_native_temp, max_table_bytes, native_temporary = _native_matmul_plan(
        rows=m, inner=inner, cols=n, normalization_bytes=normalization_bytes, budget=budget
    )
    if base_native_temp <= budget and _native_matmul_preferred(
        rows=m,
        inner=inner,
        cols=n,
        left_density=left_density,
    ):
        native = _gf2_native_module()
        if native is not None:
            out_u8 = np.empty((m, n), dtype=np.uint8)
            step = m if not deadline_active else max(1, _GF2_MATMUL_DEADLINE_CHUNK_OPS // max(1, inner * n))
            pack_step = (
                inner
                if not deadline_active
                else max(1, min(_GF2_MATMUL_DEADLINE_CHUNK_OPS, 8 * 1024 * 1024) // max(1, n))
            )
            if not deadline_active or (step >= m and pack_step >= inner):
                native._gf2_matmul_u8_into(left, right, out_u8, max_table_bytes)
            else:
                packed_right = _pack_right_chunked(native, right, inner=inner, words=words, pack_step=pack_step)
                for start in range(0, m, step):
                    remaining_sec()
                    native._gf2_matmul_u8_packed_right_into(
                        left[start : start + step],
                        packed_right,
                        out_u8[start : start + step],
                        n,
                        max_table_bytes,
                    )
            if deadline_active:
                remaining_sec()
            return (
                out_u8.view(np.int8),
                "native-xor-rows",
                shape,
                native_temporary,
                budget,
                left_density,
                right_density,
            )

    # Budget normalized inputs, float operands, product and parity-conversion
    # workspace. A uint8 accumulator becomes the returned int8 plane directly.
    plan = _dense_exact_kernel_plan(
        left,
        right,
        rows=m,
        inner=inner,
        cols=n,
        operations=operations,
        normalization_bytes=normalization_bytes,
        budget=budget,
        output_excluded=True,
    )
    if plan is not None:
        kernel, block_rows, block_cols, temporary = plan
        if kernel == "packed-popcount":
            out = _packed_popcount_matmul(
                left,
                right,
                block_rows=block_rows,
                block_cols=block_cols,
            )
            if deadline_active:
                remaining_sec()
            return out, kernel, shape, temporary, budget, left_density, right_density
        product = left.astype(np.float64) @ right.astype(np.float64)
        out = _float_product_parity(product, inner=inner)
        if deadline_active:
            remaining_sec()
        return out, kernel, shape, temporary, budget, left_density, right_density
    out_u8 = left @ right
    np.bitwise_and(out_u8, np.uint8(1), out=out_u8)
    if deadline_active:
        remaining_sec()
    return out_u8.view(np.int8), "integer", shape, normalization_bytes, budget, left_density, right_density


def gf2_matmul(a: object, b: object, *, max_temp_bytes: int | None = None) -> np.ndarray:
    """Return an exact GF(2) product with shape- and memory-aware dispatch.

    Sparse inputs use bounded CSR row tiles. Dense products dispatch among an
    optional byte-XOR native kernel, integer NumPy, packed AND/popcount, and
    float64 BLAS. `max_temp_bytes` is a fail-closed cap on function-owned
    temporary arrays; the unavoidable returned `int8` output array is
    excluded. Without it the cap is 256 MiB, raised to a quarter of the
    call's memory budget for a product that needs more. Binary C-contiguous
    `int8`/`uint8`/`bool` operands are read in place. If even normalization
    and the smallest exact kernel tile do not fit, `GF2MatmulResourceError`
    is raised before multiplication. Binary sums remain exactly
    representable in float64.
    """
    try:
        return _gf2_matmul_impl(a, b, max_temp_bytes=max_temp_bytes, profiling=False)[0]
    except GF2MatmulResourceError as exc:
        budget = _default_budget_retry(max_temp_bytes, exc)
    return _gf2_matmul_impl(a, b, max_temp_bytes=budget, profiling=False)[0]


def _gf2_matmul_is_zero_impl(
    a: object,
    b: object,
    *,
    max_temp_bytes: int | None,
    profiling: bool,
) -> tuple[bool, str, tuple[int, int, int], int, int, float, float]:
    budget = _matmul_budget(max_temp_bytes)
    if _is_scipy_sparse(a) or _is_scipy_sparse(b):
        result, shape, peak, left_density, right_density = _sparse_matmul_dispatch(
            a,
            b,
            budget=budget,
            predicate_only=True,
        )
        assert isinstance(result, bool)
        return result, "sparse-tiled-zero", shape, peak, budget, left_density, right_density

    deadline_active = remaining_sec() is not None
    left, right, shape, normalization_bytes = _normalized_dense_operands(a, b, budget=budget)
    m, inner, n = shape
    operations = int(m) * int(inner) * int(n)
    left_density = _binary_density(left) if profiling else 0.0
    right_density = _binary_density(right) if profiling else 0.0
    if m == 0 or inner == 0 or n == 0:
        return True, "integer-zero", shape, normalization_bytes, budget, left_density, right_density

    words, base_native_temp, max_table_bytes, native_temporary = _native_matmul_plan(
        rows=m, inner=inner, cols=n, normalization_bytes=normalization_bytes, budget=budget
    )
    if operations >= _GF2_MATMUL_NATIVE_ZERO_WORK_MIN and base_native_temp <= budget:
        native = _gf2_native_module()
        if native is not None:
            step = m if not deadline_active else max(1, _GF2_MATMUL_DEADLINE_CHUNK_OPS // max(1, inner * n))
            pack_step = (
                inner
                if not deadline_active
                else max(1, min(_GF2_MATMUL_DEADLINE_CHUNK_OPS, 8 * 1024 * 1024) // max(1, n))
            )
            if not deadline_active or (step >= m and pack_step >= inner):
                result = bool(native._gf2_matmul_u8_is_zero(left, right, max_table_bytes))
            else:
                packed_right = _pack_right_chunked(native, right, inner=inner, words=words, pack_step=pack_step)
                result = True
                for start in range(0, m, step):
                    remaining_sec()
                    if not native._gf2_matmul_u8_packed_right_is_zero(
                        left[start : start + step], packed_right, n, max_table_bytes
                    ):
                        result = False
                        break
            if deadline_active:
                remaining_sec()
            return (
                result,
                "native-xor-rows-zero",
                shape,
                native_temporary,
                budget,
                left_density,
                right_density,
            )

    plan = _dense_exact_kernel_plan(
        left,
        right,
        rows=m,
        inner=inner,
        cols=n,
        operations=operations,
        normalization_bytes=normalization_bytes,
        budget=budget,
        output_excluded=False,
    )
    if plan is not None:
        kernel, block_rows, block_cols, temporary = plan
        if kernel == "packed-popcount":
            result = _packed_popcount_is_zero(
                left,
                right,
                block_rows=block_rows,
                block_cols=block_cols,
            )
            if deadline_active:
                remaining_sec()
            return result, "packed-popcount-zero", shape, temporary, budget, left_density, right_density
        product = left.astype(np.float64) @ right.astype(np.float64)
        result = not bool(np.any(_float_product_parity(product, inner=inner)))
        if deadline_active:
            remaining_sec()
        return result, "float64-blas-zero", shape, temporary, budget, left_density, right_density

    available = budget - normalization_bytes
    if available < n:
        _raise_matmul_resource_error(
            required=normalization_bytes + n,
            budget=budget,
            kernel="integer-tiled-zero",
        )
    block_rows = max(1, min(m, available // n))
    for start in range(0, m, block_rows):
        if deadline_active:
            remaining_sec()
        product = left[start : start + block_rows] @ right
        np.bitwise_and(product, np.uint8(1), out=product)
        if bool(np.any(product)):
            return (
                False,
                "integer-tiled-zero",
                shape,
                normalization_bytes + block_rows * n,
                budget,
                left_density,
                right_density,
            )
        product = None  # type: ignore[assignment]
    if deadline_active:
        remaining_sec()
    return (
        True,
        "integer-tiled-zero",
        shape,
        normalization_bytes + block_rows * n,
        budget,
        left_density,
        right_density,
    )


def gf2_matmul_is_zero(a: object, b: object, *, max_temp_bytes: int | None = None) -> bool:
    """Test an exact GF(2) product for zero without materializing it.

    max_temp_bytes bounds owned temporaries as in gf2_matmul; exceeding it raises
    GF2MatmulResourceError before entering a kernel.
    """
    try:
        return _gf2_matmul_is_zero_impl(a, b, max_temp_bytes=max_temp_bytes, profiling=False)[0]
    except GF2MatmulResourceError as exc:
        budget = _default_budget_retry(max_temp_bytes, exc)
    return _gf2_matmul_is_zero_impl(a, b, max_temp_bytes=budget, profiling=False)[0]
