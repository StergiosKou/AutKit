"""Binary-code helpers shared across package modules."""

from __future__ import annotations

import math
import operator
import sys
import time
from collections.abc import Iterator
from numbers import Real
from typing import SupportsIndex, cast

import numpy as np

from .._linalg.packing import LITTLE_U64, PackedRows, bitwise_population_count, pack_rows, unpack_rows
from ..bindings._runtime import STERN_NATIVE_NOT_BUILT, load_native
from ..matrix_io import as_bin_matrix
from ..runtime.deadline import remaining_sec


def default_memory_budget_bytes() -> int:
    """Measure the shared default memory budget in bytes, fresh on every call.

    The policy is owned by the native `default_memory_budget_bytes`
    (`src/cpp/core/low_weight/threading.hpp`): about 75% of the memory
    currently available to the process, less a headroom reserve -- the tighter
    of available physical RAM and the cgroup-v2 limit -- MiB-aligned with a
    floor. A positive `AUTKIT_MEMORY_BUDGET_MB` environment value overrides
    it. Each top-level call measures once and forwards that one positive value
    to every stage, so all stages of a run plan against the same budget.
    """
    native = load_native("_stern_ge_lw_native")
    if native is None:
        raise ImportError(STERN_NATIVE_NOT_BUILT)
    return int(native.default_memory_budget_bytes())


def memory_budget_bytes(memory_budget_mb: int) -> int:
    """A stage's `memory_budget_mb` in bytes: a positive value as given, else the default budget."""
    return int(memory_budget_mb) << 20 if memory_budget_mb > 0 else default_memory_budget_bytes()


DEFAULT_EXACT_ENUMERATION_MAX_STATES = 1 << 26
"""Default exact enumeration state ceiling; callers must opt in above it."""

_DEFAULT_SLAB_ROWS = 1 << 14
_MAX_HISTOGRAM_RANK = 62
_PACKED_ROW_CHECK_CHUNK_VALUES = 1 << 20


def _restore_rank_zero_codeword_width(
    rows: object,
    *,
    expected_cols: int,
    input_rank: int,
) -> np.ndarray:
    """Restore the declared width lost by an empty native row transport.

    A `vector<vector<...>>` transport cannot represent the column count of
    a `(0, n)` matrix and can return the sole rank-zero word as `(1, 0)`.
    Repair that shape only when the source code has rank zero; all other width
    mismatches remain visible to the caller's normal contract validation.
    """
    array = np.asarray(rows)
    columns = int(expected_cols)
    if array.ndim == 2 and int(input_rank) == 0 and columns > 0 and int(array.shape[1]) == 0:
        return np.zeros((int(array.shape[0]), columns), dtype=array.dtype)
    return array


def _standard_symmetric_generators(degree: int) -> list[list[int]]:
    """Return a full cycle and adjacent transposition generating `S_degree`."""
    n = int(degree)
    if n <= 1:
        return []
    transposition = list(range(n))
    transposition[0], transposition[1] = transposition[1], transposition[0]
    if n == 2:
        return [transposition]
    return [list(range(1, n)) + [0], transposition]


def _standard_block_wreath_generators(degree: int, block_count: int) -> list[list[int]]:
    """Return canonical generators for the block-major wreath action."""
    total = int(degree)
    blocks = int(block_count)
    if total < 0 or blocks <= 1 or total % blocks:
        raise ValueError("block-wreath generators require degree >= 0 and block_count > 1 dividing degree")
    points = total // blocks
    if points == 0:
        return []

    generators: list[list[int]] = []
    for point_perm in _standard_symmetric_generators(points):
        permutation = list(range(total))
        for block in range(blocks):
            offset = block * points
            for point, image in enumerate(point_perm):
                permutation[offset + point] = offset + int(image)
        generators.append(permutation)
    for block_perm in _standard_symmetric_generators(blocks):
        permutation = list(range(total))
        for block, image in enumerate(block_perm):
            permutation[block * points] = int(image) * points
        generators.append(permutation)
    return generators


def exact_enumeration_memory_budget_bytes(memory_budget_mb: object = 0) -> int:
    """Resolve a non-negative MiB request to a finite byte budget.

    Zero selects `default_memory_budget_bytes`; it is
    not an unbounded sentinel. The resolved budget is also the current
    top-level call's budget for later stages (`call_memory_budget`). Python integers make the multiplication
    overflow-safe, and downstream preflights separately reject estimates that
    exceed the platform's addressable `ssize_t` range.
    """
    from ..runtime.deadline import call_memory_budget, record_call_memory_budget

    value = _nonnegative_index(memory_budget_mb, name="memory_budget_mb")
    if value == 0:
        # A default request reuses the call's budget, so it never replaces an explicit one.
        return call_memory_budget(default_memory_budget_bytes)
    budget = int(value) * (1 << 20)
    record_call_memory_budget(budget)
    return budget


def _positive_index(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(cast(SupportsIndex, value))
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(result)


def _nonnegative_index(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative integer")
    try:
        result = operator.index(cast(SupportsIndex, value))
    except TypeError as exc:
        raise ValueError(f"{name} must be a non-negative integer") from exc
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(result)


def _optional_nonnegative_index(value: object, *, name: str) -> int | None:
    """Resolve an optional exact non-negative integer without coercion."""
    if value is None:
        return None
    try:
        return _nonnegative_index(value, name=name)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative integer or None") from exc


def _nonnegative_finite_real(value: object, *, name: str) -> float:
    """Resolve a real-valued duration while rejecting bool/string coercion."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a non-negative finite real number")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative finite real number") from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a non-negative finite real number")
    return result


def _strict_bool(value: object, *, name: str) -> bool:
    """Resolve a bool control without accepting integer/string truthiness."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")
    return bool(value)


def _rowspace_stream_plan(
    *,
    rank: int,
    cols: int,
    tb: int,
    max_bytes: int,
    block_rows: int,
) -> tuple[int, int]:
    """Return `(slab_rows, conservative_working_bytes)`; `slab_rows` is a power of two."""
    rank_eff = max(0, int(rank))
    cols_eff = max(0, int(cols))
    tb_eff = max(1, int(tb))
    packed_cols = 8 * ((cols_eff + 63) // 64)
    block_cols = cols_eff // tb_eff if tb_eff > 1 else 0
    # Normalized input/basis, packed basis and its prefix sums, accumulator,
    # both histograms, and small Python/NumPy bookkeeping. The caller-owned
    # input itself is not counted; normalization may coexist with it and
    # therefore is counted.
    fixed = (
        4096
        + 2 * rank_eff * cols_eff
        + 2 * rank_eff * packed_cols
        + packed_cols
        + 16 * (cols_eff + 1)
        + (16 * (block_cols + 1) if tb_eff > 1 else 0)
    )
    # Per slab row: the low-word table, one slab, vectorized popcount scratch
    # and the weights, plus the dense slab and block-support scratch of
    # `tb > 1`. NumPy 1.26 uses the SWAR fallback, whose input, copied output
    # and shift temporary can coexist; the estimate covers it on NumPy 2.x too.
    per_row = 4 * packed_cols + 32
    if tb_eff > 1:
        per_row += cols_eff + block_cols + 8
    budget = max(0, int(max_bytes))
    if fixed > budget or per_row <= 0:
        raise ValueError(
            "exact rowspace streaming memory preflight failed: "
            f"rank={rank_eff}, width={cols_eff}, estimated_bytes={fixed}, "
            f"budget_bytes={budget}"
        )
    requested = min(max(1, int(block_rows)), max(1, (budget - fixed) // per_row), 1 << rank_eff)
    effective = 1 << (requested.bit_length() - 1)
    estimate = fixed + effective * per_row
    if estimate > budget or estimate > sys.maxsize:
        raise ValueError(
            "exact rowspace streaming memory preflight failed: "
            f"rank={rank_eff}, width={cols_eff}, estimated_bytes={estimate}, "
            f"budget_bytes={budget}"
        )
    return int(effective), int(estimate)


def _packed_span(gens: np.ndarray) -> np.ndarray:
    """Every word of the span of packed rows, word `i` selecting rows by the bits of `i`."""
    rank, words = int(gens.shape[0]), int(gens.shape[1])
    space = np.zeros((1 << rank, words), dtype=LITTLE_U64)
    for index in range(rank):
        remaining_sec()
        half = 1 << index
        np.bitwise_xor(space[:half], gens[index], out=space[half : 2 * half])
    return space


def rowspace_slabs(gens: np.ndarray, slab_rows: int) -> Iterator[np.ndarray]:
    """Yield the span of independent packed rows in `packed_rowspace` order, one slab at a time.

    The lowest `log2(slab_rows)` rows form a table of `slab_rows` words;
    slab `h` is that table XOR the sum of the higher rows selected by the
    bits of `h`. Going from `h - 1` to `h` flips the bits below and at
    `ctz(h)`, so the running sum moves by one precomputed prefix sum, and
    every word costs one packed XOR. The first slab starts with the zero word.
    """
    rank = int(gens.shape[0])
    low = min(rank, max(0, int(slab_rows).bit_length() - 1))
    table = _packed_span(gens[:low])
    prefix = np.bitwise_xor.accumulate(gens[low:], axis=0)
    offset = np.zeros((int(gens.shape[1]),), dtype=LITTLE_U64)
    yield table
    for slab in range(1, 1 << (rank - low)):
        offset ^= prefix[(slab & -slab).bit_length() - 1]
        yield np.bitwise_xor(table, offset)


def _validate_stream_request(generator: np.ndarray, *, tb_eff: int) -> tuple[np.ndarray, int, int, int, int]:
    gen = as_bin_matrix(generator)
    rank, cols = (int(value) for value in gen.shape)
    if rank > _MAX_HISTOGRAM_RANK:
        raise ValueError(
            f"rank {rank} exceeds the exact histogram limit {_MAX_HISTOGRAM_RANK}; "
            "2^rank counts would overflow signed 64-bit histogram counters"
        )
    if cols % tb_eff != 0:
        raise ValueError(f"matrix column count must be divisible by tb={tb_eff}; got {cols}")
    return gen, rank, cols, int(tb_eff), 1 << rank


def stream_binary_codeword_weight_histograms(
    generator: np.ndarray,
    *,
    tb: int = 1,
    max_bytes: int | None = None,
    max_states: int = DEFAULT_EXACT_ENUMERATION_MAX_STATES,
    block_rows: int = _DEFAULT_SLAB_ROWS,
    timeout_sec: float = 0.0,
) -> dict[str, object]:
    """Count an independent generator's rowspace without materializing it.

    The rowspace is evaluated in bounded packed slabs (see
    `rowspace_slabs`). The result is exact-or-error: a positive timeout
    raises before any partial histogram can escape. `block_weight_counts` is
    included for aligned `tb > 1` input.
    """
    tb_eff = _positive_index(tb, name="tb")
    budget = default_memory_budget_bytes() if max_bytes is None else _positive_index(max_bytes, name="max_bytes")
    state_limit = _positive_index(max_states, name="max_states")
    requested_block_rows = _positive_index(block_rows, name="block_rows")
    timeout = _nonnegative_finite_real(timeout_sec, name="timeout_sec")
    gen, rank, cols, tb_eff, total_states = _validate_stream_request(generator, tb_eff=tb_eff)
    if total_states > state_limit:
        raise ValueError(
            "exact enumeration state preflight failed: "
            f"rank={rank}, width={cols}, total_states={total_states}, "
            f"max_states={state_limit}"
        )
    slab_rows, working_bytes = _rowspace_stream_plan(
        rank=rank,
        cols=cols,
        tb=tb_eff,
        max_bytes=budget,
        block_rows=requested_block_rows,
    )
    hamming = np.zeros((cols + 1,), dtype=np.int64)
    block_cols = cols // tb_eff
    block_counts = np.zeros((block_cols + 1,), dtype=np.int64) if tb_eff > 1 else None
    deadline = time.perf_counter() + timeout if timeout > 0.0 else None
    states_done = 0
    for states in rowspace_slabs(pack_rows(gen), slab_rows):
        remaining_sec()
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError(
                "exact enumeration timed out before completion: "
                f"states={states_done}/{total_states}, rank={rank}, width={cols}"
            )
        hamming_weights = np.sum(bitwise_population_count(states), axis=1, dtype=np.int64)
        hamming += np.bincount(hamming_weights, minlength=cols + 1)
        if block_counts is not None:
            dense = np.unpackbits(states.view(np.uint8), axis=1, count=cols, bitorder="little")
            support = np.any(dense.reshape((-1, tb_eff, block_cols)), axis=1)
            block_weights = np.sum(support, axis=1, dtype=np.int64)
            block_counts += np.bincount(block_weights, minlength=block_cols + 1)
        states_done += int(states.shape[0])
    result: dict[str, object] = {
        "weight_counts": {str(i): int(count) for i, count in enumerate(hamming.tolist()) if int(count) > 0},
        "codewords": int(total_states),
        "enumeration_mode": "streaming",
        "enumeration_working_bytes": int(working_bytes),
        "enumeration_block_rows": int(slab_rows),
    }
    if block_counts is not None:
        result["block_weight_counts"] = {
            str(i): int(count) for i, count in enumerate(block_counts.tolist()) if int(count) > 0
        }
    return result


def packed_rowspace(basis: np.ndarray) -> np.ndarray:
    """Every word of `rowspace(basis)` as packed little-endian `uint64` rows.

    Word `i` is the sum of the basis rows selected by the bits of `i` (the
    zero word first). Each doubling step is one vectorized XOR, so the
    `2**rank` words cost one packed-row XOR each.
    """
    return _packed_span(pack_rows(as_bin_matrix(basis)))


def enumerate_binary_codewords(generator: np.ndarray) -> np.ndarray:
    """Every word of the rowspace of a small binary generator matrix as dense `int8` rows.

    The order is that of `packed_rowspace` (zero word first).
    """
    gen = as_bin_matrix(generator)
    return unpack_rows(packed_rowspace(gen), column_count=int(gen.shape[1])).astype(np.int8, copy=False)


def _as_dense_binary_rows(rows: np.ndarray) -> np.ndarray:
    """Keep canonical dense rows zero-copy and normalize other inputs once."""
    raw = np.asarray(rows)
    if raw.ndim != 2:
        return as_bin_matrix(rows)
    if raw.dtype in {np.dtype(np.int8), np.dtype(np.uint8), np.dtype(bool)} and (
        not raw.size or (int(raw.min()) >= 0 and int(raw.max()) <= 1)
    ):
        return raw
    return as_bin_matrix(raw)


def _packed_binary_row_keys(rows: np.ndarray, *, n_cols: int) -> np.ndarray:
    """Return exact fixed-width packed keys without per-row Python objects."""
    dense = _as_dense_binary_rows(rows)
    if int(dense.shape[1]) != int(n_cols):
        raise ValueError(f"row column count {int(dense.shape[1])} != packed key column count {int(n_cols)}")
    return PackedRows.from_dense(dense).void_keys()


def has_novel_nonzero_rows(
    reference_rows: np.ndarray,
    candidate_rows: np.ndarray,
) -> bool:
    """Return whether a nonzero candidate is absent from the reference rows.

    Exact packed keys avoid a Python `bytes` allocation per row. Work is
    chunked by dense byte count so wide DEM matrices pack in bounded pieces.
    """
    reference = np.asarray(reference_rows)
    candidates = np.asarray(candidate_rows)
    if reference.ndim != 2 or candidates.ndim != 2:
        raise ValueError("packed row subset checks require two matrices")
    n_cols = int(reference.shape[1])
    if int(candidates.shape[1]) != n_cols:
        raise ValueError(f"candidate column count {int(candidates.shape[1])} != reference column count {n_cols}")
    rows_per_chunk = max(1, _PACKED_ROW_CHECK_CHUNK_VALUES // max(1, n_cols))
    reference_chunks: list[np.ndarray] = [
        _packed_binary_row_keys(reference[start : start + rows_per_chunk], n_cols=n_cols)
        for start in range(0, int(reference.shape[0]), rows_per_chunk)
    ]
    if not reference_chunks:
        reference_keys = PackedRows.empty(n_cols).void_keys()
    else:
        combined = reference_chunks[0] if len(reference_chunks) == 1 else np.concatenate(reference_chunks)
        reference_keys = np.unique(combined)
    del reference_chunks

    for start in range(0, int(candidates.shape[0]), rows_per_chunk):
        chunk = candidates[start : start + rows_per_chunk]
        nonzero = np.any(chunk != 0, axis=1)
        if not bool(np.any(nonzero)):
            continue
        keys = _packed_binary_row_keys(chunk, n_cols=n_cols)
        positions = np.searchsorted(reference_keys, keys)
        present = np.zeros(int(keys.size), dtype=bool)
        inside = positions < int(reference_keys.size)
        if bool(np.any(inside)):
            present[inside] = reference_keys[positions[inside]] == keys[inside]
        if bool(np.any(nonzero & ~present)):
            return True
    return False


def packed_row_first_occurrence_indices(packed: np.ndarray) -> np.ndarray:
    """Return the first-occurrence index of every distinct packed row.

    `packed` holds one little-endian `np.packbits` row per source row.
    The indices come back in the sorted order of the packed byte keys --
    exactly as `np.unique(..., return_index=True)` reports them -- so a
    caller that wants input order sorts them, while a caller that ranks the
    survivors by weight can gather with them directly. This is the single
    owner of the packed-key dedup step; `dedup_binary_rows` and the
    weight-ordering and in-place store paths all build on it.
    """
    packed = np.ascontiguousarray(packed)
    row_bytes = packed.view(np.dtype((np.void, int(packed.shape[1]) * packed.dtype.itemsize))).ravel()
    return np.unique(row_bytes, return_index=True)[1]


def packed_rows_strictly_ascending(byte_rows: np.ndarray, weights: np.ndarray, *, chunk_rows: int = 65536) -> bool:
    """Whether rows ascend strictly by `(weight, packed byte key)`.

    Such rows are distinct and already in the order the canonical dedup
    produces (weight, then the byte order `packed_row_first_occurrence_indices`
    sorts keys by), so callers can skip the sort. One chunked pass compares
    each row with its successor of equal weight.
    """
    row_count = int(byte_rows.shape[0])
    if row_count < 2:
        return True
    step = np.diff(weights)
    if bool(np.any(step < 0)):
        return False
    tied = np.flatnonzero(step == 0)
    if int(tied.size) == 0:
        return True
    width = int(byte_rows.shape[1])
    if width == 0:
        return False
    if width in (1, 2, 4, 8) and byte_rows.flags.c_contiguous and (byte_rows.ctypes.data % width) == 0:
        key_dtype = np.dtype(np.uint8) if width == 1 else np.dtype(f">u{width}")
        keys = byte_rows.view(key_dtype).reshape(row_count)
        if int(tied.size) == row_count - 1:
            return bool(np.all(keys[:-1] < keys[1:]))
        return bool(np.all(keys[tied] < keys[tied + 1]))
    table: np.ndarray = (
        byte_rows.view(">u8")
        if width > 8 and (width & 7) == 0 and byte_rows.flags.c_contiguous and (byte_rows.ctypes.data & 7) == 0
        else byte_rows
    )
    for start in range(0, int(tied.size), max(1, int(chunk_rows))):
        index = tied[start : start + chunk_rows]
        left = table[index]
        right = table[index + 1]
        differs = left != right
        first = differs.argmax(axis=1)
        local = np.arange(int(index.size))
        if not bool(differs[local, first].all()) or bool(np.any(left[local, first] > right[local, first])):
            return False
    return True


def stable_unique_packed_rows(rows: PackedRows) -> tuple[PackedRows, int, np.ndarray]:
    """Distinct packed rows in first-seen order, the number of duplicates dropped, and their Hamming weights."""
    hamming = rows.hamming_weights()
    if len(rows) < 2 or packed_rows_strictly_ascending(rows.byte_rows(), hamming):
        return rows, 0, hamming
    first = np.sort(packed_row_first_occurrence_indices(rows.byte_rows()))
    if int(first.size) == len(rows):
        return rows, 0, hamming
    return rows[first], len(rows) - int(first.size), hamming[first]


def sorted_unique_binary_rows(rows: np.ndarray) -> np.ndarray:
    """The distinct rows of a 0/1 matrix in lexicographic order, as `int8`.

    Equal to `np.unique(rows, axis=0)`, found by one sort of the packed rows:
    big-endian bit packing keeps the rows' lexicographic order.
    """
    bits = np.asarray(rows, dtype=np.uint8)
    if int(bits.shape[0]) == 0 or int(bits.shape[1]) == 0:
        return np.unique(bits, axis=0).astype(np.int8)
    packed = np.ascontiguousarray(np.packbits(bits, axis=1))
    keys = np.unique(packed.view(np.dtype((np.void, packed.shape[1]))).ravel())
    return np.unpackbits(keys.view(np.uint8).reshape(len(keys), -1), axis=1, count=bits.shape[1]).view(np.int8)


def dedup_binary_rows(
    *matrices: np.ndarray,
    drop_zero: bool = True,
    return_added: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Concatenate binary matrices and keep each row's first occurrence.

    Args:
        *matrices: Row matrices in input order.
        drop_zero: Remove zero rows from both the result and added count.
        return_added: Also count distinct rows first contributed after matrices[0],
            excluding rows already present in matrices[0].

    Returns:
        An int8 row matrix of shape (k, ncols), including k=0, or (rows, added_count).
        Deduplication uses exact row bytes in argument and first-seen row order.
        Width comes from the first positive-width input.
        An empty input list gives shape (0, 0).
    """
    arrays: list[np.ndarray] = []
    for matrix in matrices:
        if (
            isinstance(matrix, np.ndarray)
            and matrix.ndim == 2
            and matrix.dtype == np.int8
            and (matrix.size == 0 or (int(matrix.min()) >= 0 and int(matrix.max()) <= 1))
        ):
            # Retained-row owners already hold canonical int8 bits. Avoid
            # normalizing those into a second full buffer when every row is
            # already unique.
            arrays.append(matrix)
            continue
        arrays.append(as_bin_matrix(matrix))
    ncols = 0
    for arr in arrays:
        if int(arr.shape[1]) > 0:
            ncols = int(arr.shape[1])
            break

    for arr in arrays:
        if arr.shape[0] and int(arr.shape[1]) != ncols:
            raise ValueError(f"binary row matrices must share a column count ({int(arr.shape[1])} != {ncols})")

    nonempty = [arr for arr in arrays if int(arr.shape[0])]
    if not nonempty:
        deduped = np.zeros((0, ncols), dtype=np.int8)
        return (deduped, 0) if return_added else deduped

    # Concatenate only when the rows span multiple input buffers.
    # For the overwhelmingly common one-buffer case, keeping `combined` as
    # the input array lets the all-unique fast path return that authoritative
    # buffer unchanged.
    combined = nonempty[0] if len(nonempty) == 1 else np.concatenate(nonempty, axis=0)
    original_indices = np.arange(int(combined.shape[0]), dtype=np.int64) if return_added else None
    if drop_zero:
        nonzero = np.any(combined, axis=1)
        if not bool(np.all(nonzero)):
            combined = combined[nonzero]
            if original_indices is not None:
                original_indices = original_indices[nonzero]

    if int(combined.shape[0]) == 0:
        deduped = np.zeros((0, ncols), dtype=np.int8)
        first_indices = original_indices
    elif ncols == 0:
        deduped = combined[:1]
        first_indices = None if original_indices is None else original_indices[:1]
    elif int(combined.shape[0]) == 1:
        deduped = combined
        first_indices = original_indices
    else:
        first_local = packed_row_first_occurrence_indices(np.packbits(combined, axis=1, bitorder="little"))
        first_local.sort(kind="stable")
        if int(first_local.size) == int(combined.shape[0]):
            deduped = combined
            first_indices = original_indices
        else:
            deduped = combined[first_local]
            first_indices = None if original_indices is None else original_indices[first_local]

    # Rows from matrices[1:] follow every row of matrices[0] in `combined`.
    # Count only first occurrences beyond that boundary; dropped zero rows and
    # duplicates of a first-matrix row therefore contribute nothing.
    if return_added:
        assert first_indices is not None
        first_matrix_rows = int(arrays[0].shape[0]) if arrays else 0
        n_added = int(np.count_nonzero(first_indices >= first_matrix_rows))
        return deduped, int(n_added)
    return deduped
