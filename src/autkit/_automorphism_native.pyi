"""Typed surface for the optional in-process automorphisms nanobind extension.

Each entry point runs one `automorphisms` invocation in process: `argv`
carries the executable's flags, so the native parser owns option semantics.
The adapters in `autkit.automorphism.search_pipeline` build that argv and
are the caller-facing surface; these functions accept positional or keyword
arguments. Matrix inputs are C-contiguous 2-D `int8` arrays, passed
without conversion.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

_MatrixLike = npt.NDArray[np.int8]
_BlobLike = bytes

IN_PROCESS_DESAUTO_MAX_DEGREE: int
"""Longest code the in-process Desauto solver takes; a longer one goes to Leon."""
IN_PROCESS_DESAUTO_MAX_INVARIANT_ROWS: int
"""Most invariant rows, each block row once, the in-process Desauto solver takes; more go to Leon."""
LEON_COMPILED_BASE_SIZE: int
"""The base size Leon's `large` build compiles in: its `-mb` default."""

def _gf2_matmul_u8_into(
    left: npt.NDArray[Any],
    right: npt.NDArray[Any],
    out: npt.NDArray[np.uint8],
    max_table_bytes: int = ...,
) -> None:
    """Fill writable C-contiguous 2-D `uint8` `out` without conversion.

    Args:
        left: 2-D binary operand with strict 0/1 values.
        right: 2-D binary operand with strict 0/1 values; its row count equals
            the column count of `left`.
        out: Destination of shape `(left.shape[0], right.shape[1])`. It must be
            writable, C-contiguous and `uint8`; the exact GF(2) product is
            written in place, so no result array is allocated.
        max_table_bytes: Maximum bytes allowed for an internal 4-bit M4RI table.
    """
    ...

def _gf2_matmul_u8_is_zero(
    left: npt.NDArray[Any],
    right: npt.NDArray[Any],
    max_table_bytes: int = ...,
) -> bool:
    """Whether the GF(2) product of `left` and `right` is identically zero."""
    ...

def _gf2_pack_rows_u8_into(
    matrix: npt.NDArray[np.uint8],
    packed: npt.NDArray[np.uint64],
) -> None:
    """Pack low bits of `matrix` (`rows x cols` `uint8`) into `packed` (`rows x ceil(cols / 64)` `uint64`)."""
    ...

def _gf2_matmul_u8_packed_right_into(
    left: npt.NDArray[np.uint8],
    packed_right: npt.NDArray[np.uint64],
    out: npt.NDArray[np.uint8],
    cols: int,
    max_table_bytes: int = ...,
) -> None:
    """Multiply `left` (`rows x inner` `uint8`) by pre-packed `packed_right` (`inner x words` `uint64`) into `out`."""
    ...

def _gf2_matmul_u8_packed_right_is_zero(
    left: npt.NDArray[np.uint8],
    packed_right: npt.NDArray[np.uint64],
    cols: int,
    max_table_bytes: int = ...,
) -> bool:
    """Whether the GF(2) product of `left` with pre-packed `packed_right` is identically zero."""
    ...

def _gf2_rowspace_membership_u64(
    rows: npt.NDArray[np.uint64],
    basis: npt.NDArray[np.uint64],
    pivots: npt.NDArray[np.int64],
    member: npt.NDArray[np.uint8],
) -> None:
    """Mark packed rows that lie in the row space of a fully reduced basis.

    Args:
        rows: C-contiguous 2-D `uint64` array of packed rows (little-endian bits in
            little-endian words).
        basis: Packed basis rows in the same layout, with the same word count as `rows`.
        pivots: C-contiguous 1-D `int64` pivot column of each basis row; the basis
            must be fully reduced (zero in every other pivot column).
        member: Writable C-contiguous 1-D `uint8` output, one entry per row: `1`
            when the row lies in the row space, else `0`. Nothing is converted.
    """
    ...

def _gf2_component_labels_u64(
    rows: npt.NDArray[np.uint64],
    cols: int,
    tb: int,
    labels: npt.NDArray[np.int32],
) -> None:
    """Label positions with the smallest position of their direct-sum component.

    Column `c` of a row is position `c % (cols // tb)`; two positions share
    a component when one row meets both.

    Args:
        rows: C-contiguous 2-D `uint64` packed rows, `ceil(cols / 64)` words
            each, with no bit set past `cols`.
        cols: Row width, a multiple of `tb`.
        tb: Number of coordinate blocks.
        labels: Writable C-contiguous 1-D `int32` output of `cols // tb`
            entries. Nothing is converted.
    """
    ...

def _gf2_reduce_by_basis_u64(
    work: npt.NDArray[np.uint64],
    basis: npt.NDArray[np.uint64],
    pivots: npt.NDArray[np.int64],
) -> None:
    """Reduce packed rows in place by a fully reduced basis.

    Each row of `work` has every pivot column cleared by XORing the basis
    rows of the pivots it meets. Words past the pivot columns are carried
    along, so a basis with its transform words appended reduces rows with
    coefficient words appended and leaves the coefficients there.

    Args:
        work: Writable C-contiguous 2-D `uint64` packed rows.
        basis: Packed basis rows with the word count of `work`.
        pivots: C-contiguous 1-D `int64` pivot column of each basis row; the
            basis must be zero in every other pivot column. Nothing is
            converted.
    """
    ...

def _gf2_permutations_preserve_rowspace_u64(
    rows: npt.NDArray[np.uint64],
    basis: npt.NDArray[np.uint64],
    pivots: npt.NDArray[np.int64],
    perms: npt.NDArray[np.int64],
    member: npt.NDArray[np.uint8],
) -> None:
    """Mark the column permutations that map every packed row into the row space of a reduced basis.

    Args:
        rows: C-contiguous 2-D `uint64` array of packed rows (little-endian bits in
            little-endian words), zero past the permutation degree.
        basis: Packed basis rows in the same layout, with the same word count as `rows`.
        pivots: C-contiguous 1-D `int64` pivot column of each basis row; the basis
            must be fully reduced (zero in every other pivot column).
        perms: C-contiguous 2-D `int64` array, one permutation per row in image
            form (column `c` moves to `perm[c]`); its width is the degree, which
            fills the packed words.
        member: Writable C-contiguous 1-D `uint8` output, one entry per
            permutation: `1` when it maps every row into the row space, else `0`.

    Raises:
        ValueError: The shapes disagree, a row has a bit past the degree, or an
            image or pivot is outside the degree.
    """
    ...

def _gf2_extend_basis_u64(work: npt.NDArray[np.uint64], reduced: int) -> int:
    """Extend a reduced basis by further packed rows, in place.

    Args:
        work: Writable C-contiguous 2-D `uint64` array of packed rows
            (little-endian bits in little-endian words). Nothing is converted.
        reduced: The number of leading rows that already form a fully reduced basis in
            natural column order (zero for none). A zero row, decreasing pivots or
            a pivot bit set in another basis row raises `ValueError`.

    Returns:
        The GF(2) rank of all rows; the leading `rank` rows of `work` are
        then the fully reduced basis of their span.
    """
    ...

def _gf2_rref_u64(
    work: npt.NDArray[np.uint64],
    transform: npt.NDArray[np.uint64] | None = None,
    columns: npt.NDArray[np.int64] | None = None,
    column_count: int = 0,
    start_row: int = 0,
    timeout_sec: float = 0.0,
    check: Callable[[], object] | None = None,
) -> tuple[int, list[int], bool]:
    """Row-reduce packed rows in place over GF(2).

    Args:
        work: Writable C-contiguous 2-D `uint64` array of packed rows
            (little-endian bits in little-endian words). Nothing is converted.
        transform: Optional writable C-contiguous 2-D `uint64` array with one row per
            `work` row; it receives the same row operations.
        columns: Optional C-contiguous 1-D `int64` column order; each entry must lie
            inside the packed width. Without it the columns are
            `0..column_count-1` in order.
        column_count: Number of leading columns reduced when `columns` is `None`.
        start_row: First row searched for pivots; rows above it are still cleared.
        timeout_sec: Seconds after which the reduction stops (`0` = no limit).
        check: Optional callable polled with the GIL held at coarse intervals; an
            exception it raises ends the call.

    Returns:
        The next pivot row, the pivot columns in pivot-row order, and whether
        `timeout_sec` passed before the reduction finished.
    """
    ...

def run_native_automorphisms_binary(
    matrix_blob: _BlobLike,
    vectors_blob: _BlobLike | None = ...,
    argv: list[str] = ...,
) -> dict[str, Any]:
    """Run automorphisms in-process from compact `.bmat` payloads.

    Args:
        matrix_blob: Matrix encoded in the compact `.bmat` byte format, avoiding an ndarray
            round trip.
        vectors_blob: Optional invariant rows in the same format. `None` is the default.
        argv: `automorphisms` flags without the program name.

    Returns:
        The same payload the `automorphisms` executable prints: status, group
        order, generators, resolved budgets, and the certificate fields.
    """
    ...

def run_native_low_weight(
    matrix: _MatrixLike,
    argv: list[str] = ...,
) -> tuple[dict[str, Any], bytes]:
    """Run only the low-weight stage and return `(payload, vectors_blob)`.

    Args:
        matrix: Binary generator or check matrix with strict 0/1 values.
        argv: `automorphisms` flags without the program name. The full flag parser
            runs, so an explicit `--backend none` -- what the Python adapters
            pass -- is what confines the run to the low-weight stage; every other
            argv, including an empty one, selects the `desauto` default and
            dispatches the automorphism backend.

    Returns:
        The low-weight payload and the retained rows encoded as a compact
        `.bmat` blob, so no dense row list is materialized in Python.
    """
    ...

def run_native_low_weight_binary(
    matrix_blob: _BlobLike,
    argv: list[str] = ...,
    vectors_blob: _BlobLike | None = ...,
) -> tuple[dict[str, Any], bytes]:
    """Run the low-weight stage from a compact `.bmat` matrix payload.

    Args:
        matrix_blob: Matrix encoded in the compact `.bmat` byte format.
        argv: `automorphisms` flags without the program name; `--backend none`
            confines the run to the low-weight stage, as
            `run_native_low_weight` describes.
        vectors_blob: Optional supplied invariant rows in the `.bmat` format,
            as on `run_native_automorphisms_binary`; with `--lw-mode external`
            they are the returned rows, deduplicated.

    Returns:
        The same pair as `run_native_low_weight`.
    """
    ...

def run_native_low_weight_store_binary(
    matrix_blob: _BlobLike,
    output_path: str,
    argv: list[str] = ...,
) -> dict[str, Any]:
    """Run the low-weight stage from compact `.bmat` input and stream a `.cw.npz` store.

    Args:
        matrix_blob: Matrix encoded in the compact `.bmat` byte format.
        output_path: Destination `.cw.npz` path written by the native streamer.
        argv: `automorphisms` flags without the program name; `--backend none`
            confines the run to the low-weight stage, as
            `run_native_low_weight` describes.

    Returns:
        The low-weight payload including the `codeword_output_*` store
        metadata.
    """
    ...
