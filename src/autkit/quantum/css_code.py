"""CSS-code input normalization for native workflows.

This module provides the small amount of GF(2) linear algebra needed by the
C++/native report paths. It avoids optional reference dependencies so default
installs can resolve CSS inputs directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .._linalg.gf2_matmul import gf2_matmul, gf2_matmul_is_zero
from .._linalg.gf2_rref import (
    gf2_independent_row_mask,
    gf2_inverse,
    gf2_rank,
    gf2_reduce,
    gf2_rref_basis,
    rref_packed_inplace,
)
from .._linalg.packing import LITTLE_U64, pack_rows, unpack_rows
from ..matrix_io import _resolve_binary_matrix_input


@dataclass(frozen=True, slots=True)
class CSSValidationReport:
    """Row reductions applied while preparing a validated CSS code.

    Invalid inputs raise before a report is returned, so every returned code
    has commuting checks, nontrivial logicals, consistent ranks and an
    identity `LX @ LZ.T` pairing.  The row-drop counts are recorded because
    preparation accepts redundant logical rows and normalizes them to an
    independent quotient basis.
    """

    dropped_redundant_lx_rows: int
    dropped_redundant_lz_rows: int


@dataclass(frozen=True, slots=True)
class PreparedCSSCode:
    """Validated, immutable CSS stabilizer and logical matrices."""

    sx: np.ndarray
    sz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    n: int
    k: int
    rank_x: int
    rank_z: int
    validation: CSSValidationReport

    def as_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return matrices in `(SX, LX, SZ, LZ)` order."""
        return self.sx, self.lx, self.sz, self.lz


def _as_width(matrix: object, width: int) -> np.ndarray:
    arr = _resolve_binary_matrix_input(matrix, allow_none=True)
    if arr.size == 0:
        if matrix is not None and arr.ndim == 2 and int(arr.shape[1]) not in {0, int(width)}:
            raise ValueError(f"matrix width mismatch: expected {width}, got {arr.shape[1]}")
        return np.zeros((0, int(width)), dtype=np.int8)
    if int(arr.shape[1]) != int(width):
        raise ValueError(f"matrix width mismatch: expected {width}, got {arr.shape[1]}")
    return (arr & 1).astype(np.int8, copy=False)


def _howell_form_gf2(
    matrix: np.ndarray,
    *,
    width: int | None = None,
    r0: int = 0,
    n_cols: int | None = None,
) -> np.ndarray:
    """Return the binary Howell/RREF form used for CSS input normalization.

    The Howell convention: the first `r0` rows stay in place while lower rows
    are reduced and pivots are cleared from earlier rows. CSS input
    normalization relies on it for the logical basis.

    Packed little-endian 64-bit word elimination (see
    `autkit._linalg.gf2_rref.gf2_reduce`): pivot search restricted to rows at
    or below the current pivot row, full (reduced) elimination over every
    other row -- both above and below the pivot -- so the result is
    bit-for-bit identical to the dense reference.
    """
    dense = _resolve_binary_matrix_input(matrix, allow_none=True) if width is None else _as_width(matrix, int(width))
    if dense.shape[0] == 0:
        return np.zeros((0, int(dense.shape[1])), dtype=np.int8)
    rows, cols = dense.shape
    limit = cols if n_cols is None else min(max(0, int(n_cols)), cols)
    row = min(max(0, int(r0)), rows)
    work, _, _ = gf2_reduce(dense, columns=limit, start_row=row)
    keep_mask = np.asarray(work.any(axis=1), dtype=bool)
    keep_mask[: min(rows, max(0, int(r0)))] = True
    if not keep_mask.any():
        return np.zeros((0, int(cols)), dtype=np.int8)
    return np.asarray(work[keep_mask], dtype=np.int8)


def gf2_kernel_basis(matrix: np.ndarray, *, width: int) -> np.ndarray:
    """Return canonical rows `K` satisfying `K @ matrix.T == 0` over GF(2)."""
    width_i = int(width)
    if width_i < 0:
        raise ValueError("width must be nonnegative")
    arr = _as_width(matrix, width_i)
    if width_i == 0:
        return np.zeros((0, 0), dtype=np.int8)
    rref, pivots = gf2_rref_basis(arr)
    return _kernel_from_rref(rref, pivots, width=width_i)


def _kernel_from_rref(rref: np.ndarray, pivots: Sequence[int], *, width: int) -> np.ndarray:
    """Return the canonical kernel rows of a matrix from its nonzero RREF rows and pivots."""
    # For an RREF row `r` with pivot `p`, a nullspace vector associated
    # with free column `f` has x[f] = 1 and x[p] = r[f].  Constructing those
    # vectors directly uses O((n-rank) * n) storage, with no n-by-n transform.
    free_mask = np.ones(width, dtype=bool)
    if pivots:
        free_mask[np.asarray(pivots, dtype=np.intp)] = False
    free_columns = np.flatnonzero(free_mask)
    if free_columns.size == 0:
        return np.zeros((0, width), dtype=np.int8)
    kernel = np.zeros((int(free_columns.size), width), dtype=np.int8)
    kernel[np.arange(int(free_columns.size)), free_columns] = 1
    if pivots:
        kernel[:, np.asarray(pivots, dtype=np.intp)] = rref[:, free_columns].T
    return _howell_form_gf2(kernel, width=width)


def _css_get_lx_css_logical(SX: np.ndarray, SZ: np.ndarray, *, width: int) -> np.ndarray:
    """Derive X logicals as the Howell-reduced quotient of `ker(SZ)` by the rowspace of `SX`."""
    return _quotient_basis(gf2_kernel_basis(SZ, width=int(width)), _as_width(SX, int(width)), width=int(width))


def _quotient_basis(candidates: np.ndarray, subspace: np.ndarray, *, width: int) -> np.ndarray:
    """Howell-reduced basis of `rowspan(candidates)` modulo `rowspan(subspace)`."""
    if candidates.shape[0] == 0:
        return np.zeros((0, int(width)), dtype=np.int8)
    combined = np.vstack([candidates, subspace]) if subspace.size else candidates.copy()
    residual = _howell_form_gf2(combined, width=int(width), r0=int(candidates.shape[0]))
    return _howell_form_gf2(residual[: int(candidates.shape[0])], width=int(width))


def _lxz_diag_css_logical(primary: np.ndarray, dual: np.ndarray, *, width: int) -> np.ndarray:
    """Canonicalize `primary` so `primary @ dual.T` starts with identity."""
    left = _as_width(primary, int(width))
    right = _as_width(dual, int(width))
    rows = int(right.shape[0])
    if rows == 0:
        return np.zeros((0, int(width)), dtype=np.int8)
    if left.shape[0] == 0:
        return np.zeros((0, int(width)), dtype=np.int8)
    overlap = gf2_matmul(left, right.T)
    augmented = np.hstack([overlap, left]).astype(np.int8, copy=False)
    # The reduction of [overlap | primary] scans the `width` leading columns.
    reduced = _howell_form_gf2(augmented, width=int(rows + width), n_cols=int(width))
    out = reduced[:rows, rows:]
    return (out & 1).astype(np.int8, copy=False)


def _dual_logicals(SX: np.ndarray, LX: np.ndarray, *, width: int) -> np.ndarray:
    lz_candidates = gf2_kernel_basis(SX, width=int(width))
    return _lxz_diag_css_logical(lz_candidates, LX, width=int(width))


def _quotient_independent_rows(rows: np.ndarray, subspace: np.ndarray, *, width: int) -> np.ndarray:
    """Keep first-seen rows independent modulo `rowspan(subspace)`."""
    candidates = _as_width(rows, int(width))
    if int(candidates.shape[0]) == 0:
        return np.zeros((0, int(width)), dtype=np.int8)
    base, _ = gf2_rref_basis(_as_width(subspace, int(width)))
    combined = np.vstack([base, candidates])
    independent = gf2_independent_row_mask(combined)
    selected = independent[int(base.shape[0]) :]
    return np.ascontiguousarray(candidates[selected], dtype=np.int8)


def _freeze_binary_matrix(matrix: np.ndarray, *, width: int) -> np.ndarray:
    """Return contiguous binary storage backed by an immutable byte buffer."""
    out = np.array(_as_width(matrix, int(width)), dtype=np.int8, copy=True, order="C")
    return np.frombuffer(out.tobytes(order="C"), dtype=np.int8).reshape(out.shape)


def _commutes(left: np.ndarray, right: np.ndarray) -> bool:
    if int(left.shape[0]) == 0 or int(right.shape[0]) == 0:
        return True
    return gf2_matmul_is_zero(left, right.T)


def _packed_rref(rows: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """The nonzero RREF rows of trusted 0/1 rows, packed, and their pivot columns."""
    work = pack_rows(rows)
    rank, pivots = rref_packed_inplace(work, columns=int(rows.shape[1]))
    return work[:rank], pivots


@dataclass(frozen=True, slots=True)
class CSSChecks:
    """Commuting X and Z checks with the row reduction of each check matrix.

    `x_rref` and `z_rref` hold the nonzero RREF rows of `sx` and `sz`, packed
    in little-endian 64-bit words, and `x_pivots` and `z_pivots` their pivot
    columns. The logical basis is derived from them on request.
    """

    sx: np.ndarray
    sz: np.ndarray
    x_rref: np.ndarray
    x_pivots: tuple[int, ...]
    z_rref: np.ndarray
    z_pivots: tuple[int, ...]

    @property
    def n(self) -> int:
        """The number of qubits."""
        return int(self.sx.shape[1])

    @property
    def rank_x(self) -> int:
        """The rank of the X checks."""
        return int(self.x_rref.shape[0])

    @property
    def rank_z(self) -> int:
        """The rank of the Z checks."""
        return int(self.z_rref.shape[0])

    @property
    def k(self) -> int:
        """The number of logical qubits, `n - rank(SX) - rank(SZ)`."""
        return self.n - self.rank_x - self.rank_z

    def stabilizer_rref(self) -> np.ndarray:
        """The packed RREF of the `[X|Z]` stabilizer rows `[[SX, 0], [0, SZ]]`.

        The X rows hold every pivot left of column `n`, so the reduction is
        the X reduction followed by the Z reduction shifted `n` columns.
        """
        n = self.n
        words = (2 * n + 63) // 64
        out = np.zeros((self.rank_x + self.rank_z, words), dtype=LITTLE_U64)
        out[: self.rank_x, : self.x_rref.shape[1]] = self.x_rref
        z_rows = out[self.rank_x :]
        offset, shift = divmod(n, 64)
        z_words = int(self.z_rref.shape[1])
        if shift == 0:
            z_rows[:, offset : offset + z_words] = self.z_rref
        else:
            z_rows[:, offset : offset + z_words] |= self.z_rref << np.uint64(shift)
            carry = (self.z_rref >> np.uint64(64 - shift))[:, : words - offset - 1]
            z_rows[:, offset + 1 : offset + 1 + carry.shape[1]] |= carry
        return out

    def logicals(self) -> tuple[np.ndarray, np.ndarray]:
        """Derive the canonical `(LX, LZ)` basis, paired so that `LX @ LZ.T` is the identity.

        `LX` is the Howell-reduced quotient of `ker(SZ)` by the rowspace of
        `SX`, and `LZ` the canonical rows of `ker(SX)` dual to it.
        """
        width = self.n
        x_rref = unpack_rows(self.x_rref, column_count=width)
        z_rref = unpack_rows(self.z_rref, column_count=width)
        lx = _quotient_basis(_kernel_from_rref(z_rref, self.z_pivots, width=width), x_rref, width=width)
        lz = _lxz_diag_css_logical(_kernel_from_rref(x_rref, self.x_pivots, width=width), lx, width=width)
        return _freeze_binary_matrix(lx, width=width), _freeze_binary_matrix(lz, width=width)


def css_checks(SX: object, SZ: object) -> CSSChecks:
    """Validate commuting CSS checks and reduce each check matrix once.

    Raises:
        ValueError: The widths differ or `SX @ SZ.T` is nonzero over GF(2).
    """
    sx0 = _resolve_binary_matrix_input(SX, allow_none=True)
    sz0 = _resolve_binary_matrix_input(SZ, allow_none=True)
    width = max(int(sx0.shape[1]), int(sz0.shape[1]))
    sx = _freeze_binary_matrix(sx0, width=width)
    sz = _freeze_binary_matrix(sz0, width=width)
    if not _commutes(sx, sz):
        raise ValueError("CSS stabilizers must commute: SX @ SZ.T is nonzero over GF(2)")
    x_rref, x_pivots = _packed_rref(sx)
    z_rref, z_pivots = _packed_rref(sz)
    return CSSChecks(sx=sx, sz=sz, x_rref=x_rref, x_pivots=x_pivots, z_rref=z_rref, z_pivots=z_pivots)


def prepare_css_code(
    SX: object,
    LX: object | None = None,
    SZ: object | None = None,
    LZ: object | None = None,
) -> PreparedCSSCode:
    """Normalize and validate a CSS code.

    Stabilizer redundancy is retained, while redundant or stabilizer-trivial
    logical rows are reduced to their first-seen quotient basis. Returned
    matrices are owned, C-contiguous, and read-only.
    """
    SX0 = _resolve_binary_matrix_input(SX, allow_none=True)
    LX0 = None if LX is None else _resolve_binary_matrix_input(LX)
    SZ0 = None if SZ is None else _resolve_binary_matrix_input(SZ)
    LZ0 = None if LZ is None else _resolve_binary_matrix_input(LZ)
    if SZ0 is not None and LX0 is None and LZ0 is None:
        checks = css_checks(SX0, SZ0)
        lx, lz = checks.logicals()
        return PreparedCSSCode(
            sx=checks.sx,
            sz=checks.sz,
            lx=lx,
            lz=lz,
            n=checks.n,
            k=checks.k,
            rank_x=checks.rank_x,
            rank_z=checks.rank_z,
            validation=CSSValidationReport(dropped_redundant_lx_rows=0, dropped_redundant_lz_rows=0),
        )
    width = max([0] + [int(A.shape[1]) for A in (SX0, LX0, SZ0, LZ0) if A is not None])
    sx = _as_width(SX0, width)

    if SZ0 is not None:
        sz_supplied = _as_width(SZ0, width)
        if not _commutes(sx, sz_supplied):
            raise ValueError("CSS stabilizers must commute: SX @ SZ.T is nonzero over GF(2)")

    if LX0 is None:
        sz = _as_width(np.zeros((0, width), dtype=np.int8) if SZ0 is None else SZ0, width)
        lx = _css_get_lx_css_logical(sx, sz, width=width)
        dropped_lx = 0
    else:
        lx_supplied = _as_width(LX0, width)
        if SZ0 is not None and not _commutes(lx_supplied, sz_supplied):
            raise ValueError("X logicals must commute with Z checks: LX @ SZ.T is nonzero over GF(2)")
        lx = _quotient_independent_rows(lx_supplied, sx, width=width)
        dropped_lx = int(lx_supplied.shape[0] - lx.shape[0])
        sz = gf2_kernel_basis(np.vstack([sx, lx]), width=width) if SZ0 is None else _as_width(SZ0, width)

    if LZ0 is None:
        lz = _dual_logicals(sx, lx, width=width)
        dropped_lz = 0
    else:
        lz_supplied = _as_width(LZ0, width)
        if not _commutes(lz_supplied, sx):
            raise ValueError("Z logicals must commute with X checks: LZ @ SX.T is nonzero over GF(2)")
        lz = _quotient_independent_rows(lz_supplied, sz, width=width)
        dropped_lz = int(lz_supplied.shape[0] - lz.shape[0])

    rank_x = gf2_rank(sx)
    rank_z = gf2_rank(sz)
    expected_k = int(width - rank_x - rank_z)
    if expected_k < 0:
        raise ValueError(f"CSS stabilizer ranks are inconsistent with n={width}: rank(SX)+rank(SZ)={rank_x + rank_z}")
    if int(lx.shape[0]) != expected_k:
        raise ValueError(
            f"X logical quotient dimension {int(lx.shape[0])} does not match n-rank(SX)-rank(SZ)={expected_k}"
        )
    if int(lz.shape[0]) != expected_k:
        raise ValueError(
            f"Z logical quotient dimension {int(lz.shape[0])} does not match n-rank(SX)-rank(SZ)={expected_k}"
        )
    pairing = gf2_matmul(lx, lz.T)
    if expected_k:
        try:
            pairing_inverse = gf2_inverse(pairing)
        except ValueError as exc:
            raise ValueError("LX/LZ logical pairing must be nonsingular over GF(2)") from exc
        if not np.array_equal(pairing, np.eye(expected_k, dtype=np.int8)):
            lz = gf2_matmul(pairing_inverse.T, lz)

    report = CSSValidationReport(
        dropped_redundant_lx_rows=dropped_lx,
        dropped_redundant_lz_rows=dropped_lz,
    )
    return PreparedCSSCode(
        sx=_freeze_binary_matrix(sx, width=width),
        sz=_freeze_binary_matrix(sz, width=width),
        lx=_freeze_binary_matrix(lx, width=width),
        lz=_freeze_binary_matrix(lz, width=width),
        n=int(width),
        k=expected_k,
        rank_x=rank_x,
        rank_z=rank_z,
        validation=report,
    )


def css_code(
    SX: object,
    LX: object | None = None,
    SZ: object | None = None,
    LZ: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return validated `(SX, LX, SZ, LZ)` matrices for a CSS code."""
    return prepare_css_code(SX, LX=LX, SZ=SZ, LZ=LZ).as_tuple()


def css_symplectic_rows(
    SX: object,
    LX: object | None,
    SZ: object | None,
    LZ: object | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the `[X|Z]` stabilizer and logical rows of a CSS code as `int8`.

    With `LZ` given, `(SX, LX, SZ, LZ)` is an already prepared code (as
    returned by `css_code`) and is stacked as is. Without it the code is
    prepared first, deriving `LZ` (and `SZ` when it is `None`).
    """
    if LZ is None:
        SX, LX, SZ, LZ = css_code(SX, LX=LX, SZ=SZ, LZ=None)
    sx, lx, sz, lz = (np.asarray(block, dtype=np.int8) for block in (SX, LX, SZ, LZ))
    n = int(sx.shape[1])
    s_symp = np.zeros((int(sx.shape[0] + sz.shape[0]), 2 * n), dtype=np.int8)
    l_symp = np.zeros((int(lx.shape[0] + lz.shape[0]), 2 * n), dtype=np.int8)
    s_symp[: sx.shape[0], :n] = sx
    s_symp[sx.shape[0] :, n:] = sz
    l_symp[: lx.shape[0], :n] = lx
    l_symp[lx.shape[0] :, n:] = lz
    return s_symp, l_symp


def resolve_css_code_inputs(
    *,
    lx: str = "",
    hx: str = "",
    hz: str = "",
    lz: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve CSS matrix paths or text into check and logical bases.

    Accepted combinations are hx/hz, hx/hz/lx/lz, hx/lx and hz/lz.
    Missing matrices are derived from the supplied checks and logicals.

    Args:
        lx: X-logical matrix path or text; alongside hx the basis is kept as supplied.
        hx: X-check matrix path or text.
        hz: Z-check matrix path or text.
        lz: Z-logical matrix path or text; hz/lz derives SX/LX from the dual.
            Supplying both logical bases with hx/hz keeps that exported basis.

    Returns:
        (SX, LX, SZ, LZ) binary matrices.

    Raises:
        ValueError: The matrix combination or CSS code is invalid.
    """
    hx_text = str(hx).strip()
    hz_text = str(hz).strip()
    lx_text = str(lx).strip()
    lz_text = str(lz).strip()
    x_checks = hx_text
    if x_checks and hz_text:
        if bool(lx_text) != bool(lz_text):
            raise ValueError("provide both --lx and --lz with --hx/--hz, or provide neither")
        hx_matrix = _resolve_binary_matrix_input(x_checks)
        hz_matrix = _resolve_binary_matrix_input(hz_text)
        if lx_text and lz_text:
            return css_code(
                hx_matrix,
                LX=_resolve_binary_matrix_input(lx_text),
                SZ=hz_matrix,
                LZ=_resolve_binary_matrix_input(lz_text),
            )
        return css_code(hx_matrix, LX=None, SZ=hz_matrix, LZ=None)
    if x_checks and lx_text and not hz_text and not lz_text:
        return css_code(
            _resolve_binary_matrix_input(x_checks),
            LX=_resolve_binary_matrix_input(lx_text),
            SZ=None,
            LZ=None,
        )
    if hz_text and lz_text and not x_checks and not lx_text:
        dual_sx, dual_lx, dual_sz, dual_lz = css_code(
            _resolve_binary_matrix_input(hz_text),
            LX=_resolve_binary_matrix_input(lz_text),
            SZ=None,
            LZ=None,
        )
        return dual_sz, dual_lz, dual_sx, dual_lx
    raise ValueError(
        "unsupported CSS input combination; choose one of: (--hx with --hz), (--hx with --lx), or (--hz with --lz)"
    )
