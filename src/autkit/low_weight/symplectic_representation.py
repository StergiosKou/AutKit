"""Search symplectic rows and lift them to a certified tripled QPCM.

Axis maps are inverted before rows return to the input layout.
"""

from __future__ import annotations

import numpy as np

from .._choices import (
    LW_SEARCH_REPRESENTATION_CHOICES as LW_SEARCH_REPRESENTATION_CHOICES,
    LW_SEARCH_REPRESENTATION_CSS_SPLIT as LW_SEARCH_REPRESENTATION_CSS_SPLIT,
    LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT as LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT,
    LW_SEARCH_REPRESENTATION_SYMPLECTIC as LW_SEARCH_REPRESENTATION_SYMPLECTIC,
    LW_SEARCH_REPRESENTATION_TRIPLED as LW_SEARCH_REPRESENTATION_TRIPLED,
)
from .._linalg.packing import PackedRows, pack_rows, packed_hconcat
from .finalization import qpcm_tripled_third_block_matches


# GL(2, 2) axis maps act as x' = a*x ^ b*z and z' = c*x ^ d*z.
# IDs 0..3 are involutions; 4 and 5 are inverse 3-cycles.
# Their inverse is the GF(2) adjugate [[d, b], [c, a]].
_AXIS_MAP_COEFFS = np.array(
    [
        (1, 0, 0, 1),  # 0: identity
        (0, 1, 1, 0),  # 1: swap X<->Z (Hadamard-type axis relabeling)
        (1, 0, 1, 1),  # 2: swap X<->Y (S-type axis relabeling)
        (1, 1, 0, 1),  # 3: swap Z<->Y
        (0, 1, 1, 1),  # 4: cycle X->Z->Y->X
        (1, 1, 1, 0),  # 5: cycle X->Y->Z->X
    ],
    dtype=np.uint8,
)
_AXIS_MAP_INVERSE = np.array([0, 1, 2, 3, 5, 4], dtype=np.uint8)


def resolve_lw_search_representation(value: object) -> str:
    """Resolve the low-weight search-representation flag.

    `None`/`"tripled"` searches the supplied tripled representation;
    `"symplectic"` requests the certified `[X | Z]`/`tb=2` projection;
    `"css-split"` requests the certified two-sided classical search of a
    CSS-decomposable tripled QPCM; `"lc-css-split"` additionally requests
    the explicit per-qubit-axis-relabeling detection in front of the
    css-split search. Any other value raises `ValueError`.
    """
    if value is None:
        return LW_SEARCH_REPRESENTATION_TRIPLED
    if value not in LW_SEARCH_REPRESENTATION_CHOICES:
        raise ValueError(
            f"unknown low_weight_representation {value!r}; choose one of: {', '.join(LW_SEARCH_REPRESENTATION_CHOICES)}"
        )
    return str(value)


def require_certified_tripled_representation(matrix_bin: object, tb: object, *, representation: str) -> int:
    """Enforce the tripled certificate an explicit projected representation needs.

    Returns the qubit count `n`. Raises `ValueError` when `tb != 3` or
    the third block does not equal `X XOR Z`, so an explicitly requested
    representation fails on an incompatible layout.
    """
    if int(tb) == 1:
        raise ValueError(
            f"low_weight_representation={str(representation)!r} applies to kind='css' or 'qpcm'; "
            "a classical code has one coordinate block"
        )
    arr = np.asarray(matrix_bin)
    cols = int(arr.shape[1]) if arr.ndim == 2 else -1
    if (
        int(tb) != 3
        or arr.ndim != 2
        or cols <= 0
        or cols % 3 != 0
        or not qpcm_tripled_third_block_matches(np.asarray(arr, dtype=np.uint8) & 1)
    ):
        raise ValueError(
            f"low_weight_representation={str(representation)!r} requires tb=3 and a certified "
            "[X | Z | X+Z] tripled QPCM (third block equal to X XOR Z over GF(2)); "
            "an explicit representation request runs only on input that passes the tripled certificate"
        )
    return cols // 3


def require_certified_tripled_for_symplectic(matrix_bin: object, tb: object) -> int:
    """Enforce the tripled certificate an explicit `symplectic` request needs."""
    return require_certified_tripled_representation(matrix_bin, tb, representation=LW_SEARCH_REPRESENTATION_SYMPLECTIC)


def project_tripled_to_symplectic(matrix_bin: object) -> np.ndarray:
    """Project a certified tripled `[X | Z | X+Z]` matrix to `[X | Z]`."""
    arr = np.asarray(matrix_bin)
    if arr.ndim != 2 or int(arr.shape[1]) % 3 != 0:
        raise ValueError("projection expects a 2-D matrix with 3n columns")
    n = int(arr.shape[1]) // 3
    out = np.empty((int(arr.shape[0]), 2 * n), dtype=np.int8)
    np.copyto(out, arr[:, : 2 * n], casting="unsafe")
    np.bitwise_and(out, np.int8(1), out=out)
    return out


def lift_symplectic_rows_to_tripled(rows: object) -> np.ndarray:
    """Lift `[X | Z]` rows to tripled `[X | Z | X+Z]` rows.

    The lift is the rowspace bijection inverse to dropping the third block:
    per-qubit support is preserved and the tripled Hamming weight equals
    exactly twice the Pauli support weight.
    """
    arr = np.asarray(rows)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or int(arr.shape[1]) % 2 != 0:
        raise ValueError("lift expects [X | Z] rows with an even column count")
    n = int(arr.shape[1]) // 2
    out = np.empty((int(arr.shape[0]), 3 * n), dtype=np.int8)
    np.copyto(out[:, : 2 * n], arr, casting="unsafe")
    np.bitwise_and(out[:, : 2 * n], np.int8(1), out=out[:, : 2 * n])
    np.bitwise_xor(out[:, :n], out[:, n : 2 * n], out=out[:, 2 * n :])
    return out


def select_axis_canonicalization(matrix_2n: object) -> np.ndarray:
    """Choose one GL(2,2) axis-map id per qubit to reduce generator Y-content.

    Per qubit, the generator rows' non-identity symbols are counted and the
    map whose preimage of `Y` is the least frequent symbol is selected
    (identity when `Y` is already rarest, so CSS inputs -- which have no
    Y-support -- canonicalize to the identity everywhere). Ties prefer
    `Y`/`Z`/`X` in that order and involutions over 3-cycles, keeping the
    choice deterministic. The heuristic can only affect search speed and
    finite-budget recall: any per-qubit invertible axis map yields an exact,
    support-preserving, reversible search transformation.
    """
    arr = np.asarray(matrix_2n)
    if arr.ndim != 2 or int(arr.shape[1]) % 2 != 0:
        raise ValueError("axis canonicalization expects a 2-D [X | Z] matrix")
    n = int(arr.shape[1]) // 2
    lit = arr.astype(bool)
    x = lit[:, :n]
    z = lit[:, n:]
    c_x = np.sum(x & ~z, axis=0, dtype=np.int64)
    c_z = np.sum(~x & z, axis=0, dtype=np.int64)
    c_y = np.sum(x & z, axis=0, dtype=np.int64)
    ids = np.zeros(n, dtype=np.uint8)
    y_rarest = (c_y <= c_z) & (c_y <= c_x)
    z_rarest = ~y_rarest & (c_z <= c_x)
    x_rarest = ~(y_rarest | z_rarest)
    # Y rarest -> identity; Z rarest -> swap Z<->Y (id 3, fixes X);
    # X rarest -> swap X<->Y (id 2, fixes Z).
    ids[z_rarest] = 3
    ids[x_rarest] = 2
    return ids


def coerce_axis_map_ids(map_ids: object, *, n: int | None = None) -> np.ndarray:
    """Validate per-qubit GL(2,2) axis-map ids and return them as `uint8`.

    Validation happens on the caller's integer values *before* any narrowing:
    an `int64` array containing `256` is rejected before it could wrap to
    the valid id `0`. Booleans, floats, and negative or out-of-range values
    are rejected; `n` additionally pins the expected qubit count.
    """
    raw = np.asarray(map_ids)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        if raw.size and np.issubdtype(raw.dtype, np.floating):
            values = raw.astype(np.float64)
            if not np.all(np.isfinite(values)) or np.any(values != np.floor(values)):
                raise ValueError("axis map ids must be integers in 0..5")
            raw = values.astype(np.int64)
        elif raw.size:
            raise ValueError("axis map ids must be integers in 0..5")
        else:
            raw = np.zeros((0,), dtype=np.int64)
    ids64 = np.asarray(raw, dtype=np.int64).ravel()
    if n is not None and int(ids64.shape[0]) != int(n):
        raise ValueError(f"expected {int(n)} per-qubit axis map ids, got {int(ids64.shape[0])}")
    if ids64.size and (int(ids64.min()) < 0 or int(ids64.max()) > 5):
        raise ValueError("axis map ids must be in 0..5")
    return ids64.astype(np.uint8, copy=False)


def apply_axis_maps(rows_2n: object, map_ids: object, *, inverse: bool = False) -> np.ndarray:
    """Apply (or invert) per-qubit GL(2,2) axis maps to `[X | Z]` rows."""
    raw = np.asarray(rows_2n)
    if raw.dtype == np.int8 and (raw.size == 0 or (int(raw.min()) >= 0 and int(raw.max()) <= 1)):
        arr = raw
    else:
        arr = (np.asarray(rows_2n, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or int(arr.shape[1]) % 2 != 0:
        raise ValueError("axis maps expect [X | Z] rows with an even column count")
    n = int(arr.shape[1]) // 2
    ids = coerce_axis_map_ids(map_ids, n=n)
    if inverse:
        ids = _AXIS_MAP_INVERSE[ids]
    coeff = _AXIS_MAP_COEFFS[ids].astype(np.int8, copy=False)
    a = coeff[:, 0]
    b = coeff[:, 1]
    c = coeff[:, 2]
    d = coeff[:, 3]
    x = arr[:, :n]
    z = arr[:, n:]
    out = np.empty((int(arr.shape[0]), 2 * n), dtype=np.int8)
    out_x = out[:, :n]
    out_z = out[:, n:]
    np.multiply(x, a, out=out_x)
    np.bitwise_xor(out_x, z, out=out_x, where=b.astype(bool, copy=False))
    np.multiply(x, c, out=out_z)
    np.bitwise_xor(out_z, z, out=out_z, where=d.astype(bool, copy=False))
    return out


def lift_packed_symplectic_rows(rows: PackedRows, map_ids: object, *, inverse: bool = False) -> PackedRows:
    """Apply (or invert) per-qubit axis maps to packed `[X | Z]` rows and lift them to `[X | Z | X+Z]`.

    The packed equivalent of `lift_symplectic_rows_to_tripled(apply_axis_maps(rows, map_ids, inverse))`:
    the rows are never unpacked.
    """
    if int(rows.cols) % 2 != 0:
        raise ValueError("axis maps expect [X | Z] rows with an even column count")
    n = int(rows.cols) // 2
    ids = coerce_axis_map_ids(map_ids, n=n)
    if inverse:
        ids = _AXIS_MAP_INVERSE[ids]
    a, b, c, d = pack_rows(np.ascontiguousarray(_AXIS_MAP_COEFFS[ids].T, dtype=np.uint8))
    x = rows.column_block(0, n)
    z = rows.column_block(n, n)
    mapped_x = (x & a) ^ (z & b)
    mapped_z = (x & c) ^ (z & d)
    del x, z
    return PackedRows(packed_hconcat((mapped_x, mapped_z, mapped_x ^ mapped_z), n), 3 * n)


def axis_map_id_string(map_ids: object) -> str:
    """Compact per-qubit map record for payload disclosure (one digit per qubit)."""
    return "".join(str(int(v)) for v in np.asarray(map_ids).ravel())
