"""Build and verify fold phase layers from code automorphisms.

Candidates use involutive qubit permutations in uniform or mixed frames.
Each retained layer has a distinct logical action modulo logical Paulis.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._linalg.gf2_matmul import gf2_matmul
from .._linalg.gf2_solve import GF2SolvePlan
from .._linalg.packing import ints_to_rows
from ..automorphism._value_contract import normalize_json_value
from ..automorphism.permutation_validation import validate_image_permutation
from ..matrix_io import _resolve_binary_matrix_input
from ..runtime.deadline import remaining_sec
from .css_code import gf2_kernel_basis
from .pauli_tableau import (
    _build_exact_tableau_context,
    _clifford_circuit_signs,
    _logical_action_from_tableau_product,
    _symplectic_to_clifford_ops_validated,
    as_binary_matrix,
    batch_tableau_product_phases,
    binary_block_text,
    binary_row_text,
    blocks_from_clifford_labels,
    is_symplectic,
    ops_summary_text,
    pauli_comm,
    pauli_row_to_ops,
    swaps2sym,
    sym2swaps,
    symplectic_to_clifford_ops,
)

if TYPE_CHECKING:
    from ..logical.group import LogicalGroup
    from .css_actions import CssActions


# Frame axes are 0 = Z, 1 = X, 2 = Y. Fixed points carry square roots.
# Pairs carry CZ between the corresponding basis changes.
_FOLD_PLANES = ("z", "x", "y")
_FRAME_DIAG = ("s", "sqrt_x", "sqrt_y")
_FRAME_PAIR = ("cz", "xcx", "ycy")
_FRAME_INTO_Z = (None, "h", "sqrt_x")
_FRAME_FROM_Z = (None, "h", "sqrt_x_dag")

# Automorphisms are monomial local-Clifford symplectics. Store them as a qubit
# permutation plus one of the six GL(2, F2) labels per qubit: products are
# O(n), and a dense 2n-by-2n matrix is built only for diagnostics and for the
# logical actions of the conjugating generators.
_COMPACT_CLIFFORD_LABELS = ("I", "H", "S", "HS", "HSH", "SH")
_COMPACT_CLIFFORD_BLOCKS = blocks_from_clifford_labels(_COMPACT_CLIFFORD_LABELS)
_COMPACT_CLIFFORD_BLOCK_TO_ID = {
    tuple(int(x) for x in block.reshape(-1).tolist()): int(i) for i, block in enumerate(_COMPACT_CLIFFORD_BLOCKS)
}
_COMPACT_CLIFFORD_PRODUCT = np.zeros((6, 6), dtype=np.uint8)
for _left_id, _left_block in enumerate(_COMPACT_CLIFFORD_BLOCKS):
    for _right_id, _right_block in enumerate(_COMPACT_CLIFFORD_BLOCKS):
        _product_key = tuple(int(x) for x in ((_left_block @ _right_block) & 1).reshape(-1).tolist())
        _COMPACT_CLIFFORD_PRODUCT[_left_id, _right_id] = _COMPACT_CLIFFORD_BLOCK_TO_ID[_product_key]

_CompactFoldElement = tuple[np.ndarray, np.ndarray]

# The Pauli axes X, Z, Y of one qubit as [x|z] rows. A compact element acts on
# the 3n axis points (point a * n + q is axis a of qubit q): the group
# computations of the involution classes run on that permutation action.
_AXIS_ROWS = ((1, 0), (0, 1), (1, 1))
_AXIS_IMAGE = np.asarray(
    [
        [_AXIS_ROWS.index(tuple(int(x) for x in (np.asarray(row) @ block) & 1)) for row in _AXIS_ROWS]
        for block in _COMPACT_CLIFFORD_BLOCKS
    ],
    dtype=np.int64,
)
_LABEL_FROM_AXIS_IMAGES = np.full((3, 3), -1, dtype=np.int64)
for _label_id, (_x_axis, _z_axis, _y_axis) in enumerate(_AXIS_IMAGE.tolist()):
    _LABEL_FROM_AXIS_IMAGES[_x_axis, _z_axis] = _label_id
# Inverse label of each label, and the frame of each axis (X, Z, Y -> 1, 0, 2;
# the map is its own inverse, so it also gives the axis of each frame).
_COMPACT_CLIFFORD_INVERSE = np.asarray(
    [int(np.flatnonzero(_COMPACT_CLIFFORD_PRODUCT[label] == 0)[0]) for label in range(6)], dtype=np.uint8
)
_FRAME_OF_AXIS = np.asarray([1, 0, 2], dtype=np.int64)
# Whether each label exchanges two axes and fixes the third (H, S, HSH).
_TRANSPOSITION_LABEL = np.asarray(
    [int(np.sum(_AXIS_IMAGE[label] == np.arange(3))) == 1 for label in range(6)], dtype=bool
)


def _bounded_text_preview(value: object, *, max_chars: int) -> str:
    """The first and last characters of a long text, with the omitted count between them."""
    text = str(value)
    if len(text) <= max_chars:
        return text
    first = max_chars // 2
    last = max_chars - first
    return text[:first] + f"\n... [{len(text) - max_chars} characters omitted] ...\n" + text[-last:]


def _compact_fold_element(perm: object, local: object) -> _CompactFoldElement:
    """Normalize one compact permutation/local-Clifford element."""
    p = validate_image_permutation(perm, name="compact fold permutation")
    n = int(p.size)
    raw_local = np.asarray(local)
    if raw_local.ndim == 1 and raw_local.size == n and raw_local.dtype.kind in "iu":
        if bool(np.any((raw_local < 0) | (raw_local >= len(_COMPACT_CLIFFORD_LABELS)))):
            raise ValueError("compact fold Clifford label id is outside GL(2,F2)")
        labels = np.asarray(raw_local, dtype=np.uint8).reshape(-1)
    elif raw_local.ndim == 1 and raw_local.size == n:
        blocks = blocks_from_clifford_labels([str(x) for x in raw_local.tolist()])
        labels = np.asarray(
            [_COMPACT_CLIFFORD_BLOCK_TO_ID[tuple(int(x) for x in block.reshape(-1).tolist())] for block in blocks],
            dtype=np.uint8,
        )
    else:
        blocks = (np.asarray(local, dtype=np.int8) & 1).reshape(n, 2, 2)
        try:
            labels = np.asarray(
                [_COMPACT_CLIFFORD_BLOCK_TO_ID[tuple(int(x) for x in block.reshape(-1).tolist())] for block in blocks],
                dtype=np.uint8,
            )
        except KeyError as exc:
            raise ValueError("compact fold local block is not in GL(2,F2)") from exc
    return p.copy(), labels.copy()


def _coerce_compact_fold_generator(value: object) -> _CompactFoldElement:
    """Read a public compact generator tuple or structured generator dict."""
    if isinstance(value, dict):
        perm = value.get("qubit_permutation")
        if perm is None:
            raise ValueError("compact fold generator is missing qubit_permutation")
        local = value.get("local_clifford_labels")
        if local is None:
            local = value.get("single_qubit_cliffords")
        if local is None:
            local = value.get("local_clifford_blocks")
        if local is None:
            raise ValueError("compact fold generator is missing local Clifford labels or blocks")
        return _compact_fold_element(perm, local)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return _compact_fold_element(value[0], value[1])
    raise ValueError("compact fold generator must be (permutation, local labels/blocks) or a structured dict")


def _compact_fold_from_symplectic(mat: object) -> _CompactFoldElement:
    """Convert and validate one monomial local-Clifford symplectic."""
    arr = as_binary_matrix(mat)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] % 2:
        raise ValueError(f"expected square 2n x 2n symplectic block, got shape {arr.shape}")
    perm, blocks = sym2swaps(arr)
    return _compact_fold_element(perm, blocks)


def _compact_fold_to_symplectic(element: _CompactFoldElement) -> np.ndarray:
    """Materialize one compact fold element as a dense physical symplectic."""
    perm, labels = element
    return swaps2sym(perm, _COMPACT_CLIFFORD_BLOCKS[np.asarray(labels, dtype=np.int64)])


def _compact_to_axis_points(element: _CompactFoldElement) -> np.ndarray:
    """Return the permutation of the 3n axis points induced by one compact element."""
    perm, labels = element
    n = int(perm.size)
    target = np.empty((n,), dtype=np.int64)
    target[np.asarray(perm, dtype=np.int64)] = np.arange(n, dtype=np.int64)
    images = _AXIS_IMAGE[np.asarray(labels, dtype=np.int64)]
    return (images.T * n + target[None, :]).reshape(-1)


def _compact_from_axis_points(points: object, n_qubits: int) -> _CompactFoldElement:
    """Inverse of `_compact_to_axis_points` for an element of a local Clifford group."""
    pts = np.asarray(points, dtype=np.int64).reshape(3, int(n_qubits))
    target = pts[0] % int(n_qubits)
    labels = _LABEL_FROM_AXIS_IMAGES[pts[0] // int(n_qubits), pts[1] // int(n_qubits)]
    perm = np.empty((int(n_qubits),), dtype=np.int64)
    perm[target] = np.arange(int(n_qubits), dtype=np.int64)
    return perm, labels.astype(np.uint8)


def _compact_fold_is_identity(element: _CompactFoldElement) -> bool:
    perm, labels = element
    return bool(np.array_equal(perm, np.arange(perm.size, dtype=np.int64)) and not np.any(labels))


def _compact_fold_multiply(left: _CompactFoldElement, right: _CompactFoldElement) -> _CompactFoldElement:
    """Return the compact element corresponding to dense `left @ right`."""
    left_perm, left_labels = left
    right_perm, right_labels = right
    if left_perm.size != right_perm.size:
        raise ValueError("compact fold elements have different degrees")
    out_perm = left_perm[right_perm]
    out_labels = np.empty_like(left_labels)
    out_labels[left_perm] = _COMPACT_CLIFFORD_PRODUCT[left_labels[left_perm], right_labels]
    return out_perm, out_labels


def _compact_fold_inverse(element: _CompactFoldElement) -> _CompactFoldElement:
    """Inverse of one compact element in linear time (`_compact_fold_multiply(e, inverse)` is the identity)."""
    perm, labels = element
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(perm.size, dtype=perm.dtype)
    return inverse, _COMPACT_CLIFFORD_INVERSE[labels[perm]]


def _physical_block_matrix(block: object) -> np.ndarray:
    """Return one physical symplectic block as a binary matrix."""
    if isinstance(block, np.ndarray):
        return as_binary_matrix(block)
    try:
        arr = np.asarray(block)
        return as_binary_matrix(arr) if arr.ndim == 2 else _resolve_binary_matrix_input(block, allow_none=True)
    except (TypeError, ValueError):
        return _resolve_binary_matrix_input(block, allow_none=True)


def _phase_matrix_to_symplectic(matrix: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Return the binary symplectic action of one commuting phase layer."""
    arr = (np.asarray(matrix, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"expected square phase matrix, got shape {arr.shape}")
    if np.any(arr ^ arr.T):
        raise ValueError("phase matrix must be symmetric over GF(2)")
    return _plane_row_update(np.eye(2 * int(arr.shape[0]), dtype=np.int8), arr, frames)


def _plane_row_update(rows: np.ndarray, matrix: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Apply the unsigned symplectic action of one phase layer to `[X|Z]` rows.

    A qubit in frame `P` contributes its anticommutation with `P` (the X
    bit in the Z frame, the Z bit in the X frame, their sum in the Y frame),
    and the layer adds `P` on every qubit the phase matrix links it to.
    """
    out = as_binary_matrix(rows).copy()
    mat = (np.asarray(matrix, dtype=np.int8) & 1).astype(np.int8, copy=False)
    n_qubits = int(mat.shape[0])
    frame = np.asarray(frames, dtype=np.int8).reshape(-1)
    x = out[:, :n_qubits]
    z = out[:, n_qubits:]
    charge = np.where(frame == 0, x, np.where(frame == 1, z, x ^ z)).astype(np.int8, copy=False)
    # Pure GF(2) product: route through the BLAS-backed helper (exact, and far
    # faster than numpy's non-BLAS int64 matmul at fold dimensions).
    moved = gf2_matmul(charge, mat)
    z ^= moved * (frame != 1).astype(np.int8)
    x ^= moved * (frame != 0).astype(np.int8)
    return out


def _conjugate_rows_basis(
    rows: np.ndarray,
    phases: np.ndarray,
    *,
    kind: str,
    qubits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Conjugate Pauli rows by one basis-change layer on `qubits` (default all), exactly.

    `kind` is one of `h` (P -> H P H), `sx` (P -> sqrt_x P sqrt_x_dag), or
    `sxdg` (P -> sqrt_x_dag P sqrt_x); the mod-4 phase tables follow the
    stim conventions for those gates.
    """
    arr = as_binary_matrix(rows).copy()
    n_qubits = int(arr.shape[1] // 2)
    mask = np.ones((n_qubits,), dtype=bool) if qubits is None else np.asarray(qubits, dtype=bool)
    x = arr[:, :n_qubits]
    z = arr[:, n_qubits:]
    p = np.asarray(phases, dtype=np.int64).reshape(-1).copy()
    if kind == "h":
        p = (p + 2 * np.sum((x & z)[:, mask].astype(np.int64, copy=False), axis=1)) % 4
        x_part = x[:, mask].copy()
        x[:, mask] = z[:, mask]
        z[:, mask] = x_part
    elif kind in ("sx", "sxdg"):
        weight = 3 if kind == "sx" else 1
        p = (p + weight * np.sum(z[:, mask].astype(np.int64, copy=False), axis=1)) % 4
        x[:, mask] ^= z[:, mask]
    else:
        raise ValueError(f"unsupported basis conjugation {kind!r}")
    return p.astype(np.int64, copy=False), arr


def _logical_overlap_defaults(coords: np.ndarray, *, n_qubits: int, n_logical: int) -> np.ndarray:
    """Return the Hermitian default `y` of each coords row's logical block.

    `y` counts positions where the logical-X and logical-Z coordinates of one
    tableau decomposition overlap; the canonical-positive image of a logical
    row is `i^(product_phase + y) * row`. Stabilizer images have empty logical
    blocks and therefore `y = 0`.
    """
    sel = (np.asarray(coords, dtype=np.int64) & 1).astype(np.int64, copy=False)
    n_stab = int(n_qubits - n_logical)
    log_x = sel[:, n_stab:n_qubits]
    log_z = sel[:, n_qubits + n_stab :]
    return np.mod(np.sum(log_x & log_z, axis=1), 4).astype(np.int64, copy=False)


def _apply_phase_trans(
    up: object,
    phase_matrix: object,
    tableau: np.ndarray,
    phases: np.ndarray,
    *,
    frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an exact Pauli-corrected commuting phase layer to tableau rows.

    `frames` gives each qubit's frame (0 = Z: S/CZ, 1 = X: sqrt_x/xcx,
    2 = Y: sqrt_y/ycy). The qubits in the X and Y frames are conjugated
    exactly into the Z frame, the verified S/CZ core is applied, and they are
    conjugated back.
    """
    corr = (np.asarray(up, dtype=np.int8).reshape(-1) & 1).astype(np.int8, copy=False)
    mat = (np.asarray(phase_matrix, dtype=np.int8) & 1).astype(np.int8, copy=False)
    tab = as_binary_matrix(tableau)
    if corr.size != tab.shape[1]:
        raise ValueError("Pauli correction width mismatch in phase fold")
    n_qubits = int(corr.size // 2)
    if mat.shape != (n_qubits, n_qubits):
        raise ValueError(f"phase matrix shape mismatch: expected {(n_qubits, n_qubits)}, got {mat.shape}")
    if np.any(mat ^ mat.T):
        raise ValueError("phase matrix must be symmetric over GF(2)")
    frame = np.asarray(frames, dtype=np.int8).reshape(-1)
    in_x = frame == 1
    in_y = frame == 2

    moved_phases = (np.asarray(phases, dtype=np.int64).reshape(-1) + 2 * pauli_comm(corr, tab).astype(np.int64)) % 4
    rows = tab.copy()
    if in_x.any():
        moved_phases, rows = _conjugate_rows_basis(rows, moved_phases, kind="h", qubits=in_x)
    if in_y.any():
        moved_phases, rows = _conjugate_rows_basis(rows, moved_phases, kind="sx", qubits=in_y)

    # An S/CZ layer maps z to z + x M. Its phase increment is
    # diag(M).x + 2 * sum_{a<b} M_ab x_a x_b modulo 4.
    x = rows[:, :n_qubits].astype(np.int64, copy=False)
    diag = np.diagonal(mat).astype(np.int64, copy=False)
    upper = np.triu(mat, 1).astype(np.int64, copy=False)
    # Only product parity contributes to the doubled phase: a budgeted GF(2)
    # product for wide rows, integer matmul for narrow ones.
    pair_parity = gf2_matmul(x, upper).astype(np.int64) if x.shape[-1] >= 96 else (x @ upper) & 1
    moved_phases = (moved_phases + x @ diag + 2 * np.sum(pair_parity * x, axis=1)) % 4
    # The z-block update is pure GF(2): use the BLAS-backed helper.
    rows[:, n_qubits:] ^= gf2_matmul(rows[:, :n_qubits], mat)

    if in_x.any():
        moved_phases, rows = _conjugate_rows_basis(rows, moved_phases, kind="h", qubits=in_x)
    if in_y.any():
        moved_phases, rows = _conjugate_rows_basis(rows, moved_phases, kind="sxdg", qubits=in_y)
    return moved_phases.astype(np.int64, copy=False), rows.astype(np.int8, copy=False)


def _solve_physical_pauli_correction(rows: np.ndarray, residuals: np.ndarray) -> np.ndarray | None:
    """Solve for a physical Pauli whose commutators cancel phase residuals."""
    tab = as_binary_matrix(rows)
    if tab.ndim != 2 or tab.shape[1] % 2:
        raise ValueError(f"expected binary symplectic rows, got shape {tab.shape}")
    residual = np.mod(np.asarray(residuals, dtype=np.int64).reshape(-1), 4)
    if residual.shape != (tab.shape[0],):
        raise ValueError(f"residual length {residual.size} != row count {tab.shape[0]}")
    if np.any(residual % 2):
        return None
    target = ((residual // 2) & 1).astype(np.int8, copy=False)
    n_qubits = int(tab.shape[1] // 2)
    if not np.any(target):
        return np.zeros((2 * n_qubits,), dtype=np.int8)

    # For correction u = [x|z] and row r = [rx|rz],
    # comm(u, r) = rz*x + rx*z over GF(2).
    comm_matrix = np.hstack([tab[:, n_qubits:], tab[:, :n_qubits]]).astype(np.int8, copy=False)
    indices = GF2SolvePlan(comm_matrix.T).solve_one(target)
    if indices is None:
        return None
    out = np.zeros((2 * n_qubits,), dtype=np.int8)
    for idx in indices:
        out[int(idx)] = 1
    return out


def _logical_pauli_row_from_residual(logical_residual) -> np.ndarray | None:
    """Return the logical Pauli row that cancels one mod-4 logical residual."""
    residual = np.mod(np.asarray(logical_residual, dtype=np.int64).ravel(), 4)
    if residual.size == 0:
        return np.zeros((0,), dtype=np.int8)
    if (residual.size % 2) != 0:
        raise ValueError(f"expected even-length logical residual, got length {residual.size}")
    if np.any(np.mod(residual, 2) != 0):
        return None
    k = int(residual.size // 2)
    row = np.zeros((2 * k,), dtype=np.int8)
    row[:k] = ((residual[k:] // 2) & 1).astype(np.int8, copy=False)
    row[k:] = ((residual[:k] // 2) & 1).astype(np.int8, copy=False)
    return row


def _fold_issue_reasons(*, analysis: dict[str, object]) -> list[str]:
    """Return stable machine-readable reasons why one fold candidate is invalid."""
    reasons: list[str] = []
    if not bool(analysis.get("preserves_unsigned_stabilizers", False)):
        reasons.append("unsigned_stabilizer_preservation_failed")
    if not bool(analysis.get("preserves_unsigned_normalizer", False)):
        reasons.append("unsigned_normalizer_preservation_failed")
    if reasons:
        # Signs are defined only on a preserved stabilizer group.
        return reasons
    if not bool(analysis.get("mapped_stabilizers_sign_ok", False)):
        reasons.append("physical_pauli_correction_failed_on_stabilizers")
    if not bool(analysis.get("logical_pauli_correction_possible", False)):
        reasons.append("logical_phase_requires_non_pauli_correction")
    elif analysis.get("exact_for_code_gate_with_logical_pauli") is not True:
        reasons.append("logical_pauli_correction_failed")
    return reasons


def _signed_action_analysis(
    ctx: dict[str, object],
    apply_zero_fn,
    Up: np.ndarray,
    *,
    include_diagnostics: bool = False,
    stab_image: tuple[np.ndarray, np.ndarray] | None = None,
    logical_ops: Sequence[tuple[object, ...]] | None = None,
) -> dict[str, object]:
    """Return unsigned-preservation checks and sign residuals for one candidate.

    `apply_zero_fn(rows, phases)` applies the candidate's exact conjugation
    (without any Pauli correction) to symplectic rows. The Pauli correction
    `Up` only flips signs, so the corrected residuals are the uncorrected ones
    shifted by `2 * comm(Up, rows)` — each row set is conjugated exactly once.

    `stab_image` optionally reuses the `(s0inv, residual)` stabilizer image
    already computed on `ctx["S_symp"]` / `ctx["pS"]`, skipping a second
    conjugation of the stabilizer rows.

    `logical_ops` is the logical circuit the candidate is reported with. The
    logical residuals are measured against that circuit's signed action, so
    `mapped_logicals_sign_ok` means "the physical circuit implements exactly
    `logical_ops`" and the logical Pauli correction is the byproduct that,
    applied before `logical_ops`, makes the two agree. Without it the
    residuals are measured against the canonical-positive tableau product.
    """
    n_qubits = int(ctx["n"])
    n_logical = int(ctx["k"])
    n_stab = int(n_qubits - n_logical)

    # Residuals compare the tracked image phase against the canonical-positive
    # target `i^(product_phase + y_logical) * row`: residual 0 means the image
    # equals the +1-signed tableau product, residual 2 means the -1 product.
    if stab_image is None:
        p_s0, s0 = apply_zero_fn(ctx["S_symp"], ctx["pS"])
        s0inv = gf2_matmul(s0, ctx["Tinv"])
        stab_before = np.mod(
            np.asarray(p_s0, dtype=np.int64) - batch_tableau_product_phases(ctx["pT"], s0inv, ctx["T_cross"]), 4
        ).astype(np.int8, copy=False)
    else:
        s0inv, stab_residual = stab_image
        s0inv = np.asarray(s0inv, dtype=np.int8)
        stab_before = np.mod(np.asarray(stab_residual, dtype=np.int64), 4).astype(np.int8, copy=False)
    preserves_unsigned_stabilizers = bool(np.sum(np.asarray(s0inv[:, n_stab:], dtype=np.int8)) == 0)
    unsigned_stabilizer_rows: list[str] = []
    if include_diagnostics:
        unsigned_stabilizer_rows = [
            binary_row_text(row[:n_stab]) if preserves_unsigned_stabilizers else binary_row_text(row)
            for row in np.asarray(s0inv, dtype=np.int8)
        ]

    active_l_symp = ctx.get("active_L_symp", ctx["L_symp"])
    active_p_l = ctx.get("active_pL", ctx["pL"])
    p_l0, l0 = apply_zero_fn(active_l_symp, active_p_l)
    l0inv = gf2_matmul(l0, ctx["Tinv"])
    preserves_unsigned_normalizer = bool(np.sum(np.asarray(l0inv[:, n_qubits : n_qubits + n_stab], dtype=np.int8)) == 0)
    logical_support_rows: list[dict[str, str]] = []
    if include_diagnostics:
        logical_support_rows = [
            {
                "stabilizer_part": binary_row_text(row[:n_stab]),
                "logical_x_part": binary_row_text(row[n_stab:n_qubits]),
                "destabilizer_part": binary_row_text(row[n_qubits : n_qubits + n_stab]),
                "logical_z_part": binary_row_text(row[n_qubits + n_stab :]),
            }
            for row in np.asarray(l0inv, dtype=np.int8)
        ]
    logical_default = _logical_overlap_defaults(l0inv, n_qubits=n_qubits, n_logical=n_logical)
    logical_before = np.mod(
        np.asarray(p_l0, dtype=np.int64)
        - batch_tableau_product_phases(ctx["pT"], l0inv, ctx["T_cross"])
        - logical_default
        - _clifford_circuit_signs(logical_ops, n_logical),
        4,
    ).astype(np.int8, copy=False)

    if np.any(Up):
        stab_after = np.mod(
            stab_before.astype(np.int64) + 2 * pauli_comm(Up, ctx["S_symp"]).astype(np.int64), 4
        ).astype(np.int8, copy=False)
        logical_after = np.mod(
            logical_before.astype(np.int64) + 2 * pauli_comm(Up, active_l_symp).astype(np.int64), 4
        ).astype(np.int8, copy=False)
    else:
        stab_after = stab_before.copy()
        logical_after = logical_before.copy()
    analysis = _residual_analysis(
        preserves_unsigned_stabilizers,
        preserves_unsigned_normalizer,
        stab_before,
        stab_after,
        logical_before,
        logical_after,
    )
    analysis["unsigned_stabilizer_rows"] = unsigned_stabilizer_rows
    analysis["unsigned_logical_support_rows"] = logical_support_rows
    return analysis


def _residual_analysis(
    preserves_unsigned_stabilizers: bool,
    preserves_unsigned_normalizer: bool,
    stab_before: np.ndarray,
    stab_after: np.ndarray,
    logical_before: np.ndarray,
    logical_after: np.ndarray,
) -> dict[str, object]:
    """The signed-action record of one candidate from its mod-4 residuals before and after the Pauli correction."""
    stab_ok = bool(np.sum(stab_after) == 0)
    logical_ok = bool(np.sum(logical_after) == 0)
    logical_pauli_row = _logical_pauli_row_from_residual(logical_after)
    logical_pauli_possible = logical_pauli_row is not None
    logical_pauli_txt = ""
    logical_pauli_paulis = ""
    logical_pauli_ops: list[tuple[object, ...]] = []
    logical_after_exact = np.asarray(logical_after, dtype=np.int8).copy()
    if logical_pauli_possible:
        logical_pauli_txt, logical_pauli_paulis, logical_pauli_ops = pauli_row_to_ops(logical_pauli_row)
        logical_after_exact = np.zeros_like(np.asarray(logical_after, dtype=np.int8))
    strict_exact = bool(preserves_unsigned_stabilizers and preserves_unsigned_normalizer and stab_ok and logical_ok)
    exact_with_logical_pauli = bool(
        preserves_unsigned_stabilizers and preserves_unsigned_normalizer and stab_ok and logical_pauli_possible
    )

    return {
        "preserves_unsigned_stabilizers": bool(preserves_unsigned_stabilizers),
        "preserves_unsigned_normalizer": bool(preserves_unsigned_normalizer),
        "unsigned_stabilizer_rows": [],
        "unsigned_logical_support_rows": [],
        "stabilizer_phase_residual_before_correction": [int(x) for x in stab_before.tolist()],
        "stabilizer_phase_residual_after_correction": [int(x) for x in stab_after.tolist()],
        "logical_phase_residual_before_correction": [int(x) for x in logical_before.tolist()],
        "logical_phase_residual_after_correction": [int(x) for x in logical_after.tolist()],
        "logical_phase_residual_after_logical_correction": [int(x) for x in logical_after_exact.tolist()],
        "logical_pauli_correction_possible": bool(logical_pauli_possible),
        "logical_pauli_correction": str(logical_pauli_txt),
        "logical_pauli_correction_paulis": str(logical_pauli_paulis),
        "logical_pauli_ops": normalize_json_value(logical_pauli_ops),
        "logical_pauli_correction_right_multiply": True,
        "mapped_stabilizers_sign_ok": bool(stab_ok),
        "mapped_logicals_sign_ok": bool(logical_ok),
        "pauli_correction_can_only_fix_signs": True,
        "strict_pauli_correction_exact_for_code_gate": bool(strict_exact),
        "pauli_correction_exact_for_code_gate": bool(strict_exact),
        "exact_for_code_gate_with_logical_pauli": bool(exact_with_logical_pauli),
    }


def _fold_transversal_analysis(
    ctx: dict[str, object],
    phase_matrix: np.ndarray,
    Up: np.ndarray,
    *,
    frames: np.ndarray,
    include_diagnostics: bool = False,
    stab_image: tuple[np.ndarray, np.ndarray] | None = None,
    logical_ops: Sequence[tuple[object, ...]] | None = None,
) -> dict[str, object]:
    """Signed-action analysis for one commuting phase-layer fold candidate."""
    zero_up = np.zeros((2 * int(ctx["n"]),), dtype=np.int8)
    return _signed_action_analysis(
        ctx,
        lambda rows, phases: _apply_phase_trans(zero_up, phase_matrix, rows, phases, frames=frames),
        Up,
        include_diagnostics=include_diagnostics,
        stab_image=stab_image,
        logical_ops=logical_ops,
    )


def _layer_analysis(
    source: object,
    perm: np.ndarray,
    frames: np.ndarray,
    diag: np.ndarray,
    *,
    include_diagnostics: bool = False,
    keep_invalid: bool = False,
) -> tuple[dict[str, object], np.ndarray | None, np.ndarray | None, list[tuple[object, ...]]]:
    """The signed-action record, Pauli correction, logical action and logical circuit of one fold layer.

    `source` is the code's `CssActions` or its dense tableau context. A layer
    that does not preserve the stabilizer group gets only its two
    preservation flags (and no correction or action), unless `keep_invalid`
    asks for the full dense record. The two flags agree on both paths: a
    layer `F` is a symplectic involution, so `F` maps the logicals into the
    normalizer exactly when every stabilizer image commutes with every logical.
    """
    if isinstance(source, dict):
        return _dense_layer_analysis(
            source, perm, frames, diag, include_diagnostics=include_diagnostics, keep_invalid=keep_invalid
        )
    return _css_layer_analysis(source, perm, frames, diag)


def _css_layer_analysis(
    engine: CssActions, perm: np.ndarray, frames: np.ndarray, diag: np.ndarray
) -> tuple[dict[str, object], np.ndarray | None, np.ndarray | None, list[tuple[object, ...]]]:
    """`_layer_analysis` on the sparse CSS evaluator.

    The Pauli correction solves every stabilizer residual, and a layer that
    preserves the code has a symplectic logical action, so neither is checked.
    """
    remaining_sec()
    result = engine.layer(perm, frames, diag)
    if not bool(result["preserves_stabilizers"]):
        return (
            {
                "preserves_unsigned_stabilizers": False,
                "preserves_unsigned_normalizer": bool(result["preserves_normalizer"]),
            },
            None,
            None,
            [],
        )
    remaining_sec()
    uact = np.asarray(result["uact"], dtype=np.uint8).view(np.int8)
    logical_ops = _symplectic_to_clifford_ops_validated(uact)[1]
    remaining_sec()
    stab_before = np.asarray(result["stabilizer_phase"], dtype=np.int8)
    logical_before = np.mod(
        np.asarray(result["logical_phase"], dtype=np.int64) - _clifford_circuit_signs(logical_ops, engine.k), 4
    ).astype(np.int8)
    logical_after = np.mod(
        logical_before.astype(np.int64) + 2 * np.asarray(result["up_logical_comm"], dtype=np.int64), 4
    ).astype(np.int8)
    analysis = _residual_analysis(True, True, stab_before, np.zeros_like(stab_before), logical_before, logical_after)
    return analysis, np.asarray(result["up"], dtype=np.int8), uact, logical_ops


def _dense_layer_analysis(
    ctx: dict[str, object],
    perm: np.ndarray,
    frames: np.ndarray,
    diag: np.ndarray,
    *,
    include_diagnostics: bool,
    keep_invalid: bool,
) -> tuple[dict[str, object], np.ndarray | None, np.ndarray | None, list[tuple[object, ...]]]:
    """`_layer_analysis` on the dense tableau: validity from the stabilizer images first."""
    remaining_sec()
    n_qubits = int(cast(int, ctx["n"]))
    n_stab = n_qubits - int(cast(int, ctx["k"]))
    phase_matrix = _fold_phase_matrix(perm, diag)
    zero_up = np.zeros((2 * n_qubits,), dtype=np.int8)
    p_s0, s0 = _apply_phase_trans(
        zero_up, phase_matrix, cast(np.ndarray, ctx["S_symp"]), cast(np.ndarray, ctx["pS"]), frames=frames
    )
    s0inv = gf2_matmul(s0, ctx["Tinv"])
    preserved = not bool(s0inv[:, n_stab:].any())
    if not preserved and not keep_invalid:
        normalizer = not bool(s0inv[:, n_stab:n_qubits].any() or s0inv[:, n_qubits + n_stab :].any())
        return {"preserves_unsigned_stabilizers": False, "preserves_unsigned_normalizer": normalizer}, None, None, []
    stab_residual = np.mod(
        np.asarray(p_s0, dtype=np.int64) - batch_tableau_product_phases(ctx["pT"], s0inv, ctx["T_cross"]), 4
    )
    up = _solve_physical_pauli_correction(cast(np.ndarray, ctx["S_symp"]), stab_residual)
    Up = zero_up if up is None else as_binary_matrix(up.reshape(1, -1)).reshape(-1)
    t1 = _plane_row_update(cast(np.ndarray, ctx["T"]), phase_matrix, frames)
    UAct = as_binary_matrix(_logical_action_from_tableau_product(gf2_matmul(t1, ctx["Tinv"]), int(cast(int, ctx["k"]))))
    if preserved:
        # A layer that preserves the code acts symplectically on the logicals.
        logical_ops = _symplectic_to_clifford_ops_validated(UAct)[1]
    else:
        logical_ops = symplectic_to_clifford_ops(UAct)[1] if is_symplectic(UAct) else []
    analysis = _fold_transversal_analysis(
        ctx,
        phase_matrix,
        Up,
        frames=frames,
        include_diagnostics=include_diagnostics,
        stab_image=(s0inv, stab_residual),
        logical_ops=logical_ops,
    )
    return analysis, Up, UAct, logical_ops


# A fold layer on an involutive qubit permutation `perm`: `frames` gives
# every qubit's frame and `diag` marks the fixed points that carry the
# diagonal gate (two-cycles always carry the pair gate).
_FoldLayer = tuple[np.ndarray, np.ndarray, np.ndarray]


def _fold_phase_matrix(perm: np.ndarray, diag: np.ndarray) -> np.ndarray:
    """Phase matrix of a fold layer: a one at `(i, perm[i])` on every two-cycle and at the marked fixed points."""
    n_qubits = int(perm.size)
    index = np.arange(n_qubits, dtype=np.int64)
    matrix = np.zeros((n_qubits, n_qubits), dtype=np.int8)
    matrix[index, np.asarray(perm, dtype=np.int64)] = 1
    matrix[index, index] = np.asarray(diag, dtype=np.int8) & (np.asarray(perm) == index)
    return matrix


def _fold_layer_ops(perm: np.ndarray, diag: np.ndarray, frames: np.ndarray) -> list[tuple[object, ...]]:
    """Circuit of one fold layer: diagonal gates, then pair gates (by first qubit), each in its qubits' frames."""
    index = np.arange(int(perm.size), dtype=np.int64)
    perm = np.asarray(perm, dtype=np.int64)
    frame = [int(x) for x in np.asarray(frames).tolist()]
    diagonal = np.flatnonzero(np.asarray(diag, dtype=bool) & (perm == index)).tolist()
    ops: list[tuple[object, ...]] = [(_FRAME_DIAG[frame[i]], i) for i in diagonal]
    for i in np.flatnonzero(perm > index).tolist():
        a, b = int(i), int(perm[i])
        if frame[a] == frame[b]:
            ops.append((_FRAME_PAIR[frame[a]], a, b))
            continue
        into = [(_FRAME_INTO_Z[frame[q]], q) for q in (a, b) if frame[q]]
        back = [(_FRAME_FROM_Z[frame[q]], q) for q in (a, b) if frame[q]]
        ops.extend([*into, ("cz", a, b), *back])
    return ops


def _frames_text(frames: np.ndarray, gated: np.ndarray) -> str:
    """One letter per qubit: its frame (`z`, `x`, `y`), or `-` without a gate."""
    return "".join("zxy"[int(f)] if g else "-" for g, f in zip(gated.tolist(), frames.tolist(), strict=True))


def _uniform_layers(perm: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The uniform planes of one involutive qubit permutation, each with its rules.

    Every plane carries the orbit rule (diagonal gates on every fixed point).
    The pair-only rule (no diagonal gates) is added when the permutation has
    both fixed points and two-cycles: without two-cycles it is the identity,
    and without fixed points it equals the orbit rule.
    """
    n_qubits = int(perm.size)
    fixed = np.asarray(perm, dtype=np.int64) == np.arange(n_qubits, dtype=np.int64)
    rules = [fixed]
    if fixed.any() and not fixed.all():
        rules.append(np.zeros_like(fixed))
    return [(np.full((n_qubits,), frame, dtype=np.int8), diag) for frame in range(3) for diag in rules]


# Without a call deadline, the exact frame search of a code with more than
# `_EXACT_FRAME_QUBITS` qubits stops after this many partial assignments.
_EXACT_FRAME_QUBITS = 8
_EXACT_FRAME_NODES = 1 << 20


def _lowest_weight_rows(rows: np.ndarray | None, n_qubits: int, cap: int) -> np.ndarray:
    """Up to `cap` nonzero `[X|Z]` rows of least Pauli weight, in a stable order."""
    if rows is None:
        return np.zeros((0, 2 * n_qubits), dtype=np.int8)
    arr = np.atleast_2d(np.asarray(rows, dtype=np.int8) & 1)
    if arr.size == 0 or arr.shape[1] != 2 * n_qubits:
        return np.zeros((0, 2 * n_qubits), dtype=np.int8)
    weights = np.count_nonzero(arr[:, :n_qubits] | arr[:, n_qubits:], axis=1)
    keep = np.flatnonzero(weights > 0)
    keep = keep[np.argsort(weights[keep], kind="stable")][: max(0, int(cap))]
    return arr[keep]


def _code_frame(
    stabilizers: np.ndarray, *, low_weight_rows: np.ndarray | None = None, seed: int = 0
) -> tuple[_CompactFoldElement, dict[str, object]]:
    """Find a local-Clifford CSS frame and record its proof status.

    Detection first uses generator and supplied low-weight rows, then a harvest
    under LcCssBudget (enumeration at small rank, a Stern probe above it).
    An exact six-map-per-qubit search follows a miss, using the remaining call
    time up to _EXACT_FRAME_QUBITS; wider codes get an eighth of the time left,
    or _EXACT_FRAME_NODES assignments without a deadline.
    The identity is returned for CSS input or an unresolved frame.
    complete records a found frame or a proved exclusion.
    """
    from ..low_weight.lc_css import LC_CSS_POOL_CAP, detect_lc_css_axis_maps, exact_lc_css_axis_maps
    from ..low_weight.symplectic_representation import apply_axis_maps, axis_map_id_string

    rows = as_binary_matrix(stabilizers)
    n_qubits = int(rows.shape[1] // 2)
    identity = (np.arange(n_qubits, dtype=np.int64), np.zeros((n_qubits,), dtype=np.uint8))
    pool = _lowest_weight_rows(low_weight_rows, n_qubits, LC_CSS_POOL_CAP)
    detection = detect_lc_css_axis_maps(np.vstack([pool, rows]) if pool.size else rows, seed=int(seed))
    record: dict[str, object] = {"found": bool(detection.found), "harvest": str(detection.stats.get("harvest", ""))}
    if pool.size:
        record["low_weight_rows"] = int(pool.shape[0])
    map_ids = detection.map_ids if detection.found else None
    if map_ids is None:
        left = remaining_sec()
        small = n_qubits <= _EXACT_FRAME_QUBITS
        exact = exact_lc_css_axis_maps(
            rows,
            deadline=None if left is None else time.perf_counter() + (left if small else left / 8.0),
            max_nodes=0 if small or left is not None else _EXACT_FRAME_NODES,
        )
        record["exact_search"] = {"finished": bool(exact.finished), "nodes": int(exact.nodes)}
        map_ids = exact.map_ids
        record["found"] = map_ids is not None
        if map_ids is None and not exact.finished:
            record.update(
                complete=False,
                css_as_given=False,
                stop_reason=(
                    "the code is not CSS as given and no single-qubit Clifford frame making it CSS was found "
                    "within the budget; code-frame fold layers may be missing"
                ),
            )
            return identity, record
    record["complete"] = True
    if map_ids is None or not np.any(map_ids):
        # No frame exists (the exact search proved it) or the code is CSS as given.
        record["css_as_given"] = map_ids is not None
        return identity, record
    record.update(css_as_given=False, axis_maps=axis_map_id_string(map_ids))
    relabel = apply_axis_maps(np.eye(2 * n_qubits, dtype=np.int8), map_ids)
    return _compact_fold_from_symplectic(relabel), record


class _LayerResidues:
    """Exact unsigned validity of fold layers as a compressed GF(2) system.

    A layer maps a stabilizer row `s` to `s + Σ_q <s_q, P_q> e_{σ(q)}(P_{σ(q)})`
    over its gated qubits `q`. It preserves the stabilizer group, up to
    signs, exactly when every image lies in the stabilizer group, that is when
    the classes of the added Paulis modulo the stabilizers cancel row by row.
    The cells of a layer (fixed points and two-cycles) and their options give
    one linear system, which `fold_css::compress` reduces check by check to
    the pivot columns of its local span: the residues of the options become
    short integers that sum to zero exactly when the original residues do.
    Signs then follow from a physical and a logical Pauli correction, so the
    residue decides validity; every layer it passes is still evaluated in full.

    The system comes from a CSS evaluator (syndromes and logical labels) or
    from a dense tableau context (the non-stabilizer tableau coordinates).
    """

    def __init__(self, source: object) -> None:
        if isinstance(source, dict):
            from ..logical.group import _native

            ctx = source
            n_qubits = int(cast(int, ctx["n"]))
            r_rows = n_qubits - int(cast(int, ctx["k"]))
            coords = np.asarray(ctx["Tinv"], dtype=np.uint8)[:, r_rows:]
            self.n = n_qubits
            self._native = _native().fold_system(
                np.ascontiguousarray(np.asarray(ctx["T"], dtype=np.uint8)[:r_rows]),
                np.ascontiguousarray(coords[:n_qubits]),
                np.ascontiguousarray(coords[n_qubits:]),
            )
        else:
            self.n = int(cast(Any, source).n)
            self._native = source

    def system(
        self, cells: Sequence[tuple[tuple[int, ...], Sequence[tuple[tuple[int, ...], object]]]]
    ) -> tuple[list[list[int]], int, int]:
        """Residues of every option of `cells` (the first of each cell is `0`), the target and the width.

        Each cell is `(qubits, [(frames, ...), ...])`: one qubit with the frame
        `-1` (ungated) or `0..2`, or a two-cycle with the frames of its qubits.
        A choice of one option per cell gives a valid layer exactly when the
        XOR of the chosen residues equals the target. When the unknowns times
        the compressed width exceed `_SUBSET_SYSTEM_MAX_BITS` it raises
        `_SystemTooLargeError` before building any residue.
        """
        count = sum(len(options) for _, options in cells)
        qubits = np.full((count, 2), -1, dtype=np.int64)
        frames = np.zeros((count, 2), dtype=np.int8)  # -1 (ungated) becomes 3 below
        cell_ptr = np.zeros(len(cells) + 1, dtype=np.int64)
        position = 0
        for index, (cell_qubits, options) in enumerate(cells):
            for option in options:
                qubits[position, : len(cell_qubits)] = cell_qubits
                frames[position, : len(cell_qubits)] = option[0]
                position += 1
            cell_ptr[index + 1] = position
        out = self._native.compress(qubits, np.where(frames < 0, 3, frames).astype(np.uint8), cell_ptr)
        width = int(out["width"])
        if (count - len(cells)) * width > _SUBSET_SYSTEM_MAX_BITS:
            raise _SystemTooLargeError
        bits = np.asarray(out["option_bits"], dtype=np.int64)
        ptr = np.asarray(out["option_ptr"], dtype=np.int64)
        values = [_set_bits(bits[ptr[o] : ptr[o + 1]], width) for o in range(count)]
        residues = [values[int(cell_ptr[c]) : int(cell_ptr[c + 1])] for c in range(len(cells))]
        return residues, _set_bits(np.asarray(out["target"], dtype=np.int64), width), width

    def solve(self, perm: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """One valid layer on `perm` in `frames` whose set of gated fixed points is solved for, or `None`.

        Gating fixed point `q` in frame `frames[q]` adds its residue, so a valid
        set of fixed points solves `Σ (chosen residues) = T` over GF(2), `T`
        the residue of the two-cycles alone. Raises `_SystemTooLargeError` as
        `system` does.
        """
        index = np.arange(self.n, dtype=np.int64)
        fixed = np.flatnonzero(perm == index)
        frames = np.asarray(frames, dtype=np.int8)
        cells: list[tuple[tuple[int, ...], list[tuple[tuple[int, ...], object]]]] = [
            ((int(q),), [((-1,), True), ((int(frames[q]),), True)]) for q in fixed.tolist()
        ]
        cells += [
            ((int(a), int(perm[a])), [((int(frames[a]), int(frames[perm[a]])), True)])
            for a in np.flatnonzero(perm > index).tolist()
        ]
        residues, target, _width = self.system(cells)
        pivots: dict[int, tuple[int, int]] = {}
        for position in range(int(fixed.size)):
            value, combo = _reduce_bits_pair(pivots, residues[position][1], 1 << position)
            if value:
                pivots[value.bit_length()] = (value, combo)
        remainder, solution = _reduce_bits_pair(pivots, target, 0)
        if remainder:
            return None
        diag = np.zeros((self.n,), dtype=bool)
        diag[fixed[[bit for bit in range(fixed.size) if (solution >> bit) & 1]]] = True
        return frames.copy(), diag


class _SystemTooLargeError(Exception):
    """A fold layer system larger than `_SUBSET_SYSTEM_MAX_BITS`: its search is left out and the result partial."""


def _cycle_type(perm: np.ndarray) -> str:
    """The cycle type of an involution, as `2^a 1^b` (two-cycles, fixed points)."""
    perm = np.asarray(perm, dtype=np.int64)
    fixed = int(np.count_nonzero(perm == np.arange(perm.size)))
    return f"2^{(int(perm.size) - fixed) // 2} 1^{fixed}"


def _record_verdict(entry: dict[str, Any], plane: str, *, kept: bool, duplicate: bool, reasons: list[str]) -> None:
    """Merge one evaluated layer into its candidate's verdict for `plane`: kept, not new, or why it failed."""
    cell = entry["planes"].setdefault(plane, {"layers": 0, "kept": False, "duplicate": False, "reasons": set()})
    cell["layers"] += 1
    cell["kept"] |= kept
    cell["duplicate"] |= duplicate
    cell["reasons"].update(reasons)


def _class_verdicts(verdicts: dict[int, dict[str, Any]]) -> list[dict[str, object]]:
    """The per-candidate, per-plane outcomes: `kept`, `not new modulo logical Paulis` or `invalid` with its reasons."""
    rows: list[dict[str, object]] = []
    for position in sorted(verdicts):
        entry = verdicts[position]
        for plane, cell in sorted(entry["planes"].items()):
            outcome = "kept" if cell["kept"] else "not new modulo logical Paulis" if cell["duplicate"] else "invalid"
            rows.append(
                {
                    "candidate": position,
                    "candidate_source": entry["candidate_source"],
                    "cycle_type": entry["cycle_type"],
                    "class_size": entry["class_size"],
                    "plane": plane,
                    "outcome": outcome,
                    "reasons": [] if outcome != "invalid" else sorted(cell["reasons"]),
                    "layers": cell["layers"],
                }
            )
    return rows


def _set_bits(bits: np.ndarray, width: int) -> int:
    """The integer of `width` bits with the given set bits."""
    if bits.size == 0:
        return 0
    packed = np.zeros(((int(width) + 7) // 8,), dtype=np.uint8)
    np.bitwise_or.at(packed, bits >> 3, (1 << (bits & 7)).astype(np.uint8))
    return int.from_bytes(packed.tobytes(), "little")


def _conjugate_compact(element: _CompactFoldElement, frame: _CompactFoldElement) -> _CompactFoldElement:
    """`M^{-1} G M` for the relabeling `m`: an automorphism of the code becomes one of its CSS form."""
    return _compact_fold_multiply(_compact_fold_multiply(_compact_fold_inverse(frame), element), frame)


def _lift_orientations(element: _CompactFoldElement) -> tuple[np.ndarray, np.ndarray]:
    """The lift frames of a realizer with every two-cycle in each of its two orientations.

    The first array is the lift frame (qubit `a < b` of a two-cycle in
    frame Z, `b` in the first frame among the images of X and Y under the
    Clifford of `g` from `a` to `b`); the second takes
    `b` in frame Z and `a` in the first frame among the images of X and Y
    under the Clifford of `g` from `b` to `a`. Fixed points get the same
    frame in both (the first of the two axes `g` exchanges, Z when it
    exchanges none).
    """
    perm, labels = element
    n_qubits = int(perm.size)
    images = _AXIS_IMAGE[np.asarray(labels, dtype=np.int64)]
    first = np.zeros((n_qubits,), dtype=np.int8)
    second = np.zeros((n_qubits,), dtype=np.int8)
    for q in range(n_qubits):
        partner = int(perm[q])
        if partner == q:
            exchanged = [axis for axis in range(3) if images[q, axis] != axis]
            if len(exchanged) == 2:
                first[q] = second[q] = min(int(_FRAME_OF_AXIS[axis]) for axis in exchanged)
        elif q < partner:
            first[partner] = min(int(_FRAME_OF_AXIS[images[q, axis]]) for axis in (0, 2))
            second[q] = min(int(_FRAME_OF_AXIS[images[partner, axis]]) for axis in (0, 2))
    return first, second


def _layer_key(perm: np.ndarray, frames: np.ndarray, diag: np.ndarray) -> bytes:
    """Identity of a fold layer: the permutation, and the frame of every qubit that carries a gate."""
    n_qubits = int(perm.size)
    gated = (np.asarray(perm, dtype=np.int64) != np.arange(n_qubits, dtype=np.int64)) | np.asarray(diag, dtype=bool)
    shown = np.where(gated, np.asarray(frames, dtype=np.int8), -1).astype(np.int8)
    return np.asarray(perm, dtype=np.int64).tobytes() + shown.tobytes()


def _transport_layer(
    conjugator: _CompactFoldElement, perm: np.ndarray, frames: np.ndarray, diag: np.ndarray
) -> _FoldLayer:
    """The layer `C^{-1} F C` for the automorphism `c` with symplectic `C`.

    `c` sends axis `P` of qubit `q` to axis `L_q(P)` of qubit `s(q)`.
    Conjugation preserves anticommutation, so the conjugate of the layer of
    `(perm, frames)` is the layer of `s perm s^{-1}` with qubit `s(q)` in
    the frame of `L_q(frame of q)`, up to a physical Pauli.
    """
    c_perm, c_labels = conjugator
    n_qubits = int(perm.size)
    target = np.empty((n_qubits,), dtype=np.int64)
    target[np.asarray(c_perm, dtype=np.int64)] = np.arange(n_qubits, dtype=np.int64)
    axes = _FRAME_OF_AXIS[np.asarray(frames, dtype=np.int64)]
    moved_axes = _AXIS_IMAGE[np.asarray(c_labels, dtype=np.int64), axes]
    out_perm = np.empty((n_qubits,), dtype=np.int64)
    out_perm[target] = target[np.asarray(perm, dtype=np.int64)]
    out_frames = np.empty((n_qubits,), dtype=np.int8)
    out_frames[target] = _FRAME_OF_AXIS[moved_axes]
    out_diag = np.empty((n_qubits,), dtype=bool)
    out_diag[target] = np.asarray(diag, dtype=bool)
    return out_perm, out_frames, out_diag


def _logical_action_of_symplectic(ctx: dict[str, object], symplectic: np.ndarray) -> np.ndarray:
    """Logical symplectic action (modulo logical Paulis) of a code-preserving physical symplectic."""
    images = gf2_matmul(np.asarray(ctx["T"], dtype=np.int8), symplectic)
    return _logical_action_from_tableau_product(gf2_matmul(images, ctx["Tinv"]), int(ctx["k"]))


def _compact_logical_action(source: object, element: _CompactFoldElement) -> np.ndarray:
    """Logical action (modulo logical Paulis) of a code automorphism in compact form.

    `source` is the code's `CssActions` or its dense tableau context.
    """
    if isinstance(source, dict):
        return _logical_action_of_symplectic(source, _compact_fold_to_symplectic(element)).astype(np.uint8)
    return np.asarray(cast(Any, source).monomial(element[0], element[1])["uact"], dtype=np.uint8)


def _qubit_permutation_is_involution(element: _CompactFoldElement) -> bool:
    perm = np.asarray(element[0], dtype=np.int64)
    return bool(np.array_equal(perm[perm], np.arange(perm.size, dtype=np.int64)))


def _candidate_involutions(
    base_compact: Sequence[_CompactFoldElement],
    *,
    n_qubits: int,
    derive_involutions: bool,
    max_involution_nodes: int,
) -> tuple[Iterator[dict[str, object]], int, dict[str, object], list[_CompactFoldElement]]:
    """Return the candidates (streamed), their count, the class record and the conjugating generators.

    With `derive_involutions` the candidates are one automorphism per class
    of involutive qubit permutations (see `involution_classes`), and the
    conjugators generate the axis-uniform subgroup that defines the classes.
    The class rows stay in the array the native computation charged to its
    budget; each candidate record is built when it is consumed.
    Otherwise the candidates are the nonidentity generators whose qubit
    permutation is an involution, one per permutation, and there are no
    conjugators.
    """
    if not derive_involutions:
        seen: set[bytes] = set()
        out: list[dict[str, object]] = []
        for index, element in enumerate(base_compact):
            key = np.asarray(element[0], dtype=np.int64).tobytes()
            if not _compact_fold_is_identity(element) and _qubit_permutation_is_involution(element) and key not in seen:
                seen.add(key)
                out.append({"compact": element, "candidate_source": "generator", "input_generator_index": index})
        # Only the generators' own involutions are evaluated: no class search ran.
        return iter(out), len(out), {"enabled": False, "status": "not_requested", "complete": False}, []
    gens = [element for element in base_compact if not _compact_fold_is_identity(element)]
    if not gens:
        return iter(()), 0, {"enabled": True, "status": "no_generators", "complete": True}, []
    from .._finder.group_intersection import involution_classes

    classes = involution_classes(
        np.asarray([_compact_to_axis_points(element) for element in gens], dtype=np.int64),
        int(n_qubits),
        max_nodes=int(max_involution_nodes),
    )
    sizes = cast(list[int | None], classes["class_sizes"])
    rows = cast(np.ndarray, classes["representatives"])
    candidates = (
        {
            "compact": _compact_from_axis_points(points, int(n_qubits)),
            "candidate_source": "class_representative",
            "class_size": size,
        }
        for points, size in zip(rows, sizes, strict=True)
    )
    complete = classes["complete"] is True
    meta: dict[str, object] = {
        "enabled": True,
        "method": "Sylow-subgroup involution classes",
        "status": "ok" if complete else "incomplete",
        "complete": complete,
        "group_order": str(classes.get("group_order", "")),
        "qubit_group_order": str(classes.get("qubit_group_order", "")),
        "conjugating_order": str(classes.get("conjugating_order", "")),
        "conjugating_is_group": bool(classes.get("conjugating_is_group", False)),
        "sylow_order": str(classes.get("sylow_order", "")),
        "sylow_class_count": int(cast(int, classes.get("sylow_classes", 0))),
        "conjugacy_test_count": int(cast(int, classes.get("conjugacy_tests", 0))),
        "coset_count": int(cast(int, classes.get("cosets", 0))),
        "class_count": len(sizes),
        "class_sizes": [None if size is None else str(size) for size in sizes],
        "nodes": int(cast(int, classes.get("nodes", 0))),
        "node_limit": int(max_involution_nodes),
    }
    if not complete:
        meta["stop_reason"] = str(classes.get("message", ""))
    conjugators = [
        _compact_from_axis_points(points, int(n_qubits)) for points in cast(np.ndarray, classes["conjugators"])
    ]
    return candidates, len(sizes), meta, conjugators


def _reduce_bits(basis: dict[int, int], value: int) -> int:
    """`value` reduced by an echelon basis keyed by leading bit."""
    while value:
        lead = value.bit_length()
        row = basis.get(lead)
        if row is None:
            return value
        value ^= row
    return 0


def _reduce_bits_pair(basis: dict[int, tuple[int, int]], value: int, payload: int) -> tuple[int, int]:
    """Reduce `(value, payload)` together against an augmented echelon basis keyed by leading bit."""
    while value:
        lead = value.bit_length()
        entry = basis.get(lead)
        if entry is None:
            return value, payload
        value ^= entry[0]
        payload ^= entry[1]
    return 0, payload


def _row_bits(matrix: np.ndarray) -> list[int]:
    """The rows of a binary matrix as integers (bit `j` = column `j`)."""
    packed = np.packbits(np.asarray(matrix, dtype=np.uint8) & 1, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


class _SquareZeroGroup:
    """The group generated by symplectics `I + N` whose `N` span a space `V` with `N N' = 0` for all `N, N'` in `V`.

    Then `(I + N)(I + N') = I + (N + N')`, so the group is `{I + N : N in V}`,
    elementary abelian of order `2^dim V`, and `A` is a member exactly when
    `A + I` lies in `V`. The products vanish exactly when the row space `R`
    of `V` lies in the common left kernel `K` of `V`, which is kept as both
    grow: a new `N` keeps the property when its rows lie in `K` and `R + rows(N)`
    lies in the left kernel of `N`. Fold gates in one uniform plane of a CSS
    code act in this way on a CSS logical basis (`[[I, B], [0, I]]` for the Z
    plane), so their group is found by linear algebra, whatever its order.
    """

    def __init__(self, k2: int) -> None:
        self.k2 = int(k2)
        self.span: dict[int, int] = {}
        self.rows: dict[int, int] = {}
        self.kernel = np.eye(self.k2, dtype=np.uint8)

    @property
    def order(self) -> int:
        return 1 << len(self.span)

    def contains(self, action: np.ndarray) -> bool:
        square = np.asarray(action, dtype=np.uint8) ^ np.eye(self.k2, dtype=np.uint8)
        return _reduce_bits(self.span, int.from_bytes(np.packbits(square, bitorder="little").tobytes(), "little")) == 0

    def add(self, action: np.ndarray) -> bool:
        """Add one generator; return `False` without modifying the group if the form breaks."""
        square = np.asarray(action, dtype=np.uint8) ^ np.eye(self.k2, dtype=np.uint8)
        flat = _reduce_bits(self.span, int.from_bytes(np.packbits(square, bitorder="little").tobytes(), "little"))
        if not flat:
            return True
        if gf2_matmul(square, square).any():
            return False
        kernel_basis: dict[int, int] = {}
        for row in _row_bits(self.kernel):
            reduced = _reduce_bits(kernel_basis, row)
            if reduced:
                kernel_basis[reduced.bit_length()] = reduced
        new_rows = [row for row in _row_bits(square) if row]
        if any(_reduce_bits(kernel_basis, row) for row in new_rows):
            return False
        rows = dict(self.rows)
        for row in new_rows:
            reduced = _reduce_bits(rows, row)
            if reduced:
                rows[reduced.bit_length()] = reduced
        row_matrix = ints_to_rows(tuple(rows.values()), self.k2)
        if gf2_matmul(row_matrix, square).any():
            return False
        images = gf2_matmul(self.kernel, square)
        # The vectors `v` with `v @ images == 0`; only their span is used.
        combos = gf2_kernel_basis(images.T, width=int(images.shape[0])).astype(np.uint8, copy=False)
        self.kernel = gf2_matmul(combos, self.kernel) if combos.size else np.zeros((0, self.k2), dtype=np.uint8)
        self.rows = rows
        self.span[flat.bit_length()] = flat
        return True


def _fold_class_closure(
    source: object,
    kept_gates: list[tuple[_CompactFoldElement, _FoldLayer, np.ndarray]],
    conjugators: Sequence[_CompactFoldElement],
    evaluate,
    seconds: float | None = None,
) -> tuple[int | None, dict[str, object], LogicalGroup | None]:
    """Close kept fold gates under axis-uniform conjugation.

    Each new logical action is evaluated as a physical layer.
    Square-zero actions use a binary span at any k; other actions use a
    stabilizer chain, which stops the closure as incomplete above
    `MAX_LOGICAL_QUBITS` logical qubits. `source` is the code's `CssActions`
    or its dense tableau context, for the conjugators' logical actions.

    Returns:
        (order, record, chain). Resource limits leave order unset.
        A square-zero closure also leaves chain unset.
        Generator i of a returned chain is kept gate i. Each new conjugate can
        extend the chain within the time of its last fresh compilation;
        an extension stop triggers recompilation with a base for the larger group.
        seconds=None uses the call deadline. Each added nonmember at least doubles
        the generated order.
    """
    from ..logical.group import MAX_LOGICAL_QUBITS, Limits, LogicalGroup, ResourceLimit

    record: dict[str, object] = {"added_gate_count": 0, "complete": True}
    actions = [np.asarray(action, dtype=np.uint8) for _, _, action in kept_gates if np.asarray(action).size]
    if not actions:
        return 1, record, None
    conj = []
    for c in conjugators:
        c_inv = _compact_fold_inverse(c)
        conj.append((c, c_inv, _compact_logical_action(source, c), _compact_logical_action(source, c_inv)))
    seen: set[bytes] = {_layer_key(*layer) for _, layer, _ in kept_gates}
    tracked = _SquareZeroGroup(int(actions[0].shape[0]))
    square_zero: _SquareZeroGroup | None = tracked if all(tracked.add(action) for action in actions) else None
    group: LogicalGroup | None = None
    compile_sec = 0.0
    stop_at = None if seconds is None else time.perf_counter() + max(0.0, float(seconds))

    def time_left() -> float | None:
        if stop_at is None:
            return None
        left = stop_at - time.perf_counter()
        if left <= 0.0:
            raise ResourceLimit("the time for the fold group closure ran out")
        return left

    def compile_all() -> LogicalGroup:
        nonlocal compile_sec
        if int(actions[0].shape[0]) > 2 * MAX_LOGICAL_QUBITS:
            raise ResourceLimit(
                f"the fold gates do not close under conjugation as one square-zero span, and a stabilizer chain "
                f"holds at most {MAX_LOGICAL_QUBITS} logical qubits"
            )
        started = time.perf_counter()
        compiled = LogicalGroup(np.array(actions, dtype=np.uint8), limits=Limits(seconds=time_left()))
        compile_sec = time.perf_counter() - started
        return compiled

    try:
        if square_zero is None:
            group = compile_all()
        position = 0
        while position < len(kept_gates):
            lift, layer, a = kept_gates[position]
            position += 1
            for c, c_inv, b, b_inv in conj:
                left = time_left()
                conjugate = gf2_matmul(gf2_matmul(b_inv, np.asarray(a, dtype=np.uint8)), b).astype(np.uint8)
                if (
                    square_zero.contains(conjugate)
                    if square_zero is not None
                    else cast(LogicalGroup, group).contains(conjugate)
                ):
                    continue
                member = _transport_layer(c, *layer)
                key = _layer_key(*member)
                if key in seen:
                    continue
                seen.add(key)
                before = len(kept_gates)
                evaluate(
                    _compact_fold_multiply(_compact_fold_multiply(c_inv, lift), c),
                    member,
                    {"candidate_source": "class_member"},
                )
                added = [
                    np.asarray(action, dtype=np.uint8)
                    for _, _, action in kept_gates[before:]
                    if np.asarray(action).size
                ]
                if not added:
                    continue
                record["added_gate_count"] = int(record["added_gate_count"]) + len(added)
                actions.extend(added)
                if square_zero is not None:
                    if not all(square_zero.add(action) for action in added):
                        square_zero = None
                        group = compile_all()
                    continue
                try:
                    budget = max(0.05, compile_sec)
                    cast(LogicalGroup, group).extend(
                        np.array(added, dtype=np.uint8),
                        limits=Limits(seconds=budget if left is None else min(budget, left)),
                    )
                except ResourceLimit:
                    record["recompiled"] = int(record.get("recompiled", 0)) + 1
                    group = compile_all()
        record["method"] = "square-zero span" if square_zero is not None else "stabilizer chain"
        if square_zero is not None:
            return square_zero.order, record, None
        return cast(LogicalGroup, group).order, record, group
    except ResourceLimit as exc:
        record.update(complete=False, stop_reason=str(exc))
        return None, record, None


# Largest layer system (unknowns times residue bits) solved per permutation.
_SUBSET_SYSTEM_MAX_BITS = 1 << 28
_SYSTEM_TOO_LARGE = "a fold layer system exceeded its size bound"
# Valid two-cycle frame choices evaluated per lift-frame search (one coset of
# the qubit-fixing subgroup, one relabeling, one choice of fixed-point frames).
_LIFT_PATTERN_LIMIT = 64
# Share of the time left before the call deadline that the fold group closure
# may take; the rest is kept for the remaining families and the result.
_FOLD_CLOSURE_SHARE = 0.875


# Maximum cosets of K' in K enumerated by _realizer_cosets before disclosing
# incompleteness and falling back to one realizer per involution (prevents OOM
# on disjoint products such as m copies of [[4, 2, 2]] where [K : K'] = 6^m).
_MAX_REALIZER_COSETS = 4096


class _RealizerCosets:
    """Qubit-fixing automorphisms represented by independent and linear choices.

    Local order-three factors vary independently within a coset.
    Coupled order-two choices use a binary subspace W.

    Attributes:
        cosets: (representative, domains) per coset; domains[q] lists that
            qubit's Cliffords. For a coupled qubit, index j is its value w_q.
        coupled: Qubits whose choices are constrained by W.
        columns: Coupled choices as bit-mask linear forms on W.
        record: order, cosets, linear_dimension and complete; stop_reason on a stop.
    """

    def __init__(
        self,
        cosets: list[tuple[_CompactFoldElement, list[np.ndarray]]],
        coupled: np.ndarray,
        columns: dict[int, int],
        record: dict[str, object],
    ) -> None:
        self.cosets = cosets
        self.coupled = coupled
        self.columns = columns
        self.record = record

    @classmethod
    def trivial(cls, n_qubits: int, record: dict[str, object]) -> _RealizerCosets:
        """Only the identity: one realizer per permutation."""
        identity = (np.arange(int(n_qubits), dtype=np.int64), np.zeros((int(n_qubits),), dtype=np.uint8))
        domains = [np.zeros((1,), dtype=np.uint8) for _ in range(int(n_qubits))]
        return cls([(identity, domains)], np.zeros((int(n_qubits),), dtype=bool), {}, record)


def _label_closure(labels: Sequence[int]) -> list[int]:
    """The subgroup of the six single-qubit Clifford labels generated by `labels`, identity first."""
    group = [0]
    frontier = [0]
    while frontier:
        current = frontier.pop()
        for label in labels:
            product = int(_COMPACT_CLIFFORD_PRODUCT[current, int(label)])
            if product not in group:
                group.append(product)
                frontier.append(product)
    return group


def _qpcm_to_axis_points(rows: object, n_qubits: int) -> np.ndarray:
    """Tripled-QPCM permutations as permutations of the axis points.

    QPCM column block `X`, `Z`, `X+Z` of qubit `q` is the support of the Paulis
    off axis `Z`, `X`, `Y`: the two labelings differ by exchanging the first
    two blocks, so each permutation is conjugated by that exchange.
    """
    n = int(n_qubits)
    perms = np.asarray(rows, dtype=np.int64).reshape(-1, 3 * n)
    relabel = np.concatenate([np.arange(n, 2 * n), np.arange(n), np.arange(2 * n, 3 * n)])
    out = np.empty_like(perms)
    out[:, relabel] = relabel[perms]
    return out


def _realizer_cosets(
    generators: Sequence[_CompactFoldElement],
    n_qubits: int,
    qubit_kernel: tuple[dict[str, object], _CompactFoldElement | None] | None = None,
) -> _RealizerCosets:
    """The qubit-fixing subgroup of `<generators>` in the form of `_RealizerCosets`.

    The subgroup and its generators come from its stabilizer chain
    (`autkit._finder.group_intersection.block_stabilizer` on the axis
    points), or from `qubit_kernel`: the `block_stabilizer` result of the same
    group on its tripled-QPCM permutations, with the frame the generators are
    conjugated by (`None` for none). `N_q` is found by testing the at most five nonidentity Cliffords
    of `K_q` for membership (the order of `K` is unchanged by adding a
    member). The cosets of `K'` are enumerated from the generators of `K`;
    each Schreier generator lies in `K'`, and their bits on the qubits outside
    `Q3` span `W` (Schreier's lemma; `K'` maps onto `K_E` by restriction).
    """
    from .._finder.group_intersection import block_stabilizer

    n = int(n_qubits)
    gens = [g for g in generators if not _compact_fold_is_identity(g)]
    if not gens:
        return _RealizerCosets.trivial(n, {"order": "1", "cosets": 1, "linear_dimension": 0, "complete": True})
    degree = 3 * n
    if qubit_kernel is None:
        axis_generators = np.asarray([_compact_to_axis_points(g) for g in gens], dtype=np.int64)
        result = block_stabilizer(axis_generators, degree, n_blocks=n, fix_blocks=True)
        kernel_rows = cast(Sequence[object], result.get("generators") or [])
    else:
        result, frame = qubit_kernel
        rows = np.asarray(result.get("generators") or np.zeros((0, degree)), dtype=np.int64).reshape(-1, degree)
        kernel_rows = [
            _compact_to_axis_points(_conjugate_compact(_compact_from_axis_points(row, n), frame))
            if frame is not None
            else row
            for row in _qpcm_to_axis_points(rows, n)
        ]
    order = int(str(result.get("order") or 0))
    if result.get("status") != "ok":
        return _RealizerCosets.trivial(
            n,
            {
                "order": str(order),
                "complete": False,
                "stop_reason": "the qubit-fixing automorphisms were not computed; one realizer per involution was used",
            },
        )
    kernel = [g for g in (_compact_from_axis_points(row, n) for row in kernel_rows) if not _compact_fold_is_identity(g)]
    labels = np.asarray([g[1] for g in kernel], dtype=np.int64).reshape(len(kernel), n)
    projections = [_label_closure(labels[:, q].tolist()) for q in range(n)]
    q3 = [q for q in range(n) if len(projections[q]) % 3 == 0]
    in_q3 = np.zeros((n,), dtype=bool)
    in_q3[q3] = True
    identity_perm = np.arange(n, dtype=np.int64)
    kernel_axis_rows = np.asarray([_compact_to_axis_points(g) for g in kernel], dtype=np.int64)

    def member(q: int, label: int) -> bool:
        remaining_sec()
        local = np.zeros((n,), dtype=np.uint8)
        local[q] = label
        points = _compact_to_axis_points((identity_perm, local))
        rows = np.vstack([kernel_axis_rows, points[None, :]])
        return int(str(block_stabilizer(rows, degree, n_blocks=n, fix_blocks=True).get("order") or 0)) == order

    local_groups = {q: [0, *(label for label in projections[q][1:] if member(q, label))] for q in q3}

    def key(element: _CompactFoldElement) -> tuple[int, ...]:
        return tuple(
            min(int(_COMPACT_CLIFFORD_PRODUCT[int(element[1][q]), n_label]) for n_label in local_groups[q]) for q in q3
        )

    identity = (identity_perm, np.zeros((n,), dtype=np.uint8))
    reps: dict[tuple[int, ...], _CompactFoldElement] = {key(identity): identity}
    queue = [identity]
    spans: dict[int, int] = {}  # GF(2) echelon basis of W over the qubits outside Q3, by leading bit
    position = 0
    while position < len(queue):
        remaining_sec()
        rep = queue[position]
        position += 1
        for g_idx, g in enumerate(kernel):
            if g_idx and not (g_idx & 63):
                remaining_sec()
            image = _compact_fold_multiply(rep, g)
            image_key = key(image)
            known = reps.get(image_key)
            if known is None:
                if len(reps) >= _MAX_REALIZER_COSETS:
                    return _RealizerCosets.trivial(
                        n,
                        {
                            "order": str(order),
                            "cosets": 1,
                            "cosets_lower_bound": len(reps) + 1,
                            "complete": False,
                            "stop_reason": (
                                f"the qubit-fixing subgroup has more than {_MAX_REALIZER_COSETS} cosets; "
                                "one realizer per involution was used"
                            ),
                        },
                    )
                reps[image_key] = image
                queue.append(image)
                continue
            schreier = _compact_fold_multiply(_compact_fold_inverse(known), image)
            vector = _reduce_bits(
                spans,
                int.from_bytes(np.packbits((schreier[1] != 0) & ~in_q3, bitorder="little").tobytes(), "little"),
            )
            if vector:
                spans[vector.bit_length()] = vector
    basis = list(spans.values())
    tau = {q: projections[q][1] for q in range(n) if not in_q3[q] and len(projections[q]) == 2}
    in_w = 0
    for vector in basis:
        in_w |= vector
    coupled = np.zeros((n,), dtype=bool)
    columns: dict[int, int] = {}
    for q in tau:
        if not (in_w >> q) & 1:
            continue
        if _reduce_bits(spans, 1 << q):
            coupled[q] = True
            columns[q] = sum(((vector >> q) & 1) << i for i, vector in enumerate(basis))
    cosets: list[tuple[_CompactFoldElement, list[np.ndarray]]] = []
    for rep in queue:
        domains: list[np.ndarray] = []
        for q in range(n):
            base = int(rep[1][q])
            if in_q3[q]:
                values = [int(_COMPACT_CLIFFORD_PRODUCT[base, n_label]) for n_label in local_groups[q]]
            elif q in tau and (in_w >> q) & 1:
                values = [base, int(_COMPACT_CLIFFORD_PRODUCT[base, tau[q]])]
            else:
                values = [base]
            domains.append(np.asarray(values, dtype=np.uint8))
        cosets.append((rep, domains))
    record: dict[str, object] = {
        "order": str(order),
        "cosets": len(cosets),
        "linear_dimension": len(basis),
        "complete": True,
    }
    return _RealizerCosets(cosets, coupled, columns, record)


# Nodes of a cell walk between two checks of the call deadline.
_SEARCH_DEADLINE_STRIDE = 4096


def _add_literal(system: dict[int, tuple[int, int]], column: int, value: int) -> dict[int, tuple[int, int]] | None:
    """`system` with the equation `column . lambda = value` added, or `None` when inconsistent."""
    row, rhs = _reduce_bits_pair(system, column, value & 1)
    if row:
        out = dict(system)
        out[row.bit_length()] = (row, rhs)
        return out
    return system if rhs == 0 else None


def _resolve_alternatives(
    system: dict[int, tuple[int, int]], pending: Sequence[list[tuple[int, int]]]
) -> dict[int, tuple[int, int]] | None:
    """A system satisfying one alternative of every pending option, or `None` when there is none."""
    stack: list[tuple[int, dict[int, tuple[int, int]]]] = [(0, system)]
    while stack:
        depth, current = stack.pop()
        if depth == len(pending):
            return current
        for column, value in reversed(pending[depth]):
            extended = _add_literal(current, column, value)
            if extended is not None:
                stack.append((depth + 1, extended))
    return None


def _search_cells(
    cells: Sequence[tuple[tuple[int, ...], list[tuple[tuple[int, ...], int, object]]]],
    n_pair_cells: int,
    *,
    max_patterns: int,
    every_fixed: bool = False,
    target: int = 0,
) -> tuple[list[list[int]], bool]:
    """Every choice of one option per pair cell that, with one choice per fixed cell, has residue `target`.

    `cells` lists the fixed-point cells, then the pair cells (the last
    `n_pair_cells`); each option is `(frames, residue, constraint)`. The
    residue of a choice is the XOR of its options' residues, so writing option
    `i > 0` of a cell as a unit vector of `m - 1` binary unknowns makes the
    condition one GF(2) linear system. The unknowns are reduced in cell order,
    so every dependency among them is led by an unknown of the last cell it
    involves: a depth-first walk from the last cell to the first fixes each
    cell's unknowns from the dependencies it leads, and keeps a choice when
    it is the zero vector or a unit vector and its constraints stay
    satisfiable. The pair cells come first and the walk over the fixed cells
    stops at its first completion, or with `every_fixed` takes them all.
    Returns the option indices of every cell for each valid choice (at most
    `max_patterns`) and whether more exist. The call deadline is checked as
    the walk proceeds.
    """
    sizes = [len(options) for _, options in cells]
    starts = np.concatenate([[0], np.cumsum([size - 1 for size in sizes])]).astype(int).tolist()
    target = int(target)
    for _, options in cells:
        target ^= options[0][1]
    pivots: dict[int, tuple[int, int]] = {}
    led: list[list[int]] = [[] for _ in cells]
    steps = 0
    for index, (_, options) in enumerate(cells):
        for offset, (_, residue, _) in enumerate(options[1:]):
            steps += 1
            if not (steps & 63):
                remaining_sec()
            value, combo = _reduce_bits_pair(pivots, residue ^ options[0][1], 1 << (starts[index] + offset))
            if value:
                pivots[value.bit_length()] = (value, combo)
            else:
                led[index].append(combo)
    remainder, solution = _reduce_bits_pair(pivots, target, 0)
    if remainder:
        return [], False

    def choices(index: int, assignment: int) -> Iterator[tuple[int, int]]:
        """The option index of `cell` for every combination of the dependencies it leads."""
        width = sizes[index] - 1
        for subset in range(1 << len(led[index])):
            current = assignment
            for bit, combo in enumerate(led[index]):
                if (subset >> bit) & 1:
                    current ^= combo
            bits = (current >> starts[index]) & ((1 << width) - 1)
            if bits == 0:
                yield 0, current
            elif bits & (bits - 1) == 0:
                yield bits.bit_length(), current

    def walk(
        last: int, first: int, assignment: int, system: dict, pending: list, picked: list[int], first_only: bool
    ) -> Iterator[tuple[int, dict, list, list[int]]]:
        stack = [(last, assignment, system, pending, picked)]
        visited = 0
        while stack:
            visited += 1
            if not visited % _SEARCH_DEADLINE_STRIDE:
                remaining_sec()
            index, current, sys_now, pend_now, chosen = stack.pop()
            if index < first:
                yield current, sys_now, pend_now, chosen
                if first_only:
                    return
                continue
            children = []
            for option, after in choices(index, current):
                constraint = cells[index][1][option][2]
                next_system, next_pending = sys_now, pend_now
                if constraint is not True:
                    alternatives = cast(list[tuple[int, int]], constraint)
                    if len(alternatives) == 1:
                        extended = _add_literal(sys_now, *alternatives[0])
                        if extended is None:
                            continue
                        next_system = extended
                    else:
                        next_pending = [*pend_now, alternatives]
                children.append((index - 1, after, next_system, next_pending, [option, *chosen]))
            stack.extend(reversed(children))

    n_fixed_cells = len(cells) - int(n_pair_cells)
    found: list[list[int]] = []
    for assignment, system, pending, pair_choice in walk(
        len(cells) - 1, n_fixed_cells, solution, {}, [], [], first_only=False
    ):
        for _, final_system, final_pending, fixed_choice in walk(
            n_fixed_cells - 1, 0, assignment, system, pending, [], first_only=False
        ):
            if _resolve_alternatives(final_system, final_pending) is None:
                continue
            if len(found) == int(max_patterns):
                return found, True
            found.append([*fixed_choice, *pair_choice])
            if not every_fixed:
                break
    return found, False


def _lift_family_tables(
    element: _CompactFoldElement,
    domains: Sequence[np.ndarray],
    relabelings: Sequence[tuple[_CompactFoldElement, _CompactFoldElement]],
    frame_inverse: _CompactFoldElement | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """The lift frames of the realizers `g k` of one coset, one qubit at a time.

    The lift frame of a qubit depends on the Clifford of `k` on that qubit
    alone: the realizer's Clifford at `p` is `g_p` followed by `k` at
    `sigma(p)`, and the frame of `b` in the first orientation of a two-cycle
    `(a b)` reads the Clifford at `a`, the frame of `a` in the second
    orientation the one at `b`, and a fixed point its own; the relabelings and
    the transport to the code's frame act qubit by qubit. So row `j` of each
    table gives every qubit `q` its frame when `k` acts on `q` by
    `domains[q][j]` (the last entry for shorter lists). Returns, for each
    relabeling (and, for a code with a code frame, each of the CSS form carried
    back and the code's own frame), the first and second frames of every row,
    the fixed points of each row that the lift rule gates (those where the
    realizer exchanges two axes) and whether the relabeling is the identity.
    """
    perm = np.asarray(element[0], dtype=np.int64)
    n_qubits = int(perm.size)
    rows = max(int(d.size) for d in domains)
    identity = np.arange(n_qubits, dtype=np.int64)
    no_diag = np.zeros((n_qubits,), dtype=bool)
    sources: list[list[tuple[_CompactFoldElement, _CompactFoldElement | None]]] = []
    for j in range(rows):
        labels = np.asarray([int(d[min(j, d.size - 1)]) for d in domains], dtype=np.uint8)
        realizer = _compact_fold_multiply(element, (identity, labels))
        if frame_inverse is None:
            sources.append([(realizer, None)])
        else:
            sources.append([(realizer, frame_inverse), (_conjugate_compact(realizer, frame_inverse), None)])
    fixed = perm == identity
    tables: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
    for kind in range(len(sources[0])):
        gated = np.asarray(
            [fixed & _TRANSPOSITION_LABEL[np.asarray(sources[j][kind][0][1], dtype=np.int64)] for j in range(rows)]
        )
        for position, (relabel, relabel_inverse) in enumerate(relabelings):
            first = np.empty((rows, n_qubits), dtype=np.int8)
            second = np.empty((rows, n_qubits), dtype=np.int8)
            for j in range(rows):
                source, back = sources[j][kind]
                orientations = _lift_orientations(_conjugate_compact(source, relabel))
                for out, frames in zip((first, second), orientations, strict=True):
                    carried = _transport_layer(relabel_inverse, perm, frames, no_diag)[1]
                    if back is not None:
                        carried = _transport_layer(back, perm, carried, no_diag)[1]
                    out[j] = carried
            tables.append((first, second, gated, position == 0))
    return tables


def _family_cells(
    perm: np.ndarray,
    table: tuple[np.ndarray, np.ndarray, np.ndarray, bool],
    domains: Sequence[np.ndarray],
    cosets: _RealizerCosets,
    mode: object,
) -> tuple[list[tuple[tuple[int, ...], list[tuple[tuple[int, ...], int, object]]]], int]:
    """The cells of one lift-frame table: every fixed point, then every two-cycle, with their options.

    Every option's residue is left at 0 for `_LayerResidues.system` to fill in.

    `mode` selects the layers:

    - `"free"`: a two-cycle `(a b)` takes the frames of either orientation
      for any Clifford its varying qubit can carry, and a fixed point is
      ungated or gated in its frame;
    - `0`, `1`, `2`: the same two-cycles, a fixed point ungated or gated in
      that uniform frame;
    - `"lift"`: the lift layer of each realizer, the first orientation with
      the fixed points where the realizer exchanges two axes gated in the
      first of them (`H` gives `S`);
    - `"pairs"`: the same two-cycles with no fixed point gated.

    Options with equal frames are merged (frame `-1` is an ungated fixed
    point), and an option's constraint is `True` when an independent qubit or
    any value of a coupled one reaches it, otherwise the alternatives
    `(column, value)` on the coupled qubits that reach it.
    """
    first, second, gated = table[0], table[1], table[2]
    n_qubits = int(perm.size)
    index = np.arange(n_qubits, dtype=np.int64)

    def constraint(reach: dict[int, set[int]]) -> object:
        alternatives: list[tuple[int, int]] = []
        for qubit, values in reach.items():
            if not cosets.coupled[qubit] or len(values) == int(domains[qubit].size):
                return True
            alternatives.extend((cosets.columns[qubit], value) for value in sorted(values))
        return alternatives

    def cell(qubits: tuple[int, ...], reached: dict[tuple[int, ...], dict[int, set[int]]]) -> None:
        options = [(frames, 0, constraint(reach)) for frames, reach in reached.items()]
        cells.append((qubits, options))

    cells: list[tuple[tuple[int, ...], list[tuple[tuple[int, ...], int, object]]]] = []
    for q in np.flatnonzero(perm == index).tolist():
        values = range(int(domains[q].size))
        reached: dict[tuple[int, ...], dict[int, set[int]]] = {}
        if mode == "lift":
            for j in values:
                frame = int(first[j, q]) if gated[j, q] else -1
                reached.setdefault((frame,), {}).setdefault(q, set()).add(j)
        else:
            reached[(-1,)] = {q: set(values)}
            if mode == "free":
                for j in values:
                    reached.setdefault((int(first[j, q]),), {}).setdefault(q, set()).add(j)
            elif mode != "pairs":
                reached[(int(cast(int, mode)),)] = {q: set(values)}
        cell((q,), reached)
    pairs = np.flatnonzero(perm > index).tolist()
    for a in pairs:
        b = int(perm[a])
        reached = {}
        for j in range(int(domains[b].size)):
            reached.setdefault((int(first[j, a]), int(first[j, b])), {}).setdefault(b, set()).add(j)
        if mode not in ("lift", "pairs"):
            for j in range(int(domains[a].size)):
                reached.setdefault((int(second[j, a]), int(second[j, b])), {}).setdefault(a, set()).add(j)
        cell((a, b), reached)
    return cells, len(pairs)


def fold_transversal_candidates_from_symplectic(
    S_symp: np.ndarray,
    L_symp: np.ndarray,
    *,
    symplectic_mats: Sequence[object] | None = None,
    compact_generators: Sequence[object] | None = None,
    derive_involutions: bool = True,
    max_involution_nodes: int = 0,
    include_diagnostics: bool = False,
    keep_invalid: bool = False,
    low_weight_rows: np.ndarray | None = None,
) -> dict[str, object]:
    """Find verified fold phase layers from stabilizer rows and automorphisms.

    Frames are uniform, CSS-derived or mixed.
    A solved Pauli layer corrects stabilizer signs.
    Retained gates have distinct logical actions modulo logical Paulis.

    Args:
        S_symp: Symplectic stabilizer rows.
        L_symp: Symplectic logical rows.
        symplectic_mats: Dense 2n by 2n local-Clifford symplectic generators.
        compact_generators: Records with qubit_permutation and
            local_clifford_labels, single_qubit_cliffords or local_clifford_blocks,
            or (permutation, labels) pairs, as an alternative to symplectic_mats.
        derive_involutions: Use involution classes; False uses generators whose
            qubit permutations are involutive.
        max_involution_nodes: Class-search node budget; 0 uses time and memory.
        include_diagnostics: Include phase matrices, dense symplectic actions
            and per-row residual supports.
        keep_invalid: Also retain invalid variants; reasons are counted regardless.
        low_weight_rows: Symplectic stabilizer rows for CSS-frame detection.

    Returns:
        A dictionary with status, n, k, logical_basis (lx/lz rows and
        aligned_to_input), generators (one gate per logical action modulo
        logical Paulis, plus invalid records when keep_invalid=True),
        generator_count, input_generator_count, candidate_involution_count,
        evaluated_variant_count, unique_logical_gate_count,
        duplicate_logical_gate_count, exact_valid_count, invalid_reason_counts,
        class_verdicts, involution_search, code_frame, logical_closure and
        logical_group_order. Gate rows include qubit_permutation, fold_plane,
        fold_rule, fold_frames, candidate_source and class_size. See
        docs/guide.md for field details.
    """
    return _fold_transversal_search(
        S_symp,
        L_symp,
        symplectic_mats=symplectic_mats,
        compact_generators=compact_generators,
        derive_involutions=derive_involutions,
        max_involution_nodes=max_involution_nodes,
        include_diagnostics=include_diagnostics,
        keep_invalid=keep_invalid,
        low_weight_rows=low_weight_rows,
    )[0]


def _fold_transversal_search(
    S_symp: np.ndarray,
    L_symp: np.ndarray,
    *,
    symplectic_mats: Sequence[object] | None = None,
    compact_generators: Sequence[object] | None = None,
    derive_involutions: bool = True,
    max_involution_nodes: int = 0,
    include_diagnostics: bool = False,
    keep_invalid: bool = False,
    low_weight_rows: np.ndarray | None = None,
    closure: bool = True,
    qubit_kernel: dict[str, object] | None = None,
    css: CssActions | bool | None = None,
) -> tuple[dict[str, object], LogicalGroup | None]:
    """`fold_transversal_candidates_from_symplectic` with the closure optional, and its chain.

    Without `closure` the kept gates are the evaluated layers alone (no
    `class_member` gates): with the automorphism gates they generate every
    fold gate, so a group that holds both needs no closure. The payload then
    reports `logical_closure={"complete": False, "skipped": True}` and no
    `logical_group_order`. Also returns the stabilizer chain the closure
    compiled for the kept gates (generator `i` is kept gate `i`), or `None`.
    `qubit_kernel` is the `block_stabilizer` result of the qubit-fixing
    subgroup on the generators' tripled-QPCM permutations, when the caller
    computed it. A code that is CSS as given, with paired logicals, is
    evaluated by its sparse `CssActions` (`css`, built here when `None`,
    none for `False`); other codes and `keep_invalid` use the dense tableau,
    whose invalid records carry the residuals of layers that break the
    stabilizer group. Diagnostics give the same matrices on both paths; the
    per-row tableau coordinates (`unsigned_stabilizer_rows`,
    `unsigned_logical_support_rows`) are tableau data and stay empty on the
    sparse path.
    """
    from .css_actions import css_actions

    blocks = list(symplectic_mats) if symplectic_mats is not None else None
    if blocks is None and compact_generators is None:
        raise ValueError("fold_transversal_candidates_from_symplectic requires symplectic_mats or compact_generators")

    engine: CssActions | None = None
    if not keep_invalid:
        engine = (css_actions(S_symp, L_symp) if css is None else css) or None
    if engine is not None:
        ctx: dict[str, object] = {
            "n": engine.n,
            "k": engine.k,
            "S_symp": as_binary_matrix(S_symp),
            "L_symp": as_binary_matrix(L_symp),
            "logical_basis_aligned": True,
        }
    else:
        ctx = _build_exact_tableau_context(S_symp, L_symp)
    n_qubits = int(ctx["n"])
    n_logical = int(ctx["k"])
    # Empty symplectic blocks are skipped, so an all-empty input returns a
    # zero-gate summary.
    if compact_generators is not None:
        base_compact = [_coerce_compact_fold_generator(item) for item in compact_generators]
        skipped_empty_symplectic_blocks = 0
    else:
        coerced_blocks = [_physical_block_matrix(block) for block in list(blocks or [])]
        nonempty = [block for block in coerced_blocks if int(block.size) > 0]
        skipped_empty_symplectic_blocks = len(coerced_blocks) - len(nonempty)
        base_compact = [_compact_fold_from_symplectic(block) for block in nonempty]

    # The classes, the axis-uniform conjugators and the planes are taken in the
    # frame in which the code is CSS; candidates and conjugators are carried
    # back to the code's own frame, where every layer is evaluated.
    frame, frame_record = _code_frame(np.asarray(ctx["S_symp"]), low_weight_rows=low_weight_rows)
    twisted = bool(np.any(frame[1]))
    candidates, candidate_count, involution_meta, css_conjugators = _candidate_involutions(
        [_conjugate_compact(g, frame) for g in base_compact] if twisted else base_compact,
        n_qubits=n_qubits,
        derive_involutions=bool(derive_involutions),
        max_involution_nodes=int(max_involution_nodes),
    )
    frame_inverse = _compact_fold_inverse(frame)
    conjugators = [_conjugate_compact(c, frame_inverse) for c in css_conjugators] if twisted else css_conjugators
    residues = _LayerResidues(engine if engine is not None else ctx)
    # The automorphisms fixing every qubit (in the CSS form): with a realizer
    # `g` of an involution, the realizers are `g k` for `k` in this subgroup.
    cosets = (
        _realizer_cosets(
            [_conjugate_compact(g, frame) for g in base_compact] if twisted else base_compact,
            n_qubits,
            None if qubit_kernel is None else (qubit_kernel, frame if twisted else None),
        )
        if derive_involutions and involution_meta.get("complete") is True
        else _RealizerCosets.trivial(n_qubits, {})
    )
    kernel_record = cosets.record
    identity_perm = np.arange(n_qubits, dtype=np.int64)
    # The six relabelings of the three axes, one label on every qubit, with their inverses.
    axis_relabelings = [
        (
            (identity_perm, np.full((n_qubits,), label, dtype=np.uint8)),
            (identity_perm, np.full((n_qubits,), _COMPACT_CLIFFORD_INVERSE[label], dtype=np.uint8)),
        )
        for label in range(len(_COMPACT_CLIFFORD_LABELS))
    ]
    # Stops that leave the evaluated layers short of the documented family.
    coverage_stops: list[str] = []

    gens: list[dict[str, object]] = []
    counters = dict.fromkeys(
        (
            "evaluated",
            "exact",
            "logical_ok",
            "unsigned_stab",
            "unsigned_norm",
            "logical_pauli",
            "duplicate",
            "subset_solved",
        ),
        0,
    )
    invalid_reasons: dict[str, int] = {}
    kept_keys: set[bytes] = set()
    # Per candidate (by position): its cycle type and, per plane, the outcome of its layers.
    verdicts: dict[int, dict[str, Any]] = {}
    current_class = [0]
    # (realizing automorphism, layer, logical action) of every kept valid gate, for the closure below.
    kept_gates: list[tuple[_CompactFoldElement, _FoldLayer, np.ndarray]] = []

    def evaluate(
        compact: _CompactFoldElement, layer: _FoldLayer, source: dict[str, object], *, rule: str | None = None
    ) -> bool:
        """Check one layer exactly; keep it when valid with a new logical action.

        `compact` is the automorphism realizing the layer's permutation.
        Returns whether the layer is a valid logical gate.
        """
        remaining_sec()
        perm, frames, diag = layer
        counters["evaluated"] += 1
        analysis, Up, UAct, logical_ops = _layer_analysis(
            engine if engine is not None else ctx,
            perm,
            frames,
            diag,
            include_diagnostics=bool(include_diagnostics),
            keep_invalid=bool(keep_invalid),
        )
        preserved = analysis.get("preserves_unsigned_stabilizers") is True
        valid = analysis.get("exact_for_code_gate_with_logical_pauli") is True
        counters["exact"] += int(valid)
        counters["unsigned_stab"] += int(preserved)
        counters["unsigned_norm"] += int(bool(analysis.get("preserves_unsigned_normalizer", False)))
        if preserved:
            counters["logical_ok"] += int(bool(analysis.get("mapped_logicals_sign_ok", False)))
            counters["logical_pauli"] += int(bool(analysis.get("logical_pauli_correction_possible", False)))
        issue_reasons = _fold_issue_reasons(analysis=analysis)
        for reason in issue_reasons:
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
        fixed = perm == identity_perm
        gated = ~fixed | diag
        gated_frames = set(np.asarray(frames)[gated].tolist())
        css_frames = set(_transport_layer(frame, perm, frames, diag)[1][gated].tolist()) if twisted else set()
        if len(gated_frames) == 1:
            plane = _FOLD_PLANES[gated_frames.pop()]
        elif len(css_frames) == 1:
            plane = "code-" + _FOLD_PLANES[css_frames.pop()]
        else:
            plane = "mixed"
        key = UAct.astype(np.int8, copy=False).tobytes() if valid and UAct is not None else None
        duplicate = key is not None and key in kept_keys
        if source.get("candidate_source") != "class_member":
            _record_verdict(
                verdicts[current_class[0]],
                plane,
                kept=valid and not duplicate,
                duplicate=duplicate,
                reasons=issue_reasons,
            )
        if not valid and not keep_invalid:
            return False
        Up = cast(np.ndarray, Up)
        UAct = cast(np.ndarray, UAct)
        if valid:
            # One gate per logical symplectic action: gates that differ by a
            # logical Pauli are one gate.
            key = cast(bytes, key)
            if key in kept_keys:
                counters["duplicate"] += 1
                return True
            kept_keys.add(key)
            kept_gates.append((compact, layer, UAct))
            logical_after = np.asarray(analysis["logical_phase_residual_after_correction"], dtype=np.int64)
            if engine is not None:
                byproduct = engine.byproduct(logical_after).astype(np.int8)
            else:
                stabilizers = cast(np.ndarray, ctx["S_symp"])
                active_logicals = cast(np.ndarray, ctx.get("active_L_symp", ctx["L_symp"]))
                byproduct = _solve_physical_pauli_correction(
                    np.vstack([stabilizers, active_logicals]),
                    np.concatenate([np.zeros(int(stabilizers.shape[0]), dtype=np.int64), logical_after]),
                )
            if byproduct is not None and byproduct.any():
                # The representative absorbs its logical Pauli byproduct into the
                # physical correction, so its circuit implements logical_ops exactly.
                # The byproduct commutes with every stabilizer and cancels every
                # logical residual.
                Up = Up ^ byproduct
                zero_residual = [0] * len(cast(list[int], analysis["logical_phase_residual_after_correction"]))
                # The identity logical Pauli, written at full width as the residual's own correction is.
                identity_text, identity_paulis, _ops = pauli_row_to_ops(np.zeros(len(zero_residual), dtype=np.int8))
                analysis.update(
                    logical_phase_residual_after_correction=zero_residual,
                    logical_pauli_correction=identity_text,
                    logical_pauli_correction_paulis=identity_paulis,
                    logical_pauli_ops=[],
                    mapped_logicals_sign_ok=True,
                    strict_pauli_correction_exact_for_code_gate=True,
                    pauli_correction_exact_for_code_gate=True,
                )
        logical_pauli_ops = [tuple(op) for op in list(cast(list[object], analysis.get("logical_pauli_ops", [])))]
        candidate_ops = _fold_layer_ops(perm, diag, frames)
        if rule is None:
            if not diag.any() and not fixed.all() and fixed.any():
                rule = "involution_orbits_pair_only"
            elif np.array_equal(diag & fixed, fixed):
                rule = "involution_orbits"
            else:
                rule = "lift_frame"
        corr_txt, pauli_str, pauli_ops = pauli_row_to_ops(Up)
        exact_logical_ops = logical_pauli_ops + list(logical_ops)
        candidate_json = cast(list[object], normalize_json_value(candidate_ops))
        logical_json = cast(list[object], normalize_json_value(logical_ops))
        item: dict[str, object] = {
            "index": len(gens),
            **source,
            "fold_rule": rule,
            "fold_plane": plane,
            "fold_frames": _frames_text(frames, gated),
            "qubit_permutation": [int(x) for x in perm.tolist()],
            "single_qubit_cliffords": [_COMPACT_CLIFFORD_LABELS[int(x)] for x in compact[1].tolist()],
            "swap_pairs": [[int(a), int(b)] for a, b in enumerate(perm.tolist()) if a < b],
            "candidate_ops": candidate_json,
            "candidate_gate_count": len(candidate_ops),
            "candidate_ops_summary": ops_summary_text(candidate_ops),
            "physical_pauli_correction": str(corr_txt),
            "physical_pauli_correction_paulis": str(pauli_str),
            "physical_ops": cast(list[object], normalize_json_value(pauli_ops)) + candidate_json,
            "physical_gate_count": len(pauli_ops) + len(candidate_ops),
            "logical_ops": logical_json,
            "logical_gate_count": len(logical_ops),
            "logical_ops_summary": ops_summary_text(logical_ops),
            "exact_logical_ops": cast(list[object], normalize_json_value(logical_pauli_ops)) + logical_json,
            "exact_logical_gate_count": len(exact_logical_ops),
            "exact_logical_ops_summary": ops_summary_text(exact_logical_ops),
            "issue_reasons": issue_reasons,
            **analysis,
        }
        if include_diagnostics:
            phase_matrix = _fold_phase_matrix(perm, diag)
            item.update(
                {
                    "original_physical_symplectic": binary_block_text(_compact_fold_to_symplectic(compact)),
                    "candidate_phase_matrix": phase_matrix.tolist(),
                    "candidate_symplectic": binary_block_text(_phase_matrix_to_symplectic(phase_matrix, frames)),
                    "logical_symplectic": binary_block_text(UAct),
                }
            )
        gens.append(item)
        return valid

    def layers_of(element: _CompactFoldElement) -> tuple[_CompactFoldElement, list]:
        """The realizing automorphism of a CSS-form automorphism `element` in the code's frame, and its uniform layers.

        The layers are the CSS form's uniform layers carried back, then the
        code's own.
        """
        perm = np.asarray(element[0], dtype=np.int64)
        own_uniform = _uniform_layers(perm)
        if not twisted:
            return element, own_uniform
        css_layers = [_transport_layer(frame_inverse, perm, f, d)[1:] for f, d in own_uniform]
        return _conjugate_compact(element, frame_inverse), [*css_layers, *own_uniform]

    def evaluate_candidate(element: _CompactFoldElement, source: dict[str, object]) -> None:
        """Evaluate the first layers of one involution, then solve for the layers of every realizer.

        The first layers are the uniform planes and every valid lift layer
        of every realizer, with and without its gated fixed points (found by
        `_search_cells` for each coset of `cosets`). Two valid layers with the
        same permutation and pair frames differ by single-qubit gates on
        fixed points, an automorphism that fixes every qubit, so the gate
        groups need one valid layer per pair frame: a pair frame whose first
        layers are all invalid gets one fixed-point subset, solved over GF(2)
        for each fixed-point frame of its layers and of the three uniform
        planes. Then, for every coset, relabeling and fixed-point frame choice
        (the lift frames or one uniform plane), `_search_cells` finds every
        valid choice of two-cycle frames reached by some realizer of the
        coset, and one layer of each new pair frame is evaluated. Each search
        returns at most `_LIFT_PATTERN_LIMIT` choices.
        """
        perm = np.asarray(element[0], dtype=np.int64)
        compact, ordered = layers_of(element)
        fixed = perm == identity_perm
        no_diag = np.zeros((n_qubits,), dtype=bool)
        tried: set[bytes] = set()
        valid_pairs: set[bytes] = set()
        fixed_frames: dict[bytes, list[np.ndarray]] = {}

        def first_layer(frames: np.ndarray, diag: np.ndarray) -> None:
            remaining_sec()
            key = _layer_key(perm, frames, diag)
            if key in tried or not (diag.any() or not fixed.all()):
                return
            tried.add(key)
            pair_key = _layer_key(perm, frames, no_diag)
            fixed_frames.setdefault(pair_key, []).append(np.asarray(frames, dtype=np.int8))
            if evaluate(compact, (perm, frames, diag), source):
                valid_pairs.add(pair_key)

        remaining_sec()
        for frames, diag in ordered:
            first_layer(frames, diag)
        tables = [
            (domains, _lift_family_tables(element, domains, axis_relabelings, frame_inverse if twisted else None))
            for _, domains in cosets.cosets
        ]

        searched: set[str] = set()

        def search(domains: Sequence[np.ndarray], table: tuple, mode: object, every_fixed: bool) -> list:
            """The valid layers of one search, as `(frames, diag)`, each search once."""
            remaining_sec()
            cells, n_pairs = _family_cells(perm, table, domains, cosets, mode)
            signature = repr((every_fixed, [(qubits, [(f, c) for f, _, c in options]) for qubits, options in cells]))
            if signature in searched:
                return []
            searched.add(signature)
            try:
                values, target, _width = residues.system(cells)
            except _SystemTooLargeError:
                coverage_stops.append(_SYSTEM_TOO_LARGE)
                return []
            cells = [
                (qubits, [(f, value, c) for (f, _, c), value in zip(options, row, strict=True)])
                for (qubits, options), row in zip(cells, values, strict=True)
            ]
            choices, truncated = _search_cells(
                cells, n_pairs, max_patterns=_LIFT_PATTERN_LIMIT, every_fixed=every_fixed, target=target
            )
            if truncated:
                coverage_stops.append(
                    f"a fold search over the realizers of an involution has more than {_LIFT_PATTERN_LIMIT} "
                    "valid choices"
                )
            layers = []
            for choice in choices:
                frames = np.zeros((n_qubits,), dtype=np.int8)
                diag = np.zeros((n_qubits,), dtype=bool)
                for (qubits, options), option in zip(cells, choice, strict=True):
                    chosen = options[option][0]
                    if len(qubits) == 2:
                        frames[qubits[0]], frames[qubits[1]] = chosen
                    elif chosen[0] >= 0:
                        frames[qubits[0]], diag[qubits[0]] = chosen[0], True
                layers.append((frames, diag))
            return layers

        # The lift layer of every realizer (relabeling the identity), with and
        # without its gated fixed points; only the valid ones are listed.
        for domains, kind_tables in tables:
            for table in kind_tables:
                if table[3]:
                    for mode in ("lift", "pairs"):
                        for frames, diag in search(domains, table, mode, True):
                            first_layer(frames, diag)
        if fixed.all():
            return

        def fixed_options(frames: np.ndarray) -> list[np.ndarray]:
            options = [np.asarray(frames, dtype=np.int8)]
            for plane in range(3):
                option = np.where(fixed, plane, frames).astype(np.int8)
                if not any(np.array_equal(option, seen) for seen in options):
                    options.append(option)
            return options

        def add(frames: np.ndarray, diag: np.ndarray, rule: str) -> None:
            key = _layer_key(perm, frames, diag)
            if key not in tried:
                tried.add(key)
                counters["subset_solved"] += 1
                evaluate(compact, (perm, frames, diag), source, rule=rule)

        if fixed.any():
            for pair_key, frame_rows in fixed_frames.items():
                remaining_sec()
                if pair_key in valid_pairs:
                    continue
                for option in fixed_options(frame_rows[0]):
                    remaining_sec()
                    try:
                        solved = residues.solve(perm, option)
                    except _SystemTooLargeError:
                        coverage_stops.append(_SYSTEM_TOO_LARGE)
                        continue
                    if solved is not None:
                        add(*solved, "fixed_point_subset")
                        valid_pairs.add(pair_key)
                        break
        for domains, kind_tables in tables:
            for table in kind_tables:
                for mode in ("free", 0, 1, 2):
                    for frames, diag in search(domains, table, mode, False):
                        remaining_sec()
                        pair_key = _layer_key(perm, frames, no_diag)
                        if pair_key not in valid_pairs:
                            valid_pairs.add(pair_key)
                            add(frames, diag, "lift_frame")

    representatives: list[dict[str, object]] = []
    for position, candidate in enumerate(candidates):
        remaining_sec()
        css_compact = cast(_CompactFoldElement, candidate["compact"])
        source = {key: value for key, value in candidate.items() if key != "compact"}
        verdicts[position] = {
            "cycle_type": _cycle_type(css_compact[0]),
            "class_size": None if source.get("class_size") is None else str(source.get("class_size")),
            "candidate_source": source.get("candidate_source"),
            "planes": {},
        }
        current_class[0] = position
        if source.get("candidate_source") == "class_representative":
            size = cast("int | None", source.get("class_size"))
            representatives.append(
                {
                    "qubit_permutation": [int(x) for x in np.asarray(css_compact[0]).tolist()],
                    "class_size": None if size is None else str(size),
                }
            )
        evaluate_candidate(css_compact, source)

    if representatives:
        involution_meta["representatives"] = representatives
    if kernel_record:
        involution_meta["qubit_fixing_subgroup"] = kernel_record
        if kernel_record.get("complete") is False:
            coverage_stops.append(str(kernel_record.get("stop_reason", "")))
    if frame_record.get("complete") is False:
        coverage_stops.append(str(frame_record.get("stop_reason", "")))
    if coverage_stops and involution_meta.get("enabled") is not False:
        involution_meta["complete"] = False
        involution_meta["status"] = "incomplete"
        involution_meta["stop_reason"] = "; ".join(
            reason for reason in [str(involution_meta.get("stop_reason", "")), *coverage_stops] if reason
        )

    chain: LogicalGroup | None = None
    if closure:
        left = remaining_sec()
        logical_group_order, closure_record, chain = _fold_class_closure(
            ctx if engine is None else engine,
            kept_gates,
            conjugators,
            evaluate,
            seconds=None if left is None else left * _FOLD_CLOSURE_SHARE,
        )
    else:
        logical_group_order, closure_record = None, {"complete": False, "skipped": True}
    if engine is not None:
        basis = cast(np.ndarray, ctx["L_symp"])
    else:
        tableau = np.asarray(ctx["T"], dtype=np.int8)
        r_rows = n_qubits - n_logical
        basis = np.vstack([tableau[r_rows:n_qubits], tableau[n_qubits + r_rows :]])
    return {
        "status": "ok",
        "n": n_qubits,
        "k": n_logical,
        "logical_basis": {
            "lx": binary_block_text(basis[:n_logical]),
            "lz": binary_block_text(basis[n_logical:]),
            "aligned_to_input": bool(ctx.get("logical_basis_aligned", False)),
        },
        "generator_count": len(gens),
        "input_generator_count": len(base_compact),
        "skipped_empty_symplectic_blocks": int(skipped_empty_symplectic_blocks),
        "candidate_involution_count": candidate_count,
        "evaluated_variant_count": counters["evaluated"],
        "fixed_point_subset_count": counters["subset_solved"],
        "unique_logical_gate_count": len(kept_keys),
        "duplicate_logical_gate_count": counters["duplicate"],
        "logical_group_order": None if logical_group_order is None else str(logical_group_order),
        "logical_group_order_capped": closure and logical_group_order is None,
        "logical_closure": closure_record,
        "involution_search": involution_meta,
        "code_frame": frame_record,
        "invalid_reason_counts": dict(sorted(invalid_reasons.items())),
        "class_verdicts": _class_verdicts(verdicts),
        "unsigned_stabilizer_ok_count": counters["unsigned_stab"],
        "unsigned_normalizer_ok_count": counters["unsigned_norm"],
        "logical_pauli_correction_possible_count": counters["logical_pauli"],
        "logical_ok_count": counters["logical_ok"],
        "exact_valid_count": counters["exact"],
        "backend_impl": "python-exact-tableau" if engine is None else "sparse-css",
        "generators": gens,
    }, chain


def format_fold_transversal_report(data: dict[str, object]) -> str:
    """Format one fold-transversal payload into a readable text report."""
    lines: list[str] = []
    include_dense_rows = int(str(data.get("n", 0) or 0)) <= 128
    search = data.get("involution_search", {})
    involution_search = dict(search) if isinstance(search, dict) else {}
    lines.append(f"Fold-transversal records: {int(data.get('generator_count', 0))}")
    lines.append(f"Input automorphism generators: {int(data.get('input_generator_count', 0))}")
    lines.append(f"Candidate involutions: {int(data.get('candidate_involution_count', 0))}")
    if involution_search.get("method"):
        lines.append(
            f"Involution search: {involution_search['method']} status={involution_search.get('status', '')} "
            f"classes={involution_search.get('class_count', 0)} "
            f"sylow_classes={involution_search.get('sylow_class_count', 0)} "
            f"group_order={involution_search.get('group_order', '')}"
        )
    if involution_search.get("complete") is not True:
        lines.append("Involution class coverage: incomplete (kept gates remain individually exact-validated)")
    lines.append(f"Evaluated variants: {int(data.get('evaluated_variant_count', 0))}")
    lines.append(f"Distinct logical gates kept: {int(data.get('unique_logical_gate_count', 0))}")
    lines.append(f"Unsigned stabilizer-preserving: {int(data.get('unsigned_stabilizer_ok_count', 0))}")
    lines.append(f"Unsigned normalizer-preserving: {int(data.get('unsigned_normalizer_ok_count', 0))}")
    lines.append(f"Logical-Pauli-correctable: {int(data.get('logical_pauli_correction_possible_count', 0))}")
    lines.append(f"Logical-sign-valid: {int(data.get('logical_ok_count', 0))}")
    lines.append(f"Exact-valid with logical Pauli: {int(data.get('exact_valid_count', 0))}")
    lines.append("####################################################")
    for gen in list(data.get("generators", [])):
        if not isinstance(gen, dict):
            continue
        lines.append(f"Gen {int(gen.get('index', 0))}:")
        lines.append("Candidate Source " + str(gen.get("candidate_source", "generator")))
        if gen.get("class_size") is not None:
            lines.append("Class Size " + str(gen.get("class_size")))
        lines.append("Fold Rule " + str(gen.get("fold_rule", "")))
        lines.append("Fold Plane " + str(gen.get("fold_plane", "z")))
        if gen.get("fold_frames"):
            lines.append("Fold Frames " + str(gen["fold_frames"]))
        lines.append("Involution")
        lines.append("Qubit Permutation " + " ".join(str(int(x)) for x in list(gen.get("qubit_permutation", []))))
        lines.append("Single Qubit Cliffords " + ",".join(str(x) for x in list(gen.get("single_qubit_cliffords", []))))
        lines.append("Fold Candidate")
        lines.append("Swap Pairs " + " ".join(f"({int(a)},{int(b)})" for a, b in list(gen.get("swap_pairs", []))))
        lines.append("Candidate Ops " + str(gen.get("candidate_ops_summary", "identity")))
        lines.append("Candidate Symplectic")
        if include_dense_rows and str(gen.get("candidate_symplectic", "")).strip():
            lines.append(str(gen.get("candidate_symplectic", "")))
        elif str(gen.get("candidate_symplectic", "")).strip():
            lines.append("[dense matrix omitted; reconstruct from Candidate Ops]")
        lines.append("Unsigned Stabilizers Preserved " + str(bool(gen.get("preserves_unsigned_stabilizers", False))))
        if include_dense_rows and bool(gen.get("preserves_unsigned_stabilizers", False)):
            lines.append(
                "Unsigned Stabilizer Rows " + ", ".join(str(x) for x in list(gen.get("unsigned_stabilizer_rows", [])))
            )
        lines.append("Unsigned Normaliser Preserved " + str(bool(gen.get("preserves_unsigned_normalizer", False))))
        lines.append("Physical Correction " + str(gen.get("physical_pauli_correction", "")))
        lines.append("Physical Correction Paulis " + str(gen.get("physical_pauli_correction_paulis", "")))
        lines.append(
            "Stabilizer Phase Residual Before "
            + " ".join(str(int(x)) for x in list(gen.get("stabilizer_phase_residual_before_correction", [])))
        )
        lines.append(
            "Stabilizer Phase Residual After "
            + " ".join(str(int(x)) for x in list(gen.get("stabilizer_phase_residual_after_correction", [])))
        )
        lines.append("Logical Action")
        if include_dense_rows and str(gen.get("logical_symplectic", "")).strip():
            lines.append(str(gen.get("logical_symplectic", "")))
        elif str(gen.get("logical_symplectic", "")).strip():
            lines.append("[dense matrix omitted; reconstruct from Logical Ops]")
        lines.append("Logical Ops " + _bounded_text_preview(gen.get("logical_ops_summary", "identity"), max_chars=4096))
        lines.append("Logical Pauli Correction " + str(gen.get("logical_pauli_correction", "")))
        lines.append("Logical Pauli Correction Paulis " + str(gen.get("logical_pauli_correction_paulis", "")))
        lines.append(
            "Exact Logical Ops "
            + _bounded_text_preview(gen.get("exact_logical_ops_summary", "identity"), max_chars=4096)
        )
        lines.append(
            "Logical Phase Residual Before "
            + " ".join(str(int(x)) for x in list(gen.get("logical_phase_residual_before_correction", [])))
        )
        lines.append(
            "Logical Phase Residual After "
            + " ".join(str(int(x)) for x in list(gen.get("logical_phase_residual_after_correction", [])))
        )
        lines.append(
            "Logical Phase Residual After Logical Correction "
            + " ".join(str(int(x)) for x in list(gen.get("logical_phase_residual_after_logical_correction", [])))
        )
        lines.append("Mapped Stabilizers; sign check " + str(bool(gen.get("mapped_stabilizers_sign_ok", False))))
        lines.append("Mapped Logicals; sign check " + str(bool(gen.get("mapped_logicals_sign_ok", False))))
        lines.append(
            "Logical Pauli Correction Possible " + str(bool(gen.get("logical_pauli_correction_possible", False)))
        )
        lines.append(
            "Strict Exact Pauli-Corrected Code Gate "
            + str(gen.get("strict_pauli_correction_exact_for_code_gate") is True)
        )
        lines.append(
            "Exact Code Gate With Logical Pauli " + str(gen.get("exact_for_code_gate_with_logical_pauli") is True)
        )
        if list(gen.get("issue_reasons", [])):
            lines.append("Issues " + ", ".join(str(x) for x in list(gen.get("issue_reasons", []))))
        lines.append("####################################################")
    return "\n".join(lines).rstrip() + "\n"
