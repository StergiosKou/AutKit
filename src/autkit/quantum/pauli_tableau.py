"""Stabilizer tableaux, signed logical actions and gate circuits.

Native kernels convert tripled QPCM permutations to Clifford actions.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np

from .._defaults import DEFAULT_SEED
from .._linalg.gf2_matmul import gf2_matmul
from .._linalg.gf2_rref import gf2_independent_row_mask, gf2_inverse, gf2_reduce
from .._linalg.packing import ints_to_rows, rows_to_ints
from ..automorphism.binary_code_helpers import _nonnegative_finite_real, _nonnegative_index, _positive_index
from ..automorphism.certification import (
    _finalize_desauto_generators_and_order,
    _mark_cut_generators,
    _subgroup_order_entry_limit,
)
from ..automorphism.graph_automorphism_backends import _perm_group_order_from_generators, graph_constraint_is_canonical
from ..automorphism.leon_compat import parse_order_token_to_int
from ..automorphism.permutation_validation import oriented_block_projection, validate_image_permutation
from ..automorphism.direct_sum import COMPONENT_GROUPS_METHOD
from ..automorphism.result import (
    CLASSICAL_BLOCK_SUBGROUP_SCOPE,
    COMPLETE_DESAUTO_FEED_SCOPES,
    COMPLETE_QUBIT_PERMUTATION_GROUP_SCOPE,
    COMPLETE_TWO_BLOCK_GROUP_SCOPE,
    QUBIT_PERMUTATION_SUBGROUP_SCOPE,
    TWO_BLOCK_SUBGROUP_SCOPE,
)
from ..automorphism.seed_join import join_defining_rows_seed, timeout_seed_guard
from ..automorphism.search_options import (
    _method_params_kwargs,
    _resolve_supplied_rows_method,
    nest_kernel_tuning,
    recommend_qpcm_low_weight_options,
    resolve_block_constraint,
)
from ..automorphism.plan import reject_no_search_options
from ..automorphism.search_pipeline import _find_automorphisms_impl
from ..low_weight.exceptions import RepresentationNotApplicableError
from ..low_weight.symplectic_representation import resolve_lw_search_representation
from ..matrix_io import _resolve_binary_matrix_input, coerce_binary_matrix
from ..runtime.deadline import (
    DeadlineExceeded,
    default_low_weight_timeout,
    own_deadline,
    remaining_sec,
    timeout_payload,
)
from ..runtime.runtime_paths import scratch_dir
from .codeword_store import LoadedCodewordStore, load_low_weight_codewords
from .qpcm_constraints import coerce_permutation_rows

if TYPE_CHECKING:
    from .css_actions import CssActions


def _graph_impl() -> Any:
    """The graph finder's implementation, imported on first use (a Desauto-only call never loads it).

    A module-level `_find_graph_automorphisms_impl` that a test or caller has set takes precedence.
    """
    module_globals = globals()
    if "_find_graph_automorphisms_impl" not in module_globals:
        from .._finder.graph import _find_graph_automorphisms_impl as loaded

        # Whichever binding lands first wins, so a value set while this import ran is not overwritten.
        module_globals.setdefault("_find_graph_automorphisms_impl", loaded)
    return module_globals["_find_graph_automorphisms_impl"]


def __getattr__(name: str) -> Any:
    if name == "_find_graph_automorphisms_impl":
        return _graph_impl()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), "_find_graph_automorphisms_impl"})


def _payload_order_or_lower_bound(payload: dict[str, object]) -> int:
    """Return the canonical order, or its disclosed lower bound when capped."""
    token = payload.get("order")
    if token is None:
        token = payload.get("order_lower_bound", 1)
    return parse_order_token_to_int(token)


def as_binary_matrix(value: object) -> np.ndarray:
    """Return `value` as a strictly validated 2D binary NumPy matrix."""
    source = np.asarray(value)
    if source.ndim == 1 and source.size == 0:
        return np.zeros((0, 0), dtype=np.int8)
    return coerce_binary_matrix(source, allow_1d_row=True)


def binary_block_text(mat: object) -> str:
    """Render a binary matrix in compact `x|z` style when it has even width."""
    arr = as_binary_matrix(mat)
    if arr.size == 0:
        return ""
    rows, width = (int(x) for x in arr.shape)
    chars = arr.astype(np.uint8) + np.uint8(ord("0"))
    if width % 2 == 0:
        bar = np.full((rows, 1), ord("|"), dtype=np.uint8)
        chars = np.concatenate([chars[:, : width // 2], bar, chars[:, width // 2 :]], axis=1)
    lines = np.concatenate([chars, np.full((rows, 1), ord("\n"), dtype=np.uint8)], axis=1)
    return lines.tobytes()[:-1].decode("ascii")


def binary_row_text(row: object) -> str:
    """Render one binary row in compact `x|z` style."""
    arr = (np.asarray(row, dtype=np.int8) & 1).astype(np.int8, copy=False).reshape(1, -1)
    return binary_block_text(arr).strip()


def apply_pauli_operations(row_text: str) -> str:
    """Convert one compact Pauli correction row into an `IXYZ` string."""
    text = str(row_text).strip().replace("|", "")
    if not text:
        return ""
    bits = [int(ch) & 1 for ch in text if ch in "01"]
    if (len(bits) % 2) != 0:
        raise ValueError("Pauli row must have even length")
    n = len(bits) // 2
    out = []
    for x, z in zip(bits[:n], bits[n:], strict=True):
        if x and z:
            out.append("Y")
        elif x:
            out.append("X")
        elif z:
            out.append("Z")
        else:
            out.append("I")
    return "".join(out)


def _inv_range(n: int, selected: Sequence[int]) -> np.ndarray:
    mask = np.ones(int(n), dtype=bool)
    if len(selected):
        mask[np.asarray(selected, dtype=np.int64)] = False
    return np.flatnonzero(mask)


def _independent_row_indices(mat: np.ndarray) -> list[int]:
    """Return a stable list of independent row indices.

    Thin delegate over the canonical greedy GF(2) independent-row selector
    `binary_code_helpers.gf2_independent_row_mask` (bit-packed, first-seen
    order): row `i` is kept iff it is independent of the earlier retained rows.
    """
    arr = as_binary_matrix(mat)
    if arr.shape[0] == 0:
        return []
    return np.flatnonzero(gf2_independent_row_mask(arr)).tolist()


def omega_matrix(n_qubits: int) -> np.ndarray:
    """Return the binary symplectic form in `[X|Z]` convention."""
    n = int(n_qubits)
    out = np.zeros((2 * n, 2 * n), dtype=np.int8)
    idx = np.arange(n)
    out[idx, n + idx] = 1
    out[n + idx, idx] = 1
    return out


def is_symplectic(mat: object) -> bool:
    """Return whether `mat` is binary symplectic in `[X|Z]` convention."""
    arr = as_binary_matrix(mat)
    if arr.shape[0] != arr.shape[1] or (arr.shape[0] % 2) != 0:
        return False
    return _is_symplectic_binary(arr)


def _is_symplectic_binary(arr: np.ndarray) -> bool:
    """Check an already validated square, even-width binary matrix.

    `M^T Omega M = P + P^T` with `P` the product of the transposed X-image
    rows and the Z-image rows, a budgeted GF(2) product.
    """
    n = int(arr.shape[0] // 2)
    pairing = gf2_matmul(arr[:n].T, arr[n:])
    return bool(np.array_equal(pairing ^ pairing.T, _omega_constant(n)))


@functools.lru_cache(maxsize=128)
def _omega_constant(n_qubits: int) -> np.ndarray:
    """Read-only `omega_matrix(n_qubits)`, built once per size."""
    out = omega_matrix(n_qubits)
    out.setflags(write=False)
    return out


def _sym_inverse_validated(arr: np.ndarray) -> np.ndarray:
    """Invert an already certified symplectic matrix by block transposition."""
    n = int(arr.shape[0] // 2)
    inverse = np.empty_like(arr)
    inverse[:n, :n] = arr[n:, n:].T
    inverse[:n, n:] = arr[:n, n:].T
    inverse[n:, :n] = arr[n:, :n].T
    inverse[n:, n:] = arr[:n, :n].T
    return inverse


def pauli_default_phases(rows: object) -> np.ndarray:
    """Return canonical mod-4 phases for binary Pauli rows."""
    arr = as_binary_matrix(rows)
    if (arr.shape[1] % 2) != 0:
        raise ValueError("Pauli rows must have even symplectic width")
    if arr.size == 0:
        return np.zeros((arr.shape[0],), dtype=np.int64)
    n = int(arr.shape[1] // 2)
    return (np.sum(arr[:, :n] * arr[:, n:], axis=1) % 4).astype(np.int64, copy=False)


def _phase_vector(phases: object, *, length: int, name: str) -> np.ndarray:
    """Return a strict length-checked vector of canonical mod-4 phases."""
    raw = np.asarray(phases)
    if raw.shape != (length,):
        raise ValueError(f"{name} shape {raw.shape} != ({length},)")
    if raw.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if raw.dtype.kind not in {"b", "i", "u"}:
        raise TypeError(f"{name} must contain integer phase values")
    if raw.size and (bool(np.min(raw) < 0) or bool(np.max(raw) > 3)):
        raise ValueError(f"{name} must contain only canonical mod-4 values 0, 1, 2, or 3")
    return np.ascontiguousarray(raw, dtype=np.int64)


def tableau_cross_matrix(rows: object) -> np.ndarray:
    """Return the strictly-upper pairwise crossing matrix of Pauli rows.

    Entry `(j, i)` with `j < i` is `rows_j[z] . rows_i[x] (mod 2)`, the phase
    crossing a left-to-right Pauli product accumulates when row `j` precedes row `i`. Feeds
    `batch_tableau_product_phases`.
    """
    arr = as_binary_matrix(rows)
    if (arr.shape[1] % 2) != 0:
        raise ValueError("Pauli rows must have even symplectic width")
    return _tableau_cross_matrix_validated(arr)


def _tableau_cross_matrix_validated(arr: np.ndarray) -> np.ndarray:
    """Build the crossing matrix from an already validated binary tableau."""
    n = int(arr.shape[1] // 2)
    left = arr[:, n:]
    right = arr[:, :n].T
    cross = gf2_matmul(left, right).astype(np.int64) if n >= 96 else (left @ right) & 1
    return np.triu(cross, 1).astype(np.int64, copy=False)


def batch_tableau_product_phases(
    phases: object,
    coords: object,
    cross_upper: object,
) -> np.ndarray:
    """Return the phase of the ascending-index product of the rows selected by each `c`.

    The phase is
    `coords . phases + 2 * sum_i c_i * ((sum_{j<i} c_j cross[j,i]) mod 2)` mod 4,
    where `cross_upper = tableau_cross_matrix(rows)`. The `coords @ cross_upper`
    product is only used mod 2: the wide case is a budgeted GF(2) product.
    """
    sel_bits = as_binary_matrix(coords)
    width = int(sel_bits.shape[1])
    p = _phase_vector(phases, length=width, name="tableau phases")
    cross_raw = np.asarray(cross_upper)
    if cross_raw.shape != (width, width):
        raise ValueError(f"cross_upper shape {cross_raw.shape} != ({width}, {width})")
    cu = coerce_binary_matrix(cross_raw).astype(np.int64, copy=False)
    return _batch_tableau_product_phases_validated(p, sel_bits, cu)


def _batch_tableau_product_phases_validated(
    phases: np.ndarray,
    coords: np.ndarray,
    cross_upper: np.ndarray,
) -> np.ndarray:
    """Vectorized product phases for validated, shape-matched arrays."""
    width = int(coords.shape[1])
    running = gf2_matmul(coords, cross_upper).astype(np.int64) if width >= 96 else (coords @ cross_upper) & 1
    return np.mod(coords @ phases + 2 * np.sum(coords * running, axis=1), 4).astype(np.int64, copy=False)


def pauli_row_to_ops(pauli_row: object) -> tuple[str, str, list[tuple[object, ...]]]:
    """Convert one binary Pauli row into text, Pauli letters, and gate ops."""
    corr_txt = binary_row_text(pauli_row)
    pauli_str = apply_pauli_operations(corr_txt) if corr_txt else ""
    return corr_txt, pauli_str, pauli_row_ops(pauli_row)


def pauli_row_ops(pauli_row: object) -> list[tuple[object, ...]]:
    """The `x`/`y`/`z` operations, in qubit order, of one binary `[X|Z]` Pauli row (entries read mod 2)."""
    row = (np.asarray(pauli_row, dtype=np.int8) & 1).reshape(1, -1)
    if row.shape[1] % 2:
        raise ValueError("Pauli row must have even length")
    n = row.shape[1] // 2
    bits = rows_to_ints(row)[0]
    return _pauli_ops_from_bits(bits & ((1 << n) - 1), bits >> n, n)


def _pauli_comm_validated(a: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Return commutator bits for already-validated, width-matched Pauli rows."""
    n = int(a.size // 2)
    return ((arr[:, :n] @ a[n:] + arr[:, n:] @ a[:n]) & 1).astype(np.int8, copy=False)


def pauli_comm(row: object, rows: np.ndarray) -> np.ndarray:
    """Return commutator bits between one Pauli row and many rows."""
    arr = as_binary_matrix(rows)
    if (arr.shape[1] % 2) != 0:
        raise ValueError("Pauli rows must have even symplectic width")
    raw = np.asarray(row)
    if raw.shape != (arr.shape[1],):
        raise ValueError(f"Pauli row shape {raw.shape} != ({arr.shape[1]},)")
    a = coerce_binary_matrix(raw.reshape(1, -1))[0]
    return _pauli_comm_validated(a, arr)


_CLIFFORD_BLOCK_DATA: dict[tuple[int, int, int, int], tuple[str, tuple[int, int, int]]] = {
    (1, 0, 0, 1): ("I", (0, 0, 0)),
    (0, 1, 1, 0): ("H", (3, 3, 1)),
    (1, 1, 0, 1): ("S", (1, 0, 0)),
    # Phase dots track the exact unitary emitted for each label (HS is the
    # circuit `s; h`, which maps X -> -Y, Y -> -Z, Z -> +X).
    (1, 1, 1, 0): ("HS", (0, 1, 3)),
    (1, 0, 1, 1): ("HSH", (0, 3, 0)),
    (0, 1, 1, 1): ("SH", (3, 0, 1)),
}
_CLIFFORD_LABEL_TO_BLOCK = {label: block for block, (label, _phases) in _CLIFFORD_BLOCK_DATA.items()}
_CLIFFORD_CODE_DATA = {
    8 * block[0] + 4 * block[1] + 2 * block[2] + block[3]: data for block, data in _CLIFFORD_BLOCK_DATA.items()
}
_CLIFFORD_VALID_CODES = np.asarray(sorted(_CLIFFORD_CODE_DATA), dtype=np.int8)
_CLIFFORD_PHASE_LOOKUP = np.zeros((16, 3), dtype=np.int64)
for _code, (_label, _phase_triplet) in _CLIFFORD_CODE_DATA.items():
    _CLIFFORD_PHASE_LOOKUP[_code] = _phase_triplet
_CLIFFORD_PHASE_LOOKUP.flags.writeable = False


def _clifford_block_codes_validated(blocks: np.ndarray) -> np.ndarray:
    """Encode validated-shape binary 2x2 blocks as four-bit integers."""
    return (8 * blocks[:, 0, 0] + 4 * blocks[:, 0, 1] + 2 * blocks[:, 1, 0] + blocks[:, 1, 1]).astype(
        np.int8, copy=False
    )


def _validated_clifford_blocks(blocks: object, *, count: int | None = None) -> np.ndarray:
    raw = np.asarray(blocks)
    expected = None if count is None else (count, 2, 2)
    if raw.ndim != 3 or raw.shape[1:] != (2, 2) or (expected is not None and raw.shape != expected):
        suffix = "(n, 2, 2)" if expected is None else str(expected)
        raise ValueError(f"local Clifford blocks must have shape {suffix}; got {raw.shape}")
    arr = coerce_binary_matrix(raw.reshape(raw.shape[0], 4)).reshape(raw.shape[0], 2, 2)
    codes = _clifford_block_codes_validated(arr)
    invalid = np.flatnonzero(~np.isin(codes, _CLIFFORD_VALID_CODES))
    if invalid.size:
        key = tuple(int(value) for value in arr[int(invalid[0])].reshape(-1))
        raise ValueError(f"invalid single-qubit Clifford block {key}")
    return arr


def _swaps2sym_unchecked(perm: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Construct a local symplectic from validated permutation/block data."""
    n = int(perm.shape[0])
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n, dtype=np.int64)
    arr = np.zeros((2 * n, 2 * n), dtype=np.int8)
    for i in range(n):
        t = int(inv[i])
        arr[np.ix_([i, n + i], [t, n + t])] = blocks[i]
    return arr


def _sym2swaps_structural(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and decompose one binary local-Clifford permutation action."""
    n = int(arr.shape[0] // 2)
    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 2, 2), dtype=np.int8)
    a = arr[:n, :n]
    b = arr[:n, n:]
    c = arr[n:, :n]
    d = arr[n:, n:]
    support = a | b | c | d
    if np.any(np.count_nonzero(support, axis=1) != 1):
        raise ValueError("sym2swaps accepts only local-Clifford permutation matrices")
    if np.any(np.count_nonzero(support, axis=0) != 1):
        raise ValueError("sym2swaps local source mapping is not a permutation")
    outputs = np.arange(n, dtype=np.int64)
    sources = np.argmax(support, axis=1).astype(np.int64, copy=False)
    blocks = np.empty((n, 2, 2), dtype=np.int8)
    blocks[:, 0, 0] = a[outputs, sources]
    blocks[:, 0, 1] = b[outputs, sources]
    blocks[:, 1, 0] = c[outputs, sources]
    blocks[:, 1, 1] = d[outputs, sources]
    codes = _clifford_block_codes_validated(blocks)
    invalid = np.flatnonzero(~np.isin(codes, _CLIFFORD_VALID_CODES))
    if invalid.size:
        key = tuple(int(value) for value in blocks[int(invalid[0])].reshape(-1))
        raise ValueError(f"invalid single-qubit Clifford block {key}")
    perm = np.empty((n,), dtype=np.int64)
    perm[sources] = outputs
    return perm, blocks


def sym2swaps(mat: object) -> tuple[np.ndarray, np.ndarray]:
    """Return `(qubit_permutation, local_2x2_blocks)` for a local-Clifford symplectic."""
    arr = as_binary_matrix(mat)
    if arr.shape[0] != arr.shape[1] or (arr.shape[0] % 2) != 0:
        raise ValueError("sym2swaps expects a square 2n x 2n matrix")
    # A bijection of invertible 2x2 GF(2) blocks is itself a complete
    # symplectic certificate (Sp(2, 2) == GL(2, 2)); avoid a redundant dense
    # global product before the structural decomposition below.
    return _sym2swaps_structural(arr)


def clifford_labels(blocks: object) -> tuple[np.ndarray, list[str]]:
    """Return phase-dot vector and labels for local single-qubit Clifford blocks."""
    arr = _validated_clifford_blocks(blocks)
    return _clifford_labels_validated(arr)


def _clifford_labels_validated(arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Return phase dots and labels for already validated Clifford blocks."""
    codes = _clifford_block_codes_validated(arr)
    phase_triplets = _CLIFFORD_PHASE_LOOKUP[codes]
    p_dot = np.concatenate((phase_triplets[:, 0], phase_triplets[:, 1], phase_triplets[:, 2])).astype(
        np.int64, copy=False
    )
    labels = [_CLIFFORD_CODE_DATA[int(code)][0] for code in codes]
    return p_dot, labels


def blocks_from_clifford_labels(labels: object) -> np.ndarray:
    """Return per-qubit 2x2 blocks for single-qubit Clifford labels.

    Inverse of the labelling in `clifford_labels`: each label maps to its
    binary 2x2 symplectic block, stacked into an `(n, 2, 2)` array.
    """
    label_list = [str(x).strip() for x in cast(Iterable[object], labels)]
    out = np.zeros((len(label_list), 2, 2), dtype=np.int8)
    for i, label in enumerate(label_list):
        if label not in _CLIFFORD_LABEL_TO_BLOCK:
            raise ValueError(f"unknown single-qubit Clifford label {label!r}")
        out[i] = np.asarray(_CLIFFORD_LABEL_TO_BLOCK[label], dtype=np.int8).reshape(2, 2)
    return out


def swaps2sym(perm: object, blocks: object) -> np.ndarray:
    """Build the local-Clifford symplectic from a permutation and 2x2 blocks.

    Inverse of `sym2swaps`: `sym2swaps(swaps2sym(perm, blocks))` returns
    `(perm, blocks)` for any qubit permutation and per-qubit local blocks.
    """
    validated_perm = validate_image_permutation(perm, name="qubit permutation")
    validated_blocks = _validated_clifford_blocks(blocks, count=int(validated_perm.shape[0]))
    return _swaps2sym_unchecked(validated_perm, validated_blocks)


def clifford_phase_gate_name(angle: float, *, controlled: bool) -> str | None:
    """Resolve a phase angle to the equivalent Stim Clifford gate name."""
    period = 2.0 * math.pi
    theta = math.fmod(float(angle), period)
    if theta < 0.0:
        theta += period
    eps = 1e-9
    if abs(theta) < eps or abs(theta - period) < eps:
        return None
    if controlled:
        if abs(theta - math.pi) < eps:
            return "CZ"
        raise ValueError(f"controlled phase angle {float(angle)!r} is not Clifford")
    if abs(theta - math.pi) < eps:
        return "Z"
    if abs(theta - math.pi / 2.0) < eps:
        return "S"
    if abs(theta - 3.0 * math.pi / 2.0) < eps:
        return "S_DAG"
    raise ValueError(f"phase angle {float(angle)!r} is not Clifford")


@overload
def _apply_clifford_ops(
    rows: np.ndarray, ops: Iterable[Sequence[object]], phases: None = None
) -> tuple[None, np.ndarray]: ...
@overload
def _apply_clifford_ops(
    rows: np.ndarray, ops: Iterable[Sequence[object]], phases: np.ndarray
) -> tuple[np.ndarray, np.ndarray]: ...
def _apply_clifford_ops(
    rows: np.ndarray,
    ops: Iterable[Sequence[object]],
    phases: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Apply a Clifford circuit to binary `[X | Z]` Pauli rows, left to right.

    Returns `(phases, rows)`: a moved copy of the rows (same dtype) and,
    when `phases` (mod-4 exponents of `i`) is given, their exact moved
    phases. The gate vocabulary and phase coverage are those of
    `_move_pauli_columns`.
    """
    row_count = int(rows.shape[0])
    columns = rows_to_ints(rows.T)
    phase = None if phases is None else [0, 0]
    phase_moved = _move_pauli_columns(columns, ops, phase)
    out = np.ascontiguousarray(ints_to_rows(columns, row_count).T, dtype=rows.dtype)
    if phases is None or phase is None:
        return None, out
    if not phase_moved:
        return phases.astype(np.int64), out
    low, high = ints_to_rows(phase, row_count).astype(np.int64)
    return np.mod(phases.astype(np.int64) + low + 2 * high, 4), out


def _move_pauli_columns(columns: list[int], ops: Iterable[Sequence[object]], phase: list[int] | None) -> bool:
    """Apply a Clifford circuit, in place, to Pauli rows stored column by column.

    `columns[c]` holds column `c` of `[X | Z]` rows as one integer with
    row `i` in bit `i`, so each gate is a few whole-column XORs. `phase`,
    when given, is `[low, high]`: the bits of each row's mod-4 phase exponent
    of `i`, updated in place. Returns whether any gate changed a phase.

    The vocabulary is H/S/SDG/CZ/CX/SWAP and the Paulis; without phases also
    `u1`/`p`, `cu1`/`cp` (Clifford angles), `sqrt_x`/`sqrt_y` (and
    daggers), `xcx` and `ycy`. With phases the X/Y-plane gates run through
    their exact H/S/Z/CZ expansions and the angle gates are refused. Empty
    operations are skipped.
    """
    n = len(columns) // 2
    moved = False
    for i, raw in enumerate(ops):
        if i and i % 1024 == 0:
            remaining_sec()
        if not raw:
            continue
        op: Sequence[Any] = raw
        gate = str(op[0]).lower()
        # The synthesized gates come first; the rest are rarer.
        if gate == "cx":
            control, target = int(op[1]), int(op[2])
            columns[target] ^= columns[control]
            columns[n + control] ^= columns[n + target]
        elif gate == "cz":
            a, b = int(op[1]), int(op[2])
            if phase is not None:
                phase[1] ^= columns[a] & columns[b]
                moved = True
            columns[n + a] ^= columns[b]
            columns[n + b] ^= columns[a]
        elif gate == "h":
            q = int(op[1])
            if phase is not None:
                phase[1] ^= columns[q] & columns[n + q]
                moved = True
            columns[q], columns[n + q] = columns[n + q], columns[q]
        elif gate == "s" or gate == "sdg":
            q = int(op[1])
            if phase is not None:
                hits = columns[q]
                # Add 1 (S) or 3 (SDG) to the phase of every row with X on `q`.
                phase[1] ^= (phase[0] & hits) if gate == "s" else (hits & ~phase[0])
                phase[0] ^= hits
                moved = True
            columns[n + q] ^= columns[q]
        elif gate == "x" or gate == "y" or gate == "z":
            if phase is not None:
                q = int(op[1])
                if gate == "x":
                    phase[1] ^= columns[n + q]
                elif gate == "z":
                    phase[1] ^= columns[q]
                else:
                    phase[1] ^= columns[q] ^ columns[n + q]
                moved = True
        elif gate == "swap":
            a, b = int(op[1]), int(op[2])
            columns[a], columns[b] = columns[b], columns[a]
            columns[n + a], columns[n + b] = columns[n + b], columns[n + a]
        elif phase is not None:
            if gate not in _PLANE_GATE_EXPANSIONS:
                raise RuntimeError(f"unsupported synthesized Clifford operation {tuple(op)!r}")
            moved = _move_pauli_columns(columns, _plane_gate_expansion(op), phase) or moved
        elif gate in ("u1", "p"):
            # The resolver returns None, "Z", "S" or "S_DAG"; only S/S_DAG change the action.
            if clifford_phase_gate_name(float(op[1]), controlled=False) in {"S", "S_DAG"}:
                q = int(op[2])
                columns[n + q] ^= columns[q]
        elif gate in ("cu1", "cp"):
            # The controlled resolver returns None or "CZ" (and raises otherwise).
            if clifford_phase_gate_name(float(op[1]), controlled=True) == "CZ":
                a, b = int(op[2]), int(op[3])
                columns[n + a] ^= columns[b]
                columns[n + b] ^= columns[a]
        elif gate in ("sqrt_y", "sqrt_y_dag"):
            q = int(op[1])
            columns[q], columns[n + q] = columns[n + q], columns[q]
        elif gate in ("sqrt_x", "sqrt_x_dag"):
            q = int(op[1])
            columns[q] ^= columns[n + q]
        elif gate == "xcx":
            a, b = int(op[1]), int(op[2])
            columns[b] ^= columns[n + a]
            columns[a] ^= columns[n + b]
        elif gate == "ycy":
            a, b = int(op[1]), int(op[2])
            xa, xb, za, zb = columns[a], columns[b], columns[n + a], columns[n + b]
            columns[a] = xa ^ xb ^ zb
            columns[b] = xb ^ xa ^ za
            columns[n + a] = za ^ xb ^ zb
            columns[n + b] = zb ^ xa ^ za
        else:
            raise ValueError(f"unsupported Clifford op for symplectic conversion: {tuple(op)}")
    return moved


def ops_to_symplectic(ops: Iterable[Sequence[object]], *, n_qubits: int) -> np.ndarray:
    """Return the phase-free Clifford action on row vectors in `[X | Z]` order.

    Row `i` is the image of basis Pauli `i`; Pauli signs are recovered
    separately (with Stim or `_apply_clifford_ops` phases).
    """
    width = 2 * int(n_qubits)
    columns = [1 << c for c in range(width)]
    _move_pauli_columns(columns, ops or (), None)
    return np.ascontiguousarray(ints_to_rows(columns, width).T, dtype=np.int8)


def _clifford_circuit_sign_bits(logical_ops: Iterable[Sequence[object]], n_logical: int) -> tuple[int, int]:
    """`_clifford_circuit_signs` as `(low, high)` bit masks over the `2k` basis rows."""
    k = int(n_logical)
    columns = [1 << c for c in range(2 * k)]
    phase = [0, 0]
    _move_pauli_columns(columns, logical_ops, phase)
    low, high = phase
    for q in range(k):
        # Subtract 1 for every Y factor: the Hermitian Pauli is i^(#Y) X^x Z^z.
        y = columns[q] & columns[k + q]
        high ^= y & ~low
        low ^= y
    return low, high


def _clifford_circuit_signs(logical_ops: Sequence[tuple[object, ...]] | None, n_logical: int) -> np.ndarray:
    """Return the sign of each logical basis image under the emitted logical circuit.

    A binary symplectic action fixes a logical Clifford only up to a logical
    Pauli, so the synthesized `logical_ops` carry their own signs. Entry `i`
    is `0` when the circuit maps logical basis row `i` (`X_0..X_{k-1}`, then
    `Z_0..Z_{k-1}`) to `+` the Hermitian Pauli of its image and `2` for `-`,
    i.e. the phase relative to the canonical-positive convention used for
    signed logical actions. An empty circuit is the identity.
    """
    k = int(n_logical)
    if not logical_ops or k == 0:
        return np.zeros((2 * k,), dtype=np.int64)
    low, high = ints_to_rows(_clifford_circuit_sign_bits(logical_ops, k), 2 * k).astype(np.int64)
    return low + 2 * high


def _apply_swap_trans_validated(
    corr: np.ndarray,
    us_mat: np.ndarray,
    tab: np.ndarray,
    source_phases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an action after all public shape/binary/phase checks have run."""
    moved_phases = (source_phases + 2 * _pauli_comm_validated(corr, tab)) % 4

    try:
        perm, blocks = _sym2swaps_structural(us_mat)
    except ValueError:
        if not _is_symplectic_binary(us_mat):
            raise ValueError("Clifford action must be symplectic") from None
        _n, ops = _symplectic_to_clifford_ops_validated(us_mat)
        moved_phases, moved_rows = _apply_clifford_ops(tab, ops, moved_phases)
        return moved_phases, moved_rows

    codes = _clifford_block_codes_validated(blocks)
    phase_triplets = _CLIFFORD_PHASE_LOOKUP[codes]
    n = int(corr.size // 2)
    x = tab[:, :n]
    z = tab[:, n:]
    phase_delta = x @ phase_triplets[:, 0] + z @ phase_triplets[:, 1] + (x ^ z) @ phase_triplets[:, 2]
    moved_phases = (moved_phases + phase_delta) % 4

    inverse_perm = np.empty((n,), dtype=np.int64)
    inverse_perm[perm] = np.arange(n, dtype=np.int64)
    moved_rows = np.empty_like(tab)
    moved_rows[:, inverse_perm] = x * blocks[:, 0, 0] ^ z * blocks[:, 1, 0]
    moved_rows[:, n + inverse_perm] = x * blocks[:, 0, 1] ^ z * blocks[:, 1, 1]
    return moved_phases.astype(np.int64, copy=False), moved_rows


def _logical_action_from_tableau_product(t1inv: np.ndarray, k: int) -> np.ndarray:
    n = int(t1inv.shape[0] // 2)
    kk = int(k)
    r = n - kk
    out = np.zeros((2 * kk, 2 * kk), dtype=np.int8)
    out[:kk, :kk] = t1inv[r:n, r:n]
    out[:kk, kk:] = t1inv[r:n, n + r :]
    out[kk:, :kk] = t1inv[n + r :, r:n]
    out[kk:, kk:] = t1inv[n + r :, n + r :]
    return out


def _pauli_correction_validated(
    us_mat: np.ndarray,
    tab: np.ndarray,
    phase_arr: np.ndarray,
    tableau_inv: np.ndarray,
    k: int,
    tableau_cross: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a correction using a validated tableau context and cached cross."""
    n = int(tab.shape[0] // 2)
    r = n - int(k)
    up = np.zeros((2 * n,), dtype=np.int8)
    p_t1, t1 = _apply_swap_trans_validated(up, us_mat, tab, phase_arr)
    _coords, uact, residuals = _tableau_image_residuals(p_t1, t1, phase_arr, tableau_inv, k, tableau_cross)
    for i in range(t1.shape[0]):
        if n <= i < n + r:
            continue
        if residuals[i] == 2:
            j = i + n if i < n else i - n
            up ^= tab[j]
    return up, uact


def _tableau_image_residuals(
    moved_phases: np.ndarray,
    moved_rows: np.ndarray,
    phases: np.ndarray,
    tableau_inv: np.ndarray,
    k: int,
    tableau_cross: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express the images of a `[S; LX; D; LZ]` tableau in that tableau, with their phases.

    `moved_rows` and `moved_phases` are the tableau rows after a Clifford.
    Returns `(coords, uact, residuals)`: the coordinates of every image in
    the tableau rows, the logical block `uact` of `coords`, and per image
    the mod-4 phase it carries beyond the ordered product of the tableau
    rows it is made of. On the logical rows the residual is measured against
    the Hermitian logical image, so `0` is a positive and `2` a negative
    logical image; on the stabilizer rows `0` means the sign is kept.
    """
    n = int(moved_rows.shape[0] // 2)
    kk = int(k)
    r = n - kk
    coords = gf2_matmul(moved_rows, tableau_inv)
    uact = _logical_action_from_tableau_product(coords, kk)
    p_l = pauli_default_phases(uact)
    p_t1 = moved_phases.copy()
    # The mapped logical is i^tracked * row; the canonical-positive target is
    # i^(prod_phase + y) * row, so subtract the Hermitian default before
    # comparing against the tableau product phase.
    p_t1[r:n] = (p_t1[r:n] - p_l[:kk]) % 4
    p_t1[n + r :] = (p_t1[n + r :] - p_l[kk:]) % 4
    prod_phases = _batch_tableau_product_phases_validated(phases, coords, tableau_cross)
    return coords, uact, np.mod(p_t1 - prod_phases, 4).astype(np.int64, copy=False)


def circuit_logical_action(
    context: dict[str, object], ops: Sequence[Sequence[object]]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact logical action of a physical Clifford circuit on a code, signs included.

    `context` is `_build_exact_tableau_context(stabilizers, logicals)`;
    `ops` is a circuit `_apply_clifford_ops` tracks phases for. Returns
    `(uact, signs)`: the `2k x 2k` logical symplectic action in the
    tableau's logical basis and, per logical basis row, `0` (positive image)
    or `2` (negative image). Returns `None` when the circuit does not map
    every stabilizer to a stabilizer with its sign.
    """
    n, k = int(cast(int, context["n"])), int(cast(int, context["k"]))
    r = n - k
    tab = cast(np.ndarray, context["T"])
    moved_phases, moved_rows = _apply_clifford_ops(tab, ops, cast(np.ndarray, context["pT"]))
    coords, uact, residuals = _tableau_image_residuals(
        moved_phases,
        moved_rows,
        cast(np.ndarray, context["pT"]),
        cast(np.ndarray, context["Tinv"]),
        k,
        cast(np.ndarray, context["T_cross"]),
    )
    if coords[:r, r:].any() or residuals[:r].any():
        return None
    return uact.astype(np.uint8), np.concatenate([residuals[r:n], residuals[n + r :]])


def pauli_correction(
    us: object, tableau: np.ndarray, phases: np.ndarray, tableau_inv: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the Pauli correction `Up` and logical action `UAct` for one transversal symplectic action."""
    tab = as_binary_matrix(tableau)
    if tab.shape[0] != tab.shape[1] or (tab.shape[1] % 2) != 0:
        raise ValueError("tableau must be a square even-width binary matrix")
    us_mat = as_binary_matrix(us)
    if us_mat.shape != (tab.shape[1], tab.shape[1]):
        raise ValueError("Clifford symplectic shape must match the tableau width")
    inverse = as_binary_matrix(tableau_inv)
    if inverse.shape != tab.shape:
        raise ValueError("tableau inverse shape must match the tableau")
    phase_arr = _phase_vector(phases, length=tab.shape[0], name="tableau phases")
    return _pauli_correction_validated(
        us_mat,
        tab,
        phase_arr,
        inverse,
        int(k),
        _tableau_cross_matrix_validated(tab),
    )


def stabilizer_tableau(stabilizers: object) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Build a stabilizer tableau `(n, k, pT, T)` from symplectic rows."""
    return _stabilizer_tableau(stabilizers, commuting=False)


def _stabilizer_tableau(stabilizers: object, *, commuting: bool) -> tuple[int, int, np.ndarray, np.ndarray]:
    """`stabilizer_tableau`; `commuting=True` skips the commutation check of rows already validated."""
    raw = as_binary_matrix(stabilizers)
    if (raw.shape[1] % 2) != 0:
        raise ValueError("stabilizer matrix must have even symplectic width")
    n = int(raw.shape[1] // 2)
    if (
        not commuting
        and raw.shape[0] > 1
        and (gf2_matmul(raw[:, :n], raw[:, n:].T) ^ gf2_matmul(raw[:, n:], raw[:, :n].T)).any()
    ):
        raise ValueError("stabilizer rows must commute pairwise under the symplectic inner product")
    idx = _independent_row_indices(raw)
    s_rows = raw[idx] if idx else np.zeros((0, raw.shape[1]), dtype=np.int8)
    h, x_ops, r_cols = gf2_reduce(s_rows, columns=n, transform=np.eye(s_rows.shape[0], dtype=np.int8))
    r_cols_arr = np.asarray(r_cols, dtype=np.int64)
    z_cols = [int(n + i) for i in _inv_range(n, r_cols_arr.tolist())]
    h, ops, s_cols_abs = gf2_reduce(h, columns=z_cols, start_row=len(r_cols), transform=x_ops)
    assert ops is not None
    transform: np.ndarray = ops
    s_cols_arr = np.asarray([int(c - n) for c in s_cols_abs], dtype=np.int64)
    r = int(len(r_cols_arr))
    s = int(len(s_cols_arr))
    k = int(n - r - s)
    k_cols = _inv_range(n, np.concatenate([r_cols_arr, s_cols_arr]))

    tableau = np.zeros((2 * n, 2 * n), dtype=np.int8)
    tableau[: r + s] = h[: r + s]
    if k > 0:
        ark = h[:r, k_cols]
        crk = h[:r, k_cols + n]
        esk = h[r : r + s, k_cols + n]
        tableau[n - k : n, s_cols_arr] = esk.T
        tableau[n - k : n, r_cols_arr + n] = crk.T
        tableau[2 * n - k : 2 * n, r_cols_arr + n] = ark.T
        k_idx = np.arange(k)
        tableau[n - k + k_idx, k_cols] = 1
        tableau[2 * n - k + k_idx, k_cols + n] = 1
    if r > 0:
        tableau[n + np.arange(r), r_cols_arr + n] = 1
    if s > 0:
        tableau[n + r + np.arange(s), s_cols_arr] = 1

    phases = pauli_default_phases(tableau)
    source_phases = pauli_default_phases(s_rows)
    m = int(s_rows.shape[0])
    if m:
        cross = tableau_cross_matrix(s_rows)
        phases[:m] = batch_tableau_product_phases(source_phases, transform[:m], cross)
    return n, k, phases.astype(np.int64, copy=False), tableau


def _build_exact_tableau_context(S_symp: object, L_symp: object) -> dict[str, object]:
    """Build and cache the exact tableau data shared by gate workflows."""
    stabilizers = as_binary_matrix(S_symp)
    logicals = as_binary_matrix(L_symp)
    if stabilizers.shape[1] != logicals.shape[1]:
        raise ValueError(f"S_symp/L_symp width mismatch: {stabilizers.shape[1]} vs {logicals.shape[1]}")
    if (stabilizers.shape[1] % 2) != 0:
        raise ValueError(f"expected an even symplectic width, got {stabilizers.shape[1]}")
    if (logicals.shape[0] % 2) != 0:
        raise ValueError("logical rows must contain paired LX/LZ blocks")
    input_k = int(logicals.shape[0] // 2)
    n_qubits, n_logical, _canonical_phases, canonical_tableau = stabilizer_tableau(stabilizers)
    if input_k != int(n_logical):
        raise ValueError(f"logical row count mismatch: expected {2 * int(n_logical)}, got {logicals.shape[0]}")
    # Align canonically paired logical rows to retain their exact phases.
    # Other valid pairings keep the canonical tableau and record unaligned rows.
    try:
        _aligned_n, _aligned_k, phases, tableau = align_tableau(
            stabilizers,
            logicals[:input_k],
            logicals[input_k:],
            precomputed=(n_qubits, n_logical, canonical_tableau),
        )
        logical_basis_aligned = True
    except ValueError as exc:
        if "commute with the stabilizers" in str(exc):
            raise
        phases, tableau = _canonical_phases, canonical_tableau
        logical_basis_aligned = False
    tab = np.asarray(tableau, dtype=np.int8)
    p_tab = np.asarray(phases, dtype=np.int64)
    p_logicals = pauli_default_phases(logicals)
    if logical_basis_aligned:
        active_logicals = logicals
        active_p_logicals = p_logicals
    else:
        r_rows = int(n_qubits - n_logical)
        active_logicals = np.vstack([tab[r_rows : int(n_qubits)], tab[int(n_qubits) + r_rows :]]).astype(
            np.int8, copy=False
        )
        active_p_logicals = np.concatenate([p_tab[r_rows : int(n_qubits)], p_tab[int(n_qubits) + r_rows :]])
    return {
        "logical_basis_aligned": bool(logical_basis_aligned),
        "n": int(n_qubits),
        "k": int(n_logical),
        "S_symp": stabilizers,
        "L_symp": logicals,
        "active_L_symp": active_logicals,
        "T": tab,
        "pT": p_tab,
        "Tinv": _sym_inverse_validated(tab),
        "T_cross": _tableau_cross_matrix_validated(tab),
        "pS": pauli_default_phases(stabilizers),
        "pL": p_logicals,
        "active_pL": active_p_logicals,
        "pL_zero": np.zeros((2 * int(n_logical),), dtype=np.int64),
    }


def logical_paulis(stabilizers: object) -> tuple[np.ndarray, np.ndarray]:
    """Derive canonical logical `X` and `Z` rows from stabilizer rows."""
    return _logical_paulis(stabilizers, commuting=False)


def _logical_paulis(stabilizers: object, *, commuting: bool) -> tuple[np.ndarray, np.ndarray]:
    """`logical_paulis`; `commuting=True` skips the commutation check of rows already validated."""
    n, k, _, tableau = _stabilizer_tableau(stabilizers, commuting=commuting)
    r = int(n - k)
    return tableau[r:n].copy(), tableau[n + r :].copy()


def align_tableau(
    stabilizers: object,
    lx: object,
    lz: object,
    *,
    precomputed: tuple[int, int, np.ndarray] | None = None,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Build a tableau aligned to caller-provided logical `LX/LZ` rows.

    `precomputed` optionally supplies `(n, k, tableau)` from an already-computed
    `stabilizer_tableau(stabilizers)` so the alignment does not recompute it.
    The stabilizer tableau depends only on the independent stabilizer rows, so a
    caller that has already built it (e.g. `_automorphism_actions_tableau_context`) can
    pass it here for identical output with half the tableau builds.
    """
    s_rows = as_binary_matrix(stabilizers)
    if s_rows.shape[0] > 0:
        s_rows = s_rows[_independent_row_indices(s_rows)]
    lx_rows = as_binary_matrix(lx)
    lz_rows = as_binary_matrix(lz)
    r = int(s_rows.shape[0])
    if precomputed is None:
        n, k, _, t2 = stabilizer_tableau(s_rows)
    else:
        n, k, t2 = int(precomputed[0]), int(precomputed[1]), as_binary_matrix(precomputed[2])
    if lx_rows.shape[0] != k or lz_rows.shape[0] != k:
        raise ValueError(f"logical row count mismatch for tableau alignment: expected k={k}")

    def form(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Symplectic products <a_i, b_j>."""
        return (gf2_matmul(a[:, :n], b[:, n:].T) ^ gf2_matmul(a[:, n:], b[:, :n].T)).astype(np.int8, copy=False)

    logical = np.vstack([lx_rows, lz_rows])
    pairing = np.block(
        [[np.zeros((k, k), np.int8), np.eye(k, dtype=np.int8)], [np.eye(k, dtype=np.int8), np.zeros((k, k), np.int8)]]
    )
    if form(s_rows, logical).any():
        raise ValueError("logical rows must commute with the stabilizers")
    if not np.array_equal(form(logical, logical), pairing):
        raise ValueError("logical rows must form symplectic LX/LZ pairs")
    # Destabilizers dual to these stabilizer rows (from the canonical tableau,
    # whose destabilizers pair with its own stabilizer basis of the same span).
    d = gf2_matmul(gf2_inverse(form(s_rows, t2[n : n + r]).T), t2[n : n + r]) if r else t2[n:n]
    # Remove their components along the supplied logicals, then restore
    # isotropy with stabilizer terms: [S; LX; D; LZ] is then a symplectic basis.
    d = d ^ gf2_matmul(form(d, lz_rows), lx_rows) ^ gf2_matmul(form(d, lx_rows), lz_rows)
    d = d ^ gf2_matmul(np.triu(form(d, d), 1), s_rows)
    tableau = np.vstack([s_rows, lx_rows, d, lz_rows]).astype(np.int8, copy=False)
    return n, k, pauli_default_phases(tableau), tableau


def _automorphism_actions_tableau_context(
    stabilizers: object,
    logicals: object,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Return `(logical_rows, k, phases, tableau)` for native AutList2Sym."""
    s_rows = as_binary_matrix(stabilizers)
    l_rows = as_binary_matrix(logicals)
    n, k, phases, tableau = stabilizer_tableau(s_rows)
    r = int(n - k)
    canonical_logicals = np.vstack([tableau[r:n], tableau[n + r :]]).astype(np.int8, copy=False)
    if l_rows.shape[0] == 0:
        return canonical_logicals, int(k), phases, tableau
    if l_rows.shape[1] != s_rows.shape[1]:
        raise ValueError("logical rows must match stabilizer width")
    if l_rows.shape == canonical_logicals.shape and np.array_equal(l_rows, canonical_logicals):
        return l_rows, int(k), phases, tableau
    if (l_rows.shape[0] % 2) != 0:
        raise ValueError("logical rows must contain paired LX/LZ blocks")
    input_k = int(l_rows.shape[0] // 2)
    lx_rows = l_rows[:input_k]
    lz_rows = l_rows[input_k:]
    _n_aligned, k_aligned, aligned_phases, aligned_tableau = align_tableau(
        s_rows, lx_rows, lz_rows, precomputed=(n, k, tableau)
    )
    return l_rows, int(k_aligned), aligned_phases, aligned_tableau


def aut_encode_qpcm(symplectic_rows: object) -> np.ndarray:
    """Encode `[X|Z]` rows as QPCM `[X|Z|X+Z]` rows."""
    from ..low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

    rows = as_binary_matrix(symplectic_rows)
    if (rows.shape[1] % 2) != 0:
        raise ValueError("QPCM encoding expects `[X|Z]` rows")
    return lift_symplectic_rows_to_tripled(rows)


_QPCM_SEARCH_ENCODINGS = ("qpcm", "two_block", "qubit_permutation", "classical_block_permutation")
# The [X|Z] encodings: their exact search runs on the stabilizer rows themselves, with this graph constraint.
_TWO_BLOCK_GRAPH_CONSTRAINTS = {"two_block": "ii_pair_edges", "qubit_permutation": "ii_oriented_pair_edges"}


def _normalize_qpcm_search_encoding(value: object) -> str:
    """Return the automorphism search-encoding selector (exact spelling)."""
    if isinstance(value, str) and value in _QPCM_SEARCH_ENCODINGS:
        return value
    raise ValueError(f"unknown search_encoding {value!r}; choose one of: {', '.join(_QPCM_SEARCH_ENCODINGS)}")


def _graph_invariant_rows_span(payload: Mapping[str, object]) -> bool:
    """Whether a graph result's invariant rows span the code: the supplied rows when given, else the support rows."""
    key = "graph_supplied_rows_span_input_rank"
    return payload.get(key if key in payload else "graph_support_generated_spans_input_rank") is True


_RESTRICTED_ENCODING_SCOPES = {
    "two_block": ("two_block_group_complete", COMPLETE_TWO_BLOCK_GROUP_SCOPE, TWO_BLOCK_SUBGROUP_SCOPE),
    "qubit_permutation": (
        "qubit_permutation_group_complete",
        COMPLETE_QUBIT_PERMUTATION_GROUP_SCOPE,
        QUBIT_PERMUTATION_SUBGROUP_SCOPE,
    ),
}
"""Per `[X|Z]` encoding: its completeness key, and its scopes when complete and when not."""


def _scope_restricted_payload(payload: dict[str, object], encoding: str) -> dict[str, object]:
    """Scope a two-block or qubit-permutation result as a subgroup of the local-Clifford code group.

    The two-block group acts on the `[X|Z]` columns; the qubit-permutation group
    is that of the qubit permutations `p` whose `p ⊕ p` preserves the `[X|Z]`
    rowspace.

    Args:
        payload: Result to update in place.
        encoding: `"two_block"` or `"qubit_permutation"`.

    Returns:
        The payload with the local-Clifford certification cleared. The original
        completeness flag (whether the search proved the group whole) is
        retained as `two_block_group_complete` or
        `qubit_permutation_group_complete`, and a complete group takes the scope
        `complete-two-block-group` or `complete-qubit-permutation-group`.
    """
    complete_key, complete_scope, subgroup_scope = _RESTRICTED_ENCODING_SCOPES[encoding]
    complete = payload.get("complete_code_automorphism_result") is True
    payload[complete_key] = complete
    payload.update(
        search_encoding=encoding,
        complete_code_automorphism_result=False,
        full_code_automorphism_certified=False,
        result_scope=complete_scope if complete else subgroup_scope,
    )
    return payload


def _classical_block_search_matrix(symplectic_rows: object) -> tuple[np.ndarray, str, int]:
    """Return `(block, 'x'|'z', n)` for a single-sided `[X|0]` / `[0|Z]` search input."""
    rows = as_binary_matrix(symplectic_rows)
    if (rows.shape[1] % 2) != 0:
        raise ValueError("classical block search expects `[X|Z]` rows")
    n = int(rows.shape[1] // 2)
    x_half = rows[:, :n]
    z_half = rows[:, n:]
    if bool(np.any(x_half)) and bool(np.any(z_half)):
        raise ValueError(
            "classical_block_permutation search requires a single-sided `[X|0]` or `[0|Z]` "
            "search matrix; both halves are nonzero"
        )
    if bool(np.any(z_half)):
        return z_half.astype(np.int8, copy=False), "z", n
    return x_half.astype(np.int8, copy=False), "x", n


def _lift_classical_block_perms(perms: object, n: int) -> np.ndarray:
    """Lift degree-`n` qubit permutations to tripled-QPCM degree `3*n` (`p ⊕ p ⊕ p`)."""
    base = np.asarray(perms, dtype=object)
    if base.size == 0:
        return np.zeros((0, 3 * int(n)), dtype=np.int64)
    base = coerce_permutation_rows(base, int(n))
    return np.hstack([base, base + int(n), base + 2 * int(n)]).astype(np.int64, copy=False)


def automorphism_low_weight_feed_report(search_payload: dict[str, object]) -> dict[str, object]:
    """Summarize whether the invariant feed behind one exact search saturated.

    The report keeps the Desauto field names; a Traces or nauty payload fills
    them from its graph evidence. An exact backend returns the stabilizer of
    the invariant rows it was given.
    That equals the full code automorphism group only when those rows are
    permutation-invariant (complete retained weight classes). Stability and
    stop reasons disclose how a heuristic search ended, but do not prove class
    completion. A feed without an affirmative completion certificate can
    retain partial classes that a true automorphism maps outside the set,
    silently pruning the group. Orders from such feeds are lower bounds.
    Affirmative proof requires complete rows that span the input rank, use the
    Hamming metric, and carry an accepted completed-class/analytic scope (or
    equivalent exact-store provenance with no contrary current verdict).
    """
    from ..automorphism.result_normalization import certificate_scope, invariant_rows_scope

    payload = dict(search_payload or {})
    graph = "graph_support_proves_full_code_automorphism_result" in payload
    # The graph lanes report their codeword stage in the nested `low_weight` summary.
    nested = payload.get("low_weight")
    feed: dict[str, Any] = nested if graph and isinstance(nested, dict) else payload
    stable_batches = int(cast(int, feed.get("low_weight_stable_batches", 0) or 0))
    stop_reason = str(feed.get("low_weight_stop_reason", "") or "").strip().lower().replace("_", "-")
    if graph:
        scope = str(invariant_rows_scope(payload) or feed.get("desauto_invariant_rows_scope") or "")
        rows_complete = payload.get("graph_invariant_rows_complete") is True
        rows_span = _graph_invariant_rows_span(payload)
        invariant_metric = str(payload.get("invariant_metric", "") or "")
        feed_complete = payload.get("graph_support_proves_full_code_automorphism_result") is True
    else:
        scope = str(payload.get("desauto_invariant_rows_scope", "") or "")
        rows_complete = payload.get("desauto_invariant_rows_complete") is True
        rows_span = payload.get("desauto_invariant_rows_span_input_rank") is True
        invariant_metric = str(payload.get("desauto_invariant_metric", "") or "")
        feed_complete = bool(
            rows_complete and rows_span and invariant_metric == "hamming" and scope in COMPLETE_DESAUTO_FEED_SCOPES
        )
    # A store-fed run performs no fresh search, so its own stability counters
    # are zero. Preserve generating-run counters for disclosure, but accept
    # store provenance as proof only when it carries an exact-completion
    # certificate and the current payload has no explicit contrary verdict.
    store_saturated = False
    provenance = payload.get("codeword_input_provenance")
    if isinstance(provenance, dict):
        prov_stable = int(provenance.get("low_weight_stable_batches", 0) or 0)
        prov_stop = str(provenance.get("low_weight_stop_reason", "") or "").strip().lower().replace("_", "-")
        prov_complete = bool(
            provenance.get("desauto_invariant_rows_complete") is True
            and provenance.get("desauto_invariant_rows_span_input_rank") is True
            and str(provenance.get("desauto_invariant_metric", "") or "") == "hamming"
            and str(provenance.get("desauto_invariant_rows_scope", "") or "") in COMPLETE_DESAUTO_FEED_SCOPES
        )
        current_verdict_present = any(
            key in payload
            for key in (
                "desauto_invariant_rows_complete",
                "desauto_invariant_rows_scope",
                "desauto_invariant_metric",
                "desauto_invariant_rows_span_input_rank",
            )
        )
        store_saturated = bool(prov_complete and not current_verdict_present)
        if store_saturated and stable_batches <= 0:
            stable_batches = prov_stable
            if not stop_reason:
                stop_reason = prov_stop
    feed_reasons: list[str] = []
    if not feed_complete and not store_saturated:
        feed_reasons.append("completion-proof-missing")
        if stable_batches <= 0:
            feed_reasons.append("low_weight_stable_batches=0")
        if stop_reason:
            feed_reasons.append(f"low_weight_stop_reason={stop_reason}")
        else:
            feed_reasons.append("low_weight_stop_reason=missing")
    order_reasons = list(feed_reasons)
    if payload.get("order_schreier_sims_capped") is True:
        order_reasons.append("native-generators-order-capped")
    elif payload.get("order_lower_bound_only") is True:
        order_reasons.append("backend-order-lower-bound-only")
    if payload.get("order") is None and payload.get("order_lower_bound") is not None:
        order_reasons.append("canonical-order-unavailable")
    if payload.get("complete_code_automorphism_result") is False and not feed_reasons:
        order_reasons.append("full-code-certificate-missing")
    if graph:
        output_rows = int(feed.get("rows_v", 0) or 0)
        classes_found = sorted(int(w) for w, count in dict(feed.get("weight_counts") or {}).items() if int(count) > 0)
    else:
        output_rows = int(payload.get("low_weight_output_rows", 0) or 0)
        classes_found = [int(x) for x in list(payload.get("weight_classes_found", []) or [])]
    return {
        "low_weight_method": str(payload.get("low_weight_method", "") or ""),
        "low_weight_output_rows": output_rows,
        "low_weight_stable_batches": int(stable_batches),
        "low_weight_stop_reason": stop_reason,
        "retained_weight_classes": [int(x) for x in list(feed.get("retained_weight_classes", []) or [])],
        "weight_classes_found": classes_found,
        "desauto_invariant_rows_complete": bool(rows_complete),
        "desauto_invariant_rows_span_input_rank": bool(rows_span),
        "desauto_invariant_metric": invariant_metric,
        "desauto_invariant_rows_scope": scope,
        "desauto_result_scope": certificate_scope(payload),
        "complete_code_automorphism_result": payload.get("complete_code_automorphism_result") is True,
        "feed_saturated": not feed_reasons,
        "feed_saturated_via_store_provenance": bool(store_saturated and not feed_complete),
        "aut_order_lower_bound_only": bool(order_reasons),
        "unsaturated_reasons": feed_reasons,
        "aut_order_lower_bound_reasons": order_reasons,
    }


def _aut_e_mats_qpcm(n_qubits: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(n_qubits)
    e = np.zeros((3 * n, 3 * n), dtype=np.int8)
    einv = np.zeros((3 * n, 3 * n), dtype=np.int8)
    if n > 0:
        idx = np.arange(n)
        for r, c in ((0, 0), (0, 2), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
            e[r * n + idx, c * n + idx] = 1
        for r, c in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
            einv[r * n + idx, c * n + idx] = 1
    return e, einv


def _qpcm_low_weight_budget(
    qpcm: np.ndarray,
    *,
    trials: int | None,
    stab_trials: int | None,
    stab_target: int | None,
    max_exhaustive_rows: int | None,
    max_vectors: int | None,
    low_weight_method: str | None,
) -> dict[str, object]:
    budget = recommend_qpcm_low_weight_options(qpcm)
    for name, value in (
        ("trials", trials),
        ("stab_trials", stab_trials),
        ("stab_target", stab_target),
        ("max_exhaustive_rows", max_exhaustive_rows),
        ("max_vectors", max_vectors),
    ):
        if value is not None:
            budget[name] = _nonnegative_index(value, name=name)
    if int(cast(int, budget["stab_target"])) > 0 and int(cast(int, budget["stab_trials"])) == 0:
        raise ValueError("stab_trials must be positive when stab_target > 0")
    if low_weight_method is not None:
        budget["low_weight_method"] = low_weight_method
    return budget


_QPCM_SEARCH_BUDGET_KEYS = (
    "max_exhaustive_rows",
    "max_vectors",
    "trials",
    "stab_trials",
    "stab_target",
    "low_weight_timeout_sec",
    "adaptive_weight_trials",
    "heuristic_merge_reserve",
)


def _supplied_qpcm_rows(
    qpcm: np.ndarray, vectors: object | None, store_in: str | None, *, lift: bool = True
) -> dict[str, object]:
    """Return the engine keyword that carries supplied rows in `qpcm` columns.

    Rows may already have the search matrix's columns, or, with `lift`, be
    `2n`-column `[X|Z]` rows that are lifted with `aut_encode_qpcm`
    (an empty feed lifts by its column count). A store whose rows already have
    the search columns, or lifted ones, is passed as a loaded store, so the
    engine keeps and re-verifies the store's completeness evidence.
    `vectors` and `store_in` are alternative sources.
    """
    has_store = store_in is not None and str(store_in).strip() != ""
    if vectors is not None and has_store:
        raise ValueError("vectors and store_in are alternative row sources; pass one of them")
    if vectors is None and not has_store:
        return {}
    cols = int(qpcm.shape[1])
    if vectors is not None:
        rows = as_binary_matrix(vectors)
        meta: dict[str, object] | None = None
    else:
        meta, rows = load_low_weight_codewords(str(store_in))
        rows = as_binary_matrix(rows)
    if int(rows.shape[1]) != cols:
        if not (lift and int(rows.shape[1]) * 3 == cols * 2):
            expected = f"{cols * 2 // 3} ([X|Z]) or {cols} (tripled)" if lift else str(cols)
            raise ValueError(f"supplied rows must have {expected} columns; got {rows.shape[1]}")
        rows = np.asarray(aut_encode_qpcm(rows), dtype=np.int8).reshape(rows.shape[0], cols)
        if meta is not None:
            # The lifted rows are the tripled layout; the store's evidence comes
            # along and the finalizer re-verifies it on these rows.
            meta = {**meta, "tb": 3, "lifted_from_symplectic_store": True}
    if meta is None:
        return {"vectors": rows}
    return {"store_in": LoadedCodewordStore(str(store_in), meta, rows)}


def _coerce_qpcm_generators_from_graph_payload(
    graph_payload: dict[str, object],
    *,
    method: str,
    qpcm_cols: int,
) -> tuple[np.ndarray, int, dict[str, object]]:
    if str(graph_payload.get("status", "ok")).lower() not in {"", "ok"}:
        raise RuntimeError(f"{method} graph automorphism failed: {graph_payload}")
    analytic = bool(
        graph_payload.get("backend") == "analytic" and graph_payload.get("analytic_group_proof_validated") is True
    )
    order = parse_order_token_to_int(graph_payload.get("order", 1))
    raw_generators = graph_payload.get("generators", [])
    if not isinstance(raw_generators, Sequence) or isinstance(raw_generators, (str, bytes)):
        raise RuntimeError(f"{method} graph automorphism returned malformed generators")
    qpcm_gens: list[list[int]] = []
    if (
        graph_payload.get("validated_result") is True
        and graph_payload.get("code_generators_validated") is True
        and isinstance(raw_generators, list)
    ):
        qpcm_gens = [[int(x) for x in row[: int(qpcm_cols)]] for row in raw_generators]
    else:
        for idx, raw_gen in enumerate(raw_generators):
            raw = np.asarray(raw_gen, dtype=object)
            if raw.ndim != 1 or raw.size < int(qpcm_cols):
                raise RuntimeError(
                    f"{method} graph generator {idx} has degree {raw.size}, expected at least {int(qpcm_cols)}"
                )
            try:
                # Whole-graph rows were validated where the graph backend returned
                # them; the QPCM-column prefix must itself be a permutation.
                perm = validate_image_permutation(
                    raw[: int(qpcm_cols)],
                    int(qpcm_cols),
                    name=f"{method} projected QPCM permutation generator {idx}",
                )
            except (TypeError, ValueError) as ex:
                raise RuntimeError(str(ex)) from ex
            qpcm_gens.append(perm.tolist())
    capture_incomplete = (
        bool(graph_payload.get("variable_order_validation_incomplete", False))
        or bool(graph_payload.get("generators_possibly_truncated", False))
        or (
            analytic
            and (
                graph_payload.get("generator_capture_complete") is False
                or graph_payload.get("generators_truncated") is True
            )
        )
    )
    if order != 1 and not qpcm_gens and not capture_incomplete:
        raise RuntimeError(f"{method} returned automorphism order {order} but no generators")

    payload = dict(graph_payload)
    backend_method = graph_payload.get("method", method) if analytic else method
    payload.update(
        {
            "status": "ok",
            "method": backend_method,
            "backend_method": backend_method,
            "order": int(order),
            "generators": qpcm_gens,
        }
    )
    if analytic:
        payload["requested_method"] = method
    return np.asarray(qpcm_gens, dtype=np.int64).reshape(len(qpcm_gens), int(qpcm_cols)), int(order), payload


def _annotate_qpcm_graph_certificate(
    payload: dict[str, object],
    *,
    generators: np.ndarray,
    order: int,
    qpcm_cols: int,
    graph_constraint_group: str,
    tb: int = 3,
) -> int:
    """Reuse exact graph validation, or scope an incomplete captured subgroup.

    `tb` is the block layout of the searched matrix: 3 for the tripled QPCM,
    2 for the two-block `[X|Z]` rows (`[I|I]` identity validation).
    """
    validation_obj = payload.get("variable_order_validation")
    validation = dict(validation_obj) if isinstance(validation_obj, dict) else {}
    returned = [[int(value) for value in row] for row in generators.tolist()]
    returned_count = len(returned)

    def matches_order(value: object, expected: int) -> bool:
        try:
            return parse_order_token_to_int(value) == int(expected)
        except (TypeError, ValueError):
            return False

    def matches_count(value: object, expected: int) -> bool:
        return type(value) is int and value == expected

    resolved_constraint_group = str(
        payload.get("graph_constraint_group") or payload.get("constraint_group") or graph_constraint_group
    )
    oriented = resolved_constraint_group == "ii_oriented_pair_edges"
    analytic = bool(
        payload.get("backend") == "analytic"
        and payload.get("analytic_group_proof_validated") is True
        and payload.get("method") == ("analytic-block-symmetric" if oriented else "analytic-block-wreath")
        and payload.get("rows_basis") == 0
        and payload.get("tb") == tb
        and matches_order(payload.get("order"), int(order))
    )
    capture_complete = bool(
        payload.get("variable_order_validation_incomplete") is False
        and payload.get("generators_possibly_truncated") is False
        and ("generator_capture_complete" not in validation or validation.get("generator_capture_complete") is True)
    )
    if analytic:
        capture_complete = bool(
            payload.get("generator_capture_complete") is True
            and payload.get("generators_truncated") is False
            and matches_count(payload.get("generator_count_canonical"), returned_count)
        )
    for owner, key in (
        (payload, "generator_count_parsed"),
        (validation, "generator_count"),
    ):
        if key in owner and not matches_count(owner[key], returned_count):
            capture_complete = False
    if int(order) != 1 and returned_count == 0:
        capture_complete = False

    exact_validation = bool(
        capture_complete
        and validation.get("method") == "block-stabilizer"
        and validation.get("exact") is True
        and validation.get("tb") == tb
        and validation.get("identity_matrix") == ("[I|I|I]" if tb == 3 else "[I|I]")
        and matches_order(validation.get("order"), int(order))
        and matches_count(validation.get("generator_count"), returned_count)
    )

    block_applied = resolved_constraint_group in (
        {"iii_triplet_edges", "iii_wreath"} if tb == 3 else {"ii_pair_edges", "ii_oriented_pair_edges"}
    )
    if oriented and block_applied:
        # The oriented colours keep each qubit's X and Z columns in their layers: every generator is p (+) p.
        block_applied = all(oriented_block_projection(g, n=int(qpcm_cols) // 2, tb=2) is not None for g in generators)
    analytic_validation = bool(
        analytic
        and capture_complete
        and block_applied
        and payload.get("block_constraint_verified") is True
        and payload.get("returned_generator_order_exact") is True
    )
    block_verified = bool(block_applied and (exact_validation or analytic_validation))
    entry_limit: int | None = None
    if exact_validation or analytic_validation:
        generated_order = int(order)
        order_capped = False
    else:
        entry_limit = _subgroup_order_entry_limit()
        generated_order, order_capped = _perm_group_order_from_generators(
            returned, int(qpcm_cols), max_permutation_entries=entry_limit
        )
    order_exact = not bool(order_capped)
    low_weight_obj = payload.get("low_weight", {})
    low_weight = low_weight_obj if isinstance(low_weight_obj, dict) else {}
    metric = (
        str(
            low_weight.get(
                "tb_weight_count_metric", payload.get("tb_weight_count_metric", payload.get("invariant_metric", ""))
            )
            or ""
        )
        .strip()
        .lower()
        .replace("_", "-")
    )
    if metric not in {"hamming", "block-support"}:
        metric = ""
    invariant_complete = payload.get("graph_invariant_rows_complete") is True
    invariant_span = _graph_invariant_rows_span(payload)
    invariant_proof = payload.get("graph_support_proves_full_code_automorphism_result") is True
    invariant_scope = (
        "complete-graph-support-invariant"
        if invariant_complete and invariant_span and invariant_proof
        else "supplied-or-sampled-graph-support"
    )
    complete = bool(
        payload.get("complete_code_automorphism_result") is True
        and payload.get("exact_backend") is True
        and payload.get("validated_result") is True
        and invariant_complete
        and invariant_span
        and invariant_proof
        and metric
        and block_verified
        and order_exact
    )
    if complete:
        result_scope = "complete-code-automorphism-group"
    elif payload.get("validated_result") is True:
        result_scope = "validated-subgroup-of-code-automorphisms"
    elif payload.get("exact_backend") is True:
        result_scope = "exact-stabilizer-of-supplied-graph-structure"
    else:
        result_scope = "unclassified-search-result"

    raw_order_token = validation.get("raw_order", payload.get("graph_order_raw", order))
    try:
        raw_order = parse_order_token_to_int(raw_order_token)
    except (TypeError, ValueError):
        raw_order = int(order)
    for key in ("generated_subgroup_order", "order_lower_bound", "order_lower_bound_only"):
        payload.pop(key, None)
    payload.update(
        {
            "tb": tb,
            "action": "qpcm-local-clifford" if tb == 3 else "qubit-permutation" if oriented else "two-block-symplectic",
            "action_degree": int(qpcm_cols),
            "graph_order_raw": int(raw_order),
            "graph_constraint_group": resolved_constraint_group,
            "qpcm_order_validation": validation,
            "generator_count": int(returned_count),
            "generator_capture_complete": True,
            "generators_truncated": False,
            "returned_generator_order_exact": bool(order_exact),
            "order_basis": (
                str(payload.get("order_basis") or "analytic-standard-block-wreath-generators")
                if analytic_validation
                else "validated-identity-block-intersection"
                if exact_validation
                else "native-generators"
                if order_exact
                else "capped-schreier-sims-lower-bound"
            ),
            "order": None if order_capped else int(generated_order),
            "order_from_returned_generators": str(int(generated_order)),
            "order_schreier_sims_capped": bool(order_capped),
            **({} if entry_limit is None else {"subgroup_order_max_entries": entry_limit}),
            "invariant_metric": metric or None,
            "graph_invariant_rows_scope": invariant_scope,
            "block_constraint_applied": bool(block_applied),
            "block_constraint_required": True,
            "block_constraint_verified": bool(block_verified),
            "complete_code_automorphism_result": bool(complete),
            "full_code_automorphism_certified": bool(complete),
            "result_scope": result_scope,
        }
    )
    if not capture_complete:
        # The capture stopped short of the graph's generators (its limit, or a count that does not match): the
        # returned list is a cut one, stated as a capped list is, with its own order in `generators_found_order`.
        _mark_cut_generators(payload, found=int(returned_count))
    if order_capped:
        payload["order_lower_bound"] = str(int(generated_order))
        payload["order_lower_bound_only"] = True
    elif not complete and payload.get("validated_result") is True:
        payload["generated_subgroup_order"] = str(int(generated_order))
        payload["order_lower_bound_only"] = True
    return int(generated_order)


def _apply_qpcm_common_options(
    target: dict[str, Any],
    budget: Mapping[str, Any],
    *,
    low_weight_class_count: int | None,
    low_weight_timeout_sec: float | None,
    profile: bool,
    worker_thread_budget: int | None,
    memory_budget_mb: int | None,
    stern_seed_count: int | None,
    low_weight_params: dict[str, object] | None,
    trials: int | None,
    max_vectors: int | None,
    stab_trials: int | None,
    stab_target: int | None,
    max_exhaustive_rows: int | None,
) -> None:
    """Apply validated low-weight tuning options shared by Desauto and graph QPCM searches."""
    if budget["low_weight_method"] == "random-ge":
        target["adaptive_weight_trials"] = budget.get("adaptive_weight_trials")
    if low_weight_class_count is not None:
        target["low_weight_class_count"] = _nonnegative_index(low_weight_class_count, name="low_weight_class_count")
    if low_weight_timeout_sec is not None:
        target["low_weight_timeout_sec"] = _nonnegative_finite_real(
            low_weight_timeout_sec, name="low_weight_timeout_sec"
        )
    if profile:
        target["profile"] = True
    if worker_thread_budget is not None:
        target["worker_thread_budget"] = _positive_index(worker_thread_budget, name="worker_thread_budget")
    if memory_budget_mb is not None:
        target["memory_budget_mb"] = _nonnegative_index(memory_budget_mb, name="memory_budget_mb")
    if stern_seed_count is not None and _nonnegative_index(stern_seed_count, name="stern_seed_count"):
        # Zero, like an omitted count, selects the one shared counter-seeded stream.
        target["stern_seed_count"] = _nonnegative_index(stern_seed_count, name="stern_seed_count")
    target.update(_method_params_kwargs(str(target["low_weight_method"]), low_weight_params))
    if target["low_weight_method"] == "none":
        reject_no_search_options(
            "none",
            {
                "trials": trials,
                "max_vectors": max_vectors,
                "stab_trials": stab_trials,
                "stab_target": stab_target,
                "max_exhaustive_rows": max_exhaustive_rows,
                "low_weight_timeout_sec": low_weight_timeout_sec,
            },
        )


def run_qpcm_automorphism_native(
    symplectic_rows: object,
    *,
    seed: int = DEFAULT_SEED,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_exhaustive_rows: int | None = None,
    max_vectors: int | None = None,
    low_weight_method: str | None = None,
    low_weight_class_count: int | None = None,
    low_weight_timeout_sec: float | None = None,
    memory_budget_mb: int | None = None,
    memory_guard_rows: int | None = None,
    stern_seed_count: int | None = None,
    low_weight_params: dict[str, object] | None = None,
    low_weight_representation: str = "tripled",
    threads: int = 0,
    worker_thread_budget: int | None = None,
    tmp_dir: str | None = None,
    timeout_sec: float | None = None,
    desauto_mode: str = "code",
    supplied_rows_stabilizer: bool = False,
    desauto_abort_retry_tb: int | None = None,
    store_out: str | None = None,
    store_in: str | None = None,
    vectors: object | None = None,
    search_encoding: str = "qpcm",
    profile: bool = False,
    decompose: bool = False,
) -> tuple[np.ndarray, int | None, dict[str, object]]:
    """Run Desauto on a stabilizer code's binary representation.

    qpcm uses tripled rows for local Cliffords.
    two_block uses symplectic rows for X/Z exchanges and qubit permutations.
    classical_block_permutation searches a single-sided check block and lifts
    its coordinate generators to the tripled layout.
    Low-weight representations apply to qpcm searches.
    Stores and returned rows use the selected exact-search layout.
    `desauto_abort_retry_tb` is unsupported and raises `ValueError` whenever
    non-None: regrouping a 3n-column tripled QPCM under `tb != 3` breaks
    tripled local-Clifford block semantics; fall back to `backend='traces'`
    instead. A search budget (`trials`,
    `max_vectors`, `stab_trials`, `stab_target`, `max_exhaustive_rows`,
    `low_weight_timeout_sec`) set with no search to control
    (`low_weight_method="none"`, `vectors` or `store_in`) raises, as does a
    negative or non-finite `timeout_sec`.
    """
    tmp_dir = scratch_dir(tmp_dir)
    encoding = _normalize_qpcm_search_encoding(search_encoding)
    if encoding == "qubit_permutation":
        raise ValueError(
            "search_encoding='qubit_permutation' runs on the traces and nauty backends: their support graph colours "
            "the X and Z columns apart, and Leon has no column colours"
        )
    low_weight_representation_norm = resolve_lw_search_representation(low_weight_representation)
    if low_weight_representation_norm != "tripled" and encoding != "qpcm":
        raise RepresentationNotApplicableError(
            f"low_weight_representation={low_weight_representation_norm!r} applies to the tripled "
            f"QPCM encoding only; search_encoding={search_encoding!r} already changes the "
            "exact-search matrix itself"
        )
    if desauto_abort_retry_tb is not None:
        raise ValueError(
            "desauto_abort_retry_tb is unsupported: regrouping a 3n-column tripled QPCM under tb != 3 breaks "
            "the n-qubit block structure and can admit non-symplectic maps; use backend='traces' or adjust the "
            "low-weight feed instead"
        )
    classical_block = ""
    classical_block_qubits = 0
    if encoding == "classical_block_permutation":
        qpcm, classical_block, classical_block_qubits = _classical_block_search_matrix(symplectic_rows)
    elif encoding == "two_block":
        qpcm = as_binary_matrix(symplectic_rows)
    else:
        qpcm = aut_encode_qpcm(symplectic_rows)
    if encoding == "classical_block_permutation" and (vectors is not None or store_in is not None):
        raise ValueError("search_encoding='classical_block_permutation' takes no vectors or store_in")
    supplied_rows = _supplied_qpcm_rows(qpcm, vectors, store_in, lift=encoding == "qpcm")
    if supplied_rows:
        low_weight_method = _resolve_supplied_rows_method(
            low_weight_method,
            None if low_weight_representation_norm == "tripled" else low_weight_representation_norm,
            rows_supplied=True,
        )
    budget = _qpcm_low_weight_budget(
        qpcm,
        trials=trials,
        stab_trials=stab_trials,
        stab_target=stab_target,
        max_exhaustive_rows=max_exhaustive_rows,
        max_vectors=max_vectors,
        low_weight_method=low_weight_method,
    )
    if not isinstance(supplied_rows_stabilizer, bool):
        raise TypeError("supplied_rows_stabilizer must be a bool")
    automorphisms_tb = 1 if encoding == "classical_block_permutation" else 2 if encoding == "two_block" else 3
    native_kwargs: dict[str, Any] = {
        "backend": "desauto",
        "desauto_mode": desauto_mode,
        "supplied_rows_stabilizer": supplied_rows_stabilizer,
        "tmp_dir": str(tmp_dir),
        "seed": int(seed),
        "threads": int(threads),
        "tb": automorphisms_tb,
        # Derived from tb through the shared resolver, so
        # this surface and `find_automorphisms` cannot drift apart.
        "add_b": resolve_block_constraint(None, tb=automorphisms_tb),
        "add_b_to_checks": False,
        "low_weight_method": str(budget["low_weight_method"]),
        # The default class count retains the rank frontier.
        # An explicit low_weight_class_count selects another class request.
        "low_weight_class_count": 0,
        "max_exhaustive_rows": int(budget["max_exhaustive_rows"]),
        "max_vectors": int(budget["max_vectors"]),
        "trials": int(budget["trials"]),
        "stab_trials": int(budget["stab_trials"]),
        "stab_target": int(budget["stab_target"]),
        "timeout_sec": 0.0,
        "memory_budget_mb": int(budget.get("memory_budget_mb", 0)),
        "decompose": bool(decompose),
    }
    if low_weight_representation_norm != "tripled":
        native_kwargs["low_weight_representation"] = low_weight_representation_norm
    if memory_guard_rows is not None:
        if int(memory_guard_rows) < 0:
            raise ValueError("memory_guard_rows must be nonnegative")
        native_kwargs["memory_guard_rows"] = int(memory_guard_rows)
    # Persist the low-weight codeword matrix so a rerun can resume without
    # regenerating it. When an input store is present it is loaded and unioned
    # by find_automorphisms, so reruns reuse the saved invariant rows.
    if store_out is not None and str(store_out).strip():
        native_kwargs["store_out"] = str(store_out)
    native_kwargs.update(supplied_rows)
    if timeout_sec is not None:
        native_kwargs["timeout_sec"] = _nonnegative_finite_real(timeout_sec, name="timeout_sec")
    _apply_qpcm_common_options(
        native_kwargs,
        budget,
        low_weight_class_count=low_weight_class_count,
        low_weight_timeout_sec=low_weight_timeout_sec,
        profile=profile,
        worker_thread_budget=worker_thread_budget,
        memory_budget_mb=memory_budget_mb,
        stern_seed_count=stern_seed_count,
        low_weight_params=low_weight_params,
        trials=trials,
        max_vectors=max_vectors,
        stab_trials=stab_trials,
        stab_target=stab_target,
        max_exhaustive_rows=max_exhaustive_rows,
    )
    if native_kwargs["low_weight_method"] == "none":
        # Supplied rows replace the search: the default budgets do not apply.
        for key in _QPCM_SEARCH_BUDGET_KEYS:
            native_kwargs.pop(key, None)

    # The seed join runs inside the same deadline as the search and the exact stage.
    own_timeout_sec = float(native_kwargs.get("timeout_sec") or 0.0) or None
    # This call owns the deadline above `timeout_seed_guard`, so `_find_automorphisms_impl`
    # propagates `DeadlineExceeded` instead of swallowing it before the guard can attach the seed.
    native_kwargs["timeout_sec"] = 0.0
    has_outer_deadline = remaining_sec() is not None

    with own_deadline(own_timeout_sec) as own:
        try:
            with (
                # A deadline that cuts the search leaves the defining-row seed as the call's group (tripled only).
                timeout_seed_guard(qpcm, tb=3, threads=threads, tmp_dir=tmp_dir, rows_supplied=bool(supplied_rows))
                if encoding == "qpcm" and not supplied_rows_stabilizer
                else nullcontext()
            ):
                payload = _find_automorphisms_impl(qpcm, **nest_kernel_tuning(native_kwargs))
                if (
                    encoding == "qpcm"
                    and not supplied_rows_stabilizer
                    and payload.get("graph_supplied_rows_stabilizer") is not True
                ):
                    join_defining_rows_seed(payload, qpcm, tb=3, threads=threads, tmp_dir=tmp_dir)
        except DeadlineExceeded as exc:
            if not own or has_outer_deadline:
                raise
            timed_out = timeout_payload(str(exc), own_timeout_sec)
            for key, value in exc.evidence.items():
                if key != "timeout_group":
                    timed_out.setdefault(key, value)
            timeout_group = exc.evidence.get("timeout_group")
            if isinstance(timeout_group, dict) and timeout_group.get("generators"):
                perms_seed = coerce_permutation_rows(timeout_group["generators"], qpcm.shape[1])
                seed_order = parse_order_token_to_int(timeout_group["order"])
                timed_out.update(
                    order=str(timeout_group["order"]),
                    generators=[[int(x) for x in row] for row in perms_seed.tolist()],
                    generator_count=int(perms_seed.shape[0]),
                    validated_result=True,
                    generators_preserve_original_code=True,
                    returned_generator_order_exact=True,
                    generator_capture_complete=True,
                    generators_truncated=False,
                    complete_code_automorphism_result=False,
                    order_basis=f"timeout-{timeout_group.get('source', 'seed')}",
                    order_lower_bound_only=True,
                )
                return perms_seed, int(seed_order), timed_out
            return np.zeros((0, int(qpcm.shape[1])), dtype=np.int64), None, timed_out
    if str(payload.get("status", "ok")).lower() == "timeout":
        # A timed-out backend produced no group: report it without an order.
        return np.zeros((0, int(qpcm.shape[1])), dtype=np.int64), None, dict(payload)
    if str(payload.get("status", "ok")).lower() != "ok":
        raise RuntimeError(f"native QPCM automorphism failed: {payload}")
    perms = coerce_permutation_rows(payload.get("generators", []), qpcm.shape[1])
    order = _payload_order_or_lower_bound(payload)
    if order != 1 and int(perms.shape[0]) == 0:
        raise RuntimeError(f"native QPCM automorphism returned order {order} but no generators")
    if encoding == "classical_block_permutation":
        perms = _lift_classical_block_perms(perms, classical_block_qubits)
        payload["search_encoding"] = "classical_block_permutation"
        payload["classical_block"] = str(classical_block)
        payload["classical_block_qubits"] = int(classical_block_qubits)
        payload["classical_block_generator_degree"] = int(classical_block_qubits)
        payload["generators"] = [[int(x) for x in row] for row in perms.tolist()]
        # p -> p (+) p (+) p is faithful and preserves the group order. Recheck
        # the lifted action on the original code; filtering would require the
        # native engine to calculate the smaller subgroup's order.
        payload["desauto_generator_order_finalized"] = False
        _finalize_desauto_generators_and_order(
            aut_encode_qpcm(symplectic_rows),
            payload,
            tb=3,
            block_constraint_applied=True,
        )
        # Return the same filtered generator set described by the finalized
        # payload.  Keeping the pre-validation lifted array here would let
        # downstream callers act on generators that the public result rejected.
        perms = coerce_permutation_rows(
            payload.get("generators", []),
            3 * int(classical_block_qubits),
        )
        payload["complete_code_automorphism_result"] = False
        payload["desauto_result_scope"] = payload["result_scope"] = CLASSICAL_BLOCK_SUBGROUP_SCOPE
        order = _payload_order_or_lower_bound(payload)
    elif encoding == "two_block":
        payload["search_encoding"] = encoding
        if payload.get("graph_supplied_rows_stabilizer") is not True:
            _scope_restricted_payload(payload, encoding)
        payload["generators"] = [[int(x) for x in row] for row in perms.tolist()]
    else:
        payload.setdefault("search_encoding", "qpcm")
    return perms, int(order), dict(payload)


def run_qpcm_automorphism_graph_native(
    symplectic_rows: object,
    *,
    nauty_mode: str = "traces",
    graph_constraint_group: str = "iii_triplet_edges",
    seed: int = DEFAULT_SEED,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_exhaustive_rows: int | None = None,
    max_vectors: int | None = None,
    low_weight_method: str | None = None,
    low_weight_class_count: int | None = None,
    low_weight_timeout_sec: float | None = None,
    stern_seed_count: int | None = None,
    low_weight_params: dict[str, object] | None = None,
    threads: int = 0,
    worker_thread_budget: int | None = None,
    memory_budget_mb: int | None = None,
    profile: bool = False,
    tmp_dir: str | None = None,
    store_out: str | None = None,
    store_in: str | None = None,
    vectors: object | None = None,
    search_encoding: str = "qpcm",
    decompose: bool = False,
    supplied_rows_stabilizer: bool = False,
) -> tuple[np.ndarray, int | None, dict[str, object]]:
    """Search a QPCM support graph with Traces or dense nauty.

    `nauty_mode` selects `"traces"` or `"dense"`. `search_encoding="qpcm"`
    uses `[X|Z|X+Z]` and joins uncertified search results with the defining-row
    seed. `"two_block"` uses `[X|Z]` with `ii_pair_edges` and scopes results as
    subgroups of the local-Clifford code group. `"qubit_permutation"` uses
    `[X|Z]` with `ii_oriented_pair_edges`, whose Z columns take a colour of
    their own, so the group is exactly that of the qubit permutations `p` with
    `p ⊕ p` preserving the rowspace (the graph's group is `p ⊕ p` on the
    columns); it is scoped like two-block results. `decompose=True` searches
    direct-sum components separately.

    Returns:
        Generators on the search matrix's columns, group order and payload.

    Raises:
        ValueError: The encoding is unknown, is `classical_block_permutation`,
            or conflicts with the graph constraint.
    """
    tmp_dir = scratch_dir(tmp_dir)
    method_norm = f"nauty-{nauty_mode}"
    encoding = _normalize_qpcm_search_encoding(search_encoding)
    if encoding == "classical_block_permutation":
        raise ValueError("search_encoding='classical_block_permutation' runs on the desauto backend only")
    two_block = encoding in _TWO_BLOCK_GRAPH_CONSTRAINTS
    if two_block:
        own = _TWO_BLOCK_GRAPH_CONSTRAINTS[encoding]
        if graph_constraint_group not in {"iii_triplet_edges", own}:
            raise ValueError(
                f"graph_constraint_group={graph_constraint_group!r} applies to the tripled encoding; "
                f"search_encoding={encoding!r} uses {own}"
            )
        graph_constraint_group = own
    elif not graph_constraint_is_canonical(str(graph_constraint_group), tb=3):
        raise ValueError(
            f"graph_constraint_group={graph_constraint_group!r} does not act on the tripled encoding's qubit triples: "
            "search_encoding='qpcm' uses iii_triplet_edges (default) or iii_wreath"
        )
    tb = 2 if two_block else 3
    qpcm = as_binary_matrix(symplectic_rows) if two_block else aut_encode_qpcm(symplectic_rows)
    supplied_rows = _supplied_qpcm_rows(qpcm, vectors, store_in, lift=not two_block)
    if supplied_rows:
        low_weight_method = _resolve_supplied_rows_method(low_weight_method, None, rows_supplied=True)
    budget = _qpcm_low_weight_budget(
        qpcm,
        trials=trials,
        stab_trials=stab_trials,
        stab_target=stab_target,
        max_exhaustive_rows=max_exhaustive_rows,
        max_vectors=max_vectors,
        low_weight_method=low_weight_method,
    )
    if not isinstance(supplied_rows_stabilizer, bool):
        raise TypeError("supplied_rows_stabilizer must be a bool")
    kwargs: dict[str, object] = {
        "tmp_dir": str(tmp_dir),
        "seed": int(seed),
        "threads": int(threads),
        "tb": tb,
        "low_weight_method": str(budget["low_weight_method"]),
        "max_exhaustive_rows": int(budget["max_exhaustive_rows"]),
        "max_vectors": int(budget["max_vectors"]),
        "trials": int(budget["trials"]),
        "stab_trials": int(budget["stab_trials"]),
        "stab_target": int(budget["stab_target"]),
        "low_weight_timeout_sec": default_low_weight_timeout(),
        "memory_budget_mb": int(budget.get("memory_budget_mb", 0)),
        "include_check_nodes": False,
        "include_support_nodes": True,
        "max_support_nodes": 0,
        "dedup_supports": True,
        "constraint_group": str(graph_constraint_group),
        "capture_generators": True,
        "max_generators": -1,  # capture all: validation and the order use the full set
        "validate_generators": True,
        "low_weight_class_count": 0,
        "decompose": bool(decompose),
        "nauty_mode": nauty_mode,
        "supplied_rows_stabilizer": bool(supplied_rows_stabilizer),
    }
    _apply_qpcm_common_options(
        kwargs,
        budget,
        low_weight_class_count=low_weight_class_count,
        low_weight_timeout_sec=low_weight_timeout_sec,
        profile=profile,
        worker_thread_budget=worker_thread_budget,
        memory_budget_mb=memory_budget_mb,
        stern_seed_count=stern_seed_count,
        low_weight_params=low_weight_params,
        trials=trials,
        max_vectors=max_vectors,
        stab_trials=stab_trials,
        stab_target=stab_target,
        max_exhaustive_rows=max_exhaustive_rows,
    )
    kwargs.update(supplied_rows)
    if store_out is not None and str(store_out).strip():
        kwargs["store_out"] = str(store_out)
        kwargs["store_format"] = "packed"

    with (
        timeout_seed_guard(qpcm, tb=3, threads=threads, tmp_dir=tmp_dir, rows_supplied=bool(supplied_rows))
        if not two_block and not supplied_rows_stabilizer
        else nullcontext()
    ):
        graph_payload = _graph_impl()(qpcm, **nest_kernel_tuning(kwargs))
        if str(graph_payload.get("status", "ok")).lower() == "timeout":
            return np.zeros((0, int(qpcm.shape[1])), dtype=np.int64), None, dict(graph_payload)
        if graph_payload.get("method") == COMPONENT_GROUPS_METHOD:
            # Assembled from component runs and validated on the whole code.
            if not two_block and not supplied_rows_stabilizer:
                graph_payload = join_defining_rows_seed(
                    dict(graph_payload), qpcm, tb=3, threads=threads, tmp_dir=tmp_dir
                )
            graph_payload = {**graph_payload, "search_encoding": encoding}
            if two_block and graph_payload.get("graph_supplied_rows_stabilizer") is not True:
                _scope_restricted_payload(graph_payload, encoding)
            generators = coerce_permutation_rows(graph_payload.get("generators", []), qpcm.shape[1])
            return generators, _payload_order_or_lower_bound(graph_payload), graph_payload
        plist, order_raw, payload = _coerce_qpcm_generators_from_graph_payload(
            dict(graph_payload),
            method=method_norm,
            qpcm_cols=int(qpcm.shape[1]),
        )
        payload["generators"] = [[int(x) for x in row] for row in plist.tolist()]
        order = _annotate_qpcm_graph_certificate(
            payload,
            generators=plist,
            order=int(order_raw),
            qpcm_cols=int(qpcm.shape[1]),
            graph_constraint_group=str(graph_constraint_group),
            tb=tb,
        )
        payload["search_encoding"] = encoding
        if two_block:
            if payload.get("graph_supplied_rows_stabilizer") is not True:
                _scope_restricted_payload(payload, encoding)
        elif not supplied_rows_stabilizer and payload.get("graph_supplied_rows_stabilizer") is not True:
            join_defining_rows_seed(payload, qpcm, tb=3, threads=threads, tmp_dir=tmp_dir)
    seed_record = payload.get("seed_join")
    if isinstance(seed_record, dict) and seed_record.get("status") == "joined":
        plist = coerce_permutation_rows(payload["generators"], qpcm.shape[1])
        order = _payload_order_or_lower_bound(payload)
    if store_in is not None and str(store_in).strip():
        payload["codeword_input_path"] = str(store_in)
    if store_out is not None and str(store_out).strip():
        payload["codeword_output_path"] = str(store_out)
    return plist, int(order), payload


def run_automorphism_actions_native(
    stabilizers: object,
    logicals: object,
    permutations: object,
    *,
    include_physical_symplectic: bool = True,
    tb_mode: int = 3,
    css: CssActions | bool | None = None,
    threads: int = 0,
) -> dict[str, object]:
    """Convert 1-, 2-, or 3-block automorphism permutations to exact Clifford actions.

    Each generator carries its qubit permutation and local Clifford labels,
    the logical action `uact` (`2k x 2k`, row `[X|Z]` convention, in the
    basis `logical_basis` = `[LX; LZ]` of the aligned stabilizer tableau),
    the Pauli correction `up`, the dense physical symplectic `us` when
    `include_physical_symplectic`, and the exactness receipts. Tripled
    permutations of a code that is CSS as given, with supplied paired
    logicals, are converted by its sparse `CssActions` (`css`, built here
    when `None`, none for `False`) into the same fields, with uact and up as
    arrays, when it reproduces the dense corrections (`monomial_exact`).
    """
    s_rows = as_binary_matrix(stabilizers)
    l_rows = as_binary_matrix(logicals)
    if (s_rows.shape[1] % 2) != 0:
        raise ValueError("stabilizers must be `[X|Z]` rows")
    if int(tb_mode) == 3 and not include_physical_symplectic and l_rows.size:
        from .css_actions import css_actions

        engine = css_actions(s_rows, l_rows, threads=threads) if css is None else css
        if engine and engine.monomial_exact:
            return engine.automorphism_actions(permutations)
    n_qubits = int(s_rows.shape[1] // 2)
    l_rows, k_aligned, phases, tableau = _automorphism_actions_tableau_context(s_rows, l_rows)
    tb_mode_eff = int(tb_mode)
    if tb_mode_eff == 3:
        e, einv = _aut_e_mats_qpcm(n_qubits)
    elif tb_mode_eff == 2:
        e = np.eye(2 * n_qubits, dtype=np.int8)
        einv = e
    elif tb_mode_eff == 1:
        e = np.eye(n_qubits, dtype=np.int8)
        einv = e
    else:
        raise ValueError("tb_mode must be one of 1, 2, or 3")
    perms = coerce_permutation_rows(permutations, tb_mode_eff * n_qubits)

    from ..logical.group import _native

    payload: dict[str, object] = _native().automorphism_actions(
        np.ascontiguousarray(s_rows, dtype=np.uint8),
        np.ascontiguousarray(l_rows, dtype=np.uint8).reshape(-1, s_rows.shape[1]),
        np.ascontiguousarray(tableau, dtype=np.uint8),
        np.ascontiguousarray(np.asarray(phases, dtype=np.int64).reshape(1, -1)),
        np.ascontiguousarray(e, dtype=np.uint8),
        np.ascontiguousarray(einv, dtype=np.uint8),
        np.ascontiguousarray(perms, dtype=np.int64).reshape(-1, tb_mode_eff * n_qubits),
        int(k_aligned),
        tb_mode_eff,
        bool(include_physical_symplectic),
    )
    payload["backend_impl"] = "automorphism_actions"
    payload["tb_mode"] = int(tb_mode_eff)
    r = n_qubits - int(k_aligned)
    payload["logical_basis"] = np.vstack([tableau[r:n_qubits], tableau[n_qubits + r :]]).astype(np.uint8)
    return payload


def automorphism_generator_is_valid(gen: object, *, check_logical: bool = True) -> tuple[bool, str]:
    """Check producer receipts and, by default, the logical matrix.

    A consumer that strictly validates the matrix itself can defer that check.
    """
    if type(gen) is not dict:
        return False, "malformed_generator_payload"
    if gen.get("us_is_symplectic") is not True:
        return False, "physical_symplectic_check_failed"
    uact_obj = gen.get("uact")
    if check_logical and uact_obj is not None and not (isinstance(uact_obj, str) and not uact_obj.strip()):
        try:
            uact = as_binary_matrix(uact_obj)
        except (TypeError, ValueError):
            return False, "logical_symplectic_check_failed"
        if uact.size and not is_symplectic(uact):
            return False, "logical_symplectic_check_failed"
    if gen.get("mapped_stabilizers_sign_ok") is not True:
        return False, "stabilizer_sign_check_failed"
    if gen.get("mapped_logicals_sign_ok") is not True:
        return False, "logical_sign_check_failed"
    return True, ""


def swap_ops_from_permutation(perm: object) -> list[tuple[object, ...]]:
    """Decompose a permutation vector into SWAP gates."""
    target = validate_image_permutation(perm, name="SWAP permutation").tolist()
    current = list(range(len(target)))
    position = list(range(len(target)))
    ops: list[tuple[object, ...]] = []
    for i in range(len(target)):
        while current[i] != target[i]:
            j = position[target[i]]
            left, right = current[i], current[j]
            current[i], current[j] = current[j], current[i]
            position[left], position[right] = j, i
            ops.append(("swap", int(i), int(j)))
    return ops


# Gates whose summary is `name q[a]` or `name q[a],q[b]`.
_SUMMARY_ONE_QUBIT = frozenset(
    ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag")
)
_SUMMARY_TWO_QUBIT = frozenset(("cx", "cz", "swap", "xcx", "ycy"))


def ops_summary_text(ops: Sequence[tuple[object, ...]]) -> str:
    """Return a compact one-line summary for a gate list."""
    parts: list[str] = []
    for op in ops:
        gate = str(op[0]).lower()
        if gate in _SUMMARY_ONE_QUBIT:
            parts.append(f"{gate} q[{int(op[1])}]")
        elif gate in _SUMMARY_TWO_QUBIT:
            parts.append(f"{gate} q[{int(op[1])}],q[{int(op[2])}]")
        else:
            parts.append(_ops_to_qasm_line(tuple(op)).rstrip(";"))
    return ", ".join(parts) if parts else "identity"


def plane_gate_stim_instruction(op: tuple[object, ...]) -> str | None:
    """Return the native Stim instruction for one X/Y-plane fold gate, or None."""
    gate = str(op[0]).lower()
    if gate in ("sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag"):
        return f"{gate.upper()} {int(op[1])}"
    if gate in ("xcx", "ycy"):
        return f"{gate.upper()} {int(op[1])} {int(op[2])}"
    return None


# Phase-exact expansions of the X/Y-plane fold gates into H/S/Z/CZ,
# as `(gate, qubit argument positions)` in circuit
# order: sqrt_x = h.s.h, sqrt_y = z.h, xcx = (h h).cz.(h h),
# ycy = (sqrt_x sqrt_x).cz.(sqrt_x_dag sqrt_x_dag).
_PLANE_GATE_EXPANSIONS: dict[str, tuple[tuple[str, tuple[int, ...]], ...]] = {
    "sqrt_x": (("h", (0,)), ("s", (0,)), ("h", (0,))),
    "sqrt_x_dag": (("h", (0,)), ("sdg", (0,)), ("h", (0,))),
    "sqrt_y": (("z", (0,)), ("h", (0,))),
    "sqrt_y_dag": (("h", (0,)), ("z", (0,))),
    "xcx": (("h", (0,)), ("h", (1,)), ("cz", (0, 1)), ("h", (0,)), ("h", (1,))),
    "ycy": (
        *((gate, (q,)) for q in (0, 1) for gate in ("h", "s", "h")),
        ("cz", (0, 1)),
        *((gate, (q,)) for q in (0, 1) for gate in ("h", "sdg", "h")),
    ),
}


def _plane_gate_expansion(op: Sequence[object]) -> list[tuple[object, ...]]:
    """The H/S/Z/CZ circuit of one X/Y-plane fold gate operation."""
    return [(gate, *(op[1 + i] for i in places)) for gate, places in _PLANE_GATE_EXPANSIONS[str(op[0]).lower()]]


def _angle_to_qasm_expr(angle: float) -> str:
    """A compact OpenQASM expression for an angle: `pi/4`, `-3*pi/2`, or the decimal value."""
    angle = float(angle)
    from fractions import Fraction

    frac = Fraction(angle / math.pi).limit_denominator(4096)
    if abs(float(frac) * math.pi - angle) >= 1e-10:
        return f"{angle:.16f}"
    num, den = int(frac.numerator), int(frac.denominator)
    if num == 0:
        return "0"
    sign = "-" if num < 0 else ""
    head = "pi" if abs(num) == 1 else f"{abs(num)}*pi"
    return f"{sign}{head}" if den == 1 else f"{sign}{head}/{den}"


# The one-qubit Clifford circuit of each local-Clifford label, in circuit order.
LOCAL_CLIFFORD_LABEL_OPS: dict[str, tuple[str, ...]] = {
    "": (),
    "I": (),
    "H": ("h",),
    "S": ("s",),
    "HS": ("s", "h"),
    "HSH": ("h", "s", "h"),
    "SH": ("h", "s"),
}


def ops_from_local_clifford_label(label: str, qubit: int) -> list[tuple[object, ...]]:
    """The one-qubit circuit of a local-Clifford label (`I`, `H`, `S`, `HS`, `HSH` or `SH`) on `qubit`."""
    gates = LOCAL_CLIFFORD_LABEL_OPS.get(str(label))
    if gates is None:
        raise ValueError(f"unsupported local Clifford label {label!r}")
    return [(gate, int(qubit)) for gate in gates]


def _ops_to_qasm_line(op: tuple[object, ...]) -> str:
    gate = str(op[0]).lower()
    if gate in ("x", "y", "z", "h", "s", "sdg", "t", "tdg"):
        return f"{gate} q[{int(op[1])}];"
    if gate in ("cx", "cz", "swap"):
        return f"{gate} q[{int(op[1])}],q[{int(op[2])}];"
    if gate in _PLANE_GATE_EXPANSIONS:
        return " ".join(_ops_to_qasm_line(part) for part in _plane_gate_expansion(op))
    if gate in ("u1", "p"):
        return f"u1({_angle_to_qasm_expr(float(op[1]))}) q[{int(op[2])}];"
    if gate in ("cu1", "cp"):
        return f"cu1({_angle_to_qasm_expr(float(op[1]))}) q[{int(op[2])}],q[{int(op[3])}];"
    if gate == "ccx":
        return f"ccx q[{int(op[1])}],q[{int(op[2])}],q[{int(op[3])}];"
    raise ValueError(f"unsupported gate op {op}")


def symplectic_to_clifford_ops(
    symp_block: object, *, signs: object | None = None
) -> tuple[int, list[tuple[object, ...]]]:
    """Synthesize a Clifford circuit, optionally fixing the signs of its Pauli images.

    `signs` supplies 2n binary signs in X-then-Z order relative to Hermitian
    Paulis (0 positive, 1 negative). Without it, the H/S/CZ/CX synthesis is
    defined only up to Paulis. Specifying signs prepends the required Pauli
    correction; global phase remains unspecified.
    """
    arr = _coerce_symplectic_block(symp_block)
    target = None
    if signs is not None:
        raw = np.asarray(signs)
        if raw.shape != (arr.shape[0],):
            raise ValueError("signs must have one entry per symplectic row")
        target = rows_to_ints(coerce_binary_matrix(raw.reshape(1, -1)))[0]
    if target is None:
        return _symplectic_to_clifford_ops_validated(arr)
    return _sign_fixed_clifford_ops(arr, target)


def _sign_fixed_clifford_ops(arr: np.ndarray, target: int) -> tuple[int, list[tuple[object, ...]]]:
    """Synthesize a certified symplectic matrix with the image signs in the bits of `target`.

    Bit `i` of `target` is the sign of basis row `i` (X-then-Z order, 1
    negative). The leading Pauli layer flips exactly the images whose sign
    the synthesized circuit gets wrong.
    """
    n, ops = _symplectic_to_clifford_ops_validated(arr)
    residual = _clifford_circuit_sign_bits(ops, n)[1] ^ target
    # Negative X_q images need a Z_q correction and negative Z_q images an X_q.
    return n, _pauli_ops_from_bits(residual >> n, residual & ((1 << n) - 1), n) + ops


def _symplectic_to_clifford_ops_validated(arr: np.ndarray) -> tuple[int, list[tuple[object, ...]]]:
    """Synthesize the H-S/CZ-H-S/CZ-CX-H circuit of a certified symplectic matrix.

    `arr` is a binary `2n x 2n` symplectic matrix whose rows are the images
    of `X_0..X_{n-1}, Z_0..Z_{n-1}`. The final Hadamards `h` are the pivot
    columns of the Z parts of the row space of the X-image rows with zero X
    part; they make the X block `C` of `arr` with the X and Z columns of `h`
    exchanged invertible. With `D` its Z block and `E` the X block of the
    Z-image rows, `B = D C^T` and `A = E C^{-1}` are symmetric, and the
    circuit is `H(supp A) . P(A) . H(supp A) . P(B) . CX(C) . H(h)`, where
    `P` lays out S on the diagonal and CZ on the upper triangle and `CX(C)`
    is the CNOT circuit that Gauss-Jordan elimination of `C^T` records.
    Rows are reduced as Python integers (column `c` in bit `c`).
    """
    n = int(arr.shape[0] // 2)
    low_mask = (1 << n) - 1
    top_rows = rows_to_ints(arr[:n])
    columns = rows_to_ints(arr.T)
    x_pivots: dict[int, int] = {}
    z_pivots: dict[int, int] = {}
    for row in top_rows:
        while row & low_mask:
            bit = row & -row
            pivot = x_pivots.get(bit)
            if pivot is None:
                x_pivots[bit] = row
                break
            row ^= pivot
        else:
            z = row >> n
            while z:
                bit = z & -z
                pivot = z_pivots.get(bit)
                if pivot is None:
                    z_pivots[bit] = z
                    break
                z ^= pivot
    hadamards = sorted(bit.bit_length() - 1 for bit in z_pivots)
    if hadamards:
        # Exchange the X and Z columns of the Hadamard qubits.
        for q in hadamards:
            columns[q], columns[n + q] = columns[n + q], columns[q]
        swap_mask = sum(z_pivots)
        top_rows = [row ^ (diff | (diff << n)) for row in top_rows for diff in (((row >> n) ^ row) & swap_mask,)]

    # Gauss-Jordan on C^T records the CNOTs. Its row operations form C^{-T},
    # so carrying E^T (the X columns of the Z-image rows) in bits n.. leaves
    # A = A^T = C^{-T} E^T there.
    work = list(columns[:n])
    reduce_ops: list[tuple[object, ...]] = []
    for col in range(n):
        bit = 1 << col
        for pivot_row in range(col, n):
            if work[pivot_row] & bit:
                break
        else:
            raise ValueError("linear transform is not invertible over GF(2)")
        if pivot_row != col:
            for src, dst in ((pivot_row, col), (col, pivot_row), (pivot_row, col)):
                work[dst] ^= work[src]
                reduce_ops.append(("cx", src, dst))
        pivot = work[col]
        for row in [row for row, value in enumerate(work) if value & bit and row != col]:
            work[row] ^= pivot
            reduce_ops.append(("cx", col, row))
    a_rows = [row >> n for row in work]
    # B = D C^T: row i is the XOR of the C^T rows that D row i selects.
    b_rows = [_xor_selected(columns, row >> n) & low_mask for row in top_rows]

    support = [("h", q) for q, row in enumerate(a_rows) if row]
    ops: list[tuple[object, ...]] = [*support, *_symmetric_phase_ops(a_rows), *support]
    ops.extend(_symmetric_phase_ops(b_rows))
    ops.extend(reversed(reduce_ops))
    ops.extend(("h", q) for q in hadamards)
    return n, ops


def _xor_selected(rows: Sequence[int], selector: int) -> int:
    """XOR of `rows[j]` over the set bits `j` of `selector`."""
    out = 0
    while selector:
        bit = selector & -selector
        out ^= rows[bit.bit_length() - 1]
        selector ^= bit
    return out


def _symmetric_phase_ops(rows: Sequence[int]) -> list[tuple[object, ...]]:
    """The S (diagonal) then CZ (upper triangle, row-major) layer of a symmetric GF(2) matrix."""
    ops: list[tuple[object, ...]] = [("s", i) for i, row in enumerate(rows) if (row >> i) & 1]
    for i, row in enumerate(rows):
        upper = row >> (i + 1)
        while upper:
            bit = upper & -upper
            ops.append(("cz", i, i + bit.bit_length()))
            upper ^= bit
    return ops


def _pauli_ops_from_bits(x_bits: int, z_bits: int, n: int) -> list[tuple[object, ...]]:
    """The `x`/`y`/`z` operations, in qubit order, of the Pauli with X part `x_bits` and Z part `z_bits`."""
    ops: list[tuple[object, ...]] = []
    for q in range(n):
        x, z = (x_bits >> q) & 1, (z_bits >> q) & 1
        if x or z:
            ops.append(("y" if x and z else "x" if x else "z", q))
    return ops


def _coerce_symplectic_block(value: object) -> np.ndarray:
    arr = _resolve_binary_matrix_input(value)
    if arr.shape[0] != arr.shape[1] or (arr.shape[0] % 2) != 0:
        raise ValueError(f"expected square 2n x 2n symplectic block, got shape {arr.shape}")
    if not _is_symplectic_binary(arr):
        raise ValueError("expected a binary symplectic matrix")
    return arr
