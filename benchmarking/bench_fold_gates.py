"""Four levels of transversal-type logical gates per code, every generator saved and rechecked.

For each code, on one thread unless `--threads` says otherwise:

(a) fixed-qubit transversal Cliffords: the automorphisms that move no qubit, the `transversal-clifford` family of
    `find_code_gates`;
(b) qubit permutations: `find_code_automorphisms(search_encoding="qubit_permutation")`;
(c) qubit permutations with single-qubit Cliffords: the default three-block `find_code_automorphisms` call (the
    affine permutation codes use the group of their check rows, `low_weight_method="none"` on Traces, which no
    certificate proves whole);
(d) the gates of (c) with the fold gates of `find_code_gates(families=("swap-transversal",
    "transversal-clifford", "fold"))`.

Each level reports its physical order (levels (a) to (c) are permutation groups on the 3n Pauli axes; level (d) has
entangling layers, so it reports its fold gates instead) and the order of its logical image modulo logical Paulis,
from `find_logical_group`. Where the compiled group of the affine permutation codes is undecided, the order of
level (d) comes from the structure check of `benchmarking/_apm_structure.py`.

Checks, none of which uses AutKit's tableau code. Every generator is rebuilt from its saved compact form (Pauli
layer, single-qubit Cliffords and qubit permutation; or Pauli layer, involution and frames of a fold layer) as a Stim
circuit; it must map every stabilizer generator to a product of generators with sign +1, and its logical matrix and
signs are recomputed from the images of the logical operators. For the gates of levels (a) and (c) and the fold
gates, the rebuilt circuit must equal the circuit AutKit exported, and the matrix and signs those of the logical
circuit AutKit states. The permutations of level (b) come without a circuit: their matrices must equal those
`find_logical_group` returns, and their signs are the check's own. The orders of levels (a) to (c) are recomputed
with SymPy, and those of logical groups of at most `--closure-limit` elements by listing the group. `--calibrate`
checks the sign convention on the [[15,1,3]] Reed-Muller code first.

`--reference-dir` writes one JSON file per code with every generator (see `benchmarking/reference/gates/README.md`).

    python -m benchmarking.bench_fold_gates --code css_4_2_2 --code steane_7_1_3
    python -m benchmarking.bench_fold_gates --reference-dir benchmarking/reference/gates
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import autkit

# Shared defaults and the Sp(2k,2) order formula have no public export.
from autkit._defaults import DEFAULT_SEED
from autkit.logical.group import full_clifford_order
from autkit.matrix_io import parse_binary_matrix_text
from benchmarking._common import (
    css,
    format_large_order,
    host_info,
    markdown_table,
    out_dir,
    timed,
    warm_up,
    write_csv,
    write_json,
)
from benchmarking._fixtures import CODE_422, SURFACE_13, _five_qubit_code, rotated_surface, steane, toric

FAMILIES = ("swap-transversal", "transversal-clifford", "fold")
# The check-row group of the affine permutation codes: Traces on the defining rows, as in
# `bench_affine_permutation_gates`. The default call's low-weight search has not been run on these codes here.
ROWS_ONLY = {"backend": "traces", "low_weight_method": "none"}
# Logical matrices with more entries than this are stored packed (zlib, base64) instead of as hex rows.
HEX_MATRIX_MAX_BITS = 1 << 16
LEVELS = ("a", "b", "c", "d")


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------


def reed_muller_15() -> tuple[np.ndarray, np.ndarray]:
    """The [[15,1,3]] punctured Reed-Muller code: qubits are the nonzero points of F_2^4, the X checks the four
    coordinate functions (weight 8) and the Z checks those and their six pairwise products (weight 4)."""
    points = np.arange(1, 16)
    coordinates = np.asarray([(points >> bit) & 1 for bit in range(4)], dtype=np.int8)
    products = [coordinates[i] & coordinates[j] for i in range(4) for j in range(i + 1, 4)]
    return coordinates, np.vstack([coordinates, *products]).astype(np.int8)


def triangular_colour(distance: int) -> tuple[np.ndarray, np.ndarray]:
    """The 6.6.6 triangular colour code of odd `distance`: on the lattice points (i, j) with i, j >= 0 and
    i + j <= 3 (distance - 1) / 2, the points with i - j = 1 (mod 3) are face centres and the others qubits; each
    face is an X and a Z check on its neighbouring qubits. Distance 3 gives the Steane code, 5 a [[19,1,5]] code."""
    side = 3 * (distance - 1) // 2
    points = [(i, j) for i in range(side + 1) for j in range(side + 1 - i)]
    qubits = {p: index for index, p in enumerate(p for p in points if (p[0] - p[1]) % 3 != 1)}
    rows = []
    for i, j in points:
        if (i - j) % 3 != 1:
            continue
        row = np.zeros(len(qubits), dtype=np.int8)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
            if (i + di, j + dj) in qubits:
                row[qubits[(i + di, j + dj)]] = 1
        rows.append(row)
    checks = np.asarray(rows, dtype=np.int8)
    return checks, checks.copy()


@dataclass(frozen=True)
class Case:
    """One code: its name, `find_code_automorphisms` kind, loader and panel group. `rows_only` uses
    the group of the defining check rows (`ROWS_ONLY`) for levels (b) and (c). `lattice` is the `(l, m)` torus of
    a bivariate bicycle code, whose two blocks are indexed `i m + j`."""

    name: str
    kind: str
    loader: Callable[[], Any]
    group: str
    source: str
    rows_only: bool = False
    lattice: tuple[int, int] | None = None


def _pair(code: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(code["hx"], dtype=np.int8), np.asarray(code["hz"], dtype=np.int8)


# Bivariate bicycle codes: n, k, d and the (l, m) torus of the construction.
_BICYCLE = ((72, 12, 6, (6, 6)), (90, 8, 10, (15, 3)), (108, 8, 10, (9, 6)), (144, 12, 12, (12, 6)))

CASES: tuple[Case, ...] = (
    Case("css_4_2_2", "css", lambda: (CODE_422["hx"], CODE_422["hx"]), "small", "XXXX, ZZZZ"),
    Case("five_qubit_5_1_3", "qpcm", _five_qubit_code, "small", "cyclic shifts of XZZXI"),
    Case("steane_7_1_3", "css", steane, "small", "Hamming checks on both sides"),
    Case(
        "surface_9_1_3",
        "css",
        lambda: _pair(rotated_surface(3)),
        "small",
        "rotated surface code, distance 3",
    ),
    Case(
        "surface_13_1_3",
        "css",
        lambda: _pair(SURFACE_13),
        "small",
        "planar surface code with rows of three and two qubits",
    ),
    Case(
        "reed_muller_15_1_3",
        "css",
        reed_muller_15,
        "small",
        "punctured Reed-Muller code",
    ),
    Case("toric_18_2_3", "css", lambda: toric(3), "small", "toric code on a 3 x 3 torus"),
    Case(
        "colour_19_1_5",
        "css",
        lambda: triangular_colour(5),
        "small",
        "6.6.6 triangular colour code, distance 5",
    ),
    *(
        Case(
            f"bb_{n}_{k}_{d}",
            "css",
            lambda n=n, k=k: css(f"bivariate_bicycle/n{n}_k{k}"),
            "bb",
            f"codes/bivariate_bicycle/n{n}_k{k}",
            lattice=lattice,
        )
        for n, k, d, lattice in _BICYCLE
    ),
    *(
        Case(
            f"apm_{n}_{k}",
            "css",
            lambda n=n, k=k: css(f"affine_permutation/n{n}_k{k}"),
            "apm",
            f"codes/affine_permutation/n{n}_k{k}",
            rows_only=True,
        )
        for n, k in ((1104, 556), (1152, 580))
    ),
)


# ---------------------------------------------------------------------------
# Independent checks: Stim Pauli strings and GF(2) elimination on Python integers
# ---------------------------------------------------------------------------

_STIM_NAMES = {
    "sdg": "S_DAG",
    "cnot": "CX",
    "sqrt_x_dag": "SQRT_X_DAG",
    "sqrt_y_dag": "SQRT_Y_DAG",
    **{g: g.upper() for g in ("s", "h", "x", "y", "z", "cz", "cx", "swap", "sqrt_x", "sqrt_y", "xcx", "ycy")},
}
# A single-qubit Clifford label names its gates as an operator product: "HS" applies S first.
_LABEL_GATES = {"I": (), "H": ("H",), "S": ("S",), "HS": ("S", "H"), "SH": ("H", "S"), "HSH": ("H", "S", "H")}
_SQRT = {"z": "S", "x": "SQRT_X", "y": "SQRT_Y"}


def _stim():
    import stim

    return stim


def _ops_circuit(ops: Iterable[Sequence[Any]], n: int):
    """The Stim circuit of an AutKit operation list on `n` qubits."""
    circuit = _stim().Circuit()
    for op in ops:
        circuit.append(_STIM_NAMES[str(op[0]).lower()], [int(q) for q in op[1:]])
    circuit.append("I", [n - 1])
    return circuit


def _pauli_layer(circuit: Any, pauli: str) -> None:
    for qubit, letter in enumerate(pauli):
        if letter != "I":
            circuit.append(letter, [qubit])


def automorphism_circuit(n: int, pauli: str, cliffords: Sequence[str], permutation: Sequence[int]):
    """The circuit of a saved automorphism: the Pauli layer, then the single-qubit Clifford of each qubit, then
    the permutation, after which qubit `i` holds the state of qubit `permutation[i]`."""
    circuit = _stim().Circuit()
    _pauli_layer(circuit, pauli)
    for qubit, label in enumerate(cliffords):
        for gate in _LABEL_GATES[label]:
            circuit.append(gate, [qubit])
    content = list(range(n))  # content[w]: the input qubit whose state wire w holds
    where = list(range(n))
    for wire in range(n):
        source = where[int(permutation[wire])]
        if source != wire:
            circuit.append("SWAP", [wire, source])
            content[wire], content[source] = content[source], content[wire]
            where[content[wire]], where[content[source]] = wire, source
    circuit.append("I", [n - 1])
    return circuit


def fold_circuit(n: int, pauli: str, involution: Sequence[int], frames: str):
    """The circuit of a saved fold layer: the Pauli layer, then the square root of its frame's Pauli on every
    gated fixed point and the controlled-(P_a, P_b) gate on every two-cycle (a, b), a < b. `frames` has one letter
    per qubit, its frame (z, x or y) or `-` for a fixed point without a gate."""
    circuit = _stim().Circuit()
    _pauli_layer(circuit, pauli)
    for qubit, frame in enumerate(frames):
        if int(involution[qubit]) == qubit and frame != "-":
            circuit.append(_SQRT[frame], [qubit])
    for a, frame in enumerate(frames):
        b = int(involution[a])
        if b > a:
            circuit.append(("" if frame == "z" else frame.upper()) + "C" + frames[b].upper(), [a, b])
    circuit.append("I", [n - 1])
    return circuit


def _row_int(bits: np.ndarray) -> int:
    return int.from_bytes(np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes(), "big")


class Checker:
    """Signed stabilizer membership and logical coordinates of Pauli strings.

    The stabilizer generators are the rows of `stabilizers` with sign +1. A Pauli is a member when its `[X|Z]`
    bits reduce to zero on an echelon form of those rows; the product of the generators the reduction used then
    gives its sign. The coordinates of a Pauli that commutes with the stabilizers are its symplectic products with
    the dual logical operators.
    """

    def __init__(self, stabilizers: np.ndarray, lx: np.ndarray, lz: np.ndarray) -> None:
        stim = _stim()
        self.n = int(stabilizers.shape[1] // 2)
        self.k = int(lx.shape[0])
        n = self.n

        def pauli(row: np.ndarray):
            return stim.PauliString.from_numpy(xs=row[:n].astype(bool), zs=row[n:].astype(bool))

        self.stabilizers = [pauli(row) for row in stabilizers]
        self.lx = [pauli(row) for row in lx]
        self.lz = [pauli(row) for row in lz]
        self.ly = [1j * (x * z) for x, z in zip(self.lx, self.lz, strict=True)]
        self._lx, self._lz = (np.asarray(m, dtype=np.uint8) for m in (lx, lz))
        self._echelon: dict[int, tuple[int, int]] = {}
        for index, row in enumerate(stabilizers):
            value, used = self._reduce(_row_int(row), 1 << index)
            if value:
                self._echelon[value.bit_length()] = (value, used)
        pairing = (self._lx[:, :n] @ self._lz[:, n:].T + self._lx[:, n:] @ self._lz[:, :n].T) % 2
        if self.k and not np.array_equal(pairing, np.eye(self.k, dtype=pairing.dtype)):
            raise ValueError("the logical basis is not symplectic: LX and LZ do not pair to the identity")
        if not all(p.commutes(s) for p in (*self.lx, *self.lz) for s in self.stabilizers):
            raise ValueError("a logical operator does not commute with the stabilizers")

    def _reduce(self, value: int, used: int) -> tuple[int, int]:
        while value:
            entry = self._echelon.get(value.bit_length())
            if entry is None:
                break
            value ^= entry[0]
            used ^= entry[1]
        return value, used

    def sign(self, pauli: Any) -> int | None:
        """0 when `pauli` is a product of the stabilizer generators, 1 when it is minus one, `None` otherwise."""
        xs, zs = pauli.to_numpy()
        value, used = self._reduce(_row_int(np.concatenate([xs, zs])), 0)
        if value:
            return None
        product = _stim().PauliString(self.n)
        index = 0
        while used:
            if used & 1:
                product *= self.stabilizers[index]
            used >>= 1
            index += 1
        if product == pauli:
            return 0
        return 1 if product == -pauli else None

    def coordinates(self, paulis: Sequence[Any]) -> np.ndarray:
        """Row i: the logical coordinates `(a|b)` of Pauli i, its symplectic products with LZ (for a) and LX."""
        n = self.n
        bits = np.asarray([np.concatenate(p.to_numpy()) for p in paulis], dtype=np.float32).reshape(-1, 2 * n)
        lx, lz = self._lx.astype(np.float32), self._lz.astype(np.float32)
        a = bits[:, :n] @ lz[:, n:].T + bits[:, n:] @ lz[:, :n].T
        b = bits[:, :n] @ lx[:, n:].T + bits[:, n:] @ lx[:, :n].T
        return (np.hstack([a, b]).astype(np.int64) % 2).astype(np.uint8)

    def logical_sign(self, pauli: Any, coordinates: np.ndarray) -> int:
        """The sign of a Pauli with the given logical coordinates: `pauli` is `(-1)^sign` times the Hermitian
        logical Pauli of those coordinates (Y = iXZ on each logical qubit) times a stabilizer."""
        a, b = coordinates[: self.k], coordinates[self.k :]
        expected = _stim().PauliString(self.n)
        for j in range(self.k):
            if a[j] and b[j]:
                expected *= self.ly[j]
            elif a[j]:
                expected *= self.lx[j]
            elif b[j]:
                expected *= self.lz[j]
        sign = self.sign(expected * pauli)
        if sign is None:
            raise ValueError("the image of a logical operator is not a logical operator times a stabilizer")
        return sign

    def action(self, tableau: Any) -> dict[str, Any]:
        """Whether a Clifford maps every stabilizer generator to a +1 product of generators, and its logical
        matrix (row i: the image of logical basis Pauli i, X then Z) with the sign of each image."""
        preserved = all(self.sign(tableau(s)) == 0 for s in self.stabilizers)
        if not preserved:
            return {"stabilizer_preserved": False}
        images = [tableau(p) for p in (*self.lx, *self.lz)]
        matrix = self.coordinates(images).reshape(2 * self.k, 2 * self.k)
        signs = [self.logical_sign(image, row) for image, row in zip(images, matrix, strict=True)]
        return {"stabilizer_preserved": True, "symplectic": matrix, "signs": signs}


def circuit_action(ops: Iterable[Sequence[Any]], k: int) -> tuple[np.ndarray, list[int]]:
    """The symplectic matrix and image signs of a logical circuit on `k` qubits, from Stim's tableau."""
    stim = _stim()
    if k == 0:
        return np.zeros((0, 0), dtype=np.uint8), []
    tableau = stim.Tableau.from_circuit(_ops_circuit(ops, k))
    rows, signs = [], []
    for image in (*(tableau.x_output(j) for j in range(k)), *(tableau.z_output(j) for j in range(k))):
        xs, zs = image.to_numpy()
        rows.append(np.concatenate([xs, zs]).astype(np.uint8))
        signs.append(0 if image.sign == 1 else 1)
    return np.asarray(rows, dtype=np.uint8), signs


# Listing a group keeps one packed matrix per element: at most this many bytes of them.
CLOSURE_MAX_BYTES = 1 << 27


def closure_order(matrices: Sequence[np.ndarray], limit: int) -> int | None:
    """The order of the group the GF(2) matrices generate, by listing it; `None` past `limit` elements or past
    `CLOSURE_MAX_BYTES` of packed elements."""
    if not matrices:
        return 1
    size = matrices[0].shape[0]
    limit = min(limit, CLOSURE_MAX_BYTES // max(1, size * size // 8))
    generators = [np.asarray(m, dtype=np.float32) for m in matrices]
    identity = np.eye(size, dtype=np.float32)
    seen = {np.packbits(identity.astype(np.uint8)).tobytes()}
    frontier = [identity]
    while frontier:
        following = []
        for element in frontier:
            for generator in generators:
                # Entries stay below 2^24, so the float32 product is exact.
                product = (element @ generator) % 2
                key = np.packbits(product.astype(np.uint8)).tobytes()
                if key not in seen:
                    if len(seen) >= limit:
                        return None
                    seen.add(key)
                    following.append(product)
        frontier = following
    return len(seen)


def sympy_order(generators: Sequence[Sequence[int]], degree: int) -> int:
    """The order of a permutation group, from SymPy's Schreier-Sims."""
    from sympy.combinatorics import Permutation, PermutationGroup

    group = PermutationGroup([Permutation(list(map(int, g))) for g in generators] or [Permutation(degree - 1)])
    return int(group.order())


# Name the structure of a logical group only on at most this many nonzero Pauli labels (k <= 3).
STRUCTURE_MAX_POINTS = 63


def logical_structure(matrices: Sequence[np.ndarray], k: int) -> str | None:
    """The isomorphism type of a small logical group, where a short list of invariants determines it; else `None`.

    The group acts on the nonzero vectors of F_2^{2k}, and SymPy gives its order, centre, derived subgroup and
    element orders. The names and what proves each:

    - `1`, `Z_p` (prime order), `Z_4` or `Z_2^2` (order 4, by the exponent), `Z_6` or `S_3` (order 6);
    - `Sp(2k,2)`: the order of the whole group;
    - `S_3 x S_3`: order 36, trivial centre and no element of order 4 (the other centreless group of order 36,
      `Z_3^2 : Z_4`, has one);
    - `Z_2 x S_4`: order 48, a derived subgroup of order 12 without elements of order 6 (so it is `A_4`) and a
      quotient by it of exponent 2. A group of order 48 with derived subgroup `A_4` is `Z_2 x S_4` or
      `A_4 : Z_4`, and the quotient of the latter is `Z_4`.
    """
    if not k or 4**k - 1 > STRUCTURE_MAX_POINTS:
        return None
    from itertools import product

    from sympy.combinatorics import Permutation, PermutationGroup

    vectors = [np.asarray(v, dtype=np.uint8) for v in product((0, 1), repeat=2 * k)][1:]
    index = {v.tobytes(): i for i, v in enumerate(vectors)}
    images = [[index[((v @ m) % 2).astype(np.uint8).tobytes()] for v in vectors] for m in matrices]
    group = PermutationGroup([Permutation(image) for image in images] or [Permutation(len(vectors) - 1)])
    order = int(group.order())
    if order == full_clifford_order(k):
        return f"Sp({2 * k},2)"
    if order == 1:
        return "1"
    if order in (2, 3, 5, 7):
        return f"Z_{order}"
    element_orders = {int(g.order()) for g in group.elements} if order <= 1000 else set()
    if order == 4:
        return "Z_4" if 4 in element_orders else "Z_2^2"
    if order == 6:
        return "Z_6" if group.is_abelian else "S_3"
    if order == 36 and int(group.center().order()) == 1 and 4 not in element_orders:
        return "S_3 x S_3"
    if order == 48:
        derived = group.derived_subgroup()
        squares_inside = all(derived.contains(g**2) for g in group.generators)
        if int(derived.order()) == 12 and all(int(g.order()) != 6 for g in derived.elements) and squares_inside:
            return "Z_2 x S_4"
    return None


# ---------------------------------------------------------------------------
# Generator records
# ---------------------------------------------------------------------------


def _basis_rows(basis: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    lx, lz = (parse_binary_matrix_text(basis[key], strip_separators=True) for key in ("lx", "lz"))
    return np.asarray(lx, dtype=np.uint8), np.asarray(lz, dtype=np.uint8)


def _pauli_text(bits: str) -> str:
    """`x|z` bit text as a Pauli string."""
    x, z = bits.split("|")
    return "".join("IZXY"[2 * int(a) + int(b)] for a, b in zip(x, z, strict=True))


def _leading_pauli(ops: Sequence[Sequence[Any]], n: int) -> str:
    """The Pauli layer a fold circuit starts with, as a Pauli string (a product per qubit, up to phase)."""
    x, z = [0] * n, [0] * n
    for op in ops:
        gate = str(op[0]).lower()
        if gate not in ("x", "y", "z"):
            break
        x[int(op[1])] ^= gate in ("x", "y")
        z[int(op[1])] ^= gate in ("z", "y")
    return "".join("IZXY"[2 * a + b] for a, b in zip(x, z, strict=True))


def pack_matrix(matrix: np.ndarray) -> dict[str, Any]:
    """A binary matrix as JSON: hex rows (most significant bit first, padded to a whole number of hex digits), or
    zlib-compressed row-major bits in base64 above `HEX_MATRIX_MAX_BITS` entries."""
    bits = np.asarray(matrix, dtype=np.uint8) & 1
    rows, cols = (int(v) for v in bits.shape)
    if rows * cols <= HEX_MATRIX_MAX_BITS:
        width = (cols + 3) // 4
        pad = np.zeros((rows, -cols % 8), dtype=np.uint8)
        packed = np.packbits(np.hstack([pad, bits]), axis=1)
        return {"shape": [rows, cols], "encoding": "hex-rows", "rows": [row.tobytes().hex()[-width:] for row in packed]}
    data = zlib.compress(np.packbits(bits.reshape(-1)).tobytes(), 9)
    return {"shape": [rows, cols], "encoding": "zlib-base64", "data": base64.b64encode(data).decode("ascii")}


def unpack_matrix(record: dict[str, Any]) -> np.ndarray:
    """The matrix of a `pack_matrix` record."""
    rows, cols = record["shape"]
    if record["encoding"] == "hex-rows":
        out = np.zeros((rows, cols), dtype=np.uint8)
        for index, text in enumerate(record["rows"]):
            value = int(text, 16) if text else 0
            out[index] = [(value >> (cols - 1 - j)) & 1 for j in range(cols)]
        return out
    raw = zlib.decompress(base64.b64decode(record["data"]))
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: rows * cols].reshape(rows, cols)


def matrix_type(matrix: np.ndarray, k: int) -> str:
    """The block shape of a logical matrix `[[A, B], [C, D]]` in the `[LX; LZ]` basis: `identity`, `cx`
    (B = C = 0), `phase-z` (A = D = I, C = 0: X picks up Z, as S and CZ do), `phase-x` (A = D = I, B = 0),
    `hadamard` (A = D = 0) or `mixed`."""
    a, b, c, d = matrix[:k, :k], matrix[:k, k:], matrix[k:, :k], matrix[k:, k:]
    eye = np.eye(k, dtype=matrix.dtype)
    if np.array_equal(matrix, np.eye(2 * k, dtype=matrix.dtype)):
        return "identity"
    if not b.any() and not c.any():
        return "cx"
    if np.array_equal(a, eye) and np.array_equal(d, eye) and not c.any():
        return "phase-z"
    if np.array_equal(a, eye) and np.array_equal(d, eye) and not b.any():
        return "phase-x"
    if not a.any() and not d.any():
        return "hadamard"
    return "mixed"


def _automorphism_record(row: dict[str, Any], n: int) -> dict[str, Any]:
    return {
        "kind": "automorphism",
        "pauli_correction": _pauli_text(str(row["physical_pauli_correction"])),
        "single_qubit_cliffords": list(row["single_qubit_cliffords"]),
        "qubit_permutation": [int(q) for q in row["qubit_permutation"]],
    }


def _fold_record(row: dict[str, Any], n: int) -> dict[str, Any]:
    return {
        "kind": "fold",
        "plane": row["fold_plane"],
        "pauli_correction": _leading_pauli(row["physical_ops"], n),
        "frames": str(row["fold_frames"]),
        "qubit_permutation": [int(q) for q in row["qubit_permutation"]],
    }


def physical_circuit(record: dict[str, Any], n: int):
    """The Stim circuit of a saved physical generator."""
    if record["kind"] == "fold":
        return fold_circuit(n, record["pauli_correction"], record["qubit_permutation"], record["frames"])
    return automorphism_circuit(
        n, record["pauli_correction"], record["single_qubit_cliffords"], record["qubit_permutation"]
    )


def check_generator(
    checker: Checker, gid: str, physical: dict[str, Any], *, exported_ops: Any, stated: tuple[np.ndarray, list[int]]
) -> tuple[dict[str, Any], list[str]]:
    """One generator's record with its recomputed logical action, and what failed.

    `exported_ops` is the circuit AutKit exported for it (`None` for a bare permutation) and `stated` the matrix
    and signs AutKit states for its logical action (signs `None` when it states the matrix alone).
    """
    stim = _stim()
    problems: list[str] = []
    tableau = stim.Tableau.from_circuit(physical_circuit(physical, checker.n))
    if exported_ops is not None and tableau != stim.Tableau.from_circuit(_ops_circuit(exported_ops, checker.n)):
        problems.append(f"{gid}: the saved form differs from the exported circuit")
    action = checker.action(tableau)
    if not action["stabilizer_preserved"]:
        return {"id": gid, "physical": physical}, [*problems, f"{gid}: a stabilizer image is not a +1 stabilizer"]
    matrix, signs = stated
    if not np.array_equal(action["symplectic"], matrix):
        problems.append(f"{gid}: recomputed logical matrix differs from the stated one")
    if signs is not None and list(signs) != action["signs"]:
        problems.append(f"{gid}: recomputed logical signs differ from the stated ones")
    record = {
        "id": gid,
        "physical": physical,
        "logical": {
            "type": matrix_type(action["symplectic"], checker.k),
            "symplectic": pack_matrix(action["symplectic"]),
            "signs": "".join(str(s) for s in action["signs"]),
        },
    }
    return record, problems


# ---------------------------------------------------------------------------
# Published values
# ---------------------------------------------------------------------------

# Level (c), `(|G_c|, |L_c|)`. The bivariate bicycle rows are Table 8 of Sayginel et al., PRX Quantum 6, 030343
# (2025), found there for qubit permutations with Hadamards; its Section IX.3 gives the [[5,1,3]] order. The
# Steane and [[4,2,2]] values are those of the Magma code-table reference (`bench_gates.KNOWN_LOGICAL`).
PUBLISHED_LEVEL_C = {
    "bb_72_12_6": (864, 864),
    "bb_90_8_10": (360, 72),
    "bb_108_8_10": (216, 36),
    "bb_144_12_12": (288, 144),
    "five_qubit_5_1_3": (360, None),
    "steane_7_1_3": (1008, 6),
    "css_4_2_2": (144, 36),
}
# The logical image of the lattice shifts of the gross code: Cross, He, Rall and Yoder, arXiv:2407.18393,
# Section 4.3 (72 shifts, 36 logical actions).
PUBLISHED_SHIFT_IMAGE = {"bb_144_12_12": 36}


def shift_permutations(lattice: tuple[int, int]) -> list[list[int]]:
    """The two lattice shifts of a bivariate bicycle code as qubit permutations: `(i, j) -> (i + 1, j)` and
    `(i, j) -> (i, j + 1)` on both blocks, each indexed `i m + j`."""
    rows, cols = lattice
    size = rows * cols
    out = []
    for di, dj in ((1, 0), (0, 1)):
        # Qubit (i, j) receives the state of (i + di, j + dj).
        block = [((i + di) % rows) * cols + (j + dj) % cols for i in range(rows) for j in range(cols)]
        out.append([*block, *(size + q for q in block)])
    return out


# ---------------------------------------------------------------------------
# One code
# ---------------------------------------------------------------------------


def _stabilizer_rows(code: Any, kind: str) -> np.ndarray:
    if kind == "qpcm":
        return np.asarray(code, dtype=np.uint8)
    hx, hz = (np.asarray(m, dtype=np.uint8) for m in code)
    n = hx.shape[1]
    top = np.hstack([hx, np.zeros_like(hx)])
    return np.vstack([top, np.hstack([np.zeros((hz.shape[0], n), dtype=np.uint8), hz])])


def _scope(block: dict[str, Any]) -> str:
    """`certified` when the result's certificate proves the whole group of the action searched, else
    `uncertified`."""
    certificate = block.get("certificate") if isinstance(block.get("certificate"), dict) else {}
    proved = block.get("group_scope") == "full-code-group" or certificate.get("scope") in (
        "complete-code-automorphism-group",
        "complete-qubit-permutation-group",
    )
    return "certified" if proved else "uncertified"


def _logical(code: Any, case: Case, group: Any, automorphisms: Any, common: dict[str, Any]) -> dict[str, Any]:
    result, seconds = timed(
        autkit.find_logical_group, code, group=group, automorphisms=automorphisms, gates=None, **common
    )
    order = result.get("order") if result.get("status") == "ok" else None
    return {"result": result, "sec": seconds, "order": None if order is None else int(order)}


def _apm_order(
    code: Any, aut: dict[str, Any], basis: np.ndarray, folds: list[np.ndarray], threads: int
) -> dict[str, Any]:
    """The order of level (d) of a dihedral affine permutation code from its SL_2 structure, when verified
    (`benchmarking/_apm_structure.py`; the caller has checked that the fold search covered every class)."""
    from autkit.quantum.css_actions import css_actions  # logical actions of arbitrary elements, at any k
    from benchmarking._apm_structure import fold_group_structure, group_structure

    hx, hz = code
    n = int(hx.shape[1])
    generators = [np.asarray(g, dtype=np.int64) for g in aut["automorphisms"]["generators"]]
    structure = group_structure(generators, n)
    if not structure["dihedral"] or not folds:
        return {"order": None, "method": "not determined"}
    engine = css_actions(_stabilizer_rows(code, "css"), basis, threads=threads)
    actions = engine.automorphism_actions([structure["translation"], structure["reflection"], *generators])
    uacts = [np.asarray(g["uact"], dtype=np.uint8) for g in actions["generators"]]
    found = fold_group_structure(uacts[0], uacts[1], uacts[2:], folds)
    if not found["verified"]:
        return {"order": None, "method": f"structure not verified: {found.get('failed')}"}
    ring = f"F2[x]/({found['minimal_polynomial']})"
    return {"order": int(found["order"]), "method": f"structure-verified: SL_2({ring})", "m": structure["m"]}


def run_case(
    case: Case, *, threads: int, seed: int, closure_limit: int, timeout_sec: float | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One code: the four levels, the checks and the reference record of its generators. `timeout_sec` is the
    deadline of each AutKit call (`None`: no deadline)."""
    code = case.loader()
    stabilizers = _stabilizer_rows(code, case.kind)
    n = int(stabilizers.shape[1] // 2)
    common = {"kind": case.kind, "seed": seed, "threads": threads, "timeout_sec": timeout_sec}
    options = ROWS_ONLY if case.rows_only else {}
    problems: list[str] = []
    row: dict[str, Any] = {"code": case.name, "group": case.group, "n": n, "problems": problems}

    # One untimed call per option set and process on another code, as the other benchmarks do.
    warm_up(n, **common, **options)
    warm_up(n, search_encoding="qubit_permutation", **common, **options)
    aut_c, sec_c = timed(autkit.find_code_automorphisms, code, **common, **options)
    aut_b, sec_b = timed(autkit.find_code_automorphisms, code, search_encoding="qubit_permutation", **common, **options)
    for level, result in (("b", aut_b), ("c", aut_c)):
        if result["status"] != "ok":
            problems.append(f"level ({level}) automorphism search: {result['status']}")
    if problems:
        return row | {"ok": False}, {}
    gates, sec_gates = timed(autkit.find_code_gates, code, families=FAMILIES, automorphisms=aut_c, **common)
    if gates["status"] != "ok":
        problems.append(f"find_code_gates: {gates['status']} {gates.get('errors')}")
        return row | {"ok": False}, {}
    blocks = gates["gates"]
    k = int(gates["code"]["k"])
    lx, lz = _basis_rows(blocks["fold"]["logical_basis"])
    if any(blocks[f]["logical_basis"] != blocks["fold"]["logical_basis"] for f in FAMILIES):
        problems.append("the gate families report different logical bases")
    checker = Checker(stabilizers, lx, lz)

    # Logical groups: (a), (c) and (d) reuse the gate result; (b) is the permutation result on the 3n axes.
    perms_b = [np.asarray(g, dtype=np.int64)[:n] for g in aut_b["automorphisms"]["generators"]]
    tripled_b = np.asarray([np.concatenate([p, p + n, p + 2 * n]) for p in perms_b], dtype=np.int64).reshape(-1, 3 * n)
    logical = {
        "a": _logical(code, case, ["transversal-clifford"], gates, common),
        "c": _logical(code, case, "automorphism", gates, common),
        "d": _logical(code, case, list(FAMILIES), gates, common),
    }
    if len(perms_b):
        logical["b"] = _logical(code, case, "automorphism", tripled_b, common)
    else:
        logical["b"] = {"result": {"status": "ok", "logical_actions": [], "abelian": True}, "sec": 0.0, "order": 1}
    clifford = _logical(code, case, "clifford", gates, common)
    if clifford["order"] != logical["d"]["order"]:
        problems.append(f"group='clifford' order {clifford['order']} != family selection {logical['d']['order']}")

    # Generator records, each checked again.
    records: dict[str, list[dict[str, Any]]] = {"a": [], "b": [], "c": [], "fold": []}
    matrices: dict[str, list[np.ndarray]] = {"a": [], "b": [], "c": [], "fold": []}
    check_started = time.perf_counter()

    def add(level: str, gid: str, physical: dict[str, Any], exported: Any, stated: tuple[Any, Any]) -> None:
        record, found = check_generator(checker, gid, physical, exported_ops=exported, stated=stated)
        problems.extend(found)
        records[level].append(record)
        if "logical" in record:
            matrices[level].append(unpack_matrix(record["logical"]["symplectic"]))

    for level, family, build in (
        ("a", "transversal-clifford", _automorphism_record),
        ("c", "swap-transversal", _automorphism_record),
        ("fold", "fold", _fold_record),
    ):
        for gate in blocks[family]["gates"]:
            add(level, str(gate["id"]), build(gate, n), gate["physical_ops"], circuit_action(gate["logical_ops"], k))
    stated_b = [np.asarray(g["uact"], dtype=np.uint8) for g in logical["b"]["result"].get("logical_actions") or []]
    if len(stated_b) != len(perms_b):
        problems.append("level (b): find_logical_group returned no logical action for some permutation")
    for index, (perm, matrix) in enumerate(zip(perms_b, stated_b, strict=False)):
        physical = {
            "kind": "automorphism",
            "pauli_correction": "I" * n,
            "single_qubit_cliffords": ["I"] * n,
            # A generator array sends point j to perm[j]; the saved form names the qubit each qubit receives.
            "qubit_permutation": [int(q) for q in np.argsort(perm)],
        }
        add("b", f"qubit-permutation:{index}", physical, None, (matrix, None))
    check_sec = time.perf_counter() - check_started

    # Orders again: SymPy on the 3n axes for (a) to (c), a listed group for small logical images.
    tripled = {
        "a": [g["physical"] for g in records["a"]],
        "c": [g["physical"] for g in records["c"]],
    }
    orders = {
        "a": int(blocks["transversal-clifford"]["order"]),
        "b": int(aut_b["automorphisms"]["order_int"]),
        "c": int(aut_c["automorphisms"]["order_int"]),
    }
    recount = {"b": sympy_order([[*p, *(p + n), *(p + 2 * n)] for p in perms_b], 3 * n)}
    for level in ("a", "c"):
        recount[level] = sympy_order(_axis_permutations(tripled[level], n), 3 * n)
    problems.extend(
        f"level ({level}): SymPy order {recount[level]} != AutKit order {orders[level]}"
        for level in ("a", "b", "c")
        if recount[level] != orders[level]
    )
    generating = {"a": matrices["a"], "b": matrices["b"], "c": matrices["c"]}
    generating["d"] = [*matrices["c"], *matrices["a"], *matrices["fold"]]
    listed: dict[str, int | None] = {}
    for level in LEVELS:
        listed[level] = closure_order(generating[level], closure_limit) if k else 1
        have = logical[level]["order"]
        if listed[level] is not None and have is not None and listed[level] != have:
            problems.append(f"level ({level}): listed logical order {listed[level]} != AutKit order {have}")

    method_d = "find_logical_group"
    order_d = logical["d"]["order"]
    sec_structure = 0.0
    if order_d is None and case.group == "apm" and blocks["fold"]["derived_search_complete"]:
        apm, sec_structure = timed(_apm_order, code, aut_c, np.vstack([lx, lz]), matrices["fold"], threads)
        order_d, method_d = apm["order"], apm["method"]
    if any(logical[level]["order"] is None for level in ("a", "b", "c")) or order_d is None:
        problems.append("a logical order is undecided")
    logical_orders = {**{level: logical[level]["order"] for level in ("a", "b", "c")}, "d": order_d}
    for small, large in (("a", "c"), ("b", "c"), ("c", "d")):
        if logical_orders[small] and logical_orders[large] and logical_orders[large] % logical_orders[small]:
            problems.append(f"|L_{small}| does not divide |L_{large}|")
    if orders["c"] % (orders["a"] * orders["b"]):
        problems.append("|G_a| |G_b| does not divide |G_c|")

    # Published values, and the lattice shifts of a bivariate bicycle code.
    published = PUBLISHED_LEVEL_C.get(case.name)
    if published is not None:
        row["published_c"] = f"{published[0]}/{published[1] if published[1] is not None else '-'}"
        if published[0] != orders["c"] or (published[1] is not None and published[1] != logical_orders["c"]):
            problems.append(f"level (c) {orders['c']}/{logical_orders['c']} differs from the published {published}")
    if case.lattice is not None:
        shifts = []
        for index, perm in enumerate(shift_permutations(case.lattice)):
            physical = {
                "kind": "automorphism",
                "pauli_correction": "I" * n,
                "single_qubit_cliffords": ["I"] * n,
                "qubit_permutation": perm,
            }
            action = checker.action(_stim().Tableau.from_circuit(physical_circuit(physical, n)))
            if not action["stabilizer_preserved"]:
                problems.append(f"lattice shift {index} does not preserve the stabilizer group")
            else:
                shifts.append(action["symplectic"])
        row["shift_order"] = sympy_order(shift_permutations(case.lattice), n)
        row["shift_logical_order"] = closure_order(shifts, closure_limit) if len(shifts) == 2 else None
        expected = PUBLISHED_SHIFT_IMAGE.get(case.name)
        if expected is not None:
            row["published_shift_image"] = expected
            if row["shift_logical_order"] != expected:
                problems.append(f"shift image {row['shift_logical_order']} differs from the published {expected}")

    fold = blocks["fold"]
    full = full_clifford_order(k) if k else 1
    scope_c = _scope(aut_c["automorphisms"])
    scopes = {
        "a": scope_c,
        "b": _scope(aut_b["automorphisms"]),
        "c": scope_c,
        # Nothing lies above Sp(2k,2); otherwise the fold search covers AutKit's frame rules only.
        "d": "certified" if order_d == full else "uncertified",
    }
    types = {
        level: sorted({unpack_and_type(g, k) for g in records[key]})
        for level, key in (("a", "a"), ("b", "b"), ("c", "c"), ("fold", "fold"))
    }
    row.update(
        k=k,
        **{f"order_{level}": orders[level] for level in ("a", "b", "c")},
        **{f"logical_{level}": logical_orders[level] for level in LEVELS},
        **{f"scope_{level}": scopes[level] for level in LEVELS},
        **{f"types_{level}": " ".join(types[level]) for level in ("a", "b", "c")},
        types_fold=" ".join(types["fold"]),
        qubit_image_order=orders["c"] // orders["a"],
        fold_gates=int(fold["count"]),
        fold_classes=int(fold["candidate_involution_count"]),
        fold_search_complete=bool(fold["derived_search_complete"]),
        fold_planes=" ".join(sorted({str(g["fold_plane"]) for g in fold["gates"]})),
        **{f"structure_{level}": logical_structure(generating[level], k) for level in LEVELS},
        logical_d_method=method_d,
        full_clifford=order_d == full,
        abelian_c=logical["c"]["result"].get("abelian"),
        abelian_d=logical["d"]["result"].get("abelian"),
        generators=sum(len(records[key]) for key in records),
        listed_orders=sum(value is not None for value in listed.values()),
        sec_b=sec_b,
        sec_c=sec_c,
        sec_gates=sec_gates,
        sec_logical=sum(logical[level]["sec"] for level in LEVELS),
        sec_structure=sec_structure,
        sec_checks=check_sec,
    )
    row["sec_total"] = sum(row[f"sec_{part}"] for part in ("b", "c", "gates", "logical", "structure"))
    row["ok"] = not problems
    reference = {
        "code": case.name,
        "source": case.source,
        "kind": case.kind,
        "n": n,
        "k": k,
        "stabilizer_rowspace_sha256": gates["code"]["stabilizer_rowspace_sha256"],
        "stabilizers_sha256": hashlib.sha256(np.packbits(stabilizers).tobytes()).hexdigest(),
        "logical_basis": {"lx": pack_matrix(lx), "lz": pack_matrix(lz)},
        "levels": {
            "a": {"physical_order": str(orders["a"]), "logical_order": _text(logical_orders["a"])},
            "b": {"physical_order": str(orders["b"]), "logical_order": _text(logical_orders["b"])},
            "c": {"physical_order": str(orders["c"]), "logical_order": _text(logical_orders["c"])},
            "d": {
                "fold_gates": int(fold["count"]),
                "logical_order": _text(order_d),
                "logical_order_from": method_d,
                "generators": "levels a and c with the fold generators",
            },
        },
        "scopes": scopes,
        "generators": {
            "a": records["a"],
            "b": records["b"],
            "c": records["c"],
            "fold": records["fold"],
        },
    }
    return row, reference


def _text(value: int | None) -> str | None:
    return None if value is None else str(value)


def unpack_and_type(record: dict[str, Any], k: int) -> str:
    return str(record["logical"]["type"]) if "logical" in record else "invalid"


# The six single-qubit Cliffords modulo Paulis as permutations of the axes (X, Z, Y): the image axis of each.
_AXIS_IMAGES = {"I": (0, 1, 2), "H": (1, 0, 2), "S": (2, 1, 0), "HS": (2, 0, 1), "SH": (1, 2, 0), "HSH": (0, 2, 1)}


def _axis_permutations(records: Sequence[dict[str, Any]], n: int) -> list[list[int]]:
    """Saved automorphisms as permutations of the 3n Pauli axes (point `a n + q` is axis `a` of qubit `q`), for
    the SymPy order. The Clifford of qubit `q` sends its axis `a` to an axis of the qubit that receives `q`."""
    out = []
    for record in records:
        receives = np.argsort(np.asarray(record["qubit_permutation"], dtype=np.int64))
        images = [0] * (3 * n)
        for qubit, label in enumerate(record["single_qubit_cliffords"]):
            for axis, image in enumerate(_AXIS_IMAGES[label]):
                images[axis * n + qubit] = image * n + int(receives[qubit])
        out.append(images)
    return out


# ---------------------------------------------------------------------------
# Calibration of the sign convention
# ---------------------------------------------------------------------------


def calibrate() -> list[str]:
    """Check the signed logical action on [[15,1,3]]: S on a weight-7 logical-X support and S on every qubit act
    as logical S-dagger, and S on a weight-8 X-check support acts as the identity. Returns what failed."""
    stim = _stim()
    hx, hz = reed_muller_15()
    ones = np.ones(15, dtype=np.uint8)
    lx = np.concatenate([ones, np.zeros(15, dtype=np.uint8)])[None, :]
    lz = np.concatenate([np.zeros(15, dtype=np.uint8), ones])[None, :]
    checker = Checker(_stabilizer_rows((hx, hz), "css"), lx, lz)
    s_dagger = (np.asarray([[1, 1], [0, 1]], dtype=np.uint8), [1, 0])
    identity = (np.eye(2, dtype=np.uint8), [0, 0])
    supports = {
        "S on a weight-7 logical-X support": (1 - hx[0], s_dagger),
        "S on a weight-8 X-check support": (hx[0], identity),
        "S on all 15 qubits": (ones, s_dagger),
    }
    failed = []
    for name, (support, (matrix, signs)) in supports.items():
        circuit = _ops_circuit([("s", int(q)) for q in np.flatnonzero(support)], 15)
        action = checker.action(stim.Tableau.from_circuit(circuit))
        if not action["stabilizer_preserved"]:
            failed.append(f"{name}: does not preserve the stabilizer group")
        elif not np.array_equal(action["symplectic"], matrix) or action["signs"] != signs:
            failed.append(f"{name}: logical action {action['symplectic'].tolist()} signs {action['signs']}")
    return failed


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _order_plain(value: int | None) -> str:
    return str(format_large_order(value, threshold=10**7))


COLUMNS = [
    "code",
    "n",
    "k",
    "order_a",
    "logical_a",
    "order_b",
    "logical_b",
    "order_c",
    "logical_c",
    "scope_c",
    "fold_gates",
    "logical_d",
    "scope_d",
    "full_clifford",
    "generators",
    "sec_total",
    "sec_checks",
    "ok",
]


def write_reference(directory: Path, reference: dict[str, Any]) -> int:
    """Write one code's generators as compact JSON (one generator per line) and return the file size."""
    directory.mkdir(parents=True, exist_ok=True)
    head = {key: value for key, value in reference.items() if key != "generators"}
    lines = [json.dumps(head, separators=(",", ":"))[:-1] + ',"generators":{']
    levels = list(reference["generators"])
    for index, level in enumerate(levels):
        items = ",\n".join(json.dumps(g, separators=(",", ":")) for g in reference["generators"][level])
        lines.append(f'"{level}":[\n{items}\n]' + ("," if index + 1 < len(levels) else ""))
    lines.append("}}")
    path = directory / f"{reference['code']}.json"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.loads(path.read_text(encoding="utf-8"))
    return path.stat().st_size


LEVEL_COLUMNS = [
    "code",
    "n",
    "k",
    *(f"{name}_{level}" for level in ("a", "b", "c") for name in ("order", "logical", "scope", "structure", "types")),
    "qubit_image_order",
    "fold_classes",
    "fold_gates",
    "fold_planes",
    "types_fold",
    "fold_search_complete",
    "logical_d",
    "scope_d",
    "structure_d",
    "logical_d_method",
    "full_clifford",
    "published_c",
    "shift_order",
    "shift_logical_order",
    "published_shift_image",
    "generators",
]


def write_levels(directory: Path, rows: list[dict[str, Any]]) -> None:
    """The four levels of every code as `levels.csv`: orders, scopes and structures, without timings."""
    write_csv(directory / "levels.csv", [{column: row.get(column) for column in LEVEL_COLUMNS} for row in rows])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", action="append", default=[], help="restrict to named codes (repeatable)")
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        choices=sorted({case.group for case in CASES}),
        help="restrict to a panel group (repeatable): small, bb (bivariate bicycle) or apm (affine permutation)",
    )
    parser.add_argument("--threads", type=int, default=1, help="worker threads of every AutKit call (default 1)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--closure-limit",
        type=int,
        default=100_000,
        help="list logical groups of at most this many elements to recount their order",
    )
    parser.add_argument(
        "--timeout-sec", type=float, default=0.0, help="deadline of each AutKit call in seconds; 0 = none (default)"
    )
    parser.add_argument("--calibrate", action="store_true", help="check the sign convention on [[15,1,3]] first")
    parser.add_argument("--reference-dir", default=None, help="write <code>.json with every generator here")
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/fold_gates_<stamp>")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    names = {case.name for case in CASES}
    unknown = set(args.code) - names
    if unknown:
        raise SystemExit(f"unknown code(s): {', '.join(sorted(unknown))}; known: {', '.join(sorted(names))}")
    if args.threads < 1:
        raise SystemExit("--threads must be at least 1")
    if args.calibrate:
        failed = calibrate()
        if failed:
            print("\n".join(f"FAIL calibration: {line}" for line in failed))
            return 1
        print("calibration: the three [[15,1,3]] phase facts hold")
    directory = out_dir(args.out_dir, "fold_gates")
    rows = []
    sizes: dict[str, int] = {}
    for case in CASES:
        if (args.code and case.name not in args.code) or (args.group and case.group not in args.group):
            continue
        row, reference = run_case(
            case,
            threads=args.threads,
            seed=args.seed,
            closure_limit=args.closure_limit,
            timeout_sec=args.timeout_sec or None,
        )
        if reference and args.reference_dir:
            sizes[case.name] = write_reference(Path(args.reference_dir), reference)
            row["reference_bytes"] = sizes[case.name]
        print(json.dumps({key: value for key, value in row.items() if key != "problems"}), flush=True)
        rows.append(row)
    settings = {**vars(args), "families": list(FAMILIES), "rows_only_options": ROWS_ONLY}
    host = host_info()
    write_json(directory / "results.json", {"host": host, "settings": settings, "rows": rows})
    write_csv(directory / "results.csv", [{k: v for k, v in row.items() if k != "problems"} for row in rows])
    (directory / "summary.md").write_text(markdown_table(rows, COLUMNS))
    print()
    shown = [c for c in COLUMNS if c.startswith(("order_", "logical_"))]
    print(markdown_table([{**row, **{c: _order_plain(row.get(c)) for c in shown}} for row in rows], COLUMNS))
    for row in rows:
        if not row["ok"]:
            print(f"FAIL {row['code']}: {row['problems']}")
    if sizes:
        print(f"reference: {sum(sizes.values())} bytes in {len(sizes)} files under {args.reference_dir}")
        if len(rows) == len(CASES):  # a partial run leaves the table of every code as it is
            write_levels(Path(args.reference_dir), rows)
    print(f"results: {directory}")
    return 0 if rows and all(row["ok"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
