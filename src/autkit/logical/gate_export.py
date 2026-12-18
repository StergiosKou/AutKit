"""Export gate actions and circuits in the selected file formats."""

from __future__ import annotations

import contextlib
import functools
import math
import pickle
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from .._choices import DEFAULT_EXPORT_FORMATS as DEFAULT_EXPORT_FORMATS
from .._choices import EXPORT_FORMATS as EXPORT_FORMATS
from .._code_spec import CodeSpec
from ..automorphism._value_contract import normalize_json_value
from ..quantum.circuits import local_clifford_swap_ops
from ..quantum.pauli_tableau import (
    LOCAL_CLIFFORD_LABEL_OPS,
    _angle_to_qasm_expr,
    _clifford_circuit_signs,
    _ops_to_qasm_line,
    blocks_from_clifford_labels,
    clifford_labels,
    clifford_phase_gate_name,
    ops_to_symplectic,
    plane_gate_stim_instruction,
    sym2swaps,
)
from ..runtime._artifact_io import write_json, write_text

# The gate-row fields a record carries at its top level; the others go to `details`.
_RECORD_KEYS = frozenset({"id", "physical_ops", "logical_ops"})

# The circuit label of each family in the circuit text and Stim files.
_FAMILY_LABELS = {
    "swap-transversal": "automorphism",
    "fold": "fold-transversal",
    "diagonal": "diagonal",
    "transversal-clifford": "transversal Clifford",
    "two-block-cx": "two-block",
    "depth-one": "depth-one",
}

# An ASCII diagram is drawn up to this many cells (qubits x gates).
_ASCII_DIAGRAM_CELL_BUDGET = 250_000

_QELIB1_GATE_ORDER = (
    "u3", "u2", "u1", "p", "id", "cx", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
    "rx", "ry", "rz", "cz", "cy", "swap", "ch", "crz", "cu1", "cp", "ccx",
)  # fmt: skip

_QELIB1_GATE_DEFS = {
    "u3": "gate u3(theta,phi,lambda) q { U(theta,phi,lambda) q; }",
    "u2": "gate u2(phi,lambda) q { U(pi/2,phi,lambda) q; }",
    "u1": "gate u1(lambda) q { U(0,0,lambda) q; }",
    "p": "gate p(lambda) q { u1(lambda) q; }",
    "id": "gate id a { U(0,0,0) a; }",
    "cx": "gate cx a,b { CX a,b; }",
    "x": "gate x a { u3(pi,0,pi) a; }",
    "y": "gate y a { u3(pi,pi/2,pi/2) a; }",
    "z": "gate z a { u1(pi) a; }",
    "h": "gate h a { u2(0,pi) a; }",
    "s": "gate s a { u1(pi/2) a; }",
    "sdg": "gate sdg a { u1(-pi/2) a; }",
    "t": "gate t a { u1(pi/4) a; }",
    "tdg": "gate tdg a { u1(-pi/4) a; }",
    "rx": "gate rx(theta) a { u3(theta,-pi/2,pi/2) a; }",
    "ry": "gate ry(theta) a { u3(theta,0,0) a; }",
    "rz": "gate rz(phi) a { u1(phi) a; }",
    "cz": "gate cz a,b { h b; cx a,b; h b; }",
    "cy": "gate cy a,b { sdg b; cx a,b; s b; }",
    "swap": "gate swap a,b { cx a,b; cx b,a; cx a,b; }",
    "ch": "gate ch a,b { h b; sdg b; cx a,b; h b; t b; cx a,b; t b; h b; s b; x b; s a; }",
    "crz": "gate crz(lambda) a,b { u1(lambda/2) b; cx a,b; u1(-lambda/2) b; cx a,b; }",
    "cu1": "gate cu1(lambda) a,b { u1(lambda/2) a; cx a,b; u1(-lambda/2) b; cx a,b; u1(lambda/2) b; }",
    "cp": "gate cp(lambda) a,b { cu1(lambda) a,b; }",
    "ccx": (
        "gate ccx a,b,c { h c; cx b,c; tdg c; cx a,c; t c; cx b,c; tdg c; "
        "cx a,c; t b; t c; h c; cx a,b; t a; tdg b; cx a,b; }"
    ),
}

_QELIB1_GATE_DEPS = {
    "p": ("u1",),
    "x": ("u3",),
    "y": ("u3",),
    "z": ("u1",),
    "h": ("u2",),
    "s": ("u1",),
    "sdg": ("u1",),
    "t": ("u1",),
    "tdg": ("u1",),
    "rx": ("u3",),
    "ry": ("u3",),
    "rz": ("u1",),
    "cz": ("h", "cx"),
    "cy": ("sdg", "cx", "s"),
    "swap": ("cx",),
    "ch": ("h", "sdg", "cx", "t", "x", "s"),
    "crz": ("u1", "cx"),
    "cu1": ("u1", "cx"),
    "cp": ("cu1",),
    "ccx": ("h", "cx", "t", "tdg"),
}


def _qelib1_definitions(body: Sequence[str]) -> str:
    """The qelib1 gate definitions the QASM statements in `body` use, in dependency order."""
    used = {"u3", "u2", "u1", "cx"}
    for line in body:
        # Plane gates lower to several statements on one line.
        for statement in line.split(";"):
            match = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*(?:\(|q\[)", statement)
            if match is not None:
                used.add(match.group(1).lower())
    stack = list(used)
    while stack:
        for dep in _QELIB1_GATE_DEPS.get(stack.pop(), ()):
            if dep not in used:
                used.add(dep)
                stack.append(dep)
    return "\n".join(_QELIB1_GATE_DEFS[gate] for gate in _QELIB1_GATE_ORDER if gate in used) + "\n"


def ops_to_qasm(ops: Sequence[Sequence[object]], *, n_qubits: int, label: str) -> str:
    """A standalone OpenQASM 2.0 program (qelib1 definitions inlined) for a gate list."""
    body = [_ops_to_qasm_line(tuple(op)) for op in ops]
    lines = ["OPENQASM 2.0;", _qelib1_definitions(body), f"qreg q[{int(n_qubits)}];"]
    if not body:
        lines.append(f"// identity {label} circuit")
    return "\n".join(lines + body) + "\n"


def _phase_label(angle: float, *, controlled: bool) -> str:
    """The diagram label of a phase rotation: a gate name for the common angles."""
    theta = math.fmod(float(angle), 2.0 * math.pi) % (2.0 * math.pi)
    names = ((math.pi, "Z"), (math.pi / 2, "S"), (3 * math.pi / 2, "Sdg"), (math.pi / 4, "T"), (7 * math.pi / 4, "Tdg"))
    for value, name in names:
        if abs(theta - value) < 1e-9:
            return ("C" + name) if controlled else name
    return ("CP" if controlled else "P") + f"({_angle_to_qasm_expr(float(angle))})"


def _diagram_column(op: tuple[object, ...], n_qubits: int) -> list[str]:
    """One fixed-width ASCII column of a circuit diagram."""
    gate = str(op[0]).lower()
    phase = gate in ("u1", "p", "cu1", "cp")
    label = _phase_label(_num(op[1]), controlled=gate in ("cu1", "cp")) if phase else gate.upper()
    width = max(5, len(label) + 2)
    cells = ["-" * width] * n_qubits

    def boxed(text: str) -> str:
        return "[" + text.center(width - 2) + "]"

    def marker(symbol: str) -> str:
        return "-" * ((width - 1) // 2) + symbol + "-" * (width - (width - 1) // 2 - 1)

    if gate in ("u1", "p"):
        cells[int(_num(op[2]))] = boxed(label)
    elif gate in ("cu1", "cp"):
        control, target = int(_num(op[2])), int(_num(op[3]))
        cells[control] = marker("@")
        cells[target] = boxed(label)
    elif gate == "swap":
        cells[int(_num(op[1]))] = cells[int(_num(op[2]))] = marker("x")
    elif gate in ("cx", "cz"):
        cells[int(_num(op[1]))] = marker("@")
        cells[int(_num(op[2]))] = boxed({"cx": "X", "cz": "Z"}[gate])
    elif gate == "ccx":
        cells[int(_num(op[1]))] = cells[int(_num(op[2]))] = marker("@")
        cells[int(_num(op[3]))] = boxed("X")
    else:
        for q in op[1:]:
            cells[int(_num(q))] = boxed(label)
    return cells


def _num(value: object) -> float:
    """A gate-tuple entry (a qubit index or an angle) as a float."""
    return float(cast(float, value))


def ops_to_text(ops: Sequence[Sequence[object]], *, n_qubits: int, label: str) -> str:
    """An ASCII circuit diagram of a gate list, or a summary for a very large circuit."""
    clean = [tuple(op) for op in ops]
    if not clean:
        return f"Identity {label} circuit on {int(n_qubits)} qubits.\n"
    if int(n_qubits) * len(clean) > _ASCII_DIAGRAM_CELL_BUDGET:
        return (
            f"{label} circuit\n\nqubits: {int(n_qubits)}\ngate_count: {len(clean)}\n"
            "The gate sequence is in the matching QASM file.\n"
        )
    width = len(str(max(0, int(n_qubits) - 1)))
    rows = [f"q[{q:>{width}}]: " for q in range(int(n_qubits))]
    for op in clean:
        for q, cell in enumerate(_diagram_column(op, int(n_qubits))):
            rows[q] += cell + " "
    return "\n".join([f"{label} circuit", "", *rows]).rstrip() + "\n"


def _stim_instruction(op: tuple[object, ...]) -> str | None:
    """One Clifford operation as a Stim instruction (`None` for an identity phase); raises outside Stim's gates."""
    gate = str(op[0]).lower()
    if gate in ("x", "y", "z", "h", "s"):
        return f"{gate.upper()} {int(_num(op[1]))}"
    if gate == "sdg":
        return f"S_DAG {int(_num(op[1]))}"
    plane = plane_gate_stim_instruction(op)
    if plane is not None:
        return plane
    if gate in ("cx", "cz", "swap"):
        return f"{gate.upper()} {int(_num(op[1]))} {int(_num(op[2]))}"
    if gate in ("u1", "p", "cu1", "cp"):
        controlled = gate in ("cu1", "cp")
        name = clifford_phase_gate_name(_num(op[1]), controlled=controlled)
        if name is None:
            return None
        return f"{name} " + " ".join(str(int(_num(q))) for q in op[2:])
    raise ValueError(f"{gate} is not a Stim Clifford gate")


def ops_to_stim(ops: Sequence[Sequence[object]], *, n_qubits: int, label: str) -> str:
    """A Stim circuit for a Clifford gate list; raises `ValueError` for a gate outside Stim's set."""
    lines = [f"# autkit: {label}", f"# qubits: {int(n_qubits)}"]
    lines += [f"QUBIT_COORDS({q}, 0) {q}" for q in range(int(n_qubits))]
    if not ops:
        lines.append("# identity circuit")
    for op in ops:
        instruction = _stim_instruction(tuple(op))
        if instruction is not None:
            lines.append(instruction)
    return "\n".join(lines) + "\n"


def resolve_export_formats(formats: Sequence[str] | None) -> tuple[str, ...]:
    """The selected file formats, in `EXPORT_FORMATS` order; `None` is `DEFAULT_EXPORT_FORMATS`.

    Raises:
        ValueError: An unknown format or an empty selection.
    """
    if formats is None:
        return DEFAULT_EXPORT_FORMATS
    selected = {formats} if isinstance(formats, str) else {str(name) for name in formats}
    unknown = sorted(selected.difference(EXPORT_FORMATS))
    if unknown:
        raise ValueError(f"unknown export format {unknown[0]!r}; choose from: {', '.join(EXPORT_FORMATS)}")
    if not selected:
        raise ValueError(f"export_formats selects no format; choose from: {', '.join(EXPORT_FORMATS)}")
    return tuple(name for name in EXPORT_FORMATS if name in selected)


def _clifford_ops(ops: Sequence[Sequence[object]]) -> list[tuple[object, ...]] | None:
    """`ops` with each Clifford-angle phase gate written as `z`/`s`/`sdg`/`cz`; `None` for a non-Clifford gate."""
    out: list[tuple[object, ...]] = []
    for raw in ops:
        op = tuple(raw)
        gate = str(op[0]).lower()
        if gate in ("u1", "p", "cu1", "cp"):
            try:
                name = clifford_phase_gate_name(_num(op[1]), controlled=gate in ("cu1", "cp"))
            except ValueError:
                return None
            if name is not None:
                out.append((name.lower().replace("s_dag", "sdg"), *(int(_num(q)) for q in op[2:])))
        elif gate in ("t", "tdg", "ccx"):
            return None
        else:
            out.append(op)
    return out


def _signed_action(ops: Sequence[Sequence[object]], n_qubits: int) -> tuple[np.ndarray, np.ndarray] | None:
    """`(symplectic, signs)` of a Clifford circuit, or `None` for a non-Clifford one.

    Row `i` of `symplectic` is the `[X|Z]` image of basis Pauli `i`
    (`X_0..X_{n-1}`, then `Z_0..Z_{n-1}`), and `signs[i]` is `1` when the
    circuit maps that Pauli to minus the Hermitian Pauli of row `i`.
    """
    clifford = _clifford_ops(ops)
    if clifford is None:
        return None
    symplectic = ops_to_symplectic(clifford, n_qubits=n_qubits).astype(np.uint8)
    return symplectic, (_clifford_circuit_signs(clifford, n_qubits) // 2).astype(np.uint8)


# The single-qubit Clifford gates a local-Clifford permutation circuit is tracked through wire by wire.
_LOCAL_GATES = frozenset({"x", "y", "z", "h", "s", "sdg", "sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag"})

# A single-qubit Clifford up to global phase: the `[x z]` bits of the images
# of X and Z, then the sign bit of each image.
_LocalState = tuple[int, int, int, int, int, int]
_IDENTITY_STATE: _LocalState = (1, 0, 0, 1, 0, 0)
# One circuit of each state reached so far.
_STATE_CIRCUITS: dict[_LocalState, tuple[str, ...]] = {_IDENTITY_STATE: ()}


def _one_qubit_state(gates: tuple[str, ...]) -> _LocalState:
    """The state of a one-qubit Clifford circuit, from the same tableau routines as a whole circuit."""
    ops = [(gate, 0) for gate in gates]
    (a, b), (c, d) = ops_to_symplectic(ops, n_qubits=1).tolist()
    sign_x, sign_z = (_clifford_circuit_signs(ops, 1) // 2).tolist()
    return int(a), int(b), int(c), int(d), int(sign_x), int(sign_z)


@functools.cache
def _local_step(state: _LocalState, gate: str) -> _LocalState:
    """The state after one more single-qubit gate (24 states, so the table stays small)."""
    circuit = (*_STATE_CIRCUITS[state], gate)
    following = _one_qubit_state(circuit)
    _STATE_CIRCUITS.setdefault(following, circuit)
    return following


@functools.cache
def _label_signs(label: str) -> tuple[int, int]:
    """The image signs of X and Z under the circuit of a local-Clifford label."""
    return _one_qubit_state(LOCAL_CLIFFORD_LABEL_OPS[label])[4:]


def _local_permutation_parts(
    ops: Sequence[tuple[object, ...]], n_qubits: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """`(qubit_permutation, blocks, signs)` of a circuit of single-qubit Cliffords and SWAPs, else `None`.

    A gate on a wire acts on the qubit the SWAPs so far moved there, so the
    circuit is one single-qubit Clifford per input qubit followed by the
    permutation, tracked in O(1) per gate. The values are those
    `sym2swaps` and `_clifford_circuit_signs` give for the whole circuit:
    `blocks[q]` holds the images of `X_q` and `Z_q`, which sit on the wire
    `w` with `qubit_permutation[w] == q`, and `signs` is in `[X | Z]` row
    order.
    """
    n = int(n_qubits)
    wire_qubit = list(range(n))
    states = [_IDENTITY_STATE] * n
    for op in ops:
        if not op:
            continue
        gate = str(op[0]).lower()
        if gate == "swap" and len(op) == 3:
            a, b = int(_num(op[1])), int(_num(op[2]))
            wire_qubit[a], wire_qubit[b] = wire_qubit[b], wire_qubit[a]
        elif gate in _LOCAL_GATES and len(op) == 2:
            qubit = wire_qubit[int(_num(op[1]))]
            states[qubit] = _local_step(states[qubit], gate)
        else:
            return None
    table = np.asarray(states, dtype=np.uint8).reshape(n, 6)
    signs = np.concatenate([table[:, 4], table[:, 5]])
    return np.asarray(wire_qubit, dtype=np.int64), table[:, :4].reshape(n, 2, 2).astype(np.int8), signs


_PAULI_LETTERS = np.frombuffer(b"IZXY", dtype=np.uint8)


def _pauli_letters(x: np.ndarray, z: np.ndarray) -> str:
    """The `IXYZ` string of a Pauli given its `x` and `z` bits."""
    index = 2 * (np.asarray(x, dtype=np.int64) & 1) + (np.asarray(z, dtype=np.int64) & 1)
    return _PAULI_LETTERS[index].tobytes().decode("ascii")


def _signed_images(symplectic: np.ndarray, signs: np.ndarray) -> list[str]:
    """The signed image of each basis Pauli as text: `"X0 -> -XZ_"`, ..."""
    n = int(symplectic.shape[0] // 2)
    images = []
    for i, (row, sign) in enumerate(zip(symplectic, signs, strict=True)):
        letters = _pauli_letters(row[:n], row[n:]).replace("I", "_")
        images.append(f"{'XZ'[i // n]}{i % n} -> {'-' if sign else '+'}{letters}")
    return images


def _physical_action(ops: Sequence[Sequence[object]], n_qubits: int) -> dict[str, Any]:
    """A physical circuit as a Pauli layer, single-qubit Cliffords and a qubit permutation, when it is one.

    `{"kind": "local-clifford-permutation", "pauli_correction",
    "local_cliffords", "qubit_permutation"}` describes the circuit
    `local_clifford_swap_ops(qubit_permutation, local_cliffords)` preceded by
    the Pauli `pauli_correction`; `{"kind": "circuit"}` marks any other
    circuit, which `physical_ops` gives.
    """
    n = int(n_qubits)
    clifford = _clifford_ops(ops)
    if clifford is None:
        return {"kind": "circuit"}
    parts = _local_permutation_parts(clifford, n)
    if parts is not None:
        # Wire by wire: no 2n x 2n tableau.
        perm, blocks, signs = parts
        _phases, labels = clifford_labels(blocks)
        frame_signs = np.asarray([_label_signs(label) for label in labels], dtype=np.uint8).reshape(n, 2)
        flips = signs ^ np.concatenate([frame_signs[:, 0], frame_signs[:, 1]])
    else:
        action = _signed_action(clifford, n)
        if action is None:
            return {"kind": "circuit"}
        symplectic, signs = action
        try:
            perm, blocks = sym2swaps(symplectic)
        except ValueError:
            return {"kind": "circuit"}
        _phases, labels = clifford_labels(blocks)
        frame = local_clifford_swap_ops(perm.tolist(), labels)
        # A Pauli P before the frame flips the image sign of each basis Pauli it
        # anticommutes with: P_z on the X rows, P_x on the Z rows.
        flips = signs ^ (_clifford_circuit_signs(frame, n) // 2).astype(np.uint8)
    return {
        "kind": "local-clifford-permutation",
        "pauli_correction": _pauli_letters(flips[n:], flips[:n]),
        "local_cliffords": list(labels),
        "qubit_permutation": [int(q) for q in perm],
    }


def _logical_action(row: Mapping[str, Any], n_logical: int) -> dict[str, Any]:
    """The logical action of a gate row: its signed symplectic matrix when it is Clifford.

    A Clifford logical circuit gives `{"kind": "clifford", "symplectic",
    "signs", "images"}`; `signs` is the logical Pauli correction, as the sign
    of the image of each logical basis Pauli. A non-Clifford one gives
    `{"kind": "non-clifford"}`. A row with a diagonal action text adds it as
    `text`, and a row with a logical global phase adds `global_phase`.
    """
    action = _signed_action(row.get("logical_ops") or [], n_logical)
    out: dict[str, Any]
    if action is None:
        out = {"kind": "non-clifford"}
    else:
        symplectic, signs = action
        out = {
            "kind": "clifford",
            "symplectic": symplectic,
            "signs": signs,
            "images": _signed_images(symplectic, signs),
        }
    if isinstance(row.get("logical_action"), str):
        out["text"] = row["logical_action"]
    if row.get("logical_global_phase"):
        out["global_phase"] = float(row["logical_global_phase"])
    return out


def family_logical_basis(spec: CodeSpec, family: str, block: Mapping[str, Any]) -> np.ndarray:
    """The `[LX; LZ]` logical rows (`[X|Z]`, `2k x 2n'`) a family's logical circuits are written in.

    The family block's `logical_basis` when it reports one, the logical rows
    of two code copies for `two-block-cx`, and the code's logical basis
    otherwise.
    """
    if family == "two-block-cx":
        from ..quantum.two_block_gates import doubled_css_code

        return doubled_css_code(spec)[1]
    basis = block.get("logical_basis")
    if isinstance(basis, Mapping) and basis.get("lx") is not None:
        lx, lz = (_basis_rows(basis[key]) for key in ("lx", "lz"))
        return np.vstack([lx, lz]).astype(np.uint8)
    return np.asarray(spec.l_symp, dtype=np.uint8)


def _basis_rows(text: str) -> np.ndarray:
    """The rows of a `binary_block_text` (`x|z` lines), read in one pass; other text goes to the strict parser."""
    lines = str(text).split("\n")
    joined = "".join(lines).replace("|", "")
    if lines and lines[0] and joined and len(joined) % len(lines) == 0:
        values = np.frombuffer(joined.encode("ascii", "replace"), dtype=np.uint8) - np.uint8(ord("0"))
        if int(values.max()) <= 1 and all(len(line) == len(lines[0]) for line in lines):
            return values.reshape(len(lines), -1)
    from ..matrix_io import parse_binary_matrix_text

    return parse_binary_matrix_text(text, strip_separators=True)


def gate_record(family: str, row: Mapping[str, Any], *, n_physical: int, n_logical: int) -> dict[str, Any]:
    """One gate of a family as the exported record (plain lists, ints and strings).

    Keys: `id`, `family`, `physical_action` (see `_physical_action`),
    `logical_action` (see `_logical_action`), `physical_ops`, `logical_ops`
    and `details`, the family's other row fields.
    """
    physical_ops = list(row.get("physical_ops") or [])
    return cast(
        dict[str, Any],
        normalize_json_value(
            {
                "id": str(row.get("id")),
                "family": family,
                "physical_action": _physical_action(physical_ops, n_physical),
                "logical_action": _logical_action(row, n_logical),
                "physical_ops": physical_ops,
                "logical_ops": list(row.get("logical_ops") or []),
                "details": {key: value for key, value in row.items() if key not in _RECORD_KEYS},
            }
        ),
    )


def _qpcm_permutation(action: Mapping[str, Any], n_qubits: int) -> list[int]:
    """The tripled-QPCM permutation of a local-Clifford qubit permutation (columns `X`, `Z`, `X+Z` of each qubit).

    QPCM column `X` of qubit `q` holds the stabilizers that anticommute with
    `Z_q`, column `Z` those that anticommute with `X_q` and column `X+Z`
    those that anticommute with `Y_q`; the gate moves the column of each
    single-qubit Pauli to the column of its image.
    """
    n = int(n_qubits)
    # The image of each single-qubit Pauli of qubit q sits on the wire the
    # permutation sends q to, with the bits of its label's block.
    blocks = blocks_from_clifford_labels(action["local_cliffords"])
    wire = [0] * n
    for position, qubit in enumerate(action["qubit_permutation"]):
        wire[int(qubit)] = position
    image = [0] * (3 * n)
    for q in range(n):
        (xx, xz), (zx, zz) = blocks[q].tolist()
        tested = ((zx, zz), (xx, xz), (xx ^ zx, xz ^ zz))
        for block, (x, z) in enumerate(tested):
            image[block * n + q] = (2 if x and z else 1 if x else 0) * n + wire[q]
    return image


def _interleaved_cycles(image: Sequence[int], n_qubits: int) -> list[list[int]]:
    """The 1-based interleaved cycles of a tripled-QPCM permutation (`autkit.quantum.cycle_input` layout)."""
    n = int(n_qubits)
    # Point 3q + r + 1 is axis r (Z, X, X+Z) of qubit q.
    residue = (1, 0, 2)  # QPCM block X, Z, X+Z -> interleaved residue

    def point(column: int) -> int:
        return 3 * (column % n) + residue[column // n] + 1

    seen = [False] * len(image)
    cycles: list[list[int]] = []
    for start in range(len(image)):
        if seen[start] or image[start] == start:
            continue
        cycle, column = [], start
        while not seen[column]:
            seen[column] = True
            cycle.append(point(column))
            column = int(image[column])
        cycles.append(cycle)
    return cycles


def _family_pickle(
    family: str, block: Mapping[str, Any], records: Sequence[Mapping[str, Any]], basis: np.ndarray, n: int
) -> bytes:
    """The `gates/<family>.pkl` bytes: a dict of plain lists, ints and strings.

    Keys: `family`, `n`, `k`, `logical_basis` (`{"lx", "lz"}` rows), and
    `gates` (the exported records). A family whose gates are all qubit
    permutations with single-qubit Cliffords and whose block states an
    order adds `order` and `auts`, the one-based cycle layout, so the
    file is an `automorphisms=` input.
    """
    k = int(basis.shape[0] // 2)
    payload: dict[str, Any] = {
        "family": family,
        "n": int(n),
        "k": k,
        "logical_basis": {"lx": basis[:k].tolist(), "lz": basis[k:].tolist()},
        "gates": [dict(record) for record in records],
    }
    order = str(block.get("order") or "")
    local = all(record["physical_action"]["kind"] == "local-clifford-permutation" for record in records)
    if records and local and order.isdigit() and int(order) > 0:
        payload["order"] = int(order)
        payload["auts"] = [
            _interleaved_cycles(_qpcm_permutation(record["physical_action"], n), n) for record in records
        ]
    return pickle.dumps(payload, protocol=4)


def _physical_text(record: Mapping[str, Any], ops: list[Any], n_qubits: int, label: str) -> str:
    """The physical text file of a gate: its action, then the circuit diagram."""
    lines = [f"gate {record['id']} ({record['family']})", f"physical qubits: {int(n_qubits)}"]
    action = record["physical_action"]
    if action["kind"] == "local-clifford-permutation":
        lines += [
            f"Pauli correction: {action['pauli_correction']}",
            f"single-qubit Cliffords: {' '.join(label or 'I' for label in action['local_cliffords'])}",
            f"qubit permutation: {' '.join(str(q) for q in action['qubit_permutation'])}",
        ]
    return "\n".join(lines) + "\n\n" + ops_to_text(ops, n_qubits=n_qubits, label=label)


def _logical_text(record: Mapping[str, Any], ops: list[Any], n_qubits: int, label: str) -> str:
    """The logical text file of a gate: its logical action, then the circuit diagram."""
    action = record["logical_action"]
    lines = [f"gate {record['id']} ({record['family']})", f"logical qubits: {int(n_qubits)}"]
    if "text" in action:
        lines.append(f"logical action: {action['text']}")
    if "images" in action:
        lines += ["logical action (image of each logical basis Pauli):", *(f"  {line}" for line in action["images"])]
    if "global_phase" in action:
        lines.append(f"global phase: {_angle_to_qasm_expr(float(action['global_phase']))}")
    return "\n".join(lines) + "\n\n" + ops_to_text(ops, n_qubits=n_qubits, label=label)


def export_gate_families(
    out_dir: Path,
    spec: CodeSpec,
    families: Sequence[str],
    gates: Mapping[str, dict[str, Any]],
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
) -> None:
    """Export selected gates under out_dir/gates/.

    Each family block gains per-gate artifact paths.
    See docs/guide.md for format contents.

    Args:
        out_dir: Output root.
        spec: Searched code.
        families: Selected families in result order.
        gates: Family result blocks, updated in place.
        formats: Formats from EXPORT_FORMATS.
    """
    root = out_dir / "gates"
    root.mkdir(parents=True, exist_ok=True)
    for family in families:
        block = gates[family]
        name = _FAMILY_LABELS[family]
        n_physical = int(block.get("physical_qubits", spec.n))
        rows = [row for row in block.get("gates") or [] if isinstance(row, dict)]
        # Two code copies need CSS matrices; without them the family failed and has no gates.
        has_basis = family != "two-block-cx" or spec.SX is not None
        basis = family_logical_basis(spec, family, block) if has_basis else np.zeros((0, 2 * n_physical), np.uint8)
        n_logical = int(block.get("logical_qubits", basis.shape[0] // 2))
        # Only the json, pkl and txt files carry the gate actions.
        records: list[dict[str, Any] | None] = (
            [gate_record(family, row, n_physical=n_physical, n_logical=n_logical) for row in rows]
            if {"json", "pkl", "txt"}.intersection(formats)
            else [None] * len(rows)
        )
        folder = root / family
        written: list[dict[str, str]] = []
        for index, (row, record) in enumerate(zip(rows, records, strict=True)):
            stem = f"gate_{index:03d}"
            entry: dict[str, str] = {"gate": str(row.get("id"))}
            for side, n_qubits in (("physical", n_physical), ("logical", n_logical)):
                ops = row.get(f"{side}_ops")
                if not isinstance(ops, list) or n_qubits <= 0:
                    continue
                label = f"{side} {name}"
                files: dict[str, tuple[Path, str]] = {}
                if "qasm" in formats:
                    files[f"{side}_qasm"] = (
                        folder / f"{stem}_{side}.qasm",
                        ops_to_qasm(ops, n_qubits=n_qubits, label=label),
                    )
                if record is not None and "txt" in formats:
                    text = (_physical_text if side == "physical" else _logical_text)(record, ops, n_qubits, label)
                    files[f"{side}_circuit"] = (folder / f"{stem}_{side}_circuit.txt", text)
                if side == "physical" and "stim" in formats:
                    with contextlib.suppress(ValueError):  # a circuit outside the Stim Clifford gate set
                        stim_text = ops_to_stim(ops, n_qubits=n_qubits, label=label)
                        files["physical_stim"] = (folder / f"{stem}_physical.stim", stim_text)
                for key, (path, text) in files.items():
                    write_text(path, text)
                    entry[key] = str(path.relative_to(out_dir))
            written.append(entry)
        if written:
            block["artifacts"] = written
        if "json" in formats:
            document = {key: value for key, value in block.items() if key != "gates"}
            document.update(
                family=family,
                physical_qubits=n_physical,
                logical_qubits=n_logical,
                logical_basis={"lx": basis[:n_logical], "lz": basis[n_logical:]},
            )
            # The records are already JSON values.
            document = cast(dict[str, Any], normalize_json_value(document))
            document["gates"] = records
            write_json(root / f"{family}.json", document, inline_number_lists=True)
        if "pkl" in formats:
            path = root / f"{family}.pkl"
            path.write_bytes(_family_pickle(family, block, cast(list[dict[str, Any]], records), basis, n_physical))
