"""Checks of gate rows that use none of autkit's logical-action code.

A Clifford row is checked by Stim: its `physical_ops` must map every check to
a member of the signed stabilizer group and every logical basis operator to
the image its `logical_ops` states, signs included. A diagonal row of a small
CSS code is checked on the state vector: its phases must be constant on each
code state and equal those of its `logical_ops`, up to one global phase.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

_STIM_NAMES = {
    "h": "H",
    "s": "S",
    "sdg": "S_DAG",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "cx": "CX",
    "cz": "CZ",
    "swap": "SWAP",
    "sqrt_x": "SQRT_X",
    "sqrt_x_dag": "SQRT_X_DAG",
    "sqrt_y": "SQRT_Y",
    "sqrt_y_dag": "SQRT_Y_DAG",
    "xcx": "XCX",
    "ycy": "YCY",
}


def text_rows(text: str) -> np.ndarray:
    """The `[X|Z]` rows of a logical basis as a gate result prints them."""
    return np.array([[int(c) for c in line.replace("|", "")] for line in text.split("\n") if line], dtype=np.uint8)


def css_stabilizers(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    return np.vstack([np.hstack([hx, np.zeros_like(hx)]), np.hstack([np.zeros_like(hz), hz])]).astype(np.uint8)


def _circuit(ops: Sequence[Sequence[object]], qubits: int):
    import stim

    circuit = stim.Circuit()
    circuit.append("I", [qubits - 1])  # fixes the qubit count
    for op in ops:
        circuit.append(_STIM_NAMES[str(op[0])], [int(q) for q in op[1:]])
    return circuit


def moved_pauli(ops: Sequence[Sequence[object]], qubits: int, qubit: int, letter: str) -> list[tuple[int, str]]:
    """Where the circuit takes the Pauli `letter` of `qubit`: the `(qubit, letter)` pairs of its image, sign aside."""
    import stim

    pauli = stim.PauliString("_" * qubit + letter + "_" * (qubits - qubit - 1))
    image = stim.Tableau.from_circuit(_circuit(ops, qubits))(pauli)
    return [(q, "_XYZ"[image[q]]) for q in range(qubits) if image[q]]


def _pauli(row: np.ndarray):
    import stim

    n = len(row) // 2
    return stim.PauliString.from_numpy(xs=row[:n].astype(bool), zs=row[n:].astype(bool))


def _bits(pauli) -> np.ndarray:
    xs, zs = pauli.to_numpy()
    return np.concatenate([xs, zs]).astype(np.uint8)


def _in_signed_group(pauli, generators: list) -> tuple[bool, bool]:
    """Whether `pauli` is a product of the commuting `generators` up to sign, and whether the sign agrees too."""
    import stim

    system = np.concatenate([np.array([_bits(g) for g in generators]).T, _bits(pauli)[:, None]], axis=1)
    rows, columns = system.shape
    rank, pivots = 0, []
    for column in range(columns - 1):
        pivot = next((r for r in range(rank, rows) if system[r, column]), None)
        if pivot is None:
            continue
        system[[rank, pivot]] = system[[pivot, rank]]
        for r in range(rows):
            if r != rank and system[r, column]:
                system[r] ^= system[rank]
        pivots.append(column)
        rank += 1
    if any(system[r, -1] and not system[r, :-1].any() for r in range(rows)):
        return False, False
    product = stim.PauliString(len(pauli))
    for r, column in enumerate(pivots):
        if system[r, -1]:
            product *= generators[column]
    return True, product.sign == pauli.sign


def clifford_row_faults(
    physical_ops: Sequence[Sequence[object]],
    logical_ops: Sequence[Sequence[object]],
    stabilizers: np.ndarray,
    lx: np.ndarray,
    lz: np.ndarray,
) -> list[str]:
    """What is wrong with a Clifford gate row on the code with these (positive) checks and logical basis; empty if nothing."""
    import stim

    n, k = stabilizers.shape[1] // 2, len(lx)
    physical = stim.Tableau.from_circuit(_circuit(physical_ops, n))
    checks = [_pauli(row) for row in stabilizers]
    faults = []
    for index, check in enumerate(checks):
        member, signed = _in_signed_group(physical(check), checks)
        if not member:
            faults.append(f"check {index} leaves the stabilizer group")
        elif not signed:
            faults.append(f"check {index} changes sign")
    if k == 0:
        return faults
    logical = stim.Tableau.from_circuit(_circuit(logical_ops, k))
    basis = {("X", j): _pauli(lx[j]) for j in range(k)} | {("Z", j): _pauli(lz[j]) for j in range(k)}
    for (letter, j), operator in basis.items():
        single = stim.PauliString(k)
        single[j] = letter
        stated = logical(single)
        expected = stim.PauliString(n) * stated.sign
        for q in range(k):
            image = "_XYZ"[stated[q]]
            if image in "XY":
                expected *= basis[("X", q)]
            if image in "ZY":
                expected *= basis[("Z", q)]
            if image == "Y":
                expected *= 1j  # Y = i X Z
        member, signed = _in_signed_group(physical(operator) * expected, checks)
        if not member:
            faults.append(f"logical {letter}{j} is not mapped as stated")
        elif not signed:
            faults.append(f"logical {letter}{j} is mapped with the other sign")
    return faults


def _code_states(hx: np.ndarray, lx: np.ndarray) -> list[np.ndarray]:
    """The basis states of each logical computational state: the X-check span shifted by the logical X products."""

    def number(row: np.ndarray) -> int:
        return int("".join(map(str, row)), 2)

    span = {0}
    for row in hx:
        span |= {word ^ number(row) for word in span}
    words = np.array(sorted(span), dtype=np.int64)
    states = []
    for x in itertools.product((0, 1), repeat=len(lx)):
        shift = 0
        for bit, row in zip(x, lx, strict=True):
            shift ^= number(row) if bit else 0
        states.append(words ^ shift)
    return states


_TURNS = {"z": 1 / 2, "s": 1 / 4, "sdg": 3 / 4, "t": 1 / 8, "tdg": 7 / 8, "cz": 1 / 2, "cs": 1 / 4, "ccz": 1 / 2}


def _phase_turns(ops: Sequence[Sequence[object]], qubits: int, state: int) -> float:
    """The phase of a diagonal circuit on one basis state, in turns; qubit q is bit `qubits - 1 - q` of `state`."""
    turns = 0.0
    for op in ops:
        name = str(op[0])
        angle, targets = (float(op[1]) / math.tau, op[2:]) if name == "u1" else (_TURNS[name], op[1:])
        if all((state >> (qubits - 1 - int(q))) & 1 for q in targets):
            turns += angle
    return turns % 1.0


def diagonal_row_faults(
    physical_ops: Sequence[Sequence[object]], logical_ops: Sequence[Sequence[object]], hx: np.ndarray, lx: np.ndarray
) -> list[str]:
    """What is wrong with a diagonal gate row of a CSS code with X checks `hx` and logical X rows `lx`."""
    n, k = hx.shape[1], len(lx)
    faults, physical = [], []
    for x, states in enumerate(_code_states(hx, lx)):
        turns = np.array([_phase_turns(physical_ops, n, int(state)) for state in states])
        if not np.allclose(np.exp(math.tau * 1j * turns), np.exp(math.tau * 1j * turns[0])):
            faults.append(f"the phase varies on logical state {x}")
        physical.append(turns[0])
    stated = np.array([_phase_turns(logical_ops, k, x) for x in range(2**k)])
    relative = np.exp(math.tau * 1j * (np.array(physical) - stated))
    if not np.allclose(relative, relative[0]):
        faults.append("the logical phases differ from the stated gate")
    return faults
