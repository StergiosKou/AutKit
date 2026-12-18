"""Clifford circuit synthesis from binary symplectic matrices, and the Pauli-row tracker it relies on."""

from __future__ import annotations

import hashlib
import math
import random

import numpy as np
import pytest

from autkit._linalg.packing import ints_to_rows, rows_to_ints
from autkit.quantum import pauli_tableau as pt

_LOCAL_BLOCKS = (
    ((1, 0), (0, 1)),
    ((0, 1), (1, 0)),
    ((1, 1), (0, 1)),
    ((1, 0), (1, 1)),
    ((0, 1), (1, 1)),
    ((1, 1), (1, 0)),
)


def _random_symplectic(n: int, rng: random.Random) -> np.ndarray:
    """A `2n x 2n` binary symplectic matrix (rows: images of `X_0..`, then `Z_0..`)."""
    m = np.eye(2 * n, dtype=np.uint8)
    style = rng.randrange(4)
    count = {0: rng.randrange(0, 2 * n + 1), 1: rng.randrange(0, 6 * n + 2), 2: rng.randrange(0, 3), 3: 0}[style]
    for _ in range(count):
        v = np.array([rng.getrandbits(1) for _ in range(2 * n)], dtype=np.uint8)
        # Row convention: x -> x + <x, v> v.
        m = m ^ np.outer((m @ np.concatenate([v[n:], v[:n]])) & 1, v).astype(np.uint8)
    if style >= 2:
        perm = list(range(n))
        rng.shuffle(perm)
        p = np.zeros((2 * n, 2 * n), dtype=np.uint8)
        for i, j in enumerate(perm):
            p[i, j] = p[n + i, n + j] = 1
        for q in range(n):
            (a, b), (c, d) = _LOCAL_BLOCKS[rng.randrange(6)]
            local = np.eye(2 * n, dtype=np.uint8)
            local[q, q], local[q, n + q], local[n + q, q], local[n + q, n + q] = a, b, c, d
            m = (m @ local) & 1
        m = (m @ p) & 1
    return m.astype(np.uint8)


def _corpus(ks, seeds: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    out = []
    for k in ks:
        for seed in range(seeds):
            rng = random.Random(1_000_003 * k + seed)
            u = _random_symplectic(k, rng)
            signs = np.array([rng.getrandbits(1) for _ in range(2 * k)], dtype=np.int8)
            out.append((k, u, signs))
    return out


def _stim_tableau(stim, ops, n: int):
    names = {"sdg": "S_DAG", "sqrt_x_dag": "SQRT_X_DAG", "sqrt_y_dag": "SQRT_Y_DAG"}
    circuit = stim.Circuit()
    for op in ops:
        gate = str(op[0]).lower()
        circuit.append(names.get(gate, gate.upper()), [int(q) for q in op[1:]])
    # Pin the width: idle trailing qubits still belong to the tableau.
    circuit.append("I", [n - 1])
    return stim.Tableau.from_circuit(circuit)


def _stim_images(tableau, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Stim tableau -> (`[X|Z]` image rows, sign bits) in X-then-Z basis order."""
    rows, signs = [], []
    for image in [tableau.x_output(q) for q in range(n)] + [tableau.z_output(q) for q in range(n)]:
        x, z = image.to_numpy()
        rows.append(np.concatenate([x, z]))
        signs.append(image.sign == -1)
    return np.array(rows, dtype=np.uint8), np.array(signs, dtype=np.int8)


@pytest.mark.parametrize("k", range(1, 21))
def test_synthesized_circuits_realize_random_symplectic_matrices(k):
    for _, u, signs in _corpus([k], 30):
        n, ops = pt.symplectic_to_clifford_ops(u)
        assert n == k
        np.testing.assert_array_equal(pt.ops_to_symplectic(ops, n_qubits=k), u)
        n, signed = pt.symplectic_to_clifford_ops(u, signs=signs)
        # The sign fix is a leading Pauli layer on the same Clifford circuit.
        assert signed[len(signed) - len(ops) :] == ops
        assert all(op[0] in ("x", "y", "z") for op in signed[: len(signed) - len(ops)])
        np.testing.assert_array_equal(pt.ops_to_symplectic(signed, n_qubits=k), u)
        np.testing.assert_array_equal(pt._clifford_circuit_signs(signed, k), 2 * signs.astype(np.int64))


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8, 11, 16, 20])
def test_signed_synthesis_matches_stim(k):
    stim = pytest.importorskip("stim")
    for _, u, signs in _corpus([k], 12):
        _, ops = pt.symplectic_to_clifford_ops(u, signs=signs)
        rows, stim_signs = _stim_images(_stim_tableau(stim, ops, k), k)
        np.testing.assert_array_equal(rows, u)
        np.testing.assert_array_equal(stim_signs, signs)


# SHA-256 of the synthesized circuits (unsigned, signed, canonical-positive) of
# `_corpus([k], 12)` per k, recorded from the dense row-reduction
# implementation this synthesis replaces: the circuits are identical gate for
# gate.
_RECORDED_DIGESTS = {
    1: "2d139513cf48dae4f52ed0b3f04140957b35ec8a80fc098a4629345ae8b0dfc5",
    2: "46177cbf8b601563d94eefdfee4dc489155699e9ecbaf7d1d9e1c5848db6fc24",
    3: "e7649bb757f60e345ddbba83cab7fd0820dbe0e2c41a19737a23d0f0720256d6",
    4: "87fd530775e07c5ab9365beaf40696ed26f5e5fa64c2d2af4dd81705f03ef7d3",
    5: "8f66f3cceafc05768258a617c5b208e8474a1d6350dec5581b69ad86de0a1f7b",
    6: "a469cf3d65c63b0ee85ec0376ee198876553831acacc4b519e5f98b950fa6c1a",
    7: "2a8544628cdc7f13011c873baabb9dfac3561945992f69cade1113b8259226e9",
    8: "2cc92c9b85cd54d3c46e47dba7239494ab5d154c783fd84f18822c31d722308a",
    9: "9d7bd43eb3c4e7b3e58aa4023716b701e35dfd407ce2983232dbf917ecb22108",
    10: "0ccbe8bca38f0bd09506cb2d01a27393855bbabb276dab8a83eeb424e4f4c2c0",
    11: "0e2dac56b3b7c78d5aeeefd60a4381dd860846d3c7cc12866e33aef342b87e9e",
    12: "57358bdf7e56e36290e48e62732666a824baa5f4ddfbc5a2c32692c33b18ff30",
    13: "c1a72b31d690f386fbfeb186c9fc104294a805f927871e1ab5bd2a5df8ac757a",
    14: "b0d04d12b57a55471a51769198e3e2a00a7bae5bce354694d40fcda213460ad1",
    15: "dc70261f4762881a83c442955397e05946c335fb68bee4c2295efbc5b3eacd67",
    16: "73fb91016538204745278b0bf01a68059112806f114e2bc5f99b63ae1809ddb2",
    17: "33e755d825b508d43ff2377bc302ea8f2f8961ec1baddeeb6d4ce4288a9d2144",
    18: "f0047cddd720076c9f76f0b092163ffb7cafa242adb040547dd6bf31fc7545ae",
    19: "8450537f3efca6b4eb46eabbe06c6b7fdd221a42c3ee2ccb70a1e8babedd2401",
    20: "78a6dd01f285f72a374d47426b3f6c36a74fa66456fe8e3d74a2c829dc8788ed",
    24: "6f54d46e07ed0a0f3fb9e3530ee0f52da08c1bb4b07587b873e893d042bc0963",
    32: "2934ad5f9923f02ede0ff6776cd179fcf95616866605bfff5c829efab45f50fd",
    65: "8598205f7ab9b7366589c284acb2d80dc5ca6b5ee0c1c99e26f91ae530224ee0",
}


def _corpus_digest(k: int) -> str:
    h = hashlib.sha256()
    for _, u, signs in _corpus([k], 12):
        for ops in (
            pt.symplectic_to_clifford_ops(u)[1],
            pt.symplectic_to_clifford_ops(u, signs=signs)[1],
            pt.symplectic_to_clifford_ops(u, signs=np.zeros(2 * k))[1],
        ):
            h.update(repr(ops).encode())
    return h.hexdigest()


@pytest.mark.parametrize("k", [*range(1, 21), 24, 32, 65])
def test_synthesized_circuits_match_the_recorded_corpus(k):
    assert _corpus_digest(k) == _RECORDED_DIGESTS[k]


def test_synthesis_of_identity_and_empty_matrices():
    assert pt.symplectic_to_clifford_ops(np.zeros((0, 0), dtype=np.uint8)) == (0, [])
    assert pt.symplectic_to_clifford_ops(np.eye(6, dtype=np.uint8)) == (3, [])
    _, ops = pt.symplectic_to_clifford_ops(np.eye(4, dtype=np.uint8), signs=[1, 0, 0, 1])
    assert ops == [("z", 0), ("x", 1)]
    # Text input goes through the same validation.
    assert pt.symplectic_to_clifford_ops("01\n10") == (1, [("h", 0)])


def test_synthesis_validates_at_the_boundary():
    with pytest.raises(ValueError, match="symplectic"):
        pt.symplectic_to_clifford_ops(np.ones((2, 2), dtype=np.int8))
    with pytest.raises(ValueError, match="square 2n x 2n"):
        pt.symplectic_to_clifford_ops(np.eye(3, dtype=np.int8))
    with pytest.raises(ValueError, match="one entry per symplectic row"):
        pt.symplectic_to_clifford_ops(np.eye(2, dtype=np.int8), signs=[0])
    with pytest.raises(ValueError, match="binary"):
        pt.symplectic_to_clifford_ops(np.eye(2, dtype=np.int8), signs=[0, 2])
    with pytest.raises(ValueError, match="binary"):
        pt.symplectic_to_clifford_ops(2 * np.eye(2, dtype=np.int8))


_ONE_QUBIT = ("h", "s", "sdg", "x", "y", "z", "sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag", "H", "S")
_TWO_QUBIT = ("cx", "cz", "swap", "xcx", "ycy", "CX")


def _random_circuit(n: int, rng: random.Random, length: int) -> list[tuple[object, ...]]:
    ops: list[tuple[object, ...]] = []
    for _ in range(length):
        if n > 1 and rng.random() < 0.45:
            a, b = rng.sample(range(n), 2)
            ops.append((rng.choice(_TWO_QUBIT), a, b))
        else:
            ops.append((rng.choice(_ONE_QUBIT), rng.randrange(n)))
    return ops


def _stim_pauli(stim, row: np.ndarray, phase: int, n: int):
    """`i^phase X^x Z^z` as a Stim Pauli string."""
    x, z = row[:n].astype(bool), row[n:].astype(bool)
    letters = "".join("Y" if a and b else "X" if a else "Z" if b else "_" for a, b in zip(x, z, strict=True))
    # X Z = -i Y, so X^x Z^z is i^(-#Y) times the Hermitian product of letters.
    return stim.PauliString(letters) * (1j ** ((phase - int(np.sum(x & z))) % 4))


@pytest.mark.parametrize("seed", range(6))
def test_tracked_pauli_rows_match_stim_conjugation(seed):
    stim = pytest.importorskip("stim")
    rng = random.Random(7000 + seed)
    for _ in range(40):
        n = rng.randrange(1, 9)
        m = rng.randrange(0, 2 * n + 4)
        rows = np.array([[rng.getrandbits(1) for _ in range(2 * n)] for _ in range(m)], dtype=np.int8).reshape(m, 2 * n)
        phases = np.array([rng.randrange(4) for _ in range(m)], dtype=np.int64)
        ops = _random_circuit(n, rng, rng.randrange(0, 30))
        moved_phases, moved_rows = pt._apply_clifford_ops(rows, ops, phases)
        assert moved_rows.dtype == rows.dtype and moved_rows.shape == rows.shape
        circuit = _stim_tableau(stim, ops, n)
        for row, phase, out_row, out_phase in zip(rows, phases, moved_rows, moved_phases, strict=True):
            assert circuit(_stim_pauli(stim, row, int(phase), n)) == _stim_pauli(stim, out_row, int(out_phase), n)
        np.testing.assert_array_equal(pt.ops_to_symplectic(ops, n_qubits=n), _stim_images(circuit, n)[0])


def test_tracker_keeps_the_phase_vector_unless_a_gate_moves_it():
    rows = np.eye(4, dtype=np.uint8)
    phases = np.array([5, -1, 2, 7], dtype=np.int32)
    moved, out = pt._apply_clifford_ops(rows, [("cx", 0, 1), ("swap", 0, 1)], phases)
    assert moved.dtype == np.int64 and moved.tolist() == [5, -1, 2, 7]
    assert out.dtype == np.uint8
    moved, _ = pt._apply_clifford_ops(rows, [("cz", 0, 1)], phases)
    assert moved.tolist() == [1, 3, 2, 3]


def test_tracker_angle_gates_and_errors():
    rows = np.eye(2, dtype=np.int8)
    assert pt._apply_clifford_ops(rows, [("u1", math.pi / 2, 0)])[1].tolist() == [[1, 1], [0, 1]]
    assert pt._apply_clifford_ops(rows, [("u1", math.pi, 0), ()])[1].tolist() == [[1, 0], [0, 1]]
    with pytest.raises(RuntimeError, match="unsupported synthesized Clifford operation"):
        pt._apply_clifford_ops(rows, [("u1", math.pi / 2, 0)], np.zeros(2, dtype=np.int64))
    with pytest.raises(ValueError, match="unsupported Clifford op"):
        pt._apply_clifford_ops(rows, [("t", 0)])
    with pytest.raises(ValueError, match="not Clifford"):
        pt._apply_clifford_ops(rows, [("u1", 0.3, 0)])


@pytest.mark.parametrize("width", [0, 1, 7, 8, 63, 64, 65, 130])
def test_integer_row_packing_round_trips(width):
    rng = np.random.default_rng(width)
    rows = rng.integers(0, 2, (9, width)).astype(np.uint8)
    values = rows_to_ints(rows)
    assert values == [sum(int(b) << c for c, b in enumerate(row)) for row in rows]
    np.testing.assert_array_equal(ints_to_rows(values, width), rows)
    assert ints_to_rows([], width).shape == (0, width)


def test_pauli_row_ops_follow_the_row_bits():
    text, letters, ops = pt.pauli_row_to_ops(np.array([1, 0, 1, 0, 1, 1], dtype=np.int8))
    assert (text, letters, ops) == ("101|011", "XZY", [("x", 0), ("z", 1), ("y", 2)])
    assert pt.pauli_row_to_ops(np.zeros(0, dtype=np.int8)) == ("", "", [])
