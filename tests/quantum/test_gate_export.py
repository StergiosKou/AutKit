"""`find_code_gates` files: every exported gate checked against independent oracles, and `autkit gates`."""

from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import (
    CODE_16_10_2,
    CODE_422,
    CODES,
    _five_qubit_code,
    _pauli,
    _rowspace,
    _signed_member,
    _single_x_check,
    import_stim,
    steane,
)

import autkit
from autkit._code_spec import _resolve_code_input, _with_logical_basis
from autkit._linalg.packing import bitwise_population_count
from autkit.console.cli import main as autkit_main
from autkit.logical.gate_export import EXPORT_FORMATS, ops_to_qasm, ops_to_stim
from autkit.logical.gates import _GATE_FAMILIES, _fold_search_coverage
from autkit.quantum.css_logical import cp_action_to_ops, physical_z_generator_ops
from autkit.quantum.cycle_input import load_cycle_automorphisms

_GROUP_FAMILIES = ("swap-transversal", "fold", "transversal-clifford")
_UNFOLDED = ("swap-transversal", "transversal-clifford")
_DIAGONAL_FAMILIES = ("diagonal",)

# [[8,3,2]]: the all-ones X check with the three coordinate functions of the cube as logical X.
CODE_832 = _single_x_check((np.arange(8)[None, :] >> np.arange(3)[:, None]) & 1)

# The rotated surface code of distance 3 on a 3 x 3 grid (qubit 3 * row + column).
ROTATED_SURFACE_3 = {
    "hx": np.array([[1, 1, 0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 1, 1], [0, 0, 1, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0, 1, 0, 0]], dtype=np.int8),
    "hz": np.array([[0, 1, 1, 0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0, 1, 1, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 1, 1]], dtype=np.int8),
}  # fmt: skip

# (code, kind, families): CSS codes with every family, non-CSS codes with the automorphism families.
_PANEL = {
    "4-2-2": (CODE_422, "css", _GATE_FAMILIES),
    "steane": (steane(), "css", _GATE_FAMILIES),
    "8-3-2": (CODE_832, "css", _GATE_FAMILIES),
    "rotated-surface-3": (ROTATED_SURFACE_3, "css", _GATE_FAMILIES),
    "16-10-2": (CODE_16_10_2, "css", ("diagonal",)),
    "five-qubit": ({"stabilizers": _five_qubit_code()}, "qpcm", _GROUP_FAMILIES),
    "codetables-8-1": (str(CODES / "codetables_qecc" / "n8k1"), "qpcm", _GROUP_FAMILIES),
    "codetables-15-12": (str(CODES / "codetables_qecc" / "n15k12"), "qpcm", _UNFOLDED),
}
# The panel families with no gate: the [[5,1,3]] code has no fold gate.
_NO_GATES = {("five-qubit", "fold")}
_MEDIUM_PANEL = {
    "codetables-15-12-fold": (str(CODES / "codetables_qecc" / "n15k12"), "qpcm", ("fold",)),
}

# Stim names of the Clifford gates the exporter writes (phase gates resolve by angle).
_STIM_NAMES = {g: g.upper() for g in ("x", "y", "z", "h", "s", "cx", "cz", "swap", "sqrt_x", "sqrt_y", "xcx", "ycy")}
_STIM_NAMES.update(sdg="S_DAG", sqrt_x_dag="SQRT_X_DAG", sqrt_y_dag="SQRT_Y_DAG")
# The circuit of each single-qubit Clifford label, in circuit order (`HS` applies S first).
_LABEL_OPS = {"I": (), "H": ("h",), "S": ("s",), "HS": ("s", "h"), "HSH": ("h", "s", "h"), "SH": ("h", "s")}


def _phase_steps(angle: float) -> int | None:
    """A phase angle in quarter turns, or `None` when it is not a multiple of pi/2."""
    steps = float(angle) / (math.pi / 2)
    return round(steps) % 4 if abs(steps - round(steps)) < 1e-9 else None


def _stim_ops(ops: list) -> list[tuple[str, list[int]]] | None:
    """`(stim name, targets)` per operation, or `None` for a non-Clifford circuit."""
    out = []
    for op in ops:
        gate = str(op[0]).lower()
        if gate in ("u1", "cu1"):
            steps = _phase_steps(op[1])
            targets = [int(q) for q in op[2:]]
            if steps is None or (gate == "cu1" and steps not in (0, 2)):
                return None
            if steps:
                out.append(("CZ" if gate == "cu1" else ("", "S", "Z", "S_DAG")[steps], targets))
        elif gate in _STIM_NAMES:
            out.append((_STIM_NAMES[gate], [int(q) for q in op[1:]]))
        else:
            return None
    return out


def _tableau(stim, ops: list, n_qubits: int):
    """The Stim tableau of a Clifford circuit on `n_qubits`, or `None` for a non-Clifford one."""
    named = _stim_ops(ops)
    if named is None:
        return None
    circuit = stim.Circuit()
    for name, targets in named:
        circuit.append(name, targets)
    return stim.Tableau.from_circuit(circuit) if n_qubits == 0 else _padded(stim, circuit, n_qubits)


def _padded(stim, circuit, n_qubits: int):
    circuit.append("I", [n_qubits - 1])
    return stim.Tableau.from_circuit(circuit)


# --------------------------------------------------------------------------
# A small reader of the QASM the exporter writes.
# --------------------------------------------------------------------------


def _read_qasm(text: str) -> tuple[int, list[tuple]]:
    """The register size and the operations of an exported OpenQASM 2.0 program."""
    n_qubits, ops = None, []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("OPENQASM", "gate ", "//")):
            continue
        if line.startswith("qreg"):
            n_qubits = int(re.fullmatch(r"qreg q\[(\d+)\];", line).group(1))
            continue
        for statement in filter(None, (part.strip() for part in line.split(";"))):
            match = re.fullmatch(r"([a-z0-9_]+)(?:\(([^)]*)\))?\s+(.*)", statement)
            name, param, args = match.groups()
            qubits = [int(q) for q in re.findall(r"q\[(\d+)\]", args)]
            if param is None:
                ops.append((name, *qubits))
            else:
                ops.append((name, _qasm_angle(param), *qubits))
    return int(n_qubits), ops


def _qasm_angle(text: str) -> float:
    """`pi/4`, `-3*pi/2`, `pi` or a decimal."""
    match = re.fullmatch(r"(-?)(?:(\d+)\*)?pi(?:/(\d+))?", text)
    if match is None:
        return float(text)
    sign, numerator, denominator = match.groups()
    return (-1 if sign else 1) * int(numerator or 1) * math.pi / int(denominator or 1)


# --------------------------------------------------------------------------
# State-vector oracles.
# --------------------------------------------------------------------------


def _gate_matrix(stim, op: tuple) -> tuple[np.ndarray, list[int]]:
    """The unitary of one operation (little-endian over its qubits) and its qubits."""
    gate = str(op[0]).lower()
    if gate in ("u1", "cu1"):
        size = 2 if gate == "u1" else 4
        matrix = np.eye(size, dtype=complex)
        matrix[-1, -1] = np.exp(1j * float(op[1]))
        return matrix, [int(q) for q in op[2:]]
    qubits = [int(q) for q in op[1:]]
    if gate in ("t", "tdg"):
        return np.diag([1, np.exp((1j if gate == "t" else -1j) * math.pi / 4)]), qubits
    if gate == "ccx":
        matrix = np.eye(8, dtype=complex)
        matrix[[3, 7]] = matrix[[7, 3]]
        return matrix, qubits
    # Stim's unitaries are single precision: round them to their exact entries (multiples of 1/2 and 1/sqrt 2).
    matrix = stim.Tableau.from_named_gate(_STIM_NAMES[gate]).to_unitary_matrix(endian="little").astype(complex)
    for value in (0.5, 1 / math.sqrt(2)):
        for part in (matrix.real, matrix.imag):
            close = np.isclose(np.abs(part), value, atol=1e-6)
            part[close] = np.sign(part[close]) * value
    return matrix, qubits


def _apply_ops(stim, state: np.ndarray, ops: list, n_qubits: int) -> np.ndarray:
    """Apply a circuit to a state vector (bit `q` of the index is qubit `q`)."""
    tensor = state.reshape([2] * n_qubits)
    for op in ops:
        matrix, qubits = _gate_matrix(stim, tuple(op))
        k = len(qubits)
        axes = [n_qubits - 1 - qubits[k - 1 - j] for j in range(k)]
        product = np.tensordot(matrix.reshape([2] * 2 * k), tensor, axes=(list(range(k, 2 * k)), axes))
        tensor = np.moveaxis(product, list(range(k)), axes)
    return tensor.reshape(-1)


def _apply_pauli(state: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Apply the Hermitian Pauli of an `[X|Z]` row to a state vector."""
    n = row.size // 2
    x = int(sum(int(b) << q for q, b in enumerate(row[:n])))
    z = int(sum(int(b) << q for q, b in enumerate(row[n:])))
    index = np.arange(state.size, dtype=np.uint64)
    signs = np.where(bitwise_population_count((index ^ np.uint64(x)) & np.uint64(z)) % 2, -1.0, 1.0)
    return (1j ** (x & z).bit_count()) * signs * state[(index ^ np.uint64(x)).astype(np.intp)]


def _encoded_basis(stabilizers: np.ndarray, logicals: np.ndarray) -> np.ndarray:
    """The encoded computational basis states `|x>` (columns), from the code projector and the logical rows."""
    n = stabilizers.shape[1] // 2
    k = logicals.shape[0] // 2
    zero = None
    for start in range(2**n):
        state = np.zeros(2**n, dtype=complex)
        state[start] = 1
        for row in [*stabilizers, *logicals[k:]]:
            state = (state + _apply_pauli(state, row)) / 2
        if np.linalg.norm(state) > 1e-6:
            zero = state / np.linalg.norm(state)
            break
    columns = []
    for x in range(2**k):
        state = zero
        for j in range(k):
            if (x >> j) & 1:
                state = _apply_pauli(state, logicals[j])
        columns.append(state)
    return np.stack(columns, axis=1)


def _assert_same_up_to_phase(actual: np.ndarray, expected: np.ndarray, what: str) -> None:
    phase = np.vdot(expected.reshape(-1), actual.reshape(-1)) / np.vdot(expected.reshape(-1), expected.reshape(-1))
    assert abs(abs(phase) - 1) < 1e-9, what
    np.testing.assert_allclose(actual, phase * expected, atol=1e-9, err_msg=what)


def _assert_statevector(stim, gate: dict, stabilizers: np.ndarray, logicals: np.ndarray) -> None:
    """The physical circuit on the encoded basis states is the logical circuit, up to one global phase."""
    n = stabilizers.shape[1] // 2
    k = logicals.shape[0] // 2
    encoded = _encoded_basis(stabilizers, logicals)
    actual = np.stack([_apply_ops(stim, encoded[:, x], gate["physical_ops"], n) for x in range(2**k)], axis=1)
    logical = np.stack(
        [_apply_ops(stim, np.eye(2**k)[:, x].astype(complex), gate["logical_ops"], k) for x in range(2**k)], axis=1
    )
    _assert_same_up_to_phase(actual, encoded @ logical, gate["id"])


def _permutation_phase(ops: list, n_qubits: int, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Basis states and phases (radians) after a circuit of X, CX, SWAP, CCX and diagonal phase gates."""
    state, phase = inputs.copy(), np.zeros(inputs.size)
    turns = {"z": math.pi, "s": math.pi / 2, "sdg": -math.pi / 2, "t": math.pi / 4, "tdg": -math.pi / 4}

    def bit(q: int) -> np.ndarray:
        return (state >> q) & 1

    for op in ops:
        gate, args = str(op[0]).lower(), list(op[1:])
        if gate in turns:
            phase += turns[gate] * bit(int(args[0]))
        elif gate == "u1":
            phase += float(args[0]) * bit(int(args[1]))
        elif gate == "cu1":
            phase += float(args[0]) * bit(int(args[1])) * bit(int(args[2]))
        elif gate == "cz":
            phase += math.pi * bit(int(args[0])) * bit(int(args[1]))
        elif gate == "x":
            state = state ^ (1 << int(args[0]))
        elif gate == "cx":
            state = state ^ (bit(int(args[0])) << int(args[1]))
        elif gate == "ccx":
            state = state ^ ((bit(int(args[0])) & bit(int(args[1]))) << int(args[2]))
        elif gate == "swap":
            a, b = int(args[0]), int(args[1])
            flip = bit(a) ^ bit(b)
            state = state ^ (flip << a) ^ (flip << b)
        else:
            raise AssertionError(f"{gate} is not a permutation or phase gate")
    return state, phase


def _assert_css_diagonal(gate: dict, sx: np.ndarray, lx: np.ndarray) -> None:
    """A diagonal gate on a CSS code: each code word `sum_s |x LX + s>` goes to its logical image with one phase.

    `sx` and `lx` are the `X` parts of the stabilizer and logical rows.
    """
    n, k = sx.shape[1], lx.shape[0]
    weights = 1 << np.arange(n, dtype=np.int64)
    coset = _rowspace(sx) @ weights if sx.size else np.zeros(1, dtype=np.int64)
    shifts = np.array([(np.array([(x >> j) & 1 for j in range(k)]) @ lx) % 2 @ weights for x in range(2**k)])
    images, logical_phase = _permutation_phase(gate["logical_ops"], k, np.arange(2**k, dtype=np.int64))
    reference = None
    for x in range(2**k):
        support = np.bitwise_xor(coset, shifts[x])
        state, phase = _permutation_phase(gate["physical_ops"], n, support)
        assert set(state.tolist()) == set(np.bitwise_xor(coset, shifts[images[x]]).tolist()), gate["id"]
        offset = np.mod(phase - logical_phase[x], 2 * math.pi)
        reference = offset[0] if reference is None else reference
        assert np.allclose(np.angle(np.exp(1j * (offset - reference))), 0, atol=1e-9), gate["id"]


# --------------------------------------------------------------------------
# The signed Stim oracle and the file checks.
# --------------------------------------------------------------------------


def _assert_signed_action(stim, tableau, logical_ops: list, stabilizers: np.ndarray, logicals: np.ndarray) -> None:
    """The circuit keeps every stabilizer with its sign and acts on the logicals exactly as `logical_ops`."""
    n = int(stabilizers.shape[1] // 2)
    k = int(logicals.shape[0] // 2)
    stabs = [_pauli(stim, row, n) for row in stabilizers]
    for s in stabs:
        assert _signed_member(stim, tableau(s), stabs) is True
    lx = [_pauli(stim, row, n) for row in logicals[:k]]
    lz = [_pauli(stim, row, n) for row in logicals[k:]]
    logical = _tableau(stim, logical_ops, k)

    def physical(q):
        xs, zs = q.to_numpy()
        out = stim.PauliString(n) * q.sign
        for j in range(k):
            if xs[j] and zs[j]:
                out = out * (lx[j] * lz[j]) * 1j
            elif xs[j]:
                out = out * lx[j]
            elif zs[j]:
                out = out * lz[j]
        return out

    for j in range(k):
        for axis, rep in (("X", lx[j]), ("Z", lz[j])):
            image = logical(stim.PauliString("_" * j + axis + "_" * (k - j - 1)))
            assert _signed_member(stim, physical(image) * tableau(rep), stabs) is True


def _assert_signed_matrix(stim, tableau, action: dict, n_qubits: int) -> None:
    """`action["symplectic"]` and `action["signs"]` are the tableau's images of the basis Paulis."""
    for i, (row, sign) in enumerate(zip(action["symplectic"], action["signs"], strict=True)):
        axis = "XZ"[i // n_qubits]
        image = tableau(stim.PauliString("_" * (i % n_qubits) + axis + "_" * (n_qubits - 1 - i % n_qubits)))
        expected = _pauli(stim, np.asarray(row), n_qubits) * (-1 if sign else 1)
        assert image == expected, (i, image, expected)


def _assert_physical_action(stim, tableau, action: dict, n_qubits: int) -> None:
    """A `local-clifford-permutation` action is the Pauli layer, the local Cliffords, then the permutation."""
    circuit = stim.Circuit()
    for q, letter in enumerate(action["pauli_correction"]):
        if letter != "I":
            circuit.append(letter, [q])
    for q, label in enumerate(action["local_cliffords"]):
        for gate in _LABEL_OPS[label]:
            circuit.append(gate.upper(), [q])
    local = _padded(stim, circuit, n_qubits)
    permutation = action["qubit_permutation"]
    for q in range(n_qubits):
        for axis in "XZ":
            image = local(stim.PauliString("_" * q + axis + "_" * (n_qubits - 1 - q)))
            xs, zs = image.to_numpy()
            # The state of qubit permutation[i] moves to qubit i.
            moved = stim.PauliString.from_numpy(xs=xs[permutation], zs=zs[permutation]) * image.sign
            assert tableau(stim.PauliString("_" * q + axis + "_" * (n_qubits - 1 - q))) == moved


def _family_code(spec, family: str, document: dict) -> tuple[np.ndarray, np.ndarray]:
    """The stabilizer and logical rows a family's circuits act on, the logical basis read from its JSON file."""
    basis = np.vstack(
        [
            np.asarray(document["logical_basis"][key], dtype=np.uint8).reshape(-1, 2 * document["physical_qubits"])
            for key in ("lx", "lz")
        ]
    )
    if family == "two-block-cx":
        from autkit.quantum.two_block_gates import doubled_css_code

        return doubled_css_code(spec)[0], basis
    return np.asarray(spec.s_symp, dtype=np.uint8), basis


def _check_exported(tmp_path: Path, result: dict, spec, stim) -> dict[str, int]:
    """Check every exported gate of a result against the oracles; the number of gates checked per family."""
    checked = {}
    for family, block in result["gates"].items():
        assert block["status"] in ("ok", "ok_partial_group_search"), (family, block.get("error"))
        document = json.loads((tmp_path / "gates" / f"{family}.json").read_text())
        stabilizers, logicals = _family_code(spec, family, document)
        n, k = document["physical_qubits"], document["logical_qubits"]
        assert logicals.shape == (2 * k, 2 * n)
        with (tmp_path / "gates" / f"{family}.pkl").open("rb") as handle:
            assert pickle.load(handle)["gates"] == document["gates"]
        checked[family] = 0
        for row, record, entry in zip(block["gates"], document["gates"], block.get("artifacts", []), strict=True):
            assert record["id"] == entry["gate"] == row["id"] and record["family"] == family
            assert record["physical_ops"] == row["physical_ops"] and record["logical_ops"] == row["logical_ops"]
            _assert_files_agree(stim, tmp_path, entry, record, n, k)
            physical = _tableau(stim, record["physical_ops"], n)
            if physical is not None:
                _assert_signed_action(stim, physical, record["logical_ops"], stabilizers, logicals)
                if record["physical_action"]["kind"] == "local-clifford-permutation":
                    _assert_physical_action(stim, physical, record["physical_action"], n)
            logical = _tableau(stim, record["logical_ops"], k)
            assert (logical is None) == (record["logical_action"]["kind"] == "non-clifford")
            if logical is not None:
                _assert_signed_matrix(stim, logical, record["logical_action"], k)
            if n <= 10:
                _assert_statevector(stim, record, stabilizers, logicals)
            if family in _DIAGONAL_FAMILIES:
                _assert_css_diagonal(record, stabilizers[:, :n][np.any(stabilizers[:, :n], axis=1)], logicals[:k, :n])
            checked[family] += 1
        assert checked[family] == block["count"]
    return checked


def _assert_files_agree(stim, root: Path, entry: dict, record: dict, n: int, k: int) -> None:
    """The QASM, Stim and JSON files of a gate describe the same physical and logical circuits."""
    for side, n_qubits in (("physical", n), ("logical", k)):
        ops = record[f"{side}_ops"]
        size, qasm_ops = _read_qasm((root / entry[f"{side}_qasm"]).read_text())
        assert size == n_qubits
        assert (root / entry[f"{side}_circuit"]).read_text().startswith(f"gate {record['id']} ")
        expected = _tableau(stim, ops, n_qubits)
        if expected is None:
            # A non-Clifford circuit of permutation and phase gates: compare on every basis state.
            inputs = np.arange(2**n_qubits, dtype=np.int64)
            ours, theirs = _permutation_phase(ops, n_qubits, inputs), _permutation_phase(qasm_ops, n_qubits, inputs)
            assert np.array_equal(ours[0], theirs[0])
            assert np.allclose(np.exp(1j * ours[1]), np.exp(1j * theirs[1]))
            assert side != "physical" or "physical_stim" not in entry
            continue
        assert _tableau(stim, qasm_ops, n_qubits) == expected
        if side == "physical":
            assert stim.Tableau.from_circuit(stim.Circuit((root / entry["physical_stim"]).read_text())) == expected


def _run(tmp_path: Path, code, kind: str, families) -> tuple[dict, object]:
    result = autkit.find_code_gates(
        code, kind=kind, families=families, out_dir=tmp_path, export_formats=EXPORT_FORMATS, seed=7, threads=1
    )
    assert result["status"] == "ok", result["errors"]
    return result, _with_logical_basis(_resolve_code_input(code, kind=kind))


@pytest.mark.parametrize(
    "name",
    [
        *_PANEL,
        *(
            # The 15-12 fold family compiles three large logical groups and exports long circuits.
            pytest.param(name, marks=pytest.mark.slow if name == "codetables-15-12-fold" else pytest.mark.medium)
            for name in _MEDIUM_PANEL
        ),
    ],
)
def test_every_exported_gate_acts_as_its_logical_circuit(tmp_path: Path, name: str) -> None:
    """Every gate of every family keeps the signed stabilizers and implements its logical circuit with its signs."""
    stim = import_stim()
    code, kind, families = {**_PANEL, **_MEDIUM_PANEL}[name]
    result, spec = _run(tmp_path, code, kind, families)
    checked = _check_exported(tmp_path, result, spec, stim)
    assert {family for family, count in checked.items() if not count} == {f for c, f in _NO_GATES if c == name}


def test_the_oracles_reject_a_wrong_pauli_correction(tmp_path: Path) -> None:
    """A logical circuit off by one logical Pauli fails the signed Stim, state-vector and coset oracles."""
    stim = import_stim()
    result, spec = _run(tmp_path, CODE_832, "css", ("fold", "diagonal"))
    stabilizers, logicals = np.asarray(spec.s_symp, dtype=np.uint8), np.asarray(spec.l_symp, dtype=np.uint8)
    for pauli in ("x", "z"):
        gate = dict(result["gates"]["fold"]["gates"][0])
        gate["logical_ops"] = [*gate["logical_ops"], (pauli, 1)]
        with pytest.raises(AssertionError):
            _assert_signed_action(
                stim, _tableau(stim, gate["physical_ops"], 8), gate["logical_ops"], stabilizers, logicals
            )
        with pytest.raises(AssertionError):
            _assert_statevector(stim, gate, stabilizers, logicals)
    ccz = dict(result["gates"]["diagonal"]["gates"][-1])
    ccz["logical_ops"] = [*ccz["logical_ops"], ("z", 2)]
    with pytest.raises(AssertionError):
        _assert_css_diagonal(ccz, np.ones((1, 8), dtype=np.uint8), logicals[:3, :8])
    with pytest.raises(AssertionError):
        _assert_statevector(stim, ccz, stabilizers, logicals)


def test_the_panel_reaches_non_clifford_diagonal_gates(tmp_path: Path) -> None:
    """[[8,3,2]] has a transversal logical CCZ: a level-3 gate with no Stim circuit, checked on the state vector."""
    result, _ = _run(tmp_path, CODE_832, "css", ("diagonal",))
    rows = result["gates"]["diagonal"]["gates"]
    assert [row["logical_action"] for row in rows if row["level"] == 3] == ["CCZ[0,1,2]"]
    (entry,) = [e for row, e in zip(rows, result["gates"]["diagonal"]["artifacts"], strict=True) if row["level"] == 3]
    assert "physical_stim" not in entry


def _random_local_clifford_code(rng: np.random.Generator, stim, stabilizers: np.ndarray) -> np.ndarray:
    """The code after a random qubit permutation and random single-qubit Cliffords (signs dropped)."""
    n = stabilizers.shape[1] // 2
    perm = rng.permutation(n)
    circuit = stim.Circuit()
    for q in range(n):
        for gate in rng.choice(["H", "S", "I"], size=3):
            circuit.append(str(gate), [q])
    tableau = _padded(stim, circuit, n)
    rows = []
    for row in stabilizers:
        image = tableau(_pauli(stim, row[np.concatenate([perm, n + perm])], n))
        xs, zs = image.to_numpy()
        rows.append(np.concatenate([xs, zs]).astype(np.int8))
    return np.asarray(rows)


def _random_stabilizer_code(rng: np.random.Generator, stim, n: int, k: int) -> np.ndarray:
    """`n - k` independent commuting stabilizers: the images of `Z_0..Z_{n-k-1}` under a random Clifford."""
    tableau = stim.Tableau.random(n)
    rows = []
    for q in range(n - k):
        xs, zs = tableau.z_output(q).to_numpy()
        rows.append(np.concatenate([xs, zs]).astype(np.int8))
    return np.asarray(rows)


@pytest.mark.parametrize("seed", range(6))
def test_random_stabilizer_codes_get_exact_gates(tmp_path: Path, seed: int) -> None:
    """Random local-Clifford images of small codes, and random stabilizer codes: every gate is exact."""
    stim = import_stim()
    rng = np.random.default_rng(seed)
    bases = [_five_qubit_code(), np.vstack([np.hstack([CODE_422["hx"], 0 * CODE_422["hx"]]),
                                            np.hstack([0 * CODE_422["hx"], CODE_422["hx"]])])]  # fmt: skip
    if seed < 4:
        stabilizers = _random_local_clifford_code(rng, stim, bases[seed % 2])
    else:
        stabilizers = _random_stabilizer_code(rng, stim, 5, 1 + seed % 2)
    result, spec = _run(tmp_path, {"stabilizers": stabilizers}, "qpcm", _GROUP_FAMILIES)
    _check_exported(tmp_path, result, spec, stim)


def test_automorphism_pickles_are_cycle_inputs(tmp_path: Path) -> None:
    """`swap-transversal.pkl` holds the searched generators in the interleaved cycle layout and reloads as the same group."""
    for code, kind in ((steane(), "css"), ({"stabilizers": _five_qubit_code()}, "qpcm")):
        result, spec = _run(tmp_path / kind, code, kind, _UNFOLDED)
        path = tmp_path / kind / "gates" / "swap-transversal.pkl"
        generators, order = load_cycle_automorphisms(path, spec.n)
        searched = np.asarray(result["automorphisms"]["generators"])
        ids = [int(row["id"].split(":")[1]) for row in result["gates"]["swap-transversal"]["gates"]]
        assert np.array_equal(generators, searched[ids]) and order == result["automorphisms"]["order"]
        reused = autkit.find_logical_group(code, kind=kind, automorphisms=str(path))
        assert reused["order"] == autkit.find_logical_group(code, kind=kind, automorphisms=result)["order"]
        assert autkit.find_code_gates(code, kind=kind, families="fold", automorphisms=str(path))["status"] == "ok"


def test_export_formats_select_the_files(tmp_path: Path) -> None:
    result = autkit.find_code_gates(CODE_422, families="fold", out_dir=tmp_path, export_formats=["txt"], seed=7)
    assert sorted(p.name for p in (tmp_path / "gates").iterdir()) == ["fold"]
    (entry, *_) = result["gates"]["fold"]["artifacts"]
    assert set(entry) == {"gate", "physical_circuit", "logical_circuit"}
    default = autkit.find_code_gates(CODE_422, families="fold", out_dir=tmp_path / "default", seed=7)
    assert set(default["gates"]["fold"]["artifacts"][0]) == {
        "gate", "physical_qasm", "physical_circuit", "physical_stim", "logical_qasm", "logical_circuit",
    }  # fmt: skip
    assert not (tmp_path / "default" / "gates" / "fold.pkl").exists()
    with pytest.raises(ValueError, match="unknown export format 'csv'"):
        autkit.find_code_gates(CODE_422, families="fold", out_dir=tmp_path, export_formats=["csv"])
    with pytest.raises(ValueError, match="pass out_dir"):
        autkit.find_code_gates(CODE_422, families="fold", export_formats=["json"])


def test_exports_are_deterministic(tmp_path: Path) -> None:
    """Two runs write byte-identical files in every format."""
    for run in ("a", "b"):
        _run(tmp_path / run, steane(), "css", _GATE_FAMILIES)
    files = sorted(path.relative_to(tmp_path / "a") for path in (tmp_path / "a").rglob("*") if path.is_file())
    assert {path.suffix for path in files} == {".json", ".pkl", ".qasm", ".stim", ".txt"}
    for path in files:
        assert (tmp_path / "a" / path).read_bytes() == (tmp_path / "b" / path).read_bytes(), path


def test_stim_text_covers_the_exported_clifford_gates() -> None:
    stim = import_stim()
    ops = [("h", 0), ("s", 0), ("sdg", 1), ("z", 2), ("x", 1), ("y", 2), ("cx", 0, 1), ("cz", 1, 2), ("swap", 0, 2)]
    ops += [("u1", math.pi / 2, 1), ("cu1", math.pi, 0, 2), ("sqrt_x", 1), ("xcx", 0, 1)]
    text = ops_to_stim(ops, n_qubits=3, label="physical automorphism")
    assert stim.Circuit(text).num_qubits == 3
    assert "S_DAG 1" in text and "CZ 0 2" in text and "SQRT_X 1" in text
    with pytest.raises(ValueError, match="Stim Clifford"):
        ops_to_stim([("t", 0)], n_qubits=1, label="physical diagonal")
    qasm = ops_to_qasm(ops, n_qubits=3, label="physical automorphism")
    assert "gate cz a,b" in qasm and "gate ccx" not in qasm and 'include "qelib1.inc"' not in qasm


def test_diagonal_keeps_a_level_gate_only_when_the_lower_levels_do_not_generate_it() -> None:
    """[[4,2,2]]: Z on each logical qubit at level 1, CZ at level 2, nothing new at level 3 (Steane: Z, then S)."""
    for code, expected in (
        (CODE_422, [("Z[0]", 1), ("Z[1]", 1), ("CZ[0,1]", 2)]),
        (steane(), [("Z[0]", 1), ("S[0]", 2)]),
    ):
        block = autkit.find_code_gates(code, families="diagonal", seed=7)["gates"]["diagonal"]
        assert [(g["logical_action"], g["level"]) for g in block["gates"]] == expected
        assert [row["new_count"] for row in block["levels"]] == [
            sum(1 for _, level in expected if level == t) for t in (1, 2, 3)
        ]


def test_two_block_cx_couples_two_copies_and_contains_the_transversal_cx() -> None:
    block = autkit.find_code_gates(steane(), families="two-block-cx", seed=7, threads=1)["gates"]["two-block-cx"]
    assert block["physical_qubits"] == 14 and block["logical_qubits"] == 2
    assert block["embedded_order"] == "1008" and block["embedded_group_scope"] == "full-code-group"
    by_source = {}
    for gate in block["gates"]:
        assert gate["cross_block_gate_count"] > 0
        by_source.setdefault(gate["source"], []).append(gate)
    forward, reverse = by_source["transversal-cx"]
    assert forward["physical_ops"] == [["cx", i, i + 7] for i in range(7)] and forward["logical_ops"] == [["cx", 0, 1]]
    assert reverse["logical_ops"] == [["cx", 1, 0]]


def test_compact_cp_actions_lower_to_exact_phase_circuits() -> None:
    for action, angle in (("CCT[0,1,2]", math.pi / 4), ("CCZ[0,1,2]", math.pi)):
        _phase, ops = cp_action_to_ops(action)
        assert ops and all(op[0] in {"cx", "u1"} for op in ops)
        for bits in range(8):
            state = [(bits >> i) & 1 for i in range(3)]
            work, phase = list(state), 0.0
            for op in ops:
                if op[0] == "cx" and work[op[1]]:
                    work[op[2]] ^= 1
                elif op[0] == "u1" and work[op[2]]:
                    phase += float(op[1])
            assert work == state
            assert math.isclose((phase - (angle if state == [1, 1, 1] else 0.0)) % (2 * math.pi), 0, abs_tol=1e-9)
    ops = physical_z_generator_ops("T^(1/8)31[8] T^(1/8)33[9]", 16)
    assert [op[2] for op in ops] == [8, 9]
    assert math.isclose(float(ops[0][1]), 31 * math.pi / 32) and math.isclose(float(ops[1][1]), 33 * math.pi / 32)


def test_fold_coverage_note_separates_exactness_from_class_coverage() -> None:
    partial = {"involution_search": {"complete": False, "stop_reason": "class budget"}}
    search, complete, note = _fold_search_coverage(partial, 2)
    assert not complete and search["stop_reason"] == "class budget" and "exactly validated" in note
    assert "found no valid fold gate" in _fold_search_coverage(partial, 0)[2]
    assert "none gives a fold gate" in _fold_search_coverage({"involution_search": {"complete": True}}, 0)[2]
    assert "not computed" in _fold_search_coverage({"involution_search": {"status": "not_requested"}}, 1)[2]


@pytest.mark.parametrize(
    ("args", "families"),
    [
        (["--hx", "1111", "--hz", "1111", "--families", ",".join(_GATE_FAMILIES)], _GATE_FAMILIES),
        (["--kind", "qpcm", "--families", ",".join(_GROUP_FAMILIES), "--formats", "json,qasm,pkl"], _GROUP_FAMILIES),
    ],
    ids=["css", "non-css"],
)
def test_gates_cli_writes_the_exported_files(tmp_path: Path, capsys, args: list[str], families) -> None:
    if "qpcm" in args:
        path = tmp_path / "five.txt"
        path.write_text("\n".join("".join(map(str, row)) for row in _five_qubit_code()) + "\n")
        args = ["--code", str(path), *args]
    out = tmp_path / "out"
    code = autkit_main(["gates", *args, "--out-dir", str(out), "--seed", "7"])
    report = capsys.readouterr().out
    assert code == 0, report
    assert report.startswith("=== autkit search report ===")
    for family in families:
        block = json.loads((out / "gates" / f"{family}.json").read_text())
        for entry in block.get("artifacts", []):
            assert all((out / path).is_file() for key, path in entry.items() if key != "gate")
    if "--formats" in args:
        assert {path.suffix for path in out.rglob("*") if path.is_file()} == {".json", ".qasm", ".pkl"}
        reused = autkit_main(["gates", *args[:-2], "--automorphisms", str(out / "gates" / "swap-transversal.pkl")])
        assert reused == 0, capsys.readouterr().out


def test_gates_cli_prints_json_and_rejects_a_missing_code(tmp_path: Path, capsys) -> None:
    assert autkit_main(["gates", "--hx", "1111", "--hz", "1111", "--families", "diagonal", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["families"] == ["diagonal"] and result["gates"]["diagonal"]["count"] == 3
    with pytest.raises(SystemExit):
        autkit_main(["gates"])


def test_family_files_hold_the_returned_blocks(tmp_path: Path) -> None:
    result = autkit.find_code_gates(CODE_422, families=("fold", "diagonal"), out_dir=tmp_path, seed=7, threads=1)
    for family in ("fold", "diagonal"):
        written = json.loads((tmp_path / "gates" / f"{family}.json").read_text())
        assert written["outcome"] == result["gates"][family]["outcome"] and "engine_payload" not in written


def test_every_family_accepts_all_cpu_threads() -> None:
    result = autkit.find_code_gates(CODE_422, families=_GATE_FAMILIES, seed=7, threads=-1)
    assert result["status"] == "ok", result["errors"]


def test_levels_need_the_diagonal_family() -> None:
    with pytest.raises(ValueError, match="levels apply"):
        autkit.find_code_gates(CODE_422, families=("fold",), levels=(1, 2))
    assert autkit.find_code_gates(CODE_422, families=("diagonal",), levels=(1,))["status"] == "ok"


def test_a_failed_shared_search_fails_the_group_families(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-ok shared search is the stage error: the families report it instead of ok with no gates."""
    import autkit.api as api
    from autkit.automorphism.result import SearchOutcome

    real = api._search_qpcm_group

    def failing(*args, **kwargs):
        group, _outcome, payload = real(*args, **kwargs)
        return group, SearchOutcome.FAILED, payload

    monkeypatch.setattr(api, "_search_qpcm_group", failing)
    result = autkit.find_code_gates(CODE_422, families=("swap-transversal", "diagonal"), seed=7, threads=1)
    assert result["gates"]["swap-transversal"]["status"] == "failed"
    assert result["gates"]["diagonal"]["status"] == "ok" and result["status"] == "partial"


def test_duplicate_generators_are_not_drops() -> None:
    from autkit.logical.gates import _skipped_status

    assert _skipped_status([{"generator": "1", "reason": "duplicate_automorphism"}]) == "ok"
    assert _skipped_status([{"generator": "1", "reason": "not_identity_qubit_permutation"}]) == "partial"


def test_diagram_columns_keep_every_wire_the_same_width() -> None:
    from autkit.logical.gate_export import ops_to_text

    text = ops_to_text([("swap", 0, 1), ("cx", 1, 2), ("cp", 0.785398163397448, 0, 2), ("h", 0)], n_qubits=3, label="t")
    wires = [line for line in text.splitlines() if line.startswith("q[")]
    assert len({len(line.rstrip()) for line in wires}) == 1, wires


def _dense_physical_action(ops: list, n: int) -> dict:
    """The physical action from the whole-circuit tableau, the reference for the wire-by-wire path."""
    from autkit.logical import gate_export
    from autkit.quantum.circuits import local_clifford_swap_ops
    from autkit.quantum.pauli_tableau import _clifford_circuit_signs, clifford_labels, sym2swaps

    symplectic, signs = gate_export._signed_action(ops, n)
    perm, blocks = sym2swaps(symplectic)
    _phases, labels = clifford_labels(blocks)
    frame = local_clifford_swap_ops(perm.tolist(), labels)
    flips = signs ^ (_clifford_circuit_signs(frame, n) // 2).astype(np.uint8)
    return {
        "kind": "local-clifford-permutation",
        "pauli_correction": gate_export._pauli_letters(flips[n:], flips[:n]),
        "local_cliffords": list(labels),
        "qubit_permutation": [int(q) for q in perm],
    }


@pytest.mark.parametrize("seed", range(40))
def test_local_clifford_permutation_actions_are_tracked_wire_by_wire(seed: int) -> None:
    """Single-qubit Cliffords and SWAPs give the tableau's action, signs and QPCM permutation, without a tableau."""
    from autkit.logical import gate_export
    from autkit.quantum.circuits import local_clifford_swap_ops
    from autkit.quantum.pauli_tableau import ops_to_symplectic

    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    gates = ["x", "y", "z", "h", "s", "sdg", "sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag", "u1", "swap"]
    ops: list = []
    for _ in range(int(rng.integers(0, 40))):
        gate = gates[int(rng.integers(len(gates)))]
        if gate == "swap" and n > 1:
            a, b = (int(q) for q in rng.choice(n, size=2, replace=False))
            ops.append(("swap", a, b))
        elif gate == "u1":
            ops.append(("u1", float(rng.integers(4)) * math.pi / 2, int(rng.integers(n))))
        elif gate != "swap":
            ops.append((gate, int(rng.integers(n))))
    clifford = gate_export._clifford_ops(ops)
    assert gate_export._local_permutation_parts(clifford, n) is not None
    action = gate_export._physical_action(ops, n)
    assert action == _dense_physical_action(ops, n)
    # The QPCM permutation read from the labels matches the frame tableau.
    symplectic = ops_to_symplectic(
        local_clifford_swap_ops(action["qubit_permutation"], action["local_cliffords"]), n_qubits=n
    )
    expected = [0] * (3 * n)
    for q in range(n):
        for block, row in enumerate((symplectic[n + q], symplectic[q], symplectic[q] ^ symplectic[n + q])):
            (p,) = np.flatnonzero(row[:n] | row[n:])
            expected[block * n + q] = (2 if row[p] and row[n + p] else 1 if row[p] else 0) * n + int(p)
    assert gate_export._qpcm_permutation(action, n) == expected


def test_qasm_and_stim_exports_build_no_gate_records(monkeypatch, tmp_path: Path) -> None:
    from autkit.logical import gate_export

    def refuse(*_args, **_kwargs):
        raise AssertionError("a gate record was built for formats that carry no action")

    monkeypatch.setattr(gate_export, "gate_record", refuse)
    result = autkit.find_code_gates(
        steane(), kind="css", out_dir=tmp_path, export_formats=["qasm", "stim"], seed=7, threads=1
    )
    assert result["status"] == "ok"
    assert any((tmp_path / "gates").rglob("*.qasm"))


def test_family_json_writes_each_matrix_row_on_one_line(tmp_path: Path) -> None:
    """Binary matrices take one line per row; the data reads back unchanged."""
    autkit.find_code_gates(steane(), kind="css", families="fold", out_dir=tmp_path, export_formats=["json"], seed=7)
    text = (tmp_path / "gates" / "fold.json").read_text()
    document = json.loads(text)
    rows = document["logical_basis"]["lx"]
    assert rows and all(json.dumps(row) in text for row in rows)


def _gate_signature(block: dict) -> tuple:
    """A family block's status, count and gates, independent of call order."""
    gates = sorted(json.dumps([g.get("physical_ops"), g.get("logical_ops")], sort_keys=True) for g in block["gates"])
    return block["status"], block["count"], tuple(gates)


_DEFAULT_CSS = ("swap-transversal", "fold", "transversal-clifford", "diagonal")
_GROUP = ("swap-transversal", "fold", "transversal-clifford")


@pytest.mark.parametrize(
    ("code", "kind", "families", "expected"),
    [
        (steane(), "css", "auto", _DEFAULT_CSS),
        (steane(), "css", "all", (*_DEFAULT_CSS, "two-block-cx")),
        (_five_qubit_code(), "qpcm", "auto", _GROUP),
        (_five_qubit_code(), "qpcm", "all", _GROUP),
    ],
    ids=["css-default", "css-all", "non-css-default", "non-css-all"],
)
def test_default_and_all_select_their_families_with_the_same_gates(code, kind: str, families: str, expected) -> None:
    # The default is the transversal families; "all" adds two-block-cx on CSS input. Each
    # family finds exactly the gates it finds on its own.
    combined = autkit.find_code_gates(code, kind=kind, families=families, seed=7, timeout_sec=None)
    assert combined["status"] == "ok", combined["errors"]
    assert tuple(combined["families"]) == expected
    if families == "auto":
        assert autkit.find_code_gates(code, kind=kind, seed=7)["families"] == list(expected)
    for family in expected:
        alone = autkit.find_code_gates(code, kind=kind, families=(family,), seed=7, timeout_sec=None)
        assert _gate_signature(combined["gates"][family]) == _gate_signature(alone["gates"][family]), family


def test_all_reaches_higher_hierarchy_levels() -> None:
    result = autkit.find_code_gates(steane(), families="all", levels=(1, 2, 3, 4), seed=7)
    assert result["status"] == "ok", result["errors"]
    assert result["engine"]["options"]["levels"] == [1, 2, 3, 4]
    alone = autkit.find_code_gates(steane(), families=("diagonal",), levels=(1, 2, 3, 4), seed=7)
    assert _gate_signature(result["gates"]["diagonal"]) == _gate_signature(alone["gates"]["diagonal"])


def test_all_keeps_the_finished_families_when_the_deadline_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    # two-block-cx runs last; a deadline it reaches leaves the earlier families' gates in place.
    import autkit.quantum.two_block_gates as two_block_module
    from autkit.runtime.deadline import DeadlineExceeded

    def slow_two_block(*_args, **_kwargs):
        raise DeadlineExceeded("the call deadline passed")

    monkeypatch.setattr(two_block_module, "two_block_gates", slow_two_block)
    result = autkit.find_code_gates(steane(), families="all", seed=7, timeout_sec=30)
    assert result["gates"]["two-block-cx"]["status"] == "timeout"
    for family in ("swap-transversal", "fold", "transversal-clifford", "diagonal"):
        assert result["gates"][family]["status"] == "ok" and result["gates"][family]["count"] > 0, family


def test_all_on_a_non_css_code_refuses_levels() -> None:
    with pytest.raises(ValueError, match="need a CSS code"):
        autkit.find_code_gates(_five_qubit_code(), kind="qpcm", families="all", levels=(1, 2, 3, 4))


def test_gates_cli_defaults_to_the_transversal_families_and_accepts_all(capsys) -> None:
    assert autkit_main(["gates", "--hx", "1111", "--hz", "1111", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["families"] == list(_DEFAULT_CSS)
    assert autkit_main(["gates", "--hx", "1111", "--hz", "1111", "--families", "all", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["families"] == [*_DEFAULT_CSS, "two-block-cx"]


def test_all_expands_inside_a_selection(capsys) -> None:
    result = autkit.find_code_gates(CODE_422, families=["two-block-cx", "all"], seed=7)
    assert result["families"] == ["two-block-cx", *_DEFAULT_CSS]
    assert result["status"] == "ok", result["errors"]
    assert autkit_main(["gates", "--hx", "1111", "--hz", "1111", "--families", "diagonal,all", "--json"]) == 0
    families = json.loads(capsys.readouterr().out)["families"]
    assert families[0] == "diagonal" and families[-1] == "two-block-cx" and len(families) == 5


def test_two_block_cx_is_off_by_default() -> None:
    plain = autkit.find_code_gates(steane(), seed=7)
    assert tuple(plain["families"]) == _DEFAULT_CSS
    added = autkit.find_code_gates(steane(), families=("swap-transversal", "two-block-cx"), seed=7)
    assert added["families"] == ["swap-transversal", "two-block-cx"] and added["status"] == "ok", added["errors"]


def test_third_level_gates_roundtrip_to_qiskit_circuits(tmp_path: Path) -> None:
    """Level-3 diagonal gates ([[8,3,2]] CCZ and [[15,1,3]] T) build exact Qiskit circuits."""
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator, Statevector

    h_hamming = np.array([[(col >> b) & 1 for col in range(1, 16)] for b in range(4)], dtype=np.int8)
    pair_rows = [h_hamming[i] & h_hamming[j] for i in range(4) for j in range(i + 1, 4)]
    qrm_15_1_3 = {"hx": h_hamming, "hz": np.vstack([h_hamming, pair_rows]).astype(np.int8)}

    for tag, code, expected_diag in (
        ("832", CODE_832, "CCZ[0,1,2]"),
        ("qrm15", qrm_15_1_3, "T[0]"),
    ):
        case_dir = tmp_path / tag
        result = autkit.find_code_gates(
            code, families=("diagonal",), levels=(1, 2, 3), out_dir=case_dir, seed=7, threads=2
        )
        assert result["status"] == "ok", result["errors"]
        spec = _with_logical_basis(_resolve_code_input(code, kind="css"))
        encoding = _encoded_basis(np.asarray(spec.s_symp, dtype=np.uint8), np.asarray(spec.l_symp, dtype=np.uint8))

        diag_rows = result["gates"]["diagonal"]["gates"]
        assert [row["logical_action"] for row in diag_rows if row["level"] == 3] == [expected_diag]
        assert autkit.logical_gate_membership(code, expected_diag, group="transversal", level=3)["member"] is True

        family = "diagonal"
        block = result["gates"][family]
        level3 = [i for i, row in enumerate(block["gates"]) if row["level"] == 3]
        assert level3, (tag, family)
        for idx in level3:
            physical_qc, logical_qc = autkit.gate_circuits(result, family, idx)
            entry = block["artifacts"][idx]
            loaded_phys = qiskit.qasm2.load(str(case_dir / entry["physical_qasm"]))
            loaded_log = qiskit.qasm2.load(str(case_dir / entry["logical_qasm"]))
            assert Operator(loaded_log).equiv(logical_qc), (tag, family, idx, "logical")
            if physical_qc.num_qubits <= 8:
                assert Operator(loaded_phys).equiv(physical_qc), (tag, family, idx, "physical")
            actual = np.column_stack(
                [Statevector(encoding[:, col]).evolve(physical_qc).data for col in range(encoding.shape[1])]
            )
            from_qasm = np.column_stack(
                [Statevector(encoding[:, col]).evolve(loaded_phys).data for col in range(encoding.shape[1])]
            )
            np.testing.assert_allclose(from_qasm, actual, atol=1e-12)
            expected = encoding @ Operator(logical_qc).data
            _assert_same_up_to_phase(actual, expected, f"{tag}/{family}/{idx}")
