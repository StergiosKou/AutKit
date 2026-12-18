"""Gate circuits: the Qiskit pair of every gate, signed synthesis and the converted automorphism generators."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from _code_fixtures import CODE_422, CODE_422_TEXT, _circuit, _pauli, _rowspace, _signed_member, rotated_surface, steane

import autkit
import autkit.quantum.pauli_tableau as pauli_tableau
from autkit.quantum.circuits import circuit_from_ops
from autkit.quantum.codeword_store import save_low_weight_codewords
from autkit.quantum.css_code import resolve_css_code_inputs


def test_automorphism_generator_validation_rejects_non_symplectic_logical_action() -> None:
    valid, reason = pauli_tableau.automorphism_generator_is_valid(
        {
            "us_is_symplectic": True,
            "mapped_stabilizers_sign_ok": True,
            "mapped_logicals_sign_ok": True,
            "uact": np.zeros((4, 4), dtype=np.int8),
        }
    )

    assert not valid
    assert reason == "logical_symplectic_check_failed"


def test_qpcm_graph_native_defaults_to_stable_rank_support(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    def fake_find_graph_automorphisms(_qpcm, **kwargs):
        captured.update(kwargs)
        return {"status": "ok", "order": "1", "generators": []}

    monkeypatch.setattr(pauli_tableau, "_find_graph_automorphisms_impl", fake_find_graph_automorphisms)
    symplectic = np.asarray([[1, 0, 0, 1]], dtype=np.int8)
    stored = np.asarray(pauli_tableau.aut_encode_qpcm(symplectic), dtype=np.int8)
    save_low_weight_codewords(tmp_path / "in.cw.npz", stored)

    pauli_tableau.run_qpcm_automorphism_graph_native(
        symplectic,
        tmp_dir=str(tmp_path),
        store_in=str(tmp_path / "in.cw.npz"),
        store_out=str(tmp_path / "out.cw.npz"),
    )

    assert captured["low_weight_class_count"] == 0
    assert captured["include_check_nodes"] is False
    assert captured["include_support_nodes"] is True
    assert str(captured["store_in"]) == str(tmp_path / "in.cw.npz")
    assert "vectors" not in captured
    assert captured["store_out"] == str(tmp_path / "out.cw.npz")


def test_low_weight_feed_report_requires_exact_store_provenance() -> None:
    from autkit.quantum.pauli_tableau import automorphism_low_weight_feed_report

    # Stability-only provenance remains heuristic evidence.
    store_fed = automorphism_low_weight_feed_report(
        {
            "low_weight_stable_batches": 0,
            "low_weight_stop_reason": "",
            "desauto_invariant_rows_complete": False,
            "codeword_input_provenance": {
                "low_weight_stable_batches": 1024,
                "low_weight_stop_reason": "stability-target",
                "completion_exact": False,
            },
        }
    )
    assert store_fed["aut_order_lower_bound_only"] is True
    assert store_fed["feed_saturated"] is False
    assert store_fed["feed_saturated_via_store_provenance"] is False

    exact_store = automorphism_low_weight_feed_report(
        {
            "low_weight_stable_batches": 0,
            "low_weight_stop_reason": "",
            "codeword_input_provenance": {
                "low_weight_stable_batches": 0,
                "low_weight_stop_reason": "trial-budget",
                "desauto_invariant_rows_complete": True,
                "desauto_invariant_rows_span_input_rank": True,
                "desauto_invariant_metric": "hamming",
                "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
            },
        }
    )
    assert exact_store["aut_order_lower_bound_only"] is False
    assert exact_store["feed_saturated"] is True
    assert exact_store["feed_saturated_via_store_provenance"] is True

    # Provenance from an UNSATURATED generating run must not lift the flag.
    unsaturated_store = automorphism_low_weight_feed_report(
        {
            "low_weight_stable_batches": 0,
            "codeword_input_provenance": {
                "low_weight_stable_batches": 0,
                "low_weight_stop_reason": "trial-budget",
            },
        }
    )
    assert unsaturated_store["aut_order_lower_bound_only"] is True
    assert unsaturated_store["feed_saturated_via_store_provenance"] is False


def test_discovered_circuit_pairs_act_identically_on_the_code_space(tmp_path):
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator

    sx, lx, _, _ = resolve_css_code_inputs(**CODE_422_TEXT)
    # Independent CSS encoding: |b_L> is the uniform X-stabilizer coset b LX.
    words = _rowspace(sx)
    n, k = sx.shape[1], lx.shape[0]
    encoding = np.zeros((2**n, 2**k))
    for b in range(2**k):
        shift = (np.array([(b >> j) & 1 for j in range(k)]) @ lx) % 2
        indices = (words ^ shift) @ (2 ** np.arange(n))
        encoding[indices, b] = 1 / math.sqrt(len(words))
    families = ("swap-transversal", "transversal-clifford", "fold", "diagonal")
    result = autkit.find_code_gates(
        CODE_422, families=families, levels=(2, 3), threads=1, strict=True, out_dir=tmp_path
    )
    for family in families:
        block = result["gates"][family]
        assert block["gates"] and block["count"] == len(block["artifacts"])
        for index, entry in enumerate(block["artifacts"]):
            physical, logical = autkit.gate_circuits(result, family, index)
            actual = Operator(physical).data @ encoding
            expected = encoding @ Operator(logical).data
            phase = np.vdot(expected, actual) / 2**k
            assert abs(abs(phase) - 1) < 1e-10, (family, index)
            np.testing.assert_allclose(actual, phase * expected, atol=1e-10, err_msg=f"{family}/{index}")
            for kind, circuit in (("physical", physical), ("logical", logical)):
                exported = qiskit.qasm2.load(str(tmp_path / entry[f"{kind}_qasm"]))
                assert Operator(exported).equiv(circuit), (family, index, kind)
            if family == "transversal-clifford":
                assert all(item.operation.num_qubits == 1 for item in physical.data)
    assert any(
        "swap" in autkit.gate_circuits(result, "swap-transversal", index)[0].count_ops()
        for index in range(result["gates"]["swap-transversal"]["count"])
    )


def test_fractional_phases_and_idle_qubits_survive_conversion():
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator

    phase = math.pi / 7
    circuit = circuit_from_ops([("u1", -math.pi / 8, 0), ("cu1", math.pi / 4, 0, 1)], n_qubits=3, global_phase=phase)
    expected = np.diag([np.exp(1j * (phase - math.pi / 8 * (b & 1) + math.pi / 4 * ((b & 3) == 3))) for b in range(8)])
    np.testing.assert_allclose(Operator(circuit).data, expected, atol=1e-12)
    assert circuit.num_qubits == 3
    assert "q_2" in str(circuit.draw("text"))
    assert circuit_from_ops([], n_qubits=0).num_qubits == 0


@pytest.mark.parametrize("n", [1, 2, 4])
def test_signed_synthesis_matches_an_independent_clifford(n):
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Clifford, random_clifford

    from autkit.quantum.pauli_tableau import symplectic_to_clifford_ops

    expected = random_clifford(n, seed=31)
    count, ops = symplectic_to_clifford_ops(expected.symplectic_matrix, signs=expected.phase)
    assert count == n
    assert Clifford(circuit_from_ops(ops, n_qubits=n)) == expected


@pytest.mark.parametrize(
    "ops",
    [[("unknown", 0)], [("h", 0.5)], [("cx", 0, 0)], [("h", 2)], [("u1", math.nan, 0)], [("h", True)]],
)
def test_invalid_operations_are_rejected_instead_of_dropped(ops):
    with pytest.raises(ValueError):
        circuit_from_ops(ops, n_qubits=2)


def test_qiskit_operation_aliases_keep_sqrt_x_spellings() -> None:
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator

    from autkit.quantum.circuits import circuit_from_ops

    expected = qiskit.QuantumCircuit(2)
    expected.sx(0)
    expected.sxdg(1)
    actual = circuit_from_ops([("sqrt_x", 0), ("sqrt_x_dag", 1)], n_qubits=2)
    assert Operator(actual).equiv(expected)


_FIVE_QUBIT = np.array(
    [
        [1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
    ],
    dtype=np.int8,
)


@pytest.mark.parametrize(
    "code, kind, family",
    [
        (CODE_422, "css", "swap-transversal"),
        (dict(zip(("hx", "hz"), steane(), strict=True)), "css", "swap-transversal"),
        (rotated_surface(3), "css", "swap-transversal"),
        (rotated_surface(3), "css", "fold"),
        (_FIVE_QUBIT, "qpcm", "swap-transversal"),
    ],
    ids=["4-2-2", "steane", "rotated-surface-3", "rotated-surface-3-fold", "five-qubit"],
)
def test_exported_circuits_preserve_the_stabilizers_and_act_as_stated(code, kind, family) -> None:
    """Each exported physical circuit maps every stabilizer to a +stabilizer and every logical as its logical circuit says."""
    stim = pytest.importorskip("stim")
    from autkit._code_spec import _resolve_code_input
    from autkit.matrix_io import parse_binary_matrix_text

    block = autkit.find_code_gates(code, kind=kind, families=family, seed=7, threads=1)["gates"][family]
    stabilizers = np.asarray(_resolve_code_input(code, kind=kind).s_symp)
    n = stabilizers.shape[1] // 2
    basis = [parse_binary_matrix_text(block["logical_basis"][key], strip_separators=True) for key in ("lx", "lz")]
    s_paulis = [_pauli(stim, row, n) for row in stabilizers]
    lx, lz = ([_pauli(stim, row, n) for row in rows] for rows in basis)
    k = len(lx)

    def physical(logical):
        xs, zs = logical.to_numpy()
        out = stim.PauliString(n) * logical.sign
        for j in range(k):
            out = out * (lx[j] * lz[j] * 1j if xs[j] and zs[j] else lx[j] if xs[j] else lz[j] if zs[j] else 1)
        return out

    assert block["gates"]
    for gate in block["gates"]:
        tableau = stim.Tableau.from_circuit(_circuit(stim, gate["physical_ops"], n))
        logical = stim.Tableau.from_circuit(_circuit(stim, gate["logical_ops"], k))
        assert all(_signed_member(stim, tableau(s), s_paulis) for s in s_paulis)
        for j in range(k):
            for axis, rep in (("X", lx[j]), ("Z", lz[j])):
                image = logical(stim.PauliString("_" * j + axis + "_" * (k - j - 1)))
                assert _signed_member(stim, physical(image) * tableau(rep), s_paulis) is True, gate["id"]


def test_gate_circuits_without_qiskit_names_the_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "qiskit", None)
    found = autkit.find_code_gates(([[1, 1, 1, 1]], [[1, 1, 1, 1]]), families="fold")
    with pytest.raises(ImportError, match=r"pip install 'autkit\[qiskit\]'"):
        autkit.gate_circuits(found, "fold", 0)


@pytest.mark.parametrize("name", ["cnot", "sx", "sxdg", "p", "cp", "H", "CX"])
def test_circuit_operations_take_only_the_documented_names(name: str) -> None:
    # Aliases and other cases were mapped silently (cnot to cx, H to h).
    args = (0.5, 0, 1) if name in ("p", "cp") else (0, 1) if name in ("cnot", "CX") else (0,)
    with pytest.raises(ValueError, match="unsupported circuit gate"):
        circuit_from_ops([(name, *args)], n_qubits=2)
    with pytest.raises(ValueError, match="unsupported circuit gate"):
        autkit.logical_gate_membership(CODE_422, "H_0", group=[([(name, *args)], None)])
