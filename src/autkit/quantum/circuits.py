"""Validated gate lists and optional Qiskit circuits for gate-search results."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from qiskit import QuantumCircuit


# The operation names, exactly as written (no aliases, no case folding), and their qubit counts.
_ARITY = {
    **dict.fromkeys(("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag"), 1),
    **dict.fromkeys(("cx", "cz", "swap", "xcx", "ycy"), 2),
    "u1": 1,
    "cu1": 2,
    "ccx": 3,
}


def _qubit_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("n_qubits must be a nonnegative integer")
    return int(value)


def _angle(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("phase angles must be finite real numbers")
    return float(value)


def _normalize_operations(ops: Sequence[Sequence[object]], *, n_qubits: int | None = None) -> list[tuple[object, ...]]:
    n = None if n_qubits is None else _qubit_count(n_qubits)
    clean: list[tuple[object, ...]] = []
    for raw in ops:
        if len(raw) == 0 or not isinstance(raw[0], str):
            raise ValueError(f"invalid circuit operation: {raw!r}")
        gate = raw[0]
        if gate not in _ARITY:
            raise ValueError(f"unsupported circuit gate: {gate!r}; the operations are {', '.join(_ARITY)}")
        phase = gate in ("u1", "cu1")
        if len(raw) != 1 + int(phase) + _ARITY[gate]:
            raise ValueError(f"wrong number of arguments for {gate}: {raw!r}")
        qubits = raw[2:] if phase else raw[1:]
        if any(
            isinstance(q, bool) or not isinstance(q, Integral) or q < 0 or (n is not None and int(q) >= n)
            for q in qubits
        ):
            raise ValueError(f"qubit indices must be integers in range: {raw!r}")
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"circuit operation has repeated qubits: {raw!r}")
        clean.append((gate, *((_angle(raw[1]),) if phase else ()), *(int(cast(Integral, q)) for q in qubits)))
    return clean


def _qiskit_circuit(
    ops: Sequence[tuple[object, ...]], *, n_qubits: int, name: str | None, global_phase: float
) -> QuantumCircuit:
    try:
        from qiskit import QuantumCircuit, qasm2
    except ImportError as ex:
        raise ImportError("Qiskit circuits need the qiskit extra: python -m pip install 'autkit[qiskit]'") from ex

    from .pauli_tableau import _ops_to_qasm_line

    if n_qubits:
        header = f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{n_qubits}];\n'
        circuit = qasm2.loads(
            header + "\n".join(_ops_to_qasm_line(op) for op in ops),
            custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS,
        )
    else:
        circuit = QuantumCircuit(0)
    if name is not None:
        circuit.name = name
    circuit.global_phase = global_phase
    return circuit


def circuit_from_ops(
    ops: Sequence[Sequence[object]], *, n_qubits: int, name: str | None = None, global_phase: float = 0.0
) -> QuantumCircuit:
    """Build a Qiskit circuit from AutKit operations, preserving qubit order.

    Operations are `('h', q)`, `('cx', control, target)`, etc., named exactly
    x, y, z, h, s, sdg, t, tdg, sqrt_x, sqrt_x_dag, sqrt_y, sqrt_y_dag, cx,
    cz, swap, xcx, ycy and ccx (no aliases, no other case). Phase operations
    are `('u1', angle, q)` or `('cu1', angle, control, target)` with
    radians. Invalid operations raise. Qiskit
    is imported only when called; install the `qiskit` extra to use it.
    The returned circuit supports Qiskit's `draw('text')` and `draw('mpl')`.
    """
    n = _qubit_count(n_qubits)
    clean = _normalize_operations(ops, n_qubits=n)
    return _qiskit_circuit(clean, n_qubits=n, name=name, global_phase=_angle(global_phase))


def _gate_operations(gate: Mapping[str, Any], *, logical: bool) -> Sequence[Sequence[object]]:
    value = gate.get("logical_ops" if logical else "physical_ops")
    if isinstance(value, (list, tuple)):
        return value
    raise ValueError(f"gate has no {'logical' if logical else 'physical'} circuit operations")


def gate_circuits(result: Mapping[str, Any], family: str, index: int = 0) -> tuple[QuantumCircuit, QuantumCircuit]:
    """Build physical and logical Qiskit circuits for a found gate (requires extra `qiskit`).

    Args:
        result: Result dictionary returned by `find_code_gates`.
        family: Gate family name in `result["gates"]`.
        index: Zero-based gate index within `result["gates"][family]["gates"]`.

    Returns:
        `(physical, logical)` Qiskit `QuantumCircuit` pair in the search's logical basis.

    Example:
        >>> import autkit
        >>> gates = autkit.find_code_gates(([[1, 1, 1, 1]], [[1, 1, 1, 1]]), families="fold")
        >>> physical, logical = autkit.gate_circuits(gates, "fold", 0)
        >>> print(physical.num_qubits, logical.num_qubits)
        4 2
    """
    block = result["gates"][family]
    gate = block["gates"][index]
    # `two-block-cx` gates act on two copies of the code.
    qubits = {
        False: block.get("physical_qubits", result["code"]["n"]),
        True: block.get("logical_qubits", result["code"]["k"]),
    }
    circuits = [
        circuit_from_ops(
            _gate_operations(gate, logical=logical),
            n_qubits=qubits[logical],
            name=f"{family} {index} {'logical' if logical else 'physical'}",
            global_phase=gate.get("logical_global_phase" if logical else "physical_global_phase", 0.0),
        )
        for logical in (False, True)
    ]
    return circuits[0], circuits[1]


def _automorphism_circuit_artifacts(
    *,
    structured_payload: dict[str, object],
    n_qubits: int,
    fixed_qubits: bool = False,
    include_diagnostics: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Build exact circuits from converted automorphism generators.

    Generators with the same qubit permutation, single-qubit Cliffords,
    logical action and Pauli correction are one gate. The dense
    `2n x 2n` physical symplectic and `2k x 2k` logical action texts are
    added with `include_diagnostics`.
    """
    import numpy as np

    from ..automorphism._value_contract import normalize_json_value
    from .pauli_tableau import (
        _sign_fixed_clifford_ops,
        as_binary_matrix,
        automorphism_generator_is_valid,
        binary_block_text,
        binary_row_text,
        blocks_from_clifford_labels,
        ops_summary_text,
        swaps2sym,
    )

    identity_perm = list(range(int(n_qubits)))
    artifacts: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    seen: set[tuple[object, ...]] = set()

    for idx, gen_obj in enumerate(cast(Sequence[object], structured_payload.get("generators", []))):
        if not isinstance(gen_obj, dict):
            continue
        gen = dict(gen_obj)
        label = str(gen.get("index", idx))
        valid, reason = automorphism_generator_is_valid(gen)
        if not valid:
            skipped.append({"generator": label, "reason": str(reason)})
            continue
        perm = [int(x) for x in list(gen.get("qubit_permutation", []))]
        if fixed_qubits and perm != identity_perm:
            skipped.append({"generator": label, "reason": "not_identity_qubit_permutation"})
            continue
        labels = [str(x) for x in list(gen.get("single_qubit_cliffords", []))]
        uact = np.asarray(gen.get("uact", []), dtype=np.uint8)
        up = np.asarray(gen.get("up", []), dtype=np.uint8).reshape(-1)
        key = (tuple(perm), tuple(labels), uact.shape, uact.tobytes(), up.tobytes())
        if key in seen:
            skipped.append(
                {
                    "generator": label,
                    "reason": "duplicate_transversal_clifford" if fixed_qubits else "duplicate_automorphism",
                }
            )
            continue
        seen.add(key)
        correction_text = binary_row_text(up) if up.size else ""
        try:
            logical_ops = _sign_fixed_clifford_ops(as_binary_matrix(uact), 0)[1] if uact.size else []
        except (RuntimeError, ValueError, TypeError, AttributeError, IndexError) as ex:
            skipped.append({"generator": label, "reason": f"logical_synthesis_failed: {type(ex).__name__}: {ex}"})
            continue
        phys_ops = _local_clifford_ops(gen)
        artifact: dict[str, object] = {
            "generator": label,
            "physical_pauli_correction": correction_text,
            "physical_gates": normalize_json_value(phys_ops),
            "physical_gate_count": int(len(phys_ops)),
            "physical_ops_summary": ops_summary_text(phys_ops),
            "logical_action_gates": normalize_json_value(logical_ops),
            "logical_gate_count": int(len(logical_ops)),
            "logical_ops_summary": ops_summary_text(logical_ops),
            "qubit_permutation": perm,
            "single_qubit_cliffords": labels,
            "us_is_symplectic": bool(gen.get("us_is_symplectic", False)),
            "mapped_stabilizers_sign_ok": bool(gen.get("mapped_stabilizers_sign_ok", False)),
            "mapped_logicals_sign_ok": bool(gen.get("mapped_logicals_sign_ok", False)),
        }
        if include_diagnostics:
            us = gen.get("us")
            artifact["physical_symplectic"] = binary_block_text(
                swaps2sym(perm, blocks_from_clifford_labels(labels)) if us is None else us
            )
            artifact["logical_action"] = binary_block_text(uact)
        artifacts.append(artifact)
    return artifacts, skipped


def _local_clifford_ops(gen: Mapping[str, object]) -> list[tuple[object, ...]]:
    """The physical circuit of one automorphism generator.

    Its Pauli correction `up`, then the single-qubit Cliffords, then the
    qubit permutation as SWAPs.
    """
    from .pauli_tableau import pauli_row_ops

    perm = [int(x) for x in cast(Sequence[int], gen.get("qubit_permutation", []))]
    labels = [str(x) for x in list(cast(Sequence[object], gen.get("single_qubit_cliffords", [])))]
    return list(pauli_row_ops(gen.get("up", []))) + local_clifford_swap_ops(perm, labels)


def local_clifford_swap_ops(perm: Sequence[int], labels: Sequence[str]) -> list[tuple[object, ...]]:
    """The single-qubit Cliffords `labels` (one per qubit) followed by the qubit permutation `perm` as SWAPs."""
    from .pauli_tableau import ops_from_local_clifford_label, swap_ops_from_permutation

    ops = [op for q, label in enumerate(labels) for op in ops_from_local_clifford_label(str(label), int(q))]
    return ops + list(swap_ops_from_permutation(perm))
