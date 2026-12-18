"""Fixed-qubit transversal Clifford gates from a code automorphism group."""

from __future__ import annotations

import os
import time

import numpy as np

from .._finder.group_intersection import DEFAULT_MAX_NODES, block_stabilizer, lex_first_generators
from ..automorphism.certification import _cap_returned_generators
from ..matrix_io import _resolve_binary_matrix_input
from ..runtime.deadline import DeadlineExceeded, remaining_sec
from .pauli_tableau import (
    as_binary_matrix,
    automorphism_generator_is_valid,
    logical_paulis,
    run_automorphism_actions_native,
)
from .qpcm_constraints import coerce_permutation_rows


def local_clifford_group_order_expr(n_qubits: int) -> str:
    """Return the phase-free local Clifford order 6**n_qubits as a Leon expression."""
    n = int(n_qubits)
    if n <= 0:
        raise ValueError("n_qubits must be positive")
    return "6" if n == 1 else f"6^{n}"


def _transversal_payload_from_perms(
    *,
    method: str,
    stabilizers: np.ndarray,
    logicals: np.ndarray,
    n_qubits: int,
    automorphism_order: int | str,
    intersection_order: int | str,
    intersection: dict[str, object],
    permutations: object,
    timing_sec: float,
    compute_logical_order: bool = True,
    include_diagnostics: bool = False,
) -> dict[str, object]:
    inter_perms = coerce_permutation_rows(permutations, 3 * int(n_qubits))
    structured = run_automorphism_actions_native(stabilizers, logicals, inter_perms, include_physical_symplectic=False)
    artifacts, skipped = build_transversal_clifford_artifacts(
        structured_payload=structured,
        n_qubits=n_qubits,
        include_diagnostics=include_diagnostics,
    )
    # Logical order of the transversal-Clifford class: the order of the group
    # its validated generators induce on the encoded qubits, modulo Paulis.
    from ..logical.group import symplectic_group_order

    records = list(structured.get("generators", []))
    valid = [gen for gen in records if automorphism_generator_is_valid(gen)[0]]
    actions = [np.asarray(gen["uact"], dtype=np.uint8) for gen in valid if np.asarray(gen.get("uact", [])).size]
    logical_order = symplectic_group_order(actions) if compute_logical_order else None
    identity_by_dim: dict[int, np.ndarray] = {}

    def _is_nontrivial(mat: np.ndarray) -> bool:
        dim = int(mat.shape[0])
        eye = identity_by_dim.get(dim)
        if eye is None:
            eye = np.eye(dim, dtype=np.uint8)
            identity_by_dim[dim] = eye
        return not np.array_equal(mat, eye)

    return {
        "status": "ok",
        "method": str(method),
        "definition": "Aut(code) intersect product_i <H_i,S_i> in QPCM three-block form",
        "n": int(n_qubits),
        "local_clifford_group_order": local_clifford_group_order_expr(n_qubits),
        "automorphism_order": str(automorphism_order),
        "intersection_order": str(intersection_order),
        "logical_order": None if logical_order is None else str(logical_order),
        "logical_order_capped": compute_logical_order and logical_order is None,
        "nontrivial_logical_generators": sum(_is_nontrivial(a) for a in actions),
        "logical_order_validated": len(valid) == len(records),
        "intersection": dict(intersection),
        "structured_payload": dict(structured),
        "generator_count": int(len(artifacts) + len(skipped)),
        "valid_generator_count": int(len(artifacts)),
        "skipped_generator_count": int(len(skipped)),
        "skipped_generators": skipped,
        "generators": artifacts,
        "time_sec": float(timing_sec),
    }


def _cap_transversal_generators(payload: dict[str, object], max_generators: int) -> dict[str, object]:
    """Shorten the returned generator lists after the full set gave the orders."""
    out = _cap_returned_generators(payload, int(max_generators))
    if isinstance(out.get("intersection"), dict):
        out["intersection"] = _cap_returned_generators(out["intersection"], int(max_generators))
    return out


def find_transversal_clifford_generators(
    *,
    stabilizers: object,
    logicals: object = "",
    qpcm_generators: object,
    automorphism_order: int | str,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_generators: int = -1,
    compute_logical_order: bool = True,
    qubit_kernel: dict[str, object] | None = None,
    include_diagnostics: bool = False,
) -> dict[str, object]:
    """Find the qubit-fixing kernel of a tripled QPCM automorphism group.

    Args:
        stabilizers: Symplectic stabilizer rows.
        logicals: Symplectic logical rows; empty derives a canonical basis.
        qpcm_generators: Tripled QPCM permutation generators.
        automorphism_order: Order of their group.
        max_nodes: Subgroup-search node budget; 0 is unbounded.
        max_generators: Returned-generator cap; -1 keeps all. Artifact export
            uses every kernel generator.
        compute_logical_order: Compute logical_order; False leaves it None.
        qubit_kernel: Precomputed block_stabilizer result; None computes it.
        include_diagnostics: Include dense physical actions and logical text.

    Returns:
        A JSON-serializable dictionary with status="ok", exact intersection_order,
        automorphism_order, logical_order, generators (deduplicated validated
        gate artifacts), generator_count, intersection metadata and time_sec.
    """
    s_rows = as_binary_matrix(stabilizers)
    if s_rows.shape[1] % 2:
        raise ValueError("stabilizers must be binary symplectic rows in [X|Z] form")
    n_qubits = int(s_rows.shape[1] // 2)
    l_rows = _resolve_logicals(s_rows, logicals)
    qpcm = coerce_permutation_rows(qpcm_generators, 3 * n_qubits)
    started = time.perf_counter()
    kernel = (
        block_stabilizer(qpcm, 3 * n_qubits, n_blocks=n_qubits, fix_blocks=True, max_nodes=int(max_nodes))
        if qubit_kernel is None
        else qubit_kernel
    )
    remaining_sec()  # do not run post-deadline readability or logical-action work
    kernel_order = kernel.get("order")
    if kernel_order is None:
        raise RuntimeError("block_stabilizer returned no order")
    readable_perms = _readable_generators(kernel["generators"], order=int(str(kernel_order)))
    remaining_sec()  # do not run post-deadline logical-action/order work if lex-first hit the deadline
    payload = _cap_transversal_generators(
        _transversal_payload_from_perms(
            method="qubit-kernel",
            stabilizers=s_rows,
            logicals=l_rows,
            n_qubits=n_qubits,
            automorphism_order=automorphism_order,
            intersection_order=str(kernel_order),
            intersection={key: value for key, value in kernel.items() if key != "generators"},
            permutations=readable_perms,
            timing_sec=time.perf_counter() - started,
            compute_logical_order=compute_logical_order,
            include_diagnostics=include_diagnostics,
        ),
        max_generators,
    )
    remaining_sec()  # the whole result is inside the caller's deadline
    return payload


# Approximate permutation-entry work allowance; sorting and allocator costs
# are not charged. Large-degree, large-order kernels keep their strong generators.
_READABLE_GENERATOR_MAX_WORK = 1 << 28
_READABLE_GENERATOR_MAX_DEGREE = 128


def _readable_generators(generators: list[list[int]], *, order: int | None = None) -> list[list[int]]:
    """A generating set of the lexicographically first elements that extend the group.

    This prefers single-axis-swap gates such as `S` and `H` on every qubit
    over the chain's strong generators. A group whose search needs more than
    the approximate `_READABLE_GENERATOR_MAX_WORK` allowance keeps the strong
    generators. Above degree 128, only known orders at most 4096 are searched.
    The choice only affects presentation, so a search that meets the call
    deadline also keeps the strong generators.
    """
    if not generators:
        return generators
    if len(generators[0]) > _READABLE_GENERATOR_MAX_DEGREE and (order is None or order > 4096):
        return generators
    try:
        chosen = lex_first_generators(generators, len(generators[0]), max_work=_READABLE_GENERATOR_MAX_WORK)
    except DeadlineExceeded:
        return generators
    return generators if chosen is None else chosen


def build_transversal_clifford_artifacts(
    *,
    structured_payload: dict[str, object],
    n_qubits: int,
    include_diagnostics: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Return exact circuits for fixed-qubit local Clifford generators (dense texts with `include_diagnostics`)."""
    from .circuits import _automorphism_circuit_artifacts

    return _automorphism_circuit_artifacts(
        structured_payload=structured_payload,
        n_qubits=n_qubits,
        fixed_qubits=True,
        include_diagnostics=include_diagnostics,
    )


def _resolve_logicals(stabilizers: np.ndarray, logicals: object) -> np.ndarray:
    if logicals is None:
        l_rows = np.zeros((0, stabilizers.shape[1]), dtype=np.int8)
    elif isinstance(logicals, (str, os.PathLike)):
        text = str(logicals).strip()
        l_rows = _resolve_binary_matrix_input(text) if text else np.zeros((0, stabilizers.shape[1]), dtype=np.int8)
    else:
        l_rows = as_binary_matrix(logicals)
    if l_rows.shape[0] == 0:
        if l_rows.shape[1] not in (0, stabilizers.shape[1]):
            raise ValueError("logical rows must match stabilizer width")
        lx, lz = logical_paulis(stabilizers)
        l_rows = np.vstack([lx, lz]).astype(np.int8, copy=False)
    if l_rows.shape[1] != stabilizers.shape[1]:
        raise ValueError("logical rows must match stabilizer width")
    return l_rows


__all__ = [
    "build_transversal_clifford_artifacts",
    "find_transversal_clifford_generators",
    "local_clifford_group_order_expr",
]
