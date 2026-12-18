"""Find gates coupling two copies of a CSS code.

The family includes transversal CX and descended embedded automorphisms.
The second copy's logical qubit j has index k + j.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from .._code_spec import CodeSpec, _basis_text
from .css_code import css_symplectic_rows
from .embedded_codes import _binary_block_diag


def doubled_css_code(spec: CodeSpec) -> tuple[np.ndarray, np.ndarray]:
    """The `[X|Z]` stabilizer and `[LX; LZ]` logical rows of two copies of a CSS code."""
    if spec.SX is None or spec.SZ is None or spec.LX is None or spec.LZ is None:
        raise ValueError("two-block-cx family requires CSS matrices (kind='css')")
    blocks = (_binary_block_diag(np.asarray(m, dtype=np.int8)) for m in (spec.SX, spec.LX, spec.SZ, spec.LZ))
    s_symp, l_symp = css_symplectic_rows(*blocks)
    return s_symp.astype(np.uint8), l_symp.astype(np.uint8)


def _circuit_of(us: np.ndarray) -> list[tuple[object, ...]]:
    """A circuit of a symplectic action: local Cliffords and SWAPs when it is one, else a synthesized circuit."""
    from .circuits import local_clifford_swap_ops
    from .pauli_tableau import clifford_labels, sym2swaps, symplectic_to_clifford_ops

    try:
        perm, blocks = sym2swaps(us)
    except ValueError:
        return list(symplectic_to_clifford_ops(us)[1])
    _phases, labels = clifford_labels(blocks)
    return local_clifford_swap_ops(perm, labels)


def _exact_gate(context: dict[str, Any], ops: list[tuple[object, ...]]) -> dict[str, Any]:
    """The physical circuit (with the Pauli layer that keeps every stabilizer sign) and its exact logical circuit."""
    from .pauli_tableau import (
        _apply_clifford_ops,
        _tableau_image_residuals,
        circuit_logical_action,
        pauli_row_ops,
        symplectic_to_clifford_ops,
    )

    n, k = int(context["n"]), int(context["k"])
    tableau = context["T"]
    moved_phases, moved_rows = _apply_clifford_ops(tableau, ops, context["pT"])
    _coords, _uact, residuals = _tableau_image_residuals(
        moved_phases, moved_rows, context["pT"], context["Tinv"], k, context["T_cross"]
    )
    # A Pauli on the destabilizer of each stabilizer whose sign flips restores it.
    correction = np.zeros(2 * n, dtype=np.uint8)
    for i in np.flatnonzero(residuals[: n - k] == 2):
        correction ^= tableau[int(i) + n].astype(np.uint8)
    physical = pauli_row_ops(correction) + ops
    action = circuit_logical_action(context, physical)
    if action is None:
        raise RuntimeError("a descended two-block generator does not preserve the doubled stabilizer group")
    uact, signs = action
    logical = list(symplectic_to_clifford_ops(uact, signs=signs // 2)[1]) if k else []
    return {"physical_ops": physical, "logical_ops": logical}


def _cross_block_gate_count(ops: list[tuple[object, ...]], n: int) -> int:
    """How many two-qubit gates of a circuit act across the two copies of `n` qubits."""
    count = 0
    for op in ops:
        qubits = [int(q) for q in op[1:] if isinstance(q, (int, np.integer))]  # phase gates carry a float angle
        if len(qubits) == 2 and (qubits[0] < n) != (qubits[1] < n):
            count += 1
    return count


def two_block_gates(spec: CodeSpec, *, seed: int, threads: int, tmp_dir: str | None) -> dict[str, Any]:
    """The `two-block-cx` family block of a CSS code.

    Args:
        spec: The CSS code.
        seed: Seed of the embedded automorphism search.
        threads: Worker threads of that search.
        tmp_dir: Scratch root of that search.

    Returns:
        The family block: `status`, `count`, `gates` (rows with `id`,
        `source`, `physical_ops` on `2n` qubits, `logical_ops` on `2k` logical
        qubits and `cross_block_gate_count`), `physical_qubits`,
        `logical_qubits`, `logical_basis` (of the doubled code) and the
        embedded group it came from (`embedded_order`,
        `embedded_group_scope`, `descended_generator_count`).
    """
    from .embedded_automorphisms import find_embedded_automorphisms
    from .embedded_codes import EmbeddingSpec
    from .pauli_tableau import _build_exact_tableau_context, ops_to_symplectic

    n = int(spec.n)
    stabilizers, logicals = doubled_css_code(spec)
    found = find_embedded_automorphisms(
        cast(Any, {"hx": spec.SX, "hz": spec.SZ, "lx": spec.LX, "lz": spec.LZ}),
        embedding=EmbeddingSpec.two_copy_blocks(n),
        seed=seed,
        threads=threads,
        tmp_dir=tmp_dir,
        timeout_sec=None,  # the call deadline bounds the search
    )
    context = _build_exact_tableau_context(stabilizers, logicals)
    candidates: list[tuple[str, list[tuple[object, ...]]]] = [
        ("transversal-cx", [("cx", i, n + i) for i in range(n)]),
        ("transversal-cx", [("cx", n + i, i) for i in range(n)]),
    ]
    candidates += [(f"embedded-automorphism:{i}", _circuit_of(us)) for i, us in enumerate(found.original_generators)]
    rows: list[dict[str, Any]] = []
    seen: set[bytes] = set()
    for source, ops in candidates:
        coupling = _cross_block_gate_count(ops, n)
        if coupling == 0:
            continue  # a product of single-copy gates
        gate = _exact_gate(context, ops)
        # One gate per physical Clifford: its symplectic action and the Pauli layer.
        key = ops_to_symplectic(gate["physical_ops"], n_qubits=2 * n).tobytes() + repr(gate["logical_ops"]).encode()
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "id": f"two-block-cx:{len(rows)}",
                "source": source,
                **gate,
                "physical_gate_count": len(gate["physical_ops"]),
                "cross_block_gate_count": coupling,
            }
        )
    return {
        "status": "ok",
        "count": len(rows),
        "gates": rows,
        "physical_qubits": 2 * n,
        "logical_qubits": 2 * int(spec.k or 0),
        # Two copies of the code's basis: aligned exactly when the code's basis is the supplied one.
        "logical_basis": {
            **_basis_text(logicals, spec),
            "aligned_to_input": spec.l_symp is not None and not spec.logical_basis_repaired,
        },
        "embedded_order": found.embedded_order,
        "embedded_group_scope": found.group_scope,
        "descended_generator_count": len(found.original_generators),
    }
