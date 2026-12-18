"""Transversal-Clifford groups: orders against known references (five-qubit, Steane, 4-2-2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import STEANE_LX, _five_qubit_code, _split_symp, steane

from autkit.automorphism.native_runtime import resolve_working_desauto_path
from autkit.quantum.pauli_tableau import logical_paulis, run_qpcm_automorphism_native
from autkit.quantum.transversal_clifford import (
    find_transversal_clifford_generators,
    local_clifford_group_order_expr,
)

# Steane [[7,1,3]] stabilizer rows and the transversal X/Z logical rows.
STEANE_ROWS = (_split_symp(*steane()), _split_symp(STEANE_LX, STEANE_LX))


def _require_desauto_backend(tmp_path: Path) -> None:
    _path, note = resolve_working_desauto_path(tmp_dir=str(tmp_path))
    if "smoke=ok" not in str(note):
        pytest.skip(f"desauto backend unavailable: {note}")


def _assert_transversal_payload(payload: dict, *, n_qubits: int) -> None:
    assert payload["status"] == "ok"
    assert payload["local_clifford_group_order"] == local_clifford_group_order_expr(n_qubits)
    assert int(payload["intersection_order"]) > 1
    assert int(payload["valid_generator_count"]) > 0
    assert not payload["intersection"].get("generators_truncated", False)
    seen: set[str] = set()
    for item in payload["generators"]:
        assert list(item.get("qubit_permutation", [])) == list(range(n_qubits))
        labels = [str(x) for x in item.get("single_qubit_cliffords", [])]
        assert len(labels) == n_qubits and any(label != "I" for label in labels)
        key = repr(
            [item.get(f) for f in ("single_qubit_cliffords", "logical_action_gates", "physical_pauli_correction")]
        )
        assert key not in seen
        seen.add(key)


def _transversal(stabilizers: np.ndarray, logicals: np.ndarray, tmp_path: Path) -> dict:
    qpcm_generators, aut_order, _search = run_qpcm_automorphism_native(stabilizers, threads=1, tmp_dir=str(tmp_path))
    return find_transversal_clifford_generators(
        stabilizers=stabilizers,
        logicals=logicals,
        qpcm_generators=qpcm_generators,
        automorphism_order=aut_order,
    )


def test_five_qubit_transversal_cliffords_are_the_order_three_axis_cycle(tmp_path: Path) -> None:
    _require_desauto_backend(tmp_path)
    H = _five_qubit_code()
    LX, LZ = logical_paulis(H)
    payload = _transversal(H, np.vstack([LX, LZ]).astype(np.int8), tmp_path)
    _assert_transversal_payload(payload, n_qubits=5)
    assert int(payload["intersection_order"]) == 3
    # Either generator of the same cyclic order-three subgroup.
    patterns = {tuple(item["single_qubit_cliffords"]) for item in payload["generators"]}
    assert patterns & {("HS",) * 5, ("SH",) * 5}


def test_steane_transversal_cliffords_via_native_intersection(tmp_path: Path) -> None:
    _require_desauto_backend(tmp_path)
    payload = _transversal(*STEANE_ROWS, tmp_path)
    _assert_transversal_payload(payload, n_qubits=7)
    summaries = {str(item.get("logical_ops_summary", "")) for item in payload["generators"]}
    assert any("h q[0]" in summary or "s q[0]" in summary for summary in summaries)


def test_logical_synthesis_failure_is_recorded_and_skipped(monkeypatch):
    """A generator whose logical circuit cannot be synthesized never shows up as an identity circuit."""
    from autkit.quantum import pauli_tableau
    from autkit.quantum.transversal_clifford import build_transversal_clifford_artifacts

    def broken(_matrix, _target):
        raise RuntimeError("synth exploded")

    # The sign-fixed synthesis behind every logical circuit.
    monkeypatch.setattr(pauli_tableau, "_sign_fixed_clifford_ops", broken)
    gen = {
        "index": 0,
        "us": np.eye(4, dtype=np.int8),
        "uact": np.eye(2, dtype=np.int8),
        "up": np.zeros(4, dtype=np.int8),
        "us_is_symplectic": True,
        "mapped_stabilizers_sign_ok": True,
        "mapped_logicals_sign_ok": True,
        "qubit_permutation": [0, 1],
        "single_qubit_cliffords": ["I", "I"],
    }
    artifacts, skipped = build_transversal_clifford_artifacts(structured_payload={"generators": [gen]}, n_qubits=2)
    assert artifacts == []
    assert skipped == [{"generator": "0", "reason": "logical_synthesis_failed: RuntimeError: synth exploded"}]


def _lex_first_by_closure(generators: list[list[int]]) -> list[list[int]]:
    """Oracle: enumerate the group, then greedily take the least element outside the span."""

    def closure(gens: list[tuple[int, ...]]) -> set[tuple[int, ...]]:
        found = {tuple(range(len(generators[0])))}
        frontier = list(found)
        while frontier:
            frontier = [y for x in frontier for g in gens if (y := tuple(x[i] for i in g)) not in found]
            found.update(frontier)
        return found

    group = closure([tuple(g) for g in generators])
    chosen: list[tuple[int, ...]] = []
    span = closure(chosen)
    for element in sorted(group):
        if len(span) == len(group):
            break
        if element not in span:
            chosen.append(element)
            span = closure(chosen)
    return [list(g) for g in chosen]


def _compose(*perms: list[int]) -> list[int]:
    out = list(range(len(perms[0])))
    for perm in perms:
        out = [out[i] for i in perm]
    return out


def _random_permutation_groups() -> list[list[list[int]]]:
    rng = np.random.default_rng(11)
    groups = []
    for degree in (1, 4, 6, 9, 12):
        for count in (1, 2, 3):
            gens = []
            for _ in range(count):
                perm = list(range(degree))
                support = rng.choice(degree, size=min(degree, int(rng.integers(1, 5))), replace=False)
                images = rng.permutation(support)
                for point, image in zip(support, images, strict=True):
                    perm[int(point)] = int(image)
                gens.append(perm)
            groups.append(gens)
    groups.append([[1, 2, 3, 4, 5, 6, 0], [6, 5, 4, 3, 2, 1, 0]])  # dihedral of order 14
    groups.append([[1, 0, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]])  # symmetric of order 720
    return groups


@pytest.mark.parametrize("generators", _random_permutation_groups())
def test_readable_generators_are_the_lexicographically_first_generating_set(generators) -> None:
    from autkit.quantum.transversal_clifford import _readable_generators

    assert _readable_generators(generators) == _lex_first_by_closure(generators)


@pytest.mark.parametrize("n", [8, 12])
def test_readable_kernel_generators_are_the_axis_swaps_beyond_order_4096(n: int) -> None:
    from autkit.quantum.transversal_clifford import _readable_generators

    swaps = []
    for q in range(n):
        perm = list(range(3 * n))
        perm[n + q], perm[2 * n + q] = perm[2 * n + q], perm[n + q]
        swaps.append(perm)
    mixed = [_compose(*swaps[q : q + 3]) for q in range(n - 2)] + swaps[-2:]
    assert sorted(_readable_generators(mixed)) == sorted(swaps)


def test_large_kernel_skips_readability_search(monkeypatch) -> None:
    from autkit.quantum import transversal_clifford as module

    def unexpected(*args, **kwargs):
        pytest.fail("large kernels must not spend the lex-first work allowance")

    monkeypatch.setattr(module, "lex_first_generators", unexpected)
    swap = list(range(600))
    swap[0], swap[1] = swap[1], swap[0]
    generators = [swap]
    assert module._readable_generators(generators) is generators
    assert module._readable_generators(generators, order=2**200) is generators


def test_readable_generators_keep_the_strong_generators_past_the_work_budget(monkeypatch) -> None:
    from autkit.quantum import transversal_clifford as module

    swaps = []
    for q in range(4):
        perm = list(range(12))
        perm[4 + q], perm[8 + q] = perm[8 + q], perm[4 + q]
        swaps.append(perm)
    mixed = [_compose(swaps[0], swaps[1]), swaps[1], _compose(swaps[2], swaps[3]), swaps[3]]
    monkeypatch.setattr(module, "_READABLE_GENERATOR_MAX_WORK", 10)
    assert module._readable_generators(mixed) == mixed


def test_readable_generators_keep_the_strong_generators_at_the_deadline(monkeypatch) -> None:
    """The lex-first choice only affects presentation: a search that meets the deadline returns the input."""
    from autkit.quantum import transversal_clifford
    from autkit.runtime.deadline import DeadlineExceeded

    def deadline(*args, **kwargs):
        raise DeadlineExceeded("call deadline passed")

    monkeypatch.setattr(transversal_clifford, "lex_first_generators", deadline)
    generators = [[1, 0, 2], [1, 2, 0]]
    assert transversal_clifford._readable_generators(generators, order=6) is generators
