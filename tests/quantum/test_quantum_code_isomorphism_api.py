"""Constraint-aware isomorphism between two quantum codes."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import SURFACE_13_TEXT, validate_qpcm_permutation

import autkit
from autkit._finder import leon as leon_helpers
from autkit._linalg.gf2_rref import gf2_rref_rows
from autkit.automorphism.code_isomorphism_search import validate_binary_code_isomorphism
from autkit.automorphism.native_runtime import resolve_working_desauto_path
from autkit.quantum import code_isomorphism as quantum_iso
from autkit.quantum.code_isomorphism import QuantumCodeIsomorphismLimitError
from autkit.quantum.css_code import resolve_css_code_inputs
from autkit.quantum.pauli_tableau import aut_encode_qpcm
from autkit.quantum.qpcm_constraints import (
    qubit_permutation_invariant_rows,
    tripled_identity_rows,
)
from autkit.runtime.deadline import DeadlineExceeded

# The asymmetric commuting stabilizers X0, Z1, Y2.
PRODUCT = np.asarray([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]], dtype=np.int8)
QUBIT_SWAP_02 = np.asarray([2, 1, 0], dtype=np.int64)


def _find(left, right, *, kind="qpcm", action="qubit-permutation", **kwargs):
    return autkit.find_code_isomorphism(left, right, kind=kind, action=action, **kwargs)


def _validate(left, right, permutation, *, kind="qpcm", action="qubit-permutation"):
    return autkit.validate_code_isomorphism(left, right, permutation, kind=kind, action=action)


def _tripled_qubit_permutation(permutation: np.ndarray) -> np.ndarray:
    n = int(permutation.size)
    return np.concatenate([permutation, permutation + n, permutation + 2 * n])


def _local_h_on_first_qubit(n: int) -> np.ndarray:
    permutation = np.arange(3 * n, dtype=np.int64)
    permutation[0], permutation[n] = permutation[n], permutation[0]
    return permutation


def _ok_backend(permutation: np.ndarray) -> dict[str, object]:
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(int(permutation.size), dtype=np.int64)
    return {
        "status": "ok",
        "isomorphic": True,
        "return_code": 0,
        "permutation_right_to_left": permutation.tolist(),
        "permutation_left_to_right": inverse.tolist(),
    }


def test_pure_qubit_invariant_set_has_documented_nested_supports() -> None:
    rows = qubit_permutation_invariant_rows(3)
    assert rows.shape == (9, 9)
    for qubit in range(3):
        assert np.flatnonzero(rows[qubit]).tolist() == [qubit]
        assert np.flatnonzero(rows[3 + qubit]).tolist() == [qubit, 3 + qubit]
        assert np.flatnonzero(rows[6 + qubit]).tolist() == [qubit, 3 + qubit, 6 + qubit]


def test_qpcm_pure_qubit_positive_is_independently_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    tripled_rl = _tripled_qubit_permutation(QUBIT_SWAP_02)
    right = aut_encode_qpcm(PRODUCT)[:, tripled_rl][:, :6]
    captured: dict[str, np.ndarray] = {}

    def fake_backend(code_left, code_right, vectors_left, vectors_right, **_kwargs):
        captured.update(left=np.asarray(code_left), right=np.asarray(code_right), vectors=np.asarray(vectors_left))
        assert np.array_equal(vectors_left, vectors_right)
        return _ok_backend(tripled_rl)

    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", fake_backend)
    result = _find(PRODUCT, right)
    assert result["isomorphic"] and result["mapping_verified"] and result["positive_result_certified"]
    assert result["negative_result_certified"] is False
    assert result["permutation_right_to_left"] == tripled_rl.tolist()
    assert result["qubit_permutation_right_to_left"] == QUBIT_SWAP_02.tolist()
    assert result["constraint"]["semantics"] == "setwise-invariant-rows-not-rowspan"
    assert result["constraint"]["materialized"] is True
    assert np.array_equal(captured["vectors"], qubit_permutation_invariant_rows(3))
    assert validate_binary_code_isomorphism(captured["left"], captured["right"], tripled_rl)
    assert _validate(PRODUCT, right, tripled_rl)


def test_local_clifford_positive_accepts_axis_map_but_pure_validator_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    tripled_rl = _local_h_on_first_qubit(3)
    right = aut_encode_qpcm(PRODUCT)[:, tripled_rl][:, :6]

    def fake_backend(_left, _right, vectors_left, vectors_right, **_kwargs):
        # The constraint rows on both sides, then each side's rowspace feed.
        assert np.array_equal(vectors_left[:3], tripled_identity_rows(3))
        assert np.array_equal(vectors_right[:3], tripled_identity_rows(3))
        return _ok_backend(tripled_rl)

    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", fake_backend)
    result = _find(PRODUCT, right, action="local-clifford")
    assert result["isomorphic"] is True and result["qubit_permutation_right_to_left"] == [0, 1, 2]
    assert validate_qpcm_permutation(result["permutation_right_to_left"], 3).tolist() == tripled_rl.tolist()
    assert _validate(PRODUCT, right, tripled_rl, action="local-clifford")
    with pytest.raises(ValueError, match="p ⊕ p ⊕ p"):
        _validate(PRODUCT, right, tripled_rl)
    # A backend positive outside the requested action is never reported.
    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", lambda *_a, **_k: _ok_backend(tripled_rl))
    with pytest.raises(RuntimeError, match="outside the requested physical action"):
        _find(PRODUCT, right)


def test_css_tuple_uses_same_exact_tripled_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    hx = np.asarray([[1, 1, 0]], dtype=np.int8)
    hz = np.asarray([[0, 0, 1]], dtype=np.int8)
    tripled_rl = _tripled_qubit_permutation(QUBIT_SWAP_02)
    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", lambda *_a, **_k: _ok_backend(tripled_rl))
    right = (hx[:, QUBIT_SWAP_02], hz[:, QUBIT_SWAP_02])
    result = _find((hx, hz), right, kind="css")
    assert result["kind"] == "css" and result["isomorphic"] is True
    assert result["qubit_permutation_right_to_left"] == QUBIT_SWAP_02.tolist()
    assert _validate((hx, hz), right, tripled_rl, kind="css")


def test_redundant_rows_are_removed_before_commutation_and_search(monkeypatch: pytest.MonkeyPatch) -> None:
    redundant = np.vstack([PRODUCT, PRODUCT[0], PRODUCT[0] ^ PRODUCT[1], np.zeros(6, dtype=np.int8)])
    seen: dict[str, tuple[int, int]] = {}

    def fake_backend(code_left, code_right, _vectors_left, _vectors_right, **_kwargs):
        seen.update(left=tuple(np.asarray(code_left).shape), right=tuple(np.asarray(code_right).shape))
        return {"status": "ok", "isomorphic": False, "return_code": 1}

    right = PRODUCT.copy()  # same rank, genuinely different rowspace
    right[0] = np.asarray([0, 0, 0, 1, 0, 0], dtype=np.int8)
    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", fake_backend)
    result = _find(redundant, right)
    assert result["isomorphic"] is False and result["negative_result_certified"] is True
    assert seen == {"left": (3, 9), "right": (3, 9)}
    noncommuting = np.asarray([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int8)
    with pytest.raises(ValueError, match="stabilizers must commute"):
        _find(noncommuting, noncommuting, action="local-clifford")


@pytest.mark.parametrize("value", (True, 1.5, "10"))
def test_max_invariant_bytes_rejects_nonintegers(value: object) -> None:
    with pytest.raises(TypeError, match="max_invariant_bytes"):
        _find(PRODUCT, PRODUCT, max_invariant_bytes=value)


def test_resource_preflight_happens_before_invariant_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(_n: int) -> np.ndarray:
        raise AssertionError("constraint constructor ran before its allocation preflight")

    monkeypatch.setattr(quantum_iso, "qubit_permutation_invariant_rows", forbidden)
    left = np.asarray([[1, 0, 0, 0]], dtype=np.int8)
    right = np.asarray([[0, 1, 0, 0]], dtype=np.int8)
    with pytest.raises(QuantumCodeIsomorphismLimitError, match="allocation estimate") as exc_info:
        _find(left, right, max_invariant_bytes=0)
    assert exc_info.value.reason == "max_invariant_bytes"
    assert exc_info.value.required_bytes > exc_info.value.maximum_bytes == 0
    # Analytic paths (zero rowspace, identical rowspaces) never allocate invariant rows.
    zero = np.zeros((4, 6), dtype=np.int8)
    zero_result = _find(zero, zero[:1], max_invariant_bytes=0)
    assert zero_result["method"] == "analytic-zero-stabilizer-rowspace"
    assert zero_result["constraint"]["materialized"] is False
    identity_result = _find(PRODUCT, np.vstack([PRODUCT, PRODUCT[0]]), max_invariant_bytes=0)
    assert identity_result["method"] == "analytic-identical-stabilizer-rowspace"
    assert identity_result["mapping_verified"] is True


@pytest.mark.parametrize(
    ("error", "action"),
    [
        (DeadlineExceeded("desauto -iso -code reached the call deadline"), "qubit-permutation"),
        (FileNotFoundError("desauto"), "local-clifford"),
    ],
    ids=["timeout", "unavailable"],
)
def test_backend_timeout_and_unavailable_are_inconclusive(monkeypatch, error, action) -> None:
    def failing(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(leon_helpers, "run_leon_code_isomorphism", failing)
    result = _find(
        np.asarray([[1, 0, 0, 0]], dtype=np.int8),
        np.asarray([[0, 1, 0, 0]], dtype=np.int8),
        action=action,
        timeout_sec=30,  # the call's own deadline turns a backend timeout into an inconclusive result
    )
    assert result["isomorphic"] is None and result["negative_result_certified"] is False
    if action == "qubit-permutation":
        assert result["outcome"] == "inconclusive"
    else:
        assert "unavailable" in result["reason"]


@pytest.mark.parametrize(
    ("kind", "action", "error"),
    [
        (None, "qubit-permutation", TypeError),
        ("auto", "qubit-permutation", ValueError),
        ("QPCM-ish", "qubit-permutation", ValueError),
        ("qpcm", None, TypeError),
        ("qpcm", "permutation", ValueError),
        ("qpcm", "clifford", ValueError),
    ],
)
def test_kind_and_action_must_be_explicit_and_canonical(kind, action, error) -> None:
    with pytest.raises(error):
        autkit.find_code_isomorphism(PRODUCT, PRODUCT, kind=kind, action=action)


@pytest.mark.parametrize(
    ("permutation", "error"),
    (([*range(8), 8.0], TypeError), ([*range(8), True], TypeError), ([*range(1, 10)], ValueError)),
)
def test_quantum_validator_uses_strict_zero_based_integer_maps(permutation, error) -> None:
    with pytest.raises(error):
        _validate(PRODUCT, PRODUCT, permutation, action="local-clifford")


def test_zero_qubit_identity_map_remains_valid_without_constraints() -> None:
    empty = np.zeros((0, 0), dtype=np.int8)
    assert _validate(empty, empty, [])
    result = _find(empty, empty, action="local-clifford", max_invariant_bytes=0)
    assert result["isomorphic"] is True
    assert result["permutation_right_to_left"] == result["qubit_permutation_right_to_left"] == []


def _allowed_tripled_permutations(n: int, *, local_clifford: bool):
    """Yield the complete requested action for a tiny differential oracle."""
    axis_group = list(itertools.permutations(range(3)))
    for qubits in itertools.permutations(range(n)):
        axis_products = itertools.product(axis_group, repeat=n) if local_clifford else [((0, 1, 2),) * n]
        for axes in axis_products:
            permutation = np.empty(3 * n, dtype=np.int64)
            for target_qubit, source_qubit in enumerate(qubits):
                for target_axis in range(3):
                    permutation[target_axis * n + target_qubit] = axes[target_qubit][target_axis] * n + source_qubit
            yield permutation


def _random_commuting_stabilizers(rng: np.random.Generator, n: int, rank: int) -> np.ndarray:
    candidates = [np.asarray(bits, dtype=np.int8) for bits in itertools.product((0, 1), repeat=2 * n) if any(bits)]
    rng.shuffle(candidates)
    selected: list[np.ndarray] = []
    for candidate in candidates:
        if selected:
            rows = np.asarray(selected, dtype=np.int8)
            if np.any((rows[:, :n] @ candidate[n:] + rows[:, n:] @ candidate[:n]) & 1):
                continue
        if int(gf2_rref_rows(np.asarray([*selected, candidate], dtype=np.int8)).shape[0]) != len(selected) + 1:
            continue
        selected.append(candidate)
        if len(selected) == rank:
            break
    return np.asarray(selected, dtype=np.int8)


def test_small_exact_backend_matches_exhaustive_physical_action_oracle(tmp_path: Path) -> None:
    try:
        _path, note = resolve_working_desauto_path(tmp_dir=str(tmp_path))
    except RuntimeError as exc:
        if "ownership tracking" in str(exc):
            pytest.skip(str(exc))
        raise
    if "smoke=ok" not in str(note):
        pytest.skip(f"desauto backend unavailable: {note}")

    rng = np.random.default_rng(20260809)
    for n in (1, 2, 3):
        for _case in range(3):
            left = _random_commuting_stabilizers(rng, n, int(rng.integers(1, n + 1)))
            right = _random_commuting_stabilizers(rng, n, int(rng.integers(1, n + 1)))
            left_qpcm, right_qpcm = aut_encode_qpcm(left), aut_encode_qpcm(right)
            for action in ("qubit-permutation", "local-clifford"):
                allowed = _allowed_tripled_permutations(n, local_clifford=action == "local-clifford")
                truth = any(validate_binary_code_isomorphism(left_qpcm, right_qpcm, p) for p in allowed)
                result = _find(left, right, action=action, tmp_dir=str(tmp_path))
                assert result["isomorphic"] is truth and result["search_complete"] is True
                if truth:
                    assert _validate(left, right, result["permutation_right_to_left"], action=action)


def test_small_rowspaces_join_the_feed_and_decide_quickly() -> None:
    sx, _lx, sz, _lz = resolve_css_code_inputs(**SURFACE_13_TEXT)
    perm = np.random.default_rng(3).permutation(sx.shape[1])
    result = autkit.find_code_isomorphism((sx, sz), (sx[:, perm], sz[:, perm]), kind="css", action="qubit-permutation")
    assert result["outcome"] == "isomorphic" and result["constraint"]["rowspace_feed"] is True


def _symplectic(paulis: list[str]) -> np.ndarray:
    n = len(paulis[0])
    rows = np.zeros((len(paulis), 2 * n), dtype=np.int8)
    for i, word in enumerate(paulis):
        for q, p in enumerate(word):
            rows[i, q], rows[i, n + q] = p in "XY", p in "ZY"
    return rows


def test_five_qubit_code_tables_form_is_a_local_clifford_image_of_the_cyclic_form() -> None:
    stim = pytest.importorskip("stim")
    tables = ["YIZXY", "ZXIZY", "ZIXYZ", "IZZZZ"]  # the codetables.de [[5,1,3]] stabilizers
    cyclic = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    left, right = _symplectic(tables), _symplectic(cyclic)

    permutation_only = _find(left, right, action="qubit-permutation")
    assert permutation_only["isomorphic"] is False and permutation_only["negative_result_certified"] is True

    found = _find(left, right, action="local-clifford")
    assert found["isomorphic"] is True and found["mapping_verified"] is True
    image = found["permutation_right_to_left"]
    assert _validate(left, right, image, action="local-clifford")

    # Rebuild the local Clifford from the tripled map and check it with Stim. A Pauli on one
    # qubit is the one whose tripled vector [x, z, x^z] is zero in a column: 0 -> Z, 1 -> X, 2 -> Y.
    n, axis = 5, "ZXY"
    xs, zs = [], []
    for q in range(n):
        cols = {axis[b]: image[b * n + q] for b in range(3)}
        target = {c % n for c in cols.values()}.pop()
        for pauli, out in (("X", xs), ("Z", zs)):
            word = stim.PauliString(n)
            word[target] = axis[cols[pauli] // n]
            out.append(word)
    clifford = stim.Tableau.from_conjugated_generators(xs=xs, zs=zs)
    images = [clifford(stim.PauliString(word)) for word in cyclic]
    expected = {str(stim.PauliString(word)) for word in tables}
    group = set()
    for bits in itertools.product([0, 1], repeat=len(images)):
        product = stim.PauliString(n)
        for bit, word in zip(bits, images):
            if bit:
                product *= word
        group.add(str(product))
    assert expected <= group  # the signed stabilizer groups agree


@pytest.mark.parametrize("form", ["matrix", "dict"])
def test_commutation_is_checked_once_on_the_rank(monkeypatch, form):
    """Redundant copies of the generators cost nothing extra: one check on a rank-3 basis, none after resolution."""
    from autkit import _code_spec
    from autkit.quantum import pauli_tableau

    generators = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]], dtype=np.int8)  # X0 Z1 Y2
    rows = np.tile(generators, (1000, 1))
    code = rows if form == "matrix" else {"stabilizers": rows}
    checks, products = [], []
    real_check = _code_spec._symplectically_orthogonal
    real_iso, real_tableau = quantum_iso.gf2_matmul, pauli_tableau.gf2_matmul

    def check(a, b):
        checks.append((a.shape, b.shape))
        return real_check(a, b)

    monkeypatch.setattr(_code_spec, "_symplectically_orthogonal", check)
    monkeypatch.setattr(quantum_iso, "gf2_matmul", lambda *a, **k: products.append(1) or real_iso(*a, **k))
    monkeypatch.setattr(pauli_tableau, "gf2_matmul", lambda *a, **k: products.append(1) or real_tableau(*a, **k))
    result = _validate(code, code, np.arange(9))
    assert result is True
    assert checks == [((3, 6), (3, 6))] * 2  # one check per input, on its rank-3 basis
    assert products == []
