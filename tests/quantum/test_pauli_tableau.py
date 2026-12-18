"""Pauli tableaux, automorphism maps, CSS input resolution and quantum defaults."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from _code_fixtures import CODE_422_TEXT, SURFACE_13_TEXT, _qgpu, _random_binary_matrix, corpus, steane

import autkit.quantum.css_code as css_module
from autkit._linalg.gf2_rref import gf2_inverse, gf2_rank, gf2_reduce
from autkit.automorphism.aut_maps import apply_automorphism
from autkit.matrix_io import (
    coerce_binary_matrix,
    read_binary_matrix_file,
)
from autkit.quantum import css_code as cc
from autkit.quantum import pauli_tableau as pt
from autkit.quantum.codeword_store import save_low_weight_codewords
from autkit.quantum.css_code import (
    css_code,
    gf2_kernel_basis,
    prepare_css_code,
    resolve_css_code_inputs,
)


def test_exact_tableau_context_aligns_y_containing_supplied_logicals() -> None:
    stabilizers = pt.as_binary_matrix([[1, 0]])
    logicals = np.zeros((0, 2), dtype=np.int8)
    context = pt._build_exact_tableau_context(stabilizers, logicals)
    assert np.array_equal(context["S_symp"], stabilizers)

    five_qubit_stabilizers = np.asarray(
        [
            [1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
            [0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
            [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
        ],
        dtype=np.int8,
    )
    logical_rows = np.asarray(
        [
            [0, 1, 1, 0, 1, 0, 1, 1, 0, 0],
            [1, 0, 0, 1, 0, 1, 0, 0, 1, 1],
        ],
        dtype=np.int8,
    )
    aligned = pt._build_exact_tableau_context(five_qubit_stabilizers, logical_rows)
    assert aligned["logical_basis_aligned"] is True
    assert np.array_equal(aligned["T"][4], logical_rows[0])
    assert np.array_equal(aligned["T"][9], logical_rows[1])
    assert aligned["pL"].tolist() == [2, 2]


def test_exact_tableau_context_keeps_canonical_tableau_for_off_diagonal_logical_pairing() -> None:
    # [[4,2,2]] with LX = {XXII, XIXI} and LZ = {ZZII, ZIZI}: LX_0 anticommutes with
    # LZ_1 rather than LZ_0, so the rows cannot be aligned into [S; LX; D; LZ].
    sx = np.asarray([[1, 1, 1, 1]], dtype=np.int8)
    lx = np.asarray([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.int8)
    stab = np.vstack([np.hstack([sx, np.zeros_like(sx)]), np.hstack([np.zeros_like(sx), sx])]).astype(np.int8)
    logical = np.vstack([np.hstack([lx, np.zeros_like(lx)]), np.hstack([np.zeros_like(lx), lx])]).astype(np.int8)
    context = pt._build_exact_tableau_context(stab, logical)
    assert context["logical_basis_aligned"] is False
    assert context["k"] == 2
    assert np.array_equal(context["L_symp"], logical)
    _n, _k, _phases, canonical = pt.stabilizer_tableau(stab)
    assert np.array_equal(context["T"], canonical)


@pytest.mark.parametrize(
    ("generator", "reason"),
    [
        ("malformed", "malformed_generator_payload"),
        (1, "malformed_generator_payload"),
        (
            {
                "us_is_symplectic": "false",
                "mapped_stabilizers_sign_ok": "false",
                "mapped_logicals_sign_ok": "false",
            },
            "physical_symplectic_check_failed",
        ),
        (
            {
                "us_is_symplectic": True,
                "mapped_stabilizers_sign_ok": 1,
                "mapped_logicals_sign_ok": True,
            },
            "stabilizer_sign_check_failed",
        ),
    ],
)
def test_automorphism_generator_proof_fields_require_literal_booleans(
    generator: object,
    reason: str,
) -> None:
    assert pt.automorphism_generator_is_valid(generator) == (False, reason)


def test_capped_payload_order_uses_disclosed_lower_bound() -> None:
    assert (
        pt._payload_order_or_lower_bound(
            {
                "order": None,
                "order_lower_bound": "9223372036854775808",
                "order_lower_bound_only": True,
            }
        )
        == 9223372036854775808
    )


def _minimal_budget() -> dict[str, object]:
    return {
        "low_weight_method": "random-ge",
        "max_exhaustive_rows": 15,
        "max_vectors": 0,
        "trials": 20,
        "stab_trials": 4,
        "stab_target": 4,
        "memory_budget_mb": 0,
        "adaptive_weight_trials": False,
    }


def test_qpcm_low_weight_budget_defaults_to_random_ge() -> None:
    qpcm = np.asarray([[1, 0, 0, 0, 1, 0]], dtype=np.int8)

    budget = pt.recommend_qpcm_low_weight_options(qpcm)

    assert budget["low_weight_method"] == "random-ge"


@pytest.mark.parametrize("entrypoint", ["desauto", "graph"])
def test_qpcm_public_apis_pass_the_low_weight_method_unchanged(monkeypatch, entrypoint: str) -> None:
    calls: list[dict[str, object]] = []

    def fake(matrix, **kwargs):
        calls.append(dict(kwargs))
        payload = {"status": "ok", "order": 1, "generators": [list(range(int(np.asarray(matrix).shape[1])))]}
        return payload

    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_a, **_k: _minimal_budget())
    monkeypatch.setattr(pt, "_find_automorphisms_impl", fake)
    monkeypatch.setattr(pt, "_find_graph_automorphisms_impl", fake)
    symplectic = np.asarray([[1, 0]], dtype=np.int8)
    if entrypoint == "desauto":
        pt.run_qpcm_automorphism_native(symplectic, low_weight_method="stern")
    else:
        pt.run_qpcm_automorphism_graph_native(symplectic, low_weight_method="stern")
    assert calls[0]["low_weight_method"] == "stern"


def _run_after_first_failure(monkeypatch, first_error, *, order=1, budget=None, **options):
    """Fail the first native search with ``first_error``, succeed afterwards; return calls and result."""
    calls: list[dict[str, object]] = []

    def fake_run_native_automorphisms(matrix, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            if isinstance(first_error, dict):
                return dict(first_error)
            raise first_error
        return {"status": "ok", "order": order, "generators": [list(range(int(np.asarray(matrix).shape[1])))]}

    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_a, **_k: budget or _minimal_budget())
    monkeypatch.setattr(pt, "_find_automorphisms_impl", fake_run_native_automorphisms)
    result = pt.run_qpcm_automorphism_native(np.asarray([[1, 0, 0, 1]], dtype=np.int8), threads=2, **options)
    return calls, result


_DESAUTO_ABORT = RuntimeError("desauto failed; payload={'return_code': 134, 'log': 'double free'}")


@pytest.mark.parametrize("retry_tb", [0, -1, 1, 2, 3, 4, 6, 2.0, True])
def test_qpcm_automorphism_native_refuses_desauto_abort_retry_tb(monkeypatch, retry_tb) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_a, **_k: _minimal_budget())
    monkeypatch.setattr(pt, "_find_automorphisms_impl", lambda _m, **kwargs: calls.append(kwargs))
    with pytest.raises(ValueError, match="desauto_abort_retry_tb"):
        pt.run_qpcm_automorphism_native(
            np.asarray([[1, 0, 0, 1]], dtype=np.int8), threads=2, desauto_abort_retry_tb=retry_tb
        )
    assert calls == []


@pytest.mark.parametrize("kind", ["qpcm", "css"])
def test_find_code_automorphisms_refuses_desauto_abort_retry_tb(monkeypatch, kind) -> None:
    import autkit

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(pt, "_find_automorphisms_impl", lambda _m, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(pt, "join_defining_rows_seed", lambda *_a, **_k: None)
    hx = np.asarray([[1, 1, 1, 1]], dtype=np.int8)
    code = (hx, hx) if kind == "css" else np.hstack([hx, np.zeros_like(hx)])
    for retry_tb in (1, 2):
        with pytest.raises(ValueError, match="desauto_abort_retry_tb"):
            autkit.find_code_automorphisms(
                code, kind=kind, backend="desauto", threads=1, engine_options={"desauto_abort_retry_tb": retry_tb}
            )
    assert calls == []


@pytest.mark.parametrize(
    "budget",
    [
        {"trials": 5},
        {"max_vectors": 7},
        {"stab_trials": 2},
        {"stab_target": 2},
        {"max_exhaustive_rows": 4},
        {"low_weight_timeout_sec": 2.0},
    ],
)
@pytest.mark.parametrize("no_search", ["method", "vectors"])
def test_qpcm_automorphism_native_refuses_a_budget_with_no_search(monkeypatch, budget, no_search) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_a, **_k: _minimal_budget())
    monkeypatch.setattr(pt, "_find_automorphisms_impl", lambda _m, **kwargs: calls.append(kwargs))
    rows = np.asarray([[1, 0, 0, 1]], dtype=np.int8)
    source = {"low_weight_method": "none"} if no_search == "method" else {"vectors": rows}
    if "stab_target" in budget:
        budget = {**budget, "stab_trials": 1}
    with pytest.raises(ValueError, match="set with low_weight_method='none' or supplied rows"):
        pt.run_qpcm_automorphism_native(rows, threads=2, **source, **budget)
    assert calls == []


@pytest.mark.parametrize(
    "budget",
    [
        {"trials": 5},
        {"max_vectors": 7},
        {"stab_trials": 2},
        {"stab_target": 2},
        {"max_exhaustive_rows": 4},
        {"low_weight_timeout_sec": 2.0},
    ],
)
@pytest.mark.parametrize("no_search", ["method", "vectors"])
def test_qpcm_automorphism_graph_native_refuses_a_budget_with_no_search(monkeypatch, budget, no_search) -> None:
    """The graph route refuses what the Desauto engine refuses instead of running with the budget dropped."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_a, **_k: _minimal_budget())
    monkeypatch.setattr(pt, "_graph_impl", lambda: lambda _m, **kwargs: calls.append(kwargs))
    rows = np.asarray([[1, 0, 0, 1]], dtype=np.int8)
    source = {"low_weight_method": "none"} if no_search == "method" else {"vectors": rows}
    if "stab_target" in budget:
        budget = {**budget, "stab_trials": 1}
    with pytest.raises(ValueError, match="set with low_weight_method='none' or supplied rows"):
        pt.run_qpcm_automorphism_graph_native(rows, threads=2, **source, **budget)
    assert calls == []


@pytest.mark.parametrize("no_search", ["method", "vectors"])
def test_qpcm_automorphism_graph_native_runs_its_own_defaults_with_no_search(no_search) -> None:
    rows = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    source = {"low_weight_method": "none"} if no_search == "method" else {"vectors": rows}
    _perms, order, _payload = pt.run_qpcm_automorphism_graph_native(rows, threads=1, **source)
    assert order >= 1


def test_qpcm_automorphism_native_drops_only_default_budgets_with_no_search(monkeypatch) -> None:
    calls, (_perms, order, _payload) = _run_after_first_failure(
        monkeypatch, {"status": "ok", "order": 1, "generators": [list(range(6))]}, low_weight_method="none"
    )
    assert order == 1
    assert not {"trials", "max_vectors", "stab_trials", "stab_target", "low_weight_timeout_sec"} & set(calls[0])


@pytest.mark.parametrize("timeout_sec", [-1, -0.5, float("inf"), float("nan"), True])
def test_qpcm_automorphism_native_refuses_an_invalid_timeout(monkeypatch, timeout_sec) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_a, **_k: _minimal_budget())
    monkeypatch.setattr(pt, "_find_automorphisms_impl", lambda _m, **kwargs: calls.append(kwargs))
    with pytest.raises(ValueError, match="timeout_sec"):
        pt.run_qpcm_automorphism_native(np.asarray([[1, 0, 0, 1]], dtype=np.int8), threads=2, timeout_sec=timeout_sec)
    assert calls == []


def test_a_logical_stage_with_no_search_derives_no_low_weight_timeout(monkeypatch) -> None:
    import autkit

    class _Stop(Exception):
        pass

    calls: list[dict[str, object]] = []

    def record_and_stop(_matrix, **kwargs):
        calls.append(dict(kwargs))
        raise _Stop

    monkeypatch.setattr(pt, "_find_automorphisms_impl", record_and_stop)
    hx = np.asarray([[1, 1, 1, 1]], dtype=np.int8)
    for method in ("none", None):
        with pytest.raises(_Stop):
            autkit.find_logical_group(
                (hx, hx), group=["swap-transversal", "fold"], low_weight_method=method, timeout_sec=30, threads=1
            )
    assert calls[0]["low_weight_method"] == "none" and "low_weight_timeout_sec" not in calls[0]
    assert float(calls[1]["low_weight_timeout_sec"]) > 0


def test_qpcm_automorphism_native_does_not_retry_by_default(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def abort(_matrix, **kwargs):
        calls.append(dict(kwargs))
        raise _DESAUTO_ABORT

    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_a, **_k: _minimal_budget())
    monkeypatch.setattr(pt, "_find_automorphisms_impl", abort)
    with pytest.raises(RuntimeError, match="double free"):
        pt.run_qpcm_automorphism_native(np.asarray([[1, 0, 0, 1]], dtype=np.int8), threads=2)
    assert len(calls) == 1
    calls.clear()

    def fake(matrix, **kwargs):
        calls.append(dict(kwargs))
        return {"status": "ok", "order": 1, "generators": [list(range(int(np.asarray(matrix).shape[1])))]}

    monkeypatch.setattr(pt, "_find_automorphisms_impl", fake)
    for encoding, tb in [("qpcm", 3), ("two_block", 2)]:
        _perms, order, payload = pt.run_qpcm_automorphism_native(
            np.asarray([[1, 0, 0, 1]], dtype=np.int8), threads=2, search_encoding=encoding
        )
        assert order == 1 and calls[-1]["tb"] == tb
        assert "desauto_abort_tb_retry" not in payload
    assert len(calls) == 2


def test_qpcm_automorphism_native_rejects_a_generatorless_result(monkeypatch) -> None:
    calls = 0

    def fake_run_native_automorphisms(matrix, **_kwargs):
        nonlocal calls
        del matrix
        calls += 1
        return {"status": "ok", "order": 1008, "generators": []}

    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_args, **_kwargs: _minimal_budget())
    monkeypatch.setattr(pt, "_find_automorphisms_impl", fake_run_native_automorphisms)

    with pytest.raises(RuntimeError, match="order 1008 but no generators"):
        pt.run_qpcm_automorphism_native(
            np.asarray([[1, 0, 0, 1]], dtype=np.int8),
            threads=2,
        )
    assert calls == 1


def test_qpcm_automorphism_native_rejects_a_generator_with_an_input_store(
    monkeypatch,
    tmp_path,
) -> None:
    qpcm = pt.aut_encode_qpcm(np.asarray([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=np.int8))
    store = tmp_path / "partial.cw.npz"
    save_low_weight_codewords(store, qpcm[:1], storage="packed")

    monkeypatch.setattr(pt, "recommend_qpcm_low_weight_options", lambda *_args, **_kwargs: _minimal_budget())

    # A store replaces the search; naming a generator alongside it is refused.
    with pytest.raises(ValueError, match="cannot be combined with supplied rows"):
        pt.run_qpcm_automorphism_native(
            np.asarray([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=np.int8),
            store_in=str(store),
            low_weight_method="random-ge",
        )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("qpcm", "qpcm"),
        ("two_block", "two_block"),
        ("classical_block_permutation", "classical_block_permutation"),
    ],
)
def test_qpcm_search_encoding_selection(value: object, expected: str) -> None:
    assert pt._normalize_qpcm_search_encoding(value) == expected


@pytest.mark.parametrize("value", ["not-an-encoding", " QPCM ", "qpcm "])
def test_qpcm_search_encoding_rejects_other_spellings(value: str) -> None:
    with pytest.raises(ValueError, match="unknown search_encoding"):
        pt._normalize_qpcm_search_encoding(value)


def test_classical_block_lift_returns_only_post_lift_validated_generators(
    monkeypatch,
) -> None:
    single_sided = np.asarray([[1, 0, 0, 0]], dtype=np.int8)

    def fake_find(_matrix, **_kwargs):
        return {
            "status": "ok",
            "order": "2",
            "generators": [[1, 0]],
            "generator_count": 1,
        }

    monkeypatch.setattr(pt, "_find_automorphisms_impl", fake_find)
    perms, order, payload = pt.run_qpcm_automorphism_native(
        single_sided,
        search_encoding="classical_block_permutation",
        threads=1,
    )

    assert perms.shape == (0, 6)
    assert order == 1
    assert payload["generators"] == []
    assert payload["generator_count"] == 0
    assert payload["code_generators_rejected"] == 1
    assert payload["order_from_returned_generators"] == "1"


def test_automorphism_actions_native_converts_two_block_global_h() -> None:
    sx, lx, sz, lz = css_code("1111", "0101\n0011")
    zsx = np.zeros_like(sx)
    zlx = np.zeros_like(lx)
    stabilizers = np.vstack([np.hstack([sx, zsx]), np.hstack([zsx, sz])]).astype(np.int8)
    logicals = np.vstack([np.hstack([lx, zlx]), np.hstack([zlx, lz])]).astype(np.int8)
    n = int(sx.shape[1])
    swap_xz = list(range(n, 2 * n)) + list(range(n))

    payload = pt.run_automorphism_actions_native(
        stabilizers,
        logicals,
        [swap_xz],
        tb_mode=2,
    )

    assert payload["status"] == "ok"
    assert payload["tb_mode"] == 2
    gen = payload["generators"][0]
    assert gen["single_qubit_cliffords"] == ["H"] * n
    assert gen["us_is_symplectic"] is True
    assert gen["mapped_stabilizers_sign_ok"] is True


def _ref_rref_with_transform(mat, transform, columns, r0=0):
    work = (np.asarray(mat, np.int8) & 1).copy()
    ops = (np.asarray(transform, np.int8) & 1).copy()
    row = int(r0)
    pivots: list[int] = []
    for col in [int(c) for c in columns]:
        pivot = None
        for r in range(row, work.shape[0]):
            if int(work[r, col]) == 1:
                pivot = r
                break
        if pivot is None:
            continue
        if pivot != row:
            work[[row, pivot]] = work[[pivot, row]]
            ops[[row, pivot]] = ops[[pivot, row]]
        for r in range(work.shape[0]):
            if r != row and int(work[r, col]) == 1:
                work[r] ^= work[row]
                ops[r] ^= ops[row]
        pivots.append(col)
        row += 1
        if row >= work.shape[0]:
            break
    return work, ops, pivots


def _ref_independent_row_indices(mat):
    arr = np.asarray(mat, np.int8) & 1
    if arr.shape[0] == 0:
        return []
    basis = np.zeros((0, arr.shape[1]), dtype=np.int8)
    pivot_cols: list[int] = []
    out: list[int] = []
    for idx in range(arr.shape[0]):
        row = arr[idx].copy()
        if pivot_cols:
            hit = np.flatnonzero(row[pivot_cols])
            if hit.size:
                row = row ^ np.bitwise_xor.reduce(basis[hit], axis=0)
        nz = np.flatnonzero(row)
        if nz.size == 0:
            continue
        pivot = int(nz[0])
        if basis.shape[0]:
            affected = np.flatnonzero(basis[:, pivot])
            if affected.size:
                basis[affected] ^= row
        basis = np.vstack([basis, row.reshape(1, -1)])
        pivot_cols.append(pivot)
        out.append(idx)
    return out


@pytest.mark.parametrize("seed", range(6))
def test_rref_with_transform_matches_dense_reference(seed: int) -> None:
    rng = np.random.default_rng(2000 + seed)
    for _ in range(40):
        m = int(rng.integers(1, 30))
        width = int(rng.integers(1, 50))
        tcols = int(rng.integers(1, 12))
        mat = rng.integers(0, 2, (m, width)).astype(np.int8)
        transform = rng.integers(0, 2, (m, tcols)).astype(np.int8)
        ncol = int(rng.integers(1, width + 1))
        columns = list(rng.permutation(width)[:ncol])
        r0 = int(rng.integers(0, max(1, m)))
        rw, ro, rp = _ref_rref_with_transform(mat, transform, columns, r0=r0)
        gw, go, gp = gf2_reduce(mat, columns=columns, start_row=r0, transform=transform)
        assert np.array_equal(rw, gw)
        assert np.array_equal(ro, go)
        assert rp == gp


@pytest.mark.parametrize("seed", range(6))
def test_independent_row_indices_matches_dense_reference(seed: int) -> None:
    rng = np.random.default_rng(3000 + seed)
    for _ in range(40):
        m = int(rng.integers(1, 35))
        width = int(rng.integers(1, 45))
        mat = rng.integers(0, 2, (m, width)).astype(np.int8)
        # Force some dependent rows to exercise the rejection path.
        if m >= 3 and rng.random() < 0.5:
            mat[-1] = mat[0] ^ mat[1]
        assert _ref_independent_row_indices(mat) == pt._independent_row_indices(mat)


def _ref_product_phase(rows: np.ndarray, phases: np.ndarray, selector: np.ndarray) -> int:
    """Phase of the ascending-index product of the selected Pauli rows."""
    n = rows.shape[1] // 2
    phase, xz = 0, np.zeros(2 * n, dtype=np.int8)
    for i in np.flatnonzero(selector):
        phase += int(phases[i]) + 2 * int(np.sum(xz[n:] * rows[i, :n]) % 2)
        xz ^= rows[i]
    return phase % 4


@pytest.mark.parametrize("seed", range(6))
def test_batch_tableau_product_phases_matches_scalar_reference(seed: int) -> None:
    rng = np.random.default_rng(4000 + seed)
    for _ in range(30):
        m = int(rng.integers(1, 26))
        n = int(rng.integers(1, 22))
        rows = rng.integers(0, 2, (m, 2 * n)).astype(np.int8)
        phases = rng.integers(0, 4, (m,)).astype(np.int64)
        coords = rng.integers(0, 2, (int(rng.integers(1, 16)), m)).astype(np.int8)
        ref = np.asarray([_ref_product_phase(rows, phases, c) for c in coords], dtype=np.int64)
        got = pt.batch_tableau_product_phases(phases, coords, pt.tableau_cross_matrix(rows))
        assert np.array_equal(ref, got)


def test_public_symplectic_conversions_reject_invalid_algebraic_inputs() -> None:
    with pytest.raises(ValueError, match="symplectic"):
        pt.symplectic_to_clifford_ops(np.zeros((2, 2), dtype=np.int8))

    entangling_cnot = np.asarray(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
        ],
        dtype=np.int8,
    )
    assert pt.is_symplectic(entangling_cnot)
    with pytest.raises(ValueError, match="only local-Clifford"):
        pt.sym2swaps(entangling_cnot)
    with pytest.raises(ValueError, match="square"):
        pt.sym2swaps(np.zeros((2, 4), dtype=np.int8))


def test_entangling_cnot_phase_propagation_matches_dense_unitary_oracle() -> None:
    rows = np.asarray(
        [[(mask >> bit) & 1 for bit in range(4)] for mask in range(16)],
        dtype=np.int8,
    )
    phases = pt.pauli_default_phases(rows)
    # CNOT with control qubit 1 and target qubit 0 in [X0,X1,Z0,Z1].
    action = np.asarray(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
        ],
        dtype=np.int8,
    )
    moved_phases, moved_rows = pt._apply_swap_trans_validated(np.zeros(4, dtype=np.int8), action, rows, phases)

    identity = np.eye(2, dtype=np.complex128)
    pauli_x = np.asarray([[0, 1], [1, 0]], dtype=np.complex128)
    pauli_z = np.asarray([[1, 0], [0, -1]], dtype=np.complex128)
    cnot = np.zeros((4, 4), dtype=np.complex128)
    for q0 in range(2):
        for q1 in range(2):
            source = 2 * q0 + q1
            target = 2 * (q0 ^ q1) + q1
            cnot[target, source] = 1

    def dense_pauli(row: np.ndarray, phase: int) -> np.ndarray:
        factors: list[np.ndarray] = []
        for qubit in range(2):
            factor = identity
            if row[qubit]:
                factor = factor @ pauli_x
            if row[2 + qubit]:
                factor = factor @ pauli_z
            factors.append(factor)
        return (1j ** int(phase)) * np.kron(factors[0], factors[1])

    np.testing.assert_array_equal(moved_rows, pt.gf2_matmul(rows, action))
    for index, row in enumerate(rows):
        expected = cnot @ dense_pauli(row, int(phases[index])) @ cnot.conj().T
        actual = dense_pauli(moved_rows[index], int(moved_phases[index]))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_local_clifford_phase_table_matches_shared_emitted_operations() -> None:
    from autkit.quantum.pauli_tableau import LOCAL_CLIFFORD_LABEL_OPS, ops_from_local_clifford_label

    rows = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int8)
    phases = pt.pauli_default_phases(rows)
    correction = np.zeros(2, dtype=np.int8)
    for label in LOCAL_CLIFFORD_LABEL_OPS:
        if not label:  # Empty text is an artifact-parser alias for identity.
            continue
        blocks = pt.blocks_from_clifford_labels([label])
        symplectic = pt.swaps2sym([0], blocks)
        actual = pt._apply_swap_trans_validated(correction, symplectic, rows, phases)
        expected = pt._apply_clifford_ops(rows, ops_from_local_clifford_label(label, 0), phases)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize(
    "blocks, message",
    [
        (np.zeros((2, 2), dtype=np.int8), "shape"),
        (np.zeros((1, 2, 2), dtype=np.int8), "invalid"),
        (np.asarray([[[1, 2], [0, 1]]]), "binary"),
    ],
)
def test_local_clifford_block_boundaries_fail_closed(blocks, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pt.swaps2sym([0], blocks)
    with pytest.raises(ValueError, match=message):
        pt.clifford_labels(blocks)


def test_product_phase_inputs_reject_modulo_coercion_and_shape_mismatches() -> None:
    rows = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
    phases = np.asarray([0, 0], dtype=np.int64)
    cross = pt.tableau_cross_matrix(rows)

    with pytest.raises(ValueError, match="binary"):
        pt.batch_tableau_product_phases(phases, [[2, 0]], cross)
    with pytest.raises(ValueError, match="shape"):
        pt.batch_tableau_product_phases([0], [[1, 0]], cross)
    with pytest.raises(ValueError, match="cross_upper shape"):
        pt.batch_tableau_product_phases(phases, [[1, 0]], np.zeros((1, 1), dtype=np.int8))
    with pytest.raises(ValueError, match="binary"):
        pt.batch_tableau_product_phases(phases, [[1, 0]], np.asarray([[0, 2], [0, 0]]))
    with pytest.raises(ValueError, match="binary"):
        pt.pauli_comm([2, 0], rows)
    with pytest.raises(ValueError, match="Pauli row shape"):
        pt.pauli_comm([1], rows)
    with pytest.raises(ValueError, match="even symplectic width"):
        pt.pauli_comm([1, 0, 0], np.zeros((1, 3), dtype=np.int8))


def _sha_i8(arr) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.int8).tobytes()).hexdigest()


def _sha_i64(arr) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()


def _symp_from_blocks(bx, bz):
    bx = np.asarray(bx, np.int8) & 1
    bz = np.asarray(bz, np.int8) & 1
    n = int(bx.shape[1])
    out = np.zeros((bx.shape[0] + bz.shape[0], 2 * n), dtype=np.int8)
    out[: bx.shape[0], :n] = bx
    out[bx.shape[0] :, n:] = bz
    return out


def test_stabilizer_and_align_tableau_pin_422() -> None:
    sx, lx, sz, lz = css_code("1111", "0101\n0011")
    s = _symp_from_blocks(sx, sz)
    logical = _symp_from_blocks(lx, lz)
    n, k, phases, tableau = pt.stabilizer_tableau(s)
    assert (n, k) == (4, 2)
    assert _sha_i64(phases) == "f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b"
    assert _sha_i8(tableau) == "306df174b8e55ee05f4583c09a1b77e2e02be1a17e61627de8f92ad420e77751"
    ik = int(logical.shape[0] // 2)
    na, ka, pa, ta = pt.align_tableau(s, logical[:ik], logical[ik:])
    assert (na, ka) == (4, 2)
    assert _sha_i64(pa) == "f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b"
    assert _sha_i8(ta) == "8b4573d581a595a2bcb7ffbf41f0c38b90e6d049b86397799f0045800401a595"


def test_align_tableau_accepts_a_non_canonical_logical_basis() -> None:
    def pauli(text: str) -> list[int]:
        return [int(c in "XY") for c in text] + [int(c in "ZY") for c in text]

    s = np.asarray([pauli("XXXX"), pauli("ZZZZ")], dtype=np.int8)
    lx = np.asarray([pauli("ZIZI"), pauli("XIXI")], dtype=np.int8)
    lz = np.asarray([pauli("XXII"), pauli("ZZII")], dtype=np.int8)
    _n, _k, _phases, tableau = pt.align_tableau(s, lx, lz)
    form = np.kron(np.asarray([[0, 1], [1, 0]]), np.eye(4, dtype=np.int64))
    assert np.array_equal((tableau.astype(np.int64) @ form @ tableau.T) % 2, form)
    assert np.array_equal(tableau[2:4], lx) and np.array_equal(tableau[6:], lz)
    with pytest.raises(ValueError, match="symplectic"):
        pt.align_tableau(s, lx, lz[::-1])


@pytest.mark.medium
def test_stabilizer_tableau_pin_golay() -> None:
    s = corpus("codetables/n23k1")["s"].astype(np.int8)
    n, k, phases, tableau = pt.stabilizer_tableau(s)
    assert (n, k) == (23, 1)
    assert _sha_i64(phases) == "2a88e8fd7169a0b34b3726afd28af7c81419b876796f53040ed662b1611f675b"
    assert _sha_i8(tableau) == "cc0c2386ecd827f91cc63139e86a9494c3f20c7c4dc3e6da05d3b7e08a873695"


@pytest.mark.medium
def test_stabilizer_and_align_tableau_pin_bb24() -> None:
    hx, hz = _qgpu("24_8_3")
    sx, lx, sz, lz = css_code(hx, SZ=hz)
    s = _symp_from_blocks(sx, sz)
    logical = _symp_from_blocks(lx, lz)
    n, k, phases, tableau = pt.stabilizer_tableau(s)
    assert (n, k) == (24, 8)
    assert _sha_i64(phases) == "a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"
    assert _sha_i8(tableau) == "56acb3d0ff9bb542b0a101cf4273ed7a161f4d5a20b492d9a79d0d82ea358115"
    ik = int(logical.shape[0] // 2)
    na, ka, pa, ta = pt.align_tableau(s, logical[:ik], logical[ik:])
    assert (na, ka) == (24, 8)
    assert _sha_i64(pa) == "a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"
    assert _sha_i8(ta) == "41e229762c2cd8b92a0fd8ccdac1b71d1080f243195900a6259b5ac48748c2fe"


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_gf2_inverse_round_trips_and_rejects_singular(n: int) -> None:
    # The GF(2) inverse is unique, so a two-sided numpy round trip is a complete oracle.
    rng = np.random.default_rng(1000 + n)
    for _ in range(20):
        mat = _random_binary_matrix(rng, n, n)
        if gf2_rank(mat) < n:
            with pytest.raises(ValueError):
                gf2_inverse(mat)
            continue
        actual = gf2_inverse(mat).astype(np.int64)
        identity = np.eye(n, dtype=np.int64)
        np.testing.assert_array_equal((actual @ mat) & 1, identity)
        np.testing.assert_array_equal((mat @ actual) & 1, identity)


def test_apply_swap_moves_column_to_image_position() -> None:
    """`automorphism[i]` is the image of column `i` -- the value originally at
    column `i` moves to column `automorphism[i]` in the result."""
    M = np.array([[1, 1, 0, 0], [0, 1, 0, 1]], dtype=np.int64)
    # Swap columns 1 and 2: image of col 0=0, col 1=2, col 2=1, col 3=3.
    result = apply_automorphism(M, [0, 2, 1, 3])
    assert np.array_equal(result, np.array([[1, 0, 1, 0], [0, 0, 1, 1]]))
    assert result.dtype == M.dtype
    with pytest.raises(ValueError, match="binary 0/1"):
        apply_automorphism(np.array([[2, 1]]), [1, 0])


def test_hx_hz_accepts_explicit_logical_basis(tmp_path) -> None:
    sx, lx, sz, lz = css_code(CODE_422_TEXT["hx"], CODE_422_TEXT["lx"])
    paths = {}
    for name, matrix in (("hx", sx), ("hz", sz), ("lx", lx), ("lz", lz)):
        path = tmp_path / f"{name}.npy"
        np.save(path, matrix)
        paths[name] = str(path)

    got = resolve_css_code_inputs(hx=paths["hx"], hz=paths["hz"], lx=paths["lx"], lz=paths["lz"])

    _assert_same_code("hx+hz+lx+lz", got, (sx, lx, sz, lz))

    with pytest.raises(ValueError, match="both --lx and --lz"):
        resolve_css_code_inputs(hx=paths["hx"], hz=paths["hz"], lx=paths["lx"])


@pytest.mark.parametrize(
    ("sx", "kwargs", "expected"),
    [
        ("1111", {"LX": "0101\n0011"}, ("1111", "0101\n0011", "1111", "0011\n0101")),
        ("1110100\n1101010\n1011001", {"SZ": "1110100\n1101010\n1011001"}, (None, "0001011", None, "0001011")),
        ("010\n011", {"LX": "100\n100"}, (None, None, "", "100")),
    ],
    ids=["422-explicit-lx", "steane-hx-hz", "dependent-lx"],
)
def test_css_code_matches_css_logical_bases(sx: str, kwargs: dict, expected: tuple) -> None:
    got = css_code(sx, kwargs.get("LX"), SZ=kwargs.get("SZ"))
    for matrix, text in zip(got, expected, strict=True):
        if text is None:
            continue
        want = [[int(c) for c in row] for row in text.split("\n")] if text else np.zeros((0, matrix.shape[1]))
        _assert_same_matrix("css_code", matrix, np.asarray(want, dtype=np.int8))


def _assert_same_matrix(label: str, got: np.ndarray, want: np.ndarray) -> None:
    if not np.array_equal(np.asarray(got, dtype=np.int8), np.asarray(want, dtype=np.int8)):
        raise AssertionError(f"{label} mismatch\nwant=\n{want}\ngot=\n{got}")


def _assert_same_code(label: str, got, want) -> None:
    for name, A, B in zip(("SX", "LX", "SZ", "LZ"), got, want):
        _assert_same_matrix(f"{label}:{name}", A, B)


def test_css_dict_normalizes_each_value_independently(tmp_path) -> None:
    from autkit._code_spec import _resolve_css_dict

    sx, lx, sz, lz = css_code(CODE_422_TEXT["hx"], CODE_422_TEXT["lx"])
    spec = _resolve_css_dict({"hx": sx, "lx": lx})
    _assert_same_code("dict sx+lx", (spec.SX, spec.LX, spec.SZ, spec.LZ), (sx, lx, sz, lz))
    assert spec.source["input_kind"] == "arrays"
    _assert_same_matrix("dict hz+lz", _resolve_css_dict({"hz": sz, "lz": lz}).SZ, sz)
    hz_path = tmp_path / "hz.txt"
    np.savetxt(hz_path, np.asarray(sz), fmt="%d")
    mixed = _resolve_css_dict({"hx": sx, "hz": str(hz_path)})
    _assert_same_matrix("dict hx(arr)+hz(path):SX", mixed.SX, sx)
    _assert_same_matrix("dict hx(arr)+hz(path):SZ", mixed.SZ, sz)
    assert mixed.source["input_kind"] == "paths"


def test_css_dict_preserves_insufficient_input_errors() -> None:
    """Genuinely-insufficient / conflicting combinations still raise clearly."""
    from autkit._code_spec import _resolve_css_dict

    sx, lx, _sz, lz = css_code(CODE_422_TEXT["hx"], CODE_422_TEXT["lx"])

    # Partial logicals with hx+hz.
    with pytest.raises(ValueError, match="both 'lx' and 'lz'"):
        _resolve_css_dict({"hx": sx, "hz": sx, "lx": lx})

    # One spelling per matrix: an unknown key raises.
    with pytest.raises(ValueError, match="unknown CSS dict key"):
        _resolve_css_dict({"sx": sx, "hz": sx})

    # A lone logical is not a supported combination.
    with pytest.raises(ValueError, match="unsupported CSS input combination"):
        _resolve_css_dict({"lz": lz})

    # Missing matrices (for example a loader that found no file) are rejected.
    for empty in ({}, {"hx": None}):
        with pytest.raises(ValueError, match="unsupported CSS input combination"):
            _resolve_css_dict(empty)


def test_read_binary_matrix_file_missing_npy_raises_file_not_found() -> None:
    # A single-line .npy/.alist value is a path, not matrix text; a missing file
    # must raise FileNotFoundError naming the path, not a confusing bit-parse
    # ValueError from trying to parse the path string as bits.
    with pytest.raises(FileNotFoundError, match="missing_matrix.npy"):
        read_binary_matrix_file("missing_matrix.npy")


def test_kernel_basis_is_constructed_without_width_square_transform(monkeypatch) -> None:
    matrix = np.asarray(
        [
            [1, 0, 1, 1, 0, 1, 0],
            [0, 1, 1, 0, 1, 0, 1],
            [1, 1, 0, 1, 1, 0, 0],
        ],
        dtype=np.int8,
    )

    gf2_reduce = css_module.gf2_reduce

    def reject_tracked_transform(*args, **kwargs):
        if kwargs.get("transform") is not None:
            raise AssertionError("kernel construction allocated a tracked transform")
        return gf2_reduce(*args, **kwargs)

    monkeypatch.setattr(css_module, "gf2_reduce", reject_tracked_transform)
    kernel = gf2_kernel_basis(matrix, width=matrix.shape[1])

    assert kernel.shape[0] == matrix.shape[1] - gf2_rank(matrix)
    assert not np.any((kernel @ matrix.T) & 1)


def test_css_input_resolution_prepares_the_code_once(monkeypatch) -> None:
    from autkit._code_spec import _resolve_css_code

    real_prepare = css_module.prepare_css_code
    calls: list[int] = []

    def counting_prepare(*args, **kwargs):
        calls.append(1)
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(css_module, "prepare_css_code", counting_prepare)
    spec = _resolve_css_code(SURFACE_13_TEXT, "css_dict")
    assert len(calls) == 1
    n = int(spec.SX.shape[1])
    np.testing.assert_array_equal(spec.l_symp[: spec.k, :n], spec.LX)
    np.testing.assert_array_equal(spec.l_symp[spec.k :, n:], spec.LZ)


def test_css_checks_resolve_without_logicals_until_a_stage_asks(monkeypatch) -> None:
    from autkit._code_spec import _resolve_code_input, _stabilizer_rowspace_sha256, _with_logical_basis

    hx, hz = steane()
    derived: list[int] = []
    real_logicals = css_module.CSSChecks.logicals

    def counting_logicals(self):
        derived.append(1)
        return real_logicals(self)

    monkeypatch.setattr(css_module.CSSChecks, "logicals", counting_logicals)
    spec = _resolve_code_input((hx, hz), kind="css")
    assert (spec.k, spec.LX, spec.LZ, spec.l_symp) == (1, None, None, None)
    sx, lx, sz, lz = css_module.css_code(hx, SZ=hz)
    derived.clear()
    reference = _resolve_code_input({"hx": hx, "hz": hz, "lx": lx, "lz": lz}, kind="css")
    assert _stabilizer_rowspace_sha256(spec) == _stabilizer_rowspace_sha256(reference)
    assert not derived
    with_basis = _with_logical_basis(spec)
    assert len(derived) == 1
    np.testing.assert_array_equal(with_basis.LX, lx)
    np.testing.assert_array_equal(with_basis.LZ, lz)
    np.testing.assert_array_equal(with_basis.l_symp, css_module.css_symplectic_rows(sx, lx, sz, lz)[1])


def test_prepare_css_code_rejects_noncommuting_stabilizers() -> None:
    with pytest.raises(ValueError, match="SX.*SZ|stabilizer"):
        prepare_css_code(
            np.asarray([[1, 0]], dtype=np.int8),
            SZ=np.asarray([[1, 0]], dtype=np.int8),
        )


def test_prepare_css_code_rejects_logical_that_anticommutes_with_check() -> None:
    checks = np.asarray([[1, 1, 1, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="LX.*SZ|logical"):
        prepare_css_code(
            checks,
            LX=np.asarray([[1, 0, 0, 0]], dtype=np.int8),
            SZ=checks,
        )


def test_prepare_css_code_normalizes_redundancy_and_pairing() -> None:
    checks = np.asarray([[1, 1, 1, 1], [1, 1, 1, 1]], dtype=np.int8)
    lx = np.asarray(
        [
            [1, 1, 1, 1],  # trivial modulo SX: compatibility normalization drops it
            [0, 1, 0, 1],
            [0, 0, 1, 1],
            [0, 1, 0, 1],  # dependent logical duplicate
        ],
        dtype=np.int8,
    )
    lz_noncanonical = np.asarray(
        [
            [0, 1, 0, 1],
            [0, 0, 1, 1],
        ],
        dtype=np.int8,
    )

    prepared = prepare_css_code(checks, LX=lx, SZ=checks, LZ=lz_noncanonical)

    assert (prepared.n, prepared.k, prepared.rank_x, prepared.rank_z) == (4, 2, 1, 1)
    assert prepared.sx.shape == (2, 4)  # redundant stabilizers remain representable
    assert prepared.lx.shape == (2, 4)
    assert prepared.lz.shape == (2, 4)
    np.testing.assert_array_equal((prepared.lx @ prepared.lz.T) & 1, np.eye(2, dtype=np.int8))


def test_prepare_css_code_preserves_empty_matrix_width_and_freezes_output() -> None:
    prepared = prepare_css_code(
        np.zeros((0, 5), dtype=np.int8),
        SZ=np.zeros((0, 5), dtype=np.int8),
    )

    assert (prepared.n, prepared.k, prepared.rank_x, prepared.rank_z) == (5, 5, 0, 0)
    for matrix in (prepared.sx, prepared.lx, prepared.sz, prepared.lz):
        assert matrix.shape[1] == 5
        assert matrix.flags.c_contiguous
        assert not matrix.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE|writeable"):
            matrix.setflags(write=True)


def _reference_howell_form_gf2(
    matrix: np.ndarray,
    *,
    width: int | None = None,
    r0: int = 0,
    n_cols: int | None = None,
) -> np.ndarray:
    work = coerce_binary_matrix(matrix).copy() if width is None else cc._as_width(matrix, int(width)).copy()
    if work.shape[0] == 0:
        return np.zeros((0, int(work.shape[1])), dtype=np.int8)
    rows, cols = work.shape
    limit = cols if n_cols is None else min(max(0, int(n_cols)), cols)
    row = min(max(0, int(r0)), rows)
    for col in range(limit):
        hits = [idx for idx in range(row, rows) if int(work[idx, col]) == 1]
        if not hits:
            continue
        pivot = hits[0]
        rest = hits[1:]
        if pivot > row:
            work[[row, pivot]] = work[[pivot, row]]
        for idx in [idx for idx in range(row) if int(work[idx, col]) == 1] + rest:
            work[idx] ^= work[row]
        row += 1
        if row == rows:
            break
    keep = [idx for idx in range(rows) if idx < int(r0) or np.any(work[idx] != 0)]
    if not keep:
        return np.zeros((0, int(cols)), dtype=np.int8)
    return work[keep].astype(np.int8, copy=False)


def _rand_density(rng: np.random.Generator, rows: int, cols: int, *, density: float = 0.5) -> np.ndarray:
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), dtype=np.int8)
    return (rng.random((rows, cols)) < density).astype(np.int8)


_HOWELL_FORM_SHAPES = [
    (0, 0),
    (0, 5),
    (1, 1),
    (1, 5),
    (5, 1),
    (3, 3),
    (5, 8),
    (8, 5),
    (12, 20),
    (20, 12),
]


@pytest.mark.parametrize("rows,cols", _HOWELL_FORM_SHAPES)
def test_howell_form_gf2_matches_the_reference_across_r0_and_n_cols(rows: int, cols: int) -> None:
    rng = np.random.default_rng(1000 + rows * 31 + cols)
    r0_candidates = sorted({0, 1, rows // 2, rows, rows + 3})
    n_cols_candidates = sorted({0, 1, cols // 2, cols, cols + 3}) if cols else {0}
    for _trial in range(6):
        mat = _rand_density(rng, rows, cols, density=float(rng.uniform(0.2, 0.8)))
        for r0 in r0_candidates:
            for n_cols in [None, *n_cols_candidates]:
                expected = _reference_howell_form_gf2(mat, r0=r0, n_cols=n_cols)
                actual = cc._howell_form_gf2(mat, r0=r0, n_cols=n_cols)
                np.testing.assert_array_equal(
                    actual,
                    expected,
                    err_msg=f"mismatch for shape={mat.shape} r0={r0} n_cols={n_cols}",
                )
    with pytest.raises(ValueError, match="matrix width mismatch"):
        cc._howell_form_gf2(np.zeros((2, 4), dtype=np.int8), width=6)


def test_anticommuting_stabilizer_rows_are_rejected_in_tableau_and_qpcm_api() -> None:
    import autkit

    anticommuting = np.array([[1, 0], [0, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="commute"):
        pt.stabilizer_tableau(anticommuting)
    with pytest.raises(ValueError, match="commute"):
        autkit.find_code_gates(anticommuting, kind="qpcm", strict=True, threads=1)


@pytest.mark.parametrize("search_encoding", ["qpcm", "two_block"])
def test_a_cut_graph_capture_states_its_list_as_the_generator_cap_does(monkeypatch, search_encoding) -> None:
    """A graph capture that stopped at its generator limit is a cut list: its fields agree, and its order is kept.

    It must not report `generators_truncated=True` beside `returned_generator_order_exact=True` without
    `generators_found_order`, which would lose the verified group on a deadline during publication.
    """
    from autkit.api import _searched_group

    real = pt._graph_impl()

    def capped(matrix, **kwargs):
        out = real(matrix, **kwargs)
        out["generators_possibly_truncated"] = True  # the capture reached its generator limit
        return out

    monkeypatch.setattr(pt, "_graph_impl", lambda: capped)
    rows = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    _perms, order, payload = pt.run_qpcm_automorphism_graph_native(rows, threads=1, search_encoding=search_encoding)
    assert payload["generators_truncated"] is True and payload["generator_capture_complete"] is False
    assert payload["returned_generator_order_exact"] is False
    assert payload["generators_found"] == len(payload["generators"]) == payload["generator_count"]
    assert payload["generators_found_order"] == payload["order"] == order
    group = _searched_group(payload)
    assert group is not None and group["order"] == str(order) and group["generators_truncated"] is True


def test_empty_matrix_with_mismatched_explicit_width_raises() -> None:
    from autkit.quantum import css_code as cc

    with pytest.raises(ValueError, match="matrix width mismatch"):
        cc._as_width(np.zeros((0, 4), dtype=np.int8), width=6)
    assert cc._as_width(np.zeros((0, 6), dtype=np.int8), width=6).shape == (0, 6)
    assert cc._as_width(None, width=6).shape == (0, 6)


def test_fold_transversal_gates_handle_unaligned_logical_pairing() -> None:
    from autkit.quantum import fold_transversal as ft

    sx = np.asarray([[1, 1, 1, 1]], dtype=np.int8)
    lx = np.asarray([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.int8)
    stab = np.vstack([np.hstack([sx, np.zeros_like(sx)]), np.hstack([np.zeros_like(sx), sx])]).astype(np.int8)
    unaligned_logical = np.vstack([np.hstack([lx, np.zeros_like(lx)]), np.hstack([np.zeros_like(lx), lx])]).astype(
        np.int8
    )
    compact = [([1, 0, 3, 2], ["I", "I", "I", "I"]), ([0, 1, 2, 3], ["H", "H", "H", "H"])]
    res = ft.fold_transversal_candidates_from_symplectic(stab, unaligned_logical, compact_generators=compact)
    assert res["status"] == "ok"
    assert res["logical_basis"]["aligned_to_input"] is False
    assert res["unique_logical_gate_count"] > 0
    for gate in res["generators"]:
        assert gate["mapped_stabilizers_sign_ok"] is True
        assert gate["mapped_logicals_sign_ok"] is True


def test_transport_timeout_succeeds_without_os_waitid(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import subprocess
    import sys

    from autkit.bindings import _transport

    monkeypatch.delattr(os, "waitid", raising=False)
    with pytest.raises(subprocess.TimeoutExpired):
        _transport.run_captured_process([sys.executable, "-c", "import time; time.sleep(10)"], timeout_sec=0.15)


def test_graph_backend_drops_invalid_generators_when_rowspace_stabilizer_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import certification
    from autkit.automorphism.preparation import prepare_code

    matrix = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    prepared = prepare_code(matrix, tb=1)
    # [1, 0, 2, 3] preserves C; [0, 2, 1, 3] swaps columns 1 and 2 and does NOT preserve C.
    raw_payload: dict[str, object] = {
        "status": "ok",
        "order": "24",
        "generators": [[1, 0, 2, 3], [0, 2, 1, 3]],
        "generator_count": 2,
    }
    certification._annotate_graph_code_generator_validation(prepared, raw_payload, capture_generators=True)
    assert raw_payload["code_generators_rejected"] == 1
    monkeypatch.setattr(
        certification, "rowspace_stabilizer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("capped"))
    )
    after = certification._apply_graph_rowspace_stabilizer(prepared, raw_payload, cols=4)
    certification._filter_graph_code_preserving_generators(prepared, after, cols=4)
    assert after["generators"] == [[1, 0, 2, 3]]


def test_certified_single_class_component_verifies_under_higher_class_count() -> None:
    from autkit.automorphism import direct_sum
    from autkit.low_weight.bz_low_weight import run_bz_low_weight

    # [3, 2, 2] parity code has rank 2 and all 3 nonzero words have weight 2 (only 1 nonzero weight class).
    basis = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    payload, packed = run_bz_low_weight(basis, threads=1)
    assert payload["bz_certified"] is True
    local = packed.dense()
    weights = local.sum(axis=1)
    ok, reason = direct_sum._verify_certified_component(
        local,
        weights,
        basis=basis,
        tb=1,
        class_count=2,
        certificate=("bz", payload["bz_certificate"]),
        max_bytes=0,
    )
    assert ok is True and reason is None
