"""C++, SIMD, logical-group, low-weight, and Python API edge cases."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import autkit
import autkit._linalg.gf2_matmul as gf2_matmul_mod
from autkit._linalg.gf2_matmul import GF2MatmulResourceError, _gf2_matmul_impl, gf2_matmul, gf2_matmul_is_zero
from autkit.logical.group import Word
from autkit.low_weight.bz_low_weight import run_bz_low_weight, verify_bz_certificate
from autkit.low_weight.sampler_bound import TrialShape, bound_terms, trials_for_bound
from autkit.quantum.css_actions import css_actions
from autkit.runtime.deadline import call_deadline


def test_word_position_runs_expands_deep_left_associated_chain_in_linear_space() -> None:
    # 20,000 alternating leaves in a left-associated product tree must expand linearly (not ~2e8 tuple copies).
    leaves = 20_000
    nodes: list[tuple[int, int, int]] = [(1, 0, 0), (1, 1, 0)]
    cur = 0
    for step in range(1, leaves):
        leaf = 1 if (step & 1) else 0
        nodes.append((2, cur, leaf))
        cur = len(nodes) - 1
    word = Word(tuple(nodes), cur, ("g0", "g1"))
    runs = word.runs()
    assert len(runs) == leaves
    assert runs[0] == ("g0", 1) and runs[1] == ("g1", 1)


def test_word_position_runs_collapses_deep_unary_inverse_chain_in_linear_time() -> None:
    # 5,000 unary inverse nodes beneath a 12-level binary product tree (4,096 leaves).
    nodes: list[tuple[int, int, int]] = [(1, 0, 0), (1, 1, 0), (2, 0, 1)]
    cur = 2
    for _ in range(5_000):
        nodes.append((3, cur, 0))
        cur = len(nodes) - 1
    for _ in range(11):
        nodes.append((2, cur, cur))
        cur = len(nodes) - 1
    word = Word(tuple(nodes), cur, ("g0", "g1"))
    runs = word.runs()
    assert len(runs) == 4_096
    assert runs[0] == ("g0", 1) and runs[1] == ("g1", 1)


def test_trials_for_bound_and_bound_terms_exact_boundaries() -> None:
    with pytest.raises(ValueError, match="delta"):
        trials_for_bound(0.5, 10.0, 0.0)
    with pytest.raises(ValueError, match="infinite"):
        trials_for_bound(0.5, math.inf, 0.01)
    with pytest.raises(ValueError, match="exceed 1"):
        trials_for_bound(1.5, 10.0, 0.01)
    # Exact smallest N: 2 * (1 - 1/2)^2 = 0.5 <= 0.5, while N = 1 gives 1.0 > 0.5.
    assert trials_for_bound(Fraction(1, 2), 2.0, 0.5) == 2
    assert trials_for_bound(Fraction(10**120 - 1, 2 * 10**120), 1, 0.5) == 2
    assert trials_for_bound(Fraction(1, 2), 1, Fraction(1, 2) - Fraction(1, 10**70)) == 2
    assert trials_for_bound(Fraction(1, 3), 1, Fraction(4, 9)) == 2
    assert trials_for_bound(Fraction(1, 3), 1, Fraction(4, 9) - Fraction(1, 10**80)) == 3
    with pytest.raises(TypeError, match="boolean"):
        trials_for_bound(True, 1, 0.5)
    # Huge Python int above float64 max (~1.8e308) must not raise OverflowError.
    huge_trials = trials_for_bound(Fraction(1, 2), 1 << 1500, 0.25)
    assert huge_trials == 1502
    # miss == 1 with upper < 1 adds min(1.0, upper) = upper, not 1.0.
    shape = TrialShape(n=6, s1=3, s2=3, l=0, p1=1, p2=1)
    assert bound_terms(shape, 5, [(5, 0.25)]) == pytest.approx(0.25)


def test_bz_rejects_non_automorphism_image_generator_and_handles_rank_zero_and_large_min_target() -> None:
    # Code spanned by [1, 1, 0, 0]; swapping columns 1 and 2 maps it to [1, 0, 1, 0] outside the code.
    matrix = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="automorphisms of the code"):
        run_bz_low_weight(matrix, image_generators=[[0, 2, 1, 3]])
    bz_native = pytest.importorskip("autkit._bz_lw_native")
    packed = np.array([[0b0011]], dtype=np.uint64)
    with pytest.raises(ValueError, match="preserve the code"):
        bz_native.run_bz_low_weight(packed, 4, image_generators=[[0, 2, 1, 3]])
    # rank == 0 reports certified weight == cols and lower bound == cols + 1.
    zero_summary, zero_rows = run_bz_low_weight(np.zeros((2, 5), dtype=np.uint8))
    assert len(zero_rows) == 0
    assert zero_summary["bz_certified"] is True
    assert zero_summary["bz_certificate"]["certified_weight"] == 5
    assert zero_summary["bz_certificate"]["lower_bound"] == 6
    # min_target_weight > cols clamps cleanly to cols and passes certificate verification.
    high_summary, high_rows = run_bz_low_weight(matrix, min_target_weight=100)
    assert high_summary["bz_certified"] is True
    assert high_summary["bz_target_weight"] == 4
    ok, reason = verify_bz_certificate(
        matrix,
        high_summary["bz_certificate"],
        high_rows,
        np.array([2], dtype=np.int64),
        min_certified_weight=4,
    )
    assert ok is True and reason is None


def test_gf2_matmul_and_is_zero_honor_deadline_chunking_and_temp_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(0, 2, size=(96, 300), dtype=np.uint8)
    b = rng.integers(0, 2, size=(300, 96), dtype=np.uint8)
    expected = ((a.astype(np.uint32) @ b.astype(np.uint32)) & 1).astype(np.int8)
    # Force multi-chunk execution of both byte-packing and packed-right row multiplication.
    monkeypatch.setattr(gf2_matmul_mod, "_GF2_MATMUL_DEADLINE_CHUNK_OPS", 8_192)
    with call_deadline(30.0):
        got = gf2_matmul(a, b)
        assert np.array_equal(got, expected)
        assert gf2_matmul_is_zero(a, np.zeros_like(b)) is True
        assert gf2_matmul_is_zero(a, b) == bool(not expected.any())
    aut_native = pytest.importorskip("autkit._automorphism_native")
    dirty_packed = np.array([[1 << 63]], dtype=np.uint64)
    with pytest.raises(ValueError, match="past cols"):
        aut_native._gf2_matmul_u8_packed_right_is_zero(np.ones((1, 1), dtype=np.uint8), dirty_packed, 4)
    # Tight 32-byte temporary budget skips native packed_right allocation and refuses is_zero.
    out, kernel, *_ = _gf2_matmul_impl(a, b, max_temp_bytes=32, profiling=False)
    assert kernel == "integer" and np.array_equal(out, expected)
    with pytest.raises(GF2MatmulResourceError):
        gf2_matmul_is_zero(a, b, max_temp_bytes=32)


def test_fold_css_monomial_rejects_non_bijective_permutation() -> None:
    s_rows = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)
    l_rows = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 1, 1, 0, 0],
        ],
        dtype=np.uint8,
    )
    actions = css_actions(s_rows, l_rows)
    assert actions is not None
    with pytest.raises(ValueError, match="bijective"):
        actions.monomial(np.array([0, 0, 2, 3], dtype=np.int64), np.zeros(4, dtype=np.uint8))


def test_diagonal_membership_rejects_huge_w_denominator_and_invalid_level() -> None:
    hx = np.array([[1, 1, 1, 1]], dtype=np.uint8)
    with pytest.raises(ValueError, match="level"):
        autkit.logical_gate_membership((hx, hx), "W1/1000000000[0]", kind="css", group="transversal", level=3)
    with pytest.raises(ValueError, match="level"):
        autkit.logical_gate_membership((hx, hx), "H[0]", kind="css", level=0)


def test_advanced_namespace_exports_dem_helpers() -> None:
    for name in ("DemIsomorphismBudget", "DemIsomorphismLimitError", "PreparedDemMatrix", "prepare_dem_code_matrix"):
        assert hasattr(autkit.advanced, name)


def test_classical_sampler_side_probe_accepts_dual_neutral_engine_options() -> None:
    # Rate > 1/2 code above enumeration rank triggers sampler_side probe when backend options are passed.
    rng = np.random.default_rng(11)
    g = np.hstack([np.eye(30, dtype=np.uint8), rng.integers(0, 2, size=(30, 8), dtype=np.uint8)])
    res = autkit.find_code_automorphisms(
        g,
        kind="classical",
        backend="traces",
        trials=64,
        threads=1,
        engine_options={"capture_generators": True, "validate_generators": True},
    )
    assert res["status"] == "ok"
    side = res.get("sampler_side")
    if side is not None:
        assert side.get("reason") != "probe-failed"


def test_dem_detectors_rejects_unsupported_low_weight_method_even_on_rank_zero() -> None:
    stim = pytest.importorskip("stim")
    empty_circuit = stim.Circuit("M 0\n")
    with pytest.raises(ValueError, match="low_weight_method"):
        autkit.advanced.find_low_weight_detectors(empty_circuit, low_weight_method="bz")  # type: ignore[arg-type]


def test_zero_vector_matrix_and_graph_modes_never_claim_code_predicate_completeness() -> None:
    h = np.array([[1, 1, 0, 0]], dtype=np.int8)
    z = np.zeros((1, 4), dtype=np.int8)
    for backend, opts in (
        ("desauto", {"desauto_mode": "matrix", "supplied_rows_stabilizer": True}),
        ("traces", {"supplied_rows_stabilizer": True}),
    ):
        res = autkit.find_code_automorphisms(
            h, kind="classical", backend=backend, vectors=z, low_weight_method="none", engine_options=opts
        )
        assert res["status"] == "ok"
        assert int(res["automorphisms"]["order"]) == 24
        assert res["automorphisms"]["group_scope"] == "supplied-rows-stabilizer"
        assert res["automorphisms"]["certificate"]["invariant_rows_complete"] is False
        assert res["automorphisms"]["certificate"]["scope"] != "code-predicate-group"


def test_matrix_mode_add_b_to_checks_and_supplied_rows_stabilizer_validation() -> None:
    from autkit._finder.graph import find_graph_automorphisms
    from autkit.automorphism.automorphism_finder import find_automorphisms

    with pytest.raises(ValueError, match="add_b_to_checks"):
        find_automorphisms(
            np.array([[1, 0, 0, 0, 0, 1]], dtype=np.int8),
            tb=2,
            add_b=False,
            low_weight_method="none",
            engine_options={"desauto_mode": "matrix", "add_b_to_checks": True},
        )
    with pytest.raises(ValueError, match="supplied_rows_stabilizer"):
        find_graph_automorphisms(
            np.zeros((1, 3), dtype=np.int8),
            low_weight_method="none",
            engine_options={"supplied_rows_stabilizer": True, "include_support_nodes": False},
        )
    with pytest.raises(TypeError, match="supplied_rows_stabilizer"):
        find_graph_automorphisms(
            np.array([[1, 0, 1, 0]], dtype=np.int8),
            low_weight_method="none",
            engine_options={"supplied_rows_stabilizer": "false"},  # type: ignore[dict-item]
        )
    hx = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="supplied_rows_stabilizer"):
        autkit.find_code_gates(
            (hx, hx),
            kind="css",
            engine_options={"desauto_mode": "matrix", "supplied_rows_stabilizer": True},
        )


def test_gf2_matmul_profile_accounts_for_left_packed_and_m4ri_table() -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(0, 2, size=(64, 64), dtype=np.int8)
    b = rng.integers(0, 2, size=(64, 64), dtype=np.int8)
    _, kernel_tight, _, temp_tight, *_ = _gf2_matmul_impl(a, b, max_temp_bytes=528, profiling=True)
    assert kernel_tight == "native-xor-rows"
    assert temp_tight == 528
    _, kernel_def, _, temp_def, *_ = _gf2_matmul_impl(a, b, max_temp_bytes=None, profiling=True)
    assert kernel_def == "native-xor-rows"
    assert temp_def == 2576
    np.testing.assert_array_equal(gf2_matmul(a, b, max_temp_bytes=528), (a.astype(np.int64) @ b.astype(np.int64)) & 1)


def test_logical_group_elements_rejects_negative_or_nan_seconds() -> None:
    from autkit.logical.group import LogicalGroup

    g = LogicalGroup(np.array([autkit.clifford_matrix("H_0", 1), autkit.clifford_matrix("S_0", 1)], dtype=np.uint8))
    assert g.elements().shape == (6, 2, 2)
    with pytest.raises(ValueError):
        g._group.elements(10, -5.0)
    with pytest.raises(ValueError):
        g._group.elements(10, float("nan"))
