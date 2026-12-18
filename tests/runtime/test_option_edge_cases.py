"""Deadlines, option edge cases and input validation across the public entry points."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import (
    CODE_422,
    STEANE_LX,
    _split_symp,
    css_rows,
    hamming_generator,
    repo_code,
    steane,
)

import autkit
from autkit._finder.graph import find_graph_automorphisms
from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight
from autkit.quantum.all_pairs_embedding import find_all_pairs_embedded_automorphisms
from autkit.quantum.embedded_codes import EmbeddingSpec
from autkit.quantum.pauli_tableau import aut_encode_qpcm, run_qpcm_automorphism_native
from autkit.quantum.transversal_clifford import find_transversal_clifford_generators


def test_short_deadline_does_not_starve_fast_exact_code() -> None:
    """A 50 ms deadline preserves usable time on a warm call instead of losing it all to helper reserve."""
    # Warm up native extension/helper imports outside the 50 ms timer.
    autkit.find_code_automorphisms(hamming_generator(3), kind="classical", threads=1)
    result = autkit.find_code_automorphisms(hamming_generator(3), kind="classical", threads=1, timeout_sec=0.05)
    assert result["status"] == "ok"
    assert result["automorphisms"]["order"] == "168"


def test_symplectic_representation_runs_under_default_random_ge() -> None:
    """low_weight_representation='symplectic' works with the default saturation stop."""
    symp, _ = css_rows(CODE_422)
    result = autkit.find_code_automorphisms(
        symp, kind="qpcm", low_weight_representation="symplectic", threads=1, engine_options={"certify": False}
    )
    assert result["status"] == "ok"
    assert result["automorphisms"]["order"] == "144"


@pytest.mark.parametrize("method", ["none", "bz", "count"])
def test_embedded_automorphisms_accepts_none_bz_and_count(method: str) -> None:
    """Embedded search does not inject max_vectors=0 when low_weight_method is none, bz, or count."""
    result = autkit.find_code_automorphisms(
        CODE_422,
        kind="embedded",
        embedding=EmbeddingSpec.all_weight_2(4),
        low_weight_method=method,
        threads=1,
    )
    assert result["status"] == "ok"
    assert result["automorphisms"]["order"] == "24"


def test_graph_max_generators_zero_marks_possible_truncation() -> None:
    """max_generators=0 on a nontrivial group flags generators_possibly_truncated=True while keeping exact order."""
    symp, _ = css_rows(CODE_422)
    qpcm = aut_encode_qpcm(symp)
    payload = find_graph_automorphisms(qpcm, tb=3, nauty_mode="traces", max_generators=0, threads=1)
    assert payload["status"] == "ok"
    assert str(payload["order"]) == "144"
    assert payload["generators"] == []
    assert payload["generators_possibly_truncated"] is True


@pytest.mark.parametrize("method", ["bz", "count"])
def test_compute_weight_enumerator_rejects_bz_and_count_cleanly(method: str) -> None:
    """compute_weight_enumerator rejects bz and count at validation with a clear ValueError."""
    from autkit.advanced import compute_weight_enumerator

    with pytest.raises(ValueError, match="unknown method"):
        compute_weight_enumerator(hamming_generator(3), method=method)


def test_transversal_clifford_accepts_list_and_none_logicals() -> None:
    """_resolve_logicals accepts Python lists, empty lists, and None without treating them as file paths."""
    symp, logicals = css_rows(CODE_422)
    perms, order, _ = run_qpcm_automorphism_native(symp, threads=1)
    assert order == 144
    for supplied in (None, [], logicals.tolist()):
        res = find_transversal_clifford_generators(
            stabilizers=symp, logicals=supplied, qpcm_generators=perms, automorphism_order=order
        )
        assert res["status"] == "ok"
        assert int(str(res["intersection_order"])) == 6


def test_diagonal_membership_rejects_huge_w_exponent_and_bad_levels() -> None:
    """Huge W denominator exponents are rejected without 1<<den blowup; valid powers simplify before level check."""
    started = time.perf_counter()
    with pytest.raises(ValueError, match="level"):
        autkit.logical_gate_membership(CODE_422, "W1/10000000[0]", group="transversal", level=3)
    assert time.perf_counter() - started < 1.0

    for bad_level in (0, -1, True, 61):
        with pytest.raises((TypeError, ValueError)):
            autkit.logical_gate_membership(CODE_422, "S[0]", group="transversal", level=bad_level)  # type: ignore[arg-type]

    # T[0]T[0] simplifies to S[0]: not transversal on [[4,2,2]], but transversal on Steane [[7,1,3]].
    s0 = autkit.logical_gate_membership(CODE_422, "S[0]", group="transversal", level=2)
    t0_sq = autkit.logical_gate_membership(CODE_422, "T[0]T[0]", group="transversal", level=2)
    assert t0_sq["status"] == s0["status"] == "ok"
    assert t0_sq["member"] is False and s0["member"] is False

    sx, sz = steane()
    steane_code = {"hx": sx, "hz": sz, "lx": STEANE_LX, "lz": STEANE_LX}
    steane_s0 = autkit.logical_gate_membership(steane_code, "S[0]", group="transversal", level=2)
    steane_t0_sq = autkit.logical_gate_membership(steane_code, "T[0]T[0]", group="transversal", level=2)
    assert steane_t0_sq["status"] == steane_s0["status"] == "ok"
    assert steane_t0_sq["member"] is True and steane_s0["member"] is True


def test_desauto_abort_retry_tb_is_rejected() -> None:
    """desauto_abort_retry_tb raises ValueError instead of regrouping a 3n-column QPCM under tb != 3."""
    symp, _ = css_rows(CODE_422)
    with pytest.raises(ValueError, match="desauto_abort_retry_tb"):
        run_qpcm_automorphism_native(symp, desauto_abort_retry_tb=1, threads=1)


def test_stern_cc1_with_rigorous_sampler_runs_on_one_thread() -> None:
    """Single-threaded Stern permits geUpdate='cc1' + rigorousSampler + saturationTarget."""
    payload, rows = autkit.find_low_weight_codewords(
        hamming_generator(4),
        low_weight_method="stern",
        low_weight_params={"geUpdate": "cc1", "rigorousSampler": "ge", "p1": 1, "saturationTarget": 0.01},
        max_exhaustive_rows=0,
        threads=1,
        seed=3,
        low_weight_timeout_sec=10.0,
    )
    assert payload["status"] == "ok"
    assert rows.shape[0] > 0


def test_untimed_stern_cc1_rank_aware_exit_runs() -> None:
    """Untimed run_stern_low_weight with geUpdate='cc1' and rankAwareExit=True finishes cleanly."""
    payload, rows = run_stern_low_weight(
        hamming_generator(4),
        params={"geUpdate": "cc1", "rankAwareExit": True},
        low_weight_class_count=0,
        stab_target=0,
        stab_trials=None,
        trials=None,
        low_weight_timeout_sec=0.0,
        threads=1,
        seed=3,
    )
    assert payload["status"] == "ok"
    assert rows.shape[0] > 0


def test_code_isomorphism_validates_inputs_even_under_tiny_deadline() -> None:
    """Invalid isomorphism inputs raise ValueError/TypeError before entering the bounded search."""
    with pytest.raises((TypeError, ValueError)):
        autkit.find_code_isomorphism(
            np.array([[2, 0]], dtype=np.int8), np.array([[1, 0]], dtype=np.int8), timeout_sec=1e-9
        )
    with pytest.raises((TypeError, ValueError)):
        autkit.find_code_isomorphism(
            CODE_422, CODE_422, kind="css", action="local-clifford", max_enumeration_rank=-1, timeout_sec=1e-9
        )


def test_all_pairs_graph_backend_honors_timeout() -> None:
    """find_all_pairs_embedded_automorphisms enforces timeout_sec on Traces and marks timeout incomplete."""
    code = repo_code("hyperbolic/surface_n384_k34")
    # Deterministic immediate expiry verifies the timeout payload contract.
    expired = find_all_pairs_embedded_automorphisms(
        code["hx"], code["hz"], backend="traces", search_codewords=True, threads=2, timeout_sec=1e-6
    )
    assert expired["status"] == "timeout"
    assert expired["complete_code_automorphism_result"] is False

    # Short real deadline completes promptly without hanging even under an expensive codeword budget.
    started = time.perf_counter()
    res = find_all_pairs_embedded_automorphisms(
        code["hx"],
        code["hz"],
        backend="traces",
        search_codewords=True,
        trials=1_000_000,
        low_weight_timeout_sec=10.0,
        threads=2,
        timeout_sec=0.4,
    )
    assert time.perf_counter() - started < 2.5
    if res["status"] == "timeout":
        assert res["complete_code_automorphism_result"] is False
    else:
        assert res["status"] == "ok"
        stops = {
            res.get("x_code", {}).get("codeword_producer", {}).get("low_weight_stop_reason"),
            res.get("z_code", {}).get("codeword_producer", {}).get("low_weight_stop_reason"),
        }
        assert "timeout" in stops


def test_fold_logical_membership_honors_tight_deadline_on_large_apm(monkeypatch, clock) -> None:
    """Expiry during fold evaluation stops the search before another layer starts."""
    from autkit.quantum import fold_transversal as fold

    code = repo_code("affine_permutation/n1104_k556")
    evaluate = fold._layer_analysis
    calls = 0

    def expire(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = evaluate(*args, **kwargs)
        clock.advance(60)
        return result

    monkeypatch.setattr(fold, "_layer_analysis", expire)
    res = autkit.logical_gate_membership(code, "H_0", group="clifford", threads=2, timeout_sec=60)
    assert calls == 1
    assert res["status"] == "timeout"
    assert res["member"] is None and res["word"] is None and res["order"] is None


def test_fold_realizer_coset_cap_reports_incomplete_search() -> None:
    """When [K : K'] exceeds _MAX_REALIZER_COSETS (5 copies of [[4,2,2]] -> 6^5 = 7776), completeness is False."""
    hx1 = np.asarray(CODE_422["hx"], dtype=np.int8)
    hx = np.kron(np.eye(5, dtype=np.int8), hx1)
    res = autkit.find_code_gates((hx, hx), families=["fold"], threads=2, timeout_sec=30.0)
    assert res["status"] == "partial"
    fold = res["gates"]["fold"]
    inv = fold["involution_search"]
    assert fold["derived_search_complete"] is False
    assert inv["complete"] is False
    assert inv["qubit_fixing_subgroup"]["complete"] is False
    assert int(inv["qubit_fixing_subgroup"]["cosets_lower_bound"]) == 4097
    assert "coset" in str(inv.get("stop_reason", "")).lower()


def test_direct_sum_tb2_certifies_two_block_group() -> None:
    """Decomposed tb=2 search reports accurate block_constraint_applied and certifies full two-block group."""
    hx1 = np.asarray(CODE_422["hx"], dtype=np.int8)
    hx = np.block([[hx1, np.zeros_like(hx1)], [np.zeros_like(hx1), hx1]])
    result = autkit.find_code_automorphisms(
        (hx, hx), kind="css", search_encoding="two_block", decompose=True, threads=1
    )
    assert result["status"] == "ok"
    assert result["automorphisms"]["order"] == str((48**2) * 2)
    assert result["automorphisms"]["group_scope"] == "complete-two-block-group"
    assert result["automorphisms"]["certificate"]["block_constraint_applied"] is True
    assert result["raw"]["direct_sum"]["applied"] is True
    assert result["raw"]["desauto_block_constraint_applied"] is True
    assert result["raw"]["two_block_group_complete"] is True


def test_css_split_empty_strata_and_non_monotonic_weights(tmp_path: Path) -> None:
    """css-split preserves rank-supporting classes across empty intermediate weight strata (weights 4 and 6, weight 5 empty)."""
    hx = np.array(
        [
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        ],
        dtype=np.int8,
    )
    symp = _split_symp(hx, hx)
    ref = autkit.find_code_automorphisms(symp, kind="qpcm", threads=1, tmp_dir=str(tmp_path / "ref"))
    res = autkit.find_code_automorphisms(
        symp,
        kind="qpcm",
        low_weight_representation="css-split",
        threads=1,
        tmp_dir=str(tmp_path / "split"),
    )
    assert res["status"] == "ok"
    assert res["automorphisms"]["order"] == ref["automorphisms"]["order"]
    weights = res["raw"].get("low_weight_output_weight_counts") or {}
    # Pauli weight 4 and 6 are present (tripled weights 8 and 12), while weight 5 (tripled 10) is empty.
    assert "4" in weights or "8" in weights
    assert "6" in weights or "12" in weights
    assert "5" not in weights and "10" not in weights


def test_tb3_seed_producibility_css_fast_path_and_non_css_paired_obstruction() -> None:
    """SeedProducibility rejects a pure-X row passing flat rank r-1 on a non-CSS basis while saturating CSS across 64-bit word boundaries."""
    from autkit._linalg.gf2_rref import gf2_rank

    # Non-CSS cyclic 4-row 3-qubit obstruction + disjoint producible weight-3 generator X_65 X_66 X_67.
    # Placed at qubits 62..67 inside a 68-qubit frame to cross the 64-bit word boundary in both X and Z blocks.
    q = 68
    symp = np.zeros((5, 2 * q), dtype=np.int8)
    symp[:4, 62:65] = [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1]]
    symp[:4, q + 62 : q + 65] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
    symp[4, 65:68] = 1  # X_65 X_66 X_67: weight 3, producible
    qpcm = aut_encode_qpcm(symp)
    v_unreach = qpcm[3]  # pure-X X_62 X_63 X_64: passes flat rank r-1=4, fails paired_tripled_producible
    v_reach = qpcm[4]
    assert gf2_rank(qpcm[:, v_unreach == 0]) == 4
    assert gf2_rank(qpcm[:, v_reach == 0]) == 4
    payload_nc, rows_nc = autkit.find_low_weight_codewords(
        qpcm,
        low_weight_method="random-ge",
        low_weight_params={"saturationTarget": 0.01},
        trials=2000,
        low_weight_class_count=2,
        max_exhaustive_rows=0,
        completion_mode="off",
        tb=3,
        seed=7,
        threads=1,
        decompose=False,
        timeout_sec=None,
        low_weight_timeout_sec=10.0,
    )
    # Without paired_tripled_producible (or if detect_css_basis misclassified the non-CSS basis across bit 64),
    # v_unreach would be admitted at 0 hits and prevent saturation forever.
    assert payload_nc["low_weight_stop_reason"] == "saturated"
    assert int(payload_nc["low_weight_rows_below_min_hits"]) == 0
    assert payload_nc["weight_counts"] == {"2": 9, "3": 1}
    assert not any(np.array_equal(r, v_unreach) for r in rows_nc)
    assert any(np.array_equal(r, v_reach) for r in rows_nc)

    # Pure CSS basis crossing the 64-bit boundary (q=65): pure-X X_0 X_64 and pure-Z Z_0 Z_64 plus pure-Y Y_0 Y_64.
    q_css = 65
    hx_css = np.zeros((1, q_css), dtype=np.int8)
    hz_css = np.zeros((1, q_css), dtype=np.int8)
    hx_css[0, [0, 64]] = 1
    hz_css[0, [0, 64]] = 1
    qpcm_css = aut_encode_qpcm(_split_symp(hx_css, hz_css))
    # Supply X, Z (fast-path) and Y = X^Z (mixed-Pauli fallback) as seeds on a pure CSS basis.
    seeded_css = np.vstack([qpcm_css, ((qpcm_css[0] ^ qpcm_css[1]) & 1).reshape(1, -1)])
    for method in ("random-ge", "stern"):
        payload_css, _rows_css = autkit.find_low_weight_codewords(
            seeded_css,
            low_weight_method=method,
            low_weight_params={"saturationTarget": 0.01},
            low_weight_class_count=0,
            max_exhaustive_rows=0,
            completion_mode="off",
            tb=3,
            seed=7,
            threads=1,
            decompose=False,
            timeout_sec=None,
            low_weight_timeout_sec=10.0,
        )
        assert payload_css["low_weight_stop_reason"] == "saturated"
        assert int(payload_css["low_weight_rows_below_min_hits"]) == 0
        assert payload_css["weight_counts"] == {"2": 3}


def test_qpcm_graph_timeout_seed_guard_wraps_defining_row_seed_join(monkeypatch: pytest.MonkeyPatch) -> None:
    """A DeadlineExceeded inside join_defining_rows_seed on the graph QPCM path has timeout_group attached directly by timeout_seed_guard."""
    from autkit.automorphism.search_policy import SearchPolicy, search_policy
    from autkit.quantum import pauli_tableau
    from autkit.runtime.deadline import DeadlineExceeded, own_deadline

    symp, _ = css_rows(CODE_422)

    def fake_join(*_args: object, **_kwargs: object) -> object:
        raise DeadlineExceeded("expired during seed join")

    monkeypatch.setattr(pauli_tableau, "join_defining_rows_seed", fake_join)
    with search_policy(SearchPolicy()), own_deadline(5.0), pytest.raises(DeadlineExceeded) as exc_info:
        pauli_tableau.run_qpcm_automorphism_graph_native(symp, nauty_mode="traces", low_weight_method="none", threads=1)
    timeout_group = exc_info.value.evidence.get("timeout_group")
    assert isinstance(timeout_group, dict)
    assert int(str(timeout_group["order"])) == 144
