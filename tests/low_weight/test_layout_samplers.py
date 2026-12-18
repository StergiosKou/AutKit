"""Each sampler on each column layout, against brute force.

Random-GE, GE+CC, Stern and Stern+CC run on one binary code (1 block, Hamming weight) and on one stabilizer code as
[X|Z] (2 blocks) and as tripled [X|Z|X+Z] rows (3 blocks), where a qubit is the columns (q, n+q[, 2n+q]) and the weight
is the Pauli weight. Every row a search returns must be a codeword whose class is its weight in that metric (tripled
rows keep X+Z in their third block), the classes it keeps through the rank frontier must be the brute-force ones, and
the payload's class counts, occurrence counts and saturation inputs must use the same metric.
"""

from __future__ import annotations

import functools
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import _gf2_rank, repo_code

from autkit.automorphism.automorphism_finder import find_low_weight_codewords

SAMPLERS = {
    "random-ge": ("random-ge", {}),
    "ge-cc": ("random-ge", {"geUpdate": "cc1"}),
    "stern": ("stern", {}),
    "stern-cc": ("stern", {"geUpdate": "cc1"}),
}
LAYOUTS = (1, 2, 3)
# Trial budgets that find every word of the kept classes at seed 1 (a third of them suffices in every cell).
TRIALS = {"random-ge": 3000, "ge-cc": 3000, "stern": 600, "stern-cc": 2000}

# The codetables.de [[15,0,6]] stabilizer code as [X|Z] rows. Its rank frontier keeps two Pauli classes, the 145 words
# of weight 6 and the 420 of weight 7, so the kept classes go past the lightest one.
K0_15 = """
100000000000000001101111110110
010000000000000000110111111011
001000000000000100011011111101
000100000000000110001101111110
000010000000000011000110111111
000001000000000101100011011111
000000100000000110110001101111
000000010000000111011000110111
000000001000000111101100011011
000000000100000111110110001101
000000000010000111111011000110
000000000001000011111101100011
000000000000100101111110110001
000000000000010110111111011000
000000000000001011011111101100
"""


def split_orbit() -> np.ndarray:
    """Rep(3)^5 + Hamming(15, 11): its 40 weight-3 words are two orbits, 5 repetition and 35 Hamming words."""
    labels = [value for value in range(1, 16) if value & (value - 1)]
    parity = np.asarray([[(value >> bit) & 1 for bit in reversed(range(4))] for value in labels], dtype=np.uint8)
    matrix = np.zeros((16, 30), dtype=np.uint8)
    for block in range(5):
        matrix[block, 3 * block : 3 * block + 3] = 1
    matrix[5:, 15:] = np.hstack([np.eye(11, dtype=np.uint8), parity])
    return matrix


def layout_matrix(tb: int) -> np.ndarray:
    if tb == 1:
        return split_orbit()
    symplectic = np.asarray([[int(bit) for bit in line] for line in K0_15.split()], dtype=np.uint8)
    if tb == 2:
        return symplectic
    n = symplectic.shape[1] // 2
    return np.hstack([symplectic, symplectic[:, :n] ^ symplectic[:, n:]])


def metric(rows: np.ndarray, tb: int) -> np.ndarray:
    """Hamming weight at one block; the Pauli weight (qubits with X or Z) at two and three."""
    rows = np.asarray(rows, dtype=np.uint8)
    if tb == 1:
        return rows.sum(axis=1, dtype=np.int64)
    n = rows.shape[1] // tb
    return (rows[:, :n] | rows[:, n : 2 * n]).sum(axis=1, dtype=np.int64)


@functools.cache
def reference(tb: int) -> tuple[dict[int, frozenset[bytes]], int]:
    """Every class through the rank frontier, by enumerating the rowspace, and the frontier weight."""
    matrix = layout_matrix(tb)
    rank = matrix.shape[0]
    assert _gf2_rank(matrix) == rank
    messages = ((np.arange(1, 1 << rank)[:, None] >> np.arange(rank)) & 1).astype(np.int64)
    words = (messages @ matrix.astype(np.int64) % 2).astype(np.uint8)
    weights = metric(words, tb)
    frontier = next(w for w in sorted(set(weights.tolist())) if _gf2_rank(words[weights <= w]) == rank)
    classes = {
        int(w): frozenset(row.tobytes() for row in words[weights == w])
        for w in sorted(set(weights.tolist()))
        if w <= frontier
    }
    return classes, frontier


def search(sampler: str, tb: int, **options: object) -> tuple[dict, np.ndarray]:
    method, params = SAMPLERS[sampler]
    payload, rows = find_low_weight_codewords(
        layout_matrix(tb),
        low_weight_method=method,
        low_weight_params=dict(params),
        tb=tb,
        max_exhaustive_rows=0,
        completion_mode="off",
        decompose=False,
        seed=1,
        threads=1,
        low_weight_timeout_sec=60.0,
        timeout_sec=None,
        **options,
    )
    assert rows is not None
    return payload, np.asarray(rows, dtype=np.uint8)


def assert_rows_are_codewords_in_the_layout_metric(payload: dict, rows: np.ndarray, tb: int) -> np.ndarray:
    matrix = layout_matrix(tb)
    assert rows.shape[1] == matrix.shape[1]
    assert len({row.tobytes() for row in rows}) == len(rows)
    assert _gf2_rank(np.vstack([matrix, rows])) == matrix.shape[0]
    if tb == 3:
        n = matrix.shape[1] // 3
        assert np.array_equal(rows[:, 2 * n :], rows[:, :n] ^ rows[:, n : 2 * n])
    weights = metric(rows, tb)
    assert payload["weight_count_metric"] == ("hamming" if tb == 1 else "block-support")
    assert {int(w): int(c) for w, c in payload["weight_counts"].items()} == dict(Counter(weights.tolist()))
    return weights


@pytest.mark.parametrize("tb", LAYOUTS)
@pytest.mark.parametrize("sampler", list(SAMPLERS))
def test_every_kept_class_is_complete_and_weighed_in_the_layout_metric(sampler: str, tb: int) -> None:
    payload, rows = search(sampler, tb, trials=TRIALS[sampler])
    assert payload["low_weight_stop_reason"] == "trial-budget"
    weights = assert_rows_are_codewords_in_the_layout_metric(payload, rows, tb)
    classes, frontier = reference(tb)
    kept = {w: frozenset(row.tobytes() for row in rows[weights == w]) for w in classes}
    assert {w: len(words) for w, words in kept.items()} == {w: len(words) for w, words in classes.items()}
    assert kept == classes
    assert int(weights.min()) == min(classes)
    # Occurrences weigh produced rows in the same metric, repeats included; Stern lists them up to its exact bound.
    assert payload["occurrence_weight_count_metric"] == payload["weight_count_metric"]
    occurrences = {int(w): int(c) for w, c in payload["occurrence_weight_counts"].items() if int(w) > 0}
    exact_to = int(payload["occurrence_weight_counts_exact_to"])
    assert exact_to >= min(classes)
    for w, words in classes.items():
        if w <= exact_to:
            assert occurrences.get(w, 0) >= len(words)


@pytest.mark.parametrize("sampler", list(SAMPLERS))
def test_an_xz_search_is_the_tripled_search_cut_to_xz(sampler: str) -> None:
    # Every sampler searches [X|Z] rows through their tripled lift, so a qubit's pivots can sit on any two of its
    # X, Z and X+Z columns and Y-heavy words come out as often as on tripled input.
    two, rows_two = search(sampler, 2, trials=TRIALS[sampler] // 6)
    three, rows_three = search(sampler, 3, trials=TRIALS[sampler] // 6)
    columns = rows_two.shape[1]
    assert {row.tobytes() for row in rows_two} == {row[:columns].tobytes() for row in rows_three}
    assert two["weight_counts"] == three["weight_counts"]
    assert two["occurrence_weight_counts"] == three["occurrence_weight_counts"]
    # One key says so for every sampler; tripled input needs no lift.
    assert two["lw_internal_search_representation"] == "tripled-isometry"
    assert "lw_internal_search_representation" not in three


@pytest.mark.parametrize("tb", LAYOUTS)
@pytest.mark.parametrize("sampler", list(SAMPLERS))
def test_the_saturation_stop_watches_the_frontier_classes_in_the_layout_metric(sampler: str, tb: int) -> None:
    payload, rows = search(sampler, tb)
    assert payload["low_weight_stop_reason"] == "saturated"
    weights = assert_rows_are_codewords_in_the_layout_metric(payload, rows, tb)
    classes, frontier = reference(tb)
    watched = {int(w): entry for w, entry in payload["saturation_classes"].items()}
    assert set(watched) == set(classes)
    counts = {int(w): int(c) for w, c in payload["weight_counts"].items()}
    for w, entry in watched.items():
        assert int(entry["distinct"]) == counts[w] <= len(classes[w])
        assert int(entry["hits"]) >= int(entry["distinct"])
        assert int(entry["below_min_hits"]) == 0
    assert int(weights[weights <= frontier].size) == sum(counts[w] for w in watched)


def test_the_cc_walk_keeps_its_rows_and_qubit_bookkeeping_on_every_layout(tmp_path: Path) -> None:
    # The regrouped column order holds each qubit's columns together, and the walk's rows stay codewords in systematic
    # form with at most two pivots per qubit, qubit moves exactly on [X|Z] and tripled rows
    # (src/cpp/tests/cc_walk_layout_main.cpp).
    from _native_harness import compile_cpp, run_native
    from _test_paths import ROOT

    binary = compile_cpp(
        ROOT / "src/cpp/tests/cc_walk_layout_main.cpp",
        tmp_path / "cc_walk_layout",
        flags=("-O2",),
        includes=(ROOT / "src/cpp", ROOT / "src/cpp/core"),
        timeout=120,
    )
    assert run_native([binary], timeout=60).stdout.strip() == "cc walk layout passed"


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_the_cc_walk_reaches_a_class_of_mixed_products(method: str) -> None:
    # The Steane code's weight-six class holds only products X(u)Z(v), u != v, which no information set with paired
    # pivots holds as a row: the walk of whole-qubit moves alone never returned it (0 of 3 seeds); its single-column
    # exchanges (one step in sixteen) make every information set reachable.
    from _code_fixtures import _split_symp, _tripled, steane

    hx, hz = (np.asarray(m, dtype=np.int8) for m in steane())
    rows = _tripled(_split_symp(hx, hz))
    n = rows.shape[1] // 3
    for seed in (1, 7, 19):
        payload, words = find_low_weight_codewords(
            rows,
            low_weight_method=method,
            low_weight_params={"geUpdate": "cc1"},
            completion_mode="off",
            low_weight_class_count=2,
            low_weight_timeout_sec=2.0,
            tb=3,
            seed=seed,
            threads=1,
        )
        found = np.asarray(words, dtype=np.int8)
        x, z = found[:, :n], found[:, n : 2 * n]
        six = (x | z).sum(axis=1) == 6
        assert int(six.sum()) == 42, (seed, payload.get("low_weight_stop_reason"))
        # every one of them is a mixed product
        assert np.all(x[six].any(axis=1) & z[six].any(axis=1) & (x[six] != z[six]).any(axis=1))


@pytest.mark.parametrize("sampler", list(SAMPLERS))
@pytest.mark.parametrize("case_name", ["codetables_qecc/n31k0", "codetables_qecc/n66k5"])
def test_paired_elimination_and_multiword_xz_match_tripled_exactly(sampler: str, case_name: str) -> None:
    # q >= 22 activates SternPairedContext ([X'|Z'] 2q-bit RREF + SIMD Pauli popcount + partner-row (L1, L2) split);
    # q = 66 spans two 64-bit words per half (half_words = 2, tail_mask partial).
    from _code_fixtures import repo_case

    import autkit

    symplectic = np.asarray(autkit.load_code(repo_case(case_name))["s"], dtype=np.uint8)
    n = symplectic.shape[1] // 2
    tripled = np.hstack([symplectic, symplectic[:, :n] ^ symplectic[:, n:]])
    method, params = SAMPLERS[sampler]
    common = dict(
        low_weight_method=method,
        low_weight_params={**params, "saturationTarget": 0.0},
        trials=80,
        low_weight_class_count=1,
        max_exhaustive_rows=0,
        completion_mode="off",
        decompose=False,
        seed=3,
        threads=1,
        low_weight_timeout_sec=30.0,
        timeout_sec=None,
    )
    p2, rows2 = find_low_weight_codewords(symplectic, tb=2, **common)
    p3, rows3 = find_low_weight_codewords(tripled, tb=3, **common)
    rows2 = np.asarray(rows2, dtype=np.uint8)
    rows3 = np.asarray(rows3, dtype=np.uint8)
    assert rows2.shape == (rows3.shape[0], 2 * n)
    assert np.array_equal(rows3[:, 2 * n :], rows3[:, :n] ^ rows3[:, n : 2 * n])
    assert _gf2_rank(np.vstack([symplectic, rows2])) == _gf2_rank(symplectic)
    assert {r.tobytes() for r in rows2} == {r[: 2 * n].tobytes() for r in rows3}
    assert p2["weight_counts"] == p3["weight_counts"]
    assert p2["occurrence_weight_counts"] == p3["occurrence_weight_counts"]
    assert p2["lw_internal_search_representation"] == "tripled-isometry"


@pytest.mark.parametrize("sampler", list(SAMPLERS))
@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_store_backed_two_block_automorphisms_lift_to_tripled_for_every_sampler(sampler: str, backend: str) -> None:
    # Store-only (desauto) and in-process (traces) two_block automorphism searches lift [X|Z] to tripled [X|Z|X+Z]
    # for GE, GE+CC1, Stern and Stern+CC1 alike and find the full certified two-block group order (62 on [[31,0]]).
    import autkit

    symplectic = np.asarray(repo_code("codetables_qecc/n31k0")["s"], dtype=np.int8)
    method, params = SAMPLERS[sampler]
    res = autkit.find_code_automorphisms(
        symplectic,
        kind="qpcm",
        search_encoding="two_block",
        backend=backend,
        low_weight_method=method,
        low_weight_params=dict(params),
        max_exhaustive_rows=0,
        engine_options={"certify": False},
        seed=1,
        threads=1,
    )
    assert res["status"] == "ok"
    assert res["automorphisms"]["order_int"] == 62
    assert res["raw"]["low_weight_stop_reason"] == "saturated"
    assert res["raw"]["lw_internal_search_representation"] == "tripled-isometry"


def test_store_only_two_block_stern_counts_lifted_free_columns_when_three_divides_qubits(tmp_path) -> None:
    # For q % 3 == 0 (2q % 3 == 0): store_only Stern must count 2q independent columns on the 3q lift
    # rather than treating 2q as already tripled (4q/3), both for explicit window bounds and when rank >= 4q/3 - 1.
    import autkit

    rng = np.random.default_rng(301)
    # q = 15 => 2q = 30, rank = 15 => true free_cols = 15, window limit = 7 (wrong 4q/3 formula gave limit = 2).
    mat15 = np.hstack([np.eye(15, dtype=np.int8), rng.integers(0, 2, size=(15, 15), dtype=np.int8)])
    mem_payload, _ = autkit.find_low_weight_codewords(
        mat15,
        tb=2,
        low_weight_method="stern",
        low_weight_params={"window": 5, "saturationTarget": 0.0},
        trials=32,
        max_exhaustive_rows=0,
        completion_mode="off",
        decompose=False,
        seed=7,
        threads=1,
    )
    store15 = tmp_path / "q15_win5.cw.npz"
    store_payload, _ = autkit.find_low_weight_codewords(
        mat15,
        tb=2,
        low_weight_method="stern",
        low_weight_params={"window": 5, "saturationTarget": 0.0},
        trials=32,
        max_exhaustive_rows=0,
        decompose=False,
        seed=7,
        threads=1,
        store_out=str(store15),
        engine_options={"store_only": True},
    )
    assert store_payload["status"] == "ok"
    assert store_payload["stern_memory_budget_defaulted"] is True
    assert store_payload["stern_memory_plan_effective_window"] == mem_payload["stern_memory_plan_effective_window"] == 5

    # q = 12 => 2q = 24, rank = 16 => true free_cols = 8 (wrong 4q/3 = 16 collapsed limit to 0 and disabled matching).
    mat12 = np.zeros((16, 24), dtype=np.int8)
    for r in range(16):
        mat12[r, r] = 1
        mat12[r, 16:] = rng.integers(0, 2, size=8, dtype=np.int8)
    store12 = tmp_path / "q12_r16.cw.npz"
    store12_payload, _ = autkit.find_low_weight_codewords(
        mat12,
        tb=2,
        low_weight_method="stern",
        low_weight_params={"saturationTarget": 0.0},
        trials=32,
        max_exhaustive_rows=0,
        decompose=False,
        seed=7,
        threads=1,
        store_out=str(store12),
        engine_options={"store_only": True},
    )
    assert store12_payload["status"] == "ok"
    assert store12_payload["stern_memory_plan_effective_window"] >= 1
