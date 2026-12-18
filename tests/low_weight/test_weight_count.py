"""Exact weight distributions, the count certificate and the count-certified search."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest
from _code_fixtures import repo_code
from _timing import NO_WORK_TIMER, assert_ends_by_timer, wall_seconds

import autkit
from autkit._linalg.gf2_rref import gf2_rref_basis
from autkit._linalg.packing import PackedRows
from autkit.automorphism import certification_first
from autkit.automorphism.search_policy import SearchPolicy, search_policy
from autkit.low_weight.weight_count import (
    WEIGHT_COUNT_PROOF,
    cached_hamming_counts,
    macwilliams_transform,
    weight_distribution,
)


def _codewords(generator: np.ndarray) -> np.ndarray:
    rows = np.asarray(generator, dtype=np.int64)
    words = {tuple(np.asarray(bits @ rows % 2)) for bits in itertools.product((0, 1), repeat=int(rows.shape[0]))}
    return np.asarray(sorted(words), dtype=np.int8).reshape(len(words), int(rows.shape[1]))


def _brute(generator: np.ndarray, *, pauli: bool = False) -> list[int]:
    words = _codewords(generator)
    n = int(words.shape[1]) // 2 if pauli else int(words.shape[1])
    weights = (words[:, :n] | words[:, n:]).sum(axis=1) if pauli else words.sum(axis=1)
    return np.bincount(weights, minlength=n + 1).tolist()


@pytest.mark.parametrize("seed", range(12))
def test_hamming_counts_match_enumeration_on_either_side(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 30))
    k = int(rng.integers(1, min(n, 18) + 1))
    generator = rng.integers(0, 2, (k, n), dtype=np.int8)
    expected = _brute(generator) if gf2_rref_basis(generator)[0].shape[0] <= 14 else None
    code = weight_distribution(generator, allow_dual=False, threads=1)
    dual = weight_distribution(generator, allow_dual=True, threads=3)
    assert code.distribution is not None and dual.distribution is not None
    assert code.distribution.counts == dual.distribution.counts
    if expected is not None:
        assert list(code.distribution.counts) == expected


@pytest.mark.parametrize("seed", range(8))
def test_pauli_counts_match_enumeration_on_either_side(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(2, 10))
    rows = rng.integers(0, 2, (int(rng.integers(1, min(2 * n, 13) + 1)), 2 * n), dtype=np.int8)
    expected = _brute(rows, pauli=True)
    walked = weight_distribution(rows, metric="pauli", threads=2)
    direct = weight_distribution(rows, metric="pauli", allow_dual=False, threads=1)
    assert walked.distribution is not None and direct.distribution is not None
    assert list(walked.distribution.counts) == list(direct.distribution.counts) == expected


def test_tripled_counts_are_the_pauli_counts_at_double_weight() -> None:
    from autkit.low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

    rows = np.random.default_rng(7).integers(0, 2, (9, 16), dtype=np.int8)
    tripled = lift_symplectic_rows_to_tripled(rows)
    pauli = weight_distribution(rows, metric="pauli").distribution
    hamming = _brute(tripled)
    assert pauli is not None
    assert all(hamming[2 * w] == count for w, count in enumerate(pauli.counts))
    with pytest.raises(ValueError, match="third block"):
        weight_distribution(np.hstack([rows, np.zeros((9, 8), dtype=np.int8)]), metric="tripled")


def test_known_distributions_and_the_transform() -> None:
    hamming = np.array([[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]])
    result = weight_distribution(hamming, allow_dual=True)
    assert result.distribution is not None and result.distribution.walked == "dual"
    assert result.distribution.counts == (1, 0, 0, 7, 7, 0, 0, 1)
    # The simplex code [7,3] is the dual; MacWilliams maps its counts back.
    assert macwilliams_transform([1, 0, 0, 0, 7, 0, 0, 0], length=7) == [1, 0, 0, 7, 7, 0, 0, 1]
    with pytest.raises(ArithmeticError):
        macwilliams_transform([1, 2, 0, 0, 0, 0, 0, 0], length=7)
    with pytest.raises(ValueError):
        macwilliams_transform([1, 0], length=7)


def test_counts_do_not_depend_on_the_thread_count() -> None:
    generator = np.random.default_rng(3).integers(0, 2, (22, 60), dtype=np.int8)
    runs = [
        weight_distribution(generator, allow_dual=False, threads=t, collect_weight=18, max_collect_rows=1 << 20)
        for t in (1, 2, 4)
    ]
    assert len({run.distribution.counts for run in runs if run.distribution is not None}) == 1
    keys = [run.rows.words.tobytes() for run in runs if run.rows is not None]
    assert len(keys) == 3 and len(set(keys)) == 1


def test_collected_rows_are_every_codeword_up_to_the_weight() -> None:
    generator = np.random.default_rng(11).integers(0, 2, (12, 26), dtype=np.int8)
    result = weight_distribution(generator, allow_dual=False, collect_weight=9, max_collect_rows=1 << 16)
    assert result.collected and result.rows is not None
    words = _codewords(generator)
    light = words[(words.sum(axis=1) > 0) & (words.sum(axis=1) <= 9)]
    assert {row.tobytes() for row in result.rows.dense()} == {row.tobytes() for row in light}
    overflow = weight_distribution(generator, allow_dual=False, collect_weight=9, max_collect_rows=1)
    assert overflow.distribution is not None and not overflow.collected and overflow.rows is None


def test_dependent_rows_and_oversized_sides_are_refused() -> None:
    rows = np.array([[1, 1, 0], [1, 1, 0]], dtype=np.int8)
    # The canonical basis drops the dependent row before the walk.
    assert weight_distribution(rows).distribution.counts == (1, 0, 1, 0)
    with pytest.raises(ValueError, match="count limit"):
        weight_distribution(np.eye(20, dtype=np.int8), allow_dual=False, max_dimension=19)


def test_a_stopped_walk_returns_no_distribution() -> None:
    generator = np.random.default_rng(5).integers(0, 2, (40, 120), dtype=np.int8)
    result = weight_distribution(generator, allow_dual=False, timeout_sec=0.01, stop_when_infeasible=True)
    assert result.distribution is None and result.status in {"timeout", "projected-over-budget"}


def test_distributions_are_kept_only_inside_a_call() -> None:
    generator = np.random.default_rng(2).integers(0, 2, (10, 20), dtype=np.int8)
    basis = np.asarray(gf2_rref_basis(generator)[0], dtype=np.int8)
    weight_distribution(generator)
    assert cached_hamming_counts(basis, tripled=False) is None
    with search_policy(SearchPolicy()):
        weight_distribution(generator)
        counts = cached_hamming_counts(basis, tripled=False)
    assert counts is not None and counts["0"] == 1
    assert sum(counts.values()) == 1 << int(basis.shape[0])


def _code_with_dual_side(seed: int, n: int, k: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, (k, n), dtype=np.int8)


def test_count_search_certifies_and_matches_exhaustive_classes() -> None:
    # Rank 16 above a dual of rank 14: the dual is walked and random-GE rounds fill the classes.
    generator = _code_with_dual_side(21, n=30, k=16)
    payload, rows = autkit.find_low_weight_codewords(generator, low_weight_method="count", threads=2)
    assert payload["completion_exact"] is True
    assert payload["count_certificate"]["walked"] == "dual"
    assert payload["desauto_invariant_completeness_verification"] == WEIGHT_COUNT_PROOF
    got = np.asarray(rows, dtype=np.int8)
    heaviest = int(got.sum(axis=1).max())
    words = _codewords(generator)
    weights = words.sum(axis=1)
    want = words[(weights > 0) & (weights <= heaviest)]
    assert {row.tobytes() for row in got} == {row.tobytes() for row in want}


def test_count_search_never_certifies_a_truncated_class(monkeypatch: pytest.MonkeyPatch) -> None:
    # The dual is walked (no rows collected), and the sampler always misses one word.
    generator = _code_with_dual_side(22, n=30, k=16)
    defining = {row.tobytes() for row in PackedRows.from_dense(generator.view(np.uint8)).words}
    real = certification_first.count_search
    victim: list[bytes] = []

    def truncating(*args: Any, **kwargs: Any) -> Any:
        sample = kwargs["sample"]

        def dropping(seconds: float, seed: int) -> PackedRows:
            rows = sample(seconds, seed)
            keys = [row.tobytes() for row in rows.words]
            if not victim:
                # A word of the lightest class, which every retention keeps.
                weights = rows.hamming_weights()
                candidates = [i for i in np.argsort(weights, kind="stable") if keys[i] not in defining]
                victim.extend(keys[i] for i in candidates[:1])
            return rows[np.asarray([key not in victim for key in keys], dtype=bool)]

        kwargs["sample"] = dropping
        kwargs["seconds"] = 1.0
        return real(*args, **kwargs)

    monkeypatch.setattr(certification_first, "count_search", truncating)
    with search_policy(SearchPolicy(orbit_closure=False)):
        payload, _rows = autkit.find_low_weight_codewords(generator, low_weight_method="count", threads=1)
    assert victim
    assert payload["completion_exact"] is False


def test_count_search_is_deterministic_across_threads() -> None:
    generator = _code_with_dual_side(23, n=36, k=20)
    outcomes = []
    for threads in (1, 2, 4):
        payload, rows = autkit.find_low_weight_codewords(generator, low_weight_method="count", threads=threads)
        outcomes.append((payload["completion_exact"], np.asarray(rows, dtype=np.int8).tobytes()))
    assert len(set(outcomes)) == 1 and outcomes[0][0] is True


def test_count_method_certifies_the_automorphism_group() -> None:
    golay = repo_code("eqr/n24_k12_d8")["h"]
    result = autkit.find_code_automorphisms(golay, kind="classical", low_weight_method="count", threads=2)
    block = result["automorphisms"]
    assert block["order"] == "244823040"
    assert block["group_scope"] == "full-code-group"
    assert block["certificate"]["invariant_completeness_proof"] == WEIGHT_COUNT_PROOF


def test_count_method_refuses_sampler_controls() -> None:
    with pytest.raises(ValueError, match="count"):
        autkit.find_code_automorphisms(np.eye(4, dtype=np.int8), kind="classical", low_weight_method="count", trials=3)
    for control in ({"max_vectors": 1}, {"trials": 3}):
        with pytest.raises(ValueError, match="count"):
            autkit.find_code_gates(
                ([[1, 1, 1, 1]], [[1, 1, 1, 1]]),
                families=["swap-transversal"],
                low_weight_method="count",
                threads=1,
                **control,
            )


def test_count_method_counts_two_block_rows_on_their_lift() -> None:
    # [X|Z] rows are counted on their tripled lift, as the certification attempt does, instead of refused.
    result = autkit.find_code_automorphisms(
        ([[1, 1, 1, 1]], [[1, 1, 1, 1]]),
        kind="css",
        low_weight_method="count",
        search_encoding="two_block",
        threads=1,
    )
    assert result["raw"]["two_block_group_complete"] is True
    assert result["automorphisms"]["certificate"]["invariant_completeness_proof"] == WEIGHT_COUNT_PROOF


def test_policy_engine_options_are_bools() -> None:
    with pytest.raises(TypeError, match="certify"):
        autkit.find_code_automorphisms(np.eye(3, dtype=np.int8), kind="classical", engine_options={"certify": 1})


def test_count_search_accepts_a_request_for_more_classes_than_exist() -> None:
    # The repetition code has one nonzero class; asking for two still certifies at once.
    payload, rows = autkit.find_low_weight_codewords(
        np.ones((1, 4), dtype=np.int8), low_weight_method="count", low_weight_class_count=2, threads=1
    )
    assert payload["completion_exact"] is True
    assert payload["count_certificate"].get("rounds", 0) == 0
    assert np.asarray(rows).sum(axis=1).tolist() == [4]


def test_count_search_needs_every_class_below_its_heaviest(monkeypatch: pytest.MonkeyPatch) -> None:
    # Defining rows that are the [7,4] Hamming code's weight-four words and its all-ones word skip the
    # weight-three class; a sampler that finds nothing must not make the kept classes count as certified.
    words = _codewords(
        np.array([[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]])
    )
    defining = words[np.isin(words.sum(axis=1), (4, 7))].astype(np.int8)

    def nothing(_seconds: float, _seed: int) -> PackedRows:
        return PackedRows.empty(7)

    with search_policy(SearchPolicy(orbit_closure=False)):
        payload, _rows = certification_first.count_search(
            defining, tb=1, rank=4, threads=1, memory_budget_mb=0, seconds=0.2, class_count=0, seed=1, sample=nothing
        )
    assert payload["completion_exact"] is False


def test_a_count_proof_clears_the_producer_refusal() -> None:
    from autkit.automorphism.completion import InvariantFinalizer  # noqa: F401  (the finalizer owns the proof)

    generator = _code_with_dual_side(31, n=30, k=16)
    payload, _rows = autkit.find_low_weight_codewords(generator, low_weight_method="count", threads=1)
    assert payload["completion_exact"] is True
    assert "desauto_invariant_reason_not_complete" not in payload


def test_a_count_proof_with_a_missing_lighter_class_leaves_the_search_incomplete(monkeypatch) -> None:
    # The count proves the classes (seven words of weight 3, seven of 4, one of 7) while the search holds only the
    # defining rows of weights 4 and 7: its sampler rounds find nothing new, so the lighter class stays missing.
    words = _codewords(
        np.array([[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]])
    )
    defining = words[np.isin(words.sum(axis=1), (4, 7))].astype(np.int8)
    real = certification_first.count_search

    def without_new_rows(matrix: np.ndarray, **kwargs: Any) -> Any:
        cols = int(np.asarray(matrix).shape[1])
        return real(matrix, **{**kwargs, "sample": lambda _seconds, _seed: PackedRows.empty(cols)})

    monkeypatch.setattr(certification_first, "count_search", without_new_rows)
    payload, _rows = autkit.find_low_weight_codewords(defining, low_weight_method="count", threads=1)
    assert payload["count_certificate"]["distribution"]["weight_counts"] == {"3": 7, "4": 7, "7": 1}
    assert payload["completion_exact"] is not True


def test_count_rounds_keep_the_largest_seed_in_range() -> None:
    generator = np.random.default_rng(121).integers(0, 2, (30, 56), dtype=np.int8)
    payload, _rows = autkit.find_low_weight_codewords(
        generator,
        low_weight_method="count",
        seed=2**64 - 1,
        low_weight_class_count=20,
        threads=2,
        low_weight_timeout_sec=3,
    )
    assert payload["status"] == "ok"


def test_the_attempt_counts_only_when_switched_on() -> None:
    # Random [64, 30], under work caps and no timer: one BZ combination ends BZ uncertified, and the count step then
    # runs by the switch alone, its walk refused by the state cap.
    generator = np.random.default_rng(8).integers(0, 2, (30, 64), dtype=np.int8)
    caps = {"bz_max_combinations": 1, "count_max_states": 1000}
    with search_policy(SearchPolicy(**caps)):
        off = certification_first.certification_attempt(
            generator, tb=1, rank=30, threads=2, memory_budget_mb=0, seconds=0.0, class_count=0
        )
    assert "count" not in off.disclosure
    with search_policy(SearchPolicy(count_certificate=True, **caps)):
        on = certification_first.certification_attempt(
            generator, tb=1, rank=30, threads=2, memory_budget_mb=0, seconds=0.0, class_count=0
        )
    assert "count" in on.disclosure or on.disclosure.get("certified") is True


def test_a_count_proof_does_not_complete_a_class_request_it_did_not_reach() -> None:
    payload, rows = autkit.find_low_weight_codewords(
        np.eye(30, dtype=np.int8),
        low_weight_method="count",
        low_weight_class_count=2,
        low_weight_timeout_sec=0.2,
        threads=1,
        engine_options={"orbit_closure": False},
    )
    weights = set(np.asarray(rows).sum(axis=1).tolist())
    assert payload["completion_exact"] is (weights >= {1, 2})


_HAMMING_7_4 = np.array([[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]])


def test_the_walk_is_admitted_by_shape_before_it_is_prepared() -> None:
    # Ten million columns need about 90 MB to prepare: refused before any of it is allocated.
    result = weight_distribution(np.zeros((0, 10_000_000), dtype=np.int8), threads=1, memory_budget_mb=1)
    assert result.status == "memory" and result.distribution is None
    assert result.payload["chunks"] == 0 and result.payload["memory_fixed_bytes"] > 1 << 20


def test_count_search_stops_when_the_sampler_finds_nothing_new() -> None:
    # Every basis of the full space is unit vectors, so the 406 weight-two words are out of the sampler's reach.
    calls: list[int] = []

    def units(_seconds: float, seed: int) -> PackedRows:
        calls.append(seed)
        return PackedRows.from_dense(np.eye(29, dtype=np.uint8))

    with search_policy(SearchPolicy(orbit_closure=False)):
        payload, _rows = certification_first.count_search(
            np.eye(29, dtype=np.int8),
            tb=1,
            rank=29,
            threads=1,
            memory_budget_mb=0,
            seconds=0.0,
            class_count=2,
            seed=1,
            sample=units,
        )
    assert payload["completion_exact"] is False
    assert len(calls) == certification_first._COUNT_STALLED_ROUNDS  # the defining rows are the units already
    assert "found no new row" in payload["count_certificate"]["reason"]
    assert payload["low_weight_stop_reason"] == "stalled"


def test_count_search_rows_do_not_depend_on_the_order_they_were_found() -> None:
    # The dual is walked (dimension 3), so sampler rounds fill the classes; each order of the codewords gives one result.
    words = _codewords(_HAMMING_7_4)

    def shuffled(order_seed: int) -> Any:
        def sample(_seconds: float, _seed: int) -> PackedRows:
            return PackedRows.from_dense(np.random.default_rng(order_seed).permutation(words).astype(np.uint8))

        return sample

    results = []
    for order_seed in (1, 2):
        with search_policy(SearchPolicy(orbit_closure=False)):
            payload, rows = certification_first.count_search(
                _HAMMING_7_4.astype(np.int8),
                tb=1,
                rank=4,
                threads=1,
                memory_budget_mb=0,
                seconds=5.0,
                class_count=0,
                seed=1,
                sample=shuffled(order_seed),
            )
        assert payload["completion_exact"] is True
        results.append(rows.words.tobytes())
    assert results[0] == results[1]


def test_count_search_continues_without_a_failing_defining_group(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import orbit_closure

    def failing(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("helper failed")

    monkeypatch.setattr(orbit_closure, "defining_group", failing)
    words = _codewords(_HAMMING_7_4)
    with search_policy(SearchPolicy(orbit_closure=True)):
        payload, _rows = certification_first.count_search(
            _HAMMING_7_4.astype(np.int8),
            tb=1,
            rank=4,
            threads=1,
            memory_budget_mb=0,
            seconds=5.0,
            class_count=0,
            seed=1,
            sample=lambda _s, _seed: PackedRows.from_dense(words.astype(np.uint8)),
        )
    assert payload["completion_exact"] is True
    assert "helper failed" in payload["count_certificate"]["closure"]


def test_a_tripled_count_walks_the_smaller_side() -> None:
    # [X|Z] = eye(50) on 25 qubits spans the whole space: its symplectic dual is zero-dimensional.
    xz = np.eye(50, dtype=np.int8)
    tripled = np.hstack([xz, xz[:, :25] ^ xz[:, 25:]])
    with search_policy(SearchPolicy(count_certificate=True)):
        attempt = certification_first.count_attempt(
            tripled,
            tb=3,
            rank=50,
            threads=1,
            memory_budget_mb=0,
            seconds=5.0,
            class_count=0,
            frontier_bound=None,
            stop_when_infeasible=False,
        )
    assert attempt.disclosure["walked_dimension"] == 0
    assert attempt.disclosure["applied"] is True


def test_the_dual_transform_stays_in_budget_and_deadline() -> None:
    import tracemalloc

    # [I_748 | R] has a 20-dimensional dual: its transform sums 768-term polynomials, one dual weight at a time.
    generator = np.hstack(
        [np.eye(748, dtype=np.int8), np.random.default_rng(3).integers(0, 2, (748, 20), dtype=np.int8)]
    )
    tracemalloc.start()
    try:
        result = weight_distribution(generator, threads=1, memory_budget_mb=3)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.status == "complete" and peak < 3 << 20

    def stopped(timer: float) -> float:
        out, elapsed = wall_seconds(lambda: weight_distribution(generator, threads=1, timeout_sec=timer))
        assert out.status == "timeout"
        return elapsed

    assert_ends_by_timer(
        lambda: stopped(0.02), 0.02, slack=0.48, no_work=lambda: stopped(NO_WORK_TIMER), label="dual transform"
    )


def test_the_walk_polls_its_deadline_inside_a_chunk(clock) -> None:
    from autkit.low_weight import weight_count

    # The Python stages before the walk see a stopped clock, so under load the 1 ms cannot pass before the native walk
    # starts: the walk gets its whole millisecond, measured from its own start.
    clock.patch(weight_count)
    wide = np.random.default_rng(2).integers(0, 2, (24, 8192), dtype=np.int8)
    result = weight_distribution(wide, threads=1, timeout_sec=0.001, allow_dual=False)
    # One chunk of these rows takes tens of milliseconds: the walk stopped inside its first chunk.
    assert result.status == "timeout"
    assert int(result.payload["states_done"]) < (1 << 24) // int(result.payload["chunks"])


def test_collected_tripled_rows_are_lifted_within_the_budget() -> None:
    import tracemalloc

    x = np.random.default_rng(1).integers(0, 2, (14, 256), dtype=np.int8)
    tripled = np.hstack([x, np.zeros_like(x), x])
    tracemalloc.start()
    try:
        result = weight_distribution(
            tripled, metric="tripled", threads=1, memory_budget_mb=5, collect_weight=1 << 20, max_collect_rows=16383
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.collected and result.rows is not None and len(result.rows) == 16383
    assert peak < 5 << 20


def test_an_exhausted_attempt_dispatches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    # An allowance gone before the first step must not reach a step as zero, which means unbounded.
    from autkit.automorphism import css_bz

    calls: list[str] = []
    monkeypatch.setattr(certification_first, "run_bz_feed", lambda *_a, **_k: calls.append("bz"))
    monkeypatch.setattr(css_bz, "run_bz_low_weight", lambda *_a, **_k: calls.append("css"))
    side = np.hstack([np.eye(12, dtype=np.int8)] * 2)
    xz = np.vstack([np.hstack([side, np.zeros_like(side)]), np.hstack([np.zeros_like(side), side])])
    tripled = np.hstack([xz, xz[:, :24] ^ xz[:, 24:]])
    with search_policy(SearchPolicy()):
        attempt = certification_first.certification_attempt(
            tripled, tb=3, rank=24, threads=1, memory_budget_mb=0, seconds=1e-9, class_count=0
        )
    assert attempt.payload is None and calls == []
    assert attempt.disclosure["stop_reason"] == "timeout"


def test_a_sparse_input_is_admitted_before_it_is_made_dense() -> None:
    import tracemalloc

    sparse = pytest.importorskip("scipy.sparse")

    tracemalloc.start()
    try:
        result = weight_distribution(sparse.eye(4096, dtype=np.int8, format="csr"), threads=1, memory_budget_mb=1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.status == "memory" and peak < 1 << 20


def test_an_interrupted_walk_reports_the_states_it_walked() -> None:
    from autkit.low_weight import weight_count

    wide = np.hstack([np.eye(24, dtype=np.int8), np.zeros((24, 8168), dtype=np.int8)])
    payload, _rows = weight_count._walk(
        wide,
        pauli=False,
        threads=1,
        memory_budget_mb=0,
        timeout_sec=1e-9,
        stop_when_infeasible=False,
        collect_weight=-1,
        max_collect_rows=0,
    )
    assert payload["status"] == "timeout" and int(payload["states_done"]) < 1 << 20


def test_wide_tripled_rows_are_lifted_within_the_budget() -> None:
    import tracemalloc

    x = np.random.default_rng(6).integers(0, 2, (10, 4096), dtype=np.int8)
    tripled = np.hstack([x, np.zeros_like(x), x])
    tracemalloc.start()
    try:
        result = weight_distribution(
            tripled, metric="tripled", threads=1, memory_budget_mb=5, collect_weight=4096, max_collect_rows=1023
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.status == "complete" and peak < 5 << 20


def test_a_float_sparse_input_is_admitted_as_int8() -> None:
    import tracemalloc

    sparse = pytest.importorskip("scipy.sparse")

    tracemalloc.start()
    try:
        result = weight_distribution(sparse.eye(1000, format="csr"), threads=1, memory_budget_mb=1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.status in ("memory", "complete") and peak < 2 << 20


def test_the_count_dual_feed_is_admitted_before_the_dual_is_built() -> None:
    import tracemalloc

    from autkit._code_spec import _resolve_code_input
    from autkit.api import _dual_search_feed

    generator = np.hstack(
        [np.eye(1512, dtype=np.int8), np.random.default_rng(3).integers(0, 2, (1512, 24), dtype=np.int8)]
    )
    spec = _resolve_code_input(generator, kind="classical")
    tracemalloc.start()
    try:
        _chosen, note = _dual_search_feed(
            spec, {"low_weight_method": "count"}, threads=1, engine_options={"memory_budget_mb": 1}
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert note is None and peak < 1 << 20


def test_an_explicit_count_that_cannot_walk_the_code_is_refused() -> None:
    # A random [120, 60]: both the code and its dual have dimension 60, above the walk's 48.
    code = np.random.default_rng(120).integers(0, 2, (60, 120), dtype=np.int8)
    with pytest.raises(ValueError, match="cannot walk this code: walked dimension 60 above 48"):
        autkit.find_code_automorphisms(code, kind="classical", low_weight_method="count", decompose=False, threads=1)


def _endless_sampler(cols: int, rows_per_round: int, calls: list[int]) -> Any:
    """A sampler that finds new rows every round and never completes a class; it fails a test past 100 rounds."""

    def sample(_seconds: float, seed: int) -> PackedRows:
        calls.append(seed)
        if len(calls) > 100:
            raise AssertionError("the count search kept sampling")
        dense = np.random.default_rng(seed).integers(0, 2, (rows_per_round, cols), dtype=np.uint8)
        return PackedRows.from_dense(dense)

    return sample


def test_an_untimed_count_search_stops_at_its_round_cap() -> None:
    generator = _code_with_dual_side(21, n=30, k=16)
    calls: list[int] = []
    with search_policy(SearchPolicy(orbit_closure=False)):
        payload, _rows = certification_first.count_search(
            generator,
            tb=1,
            rank=16,
            threads=1,
            memory_budget_mb=0,
            seconds=0.0,
            class_count=0,
            seed=1,
            sample=_endless_sampler(30, 8, calls),
        )
    assert len(calls) == certification_first._COUNT_UNTIMED_MAX_ROUNDS
    assert payload["low_weight_stop_reason"] == "round-cap"
    assert payload["completion_exact"] is False


def test_the_count_search_keeps_its_rows_within_the_memory_budget() -> None:
    # 1 MB: a quarter of it at three copies of an 8-byte row holds 10922 rows; each round finds 4000 new ones.
    generator = _code_with_dual_side(21, n=30, k=16)
    calls: list[int] = []
    cap = certification_first._count_row_cap(1 << 20, 30)
    assert cap == (1 << 20) // 4 // 24
    with search_policy(SearchPolicy(orbit_closure=False)):
        payload, rows = certification_first.count_search(
            generator,
            tb=1,
            rank=16,
            threads=1,
            memory_budget_mb=1,
            seconds=0.0,
            class_count=0,
            seed=1,
            sample=_endless_sampler(30, 4000, calls),
        )
    assert payload["low_weight_stop_reason"] == "memory-budget"
    assert "a quarter of the memory budget" in payload["count_certificate"]["reason"]
    assert len(calls) == 3
    assert len(rows) <= cap


@pytest.mark.parametrize("dimension", [8, 16, 17, 20, 22])
def test_the_timed_count_projection_uses_the_walks_own_worker_count(dimension: int) -> None:
    # The native walk admits one worker per 2^16 states; the deadline projection divides by the same count.
    from autkit.automorphism.certification_first import _count_workers
    from autkit.low_weight.weight_count import _walk

    basis = np.hstack([np.eye(dimension, dtype=np.int8), np.ones((dimension, 1), dtype=np.int8)])
    for threads in (1, 4, 64):
        payload, _rows = _walk(
            basis,
            pauli=False,
            threads=threads,
            memory_budget_mb=0,
            timeout_sec=0.0,
            stop_when_infeasible=False,
            collect_weight=0,
            max_collect_rows=0,
        )
        assert payload["effective_threads"] == _count_workers(threads, dimension), (dimension, threads)
