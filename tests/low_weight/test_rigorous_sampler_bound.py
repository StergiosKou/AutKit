"""The rigorous subset sampler: exact detection probabilities, complete trials and the miss-probability bound."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from _code_fixtures import hamming_generator, repo_code

import autkit
from autkit._linalg.packing import pack_rows
from autkit.automorphism.automorphism_finder import find_low_weight_codewords
from autkit.bindings._runtime import load_native
from autkit.low_weight._low_weight_common import resolve_saturation_target
from autkit.low_weight.sampler_bound import (
    TrialShape,
    bound_terms,
    data_class_bound,
    detection_probability,
    detection_probability_exact,
)

NATIVE = load_native("_stern_ge_lw_native")
STERN_UNBOUNDED_ITER_COUNT = (1 << 31) - 1
# The [15, 11, 3] Hamming code: 35 weight-3 words span it.
WEIGHT_THREE_WORDS = 35


def _brute_force_q(shape: TrialShape, w: int) -> Fraction:
    """q_w by listing every ordered triple (Q1, Q2, L) for the support {0, ..., w - 1}."""
    n = shape.n
    support = set(range(w))
    hits = total = 0
    for q1 in itertools.combinations(range(n), shape.s1):
        rest = [c for c in range(n) if c not in q1]
        for q2 in itertools.combinations(rest, shape.s2):
            rest2 = [c for c in rest if c not in q2]
            for window in itertools.combinations(rest2, shape.l):
                total += 1
                hits += (
                    len(support.intersection(q1)) <= shape.p1
                    and len(support.intersection(q2)) <= shape.p2
                    and not support.intersection(window)
                )
    return Fraction(hits, total)


SHAPES = [
    TrialShape(7, 3, p1=1),
    TrialShape(7, 4, p1=2),
    TrialShape(8, 2, 3, 1, p1=1, p2=1),
    TrialShape(8, 3, 2, 2, p1=0, p2=1),
    TrialShape(6, 2, 2, 2, p1=1, p2=0),
]


@pytest.mark.parametrize("shape", SHAPES)
def test_detection_probability_matches_every_subset(shape: TrialShape) -> None:
    for w in range(1, shape.n + 1):
        expected = _brute_force_q(shape, w)
        assert detection_probability_exact(shape, w) == expected
        native = NATIVE.rigorous_detection_probability(shape.n, shape.s1, shape.s2, shape.l, shape.p1, shape.p2, w)
        # The native value is a lower bound within a 1e-9 relative margin.
        assert native <= float(expected)
        assert native == pytest.approx(float(expected), rel=2e-9, abs=1e-300)


def test_native_and_python_agree_on_large_shapes() -> None:
    for shape in (TrialShape(61, 31, p1=2), TrialShape(95, 23, 24, 5, 2, 2), TrialShape(255, 128, p1=1)):
        for w in (1, 5, 17, 40):
            native = NATIVE.rigorous_detection_probability(shape.n, shape.s1, shape.s2, shape.l, shape.p1, shape.p2, w)
            assert native == pytest.approx(detection_probability(shape, w), rel=2e-9, abs=1e-300)


def _random_code(rng: np.random.Generator, *, tripled: bool, n: int, k: int) -> np.ndarray:
    rows = rng.integers(0, 2, size=(k, 2 * n if tripled else n), dtype=np.int8)
    if tripled:
        rows = np.hstack([rows, rows[:, :n] ^ rows[:, n:]])
    return rows


def _codewords(matrix: np.ndarray) -> set[bytes]:
    words = set()
    for coeffs in itertools.product((0, 1), repeat=matrix.shape[0]):
        word = (np.asarray(coeffs, dtype=np.int64) @ matrix.astype(np.int64)) % 2
        if word.any():
            words.add(word.astype(np.int8).tobytes())
    return words


def _support(word: np.ndarray, n: int, tripled: bool) -> set[int]:
    if tripled:
        return {q for q in range(n) if word[q] or word[n + q]}
    return set(np.flatnonzero(word).tolist())


CASES = [
    # (tripled, coordinates, rank, sampler, subset, window, p1, p2)
    (False, 12, 6, 1, 0, -1, 1, 0),
    (False, 12, 6, 1, 3, -1, 2, 0),
    (False, 12, 6, 2, 0, -1, 1, 1),
    (False, 12, 6, 2, 4, 2, 1, 1),
    (True, 6, 6, 1, 0, -1, 1, 0),
    (True, 6, 6, 1, 2, -1, 1, 0),
    (True, 7, 7, 2, 0, -1, 1, 1),
    (True, 7, 7, 2, 2, 1, 2, 1),
]


@pytest.mark.parametrize(("tripled", "n", "k", "sampler", "subset", "window", "p1", "p2"), CASES)
def test_a_trial_produces_every_codeword_of_its_event(
    tripled: bool, n: int, k: int, sampler: int, subset: int, window: int, p1: int, p2: int
) -> None:
    rng = np.random.default_rng(7 * n + sampler + subset)
    for code_seed in range(3):
        matrix = _random_code(rng, tripled=tripled, n=n, k=k)
        code = _codewords(matrix)
        packed = np.ascontiguousarray(pack_rows(matrix), dtype=np.uint64)
        cols = matrix.shape[1]
        for index in range(12):
            probe = NATIVE.rigorous_trial_probe(
                packed,
                cols,
                tb=3 if tripled else 1,
                sampler=sampler,
                subset=subset,
                window=window,
                p1=p1,
                p2=p2,
                weight_cap=0,
                seed=code_seed,
                index=index,
            )
            parts = probe["parts"]
            q1 = {c for c in range(n) if parts[c] == 1}
            q2 = {c for c in range(n) if parts[c] == 2}
            win = {c for c in range(n) if parts[c] == 3}
            assert (len(q1), len(q2), len(win)) == (probe["s1"], probe["s2"], probe["window"])
            produced = set()
            for row in np.asarray(probe["rows"]):
                bits = np.unpackbits(row.view(np.uint8), bitorder="little")[:cols].astype(np.int8)
                produced.add(bits.tobytes())
            assert produced <= code
            expected = [0] * (len(probe["detections"]))
            for word_bytes in code:
                word = np.frombuffer(word_bytes, dtype=np.int8)
                support = _support(word, n, tripled)
                in_event = len(support & q1) <= probe["p1"] and len(support & q2) <= probe["p2"] and not (support & win)
                if in_event:
                    assert word_bytes in produced
                    expected[len(support)] += 1
            assert list(probe["detections"]) == expected


def test_the_data_bound_is_infinite_until_enough_trials() -> None:
    assert data_class_bound(10, 100, 0.01, 0.01) == math.inf
    bound = data_class_bound(5000, 100000, 0.01, 0.01)
    assert 5.0 < bound < 10.0
    # The tally counts words, and a single trial can contribute several.
    assert data_class_bound(500, 100, 1.0, 0.01) == pytest.approx(5 / (1 - math.sqrt(2 * math.log(100) / 100)))
    assert math.isfinite(data_class_bound(10, 100000, 0.5, 1e-320))
    shape = TrialShape(n=10, s1=0)
    assert bound_terms(shape, 1, [(1, math.inf)]) == 0
    assert bound_terms(shape, 0, [(1, 1 << 1500)]) == 1


def _rigorous_search(params: dict, *, threads: int = 1, trials: int | None = None, classes: int = 0):
    return find_low_weight_codewords(
        hamming_generator(4),
        low_weight_method="stern",
        trials=STERN_UNBOUNDED_ITER_COUNT if trials is None else trials,
        stab_target=0,
        stab_trials=5,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=20.0,
        low_weight_class_count=classes,
        low_weight_params={"saturationTarget": 0.0, **params},
        tb=1,
        seed=3,
        threads=threads,
        decompose=False,
        timeout_sec=None,
    )


def _recomputed_bound(bound: dict) -> float:
    shape = TrialShape(bound["coordinates"], bound["s1"], bound["s2"], bound["window"], bound["p1"], bound["p2"])
    trials = bound["credited_trials"]
    total = 0.0
    for entry in bound["weights"]:
        w = entry["weight"]
        assert entry["q"] == pytest.approx(detection_probability(shape, w), rel=2e-9)
        log_upper = entry["log10_count_cap"] * math.log(10.0)
        if entry["data_count_bound"] is not None:
            if entry["data_count_bound"] == 0:
                continue
            log_upper = min(log_upper, math.log(entry["data_count_bound"]))
        log_term = log_upper + trials * math.log1p(-entry["q"])
        total += 1.0 if log_term >= 0.0 else math.exp(log_term)
    return min(1.0, total + bound["bound_slack"])


@pytest.mark.parametrize("sampler", ["ge", "stern"])
@pytest.mark.parametrize("threads", [1, 4])
def test_the_reported_bound_follows_from_its_terms(sampler: str, threads: int) -> None:
    payload, _ = _rigorous_search({"rigorousSampler": sampler}, threads=threads, trials=3000)
    bound = payload["sampler_bound"]
    assert bound["valid"] and bound["credited_trials"] == 3000 == bound["completed_trials"]
    assert bound["frontier_weight"] == 3
    assert bound["miss_probability_bound"] == pytest.approx(_recomputed_bound(bound), rel=1e-9)
    assert bound["miss_probability_bound"] < 0.01
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}


def test_the_credited_trials_and_rows_do_not_depend_on_the_thread_count() -> None:
    one, rows_one = _rigorous_search({"rigorousSampler": "ge"}, threads=1, trials=500)
    four, rows_four = _rigorous_search({"rigorousSampler": "ge"}, threads=4, trials=500)
    assert one["sampler_bound"]["credited_trials"] == four["sampler_bound"]["credited_trials"] == 500
    assert one["sampler_bound"]["miss_probability_bound"] == four["sampler_bound"]["miss_probability_bound"]
    assert sorted(map(tuple, np.asarray(rows_one))) == sorted(map(tuple, np.asarray(rows_four)))


@pytest.mark.parametrize("sampler", ["ge", "stern"])
@pytest.mark.parametrize("threads", [1, 4])
def test_the_bound_stop_returns_the_whole_frontier(sampler: str, threads: int) -> None:
    payload, _ = _rigorous_search({"rigorousSampler": sampler, "boundTarget": 0.05, "boundStop": True}, threads=threads)
    bound = payload["sampler_bound"]
    assert payload["low_weight_stop_reason"] == "bound-target"
    assert bound["target_reached"] and bound["miss_probability_bound"] <= 0.05
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}


@pytest.mark.parametrize("sampler", ["ge", "stern"])
def test_a_cc_walk_credits_only_its_restarts(sampler: str) -> None:
    payload, _ = _rigorous_search({"rigorousSampler": sampler, "geUpdate": "cc1"}, threads=2, trials=4000)
    bound = payload["sampler_bound"]
    assert bound["cc_walk"]
    assert 0 < bound["credited_trials"] <= payload["stern_cc_restarts"] < 4000


def test_the_saturation_stop_reports_the_bound_it_reached() -> None:
    payload, _ = _rigorous_search({"rigorousSampler": "ge", "saturationTarget": 0.01})
    assert payload["low_weight_stop_reason"] == "saturated"
    assert 0.0 < payload["sampler_bound"]["miss_probability_bound"] <= 1.0


@pytest.mark.parametrize(
    "params",
    [
        {"rigorousSampler": "lattice"},
        {"rigorousSampler": "ge", "boundTarget": 1.5},
        {"rigorousSampler": "ge", "boundTarget": 0.0, "boundStop": True},
    ],
)
def test_bad_rigorous_controls_are_refused(params: dict) -> None:
    with pytest.raises(ValueError):
        _rigorous_search(params, trials=10)


def test_the_rigorous_sampler_needs_the_shared_trial_counter() -> None:
    with pytest.raises((ValueError, RuntimeError), match="seed_count"):
        find_low_weight_codewords(
            hamming_generator(4),
            low_weight_method="stern",
            trials=10,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_class_count=0,
            low_weight_params={"rigorousSampler": "ge"},
            tb=1,
            threads=1,
            timeout_sec=None,
            engine_options={"stern_seed_count": 2},
        )


def test_an_asserted_rank_below_the_rowspace_rank_is_refused() -> None:
    with pytest.raises((ValueError, RuntimeError), match="input_rank"):
        _rigorous_search({"rigorousSampler": "ge", "inputRank": 3}, trials=10)


@pytest.mark.parametrize("sampler", ["ge", "stern"])
def test_cc_walk_rows_repeat_at_a_fixed_thread_count(sampler: str) -> None:
    matrix = np.random.default_rng(803).integers(0, 2, (15, 30), dtype=np.int8)
    runs = [
        find_low_weight_codewords(
            matrix,
            low_weight_method="stern",
            trials=3000,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=0,
            low_weight_class_count=0,
            low_weight_params={
                "rigorousSampler": sampler,
                "geUpdate": "cc1",
                "includeBasisRows": False,
                "saturationTarget": 0.0,
            },
            tb=1,
            seed=3,
            threads=2,
            timeout_sec=None,
        )
        for _ in range(3)
    ]
    rows = [sorted(map(tuple, np.asarray(r[1]))) for r in runs]
    assert rows[0] == rows[1] == rows[2]
    assert all(r[0]["seed_count"] == 2 for r in runs)
    assert len({r[0]["sampler_bound"]["credited_trials"] for r in runs}) == 1


def test_the_bound_stop_point_repeats_on_several_threads() -> None:
    runs = [
        _rigorous_search({"rigorousSampler": "ge", "boundTarget": 0.05, "boundStop": True}, threads=2)[0]
        for _ in range(3)
    ]
    keys = {
        (
            r["sampler_bound"]["credited_trials"],
            r["sampler_bound"]["target_reached_trials"],
            r["sampler_bound"]["miss_probability_bound"],
        )
        for r in runs
    }
    assert len(keys) == 1


def test_the_bound_stop_is_a_stopping_criterion_of_its_own() -> None:
    payload, _ = find_low_weight_codewords(
        hamming_generator(4),
        low_weight_method="stern",
        trials=None,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=0,
        low_weight_class_count=0,
        low_weight_params={"rigorousSampler": "ge", "saturationTarget": 0.0, "boundTarget": 0.05, "boundStop": True},
        tb=1,
        threads=1,
        timeout_sec=None,
    )
    assert payload["low_weight_stop_reason"] == "bound-target"


TRUSTED = {"rigorousSampler": "ge", "p1": 2, "boundStop": True, "boundTarget": 0.01}


def _trusted_n32k0(params: dict, *, threads: int) -> dict:
    s = np.asarray(repo_code("codetables/n32k0")["s"], dtype=np.uint8)
    result = autkit.find_code_automorphisms(
        s,
        kind="qpcm",
        threads=threads,
        seed=2,
        timeout_sec=120,
        low_weight_method="stern",
        low_weight_params=params,
        engine_options={"certify": False},
    )
    return result["raw"]


@pytest.mark.parametrize("threads", [1, 4])
def test_the_bound_stop_turns_off_the_default_saturation_stop(threads: int) -> None:
    # The default saturation stop would end this search at 400 credited trials, before the bound reached 0.01.
    raw = _trusted_n32k0(TRUSTED, threads=threads)
    bound = raw["sampler_bound"]
    assert raw["low_weight_stop_reason"] == "bound-target"
    assert bound["valid"] and bound["target_reached"] and bound["miss_probability_bound"] <= 0.01
    assert raw["missing_estimate"] == -1.0  # the saturation stop never ran a check


def test_an_explicit_saturation_target_keeps_both_stops_and_names_the_one_that_fired() -> None:
    raw = _trusted_n32k0({**TRUSTED, "saturationTarget": 0.01}, threads=1)
    assert raw["low_weight_stop_reason"] == "saturated"
    assert not raw["sampler_bound"]["target_reached"]


def test_only_the_rigorous_bound_stop_replaces_the_default_saturation_stop() -> None:
    def target(params: dict) -> float:
        return resolve_saturation_target(params, trial_budget=False, fixed_duration=False)

    assert target({"rigorousSampler": "ge", "boundStop": True}) == 0.0
    assert target({"rigorousSampler": "ge", "boundStop": True, "saturationTarget": 0.01}) == 0.01
    assert target({"rigorousSampler": "ge"}) > 0.0
    assert target({"boundStop": True}) > 0.0


def test_the_python_mirror_handles_certain_and_impossible_detection() -> None:
    from autkit.low_weight.sampler_bound import bound_terms, trials_for_bound, weight_class_cap

    shape = TrialShape(4, 2, p1=1)
    assert detection_probability(shape, 1) == 1.0
    assert bound_terms(shape, 1, [(1, 4.0)]) == 0.0
    assert trials_for_bound(1.0, 4.0, 0.01) == 1
    with pytest.raises(ValueError):
        trials_for_bound(0.0, 4.0, 0.01)
    assert weight_class_cap(2, 2, pauli=False, rank=1) == 1
    assert weight_class_cap(3, 2, pauli=True, rank=40) == 27


def test_the_native_count_cap_matches_the_python_mirror() -> None:
    from autkit.low_weight.sampler_bound import weight_class_cap

    payload, _ = _rigorous_search({"rigorousSampler": "ge"}, trials=50)
    bound = payload["sampler_bound"]
    for entry in bound["weights"]:
        cap = weight_class_cap(bound["coordinates"], entry["weight"], pauli=bound["tripled"], rank=bound["rank"])
        assert 10 ** entry["log10_count_cap"] == pytest.approx(cap, rel=1e-12)


def test_a_tiny_complement_never_rounds_q_up_to_one() -> None:
    # 1 - q_4 = 1 / C(1699, 4) is below the resolution of q itself; the native value must still leave room for it.
    native = NATIVE.rigorous_detection_probability(1699, 4, 0, 0, 3, 0, 4)
    assert native < 1.0 and 1.0 - native >= 1.0 / math.comb(1699, 4)


def test_python_retention_in_another_metric_voids_the_bound() -> None:
    payload, _ = find_low_weight_codewords(
        np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int8),
        low_weight_method="stern",
        trials=2,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=0,
        low_weight_class_count=0,
        low_weight_params={
            "rigorousSampler": "ge",
            "saturationTarget": 0.0,
            "boundDataSlack": 0.0,
            "weightMetric": "hamming",
        },
        tb=3,
        threads=1,
        timeout_sec=None,
    )
    bound = payload["sampler_bound"]
    assert not bound["valid"] and bound["miss_probability_bound"] == 1.0


@pytest.mark.parametrize(
    "shape_args",
    [(300000, 149985, 0, 0, 0, 0, 2), (1699, 4, 0, 0, 3, 0, 4), (60000, 20000, 20000, 30, 2, 2, 9)],
)
def test_the_native_q_never_exceeds_the_exact_value(shape_args: tuple[int, ...]) -> None:
    n, s1, s2, window, p1, p2, w = shape_args
    exact = detection_probability_exact(TrialShape(n, s1, s2, window, p1, p2), w)
    native = Fraction(NATIVE.rigorous_detection_probability(n, s1, s2, window, p1, p2, w))
    assert native <= exact
    assert 1 - native >= 1 - exact


def test_the_python_mirror_keeps_a_complement_below_float_resolution() -> None:
    from autkit.low_weight.sampler_bound import bound_terms, trials_for_bound

    shape = TrialShape(100000, 4, p1=3)
    assert bound_terms(shape, 1, [(4, 1.0)]) == pytest.approx(1 / math.comb(100000, 4), rel=1e-9)
    # With a cap allowance of one, the base is 1 + 1/C. Its excess survives raising it to C trials.
    assert bound_terms(shape, math.comb(100000, 4), [(4, 0.25)], pi_upper=1.0) == pytest.approx(math.e / 4)
    # Two trials suffice exactly; the count may carry its one-trial rounding margin.
    assert trials_for_bound(detection_probability_exact(shape, 4), 1.0, 1e-30) in (2, 3)


def test_rigorous_controls_without_the_sampler_are_refused() -> None:
    with pytest.raises(ValueError, match="need rigorousSampler"):
        _rigorous_search({"boundTarget": 0.01, "boundStop": True}, trials=10)


def test_a_near_complete_draw_keeps_q_below_the_exact_value() -> None:
    # P(Hyp(10^8, 1, 10^8 - 1) = 0) = 1e-8 exactly; the native value must not exceed it.
    assert NATIVE.rigorous_detection_probability(100_000_000, 99_999_999, 0, 0, 0, 0, 1) <= 1e-8


@pytest.mark.parametrize(
    ("n", "s", "w"), [(100, 50, 38), (100, 50, 39), (100, 50, 40), (1000, 500, 141), (1000, 500, 200)]
)
def test_the_python_trial_count_is_conservative_for_tiny_q(n: int, s: int, w: int) -> None:
    from decimal import Decimal, localcontext

    from autkit.low_weight.sampler_bound import trials_for_bound

    q = detection_probability_exact(TrialShape(n, s, p1=1), w)
    trials = trials_for_bound(q, 1.0, 0.01)
    with localcontext() as context:
        context.prec = 400
        miss = Decimal(q.denominator - q.numerator) / Decimal(q.denominator)
        # The target is the float 0.01 itself.
        assert miss.ln() * trials <= Decimal(0.01).ln()


def test_the_python_trial_count_takes_extreme_ratios() -> None:
    from autkit.low_weight.sampler_bound import trials_for_bound

    assert trials_for_bound(0.5, 1e308, 1e-20) >= math.ceil((308 + 20) * math.log2(10))


def test_the_schema_refuses_orphan_rigorous_controls_before_routing() -> None:
    from autkit.low_weight.method_params import canonicalize_method_params

    with pytest.raises(ValueError, match="need rigorousSampler"):
        canonicalize_method_params("stern", {"boundTarget": 0.01, "boundStop": True})
    with pytest.raises(ValueError, match="positive boundTarget"):
        canonicalize_method_params("stern", {"rigorousSampler": "ge", "boundTarget": 0.0, "boundStop": True})


def test_probability_setup_is_cheap_for_long_codes() -> None:
    import time

    start = time.perf_counter()
    for w in range(1, 4001):
        NATIVE.rigorous_detection_probability(32000, 2, 0, 0, 1, 0, w)
    assert time.perf_counter() - start < 2.0


def test_cc_walks_never_outnumber_the_planned_workers() -> None:
    # The memory plan leaves one worker for two requested threads; two walks run in turn would hold the credited
    # prefix at one trial.
    payload, _ = NATIVE.run_stern_ge_low_weight_packed(
        np.eye(70, 100, dtype=np.int8),
        threads=2,
        memory_budget_mb=128,
        rigorous_sampler=1,
        rigorous_subset=99,
        p1=0,
        p2=6,
        cc_walk=True,
        cc_restart_interval=1,
        low_weight_class_count=0,
        bound_stop=True,
        bound_target=0.01,
        low_weight_timeout_sec=30.0,
        input_rank=70,
    )
    bound = payload["sampler_bound"]
    assert payload["low_weight_stop_reason"] == "bound-target"
    assert bound["credited_trials"] >= bound["completed_trials"] - payload["seed_count"]


def test_combination_lists_beyond_two_to_the_31_are_refused() -> None:
    matrix = np.hstack([np.eye(68, dtype=np.int8), np.ones((68, 1), dtype=np.int8)])
    with pytest.raises((ValueError, RuntimeError), match="2\\^31"):
        find_low_weight_codewords(
            matrix,
            low_weight_method="stern",
            trials=5,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=0,
            low_weight_class_count=0,
            low_weight_params={
                "rigorousSampler": "stern",
                "rigorousSubset": 68,
                "p1": 16,
                "p2": 0,
                "rigorousWindow": 0,
                "saturationTarget": 0.0,
            },
            tb=1,
            threads=1,
            timeout_sec=None,
        )


def test_a_bound_target_at_or_below_its_slack_is_refused() -> None:
    with pytest.raises(ValueError, match="confidence slack"):
        _rigorous_search({"rigorousSampler": "ge", "boundTarget": 0.01, "boundDataSlack": 0.02, "boundStop": True})


def test_the_python_trial_count_keeps_a_tiny_complement() -> None:
    from autkit.low_weight.sampler_bound import trials_for_bound, weight_class_cap

    q = detection_probability_exact(TrialShape(500, 400, p1=399), 400)
    count = float(weight_class_cap(500, 400, pauli=True, rank=1000))
    assert trials_for_bound(q, count, 0.01) >= 3


def test_a_bound_stop_that_can_never_fire_is_refused() -> None:
    with pytest.raises((ValueError, RuntimeError), match="cannot fire"):
        find_low_weight_codewords(
            np.eye(3, dtype=np.int8),
            low_weight_method="stern",
            trials=None,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=0,
            low_weight_class_count=0,
            low_weight_params={"rigorousSampler": "ge", "p1": 0, "saturationTarget": 0.0, "boundStop": True},
            tb=1,
            threads=1,
            timeout_sec=None,
        )


def test_a_bound_stop_with_an_undetectable_weight_is_refused() -> None:
    with pytest.raises((ValueError, RuntimeError), match="cannot fire"):
        find_low_weight_codewords(
            np.ones((1, 3), dtype=np.int8),
            low_weight_method="stern",
            trials=None,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=0,
            low_weight_class_count=0,
            low_weight_params={
                "rigorousSampler": "ge",
                "rigorousSubset": 3,
                "p1": 1,
                "saturationTarget": 0.0,
                "boundStop": True,
            },
            tb=1,
            threads=1,
            timeout_sec=None,
        )


def test_a_bound_stop_whose_every_trial_is_capped_is_refused() -> None:
    n = 4
    eye = np.eye(n, dtype=np.int8)
    matrix = np.hstack([eye, np.zeros((n, n), dtype=np.int8), eye])  # tripled X-only rows: one pivot per qubit
    with pytest.raises((ValueError, RuntimeError), match="cannot fire"):
        find_low_weight_codewords(
            matrix,
            low_weight_method="stern",
            trials=None,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=0,
            low_weight_class_count=0,
            low_weight_params={
                "rigorousSampler": "ge",
                "rigorousSubset": 2,
                "rigorousDeficiencyCap": 1,
                "saturationTarget": 0.0,
                "boundStop": True,
            },
            tb=3,
            threads=1,
            timeout_sec=None,
        )


def test_the_two_block_and_tripled_routes_sample_the_same_qubits() -> None:
    # The sampler draws coordinates (qubits), so the [X|Z] input, lifted internally, and its tripled form share the
    # Pauli-weight detection probabilities and return the same classes.
    rng = np.random.default_rng(29)
    xz = rng.integers(0, 2, (6, 16), dtype=np.int8)
    tripled = np.hstack([xz, xz[:, :8] ^ xz[:, 8:]])
    payloads = []
    for tb, matrix in ((2, xz), (3, tripled)):
        payload, _ = find_low_weight_codewords(
            matrix,
            low_weight_method="stern",
            trials=3000,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=0,
            low_weight_class_count=0,
            low_weight_params={"rigorousSampler": "ge", "saturationTarget": 0.0},
            tb=tb,
            seed=5,
            threads=1,
            timeout_sec=None,
        )
        payloads.append(payload)
    two, three = (p["sampler_bound"] for p in payloads)
    assert two["coordinates"] == three["coordinates"] == 8 and two["tripled"] and three["tripled"]
    assert [w["q"] for w in two["weights"]] == [w["q"] for w in three["weights"]]
    assert payloads[0]["weight_counts"] == payloads[1]["weight_counts"]
    assert two["valid"] and three["valid"]


@pytest.mark.parametrize(
    ("sampler", "extra"),
    [
        (1, {"rigorous_subset": 3, "p1": 2}),
        (2, {"rigorous_subset": 2, "rigorous_window": 1, "p1": 1, "p2": 1}),
    ],
)
def test_native_store_and_probe_preserve_rigorous_bound_on_two_block_lift(
    tmp_path, sampler: int, extra: dict[str, int]
) -> None:
    rng = np.random.default_rng(43)
    xz = rng.integers(0, 2, (6, 16), dtype=np.int8)
    tripled = np.hstack([xz, xz[:, :8] ^ xz[:, 8:]])
    packed2 = np.ascontiguousarray(pack_rows(xz), dtype=np.uint64)
    packed3 = np.ascontiguousarray(pack_rows(tripled), dtype=np.uint64)
    probe2 = NATIVE.rigorous_trial_probe(
        packed2,
        16,
        tb=2,
        sampler=sampler,
        subset=2,
        window=1 if sampler == 2 else -1,
        p1=1,
        p2=1 if sampler == 2 else 0,
        weight_cap=0,
        seed=5,
        index=0,
    )
    probe3 = NATIVE.rigorous_trial_probe(
        packed3,
        24,
        tb=3,
        sampler=sampler,
        subset=2,
        window=1 if sampler == 2 else -1,
        p1=1,
        p2=1 if sampler == 2 else 0,
        weight_cap=0,
        seed=5,
        index=0,
    )
    assert list(probe2["parts"]) == list(probe3["parts"])
    assert list(probe2["detections"]) == list(probe3["detections"])
    rows2 = {
        np.unpackbits(r.view(np.uint8), bitorder="little")[:16].astype(np.int8).tobytes()
        for r in np.asarray(probe2["rows"])
    }
    rows3 = {
        np.unpackbits(r.view(np.uint8), bitorder="little")[:16].astype(np.int8).tobytes()
        for r in np.asarray(probe3["rows"])
    }
    assert rows2 == rows3

    store_path = tmp_path / f"rig_tb2_{sampler}.cw.npz"
    store_payload = NATIVE.run_stern_ge_low_weight_store(
        xz,
        str(store_path),
        tb=2,
        threads=1,
        seed=5,
        iter_count=200,
        rigorous_sampler=sampler,
        bound_stop=True,
        bound_target=0.05,
        saturation_target=0.0,
        low_weight_class_count=0,
        input_rank=0,
        **extra,
    )
    assert store_payload["status"] == "ok"
    assert store_payload["lw_internal_search_representation"] == "tripled-isometry"
    assert store_payload["sampler_bound"] is not None
    assert store_payload["sampler_bound"]["valid"] is True
    assert store_payload["sampler_bound"]["coordinates"] == 8
    assert store_payload["sampler_bound"]["tripled"] is True
    assert store_payload["params"]["inputRank"] == 6


def test_graph_backends_void_sampler_bound_when_support_cap_drops_classes() -> None:
    import autkit

    # [6, 3] code (rank 3 == dual rank 3): weight-2 has 2 rows (110000, 001100) and weight-4 has 5 rows, so the rank
    # frontier is weight 4 while Stab(weight-2) == Aut(C) (order 16). Setting max_support_nodes=2 keeps weight-2 and
    # drops weight-4 into dropped_support_weight_classes while still returning status == "ok".
    g = np.array(
        [
            [1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [1, 0, 1, 0, 1, 1],
        ],
        dtype=np.int8,
    )
    res_capped = autkit.find_code_automorphisms(
        g,
        kind="classical",
        backend="traces",
        low_weight_method="stern",
        low_weight_params={"rigorousSampler": "ge", "boundTarget": 0.05, "boundStop": True, "saturationTarget": 0.0},
        max_exhaustive_rows=0,
        decompose=False,
        engine_options={"certify": False, "max_support_nodes": 2},
        seed=5,
        threads=1,
    )
    assert res_capped["status"] == "ok"
    assert res_capped["raw"]["dropped_support_weight_classes"] == [4]
    assert res_capped["raw"]["sampler_bound"]["valid"] is False
    assert res_capped["raw"]["sampler_bound"]["invalid_reason"] == "feed-retention"
    assert res_capped["raw"]["low_weight"]["sampler_bound"]["valid"] is False

    res_no_supports = autkit.find_code_automorphisms(
        g,
        kind="classical",
        backend="traces",
        low_weight_method="stern",
        low_weight_params={"rigorousSampler": "ge", "boundTarget": 0.05, "boundStop": True, "saturationTarget": 0.0},
        max_exhaustive_rows=0,
        decompose=False,
        engine_options={
            "certify": False,
            "include_support_nodes": False,
            "include_check_nodes": True,
        },
        seed=5,
        threads=1,
    )
    assert res_no_supports["status"] == "ok"
    assert res_no_supports["raw"]["sampler_bound"]["valid"] is False
    assert res_no_supports["raw"]["sampler_bound"]["invalid_reason"] == "feed-retention"

    # Quantum tb=2 ([X|Z]) and tb=3 ([X|Z|X+Z]) on a [[5, 1]] CSS code whose Pauli weight-2 stabilizers have rank 3 < 4
    # so the rank frontier is Pauli weight 3 (wt_H == 6 on tb=3): max_support_nodes=4 drops the frontier class and must
    # void sampler_bound across both tb=2 and tb=3.
    from autkit._finder.graph import find_graph_automorphisms

    hx = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 1]], dtype=np.int8)
    hz = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], dtype=np.int8)
    z5 = np.zeros_like(hx)
    q_tb2 = np.block([[hx, z5], [z5, hz]])
    q_tb3 = np.hstack([q_tb2, q_tb2[:, :5] ^ q_tb2[:, 5:]])
    for tb_val, mat in ((2, q_tb2), (3, q_tb3)):
        res_q = find_graph_automorphisms(
            mat,
            tb=tb_val,
            nauty_mode="traces",
            low_weight_method="stern",
            low_weight_params={
                "rigorousSampler": "stern",
                "boundTarget": 0.05,
                "boundStop": True,
                "saturationTarget": 0.0,
            },
            max_exhaustive_rows=0,
            decompose=False,
            engine_options={"max_support_nodes": 4},
            seed=5,
            threads=1,
        )
        assert res_q["dropped_support_weight_classes"], tb_val
        assert res_q["sampler_bound"]["valid"] is False, tb_val
        assert res_q["sampler_bound"]["invalid_reason"] == "feed-retention", tb_val
        assert res_q["low_weight"]["sampler_bound"]["valid"] is False, tb_val


def test_rigorous_trial_probe_validates_tb_and_column_divisibility() -> None:
    packed = np.zeros((2, 1), dtype=np.uint64)
    with pytest.raises((ValueError, RuntimeError), match="divisible"):
        NATIVE.rigorous_trial_probe(packed, 5, tb=2, sampler=1)
    with pytest.raises((ValueError, RuntimeError), match="supports tb=1, tb=2 and tripled tb=3"):
        NATIVE.rigorous_trial_probe(packed, 8, tb=4, sampler=1)
