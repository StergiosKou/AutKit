"""The saturationTarget stop: a search ends once the one-more test on the watched classes is small."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import _gf2_rank, hamming_generator, repo_code

from autkit.automorphism.automorphism_finder import find_low_weight_codewords

STERN_UNBOUNDED_ITER_COUNT = (1 << 31) - 1
# The [15, 11, 3] Hamming code has 35 weight-3 and 105 weight-4 codewords.
WEIGHT_THREE_WORDS = 35
WEIGHT_FOUR_WORDS = 105
# (method, method parameters, engine options, threads), Stern with an unbounded trial budget: Stern on one merged store (one thread, and indexed streams
# merged between rounds on four), one CC walk, and seed streams and CC walks that keep their own stores merged into one
# at every round, then random-GE and its CC walk on the batch lane with several workers and on the fixed-duration
# worker-local lane with one. Every lane decides on the one store its result comes from.
LANES = [
    ("stern", {}, {}, 1),
    ("stern", {}, {}, 4),
    ("stern", {"geUpdate": "cc1"}, {"stern_seed_count": 1}, 2),
    ("stern", {}, {"stern_seed_count": 3}, 2),
    ("stern", {"geUpdate": "cc1"}, {}, 4),
    ("random-ge", {}, {}, 4),
    ("random-ge", {}, {"fixed_duration": True}, 1),
    ("random-ge", {"geUpdate": "cc1"}, {}, 4),
    ("random-ge", {"geUpdate": "cc1"}, {"fixed_duration": True}, 1),
]
# Lanes whose workers keep separate stores until the stop (the fixed-duration worker-local lane, asked for explicitly):
# no decision could see the rows the search returns, so they refuse the stop.
SEPARATE_STORE_LANES = [
    ("random-ge", {}, {"fixed_duration": True, "ge_merge": "end"}, 4),
    ("random-ge", {}, {"fixed_duration": True, "ge_merge": "end"}, 0),
    ("random-ge", {"geUpdate": "cc1"}, {"fixed_duration": True, "ge_merge": "end"}, 4),
]


@pytest.mark.parametrize(("method", "params", "options", "threads"), LANES)
def test_a_small_target_stops_with_the_whole_class(method: str, params: dict, options: dict, threads: int) -> None:
    payload, rows = _search(method, {**params, "saturationTarget": 0.01}, options, threads)
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}
    assert 0.0 <= payload["incomplete_estimate"] < 0.01
    assert 0.0 <= payload["missing_estimate"] < 0.01
    assert payload["coupon_estimate"] == pytest.approx(WEIGHT_THREE_WORDS, abs=0.01)
    assert len({tuple(row) for row in np.asarray(rows)}) == WEIGHT_THREE_WORDS


# The lanes whose stop trial does not depend on the thread schedule.
DETERMINISTIC_LANES = [
    lane for lane in LANES if "stern_seed_count" not in lane[2] and not (lane[2].get("fixed_duration") and lane[3] > 1)
]


@pytest.mark.parametrize(("method", "params", "options", "threads"), DETERMINISTIC_LANES)
def test_a_larger_target_never_stops_later(method: str, params: dict, options: dict, threads: int) -> None:
    # Every row must also reach saturationMinHits, which binds once the coupon estimate is small.
    strict, _ = _search(method, {**params, "saturationTarget": 0.01}, options, threads)
    loose, _ = _search(method, {**params, "saturationTarget": 10.0}, options, threads)
    trials = "low_weight_trials_done"
    assert loose["low_weight_stop_reason"] == "saturated"
    assert loose["incomplete_estimate"] < 10.0
    assert loose["low_weight_rows_below_min_hits"] == 0
    assert loose[trials] <= strict[trials]


# Rows of a code whose lightest class is the single weight-2 word 1100000000; the next is the single weight-3 word.
ONE_WORD_CLASS = np.array(
    [[1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]], dtype=np.uint8
)
# Lanes whose hits are plain trial counts (no CC-walk windowing).
UNWINDOWED_LANES = [lane for lane in DETERMINISTIC_LANES if "geUpdate" not in lane[1]]


@pytest.mark.parametrize(("method", "params", "options", "threads"), UNWINDOWED_LANES)
def test_a_one_word_class_needs_the_one_more_test(method: str, params: dict, options: dict, threads: int) -> None:
    # Had the class a second word, c hits would all miss it with probability 2 (1/2)^c, which is below 0.01 only
    # from c = 8; the coupon point estimate e^-c is below it from c = 5. Without the per-row minimum the one-more
    # test alone decides, so the stop comes after at least 8 hits at weight 2.
    payload, _ = _search(
        method, {**params, "saturationTarget": 0.01, "saturationMinHits": 1}, options, threads, matrix=ONE_WORD_CLASS
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"]["2"] == 1
    assert int(payload["occurrence_weight_counts"]["2"]) >= 8
    assert 0.0 <= payload["incomplete_estimate"] < 0.01


@pytest.mark.parametrize(("method", "params", "options", "threads"), DETERMINISTIC_LANES)
def test_more_hits_per_row_never_stop_sooner(method: str, params: dict, options: dict, threads: int) -> None:
    trials = "low_weight_trials_done"
    stops = [
        _search(method, {**params, "saturationTarget": 0.01, "saturationMinHits": hits}, options, threads)[0][trials]
        for hits in (1, 6, 30)
    ]
    assert stops == sorted(stops)
    # Walks and seed streams with their own stores decide only at round barriers, and on this small code their first
    # round (1-2 walk windows, or 64 evaluations per non-CC stream) already gives every row 30 hits.
    rounds = method == "stern" and (
        int(options.get("stern_seed_count", 0)) > 1
        or (params.get("geUpdate") == "cc1" and "stern_seed_count" not in options)
    )
    assert rounds or stops[0] < stops[2]


@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_saturation_min_hits_is_validated(method: str) -> None:
    for bad in (0, 256, 2.0):
        with pytest.raises(ValueError, match="saturationMinHits"):
            _search(method, {"saturationTarget": 0.01, "saturationMinHits": bad}, {}, 1)


@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_windowed_hits_is_validated(method: str) -> None:
    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="windowedHits"):
            _search(method, {"saturationTarget": 0.01, "windowedHits": bad}, {}, 1)


def _one_more(hits: int, distinct: int) -> float:
    return (distinct + 1) * (distinct / (distinct + 1)) ** hits if hits > distinct else float("inf")


@pytest.mark.parametrize(("method", "params", "options", "threads"), LANES)
def test_saturation_classes_reproduce_the_stop(method: str, params: dict, options: dict, threads: int) -> None:
    # The payload's saturation_classes are the counts the last check used: the one-more test summed over them is
    # incomplete_estimate, and they show why the stop fired.
    payload, _ = _search(method, {**params, "saturationTarget": 0.01}, options, threads, classes=2)
    classes = payload["saturation_classes"]
    assert set(classes) == {"3", "4"}
    total = sum(_one_more(c["hits"], c["distinct"]) for c in classes.values())
    assert total == pytest.approx(payload["incomplete_estimate"], rel=1e-9)
    assert payload["low_weight_stop_reason"] == "saturated" and total < 0.01
    assert all(c["below_min_hits"] == 0 and not c["truncated"] for c in classes.values())
    assert {w: c["distinct"] for w, c in classes.items()} == {"3": WEIGHT_THREE_WORDS, "4": WEIGHT_FOUR_WORDS}
    windowed = params.get("geUpdate") == "cc1"
    assert payload["windowed_hits"] is windowed
    # The occurrence histogram is reported exactly only up to occurrence_weight_counts_exact_to.
    exact_to = int(payload["occurrence_weight_counts_exact_to"])
    for weight, counts in classes.items():
        if int(weight) <= exact_to:
            produced = int(payload["occurrence_weight_counts"][weight])
            assert counts["hits"] <= produced if windowed else counts["hits"] == produced


CC_WALK_LANES = [lane for lane in LANES if lane[1].get("geUpdate") == "cc1"]


@pytest.mark.parametrize("threads", [1, 2])
def test_interleaved_walks_count_a_row_once_per_window_of_each_walk(threads: int) -> None:
    # random-GE's batch lane interleaves 16 CC walks. 512 trials are 32 steps of each walk, inside its first scheduled
    # window, so the 35 weight-3 rows can gather at most one windowed hit per walk each, 560 in all. Remembering only a
    # row's last window counted a row found alternately by two walks at every switch: 1,372 hits, and a stop at M = 30.
    payload, _ = find_low_weight_codewords(
        hamming_generator(4),
        low_weight_method="random-ge",
        trials=512,
        stab_target=0,
        stab_trials=5,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=20.0,
        low_weight_class_count=1,
        low_weight_params={"geUpdate": "cc1", "saturationTarget": 0.005, "saturationMinHits": 30},
        tb=1,
        seed=3,
        threads=threads,
        decompose=False,
        timeout_sec=None,
    )
    assert payload["low_weight_stop_reason"] == "trial-budget"
    assert payload["saturation_classes"]["3"]["hits"] <= 16 * WEIGHT_THREE_WORDS


@pytest.mark.parametrize(("method", "params", "options", "threads"), CC_WALK_LANES)
def test_cc_walk_hits_count_once_per_window(method: str, params: dict, options: dict, threads: int) -> None:
    # Successive walk steps re-find the same rows. Windowed, a row counts once per walk window, so the stop's hits
    # fall below the rows produced; unwindowed, they are the rows produced. The occurrence histogram counts every
    # produced row either way.
    windowed, _ = _search(method, {**params, "saturationTarget": 0.01}, options, threads)
    raw, _ = _search(method, {**params, "saturationTarget": 0.01, "windowedHits": False}, options, threads)
    assert windowed["windowed_hits"] is True and raw["windowed_hits"] is False
    assert windowed["saturation_classes"]["3"]["hits"] < int(windowed["occurrence_weight_counts"]["3"])
    assert raw["saturation_classes"]["3"]["hits"] == int(raw["occurrence_weight_counts"]["3"])
    assert windowed["weight_counts"] == {"3": WEIGHT_THREE_WORDS}


@pytest.mark.parametrize(("method", "params", "options", "threads"), UNWINDOWED_LANES)
def test_windowed_hits_changes_nothing_off_a_cc_walk(method: str, params: dict, options: dict, threads: int) -> None:
    on, _ = _search(method, {**params, "saturationTarget": 0.01}, options, threads)
    off, _ = _search(method, {**params, "saturationTarget": 0.01, "windowedHits": False}, options, threads)
    assert on["saturation_classes"] == off["saturation_classes"]
    assert on["incomplete_estimate"] == off["incomplete_estimate"]


@pytest.mark.parametrize(("method", "params", "options", "threads"), LANES)
def test_two_classes_stop_once_both_are_saturated(method: str, params: dict, options: dict, threads: int) -> None:
    payload, _ = _search(method, {**params, "saturationTarget": 0.01}, options, threads, classes=2)
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS, "4": WEIGHT_FOUR_WORDS}
    assert 0.0 <= payload["missing_estimate"] < 0.01
    assert payload["coupon_estimate"] == pytest.approx(WEIGHT_THREE_WORDS + WEIGHT_FOUR_WORDS, abs=0.01)


@pytest.mark.parametrize(("method", "params", "options", "threads"), LANES)
def test_the_rank_frontier_stops_once_every_kept_class_is_saturated(
    method: str, params: dict, options: dict, threads: int
) -> None:
    # The lone weight-2 word saturates within one check, but the rank-frontier retention also keeps the 35 weight-3
    # Hamming words needed to span the code, and an incomplete kept class shrinks the group that preserves them.
    payload, _ = _search(
        method, {**params, "saturationTarget": 0.01}, options, threads, classes=0, matrix=_pair_hamming()
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"2": 1, "3": WEIGHT_THREE_WORDS}
    assert 0.0 <= payload["missing_estimate"] < 0.01
    assert payload["coupon_estimate"] == pytest.approx(1 + WEIGHT_THREE_WORDS, abs=0.01)


@pytest.mark.parametrize(("method", "params", "options", "threads"), LANES)
def test_the_rank_frontier_stops_on_a_spanning_lightest_class(
    method: str, params: dict, options: dict, threads: int
) -> None:
    payload, _ = _search(method, {**params, "saturationTarget": 0.01}, options, threads, classes=0)
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}
    assert payload["coupon_estimate"] == pytest.approx(WEIGHT_THREE_WORDS, abs=0.01)


def _pair_hamming() -> np.ndarray:
    """The direct sum of the weight-2 word `11` and the [15, 11, 3] Hamming code."""
    hamming = hamming_generator(4)
    pair = np.zeros((1, 2 + hamming.shape[1]), dtype=np.int8)
    pair[0, :2] = 1
    return np.vstack([pair, np.hstack([np.zeros((hamming.shape[0], 2), dtype=np.int8), hamming])])


@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_a_negative_target_is_refused(method: str) -> None:
    with pytest.raises(ValueError, match="saturationTarget"):
        _search(method, {"saturationTarget": -1.0}, {}, 1)


@pytest.mark.parametrize(("method", "params", "options", "threads"), LANES)
def test_repeated_supplied_rows_are_not_sampling_hits(method: str, params: dict, options: dict, threads: int) -> None:
    # The supplied rows are found words but not uniform draws: 100 copies of the
    # generator must not make the coupon estimate look saturated early.
    payload, _ = _search(
        method, {**params, "saturationTarget": 0.01}, options, threads, matrix=np.tile(hamming_generator(4), (100, 1))
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}


def test_stern_refuses_the_unique_target_on_its_cc_walks() -> None:
    # Each Stern CC walk keeps its own store, so a unique count would not see the merged classes.
    with pytest.raises((ValueError, RuntimeError), match="one merged Stern store"):
        _search(
            "stern",
            {"geUpdate": "cc1", "uniqueTarget": 35, "uniqueTargetWeight": 3},
            {},
            1,
        )


@pytest.mark.parametrize(("method", "params", "options", "threads"), SEPARATE_STORE_LANES)
def test_lanes_with_separate_stores_refuse_the_saturation_stop(
    method: str, params: dict, options: dict, threads: int
) -> None:
    # Refused up front, as a ValueError before any native call (a native refusal surfaces as a RuntimeError).
    with pytest.raises(ValueError, match="saturation_target"):
        _search(method, {**params, "saturationTarget": 0.01}, options, threads)


def test_the_fixed_duration_batch_merge_lane_saturates_on_several_workers() -> None:
    # ge_merge="batch" merges into one store after every batch, so the stop runs there on any thread count.
    payload, rows = _search("random-ge", {"saturationTarget": 0.01}, {"fixed_duration": True, "ge_merge": "batch"}, 4)
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}
    assert "ge_merge_reason" not in payload  # asked for, not chosen


@pytest.mark.parametrize("params", [{}, {"geUpdate": "cc1"}], ids=["uniform", "cc-walk"])
@pytest.mark.parametrize("threads", [1, 4, 0])
def test_an_unset_merge_takes_the_batch_merge_for_the_stop_on_several_workers(params: dict, threads: int) -> None:
    payload, _ = _search("random-ge", {**params, "saturationTarget": 0.01}, {"fixed_duration": True}, threads)
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}
    if threads == 1:
        # One worker decides on its own store: the worker-local lane keeps its default.
        assert payload["ge_merge"] == "end" and "ge_merge_reason" not in payload
    else:
        assert payload["ge_merge"] == "batch"
        assert "one merged store" in payload["ge_merge_reason"]
    # Without the stop the fixed-duration default is untouched.
    plain, _ = _search("random-ge", params, {"fixed_duration": True}, threads, low_weight_timeout_sec=0.3)
    assert plain["ge_merge"] == "end" and "ge_merge_reason" not in plain


@pytest.mark.parametrize(("method", "params", "options", "threads"), SEPARATE_STORE_LANES)
def test_lanes_with_separate_stores_keep_their_cutoff_by_default(
    method: str, params: dict, options: dict, threads: int
) -> None:
    # No default saturation stop where it would be refused: the search runs to its trial budget or cutoff.
    payload, _ = _search(
        method,
        params,
        options,
        threads,
        low_weight_timeout_sec=0.5,
        trials=200 if method == "stern" else None,
    )
    assert payload["low_weight_stop_reason"] != "saturated"


@pytest.mark.parametrize(
    ("method", "params", "options"),
    [
        ("stern", {}, {}),
        ("random-ge", {}, {}),
        ("random-ge", {}, {"fixed_duration": True}),
    ],
)
def test_saturation_alone_is_a_stopping_criterion(method: str, params: dict, options: dict) -> None:
    payload, _ = _search(method, {**params, "saturationTarget": 0.01}, options, 1, low_weight_timeout_sec=0)
    assert payload["low_weight_stop_reason"] == "saturated"


def test_stern_occurrence_histogram_holds_only_exact_weights() -> None:
    # Capped Stern weights are lower bounds; the histogram must not record them as weights.
    generator = np.zeros((3, 128), dtype=np.int8)
    for row, support in enumerate(([0, 1], [*range(2, 8), 64, 65], [*range(8, 14), 66, 67])):
        generator[row, support] = 1
    words = [np.bitwise_xor.reduce(generator[list(mask)], axis=0) for r in (1, 2, 3) for mask in _subsets(3, r)]
    weights = {str(int(word.sum())) for word in words}
    payload, _ = find_low_weight_codewords(
        generator,
        low_weight_method="stern",
        trials=10,
        stab_target=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_class_count=1,
        tb=1,
        seed=3,
        threads=1,
        timeout_sec=None,
    )
    assert set(payload["occurrence_weight_counts"]) - {"0"} <= weights


def _subsets(n: int, r: int) -> list[tuple[int, ...]]:
    from itertools import combinations

    return list(combinations(range(n), r))


def _search(
    method: str,
    params: dict,
    options: dict,
    threads: int,
    classes: int = 1,
    *,
    matrix: np.ndarray | None = None,
    low_weight_timeout_sec: float = 20.0,
    trials: int | None = None,
) -> tuple[dict, np.ndarray]:
    # Stern runs on an unbounded trial budget unless the test sets one, so no default stop applies.
    if trials is None and method == "stern":
        trials = STERN_UNBOUNDED_ITER_COUNT
    return find_low_weight_codewords(
        hamming_generator(4) if matrix is None else matrix,
        low_weight_method=method,
        trials=trials,
        stab_target=0,
        stab_trials=5,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=low_weight_timeout_sec,
        low_weight_class_count=classes,
        low_weight_params=params,
        tb=1,
        seed=3,
        threads=threads,
        decompose=False,
        timeout_sec=None,
        engine_options=options,
    )


def test_saturation_does_not_start_the_stable_batch_stop_without_a_stab_target() -> None:
    # The monitor runs for the saturation target; with stab_target=0 the stable-batch stop must not end the search.
    payload, _ = find_low_weight_codewords(
        hamming_generator(4),
        low_weight_method="stern",
        trials=100,
        stab_target=0,
        stab_trials=5,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_class_count=1,
        low_weight_params={"saturationTarget": 0.01},
        seed=3,
        threads=1,
        timeout_sec=None,
    )
    assert payload["low_weight_stop_reason"] != "stability-target"


def test_stern_occurrence_histogram_does_not_depend_on_scheduling() -> None:
    # Two workers' retention caps fall at scheduling-dependent times; only weights below the final cap are kept.
    runs = [_search("stern", {"saturationTarget": 0.01}, {}, 2, classes=2, trials=1000)[0] for _ in range(6)]
    histograms = {str(sorted(run["occurrence_weight_counts"].items())) for run in runs}
    assert len(histograms) == 1, histograms
    exact_to = int(runs[0]["occurrence_weight_counts_exact_to"])
    assert all(int(w) <= exact_to for w in runs[0]["occurrence_weight_counts"] if w != "0")


def test_stern_histogram_bound_holds_under_a_row_limit() -> None:
    # A native row limit can drop a class and raise the retention cap again; the reported bound is the lowest cap any
    # row was weighed under, so every entry up to it is complete.
    from autkit import _stern_ge_lw_native as native

    matrix = np.ascontiguousarray(hamming_generator(4), dtype=np.int8)
    common = {"seed": 3, "threads": 1, "iter_count": 100, "low_weight_class_count": 2, "prune_by_best": False}
    limited, _ = native.run_stern_ge_low_weight_packed(matrix, max_vectors=35, **common)
    reference, _ = native.run_stern_ge_low_weight_packed(matrix, weight_ceiling=15, **common)
    exact_to = int(limited["occurrence_weight_counts_exact_to"])
    for weight in range(1, exact_to + 1):
        key = str(weight)
        assert limited["occurrence_weight_counts"].get(key, 0) == reference["occurrence_weight_counts"].get(key, 0), key


def test_stern_histogram_bound_respects_the_weight_ceiling() -> None:
    from autkit import _stern_ge_lw_native as native

    matrix = np.ascontiguousarray(hamming_generator(4), dtype=np.int8)
    common = {"seed": 3, "threads": 1, "iter_count": 100, "low_weight_class_count": 2, "prune_by_best": False}
    payload, _ = native.run_stern_ge_low_weight_packed(matrix, weight_ceiling=2, **common)
    assert int(payload["occurrence_weight_counts_exact_to"]) <= 2


def test_stern_histogram_bound_does_not_depend_on_scheduling_in_rank_frontier_mode() -> None:
    # Worker-local rank frontiers differ by scheduling; the bound comes from the merged result.
    from autkit import _stern_ge_lw_native as native

    matrix = np.random.default_rng(0).integers(0, 2, (6, 15), dtype=np.int8)
    common = {"seed": 3, "threads": 2, "iter_count": 513, "window": 0, "low_weight_class_count": 0}
    payloads = [native.run_stern_ge_low_weight_packed(matrix, prune_by_best=False, **common)[0] for _ in range(12)]
    bounds = {int(p["occurrence_weight_counts_exact_to"]) for p in payloads}
    histograms = {str(sorted(p["occurrence_weight_counts"].items())) for p in payloads}
    assert len(bounds) == 1 and len(histograms) == 1, (bounds, len(histograms))


def test_stern_histogram_bound_does_not_depend_on_scheduling_under_a_row_limit() -> None:
    from autkit import _stern_ge_lw_native as native

    matrix = np.random.default_rng(0).integers(0, 2, (6, 15), dtype=np.int8)
    common = {"seed": 3, "threads": 2, "iter_count": 513, "window": 0, "low_weight_class_count": 3, "max_vectors": 5}
    payloads = [
        native.run_stern_ge_low_weight_packed(matrix, prune_by_best=False, weight_ceiling=15, **common)[0]
        for _ in range(12)
    ]
    assert len({str(sorted(p["occurrence_weight_counts"].items())) for p in payloads}) == 1
    assert len({int(p["occurrence_weight_counts_exact_to"]) for p in payloads}) == 1


def test_stern_histogram_counts_rows_below_the_floor() -> None:
    # The histogram counts search rows before the floor and ceiling filters.
    from autkit import _stern_ge_lw_native as native

    matrix = np.ascontiguousarray(hamming_generator(4), dtype=np.int8)
    common = {"seed": 3, "threads": 1, "iter_count": 100, "low_weight_class_count": 2, "prune_by_best": False}
    floored, _ = native.run_stern_ge_low_weight_packed(matrix, weight_floor=4, weight_ceiling=15, **common)
    reference, _ = native.run_stern_ge_low_weight_packed(matrix, weight_ceiling=15, **common)
    # Weight 3 lies below the floor: it is counted all the same.
    shared = min(int(floored["occurrence_weight_counts_exact_to"]), int(reference["occurrence_weight_counts_exact_to"]))
    assert shared >= 3
    for weight in range(1, shared + 1):
        key = str(weight)
        assert floored["occurrence_weight_counts"].get(key, 0) == reference["occurrence_weight_counts"].get(key, 0), key


def test_stern_histogram_total_does_not_depend_on_scheduling() -> None:
    # "0" totals the listed entries: collisions skipped by a scheduling-dependent cap do not enter it.
    from autkit import _stern_ge_lw_native as native

    matrix = np.random.default_rng(0).integers(0, 2, (8, 17), dtype=np.int8)
    common = {"seed": 3, "threads": 2, "iter_count": 513, "window": 2, "p1": 3, "p2": 3}
    payloads = [
        native.run_stern_ge_low_weight_packed(
            matrix, low_weight_class_count=3, max_vectors=5, prune_by_best=False, **common
        )[0]
        for _ in range(10)
    ]
    assert len({str(sorted(p["occurrence_weight_counts"].items())) for p in payloads}) == 1
    counts = payloads[0]["occurrence_weight_counts"]
    assert int(counts["0"]) == sum(int(v) for w, v in counts.items() if w != "0")


def test_the_tripled_layout_waits_for_the_rank_frontier() -> None:
    # The lightest class of the [[48,6]] hyperbolic surface code saturates at the first check but spans rank 31 of 42;
    # the search must keep going through the rank frontier (weight 8) and reach the full group. It runs on the tripled
    # [X|Z|X+Z] rows, as a two-block search does through their lift.
    import autkit

    code = repo_code("hyperbolic/surface_n48_k6")
    hx, hz = np.asarray(code["hx"], np.uint8), np.asarray(code["hz"], np.uint8)
    stabilizers = np.vstack([np.hstack([hx, np.zeros_like(hx)]), np.hstack([np.zeros_like(hz), hz])])
    result = autkit.find_code_automorphisms(
        stabilizers,
        kind="qpcm",
        decompose=True,
        threads=2,
        timeout_sec=120,
        low_weight_params={"saturationTarget": 0.01},
        # The sampler's stop is under test, not the certification attempt that would otherwise go first.
        engine_options={"certify": False},
    )
    raw = result["raw"]
    assert result["automorphisms"]["order"] == "192"
    assert raw["low_weight_stop_reason"] == "saturated"
    assert raw["rank_frontier_weight"] == 8 and raw["low_weight_rows_below_min_hits"] == 0
    assert raw["low_weight_trials_done"] > 1000


@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_saturation_is_the_default_stop_under_a_cutoff(method: str) -> None:
    payload, _ = find_low_weight_codewords(
        hamming_generator(4),
        low_weight_method=method,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=20.0,
        low_weight_class_count=1,
        seed=3,
        threads=1,
        timeout_sec=None,
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["weight_counts"] == {"3": WEIGHT_THREE_WORDS}
    assert payload["low_weight_rows_below_min_hits"] == 0


@pytest.mark.parametrize("method", ["stern", "random-ge"])
@pytest.mark.parametrize(
    "budget",
    [
        {"trials": 50},
        {"low_weight_timeout_sec": 0.0, "trials": 50},
        {"low_weight_timeout_sec": 0.3, "low_weight_params": {"saturationTarget": 0.0}},
    ],
)
def test_a_trial_budget_or_an_explicit_zero_keeps_its_own_stop(method: str, budget: dict) -> None:
    payload, _ = find_low_weight_codewords(
        hamming_generator(4),
        **{
            "low_weight_method": method,
            "max_exhaustive_rows": 0,
            "completion_mode": "off",
            "low_weight_timeout_sec": 20.0,
            "low_weight_class_count": 1,
            "seed": 3,
            "threads": 1,
            "timeout_sec": None,
            **budget,
        },
    )
    assert payload["low_weight_stop_reason"] in {"trial-budget", "timeout"}


def test_fixed_duration_keeps_running_to_its_cutoff() -> None:
    payload, _ = find_low_weight_codewords(
        hamming_generator(4),
        low_weight_method="random-ge",
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=0.3,
        low_weight_class_count=1,
        seed=3,
        threads=1,
        timeout_sec=None,
        engine_options={"fixed_duration": True},
    )
    assert payload["low_weight_stop_reason"] == "timeout"


def test_stern_cc_walk_steps_count_one_hit_per_reinitialization() -> None:
    # Successive CC-walk information sets share all but one column and re-find the same rows. Counted per step, the
    # Tanner [216,4] Hz rows reached saturationMinHits on correlated hits and the search kept a partly found orbit
    # (order 6 instead of 18 for seeds 1 and 7).
    import autkit

    hz = np.asarray(repo_code("tanner/n216_k4")["hz"], np.uint8)
    for seed in range(1, 9):
        result = autkit.find_code_automorphisms(
            hz,
            kind="classical",
            decompose=True,
            timeout_sec=60,
            threads=2,
            seed=seed,
            low_weight_method="stern",
            low_weight_params={"saturationTarget": 0.01, "geUpdate": "cc1"},
            engine_options={"stern_seed_count": 1},
        )
        assert result["automorphisms"]["order"] == "18", seed


GUARD_LANES = [
    ("random-ge", {}, {}),
    ("random-ge", {}, {"fixed_duration": True}),
    ("stern", {}, {}),
]


@pytest.mark.parametrize(("method", "params", "options"), GUARD_LANES)
def test_a_memory_guard_short_of_the_rank_frontier_is_no_saturation(method: str, params: dict, options: dict) -> None:
    # A one-row guard keeps only the weight-2 row of this rank-2 code: the kept classes never span it, so the stop
    # that ends the search is the guard's, not saturation.
    matrix = np.array([[1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int8)
    payload, rows = _search(
        method,
        {**params, "saturationTarget": 0.01},
        {**options, "memory_guard_rows": 1},
        1,
        classes=0,
        matrix=matrix,
        low_weight_timeout_sec=5.0,
    )
    assert len(np.asarray(rows)) == 1
    assert payload["low_weight_stop_reason"] == "memory-guard"


@pytest.mark.parametrize("seed_count", [0, 1, 3])
def test_a_class_the_row_cap_cut_short_never_looks_saturated(seed_count: int) -> None:
    # A 35-row cap keeps only the weight-3 class of the two requested: the weight-4 class it keeps dropping can never
    # look saturated (the coupon estimate read 140 with 35 rows kept). Several seed streams merge into the capped
    # store at every round.
    from autkit import _stern_ge_lw_native as stern

    for seed in range(1, 4):
        payload, rows = stern.run_stern_ge_low_weight_packed(
            np.ascontiguousarray(hamming_generator(4), dtype=np.int8),
            seed=seed,
            seed_count=seed_count,
            iter_count=4000,
            threads=2,
            max_vectors=WEIGHT_THREE_WORDS,
            prune_by_best=False,
            low_weight_class_count=2,
            saturation_target=0.01,
            stab_trials=5,
            low_weight_timeout_sec=5.0,
        )
        assert len(rows) == WEIGHT_THREE_WORDS
        assert payload["low_weight_stop_reason"] != "saturated", payload["coupon_estimate"]


def test_a_guard_limited_worker_local_search_never_saturates_on_rows_short_of_the_rank() -> None:
    # Rows 0x03, 0x1c, 0x2c (rank 3) under a 9-row guard: on two workers the stop is refused; on one, a saturated stop
    # always returns rows of the full rank, and any other ends as the guard's or the budget's, whatever the seed.
    rows = np.array([[(word >> bit) & 1 for bit in range(6)] for word in (0x03, 0x1C, 0x2C)], dtype=np.int8)

    def search(seed: int, threads: int) -> tuple[dict, np.ndarray]:
        return find_low_weight_codewords(
            rows,
            low_weight_method="random-ge",
            trials=100,
            stab_target=0,
            stab_trials=1,
            max_vectors=0,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=10.0,
            low_weight_class_count=0,
            low_weight_params={"saturationTarget": 100.0, "saturationMinHits": 1},
            tb=1,
            seed=seed,
            threads=threads,
            decompose=False,
            timeout_sec=None,
            engine_options={"fixed_duration": True, "ge_merge": "end", "memory_guard_rows": 9},
        )

    with pytest.raises(ValueError, match="needs one worker"):
        search(23, 2)
    for seed in range(100):
        payload, found = search(seed, 1)
        if payload["low_weight_stop_reason"] == "saturated":
            assert _gf2_rank(np.asarray(found, dtype=np.int8)) == 3, seed


@pytest.mark.medium
def test_seed_producibility_does_not_depend_on_how_many_rows_are_supplied() -> None:
    # Four unit rows, 508 disjoint weight-3 rows and a redundant e1+e2+e3, which no trial can produce: it must stay out
    # of the weight-3 class whether or not the producibility test fits its work bound (duplicating the rows exceeds it).
    units = np.hstack([np.eye(4, dtype=np.int8), np.zeros((4, 3 * 508), dtype=np.int8)])
    triples = np.hstack(
        [np.zeros((508, 4), dtype=np.int8), np.kron(np.eye(508, dtype=np.int8), np.ones((1, 3), dtype=np.int8))]
    )
    seed = np.zeros((1, units.shape[1]), dtype=np.int8)
    seed[0, :3] = 1
    matrix = np.vstack([units, triples, seed])
    for supplied in (matrix, np.vstack([matrix, matrix])):
        payload, _ = _search("random-ge", {"saturationTarget": 0.01}, {}, 2, classes=0, matrix=supplied)
        assert payload["low_weight_stop_reason"] == "saturated"
        assert payload["weight_counts"] == {"1": 4, "3": 508}


def test_stern_admits_only_supplied_rows_its_trials_can_produce() -> None:
    # e1+e2+e3 meets every information set in three columns, so neither Stern's single rows nor its p1 + p2 = 2
    # combinations produce it; kept as a supplied row without its orbit-mates it shrinks the group from 144 to 36.
    import autkit

    matrix = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1],
            [1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=np.int8,
    )
    result = autkit.find_code_automorphisms(
        matrix,
        kind="classical",
        low_weight_method="stern",
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_params={"saturationTarget": 0.01},
        threads=1,
        timeout_sec=30,
    )
    assert result["automorphisms"]["order"] == "144"


def test_worker_local_pool_counts_the_supplied_rows() -> None:
    # Every weight-3 word is supplied, so the class holds 35 rows from the start; the pooled estimate must count them
    # as the batch lane does, finite only once the search has produced more than 35 weight-3 rows.
    words = np.array([row for row in _hamming_codewords() if row.sum() == 3], dtype=np.int8)
    assert len(words) == WEIGHT_THREE_WORDS
    payload, _ = find_low_weight_codewords(
        words,
        low_weight_method="random-ge",
        trials=None,
        stab_target=0,
        stab_trials=1,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=10.0,
        low_weight_class_count=1,
        low_weight_params={"saturationTarget": 1000.0, "saturationMinHits": 1},
        tb=1,
        seed=3,
        threads=1,
        decompose=False,
        timeout_sec=None,
        engine_options={"fixed_duration": True},
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["occurrence_weight_counts"]["3"] > WEIGHT_THREE_WORDS
    assert payload["coupon_estimate"] >= WEIGHT_THREE_WORDS


@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_a_tiny_target_is_resolved(method: str) -> None:
    # The one row of [[1, 1]] is missing with probability about exp(-hits); a 1e-14 target needs that resolved
    # absolutely, not to a precision relative to the class size.
    payload, _ = find_low_weight_codewords(
        np.array([[1, 1]], dtype=np.int8),
        low_weight_method=method,
        trials=100,
        stab_target=0,
        stab_trials=1,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=10.0,
        low_weight_class_count=1,
        low_weight_params={"saturationTarget": 1e-14},
        tb=1,
        seed=3,
        threads=1,
        decompose=False,
        timeout_sec=None,
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["missing_estimate"] < 1e-14


@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_a_guard_eviction_retires_a_stale_rank_frontier(method: str) -> None:
    # Hamming [15,11,3] plus the length-7 repetition code: the 35 weight-3 rows and 1111111 span it at weight 7, but a
    # 35-row guard then evicts the weight-7 class. The frontier found before no longer holds, so the stop is the
    # guard's, never saturation of a rank-11 set of rows.
    matrix = np.zeros((12, 22), dtype=np.int8)
    matrix[:11, :15] = hamming_generator(4)
    matrix[11, 15:] = 1
    payload, rows = find_low_weight_codewords(
        matrix,
        low_weight_method=method,
        trials=None,
        stab_target=0,
        stab_trials=1,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=5.0,
        low_weight_class_count=0,
        low_weight_params={"saturationTarget": 0.01},
        tb=1,
        seed=3,
        threads=1,
        decompose=False,
        timeout_sec=None,
        engine_options={"memory_guard_rows": 35},
    )
    assert len(np.asarray(rows)) == WEIGHT_THREE_WORDS
    assert payload["low_weight_stop_reason"] == "memory-guard"


def test_absorbed_stern_shards_keep_their_row_cap_truncation() -> None:
    # A 10-row cap keeps the 7 weight-3 words of [7,4,3] and drops the weight-4 class whenever it outgrows the cap.
    # Merged stores must carry that truncation, or the merged 7 + 3 rows look like two saturated classes; the outcome
    # must not depend on how the two threads' shards merged.
    from autkit import _stern_ge_lw_native as stern

    def run(threads: int) -> tuple[str, int]:
        payload, _ = stern.run_stern_ge_low_weight_packed(
            np.ascontiguousarray(hamming_generator(3), dtype=np.int8),
            seed=3,
            threads=threads,
            iter_count=1000,
            max_vectors=10,
            prune_by_best=False,
            low_weight_class_count=2,
            stab_trials=40,
            saturation_target=0.01,
            saturation_min_hits=1,
            low_weight_timeout_sec=0.0,
        )
        return payload["low_weight_stop_reason"], payload["low_weight_trials_done"]

    assert run(1)[0] != "saturated"
    outcomes = {run(2) for _ in range(6)}
    assert len(outcomes) == 1 and next(iter(outcomes))[0] != "saturated", outcomes


def _hamming_codewords() -> np.ndarray:
    generator = hamming_generator(4)
    messages = (np.arange(1 << generator.shape[0])[:, None] >> np.arange(generator.shape[0])) & 1
    return (messages @ generator) % 2


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_a_finite_missing_estimate_far_from_the_target_is_reported(method: str) -> None:
    # 80 trials stop well short of saturation (leaving multiple rows estimated missing, far above twice the target):
    # reported as a finite count, never -1.
    import autkit

    generator = np.random.default_rng(4).integers(0, 2, (30, 70), dtype=np.int8)
    payload, _rows = autkit.find_low_weight_codewords(
        generator,
        low_weight_method=method,
        trials=80,
        low_weight_params={"saturationTarget": 1e-9},
        threads=1,
        max_exhaustive_rows=0,
    )
    assert payload["low_weight_stop_reason"] == "trial-budget"
    assert 1.0 < float(payload["missing_estimate"]) < float("inf")


def _rep3x5_plus_hamming15() -> np.ndarray:
    # Rep(3)^5 + Hamming(15, 11): the 40 weight-3 words are two orbits, the 5 repetition words and the 35 Hamming
    # words, and a trial produces a repetition word more often than a Hamming one.
    matrix = np.zeros((16, 30), dtype=np.int8)
    for block in range(5):
        matrix[block, 3 * block : 3 * block + 3] = 1
    matrix[5:, 15:] = hamming_generator(4)
    return matrix


@pytest.mark.parametrize("seed", [4, 25, 61])
def test_the_default_minimum_keeps_a_rarely_produced_orbit_whole(seed: int) -> None:
    # The one-more test alone (saturationMinHits=1) stops on these seeds with a Hamming word missing; the default
    # per-row minimum keeps going until the class is whole.
    def search(params: dict) -> dict:
        payload, _ = find_low_weight_codewords(
            _rep3x5_plus_hamming15(),
            low_weight_method="random-ge",
            trials=None,
            stab_target=0,
            stab_trials=1,
            max_vectors=0,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_timeout_sec=5.0,
            low_weight_class_count=1,
            low_weight_params=params,
            tb=1,
            seed=seed,
            threads=1,
            decompose=False,
            timeout_sec=None,
        )
        assert payload["low_weight_stop_reason"] == "saturated"
        return payload

    assert search({"saturationMinHits": 1})["weight_counts"]["3"] < 40
    assert search({})["weight_counts"] == {"3": 40}


def _stern_streams(
    matrix: np.ndarray,
    params: dict,
    options: dict,
    threads: int = 1,
    stab_target: int | None = 0,
    *,
    trial_budget: bool = True,
    classes: int = 1,
) -> dict:
    # Without trial_budget the search has no trial budget, so it takes the default saturation stop where it applies.
    payload, _ = find_low_weight_codewords(
        matrix,
        low_weight_method="stern",
        trials=STERN_UNBOUNDED_ITER_COUNT if trial_budget else None,
        stab_target=stab_target,
        stab_trials=5,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=10.0,
        low_weight_class_count=classes,
        low_weight_params=params,
        tb=1,
        seed=3,
        threads=threads,
        decompose=False,
        timeout_sec=None,
        engine_options=options,
    )
    return payload


def test_walks_whose_steps_fail_still_reach_their_round_barriers() -> None:
    # Every CC step on the identity code finds no swap, so each walk restarts early and never reaches its scheduled
    # restart; those early restarts are round boundaries too, or no round would ever end.
    payload = _stern_streams(
        np.eye(8, dtype=np.int8), {"geUpdate": "cc1", "saturationTarget": 0.01}, {"stern_seed_count": 3}
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert payload["stern_rounds"] >= 1


def test_the_stable_codeword_stop_keeps_streams_off_the_rounds() -> None:
    # Each walk's stability needs its own full-RREF confirmation, which a merged monitor would skip: an explicit
    # saturation stop is refused there, and a default search keeps the per-stream stability stop.
    params = {"geUpdate": "cc1"}
    with pytest.raises(ValueError, match="one merged Stern store"):
        _stern_streams(
            hamming_generator(4), {**params, "saturationTarget": 0.01}, {"stern_seed_count": 3}, stab_target=1
        )
    default = _stern_streams(hamming_generator(4), params, {"stern_seed_count": 3}, stab_target=1, trial_budget=False)
    assert default["low_weight_stop_reason"] != "saturated" and default["stern_rounds"] == 0


@pytest.mark.parametrize(
    ("params", "options", "classes", "stab_target"),
    [
        ({"geUpdate": "cc1"}, {}, 1, 1),
        ({}, {"stern_seed_count": 3}, 1, 1),
        ({"geUpdate": "cc1", "rankAwareExit": True}, {}, 0, 0),
    ],
    ids=["cc-walks-stab-target", "seed-streams-stab-target", "cc-walks-rank-aware-exit"],
)
def test_stability_the_call_implies_keeps_its_own_stop(
    params: dict, options: dict, classes: int, stab_target: int
) -> None:
    # The stable-codeword stop follows the stability resolution (a positive stab_target, or rankAwareExit at class
    # count zero):
    # the default call must not add a saturation stop these stores would refuse, as it ran before the rounds.
    payload = _stern_streams(
        hamming_generator(4), params, options, stab_target=stab_target, trial_budget=False, classes=classes
    )
    assert payload["low_weight_stop_reason"] != "saturated" and payload["stern_rounds"] == 0


@pytest.mark.parametrize("p1", [2, 3])
def test_every_waiting_stream_keeps_its_scratch_in_the_memory_plan(p1: int) -> None:
    # On the rounds every stream holds its RREF scratch, buckets and subset plans while it waits, so the plan charges
    # them per stream, whatever the number of workers.
    keys = (
        "stern_memory_plan_rref_seed_scratch_bytes",
        "stern_memory_plan_bucket_slab_bytes",
        "stern_memory_plan_subset_plan_bytes",
    )
    plans = []
    for threads in (1, 4):
        payload = _stern_streams(
            hamming_generator(4), {"saturationTarget": 0.01, "p1": p1}, {"stern_seed_count": 4}, threads
        )
        plans.append({key: int(payload[key]) for key in keys})
    assert plans[0] == plans[1]
    assert plans[0]["stern_memory_plan_rref_seed_scratch_bytes"] > 0
    assert plans[0]["stern_memory_plan_bucket_slab_bytes"] > 0
    if p1 == 3:
        assert plans[0]["stern_memory_plan_subset_plan_bytes"] > 0


def test_an_implied_stability_stop_gets_its_batches_on_the_direct_entry_point() -> None:
    # rankAwareExit at class count zero implies the stable-codeword stop, which replaces the default saturation stop;
    # with no stab_trials given it still needs stability batches, or the search ran to its cutoff with no stop.
    from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight

    generator = (np.random.default_rng(2).random((40, 90)) < 0.5).astype(np.int8)
    out = run_stern_low_weight(
        generator,
        stab_target=0,
        stab_trials=None,
        low_weight_class_count=0,
        low_weight_timeout_sec=20.0,
        params={"geUpdate": "cc1", "rankAwareExit": True},
        seed=3,
        threads=1,
    )
    payload = out[0] if isinstance(out, tuple) else out
    assert payload["low_weight_stop_reason"] not in ("timeout", "saturated")


@pytest.mark.parametrize(("stab_target", "refused"), [(1, True), (0, False)])
def test_the_up_front_refusal_sees_the_resolved_stability_target(stab_target: int, refused: bool) -> None:
    # An explicit saturation stop with an active stability stop (a positive resolved stab_target) on CC walks is
    # refused before any attempt; with a zero target the walks take the stop in rounds.
    from autkit.automorphism.search_policy import refuse_unrunnable_sampler

    def call() -> None:
        refuse_unrunnable_sampler(
            "stern",
            {"geUpdate": "cc1", "saturationTarget": 0.01},
            threads=2,
            stab_trials=5,
            stern_seed_count=None,
            above_enumeration=True,
            stab_target=stab_target,
            low_weight_class_count=1,
        )

    if refused:
        with pytest.raises(ValueError, match="one merged Stern store"):
            call()
    else:
        call()


def test_walk_time_leaves_out_the_round_barriers() -> None:
    # On the identity code every walk step fails, so every round ends at an early restart; with three streams on one
    # worker each waits at those barriers while the others run, and that wait is not walk time.
    payload = _stern_streams(
        np.eye(8, dtype=np.int8), {"geUpdate": "cc1", "saturationTarget": 0.01}, {"stern_seed_count": 3}
    )
    assert payload["stern_rounds"] >= 1
    assert float(payload["stern_cc_walk_seconds"]) <= 1.1 * float(payload["native_search_sec"]) + 0.01


@pytest.mark.parametrize(
    ("params", "trials", "stab_trials"),
    [({"rankAwareExit": True}, 2000, None), ({"geUpdate": "cc1", "rankAwareExit": True}, None, 0)],
    ids=["indexed-trial-budget", "cc-walks-stab-trials-zero"],
)
def test_an_explicit_budget_or_zero_batches_keep_their_own_stop(
    params: dict, trials: int | None, stab_trials: int
) -> None:
    # rankAwareExit at class count zero implies the stability stop only where it replaces the default saturation stop:
    # a trial budget, or an explicit stab_trials=0, keeps its stop (no stability batches are added), as before.
    from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight

    out = run_stern_low_weight(
        hamming_generator(4),
        params=params,
        seed=3,
        trials=trials,
        stab_trials=stab_trials,
        stab_target=0,
        threads=1,
        low_weight_class_count=0,
        low_weight_timeout_sec=1.0,
    )
    payload = out[0] if isinstance(out, tuple) else out
    assert payload["low_weight_stop_reason"] == "trial-budget"


@pytest.mark.parametrize("timeout_sec", [None, 30.0])
def test_the_default_saturation_stop_applies_with_and_without_a_timer(timeout_sec: float | None) -> None:
    from autkit.low_weight._low_weight_common import DEFAULT_SATURATION_TARGET, resolve_saturation_target

    assert resolve_saturation_target(None, trial_budget=False, fixed_duration=False) == DEFAULT_SATURATION_TARGET
    payload, _rows = find_low_weight_codewords(
        hamming_generator(4), low_weight_method="random-ge", max_exhaustive_rows=0, threads=1, timeout_sec=timeout_sec
    )
    assert float(payload["saturation_target"]) == DEFAULT_SATURATION_TARGET


@pytest.mark.parametrize("tb", [2, 3])
@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize("ge_update", ["uniform", "cc1"])
@pytest.mark.parametrize("class_count", [0, 1])
def test_saturation_stop_on_two_and_three_block_layouts(tb: int, method: str, ge_update: str, class_count: int) -> None:
    """Both tb=2 (two-block symplectic) and tb=3 (tripled) saturate cleanly under uniform and CC1 updates."""
    from _code_fixtures import _split_symp, _tripled, steane

    hx, hz = steane()
    symp = _split_symp(hx, hz)
    matrix = symp if tb == 2 else _tripled(symp)
    payload, rows = find_low_weight_codewords(
        matrix,
        low_weight_method=method,
        low_weight_params={"geUpdate": ge_update, "saturationTarget": 0.01},
        tb=tb,
        low_weight_class_count=class_count,
        max_exhaustive_rows=0,
        completion_mode="off",
        seed=7,
        threads=2,
        low_weight_timeout_sec=20.0,
        timeout_sec=None,
    )
    assert payload["low_weight_stop_reason"] == "saturated"
    assert int(payload["low_weight_rows_below_min_hits"]) == 0
    assert rows.shape[0] > 0
    if class_count == 0:
        assert int(payload["rank_frontier_weight"]) == 4
