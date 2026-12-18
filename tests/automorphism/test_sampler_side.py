"""The side a classical sampler saturates: the code or its dual (`autkit.automorphism.sampler_side`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import autkit
from autkit._linalg.gf2_rref import gf2_rank
from autkit.automorphism import sampler_side
from autkit.automorphism.sampler_side import choose_side, hits_to_stop, occupancy_size, read_side
from autkit.quantum.css_code import gf2_kernel_basis

SEED = 5
THREADS = 2


def test_the_occupancy_size_solves_the_models_equation() -> None:
    # Two rows after three hits give a class size of 3.43.
    assert occupancy_size(3, 2) == pytest.approx(3.43, abs=0.01)
    for hits, distinct in ((40, 30), (5_000, 4_000), (10**6, 999_000)):
        size = occupancy_size(hits, distinct)
        assert size * (1.0 - math.exp(-hits / size)) == pytest.approx(distinct, rel=1e-9)
    # Every hit new: the class has no size yet.
    assert occupancy_size(7, 7) == math.inf
    assert occupancy_size(0, 0) == math.inf


@pytest.mark.parametrize(
    ("size", "min_hits", "target", "expected"),
    # Hits per row to stop at a target of 0.01.
    [
        (10, 6, 0.01, 9.2),
        (100, 6, 0.01, 13.4),
        (10_000, 6, 0.01, 20.0),
        (10_000, 1, 0.01, 13.8),
        (10_000, 3, 0.01, 14.4),
    ],
)
def test_the_hits_a_class_needs_follow_the_saturation_note(
    size: int, min_hits: int, target: float, expected: float
) -> None:
    assert hits_to_stop(size, min_hits=min_hits, target=target) == pytest.approx(expected, abs=0.06)


def test_a_small_class_needs_at_least_the_minimum_hits() -> None:
    assert hits_to_stop(1, min_hits=6, target=0.5) >= 6.0


def _payload(trials: int, classes: dict[int, tuple[int, int]], stop: str = "trial-budget") -> dict[str, object]:
    return {
        "low_weight_trials_done": trials,
        "low_weight_stop_reason": stop,
        "saturation_min_hits": 6,
        "saturation_target": 0.005,
        "saturation_classes": {
            str(weight): {"hits": hits, "distinct": distinct, "below_min_hits": 0, "truncated": False}
            for weight, (hits, distinct) in classes.items()
        },
    }


def test_a_reading_is_of_the_heaviest_watched_class() -> None:
    reading = read_side(_payload(1000, {4: (900, 30), 9: (120, 100)}))
    assert reading.frontier_weight == 9
    size = occupancy_size(120, 100)
    assert reading.hits_per_row == pytest.approx(120 / size)
    needed = hits_to_stop(size, min_hits=6, target=0.005)
    assert reading.projected_trials == pytest.approx(1000 * needed / (120 / size))
    # No frontier yet, or every hit new: nothing to project.
    assert read_side(_payload(1000, {})).projected_trials == math.inf
    unread = read_side(_payload(1000, {9: (50, 50)}))
    assert (unread.hits_per_row, unread.projected_trials) == (0.0, math.inf)
    # Slowest-converging bottleneck class wins even when it is lighter than the heaviest class.
    bottleneck = read_side(_payload(1000, {4: (20, 19), 9: (900, 30)}))
    assert bottleneck.frontier_weight == 4
    # Non-finite saturation target maps cleanly to unread rather than leaking NaN/-1.
    bad_target = _payload(1000, {4: (100, 50)})
    bad_target["saturation_target"] = float("nan")
    bad = read_side(bad_target)
    assert (bad.frontier_weight, bad.hits_per_row, bad.projected_trials) == (None, 0.0, math.inf)


def _rounds(table: dict[str, list[dict[str, object]]]):
    """A probe that answers each side's rounds from a list, recording the trials it was asked for."""
    asked: dict[str, list[int]] = {side: [] for side in table}

    def probe(side: str, trials: int, seconds: float) -> dict[str, object]:
        asked[side].append(trials)
        return table[side][len(asked[side]) - 1]

    return probe, asked


def test_the_side_nearer_its_stop_wins_once_one_is_read() -> None:
    # The code has a large class at weight 12, the dual a small one at weight 7: after the same work the dual has
    # most of its rows several times and the code a tenth of its own once.
    probe, asked = _rounds(
        {
            "given": [_payload(1024, {12: (300, 300)}), _payload(2048, {12: (600, 590)})],
            "dual": [_payload(1024, {7: (9, 9)}), _payload(2048, {7: (60, 20)})],
        }
    )
    record = choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=0.0)
    assert (record["side"], record["reason"], record["rounds"]) == ("dual", "projection", 2)
    assert asked == {"given": [1024, 2048], "dual": [1024, 2048]}
    readings = record["readings"]
    assert readings["dual"]["projected_trials"] < readings["given"]["projected_trials"]


def test_each_round_gives_both_sides_the_same_elimination_work() -> None:
    probe, asked = _rounds(
        {
            "given": [_payload(1024, {5: (40, 10)})],
            "dual": [_payload(256, {5: (40, 10)})],
        }
    )
    # Twice the rank is four times the work per trial, so a quarter of the trials.
    record = choose_side(probe, {"given": 30, "dual": 60}, cutoff_sec=0.0)
    assert asked == {"given": [1024], "dual": [256]}
    # The same reading after the same work: the side the call was given keeps the search.
    assert (record["side"], record["reason"]) == ("given", "projection")


def test_a_side_that_stops_inside_a_round_wins() -> None:
    probe, _asked = _rounds(
        {
            "given": [_payload(1024, {9: (30, 30)})],
            "dual": [_payload(700, {4: (500, 20)}, stop="saturated")],
        }
    )
    record = choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=0.0)
    assert (record["side"], record["reason"], record["rounds"]) == ("dual", "saturated", 1)


def test_a_side_that_stops_caps_the_other_at_the_same_work() -> None:
    # The code stops after 160 trials at rank 30; the dual, at rank 60, does four times the work per trial, so it
    # is asked for 40 trials, not the round's 256.
    probe, asked = _rounds(
        {
            "given": [_payload(160, {4: (900, 30)}, stop="saturated")],
            "dual": [_payload(40, {9: (12, 12)})],
        }
    )
    record = choose_side(probe, {"given": 30, "dual": 60}, cutoff_sec=0.0)
    assert asked == {"given": [1024], "dual": [40]}
    assert (record["side"], record["reason"], record["rounds"]) == ("given", "saturated", 1)
    assert record["readings"]["dual"]["trials"] == 40


def test_a_capped_side_still_wins_by_stopping_on_less_work() -> None:
    # The decision is the uncapped one: a dual that stops inside the cap on less work takes the search, and one
    # that stops on the same work leaves it with the code.
    probe, asked = _rounds(
        {
            "given": [_payload(400, {6: (900, 30)}, stop="saturated")],
            "dual": [_payload(120, {4: (500, 20)}, stop="saturated")],
        }
    )
    record = choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=0.0)
    assert asked == {"given": [1024], "dual": [400]}
    assert (record["side"], record["reason"]) == ("dual", "saturated")
    probe, _asked = _rounds(
        {
            "given": [_payload(400, {6: (900, 30)}, stop="saturated")],
            "dual": [_payload(400, {4: (500, 20)}, stop="saturated")],
        }
    )
    assert choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=0.0)["side"] == "given"


def test_a_cutoff_inside_a_round_leaves_the_last_whole_round_to_decide() -> None:
    probe, _asked = _rounds(
        {
            "given": [_payload(1024, {9: (220, 200)}), _payload(900, {9: (300, 250)}, stop="timeout")],
            "dual": [_payload(1024, {8: (205, 200)}), _payload(900, {8: (300, 250)}, stop="timeout")],
        }
    )
    record = choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=1000.0)
    # Neither side had a quarter of a hit per row after the first round; its projections still rank them.
    assert (record["side"], record["reason"], record["rounds"]) == ("given", "cutoff", 1)


def test_sides_that_were_never_read_keep_the_given_code() -> None:
    probe, _asked = _rounds({"given": [_payload(1024, {}, stop="timeout")], "dual": [_payload(1024, {})]})
    record = choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=1000.0)
    assert (record["side"], record["reason"], record["rounds"]) == ("given", "unread", 0)


@pytest.mark.parametrize("stop", ["memory-guard", "vector-cap", "no-active-weights", None])
def test_a_search_that_ends_at_a_stop_of_its_own_ends_the_rounds(stop: str | None) -> None:
    # A row cap or a memory guard ends every larger round at the same point: the rounds read what there is, once.
    probe, asked = _rounds(
        {
            "given": [_payload(700, {9: (40, 38)}, stop=stop)],
            "dual": [_payload(1024, {8: (30, 30)})],
        }
    )
    record = choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=0.0)
    assert asked == {"given": [1024], "dual": [1024]}
    assert (record["side"], record["reason"], record["rounds"]) == ("given", "ended", 1)
    assert record["readings"]["given"]["stop"] == stop
    # With nothing read on either side the given code keeps the search.
    probe, asked = _rounds({"given": [_payload(700, {}, stop=stop)], "dual": [_payload(1024, {8: (30, 30)})]})
    record = choose_side(probe, {"given": 40, "dual": 40}, cutoff_sec=0.0)
    assert asked == {"given": [1024], "dual": [1024]}
    assert (record["side"], record["reason"], record["rounds"]) == ("given", "unread", 1)


def _sparse_code(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """An indecomposable code spanned by weight-4 rows on a cycle of overlapping supports."""
    matrix = np.zeros((rows, cols), dtype=np.int8)
    for row in range(rows):
        # Two columns of its own and two shared with its neighbours keep the rows independent and the code whole.
        support = {2 * row, 2 * row + 1, (2 * row + 2) % cols, int(rng.integers(0, cols))}
        while len(support) < 4:
            support.add(int(rng.integers(0, cols)))
        matrix[row, sorted(support)] = 1
    return matrix


@pytest.fixture(scope="module")
def light_and_heavy() -> tuple[np.ndarray, np.ndarray]:
    """A [64,32] code spanned by its weight-4 words, and its dual, whose spanning classes are heavier."""
    rng = np.random.default_rng(64)
    while True:
        light = _sparse_code(rng, 32, 64)
        if gf2_rank(light) == 32:
            break
    heavy = np.asarray(gf2_kernel_basis(light, width=64), dtype=np.int8)
    return light, heavy


def _search(matrix: np.ndarray, **options: object) -> dict:
    return autkit.find_code_automorphisms(
        matrix, kind="classical", seed=SEED, threads=THREADS, decompose=False, **options
    )


def test_the_default_sampler_runs_on_the_same_side_from_either_presentation(light_and_heavy) -> None:
    light, heavy = light_and_heavy
    from_light = _search(light, engine_options={"certify": False})
    from_heavy = _search(heavy, engine_options={"certify": False})
    note_light = from_light["raw"]["dual_code_search"]
    note_heavy = from_heavy["raw"]["dual_code_search"]
    # The light code is searched whichever side the call names.
    assert (note_light["code"], note_light["applied"]) == ("code", False)
    assert (note_heavy["code"], note_heavy["applied"]) == ("dual", True)
    for note in (note_light, note_heavy):
        sampler = note["sampler"]
        assert sampler["side"] == note["code"]
        assert sampler["reason"] in ("projection", "saturated")
        assert set(sampler["readings"]) == {"code", "dual"}
    assert from_light["raw"]["weight_counts"] == from_heavy["raw"]["weight_counts"]
    assert from_light["automorphisms"]["order_int"] == from_heavy["automorphisms"]["order_int"]
    assert from_heavy["automorphisms"]["validated"] is True


def test_both_sides_give_the_same_group_and_an_explicit_method_keeps_its_side(light_and_heavy) -> None:
    light, heavy = light_and_heavy
    on_light = _search(light, low_weight_method="random-ge", engine_options={"certify": False})
    on_heavy = _search(heavy, low_weight_method="random-ge", engine_options={"certify": False})
    for result in (on_light, on_heavy):
        assert "dual_code_search" not in result["raw"]
        assert result["raw"]["low_weight_stop_reason"] == "saturated"
    # The light code spans at weight 4; the heavy one needs heavier classes to span.
    assert max(map(int, on_light["raw"]["weight_counts"])) < max(map(int, on_heavy["raw"]["weight_counts"]))
    assert on_light["automorphisms"]["order_int"] == on_heavy["automorphisms"]["order_int"]
    chosen = _search(heavy, engine_options={"certify": False})
    assert chosen["automorphisms"]["order_int"] == on_heavy["automorphisms"]["order_int"]


def test_the_choice_does_not_depend_on_the_thread_count(light_and_heavy) -> None:
    _light, heavy = light_and_heavy
    records = []
    for threads in (1, 3):
        result = autkit.find_code_automorphisms(
            heavy, kind="classical", seed=SEED, threads=threads, decompose=False, engine_options={"certify": False}
        )
        sampler = dict(result["raw"]["dual_code_search"]["sampler"])
        sampler.pop("probe_sec")
        records.append((sampler, result["raw"]["weight_counts"], result["automorphisms"]["order_int"]))
    assert records[0] == records[1]


def test_an_uncertified_attempt_leaves_the_chosen_dual_its_seeded_rerun(light_and_heavy, monkeypatch) -> None:
    from autkit import api

    _light, heavy = light_and_heavy
    # The attempt runs on the code as given (no BZ side probe) and one combination certifies nothing, so the sampler
    # runs; it moves to the light dual, where BZ runs again from the sampler's rows on what the attempt left.
    monkeypatch.setattr(api, "_dual_search_feed", lambda spec, *args, **kwargs: (spec, None))
    result = _search(heavy, engine_options={"bz_max_combinations": 1})
    raw = result["raw"]
    assert raw["bz_first"]["certified"] is False
    assert raw["dual_code_search"]["code"] == "dual"
    assert raw["dual_code_search"]["sampler"]["side"] == "dual"
    assert raw["bz_reuse"]["partial_certified_weight"] == 0
    assert raw["bz_reuse"]["seeded_rows"] == sum(raw["weight_counts"].values())
    assert raw["bz_reuse"]["seeded_max_combinations"] == 1


def test_each_component_of_a_direct_sum_chooses_its_side(light_and_heavy) -> None:
    _light, heavy = light_and_heavy
    # Two codes of different sizes side by side, each searched on its own: the heavy one moves to its light dual, the
    # light one stays, and each component's record says so.
    rng = np.random.default_rng(66)
    while True:
        other = _sparse_code(rng, 33, 66)
        if gf2_rank(other) == 33:
            break
    code = np.zeros((65, 130), dtype=np.int8)
    code[:32, :64] = heavy
    code[32:, 64:] = other
    result = autkit.find_code_automorphisms(
        code, kind="classical", seed=SEED, threads=THREADS, engine_options={"certify": False}
    )
    report = result["raw"]["direct_sum"]
    assert report["applied"] is True and report["route"] == "component-groups"
    sides = {entry["positions"]: entry["sampler_side"]["side"] for entry in report["isomorphism_classes"]}
    assert sides == {64: "dual", 66: "code"}
    for entry in report["isomorphism_classes"]:
        assert set(entry["sampler_side"]["readings"]) <= {"code", "dual"}
    whole = autkit.find_code_automorphisms(
        code,
        kind="classical",
        low_weight_method="random-ge",
        seed=SEED,
        threads=THREADS,
        engine_options={"certify": False},
    )
    assert result["automorphisms"]["order_int"] == whole["automorphisms"]["order_int"]
    assert result["automorphisms"]["validated"] is True


def test_a_probe_that_cannot_run_keeps_the_given_code(light_and_heavy, monkeypatch) -> None:
    from autkit.automorphism import search_pipeline

    _light, heavy = light_and_heavy

    def refuse(*_args: object, **_kwargs: object) -> dict:
        raise RuntimeError("random-GE search refused by memory preflight")

    monkeypatch.setattr(search_pipeline, "choose_side", refuse)
    result = _search(heavy, engine_options={"certify": False})
    sampler = result["raw"]["dual_code_search"]["sampler"]
    assert (sampler["side"], sampler["reason"], sampler["rounds"]) == ("code", "probe-failed", 0)
    assert "memory preflight" in sampler["error"]
    assert result["raw"]["low_weight_stop_reason"] == "saturated"


def test_a_self_dual_code_is_not_probed() -> None:
    hamming = np.array(
        [[1, 0, 0, 0, 0, 1, 1, 1], [0, 1, 0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 1, 0]],
        dtype=np.int8,
    )
    code = np.kron(np.eye(8, dtype=np.int8), hamming)
    result = _search(code, engine_options={"certify": False})
    sampler = result["raw"]["dual_code_search"]["sampler"]
    assert (sampler["side"], sampler["reason"], sampler["rounds"]) == ("code", "self-dual", 0)
    assert result["automorphisms"]["order_int"] == 1344**8 * math.factorial(8)


@pytest.mark.parametrize(
    "options",
    [
        {"low_weight_method": "random-ge"},
        {"trials": 5000},
        {"max_vectors": 100_000},
        {"low_weight_class_count": 1},
        {"completion_mode": "off"},
        {"store_out": True},
    ],
)
def test_an_explicit_setting_keeps_the_code_as_given(light_and_heavy, tmp_path, options: dict) -> None:
    _light, heavy = light_and_heavy
    if options.get("store_out"):
        options = {"store_out": str(tmp_path / "rows.cw.npz")}
    result = _search(heavy, engine_options={"certify": False}, **options)
    assert "sampler" not in (result["raw"].get("dual_code_search") or {})


def test_a_class_count_watches_the_classes_of_the_code_given(light_and_heavy) -> None:
    # A positive class count names the lightest classes of the code the call gives. The rule compares the sides at
    # their rank frontiers, which such a search does not watch, so it searches the code as a named method does.
    _light, heavy = light_and_heavy
    options = {"low_weight_class_count": 1, "engine_options": {"certify": False}}
    default = _search(heavy, **options)
    named = _search(heavy, low_weight_method="random-ge", **options)
    assert "dual_code_search" not in default["raw"]
    assert default["raw"]["weight_counts"] == named["raw"]["weight_counts"]
    assert default["raw"]["saturation_classes"] == named["raw"]["saturation_classes"]
    assert default["automorphisms"]["order_int"] == named["automorphisms"]["order_int"]
    # The one class watched is the lightest of the code given.
    assert list(default["raw"]["saturation_classes"]) == [min(default["raw"]["weight_counts"], key=int)]


def test_the_rule_is_off_outside_a_default_call() -> None:
    assert sampler_side.sampler_side_enabled() is False
    with sampler_side.sampler_side(True):
        assert sampler_side.sampler_side_enabled() is True
    assert sampler_side.sampler_side_enabled() is False
