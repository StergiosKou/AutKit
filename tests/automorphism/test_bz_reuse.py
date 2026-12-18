"""Reuse between the certification attempt and the samplers."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import autkit
from autkit._linalg.packing import PackedRows
from autkit.automorphism import certification_first
from autkit.automorphism.search_policy import SearchPolicy, search_policy
from autkit.low_weight.bz_low_weight import run_bz_low_weight


def _codewords(generator: np.ndarray) -> set[bytes]:
    rows = np.asarray(generator, dtype=np.int64)
    words = {
        np.asarray(bits @ rows % 2, dtype=np.int8).tobytes() for bits in itertools.product((0, 1), repeat=rows.shape[0])
    }
    return words


@pytest.mark.parametrize("seed", range(4))
def test_a_stopped_bz_run_keeps_whole_classes_below_its_bound(seed: int) -> None:
    # Sparse rows give light classes below the bound of a run stopped early.
    rng = np.random.default_rng(seed)
    generator = np.hstack([np.eye(12, dtype=np.int8), (rng.random((12, 28)) < 0.08).astype(np.int8)])
    payload, rows = run_bz_low_weight(generator, threads=1, max_combinations=200)
    assert payload["bz_certified"] is False
    with search_policy(SearchPolicy()):
        record = certification_first.remember_partial_classes(generator, payload, rows)
        weight, exact = certification_first.partial_classes(generator)
    assert record["certified_weight"] == weight
    words = _codewords(generator)
    expected = {w for w in words if 0 < np.frombuffer(w, dtype=np.int8).sum() <= weight}
    assert expected  # the stopped run has whole classes to keep
    assert {row.astype(np.int8).tobytes() for row in exact.dense()} == expected


def _first_attempt_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    real = certification_first.run_bz_feed

    def stopping(matrix: Any, **kwargs: Any) -> Any:
        kwargs["max_combinations"] = 1  # stop before completing the first layer
        return real(matrix, **kwargs)

    monkeypatch.setattr(certification_first, "run_bz_feed", stopping)


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_bz_seeded_with_the_sampler_rows_certifies_in_the_time_it_left(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    _first_attempt_stops(monkeypatch)
    generator = np.random.default_rng(7).integers(0, 2, (24, 60), dtype=np.int8)
    common: dict[str, Any] = dict(
        kind="classical",
        low_weight_method=method,
        low_weight_params={"saturationTarget": 0.01},
        threads=2,
        timeout_sec=60,
        low_weight_timeout_sec=20,
        engine_options={"count_certificate": False, "orbit_bz": False},
    )
    reused = autkit.find_code_automorphisms(generator, **common)
    record = reused["raw"]["bz_reuse"]
    assert record["seeded_certified"] is True and record["seeded_rows"] > 0
    assert reused["automorphisms"]["group_scope"] == "full-code-group"
    off = autkit.find_code_automorphisms(
        generator, **{**common, "engine_options": {**common["engine_options"], "bz_reuse": False}}
    )
    assert "bz_reuse" not in off["raw"]
    assert off["automorphisms"]["order"] == reused["automorphisms"]["order"]


@pytest.mark.parametrize("method", ["random-ge", "stern", "bz", "count"])
def test_required_completion_accepts_a_certificate(method: str) -> None:
    generator = np.random.default_rng(7).integers(0, 2, (21, 45), dtype=np.int8)
    result = autkit.find_code_automorphisms(
        generator, kind="classical", low_weight_method=method, completion_mode="required", threads=1, timeout_sec=60
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"


def test_a_certified_solve_returning_no_group_leaves_the_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import search_pipeline

    real = search_pipeline._bz_generated_payload
    calls: list[int] = []

    def timing_out(*args: Any, **kwargs: Any) -> dict:
        calls.append(1)
        if len(calls) == 1:
            return {"status": "timeout", "order": None, "generators": []}
        return real(*args, **kwargs)

    monkeypatch.setattr(search_pipeline, "_bz_generated_payload", timing_out)
    generator = np.random.default_rng(7).integers(0, 2, (24, 60), dtype=np.int8)
    result = autkit.find_code_automorphisms(
        generator, kind="classical", low_weight_method="random-ge", threads=1, timeout_sec=60, low_weight_timeout_sec=2
    )
    assert result["status"] == "ok" and result["automorphisms"]["order"] is not None
    assert "returned status 'timeout'" in result["raw"]["bz_first"]["certified_solve_error"]


def test_a_failing_seed_preparation_keeps_the_sampler_result(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import completion

    _first_attempt_stops(monkeypatch)

    def failing(*_args: Any, **_kwargs: Any) -> Any:
        raise MemoryError("no room for the membership mask")

    monkeypatch.setattr(completion, "_packed_membership_mask", failing)
    generator = np.random.default_rng(7).integers(0, 2, (24, 60), dtype=np.int8)
    result = autkit.find_code_automorphisms(
        generator,
        kind="classical",
        low_weight_params={"saturationTarget": 0.01},
        threads=2,
        timeout_sec=60,
        low_weight_timeout_sec=20,
        engine_options={"orbit_bz": False},
    )
    record = result["raw"]["bz_reuse"]
    assert "MemoryError" in record["seeded_error"]
    assert result["automorphisms"]["order"] is not None


def _without_timings(bound: object) -> object:
    return {k: v for k, v in bound.items() if not k.endswith("_sec")} if isinstance(bound, dict) else bound


@pytest.mark.parametrize("seeded_bz", [True, False], ids=["seeded-bz", "merge-only"])
def test_rows_joined_after_the_sampler_leave_its_bound_unchanged(
    monkeypatch: pytest.MonkeyPatch, seeded_bz: bool
) -> None:
    # BZ's partial classes, plus codewords no trial produced, join the sampler's rows; the rigorous bound counts
    # trials only, so the same trials report the same bound with and without them.
    from autkit.automorphism import search_pipeline

    _first_attempt_stops(monkeypatch)
    if not seeded_bz:
        monkeypatch.setattr(search_pipeline, "_REUSE_MIN_SEC", 1e9)
    generator = np.random.default_rng(4).integers(0, 2, (30, 70), dtype=np.int8)
    _payload, classes = run_bz_low_weight(generator, threads=1)
    extra = np.random.default_rng(5).integers(0, 2, (40, 30)) @ generator.astype(np.int64) % 2
    injected = PackedRows.concat([classes, PackedRows.from_dense(extra.astype(np.uint8))], 70)
    monkeypatch.setattr(
        certification_first, "partial_classes", lambda _m: (int(classes.hamming_weights().max()), injected)
    )
    common: dict[str, Any] = dict(
        kind="classical",
        low_weight_method="stern",
        # The bound stop alone ends the run, as on the rigorous sampler's own tests.
        low_weight_params={"rigorousSampler": "ge", "boundTarget": 0.05, "boundStop": True, "saturationTarget": 0.0},
        threads=1,
        seed=3,
        timeout_sec=60,
        low_weight_timeout_sec=20,
    )
    plain = autkit.find_code_automorphisms(
        generator, **common, engine_options={"bz_reuse": False, "orbit_closure": False, "orbit_bz": False}
    )
    seeded = autkit.find_code_automorphisms(generator, **common, engine_options={"orbit_bz": False})
    record = seeded["raw"]["bz_reuse"]
    assert record["partial_rows_added"] > 0
    assert ("seeded_certified" in record) is seeded_bz
    bound = plain["raw"]["sampler_bound"]
    assert bound["valid"] is True and bound["credited_trials"] > 0
    assert _without_timings(seeded["raw"]["sampler_bound"]) == _without_timings(bound)


def test_a_feed_that_lost_a_counted_class_voids_the_bound() -> None:
    from autkit.automorphism.search_pipeline import _recheck_sampler_bound

    rows = PackedRows.from_dense(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 1, 1, 1]], dtype=np.uint8))
    bound = {"valid": True, "frontier_weight": 2, "miss_probability_bound": 0.01, "target_reached": True}
    kept: dict[str, object] = {"sampler_bound": dict(bound)}
    _recheck_sampler_bound(kept, {2: 2}, rows, tb=1)
    assert kept["sampler_bound"] == bound
    lost: dict[str, object] = {"sampler_bound": dict(bound)}
    _recheck_sampler_bound(lost, {2: 3}, rows, tb=1)
    assert lost["sampler_bound"]["valid"] is False
    assert lost["sampler_bound"]["invalid_reason"] == "feed-retention"
    assert lost["sampler_bound"]["miss_probability_bound"] == 1.0


def test_a_failing_plain_bz_attempt_leaves_the_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_args: Any, **_kwargs: Any) -> Any:
        raise MemoryError("std::bad_alloc")

    monkeypatch.setattr(certification_first, "run_bz_feed", failing)
    generator = np.random.default_rng(4).integers(0, 2, (30, 70), dtype=np.int8)
    result = autkit.find_code_automorphisms(generator, kind="classical", threads=2, timeout_sec=60)
    attempt = result["raw"]["bz_first"]
    assert attempt["certified"] is False and "MemoryError" in attempt["error"]
    assert result["automorphisms"]["order"] is not None


def test_withheld_or_untargeted_rows_are_not_kept_as_whole_classes() -> None:
    rows = PackedRows.from_dense(np.array([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.uint8))
    matrix = np.eye(4, dtype=np.int8)
    with search_policy(SearchPolicy()):
        base = {"bz_certificate": {"certified_weight": 4}, "bz_target_weight": 3}
        assert certification_first.remember_partial_classes(matrix, base, rows)["certified_weight"] == 3
        withheld = {**base, "bz_rows_withheld": True}
        record = certification_first.remember_partial_classes(matrix, withheld, rows)
        assert record["certified_weight"] == 0 and record["rows"] == 0


def test_the_seeded_rerun_gets_what_the_attempt_left_of_its_cap() -> None:
    cap = 20000
    result = autkit.find_code_automorphisms(
        np.random.default_rng(8).integers(0, 2, (30, 64), dtype=np.int8),
        kind="classical",
        threads=1,
        engine_options={"bz_max_combinations": cap},
    )
    raw = result["raw"]
    spent = int(raw["bz_first"]["combinations"])
    record = raw["bz_reuse"]
    assert 0 < spent < cap
    assert record["seeded_max_combinations"] == cap - spent
    assert int(record["seeded_combinations"]) <= cap - spent


def test_projected_over_budget_first_attempt_still_reruns_when_leftover_time_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = certification_first.run_bz_feed
    forced_projection = 723580

    def forced_short_projection(matrix: Any, **kwargs: Any) -> Any:
        # Simulate a projection at the true rank frontier. A tiny time limit
        # can interrupt BZ before it even has a target, or after it lowers it.
        payload, rows = real(matrix, **{**kwargs, "max_combinations": 1})
        assert not payload["bz_certified"]
        payload = dict(
            payload,
            low_weight_stop_reason="projected-over-budget",
            bz_projected_combinations=forced_projection,
            bz_target_weight=frontier,
        )
        return payload, rows

    monkeypatch.setattr(certification_first, "run_bz_feed", forced_short_projection)
    generator = np.random.default_rng(7).integers(0, 2, (24, 60), dtype=np.int8)
    reference, _ = run_bz_low_weight(generator, threads=1)
    assert reference["bz_certified"]
    frontier = reference["bz_target_weight"]
    common: dict[str, Any] = dict(
        kind="classical",
        low_weight_params={"saturationTarget": 0.01},
        threads=2,
        timeout_sec=60,
        low_weight_timeout_sec=20,
        engine_options={"count_certificate": False, "orbit_bz": False},
    )
    result = autkit.find_code_automorphisms(generator, **common)
    assert result["raw"]["bz_reuse"]["seeded_certified"] is True
    assert result["automorphisms"]["group_scope"] == "full-code-group"

    forced_projection = 10**15
    skipped = autkit.find_code_automorphisms(generator, **common)
    assert skipped["raw"]["bz_reuse"]["seeded_skipped"] == "frontier-unchanged"
