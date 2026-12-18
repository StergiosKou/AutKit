"""Random-GE low-weight search: fixed schedules, the opt-in CC walk, and completion."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _code_fixtures import _split_symp, _tripled, corpus, hamming_parity, repo_code
from _low_weight_invariant_fixtures import rows_are_in_original_rowspace
from _native_harness import compile_cpp, run_native
from _test_paths import ROOT

from autkit import find_low_weight_codewords
from autkit._linalg.gf2_factor import GF2RowSpace
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import search_options
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.automorphism.completion import InvariantFinalizer
from autkit.automorphism.generation_pipeline import _generate_low_weight_codewords_impl
from autkit.bindings import _runtime as binding_runtime
from autkit.low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK
from autkit.low_weight.exceptions import CompletionNotEstablishedError
from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight
from autkit.runtime.matrix_runtime_io import read_matrix_binary_blob_packed, read_native_matrix, write_native_matrix

AUTOMORPHISMS_BIN = Path(binding_runtime.resolve_cmd_path("automorphisms"))
requires_cli = pytest.mark.skipif(not AUTOMORPHISMS_BIN.is_file(), reason="native CLI not built")


def _rank(rows: np.ndarray) -> int:
    return len(GF2RowSpace(np.asarray(rows, dtype=np.uint8) & 1).basis)


def _row_key_set(rows: np.ndarray) -> frozenset[bytes]:
    return frozenset(row.tobytes() for row in np.packbits(np.asarray(rows, dtype=np.uint8) & 1, axis=1))


def _weight_counts(rows: np.ndarray) -> dict[str, int]:
    unique = np.unique(np.asarray(rows, dtype=np.uint8) & 1, axis=0)
    weights, counts = np.unique(unique.sum(axis=1), return_counts=True)
    return {str(int(w)): int(c) for w, c in zip(weights, counts, strict=True) if w > 0}


def _hamming_qpcm() -> np.ndarray:
    """Tripled [15,11,3] Hamming-code checks as X checks: a structured tb=3 instance."""
    return _tripled(_split_symp(hamming_parity(4), np.zeros((0, 15), dtype=np.int8)))


def _disjoint_block_code(blocks: int, block_weight: int) -> np.ndarray:
    """Rank-``blocks`` code of disjoint weight-``block_weight`` blocks."""
    rows = np.zeros((blocks, blocks * block_weight), dtype=np.int8)
    for index in range(blocks):
        rows[index, index * block_weight : (index + 1) * block_weight] = 1
    return rows


# ---------------------------------------------------------------------------
# Fixed-schedule outputs of the full-RREF lane.


@pytest.mark.parametrize(
    ("generator", "schedule", "options", "counts", "rank_classes", "span", "expected_rows"),
    [
        pytest.param(
            [[0, 1, 1, 1, 0], [1, 1, 0, 0, 0], [0, 1, 1, 1, 0]],
            "0 1 2 3 4\n",
            {"trials": 1, "stab_target": 1, "low_weight_class_count": 1, "seed": 1},
            {"2": 1, "3": 2},
            [2, 3],
            2,
            {(1, 1, 0, 0, 0), (1, 0, 1, 1, 0), (0, 1, 1, 1, 0)},
            id="supplied-rows-seeded-before-rref",
        ),
        pytest.param(
            [[0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 0, 1, 1]],
            "2 4 0 1 3\n3 4 2 1 0\n",
            {"trials": 2, "stab_target": 100, "low_weight_class_count": 1, "adaptive": True},
            {"2": 2, "3": 3},
            [2, 3],
            3,
            {(1, 0, 0, 0, 1), (1, 0, 1, 0, 0), (1, 1, 0, 1, 0), (0, 1, 1, 1, 0), (0, 1, 0, 1, 1)},
            id="late-batch-minimum-searchable",
        ),
        pytest.param(
            [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [0, 0, 0, 1, 1]],
            "2 1 4 3 0\n",
            {"trials": 1, "stab_target": 100, "low_weight_class_count": 2, "adaptive": False},
            {"1": 2, "2": 1, "3": 1},
            [1, 3],
            3,
            {(0, 0, 0, 0, 1), (0, 0, 0, 1, 0), (0, 0, 0, 1, 1), (1, 1, 1, 0, 0)},
            id="adaptive-off-explosive-minimum",
        ),
    ],
)
def test_random_ge_fixed_schedules(
    tmp_path, generator, schedule, options, counts, rank_classes, span, expected_rows
) -> None:
    """Dependent supplied rows, late minima and explosive minima must all survive retention."""
    path = tmp_path / "schedule.txt"
    path.write_text(schedule)
    options = dict(options)
    engine_options: dict[str, Any] = {"perm_schedule_path": str(path)}
    if "adaptive" in options:
        engine_options["adaptive_weight_trials"] = options.pop("adaptive")
    payload, rows = _generate_low_weight_codewords_impl(
        np.asarray(generator, dtype=np.int8),
        low_weight_method="random-ge",
        stab_trials=1,
        threads=1,
        max_exhaustive_rows=0,
        max_vectors=0,
        engine_options=engine_options,
        **options,
    )
    assert payload["weight_counts"] == counts
    assert payload["rank_supporting_weight_classes"] == rank_classes
    assert payload["rank_support_span_rank"] == span
    assert {tuple(row) for row in rows.tolist()} == expected_rows


def test_random_ge_zero_stability_target_runs_trial_budget(tmp_path) -> None:
    schedule = tmp_path / "identity_budget_schedule.txt"
    schedule.write_text("0 1 2\n" * 7)
    payload, _rows = _generate_low_weight_codewords_impl(
        np.eye(3, dtype=np.int8),
        low_weight_method="random-ge",
        trials=7,
        stab_trials=2,
        stab_target=0,
        low_weight_class_count=1,
        max_exhaustive_rows=0,
        max_vectors=0,
        threads=1,
        engine_options={"perm_schedule_path": str(schedule)},
    )
    assert payload["low_weight_stability_enabled"] is False
    assert payload["low_weight_trials_done"] == 7
    assert payload["low_weight_stop_reason"] == "trial-budget"


def test_random_ge_fixed_duration_counts_seed_rows_with_symplectic_weight() -> None:
    generator = np.asarray([[1, 1, 0, 0]], dtype=np.int8)
    payload, rows = find_low_weight_codewords(
        generator,
        low_weight_method="random-ge",
        trials=None,
        stab_target=0,
        low_weight_class_count=1,
        max_exhaustive_rows=0,
        max_vectors=0,
        tb=2,
        threads=1,
        completion_mode="off",
        low_weight_timeout_sec=0.1,  # the fixed duration: long enough for trials to finish under load
        engine_options={"fixed_duration": True},
    )

    assert payload["low_weight_stop_reason"] == "timeout"
    assert payload["occurrence_weight_counts"].get("1", 0) == 0
    assert payload["occurrence_weight_counts"]["2"] > 0
    assert payload["weight_counts"] == {"2": 1}
    assert np.all(np.count_nonzero(rows[:, :2] | rows[:, 2:], axis=1) == 2)


def _ge_merge_run(
    generator: np.ndarray, merge: str, *, tb: int = 1, threads: int = 1, **overrides: Any
) -> tuple[dict[str, Any], np.ndarray]:
    kwargs: dict[str, Any] = {
        "low_weight_method": "random-ge",
        "trials": 600,
        "stab_target": 0,
        "low_weight_class_count": 3,
        "max_exhaustive_rows": 0,
        "max_vectors": 0,
        "tb": tb,
        "seed": 11,
        "threads": threads,
        "completion_mode": "off",
        "low_weight_timeout_sec": 0,
        "engine_options": {"fixed_duration": True, "ge_merge": merge},
    }
    kwargs.update(overrides)
    return find_low_weight_codewords(generator, **kwargs)


def _random_generator(rows: int, cols: int) -> np.ndarray:
    return np.random.default_rng(20261101).integers(0, 2, size=(rows, cols), dtype=np.int8)


@pytest.mark.parametrize(("tb", "class_count"), [(1, 3), (1, 1), (2, 3)])
def test_ge_merge_end_matches_the_batch_replay_under_a_trial_budget(
    monkeypatch: pytest.MonkeyPatch, tb: int, class_count: int
) -> None:
    # Trial content depends only on (seed, trial index), so both lanes see the
    # same rows: their retained classes and the histogram up to them agree.
    # The batch replay caps tb=1 weights above its active classes, so only the
    # merge-end histogram is exact beyond them. Only the batch lane runs the
    # pair pass, whose rows the worker-local lane never offers: it stays off.
    monkeypatch.setenv("AUTKIT_RANDOM_GE_PAIR_SCAN", "0")
    generator = _random_generator(20, 72)
    batch, batch_rows = _ge_merge_run(generator, "batch", tb=tb, threads=4, low_weight_class_count=class_count)
    end, end_rows = _ge_merge_run(generator, "end", tb=tb, threads=4, low_weight_class_count=class_count)

    assert "merge-end" in end["method"] and "merge-end" not in batch["method"]
    assert end["low_weight_trials_done"] == batch["low_weight_trials_done"] == 600
    assert end["low_weight_stop_reason"] == batch["low_weight_stop_reason"] == "trial-budget"
    lowest = sorted(int(w) for w in batch["weight_counts"])[:class_count]
    exact = [str(w) for w in range(0, lowest[-1] + 1)]
    assert {w: end["occurrence_weight_counts"].get(w, 0) for w in exact} == {
        w: batch["occurrence_weight_counts"].get(w, 0) for w in exact
    }
    for weight in lowest:
        assert end["weight_counts"][str(weight)] == batch["weight_counts"][str(weight)]
    metric = (
        (lambda r: np.count_nonzero(r[:, : r.shape[1] // 2] | r[:, r.shape[1] // 2 :], axis=1))
        if tb == 2
        else (lambda r: r.sum(axis=1))
    )
    for weight in lowest:
        assert _row_key_set(end_rows[metric(end_rows) == weight]) == _row_key_set(
            batch_rows[metric(batch_rows) == weight]
        )
    assert rows_are_in_original_rowspace(generator, end_rows)


def test_ge_merge_end_is_thread_count_invariant_under_a_trial_budget() -> None:
    generator = _random_generator(24, 80)
    runs = [_ge_merge_run(generator, "end", threads=threads) for threads in (1, 3, 8)]
    reference_payload, reference_rows = runs[0]
    for payload, rows in runs[1:]:
        assert payload["occurrence_weight_counts"] == reference_payload["occurrence_weight_counts"]
        assert payload["weight_counts"] == reference_payload["weight_counts"]
        assert _row_key_set(rows) == _row_key_set(reference_rows)


def test_ge_merge_end_stops_at_the_deadline_and_counts_whole_trials() -> None:
    generator = _random_generator(24, 80)
    payload, _rows = _ge_merge_run(generator, "end", threads=4, trials=None, low_weight_timeout_sec=0.3)

    assert "merge-end" in payload["method"]
    assert payload["low_weight_stop_reason"] == "timeout"
    assert 0.27 <= payload["native_search_sec"] < 0.6
    rank = _rank(generator)
    # Every counted trial streamed `rank` rows; seeded rows are not sampling hits.
    assert int(payload["occurrence_weight_counts"]["0"]) == rank * payload["low_weight_trials_done"]


def test_ge_merge_end_requires_fixed_duration() -> None:
    with pytest.raises(ValueError, match="fixed_duration"):
        _ge_merge_run(_random_generator(12, 40), "end", trials=50, engine_options={"ge_merge": "end"})


@pytest.mark.parametrize(
    ("engine_options", "merge_end"),
    [
        ({"fixed_duration": True}, True),
        ({"fixed_duration": True, "ge_merge": "batch"}, False),
        ({}, False),
        ({"ge_merge": "batch"}, False),
    ],
)
def test_ge_merge_defaults_to_the_worker_local_lane_exactly_under_fixed_duration(
    engine_options: dict[str, Any], merge_end: bool
) -> None:
    payload, _rows = _ge_merge_run(_random_generator(12, 40), "end", trials=50, engine_options=engine_options)
    assert ("merge-end" in payload["method"]) is merge_end


def test_ge_merge_end_runs_each_worker_s_own_cc_walk() -> None:
    generator = _random_generator(24, 80)
    payload, rows = _ge_merge_run(generator, "end", threads=4, trials=3000, low_weight_params={"geUpdate": "cc1"})

    assert "cc1" in payload["method"] and "merge-end" in payload["method"]
    assert payload["low_weight_trials_done"] == 3000
    assert payload["low_weight_stop_reason"] == "trial-budget"
    # A walk step re-harvests only its changed rows; each walk's first step
    # and every re-initialization harvest all `rank` rows.
    harvested = int(payload["occurrence_weight_counts"]["0"])
    assert 3000 <= harvested <= _rank(generator) * 3000
    assert rows.shape[0] > 0
    assert rows_are_in_original_rowspace(generator, rows)


def test_ge_merge_end_honours_the_memory_guard() -> None:
    generator = _random_generator(24, 80)
    payload, rows = _ge_merge_run(
        generator,
        "end",
        threads=4,
        low_weight_class_count=0,
        trials=2000,
        engine_options={"fixed_duration": True, "ge_merge": "end", "memory_guard_rows": 64},
    )
    assert "merge-end" in payload["method"]
    assert payload["low_weight_trials_done"] > 0
    assert rows.shape[0] > 0
    assert rows_are_in_original_rowspace(generator, rows)
    # Each worker's store has its own guard; the merge reports what the workers' guards dropped.
    assert payload["low_weight_memory_guard_evicted_rows"] > 0
    assert payload["low_weight_memory_guard_reject_weight"] > 0


def test_ge_merge_end_reports_no_evictions_under_a_large_guard() -> None:
    payload, _ = _ge_merge_run(
        _random_generator(24, 80),
        "end",
        threads=4,
        low_weight_class_count=0,
        trials=2000,
        engine_options={"fixed_duration": True, "ge_merge": "end", "memory_guard_rows": 1_000_000},
    )
    assert payload["low_weight_memory_guard_evicted_rows"] == 0
    assert payload["low_weight_memory_guard_reject_weight"] == 0


@pytest.mark.parametrize("guard", [24, 40, 64])
def test_ge_merge_end_memory_guard_keeps_only_whole_classes_on_any_thread_count(guard: int) -> None:
    # Each worker's guard drops its heaviest classes. The merge keeps only the
    # classes below the lightest weight any guard refused, so every returned
    # class equals the unguarded run's class at that weight, and the guard's
    # action is reported.
    generator = _random_generator(24, 80)
    common = {"low_weight_class_count": 3, "trials": 2000}
    _free, free_rows = _ge_merge_run(generator, "end", threads=1, **common)
    free_weights = free_rows.sum(axis=1)
    for threads in (1, 4, 8):
        payload, rows = _ge_merge_run(
            generator,
            "end",
            threads=threads,
            engine_options={"fixed_duration": True, "ge_merge": "end", "memory_guard_rows": guard},
            **common,
        )
        weights = rows.sum(axis=1)
        assert rows_are_in_original_rowspace(generator, rows)
        reject = int(payload["low_weight_memory_guard_reject_weight"])
        if reject > 0:
            assert int(payload["low_weight_memory_guard_evicted_rows"]) > 0
            assert np.all(weights < reject)
        if payload["low_weight_stop_reason"] == "vector-cap":
            # The lightest class alone filled a worker's share and stopped the search early.
            continue
        assert payload["low_weight_trials_done"] == 2000
        for weight in np.unique(weights):
            assert _row_key_set(rows[weights == weight]) == _row_key_set(free_rows[free_weights == weight])


@pytest.mark.parametrize(
    "overrides",
    [
        {"low_weight_params": {"geUpdate": "cc1"}, "trials": 3000},
        {"low_weight_class_count": 0, "engine_options": {"fixed_duration": True, "memory_guard_rows": 64}},
        # The lightest class fills a worker's share: that worker stops on its own.
        {
            "low_weight_class_count": 0,
            "trials": 2000,
            "engine_options": {"fixed_duration": True, "memory_guard_rows": 24},
        },
    ],
    ids=["cc1", "memory-guard", "capacity-stop"],
)
def test_ge_merge_end_repeats_exactly_at_a_fixed_thread_count(overrides: dict[str, Any]) -> None:
    # Chunk c of trials always runs on worker c mod workers, so each worker's
    # walk and guard see the same trials on every run.
    generator = _random_generator(24, 80)
    for threads in (2, 4):
        runs = [_ge_merge_run(generator, "end", threads=threads, **overrides) for _ in range(3)]
        for payload, rows in runs[1:]:
            assert payload["weight_counts"] == runs[0][0]["weight_counts"]
            assert payload["occurrence_weight_counts"] == runs[0][0]["occurrence_weight_counts"]
            assert _row_key_set(rows) == _row_key_set(runs[0][1])


def test_ge_merge_end_counts_walk_steps_that_change_no_row() -> None:
    payload, _rows = _ge_merge_run(
        np.array([[1, 1]], dtype=np.int8), "end", trials=100, low_weight_params={"geUpdate": "cc1"}
    )
    assert payload["low_weight_trials_done"] == 100
    assert payload["low_weight_stop_reason"] == "trial-budget"


@pytest.mark.parametrize("tb", [1, 2])
def test_batch_occurrence_histogram_is_thread_count_invariant(tb: int) -> None:
    # The batch lane counts a weight only while every path weighs it exactly.
    generator = _random_generator(20, 72)
    runs = [_ge_merge_run(generator, "batch", tb=tb, threads=threads) for threads in (1, 4)]
    assert runs[0][0]["occurrence_weight_counts"] == runs[1][0]["occurrence_weight_counts"]
    counts = runs[0][0]["occurrence_weight_counts"]
    exact_to = int(runs[0][0]["occurrence_weight_counts_exact_to"])
    # [0] counts every produced row; entries above the published bound are partial. [X|Z] rows are searched as their
    # tripled lift, whose rows are weighed exactly, so every entry is complete there.
    if tb == 1:
        assert 0 < exact_to < generator.shape[1]
        assert int(counts["0"]) >= sum(int(v) for w, v in counts.items() if w != "0")
    else:
        assert exact_to == generator.shape[1]
        assert int(counts["0"]) == sum(int(v) for w, v in counts.items() if w != "0")


def test_batch_occurrence_histogram_is_complete_for_tripled_rows() -> None:
    # Tripled rows are weighed exactly, so every entry is complete.
    generator = _random_generator(12, 30)
    tripled = np.hstack([generator, generator[:, :15] ^ generator[:, 15:]])
    payload, _rows = _ge_merge_run(tripled, "batch", tb=3, threads=2)
    counts = payload["occurrence_weight_counts"]
    assert int(payload["occurrence_weight_counts_exact_to"]) == tripled.shape[1]
    assert int(counts["0"]) == sum(int(v) for w, v in counts.items() if w != "0")


def test_unknown_ge_merge_mode_fails() -> None:
    with pytest.raises(ValueError, match="ge_merge"):
        _ge_merge_run(_random_generator(8, 24), "sometimes")


def test_random_ge_bitslice_fused_pivot_sweep_is_byte_identical(tmp_path) -> None:
    rng = np.random.default_rng(20260721)
    generator = rng.integers(0, 2, size=(18, 96), dtype=np.int8)
    schedule = tmp_path / "bitslice_fused_schedule.txt"
    schedule.write_text("".join(" ".join(map(str, rng.permutation(96))) + "\n" for _ in range(12)))
    kwargs = {
        "low_weight_method": "random-ge",
        "trials": 12,
        "stab_trials": 3,
        "stab_target": 0,
        "low_weight_class_count": 3,
        "max_exhaustive_rows": 0,
        "max_vectors": 0,
        "threads": 1,
    }
    options = {"bitslice_min_cols": 1, "perm_schedule_path": str(schedule)}
    scalar_payload, scalar_rows = _generate_low_weight_codewords_impl(
        generator, **kwargs, engine_options={**options, "bitslice64": False}
    )
    bitslice_payload, bitslice_rows = _generate_low_weight_codewords_impl(
        generator, **kwargs, engine_options={**options, "bitslice64": True}
    )
    assert scalar_rows.tobytes() == bitslice_rows.tobytes()
    assert scalar_payload["weight_counts"] == bitslice_payload["weight_counts"]


# ---------------------------------------------------------------------------
# Canteaut-Chabaud walk (opt-in).

METHODS = ("random-ge", "stern")


def _ge_params(selector: object, **extra: Any) -> dict[str, Any]:
    params: dict[str, Any] = dict(extra)
    if selector is not None:
        params["geUpdate"] = selector
    return {"low_weight_params": params or None}


def _cc_selected(payload: dict, method: str) -> bool:
    if method == "random-ge":
        return "-cc1" in str(payload["method"])
    return bool(payload["stern_cc_walk_used"])


def _run_qpcm(method: str, selector: str | None, *, class_count: int) -> tuple[dict, np.ndarray]:
    extra: dict[str, object] = {}
    return find_low_weight_codewords(
        _hamming_qpcm(),
        low_weight_method=method,
        trials=4000 if method == "random-ge" else 2000,
        stab_trials=40,
        stab_target=64,
        tb=3,
        threads=1,
        seed=11,
        low_weight_class_count=class_count,
        max_vectors=0,
        max_exhaustive_rows=0,
        **_ge_params(selector, **extra),
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("class_count", [1, 0])
def test_cc1_retains_identical_row_sets(method: str, class_count: int) -> None:
    """The walk must retain exactly the full-RREF lane's complete classes."""
    payload_full, v_full = _run_qpcm(method, "uniform", class_count=class_count)
    payload_cc, v_cc = _run_qpcm(method, "cc1", class_count=class_count)
    assert not _cc_selected(payload_full, method)
    assert _cc_selected(payload_cc, method)
    assert payload_full["weight_counts"] == payload_cc["weight_counts"]
    assert _row_key_set(v_full) == _row_key_set(v_cc)


def _run_public_api(method: str, selector: object) -> tuple[dict, np.ndarray]:
    return find_low_weight_codewords(
        np.eye(3, dtype=np.int8),
        low_weight_method=method,
        trials=1,
        stab_trials=1,
        stab_target=0,
        threads=1,
        low_weight_class_count=1,
        max_exhaustive_rows=0,
        **_ge_params(selector, **({"autkitCompleteRank": 0} if method == "stern" else {})),
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("selector", "expected_cc"), [(None, False), ("uniform", False), ("cc1", True)])
def test_ge_update_selects_the_walk_only_when_requested(method: str, selector: str | None, expected_cc: bool) -> None:
    payload, rows = _run_public_api(method, selector)
    assert rows.shape == (3, 3)
    assert _cc_selected(payload, method) is expected_cc


@pytest.mark.parametrize("cc_walk", [False, True])
def test_helper_cc_walk_switch_matches_the_public_selector(tmp_path, cc_walk: bool) -> None:
    method, helper = "random-ge", AUTOMORPHISMS_BIN
    if not helper.is_file():
        pytest.skip(f"{helper.name} is not built")
    matrix, output = tmp_path / "matrix.txt", tmp_path / "vectors.txt"
    matrix.write_text("3 3\n1 0 0\n0 1 0\n0 0 1\n")
    args = [helper, "--matrix", matrix, "--dump-vectors", output, "--backend", "none", "--lw-mode", "random-ge"]
    args += ["--max-exhaustive-rows", "0", "--trials", "1", "--stab-target", "0", "--threads", "1"]
    if cc_walk:
        args.append("--cc-walk")
    proc = subprocess.run([str(a) for a in args], check=False, capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert output.exists()
    api_payload, _ = _run_public_api(method, "cc1" if cc_walk else "uniform")
    assert _cc_selected(json.loads(proc.stdout), method) is cc_walk is _cc_selected(api_payload, method)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("selector", ["ccI", "cc", "full", "", 1])
def test_unknown_ge_update_selector_fails(method: str, selector: object) -> None:
    """Only ``uniform`` and ``cc1`` are accepted; nothing is silently mapped."""
    with pytest.raises(ValueError, match=r"unknown geUpdate .*; choose one of: uniform, cc1"):
        _run_public_api(method, selector)


def test_cc_walk_reports_unconfirmed_hard_cap_as_trial_budget() -> None:
    """A walk stopped by the trial cap before independent confirmation is not a stability stop.

    (Stern: see ``test_lowered_confirmation_budget_accepts_the_stop_sooner``.)
    """
    payload, _rows = find_low_weight_codewords(
        np.eye(3, dtype=np.int8),
        low_weight_method="random-ge",
        low_weight_params={"geUpdate": "cc1"},
        trials=1,
        stab_trials=1,
        stab_target=1,
        threads=1,
        max_exhaustive_rows=0,
        max_vectors=0,
    )
    assert payload["low_weight_stable_batches"] == 1
    assert payload["low_weight_stop_reason"] == "trial-budget"


@pytest.mark.parametrize(
    ("trials", "expected_done", "expected_batches", "expected_stable", "expected_stop"),
    [
        (8, 8, 2, 2, "trial-budget"),
        (11, 11, 3, 2, "trial-budget"),
        (12, 12, 3, 3, "stability-target"),
        (20, 12, 3, 3, "stability-target"),
    ],
)
def test_random_ge_cc_requires_a_complete_independent_confirmation_window(
    trials: int, expected_done: int, expected_batches: int, expected_stable: int, expected_stop: str
) -> None:
    payload, rows = find_low_weight_codewords(
        np.eye(3, dtype=np.int8),
        low_weight_method="random-ge",
        low_weight_params={"geUpdate": "cc1"},
        trials=trials,
        stab_trials=4,
        stab_target=2,
        threads=1,
        max_exhaustive_rows=0,
        max_vectors=0,
        engine_options={"adaptive_weight_trials": True},
    )
    assert payload["low_weight_trials_done"] == expected_done
    assert payload["low_weight_batches_done"] == expected_batches
    assert payload["low_weight_stable_batches"] == expected_stable
    assert payload["low_weight_stop_reason"] == expected_stop
    assert rows.shape[1] == 3


def test_cc1_rejects_fixed_permutation_schedules(tmp_path) -> None:
    """A fixed schedule pins the information sets; the walk would break that contract."""
    qpcm = _hamming_qpcm()
    schedule = tmp_path / "perm_schedule.txt"
    rng = np.random.default_rng(3)
    schedule.write_text("".join(" ".join(map(str, rng.permutation(qpcm.shape[1]))) + "\n" for _ in range(4)))
    with pytest.raises(RuntimeError, match="cannot be combined with --perm-schedule"):
        _generate_low_weight_codewords_impl(
            qpcm,
            low_weight_method="random-ge",
            random_ge_params={"geUpdate": "cc1"},
            trials=1,
            stab_trials=1,
            stab_target=0,
            tb=3,
            threads=1,
            seed=11,
            low_weight_class_count=1,
            max_exhaustive_rows=0,
            max_vectors=0,
            engine_options={"perm_schedule_path": str(schedule)},
        )


# Confirmation budget of the opt-in Stern walk.  Rank 12 over 40 columns: the
# walk reaches correlated stability well inside the trial cap, so the
# confirmation phase decides where these runs stop.
GENERATOR = (np.random.default_rng(11).random((12, 40)) < 0.4).astype(np.int8)
_STABILITY = {"p1": 1, "p2": 1, "window": 6}
_STAB_TRIALS, _STAB_TARGET = 2, 8
_DECISION_KEYS = (
    "low_weight_stop_reason",
    "low_weight_trials_done",
    "low_weight_stable_batches",
    "low_weight_batches_done",
    "stern_cc_confirmation_passed",
    "stern_cc_confirmation_batches",
    "stern_cc_confirmation_target",
    "stern_cc_walk_evaluations",
    "stern_cc_confirmation_rrefs",
)


def _cc1_run(params: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    return run_stern_low_weight(
        GENERATOR,
        params={**_STABILITY, "geUpdate": "cc1", **params},
        stab_trials=_STAB_TRIALS,
        stab_target=_STAB_TARGET,
        trials=2000,
        seed=5,
        threads=1,
        tb=1,
        low_weight_class_count=1,
    )


def test_unset_confirmation_budget_reproduces_the_inherited_stopping_decision() -> None:
    """Omitting the control, requesting the inherited value, or more, all decide the same stop."""
    baseline, baseline_rows = _cc1_run({})
    explicit, explicit_rows = _cc1_run({"ccConfirmationBatches": _STAB_TARGET})
    over, over_rows = _cc1_run({"ccConfirmationBatches": 4 * _STAB_TARGET})
    decision = {key: baseline[key] for key in _DECISION_KEYS}
    assert decision == {key: explicit[key] for key in _DECISION_KEYS} == {key: over[key] for key in _DECISION_KEYS}
    assert baseline["stern_cc_confirmation_target"] == _STAB_TARGET
    np.testing.assert_array_equal(baseline_rows, explicit_rows)
    np.testing.assert_array_equal(baseline_rows, over_rows)


def test_lowered_confirmation_budget_accepts_the_stop_sooner() -> None:
    inherited, _rows = _cc1_run({})
    lowered, lowered_rows = _cc1_run({"ccConfirmationBatches": 1})
    for payload in (inherited, lowered):
        assert payload["low_weight_stop_reason"] == "stability-target"
        assert payload["stern_cc_confirmation_passed"] is True
    assert lowered["low_weight_trials_done"] < inherited["low_weight_trials_done"]
    # Cheaper, not emptier: the accepted class is still returned.
    assert lowered_rows.shape[0] > 0
    assert lowered["min_weight"] == inherited["min_weight"]


def test_cc1_budget_and_phase_counters_are_kernel_authored() -> None:
    """The controls and the counters are kernel-authored, not adapter-authored."""
    pytest.importorskip("autkit._stern_ge_lw_native")
    payload, rows = _cc1_run({"ccConfirmationBatches": 1, "ccRestartInterval": 16})
    assert payload["stern_cc_confirmation_target"] == 1
    assert payload["stern_cc_restart_interval"] == 16
    assert payload["stern_cc_confirmation_passed"] is True
    assert payload["low_weight_stop_reason"] == "stability-target"
    walk, confirmation = int(payload["stern_cc_walk_evaluations"]), int(payload["stern_cc_confirmation_rrefs"])
    assert walk + confirmation == int(payload["low_weight_trials_done"])
    assert rows.shape[1] == GENERATOR.shape[1]


@pytest.mark.parametrize("key", ("ccConfirmationBatches", "ccRestartInterval"))
@pytest.mark.parametrize("value", (-1, 1.5, True, "4"))
def test_confirmation_controls_reject_non_index_requests(key: str, value: object) -> None:
    with pytest.raises((ValueError, TypeError), match=key):
        run_stern_low_weight(
            GENERATOR, params={key: value}, trials=4, seed=1, threads=1, tb=1, low_weight_class_count=1
        )


# ---------------------------------------------------------------------------
# Rank-frontier pruning through the native CLI.


def _run_ge_cli(tmp_path, matrix, *, classes=1, threads=1, trials=20000, guard=100000, timeout=None):
    """Run the native CLI with explicit finite resources and no exact fallback."""
    source, target = tmp_path / "matrix.txt", tmp_path / "rows.txt"
    write_native_matrix(str(source), matrix)
    command = [str(AUTOMORPHISMS_BIN), "--matrix", str(source), "--backend", "none", "--lw-mode", "random-ge"]
    command += ["--low-weight-class-count", str(classes), "--max-exhaustive-rows", "0", "--trials", str(trials)]
    command += ["--stab-target", "0", "--threads", str(threads), "--seed", "7", "--memory-budget-mb", "128"]
    command += ["--memory-guard-rows", str(guard), "--max-vectors", "0", "--dump-vectors", str(target)]
    if timeout is not None:
        command += ["--low-weight-timeout-sec", str(timeout)]
    environment = {k: v for k, v in os.environ.items() if not k.startswith("AUTKIT_")}
    result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True, timeout=60)
    return json.loads(result.stdout), read_native_matrix(str(target))


@requires_cli
@pytest.mark.parametrize("fixture", ["random", "seeded-full-space"])
@pytest.mark.parametrize("classes", [1, 2, 3])
@pytest.mark.parametrize("threads", [1, 4])
def test_positive_frontier_preserves_requested_classes_and_span(tmp_path, classes, threads, fixture):
    """Pruning must preserve the entire requested exact prefix, including class three."""
    matrix = np.hstack([np.eye(6, dtype=np.uint8), np.random.default_rng(29).integers(0, 2, (6, 6), dtype=np.uint8)])
    if fixture == "seeded-full-space":
        matrix = ((np.arange(1, 16)[:, None] >> np.arange(4)) & 1).astype(np.uint8)
    basis = np.asarray(GF2RowSpace(matrix).basis)
    rank = len(basis)
    all_rows = (((np.arange(1 << rank)[:, None] >> np.arange(rank)) & 1).astype(np.uint8) @ basis) % 2
    truth = _weight_counts(all_rows)
    weights = all_rows.sum(axis=1)
    span_weight = next(w for w in sorted(map(int, truth)) if _rank(all_rows[weights <= w]) == rank)
    payload, rows = _run_ge_cli(tmp_path, matrix, classes=classes, threads=threads)
    boundary = max(span_weight, sorted(map(int, truth))[classes - 1])
    expected = {w: count for w, count in truth.items() if int(w) <= boundary}
    assert _weight_counts(rows) == expected
    assert len(rows) == len(np.unique(rows, axis=0))
    assert rows_are_in_original_rowspace(matrix, rows)
    assert _rank(rows) == rank
    assert payload["rank_frontier_weight"] == max(map(int, expected))
    assert payload["accepted_rows_before_class_filter"] == sum(expected.values())


@requires_cli
def test_timeout_cannot_remove_a_class_proven_necessary_for_span(tmp_path):
    """A large dependent class must not hide the independent higher-weight row."""
    matrix = np.zeros((24311, 18), dtype=np.uint8)
    for index, support in enumerate(itertools.combinations(range(17), 8)):
        matrix[index, list(support)] = 1
    matrix[-1, :9] = 1
    matrix[-1, -1] = 1
    payload, rows = _run_ge_cli(tmp_path, matrix, trials=1, timeout=1e-9)
    assert payload["low_weight_stop_reason"] == "timeout"
    assert payload["rank_frontier_weight"] == 10
    assert _weight_counts(rows) == {"8": 24310, "10": 1}
    assert _rank(rows) == _rank(matrix) == 17


@requires_cli
def test_zero_seed_does_not_consume_a_positive_word_guard_slot(tmp_path):
    payload, rows = _run_ge_cli(tmp_path, np.array([[0, 0], [1, 0], [0, 1]], dtype=np.uint8), trials=1, guard=2)
    assert _weight_counts(rows) == {"1": 2}
    assert payload["accepted_rows_before_class_filter"] == 2


# ---------------------------------------------------------------------------
# Grouped (tb>1) permutations and RREF invariants of the native kernel.

_GROUPED_CPP = r"""
#include <algorithm>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include "src/cpp/core/low_weight/packed_matrix.hpp"
#include "src/cpp/core/low_weight/cc_walk.hpp"
using V = std::vector<int>;
static void regroup(V &p, int tb) { V a, b, c; low_weight::regroup_permutation_by_tb_inplace_scratch(p, tb, a, b, c); }
// Each consecutive tb-tuple holds one coordinate in every block, each coordinate once.
static bool grouped(const V &p, int tb) {
  if (p.empty() || p.size() % tb) return false;
  const std::size_t w = p.size() / tb;
  std::vector<char> seen(w, 0);
  for (std::size_t s = 0; s < p.size(); s += tb) {
    const std::size_t c = p[s] % w;
    if (seen[c]) return false;
    seen[c] = 1;
    std::vector<char> blk(tb, 0);
    for (int a = 0; a < tb; ++a) {
      const int l = p[s + a];
      if (l < 0 || (std::size_t)l >= p.size() || l % w != c || blk[l / w]) return false;
      blk[l / w] = 1;
    }
  }
  return true;
}
// Regrouping all (tb*2)! flat permutations hits every grouped schedule equally often.
static bool uniform(int tb) {
  V flat(tb * 2);
  std::iota(flat.begin(), flat.end(), 0);
  std::map<V, int> n;
  do { V s = flat; regroup(s, tb); ++n[s]; } while (std::next_permutation(flat.begin(), flat.end()));
  const int pre = tb == 2 ? 3 : 10;
  return n.size() == (tb == 2 ? 8U : 72U) &&
         std::all_of(n.begin(), n.end(), [&](auto &e) { return grouped(e.first, tb) && e.second == pre; });
}
static bool same(const low_weight::Matrix &a, const low_weight::Matrix &b) {
  return a.rows == b.rows && a.cols == b.cols && a.data == b.data;
}
// The row space's reduced row-echelon basis in natural column order.
static low_weight::Matrix canonical(const low_weight::Matrix &a) {
  low_weight::Matrix work = a;
  const std::size_t rank = gf2_rref::eliminate(gf2_rref::SlabRows{work.data.data(), work.words}, work.rows,
                                               work.words, work.cols, gf2_rref::NaturalOrder{work.cols});
  work.rows = rank;
  work.data.resize(rank * work.words);
  return work;
}
int main() {
  std::mt19937_64 rng(0xB10C20260729ULL);
  bool nonmultiple = false;
  for (int tb : {2, 3}) {
    if (!uniform(tb)) { std::cerr << "non-uniform grouped schedule distribution\n"; return 1; }
    for (std::size_t w = 2; w <= 24; ++w) {
      const std::size_t cols = w * tb;
      for (int r = 0; r < 32; ++r) {
        V p(cols);
        std::iota(p.begin(), p.end(), 0);
        std::shuffle(p.begin(), p.end(), rng);
        regroup(p, tb);
        if (!grouped(p, tb)) { std::cerr << "grouping mismatch\n"; return 2; }
        low_weight::Matrix raw(std::min<std::size_t>(5, cols - 1), cols);
        for (std::size_t i = 0; i < raw.rows; ++i)
          for (std::size_t j = 0; j < cols; ++j) if (rng() & 1) low_weight::set_bit(raw.row(i), j);
        const auto basis = low_weight::independent_rows(raw);
        low_weight::Matrix red;
        V piv;
        low_weight::rref_with_columns_into(basis, p, piv, red, [] { return false; });
        if (piv.size() != basis.rows || !same(canonical(red), canonical(basis))) {
          std::cerr << "RREF changed the rowspace\n"; return 3;
        }
        std::vector<std::size_t> pos(cols);
        for (std::size_t i = 0; i < cols; ++i) pos[p[i]] = i;
        for (std::size_t i = 1; i < piv.size(); ++i)
          if (pos[piv[i - 1]] >= pos[piv[i]]) { std::cerr << "pivots did not follow grouped priority\n"; return 4; }
        nonmultiple = nonmultiple || (basis.rows > 0 && basis.rows % tb != 0);
      }
    }
  }
  return nonmultiple ? 0 : 6;
}
"""


def test_grouped_permutations_and_rref_invariants(tmp_path: Path) -> None:
    """Pin grouping, uniform schedule distribution, and ordinary GF(2) pivot semantics."""
    source_path = tmp_path / "tb_grouped_elimination.cpp"
    binary_path = tmp_path / "tb_grouped_elimination"
    source_path.write_text(textwrap.dedent(_GROUPED_CPP), encoding="utf-8")
    compile_cpp(source_path, binary_path, flags=("-O2",), includes=(ROOT,), timeout=30)
    run_native([binary_path], timeout=20)


# ---------------------------------------------------------------------------
# Opt-in rowspace class completion (``autkitCompleteRank``).

_BELOW_CEILING_RANK = 12
_ABOVE_CEILING_RANK = 30
_COMPLETE_RANK = 20
_DENSE = np.random.default_rng(11).integers(0, 2, size=(_BELOW_CEILING_RANK, 40)).astype(np.int8)


_SEARCH = {"low_weight_method": "random-ge", "trials": 2000, "stab_trials": 8, "stab_target": 6, "threads": 1}
_SEARCH = {**_SEARCH, "seed": 5, "max_exhaustive_rows": 0, "decompose": False}  # whole disjoint-block codes


def _run_completion(tmp_path: Path, matrix: np.ndarray, params: dict | None, **overrides: object):
    kwargs = {**_SEARCH, "max_vectors": 0, "low_weight_class_count": 1, "tmp_dir": str(tmp_path), **overrides}
    return af.find_low_weight_codewords(matrix, low_weight_params=params, **kwargs)


def test_completion_is_off_without_the_opt_in_and_with_zero_rank(tmp_path: Path) -> None:
    bare_payload, bare_rows = _run_completion(tmp_path, _DENSE, None)
    off_payload, off_rows = _run_completion(tmp_path, _DENSE, {"autkitCompleteRank": 0})
    for payload in (bare_payload, off_payload):
        assert "random_ge_completion_opt_in" not in payload
        assert payload["completion_attempted"] is False
    assert np.array_equal(off_rows, bare_rows)


def test_opt_in_below_the_ceiling_completes_and_may_claim_exactness(tmp_path: Path) -> None:
    _bare_payload, bare_rows = _run_completion(tmp_path, _DENSE, None)
    payload, rows = _run_completion(tmp_path, _DENSE, {"autkitCompleteRank": _COMPLETE_RANK})
    assert payload["random_ge_completion_opt_in"] is True
    assert payload["completion_exact"] is True
    assert "completion_exact_downgrade_reason" not in payload
    assert int(payload["completed_rows"]) > 0
    assert rows.shape[0] >= bare_rows.shape[0]


def test_above_the_ceiling_completion_never_claims_exactness(tmp_path: Path) -> None:
    """Pivot-subset completion under a combination limit is not a proof."""
    matrix = _disjoint_block_code(_ABOVE_CEILING_RANK, 4)
    params = {"autkitCompleteRank": _COMPLETE_RANK, "autkitCompleteCombinationLimit": 200_000}
    payload, _rows = _run_completion(tmp_path, matrix, params)
    assert payload["completion_attempted"] is True
    assert int(payload["completed_rows"]) > 0
    assert payload["completion_exact"] is False
    assert payload["completion_exact_downgrade_reason"] == "random-ge-heuristic-above-completion-rank"

    # Without a combination budget no strategy is affordable and nothing runs.
    unbudgeted, _rows = _run_completion(tmp_path, matrix, {"autkitCompleteRank": _COMPLETE_RANK})
    assert unbudgeted["completion_attempted"] is False


def test_exhaustive_route_is_untouched_by_the_opt_in(tmp_path: Path) -> None:
    matrix = _disjoint_block_code(10, 4)
    bare_payload, bare_rows = _run_completion(tmp_path, matrix, None, max_exhaustive_rows=21)
    payload, rows = _run_completion(tmp_path, matrix, {"autkitCompleteRank": _COMPLETE_RANK}, max_exhaustive_rows=21)
    assert payload["heuristic_ge_backend"] == bare_payload["heuristic_ge_backend"] == "exhaustive"
    assert "random_ge_completion_opt_in" not in payload
    assert payload["completion_mode"] == bare_payload["completion_mode"] == "exhaustive-rowspace"
    assert payload["completion_exact"] is bare_payload["completion_exact"] is True
    assert np.array_equal(rows, bare_rows)


def test_completed_rows_stay_inside_the_rowspace_and_reproduce(tmp_path: Path) -> None:
    runs = [_run_completion(tmp_path, _DENSE, {"autkitCompleteRank": _COMPLETE_RANK}) for _ in range(3)]
    (payload_a, rows_a), (_payload_b, rows_b), (payload_c, rows_c) = runs
    assert rows_are_in_original_rowspace(_DENSE, rows_a)
    assert np.unique(rows_a, axis=0).shape[0] == rows_a.shape[0]
    assert np.array_equal(rows_a, rows_b)
    assert np.array_equal(rows_a, rows_c)
    assert payload_a["completed_rows"] == payload_c["completed_rows"]
    assert payload_a["completion_exact"] is payload_c["completion_exact"]


@pytest.mark.parametrize("opt_in", [True, False], ids=["completion", "plain"])
def test_tiny_cutoff_keeps_every_verified_row_and_claims_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opt_in: bool
) -> None:
    """A search cutoff publishes every verified row and certifies no class."""
    verified_row_counts: list[int] = []
    real_verify = InvariantFinalizer.verify

    def tracked_verify(self, plan, raw):
        verified_row_counts.append(0 if raw.rows is None else int(raw.rows.shape[0]))
        return real_verify(self, plan, raw)

    monkeypatch.setattr(InvariantFinalizer, "verify", tracked_verify)
    params = {"autkitCompleteRank": _COMPLETE_RANK} if opt_in else None
    payload, rows = _run_completion(
        tmp_path, _disjoint_block_code(16, 4), params, trials=100_000, low_weight_timeout_sec=1e-12
    )
    assert payload["status"] == "ok"
    assert payload["low_weight_timeout_status"] == "search-cutoff"
    assert payload["result_truncated"] is True
    assert payload["low_weight_class_complete"] is False
    assert payload["completion_exact"] is False
    if not opt_in:
        assert verified_row_counts and verified_row_counts[-1] == int(rows.shape[0])
        assert payload["completion_attempted"] is False


def test_find_automorphisms_forwards_the_opt_in_and_widens_the_proof_scope(tmp_path: Path) -> None:
    """The exact-backend feed must forward the request; dropping it would silently narrow the scope."""
    kwargs = {**_SEARCH, "backend": "desauto", "low_weight_class_count": 0, "tmp_dir": str(tmp_path)}
    bare = af.find_automorphisms(_DENSE, low_weight_params=None, **kwargs)
    opted_in = af.find_automorphisms(_DENSE, low_weight_params={"autkitCompleteRank": _COMPLETE_RANK}, **kwargs)
    assert opted_in["completion_exact"] is True
    assert int(opted_in["rows_v"]) == int(opted_in["accepted_rows_before_completion"]) + int(
        opted_in["completion_rows_added"]
    )
    assert bare["desauto_invariant_rows_complete"] is False
    assert opted_in["desauto_invariant_rows_complete"] is True
    assert bare["complete_code_automorphism_result"] is False
    assert opted_in["complete_code_automorphism_result"] is True


# Golay [24,12,8]: 759 weight-8 codewords, automorphism group M24.
_M24_ORDER = "244823040"


def _golay() -> np.ndarray:
    return corpus("eqr/n24_k12_d8")["h"].astype(np.int8)


def _golay_kwargs(tmp_path: Path, **overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "low_weight_method": "random-ge",
        "tb": 1,
        "seed": 1,
        "threads": 1,
        "trials": 8,
        "low_weight_timeout_sec": 0.0,
        "stab_trials": 1,
        "stab_target": 0,
        "low_weight_class_count": 1,
        # Pinned: without it Golay rank 12 takes exhaustive retention and never
        # exercises the pivot-subset completion transport.
        "max_exhaustive_rows": 0,
        "tmp_dir": str(tmp_path),
    }
    kwargs.update(overrides)
    return kwargs


def test_find_honours_the_completion_opt_in_on_the_combined_native_path(tmp_path: Path) -> None:
    """Completion routes through the generation transport and fills the 759-row weight-8 class."""
    matrix = _golay()
    kwargs = _golay_kwargs(tmp_path, backend="none")
    bare = af.find_automorphisms(matrix, low_weight_params=None, **kwargs)
    opted_in = af.find_automorphisms(matrix, low_weight_params={"autkitCompleteRank": _COMPLETE_RANK}, **kwargs)

    bare_rows = int(bare["rows_v"])
    assert 0 < bare_rows < 759
    assert int(opted_in["rows_v"]) == 759
    assert opted_in["completion_exact"] is True
    assert int(opted_in["accepted_rows_before_completion"]) == bare_rows
    assert int(opted_in["completion_rows_added"]) == 759 - bare_rows
    assert opted_in["completion_mode"] == "packed-rowspace"
    assert list(opted_in["retained_weight_classes"]) == [8]


def test_completed_golay_feed_gives_m24(tmp_path: Path) -> None:
    """The completed weight-8 class is permutation invariant and desauto returns M24."""
    payload = af.find_automorphisms(
        _golay(),
        low_weight_params={"autkitCompleteRank": _COMPLETE_RANK},
        **_golay_kwargs(tmp_path, backend="desauto"),
    )
    assert int(payload["rows_v"]) == 759
    assert str(payload["order"]) == _M24_ORDER
    assert str(payload["order_from_returned_generators"]) == _M24_ORDER
    assert payload["code_generators_validated"] is True
    assert payload["desauto_invariant_rows_complete"] is True
    assert payload["complete_code_automorphism_result"] is True


def test_completion_opt_in_does_not_reroute_an_exhaustive_eligible_call(tmp_path: Path) -> None:
    kwargs = _golay_kwargs(tmp_path, backend="none")
    kwargs.pop("max_exhaustive_rows")
    bare = af.find_automorphisms(_golay(), low_weight_params=None, **kwargs)
    opted_in = af.find_automorphisms(_golay(), low_weight_params={"autkitCompleteRank": _COMPLETE_RANK}, **kwargs)
    assert int(bare["rows_v"]) == 759, "fixture drifted; re-measure the exhaustive baseline"
    assert int(opted_in["rows_v"]) == 759
    assert "precomputed_low_weight" not in opted_in


# ---------------------------------------------------------------------------
# Tri-state ``completion_mode``: requested policy, completion pass and attribution.

# Rank-3 simplex [7,3,4]: every nonzero codeword has weight 4.
SIMPLEX = np.asarray([[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1]], dtype=np.int8)


def _generate(tmp_path: Path, **kwargs: object) -> tuple[dict[str, object], np.ndarray]:
    return find_low_weight_codewords(SIMPLEX, tmp_dir=str(tmp_path), trials=64, threads=1, seed=11, **kwargs)


def test_completion_off_returns_heuristic_only_rows_and_the_default_enumerates(tmp_path: Path) -> None:
    payload, rows = _generate(tmp_path, completion_mode="off")
    assert payload["completion_policy"] == "off"
    assert payload["low_weight_budget"]["max_exhaustive_rows"] == 0
    assert payload.get("completion_exact") is not True
    assert payload["completion_seconds"] == 0.0
    assert payload["low_weight_rows_from_completion"] == 0
    assert int(rows.shape[0]) == int(payload["rows_v"])

    completed, completed_rows = _generate(tmp_path)
    assert completed["completion_policy"] == "auto-small"
    assert completed["completion_exact"] is True
    assert int(completed_rows.shape[0]) >= int(rows.shape[0])
    # Below the threshold random-GE is answered by enumeration, not by search.
    assert completed["completion_mode"] == "exhaustive-rowspace"
    assert completed["search_seconds"] == 0.0
    assert completed["low_weight_rows_from_completion"] == completed["rows_v"]


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_completion_off_runs_no_tb2_closure(tmp_path: Path, method: str) -> None:
    symplectic = np.vstack([np.hstack([SIMPLEX, 0 * SIMPLEX]), np.hstack([0 * SIMPLEX, SIMPLEX])])
    payload, rows = find_low_weight_codewords(
        symplectic,
        tb=2,
        low_weight_method=method,
        completion_mode="off",
        trials=64,
        tmp_dir=str(tmp_path),
        threads=1,
        seed=11,
    )
    assert payload["completion_policy"] == "off"
    assert payload["low_weight_rows_from_completion"] == 0
    assert payload.get("completion_exact") is not True
    assert int(rows.shape[0]) == int(payload["rows_v"])


def test_completion_off_is_authoritative_over_the_stern_completion_rank(tmp_path: Path) -> None:
    """`autkitCompleteRank` keeps its completion meaning but never re-enables the enumeration."""
    payload, rows = _generate(
        tmp_path, completion_mode="off", low_weight_method="stern", low_weight_params={"autkitCompleteRank": 5}
    )
    assert payload["completion_policy"] == "off"
    assert payload["native_lw_mode"] == "external"
    assert payload.get("heuristic_ge_backend") != "exhaustive"
    assert int(rows.shape[0]) == int(payload["rows_v"])


def test_explicit_threshold_without_a_policy_sets_the_policy(tmp_path: Path) -> None:
    enabled, _rows = _generate(tmp_path, max_exhaustive_rows=21)
    assert enabled["completion_policy"] == "auto-small"
    assert enabled["completion_exact"] is True
    disabled, _rows = _generate(tmp_path, max_exhaustive_rows=0)
    assert disabled["completion_policy"] == "off"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"completion_mode": "off", "max_exhaustive_rows": 5}, "contradicts max_exhaustive_rows=5"),
        ({"completion_mode": "required", "max_exhaustive_rows": 0}, "contradicts max_exhaustive_rows=0"),
        ({"completion_mode": "sometimes"}, "unknown completion_mode"),
    ),
)
def test_contradictory_or_unknown_requests_are_refused(tmp_path: Path, kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _generate(tmp_path, **kwargs)


def test_required_returns_closed_classes_and_fails_closed_otherwise(tmp_path: Path) -> None:
    payload, rows = _generate(tmp_path, completion_mode="required")
    assert payload["completion_policy"] == "required"
    assert payload["completion_exact"] is True
    assert rows.shape[0] > 0

    with pytest.raises(CompletionNotEstablishedError) as excinfo:
        _generate(tmp_path, completion_mode="required", max_exhaustive_rows=1)
    assert excinfo.value.stop_reason
    assert "completion_mode='required'" in str(excinfo.value)


@pytest.mark.parametrize(
    ("mode", "policy", "threshold"), [(None, "auto-small", EXHAUSTIVE_MAX_RANK), ("off", "off", 0)]
)
def test_find_automorphisms_completion_policy(tmp_path: Path, mode: str | None, policy: str, threshold: int) -> None:
    """The exact workflow keeps automatic small-rank completion unless explicitly turned off."""
    extra = {} if mode is None else {"completion_mode": mode}
    payload = find_automorphisms(SIMPLEX, backend="none", tmp_dir=str(tmp_path), trials=64, threads=1, seed=11, **extra)
    assert payload["completion_policy"] == policy
    assert payload["low_weight_budget"]["max_exhaustive_rows"] == threshold
    assert (payload.get("completion_exact") is True) is (mode is None)


# ---------------------------------------------------------------------------
# ``includeBasisRows``: supplied generator rows prime the search.

_BLOCKS, _BLOCK_WEIGHT, _HEAVY_BLOCKS = 16, 6, 10


def _basis_rows_fixture() -> np.ndarray:
    """16 disjoint weight-6 blocks plus their dependent weight-60 XOR of ten blocks."""
    rows = np.zeros((_BLOCKS + 1, _BLOCKS * _BLOCK_WEIGHT), dtype=np.int8)
    rows[:_BLOCKS] = _disjoint_block_code(_BLOCKS, _BLOCK_WEIGHT)
    rows[_BLOCKS] = rows[:_HEAVY_BLOCKS].sum(axis=0) % 2
    return rows


def _run_basis_rows(matrix: np.ndarray, *, include_basis_rows: bool) -> tuple[dict[str, object], np.ndarray]:
    nb = pytest.importorskip("autkit._automorphism_native")
    # Measured on this fixture (seed 7, 32-trial batches): ON converges after
    # 192 trials, OFF after 224; a 208-trial budget separates them.
    argv = ["--backend", "none", "--lw-mode", search_options._native_low_weight_mode("random-ge")]
    argv += ["--trials", "208", "--stab-trials", "32", "--stab-target", "6", "--threads", "1", "--seed", "7"]
    argv += ["--max-exhaustive-rows", "0", "--max-vectors", "0", "--low-weight-class-count", "0"]
    if not include_basis_rows:
        argv.append("--no-include-basis-rows")
    payload, blob = nb.run_native_low_weight(matrix, argv)
    assert payload["status"] == "ok"
    return payload, read_matrix_binary_blob_packed(blob).dense()


def test_include_basis_rows_off_excludes_the_supplied_row_from_the_search() -> None:
    """Default ON primes the in-loop stability counts; OFF changes accounting AND stop reason."""
    matrix = _basis_rows_fixture()
    on_payload, _ = _run_basis_rows(matrix, include_basis_rows=True)
    off_payload, _ = _run_basis_rows(matrix, include_basis_rows=False)
    assert on_payload["includeBasisRows"] is True
    assert off_payload["includeBasisRows"] is False
    assert min(int(w) for w, c in on_payload["weight_counts"].items() if int(w) > 0 and c) == _BLOCK_WEIGHT
    # The rank frontier prunes exactly the seeded heavy row, which was inside the kernel's store.
    assert int(on_payload["rank_frontier_pruned_rows"]) == 1
    assert int(off_payload["rank_frontier_pruned_rows"]) == 0
    assert int(on_payload["low_weight_trials_done"]) != int(off_payload["low_weight_trials_done"])
    assert on_payload["low_weight_stop_reason"] == "stability-target"
    assert off_payload["low_weight_stop_reason"] == "trial-budget"


@pytest.mark.parametrize("include_basis_rows", [True, False])
def test_include_basis_rows_preserves_rowspace_and_determinism(include_basis_rows: bool) -> None:
    matrix = _basis_rows_fixture()
    payload_a, rows_a = _run_basis_rows(matrix, include_basis_rows=include_basis_rows)
    payload_b, rows_b = _run_basis_rows(matrix, include_basis_rows=include_basis_rows)
    assert np.array_equal(rows_a, rows_b)
    assert payload_a["low_weight_stop_reason"] == payload_b["low_weight_stop_reason"]
    assert payload_a["low_weight_trials_done"] == payload_b["low_weight_trials_done"]
    assert rows_are_in_original_rowspace(matrix, rows_a)


@pytest.mark.parametrize("case", ["random-ge-empty-timeout", "external-empty-fallback"])
def test_empty_search_never_injects_an_uncapped_basis(tmp_path: Path, case: str) -> None:
    """An empty search may not publish an uncapped basis; the generic fallback obeys max_vectors."""
    from autkit.automorphism import native_runtime
    from autkit.runtime import matrix_runtime_io

    matrix = np.eye(8, dtype=np.int8)
    argv = ["--backend", "none", "--tmp-dir", str(tmp_path), "--threads", "1", "--max-vectors", "1"]
    if case == "random-ge-empty-timeout":
        argv += ["--max-exhaustive-rows", "0", "--lw-mode", "random-ge", "--trials", "100"]
        argv += ["--stab-trials", "10", "--stab-target", "1", "--low-weight-class-count", "1"]
        argv += ["--no-include-basis-rows", "--low-weight-timeout-sec", "0.000000000001"]
        argv += ["--no-adaptive-weight-trials"]
        expected_rows = 0
    else:
        vectors_path = tmp_path / "empty-external-vectors.bmat"
        matrix_runtime_io.write_matrix_binary(str(vectors_path), np.zeros((0, 8), dtype=np.int8))
        argv += ["--lw-mode", "external", "--vectors", str(vectors_path)]
        expected_rows = 1
    payload, blob = native_runtime._automorphism_native.run_native_low_weight_binary(
        matrix_runtime_io.matrix_binary_blob(matrix).tobytes(), argv
    )
    assert payload["status"] == "ok"
    assert int(payload["rows_v"]) == expected_rows
    assert payload["max_vectors_class_cap_bypassed"] is False
    if expected_rows:
        assert payload["method"] == "fallback-basis+none"
        assert payload["low_weight_stop_reason"] == "vector-cap"
        assert payload["weight_counts"] == {"1": 1}
    else:
        assert payload["low_weight_stop_reason"] == "timeout"
        assert "fallback-basis" not in str(payload["method"])
    rows = matrix_runtime_io.read_matrix_binary_blob_packed(blob).dense() if blob else np.zeros((0, 8), np.int8)
    assert rows.shape == (expected_rows, 8)


@pytest.mark.parametrize(("rows", "qubits", "fixed_duration"), [(40, 100, False), (100, 130, True)])
def test_paired_tb3_elimination_matches_the_full_tripled_rows(
    monkeypatch: pytest.MonkeyPatch, rows: int, qubits: int, fixed_duration: bool
) -> None:
    # 40 rows take the bit-sliced elimination and 100 the packed one; neither qubit count is a multiple of 64
    matrix = _tripled(np.random.default_rng(rows).integers(0, 2, size=(rows, 2 * qubits), dtype=np.int8))
    results = []
    for paired in ("1", "0"):
        monkeypatch.setenv("AUTKIT_RANDOM_GE_PAIRED", paired)
        payload, vectors = find_low_weight_codewords(
            matrix,
            low_weight_method="random-ge",
            trials=300,
            stab_target=0,
            max_vectors=0,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_class_count=3,
            tb=3,
            seed=9,
            threads=1,
            decompose=False,
            engine_options={"fixed_duration": True} if fixed_duration else {},
        )
        results.append((payload, _row_key_set(np.asarray(vectors, dtype=np.uint8))))
    (paired_payload, paired_rows), (full_payload, full_rows) = results
    assert "-paired" in paired_payload["method"] and "-paired" not in full_payload["method"]
    assert paired_rows == full_rows and paired_rows
    assert paired_payload["occurrence_weight_counts"] == full_payload["occurrence_weight_counts"]


@pytest.mark.parametrize(("qubits", "paired"), [(56, True), (70, False), (100, True)])
def test_paired_elimination_runs_only_when_its_padded_width_fits(qubits: int, paired: bool) -> None:
    # Each half is padded to whole words: 70 qubits pad to 2 x 128 = 256 columns, more than the tripled 210.
    matrix = _tripled(np.random.default_rng(qubits).integers(0, 2, size=(40, 2 * qubits), dtype=np.int8))
    payload, _rows = find_low_weight_codewords(
        matrix, low_weight_method="random-ge", trials=20, stab_target=0, max_exhaustive_rows=0, tb=3, threads=1
    )
    assert ("-paired" in payload["method"]) is paired


def test_rank_aware_exit_stops_early_once_retained_classes_span_rank() -> None:
    """Opt-in rankAwareExit stops high-rank stab_target=0 searches once retained classes span and stabilize."""
    matrix = _disjoint_block_code(30, 3)
    off_payload, off_rows = af.find_low_weight_codewords(
        matrix,
        decompose=False,
        low_weight_method="random-ge",
        trials=400,
        stab_trials=16,
        stab_target=0,
        low_weight_class_count=0,
        max_exhaustive_rows=0,
        seed=7,
        threads=1,
    )
    on_payload, on_rows = af.find_low_weight_codewords(
        matrix,
        decompose=False,
        low_weight_method="random-ge",
        low_weight_params={"rankAwareExit": True},
        trials=400,
        stab_trials=16,
        stab_target=0,
        low_weight_class_count=0,
        max_exhaustive_rows=0,
        seed=7,
        threads=1,
    )
    assert off_payload["rankAwareExit"] is False
    assert on_payload["rankAwareExit"] is True
    assert off_payload["low_weight_stop_reason"] == "trial-budget"
    assert on_payload["low_weight_stop_reason"] == "stability-target"
    assert int(on_payload["low_weight_trials_done"]) < int(off_payload["low_weight_trials_done"])
    assert int(on_payload["rank_support_span_rank"]) == 30
    assert np.array_equal(on_rows, off_rows)


@pytest.mark.parametrize("rank_blocks", [8, 70])
def test_cc1_word_parallel_updates_across_word_boundaries(rank_blocks: int) -> None:
    """Word-parallel 64-step cc1 pivot updates work deterministically across r <= 64 and r > 64."""
    matrix = _disjoint_block_code(rank_blocks, 3)
    p1, r1 = af.find_low_weight_codewords(
        matrix,
        decompose=False,
        low_weight_method="random-ge",
        low_weight_params={"geUpdate": "cc1", "rankAwareExit": True},
        trials=128,
        stab_trials=32,
        stab_target=0,
        max_exhaustive_rows=0,
        seed=11,
        threads=1,
    )
    p2, r2 = af.find_low_weight_codewords(
        matrix,
        decompose=False,
        low_weight_method="random-ge",
        low_weight_params={"geUpdate": "cc1", "rankAwareExit": True},
        trials=128,
        stab_trials=32,
        stab_target=0,
        max_exhaustive_rows=0,
        seed=11,
        threads=1,
    )
    assert r1.shape[0] > 0
    assert _cc_selected(p1, "random-ge")
    assert np.array_equal(r1, r2)
    assert p1["low_weight_trials_done"] == p2["low_weight_trials_done"]
    assert rows_are_in_original_rowspace(matrix, r1)


def test_in_process_desauto_exact_zero_file_io(tmp_path: Path) -> None:
    """Degrees <= 128 use the in-process partition-backtrack solver with zero file-write I/O."""
    from _code_fixtures import hamming_generator

    from autkit.automorphism import native_runtime

    h74 = hamming_generator(3)
    in_proc = af.find_automorphisms(h74, backend="desauto", threads=1, seed=1)
    real_desauto, note = native_runtime.resolve_working_desauto_path(None, tmp_dir=str(tmp_path))
    if "smoke=ok" not in str(note):
        pytest.skip(f"desauto not usable: {note}")
    wrapper = tmp_path / "custom_desauto"
    wrapper.write_text(f'#!/bin/sh\nexec "{real_desauto}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    subproc = af.find_automorphisms(h74, backend="desauto", desauto_path=str(wrapper), threads=1, seed=1)
    assert in_proc["order"] == subproc["order"] == "168"
    assert float(in_proc.get("time_backend_io_write_sec", 0.0)) == 0.0
    assert float(subproc.get("time_backend_io_write_sec", 0.0)) > 0.0


def test_the_worker_lane_merge_reserve_charges_only_the_rows_its_stores_hold() -> None:
    # Four workers with a 20000-row cap keep dropping their heaviest classes. The merge reserve the workers stop by
    # charges the rows their stores hold when they stop, not every row they ever held; charging dropped rows would
    # stop the workers well before the cutoff.
    generator = np.random.default_rng(7).integers(0, 2, (150, 300), dtype=np.int8)
    payload, _rows = find_low_weight_codewords(
        generator,
        low_weight_method="random-ge",
        trials=None,
        stab_target=0,
        low_weight_class_count=0,
        max_exhaustive_rows=0,
        max_vectors=20000,
        threads=4,
        completion_mode="off",
        low_weight_timeout_sec=1.0,
        engine_options={"fixed_duration": True},
    )
    assert payload["ge_merge"] == "end"
    assert payload["ge_worker_rows_dropped"] > 0
    assert payload["ge_worker_rows_held"] == payload["ge_worker_rows_stored"]


def test_fixed_duration_refuses_an_explicit_stability_target() -> None:

    code = repo_code("codetables_gf2/n64k30")["g"]
    # It ignored the stability stop and ran to its cutoff (stop "timeout").
    with pytest.raises(ValueError, match="fixed_duration.*stab_target=50"):
        find_low_weight_codewords(
            code,
            max_exhaustive_rows=0,
            low_weight_timeout_sec=0.2,
            stab_target=50,
            engine_options={"fixed_duration": True},
        )


@pytest.mark.parametrize("threads", [1, 4])
def test_fixed_duration_runs_to_its_cutoff_less_the_merge_reserve(threads: int) -> None:

    code = repo_code("codetables_gf2/n64k30")["g"]
    cutoff = 0.6
    payload, _rows = find_low_weight_codewords(
        code,
        max_exhaustive_rows=0,
        low_weight_timeout_sec=cutoff,
        threads=threads,
        engine_options={"fixed_duration": True},
    )
    assert payload["low_weight_stop_reason"] == "timeout"
    spent = float(payload["time_heuristic_sec"])
    reserve = 0.4e-6 * int(payload["ge_worker_rows_held"])  # kWorkerLocalMergeSecPerRow, the documented reserve
    # The workers stop once the time left no longer covers merging the rows they hold, and the merge fits the cutoff.
    assert spent <= cutoff * 1.25
    assert spent + reserve >= 0.8 * cutoff
