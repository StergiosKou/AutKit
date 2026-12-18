"""V5: thread-count changes do not alter the result where parity is promised.

Covers fixed-work low-weight row sets, Stern retention under memory-guard
eviction, and the automorphism group found by the desauto and Traces lanes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import corpus, permutation_group_elements, repo_code
from _low_weight_invariant_fixtures import (
    SUPPORTED_CELLS,
    fixture_for_representation,
    row_set,
    rows_are_in_original_rowspace,
    run_emission,
)

BASE_PARITY_CELLS = tuple(sorted(SUPPORTED_CELLS))

# Exercise the supported 1/2/4/8-thread parity matrix.
PARITY_THREAD_COUNTS = (1, 2, 4, 8)
# A routed rank-6 enumeration resolves one worker at every request, so its
# endpoints cover the cell.
SERIAL_THREAD_COUNTS = (1, 8)

# The reported thread count is a property of the EMISSION PATH, not of the
# method. The Steane fixtures sit below the enumeration threshold, so on
# `tripled`/`symplectic` the routed run of either method takes the shared native
# rowspace enumeration, which at rank 6 (64 states) runs on the calling thread
# and reports effective_threads == 1 at every requested count. Every method
# reports 0 on the two SPLIT representations -- the split path publishes no
# top-level effective-thread count at all.
FAN_OUT_CELLS = frozenset(
    {("random-ge", "tripled"), ("random-ge", "symplectic"), ("stern", "tripled"), ("stern", "symplectic")}
)
NO_THREAD_DISCLOSURE_REPRESENTATIONS = frozenset({"css-split", "lc-css-split"})


def _cell_id(cell: tuple[str, str]) -> str:
    return "-".join(cell)


def _assert_fixed_work_run(payload: dict[str, object]) -> None:
    assert float(payload["low_weight_timeout_sec"]) == 0.0
    assert payload.get("low_weight_stop_reason") != "timeout"
    assert payload.get("low_weight_timeout_status") != "partial-timeout"
    assert not payload.get("max_vectors_class_cap_bypassed", False)
    assert int(payload.get("native_row_store_guard_pruned_rows", 0)) == 0


@pytest.mark.parametrize(
    ("method", "representation"),
    BASE_PARITY_CELLS,
    ids=map(_cell_id, BASE_PARITY_CELLS),
)
@pytest.mark.parametrize("max_exhaustive_rows", [None, 0], ids=["routed", "searched"])
def test_fixed_work_base_lane_row_set_has_thread_count_parity(
    tmp_path: Path,
    method: str,
    representation: str,
    max_exhaustive_rows: int | None,
) -> None:
    matrix = fixture_for_representation("steane", representation)
    outputs: list[set[bytes]] = []
    observed_threads: dict[int, int] = {}
    serial = max_exhaustive_rows is None and (method, representation) in FAN_OUT_CELLS
    thread_counts = SERIAL_THREAD_COUNTS if serial else PARITY_THREAD_COUNTS
    for threads in thread_counts:
        payload, rows, _stored = run_emission(
            matrix,
            method=method,
            representation=representation,
            output_dir=tmp_path / f"threads-{threads}",
            tag="emitted",
            seed=7,
            threads=threads,
            max_exhaustive_rows=max_exhaustive_rows,  # 0: the seeded search runs, not the enumeration
        )
        _assert_fixed_work_run(payload)
        observed_threads[threads] = int(payload.get("effective_threads", 0) or 0)
        outputs.append(row_set(rows))

    assert outputs[0]
    for index, threads in enumerate(thread_counts[1:], start=1):
        assert outputs[0] == outputs[index], f"row set differs at threads={threads}"

    if max_exhaustive_rows == 0:
        return
    if (method, representation) in FAN_OUT_CELLS:
        # A rank-6 enumeration (64 states) runs on the calling thread.
        assert set(observed_threads.values()) == {1}
    else:
        # Recorded, not endorsed: the split path publishes no top-level count.
        assert representation in NO_THREAD_DISCLOSURE_REPRESENTATIONS
        assert set(observed_threads.values()) == {0}


@pytest.mark.parametrize(
    ("kind", "backend"), [("classical", "desauto"), ("classical", "traces"), ("css", "desauto"), ("css", "traces")]
)
def test_automorphism_group_has_thread_count_parity(kind: str, backend: str) -> None:
    """A seeded repeat returns the same generators, and threads=4 finds the same group as threads=1."""
    from _code_fixtures import hamming_parity, steane

    from autkit import find_code_automorphisms

    code = hamming_parity(3) if kind == "classical" else steane()
    expected = 168 if kind == "classical" else 1008
    runs = [find_code_automorphisms(code, kind=kind, backend=backend, seed=11, threads=t) for t in (1, 1, 4)]
    assert runs[0]["automorphisms"]["generators"] == runs[1]["automorphisms"]["generators"]
    generators = []
    for result in runs:
        assert result["status"] == "ok"
        assert int(result["automorphisms"]["order"]) == expected
        run_generators = result["automorphisms"]["generators"]
        assert len(permutation_group_elements(run_generators, len(run_generators[0]))) == expected
        generators.extend(run_generators)
    assert len(permutation_group_elements(generators, len(generators[0]))) == expected


def _trials_done(payload: dict[str, object]) -> object:
    return payload.get("low_weight_trials_done")


def _row_set_digest(rows: np.ndarray) -> tuple[int, str]:
    packed = sorted(bytes(np.packbits(np.asarray(row, dtype=np.uint8))) for row in rows)
    return int(np.asarray(rows).shape[0]), hashlib.sha256(b"".join(packed)).hexdigest()


def _qgpu104() -> np.ndarray:
    return corpus("qgpu/n104_k8_d11")["hx"]


def _late_frontier_fixture() -> np.ndarray:
    """Tripled fixture whose rank-supporting frontier only drops after batch one (weight ten, then nine)."""
    rank, block_cols = 14, 22
    rng = np.random.default_rng(4003)
    x_block = np.zeros((rank, block_cols), dtype=np.int8)
    x_block[:, :rank] = np.eye(rank, dtype=np.int8)
    x_block[:, rank:] = (rng.random((rank, block_cols - rank)) < 0.30).astype(np.int8)
    z_block = (rng.random((rank, block_cols)) < 0.30).astype(np.int8)
    return np.hstack([x_block, z_block, x_block ^ z_block]).astype(np.int8)


def _late_frontier_run(*, trials: int, threads: int):
    from autkit import find_low_weight_codewords

    matrix = _late_frontier_fixture()
    payload, rows = find_low_weight_codewords(
        matrix, threads=threads, low_weight_timeout_sec=0.0, timeout_sec=None, **_late_frontier_kwargs(trials)
    )
    return matrix, payload, rows


def _late_frontier_kwargs(trials: int) -> dict[str, object]:
    return {
        "low_weight_method": "random-ge",
        "tb": 3,
        "seed": 4,
        "trials": trials,
        "stab_trials": 20,
        "stab_target": 1_000_000,
        "low_weight_class_count": 0,
        "max_exhaustive_rows": 0,
        "max_vectors": 0,
        "engine_options": {"adaptive_weight_trials": False},
    }


@dataclass(frozen=True)
class ThreadParityCase:
    """One seeded deadline-free search whose result must not depend on `threads`."""

    matrix: Callable[[], np.ndarray]
    kwargs: dict[str, object]
    threads: tuple[int, ...] = (1, 2, 4, 10)
    stop_reason: str | None = None
    keys: tuple[str, ...] = ()
    ordered: bool = False


def _seeded(method: str, cc_walk: bool, **kwargs: object) -> dict[str, object]:
    return {
        "low_weight_method": method,
        "low_weight_class_count": 3,
        "max_exhaustive_rows": 0,
        "low_weight_params": {"geUpdate": "cc1"} if cc_walk else None,
        **kwargs,
    }


def _cc_walk(method: str, seed: int, trials: int, stab_trials: int, stab_target: int, class_count: int):
    return {
        "low_weight_method": method,
        "low_weight_params": {"geUpdate": "cc1"},
        "seed": seed,
        "trials": trials,
        "stab_trials": stab_trials,
        "stab_target": stab_target,
        "low_weight_class_count": class_count,
        "max_exhaustive_rows": 0,
    }


_MEMORY_LIMITS = (
    "native_row_store_memory_guard_rows",
    "stern_memory_plan_merged_row_capacity",
    "low_weight_accumulation_cap_rows",
)

THREAD_PARITY_CASES = {
    # With a trial budget, the class-atomic guard keeps the same rows at any thread count.
    "stern-evicting": ThreadParityCase(
        lambda: repo_code("affine_permutation/n1152_k580")["hx"],
        {
            "low_weight_method": "stern",
            "trials": 300,
            "low_weight_class_count": 30,
            "seed": 5,
            "memory_budget_mb": 64,
        },
        threads=(1, 4, 10, 10),
        stop_reason="trial-budget",
    ),
    # One seed yields the same rows and trial count in every lane.
    **{
        f"{method}{'-cc' if cc else ''}-trial-budget": ThreadParityCase(
            _qgpu104, _seeded(method, cc, trials=trials, stab_target=0, seed=9), stop_reason="trial-budget"
        )
        for method, cc, trials in (
            ("stern", False, 400),
            ("random-ge", False, 1200),
            ("stern", True, 3000),
            ("random-ge", True, 3000),
        )
    },
    # With a stability target, rows, trial count and stop reason agree.
    **{
        f"{method}{'-cc' if cc else ''}-stability": ThreadParityCase(
            _qgpu104,
            _seeded(method, cc, trials=200000, stab_trials=10, stab_target=1, seed=4),
            stop_reason="stability-target",
        )
        for method, cc in (("stern", False), ("random-ge", False), ("stern", True), ("random-ge", True))
    },
    # An explicit guard that cuts into the retained classes.
    "stern-explicit-guard": ThreadParityCase(
        _qgpu104,
        _seeded("stern", False, trials=200000, seed=29, memory_budget_mb=512, stab_trials=7, stab_target=1)
        | {"engine_options": {"memory_guard_rows": 56}},
        keys=_MEMORY_LIMITS,
    ),
    # A guard and capacity derived from a tight budget.
    **{
        f"{method}-budget": ThreadParityCase(
            _qgpu104,
            _seeded(method, False, trials=101, seed=29, memory_budget_mb=1) | {"low_weight_class_count": 4},
            keys=_MEMORY_LIMITS,
        )
        for method in ("stern", "random-ge")
    },
    # Short batches: a worker's CC walks are not in trial order.
    "random-ge-cc-short-batches": ThreadParityCase(
        lambda: np.random.default_rng(12).integers(0, 2, (12, 32), dtype=np.int8),
        _cc_walk("random-ge", 12, 200, 1, 0, 1),
        threads=(1, 2, 4, 4, 10),
    ),
    # A walk that stabilizes stops itself, not the other walks.
    "stern-cc-stabilizing-walk": ThreadParityCase(
        lambda: np.random.default_rng(1).integers(0, 2, (32, 90), dtype=np.int8),
        _cc_walk("stern", 1, 1000, 5, 1, 2),
        threads=(1, 2, 4, 4, 10),
    ),
    # A rank-supporting frontier that keeps moving after the first batch.
    "random-ge-late-rank-frontier": ThreadParityCase(
        _late_frontier_fixture,
        _late_frontier_kwargs(2000),
        threads=(1, 2, 4, 8),
        keys=("rank_frontier_weight", "rank_frontier_pruned_rows", "low_weight_batches_done"),
        ordered=True,
    ),
}


@pytest.mark.parametrize("name", sorted(THREAD_PARITY_CASES))
def test_seeded_low_weight_search_does_not_depend_on_thread_count(name: str) -> None:
    """Rows, trial count, stop reason and the case's payload fields agree at every thread count."""
    from autkit import find_low_weight_codewords

    case = THREAD_PARITY_CASES[name]
    matrix = case.matrix()
    outcomes = set()
    for threads in case.threads:
        payload, rows = find_low_weight_codewords(
            matrix, low_weight_timeout_sec=0.0, timeout_sec=None, threads=threads, **case.kwargs
        )
        if case.stop_reason is not None:
            assert payload["low_weight_stop_reason"] == case.stop_reason
        if name == "stern-evicting":
            assert int(payload["native_row_store_guard_pruned_rows"]) > 0
        outcomes.add(
            (
                *_row_set_digest(rows),
                _trials_done(payload),
                payload["low_weight_stop_reason"],
                tuple(payload.get(key) for key in case.keys),
                rows.tobytes() if case.ordered else b"",
            )
        )
    assert len(outcomes) == 1, outcomes


# ---------------------------------------------------------------------------
# Random-GE full-RREF lane: dispatch path x worker count.

RANDOM_GE_THREAD_COUNTS = (1, 2, 4, 8)
RANDOM_GE_TRIALS = 16


@dataclass(frozen=True)
class ParityCell:
    width: str
    bitslice64: bool
    tb: int
    class_count: int
    adaptive: bool
    fixed_schedule: bool
    seed: int
    frontier_sentinel: bool = False

    @property
    def name(self) -> str:
        return (
            f"{self.width}-{'bitslice' if self.bitslice64 else 'scalar'}-tb{self.tb}-class{self.class_count}-"
            f"{'adaptive' if self.adaptive else 'fixed-batches'}-{'schedule' if self.fixed_schedule else 'seeded'}"
            f"-seed{self.seed}"
        )


# A pairwise covering array over width (small, large), bitslice64, tb (1, 2,
# 3), class_count (0, 1, 3), adaptive, fixed_schedule and seed (1, 7, 101);
# the last cell makes a large-width bitslice lane a nonzero rank-frontier
# sentinel.
PAIRWISE_CELLS = (
    ParityCell("small", True, 3, 3, True, True, 7),
    ParityCell("large", False, 2, 1, False, False, 101),
    ParityCell("small", True, 1, 0, False, False, 1),
    ParityCell("large", False, 3, 0, True, True, 1),
    ParityCell("small", True, 2, 1, True, True, 101),
    ParityCell("large", False, 1, 3, False, False, 7),
    ParityCell("small", False, 3, 3, True, False, 101),
    ParityCell("large", True, 2, 0, False, True, 7),
    ParityCell("small", True, 1, 1, True, True, 1),
    ParityCell("large", False, 3, 1, False, False, 7),
    ParityCell("small", True, 2, 3, True, True, 1),
    ParityCell("large", False, 1, 0, False, False, 101),
    ParityCell("large", True, 1, 0, True, False, 101, frontier_sentinel=True),
)
# Deterministic payload fields compared across worker counts (timings and
# thread telemetry necessarily differ and are excluded).
CANONICAL_PAYLOAD_KEYS = (
    "accepted_rows_before_class_filter",
    "low_weight_batches_done",
    "low_weight_stable_batches",
    "low_weight_stop_reason",
    "low_weight_trials_done",
    "method",
    "rank_frontier_pruned_rows",
    "rank_frontier_weight",
    "rank_support_span_rank",
    "rank_supporting_weight_classes",
    "retained_weight_classes",
    "rows_v",
    "tb_weight_counts",
    "weight_counts",
)


def _random_ge_fixture(cell: ParityCell) -> np.ndarray:
    """A rank-certified binary (tb=1), symplectic (tb=2) or tripled (tb=3) fixture."""
    rank, block_cols, fixture_seed = (
        (8, {1: 24, 2: 14, 3: 9}, 7300) if cell.width == "small" else (12, {1: 48, 2: 24, 3: 18}, 9100)
    )
    rng = np.random.default_rng(fixture_seed + cell.tb)
    x_block = np.zeros((rank, block_cols[cell.tb]), dtype=np.int8)
    x_block[:, :rank] = np.eye(rank, dtype=np.int8)
    x_block[:, rank:] = (rng.random((rank, block_cols[cell.tb] - rank)) < 0.23).astype(np.int8)
    if cell.tb == 1:
        return x_block
    z_block = (rng.random((rank, block_cols[cell.tb])) < 0.23).astype(np.int8)
    blocks = [x_block, z_block] if cell.tb == 2 else [x_block, z_block, x_block ^ z_block]
    return np.hstack(blocks).astype(np.int8)


@pytest.mark.parametrize("cell", PAIRWISE_CELLS, ids=lambda cell: cell.name)
def test_random_ge_full_rref_has_repeat_and_thread_parity(tmp_path: Path, cell: ParityCell) -> None:
    """Fixed-work full-RREF runs repeat exactly and keep the same result at 1/2/4/8 workers."""
    pytest.importorskip("autkit._automorphism_native")
    from autkit.automorphism.generation_pipeline import _generate_low_weight_codewords_impl

    matrix = _random_ge_fixture(cell)
    schedule_path = None
    if cell.fixed_schedule:
        rng = np.random.default_rng(0xC0DE_0000 + cell.seed + matrix.shape[1])
        schedule_path = tmp_path / "schedule.txt"
        schedule_path.write_text(
            "".join(" ".join(map(str, rng.permutation(matrix.shape[1]))) + "\n" for _ in range(RANDOM_GE_TRIALS))
        )

    observations: dict[int, tuple[object, ...]] = {}
    for threads in RANDOM_GE_THREAD_COUNTS:
        repeats = []
        for repeat in range(2):
            payload, rows = _generate_low_weight_codewords_impl(
                matrix,
                tmp_dir=str(tmp_path / f"threads-{threads}-{repeat}"),
                low_weight_method="random-ge",
                tb=cell.tb,
                seed=cell.seed,
                trials=RANDOM_GE_TRIALS,
                low_weight_timeout_sec=0.0,
                stab_trials=8,
                stab_target=100,
                threads=threads,
                low_weight_class_count=cell.class_count,
                max_exhaustive_rows=0,
                max_vectors=0,
                engine_options={
                    "perm_schedule_path": None if schedule_path is None else str(schedule_path),
                    "bitslice64": cell.bitslice64,
                    "bitslice_min_cols": 1,
                    "adaptive_weight_trials": cell.adaptive,
                },
            )
            # Every full-RREF cell has an eight-trial batch, so each request through eight is the actual width.
            assert payload["effective_threads"] == threads
            assert payload["low_weight_stop_reason"] == "trial-budget"
            assert payload["low_weight_trials_done"] == RANDOM_GE_TRIALS
            assert payload["heuristic_ge_backend"] == "packed"
            assert ("bitslice64" in str(payload["method"])) is (cell.bitslice64 and matrix.shape[0] <= 64)
            assert rows.shape[0] == payload["rows_v"] > 0
            assert np.all(np.any(rows != 0, axis=1))
            assert len(row_set(rows)) == rows.shape[0], "native random-GE emitted duplicate rows"
            assert rows_are_in_original_rowspace(matrix, rows)
            if cell.frontier_sentinel:
                assert int(payload["rank_frontier_weight"]) > 0
                assert int(payload["rank_frontier_pruned_rows"]) > 0
            projection = {key: payload[key] for key in CANONICAL_PAYLOAD_KEYS}
            repeats.append((projection, row_set(rows), rows.tobytes()))
        assert repeats[0] == repeats[1], f"fixed-seed random-GE repeat diverged at {threads} workers"
        observations[threads] = repeats[0][:2]

    assert all(observation == observations[1] for observation in observations.values())


def test_random_ge_rank_frontier_keeps_advancing_after_the_first_batch() -> None:
    _matrix, single_batch, _ = _late_frontier_run(trials=20, threads=1)
    matrix, many_batches, rows = _late_frontier_run(trials=2000, threads=1)
    assert int(single_batch["low_weight_batches_done"]) == 1
    assert int(many_batches["low_weight_batches_done"]) > 50
    assert int(single_batch["rank_frontier_weight"]) > int(many_batches["rank_frontier_weight"]) > 0
    assert int(many_batches["rank_frontier_pruned_rows"]) > int(single_batch["rank_frontier_pruned_rows"])
    assert rows_are_in_original_rowspace(matrix, rows)
