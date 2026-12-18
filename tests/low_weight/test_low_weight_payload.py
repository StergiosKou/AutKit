"""Low-weight payload contracts: disclosure, validation levels, and method parameters."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _code_fixtures import _split_symp, golay24, hamming_parity, steane

from autkit import find_code_automorphisms, find_low_weight_codewords
from autkit._linalg.gf2_rref import (
    gf2_independent_packed_row_mask,
    gf2_independent_row_mask,
    gf2_rowspace_membership_mask,
    gf2_rref_pivots,
    gf2_rref_rows,
)
from autkit._linalg.packing import PackedRows
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import low_weight_feed, native_runtime, search_options
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.bindings import _runtime as binding_runtime
from autkit.low_weight import _low_weight_common as _lwc
from autkit.low_weight import finalization as _fin
from autkit.low_weight import stern_ge_low_weight as sge
from autkit.low_weight._low_weight_common import (
    LOW_WEIGHT_AUXILIARY_VIEW_KEYS,
    LOW_WEIGHT_VALIDATION_LEVELS,
    VALIDATION_CERTIFIED,
    VALIDATION_TRUSTED_STORE,
    attach_diagnostics_level,
    attach_low_weight_objective,
    require_certified_validation,
    resolve_validation,
)
from autkit.low_weight.exceptions import LowWeightValidationError
from autkit.low_weight.finalization import LOW_WEIGHT_DIAGNOSTICS_LEVELS, low_weight_objective, resolve_diagnostics
from autkit.low_weight.method_params import canonicalize_method_params
from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight
from autkit.quantum import codeword_store
from autkit.runtime import matrix_runtime_io, runtime_paths
from autkit.runtime.matrix_runtime_io import read_native_matrix

# Payload-for-payload comparisons must not see the RAM-derived budget drift.
# Default memory budgets follow free RAM; hold them fixed for every comparison here.
pytestmark = pytest.mark.usefixtures("pinned_memory_budget")

requires_native_binding = pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(),
    reason="requires the automorphisms nanobind extension",
)

_STERN_SMALL = {"p1": 1, "p2": 1, "window": 8}
_RG = dict(low_weight_method="random-ge", max_exhaustive_rows=0, stab_target=0, threads=1)
_ST = dict(low_weight_method="stern", max_exhaustive_rows=0, stab_target=0, threads=1)

# Rank 6 over 20 flat columns: several distinct positive weight classes, so a
# class prefix, a rank-supporting frontier, and the auxiliary views differ.
FLAT = np.concatenate(
    [np.eye(6, dtype=np.int8), (np.random.default_rng(2027).integers(0, 2, size=(6, 14)) & 1).astype(np.int8)], axis=1
)

# Block-major [X | Z] over 6 qubits: the headline is Pauli block support and
# the Hamming view is a genuinely different reduction.
PAULI = np.zeros((6, 12), dtype=np.int8)
for _i, _cols in enumerate(((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (0, 6))):
    PAULI[_i, list(_cols)] = 1

# Steane [[7,1,3]] as a tripled [X | Z | X+Z] QPCM with pure CSS rows.
_STEANE = hamming_parity(3)
_CSS_X = np.vstack([_STEANE, np.zeros_like(_STEANE)])
_CSS_Z = np.vstack([np.zeros_like(_STEANE), _STEANE])
CSS_TRIPLED = np.hstack([_CSS_X, _CSS_Z, _CSS_X ^ _CSS_Z]).astype(np.int8)

_SMALL = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.int8)


def _matrix() -> np.ndarray:
    return np.random.default_rng(20260725).integers(0, 2, size=(24, 64), dtype=np.int8)


def _tb_matrix(tb: int, *, seed: int) -> np.ndarray:
    symplectic = np.random.default_rng(seed).integers(0, 2, size=(24, 64), dtype=np.int8)
    if tb == 2:
        return symplectic
    return np.concatenate([symplectic, symplectic[:, :32] ^ symplectic[:, 32:]], axis=1)


def _random_matrix(rows: int, cols: int, *, seed: int = 7) -> np.ndarray:
    tail = (np.random.default_rng(seed).integers(0, 2, size=(rows, cols - rows)) & 1).astype(np.int8)
    return np.concatenate([np.eye(rows, dtype=np.int8), tail], axis=1)


def _wide() -> np.ndarray:
    """Rank 200 over 800 columns: the frontier needs many classes, so the store holds surplus."""
    return _random_matrix(200, 800)


def _path_code(m: int) -> np.ndarray:
    """`m x (m+1)`, row `i` = `e_i + e_{i+1}`: the minimum class alone holds C(m+1, 2) words."""
    generator = np.zeros((m, m + 1), dtype=np.int8)
    for index in range(m):
        generator[index, index : index + 2] = 1
    return generator


def _digest(rows: object) -> str:
    dense = rows.dense() if isinstance(rows, PackedRows) else rows
    return hashlib.sha256(np.ascontiguousarray(dense, dtype=np.int8).tobytes()).hexdigest()


def _counts(mapping: object) -> dict[int, int]:
    assert isinstance(mapping, dict)
    return {int(key): int(value) for key, value in mapping.items()}


def _run(matrix: np.ndarray, **kwargs: Any) -> dict[str, object]:
    payload, _rows = find_low_weight_codewords(matrix, seed=11, **kwargs)
    return payload


def _generate(matrix: np.ndarray, tmp_path: Path, **kwargs: object) -> tuple[dict[str, object], np.ndarray]:
    return find_low_weight_codewords(matrix, tmp_dir=str(tmp_path), trials=64, threads=1, seed=5, **kwargs)


@pytest.fixture
def timeline_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTKIT_LW_TIMELINE", "1")


# ---------------------------------------------------------------------------
# Search timeline: monotone, decimated, and never a change to the result
# ---------------------------------------------------------------------------


def test_random_ge_timeline_is_monotone_and_its_final_sample_is_exact(timeline_enabled: None) -> None:
    payload, _ = find_low_weight_codewords(
        _matrix(),
        **_RG,
        trials=256,
        stab_trials=8,
        low_weight_class_count=2,
        engine_options={"memory_guard_rows": 100_000},
    )
    assert payload["low_weight_stop_reason"] == "trial-budget"
    timeline = payload["search_timeline"]
    assert timeline["recall_eligible"] is True
    assert timeline["raw_retained_insert_events"] > 128 and timeline["decimation_passes"] > 0
    samples = timeline["samples"]
    assert len(samples) <= timeline["sample_cap"] == 128
    for prev, cur in zip(samples, samples[1:]):
        for key in ("t_ns", "evaluations", "discovery_rank"):
            assert cur[key] >= prev[key]
        assert int(cur["retained_store_rank"]) <= int(cur["discovery_rank"])
        current = _counts(cur["class_counts"])
        assert all(current.get(w, 0) >= c for w, c in _counts(prev["class_counts"]).items())
    assert samples[-1]["evaluations"] == 256
    final = _counts(samples[-1]["class_counts"])
    counts = _counts(payload["weight_counts"])
    assert all(final[int(w)] == counts[int(w)] for w in payload["retained_weight_classes"])


def test_timeline_default_off_preserves_search_result(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = dict(
        **_RG, trials=32, stab_trials=8, low_weight_class_count=2, engine_options={"memory_guard_rows": 100_000}
    )
    monkeypatch.delenv("AUTKIT_LW_TIMELINE", raising=False)
    payload_off, rows_off = find_low_weight_codewords(_matrix(), **kwargs)
    monkeypatch.setenv("AUTKIT_LW_TIMELINE", "1")
    payload_on, rows_on = find_low_weight_codewords(_matrix(), **kwargs)
    assert payload_off["timeline_collection_enabled"] is False
    assert "search_timeline" not in payload_off and "search_timelines" not in payload_off
    assert payload_on["search_timeline"]["collection_enabled"] is True
    assert payload_off["weight_counts"] == payload_on["weight_counts"]
    assert _digest(rows_off) == _digest(rows_on)


def test_one_thread_stern_timeline_stamps_rows_when_found(timeline_enabled: None) -> None:
    """Stern on one thread runs in rounds merged at their end, but its timeline records each row when it is found."""
    golay = np.asarray(golay24(), dtype=np.int8)
    payload, _ = find_low_weight_codewords(
        golay,
        low_weight_method="stern",
        completion_mode="off",
        low_weight_class_count=2,
        tb=1,
        seed=1,
        threads=1,
    )
    timeline = payload["search_timeline"]
    assert timeline["recall_eligible"] is True
    first = timeline["first_retained_by_weight"]["8"]
    # The search's round is stab_trials (40) evaluations: a merge-time stamp would be at 41.
    assert first["evaluations"] < 40
    last = timeline["last_retained_by_weight"]["8"]
    assert last["count"] == 759 and last["t_ns"] >= first["t_ns"]


def test_one_thread_stern_timeline_past_the_store_capacity_records_each_row_once(timeline_enabled: None) -> None:
    """[I39 | 1] fills a 4 MiB store with its 741 weight-2 words: rows the full store refuses are recorded once, and
    the timeline, which no longer describes the store, is not decision-grade."""
    matrix = np.hstack([np.eye(39, dtype=np.int8), np.ones((39, 1), dtype=np.int8)])
    payload, rows = find_low_weight_codewords(
        matrix,
        low_weight_method="stern",
        seed=7,
        threads=1,
        trials=64,
        memory_budget_mb=4,
        max_exhaustive_rows=0,
        low_weight_params={"p1": 1, "p2": 1, "pruneByBest": False},
        engine_options={"memory_guard_rows": 180},
    )
    assert payload["low_weight_stop_reason"] == "memory-budget"
    timeline = payload["search_timeline"]
    assert timeline["recall_eligible"] is False
    assert len(rows) <= timeline["last_retained_by_weight"]["2"]["count"] <= 741


def test_multi_seed_timeline_is_recall_ineligible(timeline_enabled: None) -> None:
    payload, _ = find_low_weight_codewords(
        _matrix(),
        low_weight_method="stern",
        max_exhaustive_rows=0,
        trials=4,
        stab_trials=2,
        stab_target=0,
        threads=3,
        low_weight_class_count=1,
        low_weight_params=_STERN_SMALL,
        engine_options={"memory_guard_rows": 321, "stern_seed_count": 3},
    )
    assert payload["search_timeline_scope"] == "per-seed"
    assert len(payload["search_timelines"]) == 3
    assert all(item["recall_eligible"] is False for item in payload["search_timelines"])


def test_external_guard_makes_trace_ineligible(timeline_enabled: None) -> None:
    payload, _ = find_low_weight_codewords(
        _matrix(),
        **_ST,
        trials=8,
        stab_trials=4,
        max_vectors=0,
        low_weight_class_count=2,
        low_weight_params=_STERN_SMALL,
        engine_options={"stern_seed_count": 1, "memory_guard_rows": 2},
    )
    assert payload["native_row_store_guard_pruned_rows"] > 0
    assert payload["search_timeline"]["recall_eligible"] is False
    assert payload["search_timeline"]["retained_store_rank_eligible"] is False


@pytest.mark.parametrize(("tb", "expected"), [(2, "block-support-tb2"), (3, "tripled")])
def test_native_trace_is_a_lower_bound_on_the_retained_classes(tb: int, expected: str, timeline_enabled: None) -> None:
    """The trace precedes verification and frontier retention, so it can only undercount."""
    payload, _ = sge.run_stern_low_weight(
        _tb_matrix(tb, seed=17),
        params={"p1": 1, "p2": 1, "window": 6},
        seed=7,
        seed_count=1,
        trials=8,
        stab_trials=4,
        stab_target=0,
        threads=1,
        max_vectors=0,
        low_weight_class_count=1,
        tb=tb,
    )
    assert payload["lw_search_representation"] == expected
    final = _counts(payload["search_timeline"]["samples"][-1]["class_counts"])
    retained = _counts(payload["tb_weight_counts"])
    overlap = set(final) & set(retained)
    assert overlap and all(final[w] <= retained[w] for w in overlap)


# ---------------------------------------------------------------------------
# Capacity, eviction, and the memory budget
# ---------------------------------------------------------------------------


def test_random_ge_guard_evicts_heaviest_classes_deterministically(timeline_enabled: None) -> None:
    common = dict(**_RG, trials=256, stab_trials=8, low_weight_class_count=2)
    results = [
        find_low_weight_codewords(_matrix(), **common, engine_options={"memory_guard_rows": 40}) for _ in range(2)
    ]
    for payload, _rows in results:
        # Reaching the guard evicts the heaviest whole classes; the search runs on.
        assert payload["low_weight_stop_reason"] == "trial-budget"
        assert payload["low_weight_accumulation_cap_rows"] == 40
        assert payload["low_weight_accumulation_cap_source"] == "memory_guard_rows"
        assert payload["low_weight_accumulated_rows_at_stop"] <= 40
        assert payload["low_weight_accumulation_cap_hit"] is False
        assert payload["low_weight_memory_guard_evicted_rows"] > 0
        assert max(_counts(payload["weight_counts"])) < payload["low_weight_memory_guard_reject_weight"]
        assert "reserve_vector_rows_role" not in payload
        assert payload["search_timeline"]["recall_eligible"] is False
    (payload_a, rows_a), (payload_b, rows_b) = results
    assert payload_a["low_weight_trials_done"] == payload_b["low_weight_trials_done"]
    assert _digest(rows_a) == _digest(rows_b)
    with pytest.raises(ValueError, match="reserve_vector_rows"):
        find_low_weight_codewords(_matrix(), **common, engine_options={"reserve_vector_rows": 0})


def test_capacity_below_seed_rows_is_exact_and_incomplete(timeline_enabled: None) -> None:
    payload, _ = find_low_weight_codewords(
        _matrix(), **_RG, trials=64, stab_trials=8, low_weight_class_count=2, engine_options={"memory_guard_rows": 3}
    )
    # Heavier seed classes are evicted whole; the stop comes when one class fills the capacity.
    assert payload["low_weight_stop_reason"] == "vector-cap"
    assert payload["low_weight_trials_done"] == 0
    assert payload["low_weight_accumulated_rows_at_stop"] <= 3
    assert payload["low_weight_accumulation_cap_hit"] is True
    assert payload["search_timeline"]["recall_eligible"] is False


@pytest.mark.parametrize("guard", [321, 0])
def test_stern_class_evicting_guard_sits_below_the_planned_capacity(guard: int) -> None:
    payload, _ = find_low_weight_codewords(
        _matrix(),
        **_ST,
        trials=4,
        stab_trials=2,
        low_weight_class_count=1,
        low_weight_params=_STERN_SMALL,
        engine_options={"stern_seed_count": 1, "memory_guard_rows": guard},
    )
    assert payload["params"]["memoryGuardRows"] == guard
    capacity = int(payload["stern_memory_plan_merged_row_capacity"])
    placed = int(payload["native_row_store_memory_guard_rows"])
    # An explicit guard is placed as given with an eighth more capacity behind it,
    # when the budget admits that; otherwise the guard sits an eighth below the capacity.
    if guard and capacity >= guard + guard // 8:
        assert placed == guard
    else:
        assert 0 < placed == (min(guard, capacity - capacity // 8) if guard else capacity - capacity // 8)


def test_automatic_exhaustive_memory_refusal_downgrades_to_random_ge() -> None:
    # The [4095, 12] simplex code: every nonzero word has weight 2048, so the one
    # retained class is the whole rowspace and outgrows the budget once counted.
    m = 12
    matrix = ((np.arange(1, 1 << m)[None, :] >> np.arange(m)[:, None]) & 1).astype(np.int8)
    payload, rows = find_low_weight_codewords(
        matrix,
        low_weight_method="random-ge",
        max_exhaustive_rows=21,
        max_vectors=0,
        trials=2,
        stab_trials=1,
        stab_target=0,
        low_weight_class_count=0,
        threads=1,
        memory_budget_mb=8,
        engine_options={"exhaustive_lazy_unpack": False},
    )
    assert rows.shape[1] == matrix.shape[1]
    assert payload["heuristic_ge_backend"] != "exhaustive"
    assert payload["exhaustive_preflight_feasible"] is False
    assert payload["exhaustive_skipped_reason"] == "memory-budget"
    assert payload["exhaustive_memory_bytes_estimate"] > payload["exhaustive_memory_budget_bytes"]


def test_default_native_memory_budget_is_finite_before_the_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTKIT_MEMORY_BUDGET_MB", "128")
    payload, _rows = find_low_weight_codewords(
        np.eye(4, dtype=np.int8),
        max_exhaustive_rows=0,
        trials=1,
        stab_trials=1,
        stab_target=0,
        threads=1,
        decompose=False,  # the whole code's own plan
    )
    assert payload["memory_budget_requested_mb"] == 0
    assert payload["memory_budget_bytes"] == 128 << 20
    assert payload["memory_budget_source"] == "default-safety-cap"
    assert payload["native_params"]["memoryBudgetMb"] == 128


@requires_native_binding
def test_memory_budget_refusal_names_its_reason_in_the_payload() -> None:
    """An infeasible plan is refused before any search work, and says why."""
    argv = ["--backend", "none", "--seed", "11", "--max-exhaustive-rows", "0", "--trials", "4"]
    argv += ["--stab-trials", "4", "--stab-target", "0", "--threads", "2", "--lw-mode", "random-ge"]
    argv += ["--memory-budget-mb", "1"]
    raw, _vectors = native_runtime._automorphism_native.run_native_low_weight_binary(
        matrix_runtime_io.matrix_binary_blob(_wide()).tobytes(), argv
    )
    assert raw["status"] == "error"
    assert raw["heuristic_memory_preflight_feasible"] is False
    assert raw["heuristic_memory_refusal_reason"] == "memory-budget"
    assert int(raw["heuristic_memory_fixed_bytes"]) > int(raw["memory_budget_bytes"])
    # Refusal is an admission decision: only the calling thread ran.
    assert raw["effective_threads"] == 1


# ---------------------------------------------------------------------------
# Stop reasons and their refinement
# ---------------------------------------------------------------------------

_CAP_RUN = dict(
    low_weight_method="random-ge",
    max_exhaustive_rows=0,
    trials=2_000,
    stab_trials=16,
    stab_target=0,
    threads=2,
    low_weight_timeout_sec=20.0,
    max_vectors=0,
)


def test_reaching_the_guard_evicts_heavy_classes_instead_of_stopping() -> None:
    payload = _run(_wide(), **_CAP_RUN, low_weight_class_count=0, engine_options={"memory_guard_rows": 1_000})
    assert payload["low_weight_stop_reason"] == "trial-budget"
    assert payload["low_weight_accumulation_cap_hit"] is False
    assert int(payload["low_weight_memory_guard_evicted_rows"]) > 0
    assert int(payload["low_weight_accumulated_rows_at_stop"]) <= 1_000
    assert max(_counts(payload["weight_counts"])) < int(payload["low_weight_memory_guard_reject_weight"])
    # The evicted classes were heavier than the spanning frontier.
    assert payload["rank_support_span_rank"] == 200


def test_saturated_rank_frontier_is_distinguished_from_a_truncated_answer() -> None:
    """One class larger than the cap: the same terminal, two different results."""
    options = {"memory_guard_rows": 1_000}
    frontier = _run(_path_code(200), **_CAP_RUN, low_weight_class_count=0, engine_options=options)
    closure = _run(_path_code(200), **_CAP_RUN, low_weight_class_count=1, engine_options=options)
    assert frontier["low_weight_stop_reason"] == closure["low_weight_stop_reason"] == "vector-cap"
    # The caller asked for no vector cap; the source names the real owner.
    assert frontier["low_weight_accumulation_cap_components"]["max_vectors_rows"] == 0
    assert frontier["low_weight_accumulation_cap_source"] == "memory_guard_rows"
    assert frontier["rank_support_span_rank"] == 200
    assert frontier["low_weight_stop_detail"] == "rank-frontier-saturated"
    assert closure["low_weight_stop_detail"] == "accumulation-cap-truncated"


def test_a_hard_max_vectors_truncation_is_never_reported_as_saturation() -> None:
    payload = _run(_wide(), **{**_CAP_RUN, "max_vectors": 40}, low_weight_class_count=0)
    assert payload["low_weight_accumulation_cap_source"] == "max_vectors"
    assert payload["rank_support_span_rank"] < 200
    assert int(payload["low_weight_memory_guard_evicted_rows"]) > 0
    assert int(payload["low_weight_accumulated_rows_at_stop"]) <= 40
    assert payload["low_weight_stop_detail"] != "rank-frontier-saturated"


def test_non_capacity_terminals_carry_no_refinement() -> None:
    payload = _run(
        _random_matrix(60, 240),
        **{**_CAP_RUN, "trials": 64, "stab_trials": 8, "threads": 1},
        engine_options={"memory_guard_rows": 100_000},
    )
    assert payload["low_weight_stop_reason"] == "trial-budget"
    assert payload["low_weight_stop_detail"] == "not-applicable"


@requires_native_binding
def test_stop_detail_reaches_the_rank_frontier_saturation() -> None:
    payload = _run(
        _path_code(200),
        **_CAP_RUN,
        low_weight_class_count=0,
        engine_options={"memory_guard_rows": 1_000},
    )
    assert payload["low_weight_stop_reason"] == "vector-cap"
    assert payload["low_weight_stop_detail"] == "rank-frontier-saturated"


def _stern(matrix: np.ndarray, **kwargs: Any) -> dict[str, object]:
    payload, _rows = sge.run_stern_low_weight(matrix, seed=11, threads=1, max_vectors=0, **kwargs)
    return payload


def test_the_stern_capacity_terminal_carries_the_same_refinement_vocabulary() -> None:
    """`memory-budget` is Stern's capacity terminal and is refined exactly like `vector-cap`."""
    evicting = _stern(
        _random_matrix(120, 480),
        trials=20_000,
        low_weight_class_count=0,
        memory_budget_mb=2,
    )
    assert evicting["low_weight_stop_reason"] == "trial-budget"
    assert evicting["stern_memory_capacity_reached"] is False
    assert int(evicting["native_row_store_guard_pruned_rows"]) > 0
    assert evicting["rank_support_span_rank"] == 120

    saturated = _stern(
        _path_code(200),
        trials=20_000,
        low_weight_class_count=0,
        memory_budget_mb=1,
    )
    assert saturated["low_weight_stop_reason"] == "memory-budget"
    assert saturated["stern_memory_capacity_reached"] is True
    assert saturated["low_weight_stop_detail"] == "rank-frontier-saturated"

    truncated = _stern(
        _path_code(200),
        trials=200_000,
        low_weight_class_count=1,
        memory_budget_mb=1,
    )
    assert truncated["low_weight_stop_reason"] == "memory-budget"
    # The minimum class holds C(201, 2) = 20100 codewords; the store stopped short.
    assert int(truncated["rows_v"]) < 20_100
    assert truncated["low_weight_stop_detail"] == "accumulation-cap-truncated"

    plain = _stern(_random_matrix(60, 240), trials=64, low_weight_class_count=0)
    # An absent value would read as "predates the field": say not-applicable.
    assert plain["low_weight_stop_reason"] == "trial-budget"
    assert plain["low_weight_stop_detail"] == "not-applicable"


def test_unbounded_trial_budget_is_disclosed_as_the_effective_one() -> None:
    payload, _rows = find_low_weight_codewords(
        _SMALL[:2],
        low_weight_method="stern",
        completion_mode="off",
        threads=1,
        max_vectors=0,
        low_weight_class_count=1,
        low_weight_timeout_sec=0.2,
        # Without the default saturation stop the search runs to its cutoff.
        low_weight_params={"saturationTarget": 0.0},
    )
    effective = int(payload["params"]["iterCount"])
    assert effective == sge.STERN_UNBOUNDED_ITER_COUNT
    assert payload["trials"] == payload["low_weight_budget"]["trials"] == effective
    assert payload["low_weight_stop_reason"] == "timeout"
    assert payload["result_truncated"] is True


@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize("class_count", [0, 2])
def test_no_lane_returns_the_zero_vector_on_an_exhaustively_enumerated_code(
    tmp_path: Path, method: str, class_count: int
) -> None:
    """The zero vector is not a codeword any lane reports, whether enumerated or searched."""
    small = np.random.default_rng(5).integers(0, 2, size=(10, 24), dtype=np.int8)
    for matrix in (small, np.zeros((2, 6), dtype=np.int8)):
        payload, rows = find_low_weight_codewords(
            matrix, low_weight_method=method, max_exhaustive_rows=21, low_weight_class_count=class_count, threads=4
        )
        assert bool(np.all(np.asarray(rows).any(axis=1))), payload["weight_counts"]
        assert "0" not in payload["weight_counts"]
    steane_symplectic = _split_symp(*steane())
    steane_tripled = np.hstack([steane_symplectic, steane_symplectic[:, :7] ^ steane_symplectic[:, 7:]])
    for representation in ("tripled", "symplectic", "css-split", "lc-css-split"):
        dump = tmp_path / f"{method}-{class_count}-{representation}.bmat"
        payload = find_automorphisms(
            steane_tripled,
            backend="none",
            tb=3,
            low_weight_method=method,
            low_weight_representation=representation,
            low_weight_class_count=class_count,
            max_exhaustive_rows=21,
            threads=4,
            max_generators=0,
            engine_options={"dump_vectors_path": str(dump)},
        )
        rows = np.atleast_2d(read_native_matrix(str(dump)))
        assert bool(np.all(rows.any(axis=1))), (representation, payload.get("weight_counts"))


@pytest.mark.parametrize("shape", [(1, 4), (2, 0)])
def test_zero_rank_run_does_not_claim_work(shape: tuple[int, int]) -> None:
    for method in ("random-ge", "stern"):
        payload, rows = find_low_weight_codewords(np.zeros(shape, dtype=np.int8), low_weight_method=method, threads=1)
        assert payload["status"] == "ok" and rows.shape == (0, shape[1]), method
    # Stern (the last run) reports that it skipped the search.
    assert payload["low_weight_used"] is False
    assert payload["low_weight_skipped_reason"] == "zero-rank or zero-column matrix"
    assert "trials" not in payload and "low_weight_budget" not in payload


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stab_trials", [2, 4, 16])
def test_stab_trials_does_not_bound_random_ge_workers(stab_trials: int) -> None:
    """Trials are dispatched in units wider than one stability batch, so every worker runs."""
    payload = _run(
        _random_matrix(60, 240),
        low_weight_method="random-ge",
        max_exhaustive_rows=0,
        trials=2_000,
        stab_trials=stab_trials,
        stab_target=0,
        threads=8,
        low_weight_timeout_sec=10.0,
    )
    assert payload["requested_threads"] == 8
    assert payload["effective_threads"] == 8


def test_thread_shortfall_comes_from_the_trial_budget() -> None:
    payload = _run(
        _random_matrix(60, 240),
        low_weight_method="random-ge",
        max_exhaustive_rows=0,
        trials=3,
        stab_trials=40,
        stab_target=0,
        threads=8,
        low_weight_timeout_sec=10.0,
    )
    assert payload["effective_threads"] == 3
    assert payload["low_weight_stop_reason"] == "trial-budget"


@requires_native_binding
def test_effective_threads_report_the_executed_workers() -> None:
    payload = _run(
        _random_matrix(60, 240),
        low_weight_method="random-ge",
        max_exhaustive_rows=0,
        trials=2_000,
        stab_trials=2,
        stab_target=0,
        threads=8,
        low_weight_timeout_sec=10.0,
    )
    assert payload["effective_threads"] == 8


@pytest.mark.parametrize(
    ("mode", "native_key", "threads"),
    [("random-ge", "threads", 0), ("stern", "nThreads", 0), ("random-ge", "threads", 2), ("stern", "nThreads", 2)],
)
def test_requested_threads_is_the_raw_request_and_matches_the_native_echo(
    mode: str, native_key: str, threads: int
) -> None:
    """Symbolic 0 stays 0: the engines resolve it, and `effective_threads` reports execution."""
    payload, _rows = find_low_weight_codewords(
        _SMALL, low_weight_method=mode, threads=threads, trials=8, low_weight_class_count=1, max_exhaustive_rows=0
    )
    assert int(payload["requested_threads"]) == threads == int(payload["native_params"][native_key])


# ---------------------------------------------------------------------------
# Objective: the target is stated, never certified
# ---------------------------------------------------------------------------

OBJECTIVE_BY_CLASS_COUNT = ((0, "rank-frontier"), (1, "minimum-class"), (3, "lowest-q-classes"))


def test_objective_vocabulary_and_withholding() -> None:
    assert [low_weight_objective(count) for count, _ in OBJECTIVE_BY_CLASS_COUNT] == [
        name for _, name in OBJECTIVE_BY_CLASS_COUNT
    ]
    assert {low_weight_objective(count) for count in range(2, 12)} == {"lowest-q-classes"}
    # A payload with no (or a malformed bool) class count must not inherit the default objective.
    for payload, expected in (
        ({"rows_v": 0}, None),
        ({"low_weight_class_count": True}, None),
        ({"low_weight_class_count": 2}, "lowest-q-classes"),
    ):
        attach_low_weight_objective(payload)
        assert payload.get("objective") == expected


@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize(("class_count", "objective"), OBJECTIVE_BY_CLASS_COUNT)
def test_engines_report_the_requested_objective(tmp_path: Path, class_count: int, objective: str, method: str) -> None:
    # A zero threshold keeps both engines on their own kernels.
    common = {"low_weight_method": method, "low_weight_class_count": class_count, "max_exhaustive_rows": 0}
    binding, _ = _generate(FLAT, tmp_path, **common)
    assert binding["low_weight_class_count"] == class_count
    assert binding["objective"] == objective


@pytest.mark.parametrize(("class_count", "objective"), OBJECTIVE_BY_CLASS_COUNT)
def test_search_cutoff_states_the_objective_without_claiming_it(class_count: int, objective: str) -> None:
    payload, _rows = run_stern_low_weight(
        FLAT,
        trials=64,
        threads=1,
        seed=5,
        stab_target=0,
        low_weight_class_count=class_count,
        low_weight_timeout_sec=1e-6,
    )
    assert payload["status"] == "ok"
    assert payload["objective"] == objective
    if payload["low_weight_stop_reason"] == "timeout":
        assert payload["low_weight_timeout_status"] == "search-cutoff"
        assert payload.get("completion_exact") is not True
        assert payload["low_weight_class_complete"] is False


def test_objective_names_the_target_and_never_certifies_it(tmp_path: Path) -> None:
    heuristic, _ = _generate(FLAT, tmp_path, low_weight_method="stern", completion_mode="off")
    assert heuristic["objective"] == "rank-frontier"
    assert heuristic["completion_policy"] == "off"
    assert heuristic.get("completion_exact") is not True
    completed, _ = _generate(FLAT, tmp_path, low_weight_method="stern")
    assert completed["objective"] == "rank-frontier"
    assert completed["completion_exact"] is True


# ---------------------------------------------------------------------------
# Weight-class reporting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"0": 5, "2": 3, "4": 1}, [2, 4]),
        ({"2": 0, "3": 4}, [3]),
        ({"5": 1, "1": 2, "0": 9}, [1, 5]),
        ({"x": 1, "2": 1}, [2]),
    ],
)
def test_weight_classes_list_reports_sorted_positive_classes(counts: dict[str, int], expected: list[int]) -> None:
    assert _fin._weight_classes_list(counts) == expected


def test_attach_report_excludes_zero_class_but_keeps_zero_count() -> None:
    vectors = np.asarray([[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.int8)
    payload = _fin._attach_low_weight_vector_report({}, vectors)
    assert payload["low_weight_output_weight_counts"].get("0") == 1
    assert payload["low_weight_output_weight_classes"] == [2, 4]
    assert payload["low_weight_output_rows"] == 3


def test_random_ge_payload_reports_observed_min_and_max_weight() -> None:
    payload, rows = find_low_weight_codewords(
        _SMALL, low_weight_method="random-ge", trials=32, stab_trials=4, stab_target=2, threads=1, max_vectors=0
    )
    weights = np.sum(rows, axis=1, dtype=np.int64)
    assert (payload["min_weight"], payload["max_weight"]) == (int(weights.min()), int(weights.max()))


def test_completed_span_key_is_false_when_no_completion_ran_despite_full_span() -> None:
    """Identical rows and span; the flag turns only on whether a completion pass ran."""
    rows = [np.array([1, 0, 0, 0], dtype=np.int8), np.array([0, 1, 0, 0], dtype=np.int8)]
    basis = np.array(rows, dtype=np.int8)

    def run(completion_rank: int) -> tuple[bool, int]:
        _classes, flag, span = _fin._retained_low_weight_classes_for_rows(
            rows,
            [1, 1],
            class_count=1,
            input_rank=2,
            cols=4,
            basis=basis,
            completion_rank=completion_rank,
            completion_combination_limit=None,
            weight_metric="hamming",
            tb=1,
        )
        return bool(flag), int(span)

    assert run(0) == (False, 2)
    assert run(4) == (True, 2)


# ---------------------------------------------------------------------------
# Validation levels: `standard` is a fusion around the same rowspace check
# ---------------------------------------------------------------------------

_VOLATILE_PAYLOAD_KEYS = frozenset(
    [
        "validation_level",
        "cpp_wall_time_sec",
        "wall_time_sec",
        "elapsed_sec",
        "native_search_sec",
        "native_drain_sec",
        "completion_seconds",
        "search_seconds",
        "low_weight_seconds",
        # The epoch lane's share of worker time no stream ran: a wall-clock measurement.
        "stern_round_idle_share",
    ]
)


def _comparable(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if key not in _VOLATILE_PAYLOAD_KEYS}


def _random_generator(rng: np.random.Generator, *, rows: int, block_cols: int, tb: int, density: float) -> np.ndarray:
    if tb == 3:
        x = (rng.random((rows, block_cols)) < density).astype(np.int8)
        z = (rng.random((rows, block_cols)) < density).astype(np.int8)
        return np.hstack((x, z, x ^ z)).astype(np.int8)
    return (rng.random((rows, block_cols * tb)) < density).astype(np.int8)


def _basis_and_pivots(generator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    basis = gf2_rref_rows(generator)
    return basis, gf2_rref_pivots(basis)


def _candidate_block(rng: np.random.Generator, basis: np.ndarray, count: int) -> np.ndarray:
    index = rng.integers(0, int(basis.shape[0]), size=(count, 3))
    return (basis[index[:, 0]] ^ basis[index[:, 1]] ^ basis[index[:, 2]]).astype(np.int8)


def _finish_kwargs(basis: np.ndarray, cols: int, candidate_rows: int, tb: int = 1) -> dict[str, object]:
    return dict(
        basis=basis,
        cols=cols,
        rank=int(basis.shape[0]),
        class_count=0,
        completion_rank=0,
        completion_combination_limit=0,
        max_vectors_eff=0,
        tb_eff=tb,
        candidate_rows=candidate_rows,
    )


def test_validation_levels_are_a_closed_vocabulary_and_default_to_certified() -> None:
    assert LOW_WEIGHT_VALIDATION_LEVELS == (VALIDATION_CERTIFIED, VALIDATION_TRUSTED_STORE)
    assert resolve_validation(None) == VALIDATION_CERTIFIED
    for spelling in ("skip", "off", "trusted", "standard", "  Certified "):
        with pytest.raises(ValueError, match="unknown validation"):
            resolve_validation(spelling)
    generator = _random_generator(np.random.default_rng(9), rows=10, block_cols=40, tb=1, density=0.15)
    payload, _rows = find_low_weight_codewords(generator, low_weight_method="stern", trials=200)
    assert payload["validation_level"] == VALIDATION_CERTIFIED


@pytest.mark.parametrize("tb", [1, 2, 3])
@pytest.mark.parametrize("class_count", [0, 1, 2])
@pytest.mark.parametrize("weight_metric", [None, "hamming", "block-support"])
def test_dense_transport_reproduces_packed_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch, tb: int, class_count: int, weight_metric: str | None
) -> None:
    rng = np.random.default_rng(1000 + tb * 17 + class_count * 3 + len(str(weight_metric)))
    generator = _random_generator(rng, rows=8, block_cols=24, tb=tb, density=0.18)
    if not generator.any():
        pytest.skip("degenerate generator")
    kwargs: dict[str, Any] = dict(
        seed=3,
        seed_count=2,
        trials=100,
        low_weight_timeout_sec=0.0,
        threads=1,
        tb=tb,
        low_weight_class_count=class_count,
        weight_metric=weight_metric,
    )
    packed_payload, packed_rows = run_stern_low_weight(generator, **kwargs)
    real_runner = sge._run_stern_ge_cpp

    def dense_runner(matrix: object, **runner_kwargs: Any) -> tuple[dict[str, object], np.ndarray]:
        payload, rows = real_runner(matrix, **runner_kwargs)
        return payload, rows.dense()

    monkeypatch.setattr(sge, "_run_stern_ge_cpp", dense_runner)
    dense_payload, dense_rows = run_stern_low_weight(generator, **kwargs)
    assert _digest(packed_rows) == _digest(dense_rows)
    assert _comparable(packed_payload) == _comparable(dense_payload)


def _reference_verify(candidates: np.ndarray, basis: np.ndarray, pivots: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Dense row-by-row verification: binary, nonzero rowspace members in input order."""
    binary = np.all((candidates == 0) | (candidates == 1), axis=1)
    rows = np.asarray(candidates[binary], dtype=np.int8)
    nonzero = rows.any(axis=1)
    member = nonzero.copy()
    if np.any(nonzero):
        member[nonzero] = gf2_rowspace_membership_mask(basis, pivots, rows[nonzero])
    invalid = int(np.count_nonzero(~binary)) + int(np.count_nonzero(nonzero & ~member))
    return rows[member], int(np.count_nonzero(~nonzero)), invalid


@pytest.mark.parametrize("cols", [24, 64, 125, 200])
def test_verification_matches_the_reference_on_a_large_candidate_set(cols: int) -> None:
    """>= 61k candidates, including widths that are not a whole packed word."""
    rng = np.random.default_rng(7 * cols)
    basis, pivots = _basis_and_pivots((rng.random((32, cols)) < 0.06).astype(np.int8))
    candidates = _candidate_block(rng, basis, 61_000)
    reference, r_zero, r_invalid = _reference_verify(candidates, basis, pivots)
    fused, f_zero, f_invalid = _lwc._verify_rows(
        candidates, basis=basis, rowspace_pivots=pivots, cols=cols, weight_metric="hamming", tb=1
    )
    assert (r_zero, r_invalid) == (f_zero, f_invalid)
    assert _digest(reference) == _digest(fused.rows)
    finish = _finish_kwargs(basis, cols, int(candidates.shape[0]))
    reference_vectors, reference_fragment = _fin._finish_verified_search(reference, **finish)
    fused_vectors, fused_fragment = _fin._finish_verified_search(fused, **finish)
    assert _digest(reference_vectors) == _digest(fused_vectors)
    assert reference_fragment == fused_fragment


def test_verification_full_width_passes_are_bounded_and_keep_the_rowspace_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verification and finishing touch each row about twice; the membership oracle runs."""
    rng = np.random.default_rng(31)
    basis, pivots = _basis_and_pivots((rng.random((32, 128)) < 0.06).astype(np.int8))
    candidates = _candidate_block(rng, basis, 61_000)
    counters = {"touched": 0, "membership": 0}

    def counting(owner: object, name: str, key: str, rows_of: Any = None) -> None:
        real = getattr(owner, name)

        def counted(*args: Any, **kwargs: Any) -> Any:
            counters[key] += 1 if rows_of is None else rows_of(args)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    rows_of = lambda args: int(np.asarray(args[0]).shape[0])  # noqa: E731
    counting(_fin, "_hamming_row_weights", "touched", rows_of)
    counting(_fin, "_block_support_row_weights", "touched", rows_of)
    counting(_lwc, "gf2_packed_rowspace_membership_mask", "membership")
    counting(
        np,
        "packbits",
        "touched",
        lambda args: int(args[0].shape[0]) if np.ndim(args[0]) == 2 and np.shape(args[0])[1] == 128 else 0,
    )
    finish = _finish_kwargs(basis, 128, int(candidates.shape[0]))
    fused, *_ = _lwc._verify_rows(
        candidates, basis=basis, rowspace_pivots=pivots, cols=128, weight_metric="hamming", tb=1
    )
    _fin._finish_verified_search(fused, **finish)

    rows = int(candidates.shape[0])
    assert 0 < counters["touched"] <= 2 * rows + rows // 100
    assert counters["membership"] > 0


_CORRUPT_ROWS: dict[str, np.ndarray] = {
    "outside-rowspace": np.asarray([[1, 0, 0, 0]], dtype=np.int8),
    "non-binary-two": np.asarray([[2, 0, 0, 0]], dtype=np.int64),
    "non-binary-negative": np.asarray([[-1, 0, 0, 0]], dtype=np.int64),
    "float-fraction": np.asarray([[0.5, 0.0, 0.0, 0.0]], dtype=np.float64),
    "nan": np.asarray([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float64),
    "all-zero": np.asarray([[0, 0, 0, 0]], dtype=np.int8),
}


@pytest.mark.parametrize("corruption", sorted(_CORRUPT_ROWS))
def test_a_corrupted_transport_row_never_reaches_the_result(monkeypatch: pytest.MonkeyPatch, corruption: str) -> None:
    """The rowspace is spanned by [1,1,0,0] and [0,1,1,1]; a corrupt row stops the run, a zero row is dropped."""
    generator = np.asarray([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=np.int8)
    corrupt = _CORRUPT_ROWS[corruption]
    returned = np.concatenate((np.asarray([[1, 1, 0, 0]], dtype=corrupt.dtype), corrupt), axis=0)

    def corrupted_runner(matrix: object, **kwargs: Any) -> tuple[dict[str, object], np.ndarray]:
        n = int(returned.shape[0])
        payload = {"status": "ok", "method": "autkit-stern-ge-cpp", "backend": "autkit-cpp", "rows_v": n}
        return {**payload, "candidate_rows": n, "effective_threads": 1}, returned.copy()

    monkeypatch.setattr(sge, "_run_stern_ge_cpp", corrupted_runner)
    kwargs: dict[str, Any] = dict(seed_count=1, threads=1, max_vectors=0, params={"autkitCompleteRank": 0})
    basis, pivots = _basis_and_pivots(generator)
    if corruption != "all-zero":
        with pytest.raises(RuntimeError, match="outside the input GF\\(2\\) rowspace"):
            run_stern_low_weight(generator, validation="certified", **kwargs)
    else:
        payload, rows = run_stern_low_weight(generator, validation="certified", **kwargs)
        assert payload["validation_level"] == VALIDATION_CERTIFIED
        assert bool(np.all(rows.any(axis=1)))
        assert bool(np.all(gf2_rowspace_membership_mask(basis, pivots, rows)))

    reference = _reference_verify(returned, basis, pivots)
    fused = _lwc._verify_rows(returned, basis=basis, rowspace_pivots=pivots, cols=4, weight_metric="hamming", tb=1)
    assert np.array_equal(reference[0], fused[0].rows.dense())
    assert reference[1:] == fused[1:] and (reference[1], reference[2]) != (0, 0)


def test_shape_mismatch_and_zero_columns_are_rejected() -> None:
    basis, pivots = _basis_and_pivots(np.asarray([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=np.int8))
    wrong_width = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    fused = _lwc._verify_rows(wrong_width, basis=basis, rowspace_pivots=pivots, cols=4, weight_metric="hamming", tb=1)
    assert len(fused[0]) == 0
    assert fused[1:] == (0, 2)
    packed_wrong = _lwc._verify_rows(
        PackedRows.from_dense(wrong_width), basis=basis, rowspace_pivots=pivots, cols=4, weight_metric="hamming", tb=1
    )
    assert len(packed_wrong[0]) == 0 and packed_wrong[1:] == (0, 2)
    with pytest.raises(ValueError, match="positive column count"):
        _lwc._verify_rows(
            np.zeros((2, 0), dtype=np.int8),
            basis=np.zeros((0, 0), dtype=np.int8),
            rowspace_pivots=np.zeros((0,), dtype=np.int64),
            cols=0,
            weight_metric="hamming",
            tb=1,
        )


# --- hard locks: exact feeds and stores never run below `certified` ---


def test_exact_backend_feed_refuses_a_weaker_level() -> None:
    level = VALIDATION_TRUSTED_STORE
    with pytest.raises(LowWeightValidationError) as excinfo:
        require_certified_validation(level, context="an exact-backend invariant feed")
    assert excinfo.value.level == level


def test_exact_feed_asserts_the_level_before_any_search() -> None:
    with pytest.raises(LowWeightValidationError, match="exact-backend invariant feed"):
        search_options._run_stern_family_low_weight(
            np.asarray([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=np.int8),
            lw_mode_norm="stern",
            stern_params=None,
            stern_seed_count=1,
            seed=1,
            trials=8,
            stab_trials=None,
            stab_target=None,
            threads_requested=1,
            max_exhaustive_rows=0,
            max_vectors=0,
            memory_budget_mb=0,
            low_weight_class_count=0,
            low_weight_timeout_sec=0.0,
            tb=1,
            exact_feed=True,
            validation=VALIDATION_TRUSTED_STORE,
        )


def test_find_automorphisms_offers_no_level_and_the_adapter_refuses_a_store_level() -> None:
    import inspect

    assert "validation" not in inspect.signature(find_automorphisms).parameters
    generator = _random_generator(np.random.default_rng(21), rows=8, block_cols=32, tb=1, density=0.2)
    payload = find_automorphisms(generator, backend="none", low_weight_method="stern", trials=100)
    assert payload["validation_level"] == VALIDATION_CERTIFIED
    with pytest.raises(LowWeightValidationError, match="loads no codeword store"):
        run_stern_low_weight(np.eye(2, 4, dtype=np.int8), seed_count=1, threads=1, validation="trusted-store")


# --- trusted-store ---

_STORE_MATRIX = np.asarray([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.int8)


def _write_store(path: Path, rows: np.ndarray) -> dict[str, object]:
    return codeword_store.save_low_weight_codewords(path, rows, storage="dense")


def test_trusted_store_admits_a_store_that_matches_its_record(tmp_path: Path) -> None:
    store = tmp_path / "trusted.cw.npz"
    _write_store(store, _STORE_MATRIX)
    payload, rows = find_low_weight_codewords(
        _STORE_MATRIX, low_weight_method="stern", store_in=store, validation="trusted-store", trials=64
    )
    assert payload["validation_level"] == VALIDATION_TRUSTED_STORE
    assert int(payload["codeword_input_rows"]) == 2
    assert all(any(np.array_equal(row, kept) for kept in rows) for row in _STORE_MATRIX)


@pytest.mark.parametrize(
    ("mutation", "rows", "expected"),
    [
        ({}, [[1, 1, 1, 0], [0, 1, 1, 0]], "weight distribution"),
        ({"rows": 3, "weight_counts": {"2": 3}}, [[1, 1, 0, 0], [0, 1, 1, 0], [1, 1, 0, 0]], "duplicate row"),
        ({"format": "somebody.else"}, None, "format"),
        ({"version": 99}, None, "version"),
        ({"rows": 5}, None, "header rows"),
        ({"cols": 9}, None, "header cols"),
        ({"weight_count_metric": "block-support"}, None, "weight_count_metric"),
        ({"weight_counts": {"3": 2}}, None, "weight distribution"),
        ({"weight_counts": None}, None, "weight_counts"),
    ],
)
def test_trusted_store_identity_names_every_mismatch(
    tmp_path: Path, mutation: dict[str, object], rows: list[list[int]] | None, expected: str
) -> None:
    meta = dict(_write_store(tmp_path / "identity.cw.npz", _STORE_MATRIX))
    assert codeword_store.low_weight_store_identity_mismatches(meta, _STORE_MATRIX) == []
    meta.update(mutation)
    decoded = _STORE_MATRIX if rows is None else np.asarray(rows, dtype=np.int8)
    mismatches = codeword_store.low_weight_store_identity_mismatches(meta, decoded)
    assert any(expected in text for text in mismatches), mismatches


def test_trusted_store_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = tmp_path / "store.cw.npz"
    _write_store(store, _STORE_MATRIX[:1])
    with pytest.raises(LowWeightValidationError, match="requires store_in"):
        find_low_weight_codewords(_STORE_MATRIX, low_weight_method="stern", validation="trusted-store")
    with pytest.raises(LowWeightValidationError, match="requires store_validate=True"):
        find_low_weight_codewords(
            _STORE_MATRIX,
            low_weight_method="stern",
            store_in=store,
            validation="trusted-store",
            engine_options={"store_validate": False},
        )
    monkeypatch.setattr(codeword_store, "low_weight_store_identity_mismatches", lambda *_a: ["header rows 1"])
    with pytest.raises(LowWeightValidationError, match="does not match its own recorded identity"):
        find_low_weight_codewords(_STORE_MATRIX, low_weight_method="stern", store_in=store, validation="trusted-store")


def test_no_level_admits_a_store_row_outside_the_rowspace(tmp_path: Path) -> None:
    # trusted-store checks only the store's own record; the finalizer still checks membership.
    store = tmp_path / "alien.cw.npz"
    _write_store(store, np.asarray([[1, 0, 0, 0]], dtype=np.int8))
    for level in (None, "certified", "trusted-store"):
        with pytest.raises(ValueError, match="outside the"):
            find_low_weight_codewords(_STORE_MATRIX, low_weight_method="stern", store_in=store, validation=level)


# --- fused primitives against direct reductions ---


@pytest.mark.parametrize("cols", [1, 7, 8, 40, 63, 64, 65, 125])
def test_ranked_dedup_keeps_first_occurrences_by_weight(cols: int) -> None:
    block = (np.random.default_rng(500 + cols).random((2_000, cols)) < 0.5).astype(np.int8)
    block[1000:] = block[:1000]
    packed = np.packbits(block.view(np.uint8), axis=1, bitorder="little")
    _keys, first = np.unique(packed.view(np.dtype((np.void, packed.shape[1]))).ravel(), return_index=True)
    weights = block[first].sum(axis=1)
    order = np.argsort(weights, kind="stable")
    expected = block[first[order]]
    fused = _fin._fused_candidates_from_rows(block, cols=cols, weight_metric="hamming", tb=1)
    vectors, hamming, metric, duplicates = _fin._unique_ranked_rows_fused(fused, cols)
    assert np.array_equal(vectors.dense(), expected)
    assert duplicates == len(block) - len(first)
    assert np.array_equal(hamming, vectors.hamming_weights())
    assert metric is hamming


@pytest.mark.parametrize("tb", [1, 2, 3])
def test_packed_views_equal_the_dense_reductions(tb: int) -> None:
    block = (np.random.default_rng(90 + tb).random((512, 30 * tb)) < 0.3).astype(np.int8)
    fused = _fin._fused_candidates_from_rows(block, cols=30 * tb, weight_metric="block-support", tb=tb)
    assert np.array_equal(fused.hamming_weights, _fin._hamming_row_weights(block))
    assert np.array_equal(fused.metric_weights, _fin._block_support_row_weights(block, tb))


def test_fused_candidates_refuse_a_foreign_metric() -> None:
    basis, _pivots = _basis_and_pivots(np.asarray([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=np.int8))
    fused = _fin._fused_candidates_from_rows(basis, cols=4, weight_metric="hamming", tb=1)
    with pytest.raises(ValueError, match="different weight metric"):
        _fin._finish_verified_search(fused, **_finish_kwargs(basis, 4, 2, tb=2), weight_metric="block-support")


@pytest.mark.parametrize("cols", [7, 64, 130])
def test_packed_independence_scan_matches_the_dense_one(cols: int) -> None:
    block = (np.random.default_rng(1234 + cols).random((300, cols)) < 0.3).astype(np.int8)
    dense = gf2_independent_row_mask(block)
    assert np.array_equal(dense, gf2_independent_packed_row_mask(_fin.pack_rows(block).view(np.uint8)))
    # Word-alignment padding contributes no pivot and no set bit.
    assert np.array_equal(dense, gf2_independent_packed_row_mask(np.packbits(block, axis=1, bitorder="little")))


def test_packed_frontier_matches_the_dense_frontier() -> None:
    rng = np.random.default_rng(4242)
    basis, _pivots = _basis_and_pivots((rng.random((16, 96)) < 0.1).astype(np.int8))
    block = _candidate_block(rng, basis, 4_000)
    weights = _fin._hamming_row_weights(block)
    rank = int(basis.shape[0])
    dense = _fin._rank_supporting_frontier(block, weights, cols=96, input_rank=rank)
    packed = _fin.pack_rows(block).view(np.uint8)
    assert dense == _fin._rank_supporting_frontier(block, weights, cols=96, input_rank=rank, packed_keys=packed)


# ---------------------------------------------------------------------------
# Diagnostics levels change auxiliary views and nothing else
# ---------------------------------------------------------------------------

LEVELS = ("minimal", "summary", "full")
HEADLINE_KEYS = tuple(
    [
        "min_weight",
        "max_weight",
        "weight_counts",
        "weight_count_metric",
        "weight_classes_found",
        "headline_weight_metric",
    ]
)
# The run's evidence, not a view of it: a diagnostics level never moves these.
CERTIFICATE_KEYS = tuple(
    [
        "status",
        "rows_v",
        "cols",
        "objective",
        "low_weight_class_count",
        "low_weight_class_complete",
        "completion_attempted",
        "completion_exact",
        "completion_truncated",
        "completion_mode",
        "completion_policy",
        "retained_weight_classes",
        "completed_lowest_class_spans_input_rank",
        "lowest_class_span_rank",
        "stable_rank_support_applied",
        "rank_supporting_weight_classes",
        "low_weight_output_rows",
        "low_weight_verified_rows",
        "low_weight_kept_rows_before_completion",
    ]
)


def _certificate(payload: dict[str, object]) -> dict[str, object]:
    return {key: payload[key] for key in CERTIFICATE_KEYS if key in payload}


def _assert_hamming_extremes_state_the_published_histogram(payload: dict[str, object]) -> None:
    weights = list(_counts(payload["hamming_weight_counts"]))
    assert payload["hamming_min_weight"] == (min(weights) if weights else 0)
    assert payload["hamming_max_weight"] == (max(weights) if weights else 0)


def test_diagnostics_levels_are_a_closed_ordered_vocabulary(tmp_path: Path) -> None:
    assert LOW_WEIGHT_DIAGNOSTICS_LEVELS == LEVELS
    assert resolve_diagnostics(None) == "summary"
    assert resolve_diagnostics("full") == "full"
    with pytest.raises(ValueError, match="unknown diagnostics"):
        resolve_diagnostics("  FULL ")
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.isdisjoint(HEADLINE_KEYS + CERTIFICATE_KEYS)
    with pytest.raises(ValueError, match="unknown diagnostics"):
        resolve_diagnostics("verbose")
    with pytest.raises(ValueError, match="unknown diagnostics"):
        _generate(FLAT, tmp_path, diagnostics="everything")


def test_attach_level_trims_only_the_withheld_set() -> None:
    base = {key: {"1": 1} for key in LOW_WEIGHT_AUXILIARY_VIEW_KEYS}
    base.update({"weight_counts": {"1": 1}, "completion_exact": True, "order": "24"})
    minimal = dict(base)
    attach_diagnostics_level(minimal, "minimal")
    assert minimal == {
        "weight_counts": {"1": 1},
        "completion_exact": True,
        "order": "24",
        "diagnostics_level": "minimal",
    }
    summary = dict(base)
    attach_diagnostics_level(summary, "summary")
    assert summary == {**base, "diagnostics_level": "summary"}


def test_full_completes_absent_views_only_from_exact_identities() -> None:
    hamming: dict[str, object] = {
        "headline_weight_metric": "hamming",
        "min_weight": 2,
        "max_weight": 4,
        "weight_counts": {"2": 3, "4": 1},
        "weight_classes_found": [2, 4],
    }
    attach_diagnostics_level(hamming, "full")
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.issubset(hamming)
    assert hamming["hamming_weight_counts"] == hamming["tb_weight_counts"] == {"2": 3, "4": 1}
    assert (hamming["hamming_min_weight"], hamming["hamming_max_weight"]) == (2, 4)
    assert hamming["tb_weight_classes_found"] == [2, 4]
    # Equal values, separate objects.
    assert hamming["hamming_weight_counts"] is not hamming["weight_counts"]

    block: dict[str, object] = {
        "headline_weight_metric": "block-support",
        "weight_counts": {"2": 6},
        "weight_classes_found": [2],
    }
    attach_diagnostics_level(block, "full")
    assert block["tb_weight_counts"] == {"2": 6}
    # No identity gives the Hamming distribution of a Pauli-scored block.
    assert "hamming_weight_counts" not in block and "hamming_min_weight" not in block

    # ...but the extremes are an identity over a histogram the payload already owns.
    block = {**block, "hamming_weight_counts": {"3": 4, "5": 2}}
    attach_diagnostics_level(block, "full")
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.issubset(block)
    _assert_hamming_extremes_state_the_published_histogram(block)

    owned = {"headline_weight_metric": "hamming", "weight_counts": {"2": 3}, "hamming_weight_counts": {"9": 4}}
    attach_diagnostics_level(owned, "full")
    assert owned["hamming_weight_counts"] == {"9": 4}


@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize(("matrix", "tb"), ((FLAT, 1), (PAULI, 2)))
def test_levels_change_views_and_nothing_else(tmp_path: Path, method: str, matrix: np.ndarray, tb: int) -> None:
    results = {
        level: _generate(matrix, tmp_path, tb=tb, low_weight_method=method, diagnostics=level) for level in LEVELS
    }
    default, _ = _generate(matrix, tmp_path, tb=tb, low_weight_method=method)
    payloads = {level: payload for level, (payload, _rows) in results.items()}
    assert default["diagnostics_level"] == "summary"
    assert set(default) == set(payloads["summary"])
    for level in LEVELS:
        assert payloads[level]["diagnostics_level"] == level
        np.testing.assert_array_equal(results[level][1], results["summary"][1])
        for key in HEADLINE_KEYS:
            assert payloads[level][key] == payloads["summary"][key], key
        assert _certificate(payloads[level]) == _certificate(payloads["summary"])
    assert set(payloads["minimal"]) == set(payloads["summary"]).difference(LOW_WEIGHT_AUXILIARY_VIEW_KEYS)
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.issubset(payloads["full"])
    for key in LOW_WEIGHT_AUXILIARY_VIEW_KEYS.intersection(payloads["summary"]):
        assert payloads["full"][key] == payloads["summary"][key], key
    if tb == 1:
        # Both engines close the cross-engine view gap at `full`.
        assert payloads["full"]["hamming_weight_counts"] == payloads["full"]["weight_counts"]
        assert payloads["full"]["hamming_min_weight"] == payloads["full"]["min_weight"]


def test_full_republishes_the_returned_rows_and_minimal_withholds_the_skipped_pass() -> None:
    """`full` states the view of the rows THIS call returns; `minimal` never fabricates an empty view."""
    vectors = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    stale = {"cols": 4, "input_rank": 2, "hamming_weight_counts": {"9": 7}, "hamming_min_weight": 9}

    def retain(payload: dict[str, object], tb: int, level: str) -> dict[str, object]:
        return low_weight_feed._apply_low_weight_class_retention_to_payload_rows(
            payload, vectors, low_weight_class_count=0, max_vectors=0, tb=tb, diagnostics=level
        )[0]

    assert retain(dict(stale), 1, "summary")["hamming_weight_counts"] == {"9": 7}
    full = retain(dict(stale), 1, "full")
    assert full["hamming_weight_counts"] == full["weight_counts"] == {"2": 2}
    assert (full["hamming_min_weight"], full["hamming_max_weight"]) == (2, 2)
    minimal = retain({"cols": 4, "input_rank": 2}, 2, "minimal")
    assert minimal["weight_count_metric"] == "block-support"
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.isdisjoint(minimal)
    with pytest.raises(ValueError, match="withheld output weight views"):
        _fin._attach_low_weight_vector_report(
            {}, np.eye(2, dtype=np.int8), row_weight_counts={"1": 2}, publish_weight_views=False
        )


def _finish(tb: int, *, diagnostics: str, monkeypatch: pytest.MonkeyPatch) -> tuple[int, dict[str, object]]:
    """Run the shared Stern finalizer, counting raw-Hamming reductions of the output."""
    basis = np.zeros((4, 12), dtype=np.int8)
    for index, cols in enumerate(((0, 1), (2, 3), (6, 7), (0, 6))):
        basis[index, list(cols)] = 1
    reductions = 0
    real = _fin._hamming_row_weights

    def counted(words: object) -> np.ndarray:
        nonlocal reductions
        reductions += 1
        return real(words)

    monkeypatch.setattr(_fin, "_hamming_row_weights", counted)
    accepted = [row.copy() for row in basis]
    _vectors, fragment = _fin._finish_verified_search(
        accepted, **_finish_kwargs(basis, 12, len(accepted), tb=tb), diagnostics=diagnostics
    )
    return reductions, fragment


@pytest.mark.parametrize("tb", [1, 2])
def test_minimal_publishes_the_headline_without_auxiliary_views(monkeypatch: pytest.MonkeyPatch, tb: int) -> None:
    """The weight views come from packing once; `minimal` only withholds the auxiliary keys."""
    summary_reductions, summary = _finish(tb, diagnostics="summary", monkeypatch=monkeypatch)
    minimal_reductions, minimal = _finish(tb, diagnostics="minimal", monkeypatch=monkeypatch)
    assert minimal["weight_counts"] == summary["weight_counts"]
    assert minimal["min_weight"] == summary["min_weight"]
    assert summary_reductions == minimal_reductions == 0
    assert minimal["headline_weight_metric"] == ("hamming" if tb == 1 else "block-support")
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.isdisjoint(minimal)
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.issubset(summary)


def test_search_cutoff_and_native_echo_follow_the_level() -> None:
    for level in LEVELS:
        payload, _rows = run_stern_low_weight(
            FLAT, trials=64, threads=1, seed=5, low_weight_timeout_sec=1e-6, diagnostics=level
        )
        assert payload["status"] == "ok"
        assert payload["diagnostics_level"] == level
        if level == "minimal":
            assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.isdisjoint(payload)
        else:
            assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.issubset(payload)
    payload, _rows = run_stern_low_weight(FLAT, trials=64, threads=1, seed=5, diagnostics="minimal")
    # The published views follow the level.
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.isdisjoint(payload)


@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize(
    ("matrix", "tb", "representation"), ((FLAT, 1, None), (PAULI, 2, None), (CSS_TRIPLED, 3, "css-split"))
)
def test_find_automorphisms_levels_leave_the_certificate_untouched(
    tmp_path: Path, method: str, matrix: np.ndarray, tb: int, representation: str | None
) -> None:
    extra = {} if representation is None else {"low_weight_representation": representation}
    payloads = {
        level: find_automorphisms(
            matrix,
            backend="none",
            tmp_dir=str(tmp_path),
            tb=tb,
            low_weight_method=method,
            trials=64,
            threads=1,
            seed=5,
            diagnostics=level,
            **extra,
        )
        for level in LEVELS
    }
    for level, payload in payloads.items():
        assert payload["diagnostics_level"] == level
        assert _certificate(payload) == _certificate(payloads["summary"])
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.isdisjoint(payloads["minimal"])
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.issubset(payloads["full"])
    _assert_hamming_extremes_state_the_published_histogram(payloads["full"])
    for key in LOW_WEIGHT_AUXILIARY_VIEW_KEYS.intersection(payloads["summary"]):
        assert payloads["full"][key] == payloads["summary"][key], key


def test_minimal_level_trims_the_merged_generation_views(tmp_path: Path) -> None:
    """The generation run's fields are merged into the one payload, and the level trims them there."""
    if not binding_runtime.has_executable(binding_runtime.DESAUTO_WRAPPER_PATH):
        pytest.skip("requires the desauto helper (make build-leon)")
    payloads = {
        level: find_automorphisms(
            FLAT,
            backend="desauto",
            tmp_dir=str(tmp_path),
            low_weight_method="random-ge",
            trials=64,
            threads=1,
            seed=5,
            diagnostics=level,
        )
        for level in ("summary", "minimal")
    }
    assert payloads["minimal"]["order"] == payloads["summary"]["order"]
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.isdisjoint(payloads["minimal"])
    assert LOW_WEIGHT_AUXILIARY_VIEW_KEYS.intersection(payloads["summary"])
    assert all("precomputed_low_weight" not in payload for payload in payloads.values())


# ---------------------------------------------------------------------------
# Method parameters: closed schema, spellings, and checks before any work
# ---------------------------------------------------------------------------


def test_parameter_keys_are_exact_and_applied() -> None:
    payload, _rows = af.find_low_weight_codewords(
        np.random.default_rng(3).integers(0, 2, (10, 24), dtype=np.int8),
        **_ST,
        trials=37,
        stab_trials=1,
        tb=1,
        max_vectors=0,
        low_weight_timeout_sec=0.0,
    )
    assert payload["params"]["iterCount"] == payload["low_weight_trials_done"] == 37
    assert payload["low_weight_stop_reason"] == "trial-budget"


def test_canonicalize_method_params_refuses_other_spellings_and_unknown_keys() -> None:
    assert canonicalize_method_params("stern", {"window": 9, "pruneByBest": False}) == {
        "window": 9,
        "pruneByBest": False,
    }
    for spelling in ("unique-target", "unique_target", " uniqueTarget ", "bogusKeyNeverReal"):
        with pytest.raises(ValueError, match="unknown"):
            canonicalize_method_params("random-ge", {spelling: 4})
    with pytest.raises(ValueError, match="unknown random-GE parameter key"):
        canonicalize_method_params("random-ge", {"window": 9})


@pytest.mark.parametrize(
    ("params", "replacement"),
    [
        ({"iterCount": 5}, "iterCount is not a method parameter; pass trials="),
        ({"memoryGuardRows": 5}, "memoryGuardRows is not a method parameter; pass the memory_guard_rows engine option"),
        ({"stabTargetCap": 5}, "stabTargetCap is not a method parameter; pass a smaller stab_target="),
        ({"stableCw": True}, "stableCw is not a method parameter; pass stab_target=5"),
        ({"stableCw": False}, "stableCw is not a method parameter; .* pass stab_target=0"),
    ],
)
@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_rejected_method_params_name_the_option_to_use(params: dict, replacement: str, method: str) -> None:
    with pytest.raises(ValueError, match=replacement):
        canonicalize_method_params(method, params)
    with pytest.raises(ValueError, match=replacement):
        af.find_low_weight_codewords(np.eye(3, dtype=np.int8), low_weight_method=method, low_weight_params=params)
    with pytest.raises(ValueError, match=replacement):
        find_code_automorphisms(
            np.eye(3, dtype=np.int8), kind="classical", low_weight_method=method, low_weight_params=params
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("autkitCompleteRank", True),
        ("autkitCompleteCombinationLimit", 1.5),
        ("uniqueTarget", -1),
        ("uniqueTarget", "2"),
        ("geUpdate", 1),
        ("geUpdate", "bogus"),
    ],
)
def test_random_ge_method_param_values_are_strict(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        canonicalize_method_params("random-ge", {key: value})


def test_unknown_method_param_fails_before_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    def configuration_must_not_start(_path: object) -> object:
        raise AssertionError("configuration started before method parameters were validated")

    monkeypatch.setattr(runtime_paths, "ensure_dir", configuration_must_not_start)
    with pytest.raises(ValueError, match="bogusKeyNeverReal"):
        af.find_automorphisms(
            np.eye(2, dtype=np.int8), low_weight_method="stern", low_weight_params={"bogusKeyNeverReal": 1}
        )


class _MatrixConversionSentinel:
    """Witness that option validation completed before matrix normalization."""

    def __array__(self, *_args: object, **_kwargs: object) -> np.ndarray:
        raise AssertionError("matrix conversion started before option validation")


@pytest.mark.parametrize("entrypoint_name", ["find_automorphisms", "find_low_weight_codewords"])
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"low_weight_method": "stern", "engine_options": {"bitslice64": False}}, "bitslice64.*not supported"),
        ({"low_weight_method": "random-ge", "engine_options": {"stern_seed_count": 2}}, "stern_seed_count.*not"),
        ({"engine_options": {"store_append": True}}, "store_format/store_append require store_out"),
        ({"engine_options": {"store_format": "packed"}}, "store_format/store_append require store_out"),
        ({"stab_trials": True, "stab_target": 0}, "stab_trials"),
        ({"stab_trials": "0", "stab_target": 0}, "stab_trials"),
        ({"stab_trials": 0.5, "stab_target": 0}, "stab_trials"),
        ({"stab_trials": 0, "stab_target": 1}, "stab_trials must be positive"),
    ],
)
def test_option_checks_run_before_matrix_conversion(
    entrypoint_name: str, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        getattr(af, entrypoint_name)(_MatrixConversionSentinel(), **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"trials": True}, "trials"),
        ({"stab_target": True}, "stab_target"),
        ({"max_vectors": "1"}, "max_vectors"),
        ({"memory_budget_mb": True}, "memory_budget_mb"),
        ({"progress": 1}, "progress"),
        ({"params": {"bogus": 1}}, "bogus"),
    ],
)
def test_approximate_enumerator_rejects_invalid_controls_before_matrix_conversion(
    kwargs: dict[str, object], message: str
) -> None:
    from autkit.advanced import compute_weight_enumerator

    with pytest.raises(ValueError, match=message):
        compute_weight_enumerator(_MatrixConversionSentinel(), method="random-ge", **kwargs)


@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize(("max_exhaustive_rows", "exact"), [(4, True), (0, False)])
def test_shared_exhaustive_threshold_controls_both_methods(method: str, max_exhaustive_rows: int, exact: bool) -> None:
    """At or above the rank the shared enumeration answers; a zero threshold leaves the search unproven."""
    hamming = np.asarray(
        [[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8
    )
    payload, rows = af.find_low_weight_codewords(
        hamming,
        low_weight_method=method,
        trials=40,
        stab_trials=2,
        stab_target=1,
        threads=1,
        low_weight_class_count=0,
        max_exhaustive_rows=max_exhaustive_rows,
    )
    # The label names what produced the rows: the enumeration, whose warning names the sampler settings it did not read.
    assert payload["low_weight_method"] == ("exhaustive" if exact else method)
    if exact:
        (warning,) = payload["warnings"]
        named = ("low_weight_method='stern', " if method == "stern" else "") + "trials, stab_trials, stab_target;"
        assert named in warning and "max_exhaustive_rows=0" in warning
    else:
        assert payload["warnings"] == []
    assert (payload.get("heuristic_ge_backend") == "exhaustive") is exact
    assert payload.get("completion_exact", False) is exact
    if exact:
        assert rows.shape == (7, 7)  # the seven weight-3 codewords span rank 4
    elif method == "stern":
        assert payload["completion_rank_limit"] == max_exhaustive_rows
        assert payload["completion_rank_limit_source"] == "shared-max-exhaustive-rows"


# --- stab target cap: one shared clamp, and a genuine early stop ---

_STAB_TARGET = 20


def _blocks_matrix() -> np.ndarray:
    """Rank-16 code of 16 disjoint weight-6 blocks; minimum weight provably 6."""
    rows = np.zeros((16, 96), dtype=np.int8)
    for index in range(16):
        rows[index, index * 6 : (index + 1) * 6] = 1
    return rows


@pytest.mark.parametrize("store_only", [True, False])
def test_generation_lanes_apply_the_stab_target(tmp_path: Path, store_only: bool) -> None:
    extra: dict[str, object] = (
        {"store_out": str(tmp_path / "stern.cw.npz"), "engine_options": {"store_only": True}} if store_only else {}
    )
    payload = af.find_low_weight_codewords(
        _blocks_matrix(),
        low_weight_method="stern",
        trials=256,
        stab_trials=8,
        stab_target=_STAB_TARGET,
        threads=1,
        seed=3,
        max_exhaustive_rows=0,
        max_vectors=0,
        low_weight_class_count=1,
        tmp_dir=str(tmp_path),
        **extra,
    )[0]
    assert int(payload["native_params" if store_only else "params"]["stabTarget"]) == _STAB_TARGET
