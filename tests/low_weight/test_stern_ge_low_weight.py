"""Stern low-weight generation: parameters, retention, memory planning and the feasibility guard."""

from __future__ import annotations

import itertools
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import _assert_rows_reduce_to_zero, _canonical_rows, corpus, golay24, repo_code
from _native_harness import compile_cpp, run_native
from _test_paths import ROOT

from autkit import find_low_weight_codewords
from autkit._linalg.packing import PackedRows
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import generation_pipeline, low_weight_feed, native_runtime
from autkit.bindings import _transport as binding_transport
from autkit.low_weight import finalization as _lwc_finalization
from autkit.low_weight import stern_ge_low_weight as sge

_SIMPLEX = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)


def _fake_stern_cpp(monkeypatch, rows: np.ndarray, calls: list | None = None, **fields: object) -> None:
    """Replace the native Stern call with one that returns ``rows`` plus, as the kernel does, the nonzero
    supplied generator rows as seeds, with a minimal ok payload."""
    payload = {
        "status": "ok",
        "method": "autkit-stern-ge-cpp",
        "backend": "autkit-cpp",
        "rows_v": int(rows.shape[0]),
        "candidate_rows": int(rows.shape[0]),
        "effective_threads": 1,
        **fields,
    }

    def fake(generator, **kwargs):
        if calls is not None:
            calls.append(kwargs)
        seeds = np.asarray(generator, dtype=np.int8)
        seeds = seeds[np.any(seeds != 0, axis=1)]
        known = {row.tobytes() for row in np.asarray(rows, dtype=np.int8)}
        extra = [row for row in seeds if row.tobytes() not in known and not known.add(row.tobytes())]
        out = np.vstack([np.asarray(rows, dtype=np.int8).reshape(-1, seeds.shape[1]), *extra]).astype(np.int8)
        return {**payload, "rows_v": int(out.shape[0]), "candidate_rows": int(out.shape[0])}, out

    monkeypatch.setattr(sge, "_run_stern_ge_cpp", fake)


def _forbid(monkeypatch, *names: str, module=sge) -> list[str]:
    reached: list[str] = []

    def forbidden(*_args, **_kwargs):
        reached.append("work")
        raise AssertionError("work ran before admission")

    for name in names:
        monkeypatch.setattr(module, name, forbidden)
    return reached


@pytest.mark.parametrize("key", ("unknownKey", "notAParameter"))
def test_stern_unknown_params_key_is_refused_before_work(key: str) -> None:
    with pytest.raises(ValueError, match=rf"unknown stern params key '{key}'; choose one of: adaptiveWindow, "):
        sge.run_stern_low_weight(np.zeros((1, 4), dtype=np.int8), params={key: 1}, trials=1, threads=1)


@pytest.mark.parametrize("key", ("adaptiveWindow", "includeBasisRows", "pruneByBest", "rankAwareExit"))
def test_stern_boolean_params_reject_integer_truthiness(key: str) -> None:
    with pytest.raises(ValueError, match=rf"{key} must be a boolean"):
        sge.run_stern_low_weight(np.zeros((1, 4), dtype=np.int8), params={key: 0}, trials=1, threads=1)


def test_stern_completion_rank_key_is_exact() -> None:
    merged = sge._merged_stern_params(params={"autkitCompleteRank": 17}, trials=None, threads=1, rank=2, cols=4)
    assert sge._param_value(merged, "autkitCompleteRank", 0) == 17
    assert sge._param_value({" autkit_complete_rank ": 17}, "autkitCompleteRank", 0) == 0


def test_stern_iter_count_precedence(monkeypatch) -> None:
    """trials, else unbounded (the time cutoff is the only stop)."""
    generator = np.array([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=np.int8)
    calls: list[dict] = []
    _fake_stern_cpp(monkeypatch, generator[:1], calls)
    for kwargs, params, expected in (
        ({"trials": 10_000}, {"autkitCompleteRank": 3}, 10_000),
        ({"low_weight_class_count": 1}, {"autkitCompleteRank": 0}, sge.STERN_UNBOUNDED_ITER_COUNT),
        ({"trials": 123}, {"autkitCompleteRank": 0}, 123),
    ):
        sge.run_stern_low_weight(generator, seed_count=1, threads=1, max_vectors=0, params=params, **kwargs)
        assert calls[-1]["params"]["iterCount"] == expected
    merged = sge._merged_stern_params(params=None, trials=None, threads=1, rank=300, cols=300)
    assert merged["iterCount"] == sge.STERN_UNBOUNDED_ITER_COUNT


def test_stern_nanobind_max_vectors_does_not_split_weight_class() -> None:
    if sge.load_native("_stern_ge_lw_native") is None:
        pytest.skip("Stern nanobind helper is not built")
    params = {"iterCount": 1, "p1": 1, "p2": 1, "window": 0, "windowsPerEval": 1}
    params |= {"pruneByBest": True, "adaptiveWindow": True, "windowTargetMatches": 64}
    payload, vectors = sge._run_stern_ge_cpp(
        np.eye(3, dtype=np.int8), params=params, seed=1, seed_count=1, threads=1, max_vectors=2
    )
    assert vectors.hamming_weights().tolist() == [1, 1, 1]
    assert payload["weight_counts"] == {"1": 3}
    assert payload["max_vectors_class_cap_bypassed"] is True


def test_stern_nanobind_prune_by_best_keeps_equal_weight_class() -> None:
    if sge.load_native("_stern_ge_lw_native") is None:
        pytest.skip("Stern nanobind helper is not built")
    params = {"iterCount": 1, "p1": 1, "p2": 1, "window": 1, "windowsPerEval": 1}
    payload, vectors = sge._run_stern_ge_cpp(
        np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=np.int8),
        params={**params, "pruneByBest": True},
        seed=1,
        seed_count=1,
        threads=1,
        max_vectors=0,
    )
    assert {tuple(row) for row in vectors.dense().tolist()} == {(1, 0, 1, 0), (0, 1, 1, 0), (1, 1, 0, 0)}
    assert payload["weight_counts"] == {"2": 3}


def test_stern_ge_nanobind_streams_low_weight_class_retention() -> None:
    nb = pytest.importorskip("autkit._stern_ge_lw_native")
    payload, rows = nb.run_stern_ge_low_weight_packed(
        np.array([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 1]], dtype=np.int8),
        seed=3,
        seed_count=1,
        iter_count=16,
        threads=1,
        max_vectors=0,
        p1=1,
        p2=1,
        window=3,
        prune_by_best=False,
        low_weight_class_count=1,
    )
    assert set(PackedRows(rows, 5).hamming_weights().tolist()) == {1}
    assert payload["retained_weight_classes"] == [1]
    assert payload["native_stream_retention_enabled"] is True
    assert int(payload["native_stream_max_rows_held"]) < int(payload["native_stream_rows_seen_before_prune"])


# --- class retention and rank-support frontier (native search faked) -----------


@pytest.mark.parametrize("class_count, complete_rank", [(1, 0), (2, 3)])
def test_stern_low_weight_keeps_rank_supporting_frontier_and_requested_classes(
    monkeypatch, class_count, complete_rank
) -> None:
    rows = np.array([[1, 1, 0, 0], [1, 0, 1, 1], [0, 1, 1, 1]], dtype=np.int8)
    _fake_stern_cpp(monkeypatch, rows)
    payload, vectors = sge.run_stern_low_weight(
        np.array([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=np.int8),
        trials=8,
        seed_count=1,
        threads=1,
        max_vectors=0,
        low_weight_class_count=class_count,
        params={"autkitCompleteRank": complete_rank},
    )
    assert vectors.tolist() == rows.tolist()
    assert payload["discarded_non_retained_weight_rows"] == 0
    assert payload["retained_weight_classes"] == [2, 3]
    if class_count == 1:
        # One class requested; weight 3 is kept because the frontier needs it to span.
        assert payload["rank_supporting_weight_classes"] == [2, 3]
        assert payload["rank_support_span_rank"] == 2
    else:
        assert payload["low_weight_output_weight_counts"] == {"2": 1, "3": 2}


def test_stern_seeds_supplied_generator_rows_before_rref(monkeypatch) -> None:
    generator = np.asarray([[0, 1, 1, 1, 0], [1, 1, 0, 0, 0], [0, 1, 1, 1, 0]], dtype=np.int8)
    _fake_stern_cpp(monkeypatch, np.zeros((0, 5), dtype=np.int8))
    payload, vectors = sge.run_stern_low_weight(
        generator, trials=1, seed_count=1, low_weight_class_count=1, params={"autkitCompleteRank": 0}
    )
    assert payload["input_generator_seed_source"] == "supplied-generator-rows"
    assert payload["rank_supporting_weight_classes"] == [2, 3]
    assert vectors.tolist() == [[1, 1, 0, 0, 0], [0, 1, 1, 1, 0]]


def test_stern_low_weight_defers_helper_cap_until_after_class_filter(monkeypatch) -> None:
    rows = np.array([[1, 1, 1, 0], [1, 0, 0, 0], [0, 1, 1, 0]], dtype=np.int8)
    calls: list[dict] = []
    _fake_stern_cpp(monkeypatch, rows, calls)
    payload, vectors = sge.run_stern_low_weight(
        np.eye(4, dtype=np.int8),
        trials=8,
        seed_count=1,
        threads=1,
        max_vectors=2,
        low_weight_class_count=2,
        params={"autkitCompleteRank": 0},
    )
    assert calls[0]["max_vectors"] == 0
    assert np.sum(vectors, axis=1).tolist() == [1, 1, 1, 1, 2]
    assert payload["retained_weight_classes"] == [1, 2]
    assert payload["accepted_rows_before_class_filter"] == 6
    assert payload["accepted_rows_after_class_filter"] == 5


def test_stern_low_weight_lowest_class_span_keeps_requested_prefix(monkeypatch) -> None:
    """A spanning lowest class is telemetry, not a smaller answer: exact completion
    must not shrink the two requested classes to the one that already spans."""
    rows = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int8)
    _fake_stern_cpp(monkeypatch, rows)
    payload, vectors = sge.run_stern_low_weight(
        np.array([[1, 0, 0], [0, 1, 0]], dtype=np.int8),
        trials=8,
        seed_count=1,
        threads=1,
        max_vectors=0,
        low_weight_class_count=2,
        params={"autkitCompleteRank": 3},
    )
    assert vectors.tolist() == rows.tolist()
    assert payload["retained_weight_classes"] == [1, 2]
    assert payload["completed_lowest_class_spans_input_rank"] is True


def test_stern_stable_all_classes_keeps_rank_supporting_classes(monkeypatch) -> None:
    rows = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [1, 1, 1, 0]], dtype=np.int8)
    _fake_stern_cpp(monkeypatch, rows, low_weight_stability_enabled=True)
    payload, vectors = sge.run_stern_low_weight(
        np.eye(4, dtype=np.int8),
        trials=8,
        seed_count=1,
        threads=1,
        max_vectors=0,
        low_weight_class_count=0,
        stab_target=5,
        stab_trials=1,
        params={"autkitCompleteRank": 0},
    )
    assert np.sum(vectors, axis=1).tolist() == [1, 1, 1, 1]
    assert payload["retained_weight_classes"] == payload["rank_supporting_weight_classes"] == [1]
    assert payload["discarded_non_retained_weight_rows"] == 2


@pytest.mark.parametrize(
    ("matrix", "vectors", "completion_exact", "expected"),
    [
        (
            np.eye(4, dtype=np.int8),
            np.array([[1, 0, 0, 0], [0, 1, 1, 0]], dtype=np.int8),
            False,
            {
                "complete_code_automorphism_result": False,
                "desauto_invariant_rows_complete": False,
                "desauto_result_scope": "stabilizer_of_supplied_invariant_rows",
            },
        ),
        # A complete Hamming class of rank one: complete rows, no rank span.
        (
            np.eye(4, dtype=np.int8),
            np.array([[1, 1, 1, 1]], dtype=np.int8),
            True,
            {
                "complete_code_automorphism_result": False,
                "desauto_invariant_rows_complete": True,
                "desauto_invariant_rows_span_input_rank": False,
                "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
                "desauto_result_scope": "stabilizer_of_completed_invariant_rows",
            },
        ),
        (
            np.eye(3, dtype=np.int8),
            np.eye(3, dtype=np.int8),
            True,
            {
                "complete_code_automorphism_result": True,
                "desauto_invariant_rows_complete": True,
                "desauto_invariant_rows_span_input_rank": True,
            },
        ),
    ],
    ids=("incomplete", "complete-not-spanning", "complete-spanning"),
)
def test_find_automorphisms_scopes_stern_rows_by_completeness_and_span(
    monkeypatch, tmp_path, matrix, vectors, completion_exact, expected
) -> None:
    """Stern rows reach desauto unchanged (no random-GE fallback) and set the result scope."""
    seen_vectors: list[np.ndarray] = []
    weights = np.sum(vectors, axis=1)
    counts = {str(int(w)): int(np.sum(weights == w)) for w in set(weights.tolist())}
    n = matrix.shape[1]

    def fake_native(_module, *, vectors_bin, **_kwargs):
        seen_vectors.append(vectors_bin.dense() if isinstance(vectors_bin, PackedRows) else np.asarray(vectors_bin))
        return {
            "status": "ok",
            "order": str(math.factorial(n)),
            "generator_count": 2,
            # The identity code's group is the whole symmetric group: a transposition and an n-cycle.
            "generators": [[1, 0, *range(2, n)], [*range(1, n), 0]],
            "rows_v": len(vectors),
            "weight_counts": counts,
            "effective_threads": 1,
            "generators_truncated": False,
        }

    stern_payload = {
        "status": "ok",
        "method": "autkit-stern-ge-cpp",
        "completion_exact": completion_exact,
        "rows_v": len(vectors),
        "weight_counts": counts,
    }
    monkeypatch.setattr(sge, "_run_stern_low_weight_prepared", lambda *_a, **_k: (dict(stern_payload), vectors))
    monkeypatch.setattr(
        generation_pipeline,
        "_generate_low_weight_codewords_impl",
        lambda *_a, **_k: pytest.fail("pure Stern mode must not switch to random-GE"),
    )
    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", lambda *_a, **_k: ("./bin/desauto", "mock"))
    monkeypatch.setattr(binding_transport, "run_native_automorphisms_nanobind", fake_native)
    # The mocked backend stands in for every exact run; the seed join has its own tests.
    monkeypatch.setattr(af, "join_defining_rows_seed", lambda payload, *_a, **_k: payload)

    payload = af.find_automorphisms(
        matrix,
        backend="desauto",
        low_weight_method="stern",
        tmp_dir=str(tmp_path),
        # Rank-0 enumeration ceiling: the mocked Stern search, not the exact enumeration, feeds Desauto.
        max_exhaustive_rows=0,
        max_vectors=0,
        trials=8,
        stab_trials=1,
        threads=1,
    )
    assert payload["desauto_invariant_rows_source"] == "stern"
    assert {key: payload[key] for key in expected} == expected
    assert _canonical_rows(seen_vectors[0]).tolist() == _canonical_rows(vectors).tolist()


# --- exact completion and its memory budget ----------------------------------------


def test_stern_low_weight_completes_small_rank_weight_class(monkeypatch) -> None:
    _fake_stern_cpp(monkeypatch, _SIMPLEX[:1])
    payload, vectors = sge.run_stern_low_weight(
        _SIMPLEX, trials=8, seed_count=1, threads=1, max_vectors=0, memory_budget_mb=1
    )
    assert payload["completion_exact"] is True
    assert payload["completion_rows_added"] == 4
    assert vectors.shape == (7, 7)
    assert payload["weight_counts"] == {"4": 7}
    assert payload["completion_memory_limited"] is False
    assert payload["completion_peak_bytes_estimate"] < payload["completion_memory_budget_bytes"]
    assert payload["completion_memory_budget_source"] == "memory_budget_mb"
    _assert_rows_reduce_to_zero(_SIMPLEX, vectors)


def test_stern_wide_low_rank_refuses_tiny_authoritative_budget_before_dispatch(monkeypatch) -> None:
    wide_simplex = np.tile(_SIMPLEX, (1, 20_000))
    calls: list[dict] = []
    _fake_stern_cpp(monkeypatch, wide_simplex[:1], calls, low_weight_stability_enabled=False)
    _forbid(monkeypatch, "_packed_rowspace_rows", "_completion_rows_for_pivot_subsets", module=_lwc_finalization)
    with pytest.raises(ValueError, match="memory budget"):
        sge.run_stern_low_weight(
            wide_simplex, trials=1, seed_count=1, threads=1, memory_budget_mb=1, params={"autkitCompleteRank": 3}
        )
    assert calls == []


def test_stern_default_completion_budget_refuses_wide_low_rank_simplex(monkeypatch) -> None:
    rank = 15
    columns = np.arange(1, 1 << rank, dtype=np.uint16)
    wide_simplex = ((columns[np.newaxis, :] >> np.arange(rank, dtype=np.uint16)[:, np.newaxis]) & 1).astype(np.int8)
    _fake_stern_cpp(monkeypatch, wide_simplex[:1], low_weight_stability_enabled=False)
    _forbid(monkeypatch, "_packed_rowspace_rows", "_completion_rows_for_pivot_subsets", module=_lwc_finalization)
    # Pin the shared RAM-derived default so the refusal does not depend on the host.
    monkeypatch.setenv("AUTKIT_MEMORY_BUDGET_MB", "128")

    payload, vectors = sge.run_stern_low_weight(
        wide_simplex, trials=1, seed_count=1, threads=1, params={"autkitCompleteRank": rank}
    )
    assert np.array_equal(_canonical_rows(vectors), _canonical_rows(wide_simplex))
    assert payload["completion_exact"] is False
    assert payload["completion_mode"] == "skipped-memory-budget"
    assert payload["completion_skipped_weight_classes"] == [16_384]
    assert payload["completion_memory_budget_bytes"] == 128 << 20
    assert payload["completion_memory_budget_source"] == "default-safety-cap"
    assert payload["completion_peak_bytes_estimate"] > 128 << 20
    assert payload["completion_memory_limited"] is True


@pytest.mark.parametrize(
    ("generator", "native_rows", "limit", "class_count", "mode", "exact", "counts"),
    [
        (np.eye(6, dtype=np.int8), np.eye(6, dtype=np.int8)[:1], 64, 1, "pivot-combinations", True, {"1": 6}),
        (None, None, 8, 2, "partial-pivot-combinations", False, {"1": 2, "2": 6}),
    ],
    ids=("exact", "partial-prefix"),
)
def test_stern_completion_above_rank_limit_uses_pivot_subsets(
    monkeypatch, generator, native_rows, limit, class_count, mode, exact, counts
) -> None:
    if generator is None:
        generator = np.zeros((8, 14), dtype=np.int8)
        generator[0, 0] = generator[1, 1] = 1
        for row, col in enumerate(range(2, 14, 2), start=2):
            generator[row, col] = generator[row, col + 1] = 1
        native_rows = np.asarray([generator[0], generator[2] ^ generator[3]], dtype=np.int8)
    _fake_stern_cpp(monkeypatch, native_rows, effective_threads=2)
    payload, _vectors = sge.run_stern_low_weight(
        generator,
        params={"autkitCompleteRank": 3, "autkitCompleteCombinationLimit": limit},
        trials=8,
        seed_count=1,
        threads=2,
        max_vectors=0,
        low_weight_class_count=class_count,
    )
    assert payload["completion_exact"] is exact
    assert payload["completion_mode"] == mode
    assert payload["weight_counts"] == counts
    if not exact:
        assert payload["completion_attempted_weight_classes"] == [1]
        assert payload["completion_skipped_weight_classes"] == [2]


def test_stern_completion_of_a_finished_search_preserves_exact_result(monkeypatch) -> None:
    _fake_stern_cpp(monkeypatch, np.zeros((0, 4), dtype=np.int8), low_weight_stop_reason="trial-budget")
    payload, rows = sge.run_stern_low_weight(
        np.eye(4, dtype=np.int8),
        params={"autkitCompleteRank": 4},
        trials=8,
        threads=1,
        low_weight_class_count=1,
        low_weight_timeout_sec=0.0,
    )
    assert np.array_equal(rows, np.eye(4, dtype=np.int8))
    assert payload["completion_exact"] is True
    assert payload["completion_truncated"] is False
    assert payload["low_weight_stop_reason"] == "trial-budget"


# --- memory planning: caps before allocation -------------------------------------


def test_stern_nanobind_rejects_packed_postprocess_over_memory_budget(monkeypatch) -> None:
    class FakeNativeModule:
        def run_stern_ge_low_weight_packed(self, *args, **kwargs):
            payload = {"status": "ok", "method": "autkit-stern-ge-cpp", "binding_transport": "nanobind-packed"}
            rows = np.zeros((10_000, 64), dtype=np.uint64)
            return payload | {"rows_v": 10_000, "cols": 4095, "packed_row_words": 64, "effective_threads": 1}, rows

    monkeypatch.setattr(sge, "_stern_ge_lw_native_module", lambda: FakeNativeModule())
    with pytest.raises(RuntimeError, match="memory preflight"):
        sge._run_stern_ge_cpp(
            np.zeros((4, 4095), dtype=np.int8),
            params={"iterCount": 1, "p1": 2, "p2": 2, "window": 16, "windowsPerEval": 1, "pruneByBest": True},
            seed=1,
            seed_count=1,
            threads=1,
            max_vectors=0,
            low_weight_class_count=0,
            tb=3,
            memory_budget_mb=1,
        )


def test_native_stern_memory_plan_matches_run_telemetry() -> None:
    native = pytest.importorskip("autkit._stern_ge_lw_native")
    options = {"iter_count": 4, "threads": 1, "memory_budget_mb": 16, "p1": 1, "p2": 1, "window": 21}
    options |= {"seed_count": 1, "input_rank": 4}
    matrix = np.zeros((4, 32), dtype=np.int8)
    matrix[:, :4] = np.eye(4, dtype=np.int8)
    plan = native.plan_stern_ge_memory(4, 32, 4, **options)
    payload, _packed = native.run_stern_ge_low_weight_packed(matrix, **options)
    plan_keys = {key for key in plan if key.startswith(("stern_memory_plan_", "stern_memory_budget_"))}
    assert "stern_memory_plan_total_bytes" in plan_keys
    assert int(plan["stern_memory_plan_payload_serialization_bytes"]) > 0
    assert {key: payload[key] for key in plan_keys} == {key: plan[key] for key in plan_keys}


def test_native_stern_memory_plan_rejects_dense_and_overflow_without_matrix() -> None:
    native = pytest.importorskip("autkit._stern_ge_lw_native")
    # A stop of its own: without a timer the native defaults have none.
    shape = {"threads": 1, "p1": 1, "p2": 1, "window": 20, "iter_count": 1}
    unbounded = native.plan_stern_ge_memory(4, 64, 4, memory_budget_mb=0, unsafe_unbounded_memory=True, **shape)
    assert unbounded["stern_memory_plan_dense_bucket"] is True
    assert int(unbounded["stern_memory_plan_bucket_slab_bytes"]) >= 8 * (1 << 20)
    for call, error, match in (
        (
            lambda: native.plan_stern_ge_memory(4, 64, 4, memory_budget_mb=1, **shape),
            ValueError,
            "before worker launch",
        ),
        (lambda: native.plan_stern_ge_memory(1, 1 << 31, 1, iter_count=1), ValueError, "signed-int"),
        (lambda: native.plan_stern_ge_memory(2, 5, 2, iter_count=1, tb=2), ValueError, "divisible by tb=2"),
        (lambda: native.plan_stern_ge_memory(2, 4, 2, iter_count=1, seed_count=-1), ValueError, "seed_count"),
        (
            lambda: native.plan_stern_ge_memory(2, 4, 2, iter_count=1, adaptive_window=0),
            TypeError,
            "incompatible function",
        ),
        (
            lambda: native.plan_stern_ge_memory(2, 4, 2, iter_count=1, result_transport=3),
            ValueError,
            "result_transport",
        ),
        (
            lambda: native.run_stern_ge_low_weight_packed(np.eye(2, 4, dtype=np.int8), tb=0, iter_count=1),
            ValueError,
            "tb",
        ),
        (
            lambda: native.run_stern_ge_low_weight_packed(np.array([[1, 2, 0]], dtype=np.int8), iter_count=1),
            ValueError,
            "binary",
        ),
        (
            lambda: native.run_stern_ge_low_weight_packed(np.array([[1, -1, 0]], dtype=np.int8), iter_count=1),
            ValueError,
            "binary",
        ),
    ):
        with pytest.raises(error, match=match):
            call()


def test_stern_preflight_prices_the_selected_result_transport() -> None:
    """A streamed helper must not be rejected using packed-return overhead."""
    native = pytest.importorskip("autkit._stern_ge_lw_native")
    shape = {"iter_count": 1, "threads": 1, "p1": 1, "p2": 1, "window": 3}

    def plan(transport: int, **budget):
        return native.plan_stern_ge_memory(500, 16384, 32, result_transport=transport, **shape, **budget)

    stream_total = int(plan(0, memory_budget_mb=0, unsafe_unbounded_memory=True)["stern_memory_plan_total_bytes"])
    packed_total = int(plan(1, memory_budget_mb=0, unsafe_unbounded_memory=True)["stern_memory_plan_total_bytes"])
    budget_mb = (stream_total + (1 << 20) - 1) // (1 << 20)
    # Non-vacuous: the whole-MiB boundary admits the streamed plan and excludes the packed buffer.
    assert stream_total <= budget_mb << 20 < packed_total
    assert plan(0, memory_budget_mb=budget_mb)["stern_memory_plan_result_transport_bytes"] == 0
    with pytest.raises(ValueError, match="before worker launch"):
        plan(1, memory_budget_mb=budget_mb)

    params = {"iterCount": 1, "p1": 1, "p2": 1, "window": 3, "lowWeightClassCount": 1, "tb": 1}
    verdicts = {
        transport: sge._estimate_stern_feasibility(
            rank=32,
            cols=16384,
            input_rows=500,
            params_eff=params,
            memory_budget_mb=budget_mb,
            threads=1,
            result_transport=transport,
        )["stern_preflight_feasible"]
        for transport in ("stream", "packed")
    }
    assert verdicts == {"stream": True, "packed": False}


def test_stern_dimension_admission_precedes_materialization_rref_and_dispatch(monkeypatch) -> None:
    class ShapeOnlyMatrix:
        shape = (2000, 2000)

    reached = _forbid(monkeypatch, "validate_tb_layout", "gf2_rref_basis", "_run_stern_ge_cpp")
    with pytest.raises(ValueError, match="before matrix copy or elimination"):
        sge.run_stern_low_weight(ShapeOnlyMatrix(), trials=1, threads=1, memory_budget_mb=1)
    assert reached == []


def test_stern_memory_plan_applies_the_budget_and_refuses_before_worker_launch() -> None:
    native = pytest.importorskip("autkit._stern_ge_lw_native")
    for cols, window, budget_mb in ((16, 3, 4), (64, 20, 1)):
        options = {"iter_count": 2, "threads": 1, "window": window, "memory_budget_mb": budget_mb}
        if cols == 64:
            # The dense-bucket plan exceeds 1 MiB: it is refused before worker launch.
            with pytest.raises(ValueError, match="before worker launch"):
                native.plan_stern_ge_memory(4, cols, 4, **options)
            continue
        plan = native.plan_stern_ge_memory(4, cols, 4, **options)
        assert plan["stern_memory_budget_bytes"] == budget_mb << 20
        assert plan["stern_memory_budget_defaulted"] is False
        assert int(plan["stern_memory_plan_total_bytes"]) <= budget_mb << 20


def test_stern_rejects_infeasible_p1_p2_before_dispatch(monkeypatch) -> None:
    reached = _forbid(monkeypatch, "_run_stern_ge_cpp")
    with pytest.raises(ValueError, match="infeasible"):
        sge.run_stern_low_weight(np.eye(200, dtype=np.int8), params={"p1": 50, "p2": 50}, trials=1, threads=1)
    assert reached == [], "infeasible subset sizes reached native dispatch"


def _derived_stern_square_memory_refusal_dimension(*, unsafe_override: bool) -> int:
    """Find a small planner boundary instead of baking in stale dimensions."""
    previous_feasible = False
    for dimension in range(32, 2049, 32):
        params_eff = sge._merged_stern_params(
            params={"p1": 5, "p2": 5},
            trials=1,
            threads=1,
            rank=dimension,
            cols=dimension,
            low_weight_class_count=0,
            min_row_weight=1,
        )
        params_eff |= {"lowWeightClassCount": 0, "tb": 1, "inputRank": dimension}
        preflight = sge._estimate_stern_feasibility(
            rank=dimension,
            cols=dimension,
            input_rows=dimension,
            params_eff=params_eff,
            memory_budget_mb=1,
            threads=1,
            result_transport="packed",
            unsafe_unbounded_memory=unsafe_override,
        )
        if preflight["stern_preflight_hard_reasons"]:
            assert previous_feasible and preflight["stern_preflight_feasible"] is False
            return dimension
        previous_feasible = preflight["stern_preflight_feasible"]
        assert previous_feasible is True
    raise AssertionError("could not derive a Stern 1 MiB memory-refusal boundary")


@pytest.mark.parametrize(("unsafe_override", "message"), [(False, "infeasible"), (True, "memory budget")])
def test_stern_memory_preflight_refuses_before_dispatch(monkeypatch, unsafe_override: bool, message: str) -> None:
    """A positive budget stays authoritative even with the feasibility override."""
    calls: list[dict] = []
    _fake_stern_cpp(monkeypatch, np.zeros((0, 1), dtype=np.int8), calls)
    dimension = _derived_stern_square_memory_refusal_dimension(unsafe_override=unsafe_override)
    extra = {"unsafe_override_stern_feasibility": True} if unsafe_override else {}
    with pytest.raises(ValueError, match=message):
        sge.run_stern_low_weight(
            np.eye(dimension, dtype=np.int8),
            params={"p1": 5, "p2": 5},
            trials=1,
            threads=1,
            memory_budget_mb=1,
            **extra,
        )
    assert not calls, "native dispatch must not run before the preflight check rejects"


def test_stern_preflight_match_estimate_counts_every_window() -> None:
    def estimate(window: int) -> dict:
        params = {"p1": 2, "p2": 2, "window": window, "windowsPerEval": 3}
        return sge._estimate_stern_feasibility(rank=20, cols=40, params_eff=params, memory_budget_mb=0)

    preflight = estimate(4)
    assert preflight["stern_preflight_expected_matches"] == pytest.approx(126.5625)
    assert preflight["stern_preflight_match_seconds_estimate"] == pytest.approx(
        379.6875 / sge._STERN_PREFLIGHT_MATCH_OPS_PER_SEC
    )
    disabled = estimate(0)
    assert disabled["stern_preflight_match_seconds_estimate"] == 0.0
    assert disabled["stern_preflight_reasons"] == []


@pytest.mark.parametrize(
    ("timeout", "override", "refused"),
    [(0.0, False, True), (10.0, True, False), (0.0, True, False)],
    ids=("refused-without-timeout", "accepted-with-timeout", "unsafe-override"),
)
def test_stern_preflight_extreme_first_trial_work(monkeypatch, timeout, override, refused) -> None:
    calls: list[dict] = []
    matrix = np.hstack([np.eye(60, dtype=np.int8), np.zeros((60, 60), dtype=np.int8)])
    _fake_stern_cpp(monkeypatch, matrix[:1], calls)

    def run():
        return sge.run_stern_low_weight(
            matrix,
            params={"p1": 10, "p2": 10, "window": 12},
            trials=1,
            threads=1,
            low_weight_timeout_sec=timeout,
            unsafe_override_stern_feasibility=override,
        )

    if refused:
        with pytest.raises(ValueError, match="first-trial match-processing"):
            run()
        assert not calls
        return
    payload, _rows = run()
    assert (payload["params"]["p1"], payload["params"]["p2"], payload["params"]["window"]) == (10, 10, 12)
    if timeout:
        assert payload["stern_preflight_feasible"] is True
        assert payload["stern_preflight_match_seconds_estimate"] > 600.0
    else:
        assert calls[0]["unsafe_unbounded_memory"] is True
        assert payload["stern_memory_budget_unbounded"] is True
        assert payload["completion_memory_budget_source"] == "unsafe-override-unbounded"


@pytest.mark.slow
def test_native_stern_empty_subset_family_allocates_no_matching_scratch(tmp_path: Path) -> None:
    """Impossible subset sizes retain the baseline without overflow or large reserves."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    source = tmp_path / "stern_empty_subsets.cpp"
    source.write_text(r"""
#include "../core/low_weight/stern_low_weight.cpp"
int main() {
  Matrix basis(4, 11);
  for (std::size_t i = 0; i < 4; ++i) basis.row(i)[0] = 1ULL << i;
  std::vector<int> perm(11);
  std::iota(perm.begin(), perm.end(), 0);
  const std::vector<int> pivots{0, 1, 2, 3};
  const int huge = std::numeric_limits<int>::max();
  for (const auto sizes : {std::pair<int, int>{huge, huge}, {huge, 0},
                           {0, huge}, {3, 0}, {0, 3}}) {
    SternConfig cfg;
    cfg.p1 = sizes.first;
    cfg.p2 = sizes.second;
    cfg.prune_by_best = false;
    cfg.window = 2;
    SearchState state;
    SternEvaluationScratch scratch;
    low_weight::Rng rng(1);
    run_stern_for_permutation(basis, perm, pivots, cfg, nullptr, 1, rng, state, scratch);
    if (state.best_weight != 1 || state.row_store.size() != 4 ||
        scratch.left_index_slab.capacity() != 0 || scratch.left_row_slab.capacity() != 0 ||
        scratch.row_group_value.capacity() != 0 || scratch.row_window_value.capacity() != 0 ||
        scratch.right.capacity() != 0 || state.stern_birthday_executed)
      return 1;
  }
  return 0;
}
""")
    binary = tmp_path / "stern_empty_subsets"
    flags = ["-std=c++17", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all", "-pthread"]
    include = ["-I", str(ROOT / "src/cpp/cli"), "-I", str(ROOT / "src/cpp/core")]
    built = subprocess.run(
        [compiler, *flags, *include, str(source), "-o", str(binary)], capture_output=True, text=True, timeout=120
    )
    markers = ("unsupported option", "unknown argument", "cannot find -lubsan")
    if built.returncode and any(marker in built.stderr.lower() for marker in markers):
        pytest.skip("compiler does not support UBSan")
    assert built.returncode == 0, built.stderr
    checked = subprocess.run([str(binary)], capture_output=True, text=True, timeout=15)
    assert checked.returncode == 0, checked.stdout + checked.stderr


# --- stability stop and seeds --------------------------------------------------------


@pytest.mark.parametrize("cc_walk", [False, True], ids=["uniform", "cc-confirmation"])
def test_native_stern_stability_accepts_only_full_batches(cc_walk: bool) -> None:
    native = pytest.importorskip("autkit._stern_ge_lw_native")
    options = {"seed": 1, "threads": 1, "seed_count": 1, "p1": 1, "p2": 1, "window": 1, "stab_trials": 2}
    options |= {"stab_target": 1, "stable_cw": True, "low_weight_class_count": 1, "input_rank": 3}
    if cc_walk:
        options["cc_walk"] = True
    full = 6 if cc_walk else 4
    partial, _ = native.run_stern_ge_low_weight_packed(np.eye(3, dtype=np.int8), iter_count=full - 1, **options)
    complete, _ = native.run_stern_ge_low_weight_packed(np.eye(3, dtype=np.int8), iter_count=full, **options)
    assert partial["low_weight_stop_reason"] == "trial-budget"
    assert complete["low_weight_stop_reason"] == "stability-target"
    if cc_walk:
        assert partial["stern_cc_confirmation_used"] is True
        assert partial["stern_cc_confirmation_passed"] is False
        assert complete["stern_cc_confirmation_passed"] is True
    else:
        assert (partial["low_weight_batches_done"], complete["low_weight_batches_done"]) == (1, 2)


@pytest.mark.parametrize("threads", [1, 4])
def test_stern_cc_stability_confirms_while_heavier_rows_are_rejected(threads: int) -> None:
    # Stern's CC walks confirm a stability stop on independent batches, and only a change in the watched classes is
    # growth: the Golay code's heavier words, which the retention gate rejects all along, are not. Counting them would
    # make every batch grow, so the stop would never fire and a call without a timer would never end; that shows here as
    # the cutoff's "timeout".
    payload, rows = find_low_weight_codewords(
        golay24(),
        low_weight_method="stern",
        low_weight_params={"geUpdate": "cc1"},
        stab_target=20,
        threads=threads,
        low_weight_timeout_sec=60.0,
        max_exhaustive_rows=0,
        completion_mode="off",
        decompose=False,
        seed=1,
    )
    assert payload["low_weight_stop_reason"] == "stability-target"
    assert payload["stern_cc_confirmation_passed"] is True
    assert int(payload["native_stream_pruned_rows"]) > 0
    assert rows is not None


def test_stern_zero_stability_pair_contract_across_public_and_binding(monkeypatch) -> None:
    native = pytest.importorskip("autkit._stern_ge_lw_native")
    message = "stab_trials must be positive when stab_target > 0"

    class ShapeOnlyMatrix:
        shape = (2, 2)

    reached = _forbid(monkeypatch, "validate_tb_layout", "gf2_rref_basis", "_run_stern_ge_cpp")
    with pytest.raises(ValueError, match=message):
        sge.run_stern_low_weight(ShapeOnlyMatrix(), trials=1, stab_trials=0, stab_target=1, threads=1)
    assert reached == []

    matrix = np.eye(2, dtype=np.int8)
    with pytest.raises(ValueError, match=message):
        native.run_stern_ge_low_weight_packed(matrix, iter_count=1, stab_trials=0, stab_target=1, stable_cw=True)
    disabled, _rows = native.run_stern_ge_low_weight_packed(
        matrix, iter_count=1, stab_trials=0, stab_target=0, stable_cw=True
    )
    assert disabled["low_weight_stability_enabled"] is False


def test_stern_seeds_stop_on_their_own_stability_at_any_thread_count() -> None:
    """Every seed runs in its own state, so one and four workers run and report the same seeds."""
    reports = []
    for threads in (1, 4):
        payload, _rows = sge.run_stern_low_weight(
            np.asarray([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 1]], dtype=np.int8),
            seed=3,
            seed_count=4,
            trials=64,
            stab_trials=2,
            stab_target=2,
            threads=threads,
            max_vectors=0,
            low_weight_class_count=1,
            params={"p1": 1, "p2": 1, "window": 1},  # two free columns host a window of 1
        )
        assert payload["seeds"] == payload["planned_seeds"] == [3, 4, 5, 6]
        reports.append((payload["seed_runs"], payload["low_weight_stop_reason"], payload["low_weight_trials_done"]))
    assert reports[0] == reports[1]


def test_stern_class_zero_stability_tracks_rank_support_frontier() -> None:
    nb = pytest.importorskip("autkit._stern_ge_lw_native")
    payload, _rows = nb.run_stern_ge_low_weight_packed(
        np.asarray([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 1]], dtype=np.int8),
        seed=3,
        seed_count=1,
        iter_count=1000,
        threads=1,
        max_vectors=0,
        p1=1,
        p2=1,
        window=3,
        prune_by_best=False,
        stable_cw=True,
        stab_trials=8,
        stab_target=2,
        low_weight_class_count=0,
        rank_aware_exit=False,
        input_rank=3,
        include_basis_rows=True,
    )
    assert payload["weight_counts"]["1"] == 1
    assert payload["weight_counts"]["2"] == 2
    assert payload["low_weight_trials_done"] == 24
    assert payload["low_weight_stop_reason"] == "stability-target"


def test_uniform_stern_lane_stops_at_stability_target() -> None:
    """Independent uniform trials stop at the stability target, whatever budget remains."""
    nb = pytest.importorskip("autkit._stern_ge_lw_native")
    matrix = np.asarray([[1, 0, 1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 1, 0, 0, 1], [0, 0, 0, 0, 1, 1, 1, 0]], np.int8)

    def probe(budget: int) -> dict:
        payload, _rows = nb.run_stern_ge_low_weight_packed(
            matrix,
            seed=23,
            seed_count=1,
            iter_count=budget,
            threads=1,
            max_vectors=0,
            p1=1,
            p2=1,
            window=3,
            prune_by_best=False,
            stable_cw=True,
            stab_trials=2,
            stab_target=4,
            low_weight_class_count=1,
            rank_aware_exit=False,
            input_rank=3,
            include_basis_rows=False,
        )
        return payload

    stopped = probe(16)
    assert stopped["low_weight_stop_reason"] == "stability-target"
    assert stopped["low_weight_stable_batches"] == 4
    # The first batch initializes the snapshot and cannot count as stable.
    assert stopped["low_weight_batches_done"] >= 5
    assert stopped["low_weight_trials_done"] == stopped["low_weight_batches_done"] * 2 < 16
    for budget in (32, 128):
        assert probe(budget)["low_weight_trials_done"] == stopped["low_weight_trials_done"]


@pytest.mark.parametrize(("explicit", "expected"), [({}, 1), ({"rankAwareExit": False}, 0)])
def test_stern_rank_aware_exit_defaults_on_for_the_stable_frontier_path(monkeypatch, explicit, expected) -> None:
    """`rankAwareExit` is on when class_count is 0 and stability is on, unless the caller says otherwise."""
    calls: list[dict] = []
    _fake_stern_cpp(monkeypatch, np.zeros((0, 4), dtype=np.int8), calls)
    sge.run_stern_low_weight(
        np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.int8),
        trials=8,
        seed_count=1,
        threads=1,
        max_vectors=0,
        low_weight_class_count=0,
        stab_trials=40,
        stab_target=1024,
        params=explicit,
    )
    assert int(calls[-1]["params"]["rankAwareExit"]) == expected


def test_stern_rank_aware_exit_is_off_by_default() -> None:
    """Default `rankAwareExit=0` on the one-class path keeps desauto-correct rows (QGPU n88 order 22)."""
    H = repo_code("qgpu/n88_k8_d10")["hx"].astype(np.int8)
    payload = af.find_automorphisms(
        H, backend="desauto", low_weight_method="stern", trials=8000, threads=0, low_weight_class_count=1
    )
    assert int(payload["order"]) == 22


def test_stern_rank_aware_exit_stops_early_once_retained_classes_span_rank() -> None:
    """Opt-in rankAwareExit stops high-rank stab_target=0 Stern searches once retained classes span and stabilize."""
    matrix = np.zeros((30, 90), dtype=np.int8)
    for row in range(30):
        matrix[row, 3 * row : 3 * (row + 1)] = 1
    off_payload, off_rows = find_low_weight_codewords(
        matrix,
        low_weight_method="stern",
        decompose=False,  # one rank-30 code of disjoint blocks, searched whole
        trials=256,
        stab_trials=16,
        stab_target=0,
        low_weight_class_count=0,
        max_exhaustive_rows=0,
        seed=7,
        threads=1,
    )
    on_payload, on_rows = find_low_weight_codewords(
        matrix,
        low_weight_method="stern",
        decompose=False,  # one rank-30 code of disjoint blocks, searched whole
        low_weight_params={"rankAwareExit": True},
        trials=256,
        stab_trials=16,
        stab_target=0,
        low_weight_class_count=0,
        max_exhaustive_rows=0,
        seed=7,
        threads=1,
    )
    assert off_payload["low_weight_stop_reason"] == "trial-budget"
    assert on_payload["low_weight_stop_reason"] == "stability-target"
    assert int(on_payload["low_weight_trials_done"]) < int(off_payload["low_weight_trials_done"])
    assert int(on_payload["rank_support_span_rank"]) == 30
    assert np.array_equal(on_rows, off_rows)


# --- automatic weight ceiling and the seed frontier --------------------------------


def _disjoint_weight8_rows() -> np.ndarray:
    """32 disjoint weight-8 rows over 1200 columns: rank 32, min row weight 8."""
    generator = np.zeros((32, 1200), dtype=np.int8)
    for r in range(32):
        generator[r, r * 8 : (r + 1) * 8] = 1
    return generator


@pytest.mark.parametrize(
    ("wide", "kwargs", "expected_ceiling"),
    [
        (True, {"low_weight_class_count": 1}, 16),  # one-class prefix on a wide input: 2 * min row weight
        (True, {"low_weight_class_count": 0}, None),  # the rank frontier may need heavier classes
        (True, {"low_weight_class_count": 3}, None),
        (False, {}, None),  # cols < 1024
        (True, {"params": {"weightCeiling": 9}}, 9),  # explicit bounds win
        (True, {"params": {"weightFloor": 2}}, None),
    ],
    ids=("one-class", "frontier", "three-classes", "narrow", "explicit-ceiling", "explicit-floor"),
)
def test_stern_auto_weight_ceiling_policy(monkeypatch, wide, kwargs, expected_ceiling) -> None:
    generator = _disjoint_weight8_rows() if wide else np.array([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=np.int8)
    calls: list[dict] = []
    _fake_stern_cpp(monkeypatch, generator[:1], calls)
    payload, _ = sge.run_stern_low_weight(generator, trials=8, seed_count=1, threads=1, max_vectors=0, **kwargs)
    params = calls[-1]["params"]
    assert params.get("weightCeiling") == expected_ceiling
    automatic = expected_ceiling is not None and "params" not in kwargs
    assert params.get("sternWeightCeilingAuto", False) is automatic
    assert payload["params"].get("sternWeightCeilingAuto", False) is automatic


@pytest.mark.parametrize(
    ("bounds", "expected_classes", "expected_rank"),
    [({}, [1, 3], 21), ({"weightCeiling": 2}, [1], 1), ({"weightFloor": 3}, [3], 20)],
    ids=("automatic-ceiling", "explicit-ceiling", "explicit-floor"),
)
def test_stern_weight_bounds_and_rank21_seed_frontier(bounds, expected_classes, expected_rank) -> None:
    """The automatic search prune cannot erase heavier rank-support seeds; explicit
    bounds stay authoritative over both stochastic and preserved seed rows."""
    pytest.importorskip("autkit._stern_ge_lw_native")
    # Rank 21 (above automatic exact completion): weight-1 class plus 20 weight-3 seeds.
    generator = np.zeros((21, 1024), dtype=np.int8)
    generator[0, 0] = 1
    for row in range(1, 21):
        generator[row, 1 + 3 * (row - 1) : 4 + 3 * (row - 1)] = 1
    payload, vectors = sge.run_stern_low_weight(
        generator,
        seed=7,
        seed_count=1,
        trials=1,
        threads=1,
        low_weight_class_count=1,
        params={"autkitCompleteRank": 20, **bounds},
    )
    assert payload["completion_exact"] is False
    assert payload["stern_auto_search_ceiling_seed_frontier_bypass"] is (not bounds)
    if not bounds:
        assert payload["params"]["weightCeiling"] == 2
        assert payload["params"]["sternWeightCeilingAuto"] is True
        # The native store owns the weight-1 seed; only the heavier class crosses the Python frontier.
        assert payload["input_generator_seed_rows_python_added"] == 20
    else:
        assert "sternWeightCeilingAuto" not in payload["params"]
    assert payload["retained_weight_classes"] == payload["rank_supporting_weight_classes"] == expected_classes
    assert payload["rank_support_span_rank"] == expected_rank
    assert sge.gf2_rref_basis(vectors)[0].shape[0] == expected_rank
    _assert_rows_reduce_to_zero(generator, vectors)


# --- window width, key width and the adaptive window ------------------------------


@pytest.mark.parametrize(
    ("params", "rank", "cols", "applied"),
    [
        ({"window": 10}, 5, 30, 10),  # within the bound
        ({"window": 12}, 5, 30, 12),  # 25 free columns host at most 12
        ({}, 5, 12, 3),  # the default window adapts to 7 free columns
        ({}, 5, 6, 0),  # one free column hosts no window
        ({"window": 0}, 5, 6, 0),
    ],
    ids=["explicit-within", "explicit-at-the-bound", "default", "default-no-window", "explicit-no-window"],
)
def test_merged_stern_params_keep_a_hostable_window(params, rank, cols, applied) -> None:
    merged = sge._merged_stern_params(params=params, trials=None, threads=1, rank=rank, cols=cols)
    assert merged["window"] == applied


@pytest.mark.parametrize(
    ("window", "rank", "cols", "limit"),
    [(20, 5, 30, 12), (4, 5, 6, 0), (64, 10, 200, 63), (200, 10, 200, 63)],
    ids=["above-free-columns", "one-free-column", "above-key-width", "far-above-key-width"],
)
def test_an_explicit_window_the_code_cannot_host_raises(window, rank, cols, limit) -> None:
    # It ran at the bound before, so the call ran another window than the one it asked for.
    with pytest.raises(ValueError, match=rf"window'\]={window} is wider .* at most {limit}"):
        sge._merged_stern_params(params={"window": window}, trials=None, threads=1, rank=rank, cols=cols)


def _key_width_fixture() -> np.ndarray:
    a = np.random.default_rng(11).integers(0, 2, size=(8, 200), dtype=np.uint8)
    return np.concatenate([np.eye(8, dtype=np.uint8), a], axis=1).astype(np.int8)


def test_a_window_above_the_key_width_raises_before_the_search() -> None:
    with pytest.raises(ValueError, match=r"at most 63"):
        sge.run_stern_low_weight(
            _key_width_fixture(),
            params={"window": 200},
            seed=5,
            trials=200,
            threads=1,
            max_vectors=0,
            low_weight_class_count=1,
        )


def test_stern_birthday_not_executed_for_direct_native_window_above_key_width() -> None:
    """Raw native callers bypass the adapter clamp; the kernel reports the negative witness."""
    pytest.importorskip("autkit._stern_ge_lw_native")
    gen = _key_width_fixture()
    binding, _rows = sge._stern_ge_lw_native_module().run_stern_ge_low_weight_packed(
        gen,
        seed=1,
        seed_count=1,
        iter_count=32,
        threads=1,
        max_vectors=0,
        low_weight_class_count=1,
        p1=1,
        p2=1,
        window=64,
    )
    assert binding["status"] == "ok", binding
    assert binding["stern_window_exceeds_key_width"] is True
    assert binding["stern_birthday_executed"] is False


def test_adaptive_window_can_lower_as_well_as_raise() -> None:
    """The opt-in adaptive window targets ceil(log2(L1*L2 / T)) in both directions;
    a raise-only rule never fired at the shipped operating points."""
    matrix = np.random.default_rng(5).integers(0, 2, size=(40, 128), dtype=np.int8)

    def run(adaptive: bool) -> dict:
        payload, _rows = sge.run_stern_low_weight(
            matrix,
            params={"adaptiveWindow": adaptive, "window": 12, "windowTargetMatches": 256},
            trials=2000,
            seed=3,
            threads=1,
            tb=1,
            low_weight_class_count=1,
        )
        return payload

    off, on = run(False), run(True)
    assert int(off["stern_adaptive_window_lowers"]) == int(off["stern_adaptive_window_raises"]) == 0
    assert int(off["stern_effective_window_min"]) == int(off["stern_effective_window_max"]) == 12
    # k1*k2 = 400 against 256 puts the balance point at 1; zero would disable windowed matching.
    assert int(on["stern_adaptive_window_lowers"]) > 0
    assert 1 <= int(on["stern_effective_window_min"]) <= int(on["stern_effective_window_max"]) < 12
    assert on["min_weight"] == off["min_weight"]


# --- tb=3 tripled Pauli layout --------------------------------------------------------


def test_stern_tb3_reports_pauli_rowspace_minimum_and_preserves_tripling() -> None:
    """The [[5,1,3]] stabilizer witness is reported in block-support units."""
    hx = np.array([[1, 0, 0, 1, 0], [0, 1, 0, 0, 1], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0]], dtype=np.int8)
    hz = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [1, 0, 0, 0, 1]], dtype=np.int8)
    qpcm = np.hstack([hx, hz, hx ^ hz]).astype(np.int8)
    coefficients = ((np.arange(1, 1 << qpcm.shape[0])[:, None] >> np.arange(qpcm.shape[0])) & 1).astype(np.int8)
    rowspace = (coefficients @ qpcm) & 1
    n = hx.shape[1]
    expected_min = int(np.count_nonzero(rowspace[:, :n] | rowspace[:, n : 2 * n], axis=1).min())

    payload, vectors = af.find_low_weight_codewords(
        qpcm,
        low_weight_method="stern",
        trials=128,
        threads=1,
        seed=11,
        tb=3,
        max_vectors=0,
        low_weight_class_count=1,
        low_weight_params={"p1": 1, "p2": 1, "window": 3, "windowsPerEval": 2},
    )
    assert payload["resolved_weight_metric"] == "block-support"
    assert int(payload["min_weight"]) == expected_min == min(map(int, payload["weight_counts"]))
    assert payload["weight_counts"] == payload["tb_weight_counts"]
    assert np.array_equal(vectors[:, 2 * n :], vectors[:, :n] ^ vectors[:, n : 2 * n])


@pytest.mark.parametrize("block_cols", [1, 63, 64, 65])
def test_native_stern_requires_tripled_certificate(block_cols) -> None:
    """The native lower bound needs X+Z, including slices crossing packed words."""
    x = np.zeros((2, block_cols), dtype=np.int8)
    z = np.zeros_like(x)
    x[0, 0] = 1
    z[1, -1] = 1
    valid = np.ascontiguousarray(np.hstack([x, z, x ^ z]))
    invalid = valid.copy()
    invalid[1, -1] ^= 1

    native = pytest.importorskip("autkit._stern_ge_lw_native")
    assert native.run_stern_ge_low_weight_packed(valid, tb=3, iter_count=1, threads=1)[0]["status"] == "ok"
    with pytest.raises(ValueError, match="tb=3 layout requires the third block equal to X\\+Z over GF\\(2\\)"):
        native.run_stern_ge_low_weight_packed(invalid, tb=3, iter_count=1, threads=1)


def test_stern_live_rank_frontier_preserves_tripled_rank_support() -> None:
    base = np.hstack(
        [np.eye(18, dtype=np.int8), np.random.default_rng(20260722).integers(0, 2, size=(18, 30), dtype=np.int8)]
    )
    payload, rows = sge.run_stern_low_weight(
        np.hstack([base, np.zeros_like(base), base]),
        trials=64,
        seed=9,
        threads=1,
        stab_trials=1,
        stab_target=4,
        low_weight_class_count=0,
        tb=3,
    )
    assert rows.shape[0] > 0
    assert payload["rank_support_span_rank"] == payload["input_rank"]
    assert payload["rank_frontier_weight"] == max(payload["rank_supporting_weight_classes"])


# --- eh128 low weight fill ---

A4_EH128 = 85_344


def _eh128_generator() -> np.ndarray:
    """Rows of weight >= 4 of the 7-fold polar tensor matrix (the EH128 generator)."""
    rows = ["1"]
    for _ in range(7):
        rows = [part for row in rows for part in (row + row, row + "0" * len(row))]
    return np.asarray([[int(bit) for bit in row] for row in rows[:-1] if row.count("1") >= 4], dtype=np.int8)


@pytest.mark.medium
@pytest.mark.parametrize(
    ("lw_mode", "trials", "extra"),
    [
        ("random-ge", 22_000, {}),
        (
            "stern",
            4_000,
            # Rank 120 of 128 columns leaves 8 free columns, which host a window of at most 4.
            {"low_weight_params": {"p1": 2, "p2": 2, "window": 4, "weightFloor": 4, "weightCeiling": 4}},
        ),
    ],
)
def test_eh128_fills_exact_weight_four_class(lw_mode: str, trials: int, extra: dict[str, object]) -> None:
    generator = _eh128_generator()
    assert generator.shape == (120, 128)
    payload, rows = find_low_weight_codewords(
        generator,
        low_weight_method=lw_mode,
        tb=1,
        trials=trials,
        seed=1,
        threads=0,
        low_weight_class_count=1,
        max_exhaustive_rows=0,
        max_vectors=0,
        stab_target=0,
        low_weight_timeout_sec=0.0,
        **extra,
    )
    if lw_mode == "random-ge":
        assert payload["heuristic_memory_preflight_feasible"] is True
        assert int(payload["heuristic_memory_budget_row_capacity"]) >= A4_EH128
    assert payload["retained_weight_classes"] == [4]
    assert rows.shape == (A4_EH128, 128)
    assert np.all(np.sum(rows, axis=1) == 4)
    assert np.unique(rows, axis=0).shape[0] == A4_EH128
    assert low_weight_feed._rowspace_offending_row_count(generator, rows) == 0


# --- stern pq feasibility guard ---

# The bound `pqFeasibilityBound=0` resolves to, restated so a change to either
# side of the Python/C++ mirror has to be made deliberately.
AUTOMATIC_BOUND = 1e15


def estimated_matches(rank: int, p1: int, p2: int, window: int) -> float:
    """The engine's estimate, restated independently (configured window, adaptiveWindow off)."""
    k1 = max(1, min(rank - 1, rank // 2))
    return math.comb(k1, p1) * math.comb(rank - k1, p2) / (2.0**window)


def run_stern(
    matrix: np.ndarray,
    *,
    p1: int,
    p2: int,
    window: int,
    tb: int = 1,
    bound: float | None = None,
    iters: int = 40,
    adaptive: bool | None = None,
    unsafe_work: bool = False,
) -> dict | ValueError:
    """One raw in-process Stern run: its payload, or the refusal it raised."""
    kwargs: dict[str, object] = {"p1": p1, "p2": p2, "window": window, "tb": tb, "iter_count": iters}
    kwargs |= {"seed_count": 1, "low_weight_class_count": 1, "unsafe_unbounded_work": unsafe_work}
    if bound is not None:
        kwargs["pq_feasibility_bound"] = bound
    if adaptive is not None:
        kwargs["adaptive_window"] = adaptive
    try:
        payload, _rows = sge._stern_ge_lw_native_module().run_stern_ge_low_weight_packed(
            np.ascontiguousarray(matrix, dtype=np.int8), **kwargs
        )
    except ValueError as exc:
        return exc
    return dict(payload)


def was_refused(result: dict | ValueError) -> bool:
    return isinstance(result, ValueError) and "combinatorially infeasible" in str(result)


@pytest.fixture(scope="module")
def small_matrix() -> np.ndarray:
    return corpus("codetables/n40k4")["s"].astype(np.int8)


def _absurd_matrix() -> np.ndarray:
    """A wide-rank input on which p1=p2=8 is combinatorially hopeless."""
    return np.random.default_rng(7).integers(0, 2, size=(512, 2048), dtype=np.int8)


def test_omitted_and_explicitly_zero_bounds_resolve_identically(small_matrix):
    """Zero selects the automatic bound rather than disabling the guard."""
    a = run_stern(small_matrix, p1=2, p2=2, window=12)
    b = run_stern(small_matrix, p1=2, p2=2, window=12, bound=0.0)
    assert isinstance(a, dict) and isinstance(b, dict)
    for field in ("min_weight", "weight_counts", "retained_weight_classes", "rows_v"):
        assert a[field] == b[field]
    for payload in (a, b):
        assert payload["stern_feasibility_bound_requested"] == 0
        assert payload["stern_feasibility_bound_applied"] == AUTOMATIC_BOUND
        assert payload["stern_feasibility_bound_defaulted"] is True


@pytest.mark.parametrize("p1,p2", list(itertools.product((1, 2), (1, 2))))
@pytest.mark.parametrize("tb", (1, 2))
def test_guard_makes_no_false_refusals_on_the_feasible_set(small_matrix, p1, p2, tb):
    """Every cell that completes without the guard completes with the tightest admitting bound."""
    unguarded = run_stern(small_matrix, p1=p1, p2=p2, window=12, tb=tb)
    assert isinstance(unguarded, dict), unguarded
    bound = estimated_matches(int(unguarded["input_rank"]), p1, p2, 12)
    guarded = run_stern(small_matrix, p1=p1, p2=p2, window=12, tb=tb, bound=max(bound, 1e-9))
    assert isinstance(guarded, dict), guarded


def test_guard_refuses_every_configuration_above_the_bound():
    """100% refusal on the infeasible set, with the estimate inputs named."""
    matrix = np.random.default_rng(7).integers(0, 2, size=(512, 2048), dtype=np.int8)
    for p1, p2, window in [(2, 2, 8), (2, 2, 12), (2, 1, 4), (1, 2, 4)]:
        assert estimated_matches(512, p1, p2, window) > 1e5
        result = run_stern(matrix, p1=p1, p2=p2, window=window, bound=1e5)
        assert was_refused(result), f"({p1},{p2},w={window}) not refused: {result}"
        message = str(result)
        assert "birthday matches per window" in message and "input_rank=512" in message
        assert f"p1={p1}" in message and f"p2={p2}" in message and f"window={window}" in message


def _panel_matrix(case_id: str) -> np.ndarray:
    """One tripled panel matrix (QGPU [[56,8,7]] or the compact affine permutation [[1152,580]])."""
    key = case_id.replace("-", "_")
    with np.load(ROOT / "tests" / "data" / "stern_pq_panel.npz") as data:
        return np.unpackbits(data[key], axis=1, count=int(data[f"{key}_cols"]))


@pytest.mark.parametrize(
    "case_id,p1,p2,bound,refused_off,refused_on",
    # The fixtures move the estimate in opposite directions, so each has its own bound.
    [("qgpu-56-8-7", 1, 1, 1.0, False, True), ("affine-permutation-primary", 2, 2, 1000.0, True, False)],
)
def test_toggling_the_adaptive_window_moves_the_verdict_with_the_window(
    case_id, p1, p2, bound, refused_off, refused_on
):
    """The estimate is L1*L2 / 2**w_eff and the verdict follows the effective window."""
    for adaptive, expected_refusal in ((False, refused_off), (True, refused_on)):
        common = dict(p1=p1, p2=p2, window=12, tb=3, iters=1, adaptive=adaptive)
        payload = run_stern(_panel_matrix(case_id), **common)
        assert isinstance(payload, dict), payload
        bits = int(payload["stern_estimated_window_bits"])
        assert (bits == 12) is (not adaptive)
        assert float(payload["stern_estimated_window_matches"]) == pytest.approx(
            float(payload["stern_window_left_entries"]) * float(payload["stern_window_right_entries"]) / 2.0**bits,
            rel=1e-5,
        )
        result = run_stern(_panel_matrix(case_id), bound=bound, **common)
        assert was_refused(result) is expected_refusal, f"{case_id} adaptive={adaptive}: {str(result)[:400]}"
        if expected_refusal:
            assert "window=12" in str(result) and "effective_window=" in str(result)


def test_the_adapter_resolves_the_kernel_effective_window():
    """The public adapter reports the effective window and estimate the kernel derives."""
    matrix = _panel_matrix("qgpu-56-8-7")
    for adaptive in (False, True):
        payload, _rows = sge.run_stern_low_weight(
            matrix,
            params={"adaptiveWindow": adaptive, "p1": 1, "p2": 1, "window": 12},
            trials=1,
            seed=11,
            threads=1,
            tb=3,
            low_weight_class_count=1,
        )
        raw = run_stern(matrix, p1=1, p2=1, window=12, tb=3, iters=1, adaptive=adaptive)
        assert isinstance(raw, dict), raw
        assert int(payload["stern_estimated_window_bits"]) == int(raw["stern_estimated_window_bits"])
        assert float(payload["stern_estimated_window_matches"]) == pytest.approx(
            float(raw["stern_estimated_window_matches"]), rel=1e-5
        )


def _raw_binding_run(matrix: np.ndarray, **overrides: object) -> dict:
    """Call the in-process binding the way a raw caller would, with no adapter."""
    kwargs: dict[str, object] = {"seed": 1, "seed_count": 1, "iter_count": 1, "threads": 1, "max_vectors": 0}
    kwargs |= {"low_weight_class_count": 1, "tb": 1, "p1": 1, "p2": 1, "window": 12, **overrides}
    payload, _rows = sge._stern_ge_lw_native_module().run_stern_ge_low_weight_packed(matrix, **kwargs)
    return dict(payload)


def test_automatic_bound_refuses_an_absurd_request():
    """An omitted bound must not be a way to request the impossible."""
    matrix = _absurd_matrix()
    assert estimated_matches(512, 8, 8, 12) > AUTOMATIC_BOUND
    with pytest.raises(ValueError) as excinfo:
        _raw_binding_run(matrix, p1=8, p2=8)
    message = str(excinfo.value)
    assert "unsafe_unbounded_work" in message and "automatic bound" in message
    assert "p1=8" in message and "p2=8" in message and "input_rank=512" in message


def test_the_refusal_precedes_the_live_set_plan_and_the_search():
    """The guarded run reports the feasibility refusal; only the opt-out exposes the
    memory planner behind it. Neither runs the search."""
    matrix = _absurd_matrix()
    guarded = run_stern(matrix, p1=8, p2=8, window=12, iters=1)
    assert was_refused(guarded) and "memory budget" not in str(guarded)
    with pytest.raises((ValueError, MemoryError)) as excinfo:
        _raw_binding_run(matrix, p1=8, p2=8, unsafe_unbounded_work=True)
    assert "combinatorially infeasible" not in str(excinfo.value)
    assert "memory budget" in str(excinfo.value)


def test_a_positive_bound_is_authoritative_over_the_unsafe_opt_out(small_matrix):
    """The opt-out only removes the AUTOMATIC bound, never a declared one."""
    result = run_stern(small_matrix, p1=2, p2=2, window=12, bound=1e-9, unsafe_work=True)
    assert was_refused(result), str(result)[:400]
    assert "declared bound" in str(result)


def test_the_python_override_waives_the_native_bound(small_matrix):
    """`unsafe_override_stern_feasibility` must reach the native work bound."""
    for override in (True, False):
        payload, _rows = sge.run_stern_low_weight(
            small_matrix,
            params={"p1": 1, "p2": 1, "window": 12},
            trials=4,
            seed=5,
            threads=1,
            tb=1,
            low_weight_class_count=1,
            unsafe_override_stern_feasibility=override,
        )
        assert payload["stern_feasibility_bound_applied"] == (0.0 if override else AUTOMATIC_BOUND)
        assert payload["stern_feasibility_bound_defaulted"] is (not override)


def test_a_stern_search_that_keeps_no_row_returns_an_empty_matrix() -> None:
    # A weight floor above every codeword: the native result has zero packed rows.
    payload, rows = find_low_weight_codewords(
        np.eye(3, dtype=np.int8),
        low_weight_method="stern",
        max_exhaustive_rows=0,
        low_weight_params={"weightFloor": 9},
        low_weight_timeout_sec=0.05,  # no row can pass the floor; the search only runs out its budget
    )
    assert payload["status"] == "ok" and payload["rows_v"] == 0
    assert rows.shape == (0, 3) and rows.dtype == np.int8


@pytest.mark.parametrize(
    ("bounds", "expected_rows", "spans"),
    [
        ({"weightFloor": 2}, [[0, 1, 1], [1, 1, 1]], True),
        ({"weightCeiling": 1}, [[1, 0, 0]], False),
    ],
    ids=("floor", "ceiling"),
)
def test_small_rank_stern_enumeration_applies_the_weight_bounds(bounds, expected_rows, spans) -> None:
    """The exhaustive route chooses its classes and frontier inside the bounds."""
    payload, rows = find_low_weight_codewords(
        np.array([[1, 0, 0], [0, 1, 1]], dtype=np.int8), low_weight_method="stern", low_weight_params=bounds
    )
    assert payload["native_lw_mode"] == "exhaustive"
    assert sorted(rows.tolist()) == expected_rows
    assert payload["completion_spans_input_rank"] is spans


def test_stern_zero_rank_returns_before_dispatch_and_names_no_transport() -> None:
    """The degenerate rowspace returns before the kernel runs: no transport is named."""
    payload, rows = sge.run_stern_low_weight(
        np.zeros((3, 8), dtype=np.int8), trials=4, threads=1, seed=1, seed_count=1, max_vectors=0
    )
    assert payload["input_rank"] == 0
    assert rows.shape == (0, 8)
    assert payload["low_weight_result_transport"] == "not-executed"


def test_a_full_row_store_keeps_the_same_rows_in_every_arrival_order(tmp_path: Path) -> None:
    # At its hard capacity the store keeps a lone lightest class's rows by hash, not by arrival: inserted in many
    # shuffled orders, or split into shards absorbed in many orders, the same rows remain.
    binary = compile_cpp(
        ROOT / "src/cpp/tests/row_store_capacity_order_main.cpp",
        tmp_path / "row_store_capacity_order",
        flags=("-O1",),
        includes=(ROOT / "src" / "cpp", ROOT / "src" / "cpp" / "core"),
        timeout=120,
    )
    completed = run_native([binary], timeout=60)
    assert completed.stdout.strip() == "a full row store keeps the same rows in every arrival order"


def _light_after_full_code() -> np.ndarray:
    """RM(3,5) [32,26,4] plus e0 + e1, rows mixed so that no input row is light: the 32 weight-4 words and more
    fill a small store before the search finds the one weight-2 word."""
    points = np.array(list(itertools.product((0, 1), repeat=5)), dtype=np.int64)
    rows = [np.ones(32, dtype=np.int64)]
    for degree in (1, 2, 3):
        for subset in itertools.combinations(range(5), degree):
            rows.append(np.prod(points[:, subset], axis=1))
    extra = np.zeros(32, dtype=np.int64)
    extra[:2] = 1
    generator = np.vstack([*rows, extra])
    rng = np.random.default_rng(3)
    while True:
        mixed = (rng.integers(0, 2, size=(27, 27)) @ generator % 2).astype(np.int8)
        if np.linalg.matrix_rank(mixed.astype(float)) == 27 and int(mixed.sum(axis=1).min()) >= 8:
            return mixed


def test_a_lighter_class_found_after_a_heavier_one_filled_the_stern_store_stops_alike_on_every_thread_count() -> None:
    # A heavier class fills the store (capacity 27) and the weight-2 word arrives later in the same round: the guard
    # drops the heavier class and the store is no longer full, whichever stream merged first, so one thread
    # and two threads must report the same stop reason at 512 evaluations.
    matrix = _light_after_full_code()
    results = set()
    for threads in (1, 2, 4):
        for _ in range(8 if threads > 1 else 1):
            payload, rows = find_low_weight_codewords(
                matrix,
                low_weight_method="stern",
                seed=71,
                threads=threads,
                trials=4096,
                memory_budget_mb=64,
                max_exhaustive_rows=0,
                low_weight_params={"p1": 1, "p2": 1, "pruneByBest": False},
                engine_options={"memory_guard_rows": 24},
            )
            assert rows is not None
            results.add(
                (
                    payload["low_weight_stop_reason"],
                    payload["low_weight_trials_done"],
                    payload["result_truncated"],
                    _canonical_rows(np.asarray(rows)).tobytes(),
                )
            )
    assert len(results) == 1
    assert next(iter(results))[:3] == ("trial-budget", 4096, False)


@pytest.mark.parametrize(
    ("lane", "trials", "params", "engine"),
    [
        ("plain", 64, {}, {}),
        ("rounds", None, {}, {}),
        ("explicit-seeds", 64, {}, {"stern_seed_count": 4}),
    ],
)
def test_stern_under_a_full_store_returns_the_same_rows_on_every_run_and_thread_count(
    lane: str, trials: int | None, params: dict, engine: dict
) -> None:
    # [I39 | 1]: its 741 weight-2 codewords alone pass the 180-row guard and fill the 4 MiB store (202 rows). The
    # rows the store keeps and the stop no longer depend on which shard's rows arrived first or when the others saw
    # the store fill.
    matrix = np.hstack([np.eye(39, dtype=np.int8), np.ones((39, 1), dtype=np.int8)])
    results = set()
    for threads in (1, 2, 4, 8):
        for _ in range(6):
            payload, rows = find_low_weight_codewords(
                matrix,
                low_weight_method="stern",
                seed=7,
                threads=threads,
                trials=trials,
                memory_budget_mb=4,
                max_exhaustive_rows=0,
                low_weight_params={"p1": 1, "p2": 1, "pruneByBest": False, **params},
                engine_options={"memory_guard_rows": 180, **engine},
            )
            assert rows is not None
            results.add((payload["low_weight_stop_reason"], _canonical_rows(np.asarray(rows)).tobytes()))
    assert len(results) == 1, lane
    assert next(iter(results))[0] == "memory-budget"
