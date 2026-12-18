"""Search cutoffs retain verified rows without claiming completeness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import repo_case, repo_code
from _low_weight_invariant_fixtures import rows_are_in_original_rowspace

from autkit._defaults import low_weight_timeout
from autkit._linalg.packing import PackedRows
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import generation_pipeline, native_runtime
from autkit.bindings import _transport
from autkit.low_weight import _low_weight_common as lwc
from autkit.low_weight import finalization as lwc_finalization
from autkit.low_weight import stern_ge_low_weight as sge
from autkit.runtime.matrix_runtime_io import matrix_binary_blob, read_matrix_binary_blob_packed


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_saturated_search_uses_the_full_native_cutoff(monkeypatch, method):
    """No new words is not a stop condition when stability is disabled."""
    for name in tuple(os.environ):
        if name.startswith("AUTKIT_"):
            monkeypatch.delenv(name)
    # Every information set has the same four unit rows. Stern can additionally
    # emit their six pair sums, and exhausts those long before either deadline.
    matrix = np.pad(np.eye(4, dtype=np.int8), ((0, 0), (0, 12)))
    for budget in (0.0, 0.04):
        trials = 32 if budget == 0.0 else 2_000_000_000
        if method == "stern":
            from autkit import _stern_ge_lw_native

            payload, rows = _stern_ge_lw_native.run_stern_ge_low_weight_packed(
                matrix,
                seed=7,
                threads=1,
                iter_count=trials,
                low_weight_class_count=16,
                memory_budget_mb=128,
                memory_guard_rows=1000,
                stab_trials=1,
                stab_target=0,
                low_weight_timeout_sec=budget,
                window=1,
                prune_by_best=False,
            )
            rows = PackedRows(rows, matrix.shape[1]).dense()
        else:
            from autkit import _automorphism_native

            argv = "--threads 1 --seed 7 --tb 1 --low-weight-class-count 16 --max-vectors 0 --memory-budget-mb 128"
            argv += f" --memory-guard-rows 1000 --stab-trials 1 --stab-target 0 --low-weight-timeout-sec {budget}"
            argv += f" --backend none --lw-mode random-ge --max-exhaustive-rows 0 --trials {trials}"
            argv += " --no-adaptive-weight-trials"
            payload, rows = _automorphism_native.run_native_low_weight(matrix, argv=argv.split())
            rows = read_matrix_binary_blob_packed(rows).dense()
        rows = np.asarray(rows, dtype=np.int8)
        assert payload["low_weight_stop_reason"] == ("trial-budget" if budget == 0.0 else "timeout")
        assert payload["low_weight_stability_enabled"] is False
        assert payload["low_weight_timeout_scope"] == "native-search-including-seed-setup"
        assert payload["native_search_sec"] >= budget
        assert rows_are_in_original_rowspace(matrix, rows)
        assert len(rows) == len(np.unique(rows, axis=0))
        assert {row.tobytes() for row in matrix} <= {row.tobytes() for row in rows}
        if budget == 0.0:
            assert len(rows) == (10 if method == "stern" else 4)


# =============================================================================
# Resolution: explicit kwarg wins, None defers to params, zero disables
# =============================================================================


@pytest.mark.parametrize(
    ("explicit", "params", "expected"),
    [
        (None, None, low_weight_timeout(None)),
        (None, {}, low_weight_timeout(None)),
        (None, {"lowWeightTimeoutSec": 3}, 3.0),
        (0.0, {"lowWeightTimeoutSec": 3}, 0.0),
        (2, {"lowWeightTimeoutSec": 3}, 2.0),
        (-5, {"lowWeightTimeoutSec": 3}, ValueError),
        (-5, None, ValueError),
    ],
)
def test_effective_timeout_resolution(explicit, params, expected) -> None:
    args = (explicit,) if params is None else (explicit, params)
    if expected is ValueError:
        with pytest.raises(ValueError, match="non-negative finite real"):
            lwc.effective_low_weight_timeout(*args)
    else:
        assert lwc.effective_low_weight_timeout(*args) == expected


def test_degenerate_path_reports_the_requested_timeout() -> None:
    # A rank-0 matrix takes the early-return path; the reported timeout is still the requested one.
    payload, _ = sge.run_stern_low_weight(
        np.zeros((2, 4), dtype=np.int8),
        low_weight_timeout_sec=5.0,
        trials=8,
        stab_trials=1,
        stab_target=1,
        threads=1,
    )
    assert payload["rows_v"] == 0
    assert payload["low_weight_timeout_sec"] == 5.0


# =============================================================================
# Real native deadlines (in a child process so a lost deadline cannot wedge pytest)
# =============================================================================


def _run_child(script: str, timeout: float) -> dict:
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout)
    assert completed.returncode == 0, completed.stderr
    line = next(line for line in completed.stdout.splitlines() if line.startswith("AUT_RESULT="))
    return json.loads(line.removeprefix("AUT_RESULT="))


def test_random_ge_timeout_interrupts_large_stability_batch(tmp_path: Path) -> None:
    if not native_runtime._automorphism_native_extension_available():
        pytest.skip("native low-weight extension unavailable")
    payload = _run_child(
        f"""
import json
import numpy as np
from autkit.automorphism import automorphism_finder as af

matrix = np.random.default_rng(7).integers(0, 2, size=(18, 48), dtype=np.int8)
for idx, row in enumerate(matrix):
    if not row.any():
        matrix[idx, idx % matrix.shape[1]] = 1
payload, _ = af.find_low_weight_codewords(
    matrix, tmp_dir={str(tmp_path)!r}, low_weight_method="random-ge", max_exhaustive_rows=0,
    trials=1_000_000, stab_trials=1_000_000, stab_target=1_000_000, threads=1, max_vectors=64,
    low_weight_class_count=1, low_weight_timeout_sec=0.02,
)
keys = ("low_weight_stop_reason", "status", "low_weight_timeout_status", "low_weight_class_complete",
        "low_weight_timeout_sec")
print("AUT_RESULT=" + json.dumps({{key: payload[key] for key in keys}}))
""",
        timeout=60,
    )
    assert payload == {
        "low_weight_stop_reason": "timeout",
        "status": "ok",
        "low_weight_timeout_status": "search-cutoff",
        "low_weight_class_complete": False,
        "low_weight_timeout_sec": 0.02,
    }


@pytest.mark.slow
def test_random_ge_cutoff_replays_completed_trials() -> None:
    """Trials completed before the cutoff are replayed."""
    case = repo_case("affine_permutation/n1152_k580") / "hx.npy"
    payload, _rows = af.find_low_weight_codewords(
        np.load(case).astype(np.int8),
        low_weight_method="random-ge",
        max_exhaustive_rows=0,
        trials=10_000_000,
        stab_trials=1,
        stab_target=0,
        threads=4,
        low_weight_timeout_sec=0.2,  # a thousand times one trial, a thousandth of all the trials
    )
    assert payload["low_weight_stop_reason"] == "timeout"
    # Each one-trial batch is replayed from the dispatch unit the workers filled.
    assert int(payload["low_weight_trials_done"]) >= 4


@pytest.mark.medium
def test_native_stern_timeout_interrupts_a_trial() -> None:
    """In-trial polling interrupts a large Stern matching problem."""
    payload = _run_child(
        f"CASE = {str(repo_case('affine_permutation/n1152_k580'))!r}\n"
        + """
import json
import numpy as np
from autkit import load_code
from autkit.low_weight import stern_ge_low_weight as sge

code = load_code(CASE)
sx, sz = code["hx"], code["hz"]
matrix = np.hstack([sx, sz, sx ^ sz]).astype(np.int8, copy=False)
payload, _rows = sge.run_stern_low_weight(
    matrix, params={"p1": 3, "p2": 3}, memory_guard_rows=20000, seed=1, threads=1, trials=3,
    stab_trials=None, stab_target=None, low_weight_timeout_sec=0.05, tb=3, max_vectors=500,
    memory_budget_mb=256,
)
print("AUT_RESULT=" + json.dumps([payload["low_weight_stop_reason"], payload["low_weight_timeout_sec"]]))
""",
        timeout=60,
    )
    assert payload == ["timeout", 0.05]


# =============================================================================
# Partial frontier: a deadline stop publishes the rows it already found
# =============================================================================


_WINDOW_SEC = 0.75


@pytest.fixture
def cutoff_native(monkeypatch):
    """Supply a nonempty frontier at the native boundary, independent of scheduling."""

    def install(matrix):
        payload = {
            "status": "ok",
            "rows_v": len(matrix),
            "cols": matrix.shape[1],
            "effective_threads": 1,
            "low_weight_stop_reason": "timeout",
            "low_weight_timeout_status": "search-cutoff",
            "result_truncated": True,
            "low_weight_class_complete": False,
            "low_weight_timeout_sec": _WINDOW_SEC,
            "low_weight_timeout_scope": "native-search-including-seed-setup",
        }
        monkeypatch.setattr(sge, "_run_stern_ge_cpp", lambda generator, **k: (dict(payload), generator.copy()))
        monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
        monkeypatch.setattr(
            _transport,
            "run_native_low_weight_nanobind",
            lambda *a, **k: (dict(payload), matrix_binary_blob(matrix)),
        )

    return install


def _random_matrix(rows: int, cols: int, seed: int, density: float) -> np.ndarray:
    matrix = (np.random.default_rng(seed).random((rows, cols)) < density).astype(np.int8)
    for index, row in enumerate(matrix):
        if not row.any():
            matrix[index, index % cols] = 1
    return matrix


def _assert_timeout_frontier(matrix: np.ndarray, payload: dict, rows: np.ndarray) -> None:
    """One deadline stop published a validated, non-empty, explicitly truncated result."""
    assert int(rows.shape[0]) >= 1, "deadline stop returned no retained codewords"
    assert int(rows.shape[1]) == int(matrix.shape[1])
    assert rows_are_in_original_rowspace(matrix, rows)
    assert bool((np.asarray(rows, dtype=np.int8) & 1).any(axis=1).all())
    assert payload["validation_level"] == "certified"
    assert payload["low_weight_stop_reason"] == "timeout"
    assert payload["result_truncated"] is True
    assert payload["status"] == "ok"
    assert payload["low_weight_timeout_status"] == "search-cutoff"
    # No certificate may claim completeness after a partial stop.
    assert payload["low_weight_class_complete"] is False
    assert payload.get("completion_exact") is not True
    assert payload.get("desauto_invariant_rows_complete") is not True
    assert payload["low_weight_timeout_sec"] == pytest.approx(_WINDOW_SEC)
    assert payload["low_weight_timeout_scope"] == "native-search-including-seed-setup"


def _generate(matrix: np.ndarray, tmp_path: Path, **overrides: object) -> tuple[dict, np.ndarray]:
    kwargs: dict[str, object] = {
        "tmp_dir": str(tmp_path),
        "completion_mode": "off",
        "low_weight_class_count": 0,
        "max_vectors": 0,
        "memory_budget_mb": 2048,
        "threads": 1,
        "seed": 11,
        "decompose": False,  # the stubbed native search returns the whole code's rows
    }
    options = {"memory_guard_rows": 100_000_000, **dict(overrides.pop("engine_options", None) or {})}
    kwargs.update(overrides, engine_options=options)
    return af.find_low_weight_codewords(matrix, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("method", "entry"),
    [("random-ge", "pipeline"), ("stern", "pipeline"), ("stern", "adapter")],
)
def test_deadline_stop_publishes_retained_frontier(tmp_path: Path, method: str, entry: str, cutoff_native) -> None:
    matrix = np.pad(np.eye(4, dtype=np.int8), ((0, 0), (0, 12)))
    cutoff_native(matrix)
    if entry == "adapter":
        payload, rows = sge.run_stern_low_weight(
            matrix,
            params={"autkitCompleteRank": 0},
            trials=8,
            seed=11,
            threads=1,
            max_vectors=0,
            low_weight_class_count=0,
            memory_budget_mb=128,
            low_weight_timeout_sec=_WINDOW_SEC,
        )
    else:
        payload, rows = _generate(
            matrix,
            tmp_path,
            low_weight_method=method,
            trials=8,
            low_weight_timeout_sec=_WINDOW_SEC,
        )
    _assert_timeout_frontier(matrix, payload, rows)
    assert {row.tobytes() for row in rows} == {row.tobytes() for row in matrix}


def test_tb2_retention_cannot_certify_a_cutoff(tmp_path: Path, cutoff_native) -> None:
    """Re-retention cannot restore an exactness claim after a cutoff."""
    matrix = _random_matrix(12, 28, 11, 0.4)
    cutoff_native(matrix)
    payload, rows = _generate(
        matrix,
        tmp_path,
        low_weight_method="random-ge",
        tb=2,
        trials=8,
        low_weight_timeout_sec=_WINDOW_SEC,
        # stab_target=0 disables the early stability stop so the search reaches the deadline.
        stab_trials=16,
        stab_target=0,
    )
    _assert_timeout_frontier(matrix, payload, rows)


def test_the_result_contract_stage_revokes_claims_from_a_truncated_payload() -> None:
    """At the boundary only the result contract stage sees every producer's stamp."""
    row = np.asarray([[1, 0, 1]], dtype=np.int8)

    def contract(payload: dict) -> dict:
        out, rows = generation_pipeline._generate_low_weight_codewords_result_contract_stage(
            (payload, row), expected_cols=3, tb=1, completion_policy="off"
        )
        assert int(rows.shape[0]) == 1
        return out

    truncated = contract(
        {
            "status": "ok",
            "low_weight_stop_reason": "timeout",
            "low_weight_timeout_status": "search-cutoff",
            "result_truncated": True,
            "input_rank": 3,
            "rows_v": 1,
            "completion_exact": True,
            "completion_attempted": True,
            "desauto_invariant_rows_complete": True,
        }
    )
    assert truncated["status"] == "ok"
    assert truncated["low_weight_timeout_status"] == "search-cutoff"
    assert truncated["completion_exact"] is False
    assert truncated["desauto_invariant_rows_complete"] is False
    assert truncated["low_weight_class_complete"] is False
    # The revoke is scoped to truncation: an exact result is untouched.
    exact = contract(
        {
            "status": "ok",
            "low_weight_stop_reason": "trial-budget",
            "completion_exact": True,
            "input_rank": 3,
            "rows_v": 1,
        }
    )
    assert exact["status"] == "ok"
    assert exact["completion_exact"] is True


# =============================================================================
# No post-search deadline: a slow retention pass still publishes everything
# =============================================================================


def test_stern_retention_outlives_search_cutoff(monkeypatch, clock, cutoff_native) -> None:
    matrix = np.pad(np.eye(4, dtype=np.int8), ((0, 0), (0, 12)))
    cutoff_native(matrix)
    clock.patch(sge)
    clock.patch(lwc_finalization)
    retain = lwc_finalization._retain_low_weight_class_candidates
    stalled = {"done": False}
    native = sge._run_stern_ge_cpp
    search_finished = False

    def finish_search(*args, **kwargs):
        nonlocal search_finished
        result = native(*args, **kwargs)
        search_finished = True
        clock.advance(_WINDOW_SEC)
        return result

    monkeypatch.setattr(sge, "_run_stern_ge_cpp", finish_search)

    def slow_retention(*args, **kwargs):
        # Longer than the whole search window: a post-search deadline would expire here.
        retained = retain(*args, **kwargs)
        if search_finished and not stalled["done"]:
            stalled["done"] = True
            clock.advance(2.0 * _WINDOW_SEC)
        return retained

    monkeypatch.setattr(lwc_finalization, "_retain_low_weight_class_candidates", slow_retention)
    payload, rows = sge.run_stern_low_weight(
        matrix,
        params={"autkitCompleteRank": 0},
        trials=8,
        seed=11,
        threads=1,
        max_vectors=0,
        low_weight_class_count=0,
        tb=2,
        memory_budget_mb=128,
        low_weight_timeout_sec=_WINDOW_SEC,
    )

    assert stalled["done"], "retention did not reach the simulated late stage"
    assert {row.tobytes() for row in rows} == {row.tobytes() for row in matrix}
    assert int(payload["accepted_rows_after_class_filter"]) == int(rows.shape[0])
    assert rows_are_in_original_rowspace(matrix, rows)
    assert payload["status"] == "ok"
    assert payload["low_weight_timeout_status"] == "search-cutoff"
    assert payload["result_truncated"] is True
    assert payload["low_weight_class_complete"] is False
    assert payload.get("completion_exact") is not True
    assert payload["validation_level"] == "certified"
    published = lwc_finalization._block_support_row_weights(np.asarray(rows, dtype=np.int8), 2)
    assert int(published.min()) == int(payload["min_weight"])


def test_direct_stern_cutoff_cannot_regain_exactness_from_later_completion(monkeypatch) -> None:
    """The direct adapter publishes the engine's cutoff and revokes completion claims."""
    matrix = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)

    def cut_off_native(*args, **kwargs):
        return {
            "status": "ok",
            "low_weight_stop_reason": "timeout",
            "low_weight_timeout_status": "search-cutoff",
            "result_truncated": True,
            "low_weight_class_complete": False,
        }, matrix.copy()

    monkeypatch.setattr(sge, "_run_stern_ge_cpp", cut_off_native)
    payload, rows = sge.run_stern_low_weight(matrix, trials=8, threads=1, low_weight_timeout_sec=1.0)
    assert rows.shape[0] > 0
    assert payload["status"] == "ok"
    assert payload["low_weight_timeout_status"] == "search-cutoff"
    assert payload["result_truncated"] is True
    assert payload["completion_attempted"] is True
    assert payload["completion_exact"] is False
    assert payload["low_weight_class_complete"] is False


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_stability_target_stops_in_trial_order_at_every_thread_count(method):
    """A positive ``stab_target`` stops the search at the same batch at every thread count."""

    hx = np.asarray(repo_code("qgpu/n56_k8_d7")["hx"])
    runs = [
        af.find_low_weight_codewords(
            hx,
            low_weight_method=method,
            stab_target=100,
            threads=threads,
            max_exhaustive_rows=0,
            low_weight_timeout_sec=0.0,
            timeout_sec=None,
            # The stability stop alone: the default saturation stop would end the search first.
            low_weight_params={"saturationTarget": 0},
        )
        for threads in (1, 4)
    ]
    for payload, _rows in runs:
        assert payload["low_weight_stop_reason"] == "stability-target"
        assert payload["completion_exact"] is False
    assert runs[0][0]["low_weight_batches_done"] == runs[1][0]["low_weight_batches_done"]
    assert np.array_equal(runs[0][1], runs[1][1])
