"""Search pipeline contracts: payload shape, owned plans, memory admission before copies,
staged persistence, deadlines, time-only defaults, explicit helper paths,
and typed representation refusals."""

from __future__ import annotations

import os
import sys
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _code_fixtures import CODE_422, REPO_CODES
from _code_fixtures import configuration_values as _configuration_values

import autkit
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import generation_pipeline, native_runtime, search_options, search_pipeline
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.automorphism.binary_code_helpers import default_memory_budget_bytes, exact_enumeration_memory_budget_bytes
from autkit.automorphism.completion import InvariantFinalizer
from autkit.automorphism.result import RawLowWeightResult
from autkit.automorphism.storage import persist_verified_invariants
from autkit.bindings import _runtime, _transport
from autkit.low_weight._low_weight_common import validate_tb_layout
from autkit.low_weight.css_split import require_css_presentation
from autkit.low_weight.exceptions import RepresentationNotApplicableError
from autkit.low_weight.lc_css import LC_CSS_MISS_PREFIX, LcCssDetection
from autkit.low_weight.symplectic_representation import (
    require_certified_tripled_representation,
    resolve_lw_search_representation,
)
from autkit.quantum import codeword_store
from autkit.quantum.pauli_tableau import run_qpcm_automorphism_native
from autkit.runtime import deadline, matrix_runtime_io, runtime_paths
from autkit.runtime.deadline import call_deadline, default_low_weight_timeout

_STAGES = [
    (
        search_pipeline._find_automorphisms_configuration_stage,
        search_pipeline._find_automorphisms_impl,
        {"backend": "none"},
    ),
    (
        generation_pipeline._generate_low_weight_codewords_configuration_stage,
        generation_pipeline._generate_low_weight_codewords_impl,
        {},
    ),
]
_EMPTY_AUT = {"status": "ok", "order": "1", "generators": [], "generator_count": 0, "rows_v": 0, "effective_threads": 1}
HAMMING_7_4 = np.array([[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 0, 1]], dtype=np.int8)
GX_88 = REPO_CODES / "qgpu" / "n88_k8_d10/hx.npy"


def _plan(stage_index: int, matrix, tmp_path: Path, **kwargs):
    stage, function, extra = _STAGES[stage_index]
    return stage(_configuration_values(function, matrix, tmp_dir=str(tmp_path), **{**extra, **kwargs}))


def _verified(plan) -> object:
    raw = RawLowWeightResult(payload={"status": "ok"}, rows=np.eye(2, dtype=np.int8), transport="test")
    return InvariantFinalizer().verify(plan, raw)


# --- public payload contracts (mocked transport, exact engine fields) ---------------------------------


def test_find_automorphisms_payload_contract_for_supplied_vectors(monkeypatch, tmp_path) -> None:
    raw_payload = {
        **_EMPTY_AUT,
        "order": "2",
        "generators": [[1, 0]],
        "generator_count": 1,
        "generators_truncated": False,
        "rows_v": 1,
        "cols": 2,
        "method": "external-vectors",
    }
    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", lambda *_a, **_k: dict(raw_payload))
    payload = af.find_automorphisms(
        np.eye(2, dtype=np.int8),
        vectors=np.array([[1, 0]], dtype=np.int8),
        backend="none",
        tmp_dir=str(tmp_path),
        threads=1,
        timeout_sec=None,  # in-process transport: only a call without a deadline uses the binding
    )
    # Supplied rows imply no search: completion is off and nothing is credited to it.
    expected = dict(binding_transport="nanobind", completion_policy="off", low_weight_rows_from_completion=0)
    expected.update(low_weight_used=False, low_weight_method="none", native_lw_mode="external", order="2")
    expected.update(order_basis="native-backend", order_from_returned_generators="2", validation_level="certified")
    expected.update(order_matches_backend_reported_order=True, returned_generator_order_exact=True)
    expected.update(generator_capture_complete=True, generators_preserve_original_code=True, validated_result=True)
    assert {key: payload.get(key) for key in expected} == expected
    assert payload["thread_budget"] == {"total": 1, "seed_workers": 1, "inner_workers": 1}


@pytest.mark.usefixtures("pinned_memory_budget")
def test_low_weight_payload_and_default_budget(monkeypatch, tmp_path, clock) -> None:
    rows = np.eye(2, dtype=np.int8)
    raw_payload = dict(
        status="ok", method="random-ge", backend="none", native_lw_mode="random-ge", rows_h=2, cols=2, tb=1
    )
    raw_payload.update(rows_v=2, weight_counts={"1": 2}, native_class_retention_applied=True, effective_threads=1)
    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(
        _transport,
        "run_native_low_weight_nanobind",
        lambda *_a, **_k: (dict(raw_payload), matrix_runtime_io.matrix_binary_blob(rows)),
    )
    payload, actual = af.find_low_weight_codewords(
        rows,
        tmp_dir=str(tmp_path),
        threads=1,
        trials=4,
        stab_trials=1,
        stab_target=1,
        completion_mode="off",
        decompose=False,  # the stubbed native search returns the whole code's rows
    )
    assert np.array_equal(actual, rows)
    budget_mb, budget_bytes, source, defaulted = search_options._resolve_native_search_memory_budget(0)
    assert (budget_mb, budget_bytes) == (exact_enumeration_memory_budget_bytes(0) >> 20, budget_mb << 20)
    assert (source, defaulted) == ("default-safety-cap", True)
    assert payload["direct_result_accumulation_bounded"] is True
    assert payload["direct_result_accumulation_budget_mb"] == budget_mb
    # Completion off: no exact enumeration is charged or credited.
    assert (payload["completion_policy"], payload["max_exhaustive_rows"]) == ("off", 0)
    assert payload["low_weight_rows_from_completion"] == 0
    budget = dict(payload["low_weight_budget"])
    assert budget.pop("low_weight_timeout_sec") == 0.0  # no timer: no cutoff, the search stops at saturation
    assert budget == dict(
        adaptive_weight_trials=True,
        max_exhaustive_rows=0,
        max_vectors=0,
    ) | dict(stab_target=1, stab_trials=1, trials=4)
    assert payload["low_weight_method"] == payload["native_lw_mode"] == "random-ge"
    assert "lw_mode" not in payload
    assert payload["weight_counts"] == payload["tb_weight_counts"] == {"1": 2}
    assert (payload["min_weight"], payload["max_weight"], payload["low_weight_verified_rows"]) == (1, 1, 2)


# --- owned plans and memory admission before owned copies -----------------------------------------


def test_search_plan_detaches_caller_values_and_derived_plans_reuse_basis(monkeypatch, tmp_path) -> None:
    calls = []
    real_prepare = search_pipeline.prepare_code
    for module in (search_pipeline, generation_pipeline):
        monkeypatch.setattr(module, "prepare_code", lambda value, *, tb: calls.append(1) or real_prepare(value, tb=tb))
    params = {"autkitCompleteCombinationLimit": 3}
    plan = _plan(0, np.eye(3, dtype=np.int8), tmp_path, random_ge_params=params)
    params["autkitCompleteCombinationLimit"] = 99
    assert plan.call.random_ge_params["autkitCompleteCombinationLimit"] == 3
    derived = generation_pipeline._derive_low_weight_plan(plan)
    assert len(calls) == 1 and derived.prepared_code is plan.prepared_code


@pytest.mark.parametrize("stage_index", [0, 1])
def test_dense_configuration_owns_one_detached_matrix(stage_index: int, tmp_path) -> None:
    source = np.eye(4, dtype=np.int64)
    plan = _plan(stage_index, source, tmp_path)
    matrix = plan.prepared_code.matrix
    assert plan.call.matrix is matrix
    assert matrix.dtype == np.int8 and matrix.flags.c_contiguous
    source[:] = 0
    assert np.array_equal(matrix, np.eye(4, dtype=np.int8))

    validated = validate_tb_layout(source := np.eye(3, dtype=np.int64), 1)
    assert validated.flags.owndata and validated.dtype == np.uint8
    source[:] = 0
    assert np.array_equal(validated, np.eye(3, dtype=np.uint8))


class _ShapeOnly:
    def __init__(self, shape):
        self.shape = shape

    def __array__(self, *_args, **_kwargs):
        raise AssertionError("shape-only admission materialized the array")


def _forbid_copies(monkeypatch, stage_index: int, *names: str) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("owned copy ran before memory admission")

    stage_module = sys.modules[_STAGES[stage_index][0].__module__]
    for name in names:
        monkeypatch.setattr(stage_module, name, forbidden)
    monkeypatch.setattr(runtime_paths, "ensure_dir", forbidden)


@pytest.mark.parametrize("stage_index", [0, 1])
def test_dense_configuration_refuses_from_shape_before_owned_copy(monkeypatch, stage_index, tmp_path) -> None:
    _forbid_copies(monkeypatch, stage_index, "_validate_binary_matrix_input", "prepare_code")
    with pytest.raises(MemoryError, match="before materialization"):
        _plan(stage_index, _ShapeOnly((4096, 4096)), tmp_path, memory_budget_mb=1)


def test_find_external_vectors_are_admitted_before_owned_copy(monkeypatch, tmp_path) -> None:
    _forbid_copies(monkeypatch, 0, "coerce_binary_matrix", "prepare_code")
    with pytest.raises(MemoryError, match="before materialization"):
        _plan(
            0,
            np.eye(2, dtype=np.int8),
            tmp_path,
            vectors=_ShapeOnly((2_000_000, 2)),
            low_weight_method="external",
            memory_budget_mb=1,
        )


def test_sparse_preparation_streams_rows_into_the_reduction() -> None:
    """A rank-one 64 x 262144 CSR input holds one packed row at a time, not all 64."""
    sparse = pytest.importorskip("scipy.sparse")
    from autkit.automorphism.preparation import _sparse_packed_rref

    rows, cols = 64, 262144
    matrix = sparse.csr_matrix(
        (np.ones(rows, dtype=np.int8), (np.arange(rows), np.full(rows, cols - 1, dtype=np.int64))), shape=(rows, cols)
    )
    tracemalloc.start()
    try:
        basis, pivots = _sparse_packed_rref(matrix)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert pivots == (cols - 1,) and len(basis) == 1
    assert peak < 512 * 1024  # all row words would cost 2 MiB


# --- staged persistence --------------------------------------------------------------------------------


def test_failed_persistence_never_replaces_destination(tmp_path) -> None:
    destination = tmp_path / "rows.cw.npz"
    destination.write_bytes(b"existing")
    plan = _plan(1, np.eye(2, dtype=np.int8), tmp_path, store_out=destination)

    def fail_writer(path, _verified):
        path.write_bytes(b"incomplete")
        raise RuntimeError("writer failed")

    with pytest.raises(RuntimeError, match="writer failed"):
        persist_verified_invariants(plan, _verified(plan), writer=fail_writer)
    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.glob(".*.pending-*")) == []


@pytest.mark.parametrize("seed_existing", [False, True])
def test_persistence_seeds_existing_output_only_for_append_aware_writers(tmp_path, seed_existing: bool) -> None:
    destination = tmp_path / "rows.cw.npz"
    destination.write_bytes(b"existing")
    plan = _plan(1, np.eye(2, dtype=np.int8), tmp_path, store_out=destination, store_append=True)
    staged: list[bytes | None] = []

    def writer(path, _verified):
        staged.append(path.read_bytes() if path.exists() else None)
        path.write_bytes(b"replacement")

    persist_verified_invariants(plan, _verified(plan), writer=writer, seed_output_from_existing=seed_existing)
    assert staged == ([b"existing"] if seed_existing else [None])
    assert destination.read_bytes() == b"replacement"


def test_multi_artifact_persistence_keeps_the_first_promotion_when_the_second_fails(monkeypatch, tmp_path) -> None:
    output, dump = tmp_path / "rows.cw.npz", tmp_path / "rows.bmat"
    dump.write_bytes(b"dump-old")
    plan = _plan(0, np.eye(2, dtype=np.int8), tmp_path, store_out=output, dump_vectors_path=str(dump))
    real_replace = os.replace
    promotions = []

    def fail_second_promotion(source, destination):
        promotions.append(destination)
        if len(promotions) == 2:
            raise OSError("second promotion failed")
        return real_replace(source, destination)

    monkeypatch.setattr("autkit.runtime._artifact_io.os.replace", fail_second_promotion)
    with pytest.raises(OSError, match="second promotion failed"):
        persist_verified_invariants(
            plan,
            _verified(plan),
            writer=lambda path, _v: path.write_bytes(b"output-new"),
            dump_writer=lambda path, _v: path.write_bytes(b"dump-new"),
        )
    assert output.read_bytes() == b"output-new" and dump.read_bytes() == b"dump-old"
    assert list(tmp_path.glob(".*.pending-*")) == []


def test_failed_dump_writer_publishes_neither_artifact(tmp_path) -> None:
    output, dump = tmp_path / "rows.cw.npz", tmp_path / "rows.bmat"
    plan = _plan(0, np.eye(2, dtype=np.int8), tmp_path, store_out=output, dump_vectors_path=str(dump))

    def fail_dump(path, _verified):
        path.write_bytes(b"partial")
        raise RuntimeError("dump writer failed")

    with pytest.raises(RuntimeError, match="dump writer failed"):
        persist_verified_invariants(
            plan, _verified(plan), writer=lambda path, _v: path.write_bytes(b"output-new"), dump_writer=fail_dump
        )
    assert not output.exists() and not dump.exists()
    assert list(tmp_path.glob(".*.pending-*")) == []


@pytest.mark.parametrize("alias", ["dotdot", "symlinked-parent"])
def test_aliased_output_and_dump_paths_are_refused_before_writing(tmp_path, alias: str) -> None:
    """Paths naming the same file through `..` or a symlinked directory collide."""
    output = tmp_path / "rows.bmat"
    if alias == "dotdot":
        (tmp_path / "src").mkdir()
        dump = tmp_path / "src" / ".." / "rows.bmat"
    else:
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        dump = tmp_path / "link" / "rows.bmat"
    plan = _plan(0, np.eye(2, dtype=np.int8), tmp_path, store_out=output, dump_vectors_path=str(dump))
    written: list[Path] = []
    with pytest.raises(ValueError, match="must be distinct"):
        persist_verified_invariants(
            plan,
            _verified(plan),
            writer=lambda path, _v: written.append(path),
            dump_writer=lambda path, _v: written.append(path),
        )
    assert written == [] and not output.exists()


def test_native_store_writes_to_stage_then_promotes_verified_rows(monkeypatch, tmp_path) -> None:
    destination = tmp_path / "native.cw.npz"
    captured: dict[str, str] = {}
    rows = np.eye(2, dtype=np.int8)

    def fake_native_store(_module, *, output_path, **_kwargs):
        captured["path"] = str(output_path)
        codeword_store.save_low_weight_codewords(output_path, rows, storage="packed")
        return {
            "status": "ok",
            "method": "random-ge",
            "rows_v": 2,
            "cols": 2,
            "tb": 1,
            "native_class_retention_applied": True,
            "effective_threads": 1,
        }

    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(
        native_runtime, "_automorphism_native", SimpleNamespace(run_native_low_weight_store_binary=object())
    )
    monkeypatch.setattr(_transport, "run_native_low_weight_store_nanobind", fake_native_store)
    payload, actual_rows = af.find_low_weight_codewords(
        rows,
        store_out=destination,
        threads=1,
        trials=4,
        stab_trials=1,
        stab_target=1,
        tmp_dir=str(tmp_path),
        engine_options={"store_format": "packed"},
    )
    assert Path(captured["path"]) != destination and Path(captured["path"]).parent == destination.parent
    assert destination.is_file() and np.array_equal(actual_rows, rows)
    assert payload["native_store_validated_before_persistence"] is True
    assert payload["codeword_output_path"] == str(destination)
    assert list(tmp_path.glob(".*.pending-*")) == []


# --- failure surfacing and deadlines -----------------------------------------------------------------------


def test_native_low_weight_status_error_does_not_rerun_main_wrapper(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(
        _transport,
        "run_native_low_weight_nanobind",
        lambda *_a, **_k: ({"status": "error", "message": "low-weight timeout", "effective_threads": 1}, b""),
    )
    monkeypatch.setattr(
        search_pipeline, "_find_automorphisms_impl", lambda *_a, **_k: pytest.fail("fell back to the main wrapper")
    )
    with pytest.raises(RuntimeError, match="status!=ok for native low-weight binding"):
        af.find_low_weight_codewords(np.eye(2, dtype=np.int8), tmp_dir=str(tmp_path))


# --- defaults: time-only stopping, memory budget, reference orders ----------------------------


def test_default_budgets_follow_the_deadline_and_environment(monkeypatch) -> None:
    # The low-weight cutoff is half of the call's timeout_sec.
    with call_deadline(120.0):
        assert default_low_weight_timeout() == 60.0
    assert default_memory_budget_bytes() >= 64 << 20
    monkeypatch.setenv("AUTKIT_MEMORY_BUDGET_MB", "321")
    assert default_memory_budget_bytes() == 321 << 20


def test_unbounded_request_is_refused_unless_enumeration_is_exhaustive() -> None:
    # Without a timer the default saturation stop ends the search; with it off, nothing would.
    with pytest.raises((ValueError, RuntimeError), match="stopping criterion"):
        find_automorphisms(
            np.load(GX_88).astype(np.int8),
            low_weight_timeout_sec=0.0,
            low_weight_params={"saturationTarget": 0},
            threads=1,
            timeout_sec=None,
        )
    assert find_automorphisms(HAMMING_7_4, low_weight_timeout_sec=0.0, threads=1)["order"] == "168"
    payload = find_automorphisms(HAMMING_7_4, stab_target=0, max_exhaustive_rows=0, trials=64, threads=1)
    assert (payload["stab_target"], payload["max_exhaustive_rows"], payload["order"]) == (0, 0, "168")


@pytest.mark.medium
def test_classical_search_finds_the_reference_group() -> None:
    result = autkit.find_code_automorphisms(
        np.load(GX_88).astype(np.int8),
        kind="classical",
        timeout_sec=None,
        stab_target=100,
        low_weight_timeout_sec=0.0,
        threads=1,
    )
    assert result["automorphisms"]["order"] == "22"


@pytest.mark.parametrize("timeout", [0.001, 0.3])
def test_time_truncated_search_never_reports_a_fake_group(timeout: float) -> None:
    # Without the default saturation stop the search runs to its cutoff.
    payload = find_automorphisms(
        np.load(GX_88).astype(np.int8), low_weight_timeout_sec=timeout, low_weight_params={"saturationTarget": 0.0}
    )
    if payload["status"] == "ok":
        # Verified rows were found: the backend ran on a truncated feed.
        assert payload["result_truncated"] is True
        assert payload["complete_code_automorphism_result"] is False
        assert payload["order"] == "22"
    else:
        assert payload["status"] == "timeout"
        assert payload["order"] is None and payload["exact_backend"] is False and not payload.get("generators")


def test_random_ge_memory_guard_evicts_heaviest_classes_and_keeps_searching() -> None:
    payload, rows = autkit.find_low_weight_codewords(
        np.load(GX_88).astype(np.int8),
        low_weight_method="random-ge",
        low_weight_class_count=4,
        trials=20_000,
        threads=4,
        engine_options={"memory_guard_rows": 200},
    )
    assert payload["status"] == "ok"
    assert payload["low_weight_accumulation_cap_hit"] is False
    assert payload["low_weight_trials_done"] == 20_000
    assert payload["low_weight_memory_guard_evicted_rows"] > 0
    weights = np.asarray(rows, dtype=np.int64).sum(axis=1)
    assert int(weights.max()) < payload["low_weight_memory_guard_reject_weight"]
    assert int((weights == 8).sum()) == 44  # the lightest class is never evicted


def test_find_automorphisms_bypass_reports_only_explicit_budget(monkeypatch, tmp_path: Path) -> None:
    """A bypass echoes explicit budgets without claiming their defaults ran, and scopes its group."""
    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", lambda *_a, **_k: ("/bin/true", "mock"))
    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", lambda *_a, **_k: {**_EMPTY_AUT, "rows_v": 1})
    common = dict(
        vectors=np.asarray([[1, 1, 0]], dtype=np.int8),
        backend="desauto",
        tmp_dir=str(tmp_path),
        desauto_path="/bin/true",
    )
    for budget in ({}, {"trials": 12_345, "max_vectors": 7}):
        payload = search_pipeline._find_automorphisms_impl(
            np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.int8), **common, **budget
        )
        assert payload["low_weight_used"] is False
        assert payload["complete_code_automorphism_result"] is False
        assert payload["desauto_invariant_rows_source"] == "supplied"
        assert payload["desauto_result_scope"] == "stabilizer_of_supplied_invariant_rows"
        assert payload.get("low_weight_budget") == (budget or None)
        for key in ("trials", "max_vectors", "stab_target"):
            assert payload.get(key) == budget.get(key)


# --- explicit helper paths are executable assertions ---------------------------------------------------


def test_wide_exact_stage_under_a_deadline_runs_the_helper_with_the_measured_budget(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTKIT_MEMORY_BUDGET_MB", "777")
    monkeypatch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", 0)
    commands: list[list[str]] = []
    monkeypatch.setattr(
        _transport, "run_native_automorphisms_nanobind", lambda *_a, **_k: pytest.fail("ran in process")
    )

    def fake_json(cmd, **kwargs):
        commands.append(list(cmd))
        # The call measured its default budget once and forwarded exactly that value.
        assert int(cmd[cmd.index("--memory-budget-mb") + 1]) == 777
        return dict(_EMPTY_AUT)

    monkeypatch.setattr(native_runtime, "_run_json_cmd", fake_json)
    with deadline.call_deadline(60.0):
        search_pipeline._find_automorphisms_impl(
            np.eye(2, dtype=np.int8),
            vectors=np.eye(2, dtype=np.int8),
            backend="desauto",
            low_weight_method="none",
            tmp_dir=str(tmp_path),
        )
    assert commands and commands[0][0] == _runtime.resolve_cmd_path("automorphisms")


# --- typed representation refusals (RepresentationNotApplicableError is a ValueError) --------------------


def _lc_css_miss(monkeypatch, truncation: dict | None) -> str:
    stats = {"harvest": "unit-test", "pool": 3, "f_best": 1, "s": 2, "defect_best": 1}
    if truncation is not None:
        stats["truncation"] = truncation
    monkeypatch.setattr(
        search_pipeline,
        "detect_lc_css_axis_maps",
        lambda *_a, **_k: LcCssDetection(found=False, map_ids=None, stats=stats),
    )
    with pytest.raises(RepresentationNotApplicableError) as excinfo:
        af.find_automorphisms(
            np.asarray([[1, 0, 1]], dtype=np.int8),
            backend="none",
            tb=3,
            seed=7,
            low_weight_method="stern",
            low_weight_representation="lc-css-split",
            max_exhaustive_rows=0,  # search: an enumerated rank needs no axis map
        )
    return str(excinfo.value)


@pytest.mark.parametrize(
    ("truncation", "bounds"),
    [
        (None, "none"),
        ({"any": True, "pool_cap": True, "max_exact_evals": True, "top_clusters": False}, "max_exact_evals, pool_cap"),
    ],
)
def test_lc_css_bounded_miss_is_typed_and_never_a_negative_certificate(monkeypatch, truncation, bounds) -> None:
    message = _lc_css_miss(monkeypatch, truncation)
    assert LC_CSS_MISS_PREFIX in message
    assert "was not found within this budget" in message
    assert f"bounds that bit: {bounds};" in message
    assert "NOT a certificate that the code is outside the LC-CSS class" in message
    assert "top_clusters" not in message


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda _t: require_css_presentation(np.asarray([[1, 1, 0]], dtype=np.int8)), r"defect r = 1"),
        (
            lambda _t: search_options._require_css_split_capable_lane("external", representation="css-split"),
            "'random-ge' or 'stern'",
        ),
        (
            lambda _t: af.find_automorphisms(
                np.asarray([[1, 0, 1]], dtype=np.int8),
                backend="desauto",
                tb=3,
                low_weight_method="random-ge",
                low_weight_representation="symplectic",
                low_weight_class_count=1,
            ),
            "runs with low_weight_method=.stern.",
        ),
        (
            lambda _t: run_qpcm_automorphism_native(
                np.asarray([[1, 0]], dtype=np.int8), low_weight_representation="symplectic", search_encoding="two_block"
            ),
            "search_encoding='two_block'",
        ),
    ],
    ids=["css-defect", "css-lane", "symplectic-lane", "two-block"],
)
def test_representation_refusals_are_typed(call, match, tmp_path: Path) -> None:
    assert issubclass(RepresentationNotApplicableError, ValueError)
    with pytest.raises(RepresentationNotApplicableError, match=match):
        call(tmp_path)
    for lane in ("random-ge", "stern"):
        for representation in ("css-split", "lc-css-split"):
            search_options._require_css_split_capable_lane(lane, representation=representation)


def test_malformed_representation_inputs_remain_plain_value_errors() -> None:
    anticommuting = np.asarray([[1, 0, 0, 0, 1, 0], [0, 0, 1, 1, 1, 1]], dtype=np.int8)
    for call, match in (
        (lambda: resolve_lw_search_representation("not-a-representation"), "low_weight_representation"),
        (
            lambda: require_certified_tripled_representation(
                np.asarray([[1, 0]], dtype=np.int8), 2, representation="css-split"
            ),
            "tripled certificate",
        ),
        (lambda: require_css_presentation(anticommuting), "commuting CSS sides"),
    ):
        with pytest.raises(ValueError, match=match) as excinfo:
            call()
        assert type(excinfo.value) is ValueError


_HAMMING_7 = np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1, 1]], dtype=np.int8)


@pytest.mark.parametrize(
    "call",
    [
        lambda eo: autkit.find_low_weight_codewords(_HAMMING_7, low_weight_method="stern", engine_options=eo)[0],
        lambda eo: autkit.find_code_automorphisms(
            _HAMMING_7, kind="classical", low_weight_method="stern", engine_options=eo
        ),
        lambda eo: autkit.find_code_automorphisms(
            _HAMMING_7, kind="classical", backend="traces", low_weight_method="stern", engine_options=eo
        ),
        lambda eo: autkit.find_code_automorphisms(CODE_422, kind="css", low_weight_method="stern", engine_options=eo),
        lambda eo: autkit.find_code_automorphisms(
            CODE_422, kind="css", backend="traces", low_weight_method="stern", engine_options=eo
        ),
    ],
    ids=["low-weight", "classical-desauto", "classical-traces", "css-desauto", "css-traces"],
)
def test_stern_seed_count_zero_is_the_shared_stream_on_every_lane(call) -> None:
    """The documented default `0` is accepted wherever the option is; a negative count is refused."""
    zero = call({"stern_seed_count": 0})
    assert zero.get("status", "ok") != "error"
    with pytest.raises(ValueError, match="stern_seed_count"):
        call({"stern_seed_count": -1})


# --- exact enumeration of small codes: one rule on every backend, kind and representation -------------


def _stop_reasons(payload: object) -> set[str]:
    """Every `low_weight_stop_reason` a payload (and its nested low-weight records) reports."""
    found: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "low_weight_stop_reason" and value:
                found.add(str(value))
            found |= _stop_reasons(value)
    elif isinstance(payload, list):
        for value in payload:
            found |= _stop_reasons(value)
    return found


_STEANE_CHECKS = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
_ENUMERATED = {
    "classical": ("classical", _STEANE_CHECKS, 168),
    "css": ("css", (_STEANE_CHECKS, _STEANE_CHECKS), 1008),
    "qpcm": (
        "qpcm",
        {"stabilizers": np.block([[_STEANE_CHECKS, 0 * _STEANE_CHECKS], [0 * _STEANE_CHECKS, _STEANE_CHECKS]])},
        1008,
    ),
}
_ENUMERATION_LANES = [
    *(
        (case, backend, method, None, decompose)
        for case in _ENUMERATED
        for backend in ("desauto", "traces", "nauty")
        for method in ("random-ge", "stern")
        for decompose in (False, True)
    ),
    # Representations name how a quantum search runs; a code this small is enumerated instead.
    *(
        (case, "desauto", method, representation, False)
        for case in ("css", "qpcm")
        for method, representation in (
            ("random-ge", "css-split"),
            ("random-ge", "lc-css-split"),
            ("stern", "css-split"),
            ("stern", "lc-css-split"),
            ("stern", "symplectic"),
        )
    ),
]


def _two_copies(kind: str, code):
    """The direct sum of two copies of `code`."""

    def twice(m):
        return np.block([[m, 0 * m], [0 * m, m]])

    if kind == "classical":
        return twice(code)
    if kind == "css":
        return twice(code[0]), twice(code[1])
    x = twice(_STEANE_CHECKS)
    return {"stabilizers": np.block([[x, 0 * x], [0 * x, x]])}


@pytest.mark.parametrize(("case", "backend", "method", "representation", "decompose"), _ENUMERATION_LANES)
def test_small_codes_are_enumerated_exactly_on_every_lane(case, backend, method, representation, decompose):
    kind, code, order = _ENUMERATED[case]
    if decompose:
        code, order = _two_copies(kind, code), order * order * 2  # Aut(C) wr S_2
    result = autkit.find_code_automorphisms(
        code,
        kind=kind,
        backend=backend,
        low_weight_method=method,
        low_weight_representation=representation,
        decompose=decompose,
        seed=1,
        threads=1,
    )
    assert result["automorphisms"]["order"] == str(order)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert _stop_reasons(result["raw"]) == {"exhaustive-rowspace"}
