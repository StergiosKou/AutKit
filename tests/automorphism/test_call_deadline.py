"""``timeout_sec`` bounds the whole call, and Stern certifies small-rank classes."""

from __future__ import annotations

import os
import tracemalloc

import numpy as np
import pytest
from _code_fixtures import CODE_422, corpus

from autkit import find_code_automorphisms, find_code_isomorphism, logical_gate_membership
from autkit._linalg.gf2_rref import gf2_rank, gf2_rref_rows
from autkit.automorphism import generation_pipeline, graph_automorphism_backends, native_stage, search_pipeline
from autkit.automorphism.binary_code_helpers import enumerate_binary_codewords
from autkit.automorphism.graph_automorphism_backends import _perm_group_order_from_generators
from autkit.low_weight import _low_weight_common, finalization
from autkit.runtime import deferred_cleanup
from autkit.runtime.deadline import DeadlineExceeded, call_deadline, remaining_sec, subprocess_timeout


@pytest.mark.parametrize("kind", ["css", "classical"])
def test_traces_timeout_has_no_order(kind):
    code = CODE_422 if kind == "css" else corpus("eqr/n42_k21_d10")["h"].astype(np.int8)
    result = find_code_automorphisms(code, kind=kind, backend="traces", timeout_sec=1e-9, threads=1)
    assert result["status"] == "timeout"
    assert result["automorphisms"]["order"] is None


def test_call_deadline_nests_and_expires(clock):
    assert remaining_sec() is None
    with call_deadline(10.0):
        with call_deadline(1.0):
            clock.advance(1.0)
            with pytest.raises(DeadlineExceeded):
                remaining_sec()
        assert remaining_sec() == 9.0
        assert subprocess_timeout(1.0) == (1.0, False)
        assert subprocess_timeout(0.0)[1] is True
    assert remaining_sec() is None


def test_exact_stage_gets_only_the_time_left(clock):
    assert native_stage._exact_stage_timeout(native_low_weight_sec=5.0) == 0.0
    with call_deadline(10.0):
        # The time left less the helper reserve, max(5% of the timer, 50 ms) = 0.5 s, and the low-weight budget.
        assert native_stage._exact_stage_timeout(native_low_weight_sec=2.0) == pytest.approx(7.5)
        with pytest.raises(DeadlineExceeded):
            native_stage._exact_stage_timeout(native_low_weight_sec=10.0)


def test_a_helper_stops_at_the_deadline_less_its_reserve(clock):
    from autkit.runtime.deadline import HELPER_RESERVE_MIN_SEC, helper_time_left

    assert helper_time_left() is None  # no timer, no reserve
    with call_deadline(0.4):  # 5% of the timer is below the floor
        assert helper_time_left() == pytest.approx(0.4 - HELPER_RESERVE_MIN_SEC)
        assert subprocess_timeout(0.0) == (pytest.approx(0.4 - HELPER_RESERVE_MIN_SEC), True)
        clock.advance(0.4 - HELPER_RESERVE_MIN_SEC)
        with pytest.raises(DeadlineExceeded, match="leaves no time for a helper"):
            helper_time_left()


def test_preprocessing_counts_against_the_deadline():
    # A dimension-16 zero-vector request expands to 65535 feed rows; with a
    # tiny deadline the call stops before Desauto starts.
    code = np.random.default_rng(7).integers(0, 2, (16, 256), dtype=np.int8)
    result = find_code_automorphisms(code, kind="classical", vectors=np.zeros((1, 256), np.uint8), timeout_sec=0.01)
    assert result["status"] == "timeout" and result["automorphisms"]["order"] is None


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_in_process_low_weight_search_stops_at_the_call_deadline(method):
    # A wide code whose Desauto exact stage runs in the killable helper: the
    # in-process search stops at its share of the deadline, and the call returns
    # its timeout result promptly although the requested low-weight budget is far
    # longer. (Left at backend=None, wide codes auto-select Traces, which finishes.)
    code = (np.random.default_rng(1).random((2000, 4000)) < 0.01).astype(np.int8)
    result = find_code_automorphisms(
        code,
        kind="classical",
        backend="desauto",
        low_weight_method=method,
        low_weight_timeout_sec=100.0,
        timeout_sec=1.0,
        seed=3,
    )
    assert result["status"] == "timeout" and result["automorphisms"]["order"] is None


def test_low_weight_share_is_half_the_time_left(clock):
    with call_deadline(10.0):
        clock.advance(2.0)
        assert _low_weight_common.effective_low_weight_timeout(30.0) == 4.0
        assert _low_weight_common.effective_low_weight_timeout(2.0) == 2.0
    assert _low_weight_common.effective_low_weight_timeout(30.0) == 30.0


def test_small_exact_stage_stays_in_process_under_the_default_deadline():
    result = find_code_automorphisms(CODE_422, kind="css", threads=1)
    assert result["raw"]["binding_transport"] == "nanobind" and result["automorphisms"]["order"] == "144"


def test_graph_generator_validation_stops_at_the_deadline(monkeypatch, clock):
    # A helper-process reply is revalidated in Python; each generator counts against the call deadline.
    n = 64
    edges = [(i, (i + 1) % n) for i in range(n)]
    rotation = [(i + 1) % n for i in range(n)]
    swap = [2, 1, 0, *range(3, n)]
    valid, rejected = graph_automorphism_backends._validate_generators(n, edges, [0] * n, [rotation, swap])
    assert valid == [rotation] and rejected == 1
    calls = []
    real = graph_automorphism_backends.validate_image_permutation

    def slow(*args, **kwargs):
        calls.append(1)
        clock.advance(0.1)
        return real(*args, **kwargs)

    monkeypatch.setattr(graph_automorphism_backends, "validate_image_permutation", slow)
    # The deadline passes while the first generator is checked: the next one must not start.
    with call_deadline(0.05), pytest.raises(DeadlineExceeded):
        graph_automorphism_backends._validate_generators(n, edges, [0] * n, [rotation] * 5)
    assert len(calls) == 1


def test_graph_generator_validation_matches_the_edge_set_definition():
    # Unsorted edges with repeats and loops; permutations moving all, some or no vertices.
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(1, 9))
        edges = rng.integers(0, n, size=(int(rng.integers(0, 3 * n + 1)), 2))
        colors = [int(c) for c in rng.integers(0, 2, size=n)] if rng.random() < 0.3 else [0] * n
        edge_set = {frozenset(map(int, e)) for e in edges if e[0] != e[1]}
        gens = [[int(v) for v in rng.permutation(n)] for _ in range(3)] + [list(range(n))]
        expected = [
            p
            for p in gens
            if all(colors[v] == colors[p[v]] for v in range(n))
            and all(frozenset(p[v] for v in e) in edge_set for e in edge_set)
        ]
        valid, rejected = graph_automorphism_backends._validate_generators(n, edges, colors, gens)
        assert valid == expected and rejected == len(gens) - len(expected)


def test_group_order_work_stops_at_the_deadline():
    n = 256
    symmetric = [[1, 0, *range(2, n)], [(i + 1) % n for i in range(n)]]
    with call_deadline(0.05), pytest.raises(DeadlineExceeded):
        _perm_group_order_from_generators(symmetric, n)


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_exhaustive_enumeration_stops_at_the_low_weight_time_limit(method):
    # Rank 26 is inside the exhaustive range; 2^26 states take far longer than the limit.
    from autkit import find_low_weight_codewords

    payload, _rows = find_low_weight_codewords(
        np.eye(26, dtype=np.int8), low_weight_method=method, threads=1, low_weight_timeout_sec=0.001, decompose=False
    )
    assert payload["status"] == "ok" and payload.get("completion_exact") is not True
    assert payload["low_weight_stop_reason"] == "timeout"


@pytest.mark.parametrize("kernel", ["native", "python"])
def test_row_reduction_stops_at_the_deadline(kernel, monkeypatch):
    # CSS input preparation is several full reductions; each stops at the deadline.
    import autkit._linalg.gf2_rref as gf2_rref_module

    if kernel == "python":
        monkeypatch.setattr(gf2_rref_module, "_gf2_native_module", lambda: None)
    elif gf2_rref_module._gf2_native_module() is None:
        pytest.skip("native GF(2) kernels not built")
    matrix = np.random.default_rng(5).integers(0, 2, (4096, 4096), dtype=np.uint8)
    with call_deadline(0.01), pytest.raises(DeadlineExceeded):
        gf2_rank(matrix)


def test_component_detection_stops_at_the_deadline(monkeypatch):
    # Ten thousand independent coordinate pairs: about 0.35 s of Python label
    # propagation (the native union-find is one pass over the bits).
    from autkit.automorphism import direct_sum
    from autkit.automorphism.direct_sum import packed_int_component_labels

    monkeypatch.setattr(direct_sum, "_labels_native", lambda: None)
    words = [3 << (2 * i) for i in range(10000)]
    with call_deadline(0.001), pytest.raises(DeadlineExceeded):
        packed_int_component_labels(words, 20000, 1)


def test_a_pivotless_column_scan_stops_at_the_deadline():
    # Every column of a zero matrix is scanned without finding a pivot.
    from autkit._linalg.gf2_rref import _gf2_native_module, rref_packed_inplace

    if _gf2_native_module() is None:
        pytest.skip("native GF(2) kernels not built")
    rref_packed_inplace(np.zeros((2, 1), dtype=np.uint64), columns=64)
    with call_deadline(0.001), pytest.raises(DeadlineExceeded):
        rref_packed_inplace(np.zeros((16000, 250), dtype=np.uint64), columns=16000)


@pytest.mark.parametrize("backend", ["desauto", "traces"])
@pytest.mark.medium
def test_stern_certifies_rank_21_class(backend):
    # eQR [42,21,10]: the rowspace is small enough to enumerate exactly, so the
    # Stern feed must be certified complete (not run to its time limit).
    code = corpus("eqr/n42_k21_d10")["h"].astype(np.int8)
    result = find_code_automorphisms(
        code, kind="classical", backend=backend, low_weight_method="stern", threads=1, timeout_sec=None
    )
    assert result["automorphisms"]["order_int"] == 34440
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.medium
def test_stern_rank_21_completion_is_independent_of_free_ram():
    # Each eQR column repeated 10 times: n=420, rank 21. The packed completion
    # needs ~150 MB, so the early stop and the certificate hold under 2 GB.
    code = np.repeat(corpus("eqr/n42_k21_d10")["h"].astype(np.int8), 10, axis=1)
    result = find_code_automorphisms(
        code,
        kind="classical",
        low_weight_method="stern",
        threads=1,
        timeout_sec=None,
        engine_options={"memory_budget_mb": 2000},
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order_int"] % 34440 == 0


def test_packed_rowspace_completion_matches_every_enumeration():
    rng = np.random.default_rng(3)
    basis = gf2_rref_rows(rng.integers(0, 2, size=(10, 70)).astype(np.int8))
    subsets = finalization._completion_rows_for_pivot_subsets(basis, {14, 15, 16})
    packed, _ = finalization._packed_rowspace_rows(basis, {14, 15, 16}, weight_metric="hamming", tb=1, max_bytes=0)
    assert {row.tobytes() for row in packed} == {np.asarray(row, dtype=np.int8).tobytes() for row in subsets}
    words = enumerate_binary_codewords(basis)
    block = finalization._metric_row_weights(words, weight_metric="block-support", tb=2)
    targets = {int(w) for w in np.unique(block)[1:4]}
    packed, _ = finalization._packed_rowspace_rows(basis, targets, weight_metric="block-support", tb=2, max_bytes=0)
    assert {row.tobytes() for row in packed} == {row.tobytes() for row in words[np.isin(block, sorted(targets))]}


def test_completion_picks_the_cheaper_kernel_and_counts_its_memory(monkeypatch):
    monkeypatch.delattr(np, "bitwise_count", raising=False)  # the NumPy 1.26 path
    eye = np.eye(21, dtype=np.int8)
    rows, report = finalization._complete_rows_for_weights_with_report(eye, {1}, rank_limit=21, max_bytes=32 << 20)
    assert (report["completion_mode"], report["completion_candidate_space"], len(rows)) == (
        "pivot-combinations",
        21,
        21,
    )
    basis = gf2_rref_rows(np.random.default_rng(1).integers(0, 2, size=(12, 40)).astype(np.int8))
    rows, report = finalization._complete_rows_for_weights_with_report(basis, {10, 11, 12}, rank_limit=21)
    assert report["completion_mode"] == "packed-rowspace" and report["completion_exact"] is True
    peak = finalization._packed_rowspace_bytes(12, 40) + finalization._packed_output_bytes(len(rows), 40)
    assert report["completion_peak_bytes_estimate"] == peak
    _, report = finalization._complete_rows_for_weights_with_report(
        basis, {10, 11, 12}, rank_limit=21, max_bytes=peak - 1
    )
    assert report["completion_mode"] == "skipped-memory-budget"


def test_packed_completion_stays_inside_its_admitted_peak():
    # I_12 followed by zero columns: every word of weight 1..12 is returned.
    matrix = np.zeros((12, 4095), dtype=np.int8)
    matrix[:, :12] = np.eye(12, dtype=np.int8)
    tracemalloc.start()
    try:
        rows, report = finalization._complete_rows_for_weights_with_report(
            matrix, set(range(1, 13)), rank_limit=21, max_bytes=64 << 20
        )
        traced_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(rows) == 4095 and report["completion_exact"] is True
    assert traced_peak <= report["completion_peak_bytes_estimate"]
    _, refused = finalization._complete_rows_for_weights_with_report(
        matrix, set(range(1, 13)), rank_limit=21, max_bytes=report["completion_peak_bytes_estimate"] - 1
    )
    assert refused["completion_mode"] == "skipped-memory-budget"


def test_completion_work_stops_at_the_deadline():
    code = np.random.default_rng(7).integers(0, 2, (18, 1000), dtype=np.int8)
    result = find_code_automorphisms(
        code,
        kind="classical",
        low_weight_method="stern",
        low_weight_class_count=100,
        timeout_sec=0.3,
        threads=1,
        engine_options={"memory_budget_mb": 512},
    )
    assert result["status"] == "timeout"


@pytest.mark.medium
def test_stern_completion_budget_controls_trial_cap(monkeypatch):
    from autkit.low_weight import stern_ge_low_weight

    code = np.random.default_rng(7).integers(0, 2, (18, 1000), dtype=np.int8)
    runs = {}
    for budget_mb in (512, 4096):
        monkeypatch.setattr(stern_ge_low_weight, "default_memory_budget_bytes", lambda mb=budget_mb: mb << 20)
        payload, rows = stern_ge_low_weight.run_stern_low_weight(
            code, seed=7, threads=1, low_weight_timeout_sec=0.0, low_weight_class_count=100
        )
        runs[budget_mb] = (payload["low_weight_stop_reason"], payload["completion_exact"], rows.shape[0])
    # Completion of every word fits 512 MiB and up: the search stops early and completes exactly.
    assert runs[512] == runs[4096] == ("trial-budget", True, runs[512][2])

    # An unaffordable completion must not cap a time-only search's trials.
    def inspect_budget(_matrix, **kwargs):
        assert kwargs["params"]["iterCount"] == stern_ge_low_weight.STERN_UNBOUNDED_ITER_COUNT
        raise RuntimeError("budget inspected before search")

    monkeypatch.setattr(stern_ge_low_weight, "default_memory_budget_bytes", lambda: 64 << 20)
    monkeypatch.setattr(stern_ge_low_weight, "_run_stern_ge_cpp", inspect_budget)
    with pytest.raises(RuntimeError, match="budget inspected before search"):
        stern_ge_low_weight.run_stern_low_weight(code, seed=7, threads=1, low_weight_class_count=100)


def test_zero_vector_store_keeps_the_original_code(tmp_path):
    # The dual is smaller here, but rows written to a store must belong to the code itself.
    h = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    store = tmp_path / "h.cw.npz"
    result = find_code_automorphisms(
        h, kind="classical", vectors=np.zeros((1, 3), np.uint8), store_out=store, threads=1
    )
    assert result["raw"]["zero_feed_expansion"]["code"] == "code"
    reused = find_code_automorphisms(h, kind="classical", store_in=store, threads=1)
    assert reused["automorphisms"]["order_int"] == result["automorphisms"]["order_int"] == 6


def test_scratch_is_owned_before_the_first_sidecar(monkeypatch, tmp_path):
    seen: list[str] = []

    def interrupt(*_args, **_kwargs):
        seen.extend(name for _root, _dirs, files in os.walk(tmp_path) for name in files)
        raise KeyboardInterrupt

    # The argv is built after the known-subgroup sidecar is written.
    monkeypatch.setattr(native_stage, "_build_automorphisms_argv", interrupt)
    h = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    with pytest.raises(KeyboardInterrupt):
        find_code_automorphisms(
            h,
            kind="classical",
            vectors=h,
            threads=1,
            tmp_dir=tmp_path,
            engine_options={"desauto_known_subgroup_cols": [[2, 1, 0]]},
        )
    assert any(name.endswith(".perms") for name in seen)
    deferred_cleanup.drain()
    assert os.listdir(tmp_path) == []


def test_input_resolution_uses_the_call_deadline(monkeypatch, clock):
    import autkit.api as api

    resolve = api._resolve_code_input

    def slow(*args, **kwargs):
        clock.advance(0.03)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(api, "_resolve_code_input", slow)
    result = find_code_automorphisms(CODE_422, kind="css", timeout_sec=0.01, threads=1)
    assert result["status"] == "timeout" and result["automorphisms"]["order"] is None


def test_an_expired_call_publishes_no_store(monkeypatch, tmp_path, clock):
    destination = tmp_path / "rows.cw.npz"
    persist = search_pipeline.persist_verified_invariants

    def persist_then_stall(*args, **kwargs):
        persist(*args, **kwargs)
        clock.advance(0.3)

    monkeypatch.setattr(search_pipeline, "persist_verified_invariants", persist_then_stall)
    result = find_code_automorphisms(CODE_422, kind="css", store_out=destination, timeout_sec=0.2, threads=1)
    assert result["status"] == "timeout"
    assert list(tmp_path.iterdir()) == []


def test_popcount_fallback_scratch_is_bounded(monkeypatch):
    from autkit._linalg.packing import bitwise_population_count, popcount_fallback_scratch_bytes

    values = np.random.default_rng(3).integers(0, 2**63, (300, 70), dtype=np.uint64)
    expected = bitwise_population_count(values)
    monkeypatch.setattr(np, "bitwise_count", None, raising=False)
    tracemalloc.start()
    try:
        got = bitwise_population_count(values)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got.dtype == np.uint8 and np.array_equal(got, expected)
    assert peak <= values.size + popcount_fallback_scratch_bytes(8) + 4096
    matrix = np.zeros((16, 4095), dtype=np.int8)
    matrix[:, :16] = np.eye(16, dtype=np.int8)
    tracemalloc.start()
    try:
        rows, report = finalization._complete_rows_for_weights_with_report(matrix, {16}, rank_limit=21)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(rows) == 1 and peak <= report["completion_peak_bytes_estimate"]


def test_no_success_after_the_deadline_without_a_store():
    find_code_automorphisms(np.zeros((0, 8), np.int8), kind="classical", backend="traces", low_weight_method="none")
    for _ in range(3):
        result = find_code_automorphisms(
            np.zeros((0, 1500), np.int8),
            kind="classical",
            backend="traces",
            low_weight_method="none",
            timeout_sec=1e-6,
            threads=1,
        )
        assert result["status"] == "timeout"


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_a_late_public_result_publishes_no_store(monkeypatch, tmp_path, clock, backend):
    import autkit.api as api

    build = api._public_search_result

    def slow(*args, **kwargs):
        clock.advance(0.6)
        return build(*args, **kwargs)

    monkeypatch.setattr(api, "_public_search_result", slow)
    h = np.asarray([[1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1, 1]], dtype=np.int8)
    store = tmp_path / "h.cw.npz"
    result = find_code_automorphisms(h, kind="classical", backend=backend, store_out=store, timeout_sec=0.5, threads=1)
    assert result["status"] == "timeout" and not store.exists()


def test_expired_low_weight_rows_are_not_returned(monkeypatch, clock):
    from autkit.automorphism.automorphism_finder import find_low_weight_codewords

    contract = generation_pipeline._generate_low_weight_codewords_result_contract_stage

    def slow(*args, **kwargs):
        clock.advance(0.1)
        return contract(*args, **kwargs)

    monkeypatch.setattr(generation_pipeline, "_generate_low_weight_codewords_result_contract_stage", slow)
    with call_deadline(0.05):
        payload, rows = find_low_weight_codewords(np.eye(3, dtype=np.int8), threads=1, timeout_sec=30)
    assert payload["status"] == "timeout" and rows is None
    with call_deadline(0.05), pytest.raises(DeadlineExceeded):  # without its own deadline the caller owns it
        find_low_weight_codewords(np.eye(3, dtype=np.int8), threads=1, timeout_sec=None)


@pytest.mark.parametrize(
    "rows",
    [
        np.array([[1.9, 0.9]]),
        np.array([[2**32 + 1, 2**32]], dtype=np.int64),
        np.array([[True, False]]),
    ],
)
def test_native_group_bindings_take_exact_int32_rows_only(rows):
    native = graph_automorphism_backends._graph_pipeline_nb
    with pytest.raises(TypeError):
        native.run_group_intersection(rows, np.array([[1, 0]], dtype=np.int32), 2, 100, 0)
    with pytest.raises(TypeError):
        native.run_block_stabilizer(rows, 2, 1, False, 100, 0)


def test_transversal_finalization_runs_inside_its_deadline(monkeypatch, clock):
    from autkit.quantum import transversal_clifford

    payload_of = transversal_clifford._transversal_payload_from_perms

    def slow(*args, **kwargs):
        clock.advance(0.03)
        return payload_of(*args, **kwargs)

    monkeypatch.setattr(transversal_clifford, "_transversal_payload_from_perms", slow)
    n = 8
    gens = []
    for q in range(n):
        perm = list(range(3 * n))
        perm[n + q], perm[2 * n + q] = perm[2 * n + q], perm[n + q]
        gens.append(perm)
    stabilizers = np.hstack([np.zeros((n, n), np.int8), np.eye(n, dtype=np.int8)])
    with call_deadline(0.02), pytest.raises(DeadlineExceeded):
        transversal_clifford.find_transversal_clifford_generators(
            stabilizers=stabilizers, qpcm_generators=gens, automorphism_order=2**n
        )


# --- one timeout contract: every timed public function returns its timeout result ---

_H74 = np.array([[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 0, 1]], dtype=np.int8)


def _timed_public_functions() -> set[str]:
    import inspect

    import autkit
    import autkit.advanced as advanced

    names = set()
    for module in (autkit, advanced):
        for name in module.__all__:
            value = getattr(module, name)
            if inspect.isfunction(value) and "timeout_sec" in inspect.signature(value).parameters:
                names.add(name)
    return names


def _dem_circuit():
    stim = pytest.importorskip("stim")
    return stim.Circuit.generated("repetition_code:memory", rounds=2, distance=3, after_clifford_depolarization=0.01)


def _prepare_dem_timeout(timeout_sec: float) -> dict[str, str]:
    import autkit.advanced as adv
    from autkit.quantum.dem_matrices import DemPreprocessLimitError

    try:
        adv.prepare_dem_code_matrix(
            _dem_circuit(), row_scope="detectors", duplicate_semantics="mechanisms", timeout_sec=timeout_sec
        )
    except DemPreprocessLimitError as exc:
        return {"reason": exc.reason}
    return {"reason": "completed"}


def _prepared_dem():
    from autkit.quantum.dem_matrices import prepare_dem_code_matrix

    return prepare_dem_code_matrix(_dem_circuit(), row_scope="detectors", duplicate_semantics="mechanisms")


def _expiry_cases(tmp_path):
    import autkit
    import autkit.advanced as adv

    store = tmp_path / "rows.cw.npz"
    adv.save_low_weight_codewords(store, _H74)
    timeout = {"status": "timeout"}
    group_fields = ("generator_count", "full_clifford_group", "abelian", "element_orders", "exponent")
    group_fields += ("logical_basis", "statistics", "automorphism_order", "logical_actions")
    # Each case: the call, the documented keys with their documented timeout
    # values, and the documented keys whose value the timeout leaves open.
    return {
        "find_code_automorphisms": (
            lambda t: autkit.find_code_automorphisms(_H74, kind="classical", timeout_sec=t),
            {**timeout, "warnings": []},
            ("code", "engine", "resolved", "store", "raw"),
        ),
        "find_low_weight_codewords": (
            lambda t: autkit.find_low_weight_codewords(_H74, timeout_sec=t)[0],
            {
                **timeout,
                "weight_counts": {},
                "hamming_weight_counts": {},
                "completion_exact": False,
                "low_weight_stop_reason": "timeout",
                "result_truncated": True,
                **dict.fromkeys(("weight_count_metric", "objective", "search_seconds", "completion_seconds")),
                **dict.fromkeys(("diagnostics_level", "validation_level", "completion_policy")),
            },
            ("message",),
        ),
        "find_code_isomorphism": (
            lambda t: autkit.find_code_isomorphism(_H74, _H74[:, ::-1], timeout_sec=t),
            {"outcome": "inconclusive", "isomorphic": None, "permutation_right_to_left": None},
            ("method", "reason", "cols_left", "cols_right", "rank_left", "rank_right", "certificate"),
        ),
        "find_code_gates": (
            lambda t: autkit.find_code_gates(CODE_422, timeout_sec=t),
            {**timeout, "errors": {}},
            ("families", "gates", "automorphisms"),
        ),
        "find_logical_group": (
            lambda t: autkit.find_logical_group(CODE_422, timeout_sec=t),
            {
                **timeout,
                "group": "automorphism",
                "order": None,
                "group_scope": None,
                "gates": {},
                "gates_found": [],
                **dict.fromkeys(group_fields),
            },
            ("error", "k", "n", "timing"),
        ),
        "logical_gate_membership": (
            lambda t: autkit.logical_gate_membership(CODE_422, "CZ_(0,1)", timeout_sec=t),
            {
                "group": "automorphism",
                "member": None,
                "word": None,
                **dict.fromkeys(("group_scope", "order", "logical_basis", "family_counts")),
            },
            ("error", "k"),
        ),
        "code_distance": (lambda t: {"value": adv.code_distance(_H74, timeout_sec=t)}, {"value": None}, ()),
        "find_low_weight_detectors": (
            lambda t: {"value": adv.find_low_weight_detectors(_dem_circuit(), timeout_sec=t)},
            {"value": None},
            (),
        ),
        "compute_weight_enumerator": (
            lambda t: adv.compute_weight_enumerator(_H74, timeout_sec=t),
            {
                **timeout,
                "n": 7,
                **dict.fromkeys(("rank", "method", "exact", "codewords", "weight_counts", "polynomial")),
            },
            ("message",),
        ),
        "prepare_dem_code_matrix": (
            _prepare_dem_timeout,
            {"reason": "timeout"},
            (),
        ),
    }


@pytest.mark.parametrize("name", sorted(_timed_public_functions()))
def test_every_timed_public_function_returns_its_timeout_result(name, tmp_path):
    """A passed deadline returns every documented key, with its documented timeout value where it has one."""
    cases = _expiry_cases(tmp_path)
    assert set(cases) == _timed_public_functions(), "each timed public function needs an expiry case"
    call, expected, present = cases[name]
    result = call(1e-9)
    assert {key: result.get(key, "<missing>") for key in expected} == expected
    assert [key for key in present if key not in result] == []
    if name == "find_code_automorphisms":
        block = result["automorphisms"]
        assert {key: block.get(key, "<missing>") for key in ("order", "order_int", "group_scope")} == dict.fromkeys(
            ("order", "order_int", "group_scope")
        )
        assert block["generators"] == [] and "certificate" in block
    if name == "find_code_gates":
        assert all(family["status"] == "timeout" for family in result["gates"].values())
    if name == "logical_gate_membership":
        generators = logical_gate_membership(None, "H_0", group=["H_0", "S_0"], k=1, timeout_sec=1e-9)
        assert (generators["status"], generators["member"], generators["word"]) == ("timeout", None, None)
        assert {"error", "k"} <= set(generators)
    if name == "find_code_automorphisms":
        embedded = find_code_automorphisms({"hx": _H74, "hz": _H74}, kind="embedded", timeout_sec=1e-9)
        assert (embedded["status"], embedded["automorphisms"]["order"]) == ("timeout", None)
    if name == "find_code_isomorphism":
        dem = find_code_isomorphism(_prepared_dem(), _prepared_dem(), kind="dem", timeout_sec=1e-9)
        assert (dem["outcome"], dem["isomorphic"], dem["permutation_right_to_left"]) == ("inconclusive", None, None)
        assert {"method", "reason"} <= set(dem)


@pytest.mark.parametrize(("timeout_sec", "status"), [(0.05, "timeout"), (None, "undecided")])
def test_a_native_resource_limit_at_the_deadline_is_a_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout_sec: float | None, status: str, clock
) -> None:
    """A native `ResourceLimit` raised once the call deadline has passed reports `timeout`; otherwise `undecided`."""
    from autkit.logical import group as logical_group

    class _SlowGroup:
        def __init__(self, *_args: object, k: int, **_kwargs: object) -> None:
            self.k = k

        def membership_many(self, *_args: object, **_kwargs: object) -> object:
            if timeout_sec is not None:
                clock.advance(2 * timeout_sec)
            raise logical_group.ResourceLimit("time limit")

    monkeypatch.setattr(logical_group, "LogicalGroup", _SlowGroup)
    result = logical_gate_membership(None, "H_0", group=["H_0", "S_0"], k=1, timeout_sec=timeout_sec)
    assert (result["status"], result["member"]) == (status, None)


def test_weight_enumerator_timeout_reports_the_width_of_a_list_input() -> None:
    from autkit import advanced

    result = advanced.compute_weight_enumerator(np.asarray(_H74).tolist(), timeout_sec=1e-9)
    assert (result["status"], result["n"]) == ("timeout", 7)


def test_the_helper_check_is_charged_to_the_call_timer(monkeypatch, clock):
    import autkit.api as api

    def slow_check(*_args, **_kwargs):
        clock.advance(60.0)  # a cold helper probe that outlasts the timer

    monkeypatch.setattr(api, "check_helpers_before_timer", slow_check)
    result = find_code_automorphisms(CODE_422, kind="css", timeout_sec=30.0, threads=1)
    # The explicit timer holds: the probe ran inside it, so the call returns its timeout.
    assert result["status"] == "timeout"


def test_a_helper_check_waits_for_another_probe_only_until_its_deadline():
    import threading
    import time

    from autkit.automorphism import native_runtime
    from autkit.bindings import _runtime as binding_runtime

    path = binding_runtime.resolve_cmd_path("css_logical_diag")
    if not binding_runtime.has_executable(path):
        pytest.skip("css_logical_diag not built")
    key = binding_runtime.command_cache_key(path)
    monkeypatch_cache = native_runtime._HELPER_HEALTH_CACHE.pop(key, None)
    lock = native_runtime._helper_health_probe_lock(key)
    lock.acquire()
    release = threading.Timer(5.0, lock.release)  # another caller holds the probe of this binary
    release.start()
    try:
        started = time.monotonic()
        with call_deadline(0.5), pytest.raises(DeadlineExceeded):
            native_runtime._smoke_checked(path, lambda *_a: (True, "smoke=ok"), label="css_logical_diag")
        assert time.monotonic() - started < 2.0
    finally:
        release.join()
        if monkeypatch_cache is not None:
            native_runtime._HELPER_HEALTH_CACHE[key] = monkeypatch_cache


def test_timed_desauto_calls_check_the_graph_helper(monkeypatch):
    import autkit.api as api
    from autkit import find_low_weight_codewords
    from autkit.automorphism import automorphism_finder

    checked: list[tuple[str, ...]] = []

    def record(timeout_sec, helpers, **_kwargs):
        if timeout_sec:
            checked.append(tuple(helpers))

    monkeypatch.setattr(api, "check_helpers_before_timer", record)
    monkeypatch.setattr(automorphism_finder, "check_helpers_before_timer", record)
    code = np.random.default_rng(3).integers(0, 2, (8, 24), dtype=np.int8)
    find_code_automorphisms(code, kind="classical", timeout_sec=30, threads=1)
    find_low_weight_codewords(code, timeout_sec=30, threads=1)
    # The defining-row group (orbit-reduced BZ, the seed join, the count's closure) runs on graph_aut.
    assert len(checked) == 2 and all("graph_aut" in helpers for helpers in checked)
