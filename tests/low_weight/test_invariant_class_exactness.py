"""Adversarial proof obligations for Desauto invariant feeds and results (V6, low-weight part)."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import _row_set, completed_class_store, hamming_generator, permutation_preserves_rowspace, repo_case

import autkit
from autkit._linalg.gf2_rref import gf2_rref_rows
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import certification, generation_pipeline, low_weight_feed, native_runtime, search_pipeline
from autkit.automorphism.binary_code_helpers import enumerate_binary_codewords
from autkit.automorphism.result import RawLowWeightResult
from autkit.bindings import _runtime as binding_runtime
from autkit.bindings import _transport
from autkit.low_weight.finalization import _block_support_row_weights
from autkit.quantum import codeword_store
from autkit.runtime import deadline, matrix_runtime_io

I8 = np.int8
HAMMING_7_4 = hamming_generator(3)
INCOMPLETE_SPANNING_WEIGHT_3 = np.vstack([HAMMING_7_4[:3], np.array([[1, 0, 0, 1, 1, 0, 0]], dtype=I8)])
EXACTNESS_KEYS = (
    "order",
    "order_from_returned_generators",
    "order_matches_backend_reported_order",
    "code_generators_validated",
    "generator_capture_complete",
    "desauto_invariant_rows_complete",
    "desauto_invariant_rows_span_input_rank",
    "desauto_invariant_metric",
    "desauto_invariant_rows_scope",
    "complete_code_automorphism_result",
)
REAL_TRANSPORTS = pytest.mark.skipif(
    not binding_runtime.has_executable(binding_runtime.resolve_cmd_path("automorphisms"))
    or not binding_runtime.has_executable(binding_runtime.DESAUTO_WRAPPER_PATH)
    or not native_runtime._automorphism_native_extension_available(),
    reason="requires the automorphisms engine and helper and desauto",
)


@contextlib.contextmanager
def _exact_stage_helper():
    """Run the exact stage as the killable helper: a call deadline above the in-process width."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", 0)
        with deadline.call_deadline(300.0):
            yield


def _weight_class(code: np.ndarray, weights) -> np.ndarray:
    words = enumerate_binary_codewords(gf2_rref_rows(code))
    return words[np.isin(np.sum(words, axis=1), weights)]


def _support_one_words() -> np.ndarray:
    words = enumerate_binary_codewords(np.eye(4, dtype=I8))
    return words[_block_support_row_weights(words, 2) == 1]


def _parity(nanobind: dict, subprocess: dict) -> None:
    assert {k: nanobind.get(k) for k in EXACTNESS_KEYS} == {k: subprocess.get(k) for k in EXACTNESS_KEYS}


def test_incomplete_minimum_class_can_span_without_being_invariant() -> None:
    assert int(gf2_rref_rows(INCOMPLETE_SPANNING_WEIGHT_3).shape[0]) == 4
    assert int(_weight_class(HAMMING_7_4, [3]).shape[0]) == 7
    permutation = np.asarray([0, 1, 2, 4, 3, 6, 5], dtype=np.int64)
    assert permutation_preserves_rowspace(HAMMING_7_4, permutation)
    mapped = np.zeros_like(INCOMPLETE_SPANNING_WEIGHT_3)
    mapped[:, permutation] = INCOMPLETE_SPANNING_WEIGHT_3
    assert _row_set(mapped) != _row_set(INCOMPLETE_SPANNING_WEIGHT_3)

    payload: dict[str, object] = {
        "status": "ok",
        "order": "2",
        "generator_count": 1,
        "generators": [permutation.tolist()],
        "cols": 7,
    }
    certification._finalize_desauto_generators_and_order(HAMMING_7_4, payload, tb=1, block_constraint_applied=False)
    certification._annotate_desauto_invariant_scope(
        payload,
        backend_effective="desauto",
        source="sampled",
        invariant_rows_complete=False,
        invariant_rows_span_input_rank=True,
        invariant_metric="hamming",
        invariant_rows_scope="supplied_or_sampled_rows",
        tb=1,
        block_constraint_applied=False,
    )
    assert payload["desauto_invariant_rows_span_input_rank"] is True
    assert payload["desauto_invariant_rows_complete"] is False
    assert payload["complete_code_automorphism_result"] is False


@pytest.mark.parametrize(
    ("size", "sampled", "exact", "rank", "combinations", "budget_mb", "weights", "expected"),
    [
        # Block-support-complete tb=2 rows are not a union of Hamming classes:
        # the raw weight-2 class adds the four cross-qubit words.
        (4, "support-one", True, 20, 0, 32, [1, 2], {"desauto_hamming_completion_target_classes": [1, 2]}),
        (
            6,
            "e0,e0+e1",
            False,
            2,
            6,
            32,
            [1],
            {
                "desauto_hamming_completion_completed_classes": [1],
                "desauto_hamming_completion_skipped_classes": [2],
                "desauto_hamming_completion_sampled_rows_dropped": 1,
                "desauto_hamming_completion_all_sampled_classes_exact": False,
            },
        ),
        (
            14,
            "e0",
            False,
            2,
            1_000_000_000,
            1,
            [1],
            {
                "desauto_hamming_completion_configured_combination_limit": 1_000_000_000,
                "desauto_hamming_completion_memory_budget_bytes": 1 << 20,
                "desauto_hamming_completion_memory_budget_source": "explicit-max-bytes",
            },
        ),
    ],
    ids=["closed-by-raw-hamming-class", "unaffordable-class-dropped", "combinations-clamped-to-memory"],
)
def test_tb2_feed_is_closed_to_complete_hamming_classes(
    size, sampled, exact, rank, combinations, budget_mb, weights, expected
) -> None:
    code = np.eye(size, dtype=I8)
    if sampled == "support-one":
        rows = _support_one_words()
    elif sampled == "e0,e0+e1":
        rows = np.vstack([code[:1], code[0] ^ code[1]])
    else:
        rows = code[:1]
    payload, prepared = low_weight_feed._prepare_desauto_invariant_feed(
        code,
        {"completion_exact": exact, "completion_rank_limit": rank, "completion_combination_limit": combinations},
        rows,
        tb=2,
        memory_budget_mb=budget_mb,
        block_constraint_applied=True,
    )
    assert _row_set(prepared) == _row_set(_weight_class(code, weights))
    assert {key: payload[key] for key in expected} == expected
    assert payload["desauto_hamming_completion_exact"] is True
    assert payload["desauto_invariant_rows_complete"] is True
    assert payload["desauto_invariant_metric"] == "hamming"
    if combinations > 1_000_000:
        limit = payload["desauto_hamming_completion_combination_limit"]
        assert limit == payload["desauto_hamming_completion_memory_candidate_cap"] < combinations


def test_direct_tb2_auxiliary_rows_are_preserved_but_never_certify(monkeypatch: pytest.MonkeyPatch) -> None:
    code = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=I8)
    auxiliary = np.asarray([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=I8)
    captured: dict[str, object] = {}

    def fake_transport(config):
        captured["vectors"] = np.asarray(config.vectors, dtype=I8).copy()
        captured["evidence"] = dict(config.direct_vectors_evidence)
        evidence = config.direct_vectors_evidence
        return {"status": "ok", "backend": "desauto", "order": "1", "generator_count": 0, "generators": [], **evidence}

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_transport_stage", fake_transport)
    result = search_pipeline._find_automorphisms_impl(
        code, vectors=auxiliary, backend="desauto", tb=2, add_b=True, low_weight_method="external", threads=1
    )
    assert _row_set(captured["vectors"]) == _row_set(auxiliary)
    assert captured["evidence"]["desauto_invariant_rows_complete"] is False
    assert result["desauto_external_auxiliary_rows"] == 2
    assert result["desauto_external_auxiliary_rows_scope"] == "supplied-invariant-structure"
    assert result["complete_code_automorphism_result"] is False


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_tb2_desauto_keeps_a_truncated_search_as_a_validated_subgroup(method: str) -> None:
    """qgpu40 at rank 32 is above the Hamming-closure limit: one trial yields an uncertified subgroup."""
    result = autkit.find_code_automorphisms(
        repo_case("qgpu/n40_k8_d5"),
        kind="css",
        backend="desauto",
        search_encoding="two_block",
        low_weight_method=method,
        trials=1,
        low_weight_timeout_sec=0,
        seed=7,
        threads=1,
    )
    group = result["automorphisms"]
    assert result["status"] == "ok" and group["validated"] is True
    assert group["group_scope"] == "uncertified"
    assert result["raw"]["two_block_group_complete"] is False
    assert result["raw"]["desauto_invariant_rows_complete"] is False


def test_codeword_append_cannot_contaminate_exact_backend_feed(tmp_path: Path) -> None:
    complete_weight_three = _weight_class(HAMMING_7_4, [3])
    store = tmp_path / "append.cw.npz"
    codeword_store.save_low_weight_codewords(store, _weight_class(HAMMING_7_4, [4])[:1], storage="packed")
    payload, backend_rows = low_weight_feed._save_codeword_output_for_payload(
        {
            "completion_exact": True,
            "desauto_invariant_rows_complete": True,
            "desauto_invariant_rows_span_input_rank": True,
            "desauto_invariant_metric": "hamming",
            "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
        },
        complete_weight_three,
        path=store,
        storage="packed",
        append=True,
        tb=1,
        preserve_backend_feed=True,
        original_matrix=HAMMING_7_4,
    )
    stored_meta, stored_rows = codeword_store.load_low_weight_codewords(store)
    stored_payload = stored_meta["payload"]
    assert _row_set(backend_rows) == _row_set(complete_weight_three)
    assert payload["desauto_invariant_rows_complete"] is True
    assert payload["codeword_output_invariant_rows_complete"] is False
    assert int(stored_rows.shape[0]) == 8
    assert stored_payload["desauto_invariant_rows_complete"] is False
    assert stored_payload["desauto_invariant_rows_span_input_rank"] is False
    assert stored_payload["desauto_invariant_rows_scope"] == "supplied_or_sampled_rows"
    assert certification._codeword_input_completion_exact(stored_meta, used_unchanged=True, tb=1) is False


def _adjacent_swaps(degree: int) -> list[list[int]]:
    swaps = []
    for index in range(degree - 1):
        swap = list(range(degree))
        swap[index], swap[index + 1] = index + 1, index
        swaps.append(swap)
    return swaps


_GOOD_7 = [0, 1, 2, 4, 3, 6, 5]
_OK = {"status": "ok", "generators_truncated": False}


@pytest.mark.parametrize(
    ("matrix", "payload", "expected"),
    [
        (
            HAMMING_7_4,
            {"order": "168", "generators": [_GOOD_7, [1, 0, 2, 3, 4, 5, 6]], "cols": 7},
            {
                "generators": [_GOOD_7],
                "generator_count": 1,
                "code_generators_checked": 2,
                "code_generators_rejected": 1,
                "code_generators_validated": False,
                "desauto_backend_reported_order": "168",
                "order": "2",
                "order_from_returned_generators": "2",
                "order_matches_backend_reported_order": False,
            },
        ),
        (
            HAMMING_7_4,
            {"order": "168", "generators": [], "cols": 7},
            {
                "generator_capture_complete": False,
                "generators_truncated": True,
                "order": "1",
                "order_matches_backend_reported_order": False,
            },
        ),
        (
            np.array([[1, 1, 0]], dtype=I8),
            {**_OK, "order": "6", "generators": [[1, 0, 2], [0, 2, 1]]},
            {
                "generators": [[1, 0, 2]],
                "code_generators_rejected": 1,
                "order": "2",
                "order_basis": "native-generators",
                "order_lower_bound_only": True,
            },
        ),
        *[
            (
                np.eye(3, dtype=I8),
                {**_OK, "order": "6", "generators": [[1, 0, 2]], flag: False},
                {"order": "2", "order_basis": "native-generators", "order_matches_backend_reported_order": False},
            )
            for flag in ("exact", "exact_backend")
        ],
        (
            np.eye(21, dtype=I8),
            {**_OK, "order": "51090942171709440000", "generators": _adjacent_swaps(21)},
            {
                "order": "51090942171709440000",
                "order_basis": "native-backend",
                "order_schreier_sims_capped": False,
                "returned_generator_order_exact": True,
                "order_matches_backend_reported_order": True,
            },
        ),
    ],
    ids=[
        "invalid-generator-dropped",
        "generatorless-order-not-captured",
        "filtered-order-not-inherited",
        "inexact-flag-exact",
        "inexact-flag-exact_backend",
        "complete-native-capture-uncapped",
    ],
)
def test_order_is_claimed_only_from_validated_returned_generators(matrix, payload, expected) -> None:
    payload = {"generator_count": len(payload["generators"]), **payload}
    certification._finalize_desauto_generators_and_order(matrix, payload, tb=1, block_constraint_applied=False)
    assert {key: payload.get(key) for key in expected} == expected


def test_the_basis_of_a_recomputed_order_names_the_computation_not_the_standing() -> None:
    """`native-generators` is the order the native engine computed for the returned generators' group. Such an
    order can equal the backend's and belong to a complete result, so the basis does not say `uncertified`."""
    payload = {
        **_OK,
        "order": "6",
        "generators": [[1, 0, 2], [0, 2, 1]],
        "generator_count": 2,
        "generators_rejected": 1,
    }
    certification._finalize_desauto_generators_and_order(
        np.array([[1, 1, 1]], dtype=I8), payload, tb=1, block_constraint_applied=False
    )
    assert (payload["order"], payload["order_basis"]) == ("6", "native-generators")
    assert payload["order_matches_backend_reported_order"] is True
    certification._annotate_desauto_invariant_scope(
        payload,
        backend_effective="desauto",
        source="test",
        invariant_rows_complete=True,
        invariant_rows_span_input_rank=True,
        invariant_metric="hamming",
        invariant_rows_scope="completed_hamming_weight_classes",
    )
    assert payload["complete_code_automorphism_result"] is True


def test_incomplete_capture_native_subgroup_calculation_has_memory_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    transposition = list(range(200))
    transposition[-2:] = [199, 198]
    payload = {"status": "ok", "order": "2", "generator_count": 1, "generators": [transposition]}
    monkeypatch.setattr(certification, "_subgroup_order_entry_limit", lambda: 100)
    certification._finalize_desauto_generators_and_order(
        np.zeros((0, 200), dtype=I8), payload, tb=1, block_constraint_applied=False
    )
    assert payload["order"] is None
    assert payload["order_lower_bound_only"] is True
    assert payload["order_schreier_sims_capped"] is True


def test_timeout_result_skips_exact_generator_finalization(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"status": "timeout", "completion_exact": False, "generator_count": 0}

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("timeout result entered exact generator finalization")

    monkeypatch.setattr(matrix_runtime_io, "as_bin_matrix", forbidden)
    certification._finalize_desauto_generators_and_order(HAMMING_7_4, payload, tb=1, block_constraint_applied=False)
    assert payload == {"status": "timeout", "completion_exact": False, "generator_count": 0}


def test_tb2_random_ge_stability_off_closes_hamming_before_backend(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    code = np.eye(4, dtype=I8)
    backend_rows: list[tuple[str, np.ndarray]] = []

    def fake_run_low_weight(plan):
        payload = {"status": "ok", "completion_exact": False, "completion_rank_limit": 4}
        payload.update(completion_combination_limit=0, effective_threads=1)
        return RawLowWeightResult(payload=payload, rows=code[:1].copy(), transport="test")

    def backend_payload(transport: str, rows: np.ndarray) -> dict[str, object]:
        backend_rows.append((transport, rows))
        generators = [[2, 1, 0, 3], [0, 3, 2, 1], [1, 0, 3, 2]]
        return dict(
            status="ok",
            order="8",
            generators=generators,
            generator_count=3,
            generators_truncated=False,
            rows_v=int(rows.shape[0]),
            cols=4,
            effective_threads=1,
        )

    def fake_native(_module, *, vectors_bin, **_kwargs):
        return backend_payload("nanobind", vectors_bin.dense())

    def fake_subprocess(cmd, **_kwargs):
        return backend_payload("subprocess", matrix_runtime_io.read_native_matrix(cmd[cmd.index("--vectors") + 1]))

    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", fake_run_low_weight)
    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", lambda *_a, **_k: ("/bin/true", "mock"))
    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", fake_native)
    monkeypatch.setattr(native_runtime, "_run_json_cmd", fake_subprocess)
    kwargs = dict(
        backend="desauto",
        desauto_path="/bin/true",
        low_weight_method="random-ge",
        tb=2,
        max_exhaustive_rows=0,
        trials=1,
        stab_trials=1,
        stab_target=0,
        low_weight_class_count=1,
        threads=1,
        tmp_dir=str(tmp_path),
        timeout_sec=None,
    )
    nanobind = af.find_automorphisms(code, **kwargs)
    with _exact_stage_helper():
        subprocess = af.find_automorphisms(code, **kwargs)

    assert [transport for transport, _rows in backend_rows] == ["nanobind", "subprocess"]
    assert all(_row_set(rows) == _row_set(code) for _transport, rows in backend_rows)
    _parity(nanobind, subprocess)
    assert nanobind["desauto_hamming_completion_exact"] is True
    assert subprocess["desauto_hamming_completion_exact"] is True
    assert nanobind["complete_code_automorphism_result"] is True


def test_tripled_equivalence_follows_the_input_layout() -> None:
    """Feed rows are rowspace members, so the input's [X|Z|X+Z] layout certifies them all."""
    tripled = np.array([[1, 0, 0, 1, 1, 1], [0, 1, 1, 0, 1, 1]], dtype=I8)
    not_tripled = np.array([[1, 0, 0, 1, 1, 0], [0, 1, 1, 0, 1, 1]], dtype=I8)

    def feed(matrix):
        return low_weight_feed._prepare_desauto_invariant_feed(
            matrix,
            {"completion_exact": True},
            matrix,
            tb=3,
            memory_budget_mb=32,
            block_constraint_applied=True,
        )

    valid_payload, valid_rows = feed(tripled)
    assert valid_payload["tripled_rows_checked"] == len(valid_rows)
    assert valid_payload["tripled_rows_certified"] is True
    assert valid_payload["tripled_hamming_equals_twice_pauli"] is True
    assert valid_payload["tripled_completion_reused_for_hamming"] is True
    assert valid_payload["desauto_invariant_rows_scope"] == "completed_hamming_weight_classes_via_tripled_equivalence"

    invalid_payload, _rows = feed(not_tripled)
    assert invalid_payload["tripled_rows_certified"] is False
    assert invalid_payload["desauto_invariant_rows_complete"] is False


@REAL_TRANSPORTS
@pytest.mark.parametrize("case", ["completed-store", "direct-tb2-closure"])
def test_class_exactness_fields_match_across_real_transports(tmp_path: Path, case: str) -> None:
    kwargs = dict(
        backend="desauto",
        max_generators=-1,
        threads=1,
        tmp_dir=str(tmp_path),
        timeout_sec=None,
    )
    if case == "completed-store":
        completed = completed_class_store(tmp_path / "completed.cw.npz", HAMMING_7_4, [3])
        expected_order = "168"
        nanobind = af.find_automorphisms(HAMMING_7_4, store_in=completed, **kwargs)
        with _exact_stage_helper():
            subprocess = af.find_automorphisms(HAMMING_7_4, store_in=completed, **kwargs)
    else:
        code, expected_order = np.eye(4, dtype=I8), "8"
        kwargs.update(vectors=_support_one_words(), tb=2, add_b=True, low_weight_method="external")
        nanobind = search_pipeline._find_automorphisms_impl(code, **kwargs)
        with _exact_stage_helper():
            subprocess = search_pipeline._find_automorphisms_impl(code, **kwargs)
        assert nanobind["desauto_invariant_codeword_rows_prepared"] == 10
    assert (nanobind["binding_transport"], subprocess["binding_transport"]) == ("nanobind", "subprocess")
    _parity(nanobind, subprocess)
    assert nanobind["order"] == expected_order
    assert nanobind["complete_code_automorphism_result"] is True


_TRIPLED_PROOF = {
    "desauto_invariant_rows_scope": "completed_hamming_weight_classes_via_tripled_equivalence",
    "tripled_rows_certified": True,
    "tripled_third_block_matches": True,
    "tripled_hamming_equals_twice_pauli": True,
    "tripled_completion_reused_for_hamming": True,
}


@REAL_TRANSPORTS
@pytest.mark.parametrize(
    ("tb", "helper"),
    [(1, False), (3, False), (3, True)],
    ids=["hamming", "tripled-nanobind", "tripled-subprocess"],
)
def test_copying_certified_store_preserves_scoped_proof(tmp_path: Path, tb: int, helper: bool) -> None:
    source, copied = tmp_path / "source.cw.npz", tmp_path / "copied.cw.npz"
    if tb == 1:
        code, rows, extra = HAMMING_7_4, _weight_class(HAMMING_7_4, [3]), {}
    else:
        code = rows = np.asarray([[1, 0, 1]], dtype=I8)
        extra = _TRIPLED_PROOF
    payload = {
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_rows_span_input_rank": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
        **extra,
    }
    codeword_store.save_low_weight_codewords(source, rows, storage="packed", payload=payload)
    with _exact_stage_helper() if helper else contextlib.nullcontext():
        result = af.find_automorphisms(
            code,
            backend="desauto",
            store_in=source,
            store_out=copied,
            max_generators=-1,
            threads=1,
            tb=tb,
            tmp_dir=str(tmp_path),
            timeout_sec=None,
        )
    copied_meta, _rows = codeword_store.load_low_weight_codewords(copied)
    assert result["complete_code_automorphism_result"] is True
    if tb == 3:
        assert copied_meta["payload"]["tripled_rows_certified"] is True
        assert copied_meta["payload"]["tripled_hamming_equals_twice_pauli"] is True
    assert certification._codeword_input_completion_exact(copied_meta, used_unchanged=True, tb=tb) is True
