"""Direct-sum decomposition (``decompose=True``)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from _code_fixtures import (
    CODE_422,
    FIVE_QUBIT_PAULIS,
    REPO_CODES,
    configuration_values,
    direct_sum,
    hamming_parity,
    pauli_rows,
    repo_code,
    steane,
)

import autkit
from autkit.automorphism import direct_sum as ds
from autkit.automorphism import native_runtime, search_pipeline, seed_join
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.automorphism.completion import InvariantFinalizer
from autkit.automorphism.preparation import prepare_code
from autkit.automorphism.result import RawLowWeightResult
from autkit.matrix_io import read_binary_matrix_file
from autkit.quantum.css_code import gf2_kernel_basis

GOLAY = np.asarray(read_binary_matrix_file(REPO_CODES / "eqr" / "n24_k12_d8" / "h.npy"), dtype=np.int8)
HAMMING = gf2_kernel_basis(hamming_parity(3), width=7).astype(np.int8)  # [7,4,3]
M24 = 244823040


def reed_muller(r: int, m: int) -> np.ndarray:
    points = np.array(list(itertools.product((0, 1), repeat=m)), dtype=np.int8).T
    rows = [np.ones(1 << m, dtype=np.int8)]
    for degree in range(1, r + 1):
        rows += [
            np.prod(points[list(subset)], axis=0).astype(np.int8) for subset in itertools.combinations(range(m), degree)
        ]
    return np.array(rows, dtype=np.int8)


# Golay^4 + Hamming[7,4] + two zero columns + one unit coordinate: rank 53 > 28.
SUM = direct_sum(GOLAY, GOLAY, GOLAY, GOLAY, HAMMING, np.zeros((0, 2), np.int8), np.ones((1, 1), np.int8))
SUM_ORDER = M24**4 * math.factorial(4) * 168 * 2


def test_plain_search_cannot_certify_the_rank_53_sum() -> None:
    # The plain sampler: certification first would prove the whole sum's classes by BZ.
    result = autkit.find_code_automorphisms(
        SUM,
        kind="classical",
        exact=True,
        low_weight_method="random-ge",
        low_weight_timeout_sec=0.5,
        engine_options={"certify": False},
        decompose=False,
    )
    block = result["automorphisms"]
    assert block["certificate"]["full_code_automorphism_certified"] is False
    assert block["order"] is None and block["generators"] == []
    assert result["raw"]["direct_sum"] == {"requested": False, "component_count": 8, "nontrivial_count": 5}
    assert result["warnings"] == [
        "code is a direct sum of 5 components, searched together; decompose=True (the default) searches them "
        "separately when no supplied rows, stores or whole-code options apply"
    ]


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_decompose_certifies_the_analytic_order(backend: str) -> None:
    result = autkit.find_code_automorphisms(SUM, kind="classical", backend=backend, exact=True, decompose=True)
    block = result["automorphisms"]
    assert result["status"] == "ok" and result["warnings"] == []
    assert block["group_scope"] == "full-code-group"
    assert block["order"] == str(SUM_ORDER)
    certificate = block["certificate"]
    assert certificate["generators_preserve_original_code"] is True
    assert certificate["generators_truncated"] is False
    report = result["raw"]["direct_sum"]
    assert report["applied"] is True and report["isomorphism_classes_certified"] is True
    assert [(c["members"], c["multiplicity"]) for c in report["isomorphism_classes"]] == [
        ([0, 1, 2, 3], 4),
        ([4], 1),
        ([5, 6], 2),
        ([7], 1),
    ]


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_three_reed_muller_2_5_copies(backend: str) -> None:
    rm = reed_muller(2, 5)
    matrix = direct_sum(rm, rm, rm)
    # The plain sampler; certification first would prove the whole sum's classes by BZ.
    plain = autkit.find_code_automorphisms(
        matrix,
        kind="classical",
        backend=backend,
        exact=True,
        low_weight_method="random-ge",
        low_weight_timeout_sec=1.0,
        engine_options={"certify": False},
        decompose=False,
    )
    assert plain["automorphisms"]["certificate"]["full_code_automorphism_certified"] is False
    result = autkit.find_code_automorphisms(matrix, kind="classical", backend=backend, exact=True, decompose=True)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order"] == str(319979520**3 * 6)


H422 = CODE_422["hx"]


@pytest.mark.parametrize("kind", ["css", "qpcm"])
@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_quantum_sum_of_three_422_codes_and_steane(kind: str, backend: str) -> None:
    sx, sz = steane()
    single = [
        autkit.find_code_automorphisms(code, kind=kind, backend=backend)["automorphisms"]
        for code in ((H422, H422), (sx, sz))
    ]
    assert all(block["group_scope"] == "full-code-group" for block in single)
    expected = int(single[0]["order"]) ** 3 * 6 * int(single[1]["order"])
    code = (direct_sum(H422, H422, H422, sx), direct_sum(H422, H422, H422, sz))
    result = autkit.find_code_automorphisms(code, kind=kind, backend=backend, exact=True, decompose=True)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order"] == str(expected)
    assert [c["multiplicity"] for c in result["raw"]["direct_sum"]["isomorphism_classes"]] == [3, 1]


@pytest.mark.parametrize("kind", ["css", "qpcm"])
def test_traces_decomposes_indecomposable_codes_and_joint_runs(kind: str) -> None:
    # Steane alone falls through to a whole-code run; Steane, a permuted Steane and [[4,2,2]] need a joint run.
    sx, sz = steane()
    perm = [3, 1, 4, 0, 6, 2, 5]
    alone = autkit.find_code_automorphisms((sx, sz), kind=kind, backend="traces", decompose=True)
    assert alone["automorphisms"]["order"] == "1008"
    code = (direct_sum(sx, sx[:, perm], H422), direct_sum(sz, sz[:, perm], H422))
    result = autkit.find_code_automorphisms(code, kind=kind, backend="traces", exact=True, decompose=True)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order"] == str(1008**2 * 2 * 144)
    assert [run["certified"] for run in result["raw"]["direct_sum"]["joint_runs"]] == [True]


@pytest.mark.parametrize("kind", ["css", "qpcm"])
def test_x_and_z_parts_are_decomposed_together(kind: str) -> None:
    # The X checks split into {0,1} and {2,3}; the Z check joins all four qubits.
    hx = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    hz = np.ones((1, 4), dtype=np.int8)
    result = autkit.find_code_automorphisms((hx, hz), kind=kind, decompose=True)
    assert result["raw"]["direct_sum"]["component_count"] == 1
    assert result["raw"]["direct_sum"]["applied"] is False
    assert result["automorphisms"]["group_scope"] == "full-code-group"


def _codewords(matrix: np.ndarray) -> np.ndarray:
    coefficients = np.array(list(itertools.product((0, 1), repeat=len(matrix))), dtype=np.int64)
    return (coefficients @ matrix.astype(np.int64)) % 2


@pytest.mark.parametrize("class_count", [0, 2])
def test_low_weight_rows_are_the_whole_code_classes(class_count: int) -> None:
    # The whole code's frontier is the repetition code's, 4: Hamming is searched past its own frontier of 3, and the
    # rows are every codeword of the sum up to weight 4, cross sums included.
    repetition = np.ones((1, 4), dtype=np.int8)
    matrix = direct_sum(HAMMING, HAMMING, repetition)
    payload, rows = autkit.find_low_weight_codewords(matrix, low_weight_class_count=class_count)
    assert payload["class_scope"] == "whole-code" and payload["direct_sum"]["route"] == "component-sums"
    assert payload["rank_frontier_weight"] == 4
    every = _codewords(matrix)
    every_weights = every.sum(axis=1)
    expected = {row.tobytes() for row in every[(every_weights > 0) & (every_weights <= 4)]}
    assert {row.tobytes() for row in rows.astype(np.int64)} == expected


def test_thread_count_does_not_change_rows_or_group() -> None:
    results = []
    for threads in (1, 4):
        payload, rows = autkit.find_low_weight_codewords(SUM, decompose=True, threads=threads)
        group = autkit.find_code_automorphisms(SUM, kind="classical", decompose=True, threads=threads)
        results.append(
            ({row.tobytes() for row in rows}, group["automorphisms"]["order"], group["automorphisms"]["group_scope"])
        )
    assert results[0] == results[1]


def test_components_share_unused_search_time(monkeypatch, clock) -> None:
    from autkit.automorphism import generation_pipeline

    clock.patch(ds)
    derive = generation_pipeline._derive_low_weight_plan
    run = generation_pipeline._run_low_weight_plan
    shares = []

    def fixed_work(plan, **options):
        shares.append(options["low_weight_timeout_sec"])
        return derive(plan, **{**options, "low_weight_timeout_sec": 0.0})

    def timed_component(plan):
        result = run(plan)
        clock.advance(0.1)
        return result

    monkeypatch.setattr(generation_pipeline, "_derive_low_weight_plan", fixed_work)
    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", timed_component)
    matrix = direct_sum(np.ones((1, 4), dtype=np.int8), reed_muller(3, 6), np.ones((1, 3), dtype=np.int8))
    payload, _ = autkit.find_low_weight_codewords(matrix, decompose=True, low_weight_timeout_sec=1.0, trials=8)
    components = payload["components"]
    assert [c["search_seconds"] for c in components] == pytest.approx([0.1] * 3)
    assert components[1]["completion_exact"] is False
    # The first pass shares the time; a second pass searches the lighter components up to the whole frontier.
    assert shares[:3] == pytest.approx([1.0 / 3, 0.45, 0.8])


def test_decomposed_call_obeys_expired_deadline(clock) -> None:
    from autkit.runtime.deadline import call_deadline

    with call_deadline(1.0):
        clock.advance(1.0)
        result = autkit.find_code_automorphisms(SUM, kind="classical", timeout_sec=30)
    assert result["status"] == "timeout" and result["automorphisms"]["order"] is None


@pytest.mark.parametrize("options", [{"vectors": SUM}, {"store_out": "rows.cw.npz"}])
def test_supplied_rows_and_stores_search_the_whole_code(options: dict, tmp_path) -> None:
    options = {key: str(tmp_path / value) if key.startswith("store") else value for key, value in options.items()}
    result = autkit.find_code_automorphisms(SUM, kind="classical", decompose=True, **options)
    assert result["raw"]["direct_sum"]["requested"] is False
    assert result["warnings"] and "searched together" in result["warnings"][0]


@pytest.mark.parametrize("backend", ["desauto", "traces", "nauty"])
def test_no_search_decompose_of_the_classical_sum(backend: str) -> None:
    whole = autkit.find_code_automorphisms(SUM, kind="classical", backend=backend, low_weight_method="none")
    parts = autkit.find_code_automorphisms(
        SUM, kind="classical", backend=backend, low_weight_method="none", decompose=True
    )
    assert parts["automorphisms"]["order"] == whole["automorphisms"]["order"]
    assert parts["raw"]["direct_sum"]["route"] == "component-defining-rows"


def test_other_rejected_decompose_requests(tmp_path) -> None:
    # Where no split applies, decompose=True (the default) searches the whole code instead of raising.
    assert autkit.find_code_automorphisms(CODE_422, kind="embedded", decompose=True)["status"] == "ok"
    payload, _rows = autkit.find_low_weight_codewords(SUM, decompose=True, store_out=str(tmp_path / "rows.cw.npz"))
    assert "component-sums" not in str(payload.get("direct_sum"))
    with pytest.raises(ValueError, match="decompose"):
        autkit.find_code_automorphisms(SUM, kind="classical", decompose=1)
    identity = list(range(SUM.shape[1]))
    with pytest.raises(ValueError, match="decompose"):
        find_automorphisms(SUM, decompose=True, engine_options={"desauto_known_subgroup_cols": [identity]})
    with pytest.raises(ValueError, match="decompose"):
        autkit.find_code_automorphisms(SUM, kind="classical", backend="nauty", engine_options={"decompose": True})
    assert autkit.find_code_gates(CODE_422, families=("diagonal",), decompose=True)["gates"]["diagonal"]
    reused = autkit.find_code_automorphisms(CODE_422, kind="css")
    assert autkit.find_logical_group(CODE_422, automorphisms=reused, decompose=True)["status"] == "ok"


def test_gates_and_logical_group_forward_decompose() -> None:
    code = (direct_sum(H422, H422), direct_sum(H422, H422))
    gates = autkit.find_code_gates(code, kind="css", families=("swap-transversal",), decompose=True)
    assert gates["automorphisms"]["group_scope"] == "full-code-group"
    group = autkit.find_logical_group(code, kind="css", decompose=True, gates=None)
    assert group["group_scope"] == "full-code-group"
    assert group["order"] == autkit.find_logical_group(code, kind="css", gates=None)["order"]


def test_an_incomplete_component_search_is_a_subgroup() -> None:
    result = autkit.find_code_automorphisms(
        SUM,
        kind="classical",
        decompose=True,
        completion_mode="off",
        max_vectors=100,
        low_weight_timeout_sec=1.0,
    )
    assert result["automorphisms"]["group_scope"] == "uncertified"
    report = result["raw"]["direct_sum"]
    assert report["isomorphism_classes_certified"] is False
    golay = report["isomorphism_classes"][0]
    assert golay["multiplicity"] == 4 and golay["certified"] is False and golay["reason_not_complete"]
    # Truncated generators: the classes are not certified either.
    truncated = autkit.find_code_automorphisms(SUM, kind="classical", decompose=True, max_generators=1)
    assert truncated["automorphisms"]["certificate"]["full_code_automorphism_certified"] is False
    assert truncated["raw"]["direct_sum"]["isomorphism_classes_certified"] is False


# A [7,4] code of the Hamming code's size and rank that is not isomorphic to it.
NOT_HAMMING = np.array(
    [[1, 0, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8
)


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_a_joint_run_finds_which_equal_size_components_are_isomorphic(backend: str) -> None:
    relabelled = HAMMING[:, [3, 0, 6, 1, 5, 2, 4]]
    code = direct_sum(HAMMING, NOT_HAMMING, relabelled, HAMMING)
    other = autkit.find_code_automorphisms(NOT_HAMMING, kind="classical", backend=backend)["automorphisms"]
    result = autkit.find_code_automorphisms(code, kind="classical", backend=backend, exact=True, decompose=True)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order"] == str(168**3 * 6 * int(other["order"]))
    report = result["raw"]["direct_sum"]
    assert report["route"] == "component-groups"
    assert [c["members"] for c in report["isomorphism_classes"]] == [[0, 3, 2], [1]]
    assert [run["certified"] for run in report["joint_runs"]] == [True]


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_small_components_are_settled_by_enumeration(backend: str) -> None:
    # Steane plus single-qubit X and Z stabilizers (isomorphic under H) and one free qubit.
    sx, sz = steane()
    hx = direct_sum(sx, np.ones((1, 1), np.int8), np.zeros((0, 2), np.int8))
    hz = direct_sum(sz, np.zeros((0, 1), np.int8), np.ones((1, 1), np.int8), np.zeros((0, 1), np.int8))
    plain = autkit.find_code_automorphisms((hx, hz), kind="qpcm", backend=backend, exact=True)
    result = autkit.find_code_automorphisms((hx, hz), kind="qpcm", backend=backend, exact=True, decompose=True)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order"] == plain["automorphisms"]["order"]
    report = result["raw"]["direct_sum"]
    assert [c["members"] for c in report["isomorphism_classes"]] == [[0], [1, 2], [3]]
    assert [c["order"] for c in report["isomorphism_classes"][1:]] == ["2", "6"]
    assert report["joint_runs"] == []


def test_the_component_route_takes_over_when_whole_code_desauto_fails(monkeypatch) -> None:
    whole = search_pipeline._find_automorphisms_transport_impl

    def failing(plan):
        if plan.prepared_code.cols == SUM.shape[1]:
            payload = {"status": "error", "message": "desauto failed", "return_code": 15}
            raise native_runtime._NativeCommandError(
                "desauto failed", returncode=1, stdout="", stderr="", payload=payload
            )
        return whole(plan)

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_transport_impl", failing)
    result = autkit.find_code_automorphisms(
        SUM,
        kind="classical",
        exact=True,
        low_weight_method="random-ge",
        engine_options={"certify": False},
        decompose=False,
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order"] == str(SUM_ORDER)
    report = result["raw"]["direct_sum"]
    assert report["requested"] is False and report["route"] == "component-groups"
    assert report["reason"].startswith("whole-code Desauto failed")


def test_the_component_route_runs_joint_searches_tripled_for_any_representation(monkeypatch) -> None:
    # [[4,2,2]] and an H-twisted copy (isomorphic, distinct keys) force a joint run; plus one X-stabilized qubit.
    x422 = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
    twisted = x422.copy()
    twisted[:, [0, 4]] = twisted[:, [4, 0]]
    hx = direct_sum(x422[:, :4], twisted[:, :4], np.ones((1, 1), np.int8))
    hz = direct_sum(x422[:, 4:], twisted[:, 4:], np.zeros((1, 1), np.int8))
    symplectic = np.hstack([hx, hz])
    whole = search_pipeline._find_automorphisms_transport_impl

    def failing(plan):
        if plan.prepared_code.cols == 3 * hx.shape[1]:
            payload = {"status": "error", "message": "desauto failed", "return_code": 15}
            raise native_runtime._NativeCommandError(
                "desauto failed", returncode=1, stdout="", stderr="", payload=payload
            )
        return whole(plan)

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_transport_impl", failing)
    result = autkit.find_code_automorphisms(
        {"stabilizers": symplectic}, kind="qpcm", low_weight_representation="css-split", exact=True
    )
    assert result["automorphisms"]["order"] == "82944"
    assert result["raw"]["direct_sum"]["route"] == "component-groups"


def test_decompose_refuses_add_b_false_on_block_layouts() -> None:
    with pytest.raises(ValueError, match="add_b=False"):
        find_automorphisms(np.zeros((1, 6), dtype=np.int8), tb=3, add_b=False, decompose=True)


def test_desauto_orders_groups_with_many_prime_factors() -> None:
    # Aut = GL(3,2) x S_200: 46 primes divide the order.
    code = direct_sum(HAMMING, np.zeros((0, 200), np.int8))
    result = autkit.find_code_automorphisms(code, kind="classical", backend="desauto", exact=True)
    assert result["automorphisms"]["order"] == str(168 * math.factorial(200))


def _finalized(plan, rows: np.ndarray):
    payload = {
        "status": "ok",
        "completion_exact": True,
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": ds.DIRECT_SUM_COMPONENT_CLASSES_SCOPE,
    }
    return InvariantFinalizer().verify(plan, RawLowWeightResult(payload=payload, rows=rows, transport="test"))


def test_the_finalizer_proves_each_component_on_its_own(tmp_path) -> None:
    matrix = direct_sum(HAMMING, HAMMING)
    values = configuration_values(
        search_pipeline._find_automorphisms_impl, matrix, backend="none", decompose=True, tmp_dir=str(tmp_path)
    )
    plan = search_pipeline._find_automorphisms_configuration_stage(values)
    local = _codewords(HAMMING).astype(np.int8)
    three, four = local[local.sum(axis=1) == 3], local[local.sum(axis=1) == 4]
    zero = np.zeros_like(three)
    canonical = np.vstack((np.hstack((three, zero)), np.hstack((zero, three))))
    assert _finalized(plan, canonical).invariant_rows_complete is True
    # Isomorphic components must keep corresponding classes: the second copy
    # keeping weight 4 as well is not its shortest spanning prefix.
    uneven = np.vstack((canonical, np.hstack((np.zeros_like(four), four))))
    verdict = _finalized(plan, uneven)
    assert verdict.invariant_rows_complete is False and "spanning prefix" in verdict.reason_not_complete
    crossing = np.vstack((canonical, np.hstack((three[:1], three[:1]))))
    verdict = _finalized(plan, crossing)
    assert verdict.invariant_rows_complete is False and "more than one component" in verdict.reason_not_complete
    partial = canonical[1:]
    assert _finalized(plan, partial).invariant_rows_complete is False
    # Without decompose the scope is never granted.
    values["decompose"] = False
    plain = search_pipeline._find_automorphisms_configuration_stage(values)
    assert _finalized(plain, canonical).invariant_rows_complete is False


def test_find_automorphisms_decompose_matches_the_facade() -> None:
    payload = find_automorphisms(SUM, decompose=True)
    assert payload["complete_code_automorphism_result"] is True
    assert payload["desauto_invariant_rows_scope"] == ds.DIRECT_SUM_COMPONENT_GROUPS_SCOPE
    assert payload["order"] == str(SUM_ORDER)


def test_symplectic_layout_closes_hamming_classes_per_component() -> None:
    sx, sz = steane()
    hx, hz = direct_sum(H422, H422, sx), direct_sum(H422, H422, sz)
    symplectic = np.zeros((len(hx) + len(hz), 2 * hx.shape[1]), dtype=np.int8)
    symplectic[: len(hx), : hx.shape[1]] = hx
    symplectic[len(hx) :, hx.shape[1] :] = hz
    plain = find_automorphisms(symplectic, tb=2)
    decomposed = find_automorphisms(symplectic, tb=2, decompose=True)
    assert plain["complete_code_automorphism_result"] is True
    assert decomposed["complete_code_automorphism_result"] is True
    assert decomposed["order"] == plain["order"]
    # Generation returns the whole code's block-support classes, formed from the components.
    payload, rows = autkit.find_low_weight_codewords(symplectic, tb=2, decompose=True)
    whole, whole_rows = autkit.find_low_weight_codewords(symplectic, tb=2, decompose=False)
    assert payload["direct_sum"]["route"] == "component-sums" and whole["direct_sum"]["requested"] is False
    assert {row.tobytes() for row in rows} == {row.tobytes() for row in whole_rows}


def test_a_sparse_basis_split_is_declined_beyond_the_memory_budget() -> None:
    scipy_sparse = pytest.importorskip("scipy.sparse")
    from autkit.automorphism.preparation import prepare_code

    prepared = prepare_code(scipy_sparse.csr_matrix(np.hstack([np.eye(64, dtype=np.int8)] * 2)), tb=1)
    assert prepared.basis is None
    # The unpack holds the packed rows and the dense rows: 64 rows of 16 bytes, nine times over.
    assert ds.split_decline_reason(prepared, 64 * 16 * 9) is None
    assert ds.split_decline_reason(prepared, 64 * 16 * 9 - 1) == "basis byte budget"
    split = ds.split_prepared_code(prepared, 64 * 16 * 9)
    assert len(split.parts) == 64 and all(split.basis(i).shape == (1, 2) for i in range(64))


@pytest.mark.parametrize("backend", ["desauto", "traces"])
@pytest.mark.parametrize("supplied", [{}, {"vectors": "matrix"}, {"vectors": "matrix", "low_weight_method": "none"}])
def test_classical_results_report_direct_sum_for_every_feed(backend: str, supplied: dict) -> None:
    matrix = np.vstack([np.hstack([hamming_parity(3), 0 * hamming_parity(3)]), np.zeros((1, 14), dtype=np.int8)])
    matrix[-1, 7:9] = 1
    options = {key: (matrix if value == "matrix" else value) for key, value in supplied.items()}
    result = autkit.find_code_automorphisms(matrix, kind="classical", backend=backend, **options)
    if supplied:  # supplied rows search the whole code
        assert result["raw"]["direct_sum"] == {"requested": False, "component_count": 7, "nontrivial_count": 2}
    else:
        assert result["raw"]["direct_sum"]["applied"] is True
        assert result["raw"]["direct_sum"]["component_count"] == 7


_STEANE_RELABEL = np.array([3, 0, 6, 1, 5, 2, 4])


def _steane_sums() -> dict[str, tuple[np.ndarray, np.ndarray, str | None]]:
    """CSS direct sums of Steane copies: `(hx, hz, why the defining rows do not split, or None when they do)`."""
    hx, hz = steane()
    relabelled = (hx[:, _STEANE_RELABEL], hz[:, _STEANE_RELABEL])
    idle = np.zeros((0, 1), np.int8)
    two_x, two_z = direct_sum(hx, hx), direct_sum(hz, hz)
    return {
        # Two identical copies and a relabelled one: a joint run settles the isomorphism.
        "joint-isomorphism": (direct_sum(hx, hx, relabelled[0]), direct_sum(hz, hz, relabelled[1]), None),
        # The idle qubit carries no codeword, so splitting it off gains nothing: the whole code runs.
        "idle-qubit": (direct_sum(hx, idle), direct_sum(hz, idle), "one component holds every codeword"),
        # A defining row that meets both copies: the whole code runs.
        "straddling-row": (
            np.vstack([two_x, (two_x[0] ^ two_x[-1])[None]]),
            two_z,
            "a defining row meets two components",
        ),
    }


@pytest.mark.parametrize("encoding", ["qpcm", "two_block"])
@pytest.mark.parametrize("backend", ["desauto", "traces", "nauty"])
@pytest.mark.parametrize("case", sorted(_steane_sums()))
def test_no_search_decompose_keeps_the_defining_rows_group(case: str, backend: str, encoding: str) -> None:
    hx, hz, declined = _steane_sums()[case]
    options = {"kind": "css", "backend": backend, "low_weight_method": "none", "search_encoding": encoding}
    whole = autkit.find_code_automorphisms((hx, hz), threads=1, decompose=False, **options)
    parts = autkit.find_code_automorphisms((hx, hz), threads=1, decompose=True, **options)
    assert parts["automorphisms"]["order"] == whole["automorphisms"]["order"]
    assert parts["automorphisms"]["validated"] is True
    report = parts["raw"]["direct_sum"]
    assert report["requested"] is True and report["applied"] is (declined is None)
    if declined is None:
        assert report["route"] == "component-defining-rows"
    else:
        assert report["reason"] == declined
    if case == "joint-isomorphism":
        assert whole["automorphisms"]["order"] == str(12**3 * 6)
        assert [entry["multiplicity"] for entry in report["isomorphism_classes"]] == [3]


def test_check_nodes_keep_duplicate_rows_when_decompose_is_requested() -> None:
    rows = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    options = {"kind": "classical", "backend": "traces", "low_weight_method": "none"}
    engine = {"engine_options": {"include_check_nodes": True}}
    whole = autkit.find_code_automorphisms(rows, **options, **engine)
    parts = autkit.find_code_automorphisms(rows, **options, **engine, decompose=True)
    assert parts["automorphisms"]["order"] == whole["automorphisms"]["order"]
    # Check nodes read the defining rows, so the whole code is searched.
    assert parts["raw"]["direct_sum"]["requested"] is False


@pytest.mark.parametrize("tb", [1, 2, 3])
def test_native_component_labels_match_the_label_propagation(tb: int, monkeypatch) -> None:
    if ds._labels_native() is None:
        pytest.skip("native GF(2) kernels not built")
    rng = np.random.default_rng(tb)
    for n in (1, 7, 64, 131):
        rows = (rng.random((max(1, n // 3), tb * n)) < 2.0 / n).astype(np.int8)
        words = [int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little") for row in rows]
        native = (ds.component_labels((rows,), tb), ds.packed_int_component_labels(words, tb * n, tb))
        monkeypatch.setattr(ds, "_labels_native", lambda: None)
        python = (ds.component_labels((rows,), tb), ds.packed_int_component_labels(words, tb * n, tb))
        monkeypatch.undo()
        for got, want in zip(native, python, strict=True):
            np.testing.assert_array_equal(got, want)


def test_preparation_labels_components_eagerly(monkeypatch) -> None:
    calls = []
    real = ds.component_labels
    monkeypatch.setattr(
        "autkit.automorphism.preparation.component_labels", lambda bases, tb: calls.append(tb) or real(bases, tb)
    )
    prepared = prepare_code(SUM, tb=1)
    assert calls == [1]
    assert ds.component_counts(prepared.component_labels) == (8, 5)


def test_a_timed_out_search_still_reports_its_components(monkeypatch, clock) -> None:
    from autkit.runtime.deadline import remaining_sec

    def expire(plan):
        assert plan.prepared_code.rank == 53
        clock.advance(0.3)
        remaining_sec()

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_transport_stage", expire)
    # The up-front seed runs the same pipeline; this test times the search alone.
    monkeypatch.setattr(seed_join, "prepare_timeout_seed", lambda *_args, **_kwargs: None)
    payload = autkit.find_code_automorphisms(SUM, kind="classical", timeout_sec=0.3, seed=1, threads=1, decompose=False)
    assert payload["status"] == "timeout"
    assert payload["raw"]["direct_sum"]["component_count"] == 8


def test_component_labels_binding_rejects_overflowing_width() -> None:
    native = ds._labels_native()
    if native is None:
        pytest.skip("native GF(2) kernels not built")
    with pytest.raises(ValueError, match="packed width"):
        native._gf2_component_labels_u64(np.zeros((1, 0), dtype="<u8"), 2**64 - 1, 2**64 - 1, np.zeros(1, np.int32))


# Codes whose only other components are free positions: one component carries every codeword.
FREE_POSITION_SUMS = {
    # One weight-one stabilizer and nine free qubits.
    "n10k9": ("qpcm", np.asarray(repo_code("codetables/n10k9")["s"], dtype=np.int8)),
    "five-qubit-and-two-free": ("qpcm", pauli_rows(*(word + "II" for word in FIVE_QUBIT_PAULIS))),
    "hamming-and-two-free": ("classical", direct_sum(hamming_parity(3), np.zeros((0, 2), np.int8))),
}
FREE_POSITION_ROUTES = {
    "desauto": {"backend": "desauto"},
    "traces": {"backend": "traces"},
    "nauty": {"backend": "nauty"},
    "desauto-none": {"backend": "desauto", "low_weight_method": "none"},
    "traces-none": {"backend": "traces", "low_weight_method": "none"},
    "nauty-none": {"backend": "nauty", "low_weight_method": "none"},
    "two-block": {"backend": "desauto", "search_encoding": "two_block"},
    "two-block-traces": {"backend": "traces", "search_encoding": "two_block"},
    "two-block-nauty": {"backend": "nauty", "search_encoding": "two_block"},
    "two-block-traces-none": {"backend": "traces", "search_encoding": "two_block", "low_weight_method": "none"},
    "qubit-permutation": {"search_encoding": "qubit_permutation"},
}


@pytest.fixture
def component_runs(monkeypatch) -> list[str]:
    """The component searches a call starts, recorded as they are entered."""
    calls: list[str] = []

    def recorder(name: str):
        real = getattr(ds, name)

        def record(*args, **kwargs):
            calls.append(name)
            return real(*args, **kwargs)

        return record

    for name in ("component_groups", "decomposed_low_weight", "whole_code_classes"):
        monkeypatch.setattr(ds, name, recorder(name))
    return calls


def _split_applied(result: object) -> bool:
    if isinstance(result, dict):
        report = result.get("direct_sum")
        if isinstance(report, dict) and report.get("applied") is True:
            return True
        return any(_split_applied(value) for value in result.values())
    if isinstance(result, (list, tuple)):
        return any(_split_applied(value) for value in result)
    return False


@pytest.mark.parametrize("route", sorted(FREE_POSITION_ROUTES))
@pytest.mark.parametrize("case", sorted(FREE_POSITION_SUMS))
def test_free_positions_are_split_off_on_no_route(case: str, route: str, component_runs) -> None:
    # Free positions are components of their own, but splitting them off gains nothing: every route and backend
    # searches the whole code, as the default search does, and finds the group decompose=False finds.
    kind, matrix = FREE_POSITION_SUMS[case]
    options = FREE_POSITION_ROUTES[route]
    if kind == "classical" and "search_encoding" in options:
        pytest.skip("search encodings act on stabilizer codes")
    parts = autkit.find_code_automorphisms(matrix, kind=kind, threads=1, **options)
    assert component_runs == []
    assert not _split_applied(parts)
    assert parts["raw"]["direct_sum"]["reason"] == "one component holds every codeword"
    whole = autkit.find_code_automorphisms(matrix, kind=kind, threads=1, decompose=False, **options)
    assert parts["automorphisms"]["order"] == whole["automorphisms"]["order"]


@pytest.mark.parametrize("case", ["n10k9", "five-qubit-and-two-free"])
def test_free_positions_are_split_off_in_no_other_call(case: str, tmp_path, component_runs) -> None:
    # Supplied rows, a store, the gates' and the logical group's searches, isomorphism and the codeword search.
    kind, matrix = FREE_POSITION_SUMS[case]
    store = str(tmp_path / "rows.cw.npz")
    results = [
        autkit.find_code_automorphisms(matrix, kind=kind, vectors=matrix, threads=1),
        autkit.find_code_automorphisms(matrix, kind=kind, store_out=store, threads=1),
        autkit.find_code_automorphisms(matrix, kind=kind, store_in=store, threads=1),
        autkit.find_code_gates(matrix, kind=kind, families=("swap-transversal",), threads=1),
        autkit.find_code_gates(matrix, kind=kind, families=("swap-transversal",), low_weight_method="none", threads=1),
        autkit.find_logical_group(matrix, kind=kind, threads=1),
        autkit.find_code_isomorphism(matrix, matrix, kind=kind, action="local-clifford"),
        autkit.find_low_weight_codewords(matrix, tb=2, threads=1)[0],
    ]
    assert component_runs == []
    assert not any(_split_applied(result) for result in results)


def test_a_component_certificate_stays_with_its_component() -> None:
    # Two copies of Rep(3), searched by BZ: the first copy's rank-1 certificate is its own, not the rank-2 code's.
    repetition = np.ones((1, 3), dtype=np.int8)
    payload, rows = autkit.find_low_weight_codewords(direct_sum(repetition, repetition), low_weight_method="bz")
    assert payload["direct_sum"]["route"] == "component-sums" and rows.shape == (2, 6)
    assert not [key for key in payload if key.startswith("bz_") or key == "sampler_bound"]
    assert payload["components"][0]["evidence"]["bz_certificate"]["rank"] == 1
    assert "lw_mode" not in payload


def test_a_component_lift_certificate_stays_with_its_component() -> None:
    # n31k0 beside the five-qubit code, certified first: the n31k0 component's lift flag and certificate are its own.
    from autkit.low_weight.bz_low_weight import bz_first
    from benchmarking._common import read_dataset

    n31 = next(np.asarray(c["matrix"], dtype=np.int8) for c in read_dataset("qecc_k0") if c["code"] == "n31k0")
    five = pauli_rows(*FIVE_QUBIT_PAULIS)
    code = np.hstack([direct_sum(n31[:, :31], five[:, :5]), direct_sum(n31[:, 31:], five[:, 5:])])
    with bz_first(True):
        payload, _rows = autkit.find_low_weight_codewords(code, tb=2, threads=1)
    assert payload["direct_sum"]["route"] == "component-sums"
    leaked = [key for key in payload if key.startswith(("bz_", "certified_on_tripled_lift", "sampler_bound"))]
    assert not leaked
    assert payload["components"][0]["evidence"]["certified_on_tripled_lift"] is True


def test_classes_the_histogram_proves_keep_their_metric_beside_a_lift_flag(tmp_path) -> None:
    # A lift flag on rows the finalizer proves by the Hamming histogram does not relabel them as Pauli-weight classes.
    code = pauli_rows("YII", "IXI", "IIX")
    values = configuration_values(
        search_pipeline._find_automorphisms_impl, code, backend="none", tb=2, tmp_dir=str(tmp_path)
    )
    plan = search_pipeline._find_automorphisms_configuration_stage(values)
    rows = pauli_rows("IXI", "IIX", "YII", "IXX")  # the Hamming classes 1 and 2, complete
    payload = {
        "status": "ok",
        "completion_exact": True,
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
        "certified_on_tripled_lift": True,
    }
    verdict = InvariantFinalizer().verify(plan, RawLowWeightResult(payload=payload, rows=rows, transport="test"))
    assert verdict.invariant_rows_complete is True
    assert verdict.invariant_metric == "hamming" and verdict.invariant_scope == "completed_hamming_weight_classes"


def test_a_vector_cap_searches_the_whole_code() -> None:
    # Two rank-30 components, sampled: their sums would pass max_vectors, so the whole code is searched under it.
    part = np.random.default_rng(11).integers(0, 2, size=(30, 60)).astype(np.int8)
    code = direct_sum(part, part[:, ::-1])
    payload, rows = autkit.find_low_weight_codewords(code, low_weight_method="random-ge", max_vectors=5, threads=1)
    assert payload["direct_sum"]["applied"] is False
    assert payload["direct_sum"]["reason"] == "max_vectors caps the whole code's rows"
    assert len(rows) <= 5


def test_cross_sums_are_every_sum_within_the_ceiling() -> None:
    rng = np.random.default_rng(2)
    parts = []
    for size, cols in ((5, 4), (4, 3), (3, 5)):
        local = np.unique(rng.integers(0, 2, size=(size, cols)).astype(np.int8), axis=0)
        local = local[local.any(axis=1)]
        parts.append((local, local.sum(axis=1).astype(np.int64)))
    width = sum(local.shape[1] for local, _ in parts)
    lifted, offset = [], 0
    for local, weights in parts:
        rows = np.zeros((len(local), width), dtype=np.int8)
        rows[:, offset : offset + local.shape[1]] = local
        lifted.append((rows, weights))
        offset += local.shape[1]
    for ceiling in (0, 2, 4, 12):
        sums, weights = ds._cross_sums(lifted, ceiling=ceiling, cols=width)
        expected = set()
        for picks in itertools.product(*[[None, *range(len(rows))] for rows, _ in lifted]):
            row = np.zeros(width, dtype=np.int8)
            for (rows, _), pick in zip(lifted, picks, strict=True):
                if pick is not None:
                    row ^= rows[pick]
            if int(row.sum()) <= ceiling:
                expected.add(row.tobytes())
        assert {row.tobytes() for row in sums} == expected and len(sums) == len(expected)
        assert np.array_equal(weights, sums.sum(axis=1))


def test_cross_sums_stop_at_the_call_deadline() -> None:
    import time

    from autkit.runtime.deadline import DeadlineExceeded, call_deadline

    rows = np.eye(4, dtype=np.int8)
    parts = [(rows, np.ones(4, dtype=np.int64)), (rows, np.ones(4, dtype=np.int64))]
    with pytest.raises(DeadlineExceeded), call_deadline(1e-6):
        time.sleep(0.01)
        ds._cross_sums(parts, ceiling=2, cols=4)


def test_two_simplex_components_form_only_their_sums() -> None:
    # Every word of the [4095, 12] simplex code has weight 2048, the frontier: the whole code's classes are the two
    # components' words alone, formed without visiting the 4095 * 4096 pairs of them.
    simplex = np.array([[(c >> b) & 1 for c in range(1, 1 << 12)] for b in range(12)], dtype=np.int8)
    payload, rows = autkit.find_low_weight_codewords(direct_sum(simplex, simplex), threads=1)
    assert payload["direct_sum"]["route"] == "component-sums"
    assert rows.shape == (8190, 8190) and payload["weight_counts"] == {"2048": 8190}


def test_an_unproved_component_stop_is_not_hidden_by_a_proved_one() -> None:
    merged = ds._summed_search_fields
    for proved in ("exhaustive-rowspace", "certified", "zero-rank"):
        for unproved in ("projected-over-budget", "stalled", "memory", "saturated", "an-unlisted-stop"):
            stops = [{"low_weight_stop_reason": proved}, {"low_weight_stop_reason": unproved}]
            assert merged(stops)["low_weight_stop_reason"] == unproved
            assert merged(stops[::-1])["low_weight_stop_reason"] == unproved


def test_a_component_cut_short_is_not_hidden_by_another_that_saturated() -> None:
    # [[238,0]] under a 1,000 s search cutoff: one component reached its 500 s share, the other saturated in 71 s.
    merged = ds._summed_search_fields
    for cut in ("timeout", "projected-over-budget", "stalled", "memory-guard", "vector-cap", "trial-budget"):
        for reached in ("saturated", "unique-target", "bound-target", "stability-target", "rank-complete"):
            stops = [{"low_weight_stop_reason": reached}, {"low_weight_stop_reason": cut}]
            assert merged(stops)["low_weight_stop_reason"] == cut
            assert merged(stops[::-1])["low_weight_stop_reason"] == cut
    # A stop the order does not list ranks after the cuts and before every stop rule that fired.
    unlisted = [{"low_weight_stop_reason": "round-cap"}]
    assert merged([*unlisted, {"low_weight_stop_reason": "saturated"}])["low_weight_stop_reason"] == "round-cap"
    assert merged([*unlisted, {"low_weight_stop_reason": "timeout"}])["low_weight_stop_reason"] == "timeout"


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_components_above_the_enumeration_rank_are_proved_by_their_own_certificates(backend: str) -> None:
    # Two isomorphic [64,30] components (rank 30 > 28): each search certified its classes with BZ, but the feed's
    # proof only compared component histograms, which stop at rank 28, so the group stayed uncertified though the
    # whole-code search certifies the same group.

    code = repo_code("codetables_gf2/n64k30")["g"].astype(np.int8)
    permuted = code[:, np.random.default_rng(5).permutation(code.shape[1])]
    zero = np.zeros_like(code)
    matrix = np.block([[code, zero], [zero, permuted]])
    split = autkit.find_code_automorphisms(matrix, kind="classical", backend=backend, threads=4, seed=1)
    whole = autkit.find_code_automorphisms(matrix, kind="classical", backend=backend, decompose=False, threads=4)
    assert split["automorphisms"]["group_scope"] == whole["automorphisms"]["group_scope"] == "full-code-group"
    assert split["automorphisms"]["order_int"] == whole["automorphisms"]["order_int"]
    if backend == "desauto":
        assert split["automorphisms"]["certificate"]["invariant_completeness_proof"] == "component-bz-certificates"
        assert {c.get("classes_proof") for c in split["raw"]["components"]} == {"component-bz-certificate"}


def test_a_component_certificate_that_does_not_hold_proves_nothing() -> None:

    code = repo_code("codetables_gf2/n64k30")["g"].astype(np.int8)
    payload, rows = autkit.find_low_weight_codewords(code, low_weight_method="bz", threads=2)
    certificate = dict(payload["bz_certificate"])
    local = np.asarray(rows, dtype=np.int8)
    weights = local.sum(axis=1)
    assert ds._verify_certified_component(
        local, weights, basis=code, tb=1, class_count=0, certificate=("bz", certificate), max_bytes=1 << 30
    ) == (True, None)
    dropped = local[1:]
    verified, reason = ds._verify_certified_component(
        dropped,
        dropped.sum(axis=1),
        basis=code,
        tb=1,
        class_count=0,
        certificate=("bz", certificate),
        max_bytes=1 << 30,
    )
    assert not verified and "BZ certificate does not hold" in str(reason)


def _qgpu56_twice() -> dict[str, np.ndarray]:
    from _code_fixtures import corpus

    code = corpus("qgpu/n56_k8_d7")
    hx, hz = np.asarray(code["hx"], dtype=np.int8), np.asarray(code["hz"], dtype=np.int8)
    perm = np.random.default_rng(5).permutation(hx.shape[1])

    def direct_sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros((a.shape[0] + b.shape[0], a.shape[1] + b.shape[1]), dtype=np.int8)
        out[: a.shape[0], : a.shape[1]], out[a.shape[0] :, a.shape[1] :] = a, b
        return out

    return {"hx": direct_sum(hx, hx[:, perm]), "hz": direct_sum(hz, hz[:, perm])}


def test_css_components_are_proved_by_their_css_side_certificates(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two [[56,8,7]] components (stabilizer rank 48 each): their searches certify the classes on the CSS sides.
    code = _qgpu56_twice()
    split = autkit.find_code_automorphisms(code, kind="css", threads=4, seed=1)
    whole = autkit.find_code_automorphisms(code, kind="css", decompose=False, threads=4, seed=1)
    assert split["automorphisms"]["group_scope"] == whole["automorphisms"]["group_scope"] == "full-code-group"
    assert split["automorphisms"]["order_int"] == whole["automorphisms"]["order_int"]
    assert {c.get("classes_proof") for c in split["raw"]["components"]} == {"component-css-bz-certificate"}
    # The proof goes through the certificate check: one that does not hold leaves the group uncertified.
    from autkit.automorphism import css_bz

    monkeypatch.setattr(css_bz, "verify_css_bz_certificate", lambda *_args, **_kwargs: (False, "tampered"))
    refused = autkit.find_code_automorphisms(code, kind="css", threads=4, seed=1)
    assert refused["automorphisms"]["group_scope"] == "uncertified"
    assert any("tampered" in str(c.get("classes_verified_reason")) for c in refused["raw"]["components"])
