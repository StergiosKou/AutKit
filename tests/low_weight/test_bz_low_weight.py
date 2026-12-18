"""Brouwer-Zimmermann classes: exactness, the certificate check and the certified group."""

from __future__ import annotations

import itertools
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from _code_fixtures import _gf2_basis, _gf2_rank, _tripled, corpus, golay24, repo_code

import autkit
from autkit._linalg.packing import PackedRows
from autkit.automorphism import certification_first
from autkit.low_weight import bz_low_weight
from autkit.low_weight.bz_low_weight import run_bz_low_weight, select_bz_code, verify_bz_certificate
from autkit.quantum.css_code import gf2_kernel_basis


def _all_codewords(matrix: np.ndarray) -> np.ndarray:
    basis = _gf2_basis(np.asarray(matrix, dtype=np.int8)).astype(np.uint8)
    rank = int(basis.shape[0])
    messages = ((np.arange(1, 1 << rank)[:, None] >> np.arange(rank)) & 1).astype(np.uint8)
    return (messages @ basis) % 2


def _expected_classes(matrix: np.ndarray, class_count: int) -> set[bytes]:
    """Every codeword up to the rank frontier, extended to `class_count` classes, by exhaustive enumeration."""
    words = _all_codewords(matrix)
    rank = _gf2_rank(matrix)
    weights = words.sum(axis=1)
    distinct = sorted(set(weights.tolist()))
    for index, weight in enumerate(distinct):
        if index + 1 >= class_count and _gf2_rank(words[weights <= weight]) == rank:
            return {row.tobytes() for row in words[weights <= weight].astype(np.int8)}
    return {row.tobytes() for row in words.astype(np.int8)}


def _row_set(rows: PackedRows) -> set[bytes]:
    return {row.tobytes() for row in rows.dense()}


def _random_code(rng: np.random.Generator) -> np.ndarray:
    n = int(rng.integers(4, 36))
    rows = int(rng.integers(1, min(n, 16) + 3))
    return (rng.random((rows, n)) < rng.uniform(0.1, 0.6)).astype(np.int8)


def test_bz_classes_match_exhaustive_enumeration() -> None:
    rng = np.random.default_rng(2026)
    for _trial in range(120):
        matrix = _random_code(rng)
        if not matrix.any() or _gf2_rank(matrix) > 16:
            continue
        class_count = int(rng.integers(0, 3))
        payload, rows = run_bz_low_weight(matrix, threads=int(rng.integers(1, 4)), class_count=class_count)
        assert payload["bz_certified"] is True
        assert _row_set(rows) == _expected_classes(matrix, class_count)


@pytest.mark.parametrize(
    ("name", "matrix"),
    [
        (
            "hamming-7-4",
            np.array([[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]),
        ),
        ("golay-24-12", golay24()),
        ("repetition-9", np.ones((1, 9), dtype=np.int8)),
        ("full-space-6", np.eye(6, dtype=np.int8)),
    ],
)
def test_bz_classes_of_structured_codes(name: str, matrix: np.ndarray) -> None:
    payload, rows = run_bz_low_weight(np.asarray(matrix, dtype=np.int8), threads=2)
    assert payload["bz_certified"] is True, name
    assert _row_set(rows) == _expected_classes(np.asarray(matrix, dtype=np.int8), 0), name


@pytest.mark.parametrize("words", range(1, 10))
def test_bz_classes_match_the_count_walk_at_every_redundancy_width(words: int) -> None:
    """Rank 24 with 1 to 9 words of redundancy per row: the last index runs over rows of every kernel width (and the
    generic one past eight words), with hits and without; the classes must be the walk's codewords up to BZ's target."""
    from autkit.low_weight.weight_count import weight_distribution

    rng = np.random.default_rng(words)
    rank = 24
    redundancy = 64 * words - int(rng.integers(0, 40))
    density = float(rng.uniform(0.05, 0.3))
    matrix = np.hstack([np.eye(rank, dtype=np.int8), (rng.random((rank, redundancy)) < density).astype(np.int8)])
    payload, rows = run_bz_low_weight(matrix, threads=2, memory_budget_mb=256)
    assert payload["bz_certified"] is True
    target = int(payload["bz_target_weight"])
    # One row more than BZ returned: one word BZ missed leaves the sets unequal, two or more overflow the collection.
    walk = weight_distribution(
        matrix, threads=2, memory_budget_mb=256, allow_dual=False, collect_weight=target, max_collect_rows=len(rows) + 1
    )
    assert walk.rows is not None
    assert _row_set(rows) == _row_set(walk.rows)


@pytest.mark.parametrize("factor", [0.0, -1.0, float("inf"), float("nan")])
def test_the_infeasibility_factor_must_be_positive_and_finite(factor: float) -> None:
    with pytest.raises(ValueError, match="infeasible_factor"):
        run_bz_low_weight(golay24(), threads=1, stop_when_infeasible=True, infeasible_factor=factor)


def test_a_factor_of_one_certifies_what_finishes() -> None:
    # Without a deadline the projection never stops a run, so the factor changes nothing there.
    once = run_bz_low_weight(golay24(), threads=1, stop_when_infeasible=True, infeasible_factor=1.0)
    twice = run_bz_low_weight(golay24(), threads=1, stop_when_infeasible=True)
    assert once[0]["bz_certified"] is True and np.array_equal(once[1].words, twice[1].words)


def test_bz_result_is_independent_of_the_thread_count() -> None:
    matrix = golay24()
    single = run_bz_low_weight(matrix, threads=1)
    several = run_bz_low_weight(matrix, threads=4)
    assert np.array_equal(single[1].words, several[1].words)
    assert single[0]["bz_certificate"] == several[0]["bz_certificate"]


def test_bz_reaches_a_hidden_light_word_beyond_the_defining_rows() -> None:
    # Dense defining rows of a code whose lightest classes the rows do not show.
    rng = np.random.default_rng(5)
    light = np.zeros((1, 30), dtype=np.int8)
    light[0, :3] = 1
    basis = np.vstack([light, (rng.random((11, 30)) < 0.5).astype(np.int8)])
    mixing = np.tril(np.ones((12, 12), dtype=np.int8))
    payload, rows = run_bz_low_weight((mixing @ basis) % 2)
    assert payload["bz_certified"] is True
    assert light[0].tobytes() in _row_set(rows)


def test_bz_stops_uncertified_at_its_limits() -> None:
    matrix = golay24()
    payload, _rows = run_bz_low_weight(matrix, max_combinations=1)
    assert payload["bz_certified"] is False
    assert payload["low_weight_stop_reason"] == "combination-limit"
    assert payload["completion_exact"] is False


def _certificate_case() -> tuple[np.ndarray, dict, PackedRows, np.ndarray]:
    matrix = golay24()
    payload, rows = run_bz_low_weight(matrix)
    basis = _gf2_basis(matrix)
    return basis, payload["bz_certificate"], rows, rows.hamming_weights()


def test_bz_certificate_check_accepts_the_kernel_certificate() -> None:
    basis, certificate, rows, weights = _certificate_case()
    assert verify_bz_certificate(basis, certificate, rows, weights, defining_rows=golay24()) == (True, None)


def _drop_row(rows: PackedRows, index: int) -> PackedRows:
    return PackedRows(np.delete(rows.words, index, axis=0), rows.cols)


def _tampered_cases() -> list[tuple[str, Callable[[dict, PackedRows], tuple[dict, PackedRows]]]]:
    def truncated_class(certificate: dict, rows: PackedRows) -> tuple[dict, PackedRows]:
        return certificate, _drop_row(rows, 0)

    def truncated_class_with_matching_counts(certificate: dict, rows: PackedRows) -> tuple[dict, PackedRows]:
        # A defining row of the lightest class is dropped and the counts are rewritten to agree.
        defining = {row.tobytes() for row in golay24()}
        dense = rows.dense()
        index = next(i for i, row in enumerate(dense) if row.tobytes() in defining)
        weight = str(int(dense[index].sum()))
        counts = dict(certificate["class_counts"])
        counts[weight] -= 1
        return {**certificate, "class_counts": counts}, _drop_row(rows, index)

    def lowered_message_weights(certificate: dict, rows: PackedRows) -> tuple[dict, PackedRows]:
        return {**certificate, "message_weights": [max(0, p - 1) for p in certificate["message_weights"]]}, rows

    def dependent_information_set(certificate: dict, rows: PackedRows) -> tuple[dict, PackedRows]:
        # Columns off the support of a codeword cannot be an information set.
        sets = [list(columns) for columns in certificate["information_sets"]]
        sets[0] = [column for column in range(24) if not golay24()[0, column]][:12]
        assert _gf2_rank(golay24()[:, sets[0]]) < 12
        return {**certificate, "information_sets": sets}, rows

    def overlapping_sets_claimed_fresh(certificate: dict, rows: PackedRows) -> tuple[dict, PackedRows]:
        # The second set repeats the first while the producer still calls all its columns fresh.
        sets = [list(columns) for columns in certificate["information_sets"]]
        sets[1] = sets[0]
        return {**certificate, "information_sets": sets, "fresh_counts": [12] * len(sets)}, rows

    def wrong_rank(certificate: dict, rows: PackedRows) -> tuple[dict, PackedRows]:
        return {**certificate, "rank": certificate["rank"] + 1}, rows

    return [
        ("truncated class", truncated_class),
        ("truncated class with rewritten counts", truncated_class_with_matching_counts),
        ("lowered message weights", lowered_message_weights),
        ("dependent information set", dependent_information_set),
        ("overlapping sets claimed fresh", overlapping_sets_claimed_fresh),
        ("wrong rank", wrong_rank),
    ]


@pytest.mark.parametrize(("label", "tamper"), _tampered_cases())
def test_bz_certificate_check_rejects_a_tampered_claim(
    label: str, tamper: Callable[[dict, PackedRows], tuple[dict, PackedRows]]
) -> None:
    basis, certificate, rows, _weights = _certificate_case()
    certificate, rows = tamper(certificate, rows)
    ok, reason = verify_bz_certificate(basis, certificate, rows, rows.hamming_weights(), defining_rows=golay24())
    assert ok is False, label
    assert reason


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_bz_certifies_the_full_classical_group(backend: str) -> None:
    result = autkit.find_code_automorphisms(golay24(), kind="classical", low_weight_method="bz", backend=backend)
    aut = result["automorphisms"]
    assert aut["order_int"] == 244823040
    assert aut["group_scope"] == "full-code-group"
    assert aut["certificate"]["invariant_completeness_proof"] == "brouwer-zimmermann-information-set-bound"


def test_truncated_bz_class_does_not_certify(monkeypatch: pytest.MonkeyPatch) -> None:
    real = bz_low_weight.run_bz_low_weight

    def truncating(*args: object, **kwargs: object) -> tuple[dict, PackedRows]:
        payload, rows = real(*args, **kwargs)
        return payload, _drop_row(rows, 0)

    monkeypatch.setattr(bz_low_weight, "run_bz_low_weight", truncating)
    result = autkit.find_code_automorphisms(golay24(), kind="classical", low_weight_method="bz")
    aut = result["automorphisms"]
    assert aut["group_scope"] == "uncertified"
    assert aut["certificate"]["invariant_completeness_proof"] is None
    assert "class sizes" in result["raw"]["desauto_invariant_reason_not_complete"]


def test_unfinished_bz_search_leaves_a_subgroup() -> None:
    # A dense [80, 40] code has high minimum weight, so a 1 ms BZ budget cannot certify.
    matrix = np.random.default_rng(7).integers(0, 2, (40, 80), dtype=np.int8)
    result = autkit.find_code_automorphisms(
        matrix, kind="classical", low_weight_method="bz", low_weight_timeout_sec=1e-9, timeout_sec=60
    )
    assert result["raw"]["low_weight_stop_reason"] == "timeout"
    assert result["automorphisms"]["group_scope"] == "uncertified"


def test_select_bz_code_takes_the_cheaper_side() -> None:
    # The dual of a [n, n-2] code is two-dimensional: its classes certify at once.
    rng = np.random.default_rng(3)
    checks = (rng.random((2, 40)) < 0.5).astype(np.int8)
    code = np.asarray(gf2_kernel_basis(checks, width=40), dtype=np.int8)
    chosen, note = select_bz_code(code)
    assert note["code"] == "dual"
    assert _gf2_rank(chosen) == 2


def test_select_bz_code_checks_dual_memory_before_self_dual_product(monkeypatch: pytest.MonkeyPatch) -> None:
    # A tight memory budget must skip the dual before calling gf2_matmul_is_zero(basis, basis.T).
    from autkit._linalg import gf2_matmul

    def forbid(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("gf2_matmul_is_zero ran before the dual memory guard")

    monkeypatch.setattr(gf2_matmul, "gf2_matmul_is_zero", forbid)
    rng = np.random.default_rng(11)
    code = np.hstack([np.eye(100, dtype=np.int8), rng.integers(0, 2, (100, 100), dtype=np.int8)])
    monkeypatch.setattr(bz_low_weight, "dual_admission_bytes", lambda _cols: 1 << 30)
    _chosen, note = select_bz_code(code, memory_budget_mb=16)
    assert note["code"] == "code"
    assert note["dual_skipped"] == "memory"


def test_the_probe_key_of_sparse_input_is_packed_without_a_dense_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    # The certified-probe key packs a sparse input from its entries, as the BZ runner does: no dense copy is made,
    # and the key equals that of the same rows given dense.
    scipy_sparse = pytest.importorskip("scipy.sparse")
    dense = (np.random.default_rng(5).random((12, 70)) < 0.3).astype(np.int8)
    sparse = scipy_sparse.csr_matrix(dense)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the sparse input was made dense")

    monkeypatch.setattr(type(sparse), "toarray", refuse)
    monkeypatch.setattr(type(sparse), "todense", refuse)
    assert bz_low_weight._packed_matrix_key(sparse, 0) == bz_low_weight._packed_matrix_key(dense, 0)


def test_a_memory_stopped_bz_search_keeps_its_rows_and_stop_at_every_worker_count() -> None:
    # Near a 1 MiB budget each extra worker's reservation would stop a step one worker completes: the step runs again
    # on one worker, so the rows, stop and certificate are those of a one-worker run.
    rng = np.random.default_rng(7)
    matrix = np.hstack([np.eye(45, dtype=np.int8), rng.integers(0, 2, (45, 54), dtype=np.int8)])
    results = []
    for threads in (1, 2, 4, 8):
        payload, rows = run_bz_low_weight(
            matrix, threads=threads, memory_budget_mb=1, min_target_weight=24, max_combinations=220_000
        )
        dense = np.asarray(rows.dense(), dtype=np.uint8)
        results.append(
            (
                payload["low_weight_stop_reason"],
                payload["bz_combinations"],
                payload["bz_certificate"],
                sorted(map(bytes, dense)),
            )
        )
    assert results[0][0] == "combination-limit"
    assert all(result == results[0] for result in results[1:])


def test_a_side_probe_stopped_at_the_certified_cost_cannot_win(monkeypatch: pytest.MonkeyPatch) -> None:
    # The dual side certifies in 10 combinations; the code side is then probed with a cap of 10 and stops there.
    # However low its projection, it does not displace the side that certified.
    rng = np.random.default_rng(3)
    checks = (rng.random((2, 40)) < 0.5).astype(np.int8)
    code = np.asarray(gf2_kernel_basis(checks, width=40), dtype=np.int8)
    caps: list[int] = []

    def probe(matrix: object, **kwargs: object) -> tuple[dict, None]:
        cap = int(cast(int, kwargs["max_combinations"]))
        caps.append(cap)
        rank = int(_gf2_rank(np.asarray(matrix)))
        if rank == 2:
            return {"rank": 2, "bz_certified": True, "bz_combinations": 10, "bz_target_weight": 9}, None
        return {
            "rank": rank,
            "bz_certified": False,
            "bz_combinations": cap,
            "bz_projected_combinations": 0,
            "bz_target_weight": 2,
        }, None

    monkeypatch.setattr(bz_low_weight, "run_bz_low_weight", probe)
    _chosen, note = select_bz_code(code)
    assert caps == [bz_low_weight.BZ_SIDE_PROBE_COMBINATIONS, 10]
    assert note["code"] == "dual"
    assert note["estimates"]["code"]["certified_in_probe"] is False
    assert note["estimates"]["code"]["probe_cap"] == 10
    assert note["estimates"]["code"]["combinations"] == 11


def test_dual_side_gives_the_same_classical_group() -> None:
    code = golay24()[:, :23][:11]
    direct = autkit.find_code_automorphisms(code, kind="classical", low_weight_method="bz", threads=2)
    exhaustive = autkit.find_code_automorphisms(code, kind="classical", threads=2)
    assert direct["automorphisms"]["order_int"] == exhaustive["automorphisms"]["order_int"]
    assert direct["automorphisms"]["group_scope"] == exhaustive["automorphisms"]["group_scope"] == "full-code-group"


def test_bz_on_the_tripled_code_matches_the_enumerated_quantum_group() -> None:
    matrix = corpus("codetables/n9k1")["s"].astype(np.int8)
    tripled = _tripled(matrix)
    assert _gf2_rank(tripled) <= 28
    bz = autkit.find_code_automorphisms(matrix, kind="qpcm", low_weight_method="bz", threads=2, decompose=False)
    enumerated = autkit.find_code_automorphisms(matrix, kind="qpcm", threads=2, decompose=False)
    assert bz["automorphisms"]["group_scope"] == enumerated["automorphisms"]["group_scope"] == "full-code-group"
    assert bz["automorphisms"]["order_int"] == enumerated["automorphisms"]["order_int"]
    assert (
        bz["automorphisms"]["certificate"]["invariant_completeness_proof"] == "brouwer-zimmermann-information-set-bound"
    )


@pytest.mark.medium
def test_default_search_certifies_by_bz_above_the_enumeration_rank() -> None:
    matrix = repo_code("bivariate_bicycle/n72_k12")["hx"].astype(np.int8)
    assert _gf2_rank(matrix) > 28
    result = autkit.find_code_automorphisms(matrix, kind="classical", threads=2)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["raw"]["bz_first"]["certified"] is True


@pytest.mark.medium
@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_default_css_permutation_group_is_certified(backend: str) -> None:
    code = repo_code("bivariate_bicycle/n72_k12")
    spec = autkit.EmbeddingSpec(matrix=np.zeros((0, code["hx"].shape[1]), dtype=np.uint8), name="none")
    result = autkit.find_code_automorphisms(
        (code["hx"], code["hz"]), kind="embedded", embedding=spec, backend=backend, threads=2
    )
    assert result["automorphisms"]["order_int"] == 432
    assert result["automorphisms"]["group_scope"] == "full-code-group"


def test_bz_refuses_the_two_block_layout() -> None:
    with pytest.raises(ValueError, match="two-block"):
        bz_low_weight.run_bz_feed(
            np.eye(4, dtype=np.int8), tb=2, threads=1, memory_budget_mb=0, low_weight_timeout_sec=0.0, class_count=0
        )


def test_systematic_rows_lie_in_the_code() -> None:
    matrix = golay24()
    payload, _rows = run_bz_low_weight(matrix)
    basis = _gf2_basis(matrix)
    for columns in payload["bz_certificate"]["information_sets"]:
        systematic = bz_low_weight._systematic_rows(basis, columns)
        assert np.array_equal(systematic[:, columns], np.eye(12, dtype=systematic.dtype))
        assert _gf2_rank(np.vstack([basis, systematic])) == 12


def test_information_sets_are_bases_with_the_reported_fresh_counts() -> None:
    for matrix in (
        golay24(),
        np.vstack([golay24(), golay24()[:3]]),
        (np.arange(60).reshape(6, 10) % 3 == 0).astype(np.int8),
    ):
        payload, _rows = run_bz_low_weight(matrix)
        certificate = payload["bz_certificate"]
        rank = _gf2_rank(matrix)
        seen: set[int] = set()
        for columns, fresh in itertools.zip_longest(certificate["information_sets"], certificate["fresh_counts"]):
            assert _gf2_rank(np.asarray(matrix)[:, columns]) == rank
            assert fresh == len(set(columns) - seen)
            seen |= set(columns)


_PRESENTATION = np.array(
    [[0, 0, 0, 0, 0, 1, 0, 0], [1, 0, 0, 1, 1, 1, 1, 1], [0, 1, 0, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 1, 1, 1]],
    dtype=np.int8,
)


def _row_set_of(matrix: np.ndarray) -> set[bytes]:
    return {row.tobytes() for row in np.asarray(matrix, dtype=np.int8)}


@pytest.mark.parametrize("method", [None, "bz"])
@pytest.mark.parametrize(
    ("backend", "options"),
    [
        ("traces", {"include_check_nodes": True}),
        ("nauty", {"include_check_nodes": True}),
        ("traces", {"max_support_nodes": 1}),
        ("desauto", {"dump_vectors_path": "rows.bmat"}),
    ],
)
def test_options_that_read_the_defining_rows_keep_the_code(
    tmp_path: Path, method: str | None, backend: str, options: dict
) -> None:
    # The dual has the same code group, not the same row stabilizer or row dump.
    options = {key: (str(tmp_path / value) if key == "dump_vectors_path" else value) for key, value in options.items()}
    result = autkit.find_code_automorphisms(
        _PRESENTATION,
        kind="classical",
        backend=backend,
        low_weight_method=method,
        max_exhaustive_rows=3 if method is None else None,
        engine_options=options,
        threads=1,
    )
    assert not (result["raw"].get("dual_code_search") or {}).get("applied")
    if options.get("include_check_nodes"):
        rows = _row_set_of(_PRESENTATION)
        assert result["automorphisms"]["order_int"] == 12
        for generator in result["automorphisms"]["generators"]:
            assert _row_set_of(_PRESENTATION[:, np.asarray(generator)]) == rows


def test_native_core_rejects_bits_past_the_column_count() -> None:
    words = np.array([[2], [1]], dtype=np.uint64)
    with pytest.raises(ValueError, match="past the column count"):
        bz_low_weight._bz_native_module().run_bz_low_weight(words, 1, threads=1, timeout_sec=0.05)


@pytest.mark.parametrize("cols", [512, 2048])
def test_preprocessing_is_charged_to_the_memory_budget(cols: int) -> None:
    # One information set per column: their redundancy maps alone exceed 1 MiB.
    payload, _rows = run_bz_low_weight(np.ones((1, cols), dtype=np.int8), threads=1, memory_budget_mb=1)
    assert payload["bz_certified"] is False
    assert payload["low_weight_stop_reason"] == "memory-budget"


def test_memory_stop_publishes_the_same_rows_every_time() -> None:
    outcomes = set()
    for _run in range(12):
        payload, rows = run_bz_low_weight(np.eye(100, dtype=np.int8), threads=2, class_count=100, memory_budget_mb=1)
        assert payload["low_weight_stop_reason"] == "memory-budget"
        outcomes.add((rows.words.tobytes(), str(payload["bz_certificate"])))
    assert len(outcomes) == 1


def test_memory_limited_outcome_is_the_same_at_any_thread_count() -> None:
    # The step near the budget fills hit chunks unevenly across workers; only row counts may decide.
    matrix = np.vstack([np.eye(127, dtype=np.int8), np.zeros((256, 127), dtype=np.int8)])
    outcomes = set()
    for threads in (1, 2):
        for _run in range(20):
            payload, rows = autkit.find_low_weight_codewords(
                matrix,
                low_weight_method="bz",
                low_weight_class_count=2,
                memory_budget_mb=1,
                threads=threads,
                seed=7,
                low_weight_timeout_sec=0,
                timeout_sec=0,
            )
            outcomes.add((np.asarray(rows).tobytes(), payload["completion_exact"], payload["low_weight_stop_reason"]))
    assert len(outcomes) == 1


@pytest.mark.medium
def test_native_core_stays_within_its_memory_budget(tmp_path: Path) -> None:
    # Every allocation of the core is counted through operator new; the peak must fit the budget.
    import shutil

    from _native_harness import run_native
    from _test_paths import ROOT

    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    binary = tmp_path / "bz_memory_budget"
    run_native(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-pthread",
            f"-I{ROOT / 'src/cpp'}",
            f"-I{ROOT / 'src/cpp/core'}",
            str(ROOT / "src/cpp/tests/bz_memory_budget_main.cpp"),
            str(ROOT / "src/cpp/core/low_weight/bz_low_weight.cpp"),
            "-o",
            str(binary),
        ],
        timeout=120,
    )
    assert run_native([binary], timeout=120).stdout.strip() == "bz memory budget passed"


@pytest.mark.medium
def test_the_last_level_matches_a_scalar_count(tmp_path: Path) -> None:
    # The walker's last index at every start and the NEON lane mask, against popcounts
    # (src/cpp/tests/bz_last_level_main.cpp); an AArch64 host must build and check the lanes.
    import platform
    import shutil

    from _native_harness import run_native
    from _test_paths import ROOT

    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    binary = tmp_path / "bz_last_level"
    run_native(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-pthread",
            f"-I{ROOT / 'src/cpp'}",
            f"-I{ROOT / 'src/cpp/core'}",
            str(ROOT / "src/cpp/tests/bz_last_level_main.cpp"),
            "-o",
            str(binary),
        ],
        timeout=120,
    )
    output = run_native([binary], timeout=120).stdout.strip()
    if platform.machine().lower() in ("arm64", "aarch64"):
        assert output == "bz last level passed"
    else:
        assert output in ("bz last level passed", "bz last level passed without NEON lanes")


@pytest.mark.parametrize(
    "matrix",
    [np.ones((1, 2048), dtype=np.int8), np.random.default_rng(0).integers(0, 2, (200, 3000), dtype=np.int8)],
    ids=["many-sets", "wide"],
)
def test_preprocessing_stops_at_the_deadline(matrix: np.ndarray) -> None:
    # Packing these takes a quarter of a second or more; a 1 ms cutoff stops it.
    payload, _rows = run_bz_low_weight(matrix, threads=1, timeout_sec=0.001)
    assert payload["bz_certified"] is False
    assert payload["low_weight_stop_reason"] == "timeout"
    assert payload["time_sec"] < 0.1


def test_side_probes_run_within_the_caller_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    probes: list[dict] = []
    real = bz_low_weight.run_bz_low_weight

    def recording(matrix: object, **kwargs: object) -> tuple[dict, PackedRows]:
        if kwargs.get("max_combinations"):
            probes.append(dict(kwargs))
        return real(matrix, **kwargs)

    monkeypatch.setattr(bz_low_weight, "run_bz_low_weight", recording)
    matrix = np.random.default_rng(1).integers(0, 2, (30, 60), dtype=np.int8)
    autkit.find_code_automorphisms(
        matrix, kind="classical", timeout_sec=2.0, engine_options={"memory_budget_mb": 64}, threads=1
    )
    assert probes
    for kwargs in probes:
        assert 0.0 < float(kwargs["timeout_sec"]) <= 1.0
        assert kwargs["memory_budget_mb"] == 64


class _FallbackReached(Exception):
    """Raised by the recorded fallback so an unbounded search never starts."""


@pytest.mark.parametrize(("cutoff", "call_timeout"), [(0.04, 30.0), (0.0, 0.0)])
def test_random_ge_fallback_keeps_only_the_time_bz_left(
    monkeypatch: pytest.MonkeyPatch, cutoff: float, call_timeout: float
) -> None:
    # A finite cutoff leaves the fallback what BZ did not use; zero (unbounded) stays zero.
    from autkit.automorphism import generation_pipeline

    def slow_uncertified(matrix: object, **kwargs: object) -> tuple[dict, PackedRows]:
        time.sleep(0.044)
        payload, rows = run_bz_low_weight(matrix, max_combinations=1)
        payload["low_weight_result_transport"] = bz_low_weight.BZ_TRANSPORT
        return payload, rows

    allowances: list[float] = []
    real_plan = generation_pipeline._run_low_weight_plan

    def recording_plan(plan: Any) -> Any:
        allowances.append(float(plan.resources.low_weight_timeout_sec))
        if cutoff == 0.0:
            raise _FallbackReached
        return real_plan(plan)

    monkeypatch.setattr(certification_first, "run_bz_feed", slow_uncertified)
    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", recording_plan)
    matrix = np.random.default_rng(1).integers(0, 2, (30, 60), dtype=np.int8)
    if cutoff == 0.0:
        with pytest.raises(_FallbackReached):
            autkit.find_code_automorphisms(
                matrix, kind="classical", low_weight_timeout_sec=0.0, timeout_sec=call_timeout, threads=1
            )
        assert allowances == [0.0]
        return
    result = autkit.find_code_automorphisms(
        matrix, kind="classical", low_weight_timeout_sec=cutoff, timeout_sec=call_timeout, threads=1
    )
    assert result["raw"]["bz_first"]["certified"] is False
    assert allowances and max(allowances) < 0.01


@pytest.mark.medium
def test_an_uncertified_bz_attempt_falls_back_to_the_default_saturation_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    # The default stop is applied inside the search, not as a caller method parameter, so BZ still goes first.
    from autkit.automorphism import generation_pipeline, search_pipeline

    real = bz_low_weight.run_bz_low_weight

    def uncertified(matrix: object, **kwargs: object) -> tuple[dict, PackedRows]:
        return real(matrix, **{**kwargs, "max_combinations": 1})

    def uncertified_feed(matrix: object, **kwargs: object) -> tuple[dict, PackedRows]:
        payload, rows = uncertified(matrix)
        payload["low_weight_result_transport"] = bz_low_weight.BZ_TRANSPORT
        return payload, rows

    monkeypatch.setattr(bz_low_weight, "run_bz_low_weight", uncertified)
    monkeypatch.setattr(search_pipeline, "run_bz_feed", uncertified_feed)
    monkeypatch.setattr(generation_pipeline, "run_bz_feed", uncertified_feed)
    matrix = repo_code("bivariate_bicycle/n72_k12")["hx"].astype(np.int8)
    result = autkit.find_code_automorphisms(matrix, kind="classical", timeout_sec=60, threads=2)
    raw = result["raw"]
    assert raw["bz_first"] == raw["bz_first"] | {"applied": True, "certified": False}
    assert raw["low_weight_stop_reason"] == "saturated"
    assert result["automorphisms"]["order_int"] == 432


def test_reported_peak_holds_the_hit_buffers() -> None:
    # The step that runs out of memory held its hit rows up to the budget; the peak records them.
    budget = 1 << 20
    payload, _rows = run_bz_low_weight(np.eye(100, dtype=np.int8), threads=1, class_count=100, memory_budget_mb=1)
    assert payload["low_weight_stop_reason"] == "memory-budget"
    assert 0.75 * budget <= payload["bz_memory_peak_bytes"] <= budget


@pytest.mark.parametrize(
    ("rows", "cols", "density"),
    [(1, 580, 1.0), (1, 1500, 1.0), (10, 600, 0.5), (50, 300, 0.5), (150, 300, 0.5), (290, 300, 0.5), (200, 800, 0.02)],
)
def test_dual_admission_bounds_the_kernel_peak(rows: int, cols: int, density: float) -> None:
    import tracemalloc

    matrix = (np.random.default_rng(rows + cols).random((rows, cols)) < density).astype(np.int8)
    tracemalloc.start()
    try:
        gf2_kernel_basis(matrix, width=cols)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= bz_low_weight.dual_admission_bytes(cols)


def test_dual_admission_refuses_a_kernel_beyond_the_budget() -> None:
    # No timer: under load a short one ran out before the admission was checked.
    _chosen, note = select_bz_code(np.ones((1, 580), dtype=np.int8), threads=1, memory_budget_mb=1, timeout_sec=0.0)
    assert note["dual_skipped"] == "memory"


@pytest.mark.parametrize(
    "option",
    [
        {"max_vectors": 1},
        {"trials": 1},
        {"stab_trials": 4},
        {"stab_target": 2},
        {"max_exhaustive_rows": 5},
        {"completion_mode": "off"},
    ],
)
def test_bz_refuses_the_limits_it_does_not_honour(option: dict) -> None:
    with pytest.raises(ValueError, match="'bz'"):
        autkit.find_low_weight_codewords(golay24(), low_weight_method="bz", threads=1, **option)
    with pytest.raises(ValueError, match="'bz'"):
        autkit.find_code_automorphisms(golay24(), kind="classical", low_weight_method="bz", threads=1, **option)


def test_side_probe_time_covers_the_dual_and_skips_what_cannot_fit() -> None:
    # The dense dual of a one-row code of length 4096 needs about 50 MB, beyond a 1 MiB budget. The timer is long
    # enough that the memory check, not the time, skips the dual on a loaded or cold run.
    select_bz_code(np.ones((1, 8), dtype=np.int8), threads=1, timeout_sec=1.0)  # warm
    started = time.perf_counter()
    _chosen, note = select_bz_code(np.ones((1, 4096), dtype=np.int8), threads=1, memory_budget_mb=1, timeout_sec=1.0)
    wall = time.perf_counter() - started
    assert "dual" not in note["estimates"]
    assert note["dual_skipped"] == "memory"
    assert note["probe_sec"] >= 0.9 * wall


def test_automatic_bz_runs_within_the_worker_thread_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = bz_low_weight.run_bz_low_weight

    def recording(matrix: object, **kwargs: Any) -> tuple[dict, PackedRows]:
        calls.append(int(kwargs["threads"]))
        return real(matrix, **kwargs)

    monkeypatch.setattr(bz_low_weight, "run_bz_low_weight", recording)
    matrix = np.random.default_rng(1).integers(0, 2, (30, 60), dtype=np.int8)
    autkit.find_code_automorphisms(matrix, kind="classical", threads=0, engine_options={"worker_thread_budget": 1})
    assert calls and set(calls) == {1}


def test_sparse_input_gives_the_dense_classes() -> None:
    sparse = pytest.importorskip("scipy.sparse")

    dense_payload, dense_rows = autkit.find_low_weight_codewords(golay24(), low_weight_method="bz", threads=1)
    sparse_payload, sparse_rows = autkit.find_low_weight_codewords(
        sparse.csr_matrix(golay24()), low_weight_method="bz", threads=1
    )
    assert dense_payload["completion_exact"] is sparse_payload["completion_exact"] is True
    assert {row.tobytes() for row in np.asarray(dense_rows, dtype=np.int8)} == {
        row.tobytes() for row in np.asarray(sparse_rows, dtype=np.int8)
    }


def _never_dense(matrix: Any) -> Any:
    """`matrix`, a SciPy sparse matrix, failing any test that makes it dense."""

    def dense(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a sparse BZ input was made dense")

    matrix.toarray = matrix.todense = dense
    return matrix


def test_sparse_input_is_packed_from_its_entries_under_the_budget() -> None:
    # An empty 2048 x 2048 CSR is 512 KiB packed and 4 MiB dense: under a 1 MiB budget it runs packed, never dense.
    sparse = pytest.importorskip("scipy.sparse")

    empty = _never_dense(sparse.csr_matrix((2048, 2048), dtype=np.uint8))
    payload, rows = run_bz_low_weight(empty, memory_budget_mb=1)
    assert (payload["rank"], len(rows)) == (0, 0)
    chosen, note = select_bz_code(empty, memory_budget_mb=1)
    assert chosen is empty and note["dual_skipped"] == "memory"
    # Admitted at 16 MiB, the reduction of an int64 CSR, 32 MiB dense, runs on its 512 KiB of packed rows.
    wide = _never_dense(sparse.csr_matrix((2048, 2048), dtype=np.int64))
    assert select_bz_code(wide, memory_budget_mb=16)[1]["code_dimension"] == 0


@pytest.mark.parametrize("layout", ["csr", "csc", "coo"])
def test_sparse_input_in_any_layout_gives_the_dense_rows(layout: str) -> None:
    # Stored zeros and a wide dtype are read as the entries they are; the images are checked on the packed rows.
    sparse = pytest.importorskip("scipy.sparse")

    code = golay24()
    dense_payload, dense_rows = run_bz_low_weight(code, threads=1)
    entries = sparse.coo_matrix(code.astype(np.int64))
    padded = sparse.coo_matrix(
        (np.append(entries.data, 0), (np.append(entries.row, 0), np.append(entries.col, 1))), shape=code.shape
    )
    matrix = _never_dense(padded.asformat(layout))
    payload, rows = run_bz_low_weight(matrix, threads=1)
    assert payload["bz_certified"] is dense_payload["bz_certified"] is True
    assert rows.words.tobytes() == dense_rows.words.tobytes()
    # Self-dual codes skip the identical dual side; non-self-dual sparse inputs build the same dual as dense inputs.
    _chosen, note = select_bz_code(matrix, threads=1)
    _dense_chosen, dense_note = select_bz_code(code, threads=1)
    assert note["dual_skipped"] == "self-dual" and "dual" not in note["estimates"]
    assert note["estimates"] == dense_note["estimates"]
    non_self_dual = code[:, :23]
    sparse_nsd = _never_dense(sparse.coo_matrix(non_self_dual.astype(np.int64)).asformat(layout))
    _nsd_chosen, nsd_note = select_bz_code(sparse_nsd, threads=1)
    _nsd_dense, nsd_dense_note = select_bz_code(non_self_dual, threads=1)
    assert "dual_skipped" not in nsd_note and nsd_note["estimates"] == nsd_dense_note["estimates"]
    cyclic = np.asarray([np.roll(np.array([1, 1, 0, 1, 0, 0, 0], dtype=np.int8), s) for s in range(7)])
    shift = [(j + 1) % 7 for j in range(7)]
    _payload, image_rows = run_bz_low_weight(_never_dense(sparse.csr_matrix(cyclic)), image_generators=[shift])
    assert image_rows.words.tobytes() == run_bz_low_weight(cyclic, image_generators=[shift])[1].words.tobytes()
    with pytest.raises(ValueError, match="automorphisms"):
        run_bz_low_weight(_never_dense(sparse.csr_matrix(cyclic)), image_generators=[[1, 0, 2, 3, 4, 5, 6]])


def test_a_sparse_input_whose_packed_rows_pass_the_budget_is_refused() -> None:
    # 70000 rows of 2048 columns pack to 17.1 MiB: refused under 1 MiB before the packed rows are made.
    sparse = pytest.importorskip("scipy.sparse")

    empty = _never_dense(sparse.csr_matrix((70000, 2048), dtype=np.uint8))
    with pytest.raises(MemoryError, match=r"sparse 70000 x 2048 BZ input need 17920000 bytes, above the memory budget"):
        run_bz_low_weight(empty, memory_budget_mb=1)


@pytest.mark.parametrize("shape", [(10000, 80), (10000, 300)])
def test_side_selection_holds_its_memory_budget_for_many_rows(shape: tuple[int, int]) -> None:
    # The dual is built from independent rows, so a tall input cannot inflate it past the budget.
    import tracemalloc

    matrix = np.ones(shape, dtype=np.int8)
    tracemalloc.start()
    try:
        select_bz_code(matrix, threads=1, memory_budget_mb=1, timeout_sec=5.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= 1 << 20


@pytest.mark.parametrize("backend", ["desauto", "traces"])
@pytest.mark.parametrize(
    "controls",
    [
        {"max_vectors": 1, "trials": 1},
        {"low_weight_params": {"weightCeiling": 5}, "low_weight_method": "stern"},
        {"engine_options": {"certify": False}},
    ],
    ids=["budgets", "capping-method-parameter", "opt-out"],
)
def test_capping_controls_keep_the_plain_sampler(monkeypatch: pytest.MonkeyPatch, backend: str, controls: dict) -> None:
    from autkit.automorphism import generation_pipeline, search_pipeline

    calls: list[str] = []

    def refuse(name: str) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            raise AssertionError(f"{name} ran despite a control BZ does not honour")

        return recorded

    monkeypatch.setattr(search_pipeline, "run_bz_feed", refuse("search BZ"))
    monkeypatch.setattr(generation_pipeline, "run_bz_feed", refuse("generation BZ"))
    monkeypatch.setattr(certification_first, "run_bz_feed", refuse("certification BZ"))
    monkeypatch.setattr(bz_low_weight, "run_bz_low_weight", refuse("BZ probe"))
    matrix = np.tile(np.eye(30, dtype=np.int8), (1, 2))
    # A direct sum of 30 copies of [1 1]: it splits, so no capped search meets its group of order 2^30 * 30!.
    result = autkit.find_code_automorphisms(matrix, kind="classical", backend=backend, threads=2, **controls)
    assert calls == []
    assert "bz_first" not in result["raw"]


@pytest.mark.parametrize(
    "controls",
    [
        {"low_weight_params": {"saturationTarget": 0.01}},
        {"low_weight_params": {"geUpdate": "cc1"}},
        {"low_weight_method": "stern"},
        {"low_weight_method": "stern", "low_weight_params": {"p1": 2, "window": 10, "geUpdate": "cc1"}},
        {"stab_trials": 10},
        {"low_weight_params": {"saturationMinHits": 6}},
        {
            "low_weight_method": "stern",
            "low_weight_params": {
                "rigorousSampler": "ge",
                "rigorousSubset": 20,
                "rigorousDeficiencyCap": 12,
                "boundTarget": 0.05,
                "boundStop": True,
                "boundDataSlack": 0.01,
            },
        },
        {"low_weight_method": "stern", "low_weight_params": {"rigorousSampler": "stern", "rigorousWindow": 4}},
    ],
    ids=[
        "saturation",
        "cc",
        "stern",
        "stern-cc",
        "stab-trials",
        "saturation-min-hits",
        "rigorous-ge",
        "rigorous-stern",
    ],
)
def test_sampler_tuning_keeps_the_certification_attempt(controls: dict) -> None:
    # Tuning configures the fallback sampler; the attempt still certifies first.
    matrix = np.random.default_rng(4).integers(0, 2, (30, 70), dtype=np.int8)
    result = autkit.find_code_automorphisms(matrix, kind="classical", threads=2, timeout_sec=60, **controls)
    assert result["raw"]["bz_first"]["certified"] is True
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize(
    "name, value",
    [
        ("saturationTarget", 0.01),
        ("saturationMinHits", 6),
        ("rigorousSampler", "ge"),
        ("rigorousSubset", 20),
        ("rigorousWindow", 4),
        ("rigorousDeficiencyCap", 12),
        ("boundTarget", 0.01),
        ("boundStop", True),
        ("boundDataSlack", 0.0025),
    ],
)
def test_sampler_and_stop_tuning_never_blocks_certification(name: str, value: object) -> None:
    from autkit.automorphism.search_policy import (
        SearchPolicy,
        certification_blocking_options,
        certification_first_applies,
    )

    # The rigorous controls come with the sampler they configure.
    params = {name: value} if name.startswith("saturation") else {"rigorousSampler": "ge", name: value}
    options = {"low_weight_params": params, "trials": None, "max_vectors": None}
    assert certification_blocking_options(options) == []
    assert certification_first_applies("stern", options, rows_supplied=False, policy=SearchPolicy())


@pytest.mark.parametrize(
    "options",
    [
        {"trials": 0},
        {"max_vectors": 0},
        {"stab_target": 0},
        {"max_exhaustive_rows": 28},
        {"max_exhaustive_rows": np.int64(28)},
        {"memory_guard_rows": 0},
    ],
)
def test_a_setting_at_its_no_cap_value_keeps_certification_first(options: dict[str, object]) -> None:
    from autkit.automorphism.search_policy import certification_blocking_options

    # 0 is "no cap" for the budgets, and 28 is the default enumeration rank: the same as leaving them unset.
    assert certification_blocking_options(options) == []


@pytest.mark.parametrize(
    "options",
    [
        {"trials": 1},
        {"max_vectors": 5},
        {"stab_target": 2},
        {"max_exhaustive_rows": 0},
        {"max_exhaustive_rows": 27},
        {"memory_guard_rows": 64},
        # Not a valid value: it counts as a cap here, and the option's own validation rejects it.
        {"trials": True},
        {"trials": 0.0},
    ],
)
def test_a_setting_that_caps_skips_certification_first(options: dict[str, object]) -> None:
    from autkit.automorphism.search_policy import certification_blocking_options

    assert certification_blocking_options(options) == list(options)


@pytest.mark.parametrize(
    "options",
    [
        {"trials": 0},
        {"max_vectors": 0},
        {"stab_target": 0},
        {"max_exhaustive_rows": 28},
        {"engine_options": {"memory_guard_rows": 0}},
    ],
)
def test_the_no_cap_spellings_certify_as_the_default_call_does(options: dict[str, Any]) -> None:
    # A side rank of 24, a rank of 48: above the certification rank, so the default call certifies first.
    code = corpus("qgpu/n56_k8_d7")
    result = autkit.find_code_automorphisms((code["hx"], code["hz"]), kind="css", threads=2, **options)
    assert result["raw"]["low_weight_method"] == "bz"
    assert result["raw"]["low_weight_stop_reason"] == "certified"
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize(
    "options",
    [{"stab_target": 2}, {"trials": 1}, {"max_vectors": 5}, {"max_exhaustive_rows": 10}, {"memory_guard_rows": 64}],
)
def test_an_explicit_certify_keeps_certification_first_under_a_cap(options: dict[str, object]) -> None:
    from autkit.automorphism.search_policy import SearchPolicy, certification_first_applies, split_policy_options

    # Skipping the attempt for a cap is the default's choice; certify=True was dropped the same way.
    assert split_policy_options(None)[0].certify is None
    explicit = split_policy_options({"certify": True})[0]
    assert explicit.certify is True
    assert certification_first_applies(None, options, rows_supplied=False, policy=explicit)
    assert not certification_first_applies(None, options, rows_supplied=False, policy=SearchPolicy())
    assert not certification_first_applies(None, {}, rows_supplied=False, policy=SearchPolicy(certify=False))


@pytest.mark.parametrize(
    "options", [{"completion_mode": "off"}, {"max_exhaustive_rows": 0}, {"low_weight_params": {"weightCeiling": 8}}]
)
def test_an_explicit_certify_refuses_settings_that_ask_for_no_certified_classes(options: dict[str, object]) -> None:
    from autkit.automorphism.search_policy import SearchPolicy, certification_first_applies

    with pytest.raises(ValueError, match=r"\{'certify': True\} asks to certify"):
        certification_first_applies(None, options, rows_supplied=False, policy=SearchPolicy(certify=True))


def test_an_explicit_certify_certifies_a_stability_stop_request() -> None:
    # stab_target caps the sampler, so the default call samples; with certify=True it certified nothing either.
    code = corpus("qgpu/n56_k8_d7")
    calls = {
        "default": {},
        "certify": {"engine_options": {"certify": True}},
    }
    results = {
        name: autkit.find_code_automorphisms(
            (code["hx"], code["hz"]), kind="css", threads=2, stab_target=100, low_weight_timeout_sec=5, **extra
        )
        for name, extra in calls.items()
    }
    assert "bz_first" not in results["default"]["raw"]
    assert results["default"]["raw"]["low_weight_method"] == "random-ge"
    assert results["certify"]["raw"]["bz_first"]["certified"] is True
    assert results["certify"]["automorphisms"]["group_scope"] == "full-code-group"
    assert results["certify"]["automorphisms"]["order_int"] == results["default"]["automorphisms"]["order_int"]


def _qgpu56() -> tuple[np.ndarray, np.ndarray]:
    code = corpus("qgpu/n56_k8_d7")
    return np.asarray(code["hx"], dtype=np.int8), np.asarray(code["hz"], dtype=np.int8)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"low_weight_method": "none"}, "low_weight_method='none' skips the search"),
        ({"low_weight_representation": "css-split"}, "low_weight_representation='css-split'"),
        ({"low_weight_representation": "lc-css-split"}, "low_weight_representation='lc-css-split'"),
        ({"low_weight_representation": "symplectic", "stab_target": 100}, "low_weight_representation='symplectic'"),
        ({"store_in": "unread.bmat"}, "supplied rows"),
        ({"vectors": "hx"}, "supplied rows"),
    ],
)
def test_an_explicit_certify_refuses_routes_that_run_no_attempt(options: dict[str, object], match: str) -> None:
    # Each of these dropped the attempt without a word (vectors on Steane gave order 12; the symplectic route
    # certified with BZ and then labelled the group uncertified).
    hx, hz = _qgpu56()
    options = {key: (hx if value == "hx" else value) for key, value in options.items()}
    with pytest.raises(ValueError, match=re.escape(match)):
        autkit.find_code_automorphisms(
            (hx, hz), kind="css", threads=2, engine_options={"certify": True}, **cast(Any, options)
        )


def test_an_explicit_certify_falls_back_to_the_capped_sampler() -> None:
    # BZ cannot finish within its share of the cutoff on this code, so the sampler runs with the caller's trial cap.
    matrix = np.random.default_rng(3).integers(0, 2, (90, 200), dtype=np.int8)
    result = autkit.find_code_automorphisms(
        matrix,
        kind="classical",
        threads=2,
        seed=1,
        trials=50,
        low_weight_timeout_sec=2,
        timeout_sec=30,
        engine_options={"certify": True},
    )
    raw = result["raw"]
    assert raw["bz_first"]["certified"] is False
    assert raw["low_weight_method"] == "random-ge"
    assert raw["low_weight_stop_reason"] == "trial-budget"
    assert raw["trials"] == 50
    assert result["automorphisms"]["group_scope"] == "uncertified"


def test_a_certified_search_names_the_sampler_settings_it_left_unread() -> None:
    hx, hz = _qgpu56()
    result = autkit.find_code_automorphisms(
        (hx, hz),
        kind="css",
        threads=2,
        max_vectors=3,
        low_weight_params={"geUpdate": "cc1"},
        engine_options={"certify": True},
    )
    assert result["raw"]["low_weight_stop_reason"] == "certified"
    # The exact stage's own row budget (0) was reported in place of the caller's.
    assert result["raw"]["max_vectors"] == 3
    (warning,) = result["warnings"]
    assert "the sampler did not run" in warning
    assert "max_vectors" in warning and "low_weight_params['geUpdate']" in warning
    default = autkit.find_code_automorphisms((hx, hz), kind="css", threads=2)
    assert default["raw"]["low_weight_stop_reason"] == "certified" and default["warnings"] == []


@pytest.mark.parametrize("params", [{"weightCeiling": 0}, {"weightFloor": 0}, {"autkitCompleteCombinationLimit": 0}])
def test_a_zero_weight_bound_caps_nothing(params: dict[str, object]) -> None:
    from autkit.automorphism.search_policy import certification_blocking_options

    # Documented as unbounded (or as skipping their path): the same as unset, so certification still runs first.
    assert certification_blocking_options({"low_weight_params": params}) == []
    assert certification_blocking_options({"low_weight_params": {key: 8 for key in params}}) != []


def test_every_sampler_parameter_is_either_a_cap_or_tuning() -> None:
    from autkit.automorphism import search_policy
    from autkit.low_weight._low_weight_common import RANDOM_GE_PARAM_KEYS
    from autkit.low_weight.stern_ge_low_weight import STERN_PARAM_KEYS

    capping, tuning = search_policy._CAPPING_METHOD_PARAMS, search_policy._TUNING_METHOD_PARAMS
    assert not capping & tuning
    assert set(RANDOM_GE_PARAM_KEYS) | set(STERN_PARAM_KEYS) == capping | tuning


def test_the_policy_docstring_names_every_cap() -> None:
    import re

    from autkit.automorphism import search_policy

    caps = set(search_policy._CAPPING_OPTIONS) | search_policy._CAPPING_METHOD_PARAMS
    named = set(re.findall(r"`(\w+)`", search_policy.__doc__ or ""))
    assert caps <= named, sorted(caps - named)


def test_side_selection_stops_at_its_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[float] = []
    real = bz_low_weight.run_bz_low_weight

    def recording(matrix: object, **kwargs: Any) -> tuple[dict, PackedRows]:
        started.append(time.monotonic())
        return real(matrix, **kwargs)

    monkeypatch.setattr(bz_low_weight, "run_bz_low_weight", recording)
    begin = time.monotonic()
    _chosen, note = select_bz_code(
        np.ones((1, 4096), dtype=np.int8), threads=1, memory_budget_mb=128, timeout_sec=0.002
    )
    # Building the 16 MB dual takes far longer than 2 ms: it is cut short, and no probe starts late.
    assert note["dual_skipped"] == "timeout"
    assert all(moment - begin < 0.002 for moment in started)


def test_side_probes_use_the_requested_class_count() -> None:
    # [I11 | 1] plus ten [1, 1] blocks: twelve classes are requested, which the small dual
    # certifies at once; probing for the frontier alone picked the primal and left a subgroup.
    blocks = [np.hstack([np.eye(11, dtype=np.int8), np.ones((11, 1), dtype=np.int8)])]
    blocks += [np.ones((1, 2), dtype=np.int8)] * 10
    matrix = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)), dtype=np.int8)
    row = col = 0
    for block in blocks:
        matrix[row : row + block.shape[0], col : col + block.shape[1]] = block
        row, col = row + block.shape[0], col + block.shape[1]
    result = autkit.find_code_automorphisms(
        matrix,
        kind="classical",
        low_weight_class_count=12,
        low_weight_timeout_sec=0.5,
        timeout_sec=4,
        seed=7,
        threads=1,
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order_int"] == 1779917830225920000


@pytest.mark.medium
@pytest.mark.parametrize(("key", "order"), [("n29k0", 812), ("n31k0", 62), ("n32k0", 64)])
def test_default_search_certifies_the_indecomposable_code_tables(key: str, order: int) -> None:
    # Rank n > 28 and k = 0: the rank-aware random-GE search returns these orders as subgroups; BZ proves them.
    matrix = repo_code(f"codetables/{key}")["s"].astype(np.int8)
    result = autkit.find_code_automorphisms(matrix, kind="qpcm", threads=2, timeout_sec=60)
    assert result["raw"]["bz_first"]["certified"] is True
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order_int"] == order


def test_side_probes_leave_the_search_its_share(monkeypatch: pytest.MonkeyPatch) -> None:
    # Probes and the BZ attempt share half the cutoff, so the probes get a quarter of it and the search the rest of
    # what they leave; the dual of this rank-21 code is slow to probe. The share is checked as a budget, and the
    # trivial group the search certifies with no cutoff.
    from autkit.low_weight import bz_low_weight

    matrix = np.random.default_rng(800).integers(0, 2, (21, 800), dtype=np.int8)
    budgets: list[float] = []
    select = bz_low_weight.select_bz_code

    def spy(*args, **kwargs):
        budgets.append(kwargs["timeout_sec"])
        return select(*args, **kwargs)

    monkeypatch.setattr(bz_low_weight, "select_bz_code", spy)
    autkit.find_code_automorphisms(
        matrix, kind="classical", seed=7, threads=2, low_weight_timeout_sec=0.6, timeout_sec=0, exact=True
    )
    assert budgets == [pytest.approx(0.15)]
    result = autkit.find_code_automorphisms(
        matrix, kind="classical", seed=7, threads=2, low_weight_timeout_sec=0, timeout_sec=0, exact=True
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order_int"] == 1


@pytest.mark.parametrize("method", [None, "bz"])
@pytest.mark.parametrize("cutoff", [True, "1"])
def test_low_weight_cutoff_is_validated_before_the_probes(method: str | None, cutoff: object) -> None:
    matrix = np.tile(np.eye(21, dtype=np.int8), (1, 2))
    with pytest.raises(ValueError, match="low_weight_timeout_sec"):
        autkit.find_code_automorphisms(
            matrix, kind="classical", low_weight_method=method, low_weight_timeout_sec=cutoff, threads=1
        )


@pytest.mark.parametrize("certify", [True, False])
@pytest.mark.parametrize(
    "params, engine",
    [
        ({"rigorousSampler": "ge", "boundTarget": 0.01, "boundDataSlack": 0.02, "boundStop": True}, {}),
        ({"rigorousSampler": "ge"}, {"stern_seed_count": 1}),
        ({"uniqueTarget": 5, "uniqueTargetWeight": 2}, {}),
        ({"saturationTarget": 0.01, "geUpdate": "cc1", "rigorousSampler": "ge"}, {}),
    ],
    ids=["bound-below-slack", "rigorous-seed-streams", "unique-two-threads", "saturation-rigorous-cc-walks"],
)
@pytest.mark.parametrize("threads", [2, np.int64(2)], ids=["int", "numpy-int"])
def test_a_refused_stern_request_is_refused_whether_or_not_the_attempt_answers(
    certify: bool, params: dict, engine: dict, threads: object
) -> None:
    with pytest.raises(ValueError):
        autkit.find_code_automorphisms(
            np.hstack([np.eye(30, dtype=np.int8)] * 2),
            kind="classical",
            low_weight_method="stern",
            low_weight_params=params,
            threads=threads,
            timeout_sec=30,
            decompose=False,  # the whole rank-30 code, whose search the request configures
            engine_options={**engine, "certify": certify},
        )


def test_random_ge_unique_count_is_refused_before_the_attempt() -> None:
    with pytest.raises(ValueError, match=r"uniqueTarget'\] on random-GE needs find_low_weight_codewords"):
        autkit.find_code_automorphisms(
            np.hstack([np.eye(30, dtype=np.int8)] * 2),
            kind="classical",
            low_weight_params={"uniqueTarget": 5, "uniqueTargetWeight": 2},
            threads=2,
            timeout_sec=30,
            decompose=False,
        )


def test_a_single_worker_rigorous_cc_search_keeps_its_saturation_stop() -> None:
    result = autkit.find_code_automorphisms(
        np.hstack([np.eye(30, dtype=np.int8)] * 2),
        kind="classical",
        low_weight_method="stern",
        low_weight_params={"rigorousSampler": "ge", "geUpdate": "cc1", "saturationTarget": 0.01},
        threads=1,
        timeout_sec=30,
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"


def test_a_random_ge_rank_aware_exit_without_batches_is_refused_before_the_attempt() -> None:
    generator = np.hstack([np.eye(25, dtype=np.int8), np.random.default_rng(1).integers(0, 2, (25, 35), dtype=np.int8)])
    with pytest.raises(ValueError, match="stab_trials"):
        autkit.find_code_automorphisms(
            generator,
            kind="classical",
            low_weight_method="random-ge",
            stab_trials=0,
            low_weight_params={"rankAwareExit": True},
            threads=1,
            low_weight_timeout_sec=0.5,
        )


@pytest.mark.parametrize(
    "method, params, engine, controls",
    [
        ("stern", {"rigorousSampler": "ge", "boundTarget": 0.01, "boundDataSlack": 0.02, "boundStop": True}, {}, {}),
        ("stern", {"rigorousSampler": "ge"}, {"stern_seed_count": 1}, {}),
        ("stern", {"saturationTarget": 0.01, "geUpdate": "cc1"}, {}, {"stab_target": 5, "stab_trials": 5}),
        ("random-ge", {"uniqueTarget": 5, "uniqueTargetWeight": 2}, {}, {}),
    ],
    ids=["bound-below-slack", "rigorous-seed-streams", "saturation-stable-cc-walks", "random-ge-unique"],
)
@pytest.mark.parametrize("rank", [10, 21])
def test_a_code_the_enumeration_answers_is_not_refused_for_its_sampler_settings(
    method: str, params: dict, engine: dict, controls: dict, rank: int
) -> None:
    # Up to the enumeration's rank (28) the rowspace enumeration answers when the attempt does not, as in the base
    # release, so the sampler's settings are never used.
    result = autkit.find_code_automorphisms(
        np.hstack([np.eye(rank, dtype=np.int8)] * 2),
        kind="classical",
        low_weight_method=method,
        low_weight_params=params,
        threads=2,
        timeout_sec=30,
        engine_options=engine or None,
        **controls,
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_a_sampler_without_any_stop_is_refused_before_the_attempt(method: str) -> None:
    with pytest.raises(ValueError, match="no stopping criterion"):
        autkit.find_code_automorphisms(
            np.hstack([np.eye(30, dtype=np.int8)] * 2),
            kind="classical",
            low_weight_method=method,
            low_weight_params={"saturationTarget": 0.0},
            low_weight_timeout_sec=0,
            timeout_sec=0,
            threads=2,
        )
