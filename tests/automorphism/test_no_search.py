"""No-search feeds preserve the requested object and never trigger discovery."""

import itertools

import numpy as np
import pytest
from _code_fixtures import (
    CODE_422,
    REPO_CODES,
    _rowspace,
    corpus,
    hamming_generator,
    hamming_parity,
    permutation_group_elements,
    steane,
)

import autkit
from autkit import find_code_automorphisms
from autkit._finder import graph as graph_finder
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import completion, generation_pipeline, search_pipeline
from autkit.automorphism.result_normalization import _normalize_automorphisms
from autkit.quantum import codeword_store, pauli_tableau
from autkit.quantum.css_code import gf2_kernel_basis
from autkit.quantum.pauli_tableau import run_qpcm_automorphism_graph_native, run_qpcm_automorphism_native
from autkit.runtime import deferred_cleanup


def _forbid(*args, **kwargs):
    raise AssertionError("no-search mode attempted codeword discovery or completion")


@pytest.fixture
def no_discovery(monkeypatch):
    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", _forbid)
    monkeypatch.setattr(search_pipeline, "_prepare_direct_tb2_desauto_feed", _forbid)
    monkeypatch.setattr(completion, "_verify_complete_classes", _forbid)


# --- One no-search contract across classical, CSS and QPCM x Desauto, Traces and nauty ---

_HAMMING_H = np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1, 1]], dtype=np.int8)
_HAMMING_ROWSPACE = np.array(
    [np.bitwise_xor.reduce(_HAMMING_H[list(rows)], axis=0) for rows in itertools.combinations(range(3), 2)]
    + list(_HAMMING_H)
    + [np.bitwise_xor.reduce(_HAMMING_H, axis=0)],
    dtype=np.int8,
)  # the 7 nonzero words: a complete rowspace without the zero word
_STEANE_H = hamming_parity(3)


def _symplectic(hx, hz):
    hx, hz = np.asarray(hx, dtype=np.int8), np.asarray(hz, dtype=np.int8)
    return {"stabilizers": np.vstack([np.hstack([hx, 0 * hx]), np.hstack([0 * hz, hz])])}


_422_STABILIZERS = _symplectic(CODE_422["hx"], CODE_422["hx"])["stabilizers"]
_STEANE_STABILIZERS = _symplectic(_STEANE_H, _STEANE_H)["stabilizers"]


BACKENDS = ("desauto", "traces", "nauty")

_NO_SEARCH_CASES = {
    # (kind, code, rows for a certified no-search run): full order, defining-row order
    "hamming-classical": ("classical", _HAMMING_H, _HAMMING_ROWSPACE, 168, 6),
    "422-css": ("css", CODE_422, _rowspace(_422_STABILIZERS), 144, 48),
    "422-qpcm": ("qpcm", {"stabilizers": _422_STABILIZERS}, _rowspace(_422_STABILIZERS)[1:], 144, 48),
    "steane-qpcm": ("qpcm", {"stabilizers": _STEANE_STABILIZERS}, _rowspace(_STEANE_STABILIZERS), 1008, 12),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", sorted(_NO_SEARCH_CASES))
def test_no_search_orders_and_group_scope(case, backend):
    kind, code, complete_rows, full_order, defining_order = _NO_SEARCH_CASES[case]
    common = {"kind": kind, "backend": backend, "threads": 1}

    searched = find_code_automorphisms(code, **common)
    assert searched["automorphisms"]["order"] == str(full_order)
    assert searched["automorphisms"]["group_scope"] == "full-code-group"

    defining = find_code_automorphisms(code, low_weight_method="none", **common)
    assert defining["automorphisms"]["order"] == str(defining_order)
    assert defining["automorphisms"]["group_scope"] == "uncertified"
    assert defining["raw"]["low_weight_method"] == "none"

    complete = find_code_automorphisms(code, vectors=complete_rows, **common)
    assert complete["automorphisms"]["order"] == str(full_order)
    assert complete["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize("layout", ["symplectic", "tripled"])
@pytest.mark.parametrize("source", ["vectors", "store_in"])
def test_quantum_complete_rowspace_store_certifies_full_group(layout, source, tmp_path):
    rows = _rowspace(_422_STABILIZERS)
    if layout == "tripled":
        rows = np.asarray(pauli_tableau.aut_encode_qpcm(rows), dtype=np.int8)
    supplied = {"vectors": rows}
    if source == "store_in":
        store = tmp_path / "rows.cw.npz"
        codeword_store.save_low_weight_codewords(store, rows)
        supplied = {"store_in": store}
    result = find_code_automorphisms(CODE_422, kind="css", threads=1, **supplied)
    assert result["automorphisms"]["order"] == "144"
    assert result["automorphisms"]["group_scope"] == "full-code-group"


def test_no_search_vocabulary_is_strict():
    for spelling in ("None", "", " NONE "):
        with pytest.raises(ValueError, match="unknown low_weight_method"):
            find_code_automorphisms(_HAMMING_H, kind="classical", low_weight_method=spelling)
    with pytest.raises(ValueError, match="supplied rows"):
        find_code_automorphisms(_HAMMING_H, kind="classical", vectors=_HAMMING_H, low_weight_method="random-ge")
    with pytest.raises(ValueError, match="low_weight_representation"):
        find_code_automorphisms(CODE_422, kind="css", low_weight_method="none", low_weight_representation="symplectic")


@pytest.mark.parametrize("backend", BACKENDS)
def test_facade_no_search_keeps_defining_rows(backend, tmp_path, no_discovery):
    # Aut(C)=S3, while this presentation has only its reflection symmetry.
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    result = find_code_automorphisms(
        matrix, kind="classical", backend=backend, low_weight_method="none", threads=1, tmp_dir=str(tmp_path)
    )
    assert int(result["automorphisms"]["order"]) == 2
    assert not result["raw"]["complete_code_automorphism_result"]


def _row_set(rows: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(int(v) for v in row) for row in rows if row.any()}


def _classical_row_stabilizer(rows: np.ndarray) -> int:
    """Brute force: coordinate permutations mapping the set of nonzero rows onto itself."""
    target = _row_set(rows)
    return sum(_row_set(rows[:, list(p)]) == target for p in itertools.permutations(range(rows.shape[1])))


def _tripled_row_stabilizer(symplectic: np.ndarray) -> int:
    """Brute force: qubit permutations with per-qubit X/Z/Y relabelings mapping the tripled row set onto itself."""
    n = symplectic.shape[1] // 2
    tripled = np.hstack([symplectic[:, :n], symplectic[:, n:], symplectic[:, :n] ^ symplectic[:, n:]])
    target = _row_set(tripled)
    count = 0
    for qubits in itertools.permutations(range(n)):
        for axes in itertools.product(itertools.permutations(range(3)), repeat=n):
            source = np.empty(3 * n, dtype=np.int64)
            for q in range(n):
                for a in range(3):
                    source[axes[q][a] * n + qubits[q]] = a * n + q
            count += _row_set(tripled[:, source]) == target
    return count


_H = hamming_parity(3)
# Redundant rows (a sum and a repeat), a zero row and no RREF: the group preserves these rows as a set.
_REDUNDANT_H = np.vstack([_H[[2, 0, 1]], _H[0] ^ _H[1], _H[0], np.zeros(7, dtype=np.int8)])
_REDUNDANT_HX = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
_REDUNDANT_HZ = np.array([[1, 1, 1, 1]], dtype=np.int8)
_REDUNDANT_S = np.array([[1, 0, 0, 1, 0, 1, 1, 0], [0, 1, 1, 0, 1, 0, 0, 1], [1, 0, 0, 1, 0, 1, 1, 0]], dtype=np.int8)
_ROW_SET_CASES = {
    "classical": ("classical", _REDUNDANT_H, lambda: _classical_row_stabilizer(_REDUNDANT_H)),
    "css": (
        "css",
        (_REDUNDANT_HX, _REDUNDANT_HZ),
        lambda: _tripled_row_stabilizer(_symplectic(_REDUNDANT_HX, _REDUNDANT_HZ)["stabilizers"]),
    ),
    "qpcm": ("qpcm", {"stabilizers": _REDUNDANT_S}, lambda: _tripled_row_stabilizer(_REDUNDANT_S)),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", sorted(_ROW_SET_CASES))
def test_no_search_returns_the_stabilizer_of_the_input_rows(case, backend, no_discovery):
    kind, code, oracle = _ROW_SET_CASES[case]
    result = find_code_automorphisms(code, kind=kind, backend=backend, low_weight_method="none", threads=1)
    assert result["automorphisms"]["order"] == str(oracle())
    assert result["automorphisms"]["group_scope"] == "uncertified"
    decomposed = find_code_automorphisms(
        code, kind=kind, backend=backend, low_weight_method="none", decompose=True, threads=1
    )
    assert decomposed["automorphisms"]["order"] == result["automorphisms"]["order"]
    assert decomposed["raw"]["direct_sum"]["requested"] is True


def test_gate_and_logical_group_stages_keep_the_input_rows():
    code = (_REDUNDANT_HX, _REDUNDANT_HZ)
    expected = str(_ROW_SET_CASES["css"][2]())
    gates = autkit.find_code_gates(code, kind="css", families=("fold",), low_weight_method="none", threads=1)
    assert gates["automorphisms"]["order"] == expected
    logical = autkit.find_logical_group(code, kind="css", low_weight_method="none", threads=1)
    assert logical["automorphism_order"] == expected


@pytest.mark.parametrize("selector", [None, "random-ge"])
def test_default_searches(selector, tmp_path):
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    result = find_code_automorphisms(
        matrix, kind="classical", low_weight_method=selector, threads=1, tmp_dir=str(tmp_path)
    )
    assert int(result["automorphisms"]["order"]) == 6
    assert result["raw"]["low_weight_used"] is True


@pytest.mark.parametrize("feed_kind,expected_order", [("basis", 6), ("six", 24), ("complete", 168), ("zero", 168)])
def test_code_mode_matches_exhaustive_simplex_oracle(feed_kind, expected_order, tmp_path, no_discovery):
    matrix = np.array(list(itertools.product((0, 1), repeat=3))[1:], dtype=np.int8).T
    words = np.array(list(itertools.product((0, 1), repeat=3)), dtype=np.int8) @ matrix % 2
    feed = {"basis": matrix, "six": words[1:-1], "complete": words[1:], "zero": words[:1]}[feed_kind]
    wordset, feedset = {tuple(w) for w in words}, {tuple(w) for w in feed}
    oracle = [
        p
        for p in itertools.permutations(range(7))
        if {tuple(w) for w in words[:, p]} == wordset and {tuple(w) for w in feed[:, p]} == feedset
    ]
    payload = search_pipeline._find_automorphisms_impl(
        matrix,
        vectors=feed,
        low_weight_method="none",
        threads=1,
        tmp_dir=str(tmp_path),
        timeout_sec=None,
    )
    returned = permutation_group_elements(payload["generators"], 7)
    assert int(payload["order"]) == len(oracle) == expected_order == len(returned)
    assert returned == set(oracle)
    assert payload["low_weight_used"] is False
    assert payload["low_weight_method"] == "none"
    # The zero word alone leaves Desauto's code predicate: the code's group, but not a spanning invariant set.
    assert payload["complete_code_automorphism_result"] is (feed_kind == "complete")
    scope = _normalize_automorphisms(payload)["certificate"]["scope"]
    assert (scope == "code-predicate-group") is (feed_kind == "zero")


def _vector_retry_plan(tmp_path, **options):
    matrix = np.array([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], dtype=np.int8)
    values = {**search_pipeline._FIND_AUTOMORPHISM_DEFAULTS, "matrix": matrix, "tmp_dir": str(tmp_path), **options}
    values.pop("engine_options", None)
    values.pop("prepared_code", None)
    return search_pipeline._find_automorphisms_configuration_stage(values)


@pytest.mark.parametrize(
    ("options", "retry"),
    [
        ({}, True),
        ({"desauto_vector_retry": False}, False),
        ({"desauto_vector_retry": True}, True),
        ({"low_weight_method": "none"}, False),
        ({"low_weight_method": "none", "desauto_vector_retry": False}, False),
    ],
)
def test_desauto_vector_retry_defaults_to_auto(options, retry, tmp_path):
    assert _vector_retry_plan(tmp_path, **options).exact_backend.vector_retry is retry


def test_desauto_vector_retry_refuses_an_explicit_true_with_no_search(tmp_path):
    with pytest.raises(ValueError, match="desauto_vector_retry=True"):
        _vector_retry_plan(tmp_path, low_weight_method="none", desauto_vector_retry=True)


_HAMMING_WORDS = _rowspace(hamming_generator(3))


@pytest.mark.parametrize(
    ("code", "kind", "vectors", "order", "scope"),
    [
        (hamming_generator(3), "classical", _HAMMING_WORDS[_HAMMING_WORDS.sum(axis=1) == 3][:2], 8, "uncertified"),
        (CODE_422, "css", [[1, 1, 1, 1, 0, 0, 0, 0]], 48, "uncertified"),
        (CODE_422, "css", [[0] * 8], 144, "full-code-group"),
        # Rows outside the rowspace are supplied structure.
        (
            CODE_422,
            "css",
            [[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0, 0, 0]],
            4,
            "uncertified",
        ),
        (
            hamming_generator(3),
            "classical",
            np.vstack([hamming_generator(3), [[1, 1, 0, 0, 0, 0, 0]]]),
            2,
            "uncertified",
        ),
    ],
    ids=["hamming-two-weight-3-words", "422-xxxx", "422-zero", "422-non-codeword", "hamming-non-codeword"],
)
@pytest.mark.parametrize("backend", ["traces", "nauty"])
def test_supplied_rows_give_the_desauto_group_on_the_graph_lanes(code, kind, vectors, order, scope, backend):
    """Aut(C) ∩ Stab(D) for any D: D takes its own colour beside spanning codewords of the code."""
    results = {
        name: find_code_automorphisms(code, kind=kind, backend=name, vectors=vectors, threads=1)
        for name in ("desauto", backend)
    }
    groups = []
    for result in results.values():
        assert result["automorphisms"]["order_int"] == order
        assert result["automorphisms"]["group_scope"] == scope
        assert result["automorphisms"]["certificate"]["backend_exact_for_supplied_structure"] is True
        generators = result["automorphisms"]["generators"]
        groups.append(permutation_group_elements(generators, len(generators[0])))
    assert groups[0] == groups[1]
    spans = [result["automorphisms"]["certificate"]["invariant_rows_span_input_rank"] for result in results.values()]
    assert spans[0] == spans[1]


def test_nonspanning_rows_above_the_exhaustive_rank_name_desauto():
    code = corpus("codetables_qecc/n97k5")
    with pytest.raises(ValueError, match='use backend="desauto"'):
        find_code_automorphisms(code, kind="qpcm", backend="traces", vectors=np.asarray(code["s"])[:1], threads=1)


@pytest.mark.parametrize(("tb", "source"), [(1, "array"), (2, "store"), (3, "store"), (3, "array")])
def test_no_search_graph_rejects_empty_support_without_substitution(tb, source, monkeypatch, tmp_path, no_discovery):
    checks = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    matrix = np.hstack([checks, np.zeros_like(checks), checks][:tb])
    feed = np.zeros((0, matrix.shape[1]), dtype=np.int8)
    monkeypatch.setattr(graph_finder, "run_tanner_graph_search", _forbid)
    if source == "store":
        store = tmp_path / "empty.cw.npz"
        codeword_store.save_low_weight_codewords(store, feed, payload={"tb": tb}, storage="packed")
        options = {"store_in": store}
    else:
        options = {"vectors": feed}
    with pytest.raises(ValueError, match="at least one"):
        graph_finder._find_graph_automorphisms_impl(
            matrix, low_weight_method="none", tb=tb, threads=1, tmp_dir=str(tmp_path), **options
        )


@pytest.mark.parametrize("tb", [1, 2, 3])
def test_no_search_desauto_rejects_empty_feed_in_every_layout(tb, tmp_path, no_discovery):
    checks = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    matrix = np.hstack([checks, np.zeros_like(checks), checks][:tb])
    with pytest.raises(ValueError, match="at least one row for a nonzero code"):
        af.find_automorphisms(
            matrix,
            vectors=np.zeros((0, matrix.shape[1]), dtype=np.int8),
            low_weight_method="none",
            tb=tb,
            threads=1,
            tmp_dir=str(tmp_path),
        )


def test_zero_code_allows_empty_graph_support(tmp_path, no_discovery):
    result = graph_finder.find_graph_automorphisms(
        np.zeros((1, 3), dtype=np.int8),
        vectors=np.zeros((0, 3), dtype=np.int8),
        low_weight_method="none",
        threads=1,
        tmp_dir=str(tmp_path),
    )
    assert result["order"] == "6"
    assert result["complete_code_automorphism_result"]


def test_graph_does_not_add_same_weight_defining_or_stored_rows(tmp_path, no_discovery):
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    feed = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int8)
    store = tmp_path / "rows.cw.npz"
    codeword_store.save_low_weight_codewords(store, matrix[:1], storage="packed")
    result = graph_finder.find_graph_automorphisms(
        matrix,
        vectors=feed,
        low_weight_method="none",
        store_out=store,
        threads=1,
        tmp_dir=str(tmp_path),
        engine_options={"store_append": True},
    )
    assert result["order"] == "2"
    returned = permutation_group_elements([g[:3] for g in result["generators"]], 3)
    assert (1, 0, 2) in returned
    assert (2, 1, 0) not in returned
    _, stored = codeword_store.load_low_weight_codewords(store)
    assert {tuple(r) for r in stored} == {(1, 1, 0), (1, 0, 1), (0, 1, 1)}


def test_store_only_no_search_does_not_add_matrix_rows(tmp_path, no_discovery):
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    feed = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int8)
    store = tmp_path / "rows.cw.npz"
    codeword_store.save_low_weight_codewords(store, feed, storage="packed")
    result = af.find_automorphisms(matrix, low_weight_method="none", store_in=store, threads=1, tmp_dir=str(tmp_path))
    assert int(result["order"]) == 2
    assert (1, 0, 2) in permutation_group_elements(result["generators"], 3)


def test_check_nodes_prevent_full_code_claim(tmp_path, no_discovery):
    matrix = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=np.int8)
    words = np.array(list(itertools.product((0, 1), repeat=3)), dtype=np.int8) @ matrix % 2
    result = graph_finder.find_graph_automorphisms(
        matrix,
        vectors=words,
        low_weight_method="none",
        threads=1,
        tmp_dir=str(tmp_path),
        engine_options={"include_check_nodes": True},
    )
    assert result["order"] == "6"
    assert not result["complete_code_automorphism_result"]  # Aut(C) is S4, order 24.


def test_qpcm_no_search_timeout_cannot_restart_generation(monkeypatch, tmp_path, clock):
    calls = []

    def failed(_matrix, **kwargs):
        calls.append(kwargs)
        raise RuntimeError('desauto failed; stdout=\'{"return_code":124,"message":"desauto failed"}\'')

    monkeypatch.setattr(pauli_tableau, "_find_automorphisms_impl", failed)
    with pytest.raises(RuntimeError, match="desauto failed"):
        run_qpcm_automorphism_native(
            np.array([[1, 0, 0, 1]], dtype=np.int8),
            low_weight_method="none",
            timeout_sec=1,
            tmp_dir=str(tmp_path),
        )
    assert len(calls) == 1
    assert calls[0]["low_weight_method"] == "none"


def test_qpcm_zero_store_names_the_code_predicate_group(tmp_path, no_discovery):
    """A zero store leaves the code predicate alone: the order is the code's, but zero rows span nothing.

    The full-code certificate needs a spanning invariant set, so the proof has its own scope, `code-predicate-group`.
    """
    matrix = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    store = tmp_path / "zero.cw.npz"
    codeword_store.save_low_weight_codewords(
        store, np.zeros((1, 6), dtype=np.int8), payload={"tb": 3}, storage="packed"
    )
    _, order, payload = run_qpcm_automorphism_native(
        matrix,
        low_weight_method="none",
        store_in=store,
        threads=1,
        tmp_dir=str(tmp_path),
    )
    assert order == 12
    assert payload["complete_code_automorphism_result"] is False
    certificate = _normalize_automorphisms(payload)["certificate"]
    assert certificate["scope"] == "code-predicate-group" and certificate["full_code_automorphism_certified"] is False
    assert certificate["invariant_rows_span_input_rank"] is False


def test_two_block_rows_are_not_completed(tmp_path, no_discovery):
    matrix = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    payload = af.find_automorphisms(matrix, tb=2, low_weight_method="none", threads=1, tmp_dir=str(tmp_path))
    assert payload["low_weight_used"] is False
    assert payload["rows_v"] == len(matrix) + matrix.shape[1] // 2
    assert not payload["complete_code_automorphism_result"]


@pytest.mark.parametrize("backend", ["desauto", "graph"])
def test_qpcm_no_search_preserves_tripled_action(backend, tmp_path, no_discovery):
    matrix = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    if backend == "desauto":
        gens, order, payload = run_qpcm_automorphism_native(
            matrix, low_weight_method="none", threads=1, tmp_dir=str(tmp_path)
        )
    else:
        gens, order, payload = run_qpcm_automorphism_graph_native(
            matrix, low_weight_method="none", threads=1, tmp_dir=str(tmp_path)
        )
    assert order == 4
    assert all(len(g) == 6 for g in gens)


def test_no_search_is_not_a_codeword_generator(tmp_path):
    with pytest.raises(ValueError, match="not a codeword generator"):
        af.find_low_weight_codewords(np.eye(3, dtype=np.int8), low_weight_method="none", tmp_dir=str(tmp_path))


@pytest.mark.parametrize("kind", ["classical", "qpcm"])
def test_no_search_desauto_timeout_reports_at_most_the_seed_group(kind, tmp_path):
    # Above rank 28 on the code and its dual the request runs Desauto with no invariant rows.
    if kind == "classical":
        code = corpus("qgpu/n88_k8_d10")["hx"]
        cols = code.shape[1]
    else:
        stabilizers = corpus("codetables/n40k2")["s"].astype(np.int64)
        code, cols = {"stabilizers": stabilizers}, stabilizers.shape[1]
    zero = np.zeros((1, cols), dtype=np.int8)
    result = find_code_automorphisms(code, kind=kind, vectors=zero, timeout_sec=1.0, threads=1, tmp_dir=str(tmp_path))
    # Every helper file is removed after a timeout, once the deferred cleanup has run.
    deferred_cleanup.drain()
    assert sorted(path.name for path in tmp_path.iterdir()) == []
    assert result["status"] == "timeout"
    # The call returns the defining-row group it computed up front, as a subgroup, or no group.
    if result["automorphisms"]["order"] is None:
        assert result["automorphisms"]["group_scope"] is None
    else:
        assert result["automorphisms"]["group_scope"] == "uncertified"
        assert result["raw"]["order_basis"] == "timeout-defining-rows"
    assert result["automorphisms"]["certificate"]["full_code_automorphism_certified"] is False


_SEARCH_BUDGETS = [
    {"trials": 5},
    {"max_vectors": 5},
    {"stab_trials": 5},
    {"stab_target": 1},
    {"max_exhaustive_rows": 4},
    {"low_weight_timeout_sec": 1.0},
    {"low_weight_params": {"p1": 1}},
]


@pytest.mark.parametrize(
    ("budget", "kind", "rows"),
    [
        (budget, ("classical", "css")[i % 2], ("none", "vectors")[(i // 2) % 2])
        for i, budget in enumerate(_SEARCH_BUDGETS)
    ],
    ids=lambda item: next(iter(item)) if isinstance(item, dict) else None,
)
def test_facade_no_search_rejects_search_budgets(budget, kind, rows):
    code = _HAMMING_H if kind == "classical" else CODE_422
    supplied = {"low_weight_method": "none"} if rows == "none" else {"vectors": _HAMMING_ROWSPACE}
    if rows == "vectors" and kind == "css":
        supplied = {"vectors": _rowspace(_422_STABILIZERS)}
    with pytest.raises(ValueError, match="low_weight_method='none'"):
        find_code_automorphisms(code, kind=kind, threads=1, **supplied, **budget)


@pytest.mark.parametrize(
    ("budget", "engine"),
    [
        (budget, ("find_automorphisms", "find_graph_automorphisms")[i % 2])
        for i, budget in enumerate(_SEARCH_BUDGETS[:6])
    ],
    ids=lambda item: next(iter(item)) if isinstance(item, dict) else None,
)
def test_engines_no_search_reject_search_budgets(budget, engine):
    from autkit._finder.graph import find_graph_automorphisms
    from autkit.automorphism.automorphism_finder import find_automorphisms

    fn = {
        "find_automorphisms": find_automorphisms,
        "find_graph_automorphisms": find_graph_automorphisms,
    }[engine]
    with pytest.raises(ValueError, match="low_weight_method='none' or supplied rows"):
        fn(_HAMMING_H, low_weight_method="none", threads=1, **budget)


def test_gates_and_cli_no_search_reject_search_budgets():
    from autkit import find_code_gates
    from autkit.console.automorphisms import main

    with pytest.raises(ValueError, match="low_weight_method='none' or supplied rows"):
        find_code_gates(CODE_422, families="fold", low_weight_method="none", trials=5, threads=1)
    with pytest.raises(ValueError, match="low_weight_method='none' or supplied rows"):
        main(
            [
                "--code",
                str(REPO_CODES / "qgpu/n24_k8_d3"),
                "--low-weight-method",
                "none",
                "--trials",
                "5",
                "--threads",
                "1",
            ]
        )


@pytest.mark.parametrize(
    "code,kwargs",
    [
        # Traces on the defining rows of a 1x3 zero matrix proves only a subgroup.
        (np.zeros((1, 3), dtype=np.int8), {"backend": "traces", "low_weight_method": "none", "max_generators": 1}),
        (_HAMMING_H, {"low_weight_method": "none"}),
        (CODE_422, {"kind": "css", "low_weight_method": "none"}),
    ],
)
def test_exact_withholds_unproven_groups(code, kwargs):
    kwargs = {"kind": "classical", **kwargs}
    loose = find_code_automorphisms(code, threads=1, **kwargs)
    assert loose["automorphisms"]["group_scope"] == "uncertified"
    strict = find_code_automorphisms(code, exact=True, threads=1, **kwargs)
    block = strict["automorphisms"]
    assert block["order"] is None
    assert block["generators"] == []
    assert block["generator_count"] == 0
    assert block["group_scope"] is None
    assert block["exact_withheld_order"] == loose["automorphisms"]["order"]


def _order_fields(value, path=()):
    """The paths of every field in a nested raw payload that states an order (a number under an `order` key)."""
    if isinstance(value, dict):
        for key, item in value.items():
            number = (isinstance(item, int) and not isinstance(item, bool)) or (
                isinstance(item, str) and item.isdigit()
            )
            if "order" in str(key) and number:
                yield (*path, key)
            yield from _order_fields(item, (*path, key))


@pytest.mark.parametrize("backend", ["traces", "nauty"])
def test_exact_withholds_the_graph_lane_orders_from_raw(backend):
    """A withheld group leaves no order in raw, including the graph order and its validation blocks."""
    kwargs = {"kind": "css", "backend": backend, "low_weight_method": "none", "threads": 1}
    loose = find_code_automorphisms(CODE_422, **kwargs)
    assert loose["automorphisms"]["group_scope"] == "uncertified"
    assert list(_order_fields(loose["raw"]))  # the loose result states them
    strict = find_code_automorphisms(CODE_422, exact=True, **kwargs)
    assert strict["automorphisms"]["order"] is None
    assert list(_order_fields(strict["raw"])) == []


def test_exact_keeps_certified_full_group():
    result = find_code_automorphisms(_HAMMING_H, kind="classical", vectors=_HAMMING_ROWSPACE, exact=True, threads=1)
    assert result["automorphisms"]["order"] == "168"
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize("max_generators", [-1, 1, 0])
def test_traces_generator_cap_minus_one_is_unlimited(max_generators):
    result = find_code_automorphisms(
        _HAMMING_H, kind="classical", backend="traces", max_generators=max_generators, threads=1
    )
    assert result["automorphisms"]["order"] == "168"
    returned = len(result["automorphisms"]["generators"])
    # A generating set of the order-168 group needs at least two generators.
    assert returned >= 2 if max_generators == -1 else returned == max_generators


def test_traces_generator_cap_rejects_other_negatives():
    # Only -1 means unlimited.
    with pytest.raises(ValueError, match="-1 \\(unlimited\\)"):
        find_code_automorphisms(_HAMMING_H, kind="classical", backend="traces", max_generators=-2, threads=1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cols", [4, 6])
def test_empty_feed_lifts_by_column_layout(backend, cols):
    zero_code = {"stabilizers": np.zeros((1, 4), dtype=np.int8)}
    result = find_code_automorphisms(
        zero_code, kind="qpcm", backend=backend, vectors=np.zeros((0, cols), dtype=np.int8), threads=1
    )
    assert result["automorphisms"]["order"] == "72"
    assert result["automorphisms"]["group_scope"] == "full-code-group"


_PAIR_STABILIZERS = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0]], dtype=np.int8)


@pytest.mark.parametrize("layout", ["symplectic", "tripled"])
def test_store_evidence_survives_lifting_and_is_reverified(layout, tmp_path, monkeypatch):
    rows = _PAIR_STABILIZERS
    tb = 2
    if layout == "tripled":
        rows, tb = np.asarray(pauli_tableau.aut_encode_qpcm(rows), dtype=np.int8), 3
    evidence = {
        "tb": tb,
        "completion_exact": True,
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_rows_span_input_rank": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
    }
    store = tmp_path / "rows.cw.npz"
    codeword_store.save_low_weight_codewords(store, rows, payload=evidence, metadata={"tb": tb})
    loads = []
    real_load = codeword_store.load_low_weight_codewords
    monkeypatch.setattr(pauli_tableau, "load_low_weight_codewords", lambda path: loads.append(path) or real_load(path))
    monkeypatch.setattr(codeword_store, "load_low_weight_codewords", lambda path: loads.append(path) or real_load(path))
    result = find_code_automorphisms(
        {"stabilizers": _PAIR_STABILIZERS}, kind="qpcm", store_in=store, exact=True, threads=1
    )
    assert result["automorphisms"]["order"] == "128"
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert len(loads) == 1  # the store is read once


def test_store_evidence_is_not_trusted_without_reverification(tmp_path):
    # Claimed-complete evidence over rows that are not complete classes is rejected.
    rows = _PAIR_STABILIZERS[:1]
    evidence = {
        "tb": 2,
        "completion_exact": True,
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_rows_span_input_rank": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
    }
    store = tmp_path / "rows.cw.npz"
    codeword_store.save_low_weight_codewords(store, rows, payload=evidence, metadata={"tb": 2})
    result = find_code_automorphisms({"stabilizers": _PAIR_STABILIZERS}, kind="qpcm", store_in=store, threads=1)
    assert result["automorphisms"]["group_scope"] == "uncertified"


@pytest.mark.parametrize("kind,backend", [("classical", "desauto"), ("classical", "traces")])
def test_shortened_generator_lists_are_marked_truncated(kind, backend):
    result = find_code_automorphisms(_HAMMING_H, kind=kind, backend=backend, max_generators=1, threads=1)
    assert result["automorphisms"]["order"] == "168"
    raw = result["raw"]  # its generators are `automorphisms["generators"]`
    blocks = [(raw, result["automorphisms"]["generators"])]
    shortened = [(block, gens) for block, gens in blocks if block.get("generators_found", 0) > len(gens)]
    assert shortened
    for block, gens in shortened:
        assert block["generators_truncated"] is True
        assert block["generator_count"] == len(gens) == 1


def _rm1(m: int) -> np.ndarray:
    points = np.asarray(list(itertools.product([0, 1], repeat=m)), dtype=np.int8).T
    return np.vstack([np.ones((1, 2**m), dtype=np.int8), points])


@pytest.mark.parametrize(
    ("code", "kind", "cols", "order", "fed"),
    [
        (hamming_parity(4), "classical", 15, 20160, "code"),  # simplex [15,4]
        (np.asarray(gf2_kernel_basis(hamming_parity(4), width=15)), "classical", 15, 20160, "dual"),  # Hamming [15,11]
        (_rm1(5), "classical", 32, 319979520, "code"),
        (steane(), "css", 14, 1008, "code"),
        (CODE_422, "css", 8, 144, "code"),
    ],
)
def test_zero_vector_request_feeds_the_smaller_complete_rowspace(code, kind, cols, order, fed, tmp_path):
    zero = np.zeros((1, cols), dtype=np.int8)
    result = find_code_automorphisms(code, kind=kind, vectors=zero, timeout_sec=30, threads=1, tmp_dir=str(tmp_path))
    assert result["automorphisms"]["order_int"] == order
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["raw"]["zero_feed_expansion"]["code"] == fed


@pytest.mark.parametrize("kind", ["classical", "qpcm"])
def test_zero_vector_request_up_to_rank_28_runs_the_certified_enumeration(kind):
    if kind == "classical":
        code = corpus("qgpu/n56_k8_d7")["hx"]
        cols = code.shape[1]
    else:
        stabilizers = corpus("codetables/n40k20")["s"].astype(np.int64)
        code, cols = {"stabilizers": stabilizers}, stabilizers.shape[1]
    result = find_code_automorphisms(code, kind=kind, vectors=np.zeros((1, cols), dtype=np.int8), threads=1)
    assert result["raw"]["zero_feed_expansion"]["route"] == "exhaustive-enumeration"
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert (
        result["automorphisms"]["order"]
        == find_code_automorphisms(code, kind=kind, threads=1)["automorphisms"]["order"]
    )


@pytest.mark.parametrize("rows", [[[1, 0, 0]], [[1, 1, 0]], [[1, 0, 0, 0], [0, 1, 1, 0]]])
def test_zero_code_with_supplied_rows_is_their_stabilizer_on_every_backend(rows: list[list[int]]) -> None:
    """Aut({0}) meets Stab(D) in Stab(D); no spanning classes are needed and every backend returns it."""
    supplied = np.asarray(rows, dtype=np.int8)
    width = supplied.shape[1]
    wanted = {tuple(row) for row in supplied}
    expected = sum(
        {tuple(row[list(perm)]) for row in supplied} == wanted for perm in itertools.permutations(range(width))
    )
    for backend in ("desauto", "traces", "nauty"):
        result = find_code_automorphisms(
            np.zeros((1, width), dtype=np.int8), kind="classical", vectors=supplied, backend=backend, threads=1
        )
        assert result["status"] == "ok"
        assert int(result["automorphisms"]["order"]) == expected
        assert result["automorphisms"]["group_scope"] == "uncertified"


@pytest.mark.parametrize(
    ("code", "options", "scope"),
    [
        (
            dict(zip(("hx", "hz"), steane(), strict=True)),
            {"kind": "css", "search_encoding": "two_block"},
            "complete-two-block-group",
        ),
        (
            np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8),
            {"kind": "classical", "vectors": [[1, 1, 0]]},
            "stabilizer-of-supplied-invariant-rows",
        ),
        (
            dict(zip(("hx", "hz"), steane(), strict=True)),
            {"kind": "css", "low_weight_method": "none"},
            "stabilizer-of-supplied-invariant-rows",
        ),
        (
            {"stabilizers": np.zeros((1, 6), dtype=np.int8)},
            {"kind": "qpcm", "vectors": [[1, 0, 0, 0, 0, 0]]},
            "stabilizer-of-supplied-invariant-rows",
        ),
        (
            np.array([[1, 1, 1, 1]], dtype=np.int8),
            {"kind": "classical", "max_generators": 1},
            "validated-subgroup-of-code-automorphisms",
        ),
    ],
    ids=["two-block", "supplied-rows", "tripled-defining-rows", "tripled-zero-code", "truncated-generators"],
)
def test_one_group_has_one_certificate_scope_on_every_backend(code, options, scope) -> None:
    """The public scope names the group; missing evidence is not reported as a contradiction."""
    for backend in ("desauto", "traces", "nauty"):
        certificate = find_code_automorphisms(code, backend=backend, threads=1, **options)["automorphisms"][
            "certificate"
        ]
        assert certificate["scope"] == scope
        assert "contradicts" not in str(certificate["reason_not_complete"])


def test_supplied_rows_and_support_rows_report_their_own_span() -> None:
    """Supplied rows D that do not span keep their own span field; the support fields describe the classes S."""
    code = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    raw = find_code_automorphisms(code, kind="classical", vectors=[[1, 1, 0]], backend="traces", threads=1)["raw"]
    assert raw["graph_supplied_rows_span_input_rank"] is False
    assert raw["graph_support_generated_rank"] == raw["graph_support_original_rank"] == 2
    assert raw["graph_support_generated_spans_input_rank"] is True
    desauto = find_code_automorphisms(code, kind="classical", vectors=[[1, 1, 0]], backend="desauto", threads=1)
    traces = find_code_automorphisms(code, kind="classical", vectors=[[1, 1, 0]], backend="traces", threads=1)
    spans = {r["automorphisms"]["certificate"]["invariant_rows_span_input_rank"] for r in (desauto, traces)}
    assert spans == {False}


def test_a_foreign_store_row_is_named_the_same_way_on_every_backend(tmp_path) -> None:
    """A store row outside the code is reported with the store and its count, with or without store validation."""
    store = tmp_path / "foreign.cw.npz"
    codeword_store.save_low_weight_codewords(store, np.array([[1, 0, 0], [1, 1, 0]], dtype=np.int8))
    code = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    for backend in ("desauto", "traces", "nauty"):
        with pytest.raises(ValueError, match=r"codeword store .* has 1 row\(s\) outside the code's GF\(2\) rowspace"):
            find_code_automorphisms(
                code,
                kind="classical",
                backend=backend,
                store_in=str(store),
                engine_options={"store_validate": False},
                threads=1,
            )


def test_check_nodes_beside_nonspanning_rows_name_desauto() -> None:
    """The graph lanes refuse check nodes for rows that do not span the code, and name the backend that takes them."""
    with pytest.raises(ValueError, match='spanning the code; use backend="desauto"'):
        graph_finder.find_graph_automorphisms(
            np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8),
            vectors=np.array([[1, 1, 0]], dtype=np.int8),
            low_weight_method="none",
            engine_options={"include_check_nodes": True},
        )
