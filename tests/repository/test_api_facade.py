"""The ``autkit.api`` facade: input rejection before work, facade-vs-engine parity, fail-closed orders/proofs."""

from __future__ import annotations

import json
import math
from itertools import permutations

import numpy as np
import pytest
from _code_fixtures import CODE_422, CODE_422_TEXT, SURFACE_13_TEXT, _row_set, _rowspace, corpus, steane

import autkit
import autkit.automorphism.automorphism_finder as af
from autkit import _code_spec, api
from autkit._finder import graph as graph_finder
from autkit.api import find_code_automorphisms, find_code_gates
from autkit.automorphism import generation_pipeline, native_runtime, result_normalization
from autkit.automorphism._value_contract import normalize_json_value
from autkit.bindings import _transport
from autkit.logical import automorphisms as logical_automorphisms
from autkit.logical import gates as logical_gates
from autkit.quantum import css_code as cc
from autkit.quantum import css_logical, pauli_tableau
from autkit.quantum.css_code import css_symplectic_rows
from autkit.quantum.fold_transversal import fold_transversal_candidates_from_symplectic
from autkit.runtime import deadline

SEED = 7
THREADS = 1

# Classical parity fixture: the Hamming(7,4) parity-check matrix, |Aut| = 168.
HAMMING_7_4 = steane()[0]


def _css(code=CODE_422_TEXT):
    SX, LX, SZ, LZ = cc.resolve_css_code_inputs(**code)
    s_symp, l_symp = css_symplectic_rows(SX, LX, SZ, LZ)
    return SX, LX, SZ, LZ, s_symp, l_symp


class _Recorder:
    def __init__(self, ret):
        self.calls, self._ret = 0, ret

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self._ret


@pytest.fixture(scope="module")
def aut_422():
    return find_code_automorphisms(CODE_422, kind="css", seed=SEED, threads=THREADS)


def _assert_result_contract(result):
    assert result["status"] in {"ok", "partial", "timeout", "failed", "not-applicable"}
    certificate = result["automorphisms"]["certificate"]
    assert {"full_code_automorphism_certified", "scope", "reason_not_complete", "order_scope"} <= set(certificate)


_A = find_code_automorphisms
_G = find_code_gates

# (callable, code, kwargs, exception, match): every bad input is refused before any engine work.
# fmt: off
INPUT_REJECTIONS = [
    (_A, HAMMING_7_4, {"kind": "classical", "completion_mode": "sometimes"}, ValueError, "unknown completion_mode"),
    (_A, HAMMING_7_4, {"kind": "classical", "diagnostics": "verbose"}, ValueError, "unknown diagnostics"),
    (_A, HAMMING_7_4, {"kind": "classical", "backend": "traces", "completion_mode": "off"}, ValueError, "completion_mode not supported"),
    (_A, HAMMING_7_4, {"kind": "classical", "backend": "traces", "diagnostics": "minimal"}, ValueError, "diagnostics not supported"),
    (_A, CODE_422, {"kind": "css", "max_generators": 32}, ValueError, "not supported"),
    (_A, CODE_422, {"kind": "css", "low_weight_class_count": -1}, ValueError, "non-negative"),
    (_A, CODE_422, {"kind": "css", "low_weight_method": "random-ge", "engine_options": {"low_weight_method": "x"}}, ValueError, "facade options"),
    # A facade option left unset is still a second spelling.
    (_A, CODE_422, {"kind": "css", "engine_options": {"low_weight_timeout_sec": 1.0}}, ValueError, "facade options"),
    (_A, HAMMING_7_4, {"kind": "classical", "backend": "nauty", "completion_mode": "off"}, ValueError, "completion_mode not supported"),
    (_A, CODE_422, {"kind": "css", "engine_options": {"totally_unknown": 1}}, ValueError, "not supported by"),
    (_A, HAMMING_7_4, {"kind": "bogus"}, ValueError, "unknown kind"),
    (_A, HAMMING_7_4, {"kind": "graph"}, ValueError, "kind='graph'|unknown kind"),
    (_A, CODE_422, {"kind": "css", "backend": "nope"}, ValueError, "not available for kind='css'"),
    (_A, CODE_422, {"kind": "qpcm", "backend": "incidence"}, ValueError, "not available for kind='qpcm'"),
    (_A, CODE_422, {"kind": "css", "method": "auto"}, TypeError, "method"),
    (_A, np.zeros((2, 5), dtype=np.int8), {"kind": "qpcm"}, ValueError, "even number of columns"),
    (_A, np.zeros((2, 8), dtype=np.int8), {}, ValueError, "kind='auto'.*ambiguous.*explicit kind"),
    (_G, "1 0 1 0\n0 1 0 1\n", {}, ValueError, "kind='auto'.*ambiguous.*explicit kind"),
    (_A, CODE_422, {"kind": "embedded", "backend": "desauto", "max_generators": 3}, ValueError, "not supported for kind/backend 'embedded'"),
    (_A, CODE_422, {"kind": "embedded", "backend": "desauto", "store_out": "x.cw.npz"}, ValueError, "not supported on the embedded lane"),
    (_A, CODE_422, {"kind": "embedded", "backend": "desauto", "engine_options": {"bogus": 1}}, ValueError, "not supported by find_embedded_automorphisms"),
    (_A, CODE_422, {"kind": "css", "embedding": "all_weight_2"}, ValueError, "only used by kind='embedded'"),
    (_A, np.eye(2, dtype=np.int8), {"kind": "classical", "vectors": np.zeros((0, 2), dtype=np.int8)}, ValueError, "at least one row"),
    (_G, CODE_422, {"families": "bogus"}, ValueError, "unknown families entry"),
    (_G, CODE_422, {"families": "diagonal", "low_weight_method": "definitely-invalid"}, ValueError, "unknown low_weight_method"),
    (_G, CODE_422, {"families": "diagonal", "low_weight_params": {"p1": 2}}, ValueError, "not supported"),
    (_G, CODE_422, {"families": "two-block-cx", "engine_options": {"totally_unknown": 1}}, ValueError, "shared QPCM"),
    (_G, CODE_422, {"families": "fold", "low_weight_method": "stern", "low_weight_params": {"bogusKey": 1}}, ValueError, "bogusKey"),
]
# fmt: on


def test_long_inline_matrix_text_is_a_matrix_not_a_path():
    text = "\n".join("".join(map(str, row)) for row in np.eye(40, dtype=np.int8)[:10])
    assert len(text) > 255  # longer than a file name may be
    assert find_code_automorphisms(text, kind="classical", threads=1)["status"] == "ok"


@pytest.mark.parametrize(("func", "code", "kwargs", "exc", "match"), INPUT_REJECTIONS)
def test_bad_inputs_are_rejected_before_engine_work(monkeypatch, tmp_path, func, code, kwargs, exc, match):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("rejected inputs must not reach a search")

    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", forbidden)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(exc, match=match):
        func(code, threads=THREADS, **kwargs)
    assert not any(tmp_path.iterdir())


def test_extract_order_fails_closed_on_multi_backend_disagreement(monkeypatch):
    block = result_normalization._normalize_automorphisms(
        {"orders": {"nauty-traces": "168", "desauto": "168"}, "validated_result": True}
    )
    assert (block["order"], block["orders_consistent"]) == ("168", True)

    # Disagreeing backends are incomparable evidence. No backend order may be
    # promoted into the canonical field.
    disagree = {
        "status": "ok",
        "orders": {"a": "24", "b": "168"},
        "a": {"order": "24", "scope": "validated-subgroup-a"},
        "b": {"order": "168", "desauto_result_scope": "validated-subgroup-b"},
    }
    assert result_normalization._extract_order(disagree) is None
    disagree_block = result_normalization._normalize_automorphisms(disagree)
    assert (disagree_block["order"], disagree_block["order_int"], disagree_block["orders_consistent"]) == (
        None,
        None,
        False,
    )
    assert disagree_block["order_scopes"] == {"a": "validated-subgroup-a", "b": "validated-subgroup-b"}

    # A conflicting top-level order is contradictory evidence too.
    assert result_normalization._extract_order({"order": "5", "orders": {"x": "9"}}) is None
    assert result_normalization._extract_order({"order": "5", "orders_match": False}) is None
    nested = {"order": "24", "orders_match": False, "constrained": {"order": "24"}, "intersection": {"order": "168"}}
    assert result_normalization._normalize_automorphisms(nested)["order"] is None

    monkeypatch.setattr(graph_finder, "find_graph_automorphisms", _Recorder(disagree))
    result = find_code_automorphisms(HAMMING_7_4, kind="classical", backend="traces")
    assert result["status"] == "partial"
    assert result["automorphisms"]["order"] is None
    assert result["automorphisms"]["certificate"]["full_code_automorphism_certified"] is False
    assert "backend orders disagree" in result["automorphisms"]["certificate"]["reason_not_complete"]


@pytest.mark.parametrize("exact_stage_helper", [False, True])
@pytest.mark.parametrize("row_source", ["basis", "complete", "zero"])
def test_supplied_rows_preserve_their_group_without_search(monkeypatch, tmp_path, exact_stage_helper, row_source):
    # A basis has a smaller stabilizer than this even-parity rowspace. Its
    # RREF has a different stabilizer, so order agreement alone is insufficient.
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    words = _rowspace(matrix)
    # A complete rowspace, or one zero vector (Desauto's code predicate alone),
    # certifies the full code group.
    complete = row_source in {"complete", "zero"}
    vectors = {"basis": matrix, "complete": words, "zero": np.zeros((1, 3), dtype=np.int8)}[row_source]
    original_vectors = vectors.copy()

    def forbidden_search(*_args, **_kwargs):
        raise AssertionError("supplied rows must bypass low-weight search")

    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", forbidden_search)
    if exact_stage_helper:
        # Under the call deadline an exact stage above the in-process width runs as the helper.
        monkeypatch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", 0)
    result = find_code_automorphisms(
        matrix,
        kind="classical",
        vectors=vectors,
        threads=1,
        tmp_dir=str(tmp_path),
    )
    expected = {
        perm
        for perm in permutations(range(3))
        if _row_set(vectors[:, perm]) == _row_set(vectors) and _row_set(words[:, perm]) == _row_set(words)
    }
    group = result["automorphisms"]
    assert group["order_int"] == len(expected) == (2 if row_source == "basis" else 6)
    assert all(tuple(perm) in expected for perm in group["generators"])
    assert group["certificate"]["full_code_automorphism_certified"] is complete
    assert result["raw"]["low_weight_used"] is False
    assert result["raw"]["rows_v"] == len(vectors)
    assert result["raw"]["method"] == "external-vectors+desauto"
    assert "low_weight_budget" not in result["raw"]
    np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 1, 1]])
    np.testing.assert_array_equal(vectors, original_vectors)


@pytest.mark.parametrize("source", ["vectors", "store_in", "css-vectors"])
def test_supplied_rows_backend_abort_does_not_start_search(monkeypatch, tmp_path, source):
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    code = matrix
    kind = "classical"
    if source == "vectors":
        kwargs = {"vectors": matrix}
    elif source == "store_in":
        from autkit.advanced import save_low_weight_codewords

        path = tmp_path / "rows.cw.npz"
        save_low_weight_codewords(path, matrix)
        kwargs = {"store_in": path}
    else:
        code = CODE_422
        kind = "css"
        kwargs = {"vectors": np.array([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)}

    def forbidden_search(*_args, **_kwargs):
        raise AssertionError("backend failure must not start an unrequested search")

    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", forbidden_search)
    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", lambda *_args, **_kwargs: ("/bin/true", "mock"))
    failure = {"status": "error", "return_code": 134, "message": "desauto failed", "effective_threads": 1}
    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", lambda *_args, **_kwargs: failure)
    with pytest.raises(RuntimeError, match="desauto failed"):
        find_code_automorphisms(code, kind=kind, threads=1, tmp_dir=str(tmp_path), timeout_sec=None, **kwargs)


def test_search_cutoff_feed_is_ok_but_never_certified(monkeypatch):
    cutoff = {"status": "ok", "low_weight_timeout_status": "search-cutoff", "result_truncated": True, "rows_v": 3}
    payload = {
        "status": "ok",
        "order": "2",
        "generators": [[1, 0, 2, 3, 4, 5, 6]],
        "generator_count": 1,
        "exact_backend": True,
        "validated_result": True,
        "complete_code_automorphism_result": False,
        "result_truncated": True,
        "precomputed_low_weight": {**cutoff, "low_weight_stop_reason": "timeout"},
    }
    monkeypatch.setattr(af, "find_automorphisms", _Recorder(payload))
    result = find_code_automorphisms(HAMMING_7_4, kind="classical")
    assert result["status"] == "ok"
    assert result["automorphisms"]["order"] == "2"
    assert result["automorphisms"]["generators"] == payload["generators"]
    certificate = result["automorphisms"]["certificate"]
    assert certificate["full_code_automorphism_certified"] is False
    assert certificate["reason_not_complete"]


# Parity tests (facade == direct engine call)
def _engine_automorphisms(case: str, code):
    """Run the engine that the facade lane wraps, with the same seed and threads."""
    if case == "classical":
        return af.find_automorphisms(np.asarray(_css(_PARITY_CODES[code])[0]), seed=SEED, threads=THREADS)
    if case in {"css", "css-traces", "css-nauty"}:
        s_symp = _css(_PARITY_CODES[code])[4]
        if case != "css":
            perms, order, payload = pauli_tableau.run_qpcm_automorphism_graph_native(
                s_symp, nauty_mode="traces" if case == "css-traces" else "dense", seed=SEED, threads=THREADS
            )
        else:
            perms, order, payload = pauli_tableau.run_qpcm_automorphism_native(s_symp, seed=SEED, threads=THREADS)
        return {"order": order, "perms": perms, "method": payload.get("method")}
    mode = "dense" if case == "graph-nauty" else "traces"
    engine = graph_finder.find_graph_automorphisms(HAMMING_7_4, nauty_mode=mode, seed=SEED, threads=THREADS)
    return {**engine, "order": result_normalization._extract_order(engine)}


# (case, code, facade kwargs); every facade lane must reproduce its engine's group.
_PARITY_CODES = {"422": CODE_422_TEXT, "surface13": SURFACE_13_TEXT}
AUTOMORPHISM_PARITY = [
    ("classical", "surface13", {"kind": "classical", "backend": "desauto"}),
    ("css", "422", {"kind": "css", "backend": "desauto"}),
    ("css", "surface13", {"kind": "css", "backend": "desauto"}),
    ("css-traces", "422", {"kind": "css", "backend": "traces"}),
    ("css-nauty", "422", {"kind": "css", "backend": "nauty"}),
    ("graph", "hamming", {"kind": "classical", "backend": "traces"}),
    ("graph-nauty", "hamming", {"kind": "classical", "backend": "nauty"}),
]


@pytest.mark.parametrize(
    ("case", "code", "kwargs"), AUTOMORPHISM_PARITY, ids=[f"{case}-{code}" for case, code, _ in AUTOMORPHISM_PARITY]
)
def test_facade_matches_engine_automorphisms(case, code, kwargs):
    engine = _engine_automorphisms(case, code)
    if case == "classical":
        facade_code = np.asarray(_css(_PARITY_CODES[code])[0])
    elif code == "hamming":
        facade_code = HAMMING_7_4
    else:
        facade_code = _PARITY_CODES[code]
    result = find_code_automorphisms(facade_code, seed=SEED, threads=THREADS, **kwargs)
    assert result["automorphisms"]["order"] == str(engine["order"])
    if case == "classical":
        assert result["automorphisms"]["generators"] == list(engine["generators"])
    if case == "css":
        # Desauto is canonical for a fixed seed; Traces is checked by order only.
        assert np.array_equal(np.asarray(result["automorphisms"]["generators"]), engine["perms"])
        assert result["raw"]["method"] == engine["method"]
        assert result["resolved"]["action"] == "qpcm-local-clifford"
        assert result["resolved"]["action_degree"] == 3 * result["code"]["n"]
    if case.startswith("graph"):
        assert result["automorphisms"]["exactness"]["exact_backend"] == engine["exact_backend"]
        assert result["raw"]["method"] == engine["method"]
    if case.startswith("css") and code == "422":
        assert result["automorphisms"]["order"] == "144"


def test_strict_exact_withholds_an_unproved_subgroup():
    matrix = np.random.default_rng(3).integers(0, 2, (21, 42), dtype=np.int8)
    result = find_code_automorphisms(
        matrix, kind="classical", backend="nauty", low_weight_method="none", exact=True, threads=1
    )
    assert result["automorphisms"]["order"] is None
    assert result["automorphisms"]["generators"] == []
    assert "order" not in result["raw"] and "generators" not in result["raw"]
    assert result["automorphisms"]["certificate"]["full_code_automorphism_certified"] is False


@pytest.mark.parametrize("proof_like", ["false", "true", 1, np.bool_(True)])
def test_strict_exact_requires_a_literal_builtin_true_certificate(monkeypatch, proof_like):
    payload = {"status": "ok", "order": "2", "generators": [[1, 0]], "generator_count": 1, "validated_result": True}
    payload["complete_code_automorphism_result"] = proof_like
    monkeypatch.setattr(graph_finder, "find_graph_automorphisms", _Recorder(payload))
    result = find_code_automorphisms(
        np.array([[1, 1]], dtype=np.uint8), kind="classical", backend="traces", exact=True, threads=1
    )
    assert result["automorphisms"]["order"] is None
    assert result["automorphisms"]["generators"] == []
    assert result["automorphisms"]["generator_count"] == 0
    assert result["automorphisms"]["exact_withheld_order"] == "2"
    assert payload["order"] == "2"
    assert payload["generators"] == [[1, 0]]


def test_css_tripled_facade_accepts_unequal_check_counts():
    hx = np.asarray([[1, 1, 0]], dtype=np.int8)
    hz = np.asarray([[1, 1, 0], [0, 0, 1]], dtype=np.int8)
    spec = _code_spec._resolve_code_input((hx, hz), kind="css")
    engine = find_code_automorphisms(np.asarray(spec.s_symp), kind="qpcm", seed=SEED)
    result = find_code_automorphisms((hx, hz), kind="css", seed=SEED)
    assert result["automorphisms"]["order"] == engine["automorphisms"]["order"] == "24"
    assert result["automorphisms"]["validated"] is True


@pytest.mark.parametrize(
    ("embedding", "order", "scope"),
    [
        (None, "24", "uncertified"),
        ("two_copy_blocks", "144", "full-code-group"),
        ("all_columns", "384", "full-code-group"),
    ],
)
def test_parity_embedded(tmp_path, embedding, order, scope):
    from autkit.quantum.embedded_automorphisms import find_embedded_automorphisms

    spec = autkit.EmbeddingSpec.all_weight_2(4) if embedding is None else getattr(autkit.EmbeddingSpec, embedding)(4)
    common = {"seed": SEED, "threads": THREADS}
    engine = find_embedded_automorphisms(CODE_422, embedding=spec, **common)
    result = find_code_automorphisms(CODE_422, kind="embedded", embedding=None if embedding is None else spec, **common)
    block = result["automorphisms"]
    assert (block["order"], block["group_scope"]) == (engine.embedded_order, engine.group_scope) == (order, scope)
    assert result["artifacts_dir"] is None and "bundle" not in result["raw"]
    generators = engine.embedded_generators or engine.vertex_generators
    assert block["generators"] == [list(map(int, g)) for g in generators]
    assert result["resolved"]["action_degree"] == len(generators[0])


def test_embedded_local_clifford_option_reports_the_local_clifford_group():
    """The permutation group of the two-copy [[4,2,2]] embedding has order 144, its local-Clifford group 1152."""
    spec = autkit.EmbeddingSpec.two_copy_blocks(4)
    common = {"embedding": spec, "seed": SEED, "threads": THREADS}
    permutation = find_code_automorphisms(CODE_422, kind="embedded", **common)
    local = find_code_automorphisms(CODE_422, kind="embedded", engine_options={"local_clifford": True}, **common)
    assert (permutation["automorphisms"]["order"], permutation["resolved"]["action"]) == (
        "144",
        "embedded-code-permutation",
    )
    assert (local["automorphisms"]["order"], local["resolved"]["action"]) == ("1152", "embedded-local-clifford")
    assert local["automorphisms"]["group_scope"] == "full-code-group"
    assert local["resolved"]["action_degree"] == 3 * 12
    assert local["automorphisms"]["certificate"]["mathematical_object"] == (
        "local-Clifford automorphism group of the embedded code"
    )
    assert permutation["automorphisms"]["certificate"]["mathematical_object"] == (
        "CSS permutation automorphism group of the embedded code"
    )
    assert local["raw"]["tb"] == 3 and local["raw"]["embedded"]["degree"] == 3 * 12
    # The complete all-pairs spec is materialized for the local-Clifford group, as for a non-CSS code.
    all_pairs = find_code_automorphisms(
        CODE_422,
        kind="embedded",
        engine_options={"local_clifford": True},
        seed=SEED,
        threads=THREADS,
    )
    assert (all_pairs["status"], all_pairs["resolved"]["action"]) == ("ok", "embedded-local-clifford")
    assert all_pairs["resolved"]["action_degree"] == 3 * (4 + 6)


def test_the_default_embedding_reports_the_all_pairs_vertex_subgroup():
    result = find_code_automorphisms(CODE_422, kind="embedded", seed=SEED, threads=THREADS)
    block = result["automorphisms"]
    assert (result["resolved"]["action"], result["resolved"]["action_degree"]) == ("all-pairs-vertex-permutation", 5)
    assert block["group_scope"] == "uncertified"
    assert block["certificate"]["exact_scope"] == "all-pairs-vertex-permutation-subgroup"
    assert result["raw"]["embedded"]["degree"] == 5


def _fold_signature(payload):
    sigs = set()
    for gen in payload.get("generators", []):
        if isinstance(gen, dict) and gen.get("exact_for_code_gate_with_logical_pauli"):
            sigs.add((gen.get("fold_plane"), gen.get("fold_rule"), gen.get("candidate_ops_summary")))
    return sigs


@pytest.mark.parametrize("proof_like", ["true", 1, np.bool_(True)])
def test_fold_rows_requires_literal_built_in_proof_booleans(proof_like: object) -> None:
    candidate = {
        "fold_plane": "z",
        "fold_rule": "pair",
        "physical_ops": [["cz", 0, 1]],
        "logical_ops": [["cz", 0, 1]],
        "logical_pauli_ops": [],
        "candidate_ops_summary": "hostile-proof-payload",
    }
    exact_key, strict_key = "exact_for_code_gate_with_logical_pauli", "strict_pauli_correction_exact_for_code_gate"
    assert (
        logical_gates._fold_rows({"generators": [{**candidate, exact_key: proof_like, strict_key: True}]}, "fold") == []
    )
    rows = logical_gates._fold_rows({"generators": [{**candidate, exact_key: True, strict_key: proof_like}]}, "fold")
    assert [row["strict"] for row in rows] == [False]


def test_parity_fold():
    _SX, _LX, _SZ, _LZ, s_symp, l_symp = _css()
    perms, order, _ = pauli_tableau.run_qpcm_automorphism_native(s_symp, seed=SEED, threads=THREADS)
    struct = pauli_tableau.run_automorphism_actions_native(s_symp, l_symp, perms)
    mats = [g.get("us") for g in struct.get("generators", []) if isinstance(g, dict)]
    engine = fold_transversal_candidates_from_symplectic(s_symp, l_symp, symplectic_mats=mats)
    result = find_code_gates(CODE_422, families="fold", include_diagnostics=True, seed=SEED, threads=THREADS)
    fold = result["gates"]["fold"]
    assert fold["exact_valid_count"] == engine["exact_valid_count"]
    assert _fold_signature(fold["engine_payload"]) == _fold_signature(engine)
    assert fold["derived_search_complete"] is True
    assert fold["status"] == "ok"
    assert fold["count"] == fold["unique_logical_gate_count"] == fold["engine_payload"]["generator_count"]
    # The CZ gate absorbs its logical Pauli byproduct into its physical Pauli layer.
    cz = next(gate for gate in fold["gates"] if gate["logical_symplectic_ops"] == [["cz", 0, 1]])
    assert cz["logical_ops"] == [["cz", 0, 1]] and cz["logical_pauli_ops"] == [] and cz["strict"] is True


def test_fold_coverage_comes_from_the_chain_of_the_converted_generators(monkeypatch):
    """The class computation builds its own chain: its order and coverage ignore the declared order."""

    actions = {"generators": [{"qubit_permutation": [1, 0, 2, 3], "single_qubit_cliffords": ["I"] * 4}]}
    monkeypatch.setattr(pauli_tableau, "run_automorphism_actions_native", lambda *_a, **_k: actions)
    global_h = list(range(12))
    for q in range(4):
        global_h[q], global_h[4 + q] = global_h[4 + q], global_h[q]
    swap_01 = list(range(12))
    for offset in (0, 4, 8):
        swap_01[offset], swap_01[offset + 1] = swap_01[offset + 1], swap_01[offset]
    reusable = np.asarray([global_h, swap_01])
    fold = find_code_gates(CODE_422, families="fold", automorphisms=reusable, strict=True)["gates"]["fold"]
    search = fold["involution_search"]
    assert search["group_order"] == "2" and search["class_count"] == 1
    assert search["complete"] is True
    assert fold["status"] == "ok"
    assert fold["derived_search_complete"] is True


def test_parity_diagonal():
    SX, LX, SZ, _LZ, _s, _l = _css()
    result = find_code_gates(
        CODE_422, families="diagonal", levels=(1, 2, 3), include_diagnostics=True, seed=SEED, threads=THREADS
    )
    payload = result["gates"]["diagonal"]["engine_payload"]
    for level in (1, 2, 3):
        engine = css_logical.transversal_diagonal_generators(SX, LX, SZ, t=level)
        assert payload[str(level)]["z_generators"] == normalize_json_value(engine["z_generators"])


@pytest.mark.parametrize("threads", [1, 0])
def test_threads_reach_the_diagonal_kernels(monkeypatch, threads):
    """The diagonal family and diagonal membership run their kernel under the requested thread policy."""
    from autkit.runtime._thread_budget import _resolve_worker_threads

    seen = []
    for name in ("_comm_method_native_payload",):
        real = getattr(css_logical, name)

        def spy(*args, _real=real, _name=name, threads=0, **kwargs):
            seen.append((_name, threads))
            return _real(*args, threads=threads, **kwargs)

        monkeypatch.setattr(css_logical, name, spy)
    gates = find_code_gates(CODE_422, families=("diagonal",), levels=(2,), threads=threads)
    member = autkit.logical_gate_membership(CODE_422, "CZ[0,1]", group="transversal", level=2, threads=threads)
    assert gates["status"] == "ok" and member["member"] is True
    assert {name for name, _ in seen} == {"_comm_method_native_payload"}
    assert {value for _, value in seen} == {_resolve_worker_threads(threads)}


def test_parity_transversal_clifford():
    """The facade intersects the shared automorphism group and labels the scope."""
    result = find_code_gates(CODE_422, families="transversal-clifford", seed=SEED, threads=THREADS)
    fam = result["gates"]["transversal-clifford"]
    # The local Cliffords of [[4,2,2]] that fix every qubit: H^4 and S-type layers, an S_3.
    assert fam["order"] == "6" and fam["count"] == 2
    assert fam["group_scope"] == "full-code-group" and fam["logical_order"] == "6"


def test_transversal_clifford_failed_shared_stage_fails_the_family(monkeypatch):
    calls = []

    def fail_qpcm(*_args, **_kwargs):
        calls.append(1)
        raise RuntimeError("qpcm unavailable")

    monkeypatch.setattr(pauli_tableau, "run_qpcm_automorphism_native", fail_qpcm)
    result = find_code_gates(CODE_422, families="transversal-clifford", trials=1, seed=SEED, threads=THREADS)
    assert result["status"] == "failed" and calls == [1]
    assert "qpcm unavailable" in result["gates"]["transversal-clifford"]["error"]


def test_wide_quantum_gate_search_defaults_to_traces(monkeypatch):
    seen: list[tuple[str, str | None]] = []
    wide_spec = _code_spec.CodeSpec(
        kind_resolved="qpcm",
        n=256,
        s_symp=np.zeros((1, 512), dtype=np.int8),
        commuting=True,
    )

    def fake_graph(_rows, **kwargs):
        seen.append(("graph", kwargs.get("nauty_mode")))
        return np.zeros((0, 768), dtype=np.int64), 1, {"status": "ok", "order": "1", "generators": []}

    def fake_desauto(_rows, **kwargs):
        seen.append(("desauto", kwargs.get("low_weight_representation")))
        return np.zeros((0, 768), dtype=np.int64), 1, {"status": "ok", "order": "1", "generators": []}

    monkeypatch.setattr(pauli_tableau, "run_qpcm_automorphism_graph_native", fake_graph)
    monkeypatch.setattr(pauli_tableau, "run_qpcm_automorphism_native", fake_desauto)
    logical_automorphisms._search_qpcm_group(wide_spec, opts={}, seed=SEED, threads=THREADS, tmp_dir=None)
    logical_automorphisms._search_qpcm_group(
        wide_spec,
        opts={"low_weight_representation": "symplectic"},
        seed=SEED,
        threads=THREADS,
        tmp_dir=None,
    )
    assert seen == [("graph", "traces"), ("desauto", "symplectic")]


def test_parity_two_block_cx(tmp_path):
    result = find_code_gates(CODE_422, families="two-block-cx", out_dir=tmp_path, seed=SEED, threads=THREADS)
    fam = result["gates"]["two-block-cx"]
    assert [gate["source"] for gate in fam["gates"][:2]] == ["transversal-cx", "transversal-cx"]
    assert fam["gates"][0]["logical_ops"] == [["cx", 1, 3], ["cx", 0, 2]]
    assert (
        len(fam["artifacts"])
        == fam["count"]
        == len(list((tmp_path / "gates" / "two-block-cx").glob("*_physical.qasm")))
    )


# Behavior tests
def test_store_round_trip_and_result_schema(tmp_path):
    store = tmp_path / "codewords.cw.npz"
    first = find_code_automorphisms(CODE_422, kind="css", store_out=str(store), seed=SEED, threads=THREADS)
    _assert_result_contract(first)
    assert first["api_version"] == 3
    json.dumps(first)
    assert first["store"]["reused_existing"] is False
    # A store is read only when named as store_in; reading it skips the search.
    second = find_code_automorphisms(CODE_422, kind="css", store_in=str(store), seed=SEED, threads=THREADS)
    assert second["store"]["reused_existing"] is True
    assert second["raw"]["low_weight_method"] == "none"
    assert second["automorphisms"]["order"] == first["automorphisms"]["order"]
    for code, kwargs in (
        (_css()[4], {"kind": "qpcm"}),
        (HAMMING_7_4, {"kind": "classical", "backend": "traces"}),
    ):
        lane_store = tmp_path / f"{kwargs['kind']}.cw.npz"
        result = find_code_automorphisms(code, store_out=str(lane_store), seed=SEED, threads=THREADS, **kwargs)
        assert result["status"] == "ok" and lane_store.exists()


def test_code_input_forms_resolve_to_the_same_group():
    SX, LX, SZ, LZ, _s, _l = _css()
    reference = find_code_automorphisms(CODE_422, kind="css", seed=SEED, threads=THREADS)["automorphisms"]["order"]
    for code in ((SX, SZ), {"hx": SX, "hz": SZ}, {"hx": SX, "lx": LX}, {"hx": SX, "hz": SZ, "lx": LX, "lz": LZ}):
        assert find_code_automorphisms(code, seed=SEED, threads=THREADS)["automorphisms"]["order"] == reference


def test_gates_reuse_skips_second_search(monkeypatch, aut_422):
    rec = _Recorder(None)
    monkeypatch.setattr(pauli_tableau, "run_qpcm_automorphism_native", rec)
    find_code_gates(CODE_422, families="fold", automorphisms=aut_422, seed=SEED, threads=THREADS)
    assert rec.calls == 0


def test_external_generators_are_validated_and_their_order_recomputed():
    spec = _code_spec._resolve_code_input(CODE_422, kind="css")
    group = logical_automorphisms._validate_external_automorphisms(spec, np.empty((0, 12), dtype=np.int64), None)
    assert group.generators.shape == (0, 12) and group.order == "1"
    swap = np.arange(12).reshape(3, 4)
    swap[:, [0, 1]] = swap[:, [1, 0]]
    group = logical_automorphisms._validate_external_automorphisms(spec, swap.reshape(1, 12), "144")
    assert group.order == "2" and group.reference_order == "144" and group.block["reference_order"] == "144"
    assert group.certified is False and group.block["group_scope"] == "uncertified"
    with pytest.raises(ValueError, match="do not preserve"):
        logical_automorphisms._validate_external_automorphisms(spec, np.arange(12)[None, [1, 0, *range(2, 12)]], None)


def test_gates_reuse_rejects_same_length_different_code(aut_422):
    other = {"hx": np.asarray([[1, 1, 0, 0]], dtype=np.int8), "hz": np.asarray([[0, 0, 1, 1]], dtype=np.int8)}
    with pytest.raises(ValueError, match="different code"):
        find_code_gates(other, families="fold", automorphisms=aut_422, strict=True, seed=SEED, threads=THREADS)


def test_gates_reuse_rejects_untyped_certificate_without_republishing_it(monkeypatch):
    fake_certificate = {
        "full_code_automorphism_certified": True,
        "scope": "complete-code-automorphism-group",
        "order_scope": "exact-returned-generator-group",
    }

    def _stub_reuse(spec, _result, _fingerprint):
        return logical_automorphisms._AutomorphismGroup(
            np.zeros((0, 3 * spec.n), dtype=np.int64), "999", {"order": "999", "certificate": fake_certificate}
        )

    monkeypatch.setattr(api, "_accept_automorphisms", _stub_reuse)
    monkeypatch.setattr(logical_gates, "_gate_diagonal", lambda *_args, **_kwargs: {"status": "ok", "gates": []})
    result = find_code_gates(CODE_422, families=("diagonal",), automorphisms={"stub": True}, threads=THREADS)
    assert result["status"] == "ok"
    assert "certificate" not in result["automorphisms"]
    assert "an invalid untyped automorphism certificate was rejected" in result["warnings"]


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"engine_options": {"bogus": 1}}, ValueError, "bogus"),
        ({"trials": -1}, ValueError, "trials"),
        ({"max_vectors": 1.5}, ValueError, "max_vectors"),
        ({"stab_target": 1, "stab_trials": 0}, ValueError, "stab_trials"),
        ({"low_weight_representation": "bogus"}, ValueError, "low_weight_representation"),
        ({"store_in": "missing.cw.npz"}, FileNotFoundError, "store_in"),
    ],
)
def test_an_invalid_shared_search_option_raises_before_any_family_runs(
    options: dict[str, object], error: type[Exception], match: str
) -> None:
    # These were stored as the shared stage's error, and the call returned "partial" with the diagonal gates.
    with pytest.raises(error, match=match):
        find_code_gates(CODE_422, families=("diagonal", "fold"), seed=SEED, threads=THREADS, **options)


def test_failed_family_is_partial_strict_raises_and_all_failed_is_failed(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("diagonal engine unavailable")

    monkeypatch.setattr(css_logical, "transversal_diagonal_generators", _boom)
    result = find_code_gates(CODE_422, families=("diagonal", "fold"), seed=SEED, threads=THREADS)
    assert result["status"] == "partial"
    assert result["gates"]["diagonal"]["outcome"] == "failed"
    assert result["gates"]["fold"]["outcome"] == "ok"
    with pytest.raises(RuntimeError, match="diagonal engine"):
        find_code_gates(CODE_422, families=("diagonal",), strict=True, seed=SEED, threads=THREADS)
    failed = find_code_gates(CODE_422, families=("diagonal",), seed=SEED, threads=THREADS)
    assert failed["status"] == "failed"
    assert failed["errors"] == {"diagonal": "diagonal engine unavailable"}
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.medium
def test_qgpu_24_fold_derivation_reference_counts_and_distinct_metrics():
    code = corpus("qgpu/n24_k8_d3")
    automorphisms = find_code_automorphisms(code, kind="css", seed=SEED, threads=THREADS)

    def fold(derive: bool):
        return find_code_gates(
            code, families="fold", automorphisms=automorphisms, derive_involutions=derive,
            include_diagnostics=derive, seed=SEED, threads=THREADS, timeout_sec=None,
        )["gates"]["fold"]  # fmt: skip

    # Without derivation only the returned generators are tried, so the count
    # depends on which generators the search returned; the class computation
    # evaluates one involutive qubit permutation per class of the group of order 384.
    direct = fold(False)
    assert direct["count"] == direct["exact_valid_count"] < 20
    derived = fold(True)
    assert derived["status"] == "ok" and derived["derived_search_complete"] is True
    assert derived["involution_search"]["group_order"] == "384"
    counts = ("count", "exact_valid_count", "unique_logical_gate_count")
    assert [derived[key] for key in counts] == [20, 20, 20]
    assert (derived["candidate_involution_count"], derived["evaluated_variant_count"]) == (19, 78)
    assert derived["logical_group_order"] == "211106232532992"
    assert any(
        len(generator.get("candidate_ops", [])) == 12
        and all(op[0] == "cz" for op in generator.get("candidate_ops", []))
        and generator.get("exact_for_code_gate_with_logical_pauli")
        for generator in derived["engine_payload"]["generators"]
    )


def test_gate_family_counts_plan_and_export(tmp_path, aut_422):
    """Every family reports the same count contract and lands in one export stage."""
    families = ["diagonal", "transversal-clifford", "fold"]
    result = find_code_gates(CODE_422, families=families, automorphisms=aut_422, out_dir=tmp_path, threads=THREADS)
    gates = result["gates"]
    diagonal = gates["diagonal"]
    assert diagonal["level_count"] == len(diagonal["levels"]) >= 1
    assert diagonal["count"] == len(diagonal["gates"]) == sum(row["new_count"] for row in diagonal["levels"])
    assert all(gate["physical_ops"] for gate in diagonal["gates"])
    transversal = gates["transversal-clifford"]
    assert transversal["group_scope"] == "full-code-group"  # a certified result for the same code keeps its scope
    assert transversal["count"] == len(transversal["gates"])
    assert transversal["generator_count"] == transversal["count"] + transversal["skipped_count"]
    fold = gates["fold"]
    assert fold["count"] == len(fold["gates"])
    assert fold["evaluated_variant_count"] >= fold["exact_valid_count"] >= fold["count"]
    assert fold["exact_valid_count"] == fold["count"] + fold["duplicate_logical_gate_count"]
    assert fold["logical_basis"]["aligned_to_input"] is True
    assert set(fold["logical_basis"]) == {"lx", "lz", "aligned_to_input"}
    for family in families:
        exported = json.loads((tmp_path / "gates" / f"{family}.json").read_text(encoding="utf-8"))
        assert exported["count"] == gates[family]["count"]
        if gates[family]["count"]:
            assert exported["artifacts"], family
            for entry in exported["artifacts"]:
                for key in ("physical_qasm", "logical_qasm"):
                    if key in entry:
                        assert (tmp_path / entry[key]).is_file()


def test_diagonal_levels_stop_at_the_call_deadline(monkeypatch, clock):
    original = css_logical.transversal_diagonal_generators
    calls = []

    def slow_level(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(1)
        clock.advance(1.0)
        return result

    monkeypatch.setattr(css_logical, "transversal_diagonal_generators", slow_level)
    result = find_code_gates(CODE_422, families=("diagonal",), levels=(1, 2, 3), timeout_sec=0.4, threads=THREADS)
    assert (result["status"], result["gates"]["diagonal"]["outcome"]) == ("timeout", "timeout")
    assert calls == [1], "later levels ran after the first level exhausted the deadline"


def test_entry_points_report_an_expired_outer_deadline(clock):
    from autkit.runtime.deadline import call_deadline

    with call_deadline(0.001):
        clock.advance(0.01)
        gates = find_code_gates(CODE_422, families=("fold",), timeout_sec=5, threads=THREADS)
        group = autkit.find_logical_group(CODE_422, timeout_sec=5, threads=THREADS)
        member = autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", group="transversal", timeout_sec=5)
        automorphisms = find_code_automorphisms(CODE_422, timeout_sec=5, threads=THREADS)
    assert (gates["status"], group["status"], automorphisms["status"]) == ("timeout",) * 3
    assert member["member"] is None and "deadline" in member["error"]


@pytest.mark.parametrize("strict", [False, True])
def test_gate_search_deadline_is_shared_across_stages(aut_422, strict):
    result = find_code_gates(
        CODE_422, families="fold", automorphisms=aut_422, timeout_sec=1e-9, strict=strict, threads=THREADS
    )
    assert result["status"] == "timeout"
    assert result["gates"]["fold"]["outcome"] == "timeout"


def test_the_facade_option_names_are_the_signature_of_find_code_automorphisms():
    import inspect

    from autkit._facade_options import FACADE_OPTIONS

    assert frozenset(inspect.signature(find_code_automorphisms).parameters) == FACADE_OPTIONS


@pytest.mark.parametrize("backend", ["desauto", "traces", "nauty"])
def test_a_classical_code_with_a_small_dual_is_enumerated_through_its_dual(monkeypatch, backend):
    """[I_28 | 1] (dual: the 2-word repetition code) is solved from a rank-1 enumeration, not 2^28 words."""
    from autkit.automorphism import completion

    real_histogram = completion.stream_binary_codeword_weight_histograms

    def refuse_code_histogram(basis, **kwargs):
        assert np.asarray(basis).shape[0] < 28, "the rank-28 code was enumerated"
        return real_histogram(basis, **kwargs)

    monkeypatch.setattr(completion, "stream_binary_codeword_weight_histograms", refuse_code_histogram)
    code = np.hstack([np.eye(28, dtype=np.int8), np.ones((28, 1), dtype=np.int8)])
    result = find_code_automorphisms(code, kind="classical", backend=backend, seed=SEED, threads=THREADS)
    assert result["automorphisms"]["order_int"] == math.factorial(29)
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    note = result["raw"]["dual_code_search"]
    assert (note["applied"], note["code_dimension"], note["dual_dimension"]) == (True, 28, 1)
    assert result["code"]["n"] == 29


@pytest.mark.parametrize("method", [None, "random-ge", "stern", "count", "bz"])
def test_the_dual_search_record_names_the_side_under_every_policy(method):
    # The smaller dual is taken by the enumeration policy under a named sampler, by the count on its own rule and
    # by the BZ probe: each record names the side searched, as the sampler's own choice does.
    code = np.hstack([np.eye(30, dtype=np.int8), np.ones((30, 1), dtype=np.int8)])
    result = find_code_automorphisms(code, kind="classical", low_weight_method=method, seed=SEED, threads=THREADS)
    note = result["raw"]["dual_code_search"]
    assert (note["applied"], note["code"]) == (True, "dual")
    assert "sampler" not in note
    assert result["automorphisms"]["order_int"] == math.factorial(31)


def test_the_search_report_prints_the_warnings():
    from autkit import format_search_report

    result = {
        "code": {"n": 7, "k": 4},
        "status": "ok",
        "kind": "classical",
        "method": "desauto",
        "engine": {"name": "desauto"},
        "automorphisms": {"order": "1", "group_scope": "uncertified", "generator_count": 0},
        "warnings": ["the search was cut at its cutoff", "a second note"],
    }
    lines = format_search_report(result).splitlines()
    assert lines[-3:] == ["generators: 0", "warning: the search was cut at its cutoff", "warning: a second note"]
    assert "warning" not in format_search_report({**result, "warnings": []})


def test_supplied_rows_and_stores_keep_the_code_rows(tmp_path):
    code = np.hstack([np.eye(6, dtype=np.int8), np.ones((6, 1), dtype=np.int8)])
    for kwargs in ({"low_weight_method": "none"}, {"store_out": str(tmp_path / "rows.cw.npz")}):
        result = find_code_automorphisms(code, kind="classical", seed=SEED, threads=THREADS, **kwargs)
        assert "dual_code_search" not in result["raw"]


def test_find_code_gates_forwards_threads_to_diagonal_and_validates_threads_upfront(monkeypatch):
    seen_threads: list[int] = []
    original = css_logical.transversal_diagonal_generators

    def _spy(*args, **kwargs):
        seen_threads.append(int(kwargs.get("threads", 0)))
        return original(*args, **kwargs)

    monkeypatch.setattr(css_logical, "transversal_diagonal_generators", _spy)
    result = find_code_gates(CODE_422, families="diagonal", levels=(1, 2), threads=3)
    assert result["status"] == "ok"
    assert seen_threads == [3, 3]
    with pytest.raises(ValueError, match="threads"):
        find_code_gates(CODE_422, families="diagonal", threads=-2)


_ANTICOMMUTING = {"stabilizers": [[1, 0, 0, 0], [0, 0, 1, 0]]}
CODE_422_QPCM = [[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]]


@pytest.mark.parametrize(
    ("code", "match"),
    [
        (_ANTICOMMUTING, "must commute"),
        ({"stabilizers": [[1, 1, 0, 0]], "lx": [[1, 0, 0, 0]], "lz": [[0, 0, 1, 0]]}, "symplectic LX/LZ pairs"),
        ({"stabilizers": [[1, 1, 0, 0]], "lx": [[1, 1, 0, 0]], "lz": [[0, 0, 1, 1]]}, "symplectic LX/LZ pairs"),
        ({"stabilizers": [[1, 1, 0, 0]], "lx": [[1, 0, 0, 0]] * 2, "lz": [[0, 0, 1, 1]] * 2}, "n - rank"),
    ],
)
@pytest.mark.parametrize("entry", ["automorphisms", "gates", "logical_group", "membership"])
def test_invalid_stabilizer_codes_raise_at_input(code, match, entry):
    """Every public quantum entry point rejects a non-commuting code or an invalid logical basis before work."""
    calls = {
        "automorphisms": lambda: find_code_automorphisms(code, kind="qpcm", threads=THREADS),
        "gates": lambda: find_code_gates(code, kind="qpcm", families="swap-transversal", threads=THREADS),
        "logical_group": lambda: autkit.find_logical_group(code, kind="qpcm", threads=THREADS),
        "membership": lambda: autkit.logical_gate_membership(code, "H_0", kind="qpcm", threads=THREADS),
    }
    with pytest.raises(ValueError, match=match):
        calls[entry]()


@pytest.mark.parametrize("engine_options", [{"include_support_nodes": False}, {"capture_generators": False}])
def test_unvalidated_generators_report_no_group(engine_options):
    """Generators that fail validation give no order and no scope, and the search fails."""
    result = find_code_automorphisms(
        corpus("eqr/n24_k12_d8")["h"], kind="classical", backend="traces", engine_options=engine_options, threads=1
    )
    block = result["automorphisms"]
    assert result["status"] == "failed" and block["validated"] is False
    assert block["order"] is None and block["group_scope"] is None


def test_supplied_logical_pairing_is_checked_in_bounded_tiles(monkeypatch):
    """The LX-LZ pairing is compared with the identity tile by tile; no 2k x 2k product is formed."""
    from autkit._linalg import gf2_matmul as gf2_matmul_module

    k = 12
    eye, zero = np.eye(k, dtype=np.uint8), np.zeros((k, k), dtype=np.uint8)
    lx, lz = np.hstack([eye, zero]), np.hstack([zero, eye])
    shapes = []
    real = gf2_matmul_module.gf2_matmul

    def spy(a, b, **kwargs):
        product = real(a, b, **kwargs)
        shapes.append(np.shape(product))
        return product

    monkeypatch.setattr(gf2_matmul_module, "gf2_matmul", spy)
    monkeypatch.setattr(_code_spec, "_PAIRING_TILE_BYTES", 4 * k, raising=False)
    no_stabilizers = np.zeros((0, 2 * k), dtype=np.uint8)
    _code_spec._validate_stabilizer_code(no_stabilizers, lx, lz)
    assert shapes and all(rows <= 4 for rows, _cols in shapes)
    bad_order = lz[np.r_[1, 0, 2:k]]
    bad_block = lx.copy()
    bad_block[0, k + 1] = 1  # X_0 Z_1 anticommutes with LX_1 = X_1
    for bad_lx, bad_lz in ((lx, bad_order), (bad_block, lz)):
        with pytest.raises(ValueError, match="symplectic LX/LZ pairs"):
            _code_spec._validate_stabilizer_code(no_stabilizers, bad_lx, bad_lz)


def test_validated_stabilizers_are_not_checked_again_for_the_logical_basis(monkeypatch):
    """Resolution checks a raw matrix once; the logical basis derived from it skips the tableau's own check."""
    calls = []
    real = pauli_tableau.gf2_matmul
    monkeypatch.setattr(pauli_tableau, "gf2_matmul", lambda *a, **k: calls.append(1) or real(*a, **k))
    spec = _code_spec._with_logical_basis(_code_spec._resolve_code_input(np.asarray(CODE_422_QPCM), kind="qpcm"))
    assert spec.k == 2 and calls == []
    with pytest.raises(ValueError, match="must commute"):
        pauli_tableau.logical_paulis(np.asarray(_ANTICOMMUTING["stabilizers"]))


def test_stabilizer_dict_automorphisms_skip_the_logical_basis(monkeypatch):
    """The automorphism search reads only the stabilizers: a `{"stabilizers"}` dict derives no logical basis for it."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("the automorphism search derived a logical basis")

    monkeypatch.setattr(pauli_tableau, "_logical_paulis", refuse)
    code = {"stabilizers": np.asarray(CODE_422_QPCM)}
    result = find_code_automorphisms(code, threads=THREADS)
    assert result["status"] == "ok" and result["code"]["k"] == 2
    assert _code_spec._resolve_code_input(code, kind="auto").k == 2
    monkeypatch.undo()
    gates = find_code_gates(code, families="swap-transversal", threads=THREADS)
    assert gates["status"] == "ok" and gates["code"]["k"] == 2


_CSS_422_CANONICAL = {"hx": [[1, 1, 1, 1]], "hz": [[1, 1, 1, 1]], "lx": [[1, 1, 0, 0], [1, 0, 1, 0]]}


def test_supplied_css_logicals_report_a_repaired_basis():
    """A supplied CSS `lz` whose pairing with `lx` is not the identity is re-paired, and the result says so."""
    swapped = {**_CSS_422_CANONICAL, "lz": [[1, 1, 0, 0], [1, 0, 1, 0]]}  # LX . LZ^T = [[0, 1], [1, 0]]
    canonical = {**_CSS_422_CANONICAL, "lz": [[1, 0, 1, 0], [1, 1, 0, 0]]}
    families = ("swap-transversal", "fold", "two-block-cx")
    for code, aligned in ((swapped, False), (canonical, True)):
        result = find_code_gates(code, families=families, threads=THREADS)
        assert result["status"] == "ok"
        for family in families:
            assert result["gates"][family]["logical_basis"]["aligned_to_input"] is aligned, family
    fold = find_code_gates(swapped, families="fold", threads=THREADS)["gates"]["fold"]
    assert fold["logical_basis"]["lz"] == "0000|1010\n0000|1100"  # the dual basis of LX, not the supplied LZ


def test_reused_families_restate_their_scope_and_basis_alignment():
    """A reused family reports the current input's alignment and the accepted group's scope."""
    families = ("swap-transversal", "fold")
    canonical = {**_CSS_422_CANONICAL, "lz": [[1, 0, 1, 0], [1, 1, 0, 0]]}
    swapped = {**_CSS_422_CANONICAL, "lz": [[1, 1, 0, 0], [1, 0, 1, 0]]}
    found = find_code_gates(canonical, families=families, threads=THREADS)
    reused = find_code_gates(swapped, families=families, automorphisms=found, threads=THREADS)
    for family in families:
        assert found["gates"][family]["logical_basis"]["aligned_to_input"] is True
        assert reused["gates"][family]["logical_basis"]["aligned_to_input"] is False, family
    # A result from before the scope label: its subgroup families gain the label when reused.
    older = find_code_gates(CODE_422, families=families, low_weight_method="none", threads=THREADS)
    for family in families:
        older["gates"][family].pop("group_scope")
    api._add_digest(older)
    again = find_code_gates(CODE_422, families=families, automorphisms=older, threads=THREADS)
    assert {again["gates"][family]["group_scope"] for family in families} == {"uncertified"}


@pytest.mark.parametrize(
    "code",
    [
        {**_CSS_422_CANONICAL, "lz": [[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0]]},  # k + 1 rows, one redundant
        {**_CSS_422_CANONICAL, "lx": [[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0]], "lz": [[1, 0, 1, 0], [1, 1, 0, 0]]},
        {"hx": [[1, 1, 1, 1]], "lx": [[1, 1, 1, 1]]},  # a stabilizer, not a logical
        {"hz": [[1, 1, 1, 1]], "lz": [[1, 1, 1, 1]]},
    ],
)
def test_supplied_css_logicals_must_all_be_kept(code):
    """Redundant or stabilizer-equivalent supplied logical rows raise instead of being dropped silently."""
    with pytest.raises(ValueError, match="independent modulo the stabilizers"):
        find_code_automorphisms(code, threads=THREADS)


_CSS_422 = {"hx": [[1, 1, 1, 1]], "hz": [[1, 1, 1, 1]]}


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: find_code_automorphisms(_CSS_422, seed=1.5, threads=THREADS), "seed"),
        (lambda: find_code_automorphisms(_CSS_422, seed=True, threads=THREADS), "seed"),
        (lambda: find_code_automorphisms(_CSS_422, threads=1.5), "threads"),
        (lambda: find_code_automorphisms(_CSS_422, exact="false", threads=THREADS), "exact"),
        (lambda: find_code_automorphisms(_CSS_422, timeout_sec=True, threads=THREADS), "timeout_sec"),
        (lambda: find_code_automorphisms(_CSS_422, timeout_sec="5", threads=THREADS), "timeout_sec"),
        (lambda: find_code_gates(_CSS_422, seed=2.5, threads=THREADS), "seed"),
        (lambda: find_code_gates(_CSS_422, levels=[], threads=THREADS), "levels must be positive integers"),
        (lambda: autkit.find_logical_group(_CSS_422, seed=2.5, threads=THREADS), "seed"),
        (lambda: autkit.find_logical_group(_CSS_422, element_limit=-1, threads=THREADS), "element_limit"),
        (lambda: autkit.logical_gate_membership(_CSS_422, "H_0", seed=2.5, threads=THREADS), "seed"),
        (lambda: autkit.logical_gate_membership(_CSS_422, "H_0", threads=True), "threads"),
    ],
)
def test_facade_options_are_validated_exactly(call, message):
    """Seeds, thread counts, flags and deadlines are not truncated or read by truthiness on any route."""
    with pytest.raises(ValueError, match=message):
        call()


def test_auto_expands_inside_a_family_selection():
    """`("auto", ...)` expands like `("all", ...)`, as `GateFamily` admits it."""
    result = find_code_gates(_CSS_422, families=["auto", "two-block-cx"], threads=THREADS)
    expected = {"swap-transversal", "fold", "transversal-clifford", "diagonal", "two-block-cx"}
    assert result["status"] == "ok" and set(result["gates"]) == expected


def test_reusing_gate_families_computes_the_signs_digest_once(monkeypatch):
    """The reuse check and the result stamp share one signs digest of the code."""
    found = find_code_gates(CODE_422, families=("swap-transversal", "fold"), threads=THREADS)
    calls = []
    real = _code_spec._signs_sha256
    monkeypatch.setattr(_code_spec, "_signs_sha256", lambda *a: calls.append(1) or real(*a))
    reused = find_code_gates(CODE_422, families=("swap-transversal", "fold"), automorphisms=found, threads=THREADS)
    assert reused["status"] == "ok" and len(calls) == 1
    assert reused["code"]["stabilizer_signs_sha256"] == found["code"]["stabilizer_signs_sha256"]


def test_raw_symplectic_matrix_must_commute():
    with pytest.raises(ValueError, match="stabilizers must commute"):
        find_code_automorphisms(np.asarray(_ANTICOMMUTING["stabilizers"]), kind="qpcm", threads=THREADS)


# `[x1 x2 x3 | z1 z2 z3]` rows: `XXI`, `ZZI`, `YYI` multiply to `-I`.
_MINUS_IDENTITY = [[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0], [1, 1, 0, 1, 1, 0]]


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_stabilizers_generating_minus_identity_are_rejected(order):
    """Commuting rows whose signs generate `-I` stabilize no state, in every row order and input form."""
    rows = np.asarray(_MINUS_IDENTITY, dtype=np.uint8)[list(order)]
    with pytest.raises(ValueError, match="signs are inconsistent"):
        autkit.logical_gate_membership(
            {"stabilizers": rows}, "H_0", group=[{"physical_ops": [("h", 2)]}], threads=THREADS
        )
    with pytest.raises(ValueError, match="signs are inconsistent"):
        find_code_automorphisms(rows, kind="qpcm", threads=THREADS)
    with pytest.raises(ValueError, match="signs are inconsistent"):
        find_code_gates({"stabilizers": rows}, threads=THREADS)


def test_sign_consistent_dependent_stabilizers_are_accepted():
    """A dependent row equal to the signed product of the others is accepted: `XZ * ZX = +YY`."""
    rows = np.asarray([[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0]], dtype=np.uint8)
    _code_spec._validate_stabilizer_code(rows)
    assert find_code_automorphisms(rows, kind="qpcm", threads=THREADS)["status"] == "ok"


@pytest.mark.parametrize("form", ["text", "path"])
def test_vectors_accept_text_and_paths_on_every_lane(tmp_path, form):
    """`vectors` given as text or a file path gives the same answer as the array on every lane."""
    rows = np.vstack([HAMMING_7_4, (HAMMING_7_4[0] ^ HAMMING_7_4[1])[None, :]]).astype(np.int8)
    css_code = {"hx": HAMMING_7_4, "hz": HAMMING_7_4}

    def supplied(matrix, name):
        text = "\n".join("".join(str(int(bit)) for bit in row) for row in matrix)
        if form == "text":
            return text
        (tmp_path / name).write_text(text)
        return str(tmp_path / name)

    symplectic = np.hstack([rows, np.zeros_like(rows)])
    for kind, code, backend, vectors in (
        ("classical", HAMMING_7_4, "desauto", rows),
        ("classical", HAMMING_7_4, "traces", rows),
        ("css", css_code, "desauto", symplectic),
    ):
        expected = find_code_automorphisms(code, kind=kind, backend=backend, vectors=vectors, threads=THREADS)
        result = find_code_automorphisms(
            code, kind=kind, backend=backend, vectors=supplied(vectors, f"{kind}-{backend}.txt"), threads=THREADS
        )
        assert result["status"] == expected["status"] == "ok"
        assert result["automorphisms"]["order"] == expected["automorphisms"]["order"]
    gates = find_code_gates(
        css_code, families="swap-transversal", vectors=supplied(symplectic, "gates.txt"), threads=THREADS
    )
    assert gates["status"] == "ok"


@pytest.mark.parametrize("entry", ["automorphisms", "gates", "low_weight"])
def test_low_weight_params_accept_any_mapping(entry):
    """`low_weight_params` is typed as a Mapping: a read-only mapping works like a dict."""
    from types import MappingProxyType

    params = MappingProxyType({"p1": 1})
    common = {"low_weight_method": "stern", "low_weight_params": params, "threads": THREADS}
    calls = {
        "automorphisms": lambda: find_code_automorphisms(HAMMING_7_4, kind="classical", **common),
        "gates": lambda: find_code_gates(CODE_422, families="fold", **common),
        "low_weight": lambda: autkit.find_low_weight_codewords(HAMMING_7_4, **common)[0],
    }
    assert calls[entry]()["status"] == "ok"


def test_uncertified_feed_reports_its_refusal_reason_in_raw():
    """The finalizer's reason for refusing the completeness proof reaches `raw`."""
    matrix = np.random.default_rng(1).integers(0, 2, (30, 60), dtype=np.int8)
    result = find_code_automorphisms(
        matrix,
        kind="classical",
        low_weight_method="random-ge",
        low_weight_timeout_sec=0.3,
        threads=THREADS,
        engine_options={"certify": False},
    )
    assert result["automorphisms"]["group_scope"] == "uncertified"
    assert result["raw"]["desauto_invariant_reason_not_complete"]


def test_default_backend_selects_traces_on_wide_codes_and_desauto_when_constrained():
    """`backend=None` selects Traces for wide presentations (n >= 256 and >= 512 search columns) and Desauto otherwise."""
    narrow_classical = np.eye(300, dtype=np.int8)[:4]
    wide_classical = np.eye(512, dtype=np.int8)[:4]
    narrow_qecc = (np.eye(254, dtype=np.int8)[:2], np.zeros((2, 254), dtype=np.int8))
    wide_bb = corpus("bivariate_bicycle/n288_k12")

    assert (
        find_code_automorphisms(narrow_classical, kind="classical", low_weight_method="none", threads=1)["resolved"][
            "resolved_backend"
        ]
        == "desauto"
    )
    assert (
        find_code_automorphisms(narrow_qecc, kind="css", low_weight_method="none", threads=1)["resolved"][
            "resolved_backend"
        ]
        == "desauto"
    )
    assert (
        find_code_automorphisms(wide_classical, kind="classical", low_weight_method="none", threads=1)["resolved"][
            "resolved_backend"
        ]
        == "traces"
    )

    bb_default = find_code_automorphisms(wide_bb, kind="css", search_encoding="two_block", threads=2)
    assert bb_default["resolved"]["resolved_backend"] == "traces"
    assert bb_default["automorphisms"]["order_int"] == 1728
    assert bb_default["automorphisms"]["group_scope"] == "complete-two-block-group"

    # Explicit backend="desauto", Desauto-only facade/engine options, and supplied vectors stay on Desauto.
    assert (
        find_code_automorphisms(
            wide_classical, kind="classical", backend="desauto", low_weight_method="none", threads=1
        )["resolved"]["resolved_backend"]
        == "desauto"
    )
    assert (
        find_code_automorphisms(wide_classical, kind="classical", diagnostics="minimal", threads=1)["resolved"][
            "resolved_backend"
        ]
        == "desauto"
    )
    assert (
        find_code_automorphisms(wide_classical, kind="classical", completion_mode="off", trials=1, threads=1)[
            "resolved"
        ]["resolved_backend"]
        == "desauto"
    )
    assert (
        find_code_automorphisms(
            wide_classical,
            kind="classical",
            low_weight_method="none",
            engine_options={"desauto_mode": "matrix"},
            threads=1,
        )["resolved"]["resolved_backend"]
        == "desauto"
    )
    assert (
        find_code_automorphisms(wide_classical, kind="classical", vectors=wide_classical, threads=1)["resolved"][
            "resolved_backend"
        ]
        == "desauto"
    )
    wide_trivial_css = (np.eye(256, dtype=np.int8)[:2], np.zeros((2, 256), dtype=np.int8))
    assert (
        find_code_automorphisms(
            wide_trivial_css,
            kind="css",
            low_weight_method="stern",
            low_weight_representation="symplectic",
            trials=1,
            threads=1,
        )["resolved"]["resolved_backend"]
        == "desauto"
    )
