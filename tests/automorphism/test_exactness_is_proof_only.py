"""Exactness and invariant-feed completeness require affirmative certificates."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import hamming_generator
from _test_paths import ROOT

from autkit import find_low_weight_codewords
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import native_runtime, search_pipeline
from autkit.bindings import _transport
from autkit.low_weight.finalization import _complete_rows_for_weights_with_report
from autkit.quantum import codeword_store
from autkit.quantum import pauli_tableau as pt
from autkit.quantum.pauli_tableau import automorphism_low_weight_feed_report

_SCOPED_COMPLETE = {
    "desauto_invariant_rows_complete": True,
    "desauto_invariant_rows_span_input_rank": True,
    "desauto_invariant_metric": "hamming",
    "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
}


@pytest.mark.parametrize(
    "payload",
    [
        # No stop reason proves class completion, however stable the batches were.
        *[
            {"low_weight_stable_batches": 12, "low_weight_stop_reason": reason}
            for reason in (
                "",
                "stability-target",
                "rank-complete",
                "no-active-weights",
                "timeout",
                "future-stop-reason",
            )
        ],
        # Partial, unscoped or store-only evidence.
        *[
            {"low_weight_stable_batches": 0, "low_weight_stop_reason": "trial-budget", **evidence}
            for evidence in (
                {"desauto_invariant_rows_complete": True},
                {"completion_exact": True},
                {"desauto_invariant_rows_scope": "completed_retained_weight_classes"},
                {"codeword_input_provenance": {"completion_exact": True}},
            )
        ],
        # Proof-like truthy strings.
        {
            **_SCOPED_COMPLETE,
            "desauto_invariant_rows_complete": "false",
            "desauto_invariant_rows_span_input_rank": "false",
            "complete_code_automorphism_result": "false",
        },
        # An explicit incomplete verdict overrides store provenance.
        {"desauto_invariant_rows_complete": False, "codeword_input_provenance": {"completion_exact": True}},
    ],
)
def test_feed_without_a_scoped_completion_proof_stays_a_lower_bound(payload) -> None:
    report = automorphism_low_weight_feed_report(payload)
    assert report["feed_saturated"] is False
    assert report["aut_order_lower_bound_only"] is True
    assert report.get("feed_saturated_via_store_provenance", False) is False
    assert report.get("complete_code_automorphism_result", False) is False


def test_scoped_hamming_completion_clears_the_lower_bound_unless_the_order_is_capped() -> None:
    report = automorphism_low_weight_feed_report(
        {"low_weight_stable_batches": 0, "low_weight_stop_reason": "trial-budget", **_SCOPED_COMPLETE}
    )
    assert report["feed_saturated"] is True
    assert report["aut_order_lower_bound_only"] is False
    assert report["unsaturated_reasons"] == []
    capped = automorphism_low_weight_feed_report(
        {
            **_SCOPED_COMPLETE,
            "order": None,
            "order_lower_bound": "9223372036854775808",
            "order_lower_bound_only": True,
            "order_schreier_sims_capped": True,
            "complete_code_automorphism_result": False,
        }
    )
    assert capped["feed_saturated"] is True and capped["unsaturated_reasons"] == []
    assert capped["aut_order_lower_bound_only"] is True
    assert {"native-generators-order-capped", "canonical-order-unavailable"} <= set(
        capped["aut_order_lower_bound_reasons"]
    )


def _qpcm_graph_payload(proved: object, validation: dict) -> dict[str, object]:
    return {
        "variable_order_validation_incomplete": False,
        "generators_possibly_truncated": False,
        "variable_order_validation": {"tb": 3, "identity_matrix": "[I|I|I]", **validation},
        "tb_weight_count_metric": "hamming",
        "graph_invariant_rows_complete": proved,
        "graph_support_generated_spans_input_rank": proved,
        "graph_support_proves_full_code_automorphism_result": proved,
        "complete_code_automorphism_result": proved,
        "exact_backend": True,
        "validated_result": True,
    }


def test_qpcm_annotation_requires_literal_graph_proof_booleans() -> None:
    payload = _qpcm_graph_payload(
        "false",
        {"method": "block-stabilizer", "exact": True, "order": 2, "generator_count": 1},
    )
    pt._annotate_qpcm_graph_certificate(
        payload,
        generators=np.asarray([[1, 0, 2]], dtype=np.int64),
        order=2,
        qpcm_cols=3,
        graph_constraint_group="iii_triplet_edges",
    )
    assert payload["complete_code_automorphism_result"] is False
    assert payload["full_code_automorphism_certified"] is False
    assert payload["graph_invariant_rows_scope"] == "supplied-or-sampled-graph-support"
    assert payload["result_scope"] == "validated-subgroup-of-code-automorphisms"

    # The affirmative trivial group is certifiable.
    payload = _qpcm_graph_payload(True, {"method": "block-stabilizer", "exact": True, "order": 1, "generator_count": 0})
    pt._annotate_qpcm_graph_certificate(
        payload,
        generators=np.zeros((0, 3), dtype=np.int64),
        order=1,
        qpcm_cols=3,
        graph_constraint_group="iii_triplet_edges",
    )
    assert payload["generator_capture_complete"] is True and payload["generators_truncated"] is False
    assert payload["full_code_automorphism_certified"] is True
    assert payload["result_scope"] == "complete-code-automorphism-group"


def test_stability_target_without_completion_remains_a_lower_bound() -> None:
    generator = np.asarray(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 1, 1],
        ],
        dtype=np.int8,
    )

    payload, _rows = find_low_weight_codewords(
        generator,
        low_weight_method="stern",
        trials=1000,
        stab_trials=8,
        stab_target=2,
        low_weight_class_count=0,
        low_weight_params={"autkitCompleteRank": 0},
        threads=1,
        seed=1,
    )
    report = automorphism_low_weight_feed_report(payload)

    assert payload["low_weight_stop_reason"] == "stability-target"
    assert int(payload["low_weight_stable_batches"]) > 0
    assert payload["completion_exact"] is False
    assert payload.get("desauto_invariant_rows_complete", False) is False
    assert payload.get("complete_code_automorphism_result", False) is False
    assert report["feed_saturated"] is False
    assert report["aut_order_lower_bound_only"] is True


@pytest.mark.parametrize(
    ("weight", "expected_mode"),
    [
        (1, "pivot-combinations"),
        (4, "packed-rowspace"),
    ],
)
def test_exact_enumeration_alone_is_not_a_scoped_backend_feed_certificate(
    weight: int,
    expected_mode: str,
) -> None:
    basis = np.eye(12, dtype=np.int8)

    rows, completion = _complete_rows_for_weights_with_report(
        basis,
        {weight},
        rank_limit=12,
    )
    report = automorphism_low_weight_feed_report(completion)

    assert rows
    assert completion["completion_exact"] is True
    assert completion["completion_mode"] == expected_mode
    assert report["feed_saturated"] is False
    assert report["aut_order_lower_bound_only"] is True


def _mock_native_desauto(monkeypatch, **result) -> None:
    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", lambda *_a, **_k: ("/bin/true", "mock"))

    def fake_native(_module, *, argv, **_kwargs):
        assert argv[argv.index("--lw-mode") + 1] == "external"
        payload = {"status": "ok", "generators": [], "generator_count": 0, "cols": 3, "input_rank": 3}
        return {**payload, "method": "exhaustive", "native_lw_mode": "exhaustive", "effective_threads": 1, **result}

    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", fake_native)


def test_exhaustive_feed_is_complete_but_supplied_vectors_keep_supplied_scope(monkeypatch, tmp_path) -> None:
    """Exhaustive native rowspace enumeration is a complete invariant feed; caller-supplied rows
    never inherit exhaustive-mode exactness (no enumeration ran)."""
    generators = [[1, 0, 2], [0, 2, 1]]
    _mock_native_desauto(
        monkeypatch, order="6", generators=generators, generator_count=2, generators_truncated=False, rows_v=7
    )
    common = dict(backend="desauto", low_weight_method="random-ge", tmp_dir=str(tmp_path), desauto_path="/bin/true")
    payload = af.find_automorphisms(np.eye(3, dtype=np.int8), max_exhaustive_rows=3, timeout_sec=None, **common)
    assert payload["desauto_invariant_rows_complete"] is True
    assert payload["desauto_invariant_rows_span_input_rank"] is True
    assert payload["desauto_invariant_rows_scope"] == "completed_hamming_weight_classes"
    assert payload["desauto_result_scope"] == "complete_code_automorphism_candidate"
    assert payload["complete_code_automorphism_result"] is True

    _mock_native_desauto(monkeypatch, order="2", rows_v=1, method="external-vectors+desauto", native_lw_mode="external")
    payload = search_pipeline._find_automorphisms_impl(
        np.eye(3, dtype=np.int8), vectors=np.eye(3, dtype=np.int8)[:1], **common
    )
    assert payload.get("completion_exact") is not True
    assert payload["desauto_invariant_rows_complete"] is False
    assert payload["desauto_invariant_rows_scope"] == "supplied_or_sampled_rows"
    assert payload["desauto_result_scope"] == "stabilizer_of_supplied_invariant_rows"
    assert payload["complete_code_automorphism_result"] is False


_HAMMING74 = hamming_generator(3)


@pytest.mark.parametrize("mode", ["merge-input-store", "append-to-output-store"])
def test_exhaustive_store_merges_never_persist_exactness_over_heuristic_rows(tmp_path, mode) -> None:
    """An exhaustive run earns completion_exact only for its own classes; merging or appending a
    heuristic weight-4 row from another class must downgrade the payload and the persisted store."""
    heuristic_row = ((_HAMMING74[0] + _HAMMING74[1]) % 2).reshape(1, -1)
    store_in, store_out = tmp_path / "in.cw.npz", tmp_path / "out.cw.npz"
    seeded = store_in if mode == "merge-input-store" else store_out
    codeword_store.save_low_weight_codewords(seeded, heuristic_row, storage="packed")
    extra = {"store_in": store_in} if mode == "merge-input-store" else {"engine_options": {"store_append": True}}
    payload, rows = af.find_low_weight_codewords(
        _HAMMING74,
        low_weight_method="random-ge",
        low_weight_class_count=1,
        trials=200,
        store_out=store_out,
        threads=1,
        tmp_dir=str(tmp_path),
        **extra,
    )
    meta, stored = codeword_store.load_low_weight_codewords(store_out)
    assert 4 in set(np.asarray(stored, dtype=np.int64).sum(axis=1).tolist())
    assert (meta.get("payload") or {}).get("completion_exact") is not True
    if 4 in set(np.asarray(rows, dtype=np.int64).sum(axis=1).tolist()) or mode == "merge-input-store":
        assert payload.get("completion_exact") is not True


def test_codeword_input_exact_backend_rejects_alien_rows_despite_validation_optout(
    monkeypatch,
    tmp_path,
) -> None:
    """The storage-validation opt-out cannot weaken the exact-backend boundary."""
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    alien = tmp_path / "alien.cw.npz"
    codeword_store.save_low_weight_codewords(
        alien,
        np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.int8),
        storage="packed",
        payload={
            "completion_exact": True,
            "completion_spans_input_rank": True,
            "codeword_store_completion": True,
        },
    )

    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", lambda *_args, **_kwargs: ("/bin/true", "mock"))

    def fake_native(_module, *, argv, **_kwargs):
        return {
            "status": "ok",
            "order": "2",
            "generators": [],
            "generator_count": 0,
            "rows_v": 2,
            "cols": 3,
            "input_rank": 2,
            "effective_threads": 1,
        }

    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", fake_native)

    with pytest.raises(
        ValueError,
        match="row\\(s\\) outside the code's GF\\(2\\) rowspace",
    ):
        af.find_automorphisms(
            matrix,
            backend="desauto",
            desauto_path="/bin/true",
            threads=1,
            tmp_dir=str(tmp_path),
            store_in=alien,
            engine_options={"store_validate": False},
        )


# --- the reviewed set of true-capable exactness writers ---------------------

_EXACTNESS_KEYS = {
    "certified_complete",
    "complete_code_automorphism_result",
    "completion_exact",
    "desauto_invariant_rows_complete",
    "low_weight_class_complete",
    "weight_class_fill_exact",
}

# Each site was reviewed: it writes a true-capable exactness key only after an independent proof
# (or propagates one). Rank-zero and zero-rowspace shortcuts certify only canonical S_n / block-wreath
# groups; the QPCM graph adapter only preserves the graph layer's claim after exact III validation.
_CCAR, _DIRC, _CE = "complete_code_automorphism_result", "desauto_invariant_rows_complete", "completion_exact"
_REVIEWED_WRITER_SITES = {
    "api.py": {
        "_resolved_choices_from_payload": (_CE,),
        # Propagates the embedded engine's full-group scope (complete X/Z feeds, exact intersection).
        "_embedded_payload": (_CCAR,),
    },
    "automorphism/completion.py": {
        # `completion_exact` only after the exact weight distribution proved every class.
        "verify": (_DIRC, _CE),
    },
    "automorphism/certification.py": {
        "_annotate_desauto_invariant_scope": (_CCAR, _DIRC),
        "_finalize_desauto_generators_and_order": (_DIRC,),
    },
    "automorphism/low_weight_feed.py": {
        "_prepare_desauto_invariant_feed": (_DIRC,),
        "_apply_low_weight_class_retention_to_payload_rows": (_CE,),
        "_attach_codeword_input_payload": (_CE,),
    },
    "automorphism/search_pipeline.py": {
        "generic_vectors_evidence": (_DIRC,),
        "_derive_exact_plan": (_DIRC,),
        "_certify_exact_backend_payload": (_DIRC,),
    },
    "automorphism/search_options.py": {
        # Propagates a proved `completion_exact` to `low_weight_class_complete`.
        "_annotate_low_weight_payload": (_CE, "low_weight_class_complete"),
    },
    "_finder/graph.py": {
        "_find_graph_automorphisms_impl": (_CCAR,),
        "_analytic_rank_zero_graph_result": (_CCAR, _CE),
    },
    "low_weight/finalization.py": {
        "_complete_rows_for_weights_with_report": (_CE,),
        "_finish_verified_search": (_CE,),
    },
    # The kernel's claim; the invariant finalizer rechecks its bound before any exact backend uses it.
    "low_weight/bz_low_weight.py": {
        "run_bz_low_weight": (_CE, _DIRC),
    },
    # The count's claim; the invariant finalizer rechecks every class against the exact distribution.
    "automorphism/certification_first.py": {
        "_count_payload": (_CE, _DIRC),
    },
    # The side searches' claim; the invariant finalizer rechecks both bounds and the pairing.
    "automorphism/css_bz.py": {
        "css_bz_attempt": (_CE, _DIRC),
    },
    "low_weight/css_split.py": {
        "_side_stratum_certificate": (_CE,),
        "generate_css_split_low_weight": (_CE,),
    },
    "quantum/all_pairs_embedding.py": {
        "_full_symmetric_code_payload": (_CCAR, _DIRC),
    },
    "quantum/pauli_tableau.py": {
        "automorphism_low_weight_feed_report": (_CCAR, _DIRC),
        "_annotate_qpcm_graph_certificate": (_CCAR,),
    },
}
_REVIEWED_TRUE_CAPABLE_WRITERS = {
    (f"src/autkit/{path}", function, key)
    for path, functions in _REVIEWED_WRITER_SITES.items()
    for function, keys in functions.items()
    for key in keys
}


def _true_capable_exactness_writers(root: Path) -> set[tuple[str, str, str]]:
    writes: set[tuple[str, str, str]] = set()

    class Visitor(ast.NodeVisitor):
        def __init__(self, relative_path: str) -> None:
            self.relative_path = relative_path
            self.functions: list[str] = []

        def _record(self, key: object, value: ast.AST | None) -> None:
            if key not in _EXACTNESS_KEYS or value is None:
                return
            if isinstance(value, ast.Constant) and value.value is False:
                return
            function = self.functions[-1] if self.functions else "<module>"
            writes.add((self.relative_path, function, str(key)))

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.functions.append(node.name)
            self.generic_visit(node)
            self.functions.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Dict(self, node: ast.Dict) -> None:
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant):
                    self._record(key.value, value)
            self.generic_visit(node)

        def visit_Assign(self, node: ast.Assign) -> None:
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
                    self._record(target.slice.value, node.value)
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            target = node.target
            if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
                self._record(target.slice.value, node.value)
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "setdefault"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
            ):
                self._record(node.args[0].value, node.args[1])
            self.generic_visit(node)

    for path in sorted((root / "src" / "autkit").rglob("*.py")):
        relative_path = path.relative_to(root).as_posix()
        Visitor(relative_path).visit(ast.parse(path.read_text(encoding="utf-8")))
    return writes


def test_true_capable_exactness_writers_are_reviewed_proof_or_propagation_sites() -> None:
    root = ROOT
    writers = _true_capable_exactness_writers(root)

    assert writers == _REVIEWED_TRUE_CAPABLE_WRITERS


@pytest.mark.parametrize("rows", ["two-rows", "two-rows-and-their-sum", "all-rows"])
def test_span_evidence_matches_an_independent_rank_on_supplied_rows(rows: str) -> None:
    """The span flag is computed once by the finalizer; it must equal an independent rank comparison."""
    from _code_fixtures import _gf2_basis

    from autkit.automorphism.automorphism_finder import find_automorphisms

    generator = np.array(
        [[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8
    )
    feed = {
        "two-rows": generator[:2],
        "two-rows-and-their-sum": np.vstack([generator[:2], generator[0] ^ generator[1]]),
        "all-rows": generator,
    }[rows]
    payload = find_automorphisms(generator, vectors=feed, backend="desauto", low_weight_method="none", threads=1)
    feed_rank = int(_gf2_basis(feed).shape[0])
    assert payload["desauto_invariant_rows_span_input_rank"] is (feed_rank == generator.shape[0])


@pytest.mark.parametrize("backend", ["desauto", "traces"])
@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_a_failed_independent_class_proof_leaves_every_lane_a_subgroup(
    monkeypatch: pytest.MonkeyPatch, backend: str, method: str
) -> None:
    """A full-code-group certificate rests on the finalizer's histogram proof on every lane."""
    from _code_fixtures import steane

    from autkit import find_code_automorphisms
    from autkit.automorphism import completion

    calls = []

    def failed_proof(plan, *, counts, source_counts=None, metric="Hamming"):
        calls.append(plan)
        return False, "proof forced to fail"

    monkeypatch.setattr(completion, "_verify_complete_classes", failed_proof)
    result = find_code_automorphisms(steane(), kind="css", backend=backend, low_weight_method=method)["automorphisms"]
    assert calls
    assert int(result["order"]) == 1008
    assert result["group_scope"] == "uncertified"
