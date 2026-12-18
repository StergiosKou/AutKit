"""Tests for graph constraints, block layouts, and rejected modes."""

import numpy as np
import pytest
from _code_fixtures import pauli_rows

import autkit
from autkit._finder import graph as graph_finder
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.automorphism import search_pipeline
from autkit.automorphism.graph_automorphism_backends import (
    build_tanner_support_graph,
    resolve_graph_constraint_group,
)


@pytest.mark.parametrize(
    ("spelling", "tb", "expected"),
    [
        ("none", 1, "none"),
        ("ii_pair_edges", 2, "ii_pair_edges"),
        ("iii_wreath", 3, "iii_wreath"),
        ("iii_triplet_edges", 3, "iii_triplet_edges"),
    ],
)
def test_constraint_canonical_names_resolve_to_themselves(
    spelling: str,
    tb: int,
    expected: str,
) -> None:
    assert resolve_graph_constraint_group(spelling, tb=tb, n_cols=6) == expected


def test_constraint_auto_policy_depends_on_tb() -> None:
    assert resolve_graph_constraint_group("auto", tb=3, n_cols=6) == "iii_triplet_edges"
    assert resolve_graph_constraint_group("auto", tb=2, n_cols=6) == "ii_pair_edges"
    for other in ("AUTO", " auto", " NONE ", " III_WREATH "):
        with pytest.raises(ValueError, match="unsupported constraint_group"):
            resolve_graph_constraint_group(other, tb=3, n_cols=6)
    assert resolve_graph_constraint_group("auto", tb=1, n_cols=6) == "none"
    assert resolve_graph_constraint_group(None, tb=3, n_cols=6) == "iii_triplet_edges"
    assert resolve_graph_constraint_group(None, tb=2, n_cols=6) == "ii_pair_edges"


def test_unknown_constraint_group_uses_generic_error() -> None:
    for unknown in (
        "iii_diagonal",
        "not-a-constraint",
    ):
        with pytest.raises(ValueError) as exc_info:
            resolve_graph_constraint_group(unknown, tb=3, n_cols=6)
        assert "unsupported constraint_group" in str(exc_info.value)


def test_disabled_constraints_are_rejected_for_tripled_graphs() -> None:
    with pytest.raises(ValueError, match="iii_triplet_edges"):
        resolve_graph_constraint_group("none", tb=3, n_cols=6)
    assert resolve_graph_constraint_group("none", tb=1, n_cols=6) == "none"


def test_disabled_constraints_are_rejected_for_paired_graphs() -> None:
    with pytest.raises(ValueError, match="ii_pair_edges"):
        resolve_graph_constraint_group("none", tb=2, n_cols=6)


@pytest.mark.parametrize("group", ["ii_pair_edges", "ii_oriented_pair_edges"])
def test_pair_edge_constraints_require_two_blocks(group: str) -> None:
    assert resolve_graph_constraint_group(group, tb=2, n_cols=6) == group
    with pytest.raises(ValueError, match="divisible by 2"):
        resolve_graph_constraint_group(group, tb=2, n_cols=5)
    with pytest.raises(ValueError, match="divisible by 2"):
        resolve_graph_constraint_group("auto", tb=2, n_cols=5)


def test_triplet_constraints_require_three_blocks() -> None:
    with pytest.raises(ValueError, match="divisible by 3"):
        resolve_graph_constraint_group("iii_triplet_edges", tb=3, n_cols=5)


def test_unsupported_constraint_methods_are_rejected() -> None:
    H = np.zeros((1, 6), dtype=np.int8)
    with pytest.raises(ValueError, match="iii_diagonal"):
        resolve_graph_constraint_group("iii_diagonal", tb=3, n_cols=6)
    with pytest.raises(ValueError, match="iii_diagonal"):
        build_tanner_support_graph(H, constraint_group="iii_diagonal")


def test_triplet_edge_builder_adds_pairwise_edges_per_local_triple() -> None:
    H = np.zeros((1, 6), dtype=np.int8)

    graph = build_tanner_support_graph(
        H,
        include_check_nodes=False,
        include_support_nodes=False,
        constraint_group="iii_triplet_edges",
    )

    assert graph["constraint_group"] == "iii_triplet_edges"
    assert graph["constraint_nodes"] == []
    assert {tuple(edge) for edge in graph["edges"].tolist()} == {
        (0, 2),
        (0, 4),
        (2, 4),
        (1, 3),
        (1, 5),
        (3, 5),
    }


def test_pair_edge_builder_adds_one_edge_per_qubit_pair() -> None:
    H = np.zeros((1, 6), dtype=np.int8)

    graph = build_tanner_support_graph(
        H,
        include_check_nodes=False,
        include_support_nodes=False,
        constraint_group="ii_pair_edges",
        tb=2,
    )

    assert graph["constraint_group"] == "ii_pair_edges"
    assert graph["constraint_nodes"] == []
    assert {tuple(edge) for edge in graph["edges"].tolist()} == {
        (0, 3),
        (1, 4),
        (2, 5),
    }


def test_find_graph_automorphisms_tb3_defaults_to_triplet_edges(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    H = np.asarray([[1, 0, 0, 0, 1, 0]], dtype=np.int8)
    captured: dict[str, object] = {}

    def fake_find_automorphisms(checks: np.ndarray, **kwargs: object) -> dict[str, object]:
        kwargs["dump_vectors_sink"].rows = np.asarray([[1, 0, 0, 0, 1, 0]], dtype=np.int8)
        return {
            "status": "ok",
            "method": "fake-low-weight",
            "rows_v": 1,
            "cols": 6,
            "requested_threads": 0,
            "effective_threads": 1,
        }

    def fake_graph_backends(checks: np.ndarray, **kwargs: object) -> dict[str, object]:
        captured["constraint_group"] = kwargs["constraint_group"]
        captured["include_check_nodes"] = kwargs["include_check_nodes"]
        captured["include_support_nodes"] = kwargs["include_support_nodes"]
        return {
            "status": "ok",
            "order": "1",
            "generators": [],
            "graph": {"constraint_group": kwargs["constraint_group"]},
        }

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_impl", fake_find_automorphisms)
    monkeypatch.setattr(graph_finder, "run_tanner_graph_search", fake_graph_backends)

    payload = graph_finder.find_graph_automorphisms(
        H, tmp_dir=str(tmp_path), tb=3, max_vectors=1, trials=1, engine_options={"capture_generators": False}
    )

    assert captured["constraint_group"] == "iii_triplet_edges"
    assert captured["include_check_nodes"] is False
    assert captured["include_support_nodes"] is True
    assert payload["graph_constraint_group"] == "iii_triplet_edges"
    assert payload["constraint_group"] == "iii_triplet_edges"
    assert payload["graph"]["constraint_group"] == "iii_triplet_edges"
    assert payload["variable_order_validation_incomplete"] is True
    assert payload["validated_result"] is False
    assert payload["complete_code_automorphism_result"] is False


def test_direct_tanner_graph_backend_tb3_defaults_to_triplet_edges(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    def fake_search(n_vertices: int, edges: object, colors: object, **_kwargs: object) -> dict[str, object]:
        return {"status": "ok", "order": "1", "generators": [], "n_vertices": int(n_vertices), "n_edges": len(edges)}

    monkeypatch.setattr(gab, "run_nauty_automorphism", fake_search)
    monkeypatch.setattr(gab, "_native_graph_pipeline_enabled", lambda _vertices: False)

    payload = gab.run_tanner_graph_search(
        np.asarray([[1, 0, 0, 0, 1, 0]], dtype=np.int8),
        tb=3,
        capture_generators=False,
    )

    assert payload["graph"]["constraint_group"] == "iii_triplet_edges"
    assert payload["graph_constraint_group"] == "iii_triplet_edges"
    assert payload["constraint_group"] == "iii_triplet_edges"


def test_low_level_support_graph_defaults_to_codeword_supports_only() -> None:
    H = np.eye(4, dtype=np.int8)

    graph = build_tanner_support_graph(H, support_rows=H)

    assert graph["n_check_nodes"] == 0
    assert graph["n_support_nodes"] == 4


@pytest.mark.parametrize("backend", ["traces", "nauty"])
@pytest.mark.parametrize("group", ["ii_pair_edges", "ii_oriented_pair_edges"])
def test_the_tripled_route_refuses_pair_constraints(backend: str, group: str) -> None:
    # Pair constraints act on [X|Z] columns. On tripled columns the component enumeration under them fixed every
    # qubit's axes, and Z1, Z2 (order 8) was certified as a full code group of order 2.
    with pytest.raises(ValueError, match="qubit triples"):
        autkit.find_code_automorphisms(
            pauli_rows("ZI", "IZ"),
            kind="qpcm",
            backend=backend,
            threads=1,
            engine_options={"graph_constraint_group": group},
        )


@pytest.mark.parametrize("backend", ["traces", "nauty"])
@pytest.mark.parametrize("decompose", [True, False])
@pytest.mark.parametrize("group", ["iii_triplet_edges", "iii_wreath"])
def test_two_single_qubit_stabilizers_have_their_whole_group(backend: str, decompose: bool, group: str) -> None:
    # The swap and each qubit's X/Y exchange.
    result = autkit.find_code_automorphisms(
        pauli_rows("ZI", "IZ"),
        kind="qpcm",
        backend=backend,
        decompose=decompose,
        threads=1,
        engine_options={"graph_constraint_group": group},
    )
    assert result["automorphisms"]["order"] == "8"
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize("decompose", [True, False])
def test_a_graph_group_under_a_foreign_constraint_certifies_no_code_group(decompose: bool) -> None:
    from autkit.quantum.pauli_tableau import aut_encode_qpcm

    payload = graph_finder.find_graph_automorphisms(
        aut_encode_qpcm(pauli_rows("ZI", "IZ")),
        tb=3,
        constraint_group="ii_oriented_pair_edges",
        decompose=decompose,
        threads=1,
    )
    assert payload["complete_code_automorphism_result"] is False


def test_the_certificate_action_is_the_enumerated_constraints() -> None:
    from autkit.automorphism.certification import QUANTUM_FULL_GROUP_ACTION, quantum_search_action

    tripled = {"search_encoding": "qpcm", "tb": 3}
    assert quantum_search_action(tripled, 2)[0] == QUANTUM_FULL_GROUP_ACTION  # Desauto names no graph constraint
    assert quantum_search_action({**tripled, "graph_constraint_group": "iii_wreath"}, 2)[0] == QUANTUM_FULL_GROUP_ACTION
    action, _ = quantum_search_action({**tripled, "graph_constraint_group": "ii_oriented_pair_edges"}, 2)
    assert action == "ii_oriented_pair_edges-constrained"


def test_an_oriented_search_joins_no_seed_of_another_action() -> None:
    # The 30-qubit Y-repetition code is sampled (rank 29), so the search is joined with a defining-row seed, which is
    # the two-block group: under the oriented constraint it let 2^30 X/Z exchanges into a qubit-permutation group.
    import math

    n = 30
    rows = pauli_rows(*["I" * i + "YY" + "I" * (n - i - 2) for i in range(n - 1)])
    payload = graph_finder.find_graph_automorphisms(rows, tb=2, constraint_group="ii_oriented_pair_edges", threads=1)
    assert payload["order"] == str(math.factorial(n))
    assert all(int(image) < n for generator in payload["generators"] for image in generator[:n])
    assert (payload.get("seed_join") or {}).get("status") != "joined"
