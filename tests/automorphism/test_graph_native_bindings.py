"""Native graph lane: the C++ Tanner/support graph builder (constraint-group spelling, a reference
graph), the fused pipeline against the two-step pipeline, and the killable `graph_aut` helper
against the in-process Traces search."""

from unittest import mock

import numpy as np
import pytest
from _code_fixtures import corpus

from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.bindings import _runtime as binding_runtime
from autkit.runtime._thread_budget import _resolve_worker_threads

_GRAPH_AUT = binding_runtime.resolve_cmd_path("graph_aut")
requires_graph_aut_helper = pytest.mark.skipif(
    not binding_runtime.has_executable(_GRAPH_AUT), reason="graph_aut helper not built"
)


def _n4k2() -> np.ndarray:
    return corpus("codetables/n4k2")["s"].astype(np.int8)


@requires_graph_aut_helper
def test_graph_aut_helper_matches_the_in_process_search() -> None:
    """The killable helper returns the group the in-process Traces search returns."""
    if getattr(gab, "_graph_aut_nb", None) is None:
        pytest.skip("native graph_aut module not built")
    G = _n4k2()
    graph = gab.build_tanner_support_graph(G, support_rows=G, include_check_nodes=True, include_support_nodes=True)
    common = dict(
        n_vertices=int(graph["n_vertices"]),
        edges=graph["edges"],
        colors=graph["colors"],
        capture_generators=True,
        max_generators=32,
        validate_generators=True,
    )
    native_aut = gab.run_nauty_automorphism(**common)
    helper_aut = gab.run_nauty_automorphism(**{**common, "graph_aut_bin": _GRAPH_AUT})
    assert (native_aut["binding_transport"], helper_aut["binding_transport"]) == ("nanobind", "subprocess")
    for key in ("order", "generator_count_parsed", "generators_rejected"):
        assert native_aut.get(key) == helper_aut.get(key), key


def test_fused_graph_pipeline_matches_two_step_build_and_search() -> None:
    if getattr(gab, "_graph_pipeline_nb", None) is None:
        pytest.skip("no _graph_pipeline_native module")
    G = _n4k2()
    common = dict(
        checks=G,
        support_rows=G,
        include_check_nodes=True,
        include_support_nodes=True,
        capture_generators=True,
        max_generators=32,
        validate_generators=True,
    )
    fused = gab.run_tanner_graph_search(**common)
    with mock.patch.object(gab, "_native_graph_pipeline_enabled", lambda _vertices: False):
        two_step = gab.run_tanner_graph_search(**common)
    assert (fused["graph_pipeline_transport"], two_step["graph_pipeline_transport"]) == ("nanobind-fused", "two-step")
    for result in (fused, two_step):
        assert result["binding_transport"] == "nanobind"
    for key in ("order", "n_vertices", "n_edges"):
        assert fused.get(key) == two_step.get(key), key
    for key in (
        "n_vertices",
        "n_edges",
        "n_variable_nodes",
        "n_check_nodes",
        "n_support_nodes",
        "support_nodes_class_cap_bypassed",
        "dropped_support_weight_classes",
        "recommended_nauty_mode",
    ):
        assert fused["graph"].get(key) == two_step["graph"].get(key), key


def _three_routes(**common: object) -> list[dict[str, object]]:
    """The fused pipeline, the in-process two-step route, and the two-step route through the helper."""
    fused = gab.run_tanner_graph_search(**common)
    with mock.patch.object(gab, "_native_graph_pipeline_enabled", lambda _vertices: False):
        separate = gab.run_tanner_graph_search(**common)
    helper = gab.run_tanner_graph_search(**common, graph_aut_bin=_GRAPH_AUT)
    return [fused, separate, helper]


@requires_graph_aut_helper
@pytest.mark.parametrize(
    "constraint_group,tb,n,expected_order,include_check_nodes,with_support",
    [
        ("none", 1, 4, "24", False, False),
        ("none", 1, 4, "24", True, True),
        ("ii_pair_edges", 2, 4, "8", True, False),
        ("ii_oriented_pair_edges", 2, 4, "2", True, False),
        ("iii_triplet_edges", 3, 6, "72", False, True),
        ("iii_wreath", 3, 6, "72", True, True),
    ],
)
def test_zero_row_graph_keeps_the_columns_on_every_route(
    constraint_group: str,
    tb: int,
    n: int,
    expected_order: str,
    include_check_nodes: bool,
    with_support: bool,
) -> None:
    """Empty presentations retain columns without adding a check vertex."""
    if any(getattr(gab, name, None) is None for name in ("_graph_build_nb", "_graph_aut_nb", "_graph_pipeline_nb")):
        pytest.skip("native graph extensions not built")
    checks = np.zeros((0, n), dtype=np.int8)
    support_rows = np.ones((1, n), dtype=np.int8) if with_support else None
    common = dict(
        checks=checks,
        support_rows=support_rows,
        include_check_nodes=include_check_nodes,
        include_support_nodes=with_support,
        constraint_group=constraint_group,
        tb=tb,
    )
    graph = gab.build_tanner_support_graph(**common)
    expected = _reference_graph(**common)
    for key in ("n_vertices", "colors", "edges", "variable_nodes", "check_nodes", "support_nodes", "constraint_nodes"):
        assert np.asarray(graph[key]).tolist() == np.asarray(expected[key]).tolist(), (key, graph, expected)
    assert graph["variable_nodes"] == list(range(n))
    assert graph["check_nodes"] == []
    # S_4, C_2 wr S_2, S_2 (both pairs move together, X with X) and S_3 wr S_2 are independent shape oracles.
    for actual in _three_routes(**common):
        assert actual["order"] == expected_order
        assert actual["n_vertices"] == expected["n_vertices"]
        assert actual["n_edges"] == len(expected["edges"])


@pytest.mark.parametrize("shape", [(0, 4), (3, 0)])
def test_degenerate_graph_matrix_dimensions(shape: tuple[int, int]) -> None:
    """A zero-row or zero-column check matrix keeps its columns and adds no check vertex."""
    graph = gab.build_tanner_support_graph(
        np.zeros(shape, dtype=np.int8), include_check_nodes=True, include_support_nodes=False
    )
    assert graph["n_variable_nodes"] == shape[1]
    assert graph["n_check_nodes"] == 0
    assert graph["n_vertices"] == shape[1]


@requires_graph_aut_helper
def test_zero_width_graph_has_the_trivial_group_on_every_route() -> None:
    if getattr(gab, "_graph_pipeline_nb", None) is None:
        pytest.skip("native graph pipeline not built")
    common = dict(
        checks=np.zeros((3, 0), dtype=np.int8),
        support_rows=np.zeros((2, 0), dtype=np.int8),
        include_check_nodes=True,
        include_support_nodes=True,
        constraint_group="none",
    )
    for actual in _three_routes(**common):
        assert actual["order"] == "1"
        assert actual["n_vertices"] == actual["n_edges"] == 0


_H8 = corpus("codetables/n8k4")["s"].astype(np.int8)
_H3 = np.asarray([[1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1]], dtype=np.int8)
_V3 = np.vstack([_H3, [[1, 1, 1, 1, 0, 0]]]).astype(np.int8)
_H2 = np.asarray([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
_V2 = np.vstack([_H2, np.ones((1, 8), dtype=np.int8)])


def _raw_build(checks: np.ndarray, constraint_group: str) -> dict:
    """The native builder called directly, below the Python constraint-group resolver."""
    if getattr(gab, "_graph_build_nb", None) is None:
        pytest.skip("native graph_build module not built")
    return dict(gab._graph_build_nb.build_graph(checks, None, False, True, 0, True, constraint_group, 1))


@pytest.mark.parametrize(
    ("checks", "spelling", "canonical"),
    [
        (_H8, "none", "none"),
        (_H8, "NONE", "none"),
        (_H3, "III_TRIPLET_EDGES", "iii_triplet_edges"),
        (_H3, "iii_wreath", "iii_wreath"),
        (_H3, "III_WREATH", "iii_wreath"),
        (_H2, "II_PAIR_EDGES", "ii_pair_edges"),
        (_H2, "II_ORIENTED_PAIR_EDGES", "ii_oriented_pair_edges"),
    ],
)
def test_graph_build_canonicalises_constraint_group_case(checks, spelling, canonical) -> None:
    payload = _raw_build(checks, spelling)
    assert (payload["status"], payload["constraint_group"]) == ("ok", canonical)


@pytest.mark.parametrize("spelling", ["auto", "off", "", " none", "none ", "iii_diagonal", "not-a-group"])
def test_graph_build_rejects_unknown_constraint_groups_generically(spelling) -> None:
    with pytest.raises(RuntimeError) as excinfo:
        _raw_build(_H8, spelling)
    assert str(excinfo.value) == (
        f"unsupported constraint group: {spelling} "
        "(expected none, ii_pair_edges, ii_oriented_pair_edges, iii_wreath, or iii_triplet_edges)"
    )


def _reference_graph(
    checks: np.ndarray,
    *,
    support_rows: np.ndarray | None = None,
    include_check_nodes: bool = False,
    include_support_nodes: bool = True,
    max_support_nodes: int = 0,
    dedup_supports: bool = True,
    constraint_group: str = "none",
    tb: int = 1,
) -> dict[str, object]:
    """An independent reference for the colored graph: variables, checks, supports, constraint vertices."""
    del tb
    m, n = checks.shape
    blocks = {"ii_pair_edges": 2, "ii_oriented_pair_edges": 2, "iii_triplet_edges": 3, "iii_wreath": 3}.get(
        constraint_group, 0
    )
    qubits = n // blocks if blocks else 0
    check_nodes = list(range(n, n + m)) if include_check_nodes else []
    supports: list[tuple[int, ...]] = []
    if include_support_nodes and support_rows is not None:
        for row in np.asarray(support_rows):
            support = tuple(int(j) for j in np.flatnonzero(row))
            if support and not (dedup_supports and support in supports):
                supports.append(support)
        if max_support_nodes and len(supports) > max_support_nodes:
            kept: list[tuple[int, ...]] = []
            for weight in sorted({len(s) for s in supports}):
                group = [s for s in supports if len(s) == weight]
                if kept and len(kept) + len(group) > max_support_nodes:
                    break
                kept.extend(group)
            supports = kept
    first_support = n + len(check_nodes)
    support_nodes = list(range(first_support, first_support + len(supports)))
    first_constraint = first_support + len(supports)
    constraint_nodes = (
        list(range(first_constraint, first_constraint + qubits)) if constraint_group == "iii_wreath" else []
    )
    # Oriented pairs give the second block's columns (the Z columns) a colour of their own.
    variable_colors = [0] * qubits + [4] * qubits if constraint_group == "ii_oriented_pair_edges" else [0] * n
    colors = variable_colors + [1] * len(check_nodes) + [2] * len(supports) + [3] * len(constraint_nodes)
    edges: set[tuple[int, int]] = set()
    for i, node in enumerate(check_nodes):
        edges.update((int(j), node) for j in np.flatnonzero(checks[i]))
    for support, node in zip(supports, support_nodes):
        edges.update((j, node) for j in support)
    for i in range(qubits):
        triple = [i + k * qubits for k in range(blocks)]
        if constraint_group == "iii_wreath":
            edges.update((j, constraint_nodes[i]) for j in triple)
        else:
            edges.update((a, b) for a in triple for b in triple if a < b)
    return {
        "n_vertices": len(colors),
        "colors": colors,
        "edges": sorted(edges),
        "variable_nodes": list(range(n)),
        "check_nodes": check_nodes,
        "support_nodes": support_nodes,
        "constraint_nodes": constraint_nodes,
    }


@pytest.mark.parametrize(
    ("case", "constraint_group", "tb"),
    [
        ("n8k4", "none", 1),
        ("tripled", "iii_wreath", 1),
        ("tripled", "iii_triplet_edges", 1),
        ("paired", "ii_pair_edges", 2),
        ("paired", "ii_oriented_pair_edges", 2),
    ],
)
def test_native_graph_build_matches_the_reference_graph(tmp_path, case, constraint_group, tb) -> None:
    if case == "n8k4":
        checks = _H8
        _, support = af.find_low_weight_codewords(
            _H8, tmp_dir=str(tmp_path), max_exhaustive_rows=1, max_vectors=2000, trials=300, seed=7, threads=2
        )
    else:
        checks, support = (_H3, _V3) if case == "tripled" else (_H2, _V2)
    common = dict(
        support_rows=support,
        include_check_nodes=True,
        include_support_nodes=True,
        max_support_nodes=256,
        dedup_supports=True,
        constraint_group=constraint_group,
        tb=tb,
    )
    reference = _reference_graph(checks, **common)
    native = gab.build_tanner_support_graph(checks, **common)
    for key in ("n_vertices", "colors", "edges", "check_nodes", "support_nodes", "constraint_nodes"):
        assert np.asarray(reference[key]).tolist() == np.asarray(native[key]).tolist(), key
    assert native["constraint_group"] == constraint_group
    assert int(native.get("omp_threads_used", 0)) >= 1


def test_graph_build_honours_threads() -> None:
    """The parallel edge build (>= 32768 edges) uses exactly the requested threads; 0 stays auto."""
    if getattr(gab, "_graph_build_nb", None) is None:
        pytest.skip("native graph_build module not built")
    rng = np.random.default_rng(1)
    common = dict(
        checks=(rng.random((40, 600)) < 0.5).astype(np.int8),
        support_rows=(rng.random((200, 600)) < 0.5).astype(np.int8),
        include_check_nodes=True,
    )
    serial = gab.build_tanner_support_graph(**common, threads=1)
    assert (serial["used_parallel_edge_build"], serial["omp_threads_used"]) == (False, 1)
    if serial["omp_enabled"] and _resolve_worker_threads(0) > 1:
        two = gab.build_tanner_support_graph(**common, threads=2)
        assert (two["used_parallel_edge_build"], two["omp_threads_used"]) == (True, 2)
        assert np.array_equal(two["edges"], serial["edges"])
    fused = gab.run_tanner_graph_search(**common, threads=1)
    assert (fused["graph"]["used_parallel_edge_build"], fused["graph"]["omp_threads_used"]) == (False, 1)


def _large_support_rows() -> np.ndarray:
    rng = np.random.default_rng(3)
    return np.ascontiguousarray(rng.integers(0, 2, size=(40000, 256), dtype=np.int8))


def test_native_graph_build_stops_at_its_time_limit() -> None:
    """Conversion and construction check the deadline and raise the module's TimeoutError subclass."""
    if getattr(gab, "_graph_build_nb", None) is None:
        pytest.skip("native graph build module not built")
    rows = _large_support_rows()
    checks = np.zeros((0, rows.shape[1]), dtype=np.int8)
    with pytest.raises(TimeoutError):
        gab._graph_build_nb.build_graph(checks, rows, False, True, 0, True, "none", 1, 1e-6)


def test_graph_build_under_an_expiring_call_deadline_raises_deadline_exceeded() -> None:
    if getattr(gab, "_graph_build_nb", None) is None:
        pytest.skip("native graph build module not built")
    rows = _large_support_rows()
    with mock.patch.object(gab, "remaining_sec", return_value=1e-6), pytest.raises(gab.DeadlineExceeded):
        gab.build_tanner_support_graph(rows[:1], support_rows=rows)


def test_a_small_graph_under_a_deadline_needs_no_helper() -> None:
    """Under a call deadline a graph within the in-process limit runs in process without the graph_aut helper."""
    if getattr(gab, "_graph_aut_nb", None) is None:
        pytest.skip("native graph_aut module not built")
    from autkit.runtime.deadline import call_deadline

    edges = [(i, (i + 1) % 6) for i in range(6)]
    with mock.patch.object(gab, "_resolve_executable", return_value=None), call_deadline(30.0):
        result = gab.run_nauty_automorphism(6, edges, [0] * 6)
    assert (result["status"], result["order"], result["binding_transport"]) == ("ok", "12", "nanobind")


@pytest.mark.parametrize("nauty_mode", ["traces", "dense"])
def test_css_support_graph_single_pass_matches_intersection(nauty_mode: str) -> None:
    """Single-pass 3-colored CSS support graph matches Aut(H_X) & Aut(H_Z)."""
    from autkit._linalg.gf2_rref import gf2_rank

    if getattr(gab, "_graph_pipeline_nb", None) is None and getattr(gab, "_graph_aut_nb", None) is None:
        pytest.skip("native graph modules not built")
    hx = np.array([[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 0, 1]], dtype=np.int8)
    hz = np.array([[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0]], dtype=np.int8)
    _, vx = af.find_low_weight_codewords(hx, max_exhaustive_rows=16, threads=1)
    _, vz = af.find_low_weight_codewords(hz, max_exhaustive_rows=16, threads=1)
    res = gab.run_css_support_graph_search(7, vx, vz, nauty_mode=nauty_mode, max_generators=32, threads=1)
    assert res["status"] == "ok"
    assert res["binding_transport"] == "nanobind"
    assert int(res["order"]) == 24
    assert res["generators"] and all(len(g) == 7 for g in res["generators"])
    for gen in res["generators"]:
        p = np.asarray(gen, dtype=np.int64)
        assert gf2_rank(np.vstack([hx, hx[:, p]])) == gf2_rank(hx)
        assert gf2_rank(np.vstack([hz, hz[:, p]])) == gf2_rank(hz)

    no_gens = gab.run_css_support_graph_search(
        7, vx, vz, nauty_mode=nauty_mode, max_generators=32, capture_generators=False, threads=1
    )
    assert int(no_gens["order"]) == 24
    assert no_gens["generators"] == []

    trunc = gab.run_css_support_graph_search(7, vx, vz, nauty_mode=nauty_mode, max_generators=1, threads=1)
    assert trunc["generators_possibly_truncated"] is True
    assert len(trunc["generators"]) == 1 and len(trunc["generators"][0]) == 7

    only_x = gab.run_css_support_graph_search(7, vx, None, nauty_mode=nauty_mode, max_generators=32, threads=1)
    assert int(only_x["order"]) == 168


def test_graph_native_bindings_thread_contract() -> None:
    """Native graph-build and graph-pipeline entrypoints accept threads >= -1 and reject threads < -1."""
    if getattr(gab, "_graph_build_nb", None) is None or getattr(gab, "_graph_pipeline_nb", None) is None:
        pytest.skip("native graph modules not built")
    checks = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.int8)
    for threads in (-1, 0, 1):
        built = dict(gab._graph_build_nb.build_graph(checks, None, True, False, 0, True, "none", threads, 0.0))
        assert built["status"] == "ok"
        css_built = dict(gab._graph_build_nb.build_css_support_graph(4, checks, checks, True, threads, 0.0))
        assert css_built["status"] == "ok"
        piped = dict(
            gab._graph_pipeline_nb.run_graph_pipeline(
                checks, None, True, False, 0, True, "none", "nauty", "traces", 16, threads, 0.0
            )
        )
        assert piped["status"] == "ok"
        css_piped = dict(
            gab._graph_pipeline_nb.run_css_support_graph_pipeline(
                4, checks, checks, True, "nauty", "traces", 16, threads, 0.0
            )
        )
        assert css_piped["status"] == "ok"
    with pytest.raises(ValueError, match="threads must be >= -1"):
        gab._graph_build_nb.build_graph(checks, None, True, False, 0, True, "none", -2, 0.0)
    with pytest.raises(ValueError, match="threads must be >= -1"):
        gab._graph_build_nb.build_css_support_graph(4, checks, checks, True, -2, 0.0)
    with pytest.raises(ValueError, match="threads must be >= -1"):
        gab._graph_pipeline_nb.run_graph_pipeline(
            checks, None, True, False, 0, True, "none", "nauty", "traces", 16, -2, 0.0
        )
    with pytest.raises(ValueError, match="threads must be >= -1"):
        gab._graph_pipeline_nb.run_css_support_graph_pipeline(4, checks, checks, True, "nauty", "traces", 16, -2, 0.0)
