"""A graph searched by the graph_aut helper is sized from its rows before it is built, and written in chunks."""

from __future__ import annotations

import itertools
import tempfile
import tracemalloc

import numpy as np
import pytest
from _test_paths import ROOT

from autkit._linalg.packing import PackedRows
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.bindings import _transport

pytestmark = pytest.mark.skipif(gab._graph_native("_graph_build_nb") is None, reason="graph builder not built")


def _support_rows(seed: int, rows: int, cols: int) -> np.ndarray:
    """Sparse rows with repeats and empty rows, so deduplication and the class cap both change the graph."""
    rng = np.random.default_rng(seed)
    out = (rng.random((rows, cols)) < rng.uniform(0.05, 0.4, (rows, 1))).astype(np.int8)
    out[rng.integers(0, rows, rows // 5)] = 0
    repeats = rng.integers(0, rows, rows // 3)
    out[repeats] = out[rng.integers(0, rows, repeats.size)]
    return out


@pytest.mark.parametrize("packed", [False, True])
def test_the_planned_graph_is_the_graph_the_builder_builds(packed: bool) -> None:
    cols = 12
    checks = np.random.default_rng(3).integers(0, 2, (5, cols), dtype=np.int8)
    for seed, dedup, cap, group, with_checks in itertools.product(
        range(3), (True, False), (0, 7, 40), ("none", "ii_pair_edges", "iii_triplet_edges", "iii_wreath"), (False, True)
    ):
        dense = _support_rows(seed, 60, cols)
        rows = PackedRows.from_dense(dense.view(np.uint8)) if packed else dense
        built = gab.build_tanner_support_graph(
            checks,
            support_rows=rows,
            include_check_nodes=with_checks,
            max_support_nodes=cap,
            dedup_supports=dedup,
            constraint_group=group,
            tb=3 if group.startswith("iii") else 2 if group.startswith("ii") else 1,
        )
        planned = gab._planned_tanner_graph(
            gab.as_bin_matrix(checks),
            gab._native_support_rows(rows),
            include_check_nodes=with_checks,
            include_support_nodes=True,
            max_support_nodes=cap,
            dedup_supports=dedup,
            constraint_group=group,
        )
        assert planned == (built["n_vertices"], built["n_edges"]), (seed, dedup, cap, group, with_checks)


@pytest.mark.parametrize("dedup", [True, False])
def test_the_planned_css_support_graph_is_the_graph_the_builder_builds(dedup: bool) -> None:
    cols = 20
    x, z = _support_rows(5, 50, cols), _support_rows(6, 30, cols)
    z_packed = gab._native_support_rows(PackedRows.from_dense(z.view(np.uint8)))
    built = dict(gab._graph_native("_graph_build_nb").build_css_support_graph(cols, x, z_packed, dedup, 1, 0.0))
    planned = gab._planned_css_support_graph(cols, x, z_packed, dedup_supports=dedup)
    assert planned == (built["n_vertices"], built["n_edges"])


@pytest.fixture
def small_budget(monkeypatch):
    """A 64 KB call budget with no helper floor; the builders and the helper must not run."""
    monkeypatch.setattr(_transport, "_call_memory_budget_bytes", lambda: 64 << 10)
    monkeypatch.setattr(_transport, "HELPER_MEMORY_FLOOR_BYTES", 0)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a graph past the budget was built or searched")

    monkeypatch.setattr(gab, "build_tanner_support_graph", refuse)
    monkeypatch.setattr(_transport, "run_captured_process", refuse)
    native = gab._graph_native("_graph_build_nb")
    monkeypatch.setattr(native, "build_css_support_graph", refuse)


def test_a_support_graph_past_the_budget_is_refused_before_it_is_built(small_budget) -> None:
    # 400 rows of weight 30 on 60 columns: 460 vertices and 12000 edges, 97848 bytes of helper input.
    rows = np.zeros((400, 60), dtype=np.int8)
    for index in range(400):
        rows[index, np.random.default_rng(index).choice(60, 30, replace=False)] = 1
    with pytest.raises(
        _transport.HelperMemoryLimitError,
        match=r"the graph search on 460 vertices and 12000 edges needs its input alone: 0 MB, above the call's "
        r"memory budget of 0 MB",
    ) as caught:
        gab.run_tanner_graph_search(np.zeros((1, 60), dtype=np.int8), support_rows=rows)
    assert caught.value.used_bytes == 4 * (2 + 460) + 8 * 12000
    with pytest.raises(_transport.HelperMemoryLimitError, match="460 vertices and 12000 edges"):
        gab.run_css_support_graph_search(60, rows, None)


def test_dense_nauty_past_the_budget_is_refused_with_its_matrix_bytes(monkeypatch) -> None:
    # 50,000 vertices: a 50000 x 50000 bit matrix of 3,125 16-bit set words per row, 312,500,000 bytes, against a
    # 256 MiB call budget. The helper is not started.
    monkeypatch.setattr(_transport, "_call_memory_budget_bytes", lambda: 256 << 20)
    monkeypatch.setattr(_transport, "HELPER_MEMORY_FLOOR_BYTES", 0)
    started: list[object] = []
    monkeypatch.setattr(_transport, "run_captured_process", lambda *args, **kwargs: started.append(args))
    n_vertices = 50_000
    with pytest.raises(
        _transport.HelperMemoryLimitError,
        match=r"dense nauty on 50000 vertices and 2 edges needs its input and 50000 x 50000 adjacency bit matrix",
    ) as caught:
        gab.run_nauty_automorphism(n_vertices, [(0, 2), (1, 2)], [0] * n_vertices, mode="dense")
    assert caught.value.used_bytes == 4 * (2 + n_vertices) + 8 * 2 + 312_500_000
    assert not started
    gab._refuse_dense_graph_over_budget(1_000, 2, 0)


def test_a_support_graph_within_the_budget_is_built(monkeypatch) -> None:
    # A 1 MB budget (the helper still gets its 64 MB floor) holds this graph's input.
    monkeypatch.setattr(_transport, "_call_memory_budget_bytes", lambda: 1 << 20)
    rows = _support_rows(9, 200, 40)
    result = gab.run_tanner_graph_search(np.zeros((1, 40), dtype=np.int8), support_rows=rows, capture_generators=False)
    assert result["status"] == "ok"


def test_the_streamed_graph_input_is_the_encoded_graph() -> None:
    # Out-of-range endpoints and self-loops are dropped, as the encoder drops them; chunks cut the edges anywhere.
    rng = np.random.default_rng(1)
    edges = rng.integers(-2, 40, (5000, 2))
    colors = rng.integers(0, 3, 37)
    kept, size = gab._graph_input_shape(37, edges)
    expected = gab._binary_graph_input(37, edges, colors)
    assert size == len(expected)
    for chunk in (1, 7, 4096, 1 << 20):
        with pytest.MonkeyPatch.context() as patch, tempfile.TemporaryFile() as out:
            patch.setattr(gab, "_GRAPH_INPUT_CHUNK_EDGES", chunk)
            gab._write_binary_graph_input(out, 37, edges, colors, kept)
            out.seek(0)
            assert out.read() == expected


def test_the_graph_input_is_written_without_a_copy_of_the_edges() -> None:
    # 4M edges are 32 MB of int32 pairs; encoding them whole held two more copies.
    n = 1 << 20
    edges = np.empty((4 << 20, 2), dtype=np.int32)
    edges[:, 0] = np.arange(4 << 20, dtype=np.int32) % n
    edges[:, 1] = (edges[:, 0] + 1) % n
    colors = np.zeros(n, dtype=np.int32)
    kept, size = gab._graph_input_shape(n, edges)
    assert kept == 4 << 20
    with tempfile.TemporaryFile() as out:
        tracemalloc.start()
        try:
            gab._write_binary_graph_input(out, n, edges, colors, kept)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert out.tell() == size
    assert peak < 16 << 20


def test_the_dense_matrix_size_uses_the_built_nauty_word_size() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert f"NAUTY_WORDSIZE ?= {gab.NAUTY_WORDSIZE}\n" in makefile
