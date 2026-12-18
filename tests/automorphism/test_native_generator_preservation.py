"""Generators returned by the native nauty runner (dense and Traces) are automorphisms of their
input graph: they preserve colours and edges, and the native runner reports them as validated."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import hamming_parity

from autkit.runtime._optional_imports import optional_native_package_module

_native = optional_native_package_module("autkit", "_graph_aut_native")
requires_graph_aut = pytest.mark.skipif(_native is None, reason="optional graph native extension is not built")


def _tanner_graph(checks: np.ndarray) -> tuple[int, list[tuple[int, int]], list[int]]:
    rows, cols = checks.shape
    edges = [(int(c), cols + int(r)) for r, c in zip(*np.nonzero(checks))]
    return cols + rows, edges, [0] * cols + [1] * rows


def _petersen() -> tuple[int, list[tuple[int, int]], list[int]]:
    outer = [(i, (i + 1) % 5) for i in range(5)]
    spokes = [(i, i + 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    return 10, outer + spokes + inner, [0] * 10


_GRAPHS = {
    "cycle": (6, [(i, (i + 1) % 6) for i in range(6)], [0] * 6),
    "petersen": _petersen(),
    "hamming-tanner": _tanner_graph(hamming_parity(3)),
    "hamming4-tanner": _tanner_graph(hamming_parity(4)),
}


@requires_graph_aut
@pytest.mark.parametrize("mode", ["dense", "traces"])
@pytest.mark.parametrize("name", tuple(_GRAPHS))
def test_solver_generators_preserve_colours_and_edges(name: str, mode: str) -> None:
    n, edges, colors = _GRAPHS[name]
    payload = dict(
        _native.run_graph_automorphism(
            n, np.asarray(edges, dtype=np.int32), np.asarray(colors, dtype=np.int32), "nauty", mode, 256
        )
    )
    assert payload["status"] == "ok"
    assert payload["generators"]
    assert payload["generators_validated"] is True
    assert payload["generators_rejected"] == 0
    edge_set = {frozenset(edge) for edge in edges}
    for generator in payload["generators"]:
        assert sorted(generator) == list(range(n))
        assert all(colors[generator[v]] == colors[v] for v in range(n))
        assert {frozenset((generator[a], generator[b])) for a, b in edges} == edge_set


@requires_graph_aut
def test_binding_takes_only_contiguous_int32_arrays() -> None:
    edges = np.asarray([(i, (i + 1) % 6) for i in range(6)], dtype=np.int32)
    colors = np.zeros(6, dtype=np.int32)
    assert _native.run_graph_automorphism(6, edges, colors, "nauty", "traces", 8)["order"] == "12"
    wide = np.zeros((12, 2), dtype=np.int32)
    wide[::2] = edges
    rejected = [
        (edges.astype(np.int64), colors),
        (edges.astype(np.float64), colors),
        (wide[::2], colors),
        (np.asfortranarray(edges), colors),
        (edges, colors.astype(np.int64)),
        (edges, colors.astype(np.float64)),
        (edges, np.zeros(12, dtype=np.int32)[::2]),
    ]
    for bad_edges, bad_colors in rejected:
        with pytest.raises(TypeError):
            _native.run_graph_automorphism(6, bad_edges, bad_colors, "nauty", "traces", 8)


def _unaligned_int32(values: np.ndarray) -> np.ndarray:
    """A C-contiguous int32 copy of `values` one byte past an int32 boundary."""
    raw = np.frombuffer(bytearray(values.size * 4 + 1), dtype=np.uint8)
    out = raw[1:].view(np.int32).reshape(values.shape)
    out[...] = values
    assert out.flags.c_contiguous and not out.flags.aligned
    return out


@requires_graph_aut
def test_binding_rejects_unaligned_arrays_and_the_wrapper_aligns_them() -> None:
    from autkit.automorphism import graph_automorphism_backends as backends

    edges = np.asarray([(i, (i + 1) % 6) for i in range(6)], dtype=np.int32)
    colors = np.zeros(6, dtype=np.int32)
    for bad_edges, bad_colors in ((_unaligned_int32(edges), colors), (edges, _unaligned_int32(colors))):
        with pytest.raises(TypeError, match="aligned"):
            _native.run_graph_automorphism(6, bad_edges, bad_colors, "nauty", "traces", 8)
    options = dict(backend="nauty", mode="traces", graph_aut_bin="graph_aut", capture_generators=True, max_generators=8)
    aligned, _ = backends._run_native_graph_automorphism(6, edges, colors, **options)
    unaligned, _ = backends._run_native_graph_automorphism(
        6, _unaligned_int32(edges), _unaligned_int32(colors), **options
    )
    assert unaligned == aligned and aligned["order"] == "12"
