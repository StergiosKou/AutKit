"""Typed surface for the optional native Tanner or support graph builder."""

from __future__ import annotations

from typing import Any

import numpy.typing as npt

_MatrixLike = npt.NDArray[Any]

def build_graph(
    checks: _MatrixLike,
    support_rows: _MatrixLike | None = ...,
    include_check_nodes: bool = ...,
    include_support_nodes: bool = ...,
    max_support_nodes: int = ...,
    dedup_supports: bool = ...,
    constraint_group: str = ...,
    threads: int = ...,
    time_limit_sec: float = ...,
) -> dict[str, Any]:
    """Build the native Tanner or support graph and return it as a Python dict.

    This returns the edge and color arrays to Python. When the graph is only
    an intermediate for a search, `_graph_pipeline_native.run_graph_pipeline`
    keeps it inside the extension.

    Args:
        checks: Binary check matrix with strict 0/1 values, passed without conversion.
            Its columns become the variable vertices.
        support_rows: Optional binary codeword rows whose supports become support vertices:
            an int8 0/1 matrix, or `uint64` rows packed little-endian (column
            `c` is bit `c % 64` of word `c // 64`). Default `None`.
        include_check_nodes: Add one vertex per check row. Default `False`.
        include_support_nodes: Add one vertex per retained support row. Default `True`.
        max_support_nodes: Cap on support vertices; `0` (the default) is unbounded. A weight
            class is admitted whole or dropped whole, so a class may exceed the
            cap -- reported as
            `support_nodes_class_cap_bypassed` with the dropped classes listed.
        dedup_supports: Drop duplicate support rows before building vertices. Default
            `True`.
        constraint_group: Canonical column-block constraint coloring: `"none"` (the
            default), `"ii_pair_edges"` for an `[X|Z]` layout,
            `"ii_oriented_pair_edges"` for the same pairs with the Z columns in
            their own colour (qubit permutations only), or
            `"iii_triplet_edges"`/`"iii_wreath"` for a tripled QPCM layout.
            This native surface expects the already-resolved spelling;
            `resolve_graph_constraint_group` resolves `"auto"` from the block layout.
        threads: Threads for the parallel edge build; `0` (the default) uses the
            OpenMP default team size.
        time_limit_sec: Seconds the conversion and construction may take; `0` (the
            default) is unbounded.

    Returns:
        `status`, `binding_transport`, the graph
        itself (`n_vertices`, `n_edges`, `edges` as an `(n_edges, 2)`
        int32 array of `(u, v)` pairs with `u < v`, `colors` as an
        `(n_vertices,)` int32 array; both arrays own their native buffers and
        are not JSON-serializable), the
        per-role vertex index ranges (`variable_nodes`, `check_nodes`,
        `support_nodes`, `constraint_nodes`) with their counts, the shape
        statistics (`edge_density`, `avg_degree`, `max_degree`,
        `recommended_nauty_mode`), `graph_build_sec`, and the OpenMP
        fields.

    Raises:
        GraphBuildTimeout: The build passed `time_limit_sec`.
    """
    ...

def build_css_support_graph(
    cols: int,
    x_support_rows: _MatrixLike | None,
    z_support_rows: _MatrixLike | None,
    dedup_supports: bool = ...,
    threads: int = ...,
    time_limit_sec: float = ...,
) -> dict[str, Any]:
    """Build the 3-colored bipartite CSS support graph and return it as a Python dict.

    The graph is the one `_graph_aut_native.run_css_support_graph_automorphism`
    searches in process: coordinate vertices `0..cols-1` have color 0, the
    `H_X` support vertices color 1 and the `H_Z` support vertices color 2. A
    deadline-bounded search of a large one runs in the killable helper instead.

    Args:
        cols: Coordinate count; negative values raise `ValueError`.
        x_support_rows: `H_X` support rows, int8 0/1 or packed little-endian `uint64`, or `None`.
        z_support_rows: `H_Z` support rows in the same layouts, or `None`.
        dedup_supports: Drop duplicate support rows of each side. Default `True`.
        threads: Threads for the parallel edge build; `0` (the default) uses the
            OpenMP default team size.
        time_limit_sec: Seconds the conversion and construction may take; `0` (the
            default) is unbounded.

    Returns:
        The `build_graph` payload: `edges`, `colors`, the role ranges (`check_nodes`
        holds the `H_X` and `support_nodes` the `H_Z` support vertices) and the
        shape statistics.

    Raises:
        GraphBuildTimeout: The build passed `time_limit_sec`.
    """
    ...

class GraphBuildTimeout(TimeoutError):
    """Graph conversion or construction passed its `time_limit_sec`."""
