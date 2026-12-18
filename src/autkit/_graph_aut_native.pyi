"""Typed surface for the optional native graph automorphism extension."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

_MatrixLike = npt.NDArray[Any]

def run_graph_automorphism(
    n_vertices: int,
    edges: npt.NDArray[np.int32],
    colors: npt.NDArray[np.int32],
    backend: str,
    mode: str,
    max_generators: int,
    time_limit_sec: float = ...,
) -> dict[str, Any]:
    """Run native graph automorphism search and return the result as a Python dict.

    This takes an already-built graph. `_graph_pipeline_native.run_graph_pipeline`
    fuses construction and search so a large edge list stays in native
    memory.

    Args:
        n_vertices: Vertex count.
        edges: C-contiguous `(E, 2)` int32 array of undirected 0-based
            `(u, v)` vertex-index pairs; duplicates collapse.
        colors: C-contiguous int32 array with one color class per vertex,
            length `n_vertices`. Vertices sharing a
            color are interchangeable; distinct colors partition the search and
            are what keep check and qubit vertices from mapping onto each other.
        backend: Engine selection. `"nauty"` is the only accepted value; anything
            else returns an error payload.
        mode: nauty algorithm, `"traces"` or `"dense"`.
        max_generators: Cap on returned permutation generators; `0` captures none.
        time_limit_sec: Wall-clock limit; `0` (the default) is unbounded. It bounds
            the wait for the shared solver lock and is checked before the search; a
            started search is not interrupted, so deadline-bounded callers search
            anything but a small graph in the killable `graph_aut` helper.

    Returns:
        `status` plus, on success, `backend`, `method`, `order`,
        `order_is_approx`, `n_vertices`, `n_edges`, `generators` and
        the `generators_validated`/`generators_rejected` counters. A
        failure reports `message` in place of the search fields; a call that
        reached `time_limit_sec` before searching has status `"timeout"`.

    Raises:
        TypeError: `edges` or `colors` is not an aligned C-contiguous int32 array of
            the stated shape.
        ValueError: An edge is not a pair, is a self-loop, or has an endpoint
            outside `0..n_vertices-1`.
    """
    ...

def run_css_support_graph_automorphism(
    cols: int,
    x_support_rows: _MatrixLike | None,
    z_support_rows: _MatrixLike | None,
    dedup_supports: bool = ...,
    backend: str = ...,
    mode: str = ...,
    max_generators: int = ...,
    threads: int = ...,
    time_limit_sec: float = ...,
) -> dict[str, Any]:
    """Build a 3-colored bipartite CSS support graph and run nauty/Traces in one call.

    Coordinate vertices `0..cols-1` receive color 0, `H_X` support vertices receive
    color 1, and `H_Z` support vertices receive color 2, so the coordinate
    restriction of the graph automorphism group is `Aut(H_X) & Aut(H_Z)`.

    Args:
        cols: Number of coordinate vertices (`n`).
        x_support_rows: Optional binary or packed `uint64` support rows for `H_X`.
        z_support_rows: Optional binary or packed `uint64` support rows for `H_Z`.
        dedup_supports: Drop duplicate support rows within each sector before building vertices.
        backend: Engine selection (`"nauty"`).
        mode: Nauty algorithm, `"traces"` or `"dense"`.
        max_generators: Cap on returned permutation generators; `0` captures none.
        threads: Threads for the parallel edge build; `0` uses the OpenMP default team size.
        time_limit_sec: Wall-clock limit of the build and the wait for the solver lock;
            `0` (the default) is unbounded. A started search is not interrupted.

    Returns:
        `status` plus `backend`, `method`, `order`, `order_is_approx`, `n_vertices`,
        `n_edges`, `n_variable_nodes`, `n_x_support_nodes`, `n_z_support_nodes`,
        `generators`, and validation counters; status `"timeout"` and `message`
        when `time_limit_sec` stopped it.
    """
    ...
