"""Build support graphs and run Traces or dense nauty.

Wide searches under a deadline use a killable helper.
Results carry generator validation and order evidence.
"""

from __future__ import annotations

import operator
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from .._linalg.packing import PackedRows, bitwise_population_count
from ..bindings import _runtime as _binding_runtime
from ..bindings import _transport as _binding_transport
from ..matrix_io import as_bin_matrix
from ..runtime._optional_imports import optional_native_package_module
from ..runtime._thread_budget import _resolve_worker_threads
from ..runtime.deadline import IN_PROCESS_EXACT_MAX_DEGREE, DeadlineExceeded, helper_time_left, remaining_sec
from ..runtime.matrix_runtime_io import extract_last_json_object
from .leon_compat import order_to_text, parse_order_token_to_int
from .permutation_validation import validate_image_permutation

# The graph engines load on first use (a module attribute read, or `_graph_native` inside this module), so a
# Desauto-only call never pays for them. A test may replace an attribute; `_graph_native` reads it back.
_GRAPH_NATIVE_MODULES = {
    "_graph_aut_nb": "_graph_aut_native",
    "_graph_build_nb": "_graph_build_native",
    "_graph_pipeline_nb": "_graph_pipeline_native",
}


def _graph_native(name: str) -> Any:
    """The graph native module bound to `name`, loaded on first use (`None` when not built)."""
    module_globals = globals()
    if name not in module_globals:
        # Whichever binding lands first wins, so a replacement set while the module loaded is kept.
        module_globals.setdefault(name, optional_native_package_module(__package__, _GRAPH_NATIVE_MODULES[name]))
    return module_globals[name]


def __getattr__(name: str) -> Any:
    if name in _GRAPH_NATIVE_MODULES:
        return _graph_native(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_GRAPH_NATIVE_MODULES})


GRAPH_GENERATOR_CAP_UNLIMITED = 2**31 - 1
GRAPH_MAX_GENERATORS = -1
"""Default `max_generators` of the classical graph lanes (Traces and nauty): `-1`, every generator, as on Desauto.

A cap applies only when the caller asks for one: it shortens the returned list, and a cut list certifies no group.
"""


def graph_generator_cap(value: object) -> int:
    """Return the native generator-capture cap: `-1` is unlimited, `0` captures none."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("max_generators must be an integer, not bool")
    cap = operator.index(value)  # type: ignore[arg-type]
    if cap == -1:
        return GRAPH_GENERATOR_CAP_UNLIMITED
    if cap < 0:
        raise ValueError("max_generators must be -1 (unlimited) or a non-negative integer")
    return int(cap)


def _coerce_non_negative_int(value: object) -> int:
    """Return a deterministic non-negative integer for config sizing knobs."""
    value_i = int(value)
    return value_i if value_i > 0 else 0


def _coerce_int_list(value: object) -> list[int]:
    """Return integer-like entries from a payload sequence."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [int(item) for item in value if isinstance(item, (int, str))]


def _resolve_executable(path: str) -> str | None:
    p = str(path)
    if os.path.isabs(p) or os.path.sep in p:
        return p if os.path.isfile(p) and os.access(p, os.X_OK) else None
    return shutil.which(p)


def _resolve_graph_helper_path(
    path: str | None,
    *,
    tool: str,
    default: str,
) -> tuple[str, str, bool]:
    """Return requested spelling, resolved path, and whether the caller asserted it."""
    explicit = path is not None
    requested = str(path) if explicit else str(default)
    resolved = (
        _binding_runtime.resolve_explicit_cmd_path(requested)
        if explicit
        else _binding_runtime.resolve_cmd_path(requested)
    )
    if explicit:
        _binding_runtime.assert_executable_available(
            tool=str(tool),
            requested=requested,
            resolved=str(resolved),
        )
    return requested, str(resolved), bool(explicit)


def graph_search_in_process(vertices: int) -> bool:
    """Whether a graph search of this many vertices runs in process: size alone decides, timer or not.

    A larger graph is searched in the graph_aut helper, whose footprint the
    helper runner's memory watchdog bounds; an in-process search has no such
    bound. The helper is stopped at the call deadline. In process, a timer
    sets nauty's kill request, which dense nauty reads between search-tree
    nodes; a Traces search is never cut (nauty's Traces frees none of its
    search state when cut), so it runs to its end and the deadline is read
    before it starts and when it returns.
    """
    return int(vertices) <= IN_PROCESS_EXACT_MAX_DEGREE


def _native_graph_pipeline_enabled(vertices: int) -> bool:
    # A larger graph is built in process and searched by the helper.
    return _graph_native("_graph_pipeline_nb") is not None and graph_search_in_process(vertices)


_GRAPH_MEMORY_ADVICE = "pass timeout_sec, cap max_support_nodes, supply fewer rows, or use backend='desauto'"


def _support_row_count(rows: np.ndarray | None) -> int:
    """Rows of native support rows (int8 rows or packed `uint64` words): an upper bound on their graph vertices."""
    return 0 if rows is None or rows.ndim != 2 else int(rows.shape[0])


# Edge list or `(E, 2)` integer array.
GraphEdges = Sequence[tuple[int, int]] | np.ndarray


def _native_support_rows(rows: object) -> np.ndarray:
    """Support rows for the native builder, copied only when the layout requires it.

    Packed rows pass as their `uint64` words. An int8 or uint8 array passes
    as an int8 view; the builder rejects entries outside `{0, 1}`. Other
    inputs, sparse included, go through `as_bin_matrix`.
    """
    if isinstance(rows, PackedRows):
        return rows.words
    if isinstance(rows, np.ndarray) and rows.ndim == 2 and rows.dtype in (np.dtype(np.int8), np.dtype(np.uint8)):
        return np.ascontiguousarray(rows).view(np.int8)
    return as_bin_matrix(rows)


_INT32 = np.iinfo(np.int32)


def _valid_edges(edges: GraphEdges, n_vertices: int) -> np.ndarray:
    """Return the in-range, non-loop edges as an aligned C-contiguous `(E, 2)` int32 array.

    Endpoints are checked before narrowing; an aligned int32 array holding only
    such edges is returned without a copy.
    """
    e = np.asarray(edges)
    if e.dtype.kind not in "iu":
        e = e.astype(np.int64)
    e = e.reshape(-1, 2)
    n = int(n_vertices)
    keep = (e >= 0).all(axis=1) & (e < n).all(axis=1) & (e[:, 0] != e[:, 1])
    if not keep.all():
        e = e[keep]
    return np.require(e, dtype=np.int32, requirements=("C", "A"))


def _int32_colors(colors: Sequence[int] | np.ndarray, n_vertices: int) -> np.ndarray:
    """Return one aligned little-endian int32 color per vertex; out-of-range colors raise."""
    c = np.asarray(colors).ravel()
    if c.size != int(n_vertices):
        raise ValueError(f"colors length mismatch: expected {int(n_vertices)}, got {c.size}")
    if c.dtype.kind not in "iu":
        c = c.astype(np.int64)
    if c.size and (int(c.min()) < _INT32.min or int(c.max()) > _INT32.max):
        raise ValueError("graph colors must fit in int32")
    return np.require(c, dtype="<i4", requirements=("C", "A"))


def _binary_graph_input(n_vertices: int, edges: GraphEdges, colors: Sequence[int] | np.ndarray) -> bytes:
    """Encode a graph for `graph_aut --stdin-binary-graph`, dropping self-loops and out-of-range edges.

    The stream is little-endian int32: `n`, `m`, `n` colors, then `m` endpoint pairs.
    """
    n = int(n_vertices)
    if not 0 <= n <= _INT32.max:
        raise ValueError(f"vertex count {n} does not fit in int32")
    color_arr = _int32_colors(colors, n)
    e = _valid_edges(edges, n)
    header = np.array([n, e.shape[0]], dtype="<i4")
    return b"".join((header.tobytes(), color_arr.tobytes(), e.astype("<i4", copy=False).tobytes()))


# The constraints under which a graph's group is the code's group in the layout's own action: none on flat columns,
# the paired blocks of [X|Z] (with X/Z exchanges, or oriented to qubit permutations alone), the triples of
# [X|Z|X+Z]. Any other constraint gives the group of a different graph, a scoped result and never a code certificate.
CANONICAL_GRAPH_CONSTRAINTS: Mapping[int, frozenset[str]] = MappingProxyType(
    {
        1: frozenset({"none"}),
        2: frozenset({"ii_pair_edges", "ii_oriented_pair_edges"}),
        3: frozenset({"iii_triplet_edges", "iii_wreath"}),
    }
)


def graph_constraint_is_canonical(constraint_group: str, *, tb: int) -> bool:
    """Whether the graph group under `constraint_group` is a code group of the `tb` layout.

    See `CANONICAL_GRAPH_CONSTRAINTS`.
    """
    return str(constraint_group) in CANONICAL_GRAPH_CONSTRAINTS.get(int(tb), frozenset())


# Edges a chunk of the streamed graph input holds: 8 MB of int32 pairs, and as much again for its mask and copy.
_GRAPH_INPUT_CHUNK_EDGES = 1 << 20


def _edge_pairs(edges: GraphEdges) -> np.ndarray:
    """The edges as an `(E, 2)` integer array, a view of an integer array (a sequence of pairs is converted)."""
    e = np.asarray(edges)
    if e.dtype.kind not in "iu":
        e = e.astype(np.int64)
    return e.reshape(-1, 2)


def _valid_edge_mask(pairs: np.ndarray, n: int) -> np.ndarray:
    return (pairs >= 0).all(axis=1) & (pairs < n).all(axis=1) & (pairs[:, 0] != pairs[:, 1])


def _graph_input_shape(n_vertices: int, edges: GraphEdges) -> tuple[int, int]:
    """The edges `_binary_graph_input` keeps and its byte size, counted chunk by chunk without a copy of the edges."""
    pairs, n = _edge_pairs(edges), int(n_vertices)
    kept = 0
    for start in range(0, int(pairs.shape[0]), _GRAPH_INPUT_CHUNK_EDGES):
        kept += int(np.count_nonzero(_valid_edge_mask(pairs[start : start + _GRAPH_INPUT_CHUNK_EDGES], n)))
    return kept, 4 * (2 + n) + 8 * kept


def _write_binary_graph_input(
    out: Any, n_vertices: int, edges: GraphEdges, colors: Sequence[int] | np.ndarray, kept: int
) -> None:
    """Write `_binary_graph_input`'s stream to the binary file `out` in chunks of `_GRAPH_INPUT_CHUNK_EDGES` edges.

    `kept` is the edge count `_graph_input_shape` found, written in the header before the edges.
    """
    n = int(n_vertices)
    if not 0 <= n <= _INT32.max:
        raise ValueError(f"vertex count {n} does not fit in int32")
    out.write(np.array([n, int(kept)], dtype="<i4").data)
    out.write(_int32_colors(colors, n).data)
    pairs = _edge_pairs(edges)
    for start in range(0, int(pairs.shape[0]), _GRAPH_INPUT_CHUNK_EDGES):
        chunk = pairs[start : start + _GRAPH_INPUT_CHUNK_EDGES]
        keep = _valid_edge_mask(chunk, n)
        if not keep.all():
            chunk = chunk[keep]
        out.write(np.ascontiguousarray(chunk, dtype="<i4").data)
        remaining_sec()  # writing a large graph counts against the call deadline


def _support_row_shapes(rows: np.ndarray | None, *, dedup: bool) -> np.ndarray:
    """The weights of the supports the native builder keeps of `rows` (int8 rows or packed `uint64` words), before
    a class cap, in input order.

    The builder drops empty supports and, with `dedup`, keeps the first of each other one; rows are compared here by
    a 64-bit hash, so the count can only fall short (two supports sharing a hash count once). Rows are read in chunks
    of about 8 MB.
    """
    if rows is None or rows.ndim != 2 or rows.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    packed = rows.dtype == np.dtype(np.uint64)
    step = max(1, (8 << 20) // max(1, int(rows.shape[1]) * int(rows.dtype.itemsize)))
    weights = np.empty(int(rows.shape[0]), dtype=np.int64)
    hashes = np.empty(int(rows.shape[0]), dtype=np.uint64) if dedup else None
    with np.errstate(over="ignore"):
        for start in range(0, int(rows.shape[0]), step):
            chunk = rows[start : start + step]
            if packed:
                words = chunk
                weights[start : start + len(chunk)] = bitwise_population_count(words).sum(axis=1, dtype=np.int64)
            else:
                weights[start : start + len(chunk)] = np.count_nonzero(chunk, axis=1)
                if hashes is None:
                    continue
                bits = np.packbits(chunk != 0, axis=1, bitorder="little")
                pad = (-int(bits.shape[1])) % 8
                if pad:
                    bits = np.pad(bits, ((0, 0), (0, pad)))
                words = np.ascontiguousarray(bits).view(np.uint64)
            if hashes is not None:
                h = np.full(len(chunk), 0xCBF29CE484222325, dtype=np.uint64)
                for column in range(int(words.shape[1])):
                    h ^= words[:, column]
                    h *= np.uint64(0x100000001B3)
                    h ^= h >> np.uint64(29)
                hashes[start : start + len(chunk)] = h
    nonempty = np.flatnonzero(weights > 0)
    if hashes is None:
        return weights[nonempty]
    _unique, first = np.unique(hashes[nonempty], return_index=True)
    return weights[nonempty[np.sort(first)]]


def _capped_support_weights(weights: np.ndarray, max_support_nodes: int) -> np.ndarray:
    """The weights the builder's class-atomic cap keeps: lightest classes first while they fit, the lightest always."""
    cap = int(max_support_nodes)
    if cap <= 0 or int(weights.size) <= cap:
        return weights
    values, counts = np.unique(weights, return_counts=True)
    kept = 0
    keep_below = int(values[-1]) + 1
    for value, count in zip(values.tolist(), counts.tolist(), strict=True):
        if kept and kept + int(count) > cap:
            keep_below = int(value)
            break
        kept += int(count)
    return weights[weights < keep_below]


def _planned_tanner_graph(
    checks: np.ndarray,
    native_support: np.ndarray | None,
    *,
    include_check_nodes: bool,
    include_support_nodes: bool,
    max_support_nodes: int,
    dedup_supports: bool,
    constraint_group: str,
) -> tuple[int, int]:
    """The vertices and edges `build_tanner_support_graph` would build, from the rows alone (`_support_row_shapes`)."""
    n = int(checks.shape[1])
    weights = (
        _capped_support_weights(_support_row_shapes(native_support, dedup=dedup_supports), max_support_nodes)
        if include_support_nodes and n
        else np.zeros(0, dtype=np.int64)
    )
    vertices = n + int(weights.size)
    edges = int(weights.sum())
    if include_check_nodes and n:
        vertices += int(checks.shape[0])
        edges += sum(
            int(np.count_nonzero(checks[start : start + 4096])) for start in range(0, int(checks.shape[0]), 4096)
        )
    if constraint_group == "iii_wreath":
        vertices += n // 3
    if constraint_group.startswith("iii_"):
        edges += 3 * (n // 3)
    elif constraint_group.startswith("ii_"):
        edges += n // 2
    return vertices, edges


def _planned_css_support_graph(
    n_cols: int, native_x: np.ndarray | None, native_z: np.ndarray | None, *, dedup_supports: bool
) -> tuple[int, int]:
    """The vertices and edges `build_css_support_graph` would build, from the rows alone (`_support_row_shapes`)."""
    if int(n_cols) == 0:
        return 0, 0
    sides = [_support_row_shapes(rows, dedup=dedup_supports) for rows in (native_x, native_z)]
    return int(n_cols) + sum(int(side.size) for side in sides), sum(int(side.sum()) for side in sides)


def _refuse_graph_input_over_budget(n_vertices: int, n_edges: int, input_bytes: int) -> None:
    """Raise `HelperMemoryLimitError` when a graph's helper input alone passes the call's helper limit."""
    budget = _binding_transport._call_memory_budget_bytes()
    limit = _binding_transport.helper_memory_limit_bytes(budget)
    if limit <= 0 or int(input_bytes) <= limit:
        return
    raise _binding_transport.HelperMemoryLimitError(
        _binding_transport.helper_memory_message(
            f"the graph search on {int(n_vertices)} vertices and {int(n_edges)} edges needs its input alone",
            int(input_bytes),
            limit,
            _GRAPH_MEMORY_ADVICE,
            budget_bytes=budget,
        ),
        int(input_bytes),
        budget,
        limit,
    )


# Bits per nauty set word: the Makefile's NAUTY_WORDSIZE, with which the graph helper is built.
NAUTY_WORDSIZE = 16


def _dense_graph_bytes(n_vertices: int) -> int:
    """Bytes of dense nauty's adjacency matrix on `n_vertices`: one row of set words per vertex."""
    return int(n_vertices) * (-(-int(n_vertices) // NAUTY_WORDSIZE)) * (NAUTY_WORDSIZE // 8)


def _refuse_dense_graph_over_budget(n_vertices: int, n_edges: int, input_bytes: int) -> None:
    """Raise `HelperMemoryLimitError` when dense nauty's matrix and the input pass the call's helper limit."""
    budget = _binding_transport._call_memory_budget_bytes()
    limit = _binding_transport.helper_memory_limit_bytes(budget)
    needed = int(input_bytes) + _dense_graph_bytes(n_vertices)
    if limit <= 0 or needed <= limit:
        return
    raise _binding_transport.HelperMemoryLimitError(
        _binding_transport.helper_memory_message(
            f"dense nauty on {int(n_vertices)} vertices and {int(n_edges)} edges needs its input and "
            f"{int(n_vertices)} x {int(n_vertices)} adjacency bit matrix",
            needed,
            limit,
            "use mode='traces'",
            budget_bytes=budget,
        ),
        needed,
        budget,
        limit,
    )


def resolve_graph_constraint_group(
    constraint_group: str | None,
    *,
    tb: int = 1,
    n_cols: int | None = None,
) -> str:
    """Return the canonical graph constraint selector.

    `auto` resolves to `iii_triplet_edges` for tb=3/QPCM graphs, to
    `ii_pair_edges` for tb=2/paired graphs, and to `none` at tb=1. Disabling
    constraints (`none`) is rejected for tb=3/QPCM graphs, where
    `iii_wreath` is the only selectable alternative, and for tb=2/paired
    graphs, where `ii_pair_edges` is the default. `ii_oriented_pair_edges`
    keeps the same pairs and gives the second block's columns a colour of
    their own, so the action is one permutation `p ⊕ p` of both blocks.
    """
    s = "auto" if constraint_group is None else str(constraint_group)
    tripled_layout = int(tb) == 3
    paired_layout = int(tb) == 2
    if s == "none":
        if tripled_layout:
            raise ValueError(
                f"constraint_group={s!r} cannot disable three-block constraints for tb=3/QPCM graphs; "
                "choose iii_triplet_edges (default) or iii_wreath"
            )
        if paired_layout:
            raise ValueError(
                f"constraint_group={s!r} cannot disable two-block constraints for tb=2/paired graphs; "
                "use ii_pair_edges (default)"
            )
        resolved = "none"
    elif s == "auto":
        if tripled_layout:
            resolved = "iii_triplet_edges"
        elif paired_layout:
            resolved = "ii_pair_edges"
        else:
            resolved = "none"
    elif s == "ii_pair_edges":
        resolved = "ii_pair_edges"
    elif s == "ii_oriented_pair_edges":
        resolved = "ii_oriented_pair_edges"
    elif s == "iii_wreath":
        resolved = "iii_wreath"
    elif s == "iii_triplet_edges":
        resolved = "iii_triplet_edges"
    else:
        raise ValueError(
            f"unsupported constraint_group={s!r}; expected none, auto, ii_pair_edges, ii_oriented_pair_edges, "
            "iii_wreath, or iii_triplet_edges"
        )
    if n_cols is not None:
        if resolved.startswith("iii_") and int(n_cols) % 3 != 0:
            raise ValueError(f"constraint_group={resolved!r} requires variable count divisible by 3, got {int(n_cols)}")
        if resolved.startswith("ii_") and int(n_cols) % 2 != 0:
            raise ValueError(f"constraint_group={resolved!r} requires variable count divisible by 2, got {int(n_cols)}")
    return resolved


def build_tanner_support_graph(
    checks: np.ndarray,
    *,
    support_rows: np.ndarray | PackedRows | None = None,
    include_check_nodes: bool = False,
    include_support_nodes: bool = True,
    max_support_nodes: int = 0,
    dedup_supports: bool = True,
    constraint_group: str = "auto",
    tb: int = 1,
    threads: int = 0,
) -> dict[str, object]:
    """Build a colored Tanner or support graph with the native builder.

    Vertex color classes: 0 variable nodes (code coordinates), 1 check
    nodes, 2 support nodes (one per support row), 3 triple-center
    constraint nodes for `iii_wreath`, 4 the second block's variable nodes
    under `ii_oriented_pair_edges`. `edges` is an `(E, 2)` and `colors`
    an `(n_vertices,)` int32 array. `max_support_nodes` caps the support
    nodes by dropping whole heaviest weight classes. `threads` bounds the
    parallel edge build (`0` = auto, `-1` = all hardware threads).

    `constraint_group` accepts `auto` (`iii_triplet_edges` at tb=3,
    `ii_pair_edges` at tb=2, `none` at tb=1), `ii_pair_edges`,
    `ii_oriented_pair_edges` (tb=2), `iii_wreath`, `iii_triplet_edges`, and
    `none` (tb=1 only; explicit `none` is rejected at tb=2, where
    `ii_pair_edges` is the default, and at tb=3, where `iii_wreath` is the
    only alternative). `iii_triplet_edges` adds pairwise edges inside each
    local three-block coordinate triplet and `ii_pair_edges` one edge per
    same-qubit pair `(i, n_qubits + i)`; `ii_oriented_pair_edges` adds the
    same edges and colours the second block apart. None creates vertices.
    """
    shape = getattr(checks, "shape", None)
    n_cols = (
        int(shape[1])
        if isinstance(shape, tuple) and len(shape) == 2
        else (int(np.asarray(checks).shape[1]) if np.asarray(checks).ndim == 2 else None)
    )
    cg = resolve_graph_constraint_group(
        constraint_group,
        tb=int(tb),
        n_cols=n_cols,
    )
    if _graph_native("_graph_build_nb") is None:
        raise ImportError(f"autkit._graph_build_native is not built; {_binding_runtime.NATIVE_REBUILD_HINT}")
    matrix = as_bin_matrix(checks)
    native_support = None if support_rows is None else _native_support_rows(support_rows)
    try:
        return dict(
            _graph_native("_graph_build_nb").build_graph(
                matrix,
                native_support,
                bool(include_check_nodes),
                bool(include_support_nodes),
                _coerce_non_negative_int(max_support_nodes),
                bool(dedup_supports),
                str(cg),
                _resolve_worker_threads(threads),
                # The native build checks the call deadline in its conversion,
                # edge and sorting loops; 0 means no deadline.
                remaining_sec() or 0.0,
            )
        )
    except TimeoutError as ex:
        raise DeadlineExceeded("graph construction hit the call deadline") from ex


def _order_token_to_int_str(tok: str) -> str:
    return order_to_text(parse_order_token_to_int(tok))


def _normalize_order_token(tok: object, *, assume_approx: bool = False) -> tuple[str, bool]:
    text = str(tok).strip()
    # Keep explicit approx state from payload while still inferring from scientific
    # or decimal-token formatting.
    order_is_approx = bool(assume_approx) or _order_token_looks_approx(text)
    if not text:
        return "", order_is_approx
    try:
        return _order_token_to_int_str(text), order_is_approx
    except Exception as error:
        from decimal import InvalidOperation  # the decimal module loads only for an unparsable token

        if not isinstance(error, (InvalidOperation, ValueError)):
            raise
        return text, order_is_approx or _order_token_looks_approx(text)


def _strict_generator_rows(
    raw_generators: object,
    *,
    degree: int,
    max_generators: int,
) -> tuple[list[list[int]], int]:
    """Validate raw backend rows before any integer conversion."""
    gens: list[list[int]] = []
    rejected = 0
    if not isinstance(raw_generators, (list, tuple)):
        return gens, rejected
    limit = graph_generator_cap(max_generators)
    if limit == 0:
        return [], 0
    for index, raw_generator in enumerate(raw_generators):
        remaining_sec()
        try:
            generator = validate_image_permutation(
                raw_generator,
                int(degree),
                name=f"native graph generator {index}",
            )
        except (TypeError, ValueError):
            rejected += 1
            continue
        gens.append(generator.tolist())
    if limit > 0 and len(gens) > limit:
        gens = gens[:limit]
    return gens, rejected


def _in_process_generator_rows(raw_generators: object, *, max_generators: int) -> list[list[int]]:
    """Generator rows from the in-process nauty/Traces call, which validated them natively."""
    if not isinstance(raw_generators, (list, tuple)):
        return []
    limit = graph_generator_cap(max_generators)
    if limit == 0:
        return []
    rows = raw_generators[:limit] if limit < GRAPH_GENERATOR_CAP_UNLIMITED else raw_generators
    return [[int(image) for image in row] for row in rows]


def _generators_possibly_truncated(
    *,
    capture_generators: bool,
    max_generators: int,
    kept: int,
    rejected: int,
    order: str,
    order_is_approx: bool,
) -> bool:
    """Whether the returned generator list may omit generators of the reported group."""
    gen_cap = graph_generator_cap(max_generators) if capture_generators else 0
    nontrivial = bool(order_is_approx or str(order).strip() != "1")
    if gen_cap == 0:
        return nontrivial
    if kept == 0 and nontrivial:
        return True
    return bool(rejected > 0 or kept + rejected >= gen_cap)


def _perm_group_order_from_generators(
    gens: Sequence[Sequence[int]],
    degree: int,
    *,
    max_work: int | None = None,
    max_permutation_entries: int | None = None,
) -> tuple[int, bool]:
    """Compute a changed/projected subgroup's order in the native engine.

    Complete exact backend groups already carry their order and do not need
    this operation. When a new subgroup does need it, C++ runs with the GIL
    released, bounded by the call deadline. A resource-limited result is only
    a lower bound; there is no Python group-algorithm fallback or arbitrary
    group-order ceiling.
    """
    if len(gens) == 0:
        return 1, False
    work_limit = (1 << 64) - 1 if max_work is None else max_work
    entry_limit = (1 << 64) - 1 if max_permutation_entries is None else max_permutation_entries
    if degree > entry_limit or len(gens) * degree > entry_limit:
        return 1, True
    native = _graph_native("_graph_pipeline_nb")
    if native is None or not hasattr(native, "run_permutation_group_order"):
        raise RuntimeError(
            f"subgroup order calculation requires the native graph binding; {_binding_runtime.NATIVE_REBUILD_HINT}"
        )
    payload = native.run_permutation_group_order(gens, degree, work_limit, entry_limit, remaining_sec() or 0.0)
    if isinstance(payload, dict) and payload.get("timed_out") is True:
        raise DeadlineExceeded("group order computation reached the call deadline")
    order_text = payload.get("order") if isinstance(payload, dict) else None
    capped = payload.get("capped") if isinstance(payload, dict) else None
    if not isinstance(order_text, str) or not order_text.isdecimal() or type(capped) is not bool:
        raise RuntimeError("native permutation-group order returned an invalid payload")
    order = int(order_text)
    if order < 1:
        raise RuntimeError("native permutation-group order must be positive")
    return order, capped


def _project_generators_to_coordinates(
    raw_generators: Sequence[Sequence[int]],
    cols: int,
) -> list[list[int]]:
    identity = list(range(int(cols)))
    image: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for generator in raw_generators:
        remaining_sec()
        row = tuple(int(x) for x in list(generator)[: int(cols)])
        if list(row) != identity and row not in seen:
            seen.add(row)
            image.append(list(row))
    return image


def project_graph_payload_to_coordinates(payload: dict[str, object], cols: int) -> dict[str, object]:
    """Replace the graph-group generators and order by their image on the code coordinates.

    A graph with extra vertices (check nodes, auxiliary or support nodes) can
    have automorphisms that fix every coordinate, so its order overstates the
    coordinate group. The complete generator set is restricted to the first
    `cols` vertices, deduplicated, and the image group's order is computed
    exactly. The graph's own order is kept as `graph_order_raw`. A failed
    search or an incomplete generator capture is returned unchanged.
    """
    raw_generators = payload.get("generators")
    if (
        str(payload.get("status", "ok") or "ok").lower() != "ok"
        or not isinstance(raw_generators, list)
        or bool(payload.get("generators_possibly_truncated"))
    ):
        return payload
    image = _project_generators_to_coordinates(raw_generators, int(cols))
    order, capped = _perm_group_order_from_generators(image, int(cols))
    out = dict(payload)
    out["graph_order_raw"] = payload.get("order")
    out["generators"] = image
    out["generator_count_parsed"] = len(image)
    out["order"] = str(order)
    out["order_basis"] = "coordinate-image-generators"
    out["order_recomputation_capped"] = bool(capped)
    # The image group's order is exact unless the computation stopped at a
    # resource limit, whatever precision the graph's own order token had.
    out["order_is_approx"] = bool(capped)
    return out


_GRAPH_ORDER_RECOMPUTE_MAX_WORK = 2_000_000
_GRAPH_ORDER_RECOMPUTE_MAX_PERMUTATION_ENTRIES = 1_000_000


def _finalize_graph_order(
    order_raw: object,
    *,
    assume_approx: bool,
    generators: Sequence[Sequence[int]],
    generators_rejected: int,
    n_vertices: int,
    capture_generators: bool,
    max_generators: int,
    recompute_exact_order: bool,
) -> tuple[str, bool, str, bool, bool, bool]:
    """Normalize a backend order token, detect truncation, and recompute exact order when valid."""
    order, order_is_approx = _normalize_order_token(order_raw, assume_approx=bool(assume_approx))
    order_basis = "backend-token"
    order_recomputation_attempted = False
    order_recomputation_capped = False
    generators_possibly_truncated = _generators_possibly_truncated(
        capture_generators=bool(capture_generators),
        max_generators=max_generators,
        kept=len(generators),
        rejected=generators_rejected,
        order=str(order),
        order_is_approx=bool(order_is_approx),
    )
    if (
        recompute_exact_order
        and order_is_approx
        and generators
        and generators_rejected == 0
        and not generators_possibly_truncated
    ):
        order_recomputation_attempted = True
        exact_order, capped = _perm_group_order_from_generators(
            generators,
            int(n_vertices),
            max_work=_GRAPH_ORDER_RECOMPUTE_MAX_WORK,
            max_permutation_entries=_GRAPH_ORDER_RECOMPUTE_MAX_PERMUTATION_ENTRIES,
        )
        order_recomputation_capped = bool(capped)
        if not capped:
            order = str(int(exact_order))
            order_is_approx = False
            order_basis = "generators"
        else:
            order_basis = "backend-token-recompute-capped"
    elif order_is_approx and generators_rejected:
        order_basis = "backend-token-generators-rejected"
    elif order_is_approx and not recompute_exact_order:
        order_basis = "backend-token-not-recomputed"
    return (
        str(order),
        bool(order_is_approx),
        order_basis,
        order_recomputation_attempted,
        order_recomputation_capped,
        bool(generators_possibly_truncated),
    )


def _native_graph_automorphism_result(
    *,
    payload: dict[str, object],
    in_process: bool,
    n_vertices: int,
    edges: GraphEdges,
    colors: Sequence[int],
    method: str,
    backend_impl: str,
    capture_generators: bool,
    max_generators: int,
    validate_generators: bool,
    recompute_exact_order: bool,
) -> dict[str, object]:
    gens: list[list[int]] = []
    structurally_rejected = 0
    # Only the in-process call's own validation is trusted. Output from the
    # helper process is untrusted whatever its JSON claims.
    native_validated = in_process and payload.get("generators_validated") is True
    python_validated = not native_validated and (bool(validate_generators) or not in_process)
    if capture_generators and native_validated:
        gens = _in_process_generator_rows(payload.get("generators", []), max_generators=max_generators)
    elif capture_generators:
        gens, structurally_rejected = _strict_generator_rows(
            payload.get("generators", []),
            degree=int(n_vertices),
            max_generators=graph_generator_cap(max_generators),
        )
    rejected = int(structurally_rejected)
    if native_validated:
        rejected += int(payload.get("generators_rejected", 0) or 0)
    elif python_validated and gens:
        gens, semantic_rejected = _validate_generators(int(n_vertices), edges, colors, gens, already_validated=True)
        rejected += int(semantic_rejected)
    # nauty's grpsize is double-based, so very large orders arrive as
    # approximate tokens. When
    # the full generator set was captured, the exact order is recomputed from
    # the generators; when capture hit the max_generators cap, the generator
    # closure is only a lower bound and the token is left in place.
    (
        order,
        order_is_approx,
        order_basis,
        order_recomputation_attempted,
        order_recomputation_capped,
        generators_possibly_truncated,
    ) = _finalize_graph_order(
        payload.get("order", ""),
        assume_approx=bool(payload.get("order_is_approx", False)),
        generators=gens,
        generators_rejected=rejected,
        n_vertices=int(n_vertices),
        capture_generators=bool(capture_generators),
        max_generators=max_generators,
        recompute_exact_order=bool(recompute_exact_order),
    )
    return {
        "status": "ok",
        "method": str(method),
        "backend_impl": str(backend_impl),
        "binding_transport": "nanobind" if in_process else "subprocess",
        "order": order,
        "n_vertices": int(n_vertices),
        "n_edges": int(len(edges)),
        "generator_count_parsed": int(len(gens)),
        "generators": gens,
        "generators_rejected": int(rejected),
        "order_is_approx": order_is_approx,
        "order_basis": order_basis,
        "order_recomputation_attempted": order_recomputation_attempted,
        "order_recomputation_capped": order_recomputation_capped,
        "generators_possibly_truncated": generators_possibly_truncated,
        "generators_validated": bool(native_validated or python_validated),
        "generator_validation_basis": "native" if native_validated else "python" if python_validated else "none",
    }


def _order_token_looks_approx(tok: object) -> bool:
    text = str(tok).strip().lower()
    return any(ch in text for ch in (".", "e"))


def _validate_generators(
    n_vertices: int,
    edges: GraphEdges,
    colors: Sequence[int] | np.ndarray,
    generators: Sequence[Sequence[int]],
    *,
    already_validated: bool = False,
) -> tuple[list[list[int]], int]:
    n = int(n_vertices)
    color_arr = np.asarray(colors, dtype=np.int64).ravel()
    if color_arr.size != n:
        return ([], 0)
    e = _valid_edges(edges, n).astype(np.int64)
    low = np.minimum(e[:, 0], e[:, 1])
    high = np.maximum(e[:, 0], e[:, 1])
    del e
    # Distinct edge keys low * n + high, sorted with their endpoints (the
    # native graph builder emits them sorted and distinct, which skips the sort).
    keys = low * n + high
    if keys.size > 1 and not bool(np.all(keys[1:] > keys[:-1])):
        keys = np.unique(keys)
        low, high = np.divmod(keys, n)
    remaining_sec()
    identity = np.arange(n, dtype=np.int64)
    valid: list[list[int]] = []
    rejected = 0
    for index, g in enumerate(generators):
        remaining_sec()  # validation of a large generator set counts against the call deadline
        if already_validated:
            p = np.asarray(g, dtype=np.int64)
        else:
            try:
                p = validate_image_permutation(g, n, name=f"graph permutation generator {index}")
            except (TypeError, ValueError):
                rejected += 1
                continue
        if not np.array_equal(color_arr, color_arr[p]):
            rejected += 1
            continue
        # The moved vertices form a p-invariant set, so p permutes the vertex
        # pairs that touch it. Edges between fixed vertices map to themselves,
        # and p maps the edge set into itself exactly when the image of the
        # touched edges, a set of the same size, equals the touched edges.
        moved = p != identity
        touched = np.flatnonzero(moved[low] | moved[high])
        a, b = p[low[touched]], p[high[touched]]
        image = np.minimum(a, b) * n + np.maximum(a, b)
        del a, b
        image.sort()
        remaining_sec()
        if not np.array_equal(image, keys[touched]):
            rejected += 1
            continue
        valid.append(g if (already_validated and isinstance(g, list)) else p.tolist())
    return valid, rejected


def _raise_on_native_timeout(payload: dict[str, object]) -> None:
    """Raise `DeadlineExceeded` for a native graph build or search stopped by the call deadline."""
    if str(payload.get("status", "")).lower() == "timeout":
        raise DeadlineExceeded(str(payload.get("message", "graph automorphism search reached the call deadline")))


def _run_native_graph_automorphism(
    n_vertices: int,
    edges: GraphEdges,
    colors: Sequence[int],
    *,
    backend: str,
    mode: str,
    graph_aut_bin: str,
    capture_generators: bool,
    max_generators: int,
    run_helper: bool = False,
) -> tuple[dict[str, object], bool]:
    """Run nauty/Traces; returns the payload and whether it came from the in-process binding."""
    # In process, dense nauty stops at the call deadline between search-tree
    # nodes, Traces only at its end, and their memory is not bounded: a large
    # graph runs as a killable, watched subprocess, timer or not.
    if graph_search_in_process(int(n_vertices)) and not run_helper and _graph_native("_graph_aut_nb") is not None:
        payload = dict(
            _graph_native("_graph_aut_nb").run_graph_automorphism(
                int(n_vertices),
                _valid_edges(edges, int(n_vertices)),
                _int32_colors(colors, int(n_vertices)),
                str(backend),
                str(mode),
                graph_generator_cap(max_generators if capture_generators else 0),
                remaining_sec() or 0.0,
            )
        )
        _raise_on_native_timeout(payload)
        return payload, True

    exe = _resolve_executable(str(graph_aut_bin))
    if exe is None:
        raise FileNotFoundError(
            f"native graph backend executable not found: {graph_aut_bin!r}; {_binding_runtime.NATIVE_REBUILD_HINT}"
        )
    n_edges, input_bytes = _graph_input_shape(int(n_vertices), edges)
    # The input alone does not fit the call's budget: refused before it is written and before the helper starts.
    _refuse_graph_input_over_budget(int(n_vertices), n_edges, input_bytes)
    if mode == "dense":
        # Nor does dense nauty's adjacency matrix beside it: dense mode is never replaced by a sparse search.
        _refuse_dense_graph_over_budget(int(n_vertices), n_edges, input_bytes)
    cmd = [
        exe,
        "--backend",
        str(backend),
        "--stdin-binary-graph",
        "--max-generators",
        str(graph_generator_cap(max_generators if capture_generators else 0)),
    ]
    if str(backend).strip().lower() == "nauty":
        cmd.extend(["--mode", str(mode)])
    graph_text = f"the graph search on {int(n_vertices)} vertices and {n_edges} edges"
    try:
        # The helper runs like every other: in its own session, stopped as one group at the deadline less the helper
        # reserve or at the call's memory budget, its last sweep deferred. The graph goes in through a file, written
        # in bounded chunks, so a large one neither fills a pipe nor is copied whole in this process.
        with tempfile.TemporaryFile() as stdin_file:
            _write_binary_graph_input(stdin_file, int(n_vertices), edges, colors, n_edges)
            stdin_file.seek(0)
            # Serialising a large graph takes time: the deadline is read again at launch.
            proc = _binding_transport.run_captured_process(
                cmd,
                timeout_sec=helper_time_left() or 0.0,
                monitor_label=f"{graph_text} in the graph_aut helper",
                stdin=stdin_file,
                memory_advice=_GRAPH_MEMORY_ADVICE,
            )
    except subprocess.TimeoutExpired as ex:
        raise DeadlineExceeded(f"graph automorphism ({mode}) hit the call deadline") from ex
    merged = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(
            f"native graph backend failed rc={proc.returncode}; stderr={proc.stderr.strip()!r}; "
            f"stdout={proc.stdout.strip()!r}"
        )
    payload = extract_last_json_object(merged)
    if str(payload.get("status", "")).lower() != "ok":
        raise RuntimeError(str(payload.get("message", "native graph backend returned non-ok status")))
    order_raw = payload.get("order", "")
    if str(order_raw).strip():
        order_norm, approx = _normalize_order_token(
            order_raw,
            assume_approx=bool(payload.get("order_is_approx", False)),
        )
        payload["order"] = str(order_norm)
        payload["order_is_approx"] = bool(approx)
    remaining_sec()  # parsing a large reply also counts against the call deadline
    return payload, False


def _graph_aut_smoke_probe(probe_cmd: str, timeout_sec: float) -> tuple[bool, str]:
    """Run graph_aut (nauty, Traces mode) on a two-vertex graph (`native_runtime._smoke_checked`)."""
    with tempfile.TemporaryFile() as stdin_file:
        stdin_file.write(_binary_graph_input(2, [(0, 1)], [0, 0]))
        stdin_file.seek(0)
        proc = _binding_transport.run_captured_process(
            [probe_cmd, "--backend", "nauty", "--mode", "traces", "--stdin-binary-graph", "--max-generators", "0"],
            timeout_sec=timeout_sec,
            monitor_label="graph_aut smoke check",
            stdin=stdin_file,
        )
    if proc.returncode != 0:
        return (False, f"return_code={_binding_transport.normalize_subprocess_return_code(proc.returncode)}")
    try:
        status = str(extract_last_json_object((proc.stdout or "") + "\n" + (proc.stderr or "")).get("status", ""))
    except ValueError:
        return (False, "no JSON reply")
    return (True, "smoke=ok") if status.lower() == "ok" else (False, f"status={status!r}")


def check_graph_helper(graph_aut_bin: object = None) -> None:
    """Run the one-time recorded smoke check of the graph_aut helper a call deadline may launch.

    Called before a timed call starts its timer: the first launch of a newly
    written binary, which the operating system can take longer to start, then
    happens here. A check that fails, or a missing helper, is left to the run,
    which reports it.
    """
    from . import native_runtime

    if graph_aut_bin is not None and not isinstance(graph_aut_bin, str):
        return
    try:
        _requested, resolved, _explicit = _resolve_graph_helper_path(
            graph_aut_bin, tool="graph_aut", default="graph_aut"
        )
    except (FileNotFoundError, ValueError):
        return
    exe = _resolve_executable(resolved)
    if exe is not None:
        native_runtime._smoke_checked(exe, _graph_aut_smoke_probe, label="graph_aut")


def run_nauty_automorphism(
    n_vertices: int,
    edges: GraphEdges,
    colors: Sequence[int],
    *,
    mode: str = "traces",
    graph_aut_bin: str | None = None,
    capture_generators: bool = True,
    max_generators: int = GRAPH_MAX_GENERATORS,
    validate_generators: bool = True,
    recompute_exact_order: bool = True,
) -> dict[str, object]:
    """Run native dense nauty or Traces and return a group-order payload.

    `mode` selects `traces` (default) or `dense` on the same graph. The
    in-process extension runs it; an explicit `graph_aut_bin`, or a call
    deadline on a graph wider than the in-process limit, runs the `graph_aut`
    executable.
    `recompute_exact_order=False` retains an approximate native order token
    without running the native subgroup-order calculation; generator capture
    and validation do not depend on it.
    """
    if mode not in {"dense", "traces"}:
        raise ValueError("mode must be 'dense' or 'traces'")
    graph_aut_requested, graph_aut_resolved, graph_aut_explicit = _resolve_graph_helper_path(
        graph_aut_bin,
        tool="graph_aut",
        default="graph_aut",
    )
    graph_aut_exe = _resolve_executable(graph_aut_resolved)
    if not graph_search_in_process(int(n_vertices)) and graph_aut_exe is None:
        raise FileNotFoundError("a graph of this size is searched in the graph_aut executable, which is not installed")
    if (not graph_aut_explicit and _graph_native("_graph_aut_nb") is not None) or graph_aut_exe is not None:
        payload, in_process = _run_native_graph_automorphism(
            int(n_vertices),
            edges,
            colors,
            backend="nauty",
            mode=mode,
            graph_aut_bin=str(graph_aut_exe or graph_aut_resolved),
            capture_generators=bool(capture_generators),
            max_generators=graph_generator_cap(max_generators),
            run_helper=graph_aut_explicit,
        )
        result = _native_graph_automorphism_result(
            payload=dict(payload),
            in_process=in_process,
            n_vertices=int(n_vertices),
            edges=edges,
            colors=[int(c) for c in colors],
            method=f"nauty-{mode}",
            backend_impl="nauty-c",
            capture_generators=bool(capture_generators),
            max_generators=graph_generator_cap(max_generators),
            validate_generators=bool(validate_generators),
            recompute_exact_order=bool(recompute_exact_order),
        )
        return result
    raise FileNotFoundError(
        "nauty native backend unavailable; build the graph native extension or "
        f"provide graph_aut_bin pointing at graph_aut (got {graph_aut_requested!r})"
    )


def _graph_summary(graph: dict[str, object], *, build_sec: float) -> dict[str, object]:
    """The shape and build statistics of one native graph, without its vertex and edge arrays."""
    return {
        "n_vertices": int(cast(Any, graph.get("n_vertices", 0))),
        "n_edges": int(cast(Any, graph.get("n_edges", 0))),
        "n_variable_nodes": int(cast(Any, graph.get("n_variable_nodes", 0))),
        "n_check_nodes": int(cast(Any, graph.get("n_check_nodes", 0))),
        "n_support_nodes": int(cast(Any, graph.get("n_support_nodes", 0))),
        "n_constraint_nodes": int(cast(Any, graph.get("n_constraint_nodes", 0))),
        "support_nodes_class_cap_bypassed": bool(graph.get("support_nodes_class_cap_bypassed", False)),
        "dropped_support_weight_classes": _coerce_int_list(graph.get("dropped_support_weight_classes", [])),
        "edge_density": float(cast(Any, graph.get("edge_density", 0.0))),
        "avg_degree": float(cast(Any, graph.get("avg_degree", 0.0))),
        "max_degree": int(cast(Any, graph.get("max_degree", 0))),
        "constraint_group": str(graph.get("constraint_group", "none")),
        "graph_build_sec": float(cast(Any, graph.get("graph_build_sec", build_sec))),
        "recommended_nauty_mode": str(graph.get("recommended_nauty_mode", "")),
        "used_parallel_edge_build": bool(graph.get("used_parallel_edge_build", False)),
        "omp_enabled": bool(graph.get("omp_enabled", False)),
        "omp_threads_used": int(cast(Any, graph.get("omp_threads_used", 1))),
    }


def run_tanner_graph_search(
    checks: np.ndarray,
    *,
    support_rows: np.ndarray | PackedRows | None = None,
    include_check_nodes: bool = False,
    include_support_nodes: bool = True,
    max_support_nodes: int = 0,
    dedup_supports: bool = True,
    constraint_group: str = "auto",
    tb: int = 1,
    nauty_mode: str = "traces",
    graph_aut_bin: str | None = None,
    capture_generators: bool = True,
    max_generators: int = GRAPH_MAX_GENERATORS,
    validate_generators: bool = True,
    threads: int = 0,
) -> dict[str, object]:
    """Build a support graph and search it with Traces or dense nauty.

    constraint_group="iii_wreath" adds triple-center vertices,
    "iii_triplet_edges" joins each local triple pairwise, and "ii_pair_edges"
    joins each same-qubit pair. threads bounds graph construction workers:
    0 uses available CPUs and -1 all hardware threads. Construction stays in
    process; an explicit graph helper or wide search under a deadline runs the
    search in a subprocess. Otherwise both stages use one native in-process call.

    Returns:
        status, projected generators, order, generators_rejected, order_is_approx,
        order_basis, generators_possibly_truncated and generators_validated;
        constraint_group, graph shape and timings as in find_graph_automorphisms.
    """
    if nauty_mode not in {"dense", "traces"}:
        raise ValueError("nauty_mode must be 'dense' or 'traces'")
    max_generators = graph_generator_cap(max_generators)
    max_support_nodes = max(0, int(max_support_nodes))
    build_threads = _resolve_worker_threads(threads)
    graph_aut_explicit = graph_aut_bin is not None
    graph_aut_resolved: str | None = None
    if graph_aut_explicit:
        _graph_aut_requested, graph_aut_resolved, graph_aut_explicit = _resolve_graph_helper_path(
            graph_aut_bin,
            tool="graph_aut",
            default="graph_aut",
        )
    checks_bin = as_bin_matrix(checks)
    n_cols = int(checks_bin.shape[1])
    constraint_group_eff = resolve_graph_constraint_group(
        constraint_group,
        tb=int(tb),
        n_cols=n_cols,
    )
    common = {
        "constraint_group": str(constraint_group_eff),
        "graph_constraint_group": str(constraint_group_eff),
    }

    native_support = None if support_rows is None else _native_support_rows(support_rows)
    support_count = _support_row_count(native_support) if include_support_nodes else 0
    check_count = int(checks_bin.shape[0]) if include_check_nodes else 0
    # Every vertex of the graph counts against IN_PROCESS_EXACT_MAX_DEGREE: variables, checks and supports.
    if not graph_aut_explicit and _native_graph_pipeline_enabled(n_cols + check_count + support_count):
        t0 = time.perf_counter()
        payload = dict(
            _graph_native("_graph_pipeline_nb").run_graph_pipeline(
                checks_bin,
                native_support,
                bool(include_check_nodes),
                bool(include_support_nodes),
                _coerce_non_negative_int(max_support_nodes),
                bool(dedup_supports),
                str(constraint_group_eff),
                "nauty",
                nauty_mode,
                graph_generator_cap(max_generators if capture_generators else 0),
                build_threads,
                # Build and search stop at the call deadline; 0 means none.
                remaining_sec() or 0.0,
            )
        )
        _raise_on_native_timeout(payload)
        if str(payload.get("status", "")).lower() != "ok":
            raise RuntimeError(str(payload.get("message", "native graph pipeline returned non-ok status")))
        graph = dict(payload.get("graph", {}))
        n_vertices = int(payload.get("n_vertices", graph.get("n_vertices", 0)))
        native_validated = payload.get("generators_validated") is True
        if capture_generators and native_validated:
            generators = _in_process_generator_rows(payload.get("generators", []), max_generators=max_generators)
            structurally_rejected = 0
        elif capture_generators:
            generators, structurally_rejected = _strict_generator_rows(
                payload.get("generators", []),
                degree=n_vertices,
                max_generators=max_generators,
            )
        else:
            generators, structurally_rejected = [], 0
        generators_rejected = int(payload.get("generators_rejected", 0) or 0) + int(structurally_rejected)
        if validate_generators and not native_validated and generators:
            # The fused payload does not expose its edge/color arrays for an
            # independent semantic replay. Fail closed: reject generators the
            # native graph backend did not validate.
            generators_rejected += len(generators)
            generators = []
        (
            order_norm,
            order_is_approx,
            order_basis,
            order_recomputation_attempted,
            order_recomputation_capped,
            generators_possibly_truncated,
        ) = _finalize_graph_order(
            payload.get("order", ""),
            assume_approx=bool(payload.get("order_is_approx", False)),
            generators=generators,
            generators_rejected=generators_rejected,
            n_vertices=n_vertices,
            capture_generators=bool(capture_generators),
            max_generators=max_generators,
            recompute_exact_order=True,
        )
        search_sec = float(cast(Any, payload.get("graph_aut_sec", 0.0)))
        build_sec = float(cast(Any, payload.get("graph_build_sec", 0.0)))
        return {
            "status": "ok",
            "method": str(payload.get("method", f"nauty-{nauty_mode}")),
            "backend_impl": str(payload.get("backend", "")),
            "binding_transport": "nanobind",
            "order": order_norm,
            "n_vertices": int(graph.get("n_vertices", n_vertices)),
            "n_edges": int(graph.get("n_edges", payload.get("n_edges", 0))),
            "generator_count_parsed": int(len(generators)),
            "generators": generators,
            "generators_rejected": generators_rejected,
            "order_is_approx": order_is_approx,
            "order_basis": order_basis,
            "order_recomputation_attempted": order_recomputation_attempted,
            "order_recomputation_capped": order_recomputation_capped,
            "generators_possibly_truncated": generators_possibly_truncated,
            "generators_validated": bool(native_validated),
            **common,
            "graph_build_time_sec": build_sec,
            "graph_search_sec": search_sec,
            "graph_total_time_sec": float(cast(Any, payload.get("graph_total_sec", time.perf_counter() - t0))),
            "graph_pipeline_transport": "nanobind-fused",
            "graph": _graph_summary(graph, build_sec=build_sec),
        }

    remaining_sec()
    planned_vertices, planned_edges = _planned_tanner_graph(
        checks_bin,
        native_support,
        include_check_nodes=bool(include_check_nodes),
        include_support_nodes=bool(include_support_nodes),
        max_support_nodes=max_support_nodes,
        dedup_supports=bool(dedup_supports),
        constraint_group=str(constraint_group_eff),
    )
    if graph_aut_explicit or not graph_search_in_process(planned_vertices):
        # The helper's input is 4 * (2 + vertices) + 8 * edges bytes, and building it takes a few times that here: a
        # graph whose input alone would pass the budget is refused before it is built.
        _refuse_graph_input_over_budget(planned_vertices, planned_edges, 4 * (2 + planned_vertices) + 8 * planned_edges)
    t_build = time.perf_counter()
    graph = build_tanner_support_graph(
        checks_bin,
        support_rows=support_rows if isinstance(support_rows, PackedRows) else native_support,
        include_check_nodes=bool(include_check_nodes),
        include_support_nodes=bool(include_support_nodes),
        max_support_nodes=_coerce_non_negative_int(max_support_nodes),
        dedup_supports=bool(dedup_supports),
        constraint_group=str(constraint_group_eff),
        tb=int(tb),
        threads=build_threads,
    )
    build_sec = float(time.perf_counter() - t_build)
    t_search = time.perf_counter()
    out = run_nauty_automorphism(
        int(cast(Any, graph["n_vertices"])),
        cast(GraphEdges, graph["edges"]),
        cast(Sequence[int], graph["colors"]),
        mode=nauty_mode,
        graph_aut_bin=graph_aut_resolved if graph_aut_explicit else None,
        capture_generators=bool(capture_generators),
        max_generators=max_generators,
        validate_generators=bool(validate_generators),
    )
    search_sec = float(time.perf_counter() - t_search)
    out.update(common)
    out["graph_build_time_sec"] = build_sec
    out["graph_search_sec"] = search_sec
    out["graph_total_time_sec"] = build_sec + search_sec
    out["graph_pipeline_transport"] = "two-step"
    out["graph"] = _graph_summary(graph, build_sec=build_sec)
    return out


def run_css_support_graph_search(
    cols: int,
    x_support_rows: np.ndarray | PackedRows | None,
    z_support_rows: np.ndarray | PackedRows | None,
    *,
    dedup_supports: bool = True,
    nauty_mode: str = "traces",
    capture_generators: bool = True,
    max_generators: int = GRAPH_MAX_GENERATORS,
    threads: int = 0,
) -> dict[str, object]:
    """Compute Aut(X_supports) & Aut(Z_supports) on one 3-colored bipartite CSS support graph.

    Coordinates 0..cols-1 have color 0, X support nodes color 1, and Z support
    nodes color 2. The returned generators and group order are projected onto
    the coordinate vertices 0..cols-1. Under a call deadline a graph with more
    vertices than the in-process limit is built in process and searched by the
    killable `graph_aut` helper; otherwise one native in-process call does both.
    """
    if nauty_mode not in {"dense", "traces"}:
        raise ValueError("nauty_mode must be 'dense' or 'traces'")
    n_cols = _coerce_non_negative_int(cols)
    max_generators_eff = graph_generator_cap(max_generators if capture_generators else 0)
    build_threads = _resolve_worker_threads(threads)
    native_x = None if x_support_rows is None else _native_support_rows(x_support_rows)
    native_z = None if z_support_rows is None else _native_support_rows(z_support_rows)
    if not graph_search_in_process(n_cols + _support_row_count(native_x) + _support_row_count(native_z)):
        result = _css_support_graph_search_by_helper(
            n_cols,
            native_x,
            native_z,
            dedup_supports=bool(dedup_supports),
            nauty_mode=nauty_mode,
            capture_generators=bool(capture_generators),
            max_generators=max_generators,
            build_threads=build_threads,
        )
        return _project_css_support_result(result, n_cols, capture_generators, max_generators_eff)
    if _graph_native("_graph_pipeline_nb") is not None and hasattr(
        _graph_native("_graph_pipeline_nb"), "run_css_support_graph_pipeline"
    ):
        raw = dict(
            _graph_native("_graph_pipeline_nb").run_css_support_graph_pipeline(
                n_cols,
                native_x,
                native_z,
                bool(dedup_supports),
                "nauty",
                nauty_mode,
                max_generators_eff,
                build_threads,
                remaining_sec() or 0.0,
            )
        )
    elif _graph_native("_graph_aut_nb") is not None and hasattr(
        _graph_native("_graph_aut_nb"), "run_css_support_graph_automorphism"
    ):
        raw = dict(
            _graph_native("_graph_aut_nb").run_css_support_graph_automorphism(
                n_cols,
                native_x,
                native_z,
                bool(dedup_supports),
                "nauty",
                nauty_mode,
                max_generators_eff,
                build_threads,
                remaining_sec() or 0.0,
            )
        )
    else:
        raise ImportError(f"autkit._graph_aut_native is not built; {_binding_runtime.NATIVE_REBUILD_HINT}")
    _raise_on_native_timeout(raw)
    if str(raw.get("status", "")).lower() != "ok":
        raise RuntimeError(str(raw.get("message", "native CSS support graph search returned non-ok status")))
    order_norm, order_is_approx = _normalize_order_token(
        raw.get("order", ""),
        assume_approx=bool(raw.get("order_is_approx", False)),
    )
    generators = (
        _in_process_generator_rows(raw.get("generators", []), max_generators=max_generators)
        if capture_generators
        else []
    )
    generators_rejected = int(raw.get("generators_rejected", 0) or 0)
    generators_possibly_truncated = _generators_possibly_truncated(
        capture_generators=bool(capture_generators),
        max_generators=max_generators,
        kept=len(generators),
        rejected=generators_rejected,
        order=str(order_norm),
        order_is_approx=bool(order_is_approx),
    )
    result: dict[str, object] = {
        "status": "ok",
        "method": str(raw.get("method", f"nauty-{nauty_mode}")),
        "backend_impl": str(raw.get("backend", "nauty-c")),
        "binding_transport": "nanobind",
        "order": str(order_norm),
        "n_vertices": int(cast(Any, raw.get("n_vertices", n_cols))),
        "n_edges": int(cast(Any, raw.get("n_edges", 0))),
        "generator_count_parsed": int(len(generators)),
        "generators": generators,
        "generators_rejected": generators_rejected,
        "order_is_approx": bool(order_is_approx),
        "generators_possibly_truncated": generators_possibly_truncated,
        "generators_validated": bool(raw.get("generators_validated", False)),
        "graph_build_time_sec": float(cast(Any, raw.get("graph_build_sec", 0.0))),
        "graph_search_sec": float(cast(Any, raw.get("graph_aut_sec", 0.0))),
        "graph_total_time_sec": float(cast(Any, raw.get("graph_total_sec", 0.0))),
    }
    if "graph" in raw and isinstance(raw["graph"], dict):
        build_sec = float(cast(Any, raw.get("graph_build_sec", 0.0)))
        result["graph"] = _graph_summary(dict(raw["graph"]), build_sec=build_sec)
    return _project_css_support_result(result, n_cols, capture_generators, max_generators_eff)


def _css_support_graph_search_by_helper(
    n_cols: int,
    native_x: np.ndarray | None,
    native_z: np.ndarray | None,
    *,
    dedup_supports: bool,
    nauty_mode: str,
    capture_generators: bool,
    max_generators: int,
    build_threads: int,
) -> dict[str, object]:
    """The CSS support graph built in process (deadline-checked) and searched by the killable helper."""
    if _graph_native("_graph_build_nb") is None:
        raise ImportError(f"autkit._graph_build_native is not built; {_binding_runtime.NATIVE_REBUILD_HINT}")
    planned_vertices, planned_edges = _planned_css_support_graph(
        n_cols, native_x, native_z, dedup_supports=bool(dedup_supports)
    )
    # Refused before it is built, as in `run_tanner_graph_search`.
    _refuse_graph_input_over_budget(planned_vertices, planned_edges, 4 * (2 + planned_vertices) + 8 * planned_edges)
    t_build = time.perf_counter()
    try:
        graph = dict(
            _graph_native("_graph_build_nb").build_css_support_graph(
                n_cols, native_x, native_z, dedup_supports, build_threads, remaining_sec() or 0.0
            )
        )
    except TimeoutError as ex:
        raise DeadlineExceeded("graph construction hit the call deadline") from ex
    build_sec = float(time.perf_counter() - t_build)
    t_search = time.perf_counter()
    result = run_nauty_automorphism(
        int(cast(Any, graph["n_vertices"])),
        cast(GraphEdges, graph["edges"]),
        cast(Sequence[int], graph["colors"]),
        mode=nauty_mode,
        capture_generators=capture_generators,
        max_generators=max_generators,
    )
    search_sec = float(time.perf_counter() - t_search)
    result["graph_build_time_sec"] = build_sec
    result["graph_search_sec"] = search_sec
    result["graph_total_time_sec"] = build_sec + search_sec
    result["graph"] = _graph_summary(graph, build_sec=build_sec)
    return result


def _project_css_support_result(
    result: dict[str, object], n_cols: int, capture_generators: bool, max_generators_eff: int
) -> dict[str, object]:
    """A CSS support graph result with its generators projected onto the coordinate vertices."""
    if not bool(capture_generators) or max_generators_eff == 0:
        return result
    if result.get("generators_possibly_truncated"):
        projected = _project_generators_to_coordinates(cast(list[list[int]], result["generators"]), n_cols)
        result["generators"] = projected
        result["generator_count_parsed"] = len(projected)
        return result
    return project_graph_payload_to_coordinates(result, n_cols)
