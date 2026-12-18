"""Support-graph automorphisms through Traces and dense nauty.

Anchored union graphs support prepared-DEM isomorphism.
"""

from __future__ import annotations

import functools
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from .._defaults import DEFAULT_SEED
from ..automorphism.graph_automorphism_backends import GRAPH_MAX_GENERATORS
from ..automorphism import search_pipeline
from ..automorphism.binary_code_helpers import (
    _standard_block_wreath_generators,
    _standard_symmetric_generators,
    exact_enumeration_memory_budget_bytes,
)
from ..automorphism import direct_sum
from ..automorphism.certification import (
    _annotate_graph_code_generator_validation,
    _apply_graph_rowspace_stabilizer,
    _apply_identity_block_order_validation,
    _cap_returned_generators,
    _permutations_preserving_binary_rowspace,
)
from ..automorphism.permutation_validation import block_projection, oriented_block_projection
from ..automorphism.graph_automorphism_backends import (
    graph_constraint_is_canonical,
    project_graph_payload_to_coordinates,
    resolve_graph_constraint_group,
    run_tanner_graph_search,
)
from ..automorphism.native_runtime import _effective_threads_for_parallel_jobs, _stamp_thread_telemetry
from ..automorphism.leon_compat import order_to_text
from ..automorphism.permutation_validation import validate_image_permutation
from .._linalg.packing import PackedRows
from ..automorphism.plan import InvariantRowSink, PreparedCode, reject_no_search_options
from ..automorphism.preparation import prepare_code
from ..automorphism.search_options import (
    KERNEL_TUNING_DEFAULTS,
    _RANDOM_GE_LW_MODES,
    GRAPH_ENGINE_OPTIONS,
    _engine_option_kwargs,
    _kernel_tuning,
    _method_params_kwargs,
    _normalize_automorphism_low_weight_mode,
    _reject_incompatible_method_options,
    _resolve_supplied_rows_method,
    _validate_method_param_channels,
    _validate_public_low_weight_mode,
    reject_hamming_on_lift,
)
from ..automorphism.orbit_closure import CLOSURE_MAX_BYTES
from ..automorphism.seed_join import join_defining_rows_seed, join_saturated_classes, timeout_seed_guard
from ..automorphism.support_rows import (
    MAX_ROWSPACE_STABILIZER_ZERO_COLS,
    count_zero_columns,
    prepare_graph_support_rows,
)
from ..bindings import _runtime as _binding_runtime
from ..low_weight._low_weight_common import (
    DEFAULT_LOW_WEIGHT_STAB_TARGET,
    DEFAULT_LOW_WEIGHT_STAB_TRIALS,
    EXHAUSTIVE_MAX_RANK,
    normalize_low_weight_mode,
    validate_tb_layout,
)
from ..low_weight.stern_ge_low_weight import is_stern_ge_mode
from ..matrix_io import as_bin_matrix
from ..runtime.deadline import default_low_weight_timeout, remaining_sec, run_bounded, timeout_payload
from ..runtime.runtime_paths import scratch_dir


def _build_anchored_union_graph(
    left_graph: dict[str, object],
    right_graph: dict[str, object],
) -> dict[str, object]:
    """Build an anchored disjoint union graph for side-swapping detection.

    The union contains:
    - left graph vertices/edges
    - right graph vertices/edges (offset index)
    - two anchor vertices connected to each side, with a shared color class

    A graph automorphism that swaps the two anchors corresponds to a candidate
    isomorphism between left and right graphs.
    """
    n_left = int(left_graph.get("n_vertices", 0))
    n_right = int(right_graph.get("n_vertices", 0))
    if n_left <= 0 or n_right <= 0:
        raise ValueError("both graphs must be non-empty")
    if n_left != n_right:
        raise ValueError("graph vertex counts differ; cannot form side-symmetric union")

    left_edges = [(int(a), int(b)) for a, b in left_graph.get("edges", [])]
    right_edges = [(int(a), int(b)) for a, b in right_graph.get("edges", [])]
    left_colors = [int(c) for c in left_graph.get("colors", [])]
    right_colors = [int(c) for c in right_graph.get("colors", [])]
    if len(left_colors) != n_left or len(right_colors) != n_right:
        raise ValueError("graph color count mismatch")

    off = n_left
    edges: list[tuple[int, int]] = []
    edges.extend(left_edges)
    edges.extend((int(a + off), int(b + off)) for a, b in right_edges)

    left_anchor = n_left + n_right
    right_anchor = left_anchor + 1
    edges.extend((left_anchor, int(v)) for v in range(n_left))
    edges.extend((right_anchor, int(v + off)) for v in range(n_right))

    anchor_color = max([*left_colors, *right_colors], default=-1) + 1
    colors = list(left_colors) + list(right_colors) + [anchor_color, anchor_color]
    left_vars = [int(v) for v in left_graph.get("variable_nodes", list(range(n_left)))]
    right_vars = [int(v + off) for v in right_graph.get("variable_nodes", list(range(n_right)))]

    return {
        "n_vertices": int(n_left + n_right + 2),
        "edges": [(int(a), int(b)) for a, b in edges],
        "colors": [int(c) for c in colors],
        "left_anchor": int(left_anchor),
        "right_anchor": int(right_anchor),
        "left_variable_nodes": left_vars,
        "right_variable_nodes": right_vars,
        "left_check_nodes": [int(v) for v in left_graph.get("check_nodes", [])],
        "right_check_nodes": [int(v + off) for v in right_graph.get("check_nodes", [])],
    }


def _find_anchor_swap_perm_from_generators(
    generators: Sequence[Sequence[int]],
    *,
    n_vertices: int,
    left_anchor: int,
    right_anchor: int,
) -> np.ndarray | None:
    """Compose parsed generators to find an element mapping left->right anchor."""
    from collections import deque

    n = int(n_vertices)
    if n <= 0:
        return None
    base = np.arange(n, dtype=np.int64)
    gens: list[np.ndarray] = []
    for generator_index, g in enumerate(generators):
        try:
            arr = validate_image_permutation(
                g,
                n,
                name=f"anchor permutation generator {generator_index}",
            )
        except (TypeError, ValueError):
            continue
        if np.array_equal(arr, base):
            continue
        gens.append(arr)
    if not gens:
        return None

    seen: dict[int, np.ndarray] = {int(left_anchor): base}
    q: deque[int] = deque([int(left_anchor)])
    while q:
        cur = int(q.popleft())
        curp = seen[cur]
        for g in gens:
            nxt = int(g[cur])
            if nxt in seen:
                continue
            nxtp = g[curp]
            seen[nxt] = nxtp
            if nxt == int(right_anchor):
                return nxtp.astype(np.int64, copy=False)
            q.append(nxt)
    return None


def _extract_local_mapping_from_perm(
    perm: Sequence[int],
    *,
    left_nodes: Sequence[int],
    right_nodes: Sequence[int],
) -> list[int] | None:
    """Project a global permutation to a local left-node -> right-node index map.

    `perm` is a composition of validated graph generators; the result is a
    permutation whenever every left node lands on a right node.
    """
    p = np.asarray(perm, dtype=np.int64)
    ln = [int(x) for x in left_nodes]
    rn = [int(x) for x in right_nodes]
    if not ln or len(ln) != len(rn):
        return None
    pos_right = {int(v): i for i, v in enumerate(rn)}
    out = np.empty((len(ln),), dtype=np.int64)
    for i, v in enumerate(ln):
        if v < 0 or v >= int(p.size):
            return None
        img = int(p[v])
        j = pos_right.get(img)
        if j is None:
            return None
        out[i] = int(j)
    return out.tolist()


def find_graph_automorphisms(
    matrix: np.ndarray,
    *,
    vectors: np.ndarray | None = None,
    low_weight_method: str | None = None,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_vectors: int | None = None,
    max_exhaustive_rows: int | None = None,
    low_weight_timeout_sec: float | None = None,
    low_weight_class_count: int = 0,
    low_weight_params: Mapping[str, Any] | None = None,
    tb: int = 1,
    constraint_group: str = "auto",
    nauty_mode: str = "traces",
    memory_budget_mb: int = 0,
    store_in: str | Path | None = None,
    store_out: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    tmp_dir: str | None = None,
    max_generators: int = GRAPH_MAX_GENERATORS,
    profile: bool = False,
    decompose: bool = False,
    timeout_sec: float | None = None,
    engine_options: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Find code automorphisms through a codeword-support graph.

    Shared search and no-search contracts follow find_code_automorphisms.

    Args:
        matrix: Binary rowspace presentation; columns become variable vertices.
        nauty_mode: "traces" for sparse Traces or "dense" for dense nauty on
            the same support graph.
        constraint_group: "auto" selects iii_triplet_edges at tb=3,
            ii_pair_edges at tb=2 and none at tb=1. tb=3 also accepts iii_wreath;
            none is for the flat layout. See run_tanner_graph_search for shapes.
        max_generators: Returned-generator cap; -1 keeps all.
        engine_options: GRAPH_ENGINE_OPTIONS for graph shape, helper selection,
            capture/validation, stores and kernel tuning. Unknown keys raise.

    Returns:
        Graph order and generators, support-row diagnostics, completeness
        evidence, resolved shape/constraint and backend/transport provenance.
        Timings are graph_build_time_sec, graph_search_sec and graph_total_time_sec.
    """
    method = _resolve_supplied_rows_method(
        low_weight_method,
        None,
        rows_supplied=vectors is not None or store_in is not None,
    )
    reject_no_search_options(
        method,
        {
            "trials": trials,
            "max_vectors": max_vectors,
            "stab_trials": stab_trials,
            "stab_target": stab_target,
            "max_exhaustive_rows": max_exhaustive_rows,
            "low_weight_timeout_sec": low_weight_timeout_sec,
        },
    )
    budgets = {
        "trials": trials,
        "stab_trials": stab_trials,
        "stab_target": stab_target,
        "max_exhaustive_rows": max_exhaustive_rows,
        "low_weight_timeout_sec": low_weight_timeout_sec,
    }
    search = functools.partial(
        _find_graph_automorphisms_impl,
        matrix,
        vectors=vectors,
        low_weight_method=method,
        max_vectors=max_vectors,
        low_weight_class_count=low_weight_class_count,
        **_method_params_kwargs(method, low_weight_params),
        tb=tb,
        constraint_group=constraint_group,
        nauty_mode=nauty_mode,
        memory_budget_mb=memory_budget_mb,
        store_in=store_in,
        store_out=store_out,
        seed=seed,
        threads=threads,
        tmp_dir=tmp_dir,
        max_generators=-1,
        profile=profile,
        decompose=decompose,
        **{key: value for key, value in budgets.items() if value is not None},
        **{
            {"graph_aut_path": "graph_aut_bin"}.get(key, key): value
            for key, value in _engine_option_kwargs(
                engine_options, allowed=GRAPH_ENGINE_OPTIONS, function="find_graph_automorphisms"
            ).items()
        },
    )

    # The defining-row seed is the group of the layout's own action, which the auto constraint selects (the triples
    # under iii_wreath act as under iii_triplet_edges). A search under another action, such as the oriented pairs'
    # qubit permutations, neither joins that seed nor falls back to it: the seed could hold maps outside its action.
    resolved = resolve_graph_constraint_group(constraint_group, tb=int(tb))
    default = resolve_graph_constraint_group("auto", tb=int(tb))
    raw_srs = (engine_options or {}).get("supplied_rows_stabilizer", False)
    if not isinstance(raw_srs, bool):
        raise TypeError("supplied_rows_stabilizer must be a bool")
    seeded = {"iii_wreath": "iii_triplet_edges"}.get(resolved, resolved) == default and not raw_srs

    def run() -> dict[str, object]:
        if not seeded:
            return search()
        # A deadline that cuts the search leaves the defining-row seed as the call's group.
        with timeout_seed_guard(
            matrix, tb=tb, threads=threads, tmp_dir=tmp_dir, rows_supplied=vectors is not None or store_in is not None
        ):
            found = search()
        return join_defining_rows_seed(found, matrix, tb=tb, threads=threads, tmp_dir=tmp_dir)

    payload = run_bounded(timeout_sec, run, lambda message: timeout_payload(message, timeout_sec))
    return _cap_returned_generators(payload, max_generators)


# Kernel switches the graph routes forward to the low-weight search.
_GRAPH_TUNING_KEYS = frozenset({"adaptive", "adaptive_weight_trials", "bitslice64", "bitslice_min_cols"})


def _analytic_rank_zero_graph_result(
    *,
    degree: int,
    input_rows: int,
    tb: int,
    constraint_group: str,
    capture_generators: bool,
    max_generators: int,
) -> dict[str, object]:
    """Return an independently checkable coordinate group for the zero code."""
    width = int(degree)
    block_count = int(tb)
    if constraint_group == "none":
        constraint_blocks = 1
    elif constraint_group in {"ii_pair_edges", "ii_oriented_pair_edges"}:
        constraint_blocks = 2
    elif constraint_group in {"iii_triplet_edges", "iii_wreath"}:
        constraint_blocks = 3
    else:  # pragma: no cover - the public resolver owns this enum.
        raise ValueError(f"unsupported resolved constraint group {constraint_group!r}")
    constraints_are_canonical = graph_constraint_is_canonical(constraint_group, tb=block_count)
    if constraint_group == "ii_oriented_pair_edges":
        # Every qubit permutation p, acting as p (+) p: the same point generators on both blocks, none between them.
        points = width // constraint_blocks
        canonical_generators = [
            [block * points + int(image) for block in range(constraint_blocks) for image in point_perm]
            for point_perm in _standard_symmetric_generators(points)
        ]
        order = math.factorial(points)
        backend_method = "analytic-block-symmetric"
        order_basis = "analytic-standard-block-symmetric-generators"
    elif constraint_blocks > 1:
        points = width // constraint_blocks
        canonical_generators = _standard_block_wreath_generators(width, constraint_blocks)
        order = math.factorial(constraint_blocks) ** points * math.factorial(points)
        backend_method = "analytic-block-wreath"
        order_basis = "analytic-standard-block-wreath-generators"
    else:
        points = width
        canonical_generators = _standard_symmetric_generators(width)
        order = math.factorial(width)
        backend_method = "analytic-symmetric"
        order_basis = "analytic-standard-symmetric-generators"

    if constraint_group in {"ii_pair_edges", "ii_oriented_pair_edges"}:
        edge_count = points
        constraint_nodes = 0
    elif constraint_group == "iii_triplet_edges":
        edge_count = 3 * points
        constraint_nodes = 0
    elif constraint_group == "iii_wreath":
        edge_count = width
        constraint_nodes = points
    else:
        edge_count = 0
        constraint_nodes = 0
    vertex_count = width + constraint_nodes
    order_text = order_to_text(order)
    capture_requested = bool(capture_generators)
    generator_limit = int(max_generators)
    if generator_limit < -1:
        raise ValueError("max_generators must be -1 (unlimited) or >= 0")
    if not capture_requested:
        generators: list[list[int]] = []
    elif generator_limit < 0:
        generators = canonical_generators
    else:
        generators = canonical_generators[:generator_limit]
    generators_truncated = bool(capture_requested and len(generators) < len(canonical_generators))
    capture_complete = bool(capture_requested and not generators_truncated)
    return {
        "status": "ok",
        "method": backend_method,
        "backend": "analytic",
        "backend_method": backend_method,
        "order": order_text,
        "generator_count": len(generators),
        "generator_count_canonical": len(canonical_generators),
        "generators": generators,
        "generator_capture_requested": capture_requested,
        "generator_capture_complete": capture_complete,
        "generators_truncated": generators_truncated,
        "rows_in": int(input_rows),
        "rows_basis": 0,
        "rows_v": 1,
        "cols": width,
        "tb": block_count,
        "constraint_group": constraint_group,
        "graph_constraint_group": constraint_group,
        "block_constraint_applied": constraint_blocks > 1,
        "block_constraint_verified": True,
        "exact_backend": True,
        "validated_result": True,
        "code_generators_checked": len(canonical_generators),
        "code_generators_rejected": 0,
        "code_generators_validated": True,
        "order_basis": order_basis,
        "returned_generator_order_exact": capture_complete,
        "order_matches_backend_reported_order": True,
        "analytic_group_proof_validated": True,
        "complete_scoped_graph_automorphism_result": True,
        "invariant_metric": "hamming",
        "graph_invariant_rows_complete": True,
        "graph_invariant_rows_scope": "complete-graph-support-invariant",
        "graph_support_generated_spans_input_rank": True,
        "support_rows_include_original_input": False,
        "graph_support_cap_complete": True,
        "graph_support_proves_full_code_automorphism_result": constraints_are_canonical,
        "complete_code_automorphism_result": constraints_are_canonical,
        "graph_support_policy": "analytic-zero-rowspace",
        "graph_support_original_rows": int(input_rows),
        "graph_support_generated_rows": 1,
        "graph_support_final_rows": 0,
        "graph_support_zero_rows_removed": int(input_rows) + 1,
        "graph_pipeline_transport": "analytic",
        "graph": {
            "n_vertices": vertex_count,
            "n_edges": edge_count,
            "n_variable_nodes": width,
            "n_check_nodes": 0,
            "n_support_nodes": 0,
            "n_constraint_nodes": constraint_nodes,
            "constraint_group": constraint_group,
            "recommended_nauty_mode": "analytic",
        },
        "low_weight": {
            "method": "analytic-zero-rowspace",
            "rows_v": 1,
            "cols": width,
            "completion_exact": True,
        },
    }


def _graph_component_groups_payload(
    prepared: PreparedCode,
    payload: dict[str, object],
    certified: bool,
    *,
    constraint_group: str,
    nauty_mode: str,
    allow_full_code_certificate: bool = True,
) -> dict[str, object]:
    """Validate an assembled component-group result against the whole code and state its certificate.

    The route runs only under a constraint whose column blocks are the `tb` blocks (`_component_route_decline_reason`),
    so keeping those blocks (and, under `ii_oriented_pair_edges`, their order) is keeping the constraint's partition.
    """
    tb = int(payload["tb"])  # type: ignore[call-overload]
    generators = cast(list[list[int]], payload["generators"])
    preserved = _permutations_preserving_binary_rowspace(
        cast(np.ndarray, prepared.basis), np.asarray(prepared.pivots, dtype=np.int64), generators
    )
    rejected = preserved.count(False)
    n = int(prepared.cols) // tb
    project = oriented_block_projection if constraint_group == "ii_oriented_pair_edges" else block_projection
    blocks_kept = tb == 1 or all(project(np.asarray(g), n=n, tb=tb) is not None for g in generators)
    validated = rejected == 0 and blocks_kept
    certified = bool(allow_full_code_certificate and certified)
    complete = bool(certified and validated)
    payload.update(
        backend=f"nauty-{nauty_mode}",
        constraint_group=constraint_group,
        graph_constraint_group=constraint_group,
        code_generators_checked=len(generators),
        code_generators_rejected=rejected,
        code_generators_validated=rejected == 0,
        validated_result=validated,
        invariant_metric="hamming" if tb == 1 else "block-support",
        block_constraint_applied=constraint_group != "none",
        block_constraint_verified=blocks_kept,
        graph_invariant_rows_complete=certified,
        graph_invariant_rows_scope=direct_sum.DIRECT_SUM_COMPONENT_GROUPS_SCOPE,
        graph_support_generated_spans_input_rank=True,
        graph_support_proves_full_code_automorphism_result=complete,
        complete_code_automorphism_result=complete,
        complete_scoped_graph_automorphism_result=complete,
    )
    return payload


def _component_route_decline_reason(
    *,
    constraint_group: str,
    tb: int,
    include_check_nodes: bool,
    include_support_nodes: bool,
    max_support_nodes: int,
    capture_generators: bool,
) -> str | None:
    """Why a decomposed graph search runs the whole code's graph, or `None` when its components may run alone.

    The component route assembles the code's group from the components' generators, so it answers only for the
    graph whose group is the code's in the layout's action: the support graph under a constraint whose column blocks
    are the `tb` blocks the split keeps together (`graph_constraint_is_canonical`), without check nodes or a support
    cap, with its generators captured. Any other graph (the whole-graph eligibility rules of
    `complete_code_automorphism_result`) runs whole.
    """
    if not graph_constraint_is_canonical(constraint_group, tb=tb):
        return (
            f"constraint_group={constraint_group!r} joins columns other than the tb={tb} blocks the split keeps "
            "together: the whole code runs"
        )
    if include_check_nodes:
        return "check nodes give the graph of the defining rows themselves: the whole code runs"
    if not include_support_nodes:
        return "a graph without support nodes is not the code's graph: the whole code runs"
    if int(max_support_nodes):
        return "a support-node cap can drop classes of the code's graph: the whole code runs"
    if not capture_generators:
        return "the component groups are assembled from captured generators: the whole code runs"
    return None


def _complete_spanning_classes(
    prepared: PreparedCode,
    *,
    tb: int,
    max_exhaustive_rows: int,
    threads: int,
    memory_budget_mb: int,
    seed: int,
    tmp_dir: str,
) -> tuple[PackedRows, dict[str, object]]:
    """The code's complete lightest spanning weight classes, from the exhaustive route.

    The classes are invariant under every automorphism in the block action;
    the finalizer verifies their completeness against the enumeration.

    Raises:
        ValueError: The rank exceeds max_exhaustive_rows, or the enumeration
            did not return complete spanning classes within its limits.
    """
    rank = int(prepared.rank or 0)
    refusal = (
        "supplied rows do not span the code, and the graph lanes need the code's complete lightest spanning classes"
    )
    if rank > max_exhaustive_rows:
        raise ValueError(
            f"{refusal}: rank {rank} is above the exhaustive enumeration limit {max_exhaustive_rows}; "
            'use backend="desauto"'
        )
    sink = InvariantRowSink()
    payload = search_pipeline._find_automorphisms_impl(
        prepared.matrix,
        desauto_path=None,
        backend="none",
        tmp_dir=tmp_dir,
        seed=seed,
        max_exhaustive_rows=max_exhaustive_rows,
        threads=threads,
        tb=tb,
        add_b=False,
        low_weight_method="random-ge",
        memory_budget_mb=memory_budget_mb,
        max_generators=0,
        dump_vectors_sink=sink,
        low_weight_class_count=0,
        prepared_code=prepared,
    )
    rows = sink.rows
    if payload.get("desauto_invariant_rows_complete") is not True or rows is None:
        raise ValueError(f'{refusal}, and the enumeration did not complete within its limits; use backend="desauto"')
    packed = rows if isinstance(rows, PackedRows) else PackedRows.from_dense(rows.view(np.uint8))
    support, report = prepare_graph_support_rows(
        prepared.matrix, packed, payload, tb=tb, preserve_supplied=True, original_rank=rank
    )
    if not report["graph_support_generated_spans_input_rank"]:
        raise ValueError(f'{refusal}, and the complete classes do not span the code; use backend="desauto"')
    report["graph_support_policy"] = "complete-spanning-classes-and-supplied-rows"
    return cast(PackedRows, support), report


def _find_graph_automorphisms_impl(
    checks: np.ndarray,
    *,
    vectors: np.ndarray | None = None,
    tmp_dir: str | None = None,
    max_exhaustive_rows: int = EXHAUSTIVE_MAX_RANK,
    max_vectors: int | None = None,
    trials: int = 0,
    stab_trials: int = DEFAULT_LOW_WEIGHT_STAB_TRIALS,
    stab_target: int = DEFAULT_LOW_WEIGHT_STAB_TARGET,
    low_weight_timeout_sec: float | None = None,
    threads: int = 0,
    worker_thread_budget: int | None = None,
    tb: int = 1,
    seed: int = DEFAULT_SEED,
    low_weight_method: str | None = "random-ge",
    stern_params: dict[str, Any] | None = None,
    random_ge_params: dict[str, Any] | None = None,
    stern_seed_count: int | None = None,
    low_weight_class_count: int = 0,
    memory_budget_mb: int = 0,
    profile: bool = False,
    include_check_nodes: bool = False,
    include_support_nodes: bool = True,
    max_support_nodes: int = 0,
    dedup_supports: bool = True,
    constraint_group: str = "auto",
    nauty_mode: str = "traces",
    graph_aut_bin: str | None = None,
    capture_generators: bool = True,
    max_generators: int = GRAPH_MAX_GENERATORS,
    validate_generators: bool = True,
    supplied_rows_stabilizer: bool = False,
    store_in: str | Path | None = None,
    store_validate: bool = True,
    store_class_count: int = 0,
    store_out: str | Path | None = None,
    store_format: str = "packed",
    store_append: bool = False,
    decompose: bool = False,
    engine_options: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Run the support-graph pipeline on the internal option vocabulary.

    `find_graph_automorphisms` is the public entry point.
    """
    # A decomposed search runs this pipeline on each component with the same options.
    component_args = {name: value for name, value in locals().items() if name != "checks"}
    component_args["max_generators"] = -1
    tuning = _kernel_tuning(
        dict(engine_options or {}),
        keys=_GRAPH_TUNING_KEYS,
        function="find_graph_automorphisms",
    )
    tmp_dir = scratch_dir(tmp_dir)
    graph_aut_bin = _binding_runtime.resolve_asserted_cmd_path(
        graph_aut_bin,
        tool="graph_aut",
    )
    # One budget for the call: an explicit memory_budget_mb also bounds the graph build and the graph_aut helper.
    budget_bytes = exact_enumeration_memory_budget_bytes(memory_budget_mb)

    lw_payload: dict[str, object]
    rows_v = 0
    checks_bin = validate_tb_layout(checks, int(tb)).astype(np.int8, copy=False)
    if not isinstance(supplied_rows_stabilizer, bool):
        raise TypeError("supplied_rows_stabilizer must be a bool")
    low_weight_method = (
        "none"
        if (vectors is not None or store_in is not None)
        else _normalize_automorphism_low_weight_mode(low_weight_method)
    )
    if supplied_rows_stabilizer and low_weight_method != "none":
        raise ValueError("supplied_rows_stabilizer=True requires low_weight_method='none' or supplied rows")
    if supplied_rows_stabilizer and (include_check_nodes or not include_support_nodes or max_support_nodes):
        raise ValueError(
            "supplied_rows_stabilizer needs include_check_nodes=False, include_support_nodes=True and "
            "max_support_nodes=0"
        )
    defining_rows = low_weight_method == "none" and vectors is None and store_in is None
    if defining_rows:
        vectors = checks_bin
    cols_v = int(checks_bin.shape[1])
    if store_in is None and (not bool(store_validate) or int(store_class_count) != 0):
        raise ValueError("store_validate/store_class_count require store_in")
    if store_out is None and bool(store_append):
        raise ValueError("store_append requires store_out")
    # Resolve (and validate) the constraint policy before any native work so
    # illegal requests such as tb=3 + constraint_group="none" fail fast.
    constraint_group_eff = resolve_graph_constraint_group(
        constraint_group,
        tb=int(tb),
        n_cols=int(cols_v),
    )
    # Before the split too: small components are enumerated without a search, which would never read the request.
    reject_hamming_on_lift(stern_params, tb=tb)
    analytic_candidate = bool(
        not include_check_nodes and store_in is None and store_out is None and not np.any(checks_bin)
    )
    if analytic_candidate:
        supplied_rows_are_zero = vectors is None
        if vectors is not None:
            supplied = as_bin_matrix(vectors)
            supplied_rows_are_zero = bool(int(supplied.shape[1]) == int(checks_bin.shape[1]) and not np.any(supplied))
        if supplied_rows_are_zero:
            # An analytic degeneracy bypasses the selected low-weight route but
            # still rejects the options that route would reject.
            normalized_method = normalize_low_weight_mode(low_weight_method)
            _validate_public_low_weight_mode(normalized_method, automorphisms=True)
            _validate_method_param_channels(
                normalized_method,
                stern_params=stern_params,
                random_ge_params=random_ge_params,
                external_vectors_supplied=vectors is not None,
                tb=tb,
            )
            method_options: set[str] = set()
            if stern_params is not None:
                method_options.add("stern_params")
            if random_ge_params is not None:
                method_options.add("random_ge_params")
            if stern_seed_count is not None:
                method_options.add("stern_seed_count")
            if is_stern_ge_mode(normalized_method):
                if tuning["bitslice64"] is not None:
                    method_options.add("bitslice64")
                if int(tuning["bitslice_min_cols"]) != int(KERNEL_TUNING_DEFAULTS["bitslice_min_cols"]):
                    method_options.add("bitslice_min_cols")
                if tuning["adaptive_weight_trials"] is not None:
                    method_options.add("adaptive_weight_trials")
                if bool(tuning["adaptive"]):
                    method_options.add("adaptive")
            _reject_incompatible_method_options(normalized_method, method_options)
            from ..automorphism.native_runtime import _validate_worker_thread_budget

            _validate_worker_thread_budget(int(threads), worker_thread_budget)
            analytic = _analytic_rank_zero_graph_result(
                degree=int(cols_v),
                input_rows=int(checks_bin.shape[0]),
                tb=int(tb),
                constraint_group=str(constraint_group_eff),
                capture_generators=bool(capture_generators),
                max_generators=int(max_generators),
            )
            analytic["low_weight_used"] = False
            return analytic
    # The one reduction of the code: the component split, the codeword stage and the validation share it.
    prepared = prepare_code(checks_bin, tb=int(tb))
    rows_split_declined: str | None = None
    if decompose and (defining_rows or vectors is None) and store_in is None and store_out is None:
        rows_split_declined = _component_route_decline_reason(
            constraint_group=str(constraint_group_eff),
            tb=int(tb),
            include_check_nodes=include_check_nodes,
            include_support_nodes=include_support_nodes,
            max_support_nodes=max_support_nodes,
            capture_generators=capture_generators,
        )
        if rows_split_declined is not None:
            decompose = False
    if decompose and defining_rows and store_out is None:
        # No search: each component runs on its own defining rows (`direct_sum.split_rows`).
        rows_split, rows_split_declined = direct_sum.split_rows(checks_bin, int(tb), prepared.component_labels)
        if rows_split is not None:
            assembled = direct_sum.component_groups(
                rows_split,
                lambda matrix, _joint, _share: _find_graph_automorphisms_impl(
                    matrix, **{**component_args, "decompose": False}
                ),
                low_weight_timeout_sec=0.0,
                blocks=constraint_group_eff != "none",
                axes=constraint_group_eff != "ii_oriented_pair_edges",
                summary=direct_sum.split_summary(rows_split, requested=True),
                trigger=None,
            )
            if assembled is not None:
                assembled[0]["direct_sum"]["route"] = "component-defining-rows"  # type: ignore[index]
                return _graph_component_groups_payload(
                    prepared,
                    *assembled,
                    constraint_group=constraint_group_eff,
                    nauty_mode=nauty_mode,
                    allow_full_code_certificate=False,
                )
            rows_split_declined = (
                "the components are pairwise different local codes of one size and rank: "
                "the whole code is the joint run"
            )
        decompose = False
    if decompose and vectors is None and store_in is None and store_out is None:
        split = direct_sum.split_code(prepared)
        if split is not None:
            assembled = direct_sum.component_groups(
                split,
                lambda matrix, joint, share: _find_graph_automorphisms_impl(
                    matrix, **{**component_args, "decompose": joint, "low_weight_timeout_sec": share}
                ),
                low_weight_timeout_sec=(
                    default_low_weight_timeout() if low_weight_timeout_sec is None else float(low_weight_timeout_sec)
                ),
                blocks=constraint_group_eff != "none",
                axes=constraint_group_eff != "ii_oriented_pair_edges",
                summary=direct_sum.split_summary(split, requested=True),
                trigger=None,
            )
            if assembled is not None:
                return _graph_component_groups_payload(
                    prepared, *assembled, constraint_group=constraint_group_eff, nauty_mode=nauty_mode
                )
    # The verified invariant rows come back in process; no dump file is written.
    sink = InvariantRowSink()
    lw_payload = search_pipeline._find_automorphisms_impl(
        prepared.matrix,
        vectors=vectors,
        desauto_path=None,
        backend="none",
        tmp_dir=tmp_dir,
        seed=seed,
        # Supplied rows replace the search, so the search budgets stay unset.
        **(
            {}
            if low_weight_method == "none"
            else {
                "max_exhaustive_rows": max_exhaustive_rows,
                "max_vectors": max_vectors,
                "trials": trials,
                "stab_trials": stab_trials,
                "stab_target": stab_target,
                "low_weight_timeout_sec": low_weight_timeout_sec,
            }
        ),
        threads=threads,
        worker_thread_budget=worker_thread_budget,
        tb=tb,
        # Codeword generation for the graph build; the graph route applies its
        # own constraint through resolve_graph_constraint_group.
        add_b=False,
        low_weight_method=low_weight_method,
        memory_budget_mb=memory_budget_mb,
        engine_options={
            key: value
            for key, value in tuning.items()
            if low_weight_method != "none" or key != "adaptive_weight_trials"
        },
        profile=profile,
        max_generators=0,
        dump_vectors_sink=sink,
        stern_params=stern_params,
        random_ge_params=random_ge_params,
        stern_seed_count=stern_seed_count,
        low_weight_class_count=low_weight_class_count,
        store_in=store_in,
        store_validate=bool(store_validate),
        store_class_count=int(store_class_count),
        store_out=store_out,
        store_format=(store_format if store_out is not None else "auto"),
        store_append=bool(store_append),
        decompose=bool(decompose),
        prepared_code=prepared,
    )
    if sink.rows is None:
        raise RuntimeError("the codeword stage returned no invariant rows")
    generated_support_rows = (
        sink.rows if isinstance(sink.rows, PackedRows) else PackedRows.from_dense(sink.rows.view(np.uint8))
    )
    sink_auxiliary_rows = sink.auxiliary_rows
    sink.rows = None
    sink.auxiliary_rows = None
    rows_v, cols_v = generated_support_rows.shape
    can_intersect_rowspace = bool(
        capture_generators
        and not supplied_rows_stabilizer
        and not include_check_nodes
        and include_support_nodes
        and not int(max_support_nodes)
    )
    avoid_basis_append = bool(
        can_intersect_rowspace
        and low_weight_method != "none"
        and rows_v > 0
        and count_zero_columns(generated_support_rows, int(cols_v)) <= MAX_ROWSPACE_STABILIZER_ZERO_COLS
    )
    supports_rows, support_report = prepare_graph_support_rows(
        prepared.matrix,
        generated_support_rows,
        lw_payload,
        tb=int(tb),
        require_span=not avoid_basis_append,
        preserve_supplied=low_weight_method == "none",
        original_rank=prepared.rank,
    )
    del generated_support_rows  # the prepared support rows are the only copy the graph build needs
    # Non-spanning supplied rows D either run by themselves followed by
    # `rowspace_stabilizer` (`Aut(C) ∩ Stab(D)`) or, when too many columns are
    # all-zero or generator capture is off, take the check colour alongside S.
    supplied_spans = bool(support_report.get("graph_support_generated_spans_input_rank", False))
    auxiliary_rows = int(cast(Any, lw_payload.get("desauto_external_auxiliary_rows", 0)) or 0)
    supplied_colour_rows: np.ndarray | None = None
    use_rowspace_stabilizer = False

    def _reconstruct_supplied_rows() -> np.ndarray:
        supplied_parts: list[np.ndarray] = []
        if vectors is not None and store_in is None:
            return np.unique(as_bin_matrix(vectors).astype(np.int8), axis=0)
        if vectors is not None:
            vec_dense = as_bin_matrix(vectors).astype(np.int8, copy=False)
            if vec_dense.size:
                supplied_parts.append(vec_dense)
        codeword_dense = (
            supports_rows.dense() if isinstance(supports_rows, PackedRows) else np.asarray(supports_rows, dtype=np.int8)
        )
        if codeword_dense.size:
            supplied_parts.append(codeword_dense.astype(np.int8, copy=False))
        if sink_auxiliary_rows is not None:
            aux_dense = (
                sink_auxiliary_rows.dense()
                if isinstance(sink_auxiliary_rows, PackedRows)
                else as_bin_matrix(sink_auxiliary_rows)
            )
            if aux_dense.size:
                supplied_parts.append(aux_dense.astype(np.int8, copy=False))
        return (
            np.unique(np.vstack(supplied_parts), axis=0)
            if supplied_parts
            else np.zeros((0, int(prepared.cols)), dtype=np.int8)
        )

    if supplied_rows_stabilizer and low_weight_method == "none" and (auxiliary_rows or not supplied_spans):
        # Opt-in: only the supplied rows form the support colour, so the graph group is Stab(D), which can be
        # larger than Aut(C) ∩ Stab(D). It is never certified as Aut(C); non-code generators are counted below.
        if auxiliary_rows:
            supplied = _reconstruct_supplied_rows()
            supports_rows = PackedRows.from_dense(supplied[supplied.any(axis=1)].astype(np.uint8, copy=False))
            support_report["graph_support_generated_spans_input_rank"] = False
            supplied_spans = False
        support_report["graph_supplied_rows_stabilizer"] = True
    elif low_weight_method == "none" and (auxiliary_rows or not supplied_spans):
        if include_check_nodes:
            raise ValueError(
                'check nodes need supplied rows that are codewords spanning the code; use backend="desauto"'
            )
        if auxiliary_rows:
            supplied = _reconstruct_supplied_rows()
            supplied_nonzero = supplied[supplied.any(axis=1)]
        else:
            supplied_nonzero = supports_rows.dense() if isinstance(supports_rows, PackedRows) else supports_rows
        if (
            can_intersect_rowspace
            and int(prepared.rank or 0) > min(int(max_exhaustive_rows), 16)
            and int(supplied_nonzero.shape[0]) > 0
            and count_zero_columns(supplied_nonzero, int(cols_v)) <= MAX_ROWSPACE_STABILIZER_ZERO_COLS
        ):
            if auxiliary_rows:
                supports_rows = PackedRows.from_dense(supplied_nonzero.astype(np.uint8, copy=False))
            support_report["graph_support_policy"] = "supplied-rows-rowspace-stabilizer"
            use_rowspace_stabilizer = True
        else:
            supplied_colour_rows = supplied_nonzero
            if not supplied_spans and not prepared.rank:
                # The zero code has no nonzero word to colour: the supplied rows are the whole structure.
                supports_rows = PackedRows.empty(int(prepared.cols))
            elif not supplied_spans:
                supports_rows, support_report = _complete_spanning_classes(
                    prepared,
                    tb=int(tb),
                    max_exhaustive_rows=int(max_exhaustive_rows),
                    threads=threads,
                    memory_budget_mb=memory_budget_mb,
                    seed=seed,
                    tmp_dir=tmp_dir,
                )
            support_report["graph_supplied_rows_colour"] = int(supplied_colour_rows.shape[0])
    remaining_sec()  # a passed call deadline stops here, before the graph build

    graph_payload = run_tanner_graph_search(
        checks_bin if supplied_colour_rows is None else supplied_colour_rows,
        support_rows=supports_rows,
        include_check_nodes=include_check_nodes or supplied_colour_rows is not None,
        include_support_nodes=include_support_nodes,
        max_support_nodes=max_support_nodes,
        dedup_supports=dedup_supports,
        constraint_group=str(constraint_group_eff),
        nauty_mode=nauty_mode,
        graph_aut_bin=graph_aut_bin,
        capture_generators=capture_generators,
        max_generators=max_generators,
        validate_generators=validate_generators,
        threads=threads,
    )
    out = dict(graph_payload)
    out["constraint_group"] = str(constraint_group_eff)
    out["graph_constraint_group"] = str(constraint_group_eff)
    if normalize_low_weight_mode(low_weight_method) in _RANDOM_GE_LW_MODES:
        if "effective_threads" in lw_payload:
            out["effective_threads"] = lw_payload["effective_threads"]
        resolved_threads = _effective_threads_for_parallel_jobs(
            int(threads),
            app_parallel_jobs=1,
        )
        if worker_thread_budget is not None:
            resolved_threads = min(resolved_threads, int(worker_thread_budget))
        _stamp_thread_telemetry(
            out,
            requested_threads=int(threads),
            resolved_threads=resolved_threads,
            preserve_native_effective=True,
        )
    if bool(capture_generators):
        if int(tb) > 1:
            out = _apply_identity_block_order_validation(out, cols=int(cols_v), tb=int(tb))
        else:
            out = project_graph_payload_to_coordinates(out, int(cols_v))
    elif int(tb) > 1:
        out["variable_order_validation_incomplete"] = True
        out["variable_order_validation_reason"] = "capture_generators=False"
    _annotate_graph_code_generator_validation(
        prepared,
        out,
        capture_generators=bool(capture_generators),
    )
    if avoid_basis_append or use_rowspace_stabilizer:
        out = _apply_graph_rowspace_stabilizer(prepared, out, cols=int(cols_v))
    out.update(support_report)
    from ..automorphism.certification import _filter_graph_code_preserving_generators

    _filter_graph_code_preserving_generators(prepared, out, cols=int(cols_v))
    out.setdefault("exact_backend", True)
    variable_order_complete = not bool(out.get("variable_order_validation_incomplete", False))
    if str(constraint_group_eff) == "ii_oriented_pair_edges" and bool(capture_generators) and variable_order_complete:
        # The colours keep every qubit's X and Z columns in their layers; each projected generator must be p (+) p.
        width = int(cols_v) // 2
        out["qubit_axes_kept"] = all(
            oriented_block_projection(np.asarray(g), n=width, tb=2) is not None for g in out.get("generators") or []
        )
        variable_order_complete = variable_order_complete and out["qubit_axes_kept"]
    out["generators_preserve_original_code"] = bool(out.get("code_generators_validated", False))
    out["validated_result"] = bool(out.get("code_generators_validated", False) and variable_order_complete)
    graph_invariant_rows_complete = (
        lw_payload.get("desauto_invariant_rows_complete") is True
        and support_report.get("graph_supplied_rows_stabilizer") is not True
    )
    graph_support_spans_input = bool(support_report.get("graph_support_generated_spans_input_rank", False))
    graph_support_uses_original_input = bool(support_report.get("support_rows_include_original_input", False))
    graph_meta = out.get("graph", {})
    if not isinstance(graph_meta, dict):
        graph_meta = {}
    dropped_support_weight_classes = [
        int(weight) for weight in list(graph_meta.get("dropped_support_weight_classes", []))
    ]
    graph_support_cap_complete = not dropped_support_weight_classes
    complete_code_automorphism_result = bool(
        graph_constraint_is_canonical(str(constraint_group_eff), tb=int(tb))
        and graph_invariant_rows_complete
        and graph_support_spans_input
        and not graph_support_uses_original_input
        and not include_check_nodes
        and include_support_nodes
        and graph_support_cap_complete
        and variable_order_complete
        and out["validated_result"]
    )
    out["graph_invariant_rows_complete"] = graph_invariant_rows_complete
    if graph_invariant_rows_complete:
        out["invariant_completeness_verified"] = lw_payload.get("desauto_invariant_completeness_verified") is True
        out["invariant_completeness_verification"] = lw_payload.get("desauto_invariant_completeness_verification")
    if (supplied_colour_rows is not None or use_rowspace_stabilizer) and not graph_invariant_rows_complete:
        # The supplied rows D were solved without full class certification; state the span of D, as on Desauto.
        out["graph_supplied_rows_span_input_rank"] = supplied_spans
    # Certificate evidence shared with the Desauto route: block semantics,
    # invariant metric, and whether the captured generators carry the exact
    # order Traces reported.
    capture_complete = bool(
        capture_generators
        and out.get("status") == "ok"
        and out.get("order_is_approx") is False
        and out.get("generators_possibly_truncated") is False
        and int(cast(Any, out.get("generators_rejected", 0)) or 0) == 0
    )
    out["tb"] = int(tb)
    out.setdefault("invariant_metric", "hamming" if int(tb) == 1 else "block-support")
    out["block_constraint_applied"] = str(constraint_group_eff) != "none"
    out["block_constraint_verified"] = bool(int(tb) == 1 or variable_order_complete)
    out["generator_capture_complete"] = capture_complete
    out["generators_truncated"] = not capture_complete
    out["returned_generator_order_exact"] = bool(
        capture_complete
        and (
            out["validated_result"]
            or (support_report.get("graph_supplied_rows_stabilizer") is True and variable_order_complete)
        )
    )
    out["graph_support_cap_complete"] = graph_support_cap_complete
    out["dropped_support_weight_classes"] = dropped_support_weight_classes
    out["graph_support_proves_full_code_automorphism_result"] = complete_code_automorphism_result
    out["complete_code_automorphism_result"] = complete_code_automorphism_result
    if (
        # The join's stabilizer is the group of the layout's action on the support colour: a search under
        # another constraint, or over check vertices, a support cap or supplied rows, keeps the group it asked for.
        {"iii_wreath": "iii_triplet_edges"}.get(str(constraint_group_eff), str(constraint_group_eff))
        == resolve_graph_constraint_group("auto", tb=int(tb))
        and not include_check_nodes
        and include_support_nodes
        and not max_support_nodes
        and supplied_colour_rows is None
        and store_out is None
        and prepared.basis is not None
    ):
        # A cut search, or one that kept classes beyond those it watched, solved classes that may miss rows.
        join_saturated_classes(
            out,
            lw_payload,
            supports_rows,
            prepared.matrix,
            tb=int(tb),
            basis=prepared.basis,
            pivots=prepared.pivots,
            max_bytes=min(CLOSURE_MAX_BYTES, budget_bytes // 4),
            threads=int(threads),
            tmp_dir=tmp_dir,
        )
    low_weight_summary: dict[str, object] = {
        "method": "none" if low_weight_method == "none" else str(lw_payload.get("method", "")),
        "low_weight_used": bool(lw_payload.get("low_weight_used", vectors is None)),
        "rows_v": int(rows_v),
        "cols": int(cols_v),
    }
    for key in (
        "completion_exact",
        "completion_truncated",
        "seed_count",
        "seed_runs",
        "params",
        "low_weight_class_count",
        "retained_weight_classes",
        "weight_counts",
        "weight_count_metric",
        "tb_weight_counts",
        "tb_weight_count_metric",
        "hamming_weight_counts",
        "low_weight_timeout_sec",
        "low_weight_stop_reason",
        "low_weight_batches_done",
        "low_weight_stable_batches",
        "low_weight_budget",
        "requested_threads",
        "effective_threads",
        "desauto_vector_fallback",
        "desauto_vector_fallback_reason",
        "class_scope",
        "components",
        "minimum_weight_exact",
        "global_complete_weight_limit",
        "desauto_invariant_rows_scope",
        "lw_internal_search_representation",
        "bz_certificate",
        "bz_first",
    ):
        if key in lw_payload:
            low_weight_summary[key] = lw_payload[key]
    if "weight_count_metric" not in lw_payload and isinstance(lw_payload.get("tb_weight_counts"), Mapping):
        # A certified feed counts its classes in Hamming weight without naming it; report them in the headline
        # metric, as a sampled feed and Desauto do (tb_weight_counts is that metric's count).
        low_weight_summary["weight_counts"] = dict(cast("Mapping[str, int]", lw_payload["tb_weight_counts"]))
        if lw_payload.get("headline_weight_metric"):
            low_weight_summary["weight_count_metric"] = lw_payload["headline_weight_metric"]
    # The certification and bound records sit where Desauto puts them, at the top of raw, as well.
    for key in ("bz_first", "bz_certificate", "css_bz_certificate", "bz_reuse", "lw_internal_search_representation"):
        if key in lw_payload:
            out[key] = lw_payload[key]
    if isinstance(lw_payload.get("sampler_bound"), Mapping):
        out["sampler_bound"] = dict(cast("Mapping[str, object]", lw_payload["sampler_bound"]))
        bound_rows: np.ndarray | PackedRows
        if not include_support_nodes:
            bound_rows = PackedRows.empty(int(cols_v))
        elif dropped_support_weight_classes:
            # C++ `cap_supports_class_atomic` buckets supports by raw binary Hamming weight across all `tb`.
            row_weights = (
                supports_rows.hamming_weights()
                if isinstance(supports_rows, PackedRows)
                else np.asarray(supports_rows, dtype=np.int64).sum(axis=1)
            )
            keep_mask = ~np.isin(np.asarray(row_weights, dtype=np.int64), dropped_support_weight_classes)
            bound_rows = supports_rows[keep_mask]
        else:
            bound_rows = supports_rows
        search_pipeline._recheck_sampler_bound(
            out,
            search_pipeline._sampler_bound_counts(lw_payload),
            bound_rows,
            tb=int(tb),
        )
        low_weight_summary["sampler_bound"] = dict(cast("Mapping[str, object]", out["sampler_bound"]))
    if store_in is not None and str(store_in).strip():
        low_weight_summary["codeword_input_path"] = str(store_in)
    if store_out is not None and str(store_out).strip():
        low_weight_summary["codeword_output_path"] = str(store_out)
        if "codeword_output_rows" in lw_payload:
            low_weight_summary["codeword_output_rows"] = int(lw_payload.get("codeword_output_rows", 0) or 0)
        if "codeword_output_storage" in lw_payload:
            low_weight_summary["codeword_output_storage"] = str(lw_payload.get("codeword_output_storage", ""))
    out["low_weight"] = low_weight_summary
    out["low_weight_used"] = low_weight_summary["low_weight_used"]
    if "low_weight_stop_reason" in lw_payload:
        # Where every automorphism route reports why its search ended (the guide's "Stopping rules").
        out["low_weight_stop_reason"] = lw_payload["low_weight_stop_reason"]
    # The method that produced the rows ("bz", "count" or "exhaustive" when certification or the enumeration
    # answered), as on Desauto; the request when the stage reports none.
    out["low_weight_method"] = str(lw_payload.get("low_weight_method") or low_weight_method)
    if rows_split_declined is not None:
        count, nontrivial = direct_sum.component_counts(prepared.component_labels)
        out["direct_sum"] = {
            "requested": True,
            "component_count": count,
            "nontrivial_count": nontrivial,
            "applied": False,
            "reason": rows_split_declined,
        }
    elif isinstance(lw_payload.get("direct_sum"), dict):
        out["direct_sum"] = dict(lw_payload["direct_sum"])
        direct_sum.annotate_isomorphism_classes(
            out,
            lw_payload.get("components"),
            list(cast(Any, out.get("generators")) or []),
        )
    if profile:
        out["profile"] = {"peak_rss_mb": _peak_rss_mb()}
    return out


def _peak_rss_mb() -> float:
    """Peak resident memory of this process and its finished helpers, in MB (as Desauto reports it)."""
    import resource

    scale = 2**20 if sys.platform == "darwin" else 2**10
    usage = (resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return max(usage) / scale
