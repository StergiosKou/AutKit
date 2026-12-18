"""Native permutation-group intersections and involution classes.

Work is bounded by the call deadline, stored entries and optional node limits.
Native searches release the GIL.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np

from ..automorphism import graph_automorphism_backends as _graph
from ..automorphism.binary_code_helpers import exact_enumeration_memory_budget_bytes
from ..automorphism.leon_compat import parse_order_token_to_int
from ..automorphism.permutation_validation import validate_image_permutation
from ..runtime.deadline import DeadlineExceeded, remaining_sec

# Search-node bound of the backtracks (0 = none): by default only the call
# deadline and the entry budget stop a computation.
DEFAULT_MAX_NODES = 0
# Ceiling on stored permutation entries (4 bytes each): 1 GiB of chain storage.
DEFAULT_MAX_ENTRIES = 1 << 28


def _rows(generators: object, degree: int, *, name: str) -> np.ndarray:
    """Strictly validated zero-based image rows of length `degree`, as one `int32` array."""
    if int(degree) < 0:
        raise ValueError("degree must be non-negative")
    if isinstance(generators, np.ndarray) and generators.ndim != 2:
        raise ValueError(f"{name} generators must be a two-dimensional array")
    rows = [
        validate_image_permutation(row, int(degree), name=f"{name} generator {index}")
        for index, row in enumerate(cast(Iterable[object], generators))
    ]
    return np.ascontiguousarray(np.asarray(rows, dtype=np.int32).reshape(len(rows), int(degree)))


def _finish(payload: dict[str, Any], *, degree: int, label: str) -> dict[str, object]:
    status = payload.get("status")
    if status == "timeout":
        raise DeadlineExceeded(f"{label} reached the call deadline")
    if status != "ok":
        raise RuntimeError(f"{label} exceeded its budget: {payload.get('message')}")
    generators = [list(map(int, row)) for row in payload["generators"]]
    return {**payload, "cols": int(degree), "generators": generators, "generator_count": len(generators)}


def _native() -> Any:
    native = _graph._graph_pipeline_nb
    if native is None:
        raise RuntimeError("permutation-group computations require the native graph binding; run make build")
    return native


def _max_entries(max_entries: int | None, memory_budget_mb: int) -> int:
    """An explicit `max_entries`, else half the memory budget in 4-byte entries, capped."""
    if max_entries is not None:
        return int(max_entries)
    return min(DEFAULT_MAX_ENTRIES, exact_enumeration_memory_budget_bytes(memory_budget_mb) // (4 * 2))


def intersect_groups(
    left: object,
    right: object,
    degree: int,
    *,
    left_order: object = None,
    right_order: object = None,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_entries: int | None = None,
    memory_budget_mb: int = 0,
) -> dict[str, object]:
    """`<left> ∩ <right>` for two generator sets on `degree` points.

    Containment is decided first: an orbit test, then membership in the other
    group's chain (the contained group's own chain gives the order).
    Otherwise the smaller group's chain is searched, filtered by the other.
    A declared `left_order`/`right_order` is checked against the order
    of every chain the computation built. `memory_budget_mb` (0 = the shared
    default) sizes the entry budget when `max_entries` is not given.

    Returns:
        Exact decimal order and all generator rows, with native search metadata.
        Storage defaults follow the guide's group-intersection limits.

    Raises:
        DeadlineExceeded: The call deadline passes.
        RuntimeError: A count budget is exceeded or a declared order disagrees.
    """
    payload = _native().run_group_intersection(
        _rows(left, degree, name="left"),
        _rows(right, degree, name="right"),
        int(degree),
        int(max_nodes),
        _max_entries(max_entries, memory_budget_mb),
        remaining_sec() or 0.0,
    )
    result = _finish(payload, degree=degree, label="group intersection")
    for side, declared in (("left", left_order), ("right", right_order)):
        computed = str(result.get(f"{side}_order") or "")
        if declared is not None and computed and parse_order_token_to_int(declared) != int(computed):
            raise RuntimeError(f"{side} declared group order {declared} does not match its generators ({computed})")
    return result


def block_stabilizer(
    generators: object,
    degree: int,
    *,
    n_blocks: int,
    fix_blocks: bool,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_entries: int | None = None,
    memory_budget_mb: int = 0,
) -> dict[str, object]:
    """Elements of `<generators>` that map the blocks `{j, n+j, ...}` onto blocks.

    With `fix_blocks` the elements must fix every block (the kernel of the
    block action). When every generator qualifies the group itself is
    returned (`method="generators"`); otherwise its chain is searched
    (`method="search"`). `group_order` is the order of `<generators>`.
    `memory_budget_mb` (0 = the shared default) sizes the entry budget when
    `max_entries` is not given.
    """
    payload = _native().run_block_stabilizer(
        _rows(generators, degree, name="group"),
        int(degree),
        int(n_blocks),
        bool(fix_blocks),
        int(max_nodes),
        _max_entries(max_entries, memory_budget_mb),
        remaining_sec() or 0.0,
    )
    return _finish(payload, degree=degree, label="block stabilizer")


def rowspace_stabilizer(
    generators: object,
    degree: int,
    *,
    packed_basis: np.ndarray,
    pivots: Iterable[int],
    max_nodes: int = DEFAULT_MAX_NODES,
    max_entries: int | None = None,
    memory_budget_mb: int = 0,
) -> dict[str, object]:
    """Elements of `<generators>` preserving the GF(2) rowspace of RREF `(packed_basis, pivots)`.

    When every generator preserves the rowspace the group itself is returned
    (`method="generators"`); otherwise its stabilizer chain is searched with
    basis-support prefix pruning (`method="search"`).
    """
    basis_u64 = np.ascontiguousarray(packed_basis, dtype=np.uint64)
    if basis_u64.ndim != 2:
        raise ValueError("packed_basis must be a two-dimensional uint64 array")
    pivots_i32 = np.ascontiguousarray(np.asarray(list(pivots), dtype=np.int32).reshape(-1))
    payload = _native().run_rowspace_stabilizer(
        _rows(generators, degree, name="group"),
        int(degree),
        basis_u64,
        pivots_i32,
        int(max_nodes),
        _max_entries(max_entries, memory_budget_mb),
        remaining_sec() or 0.0,
    )
    return _finish(payload, degree=degree, label="rowspace stabilizer")


def lex_first_generators(
    generators: object,
    degree: int,
    *,
    max_work: int,
    max_entries: int | None = None,
    memory_budget_mb: int = 0,
) -> list[list[int]] | None:
    """The lexicographically first generating set of `<generators>`, or `None` past `max_work`.

    Repeatedly takes the least element, read as its image tuple, outside the
    subgroup generated by the elements taken so far. The work count is
    deterministic, so the same input always returns or always gives `None`.
    The allowance is approximate: sorting and allocator costs are not charged.

    Raises:
        DeadlineExceeded: The call deadline passes.
    """
    payload = _native().run_lex_first_generators(
        _rows(generators, degree, name="group"),
        int(degree),
        int(max_work),
        _max_entries(max_entries, memory_budget_mb),
        remaining_sec() or 0.0,
    )
    if payload.get("status") == "capped":
        return None
    return cast("list[list[int]]", _finish(payload, degree=degree, label="lex-first generators")["generators"])


def involution_classes(
    generators: object,
    n_qubits: int,
    *,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_entries: int | None = None,
    memory_budget_mb: int = 0,
) -> dict[str, object]:
    """Find involutive qubit-permutation classes in a local-Clifford group.

    Tripled generators define the qubit image and its axis-uniform subgroup.
    Classes are orbits under conjugation by that subgroup's qubit image.
    A Sylow 2-subgroup supplies candidates for exact conjugacy tests.

    Args:
        generators: Permutations of 3*n_qubits axis points, a*n+q naming axis
            a of qubit q.
        n_qubits: Physical qubit count.
        max_nodes: Search-node ceiling; 0 leaves it to time and storage.
        max_entries: Stored-permutation-entry cap, or the guide's derived limit.
        memory_budget_mb: Memory budget used when max_entries is unset.

    Returns:
        representatives is an int32 array of lifted automorphisms, one per class,
        identity first when present, then increasing qubit-permutation order.
        class_sizes contains None for sizes unknown after a stop. conjugators
        is an int32 generator array for the axis-uniform subgroup. Order fields
        are group_order, qubit_group_order, conjugating_order and sylow_order;
        conjugating_is_group records the conjugator check. Counters are
        sylow_classes, conjugacy_tests, cosets, nodes and peak_entries (peak live
        stored entries). complete records whether all classes were found.
        A node or entry limit keeps found classes with complete=False.
        Every live chain, orbit, representative/copy, coset, conjugator and lifted
        array is charged before allocation, including Python class-size storage.

    Raises:
        DeadlineExceeded: The call deadline passes.
    """
    degree = 3 * int(n_qubits)
    payload = dict(
        _native().run_involution_classes(
            _rows(generators, degree, name="group"),
            int(n_qubits),
            int(max_nodes),
            _max_entries(max_entries, memory_budget_mb),
            remaining_sec() or 0.0,
        )
    )
    if payload.get("status") == "timeout":
        raise DeadlineExceeded("involution class search reached the call deadline")
    payload["class_sizes"] = [int(x) if x else None for x in payload["class_sizes"]]
    payload["complete"] = payload["status"] == "ok"
    return payload


__all__ = ["DEFAULT_MAX_ENTRIES", "DEFAULT_MAX_NODES", "block_stabilizer", "intersect_groups", "involution_classes"]
