"""Join searched automorphisms with a validated defining-row seed.

Tripled quantum layouts also use uniform axis maps preserving the code.
"""

from __future__ import annotations

import itertools
import math
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import cast

import numpy as np

from .._linalg.gf2_rref import gf2_rref_basis
from .._linalg.packing import PackedRows
from ..matrix_io import as_bin_matrix
from ..runtime.deadline import DeadlineExceeded, call_deadline, remaining_sec
from .certification import _subgroup_order_entry_limit, _validated_permutations_preserving_binary_rowspace
from .graph_automorphism_backends import _perm_group_order_from_generators
from .permutation_validation import validate_image_permutation

SEED_JOIN_SCOPE = "validated-subgroup-of-code-automorphisms"
"""Scope of a joined group: a validated subgroup, never a full-group certificate."""

_SEED_TIME_SHARE = 0.5
"""Share of the time left before the call deadline that the seed may take."""

_OPTIONAL_SEED_ERRORS = (RuntimeError, MemoryError, OSError, ValueError)

_SATURATED_STABILIZER_ENUM_LIMIT = 4096
"""Largest finite stabilizer order enumerated by BFS to recover exact A ∩ Aut(C) when A ⊈ Aut(C)."""


def _enumerate_small_group_extra_elements(
    generators: Sequence[np.ndarray], *, degree: int, limit: int
) -> list[np.ndarray]:
    """Non-identity elements of <generators> beyond `generators` themselves, capped at `limit` group elements."""
    identity = np.arange(degree, dtype=np.int64)
    identity_key = identity.tobytes()
    seen: set[bytes] = {identity_key}
    queue: deque[np.ndarray] = deque([identity])
    gen_keys: set[bytes] = {identity_key}
    unique_gens: list[np.ndarray] = []
    for gen in generators:
        key = gen.tobytes()
        if key not in gen_keys:
            gen_keys.add(key)
            unique_gens.append(gen)
    if not unique_gens:
        return []
    extras: list[np.ndarray] = []
    while queue and len(seen) < limit:
        current = queue.popleft()
        for gen in unique_gens:
            nxt = current[gen]
            key = nxt.tobytes()
            if key not in seen:
                seen.add(key)
                queue.append(nxt)
                if key not in gen_keys:
                    extras.append(nxt)
                if len(seen) >= limit:
                    break
    return extras


def uniform_axis_automorphisms(matrix: np.ndarray) -> list[list[int]]:
    """The non-identity uniform axis permutations that preserve a tripled rowspace.

    Column `b*n + q` holds axis `b` of qubit `q`. A uniform axis permutation
    applies one permutation of the three axes to every qubit; it is returned
    when it maps the rowspace of `matrix` onto itself.

    Args:
        matrix: Binary `[X|Z|X+Z]` matrix with `3n` columns.

    Returns:
        The preserving permutations as image lists (column `j` moves to `p[j]`).
    """
    checks = as_bin_matrix(matrix)
    degree = int(checks.shape[1])
    n = degree // 3
    candidates: list[np.ndarray] = []
    for sigma in itertools.permutations(range(3)):
        if sigma == (0, 1, 2):
            continue
        candidates.append(np.concatenate([sigma[b] * n + np.arange(n, dtype=np.int64) for b in range(3)]))
    basis, pivot_list = gf2_rref_basis(checks)
    preserved = _validated_permutations_preserving_binary_rowspace(
        basis, np.asarray(pivot_list, dtype=np.int64), list(enumerate(candidates)), len(candidates), rows=checks
    )
    return [perm.tolist() for perm, kept in zip(candidates, preserved, strict=True) if kept]


def _defining_rows_group(
    matrix: np.ndarray, *, tb: int, threads: int, tmp_dir: str | None
) -> tuple[list[list[int]], int] | None:
    """Generators and order of the group preserving the defining rows (Traces, no search).

    `None` when Traces returns no validated, completely captured generator set.
    """
    from .._finder.graph import _find_graph_automorphisms_impl
    from .result_normalization import _extract_generators, _extract_order, _order_int

    payload = _find_graph_automorphisms_impl(
        matrix, low_weight_method="none", tb=int(tb), threads=int(threads), tmp_dir=tmp_dir, max_generators=-1
    )
    order = _order_int(_extract_order(payload))
    if (
        payload.get("status") != "ok"
        or payload.get("validated_result") is not True
        or payload.get("generator_capture_complete") is not True
        or order is None
    ):
        return None
    degree = int(matrix.shape[1])
    generators = [
        validate_image_permutation(g, degree, name="defining-rows generator").tolist()
        for g in _extract_generators(payload)
    ]
    return generators, order


def _nontrivial(generators: Sequence[Sequence[int]]) -> list[list[int]]:
    """Distinct non-identity generators, in first-seen order."""
    seen: set[tuple[int, ...]] = set()
    out: list[list[int]] = []
    for generator in generators:
        key = tuple(int(x) for x in generator)
        if key in seen or all(image == source for source, image in enumerate(key)):
            continue
        seen.add(key)
        out.append(list(key))
    return out


def join_defining_rows_seed(
    payload: dict[str, object],
    matrix: np.ndarray,
    *,
    tb: int,
    threads: int = 0,
    tmp_dir: str | None = None,
) -> dict[str, object]:
    """Join an uncertified searched group with a defining-row seed.

    Eligibility and scope follow the guide's seed-join policy.
    The seed uses at most _SEED_TIME_SHARE of the remaining time.

    Args:
        payload: Validated engine result, updated in place.
        matrix: Defining rows in the result's column layout.
        tb: Column block count; 3 also includes uniform axis maps.
        threads: Worker threads for the seed search.
        tmp_dir: Scratch directory for the seed search.

    Returns:
        The same payload, with seed_join following find_code_automorphisms' raw
        record schema. A larger join replaces generators, order and orders;
        a contained seed leaves the searched group unchanged.
    """
    from .orbit_closure import defining_parts
    from .result_normalization import _extract_generators, _extract_order, _order_int

    if payload.get("status") != "ok" or payload.get("low_weight_method") == "none":
        return payload
    if payload.get("low_weight_used") is False:
        return payload  # no search ran: supplied rows, a store or the defining rows
    search_order = _order_int(_extract_order(payload))
    if search_order is None:
        return payload  # no group (a search-only run, or a capped order)
    record: dict[str, object] = {"status": "skipped", "result_scope": SEED_JOIN_SCOPE}
    payload["seed_join"] = record
    if payload.get("low_weight_used") is not True:
        record["reason"] = "the result does not record whether a codeword search ran"
        return payload
    if payload.get("tb", tb) != int(tb):
        record["reason"] = f"the result's block layout (tb={payload.get('tb')}) is not the seed's (tb={int(tb)})"
        return payload
    if payload.get("complete_code_automorphism_result") is True:
        record["reason"] = "full code group certified"
        return payload
    if (
        payload.get("validated_result") is not True
        or payload.get("returned_generator_order_exact") is not True
        or payload.get("generators_truncated") is True
    ):
        record["reason"] = "searched group has no validated generators of exact order"
        return payload
    record["search_order"] = str(search_order)
    try:
        left = remaining_sec()
    except DeadlineExceeded:
        record["reason"] = "call deadline reached"
        return payload
    started = time.perf_counter()
    checks = as_bin_matrix(matrix)
    degree = int(checks.shape[1])
    searched = [list(map(int, g)) for g in _extract_generators(payload)]
    try:
        with call_deadline(None if left is None else left * _SEED_TIME_SHARE):
            # The search may already have computed the group for its orbit closure.
            parts = defining_parts(checks, tb=tb, threads=threads, tmp_dir=tmp_dir)
            if parts is None:
                record["reason"] = "the defining-rows group has no validated complete generator set"
                return payload
            rows_generators, rows_order, axis_maps = parts
            seed = _nontrivial(rows_generators + axis_maps)
            limit = _subgroup_order_entry_limit()
            seed_order, seed_capped = (
                (rows_order, False)
                if not axis_maps
                else _perm_group_order_from_generators(seed, degree, max_permutation_entries=limit)
            )
            joined = _nontrivial(searched + seed)
            joined_order, joined_capped = _perm_group_order_from_generators(
                joined, degree, max_permutation_entries=limit
            )
    except DeadlineExceeded:
        record.update(reason="seed did not fit in its share of the time left", time_sec=time.perf_counter() - started)
        return payload
    record.update(
        rows_order=str(rows_order),
        uniform_axis_maps=len(axis_maps),
        seed_generator_count=len(seed),
        time_sec=time.perf_counter() - started,
    )
    if seed_capped or joined_capped:
        record["reason"] = "Schreier-Sims reached its memory bound"
        return payload
    record.update(seed_order=str(seed_order), joined_order=str(joined_order))
    if joined_order <= search_order:
        record["status"] = "contained"
        return payload
    record["status"] = "joined"
    _adopt_joined_group(payload, record, joined, joined_order, basis="seed-join")
    return payload


def _adopt_joined_group(
    payload: dict[str, object], record: dict[str, object], joined: list[list[int]], joined_order: int, *, basis: str
) -> None:
    """Make `joined`, validated generators of exact order `joined_order`, the group of `payload`.

    The joined group need not stabilize the searched invariant rows: it is
    scoped as a validated subgroup, and the searched group's exactness stays
    only in `record` as provenance. `basis` names the join in `order_basis`.
    """
    record["search_exact_backend"] = payload.get("exact_backend") is True
    payload["exact_backend"] = False
    for key in ("desauto_result_scope", "automorphism_result_scope", "result_scope", "scope"):
        if key in payload:
            payload[key] = SEED_JOIN_SCOPE
    payload["generators"] = joined
    payload["generator_count"] = len(joined)
    payload["order"] = joined_order if type(payload.get("order")) is int else str(joined_order)
    if isinstance(payload.get("orders"), dict) and payload["orders"]:
        payload["orders"] = {basis.replace("-", "_"): str(joined_order)}
    for key in ("generator_count_parsed",):
        if key in payload:
            payload[key] = len(joined)
    for key in ("order_from_returned_generators", "generated_subgroup_order"):
        if key in payload:
            payload[key] = str(joined_order)
    if "order_matches_backend_reported_order" in payload:
        payload["order_matches_backend_reported_order"] = False
    payload.update(
        generator_capture_complete=True,
        generators_truncated=False,
        returned_generator_order_exact=True,
        order_schreier_sims_capped=False,
        order_basis=basis,
        order_lower_bound_only=True,
    )


def saturated_weights(search: Mapping[str, object]) -> list[int]:
    """The lightest watched classes of a search that had passed its saturation stop when the search ended.

    The stop's own test on a prefix of the watched classes, lightest first:
    every row produced `saturationMinHits` times and the summed one-more
    statistic below `saturationTarget`. A search that reached its stop
    returns every watched class; one that was cut returns those that had
    saturated before the cut, possibly none.
    """
    classes = search.get("saturation_classes")
    target = search.get("saturation_target")
    if not isinstance(classes, Mapping) or not isinstance(target, (int, float)) or not target > 0.0:
        return []
    total = 0.0
    weights: list[int] = []
    for weight in sorted(classes, key=int):
        counts = classes[weight]
        hits, distinct = int(counts["hits"]), int(counts["distinct"])
        if counts.get("truncated") or int(counts["below_min_hits"]) or hits <= distinct:
            break
        total += math.exp(math.log1p(distinct) + hits * math.log1p(-1.0 / (distinct + 1.0)))
        if not total < float(target):
            break
        weights.append(int(weight))
    return weights


def join_saturated_classes(
    payload: dict[str, object],
    search: Mapping[str, object],
    rows: np.ndarray | PackedRows,
    matrix: np.ndarray,
    *,
    tb: int,
    basis: np.ndarray,
    pivots: Sequence[int],
    max_bytes: int,
    threads: int = 0,
    tmp_dir: str | None = None,
) -> dict[str, object]:
    """Join an uncertified search group with the group of its saturated classes.

    The exact stage solved every class the search kept, and a class that had
    not saturated when the search ended (a cut search, or a class beyond
    those it watched) may miss rows, which shrinks the group. The classes
    that had passed the stop (`saturated_weights`) are an invariant set of
    their own: if they are complete, the code's group preserves them, so the
    group that preserves them and the code contains the group of every class
    kept. That group is found without a search of the code: the stabilizer
    of those rows (Traces) is taken, and each generator is checked against
    the code. When every one passes, the stabilizer is that group whole; the
    passing ones are joined with the searched group either way, so the
    result only grows and every generator preserves the code.

    Applies on the layouts whose search weight is the exact stage's (`tb` 1
    and 3), to rows of at most `max_bytes` dense bytes, within
    `_SEED_TIME_SHARE` of the time left. `payload["saturated_classes_join"]`
    records the classes, the stabilizer's order and what the join did.
    """
    from ..low_weight.finalization import _block_support_row_weights
    from .result_normalization import _extract_generators, _extract_order, _order_int

    search_order = _order_int(_extract_order(payload))
    if (
        int(tb) not in (1, 3)
        or payload.get("status") != "ok"
        or search_order is None
        or payload.get("complete_code_automorphism_result") is True
        or payload.get("validated_result") is not True
        or payload.get("returned_generator_order_exact") is not True
        or payload.get("generators_truncated") is True
    ):
        return payload
    weights = saturated_weights(search)
    if not weights:
        return payload
    packed = rows if isinstance(rows, PackedRows) else PackedRows.from_dense(np.asarray(rows, dtype=np.uint8))
    row_weights = packed.hamming_weights() if int(tb) == 1 else _block_support_row_weights(packed, int(tb))
    kept = np.unique(row_weights[row_weights > 0])
    if kept.size == 0 or int(kept.max()) <= weights[-1]:
        return payload  # every class solved had saturated: the searched group is theirs
    classes = cast("Mapping[str, Mapping[str, object]]", search["saturation_classes"])
    # A class the feed holds with another count than the search saw (completion, closure) is not the one it tested.
    whole: list[int] = []
    for weight in weights:
        if int(np.count_nonzero(row_weights == weight)) != int(cast(int, classes[str(weight)]["distinct"])):
            break
        whole.append(weight)
    if not whole:
        return payload
    chosen = packed[np.flatnonzero(np.isin(row_weights, whole))]
    record: dict[str, object] = {
        "status": "skipped",
        "weights": whole,
        "rows": int(len(chosen)),
        "search_order": str(search_order),
    }
    payload["saturated_classes_join"] = record
    if len(chosen) * int(chosen.cols) > int(max_bytes):
        record["reason"] = "the saturated classes pass the memory bound"
        return payload
    try:
        left = remaining_sec()
    except DeadlineExceeded:
        record["reason"] = "call deadline reached"
        return payload
    started = time.perf_counter()
    degree = int(chosen.cols)
    try:
        with call_deadline(None if left is None else left * _SEED_TIME_SHARE):
            found = _defining_rows_group(chosen.dense().astype(np.int8), tb=int(tb), threads=threads, tmp_dir=tmp_dir)
            if found is None:
                record["reason"] = "the stabilizer of the saturated classes has no validated complete generator set"
                return payload
            generators, stabilizer_order = found
            candidates = [np.asarray(generator, dtype=np.int64) for generator in generators]
            matrix_bin = as_bin_matrix(matrix)
            basis_arr = np.asarray(basis)
            pivots_arr = np.asarray(pivots, dtype=np.int64)
            preserved = _validated_permutations_preserving_binary_rowspace(
                basis_arr,
                pivots_arr,
                list(enumerate(candidates)),
                len(candidates),
                rows=matrix_bin,
            )
            valid = [perm.tolist() for perm, kept_one in zip(candidates, preserved, strict=True) if kept_one]
            extra_valid: list[list[int]] = []
            rowspace_exact = False
            if len(valid) < len(candidates) and len(candidates) > 0:
                from .._finder.group_intersection import rowspace_stabilizer
                from .._linalg.packing import pack_rows

                # When A = Stab(chosen) does not preserve C whole, individual generators in A ∩ Aut(C)
                # need not generate A ∩ Aut(C); compute the exact intersection via the C++ stabilizer chain.
                try:
                    rs = rowspace_stabilizer(
                        candidates,
                        degree,
                        packed_basis=pack_rows(basis_arr),
                        pivots=pivots_arr.tolist(),
                        max_nodes=10_000_000,
                    )
                    extra_valid = [list(map(int, row)) for row in cast(list[list[int]], rs["generators"])]
                    rowspace_exact = True
                except RuntimeError:
                    if 1 < int(stabilizer_order) <= _SATURATED_STABILIZER_ENUM_LIMIT:
                        extra_candidates = _enumerate_small_group_extra_elements(
                            candidates, degree=degree, limit=int(stabilizer_order)
                        )
                        if extra_candidates:
                            extra_preserved = _validated_permutations_preserving_binary_rowspace(
                                basis_arr,
                                pivots_arr,
                                list(enumerate(extra_candidates)),
                                len(extra_candidates),
                                rows=matrix_bin,
                            )
                            extra_valid = [
                                perm.tolist()
                                for perm, kept_one in zip(extra_candidates, extra_preserved, strict=True)
                                if kept_one
                            ]
            searched = [list(map(int, g)) for g in _extract_generators(payload)]
            joined = _nontrivial(searched + (extra_valid if rowspace_exact else valid + extra_valid))
            joined_order, capped = _perm_group_order_from_generators(
                joined, degree, max_permutation_entries=_subgroup_order_entry_limit()
            )
    except DeadlineExceeded:
        record.update(
            reason="the join did not fit in its share of the time left", time_sec=time.perf_counter() - started
        )
        return payload
    except _OPTIONAL_SEED_ERRORS as exc:
        remaining_sec()  # the caller's own deadline propagates
        record.update(reason=f"{type(exc).__name__}: {str(exc)[:200]}", time_sec=time.perf_counter() - started)
        return payload
    record.update(
        stabilizer_order=str(stabilizer_order),
        stabilizer_generators=len(candidates),
        generators_preserving_code=len(valid),
        time_sec=time.perf_counter() - started,
    )
    if capped:
        record["reason"] = "Schreier-Sims reached its memory bound"
        return payload
    record["joined_order"] = str(joined_order)
    if joined_order <= search_order:
        record["status"] = "contained"
        return payload
    record["status"] = "joined"
    _adopt_joined_group(payload, record, joined, int(joined_order), basis="saturated-classes-join")
    return payload


TIMEOUT_GROUP_KEY = "timeout-group"
"""Call-cache key of the seed a timed-out call returns (`ensure_timeout_seed`)."""

_SEED_RESULT_MARGIN_SEC = 0.01
"""Time a cut call keeps after its seed, before the deadline, to build its timed-out result."""

_PENDING_SEED_KEY = "timeout-seed-pending"
"""Call-cache key of the defining rows whose seed a cut call computes (`prepare_timeout_seed`)."""


def _seed_key(matrix: np.ndarray, tb: int) -> tuple[object, ...]:
    from .orbit_closure import _matrix_key

    return ("defining-seed", *_matrix_key(matrix, tb))


def defining_seed(
    matrix: np.ndarray, *, tb: int, threads: int = 0, tmp_dir: str | None = None
) -> tuple[list[list[int]], int] | None:
    """The validated defining-row seed (with the uniform axis maps for `tb=3`) and its exact order, kept per call.

    `None` when the defining-rows group has no validated complete generator
    set or its order passes Schreier-Sims's memory bound.
    """
    from .orbit_closure import defining_parts
    from .search_policy import call_cache

    cache = call_cache()
    key = _seed_key(matrix, tb)
    if cache is not None and key in cache:
        return cache[key]  # type: ignore[return-value]
    checks = as_bin_matrix(matrix)
    parts = defining_parts(checks, tb=tb, threads=threads, tmp_dir=tmp_dir)
    found: tuple[list[list[int]], int] | None = None
    if parts is not None:
        rows_generators, rows_order, axis_maps = parts
        seed = _nontrivial(rows_generators + axis_maps)
        order, capped = (
            (rows_order, False)
            if not axis_maps
            else _perm_group_order_from_generators(
                seed, int(checks.shape[1]), max_permutation_entries=_subgroup_order_entry_limit()
            )
        )
        found = None if capped else (seed, int(order))
    if cache is not None:
        cache[key] = found
    return found


def prepare_timeout_seed(matrix: np.ndarray, *, tb: int, threads: int = 0, tmp_dir: str | None = None) -> None:
    """Under a call deadline, name the defining rows whose seed the call returns if its exact stage is cut.

    Nothing is computed here: a call that finishes never needs the seed. A
    cut call computes it in the time its deadline still leaves
    (`ensure_timeout_seed`), which a helper's reserve keeps for building the
    timed-out result. The seed runs only where its graph is solved in process
    (`exact_stage_in_process` on its columns and rows): a wider one would
    need a helper process, whose start and stop belong to no stage of the
    call.
    """
    from ..runtime.deadline import exact_stage_in_process
    from .search_policy import call_cache

    cache = call_cache()
    if cache is None or remaining_sec() is None:
        return
    # The matrix's own shape: a SciPy sparse matrix is not an array to NumPy, and the seed reads it as given.
    if not hasattr(matrix, "shape"):
        matrix = np.asarray(matrix)
    rows, cols = (int(size) for size in matrix.shape)
    if exact_stage_in_process(rows + cols):
        # Small by the check above: a dense copy (of a SciPy sparse matrix too) is what the seed reads.
        cache[_PENDING_SEED_KEY] = (as_bin_matrix(matrix), int(tb), int(threads), tmp_dir)


def ensure_timeout_seed() -> dict[str, object] | None:
    """The group a cut call returns: the defining-row seed, computed now if it fits in the time left; else `None`.

    A cut call returns the defining-rows group when it fits in the reserve:
    the seed runs in process in the helper reserve (`in_helper_reserve`),
    under the call deadline, and is passed over when the deadline passes
    first, or when it fails.
    """
    from ..runtime.deadline import in_helper_reserve
    from .search_policy import call_cache

    cache = call_cache()
    if cache is None:
        return None
    found = cache.get(TIMEOUT_GROUP_KEY)
    if isinstance(found, dict):
        return found
    pending = cache.pop(_PENDING_SEED_KEY, None)
    if pending is None:
        return None
    matrix, tb, threads, tmp_dir = pending  # type: ignore[misc]
    try:
        left = remaining_sec()
        if left is None or left <= _SEED_RESULT_MARGIN_SEC:
            return None
        # The seed stops at the margin before the deadline that building the timed-out result takes.
        with in_helper_reserve(), call_deadline(left - _SEED_RESULT_MARGIN_SEC):
            defining_seed(matrix, tb=tb, threads=threads, tmp_dir=tmp_dir)
    except (DeadlineExceeded, *_OPTIONAL_SEED_ERRORS):
        return None
    seed = timeout_seed(matrix, tb=tb)
    if seed is not None:
        cache[TIMEOUT_GROUP_KEY] = seed
    return seed


def timeout_seed(matrix: np.ndarray, *, tb: int) -> dict[str, object] | None:
    """The seed this call already computed, as the group a cut call returns; `None` when there is none."""
    from .search_policy import call_cache

    cache = call_cache()
    found = None if cache is None else cache.get(_seed_key(matrix, tb))
    if not found:
        return None
    generators, order = found  # type: ignore[misc]
    return {"generators": [list(map(int, g)) for g in generators], "order": str(order), "source": "defining-rows"}


@contextmanager
def timeout_seed_guard(
    matrix: np.ndarray, *, tb: int, threads: int = 0, tmp_dir: str | None = None, rows_supplied: bool = False
) -> Iterator[None]:
    """Run an exact-backend lane so that a deadline cutting it leaves the defining-row seed as its group.

    Under a call deadline the defining rows are named first
    (`prepare_timeout_seed`); a `DeadlineExceeded` from the enclosed lane then
    carries their seed in its evidence (`timeout_group`) when it fits in the
    time left (`ensure_timeout_seed`), which the facade returns as a verified
    subgroup. Every exact backend (Desauto, Traces, nauty) runs inside one. A
    search on supplied rows or a store (`rows_supplied`) asks for the group
    that also keeps those rows, which the defining-row seed need not do: it
    returns no seed.
    """
    if not rows_supplied:
        prepare_timeout_seed(matrix, tb=tb, threads=threads, tmp_dir=tmp_dir)
    try:
        yield
    except DeadlineExceeded as exc:
        seed = ensure_timeout_seed()
        if seed is not None:
            exc.evidence.setdefault("timeout_group", seed)
        raise


__all__ = [
    "SEED_JOIN_SCOPE",
    "TIMEOUT_GROUP_KEY",
    "defining_seed",
    "ensure_timeout_seed",
    "join_defining_rows_seed",
    "join_saturated_classes",
    "prepare_timeout_seed",
    "saturated_weights",
    "timeout_seed",
    "timeout_seed_guard",
    "uniform_axis_automorphisms",
]
