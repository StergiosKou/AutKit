"""Find verified local-Clifford CSS frames through bounded row harvesting.

Detected frames support css-split low-weight searches.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from .._linalg.gf2_rref import binary_rows_rank, gf2_rref_rows
from .._linalg.packing import pack_rows
from ..runtime.deadline import default_low_weight_timeout, low_weight_share, remaining_sec
from .css_split import css_rowspace_decompose
from .symplectic_representation import _AXIS_MAP_COEFFS, coerce_axis_map_ids

# Default detection budget: pool size, exhaustive-enumeration rank limit,
# cluster pairs considered, ascent sweeps, and the shared candidate-evaluation
# budget `max_exact_evals`; the telemetry separates rank-only scores from
# full decompositions. All bounds are strict and deterministic so an explicit
# request costs bounded effort.
LC_CSS_POOL_CAP = 200
LC_CSS_ENUMERATION_RANK_LIMIT = 16
LC_CSS_HARVEST_CLASS_COUNT = 2
LC_CSS_TOP_CLUSTERS = 4
LC_CSS_MAX_CLUSTER_PAIRS = 6
LC_CSS_ASCENT_MAX_SWEEPS = 3
LC_CSS_MAX_EXACT_EVALS = 240
LC_CSS_GENERATOR_MAX_EXACT_EVALS = 32
LC_CSS_HARVEST_TRIALS = 512
LC_CSS_CONSISTENT_SUBSET_STARTS = 4
LC_CSS_MAX_RELATION_BYTES = 64 << 20
LC_CSS_ENUMERATION_BLOCK_ROWS = 4096
_STERN_PROBE_STAB_TARGET = 12

# Wording contract: every bounded miss is a statement about the search.
LC_CSS_MISS_PREFIX = "not found within this budget"

# Axis-map id (into `_AXIS_MAP_COEFFS`) sending symbol `p` -> X and symbol
# `q` -> Z for each ordered pair of distinct non-identity symbols
# (1 = X, 2 = Z, 3 = Y). This is exactly the S_3 of Pauli-symbol permutations.
_ORIENT_MAP_ID = {
    (1, 2): 0,  # X->X, Z->Z: identity
    (2, 1): 1,  # Z->X, X->Z: swap X<->Z
    (3, 2): 2,  # Y->X, Z->Z: swap X<->Y
    (1, 3): 3,  # X->X, Y->Z: swap Z<->Y
    (3, 1): 4,  # Y->X, X->Z: cycle X->Z->Y->X
    (2, 3): 5,  # Z->X, Y->Z: cycle X->Y->Z->X
}


@dataclass(frozen=True)
class LcCssBudget:
    """Resource bounds for local-Clifford CSS-frame detection.

    Counts are strict ceilings; zero budgets no activity except the explicit
    all-rows sentinels below. Bounds and truncations are disclosed in stats.

    Attributes:
        pool_cap: Harvested rows retained, including the generator pool.
        harvest_trials: Evaluations per probe stability batch; 0 skips both
            harvest paths. The probe stops at stability or the harvest cutoff.
        harvest_timeout_sec: Harvest cutoff in seconds. None uses the shared
            low-weight cutoff rule (none without a call deadline: the probe
            stops at stability); 0 skips harvesting.
        memory_budget_mb: Additional enumeration/relation cap in MiB; fractional
            values are accepted and 0 adds no memory cap.
        max_relation_bytes: Pairwise relation storage plus temporary bytes.
            The reported peak stays below it; a reduced pool streams smaller
            batches while retaining witnesses, which can take longer.
        max_exact_evals: Shared candidate-evaluation slots for identity,
            generator, cluster-pair and ascent stages, including cache hits.
            Final re-verification is counted separately and always runs.
        generator_max_exact_evals: Generator-stage share drawn from that budget;
            0 skips the stage.
        generator_pool_cap: Generator rows to color; 0 uses all supplied rows.
        enumeration_rank_limit: Largest rank for the enumeration harvest;
            higher ranks use a bounded Stern probe.
        enumeration_row_cap: Enumerated nonzero rows; 0 uses the whole rowspace.
        enumeration_block_rows: Streaming block size, rounded down to a power of
            two and reduced to fit memory.
        consistent_subset_starts: Conflict-free pool subsets to try.
        top_clusters: Clusters considered per start.
        max_cluster_pairs: Cluster pairs evaluated per start.
        ascent_max_sweeps: Coordinate-ascent sweeps per pair.
    """

    pool_cap: int = LC_CSS_POOL_CAP
    harvest_trials: int = LC_CSS_HARVEST_TRIALS
    harvest_timeout_sec: float | None = None
    memory_budget_mb: float = 0.0
    max_relation_bytes: int = LC_CSS_MAX_RELATION_BYTES
    max_exact_evals: int = LC_CSS_MAX_EXACT_EVALS
    generator_max_exact_evals: int = LC_CSS_GENERATOR_MAX_EXACT_EVALS
    generator_pool_cap: int = 0
    enumeration_rank_limit: int = LC_CSS_ENUMERATION_RANK_LIMIT
    enumeration_row_cap: int = 0
    enumeration_block_rows: int = LC_CSS_ENUMERATION_BLOCK_ROWS
    consistent_subset_starts: int = LC_CSS_CONSISTENT_SUBSET_STARTS
    top_clusters: int = LC_CSS_TOP_CLUSTERS
    max_cluster_pairs: int = LC_CSS_MAX_CLUSTER_PAIRS
    ascent_max_sweeps: int = LC_CSS_ASCENT_MAX_SWEEPS

    def disclosure(self) -> dict[str, object]:
        """Every bound, verbatim, for the payload."""
        return {
            "pool_cap": int(self.pool_cap),
            "harvest_trials": int(self.harvest_trials),
            "harvest_timeout_sec": None if self.harvest_timeout_sec is None else float(self.harvest_timeout_sec),
            "memory_budget_mb": float(self.memory_budget_mb),
            "max_relation_bytes": int(self.max_relation_bytes),
            "max_exact_evals": int(self.max_exact_evals),
            "generator_max_exact_evals": int(self.generator_max_exact_evals),
            "generator_pool_cap": int(self.generator_pool_cap),
            "enumeration_rank_limit": int(self.enumeration_rank_limit),
            "enumeration_row_cap": int(self.enumeration_row_cap),
            "enumeration_block_rows": int(self.enumeration_block_rows),
            "consistent_subset_starts": int(self.consistent_subset_starts),
            "top_clusters": int(self.top_clusters),
            "max_cluster_pairs": int(self.max_cluster_pairs),
            "ascent_max_sweeps": int(self.ascent_max_sweeps),
        }

    def memory_ceiling_bytes(self) -> int:
        """Bytes the enumeration and relation stages may occupy at peak."""
        ceiling = max(0, int(self.max_relation_bytes))
        if float(self.memory_budget_mb) > 0.0:
            ceiling = min(ceiling, int(float(self.memory_budget_mb) * float(1 << 20)))
        return ceiling


@dataclass
class LcCssDetection:
    """Result of the bounded LC-CSS detection.

    `found` is True only when the returned per-qubit `map_ids` were
    verified EXACTLY to send the rowspace onto a CSS-decomposable one
    (`dim S_X + dim S_Z == dim S` after mapping). `stats` disclose the
    budget, the harvest and coloring effort, the published peak memory of the
    enumeration and relation stages, and every truncation that shaped the
    search. On a miss they add `miss_reason` -- which always begins with
    "not found within this budget" -- and the best observed defect, which is an
    upper bound on the true minimum defect over all assignments, so a miss
    leaves membership in the LC-CSS class undecided.
    """

    found: bool
    map_ids: np.ndarray | None
    stats: dict[str, object] = field(default_factory=dict)


def _pauli_symbol_codes(rows_2n: np.ndarray) -> np.ndarray:
    """Per-qubit symbol code of `[X | Z]` rows: 0=I, 1=X, 2=Z, 3=Y."""
    n = int(rows_2n.shape[1]) // 2
    x = (rows_2n[:, :n] & 1).astype(np.int8)
    z = (rows_2n[:, n:] & 1).astype(np.int8)
    return (x + 2 * z).astype(np.int8)


def relation_stage_bytes(m: int, n: int, chunk_rows: int) -> int:
    """Peak resident + temporary bytes of the packed relation construction.

    The published figure is the sum of the three packed planes (X, Z, and the
    support mask), the `m x m` relation itself, and the largest simultaneous
    chunk working set: three `(chunk, m, words)` uint64 temporaries (the
    symbol difference, the shared support, and their intersection) plus six
    `(chunk, m)` byte-sized reductions. `_pairwise_relations` never
    allocates outside that set -- the `opposite` mask is recovered from the
    `same` intersection in place -- so the number is an upper bound.
    """
    m = max(0, int(m))
    if m == 0:
        return 0
    words = max(1, (int(n) + 63) // 64)
    chunk = max(1, min(int(chunk_rows), m))
    planes = 3 * m * words * 8
    packing = 4 * m * max(0, int(n))
    relation = m * m
    working = chunk * m * (24 * words + 6)
    return int(planes + packing + relation + working)


def _relation_plan(m: int, n: int, *, ceiling_bytes: int) -> tuple[int, int, int]:
    """Largest pool size and chunk that fit the ceiling: `(m, chunk, peak)`."""
    m = max(0, int(m))
    if m == 0:
        return 0, 1, 0
    ceiling = max(0, int(ceiling_bytes))
    fitted = 0
    for candidate in range(m, 0, -1):
        if relation_stage_bytes(candidate, n, 1) <= ceiling:
            fitted = candidate
            break
    if fitted == 0:
        return 0, 1, relation_stage_bytes(1, n, 1)
    chunk = 1
    for candidate_chunk in (fitted, fitted // 2, fitted // 4, 64, 16, 4, 1):
        if candidate_chunk >= 1 and relation_stage_bytes(fitted, n, candidate_chunk) <= ceiling:
            chunk = max(1, int(candidate_chunk))
            break
    return fitted, chunk, relation_stage_bytes(fitted, n, chunk)


def _pairwise_relations(sym: np.ndarray, *, chunk_rows: int = 64) -> np.ndarray:
    """Pairwise element relations: 0 disjoint, 1 same, 2 opposite, 3 conflict.

    Two harvested elements relate qubit-wise on their shared support: `same`
    when every shared symbol agrees (candidates for the same CSS side),
    `opposite` when every shared symbol differs (candidates for opposite
    sides), `conflict` otherwise (products mixing the sides; dropped).

    The relation is built from packed 64-bit symbol planes in row chunks, so
    the intermediate never grows with `m x m x n`; its peak is exactly
    `relation_stage_bytes`.
    """
    m = int(sym.shape[0])
    if m == 0:
        return np.zeros((0, 0), dtype=np.int8)
    x_plane = pack_rows(np.asarray(sym, dtype=np.int8) & 1)
    z_plane = pack_rows((np.asarray(sym, dtype=np.int8) >> 1) & 1)
    support = x_plane | z_plane
    rel = np.zeros((m, m), dtype=np.int8)
    chunk = max(1, min(int(chunk_rows), m))
    for start in range(0, m, chunk):
        stop = min(start + chunk, m)
        diff = x_plane[start:stop, None, :] ^ x_plane[None, :, :]
        diff |= z_plane[start:stop, None, :] ^ z_plane[None, :, :]
        shared = support[start:stop, None, :] & support[None, :, :]
        shared_any = shared.any(axis=2)
        block = np.zeros((stop - start, m), dtype=np.int8)
        block[shared_any] = 3
        disagree = shared & diff
        same_all = shared_any & ~disagree.any(axis=2)
        # (shared & diff) ^ shared == shared & ~diff: the agreeing positions
        # come from the disagreeing ones in place, so no fourth chunk-sized
        # temporary is ever live and the published peak stays a true bound.
        disagree ^= shared
        block[shared_any & ~disagree.any(axis=2)] = 2
        block[same_all] = 1
        del diff, shared, shared_any, disagree, same_all
        rel[start:stop] = block
        del block
    np.fill_diagonal(rel, 0)
    return rel


def _greedy_conflict_deletion(conflict: np.ndarray) -> np.ndarray:
    """Drop the highest-conflict element repeatedly until conflict-free."""
    m = int(conflict.shape[0])
    keep = np.ones(m, dtype=bool)
    while True:
        degrees = (conflict & keep[None, :] & keep[:, None]).sum(axis=1)
        degrees[~keep] = 0
        worst = int(degrees.argmax())
        if degrees[worst] == 0:
            break
        keep[worst] = False
    return np.flatnonzero(keep)


def _grown_conflict_free_subset(conflict: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Accept elements in `order`, skipping any that conflicts with the set."""
    chosen: list[int] = []
    for candidate in (int(value) for value in order):
        if chosen and conflict[candidate, chosen].any():
            continue
        chosen.append(candidate)
    return np.asarray(sorted(chosen), dtype=np.int64)


def _consistent_subset_starts(rel: np.ndarray, *, starts: int, seed: int) -> list[np.ndarray]:
    """Several conflict-free subsets of the pool, deterministic for a seed.

    Start 0 is the baseline highest-conflict-first deletion; start 1 grows a
    subset in ascending conflict degree, and the remainder grow subsets under
    seeded permutations. A single irreversible greedy pass can delete the very
    element a valid side pair needed, so the search retries over several
    deletion orders; identical seeds give identical starts, which makes the
    retries reproducible.
    """
    limit = max(0, int(starts))
    if limit == 0:
        return []
    m = int(rel.shape[0])
    if m == 0:
        return [np.zeros(0, dtype=np.int64)]
    conflict = rel == 3
    results: list[np.ndarray] = []
    seen: set[bytes] = set()

    def _add(indices: np.ndarray) -> None:
        key = np.ascontiguousarray(indices, dtype=np.int64).tobytes()
        if key not in seen:
            seen.add(key)
            results.append(indices)

    _add(_greedy_conflict_deletion(conflict))
    if len(results) < limit:
        degrees = conflict.sum(axis=1)
        _add(_grown_conflict_free_subset(conflict, np.argsort(degrees, kind="stable")))
    rng = np.random.default_rng(int(seed))
    attempts = 0
    while len(results) < limit and attempts < 4 * limit:
        attempts += 1
        _add(_grown_conflict_free_subset(conflict, rng.permutation(m)))
    return results[:limit]


def _same_clusters(rel: np.ndarray, idx: np.ndarray) -> list[np.ndarray]:
    """Connected components of the kept elements under the `same` relation.

    Returned largest-first (ties by first element index) so the candidate
    cluster-pair order is deterministic.
    """
    m = int(idx.size)
    color = np.full(m, -1, dtype=np.int64)
    component = 0
    for start in range(m):
        if color[start] >= 0:
            continue
        color[start] = component
        stack = [start]
        while stack:
            u = stack.pop()
            for v in np.flatnonzero((rel[idx[u], idx] == 1) & (color < 0)):
                color[int(v)] = component
                stack.append(int(v))
        component += 1
    components = [np.flatnonzero(color == c) for c in range(component)]
    components.sort(key=lambda comp: (-int(comp.size), int(comp[0])))
    return components


def _orientation_from_sides(
    sym: np.ndarray, side0: np.ndarray, side1: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Derive per-qubit axis maps sending side-0 symbols to X and side-1 to Z.

    Returns `(map_ids, covered_mask)`: undetermined qubits keep the identity
    map and are the coordinate-ascent polish targets.
    """
    ids = np.zeros(n, dtype=np.uint8)
    covered = np.zeros(n, dtype=bool)
    for qubit in range(n):
        side0_syms = {int(v) for v in sym[side0, qubit] if v > 0}
        side1_syms = {int(v) for v in sym[side1, qubit] if v > 0}
        if len(side0_syms) == 1 and len(side1_syms) == 1 and side0_syms != side1_syms:
            ids[qubit] = _ORIENT_MAP_ID[(side0_syms.pop(), side1_syms.pop())]
            covered[qubit] = True
        elif len(side0_syms) == 1 and not side1_syms:
            p = side0_syms.pop()
            ids[qubit] = _ORIENT_MAP_ID[(p, 2 if p != 2 else 1)]
            covered[qubit] = True
        elif len(side1_syms) == 1 and not side0_syms:
            q = side1_syms.pop()
            ids[qubit] = _ORIENT_MAP_ID[(1 if q != 1 else 2, q)]
            covered[qubit] = True
    return ids, covered


class _ExactEvalBudget:
    """Strict budget over candidate-evaluation slots.

    A sub-budget draws from its parent, so a nested stage can be given a
    smaller allowance without ever letting the total exceed the shared
    ceiling the caller asked for. Evaluator telemetry records the kernels
    run.
    """

    def __init__(self, limit: int, *, parent: _ExactEvalBudget | None = None) -> None:
        self.limit = max(0, int(limit))
        self.used = 0
        self._parent = parent

    @property
    def remaining(self) -> int:
        own = max(0, self.limit - self.used)
        return min(own, self._parent.remaining) if self._parent is not None else own

    def exhausted(self) -> bool:
        return self.remaining <= 0

    def take(self) -> bool:
        if self.used >= self.limit:
            return False
        if self._parent is not None and not self._parent.take():
            return False
        self.used += 1
        return True

    def sub(self, limit: int) -> _ExactEvalBudget:
        return _ExactEvalBudget(min(max(0, int(limit)), self.remaining), parent=self)


def _packed_map_ids(map_ids: np.ndarray) -> bytes:
    """Return the canonical three-bit-per-qubit cache key for axis maps."""
    ids = coerce_axis_map_ids(map_ids)
    bit_planes = (ids[:, None] >> np.arange(3, dtype=np.uint8)) & np.uint8(1)
    return np.packbits(bit_planes.reshape(-1), bitorder="little").tobytes()


class _AxisDefectEvaluator:
    """Cached rank-only candidate scorer with an independent exact gate.

    For an independent `s`-row basis of `S`, projection rank-nullity gives
    `dim(S_X) = s - rank(Z)` and `dim(S_Z) = s - rank(X)`. Candidate
    scoring therefore needs only the ranks of the two mapped half matrices.
    A score of `s` is always checked with `css_rowspace_decompose`
    before it is cached as a possible success, and `verify_success`
    repeats that full decomposition for the final return gate.

    The mapped basis is a fixed-size scratch allocation.
    Coordinate ascent calls `score` with `changed_qubit` so only that
    qubit's two mapped columns are refreshed from the immutable source basis.
    """

    def __init__(self, basis_2n: np.ndarray) -> None:
        self._basis = np.ascontiguousarray(np.asarray(basis_2n, dtype=np.int8) & 1)
        self.s = int(self._basis.shape[0])
        self.n = int(self._basis.shape[1]) // 2
        self._mapped = np.empty_like(self._basis)
        self._mapped_ids: np.ndarray | None = None
        self._cache: dict[bytes, int] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.rank_only_evals = 0
        self.full_decomposition_evals = 0
        self.full_map_refreshes = 0
        self.column_pair_refreshes = 0

    def snapshot(self) -> dict[str, int]:
        """Return monotonically increasing evaluator counters."""
        return {
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "cache_entries": int(len(self._cache)),
            "rank_only_evals": int(self.rank_only_evals),
            "full_decomposition_evals": int(self.full_decomposition_evals),
            "full_map_refreshes": int(self.full_map_refreshes),
            "column_pair_refreshes": int(self.column_pair_refreshes),
        }

    def delta(self, before: dict[str, int]) -> dict[str, int]:
        """Return counter growth since `before` (cache entries included)."""
        now = self.snapshot()
        return {key: int(now[key] - int(before.get(key, 0))) for key in now}

    def _refresh_all(self, ids: np.ndarray) -> None:
        coeff = _AXIS_MAP_COEFFS[ids].astype(np.int8, copy=False)
        source_x = self._basis[:, : self.n]
        source_z = self._basis[:, self.n :]
        mapped_x = self._mapped[:, : self.n]
        mapped_z = self._mapped[:, self.n :]
        np.multiply(source_x, coeff[:, 0], out=mapped_x)
        np.bitwise_xor(mapped_x, source_z, out=mapped_x, where=coeff[:, 1].astype(bool, copy=False))
        np.multiply(source_x, coeff[:, 2], out=mapped_z)
        np.bitwise_xor(mapped_z, source_z, out=mapped_z, where=coeff[:, 3].astype(bool, copy=False))
        self._mapped_ids = ids.copy()
        self.full_map_refreshes += 1

    def _refresh_pair(self, qubit: int, map_id: int) -> None:
        coeff = _AXIS_MAP_COEFFS[int(map_id)]
        source_x = self._basis[:, int(qubit)]
        source_z = self._basis[:, self.n + int(qubit)]
        mapped_x = self._mapped[:, int(qubit)]
        mapped_z = self._mapped[:, self.n + int(qubit)]
        np.multiply(source_x, int(coeff[0]), out=mapped_x)
        if int(coeff[1]):
            np.bitwise_xor(mapped_x, source_z, out=mapped_x)
        np.multiply(source_x, int(coeff[2]), out=mapped_z)
        if int(coeff[3]):
            np.bitwise_xor(mapped_z, source_z, out=mapped_z)
        assert self._mapped_ids is not None
        self._mapped_ids[int(qubit)] = np.uint8(map_id)
        self.column_pair_refreshes += 1

    def sync(self, map_ids: np.ndarray, *, changed_qubit: int | None = None) -> None:
        """Synchronize mapped scratch, using a two-column refresh when safe."""
        ids = coerce_axis_map_ids(map_ids, n=self.n)
        if self._mapped_ids is not None and np.array_equal(ids, self._mapped_ids):
            return
        if changed_qubit is not None and self._mapped_ids is not None:
            qubit = int(changed_qubit)
            if not 0 <= qubit < self.n:
                raise ValueError("changed_qubit is outside the axis-map range")
            same_elsewhere = bool(
                np.array_equal(ids[:qubit], self._mapped_ids[:qubit])
                and np.array_equal(ids[qubit + 1 :], self._mapped_ids[qubit + 1 :])
            )
            if same_elsewhere:
                self._refresh_pair(qubit, int(ids[qubit]))
                return
        self._refresh_all(ids)

    def _full_decomposition(self) -> int:
        _, _, _, a, b = css_rowspace_decompose(self._mapped)
        self.full_decomposition_evals += 1
        return int(a + b)

    def exact_score(self, map_ids: np.ndarray, *, budget: _ExactEvalBudget) -> int | None:
        """Budget and perform one full candidate decomposition."""
        if not budget.take():
            return None
        ids = coerce_axis_map_ids(map_ids, n=self.n)
        key = _packed_map_ids(ids)
        self.sync(ids)
        score = self._full_decomposition()
        if key in self._cache:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
            self._cache[key] = score
        return int(score)

    def score(
        self,
        map_ids: np.ndarray,
        *,
        budget: _ExactEvalBudget,
        changed_qubit: int | None = None,
    ) -> int | None:
        """Budget one candidate attempt and return its cached/rank-only score."""
        if (self.cache_hits + self.cache_misses) & 63 == 0:
            remaining_sec()
        if not budget.take():
            return None
        ids = coerce_axis_map_ids(map_ids, n=self.n)
        key = _packed_map_ids(ids)
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self.sync(ids, changed_qubit=changed_qubit)
            return int(cached)
        self.cache_misses += 1
        self.sync(ids, changed_qubit=changed_qubit)
        rank_x = binary_rows_rank(self._mapped[:, : self.n])
        rank_z = binary_rows_rank(self._mapped[:, self.n :])
        self.rank_only_evals += 1
        score = int(2 * self.s - rank_x - rank_z)
        if score == self.s:
            exact_score = self._full_decomposition()
            if exact_score != score:
                raise AssertionError("rank-only LC-CSS score disagreed with exact zero-defect gate")
        self._cache[key] = score
        return score

    def verify_success(self, map_ids: np.ndarray) -> bool:
        """Independently full-decompose the final returned assignment."""
        ids = coerce_axis_map_ids(map_ids, n=self.n)
        self.sync(ids)
        return bool(self._full_decomposition() == self.s)


def _bounded_ascent(
    evaluator: _AxisDefectEvaluator,
    ids: np.ndarray,
    start_f: int,
    s: int,
    *,
    budget: _ExactEvalBudget,
    polish_qubits: np.ndarray,
    max_sweeps: int = LC_CSS_ASCENT_MAX_SWEEPS,
) -> tuple[np.ndarray, int]:
    """Bounded coordinate-ascent polish of an orientation seed.

    Sweeps the polish qubits (orientation-undetermined first, then the rest)
    trying all five alternative axis maps per qubit, keeping strict
    improvements of `f = dim S_X + dim S_Z`. Every evaluation draws from the
    shared exact-evaluation budget, so the total effort stays strictly capped.
    """
    n = int(evaluator.n)
    order = list(int(q) for q in polish_qubits)
    order_set = set(order)
    order += [q for q in range(n) if q not in order_set]
    best_ids = ids.copy()
    best_f = int(start_f)
    for _ in range(max(0, int(max_sweeps))):
        improved = False
        for qubit in order:
            current = int(best_ids[qubit])
            for candidate in range(6):
                if candidate == current:
                    continue
                best_ids[qubit] = candidate
                score = evaluator.score(best_ids, budget=budget, changed_qubit=qubit)
                if score is None:
                    best_ids[qubit] = current
                    evaluator.sync(best_ids, changed_qubit=qubit)
                    return best_ids, best_f
                if score > best_f:
                    best_f = int(score)
                    current = candidate
                    improved = True
                    if best_f == s:
                        best_ids[qubit] = current
                        return best_ids, best_f
            best_ids[qubit] = current
            evaluator.sync(best_ids, changed_qubit=qubit)
        if not improved:
            break
    return best_ids, best_f


def enumeration_stage_bytes(block_rows: int, cols: int, cap: int) -> int:
    """Peak bytes of the streaming rowspace enumeration.

    The low half-table, the emitted block, the per-block candidate copy, and
    the support-OR temporary are each at most `block x cols` bytes; the merge
    holds the retained pool, the merge concatenation, and its result, at most
    `3 x cap x cols`; the weight, mask, and sort-index arrays add `24 x
    block`. Row keys are a zero-copy view. Nothing else is allocated, so this
    is an upper bound on the stage.
    """
    block = max(1, int(block_rows))
    return int(4 * block * int(cols) + 3 * max(0, int(cap)) * int(cols) + 24 * block)


def _enumeration_plan(s: int, cols: int, *, requested: int, cap: int, ceiling_bytes: int) -> tuple[int, int, int, bool]:
    """Fit the enumeration under the ceiling: `(block, cap, peak, fits)`.

    The block halves first; only when the smallest block still does not fit
    does the retained pool shrink, and a pool that cannot hold one row means
    the stage does not fit. Both outcomes are returned so the caller can
    distinguish a budget-limited miss from structural absence.
    """
    ceiling = max(0, int(ceiling_bytes))
    cols = int(cols)
    block = 1 << max(0, min(int(s), max(1, int(requested)).bit_length() - 1))
    cap_fitted = max(0, int(cap))
    while block > 1 and enumeration_stage_bytes(block, cols, cap_fitted) > ceiling:
        block >>= 1
    if enumeration_stage_bytes(block, cols, cap_fitted) > ceiling:
        headroom = ceiling - (4 * block * cols + 24 * block)
        cap_fitted = max(0, headroom // (3 * cols)) if cols > 0 else 0
        # Shrinking the retained pool frees ceiling the streaming granularity
        # can take back. Re-growing the block costs no witnesses and no
        # determinism -- the pool and its order are already fixed -- so the
        # bound is honored without paying for one-row blocks.
        ceiling_block = 1 << max(0, min(int(s), max(1, int(requested)).bit_length() - 1))
        while block < ceiling_block and enumeration_stage_bytes(block * 2, cols, cap_fitted) <= ceiling:
            block *= 2
    peak = enumeration_stage_bytes(block, cols, cap_fitted)
    return int(block), int(cap_fitted), int(peak), bool(cap_fitted > 0 and peak <= ceiling)


def _rowspace_blocks(basis_2n: np.ndarray, *, block_rows: int) -> Iterator[tuple[int, np.ndarray]]:
    """Stream the rowspace in the dense enumeration's exact index order.

    Element `j` of the enumeration is the GF(2) sum of `basis[s - 1 - i]`
    over the set bits `i` of `j`. The sequence is yielded in blocks of
    `block_rows` to bound memory (`2^24 x 128` int8 is about 2 GiB), and its order fixes every downstream decision.
    """
    s = int(basis_2n.shape[0])
    cols = int(basis_2n.shape[1])
    basis = np.asarray(basis_2n, dtype=np.uint8) & 1
    block_bits = max(0, min(s, max(1, int(block_rows)).bit_length() - 1))
    size = 1 << block_bits
    low = np.zeros((size, cols), dtype=np.uint8)
    for i in range(block_bits):
        half = 1 << i
        low[half : 2 * half] = low[:half] ^ basis[s - 1 - i]
    for high in range(1 << (s - block_bits)):
        prefix = np.zeros(cols, dtype=np.uint8)
        rest = high
        while rest:
            bit = (rest & -rest).bit_length() - 1
            prefix ^= basis[s - block_bits - 1 - bit]
            rest &= rest - 1
        yield high * size, low ^ prefix


def _enumeration_harvest(
    basis_2n: np.ndarray,
    *,
    class_count: int,
    cap: int,
    block_rows: int,
    row_cap: int,
    deadline: float | None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Stream the rowspace and keep the lowest Pauli classes.

    Only used when `dim S <= enumeration_rank_limit`. The cap keeps the
    lexicographically first rows inside the shallowest classes, so the pool is
    deterministic. Row-count and
    wall-clock truncation are reported in the returned stats.
    """
    s = int(basis_2n.shape[0])
    cols = int(basis_2n.shape[1])
    n = cols // 2
    total = (1 << s) - 1
    limit = total if int(row_cap) <= 0 else min(total, int(row_cap))
    stats: dict[str, object] = {
        "enumerated_rows": 0,
        "enumeration_total_rows": int(total),
        "enumeration_row_cap": int(row_cap),
        "enumeration_block_rows": int(block_rows),
        "enumeration_truncated": False,
        "harvest_timeout_hit": False,
    }
    if limit <= 0 or int(cap) <= 0:
        stats["enumeration_truncated"] = limit < total
        return np.zeros((0, cols), dtype=np.int8), stats

    weights_seen: set[int] = set()
    covered = 0
    for start, block in _rowspace_blocks(basis_2n, block_rows=block_rows):
        if covered >= limit:
            break
        rows = block[1:] if start == 0 else block
        take = min(rows.shape[0], limit - covered)
        if take > 0:
            rows = rows[:take]
            weights_seen.update(int(w) for w in np.unique(np.count_nonzero(rows[:, :n] | rows[:, n:], axis=1)))
            covered += take
        del rows, block
        if covered < limit and deadline is not None and time.perf_counter() >= deadline:
            stats["harvest_timeout_hit"] = True
            break
    stats["enumerated_rows"] = int(covered)
    stats["enumeration_truncated"] = bool(covered < total)

    classes = sorted(weights_seen)[: max(0, int(class_count))]
    if not classes:
        return np.zeros((0, cols), dtype=np.int8), stats
    class_array = np.asarray(classes)
    keep_cap = max(0, int(cap))
    best = np.zeros((0, cols), dtype=np.uint8)
    best_weights = np.zeros(0, dtype=np.int64)
    scanned = 0
    candidates_in_classes = 0
    for start, block in _rowspace_blocks(basis_2n, block_rows=block_rows):
        if scanned >= covered:
            break
        rows = block[1:] if start == 0 else block
        take = min(rows.shape[0], covered - scanned)
        if take <= 0:
            del rows, block
            continue
        rows = rows[:take]
        scanned += take
        weights = np.count_nonzero(rows[:, :n] | rows[:, n:], axis=1)
        mask = np.isin(weights, class_array)
        candidates_in_classes += int(mask.sum())
        if mask.any():
            merged = np.vstack([best, rows[mask]])
            merged_weights = np.concatenate([best_weights, weights[mask].astype(np.int64)])
            # Row keys are a zero-copy fixed-width byte view; the merge order is
            # `lexsort((row bytes, weight))`, stable on equal keys.
            keys = np.ascontiguousarray(merged).view(f"S{cols}").ravel()
            order = np.lexsort((keys, merged_weights))[:keep_cap]
            best = np.ascontiguousarray(merged[order])
            best_weights = merged_weights[order]
            del merged, merged_weights, keys, order
        del rows, block, weights, mask
        if scanned >= covered:
            break
    # A pool cap that discards witnesses truncates the search, so it is
    # reported.
    stats["harvest_candidates"] = int(candidates_in_classes)
    stats["pool_truncated"] = bool(candidates_in_classes > keep_cap)
    return best.astype(np.int8), stats


def _stern_probe_harvest(
    symp_2n: np.ndarray,
    *,
    seed: int,
    threads: int,
    class_count: int,
    cap: int,
    trials: int,
    timeout_sec: float,
    memory_budget_mb: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fixed-budget Stern `tb=2` probe of the shallowest Pauli classes (`timeout_sec` 0: to its stability stop)."""
    from .stern_ge_low_weight import run_stern_low_weight

    cols = int(symp_2n.shape[1])
    stats: dict[str, object] = {
        "stern_stab_trials": int(trials),
        "stern_timeout_sec": float(timeout_sec),
        "probe_rows": 0,
        "pool_truncated": False,
    }
    if int(trials) <= 0 or float(timeout_sec) < 0.0 or int(cap) <= 0:
        return np.zeros((0, cols), dtype=np.int8), stats
    _, rows = run_stern_low_weight(
        np.asarray(symp_2n, dtype=np.int8),
        tb=2,
        seed=int(seed),
        threads=int(threads),
        low_weight_class_count=int(class_count),
        stab_trials=int(trials),
        stab_target=_STERN_PROBE_STAB_TARGET,
        low_weight_timeout_sec=float(timeout_sec),
        memory_budget_mb=(
            max(1, math.ceil(float(memory_budget_mb)))
            if math.isfinite(float(memory_budget_mb)) and float(memory_budget_mb) > 0.0
            else 0
        ),
    )
    rows = np.atleast_2d(np.asarray(rows, dtype=np.int8) & 1)
    if rows.size == 0:
        return np.zeros((0, cols), dtype=np.int8), stats
    n = int(rows.shape[1]) // 2
    weights = (rows[:, :n].astype(bool) | rows[:, n:].astype(bool)).sum(axis=1)
    rows = rows[np.argsort(weights, kind="stable")]
    stats["probe_rows"] = int(rows.shape[0])
    stats["pool_truncated"] = bool(rows.shape[0] > int(cap))
    return rows[: int(cap)], stats


def _color_and_orient(
    basis: np.ndarray,
    harvest: np.ndarray,
    *,
    evaluator: _AxisDefectEvaluator,
    budget: _ExactEvalBudget,
    plan: LcCssBudget,
    seed: int,
    best_ids: np.ndarray,
    best_f: int,
) -> tuple[np.ndarray, int, dict[str, object]]:
    """Color the pool, orient every admissible cluster pair, and evaluate.

    Returns `(best_ids, best_f, stats)`. Every candidate that reaches
    `best_f == s` was accepted by an EXACT decomposition; nothing here can
    promote an unverified assignment.
    """
    s = int(basis.shape[0])
    n = int(basis.shape[1]) // 2
    m = int(harvest.shape[0])
    stats: dict[str, object] = {
        "pool": m,
        "dropped_conflicts": 0,
        "clusters": [],
        "pairs_tried": 0,
        "subset_starts_used": 0,
        "clusters_total": 0,
        "clusters_considered": 0,
        "cluster_pairs_admissible": 0,
        "clusters_truncated": False,
        "cluster_pairs_truncated": False,
        "relation_chunk_rows": 0,
        "relation_peak_bytes": 0,
        "relation_refused": False,
        "pool_truncated": False,
    }
    if m == 0:
        return best_ids, best_f, stats
    fitted, chunk, peak = _relation_plan(m, n, ceiling_bytes=plan.memory_ceiling_bytes())
    stats["relation_chunk_rows"] = int(chunk)
    stats["relation_peak_bytes"] = int(peak)
    if fitted < 2:
        stats["relation_refused"] = True
        stats["pool_truncated"] = True
        stats["pool_truncated_to"] = 0
        return best_ids, best_f, stats
    if fitted < m:
        stats["pool_truncated"] = True
        stats["pool_truncated_to"] = int(fitted)
        harvest = harvest[:fitted]
        m = fitted
        stats["pool"] = m

    sym = _pauli_symbol_codes(harvest)
    rel = _pairwise_relations(sym, chunk_rows=chunk)
    starts = _consistent_subset_starts(rel, starts=plan.consistent_subset_starts, seed=seed)
    stats["subset_starts_used"] = len(starts)
    if not starts:
        return best_ids, best_f, stats
    stats["dropped_conflicts"] = int(m - starts[0].size)

    pairs_tried = 0
    for idx in starts:
        if best_f == s or budget.exhausted():
            break
        all_clusters = _same_clusters(rel, idx)
        clusters = all_clusters[: max(0, int(plan.top_clusters))]
        stats["clusters_total"] = max(int(stats["clusters_total"]), len(all_clusters))
        stats["clusters_considered"] = max(int(stats["clusters_considered"]), len(clusters))
        if len(clusters) < len(all_clusters):
            stats["clusters_truncated"] = True
        admissible: list[tuple[int, int]] = []
        for ai in range(len(clusters)):
            for bi in range(ai + 1, len(clusters)):
                # Valid side pairs are mutually opposite: any 'same' cross edge
                # would merge the clusters onto one side.
                cross = rel[np.ix_(idx[clusters[ai]], idx[clusters[bi]])]
                if not (cross == 1).any():
                    admissible.append((ai, bi))
        stats["cluster_pairs_admissible"] = int(stats["cluster_pairs_admissible"]) + len(admissible)
        considered = admissible[: max(0, int(plan.max_cluster_pairs))]
        if len(considered) < len(admissible):
            stats["cluster_pairs_truncated"] = True
        if not stats["clusters"]:
            stats["clusters"] = [int(c.size) for c in clusters]
        for ai, bi in considered:
            pairs_tried += 1
            ids, covered = _orientation_from_sides(sym, idx[clusters[ai]], idx[clusters[bi]], n)
            score = evaluator.score(ids, budget=budget)
            if score is None:
                break
            f = int(score)
            if f < s:
                # Polish the orientation-undetermined qubits first.
                ids, f = _bounded_ascent(
                    evaluator,
                    ids,
                    f,
                    s,
                    budget=budget,
                    polish_qubits=np.flatnonzero(~covered),
                    max_sweeps=plan.ascent_max_sweeps,
                )
            if f > best_f:
                best_f = f
                best_ids = ids
                stats["qubits_covered"] = int(covered.sum())
                stats["clusters"] = [int(c.size) for c in clusters]
            if best_f == s:
                break
    stats["pairs_tried"] = int(pairs_tried)
    return best_ids, best_f, stats


def _generator_pool_detection(
    basis: np.ndarray,
    generator_rows: np.ndarray,
    *,
    evaluator: _AxisDefectEvaluator,
    budget: _ExactEvalBudget,
    plan: LcCssBudget,
    seed: int,
) -> tuple[np.ndarray | None, dict[str, object]]:
    """Try the input generator rows before paying for a low-weight probe.

    Pure CSS generator rows remain pure axis rows under a per-qubit Clifford
    scramble, so they are already exactly the witnesses the color/orientation
    stage needs. Row-mixed presentations generally collapse to conflicts and
    fall through. The stage draws from a SUB-BUDGET of the shared exact
    evaluation ceiling, so the caller's total is unchanged.
    """
    harvest = np.atleast_2d(np.asarray(generator_rows, dtype=np.int8) & 1)
    harvest = harvest[np.any(harvest, axis=1)]
    stats: dict[str, object] = {"generator_rows": int(harvest.shape[0]), "pool_truncated": False}
    cap = max(0, int(plan.generator_pool_cap))
    if cap and harvest.shape[0] > cap:
        stats["pool_truncated"] = True
        harvest = harvest[:cap]
    sub = budget.sub(plan.generator_max_exact_evals)
    telemetry_before = evaluator.snapshot()
    s = int(basis.shape[0])
    best_ids, best_f, color_stats = _color_and_orient(
        basis,
        harvest,
        evaluator=evaluator,
        budget=sub,
        plan=plan,
        seed=seed,
        best_ids=np.zeros(int(basis.shape[1]) // 2, dtype=np.uint8),
        best_f=0,
    )
    stats.update(color_stats)
    stats["exact_evals"] = int(sub.used)
    stats["evaluation_telemetry"] = evaluator.delta(telemetry_before)
    stats["f_best"] = int(best_f)
    stats["defect_best"] = int(s - best_f)
    if best_f == s:
        return best_ids, stats
    return None, stats


def _miss_reason(stats: dict[str, object], *, detail: str) -> str:
    """The standing miss wording: a statement about this search."""
    return (
        f"{LC_CSS_MISS_PREFIX}: {detail}; the observed defect "
        f"{int(stats.get('defect_best', 0))} is an upper bound on the true minimum defect over all "
        "per-qubit axis assignments, NOT a certificate that the code is outside the LC-CSS class"
    )


def detect_lc_css_axis_maps(
    symp_2n: object,
    *,
    seed: int,
    threads: int = 1,
    budget: LcCssBudget | None = None,
) -> LcCssDetection:
    """Bounded harvest-then-color detection of a per-qubit LC-to-CSS map.

    Harvests and clusters low-weight `[X | Z]`
    rows of `symp_2n` under `budget` (`LcCssBudget`, every bound
    disclosed in `stats['budget']`). Deterministic for a fixed input, seed
    and budget whenever the harvest timeout did not bite. Returns an
    `LcCssDetection`; `found` only ever accompanies map ids whose
    mapped rowspace was verified CSS-decomposable by the exact decomposition,
    and a miss reports `stats['miss_reason']` -- always "not found within
    this budget" -- together with the best observed defect (an upper bound on
    the true minimum) and every truncation that shaped the search, so a
    budget-limited miss is distinguishable from a structural absence.
    """
    t0 = time.perf_counter()
    plan = budget if budget is not None else LcCssBudget()
    arr = np.atleast_2d(np.asarray(symp_2n, dtype=np.int8) & 1)
    if arr.ndim != 2 or int(arr.shape[1]) % 2 != 0 or int(arr.shape[1]) <= 0:
        raise ValueError("lc-css-split detection expects a 2-D [X | Z] matrix with 2n columns")
    n = int(arr.shape[1]) // 2
    basis = gf2_rref_rows(arr) if arr.any() else np.zeros((0, 2 * n), dtype=np.int8)
    s = int(basis.shape[0])
    evals = _ExactEvalBudget(plan.max_exact_evals)
    evaluator = _AxisDefectEvaluator(basis)
    truncation: dict[str, object] = {
        "pool_truncated": False,
        "clusters_truncated": False,
        "cluster_pairs_truncated": False,
        "enumeration_truncated": False,
        "harvest_timeout_hit": False,
        "harvest_refused": False,
        "relation_refused": False,
        "exact_eval_budget_exhausted": False,
    }
    memory: dict[str, object] = {
        "ceiling_bytes": int(plan.memory_ceiling_bytes()),
        "relation_peak_bytes": 0,
        "enumeration_peak_bytes": 0,
    }
    stats: dict[str, object] = {
        "n": n,
        "s": s,
        "budget": plan.disclosure(),
        "truncation": truncation,
        "memory": memory,
        "verification_evals": 0,
    }

    def _finish(found: bool, map_ids: np.ndarray, *, detail: str | None) -> LcCssDetection:
        truncation["exact_eval_budget_exhausted"] = bool(evals.exhausted())
        truncation["any"] = any(bool(value) for key, value in truncation.items() if key != "any")
        stats["exact_evals"] = int(evals.used)
        stats["exact_evals_total"] = int(evals.used) + int(stats["verification_evals"])
        stats["evaluation_slots_used"] = int(evals.used)
        stats["evaluation_telemetry"] = evaluator.snapshot()
        stats["time_sec"] = round(time.perf_counter() - t0, 6)
        if found:
            stats.pop("miss_reason", None)
        else:
            stats["miss_reason"] = _miss_reason(stats, detail=detail or "the bounded search was exhausted")
        return LcCssDetection(found=found, map_ids=map_ids, stats=stats)

    if s == 0:
        # The empty rowspace is CSS-decomposable by construction, so this is a
        # proof and costs no exact evaluation.
        stats.update({"harvest": "none", "pool": 0, "clusters": [], "pairs_tried": 0, "f_best": 0, "defect_best": 0})
        return _finish(True, np.zeros(n, dtype=np.uint8), detail=None)

    # Identity frame first: css-split-decomposable rowspaces (pure or mixed
    # presentation) are recognized with a single exact evaluation. That
    # evaluation is budgeted: a caller asking for zero exact evaluations
    # gets zero, and therefore a disclosed miss.
    best_ids = np.zeros(n, dtype=np.uint8)
    best_f = 0
    stats["defect_best"] = s
    identity_score = evaluator.exact_score(best_ids, budget=evals)
    if identity_score is None:
        stats.update({"harvest": "none", "pool": 0, "clusters": [], "pairs_tried": 0, "f_best": 0})
        return _finish(False, best_ids, detail="the exact-evaluation budget admitted no evaluation at all")
    best_f = int(identity_score)
    stats["defect_best"] = int(s - best_f)
    if best_f == s:
        # A returned success always passes an independent final decomposition,
        # even when the identity frame supplied the zero-defect candidate.
        stats["verification_evals"] = int(stats["verification_evals"]) + 1
        if not evaluator.verify_success(best_ids):
            raise AssertionError("lc-css-split identity-frame final verification failed")
        stats.update({"harvest": "identity-frame", "clusters": [], "pairs_tried": 0, "f_best": int(best_f)})
        return _finish(True, best_ids, detail=None)

    # The supplied generators are already stabilizer-group elements. For a
    # pure-generator CSS presentation with only a local-axis scramble they
    # provide both sides directly, avoiding the otherwise dominant Stern
    # probe. Its allowance is a sub-budget of the shared ceiling, so a miss
    # here leaves the fallback probe bounded by the same disclosed total.
    generator_ids, generator_stats = _generator_pool_detection(
        basis,
        arr,
        evaluator=evaluator,
        budget=evals,
        plan=plan,
        seed=int(seed),
    )
    stats["generator_pool"] = generator_stats
    memory["relation_peak_bytes"] = max(
        int(memory["relation_peak_bytes"]), int(generator_stats.get("relation_peak_bytes", 0))
    )
    for key in ("pool_truncated", "clusters_truncated", "cluster_pairs_truncated", "relation_refused"):
        truncation[key] = bool(truncation[key]) or bool(generator_stats.get(key, False))
    if generator_ids is not None:
        # Mandatory exact re-verification of the claimed success: the
        # soundness gate runs regardless of the budget.
        stats["verification_evals"] = int(stats["verification_evals"]) + 1
        if not evaluator.verify_success(generator_ids):
            raise AssertionError("lc-css-split generator-pool verification failed after a claimed exact detection")
        stats.update(
            {
                "harvest": "generator-rows",
                "pool": int(generator_stats["pool"]),
                "clusters": list(generator_stats["clusters"]),
                "pairs_tried": int(generator_stats["pairs_tried"]),
                "f_best": int(generator_stats["f_best"]),
                "defect_best": 0,
            }
        )
        return _finish(True, generator_ids, detail=None)

    harvest_sec = (
        0.0
        if plan.harvest_timeout_sec == 0
        else low_weight_share(
            default_low_weight_timeout() if plan.harvest_timeout_sec is None else float(plan.harvest_timeout_sec)
        )
    )
    harvest_deadline = t0 + harvest_sec if harvest_sec > 0.0 else None
    # Without a timer (None and no call deadline) the harvest runs to its stability stop.
    harvest_allowed = int(plan.harvest_trials) > 0 and (harvest_sec > 0.0 or plan.harvest_timeout_sec is None)
    if not harvest_allowed:
        stats.update({"harvest": "none", "pool": 0, "clusters": [], "pairs_tried": 0, "f_best": int(best_f)})
        detail = "no harvest was budgeted (harvest_trials or harvest_timeout_sec is zero)"
        return _finish(False, best_ids, detail=detail)

    if s <= int(plan.enumeration_rank_limit):
        block_rows, fitted_cap, enum_peak, enum_fits = _enumeration_plan(
            s,
            2 * n,
            requested=plan.enumeration_block_rows,
            cap=plan.pool_cap,
            ceiling_bytes=plan.memory_ceiling_bytes(),
        )
        memory["enumeration_peak_bytes"] = int(enum_peak)
        stats["harvest"] = "exhaustive-enumeration"
        if not enum_fits:
            truncation["harvest_refused"] = True
            stats.update({"pool": 0, "clusters": [], "pairs_tried": 0, "f_best": int(best_f)})
            detail = (
                f"the enumeration harvest needs {int(enum_peak)} bytes at its smallest block and does not "
                f"fit the {int(plan.memory_ceiling_bytes())}-byte memory ceiling"
            )
            return _finish(False, best_ids, detail=detail)
        if fitted_cap < int(plan.pool_cap):
            truncation["pool_truncated"] = True
        harvest, harvest_stats = _enumeration_harvest(
            basis,
            class_count=LC_CSS_HARVEST_CLASS_COUNT,
            cap=fitted_cap,
            block_rows=block_rows,
            row_cap=plan.enumeration_row_cap,
            deadline=harvest_deadline,
        )
        harvest_stats["pool_cap_fitted"] = int(fitted_cap)
    else:
        # A passed harvest deadline still gets a positive cutoff: zero is unbounded to the probe.
        remaining = None if harvest_deadline is None else max(1e-3, harvest_deadline - time.perf_counter())
        harvest, harvest_stats = _stern_probe_harvest(
            arr,
            seed=int(seed),
            threads=int(threads),
            class_count=LC_CSS_HARVEST_CLASS_COUNT,
            cap=plan.pool_cap,
            trials=plan.harvest_trials,
            timeout_sec=harvest_sec if remaining is None else remaining,
            memory_budget_mb=plan.memory_budget_mb,
        )
        stats["harvest"] = "stern-tb2-probe"
    stats["harvest_stats"] = harvest_stats
    for key in ("enumeration_truncated", "harvest_timeout_hit", "pool_truncated"):
        truncation[key] = bool(truncation[key]) or bool(harvest_stats.get(key, False))
    stats["pool"] = int(harvest.shape[0])

    best_ids, best_f, color_stats = _color_and_orient(
        basis,
        harvest,
        evaluator=evaluator,
        budget=evals,
        plan=plan,
        seed=int(seed),
        best_ids=best_ids,
        best_f=best_f,
    )
    del harvest
    stats.update(
        {
            "pool": int(color_stats["pool"]),
            "dropped_conflicts": int(color_stats["dropped_conflicts"]),
            "clusters": list(color_stats["clusters"]),
            "pairs_tried": int(color_stats["pairs_tried"]),
            "subset_starts_used": int(color_stats["subset_starts_used"]),
            "clusters_total": int(color_stats["clusters_total"]),
            "cluster_pairs_admissible": int(color_stats["cluster_pairs_admissible"]),
            "f_best": int(best_f),
            "defect_best": int(s - best_f),
        }
    )
    if "qubits_covered" in color_stats:
        stats["qubits_covered"] = int(color_stats["qubits_covered"])
    memory["relation_peak_bytes"] = max(
        int(memory["relation_peak_bytes"]), int(color_stats.get("relation_peak_bytes", 0))
    )
    for key in ("pool_truncated", "clusters_truncated", "cluster_pairs_truncated", "relation_refused"):
        truncation[key] = bool(truncation[key]) or bool(color_stats.get(key, False))

    if best_f == s:
        # Mandatory exact re-verification of the claimed success.
        stats["verification_evals"] = int(stats["verification_evals"]) + 1
        if not evaluator.verify_success(best_ids):
            raise AssertionError("lc-css-split verification failed after a claimed exact detection")
        return _finish(True, best_ids, detail=None)
    detail = (
        f"the bounded harvest-then-color search evaluated {int(stats['pairs_tried'])} cluster pairs over a pool "
        f"of {int(stats['pool'])} and reached dim S_X + dim S_Z = {int(best_f)} of dim S = {s}"
    )
    return _finish(False, best_ids, detail=detail)


@dataclass(frozen=True)
class ExactAxisMapSearch:
    """Result of `exact_lc_css_axis_maps`.

    `map_ids` is a verified per-qubit assignment (`None` when none was
    found). `finished` is True when the search covered every assignment, so a
    `None` there certifies that no per-qubit axis map makes the code CSS.
    `nodes` counts the partial assignments visited.
    """

    map_ids: np.ndarray | None
    finished: bool
    nodes: int


def _xor_basis_insert(basis: dict[int, int], value: int) -> int | None:
    """Insert `value` into a GF(2) basis keyed by leading bit; return the new key, or None if dependent."""
    while value:
        lead = value.bit_length()
        row = basis.get(lead)
        if row is None:
            basis[lead] = value
            return lead
        value ^= row
    return None


def _dependent_first_order(col_x: list[int], col_z: list[int], qubits: list[int]) -> tuple[list[int], list[int]]:
    """Qubit order for the exact search, and the rank of `S` restricted to every prefix.

    Starts at the qubit of largest support and then repeatedly takes the
    qubit whose two columns add the least rank to the restriction, so the
    projection test below prunes as early as possible.
    """
    order: list[int] = []
    prefix_rank = [0]
    union: dict[int, int] = {}
    left = set(qubits)
    support = {q: (col_x[q] | col_z[q]).bit_count() for q in qubits}
    while left:
        best_q, best_gain = -1, 3
        for q in sorted(left, key=lambda q: (-support[q], q)):
            trial = dict(union)
            gain = sum(_xor_basis_insert(trial, col) is not None for col in (col_x[q], col_z[q]))
            if gain < best_gain:
                best_q, best_gain = q, gain
                if gain == 0 or not order:
                    break
        _xor_basis_insert(union, col_x[best_q])
        _xor_basis_insert(union, col_z[best_q])
        order.append(best_q)
        prefix_rank.append(len(union))
        left.remove(best_q)
    return order, prefix_rank


def exact_lc_css_axis_maps(
    symp_2n: object,
    *,
    deadline: float | None = None,
    max_nodes: int = 0,
) -> ExactAxisMapSearch:
    """Decide exactly whether a per-qubit axis map makes the `[X | Z]` rowspace CSS.

    With an `s`-row basis of the rowspace `S` and the mapped half matrices
    `X'` and `Z'` (their columns read as linear functionals on `S`), the
    mapped rowspace splits into X- and Z-type rows exactly when
    `rank X' + rank Z' = s`; the sum never falls below `s`. The same holds
    for the restriction of `S` to any qubit set `Q`: the restrictions of the
    two parts are X- and Z-type, so the ranks of the columns of `Q` must add
    up to the rank of `S` restricted to `Q`. Each qubit's map (six choices)
    fixes its two mapped columns, and a depth-first search over the qubits
    prunes every partial assignment that fails this test on the qubits
    assigned so far. Exchanging X and Z on every qubit keeps the condition, so
    the first qubit takes one map of each exchanged pair.

    The search stops at `deadline` (a `time.perf_counter()` value) or after
    `max_nodes` partial assignments (`0` is no bound); it then reports
    `finished=False`. A returned assignment is verified by the exact CSS
    decomposition.
    """
    arr = np.atleast_2d(np.asarray(symp_2n, dtype=np.int8) & 1)
    if arr.ndim != 2 or int(arr.shape[1]) % 2 != 0 or int(arr.shape[1]) <= 0:
        raise ValueError("exact LC-CSS search expects a 2-D [X | Z] matrix with 2n columns")
    n = int(arr.shape[1]) // 2
    basis = gf2_rref_rows(arr) if arr.any() else np.zeros((0, 2 * n), dtype=np.int8)
    s = int(basis.shape[0])
    ids = np.zeros(n, dtype=np.uint8)
    if s == 0:
        return ExactAxisMapSearch(ids, True, 0)
    packed = np.packbits(basis.T.astype(np.uint8), axis=1, bitorder="little")
    cols = [int.from_bytes(row.tobytes(), "little") for row in packed]
    col_x, col_z = cols[:n], cols[n:]
    active, prefix_rank = _dependent_first_order(col_x, col_z, [q for q in range(n) if col_x[q] or col_z[q]])
    # Per qubit, the distinct (X' column, Z' column) pairs of the six maps.
    options: list[list[tuple[int, int, int]]] = []
    for depth, q in enumerate(active):
        seen: dict[tuple[int, int], int] = {}
        for map_id, (a, b, c, d) in enumerate(_AXIS_MAP_COEFFS.tolist()):
            pair = ((col_x[q] if a else 0) ^ (col_z[q] if b else 0), (col_x[q] if c else 0) ^ (col_z[q] if d else 0))
            if pair in seen or (depth == 0 and (pair[1], pair[0]) in seen):
                continue
            seen[pair] = map_id
        options.append([(map_id, x, z) for (x, z), map_id in seen.items()])

    basis_x: dict[int, int] = {}
    basis_z: dict[int, int] = {}
    # Per depth: the next option index and the basis keys its choice added.
    choice = [0] * len(active)
    added: list[tuple[int | None, int | None]] = [(None, None)] * len(active)
    nodes = 0
    depth = 0
    while depth >= 0:
        if depth == len(active):
            if _AxisDefectEvaluator(basis).verify_success(ids):
                return ExactAxisMapSearch(ids.copy(), True, nodes)
            raise AssertionError("exact LC-CSS search accepted an assignment the CSS decomposition rejects")
        opts = options[depth]
        if choice[depth] >= len(opts):
            choice[depth] = 0
            depth -= 1
            if depth >= 0:
                key_x, key_z = added[depth]
                if key_x is not None:
                    del basis_x[key_x]
                if key_z is not None:
                    del basis_z[key_z]
            continue
        map_id, x_col, z_col = opts[choice[depth]]
        choice[depth] += 1
        nodes += 1
        if (max_nodes and nodes > max_nodes) or (
            deadline is not None and nodes % 1024 == 0 and time.perf_counter() >= deadline
        ):
            return ExactAxisMapSearch(None, False, nodes)
        key_x = _xor_basis_insert(basis_x, x_col)
        key_z = _xor_basis_insert(basis_z, z_col)
        if len(basis_x) + len(basis_z) > prefix_rank[depth + 1]:
            if key_x is not None:
                del basis_x[key_x]
            if key_z is not None:
                del basis_z[key_z]
            continue
        added[depth] = (key_x, key_z)
        ids[active[depth]] = np.uint8(map_id)
        depth += 1
    return ExactAxisMapSearch(None, True, nodes)


__all__ = [
    "LC_CSS_ENUMERATION_RANK_LIMIT",
    "LC_CSS_GENERATOR_MAX_EXACT_EVALS",
    "LC_CSS_MAX_EXACT_EVALS",
    "LC_CSS_MISS_PREFIX",
    "LC_CSS_POOL_CAP",
    "ExactAxisMapSearch",
    "LcCssBudget",
    "LcCssDetection",
    "detect_lc_css_axis_maps",
    "enumeration_stage_bytes",
    "exact_lc_css_axis_maps",
    "relation_stage_bytes",
]
