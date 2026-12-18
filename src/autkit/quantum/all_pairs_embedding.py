"""All-pairs embedded actions on complete-graph vertices.

Compact X- and Z-check groups act on n + 1 vertices.
Their intersection supplies embedded CSS gates.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import DTypeLike

from .._defaults import DEFAULT_SEED
from .._finder.group_intersection import intersect_groups
from ..automorphism.binary_code_helpers import _standard_symmetric_generators
from ..automorphism.graph_automorphism_backends import _perm_group_order_from_generators
from .._linalg.gf2_rref import gf2_inverse, gf2_permutations_preserve_rowspace, gf2_rank, gf2_rref_basis
from .._linalg.packing import pack_rows
from ..automorphism.generation_pipeline import _generate_low_weight_codewords_impl
from ..automorphism.search_pipeline import _find_automorphisms_impl
from ..matrix_io import as_bin_matrix
from ..runtime.deadline import DeadlineExceeded, remaining_sec, run_bounded, timeout_payload
from ..runtime.runtime_paths import scratch_dir
from .qpcm_constraints import coerce_permutation_rows
from ..low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK

if TYPE_CHECKING:
    from ..types import ExactBackend


def classical_automorphism_search(
    rows: np.ndarray,
    *,
    backend: ExactBackend,
    vectors: np.ndarray | None = None,
    timeout_sec: float | None = None,
    desauto_vector_retry: bool | None = False,
    memory_guard_rows: int | None = None,
    **search: object,
) -> dict[str, object]:
    """Search the permutation automorphisms of one binary code on an exact backend.

    The embedded constructions pass their classical codes here, so Desauto,
    Traces and nauty search the same code with the same budgets. The call
    deadline and `timeout_sec` bound every backend; `desauto_vector_retry` and
    `memory_guard_rows` apply to Desauto only.

    Args:
        rows: Defining rows of the code.
        backend: "desauto", "traces" or "nauty".
        vectors: Invariant rows that replace the low-weight search.
        timeout_sec: Whole-search timeout; None or 0 is unbounded.
        desauto_vector_retry: Retry Desauto with more vectors; None retries
            unless the low-weight method is "none".
        memory_guard_rows: Desauto low-weight memory guard.
        **search: Low-weight budgets shared by every backend.

    Returns:
        The engine payload with generators, order and its certificate fields.
    """
    budgets = {key: value for key, value in search.items() if value is not None}
    if backend == "desauto":
        return _find_automorphisms_impl(
            rows,
            backend="desauto",
            vectors=vectors,
            timeout_sec=float(timeout_sec or 0.0),
            desauto_vector_retry=desauto_vector_retry,
            engine_options={"memory_guard_rows": memory_guard_rows},
            tb=1,
            max_generators=-1,
            **budgets,  # type: ignore[arg-type]
        )
    from .._facade_options import _NAUTY_MODES
    from .._finder.graph import _find_graph_automorphisms_impl

    if vectors is not None:
        budgets["low_weight_method"] = "none"  # the supplied rows replace the search
    return run_bounded(
        timeout_sec,
        lambda: _find_graph_automorphisms_impl(
            rows,
            vectors=vectors,
            nauty_mode=_NAUTY_MODES[backend],
            tb=1,
            max_generators=-1,
            **budgets,  # type: ignore[arg-type]
        ),
        lambda message: timeout_payload(message, timeout_sec),
    )


def all_pairs_css_invariants(sx: object, sz: object) -> tuple[np.ndarray, np.ndarray]:
    """Return the two length-`n+1` codes whose common group is the gate group.

    The construction depends only on the two source row spaces, so it is
    invariant under row permutations and elementary row additions.
    The codes are span(1, [0|sx]) and [(wt(z) mod 2)|z] for z in sz.
    Embedded coordinates are complete-graph edges on n+1 vertices.
    """
    x_checks = as_bin_matrix(sx)
    z_checks = as_bin_matrix(sz)
    if x_checks.shape[1] != z_checks.shape[1]:
        raise ValueError("sx and sz must have matching widths")
    n = int(x_checks.shape[1])
    if n < 2:
        raise ValueError("all-pairs embedding requires at least two original qubits")
    x_preimage = np.vstack(
        [
            np.ones((1, n + 1), dtype=np.int8),
            np.hstack([np.zeros((x_checks.shape[0], 1), dtype=np.int8), x_checks]),
        ]
    ).astype(np.int8, copy=False)
    z_even = np.hstack(
        [
            (np.sum(z_checks, axis=1, dtype=np.int64) & 1).astype(np.int8).reshape(-1, 1),
            z_checks,
        ]
    ).astype(np.int8, copy=False)
    return x_preimage, z_even


@dataclass(frozen=True, slots=True)
class AllPairsEmbedding:
    """Symbolic all-pairs embedding with stable edge/coordinate ordering."""

    n_original: int

    def __post_init__(self) -> None:
        """Validate the original-qubit count."""
        if int(self.n_original) < 2:
            raise ValueError("all-pairs embedding requires at least two original qubits")

    @property
    def n_pairs(self) -> int:
        """Return the number of unordered original-qubit pairs."""
        n = int(self.n_original)
        return n * (n - 1) // 2

    @property
    def n_embedded(self) -> int:
        """Return the total original-plus-pair coordinate count."""
        return int(self.n_original) + int(self.n_pairs)

    @property
    def semantic_hash(self) -> str:
        """Return a stable hash of the symbolic embedding semantics."""
        payload = f"autkit-all-pairs-v1:n={int(self.n_original)}".encode()
        return hashlib.sha256(payload).hexdigest()

    def pair_endpoints(self, *, dtype: DTypeLike = np.int32) -> np.ndarray:
        """Return compact `(m,2)` original-qubit endpoints in stable order."""
        a, b = np.triu_indices(int(self.n_original), k=1)
        return np.column_stack([a, b]).astype(dtype, copy=False)

    def materialize_matrix(self, *, max_bytes: int | None = None) -> np.ndarray:
        """Materialize the dense parity matrix behind an explicit size guard."""
        required = int(self.n_pairs) * int(self.n_original)
        if max_bytes is not None and int(max_bytes) > 0 and required > int(max_bytes):
            raise ValueError(f"dense all-pairs matrix needs {required} bytes, exceeding max_bytes={int(max_bytes)}")
        rows = np.zeros((self.n_pairs, int(self.n_original)), dtype=np.int8)
        pairs = self.pair_endpoints(dtype=np.int64)
        indices = np.arange(int(self.n_pairs), dtype=np.int64)
        rows[indices, pairs[:, 0]] = 1
        rows[indices, pairs[:, 1]] = 1
        return rows

    def coordinate_permutation(self, vertex_permutation: object) -> np.ndarray:
        """Lift one `S_(n+1)` vertex permutation to embedded coordinates.

        Permutation rows follow the package image convention:
        `perm[source] = target`. For example, the returned value at an edge's
        source-coordinate index is the coordinate index of its permuted edge.
        """
        n = int(self.n_original)
        sigma = coerce_permutation_rows(vertex_permutation, n + 1)[0]
        out = np.empty((self.n_embedded,), dtype=np.int64)

        def lift_edges(target: np.ndarray, left: np.ndarray | np.int64, right: np.ndarray) -> None:
            """Lift one vectorized block of complete-graph edges."""
            a = np.minimum(left, right)
            b = np.maximum(left, right)
            incident_to_anchor = a == 0
            target[incident_to_anchor] = b[incident_to_anchor] - 1
            pair = ~incident_to_anchor
            pair_a = a[pair]
            pair_b = b[pair]
            # Lexicographic pair-coordinate index for endpoints 1..n.
            target[pair] = n + (pair_a - 1) * (2 * n - pair_a) // 2 + pair_b - pair_a - 1

        # Star edges occupy the first n coordinates. The remaining complete-
        # graph edges are vectorized one left endpoint at a time: O(n) Python
        # dispatch, while retaining O(n) scratch memory for
        # embeddings whose coordinate permutation is already quadratic.
        lift_edges(out[:n], np.int64(sigma[0]), np.asarray(sigma[1:], dtype=np.int64))
        start = n
        for left in range(n - 1):
            width = n - left - 1
            stop = start + width
            lift_edges(
                out[start:stop],
                np.int64(sigma[left + 1]),
                np.asarray(sigma[left + 2 :], dtype=np.int64),
            )
            start = stop
        return out

    def original_symplectic(self, vertex_permutation: object) -> np.ndarray:
        """Return the exact original-block Clifford induced by a vertex permutation."""
        n = int(self.n_original)
        sigma = coerce_permutation_rows(vertex_permutation, n + 1)[0]
        state_action = np.zeros((n, n), dtype=np.int8)
        anchor = int(sigma[0])
        for row in range(n):
            endpoint = int(sigma[row + 1])
            if anchor:
                state_action[row, anchor - 1] ^= 1
            if endpoint:
                state_action[row, endpoint - 1] ^= 1
        x_action = state_action.T
        z_action = gf2_inverse(state_action)
        zeros = np.zeros((n, n), dtype=np.int8)
        return np.block([[x_action, zeros], [zeros, z_action]]).astype(np.int8, copy=False)


def _full_symmetric_code_payload(rows: np.ndarray) -> dict[str, object] | None:
    """Return an exact `S_degree` payload for the four universal binary codes."""
    matrix = as_bin_matrix(rows)
    degree = int(matrix.shape[1])
    rank = int(gf2_rank(matrix))
    all_even = bool(np.all((np.sum(matrix, axis=1, dtype=np.int64) & 1) == 0))
    universal = bool(
        rank == 0
        or rank == degree
        or (rank == 1 and matrix.shape[0] > 0 and bool(np.any(np.all(matrix == 1, axis=1))))
        or (rank == degree - 1 and all_even)
    )
    if not universal:
        return None
    generators = _standard_symmetric_generators(degree)
    return {
        "status": "ok",
        "method": "analytic_full_symmetric_binary_code",
        "order": str(math.factorial(degree)),
        "generators": generators,
        # The certificate evidence of an exact search: S_degree is the code's whole group.
        "exact_backend": True,
        "validated_result": True,
        "generator_capture_complete": True,
        "generators_truncated": False,
        "returned_generator_order_exact": True,
        "tb": 1,
        "block_constraint_applied": False,
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_rows_span_input_rank": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": "analytic_universal_binary_code",
        "complete_code_automorphism_result": True,
        "low_weight_method": "analytic",
        "low_weight_output_rows": 0,
        "low_weight_stable_batches": 0,
        "low_weight_stop_reason": "",
    }


@dataclass(frozen=True, slots=True)
class _RowspaceContext:
    """A row space packed once for repeated preservation tests.

    `packed_basis` and `pivots` are its RREF; `packed_rows` are the defining
    rows, which span it and, being sparse, are cheap witnesses to map.
    """

    packed_basis: np.ndarray
    pivots: np.ndarray
    packed_rows: np.ndarray

    @property
    def rank(self) -> int:
        """Dimension of the row space."""
        return int(self.pivots.shape[0])

    def preserved(self, perms: np.ndarray) -> np.ndarray:
        """Per validated image permutation (a row of `perms`), whether it maps the row space onto itself."""
        if self.rank == 0:
            return np.ones(int(perms.shape[0]), dtype=bool)
        return gf2_permutations_preserve_rowspace(self.packed_rows, self.packed_basis, self.pivots, perms)


def _rowspace_membership_context(rows: np.ndarray) -> _RowspaceContext:
    """Pack a row space and its RREF once for repeated preservation tests."""
    matrix = as_bin_matrix(rows)
    basis, pivots = gf2_rref_basis(matrix)
    return _RowspaceContext(
        packed_basis=pack_rows(basis),
        pivots=np.asarray(pivots, dtype=np.int64),
        packed_rows=pack_rows(matrix),
    )


def _codeword_producer_report(payload: dict[str, object]) -> dict[str, object]:
    """The search telemetry fields of one automorphism payload."""
    fields = (
        "status",
        "binding_transport",
        "binding_io",
        "low_weight_result_transport",
        "low_weight_method",
        "low_weight_stop_reason",
        "low_weight_stop_detail",
        "search_seconds",
        "native_search_sec",
        "native_drain_sec",
        "time_heuristic_sec",
        "low_weight_trials_done",
        "low_weight_batches_done",
        "low_weight_stable_batches",
        "low_weight_output_rows",
        "requested_threads",
        "resolved_threads",
        "effective_threads",
        "low_weight_output_weight_counts",
        "accepted_rows_before_class_filter",
        "accepted_rows_after_class_filter",
        "low_weight_accumulation_cap_rows",
        "low_weight_accumulation_cap_source",
        "low_weight_accumulation_cap_hit",
    )
    return {name: payload[name] for name in fields if name in payload}


def find_all_pairs_embedded_automorphisms(
    sx: object,
    sz: object,
    *,
    tmp_dir: str | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_exhaustive_rows: int | None = None,
    search_codewords: bool = False,
    max_vectors: int | None = None,
    memory_budget_mb: int = 0,
    memory_guard_rows: int | None = None,
    low_weight_timeout_sec: float | None = None,
    timeout_sec: float | None = None,
    low_weight_method: str = "random-ge",
    low_weight_class_count: int = 0,
    stern_seed_count: int | None = None,
    stern_params: dict[str, object] | None = None,
    backend: ExactBackend = "desauto",
) -> dict[str, object]:
    """Find an all-pairs embedded subgroup on n + 1 vertices.

    Small feeds enumerate within max_exhaustive_rows.
    Higher ranks use defining rows by default.
    search_codewords enables low-weight searches for those feeds.
    X and Z stages receive separate search budgets.
    The enumeration ceiling is unchanged by search_codewords. A search cutoff
    ends generation; verified rows can still enter the separately budgeted solve.
    Valid generators from either side and their common subgroup are retained.
    Returned generators require validation against the source code.
    backend names the exact backend of the X and Z searches.

    Returns:
        A group payload whose lower_bound_only is False only when both feeds
        and the native intersection are certified complete and untruncated.
        codeword_producer preserves generation cutoff and cap status.
    """
    options = dict(locals())
    from .._facade_options import _resolve_backend

    options["backend"] = _resolve_backend("embedded", backend)
    meta: dict[str, int | None] = {"degree": None}

    def expired(message: str) -> dict[str, object]:
        deg = meta["degree"]
        return {
            "status": "timeout",
            "message": message,
            "method": "all_pairs_timeout",
            "degree": deg,
            "order": None,
            "generators": np.zeros((0, 0 if deg is None else deg), dtype=np.int64),
            "generator_count": 0,
            "complete_code_automorphism_result": False,
            "lower_bound_only": True,
            "lower_bound_reason": message,
        }

    return run_bounded(timeout_sec, lambda: _find_all_pairs_embedded_automorphisms(**options, _meta=meta), expired)


def _find_all_pairs_embedded_automorphisms(
    sx: object,
    sz: object,
    *,
    tmp_dir: str | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_exhaustive_rows: int | None = None,
    search_codewords: bool = False,
    max_vectors: int | None = None,
    memory_budget_mb: int = 0,
    memory_guard_rows: int | None = None,
    low_weight_timeout_sec: float | None = None,
    timeout_sec: float | None = None,
    low_weight_method: str = "random-ge",
    low_weight_class_count: int = 0,
    stern_seed_count: int | None = None,
    stern_params: dict[str, object] | None = None,
    backend: ExactBackend = "desauto",
    random_ge_params: dict[str, object] | None = None,
    _meta: dict[str, int | None] | None = None,
) -> dict[str, object]:
    """`find_all_pairs_embedded_automorphisms` with its backend already checked.

    `random_ge_params` are random-GE's method parameters, forwarded with the
    other search controls by `find_embedded_automorphisms`.
    """
    tmp_dir = scratch_dir(tmp_dir)
    if not isinstance(search_codewords, (bool, np.bool_)):
        raise TypeError("search_codewords must be a boolean")
    search_codewords = bool(search_codewords)

    from .pauli_tableau import automorphism_low_weight_feed_report

    x_invariant, z_invariant = all_pairs_css_invariants(sx, sz)
    degree = int(x_invariant.shape[1])
    if _meta is not None:
        _meta["degree"] = degree
    exhaustive_limit = EXHAUSTIVE_MAX_RANK if max_exhaustive_rows is None else max(0, int(max_exhaustive_rows))
    # Precompute each invariant's RREF (basis, pivots) once so every generator's
    # row-space membership check reuses it.
    x_context = _rowspace_membership_context(x_invariant)
    z_context = _rowspace_membership_context(z_invariant)
    x_rank = x_context.rank
    z_rank = z_context.rank
    requested_low_weight_settings = {
        "low_weight_method": str(low_weight_method),
        "trials": trials,
        "stab_trials": stab_trials,
        "stab_target": stab_target,
        "max_vectors": max_vectors,
        "memory_budget_mb": memory_budget_mb,
        "memory_guard_rows": memory_guard_rows,
        "low_weight_timeout_sec": low_weight_timeout_sec,
        "low_weight_class_count": int(low_weight_class_count),
        "stern_seed_count": stern_seed_count,
        "stern_params": stern_params,
        "random_ge_params": random_ge_params,
    }
    presentation_search_settings = {
        "strategy": "validated_union_of_spanning_x_and_z_presentations",
        "effective_lw_mode": "external",
        "effective_low_weight_class_count": 0,
        "effective_max_vectors": 0,
        "requested_low_weight_settings": requested_low_weight_settings,
        "ignored_low_weight_settings": sorted(requested_low_weight_settings.keys() - {"memory_budget_mb"}),
        "reason": (
            "Above the exact-completion cutoff, no low-weight generation is run: the supplied X- and Z-check "
            "generators are searched as two explicit invariant presentations, then every retained generator is "
            "validated against both row spaces. If both presentations contain rejected generators, their "
            "group intersection also recovers common products of those generators."
        ),
    }

    def _codeword_payload(rows: np.ndarray) -> dict[str, object]:
        analytic = _full_symmetric_code_payload(rows)
        if analytic is not None:
            return analytic
        return classical_automorphism_search(
            rows,
            backend=backend,
            tmp_dir=tmp_dir,
            seed=int(seed),
            threads=int(threads),
            trials=trials,
            stab_trials=stab_trials,
            stab_target=stab_target,
            max_exhaustive_rows=max_exhaustive_rows,
            max_vectors=max_vectors,
            memory_budget_mb=memory_budget_mb,
            memory_guard_rows=memory_guard_rows,
            low_weight_timeout_sec=low_weight_timeout_sec,
            timeout_sec=timeout_sec,
            low_weight_method=str(low_weight_method),
            low_weight_class_count=int(low_weight_class_count),
            stern_seed_count=stern_seed_count,
            stern_params=stern_params,
            random_ge_params=random_ge_params,
            desauto_vector_retry=False if search_codewords else None,
        )

    # Above the exact-completion cutoff, search two supplied presentations
    # (default) or two bounded codeword feeds (opt-in). A presentation stabilizer
    # can depend on the chosen row basis, so either route alone may omit the common subgroup (or return some
    # generators outside the other invariant). Retain the independently valid
    # generators and any common products, then certify the order of their union.
    if max(x_rank, z_rank) > exhaustive_limit:
        lane_kind = "codewords" if search_codewords else "presentation"

        def _lane(name: str, invariant: np.ndarray) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
            remaining_sec()
            if search_codewords:
                producer, vectors = _generate_low_weight_codewords_impl(
                    invariant,
                    tmp_dir=tmp_dir,
                    seed=int(seed),
                    threads=int(threads),
                    trials=trials,
                    stab_trials=stab_trials,
                    stab_target=stab_target,
                    max_exhaustive_rows=max_exhaustive_rows,
                    max_vectors=max_vectors,
                    memory_budget_mb=memory_budget_mb,
                    engine_options={"memory_guard_rows": memory_guard_rows},
                    low_weight_timeout_sec=low_weight_timeout_sec,
                    low_weight_method=str(low_weight_method),
                    low_weight_class_count=int(low_weight_class_count),
                    stern_seed_count=stern_seed_count,
                    stern_params=stern_params,
                    random_ge_params=random_ge_params,
                    tb=1,
                )
                if len(vectors):
                    # The graph lanes need spanning rows: sampled rows that do not
                    # span are completed by the defining rows, keeping a code subgroup.
                    # A new external-feed solve validates the retained rows;
                    # no expired completion object or deadline is reused.
                    payload = classical_automorphism_search(
                        invariant,
                        backend=backend,
                        vectors=(
                            vectors
                            if backend == "desauto" or gf2_rank(vectors) == (x_rank if name == "x" else z_rank)
                            else np.vstack([vectors, invariant])
                        ),
                        tmp_dir=tmp_dir,
                        seed=int(seed),
                        threads=int(threads),
                        low_weight_method="external",
                        memory_budget_mb=memory_budget_mb,
                        low_weight_class_count=0,
                        max_vectors=0,
                        timeout_sec=timeout_sec,
                    )
                else:
                    payload = {"status": "ok", "order": "1", "generators": [], "low_weight_output_rows": 0}
                payload["codeword_producer"] = _codeword_producer_report(producer)
            else:
                payload = classical_automorphism_search(
                    invariant,
                    backend=backend,
                    vectors=invariant,
                    tmp_dir=tmp_dir,
                    seed=int(seed),
                    threads=int(threads),
                    low_weight_method="external",
                    memory_budget_mb=memory_budget_mb,
                    low_weight_class_count=0,
                    max_vectors=0,
                    timeout_sec=timeout_sec,
                )
            if str(payload.get("status", "ok")).lower() == "timeout":
                raise DeadlineExceeded(str(payload.get("message") or f"{name} all-pairs search timed out"))
            raw = coerce_permutation_rows(payload.get("generators", []), degree)
            # The common group is valid only if each raw route preserves its
            # own code. The classical engine promises this even for sampled
            # feeds; check that contract before intersecting whole groups.
            in_x, in_z = x_context.preserved(raw), z_context.preserved(raw)
            if search_codewords and not bool(np.all(in_x if name == "x" else in_z)):
                raise RuntimeError(f"{name} codeword lane returned a generator outside its compact row space")
            valid = np.asarray(raw[in_x & in_z], dtype=np.int64).reshape((-1, degree))
            return payload, raw, valid

        x_presentation, x_raw, x_valid = _lane("x", x_invariant)
        z_presentation, z_raw, z_valid = _lane("z", z_invariant)
        common = np.zeros((0, degree), dtype=np.int64)
        common_report: dict[str, object] = {
            "status": "not_needed",
            "reason": f"one raw {lane_kind} group already preserves both row spaces",
        }
        if x_valid.shape[0] < x_raw.shape[0] and z_valid.shape[0] < z_raw.shape[0]:
            # Filtering generators is not a subgroup intersection: products of
            # rejected generators may preserve both spaces. If either raw route
            # fully validates, it already contains this common subgroup.
            common_report = intersect_groups(x_raw, z_raw, degree, memory_budget_mb=memory_budget_mb)
            common = coerce_permutation_rows(common_report.get("generators", []), degree)
            if not bool(np.all(x_context.preserved(common) & z_context.preserved(common))):
                raise RuntimeError("presentation intersection returned a generator outside a compact row space")
            common_report = {key: value for key, value in common_report.items() if key != "generators"}
        union_rows: list[np.ndarray] = []
        seen_union: set[tuple[int, ...]] = set()
        identity = tuple(range(degree))
        for generator in np.vstack([x_valid, z_valid, common]):
            key = tuple(int(x) for x in generator.tolist())
            if key not in seen_union and key != identity:
                seen_union.add(key)
                union_rows.append(np.asarray(generator, dtype=np.int64))

        orders: dict[frozenset[tuple[int, ...]], str] = {}

        def _validated_order(rows: object) -> str:
            matrix = np.asarray(rows, dtype=np.int64).reshape((-1, degree))
            key = frozenset(map(tuple, matrix.tolist()))  # one chain per distinct generator set
            if key not in orders:
                order, capped = _perm_group_order_from_generators(matrix.tolist(), degree)
                if capped:
                    raise RuntimeError("the validated union's order could not be computed within the native budget")
                orders[key] = str(order)
            return orders[key]

        exact_order = _validated_order(union_rows)
        x_order = _validated_order(x_valid)
        z_order = _validated_order(z_valid)
        # Keep a presentation's stable generator basis when it already
        # generates the full validated union.
        if z_order == exact_order:
            generators = z_valid
            selected_basis = f"z_{lane_kind}"
        elif x_order == exact_order:
            generators = x_valid
            selected_basis = f"x_{lane_kind}"
        else:
            generators = np.asarray(union_rows, dtype=np.int64).reshape((-1, degree))
            selected_basis = "validated_union"
        x_feed = automorphism_low_weight_feed_report(x_presentation)
        z_feed = automorphism_low_weight_feed_report(z_presentation)
        search_settings = presentation_search_settings
        if search_codewords:
            search_settings = {
                "strategy": "validated_union_of_compact_x_and_z_codeword_feeds",
                "search_codewords": True,
                "requested_low_weight_settings": requested_low_weight_settings,
                "ignored_low_weight_settings": [],
                "budget_scope": "separate budget for each compact X/Z lane",
                "solver_budget_scope": (
                    "fresh exact-backend budget after each generation stage, including partial timed feeds"
                ),
                "max_exhaustive_rows": exhaustive_limit,
                "reason": (
                    "Bounded codeword feeds may omit full row-space automorphisms; "
                    "the validated union remains a lower bound."
                ),
            }
        return {
            "status": "ok",
            "method": "all_pairs_xz_codeword_union" if search_codewords else "all_pairs_xz_presentation_union",
            "degree": degree,
            "order": exact_order,
            "generators": generators,
            "generator_count": int(generators.shape[0]),
            "lower_bound_only": True,
            "lower_bound_reason": (
                (
                    "The exact order is certified for the validated union of the sampled X/Z codeword groups and "
                    "their common subgroup; bounded discovery can still omit full row-space automorphisms."
                )
                if search_codewords
                else (
                    "The exact order is certified for the union of individually valid X- and Z-presentation "
                    "generators and their common presentation subgroup. Presentation stabilizers can still omit "
                    "full row-space automorphisms."
                )
            ),
            "search_configuration": search_settings,
            "x_code": {
                "shape": [int(x) for x in x_invariant.shape],
                "rank": x_rank,
                "order": str(x_presentation.get("order", "1")),
                "generator_count": int(x_raw.shape[0]),
                "validated_generator_count": int(x_valid.shape[0]),
                "low_weight_feed": x_feed,
                "codeword_producer": x_presentation.get("codeword_producer")
                or _codeword_producer_report(x_presentation),
                "search_basis": "compact_x_codewords" if search_codewords else "supplied_spanning_x_check_rows",
            },
            "z_code": {
                "shape": [int(x) for x in z_invariant.shape],
                "rank": z_rank,
                "order": str(z_presentation.get("order", "1")),
                "generator_count": int(z_raw.shape[0]),
                "validated_generator_count": int(z_valid.shape[0]),
                "low_weight_feed": z_feed,
                "codeword_producer": z_presentation.get("codeword_producer")
                or _codeword_producer_report(z_presentation),
                "search_basis": "compact_z_codewords" if search_codewords else "supplied_spanning_z_check_rows",
            },
            "intersection": {
                "status": "validated_codeword_union" if search_codewords else "validated_presentation_union",
                "exact_for_returned_subgroup": True,
                "exact_order": True,
                "order_backend": "stabilizer-chain",
                "selected_generator_basis": selected_basis,
                "x_validated_order": x_order,
                "z_validated_order": z_order,
                ("common_codeword_subgroup" if search_codewords else "common_presentation_subgroup"): common_report,
                "complete_group": False,
            },
        }

    x_payload = _codeword_payload(x_invariant)
    if str(x_payload.get("status", "ok")).lower() == "timeout":
        raise DeadlineExceeded(str(x_payload.get("message") or "x all-pairs search timed out"))
    z_payload = _codeword_payload(z_invariant)
    if str(z_payload.get("status", "ok")).lower() == "timeout":
        raise DeadlineExceeded(str(z_payload.get("message") or "z all-pairs search timed out"))
    x_generators = coerce_permutation_rows(x_payload.get("generators", []), degree)
    z_generators = coerce_permutation_rows(z_payload.get("generators", []), degree)
    intersection = intersect_groups(
        x_generators,
        z_generators,
        degree,
        left_order=x_payload.get("order"),
        right_order=z_payload.get("order"),
        memory_budget_mb=memory_budget_mb,
    )
    x_feed = automorphism_low_weight_feed_report(x_payload)
    z_feed = automorphism_low_weight_feed_report(z_payload)
    generators = coerce_permutation_rows(intersection.get("generators", []), degree)
    if not bool(np.all(x_context.preserved(generators) & z_context.preserved(generators))):
        raise RuntimeError("native all-pairs group intersection returned a generator outside a compact row space")
    x_complete = bool(
        x_feed.get("complete_code_automorphism_result") is True
        and x_feed.get("feed_saturated") is True
        and x_feed.get("aut_order_lower_bound_only") is False
    )
    z_complete = bool(
        z_feed.get("complete_code_automorphism_result") is True
        and z_feed.get("feed_saturated") is True
        and z_feed.get("aut_order_lower_bound_only") is False
    )
    # The intersection of the two groups is exact; completeness rests on the feeds.
    complete = bool(x_complete and z_complete)
    incomplete_reasons: list[str] = []
    if not x_complete:
        incomplete_reasons.append("X compact automorphism feed is not certified complete")
    if not z_complete:
        incomplete_reasons.append("Z compact automorphism feed is not certified complete")
    intersection_report = {key: value for key, value in intersection.items() if key != "generators"}
    intersection_report["complete_group"] = True
    return {
        "status": "ok",
        "method": "all_pairs_vertex_group_intersection",
        "degree": degree,
        "order": str(intersection.get("order", "1")),
        "generators": generators,
        "generator_count": int(generators.shape[0]),
        "lower_bound_only": not complete,
        "lower_bound_reason": "; ".join(incomplete_reasons),
        "x_code": {
            "shape": [int(x) for x in x_invariant.shape],
            "order": str(x_payload.get("order", "1")),
            "generator_count": int(x_generators.shape[0]),
            "low_weight_feed": x_feed,
        },
        "z_code": {
            "shape": [int(x) for x in z_invariant.shape],
            "order": str(z_payload.get("order", "1")),
            "generator_count": int(z_generators.shape[0]),
            "low_weight_feed": z_feed,
        },
        "intersection": intersection_report,
    }
