"""Search automorphism groups of parity-embedded stabilizer codes.

Dense CSS searches intersect X- and Z-check automorphisms.
Complete all-pairs specs use a compact vertex subgroup.
Local-Clifford searches use the dense embedded tripled QPCM.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._defaults import DEFAULT_SEED
from .._finder.group_intersection import DEFAULT_MAX_NODES, intersect_groups
from .._linalg.gf2_matmul import gf2_matmul_is_zero
from .._linalg.gf2_rref import gf2_rank
from ..automorphism._value_contract import _exact_bool
from ..automorphism.binary_code_helpers import _nonnegative_finite_real, _nonnegative_index
from ..matrix_io import as_bin_matrix
from ..runtime.deadline import DeadlineExceeded, run_bounded
from .all_pairs_embedding import (
    AllPairsEmbedding,
    _full_symmetric_code_payload,
    _rowspace_membership_context,
    classical_automorphism_search,
    coerce_permutation_rows,
    _find_all_pairs_embedded_automorphisms,
)
from .embedded_codes import EmbeddingSpec, _binary_block_diag, build_embedded_css_code, build_embedding_matrix
from ..logical.group import MAX_LOGICAL_QUBITS, symplectic_group_order
from .pauli_tableau import swaps2sym

if TYPE_CHECKING:
    from ..types import CodeInput, ExactBackend, LowWeightMethod

# Search controls of `find_code_automorphisms` set for every search of an embedded route.
SearchOptions = Mapping[str, object]


def _resolve_intersection_budget(value: int) -> int:
    """Return a non-negative search-node bound (0 = none) without lossy coercion."""
    return _nonnegative_index(value, name="intersection max_bsgs_nodes")


def _resolve_seed_threads(seed: object, threads: object) -> tuple[int, int]:
    """Resolve exact search controls (`threads=-1` uses hardware CPUs; `0` stays `0`)."""
    from ..runtime._thread_budget import _resolve_forwarded_threads

    resolved_seed = _nonnegative_index(seed, name="seed")
    if resolved_seed > (1 << 64) - 1:
        raise ValueError("seed must fit in an unsigned 64-bit integer")
    return resolved_seed, _resolve_forwarded_threads(threads)


def _matching_code_width(sx: np.ndarray, sz: np.ndarray) -> int:
    """Return the shared CSS width or reject mismatched check matrices."""
    sx_width = int(sx.shape[1])
    sz_width = int(sz.shape[1])
    if sx_width != sz_width:
        raise ValueError(f"SX and SZ must have the same column count; got {sx_width} and {sz_width}")
    return sx_width


def _css_code_width(sx: np.ndarray, sz: np.ndarray) -> int:
    """Return the shared width after validating CSS check commutation."""
    degree = _matching_code_width(sx, sz)
    if sx.shape[0] and sz.shape[0] and not gf2_matmul_is_zero(sx, sz.T):
        raise ValueError("SX and SZ must commute over GF(2) to define a CSS code")
    return degree


@dataclass
class EmbeddedAutomorphismResult:
    """Embedded-group results and their descent to the source code.

    Fields support attribute and result["key"] access. See the guide for the
    distinction between embedded completeness and validated source-code descent.

    Attributes:
        embedded_generators: Embedded coordinate permutations, always present on
            dense runs; on compact runs empty unless materialization was requested.
            Local-Clifford runs use tripled permutations of degree 3*n_embedded.
        embedded_order: Order of the searched embedded group.
        original_generators: Source-code actions generating the descended group:
            the image, under descent through the parity encoder, of the
            elements of the searched embedded group that keep the span of the
            parity checks (exactly the elements that descend).
        original_order: Order of the descended group when original_order_exact
            is True; otherwise a lower bound, or None when undecided.
        original_order_exact: Whether original_order is that group's exact
            order; False when the order computation reached its limit or width,
            the parity-check search was not certified, or a node budget or the
            deadline stopped the descending-subgroup computation (the reason
            is in validation["original_order_reason"]).
        original_scope: What the descended group is: "descent-of-embedded-group"
            when the searched embedded group is the full group of its scope,
            otherwise "descent-of-embedded-subgroup".
        lower_bound_only: Whether embedded_order is only a lower bound for its scope.
        degree: Searched degree: n+1 vertices, n_embedded qubits or 3*n_embedded axes.
        n_embedded: Total embedded qubits.
        extra_qubits: Embedded qubits added beyond the source.
        embedding: Applied EmbeddingSpec metadata.
        method: Engine used.
        search_block: "all-pairs-vertices", "permutation" or "local-clifford".
        group_scope: Full embedded CSS/local-Clifford group when certified;
            otherwise subgroup, always for the compact vertex action.
        underlying_method: Delegated search name, or empty text.
        lower_bound_reason: Explanation of a lower bound or timeout.
        vertex_generators: Compact degree-n+1 action; empty on other routes.
        search_configuration: Resolved budgets.
        feed_completeness: Completeness evidence for the searched rows.
        is_exact_for_scope: Exactness of embedded_order, independent of descent.
        validation: Descent checks and descent completeness.
        status: "ok" or "timeout"; timeout leaves generators empty and both orders None.
    """

    embedded_generators: list[np.ndarray]
    embedded_order: str | None
    original_generators: list[np.ndarray]
    original_order: str | None
    lower_bound_only: bool
    degree: int
    n_embedded: int
    extra_qubits: int
    embedding: dict[str, object]
    method: str
    search_block: str
    group_scope: str = "uncertified"
    underlying_method: str = ""
    lower_bound_reason: str = ""
    vertex_generators: list[np.ndarray] = field(default_factory=list)
    search_configuration: dict[str, object] = field(default_factory=dict)
    feed_completeness: dict[str, object] = field(default_factory=dict)
    is_exact_for_scope: bool = False
    validation: dict[str, object] = field(default_factory=dict)
    status: str = "ok"
    original_order_exact: bool = False
    original_scope: str = ""

    def __post_init__(self) -> None:
        """Validate agreement between the declared scope and certificate."""
        if type(self.lower_bound_only) is not bool:
            raise TypeError("lower_bound_only must be an exact built-in bool")
        if type(self.is_exact_for_scope) is not bool:
            raise TypeError("is_exact_for_scope must be an exact built-in bool")
        if self.lower_bound_only == self.is_exact_for_scope:
            raise ValueError("lower_bound_only and is_exact_for_scope must be logical opposites")
        if self.group_scope == "full-code-group" and not self.is_exact_for_scope:
            raise ValueError("full embedded permutation group scope requires an exact scope certificate")

    def __getitem__(self, key: str) -> object:
        """Return a result field by name."""
        return getattr(self, key)


def _classical_search_kwargs(search: SearchOptions | None) -> dict[str, Any]:
    """Search controls in the classical engines' vocabulary, over the embedded defaults.

    The route keeps every class through the rank frontier and no row cap unless
    the caller sets them; `low_weight_params` go to the selected method's
    parameter channel.
    """
    from ..automorphism.search_options import _method_params_kwargs

    chosen = dict(search or {})
    params = chosen.pop("low_weight_params", None)
    method = str(chosen.get("low_weight_method") or "random-ge").strip().lower()
    rows_supplied = chosen.get("vectors") is not None or bool(str(chosen.get("store_in") or "").strip())
    defaults: dict[str, Any] = {"low_weight_class_count": 0}
    if not rows_supplied and method not in {"none", "bz", "count"}:
        defaults["max_vectors"] = 0
    kwargs: dict[str, Any] = {**defaults, **chosen}
    if params is not None:
        kwargs.update(_method_params_kwargs(method, cast("Mapping[str, object]", params)))
    return kwargs


def _perm_automorphism_payload(
    rows: np.ndarray,
    *,
    degree: int,
    tmp_dir: str | None,
    seed: int,
    threads: int,
    timeout_sec: float | None,
    backend: ExactBackend,
    search: SearchOptions | None = None,
) -> dict[str, object]:
    """Search the permutation-automorphism group of one classical binary code.

    Handles the degenerate/universal cases (rank 0, rank n, all-ones,
    even-weight hyperplane) analytically as the full symmetric group, matching
    `_full_symmetric_code_payload`, and otherwise searches it on `backend`
    with the `search` controls. The result is exact only when its
    completeness metadata supplies an affirmative certificate.
    """
    matrix = as_bin_matrix(rows)
    if int(matrix.shape[0]) == 0 or int(gf2_rank(matrix)) == 0:
        matrix = np.zeros((1, int(degree)), dtype=np.int8)
    universal = _full_symmetric_code_payload(matrix)
    if universal is not None:
        return universal
    return classical_automorphism_search(
        matrix,
        backend=backend,
        tmp_dir=tmp_dir,
        seed=int(seed),
        threads=int(threads),
        timeout_sec=timeout_sec,
        **_classical_search_kwargs(search),
    )


_DEFAULT_PERM_AUTOMORPHISM_PAYLOAD = _perm_automorphism_payload


def _feed_summary(payload: dict[str, object]) -> dict[str, object]:
    """Completeness of one classical feed, from the Desauto or graph evidence."""
    from ..automorphism.result_normalization import certificate_scope

    graph = "graph_invariant_rows_complete" in payload
    return {
        "complete": payload.get("complete_code_automorphism_result") is True,
        "result_scope": certificate_scope(payload),
        "invariant_rows_complete": payload.get(
            "graph_invariant_rows_complete" if graph else "desauto_invariant_rows_complete"
        )
        is True,
    }


def _dense_embedded_perm_group(
    SX_emb: np.ndarray,
    SZ_emb: np.ndarray,
    *,
    tmp_dir: str | None,
    seed: int,
    threads: int,
    timeout_sec: float | None,
    backend: ExactBackend,
    max_bsgs_nodes: int = DEFAULT_MAX_NODES,
    _inputs_validated: bool = False,
    search: SearchOptions | None = None,
) -> dict[str, object]:
    """Search embedded permutation automorphisms via SX/SZ group intersection.

    The embedded CSS permutation automorphisms are exactly the coordinate
    permutations preserving both the SX and SZ row spaces, i.e. the
    intersection `Aut(SX_emb) & Aut(SZ_emb)`. Both searches use the `search`
    controls. Returned generators may cover only a validated subgroup unless
    all feed/intersection certificates are complete.
    """
    sx = as_bin_matrix(SX_emb)
    sz = as_bin_matrix(SZ_emb)
    bsgs_budget = max_bsgs_nodes
    degree = _matching_code_width(sx, sz) if _inputs_validated else _css_code_width(sx, sz)
    classical = _classical_search_kwargs(search)
    if (
        backend in ("traces", "nauty")
        and classical.get("low_weight_method") != "none"
        and _perm_automorphism_payload is _DEFAULT_PERM_AUTOMORPHISM_PAYLOAD
        and _full_symmetric_code_payload(sx if sx.shape[0] else np.zeros((1, degree), dtype=np.int8)) is None
        and _full_symmetric_code_payload(sz if sz.shape[0] else np.zeros((1, degree), dtype=np.int8)) is None
    ):
        from .._facade_options import _NAUTY_MODES
        from ..automorphism.generation_pipeline import _generate_low_weight_codewords_impl
        from ..automorphism.graph_automorphism_backends import run_css_support_graph_search

        x_feed_payload, x_vectors = _generate_low_weight_codewords_impl(
            sx,
            tmp_dir=tmp_dir,
            seed=int(seed),
            threads=int(threads),
            tb=1,
            **classical,
        )
        z_feed_payload, z_vectors = _generate_low_weight_codewords_impl(
            sz,
            tmp_dir=tmp_dir,
            seed=int(seed),
            threads=int(threads),
            tb=1,
            **classical,
        )
        x_spans = bool(x_feed_payload.get("desauto_invariant_rows_span_input_rank", False))
        z_spans = bool(z_feed_payload.get("desauto_invariant_rows_span_input_rank", False))
        if x_spans and z_spans and len(x_vectors) > 0 and len(z_vectors) > 0:
            nauty_mode = _NAUTY_MODES[backend]
            css_graph = run_css_support_graph_search(
                degree,
                x_vectors,
                z_vectors,
                dedup_supports=True,
                nauty_mode=nauty_mode,
                max_generators=-1,
                threads=int(threads),
            )
            generators = coerce_permutation_rows(css_graph.get("generators", []), degree)
            graph_exact = (
                css_graph.get("order_is_approx") is False
                and css_graph.get("generators_possibly_truncated") is False
                and int(css_graph.get("generators_rejected", 0) or 0) == 0
            )
            x_complete = bool(x_feed_payload.get("desauto_invariant_rows_complete") is True and graph_exact)
            z_complete = bool(z_feed_payload.get("desauto_invariant_rows_complete") is True and graph_exact)
            complete = x_complete and z_complete
            if not (complete and css_graph.get("generators_validated") is True):
                x_context = _rowspace_membership_context(sx)
                z_context = _rowspace_membership_context(sz)
                if not bool(np.all(x_context.preserved(generators) & z_context.preserved(generators))):
                    raise RuntimeError("CSS support graph returned a generator outside a compact row space")
            incomplete_reasons: list[str] = []
            if not x_complete:
                incomplete_reasons.append("X automorphism feed is not certified complete")
            if not z_complete:
                incomplete_reasons.append("Z automorphism feed is not certified complete")
            return {
                "order": str(css_graph.get("order", "1")),
                "generators": generators,
                "degree": degree,
                "method": "dense_embedded_perm_group_intersection",
                "lower_bound_only": not complete,
                "lower_bound_reason": "; ".join(incomplete_reasons),
                "feed_completeness": {
                    "x": {
                        "complete": x_complete,
                        "result_scope": (
                            "complete-code-automorphism-group" if x_complete else "validated-code-automorphism-subgroup"
                        ),
                        "invariant_rows_complete": bool(x_feed_payload.get("desauto_invariant_rows_complete") is True),
                    },
                    "z": {
                        "complete": z_complete,
                        "result_scope": (
                            "complete-code-automorphism-group" if z_complete else "validated-code-automorphism-subgroup"
                        ),
                        "invariant_rows_complete": bool(z_feed_payload.get("desauto_invariant_rows_complete") is True),
                    },
                    "intersection": {"complete": True, "method": f"css_support_graph_{nauty_mode}"},
                    "certificate": complete,
                },
                "search_configuration": {
                    "method": "css_support_graph_single_pass",
                    "degree": degree,
                    "max_bsgs_nodes": bsgs_budget,
                },
            }
    x_payload = _perm_automorphism_payload(
        sx,
        degree=degree,
        tmp_dir=tmp_dir,
        seed=seed,
        threads=threads,
        timeout_sec=timeout_sec,
        backend=backend,
        search=search,
    )
    z_payload = _perm_automorphism_payload(
        sz,
        degree=degree,
        tmp_dir=tmp_dir,
        seed=seed,
        threads=threads,
        timeout_sec=timeout_sec,
        backend=backend,
        search=search,
    )
    intersection = intersect_groups(
        coerce_permutation_rows(x_payload.get("generators", []), degree),
        coerce_permutation_rows(z_payload.get("generators", []), degree),
        degree,
        left_order=x_payload.get("order"),
        right_order=z_payload.get("order"),
        max_nodes=bsgs_budget,
    )
    generators = coerce_permutation_rows(intersection.get("generators", []), degree)
    if not (x_payload.get("validated_result") is True and z_payload.get("validated_result") is True):
        x_context = _rowspace_membership_context(sx)
        z_context = _rowspace_membership_context(sz)
        if not bool(np.all(x_context.preserved(generators) & z_context.preserved(generators))):
            raise RuntimeError("embedded group intersection returned a generator outside a compact row space")
    x_complete = x_payload.get("complete_code_automorphism_result") is True
    z_complete = z_payload.get("complete_code_automorphism_result") is True
    # The intersection of the two groups is exact; completeness rests on the feeds.
    complete = x_complete and z_complete
    incomplete_reasons: list[str] = []
    if not x_complete:
        incomplete_reasons.append("X automorphism feed is not certified complete")
    if not z_complete:
        incomplete_reasons.append("Z automorphism feed is not certified complete")
    return {
        "order": str(intersection.get("order", "1")),
        "generators": generators,
        "degree": degree,
        "method": "dense_embedded_perm_group_intersection",
        "lower_bound_only": not complete,
        "lower_bound_reason": "; ".join(incomplete_reasons),
        "feed_completeness": {
            "x": _feed_summary(x_payload),
            "z": _feed_summary(z_payload),
            "intersection": {"complete": True, "method": str(intersection.get("method", ""))},
            "certificate": complete,
        },
        "search_configuration": {
            "method": "classical_automorphism_group_intersection",
            "degree": degree,
            "max_bsgs_nodes": bsgs_budget,
        },
    }


def _descend_embedded_symplectic(
    embedded_us: np.ndarray, *, n_original: int, embedding_row_supports: Sequence[Sequence[int]]
) -> np.ndarray | None:
    """The action on the base code of an embedded Clifford action, or `None` when it has none.

    The embedding is the CNOT encoder `C: |x>|0> -> |x>|Mx>`. The embedded
    action `U` descends when `C U C^-1` keeps the parity qubits in their
    `Z`-stabilized state and does not couple the data to their `X`
    operators; its restriction to the data qubits is then the base action.
    """
    n = int(n_original)
    supports = [[int(q) for q in support] for support in embedding_row_supports]
    m = len(supports)
    total = n + m
    us = (np.asarray(embedded_us, dtype=np.int8) & 1).copy()
    for j, support in enumerate(supports):
        for control in support:
            # Right-multiply by the CNOT encoder.
            us[:, n + j] ^= us[:, control]
            us[:, total + control] ^= us[:, total + n + j]
    for j, support in enumerate(supports):
        for control in support:
            # Left-multiply by the same self-inverse encoder.
            us[control, :] ^= us[n + j, :]
            us[total + n + j, :] ^= us[total + control, :]
    data = np.concatenate([np.arange(n), total + np.arange(n)])
    anc_x = np.arange(n, total)
    anc_z = total + np.arange(n, total)
    if m:
        anc_stabilizers = us[anc_z]
        if anc_stabilizers[:, : total + n].any() or gf2_rank(anc_stabilizers[:, anc_z]) != m:
            return None  # the decoded parity qubits leave their Z-stabilized state
        if us[np.ix_(data, anc_x)].any():
            return None  # the data couple to parity-qubit X operators
    return np.ascontiguousarray(us[np.ix_(data, data)], dtype=np.int8)


def _parity_checks(meta: Mapping[str, object], *, tripled: bool) -> np.ndarray:
    """The Z parity checks `[M | I]` of an embedded code, as qubit rows or as tripled QPCM rows."""
    from .pauli_tableau import aut_encode_qpcm

    parity = np.asarray(meta["embedding_matrix"], dtype=np.int8)
    rows = np.hstack([parity, np.eye(parity.shape[0], dtype=np.int8)])
    return aut_encode_qpcm(np.hstack([np.zeros_like(rows), rows])) if tripled else rows


@dataclass(frozen=True)
class _Descent:
    """The descended group of an embedded group and how it was computed."""

    generators: list[np.ndarray]
    order: str | None
    exact: bool
    reason: str
    validation: dict[str, object]


def _descent_of(descended: list[np.ndarray], reasons: list[str], validation: dict[str, object]) -> _Descent:
    """The descent of `descended` generators, with its order when the order computation decides it."""
    order = symplectic_group_order(descended)
    if order is None:
        wide = bool(descended) and int(descended[0].shape[0]) > 2 * MAX_LOGICAL_QUBITS
        reasons.append(
            f"the descended actions act on more than {MAX_LOGICAL_QUBITS} qubits, beyond the order computation"
            if wide
            else "the descended matrix-group order computation reached its resource limit"
        )
    return _Descent(
        generators=descended,
        order=None if order is None else str(order),
        exact=not reasons,
        reason="; ".join(reasons),
        validation={**validation, "descended_generator_count": len(descended)},
    )


def _descended_group(
    generators: Sequence[np.ndarray],
    degree: int,
    parity_rows: np.ndarray,
    actions: Callable[[list[np.ndarray]], Iterable[np.ndarray]],
    *,
    keeps_parity: bool,
    n_original: int,
    supports: Sequence[Sequence[int]],
    backend: ExactBackend,
    tmp_dir: str | os.PathLike[str] | None,
    seed: int,
    threads: int,
    max_bsgs_nodes: int,
    search: SearchOptions | None = None,
) -> _Descent:
    """Descend the subgroup of `<generators>` that keeps the span of the parity checks.

    An embedded action descends through the parity encoder exactly when it
    maps the parity checks onto their span (the decoded parity qubits then
    stay Z-stabilized), and descent is a homomorphism on those elements. Their
    subgroup is `<generators> ∩ Aut(parity_rows)`, so the images of its
    generators generate the descended group whatever generators the backend
    returned; with `keeps_parity` every embedded element keeps the span and
    no search runs. `actions` maps permutations to their symplectic actions.
    A passed deadline or node budget leaves the descent undecided.
    """
    validation: dict[str, object] = {
        "embedded_generator_count": len(generators),
        "validation_backend": "parity-check-span-stabilizer",
    }
    reasons: list[str] = []
    kept = list(generators)
    if not keeps_parity:
        try:
            parity_group = _perm_automorphism_payload(
                parity_rows,
                degree=degree,
                tmp_dir=None if tmp_dir is None else str(tmp_dir),
                seed=seed,
                threads=threads,
                timeout_sec=0.0,  # the call deadline bounds every search
                backend=backend,
                search=search,
            )
            keeping = intersect_groups(
                coerce_permutation_rows([np.asarray(g, dtype=np.int64) for g in generators], degree),
                coerce_permutation_rows(parity_group.get("generators", []), degree),
                degree,
                max_nodes=max_bsgs_nodes,
            )
        except (DeadlineExceeded, RuntimeError) as exc:
            return _Descent(
                generators=[],
                order=None,
                exact=False,
                reason=f"the descending subgroup was not computed: {exc}",
                validation={**validation, "descended_generator_count": 0},
            )
        if parity_group.get("complete_code_automorphism_result") is not True:
            reasons.append("the parity-check automorphism search is not certified complete")
        kept = list(coerce_permutation_rows(keeping.get("generators", []), degree))
        validation["descending_subgroup_order"] = str(keeping.get("order", "1"))
    descended = []
    for action in actions(kept):
        image = _descend_embedded_symplectic(action, n_original=n_original, embedding_row_supports=supports)
        if image is None:
            raise RuntimeError("an embedded action keeping the parity checks did not descend")
        descended.append(image)
    return _descent_of(descended, reasons, validation)


def _find_embedded_stabilizer_automorphisms(
    stabilizers: np.ndarray,
    *,
    embedding: EmbeddingSpec,
    tmp_dir: str | os.PathLike[str] | None,
    seed: int,
    threads: int,
    max_embedded_bytes: int | None,
    backend: ExactBackend,
    max_bsgs_nodes: int,
    search: SearchOptions | None = None,
) -> EmbeddedAutomorphismResult:
    """The local-Clifford group of the embedded code of a stabilizer code given as `[X|Z]` rows.

    Each stabilizer `[X | Z]` becomes `[X, X M^T | Z, 0]`, and the parity
    checks are `[0, 0 | M, I]`; the elements that keep the parity checks
    descend through the parity encoder (`_descended_group`). A complete
    all-pairs spec is materialized.
    """
    from ..api import find_code_automorphisms
    from .embedded_codes import build_embedded_stabilizer_code
    from .pauli_tableau import logical_paulis

    n = int(stabilizers.shape[1] // 2)
    base = stabilizers
    if embedding.duplicate_source:
        x, z = stabilizers[:, :n], stabilizers[:, n:]
        base = np.hstack([_binary_block_diag(x), _binary_block_diag(z)])
    n_public = int(base.shape[1] // 2)
    if int(embedding.n_public) != n_public:
        raise ValueError(f"embedding width {int(embedding.n_public)} does not match code width {n_public}")
    matrix = embedding.materialize_matrix(max_bytes=max_embedded_bytes)
    h_emb, meta = build_embedded_stabilizer_code(
        base, embedding="custom", custom_embedding=matrix, max_embedded_bytes=max_embedded_bytes
    )
    found = find_code_automorphisms(
        {"stabilizers": h_emb},
        kind="qpcm",
        backend=backend,
        seed=seed,
        threads=threads,
        tmp_dir=tmp_dir,
        timeout_sec=None,
        **cast("dict[str, Any]", dict(search or {})),
    )
    if found["status"] == "timeout":
        raise DeadlineExceeded(
            found["warnings"][0] if found["warnings"] else "embedded local-Clifford search timed out"
        )
    group = found["automorphisms"]
    generators = [np.asarray(g, dtype=np.int64) for g in group["generators"]]
    lx, lz = logical_paulis(h_emb)
    n_embedded = int(cast(int, meta["n_embedded"]))
    supports = cast("list[list[int]]", meta["embedding_row_supports"])
    descent = _descended_group(
        generators,
        3 * n_embedded,
        _parity_checks(meta, tripled=True),
        lambda kept: _symplectic_actions(h_emb, np.vstack([lx, lz]), kept),
        keeps_parity=False,
        n_original=n_public,
        supports=supports,
        backend=backend,
        tmp_dir=tmp_dir,
        seed=seed,
        threads=threads,
        max_bsgs_nodes=max_bsgs_nodes,
        search=search,
    )
    certified = group["group_scope"] == "full-code-group"
    return EmbeddedAutomorphismResult(
        embedded_generators=generators,
        embedded_order=str(group["order"]),
        original_generators=descent.generators,
        original_order=descent.order,
        original_order_exact=descent.exact,
        original_scope="descent-of-embedded-group" if certified else "descent-of-embedded-subgroup",
        lower_bound_only=not certified,
        degree=3 * n_embedded,
        n_embedded=n_embedded,
        extra_qubits=int(cast(int, meta["extra_qubits"])),
        embedding={
            "name": embedding.name,
            "row_supports": supports,
            "row_supports_encoding": "materialized_support_lists",
            "duplicate_source": bool(embedding.duplicate_source),
            "semantic_hash": embedding.semantic_hash,
        },
        method="embedded_local_clifford_group",
        search_block="local-clifford",
        group_scope="full-code-group" if certified else "uncertified",
        underlying_method="embedded_local_clifford_group",
        lower_bound_reason="" if certified else "the local-Clifford search of the embedded code is not certified",
        search_configuration={"method": f"qpcm_{backend}", "degree": 3 * n_embedded},
        feed_completeness={"certificate": certified},
        is_exact_for_scope=certified,
        validation={**descent.validation, "original_order_reason": descent.reason},
    )


def _symplectic_actions(
    stabilizers: np.ndarray, logicals: np.ndarray, generators: list[np.ndarray]
) -> list[np.ndarray]:
    """The `[X|Z]` symplectic action of each tripled permutation of a stabilizer code."""
    from .pauli_tableau import run_automorphism_actions_native

    if not generators:
        return []
    actions = run_automorphism_actions_native(stabilizers, logicals, generators, include_physical_symplectic=True)
    return [np.asarray(gen["us"], dtype=np.int8) for gen in cast("list[dict[str, object]]", actions["generators"])]


def _embedded_local_clifford_group(
    sx: np.ndarray,
    lx: np.ndarray,
    sz: np.ndarray,
    lz: np.ndarray,
    *,
    tmp_dir: str | None,
    seed: int,
    threads: int,
    backend: ExactBackend,
    search: SearchOptions | None = None,
) -> dict[str, object]:
    """The local-Clifford automorphism group of an embedded CSS code.

    The group is the code's group on the tripled QPCM (`kind="css"` of
    `find_code_automorphisms` with the `search` controls), taken modulo Paulis.
    """
    from ..api import find_code_automorphisms

    found = find_code_automorphisms(
        {"hx": sx, "hz": sz, "lx": lx, "lz": lz},
        kind="css",
        backend=backend,
        seed=seed,
        threads=threads,
        tmp_dir=tmp_dir,
        timeout_sec=None,  # the call deadline bounds the search
        **cast("dict[str, Any]", dict(search or {})),
    )
    if found["status"] == "timeout":
        raise DeadlineExceeded(
            found["warnings"][0] if found["warnings"] else "embedded local-Clifford search timed out"
        )
    group = found["automorphisms"]
    return {
        "order": group["order"],
        "group_scope": group["group_scope"],
        "generators": [np.asarray(g, dtype=np.int64) for g in group["generators"]],
    }


def find_embedded_automorphisms(
    code: CodeInput,
    *,
    embedding: EmbeddingSpec,
    tmp_dir: str | os.PathLike[str] | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    timeout_sec: float | None = None,
    intersection_max_bsgs_nodes: int = DEFAULT_MAX_NODES,
    max_embedded_bytes: int | None = None,
    materialize_embedded_permutations: bool = False,
    local_clifford: bool = False,
    backend: ExactBackend = "desauto",
    low_weight_method: LowWeightMethod | None = None,
    trials: int | None = None,
    max_vectors: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_exhaustive_rows: int | None = None,
    low_weight_timeout_sec: float | None = None,
    low_weight_class_count: int | None = None,
    low_weight_params: Mapping[str, object] | None = None,
) -> EmbeddedAutomorphismResult:
    """Search the code built by an EmbeddingSpec.

    Action selection and completeness follow the guide's embedded-action policy.

    Args:
        code: CSS or symplectic stabilizer input.
        embedding: Construction specification.
        tmp_dir: Scratch root; None uses a private system directory removed on return.
        seed: Random seed.
        threads: Worker threads; 0 uses available CPUs and -1 uses all hardware threads.
        timeout_sec: Search deadline in seconds; None or 0 is unbounded.
        intersection_max_bsgs_nodes: Dense intersection node budget; 0 removes
            the node cap. The call deadline and stored-entry budget still apply.
        max_embedded_bytes: Byte cap on a materialized block.
            None uses 2 GB; nonpositive values lift the cap.
        materialize_embedded_permutations: Also return embedded-coordinate
            permutations on the compact path, of length n_embedded=C(n+1,2).
        local_clifford: Search local Cliffords; required for non-CSS input.
        backend: Exact backend of every search: "desauto", "traces" or "nauty".
        low_weight_method: Low-weight method of every search, as in
            find_code_automorphisms; None keeps each search's default.
        trials: Search evaluations of every search; None stops at saturation, capped by the search cutoff.
        max_vectors: Retained-row budget of every search; None keeps all rows.
        stab_trials: Evaluations per stability batch.
        stab_target: Consecutive stable batches required to stop; 0 disables it.
        max_exhaustive_rows: Largest rank eligible for exact enumeration.
        low_weight_timeout_sec: Cutoff of each search in seconds; None uses half
            of the time left in the call.
        low_weight_class_count: Lightest weight classes to retain; None or 0
            keeps the classes that span the code.
        low_weight_params: Method parameters, such as saturationTarget, from
            docs/low_weight_params.md.

    Returns:
        EmbeddedAutomorphismResult with the embedded group, its scope and its
        descended group of source-code automorphisms.
    """
    from .._code_spec import _resolve_code_input, _with_logical_basis
    from .._facade_options import _resolve_backend

    if not isinstance(embedding, EmbeddingSpec):
        raise TypeError("embedding must be an EmbeddingSpec value object")
    backend = cast("ExactBackend", _resolve_backend("embedded", backend))
    resolved_seed, resolved_threads = _resolve_seed_threads(seed, threads)
    max_bsgs_nodes = _resolve_intersection_budget(intersection_max_bsgs_nodes)
    materialize_permutations = _exact_bool(
        materialize_embedded_permutations,
        name="materialize_embedded_permutations",
    )
    local_clifford = _exact_bool(local_clifford, name="local_clifford")
    search = _search_options(
        low_weight_method=low_weight_method,
        trials=trials,
        max_vectors=max_vectors,
        stab_trials=stab_trials,
        stab_target=stab_target,
        max_exhaustive_rows=max_exhaustive_rows,
        low_weight_timeout_sec=low_weight_timeout_sec,
        low_weight_class_count=low_weight_class_count,
        low_weight_params=low_weight_params,
    )
    spec = _resolve_code_input(code, kind="embedded")
    if spec.SX is not None and not (embedding.is_complete_graph_all_pairs() and not local_clifford):
        spec = _with_logical_basis(spec)  # the dense embedding carries the logical basis
    if spec.SX is None and not local_clifford:
        raise ValueError("the embedded code of a non-CSS code is searched with local_clifford=True")

    def expired(message: str) -> EmbeddedAutomorphismResult:
        return EmbeddedAutomorphismResult(
            embedded_generators=[],
            embedded_order=None,
            original_generators=[],
            original_order=None,
            lower_bound_only=True,
            degree=0,
            n_embedded=0,
            extra_qubits=0,
            embedding={},
            method="deadline",
            search_block="",
            lower_bound_reason=message,
            status="timeout",
        )

    return run_bounded(
        _nonnegative_finite_real(timeout_sec or 0.0, name="timeout_sec"),
        lambda: (
            _find_embedded_stabilizer_automorphisms(
                np.asarray(spec.s_symp, dtype=np.int8),
                embedding=embedding,
                tmp_dir=tmp_dir,
                seed=resolved_seed,
                threads=resolved_threads,
                max_embedded_bytes=max_embedded_bytes,
                backend=backend,
                max_bsgs_nodes=max_bsgs_nodes,
                search=search,
            )
            if spec.SX is None
            else _find_embedded_automorphisms(
                np.asarray(spec.SX, dtype=np.int8),
                None if spec.LX is None else np.asarray(spec.LX, dtype=np.int8),
                np.asarray(spec.SZ, dtype=np.int8),
                embedding=embedding,
                tmp_dir=tmp_dir,
                seed=resolved_seed,
                threads=resolved_threads,
                max_bsgs_nodes=max_bsgs_nodes,
                max_embedded_bytes=max_embedded_bytes,
                materialize_permutations=materialize_permutations,
                local_clifford=local_clifford,
                backend=backend,
                search=search,
            )
        ),
        expired,
    )


def _search_options(**controls: object) -> dict[str, object]:
    """The set search controls, validated as `find_code_automorphisms` validates them.

    Every control is checked here, before the route picks an analytical
    shortcut that would never reach a search and its own validation.
    """
    from ..automorphism.plan import reject_no_search_options
    from ..automorphism.search_options import (
        _validate_low_weight_public_scalars,
        _validate_public_low_weight_mode,
        reject_bz_unsupported_options,
    )
    from ..low_weight.method_params import canonicalize_method_params

    search = {name: value for name, value in controls.items() if value is not None}
    method = search.get("low_weight_method")
    if method is not None:
        _validate_public_low_weight_mode(method, automorphisms=True)
        reject_no_search_options(method, search)
        reject_bz_unsupported_options(method, search)
    _validate_low_weight_public_scalars({name: value for name, value in search.items() if name != "low_weight_params"})
    if "low_weight_params" in search:
        params = search["low_weight_params"]
        if not isinstance(params, Mapping):
            raise TypeError("low_weight_params must be a mapping")
        # Method parameters given without a method select the random-GE sampler, as on the other routes.
        canonicalize_method_params("random-ge" if method is None else method, dict(params))
    return search


def _find_embedded_automorphisms(
    SX: np.ndarray,
    LX: np.ndarray | None,
    SZ: np.ndarray,
    *,
    embedding: EmbeddingSpec,
    tmp_dir: str | None,
    seed: int,
    threads: int,
    max_bsgs_nodes: int,
    max_embedded_bytes: int | None,
    materialize_permutations: bool,
    backend: ExactBackend,
    local_clifford: bool = False,
    search: SearchOptions | None = None,
) -> EmbeddedAutomorphismResult:
    resolved_seed, resolved_threads = seed, threads
    # The local-Clifford search runs on the dense embedded code, so a complete
    # all-pairs spec is materialized for it.
    use_compact = embedding.is_complete_graph_all_pairs() and not local_clifford

    if use_compact:
        if int(embedding.n_public) != int(SX.shape[1]):
            raise ValueError(f"embedding width {int(embedding.n_public)} does not match code width {int(SX.shape[1])}")
        layout = embedding.symbolic_all_pairs or AllPairsEmbedding(int(embedding.n_public))
        n_public = int(layout.n_original)
        n_embedded = int(layout.n_embedded)
        supports: list[list[int]] = []
        meta: dict[str, object] | None = None
    else:
        assert LX is not None  # the dense route derives the logical basis
        # Dense construction honors the spec's parity matrix: only the "custom"
        # mode builds from the matrix itself.
        parity = embedding.materialize_matrix(max_bytes=max_embedded_bytes)
        if embedding.duplicate_source:
            source_n = int(SX.shape[1])
            if int(embedding.n_public) != 2 * source_n:
                raise ValueError(
                    f"duplicate_source embedding width {int(embedding.n_public)} must equal "
                    f"2 * code width {source_n} = {2 * source_n}"
                )
            canonical = build_embedding_matrix(source_n, embedding="two_copy_blocks")
            is_canonical = parity.shape == canonical.shape and bool(np.array_equal(parity, canonical))
            if is_canonical:
                SX_emb, LX_emb, SZ_emb, LZ_emb, meta = build_embedded_css_code(
                    SX, LX, SZ, embedding="two_copy_blocks", max_embedded_bytes=max_embedded_bytes
                )
            else:
                SX_d = _binary_block_diag(np.asarray(SX, dtype=np.int8))
                LX_d = _binary_block_diag(np.asarray(LX, dtype=np.int8))
                SZ_d = _binary_block_diag(np.asarray(SZ, dtype=np.int8))
                SX_emb, LX_emb, SZ_emb, LZ_emb, meta = build_embedded_css_code(
                    SX_d,
                    LX_d,
                    SZ_d,
                    embedding="custom",
                    custom_embedding=parity,
                    max_embedded_bytes=max_embedded_bytes,
                )
        else:
            if int(embedding.n_public) != int(SX.shape[1]):
                raise ValueError(
                    f"embedding width {int(embedding.n_public)} does not match code width {int(SX.shape[1])}"
                )
            SX_emb, LX_emb, SZ_emb, LZ_emb, meta = build_embedded_css_code(
                SX,
                LX,
                SZ,
                embedding="custom",
                custom_embedding=parity,
                max_embedded_bytes=max_embedded_bytes,
            )
        n_public = int(meta["n_original"])
        supports = list(meta["embedding_row_supports"])
        n_embedded = int(SX_emb.shape[1])

    if use_compact:
        payload = _find_all_pairs_embedded_automorphisms(
            SX,
            SZ,
            tmp_dir=tmp_dir,
            seed=resolved_seed,
            threads=resolved_threads,
            timeout_sec=0.0,  # the call deadline bounds every search
            backend=backend,
            **_classical_search_kwargs(search),
        )
        vertex_generators = coerce_permutation_rows(payload.get("generators", []), int(layout.n_original) + 1)
        embedded_generators = (
            [np.asarray(layout.coordinate_permutation(v), dtype=np.int64) for v in vertex_generators]
            if materialize_permutations
            else []
        )
        order = str(payload.get("order", "1"))
        lower_bound_only = payload.get("lower_bound_only", True) is not False
        method = "compact_all_pairs_vertex_group"
        underlying_method = str(payload.get("method", "all_pairs_vertex_group_intersection"))
        lower_bound_reason = str(payload.get("lower_bound_reason", ""))
        search_configuration = dict(payload.get("search_configuration", {}) or {})
        x_code_info = payload.get("x_code", {})
        z_code_info = payload.get("z_code", {})
        intersection_raw = payload.get("intersection", {})
        x_feed = dict(x_code_info.get("low_weight_feed", {}) or {}) if isinstance(x_code_info, dict) else {}
        z_feed = dict(z_code_info.get("low_weight_feed", {}) or {}) if isinstance(z_code_info, dict) else {}
        intersection_info = dict(intersection_raw) if isinstance(intersection_raw, dict) else {}
        feed_completeness = {
            "x": {
                **x_feed,
                "complete": x_feed.get("complete_code_automorphism_result") is True,
            },
            "z": {
                **z_feed,
                "complete": z_feed.get("complete_code_automorphism_result") is True,
            },
            "intersection": {
                "complete": intersection_info.get("complete_group") is True,
                "method": str(intersection_info.get("method", "")),
            },
        }
        # The compact engine lifts the all-pairs vertex group, a
        # transversal-gate-descendable subgroup of the embedded permutation group.
        group_scope = "uncertified"
    elif local_clifford:
        lc = _embedded_local_clifford_group(
            SX_emb,
            LX_emb,
            SZ_emb,
            LZ_emb,
            tmp_dir=tmp_dir,
            seed=resolved_seed,
            threads=resolved_threads,
            backend=backend,
            search=search,
        )
        embedded_generators = lc["generators"]
        order = str(lc["order"])
        group_scope = str(lc["group_scope"])
        lower_bound_only = group_scope != "full-code-group"
        method = underlying_method = "embedded_local_clifford_group"
        lower_bound_reason = (
            "" if not lower_bound_only else "the local-Clifford search of the embedded code is not certified"
        )
        search_configuration = {"method": f"qpcm_{backend}", "degree": 3 * n_embedded}
        feed_completeness = {"certificate": not lower_bound_only}
    else:
        payload = _dense_embedded_perm_group(
            SX_emb,
            SZ_emb,
            tmp_dir=tmp_dir,
            seed=resolved_seed,
            threads=resolved_threads,
            timeout_sec=0.0,  # the call deadline bounds every search
            backend=backend,
            max_bsgs_nodes=max_bsgs_nodes,
            _inputs_validated=True,
            search=search,
        )
        embedded_generators = [np.asarray(g, dtype=np.int64) for g in payload["generators"]]
        order = str(payload["order"])
        lower_bound_only = bool(payload["lower_bound_only"])
        method = str(payload["method"])
        underlying_method = method
        lower_bound_reason = str(payload.get("lower_bound_reason", ""))
        search_configuration = dict(payload.get("search_configuration", {}) or {})
        feed_completeness = dict(payload.get("feed_completeness", {}) or {})
        # A full-group scope requires complete X/Z feeds and an exact,
        # untruncated native intersection certificate.
        group_scope = "full-code-group" if feed_completeness.get("certificate") is True else "uncertified"

    # Common tail: the descended group of the searched embedded group.
    if use_compact:
        # Every vertex permutation keeps the parity checks; the vertex group
        # descends whole, so no parity search runs.
        descent = _descent_of(
            [np.asarray(layout.original_symplectic(v), dtype=np.int8) for v in vertex_generators],
            [],
            {"embedded_generator_count": len(vertex_generators), "validation_backend": "compact-vertex-action"},
        )
    else:
        assert meta is not None
        actions: Callable[[list[np.ndarray]], Iterable[np.ndarray]]
        if local_clifford:
            from .css_code import css_symplectic_rows

            s_symp, l_symp = css_symplectic_rows(SX_emb, LX_emb, SZ_emb, LZ_emb)
            actions = functools.partial(_symplectic_actions, s_symp, l_symp)
        else:
            blocks = np.tile(np.eye(2, dtype=np.int8), (n_embedded, 1, 1))

            # One dense 2N x 2N action at a time, descended as it is built.
            def actions(kept: list[np.ndarray]) -> Iterable[np.ndarray]:
                return (swaps2sym(perm, blocks) for perm in kept)

        parity_checks = _parity_checks(meta, tripled=local_clifford)
        descent = _descended_group(
            embedded_generators,
            3 * n_embedded if local_clifford else n_embedded,
            parity_checks,
            actions,
            # The permutation group keeps the Z checks, which with no source Z
            # checks span exactly the parity checks; an empty parity matrix is
            # trivially kept by every action.
            keeps_parity=parity_checks.shape[0] == 0
            or (not local_clifford and not np.any(np.asarray(meta["base_sz"]))),
            n_original=n_public,
            supports=supports,
            backend=backend,
            tmp_dir=tmp_dir,
            seed=resolved_seed,
            threads=resolved_threads,
            max_bsgs_nodes=max_bsgs_nodes,
            search=search,
        )
    result_validation = {
        **descent.validation,
        "materialized_embedded_generator_count": int(len(embedded_generators)),
        "original_order_reason": descent.reason,
    }

    # Embedded-group exactness is certified by the X/Z feeds and their
    # intersection.  A generator that has no valid action on the original
    # tableau affects only the separately reported descended-image order;
    # it must not downgrade an otherwise exact embedded-group result.
    embedded_lower_bound_only = lower_bound_only
    is_exact_for_scope = not embedded_lower_bound_only
    return EmbeddedAutomorphismResult(
        embedded_generators=embedded_generators,
        embedded_order=order,
        original_generators=descent.generators,
        original_order=descent.order,
        original_order_exact=descent.exact,
        original_scope="descent-of-embedded-subgroup"
        if embedded_lower_bound_only or use_compact
        else "descent-of-embedded-group",
        lower_bound_only=embedded_lower_bound_only,
        degree=int(layout.n_original) + 1
        if use_compact
        else 3 * int(n_embedded)
        if local_clifford
        else int(n_embedded),
        n_embedded=int(n_embedded),
        extra_qubits=int(layout.n_pairs) if use_compact else int(meta["extra_qubits"]),
        embedding={
            "name": embedding.name,
            "row_supports": supports,
            "row_supports_encoding": ("symbolic_complete_graph_pairs" if use_compact else "materialized_support_lists"),
            "duplicate_source": bool(embedding.duplicate_source),
            "semantic_hash": embedding.semantic_hash,
        },
        method=method,
        search_block="all-pairs-vertices" if use_compact else "local-clifford" if local_clifford else "permutation",
        group_scope=group_scope,
        underlying_method=underlying_method,
        lower_bound_reason=lower_bound_reason,
        vertex_generators=[np.asarray(g, dtype=np.int64) for g in vertex_generators] if use_compact else [],
        search_configuration=search_configuration,
        feed_completeness=feed_completeness,
        is_exact_for_scope=is_exact_for_scope,
        validation=result_validation,
    )
