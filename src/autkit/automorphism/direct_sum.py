"""Detect direct-sum components and assemble their automorphism groups.

Equivalent components contribute wreath products.
Joint runs establish component isomorphism classes.
"""

from __future__ import annotations

import itertools
import math
import operator
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._linalg.gf2_matmul import _gf2_native_module
from .._linalg.gf2_rref import gf2_rank, gf2_rref_basis
from .._linalg.packing import LITTLE_U64, PackedRows, pack_rows
from ..low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK
from ..low_weight.finalization import _block_support_row_weights, _hamming_row_weights, _rank_supporting_frontier
from ..matrix_io import _resolve_code_matrix, coerce_binary_matrix
from ..runtime.deadline import low_weight_share, remaining_sec
from .binary_code_helpers import sorted_unique_binary_rows, stream_binary_codeword_weight_histograms
from .plan import FindAutomorphismsConfig, PreparedCode, SearchPlan
from .result import DIRECT_SUM_COMPONENT_CLASSES_SCOPE, DIRECT_SUM_COMPONENT_GROUPS_SCOPE, RawLowWeightResult

if TYPE_CHECKING:
    from ..types import BinaryCodeInput

_LABEL_CHUNK_ENTRIES = 1 << 22


def _label_components(chunks: Callable[[], Iterator[np.ndarray]], n: int) -> np.ndarray:
    """Label every position with the smallest position of its component.

    `chunks` yields boolean position-incidence blocks (rows by `n`). Each
    sweep lowers every label to the minimum label over the rows that contain
    it, then pointer-jumps; a sweep that changes nothing ends the search. The
    labels only ever move to positions of the same component, so the fixed
    point is the component minimum. The call deadline is polled after every
    chunk and every sweep, and once more before the labels are returned.
    """
    labels = np.arange(n, dtype=np.int32)
    sentinel = np.int32(n)
    while True:
        updated = labels.copy()
        for incidence in chunks():
            remaining_sec()
            if not incidence.size:
                continue
            row_min = np.where(incidence, updated[None, :], sentinel).min(axis=1)
            np.minimum(updated, np.where(incidence, row_min[:, None], sentinel).min(axis=0), out=updated)
        while True:
            jumped = updated[updated]
            if np.array_equal(jumped, updated):
                break
            updated = jumped
        remaining_sec()
        if np.array_equal(updated, labels):
            return labels
        labels = updated


def _dense_incidence_chunks(bases: Sequence[np.ndarray], tb: int, n: int) -> Callable[[], Iterator[np.ndarray]]:
    def chunks() -> Iterator[np.ndarray]:
        step = max(1, _LABEL_CHUNK_ENTRIES // max(1, tb * n))
        for basis in bases:
            for start in range(0, int(basis.shape[0]), step):
                block = np.asarray(basis[start : start + step]) != 0
                yield block.reshape(len(block), tb, n).any(axis=1) if tb > 1 else block

    return chunks


def _unpacked_bytes(row_count: int, cols: int) -> int:
    """Bytes `_unpack_int_rows` allocates: the packed copy and the unpacked rows."""
    return int(row_count) * 9 * ((int(cols) + 7) // 8)


def _unpack_int_rows(words: Sequence[int], cols: int, *, max_bytes: int | None = None) -> np.ndarray | None:
    """Python-int rows (bit `c` is column `c`) as `0/1` `uint8` rows of width `cols`.

    `None` when the unpack would allocate more than `max_bytes`.
    """
    if max_bytes is not None and _unpacked_bytes(len(words), cols) > max_bytes:
        return None
    width = (cols + 7) // 8
    raw = b"".join(int(word).to_bytes(width, "little") for word in words)
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :cols]


def _packed_int_incidence_chunks(words: Sequence[int], cols: int, tb: int) -> Callable[[], Iterator[np.ndarray]]:
    n = cols // tb

    def chunks() -> Iterator[np.ndarray]:
        step = max(1, _LABEL_CHUNK_ENTRIES // max(1, cols))
        for start in range(0, len(words), step):
            block = cast(np.ndarray, _unpack_int_rows(words[start : start + step], cols)).view(bool)
            yield block.reshape(len(block), tb, n).any(axis=1) if tb > 1 else block

    return chunks


def _labels_native() -> Any:
    """The native GF(2) extension when it labels components, else `None`."""
    native = _gf2_native_module()
    return native if native is not None and hasattr(native, "_gf2_component_labels_u64") else None


def packed_component_labels(packed: np.ndarray, cols: int, tb: int) -> np.ndarray:
    """Return component labels from packed rows in one native union-find pass."""
    labels = np.empty(int(cols) // int(tb), dtype=np.int32)
    remaining_sec()
    _labels_native()._gf2_component_labels_u64(
        np.ascontiguousarray(packed, dtype=LITTLE_U64), int(cols), int(tb), labels
    )
    return labels


def component_labels(bases: Sequence[np.ndarray], tb: int) -> np.ndarray:
    """Component labels of the positions of row-reduced bases (block index modulo `n`)."""
    cols = int(bases[0].shape[1])
    if _labels_native() is not None:
        packed = pack_rows(bases[0]) if len(bases) == 1 else np.vstack([pack_rows(basis) for basis in bases])
        return packed_component_labels(packed, cols, tb)
    return _label_components(_dense_incidence_chunks(bases, tb, cols // tb), cols // tb)


def packed_int_component_labels(words: Sequence[int], cols: int, tb: int) -> np.ndarray:
    """Component labels of a Python-int row-reduced basis (bit `c` is column `c`)."""
    if _labels_native() is not None:
        width = 8 * ((int(cols) + 63) // 64)
        raw = b"".join(int(word).to_bytes(width, "little") for word in words)
        return packed_component_labels(np.frombuffer(raw, dtype=LITTLE_U64).reshape(len(words), width // 8), cols, tb)
    return _label_components(_packed_int_incidence_chunks(words, cols, tb), cols // tb)


def _label_parts(labels: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """Components as sorted position tuples, ordered by first position."""
    if not labels.size:
        return ()
    order = np.argsort(labels, kind="stable")
    boundaries = np.flatnonzero(np.diff(labels[order])) + 1
    return tuple(tuple(int(item) for item in part) for part in np.split(order, boundaries))


def component_counts(labels: np.ndarray | None) -> tuple[int, int]:
    """`(component_count, nontrivial_count)`; a nontrivial component has two or more positions."""
    if labels is None or not labels.size:
        return 0, 0
    sizes = np.bincount(labels, minlength=int(labels.size))
    return int(np.count_nonzero(sizes)), int(np.count_nonzero(sizes >= 2))


def _column_owner(columns: Sequence[Sequence[int] | np.ndarray], size: int) -> np.ndarray:
    """The component index of each of `size` global columns."""
    owner = np.zeros(size, dtype=np.int64)
    for index, part_columns in enumerate(columns):
        owner[np.asarray(part_columns, dtype=np.int64)] = index
    return owner


@dataclass(frozen=True, slots=True)
class DirectSumSplit:
    """The component codes of a direct sum: the one extraction every direct-sum path uses.

    `parts` are the position tuples ordered by first position and
    `columns` the block-major global columns `q + b*n` of each part.
    `local_bases[i]` holds component `i`'s row-reduced local basis of
    every input family (one family for a code, two for the separately
    preserved CSS rowspaces). Equal `keys` mean equal local codes under the
    order-preserving relabelling of the two parts.
    """

    tb: int
    n: int
    parts: tuple[tuple[int, ...], ...]
    columns: tuple[np.ndarray, ...]
    local_bases: tuple[tuple[np.ndarray, ...], ...]
    keys: tuple[bytes, ...]
    # True when local matrices contain defining rows rather than bases.
    row_set: bool = False

    def basis(self, index: int) -> np.ndarray:
        """Component `index`'s local basis of the first family."""
        return self.local_bases[index][0]

    def rank(self, index: int) -> int:
        """Return the local row count: rank for a basis, defining-row count for a row-set split."""
        return int(self.local_bases[index][0].shape[0])

    def signature(self, index: int) -> tuple[int, tuple[int, ...]]:
        """Size and ranks: isomorphic components have equal signatures."""
        return len(self.parts[index]), tuple(int(local.shape[0]) for local in self.local_bases[index])

    def key_classes(self) -> list[list[int]]:
        """Component indices grouped by equal key, each group and the groups in first-position order."""
        groups: dict[bytes, list[int]] = {}
        for index, key in enumerate(self.keys):
            groups.setdefault(key, []).append(index)
        return list(groups.values())

    def column_components(self) -> np.ndarray:
        """The component index of every global column."""
        return _column_owner(self.columns, self.tb * self.n)

    def row_components(self, rows: np.ndarray) -> np.ndarray | None:
        """The component of each nonzero global row, or `None` when a row meets two components."""
        owner = self.column_components()
        found = np.empty(len(rows), dtype=np.int64)
        step = max(1, _LABEL_CHUNK_ENTRIES // max(1, owner.size))
        for start in range(0, len(rows), step):
            support = np.asarray(rows[start : start + step]) != 0
            low = np.where(support, owner[None, :], len(self.parts)).min(axis=1)
            if not np.array_equal(low, np.where(support, owner[None, :], -1).max(axis=1)):
                return None
            found[start : start + step] = low
        return found

    def restrict(self, rows: np.ndarray, index: int) -> np.ndarray:
        """Global `rows` read on component `index`'s local columns."""
        return np.ascontiguousarray(np.asarray(rows)[:, self.columns[index]], dtype=np.int8)

    def lift(self, local_rows: Sequence[np.ndarray], max_bytes: int) -> tuple[np.ndarray, list[list[int]], int]:
        """Scatter per-component local rows into global columns.

        Whole components are lifted in order while the dense rows fit
        `max_bytes`. Returns the lifted rows, each component's
        `[start, stop)` row range (empty when it was left out) and the number
        of components lifted.
        """
        cols = self.tb * self.n
        total = fitted = 0
        for rows in local_rows:
            if (total + int(rows.shape[0])) * cols > max_bytes:
                break
            total += int(rows.shape[0])
            fitted += 1
        lifted = np.zeros((total, cols), dtype=np.int8)
        ranges: list[list[int]] = []
        start = 0
        for index, rows in enumerate(local_rows):
            stop = start + int(rows.shape[0]) if index < fitted else start
            if stop > start:
                lifted[start:stop, self.columns[index]] = rows
            ranges.append([start, stop])
            start = stop
        return lifted, ranges, fitted


def split_bases(bases: Sequence[np.ndarray], tb: int, *, labels: np.ndarray | None = None) -> DirectSumSplit:
    """Extract the component codes of row-reduced bases of one width.

    Each basis row joins the component of its pivot; every RREF row lies within
    one component, so restricting them leaves independent, row-reduced local
    bases. `labels` are the precomputed `component_labels`.
    """
    tb = int(tb)
    n = int(bases[0].shape[1]) // tb
    if labels is None:
        labels = component_labels(bases, tb)
    parts = _label_parts(labels)
    owner = np.empty(n, dtype=np.int64)
    for index, part in enumerate(parts):
        owner[list(part)] = index
    offsets = n * np.arange(tb, dtype=np.int64)[:, None]
    columns = tuple((np.asarray(part, dtype=np.int64)[None, :] + offsets).ravel() for part in parts)
    per_family = []
    for basis in bases:
        dense = np.asarray(basis)
        pivots = np.argmax(dense != 0, axis=1) % n if dense.shape[0] else np.zeros(0, dtype=np.int64)
        row_owner = owner[pivots]
        order = np.argsort(row_owner, kind="stable")
        bounds = np.searchsorted(row_owner[order], np.arange(len(parts) + 1))
        per_family.append(
            [
                np.ascontiguousarray(dense[order[bounds[i] : bounds[i + 1]]][:, columns[i]], dtype=np.int8)
                for i in range(len(parts))
            ]
        )
    local_bases = tuple(tuple(family[i] for family in per_family) for i in range(len(parts)))
    keys = tuple(
        b"".join(repr(local.shape).encode() + local.tobytes() for local in component) for component in local_bases
    )
    return DirectSumSplit(tb=tb, n=n, parts=parts, columns=columns, local_bases=local_bases, keys=keys)


def split_rows(rows: np.ndarray, tb: int, labels: np.ndarray | None = None) -> tuple[DirectSumSplit | None, str | None]:
    """Split defining rows along their rowspace's direct-sum components.

    Keep each component's nonzero local rows, deduplicated and sorted.

    Args:
        rows: Binary defining rows in block-major order.
        tb: Number of coordinate blocks.
        labels: The component labels of the rows' rowspace when already
            computed (`PreparedCode.component_labels` of the defining rows).

    Returns:
        `(split, None)` on success. Otherwise `(None, reason)` for a zero
        code, fewer than two components that carry codewords
        (`_carrying_components`) or a row meeting multiple components.
    """
    dense = sorted_unique_binary_rows(np.asarray(rows, dtype=np.uint8) & 1)
    dense = dense[np.any(dense != 0, axis=1)]
    if not dense.shape[0]:
        return None, "the code is zero"
    if labels is None:
        labels = component_labels((gf2_rref_basis(dense)[0],), tb)
    # The rows span their rowspace, so a position some codeword uses is one some row uses.
    if _carrying_components(labels, dense.any(axis=0), int(tb)) <= 1:
        return None, "one component holds every codeword"
    tb = int(tb)
    n = int(dense.shape[1]) // tb
    parts = _label_parts(labels)
    offsets = n * np.arange(tb, dtype=np.int64)[:, None]
    columns = tuple((np.asarray(part, dtype=np.int64)[None, :] + offsets).ravel() for part in parts)
    shell = DirectSumSplit(tb=tb, n=n, parts=parts, columns=columns, local_bases=(), keys=())
    owners = shell.row_components(dense)
    if owners is None:
        return None, "a defining row meets two components"
    local_rows = tuple(
        (np.ascontiguousarray(dense[owners == i][:, columns[i]], dtype=np.int8),) for i in range(len(parts))
    )
    keys = tuple(repr(local.shape).encode() + local.tobytes() for (local,) in local_rows)
    split = DirectSumSplit(tb=tb, n=n, parts=parts, columns=columns, local_bases=local_rows, keys=keys, row_set=True)
    return split, None


def split_decline_reason(prepared: PreparedCode, budget_bytes: int) -> str | None:
    """Why a `decompose=True` search cannot split the code, or `None` when it can.

    The code must have at least two components that carry codewords
    (`_carrying_components`). A sparse input's basis is unpacked to dense
    rows for the split; it must fit `budget_bytes`.
    """
    if not prepared.rank:
        return "the code is zero"
    if _supported_component_count(prepared) <= 1:
        return "one component holds every codeword"
    if prepared.basis is None and _unpacked_bytes(len(prepared.packed_basis), prepared.cols) > budget_bytes:
        return "basis byte budget"
    return None


def split_prepared_code(prepared: PreparedCode, budget_bytes: int) -> DirectSumSplit:
    """`split_bases` of a prepared code's canonical basis and component labels."""
    basis = prepared.basis
    if basis is None:
        unpacked = _unpack_int_rows(prepared.packed_basis, prepared.cols, max_bytes=budget_bytes)
        if unpacked is None:
            raise MemoryError("the unpacked basis exceeds the memory budget")
        basis = unpacked.view(np.int8)
    assert prepared.component_labels is not None
    return split_bases((basis,), int(prepared.tb), labels=prepared.component_labels)


def split_code(prepared: PreparedCode) -> DirectSumSplit | None:
    """The split of a dense prepared code, or `None` when it does not split (`split_decline_reason`)."""
    # A dense basis needs no unpacking, so no byte budget applies.
    return None if split_decline_reason(prepared, 0) is not None else split_prepared_code(prepared, 0)


def split_summary(split: DirectSumSplit, *, requested: bool) -> dict[str, object]:
    """The always-on `direct_sum` counts of a split code."""
    return {
        "requested": bool(requested),
        "component_count": len(split.parts),
        "nontrivial_count": sum(len(part) >= 2 for part in split.parts),
    }


def _carrying_components(labels: np.ndarray, used_columns: np.ndarray, tb: int) -> int:
    """How many components hold a position that some codeword uses, given the code's used columns.

    Free and zero positions are components of their own, but splitting them off gains nothing: on every route (the
    search, the defining rows, every backend) a code is split only when at least two of its components carry
    codewords.
    """
    used = np.asarray(used_columns, dtype=bool).reshape(int(tb), int(labels.size)).any(axis=0)
    return int(np.unique(labels[used]).size)


def _supported_component_count(prepared: PreparedCode) -> int:
    """`_carrying_components` of a prepared code, read from its basis."""
    labels = prepared.component_labels
    if labels is None or not labels.size:
        return 0
    tb, n = int(prepared.tb), int(labels.size)
    if prepared.basis is not None:
        used_columns = np.asarray(prepared.basis, dtype=np.uint8).any(axis=0)
    else:
        mask = 0
        for word in prepared.packed_basis:
            mask |= int(word)
        used_columns = np.array([(mask >> column) & 1 for column in range(tb * n)], dtype=bool)
    return _carrying_components(labels, used_columns, tb)


def _plan_decline_reason(plan: SearchPlan) -> str | None:
    """Why a `decompose=True` plan searches the whole code (`split_decline_reason`)."""
    return split_decline_reason(plan.prepared_code, int(plan.resources.memory_budget_bytes))


def plan_split(plan: SearchPlan) -> tuple[DirectSumSplit | None, str | None]:
    """The split a `decompose=True` plan searches, else `None` and the reason (`_plan_decline_reason`)."""
    reason = _plan_decline_reason(plan)
    if reason is not None:
        return None, reason
    return split_prepared_code(plan.prepared_code, int(plan.resources.memory_budget_bytes)), None


def direct_sum_summary(plan: SearchPlan, *, requested: bool) -> dict[str, object]:
    """The `direct_sum` block every Desauto and Traces result carries.

    A decomposed search replaces it with its own block (`applied=True`); a
    request that did not split the code reports why.
    """
    prepared = plan.prepared_code
    count, nontrivial = component_counts(prepared.component_labels)
    summary: dict[str, object] = {
        "requested": bool(requested),
        "component_count": count,
        "nontrivial_count": nontrivial,
    }
    if requested:
        summary.update(applied=False, reason=_plan_decline_reason(plan))
    return summary


def code_components(
    matrix: BinaryCodeInput, *other_matrices: BinaryCodeInput, tb: int = 1
) -> tuple[tuple[int, ...], ...]:
    """Find the finest direct-sum partition of coordinate positions.

    Args:
        matrix: Binary matrix or single-matrix corpus input.
        *other_matrices: Additional same-width matrices (such as `(HX, HZ)` for CSS).
        tb: Column block count (`1` binary, `2` `[X|Z]`, `3` `[X|Z|X+Z]`).

    Returns:
        Sorted tuples of zero-based coordinate positions ordered by first element
        (zero and free coordinates form singletons; width zero returns `()`).

    Raises:
        ValueError: Matrices have incompatible widths or `tb` is invalid.
    """
    if isinstance(tb, (bool, np.bool_)):
        raise ValueError("tb must be a positive integer")
    try:
        blocks = operator.index(tb)
    except TypeError as exc:
        raise ValueError("tb must be a positive integer") from exc
    if blocks < 1:
        raise ValueError("tb must be a positive integer")
    matrices = tuple(coerce_binary_matrix(_resolve_code_matrix(item)) for item in (matrix, *other_matrices))
    width = int(matrices[0].shape[1])
    if width % blocks or any(int(item.shape[1]) != width for item in matrices):
        raise ValueError("matrices must have the same width, divisible by tb")
    return split_bases(tuple(gf2_rref_basis(item)[0] for item in matrices), blocks).parts


def _class_weights(rows: np.ndarray, tb: int, *, hamming: bool) -> np.ndarray:
    """Row weights in the metric whose classes the component retains."""
    if hamming or tb == 1:
        return _hamming_row_weights(rows)
    return _block_support_row_weights(rows, tb)


def _canonical_component_rows(
    rows: np.ndarray, *, tb: int, hamming: bool, rank: int, class_count: int
) -> tuple[np.ndarray, dict[int, int]]:
    """Keep the canonical retained classes: the `class_count` lightest, or the shortest spanning prefix.

    Both selections depend only on the component's own codewords, so
    isomorphic components keep corresponding classes.
    """
    weights = _class_weights(rows, tb, hamming=hamming)
    if class_count > 0:
        distinct = np.unique(weights[weights > 0])
        weights = np.where(np.isin(weights, distinct[:class_count]), weights, 0)
    gains: dict[int, int] = {}
    classes, span, _ = _rank_supporting_frontier(rows, weights, cols=rows.shape[1], input_rank=rank, rank_gains=gains)
    ceiling = max(classes, default=0) if class_count == 0 and span == rank else int(weights.max(initial=0))
    mask = (weights > 0) & (weights <= ceiling)
    kept = np.ascontiguousarray(rows[mask], dtype=np.int8)
    if hamming and tb > 1:
        # The result reports block support. On the tripled Pauli lift it is half the Hamming weight.
        support = _class_weights(kept, tb, hamming=False)
        if np.array_equal(weights[mask], 2 * support):
            gains = {w // 2: gain for w, gain in gains.items()}
        elif not np.array_equal(weights[mask], support):
            gains = {}
            _rank_supporting_frontier(kept, support, cols=rows.shape[1], input_rank=rank, rank_gains=gains)
    return kept, gains


def _report_component_span(payload: dict[str, Any], *, ceiling: int | None = None) -> None:
    """Report the rank of the retained pure rows. A mixed sum adds no rank beyond its lighter summands."""
    gains: Counter[int] = Counter()
    input_rank = 0
    for part in payload["components"]:
        input_rank += part["rank"]
        start, stop = part["row_range"]
        if stop > start:
            gains.update({w: n for w, n in part["rank_gain_by_weight"].items() if ceiling is None or w <= ceiling})
    span = sum(gains.values())
    lowest = gains[min(gains)] if gains else 0
    payload.update(
        rows_basis=input_rank,
        rank_supporting_weight_classes=sorted(gains),
        rank_support_span_rank=span,
        lowest_class_span_rank=lowest,
        completion_spans_input_rank=span == input_rank,
        completed_lowest_class_spans_input_rank=bool(
            input_rank and lowest == input_rank and payload["completion_exact"]
        ),
        rank_frontier_weight=max(gains, default=0) if span == input_rank else 0,
    )


# Fields of a component search that describe its own rows; the decomposed result recomputes them for its rows.
_COMPONENT_ROW_FIELDS = frozenset(
    {
        "weight_counts",
        "hamming_weight_counts",
        "block_weight_counts",
        "tb_weight_counts",
        "low_weight_output_weight_counts",
        "low_weight_output_rows",
        "low_weight_output_weight_classes",
        "weight_classes_found",
        "hamming_weight_classes_found",
        "retained_weight_classes",
        "rank_frontier_weight",
        "rank",
        "cols",
        "n",
    }
)

# Fields of a component search that certify or bound its own classes (BZ, CSS-side BZ, the count, Stern's rigorous
# bound, the enumeration's histogram). They describe one component's code, so each stays in its component's record.
_COMPONENT_EVIDENCE_PREFIXES = ("bz_", "css_bz_", "count_certificate")
_COMPONENT_EVIDENCE_FIELDS = frozenset(
    {
        "sampler_bound",
        "exhaustive_weight_counts",
        "exhaustive_weight_count_metric",
        "certified_on_tripled_lift",
        "low_weight_result_transport",
        "desauto_invariant_completeness_verified",
        "desauto_invariant_completeness_verification",
    }
)


def _component_evidence(payload: Mapping[str, object]) -> dict[str, object]:
    """The fields of a component search's payload that certify or bound that component alone."""
    return {
        key: value
        for key, value in payload.items()
        if key in _COMPONENT_EVIDENCE_FIELDS or key.startswith(_COMPONENT_EVIDENCE_PREFIXES)
    }


# Stop reasons in the order a merged report keeps them (docs/guide.md, "Stopping rules"). The classes of a direct
# sum are only as complete as its weakest component's: a stop that cut a component's search short comes first, then
# a stop not listed here, then a stop rule that fired (weakest evidence first), and the three that prove the classes
# last, so neither a cut nor any unproved stop is hidden by another component's saturation, enumeration or certificate.
_CUT_STOPS = (
    "timeout",
    "projected-over-budget",
    "stalled",
    "memory-guard",
    "memory-budget",
    "memory",
    "vector-cap",
    "trial-budget",
)
_REACHED_STOPS = (
    "stability-target",
    "rank-complete",
    "no-active-weights",
    "unique-target",
    "saturated",
    "bound-target",
)
_PROVED_STOPS = ("certified", "exhaustive-rowspace", "zero-rank")
_STOP_ORDER = _CUT_STOPS + _REACHED_STOPS + _PROVED_STOPS


def _summed_search_fields(payloads: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """The counters of the component searches added up, and the stop the merged report keeps."""
    out: dict[str, object] = {}
    for name in ("low_weight_trials_done", "low_weight_batches_done"):
        values = [int(cast(int, p[name])) for p in payloads if isinstance(p.get(name), int)]
        if values:
            out[name] = sum(values)
    occurrences: dict[str, int] = {}
    for p in payloads:
        counts = p.get("occurrence_weight_counts")
        if isinstance(counts, Mapping):
            for weight, count in counts.items():
                occurrences[str(weight)] = occurrences.get(str(weight), 0) + int(cast(int, count))
    if occurrences:
        out["occurrence_weight_counts"] = occurrences
    stops = [str(p["low_weight_stop_reason"]) for p in payloads if p.get("low_weight_stop_reason")]
    if stops:
        out["low_weight_stop_reason"] = min(
            stops, key=lambda stop: _STOP_ORDER.index(stop) if stop in _STOP_ORDER else len(_CUT_STOPS) - 0.5
        )
    return out


# Why random-GE's pair pass stayed off, in the order a merged report keeps the reasons (pair_scan.hpp's gate): the call
# turned it off, the lane cannot run it, the gate expected too little gain, the rank was too small.
_PAIR_SCAN_REASON_ORDER = ("off", "lane", "gain", "rank")


def _merged_pair_scan(records: Sequence[object]) -> dict[str, object] | None:
    """The component searches' `random_ge_pair_scan` records as one record that holds for the whole call.

    The pass ran when any component ran it, and its pairs and the bytes the preflights charged for it are the
    components' sums; `reasons` lists the reasons of the components searched (a reused or zero-rank component runs
    no search), in their order, and the merged reason is empty when any ran it, else the first in
    _PAIR_SCAN_REASON_ORDER (empty when no component ran a random-GE search). It ended out of reach when any
    component's did. The gate's gain and cost, the trial the pass ended at and the width it was planned at belong to
    one search each: they stay in the components' records, null here. None when no component reported one.
    """
    present = [record for record in records if isinstance(record, Mapping)]
    if not present:
        return None
    reasons = [str(record.get("reason") or "") for record in present]
    enabled = any(record.get("enabled") is True for record in present)
    rank = {reason: index for index, reason in enumerate(_PAIR_SCAN_REASON_ORDER)}
    stopped = [reason for reason in reasons if reason]
    reason = "" if enabled or not stopped else min(stopped, key=lambda name: rank.get(name, len(rank)))
    return {
        "enabled": enabled,
        "reason": reason,
        "reasons": reasons,
        "gain": None,
        "cost": None,
        "pairs_weighed": sum(int(cast(int, record.get("pairs_weighed") or 0)) for record in present),
        "pairs_offered": sum(int(cast(int, record.get("pairs_offered") or 0)) for record in present),
        "stopped_at_trial": None,
        "stop_reason": "out-of-reach" if any(record.get("stop_reason") == "out-of-reach" for record in present) else "",
        "planned_columns": None,
        "planned_bytes": sum(int(cast(int, record.get("planned_bytes") or 0)) for record in present),
    }


def decomposed_low_weight(
    plan: SearchPlan,
    split: DirectSumSplit,
    *,
    class_counts: Sequence[int] | None = None,
    weight_ceilings: Sequence[int] | None = None,
    _reuse: Mapping[int, tuple[Mapping[str, object], np.ndarray, Mapping[str, object] | None, bool]] | None = None,
    _out_prior: dict[int, tuple[dict[str, object] | None, bool]] | None = None,
) -> RawLowWeightResult:
    """Search every component of `split` separately and lift the union of their canonical classes.

    Components run in order of first position. A component whose local basis
    equals an earlier one reuses that component's rows. Each search gets an
    equal share of the low-weight time still left, the memory budget minus the
    rows already held, and the full thread budget. `class_counts` overrides the
    class count of each component (default: the plan's for every one).
    `weight_ceilings`, when given, caps each component's retained weight on
    methods that support an explicit weight ceiling (e.g. Stern).
    """
    from ..low_weight.stern_ge_low_weight import is_stern_ge_mode
    from .generation_pipeline import _derive_low_weight_plan, _run_low_weight_plan
    from .low_weight_feed import _prepare_desauto_invariant_feed, _report_low_weight_payload_rows
    from .search_options import resolve_block_constraint

    started = time.perf_counter()
    tb = split.tb
    if class_counts is not None and len(class_counts) != len(split.parts):
        raise ValueError(f"class_counts length {len(class_counts)} != component count {len(split.parts)}")
    if weight_ceilings is not None and len(weight_ceilings) != len(split.parts):
        raise ValueError(f"weight_ceilings length {len(weight_ceilings)} != component count {len(split.parts)}")
    exact_effective = None if plan.exact_backend is None else plan.exact_backend.effective
    block_constraint = (
        isinstance(plan.call, FindAutomorphismsConfig)
        and tb == 2
        and bool(resolve_block_constraint(plan.call.add_b, tb=2, backend=exact_effective))
    )
    hamming_closure = isinstance(plan.call, FindAutomorphismsConfig) and tb == 2
    stern_method = is_stern_ge_mode(plan.low_weight.method)
    class_count = int(plan.low_weight.class_count)
    budget_bytes = int(plan.resources.memory_budget_bytes)
    total_sec = low_weight_share(float(plan.resources.low_weight_timeout_sec))
    first_by_key: dict[bytes, int] = {}
    reused_indices = set(_reuse) if _reuse else set()
    pending = len({key for index, key in enumerate(split.keys) if split.rank(index) and index not in reused_indices})
    lw_started = time.monotonic()
    held = 0
    local_rows: list[np.ndarray] = []
    entries: list[dict[str, object]] = []
    component_verified: list[bool] = []
    identity: dict[str, object] = {}
    searched: list[dict[str, object]] = []
    rows_verified = True
    for index, (part, key) in enumerate(zip(split.parts, split.keys, strict=True)):
        local_basis, rank = split.basis(index), split.rank(index)
        ceiling_override = max(0, int(weight_ceilings[index])) if weight_ceilings is not None else 0
        if class_counts is not None:
            class_count = max(0, int(class_counts[index]))
            key = key + b"c" + class_count.to_bytes(4, "little")  # a reused component keeps its own class request
        if ceiling_override > 0:
            key = key + b"w" + ceiling_override.to_bytes(4, "little")
        entry: dict[str, object] = {
            "index": index,
            "qubits_or_coordinates": list(part),
            "columns": split.columns[index].tolist(),
            "rank": rank,
            "reused_from": None,
        }
        comp_payload: dict[str, object] | None = None
        comp_verified = True
        if not rank:
            rows = np.zeros((0, int(local_basis.shape[1])), dtype=np.int8)
            entry.update(
                completion_attempted=True,
                completion_exact=True,
                completion_spans_input_rank=True,
                rank_gain_by_weight={},
                completion_method="zero-component",
                stop_reason=None,
                timeout_share_sec=0.0,
                search_seconds=0.0,
            )
        elif _reuse is not None and index in _reuse:
            prior_entry, prior_rows, prior_payload, prior_verified = _reuse[index]
            rows = prior_rows
            comp_verified = bool(prior_verified)
            rows_verified = rows_verified and comp_verified
            for name in (
                "completion_attempted",
                "completion_exact",
                "completion_method",
                "completion_spans_input_rank",
                "rank_gain_by_weight",
                "stop_reason",
                "timeout_share_sec",
                "search_seconds",
                "reused_from",
                "random_ge_pair_scan",
                "result_truncated",
                "evidence",
            ):
                if name in prior_entry:
                    entry[name] = prior_entry[name]
            if prior_entry.get("reused_from") is None:
                first_by_key[key] = index
            if prior_payload is not None:
                prior_dict = dict(prior_payload)
                comp_payload = prior_dict
                if not identity:
                    identity = prior_dict
                searched.append(prior_dict)
        elif key in first_by_key:
            source = first_by_key[key]
            rows = local_rows[source]
            comp_verified = component_verified[source]
            rows_verified = rows_verified and comp_verified
            entry.update(
                {
                    name: entries[source][name]
                    for name in (
                        "completion_attempted",
                        "completion_exact",
                        "completion_method",
                        "completion_spans_input_rank",
                        "rank_gain_by_weight",
                        "stop_reason",
                    )
                },
                timeout_share_sec=0.0,
                search_seconds=0.0,
                reused_from=source,
            )
            if "random_ge_pair_scan" in entries[source]:
                entry["random_ge_pair_scan"] = entries[source]["random_ge_pair_scan"]
        else:
            first_by_key[key] = index
            share = (
                0.0 if total_sec <= 0.0 else max((total_sec - (time.monotonic() - lw_started)) / max(1, pending), 1e-9)
            )
            pending -= 1
            remaining_mb = max(1, (budget_bytes - held) >> 20)
            tick = time.perf_counter()
            derive_overrides: dict[str, object] = {}

            if ceiling_override > 0 and stern_method and not (hamming_closure and not block_constraint):
                existing_stern = dict(getattr(plan.call, "stern_params", None) or {})
                if "weightCeiling" not in existing_stern:
                    existing_stern["weightCeiling"] = int(ceiling_override)
                    derive_overrides["stern_params"] = existing_stern
            component_plan = _derive_low_weight_plan(
                plan,
                matrix=local_basis,
                tb=tb,
                low_weight_timeout_sec=float(share),
                memory_budget_mb=int(remaining_mb),
                low_weight_class_count=int(class_count),
                decompose=False,
                store_in=None,
                store_validate=True,
                store_class_count=0,
                store_out=None,
                store_format="auto",
                store_append=False,
                **derive_overrides,
            )
            raw = _run_low_weight_plan(component_plan)
            payload = dict(raw.payload)
            produced = raw.rows.dense() if isinstance(raw.rows, PackedRows) else np.asarray(raw.rows, dtype=np.int8)
            comp_verified = bool(raw.rows_verified)
            rows_verified = rows_verified and comp_verified
            if hamming_closure:
                payload, feed = _prepare_desauto_invariant_feed(
                    local_basis,
                    payload,
                    produced,
                    tb=2,
                    memory_budget_mb=int(remaining_mb),
                    block_constraint_applied=block_constraint,
                    input_basis=local_basis,
                )
                produced = feed.dense() if isinstance(feed, PackedRows) else np.asarray(feed, dtype=np.int8)
                closed = payload.get("desauto_invariant_rows_complete") is True
            else:
                closed = payload.get("completion_exact") is True and payload.get("completion_truncated") is not True
            closed = closed and payload.get("result_truncated") is not True
            rows, gains = _canonical_component_rows(
                produced,
                tb=tb,
                hamming=(hamming_closure and not block_constraint) or tb == 3,
                rank=rank,
                class_count=class_count,
            )
            entry.update(
                completion_attempted=payload.get("completion_attempted") is True,
                completion_exact=bool(closed),
                completion_method=str(payload.get("low_weight_method") or payload.get("method") or ""),
                completion_spans_input_rank=sum(gains.values()) == rank,
                rank_gain_by_weight=gains,
                stop_reason=payload.get("low_weight_stop_reason"),
                timeout_share_sec=float(share),
                search_seconds=time.perf_counter() - tick,
            )
            if isinstance(payload.get("random_ge_pair_scan"), Mapping):
                entry["random_ge_pair_scan"] = dict(cast("Mapping[str, object]", payload["random_ge_pair_scan"]))
            if payload.get("result_truncated") is True:
                entry["result_truncated"] = True
            evidence = _component_evidence(payload)
            if evidence:
                entry["evidence"] = evidence
            if not identity:
                # The first search's payload: the decomposed result carries every field a whole-code search fills.
                identity = dict(payload)
            searched.append(payload)
            comp_payload = payload
        if _out_prior is not None:
            _out_prior[index] = (comp_payload, comp_verified)
        held += int(rows.nbytes)
        local_rows.append(rows)
        entries.append(entry)
        component_verified.append(comp_verified)
    remaining_sec()

    # Lift whole components while the dense rows fit the memory left; a
    # component that does not fit is left out and completeness is withheld.
    lifted, ranges, lifted_count = split.lift(local_rows, max(0, budget_bytes - held))
    for entry, rows, row_range in zip(entries, local_rows, ranges, strict=True):
        weights, counts = np.unique(_class_weights(rows, tb, hamming=False), return_counts=True)
        entry["row_range"] = row_range
        entry["weight_counts"] = {str(int(w)): int(c) for w, c in zip(weights, counts, strict=True)}
    truncated = lifted_count < len(local_rows) or any(entry.get("result_truncated") for entry in entries)
    claimed = not truncated and all(entry["completion_exact"] is True for entry in entries)

    identity_evidence_keys = _component_evidence(identity)
    payload = {
        key: value
        for key, value in identity.items()
        if key not in _COMPONENT_ROW_FIELDS and key not in identity_evidence_keys
    }
    payload.update(_summed_search_fields(searched))
    # The first search's pass record is one component's: the call's is the merged one, each component's its own.
    pair_scan = _merged_pair_scan([searched_payload.get("random_ge_pair_scan") for searched_payload in searched])
    if pair_scan is not None:
        payload["random_ge_pair_scan"] = pair_scan
    searched_stops = [entry.get("stop_reason") for entry in entries if entry.get("stop_reason") is not None]
    if searched_stops and all(reason == "exhaustive-rowspace" for reason in searched_stops):
        payload["low_weight_stop_reason"] = "exhaustive-rowspace"
    elif "low_weight_stop_reason" in payload and payload["low_weight_stop_reason"] == "exhaustive-rowspace":
        payload["low_weight_stop_reason"] = next(
            (str(reason) for reason in searched_stops if reason != "exhaustive-rowspace"),
            payload["low_weight_stop_reason"],
        )
    payload.update(
        status="ok",
        tb=tb,
        class_scope="direct-sum-component-local",
        completion_attempted=all(entry["completion_attempted"] is True for entry in entries),
        completion_exact=bool(claimed),
        completion_truncated=bool(truncated),
        desauto_invariant_rows_complete=bool(claimed),
        desauto_invariant_metric="hamming",
        desauto_invariant_rows_scope=DIRECT_SUM_COMPONENT_CLASSES_SCOPE,
        components=entries,
        direct_sum={
            **direct_sum_summary(plan, requested=True),
            "applied": True,
            "route": "component-feed",
            "reason": "lift byte budget" if lifted_count < len(local_rows) else None,
            "search_sec": time.perf_counter() - started,
            "tb": tb,
        },
    )
    if truncated:
        payload["result_truncated"] = True
    payload, _ = _report_low_weight_payload_rows(payload, lifted, tb=tb, tripled_rows=tb == 3)
    _report_component_span(payload)
    lifted.setflags(write=False)
    return RawLowWeightResult(
        payload=payload,
        rows=lifted,
        transport="direct-sum-components",
        rows_verified=rows_verified,
    )


CROSS_SUM_MAX_ROWS = 1 << 22
"""Most rows the whole code's classes may hold when a direct sum's low-weight search forms them from its components."""


def _weight_profile(weights: Sequence[int], ceiling: int) -> np.ndarray:
    """Counts of a component's words by weight up to `ceiling`, the zero word included."""
    profile = np.zeros(ceiling + 1, dtype=object)
    profile[0] = 1
    for weight in weights:
        if 0 < int(weight) <= ceiling:
            profile[int(weight)] += 1
    return profile


def _cross_sums(
    parts: Sequence[tuple[np.ndarray, np.ndarray]], *, ceiling: int, cols: int
) -> tuple[np.ndarray, np.ndarray]:
    """Every sum of one row of each part (zero allowed) of total weight at most `ceiling`, zero first.

    Each part is added in blocks of equal base weight, each base paired only with the part's rows light enough for
    it, so the work is the rows formed; each block checks the call deadline first.
    """
    sums = np.zeros((1, int(cols)), dtype=np.int8)
    sum_weights = np.zeros(1, dtype=np.int64)
    for part_rows, part_weights in parts:
        order = np.argsort(part_weights, kind="stable")
        part_rows, part_weights = part_rows[order], np.asarray(part_weights, dtype=np.int64)[order]
        pieces, piece_weights = [sums], [sum_weights]
        for base_weight in np.unique(sum_weights).tolist():
            take = int(np.searchsorted(part_weights, int(ceiling) - int(base_weight), side="right"))
            if not take:
                continue
            remaining_sec()  # a passed deadline stops the sums here
            bases = sums[sum_weights == base_weight]
            pieces.append((bases[:, None, :] ^ part_rows[None, :take, :]).reshape(-1, int(cols)))
            piece_weights.append(np.tile(part_weights[:take], len(bases)) + int(base_weight))
        sums, sum_weights = np.concatenate(pieces), np.concatenate(piece_weights)
    return sums, sum_weights


def whole_code_classes(plan: SearchPlan, split: DirectSumSplit) -> tuple[RawLowWeightResult | None, str | None]:
    """The whole code's classes up to its rank frontier, formed exactly from component searches.

    A codeword of a direct sum is a sum of one word of each component (zero
    allowed), and its weight is the sum of theirs, so the whole code's
    classes up to a weight `w*` are exactly the sums of component words of
    total weight at most `w*`. The rank frontier `w*` is the largest of the
    component frontiers. Each component is searched first for its own
    classes, then, when its frontier is below `w*`, again with its classes up
    to `w*` (while unchanged components reuse their first-pass rows). The
    sums are formed only when their count fits within the row cap
    (`CROSS_SUM_MAX_ROWS`) and the memory left; otherwise, or when a positive
    class count reaches past `w*`, it returns `None` and the reason, and the
    caller searches the whole code. A positive class count within the frontier
    keeps the classes up to it, as a whole-code search extends its count to the
    frontier.
    """
    tb = split.tb
    class_count = int(plan.low_weight.class_count)
    budget_bytes = int(plan.resources.memory_budget_bytes)
    if int(plan.low_weight.budget.get("max_vectors") or 0) > 0:
        # The cap bounds the whole code's rows, which the sums would pass: the whole code is searched under it.
        return None, "max_vectors caps the whole code's rows"
    prior_meta: dict[int, tuple[dict[str, object] | None, bool]] = {}
    first = decomposed_low_weight(plan, split, class_counts=[0] * len(split.parts), _out_prior=prior_meta)
    components = cast("list[dict[str, Any]]", first.payload["components"])
    rows = first.rows.dense() if isinstance(first.rows, PackedRows) else np.asarray(first.rows, dtype=np.int8)
    weights = _class_weights(rows, tb, hamming=False)
    frontiers = []
    for entry in components:
        start, stop = entry["row_range"]
        frontiers.append(int(weights[start:stop].max()) if stop > start else 0)
    for index, entry in enumerate(components):
        start, stop = entry["row_range"]
        if split.rank(index) and stop <= start:
            return None, "a component's rows did not fit the memory budget"
    ceiling = max(frontiers, default=0)
    rows_verified = first.rows_verified
    if any(0 < frontier < ceiling for frontier in frontiers):
        # Components whose own frontier is lighter: bound the requested class count by the
        # maximum number of distinct nonzero weights reachable up to `ceiling` (using the
        # component's observed minimum weight and even-weight parity when provable on tb=1)
        # and pass `weight_ceilings` so Stern never searches past `ceiling`.
        counts: list[int] = []
        ceilings: list[int] = []
        reuse: dict[int, tuple[Mapping[str, object], np.ndarray, Mapping[str, object] | None, bool]] = {}
        for idx, (entry, frontier) in enumerate(zip(components, frontiers, strict=True)):
            start, stop = entry["row_range"]
            if 0 < frontier < ceiling:
                step = 1
                if tb == 1:
                    basis_i = split.basis(idx)
                    if basis_i.size > 0 and bool(np.all((basis_i.sum(axis=1, dtype=np.int64) & 1) == 0)):
                        step = 2
                # Only trust the observed minimum weight when the first pass certified it complete;
                # an uncertified sampler may still discover lighter classes on the second pass.
                if entry.get("completion_exact") is True and stop > start:
                    pos_w = weights[start:stop]
                    pos_w = pos_w[pos_w > 0]
                    min_w = int(pos_w.min()) if pos_w.size else step
                else:
                    min_w = step
                max_classes_to_ceiling = max(1, 1 + max(0, ceiling - min_w) // step)
                counts.append(max_classes_to_ceiling)
                ceilings.append(ceiling)
            else:
                counts.append(0)
                ceilings.append(0)
                if split.rank(idx):
                    prior_payload, prior_verified = prior_meta.get(idx, (None, True))
                    reuse[idx] = (entry, split.restrict(rows[start:stop], idx), prior_payload, prior_verified)
        second = decomposed_low_weight(plan, split, class_counts=counts, weight_ceilings=ceilings, _reuse=reuse)
        components = cast("list[dict[str, Any]]", second.payload["components"])
        rows = second.rows.dense() if isinstance(second.rows, PackedRows) else np.asarray(second.rows, dtype=np.int8)
        weights = _class_weights(rows, tb, hamming=False)
        rows_verified = second.rows_verified
        first = second
    if first.payload.get("completion_truncated") is True:
        return None, "a component's search was truncated"
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    total = np.zeros(ceiling + 1, dtype=object)
    total[0] = 1
    for entry in components:
        start, stop = entry["row_range"]
        keep = np.flatnonzero(weights[start:stop] <= ceiling) + start
        parts.append((rows[keep], weights[keep]))
        profile = _weight_profile(weights[keep].tolist(), ceiling)
        total = np.convolve(total, profile)[: ceiling + 1]
    count = int(sum(total[1:]))
    row_bytes = int(rows.shape[1])
    # Forming them holds the sums so far beside the new ones, and the sort a copy: twice the rows at most.
    if count > CROSS_SUM_MAX_ROWS or 2 * (count + 1) * row_bytes > budget_bytes:
        return None, f"the whole code's classes up to weight {ceiling} hold {count} rows, past the row cap or memory"
    sums, sum_weights = _cross_sums(parts, ceiling=ceiling, cols=row_bytes)
    whole = sums[1:]
    whole_weights = sum_weights[1:]
    # A positive class count is extended to the rank frontier, as a whole-code search extends it: within the
    # frontier the classes are the same; past it they would need classes heavier than the components were searched for.
    if class_count > len(np.unique(whole_weights)):
        return None, f"low_weight_class_count={class_count} reaches past the rank frontier (weight {ceiling})"
    # By weight, then by the row's bits from the first column on; big-endian packed bytes compare in that order, so
    # one key replaces a key per column.
    packed = np.ascontiguousarray(np.packbits(np.ascontiguousarray(whole).view(np.uint8), axis=1))
    order = np.lexsort((packed.view(np.dtype((np.void, max(1, int(packed.shape[1]))))).ravel(), whole_weights))
    del packed
    whole = np.ascontiguousarray(whole[order])
    payload = dict(first.payload)
    # The rows are the whole code's classes, not component-local ones: the finalizer proves them as it proves any
    # search's classes, against the whole code.
    payload.update(
        class_scope="whole-code",
        desauto_invariant_rows_scope="completed-retained-weight-classes",
    )
    payload["direct_sum"] = {**cast("dict[str, Any]", payload["direct_sum"]), "route": "component-sums"}
    from .low_weight_feed import _report_low_weight_payload_rows

    payload, _ = _report_low_weight_payload_rows(payload, whole, tb=tb, tripled_rows=tb == 3)
    from ..low_weight.finalization import low_weight_objective

    payload["objective"] = low_weight_objective(class_count)
    payload["retained_weight_classes"] = sorted({int(weight) for weight in whole_weights[order].tolist()})
    if np.any(weights > ceiling):
        _report_component_span(payload, ceiling=ceiling)
    whole.setflags(write=False)
    return (
        RawLowWeightResult(payload=payload, rows=whole, transport="direct-sum-components", rows_verified=rows_verified),
        None,
    )


def _verify_component(
    local: np.ndarray,
    weights: np.ndarray,
    *,
    rank: int,
    class_count: int,
    rank_limit: int,
    spectrum: Callable[[], Mapping[int, int]],
) -> tuple[bool, str | None]:
    """Check one component's rows are its canonical classes, each complete."""

    observed_weights, observed_counts = np.unique(weights, return_counts=True)
    if not rank:
        return (not len(local), None if not len(local) else "rows on a zero component")
    if rank > rank_limit:
        return False, f"component rank {rank} exceeds the exact-proof limit {rank_limit}"
    if not observed_weights.size:
        return False, "no retained class"
    counts = spectrum()
    nonzero = sorted(weight for weight in counts if weight > 0)
    top = int(observed_weights[-1])
    expected = [weight for weight in nonzero if weight <= top]
    if [int(weight) for weight in observed_weights] != expected or any(
        int(counts[int(weight)]) != int(count) for weight, count in zip(observed_weights, observed_counts, strict=True)
    ):
        return False, "retained rows are not the complete lightest classes"
    if class_count > 0:
        if len(expected) != min(class_count, len(nonzero)):
            return False, f"retained {len(expected)} classes; the canonical selection keeps {class_count}"
    elif gf2_rank(local) < rank or (len(expected) > 1 and gf2_rank(local[weights < top]) >= rank):
        return False, "retained classes are not the shortest spanning prefix"
    return True, None


def _component_certificates(components: object) -> dict[int, tuple[str, Mapping[str, object]]]:
    """Each component's BZ or CSS-side BZ certificate from its search, by component index (a reused one's source)."""
    from ..low_weight.bz_low_weight import BZ_TRANSPORT
    from .css_bz import CSS_BZ_TRANSPORT

    entries = [entry for entry in components if isinstance(entry, Mapping)] if isinstance(components, list) else []
    by_index = {int(entry.get("index", -1)): entry for entry in entries}
    out: dict[int, tuple[str, Mapping[str, object]]] = {}
    for index, entry in by_index.items():
        source = entry.get("reused_from")
        evidence = (by_index.get(int(source), {}) if source is not None else entry).get("evidence")
        if not isinstance(evidence, Mapping) or entry.get("stop_reason") != "certified":
            continue
        transport = evidence.get("low_weight_result_transport")
        if transport == BZ_TRANSPORT and isinstance(evidence.get("bz_certificate"), Mapping):
            out[index] = ("bz", cast("Mapping[str, object]", evidence["bz_certificate"]))
        elif transport == CSS_BZ_TRANSPORT and isinstance(evidence.get("css_bz_certificate"), Mapping):
            out[index] = ("css-bz", cast("Mapping[str, object]", evidence["css_bz_certificate"]))
    return out


def _verify_certified_component(
    local: np.ndarray,
    weights: np.ndarray,
    *,
    basis: np.ndarray,
    tb: int,
    class_count: int,
    certificate: tuple[str, Mapping[str, object]],
    max_bytes: int,
) -> tuple[bool, str | None]:
    """Check one component's rows against the BZ certificate of its own search, as the whole-code proof checks one.

    The certificate is checked again on the component's basis: its bound covers
    the rows, and its class sizes (up to the heaviest class kept) and every
    codeword it can name below that class are present, so the rows are complete
    classes. The canonical selection is then checked on the ranks alone.
    """
    from ..low_weight.bz_low_weight import verify_bz_certificate
    from .css_bz import verify_css_bz_certificate

    rank = int(basis.shape[0])
    if not local.shape[0]:
        return False, "no retained class"
    reduced = np.asarray(gf2_rref_basis(basis)[0], dtype=np.int8)
    kind, claim = certificate
    top = int(weights.max())
    if kind == "bz":
        counts = claim.get("class_counts")
        kept = dict(claim)
        ncols = claim.get("ncols")
        lifted_tb2 = tb == 2 and (
            claim.get("representation") == "tripled"
            or (isinstance(ncols, int) and ncols == 3 * (reduced.shape[1] // 2))
            or any(
                int(col) >= reduced.shape[1]
                for iset in cast("Sequence[Sequence[int]]", claim.get("information_sets") or ())
                for col in iset
            )
        )
        if lifted_tb2:
            from ..low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

            lifted_cols = 3 * (int(local.shape[1]) // 2)
            est_lift_bytes = (int(local.shape[0]) + int(reduced.shape[0])) * lifted_cols
            if max_bytes > 0 and est_lift_bytes > max_bytes:
                return False, "lifted tb=2 verification exceeds memory budget"
            lifted_local = np.ascontiguousarray(lift_symplectic_rows_to_tripled(local), dtype=np.int8)
            verify_basis = np.asarray(gf2_rref_basis(lift_symplectic_rows_to_tripled(reduced))[0], dtype=np.int8)
            verify_packed = PackedRows.from_dense(lifted_local)
            verify_weights = lifted_local.sum(axis=1, dtype=np.int64)
            top_check = int(verify_weights.max())
        else:
            verify_basis = reduced
            verify_packed = PackedRows.from_dense(np.ascontiguousarray(local, dtype=np.int8))
            verify_weights = np.asarray(weights, dtype=np.int64)
            top_check = top
        if isinstance(counts, Mapping):
            kept["class_counts"] = {str(w): int(c) for w, c in counts.items() if 0 < int(w) <= top_check}
        ok, reason = verify_bz_certificate(verify_basis, kept, verify_packed, verify_weights)
    elif tb == 3:
        packed = PackedRows.from_dense(np.ascontiguousarray(local, dtype=np.int8))
        ok, reason = verify_css_bz_certificate(reduced, claim, packed, max_bytes=max_bytes)
    else:
        return False, "a CSS-side BZ certificate is checked on a tripled component"
    if not ok:
        return False, f"its BZ certificate does not hold: {reason}"
    observed = np.unique(weights)
    if class_count > 0:
        certified_weight = claim.get("certified_weight")
        full_code_exhausted = (rank <= 62 and int(local.shape[0]) == (1 << rank) - 1) or (
            kind == "bz" and isinstance(certified_weight, int) and certified_weight >= int(verify_basis.shape[1])
        )
        # Without the component's full histogram a short selection cannot tell a code of fewer classes from a cut one.
        if len(observed) != class_count and not (len(observed) < class_count and full_code_exhausted):
            return False, f"retained {len(observed)} classes; the canonical selection keeps {class_count}"
    elif gf2_rank(local) < rank or (len(observed) > 1 and gf2_rank(local[weights < top]) >= rank):
        return False, "retained classes are not the shortest spanning prefix"
    return True, None


def verify_component_classes(
    plan: SearchPlan,
    rows: PackedRows,
    hamming: np.ndarray,
    block: np.ndarray,
    components: object = None,
) -> tuple[bool, str | None, dict[str, object]]:
    """Prove a feed is the union of each component's canonical, complete Hamming classes.

    Every nonzero row must lie inside one component; each component's rows
    must be exactly its lightest classes (complete, compared with the
    component's exact weight histogram, or, above the enumeration rank, proved
    by the BZ certificate its own search returned, checked again here)
    selected by the canonical rule. The union of such class sets over the
    unique finest split is invariant under every automorphism of the code. A
    generation plan at `tb=2` (or wider) retains block-support classes: they
    are proven in that metric and do not form the Hamming-class scope.
    `components` is the feed's per-component record (`payload["components"]`).
    """

    if not getattr(plan.call, "decompose", False) or plan.vectors is not None:
        return False, "the direct-sum class scope requires decompose=True without supplied rows", {}
    split, reason = plan_split(plan)
    if split is None:
        return False, str(reason), {}
    count = len(split.parts)
    nonzero = np.flatnonzero(hamming > 0)
    dense = rows[nonzero].dense() if nonzero.size else np.zeros((0, split.tb * split.n), dtype=np.int8)
    row_owner = split.row_components(dense)
    if row_owner is None:
        return False, "a feed row has support on more than one component", {}
    from .search_options import resolve_block_constraint

    exact_effective = None if plan.exact_backend is None else plan.exact_backend.effective
    block_metric = split.tb not in (1, 3) and (
        not isinstance(plan.call, FindAutomorphismsConfig)
        or bool(resolve_block_constraint(plan.call.add_b, tb=split.tb, backend=exact_effective))
    )
    weights = (block if block_metric else hamming)[nonzero]
    histogram_key = "block_weight_counts" if block_metric else "weight_counts"
    rank_limit = max(EXHAUSTIVE_MAX_RANK, int(plan.low_weight.budget["max_exhaustive_rows"]))
    max_bytes = int(plan.resources.memory_budget_bytes)
    spectra: dict[bytes, Mapping[int, int]] = {}
    # For tb=2, lifted tripled BZ certificates are in Pauli/block weight, valid only when block_metric is True.
    certificates = {} if block_metric != (split.tb == 2) else _component_certificates(components)
    verdicts: list[dict[str, object]] = []
    for index in range(count):
        mine = np.flatnonzero(row_owner == index)
        key = split.keys[index]

        def spectrum(index: int = index, key: bytes = key) -> Mapping[int, int]:
            if key not in spectra:
                exact = stream_binary_codeword_weight_histograms(
                    split.basis(index),
                    tb=split.tb if block_metric else 1,
                    max_bytes=max_bytes,
                    max_states=1 << split.rank(index),
                )
                spectra[key] = {int(w): int(c) for w, c in dict(exact[histogram_key]).items()}
            return spectra[key]

        certified = split.rank(index) > rank_limit and index in certificates
        try:
            if certified:
                verified, reason = _verify_certified_component(
                    split.restrict(dense[mine], index),
                    weights[mine],
                    basis=split.basis(index),
                    tb=int(split.tb),
                    class_count=int(plan.low_weight.class_count),
                    certificate=certificates[index],
                    max_bytes=max_bytes,
                )
            else:
                verified, reason = _verify_component(
                    split.restrict(dense[mine], index),
                    weights[mine],
                    rank=split.rank(index),
                    class_count=int(plan.low_weight.class_count),
                    rank_limit=rank_limit,
                    spectrum=spectrum,
                )
        except (MemoryError, ValueError) as exc:
            verified, reason = False, f"component histogram was not admitted: {exc}"
        top = int(weights[mine].max()) if mine.size else 0
        if certified:
            # Complete classes below the certified bound: the lightest one held is the component's minimum weight.
            minimum = int(weights[mine].min()) if verified and mine.size else None
        else:
            minimum = min((w for w in spectra.get(key, {}) if w > 0), default=None) if verified else None
        verdicts.append(
            {
                "index": index,
                "classes_verified": verified,
                "reason": reason,
                "heaviest": top,
                "minimum": minimum,
                **({"proof": f"component-{certificates[index][0]}-certificate"} if certified else {}),
            }
        )
    failed = next((verdict for verdict in verdicts if verdict["classes_verified"] is not True), None)
    divisor = 2 if split.tb == 3 and not block_metric else 1
    minimums = [int(v["minimum"]) for v in verdicts if v["minimum"] is not None]
    limit = None
    if failed is None and minimums:
        heaviest = [int(v["heaviest"]) for index, v in enumerate(verdicts) if split.rank(index)]
        limit = min(2 * min(minimums) - 1, min(heaviest)) // divisor
    evidence = {
        "verdicts": verdicts,
        "minimum_weight_exact": failed is None,
        "global_complete_weight_limit": limit,
    }
    if failed is not None:
        return False, f"component {failed['index']}: {failed['reason']}", evidence
    if block_metric:
        return False, "block-support classes are proven per component but are not Hamming classes", evidence
    return True, None, evidence


def publish_component_proof(payload: dict[str, object], evidence: Mapping[str, object]) -> None:
    """Record the per-component class proof on a decomposed low-weight payload."""
    verdicts = {int(v["index"]): v for v in evidence.get("verdicts", []) or []}  # type: ignore[union-attr]
    components = payload.get("components")
    if isinstance(components, list):
        updated = []
        for entry in components:
            item = dict(entry)
            verdict = verdicts.get(int(item.get("index", -1)))
            if verdict is not None:
                item["classes_verified"] = verdict["classes_verified"]
                if verdict["reason"]:
                    item["classes_verified_reason"] = verdict["reason"]
                if verdict.get("proof"):
                    item["classes_proof"] = verdict["proof"]
            updated.append(item)
        payload["components"] = updated
    payload["minimum_weight_exact"] = bool(evidence.get("minimum_weight_exact", False))
    payload["global_complete_weight_limit"] = evidence.get("global_complete_weight_limit")


def annotate_isomorphism_classes(
    payload: dict[str, object], components: object, generators: Sequence[object] | None = None
) -> None:
    """Group components into orbits under the returned generators (`payload["generators"]` by default).

    When the certificate proves the full code group these orbits are the
    isomorphism classes of the components; otherwise they are the classes
    under the subgroup found.
    """
    block = payload.get("direct_sum")
    if not isinstance(block, dict) or block.get("applied") is not True or not isinstance(components, list):
        return
    owner_size = max((max(entry["columns"]) for entry in components if entry["columns"]), default=-1) + 1
    owner = _column_owner([entry["columns"] for entry in components], owner_size)
    parent = list(range(len(components)))

    def root(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    first = np.asarray([entry["columns"][0] for entry in components], dtype=np.int64)
    images = payload.get("generators") if generators is None else generators
    for generator in images or []:  # type: ignore[union-attr]
        image = np.asarray(generator, dtype=np.int64)
        if image.size != owner_size:
            continue
        for index, target in enumerate(owner[image[first]].tolist()):
            a, b = root(index), root(int(target))
            if a != b:
                parent[max(a, b)] = min(a, b)
    orbits: dict[int, list[int]] = {}
    for index in range(len(components)):
        orbits.setdefault(root(index), []).append(index)
    block["isomorphism_classes"] = [
        {
            "members": members,
            "multiplicity": len(members),
            "positions": len(components[members[0]]["qubits_or_coordinates"]),
            "rank": int(components[members[0]]["rank"]),
        }
        for members in sorted(orbits.values())
    ]
    # The facade replaces this with its certificate (generator validation included).
    block["isomorphism_classes_certified"] = (
        payload.get("complete_code_automorphism_result") is True and payload.get("generators_truncated") is not True
    )


# `method` of a result assembled by `component_groups`.
COMPONENT_GROUPS_METHOD = "direct-sum-component-groups"

ComponentRun = Callable[[np.ndarray, bool, float], Mapping[str, Any]]
"""Run one lane on a local code: `(local basis, decompose, low-weight seconds)` to its engine payload."""


@dataclass(frozen=True, slots=True)
class _LocalGroup:
    """One local code's group: image generators on its local columns and its certificate."""

    generators: tuple[np.ndarray, ...]
    order: int | None
    order_exact: bool
    certified: bool
    reason: str | None
    seconds: float
    effective_threads: int
    status: str = "ok"
    truncated: bool = False
    stop_reason: str | None = None
    pair_scan: Mapping[str, Any] | None = None
    # Where the run's sampler ran, on the local code or its dual (`sampler_side`); `None` when it had no choice.
    sampler_side: Mapping[str, Any] | None = None
    # The run's low-weight stage time (`time_heuristic_sec`); `None` when the run reports none.
    low_weight_seconds: float | None = None
    # Whether the run searched for codewords (`low_weight_used`); a defining-row or enumerated group did not.
    searched: bool = False


def _local_group(payload: Mapping[str, Any], degree: int, seconds: float) -> _LocalGroup:
    from .result_normalization import _normalize_automorphisms

    block = _normalize_automorphisms(dict(payload))
    certificate = block["certificate"]
    generators = tuple(np.asarray(generator, dtype=np.int64) for generator in block["generators"] or [])
    if any(generator.shape != (degree,) for generator in generators):
        raise RuntimeError("a component run returned generators of the wrong degree")
    return _LocalGroup(
        generators=generators,
        order=block["order_int"],
        order_exact=certificate["returned_generator_order_exact"] is True,
        certified=certificate["full_code_automorphism_certified"] is True,
        reason=certificate["reason_not_complete"],
        seconds=seconds,
        effective_threads=int(payload.get("effective_threads") or 0),
        status=str(payload.get("status", "ok")),
        truncated=certificate["generators_truncated"] is True,
        # Desauto routes report the search's stop at the top level, graph routes under `low_weight`.
        stop_reason=payload.get("low_weight_stop_reason")
        or (payload.get("low_weight") or {}).get("low_weight_stop_reason"),
        pair_scan=_pair_scan_record(payload),
        sampler_side=payload.get("sampler_side") if isinstance(payload.get("sampler_side"), Mapping) else None,
        low_weight_seconds=(
            float(payload["time_heuristic_sec"]) if isinstance(payload.get("time_heuristic_sec"), float) else None
        ),
        searched=payload.get("low_weight_used") is True
        or (payload.get("low_weight") or {}).get("low_weight_used") is True,
    )


def _pair_scan_record(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """A run's random-GE pair-pass record: at the top on Desauto routes, under `low_weight` on graph routes."""
    for source in (payload, payload.get("low_weight") or {}):
        record = source.get("random_ge_pair_scan")
        if isinstance(record, Mapping):
            return dict(record)
    return None


# A component whose block-preserving column permutations number at most this
# many is solved by testing each of them directly.
_ENUMERATION_LIMIT = 72


def _enumerable(tb: int, size: int, blocks: bool, axes: bool = True) -> bool:
    """Whether a component of `size` blocks is settled by testing every block-preserving permutation."""
    return blocks and (math.factorial(tb) if axes else 1) ** size * math.factorial(size) <= _ENUMERATION_LIMIT


def _block_permutations(tb: int, size: int, axes: bool = True) -> np.ndarray:
    """Every permutation of `tb*size` local columns (`q + b*size`) mapping blocks onto blocks.

    Without `axes` every block keeps its positions in order: the permutations `p ⊕ ... ⊕ p`.
    """
    inners = itertools.permutations(range(tb)) if axes else iter([tuple(range(tb))])
    inner_choices = list(inners)
    return np.asarray(
        [
            [order[q] + inner[q][b] * size for b in range(tb) for q in range(size)]
            for order in itertools.permutations(range(size))
            for inner in itertools.product(inner_choices, repeat=size)
        ],
        dtype=np.int64,
    )


def _generating_subset(members: np.ndarray) -> list[np.ndarray]:
    """A generating set of a small permutation group given by all its elements."""
    generators: list[np.ndarray] = []
    reached = {tuple(range(members.shape[1]))}
    for member in members:
        if tuple(member) in reached:
            continue
        generators.append(member)
        frontier = [np.arange(members.shape[1])]
        reached = {tuple(frontier[0])}
        while frontier:
            element = frontier.pop()
            for generator in generators:
                image = generator[element]
                if tuple(image) not in reached:
                    reached.add(tuple(image))
                    frontier.append(image)
    return generators


def _enumerated_group(local: np.ndarray, tb: int, axes: bool = True) -> _LocalGroup:
    """The exact group of a small local code: every block-preserving permutation that keeps its rowspace."""
    from .certification import _permutations_preserving_binary_rowspace

    tick = time.perf_counter()
    candidates = _block_permutations(tb, local.shape[1] // tb, axes)
    pivots = np.argmax(local != 0, axis=1)
    members = candidates[_permutations_preserving_binary_rowspace(local, pivots, list(candidates))]
    generators = _generating_subset(members)
    return _LocalGroup(
        tuple(generators),
        len(members),
        True,
        True,
        None,
        time.perf_counter() - tick,
        0,
        stop_reason="exhaustive-rowspace",
    )


def _enumerated_isomorphism(source: np.ndarray, target: np.ndarray, tb: int, axes: bool = True) -> np.ndarray | None:
    """A block-preserving column map sending one small local code onto another, or `None`."""
    goal = target.tobytes()
    mapped = np.zeros_like(source)
    for candidate in _block_permutations(tb, source.shape[1] // tb, axes):
        mapped[:, candidate] = source
        if gf2_rref_basis(mapped)[0].astype(np.int8).tobytes() == goal:
            return candidate
    return None


def _joint_code(split: DirectSumSplit, members: Sequence[int]) -> tuple[np.ndarray, list[np.ndarray]]:
    """The direct sum of `members` as one block-major code, and each member's columns in it."""
    tb = split.tb
    sizes = [len(split.parts[index]) for index in members]
    width = sum(sizes)
    offsets = np.cumsum([0, *sizes])
    blocks = width * np.arange(tb, dtype=np.int64)[:, None]
    joint_columns = [
        (np.arange(offsets[slot], offsets[slot + 1], dtype=np.int64)[None, :] + blocks).ravel()
        for slot in range(len(members))
    ]
    matrix = np.zeros((sum(split.rank(index) for index in members), tb * width), dtype=np.int8)
    row = 0
    for slot, index in enumerate(members):
        local = split.basis(index)
        matrix[row : row + local.shape[0], joint_columns[slot]] = local
        row += local.shape[0]
    return matrix, joint_columns


def _joint_isomorphisms(
    joint: _LocalGroup, joint_columns: Sequence[np.ndarray]
) -> tuple[list[list[int]], dict[int, np.ndarray]]:
    """Orbits of the joint group on its members, and for each member a map from its orbit's first member.

    The map of member `j` sends local column `x` of the first member to the
    local column of `j` that a group element moving the first member onto
    `j` sends it to: an isomorphism of the two local codes.
    """
    owner = _column_owner(joint_columns, int(sum(columns.size for columns in joint_columns)))
    local_index = np.empty(owner.size, dtype=np.int64)
    for columns in joint_columns:
        local_index[columns] = np.arange(columns.size)
    first = [int(columns[0]) for columns in joint_columns]
    reached: dict[int, np.ndarray] = {}
    orbits: list[list[int]] = []
    for start in range(len(joint_columns)):
        if start in reached:
            continue
        identity = np.arange(owner.size, dtype=np.int64)
        transports = {start: identity}
        frontier = [start]
        while frontier:
            member = frontier.pop()
            for generator in joint.generators:
                image = generator[transports[member]]
                target = int(owner[image[first[start]]])
                if target not in transports:
                    transports[target] = image
                    frontier.append(target)
        orbit = sorted(transports)
        orbits.append(orbit)
        for member in orbit:
            reached[member] = local_index[transports[member][joint_columns[start]]]
    return orbits, reached


def component_groups(
    split: DirectSumSplit,
    run: ComponentRun,
    *,
    low_weight_timeout_sec: float,
    blocks: bool,
    summary: Mapping[str, object],
    trigger: str | None,
    axes: bool = True,
) -> tuple[dict[str, object], bool] | None:
    """Assemble a direct product of component wreath products.

    Equal canonical keys identify copies; one joint run compares the distinct
    local codes sharing size and rank. Each class's first representative runs
    once. Tiny components use the guide's exhaustive permutation cutoff.
    Local generators, a transposition and an m-cycle of isomorphic copies
    generate each Aut(R) wr S_m factor, of order |Aut(R)|**m * m!. Without
    `axes` the enumerated groups and isomorphisms keep every block's positions
    in order (`p ⊕ p` on [X|Z] columns); the runs carry their own constraint.

    Returns:
        (payload, certified), extending summary with class details and trigger;
        certified requires every local group and joint run. None means the code
        is one size/rank signature of pairwise different local codes, so the
        caller performs the joint run whole. Joint component classes need not
        be complete global Hamming classes; their verified scope is
        complete_direct_sum_component_classes. Complete assembled local groups
        use complete_direct_sum_component_groups.
    """
    started = time.perf_counter()
    tb = split.tb
    classes = split.key_classes()
    by_signature: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for slot, members in enumerate(classes):
        by_signature.setdefault(split.signature(members[0]), []).append(slot)

    def enumerable(slot: int) -> bool:
        # Enumeration tests rowspaces; a row-set split enumerates only components without rows.
        if split.row_set and split.rank(classes[slot][0]):
            return False
        return _enumerable(tb, len(split.parts[classes[slot][0]]), blocks or tb == 1, axes)

    if (
        len(classes) >= 2
        and len(by_signature) == 1
        and all(len(members) == 1 for members in classes)
        and not enumerable(0)
    ):
        return None
    total_sec = low_weight_share(float(low_weight_timeout_sec))
    lw_started = time.monotonic()
    pending = sum(len(slots) > 1 and not enumerable(slots[0]) for slots in by_signature.values()) + sum(
        not enumerable(slot) for slot in range(len(classes))
    )

    def share() -> float:
        if total_sec <= 0.0:
            return 0.0
        return max((total_sec - (time.monotonic() - lw_started)) / max(1, pending), 1e-9)

    certified = True
    locals_run: list[_LocalGroup] = []
    stops: list[str | None] = []  # the enumerated components' stops; the searched ones are in locals_run
    joint_reports: list[dict[str, object]] = []
    # Each isomorphism class: (key-class slots, map from the first slot's local columns to each slot's).
    iso_classes: list[tuple[list[int], dict[int, np.ndarray]]] = []
    for slots in by_signature.values():
        identity = np.arange(tb * len(split.parts[classes[slots[0]][0]]))
        if len(slots) == 1:
            iso_classes.append((slots, {slots[0]: identity}))
            continue
        if enumerable(slots[0]):
            settled: list[tuple[list[int], dict[int, np.ndarray]]] = []
            for slot in slots:
                local_basis = split.basis(classes[slot][0])
                for class_slots, maps in settled:
                    found = _enumerated_isomorphism(split.basis(classes[class_slots[0]][0]), local_basis, tb, axes)
                    if found is not None:
                        class_slots.append(slot)
                        maps[slot] = found
                        break
                else:
                    settled.append(([slot], {slot: identity}))
            iso_classes.extend(settled)
            continue
        members = [classes[slot][0] for slot in slots]
        matrix, joint_columns = _joint_code(split, members)
        tick = time.perf_counter()
        joint = _local_group(run(matrix, True, share()), int(matrix.shape[1]), time.perf_counter() - tick)
        locals_run.append(joint)
        pending -= 1
        certified = certified and joint.certified
        orbits, maps = _joint_isomorphisms(joint, joint_columns)
        pending -= len(slots) - len(orbits)
        joint_reports.append(
            {
                "members": members,
                "certified": joint.certified,
                "isomorphism_classes": [[members[j] for j in orbit] for orbit in orbits],
                "search_seconds": joint.seconds,
                "random_ge_pair_scan": joint.pair_scan,
            }
        )
        iso_classes.extend(([slots[j] for j in orbit], {slots[j]: maps[j] for j in orbit}) for orbit in orbits)
    iso_classes.sort(key=lambda item: classes[item[0][0]][0])

    cols = tb * split.n
    generators: list[np.ndarray] = []
    order: int | None = 1
    order_exact = True
    reports: list[dict[str, object]] = []
    for slots, maps in iso_classes:
        representative = classes[slots[0]][0]
        degree = tb * len(split.parts[representative])
        if enumerable(slots[0]):
            local = _enumerated_group(split.basis(representative), tb, axes)
            stops.append(local.stop_reason)
        else:
            tick = time.perf_counter()
            local = _local_group(run(split.basis(representative), False, share()), degree, time.perf_counter() - tick)
            locals_run.append(local)
            pending -= 1
        certified = certified and local.certified
        order_exact = order_exact and local.order_exact
        members = [index for slot in slots for index in classes[slot]]
        images = [split.columns[index][maps[slot]] for slot in slots for index in classes[slot]]
        anchor = images[0]
        for generator in local.generators:
            if np.array_equal(generator, np.arange(generator.size)):
                continue
            perm = np.arange(cols, dtype=np.int64)
            perm[anchor] = anchor[generator]
            generators.append(perm)
        count = len(members)
        if count >= 2:
            perm = np.arange(cols, dtype=np.int64)
            perm[images[0]], perm[images[1]] = images[1], images[0]
            generators.append(perm)
        if count >= 3:
            perm = np.arange(cols, dtype=np.int64)
            for position, image in enumerate(images):
                perm[image] = images[(position + 1) % count]
            generators.append(perm)
        if order is not None and local.order is not None:
            order *= local.order**count * math.factorial(count)
        else:
            order = None
        reports.append(
            {
                "members": members,
                "multiplicity": count,
                "positions": len(split.parts[representative]),
                ("rows" if split.row_set else "rank"): split.rank(representative),
                "order": None if local.order is None else str(local.order),
                "certified": local.certified,
                "reason_not_complete": local.reason,
                "search_seconds": local.seconds,
                "low_weight_stop_reason": local.stop_reason,
                "random_ge_pair_scan": local.pair_scan,
                **({} if local.sampler_side is None else {"sampler_side": dict(local.sampler_side)}),
            }
        )
    certified = bool(certified and order is not None)
    threads = max([local.effective_threads for local in locals_run], default=0)
    # The component runs' pass records merged, as their stops are (each run's own is in its report).
    pair_scan = _merged_pair_scan([local.pair_scan for local in locals_run])
    truncated = any(local.truncated for local in locals_run)
    payload: dict[str, object] = {
        "status": next((local.status for local in locals_run if local.status != "ok"), "ok"),
        "method": COMPONENT_GROUPS_METHOD,
        "order": None if order is None else str(order),
        "generators": [generator.tolist() for generator in generators],
        "generator_count": len(generators),
        "generators_truncated": truncated,
        "generator_capture_complete": not truncated,
        "exact_backend": True,
        "returned_generator_order_exact": bool(order_exact and order is not None),
        "tb": tb,
        # Whether any component searched for codewords: the seed join reads it, as on a whole-code search.
        "low_weight_used": any(local.searched for local in locals_run),
        # The largest worker count any component search used; zero when none ran.
        "effective_threads": threads,
        **({} if threads else {"low_weight_batches_done": 0, "low_weight_trials_done": 0}),
        # The components' stops, merged in the order a whole search's report keeps them.
        **_summed_search_fields(
            [{"low_weight_stop_reason": stop} for stop in [*stops, *(local.stop_reason for local in locals_run)]]
        ),
        **({} if pair_scan is None else {"random_ge_pair_scan": pair_scan}),
        "direct_sum": {
            **summary,
            "applied": True,
            "route": "component-groups",
            "reason": trigger,
            "tb": tb,
            "search_sec": time.perf_counter() - started,
            # The component runs' low-weight stages; `None` when a run reports none (`search_sec` holds the exact
            # stages too).
            "low_weight_sec": (
                None
                if any(local.low_weight_seconds is None for local in locals_run)
                else sum(cast(float, local.low_weight_seconds) for local in locals_run)
            ),
            "isomorphism_classes": reports,
            "isomorphism_classes_certified": certified,
            "joint_runs": joint_reports,
        },
    }
    return payload, certified


__all__ = [
    "COMPONENT_GROUPS_METHOD",
    "DIRECT_SUM_COMPONENT_CLASSES_SCOPE",
    "DIRECT_SUM_COMPONENT_GROUPS_SCOPE",
    "DirectSumSplit",
    "code_components",
]
