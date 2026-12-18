"""Exact weight distributions and the weight-enumerator count certificate.

A binary code of dimension `k` has `2^k` codewords; the native core walks them
in Gray-code order and counts their weights exactly
(`src/cpp/core/low_weight/weight_count.hpp`). When the dual is the smaller
side, the dual is walked instead and the MacWilliams identity recovers the
code's distribution:

    A_w = 2^-(n-k) * sum_j B_j K_w(j),   K_w(j) = sum_s (-1)^s C(j, s) C(n - j, w - s),

where `B_j` counts the dual words of weight `j` and `K_w` is the binary
Krawtchouk polynomial. For a stabilizer group `S` written as `[X|Z]` rows the
Pauli weight (qubits where X or Z acts) obeys the quaternary identity between
`S` and its symplectic dual `S'`:

    A_w(S) = |S'|^-1 * sum_j B_j(S') K4_w(j),   K4_w(j) = sum_s (-1)^s 3^(w - s) C(j, s) C(n - j, w - s).

A stabilizer group lies in its symplectic dual, so it is never the larger
side; the transform applies to additive codes that are not self-orthogonal.
Every transform is exact integer arithmetic and is checked: each `A_w` must be
a non-negative integer, `A_0 = 1`, and the `A_w` must sum to `2^k`.

The certificate: retained rows are distinct verified codewords, so a weight
class holding `A_w` of them holds every codeword of weight `w`. Complete
classes are invariant under every code automorphism, and when their union
spans the code its stabilizer preserves the code, so the stabilizer of
complete spanning classes is the code's automorphism group. Distributions a
public call computes are kept in its cache, keyed by the canonical reduced
basis, so the call's invariant finalizer reads them instead of walking the
code again.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from .._linalg.gf2_rref import gf2_rref_basis
from .._linalg.packing import PackedRows, pack_rows
from ..bindings._runtime import BZ_NATIVE_NOT_BUILT, call_native_extension, load_native
from ..matrix_io import _is_scipy_sparse, _validate_binary_matrix_input

WEIGHT_COUNT_PROOF = "weight-enumerator-count"
"""Finalizer label of classes proved complete by an exact weight distribution."""

COUNT_LW_MODE = "count"
"""Public `low_weight_method` value of the count-certified search."""

COUNT_TRANSPORT = "count-generation-then-backend"
"""Transport of the rows a count-certified search produced in process."""

COUNT_MAX_DIMENSION = 48
"""Largest dimension of the walked side (the code or its dual) a count accepts."""


@dataclass(frozen=True)
class WeightDistribution:
    """The exact weight distribution of one code.

    `counts[w]` is the number of codewords of weight `w` (the zero word
    included) under `metric`: `"hamming"` over `length` columns, or
    `"pauli"` over `length` qubits. `walked` names the side the walk visited
    (`"code"` or `"dual"`, transformed by MacWilliams).
    """

    metric: str
    length: int
    dimension: int
    counts: tuple[int, ...]
    walked: str
    walked_dimension: int
    time_sec: float

    def nonzero_counts(self, *, scale: int = 1) -> dict[str, int]:
        """`{str(scale * w): A_w}` for the nonzero weights `w` with `A_w > 0`."""
        return {str(scale * weight): int(count) for weight, count in enumerate(self.counts) if weight and count}

    def disclosure(self) -> dict[str, object]:
        """A JSON-ready record of the distribution and how it was obtained."""
        return {
            "metric": self.metric,
            "length": self.length,
            "dimension": self.dimension,
            "walked": self.walked,
            "walked_dimension": self.walked_dimension,
            "weight_counts": self.nonzero_counts(),
            "time_sec": self.time_sec,
        }


@dataclass(frozen=True)
class CountResult:
    """One walk: the distribution when it completed, else the stop reason.

    `rows` holds every codeword of weight `1..collect_weight` when the walk
    visited the code itself, collected them all (`collected`) and completed.
    """

    status: str
    distribution: WeightDistribution | None
    rows: PackedRows | None
    collected: bool
    payload: Mapping[str, object]


# Collected [X|Z] rows are lifted to tripled rows in slabs whose dense copies take this share of the budget.
_LIFT_SLAB_SHARE = 4


def _native() -> Any:
    module = load_native("_bz_lw_native")
    if module is None or not hasattr(module, "count_codeword_weights"):
        raise ImportError(BZ_NATIVE_NOT_BUILT)
    return module


def _krawtchouk_row(length: int, q: int, j: int) -> list[int]:
    """`[K_0(j), ..., K_length(j)]` of the `q`-ary Krawtchouk polynomials, exactly.

    Uses `(w + 1) K_{w+1}(j) = (w + (q - 1)(length - w) - q j) K_w(j) - (q - 1)(length - w + 1) K_{w-1}(j)`,
    whose division is exact.
    """
    values = [1]
    if length >= 1:
        values.append((q - 1) * (length - j) - j)
    for w in range(1, length):
        numerator = (w + (q - 1) * (length - w) - q * j) * values[w] - (q - 1) * (length - w + 1) * values[w - 1]
        quotient, remainder = divmod(numerator, w + 1)
        if remainder:  # pragma: no cover - the recurrence divides exactly
            raise ArithmeticError("Krawtchouk recurrence lost exactness")
        values.append(quotient)
    return values


class _TransformStopped(Exception):
    """The transform's `should_stop` fired."""


def macwilliams_transform(
    dual_counts: list[int] | tuple[int, ...],
    *,
    length: int,
    q: int = 2,
    should_stop: Callable[[], bool] | None = None,
) -> list[int]:
    """The distribution of a code from that of its dual (`q=2`) or symplectic dual (`q=4`).

    `dual_counts[j]` counts the dual words of weight `j`; their total is the
    dual's size. Raises `ArithmeticError` when the result is not a valid
    distribution (a non-integer or negative count, or `A_0 != 1`). The
    polynomials are summed one dual weight at a time, so the work space is
    one row of them; `should_stop` is polled between rows (internal use:
    the count's deadline).
    """
    if q not in (2, 4):
        raise ValueError("q must be 2 (binary) or 4 (quaternary)")
    counts = [int(value) for value in dual_counts]
    if len(counts) != length + 1 or any(value < 0 for value in counts):
        raise ValueError("dual_counts must hold length + 1 non-negative counts")
    size = sum(counts)
    totals = [0] * (length + 1)
    for j, value in enumerate(counts):
        if not value:
            continue
        if should_stop is not None and should_stop():
            raise _TransformStopped
        for w, polynomial in enumerate(_krawtchouk_row(length, q, j)):
            totals[w] += value * polynomial
    out: list[int] = []
    for w, total in enumerate(totals):
        quotient, remainder = divmod(total, size)
        if remainder or quotient < 0:
            raise ArithmeticError(f"MacWilliams transform gave a non-integer or negative count at weight {w}")
        out.append(quotient)
    if out[0] != 1:
        raise ArithmeticError("MacWilliams transform gave A_0 != 1")
    return out


def _basis_key(metric: str, basis: np.ndarray) -> tuple[str, int, str]:
    rows = np.ascontiguousarray(np.asarray(basis, dtype=np.uint8))
    digest = hashlib.blake2b(pack_rows(rows).tobytes(), digest_size=20)
    digest.update(np.asarray(rows.shape, dtype=np.int64).tobytes())
    return metric, int(rows.shape[1]), digest.hexdigest()


def _remember(key: tuple[str, int, str], distribution: WeightDistribution) -> None:
    from ..automorphism.search_policy import call_cache

    cache = call_cache()
    if cache is not None:
        cache[("weight-distribution", *key)] = distribution


def cached_distribution(basis: np.ndarray, *, metric: str) -> WeightDistribution | None:
    """A distribution the running call computed for the code whose canonical RREF basis is `basis`.

    `metric` is `"hamming"`, `"pauli"` (`[X|Z]` rows) or `"tripled"` (`[X|Z|X+Z]`
    rows, whose distribution is the Pauli one of their `[X|Z]` part).
    """
    from ..automorphism.search_policy import call_cache

    cache = call_cache()
    found = None if cache is None else cache.get(("weight-distribution", *_basis_key(metric, basis)))
    return cast("WeightDistribution | None", found)


def cached_hamming_counts(basis: np.ndarray, *, tripled: bool) -> dict[str, int] | None:
    """The Hamming counts of a remembered distribution of this basis, `"0": 1` included.

    A tripled `[X|Z|X+Z]` row has Hamming weight twice its Pauli weight, so
    its Hamming counts are the Pauli counts at doubled weights.
    """
    distribution = cached_distribution(basis, metric="tripled" if tripled else "hamming")
    if distribution is None:
        return None
    # The zero word is one codeword of weight zero.
    return {"0": 1, **distribution.nonzero_counts(scale=2 if tripled else 1)}


def _walk(
    basis: np.ndarray,
    *,
    pauli: bool,
    threads: int,
    memory_budget_mb: int,
    timeout_sec: float,
    stop_when_infeasible: bool,
    collect_weight: int,
    max_collect_rows: int,
) -> tuple[dict[str, Any], PackedRows]:
    cols = int(basis.shape[1])
    words = np.ascontiguousarray(pack_rows(np.ascontiguousarray(np.asarray(basis, dtype=np.uint8))))
    payload, packed = cast(
        "tuple[dict[str, Any], np.ndarray]",
        call_native_extension(
            _native().count_codeword_weights,
            words,
            cols,
            threads=int(threads),
            memory_budget_mb=int(max(0, memory_budget_mb)),
            timeout_sec=float(max(0.0, timeout_sec)),
            stop_when_infeasible=bool(stop_when_infeasible),
            pauli=bool(pauli),
            collect_weight=int(collect_weight),
            max_collect_rows=int(max(0, max_collect_rows)),
            extension_name="autkit._bz_lw_native",
        ),
    )
    return dict(payload), PackedRows(np.asarray(packed), cols)


def _symplectic_dual(basis: np.ndarray) -> np.ndarray:
    """A basis of the symplectic dual of `[X|Z]` rows: `v` with `v_X z + v_Z x = 0` for every row."""
    from ..quantum.css_code import gf2_kernel_basis

    n = int(basis.shape[1]) // 2
    swapped = np.ascontiguousarray(np.concatenate([basis[:, n:], basis[:, :n]], axis=1))
    return np.asarray(gf2_kernel_basis(swapped, width=2 * n), dtype=np.int8)


def walked_dimension(matrix: object, *, metric: str = "hamming") -> tuple[int, int]:
    """`(dimension, walked dimension)`: the code's and that of the side a count would walk."""
    rows = cast(np.ndarray, _dense(matrix))
    rank = int(gf2_rref_basis(_side_rows(rows, metric))[0].shape[0])
    width = int(rows.shape[1]) // 3 * 2 if metric == "tripled" else int(rows.shape[1])
    return rank, min(rank, width - rank)


def _dense(matrix: object, *, max_bytes: int | None = None) -> np.ndarray | None:
    """The rows as dense int8, or `None` when that copy alone would pass `max_bytes` (checked by shape first)."""
    source = _validate_binary_matrix_input(matrix, materialize_dense=False)
    shape = tuple(int(v) for v in np.shape(source)) if not _is_scipy_sparse(source) else tuple(map(int, source.shape))
    if max_bytes is not None and len(shape) == 2 and shape[0] * shape[1] > max_bytes:
        return None
    # A sparse matrix is narrowed to int8 before it is made dense, so the one-byte admission holds.
    dense = np.asarray(source.astype(np.int8).toarray()) if _is_scipy_sparse(source) else np.asarray(source)
    return np.asarray(dense, dtype=np.int8)


def _side_rows(rows: np.ndarray, metric: str) -> np.ndarray:
    """The rows the walk reads: the `[X|Z]` part of tripled rows, else the rows."""
    if metric != "tripled":
        return rows
    cols = int(rows.shape[1])
    if cols % 3:
        raise ValueError("tripled rows need 3n columns")
    n = cols // 3
    if np.any((rows[:, :n] ^ rows[:, n : 2 * n]) != rows[:, 2 * n :]):
        raise ValueError("tripled rows must have a third block equal to X XOR Z")
    return np.ascontiguousarray(rows[:, : 2 * n])


def _lifted_rows(packed: PackedRows, cols: int, *, budget: int, expired: Callable[[], bool]) -> PackedRows | None:
    """The tripled `[X|Z|X+Z]` rows of collected `[X|Z]` rows, or `None` when the deadline passed while lifting.

    A slab is dense in its `[X|Z]` and tripled forms (about `3 * cols` bytes a row); slabs take a
    `1 / _LIFT_SLAB_SHARE` share of the budget and fill one preallocated packed array.
    """
    from .symplectic_representation import lift_symplectic_rows_to_tripled

    total = len(packed)
    words = (int(cols) + 63) // 64
    out = np.zeros((total, words), dtype=np.uint64)
    slab = max(1, (int(budget) // _LIFT_SLAB_SHARE) // max(1, 3 * int(cols)))
    for start in range(0, total, slab):
        if expired():
            return None
        lifted = lift_symplectic_rows_to_tripled(packed[start : start + slab].dense())
        out[start : start + slab] = pack_rows(np.ascontiguousarray(np.asarray(lifted, dtype=np.uint8)))
    return PackedRows(out, int(cols))


def weight_distribution(
    matrix: object,
    *,
    metric: str = "hamming",
    threads: int = 0,
    memory_budget_mb: int = 0,
    timeout_sec: float = 0.0,
    stop_when_infeasible: bool = False,
    max_dimension: int = COUNT_MAX_DIMENSION,
    allow_dual: bool = True,
    collect_weight: int = -1,
    max_collect_rows: int = 0,
) -> CountResult:
    """The exact weight distribution of the rowspace of `matrix`.

    `metric` is `"hamming"`, `"pauli"` (rows `[X|Z]` over n qubits) or
    `"tripled"` (rows `[X|Z|X+Z]`, counted by Pauli weight). The smaller of
    the code and its (symplectic) dual is walked, unless `allow_dual` is
    false; a walked dimension above `max_dimension` raises `ValueError`.
    `timeout_sec` of zero is unbounded; `stop_when_infeasible` stops once the
    walk left needs more than twice the time left. When the code itself is
    walked, `collect_weight > 0` also returns every codeword of weight
    `1..collect_weight` (tripled rows for the tripled metric) while they fit
    `max_collect_rows`. A completed distribution is remembered for the
    running call's invariant finalizer.
    """
    if metric not in ("hamming", "pauli", "tripled"):
        raise ValueError("metric must be 'hamming', 'pauli' or 'tripled'")
    from ..automorphism.binary_code_helpers import memory_budget_bytes
    from .bz_low_weight import dual_admission_bytes, reduction_admission_bytes

    started = time.monotonic()

    def stopped(status: str) -> CountResult:
        return CountResult(status=status, distribution=None, rows=None, collected=False, payload={"status": status})

    def expired() -> bool:
        return timeout_sec > 0.0 and time.monotonic() - started >= timeout_sec

    budget = memory_budget_bytes(memory_budget_mb)
    # A sparse input is admitted by its dense size before it is materialized.
    dense = _dense(matrix, max_bytes=budget)
    if dense is None:
        return stopped("memory")
    rows = dense
    cols = int(rows.shape[1])
    # The reduction, a dual and the transform run before and after the walk,
    # under the same budget and deadline.
    if reduction_admission_bytes(int(rows.shape[0]), cols) > budget:
        return stopped("memory")
    canonical, _pivots = gf2_rref_basis(rows)
    canonical = np.asarray(canonical, dtype=np.int8)
    side = _side_rows(canonical, metric)
    pauli = metric != "hamming"
    if pauli and int(side.shape[1]) % 2:
        raise ValueError("Pauli rows need 2n columns [X|Z]")
    length = int(side.shape[1]) // 2 if pauli else int(side.shape[1])
    basis = side if metric != "tripled" else np.asarray(gf2_rref_basis(side)[0], dtype=np.int8)
    rank = int(basis.shape[0])
    dual_rank = int(side.shape[1]) - rank
    walk_dual = bool(allow_dual and dual_rank < rank)
    walked_rank = dual_rank if walk_dual else rank
    if walked_rank > int(max_dimension):
        raise ValueError(
            f"the walked side has dimension {walked_rank} above the count limit {int(max_dimension)} "
            f"(code dimension {rank}, dual dimension {dual_rank})"
        )
    if walk_dual and dual_admission_bytes(int(side.shape[1])) > budget:
        return stopped("memory")
    if expired():
        return stopped("timeout")
    if walk_dual:
        from ..quantum.css_code import gf2_kernel_basis

        walked = _symplectic_dual(basis) if pauli else np.asarray(gf2_kernel_basis(basis, width=cols), dtype=np.int8)
    else:
        walked = basis
    payload, packed = _walk(
        walked,
        pauli=pauli,
        threads=threads,
        memory_budget_mb=memory_budget_mb,
        timeout_sec=max(timeout_sec - (time.monotonic() - started), 1e-3) if timeout_sec > 0.0 else 0.0,
        stop_when_infeasible=stop_when_infeasible,
        collect_weight=-1 if walk_dual else int(collect_weight),
        max_collect_rows=int(max_collect_rows),
    )
    payload["walked"] = "dual" if walk_dual else "code"
    status = str(payload.get("status"))
    if status != "complete":
        return CountResult(status=status, distribution=None, rows=None, collected=False, payload=payload)
    walked_counts = [int(value) for value in cast("list[int]", payload["counts"])]
    if sum(walked_counts) != 1 << walked_rank:  # pragma: no cover - the walk visits every state once
        raise ArithmeticError("weight count visited the wrong number of codewords")
    if expired():
        return stopped("timeout")
    if walk_dual:
        try:
            counts = macwilliams_transform(walked_counts, length=length, q=4 if pauli else 2, should_stop=expired)
        except _TransformStopped:
            return stopped("timeout")
    else:
        counts = walked_counts
    if expired():
        return stopped("timeout")
    if sum(counts) != 1 << rank or counts[0] != 1:  # pragma: no cover - checked by the transform
        raise ArithmeticError("weight distribution does not describe a code of the walked dimension")
    distribution = WeightDistribution(
        metric="pauli" if pauli else "hamming",
        length=length,
        dimension=rank,
        counts=tuple(counts),
        walked="dual" if walk_dual else "code",
        walked_dimension=walked_rank,
        time_sec=time.monotonic() - started,
    )
    _remember(_basis_key(metric, canonical), distribution)
    collected = bool(payload.get("collected") is True and not walk_dual)
    out_rows: PackedRows | None = None
    if collected:
        out_rows = _lifted_rows(packed, cols, budget=budget, expired=expired) if metric == "tripled" else packed
        collected = out_rows is not None
    return CountResult(status=status, distribution=distribution, rows=out_rows, collected=collected, payload=payload)


__all__ = [
    "COUNT_LW_MODE",
    "COUNT_MAX_DIMENSION",
    "COUNT_TRANSPORT",
    "CountResult",
    "WEIGHT_COUNT_PROOF",
    "WeightDistribution",
    "cached_distribution",
    "cached_hamming_counts",
    "macwilliams_transform",
    "walked_dimension",
    "weight_distribution",
]
