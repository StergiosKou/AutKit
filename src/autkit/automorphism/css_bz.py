"""BZ on the two sides of a CSS stabilizer group, for its tripled Pauli classes.

A stabilizer group with a CSS presentation is `S = S_X (+) S_Z`, and its
elements are `X(a) Z(b)` with `a` in the classical code `C_X` and `b` in
`C_Z`; the Pauli weight is `|a u b| >= max(|a|, |b|)`. So every element of
Pauli weight at most `W` pairs a word of `C_X` and a word of `C_Z` of weight
at most `W` each (one of them possibly zero). The rank frontier of `S` is
`W = max(f_X, f_Z)`, the larger of the sides' frontiers: the pure elements up
to it span `S`, and any spanning set of `S` projects onto spanning sets of
both sides. BZ certifies every word of each side up to `W`; pairing them and
keeping the pairs of Pauli weight at most `W` gives every element of `S` up
to its frontier, which in the tripled `[X|Z|X+Z]` layout are the complete
Hamming classes up to `2W`. The two classical searches are far smaller than
one on the tripled code: the side ranks sum to the stabilizer rank, each on
a third of the columns.

`verify_css_bz_certificate` is the finalizer's check: it splits the code
again, checks both side certificates against the pure rows with their
bounds recomputed to cover `W`, and recomputes the mixed pairs from the pure
rows.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import cast

import numpy as np

from .._linalg.gf2_rref import gf2_rref_basis
from .._linalg.packing import PackedRows
from ..low_weight.bz_low_weight import run_bz_low_weight, verify_bz_certificate

CSS_BZ_TRANSPORT = "css-bz-generation-then-backend"
"""Transport of the tripled rows the two side searches certified in process."""

CSS_BZ_PROOF = "css-sides-brouwer-zimmermann-bound"
"""Finalizer label of tripled classes proved complete from certified CSS sides."""

CSS_BZ_MAX_PAIRS = 1 << 30
"""Most side-word pairs the pairing step tests."""

# Bytes one block of the pairing holds; what each pair of a block holds (its
# overlap count and mask); and what each candidate, a pair sharing a column,
# holds while the counts are formed (its offset, word and key).
_PAIR_BLOCK_BYTES = 1 << 26
_PAIR_COUNT_BYTES = 9
_CANDIDATE_BYTES = 40
# A side search that does not certify is of no use to the attempt, so it stops once its projection needs more than
# what it has left (the combinations under the cap, and the time under a timer), where BZ's default allows twice that
# for a projection that may be pessimistic.
_SIDE_INFEASIBLE_FACTOR = 1.0

# Relative cost of an index count-and-compare step versus a packed overlap test,
# in units of one shared-column candidate pair.
_INDEX_PAIR_COST = 0.7


def css_sides(tripled: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Generators `(Hx, Hz)` of the pure sides of a tripled stabilizer rowspace, or `None` when it is not CSS.

    The pure defining rows are kept when they span their side, since light
    rows bound BZ's target from the start; otherwise the canonical basis.
    """
    from .._linalg.gf2_rref import gf2_rank
    from ..low_weight.css_split import css_rowspace_decompose

    cols = int(tripled.shape[1])
    if cols % 3 or not cols:
        return None
    n = cols // 3
    rows = np.asarray(tripled, dtype=np.int8)
    hx, hz, s, a, b = css_rowspace_decompose(rows[:, : 2 * n])
    if a + b != s or not a or not b:
        return None
    x, z = rows[:, :n], rows[:, n : 2 * n]
    pure_x = x[~z.any(axis=1) & x.any(axis=1)]
    pure_z = z[~x.any(axis=1) & z.any(axis=1)]
    if pure_x.shape[0] and gf2_rank(pure_x) == a:
        hx = np.ascontiguousarray(pure_x)
    if pure_z.shape[0] and gf2_rank(pure_z) == b:
        hz = np.ascontiguousarray(pure_z)
    return hx, hz


def _pauli(words_x: np.ndarray, words_z: np.ndarray) -> np.ndarray:
    from .._linalg.packing import bitwise_population_count

    return np.asarray(bitwise_population_count(words_x | words_z).sum(axis=-1, dtype=np.int64))


def _row_bytes(n: int) -> int:
    """Bytes one paired row needs at once: dense halves, the stacked and tripled rows, and their packing."""
    return 2 * n + 2 * n + 3 * n + (3 * n) // 8 + 8


def _index_bytes(count_x: int, count_z: int, cols: int, entries_x: int, entries_z: int) -> int:
    """An upper bound on the bytes the column index holds at once while it is built and used.

    A side decoded dense (with room for the decode), the coordinates of the
    ones of both sides and their temporaries, the shared counts and the
    per-word sums.
    """
    return (
        2 * max(count_x, count_z) * cols
        + 48 * entries_x
        + 16 * entries_z
        + 56 * count_x
        + 16 * count_z
        + 8 * (cols + 1)
        + (1 << 16)
    )


def mixed_pairs(
    x_rows: PackedRows,
    z_rows: PackedRows,
    weight: int,
    *,
    max_bytes: int | None = None,
    deadline: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs `(i, j)` of side words with `|x_i u z_j| <= weight`, in row-major order.

    As `|x u z| = |x| + |z| - |x n z|`, only the overlaps are counted: a
    column index of the Z words lists, for each X word, the Z words sharing
    each of its columns, and one count per pair of a block gives every
    overlap at once, zero for the pairs sharing nothing. The index and a
    block together hold at most a quarter of `max_bytes` (and
    `_PAIR_BLOCK_BYTES`), a block at least one X word. When the index alone
    would take more than half of that, or would cost more work than the
    packed test (`_INDEX_PAIR_COST`: dense short words share too many
    columns), every pair is tested on the packed words instead, a block of X
    words at a time. `deadline` is a `time.monotonic()` value checked before
    each block.

    Raises:
        MemoryError: more than `CSS_BZ_MAX_PAIRS` side pairs, or kept pairs
            past `max_bytes`.
        TimeoutError: the deadline passed.
    """
    count_x, count_z = len(x_rows), len(z_rows)
    if count_x * count_z > CSS_BZ_MAX_PAIRS:
        raise MemoryError(f"{count_x * count_z} side pairs exceed the pairing limit {CSS_BZ_MAX_PAIRS}")
    cols = int(x_rows.cols)
    block_bytes = _PAIR_BLOCK_BYTES if max_bytes is None else max(1, min(_PAIR_BLOCK_BYTES, int(max_bytes) // 4))
    found_x: list[np.ndarray] = []
    found_z: list[np.ndarray] = []
    kept = 0
    # Each kept pair holds two indices now and one tripled row later.
    per_pair = 16 + _row_bytes(cols)
    fixed = (count_x + count_z) * _row_bytes(cols)

    def block_start() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("the CSS side pairing reached its deadline")

    def keep(first: np.ndarray, second: np.ndarray) -> None:
        nonlocal kept
        kept += int(first.size)
        if max_bytes is not None and fixed + kept * per_pair > int(max_bytes):
            raise MemoryError(f"{kept} paired rows so far pass the budget {int(max_bytes)} bytes")
        found_x.append(first)
        found_z.append(second)

    if count_x:
        block_start()
        if max_bytes is not None and fixed > int(max_bytes):
            # Not even the side rows' later copies fit: the first block would refuse.
            raise MemoryError(f"the side rows' later copies ({fixed} bytes) pass the budget {int(max_bytes)} bytes")
        words = int(x_rows.words.shape[1])
        # The index's size without its ones decides first, so a side's weights are counted only when it may fit.
        index = _index_bytes(count_x, count_z, cols, 0, 0)
        use_index = index <= block_bytes // 2
        if use_index:
            weights_x, weights_z = x_rows.hamming_weights(), z_rows.hamming_weights()
            index = _index_bytes(count_x, count_z, cols, int(weights_x.sum()), int(weights_z.sum()))
            use_index = index <= block_bytes // 2
        if use_index:
            x_dense, z_dense = x_rows.dense(), z_rows.dense()
            # The index forms each pair once per column it shares and counts every pair, the packed test reads
            # each pair's words: dense short words share too many columns for the index to pay.
            shared_pairs = int(x_dense.sum(axis=0, dtype=np.int64) @ z_dense.sum(axis=0, dtype=np.int64))
            use_index = shared_pairs + _INDEX_PAIR_COST * count_x * count_z <= count_x * count_z * words
        if not use_index:
            # Every pair on the packed words: a block's OR words fit the allowance.
            x_dense = z_dense = None
            block = max(1, block_bytes // max(1, 8 * words * max(1, count_z)))
            for start in range(0, count_x, block):
                block_start()
                stop = min(count_x, start + block)
                union = _pauli(x_rows.words[start:stop, None, :], z_rows.words[None, :, :])
                first, second = np.nonzero(union <= int(weight))
                # A block's arrays go before the next one is formed, so one block is held at a time.
                del union
                keep(first + start, second)
        else:
            # The column index: the Z words holding each column, in row order.
            z_cols, z_words = np.nonzero(z_dense.T)
            column_start = np.zeros(cols + 1, dtype=np.int64)
            np.cumsum(np.bincount(z_cols, minlength=cols), out=column_start[1:])
            del z_cols, z_dense
            x_words, x_cols = np.nonzero(x_dense)
            del x_dense
            shared = column_start[x_cols + 1] - column_start[x_cols]
            # Bytes each X word's block share holds: its row of counts and the mask, and its candidates.
            held = np.cumsum(
                _PAIR_COUNT_BYTES * count_z
                + _CANDIDATE_BYTES * np.bincount(x_words, weights=shared, minlength=count_x).astype(np.int64)
            )
            share = block_bytes - index
            start = 0
            while start < count_x:
                block_start()
                before = int(held[start - 1]) if start else 0
                stop = min(count_x, max(start + 1, int(np.searchsorted(held, before + share, side="right"))))
                low, high = np.searchsorted(x_words, (start, stop))
                per = shared[low:high]
                offsets = np.repeat(column_start[x_cols[low:high]] - (np.cumsum(per) - per), per) + np.arange(
                    int(per.sum())
                )
                keys = np.repeat(x_words[low:high] - start, per) * count_z + z_words[offsets]
                # overlap - |x| - |z| >= -weight, in place on the counts.
                counts = np.bincount(keys, minlength=(stop - start) * count_z).reshape(stop - start, count_z)
                counts -= weights_x[start:stop, None]
                counts -= weights_z[None, :]
                first, second = np.nonzero(counts >= -int(weight))
                del counts, keys, offsets
                keep(first + start, second)
                start = stop
    if not found_x:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(found_x).astype(np.int64, copy=False), np.concatenate(found_z).astype(np.int64, copy=False)


def _tripled_rows(x_dense: np.ndarray, z_dense: np.ndarray) -> PackedRows:
    from ..low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

    symplectic = np.hstack([x_dense, z_dense]).astype(np.int8, copy=False)
    return PackedRows.from_dense(np.asarray(lift_symplectic_rows_to_tripled(symplectic), dtype=np.uint8))


def pauli_classes(
    x_rows: PackedRows,
    z_rows: PackedRows,
    weight: int,
    *,
    max_bytes: int | None = None,
    deadline: float | None = None,
) -> PackedRows:
    """Every tripled element `X(a) Z(b)` of Pauli weight `1..weight` from complete side words up to `weight`.

    Raises:
        MemoryError: the pairing or the tripled rows would pass `max_bytes`.
        TimeoutError: `deadline` passed.
    """
    n = int(x_rows.cols)
    i, j = mixed_pairs(x_rows, z_rows, weight, max_bytes=max_bytes, deadline=deadline)
    total = len(x_rows) + len(z_rows) + int(i.size)
    need = total * _row_bytes(n)
    if max_bytes is not None and need > int(max_bytes):
        raise MemoryError(f"{total} paired rows need about {need} bytes, above the budget {int(max_bytes)}")
    x_dense, z_dense = x_rows.dense(), z_rows.dense()
    parts_x = [x_dense, np.zeros_like(z_dense), x_dense[i]]
    parts_z = [np.zeros((len(x_rows), n), dtype=np.int8), z_dense, z_dense[j]]
    return _tripled_rows(np.vstack(parts_x), np.vstack(parts_z))


def _side_images_could_fit(
    payload: Mapping[str, object],
    *,
    cap_left: int,
    time_left: float,
    timed: bool,
) -> bool:
    """Whether image-reduced BZ on one CSS side could fit where plain BZ stopped over budget."""
    reason = payload.get("low_weight_stop_reason")
    if reason not in ("projected-over-budget", "combination-limit"):
        return False
    certificate = payload.get("bz_certificate")
    sets = len(certificate.get("information_sets", [])) if isinstance(certificate, Mapping) else 0
    if sets <= 1:
        return False
    projected = float(cast(float, payload.get("bz_projected_combinations") or 0))
    if cap_left > 0 and projected / sets > 2.0 * cap_left:
        return False
    if not timed:
        return True
    combinations = float(cast(float, payload.get("bz_combinations") or 0))
    elapsed = float(cast(float, payload.get("time_sec") or 0.0))
    if combinations <= 0.0 or elapsed <= 0.0:
        return True
    rate = combinations / elapsed
    return projected / sets <= 2.0 * rate * max(time_left, 0.0)


def css_bz_attempt(
    tripled: np.ndarray,
    *,
    threads: int,
    memory_budget_mb: int,
    seconds: float,
    combinations: int = 0,
    orbit_bz: bool = False,
    tmp_dir: str | None = None,
) -> tuple[dict[str, object] | None, PackedRows | None, dict[str, object]]:
    """Certify the tripled classes up to the frontier from BZ on the CSS sides.

    The sides share `combinations` (zero is unbounded): X takes half, Z what
    X left, and the lighter side's second run what both left; each side run
    also takes half the time left of `seconds` (zero is unbounded), the second
    run all of it. When `orbit_bz` is true and a side stops over budget where
    images could fit, the side tries BZ reduced by its defining-row group.
    Returns `(payload, rows, disclosure)`; `payload` is `None` when the code
    is not CSS or a side did not certify within them. `disclosure["combinations"]`
    is what the sides enumerated together.
    """
    from ..low_weight.bz_low_weight import bz_supports_images
    from ..runtime.deadline import DeadlineExceeded, call_deadline
    from .orbit_closure import defining_group

    started = time.monotonic()
    spent = 0

    def remaining_time() -> float:
        return float(seconds) - (time.monotonic() - started) if seconds > 0.0 else float("inf")

    def left() -> float:
        return max(remaining_time(), 1e-3) if seconds > 0.0 else 0.0

    def combinations_left(share: float = 1.0) -> int:
        # At least one combination: zero would mean unbounded to the engine.
        return max(int((int(combinations) - spent) * share), 1) if int(combinations) > 0 else 0

    def cap_exhausted() -> bool:
        return int(combinations) > 0 and spent >= int(combinations)

    sides = css_sides(tripled)
    disclosure: dict[str, object] = {"applied": sides is not None}
    if sides is None:
        disclosure["reason"] = "the stabilizer group has no CSS presentation"
        return None, None, disclosure
    runs: dict[str, tuple[dict[str, object], PackedRows]] = {}
    targets: dict[str, int] = {}
    side_generators: dict[str, list[list[int]]] = {}
    orbit_sides: list[str] = []
    for label, side in zip(("x", "z"), sides, strict=True):
        if seconds > 0.0:
            rem = remaining_time()
            if rem <= 0.0:
                disclosure["side_frontiers"] = dict(targets)
                disclosure["stop_reason"] = "timeout"
                disclosure["reason"] = f"side {label!r} reached the time cutoff"
                disclosure["time_sec"] = time.monotonic() - started
                return None, None, disclosure
            side_timeout = max(1e-3, rem / 2.0 if label == "x" else rem)
        else:
            side_timeout = 0.0
        side_share = 0.5 if label == "x" else 1.0
        runs[label] = run_bz_low_weight(
            side,
            threads=threads,
            memory_budget_mb=memory_budget_mb,
            timeout_sec=side_timeout,
            max_combinations=combinations_left(side_share),
            stop_when_infeasible=True,
            infeasible_factor=_SIDE_INFEASIBLE_FACTOR,
        )
        spent += int(cast(int, runs[label][0].get("bz_combinations") or 0))
        disclosure["combinations"] = spent
        targets[label] = int(cast(int, runs[label][0]["bz_target_weight"]))
        if runs[label][0].get("bz_certified") is not True and orbit_bz and bz_supports_images() and not cap_exhausted():
            rem_after = remaining_time()
            side_rem = (rem_after / 2.0 if label == "x" else rem_after) if seconds > 0.0 else float("inf")
            side_cap = combinations_left(side_share)
            if side_rem > 0.0 and _side_images_could_fit(
                runs[label][0], cap_left=side_cap, time_left=side_rem, timed=seconds > 0.0
            ):
                generators: list[list[int]] = []
                try:
                    group_sec = max(1e-3, side_rem / 2.0) if seconds > 0.0 else None
                    with call_deadline(group_sec):
                        generators = defining_group(side, tb=1, threads=threads, tmp_dir=tmp_dir)
                except (DeadlineExceeded, RuntimeError, MemoryError, OSError):
                    generators = []
                rem_orbit = remaining_time()
                orbit_timeout = max(1e-3, rem_orbit / 2.0 if label == "x" else rem_orbit) if seconds > 0.0 else 0.0
                if generators and (seconds <= 0.0 or rem_orbit > 0.0) and not cap_exhausted():
                    orbit_sides.append(label)
                    runs[label] = run_bz_low_weight(
                        side,
                        threads=threads,
                        memory_budget_mb=memory_budget_mb,
                        timeout_sec=orbit_timeout,
                        max_combinations=combinations_left(side_share),
                        stop_when_infeasible=True,
                        image_generators=generators,
                        infeasible_factor=_SIDE_INFEASIBLE_FACTOR,
                    )
                    spent += int(cast(int, runs[label][0].get("bz_combinations") or 0))
                    disclosure["combinations"] = spent
                    targets[label] = int(cast(int, runs[label][0]["bz_target_weight"]))
                    if runs[label][0].get("bz_certified") is True:
                        side_generators[label] = generators
        if runs[label][0].get("bz_certified") is not True:
            if orbit_sides:
                disclosure["orbit_sides"] = orbit_sides
            disclosure["side_frontiers"] = dict(targets)
            disclosure["stop_reason"] = runs[label][0].get("low_weight_stop_reason")
            disclosure["reason"] = f"side {label!r} did not certify its classes"
            disclosure["time_sec"] = time.monotonic() - started
            return None, None, disclosure
    if orbit_sides:
        disclosure["orbit_sides"] = orbit_sides
    disclosure["side_frontiers"] = dict(targets)
    weight = max(targets.values())
    for label, side in zip(("x", "z"), sides, strict=True):
        if targets[label] < weight:
            # The lighter side's classes up to the other side's frontier.
            runs[label] = run_bz_low_weight(
                side,
                threads=threads,
                memory_budget_mb=memory_budget_mb,
                timeout_sec=left(),
                max_combinations=combinations_left(),
                stop_when_infeasible=True,
                image_generators=side_generators.get(label),
                infeasible_factor=_SIDE_INFEASIBLE_FACTOR,
                min_target_weight=weight,
            )
            spent += int(cast(int, runs[label][0].get("bz_combinations") or 0))
            disclosure["combinations"] = spent
            if runs[label][0].get("bz_certified") is not True:
                disclosure.update(
                    stop_reason=runs[label][0].get("low_weight_stop_reason"),
                    reason=f"side {label} did not certify up to weight {weight}",
                    time_sec=time.monotonic() - started,
                )
                return None, None, disclosure
    (x_payload, x_rows), (z_payload, z_rows) = runs["x"], runs["z"]
    from .binary_code_helpers import memory_budget_bytes

    budget = memory_budget_bytes(memory_budget_mb)
    try:
        rows = pauli_classes(
            x_rows,
            z_rows,
            weight,
            max_bytes=budget // 2,
            deadline=started + float(seconds) if seconds > 0.0 else None,
        )
    except (MemoryError, TimeoutError) as exc:
        disclosure.update(reason=str(exc), time_sec=time.monotonic() - started)
        return None, None, disclosure
    hamming = rows.hamming_weights()
    order = np.lexsort((np.arange(len(rows)), hamming))
    rows = rows[order]
    values, counts = np.unique(hamming, return_counts=True)
    certificate = {
        "weight": int(weight),
        "x": x_payload["bz_certificate"],
        "z": z_payload["bz_certificate"],
    }
    disclosure.update(certified=True, weight=int(weight), rows=int(len(rows)), time_sec=time.monotonic() - started)
    payload: dict[str, object] = {
        "status": "ok",
        "method": "bz",
        "low_weight_method": "bz",
        # The side ranks BZ reported: the defining rows may repeat or depend.
        "rank": int(cast(int, x_payload["bz_certificate"]["rank"]))
        + int(cast(int, z_payload["bz_certificate"]["rank"])),
        "cols": int(tripled.shape[1]),
        "tb": 3,
        "low_weight_used": True,
        "low_weight_stop_reason": "certified",
        "low_weight_result_transport": CSS_BZ_TRANSPORT,
        "completion_attempted": True,
        "completion_exact": True,
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
        "weight_counts": {str(int(w)): int(c) for w, c in zip(values, counts, strict=True)},
        "css_bz_certificate": certificate,
    }
    return payload, rows, disclosure


def verify_css_bz_certificate(
    basis: np.ndarray, certificate: Mapping[str, object], rows: PackedRows, *, max_bytes: int | None = None
) -> tuple[bool, str | None]:
    """Independently check a CSS-side BZ completeness claim for tripled `rows`; returns `(ok, reason)`.

    `basis` is the RREF basis of the tripled code. The code must split into
    its pure sides again; every row must be nonzero of Pauli weight at most
    the certificate's `W`; the pure X and Z rows must pass their side
    certificates with bounds recomputed to cover `W`; and the mixed rows
    must be exactly the pairs of pure rows of Pauli weight at most `W`.
    """
    weight = certificate.get("weight")
    side_x, side_z = certificate.get("x"), certificate.get("z")
    if type(weight) is not int or not isinstance(side_x, Mapping) or not isinstance(side_z, Mapping):
        return False, "CSS BZ certificate is malformed"
    sides = css_sides(np.asarray(basis, dtype=np.int8))
    if sides is None:
        return False, "CSS BZ certificate names a code without a CSS presentation"
    n = int(basis.shape[1]) // 3
    words = rows.words
    x = PackedRows(rows.column_block(0, n), n)
    z = PackedRows(rows.column_block(n, n), n)
    pauli = _pauli(x.words, z.words)
    if not len(rows) or bool(np.any(pauli <= 0)) or bool(np.any(pauli > weight)):
        return False, f"CSS BZ rows are zero or heavier than Pauli weight {weight}"
    pure_x = ~z.words.any(axis=1)
    pure_z = ~x.words.any(axis=1)
    for label, mask, half, side, side_cert in (("X", pure_x, x, sides[0], side_x), ("Z", pure_z, z, sides[1], side_z)):
        side_basis = np.asarray(gf2_rref_basis(side)[0], dtype=np.int8)
        side_rows = half[mask]
        ok, reason = verify_bz_certificate(
            side_basis,
            side_cert,
            side_rows,
            side_rows.hamming_weights(),
            defining_rows=side,
            min_certified_weight=weight,
        )
        if not ok:
            return False, f"CSS BZ side {label}: {reason}"
    try:
        expected = pauli_classes(x[pure_x], z[pure_z], weight, max_bytes=max_bytes)
    except MemoryError as exc:
        return False, f"CSS BZ pairing check did not fit: {exc}"
    if {row.tobytes() for row in expected.words} != {row.tobytes() for row in words}:
        return False, "CSS BZ rows differ from the pairs of the certified side words"
    return True, None


__all__ = [
    "CSS_BZ_MAX_PAIRS",
    "CSS_BZ_PROOF",
    "CSS_BZ_TRANSPORT",
    "css_bz_attempt",
    "css_sides",
    "mixed_pairs",
    "pauli_classes",
    "verify_css_bz_certificate",
]
