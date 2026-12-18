"""Close retained classes under known code automorphisms.

A sampler that stops early keeps part of an orbit, and the stabilizer of a
partial orbit is smaller than the group. Images of codewords under a code
automorphism are codewords of the same weight, so applying the known
automorphisms (the group found so far and the validated group of the
defining rows) to the retained rows until nothing new appears only adds rows
of the retained classes. The closed set is invariant under every applied
automorphism, so its stabilizer contains the group that closed it: a
re-solve can only enlarge the group. Closure is not a completeness proof (a
whole orbit can be missing); the count certificate or BZ decides that.

`defining_parts` keeps the defining-row group in the call's cache, so the
seed join after the search reuses it.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np

from .._linalg.packing import PackedRows, pack_rows, unpack_rows
from ..runtime.deadline import remaining_sec
from .search_policy import call_cache

CLOSURE_MAX_GROWTH = 8
"""Most rows a closure may hold, as a multiple of the rows it starts from."""

CLOSURE_MAX_BYTES = 1 << 28
"""Most packed bytes the closed rows may hold."""

# Rows per chunk when the images of a block are computed.
_CHUNK_ROWS = 1 << 15


def _matrix_key(matrix: np.ndarray, tb: int) -> tuple[str, int, str]:
    rows = np.ascontiguousarray(np.asarray(matrix, dtype=np.uint8))
    digest = hashlib.blake2b(pack_rows(rows).tobytes(), digest_size=20)
    digest.update(np.asarray(rows.shape, dtype=np.int64).tobytes())
    return "defining-group", int(tb), digest.hexdigest()


def defining_parts(
    matrix: np.ndarray, *, tb: int, threads: int = 0, tmp_dir: str | None = None
) -> tuple[list[list[int]], int, list[list[int]]] | None:
    """The defining-row group's Traces generators and order, and the uniform axis maps for `tb=3`.

    The group preserving the defining rows preserves their span; Traces finds
    it without a search, and every generator is checked against the code.
    `None` when Traces gives no validated, completely captured generator set.
    Results are cached per input in the active call's cache.
    """
    from .seed_join import _defining_rows_group, uniform_axis_automorphisms

    cache = call_cache()
    key = _matrix_key(matrix, tb)
    cached = None if cache is None else cache.get(key)
    if cached is None:
        found = _defining_rows_group(np.asarray(matrix), tb=int(tb), threads=int(threads), tmp_dir=tmp_dir)
        if found is None:
            return None
        axis = uniform_axis_automorphisms(np.asarray(matrix)) if int(tb) == 3 else []
        cached = ([list(g) for g in found[0]], int(found[1]), axis)
        if cache is not None:
            cache[key] = cached
    gens, order, axis_maps = cast("tuple[list[list[int]], int, list[list[int]]]", cached)
    return [list(g) for g in gens], order, [list(g) for g in axis_maps]


def defining_group(
    matrix: np.ndarray, *, tb: int, threads: int = 0, tmp_dir: str | None = None
) -> list[list[int]] | None:
    """The distinct non-identity generators of the defining-row group and the axis maps (`defining_parts`)."""
    from .seed_join import _nontrivial

    parts = defining_parts(matrix, tb=tb, threads=threads, tmp_dir=tmp_dir)
    return None if parts is None else _nontrivial(parts[0] + parts[2])


def image_rows(rows: PackedRows, permutation: np.ndarray, *, chunk_rows: int = 0) -> PackedRows:
    """The images of `rows` under the column permutation sending column `j` to `permutation[j]`.

    Unpacks at most `chunk_rows` rows at a time (default `_CHUNK_ROWS`).
    """
    cols = int(rows.cols)
    inverse = np.empty(cols, dtype=np.int64)
    inverse[np.asarray(permutation, dtype=np.int64)] = np.arange(cols, dtype=np.int64)
    parts: list[np.ndarray] = []
    chunk = min(_CHUNK_ROWS, int(chunk_rows)) if chunk_rows > 0 else _CHUNK_ROWS
    for start in range(0, len(rows), chunk):
        dense = unpack_rows(rows.words[start : start + chunk], column_count=cols)
        parts.append(pack_rows(np.ascontiguousarray(dense[:, inverse])))
    if not parts:
        return PackedRows.empty(cols)
    return PackedRows(np.concatenate(parts), cols)


@dataclass(frozen=True)
class Closure:
    """The closed rows (input rows first, then the added images) and what the closure did."""

    rows: PackedRows
    added: int
    rounds: int
    complete: bool
    stop_reason: str | None
    time_sec: float

    def disclosure(self) -> dict[str, object]:
        """A JSON-ready record."""
        out: dict[str, object] = {
            "rows_added": int(self.added),
            "rounds": int(self.rounds),
            "closed": bool(self.complete),
            "time_sec": float(self.time_sec),
        }
        if self.stop_reason is not None:
            out["stop_reason"] = self.stop_reason
        return out


def close_rows(
    rows: PackedRows,
    generators: Sequence[Sequence[int]],
    *,
    max_rows: int | None = None,
    max_bytes: int = CLOSURE_MAX_BYTES,
) -> Closure:
    """Close distinct `rows` under the permutations `generators`.

    Each round applies every generator to the rows the previous round added
    and keeps the images not seen yet, until a round adds nothing. Stops
    (`complete=False`, the rows found so far kept) once the rows would pass
    `max_rows` (default `CLOSURE_MAX_GROWTH` times the input) or `max_bytes`
    (`stop_reason="memory"`, nothing closed, when the permutations' own
    column-sized scratch does not fit), or at the call deadline
    (`DeadlineExceeded` propagates).
    """
    started = time.monotonic()
    cols = int(rows.cols)
    if not len(generators) or not len(rows):
        return Closure(rows, 0, 0, True, None, time.monotonic() - started)
    # Column-sized scratch: the permutations, and the inverse and index arrays of one image.
    scratch = 8 * cols * (len(generators) + 3)
    if scratch >= int(max_bytes):
        return Closure(rows, 0, 0, False, "memory", time.monotonic() - started)
    perms = [np.asarray(g, dtype=np.int64) for g in generators]
    perms = [p for p in perms if not np.array_equal(p, np.arange(int(p.size)))]
    row_bytes = max(1, 8 * int(rows.words.shape[1]))
    limit = CLOSURE_MAX_GROWTH * max(1, len(rows)) if max_rows is None else int(max_rows)
    # The kept rows, their keys and the sorted keys: about three copies per row.
    limit = min(limit, (int(max_bytes) - scratch) // (3 * row_bytes))
    if not perms or not len(rows):
        return Closure(rows, 0, 0, True, None, time.monotonic() - started)
    # One batch of images, with its keys and sort and the dense rows (and their permuted copy) it is built from,
    # holds a quarter of the allowance.
    batch = max(1, (int(max_bytes) - scratch) // (4 * (3 * row_bytes + 2 * cols)))
    width = int(rows.words.shape[1]) * 8
    view = np.dtype((np.void, width))
    keys = np.unique(rows.byte_rows().view(view).reshape(-1))
    blocks = [rows.words]
    frontier = rows
    total = len(rows)
    rounds = 0

    def stopped(pending: list[np.ndarray]) -> Closure:
        return Closure(
            PackedRows(np.concatenate(blocks + pending), rows.cols),
            total - len(rows),
            rounds,
            False,
            "row-limit",
            time.monotonic() - started,
        )

    while len(frontier):
        rounds += 1
        added: list[np.ndarray] = []
        for perm in perms:
            for start in range(0, len(frontier), batch):
                remaining_sec()
                images = image_rows(frontier[start : start + batch], perm, chunk_rows=batch)
                image_keys = images.byte_rows().view(view).reshape(-1)
                fresh_keys, first = np.unique(image_keys, return_index=True)
                novel = ~np.isin(fresh_keys, keys)
                if not bool(novel.any()):
                    continue
                count = int(np.count_nonzero(novel))
                if total + count > limit:
                    return stopped(added)
                added.append(images.words[np.sort(first[novel])])
                total += count
                keys = np.union1d(keys, fresh_keys[novel])
        if not added:
            break
        frontier = PackedRows(np.concatenate(added), rows.cols)
        blocks.append(frontier.words)
    return Closure(
        PackedRows(np.concatenate(blocks), rows.cols), total - len(rows), rounds, True, None, time.monotonic() - started
    )


__all__ = [
    "CLOSURE_MAX_BYTES",
    "CLOSURE_MAX_GROWTH",
    "Closure",
    "close_rows",
    "defining_group",
    "defining_parts",
    "image_rows",
]
