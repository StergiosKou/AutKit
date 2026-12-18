"""The minimal codewords of certified classes: a smaller exact feed for the exact stage.

A codeword is minimal when no other nonzero codeword's support lies strictly
inside its own. Code automorphisms permute coordinates (on the tripled layout,
whole qubit triples), so they preserve support containment and weight: the
minimal words of a complete weight class form a set every automorphism maps
onto itself. Every codeword is a sum of minimal codewords with disjoint
supports, each lighter, so the minimal words of the classes up to the rank
frontier span the same space as the classes themselves. A union of such sets
of minimal words that spans the code is therefore an invariant spanning feed,
and the exact stage on it returns the code group exactly.

Minimality is decided by the rank test: for a codeword c with support S, the
subcode supported inside S has dimension |S| - rank(H restricted to S), for a
parity-check matrix H of the code; c is minimal exactly when that dimension is
one. It is batched by class and needs no other certified row.

The samplers that eliminate (random-GE and its CC walk) only ever output rows
of a reduced echelon form, each with one pivot in its support, so they produce
minimal words alone; this feed is the certified counterpart of what they retain.
"""

from __future__ import annotations

import numpy as np

from .._linalg.gf2_rref import _GreedyPackedBasis, gf2_rank
from .._linalg.packing import PackedRows, pack_rows
from ..runtime.deadline import remaining_sec

# Rows of one class whose support columns are reduced together.
_BATCH_ROWS = 1 << 14


def _packed_columns(parity: np.ndarray) -> np.ndarray:
    """Each column of `parity` as little-endian 64-bit words over its rows: `(cols, words)` `uint64`."""
    return pack_rows(np.ascontiguousarray(np.asarray(parity, dtype=np.uint8).T))


def _batched_rank(vectors: np.ndarray) -> np.ndarray:
    """GF(2) rank of each stack of vectors in `vectors` (`(batch, count, words)` `uint64`), in place.

    A passed call deadline stops it at the next pivot.
    """
    batch, count, _words = vectors.shape
    rank = np.zeros(batch, dtype=np.int64)
    rows = np.arange(batch)
    for i in range(count):
        remaining_sec()
        pivot = vectors[:, i, :]
        live = pivot.any(axis=1)
        if not live.any():
            continue
        rank += live
        word_index = np.argmax(pivot != 0, axis=1)
        word = pivot[rows, word_index]
        low = word & (~word + np.uint64(1))  # the pivot's lowest set bit
        for j in range(i + 1, count):
            hit = live & ((vectors[rows, j, word_index] & low) != 0)
            if hit.any():
                vectors[hit, j, :] ^= pivot[hit]
    return rank


def _batch_rows(weight: int, cols: int, words: int, max_bytes: int) -> int:
    """Rows of one weight reduced together: at most `_BATCH_ROWS`, and their working copies within `max_bytes`.

    A row holds its dense copy (`cols` bytes, unpacked twice), its support
    (`weight` indices) and its support's columns (`weight * words` words).
    """
    per_row = 2 * int(cols) + 8 * int(weight) + 8 * int(weight) * int(words)
    return max(1, min(_BATCH_ROWS, int(max_bytes) // max(1, per_row)))


def minimal_mask(rows: PackedRows, parity: np.ndarray, *, max_bytes: int = 0) -> np.ndarray:
    """Whether each codeword of `rows` is minimal, by the rank test against the parity-check matrix `parity`.

    Rows are unpacked one batch at a time, so the dense copy stays at
    `_BATCH_ROWS` rows, and fewer when `max_bytes` (0: no bound) bounds a
    batch's working copies.
    """
    columns = _packed_columns(parity)
    words = int(columns.shape[1])
    weights = rows.hamming_weights()
    mask = np.zeros(len(rows), dtype=bool)
    for weight in np.unique(weights):
        members = np.flatnonzero(weights == weight)
        if weight <= 1:
            mask[members] = weight == 1
            continue
        batch = _batch_rows(int(weight), int(rows.cols), words, max_bytes) if max_bytes > 0 else _BATCH_ROWS
        for start in range(0, members.size, batch):
            remaining_sec()  # a passed call deadline stops here
            chunk = members[start : start + batch]
            supports = np.nonzero(rows[chunk].dense())[1].reshape(chunk.size, int(weight))
            ranks = _batched_rank(columns[supports])  # fancy indexing copies: the rank runs in that copy
            mask[chunk] = ranks == int(weight) - 1
    return mask


def minimal_rank_building_feed(
    rows: PackedRows, basis: np.ndarray, *, class_weights: np.ndarray, max_bytes: int = 0
) -> tuple[PackedRows, dict[str, object]] | None:
    """The minimal words of the classes that raise the rank, in weight order, or `None` when they do not span.

    `rows` are complete classes up to the rank frontier of the code spanned by
    `basis` (dense, independent rows), and `class_weights` their weights in the
    metric whose classes they complete. A class of minimal words is kept when
    adding it, lightest first, raises the rank, which is the rule the samplers'
    retention applies to what they find. `max_bytes` (0: no bound) bounds each
    batch of the rank test (`minimal_mask`). Returns the rows and a disclosure.
    """
    from ..quantum.css_code import gf2_kernel_basis

    cols = int(basis.shape[1])
    rank = gf2_rank(basis)
    parity = np.asarray(gf2_kernel_basis(np.asarray(basis, dtype=np.uint8), width=cols), dtype=np.uint8)
    mask = minimal_mask(rows, parity, max_bytes=max_bytes)
    greedy = _GreedyPackedBasis(target_rank=rank)
    kept: list[np.ndarray] = []
    classes: list[int] = []
    for weight in np.unique(class_weights[mask]):
        members = np.flatnonzero(mask & (class_weights == weight))
        before = greedy.rank
        greedy.scan(rows.words[members].view(np.uint8))  # little-endian bytes, as np.packbits(bitorder="little")
        if greedy.rank > before:
            kept.append(members)
            classes.append(int(weight))
        if greedy.done:
            break
    if greedy.rank < rank:
        return None
    selected = np.concatenate(kept) if kept else np.zeros(0, dtype=np.int64)
    disclosure: dict[str, object] = {
        "applied": True,
        "certified_rows": int(len(rows)),
        "minimal_rows": int(mask.sum()),
        "fed_rows": int(selected.size),
        "fed_classes": classes,
    }
    return rows[np.sort(selected)], disclosure


__all__ = ["minimal_mask", "minimal_rank_building_feed"]
