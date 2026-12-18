"""Spanning circuit classes for binary rowspace isomorphism.

A circuit is a minimal nonempty set of columns summing to zero.
Classes contain circuits outside the span of smaller classes.
The scan stops when they span the kernel.
Equal nonzero columns form parallel classes represented by graph hubs.
Quotient circuits describe the larger dependencies.
"""

from __future__ import annotations

import numpy as np

from .._linalg.gf2_rref import gf2_rank, rref_packed_inplace
from .._linalg.packing import LITTLE_U64, bitwise_population_count, pack_rows, unpack_rows
from ..runtime.deadline import remaining_sec
from .dem_matrices import DemIsomorphismLimitError

# Odd multipliers of the syndrome lookup hash; matches are compared exactly.
_HASH_MULTIPLIERS = np.array(
    [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93],
    dtype=np.uint64,
)
# Peak bytes per partial set: its columns, its syndrome, and the
# repeated, filtered and sorted copies one expansion holds at once.
_COPIES_PER_STATE = 4
# Working set of one expansion step; larger steps are split in halves.
_STEP_BYTES = 64 << 20
# The bit filter of the closing lookup takes at most this share of the
# budget; below `2**_MIN_FILTER_BITS` bits it is left out (it only skips
# lookups that would fail).
_FILTER_SHARE = 8
_MIN_FILTER_BITS = 10
# Rows of the span basis unpacked at once when the free-coordinate residues are built.
_RESIDUE_CHUNK_BYTES = 1 << 20


def _syndrome_hash(syndromes: np.ndarray) -> np.ndarray:
    words = int(syndromes.shape[1])
    if words == 1:
        return np.asarray(syndromes[:, 0] * _HASH_MULTIPLIERS[0])
    if words == 2:
        return np.asarray(syndromes[:, 0] * _HASH_MULTIPLIERS[0] + syndromes[:, 1] * _HASH_MULTIPLIERS[1])
    multipliers = np.resize(_HASH_MULTIPLIERS, words)
    return np.asarray((syndromes * multipliers).sum(axis=1, dtype=np.uint64))


def _lowest_set_row(syndromes: np.ndarray) -> np.ndarray:
    """The lowest set bit of each nonzero packed row."""
    word = np.argmax(syndromes != 0, axis=1)
    value = syndromes[np.arange(syndromes.shape[0]), word]
    lowest = value & (~value + np.uint64(1))
    # Powers of two convert to float64 exactly.
    return np.asarray(64 * word.astype(np.int64) + (np.frexp(lowest.astype(np.float64))[1] - 1))


def _unique_sorted_rows(columns: np.ndarray, width: int) -> np.ndarray:
    """Indices of the distinct rows of `columns` (each row sorted), in lexicographic order."""
    bits = max(1, int(width).bit_length())
    if int(columns.shape[1]) * bits <= 63:
        key = np.zeros(columns.shape[0], dtype=np.int64)
        for position in range(int(columns.shape[1])):
            key = (key << bits) | columns[:, position]
        _values, first = np.unique(key, return_index=True)
        return np.asarray(first)
    _rows, first = np.unique(columns, axis=0, return_index=True)
    return np.asarray(first)


def _expand(offsets: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each `i`, the pairs `(i, offsets[i] + t)` with `t < counts[i]`."""
    owner = np.repeat(np.arange(counts.size), counts)
    within = np.arange(owner.size) - np.repeat(np.cumsum(counts) - counts, counts)
    return owner, np.repeat(offsets, counts) + within


def _refuse(message: str) -> DemIsomorphismLimitError:
    return DemIsomorphismLimitError("max_bytes", message)


class CircuitClassScan:
    """The spanning circuit classes of one binary matrix, one size at a time.

    Circuits are reported over entities: a column index below the matrix
    width stands for that column, and `width + k` for parallel class `k`.

    Attributes:
        size: The size of the last class scanned (`0` before the first).
        dimension: The dimension of the span of the quotient classes kept so far.
        target: The dimension of the quotient kernel; the scan is complete at it.
        parallel_members: The columns of every parallel class, class by
            class, each class ascending; classes are ordered by their
            smallest column.
        parallel_offsets: Class `k` is `parallel_members[parallel_offsets[k]:parallel_offsets[k + 1]]`.
    """

    def __init__(self, rows: np.ndarray, *, max_bytes: int) -> None:
        """Index the columns of `rows` for the scan.

        Args:
            rows: Binary matrix (`uint8`) whose kernel is scanned; any row
                basis of the rowspace works, and sparse rows keep the scan fast.
            max_bytes: Cap on what the scan holds at once: its index, the
                circuits of the class being scanned and the working set of
                one expansion step (steps above `_STEP_BYTES` are split into
                halves).

        Raises:
            DemIsomorphismLimitError: The index alone would exceed `max_bytes`.
        """
        matrix = np.ascontiguousarray(rows, dtype=np.uint8)
        height, width = (int(value) for value in matrix.shape)
        self._max_bytes = int(max_bytes)
        # Peak of building the index: the transposed matrix, five copies of
        # the packed columns (packing, grouping and its sort), and five int64
        # entries per column, per nonzero and per row.
        index_estimate = height * width + 8 * (
            5 * width * ((height + 63) // 64) + 5 * width + 5 * int(np.count_nonzero(matrix)) + height + 1
        )
        if index_estimate > self._max_bytes:
            raise _refuse(f"the circuit scan index needs about {index_estimate} bytes; max_bytes={self._max_bytes}")
        columns = pack_rows(np.ascontiguousarray(matrix.T))
        weights = matrix.sum(axis=0, dtype=np.int64)
        nonzero = np.flatnonzero(weights > 0).astype(np.int64)
        quotient = np.ones(width, dtype=bool)
        hub_entity = np.zeros(0, dtype=np.int64)
        members = np.zeros(0, dtype=np.int64)
        offsets = np.zeros(1, dtype=np.int64)
        if nonzero.size:
            _values, group, sizes = np.unique(columns[nonzero], axis=0, return_inverse=True, return_counts=True)
            group = np.asarray(group).reshape(-1)
            first = np.full(sizes.size, width, dtype=np.int64)
            np.minimum.at(first, group, nonzero)
            hubs = np.flatnonzero(sizes > 1)
            hubs = hubs[np.argsort(first[hubs], kind="stable")]
            hub_of_group = np.full(sizes.size, -1, dtype=np.int64)
            hub_of_group[hubs] = np.arange(hubs.size)
            in_class = hub_of_group[group] >= 0
            member_hub = hub_of_group[group[in_class]]
            member_columns = nonzero[in_class]
            order = np.lexsort((member_columns, member_hub))
            members = member_columns[order]
            offsets = np.concatenate(([0], np.cumsum(np.bincount(member_hub, minlength=hubs.size)))).astype(np.int64)
            # A class stays in the quotient through its smallest column.
            quotient[member_columns] = False
            quotient[first[hubs]] = True
            hub_entity = first[hubs]
        self.parallel_members = members
        self.parallel_offsets = offsets
        kept = np.flatnonzero(quotient).astype(np.int64)
        self._entity = kept.copy()
        self._entity[np.searchsorted(kept, hub_entity)] = width + np.arange(hub_entity.size, dtype=np.int64)
        self._width = int(kept.size)
        self._syndromes = np.ascontiguousarray(columns[kept])
        del columns
        local = np.full(width, -1, dtype=np.int64)
        local[kept] = np.arange(kept.size, dtype=np.int64)
        row_index, column_index = np.nonzero(matrix)
        on_quotient = local[column_index] >= 0
        row_index, quotient_column = row_index[on_quotient].astype(np.int64), local[column_index[on_quotient]]
        del local, column_index, on_quotient
        # Row-major entries of the quotient: `_row_key` is `row * width + column`,
        # so the entries of a row after a column are one binary search away.
        self._row_column = quotient_column
        self._row_key = row_index * max(1, self._width) + quotient_column
        self._row_start = np.searchsorted(row_index, np.arange(height + 1)).astype(np.int64)
        del row_index
        self._max_column_weight = int(weights[kept].max()) if kept.size else 0
        self._zero_columns = np.flatnonzero(weights[kept] == 0).astype(np.int64)
        self._nonzero_columns = np.flatnonzero(weights[kept] > 0).astype(np.int64)
        hashes = _syndrome_hash(self._syndromes)
        self._hash_order = np.argsort(hashes, kind="stable")
        self._sorted_hashes = hashes[self._hash_order]
        self._words = (self._width + 63) // 64
        self._basis = np.zeros((0, self._words), dtype=LITTLE_U64)
        self._residue: np.ndarray | None = None
        self._class_bytes = 0
        self.size = 0
        self.dimension = 0
        self.target = self._width - gf2_rank(matrix)
        index_bytes = self._held_bytes()
        if index_bytes > self._max_bytes:
            raise _refuse(f"the circuit scan index needs {index_bytes} bytes; max_bytes={self._max_bytes}")
        # A bit table of the top hash bits rules out most partial sums that
        # equal no column before the exact lookup.
        filter_bits = max(16, int(self._width).bit_length() + 4)
        allowance = (self._max_bytes - index_bytes) // _FILTER_SHARE
        while filter_bits >= _MIN_FILTER_BITS and (1 << filter_bits) // 8 > allowance:
            filter_bits -= 1
        self._hash_filter: np.ndarray | None = None
        self._hash_shift = np.uint64(64 - max(filter_bits, 6))
        if filter_bits >= _MIN_FILTER_BITS:
            self._hash_filter = np.zeros((1 << filter_bits) // 64, dtype=np.uint64)
            slots = hashes >> self._hash_shift
            np.bitwise_or.at(self._hash_filter, slots >> np.uint64(6), np.uint64(1) << (slots & np.uint64(63)))

    def _held_bytes(self) -> int:
        """Bytes the scan holds between steps: its index, span, residues and the class being scanned."""
        held = [
            self.parallel_members,
            self.parallel_offsets,
            self._entity,
            self._syndromes,
            self._row_column,
            self._row_key,
            self._row_start,
            self._zero_columns,
            self._nonzero_columns,
            self._hash_order,
            self._sorted_hashes,
            self._basis,
            getattr(self, "_hash_filter", None),
            self._residue,
        ]
        return sum(int(array.nbytes) for array in held if array is not None) + self._class_bytes

    def _available_bytes(self) -> int:
        return self._max_bytes - self._held_bytes()

    def _require(self, extra: int, what: str) -> None:
        """Refuse before an allocation of `extra` bytes that would not fit beside what the scan holds."""
        held = self._held_bytes()
        if held + int(extra) > self._max_bytes:
            raise _refuse(f"{what} need {int(extra)} bytes beside {held} held; max_bytes={self._max_bytes}")

    @property
    def complete(self) -> bool:
        """Whether the classes kept so far span the quotient kernel."""
        return self.dimension == self.target

    def next_class(self) -> np.ndarray:
        """Scan the next circuit size of the quotient and keep the circuits outside the current span.

        Returns:
            The kept circuits of size `self.size` as rows of sorted entity
            indices (`int64`, shape `(count, size)`), in lexicographic
            order; empty once the scan is complete.

        Raises:
            DemIsomorphismLimitError: The circuits of this size, or one step
                of a single partial column set, would exceed `max_bytes`.
        """
        self.size += 1
        size = self.size
        if self.complete:
            return np.zeros((0, size), dtype=np.int64)
        self._class_bytes = 0
        if size == 1:
            found = self._zero_columns.reshape(-1, 1)
        else:
            parts = self._scan(self._nonzero_columns, size)
            # Joining and deduplicating hold two more copies of the class.
            self._require(2 * self._class_bytes, f"the circuits of size {size}")
            found = np.concatenate(parts) if parts else np.zeros((0, size), dtype=np.int64)
            del parts
            if found.shape[0]:
                found = found[_unique_sorted_rows(found, self._width)]
        if found.shape[0]:
            self._extend_span(found)
        self._class_bytes = 0
        entities = self._entity[found]
        entities.sort(axis=1)
        return entities[np.lexsort(entities.T[::-1])] if entities.shape[0] else entities

    def _state_bytes(self, size: int) -> int:
        return _COPIES_PER_STATE * 8 * (size + int(self._syndromes.shape[1]) + 2)

    def _split(
        self, total: int, columns: np.ndarray, syndromes: np.ndarray, size: int, step: str
    ) -> list[np.ndarray] | None:
        """Halve a step above `_STEP_BYTES`; `None` lets a step of one partial set run within the budget."""
        state_bytes = self._state_bytes(int(columns.shape[1]) + (step == "grow"))
        available = self._available_bytes()
        if total * state_bytes <= min(available, _STEP_BYTES):
            return None
        if columns.shape[0] == 1:
            if total * state_bytes <= available:
                return None
            raise _refuse(
                f"circuits of size {size} through columns {columns[0].tolist()} need about "
                f"{total * state_bytes} bytes of partial column sets beside {self._held_bytes()} held; "
                f"max_bytes={self._max_bytes}"
            )
        half = columns.shape[0] // 2
        step_function = self._grow if step == "grow" else self._close
        return [
            *step_function(columns[:half], syndromes[:half], size),
            *step_function(columns[half:], syndromes[half:], size),
        ]

    def _scan(self, first: np.ndarray, size: int) -> list[np.ndarray]:
        """Circuits of `size` whose smallest column is in `first`, outside the current span."""
        return self._grow(first.reshape(-1, 1), self._syndromes[first], size)

    def _grow(self, columns: np.ndarray, syndromes: np.ndarray, size: int) -> list[np.ndarray]:
        """Add one column to each partial set, then continue to the closing column."""
        count = int(columns.shape[1])
        if count == size - 1:
            return self._close(columns, syndromes, size)
        remaining_sec()
        lowest = _lowest_set_row(syndromes)
        # Later columns of the row: those after the smallest column of the set.
        start = np.searchsorted(self._row_key, lowest * max(1, self._width) + columns[:, 0], side="right")
        available = self._row_start[lowest + 1] - start
        split = self._split(int(available.sum()), columns, syndromes, size, "grow")
        if split is not None:
            return split
        owner, position = _expand(start, available)
        candidate = self._row_column[position]
        if count == 2:
            fresh = columns[owner, 1] != candidate
            owner, candidate = owner[fresh], candidate[fresh]
        elif count > 2:
            fresh = (columns[owner, 1:] != candidate[:, None]).all(axis=1)
            owner, candidate = owner[fresh], candidate[fresh]
        grown = syndromes[owner] ^ self._syndromes[candidate]
        if int(grown.shape[1]) == 1:
            flipped = bitwise_population_count(grown[:, 0]).astype(np.int64)
        else:
            flipped = bitwise_population_count(grown).sum(axis=1, dtype=np.int64)
        # The columns still to come flip every row the partial sum flips.
        keep = (flipped > 0) & (flipped <= (size - count - 1) * self._max_column_weight)
        if count + 2 == size and self._hash_filter is not None:
            slots = _syndrome_hash(grown) >> self._hash_shift
            keep &= ((self._hash_filter[slots >> np.uint64(6)] >> (slots & np.uint64(63))) & np.uint64(1)) != 0
        grown_columns = np.sort(np.concatenate((columns[owner[keep]], candidate[keep, None]), axis=1), axis=1)
        distinct = _unique_sorted_rows(grown_columns, self._width)
        next_columns = grown_columns[distinct]
        next_syndromes = grown[keep][distinct]
        del owner, position, candidate, grown, flipped, keep, grown_columns, distinct
        return self._grow(next_columns, next_syndromes, size)

    def _close(self, columns: np.ndarray, syndromes: np.ndarray, size: int) -> list[np.ndarray]:
        """Look up the column equal to each partial sum and keep the circuits outside the span."""
        remaining_sec()
        hashes = _syndrome_hash(syndromes)
        start = np.searchsorted(self._sorted_hashes, hashes, side="left")
        matches = np.searchsorted(self._sorted_hashes, hashes, side="right") - start
        split = self._split(int(matches.sum()), columns, syndromes, size, "close")
        if split is not None:
            return split
        owner, position = _expand(start, matches)
        last = self._hash_order[position]
        count = int(columns.shape[1])
        syndrome_match = (
            (self._syndromes[last, 0] == syndromes[owner, 0])
            if int(syndromes.shape[1]) == 1
            else (self._syndromes[last] == syndromes[owner]).all(axis=1)
        )
        if count == 1:
            closing = (last > columns[owner, 0]) & syndrome_match
        elif count == 2:
            closing = (last > columns[owner, 0]) & (columns[owner, 1] != last) & syndrome_match
        else:
            closing = (last > columns[owner, 0]) & (columns[owner, 1:] != last[:, None]).all(axis=1) & syndrome_match
        circuits = np.concatenate((columns[owner[closing]], last[closing, None]), axis=1)
        if self._residue is not None and circuits.shape[0]:
            residue = np.zeros((circuits.shape[0], int(self._residue.shape[1])), dtype=LITTLE_U64)
            for position_in_circuit in range(size):
                residue ^= self._residue[circuits[:, position_in_circuit]]
            circuits = circuits[residue.any(axis=1)]
        circuits.sort(axis=1)
        self._require(int(circuits.nbytes), f"the circuits of size {size} found so far")
        self._class_bytes += int(circuits.nbytes)
        return [circuits]

    def _extend_span(self, circuits: np.ndarray) -> None:
        """Add circuits to the kept span and refresh the free-coordinate residues of the membership test."""
        # The packed circuits and the reduction beside the basis.
        self._require(16 * (int(circuits.shape[0]) + int(self._basis.shape[0])) * self._words, "the span reduction")
        packed = np.zeros((circuits.shape[0], self._words), dtype=LITTLE_U64)
        rows = np.arange(circuits.shape[0])
        for position in range(int(circuits.shape[1])):
            column = circuits[:, position]
            packed[rows, column >> 6] |= np.uint64(1) << (column & 63).astype(np.uint64)
        work = np.concatenate((self._basis, packed))
        del packed
        rank, pivots = rref_packed_inplace(work, columns=self._width)
        self._basis = work[:rank].copy()
        del work
        self.dimension = rank
        self._residue = None
        if self.complete:
            # No later class is scanned, so no membership test is needed.
            return
        # A word is in the span exactly when the XOR of its columns' residues
        # is zero: a free column is its own unit vector, and pivot column p is
        # its reduced basis row with the pivot bit cleared. Every residue is
        # zero on the pivot coordinates, so only the free ones are stored.
        pivot_columns = np.asarray(pivots, dtype=np.int64)
        free_columns = np.setdiff1d(np.arange(self._width, dtype=np.int64), pivot_columns, assume_unique=True)
        free_words = (int(free_columns.size) + 63) // 64
        residue_bytes = 8 * self._width * free_words
        self._require(residue_bytes, "the span membership residues")
        residue = np.zeros((self._width, free_words), dtype=LITTLE_U64)
        unit = np.arange(free_columns.size, dtype=np.int64)
        residue[free_columns, unit >> 6] = np.uint64(1) << (unit & 63).astype(np.uint64)
        spare = self._available_bytes() - residue_bytes
        chunk = max(1, min(_RESIDUE_CHUNK_BYTES, spare) // (2 * max(1, self._width)))
        for begin in range(0, rank, chunk):
            dense = unpack_rows(self._basis[begin : begin + chunk], column_count=self._width)
            residue[pivot_columns[begin : begin + chunk]] = pack_rows(np.ascontiguousarray(dense[:, free_columns]))
        self._residue = residue
