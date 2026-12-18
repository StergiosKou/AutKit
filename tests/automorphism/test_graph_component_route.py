"""The decomposed graph route answers for the graph that was requested, checked against brute force.

The oracle enumerates every column permutation of a small code: a permutation is in the code group when it maps
the rowspace onto itself, and in a constraint's group when it also maps the constraint's column blocks onto blocks
(with the blocks' positions kept in order under `ii_oriented_pair_edges`).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from autkit._finder.graph import find_graph_automorphisms
from autkit.automorphism.result_normalization import _normalize_automorphisms

# Columns each constraint joins into one block: `none` keeps them apart, the `ii_*` constraints pair column `i` with
# `i + n/2` and the `iii_*` constraints join `i`, `i + n/3` and `i + 2n/3`.
_CONSTRAINT_BLOCKS = {
    "none": 1,
    "ii_pair_edges": 2,
    "ii_oriented_pair_edges": 2,
    "iii_triplet_edges": 3,
    "iii_wreath": 3,
}


def _rowspace_keys(matrix: np.ndarray) -> set[int]:
    rows = [int("".join(map(str, row[::-1])), 2) for row in np.asarray(matrix, dtype=np.int64) % 2]
    words = {0}
    for row in rows:
        words |= {word ^ row for word in words}
    return words


def _code_permutations(matrix: np.ndarray) -> np.ndarray:
    """Every column permutation that maps the rowspace of `matrix` onto itself."""
    cols = int(matrix.shape[1])
    words = _rowspace_keys(matrix)
    perms = np.asarray(list(itertools.permutations(range(cols))), dtype=np.int64)
    weights = np.int64(1) << np.arange(cols, dtype=np.int64)
    keep = np.ones(len(perms), dtype=bool)
    for row in np.asarray(matrix, dtype=np.int64) % 2:
        image = np.zeros((len(perms), cols), dtype=np.int64)
        np.put_along_axis(image, perms, np.broadcast_to(row, image.shape), axis=1)  # column c moves to perm[c]
        keys = image @ weights
        keep &= np.isin(keys, np.fromiter(words, dtype=np.int64))
    return perms[keep]


def _keeps_blocks(perms: np.ndarray, blocks: int, *, oriented: bool) -> np.ndarray:
    """Which permutations map the constraint's column blocks onto blocks (in order when `oriented`)."""
    if blocks == 1:
        return np.ones(len(perms), dtype=bool)
    width = perms.shape[1] // blocks
    qubit = perms % width
    keep = np.all(qubit.reshape(len(perms), blocks, width) == qubit[:, None, :width], axis=1).all(axis=1)
    if oriented:
        layer = perms // width
        keep &= np.all(layer == np.repeat(np.arange(blocks), width)[None, :], axis=1)
    return keep


def _group_order(matrix: np.ndarray, constraint: str, tb: int = 1) -> int:
    """The order of the requested graph's group: code permutations keeping the `tb` blocks and the constraint's."""
    perms = _code_permutations(matrix)
    keep = _keeps_blocks(perms, tb, oriented=False)
    keep &= _keeps_blocks(perms, _CONSTRAINT_BLOCKS[constraint], oriented="oriented" in constraint)
    return int(np.count_nonzero(keep))


def test_the_oracle_counts_known_groups():
    assert _group_order(np.eye(4, dtype=np.int8), "none") == 24
    assert _group_order(np.eye(4, dtype=np.int8), "ii_pair_edges") == 8
    assert _group_order(np.eye(4, dtype=np.int8), "ii_oriented_pair_edges") == 2
    hamming = np.array([[1, 1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 1, 0], [0, 1, 0, 1, 0, 1, 1]], dtype=np.int8)
    assert _group_order(hamming, "none") == 168


@pytest.mark.parametrize(
    "rows, engine_options, expected",
    [
        # Check nodes fix the defining rows 100, 110, 001: only the identity, though the code is all of F2^3.
        ([[1, 0, 0], [1, 1, 0], [0, 0, 1]], {"include_check_nodes": True}, 1),
        # Without support nodes the graph of 11000, 00111 has no edges: every permutation of five columns.
        ([[1, 1, 0, 0, 0], [0, 0, 1, 1, 1]], {"include_support_nodes": False}, math.factorial(5)),
    ],
)
@pytest.mark.parametrize("nauty_mode", ["traces", "dense"])
def test_decompose_runs_the_requested_graph(rows, engine_options, expected, nauty_mode):
    """A split code with options that change the graph gives the whole graph's group, never the components'."""
    matrix = np.array(rows, dtype=np.int8)
    whole = find_graph_automorphisms(matrix, nauty_mode=nauty_mode, engine_options=engine_options)
    split = find_graph_automorphisms(matrix, decompose=True, nauty_mode=nauty_mode, engine_options=engine_options)
    assert whole["order"] == split["order"] == str(expected)
    assert split["complete_code_automorphism_result"] is False
    assert "complete_scoped_graph_automorphism_result" not in split
    assert split["direct_sum"]["applied"] is False and "the whole code runs" in split["direct_sum"]["reason"]


def test_decompose_keeps_a_support_cap_and_uncaptured_generators():
    matrix = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 1]], dtype=np.int8)
    capped = find_graph_automorphisms(matrix, decompose=True, engine_options={"max_support_nodes": 1})
    assert capped["direct_sum"]["applied"] is False and capped["complete_code_automorphism_result"] is False
    uncaptured = find_graph_automorphisms(
        np.eye(4, dtype=np.int8), decompose=True, engine_options={"capture_generators": False}
    )
    assert uncaptured["generators"] == [] and uncaptured["direct_sum"]["applied"] is False
    assert uncaptured["generator_capture_complete"] is False and uncaptured["returned_generator_order_exact"] is False


def test_the_facade_gives_the_same_answer_split_or_whole():
    import autkit

    matrix = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 1]], dtype=np.uint8)
    for backend in ("traces", "nauty"):
        results = [
            autkit.find_code_automorphisms(
                matrix,
                kind="classical",
                backend=backend,
                decompose=decompose,
                engine_options={"include_support_nodes": False},
                threads=1,
            )["automorphisms"]
            for decompose in (True, False)
        ]
        assert [block["order"] for block in results] == [None, None]  # the edgeless graph's maps fail the code
        assert [block["group_scope"] for block in results] == [None, None]


@pytest.mark.parametrize(
    "matrix, tb, constraint",
    [
        (np.eye(4, dtype=np.int8), 1, "ii_pair_edges"),
        (np.eye(4, dtype=np.int8), 1, "ii_oriented_pair_edges"),
        (np.eye(6, dtype=np.int8), 1, "iii_triplet_edges"),
        (np.eye(6, dtype=np.int8)[:4], 2, "iii_triplet_edges"),
        (np.array([[1, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 1]], dtype=np.int8), 3, "ii_pair_edges"),
    ],
)
@pytest.mark.parametrize("nauty_mode", ["traces", "dense"])
def test_decompose_keeps_the_constraint_partition(matrix, tb, constraint, nauty_mode):
    """A constraint that joins columns other than the layout's blocks gives its own group, split or not.

    On I4 the pairs {0, 2} and {1, 3} leave 8 of the 24 permutations; the component route must not report 24 as the
    complete scoped group. At tb > 1 the graph keeps both the layout's blocks and the constraint's.
    """
    expected = _group_order(matrix, constraint, tb)
    for decompose in (False, True):
        result = find_graph_automorphisms(
            matrix, tb=tb, constraint_group=constraint, decompose=decompose, nauty_mode=nauty_mode
        )
        assert result["order"] == str(expected)
        assert result["complete_code_automorphism_result"] is False
    assert result["direct_sum"]["applied"] is False and constraint in result["direct_sum"]["reason"]
    assert "complete_scoped_graph_automorphism_result" not in result


_RETURNED_GENERATOR_FIELDS = (
    "generators",
    "generators_truncated",
    "generator_capture_complete",
    "returned_generator_order_exact",
)


@pytest.mark.parametrize("decompose", [False, True])
def test_a_generator_cap_restates_the_returned_generators(decompose):
    """A list cut to `max_generators` says so in every field that describes it; the found order stays on its own.

    `max_generators=0` must not report no generators with `generators_truncated=True` beside a complete capture and
    an order exact for the returned generators.
    """
    eye = np.eye(4, dtype=np.int8)
    cut = find_graph_automorphisms(eye, decompose=decompose, max_generators=0)
    uncaptured = find_graph_automorphisms(eye, decompose=decompose, engine_options={"capture_generators": False})
    assert {key: cut[key] for key in _RETURNED_GENERATOR_FIELDS} == {
        key: uncaptured[key] for key in _RETURNED_GENERATOR_FIELDS
    }
    assert cut["generator_count"] == 0 and cut["returned_generator_order_exact"] is False
    assert cut["order"] == cut["generators_found_order"] == str(_group_order(eye, "none")) == "24"
    assert cut["generators_found"] >= 1
    if decompose:
        assert cut["direct_sum"]["isomorphism_classes_certified"] is False
    certificate = _normalize_automorphisms(cut)["certificate"]
    assert certificate["full_code_automorphism_certified"] is False
    assert certificate["generators_truncated"] is True and certificate["returned_generator_order_exact"] is False


def _sweep_codes(seed: int = 2026) -> list[tuple[np.ndarray, int]]:
    """Small codes (at most 8 columns) in each layout, biased toward direct sums, repeated components and zero
    columns, where the component route runs."""
    rng = np.random.default_rng(seed)

    def scatter(blocks: list[np.ndarray], cols: int) -> np.ndarray:
        rows = sum(block.shape[0] for block in blocks)
        out = np.zeros((rows, cols), dtype=np.int8)
        order = rng.permutation(cols)
        row = col = 0
        for block in blocks:
            out[row : row + block.shape[0], order[col : col + block.shape[1]]] = block
            row += block.shape[0]
            col += block.shape[1]
        return out

    codes: list[tuple[np.ndarray, int]] = []
    for cols in (3, 4, 5, 6, 7, 8):
        codes.append((rng.integers(0, 2, (int(rng.integers(1, cols)), cols), dtype=np.int8), 1))
        left = int(rng.integers(1, cols))
        parts = [rng.integers(0, 2, (int(rng.integers(1, left + 1)), left), dtype=np.int8)]
        parts.append(rng.integers(0, 2, (int(rng.integers(1, cols - left + 1)), cols - left), dtype=np.int8))
        codes.append((scatter(parts, cols), 1))
        if cols >= 4:
            twin = rng.integers(0, 2, (1, 2), dtype=np.int8) | np.array([[1, 0]], dtype=np.int8)
            codes.append((scatter([twin, twin] + ([twin] if cols >= 6 else []), cols), 1))
    for qubits in (2, 3, 4):
        x, z = (rng.integers(0, 2, (2, qubits), dtype=np.int8) for _ in range(2))
        codes.append((np.hstack([x, z]), 2))
        # Two copies of a one-qubit code and a free qubit: a direct sum with a repeated component.
        lone = np.zeros((2, 2 * qubits), dtype=np.int8)
        lone[0, 0] = lone[0, qubits] = lone[1, 1] = lone[1, qubits + 1] = 1
        codes.append((lone, 2))
    for x, z in (([[1, 0]], [[0, 1]]), ([[1, 1]], [[0, 0]]), ([[1, 0], [0, 1]], [[1, 0], [0, 0]])):
        x, z = np.array(x, dtype=np.int8), np.array(z, dtype=np.int8)
        codes.append((np.hstack([x, z, x ^ z]), 3))
    return codes


def _constraints(cols: int, tb: int) -> list[str]:
    layout = {1: ["none"], 2: ["ii_pair_edges", "ii_oriented_pair_edges"], 3: ["iii_triplet_edges", "iii_wreath"]}[tb]
    extra = [name for name in ("ii_pair_edges", "ii_oriented_pair_edges") if cols % 2 == 0 and tb != 2]
    extra += [name for name in ("iii_triplet_edges", "iii_wreath") if cols % 3 == 0 and tb != 3]
    return layout + extra


_CONSTRUCTIONS = (
    {},
    {"include_check_nodes": True},
    {"include_support_nodes": False},
    {"max_support_nodes": 1},
    {"capture_generators": False},
    # Forwarded to every graph the route builds, split or whole.
    {"dedup_supports": False},
    {"validate_generators": False},
)


@pytest.mark.medium
def test_every_complete_graph_result_has_the_brute_force_order():
    """Random small codes, every constraint and construction option, split or whole, on Traces and dense nauty:
    an order the result calls complete (the code group, the scoped graph group or the certificate) is the order of
    the requested group counted by brute force."""
    complete: dict[tuple[int, bool], int] = {}
    for matrix, tb in _sweep_codes():
        for constraint in _constraints(matrix.shape[1], tb):
            expected = _group_order(matrix, constraint, tb)
            for options, decompose, nauty_mode, method in itertools.product(
                _CONSTRUCTIONS, (False, True), ("traces", "dense"), (None, "none")
            ):
                try:
                    result = find_graph_automorphisms(
                        matrix,
                        tb=tb,
                        constraint_group=constraint,
                        decompose=decompose,
                        nauty_mode=nauty_mode,
                        low_weight_method=method,
                        engine_options=options,
                        threads=1,
                    )
                except ValueError:
                    continue  # a refused combination (check nodes on rows that need auxiliary codewords, say)
                case = (matrix.tolist(), tb, constraint, options, decompose, nauty_mode, method)
                claims = [
                    result.get("complete_code_automorphism_result") is True,
                    result.get("complete_scoped_graph_automorphism_result") is True,
                    _normalize_automorphisms(result)["certificate"]["full_code_automorphism_certified"] is True,
                ]
                if claims[0] or claims[2]:
                    assert _CONSTRAINT_BLOCKS[constraint] == tb, case
                if any(claims):
                    assert result["order"] == str(expected), case
                    split = (result.get("direct_sum") or {}).get("applied") is True
                    complete[tb, split] = complete.get((tb, split), 0) + 1
    # Not vacuous: every layout has complete results from the component route and from the whole graph.
    assert all(complete.get((tb, split), 0) > 0 for tb in (1, 2, 3) for split in (False, True)), complete


@pytest.mark.medium
def test_every_certified_facade_result_has_the_brute_force_order():
    """The same codes through `find_code_automorphisms` on every backend: a certified group is the code's group."""
    import autkit

    certified: dict[tuple[str, bool], int] = {}
    for matrix, tb in _sweep_codes():
        if tb != 1:
            continue
        expected = _group_order(matrix, "none")
        for backend, decompose, method in itertools.product(
            ("desauto", "traces", "nauty"), (False, True), (None, "none")
        ):
            result = autkit.find_code_automorphisms(
                matrix, kind="classical", backend=backend, decompose=decompose, low_weight_method=method, threads=1
            )
            block = result["automorphisms"]
            if block["certificate"]["full_code_automorphism_certified"] is True:
                assert block["order"] == str(expected), (matrix.tolist(), backend, decompose, method)
                certified[backend, decompose] = certified.get((backend, decompose), 0) + 1
    assert all(
        certified.get((backend, decompose), 0) > 0
        for backend in ("desauto", "traces", "nauty")
        for decompose in (False, True)
    ), certified


def _stabilizer_codes(seed: int = 7) -> list[np.ndarray]:
    """Random commuting independent `[X|Z]` rows on two to four qubits, and a direct sum with a repeated component."""
    rng = np.random.default_rng(seed)
    codes = []
    for qubits in (2, 3, 3, 4, 4):
        rows: list[np.ndarray] = []
        for _ in range(40):
            row = rng.integers(0, 2, 2 * qubits, dtype=np.int8)
            commutes = all(
                (int(row[:qubits] @ other[qubits:]) + int(row[qubits:] @ other[:qubits])) % 2 == 0 for other in rows
            )
            candidate = np.array([*rows, row], dtype=np.int8)
            if row.any() and commutes and np.linalg.matrix_rank(candidate) == len(candidate):
                rows.append(row)  # rank over the reals bounds GF(2) rank only from above; the facade checks
            if len(rows) == qubits - 1:
                break
        codes.append(np.array(rows, dtype=np.int8).reshape(-1, 2 * qubits))
    pair = np.zeros((2, 8), dtype=np.int8)  # X0 X1 and Z2 Z3 on four qubits: two copies of a two-qubit code
    pair[0, [0, 1]] = pair[1, [4 + 2, 4 + 3]] = 1
    codes.append(pair)
    return codes


@pytest.mark.medium
def test_every_restricted_whole_group_has_the_brute_force_order():
    """`complete-two-block-group` and `complete-qubit-permutation-group` on every backend that takes the encoding:
    the order is the brute-force count of the action's group."""
    import autkit

    proved: dict[str, int] = {}
    for rows in _stabilizer_codes():
        for encoding, constraint, backends in (
            ("two_block", "ii_pair_edges", ("desauto", "traces", "nauty")),
            ("qubit_permutation", "ii_oriented_pair_edges", ("traces", "nauty")),
        ):
            expected = _group_order(rows, constraint, 2)
            for backend, decompose in itertools.product(backends, (False, True)):
                try:
                    result = autkit.find_code_automorphisms(
                        rows, kind="qpcm", backend=backend, search_encoding=encoding, decompose=decompose, threads=1
                    )
                except ValueError:
                    continue  # rows the facade refuses (dependent over GF(2), say)
                block = result["automorphisms"]
                if block["certificate"]["scope"] == f"complete-{encoding.replace('_', '-')}-group":
                    assert block["order"] == str(expected), (rows.tolist(), encoding, backend, decompose)
                    proved[encoding] = proved.get(encoding, 0) + 1
    assert proved.get("two_block", 0) > 0 and proved.get("qubit_permutation", 0) > 0, proved
