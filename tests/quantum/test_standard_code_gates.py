"""One `find_code_gates` call on textbook codes: orders against known values, every gate row against an oracle.

The codes are built here from their definitions. The automorphism orders are
the known ones: by exhaustive enumeration for [[4,2,2]] and [[5,1,3]], and
|GL(3,2)| * 6 and |GL(4,2)| * 2^5 for the Steane and [[15,1,3]] codes. Every
returned row is then checked by `_gate_oracle`, which shares no code with the
library: Stim for the Clifford rows, a state vector for the diagonal ones.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from _gate_oracle import clifford_row_faults, css_stabilizers, diagonal_row_faults, moved_pauli, text_rows

import autkit

pytest.importorskip("stim")


def _nullspace(matrix: np.ndarray) -> np.ndarray:
    reduced = matrix.copy() % 2
    pivots: list[int] = []
    for column in range(reduced.shape[1]):
        pivot = next((r for r in range(len(pivots), len(reduced)) if reduced[r, column]), None)
        if pivot is None:
            continue
        reduced[[len(pivots), pivot]] = reduced[[pivot, len(pivots)]]
        for r in range(len(reduced)):
            if r != len(pivots) and reduced[r, column]:
                reduced[r] ^= reduced[len(pivots)]
        pivots.append(column)
    basis = []
    for free in (c for c in range(reduced.shape[1]) if c not in pivots):
        vector = np.zeros(reduced.shape[1], dtype=np.uint8)
        vector[free] = 1
        for r, column in enumerate(pivots):
            vector[column] = reduced[r, free]
        basis.append(vector)
    return np.array(basis, dtype=np.uint8)


def five_qubit() -> np.ndarray:
    """[[5,1,3]]: four cyclic shifts of XZZXI as `[X|Z]` rows."""
    rows = []
    for shift in range(4):
        word = ("XZZXI" * 2)[5 - shift : 10 - shift]
        rows.append([int(c == "X") for c in word] + [int(c == "Z") for c in word])
    return np.array(rows, dtype=np.uint8)


def steane() -> tuple[np.ndarray, np.ndarray]:
    checks = np.array([[(j >> b) & 1 for j in range(1, 8)] for b in range(3)], dtype=np.uint8)
    return checks, checks.copy()


def reed_muller_15() -> tuple[np.ndarray, np.ndarray]:
    """[[15,1,3]]: the X checks are the four coordinate functions on the nonzero points of F_2^4."""
    hx = np.array([[(j >> b) & 1 for j in range(1, 16)] for b in range(4)], dtype=np.uint8)
    return hx, _nullspace(np.vstack([hx, np.ones((1, 15), dtype=np.uint8)]))


def colour_666(distance: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The triangular 6.6.6 colour code: its face checks (X and Z alike) and the lattice point of each qubit.

    The points (i, j) with i, j >= 0 and i + j <= 3 (d - 1) / 2 of a triangular
    lattice are qubits, except those with i - j = 1 mod 3, which are face
    centres; a face holds its neighbours inside the triangle.
    """
    side = 3 * (distance - 1) // 2
    points = [(i, j) for i in range(side + 1) for j in range(side + 1 - i)]
    qubits = [point for point in points if (point[0] - point[1]) % 3 != 1]
    index = {point: q for q, point in enumerate(qubits)}
    checks = []
    for i, j in points:
        if (i - j) % 3 == 1:
            around = [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1), (i + 1, j - 1), (i - 1, j + 1)]
            checks.append([int(point in around) for point in qubits])
    assert all(point in index for point in qubits)
    return np.array(checks, dtype=np.uint8), qubits


def bivariate_bicycle_72() -> tuple[np.ndarray, np.ndarray]:
    """[[72,12,6]]: A = x^3 + y + y^2, B = y^3 + x + x^2 on Z_6 x Z_6, HX = [A | B], HZ = [B^T | A^T]."""

    def polynomial(terms: list[tuple[int, int]]) -> np.ndarray:
        total = np.zeros((36, 36), dtype=np.uint8)
        for i, j in terms:
            total ^= np.kron(
                np.roll(np.eye(6, dtype=np.uint8), i, axis=1), np.roll(np.eye(6, dtype=np.uint8), j, axis=1)
            )
        return total

    a, b = polynomial([(3, 0), (0, 1), (0, 2)]), polynomial([(0, 3), (1, 0), (2, 0)])
    return np.hstack([a, b]), np.hstack([b.T, a.T])


def brute_force_order(stabilizers: np.ndarray) -> int:
    """How many (qubit permutation, one of six axis maps per qubit) pairs keep the stabilizer group, signs aside."""
    n = stabilizers.shape[1] // 2
    letters = stabilizers[:, :n] + 2 * stabilizers[:, n:]  # 0 I, 1 X, 2 Z, 3 Y
    group = {0}
    for row in letters:
        group |= {sum((((g >> (2 * q)) & 3) ^ int(row[q])) << (2 * q) for q in range(n)) for g in group}
    member = np.zeros(4**n, dtype=bool)
    member[list(group)] = True
    axis_maps = np.array([(0, *image) for image in itertools.permutations((1, 2, 3))])  # the six maps of {X, Z, Y}
    choices = np.array(list(itertools.product(range(6), repeat=n)))  # one axis map per qubit
    weights = 4 ** np.arange(n)
    count = 0
    for permutation in itertools.permutations(range(n)):
        kept = np.ones(len(choices), dtype=bool)
        for row in letters:
            moved = row[list(permutation)]
            kept &= member[(axis_maps[choices, moved] * weights).sum(axis=1)]
        count += int(kept.sum())
    return count


def _checked_rows(result: dict, stabilizers: np.ndarray, hx: np.ndarray | None) -> int:
    """Check every returned row with the oracle; return how many were checked."""
    checked = 0
    logical_x = None
    for family in ("swap-transversal", "fold", "transversal-clifford"):
        block = result["gates"][family]
        lx, lz = text_rows(block["logical_basis"]["lx"]), text_rows(block["logical_basis"]["lz"])
        logical_x = lx
        for row in block["gates"]:
            faults = clifford_row_faults(row["physical_ops"], row["logical_ops"], stabilizers, lx, lz)
            assert faults == [], (row["id"], faults)
            checked += 1
    if hx is not None and hx.shape[1] <= 20:
        assert logical_x is not None
        for row in result["gates"]["diagonal"]["gates"]:
            faults = diagonal_row_faults(row["physical_ops"], row["logical_ops"], hx, logical_x[:, : hx.shape[1]])
            assert faults == [], (row["id"], faults)
            checked += 1
    return checked


def _summary(result: dict) -> dict[str, object]:
    gates = result["gates"]
    return {
        "order": result["automorphisms"]["order_int"],
        "scope": result["automorphisms"]["group_scope"],
        "transversal": (gates["transversal-clifford"]["order"], gates["transversal-clifford"]["logical_order"]),
        "fold": gates["fold"]["logical_group_order"],
    }


def test_the_oracle_tells_a_logical_gate_from_its_inverse() -> None:
    """The [[15,1,3]] facts the checks rest on: bare S layers act as S-dagger, and as the identity on a check."""
    hx, hz = reed_muller_15()
    stabilizers = css_stabilizers(hx, hz)
    lx = np.concatenate([np.ones(15, dtype=np.uint8), np.zeros(15, dtype=np.uint8)])[None, :]
    odd = next(word for word in _nullspace(hx) if word.sum() % 2)
    lz = np.concatenate([np.zeros(15, dtype=np.uint8), odd])[None, :]
    check = np.flatnonzero(hx[0])  # eight qubits
    supports = {
        "every qubit": (list(range(15)), "sdg"),
        "a weight-7 logical X": ([q for q in range(15) if q not in check], "sdg"),
        "a weight-8 X check": (check.tolist(), None),
    }
    for where, (qubits, action) in supports.items():
        layer = [("s", q) for q in qubits]
        stated = [] if action is None else [(action, 0)]
        assert clifford_row_faults(layer, stated, stabilizers, lx, lz) == [], where
        other = [("s", 0)] if action == "sdg" else [("z", 0)]
        assert clifford_row_faults(layer, other, stabilizers, lx, lz) == ["logical X0 is mapped with the other sign"], (
            where
        )
        diagonal = diagonal_row_faults(layer, stated, hx, lx[:, :15])
        assert diagonal == [] and diagonal_row_faults(layer, [("s", 0)], hx, lx[:, :15]) != [], where
    # A layer that is no automorphism, and one that breaks a sign.
    assert "check 0 leaves the stabilizer group" in clifford_row_faults([("s", 0)], [], stabilizers, lx, lz)
    assert clifford_row_faults([("x", 0)], [], stabilizers, lx, lz) != []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("[[4,2,2]]", {"order": 144, "scope": "full-code-group", "transversal": ("6", "6"), "fold": "720"}),
        ("[[5,1,3]]", {"order": 360, "scope": "full-code-group", "transversal": ("3", "3"), "fold": "1"}),
        ("Steane", {"order": 1008, "scope": "full-code-group", "transversal": ("6", "6"), "fold": "6"}),
        ("[[15,1,3]]", {"order": 645120, "scope": "full-code-group", "transversal": ("32", "2"), "fold": "2"}),
        ("colour [[19,1,5]]", {"order": 248832, "scope": "full-code-group", "transversal": ("6", "6"), "fold": "6"}),
    ],
)
def test_one_call_finds_the_known_gates_of_a_textbook_code(name: str, expected: dict[str, object]) -> None:
    hx = None
    if name == "[[5,1,3]]":
        stabilizers = five_qubit()
        result = autkit.find_code_gates(stabilizers, kind="qpcm")
        assert result["families"] == ["swap-transversal", "fold", "transversal-clifford"]
        assert brute_force_order(stabilizers) == 360
    else:
        if name == "[[4,2,2]]":
            hx = hz = np.ones((1, 4), dtype=np.uint8)
            assert brute_force_order(css_stabilizers(hx, hz)) == 144
        elif name == "Steane":
            hx, hz = steane()
        elif name == "[[15,1,3]]":
            hx, hz = reed_muller_15()
        else:
            hx = hz = colour_666(5)[0]
        stabilizers = css_stabilizers(hx, hz)
        result = autkit.find_code_gates((hx, hz))
        assert result["families"] == ["swap-transversal", "fold", "transversal-clifford", "diagonal"]
    assert result["status"] == "ok" and result["errors"] == {} and result["warnings"] == []
    assert _summary(result) == expected
    # The three families that come from the automorphism group carry its scope.
    assert {result["gates"][f]["group_scope"] for f in result["families"][:3]} == {"full-code-group"}
    assert _checked_rows(result, stabilizers, hx) == sum(block["count"] for block in result["gates"].values())

    if name == "[[15,1,3]]":
        # Qubit-fixing automorphisms: S on the supports of the 32 words of the punctured Reed-Muller code
        # RM(1,4); they act as the identity or as S, so the logical order is 2. T is found at level 3.
        levels = [level["logical_actions"] for level in result["gates"]["diagonal"]["levels"]]
        assert levels == [["Z[0]"], ["S[0]"], ["T[0]"]]
        # A bare S layer is the identity or S-dagger: a row that states S carries a Pauli (a logical Z) before
        # its S layer, and a row that states the identity carries none.
        for row in result["gates"]["transversal-clifford"]["gates"]:
            assert row["logical_ops"] in ([], [["s", 0]]), row["id"]
            assert ("1" in row["physical_pauli_correction"]) == (row["logical_ops"] == [["s", 0]]), row["id"]
    if name == "colour [[19,1,5]]":
        # The rotation of the triangle of side s = 6, (i, j) -> (j, s - i - j), is an automorphism.
        sympy = pytest.importorskip("sympy.combinatorics")
        _checks, qubits = colour_666(5)
        index = {point: q for q, point in enumerate(qubits)}
        group = sympy.PermutationGroup([sympy.Permutation(list(g)) for g in result["automorphisms"]["generators"]])
        assert group.order() == 248832
        rotated = [index[(j, 6 - i - j)] for i, j in qubits]
        assert group.contains(sympy.Permutation([block * 19 + q for block in range(3) for q in rotated]))


def test_a_generator_lists_images_and_a_gate_row_lists_sources() -> None:
    """Two permutation conventions meet in one gate result, and each names the same gate.

    An automorphism generator `g` is an image array: column `c` of the tripled
    layout `[X|Z|X+Z]` goes to column `g[c]`, so qubit `j` goes to qubit
    `g[j] % n`. The `qubit_permutation` `p` of its gate row is a source array:
    qubit `i` receives the state of qubit `p[i]`. Hence `p[g[j] % n] == j`.
    """
    pytest.importorskip("stim")
    stabilizers = five_qubit()
    n = 5
    result = autkit.find_code_gates(stabilizers, kind="qpcm", families=("swap-transversal",))
    generators = result["automorphisms"]["generators"]
    rows = result["gates"]["swap-transversal"]["gates"]
    assert [row["id"] for row in rows] == [f"swap-transversal:{i}" for i in range(len(generators))]
    told_apart = 0
    for row in rows:
        g = generators[int(row["id"].split(":")[1])]  # the id carries the generator's index
        image = [g[j] % n for j in range(n)]
        sources = row["qubit_permutation"]
        assert [sources[image[j]] for j in range(n)] == list(range(n)), row["id"]
        assert sources == np.argsort(image).tolist(), row["id"]
        told_apart += sources != image
        # The circuit does what both arrays say: the Paulis of qubit j end on qubit g[j] % n. Column block X
        # of the layout records anticommutation with Z, block Z with X and block X+Z with Y, and each block
        # of qubit j goes to the block of the Pauli its own becomes.
        for (block, letter), j in itertools.product(enumerate("ZXY"), range(n)):
            ((qubit, became),) = moved_pauli(row["physical_ops"], n, j, letter)
            assert qubit == image[j] and "ZXY".index(became) == g[block * n + j] // n, (row["id"], j, letter)
    assert told_apart >= 2  # [[5,1,3]] has generators that are not involutions, where the two arrays differ

    # NumPy indexing is the source convention: `apply_automorphism` moves column c to g[c], which is M[:, argsort(g)].
    g = np.asarray(generators[0])
    assert not np.array_equal(g, np.argsort(g))
    tripled = np.hstack([stabilizers[:, :n], stabilizers[:, n:], stabilizers[:, :n] ^ stabilizers[:, n:]])
    moved = autkit.advanced.apply_automorphism(tripled, g)
    assert np.array_equal(moved[:, g], tripled) and np.array_equal(moved, tripled[:, np.argsort(g)])

    # Generators passed in are image arrays as well: the logical action of the qubit permutation that sends
    # 0 -> 1 -> 2 -> 0 on [[4,2,2]] is that of the operators moved the same way, not of its inverse.
    hx = hz = np.ones((1, 4), dtype=np.uint8)
    cycle = np.array([1, 2, 0, 3])
    group = autkit.find_logical_group((hx, hz), automorphisms=np.array([np.concatenate([cycle, 4 + cycle, 8 + cycle])]))
    basis = np.vstack([text_rows(group["logical_basis"]["lx"]), text_rows(group["logical_basis"]["lz"])])

    def action(image: np.ndarray) -> np.ndarray:
        """Row a: the logical basis coefficients (X then Z) of basis operator a with qubit j moved to image[j]."""
        moved = np.zeros_like(basis)
        moved[:, image], moved[:, 4 + image] = basis[:, :4], basis[:, 4:]
        dual = np.vstack([basis[2:], basis[:2]])  # the coefficient of a basis operator is the product with its partner
        return (moved[:, :4] @ dual[:, 4:].T + moved[:, 4:] @ dual[:, :4].T) % 2

    stated = np.asarray(group["logical_actions"][0]["uact"])
    assert np.array_equal(stated, action(cycle)) and not np.array_equal(stated, action(np.argsort(cycle)))


@pytest.mark.medium
def test_one_call_finds_verified_gates_of_a_bivariate_bicycle_code() -> None:
    hx, hz = bivariate_bicycle_72()
    result = autkit.find_code_gates((hx, hz))
    assert result["status"] == "ok" and (result["code"]["n"], result["code"]["k"]) == (72, 12)
    assert _summary(result)["order"] == 864 and _summary(result)["scope"] == "full-code-group"
    # No product of single-qubit Cliffords is a gate of this code; its fold layers are.
    assert _summary(result)["transversal"] == ("1", "1") and result["gates"]["transversal-clifford"]["count"] == 0
    assert result["gates"]["fold"]["count"] > 0 and result["gates"]["fold"]["derived_search_complete"] is True
    assert _checked_rows(result, css_stabilizers(hx, hz), hx) == 5 + result["gates"]["fold"]["count"]


def test_a_stabilizer_state_and_bad_input_are_handled_in_the_same_call() -> None:
    bell = autkit.find_code_gates([[1, 1, 0, 0], [0, 0, 1, 1]], kind="qpcm")
    assert bell["status"] == "ok" and bell["code"]["k"] == 0 and bell["automorphisms"]["order_int"] == 12
    assert _checked_rows(bell, np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8), None) == 6

    refusals = [
        (
            lambda: autkit.find_code_gates([[1, 0, 0, 0], [0, 0, 1, 0]], kind="qpcm"),
            ValueError,
            "stabilizers must commute",
        ),
        (lambda: autkit.find_code_gates(([[1, 1, 0]], [[1, 0, 0]])), ValueError, "CSS stabilizers must commute"),
        (lambda: autkit.find_code_gates([[1, 0, 1]], kind="qpcm"), ValueError, "even number of columns"),
        (lambda: autkit.find_code_gates([[1, 1, 0, 0]]), ValueError, "kind='auto' is ambiguous.*'qpcm' for"),
        (lambda: autkit.find_code_gates([[1, 1, 1, 1]], kind="classical"), ValueError, "CSS or symplectic code"),
        (lambda: autkit.find_code_gates("codes/no-such-family/case"), FileNotFoundError, "no code directory or matrix"),
        (
            lambda: autkit.find_code_gates(([[1, 1, 1, 1]], [[1, 1, 1, 1]]), families="transversal"),
            ValueError,
            "choose",
        ),
    ]
    for call, error, message in refusals:
        with pytest.raises(error, match=message):
            call()
