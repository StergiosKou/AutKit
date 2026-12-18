"""The fold-gate benchmark: its sign convention, its checks and the generators it saves."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarking import bench_fold_gates as fold

pytest.importorskip("stim")
pytest.importorskip("sympy")

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "gates"
# Tracked reference files a test reproduces byte for byte (the whole set is rewritten by a full bench_fold_gates run).
REPRODUCED = ("css_4_2_2", "surface_13_1_3", "toric_18_2_3")


def _rows(directory: Path) -> dict[str, dict]:
    return {row["code"]: row for row in json.loads((directory / "results.json").read_text())["rows"]}


def _steane_checker() -> fold.Checker:
    hx, hz = fold.steane()
    ones, zeros = np.ones(7, dtype=np.uint8), np.zeros(7, dtype=np.uint8)
    return fold.Checker(
        fold._stabilizer_rows((hx, hz), "css"), np.concatenate([ones, zeros])[None], np.concatenate([zeros, ones])[None]
    )


def _action(checker: fold.Checker, ops: list[tuple]) -> dict:
    return checker.action(fold._stim().Tableau.from_circuit(fold._ops_circuit(ops, checker.n)))


def test_the_three_reed_muller_phase_facts_hold() -> None:
    """S on a weight-7 logical-X support and on all 15 qubits is logical S-dagger; on an X check, the identity."""
    assert fold.calibrate() == []


def test_the_signs_tell_s_from_s_dagger() -> None:
    """S on the seven Steane qubits is logical S-dagger (i^7 = -i) and S-dagger on them is logical S: the two
    have one symplectic matrix and differ in the sign of the image of X."""
    checker = _steane_checker()
    s_all = _action(checker, [("s", q) for q in range(7)])
    sdg_all = _action(checker, [("sdg", q) for q in range(7)])
    assert s_all["symplectic"].tolist() == sdg_all["symplectic"].tolist() == [[1, 1], [0, 1]]
    assert (s_all["signs"], sdg_all["signs"]) == ([1, 0], [0, 0])


def test_a_gate_that_breaks_a_stabilizer_or_a_sign_is_reported() -> None:
    checker = _steane_checker()
    assert _action(checker, [("s", 0)]) == {"stabilizer_preserved": False}  # not a stabilizer at all
    assert _action(checker, [("z", 0)]) == {"stabilizer_preserved": False}  # a stabilizer with sign -1
    physical = {"kind": "automorphism", "pauli_correction": "I" * 7, "single_qubit_cliffords": ["H"] * 7}
    physical["qubit_permutation"] = list(range(7))
    wrong = (np.eye(2, dtype=np.uint8), [0, 0])
    _, problems = fold.check_generator(checker, "h", physical, exported_ops=[("s", 0)], stated=wrong)
    assert len(problems) == 2 and "exported circuit" in problems[0] and "logical matrix" in problems[1]


@pytest.mark.parametrize("shape", [(3, 5), (4, 8), (2, 13), (300, 300)])
def test_a_packed_matrix_reads_back(shape: tuple[int, int]) -> None:
    matrix = np.random.default_rng(shape[0]).integers(0, 2, size=shape, dtype=np.uint8)
    record = fold.pack_matrix(matrix)
    assert record["encoding"] == ("hex-rows" if matrix.size <= fold.HEX_MATRIX_MAX_BITS else "zlib-base64")
    assert np.array_equal(fold.unpack_matrix(json.loads(json.dumps(record))), matrix)


def test_the_colour_code_has_distance_five() -> None:
    """The lattice construction gives the [[19,1,5]] code: nine faces, and no logical operator below weight 5."""
    hx, hz = fold.triangular_colour(5)
    assert hx.shape == (9, 19) and sorted(hx.sum(axis=1).tolist()) == [4] * 6 + [6] * 3
    assert not ((hx @ hz.T) % 2).any()
    checker_rows = fold._stabilizer_rows((hx, hz), "css")
    basis: dict[int, int] = {}
    for row in hx:  # echelon form of the X checks, as integers
        value = fold._row_int(row)
        while value and value.bit_length() in basis:
            value ^= basis[value.bit_length()]
        if value:
            basis[value.bit_length()] = value
    assert len(basis) == 9 and checker_rows.shape == (18, 38)

    def in_rowspace(vector: np.ndarray) -> bool:
        value = fold._row_int(vector)
        while value and value.bit_length() in basis:
            value ^= basis[value.bit_length()]
        return value == 0

    for weight in range(1, 5):
        for support in itertools.combinations(range(19), weight):
            vector = np.zeros(19, dtype=np.uint8)
            vector[list(support)] = 1
            assert ((hz @ vector) % 2).any() or in_rowspace(vector)


def test_small_codes_reproduce_their_levels_and_saved_generators(tmp_path) -> None:
    argv = ["--calibrate", "--out-dir", str(tmp_path / "run"), "--reference-dir", str(tmp_path / "ref")]
    argv += [part for name in (*REPRODUCED, "five_qubit_5_1_3") for part in ("--code", name)]
    assert fold.main(argv) == 0
    rows = _rows(tmp_path / "run")

    def levels(name: str) -> tuple:
        row = rows[name]
        orders = [row[f"order_{level}"] for level in "abc"]
        return (*orders, *(row[f"logical_{level}"] for level in "abcd"), row["fold_gates"])

    # [[4,2,2]]: 144 automorphisms with logical image S_3 x S_3; the fold gates complete Sp(4,2).
    assert levels("css_4_2_2") == (6, 24, 144, 6, 6, 36, 720, 7)
    assert [rows["css_4_2_2"][f"structure_{level}"] for level in "abcd"] == ["S_3", "S_3", "S_3 x S_3", "Sp(4,2)"]
    # The planar surface code: the diagonal fold adds logical S to the logical H of its ZX duality.
    assert levels("surface_13_1_3") == (1, 4, 8, 1, 1, 2, 6, 2)
    assert levels("toric_18_2_3") == (1, 72, 144, 1, 2, 4, 48, 4)
    assert rows["toric_18_2_3"]["structure_d"] == "Z_2 x S_4" and rows["toric_18_2_3"]["scope_d"] == "uncertified"
    # A code that is not CSS: no fold gate, and the automorphisms alone give Sp(2,2).
    assert levels("five_qubit_5_1_3") == (3, 10, 360, 3, 1, 6, 6, 0)
    assert all(row["ok"] and row["scope_c"] == "certified" for row in rows.values())
    assert rows["css_4_2_2"]["scope_d"] == rows["surface_13_1_3"]["scope_d"] == "certified"
    # A partial run does not rewrite the table of every code.
    assert not (tmp_path / "ref" / "levels.csv").exists()
    for name in REPRODUCED:
        assert (tmp_path / "ref" / f"{name}.json").read_bytes() == (REFERENCE / f"{name}.json").read_bytes()


def test_the_results_mark_what_no_certificate_proves(tmp_path) -> None:
    """Only the toric code's level (d) is unproved; the [[4,2,2]] fold gates complete Sp(4,2)."""
    assert fold.main(["--code", "toric_18_2_3", "--code", "css_4_2_2", "--out-dir", str(tmp_path)]) == 0
    rows = _rows(tmp_path)
    toric, small = rows["toric_18_2_3"], rows["css_4_2_2"]
    assert [toric[f"scope_{level}"] for level in "abcd"] == ["certified"] * 3 + ["uncertified"]
    assert toric["logical_d"] == 48 and not toric["full_clifford"]
    assert [small[f"scope_{level}"] for level in "abcd"] == ["certified"] * 4
    assert small["logical_d"] == 720 and small["full_clifford"]


def test_every_tracked_reference_file_is_complete_and_small() -> None:
    """Each tracked file names its code, basis and levels, and its generators carry both forms; the directory
    stays small enough to track."""
    files = sorted(REFERENCE.glob("*.json"))
    assert {path.stem for path in files} == {case.name for case in fold.CASES}
    for path in files:
        record = json.loads(path.read_text())
        k, n = record["k"], record["n"]
        assert fold.unpack_matrix(record["logical_basis"]["lx"]).shape == (k, 2 * n)
        assert set(record["levels"]) == set(record["scopes"]) == {"a", "b", "c", "d"}
        for generators in record["generators"].values():
            for generator in generators:
                assert len(generator["physical"]["qubit_permutation"]) == n
                assert generator["logical"]["symplectic"]["shape"] == [2 * k, 2 * k]
                assert len(generator["logical"]["signs"]) == 2 * k
    assert sum(path.stat().st_size for path in REFERENCE.iterdir()) < 3_000_000
    with (REFERENCE / "levels.csv").open() as handle:
        assert sum(1 for _ in handle) == len(fold.CASES) + 1


@pytest.mark.medium
def test_the_gross_code_matches_the_published_orders(tmp_path) -> None:
    """[[144,12,12]]: 288 automorphisms with logical image 144 (Sayginel et al., Table 8) and 36 logical actions
    of its 72 lattice shifts (Cross et al., Section 4.3); the run fails if either differs."""
    argv = ["--code", "bb_144_12_12", "--out-dir", str(tmp_path / "run"), "--reference-dir", str(tmp_path / "ref")]
    assert fold.main(argv) == 0
    row = _rows(tmp_path / "run")["bb_144_12_12"]
    assert (row["order_b"], row["order_c"], row["logical_c"]) == (144, 288, 144)
    assert (row["shift_order"], row["shift_logical_order"], row["published_shift_image"]) == (72, 36, 36)
    assert row["scope_c"] == "certified" and row["fold_gates"] == 14 and row["logical_d"] == 11_324_620_800
    assert (tmp_path / "ref" / "bb_144_12_12.json").read_bytes() == (REFERENCE / "bb_144_12_12.json").read_bytes()
