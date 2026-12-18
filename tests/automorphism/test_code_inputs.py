"""Every function that takes a code accepts the same code forms, resolved by one shared resolver."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import CODES, REPO_CODES, golay24, matrix_text

import autkit
from autkit import advanced
from autkit.matrix_io import load_code, parse_binary_matrix_text

GOLAY_DIR = str(REPO_CODES / "eqr" / "n24_k12_d8")
PACKED_CASE = str(CODES / "codetables_gf2" / "n10k3")  # a packed family case (role g)
GOLAY_WEIGHTS = {"0": 1, "8": 759, "12": 2576, "16": 759, "24": 1}


def _forms(tmp_path: Path) -> dict[str, object]:
    text = matrix_text(golay24())
    headered = tmp_path / "golay.txt"
    headered.write_text(f"12 24\n{text}\n", encoding="utf-8")
    return {
        "load_code dict": load_code(GOLAY_DIR),
        "code directory": GOLAY_DIR,
        "matrix file with header": str(headered),
        "matrix text": text,
    }


FORMS = ("load_code dict", "code directory", "matrix file with header", "matrix text")


@pytest.mark.parametrize("form", FORMS)
def test_classical_isomorphism_takes_every_form(form: str, tmp_path: Path) -> None:
    code = _forms(tmp_path)[form]
    found = autkit.find_code_isomorphism(code, golay24(), kind="classical")
    assert found["isomorphic"] is True
    assert autkit.validate_code_isomorphism(code, code, list(range(24)), kind="classical") is True


@pytest.mark.parametrize("form", FORMS)
def test_find_low_weight_codewords_takes_every_form(form: str, tmp_path: Path) -> None:
    payload, rows = autkit.find_low_weight_codewords(_forms(tmp_path)[form])
    assert payload["weight_counts"] == {"8": 759} and rows.shape == (759, 24)


@pytest.mark.parametrize("form", FORMS)
def test_code_distance_takes_every_form(form: str, tmp_path: Path) -> None:
    assert advanced.code_distance(_forms(tmp_path)[form]) == 8


@pytest.mark.parametrize("form", FORMS)
def test_compute_weight_enumerator_takes_every_form(form: str, tmp_path: Path) -> None:
    assert advanced.compute_weight_enumerator(_forms(tmp_path)[form])["weight_counts"] == GOLAY_WEIGHTS


@pytest.mark.parametrize("form", FORMS)
def test_code_components_takes_every_form(form: str, tmp_path: Path) -> None:
    assert advanced.code_components(_forms(tmp_path)[form]) == (tuple(range(24)),)


def test_packed_case_path_resolves_to_its_generator_rows() -> None:
    generator = np.asarray(load_code(PACKED_CASE)["g"])
    assert advanced.code_distance(PACKED_CASE) == advanced.code_distance(generator)
    assert autkit.find_code_automorphisms(PACKED_CASE)["kind"] == "classical"
    assert autkit.find_code_automorphisms(str(CODES / "codetables" / "n5k1"))["kind"] == "qpcm"


@pytest.mark.parametrize("form", ("code directory", "matrix file with header", "matrix text"))
def test_cli_code_takes_every_form(form: str, tmp_path: Path) -> None:
    run = subprocess.run(
        [sys.executable, "-m", "autkit", "automorphisms", "--code", str(_forms(tmp_path)[form]), "--kind", "classical"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout)["automorphisms"]["order"] == "244823040"


def test_cli_reports_a_missing_code_without_a_traceback(tmp_path: Path) -> None:
    run = subprocess.run(
        [sys.executable, "-m", "autkit", "automorphisms", "--code", str(tmp_path / "missing"), "--kind", "css"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2
    assert "matrix file not found" in run.stderr and "Traceback" not in run.stderr


def test_matrix_text_header_is_optional_and_never_misreads_rows() -> None:
    rows = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int8)
    assert np.array_equal(parse_binary_matrix_text("2 3\n101\n011"), rows)
    assert np.array_equal(parse_binary_matrix_text("101\n011"), rows)
    # A first row that looks like a header but does not match the body shape is a row.
    assert np.array_equal(parse_binary_matrix_text("1 1\n0 1"), np.array([[1, 1], [0, 1]], dtype=np.int8))
