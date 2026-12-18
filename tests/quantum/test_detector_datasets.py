"""Acceptance tests for repository STIM circuit datasets and DEM fingerprints."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import REPO_CODES, import_stim, repo_case

from autkit.quantum.dem_matrices import (
    DemPreprocessBudget,
    prepare_dem_code_matrix,
)

STIM_CIRCUITS = REPO_CODES / "circuits"


def test_real_decomposed_surface_code_dem_fails_closed() -> None:
    stim = import_stim()
    path = STIM_CIRCUITS / "surface_d3" / "circuit.stim"
    circuit = stim.Circuit.from_file(str(path))
    decomposed = circuit.detector_error_model(decompose_errors=True)

    assert " ^ " in str(decomposed)
    with pytest.raises(ValueError, match="decompose_errors=False"):
        prepare_dem_code_matrix(
            decomposed,
            row_scope="detectors",
            duplicate_semantics="mechanisms",
        )


@pytest.mark.medium
def test_corpus_mechanism_probabilities_match_stim_args_exactly() -> None:
    stim = import_stim()
    path = STIM_CIRCUITS / "surface_d3" / "circuit.stim"
    circuit = stim.Circuit.from_file(str(path))
    dem = circuit.detector_error_model(decompose_errors=False)
    expected = np.asarray(
        [instruction.args_copy()[0] for instruction in dem.flattened() if instruction.type == "error"],
        dtype=np.float64,
    )

    prepared = prepare_dem_code_matrix(
        dem,
        row_scope="detectors-and-observables",
        duplicate_semantics="mechanisms",
        drop_zero_probability=False,
        drop_zero_effects=False,
        reduce_rows=False,
    )
    np.testing.assert_array_equal(prepared.probabilities, expected)
    np.testing.assert_array_equal(prepared.source_indices, np.arange(expected.size))


@pytest.mark.medium
@pytest.mark.parametrize(
    ("family", "shape", "input_rows", "rank", "zero_rows", "dependent_rows", "duplicates"),
    [
        ("surface_d3", (24, 221), 24, 24, 0, 0, 0),
        ("color_midout_d3", (12, 122), 12, 12, 0, 0, 21),
        ("color_superdense_d3", (18, 358), 18, 18, 0, 0, 0),
        ("bb_n72_si1000", (426, 16_164), 432, 426, 0, 6, 1_080),
        ("bb_n72_nlr5wb", (426, 16_164), 432, 426, 0, 6, 1_080),
        ("bb_n72_nlr10wb", (426, 16_164), 432, 426, 0, 6, 1_080),
    ],
)
def test_first_corpus_undecomposed_detector_effect_fingerprints(
    family: str,
    shape: tuple[int, int],
    input_rows: int,
    rank: int,
    zero_rows: int,
    dependent_rows: int,
    duplicates: int,
) -> None:
    stim = import_stim()
    path = STIM_CIRCUITS / family / "circuit.stim"
    circuit = stim.Circuit.from_file(str(path))
    prepared = prepare_dem_code_matrix(
        circuit,
        row_scope="detectors",
        duplicate_semantics="effect-parity",
        reduce_rows=True,
    )

    assert prepared.matrix.shape == shape
    assert prepared.report.rows_before_reduction == input_rows
    assert prepared.report.zero_rows_before_reduction == zero_rows
    assert prepared.report.rank == rank
    assert prepared.report.dependent_nonzero_rows_removed == dependent_rows
    assert prepared.report.duplicate_columns_merged == duplicates
    assert prepared.report.source_errors == circuit.detector_error_model(decompose_errors=False).num_errors


@pytest.mark.medium
def test_surface_code_false_dem_preserves_joint_fingerprint() -> None:
    stim = import_stim()
    path = STIM_CIRCUITS / "surface_d3" / "circuit.stim"
    circuit = stim.Circuit.from_file(str(path))
    dem = circuit.detector_error_model(decompose_errors=False)

    prepared = prepare_dem_code_matrix(
        dem,
        row_scope="detectors-and-observables",
        duplicate_semantics="effect-parity",
        drop_zero_probability=False,
        drop_zero_effects=False,
        reduce_rows=False,
    )
    H = prepared.matrix[: dem.num_detectors]
    L = prepared.matrix[dem.num_detectors :]

    assert H.shape == (24, 221)
    assert L.shape == (1, 221)
    assert int(H.sum()) == 568
    assert int(L.sum()) == 36
    column_weights = H.sum(axis=0, dtype=np.int64)
    assert tuple(int(value) for value in np.bincount(column_weights)) == (0, 24, 84, 76, 37)
    assert np.all(H.sum(axis=0) + L.sum(axis=0) > 0)


@pytest.mark.medium
def test_every_small_corpus_circuit_prepares_under_the_bounded_default() -> None:
    stim = import_stim()
    paths = [
        path
        for path in sorted(repo_case("circuits").glob("*/circuit.stim"))
        if path.parent.name.startswith(("surface_", "color_"))
    ]
    assert len(paths) == 16

    for path in paths:
        circuit = stim.Circuit.from_file(str(path))
        prepared = prepare_dem_code_matrix(
            circuit,
            row_scope="detectors",
            duplicate_semantics="effect-parity",
            reduce_rows=True,
        )
        assert prepared.matrix.shape == (prepared.report.rank, prepared.report.output_columns), path
        assert prepared.matrix.shape[0] > 0 and prepared.matrix.shape[1] > 0, path
        assert prepared.report.working_bytes_estimate <= DemPreprocessBudget().max_working_bytes, path
