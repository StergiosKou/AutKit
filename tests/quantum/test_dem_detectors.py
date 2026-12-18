"""Low-weight detector bases of Stim circuits."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import import_stim

from autkit._linalg.gf2_rref import gf2_rank
from autkit.advanced import find_low_weight_detectors
from autkit.quantum.dem_matrices import prepare_dem_code_matrix

OPTIONS = {"row_scope": "detectors", "duplicate_semantics": "effect-parity", "reduce_rows": False}


def _surface_code(distance: int):
    return import_stim().Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )


def _detector_records(circuit) -> list[frozenset[int]]:
    stim = import_stim()
    detectors: list[frozenset[int]] = []
    measured = 0
    for instruction in circuit.flattened():
        if instruction.name == "DETECTOR":
            detectors.append(frozenset(measured + target.value for target in instruction.targets_copy()))
        else:
            single = stim.Circuit()
            single.append(instruction)
            measured += single.num_measurements
    return detectors


def _with_detectors(circuit, detectors, coordinates=None):
    stim = import_stim()
    out = stim.Circuit()
    for instruction in circuit.flattened():
        if instruction.name != "DETECTOR":
            out.append(instruction)
    total = circuit.num_measurements
    for index, records in enumerate(detectors):
        args = [] if coordinates is None else list(coordinates[index])
        out.append("DETECTOR", [stim.target_rec(record - total) for record in sorted(records)], args)
    return out


def _syndrome_circuit(distance: int):
    """Each Z-check measurement and each final Z-check data parity compared to 0, with coordinates."""
    circuit = _surface_code(distance)
    standard = _detector_records(circuit)
    final_layer = set(range(circuit.num_measurements - distance**2, circuit.num_measurements))
    qubits = [t.value for inst in circuit.flattened() if inst.name in ("M", "MR") for t in inst.targets_copy()]
    z_ancillas = {qubits[next(iter(records))] for records in standard if len(records) == 1}
    syndromes = [frozenset([record]) for record, qubit in enumerate(qubits) if qubit in z_ancillas]
    parities = [records & final_layer for records in standard if records & final_layer]
    raw = syndromes + parities
    coordinates = [(float(index), 0.5) for index in range(len(raw))]
    z_type = {records for records in standard if records <= set().union(*syndromes, final_layer)}
    return _with_detectors(circuit, raw, coordinates), z_type


def _column_map(left: np.ndarray, right: np.ndarray) -> list[int]:
    """The column of `left` equal to each column of `right`; every column is distinct."""
    columns = {left[:, column].tobytes(): column for column in range(left.shape[1])}
    assert len(columns) == left.shape[1]
    return [columns[right[:, column].tobytes()] for column in range(right.shape[1])]


def _check_result(circuit, result) -> None:
    """Every documented relation between the input circuit and a result."""
    prepared = prepare_dem_code_matrix(circuit, **OPTIONS)
    assert np.array_equal(result.detector_matrix, prepared.matrix)
    rank = gf2_rank(result.detector_matrix)
    assert result.matrix.shape == (rank, result.detector_matrix.shape[1])
    assert gf2_rank(np.vstack([result.detector_matrix, result.matrix])) == rank == gf2_rank(result.matrix)
    assert np.array_equal(result.change_of_basis @ result.detector_matrix % 2, result.matrix)
    input_records = _detector_records(circuit)
    for row, records in zip(result.change_of_basis, result.measurement_sets, strict=True):
        members: set[int] = set()
        for detector in np.flatnonzero(row):
            members ^= input_records[detector]
        assert records == tuple(sorted(members))
    # The re-annotated circuit holds exactly these detectors, in this order, and its DEM rows
    # are the rows of `matrix` with the same priors.
    assert [tuple(sorted(r)) for r in _detector_records(result.circuit)] == list(result.measurement_sets)
    assert result.circuit.num_observables == circuit.num_observables
    assert result.circuit.num_measurements == circuit.num_measurements
    reannotated = prepare_dem_code_matrix(result.circuit, **OPTIONS)
    column_map = _column_map(result.matrix, reannotated.matrix)
    assert sorted(column_map) == list(range(result.matrix.shape[1]))
    np.testing.assert_allclose(reannotated.probabilities, result.probabilities[column_map], rtol=1e-12, atol=0)
    latest = [records[-1] for records in result.measurement_sets]
    assert latest == sorted(latest)


def test_standard_detectors_are_already_a_minimal_basis() -> None:
    circuit = _surface_code(3)
    result = find_low_weight_detectors(circuit, threads=1)
    _check_result(circuit, result)
    assert result.minimal_certified
    # Each new detector is one standard detector, with its coordinates.
    assert np.array_equal(result.change_of_basis.sum(axis=1), np.ones(circuit.num_detectors))
    assert {frozenset(records) for records in result.measurement_sets} == set(_detector_records(circuit))
    standard_coordinates = circuit.get_detector_coordinates()
    for row, coordinates in zip(result.change_of_basis, result.coordinates, strict=True):
        assert coordinates == tuple(standard_coordinates[int(np.flatnonzero(row)[0])])


@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_syndromes_compared_to_zero_recover_the_standard_z_detectors(method: str) -> None:
    raw, z_type = _syndrome_circuit(3)
    result = find_low_weight_detectors(raw, low_weight_method=method, threads=1)
    _check_result(raw, result)
    assert {frozenset(records) for records in result.measurement_sets} == z_type
    # The detector rowspace is small: the enumeration answers, and the label says so.
    assert result.search["low_weight_method"] == "exhaustive"
    assert result.search["warnings"] == ([] if method == "stern" else [result.search["warnings"][0]])
    if method != "stern":
        return
    # Coordinates come from the highest-index input detector.
    for row, coordinates in zip(result.change_of_basis, result.coordinates, strict=True):
        assert coordinates == (float(np.flatnonzero(row).max()), 0.5)
    assert [tuple(c) for c in result.circuit.get_detector_coordinates().values()] == list(result.coordinates)
    # The default (Stern) result is deterministic.
    repeat = find_low_weight_detectors(raw, threads=1)
    assert repeat.measurement_sets == result.measurement_sets
    assert np.array_equal(repeat.change_of_basis, result.change_of_basis)
    assert repeat.circuit == result.circuit


def test_redundant_and_unflipped_detectors_have_no_counterpart() -> None:
    circuit = _surface_code(3)
    records = _detector_records(circuit)
    extra = [records[0] ^ records[5], frozenset()]
    redundant = _with_detectors(circuit, records + extra)
    result = find_low_weight_detectors(redundant, threads=1)
    _check_result(redundant, result)
    assert len(result.measurement_sets) == len(records)


def test_completing_only_the_discovered_classes_certifies_no_minimum() -> None:
    """A weight floor hides the weight-1 class; completing weight 2 proves nothing about it."""
    circuit = import_stim().Circuit("X_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-2] rec[-1]\nDETECTOR rec[-1]")
    params = {"weightFloor": 2, "autkitCompleteRank": 1, "autkitCompleteCombinationLimit": 100}
    result = find_low_weight_detectors(circuit, low_weight_params=params, trials=1, threads=1)
    assert result.search["completion_exact"] is True
    assert int(result.matrix.sum()) == 3  # [[1,0],[0,1]] weighs 2
    assert not result.minimal_certified
    assert find_low_weight_detectors(circuit, threads=1).minimal_certified


def test_noiseless_circuit_has_no_detectors() -> None:
    circuit = _surface_code(3).without_noise()
    result = find_low_weight_detectors(circuit)
    assert result.measurement_sets == ()
    assert result.matrix.shape == (0, 0) and result.change_of_basis.shape == (0, circuit.num_detectors)
    assert result.circuit.num_detectors == 0 and result.minimal_certified


def test_refuses_non_circuit_input() -> None:
    import_stim()
    with pytest.raises(TypeError, match="stim.Circuit"):
        find_low_weight_detectors("DETECTOR rec[-1]")  # type: ignore[arg-type]


def test_distance_five_recovers_the_standard_z_detectors() -> None:
    raw, z_type = _syndrome_circuit(5)
    result = find_low_weight_detectors(raw, threads=1)
    _check_result(raw, result)
    assert {frozenset(records) for records in result.measurement_sets} == z_type


def test_stern_cc1_detectors_runs_without_stab_target_conflict() -> None:
    raw, z_type = _syndrome_circuit(3)
    result = find_low_weight_detectors(raw, low_weight_method="stern", low_weight_params={"geUpdate": "cc1"}, threads=1)
    _check_result(raw, result)
    assert {frozenset(records) for records in result.measurement_sets} == z_type
