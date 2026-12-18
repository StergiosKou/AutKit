"""Recover the standard surface-code detectors from raw syndromes compared to 0.

Needs the stim extra (`python -m pip install '.[stim]'`).

python examples/low_weight_detectors.py
"""

import stim

import autkit
from autkit.advanced import find_low_weight_detectors
from autkit.advanced import prepare_dem_code_matrix


def detector_records(circuit):
    """Each detector of `circuit` as a set of absolute measurement indices."""
    detectors, measured = [], 0
    for instruction in circuit.flattened():
        if instruction.name == "DETECTOR":
            detectors.append(frozenset(measured + target.value for target in instruction.targets_copy()))
        else:
            single = stim.Circuit()
            single.append(instruction)
            measured += single.num_measurements
    return detectors


def syndrome_circuit(circuit, distance):
    """`circuit` with its detectors replaced by single syndromes compared to 0, and the Z-type records.

    In a Z memory every Z-check measurement is deterministic on its own, and so
    is the parity of the final data measurements on each Z check. An X-check
    outcome is random (the data start in |0>, not in an X eigenstate), so X
    checks only give detectors as round-to-round comparisons and are left out.
    Stim's first-round detectors are exactly the single Z-check measurements,
    which identifies the Z-check ancillas.
    """
    standard = detector_records(circuit)
    final_layer = set(range(circuit.num_measurements - distance**2, circuit.num_measurements))
    first_round = [next(iter(records)) for records in standard if len(records) == 1]
    measured_qubits = [
        target.value for inst in circuit.flattened() if inst.name in ("M", "MR") for target in inst.targets_copy()
    ]
    z_ancillas = {measured_qubits[record] for record in first_round}
    syndromes = [frozenset([record]) for record, qubit in enumerate(measured_qubits) if qubit in z_ancillas]
    final_parities = [records & final_layer for records in standard if records & final_layer]
    out = stim.Circuit()
    for instruction in circuit.flattened():
        if instruction.name != "DETECTOR":
            out.append(instruction)
    for records in syndromes + final_parities:
        out.append("DETECTOR", [stim.target_rec(record - circuit.num_measurements) for record in sorted(records)])
    return out, set().union(*syndromes, final_layer)


for distance in (3, 5):
    standard = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )
    raw, z_records = syndrome_circuit(standard, distance)
    # Rank up to 28 is enumerated exactly (d=3); above rank 28 Stern runs to multi-hit one-more-row saturation.
    found = find_low_weight_detectors(raw, low_weight_method="stern", threads=1)
    before, after = found.detector_matrix.sum(axis=1), found.matrix.sum(axis=1)
    print(
        f"d={distance}: {raw.num_detectors} syndrome detectors (DEM row weights {before.min()}..{before.max()})"
        f" -> {len(found.measurement_sets)} detectors (weights {after.min()}..{after.max()},"
        f" minimal basis certified: {found.minimal_certified})"
    )

    # The recovered detectors are exactly Stim's Z-type detectors, as measurement sets.
    standard_records = detector_records(standard)
    z_type = [index for index, records in enumerate(standard_records) if records <= z_records]
    recovered = {frozenset(records) for records in found.measurement_sets}
    assert recovered == {standard_records[index] for index in z_type}
    print(f"  equal to Stim's {len(z_type)} Z-type detectors (as measurement sets): True")

    # Their DEM is Stim's DEM restricted to those detectors: the same error columns and priors.
    # Each side merges equal effects in its own order, so the priors agree to rounding, which
    # the default prior tolerance (relative 1e-12) absorbs.
    options = {"row_scope": "detectors", "duplicate_semantics": "effect-parity", "reduce_rows": False}
    left = prepare_dem_code_matrix(standard, detector_indices=z_type, boundary_policy="project", **options)
    right = prepare_dem_code_matrix(found.circuit, **options)
    same = autkit.find_code_isomorphism(left, right, kind="dem")
    assert same["isomorphic"]
    print(f"  DEM isomorphic to Stim's DEM on those detectors ({right.matrix.shape[1]} columns): True")
