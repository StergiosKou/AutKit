"""Detector error models (DEMs): the automorphisms of one, and isomorphism across annotations, order and priors.

Needs the stim extra (`python -m pip install '.[stim]'`).

python examples/detector_error_models.py
"""

import time
from pathlib import Path

import numpy as np
import stim

import autkit
from autkit.advanced import prepare_dem_code_matrix

CIRCUIT = Path(__file__).resolve().parents[1] / "codes/circuits/color_midout_d3/circuit.stim"

# --- Automorphisms of one DEM ---
# Filter the undecomposed DEM to one closed basis and reduce it to a binary matrix.
prepared = prepare_dem_code_matrix(
    stim.Circuit.from_file(str(CIRCUIT)),
    row_scope="detectors",
    duplicate_semantics="effect-parity",
    chromobius_basis="auto",
    boundary_policy="closed",
    reduce_rows=True,
)
group = autkit.find_code_automorphisms(prepared.matrix, kind="classical", backend="traces", threads=1)["automorphisms"]
print("DEM matrix", prepared.matrix.shape, "|Aut| =", group["order"], "certified:", group["certified"])
assert group["certified"]

# --- Isomorphism of two DEMs ---


def surface_code(distance, rounds, measure_flip=0.001):
    """The rotated surface-code Z memory with circuit-level noise."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=measure_flip,
        after_reset_flip_probability=0.001,
    )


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


def with_detectors(circuit, detectors):
    """`circuit` with its detectors replaced by the given measurement sets."""
    out = stim.Circuit()
    for instruction in circuit.flattened():
        if instruction.name != "DETECTOR":
            out.append(instruction)
    for records in detectors:
        out.append("DETECTOR", [stim.target_rec(record - circuit.num_measurements) for record in sorted(records)])
    return out


# Detector effects and the logical observable form two rowspaces; a map must preserve each.
OPTIONS = {"row_scope": "detectors-and-observables", "duplicate_semantics": "effect-parity", "reduce_rows": False}
PRESERVE = "detector-and-observable-rowspaces"


def compare(distance, rounds):
    """Run the three cases on the rotated surface-code memory of one distance and round count.

    The finder compares the detector rowspaces through their circuits: the
    smallest sets of mechanisms with no detector effect, which every
    isomorphism maps onto each other. Local loops of 3 mechanisms span all
    but the logical direction; the undetected logical errors, `distance`
    mechanisms long, span the rest.
    """
    circuit = surface_code(distance, rounds)
    standard = prepare_dem_code_matrix(circuit, **OPTIONS)
    n = circuit.num_detectors
    print(f"d={distance}, {rounds} rounds: {n} detectors, {standard.matrix.shape[1]} mechanisms")

    # (a) The same experiment with other detectors: new detector i is old detector k XOR old
    # detector k+1 (k = n-1-i; the last old detector alone), an invertible change of basis. The
    # error mechanisms and their detector rowspace are the same, so the DEMs are isomorphic. Stim
    # sorts the mechanisms of each DEM by their detectors, so the columns come in another order;
    # the found map is the identity on mechanisms: right column j is left column p[j] read
    # through the new detectors.
    old = detector_records(circuit)
    change = np.zeros((n, n), dtype=np.uint8)
    for i, k in enumerate(reversed(range(n))):
        change[i, k : k + 2] = 1
    annotated = with_detectors(
        circuit, [old[k] ^ (old[k + 1] if k + 1 < n else frozenset()) for k in reversed(range(n))]
    )
    relabeled = prepare_dem_code_matrix(annotated, **OPTIONS)
    started = time.perf_counter()
    found = autkit.find_code_isomorphism(standard, relabeled, kind="dem", preservation=PRESERVE)
    seconds = time.perf_counter() - started
    seen = np.vstack([change @ standard.matrix[:n] % 2, standard.matrix[n:]])
    mechanism = {seen[:, column].tobytes(): column for column in range(seen.shape[1])}
    same_mechanisms = [mechanism[relabeled.matrix[:, column].tobytes()] for column in range(seen.shape[1])]
    print(
        f"  (a) other detectors: outcome={found['outcome']}, isomorphic={found['isomorphic']}, "
        f"map = same mechanisms: {found['permutation_right_to_left'] == same_mechanisms} "
        f"({seconds:.1f} s, method={found['method']})"
    )
    assert found["isomorphic"] and found["permutation_right_to_left"] == same_mechanisms

    # (b) The same DEM with its error mechanisms shuffled and written back as a DEM.
    dem = circuit.detector_error_model(decompose_errors=False)
    errors = [instruction for instruction in dem.flattened() if instruction.type == "error"]
    shuffle = np.random.default_rng(7).permutation(len(errors))
    shuffled = stim.DetectorErrorModel()
    for instruction in dem.flattened():
        if instruction.type != "error":
            shuffled.append(instruction)
    for index in shuffle:
        shuffled.append(errors[index])
    left, right = prepare_dem_code_matrix(dem, **OPTIONS), prepare_dem_code_matrix(shuffled, **OPTIONS)
    found = autkit.find_code_isomorphism(left, right, kind="dem", preservation=PRESERVE)
    recovered = found["permutation_right_to_left"] == shuffle.tolist()
    print(f"  (b) shuffled mechanisms: isomorphic={found['isomorphic']}, map = shuffle: {recovered}")
    assert found["isomorphic"] and recovered
    assert autkit.validate_code_isomorphism(left, right, shuffle, kind="dem", preservation=PRESERVE)

    # (c) Twice the measurement-flip noise: the same structure with other priors.
    other = prepare_dem_code_matrix(surface_code(distance, rounds, measure_flip=0.002), **OPTIONS)
    found = autkit.find_code_isomorphism(standard, other, kind="dem", preservation=PRESERVE)
    print(f"  (c) other priors: isomorphic={found['isomorphic']}, certified={found['negative_result_certified']}")
    assert found["isomorphic"] is False and found["negative_result_certified"]


compare(3, 3)
compare(5, 3)
