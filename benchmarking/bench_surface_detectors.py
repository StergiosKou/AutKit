"""Detector recovery from the raw Z syndromes of a rotated surface-code memory.

Replaces the detectors of Stim's d-round rotated Z memory with every Z-check
measurement and the final Z-check data parities, then recovers detectors with
find_low_weight_detectors. A passing row recovers Stim's Z-detector
measurement sets, verifies the GF(2) change of basis, has (d^2-1)/2 single
syndrome relations and d times as many pairs, and both the syndrome and the
recovered DEMs are isomorphic to Stim's Z-detector DEM. Minimality
certification is recorded separately. Needs Stim.

    python -m benchmarking.bench_surface_detectors --distance 3
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Any

import numpy as np

import autkit
from autkit.advanced import find_low_weight_detectors
from autkit.quantum.dem_matrices import prepare_dem_code_matrix  # No public matrix-preparation API.
from benchmarking._common import out_dir, timed
from benchmarking._css_family import print_table, write_outputs

DEM_OPTIONS = {"row_scope": "detectors", "duplicate_semantics": "effect-parity", "reduce_rows": False}


def memory_circuit(distance: int):
    """Stim's rotated surface-code Z memory with `distance` rounds and 0.1% circuit noise."""
    import stim

    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )


def detector_records(circuit) -> list[frozenset[int]]:
    """Each detector of `circuit` as a set of absolute measurement indices."""
    import stim

    detectors, measured = [], 0
    for instruction in circuit.flattened():
        if instruction.name == "DETECTOR":
            detectors.append(frozenset(measured + target.value for target in instruction.targets_copy()))
        else:
            single = stim.Circuit()
            single.append(instruction)
            measured += single.num_measurements
    return detectors


def syndrome_circuit(circuit, distance: int):
    """Replace detectors with Z syndromes; return the circuit and Z measurement indices.

    Single-measurement detectors in the first round identify Z ancillas.
    Declare each Z measurement after its MR instruction and each final data
    parity after M, retaining the check coordinates.
    """
    import stim

    flat = circuit.flattened()
    standard = detector_records(circuit)
    final_layer = set(range(circuit.num_measurements - distance**2, circuit.num_measurements))
    first_round = {next(iter(records)) for records in standard if len(records) == 1}
    coords = {int(i.targets_copy()[0].value): i.gate_args_copy() for i in flat if i.name == "QUBIT_COORDS"}
    final_coords = [i.gate_args_copy() for i in flat if i.name == "DETECTOR"]
    final = [(records & final_layer, final_coords[i]) for i, records in enumerate(standard) if records & final_layer]
    out, measured, z_ancillas, rounds = stim.Circuit(), 0, set(), {}
    for instruction in flat:
        if instruction.name == "DETECTOR":
            continue
        out.append(instruction)
        if instruction.name not in ("M", "MR"):
            continue
        start = measured
        for offset, target in enumerate(instruction.targets_copy()):
            qubit = target.value
            if start + offset in first_round:
                z_ancillas.add(qubit)
            if qubit in z_ancillas:
                rounds[qubit] = rounds.get(qubit, -1) + 1
                after = start + len(instruction.targets_copy())
                out.append("DETECTOR", [stim.target_rec(start + offset - after)], [*coords[qubit], rounds[qubit]])
        measured = start + len(instruction.targets_copy())
        if measured == circuit.num_measurements:
            for records, args in final:
                out.append("DETECTOR", [stim.target_rec(r - measured) for r in sorted(records)], args)
    measured_qubits = [t.value for i in flat if i.name in ("M", "MR") for t in i.targets_copy()]
    return out, {r for r, qubit in enumerate(measured_qubits) if qubit in z_ancillas} | final_layer


def weights(matrix: np.ndarray) -> str:
    """The row-weight range of a DEM matrix."""
    row = np.asarray(matrix).sum(axis=1)
    return f"{int(row.min())}..{int(row.max())}"


def run_distance(distance: int, *, threads: int, timeout: float) -> dict[str, Any]:
    """One distance: the search, its relations, the comparison with Stim and both isomorphisms."""
    standard = memory_circuit(distance)
    raw, z_records = syndrome_circuit(standard, distance)
    found, search_sec = timed(find_low_weight_detectors, raw, threads=threads, timeout_sec=timeout)
    stim_records = detector_records(standard)
    z_type = [index for index, records in enumerate(stim_records) if records <= z_records]
    relations = Counter(int(w) for w in found.change_of_basis.sum(axis=1))
    checks = (found.change_of_basis.astype(np.int64) @ found.detector_matrix.astype(np.int64)) % 2
    detectors = prepare_dem_code_matrix(standard, detector_indices=z_type, boundary_policy="project", **DEM_OPTIONS)
    recovered = prepare_dem_code_matrix(found.circuit, **DEM_OPTIONS)
    syndromes = prepare_dem_code_matrix(raw, **DEM_OPTIONS)
    iso_found, iso_found_sec = timed(
        autkit.find_code_isomorphism, detectors, recovered, kind="dem", timeout_sec=timeout
    )
    iso_raw, iso_raw_sec = timed(autkit.find_code_isomorphism, detectors, syndromes, kind="dem", timeout_sec=timeout)
    per_round = (distance**2 - 1) // 2
    row = {
        "distance": distance,
        "syndrome_rows": raw.num_detectors,
        "syndrome_weights": weights(found.detector_matrix),
        "detector_rows": len(found.measurement_sets),
        "detector_weights": weights(found.matrix),
        "dem_columns": int(recovered.matrix.shape[1]),
        "search_sec": search_sec,
        "minimal_certified": bool(found.minimal_certified),
        "relations": dict(sorted(relations.items())),
        "equal_to_stim": {frozenset(m) for m in found.measurement_sets} == {stim_records[i] for i in z_type},
        "change_of_basis_ok": bool(np.array_equal(checks, np.asarray(found.matrix) % 2)),
        "iso_recovered": iso_found.get("isomorphic"),
        "iso_recovered_sec": iso_found_sec,
        "iso_syndromes": iso_raw.get("isomorphic"),
        "iso_syndromes_sec": iso_raw_sec,
    }
    expected = {1: per_round, 2: per_round * distance}
    problems = [
        name for name in ("equal_to_stim", "change_of_basis_ok", "iso_recovered", "iso_syndromes") if not row[name]
    ]
    if row["detector_rows"] != len(z_type) or row["relations"] != expected:
        problems.append(f"expected {len(z_type)} detectors with relations {expected}")
    row["problems"] = "; ".join(problems)
    row["ok"] = not problems
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=int, action="append", default=[], help="distances to run (default 3, 5, 7)")
    parser.add_argument("--threads", type=int, default=0, help="worker threads; 0 = available CPUs")
    parser.add_argument(
        "--timeout-sec", type=float, default=300.0, help="deadline of the search and of each isomorphism"
    )
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/surface_detectors_<stamp>")
    args = parser.parse_args(argv)
    rows = [run_distance(d, threads=args.threads, timeout=args.timeout_sec) for d in args.distance or (3, 5, 7)]
    header = [
        "d",
        "syndromes",
        "weights",
        "detectors",
        "weights",
        "single+pair",
        "search (s)",
        "= Stim",
        "iso found (s)",
        "iso syndromes (s)",
        "ok",
    ]
    body = [
        [
            r["distance"],
            r["syndrome_rows"],
            r["syndrome_weights"],
            r["detector_rows"],
            r["detector_weights"],
            f"{r['relations'].get(1, 0)}+{r['relations'].get(2, 0)}",
            f"{r['search_sec']:.2f}",
            r["equal_to_stim"],
            f"{r['iso_recovered_sec']:.2f}" if r["iso_recovered"] else "no",
            f"{r['iso_syndromes_sec']:.2f}" if r["iso_syndromes"] else "no",
            "yes" if r["ok"] else "NO",
        ]
        for r in rows
    ]
    directory = out_dir(args.out_dir, "surface_detectors")
    columns = [
        "distance",
        "syndrome_rows",
        "detector_rows",
        "relations",
        "search_sec",
        "equal_to_stim",
        "iso_recovered",
        "iso_syndromes",
        "ok",
    ]
    write_outputs(directory, vars(args), rows, columns)
    print_table(header, body)
    for row in rows:
        if not row["ok"]:
            print(f"FAIL d={row['distance']}: {row['problems']}")
    print(f"results: {directory}")
    return 0 if all(row["ok"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
