"""Fold-transversal and transversal gates of the rotated surface code in a StimFlow memory experiment.

The surface code and its idle round are those of the StimFlow README example.
AutKit finds the gates of the code; each gate becomes a StimFlow chunk whose
flows stim checks against the code. For each logical basis, X and Z, that the
gate maps to X or Z, a memory experiment prepares that basis state, idles,
applies the gate, idles and measures in the image basis. The noiseless circuit
must give the logical outcome the gate's logical circuit predicts; the script
prints the graphlike distance of each experiment under depolarizing noise.
Run with `python examples/surface_code_stimflow.py [d]` (needs the `stimflow`
extra).
"""

from __future__ import annotations

import sys

import stim
import stimflow as sf

import autkit
from autkit.advanced import GateChunk, gate_chunk, stimflow_code_input


# make_surface_code and make_idle_round are copied from the StimFlow README example.
def make_surface_code(d: int) -> sf.StabilizerCode:
    """Defines the stabilizers and observables of a surface code."""
    tiles = []
    ds = [0, 1, 1j, 1 + 1j]
    for x in range(-1, d):
        for y in range(-1, d):
            m = x + 1j * y
            qs = [m + delta for delta in ds]
            qs = [q for q in qs if 0 <= q.real < d and 0 <= q.imag < d]
            b = "XZ"[(x + y) % 2]
            if b == "X" and x in [-1, d - 1]:
                continue
            if b == "Z" and y in [-1, d - 1]:
                continue
            tiles.append(sf.Tile(data_qubits=qs, bases=b, measure_qubit=m + 0.5 + 0.5j))

    patch = sf.Patch(tiles)
    obs_x = sf.PauliMap.from_xs([q for q in patch.data_set if q.real == 0]).with_obs_name("X")
    obs_z = sf.PauliMap.from_zs([q for q in patch.data_set if q.imag == 0]).with_obs_name("Z")
    return sf.StabilizerCode(patch, logicals=[(obs_x, obs_z)])


def make_idle_round(d: int) -> sf.Chunk:
    """Creates a circuit that performs one round of surface code stabilizer measurement."""
    code = make_surface_code(d=d)
    builder = sf.ChunkBuilder(allowed_qubits=code.used_set)
    mxs = [tile.measure_qubit for tile in code.tiles if tile.basis == "X"]
    mzs = [tile.measure_qubit for tile in code.tiles if tile.basis == "Z"]

    # Prepare measure qubits.
    builder.append("RX", mxs)
    builder.append("RZ", mzs)
    builder.append("TICK")

    # Perform entangling gates.
    dxs = [-0.5 - 0.5j, 0.5 - 0.5j, -0.5 + 0.5j, 0.5 + 0.5j]
    dzs = [dxs[0], dxs[2], dxs[1], dxs[3]]
    for k in range(4):
        builder.append(
            "CX",
            [(m, m + dxs[k]) for m in mxs] + [(m + dzs[k], m) for m in mzs],
            unknown_qubit_append_mode="skip",
        )
        builder.append("TICK")

    # Measure the measure qubits.
    builder.append("MX", mxs)
    builder.append("MZ", mzs)

    # Assert the circuit should be preparing and measuring the stabilizers.
    for tile in code.tiles:
        builder.add_flow(start=tile, measurements=[tile.measure_qubit])
        builder.add_flow(end=tile, measurements=[tile.measure_qubit])
    # Assert the circuit should be preserving the logical operators.
    for obs in code.flat_logicals:
        builder.add_flow(start=obs, end=obs)

    return builder.finish_chunk()


def memory_bases(gate: dict) -> list[tuple[str, str, bool]]:
    """`(init, measure, flipped)` for each logical basis X, Z that the gate's logical circuit maps to X or Z."""
    names = {"sdg": "S_DAG"}
    logical = stim.Circuit()
    for op in gate["logical_ops"]:
        logical.append(names.get(op[0], op[0].upper()), op[1:])
    tableau = stim.Tableau.from_circuit(logical + stim.Circuit("I 0"))
    bases = []
    for init in "XZ":
        image = tableau(stim.PauliString(init))
        if image.pauli_indices("XZ"):
            bases.append((init, "_XYZ"[image[0]], image.sign == -1))
    assert bases, "a one-qubit Clifford maps X or Z to X or Z"
    return bases


def memory_experiment(code: sf.StabilizerCode, d: int, gate: GateChunk, init: str, measure: str) -> stim.Circuit:
    """Prepare in `init`, d idle rounds, the gate, d idle rounds, measure in `measure`."""
    idle = make_idle_round(d)
    compiler = sf.ChunkCompiler()
    compiler.append(code.transversal_init_chunk(basis=init))
    compiler.append(sf.ChunkLoop([idle], repetitions=d))
    compiler.append(gate.chunk)
    compiler.append(gate.reflow)
    # The gate's qubit permutation is a relabeling: later chunks act on the qubits holding each role.
    compiler.append(sf.ChunkLoop([gate.after(idle)], repetitions=d))
    compiler.append(gate.code_after.transversal_measure_chunk(basis=measure))
    return compiler.finish_circuit()


def check_gate(code: sf.StabilizerCode, d: int, gate: dict, coords: list[complex]) -> list[tuple[str, str, bool, int]]:
    """Compile and check the gate's memory experiments; returns `(init, measure, flipped, distance)` per basis."""
    pieces = gate_chunk(code, gate, coords)  # stim checks its flows on every tile and logical
    results = []
    for init, measure, flipped in memory_bases(gate):
        circuit = memory_experiment(code, d, pieces, init, measure)
        circuit.detector_error_model()  # raises unless every detector and the observable are deterministic
        detectors, observables = circuit.reference_detector_and_observable_signs()
        assert not detectors.any() and list(observables) == [flipped], (detectors, observables)
        noisy = sf.NoiseModel.uniform_depolarizing(1e-3).noisy_circuit(circuit)
        results.append((init, measure, flipped, len(noisy.shortest_graphlike_error())))
    return results


def main(d: int = 3) -> None:
    code = make_surface_code(d)
    code.verify()
    code_input, coords = stimflow_code_input(code)
    automorphisms = autkit.find_code_automorphisms(code_input, kind="css")
    print(f"rotated surface code d={d}: automorphism group order {automorphisms['automorphisms']['order']}")
    families = ("swap-transversal", "transversal-clifford", "fold")
    result = autkit.find_code_gates(code_input, families=families, automorphisms=automorphisms)
    print({family: block["count"] for family, block in result["gates"].items()})
    logical_gates = []
    for block in result["gates"].values():
        for gate in block["gates"]:
            logical_gates.append(gate["logical_ops"])
            memories = ", ".join(
                f"{init} -> {'-' if flipped else '+'}{measure} distance {distance}"
                for init, measure, flipped, distance in check_gate(code, d, gate, coords)
            )
            print(f"{gate['id']}: logical {gate['logical_ops']}; memory {memories}")
    assert [["h", 0]] in logical_gates  # the transversal H with a qubit permutation


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
