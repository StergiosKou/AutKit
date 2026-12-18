"""The gates of the StimFlow rotated surface code as StimFlow chunks inside a memory experiment, and
the observable naming and conversion rules of the chunks."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from _test_paths import ROOT

import autkit
from autkit.advanced import gate_chunk, stimflow_code_input

pytest.importorskip("stimflow")

_SPEC = importlib.util.spec_from_file_location("surface_code_stimflow", ROOT / "examples" / "surface_code_stimflow.py")
assert _SPEC is not None and _SPEC.loader is not None
example = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(example)

_D = 3


@pytest.fixture(scope="module")
def surface_gates():
    code = example.make_surface_code(_D)
    code_input, coords = stimflow_code_input(code)
    result = autkit.find_code_gates(
        code_input, families=("swap-transversal", "transversal-clifford", "fold"), seed=7, threads=1
    )
    return code, code_input, coords, result


def test_the_surface_code_converts_to_its_css_input(surface_gates) -> None:
    code, code_input, coords, result = surface_gates
    assert set(code_input) == {"hx", "hz", "lx", "lz"} and len(coords) == _D * _D
    assert code_input["hx"].shape == code_input["hz"].shape == ((_D * _D - 1) // 2, _D * _D)
    # The logicals are the StimFlow ones: X on the left column, Z on the bottom row.
    assert [coords[q] for q in np.flatnonzero(code_input["lx"][0])] == [complex(0, y) for y in range(_D)]
    assert [coords[q] for q in np.flatnonzero(code_input["lz"][0])] == [complex(x, 0) for x in range(_D)]
    assert result["status"] == "ok" and result["automorphisms"]["group_scope"] == "full-code-group"


def test_every_gate_compiles_into_memory_experiments_in_both_bases(surface_gates) -> None:
    """Each chunk verifies; in both bases the noiseless circuit gives the outcome the logical circuit predicts."""
    code, _code_input, coords, result = surface_gates
    logical = []
    for block in result["gates"].values():
        assert block["gates"]
        for gate in block["gates"]:
            assert len(example.check_gate(code, _D, gate, coords)) == 2, gate["id"]
            logical.append(gate["logical_ops"])
    assert [["h", 0]] in logical


def test_a_final_qubit_permutation_becomes_a_relabeling(surface_gates) -> None:
    code, _code_input, coords, result = surface_gates
    hadamard = next(g for g in result["gates"]["swap-transversal"]["gates"] if g["logical_ops"] == [["h", 0]])
    pieces = gate_chunk(code, hadamard, coords)
    assert "SWAP" not in str(pieces.chunk.circuit) and pieces.relabel
    assert sorted(pieces.relabel, key=lambda q: (q.real, q.imag)) == sorted(
        pieces.relabel.values(), key=lambda q: (q.real, q.imag)
    )
    # The X observable is the Z-type logical after the gate.
    names = {obs.obs_name: set(obs.values()) for obs in pieces.code_after.flat_logicals}
    assert names == {"X": {"Z"}, "Z": {"X"}}


def _two_qubit_code_without_tiles():
    import stimflow as sf

    logicals = [
        (sf.PauliMap({0: "X"}, obs_name=0), sf.PauliMap({0: "Z"}, obs_name=1)),
        (sf.PauliMap({1: "X"}, obs_name=2), sf.PauliMap({1: "Z"}, obs_name=3)),
    ]
    return sf.StabilizerCode(sf.Patch([]), logicals=logicals)


def test_a_code_without_tiles_converts_with_empty_check_matrices() -> None:
    code_input, coords = stimflow_code_input(_two_qubit_code_without_tiles())
    assert code_input["hx"].shape == code_input["hz"].shape == (0, 2) and len(coords) == 2


def test_logicals_named_zero_are_renamed_by_their_source() -> None:
    """Names are derived from the source logical, including the falsy name 0."""
    code = _two_qubit_code_without_tiles()
    _code_input, coords = stimflow_code_input(code)
    pieces = gate_chunk(code, {"physical_ops": [["h", 0], ["h", 1], ["swap", 0, 1]]}, coords)
    assert pieces.obs_names == {0: 3, 1: 2, 2: 1, 3: 0}
    assert {obs.obs_name for obs in pieces.code_after.flat_logicals} == {0, 1, 2, 3}
    assert all(key.obs_name is not None for key in pieces.reflow.out2in)


def test_a_gate_mixing_logicals_has_no_name_preserving_reflow() -> None:
    code = _two_qubit_code_without_tiles()
    _code_input, coords = stimflow_code_input(code)
    with pytest.raises(ValueError, match="not of exactly one"):
        gate_chunk(code, {"physical_ops": [["cx", 0, 1]]}, coords)


def test_after_renames_flows_and_discards(surface_gates) -> None:
    """Moved chunks carry the names of `code_after` in their flows and in their discarded inputs and outputs."""
    import stimflow as sf

    code, _code_input, coords, result = surface_gates
    hadamard = next(g for g in result["gates"]["swap-transversal"]["gates"] if g["logical_ops"] == [["h", 0]])
    pieces = gate_chunk(code, hadamard, coords)
    measure = code.transversal_measure_chunk(basis="Z")
    moved = pieces.after(measure)
    assert {flow.obs_name for flow in moved.flows if flow.obs_name is not None} == {"X"}
    x_logical, z_logical = code.logicals[0]
    discarding = sf.Chunk(
        measure.circuit, flows=[], q2i=measure.q2i, discarded_inputs=[z_logical], discarded_outputs=[x_logical]
    )
    moved = pieces.after(discarding)
    assert [p.obs_name for p in moved.discarded_inputs] == ["X"]
    assert [p.obs_name for p in moved.discarded_outputs] == ["Z"]
    # Prepare X, apply H and measure the moved Z-basis chunk of the code: one deterministic observable.
    compiler = sf.ChunkCompiler()
    compiler.append(code.transversal_init_chunk(basis="X"))
    compiler.append(pieces.chunk)
    compiler.append(pieces.reflow)
    compiler.append(pieces.after(measure))
    circuit = compiler.finish_circuit()
    assert circuit.num_observables == 1
    circuit.detector_error_model()
