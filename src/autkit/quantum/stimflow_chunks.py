"""Convert found gates to StimFlow chunks.

Install the stimflow extra to use these functions.
Observable names follow individual logical images through each gate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import stimflow as sf


def _pauli_row(pauli_map: Any, index: Mapping[complex, int]) -> np.ndarray:
    """One `stimflow.PauliMap` as an `[X|Z]` row in autkit's qubit order."""
    row = np.zeros(2 * len(index), dtype=np.uint8)
    for q, pauli in pauli_map.items():
        row[index[q]] = pauli in "XY"
        row[len(index) + index[q]] = pauli in "ZY"
    return row


def stimflow_code_input(code: sf.StabilizerCode) -> tuple[dict[str, np.ndarray], list[complex]]:
    """Convert a StimFlow stabilizer code to AutKit input (requires extra `stimflow`).

    Args:
        code: `stimflow.StabilizerCode` with `(X, Z)` logical pairs.

    Returns:
        `(code_input, coords)`, where `code_input` is a CSS or symplectic dict and
        `coords[i]` is the StimFlow coordinate of AutKit qubit `i`.
    """
    import stimflow as sf

    coords = list(sf.sorted_complex(code.data_set))
    index = {q: i for i, q in enumerate(coords)}
    n = len(coords)
    rows = np.array([_pauli_row(tile.to_pauli_map(), index) for tile in code.tiles], dtype=np.uint8).reshape(
        len(code.tiles), 2 * n
    )
    lx = np.array([_pauli_row(x, index) for x, _z in code.logicals], dtype=np.uint8).reshape(-1, 2 * n)
    lz = np.array([_pauli_row(z, index) for _x, z in code.logicals], dtype=np.uint8).reshape(-1, 2 * n)
    x_rows = rows[~rows[:, n:].any(axis=1)]
    z_rows = rows[~rows[:, :n].any(axis=1)]
    if len(x_rows) + len(z_rows) == len(rows) and not lx[:, n:].any() and not lz[:, :n].any():
        return {"hx": x_rows[:, :n], "hz": z_rows[:, n:], "lx": lx[:, :n], "lz": lz[:, n:]}, coords
    return {"stabilizers": rows, "lx": lx, "lz": lz}, coords


def _renamed(pauli_map: Any, names: Mapping[Any, Any]) -> Any:
    """`pauli_map` with its observable name replaced by `names[obs_name]`; unnamed maps are unchanged."""
    if pauli_map.obs_name is None:
        return pauli_map
    return pauli_map.with_obs_name(names[pauli_map.obs_name])


@dataclass(frozen=True)
class GateChunk:
    """Verified StimFlow circuit chunk, reflow and relabeled output code for a physical gate.

    Attributes:
        chunk: `stimflow.Chunk` with gate circuit and signed tile/logical flows (final SWAPs relabeled).
        reflow: `stimflow.ChunkReflow` rewriting `chunk` outputs to `code_after` tiles and logicals.
        code_after: Relabeled `stimflow.StabilizerCode` with updated observable names.
        relabel: Mapping from pre-gate data-qubit coordinates to post-gate coordinates.
        obs_names: Mapping from pre-gate observable names to `code_after` observable names.
    """

    chunk: sf.Chunk
    reflow: sf.ChunkReflow
    code_after: sf.StabilizerCode
    relabel: dict[complex, complex]
    obs_names: dict[Any, Any]

    def after(self, chunk: sf.Chunk) -> sf.Chunk:
        """Transform `chunk` to the coordinates and observable names of `code_after`."""
        moved = chunk.with_transformed_coords(lambda q: self.relabel.get(q, q))
        names = self.obs_names
        # A flow's start and end are PauliMaps (empty ones included) that carry its observable name.
        flows = [
            flow
            if flow.obs_name is None
            else flow.with_edits(start=_renamed(flow.start, names), end=_renamed(flow.end, names))
            for flow in moved.flows
        ]
        return moved.with_edits(
            flows=flows,
            discarded_inputs=[_renamed(p, names) for p in moved.discarded_inputs],
            discarded_outputs=[_renamed(p, names) for p in moved.discarded_outputs],
        )


def gate_chunk(code: sf.StabilizerCode, gate: Mapping[str, Any], coords: Sequence[complex]) -> GateChunk:
    """Convert a found gate to verified StimFlow pieces (requires extra `stimflow`).

    Args:
        code: `stimflow.StabilizerCode` used for the gate search.
        gate: Gate row from `find_code_gates` containing `physical_ops`.
        coords: Qubit coordinate list returned by `stimflow_code_input`.

    Returns:
        Verified `GateChunk` with `TICK`-layered circuit, reflow and relabeled code.

    Raises:
        ValueError: The gate mixes multiple logical observables or fails stabilizer preservation.
    """
    import stim
    import stimflow as sf

    from ..logical.gate_export import _stim_instruction

    n = len(coords)
    ops = [tuple(op) for op in gate["physical_ops"]]
    end = len(ops)
    while end and str(ops[end - 1][0]) == "swap":
        end -= 1
    holder = list(range(n))  # holder[q]: the qubit whose state the final SWAPs bring to qubit q
    for _swap, a, b in ops[end:]:
        holder[int(a)], holder[int(b)] = holder[int(b)], holder[int(a)]
    relabel = {coords[q]: coords[holder[q]] for q in range(n) if holder[q] != q}

    # As-soon-as-possible layers, so that no qubit is used twice between TICKs.
    layers: list[list[str]] = []
    depth = [0] * n
    for op in ops[:end]:
        instruction = _stim_instruction(op)
        if instruction is None:
            continue
        qubits = [int(q) for q in instruction.split()[1:]]
        layer = max(depth[q] for q in qubits)
        if layer == len(layers):
            layers.append([])
        layers[layer].append(instruction)
        for q in qubits:
            depth[q] = layer + 1
    circuit = stim.Circuit("\nTICK\n".join("\n".join(layer) for layer in layers))
    tableau = stim.Tableau.from_circuit(circuit + stim.Circuit(f"I {n - 1}"))
    q2i = {q: i for i, q in enumerate(coords)}

    def flow(start: Any) -> Any:
        pauli = stim.PauliString(n)
        for q, p in start.items():
            pauli[q2i[q]] = p
        image = tableau(pauli)
        end_map = sf.PauliMap({coords[q]: "_XYZ"[p] for q, p in enumerate(image) if p}, obs_name=start.obs_name)
        return sf.Flow(start=start, end=end_map, sign=image.sign == -1)

    chunk = sf.Chunk(
        circuit,
        flows=[flow(tile.to_pauli_map()) for tile in code.tiles] + [flow(obs) for obs in code.flat_logicals],
        q2i=q2i,
    )
    chunk.verify(expected_in=code)

    # Build the output code from the relabeled roles and chunk outputs.
    moved = code.with_transformed_coords(lambda q: relabel.get(q, q))
    tiles = [tile.to_pauli_map() for tile in moved.tiles]
    logicals = list(moved.flat_logicals)
    outputs = [f.end for f in chunk.flows]
    solved = sf.ChunkReflow.from_auto_rewrite(inputs=outputs, out2in=dict.fromkeys(tiles + logicals, "auto")).out2in
    names: dict[Any, Any] = {}
    for logical in logicals:
        sources = {inp.obs_name for inp in solved[logical] if inp.obs_name is not None}
        if len(sources) != 1:
            raise ValueError(
                f"the logical {logical.obs_name!r} after the gate is the image of the logicals "
                f"{sorted(map(str, sources))} up to stabilizers, not of exactly one, so the gate has no "
                "name-preserving StimFlow reflow"
            )
        names[logical.obs_name] = sources.pop()
    if len(set(names.values())) != len(names):
        raise ValueError("two logicals after the gate are images of the same logical")
    for tile in tiles:
        if any(inp.obs_name is not None for inp in solved[tile]):
            raise ValueError("a tile after the gate needs a logical image; the gate does not preserve the stabilizers")
    reflow = sf.ChunkReflow({_renamed(key, names): inp for key, inp in solved.items()})
    code_after = moved.with_edits(logicals=[(_renamed(x, names), _renamed(z, names)) for x, z in moved.logicals])
    reflow.verify(expected_in=chunk.end_interface(), expected_out=code_after)
    return GateChunk(chunk=chunk, reflow=reflow, code_after=code_after, relabel=relabel, obs_names=names)


__all__ = ["GateChunk", "gate_chunk", "stimflow_code_input"]
