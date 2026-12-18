"""Low-weight detector bases for Stim circuits.

Detector weight counts the distinct error effects that flip it.
A basis is proved minimal when minimal_certified is True.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from .._defaults import DEFAULT_SEED
from .._linalg.gf2_rref import gf2_independent_row_mask, gf2_rank
from .._linalg.gf2_solve import GF2SolvePlan
from ..automorphism.binary_code_helpers import sorted_unique_binary_rows
from ..runtime.deadline import remaining_sec, run_bounded

if TYPE_CHECKING:
    import stim

__all__ = ["LowWeightDetectors", "find_low_weight_detectors"]


@dataclass(frozen=True, slots=True, eq=False)
class LowWeightDetectors:
    """Low-weight detector basis and the `stim.Circuit` re-annotated with it.

    Attributes:
        circuit: Flattened circuit with `REPEAT` unrolled and `DETECTOR` records replaced.
        measurement_sets: Sorted absolute measurement indices for each new detector.
        coordinates: Detector coordinates inherited from the highest-index input detector in each XOR.
        change_of_basis: Binary matrix satisfying `change_of_basis @ detector_matrix % 2 == matrix`.
        detector_matrix: Input effect-parity DEM matrix (one row per input detector).
        matrix: Effect-parity DEM matrix of the new detector basis.
        probabilities: Column error priors after odd-parity duplicate merging.
        minimal_certified: `True` when exhaustive rowspace enumeration proves minimum total basis weight.
        search: Low-weight codeword search payload.
    """

    circuit: stim.Circuit
    measurement_sets: tuple[tuple[int, ...], ...]
    coordinates: tuple[tuple[float, ...], ...]
    change_of_basis: np.ndarray
    detector_matrix: np.ndarray
    matrix: np.ndarray
    probabilities: np.ndarray
    minimal_certified: bool
    search: dict[str, Any]


def _detector_annotations(
    flat: stim.Circuit,
) -> tuple[list[frozenset[int]], list[tuple[float, ...]], list[int]]:
    """The measurement sets and coordinates of each detector, and the record count after each instruction."""
    import stim

    records: list[frozenset[int]] = []
    coordinates: list[tuple[float, ...]] = []
    measured_after: list[int] = []
    measured = 0
    single = stim.Circuit()
    for idx, instruction in enumerate(flat):
        if (idx & 1023) == 0:
            remaining_sec()
        if instruction.name == "DETECTOR":
            members: set[int] = set()
            for target in instruction.targets_copy():
                members ^= {measured + target.value}
            records.append(frozenset(members))
            coordinates.append(tuple(instruction.gate_args_copy()))
        else:
            single.clear()
            single.append(instruction)
            measured += single.num_measurements
        measured_after.append(measured)
    return records, coordinates, measured_after


def _reannotated(
    flat: stim.Circuit,
    measured_after: list[int],
    measurement_sets: list[tuple[int, ...]],
    coordinates: list[tuple[float, ...]],
) -> stim.Circuit:
    """`flat` with its detectors replaced, each new detector after its latest measurement."""
    import stim

    out = stim.Circuit()
    pending = 0
    for idx, (instruction, measured) in enumerate(zip(flat, measured_after, strict=True)):
        if (idx & 1023) == 0:
            remaining_sec()
        if instruction.name == "DETECTOR":
            continue
        out.append(instruction)
        while pending < len(measurement_sets) and measurement_sets[pending][-1] < measured:
            targets = [stim.target_rec(record - measured) for record in measurement_sets[pending]]
            out.append("DETECTOR", targets, list(coordinates[pending]))
            pending += 1
    return out


def _minimality_certified(
    search: Mapping[str, Any], params: Mapping[str, object] | None, *, rows_span_rank: bool
) -> bool:
    """Whether every weight class through the spanning frontier was exhausted.

    Completing the classes a search discovered says nothing about lighter
    classes it never reached, so only the whole-rowspace enumeration counts,
    and only when no weight floor removed its lightest classes.
    """
    floor = int(cast(int, (params or {}).get("weightFloor", 0)) or 0)
    return (
        rows_span_rank
        and search.get("low_weight_stop_reason") == "exhaustive-rowspace"
        and search.get("completion_mode") == "exhaustive-rowspace"
        and search.get("completion_exact") is True
        and search.get("completion_spans_input_rank") is True
        and floor <= 1
    )


def find_low_weight_detectors(
    circuit: stim.Circuit,
    *,
    low_weight_method: Literal["stern", "random-ge"] = "stern",
    low_weight_params: Mapping[str, object] | None = None,
    trials: int | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    timeout_sec: float | None = None,
) -> LowWeightDetectors | None:
    """Re-annotate a Stim circuit with a low-weight detector basis.

    Args:
        circuit: `stim.Circuit` with deterministic detectors.
        low_weight_method: `"stern"` (default) or `"random-ge"`.
        low_weight_params: Method tuning parameters (`None` uses defaults).
        trials: Sampler evaluation budget (`None` stops at saturation and stability).
        seed: Random seed.
        threads: Worker thread limit (`0` uses available CPUs, `-1` all hardware threads).
        timeout_sec: Whole-call deadline in seconds (`None` or `0` is unbounded).

    Returns:
        `LowWeightDetectors` ordered by latest measurement, or `None` on timeout.

    Raises:
        TypeError: `circuit` is not a `stim.Circuit`.
        ValueError: The circuit's detector error model or method is invalid.
    """
    import stim

    if not isinstance(circuit, stim.Circuit):
        raise TypeError(f"circuit must be a stim.Circuit, got {type(circuit).__name__}")
    if low_weight_method not in ("stern", "random-ge"):
        raise ValueError(
            f"find_low_weight_detectors supports low_weight_method 'stern' or 'random-ge', got {low_weight_method!r}"
        )

    def run() -> LowWeightDetectors:
        from ..automorphism.automorphism_finder import find_low_weight_codewords
        from .dem_matrices import prepare_dem_code_matrix

        flat = circuit.flattened()
        input_sets, input_coordinates, measured_after = _detector_annotations(flat)
        prepared = prepare_dem_code_matrix(
            flat,
            row_scope="detectors",
            duplicate_semantics="effect-parity",
            reduce_rows=False,
            timeout_sec=None,
        )
        detector_matrix = np.array(prepared.matrix, dtype=np.uint8)
        rank = gf2_rank(detector_matrix)
        from ..low_weight._low_weight_common import canonical_ge_update
        from ..low_weight.method_params import validate_method_params

        if low_weight_params is not None:
            validate_method_params(low_weight_method, low_weight_params)
        if trials is not None and (isinstance(trials, bool) or not isinstance(trials, int) or trials <= 0):
            raise ValueError("trials must be a positive int or None")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < -1:
            raise ValueError("threads must be an int >= -1")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= (1 << 64):
            raise ValueError("seed must be an integer in [0, 2**64 - 1]")
        rows_span_rank = True
        if rank:
            cc1_stern = (
                low_weight_method == "stern"
                and canonical_ge_update((low_weight_params or {}).get("geUpdate", "uniform")) == "cc1"
            )
            use_stab_target = 0 if (trials is not None or cc1_stern) else 100
            search, rows = find_low_weight_codewords(
                detector_matrix,
                low_weight_method=low_weight_method,
                low_weight_params=low_weight_params,
                trials=trials,
                stab_target=use_stab_target,
                seed=seed,
                threads=threads,
                timeout_sec=None,
            )
            from ..automorphism.search_policy import enumeration_warnings

            # Name only what this call's caller set: stab_target is this function's own, and Stern its default.
            search["warnings"] = enumeration_warnings(
                search,
                {"low_weight_method": low_weight_method, "trials": trials, "low_weight_params": low_weight_params},
                default_method="stern",
            )
            rows_u8 = np.asarray(rows, dtype=np.uint8)
            rows_span_rank = int(gf2_rank(rows_u8)) == int(rank)
            candidates = np.vstack([rows_u8, detector_matrix])
        else:
            search = {}
            candidates = detector_matrix
        candidates = sorted_unique_binary_rows(candidates[candidates.any(axis=1)]).view(np.uint8)
        new: list[tuple[tuple[int, ...], tuple[float, ...], tuple[int, ...], np.ndarray]] = []
        for idx, (row, combination) in enumerate(
            zip(candidates, GF2SolvePlan(detector_matrix).solve_many(candidates), strict=True)
        ):
            if (idx & 255) == 0:
                remaining_sec()
            if combination is None:
                raise RuntimeError("a low-weight row is outside the detector rowspace")
            members: set[int] = set()
            for detector in combination:
                members ^= input_sets[detector]
            new.append((tuple(sorted(members)), input_coordinates[max(combination)], combination, row))
        new.sort(key=lambda item: (int(item[3].sum()), len(item[0]), np.packbits(item[3]).tobytes()))
        ordered = np.array([row for *_, row in new], dtype=np.uint8).reshape(len(new), detector_matrix.shape[1])
        keep = gf2_independent_row_mask(ordered, target_rank=rank)
        new = [item for item, kept in zip(new, keep, strict=True) if kept]
        new.sort(key=lambda item: (item[0][-1], item[0]))

        change_of_basis = np.zeros((rank, detector_matrix.shape[0]), dtype=np.uint8)
        for index, (_records, _coordinates, combination, _row) in enumerate(new):
            change_of_basis[index, list(combination)] = 1
        measurement_sets = [records for records, *_ in new]
        coordinates = [coordinates for _records, coordinates, *_ in new]
        matrix = np.array([row for *_, row in new], dtype=np.uint8).reshape(rank, detector_matrix.shape[1])
        probabilities = np.array(prepared.probabilities, dtype=np.float64)
        for arr in (change_of_basis, detector_matrix, matrix, probabilities):
            arr.setflags(write=False)
        return LowWeightDetectors(
            circuit=_reannotated(flat, measured_after, measurement_sets, coordinates),
            measurement_sets=tuple(measurement_sets),
            coordinates=tuple(coordinates),
            change_of_basis=change_of_basis,
            detector_matrix=detector_matrix,
            matrix=matrix,
            probabilities=probabilities,
            minimal_certified=rank == 0
            or _minimality_certified(search, low_weight_params, rows_span_rank=rows_span_rank),
            search=search,
        )

    return run_bounded(timeout_sec, run, lambda _message: None)
