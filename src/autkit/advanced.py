"""Codeword stores, code invariants, detector error models and StimFlow integration.

Names in `__all__` may change in a minor release; importing this module loads its engines.
"""

from __future__ import annotations

from .automorphism.aut_maps import apply_automorphism
from .automorphism.direct_sum import code_components
from .bindings._transport import HelperMemoryLimitError
from .logical.group import Limits
from .low_weight._low_weight_common import compute_weight_enumerator
from .low_weight.exceptions import CompletionNotEstablishedError
from .quantum.codeword_store import load_low_weight_codewords, save_low_weight_codewords
from .quantum.dem_detectors import LowWeightDetectors, find_low_weight_detectors
from .quantum.dem_matrices import (
    DemIsomorphismBudget,
    DemIsomorphismLimitError,
    DemPreparationReport,
    DemPreprocessBudget,
    DemPreprocessLimitError,
    DetectorCoordinateFilter,
    PreparedDemMatrix,
    chromobius_coordinate_filter,
    prepare_dem_code_matrix,
)
from .quantum.distance import code_distance
from .quantum.stimflow_chunks import GateChunk, gate_chunk, stimflow_code_input

__all__ = [
    "CompletionNotEstablishedError",
    "DemIsomorphismBudget",
    "DemIsomorphismLimitError",
    "DemPreparationReport",
    "DemPreprocessBudget",
    "DemPreprocessLimitError",
    "DetectorCoordinateFilter",
    "GateChunk",
    "HelperMemoryLimitError",
    "Limits",
    "LowWeightDetectors",
    "PreparedDemMatrix",
    "apply_automorphism",
    "chromobius_coordinate_filter",
    "code_components",
    "code_distance",
    "compute_weight_enumerator",
    "find_low_weight_detectors",
    "gate_chunk",
    "load_low_weight_codewords",
    "prepare_dem_code_matrix",
    "save_low_weight_codewords",
    "stimflow_code_input",
]
