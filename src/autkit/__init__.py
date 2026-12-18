"""Automorphism groups, code isomorphism, low-weight codewords and logical Clifford gates.

Names in `__all__` are loaded lazily and follow semantic versioning;
specialized tools live in `autkit.advanced` and type aliases in `autkit.types`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import advanced as advanced
    from . import types as types
    from .api import find_code_automorphisms as find_code_automorphisms
    from .api import find_code_gates as find_code_gates
    from .api import find_code_isomorphism as find_code_isomorphism
    from .api import format_search_report as format_search_report
    from .api import validate_code_isomorphism as validate_code_isomorphism
    from .automorphism.automorphism_finder import find_low_weight_codewords as find_low_weight_codewords
    from .logical.group import clifford_matrix as clifford_matrix
    from .logical.membership import find_logical_group as find_logical_group
    from .logical.membership import logical_gate_membership as logical_gate_membership
    from .matrix_io import load_code as load_code
    from .quantum.circuits import gate_circuits as gate_circuits
    from .quantum.code_isomorphism import QuantumCodeIsomorphismLimitError as QuantumCodeIsomorphismLimitError
    from .quantum.dem_isomorphism import apply_dem_column_permutation as apply_dem_column_permutation
    from .quantum.embedded_codes import EmbeddingSpec as EmbeddingSpec

# name -> (owning module, attribute); `None` names a namespace module outside the stable surface.
_PUBLIC: dict[str, tuple[str, str | None]] = {
    "advanced": ("autkit.advanced", None),
    "types": ("autkit.types", None),
    "load_code": ("autkit.matrix_io", "load_code"),
    "find_code_automorphisms": ("autkit.api", "find_code_automorphisms"),
    "find_low_weight_codewords": ("autkit.automorphism.automorphism_finder", "find_low_weight_codewords"),
    "find_code_isomorphism": ("autkit.api", "find_code_isomorphism"),
    "validate_code_isomorphism": ("autkit.api", "validate_code_isomorphism"),
    "QuantumCodeIsomorphismLimitError": ("autkit.quantum.code_isomorphism", "QuantumCodeIsomorphismLimitError"),
    "apply_dem_column_permutation": ("autkit.quantum.dem_isomorphism", "apply_dem_column_permutation"),
    "EmbeddingSpec": ("autkit.quantum.embedded_codes", "EmbeddingSpec"),
    "find_code_gates": ("autkit.api", "find_code_gates"),
    "gate_circuits": ("autkit.quantum.circuits", "gate_circuits"),
    "find_logical_group": ("autkit.logical.membership", "find_logical_group"),
    "logical_gate_membership": ("autkit.logical.membership", "logical_gate_membership"),
    "clifford_matrix": ("autkit.logical.group", "clifford_matrix"),
    "format_search_report": ("autkit.api", "format_search_report"),
}

__all__ = [name for name, (_, attribute) in _PUBLIC.items() if attribute is not None]


def __getattr__(name: str) -> Any:
    """Import one stable facade name or namespace on first access."""
    if name == "__version__":
        from importlib.metadata import version

        return version("autkit")
    if name not in _PUBLIC:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _PUBLIC[name]
    module = importlib.import_module(module_name)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Advertise the stable facade and the namespaces."""
    return sorted(_PUBLIC)
