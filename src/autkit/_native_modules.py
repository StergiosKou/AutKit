"""In-tree nanobind native extension module names.

`autkit.console.doctor` and `setup.py` read `NATIVE_EXTENSION_NAMES`; this
module has no dependencies so it imports without compiled extensions.
"""

from __future__ import annotations

#: Extension module names (`autkit.<name>`).
NATIVE_EXTENSION_NAMES: tuple[str, ...] = (
    "_automorphism_native",
    "_graph_build_native",
    "_graph_aut_native",
    "_graph_pipeline_native",
    "_css_logical_comm_native",
    "_css_logical_diag_native",
    "_stern_ge_lw_native",
    "_bz_lw_native",
    "_logical_group_native",
)

__all__ = ["NATIVE_EXTENSION_NAMES"]
