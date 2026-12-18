"""Option vocabularies shared by the CLI parsers and the engines.

Plain tuples only, with no imports: `autkit <command> --help` and a rejected option read them without loading numpy
or the search engines. The engine modules re-export these names, so there is one definition of each.
"""

from __future__ import annotations

LOW_WEIGHT_METHOD_CHOICES: tuple[str, ...] = (
    "random-ge",
    "stern",
    "bz",
    "count",
)
"""Canonical public low-weight generation method labels, in CLI/help order."""

COMPLETION_MODE_OFF = "off"
COMPLETION_MODE_AUTO_SMALL = "auto-small"
COMPLETION_MODE_REQUIRED = "required"
LOW_WEIGHT_COMPLETION_MODES: tuple[str, ...] = (
    COMPLETION_MODE_OFF,
    COMPLETION_MODE_AUTO_SMALL,
    COMPLETION_MODE_REQUIRED,
)
"""Tri-state control over automatic exact completion, in escalating strength."""

LW_SEARCH_REPRESENTATION_TRIPLED = "tripled"
LW_SEARCH_REPRESENTATION_SYMPLECTIC = "symplectic"
LW_SEARCH_REPRESENTATION_CSS_SPLIT = "css-split"
LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT = "lc-css-split"
LW_SEARCH_REPRESENTATION_CHOICES = (
    LW_SEARCH_REPRESENTATION_TRIPLED,
    LW_SEARCH_REPRESENTATION_SYMPLECTIC,
    LW_SEARCH_REPRESENTATION_CSS_SPLIT,
    LW_SEARCH_REPRESENTATION_LC_CSS_SPLIT,
)

AUTOMORPHISM_KINDS = (
    "classical",
    "css",
    "qpcm",
    "embedded",
)

GATE_FAMILIES = (
    "swap-transversal",
    "fold",
    "diagonal",
    "transversal-clifford",
    "two-block-cx",
    "depth-one",
)

# The file formats of `export_gate_families`, and the default selection.
EXPORT_FORMATS = ("json", "txt", "qasm", "stim", "pkl")
DEFAULT_EXPORT_FORMATS = ("json", "txt", "qasm", "stim")
