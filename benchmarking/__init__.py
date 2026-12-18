"""Benchmark drivers and their shared helpers.

`python -m benchmarking` lists the drivers. When this checkout's extensions
are built in place, the package puts its own `src/` first on `sys.path`, so a
benchmark always measures the source tree it belongs to.
"""

from __future__ import annotations

import importlib.machinery
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE_SRC = _REPO_ROOT / "src"
_LOCAL_PACKAGE_DIR = _PACKAGE_SRC / "autkit"

# A source tree whose extensions were built in place (editable install or ``make``).
_BUILT_IN_PLACE = any(
    (_LOCAL_PACKAGE_DIR / f"_stern_ge_lw_native{suffix}").is_file() for suffix in importlib.machinery.EXTENSION_SUFFIXES
)

if _BUILT_IN_PLACE:
    _already = sys.modules.get("autkit")
    if _already is not None:
        _resolved = Path(getattr(_already, "__file__", "")).resolve().parent
        if _resolved != _LOCAL_PACKAGE_DIR.resolve():
            raise ImportError(
                "autkit was already imported from "
                f"{_resolved!s} but this benchmarking package belongs to "
                f"{_LOCAL_PACKAGE_DIR.resolve()!s}; start the process with this "
                "checkout's src directory first on sys.path"
            )
    elif str(_PACKAGE_SRC) != (sys.path[0] if sys.path else ""):
        sys.path.insert(0, str(_PACKAGE_SRC))
