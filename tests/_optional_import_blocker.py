"""Import hook that hides optional extras and unshipped `autkit.*` modules."""

from __future__ import annotations

import importlib.abc
import sys
from pathlib import Path

OPTIONAL_EXTRAS = frozenset({"scipy", "stim", "stimflow", "qiskit", "matplotlib", "pylatexenc"})
PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "src" / "autkit"
_ABSENT = object()


class OptionalImportBlocker(importlib.abc.MetaPathFinder):
    """Hide optional extras and reject any `autkit.*` module that the package does not ship."""

    def __enter__(self) -> OptionalImportBlocker:
        # A None entry in sys.modules is how Python marks a module as unimportable:
        # `import` raises ModuleNotFoundError and `find_spec` returns None.
        self._saved = {name: sys.modules.get(name, _ABSENT) for name in OPTIONAL_EXTRAS}
        for name in OPTIONAL_EXTRAS:
            sys.modules[name] = None  # type: ignore[assignment]
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, *exc_info: object) -> None:
        sys.meta_path.remove(self)
        for name, module in self._saved.items():
            if module is _ABSENT:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    def find_spec(self, fullname, path=None, target=None):
        del path, target
        parts = fullname.split(".")
        if parts[0] in OPTIONAL_EXTRAS:
            raise ImportError(f"blocked optional import: {fullname}")
        if parts[0] != "autkit" or len(parts) == 1:
            return None
        base = PACKAGE_ROOT.joinpath(*parts[1:])
        shipped = (
            base.with_suffix(".py").is_file()
            or (base / "__init__.py").is_file()
            or any(base.parent.glob(f"{parts[-1]}.*.so"))
        )
        if not shipped:
            raise ImportError(f"blocked unshipped import: {fullname}")
        return None
