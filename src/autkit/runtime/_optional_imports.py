"""Explicit optional-import helpers for external and native integrations."""

from __future__ import annotations

import importlib
import importlib.util
import warnings
from types import ModuleType


def optional_module(module_name: str) -> ModuleType | None:
    """Import an optional module only when it is installed.

    Missing optional dependencies return `None`. If a module is present but
    fails while importing, the original import error propagates so packaging
    or ABI problems remain actionable.
    """
    name = str(module_name)
    try:
        spec = importlib.util.find_spec(name)
    except ModuleNotFoundError as exc:
        missing = str(getattr(exc, "name", "") or (exc.args[0] if exc.args else ""))
        if missing == name or name.startswith(f"{missing}."):
            return None
        raise
    if spec is None:
        return None
    return importlib.import_module(name)


def optional_native_package_module(package: str | None, module_name: str) -> ModuleType | None:
    """Import an optional native extension without making package import brittle.

    An extension that cannot load after a Python, OpenMP, or compiler change
    gives `None` with a warning: the package stays importable, so the doctor
    and the build tools can report and repair it. An extension built from
    mismatched native sources raises `StaleNativeBuildError` (`runtime.native_build`).

    Raises:
        StaleNativeBuildError: The extension was built from other native sources.
    """
    from .native_build import require_current_build

    name = str(module_name)
    # Native extensions live at the top-level package root (e.g. `autkit`),
    # so resolve against the top package; callers in any submodule (e.g.
    # `autkit.quantum`) resolve the same module.
    top = package.split(".", 1)[0] if package else None
    full_name = f"{top}.{name}" if top else name
    try:
        module = optional_module(full_name)
    except (ImportError, OSError) as exc:
        warnings.warn(
            f"optional native module {full_name!r} could not be imported; "
            f"the calls that need it run its helper executable where one exists and raise otherwise: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if module is not None and getattr(module, "__file__", None):
        require_current_build(str(module.__file__))
    return module
