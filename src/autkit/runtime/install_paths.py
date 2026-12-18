"""Locate the source checkout that holds this package, when there is one."""

from __future__ import annotations

import os
from pathlib import Path

_SOURCE_TREE_MARKERS = (
    ("Makefile",),
    ("src", "cpp", "core", "desauto", "automorphisms.cpp"),
    ("third_party", "leon", "src", "Makefile"),
    ("scripts", "build_leon.sh"),
)


def missing_source_tree_entries(root: str | os.PathLike[str] | None) -> list[str]:
    """Return the required marker paths missing from one source checkout root."""
    base = "" if root is None else str(root).strip()
    if not base or not os.path.isdir(base):
        return ["/".join(parts) for parts in _SOURCE_TREE_MARKERS]
    return [os.path.join(*parts) for parts in _SOURCE_TREE_MARKERS if not os.path.exists(os.path.join(base, *parts))]


def looks_like_source_tree(root: str | os.PathLike[str] | None) -> bool:
    """Return whether `root` looks like an autkit source checkout."""
    return not missing_source_tree_entries(root)


def checkout_root(package_dir: str | os.PathLike[str]) -> str | None:
    """The source checkout whose `src/` holds the package directory, or `None` for an installed package.

    Args:
        package_dir: Directory of the `autkit` package itself.

    Returns:
        The absolute checkout root when `package_dir` is `<root>/src/autkit`
        and `<root>` carries the native build files, otherwise `None`.
    """
    package = Path(package_dir).resolve()
    if package.parent.name != "src":
        return None
    root = package.parent.parent
    return str(root) if looks_like_source_tree(root) else None
