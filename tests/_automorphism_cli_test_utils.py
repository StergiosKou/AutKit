#!/usr/bin/env python3

"""Skip guards for optional native helpers (automorphisms, css_logical)."""

from __future__ import annotations

import pytest


def css_logical_ok(ext_available, helper_name: str) -> bool:
    """True when a css_logical backend (nanobind extension or CLI helper) is available."""
    return bool(ext_available()) or cli_ok(helper_name)


def cli_ok(helper_name: str) -> bool:
    """True when the named native CLI helper resolves to an existing executable."""
    from autkit.bindings import _runtime as _binding_runtime

    return _binding_runtime.has_executable(_binding_runtime.resolve_cmd_path(helper_name))


def require_cli(helper_name: str) -> None:
    """Skip the current test unless a named native CLI helper is available."""
    if not cli_ok(helper_name):
        pytest.skip(f"{helper_name} binary not built")


def require_automorphisms_backend() -> None:
    """Skip unless either the automorphisms extension or CLI is available."""
    from autkit.automorphism.native_runtime import _automorphism_native_extension_available

    if not (_automorphism_native_extension_available() or cli_ok("automorphisms")):
        pytest.skip("automorphisms backend (nanobind extension or CLI) not built")
