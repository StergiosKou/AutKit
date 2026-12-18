"""``docs/cli.md`` holds the live ``--help`` of every command (``tools/generate_cli_reference.py``)."""

from __future__ import annotations

import importlib
import sys

from _test_paths import ROOT


def _reference():
    saved = list(sys.path)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        return importlib.import_module("generate_cli_reference")
    finally:
        sys.path[:] = saved  # the generator also puts src/ first


def test_cli_reference_matches_the_help() -> None:
    reference = _reference()
    page = reference.PAGE.read_text(encoding="utf-8")
    commands = [match.group("command") for match in reference.SECTION.finditer(page)]
    assert commands == [
        "automorphisms",
        "gates",
        "doctor",
    ]
    assert reference.render(page) == page, "run tools/generate_cli_reference.py"
