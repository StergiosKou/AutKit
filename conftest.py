"""Session guard for every test run of this checkout (`tests/` and `benchmarking/tests`)."""

from __future__ import annotations

import importlib.util
import sys

import pytest


def pytest_sessionstart(session: pytest.Session) -> None:
    """End the run before it starts when the native build is stale.

    A helper or extension built from other sources than the checkout now holds
    fails tests for reasons that are not the code's (an option it does not
    know, older behaviour), and the package refuses to run it anyway. One
    message with the rebuild command replaces those failures.
    """
    if hasattr(session.config, "workerinput"):
        return  # an xdist worker: the controller has checked
    from autkit.console.doctor import stale_native_builds

    stale = stale_native_builds()
    if stale:
        pytest.exit("\n".join(["the native build is stale:", *(f"  {note}" for note in stale)]), returncode=1)


def other_interpreter_note() -> list[str]:
    """The lines that say the native tests skipped because the extensions were built for another interpreter."""
    from autkit._native_modules import NATIVE_EXTENSION_NAMES
    from autkit.runtime import native_build

    missing = [name for name in NATIVE_EXTENSION_NAMES if importlib.util.find_spec(f"autkit.{name}") is None]
    other = native_build.other_interpreter_builds() if missing else []
    if not other:
        return []
    return [
        f"autkit: {len(missing)} native extension(s) are not built for {sys.executable}; the checkout holds builds "
        f"for another interpreter (*.{', *.'.join(other)}), so the tests that need them skipped.",
        f"autkit: to build for this one, run `{native_build.rebuild_command()}`",
    ]


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """End the report with `other_interpreter_note` (a quiet run prints no header, and does print this)."""
    for line in other_interpreter_note():
        terminalreporter.write_line(line, yellow=True)
