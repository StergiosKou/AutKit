"""Dispatch the autkit command to automorphisms, gates or doctor."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

# Subcommands are imported when selected.
_COMMANDS: dict[str, str] = {
    "automorphisms": "autkit.console.automorphisms",
    "gates": "autkit.console.gates",
    "doctor": "autkit.console.doctor",
}


def _load(module_name: str) -> Callable[[Sequence[str] | None], int]:
    import importlib

    return importlib.import_module(module_name).main


def _help_text() -> str:
    lines = [
        "usage: autkit <command> [options]",
        "",
        "commands:",
        "  automorphisms            automorphism group of one classical or quantum code",
        "  gates                    logical gates of one stabilizer code",
        "  doctor                   install-health report",
        "",
        "Run 'autkit <command> --help' for command-specific options.",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch `autkit <command> ...` to the selected tool and return its exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_help_text())
        return 0

    command, rest = args[0], args[1:]
    module = _COMMANDS.get(command)
    if module is None:
        print(f"autkit: unknown command {command!r}\n", file=sys.stderr)
        print(_help_text(), file=sys.stderr)
        return 2
    from autkit.low_weight.exceptions import CompletionNotEstablishedError

    try:
        return int(_load(module)(rest))
    except (FileNotFoundError, TypeError, ValueError) as exc:
        # A rejected input or option is reported as a usage error; the library raises TypeError for an option of the
        # wrong type (`--engine-options '{"certify": 1}'`) and ValueError for a wrong value.
        print(f"autkit {command}: error: {exc}", file=sys.stderr)
        return 2
    except CompletionNotEstablishedError as exc:
        # `--completion-mode required` could not prove its classes: a failed search.
        print(f"autkit {command}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
