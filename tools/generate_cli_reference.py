#!/usr/bin/env python3
"""Generate docs/cli.md from command help at a fixed width."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PAGE = ROOT / "docs" / "cli.md"
COLUMNS = "100"
SECTION = re.compile(r"^## `autkit (?P<command>[^`]+)`\n\n```text\n(?P<body>.*?)```$", re.M | re.S)


def command_help(command: str) -> str:
    """The `--help` output of `autkit <command>` at the reference width."""
    from autkit.console.cli import main

    previous = os.environ.get("COLUMNS")
    os.environ["COLUMNS"] = COLUMNS
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
            main([*command.split(), "--help"])
    finally:
        if previous is None:
            del os.environ["COLUMNS"]
        else:
            os.environ["COLUMNS"] = previous
    return out.getvalue()


def render(page: str) -> str:
    """`page` with every command section's help block replaced by the live help."""

    def replace(match: re.Match[str]) -> str:
        command = match.group("command")
        return f"## `autkit {command}`\n\n```text\n{command_help(command)}```"

    rendered, count = SECTION.subn(replace, page)
    if count == 0:
        raise LookupError(f"no command sections in {PAGE}")
    return rendered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the page differs from the live help")
    args = parser.parse_args(argv)
    page = PAGE.read_text(encoding="utf-8")
    rendered = render(page)
    if args.check:
        if rendered != page:
            print(f"{PAGE} is stale: run {Path(__file__).name}", file=sys.stderr)
            return 1
        return 0
    PAGE.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
