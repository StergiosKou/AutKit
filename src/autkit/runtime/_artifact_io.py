"""Atomic staging and deterministic JSON/text writers for generated artifacts."""

from __future__ import annotations

import json
import re
import os
from collections.abc import Callable
from pathlib import Path


def fsync_directory(path: Path) -> None:
    """Persist a rename when the platform permits opening directories."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def stage_output(path: str | Path) -> Path:
    """Reserve an empty temporary sibling of `path` for a staged write.

    The name, `.{stem}.pending-{pid}-{token}{suffixes}`, is unique (created
    with `O_EXCL`), sits in the destination directory so the later
    `promote_staged` is one same-filesystem rename, and keeps the
    destination's suffixes for writers that infer the format from them. A
    directory destination is refused here, before anything is written, so a
    set of staged files is never published in part for that reason.
    """
    output = Path(path)
    if output.is_dir():
        raise IsADirectoryError(f"output path is a directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = "".join(output.suffixes)
    stem = output.name[: -len(suffix)] if suffix else output.name
    while True:
        import secrets

        temp = output.with_name(f".{stem}.pending-{os.getpid()}-{secrets.token_hex(8)}{suffix}")
        try:
            os.close(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
            return temp
        except FileExistsError:
            continue


def promote_staged(temp: Path, path: str | Path, *, durable: bool = False) -> None:
    """Rename a staged file over its destination; `durable` syncs file and directory."""
    output = Path(path)
    if durable:
        descriptor = os.open(temp, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    os.replace(temp, output)
    if durable:
        fsync_directory(output.parent)


def write_text(path: str | Path, text: str) -> None:
    """Write UTF-8 text after creating the parent directory."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def write_json(
    path: str | Path,
    payload: object,
    *,
    default: Callable[[object], object] | None = None,
    sort_keys: bool = True,
    trailing_newline: bool = True,
    inline_number_lists: bool = False,
) -> None:
    """Write human-readable JSON with explicit ordering and newline behavior.

    With `inline_number_lists` every list that starts with an integer is
    written on one line (a binary matrix then takes one line per row); the
    data is unchanged.
    """
    if not inline_number_lists:
        text = json.dumps(payload, indent=2, sort_keys=sort_keys, default=default)
    else:
        rows: list[str] = []

        def mark(value: object) -> object:
            if isinstance(value, dict):
                return {key: mark(child) for key, child in value.items()}
            if isinstance(value, list):
                if value and type(value[0]) is int:
                    rows.append(json.dumps(value, sort_keys=sort_keys, default=default))
                    return f"\x00inline-row-{len(rows) - 1}\x00"
                return [mark(child) for child in value]
            return value

        text = json.dumps(mark(payload), indent=2, sort_keys=sort_keys, default=default)
        text = re.sub(r"\"\\u0000inline-row-(\d+)\\u0000\"", lambda match: rows[int(match.group(1))], text)
    write_text(path, text + ("\n" if trailing_newline else ""))
