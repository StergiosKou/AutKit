"""Print linker flags for Python native extension builds.

On macOS a universal2 interpreter reports `LDSHARED` with several `-arch`
pairs (for example `-arch arm64 -arch x86_64`). An extension linked for an
architecture other than the one the interpreter runs as fails to import, so
the active architecture (`platform.machine()`) is kept when it is among the
offered pairs. When it is not offered (a cross build), every distinct `-arch`
pair is kept, so a universal build stays universal. Every other token keeps
its place and its repeats, since options such as `-framework` take an
argument.
"""

from __future__ import annotations

import platform
import shlex
import sysconfig


def _strip_linker_command(tokens: list[str]) -> list[str]:
    start = 0
    while start < len(tokens) and not tokens[start].startswith("-"):
        start += 1
    return tokens[start:]


def select_ldshared_flags(ldshared: str | None, machine: str | None = None) -> list[str]:
    """Return the linker flags of `ldshared` with the `-arch` pairs selected.

    Args:
        ldshared: The `LDSHARED` value; the linker command itself is dropped.
        machine: The active architecture; default `platform.machine()`.

    Returns:
        The flags in order. The `-arch` pairs are replaced, at the place of
        the first one, by the active architecture when it is offered, else by
        every distinct offered architecture. Every other token is unchanged.
    """
    tokens = _strip_linker_command(shlex.split(ldshared or ""))
    active = str(machine or platform.machine() or "").strip()

    arch_values: list[str] = []
    for i, token in enumerate(tokens):
        if token == "-arch" and i + 1 < len(tokens) and tokens[i + 1] not in arch_values:
            arch_values.append(tokens[i + 1])
    selected_archs = [active] if active in arch_values else arch_values

    flags: list[str] = []
    emitted_arch = False
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "-arch" and i + 1 < len(tokens):
            if not emitted_arch:
                for arch in selected_archs:
                    flags.extend(("-arch", arch))
                emitted_arch = True
            i += 2
            continue
        flags.append(token)
        i += 1
    return flags


def main() -> int:
    print(" ".join(select_ldshared_flags(sysconfig.get_config_var("LDSHARED"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
