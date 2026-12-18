"""The identity of the native sources a helper executable or extension is built from.

The build links one marker string, `autkit-native-build-key:<key>`, into every
helper and extension, where `<key>` is `native_source_key` of the checkout. At
run time `autkit.runtime.native_build` reads it back from the file and refuses
a binary built from other sources.

The Makefile and `scripts/build_leon.sh` run this file as a script, before the
package or NumPy is importable, so it uses the standard library only:

    python src/autkit/_native_build_key.py [ROOT]                  # print the key
    python src/autkit/_native_build_key.py --marker-source [ROOT]  # print the C/C++ source of the marker
    python src/autkit/_native_build_key.py --embedded BINARY       # print the key a binary carries
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    # Run as a script, Python puts this file's directory first on the module path, and `types.py` there
    # would stand in for the standard library's `types` in every later import. This file imports nothing
    # from the package, so the directory goes.
    _here = os.path.dirname(os.path.realpath(__file__))
    sys.path[:] = [entry for entry in sys.path if os.path.realpath(entry or ".") != _here]

import hashlib  # noqa: E402
import re  # noqa: E402

# Directories whose sources decide what a helper or an extension does. The C++
# harnesses under src/cpp/tests are not linked into either.
NATIVE_SOURCE_DIRS: tuple[tuple[str, ...], ...] = (
    ("src", "cpp", "core"),
    ("src", "cpp", "cli"),
    ("src", "cpp", "bindings"),
    ("third_party", "leon", "src"),
)
NATIVE_SOURCE_SUFFIXES = (".cpp", ".hpp", ".c", ".h")
MARKER_PREFIX = b"autkit-native-build-key:"
# An installed package has no sources to hash: its build writes the key under this name beside the
# helpers in `autkit/_bin` (setup.py).
RECORDED_KEY_NAME = "native-build-key"
_MARKER = re.compile(re.escape(MARKER_PREFIX) + rb"([0-9a-f]{64})(?![0-9a-f])")


def native_source_files(root: str | os.PathLike[str]) -> list[str]:
    """The native sources under `root`, as sorted `/`-separated relative paths."""
    base = os.fspath(root)
    found: list[str] = []
    for parts in NATIVE_SOURCE_DIRS:
        top = os.path.join(base, *parts)
        for directory, _subdirs, names in os.walk(top, followlinks=True):
            relative = os.path.relpath(directory, base).replace(os.sep, "/")
            found.extend(f"{relative}/{name}" for name in names if name.endswith(NATIVE_SOURCE_SUFFIXES))
    return sorted(found)


def native_source_key(root: str | os.PathLike[str]) -> str:
    """SHA-256 over the names and contents of the native sources under `root`.

    Modification times and build products do not enter it, so two checkouts of
    one commit have one key and a branch switch that restores the sources
    restores the key.

    Raises:
        FileNotFoundError: `root` holds no native sources.
    """
    base = os.fspath(root)
    files = native_source_files(base)
    if not files:
        raise FileNotFoundError(f"no native sources under {base!r}; expected src/cpp and third_party/leon/src")
    digest = hashlib.sha256()
    for relative in files:
        with open(os.path.join(base, *relative.split("/")), "rb") as handle:
            content = hashlib.sha256(handle.read()).hexdigest()
        digest.update(f"{relative}\0{content}\n".encode())
    return digest.hexdigest()


def marker_source(key: str) -> str:
    """One translation unit, valid as C and as C++, that defines the marker for `key`.

    The symbol is exported and marked used, so a link that hides and strips
    unreferenced symbols (the extensions') keeps it. The declaration carries
    the visibility and the definition the `used`: compilers ignore either
    attribute in the other place.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError(f"a build key is 64 lowercase hex digits, got {key!r}")
    return (
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n"
        "#if defined(__has_attribute)\n"
        "#if __has_attribute(retain)\n"
        "#define AUTKIT_BUILD_KEY_USED __attribute__((used, retain))\n"
        "#endif\n"
        "#endif\n"
        "#ifndef AUTKIT_BUILD_KEY_USED\n"
        "#define AUTKIT_BUILD_KEY_USED __attribute__((used))\n"
        "#endif\n"
        '__attribute__((visibility("default"))) extern const char autkit_native_build_key[];\n'
        f'AUTKIT_BUILD_KEY_USED const char autkit_native_build_key[] = "{MARKER_PREFIX.decode()}{key}";\n'
        "#undef AUTKIT_BUILD_KEY_USED\n"
        "#ifdef __cplusplus\n"
        "}\n"
        "#endif\n"
    )


def embedded_build_key(path: str | os.PathLike[str]) -> str | None:
    """The build key linked into the binary at `path`, or `None` when it carries none.

    A binary that carries two different keys was assembled from two builds and
    has no key.
    """
    with open(path, "rb") as handle:
        keys = {match.group(1).decode() for match in _MARKER.finditer(handle.read())}
    return keys.pop() if len(keys) == 1 else None


def main(argv: list[str]) -> int:
    """Print the key of ROOT (default: the checkout this file is in), its marker source, or a binary's key."""
    args = list(argv)
    if len(args) == 2 and args[0] == "--embedded":
        try:
            carried = embedded_build_key(args[1])
        except OSError as exc:
            print(f"native build key: {exc}", file=sys.stderr)
            return 1
        if carried is None:
            print(f"native build key: {args[1]} carries no build key", file=sys.stderr)
            return 1
        sys.stdout.write(carried + "\n")
        return 0
    as_source = "--marker-source" in args
    if as_source:
        args.remove("--marker-source")
    if len(args) > 1 or any(arg.startswith("-") for arg in args):
        print(__doc__, file=sys.stderr)
        return 2
    root = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)
    try:
        key = native_source_key(root)
    except OSError as exc:
        print(f"native build key: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(marker_source(key) if as_source else key + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
