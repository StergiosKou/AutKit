"""Refuse a native helper or extension built from other sources than the ones it runs beside.

A source checkout rebuilds its helpers only when `make` runs, so after a pull
or a branch switch the Python code can drive binaries from mismatched sources
with unknown options or differing semantics. Every helper
and extension carries the key of the native sources it was built from
(`autkit._native_build_key`); the checks here compare it with the key of the
sources in the checkout, or with the key an installed package recorded when it
was built.
"""

from __future__ import annotations

import functools
import importlib.machinery
import os
import shlex
import shutil
import sys
import threading

from .._native_build_key import RECORDED_KEY_NAME, embedded_build_key, native_source_files, native_source_key
from .install_paths import checkout_root

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
# The source checkout this package runs from, or `None` for an installed package.
CHECKOUT_DIR = checkout_root(PACKAGE_DIR)
# A regular install ships its helpers in `autkit/_bin` (see setup.py), with the
# key they were built from in `RECORDED_KEY_NAME` beside them.
PACKAGE_BIN_DIR = os.path.join(PACKAGE_DIR, "_bin")
# A package run from a source checkout uses the checkout's own build.
PACKAGED_NATIVE = CHECKOUT_DIR is None or os.path.isdir(PACKAGE_BIN_DIR)
# The directories whose files are this package's own binaries: the helpers
# (in a checkout, `bin/` and Leon's build directory) and the package directory
# with its extensions. A binary anywhere else is one the caller named, or
# another program altogether (the interpreter of a virtual environment inside
# the checkout), and is not held to this package's sources.
_OWN_DIRS: tuple[str, ...] = (
    (PACKAGE_BIN_DIR, PACKAGE_DIR)
    if PACKAGED_NATIVE
    else (os.path.join(str(CHECKOUT_DIR), "bin"), os.path.join(str(CHECKOUT_DIR), "third_party", "leon"), PACKAGE_DIR)
)


class StaleNativeBuildError(Exception):
    """A helper executable or extension of this package was built from other native sources.

    It derives directly from `Exception`: the handlers that turn a failed search
    stage into a reported one do not catch it, so a stale build always ends
    the call.
    """


@functools.lru_cache(maxsize=1)
def expected_build_key() -> str:
    """The build key this package's native binaries must carry.

    In a source checkout it is the key of the sources there now. An installed
    package reads the key its build recorded.

    Raises:
        StaleNativeBuildError: An installed package has helpers and no recorded key.
    """
    if not PACKAGED_NATIVE:
        return native_source_key(str(CHECKOUT_DIR))
    recorded = os.path.join(PACKAGE_BIN_DIR, RECORDED_KEY_NAME)
    try:
        with open(recorded, encoding="ascii") as handle:
            return handle.read().strip()
    except OSError as exc:
        raise StaleNativeBuildError(
            f"this autkit installation has native binaries and no build key at {recorded} ({exc}); {_repair_hint()}"
        ) from exc


def rebuild_command() -> str:
    """The shell command that rebuilds this package's native binaries for the running interpreter.

    It names the interpreter. An extension loads only in the interpreter it
    was built for, and `make` or `pip` started without one build for the
    interpreter they find themselves, which can be another.
    """
    python = shlex.quote(sys.executable or "python")
    if PACKAGED_NATIVE:
        return f"{python} -m pip install --force-reinstall <autkit source>"
    return f"make -C {shlex.quote(str(CHECKOUT_DIR))} PYTHON={python}"


def other_interpreter_builds() -> list[str]:
    """The extension suffixes in the package directory that this interpreter does not load.

    `["cpython-311-darwin.so"]` under Python 3.13 means the extensions there
    were built for Python 3.11: this interpreter sees none of them.
    """
    try:
        names = os.listdir(PACKAGE_DIR)
    except OSError:
        return []
    loadable = set(importlib.machinery.EXTENSION_SUFFIXES)
    suffixes = {
        name.split(".", 1)[1]
        for name in names
        if name.startswith("_") and "_native." in name and name.endswith((".so", ".pyd"))
    }
    return sorted(suffix for suffix in suffixes if f".{suffix}" not in loadable)


def _repair_hint() -> str:
    return f"{'reinstall it with' if PACKAGED_NATIVE else 'run'} `{rebuild_command()}`."


def _is_own_binary(path: str) -> bool:
    """Whether `path` is a file of one of `_OWN_DIRS`, by its spelling or by the file it resolves to.

    In the package directory only the extensions count (`_<name>_native<suffix>`).
    """
    own = {os.path.abspath(d) for d in _OWN_DIRS} | {os.path.realpath(d) for d in _OWN_DIRS}
    package = {os.path.abspath(PACKAGE_DIR), os.path.realpath(PACKAGE_DIR)}
    for candidate in (os.path.abspath(path), os.path.realpath(path)):
        directory, name = os.path.split(candidate)
        if directory in own and (directory not in package or (name.startswith("_") and "_native" in name)):
            return True
    return False


def _keyed_binary(path: str) -> str:
    """The file that carries the key of `path`.

    A bare command name is the executable `PATH` gives it, as it is for the
    launch; the `desauto` launcher script runs the binary beside it.
    """
    if os.sep not in path and (os.altsep is None or os.altsep not in path):
        path = shutil.which(path) or path
    if os.path.basename(path) == "desauto":
        return os.path.join(os.path.dirname(path), "desauto.nativebin")
    return path


def _identity(path: str) -> str:
    status = os.stat(path)
    return f"{os.path.realpath(path)}:{status.st_dev}:{status.st_ino}:{status.st_mtime_ns}:{status.st_size}"


def _source_generation() -> tuple[tuple[str, int, int, int], ...] | None:
    if PACKAGED_NATIVE or CHECKOUT_DIR is None:
        return None
    base = str(CHECKOUT_DIR)
    stamp: list[tuple[str, int, int, int]] = []
    for relative in native_source_files(base):
        try:
            st = os.stat(os.path.join(base, *relative.split("/")))
        except OSError:
            continue
        stamp.append((relative, st.st_mtime_ns, st.st_ctime_ns, st.st_size))
    return tuple(stamp)


# Identities of the binaries already found current in this process, and the source generation they matched.
_LOCK = threading.Lock()
_CURRENT: set[str] = set()
_CURRENT_GENERATION: tuple[tuple[str, int, int, int], ...] | None = None


def build_key_mismatch(path: str | os.PathLike[str]) -> tuple[str | None, str] | None:
    """`(built, expected)` when this package's binary at `path` carries another key than expected, else `None`.

    `built` is `None` for a binary without a key. A path outside the package's
    own directories, or one that does not exist, is not this package's build
    and gives `None`.
    """
    global _CURRENT_GENERATION
    binary = _keyed_binary(os.fspath(path))
    if not _is_own_binary(binary) or not os.path.isfile(binary):
        return None
    generation = _source_generation() if not PACKAGED_NATIVE else None
    try:
        identity = _identity(binary)
    except OSError:
        return None
    with _LOCK:
        if not PACKAGED_NATIVE and generation != _CURRENT_GENERATION:
            _CURRENT.clear()
            expected_build_key.cache_clear()
            _CURRENT_GENERATION = generation
        if identity in _CURRENT:
            return None
        try:
            built = embedded_build_key(binary)
        except OSError:
            return None
        expected = expected_build_key()
        if built != expected and not PACKAGED_NATIVE:
            # The sources may have changed in place since this process last hashed them.
            expected_build_key.cache_clear()
            expected = expected_build_key()
        if built == expected:
            _CURRENT.add(identity)
            return None
        return built, expected


def require_current_build(path: str | os.PathLike[str]) -> None:
    """Raise when this package's helper or extension at `path` was built from other native sources.

    In an installed package each binary is read once per process and file identity (later calls cost one `stat`);
    in a source checkout native source timestamps are also checked.

    Raises:
        StaleNativeBuildError: The binary carries no build key, or another key than expected.
    """
    mismatch = build_key_mismatch(path)
    if mismatch is None:
        return
    built, expected = mismatch
    carried = "no build key" if built is None else f"build key {built[:12]}"
    held = "this installation records" if PACKAGED_NATIVE else "the sources now have"
    raise StaleNativeBuildError(
        f"{_keyed_binary(os.fspath(path))} is a stale native build: it carries {carried} and "
        f"{held} {expected[:12]}. To rebuild it for this interpreter, {_repair_hint()}"
    )
