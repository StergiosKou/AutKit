"""Runtime path, environment, and desauto-resolution helpers for bindings."""

from __future__ import annotations

import functools
import os
import shutil
import threading
from collections.abc import Callable
from types import ModuleType
from typing import Protocol

from ..runtime._optional_imports import optional_native_package_module
from ..runtime.native_build import (
    CHECKOUT_DIR as CHECKOUT_DIR,
    PACKAGE_BIN_DIR as PACKAGE_BIN_DIR,
    PACKAGED_NATIVE as PACKAGED_NATIVE,
    rebuild_command,
    require_current_build,
)
from ..runtime.runtime_paths import is_explicit_relative_path

# A regular install ships its helpers in `autkit/_bin` (see setup.py); a
# package run from a source checkout uses the checkout's `bin/` and the Leon
# build in `third_party/leon`.
NATIVE_BIN_DIR = PACKAGE_BIN_DIR if PACKAGED_NATIVE else os.path.join(str(CHECKOUT_DIR), "bin")
DESAUTO_WRAPPER_PATH = os.path.join(NATIVE_BIN_DIR, "desauto")
DESAUTO_LOCALBIN_PATH = os.path.join(NATIVE_BIN_DIR, "desauto.nativebin")
# Leon's own build directory: a further desauto location in a source checkout.
LEON_BUILD_DIR = None if PACKAGED_NATIVE else os.path.join(str(CHECKOUT_DIR), "third_party", "leon")
# The helper executables the package runs. Each runs a stage that cannot stop
# in process at a call deadline, so under a deadline it runs as a killable process.
KNOWN_NATIVE_EXECUTABLES: dict[str, str] = {
    "automorphisms": os.path.join(NATIVE_BIN_DIR, "automorphisms"),
    "graph_aut": os.path.join(NATIVE_BIN_DIR, "graph_aut"),
    "css_logical_diag": os.path.join(NATIVE_BIN_DIR, "css_logical_diag"),
    "css_logical_depth1": os.path.join(NATIVE_BIN_DIR, "css_logical_depth1"),
    "css_logical_comm": os.path.join(NATIVE_BIN_DIR, "css_logical_comm"),
    "desauto": DESAUTO_WRAPPER_PATH,
}
NATIVE_HELPER_INSTALL_HINT = (
    f"This installed autkit package lacks the helper in {PACKAGE_BIN_DIR}; reinstall it with `{rebuild_command()}`."
    if PACKAGED_NATIVE
    else f"Run `{rebuild_command()}`."
)


class SmokePath(Protocol):
    """Callable that validates one desauto candidate in a temp directory."""

    def __call__(self, path: str, *, tmp_dir: str) -> tuple[bool, str]:
        """Return `(ok, note)` for the candidate path."""


@functools.cache
def load_native(name: str) -> ModuleType | None:
    """Import the in-tree native extension `autkit.<name>` once; `None` when it is not built."""
    return optional_native_package_module("autkit", name)


# Every hint names the running interpreter: an extension built for another one is absent from this one.
NATIVE_REBUILD_HINT = (
    f"reinstall autkit, without AUTKIT_PURE_PYTHON=1, with `{rebuild_command()}`"
    if PACKAGED_NATIVE
    else f"rebuild it for this interpreter with `{rebuild_command()}`"
)
STERN_NATIVE_NOT_BUILT = f"autkit._stern_ge_lw_native is not built; {NATIVE_REBUILD_HINT}"
BZ_NATIVE_NOT_BUILT = f"autkit._bz_lw_native is not built; {NATIVE_REBUILD_HINT}"


class StaleNativeExtensionError(TypeError):
    """A native extension rejected the arguments of a call.

    The subclass preserves ordinary `except TypeError` handling. A loaded
    extension built from a different source identity and a genuine call-site
    error can produce the same native exception, so the message names both and
    chains the original through `__cause__`.
    """


def call_native_extension(fn: Callable[..., object], /, *args: object, extension_name: str, **kwargs: object) -> object:
    """Call a native extension function, annotating an argument-signature error.

    nanobind reports `TypeError: incompatible function arguments` both for a
    stale extension missing a current keyword and for an ordinary bad argument,
    so this cannot tell the two apart. It re-raises a
    `StaleNativeExtensionError` (itself a `TypeError`) that names both
    causes and the rebuild command, preserving the original error. Any other
    `TypeError` propagates unchanged.

    Args:
        fn: Positional-only native callable to invoke. Positional and keyword
            arguments after it are forwarded unchanged.
        extension_name: Extension module name named in the raised message and rebuild hint.

    Returns:
        Whatever `fn` returns, unchanged.
    """
    try:
        return fn(*args, **kwargs)
    except TypeError as exc:
        if "incompatible function arguments" in str(exc):
            raise StaleNativeExtensionError(
                f"native extension {extension_name!r} rejected these arguments. If it was built "
                f"from a different source tree it is stale -- {NATIVE_REBUILD_HINT}; if rebuilding "
                f"does not help, this is a call-site bug. Original error: {exc}"
            ) from exc
        raise


def append_desauto_runtime_args(
    cmd: list[str],
    *,
    desauto_base_size: int = 0,
    desauto_strong_gens: int = 0,
    desauto_reduce_threshold: int = 0,
    desauto_max_word_length: int = 0,
) -> None:
    """Append optional Leon runtime-budget flags to an argv list.

    Args:
        cmd: Argv list, extended in place. Only flags whose value is positive are
            appended, so a zero leaves the Leon default in force.
        desauto_base_size: Leon `-mb:N` base size. Default `0`.
        desauto_strong_gens: Leon `-g:N` strong-generator budget. Default `0`.
        desauto_reduce_threshold: Leon `-r:N` reduction threshold. Default `0`.
        desauto_max_word_length: Leon `-mw:N` word-length cap. Default `0`.

    Returns:
        `cmd` is mutated in place.
    """
    if int(desauto_base_size) > 0:
        cmd.append(f"-mb:{int(desauto_base_size)}")
    if int(desauto_strong_gens) > 0:
        cmd.append(f"-g:{int(desauto_strong_gens)}")
    if int(desauto_reduce_threshold) > 0:
        cmd.append(f"-r:{int(desauto_reduce_threshold)}")
    if int(desauto_max_word_length) > 0:
        cmd.append(f"-mw:{int(desauto_max_word_length)}")


def resolve_cmd_path(path: str) -> str:
    """Resolve a helper executable to the package's own copy.

    Args:
        path: A helper name from `KNOWN_NATIVE_EXECUTABLES` or a path. A helper
            name resolves to the packaged `autkit/_bin` copy, or the checkout's
            `bin/` when the package runs from a source checkout; `PATH` is not
            searched. Anything else is returned unchanged.

    Returns:
        The helper's path, which may be missing; callers check it with
        `assert_executable_available` to report the install defect.

    Example:
        >>> resolve_cmd_path("automorphisms").endswith("automorphisms")
        True
    """
    text = str(path).strip()
    return KNOWN_NATIVE_EXECUTABLES.get(text, text)


def canonical_executable_path(path: str) -> str:
    """Return the canonical absolute path of an executable that was launched."""
    resolved = shutil.which(str(path)) or str(path)
    return os.path.realpath(os.path.abspath(os.path.expanduser(resolved)))


def resolve_explicit_cmd_path(path: str) -> str:
    """Resolve one caller-supplied executable without substituting repo defaults.

    A bare name is resolved only through `PATH`. A relative path is anchored
    only to the caller's current working directory. The returned spelling may
    still be missing so `assert_executable_available` can report the
    caller's assertion consistently.
    """
    requested = str(path)
    if not requested or os.path.isabs(requested):
        return requested
    if is_explicit_relative_path(requested):
        return os.path.abspath(requested)
    return str(shutil.which(requested) or requested)


def resolve_asserted_cmd_path(path: str | None, *, tool: str) -> str | None:
    """Resolve and validate one explicitly requested native helper path.

    Args:
        path: Caller-supplied helper path, or `None` for "not requested".
        tool: Stable helper name selecting the install hint on failure.

    Returns:
        The resolved executable path, or `None` when `path` was `None`.
        Raises `FileNotFoundError` when an explicitly requested helper is not
        executable.
    """
    if path is None:
        return None
    requested = str(path)
    resolved = resolve_explicit_cmd_path(requested)
    assert_executable_available(tool=str(tool), requested=requested, resolved=resolved)
    return resolved


def paths_equivalent(a: str, b: str) -> bool:
    """Return whether two filesystem paths identify the same runtime target.

    Args:
        a: Filesystem path in any spelling.
        b: Filesystem path in any spelling. Both are normalized, so a relative
            and an absolute spelling of one file compare equal.

    Returns:
        `True` when both names identify the same runtime target.
    """
    pa = os.path.abspath(os.path.realpath(str(a)))
    pb = os.path.abspath(os.path.realpath(str(b)))
    if os.path.exists(pa) and os.path.exists(pb):
        try:
            return os.path.samefile(pa, pb)
        except OSError:
            pass
    return os.path.normcase(pa) == os.path.normcase(pb)


def has_executable(path: str) -> bool:
    """Return whether `path` names an executable file or PATH entry."""
    p = str(path)
    if not p:
        return False
    if os.path.exists(p):
        return (not os.path.isdir(p)) and os.access(p, os.X_OK)
    return shutil.which(p) is not None


def assert_executable_available(*, tool: str, requested: str, resolved: str) -> None:
    """Raise a helpful error when a required native helper is unavailable.

    Args:
        tool: Stable helper name selecting the install hint.
        requested: User-facing command/path before resolution.
        resolved: Final path or command after repository/PATH lookup.

    Raises:
        FileNotFoundError: When `resolved` is not executable. For a path the caller
            named, the message says whether it is missing or not executable; for a
            helper name, it gives the requested and resolved spellings and the
            shortest relevant install command.
        StaleNativeBuildError: When `resolved` is one of the package's own
            helpers and was built from other native sources.

    Example:
        >>> assert_executable_available(tool="sh", requested="sh", resolved="/bin/sh")
    """
    if has_executable(str(resolved)):
        require_current_build(str(resolved))
        return
    text = str(requested)
    if os.path.isabs(text) or os.path.sep in text or (os.path.altsep is not None and os.path.altsep in text):
        # A path the caller named: report what is wrong with that path.
        problem = "is not executable" if os.path.exists(str(resolved)) else "does not exist"
        raise FileNotFoundError(f"the {tool} executable {requested!r} {problem}")
    hint = (
        NATIVE_HELPER_INSTALL_HINT
        if str(tool) in KNOWN_NATIVE_EXECUTABLES
        else "Build or install the required native helper."
    )
    raise FileNotFoundError(
        f"unable to find executable for {tool!r}; requested={requested!r}; resolved={resolved!r}. {hint}"
    )


def command_cache_key(path: str) -> str:
    """Return a stable cache key for one executable path and build stamp."""
    p = str(path)
    resolved = p
    if p and not os.path.exists(p):
        wh = shutil.which(p)
        if wh:
            resolved = wh
    if os.path.exists(resolved):
        try:
            st = os.stat(resolved)
            return (
                f"{os.path.abspath(os.path.realpath(resolved))}:"
                f"{int(getattr(st, 'st_dev', 0))}:"
                f"{int(getattr(st, 'st_ino', 0))}:"
                f"{int(st.st_mtime_ns)}:"
                f"{int(st.st_size)}"
            )
        except OSError:
            pass
    return os.path.normcase(os.path.abspath(os.path.realpath(resolved)))


# Cache executable discovery and smoke checks by resolved path and build stamp.
_RESOLVED_DESAUTO_CACHE: dict[tuple[str, str, bool], tuple[str, str]] = {}
_RESOLVED_DESAUTO_LOCK = threading.Lock()


def _desauto_resolution_key(explicit: str | None, tmp_dir: str, *, unchecked: bool) -> tuple[str, str, bool]:
    """The resolution cache key: the explicit executable's identity (or the default search), scratch dir and mode."""
    executable = command_cache_key(explicit) if explicit is not None else "<default>"
    return (executable, os.path.abspath(str(tmp_dir)), unchecked)


def cached_desauto_resolution(desauto_path: str | None = None, *, tmp_dir: str) -> tuple[str, str] | None:
    """The smoke-checked resolution this process already made for `desauto_path`, or None."""
    explicit = None if desauto_path is None else resolve_explicit_cmd_path(str(desauto_path))
    key = _desauto_resolution_key(explicit, tmp_dir, unchecked=False)
    with _RESOLVED_DESAUTO_LOCK:
        return _RESOLVED_DESAUTO_CACHE.get(key)


def resolve_working_desauto_path(
    desauto_path: str | None = None,
    *,
    tmp_dir: str | None = None,
    smoke_path: SmokePath | None = None,
) -> tuple[str, str]:
    """Resolve a Desauto executable, preferring concrete binaries.

    Results are cached by executable identity, scratch directory and smoke mode.

    Args:
        desauto_path: Explicit executable; None probes installed candidates.
        tmp_dir: Smoke-check scratch directory; None uses system temporary storage.
        smoke_path: Optional candidate validator returning (ok, note).

    Returns:
        The selected path and a resolution note.

    Raises:
        StaleNativeBuildError: A candidate is the package's own Desauto,
            built from other native sources.
    """
    from ..runtime.runtime_paths import scratch_dir

    tmp_dir = scratch_dir(tmp_dir)
    explicit = desauto_path is not None
    req_raw = str(desauto_path) if explicit else ""
    req_resolved = resolve_explicit_cmd_path(req_raw) if explicit else DESAUTO_WRAPPER_PATH
    if explicit:
        assert_executable_available(
            tool="desauto",
            requested=req_raw,
            resolved=req_resolved,
        )
    cache_key = _desauto_resolution_key(req_resolved if explicit else None, tmp_dir, unchecked=smoke_path is None)
    with _RESOLVED_DESAUTO_LOCK:
        cached = _RESOLVED_DESAUTO_CACHE.get(cache_key)
    if cached is not None:
        return cached
    candidates: list[str] = []

    def _push(cand: str) -> None:
        if not has_executable(cand):
            return
        if any(paths_equivalent(cand, prev) for prev in candidates):
            return
        candidates.append(cand)

    if not explicit:
        # The native binary before the wrapper; Leon's own build directory
        # exists only in a source checkout.
        leon = () if LEON_BUILD_DIR is None else (LEON_BUILD_DIR,)
        for name in ("desauto.nativebin", "desauto"):
            for directory in (NATIVE_BIN_DIR, *leon):
                _push(os.path.join(directory, name))
    else:
        candidates.append(req_resolved)

    if not candidates:
        fallback = req_resolved if req_raw else DESAUTO_WRAPPER_PATH
        result = (fallback, "no executable desauto candidate found")
        with _RESOLVED_DESAUTO_LOCK:
            _RESOLVED_DESAUTO_CACHE[cache_key] = result
        return result

    requested_match = req_resolved if explicit else DESAUTO_WRAPPER_PATH
    failures: list[str] = []
    for cand in candidates:
        # A stale build of the package's own Desauto ends the call; the next candidate is no substitute.
        require_current_build(cand)
        if smoke_path is None:
            ok, note = True, "not smoke-tested"
        else:
            ok, note = smoke_path(cand, tmp_dir=tmp_dir)
        if ok:
            if paths_equivalent(cand, requested_match):
                result = (cand, f"using desauto {cand!r}; {note}")
            else:
                result = (cand, f"switched from {requested_match!r} to {cand!r}; {note}")
            with _RESOLVED_DESAUTO_LOCK:
                _RESOLVED_DESAUTO_CACHE[cache_key] = result
                if smoke_path is not None:
                    # A checked selection also answers an unchecked request, which would otherwise keep
                    # returning the first candidate after the check rejected it.
                    _RESOLVED_DESAUTO_CACHE[cache_key[:2] + (True,)] = result
            return result
        failures.append(f"{cand!r}:{note}")

    if explicit:
        raise RuntimeError(f"explicit desauto helper {req_raw!r} failed its smoke check: " + "; ".join(failures))

    result = (
        candidates[0],
        "all desauto candidates failed smoke: " + "; ".join(failures[:4]),
    )
    with _RESOLVED_DESAUTO_LOCK:
        _RESOLVED_DESAUTO_CACHE[cache_key] = result
    return result
