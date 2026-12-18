"""Shared runtime-path helpers used by the command wrappers.

These functions keep the path-resolution policy in one place so the Python
wrappers and install-health code all describe executables the same way.
"""

from __future__ import annotations

import contextlib
import functools
import os
import shutil
import tempfile
from collections.abc import Iterator

from . import deferred_cleanup


def ensure_dir(path: str) -> None:
    """Create `path` if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def scratch_dir(tmp_dir: str | os.PathLike[str] | None) -> str:
    """Return the scratch root for one run.

    `None` selects the system temporary directory (`tempfile.gettempdir`);
    an explicit path is created if needed. Callers create their own
    per-run subdirectories below this root.
    """
    if tmp_dir is None:
        return tempfile.gettempdir()
    path = os.fspath(tmp_dir)
    os.makedirs(path, exist_ok=True)
    return path


@contextlib.contextmanager
def private_scratch(tmp_dir: str | os.PathLike[str] | None, prefix: str) -> Iterator[str]:
    """Yield a fresh directory under `scratch_dir` that is always removed, after the call has built its result.

    Native helpers (Desauto, Stern, Traces, group intersection) write their
    files here, so the directory and everything a killed helper left behind is
    deleted on success, failure, timeout and `KeyboardInterrupt`. The removal
    is deferred (`deferred_cleanup`): it runs once the timed calls end, or at
    process exit, so a deadline never waits for it.
    """
    path = tempfile.mkdtemp(prefix=prefix, dir=scratch_dir(tmp_dir))
    try:
        yield path
    finally:
        deferred_cleanup.defer(functools.partial(shutil.rmtree, path, ignore_errors=True))


def is_explicit_relative_path(path: str) -> bool:
    """Whether `path` names a location (a leading `.` or a path separator) rather than a bare command name."""
    return path.startswith(".") or (os.path.sep in path) or (os.path.altsep is not None and os.path.altsep in path)


def desauto_needed_for_backend(*, backend: str) -> bool:
    """Return whether the selected backend requires `desauto`."""
    return str(backend).strip().lower() == "desauto"


def attach_desauto_resolution(
    payload: dict[str, object],
    *,
    requested: str,
    resolved: str,
    note: str,
) -> None:
    """Record desauto path-resolution metadata onto one result payload."""
    payload["desauto_requested_path"] = str(requested)
    payload["desauto_resolved_path"] = str(resolved)
    if note:
        payload["desauto_resolution_note"] = str(note)
