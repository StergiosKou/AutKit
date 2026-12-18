"""Subprocess transport helpers for native `autkit` commands."""

from __future__ import annotations

import contextlib
import functools
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..runtime import deferred_cleanup
from ..runtime.footprint import footprint_available, helper_footprint, started_processes
from ..runtime.native_build import require_current_build
from ..runtime._optional_imports import optional_module


def _native_bytes_blob(serializer: Callable[[Any], Any], value: Any) -> bytes:
    """Serialize one blob and release any mutable buffer owner before native call."""
    raw = serializer(value)
    if type(raw) is bytes:
        return raw
    view = memoryview(raw)
    try:
        return view.tobytes()
    finally:
        view.release()
        del raw


_CAPTURE_OWNER_ENV_PREFIX = "_AUTKIT_CAPTURE_OWNER_"

LIFELINE_ENV = "AUTKIT_LIFELINE_FD"
"""Names, in a helper's environment, the read end of its caller lifeline (`run_captured_process`)."""

# A lifeline named to this process is not autkit's to watch, and a helper the native engine starts here (its Desauto)
# would read the number as its own and refuse to start: removed once, as a helper removes its own.
os.environ.pop(LIFELINE_ENV, None)

_GROUP_STOP_GRACE_SEC = 0.05
"""Seconds a stopped helper's group has between SIGTERM and SIGKILL."""

_WATCHDOG_POLL_SEC = 0.1
"""The longest wait between two footprint readings of a running helper (its process group and the groups it started)."""

_WATCHDOG_MIN_POLL_SEC = 0.002 if sys.platform == "darwin" else 0.01
"""The shortest wait between two readings: the first comes this soon after launch, and the wait shrinks to it near
the limit. A macOS reading asks the kernel for the group's few processes; a Linux one reads all of /proc."""

_WATCHDOG_ASSUMED_GROWTH = float(2 << 30)
"""Bytes per second a helper is assumed able to grow by between two readings, unless it was seen growing faster."""

HELPER_MEMORY_FLOOR_BYTES = 64 << 20
"""Minimum memory limit enforced on a helper subprocess, matching the native Desauto supervisor floor."""


def helper_memory_limit_bytes(budget_bytes: int) -> int:
    """The footprint limit of a helper under `budget_bytes` (0: no limit)."""
    return 0 if budget_bytes <= 0 else max(int(budget_bytes), HELPER_MEMORY_FLOOR_BYTES)


def _watchdog_wait_sec(used: int, limit: int, growth: float) -> float:
    """The wait before the next reading: half the time the headroom lasts at `growth` bytes per second, bounded."""
    rate = max(float(growth), _WATCHDOG_ASSUMED_GROWTH)
    return min(_WATCHDOG_POLL_SEC, max(_WATCHDOG_MIN_POLL_SEC, 0.5 * max(0, int(limit) - int(used)) / rate))


class HelperMemoryLimitError(MemoryError):
    """A helper's process group passed the call's memory budget and was stopped, or would not fit and was not run.

    `used_bytes` is the measured footprint (or the input the helper needed),
    `budget_bytes` the call's memory budget and `limit_bytes` the limit the
    helper ran under: the budget, but at least 64 MiB.
    """

    def __init__(self, message: str, used_bytes: int, budget_bytes: int, limit_bytes: int | None = None) -> None:
        self.used_bytes = int(used_bytes)
        self.budget_bytes = int(budget_bytes)
        self.limit_bytes = int(budget_bytes if limit_bytes is None else limit_bytes)
        super().__init__(message)


def helper_memory_message(
    what: str, used_bytes: int, limit_bytes: int, advice: str = "", *, budget_bytes: int | None = None
) -> str:
    """`what` used (or needs) `used_bytes`, above the helper limit, then the advice, if any.

    The limit is the call's memory budget, and the message says so; when the
    call's `budget_bytes` sat below the helper floor, it names both.
    """
    limit_mb = int(limit_bytes) >> 20
    if budget_bytes is None or int(budget_bytes) >= int(limit_bytes):
        bound = f"the call's memory budget of {limit_mb} MB"
    else:
        bound = (
            f"the helper limit of {limit_mb} MB (the call's memory budget of {int(budget_bytes) >> 20} MB, "
            f"raised to the {HELPER_MEMORY_FLOOR_BYTES >> 20} MB floor any helper may reach)"
        )
    text = f"{what}: {int(used_bytes) >> 20} MB, above {bound}"
    return f"{text}; {advice}" if advice else text


def _call_memory_budget_bytes() -> int:
    """The current call's memory budget: its explicit `memory_budget_mb`, else the default safety budget."""
    from ..automorphism.binary_code_helpers import default_memory_budget_bytes
    from ..runtime.deadline import call_memory_budget

    return call_memory_budget(default_memory_budget_bytes)


@dataclass(frozen=True, slots=True)
class _ProcessIdentity:
    """One process identity protected against ordinary PID reuse."""

    pid: int
    start_identity: int


def _procfs_stat(pid: int) -> tuple[_ProcessIdentity, str, int] | None:
    """A PID/start-time identity, state and parent PID from one read of Linux procfs."""
    if pid <= 0:
        return None
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    _head, separator, tail = raw.rpartition(")")
    if not separator:
        return None
    fields = tail.split()
    # Fields after the command start at process-state (field 3); the parent is
    # field 4 and the process start time field 22, hence offsets 1 and 19.
    if len(fields) <= 19:
        return None
    try:
        identity = _ProcessIdentity(pid=int(pid), start_identity=int(fields[19]))
        parent = int(fields[1])
    except ValueError:
        return None
    return identity, fields[0], parent


def _procfs_identity_state(pid: int) -> tuple[_ProcessIdentity, str] | None:
    """Return a PID/start-time identity plus state from Linux procfs."""
    stat = _procfs_stat(pid)
    return None if stat is None else (stat[0], stat[1])


def _procfs_marked_identities(marker: bytes) -> list[_ProcessIdentity]:
    """Find live processes carrying one exact inherited invocation marker."""
    identities: list[_ProcessIdentity] = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return identities
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        before = _procfs_identity_state(pid)
        if before is None:
            continue
        try:
            environment = (entry / "environ").read_bytes()
        except OSError:
            continue
        if marker not in environment.split(b"\0"):
            continue
        after = _procfs_identity_state(pid)
        if after is not None and after[0] == before[0] and after[1] not in {"Z", "X"}:
            identities.append(after[0])
    return identities


def _psutil_start_identity(process: Any) -> int:
    """A psutil process's create time in integer nanoseconds, the start of its identity."""
    return int(round(float(process.create_time()) * 1_000_000_000))


def _psutil_identity_state(pid: int) -> tuple[_ProcessIdentity, str] | None:
    """Return a portable psutil PID/create-time identity when available."""
    psutil = _get_psutil()
    if psutil is None:
        return None
    try:
        process = psutil.Process(pid)
        start_identity = _psutil_start_identity(process)
        state = str(process.status())
    except (OSError, psutil.Error, ValueError):
        return None
    return _ProcessIdentity(pid=int(pid), start_identity=start_identity), state


def _process_identity_state(pid: int) -> tuple[_ProcessIdentity, str] | None:
    """Resolve a process identity through procfs, then portable psutil."""
    if Path("/proc/self/stat").is_file():
        return _procfs_identity_state(pid)
    return _psutil_identity_state(pid)


_GONE_STATES = frozenset({"Z", "X", "dead", "zombie"})


def _process_lineage(pid: int) -> tuple[_ProcessIdentity, int] | None:
    """A live process's identity (`_process_identity_state`'s) and its parent's PID, read together.

    From one procfs read; through psutil, the parent is read between two
    reads of the identity that must agree, so it is that process's. `None`
    once the process is gone or where neither is available. The footprint
    walk ties each process it may stop to the group with it
    (`runtime.footprint`).
    """
    if Path("/proc/self/stat").is_file():
        stat = _procfs_stat(pid)
        return None if stat is None or stat[1] in _GONE_STATES else (stat[0], stat[2])
    psutil = _get_psutil()
    if psutil is None:
        return None
    try:
        process = psutil.Process(pid)
        identity = _ProcessIdentity(pid=int(pid), start_identity=_psutil_start_identity(process))
        with process.oneshot():
            state, parent = str(process.status()), int(process.ppid())
    except (OSError, psutil.Error, ValueError):
        return None
    after = _psutil_identity_state(pid)
    if state in _GONE_STATES or after is None or after[0] != identity:
        return None
    return identity, parent


def _is_psutil_proc_environ_permission_error(error: SystemError) -> bool:
    """Recognize psutil's macOS wrapper leak for an inaccessible environment."""
    message = str(error)
    cause = error.__cause__ or error.__context__
    return (
        isinstance(cause, PermissionError)
        and "proc_environ" in message
        and "returned a result with an exception set" in message
    )


def _psutil_marked_identities(
    environment_name: str,
    known_identities: Mapping[int, _ProcessIdentity] | None = None,
    created_after: float = 0.0,
) -> list[_ProcessIdentity]:
    """Find marker-bearing processes on platforms without Linux procfs.

    Only processes created at or after `created_after` (epoch seconds) can
    descend from the invocation, so older ones are skipped by their creation
    time without reading their environment.
    """
    psutil = _get_psutil()
    if psutil is None:
        return []
    known = known_identities or {}
    identities: list[_ProcessIdentity] = []
    try:
        processes = psutil.process_iter()
    except (OSError, psutil.Error):
        return identities
    for process in processes:
        try:
            created = process.create_time()
        except (OSError, psutil.Error):
            created = None
        if created is not None and float(created) < created_after:
            continue
        pid = int(process.pid)
        before = _psutil_identity_state(pid)
        if before is None:
            continue
        if known.get(pid) == before[0]:
            # Remembered roots and descendants are revalidated and measured by
            # live_identities(); marker discovery is only for unknown orphans.
            continue
        try:
            if process.environ().get(environment_name) != "1":
                continue
        except (OSError, psutil.Error, ValueError):
            continue
        except SystemError as error:
            if _is_psutil_proc_environ_permission_error(error):
                continue
            raise
        after = _psutil_identity_state(pid)
        if after is not None and after[0] == before[0] and after[1] not in {"dead", "zombie"}:
            identities.append(after[0])
    return identities


# The numbers in Linux's shared system-call table, which every architecture uses but Alpha, IA-64 and MIPS.
_SYS_PIDFD_SEND_SIGNAL = 424
_SYS_PIDFD_OPEN = 434


@lru_cache(maxsize=1)
def _linux_syscall() -> Any:
    """The C library's `syscall` (returning `long`), or `None` where the numbers above do not apply."""
    if not sys.platform.startswith("linux") or os.uname().machine.startswith(("alpha", "ia64", "mips")):
        return None
    import ctypes

    try:
        syscall = ctypes.CDLL(None, use_errno=True).syscall
    except (OSError, AttributeError):
        return None
    syscall.restype = ctypes.c_long
    return syscall


def _pidfd_open(pid: int) -> int:
    """A pidfd for `pid`, or -1: through `os.pidfd_open`, else the system call by number.

    Python builds made against old kernel headers (conda's, for one) have no `os.pidfd_open`.
    """
    opener = getattr(os, "pidfd_open", None)
    if opener is not None:
        try:
            return int(opener(pid))
        except OSError:
            return -1
    syscall = _linux_syscall()
    if syscall is None:
        return -1
    import ctypes

    # Every argument goes as a `long`, the width `syscall` reads its variadic arguments at.
    return int(syscall(ctypes.c_long(_SYS_PIDFD_OPEN), ctypes.c_long(pid), ctypes.c_long(0)))


def _pidfd_send_signal(descriptor: int, signum: int) -> None:
    """Send `signum` through a pidfd: `signal.pidfd_send_signal`, else the system call by number.

    Raises:
        OSError: The signal could not be sent (the process has exited, for one).
    """
    sender = getattr(signal, "pidfd_send_signal", None)
    if sender is not None:
        sender(descriptor, signum)
        return
    syscall = _linux_syscall()
    if syscall is None:
        raise OSError("pidfd_send_signal is unavailable")
    import ctypes

    args = (_SYS_PIDFD_SEND_SIGNAL, descriptor, signum, 0, 0)  # no siginfo, no flags
    if syscall(*(ctypes.c_long(arg) for arg in args)) != 0:
        raise OSError(ctypes.get_errno(), "pidfd_send_signal failed")


def _pidfd_signaling_available() -> bool:
    return hasattr(signal, "pidfd_send_signal") or _linux_syscall() is not None


def _open_pidfd(identity: _ProcessIdentity) -> int | None:
    """Open a Linux pidfd for an unchanged process identity when supported."""
    if not _pidfd_signaling_available():
        return None
    descriptor = _pidfd_open(identity.pid)
    if descriptor < 0:
        return None
    current = _process_identity_state(identity.pid)
    if current is None or current[0] != identity:
        os.close(descriptor)
        return None
    return descriptor


def _kill_process_identity(identity: _ProcessIdentity) -> None:
    """Kill only the process still represented by `identity`."""
    current = _process_identity_state(identity.pid)
    if current is None or current[0] != identity or current[1] in _GONE_STATES:
        return
    descriptor = _open_pidfd(identity)
    if descriptor is not None:
        try:
            _pidfd_send_signal(descriptor, signal.SIGKILL)
        except OSError:
            pass
        finally:
            os.close(descriptor)
        return
    # Non-Linux/non-pidfd fallback: minimize the reuse window by checking the
    # kernel start-time identity immediately before the signal.
    current = _process_identity_state(identity.pid)
    if current is not None and current[0] == identity and current[1] not in _GONE_STATES:
        psutil = _get_psutil()
        if psutil is not None:
            try:
                process = psutil.Process(identity.pid)
                confirmed = _process_identity_state(identity.pid)
                if confirmed is not None and confirmed[0] == identity:
                    process.kill()
                return
            except (OSError, psutil.Error):
                return
        with contextlib.suppress(OSError):
            os.kill(identity.pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def _safe_identity_signaling_available() -> bool:
    """Return whether signaling is guarded by pidfd or psutil PID checks."""
    current = _process_identity_state(os.getpid())
    if current is not None:
        descriptor = _open_pidfd(current[0])
        if descriptor is not None:
            os.close(descriptor)
            return True
    return _get_psutil() is not None


class _InvocationOwnership:
    """Track only descendants carrying one private capture invocation marker."""

    def __init__(self) -> None:
        import secrets

        while True:
            token = secrets.token_hex(16).upper()
            environment_name = f"{_CAPTURE_OWNER_ENV_PREFIX}{token}"
            if environment_name not in os.environ:
                break
        self.environment_name = environment_name
        self.marker = f"{self.environment_name}=1".encode("ascii")
        self.identities: dict[int, _ProcessIdentity] = {}
        # One second of slack covers the coarse kernel start-time clock.
        self.created_after = time.time() - 1.0

    def child_environment(self) -> dict[str, str]:
        """Return an environment that descendants inherit without global mutation."""
        child_environment = os.environ.copy()
        child_environment[self.environment_name] = "1"
        return child_environment

    def remember_pid(self, pid: int) -> None:
        """Retain the current start-time identity for an invocation descendant."""
        current = _process_identity_state(pid)
        if current is not None and current[1] not in _GONE_STATES:
            self.identities[pid] = current[0]

    def refresh_marked(self) -> None:
        """Recover descendants after their original PPID ancestry disappears."""
        marked = _procfs_marked_identities(self.marker)
        if not marked and not Path("/proc/self/stat").is_file():
            marked = _psutil_marked_identities(self.environment_name, self.identities, self.created_after)
        for identity in marked:
            self.identities[identity.pid] = identity

    def live_identities(self) -> list[_ProcessIdentity]:
        """Return retained identities that still name the same live processes."""
        live: list[_ProcessIdentity] = []
        for identity in self.identities.values():
            current = _process_identity_state(identity.pid)
            if current is not None and current[0] == identity and current[1] not in _GONE_STATES:
                live.append(identity)
        return live

    def terminate(self, root_pid: int, *, label: str = "process") -> None:
        """Stop owned descendants, signaling their parent last and rescanning forks."""
        deadline = time.monotonic() + 1.0
        while True:
            self.refresh_marked()
            live = self.live_identities()
            if not live:
                return
            live.sort(key=lambda identity: identity.pid == root_pid)
            for identity in live:
                _kill_process_identity(identity)
            if time.monotonic() >= deadline:
                remaining = self.live_identities()
                if remaining:
                    raise RuntimeError(f"failed to terminate {len(remaining)} owned processes during {label}")
                return
            time.sleep(0.01)

    @staticmethod
    def tracking_available() -> bool:
        """Return whether bounded ownership can be recovered after PPID loss."""
        marker_recovery = Path("/proc/self/stat").is_file() or _get_psutil() is not None
        return marker_recovery and _safe_identity_signaling_available()


def _root_exited(proc: subprocess.Popen[str]) -> bool:
    """Whether the helper's root process has exited, without reaping it."""
    if hasattr(os, "waitid") and hasattr(os, "P_PID") and hasattr(os, "WNOWAIT"):
        try:
            return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            return True
        except OSError:
            pass
    state = _process_identity_state(proc.pid)
    if state is not None:
        return state[1] in _GONE_STATES
    return False


def _stop_process_group(proc: subprocess.Popen[str]) -> None:
    """Stop a helper in one bounded step: SIGTERM to its process group, a short grace, then SIGKILL to the group.

    The helper starts its own session, so its group is the root and every
    descendant that did not start a session of its own. The group id is the
    root's PID, which no other process can take while the root is unreaped,
    so the signals reach this helper's processes only; once the root has been
    reaped nothing is signaled here.
    """
    if proc.returncode is not None or proc.pid <= 0:
        return
    if os.name == "nt" or not hasattr(os, "killpg"):
        with contextlib.suppress(OSError):
            proc.terminate()
        end = time.monotonic() + _GROUP_STOP_GRACE_SEC
        while time.monotonic() < end and not _root_exited(proc):
            time.sleep(0.005)
        with contextlib.suppress(OSError):
            proc.kill()
        return
    if hasattr(os, "getpgrp") and proc.pid == os.getpgrp():
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    end = time.monotonic() + _GROUP_STOP_GRACE_SEC
    while time.monotonic() < end and not _root_exited(proc):
        time.sleep(0.005)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def _sweep_owned(ownership: _InvocationOwnership, root_pid: int, label: str) -> None:
    """Stop any marked descendant still alive: one that started a session of its own escapes the group stop."""
    ownership.terminate(root_pid, label=label)


@lru_cache(maxsize=1)
def _get_psutil():
    """Load the optional process monitor at most once."""
    return optional_module("psutil")


def normalize_subprocess_return_code(returncode: int) -> int:
    """Return shell-style positive codes for subprocess return values.

    Args:
        returncode: A `subprocess` return code, which is negative when the child was
            killed by signal N.

    Returns:
        The code unchanged when it is non-negative, otherwise `128 + N` --
        the shell spelling, so a caller comparing against a documented exit
        code sees one vocabulary.
    """
    rc = int(returncode)
    if rc < 0:
        return 128 + (-rc)
    return rc


# The write ends of the caller lifelines this process holds. An exec closes them (close-on-exec), but a plain fork
# copies them, and a child holding one would keep its helper alive after this process died: the child closes them
# all as it starts. The lock spans each pipe's creation and its registration, each deregistration and its close, and
# every fork, so a child never inherits a writer it does not know, nor closes a number reused since.
_LIFELINE_WRITERS: set[int] = set()
_LIFELINE_LOCK = threading.Lock()


def _open_lifeline() -> tuple[int, int]:
    """A new lifeline pipe `(read_fd, write_fd)`, its write end registered for closing in a forked child."""
    with _LIFELINE_LOCK:
        read_fd, write_fd = os.pipe()
        _LIFELINE_WRITERS.add(write_fd)
    return read_fd, write_fd


def _close_lifeline(write_fd: int) -> None:
    """Close a lifeline's write end (`_open_lifeline`), deregistered first; `-1` (no lifeline) is a no-op."""
    if write_fd < 0:
        return
    with _LIFELINE_LOCK:
        _LIFELINE_WRITERS.discard(write_fd)
        os.close(write_fd)


def _close_lifelines_in_child() -> None:
    """In a forked child, which holds the lock the fork took, close every inherited lifeline writer."""
    for write_fd in _LIFELINE_WRITERS:
        with contextlib.suppress(OSError):
            os.close(write_fd)
    _LIFELINE_WRITERS.clear()
    _LIFELINE_LOCK.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_LIFELINE_LOCK.acquire, after_in_parent=_LIFELINE_LOCK.release, after_in_child=_close_lifelines_in_child
    )


def run_captured_process(
    cmd: Sequence[str],
    *,
    cwd: str | None = None,
    timeout_sec: float = 0.0,
    monitor_label: str = "process",
    stream_stderr: bool = False,
    pass_fds: Sequence[int] = (),
    stdin: Any = None,
    memory_budget_bytes: int | None = None,
    memory_advice: str = "",
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess and clean up its owned descendants.

    The child starts in a separate session. A timeout, or an exception in
    the caller (KeyboardInterrupt included), stops it in one bounded step: its
    process group gets SIGTERM and, after a short grace, SIGKILL. A caller
    killed outright cannot do that, so every helper also gets a caller
    lifeline: the read end of a pipe whose write end only this call holds
    (a child this process forks closes its copy as it starts), named in its
    environment as `LIFELINE_ENV`. autkit's own helpers and Leon's Desauto
    watch it (src/cpp/core/io/caller_lifeline.hpp) and exit at end-of-file,
    which comes as soon as this process dies, however it dies; one that
    cannot watch it exits at start with status 2 and says why on stderr. Bounded runs also give it an inherited
    ownership marker; after every exit path a deferred sweep
    (`deferred_cleanup`) stops any marked descendant still alive, such as a
    nested session whose intermediate parent exited, once the call has built
    its result. PID/start-time identities with pidfd or psutil signaling
    avoid reused or unrelated PIDs. A bounded launch fails closed when
    ownership checks are unavailable.

    A watchdog reads the helper's footprint (`runtime.footprint`: its process
    group and every process descending from it in a group of its own, such
    as the native engine's Desauto supervisor) and stops the group, as at a
    timeout, once the sum passes the helper limit (the memory budget, at least
    `HELPER_MEMORY_FLOOR_BYTES`), so no helper can exhaust the machine, timer
    or not; the call then raises `HelperMemoryLimitError`. The processes it
    started in groups of their own are stopped first, each by the identity
    read with its parent link (`started_processes`). The first reading
    comes `_WATCHDOG_MIN_POLL_SEC` after launch; each next one comes after half
    the time the headroom lasts at the growth last seen (at least
    `_WATCHDOG_ASSUMED_GROWTH`), between that and `_WATCHDOG_POLL_SEC`.

    Args:
        cmd: Command argument vector, executed without a shell.
        cwd: Child working directory.
        timeout_sec: Timeout in seconds; nonpositive values are unbounded.
        monitor_label: Name used in cleanup diagnostics.
        stream_stderr: Inherit stderr for live progress.
        pass_fds: Descriptors inherited by the child.
        stdin: The child's standard input (a file object or descriptor), or
            None to inherit this process's.
        memory_budget_bytes: The footprint the helper's process group may
            reach; None uses the call's memory budget (its `memory_budget_mb`,
            else the default safety budget), 0 turns the watchdog off.
        memory_advice: What the caller can change, appended to the message of
            a helper stopped at the budget.

    Returns:
        Completed process with captured stdout, return code and stderr.
        Inherited stderr is returned as an empty string.

    Raises:
        StaleNativeBuildError: `cmd[0]` is one of the package's own helpers
            and was built from other native sources.
    """

    # One of the package's own helpers must come from the sources beside it (`runtime.native_build`).
    require_current_build(cmd[0])
    timeout_val = float(timeout_sec)
    bounded_invocation = timeout_val > 0.0
    ownership = _InvocationOwnership() if bounded_invocation else None
    if ownership is not None and not ownership.tracking_available():
        raise RuntimeError(
            "bounded process ownership tracking needs Linux pidfds (kernel 5.3+) or psutil (`pip install psutil`); "
            "refusing to launch without descendant cleanup"
        )

    environment = os.environ.copy() if ownership is None else ownership.child_environment()
    use_posix_lifeline = os.name != "nt"
    lifeline_read = -1
    lifeline_write = -1
    if use_posix_lifeline:
        # The write end stays in this process alone until the helper is reaped: pipes are not inheritable, and a child
        # this process forks closes it (`_open_lifeline`).
        lifeline_read, lifeline_write = _open_lifeline()
        environment[LIFELINE_ENV] = str(lifeline_read)
    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": environment,
        "stdout": subprocess.PIPE,
        "stderr": None if stream_stderr else subprocess.PIPE,
        "stdin": stdin,
        "text": True,
        "start_new_session": True,
    }
    if use_posix_lifeline:
        popen_kwargs["pass_fds"] = (*pass_fds, lifeline_read)
    elif pass_fds:
        popen_kwargs["pass_fds"] = tuple(pass_fds)
    try:
        proc = subprocess.Popen(list(cmd), **popen_kwargs)
    except BaseException:
        if lifeline_write >= 0:
            _close_lifeline(lifeline_write)
        raise
    finally:
        if lifeline_read >= 0:
            os.close(lifeline_read)

    def _stop_process_tree(*, kill_descendants_first: bool = False) -> None:
        descendants: tuple[Any, ...] = ()
        with contextlib.suppress(Exception):
            descendants = tuple(started_processes(proc.pid, _process_lineage))
        if kill_descendants_first:
            with contextlib.suppress(Exception):
                for identity in descendants:
                    _kill_process_identity(identity)
        try:
            _stop_process_group(proc)
        finally:
            with contextlib.suppress(Exception):
                if not kill_descendants_first:
                    for identity in descendants:
                        _kill_process_identity(identity)
                for identity in started_processes(proc.pid, _process_lineage):
                    _kill_process_identity(identity)

    tree_stopped = False
    try:
        if ownership is not None:
            ownership.remember_pid(int(proc.pid))
        deadline = time.monotonic() + timeout_val if timeout_val > 0.0 else None
        call_budget = _call_memory_budget_bytes() if memory_budget_bytes is None else max(0, int(memory_budget_bytes))
        limit = helper_memory_limit_bytes(call_budget)
        watched = limit > 0 and footprint_available()
        poll_sec = _WATCHDOG_MIN_POLL_SEC if watched else 0.25 if timeout_val > 0.0 else None
        last_reading: tuple[float, int] | None = None
        stdout = ""
        stderr = ""
        while True:
            try:
                if poll_sec is None:
                    stdout, stderr = proc.communicate(timeout=None)
                    break
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                # Poll in short chunks only for a timeout or the memory watchdog;
                # otherwise `communicate()` can block normally without busy-waiting.
                timeout_chunk = poll_sec if remaining is None else min(poll_sec, max(0.001, remaining))
                stdout, stderr = proc.communicate(timeout=timeout_chunk)
                break
            except subprocess.TimeoutExpired as ex:
                # Read while the root is unreaped, so the group is still this helper's.
                reading = helper_footprint(proc.pid) if watched else None
                if reading is not None:
                    used = reading.total_bytes
                    now = time.monotonic()
                    growth = 0.0
                    if last_reading is not None and now > last_reading[0]:
                        growth = (used - last_reading[1]) / (now - last_reading[0])
                    last_reading = (now, used)
                    if used > limit:
                        # The groups it started first, while their parents in the helper's group still hold their
                        # PIDs, each by the identity read with its parent link: a PID reused since is skipped.
                        _stop_process_tree(kill_descendants_first=True)
                        tree_stopped = True
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.communicate(timeout=1.0)
                        label = os.path.basename(str(cmd[0])) if monitor_label == "process" else monitor_label
                        what = f"{label} was stopped at its footprint"
                        if reading.started_bytes:
                            what = (
                                f"{label} was stopped at the footprint of its process group "
                                f"({reading.group_bytes >> 20} MB) and the process groups it started "
                                f"({reading.started_bytes >> 20} MB)"
                            )
                        raise HelperMemoryLimitError(
                            helper_memory_message(what, used, limit, memory_advice, budget_bytes=call_budget),
                            used,
                            call_budget,
                            limit,
                        ) from ex
                    poll_sec = _watchdog_wait_sec(used, limit, growth)
                if deadline is not None and time.monotonic() >= deadline:
                    _stop_process_tree()
                    tree_stopped = True
                    try:
                        stdout, stderr = proc.communicate(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        stdout, stderr = "", ""
                    raise subprocess.TimeoutExpired(
                        ex.cmd,
                        ex.timeout,
                        output=stdout,
                        stderr=stderr,
                    ) from ex
                continue
        return subprocess.CompletedProcess(list(cmd), int(proc.returncode), stdout, stderr or "")
    except BaseException:
        # Parent interruption, decoding errors and monitor failures stop the
        # helper the same way as a timeout. Always reap the launched root.
        try:
            if not tree_stopped:
                _stop_process_tree()
        finally:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"failed to reap subprocess during {monitor_label}") from exc
        raise
    finally:
        _close_lifeline(lifeline_write)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        if ownership is not None:
            deferred_cleanup.defer(
                functools.partial(_sweep_owned, ownership, int(proc.pid), monitor_label), after_calls=True
            )


def run_native_automorphisms_nanobind(
    native_module: Any,
    *,
    matrix_bin: Any,
    vectors_bin: Any | None,
    argv: Sequence[str],
    matrix_binary_blob: Callable[[Any], Any],
) -> dict[str, object]:
    """Run one full `automorphisms` call through the nanobind extension.

    The matrix and the optional invariant/support vectors cross the boundary as
    `.bmat` byte blobs made by `matrix_binary_blob`; `argv` is the
    command-line-style argument vector of the native parser. Returns the
    native JSON-like payload.
    """
    matrix_blob = _native_bytes_blob(matrix_binary_blob, matrix_bin)
    vectors_blob = None if vectors_bin is None else _native_bytes_blob(matrix_binary_blob, vectors_bin)
    return native_module.run_native_automorphisms_binary(matrix_blob, vectors_blob, list(argv))


def run_native_low_weight_nanobind(
    native_module: Any,
    *,
    matrix_bin: Any,
    argv: Sequence[str],
    matrix_binary_blob: Callable[[Any], Any],
    vectors_bin: Any | None = None,
) -> tuple[dict[str, object], Any]:
    """Run one call through the nanobind extension and capture its invariant rows.

    The core run is the one `run_native_automorphisms_nanobind` makes; the
    rows it would dump (the found rows, or the supplied `vectors_bin` after
    deduplication) come back as a `.bmat` blob beside the native payload.
    """
    vectors_blob = None if vectors_bin is None else _native_bytes_blob(matrix_binary_blob, vectors_bin)
    return native_module.run_native_low_weight_binary(
        _native_bytes_blob(matrix_binary_blob, matrix_bin), list(argv), vectors_blob
    )


def run_native_low_weight_store_nanobind(
    native_module: Any,
    *,
    matrix_bin: Any,
    output_path: str,
    argv: Sequence[str],
    matrix_binary_blob: Callable[[Any], Any],
) -> dict[str, object]:
    """Run one low-weight call that writes its rows to the `.cw.npz` store at `output_path`."""
    return native_module.run_native_low_weight_store_binary(
        _native_bytes_blob(matrix_binary_blob, matrix_bin), str(output_path), list(argv)
    )


__all__ = [
    "normalize_subprocess_return_code",
    "run_captured_process",
    "run_native_low_weight_nanobind",
    "run_native_low_weight_store_nanobind",
    "run_native_automorphisms_nanobind",
]
