"""Native executables, subprocess runners and worker-thread sizing for the engines.

Resolves a working Desauto binary (smoke-tested once per binary and cached),
runs native helpers under the call deadline, and sizes
worker pools from the hardware, cgroup and affinity limits.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ..bindings import _payload as _binding_payload
from ..bindings import _runtime as _binding_runtime
from ..bindings import _transport as _binding_transport
from ..runtime._optional_imports import optional_native_package_module
from ..runtime._thread_budget import _resolve_worker_threads
from ..runtime.deadline import DeadlineExceeded, helper_time_left, subprocess_timeout
from ..runtime import runtime_paths as _runtime_paths
from ..runtime.matrix_runtime_io import extract_last_json_object
from ..runtime.runtime_paths import scratch_dir
from .leon_compat import write_cayley_matrix
from .plan import ThreadBudget

_automorphism_native = optional_native_package_module(__package__, "_automorphism_native")


_HELPER_HEALTH_CACHE: dict[str, tuple[bool, str]] = {}


_HELPER_HEALTH_CACHE_LOCK = threading.Lock()


_HELPER_HEALTH_PROBE_LOCKS: dict[str, threading.Lock] = {}


HELPER_SMOKE_TIMEOUT_SEC = 5.0
"""Time allowed to the one-time health check of a helper binary (Desauto, graph_aut) on a tiny input."""

# Passed smoke checks are also recorded on disk, keyed by the binary's real
# path, device, inode, modification time and size, so a fresh process skips the
# check (a helper spawn and a process-table scan) for a binary already checked;
# the first launch of a newly written binary, which the operating system may
# take longer to start, happens there and not in a timed call.
# Only a pass is recorded, a wrapper script is never recorded (its target can
# change under an unchanged script), and any read or write failure falls back
# to the check. The record only skips the check; the binary still comes from
# the install's candidates.
_HELPER_SMOKE_RECORD_NAME = "helper_smoke.json"
_HELPER_SMOKE_RECORD_LIMIT = 32
_HELPER_SMOKE_RECORD_MAX_BYTES = 1 << 20


def _helper_smoke_record_path() -> Path:
    """The smoke record: under `$AUTKIT_CACHE_DIR`, else `$XDG_CACHE_HOME/autkit` or `~/.cache/autkit`."""
    root = os.environ.get("AUTKIT_CACHE_DIR")
    if not root:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        root = os.path.join(base, "autkit")
    return Path(root) / _HELPER_SMOKE_RECORD_NAME


def _recordable_binary(path: str) -> bool:
    """Whether `path` resolves to a binary rather than a script."""
    try:
        with open(os.path.realpath(path), "rb") as fh:
            return fh.read(2) != b"#!"
    except OSError:
        return False


_SMOKE_RECORD_MEMO: tuple[tuple[str, int, int, int] | None, dict[str, str]] = (None, {})
_SMOKE_RECORD_LOCK = threading.Lock()


def _read_helper_smoke_record() -> dict[str, str]:
    global _SMOKE_RECORD_MEMO
    record_path = _helper_smoke_record_path()
    try:
        st = record_path.stat()
        if st.st_size > _HELPER_SMOKE_RECORD_MAX_BYTES:
            return {}
        stamp = (str(record_path), st.st_ino, st.st_mtime_ns, st.st_size)
        with _SMOKE_RECORD_LOCK:
            if _SMOKE_RECORD_MEMO[0] == stamp:
                return dict(_SMOKE_RECORD_MEMO[1])
        data = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    parsed = {str(k): str(v) for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}
    with _SMOKE_RECORD_LOCK:
        _SMOKE_RECORD_MEMO = (stamp, parsed)
    return dict(parsed)


def _recorded_smoke_pass(cache_key: str) -> tuple[bool, str] | None:
    """The pass the on-disk record holds for `cache_key`, then also held in this process; else None.

    The caller checks that the binary is recordable (`_recordable_binary`).
    """
    if _read_helper_smoke_record().get(cache_key) != "smoke=ok":
        return None
    result = (True, "smoke=ok (recorded)")
    _set_helper_health_cache(cache_key, result)
    return result


def _record_helper_smoke_pass(cache_key: str) -> None:
    """Add one passed check to the record, written atomically; failures are ignored."""
    record_path = _helper_smoke_record_path()
    entries = _read_helper_smoke_record()
    entries.pop(cache_key, None)
    entries[cache_key] = "smoke=ok"
    kept = dict(list(entries.items())[-_HELPER_SMOKE_RECORD_LIMIT:])
    tmp_name = None
    try:
        record_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=record_path.parent, prefix=".helper_smoke.", suffix=".tmp", delete=False, encoding="utf-8"
        ) as fh:
            tmp_name = fh.name
            json.dump(kept, fh)
        os.replace(tmp_name, record_path)
        tmp_name = None
    except OSError:
        pass
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


def _get_helper_health_cache(cache_key: str) -> tuple[bool, str] | None:
    """Return a cached helper health result without racing concurrent jobs."""
    with _HELPER_HEALTH_CACHE_LOCK:
        return _HELPER_HEALTH_CACHE.get(cache_key)


def _set_helper_health_cache(cache_key: str, result: tuple[bool, str]) -> None:
    """Store a helper health result under the shared cache lock."""
    with _HELPER_HEALTH_CACHE_LOCK:
        _HELPER_HEALTH_CACHE[cache_key] = result


def _helper_health_probe_lock(cache_key: str) -> threading.Lock:
    """Return the per-binary lock that serializes expensive smoke probes."""
    with _HELPER_HEALTH_CACHE_LOCK:
        lock = _HELPER_HEALTH_PROBE_LOCKS.get(cache_key)
        if lock is None:
            lock = threading.Lock()
            _HELPER_HEALTH_PROBE_LOCKS[cache_key] = lock
        return lock


def _automorphism_native_extension_available() -> bool:
    return _automorphism_native is not None


def _require_automorphism_native_extension() -> None:
    """Raise `ImportError` when the in-process automorphism engine is not built."""
    if not _automorphism_native_extension_available():
        raise ImportError(f"autkit._automorphism_native is not built; {_binding_runtime.NATIVE_REBUILD_HINT}")


def in_process_desauto_limits() -> tuple[int, int] | None:
    """The in-process Desauto solver's largest degree and invariant-row count, as the engine states them.

    `None` when the engine is not built.
    """
    native = _automorphism_native
    if native is None:
        return None
    return int(native.IN_PROCESS_DESAUTO_MAX_DEGREE), int(native.IN_PROCESS_DESAUTO_MAX_INVARIANT_ROWS)


def _effective_threads_for_parallel_jobs(threads: int, *, app_parallel_jobs: int = 1) -> int:
    """Resolve worker threads for multi-job application environments.

    - `threads > 0`: explicit thread count.
    - `threads == -1`: use all hardware threads for this one job.
    - `threads == 0`: auto-size from the shared hardware/cgroup/affinity limit,
      divided by `app_parallel_jobs` to reduce oversubscription when the caller
      runs multiple jobs concurrently.
    """
    t = int(threads)
    if t > 0:
        return t
    if t == -1:
        return _resolve_worker_threads(-1)
    jobs = int(max(1, app_parallel_jobs))
    cpu = _resolve_worker_threads(0)
    return int(max(1, cpu // jobs))


def _validate_worker_thread_budget(
    threads: int,
    worker_thread_budget: int | None,
) -> int | None:
    """Validate an optional outer-scheduler worker ceiling."""
    if worker_thread_budget is None:
        return None
    budget = int(worker_thread_budget)
    if budget < 1:
        raise ValueError("worker_thread_budget must be >= 1")
    if int(threads) != 0:
        raise ValueError("worker_thread_budget is only valid with threads=0")
    return budget


def _stamp_thread_telemetry(
    payload: dict[str, object],
    *,
    requested_threads: int,
    resolved_threads: int,
    preserve_native_effective: bool,
) -> None:
    """Expose the raw request without replacing native random-GE truth.

    Native random-GE owns `threads=0` auto-resolution and receives the raw
    public request through either transport. Only that kernel knows how many
    workers entered an executed batch after its serial-route and
    batch-size policies; zero means no worker entered a batch.
    Native external-vector processing likewise preserves its serial effective
    count; a payload without a count ran no worker. Other low-weight families
    report the Python-side resolved count.
    """
    payload["requested_threads"] = int(requested_threads)
    if preserve_native_effective:
        native_effective = payload.get("effective_threads")
        # A payload cut before any batch (a timeout or an error) carries no count: no worker ran.
        if isinstance(native_effective, bool) or not isinstance(native_effective, int) or native_effective < 0:
            native_effective = 0
        payload["effective_threads"] = native_effective
        params = payload.get("params")
        if isinstance(params, dict):
            params["effectiveThreads"] = native_effective
    else:
        payload["effective_threads"] = int(resolved_threads)
    if not isinstance(payload.get("thread_budget"), dict):
        total = max(1, int(resolved_threads))
        payload["thread_budget"] = ThreadBudget(total=total, seed_workers=total, inner_workers=1).as_dict()


def _summarize_desauto_smoke_failure(returncode: int, stderr: str, stdout: str) -> str:
    rc = _binding_transport.normalize_subprocess_return_code(int(returncode))
    if rc == 139:
        return "segfault (return_code=139)"
    if rc == 134:
        return "aborted (return_code=134)"

    err_text = str(stderr or "").replace("\n", " ").strip()
    out_text = str(stdout or "").replace("\n", " ").strip()
    if "Error:" in err_text:
        msg = err_text[err_text.find("Error:") :].strip()
    elif "Error:" in out_text:
        msg = out_text[out_text.find("Error:") :].strip()
    else:
        msg = (err_text or out_text).strip()
    if not msg:
        return f"return_code={rc}"
    if len(msg) > 180:
        msg = msg[:177] + "..."
    return f"return_code={rc}: {msg}"


def _run_captured_process(
    cmd: Sequence[str],
    *,
    cwd: str | None = None,
    timeout_sec: float = 0.0,
    pass_fds: Sequence[int] = (),
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with a timeout and capture its output.

    When the command carries `--progress`, the child's stderr is streamed to
    the terminal so the native progress bar renders live.
    """
    return _binding_transport.run_captured_process(
        cmd,
        cwd=cwd,
        timeout_sec=timeout_sec,
        stream_stderr="--progress" in cmd,
        pass_fds=pass_fds,
    )


def _smoke_checked(path: str, probe: Callable[[str, float], tuple[bool, str]], *, label: str) -> tuple[bool, str]:
    """Check a helper binary once: `probe(command, timeout)` runs it on a tiny input.

    The result is cached in this process, and a pass of a binary (never a
    wrapper script) is also recorded on disk, so later processes skip the
    check. A probe that runs past its time raises `subprocess.TimeoutExpired`.
    """
    command = str(path)
    if not _binding_runtime.has_executable(command):
        return (False, "not executable")
    cache_key = _binding_runtime.command_cache_key(command)
    cached = _get_helper_health_cache(cache_key)
    if cached is not None:
        return cached

    lock = _helper_health_probe_lock(cache_key)
    # Under a call deadline the wait for another caller's probe of the same binary is bounded like the probe itself:
    # by the time a helper may still take (the deadline less the helper reserve).
    wait = helper_time_left()
    if not lock.acquire(timeout=-1 if wait is None else wait):
        raise DeadlineExceeded(f"the call deadline passed while another caller checked {label}")
    with contextlib.ExitStack() as held:
        held.callback(lock.release)
        # Another batch-caller worker may have finished the same probe while this caller
        # waited on the per-binary lock.
        cached = _get_helper_health_cache(cache_key)
        if cached is not None:
            return cached
        recordable = _recordable_binary(command)
        recorded = _recorded_smoke_pass(cache_key) if recordable else None
        if recorded is not None:
            return recorded
        # A binary is probed at the real path the key names, so a symlink switched between keying and launch cannot
        # pass for another binary; a script runs by its own name (it may locate siblings from it).
        probe_cmd = os.path.realpath(command) if recordable else command
        # Under a call deadline the probe gets at most the time a helper may still take (the deadline less the helper
        # reserve, which `helper_time_left` raises inside); a probe the deadline cut short says nothing about the
        # binary, so it raises instead of being cached.
        left = helper_time_left()
        probe_timeout = HELPER_SMOKE_TIMEOUT_SEC if left is None else min(HELPER_SMOKE_TIMEOUT_SEC, left)
        if probe_timeout <= 0.0:
            raise DeadlineExceeded(f"the call deadline passed before the {label} smoke check")
        result: tuple[bool, str]
        try:
            result = probe(probe_cmd, probe_timeout)
        except subprocess.TimeoutExpired as ex:
            if probe_timeout < HELPER_SMOKE_TIMEOUT_SEC:
                raise DeadlineExceeded(f"the call deadline stopped the {label} smoke check") from ex
            result = (False, f"timeout>{HELPER_SMOKE_TIMEOUT_SEC:g}s")
        except OSError as ex:
            result = (False, f"oserror: {ex}")

        if _binding_runtime.command_cache_key(command) != cache_key:
            # The binary changed under the probe: the result belongs to neither identity, so the candidate is
            # passed over (uncached) rather than approved for whatever it now names.
            return (False, "changed during the smoke check")
        _set_helper_health_cache(cache_key, result)
        if result[0] and recordable:
            _record_helper_smoke_pass(cache_key)
        return result


def _desauto_smoke_probe(probe_cmd: str, timeout_sec: float, *, tmp_dir: str) -> tuple[bool, str]:
    """Run Desauto's `-code` on a tiny code in a scratch directory."""
    _runtime_paths.ensure_dir(tmp_dir)
    M = np.asarray(
        [
            [1, 0, 1, 0],
            [0, 1, 0, 1],
        ],
        dtype=np.int8,
    )
    with tempfile.TemporaryDirectory(prefix="bind_desauto_smoke_", dir=tmp_dir) as work:
        checks_name = "G"
        vectors_name = "V"
        out_name = "A"
        write_cayley_matrix(os.path.join(work, checks_name), M, var_name="Mat")
        write_cayley_matrix(os.path.join(work, vectors_name), M, var_name="Mat")
        proc = _run_captured_process(
            [probe_cmd, "-code", "-i", f"{checks_name}::Mat", f"{vectors_name}::Mat", out_name],
            cwd=work,
            timeout_sec=timeout_sec,
        )
        if proc.returncode != 0:
            return (False, _summarize_desauto_smoke_failure(proc.returncode, proc.stderr, proc.stdout))
        if not os.path.exists(os.path.join(work, out_name)):
            return (False, "smoke output missing")
        return (True, "smoke=ok")


def _desauto_smoke_path(path: str, *, tmp_dir: str) -> tuple[bool, str]:
    """Validate a desauto candidate with a tiny direct `-code` run (`_smoke_checked`)."""
    return _smoke_checked(path, functools.partial(_desauto_smoke_probe, tmp_dir=tmp_dir), label="Desauto")


def _usage_probe(probe_cmd: str, timeout_sec: float) -> tuple[bool, str]:
    """Run a helper's `--help`: it starts, prints its usage and exits 0 (`_smoke_checked`)."""
    proc = _run_captured_process([probe_cmd, "--help"], timeout_sec=timeout_sec)
    if proc.returncode != 0:
        return (False, f"return_code={_binding_transport.normalize_subprocess_return_code(proc.returncode)}")
    if "Usage:" not in (proc.stdout or "") + (proc.stderr or ""):
        return (False, "no usage text")
    return (True, "smoke=ok")


HELPER_BINARIES = (
    "automorphisms",
    "desauto",
    "graph_aut",
    "css_logical_diag",
    "css_logical_comm",
    "css_logical_depth1",
)
"""Every helper binary a call can launch under its deadline (`check_helpers_before_timer` checks each once)."""


def check_helpers_before_timer(
    timeout_sec: object,
    helpers: Sequence[str],
    *,
    engine_options: object = None,
    desauto_path: object = None,
    tmp_dir: object = None,
) -> None:
    """Smoke-check, once per binary, the helpers a timed call can launch, before the call's own work.

    Each timed entry point calls this at one place, at the start of its
    deadline, which the check is charged to: an explicit timer holds even on
    a cold binary. The first launch of a newly written binary, which the
    operating system can take longer to start, happens here rather than in a
    stage that cannot stop, and later calls find the check cached in the
    process or recorded on disk. A check the deadline cuts short is not
    recorded and leaves the call to return its timeout. Without a timer
    nothing runs. A helper that is missing or fails its check is left to the
    call, which reports it in its own terms.
    """
    if not timeout_sec:
        return
    options = engine_options if isinstance(engine_options, dict) else {}
    desauto = desauto_path if desauto_path is not None else options.get("desauto_path")
    scratch = tmp_dir if isinstance(tmp_dir, (str, os.PathLike)) else None
    for name in helpers:
        if name not in HELPER_BINARIES:
            raise ValueError(f"unknown helper {name!r}; choose from {', '.join(HELPER_BINARIES)}")
        with contextlib.suppress(OSError, RuntimeError, ValueError, TypeError, DeadlineExceeded):
            if name == "desauto":
                resolve_working_desauto_path(
                    os.fspath(desauto) if isinstance(desauto, (str, os.PathLike)) else None,
                    tmp_dir=None if scratch is None else os.fspath(scratch),
                )
            elif name == "graph_aut":
                from .graph_automorphism_backends import check_graph_helper

                check_graph_helper(options.get("graph_aut_path"))
            else:
                resolved = _binding_runtime.resolve_cmd_path(name)
                if _binding_runtime.has_executable(resolved):
                    _smoke_checked(resolved, _usage_probe, label=name)


def known_checked_desauto_path(
    desauto_path: str | None = None, *, tmp_dir: str | None = None
) -> tuple[str, str] | None:
    """A Desauto selection already checked in this process or recorded on disk, found without probing; else None."""
    tmp_dir = scratch_dir(tmp_dir)
    checked = _binding_runtime.cached_desauto_resolution(desauto_path, tmp_dir=tmp_dir)
    if checked is not None:
        return checked
    path, _note = _binding_runtime.resolve_working_desauto_path(desauto_path, tmp_dir=tmp_dir, smoke_path=None)
    if not _binding_runtime.has_executable(path):
        return None
    cache_key = _binding_runtime.command_cache_key(path)
    health = _get_helper_health_cache(cache_key)
    if health is None and _recordable_binary(path):
        health = _recorded_smoke_pass(cache_key)
    return (path, f"using desauto {path!r}; {health[1]}") if health is not None and health[0] else None


def resolve_working_desauto_path(
    desauto_path: str | None = None,
    *,
    tmp_dir: str | None = None,
    smoke: bool = True,
) -> tuple[str, str]:
    """Resolve to a working desauto entrypoint, preferring concrete binaries.

    With `smoke=False` the first installed candidate is returned unchecked, for
    a run that reaches Desauto only if the in-process solver declines.
    """
    tmp_dir = scratch_dir(tmp_dir)
    return _binding_runtime.resolve_working_desauto_path(
        desauto_path,
        tmp_dir=tmp_dir,
        smoke_path=_desauto_smoke_path if smoke else None,
    )


class _NativeCommandError(RuntimeError):
    """RuntimeError carrying parsed native-helper failure details."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stdout: str,
        stderr: str,
        payload: dict[str, object] | None,
    ) -> None:
        super().__init__(message)
        self.returncode = int(returncode)
        self.stdout = str(stdout)
        self.stderr = str(stderr)
        self.payload = dict(payload or {})


def raise_if_helper_memory_stop(payload: object) -> None:
    """Raise `HelperMemoryLimitError` when the native engine stopped Desauto at the call's memory budget."""
    if not isinstance(payload, dict):
        return
    used = payload.get("helper_memory_footprint_bytes")
    budget = payload.get("helper_memory_budget_bytes")
    limit = payload.get("helper_memory_limit_bytes")
    if isinstance(used, int) and used > 0 and isinstance(budget, int):
        hint = str(payload.get("hint") or "")
        message = str(payload.get("message") or "desauto was stopped at the call's memory budget")
        raise _binding_transport.HelperMemoryLimitError(
            f"{message}; {hint}" if hint else message,
            used,
            budget,
            _binding_transport.helper_memory_limit_bytes(budget) if not isinstance(limit, int) else limit,
        )


def _run_json_cmd(
    cmd: Sequence[str],
    *,
    timeout_sec: float = 0.0,
    pass_fds: Sequence[int] = (),
) -> dict[str, object]:
    """Run a native helper that prints JSON, bounded by `timeout_sec` (`0` = none) and the call deadline."""
    cmd_list = [str(item) for item in cmd]
    timeout, deadline_bound = subprocess_timeout(timeout_sec)
    try:
        proc = _run_captured_process(cmd_list, timeout_sec=timeout, pass_fds=pass_fds)
    except subprocess.TimeoutExpired as ex:
        if deadline_bound:
            raise DeadlineExceeded(f"{Path(cmd_list[0]).name} was stopped at the call deadline") from ex
        raise
    if proc.returncode == 0:
        payload = extract_last_json_object(proc.stdout)
        return _binding_payload.require_ok_payload(payload, command=" ".join(cmd_list))
    payload = {}
    with contextlib.suppress(ValueError, json.JSONDecodeError):
        payload = extract_last_json_object(proc.stdout)
    raise_if_helper_memory_stop(payload)
    msg = payload.get("message") if payload else None
    raise _NativeCommandError(
        (
            f"command failed rc={proc.returncode}; cmd={' '.join(cmd_list)}; "
            f"msg={msg!r}; stderr={proc.stderr.strip()!r}; stdout={proc.stdout.strip()!r}"
        ),
        returncode=int(proc.returncode),
        stdout=str(proc.stdout),
        stderr=str(proc.stderr),
        payload=payload,
    )


__all__ = [
    "resolve_working_desauto_path",
]
