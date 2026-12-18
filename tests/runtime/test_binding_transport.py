"""Native process boundary: helper resolution, bounded subprocess transport, RSS enforcement and descendant cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _code_fixtures import CODE_422, corpus

from autkit.automorphism import automorphism_finder as af
from autkit.bindings import _runtime, _transport
from autkit.low_weight import stern_ge_low_weight as sge
from autkit.runtime import deferred_cleanup

_LINUX_ONLY = pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="needs Linux procfs")


def _make_executable(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


# --------------------------------------------------------------------------
# Helper resolution: explicit paths are taken literally, defaults are smoked
# --------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["bin-and-leon", "leon-only"])
def test_default_desauto_prefers_the_smoked_concrete_native_binary(monkeypatch, tmp_path: Path, layout: str) -> None:
    bin_dir, leon_dir = tmp_path / "repo" / "bin", tmp_path / "repo" / "third_party" / "leon"
    for directory in (bin_dir, leon_dir):
        if layout == "bin-and-leon" or directory == leon_dir:
            for name in ("desauto", "desauto.nativebin"):
                _make_executable(directory / name)
    monkeypatch.setattr(_runtime, "NATIVE_BIN_DIR", str(bin_dir))
    monkeypatch.setattr(_runtime, "LEON_BUILD_DIR", str(leon_dir))
    monkeypatch.setattr(_runtime, "DESAUTO_WRAPPER_PATH", str(bin_dir / "desauto"))
    _runtime._RESOLVED_DESAUTO_CACHE.clear()
    smoked: list[str] = []

    resolved, note = _runtime.resolve_working_desauto_path(
        None,
        tmp_dir=str(tmp_path / "tmp"),
        smoke_path=lambda path, *, tmp_dir: (smoked.append(path) or True, "smoke=ok"),
    )

    expected = str((bin_dir if layout == "bin-and-leon" else leon_dir) / "desauto.nativebin")
    assert resolved == expected
    assert smoked == [expected]
    assert "switched from" in note


@pytest.mark.parametrize(
    "case",
    [
        "explicit-missing",
        "explicit-non-executable",
        "explicit-failed-smoke",
        "explicit-ok",
        "explicit-trailing-space",
        "relative-follows-cwd",
        "bare-name-uses-path-not-repo-default",
        "atomic-replace-changes-cache-key",
    ],
)
def test_helper_path_resolution(monkeypatch, tmp_path: Path, case: str) -> None:
    fallback_dir = tmp_path / "fallback"
    for name in ("desauto", "desauto.nativebin"):
        _make_executable(fallback_dir / name)
    monkeypatch.setattr(_runtime, "NATIVE_BIN_DIR", str(fallback_dir))
    monkeypatch.setattr(_runtime, "LEON_BUILD_DIR", None)
    monkeypatch.setattr(_runtime, "DESAUTO_WRAPPER_PATH", str(fallback_dir / "desauto"))
    if case != "bare-name-uses-path-not-repo-default":
        monkeypatch.setattr(_runtime.shutil, "which", lambda name: None)
    _runtime._RESOLVED_DESAUTO_CACHE.clear()
    resolve_desauto = _runtime.resolve_working_desauto_path

    if case in {"explicit-missing", "explicit-non-executable"}:
        bad = tmp_path / case
        if case == "explicit-non-executable":
            bad.write_text("#!/bin/sh\n", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match=str(bad)):
            resolve_desauto(str(bad), smoke_path=None)
    elif case == "explicit-failed-smoke":
        # A failing smoke of the requested helper is an error, never a switch to the fallback.
        requested = _make_executable(tmp_path / "requested-desauto")
        with pytest.raises(RuntimeError, match=requested):
            resolve_desauto(
                requested, tmp_dir=str(tmp_path / "t"), smoke_path=lambda p, *, tmp_dir: (p != requested, "")
            )
    elif case in {"explicit-ok", "explicit-trailing-space"}:
        _make_executable(tmp_path / "helper")
        requested = _make_executable(tmp_path / ("helper" if case == "explicit-ok" else "helper "))
        resolved = _runtime.resolve_explicit_cmd_path(requested)
        _runtime.assert_executable_available(tool="automorphisms", requested=requested, resolved=resolved)
        selected, note = resolve_desauto(requested, tmp_dir=str(tmp_path / "c"), smoke_path=None)
        assert resolved == selected == requested
        assert "using desauto" in note
    elif case == "relative-follows-cwd":
        for name in ("first", "second"):
            _make_executable(tmp_path / name / "desauto")
        for name in ("first", "second"):
            monkeypatch.chdir(tmp_path / name)
            found, _ = resolve_desauto("./desauto", smoke_path=None)
            assert Path(found).resolve() == (tmp_path / name / "desauto").resolve()
    elif case == "bare-name-uses-path-not-repo-default":
        requested = _make_executable(tmp_path / "path" / "automorphisms")
        decoy = _make_executable(tmp_path / "repo-decoy-native")
        monkeypatch.setenv("PATH", str(tmp_path / "path"))
        monkeypatch.setitem(_runtime.KNOWN_NATIVE_EXECUTABLES, "automorphisms", decoy)
        assert Path(_runtime.resolve_cmd_path("automorphisms")).resolve() == Path(decoy).resolve()
        assert Path(_runtime.resolve_explicit_cmd_path("automorphisms")).resolve() == Path(requested).resolve()
    else:
        tool = tmp_path / "desauto"
        tool.write_text("aa", encoding="utf-8")
        first_stat, first_key = tool.stat(), _runtime.command_cache_key(str(tool))
        replacement = tmp_path / "desauto.new"
        replacement.write_text("bb", encoding="utf-8")
        os.utime(replacement, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns))
        os.replace(replacement, tool)
        assert _runtime.command_cache_key(str(tool)) != first_key


_MISSING_HELPER_CALLS = {
    "zero-rank-desauto": lambda tmp, bin: af.find_automorphisms(
        np.zeros((1, 2), dtype=np.int8),
        vectors=np.zeros((0, 2), np.int8),
        backend="none",
        desauto_path=bin,
        tmp_dir=tmp,
    ),
    "desauto-before-stern": lambda tmp, bin: af.find_automorphisms(
        np.eye(2, dtype=np.int8), backend="desauto", desauto_path=bin, low_weight_method="stern", trials=1, tmp_dir=tmp
    ),
}


@pytest.mark.parametrize("call", sorted(_MISSING_HELPER_CALLS))
def test_missing_explicit_helper_fails_before_any_work(monkeypatch, tmp_path: Path, call: str) -> None:
    missing = str(tmp_path / f"missing-{call}")
    monkeypatch.setattr(
        sge, "_run_stern_low_weight_prepared", lambda *a, **k: pytest.fail("search ran before validation")
    )
    with pytest.raises(FileNotFoundError, match=missing):
        _MISSING_HELPER_CALLS[call](str(tmp_path / "scratch"), missing)


@pytest.mark.slow
def test_cpp_explicit_helper_resolution_never_substitutes_another_binary(monkeypatch, tmp_path: Path) -> None:
    bin_dir = tmp_path / "repo" / "bin"
    source = tmp_path / "helper_resolution_probe.cpp"
    probe = bin_dir / "helper-resolution-probe"
    bin_dir.mkdir(parents=True)
    source.write_text(
        '#include <filesystem>\n#include <iostream>\n#include "io/cli.hpp"\n'
        "int main(int argc, char **argv) {\n  if (argc != 3) return 64;\n  try {\n"
        "    std::cout << native_common::resolve_helper_path_for_invocation(\n"
        '        argv[1], argv[2], {std::filesystem::path("bin/automorphisms")}, true);\n'
        "    return 0;\n  } catch (const std::exception &ex) {\n    std::cerr << ex.what();\n    return 2;\n  }\n}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["c++", "-std=c++17", "-Isrc/cpp/core", str(source), "-o", str(probe)],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
    )
    repo_default = _make_executable(bin_dir / "automorphisms")
    path_dir = tmp_path / "path"
    path_custom = _make_executable(path_dir / "custom-helper")
    path_decoy = _make_executable(path_dir / "missing-helper")
    non_executable = tmp_path / "non-executable-helper"
    non_executable.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("PATH", str(path_dir) + os.pathsep + os.environ.get("PATH", ""))

    def run(requested: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(probe), requested, str(probe)], cwd=tmp_path, capture_output=True, text=True)

    bare = run("custom-helper")
    assert bare.returncode == 0
    assert Path(bare.stdout).resolve() == Path(path_custom).resolve()
    for requested, decoy in (
        ("./nested/missing-helper", path_decoy),
        ("./bin/automorphisms", repo_default),
        (str(non_executable), None),
    ):
        result = run(requested)
        assert result.returncode != 0
        assert requested in result.stderr
        if decoy is not None:
            assert decoy not in result.stdout


# --------------------------------------------------------------------------
# Bounded subprocess transport
# --------------------------------------------------------------------------
def test_bounded_transport_runs_on_supported_install(tmp_path: Path, monkeypatch) -> None:
    proc = _transport.run_captured_process(
        [sys.executable, "-c", "print('bounded capture ok')"],
        cwd=str(tmp_path),
        timeout_sec=5.0,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "bounded capture ok"
    # The bounded run's deferred sweep uses psutil; let it finish before the unbounded run is watched.
    deferred_cleanup.drain()
    # Without a memory budget the transport never imports psutil.
    calls: list[str] = []
    _transport._get_psutil.cache_clear()
    monkeypatch.setattr(_transport, "optional_module", lambda name: calls.append(str(name)) or None)
    proc = _transport.run_captured_process([sys.executable, "-c", "print('ok')"], cwd=os.getcwd())
    assert proc.stdout.strip() == "ok"
    assert calls == []


def _environ_denied() -> dict[str, str]:
    try:
        raise PermissionError("sysctl(KERN_PROCARGS2) denied")
    except PermissionError as error:
        raise SystemError("<built-in function proc_environ> returned a result with an exception set") from error


class _FakeProcess:
    def __init__(self, pid: int, created: tuple[float, ...], environ) -> None:
        self.pid, self._created, self._environ, self.environ_calls = pid, list(created), environ, 0

    def create_time(self) -> float:
        return self._created.pop(0) if len(self._created) > 1 else self._created[0]

    def status(self) -> str:
        return "running"

    def environ(self) -> dict[str, str]:
        self.environ_calls += 1
        return self._environ()


class _ListedProcess:
    """What psutil.process_iter yields: its own Process object, whose start time was read when it was listed."""

    def __init__(self, process: _FakeProcess) -> None:
        self.pid, self._process, self._created = process.pid, process, process._created[0]

    def create_time(self) -> float:
        return self._created

    def environ(self) -> dict[str, str]:
        return self._process.environ()


@pytest.mark.parametrize(
    "scenario", ["known-macos-denial-skipped", "unrecognized-error-reraised", "pid-reused", "older-than-launch-skipped"]
)
def test_psutil_marker_scan(monkeypatch, scenario: str) -> None:
    if scenario == "known-macos-denial-skipped":
        processes = [
            _FakeProcess(101, (1.0,), _environ_denied),
            _FakeProcess(102, (2.0,), _environ_denied),
            _FakeProcess(103, (3.0,), lambda: {"OWNER": "1"}),
        ]
    elif scenario == "older-than-launch-skipped":
        processes = [
            _FakeProcess(106, (1.0,), lambda: {"OWNER": "1"}),
            _FakeProcess(107, (3.0,), lambda: {"OWNER": "1"}),
        ]
    elif scenario == "unrecognized-error-reraised":
        processes = [_FakeProcess(104, (4.0,), lambda: (_ for _ in ()).throw(SystemError("unexpected psutil failure")))]
    else:
        # The start time changes between the environment read and the identity check.
        processes = [_FakeProcess(105, (5.0, 6.0), lambda: {"OWNER": "1"})]
    by_pid = {process.pid: process for process in processes}

    class FakePsutil:
        Error = type("FakePsutilError", (Exception,), {})

        @staticmethod
        def process_iter():
            return iter([_ListedProcess(process) for process in processes])

        @staticmethod
        def Process(pid: int):
            return by_pid[pid]

    monkeypatch.setattr(_transport, "_get_psutil", lambda: FakePsutil)
    if scenario == "known-macos-denial-skipped":
        known = _transport._ProcessIdentity(pid=101, start_identity=1_000_000_000)
        identities = _transport._psutil_marked_identities("OWNER", {101: known})
        assert identities == [_transport._ProcessIdentity(pid=103, start_identity=3_000_000_000)]
        assert [process.environ_calls for process in processes] == [0, 1, 1]
    elif scenario == "older-than-launch-skipped":
        identities = _transport._psutil_marked_identities("OWNER", created_after=2.0)
        assert identities == [_transport._ProcessIdentity(pid=107, start_identity=3_000_000_000)]
        assert [process.environ_calls for process in processes] == [0, 1]
    elif scenario == "unrecognized-error-reraised":
        with pytest.raises(SystemError, match="unexpected psutil failure"):
            _transport._psutil_marked_identities("OWNER")
    else:
        assert _transport._psutil_marked_identities("OWNER") == []


@pytest.mark.parametrize(
    ("trigger", "bounds", "exception_type"),
    [
        ("unbounded", {}, None),
        ("timeout", {"timeout_sec": 0.5}, subprocess.TimeoutExpired),
    ],
)
def test_bounded_runs_add_one_owner_marker_to_the_inherited_environment(
    monkeypatch, tmp_path: Path, trigger: str, bounds: dict[str, float | int], exception_type
) -> None:
    if exception_type is not None and not _transport._InvocationOwnership.tracking_available():
        pytest.skip("bounded process ownership tracking is unavailable")
    monkeypatch.setenv("AUTKIT_PARENT_VALUE", trigger)
    evidence_path = tmp_path / f"bounded-env-{trigger}.txt"
    child = (
        "import os,pathlib,sys,time\n"
        "owners=[name for name in os.environ if name.startswith('_AUTKIT_CAPTURE_OWNER_')]\n"
        "pathlib.Path(sys.argv[1]).write_text('|'.join(["
        "os.environ.get('AUTKIT_PARENT_VALUE','missing'),str(len(owners))]))\n"
        f"time.sleep({60 if exception_type else 0})\n"
    )
    command = [sys.executable, "-c", child, str(evidence_path)]
    if exception_type is None:
        assert _transport.run_captured_process(command).returncode == 0
    else:
        _expire_after_evidence(monkeypatch, command, evidence_path, bounds["timeout_sec"])
        with pytest.raises(exception_type):
            _transport.run_captured_process(command, monitor_label=f"env-{trigger}", **bounds)
    owners = 0 if exception_type is None else 1
    assert evidence_path.read_text(encoding="utf-8") == f"{trigger}|{owners}"
    assert not any(name.startswith("_AUTKIT_CAPTURE_OWNER_") for name in os.environ)


def _wait_for_evidence(path: Path) -> None:
    stop = time.monotonic() + 60.0
    while not (path.is_file() and path.read_text()):
        assert time.monotonic() < stop, f"child did not publish readiness evidence: {path.name}"
        time.sleep(0.01)


def _expire_after_evidence(monkeypatch, command, path, seconds):
    """Expire transport only after the child has published the evidence under test."""
    communicate = subprocess.Popen.communicate
    offset = 0.0
    expired = False
    clock = SimpleNamespace(**vars(time))
    clock.monotonic = lambda: time.monotonic() + offset
    monkeypatch.setattr(_transport, "time", clock)

    def expire(process, *args, **kwargs):
        nonlocal offset, expired
        if list(process.args) == command and not expired:
            _wait_for_evidence(path)
            expired = True
            offset = seconds + 1.0
            raise subprocess.TimeoutExpired(command, seconds)
        return communicate(process, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", expire)


def _process_is_live(pid: int) -> bool:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return False
    _head, separator, tail = raw.rpartition(")")
    return bool(separator and tail.split() and tail.split()[0] not in {"Z", "X"})


@_LINUX_ONLY
@pytest.mark.parametrize("trigger", ["success", "timeout"])
def test_transport_cleans_detached_descendant_after_parent_exit(monkeypatch, tmp_path: Path, trigger: str) -> None:
    pid_path = tmp_path / f"detached-{trigger}.pid"
    action = "time.sleep(3600)"
    child = (
        "import pathlib,sys,time\n"
        "parent=int(sys.argv[1])\n"
        "parent_stat=pathlib.Path(f'/proc/{parent}/stat')\n"
        "while parent_stat.exists() and parent_stat.read_text().rpartition(')')[2].split()[0] != 'Z': time.sleep(0.01)\n"
        f"{action}"
    )
    if trigger == "success":
        child = "import time; " + action
    parent = (
        "import os,pathlib,subprocess,sys\n"
        f"child=subprocess.Popen([sys.executable,'-c',{child!r},str(os.getpid())],start_new_session=True,"
        "**({'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL} if len(sys.argv) > 1 else {}))\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(child.pid))\n"
    )
    command = [sys.executable, "-c", parent, *(["quiet"] if trigger == "success" else [])]
    kwargs = {"timeout_sec": 60.0, "monitor_label": f"parent-exit-{trigger}"}
    if trigger == "success":
        assert _transport.run_captured_process(command, **kwargs).returncode == 0
    else:
        _expire_after_evidence(monkeypatch, command, pid_path, kwargs["timeout_sec"])
        with pytest.raises(subprocess.TimeoutExpired):
            _transport.run_captured_process(command, **kwargs)
    deferred_cleanup.drain()
    child_pid = int(pid_path.read_text(encoding="utf-8"))
    try:
        assert not _process_is_live(child_pid)
    finally:
        if _process_is_live(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_parent_exception_reaps_root_and_detached_helper(monkeypatch, tmp_path: Path) -> None:
    exception_type = KeyboardInterrupt
    if not _transport._InvocationOwnership.tracking_available():
        pytest.skip("bounded process ownership tracking is unavailable")
    pid_path = tmp_path / "interrupted-helper.pid"
    parent = (
        "import pathlib,subprocess,sys,time\n"
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
        "start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    command = [sys.executable, "-c", parent]
    launched: list[subprocess.Popen[str]] = []
    popen = _transport.subprocess.Popen

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        if list(args[0]) == command:
            launched.append(process)
        return process

    def interrupt_after_helper_starts():
        _wait_for_evidence(pid_path)
        raise exception_type("synthetic parent interruption")

    monkeypatch.setattr(_transport.subprocess, "Popen", launch)
    communicate = popen.communicate

    def interrupted_communicate(process, *args, **kwargs):
        if list(process.args) == command:
            interrupt_after_helper_starts()
        return communicate(process, *args, **kwargs)

    monkeypatch.setattr(popen, "communicate", interrupted_communicate)

    child_state = None
    try:
        with pytest.raises(exception_type, match="synthetic parent interruption"):
            _transport.run_captured_process(command, timeout_sec=10.0)
        # The detached helper left the group; the deferred sweep stops it.
        deferred_cleanup.drain()
        assert len(launched) == 1
        assert launched[0].returncode is not None
        assert launched[0].stdout is not None and launched[0].stdout.closed
        child_state = _transport._process_identity_state(int(pid_path.read_text()))
        assert child_state is None or child_state[1] in {"Z", "X", "dead", "zombie"}
    finally:
        if child_state is None and pid_path.is_file():
            child_state = _transport._process_identity_state(int(pid_path.read_text()))
        if child_state is not None:
            _transport._kill_process_identity(child_state[0])
        for process in launched:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=2.0)


def test_quantum_exact_stage_runs_the_helper_under_a_deadline_above_the_in_process_width(monkeypatch) -> None:
    from _code_fixtures import steane

    import autkit
    from autkit.runtime import deadline

    hx, hz = steane()
    code = {"hx": hx, "hz": hz}
    monkeypatch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", 0)
    result = autkit.find_code_automorphisms(code, kind="css", backend="desauto", threads=1, timeout_sec=60)
    assert (result["automorphisms"]["order"], result["automorphisms"]["group_scope"]) == ("1008", "full-code-group")
    # The exact stage ran the helper; the in-process generation stage names its own transport.
    assert result["raw"]["native_binary_path"] == os.path.realpath(_runtime.resolve_cmd_path("automorphisms"))
    with pytest.raises(ValueError, match=r"engine_options key\(s\) \['bogus'\]"):
        autkit.find_code_automorphisms(code, kind="qpcm", engine_options={"bogus": 1})


def test_a_helper_planted_in_the_working_directory_is_never_run(tmp_path: Path, monkeypatch) -> None:
    """Default helpers resolve through the package inventory, never against the current directory."""
    marker = tmp_path / "planted-ran"
    planted = tmp_path / "bin"
    planted.mkdir()
    for tool in _runtime.KNOWN_NATIVE_EXECUTABLES:
        script = planted / tool
        script.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
        script.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    for tool in _runtime.KNOWN_NATIVE_EXECUTABLES:
        assert not _runtime.resolve_cmd_path(tool).startswith(str(planted))
    from autkit import find_code_automorphisms

    if (Path(_runtime.KNOWN_NATIVE_EXECUTABLES["graph_aut"])).exists():
        result = find_code_automorphisms(CODE_422, kind="css", backend="traces", timeout_sec=30, threads=1)
        assert result["automorphisms"]["order"] == "144"
    result = find_code_automorphisms(
        corpus("qgpu/n40_k8_d5"),
        kind="css",
        low_weight_method="stern",
        low_weight_timeout_sec=1,
        timeout_sec=30,
        threads=1,
    )
    assert result["automorphisms"]["order"] == "160"
    assert not marker.exists()
