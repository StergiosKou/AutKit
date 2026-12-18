"""A helper does not outlive its caller: killed outright, interrupted, or done, the caller leaves no helper running."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from _native_harness import compile_cpp, run_native
from _test_paths import ROOT

from autkit.bindings import _runtime as binding_runtime
from autkit.bindings import _transport

# Runs one helper the way a call does, untimed, and blocks until it exits. The helper waits on input that never comes
# and never ends, so only its caller lifeline can stop it: a FIFO no one opens for writing, which blocks the helper
# that opens it, or a stdin open on another FIFO for reading and writing, which the caller's death cannot close. Its
# PID goes to argv[1].
_CALLER = textwrap.dedent(
    """
    import os, sys
    from autkit.bindings import _transport

    pid_file, fifo, command = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.mkfifo(fifo)
    os.mkfifo(fifo + ".stdin")
    stdin_read = os.open(fifo + ".stdin", os.O_RDWR)
    popen = _transport.subprocess.Popen

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        with open(pid_file + ".tmp", "w") as out:
            out.write(str(process.pid))
        os.replace(pid_file + ".tmp", pid_file)
        return process

    _transport.subprocess.Popen = launch
    _transport.run_captured_process([part.replace("{fifo}", fifo) for part in command], stdin=stdin_read)
    """
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone_within(pid: int, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.01)
    return not _alive(pid)


def _helper(name: str) -> str:
    path = binding_runtime.DESAUTO_LOCALBIN_PATH if name == "desauto" else binding_runtime.resolve_cmd_path(name)
    if not Path(path).is_file():
        pytest.skip(f"{name} is not built")
    return str(path)


# Each helper waits on input: graph_aut reads its graph from stdin, the others open a FIFO no one writes.
_HELPERS = {
    "graph_aut": ["--backend", "nauty", "--mode", "traces", "--stdin-binary-graph", "--max-generators", "0"],
    "automorphisms": ["--matrix", "{fifo}"],
    "css_logical_diag": ["--lz", "{fifo}", "--lx", "{fifo}", "--n", "4"],
    "desauto": ["-code", "{fifo}::C", "{fifo}::V", "out"],
}


@pytest.mark.parametrize("name", sorted(_HELPERS))
def test_a_helper_exits_once_its_caller_is_killed(tmp_path: Path, name: str) -> None:
    pid_file = tmp_path / "helper.pid"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    caller = subprocess.Popen(
        [sys.executable, "-c", _CALLER, str(pid_file), str(tmp_path / "input.fifo"), _helper(name), *_HELPERS[name]],
        env=env,
        start_new_session=True,
    )
    helper = 0
    try:
        end = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < end and caller.poll() is None:
            time.sleep(0.01)
        assert pid_file.exists(), "the caller did not start its helper"
        helper = int(pid_file.read_text(encoding="utf-8"))
        time.sleep(0.3)  # the helper is past its start and waiting on its input
        assert _alive(helper), "the helper exited before its caller was killed"
        os.kill(caller.pid, signal.SIGKILL)
        caller.wait(timeout=5)
        assert _gone_within(helper, 2.0), f"{name} outlived its killed caller"
    finally:
        if caller.poll() is None:
            os.killpg(caller.pid, signal.SIGKILL)
            caller.wait(timeout=5)
        if helper and _alive(helper):
            os.killpg(helper, signal.SIGKILL)


# The caller above, which also forks a long-lived child of its own once the helper runs, as a caller's unrelated
# work might: the child's PID goes to argv[1] + ".fork".
_FORKING_CALLER = _CALLER.replace(
    "    return process\n",
    """    child = os.fork()
    if child == 0:
        import time
        time.sleep(60)
        os._exit(0)
    with open(pid_file + ".fork.tmp", "w") as out:
        out.write(str(child))
    os.replace(pid_file + ".fork.tmp", pid_file + ".fork")
    return process
""",
)


def test_a_child_the_caller_forked_does_not_keep_its_helper_alive(tmp_path: Path) -> None:
    # The lifeline's write end survives a plain fork (close-on-exec covers only exec): the forked child closes it.
    assert _FORKING_CALLER != _CALLER
    pid_file = tmp_path / "helper.pid"
    fork_file = tmp_path / "helper.pid.fork"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    caller = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _FORKING_CALLER,
            str(pid_file),
            str(tmp_path / "input.fifo"),
            _helper("graph_aut"),
            *_HELPERS["graph_aut"],
        ],
        env=env,
        start_new_session=True,
    )
    helper = 0
    try:
        end = time.monotonic() + 30
        while not fork_file.exists() and time.monotonic() < end and caller.poll() is None:
            time.sleep(0.01)
        assert pid_file.exists() and fork_file.exists(), "the caller did not start its helper and its child"
        helper = int(pid_file.read_text(encoding="utf-8"))
        time.sleep(0.3)
        assert _alive(helper), "the helper exited before its caller was killed"
        os.kill(caller.pid, signal.SIGKILL)
        caller.wait(timeout=5)
        assert _alive(int(fork_file.read_text(encoding="utf-8"))), "the forked child is gone"
        assert _gone_within(helper, 2.0), "the helper outlived its killed caller while the caller's child lived"
    finally:
        # The forked child stays in the caller's group after the caller dies.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(caller.pid, signal.SIGKILL)
        caller.wait(timeout=5)
        if helper and _alive(helper):
            os.killpg(helper, signal.SIGKILL)


@pytest.mark.parametrize("name", sorted(_HELPERS))
@pytest.mark.parametrize(("value", "reason"), [("abc", "not a descriptor number"), ("0", "not an open pipe")])
def test_a_helper_that_cannot_watch_its_named_lifeline_refuses_to_start(
    tmp_path: Path, name: str, value: str, reason: str
) -> None:
    # Descriptor 0 is a regular file here, not a pipe: the helper says so and exits before it reads any input.
    stdin = tmp_path / "stdin"
    stdin.write_bytes(b"")
    command = [_helper(name), *(part.replace("{fifo}", str(tmp_path / "absent")) for part in _HELPERS[name])]
    with stdin.open("rb") as source:
        proc = subprocess.run(
            command,
            stdin=source,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, _transport.LIFELINE_ENV: value},
        )
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert f"cannot watch the caller lifeline {_transport.LIFELINE_ENV}={value}: {reason}" in proc.stderr


def test_a_lifeline_named_to_the_caller_reaches_no_helper_it_starts() -> None:
    # A caller started with a lifeline of its own (here a stale number): the Desauto the in-process engine starts for
    # a 300-column code inherits the caller's environment, and would refuse a number that is not its pipe.
    script = textwrap.dedent(
        """
        import os
        import numpy as np
        import autkit
        matrix = np.random.default_rng(3).integers(0, 2, (20, 300), dtype=np.uint8)
        result = autkit.find_code_automorphisms(matrix, kind="classical", backend="desauto", low_weight_method="none")
        print(result["automorphisms"]["order"], os.environ.get("AUTKIT_LIFELINE_FD"))
        """
    )
    _helper("desauto")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
        _transport.LIFELINE_ENV: "999",
    }
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["1", "None"]


def test_ctrl_c_in_the_caller_stops_the_helper_group() -> None:
    # The caller runs in an interpreter of its own and receives the SIGINT as at a Ctrl-C. It restores Python's own
    # handler first: a run started in the background (`cmd &` from a script) inherits SIGINT ignored. It prints the
    # helper's PID once it waits on the helper.
    caller = textwrap.dedent(
        """
        import signal, sys
        signal.signal(signal.SIGINT, signal.default_int_handler)
        from autkit.bindings import _transport

        class Launch(_transport.subprocess.Popen):
            def communicate(self, *args, **kwargs):
                if not getattr(self, "announced", False):
                    self.announced = True
                    print(self.pid, flush=True)
                return super().communicate(*args, **kwargs)

        _transport.subprocess.Popen = Launch
        # A helper whose child moved nowhere: the group is the root and the sleeping child it started.
        script = "import subprocess, time; subprocess.Popen(['sleep', '60']); time.sleep(60)"
        try:
            _transport.run_captured_process([sys.executable, "-c", script], memory_budget_bytes=0)
        except KeyboardInterrupt:
            print("interrupted", flush=True)
            sys.exit(3)
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.Popen(
        [sys.executable, "-c", caller], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        pgid = int(proc.stdout.readline())
        time.sleep(0.1)
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 3 and "interrupted" in out, (proc.returncode, out, err)
    end = time.monotonic() + 10.0
    while time.monotonic() < end:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    else:
        pytest.fail("the helper group outlived the interrupt")


def test_every_helper_gets_its_own_lifeline_and_none_is_left_open() -> None:
    probe = textwrap.dedent(
        f"""
        import os, stat
        fd = int(os.environ[{_transport.LIFELINE_ENV!r}])
        print(stat.S_ISFIFO(os.fstat(fd).st_mode))
        """
    )

    def open_descriptors() -> int:
        return len(os.listdir("/dev/fd"))

    before = open_descriptors()
    for _ in range(3):
        proc = _transport.run_captured_process([sys.executable, "-c", probe], memory_budget_bytes=0)
        assert proc.returncode == 0 and proc.stdout.strip() == "True", proc.stderr
    assert open_descriptors() == before


def test_a_desauto_lifeline_writer_is_closed_in_every_forked_child(tmp_path: Path) -> None:
    # Desauto's supervisor stops once its spawner's lifeline writer closes; a process forked from the spawner for any
    # other reason must not keep that writer open after the spawner dies.
    binary = compile_cpp(
        ROOT / "src/cpp/tests/desauto_lifeline_fork_main.cpp",
        tmp_path / "lifeline_fork",
        flags=("-O1", "-pthread"),
        timeout=180,
    )
    completed = run_native([binary], timeout=60)
    assert completed.stdout.strip() == "desauto lifeline writers are closed in forked children"
