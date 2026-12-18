"""A helper stopped at its deadline is stopped in one bounded step, and its cleanup runs after the call."""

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

from autkit.bindings import _transport
from autkit.runtime import deferred_cleanup, runtime_paths
from autkit.runtime.footprint import footprint_available, group_footprint_bytes


def _group_is_gone(pgid: int, within: float = 5.0) -> bool:
    # Gone, or left with killed members their new parent has not reaped yet (no footprint): nothing runs.
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        if footprint_available() and not group_footprint_bytes(pgid):
            return True
        time.sleep(0.01)
    return False


def test_a_helper_killed_at_the_deadline_leaves_no_live_process_in_its_group(monkeypatch, tmp_path: Path) -> None:
    if not _transport._InvocationOwnership.tracking_available():
        pytest.skip("bounded process ownership tracking is unavailable")
    # The root starts two grandchildren in its own group, then all three sleep past the deadline.
    pid_path = tmp_path / "grandchildren"
    root = textwrap.dedent(
        f"""
        import pathlib, subprocess, sys, time
        kids = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(2)]
        pathlib.Path({str(pid_path)!r}).write_text(" ".join(str(kid.pid) for kid in kids))
        time.sleep(60)
        """
    )
    launched: list[subprocess.Popen[str]] = []
    popen = _transport.subprocess.Popen

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr(_transport.subprocess, "Popen", launch)
    # The stop path reads no process table: the marker sweep is deferred, not run. A sweep an earlier bounded run in
    # this process queued runs on the cleanup worker and would scan inside the patches below: run them all first.
    deferred_cleanup.drain()
    scans: list[str] = []
    monkeypatch.setattr(_transport, "_procfs_marked_identities", lambda marker: scans.append("procfs") or [])
    monkeypatch.setattr(_transport, "_psutil_marked_identities", lambda *a, **k: scans.append("psutil") or [])
    deferred: list[object] = []
    monkeypatch.setattr(deferred_cleanup, "defer", lambda task, **kwargs: deferred.append(task))
    deadline_sec = 1.0
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        _transport.run_captured_process([sys.executable, "-c", root], timeout_sec=deadline_sec)
    stopped = time.monotonic() - started
    pgid = launched[0].pid
    gone = _group_is_gone(pgid)
    try:
        assert pid_path.is_file()
        assert scans == []
        assert len(deferred) == 1  # the sweep, for a descendant that left the group
        assert stopped < deadline_sec + 0.5
        assert gone
    finally:
        if not gone:
            # A live member keeps the group id from being reused, so this reaches only what the test started.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)


def test_the_scratch_dir_is_gone_after_the_cleanup_drains(tmp_path: Path) -> None:
    with runtime_paths.private_scratch(tmp_path, "autkit_test_") as scratch:
        (Path(scratch) / "sidecar").write_text("x")
    deferred_cleanup.drain()
    assert not Path(scratch).exists()
    assert os.listdir(tmp_path) == []


def test_process_exit_drains_the_cleanup(tmp_path: Path) -> None:
    # The child queues its scratch removal and a task that waits for timed calls to end, then exits inside a timed
    # call: only the exit drain can run them.
    marker = tmp_path / "ran"
    script = textwrap.dedent(
        f"""
        import pathlib
        from autkit.runtime import deferred_cleanup, runtime_paths
        deferred_cleanup.call_started()
        with runtime_paths.private_scratch({str(tmp_path)!r}, "autkit_exit_") as scratch:
            pathlib.Path(scratch, "sidecar").write_text("x")
        deferred_cleanup.defer(lambda: pathlib.Path({str(marker)!r}).write_text("ok"), after_calls=True)
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(runtime_paths.__file__).parents[2])])}
    subprocess.run([sys.executable, "-c", script], check=True, env=env, timeout=60)
    assert marker.read_text() == "ok"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["ran"]
