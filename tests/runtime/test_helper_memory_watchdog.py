"""Every helper runs under the call's memory budget: the shared runner stops a helper whose footprint passes it."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import repo_code
from _native_harness import desauto_available

import autkit
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.automorphism import native_runtime
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.bindings import _transport
from autkit.runtime import footprint
from autkit.runtime.footprint import (
    HelperFootprint,
    footprint_available,
    group_footprint_bytes,
    helper_footprint,
    started_processes,
)

pytestmark = pytest.mark.skipif(not footprint_available(), reason="this platform reports no process footprint")

# Allocates 50 MB every 50 ms, 1.5 GB at most, then waits: well past the budgets below, and bounded if a stop failed.
_ALLOCATOR = textwrap.dedent(
    """
    import time
    blocks = []
    for _ in range(30):
        blocks.append(bytearray(50 << 20))
        time.sleep(0.05)
    time.sleep(60)
    """
)
H74 = np.array([[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 0, 1]], dtype=np.int8)


def _group_is_gone(pgid: int, within: float = 2.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        if not group_footprint_bytes(pgid):
            return True
        time.sleep(0.02)
    return False


def _launched(monkeypatch) -> list[subprocess.Popen[str]]:
    launched: list[subprocess.Popen[str]] = []
    popen = _transport.subprocess.Popen

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr(_transport.subprocess, "Popen", launch)
    return launched


def test_the_runner_stops_a_helper_at_its_memory_budget(monkeypatch) -> None:
    launched = _launched(monkeypatch)
    budget = 200 << 20
    with pytest.raises(_transport.HelperMemoryLimitError, match="allocator was stopped at its footprint") as caught:
        _transport.run_captured_process(
            [sys.executable, "-c", _ALLOCATOR], monitor_label="allocator", memory_budget_bytes=budget
        )
    assert caught.value.budget_bytes == budget
    assert budget < caught.value.used_bytes < budget + (200 << 20)
    assert "above the call's memory budget of 200 MB" in str(caught.value)
    assert _group_is_gone(launched[0].pid)


# The root and a child that moved to a process group of its own (as the native engine's Desauto supervisor does) each
# reach 150 MB in 5 MB steps and wait: neither group alone passes 200 MB, the two together do. The child's PID goes to
# the file named first.
_TWO_GROUPS = textwrap.dedent(
    """
    import os, sys, time
    pid = os.fork()
    if pid == 0:
        os.setpgid(0, 0)
        with open(sys.argv[1], "w") as out:
            out.write(str(os.getpid()))
    blocks = []
    for _ in range(30):
        blocks.append(bytearray(b"\\x01" * (5 << 20)))
        time.sleep(0.01)
    time.sleep(60)
    """
)


def _pid_is_gone(pid: int, within: float = 2.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.02)
    return False


def test_a_helper_and_the_process_groups_it_starts_share_one_budget(monkeypatch, tmp_path: Path) -> None:
    launched = _launched(monkeypatch)
    child_pid_file = tmp_path / "child.pid"
    budget = 200 << 20
    started = time.monotonic()
    with pytest.raises(_transport.HelperMemoryLimitError, match="and the process groups it started") as caught:
        # No timer: the stop alone ends the helper, and nothing but the watchdog stops the child's group.
        _transport.run_captured_process(
            [sys.executable, "-c", _TWO_GROUPS, str(child_pid_file)],
            monitor_label="two-group helper",
            memory_budget_bytes=budget,
        )
    assert time.monotonic() - started < 30
    assert caught.value.used_bytes > budget
    assert "above the call's memory budget of 200 MB" in str(caught.value)
    assert _group_is_gone(launched[0].pid)
    assert _pid_is_gone(int(child_pid_file.read_text(encoding="utf-8")))


def test_the_helper_footprint_counts_the_groups_a_helper_starts(tmp_path: Path) -> None:
    # The reading itself: a child in a group of its own counts under its parent's group, apart from the group's own.
    ready = tmp_path / "child.pid"
    script = textwrap.dedent(
        """
        import os, sys, time
        # The group's own memory: enough that the kernel's approximate counters show it on a machine with many CPUs.
        held = bytearray(b"\\x01" * (16 << 20))
        pid = os.fork()
        if pid == 0:
            os.setpgid(0, 0)
            block = bytearray(b"\\x01" * (40 << 20))
            with open(sys.argv[1], "w") as out:
                out.write(str(os.getpid()))
        time.sleep(30)
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", script, str(ready)], start_new_session=True)
    child = 0
    try:
        end = time.monotonic() + 10
        while not (ready.exists() and ready.read_text(encoding="utf-8")) and time.monotonic() < end:
            time.sleep(0.02)
        child = int(ready.read_text(encoding="utf-8"))
        reading = helper_footprint(proc.pid)
        assert reading is not None
        identity = _transport._process_identity_state(child)
        assert identity is not None
        assert started_processes(proc.pid, _transport._process_lineage) == (identity[0],)
        assert reading.started_bytes >= 40 << 20
        assert reading.group_bytes > 0
        assert group_footprint_bytes(proc.pid) == pytest.approx(reading.group_bytes, rel=0.5)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        if child:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)
        proc.wait(timeout=5)


# About 1 GB/s in 1 MB steps, 600 MB at most, then waits.
_FAST_ALLOCATOR = textwrap.dedent(
    """
    import time
    blocks = []
    for _ in range(600):
        blocks.append(bytearray(b"\\x01" * (1 << 20)))
        time.sleep(0.001)
    time.sleep(60)
    """
)


def test_the_watchdog_reads_sooner_near_the_limit_and_names_the_floor() -> None:
    budget = 8 << 20
    limit = _transport.HELPER_MEMORY_FLOOR_BYTES
    with pytest.raises(_transport.HelperMemoryLimitError) as caught:
        _transport.run_captured_process(
            [sys.executable, "-c", _FAST_ALLOCATOR], monitor_label="allocator", memory_budget_bytes=budget
        )
    assert caught.value.budget_bytes == budget
    assert caught.value.limit_bytes == limit
    assert caught.value.used_bytes > limit
    assert "above the helper limit of 64 MB (the call's memory budget of 8 MB, raised to the 64 MB floor" in str(
        caught.value
    )


@pytest.mark.parametrize("headroom, at_least, at_most", [(1 << 20, 30, None), (400 << 20, 2, 12)])
def test_the_watchdog_reads_often_near_the_limit_and_rarely_far_from_it(monkeypatch, headroom, at_least, at_most):
    # A helper that sleeps 0.5 s, read as holding `headroom` below its 200 MB limit and not growing: just below the
    # limit it is read every _WATCHDOG_MIN_POLL_SEC (a fixed 0.1 s let it grow 0.1 s unread), far below it about
    # every _WATCHDOG_POLL_SEC.
    limit = 200 << 20 if headroom < (200 << 20) else 1 << 30
    readings: list[int] = []

    def reading(pgid: int) -> HelperFootprint:
        readings.append(pgid)
        return HelperFootprint(limit - headroom, 0)

    monkeypatch.setattr(_transport, "helper_footprint", reading)
    _transport.run_captured_process([sys.executable, "-c", "import time; time.sleep(0.5)"], memory_budget_bytes=limit)
    assert len(readings) >= at_least
    if at_most is not None:
        assert len(readings) <= at_most


def test_the_watchdog_waits_less_as_the_headroom_shrinks() -> None:
    limit = 1 << 30
    far = _transport._watchdog_wait_sec(0, limit, 0.0)
    near = _transport._watchdog_wait_sec(limit - (8 << 20), limit, 0.0)
    fast = _transport._watchdog_wait_sec(limit // 2, limit, float(64 << 30))
    assert far == _transport._WATCHDOG_POLL_SEC
    assert near == pytest.approx(_transport._WATCHDOG_MIN_POLL_SEC)
    assert _transport._WATCHDOG_MIN_POLL_SEC <= fast < far
    assert _transport._watchdog_wait_sec(limit + 1, limit, 0.0) == _transport._WATCHDOG_MIN_POLL_SEC


def test_a_zero_budget_turns_the_watchdog_off() -> None:
    proc = _transport.run_captured_process(
        [sys.executable, "-c", "print(len(bytearray(300 << 20)))"], memory_budget_bytes=0
    )
    assert proc.stdout.strip() == str(300 << 20)


@pytest.mark.skipif(not desauto_available(), reason="requires Desauto")
def test_a_desauto_helper_past_the_budget_is_stopped(monkeypatch, tmp_path: Path) -> None:
    # A Desauto that allocates for a search and is the real one otherwise (its smoke check).
    real, _note = native_runtime.resolve_working_desauto_path(None, tmp_dir=str(tmp_path))
    allocator = tmp_path / "allocate.py"
    allocator.write_text(_ALLOCATOR, encoding="utf-8")
    script = tmp_path / "desauto"
    script.write_text(
        f'#!/bin/sh\ncase "$PWD" in *autkit_automorphisms_*) exec "{sys.executable}" "{allocator}" ;; esac\n'
        f'exec "{real}" "$@"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    launched = _launched(monkeypatch)
    started = time.monotonic()
    with pytest.raises(MemoryError, match="above the call's memory budget of 300 MB"):
        find_automorphisms(
            H74,
            low_weight_method="none",
            backend="desauto",
            timeout_sec=30,
            desauto_path=str(script),
            tmp_dir=str(tmp_path / "scratch"),
            memory_budget_mb=300,
            threads=1,
        )
    assert time.monotonic() - started < 15
    assert all(_group_is_gone(process.pid) for process in launched)


def test_small_graphs_are_searched_in_process(monkeypatch) -> None:
    def no_helper(*_args, **_kwargs):
        raise AssertionError("a small graph launched the graph_aut helper")

    monkeypatch.setattr(_transport, "run_captured_process", no_helper)
    # No timer: where a graph is searched depends on its size alone.
    result = autkit.find_code_automorphisms(H74, kind="classical", backend="traces", threads=1)
    assert result["status"] == "ok"
    assert result["raw"]["n_vertices"] <= gab.IN_PROCESS_EXACT_MAX_DEGREE


def test_a_graph_whose_input_exceeds_the_budget_is_refused_before_the_helper(monkeypatch) -> None:
    def no_helper(*_args, **_kwargs):
        raise AssertionError("the helper started for a graph past the budget")

    monkeypatch.setattr(_transport, "run_captured_process", no_helper)
    monkeypatch.setattr(_transport, "_call_memory_budget_bytes", lambda: 1 << 10)
    monkeypatch.setattr(_transport, "HELPER_MEMORY_FLOOR_BYTES", 0)
    edges = [(i, i + 1) for i in range(299)]
    with pytest.raises(MemoryError, match="the graph search on 300 vertices and 299 edges needs its input alone"):
        gab.run_nauty_automorphism(300, edges, [0] * 300, capture_generators=False)


@pytest.mark.slow
def test_the_large_support_graph_stops_at_its_memory_budget(monkeypatch) -> None:
    # The [48,24] code's two lightest classes as rows: a 552439-vertex graph whose Traces search grows by about
    # 27 MB/s with no end in sight. A 500 MB budget stops it, with no timer, and no helper is left.
    matrix = repo_code("codetables_gf2/n48k24")["g"]
    _payload, rows = autkit.find_low_weight_codewords(
        matrix, low_weight_method="bz", low_weight_class_count=2, threads=2
    )
    launched = _launched(monkeypatch)
    with pytest.raises(
        MemoryError, match=r"the graph search on 552439 vertices .* above the call's memory budget of 500 MB"
    ):
        autkit.find_code_automorphisms(
            matrix,
            kind="classical",
            backend="traces",
            vectors=rows,
            threads=2,
            engine_options={"memory_budget_mb": 500},
        )
    assert launched and all(_group_is_gone(process.pid) for process in launched)


def _fake_proc(monkeypatch, tmp_path: Path, processes: dict[int, tuple[int, int, int]]) -> None:
    # A fake /proc: each process's (parent, group, RSS in KiB) in its stat and status, and 1 KiB of swap.
    for pid, (parent, group, kib) in processes.items():
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} (a b) S {parent} {group} 0", encoding="utf-8")
        (tmp_path / str(pid) / "status").write_text(f"Name: x\nVmRSS: {kib} kB\nVmSwap: 1 kB\n", encoding="utf-8")
    real_path = footprint.Path
    monkeypatch.setattr(footprint, "Path", lambda *parts: real_path(tmp_path, *parts[1:]))
    monkeypatch.setattr(footprint.os, "listdir", lambda _root: [*map(str, processes), "self"])
    monkeypatch.setattr(footprint.sys, "platform", "linux")


# Helper group 100 holds 100 and 101; 101 started 200, which moved to group 200 and started 201; 300 is another
# group's, unrelated.
_TREE = {100: (1, 100, 10), 101: (100, 100, 20), 200: (101, 200, 40), 201: (200, 200, 80), 300: (1, 300, 160)}


def test_the_linux_reading_counts_a_helpers_descendants_in_other_groups(monkeypatch, tmp_path: Path) -> None:
    _fake_proc(monkeypatch, tmp_path, _TREE)
    reading = helper_footprint(100)
    assert reading is not None
    assert reading.group_bytes == (10 + 1 + 20 + 1) * 1024
    assert reading.started_bytes == (40 + 1 + 80 + 1) * 1024
    assert group_footprint_bytes(100) == reading.group_bytes
    # Every process read unchanged: identities (PID, start) as the lineage reads them, with their parents.
    lineage = {pid: ((pid, 1), parent) for pid, (parent, _group, _kib) in _TREE.items()}
    assert sorted(started_processes(100, lineage.get)) == [(200, 1), (201, 1)]


def test_the_linux_reading_charges_an_unexecd_fork_its_private_pages(monkeypatch, tmp_path: Path) -> None:
    # Helper 100 forked supervisor 200 into group 200 without exec (same executable), which started Desauto 201.
    # The supervisor's resident pages are mostly the helper's, shared copy-on-write: it is charged its 12 KiB of
    # private and swapped pages and Desauto its resident pages; without smaps_rollup, its resident pages.
    tree = {100: (1, 100, 500), 200: (100, 200, 500), 201: (200, 200, 80)}
    _fake_proc(monkeypatch, tmp_path, tree)
    for pid, exe in {100: "helper", 200: "helper", 201: "desauto"}.items():
        (tmp_path / str(pid) / "exe").symlink_to(f"/opt/{exe}")
    (tmp_path / "200" / "smaps_rollup").write_text(
        "Rss: 500 kB\nShared_Dirty: 490 kB\nPrivate_Clean: 2 kB\nPrivate_Dirty: 8 kB\nSwap: 2 kB\n", encoding="utf-8"
    )
    reading = helper_footprint(100)
    assert reading is not None
    assert reading.group_bytes == (500 + 1) * 1024
    assert reading.started_bytes == (12 + 80 + 1) * 1024
    (tmp_path / "200" / "smaps_rollup").unlink()
    unreadable = helper_footprint(100)
    assert unreadable is not None and unreadable.started_bytes == (500 + 1 + 80 + 1) * 1024


@pytest.mark.parametrize(
    "reuse",
    ["child-reused-before-its-read", "parent-reused-after-the-child-read", "child-gone"],
)
def test_a_reused_pid_is_never_named_for_stopping(monkeypatch, tmp_path: Path, reuse: str) -> None:
    # The table lists 200 under 101, but by the time the identity is read the PID is another process's: an unrelated
    # one under PID 1, or 101 itself was replaced after 200 was read. Neither 200 nor what descends from it is named.
    _fake_proc(monkeypatch, tmp_path, _TREE)
    reads: dict[int, int] = {}

    def lineage(pid: int) -> tuple[tuple[int, int], int] | None:
        reads[pid] = reads.get(pid, 0) + 1
        parent = _TREE[pid][0]
        if reuse == "child-reused-before-its-read" and pid == 200:
            return (200, 2), 1
        if reuse == "child-gone" and pid == 200:
            return None
        if reuse == "parent-reused-after-the-child-read" and pid == 101 and reads[pid] > 1:
            return (101, 2), 100
        return (pid, 1), parent

    assert started_processes(100, lineage) == ()


def test_the_watchdog_signals_the_identity_its_walk_read(monkeypatch) -> None:
    # A helper over its limit started process 4242 in a group of its own. Between the walk and the signal 4242 exits
    # and its PID is reused (start 2): the watchdog signals by the identity the walk read (start 1), which the
    # identity check before the signal finds gone, so nothing is signalled.
    walked = _transport._ProcessIdentity(pid=4242, start_identity=1)
    reused = _transport._ProcessIdentity(pid=4242, start_identity=2)
    signalled: list[int] = []
    real_identity_state = _transport._process_identity_state

    def identity_state(pid: int):
        return (reused, "S") if pid == 4242 else real_identity_state(pid)

    monkeypatch.setattr(_transport, "helper_footprint", lambda _pgid: HelperFootprint(1 << 40, 1 << 30))
    monkeypatch.setattr(_transport, "started_processes", lambda _pgid, _lineage: (walked,))
    monkeypatch.setattr(_transport, "_process_identity_state", identity_state)
    monkeypatch.setattr(_transport, "_open_pidfd", lambda _identity: None)
    monkeypatch.setattr(_transport.os, "kill", lambda pid, sig: signalled.append(pid))
    with pytest.raises(_transport.HelperMemoryLimitError):
        _transport.run_captured_process(
            [sys.executable, "-c", "import time; time.sleep(30)"], memory_budget_bytes=64 << 20
        )
    assert 4242 not in signalled
