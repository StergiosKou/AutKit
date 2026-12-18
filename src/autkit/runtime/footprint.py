"""The physical memory footprint of a helper's process group, for the helper runner's memory watchdog.

A helper's footprint is that of its process group together with every process descending from the group's members,
whatever group those moved to: the native engine runs Desauto under a supervisor in a process group of its own, and
both count against the one budget the watchdog enforces.

On macOS the footprint is `ri_phys_footprint` from `proc_pid_rusage`, what the
system charges a process: resident pages plus its compressed and swapped ones,
which resident-set size omits under memory pressure. On
Linux it is each member's resident plus swapped pages from `/proc`. Pages a
fork still shares copy-on-write with its parent are charged only to the
parent, matching macOS: on Linux a started process that still runs its parent's
executable (a fork that has not exec'd, such as Desauto's supervisor) is
charged its private and swapped pages from `smaps_rollup`, or its resident and
swapped pages where that file cannot be read. The native Desauto watchdog
charges the same pages. Elsewhere the footprint is unknown (`None`) and the
watchdog does not run.

A helper stopped at its limit takes the processes it started in groups of
their own with it (`started_processes`). Each is named by an identity (PID and
start time) read together with the parent link the walk found it by, its
parent's identity unchanged after that read, and is signalled only while it
still has that identity: a PID reused during the walk or before the signal
never names an unrelated process.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

_RUSAGE_INFO_V2 = 2
# rusage_info_v2: a 16-byte uuid, then uint64 fields; ri_phys_footprint is the eighth (uint64 index 9).
_PHYS_FOOTPRINT_INDEX = 9
_MAX_GROUP_PIDS = 4096

Identity = TypeVar("Identity", bound=Hashable)

Lineage = Callable[[int], tuple[Identity, int] | None]
"""Reads a live process's identity and its parent's PID together, in one read of the process table; `None` once it
is gone. The helper runner's `_process_lineage`."""


@dataclass(frozen=True, slots=True)
class HelperFootprint:
    """A helper's footprint in bytes: its own process group's, and that of the processes descending from the group in
    groups of their own."""

    group_bytes: int
    started_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.group_bytes + self.started_bytes


@dataclass(frozen=True, slots=True)
class _ProcessTree:
    """The members of one process group, and the children of any process (`children_of`)."""

    members: list[int]
    children_of: Callable[[int], Iterable[int]]


@lru_cache(maxsize=1)
def _libproc() -> ctypes.CDLL | None:
    if sys.platform != "darwin":
        return None
    try:
        return ctypes.CDLL("/usr/lib/libproc.dylib")
    except OSError:
        return None


def _darwin_pid_list(call: Callable[..., int], key: int) -> list[int]:
    pids = (ctypes.c_int * _MAX_GROUP_PIDS)()
    count = int(call(int(key), pids, ctypes.sizeof(pids)))
    return [int(pid) for pid in pids[: max(0, min(count, _MAX_GROUP_PIDS))] if pid > 0]


def _darwin_tree(pgid: int) -> _ProcessTree | None:
    lib = _libproc()
    if lib is None:
        return None
    return _ProcessTree(
        _darwin_pid_list(lib.proc_listpgrppids, pgid), lambda pid: _darwin_pid_list(lib.proc_listchildpids, pid)
    )


def _darwin_bytes(pids: Iterable[int]) -> int:
    lib = _libproc()
    assert lib is not None
    usage = (ctypes.c_uint64 * 32)()
    out = 0
    for pid in pids:
        if lib.proc_pid_rusage(int(pid), _RUSAGE_INFO_V2, ctypes.byref(usage)) == 0:
            out += int(usage[_PHYS_FOOTPRINT_INDEX])
    return out


def _linux_resident_bytes(pid: int) -> int:
    """Resident plus swapped bytes of `pid`; 0 when it is gone or unreadable."""
    total = 0
    try:
        for line in Path("/proc", str(pid), "status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmSwap:")):
                total += int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return 0
    return total


def _linux_exe(pid: int) -> str | None:
    try:
        return str(Path("/proc", str(pid), "exe").readlink())
    except OSError:
        return None


def _linux_started_bytes(pid: int, parent: int) -> int:
    """A started process's bytes: its private and swapped pages while it still runs its parent's executable (a fork
    that has not exec'd), read from `smaps_rollup`; otherwise, or where that cannot be read, its resident ones."""
    exe = _linux_exe(pid)
    if exe is None or exe != _linux_exe(parent):
        return _linux_resident_bytes(pid)
    total = 0
    try:
        for line in Path("/proc", str(pid), "smaps_rollup").read_text(encoding="utf-8").splitlines():
            if line.startswith(("Private_Clean:", "Private_Dirty:", "Swap:")):
                total += int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return _linux_resident_bytes(pid)
    return total


def _linux_tree(pgid: int, descendants: bool) -> _ProcessTree | None:
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    members: list[int] = []
    children: dict[int, list[int]] = {}
    for entry in entries:
        if not entry.isdecimal():
            continue
        try:
            stat = Path("/proc", entry, "stat").read_text(encoding="utf-8")
            # Fields 4 and 5 (parent, process group) follow the parenthesised command, which may contain spaces.
            fields = stat.rpartition(")")[2].split()
            parent, group = int(fields[1]), int(fields[2])
        except (OSError, ValueError, IndexError):
            continue
        if group == int(pgid):
            members.append(int(entry))
        elif descendants:
            children.setdefault(parent, []).append(int(entry))
    return _ProcessTree(members, lambda pid: children.get(pid, ()))


def _tree(pgid: int, descendants: bool) -> _ProcessTree | None:
    if sys.platform == "darwin":
        return _darwin_tree(pgid)
    if sys.platform.startswith("linux"):
        return _linux_tree(pgid, descendants)
    return None


def _bytes(pids: Iterable[int]) -> int:
    return _darwin_bytes(pids) if sys.platform == "darwin" else sum(map(_linux_resident_bytes, pids))


def _descendants(tree: _ProcessTree) -> list[tuple[int, int]]:
    """Every process descending from the group's members outside the group, with its parent."""
    seen = set(tree.members)
    frontier = list(tree.members)
    out: list[tuple[int, int]] = []
    while frontier and len(seen) < _MAX_GROUP_PIDS:
        found: dict[int, int] = {}
        for pid in frontier:
            for child in tree.children_of(pid):
                if child not in seen and child not in found:
                    found[child] = pid
        seen.update(found)
        frontier = list(found)
        out.extend(found.items())
    return out


def _started_bytes(tree: _ProcessTree) -> int:
    started = _descendants(tree)
    if sys.platform == "darwin":
        return _darwin_bytes(child for child, _parent in started)
    return sum(_linux_started_bytes(child, parent) for child, parent in started)


def group_footprint_bytes(pgid: int) -> int | None:
    """The summed physical footprint of the processes in group `pgid`, in bytes; `None` where it is unknown."""
    tree = _tree(pgid, descendants=False)
    return None if tree is None else _bytes(tree.members)


def helper_footprint(pgid: int) -> HelperFootprint | None:
    """The footprint of helper group `pgid` and of the processes descending from it in other groups.

    The watchdog charges their sum against the helper's one limit. `None` where the footprint is unknown.
    """
    tree = _tree(pgid, descendants=True)
    if tree is None:
        return None
    return HelperFootprint(_bytes(tree.members), _started_bytes(tree))


def started_processes(pgid: int, lineage: Lineage[Identity]) -> tuple[Identity, ...]:
    """The identities of the processes descending from helper group `pgid` in groups of their own, for stopping them.

    A process counts when `lineage` read its identity with the parent link the
    walk found it by, and its parent, a member of the group or a process that
    counts, still has the identity read before. One whose identity cannot be
    tied so (it is gone, its PID was reused, or `lineage` cannot read it) is
    left out, and so are the processes below it. Empty where processes cannot
    be listed.
    """
    tree = _tree(pgid, descendants=True)
    if tree is None:
        return ()
    known: dict[int, Identity] = {}
    for pid in tree.members:
        record = lineage(pid)
        if record is not None:
            known[pid] = record[0]
    seen = set(tree.members)
    frontier = list(known)
    tied: list[Identity] = []
    while frontier and len(seen) < _MAX_GROUP_PIDS:
        found: list[int] = []
        for parent in frontier:
            for child in tree.children_of(parent):
                if child in seen:
                    continue
                seen.add(child)
                record = lineage(child)
                if record is None or record[1] != parent:
                    continue
                parent_now = lineage(parent)
                if parent_now is not None and parent_now[0] == known[parent]:
                    known[child] = record[0]
                    tied.append(record[0])
                    found.append(child)
        frontier = found
    return tuple(tied)


def footprint_available() -> bool:
    """Whether this platform reports process footprints, so the helper memory watchdog runs."""
    return (sys.platform == "darwin" and _libproc() is not None) or sys.platform.startswith("linux")


__all__ = ["HelperFootprint", "footprint_available", "group_footprint_bytes", "helper_footprint", "started_processes"]
