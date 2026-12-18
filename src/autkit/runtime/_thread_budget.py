"""Shared CPU limits and native worker-count policy."""

from __future__ import annotations

import operator
import os
from typing import cast

import numpy as np


def _thread_count_control(value: object) -> int:
    """Validate the shared worker spelling: -1, zero, or a positive integer."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("threads must be an exact integer >= -1")
    try:
        resolved = operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("threads must be an exact integer >= -1") from exc
    if resolved < -1:
        raise ValueError("threads must be >= -1")
    return int(resolved)


def _hardware_cpu_threads() -> int:
    """Mirror `std::thread::hardware_concurrency` for `threads=-1`."""
    return max(1, int(os.cpu_count() or 1))


def _decode_mountinfo_path(value: str) -> str | None:
    """Decode the four octal escapes Linux permits in mountinfo paths."""
    escapes = {"040": " ", "011": "\t", "012": "\n", "134": "\\"}
    output: list[str] = []
    index = 0
    while index < len(value):
        if value[index] != "\\":
            output.append(value[index])
            index += 1
            continue
        code = value[index + 1 : index + 4]
        decoded = escapes.get(code)
        if decoded is None:
            return None
        output.append(decoded)
        index += 4
    return "".join(output)


def _absolute_path_parts(value: str) -> tuple[str, ...] | None:
    """Return safe components for one absolute cgroup path."""
    if not value.startswith("/"):
        return None
    parts = tuple(part for part in value.split("/") if part)
    if any(part in {".", ".."} for part in parts):
        return None
    return parts


def _positive_ascii_u64(value: str) -> int | None:
    """Parse a positive unsigned ASCII integer without permissive coercions."""
    if not value or not value.isascii() or not value.isdecimal():
        return None
    parsed = int(value, 10)
    if parsed <= 0 or parsed > (1 << 64) - 1:
        return None
    return parsed


# The call cache's key for the quota read once per public call.
_CGROUP_QUOTA_KEY = ("cgroup_cpu_quota_threads",)


def _cgroup_cpu_quota_threads(
    *,
    proc_self_cgroup_path: str = "/proc/self/cgroup",
    proc_self_mountinfo_path: str = "/proc/self/mountinfo",
) -> int:
    """Return the tightest cgroup-v2 CPU quota on the current hierarchy.

    Linux applies every finite `cpu.max` value from the process cgroup up to
    the mounted hierarchy root.  Container mount namespaces can expose either
    the host path (including the mount root) or a path relative to that root,
    so both spellings are mapped explicitly.  Any malformed or incomplete
    hierarchy returns zero and lets the caller fall back to other safe limits.
    The process's own quota is read once per public call and shared within it,
    so the next call sees a changed quota.
    """
    from ..automorphism.search_policy import call_cache

    own = proc_self_cgroup_path == "/proc/self/cgroup" and proc_self_mountinfo_path == "/proc/self/mountinfo"
    cache = call_cache() if own else None
    if cache is not None and _CGROUP_QUOTA_KEY in cache:
        return int(cast(int, cache[_CGROUP_QUOTA_KEY]))
    quota = _compute_cgroup_cpu_quota_threads(
        proc_self_cgroup_path=proc_self_cgroup_path,
        proc_self_mountinfo_path=proc_self_mountinfo_path,
    )
    if cache is not None:
        cache[_CGROUP_QUOTA_KEY] = quota
    return quota


def _compute_cgroup_cpu_quota_threads(
    *,
    proc_self_cgroup_path: str,
    proc_self_mountinfo_path: str,
) -> int:
    try:
        with open(proc_self_cgroup_path, encoding="ascii") as handle:
            cgroup_lines = handle.read().splitlines()
        with open(proc_self_mountinfo_path, encoding="ascii") as handle:
            mountinfo_lines = handle.read().splitlines()
    except (OSError, UnicodeError):
        return 0

    unified_paths: list[str] = []
    for line in cgroup_lines:
        fields = line.split(":", 2)
        if len(fields) == 3 and fields[0] == "0" and fields[1] == "":
            unified_paths.append(fields[2])
    if len(unified_paths) != 1:
        return 0
    cgroup_parts = _absolute_path_parts(unified_paths[0])
    if cgroup_parts is None:
        return 0

    candidates: list[tuple[int, int, str, tuple[str, ...]]] = []
    for line in mountinfo_lines:
        fields = line.split()
        try:
            separator = fields.index("-")
        except ValueError:
            continue
        if separator + 1 >= len(fields) or fields[separator + 1] != "cgroup2":
            continue
        if separator < 6:
            return 0
        mount_root = _decode_mountinfo_path(fields[3])
        mount_point = _decode_mountinfo_path(fields[4])
        if mount_root is None or mount_point is None:
            return 0
        root_parts = _absolute_path_parts(mount_root)
        mount_parts = _absolute_path_parts(mount_point)
        if root_parts is None or mount_parts is None:
            return 0
        if cgroup_parts[: len(root_parts)] == root_parts:
            relative_parts = cgroup_parts[len(root_parts) :]
            mapping_kind = 2
        else:
            # A cgroup namespace commonly reports `/job.scope` while the
            # mount's host root is `/tenant.slice`.
            relative_parts = cgroup_parts
            mapping_kind = 1
        candidates.append((mapping_kind, len(root_parts), mount_point.rstrip("/") or "/", relative_parts))
    if not candidates:
        return 0
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best = candidates[0]
    if len(candidates) > 1 and candidates[1][:2] == best[:2] and candidates[1][2:] != best[2:]:
        return 0

    mount_point = best[2]
    relative_parts = best[3]
    directories = [mount_point]
    current = mount_point
    for part in relative_parts:
        current = os.path.join(current, part)
        directories.append(current)

    tightest = 0
    for directory in reversed(directories):
        try:
            with open(os.path.join(directory, "cpu.max"), encoding="ascii") as handle:
                fields = handle.read().split()
        except FileNotFoundError:
            # The actual cgroup-v2 root has no cpu.max. A mounted subtree's
            # root can still impose a quota and must not be skipped.
            if directory == mount_point and best[1] == 0:
                continue
            return 0
        except (OSError, UnicodeError):
            return 0
        if len(fields) != 2:
            return 0
        period = _positive_ascii_u64(fields[1])
        if period is None:
            return 0
        if fields[0] == "max":
            continue
        quota = _positive_ascii_u64(fields[0])
        if quota is None:
            return 0
        rounded = min(2_147_483_647, quota // period + int(quota % period != 0))
        tightest = rounded if tightest == 0 else min(tightest, rounded)
    return tightest


def _affinity_cpu_threads() -> int:
    """Return the process affinity width when the platform exposes it."""
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is None:
        return 0
    try:
        count = len(get_affinity(0))
    except OSError:
        return 0
    return max(0, int(count))


def _resolve_worker_threads(value: object) -> int:
    """Resolve the exact native `threads` policy for Python-side phases.

    Positive values are explicit, `-1` requests all hardware threads, and
    `0` auto-sizes to the smallest positive hardware/cgroup/affinity limit.
    This mirrors `low_weight::resolve_worker_threads`.
    """
    requested = _thread_count_control(value)
    if requested > 0:
        return requested
    hardware = _hardware_cpu_threads()
    if requested == -1:
        return hardware
    limits = [hardware]
    quota = _cgroup_cpu_quota_threads()
    affinity = _affinity_cpu_threads()
    if quota > 0:
        limits.append(quota)
    if affinity > 0:
        limits.append(affinity)
    return max(1, min(limits))


def _resolve_forwarded_threads(value: object) -> int:
    """Validate `threads` (`-1`, `0`, or positive int) and keep `0` for native auto-sizing."""
    requested = _thread_count_control(value)
    return 0 if requested == 0 else _resolve_worker_threads(requested)
