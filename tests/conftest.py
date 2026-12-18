"""Shared fixtures for controlled clocks, memory budgets and cgroup-v2 hierarchies."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

PINNED_MEMORY_BUDGET_MB = "512"

# The Desauto smoke record of a test run (and of the processes it starts) stays out of the user's cache.
os.environ["AUTKIT_CACHE_DIR"] = tempfile.mkdtemp(prefix="autkit-test-cache-")
atexit.register(shutil.rmtree, os.environ["AUTKIT_CACHE_DIR"], ignore_errors=True)


@pytest.fixture(autouse=True)
def _drain_deferred_cleanup() -> None:
    """Run cleanup queued by earlier tests first: tracemalloc counts every thread, the cleanup workers' included."""
    from autkit.runtime import deferred_cleanup

    deferred_cleanup.drain()


@pytest.fixture
def clock(monkeypatch):
    """Advance Python deadline clocks explicitly at the stage under test."""
    from autkit.runtime import deadline

    class Clock:
        now = 1000.0

        def advance(self, seconds):
            self.now += seconds

        def patch(self, module):
            monkeypatch.setattr(
                module, "time", SimpleNamespace(monotonic=lambda: self.now, perf_counter=lambda: self.now)
            )

    clock = Clock()
    clock.patch(deadline)
    return clock


@pytest.fixture
def pinned_memory_budget(monkeypatch: pytest.MonkeyPatch) -> int:
    """Keep live RAM changes out of payload comparisons."""
    monkeypatch.setenv("AUTKIT_MEMORY_BUDGET_MB", PINNED_MEMORY_BUDGET_MB)
    return int(PINNED_MEMORY_BUDGET_MB)


@pytest.fixture
def cgroup_v2_fixture_factory() -> Callable[..., tuple[str, str]]:
    """Create one synthetic cgroup-v2 hierarchy for Python/C++ parity tests."""

    def write_fixture(
        root: Path,
        *,
        mount_root: str,
        self_path: str,
        cpu_max_by_relative_path: dict[str, str],
    ) -> tuple[str, str]:
        mount_point = root / "cgroup2"
        mount_point.mkdir(parents=True)
        for relative_path, cpu_max in cpu_max_by_relative_path.items():
            directory = mount_point / relative_path
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "cpu.max").write_text(f"{cpu_max}\n", encoding="ascii")
        cgroup_path = root / "self.cgroup"
        mountinfo_path = root / "self.mountinfo"
        cgroup_path.write_text(f"0::{self_path}\n", encoding="ascii")
        mountinfo_path.write_text(
            f"29 23 0:26 {mount_root} {mount_point} rw,relatime - cgroup2 cgroup rw\n",
            encoding="ascii",
        )
        return str(cgroup_path), str(mountinfo_path)

    return write_fixture


@pytest.fixture
def cgroup_v2_hierarchies(
    tmp_path: Path,
    cgroup_v2_fixture_factory: Callable[..., tuple[str, str]],
) -> list[tuple[str, str, int]]:
    """Share real-root, namespace and incomplete-hierarchy cases across runtimes."""
    cases = (
        ("/", "/user.slice/job.scope", {"user.slice": "max 100000", "user.slice/job.scope": "200000 100000"}, 2),
        (
            "/",
            "/user.slice/job.scope",
            {"": "max 100000", "user.slice": "150000 100000", "user.slice/job.scope": "400000 100000"},
            2,
        ),
        (
            "/",
            "/user.slice/job.scope",
            {"": "100000 100000", "user.slice": "max 100000", "user.slice/job.scope": "400000 100000"},
            1,
        ),
        ("/tenant.slice", "/tenant.slice/job.scope", {"": "max 100000", "job.scope": "100000 100000"}, 1),
        ("/tenant.slice", "/job.scope", {"": "max 100000", "job.scope": "100000 100000"}, 1),
        ("/", "/user.slice/job.scope", {"": "max 100000", "user.slice/job.scope": "200000 100000"}, 0),
        ("/tenant.slice", "/job.scope", {"job.scope": "200000 100000"}, 0),
        ("/", "/job.scope", {"": "invalid", "job.scope": "200000 100000"}, 0),
    )
    fixtures = []
    for index, (mount_root, self_path, quotas, expected) in enumerate(cases):
        paths = cgroup_v2_fixture_factory(
            tmp_path / f"hierarchy-{index}",
            mount_root=mount_root,
            self_path=self_path,
            cpu_max_by_relative_path=quotas,
        )
        fixtures.append((*paths, expected))
    # An existing root file that cannot be read is not an absent root file.
    root = tmp_path / "unreadable-root"
    paths = cgroup_v2_fixture_factory(
        root,
        mount_root="/",
        self_path="/job.scope",
        cpu_max_by_relative_path={"job.scope": "200000 100000"},
    )
    (root / "cgroup2" / "cpu.max").mkdir()
    fixtures.append((*paths, 0))
    return fixtures
