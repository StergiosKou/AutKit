"""Per-job native thread budgeting: observed limits, explicit requests, nesting and parallel-job splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from autkit.automorphism import native_runtime
from autkit.low_weight import stern_ge_low_weight as sge
from autkit.runtime import _thread_budget as thread_budget


def _limits(monkeypatch, *, hardware: int, cgroup: int, affinity: int) -> None:
    monkeypatch.setattr(thread_budget, "_hardware_cpu_threads", lambda: hardware)
    monkeypatch.setattr(thread_budget, "_cgroup_cpu_quota_threads", lambda: cgroup)
    monkeypatch.setattr(thread_budget, "_affinity_cpu_threads", lambda: affinity)
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(affinity)), raising=False)


def test_auto_threads_obey_affinity_and_cgroup_but_explicit_requests_are_kept(monkeypatch) -> None:
    # 0 = auto (smallest observed limit), -1 = all hardware threads, n > 0 = exactly n.
    _limits(monkeypatch, hardware=32, cgroup=3, affinity=1)
    assert [thread_budget._resolve_worker_threads(t) for t in (0, -1, 7)] == [1, 32, 7]
    _limits(monkeypatch, hardware=32, cgroup=2, affinity=8)
    assert [thread_budget._resolve_worker_threads(t) for t in (0, 4)] == [2, 4]


def test_parallel_jobs_split_the_shared_budget(monkeypatch) -> None:
    monkeypatch.setattr(native_runtime, "_resolve_worker_threads", lambda threads: 12 if threads == -1 else 10)
    assert native_runtime._effective_threads_for_parallel_jobs(0, app_parallel_jobs=3) == 3
    assert native_runtime._effective_threads_for_parallel_jobs(0, app_parallel_jobs=20) == 1
    assert native_runtime._effective_threads_for_parallel_jobs(-1, app_parallel_jobs=4) == 12
    assert native_runtime._effective_threads_for_parallel_jobs(7, app_parallel_jobs=4) == 7


def test_python_cgroup_v2_budget_walks_nested_and_namespaced_hierarchies(
    cgroup_v2_hierarchies: list[tuple[str, str, int]],
) -> None:
    for cgroup_path, mountinfo_path, expected in cgroup_v2_hierarchies:
        assert (
            thread_budget._cgroup_cpu_quota_threads(
                proc_self_cgroup_path=cgroup_path,
                proc_self_mountinfo_path=mountinfo_path,
            )
            == expected
        ), cgroup_path


@pytest.mark.parametrize(
    ("cgroup_text", "mount_root", "cpu_max"),
    (
        ("1:cpu:/job.scope\n", "/", "100000 100000"),
        ("0::/job.scope/../escape\n", "/", "100000 100000"),
        ("0::/job.scope\n", "relative", "100000 100000"),
        ("0::/job.scope\n", "/", "not-a-quota"),
    ),
)
def test_python_cgroup_v2_budget_fails_closed_on_malformed_hierarchy(
    tmp_path: Path,
    cgroup_text: str,
    mount_root: str,
    cpu_max: str,
) -> None:
    mount_point = tmp_path / "cgroup2"
    (mount_point / "job.scope").mkdir(parents=True)
    (mount_point / "cpu.max").write_text("max 100000\n", encoding="ascii")
    (mount_point / "job.scope" / "cpu.max").write_text(f"{cpu_max}\n", encoding="ascii")
    cgroup_path = tmp_path / "self.cgroup"
    mountinfo_path = tmp_path / "self.mountinfo"
    cgroup_path.write_text(cgroup_text, encoding="ascii")
    mountinfo_path.write_text(
        f"29 23 0:26 {mount_root} {mount_point} rw - cgroup2 cgroup rw\n",
        encoding="ascii",
    )

    assert (
        thread_budget._cgroup_cpu_quota_threads(
            proc_self_cgroup_path=str(cgroup_path),
            proc_self_mountinfo_path=str(mountinfo_path),
        )
        == 0
    )


def test_thread_budget_rejects_nested_oversubscription() -> None:
    native = {"thread_budget_total": 4, "thread_budget_seed_workers": 2, "thread_budget_inner_workers": 3}
    with pytest.raises(RuntimeError, match="seed_workers \\* inner_workers"):
        sge._stern_thread_budget(native, requested_threads=4, seed_count=2)


def test_stern_thread_budget_uses_native_phase_ceilings(
    monkeypatch,
) -> None:
    # The derived budget would be 4 / 2 / 1; the native phase ceilings override it.
    budget = sge._stern_thread_budget(
        {
            "thread_budget_total": 6,
            "thread_budget_seed_workers": 3,
            "thread_budget_inner_workers": 2,
            "effective_threads": 3,
        },
        requested_threads=4,
        seed_count=2,
    )

    assert budget.as_dict() == {"total": 6, "seed_workers": 3, "inner_workers": 2}


def test_the_cgroup_quota_is_read_once_per_call_and_again_in_the_next(monkeypatch) -> None:
    from autkit.automorphism.search_policy import SearchPolicy, search_policy

    reads: list[int] = []
    quotas = iter([64, 2])

    def compute(**_paths: str) -> int:
        reads.append(1)
        return next(quotas)

    monkeypatch.setattr(thread_budget, "_compute_cgroup_cpu_quota_threads", compute)
    with search_policy(SearchPolicy()):
        assert [thread_budget._cgroup_cpu_quota_threads() for _ in range(3)] == [64, 64, 64]
    assert len(reads) == 1
    with search_policy(SearchPolicy()):
        assert thread_budget._cgroup_cpu_quota_threads() == 2
    assert len(reads) == 2
