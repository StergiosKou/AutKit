"""Native parallel exception safety, thread/worker defaults and random-GE rank frontier."""

from __future__ import annotations

import random
import shutil
import subprocess
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest
from _native_harness import compile_cpp, openmp_toolchain, run_native
from _test_paths import ROOT


@pytest.mark.parametrize("openmp", [False, True], ids=["serial", "openmp"])
def test_native_parallel_exception_ownership(tmp_path: Path, openmp: bool) -> None:
    if openmp:
        compiler, flags, libraries = openmp_toolchain()
    else:
        compiler = shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            pytest.skip("a C++17 compiler is required")
        flags, libraries = [], []
    binary = tmp_path / "parallel_exception"
    source = ROOT / "src/cpp/tests/parallel_exception_main.cpp"
    run_native(
        [compiler, "-std=c++17", "-O2", "-pthread", *flags, str(source), *libraries, "-o", str(binary)], timeout=60
    )
    completed = run_native([binary], timeout=15)
    assert completed.stdout.strip() == "parallel exception ownership passed"


def test_failed_logical_group_extension_discards_the_engine(tmp_path: Path) -> None:
    # A bad_alloc or logic error can leave the chain half-extended, so only refused input keeps the engine.
    binary = compile_cpp(
        ROOT / "src/cpp/tests/logical_group_extend_main.cpp", tmp_path / "logical_group_extend", flags=["-O1"]
    )
    completed = run_native([binary], timeout=15)
    assert completed.stdout.strip() == "logical group extension ownership passed"


def test_cpp_worker_budget_honours_explicit_affinity_and_auto_limits(
    tmp_path: Path,
    cgroup_v2_hierarchies: list[tuple[str, str, int]],
) -> None:
    source = tmp_path / "thread_budget.cpp"
    binary = tmp_path / "thread_budget"
    source.write_text(
        textwrap.dedent(
            r"""
            #include <algorithm>
            #include <cstdlib>
            #include <thread>

            #include "src/cpp/core/low_weight/threading.hpp"

            int main(int argc, char **argv) {
              if (argc == 4) {
                const int actual = low_weight::cgroup_cpu_quota_threads(
                    argv[1], argv[2]);
                return actual == std::atoi(argv[3]) ? 0 : 10;
              }
              if (low_weight::resolve_worker_threads(7) != 7) {
                return 1;
              }
              const int hardware = low_weight::hardware_cpu_threads();
              if (low_weight::resolve_worker_threads(-1) !=
                  std::max(1, hardware)) {
                return 2;
              }
              const int automatic = low_weight::resolve_worker_threads(0);
              if (automatic < 1 || (hardware > 0 && automatic > hardware)) {
                return 3;
              }

            #if defined(__linux__)
              cpu_set_t original;
              CPU_ZERO(&original);
              if (::sched_getaffinity(0, sizeof(original), &original) == 0) {
                int selected = -1;
                for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                  if (CPU_ISSET(cpu, &original)) {
                    selected = cpu;
                    break;
                  }
                }
                if (selected >= 0) {
                  cpu_set_t single;
                  CPU_ZERO(&single);
                  CPU_SET(selected, &single);
                  if (::sched_setaffinity(0, sizeof(single), &single) == 0) {
                    if (low_weight::affinity_cpu_threads() != 1 ||
                        low_weight::resolve_worker_threads(0) != 1) {
                      return 4;
                    }
                    (void)::sched_setaffinity(0, sizeof(original), &original);
                  }
                }
              }
            #endif
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    compile_cpp(source, binary, flags=("-O2", "-pthread"), includes=(ROOT,), timeout=30)
    run_native([binary], timeout=20)

    for cgroup_path, mountinfo_path, expected in cgroup_v2_hierarchies:
        run_native([binary, cgroup_path, mountinfo_path, str(expected)], timeout=20)


def test_cpp_cgroup_memory_headroom_keeps_a_finite_zero(
    tmp_path: Path,
    cgroup_v2_fixture_factory: Callable[..., tuple[str, str]],
) -> None:
    # A parent with no headroom left must bound the child (0 is a real limit,
    # not "unlimited"), and a run whose budget floor cannot fit is refused.
    cgroup_path, mountinfo_path = cgroup_v2_fixture_factory(
        tmp_path / "hierarchy",
        mount_root="/",
        self_path="/parent/job.scope",
        cpu_max_by_relative_path={"parent": "max 100000", "parent/job.scope": "max 100000"},
    )
    mount = tmp_path / "hierarchy" / "cgroup2"
    for relative, limit, current in (("parent", "1048576", "1048576"), ("parent/job.scope", "1073741824", "4096")):
        (mount / relative / "memory.max").write_text(f"{limit}\n", encoding="ascii")
        (mount / relative / "memory.current").write_text(f"{current}\n", encoding="ascii")
        (mount / relative / "memory.stat").write_text("inactive_file 0\n", encoding="ascii")
    source = tmp_path / "cgroup_memory.cpp"
    binary = tmp_path / "cgroup_memory"
    source.write_text(
        textwrap.dedent(
            r"""
            #include <stdexcept>
            #include "src/cpp/core/low_weight/threading.hpp"

            int main(int, char **argv) {
              const std::uint64_t headroom =
                  low_weight::cgroup_memory_available_bytes(argv[1], argv[2]);
              if (headroom != 0U) return 1;
              if (low_weight::cgroup_memory_available_bytes("/nonexistent", "/nonexistent") !=
                  low_weight::kNoCgroupMemoryLimit) return 2;
              const std::uint64_t host = 8ULL << 30U;
              if (low_weight::memory_budget_from_available_limits(
                      host, low_weight::kNoCgroupMemoryLimit) !=
                  low_weight::memory_budget_from_available(host)) return 3;
              if (low_weight::memory_budget_from_available_limits(host, 4ULL << 30U) !=
                  low_weight::memory_budget_from_available(4ULL << 30U)) return 4;
              try {
                (void)low_weight::memory_budget_from_available_limits(host, headroom);
                return 5;
              } catch (const std::runtime_error &) {
              }
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    compile_cpp(source, binary, flags=("-O2", "-pthread"), includes=(ROOT,), timeout=30)
    run_native([binary, cgroup_path, mountinfo_path], timeout=20)


def _rank_by_closure(rows: list[int]) -> int:
    span = {0}
    for row in rows:
        span |= {value ^ row for value in span}
    return len(span).bit_length() - 1


def _expected(rows: list[int], target: int, bound: int) -> tuple[int, ...]:
    if not rows or target == 0:
        return 0, 0
    # With at most eight columns, packed-byte order is integer order on every
    # host. The oracle uses exhaustive XOR closure, not the native elimination.
    classes: dict[int, list[int]] = {}
    for row in sorted(set(rows)):
        classes.setdefault(row.bit_count(), []).append(row)
    lowest_rank = min(target, _rank_by_closure(classes[min(classes)]))
    span, selected = {0}, set()
    no_gain = rank = 0
    for weight in sorted(classes):
        for row in classes[weight]:
            if row not in span:
                span |= {value ^ row for value in span}
                selected.add(weight)
                rank += 1
                no_gain = 0
            else:
                no_gain += 1
            if rank >= target or (bound and no_gain >= bound):
                return rank, lowest_rank, *sorted(selected)
    return rank, lowest_rank, *sorted(selected)


def test_exact_frontier_and_bounded_stop_preserve_class_ranks(tmp_path: Path) -> None:
    # Bound one stops at the dependent row 6, before the independent row 9;
    # the separately reported lowest-class rank must nevertheless remain 3.
    rows = [3, 5, 6, 9, 10, 12, 7]
    cases = [(4, rows, 4, 0), (4, rows, 4, 1)]
    assert _expected(rows, 4, 0) == (4, 3, 2, 3)
    assert _expected(rows, 4, 1) == (2, 3, 2)
    rng = random.Random(729)
    for columns in range(1, 9):
        for _ in range(8):
            rows = [row for row in range(1, 1 << columns) if rng.randrange(4) == 0]
            rng.shuffle(rows)
            for target in {0, max(1, columns // 2), columns, columns + 1}:
                for bound in (0, 1, 3):
                    cases.append((columns, rows, target, bound))
    source = ROOT / "src/cpp/tests/random_ge_rank_frontier_main.cpp"
    binary = compile_cpp(source, tmp_path / "rank_frontier", flags=("-O1", "-pthread"), timeout=90)
    request = "".join(
        f"{columns} {target} {bound} {len(rows)} {' '.join(map(str, rows))}\n" for columns, rows, target, bound in cases
    )
    result = subprocess.run(
        [str(binary)],
        input=request,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    actual = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
    expected = [_expected(rows, target, bound) for _, rows, target, bound in cases]
    assert actual == expected


def test_word_level_css_logical_kernels_match_the_reference(tmp_path: Path) -> None:
    """The word-level Howell form and orbit phases equal the original long-long arithmetic."""
    binary = compile_cpp(
        ROOT / "src/cpp/tests/css_logical_word_howell_main.cpp",
        tmp_path / "css_logical_word_howell",
        flags=["-O2", "-pthread"],
        timeout=120,
    )
    completed = run_native([binary, "3000"], timeout=120)
    assert completed.stdout.splitlines()[-1] == "word-level css-logical kernels match the reference"
