"""Native time budgets read the clock Python's call deadline reads, and no native file reads another monotonic clock.

Python bounds a call with time.monotonic(), which stops while the system sleeps, and cuts each native stage's budget
from what is left. libc++'s std::chrono::steady_clock counts sleep on macOS (CLOCK_MONOTONIC_RAW), so a native budget
on it ran out early after a sleep: src/cpp/core/algebra/deadline_clock.hpp reads CLOCK_UPTIME_RAW there instead.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from _native_harness import compile_cpp, run_native
from _test_paths import ROOT

_CLOCK_HEADER = "src/cpp/core/algebra/deadline_clock.hpp"
_OTHER_CLOCKS = re.compile(r"\b(?:steady_clock|high_resolution_clock)\b")
# Seconds a reading may stray from the Python readings around the process, which bound it on a shared clock.
_SLACK = 0.05


def test_a_native_budget_ends_where_the_python_deadline_does(tmp_path: Path) -> None:
    """The native clock reads time.monotonic()'s value, so a budget started on either side ends at the same instant.

    A clock that counts sleep reads ahead by all the sleep since boot (days, on a laptop), far outside the slack.
    """
    binary = compile_cpp(
        ROOT / "src/cpp/tests/deadline_clock_main.cpp",
        tmp_path / "deadline_clock",
        flags=["-O1"],
        includes=[ROOT / "src/cpp", ROOT / "src/cpp/core"],
        timeout=120,
    )
    before = time.monotonic()
    result = run_native([binary], timeout=60)
    after = time.monotonic()
    native_now, native_deadline = (float(value) for value in result.stdout.split())
    # The budget itself, which no launch latency can hide (the readings print to the microsecond).
    assert abs((native_deadline - native_now) - 2.5) < 1e-5, (native_now, native_deadline)
    assert before - _SLACK <= native_now <= after + _SLACK, (before, native_now, after)
    assert before + 2.5 - _SLACK <= native_deadline <= after + 2.5 + _SLACK, (before, native_deadline, after)


def test_native_timers_read_only_the_deadline_clock() -> None:
    """Every native budget, deadline and elapsed time reads autkit_clock::Clock, so none can count sleep again."""
    offenders = []
    for path in sorted((ROOT / "src/cpp").rglob("*")):
        if path.suffix not in {".cpp", ".hpp", ".h"} or path.relative_to(ROOT).as_posix() == _CLOCK_HEADER:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _OTHER_CLOCKS.search(line):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}:{number}: {line.strip()}")
    assert not offenders, "time native budgets with autkit_clock::Clock (deadline_clock.hpp):\n" + "\n".join(offenders)
