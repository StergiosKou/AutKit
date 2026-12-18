"""Multithreading is on by default, scales, stays exact, and stays bounded."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from functools import cache

import numpy as np
import pytest
from _code_fixtures import REPO_CODES, _row_set
from _test_paths import ROOT

import autkit
from autkit.runtime._thread_budget import _resolve_worker_threads

CODE = REPO_CODES / "qgpu" / "n136_k8_d14" / "hx.npy"
SEARCH = {
    "low_weight_method": "stern",
    "low_weight_class_count": 2,
    "trials": 60000,
    "low_weight_timeout_sec": 0,
    "timeout_sec": None,
    "seed": 5,
    "memory_budget_mb": 256,
}


def _run(threads: int) -> tuple[dict[str, object], set[bytes]]:
    payload, rows = autkit.find_low_weight_codewords(np.load(CODE).astype(np.int8), threads=threads, **SEARCH)
    assert payload["low_weight_stop_reason"] == "trial-budget"
    assert rows is not None and len(rows) > 0
    return payload, _row_set(rows)


@cache
def _default_run() -> tuple[dict[str, object], set[bytes]]:
    return _run(0)


# Runs one search in a fresh interpreter so peak RSS, child processes and
# helper threads belong to that search alone.
_PROBE = textwrap.dedent(
    """
    import hashlib, json, os, resource, sys, tempfile, threading
    import numpy as np
    import autkit

    code, search = sys.argv[1], json.loads(sys.argv[2])
    threads_before = threading.active_count()
    with tempfile.TemporaryDirectory() as tmp:
        payload, rows = autkit.find_low_weight_codewords(
            np.load(code).astype(np.int8), threads=0, tmp_dir=tmp, **search
        )
        leftovers = os.listdir(tmp)
    try:
        os.waitpid(-1, os.WNOHANG)
        children_left = True
    except ChildProcessError:
        children_left = False
    def _peak_mb():
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/self/status", encoding="utf-8") as handle:
                    for line in handle:
                        if line.startswith("VmHWM:"):
                            return int(line.split()[1]) / 1024.0
            except (OSError, ValueError):
                pass
        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**20

    scale = 1 if sys.platform == "darwin" else 1024
    packed = sorted({np.ascontiguousarray(r & 1, dtype=np.int8).tobytes() for r in rows})
    print(json.dumps({
        "effective_threads": int(payload["effective_threads"]),
        "rows": hashlib.sha256(b"".join(packed)).hexdigest(),
        "peak_mb": _peak_mb(),
        "child_peak_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale / 2**20,
        "threads_leaked": threading.active_count() - threads_before,
        "children_left": children_left,
        "leftovers": leftovers,
    }))
    """
)


def _probe() -> dict[str, object]:
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(CODE), json.dumps(SEARCH)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])},
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _sha(rows: set[bytes]) -> str:
    return hashlib.sha256(b"".join(sorted(rows))).hexdigest()


@pytest.mark.medium
def test_default_threads_resolve_to_the_available_cores() -> None:
    resolved = _resolve_worker_threads(0)
    assert 1 <= resolved <= (os.cpu_count() or 1)
    if not hasattr(os, "sched_getaffinity"):
        # No affinity mask or cgroup quota on this platform: every core counts.
        assert resolved == os.cpu_count()
    payload, _rows = _default_run()
    assert int(payload["requested_threads"]) == 0
    assert int(payload["effective_threads"]) == resolved
    ge_payload, _ge_rows = autkit.find_low_weight_codewords(
        np.load(CODE).astype(np.int8),
        threads=0,
        low_weight_method="random-ge",
        low_weight_class_count=2,
        trials=2048,
        low_weight_timeout_sec=0,
        timeout_sec=None,
        seed=5,
        memory_budget_mb=256,
    )
    assert int(ge_payload["effective_threads"]) == resolved


@pytest.mark.medium
def test_completed_runs_are_identical_at_one_four_and_all_threads() -> None:
    expected = _default_run()[1]
    for threads in (1, 4):
        assert _run(threads)[1] == expected, threads


@pytest.mark.medium
def test_default_run_stays_within_budget_and_cleans_up() -> None:
    result = _probe()
    assert result["effective_threads"] == _resolve_worker_threads(0)
    assert result["rows"] == _sha(_default_run()[1])
    # The whole interpreter (Python, numpy, extensions) stays inside the budget.
    assert max(result["peak_mb"], result["child_peak_mb"]) <= SEARCH["memory_budget_mb"], result
    # The search ran in process: no helper child was started.
    assert result["child_peak_mb"] == 0
    assert result["threads_leaked"] == 0
    assert result["children_left"] is False
    assert result["leftovers"] == []


def test_capacity_planner_keeps_row_capacity_monotone_and_thread_independent() -> None:
    mat = np.load(CODE).astype(np.int8)
    prev_cap = 0
    for budget_mb in (64, 128, 256):
        p1, _ = autkit.find_low_weight_codewords(
            mat,
            threads=1,
            low_weight_method="random-ge",
            trials=8,
            low_weight_timeout_sec=0,
            timeout_sec=None,
            memory_budget_mb=budget_mb,
        )
        p0, _ = autkit.find_low_weight_codewords(
            mat,
            threads=0,
            low_weight_method="random-ge",
            trials=8,
            low_weight_timeout_sec=0,
            timeout_sec=None,
            memory_budget_mb=budget_mb,
        )
        cap1 = int(p1["native_params"]["heuristicMemoryRetainedRowCapacity"])
        cap0 = int(p0["native_params"]["heuristicMemoryRetainedRowCapacity"])
        assert cap1 > 0 and cap1 == cap0
        assert cap1 >= prev_cap
        prev_cap = cap1
