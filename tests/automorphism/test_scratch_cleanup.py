"""Native scratch never outlives its owner: deadline kills, failed backends, killed spawners."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from _native_harness import desauto_available
from _test_paths import ROOT

from autkit.automorphism import native_runtime
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.runtime.matrix_runtime_io import write_native_matrix

NATIVE_BIN = ROOT / "bin" / "automorphisms"
H74 = np.array([[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 0, 1]], dtype=np.int8)

pytestmark = pytest.mark.skipif(
    not (desauto_available() and NATIVE_BIN.exists()), reason="requires Desauto and bin/automorphisms"
)


def _pids_file(tmp_path: Path) -> Path:
    return tmp_path / ".desauto.pids"


def _desauto(tmp_path: Path, search_body: str) -> Path:
    """A Desauto that runs ``search_body`` for a search and the real one otherwise."""
    real, _note = native_runtime.resolve_working_desauto_path(None, tmp_dir=str(tmp_path))
    pids = _pids_file(tmp_path)
    script = tmp_path / "desauto"
    script.write_text(
        f'#!/bin/sh\ncase "$PWD" in *autkit_automorphisms_*|*/work) echo "$$" >> "{pids}"; {search_body} ;; esac\nexec "{real}" "$@"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _sleeper(tmp_path: Path) -> Path:
    """``sleep`` under a path unique to this test, so counting and stopping its processes never touches another run."""
    sleeper = tmp_path / "sleep"  # Multicall coreutils dispatches on the executable basename.
    if not sleeper.exists():
        sleeper.symlink_to(shutil.which("sleep") or "/bin/sleep")
    return sleeper


def _recorded_pids(tmp_path: Path) -> list[int]:
    pids_file = _pids_file(tmp_path)
    if not pids_file.exists():
        return []
    return [int(token) for token in pids_file.read_text(encoding="utf-8").split() if token.isdecimal()]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            return proc_stat.read_text(encoding="utf-8").rpartition(")")[2].split()[0] not in {"Z", "X"}
        except (OSError, IndexError):
            return False
    try:
        import psutil

        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return True


def _stop(sleeper: Path) -> None:
    """SIGKILL the leftover processes of this test's own ``sleeper``."""
    for pid in _recorded_pids(sleeper.parent):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def _processes(pattern: str) -> int:
    """Number of live processes matching ``pattern`` (a path unique to the test)."""
    candidate = Path(pattern)
    if candidate.name == "sleep" and _pids_file(candidate.parent).exists():
        return sum(1 for pid in _recorded_pids(candidate.parent) if _pid_alive(pid))
    try:
        found = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, check=False)
    except OSError:
        return 0
    if found.returncode not in (0, 1):
        return 0
    return len(found.stdout.split())


def _eventually(condition: Callable[[], bool], seconds: float = 10.0) -> bool:
    stop = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= stop:
            return False
        time.sleep(0.05)
    return True


def test_a_helper_killed_at_the_deadline_leaves_no_scratch(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    sleeper = _sleeper(tmp_path)
    desauto = _desauto(tmp_path, f"exec {sleeper} 47.25")
    payload = find_automorphisms(
        H74,
        low_weight_method="none",
        backend="desauto",
        timeout_sec=1.5,
        desauto_path=str(desauto),
        tmp_dir=str(scratch),
        threads=1,
    )
    assert payload["status"] == "timeout"
    assert _eventually(lambda: _processes(str(sleeper)) == 0)
    assert _eventually(lambda: os.listdir(scratch) == [])


def _cli(tmp_path: Path, desauto: Path) -> list[str]:
    write_native_matrix(str(tmp_path / "H.bmat"), H74)
    write_native_matrix(str(tmp_path / "V.bmat"), H74)
    (tmp_path / "work").mkdir()
    return [str(NATIVE_BIN), "--matrix", str(tmp_path / "H.bmat"), "--vectors", str(tmp_path / "V.bmat")] + [
        "--backend", "desauto", "--desauto", str(desauto), "--tmp-dir", str(tmp_path / "work"),
        "--lw-mode", "external", "--quiet",
    ]  # fmt: skip


def test_an_expired_desauto_timeout_never_waits_for_desauto(tmp_path: Path) -> None:
    # A timeout spent before the supervisor's own setup must still kill its process group.
    sleeper = _sleeper(tmp_path)
    command = _cli(tmp_path, _desauto(tmp_path, f"exec {sleeper} 39.25")) + ["--desauto-timeout-sec", "1e-6"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode != 0, "expired Desauto search reported success"
    assert json.loads(result.stdout.strip().splitlines()[-1])["status"] == "error"
    assert _eventually(lambda: _processes(str(sleeper)) == 0)


@pytest.mark.parametrize(
    "search_body",
    [
        'echo garbage > "$(eval echo \\${$#})"; exit 0',  # unparsable result: the reader throws
        "exit 3",  # failed backend
        "kill -SEGV $$",  # crashed backend
    ],
)
def test_a_failed_backend_run_removes_its_scratch_files(tmp_path: Path, search_body: str) -> None:
    proc = subprocess.run(_cli(tmp_path, _desauto(tmp_path, search_body)), capture_output=True, text=True, timeout=30)
    assert proc.returncode != 0
    assert json.loads(proc.stdout.strip().splitlines()[-1])["status"] == "error"
    assert os.listdir(tmp_path / "work") == []


def test_desauto_dies_with_its_spawner_and_removes_its_files(tmp_path: Path) -> None:
    sleeper = _sleeper(tmp_path)
    helper = subprocess.Popen(_cli(tmp_path, _desauto(tmp_path, f"exec {sleeper} 53.75")), stdout=subprocess.DEVNULL)
    try:
        assert _eventually(lambda: _processes(str(sleeper)) == 1), "Desauto never started"
        assert any(name.endswith("_V") for name in os.listdir(tmp_path / "work"))
        helper.send_signal(signal.SIGKILL)
        helper.wait(timeout=5)
        assert _eventually(lambda: _processes(str(sleeper)) == 0)
        # The supervisor removes the Desauto files and then the emptied working directory.
        assert _eventually(lambda: not (tmp_path / "work").exists())
    finally:
        helper.kill()
        _stop(sleeper)


_CALLER = """
import sys, threading
import numpy as np
from autkit.automorphism.automorphism_finder import find_automorphisms
H = np.array({matrix}, dtype=np.int8)
def run(scratch):
    find_automorphisms(H, low_weight_method="none", backend="desauto", desauto_path=sys.argv[1], tmp_dir=scratch,
                       threads=1, **{options})
workers = [threading.Thread(target=run, args=(path,)) for path in sys.argv[2:]]
for worker in workers:
    worker.start()
for worker in workers:
    worker.join()
"""


def _killed_caller(tmp_path: Path, sleep: str, scratches: list[Path], options: dict[str, object]) -> None:
    """Start a caller process that runs one search per scratch directory, then SIGKILL it mid-Desauto."""
    for scratch in scratches:
        scratch.mkdir()
    code = _CALLER.format(matrix=H74.tolist(), options=options)
    sleeper = _sleeper(tmp_path)
    desauto = _desauto(tmp_path, f"exec {sleeper} {sleep}")
    caller = subprocess.Popen([sys.executable, "-c", code, str(desauto), *map(str, scratches)], cwd=ROOT)
    try:
        assert _eventually(lambda: _processes(str(sleeper)) == len(scratches), 60.0), "Desauto never started"
        caller.send_signal(signal.SIGKILL)
        caller.wait(timeout=5)
        assert _eventually(lambda: _processes(str(sleeper)) == 0)
    finally:
        caller.kill()
        _stop(sleeper)


def test_concurrent_in_process_desauto_runs_die_with_their_caller(tmp_path: Path) -> None:
    # Without a deadline Desauto runs in process; three concurrent spawns must
    # not hold one another's lifelines open.
    scratches = [tmp_path / f"scratch{index}" for index in range(3)]
    _killed_caller(tmp_path, "41.5", scratches, {})
    for scratch in scratches:
        assert _eventually(lambda scratch=scratch: os.listdir(scratch) == [])


def test_a_helper_stops_and_removes_its_scratch_when_its_caller_is_killed(tmp_path: Path) -> None:
    # A deadline runs Desauto through the automorphisms helper.
    scratch = tmp_path / "scratch"
    _killed_caller(tmp_path, "43.5", [scratch], {"timeout_sec": 60.0})
    assert _eventually(lambda: _processes(str(scratch)) == 0)
    assert _eventually(lambda: os.listdir(scratch) == [])
