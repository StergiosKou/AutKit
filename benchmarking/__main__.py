"""List the benchmark drivers, or run a fast smoke pass through five of them.

    python -m benchmarking           # each driver with a one-line description
    python -m benchmarking quick     # a smoke pass, well under a minute

The quick pass runs bench_simd, bench_backends, bench_low_weight, bench_gates
and bench_membership on their smallest settings and one thread, each in its
own process, writing to a temporary directory (kept under --out-dir when
given). It prints one line per driver and exits with status 1 if any fails.
bench_simd is skipped when no C++ compiler is found.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
QUICK: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bench_simd", ("--widths", "1,8", "--iterations", "1000", "--repeats", "1")),
    ("bench_backends", ("--code", "hamming_7_4", "--code", "steane_7_1_3", "--threads", "1")),
    ("bench_low_weight", ("--code", "hamming_7_4", "--seeds", "1", "--timeout-sec", "0.2")),
    ("bench_gates", ("--code", "steane_7_1_3", "--threads", "1")),
    ("bench_membership", ("--repeats", "1")),
)
QUICK_TIMEOUT_SEC = 300.0


def drivers() -> dict[str, str]:
    """Each driver module of the package (its public `*.py` files) with the first line of its docstring."""
    found = {}
    for path in sorted(PACKAGE.glob("*.py")):
        if not path.stem.startswith("_"):
            docstring = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
            found[path.stem] = docstring.splitlines()[0] if docstring else ""
    return found


def print_drivers() -> None:
    """Print every driver with its one-line description."""
    listed = drivers()
    width = max(map(len, listed))
    print("Benchmark drivers; run python -m benchmarking.<name> --help for each one's options.\n")
    for name, summary in listed.items():
        print(f"  {name:{width}s}  {summary}")
    print("\npython -m benchmarking quick runs a smoke pass through five drivers in well under a minute.")


def _compiler_found() -> bool:
    compiler = shlex.split(os.environ.get("CXX") or "c++")
    return bool(compiler) and shutil.which(compiler[0]) is not None


def run_quick(directory: Path) -> int:
    """Run the quick pass with outputs under `directory`; return 0 when no driver failed."""
    failures = 0
    for name, args in QUICK:
        if name == "bench_simd" and not _compiler_found():
            print(f"{name:17s} skip    -     no C++ compiler ($CXX or c++)", flush=True)
            continue
        target = directory / name
        command = [sys.executable, "-m", f"benchmarking.{name}", *args, "--out-dir", str(target)]
        started = time.perf_counter()
        try:
            done = subprocess.run(
                command, cwd=PACKAGE.parent, capture_output=True, text=True, timeout=QUICK_TIMEOUT_SEC
            )
            code, output = done.returncode, (done.stdout + done.stderr).strip()
        except subprocess.TimeoutExpired:
            code, output = -1, f"no result after {QUICK_TIMEOUT_SEC:g} s"
        seconds = time.perf_counter() - started
        results = target / "results.json"
        if code == 0 and results.is_file():
            rows = len(json.loads(results.read_text(encoding="utf-8"))["rows"])
            print(f"{name:17s} ok   {seconds:5.1f} s  {rows} rows", flush=True)
        else:
            failures += 1
            tail = (output.splitlines() or ["no output"])[-1][:100]
            print(f"{name:17s} FAIL {seconds:5.1f} s  exit {code}: {tail}", flush=True)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarking", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=("list", "quick"), default="list")
    parser.add_argument("--out-dir", default=None, help="keep the quick pass outputs here (default: a temporary one)")
    args = parser.parse_args(argv)
    if args.command == "list":
        print_drivers()
        return 0
    if args.out_dir:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        return run_quick(Path(args.out_dir))
    with tempfile.TemporaryDirectory(prefix="autkit-bench-quick-") as scratch:
        return run_quick(Path(scratch))


if __name__ == "__main__":
    raise SystemExit(main())
