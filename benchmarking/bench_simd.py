"""Packed GF(2) kernels (XOR, popcount, fused) on each SIMD backend.

Compiles simd_kernels_bench.cpp with native architecture flags (needs a C++
compiler, $CXX or c++), then runs the scalar backend, automatic dispatch and
the host's explicit backend (avx2, avx512 or neon) in separate processes,
reversing the backend order on alternate repeats. Reports the median
nanoseconds per call, the spread (max - min) / median and the speedup over
scalar. The run fails when a digest differs between repeats or backends.

    python -m benchmarking.bench_simd --widths 1,8 --iterations 1000 --repeats 1
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from benchmarking._common import REPO_ROOT, host_info, markdown_table, median, out_dir, write_csv, write_json

OPERATIONS = ("xor", "count", "or_count", "fused", "pauli_fused", "block2", "block3", "ham2", "ham3")
SOURCE = REPO_ROOT / "benchmarking" / "simd_kernels_bench.cpp"


def build(target: Path) -> list[str]:
    """Compile the kernel driver; return the compiler command."""
    compiler = shlex.split(os.environ.get("CXX") or "c++")
    flags = subprocess.check_output(
        ["bash", "scripts/native_arch_flags.sh", *compiler], cwd=REPO_ROOT, text=True
    ).split()
    command = [*compiler, "-O3", "-std=c++17", *flags, "-Isrc/cpp/core", str(SOURCE), "-o", str(target)]
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--widths",
        default="1,2,3,4,7,8,9,15,16,17,31,32,33,64,128",
        help="comma-separated 64-bit words per block (1 to 65536)",
    )
    parser.add_argument("--iterations", type=int, default=2_000_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/simd_<stamp>")
    args = parser.parse_args(argv)
    widths = [int(token) for token in args.widths.split(",") if token.strip()]
    if not widths or min(widths) < 1 or max(widths) > 65536 or len(widths) != len(set(widths)):
        parser.error("widths must be distinct word counts from 1 to 65536")
    if args.iterations < 1 or args.repeats < 1:
        parser.error("iterations and repeats must be positive")
    with tempfile.TemporaryDirectory(prefix="autkit-simd-") as scratch:
        binary = Path(scratch) / "kernels"
        command = build(binary)
        listed = subprocess.check_output([str(binary), "--list-backends"], text=True).strip()
        backends = [token for token in listed.split(",") if token]
        samples: dict[tuple[str, int, str], list[float]] = {}
        digests: dict[tuple[str, int], set[int]] = {}
        for operation in OPERATIONS:
            for words in widths:
                for repeat in range(args.repeats):
                    for backend in backends if repeat % 2 == 0 else backends[::-1]:
                        output = subprocess.run(
                            [str(binary), operation, backend, str(words), str(args.iterations)],
                            check=True,
                            capture_output=True,
                            text=True,
                        ).stdout
                        payload = json.loads(output)
                        samples.setdefault((operation, words, backend), []).append(float(payload["ns"]))
                        digests.setdefault((operation, words), set()).add(int(payload["digest"]))

    rows = []
    for operation in OPERATIONS:
        for words in widths:
            row = {"operation": operation, "words": words, "digest_ok": len(digests[(operation, words)]) == 1}
            for backend in backends:
                values = samples[(operation, words, backend)]
                row[f"{backend}_ns"] = median(values)
                row[f"{backend}_spread"] = (max(values) - min(values)) / row[f"{backend}_ns"]
            for backend in backends[1:]:
                row[f"{backend}_speedup"] = row["scalar_ns"] / row[f"{backend}_ns"]
            rows.append(row)
            print(
                f"{operation:11s} words={words:<4d} "
                + " ".join(f"{b}={row[f'{b}_ns']:.2f}ns" for b in backends)
                + ("" if row["digest_ok"] else "  DIGEST MISMATCH"),
                flush=True,
            )

    directory = out_dir(args.out_dir, "simd")
    settings = {**vars(args), "backends": backends, "compile": command}
    write_json(directory / "results.json", {"host": host_info(), "settings": settings, "rows": rows})
    write_csv(directory / "results.csv", rows)
    columns = [
        "operation",
        "words",
        *(f"{b}_ns" for b in backends),
        *(f"{b}_spread" for b in backends),
        *(f"{b}_speedup" for b in backends[1:]),
    ]
    (directory / "summary.md").write_text(markdown_table(rows, columns), encoding="utf-8")
    print(f"results: {directory}")
    return 0 if all(row["digest_ok"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
