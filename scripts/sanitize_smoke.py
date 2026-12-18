"""Small Stern / random-GE / desauto runs for the sanitizer lanes.

Run by scripts/sanitize_native.sh from a sanitized tree (`SANITIZE_TREE`).
Low-weight searches use the [[144,12,12]] gross code and collect the first
three weight classes (row store, class retention and dedup paths); desauto
runs on the [[72,12,6]] code. Both are bivariate-bicycle codes with
A = x^3 + y + y^2, B = y^3 + x + x^2. Results at different thread counts must
agree; any sanitizer report fails the lane via the caller's log check.

The ASan lane runs the searches through the sanitized in-process extensions.
TSan-instrumented extensions cannot load into an uninstrumented Python, so the
TSan lane runs the same searches through the sanitized `stern_low_weight` and
`automorphisms` executables.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time

import numpy as np

from autkit.runtime.matrix_runtime_io import read_native_matrix, write_native_matrix

_SEED = 11
_TRIALS = 512
_CLASS_COUNT = 3
_MEMORY_BUDGET_MB = 512


def _shift(l_size: int, m_size: int, dx: int = 0, dy: int = 0) -> np.ndarray:
    x, y = np.divmod(np.arange(l_size * m_size), m_size)
    out = np.zeros((l_size * m_size, l_size * m_size), dtype=np.int8)
    out[((x + dx) % l_size) * m_size + (y + dy) % m_size, np.arange(l_size * m_size)] = 1
    return out


def bivariate_bicycle(l_size: int, m_size: int) -> tuple[np.ndarray, np.ndarray]:
    a = (_shift(l_size, m_size, dx=3) + _shift(l_size, m_size, dy=1) + _shift(l_size, m_size, dy=2)) % 2
    b = (_shift(l_size, m_size, dy=3) + _shift(l_size, m_size, dx=1) + _shift(l_size, m_size, dx=2)) % 2
    return np.hstack((a, b)).astype(np.int8), np.hstack((b.T, a.T)).astype(np.int8)


def _row_set(rows: np.ndarray | None) -> frozenset[bytes]:
    if rows is None:
        return frozenset()
    packed = np.packbits(np.asarray(rows, dtype=np.uint8), axis=1)
    return frozenset(row.tobytes() for row in packed)


def _in_process_low_weight(hx: np.ndarray, method: str, threads: int) -> frozenset[bytes]:
    import autkit

    payload, rows = autkit.find_low_weight_codewords(
        hx,
        low_weight_method=method,
        trials=_TRIALS,
        low_weight_class_count=_CLASS_COUNT,
        low_weight_timeout_sec=0,
        memory_budget_mb=_MEMORY_BUDGET_MB,
        seed=_SEED,
        threads=threads,
    )
    print(
        f"{method:9s} threads={threads:2d} in-process: rows={0 if rows is None else len(rows)} "
        f"weights={payload.get('weight_counts')} effective_threads={payload.get('effective_threads')}",
        flush=True,
    )
    return _row_set(rows)


def _helper_low_weight(
    matrix_path: str, work: str, method: str, threads: int, extra: tuple[str, ...] = ()
) -> frozenset[bytes]:
    tree = os.environ["SANITIZE_TREE"]
    output = os.path.join(work, f"{method}-{threads}.bmat")
    common = ["--seed", str(_SEED), "--threads", str(threads), "--tb", "1", *extra]
    common += ["--max-vectors", "0", "--memory-budget-mb", str(_MEMORY_BUDGET_MB)]
    common += ["--low-weight-class-count", str(_CLASS_COUNT)]
    if method == "stern":
        cmd = [os.path.join(tree, "bin", "stern_low_weight"), "--matrix", matrix_path, "--output", output]
        cmd += ["--seed-count", "0", "--iter-count", str(_TRIALS), *common]
    else:
        cmd = [os.path.join(tree, "bin", "automorphisms"), "--matrix", matrix_path, "--dump-vectors", output]
        cmd += ["--backend", "none", "--lw-mode", "random-ge", "--trials", str(_TRIALS), *common]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed rc={proc.returncode}: {proc.stdout[-500:]} {proc.stderr[-2000:]}")
    rows = read_native_matrix(output)
    print(f"{method:9s} threads={threads:2d} helper: rows={len(rows)}", flush=True)
    return _row_set(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--san", choices=("asan", "tsan"), required=True)
    parser.add_argument("--work", required=True)
    args = parser.parse_args()
    os.makedirs(args.work, exist_ok=True)
    gross_hx, _gross_hz = bivariate_bicycle(12, 6)
    hx, hz = bivariate_bicycle(6, 6)

    thread_counts = (1, 4, 10)
    matrix_path = os.path.join(args.work, "gross_hx.bmat")
    write_native_matrix(matrix_path, gross_hx)
    for method in ("stern", "random-ge"):
        start = time.perf_counter()
        if args.san == "asan":
            results = {t: _in_process_low_weight(gross_hx, method, t) for t in thread_counts}
        else:
            results = {t: _helper_low_weight(matrix_path, args.work, method, t) for t in thread_counts}
        assert len(set(results.values())) == 1, f"{method} rows differ across thread counts"
        print(f"{method:9s} {time.perf_counter() - start:.2f}s", flush=True)

    if args.san == "tsan":
        # The saturation stop decides on the one store the search returns, between the threads' batches.
        for method in ("stern", "random-ge"):
            for threads in thread_counts:
                _helper_low_weight(
                    matrix_path, args.work, method, threads, ("--saturation-target", "0.01", "--stab-trials", "40")
                )
        # Seed streams and CC walks keep their own stores and merge them at every round's barrier: the rows repeat on
        # every thread count.
        for lane in (("--seed-count", "3"), ("--cc-walk",)):
            extra = ("--saturation-target", "0.01", "--stab-trials", "40", *lane)
            rounds = {t: _helper_low_weight(matrix_path, args.work, "stern", t, extra) for t in thread_counts}
            assert len(set(rounds.values())) == 1, f"stern {lane} rows differ across thread counts"
        # Leon desauto is single-threaded.
        print("sanitize_smoke: ok")
        return
    import autkit

    order = None
    for threads in (1, 4):
        result = autkit.find_code_automorphisms(
            {"hx": hx, "hz": hz},
            kind="css",
            backend="desauto",
            low_weight_method="random-ge",
            trials=64,
            seed=_SEED,
            threads=threads,
            tmp_dir=args.work,
        )
        desauto = str(result["raw"].get("desauto_resolved_path", ""))
        assert desauto.startswith(os.environ["SANITIZE_TREE"]), desauto
        got = result["automorphisms"]["order"]
        print(f"desauto  threads={threads:2d}: order={got} scope={result['automorphisms'].get('group_scope')}")
        assert order is None or got == order, (order, got)
        order = got
    print("sanitize_smoke: ok")


if __name__ == "__main__":
    main()
