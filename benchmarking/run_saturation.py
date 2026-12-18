"""Saturate the lightest codeword class of each code in a selected code-table dataset.

Datasets (benchmarking/datasets/codetables_selected): gf2_clean, 166 half-rate
binary codes, and qecc_k0, 253 [[n,0]] stabilizer codes searched in [X|Z].
Methods: stern, random-ge and random-ge-cc (random-GE with the CC1 walk).

Each (code, method) job searches with one worker until its lightest class is
saturated (the one-more test falls below --saturation-target and each row was
found saturationMinHits times) or until --seconds. Up to --jobs jobs run at
once, by increasing n. Each job writes <output>/<code>-<method>.json; finished
jobs are skipped, so an interrupted run resumes. summarize_saturation turns the
directory into a per-code table.

    python -m benchmarking.run_saturation --dataset gf2_clean --codes n7k3 n24k12 --seconds 60 --output runs/sat
    python -m benchmarking.summarize_saturation runs/sat
"""

from __future__ import annotations

import argparse
import os
import time
import traceback
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autkit.automorphism.automorphism_finder import find_low_weight_codewords
from benchmarking import _common
from benchmarking._common import DATASETS, read_dataset

# Each method's low-weight method and the parameters that select it.
SAMPLERS: dict[str, tuple[str, dict[str, object]]] = {
    "stern": ("stern", {}),
    "random-ge": ("random-ge", {}),
    "random-ge-cc": ("random-ge", {"geUpdate": "cc1"}),
}
METHODS = tuple(SAMPLERS)
# Evaluations (Stern), trials (random-GE) or walk steps (GE+CC) between saturationTarget checks.
CHECK_TRIALS = {"stern": 1000, "random-ge": 1000, "random-ge-cc": 100000}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory of per-job JSON records")
    parser.add_argument("--seconds", type=float, default=3600.0, help="time cap per job, in seconds")
    parser.add_argument("--saturation-target", type=float, default=0.01, help="one-more threshold of the stop")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--codes", nargs="+", help="only these codes, such as n24k12")
    parser.add_argument("--min-n", type=int, default=0, help="only codes with at least this length")
    parser.add_argument("--jobs", type=int, default=10, help="jobs run at once, one worker each")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    dataset = sorted(read_dataset(args.dataset), key=lambda code: (code["n"], code["k"]))
    codes = [code for code in dataset if (args.codes is None or code["code"] in args.codes) and code["n"] >= args.min_n]
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (code, method)
        for code in codes
        for method in args.methods
        if not _job_path(args.output, code["code"], method).exists()
    ]
    print(f"{len(jobs)} jobs to run ({len(codes) * len(args.methods) - len(jobs)} already done)", flush=True)
    started = time.perf_counter()
    # Spawned workers: forking a process that runs native threads can deadlock the child.
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {
            pool.submit(_run_job, args.dataset, code, method, args.seconds, args.saturation_target, args.seed): (
                code["code"],
                method,
            )
            for code, method in jobs
        }
        for done, future in enumerate(as_completed(futures), start=1):
            name, method = futures[future]
            record = future.result()
            _common.write_json(_job_path(args.output, name, method), record)
            print(
                f"[{done}/{len(jobs)} {time.perf_counter() - started:7.0f}s] {name} {method}: {record['stop_reason']} "
                f"w1={record['w1']} u1={record['u1']} in {record['seconds'] or 0:.1f}s",
                flush=True,
            )
    return 0


def search(matrix: np.ndarray, *, method: str, tb: int, seconds: float, saturation_target: float, seed: int) -> dict:
    """Run one method to its saturationTarget stop on a binary GF(2) (tb=1) or [X|Z] (tb=2) matrix."""
    low_weight_method, sampler = SAMPLERS[method]
    params: dict[str, object] = {"saturationTarget": saturation_target, **sampler}
    if method == "stern":
        params |= {"rankAwareExit": False, "includeBasisRows": True}
    payload, _vectors = find_low_weight_codewords(
        matrix,
        low_weight_method=low_weight_method,
        trials=None,
        stab_target=0,
        stab_trials=CHECK_TRIALS[method],
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=seconds,
        low_weight_class_count=1,
        low_weight_params=params,
        tb=tb,
        seed=seed,
        threads=1,
        decompose=False,
        timeout_sec=None,
        engine_options={} if method == "stern" else {"fixed_duration": True},
    )
    unique = {
        int(weight): int(count) for weight, count in (payload.get("weight_counts") or {}).items() if int(weight) > 0
    }
    occurrences = payload.get("occurrence_weight_counts") or {}
    w1 = min(unique) if unique else None
    return {
        "stop_reason": str(payload.get("low_weight_stop_reason", "unknown")),
        "w1": w1,
        "u1": unique.get(w1) if w1 else None,
        "hits": int(occurrences.get(str(w1), 0)) if w1 else 0,
        "steps": int(payload.get("low_weight_trials_done", 0) or 0),
        "seconds": payload.get("native_search_sec"),
        "missing_estimate": payload.get("missing_estimate"),
        "native_method": str(payload.get("method", "")),
    }


def _run_job(dataset: str, code: dict, method: str, seconds: float, saturation_target: float, seed: int) -> dict:
    record = {
        "dataset": dataset,
        "code": code["code"],
        "n": code["n"],
        "k": code["k"],
        "method": method,
        "saturation_target": saturation_target,
        "time_cap_sec": seconds,
        "seed": seed,
        "threads": 1,
        "load_start": [round(value, 2) for value in os.getloadavg()],
    }
    tb = 1 if dataset == "gf2_clean" else 2
    try:
        found = search(
            code["matrix"], method=method, tb=tb, seconds=seconds, saturation_target=saturation_target, seed=seed
        )
        # The host record (commit, CPU, cores, load when the job ends) beside the load when it started.
        return record | found | {"host": _common.host_info()}
    except Exception:  # record the failure and keep the other jobs running
        return record | {
            "stop_reason": "error",
            "error": traceback.format_exc(),
            "w1": None,
            "u1": None,
            "seconds": None,
        }


def _job_path(directory: Path, code: str, method: str) -> Path:
    return directory / f"{code}-{method}.json"


if __name__ == "__main__":
    raise SystemExit(main())
