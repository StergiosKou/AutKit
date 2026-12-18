"""Time for each codeword-search profile to recover the two lightest classes C1 and C2.

Profiles: random-GE and Stern, each with uniform elimination or the CC1 walk.
Each call searches the code's whole search matrix (the tripled Pauli support
of a quantum code) for --timeout-sec, with direct-sum decomposition and exact
completion off, and stamps each row when it is found. Exact enumeration up to
--exact-max-rank supplies the reference classes; --search-above-exact also
searches higher ranks, without a reference.

Rows report per profile the median time to the first C1 word (to_min_sec)
and to all of C1 (to_complete_sec), the recovered fractions of C1 and C2, and
the seeds that recovered each class whole. api_sec is the public call and
native_search_sec the C++ search inside it; both are wall-clock medians over
the seeds. A failed call, a weight below the reference minimum or a count
above the enumerated class size fails the run.

    python -m benchmarking.bench_low_weight --code hamming_7_4 --seeds 1 --timeout-sec 0.2
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from autkit import find_low_weight_codewords
from autkit._linalg.gf2_factor import GF2RowSpace  # No public GF(2) rowspace API.
from benchmarking._common import (
    FAMILIES,
    TIERS,
    code_params,
    host_info,
    markdown_table,
    median,
    out_dir,
    search_rank,
    select,
    timed,
    write_csv,
    write_json,
)

# Profile name -> (low_weight_method, low_weight_params).
PROFILES = {
    "random-ge": ("random-ge", None),
    "stern": ("stern", None),
    "random-ge+cc1": ("random-ge", {"geUpdate": "cc1"}),
    "stern+cc1": ("stern", {"geUpdate": "cc1"}),
}
SEARCH_OPTIONS = {"decompose": False, "completion_mode": "off", "low_weight_class_count": 2}
COLUMNS = [
    "code",
    "method",
    "true_min",
    "true_count",
    "seeds_at_min",
    "api_sec",
    "native_search_sec",
    "to_min_sec",
    "to_complete_sec",
    "completeness",
    "c2_weight",
    "c2_count",
    "c2_completeness",
    "ok",
]


def weights(rows: np.ndarray, tb: int) -> np.ndarray:
    """Hamming weight (tb=1) or block support (tb>1: qubits with a nonzero block coordinate) of each row."""
    rows = np.asarray(rows, dtype=np.uint8) & 1
    if tb == 1:
        return rows.sum(axis=1, dtype=np.int64)
    return np.bitwise_or.reduce(rows.reshape(len(rows), tb, -1), axis=1).sum(axis=1, dtype=np.int64)


def truth(matrix: np.ndarray, tb: int, max_rank: int) -> list[tuple[int, int]] | None:
    """Exact `[(weight, count), ...]` of the two lowest nonzero classes, or `None` at rank zero or above `max_rank`."""
    if tb == 3:  # the X+Z block is determined by [X|Z]: enumerate the narrower matrix
        matrix, tb = np.asarray(matrix)[:, : 2 * (np.asarray(matrix).shape[1] // 3)], 2
    basis = np.asarray(GF2RowSpace(np.asarray(matrix, dtype=np.uint8) & 1).basis, dtype=np.uint8)
    rank = len(basis)
    if rank == 0 or rank > max_rank:
        return None
    low_bits = min(rank, 16)
    combos = ((np.arange(1 << low_bits)[:, None] >> np.arange(low_bits)) & 1).astype(np.uint8)
    low = (combos @ basis[:low_bits]) % 2
    counts = np.zeros(basis.shape[1] + 1, dtype=np.int64)
    for high in range(1 << (rank - low_bits)):
        bits = ((high >> np.arange(rank - low_bits)) & 1).astype(np.uint8)
        words = low ^ ((bits @ basis[low_bits:]) % 2).astype(np.uint8)
        counts += np.bincount(weights(words, tb), minlength=len(counts))
    return [(int(w), int(counts[w])) for w in np.flatnonzero(counts[1:]) + 1][:2]


def _timelines(payload: dict) -> list[dict]:
    return payload.get("search_timelines") or [payload.get("search_timeline") or {}]


def timeline_times(payload: dict, true_min: int | None, true_count: int | None) -> tuple[float | None, float | None]:
    """Seconds to the first minimum-weight word and until one store holds the whole class (its last insert).

    A search with several stores (Stern worker threads or CC1 walks) publishes
    one timeline per store, all measured from the same search start; the
    earliest store counts. A timeline that is not `recall_eligible` stamped
    its rows when a round's streams merged, not when they were found (Stern on
    several threads), so it gives no time; a Stern+CC1 search keeps none.
    """
    timelines = _timelines(payload)
    if true_min is None:
        return None, None
    to_min, complete = [], []
    for timeline in timelines:
        if timeline.get("recall_eligible") is False:
            continue
        first = (timeline.get("first_retained_by_weight") or {}).get(str(true_min))
        if first:
            to_min.append(first["t_ns"] / 1e9)
        last = (timeline.get("last_retained_by_weight") or {}).get(str(true_min))
        if last and last["count"] >= true_count:
            complete.append(last["t_ns"] / 1e9)
    return min(to_min, default=None), min(complete, default=None)


def native_counts(payload: dict, rows: np.ndarray | None, tb: int) -> tuple[dict[int, int], int]:
    """Per-weight row counts of the native search and the number of rows added after it.

    Without added rows the returned rows are the native ones. Otherwise the
    largest final count over the timelines (one per store) is used, a lower
    bound on the native union.
    """
    added = int(payload.get("low_weight_rows_from_completion") or 0)
    if not added:
        w = weights(rows, tb) if rows is not None and len(rows) else np.zeros(0, dtype=int)
        values, counts = np.unique(w[w > 0], return_counts=True)
        return dict(zip(values.tolist(), counts.tolist(), strict=True)), 0
    native: dict[int, int] = {}
    for timeline in _timelines(payload):
        samples = timeline.get("samples") or []
        for weight, count in (samples[-1]["class_counts"] if samples else {}).items():
            native[int(weight)] = max(native.get(int(weight), 0), int(count))
    return native, added


def run_method(matrix, tb, profile, seeds, *, threads, timeout, classes) -> dict:
    """Search once per seed; summarise time to C1 and the native completeness of C1 and C2."""
    method, params = PROFILES[profile]
    (true_min, true_count), (c2_weight, c2_count) = ((classes or []) + [(None, None)] * 2)[:2]
    at_min, to_min, to_complete, completeness, c2_completeness, minima, added = 0, [], [], [], [], [], 0
    samples = []
    own_counts, own_times = [], []  # words at, and seconds to, each seed's own minimum
    for seed in seeds:
        previous = os.environ.get("AUTKIT_LW_TIMELINE")
        os.environ["AUTKIT_LW_TIMELINE"] = "1"
        try:
            (payload, rows), api_sec = timed(
                find_low_weight_codewords,
                matrix,
                low_weight_method=method,
                low_weight_params=params,
                **SEARCH_OPTIONS,
                low_weight_timeout_sec=timeout,
                timeout_sec=None,  # No whole-call deadline.
                tb=tb,
                seed=seed,
                threads=threads,
            )
        finally:
            if previous is None:
                os.environ.pop("AUTKIT_LW_TIMELINE", None)
            else:
                os.environ["AUTKIT_LW_TIMELINE"] = previous
        samples.append(
            {
                "seed": seed,
                "api_sec": api_sec,
                "native_search_sec": payload.get("native_search_sec"),
                "status": payload.get("status"),
                "stop": payload.get("low_weight_stop_reason"),
            }
        )
        counts, extra = native_counts(payload, rows, tb)
        added += extra
        low = min(counts, default=None)
        minima.append(low)
        if low is not None:
            own_counts.append((low, counts[low]))
            own_times.append(timeline_times(payload, low, counts[low])[0])
        first, complete = timeline_times(payload, true_min, true_count)
        to_min.append(first)
        to_complete.append(complete)
        if true_min is not None:
            at_min += low == true_min
            completeness.append(counts.get(true_min, 0) / true_count)
        if c2_weight is not None:
            c2_completeness.append(counts.get(c2_weight, 0) / c2_count)
    below = true_min is not None and any(m is not None and m < true_min for m in minima)
    found_min = min((m for m in minima if m is not None), default=None)
    return {
        "method": profile,
        "timing_samples": samples,
        "api_sec": median(sample["api_sec"] for sample in samples),
        "native_search_sec": (
            median(sample["native_search_sec"] for sample in samples)
            if all(sample["native_search_sec"] is not None for sample in samples)
            else None
        ),
        "true_min": true_min,
        "true_count": true_count,
        "found_min": found_min,
        "seeds": len(seeds),
        "seeds_at_min": at_min if true_min is not None else None,
        "to_min_sec": median(to_min),
        "to_min_seeds": sum(t is not None for t in to_min),
        "to_complete_sec": median(to_complete),
        "to_complete_seeds": sum(t is not None for t in to_complete),
        "completeness": median(completeness),
        "seeds_full": sum(c == 1.0 for c in completeness) if true_min is not None else None,
        "c2_weight": c2_weight,
        "c2_count": c2_count,
        "c2_completeness": median(c2_completeness),
        "c2_seeds_full": sum(c == 1.0 for c in c2_completeness) if c2_weight is not None else None,
        "rows_added_after_search": added,
        "found_min_count": median(c for m, c in own_counts if m == found_min) if own_counts else None,
        "to_found_min_sec": median(own_times),
        "ok": all(sample["status"] == "ok" for sample in samples)
        and not below
        and all(fraction <= 1.0 for fraction in (*completeness, *c2_completeness)),
    }


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3g}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", default="small", choices=(*TIERS, "all"))
    parser.add_argument("--code", action="append", default=[], help="restrict to named panel codes (repeatable)")
    parser.add_argument(
        "--family", action="append", default=[], choices=sorted(FAMILIES), help="add a corpus family (repeatable)"
    )
    parser.add_argument("--seeds", default="1,7,19", help="comma-separated seeds")
    parser.add_argument("--methods", default=",".join(PROFILES), help="comma-separated profiles")
    parser.add_argument("--threads", type=int, default=1, help="worker threads per call (default 1)")
    parser.add_argument("--timeout-sec", type=float, default=2.0, help="search time per call")
    parser.add_argument("--exact-max-rank", type=int, default=24, help="largest rank enumerated exactly for truth")
    parser.add_argument(
        "--search-above-exact",
        action="store_true",
        help="search higher ranks without reference classes",
    )
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/low_weight_<stamp>")
    args = parser.parse_args(argv)
    seeds = [int(token) for token in args.seeds.split(",") if token.strip()]
    if not seeds:
        parser.error("--seeds is empty")
    methods = [token.strip() for token in args.methods.split(",") if token.strip()]
    if not methods or set(methods) - set(PROFILES):
        parser.error(f"--methods takes profiles from {', '.join(PROFILES)}")

    rows = []
    for code in select(args.tier, args.code, args.family):
        matrix, tb = code.search_matrix()
        classes = truth(matrix, tb, args.exact_max_rank)
        n, k = code_params(code)
        base = {"code": code.name, "tier": code.tier, "family": code.family, "n": n, "k": k}
        if classes is None and not (args.search_above_exact and search_rank(code)):
            # No exact classes to measure against: record the code, skip the search.
            rows.append({**base, "rank": search_rank(code), "method": None, "true_min": None, "ok": True})
            reason = "rank 0" if rows[-1]["rank"] == 0 else f"rank {rows[-1]['rank']} > --exact-max-rank"
            print(f"{code.name:18s} {reason}: not searched", flush=True)
            continue
        for method in methods:
            row = {
                **base,
                **run_method(
                    matrix, tb, method, seeds, threads=args.threads, timeout=args.timeout_sec, classes=classes
                ),
            }
            rows.append(row)
            print(
                f"{code.name:18s} {method:13s} min={row['found_min']} (true {row['true_min']}) "
                f"count={row['found_min_count']} api_s={_fmt(row['api_sec'])} "
                f"cpp_search_s={_fmt(row['native_search_sec'])} "
                f"to_min={_fmt(row['to_min_sec'])}s to_complete={_fmt(row['to_complete_sec'])}s "
                f"C1={_fmt(row['completeness'])} C2={_fmt(row['c2_completeness'])}{'' if row['ok'] else '  FAIL'}",
                flush=True,
            )

    directory = out_dir(args.out_dir, "low_weight")
    write_json(
        directory / "results.json", {"host": host_info(), "settings": {**vars(args), **SEARCH_OPTIONS}, "rows": rows}
    )
    write_csv(directory / "results.csv", rows)
    (directory / "summary.md").write_text(markdown_table(rows, COLUMNS), encoding="utf-8")
    print(f"results: {directory}")
    return 0 if all(row["ok"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
