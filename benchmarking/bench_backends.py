"""Exact backends (Desauto, Traces, dense nauty) on the code panel, for each row feed.

A cell is one (code, backend, feed): feed "none" gives the backend the
defining rows alone, "random-ge" and "stern" add the rows a codeword search
finds. Each cell records the median time over --repeats, the group order,
its scope and the status. A certified order must equal the panel's full
reference order, or be a multiple of an uncertified one. Four small quantum
codes also get a two-block control whose order is checked by exhaustive
search. Errors and wrong orders fail the run; timeouts alone do not.

--tier picks the panel (each tier includes the smaller ones), --code and
--family pick codes by name. --isolate runs every call in a fresh process
and records peak memory. --budget-sweep tries search cutoffs of 0.1, 1, 5
and 15 s and a stability stop on the search feeds.

    python -m benchmarking.bench_backends --code hamming_7_4 --threads 1
    python -m benchmarking.bench_backends --tier small
"""

from __future__ import annotations

import argparse
import multiprocessing
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

import autkit

# Shared defaults have no public export.
from autkit._defaults import DEFAULT_SEED
from benchmarking._common import (
    FAMILIES,
    _split_symp,
    TIERS,
    aut_summary,
    budget_sweep,
    code_params,
    host_info,
    markdown_table,
    median,
    out_dir,
    proved,
    reference_ok,
    search_rank,
    select,
    timed,
    warm_up,
    write_csv,
    write_json,
)

BACKENDS = ("desauto", "traces", "nauty")
FEEDS = ("none", "random-ge", "stern")
DUALITY_CONTROLS = ("css_4_2_2", "css_4_2_2_s0", "steane_7_1_3", "five_qubit_5_1_3")
TWO_BLOCK = "duality"
"""The `kind` row identifier of the two-block control rows (`search_encoding="two_block"` on the code's own
kind); the summary tables display it as "two-block control"."""
COLUMNS = ["code", "kind", "backend", "feed", "status", "order", "known_order", "group_scope", "median_sec", "ok"]
SWEEP_COLUMNS = ["sweep_budget", "sweep_calls", "sweep_total_sec"]
RSS_COLUMNS = ["parent_mb", "child_mb"]


def _peak_mb(who: int) -> float:
    """Peak resident memory in MiB of this process or its finished children (`ru_maxrss` units differ by OS)."""
    peak = resource.getrusage(who).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def _call(code_input: Any, n: int, kwargs: dict) -> tuple[dict, float]:
    """One timed facade call on a loaded code of length `n` (`kwargs` holds the kind), after the route's warm-up on
    another code (`_common.warm_up`, once per option set and process)."""
    warm_up(n, **kwargs)
    result, seconds = timed(autkit.find_code_automorphisms, code_input, **kwargs)
    return aut_summary(result), seconds


def _isolated_call(code_input: Any, n: int, kwargs: dict) -> tuple[dict, float, float, float]:
    """`_call` in a fresh process, plus the peak memory of this process and of its helper processes.

    The helper figure is 0 when the call stays in process: Desauto's in-process
    solver and a native stage up to `IN_PROCESS_EXACT_MAX_DEGREE` columns spawn
    no helper.
    """
    summary, seconds = _call(code_input, n, kwargs)
    return summary, seconds, _peak_mb(resource.RUSAGE_SELF), _peak_mb(resource.RUSAGE_CHILDREN)


def two_block_order(code) -> int:
    """Exact order of the two-block SWAP+H action by exhaustive search (small codes only).

    A candidate is a qubit permutation with an X/Z exchange on a subset of
    qubits; it is an automorphism when it maps every basis row into the
    stabilizer rowspace.
    """
    import itertools

    loaded = code.load()
    s_symp = (_split_symp(*loaded) if code.kind == "css" else np.asarray(loaded)).astype(np.int64) & 1
    n = s_symp.shape[1] // 2
    basis = s_symp
    words = {
        tuple(int(bit) for bit in (np.asarray(mask) @ s_symp) % 2)
        for mask in itertools.product((0, 1), repeat=len(s_symp))
    }
    order = 0
    for perm in itertools.permutations(range(n)):
        for mask in range(1 << n):
            image = np.zeros_like(basis)
            for q in range(n):
                x, z = basis[:, q], basis[:, n + q]
                if mask >> q & 1:
                    x, z = z, x
                image[:, perm[q]], image[:, n + perm[q]] = x, z
            order += all(tuple(row) in words for row in image.tolist())
    return order


def run_cell(
    code,
    backend: str,
    feed: str | None,
    *,
    repeats: int,
    seed: int,
    threads: int,
    timeout: float,
    isolate: bool,
    kind: str | None = None,
) -> dict:
    """Run one (code, backend, feed) cell `repeats` times; keep a result, the median time and peak memory.

    The kept result is the first repeat whose status is not `ok` (a timeout
    shows), else the last; an exception drops the summaries and records the
    error.

    `kind=TWO_BLOCK` runs the two-block control (`search_encoding="two_block"`
    on the code's own kind); its order is compared with the exhaustive
    order, not with the known one.
    """
    kind = kind or code.kind
    kwargs: dict = {"kind": code.kind, "backend": backend, "seed": seed, "threads": threads}
    if kind == TWO_BLOCK:
        kwargs["search_encoding"] = "two_block"
    if feed is not None:
        kwargs["low_weight_method"] = feed
    kwargs["timeout_sec"] = timeout
    code_input, n = code.load(), code_params(code)[0]
    times, summaries, error, memory = [], [], "", {}
    for _ in range(repeats):
        try:
            if isolate:
                with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
                    summary, seconds, parent, child = pool.submit(_isolated_call, code_input, n, kwargs).result()
                memory = {
                    "parent_mb": max(parent, memory.get("parent_mb", 0.0)),
                    "child_mb": max(child, memory.get("child_mb", 0.0)),
                }
            else:
                summary, seconds = _call(code_input, n, kwargs)
        except Exception as exc:  # noqa: BLE001 - keep failed cells in the table
            error = f"{type(exc).__name__}: {exc}"[:200]
            break
        summaries.append(summary)
        times.append(seconds)
    summary = {} if error else next((s for s in summaries if s.get("status") != "ok"), summaries[-1])
    known = code.order if kind == code.kind else None
    certified_orders = {s.get("order") for s in summaries if proved(s)}
    ok = (
        not error
        and bool(summaries)
        and all(_reference_ok(s, code, kind) for s in summaries)
        and len(certified_orders) <= 1
    )
    exhaustive = two_block_order(code) if kind == TWO_BLOCK else None
    if exhaustive is not None:
        ok = ok and all(s.get("order") == exhaustive for s in summaries)
    ok_times = [t for s, t in zip(summaries, times, strict=True) if s.get("status") == "ok"]
    return {
        **_cell_identity(code, backend, feed, kind),
        **summary,
        "known_order": known,
        "known_scope": code.order_scope if known is not None else None,
        "exhaustive_order": exhaustive,
        "median_sec": median(ok_times) if ok_times else median(times),
        **memory,
        "ok": ok,
        "error": error,
    }


def _cell_identity(code, backend: str, feed: str | None, kind: str) -> dict:
    n, k = code_params(code)
    return {
        "code": code.name,
        "tier": code.tier,
        "family": code.family,
        "kind": kind,
        "n": n,
        "k": k,
        "rank": search_rank(code),
        "backend": backend,
        "feed": feed or "-",
    }


def _reference_ok(summary: dict, code, kind: str) -> bool:
    """A proved group of the code's own kind (`_common.proved`) must match its reference order."""
    known = code.order if kind == code.kind else None
    return not (proved(summary) and not reference_ok(summary.get("order"), known, code.order_scope))


def sweep_cell(code, backend: str, feed: str, *, seed: int, threads: int, exact_sec: float) -> dict:
    """Budget sweep (`_common.budget_sweep`) of one (code, backend, search feed) cell."""
    kwargs = {"kind": code.kind, "backend": backend, "seed": seed, "threads": threads, "low_weight_method": feed}
    code_input, n = code.load(), code_params(code)[0]

    def call(options: dict) -> tuple[dict, float, None]:
        merged = {**kwargs, **options}
        base_lw = kwargs.get("low_weight_params")
        opt_lw = options.get("low_weight_params")
        if isinstance(base_lw, dict) and isinstance(opt_lw, dict):
            merged["low_weight_params"] = {**base_lw, **opt_lw}
        return (*_call(code_input, n, merged), None)

    error, fields = "", {}
    try:
        fields, _ = budget_sweep(call, exact_sec=exact_sec)
    except Exception as exc:  # noqa: BLE001 - keep failed cells in the table
        error = f"{type(exc).__name__}: {exc}"[:200]
    known = code.order
    return {
        **_cell_identity(code, backend, feed, code.kind),
        **fields,
        "known_order": known,
        "known_scope": code.order_scope if known is not None else None,
        "median_sec": fields.get("sweep_sec"),
        "ok": not error and bool(fields.get("sweep_consistent")) and _reference_ok(fields, code, code.kind),
        "error": error,
    }


def _failure(row: dict[str, object]) -> str:
    """The console tail of a cell: empty when it passed, else `FAIL` and its error."""
    if row["ok"]:
        return ""
    return f"  FAIL {row['error']}" if row.get("error") else "  FAIL"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", default="small", choices=(*TIERS, "all"))
    parser.add_argument("--only-tier", action="store_true", help="run the codes of --tier alone, not the tiers below")
    parser.add_argument("--code", action="append", default=[], help="restrict to named panel codes (repeatable)")
    parser.add_argument(
        "--family", action="append", default=[], choices=sorted(FAMILIES), help="add a corpus family (repeatable)"
    )
    parser.add_argument("--backends", default=",".join(BACKENDS), help="comma-separated exact backends")
    parser.add_argument("--feeds", default=",".join(FEEDS), help="comma-separated feeds")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=0, help="worker threads; 0 = available CPUs")
    parser.add_argument("--timeout-sec", type=float, default=300.0, help="per-call deadline of every cell")
    parser.add_argument("--isolate", action="store_true", help="fresh process per call; adds peak memory")
    parser.add_argument(
        "--budget-sweep",
        action="store_true",
        help="sweep the codeword-search budget on the search feeds; --timeout-sec is then the exact-stage allowance",
    )
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/backends_<stamp>")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.budget_sweep and (args.isolate or args.repeats != 1):
        parser.error("--budget-sweep runs each step once in process (no --isolate or --repeats)")

    rows = []
    backends = [token for token in args.backends.split(",") if token]
    feeds = [token for token in args.feeds.split(",") if token]
    if set(backends) - set(BACKENDS) or set(feeds) - set(FEEDS) or not backends or not feeds:
        parser.error(f"--backends takes {', '.join(BACKENDS)}; --feeds takes {', '.join(FEEDS)}")
    if args.budget_sweep:
        feeds = [feed for feed in feeds if feed != "none"]
        if not feeds:
            parser.error("--budget-sweep needs a search feed (random-ge or stern)")
    for code in select(args.tier, args.code, args.family, only=args.only_tier):
        if args.budget_sweep:
            for backend in backends:
                for feed in feeds:
                    row = sweep_cell(
                        code, backend, feed, seed=args.seed, threads=args.threads, exact_sec=args.timeout_sec
                    )
                    rows.append(row)
                    print(
                        f"{code.name:18s} {backend:9s} {feed:9s} order={row.get('order')!s:>10s} "
                        f"{row.get('group_scope')!s:15s} budget={row.get('sweep_budget')!s:6s} "
                        f"{row['median_sec'] or 0:8.3f}s{_failure(row)}",
                        flush=True,
                    )
            continue
        cells = [(backend, feed, None) for backend in backends for feed in feeds]
        if code.name in DUALITY_CONTROLS:
            cells.append(("desauto", None, TWO_BLOCK))
        for backend, feed, kind in cells:
            row = run_cell(
                code,
                backend,
                feed,
                repeats=args.repeats,
                seed=args.seed,
                threads=args.threads,
                timeout=args.timeout_sec,
                isolate=args.isolate,
                kind=kind,
            )
            rows.append(row)
            print(
                f"{code.name:18s} {row['kind']:9s} {backend:9s} {row['feed']:9s} order={row.get('order')!s:>10s} "
                f"{row.get('group_scope')!s:15s} {row['median_sec'] or 0:8.3f}s{_failure(row)}",
                flush=True,
            )

    directory = out_dir(args.out_dir, "backends")
    write_json(directory / "results.json", {"host": host_info(), "settings": vars(args), "rows": rows})
    write_csv(directory / "results.csv", rows)
    (directory / "summary.md").write_text(
        markdown_table(
            rows, COLUMNS + (RSS_COLUMNS if args.isolate else []) + (SWEEP_COLUMNS if args.budget_sweep else [])
        ),
        encoding="utf-8",
    )
    print(f"results: {directory}")
    return 0 if all(row["ok"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
