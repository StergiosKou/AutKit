"""Quantum code-table automorphism orders against Magma's, optionally with logical gates.

Uses tripled QPCM searches.
--corpus qecc-k0 runs the tracked [[n,0]] tables (n up to 255), compared with Magma where it has the label.
--timeout-sec 0 calls with no timer, so a search ends at its own stop (certification or saturation);
--isolate-sec runs each code in its own process group, killed after that many seconds ("did-not-finish").
--max-n 0 selects all reference labels.
--verify checks generators and orders through SymPy.
--logical adds logical-group analysis; --budget-sweep varies search budgets.
--corpus gate-panel checks the 298 codes of reference/benchmarks/codetable_gates.csv.

Rows record the Magma order, AutKit's order and scope, the call time and
whether they agree; a label that repeats another label's matrix names it in
alias_of and is counted once in the totals.

    python -m benchmarking.bench_quantum_codetables --max-n 5 --verify
    python -m benchmarking.bench_quantum_codetables --corpus gate-panel --max-n 28 --logical --no-decompose
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time

import numpy as np

import autkit

# Shared defaults have no public export.
from autkit._defaults import DEFAULT_SEED
from benchmarking._common import (
    CODETABLE_PROFILES,
    REPO_ROOT,
    aut_summary,
    budget_sweep,
    distinct_quantum_rows,
    quantum_fixtures,
    load_code,
    host_info,
    kill_process_group,
    markdown_table,
    out_dir,
    qpcm,
    read_dataset,
    resolve_codetable_profile,
    timed,
    verify_matrix_group,
    warm_up,
    write_csv,
    write_json,
)

REFERENCE = REPO_ROOT / "benchmarking" / "reference" / "magma_codetables"
COLUMNS = [
    "code",
    "alias_of",
    "n",
    "k",
    "components",
    "magma_order",
    "order",
    "agree",
    "group_scope",
    "autkit_sec",
    "magma_sec",
    "status",
]


def load_reference() -> tuple[dict, dict]:
    """Return `(orders, fixtures)` keyed by `n{n}k{k}`."""
    orders = json.loads((REFERENCE / "magma_orders.json").read_text(encoding="utf-8"))
    return orders, quantum_fixtures()


def call_options(args: argparse.Namespace) -> dict:
    """The options of every search call, as the command line gives them: `--timeout-sec` is the call deadline and
    `--low-weight-timeout-sec` the search cutoff (the library's default, half of the deadline, when left out)."""
    method, base_params = CODETABLE_PROFILES[resolve_codetable_profile(args)]
    params = dict(base_params or {})
    options = {
        "kind": "qpcm",
        "backend": args.backend,
        "decompose": args.decompose,
        "seed": args.seed,
        "threads": args.threads,
        "timeout_sec": args.timeout_sec,
        "low_weight_method": method,
    }
    if getattr(args, "low_weight_timeout_sec", None) is not None:
        options["low_weight_timeout_sec"] = float(args.low_weight_timeout_sec)
    if getattr(args, "stab_target", 0):
        options["stab_target"] = int(args.stab_target)
    if getattr(args, "rank_aware_exit", False):
        params["rankAwareExit"] = True
    if params:
        options["low_weight_params"] = params
    return options


def run_code(key: str, ref: dict, fixture: dict, args: argparse.Namespace) -> dict:
    """Compare one code-table entry with its Magma order.

    `k` is the code's own dimension, from the result's `code` block;
    `alias_of` names the label whose upstream matrix this label repeats.
    """
    if "matrix" in fixture:
        matrix = np.asarray(fixture["matrix"], dtype=np.int8)
    else:
        matrix = load_code(fixture["local_case"])["s"].astype(np.int8)
    n = int(ref["n"])
    row = {
        "code": key,
        "alias_of": fixture.get("alias_of"),
        "n": n,
        "k": None,
        "magma_order": None if ref.get("order") is None else int(ref["order"]),
        "magma_sec": None if ref.get("time") is None else float(ref["time"]),
    }

    def search(options: dict) -> tuple[dict, float, dict]:
        """One call; a budget sweep's `options` set each step's search cutoff and deadline."""
        base = call_options(args)
        kwargs = {**base, **options}
        if isinstance(base.get("low_weight_params"), dict) and isinstance(options.get("low_weight_params"), dict):
            kwargs["low_weight_params"] = {**base["low_weight_params"], **options["low_weight_params"]}
        result, seconds = timed(autkit.find_code_automorphisms, matrix, **kwargs)
        # Both timers of the call, as passed, and the search cutoff the library applied under the deadline.
        timers = {key: kwargs.get(key) for key in ("timeout_sec", "low_weight_timeout_sec")}
        timers["low_weight_timeout_applied_sec"] = (result.get("raw") or {}).get("low_weight_timeout_sec")
        return aut_summary(result) | timers, seconds, result

    started = time.perf_counter()
    try:
        if args.budget_sweep:
            summary, result = budget_sweep(search, exact_sec=args.timeout_sec)
            seconds = summary["sweep_sec"]
        else:
            summary, seconds, result = search({})
    except Exception as exc:  # noqa: BLE001 - keep failed codes in the table
        return {**row, "status": f"error: {exc}"[:160], "agree": False, "autkit_sec": time.perf_counter() - started}
    raw = result.get("raw") or {}
    bz = raw.get("bz_first") if isinstance(raw.get("bz_first"), dict) else {}
    pair = raw.get("random_ge_pair_scan") if isinstance(raw.get("random_ge_pair_scan"), dict) else {}
    row.update(
        summary,
        k=(result.get("code") or {}).get("k"),
        autkit_sec=seconds,
        components=(raw.get("direct_sum") or {}).get("component_count"),
        # The saturation stop's one-more statistic and rows short of saturationMinHits at the stop (-1/0: no sampler).
        one_more=raw.get("incomplete_estimate"),
        rows_below_min_hits=raw.get("low_weight_rows_below_min_hits"),
        bz_first=bz.get("certificate") if bz.get("certified") else bz.get("stop_reason"),
        bz_combinations=raw.get("bz_combinations"),
        # random-GE's pair-sum pass: "on" when it ran, else why not (off, lane, rank, gain; empty: no random-GE search).
        pair_scan=("on" if pair.get("enabled") else pair.get("reason")) if pair else None,
        pair_scan_pairs=pair.get("pairs_offered") if pair else None,
    )
    known = summary["order"] is not None and row["magma_order"] is not None
    row["agree"] = summary["order"] == row["magma_order"] if known else None
    if args.verify and summary["order"] is not None:
        generators = (result.get("automorphisms") or {}).get("generators") or []
        try:
            check = verify_matrix_group(qpcm(matrix), generators, tb=3)
        except ValueError as exc:
            return {**row, "status": f"error: {exc}", "verified_agree": False}
        row["verified_order"] = check["order"]
        row["verified_agree"] = check["order"] == summary["order"] and (
            row["magma_order"] is None or check["order"] == row["magma_order"]
        )
    if args.logical and summary["order"] is not None:
        row.update(logical_row(matrix, result, args))
    if args.generators_dir and row["magma_order"] is not None:
        row.update(generator_file_row(matrix, key, row["magma_order"], args))
    return row


def generator_file_row(matrix: np.ndarray, key: str, magma_order: int, args: argparse.Namespace) -> dict:
    """Whether supplied generators for `key` preserve the code and generate the Magma order."""
    from pathlib import Path

    path = Path(args.generators_dir) / f"auts_{key}d_.pkl"
    if not path.exists():
        return {"external_agree": False, "external_error": f"missing generator file: {path}"}
    try:
        logical = autkit.find_logical_group(
            matrix,
            kind="qpcm",
            automorphisms=path,
            gates=None,
            threads=args.threads,
            timeout_sec=args.logical_timeout_sec,
        )
    except ValueError as exc:
        return {"external_agree": False, "external_error": str(exc)[:160]}
    order = logical.get("automorphism_order")
    return {
        "external_order": order,
        "external_agree": order == logical.get("reference_order") == str(magma_order),
    }


def _disjoint_pair_matchings(k: int) -> list[list[tuple[int, int]]]:
    """Candidate matchings of floor(k / 2) disjoint logical-qubit pairs.

    Enumerates all (2m - 1)!! complete matchings on every 2m-qubit subset for
    k <= 6, and all cyclic shifts of adjacent, half-block stride, and reflection
    matchings for k >= 7.
    """
    from itertools import combinations

    m = k // 2
    if m == 0:
        return []
    if k <= 6:

        def _pairings(rem: list[int]):
            if not rem:
                yield []
                return
            first = rem[0]
            for idx in range(1, len(rem)):
                for tail in _pairings(rem[1:idx] + rem[idx + 1 :]):
                    yield [(first, rem[idx]), *tail]

        out: list[list[tuple[int, int]]] = []
        for subset in combinations(range(k), 2 * m):
            out.extend(_pairings(list(subset)))
        return out
    seen: set[tuple[tuple[int, int], ...]] = set()
    out = []
    for shift in range(k):
        for raw in (
            [((2 * i + shift) % k, (2 * i + 1 + shift) % k) for i in range(m)],
            [((i + shift) % k, (i + m + shift) % k) for i in range(m)],
            [((i + shift) % k, (k - 1 - i + shift) % k) for i in range(m)],
        ):
            canon = tuple(sorted((min(a, b), max(a, b)) for a, b in raw if a != b))
            if len(canon) == m and len({q for pair in canon for q in pair}) == 2 * m and canon not in seen:
                seen.add(canon)
                out.append(list(canon))
    return out


def all_qubit_targets(k: int) -> dict[str, list[list[tuple]]]:
    """Each one-qubit target on every logical qubit and each two-qubit target on floor(k/2) disjoint pairs.

    Through k=6 all matchings and CX orientations are tested. Above that,
    use the structured matchings in _disjoint_pair_matchings and two uniform
    CX orientations. Absence among these candidates is not exhaustive.
    """
    from itertools import product

    matchings = _disjoint_pair_matchings(k)
    targets: dict[str, list[list[tuple]]] = {
        "H": [[("h", q) for q in range(k)]],
        "S": [[("s", q) for q in range(k)]],
        # H then S is the operator product SH (XZY in AutKit's single-qubit Clifford convention).
        "SH": [[op for q in range(k) for op in (("h", q), ("s", q))]],
    }
    if matchings:
        cx_candidates: list[list[tuple]] = []
        for pairs in matchings:
            if k <= 6:
                cx_candidates.extend(
                    [("cx", b, a) if d else ("cx", a, b) for (a, b), d in zip(pairs, dirs, strict=True)]
                    for dirs in product((False, True), repeat=len(pairs))
                )
            else:
                cx_candidates.append([("cx", a, b) for a, b in pairs])
                cx_candidates.append([("cx", b, a) for a, b in pairs])
        targets["CX"] = cx_candidates
        targets["CZ"] = [[("cz", a, b) for a, b in pairs] for pairs in matchings]
        targets["SWAP"] = [[("swap", a, b) for a, b in pairs] for pairs in matchings]
    return targets


def logical_row(matrix: np.ndarray, result: dict, args: argparse.Namespace) -> dict:
    """Logical order, logical-stage seconds and the targets present for one returned group.

    `gates_found` lists the standard targets present; `gates_all` the
    `all_qubit_targets` families for which at least one candidate is present.
    """
    from autkit.logical.group import _standard_gate_names

    k = int(result["code"]["k"])
    every = all_qubit_targets(k)
    standard = list(_standard_gate_names(k))
    extra: list[list[tuple]] = []
    spans: dict[str, range] = {}
    for name, candidates in every.items():
        start = len(standard) + len(extra)
        extra.extend(candidates)
        spans[name] = range(start, start + len(candidates))
    try:
        logical = autkit.find_logical_group(
            matrix,
            kind="qpcm",
            automorphisms=result,
            gates=[*standard, *extra],
            threads=args.threads,
            timeout_sec=args.logical_timeout_sec,
        )
    except Exception as exc:  # noqa: BLE001 - keep failed codes in the table
        return {"logical_status": f"error: {exc}"[:160]}
    timing = logical.get("timing") or {}
    found_set = set(logical.get("gates_found") or [])
    return {
        "logical_status": logical.get("status"),
        "logical_order": logical.get("order"),
        "logical_targets": len(standard),
        # Everything after the reused group's validation: conversion, compilation and the targets.
        "logical_sec": (timing.get("total_sec") or 0.0) - (timing.get("automorphisms_sec") or 0.0),
        "gates_found": " ".join(g for g in logical.get("gates_found") or [] if not g.startswith("gate[")),
        "gates_all": " ".join(
            name for name, indices in spans.items() if any(f"gate[{i}]" in found_set for i in indices)
        ),
    }


# The search options an isolated child repeats (the selection and outputs are the parent's).
_CHILD_OPTIONS = (
    "corpus",
    "profile",
    "backend",
    "seed",
    "threads",
    "timeout_sec",
    "low_weight_timeout_sec",
    "stab_target",
)


def isolated_row(key: str, ref: dict, args: argparse.Namespace) -> dict:
    """`run_code` for `key` in a fresh process group, killed with every helper after `args.isolate_sec` seconds."""
    argv = [sys.executable, "-m", "benchmarking.bench_quantum_codetables", "--codes", key, "--row-json"]
    for name in _CHILD_OPTIONS:
        value = getattr(args, name)
        if value is not None:
            argv += [f"--{name.replace('_', '-')}", str(value)]
    argv.append("--decompose" if args.decompose else "--no-decompose")
    if args.rank_aware_exit:
        argv.append("--rank-aware-exit")
    started = time.perf_counter()
    child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = child.communicate(timeout=args.isolate_sec)
    except subprocess.TimeoutExpired:
        kill_process_group(child.pid)
        child.communicate()
        return {
            "code": key,
            "n": int(ref["n"]),
            "k": ref.get("k"),
            "alias_of": None,
            "agree": None,
            "magma_order": None if ref.get("order") is None else int(ref["order"]),
            "magma_sec": None if ref.get("time") is None else float(ref["time"]),
            "status": "did-not-finish",
            "autkit_sec": time.perf_counter() - started,
            "isolated": True,
        }
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if not lines:
        tail = (err.strip().splitlines() or ["no output"])[-1]
        return {
            "code": key,
            "n": int(ref["n"]),
            "agree": False,
            "status": f"error: {tail}"[:160],
            "autkit_sec": time.perf_counter() - started,
            "magma_order": None,
            "magma_sec": None,
            "isolated": True,
        }
    return {**json.loads(lines[-1]), "isolated": True, "process_sec": time.perf_counter() - started}


def qecc_k0_corpus(orders: dict) -> tuple[dict, dict]:
    """The tracked [[n,0]] tables as (orders, fixtures); Magma's order and time where it has the label."""
    codes = read_dataset("qecc_k0")
    out_orders = {c["code"]: orders.get(c["code"], {"n": c["n"], "k": c["k"]}) for c in codes}
    return out_orders, {c["code"]: {"matrix": c["matrix"]} for c in codes}


def gate_panel() -> dict[str, dict[str, str]]:
    """The 298-code gate panel of codetable_gates.csv: no aliases, no stabilizer states and no k > n-2."""
    with (REFERENCE.parent / "benchmarks" / "codetable_gates.csv").open(newline="", encoding="utf-8") as handle:
        return {
            row["code"]: row
            for row in csv.DictReader(handle)
            if not row["alias_of"] and 1 <= int(row["k"]) <= int(row["n"]) - 2
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-n", type=int, default=1)
    parser.add_argument("--max-n", type=int, default=12, help="largest n; 0 runs every code")
    parser.add_argument(
        "--corpus",
        default="magma",
        choices=("magma", "codetables", "qecc-k0", "gate-panel"),
        help="Magma references, the 298-code gate panel, codes/codetables or the tracked [[n,0]] tables up to "
        "n=255 (Magma compared where it exists)",
    )
    parser.add_argument("--min-rank", type=int, default=0, help="skip codes with n - k below this")
    parser.add_argument("--codes", default="", help="comma-separated keys such as n12k10 (overrides the n range)")
    parser.add_argument(
        "--profile", default=None, choices=CODETABLE_PROFILES, help="codeword-search profile, default random-ge"
    )
    parser.add_argument(
        "--low-weight-method",
        default=None,
        choices=("random-ge", "stern"),
        help="low-weight search method (alternative to --profile)",
    )
    parser.add_argument("--cc1", action="store_true", help="enable the Canteaut-Chabaud (cc1) pivot walk")
    parser.add_argument("--backend", default="desauto", choices=("desauto", "traces", "nauty"))
    parser.add_argument(
        "--decompose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="search each direct-sum component separately",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=1, help="worker threads; 1 = single core (0 = available CPUs)")
    parser.add_argument("--timeout-sec", type=float, default=120.0, help="call deadline per code; 0 = no timer")
    parser.add_argument(
        "--isolate-sec",
        type=float,
        default=0.0,
        help="run each code in its own process group and kill it after this many seconds (0: in process)",
    )
    parser.add_argument("--row-json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--low-weight-timeout-sec",
        type=float,
        default=None,
        help="low-weight search cutoff in seconds (default: half of --timeout-sec)",
    )
    parser.add_argument("--stab-target", type=int, default=0, help="consecutive stable batches (default: 0 = off)")
    parser.add_argument(
        "--rank-aware-exit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="stop high-rank searches once retained classes span the code and stabilize",
    )
    parser.add_argument("--verify", action="store_true", help="recompute each order from its generators (SymPy)")
    parser.add_argument("--logical", action="store_true", help="add the logical group and standard targets")
    parser.add_argument(
        "--logical-timeout-sec",
        type=float,
        default=120.0,
        help="logical-group call deadline, in seconds",
    )
    parser.add_argument("--generators-dir", default=None, help="directory of auts_n*k*d_.pkl generator files to check")
    parser.add_argument(
        "--budget-sweep",
        action="store_true",
        help="sweep the codeword-search budget; --timeout-sec is then the exact-stage allowance",
    )
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/quantum_codetables_<stamp>")
    args = parser.parse_args(argv)
    try:
        args.profile = resolve_codetable_profile(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.low_weight_method = CODETABLE_PROFILES[args.profile][0]

    orders, fixtures = load_reference()
    panel = gate_panel() if args.corpus == "gate-panel" else {}
    if args.corpus == "gate-panel":
        orders = {key: orders[key] for key in panel}
    elif args.corpus == "codetables":
        corpus = json.loads((REPO_ROOT / "codes" / "codetables" / "meta.json").read_text(encoding="utf-8"))["cases"]
        orders = {key: orders.get(key, {"n": case["n"], "k": case["k"]}) for key, case in corpus.items()}
        fixtures = {key: fixtures.get(key, {"local_case": f"codetables/{key}"}) for key in corpus}
    elif args.corpus == "qecc-k0":
        orders, fixtures = qecc_k0_corpus(orders)
    wanted = {token.strip() for token in args.codes.split(",") if token.strip()} if args.codes.strip() else set()
    if not panel:
        for key in wanted - orders.keys():
            alias_of = fixtures.get(key, {}).get("alias_of")
            if alias_of in orders:
                orders[key] = {**orders[alias_of], "k": int(key.split("k", 1)[1])}
    dimensions = {key: int(orders[fixtures[key].get("alias_of") or key]["k"]) for key in orders}
    keys = sorted(orders, key=lambda key: (int(orders[key]["n"]), int(orders[key]["k"])))
    keys = [key for key in keys if int(orders[key]["n"]) - dimensions[key] >= args.min_rank]
    if wanted:
        if wanted - set(orders):
            parser.error(f"unknown code keys: {', '.join(sorted(wanted - set(orders)))}")
        keys = [key for key in keys if key in wanted]
    else:
        keys = [
            key
            for key in keys
            if args.min_n <= int(orders[key]["n"]) and (args.max_n <= 0 or int(orders[key]["n"]) <= args.max_n)
        ]
    if not keys:
        parser.error("selection contains no codes")
    if args.isolate_sec > 0 and (args.verify or args.logical or args.budget_sweep or args.generators_dir):
        parser.error(
            "--isolate-sec runs the search alone; drop --verify, --logical, --budget-sweep and --generators-dir"
        )
    if args.budget_sweep and (args.low_weight_timeout_sec is not None or args.stab_target):
        parser.error(
            "--budget-sweep sets each step's search cutoff and stability target: drop "
            "--low-weight-timeout-sec and --stab-target"
        )
    # The first code's route, warmed on another code with the same options (in the child that times it, if isolated).
    if args.row_json or args.isolate_sec <= 0:
        warm_up(int(orders[keys[0]]["n"]), **call_options(args))
    if args.row_json:  # an isolated child: one code, its row on stdout
        print(json.dumps(run_code(keys[0], orders[keys[0]], fixtures[keys[0]], args), default=str))
        return 0

    rows = []
    for key in keys:
        if args.isolate_sec > 0:
            row = isolated_row(key, orders[key], args)
            row["alias_of"] = fixtures[key].get("alias_of")
            if row.get("k") is None or row.get("order") is None:
                row["k"] = dimensions[key]
        else:
            row = run_code(key, orders[key], fixtures[key], args)
        if panel and args.logical:
            expected = panel[key]
            row["panel_agree"] = (
                row.get("order") == int(expected["order"])
                and row.get("group_scope") == expected["group_scope"]
                and row.get("logical_status") == "ok"
                and all(
                    set((row.get(field) or "").split()) == set(expected[field].split())
                    for field in ("gates_found", "gates_all")
                )
            )
        rows.append(row)
        print(
            f"{key:8s} magma={row['magma_order']!s:<14s} autkit={row.get('order')!s:<14s} agree={row['agree']!s:5s} "
            f"{row['autkit_sec']:7.3f}s {row.get('status')}",
            flush=True,
        )

    failures = [
        row["code"]
        for row in rows
        if row.get("status") not in ("ok", "did-not-finish")
        or row["agree"] is False
        or row.get("panel_agree") is False
        or row.get("verified_agree") is False
        or row.get("sweep_consistent") is False
        or (args.logical and (row.get("logical_status") != "ok" or row.get("logical_order") is None))
        or row.get("external_agree") is False
    ]
    distinct = distinct_quantum_rows(rows)
    summary = {
        "codes": len(rows),
        "answered": sum(row.get("order") is not None for row in rows),
        "did_not_finish": sum(row.get("status") == "did-not-finish" for row in rows),
        "agree": sum(row["agree"] is True for row in rows),
        "full_code_group": sum(
            row.get("status") == "ok" and row.get("group_scope") == "full-code-group" for row in rows
        ),
        "distinct_codes": len(distinct),
        "distinct_agree": sum(row["agree"] is True for row in distinct),
        "distinct_full": sum(
            row.get("status") == "ok" and row.get("group_scope") == "full-code-group" for row in distinct
        ),
        "failures": failures,
        "max_n": max(row["n"] for row in rows),
        # Exclude repeated matrices from totals.
        "distinct_autkit_total_sec": sum(row["autkit_sec"] for row in distinct),
        "distinct_magma_total_sec": sum(row["magma_sec"] or 0.0 for row in distinct),
    }
    if args.generators_dir:
        summary["external_agree"] = sum(row.get("external_agree") is True for row in rows)
    if panel and args.logical:
        summary["panel_agree"] = sum(row["panel_agree"] for row in rows)
    if args.budget_sweep:
        summary["distinct_sweep_total_sec"] = sum(row.get("sweep_total_sec") or 0.0 for row in distinct)
    if args.verify:
        summary["distinct_verified_agree"] = sum(row.get("verified_agree") is True for row in distinct)
    directory = out_dir(args.out_dir, "quantum_codetables")
    host = host_info()
    # Each CSV row carries the run's settings and host, so the CSV alone describes the measurement.
    run = {
        "profile": args.profile,
        "backend": args.backend,
        "low_weight_method": args.low_weight_method,
        "decompose": args.decompose,
        "seed": args.seed,
        "threads": args.threads or host["cpu_count"],
        "cpu": host["cpu"],
        "ram_gb": host["ram_gb"],
        "python": host["python"],
        "commit": host["commit"],
    }
    rows = [{**row, **run} for row in rows]
    write_json(directory / "results.json", {"host": host, "settings": vars(args), "summary": summary, "rows": rows})
    write_csv(directory / "results.csv", rows)
    (directory / "summary.md").write_text(
        markdown_table(rows, COLUMNS + (["sweep_budget", "sweep_calls"] if args.budget_sweep else []))
        + "\n"
        + json.dumps(summary, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"results: {directory}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
