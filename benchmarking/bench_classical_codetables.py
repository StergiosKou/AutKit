"""Classical code-table automorphism orders against Magma's.

Supports exact backends (`desauto`, `traces`, `nauty`), low-weight search
profiles (`random-ge`, `random-ge+cc1`, `stern`, `stern+cc1`), and stopping
modes (`saturation`, `rank-aware`, `stable`, or fixed `cutoff`, e.g. 10 s).
Comparisons require equal tabulated distances. A row agrees with Magma when
its order equals the reference; an uncertified order is a lower bound
(`order_kind`), which must divide the reference (`divides`), and a
certified order that differs from it fails the run.

Each code tries search cutoffs of 0.5, 1 and 5 s until its group is certified
or a search ends on its own stop (`--low-weight-timeout-sec` gives one cutoff
instead). Times are wall-clock seconds of whole calls on one thread by
default; the Magma times are CPU times from Magma's own reference host.

    python -m benchmarking.bench_classical_codetables --max-n 8
    python -m benchmarking.bench_classical_codetables --corpus codetables_gf2 --codes n7k4 --backend traces
"""

from __future__ import annotations

import argparse
import json

import autkit
from autkit._defaults import DEFAULT_SEED
from benchmarking._common import (
    CODES,
    CODETABLE_PROFILES,
    STAB_TARGET,
    REPO_ROOT,
    host_info,
    CODE_PREDICATE_GROUP,
    aut_summary,
    load_code,
    markdown_table,
    out_dir,
    resolve_codetable_profile,
    timed,
    verify_matrix_group,
    warm_up,
    write_csv,
    write_json,
)

REFERENCE = REPO_ROOT / "benchmarking" / "reference" / "magma_codetables_gf2" / "magma_orders.json"
BUDGETS = (0.5, 1.0, 5.0)
"""Search budgets (`low_weight_timeout_sec`, seconds), tried in turn until the group is certified."""
COLUMNS = [
    "code",
    "n",
    "k",
    "d",
    "magma_order",
    "order",
    "order_kind",
    "group_scope",
    "budget",
    "agree",
    "divides",
    "autkit_sec",
    "magma_sec",
    "status",
]


def _budgets_for_args(args: argparse.Namespace) -> tuple[float, ...]:
    """Return the low-weight timeout sequence: an explicit `--low-weight-timeout-sec` as given (0: no search cutoff),
    otherwise the stopping mode's default."""
    lw_timeout = getattr(args, "low_weight_timeout_sec", None)
    if lw_timeout is not None:
        return (float(lw_timeout),)
    if getattr(args, "stop_mode", "saturation") == "cutoff":
        return (10.0,)
    return BUDGETS


def _rank_aware_exit(args: argparse.Namespace) -> bool:
    """Whether the searches stop once their classes span the code and stabilize (`rankAwareExit`).

    An explicit `--rank-aware-exit` / `--no-rank-aware-exit` decides; otherwise
    it is on in the rank-aware and stable modes and off in the default
    saturation mode and in cutoff mode.
    """
    explicit = getattr(args, "rank_aware_exit", None)
    if explicit is not None:
        return bool(explicit)
    return getattr(args, "stop_mode", "saturation") in ("rank-aware", "stable")


def _time_only(args: argparse.Namespace) -> bool:
    """Whether the searches run to their cutoff alone: the cutoff mode without rank-aware exit.

    Such a search also turns off the default saturation stop (`saturationTarget=0`),
    which a timer alone leaves on. An explicit `--rank-aware-exit` keeps both
    stops.
    """
    return getattr(args, "stop_mode", "saturation") == "cutoff" and not _rank_aware_exit(args)


def _call_options(args: argparse.Namespace) -> dict:
    """The options of every search call but its search cutoff, as the command line gives them; the call deadline is
    `--timeout-sec` as given, the same for each budget."""
    method, base_params = CODETABLE_PROFILES[resolve_codetable_profile(args)]
    params = dict(base_params or {})
    stop_mode = getattr(args, "stop_mode", "saturation")
    # Explicit either way: the search enables rank-aware exit with a stability target when it is left out.
    params["rankAwareExit"] = _rank_aware_exit(args)
    if _time_only(args):
        params["saturationTarget"] = 0
    elif stop_mode == "stable":
        params.setdefault("saturationTarget", 0)
    stab_target_arg = getattr(args, "stab_target", None)
    return {
        "kind": "classical",
        "backend": args.backend,
        "decompose": args.decompose,
        "low_weight_method": method,
        "low_weight_params": params,
        "stab_target": stab_target_arg
        if stab_target_arg is not None
        else (STAB_TARGET if stop_mode == "stable" else 0),
        "max_exhaustive_rows": args.max_exhaustive_rows,
        "seed": getattr(args, "seed", DEFAULT_SEED),
        "threads": args.threads,
        "timeout_sec": float(args.timeout_sec),
        # These runs compare backends, search profiles and stopping modes, so the profile's sampler runs above the
        # enumeration rank rather than a certification first (`max_exhaustive_rows` and `stab_target` do not
        # skip it when they cap nothing).
        "engine_options": {"certify": False},
    }


def _skipped(case: dict, ref: dict | None, args: argparse.Namespace) -> bool:
    """Whether the Magma corpus leaves a code untimed: its tabulated distance differs from the reference's."""
    return ref is not None and case.get("d_reported") != ref.get("d") and getattr(args, "corpus", "magma") == "magma"


def run_code(key: str, case: dict, ref: dict | None, args: argparse.Namespace) -> dict:
    """One code against Magma with the selected backend, search profile, and stopping mode."""
    has_ref = ref is not None and case.get("d_reported") == ref.get("d")
    row = {
        "code": key,
        "n": case["n"],
        "k": case["k"],
        "d": case.get("d_reported"),
        "magma_order": ref["order"] if has_ref and ref is not None else None,
        "magma_sec": ref["time"] if has_ref and ref is not None else None,
    }
    if _skipped(case, ref, args):
        return {**row, "status": "distance differs", "agree": None, "autkit_sec": None}
    code = load_code(f"codetables_gf2/{key}")
    options = _call_options(args)
    best, best_result, total, steps = None, None, 0.0, {}
    for budget in _budgets_for_args(args):
        try:
            result, seconds = timed(autkit.find_code_automorphisms, code, **options, low_weight_timeout_sec=budget)
        except Exception as exc:  # noqa: BLE001 - keep failed codes in the table
            return {**row, "status": f"error: {exc}"[:160], "agree": False, "autkit_sec": total or None}
        total += seconds
        summary = aut_summary(result)
        steps.update({f"order_{budget:g}": summary["order"], f"sec_{budget:g}": total})
        # The search cutoff the library applied: the budget, or less where the deadline left less than twice it.
        applied = (result.get("raw") or {}).get("low_weight_timeout_sec")
        step = {key: summary[key] for key in ("order", "group_scope", "certificate_scope")}
        step["budget"] = budget
        step["low_weight_timeout_applied_sec"] = applied
        if summary["status"] != "ok":
            continue
        if best is None or step["order"] > best["order"]:
            best = step
            best_result = result
        if _order_kind(step) != "uncertified-lower-bound":  # a proved order, which a larger budget repeats
            best = step
            best_result = result
            break
        if summary["low_weight_stop"] not in (None, "timeout"):
            break  # the search ended on its own stop (stability, saturation, ...), which a larger budget repeats
    if best is None:
        return {**row, **steps, "status": summary["status"], "agree": None, "autkit_sec": total}
    order = best["order"]
    known = has_ref and ref is not None
    out = {
        **row,
        **best,
        **steps,
        "order_kind": _order_kind(best),
        "agree": order == ref["order"] if known else None,
        "divides": ref["order"] % order == 0 if known else None,
        "autkit_sec": total,
        "status": "ok",
    }
    if getattr(args, "verify", False) and best_result is not None:
        gens = best_result["automorphisms"].get("generators") or []
        mat = next(iter(code.values())) if isinstance(code, dict) else code
        try:
            verified = verify_matrix_group(mat, gens)["order"]
        except ValueError as exc:
            return {**out, "status": f"error: {exc}", "verified_agree": False}
        out["verified_order"] = verified
        out["verified_agree"] = verified == ref["order"] if known else None
    return out


def _order_kind(step: dict) -> str:
    """What an order is: the code's group by its full-code certificate (`full-group`) or by Desauto's code predicate
    (`code-predicate-group`), else, from a cut or unproved search, an `uncertified-lower-bound`."""
    if step["group_scope"] == "full-code-group":
        return "full-group"
    return CODE_PREDICATE_GROUP if step.get("certificate_scope") == CODE_PREDICATE_GROUP else "uncertified-lower-bound"


def failed(row: dict) -> bool:
    """Whether a row contradicts its reference or itself: an error, a certified order other than Magma's, an order
    that does not divide Magma's, or generators that recompute to another order; a code-predicate group is a proved
    order like a certified one. An uncertified lower bound below
    Magma's order is a measurement, not a failure."""
    return (
        row["status"] not in ("ok", "distance differs")
        or (row.get("order_kind") in ("full-group", CODE_PREDICATE_GROUP) and row["agree"] is False)
        or row.get("divides") is False
        or ("verified_order" in row and row["verified_order"] != row.get("order"))
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-n", type=int, default=1, help="smallest n")
    parser.add_argument("--max-n", type=int, default=20, help="largest n; 0 runs every code in --corpus")
    parser.add_argument(
        "--corpus",
        default="magma",
        choices=("magma", "codetables_gf2"),
        help="the Magma reference codes, or every code of codes/codetables_gf2 (Magma compared where it exists)",
    )
    parser.add_argument("--codes", default="", help="comma-separated keys such as n8k4,n61k26 (overrides the n range)")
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
    parser.add_argument(
        "--stop-mode",
        default="saturation",
        choices=("saturation", "rank-aware", "stable", "cutoff"),
        help=(
            "stopping mode above --max-exhaustive-rows: saturation (default one-more-row test), "
            "rank-aware, stable (stab_target), or fixed cutoff"
        ),
    )
    parser.add_argument(
        "--rank-aware-exit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "stop high-rank searches once retained classes span the code and stabilize "
            "(default: off in --stop-mode saturation and cutoff, on in rank-aware and stable)"
        ),
    )
    parser.add_argument(
        "--stab-target",
        type=int,
        default=None,
        help=f"consecutive stable batches (default: {STAB_TARGET} in --stop-mode stable, 0 otherwise)",
    )
    parser.add_argument(
        "--low-weight-timeout-sec",
        type=float,
        default=None,
        help="single low-weight search cutoff in seconds, 0 for none (default: 0.5/1/5s ladder, or 10s in "
        "--stop-mode cutoff)",
    )
    parser.add_argument(
        "--searched-only", action="store_true", help="only codes with min(k, n - k) > --max-exhaustive-rows"
    )
    parser.add_argument(
        "--max-exhaustive-rows", type=int, default=28, help="largest code (or dual) dimension enumerated exactly"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=1, help="worker threads; 1 = single core (0 = available CPUs)")
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=30.0,
        help="deadline per search call, as given (the search takes at most half of it)",
    )
    parser.add_argument("--verify", action="store_true", help="recompute each order from its generators (SymPy)")
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/classical_codetables_<stamp>")
    args = parser.parse_args(argv)
    try:
        args.profile = resolve_codetable_profile(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.rank_aware_exit = _rank_aware_exit(args)
    if args.stop_mode == "cutoff" and args.low_weight_timeout_sec == 0:
        parser.error("--stop-mode cutoff runs each search to its cutoff: give a positive --low-weight-timeout-sec")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    cases = json.loads((CODES / "codetables_gf2" / "meta.json").read_text(encoding="utf-8"))["cases"]
    use_all = args.corpus == "codetables_gf2"
    if args.codes.strip():
        wanted = {token.strip() for token in args.codes.split(",") if token.strip()}
        if wanted - set(cases):
            parser.error(f"unknown code keys: {', '.join(sorted(wanted - set(cases)))}")
        if not use_all and wanted - set(reference):
            parser.error(f"codes outside the Magma corpus: {', '.join(sorted(wanted - set(reference)))}")
        keys = sorted(wanted, key=lambda k: (cases[k]["n"], cases[k]["k"]))
    else:
        keys = sorted(
            (
                key
                for key in cases
                if (use_all or key in reference)
                and args.min_n <= cases[key]["n"]
                and (args.max_n <= 0 or cases[key]["n"] <= args.max_n)
            ),
            key=lambda key: (cases[key]["n"], cases[key]["k"]),
        )
    if args.searched_only:
        limit = args.max_exhaustive_rows
        keys = [key for key in keys if min(cases[key]["k"], cases[key]["n"] - cases[key]["k"]) > limit]
    if not keys:
        parser.error("selection contains no codes")
    # The route of the first code timed, warmed on another code: the same options and the first budget.
    first = next((key for key in keys if not _skipped(cases[key], reference.get(key), args)), None)
    if first is not None:
        warm_up(cases[first]["n"], **_call_options(args), low_weight_timeout_sec=_budgets_for_args(args)[0])
    host = host_info()
    run = {
        "profile": args.profile,
        "backend": args.backend,
        "stop_mode": args.stop_mode,
        "timeout_sec": args.timeout_sec,
        "max_exhaustive_rows": args.max_exhaustive_rows,
        "decompose": args.decompose,
        "rank_aware_exit": args.rank_aware_exit,
        "saturation_stop": not _time_only(args),
        "seed": args.seed,
        "threads": args.threads or host["cpu_count"],
        "cpu": host["cpu"],
        "ram_gb": host["ram_gb"],
        "python": host["python"],
        "commit": host["commit"],
    }
    rows = []
    for key in keys:
        row = {**run_code(key, cases[key], reference.get(key), args), **run}
        rows.append(row)
        print(
            f"{key:9s} magma={row['magma_order']!s:<14s} autkit={row.get('order')!s:<14s} {row['status']}", flush=True
        )
    failures = [r["code"] for r in rows if failed(r)]
    compared = [r for r in rows if r.get("order") is not None and r["magma_order"] is not None]
    summary = {
        "codes": len(rows),
        "compared": len(compared),
        "agree": sum(r["agree"] is True for r in compared),
        "divides": sum(r["divides"] is True for r in compared),
        "lower_bound": sum(r.get("order_kind") == "uncertified-lower-bound" for r in compared),
        "certified": sum(r.get("group_scope") == "full-code-group" for r in compared),
        "certified_all": sum(r.get("group_scope") == "full-code-group" for r in rows),
        "distance_differs": sum(r["status"] == "distance differs" for r in rows),
        "failures": failures,
        "autkit_total_sec": sum(r["autkit_sec"] or 0.0 for r in compared),
        "autkit_all_sec": sum(r["autkit_sec"] or 0.0 for r in rows),
        "magma_total_sec": sum(r["magma_sec"] or 0.0 for r in compared),
    }
    directory = out_dir(args.out_dir, "classical_codetables")
    write_json(directory / "results.json", {"host": host, "settings": vars(args), "summary": summary, "rows": rows})
    write_csv(directory / "results.csv", rows)
    (directory / "summary.md").write_text(markdown_table(rows, COLUMNS) + "\n" + json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"results: {directory}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
