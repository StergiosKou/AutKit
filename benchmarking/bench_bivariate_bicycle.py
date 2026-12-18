"""Exact backends, decomposition and search feeds on the bivariate bicycle codes of codes/.

Each code runs the two-block check-row search (search_encoding="two_block",
low_weight_method="none") with decompose=True and decompose=False on Traces,
dense nauty and Desauto (code and matrix modes); then random-GE and Stern
with the default saturation stop and a search cutoff of a fifth of
--timeout-sec (0.5 to 2 s), and the shipped default call. The search lanes
leave the certification attempt on, so a lane whose classes BZ certifies
never samples (its *_stop is "certified").

Rows record the component count, |Aut|, the canonical subgroup index q_order,
the ZX-duality count and the median time of each lane over --repeats. A row
fails when a backend errors, backends disagree, an order contradicts meta.json
or a search order is not a multiple of the check-row order.

--search instead compares check rows, random-GE and Stern on Traces, with the
samplers' enumeration and certification off (as bench_css_family).

    python -m benchmarking.bench_bivariate_bicycle --code n72_k12 --repeats 1
"""

from __future__ import annotations

import math
import sys
from typing import Any

from benchmarking._css_family import (
    BACKEND_OPTIONS,
    BACKENDS,
    backend_row,
    backend_seconds,
    default_call,
    family_cases,
    family_parser,
    full_group,
    out_dir,
    report,
    search_comparison_main,
    seconds,
    timed_calls,
    zx_dualities,
)

FAMILY = "bivariate_bicycle"
OPTIONS = {"kind": "css", "search_encoding": "two_block", "low_weight_method": "none", "decompose": True}


def q_order(result: dict[str, Any], n: int) -> int | None:
    """Divide the order by the product of `positions**multiplicity * multiplicity!`.

    Return None if component classes are missing or the quotient is not integral.
    """
    report = result["raw"]["direct_sum"]
    classes = report.get("isomorphism_classes")
    if not classes:
        if report["component_count"] > 1:
            return None  # a decomposition that fell back reports no classes
        classes = [{"positions": n, "multiplicity": 1}]
    canonical = math.prod(c["positions"] ** c["multiplicity"] * math.factorial(c["multiplicity"]) for c in classes)
    order = int(result["automorphisms"]["order_int"])
    return order // canonical if order % canonical == 0 else None


def search_budget(timeout: float) -> float:
    """The search lanes' `low_weight_timeout_sec`: a fifth of the deadline, between half a second and two."""
    return min(2.0, max(0.5, timeout * 0.2))


def run_code(case: str, meta: dict, *, repeats: int, threads: int, timeout: float) -> dict[str, Any]:
    """Compare decomposed/undecomposed backends and search feeds, and compute ZX dualities and |Q|."""
    options = {**OPTIONS, "threads": threads}
    row, found, (hx, hz) = backend_row(FAMILY, case, meta, options, repeats=repeats, timeout=timeout)
    row.update(classes=None, zx_dualities=None, q_order=None)
    problems = [row["problems"]] if row["problems"] else []
    code = (hx, hz)
    for backend in BACKENDS:
        cell = timed_calls(
            code,
            {**options, "decompose": False, **BACKEND_OPTIONS[backend]},
            repeats=repeats,
            timeout=timeout,
        )
        row.update({f"{backend}_nodecomp_{key}": cell[key] for key in ("status", "order", "sec", "error")})
        if cell["status"] not in ("ok", "timeout"):
            problems.append(f"{backend} decompose=False: {cell['status']} {cell.get('error') or ''}".strip())
        if cell["status"] == "ok" and row["order"] is not None and cell["order"] != row["order"]:
            problems.append(f"{backend} decompose=False order {cell['order']} != {row['order']}")
    lw_budget = search_budget(timeout)
    for lane, method in (("ge", "random-ge"), ("stern", "stern")):
        cell = timed_calls(
            code,
            {
                "kind": "css",
                "backend": "traces",
                "search_encoding": "two_block",
                "decompose": True,
                "low_weight_method": method,
                "low_weight_timeout_sec": lw_budget,
                "threads": threads,
            },
            repeats=repeats,
            timeout=timeout,
        )
        row.update({f"{lane}_{key}": cell[key] for key in ("status", "order", "sec", "error", "stop")})
        if cell["status"] not in ("ok", "timeout"):
            problems.append(f"{lane}: {cell['status']} {cell.get('error') or ''}".strip())
        # A search cut off by its cutoff holds incomplete classes, whose group need not contain the check rows'.
        cut = cell["stop"] == "timeout"
        if cell["status"] == "ok" and not cut and row["order"] is not None and cell["order"] % row["order"] != 0:
            problems.append(f"{lane} order {cell['order']} is not a multiple of {row['order']}")
    default = default_call(code, "two_block", threads=threads, repeats=repeats, timeout=timeout)
    row.update(
        {
            f"default_{key}": default[key]
            for key in ("status", "order", "group_scope", "certificate_scope", "sec", "certified")
        }
    )
    if default["status"] not in ("ok", "timeout"):
        problems.append(f"default: {default['status']} {default.get('error') or ''}".strip())
    row["full_group"] = full_group(row["order"], default)
    if row["full_group"] == "inconsistent":
        problems.append(f"certified order {default['order']} is not a multiple of {row['order']}")
    if found is not None:
        report_block = found["raw"]["direct_sum"]
        row["classes"] = [[c["positions"], c["multiplicity"]] for c in report_block.get("isomorphism_classes") or []]
        row["zx_dualities"] = zx_dualities(found, hx, hz)
        row["q_order"] = q_order(found, meta["n"])
        if row["q_order"] is None:
            problems.append("|Q| is unavailable or not an integer")
    row["problems"] = "; ".join(problems)
    row["ok"] = not problems
    return row


def _nodecomp_seconds(row: dict[str, Any]) -> list[str]:
    return [seconds({"status": row[f"{b}_nodecomp_status"], "sec": row[f"{b}_nodecomp_sec"]}) for b in BACKENDS]


def _search_seconds(row: dict[str, Any]) -> list[str]:
    return [seconds({"status": row[f"{m}_status"], "sec": row[f"{m}_sec"]}) for m in ("ge", "stern")]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--search" in argv:
        argv.remove("--search")
        return search_comparison_main(FAMILY, encoding="two_block", argv=argv)
    parser = family_parser(FAMILY, __doc__, compare_backends=True)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    rows = [
        run_code(case, meta, repeats=args.repeats, threads=args.threads, timeout=args.timeout_sec)
        for case, meta in family_cases(FAMILY, args.code, args.max_n)
    ]
    columns = [
        "code",
        "components",
        "order",
        "q_order",
        "zx_dualities",
        *(f"{b}_sec" for b in BACKENDS),
        *(f"{b}_nodecomp_sec" for b in BACKENDS),
        "ge_sec",
        "stern_sec",
        "default_sec",
        "default_group_scope",
        "full_group",
        "ok",
    ]
    return report(
        rows,
        out_dir(args.out_dir, FAMILY),
        vars(args),
        columns=columns,
        header=[
            "code",
            "components",
            "|Aut|",
            "|Q|",
            "ZX dualities",
            *(f"{b} (s)" for b in BACKENDS),
            *(f"{b}_no_decomp (s)" for b in BACKENDS),
            "ge (s)",
            "stern (s)",
        ],
        body=[
            [
                r["code"],
                r["components"],
                r["order"],
                r["q_order"],
                r["zx_dualities"],
                *backend_seconds(r),
                *_nodecomp_seconds(r),
                *_search_seconds(r),
            ]
            for r in rows
        ],
    )


if __name__ == "__main__":
    raise SystemExit(main())
