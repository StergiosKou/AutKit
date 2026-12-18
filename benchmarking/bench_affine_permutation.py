"""Exact backends on the check rows of the affine-permutation codes of codes/.

Times Traces, dense nauty and Desauto (code and matrix modes) with
kind="css", search_encoding="two_block", low_weight_method="none" and
decompose=True, then the shipped default call; times are medians over
--repeats and orders are checked against meta.json. Rows record the
component count, |Aut|, the ZX-duality count and whether the default call
certified the group. --logical adds the logical order |L| and each
generator's logical action. --search compares check rows, random-GE and
Stern on Traces instead.

    python -m benchmarking.bench_affine_permutation --code n1104_k556 --repeats 1
"""

from __future__ import annotations

import sys

from benchmarking._css_family import (
    BACKENDS,
    backend_row,
    backend_seconds,
    default_call,
    family_cases,
    family_parser,
    full_group,
    generator_actions,
    out_dir,
    report,
    search_comparison_main,
    zx_dualities,
)

FAMILY = "affine_permutation"
OPTIONS = {"kind": "css", "search_encoding": "two_block", "low_weight_method": "none", "decompose": True}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--search" in argv:
        argv.remove("--search")
        return search_comparison_main(FAMILY, encoding="two_block", argv=argv)
    parser = family_parser(FAMILY, __doc__, compare_backends=True)
    parser.add_argument(
        "--logical", action="store_true", help="add the logical order and each generator's logical action"
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    options = {**OPTIONS, "threads": args.threads}
    rows = []
    for case, meta in family_cases(FAMILY, args.code, args.max_n):
        row, found, code = backend_row(FAMILY, case, meta, options, repeats=args.repeats, timeout=args.timeout_sec)
        row["zx_dualities"] = zx_dualities(found, *code) if found else None
        default = default_call(code, "two_block", threads=args.threads, repeats=args.repeats, timeout=args.timeout_sec)
        row.update(
            {
                f"default_{key}": default[key]
                for key in ("status", "order", "group_scope", "certificate_scope", "sec", "certified")
            }
        )
        row["full_group"] = full_group(row["order"], default)
        problems = [row["problems"]] if row["problems"] else []
        if row["full_group"] == "inconsistent":
            problems.append(f"check-row order {row['order']} does not divide certified order {default['order']}")
        if default["status"] not in ("ok", "timeout"):
            problems.append(f"default: {default['status']} {default.get('error') or ''}".strip())
        if args.logical:
            row["logical_actions"], row["logical_order"] = generator_actions(
                code, threads=args.threads, timeout=args.timeout_sec
            )
        row["problems"] = "; ".join(problems)
        row["ok"] = not problems
        rows.append(row)
    return report(
        rows,
        out_dir(args.out_dir, FAMILY),
        vars(args),
        columns=[
            "code",
            "components",
            "order",
            "zx_dualities",
            "logical_order",
            *(f"{b}_sec" for b in BACKENDS),
            "default_sec",
            "default_group_scope",
            "full_group",
            "ok",
        ],
        header=[
            "code",
            "components",
            "|Aut|",
            "ZX duality",
            *(f"{b} (s)" for b in BACKENDS),
            "default (s)",
            "group",
            *(["|L|", "logical actions"] if args.logical else []),
        ],
        body=[
            [
                r["code"],
                r["components"],
                r["order"],
                None if r["zx_dualities"] is None else "yes" if r["zx_dualities"] else "no",
                *backend_seconds(r),
                r["default_sec"] if r["default_status"] == "ok" else r["default_status"],
                r["full_group"],
                *([r.get("logical_order"), r.get("logical_actions")] if args.logical else []),
            ]
            for r in rows
        ],
    )


if __name__ == "__main__":
    raise SystemExit(main())
