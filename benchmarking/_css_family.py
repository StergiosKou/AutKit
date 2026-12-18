"""CSS family selection, timed automorphism calls and result files."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

import autkit
from autkit.advanced import code_components
from benchmarking._common import (
    CODES,
    STAB_TARGET,
    aut_summary,
    css,
    group_standing,
    host_info,
    markdown_table,
    median,
    out_dir,
    qpcm,
    reference_ok,
    timed,
    verify_matrix_group,
    warm_up,
    write_csv,
    write_json,
)


def family_parser(family: str, description: str | None, *, compare_backends: bool = False) -> argparse.ArgumentParser:
    """Build the shared family CLI; backend comparisons also offer `--search`."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if compare_backends:
        parser.add_argument("--search", action="store_true", help="compare check rows, random-GE and Stern with Traces")
    parser.add_argument("--code", action="append", default=[], help="restrict to named cases (repeatable)")
    parser.add_argument("--max-n", type=int, default=0, help="maximum qubit count; 0 runs all")
    parser.add_argument(
        "--repeats", type=int, default=3 if compare_backends else 1, help="timed calls per lane; times are medians"
    )
    parser.add_argument("--threads", type=int, default=0, help="worker threads; 0 = available CPUs")
    parser.add_argument("--timeout-sec", type=float, default=30.0, help="deadline per call, in seconds")
    parser.add_argument("--out-dir", default=None, help=f"default: benchmarking/runs/{family}_<stamp>")
    return parser


def family_cases(family: str, names: Sequence[str], max_n: int) -> list[tuple[str, dict[str, Any]]]:
    """Return selected `(case, meta)` pairs in `(n, k)` order; `max_n=0` removes the size limit."""
    cases = json.loads((CODES / family / "meta.json").read_text())["cases"]
    unknown = set(names) - set(cases)
    if unknown:
        raise SystemExit(f"unknown case(s): {', '.join(sorted(unknown))}")
    selected = [c for c in cases if (not names or c in names) and (not max_n or cases[c]["n"] <= max_n)]
    return [(c, cases[c]) for c in sorted(selected, key=lambda c: (cases[c]["n"], cases[c]["k"]))]


def timed_calls(code: tuple, options: dict[str, Any], *, repeats: int, timeout: float) -> dict[str, Any]:
    """Time repeated automorphism calls, after one warm-up per option set and process on another code
    (`_common.warm_up`).

    Timings cover the full API call; the time is the median over the repeats.
    Stop at the first non-ok result. Return median seconds, status, order,
    scope, stop reason and error text. Repeats whose codeword search finished
    must agree on the order; differing orders give status `inconsistent`. A
    search cut off by its budget may find less of the group, so a repeat with
    stop `timeout` is left out of that check: the lane then reports stop
    `timeout` and the largest group found, and the error text lists differing
    orders.
    """
    times: list[float] = []
    finished: set[int] = set()  # orders of the repeats whose search finished
    orders: set[int] = set()
    cut = False
    result: dict[str, Any] | None = None
    kept: tuple[dict[str, Any], dict[str, Any]] | None = None  # the largest group found, with its summary
    try:
        warm_up(code[0].shape[1], **options, timeout_sec=timeout)
        for _ in range(repeats):
            result, seconds = timed(autkit.find_code_automorphisms, code, timeout_sec=timeout, **options)
            times.append(seconds)
            summary = aut_summary(result)
            if summary["status"] != "ok":
                break
            orders.add(summary["order"])
            if summary["low_weight_stop"] == "timeout":
                cut = True
            else:
                finished.add(summary["order"])
            if kept is None or summary["order"] >= kept[1]["order"]:
                kept = (result, summary)
    except Exception as exc:  # noqa: BLE001 - keep failed routes in the table
        error = {
            "status": "error",
            "order": None,
            "group_scope": None,
            "certificate_scope": None,
            "sec": median(times),
            "error": str(exc)[:200],
        }
        return {**error, "stop": None, "result": None}
    assert result is not None
    if summary["status"] == "ok":
        assert kept is not None
        result, summary = kept
    status = "inconsistent" if summary["status"] == "ok" and len(finished) > 1 else summary["status"]
    error = f"orders over the repeats: {sorted(orders)}" if len(orders) > 1 else result.get("error", "")
    return {
        "status": status,
        "order": summary["order"] if status == "ok" else None,
        "group_scope": summary["group_scope"] if status == "ok" else None,
        "certificate_scope": summary["certificate_scope"] if status == "ok" else None,
        "sec": median(times),
        "error": error,
        "stop": "timeout" if cut and status == "ok" else summary["low_weight_stop"],
        "result": result if status == "ok" else None,
    }


# Certificate scopes that prove the order is the whole group's, for the action searched (the full code group, or
# the two-block action of qubit permutations with SWAP and H).
CERTIFIED_SCOPES = ("complete-code-automorphism-group", "complete-two-block-group")


def default_call(code: tuple, encoding: str, *, threads: int, repeats: int, timeout: float) -> dict[str, Any]:
    """The shipped default call on a CSS code in the family's encoding: certification first, then the sampler,
    with every other option at its default; `timed_calls` cells plus `certified`."""
    cell = timed_calls(
        code, {"kind": "css", "search_encoding": encoding, "threads": threads}, repeats=repeats, timeout=timeout
    )
    return cell | {"certified": cell["status"] == "ok" and cell["certificate_scope"] in CERTIFIED_SCOPES}


def full_group(order: int | None, default: dict[str, Any]) -> str:
    """What the default call says of a group of `order`: `full` when it certified that order, `proper subgroup`
    when it certified a larger multiple, `inconsistent` for a contradiction, and `uncertified` without a proof."""
    try:
        return group_standing(order, default["order"] if default.get("certified") else None)
    except ValueError:
        return "inconsistent"


def zx_dualities(result: dict[str, Any], hx: np.ndarray, hz: np.ndarray) -> int | None:
    """Count group elements with H on every qubit.

    Map generators to component permutations and one I/H label per component.
    Count all-H elements in this image and multiply by the kernel order.
    Return None if a local action is not I/H or varies within a component.
    """
    n = hx.shape[1]
    zero_x, zero_z = np.zeros_like(hx), np.zeros_like(hz)
    parts = code_components(np.vstack([np.hstack([hx, zero_x]), np.hstack([zero_z, hz])]), tb=2)
    owner = np.empty(n, dtype=np.int64)
    for index, part in enumerate(parts):
        owner[list(part)] = index
    actions = []
    for generator in result["automorphisms"]["generators"]:
        image = np.asarray(generator, dtype=np.int64)
        axes = image[:n] // n * 2 + image[n : 2 * n] // n  # 1: X->X, Z->Z (I); 2: X->Z, Z->X (H)
        if not np.isin(axes, (1, 2)).all():
            return None
        labels = []
        for part in parts:
            values = set(axes[list(part)].tolist())
            if len(values) != 1:
                return None
            labels.append(int(values.pop() == 2))
        actions.append((tuple(int(owner[image[part[0]] % n]) for part in parts), tuple(labels)))
    count = len(parts)
    identity = (tuple(range(count)), (0,) * count)
    reached, frontier = {identity}, [identity]
    while frontier:
        perm, labels = frontier.pop()
        for other_perm, other_labels in actions:
            product = (
                tuple(other_perm[perm[c]] for c in range(count)),
                tuple(labels[c] ^ other_labels[perm[c]] for c in range(count)),
            )
            if product not in reached:
                reached.add(product)
                frontier.append(product)
    order = int(result["automorphisms"]["order_int"])
    return order // len(reached) * sum(all(labels) for _, labels in reached)


def _logical_kind(ops: list) -> str:
    """The kind of a logical circuit: identity, permutation (SWAPs), CX (CNOTs and SWAPs), H+CX or its gate names."""
    names = {op[0] for op in ops} - {"x", "y", "z"}
    if not names:
        return "identity"
    if names <= {"swap"}:
        return "permutation"
    if names <= {"swap", "cx"}:
        return "CX"
    if names <= {"h", "swap", "cx"}:
        return "H+CX"
    return "+".join(sorted(names))


def generator_actions(code: tuple, *, threads: int, timeout: float) -> tuple[str | None, int | None]:
    """The logical action of each generator of the check-rows group (counts per kind) and the logical order.

    Runs Traces on the tripled layout (the action `find_code_gates` and
    `find_logical_group` take), `find_code_gates(families="swap-transversal")`
    and `find_logical_group` on its group. `None` for a part that returns no
    result within `timeout`.
    """
    from collections import Counter

    options = {"kind": "css", "threads": threads, "timeout_sec": timeout}
    group = autkit.find_code_automorphisms(code, backend="traces", low_weight_method="none", **options)
    if group["status"] != "ok":
        return None, None
    gates = autkit.find_code_gates(code, families="swap-transversal", automorphisms=group, **options)
    block = gates["gates"]["swap-transversal"]
    actions = None
    if block["status"] == "ok":
        kinds = Counter(_logical_kind(gate["logical_ops"]) for gate in block["gates"])
        actions = ", ".join(f"{count} {kind}" for kind, count in sorted(kinds.items()))
    logical = autkit.find_logical_group(code, automorphisms=group, gates=None, **options)
    order = logical.get("order") if logical.get("status") == "ok" else None
    return actions, None if order is None else int(order)


def seconds(cell: dict[str, Any]) -> str:
    """A route's median time, or its status when it returned no group."""
    return f"{cell['sec']:.3f}" if cell["status"] == "ok" else str(cell["status"])


def print_table(header: Sequence[str], body: Sequence[Sequence[Any]]) -> None:
    """Print right-aligned columns."""
    lines = [[str(cell) for cell in line] for line in (header, *body)]
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    for index, line in enumerate(lines):
        print("  ".join(cell.rjust(width) for cell, width in zip(line, widths, strict=True)))
        if index == 0:
            print("  ".join("-" * width for width in widths))


def write_outputs(directory: Path, settings: dict[str, Any], rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write results.json, results.csv and summary.md."""
    kept = [{key: value for key, value in row.items() if key != "result"} for row in rows]
    write_json(directory / "results.json", {"host": host_info(), "settings": settings, "rows": kept})
    write_csv(directory / "results.csv", kept)
    (directory / "summary.md").write_text(markdown_table(kept, columns))


def _consistent_with_reference(cell: dict[str, Any], meta: dict[str, Any]) -> bool:
    """Check certified orders against references and uncertified orders against full references."""
    reference, scope = meta.get("aut_order"), meta.get("aut_order_scope")
    if cell["order"] is None or reference is None:
        return True
    if cell["group_scope"] == "full-code-group" or cell.get("certificate_scope") in CERTIFIED_SCOPES:
        return reference_ok(cell["order"], reference, scope)
    return scope != "full" or reference % cell["order"] == 0


BACKEND_OPTIONS: dict[str, dict[str, Any]] = {
    "traces": {"backend": "traces"},
    "nauty": {"backend": "nauty"},
    "desauto": {"backend": "desauto"},
    "desauto_matrix": {"backend": "desauto", "engine_options": {"desauto_mode": "matrix"}},
}
BACKENDS = tuple(BACKEND_OPTIONS)


def backend_row(
    family: str, case: str, meta: dict[str, Any], options: dict[str, Any], *, repeats: int, timeout: float
) -> tuple[dict[str, Any], dict[str, Any] | None, tuple[np.ndarray, np.ndarray]]:
    """Run all backends; return the row, first successful result and code.

    Errors, inconsistent repeats, differing backend orders and no successful
    backend fail the row. A full reference order must match; an uncertified
    reference order must divide the returned order. A timeout does not fail
    a row when another backend succeeds.
    """
    code = css(f"{family}/{case}")
    row: dict[str, Any] = {"code": f"[[{meta['n']},{meta['k']}]]", "case": case, "n": meta["n"], "k": meta["k"]}
    cells = {}
    for backend in BACKENDS:
        cell = timed_calls(code, {**options, **BACKEND_OPTIONS[backend]}, repeats=repeats, timeout=timeout)
        cells[backend] = cell
        row.update({f"{backend}_{key}": cell[key] for key in ("status", "order", "sec", "error")})
        print(
            f"{case:12s} {backend:14s} {cell['status']:8s} order={cell['order']!s:>9s} {cell['sec'] or 0:8.3f}s",
            flush=True,
        )
    # A timeout is a measured outcome (`$-$` in the table); an error or inconsistent repeats are failures.
    problems = [
        f"{b}: {c['status']} {c['error']}".strip() for b, c in cells.items() if c["status"] not in ("ok", "timeout")
    ]
    orders = {cell["order"] for cell in cells.values() if cell["status"] == "ok"}
    if not orders:
        problems.append("no backend returned a group")
    if len(orders) > 1:
        problems.append(f"backends disagree: {sorted(orders)}")
    row["order"] = next(iter(orders)) if len(orders) == 1 else None
    reference, scope = meta.get("aut_order"), meta.get("aut_order_scope")
    if row["order"] is not None and not reference_ok(row["order"], reference, scope):
        problems.append(f"order {row['order']} contradicts meta.json {reference}")
    found = next((cell["result"] for cell in cells.values() if cell["status"] == "ok"), None)
    row["components"] = found["raw"]["direct_sum"]["component_count"] if found else None
    row["reference_order"], row["reference_scope"] = reference, scope
    row["problems"] = "; ".join(problems)
    return row, found, code


def backend_seconds(row: dict[str, Any]) -> list[str]:
    """Each backend's median time, or its status when it returned no group."""
    return [seconds({"status": row[f"{b}_status"], "sec": row[f"{b}_sec"]}) for b in BACKENDS]


def report(
    rows: list[dict[str, Any]],
    directory: Path,
    settings: dict[str, Any],
    *,
    columns: list[str],
    header: list[str],
    body: list[list[Any]],
) -> int:
    """Write the outputs, print the table and the failures, and return the exit code."""
    write_outputs(directory, settings, rows, columns)
    print()
    print_table([*header, "ok"], [[*line, "yes" if row["ok"] else "NO"] for line, row in zip(body, rows, strict=True)])
    for row in rows:
        if not row["ok"]:
            print(f"FAIL {row['code']}: {row['problems']}")
    print(f"results: {directory}")
    return 0 if all(row["ok"] for row in rows) else 1


SEARCH_LANES = {"rows": "check rows", "ge": "GE", "stern": "Stern", "default": "default call"}


def search_comparison_main(family: str, *, encoding: str, argv: list[str] | None) -> int:
    """Compare check rows, random-GE and Stern with Traces on a CSS family.

    All calls use `decompose=True` and `max_exhaustive_rows=0`, so the samplers
    search every code rather than enumerating small ranks or certifying first.
    By default (`--stop saturation`), both searches use the shipped saturation
    stop (one-more test below 0.005 with `saturationMinHits=6` over every class
    up to the rank frontier); `--stop stable` disables the saturation stop and
    stops after `stab_target=STAB_TARGET` (100) unchanged stability batches.
    A row fails on errors, inconsistent repeats or no successful call.
    Each search order must be a multiple of the check-row order. Certified
    orders must match full references or be multiples of uncertified references.
    Uncertified orders must divide full references.
    """
    parser = family_parser(family, f"Traces on codes/{family}: check rows, random-GE and Stern.")
    parser.add_argument(
        "--stop",
        choices=("saturation", "stable"),
        default="saturation",
        help="the searches' stop: the shipped saturation stop (one-more test < 0.005 with saturationMinHits=6, "
        "default), or STAB_TARGET unchanged stability batches with saturationTarget=0",
    )
    parser.add_argument("--verify", action="store_true", help="check each returned generator and order after timing")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    base = {"kind": "css", "backend": "traces", "search_encoding": encoding, "decompose": True, "threads": args.threads}
    stop = {"stab_target": STAB_TARGET, "low_weight_params": {"saturationTarget": 0.0}} if args.stop == "stable" else {}
    lanes = {
        "rows": {**base, "low_weight_method": "none"},
        # max_exhaustive_rows=0: the sampler runs at every rank, without the enumeration or certification first.
        "ge": {**base, "low_weight_method": "random-ge", "max_exhaustive_rows": 0, **stop},
        "stern": {**base, "low_weight_method": "stern", "max_exhaustive_rows": 0, **stop},
        # The shipped default (certification first), in the family's encoding.
        "default": {"kind": "css", "search_encoding": encoding, "threads": args.threads},
    }
    rows = []
    for case, meta in family_cases(family, args.code, args.max_n):
        code = css(f"{family}/{case}")
        row: dict[str, Any] = {"code": f"[[{meta['n']},{meta['k']}]]", "case": case, "n": meta["n"], "k": meta["k"]}
        cells = {
            lane: timed_calls(code, options, repeats=args.repeats, timeout=args.timeout_sec)
            for lane, options in lanes.items()
        }
        problems = [
            f"{lane}: {c['status']} {c['error']}".strip()
            for lane, c in cells.items()
            if c["status"] not in ("ok", "timeout")
        ]
        if all(c["status"] != "ok" for c in cells.values()):
            problems.append("no lane returned a group")
        if args.verify:
            hx, hz = code
            matrix = np.block([[hx, np.zeros_like(hx)], [np.zeros_like(hz), hz]])
            blocks = 2 if encoding == "two_block" else 3
            if blocks == 3:
                matrix = qpcm(matrix)
            for lane, cell in cells.items():
                if cell["status"] != "ok":
                    continue
                try:
                    generators = cell["result"]["automorphisms"]["generators"]
                    checked = verify_matrix_group(matrix, generators, tb=blocks)["order"]
                    row[f"{lane}_verified_order"] = checked
                    if checked != cell["order"]:
                        problems.append(f"{lane}: verified order {checked} differs from {cell['order']}")
                except (KeyError, ValueError) as exc:
                    problems.append(f"{lane}: generator verification failed: {exc}")
        for lane, cell in cells.items():
            keys = ("status", "order", "group_scope", "certificate_scope", "sec", "stop")
            row.update({f"{lane}_{key}": cell[key] for key in keys})
            if not _consistent_with_reference(cell, meta):
                problems.append(f"{lane} order {cell['order']} contradicts meta.json {meta.get('aut_order')}")
        floor = cells["rows"]["order"]
        problems.extend(
            f"{lane} order {cells[lane]['order']} is not a multiple of {floor}"
            for lane in ("ge", "stern")
            # A search cut off by its cutoff holds incomplete classes, whose group need not contain the check rows'.
            if floor and cells[lane]["order"] and cells[lane]["order"] % floor and cells[lane]["stop"] != "timeout"
        )
        found = next((c["result"] for c in cells.values() if c["status"] == "ok"), None)
        row["components"] = found["raw"]["direct_sum"]["component_count"] if found else None
        row["reference_order"], row["reference_scope"] = meta.get("aut_order"), meta.get("aut_order_scope")
        row["problems"] = "; ".join(problems)
        row["ok"] = not problems
        rows.append(row)
        print(
            f"{case:12s} "
            + "   ".join(f"{lane} {cells[lane]['order']!s:>10s} {cells[lane]['sec'] or 0:7.3f}s" for lane in lanes),
            flush=True,
        )

    def lane_cells(row: dict[str, Any], lane: str) -> list[Any]:
        return [row[f"{lane}_order"], seconds({"status": row[f"{lane}_status"], "sec": row[f"{lane}_sec"]})]

    def certified(row: dict[str, Any]) -> str:
        return "yes" if row["default_certificate_scope"] in CERTIFIED_SCOPES else "no"

    columns = ["code", "components", *(f"{lane}_{key}" for lane in lanes for key in ("order", "sec")), "ok"]
    return report(
        rows,
        out_dir(args.out_dir, family),
        {**vars(args), "lanes": lanes},
        columns=columns,
        header=[
            "code",
            "components",
            *(f"{name} {what}" for name in SEARCH_LANES.values() for what in ("order", "(s)")),
            "certified",
        ],
        body=[
            [r["code"], r["components"], *(cell for lane in lanes for cell in lane_cells(r, lane)), certified(r)]
            for r in rows
        ],
    )
