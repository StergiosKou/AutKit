"""Automorphism and fold gates of the affine-permutation codes, and the group they generate.

For every case of `codes/affine_permutation`, with seed 7:

1. `find_code_automorphisms(kind="css", backend="traces",
   low_weight_method="none")`: the automorphism group of the check rows on
   the tripled QPCM layout (a subgroup of the code's group; its order is
   checked against `meta.json`).
2. `find_code_gates(families=("swap-transversal", "fold"),
   automorphisms=<1>, family_orders=False, derive_involutions=True)`: the
   automorphism gates and the fold gates of every involution class
   (`derived_search_complete` says the search covered every class). With
   `--qasm-dir` the physical circuits are written as QASM, Pauli correction
   first; for k <= 64, or with `--logical-qasm`, the logical QASM and the JSON
   records come from `find_code_gates(out_dir=..., export_formats=("qasm",
   "json"))`.
3. The structure (`benchmarking/_apm_structure.py`): whether Aut is
   dihedral `Z_m ⋊ Z_2` (with ZX-duality reflections), the logical image `L`
   of Aut (order, abelian), and the group `<Aut, Fold>` modulo logical
   Paulis. Without fold gates it is `L`. With fold gates it is
   `SL_2(F2[x]/(x^m - 1))` when every generator is a 2 x 2 matrix over
   `F2[M]` and the fold gates span its elementary matrices
   ("structure-verified"); otherwise its order is bounded. Both claims need a
   complete fold search.
4. Targeted gates: a logical gate on one qubit (H, S, ...) has
   `rank(g - I) <= 2`, a CX or CZ on two has rank 2. A rank lower bound of at
   least 3 over `<Aut, Fold> \\ {1}` excludes them in every logical basis.

`--explain-folds` adds `fold_verdicts.csv`: per involution class and plane,
whether a fold gate was kept and, if not, why.

    python -m benchmarking.bench_affine_permutation_gates --max-n 2304 --explain-folds
    python -m benchmarking.bench_affine_permutation_gates --code n1104_k556 --qasm-dir benchmarking/runs/apm_gates
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import autkit
from autkit.logical.gate_export import ops_to_qasm
from autkit.matrix_io import parse_binary_matrix_text

# The structure check needs logical actions at any k (`clifford_matrix` stops at
# 1024 logical qubits) and of arbitrary group elements: these two helpers give them.
from autkit.quantum.css_actions import css_actions
from autkit.quantum.pauli_tableau import ops_to_symplectic
from benchmarking._apm_structure import fold_group_structure, group_structure, logical_image
from benchmarking._common import css, format_large_order, markdown_table, out_dir, timed, write_csv
from benchmarking._css_family import family_cases, report

FAMILY = "affine_permutation"
# Traces on the tripled QPCM layout (the action the gate stage reuses): 2.2 s on
# [[9216,4612]], where Desauto on the same layout takes about 180 s.
AUTOMORPHISM_OPTIONS = {"kind": "css", "backend": "traces", "low_weight_method": "none", "decompose": True}
GATE_OPTIONS = {
    "kind": "css",
    "families": ("swap-transversal", "fold"),
    "family_orders": False,
    "derive_involutions": True,
}
SEED = 7
EXPORT_FORMATS = ("qasm", "json")
# Logical circuits grow as k^2 gates: above this k only the physical circuits are written.
LOGICAL_QASM_MAX_K = 64
_PLANE_NAMES = {"z": "Z-plane CZ", "x": "X-plane XCX", "y": "Y-plane YCY"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", action="append", default=[], help="restrict to named cases (repeatable)")
    parser.add_argument("--max-n", type=int, default=0, help="maximum qubit count; 0 runs all")
    parser.add_argument("--threads", type=int, default=0, help="worker threads; 0 = available CPUs")
    parser.add_argument("--timeout-sec", type=float, default=0.0, help="deadline per call in seconds; 0 = none")
    parser.add_argument(
        "--qasm-dir",
        default=None,
        help=f"write each code's physical gate circuits as QASM under this folder (and, for k <= {LOGICAL_QASM_MAX_K}, "
        "the logical QASM and the JSON records)",
    )
    parser.add_argument(
        "--logical-qasm", action="store_true", help="with --qasm-dir, also write the logical QASM and JSON at any k"
    )
    parser.add_argument(
        "--explain-folds",
        action="store_true",
        help="write fold_verdicts.csv: per involution class and plane, whether a fold gate was kept and why not",
    )
    parser.add_argument("--out-dir", default=None, help=f"default: benchmarking/runs/{FAMILY}_gates_<stamp>")
    return parser


def _fold_summary(block: dict[str, Any]) -> str:
    planes = Counter(str(gate.get("fold_plane")) for gate in block.get("gates") or [])
    return ", ".join(f"{count} {_PLANE_NAMES.get(plane, plane)}" for plane, count in sorted(planes.items())) or "none"


def _logical_rows(block: dict[str, Any]) -> np.ndarray:
    basis = block["logical_basis"]
    lx, lz = (parse_binary_matrix_text(basis[key], strip_separators=True) for key in ("lx", "lz"))
    return np.vstack([lx, lz]).astype(np.uint8)


def _write_physical_qasm(folder: Path, gates: dict[str, Any], n: int) -> int:
    """The physical circuit of every gate, Pauli correction first, as `<family>/gate_<i>_physical.qasm`."""
    count = 0
    for family, block in gates.items():
        for index, gate in enumerate(block.get("gates") or []):
            path = folder / "gates" / family / f"gate_{index:03d}_physical.qasm"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(ops_to_qasm(gate["physical_ops"], n_qubits=n, label=f"physical {gate['id']}"))
            count += 1
    return count


def run_case(
    case: str, meta: dict[str, Any], args: argparse.Namespace, verdicts: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """One code: the searches, the structure and the timings; `verdicts` collects the per-class fold outcomes."""
    hx, hz = css(f"{FAMILY}/{case}")
    n = int(hx.shape[1])
    timeout = args.timeout_sec or None
    aut, aut_sec = timed(
        autkit.find_code_automorphisms,
        (hx, hz),
        seed=SEED,
        threads=args.threads,
        timeout_sec=timeout,
        **AUTOMORPHISM_OPTIONS,
    )
    row: dict[str, Any] = {"code": case, "n": n, "k": meta.get("k"), "problems": []}
    if aut["status"] != "ok":
        row.update(status=aut["status"], aut_sec=round(aut_sec, 3), ok=False)
        row["problems"].append(f"automorphism search {aut['status']}")
        return row
    folder = Path(args.qasm_dir) / case if args.qasm_dir else None
    full_export = folder is not None and (args.logical_qasm or int(meta.get("k", 0)) <= LOGICAL_QASM_MAX_K)
    export: dict[str, Any] = {"out_dir": folder, "export_formats": EXPORT_FORMATS} if full_export else {}
    gates, gates_sec = timed(
        autkit.find_code_gates,
        (hx, hz),
        automorphisms=aut,
        seed=SEED,
        threads=args.threads,
        timeout_sec=timeout,
        include_diagnostics=bool(args.explain_folds),
        **GATE_OPTIONS,
        **export,
    )
    row["gates_sec"] = round(gates_sec, 3)
    if gates["status"] != "ok":
        row.update(status=gates["status"], aut_sec=round(aut_sec, 3), ok=False)
        row["problems"].append(f"gates {gates['status']}: {gates.get('errors') or gates.get('warnings')}")
        return row
    fold, swap = gates["gates"]["fold"], gates["gates"]["swap-transversal"]
    if verdicts is not None:
        verdicts.extend({"code": case, **{k: v for k, v in item.items()}} for item in fold["class_verdicts"])
    order = int(aut["automorphisms"]["order"])
    row.update(
        k=int(gates["code"]["k"]),
        aut_order=order,
        aut_generators=len(aut["automorphisms"]["generators"]),
        fold_count=int(fold["count"]),
        fold_gates=_fold_summary(fold),
        fold_complete=bool(fold["derived_search_complete"]),
        aut_sec=round(aut_sec, 3),
    )
    if order != int(meta["aut_order"]):
        row["problems"].append(f"|Aut| {order} != meta {meta['aut_order']}")
    started = time.perf_counter()
    s_symp = np.block([[hx, np.zeros_like(hx)], [np.zeros_like(hz), hz]]).astype(np.uint8)
    logicals = _logical_rows(fold)
    engine = css_actions(s_symp, logicals, threads=args.threads)
    if engine is None:
        raise RuntimeError(f"{case}: the code is not CSS with paired logicals")
    generators = [np.asarray(g, dtype=np.int64) for g in aut["automorphisms"]["generators"]]
    structure = group_structure(generators, n)
    image = logical_image(engine, generators)
    row.update(
        dihedral=bool(structure["dihedral"]),
        cyclic=bool(structure["cyclic"]),
        m=structure["m"],
        zx_reflections=structure.get("reflections_zx_duality"),
        fixed_point_free_reflections=structure.get("reflections_fixed_point_free"),
        logical_order=int(image["order"]),
        logical_abelian=bool(image["abelian"]),
    )
    k = int(engine.k)
    folds = [ops_to_symplectic(gate["logical_symplectic_ops"], n_qubits=k) for gate in fold["gates"]]
    complete = row["fold_complete"]
    if not folds:
        method = "exact: no fold gates, the logical image L" if complete else "lower bound: the logical image L"
        row.update(group_order=str(image["order"]), group_method=method)
        row.update(rank_bound=image["least_rank"], rank_bound_kind="least rank" if complete else "upper bound")
    elif structure["dihedral"]:
        actions = engine.automorphism_actions([structure["translation"], structure["reflection"], *generators])
        uacts = [np.asarray(g["uact"], dtype=np.uint8) for g in actions["generators"]]
        found = fold_group_structure(uacts[0], uacts[1], uacts[2:], folds)
        row.update(rank_bound=found["r_min"], rank_bound_kind="lower bound")
        row["ring"] = f"F2[x]/({found['minimal_polynomial']})"
        row["ring_is_group_algebra"] = found["minimal_polynomial"] == f"x^{structure['m']} + 1"
        if found["verified"] and complete:
            row.update(group_order=str(found["order"]), group_method=f"structure-verified: SL_2({row['ring']})")
        elif found["verified"]:
            row.update(group_order=None, group_method="partial fold search: SL_2 contains the generated group")
            row["problems"].append("the fold search was partial")
        else:
            row.update(group_order=None, group_method=f"bounds only: {found.get('failed')}")
            row["problems"].append(f"structure not verified: {found.get('failed')}")
    else:
        row.update(group_order=None, group_method="not determined: fold gates without dihedral structure")
        row["problems"].append("fold gates on a non-dihedral group")
    rank = row.get("rank_bound")
    lower = row.get("rank_bound_kind") in ("least rank", "lower bound")
    excluded = complete and lower and rank is not None and rank >= 3
    row["targeted_gates"] = "none in any basis" if excluded else "not excluded"
    row["structure_sec"] = round(time.perf_counter() - started, 3)
    row["total_sec"] = round(aut_sec + gates_sec + row["structure_sec"], 3)
    if folder is not None and full_export:
        files = [entry for block in (fold, swap) for entry in block.get("artifacts") or []]
        row["qasm_files"] = sum(1 for entry in files for key in entry if key.endswith("_qasm"))
    elif folder is not None:
        row["qasm_files"] = _write_physical_qasm(folder, gates["gates"], n)
    row["ok"] = not row["problems"]
    return row


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    directory = out_dir(args.out_dir, f"{FAMILY}_gates")
    rows = []
    verdicts: list[dict[str, Any]] | None = [] if args.explain_folds else None
    for case, meta in family_cases(FAMILY, args.code, args.max_n):
        row = run_case(case, meta, args, verdicts)
        print(json.dumps({key: value for key, value in row.items() if key != "problems"}), flush=True)
        rows.append(row)
    if verdicts is not None:
        flat = [{**item, "reasons": "; ".join(item["reasons"])} for item in verdicts]
        write_csv(directory / "fold_verdicts.csv", flat)
        columns = ["code", "candidate", "cycle_type", "class_size", "plane", "outcome", "reasons"]
        (directory / "fold_verdicts.md").write_text(markdown_table(flat, columns))

    def structure(row: dict[str, Any]) -> str:
        if row.get("dihedral"):
            return f"D{row['m']}" + (" ZX" if row.get("zx_reflections") else "")
        if row.get("cyclic"):
            return f"Z{row['aut_order']}"
        return "other" if "dihedral" in row else "-"

    body = [
        [
            r["code"],
            r.get("aut_order"),
            structure(r),
            r.get("logical_order"),
            "yes" if r.get("logical_abelian") else "no",
            r.get("fold_gates"),
            "yes" if r.get("fold_complete") else "no",
            format_large_order(r.get("group_order"), missing=None),
            str(r.get("group_method", "")).split(":")[0],
            r.get("rank_bound"),
            r.get("aut_sec"),
            r.get("gates_sec"),
            r.get("structure_sec"),
        ]
        for r in rows
    ]
    settings = {
        **vars(args),
        "automorphism_options": AUTOMORPHISM_OPTIONS,
        "gate_options": {**GATE_OPTIONS, "families": list(GATE_OPTIONS["families"])},
        "seed": SEED,
        "export_formats": list(EXPORT_FORMATS) if args.qasm_dir else None,
        "logical_qasm_max_k": None if args.logical_qasm else LOGICAL_QASM_MAX_K,
    }
    columns = [
        "code",
        "aut_order",
        "dihedral",
        "cyclic",
        "m",
        "logical_order",
        "logical_abelian",
        "fold_count",
        "fold_gates",
        "fold_complete",
        "group_order",
        "group_method",
        "rank_bound",
        "rank_bound_kind",
        "targeted_gates",
        "aut_sec",
        "gates_sec",
        "structure_sec",
        "ok",
    ]
    return report(
        rows,
        directory,
        settings,
        columns=columns,
        header=[
            "code",
            "|Aut| (check rows)",
            "structure",
            "|L|",
            "L abelian",
            "fold gates",
            "complete",
            "|<Aut,Fold>|",
            "order from",
            "rank bound",
            "aut s",
            "gates s",
            "structure s",
        ],
        body=body,
    )


if __name__ == "__main__":
    raise SystemExit(main())
