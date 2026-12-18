"""Gate, logical-group, membership and embedded-code searches on CSS codes.

One Desauto automorphism search feeds `find_code_gates` and
`find_logical_group`, for the automorphism group and, when fold gates exist,
for the automorphism and fold gates together; codes with n >= 4 also run an all-pairs embedded search.
`--membership` adds logical-gate membership queries. `--clifford-k` adds full
Sp(2k,2) and local Sp(2,2)^k control groups. Errors, failed or partial calls
and wrong checked answers fail the run; timeouts alone do not.

    python -m benchmarking.bench_gates --code steane_7_1_3 --clifford-k 1,2,4,8
    python -m benchmarking.bench_gates --code qgpu/n24_k8_d3 --membership
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

import autkit

# Shared defaults have no public export.
from autkit._defaults import DEFAULT_SEED, DEFAULT_TIMEOUT_SEC
from autkit.logical.group import full_clifford_order  # Order formula; no public equivalent.
from benchmarking._common import (
    css,
    FAMILIES,
    TIERS,
    Code,
    code_params,
    gf2_rank,
    host_info,
    low_weight_stop,
    markdown_table,
    out_dir,
    polar_order,
    select,
    timed,
    warm_up,
    write_csv,
    write_json,
)

GATES = (("H_0", "automorphism"), ("H_0", "transversal"), ("S_0", "transversal"), ("T[0]", "transversal"))
COLUMNS = ["code", "call", "answer", "group_scope", "status", "sec"]
# Logical orders of the full automorphism groups (modulo logical Paulis): Steane and [[4,2,2]]
# from the Magma code-table reference, polar from the formula 2^(n-1) |GL(m,2)| for m >= 3.
KNOWN_LOGICAL = {
    "steane_7_1_3": 6,
    "css_4_2_2": 36,
    **{f"polar_{1 << m}": polar_order(m) // 2 for m in (3, 4, 6)},
}


def _gate_counts(result: dict) -> str:
    """`family=count` for each gate family that ran."""
    families = result.get("gates") or {}
    return " ".join(f"{name}={block.get('count')}" for name, block in families.items() if isinstance(block, dict))


def _family_hits(result: dict) -> dict:
    """Standard targets of a logical-group result: count and hits per gate family."""
    hits = Counter(name.split("_", 1)[0] for name in result.get("gates_found") or [])
    return {"targets": len(result.get("gates") or {}), "hits": " ".join(f"{f}={c}" for f, c in sorted(hits.items()))}


def _embedded_fields(hx: np.ndarray, n: int, k: int) -> dict:
    """Embedded qubit count of an all-pairs embedded result, with the local-phase exponents."""
    rx = gf2_rank(hx)
    n_embedded = n * (n + 1) // 2
    return {
        "n_embedded": n_embedded,
        "diag_exponent": n_embedded - rx * (rx + 1) // 2 - rx * k,
        "logical_diag_exponent": k * (k + 1) // 2,
    }


def run_code(
    code,
    *,
    seed: int,
    threads: int,
    timeout_sec: float,
    low_weight_timeout_sec: float,
    membership: bool,
    families: str | tuple[str, ...] = "auto",
) -> list[dict]:
    """Time each gate/membership call on one CSS code."""
    hx, hz = code.load()
    css = {"hx": hx, "hz": hz}
    n, k = code_params(code)
    rows = []

    def record(call: str, fn, *args, answer=None, extra=None, **kwargs):
        try:
            result, seconds = timed(fn, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - keep failed calls in the table
            rows.append({"code": code.name, "call": call, "status": f"error: {exc}"[:120], "sec": None})
            return None
        status = result.get("status", "ok") if isinstance(result, dict) else getattr(result, "status", "ok")
        row = {"code": code.name, "n": n, "k": k, "call": call, "answer": answer(result) if answer else None}
        row["status"] = status
        rows.append({**row, **(extra(result) if extra else {}), "sec": seconds})
        return result

    common = {"seed": seed, "threads": threads, "timeout_sec": timeout_sec}
    aut = record(
        "find_code_automorphisms",
        autkit.find_code_automorphisms,
        css,
        kind="css",
        backend="desauto",
        low_weight_timeout_sec=low_weight_timeout_sec,
        answer=lambda r: (r.get("automorphisms") or {}).get("order_int"),
        extra=lambda r: {
            "group_scope": (r.get("automorphisms") or {}).get("group_scope"),
            "low_weight_stop": low_weight_stop(r.get("raw") or {}),
        },
        **common,
    )
    if aut is None:
        return rows
    gates = record(
        "find_code_gates",
        autkit.find_code_gates,
        css,
        automorphisms=aut,
        families=families,
        answer=_gate_counts,
        **common,
    )
    logical = record(
        "find_logical_group",
        autkit.find_logical_group,
        css,
        automorphisms=aut,
        answer=lambda r: r.get("order"),
        extra=lambda r: {**_family_hits(r), "group_scope": r.get("group_scope"), "abelian": r.get("abelian")},
        **common,
    )
    known = KNOWN_LOGICAL.get(code.name)
    if (
        logical is not None
        and known is not None
        and logical.get("group_scope") == "full-code-group"
        and logical.get("status") == "ok"
    ):
        rows[-1]["known_order"] = known
        rows[-1]["ok"] = int(logical["order"]) == known
    if gates is not None and (gates.get("gates") or {}).get("fold", {}).get("count"):
        # The automorphism and fold gates together, modulo logical Paulis.
        record(
            "find_logical_group automorphism+fold",
            autkit.find_logical_group,
            css,
            group=["swap-transversal", "fold"],
            automorphisms=gates,
            answer=lambda r: r.get("order"),
            extra=lambda r: {
                **_family_hits(r),
                "group_scope": r.get("group_scope"),
                "abelian": r.get("abelian"),
                "full_clifford_group": r.get("full_clifford_group"),
            },
            **common,
        )
    for gate, group in GATES if membership else ():
        record(
            f"membership {gate} ({group})",
            autkit.logical_gate_membership,
            css,
            gate,
            group=group,
            automorphisms=aut,
            answer=lambda r: r.get("member"),
            **common,
        )
    if n >= 4:
        record(
            "embedded all-pairs",
            autkit.find_code_automorphisms,
            {"hx": hx, "hz": hz},
            kind="embedded",
            backend="desauto",
            embedding=autkit.EmbeddingSpec.all_weight_2(n),
            answer=lambda r: r["automorphisms"]["order"],
            extra=lambda r: {**_embedded_fields(hx, n, k), "group_scope": r["automorphisms"]["group_scope"]},
            **common,
        )
    return rows


def clifford_controls(ks: list[int], *, timeout_sec: float) -> list[dict]:
    """Order and CNOT_(0,1) membership of full Sp(2k,2) and local Sp(2,2)^k from generator matrices."""
    rows = []
    for k in ks:
        local = [autkit.clifford_matrix(f"{g}_{i}", k) for g in ("H", "S") for i in range(k)]
        full = local + [autkit.clifford_matrix(f"CNOT_({i},{i + 1})", k) for i in range(k - 1)]
        target = autkit.clifford_matrix("CNOT_(0,1)" if k > 1 else "H_0", k)
        for group, generators in (("Sp(2k,2)", full), ("Sp(2,2)^k", local)):
            if k == 1 and group == "Sp(2,2)^k":
                continue
            result, seconds = timed(
                autkit.logical_gate_membership, None, target, group=generators, k=k, timeout_sec=timeout_sec
            )
            known = full_clifford_order(k) if group == "Sp(2k,2)" else 6**k
            answer = result.get("order")
            # A stop at the deadline is a timeout; a stop at an orbit or generator bound leaves it undecided.
            status = result["status"]
            rows.append(
                {
                    "code": f"{group} k={k}",
                    "call": "clifford_group_contains",
                    "k": k,
                    "answer": answer,
                    "member": result.get("member"),
                    "status": status,
                    "error": result.get("error"),
                    "known_order": known,
                    # The target is CNOT_(0,1) (H_0 for k = 1): in Sp(2k,2), and outside Sp(2,2)^k for k > 1.
                    "ok": (answer is None or int(answer) == known)
                    and result.get("member") in (None, group == "Sp(2k,2)"),
                    "sec": seconds,
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", default="small", choices=(*TIERS, "all"))
    parser.add_argument(
        "--code",
        action="append",
        default=[],
        help="restrict to named panel codes or CSS corpus cases such as qgpu/n24_k8_d3 (repeatable)",
    )
    parser.add_argument(
        "--family", action="append", default=[], choices=sorted(FAMILIES), help="add a corpus family (repeatable)"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=0, help="worker threads; 0 = available CPUs")
    parser.add_argument("--clifford-k", default="", help="comma-separated k for the synthetic Clifford controls")
    parser.add_argument(
        "--low-weight-timeout-sec", type=float, default=10.0, help="low-weight cutoff of each automorphism search"
    )
    parser.add_argument(
        "--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC, help="call deadline of every timed call"
    )
    parser.add_argument("--membership", action="store_true", help="also time logical_gate_membership per code")
    parser.add_argument(
        "--families",
        default="auto",
        help="comma-separated find_code_gates families (default: auto), such as diagonal,fold",
    )
    parser.add_argument("--out-dir", default=None, help="default: benchmarking/runs/gates_<stamp>")
    args = parser.parse_args(argv)

    cases = [name for name in args.code if "/" in name]
    named = [name for name in args.code if name not in cases]
    codes = select(args.tier, named, args.family) if named or args.family or not args.code else []
    codes += [Code(name, "corpus", "css", lambda name=name: css(name), None) for name in cases]
    rows = []
    controls = [int(token) for token in args.clifford_k.split(",") if token.strip()]
    tokens = tuple(token.strip() for token in args.families.split(",") if token.strip())
    families = tokens[0] if tokens in (("auto",), ("all",)) else tokens
    batches = [
        lambda code=code: run_code(
            code,
            seed=args.seed,
            threads=args.threads,
            timeout_sec=args.timeout_sec,
            low_weight_timeout_sec=args.low_weight_timeout_sec,
            membership=args.membership,
            families=families,
        )
        for code in codes
        if code.kind == "css"
    ]
    # The automorphism search of the first code, warmed on another code with the same options.
    first = next((code for code in codes if code.kind == "css"), None)
    if first is not None:
        warm_up(
            code_params(first)[0],
            kind="css",
            backend="desauto",
            low_weight_timeout_sec=args.low_weight_timeout_sec,
            seed=args.seed,
            threads=args.threads,
            timeout_sec=args.timeout_sec,
        )
    for batch in [*batches, lambda: clifford_controls(controls, timeout_sec=args.timeout_sec)]:
        for row in batch():
            rows.append(row)
            sec = "-" if row["sec"] is None else f"{row['sec']:.3f}s"
            print(
                f"{row['code']:14s} {row['call']:34s} {row.get('answer')!s:>18s} {row['status']:8s} {sec}", flush=True
            )

    directory = out_dir(args.out_dir, "gates")
    write_json(directory / "results.json", {"host": host_info(), "settings": vars(args), "rows": rows})
    write_csv(directory / "results.csv", rows)
    (directory / "summary.md").write_text(markdown_table(rows, COLUMNS), encoding="utf-8")
    print(f"results: {directory}")
    # Timeouts and undecided controls are recorded without failing the run.
    failed = [
        row
        for row in rows
        if str(row["status"]).startswith("error")
        or row["status"] in ("failed", "partial", "not-applicable")
        or row.get("ok") is False
    ]
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
