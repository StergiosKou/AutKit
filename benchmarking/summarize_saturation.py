"""Per-code table of a run_saturation directory: the best class found and each method's outcome.

The best u1 of a code is the largest count at its smallest weight across the runs and the manifest reference. A run is
`best` when it found that weight and count, `incomplete` when it found the weight but fewer words, `wrong-w1` when its
lightest class is heavier, `capped` when it stopped before saturating (time cap or a resource limit; its count is a
lower bound), and `error` when it failed.

    python -m benchmarking.summarize_saturation runs/sat
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from benchmarking._common import DATA_DIR
from benchmarking.run_saturation import METHODS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, help="A run_saturation output directory.")
    parser.add_argument("--output", type=Path, help="Summary TSV (default: <runs>.tsv).")
    parser.add_argument("--cap", type=float, help="Count runs longer than this many seconds as capped.")
    args = parser.parse_args(argv)
    rows = summary_rows(read_runs(args.runs), args.cap)
    output = args.output or args.runs.with_suffix(".tsv")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, delimiter="\t", lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} codes -> {output}")
    for method in METHODS:
        flags = [row[f"{method}_flag"] for row in rows if f"{method}_flag" in row]
        if not flags:
            continue
        seconds = [
            row[f"{method}_sec"]
            for row in rows
            if row.get(f"{method}_stop") == "saturated" and row.get(f"{method}_sec") is not None
        ]
        counts = {flag: flags.count(flag) for flag in ("capped", "best", "incomplete", "wrong-w1", "error")}
        median = f"{statistics.median(seconds):.1f}s" if seconds else "n/a"
        print(
            f"{method:13s} capped {counts['capped']}  best {counts['best']}  incomplete {counts['incomplete']}  "
            f"wrong-w1 {counts['wrong-w1']}  error {counts['error']}  of {len(flags)}  "
            f"saturated time median {median}"
        )
    return 0


def read_runs(directory: Path) -> list[dict]:
    """The job records of a run_saturation output directory."""
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]


def summary_rows(records: list[dict], cap: float | None = None) -> list[dict]:
    """One row per code, by increasing n: best w1 and u1, and per method its flag, u1, seconds and stop reason.

    With `cap`, a run that saturated after more than `cap` seconds is reported as capped, so runs made with a longer
    time limit compare with the rest.
    """
    if not records:
        return []
    by_code: dict[str, dict[str, dict]] = {}
    for record in records:
        if (
            cap is not None
            and record["stop_reason"] == "saturated"
            and record.get("seconds") is not None
            and record["seconds"] > cap
        ):
            record = record | {"stop_reason": "timeout"}
        by_code.setdefault(record["code"], {})[record["method"]] = record
    reference = _reference_u1(records[0]["dataset"])
    rows = []
    for code, runs in sorted(by_code.items(), key=lambda item: (next(iter(item[1].values()))["n"], item[0])):
        candidates = [(run["w1"], run["u1"]) for run in runs.values() if run.get("w1") and run.get("u1") is not None]
        if code in reference:
            candidates.append(reference[code])
        # Every run of a code without a reference can fail: it then has no best class.
        best_w1 = min((w1 for w1, _ in candidates), default=None)
        best_u1 = max((u1 for w1, u1 in candidates if w1 == best_w1), default=None)
        row = {
            "code": code,
            "n": next(iter(runs.values()))["n"],
            "best_w1": best_w1,
            "best_u1": best_u1,
            "reference": f"{reference[code][0]}:{reference[code][1]}" if code in reference else "",
        }
        for method in (method for method in METHODS if method in runs):
            run = runs[method]
            row[f"{method}_flag"] = _flag(run, best_w1, best_u1)
            row[f"{method}_u1"] = run.get("u1")
            row[f"{method}_sec"] = None if run.get("seconds") is None else round(run["seconds"], 1)
            row[f"{method}_stop"] = run["stop_reason"]
        rows.append(row)
    return rows


def _flag(run: dict, best_w1: int | None, best_u1: int | None) -> str:
    if run["stop_reason"] == "error" or not run.get("w1") or best_w1 is None or best_u1 is None:
        return "error"
    if run["stop_reason"] != "saturated":
        # The time cap, or a memory or row limit: the run never saturated, so its count is a lower bound.
        return "capped"
    if run["w1"] != best_w1:
        return "wrong-w1"
    return "best" if run["u1"] == best_u1 else "incomplete"


def _reference_u1(dataset: str) -> dict[str, tuple[int, int]]:
    with (DATA_DIR / "manifest.tsv").open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return {
            row["code"]: (int(row["w1"]), int(row["u1"])) for row in rows if row["dataset"] == dataset and row["u1"]
        }


if __name__ == "__main__":
    raise SystemExit(main())
