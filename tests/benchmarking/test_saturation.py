"""Smoke test for the saturation benchmark on small code-table codes."""

from __future__ import annotations

import csv
import json

from benchmarking import _common, run_saturation, summarize_saturation


def test_datasets_load_with_their_manifest_shapes() -> None:
    gf2 = _common.read_dataset("gf2_clean")
    qecc = _common.read_dataset("qecc_k0")
    assert (len(gf2), len(qecc)) == (166, 253)
    assert [code["n"] for code in qecc] == list(range(3, 256))
    assert all(code["matrix"].shape == (code["k"], code["n"]) for code in gf2)
    assert all(code["matrix"].shape == (code["n"], 2 * code["n"]) for code in qecc)
    assert sum(int(code["components"]) > 1 for code in qecc) == 59


def test_every_method_saturates_small_codes_to_the_reference_u1(tmp_path) -> None:
    runs = tmp_path / "runs"
    argv = [
        "--dataset",
        "gf2_clean",
        "--codes",
        "n7k3",
        "n24k12",
        "--jobs",
        "2",
        "--seconds",
        "60",
        "--output",
        str(runs),
    ]
    assert run_saturation.main(argv) == 0
    assert len(list(runs.glob("*.json"))) == 6
    assert summarize_saturation.main([str(runs)]) == 0
    with runs.with_suffix(".tsv").open(newline="", encoding="utf-8") as handle:
        rows = {row["code"]: row for row in csv.DictReader(handle, delimiter="\t")}
    assert rows["n24k12"]["best_w1"] == "8" and rows["n24k12"]["best_u1"] == "759"
    for row in rows.values():
        for method in run_saturation.METHODS:
            assert row[f"{method}_flag"] == "best" and row[f"{method}_stop"] == "saturated"


def test_saturation_summary_edge_cases(tmp_path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert summarize_saturation.summary_rows([]) == []
    assert summarize_saturation.main([str(empty_dir)]) == 0

    # Non-Stern subset, non-reference all-error code, and non-saturated stops (trial-budget, vector-cap).
    subset_dir = tmp_path / "subset"
    subset_dir.mkdir()
    records = [
        {
            "dataset": "qecc_k0",
            "code": "unlisted_err",
            "n": 300,
            "k": 0,
            "method": "random-ge",
            "stop_reason": "error",
            "w1": None,
            "u1": None,
            "seconds": None,
        },
        {
            "dataset": "gf2_clean",
            "code": "n24k12",
            "n": 24,
            "k": 12,
            "method": "random-ge",
            "stop_reason": "trial-budget",
            "w1": 8,
            "u1": 759,
            "seconds": 2.5,
        },
        {
            "dataset": "gf2_clean",
            "code": "n24k12",
            "n": 24,
            "k": 12,
            "method": "random-ge-cc",
            "stop_reason": "vector-cap",
            "w1": 8,
            "u1": 500,
            "seconds": 1.5,
        },
    ]
    rows_err = summarize_saturation.summary_rows([records[0]])
    assert rows_err[0]["best_w1"] is None and rows_err[0]["random-ge_flag"] == "error"

    for idx, rec in enumerate(records[1:]):
        (subset_dir / f"{idx}.json").write_text(json.dumps(rec), encoding="utf-8")
    assert summarize_saturation.main([str(subset_dir)]) == 0
    rows_sub = summarize_saturation.summary_rows(summarize_saturation.read_runs(subset_dir))
    assert rows_sub[0]["random-ge_flag"] == "capped"
    assert rows_sub[0]["random-ge-cc_flag"] == "capped"


def test_stern_saturation_decoupled_from_stability_target_and_pools_multiseed() -> None:
    import numpy as np

    from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight

    hamming = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )

    payload, _ = run_stern_low_weight(
        hamming,
        low_weight_class_count=1,
        trials=256,
        stab_target=0,
        stab_trials=8,
        params={"saturationTarget": 0.5},
        threads=1,
    )
    assert payload["low_weight_stability_enabled"] is False
    assert payload["low_weight_stop_reason"] == "saturated"

    class_zero, _ = run_stern_low_weight(
        hamming,
        low_weight_class_count=0,
        trials=64,
        stab_target=0,
        stab_trials=8,
        params={"saturationTarget": 0.5},
        diagnostics="full",
        threads=1,
    )
    assert class_zero["low_weight_stability_enabled"] is False
    resolved_params = class_zero["params"]
    assert isinstance(resolved_params, dict) and resolved_params.get("rankAwareExit", False) is False

    # Two seed streams keep separate stores; the stop pools them.
    pooled, _ = run_stern_low_weight(
        hamming,
        low_weight_class_count=1,
        trials=256,
        stab_target=0,
        stab_trials=8,
        seed_count=2,
        params={"saturationTarget": 0.5},
        threads=1,
    )
    assert pooled["low_weight_stop_reason"] == "saturated"
    assert pooled["weight_counts"] == payload["weight_counts"]
