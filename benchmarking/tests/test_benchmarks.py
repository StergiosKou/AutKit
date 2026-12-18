"""Each benchmark script runs in its smallest mode and writes its result files."""

from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np
import pytest
from benchmarking._fixtures import _split_symp, steane
from autkit.runtime.deadline import IN_PROCESS_EXACT_MAX_DEGREE

from benchmarking import (
    _common,
    bench_affine_permutation,
    bench_affine_permutation_gates,
    bench_backends,
    bench_classical_codetables,
    bench_bivariate_bicycle,
    bench_css_family,
    bench_gates,
    bench_low_weight,
    bench_quantum_codetables,
    bench_simd,
    bench_surface_detectors,
)


def _rows(directory):
    assert (directory / "results.csv").is_file() and (directory / "summary.md").is_file()
    return json.loads((directory / "results.json").read_text())["rows"]


@pytest.fixture
def fixed_low_weight_work(monkeypatch):
    """Exercise benchmark reporting with a repeatable number of native trials."""
    search = bench_low_weight.find_low_weight_codewords

    def fixed(matrix, **kwargs):
        assert kwargs["decompose"] is False and kwargs["completion_mode"] == "off"
        return search(matrix, **{**kwargs, "trials": 1024, "low_weight_timeout_sec": 0.0, "timeout_sec": None})

    monkeypatch.setattr(bench_low_weight, "find_low_weight_codewords", fixed)


def test_panel_tiers_and_selection() -> None:
    assert [c.name for c in _common.select("small")] == [c.name for c in _common.PANEL if c.tier == "small"]
    assert len(_common.select("all")) == len(_common.PANEL)
    assert [c.name for c in _common.select("small", ["steane_7_1_3"])] == ["steane_7_1_3"]
    with pytest.raises(SystemExit):
        _common.select("small", ["no-such-code"])


def test_corpus_families() -> None:
    sizes = {name: len(codes) for name, codes in _common.FAMILIES.items()}
    assert sizes["codetables_gf2"] == 125 and sizes["codetables_qecc"] == 121
    assert sum(sizes.values()) - 246 == 119  # the LDPC families
    codes = _common.select("small", families=["hyperbolic_colour"])
    assert codes and all(code.family == "hyperbolic_colour" and code.kind == "css" for code in codes)
    small = codes[1]  # colour [[4,2]], certified full order 144
    assert small.order == 144 and _common.code_params(small) == (4, 2) and small.loader()[0].shape[1] == 4
    gf2 = _common.FAMILIES["codetables_gf2"][0]
    assert gf2.loader().shape[1] == _common.code_params(gf2)[0]
    with pytest.raises(SystemExit):
        _common.select("small", families=["no-such-family"])


def test_independent_group_check_rejects_non_automorphisms() -> None:
    pytest.importorskip("sympy")
    h = _common.hamming_7_4()
    cycle = [1, 2, 3, 4, 5, 6, 0]
    swap = [1, 0, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match="rowspace"):
        _common.verify_matrix_group(h, [cycle, swap])
    assert _common.verify_matrix_group(np.ones((1, 3), dtype=np.int8), [[1, 2, 0], [1, 0, 2]])["order"] == 6


def test_exact_classes_use_pauli_support() -> None:
    assert bench_low_weight.truth(_split_symp(*steane()), 2, 24) == [(4, 21), (6, 42)]
    assert bench_low_weight.truth(_common.hamming_7_4(), 1, 24) == [(4, 7)]
    assert bench_low_weight.truth(_common.hamming_7_4(), 1, 2) is None


def test_timeline_times_skip_merge_stamped_timelines() -> None:
    """A timeline stamped at a round's merge (recall_eligible false) gives no discovery time."""

    def timeline(eligible: bool, first_ns: int, last_ns: int) -> dict:
        return {
            "recall_eligible": eligible,
            "first_retained_by_weight": {"8": {"t_ns": first_ns, "evaluations": 0}},
            "last_retained_by_weight": {"8": {"t_ns": last_ns, "count": 759, "evaluations": 9}},
        }

    merged = {"search_timelines": [timeline(False, 1_000, 2_000), timeline(True, 5_000, 9_000)]}
    assert bench_low_weight.timeline_times(merged, 8, 759) == (5e-6, 9e-6)
    assert bench_low_weight.timeline_times({"search_timeline": timeline(False, 1_000, 2_000)}, 8, 759) == (None, None)


def test_constructed_panel_codes() -> None:
    assert _common.polar_order(3) == 2**8 * 168
    hx, hz = _common.polar(3)
    assert hx.shape == (1, 8) and hz.shape == (3, 8)
    assert _common.code_params(_common.select("small", ["polar_8"])[0]) == (8, 4)


def test_backends_smoke(tmp_path) -> None:
    argv = ["--code", "hamming_7_4", "--code", "steane_7_1_3", "--out-dir", str(tmp_path)]
    assert bench_backends.main(argv) == 0
    rows = _rows(tmp_path)
    assert {(r["backend"], r["feed"]) for r in rows} >= {
        ("desauto", "none"),
        ("traces", "stern"),
        ("nauty", "random-ge"),
    }
    full = [r for r in rows if r["group_scope"] == "full-code-group"]
    assert full and all(r["order"] == r["known_order"] for r in full)
    assert [r["order"] for r in rows if r["kind"] == "duality"] == [336]


def test_backends_family_cell() -> None:
    (code,) = _common.select("small", ["hyperbolic/colour_n4_k2"])
    row = bench_backends.run_cell(code, "traces", "stern", repeats=1, seed=1, threads=1, timeout=60, isolate=False)
    assert row["ok"] and row["family"] == "hyperbolic_colour" and row["order"] == 144


def test_backends_warm_up_every_lane_on_another_code_before_its_first_timed_call(monkeypatch) -> None:
    """Each option set is warmed once per process, with the timed call's own options, on a code other than the one it
    times: the [[4,2,2]] row is never warmed on its own two all-ones checks."""
    events: list[tuple[str, object, dict]] = []
    monkeypatch.setattr(_common, "_WARMED", set())
    search = bench_backends.autkit.find_code_automorphisms

    def record(code, **kwargs):
        events.append(("call", code, kwargs))
        return search(code, **kwargs)

    monkeypatch.setattr(bench_backends.autkit, "find_code_automorphisms", record)
    real_timed = bench_backends.timed

    def timed(fn, *args, **kwargs):
        events.append(("timed", args[0], kwargs))
        return real_timed(fn, *args, **kwargs)

    monkeypatch.setattr(bench_backends, "timed", timed)
    code = _common.select("small", ["css_4_2_2"])[0]
    for backend in ("desauto", "desauto", "traces"):
        bench_backends.run_cell(code, backend, "stern", repeats=2, seed=1, threads=1, timeout=60, isolate=False)
    # A timed call shows up twice, as `timed` and then as the call it makes; the warm-ups only as calls.
    warm = [(code_in, kwargs) for kind, code_in, kwargs in events if kind == "call"]
    timed_calls = [(code_in, kwargs) for kind, code_in, kwargs in events if kind == "timed"]
    warm = [entry for entry in warm if not any(entry[0] is other for other, _ in timed_calls)]
    assert [kwargs["backend"] for _, kwargs in warm] == ["desauto", "traces"]
    target = code.loader()
    for warm_code, kwargs in warm:
        assert kwargs == next(other for _, other in timed_calls if other["backend"] == kwargs["backend"])
        assert warm_code[0].shape[1] == 6 and not np.array_equal(warm_code[0], target[0])
    assert [kwargs["backend"] for _, kwargs in timed_calls] == ["desauto"] * 4 + ["traces"] * 2


def test_the_warm_up_code_differs_from_the_timed_one_in_length() -> None:
    for kind in ("classical", "css", "qpcm"):
        for n, width in ((4, 6), (5, 4), (1, 4)):
            code = _common.warm_up_code(kind, n)
            columns = (code[0] if kind == "css" else code).shape[1]
            assert columns == (2 * width if kind == "qpcm" else width)
    with pytest.raises(ValueError, match="no warm-up code"):
        _common.warm_up_code("auto", 7)


def test_backends_isolated_cell_records_memory() -> None:
    """A narrow code stays in process (no helper memory); one wider than the in-process width under a deadline runs
    its exact stage in a helper, whose peak the cell records."""
    narrow, wide = _common.select("small", ["hamming_7_4", "dem_surface_d3"])
    assert np.asarray(wide.loader()).shape[1] > IN_PROCESS_EXACT_MAX_DEGREE
    # A timed call smoke-checks its helpers once per binary, graph_aut among them on the Desauto backend; check them
    # here, so a freshly built binary's one check is not the narrow cell's child memory.
    from autkit.automorphism.native_runtime import check_helpers_before_timer

    check_helpers_before_timer(60, ("automorphisms", "desauto", "graph_aut"))
    rows = {
        code.name: bench_backends.run_cell(
            code, "desauto", "random-ge", repeats=1, seed=1, threads=1, timeout=60, isolate=True
        )
        for code in (narrow, wide)
    }
    assert rows["hamming_7_4"]["ok"] and rows["hamming_7_4"]["order"] == 168
    assert rows["hamming_7_4"]["parent_mb"] > 0 and rows["hamming_7_4"]["child_mb"] == 0.0
    assert rows["dem_surface_d3"]["ok"]
    assert rows["dem_surface_d3"]["parent_mb"] > 0 and rows["dem_surface_d3"]["child_mb"] > 0


def test_low_weight_smoke(tmp_path, monkeypatch, fixed_low_weight_work) -> None:
    monkeypatch.delenv("AUTKIT_LW_TIMELINE", raising=False)
    argv = ["--code", "hamming_7_4", "--seeds", "1", "--timeout-sec", "0.2", "--out-dir", str(tmp_path)]
    assert bench_low_weight.main(argv) == 0
    rows = _rows(tmp_path)
    assert {r["method"] for r in rows} == set(bench_low_weight.PROFILES)
    assert all(r["true_min"] == 4 and r["completeness"] == 1.0 and r["c2_weight"] is None for r in rows)
    assert all(r["found_min_count"] == r["true_count"] == 7 for r in rows)
    assert "AUTKIT_LW_TIMELINE" not in os.environ


def test_gates_smoke(tmp_path) -> None:
    assert (
        bench_gates.main(["--code", "steane_7_1_3", "--clifford-k", "2", "--membership", "--out-dir", str(tmp_path)])
        == 0
    )
    rows = {r["code"] + "/" + r["call"]: r for r in _rows(tmp_path)}
    assert rows["steane_7_1_3/find_code_automorphisms"]["answer"] == 1008
    assert rows["steane_7_1_3/find_logical_group"]["targets"] == 4
    assert rows["steane_7_1_3/membership H_0 (automorphism)"]["answer"] is True
    assert rows["steane_7_1_3/membership T[0] (transversal)"]["answer"] is False
    embedded = rows["steane_7_1_3/embedded all-pairs"]
    assert embedded["n_embedded"] == 28 and embedded["diag_exponent"] == 19
    assert rows["Sp(2k,2) k=2/clifford_group_contains"]["answer"] == 720


def test_magma_smoke(tmp_path) -> None:
    pytest.importorskip("sympy")
    assert bench_quantum_codetables.main(["--max-n", "3", "--verify", "--logical", "--out-dir", str(tmp_path)]) == 0
    rows = _rows(tmp_path)
    assert rows and all(r["agree"] and r["verified_agree"] and r["logical_status"] == "ok" for r in rows)


@pytest.mark.parametrize("driver,code", [(bench_classical_codetables, "n7k4"), (bench_quantum_codetables, "n5k0")])
def test_codetables_keep_failed_generator_checks_in_report(tmp_path, monkeypatch, driver, code) -> None:
    def reject(*_, **__):
        raise ValueError("generator does not preserve the rowspace")

    monkeypatch.setattr(driver, "verify_matrix_group", reject)
    assert driver.main(["--codes", code, "--verify", "--out-dir", str(tmp_path)]) == 1
    (row,) = _rows(tmp_path)
    assert row["verified_agree"] is False and "rowspace" in row["status"]


def test_quantum_codetables_require_requested_groups(tmp_path, monkeypatch) -> None:
    args = ["--codes", "n5k0", "--out-dir", str(tmp_path)]
    monkeypatch.setattr(bench_quantum_codetables, "logical_row", lambda *_: {"logical_status": "timeout"})
    assert bench_quantum_codetables.main([*args, "--logical"]) == 1
    monkeypatch.setattr(bench_quantum_codetables, "timed", lambda *_, **__: ({"status": "ok"}, 0.01))
    assert bench_quantum_codetables.main(args) == 1
    assert _rows(tmp_path)[0]["order"] is None


def test_single_quantum_alias_counts_as_its_matrix(tmp_path) -> None:
    args = ["--codes", "n5k5", "--min-rank", "1", "--out-dir", str(tmp_path)]
    assert bench_quantum_codetables.main([*args, "--verify"]) == 0
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["summary"]["distinct_verified_agree"] == 1
    (alias,) = report["rows"]
    assert (alias["alias_of"], alias["k"]) == ("n5k4", 4)
    canonical = dict(alias, code="n5k4", alias_of=None)
    assert _common.distinct_quantum_rows([alias, canonical]) == [canonical]
    assert _common.distinct_quantum_rows([canonical, alias]) == [canonical]
    assert _common.distinct_quantum_rows([{"code": "n5k5"}, canonical]) == [canonical]
    assert bench_quantum_codetables.main([*args, "--isolate-sec", "0.01"]) == 0
    (killed,) = _rows(tmp_path)
    assert (killed["status"], killed["alias_of"], killed["k"]) == ("did-not-finish", "n5k4", 4)


def test_css_family_requires_a_group_order(monkeypatch) -> None:
    from benchmarking import _css_family

    monkeypatch.setattr(_css_family, "warm_up", lambda *_, **__: None)
    monkeypatch.setattr(_css_family, "timed", lambda *_, **__: ({"status": "ok"}, 0.01))
    cell = _css_family.timed_calls((np.zeros((1, 2)),), {}, repeats=2, timeout=1)
    assert "invalid group order" in cell["status"] and cell["order"] is None and cell["result"] is None


@pytest.mark.parametrize(
    ("stops", "status", "order", "stop"),
    [
        # Searches cut off by their budget may find less of the group: the lane keeps the largest group found.
        (["timeout", "timeout", "timeout"], "ok", 2160, "timeout"),
        (["saturated", "timeout", "saturated"], "ok", 2160, "timeout"),
        # Searches that finished must agree.
        (["saturated", "saturated", "timeout"], "inconsistent", None, "timeout"),
    ],
)
def test_css_family_compares_only_finished_searches(monkeypatch, stops, status, order, stop) -> None:
    from benchmarking import _css_family

    orders = iter([2160, 1, 2160])
    stop_iter = iter(stops)

    def fake_timed(*_args, **_kwargs):
        result = {"status": "ok", "automorphisms": {"order_int": next(orders)}}
        return result | {"raw": {"low_weight_stop_reason": next(stop_iter)}}, 0.01

    monkeypatch.setattr(_css_family, "warm_up", lambda *_, **__: None)
    monkeypatch.setattr(_css_family, "timed", fake_timed)
    cell = _css_family.timed_calls((np.zeros((1, 2)),), {}, repeats=3, timeout=1)
    assert (cell["status"], cell["order"], cell["stop"]) == (status, order, stop)
    assert cell["error"] == "orders over the repeats: [1, 2160]"


def test_qecc_k0_no_timer_isolated(tmp_path) -> None:
    """The [[n,0]] tables with no call timer, one process per code: n5k0 matches Magma, a code past its kill is
    recorded as did-not-finish (not a failure), and the selection must not mix isolation with in-process extras."""
    argv = ["--corpus", "qecc-k0", "--timeout-sec", "0", "--isolate-sec", "120"]
    assert bench_quantum_codetables.main([*argv, "--codes", "n5k0", "--out-dir", str(tmp_path / "ok")]) == 0
    (row,) = _rows(tmp_path / "ok")
    assert row["status"] == "ok" and row["agree"] and row["isolated"] and row["group_scope"] == "full-code-group"
    assert "pair_scan" in row and "pair_scan_pairs" in row
    killed = ["--corpus", "qecc-k0", "--timeout-sec", "0", "--isolate-sec", "0.01", "--codes", "n5k0"]
    assert bench_quantum_codetables.main([*killed, "--out-dir", str(tmp_path / "kill")]) == 0
    (row,) = _rows(tmp_path / "kill")
    assert row["status"] == "did-not-finish" and row.get("order") is None
    with pytest.raises(SystemExit):
        bench_quantum_codetables.main([*argv, "--codes", "n5k0", "--verify", "--out-dir", str(tmp_path / "bad")])


def _scripted_sweep(outcomes):
    """budget_sweep over scripted (order, scope) answers; returns its fields and the options of each call."""
    calls = []

    def call(options):
        order, scope = outcomes[len(calls)]
        calls.append(options)
        return {"status": "ok", "order": order, "group_scope": scope}, 0.5 * len(calls), len(calls)

    fields, payload = _common.budget_sweep(call, exact_sec=3.0)
    return fields, payload, calls


def test_budget_sweep_stops_and_keeps_the_smallest_budget() -> None:
    full, sub = "full-code-group", "uncertified"
    fields, payload, calls = _scripted_sweep([(2, sub), (8, full), (8, full)])
    assert [c["low_weight_timeout_sec"] for c in calls] == [0.1, 1.0, 15.0]  # certified at 1 s, then the stable run
    assert calls[1]["timeout_sec"] == 5.0 and calls[-1] == {
        "stab_target": 100,
        "low_weight_params": {"saturationTarget": 0.0},
        "low_weight_timeout_sec": 15.0,
        "timeout_sec": 33.0,
    }
    assert (fields["order"], fields["sweep_budget"], fields["sweep_sec"], payload) == (8, "1", 1.0, 2)
    assert fields["sweep_calls"] == 3 and fields["sweep_consistent"] and "order_5" not in fields

    fields, _, calls = _scripted_sweep([(2, sub), (4, sub), (4, sub), (4, sub)])
    assert len(calls) == 4 and fields["sweep_budget"] == "1" and fields["group_scope"] == sub  # order repeats at 5 s

    fields, _, calls = _scripted_sweep([(1, sub), (1, sub), (6, sub), (6, sub), (6, sub)])
    assert len(calls) == 5 and fields["sweep_budget"] == "5"  # a repeated order 1 keeps sweeping

    fields, _, _ = _scripted_sweep([(2, sub), (4, sub), (8, sub), (16, sub), (32, sub)])
    assert fields["sweep_budget"] == "stable" and fields["sweep_calls"] == 5

    fields, _, _ = _scripted_sweep([(8, full), (16, full)])
    assert not fields["sweep_consistent"]  # two certified orders contradict each other


def test_budget_sweep_smoke(tmp_path) -> None:
    assert bench_quantum_codetables.main(["--codes", "n5k1", "--budget-sweep", "--out-dir", str(tmp_path)]) == 0
    (row,) = _rows(tmp_path)
    assert row["agree"] and row["sweep_budget"] in _common.SWEEP_STEPS and row["order_stable"] == 360
    (code,) = _common.select("small", ["hamming_7_4"])
    cell = bench_backends.sweep_cell(code, "desauto", "random-ge", seed=1, threads=1, exact_sec=10.0)
    assert cell["ok"] and cell["order"] == 168
    assert cell["median_sec"] == cell[f"sec_{cell['sweep_budget']}"]


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
def test_simd_smoke(tmp_path) -> None:
    argv = ["--widths", "1,8", "--iterations", "1000", "--repeats", "1", "--out-dir", str(tmp_path)]
    assert bench_simd.main(argv) == 0
    rows = _rows(tmp_path)
    assert len(rows) == 2 * len(bench_simd.OPERATIONS)
    assert all(r["digest_ok"] and r["auto_ns"] > 0 for r in rows)


def test_low_weight_counts_only_native_rows(fixed_low_weight_work) -> None:
    (steane,) = _common.select("small", ["steane_7_1_3"])
    matrix, tb = steane.search_matrix()
    assert tb == 3 and matrix.shape == (6, 21)  # the tripled layout find_code_automorphisms searches
    classes = bench_low_weight.truth(matrix, tb, 24)
    assert classes == [(4, 21), (6, 42)]
    # Qubit-grouped eliminations never emit a weight-six Steane stabilizer as a single row.
    row = bench_low_weight.run_method(matrix, tb, "random-ge", [1], threads=1, timeout=0.1, classes=classes)
    assert row["seeds_full"] == 1 and row["c2_completeness"] == 0 and row["rows_added_after_search"] == 0
    assert 0 < row["native_search_sec"] <= row["api_sec"]
    assert row["timing_samples"][0]["seed"] == 1
    # Rows added after the search are replaced by the native timeline counts.
    payload = {"low_weight_rows_from_completion": 7, "search_timeline": {"samples": [{"class_counts": {"4": 14}}]}}
    assert bench_low_weight.native_counts(payload, np.ones((21, 21), dtype=np.uint8), 3) == ({4: 14}, 7)


def test_reference_scopes() -> None:
    assert _common.reference_ok(56, 28, "uncertified") and not _common.reference_ok(42, 28, "uncertified")
    assert _common.reference_ok(168, 168, "full") and not _common.reference_ok(336, 168, "full")
    # The label `uncertified` replaced has no alias: read as either scope it would change a verdict or a table.
    with pytest.raises(ValueError, match="not 'subgroup'.*known_scope.*aut_order_scope"):
        _common.reference_ok(56, 28, "subgroup")
    assert {c.name for c in _common.PANEL if c.order_scope == "uncertified"} == {
        "qgpu_56_8_7", "qgpu_88_8_10", "qgpu_136_8_14", "ditile_w9_M1_52", "ditile_w11_M2_104", "ditile_w9_M3_115"
    }  # fmt: skip
    assert [c.tier for c in _common.select("xlarge", only=True)] == ["xlarge"] * 8
    assert bench_gates.full_clifford_order(2) == 720 and bench_gates.KNOWN_LOGICAL["polar_8"] == 21504


def test_bivariate_bicycle_smoke(tmp_path) -> None:
    argv = ["--code", "n72_k12", "--code", "n216_k8", "--repeats", "1", "--out-dir", str(tmp_path)]
    assert bench_bivariate_bicycle.main(argv) == 0
    rows = {row["case"]: row for row in _rows(tmp_path)}
    one, two = rows["n72_k12"], rows["n216_k8"]
    assert (one["components"], one["order"], one["q_order"], one["zx_dualities"]) == (1, 864, 12, 432)
    assert (two["components"], two["order"], two["q_order"], two["zx_dualities"]) == (2, 23328, 1, 5832)
    assert two["classes"] == [[108, 2]]


@pytest.mark.parametrize(
    ("family", "case", "rows_order", "search_order"),
    [("tanner", "n36_k8", 32, 4608), ("lifted_product", "n136_k32", 8, 8), ("qgpu", "n24_k8_d3", 96, 384)],
)
def test_search_comparison_smoke(tmp_path, family, case, rows_order, search_order) -> None:
    assert bench_css_family.main(["--family", family, "--code", case, "--out-dir", str(tmp_path)]) == 0
    (row,) = _rows(tmp_path)
    assert (row["rows_order"], row["ge_order"], row["stern_order"]) == (rows_order, search_order, search_order)


def test_affine_permutation_smoke(tmp_path) -> None:
    argv = ["--code", "n1104_k556", "--repeats", "1", "--logical", "--out-dir", str(tmp_path)]
    assert bench_affine_permutation.main(argv) == 0
    (row,) = _rows(tmp_path)
    assert (row["components"], row["order"], row["zx_dualities"]) == (1, 92, 46)
    assert row["logical_actions"] == "1 CX, 1 H+CX"


def test_affine_permutation_gates_smoke(tmp_path) -> None:
    qasm = tmp_path / "qasm"
    argv = ["--code", "n1104_k556", "--qasm-dir", str(qasm), "--explain-folds", "--out-dir", str(tmp_path)]
    assert bench_affine_permutation_gates.main(argv) == 0
    (row,) = _rows(tmp_path)
    assert (row["aut_order"], row["dihedral"], row["m"], row["logical_order"], row["logical_abelian"]) == (
        92,
        True,
        46,
        92,
        False,
    )
    assert (row["fold_count"], row["fold_complete"], row["rank_bound"]) == (4, True, 12)
    assert row["group_order"] == "261336733180170990384480038338984874606592"
    assert row["group_method"].startswith("structure-verified") and row["targeted_gates"] == "none in any basis"
    # k = 556 > 64: the physical circuits only, each opening with its Pauli correction when it has one.
    files = sorted((qasm / "n1104_k556" / "gates").glob("*/*.qasm"))
    assert len(files) == row["qasm_files"] == 4 + row["aut_generators"]
    assert all(path.name.endswith("_physical.qasm") for path in files)
    # The reflection classes keep a Z- and an X-plane fold gate; the translation involution keeps none.
    import csv

    with (tmp_path / "fold_verdicts.csv").open() as handle:
        verdicts = {(r["candidate"], r["plane"]): r["outcome"] for r in csv.DictReader(handle)}
    assert {key: value for key, value in verdicts.items() if value == "kept"} == {
        (c, p): "kept" for c in ("1", "2") for p in ("x", "z")
    }


def test_surface_detectors_smoke(tmp_path) -> None:
    pytest.importorskip("stim")
    assert bench_surface_detectors.main(["--distance", "3", "--out-dir", str(tmp_path)]) == 0
    (row,) = _rows(tmp_path)
    assert (row["syndrome_rows"], row["detector_rows"]) == (16, 16) and row["relations"] == {"1": 4, "2": 12}


def test_gates_measures_the_selected_families(tmp_path) -> None:
    """`--families diagonal,fold` times those families, as documented in the benchmark README."""
    argv = ["--code", "steane_7_1_3", "--families", "diagonal,fold", "--out-dir", str(tmp_path)]
    assert bench_gates.main(argv) == 0
    (row,) = [r for r in _rows(tmp_path) if r["call"] == "find_code_gates"]
    assert {item.split("=")[0] for item in row["answer"].split()} == {"diagonal", "fold"}


def test_classical_codetables_smoke(tmp_path) -> None:
    assert bench_classical_codetables.main(["--max-n", "8", "--out-dir", str(tmp_path)]) == 0
    rows = _rows(tmp_path)
    assert rows and all(r["agree"] is True and r["group_scope"] == "full-code-group" for r in rows)
    stern_dir = tmp_path / "stern_cc1"
    assert (
        bench_classical_codetables.main(
            [
                "--corpus",
                "codetables_gf2",
                "--codes",
                "n7k4",
                "--backend",
                "traces",
                "--low-weight-method",
                "stern",
                "--cc1",
                "--stop-mode",
                "stable",
                "--verify",
                "--out-dir",
                str(stern_dir),
            ]
        )
        == 0
    )
    (row,) = _rows(stern_dir)
    assert row["order"] == 168 and row["verified_agree"] is True and row["profile"] == "stern+cc1"


def test_classical_repeated_timeout_orders_do_not_end_the_ladder(monkeypatch) -> None:
    import argparse

    budgets = []

    def attempt(*args, low_weight_timeout_sec, **kwargs):
        budgets.append(low_weight_timeout_sec)
        final = len(budgets) == 3
        return {
            "status": "ok",
            "automorphisms": {
                "order_int": 168 if final else 1,
                "group_scope": "full-code-group" if final else "uncertified",
            },
            "raw": {"low_weight_stop_reason": "certified" if final else "timeout"},
        }, 0.5

    monkeypatch.setattr(bench_classical_codetables, "timed", attempt)
    args = argparse.Namespace(
        profile="random-ge", backend="desauto", decompose=True, max_exhaustive_rows=28, threads=1, timeout_sec=30
    )
    row = bench_classical_codetables.run_code("n7k4", {"n": 7, "k": 4, "d_reported": 3}, None, args)
    assert budgets == [0.5, 1.0, 5.0]
    assert row["order"] == 168 and row["order_kind"] == "full-group"
    assert row["budget"] == 5.0 and row["autkit_sec"] == 1.5


def test_classical_codetables_agree_only_on_magmas_order(monkeypatch) -> None:
    """Divisibility is recorded apart from agreement, and an uncertified order is labelled a lower bound.

    An uncertified group of order 1 against Magma's 168 sets neither `agree` nor `verified_agree`."""
    import argparse

    def answer(order: int, scope: str):
        result = {"status": "ok", "automorphisms": {"order_int": order, "group_scope": scope, "generators": []}}
        return lambda *_, **__: (result | {"raw": {"low_weight_stop_reason": "saturated"}}, 0.01)

    args = argparse.Namespace(profile="random-ge", backend="desauto", decompose=True, max_exhaustive_rows=28)
    args.threads, args.timeout_sec, args.verify = 1, 30.0, True
    case, ref = {"n": 7, "k": 4, "d_reported": 3}, {"order": 168, "time": 0.0, "d": 3}
    monkeypatch.setattr(bench_classical_codetables, "verify_matrix_group", lambda *_: {"order": 1})
    monkeypatch.setattr(bench_classical_codetables, "timed", answer(1, "uncertified"))
    row = bench_classical_codetables.run_code("n7k4", case, ref, args)
    assert (row["agree"], row["divides"], row["verified_agree"]) == (False, True, False)
    assert row["order_kind"] == "uncertified-lower-bound" and not bench_classical_codetables.failed(row)
    # A certified order other than Magma's, or an order that does not divide it, fails the run.
    monkeypatch.setattr(bench_classical_codetables, "timed", answer(84, "full-code-group"))
    monkeypatch.setattr(bench_classical_codetables, "verify_matrix_group", lambda *_: {"order": 84})
    row = bench_classical_codetables.run_code("n7k4", case, ref, args)
    assert row["order_kind"] == "full-group" and bench_classical_codetables.failed(row)
    monkeypatch.setattr(bench_classical_codetables, "timed", answer(5, "uncertified"))
    monkeypatch.setattr(bench_classical_codetables, "verify_matrix_group", lambda *_: {"order": 5})
    assert bench_classical_codetables.failed(bench_classical_codetables.run_code("n7k4", case, ref, args))
    # A code-predicate certificate proves the order without a full-code scope: its own label, checked like one.
    proof = {"status": "ok", "raw": {"low_weight_stop_reason": "saturated"}}
    proof["automorphisms"] = {"order_int": 84, "group_scope": "uncertified", "generators": []}
    proof["automorphisms"]["certificate"] = {"scope": "code-predicate-group"}
    monkeypatch.setattr(bench_classical_codetables, "timed", lambda *_, **__: (proof, 0.01))
    monkeypatch.setattr(bench_classical_codetables, "verify_matrix_group", lambda *_: {"order": 84})
    row = bench_classical_codetables.run_code("n7k4", case, ref, args)
    assert row["order_kind"] == "code-predicate-group" and bench_classical_codetables.failed(row)


@pytest.mark.parametrize("status", ["timeout", "ok", "raises"])
def test_classical_codetables_records_unanswered_calls_as_failures(tmp_path, monkeypatch, status) -> None:
    def timed(*args, **kwargs):
        if status == "raises":
            raise RuntimeError("search failed")
        return {"status": status, "automorphisms": {"order_int": None, "group_scope": "uncertified"}}, 0.01

    monkeypatch.setattr(bench_classical_codetables, "timed", timed)
    assert bench_classical_codetables.main(["--codes", "n7k4", "--out-dir", str(tmp_path)]) == 1
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["summary"]["failures"] == ["n7k4"] and report["summary"]["compared"] == 0
    assert _common.proved({"group_scope": "uncertified", "certificate_scope": "code-predicate-group"})


@pytest.mark.parametrize(
    ("profile", "method", "cc1", "expected"),
    [
        (None, None, False, "random-ge"),
        (None, None, True, "random-ge+cc1"),
        ("stern", None, False, "stern"),
        (None, "stern", True, "stern+cc1"),
        ("stern", "stern", True, "stern+cc1"),
        ("stern+cc1", "stern", True, "stern+cc1"),  # a resolved profile resolves to itself
        ("random-ge+cc1", None, False, "random-ge+cc1"),
    ],
)
def test_codetable_profile_resolution(profile, method, cc1, expected) -> None:
    """Both code-table drivers and their per-code searches resolve the profile with this one function."""
    import argparse

    args = argparse.Namespace(profile=profile, low_weight_method=method, cc1=cc1)
    assert _common.resolve_codetable_profile(args) == expected


@pytest.mark.parametrize("driver", [bench_classical_codetables, bench_quantum_codetables])
def test_codetable_drivers_refuse_contradictory_methods(driver, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        driver.main(["--profile", "stern", "--low-weight-method", "random-ge"])
    assert exc.value.code == 2
    assert "--profile stern searches with stern, but --low-weight-method names random-ge" in capsys.readouterr().err


def test_classical_codetables_stop_modes_respect_rank_aware_exit(monkeypatch, tmp_path) -> None:
    """The cutoff mode runs to its cutoff unless asked otherwise; an explicit flag wins in every mode.

    Only the cutoff mode without rank-aware exit also turns the default saturation stop off."""
    import argparse

    seen: list[dict] = []
    search = bench_classical_codetables.autkit.find_code_automorphisms

    def record(code, **kwargs):
        seen.append(kwargs)
        return search(code, **kwargs)

    monkeypatch.setattr(bench_classical_codetables.autkit, "find_code_automorphisms", record)
    cases = json.loads((_common.CODES / "codetables_gf2" / "meta.json").read_text(encoding="utf-8"))["cases"]
    expected = {
        ("cutoff", None): False,
        ("cutoff", True): True,
        ("rank-aware", None): True,
        ("rank-aware", False): False,
        ("stable", False): False,
    }
    for (mode, flag), on in expected.items():
        seen.clear()
        args = argparse.Namespace(
            profile="random-ge", stop_mode=mode, rank_aware_exit=flag, backend="desauto", decompose=True,
            max_exhaustive_rows=28, threads=1, timeout_sec=30.0, low_weight_timeout_sec=0.05,
        )  # fmt: skip
        bench_classical_codetables.run_code("n7k4", cases["n7k4"], None, args)
        assert seen[0]["low_weight_params"]["rankAwareExit"] is on, (mode, flag)
        no_saturation = (mode == "cutoff" and not on) or mode == "stable"
        assert seen[0]["low_weight_params"].get("saturationTarget") == (0 if no_saturation else None), (mode, flag)
    seen.clear()  # the command line's own default
    argv = ["--corpus", "codetables_gf2", "--codes", "n7k4", "--stop-mode", "cutoff", "--threads", "1"]
    argv += ["--low-weight-timeout-sec", "0.05", "--out-dir", str(tmp_path)]
    assert bench_classical_codetables.main(argv) == 0
    assert all(call["low_weight_params"] == {"rankAwareExit": False, "saturationTarget": 0} for call in seen[1:])
    assert all(row["saturation_stop"] is False for row in _rows(tmp_path))


def test_classical_codetables_cutoff_mode_runs_a_search_to_its_cutoff(monkeypatch, tmp_path) -> None:
    """Above the enumeration the cutoff mode's search ends on its timer, not on the default saturation stop,
    which a cutoff run with rank-aware exit keeps (`saturation_stop`)."""
    results: list[dict] = []
    search = bench_classical_codetables.autkit.find_code_automorphisms

    def record(code, **kwargs):
        results.append(search(code, **kwargs))
        return results[-1]

    monkeypatch.setattr(bench_classical_codetables.autkit, "find_code_automorphisms", record)
    for flag, saturation in (("--no-rank-aware-exit", False), ("--rank-aware-exit", True)):
        results.clear()
        argv = ["--corpus", "codetables_gf2", "--codes", "n7k4", "--stop-mode", "cutoff", "--threads", "1", flag]
        argv += ["--max-exhaustive-rows", "0", "--low-weight-timeout-sec", "0.3", "--out-dir", str(tmp_path / flag)]
        assert bench_classical_codetables.main(argv) == 0
        (row,) = _rows(tmp_path / flag)
        assert row["saturation_stop"] is saturation
        if not saturation:  # the other leg's own stop races the timer on a loaded host, so it is not asserted
            assert _common.low_weight_stop(results[-1]["raw"]) == "timeout"


def test_classical_codetables_stability_stop_is_honoured_on_the_graph_lane(monkeypatch) -> None:
    """Traces + Stern in the stable mode: --no-rank-aware-exit reaches the search, and a search that ends on its own
    stop ends the budget ladder although the graph lane reports it under raw["low_weight"]. Stable mode disables the
    default saturation stop so the stability stop ends the ladder; an explicit saturationTarget still wins."""
    import argparse

    results: list[dict] = []
    search = bench_classical_codetables.autkit.find_code_automorphisms

    def record(code, **kwargs):
        results.append(search(code, **kwargs))
        return results[-1]

    monkeypatch.setattr(bench_classical_codetables.autkit, "find_code_automorphisms", record)
    cases = json.loads((_common.CODES / "codetables_gf2" / "meta.json").read_text(encoding="utf-8"))["cases"]
    stern = _common.CODETABLE_PROFILES["stern"]
    for saturation, stop in ((0.005, "saturated"), (None, "stability-target")):
        params = {**(stern[1] or {}), **({} if saturation is None else {"saturationTarget": saturation})}
        monkeypatch.setitem(_common.CODETABLE_PROFILES, "stern", (stern[0], params))
        for flag in (None, False):
            results.clear()
            args = argparse.Namespace(
                profile="stern", stop_mode="stable", rank_aware_exit=flag, backend="traces", decompose=True,
                max_exhaustive_rows=0, threads=1, timeout_sec=30.0, low_weight_timeout_sec=None,
            )  # fmt: skip
            bench_classical_codetables.run_code("n7k4", cases["n7k4"], None, args)
            assert len(results) == 1, f"the {stop} stop did not end the budget ladder"
            assert _common.low_weight_stop(results[0]["raw"]) == stop
            assert results[0]["raw"]["low_weight"]["params"]["rankAwareExit"] is (flag is None)


def test_the_code_table_drivers_pass_explicit_timers_as_given(monkeypatch, tmp_path) -> None:
    """A 1 s deadline with a 10 s search budget stays 1 s (classical), and an explicit zero search timer stays zero at
    rank 28 or less (quantum). Each row records both timers and the cutoff the library applied."""
    seen: list[dict] = []
    search = bench_classical_codetables.autkit.find_code_automorphisms  # both drivers call the one module

    def record(code, **kwargs):
        seen.append(kwargs)
        return search(code, **kwargs)

    monkeypatch.setattr(bench_classical_codetables.autkit, "find_code_automorphisms", record)
    argv = ["--codes", "n7k4", "--threads", "1", "--timeout-sec", "1", "--low-weight-timeout-sec", "10"]
    assert bench_classical_codetables.main([*argv, "--out-dir", str(tmp_path / "classical")]) == 0
    # The first call is the warm-up.
    assert {(call["timeout_sec"], call["low_weight_timeout_sec"]) for call in seen[1:]} == {(1.0, 10.0)}
    (row,) = _rows(tmp_path / "classical")
    assert (row["timeout_sec"], row["budget"]) == (1.0, 10.0)
    seen.clear()
    argv = ["--codes", "n5k1", "--threads", "1", "--timeout-sec", "30", "--low-weight-timeout-sec", "0"]
    assert bench_quantum_codetables.main([*argv, "--out-dir", str(tmp_path / "quantum")]) == 0
    assert {(call["timeout_sec"], call["low_weight_timeout_sec"]) for call in seen[1:]} == {(30.0, 0.0)}
    (row,) = _rows(tmp_path / "quantum")
    assert (row["timeout_sec"], row["low_weight_timeout_sec"]) == (30.0, 0.0)
    assert "low_weight_timeout_applied_sec" in row


def test_a_budget_sweep_refuses_the_timers_it_sets(capsys) -> None:
    for extra in (["--low-weight-timeout-sec", "1"], ["--stab-target", "5"]):
        with pytest.raises(SystemExit) as exc:
            bench_quantum_codetables.main(["--codes", "n5k1", "--budget-sweep", *extra])
        assert exc.value.code == 2 and "--budget-sweep sets each step's search cutoff" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        bench_classical_codetables.main(["--codes", "n7k4", "--stop-mode", "cutoff", "--low-weight-timeout-sec", "0"])
    assert exc.value.code == 2 and "give a positive --low-weight-timeout-sec" in capsys.readouterr().err


def test_quantum_codetables_any_pair_matchings() -> None:
    matchings_k3 = bench_quantum_codetables._disjoint_pair_matchings(3)
    assert {tuple(m) for m in matchings_k3} == {((0, 1),), ((0, 2),), ((1, 2),)}
    matchings_k4 = bench_quantum_codetables._disjoint_pair_matchings(4)
    assert {tuple(m) for m in matchings_k4} == {
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 3), (1, 2)),
    }
    targets_k4 = bench_quantum_codetables.all_qubit_targets(4)
    assert len(targets_k4["CZ"]) == 3 and len(targets_k4["SWAP"]) == 3 and len(targets_k4["CX"]) == 12
    assert [("cz", 0, 2), ("cz", 1, 3)] in targets_k4["CZ"]
    assert [("swap", 0, 3), ("swap", 1, 2)] in targets_k4["SWAP"]
    assert [("cx", 0, 2), ("cx", 1, 3)] in targets_k4["CX"]
    assert [("cx", 2, 0), ("cx", 1, 3)] in targets_k4["CX"]


def test_affine_permutation_gates_records_an_unfinished_gate_search(tmp_path, monkeypatch) -> None:
    """A gate search that times out is a failed row with its status, not a crash."""
    import autkit

    def timed_out(code, **kwargs):
        return {"status": "timeout", "gates": {}, "errors": {}, "warnings": ["call deadline of 1 s passed"]}

    monkeypatch.setattr(autkit, "find_code_gates", timed_out)
    assert bench_affine_permutation_gates.main(["--code", "n1104_k556", "--out-dir", str(tmp_path)]) == 1
    (row,) = _rows(tmp_path)
    assert row["status"] == "timeout" and row["ok"] is False and row.get("fold_count") is None


def test_a_group_is_full_only_at_a_certified_order_and_a_subgroup_only_below_a_known_one() -> None:
    standing = _common.group_standing
    assert standing(24, 24, 24) == "full"
    assert standing(12, 24, 24) == "proper subgroup"  # a certified larger group
    assert standing(12, None, 24) == "proper subgroup"  # another route found a larger group
    assert standing(24, None, 24) == "uncertified"  # nothing larger is known
    with pytest.raises(ValueError, match="does not divide"):
        standing(10, 24, 24)


def test_the_classical_profile_runs_time_their_sampler_not_a_certification(monkeypatch, tmp_path) -> None:
    seen: list[dict] = []

    class Seen(BaseException):  # past the driver, which records an Exception per code
        pass

    def record(_fn, _code, **options):
        seen.append(options)
        raise Seen

    monkeypatch.setattr(bench_classical_codetables, "timed", record)
    with pytest.raises(Seen):
        bench_classical_codetables.main(["--max-n", "8", "--out-dir", str(tmp_path)])
    assert seen and seen[0]["engine_options"] == {"certify": False}


def test_gate_panel_checks_the_published_targets(tmp_path, monkeypatch):
    panel = bench_quantum_codetables.gate_panel()
    assert len(panel) == 298
    args = ["--corpus", "gate-panel", "--codes", "n4k2", "--logical", "--no-decompose", "--out-dir", str(tmp_path)]
    assert bench_quantum_codetables.main(args) == 0
    assert _rows(tmp_path)[0]["panel_agree"]
    monkeypatch.setattr(bench_quantum_codetables, "gate_panel", lambda: panel)
    expected = panel["n4k2"].copy()
    for field, value in (
        ("order", "0"),
        ("group_scope", "other"),
        ("gates_found", "unexpected"),
        ("gates_all", "unexpected"),
    ):
        panel["n4k2"] = {**expected, field: value}
        assert bench_quantum_codetables.main(args) == 1, field
        assert _rows(tmp_path)[0]["panel_agree"] is False, field


def test_missing_generator_file_fails_the_requested_comparison(tmp_path):
    args = ["--codes", "n4k2", "--generators-dir", str(tmp_path), "--out-dir", str(tmp_path)]
    assert bench_quantum_codetables.main(args) == 1
    (row,) = _rows(tmp_path)
    assert row["agree"] is True and row["external_agree"] is False
    assert "auts_n4k2d_.pkl" in row["external_error"]


def _reference_rows(name: str) -> list[dict[str, str]]:
    with (_common.REPO_ROOT / "benchmarking" / "reference" / "benchmarks" / name).open(
        encoding="utf-8", newline=""
    ) as source:
        return list(csv.DictReader(source))


def test_affine_panel_distinguishes_check_rows_from_the_full_action() -> None:
    rows = _reference_rows("affine_permutation.csv")
    assert len(rows) == len({r["case"] for r in rows}) == 13
    for r in rows:
        assert int(r["order"]) == int(r["logical_order"])
        assert int(r["fold_group_order"]) % int(r["logical_order"]) == 0
        if int(r["n"]) == 9216:
            assert r["default_certified"] == "False" and r["default_group_scope"] == "uncertified"
        else:
            assert r["default_certified"] == "True" and r["default_group_scope"] == "complete-two-block-group"
    assert sum(r["default_certified"] == "True" for r in rows) == 12
    assert max(int(r["fold_group_order"]) for r in rows) == 3 * 2**190
