"""Random-GE's pair pass: the kernel against brute force, the gate, determinism and the saturation stop.

Each full trial reduces the basis on a random column order; its reduced rows are the codewords meeting the trial's
information set in one column. The pair pass also offers the XOR of two of them (the codewords meeting it in two
columns) up to the rank frontier (src/cpp/core/low_weight/pair_scan.hpp), where its gate expects a gain over its
cost; AUTKIT_RANDOM_GE_PAIR_SCAN=0 keeps the plain trial and 1 runs the pass wherever it applies.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import _tripled, repo_code
from _native_harness import compile_cpp, run_native
from _test_paths import ROOT

from autkit import find_low_weight_codewords

PAIR_SCAN_ENV = "AUTKIT_RANDOM_GE_PAIR_SCAN"


def _native_arch_flags() -> list[str]:
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        return []
    out = subprocess.run(
        ["bash", str(ROOT / "scripts/native_arch_flags.sh"), compiler], capture_output=True, text=True, check=True
    )
    return out.stdout.split()


@pytest.mark.parametrize(
    "flags",
    [["-O3", "native"], ["-O3", "-DAUTKIT_DISABLE_EXPLICIT_SIMD=1"], ["-O1", "-g", "-fsanitize=address,undefined"]],
    ids=["native-explicit", "portable-scalar", "asan-ubsan"],
)
def test_pair_kernel_matches_brute_force_and_offers_each_codeword_once(tmp_path: Path, flags: list[str]) -> None:
    """The kernel reports exactly the brute-force pairs in order, stops on request, and never repeats a codeword."""
    resolved: list[str] = []
    for flag in flags:
        resolved += _native_arch_flags() if flag == "native" else [flag]
    if "-fsanitize=address,undefined" in resolved:
        resolved.append("-fno-sanitize-recover=all")
    binary = compile_cpp(
        ROOT / "src/cpp/tests/random_ge_pair_scan_main.cpp",
        tmp_path / "pair_scan",
        flags=resolved,
        includes=[ROOT / "src/cpp", ROOT / "src/cpp/core"],
        timeout=180,
    )
    result = run_native([binary], timeout=180)
    assert "random-GE pair scan: ok" in result.stdout


def _graph_state(n: int, seed: int) -> np.ndarray:
    """Tripled rows of a random graph state (n qubits, k = 0): X on v, Z on its neighbours, dense rows."""
    rng = np.random.default_rng(seed)
    adjacency = np.triu(rng.integers(0, 2, size=(n, n), dtype=np.int8), 1)
    adjacency = adjacency | adjacency.T
    return _tripled(np.hstack([np.eye(n, dtype=np.int8), adjacency]))


def _search(
    matrix: np.ndarray, *, threads: int = 1, trials: int | None = 200, **params: object
) -> tuple[dict, frozenset]:
    payload, vectors = find_low_weight_codewords(
        matrix,
        low_weight_method="random-ge",
        trials=trials,
        stab_target=0,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_class_count=0,
        tb=3,
        seed=11,
        threads=threads,
        decompose=False,
        low_weight_params=params or None,
    )
    rows = np.asarray(vectors, dtype=np.uint8)
    return payload, frozenset(np.packbits(row).tobytes() for row in rows)


def _pass(payload: dict) -> dict:
    record = payload.get("random_ge_pair_scan")
    assert isinstance(record, dict), sorted(payload)
    return record


def _outcome(record: dict) -> dict:
    """A pass record without its memory plan: planned_bytes charges each worker, so it follows the thread count."""
    return {key: value for key, value in record.items() if key != "planned_bytes"}


def test_the_gate_decides_unless_told_otherwise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset, or set to anything but `0` or `1`, the gate decides, as `auto` asks; `0` keeps the plain trial."""
    matrix = _graph_state(40, seed=3)
    keys = ("weight_counts", "occurrence_weight_counts", "low_weight_stop_reason", "low_weight_trials_done", "method")
    runs = []
    for setting in (None, "auto", "yes"):
        if setting is None:
            monkeypatch.delenv(PAIR_SCAN_ENV, raising=False)
        else:
            monkeypatch.setenv(PAIR_SCAN_ENV, setting)
        payload, rows = _search(matrix)
        record = _pass(payload)
        assert record["enabled"] is True and record["reason"] == ""
        assert "-pairscan" in payload["method"]
        runs.append(({key: payload.get(key) for key in keys}, rows))
    assert runs[0] == runs[1] == runs[2]
    monkeypatch.setenv(PAIR_SCAN_ENV, "0")
    payload, _rows = _search(matrix)
    record = _pass(payload)
    assert record["enabled"] is False and record["reason"] == "off"
    assert record["pairs_weighed"] == record["pairs_offered"] == 0
    assert record["stopped_at_trial"] == -1 and record["stop_reason"] == ""
    assert "-pairscan" not in payload["method"]


def test_gate_runs_the_pass_on_dense_rows_and_finds_more_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dense k=0 code passes the gate; the pass offers pairs and only adds rows to the classes it keeps."""
    matrix = _graph_state(40, seed=3)
    monkeypatch.setenv(PAIR_SCAN_ENV, "auto")
    on, on_rows = _search(matrix)
    monkeypatch.setenv(PAIR_SCAN_ENV, "0")
    off, off_rows = _search(matrix)
    record = _pass(on)
    assert record["enabled"] is True and record["reason"] == ""
    assert record["gain"] is None or record["gain"] > 5.0
    assert record["pairs_weighed"] > 0 and "-pairscan" in on["method"]
    # The memory preflight planned the pass at the search's width and charged for it.
    assert record["planned_columns"] == matrix.shape[1] and record["planned_bytes"] > 0
    plain = _pass(off)
    assert plain["enabled"] is False and plain["reason"] == "off"
    assert plain["pairs_weighed"] == plain["pairs_offered"] == 0
    assert plain["planned_columns"] == plain["planned_bytes"] == 0
    assert "-pairscan" not in off["method"]
    # The same trials reduce the same information sets, so every row the plain trials kept within the pass's
    # (no heavier) frontier is kept with the pass too, and the lightest class is produced at least as often.
    on_weights = {int(w) for w, c in (on["weight_counts"] or {}).items() if int(w) > 0 and int(c) > 0}
    lightest = min(on_weights)
    heaviest = max(on_weights)
    off_kept = {row for row in off_rows if int(np.unpackbits(np.frombuffer(row, np.uint8)).sum()) // 2 <= heaviest}
    assert off_kept <= on_rows
    assert int(on["occurrence_weight_counts"].get(str(lightest), 0)) >= int(
        off["occurrence_weight_counts"].get(str(lightest), 0)
    )
    assert int(on["occurrence_weight_counts"]["0"]) > int(off["occurrence_weight_counts"]["0"])


def test_gate_keeps_low_density_checks_and_other_lanes_on_the_plain_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sparse checks estimate too little gain; the fixed-duration lane and the CC walk never run the pass."""
    monkeypatch.setenv(PAIR_SCAN_ENV, "auto")
    code = repo_code("hyperbolic/surface_n84_k9")
    hx, hz = np.asarray(code["hx"], np.int8) % 2, np.asarray(code["hz"], np.int8) % 2
    stabilizers = np.vstack([np.hstack([hx, np.zeros_like(hx)]), np.hstack([np.zeros_like(hz), hz])])
    sparse, _rows = _search(_tripled(stabilizers), trials=20)
    assert _pass(sparse)["enabled"] is False and _pass(sparse)["reason"] == "gain"
    assert "-pairscan" not in sparse["method"]
    dense = _graph_state(40, seed=3)
    walk, _rows = _search(dense, trials=20, geUpdate="cc1")
    assert _pass(walk)["reason"] == "lane" and _pass(walk)["pairs_weighed"] == 0
    payload, _vectors = find_low_weight_codewords(
        dense,
        low_weight_method="random-ge",
        trials=20,
        stab_target=0,
        max_exhaustive_rows=0,
        tb=3,
        threads=1,
        decompose=False,
        engine_options={"fixed_duration": True},
    )
    assert _pass(payload)["reason"] == "lane"
    # A forced request still needs a full elimination in the batch lane.
    monkeypatch.setenv(PAIR_SCAN_ENV, "1")
    forced, _rows = _search(_tripled(stabilizers), trials=120)
    assert _pass(forced)["enabled"] is True and _pass(forced)["pairs_weighed"] > 0


@pytest.mark.parametrize("saturation", [False, True], ids=["trial-budget", "saturation-stop"])
def test_pass_is_thread_count_invariant(monkeypatch: pytest.MonkeyPatch, saturation: bool) -> None:
    """A fixed trial budget, or the saturation stop under one, gives the same rows and counts on 1, 2 and 4 threads."""
    monkeypatch.setenv(PAIR_SCAN_ENV, "1")
    # The saturation stop decides between batches on the replayed store: 28 qubits saturate within a few hundred trials.
    matrix = _graph_state(28 if saturation else 36, seed=5)
    params = {"saturationTarget": 0.01} if saturation else {}
    trials = 3000 if saturation else 400
    runs = [_search(matrix, threads=threads, trials=trials, **params) for threads in (1, 2, 4)]
    keys = ("weight_counts", "occurrence_weight_counts", "low_weight_stop_reason")
    reference_payload, reference_rows = runs[0]
    assert _pass(reference_payload)["pairs_offered"] > 0
    for payload, rows in runs[1:]:
        assert rows == reference_rows
        assert {key: payload.get(key) for key in keys} == {key: reference_payload.get(key) for key in keys}
        assert _outcome(_pass(payload)) == _outcome(_pass(reference_payload))
    if saturation:
        assert reference_payload["low_weight_stop_reason"] == "saturated"
        assert int(reference_payload["low_weight_rows_below_min_hits"]) == 0


@pytest.mark.parametrize("qubits", [48, 100])
def test_paired_and_full_eliminations_offer_the_same_pairs(monkeypatch: pytest.MonkeyPatch, qubits: int) -> None:
    """The two-block elimination and the full tripled one reduce to the same rows, so their pairs agree. At 100
    qubits the paired rows take a NEON block on AArch64 and the full tripled ones (five words) the portable scan;
    both count the pairs up to the one a trial stops at."""
    monkeypatch.setenv(PAIR_SCAN_ENV, "1")
    matrix = _graph_state(qubits, seed=7)
    results = []
    for paired in ("1", "0"):
        monkeypatch.setenv("AUTKIT_RANDOM_GE_PAIRED", paired)
        results.append(_search(matrix, trials=150))
    (paired_payload, paired_rows), (full_payload, full_rows) = results
    assert "-paired" in paired_payload["method"] and "-paired" not in full_payload["method"]
    assert paired_rows == full_rows and paired_rows
    assert paired_payload["occurrence_weight_counts"] == full_payload["occurrence_weight_counts"]
    for key in ("pairs_weighed", "pairs_offered"):
        assert _pass(paired_payload)[key] == _pass(full_payload)[key] > 0


def test_preflight_charges_pair_rows_only_where_the_gate_runs_the_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """A code the gate keeps on the plain trial is admitted exactly as with the pass switched off, or left unset."""
    options = {
        "low_weight_method": "random-ge",
        "trials": 1000,
        "stab_target": 0,
        "max_vectors": 0,
        "max_exhaustive_rows": 0,
        "completion_mode": "off",
        "low_weight_class_count": 0,
        "tb": 1,
        "threads": 2,
        "seed": 11,
        "decompose": False,
        "memory_budget_mb": 1,
        "stab_trials": 64,
    }
    admitted = []
    for setting in ("0", "auto", None):
        if setting is None:
            monkeypatch.delenv(PAIR_SCAN_ENV, raising=False)
        else:
            monkeypatch.setenv(PAIR_SCAN_ENV, setting)
        payload, _rows = find_low_weight_codewords(np.eye(16, dtype=np.int8), **options)
        assert _pass(payload)["enabled"] is False
        assert _pass(payload)["planned_columns"] == _pass(payload)["planned_bytes"] == 0
        admitted.append(
            (
                payload["effective_threads"],
                payload["heuristic_memory_budget_row_capacity"],
                payload["low_weight_stop_reason"],
            )
        )
    assert admitted[0] == admitted[1] == admitted[2]


def test_a_two_block_search_runs_the_pass_on_its_tripled_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    """[X|Z] rows are searched through their tripled lift, and the pass's setting reaches that search: forced, it runs
    on the lifted rows and weighs pairs, and the memory preflight planned and charged it at the lifted width; off, the
    lifted search keeps the plain trial and nothing is charged."""
    rng = np.random.default_rng(5)
    n = 36
    adjacency = np.triu(rng.integers(0, 2, size=(n, n), dtype=np.int8), 1)
    two_block = np.hstack([np.eye(n, dtype=np.int8), adjacency | adjacency.T])
    options = {
        "low_weight_method": "random-ge",
        "trials": 200,
        "stab_target": 0,
        "max_vectors": 0,
        "max_exhaustive_rows": 0,
        "completion_mode": "off",
        "low_weight_class_count": 0,
        "tb": 2,
        "threads": 2,
        "seed": 11,
        "decompose": False,
        "stab_trials": 64,
    }
    records = {}
    for setting in ("1", "0"):
        monkeypatch.setenv(PAIR_SCAN_ENV, setting)
        payload, _rows = find_low_weight_codewords(two_block, **options)
        assert payload["lw_internal_search_representation"] == "tripled-isometry"
        records[setting] = _pass(payload)
    # A lifted search that dropped the setting would take the gate's default here, not the forced or plain trial.
    assert records["1"]["enabled"] is True and records["1"]["pairs_weighed"] > 0
    assert records["0"]["enabled"] is False and records["0"]["reason"] == "off" and records["0"]["pairs_weighed"] == 0
    # Planned on the [X|Z] rows (2n columns) instead, the preflight would have read "lane" and charged nothing.
    assert records["1"]["planned_columns"] == 3 * n and records["1"]["planned_bytes"] > 0
    assert records["0"]["planned_columns"] == records["0"]["planned_bytes"] == 0


def test_a_split_code_keeps_each_components_pass_record_and_merges_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """A direct sum is searched one component at a time: each component keeps its own pass record, and the call's
    record merges them, true for the whole call: the pass ran when any component ran it, the components' reasons are
    listed in their order, and the pairs are summed."""
    monkeypatch.setenv(PAIR_SCAN_ENV, "1")
    rng = np.random.default_rng(3)
    dense = np.triu(rng.integers(0, 2, size=(40, 40), dtype=np.int8), 1)
    # A 40-qubit graph state, which the forced pass runs on, and one qubit fixed by Z: rank 1, below the pass's two rows.
    x = np.zeros((41, 41), dtype=np.int8)
    z = np.zeros((41, 41), dtype=np.int8)
    x[:40, :40] = np.eye(40, dtype=np.int8)
    z[:40, :40] = dense | dense.T
    z[40, 40] = 1
    payload, _rows = find_low_weight_codewords(
        _tripled(np.hstack([x, z])),
        low_weight_method="random-ge",
        trials=300,
        stab_target=0,
        max_exhaustive_rows=0,
        tb=3,
        threads=1,
        seed=7,
    )
    assert payload["direct_sum"]["applied"] is True, payload["direct_sum"]
    records = [component["random_ge_pair_scan"] for component in payload["components"]]
    assert [record["enabled"] for record in records] == [True, False]
    assert records[0]["pairs_weighed"] > 0
    assert records[1]["reason"] == "rank" and records[1]["pairs_weighed"] == 0
    assert records[0]["planned_columns"] == 3 * 40 and records[0]["planned_bytes"] > 0
    assert records[1]["planned_columns"] == records[1]["planned_bytes"] == 0
    merged = _pass(payload)
    assert merged["enabled"] is True and merged["reason"] == "" and merged["reasons"] == ["", "rank"]
    assert merged["pairs_weighed"] == sum(record["pairs_weighed"] for record in records)
    assert merged["pairs_offered"] == sum(record["pairs_offered"] for record in records)
    assert merged["gain"] is None and merged["cost"] is None and merged["stopped_at_trial"] is None
    assert merged["planned_bytes"] == records[0]["planned_bytes"] and merged["planned_columns"] is None


def test_gate_keeps_codes_whose_words_no_pair_can_reach_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full-rank code with heavy rows: every information set meets them in three or more columns."""
    monkeypatch.setenv(PAIR_SCAN_ENV, "auto")
    generator = np.triu(np.ones((40, 40), dtype=np.int8))
    # Undecomposed: the full space splits into single columns, whose rank-1 searches never weigh a pair ("rank").
    payload, _vectors = find_low_weight_codewords(
        generator,
        low_weight_method="random-ge",
        trials=50,
        stab_target=0,
        max_exhaustive_rows=0,
        tb=1,
        threads=1,
        decompose=False,
    )
    assert _pass(payload)["enabled"] is False and _pass(payload)["reason"] == "gain"
    assert _pass(payload)["pairs_weighed"] == 0


@pytest.mark.parametrize("setting", ["0", "1"], ids=["plain", "pair-pass"])
def test_a_capped_trial_counts_alike_on_every_thread_count(monkeypatch: pytest.MonkeyPatch, setting: str) -> None:
    """The memory guard caps a trial mid-way: one worker counts its remaining rows as the parallel replay does."""
    monkeypatch.setenv(PAIR_SCAN_ENV, setting)
    runs = []
    for threads in (1, 2):
        payload, vectors = find_low_weight_codewords(
            _graph_state(28, seed=0),
            low_weight_method="random-ge",
            trials=800,
            stab_target=0,
            stab_trials=7,
            max_vectors=0,
            max_exhaustive_rows=0,
            completion_mode="off",
            low_weight_class_count=0,
            tb=3,
            seed=11,
            threads=threads,
            decompose=False,
            engine_options={"memory_guard_rows": 20},
        )
        runs.append((payload, frozenset(np.packbits(np.asarray(row, dtype=np.uint8)).tobytes() for row in vectors)))
    (one, one_rows), (two, two_rows) = runs
    assert one["low_weight_stop_reason"] == two["low_weight_stop_reason"] == "vector-cap"
    assert one_rows == two_rows
    for key in ("low_weight_trials_done", "occurrence_weight_counts"):
        assert one[key] == two[key]
    assert _outcome(_pass(one)) == _outcome(_pass(two))


def _even_weight_search(generator: np.ndarray, *, threads: int = 1, **options: object) -> tuple[dict, frozenset]:
    payload, vectors = find_low_weight_codewords(
        generator,
        low_weight_method="random-ge",
        stab_target=0,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_class_count=0,
        tb=1,
        seed=11,
        threads=threads,
        decompose=False,
        **options,
    )
    return payload, frozenset(np.packbits(np.asarray(row, dtype=np.uint8)).tobytes() for row in vectors)


def test_supplied_rows_do_not_count_as_samples_in_the_out_of_reach_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    """16384 supplied weight-two rows of the even-weight code, whose weight-two class has 19,900 words, keep the pass."""
    monkeypatch.setenv(PAIR_SCAN_ENV, "1")
    n = 200
    supports = [(i, j) for i in range(n) for j in range(i + 1, n)][: 1 << 14]
    generator = np.zeros((len(supports), n), dtype=np.int8)
    for row, (i, j) in enumerate(supports):
        generator[row, i] = generator[row, j] = 1
    payload, _rows = _even_weight_search(generator, trials=2)
    record = _pass(payload)
    assert record["enabled"] is True
    assert record["stopped_at_trial"] == -1 and record["stop_reason"] == ""
    assert record["pairs_offered"] > 0


def test_pair_scan_method_param_controls_lee_brickell_pass_and_overrides_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`pairScan` in `low_weight_params` accepts `'auto'`, `True`, and `False` and overrides the env variable."""
    matrix = _graph_state(40, seed=3)
    monkeypatch.setenv(PAIR_SCAN_ENV, "0")
    forced, forced_rows = _search(matrix, trials=120, pairScan=True)
    assert _pass(forced)["enabled"] is True and _pass(forced)["pairs_weighed"] > 0

    monkeypatch.setenv(PAIR_SCAN_ENV, "1")
    disabled, _ = _search(matrix, trials=120, pairScan=False)
    assert _pass(disabled)["enabled"] is False and _pass(disabled)["reason"] == "off"
    assert _pass(disabled)["pairs_weighed"] == 0

    auto_payload, auto_rows = _search(matrix, trials=120, pairScan="auto")
    assert _pass(auto_payload)["enabled"] is True and auto_rows == forced_rows

    # On rank 6 < 16 (e.g. Steane [[7,1,3]]), 'auto' leaves the pass off ("rank"), whereas True forces it on.
    monkeypatch.delenv(PAIR_SCAN_ENV, raising=False)
    small = _graph_state(8, seed=1)
    small_auto, _ = _search(small, trials=40, pairScan="auto")
    small_forced, _ = _search(small, trials=40, pairScan=True)
    assert _pass(small_auto)["enabled"] is False and _pass(small_auto)["reason"] == "rank"
    assert _pass(small_forced)["enabled"] is True and _pass(small_forced)["pairs_weighed"] > 0

    for bad in (0, 1, "yes", None):
        with pytest.raises(ValueError, match="pairScan"):
            find_low_weight_codewords(
                matrix, low_weight_method="random-ge", trials=10, low_weight_params={"pairScan": bad}
            )
