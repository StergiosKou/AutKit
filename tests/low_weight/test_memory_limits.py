"""Memory budgets: whole-call peak RSS and native admission before allocation."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _native_harness import skip_on_large_pages
from _test_paths import ROOT

from autkit import _automorphism_native as native
from autkit.runtime import matrix_runtime_io

EXECUTABLE = ROOT / "bin" / "automorphisms"
MIB = 1 << 20


def _zero_bmat(rows: int, cols: int) -> bytes:
    words = cols // 64 + (1 if cols % 64 else 0)
    return b"CBM1BMAT" + struct.pack("<QQQ", rows, cols, words) + bytes(rows * words * 8)


def _blob(matrix: np.ndarray) -> bytes:
    return matrix_runtime_io.matrix_binary_blob(matrix).tobytes()


def _automorphisms(matrix: np.ndarray, vectors: np.ndarray, argv: list[str]) -> dict:
    return native.run_native_automorphisms_binary(_blob(matrix), _blob(vectors), argv)


def _diag(rank: int, cols: int) -> np.ndarray:
    matrix = np.zeros((max(rank, 1), cols), dtype=np.int8)
    matrix[np.arange(rank), np.arange(rank)] = 1
    return matrix


def _argv(lw_mode: str = "random-ge", mb: int = 1, *extra: str, trials: int = 1) -> list[str]:
    argv = ["--backend", "none", "--lw-mode", lw_mode, "--threads", "1", "--memory-budget-mb", str(mb)]
    if lw_mode == "random-ge":
        argv += ["--max-exhaustive-rows", "0", "--trials", str(trials), "--stab-trials", "1", "--stab-target", "0"]
    return argv + list(extra)


def _run_cli(tmp_path: Path, argv: list[str], matrix: np.ndarray | None = None, *, env=None):
    """Run the CLI; return (process, last JSON payload, dumped rows or None)."""
    if not EXECUTABLE.is_file():
        pytest.skip("repo-local automorphisms executable is not built")
    command = [str(EXECUTABLE)]
    if matrix is not None:
        matrix_runtime_io.write_matrix_binary(str(tmp_path / "matrix.bmat"), matrix)
        command += ["--matrix", str(tmp_path / "matrix.bmat")]
    output = tmp_path / "output.bmat"
    output.unlink(missing_ok=True)
    command += [*argv, "--dump-vectors", str(output), "--quiet"]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, env=env, timeout=60)
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    rows = matrix_runtime_io.read_matrix_binary_blob_packed(output.read_bytes()).dense() if output.is_file() else None
    return completed, payload, rows


@pytest.mark.parametrize("mode", ["exhaustive", "random-ge"])
def test_packed_exhaustive_refuses_before_dense_materialization(mode: str) -> None:
    script = r"""
import json, resource, struct, sys
import numpy as np
from autkit import _automorphism_native as native
args = ['--backend', 'none', '--lw-mode', sys.argv[1], '--threads', '1', '--memory-budget-mb', '3']
rows, cols = 20, 300000
words = np.zeros((rows, (cols + 63) // 64), dtype='<u8')
words[:, 0] = np.left_shift(np.uint64(1), np.arange(rows, dtype=np.uint64))
blob = b'CBM1BMAT' + struct.pack('<QQQ', rows, cols, words.shape[1]) + words.tobytes()
native.run_native_low_weight_binary(b'CBM1BMAT' + struct.pack('<QQQ', 0, 1, 1), args)
scale = 1 if sys.platform == 'darwin' else 1024
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
payload, _ = native.run_native_low_weight_binary(blob, args)
print(json.dumps({'payload': payload, 'rss_growth': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale - before}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, mode], capture_output=True, text=True, check=True, timeout=30
    )
    result = json.loads(completed.stdout)
    assert result["payload"]["exhaustive_preflight_feasible"] is False
    assert result["rss_growth"] < 6_000_000, result


def test_packed_fallback_prices_both_packed_owners_and_pending_dense_basis(tmp_path: Path) -> None:
    from _native_harness import compile_cpp, run_native

    source = tmp_path / "packed_fallback.cpp"
    source.write_text(
        r"""
#include "src/cpp/core/desauto/automorphisms.cpp"
int main() {
  for (bool refuse : {false, true}) {
    Config cfg;
    cfg.backend = "none";
    cfg.memory_budget_mb = refuse ? 3 : 4;
    AutomorphismRunResult result;
    stamp_config_telemetry(cfg, result);
    const std::size_t rows = refuse ? 20U : 3U;
    const std::size_t cols = refuse ? 300000U : 1000U;
    PackedMatrix packed(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) packed.row(i)[0] = 1ULL << i;
    Matrix empty;
    CoreRun run(cfg, result, empty, nullptr, &packed);
    admit_input_basis(run);
    if (refuse) {
      cfg.lw_mode = "exhaustive";
      plan_low_weight_search(run);
      if (!run.G_for_vectors.empty() || result.exhaustive_preflight_feasible) return 5;
    }
    try {
      apply_fallback_basis(run);
      if (refuse) return 1;
      const std::size_t packed_bytes = rows * packed.words * 8U;
      if (result.fallback_memory_live_matrix_bytes != rows * cols + 2U * packed_bytes) return 2;
      if (result.fallback_memory_post_core_surviving_input_bytes != packed_bytes) return 3;
    } catch (const std::runtime_error &) {
      if (!refuse || !run.G_for_vectors.empty()) return 4;
    }
    if (!refuse) {
      cfg.lw_mode = "random-ge";
      cfg.low_weight_timeout_sec = 1e-12;
      cfg.include_basis_rows = false;
      CoreRun automatic(cfg, result, empty, nullptr, &packed);
      admit_input_basis(automatic);
      plan_low_weight_search(automatic);
      run_low_weight_search(automatic);
      if (!result.heuristic_memory_preflight_checked || !automatic.G_for_vectors.empty()) return 6;
    }
  }
}
""",
        encoding="utf-8",
    )
    binary = compile_cpp(source, tmp_path / "packed_fallback", flags=["-O0", "-pthread"], includes=[ROOT], timeout=180)
    run_native([binary], timeout=30)


# ---------------------------------------------------------------------------
# Whole-call peak RSS.

_RSS_CASE = ROOT / "codes" / "affine_permutation" / "n1440_k724" / "hx.npy"
_RSS_PROBE = r"""
import json, resource, sys
import numpy as np
from autkit import find_low_weight_codewords

matrix = np.load(sys.argv[1]).astype(np.int8)
method, budget_mb = sys.argv[2], int(sys.argv[3])
# Warm-up loads every native extension and lazy module so the baseline is steady.
find_low_weight_codewords(matrix[:4], low_weight_method=method, trials=4, threads=1)
scale = 1 if sys.platform == "darwin" else 1024
baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
payload, rows = find_low_weight_codewords(
    matrix,
    low_weight_method=method,
    low_weight_class_count=30,
    low_weight_timeout_sec=3.0,
    memory_budget_mb=budget_mb,
)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
print(json.dumps({"baseline": baseline, "peak": peak, "rows": int(rows.shape[0]), "status": payload.get("status")}))
"""


@pytest.mark.medium
@pytest.mark.parametrize("budget_mb", [256, 1024])
@pytest.mark.parametrize("method", ["stern", "random-ge"])
def test_peak_rss_stays_within_the_memory_budget(method: str, budget_mb: int) -> None:
    """Search, eviction and every post-search copy stay within the budget above the baseline."""
    if not _RSS_CASE.is_file():
        pytest.skip("affine permutation [[1440,724]] case is not available")
    completed = subprocess.run(
        [sys.executable, "-c", _RSS_PROBE, str(_RSS_CASE), method, str(budget_mb)],
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["status"] == "ok"
    assert report["rows"] > 0
    # At 1 GiB the store fills (tens of thousands of rows) before the cutoff.
    if budget_mb >= 1024:
        assert report["rows"] > 20_000, report
    assert report["peak"] - report["baseline"] <= budget_mb << 20, report


# ---------------------------------------------------------------------------
# Input admission and argument contracts before any matrix work.


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("dense", "dense input copy refused by native input memory preflight"),
        ("binary", "binary input decode refused by native input memory preflight"),
    ],
)
def test_wide_input_is_refused_before_copy_or_decode(tmp_path: Path, entry: str, message: str) -> None:
    # A low-weight-only binary input decodes to packed rows, so it is priced
    # at one bit per entry: 2 x 6,000,000 bits exceed the 1 MiB budget.
    with pytest.raises(RuntimeError, match=message):
        if entry == "dense":
            native.run_native_low_weight(np.zeros((2, 600_000), dtype=np.int8), _argv())
        else:
            native.run_native_low_weight_binary(_zero_bmat(2, 6_000_000), _argv())


def test_low_weight_binary_input_is_never_decoded_to_bytes() -> None:
    """A matrix whose byte-dense copy (8 MB) exceeds the 4 MiB budget runs from its 1 MB of packed rows."""
    payload, _rows = native.run_native_low_weight_binary(_zero_bmat(8000, 1024), _argv(mb=4))
    assert payload["status"] == "ok", payload
    assert payload["rows_in"] == 8000 and payload["rows_basis"] == 0


@pytest.mark.parametrize(
    ("rows", "cols", "words", "errors", "message"),
    [
        (
            1,
            (1 << 64) - 1,
            ((1 << 64) - 1) // 64 + 1,
            (RuntimeError, OverflowError),
            "payload length|platform size|size overflow",
        ),
        (0, 1 << 31, (1 << 31) // 64, (RuntimeError, ValueError), "signed-index limit"),
    ],
    ids=["huge-header", "signed-index-limit"],
)
def test_malformed_bmat_header_is_rejected_without_allocation(rows, cols, words, errors, message) -> None:
    with pytest.raises(errors, match=message):
        native.run_native_low_weight_binary(b"CBM1BMAT" + struct.pack("<QQQ", rows, cols, words), _argv())


@pytest.mark.parametrize("stab_trials", [1 << 29, (1 << 31) - 1])
def test_large_stability_window_keeps_one_trial_search_bounded(stab_trials: int) -> None:
    matrix = np.eye(4, dtype=np.int8)
    argv = _argv()
    argv[argv.index("--stab-trials") + 1] = str(stab_trials)
    payload, blob = native.run_native_low_weight(matrix, argv)
    assert payload["status"] == "ok"
    rows = matrix_runtime_io.read_matrix_binary_blob_packed(blob).dense()
    assert {tuple(row) for row in rows} == {tuple(row) for row in matrix}


def test_native_random_stability_zero_contract_precedes_matrix_work(tmp_path: Path) -> None:
    """stab-trials=0 with a positive target is refused before the matrix is even read."""
    argv = _argv()
    argv[argv.index("--stab-trials") + 1] = "0"
    argv[argv.index("--stab-target") + 1] = "1"
    with pytest.raises(RuntimeError, match="stab-trials must be positive"):
        native.run_native_low_weight(np.eye(2, dtype=np.int8), argv)
    if EXECUTABLE.is_file():
        completed = subprocess.run(
            [str(EXECUTABLE), "--matrix", str(tmp_path / "must-not-be-read.bmat"), *argv],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 2
        assert "stab-trials must be positive" in completed.stderr
        assert "cannot stat" not in completed.stderr

    # A zero window is valid when stability is disabled.
    argv[argv.index("--stab-target") + 1] = "0"
    payload, _blob = native.run_native_low_weight(np.eye(2, dtype=np.int8), argv)
    assert payload["status"] == "ok"
    assert payload["low_weight_stability_enabled"] is False


# ---------------------------------------------------------------------------
# External vectors, basis and planner admission.


def test_external_vectors_dedup_is_refused_by_memory_preflight() -> None:
    matrix = _diag(2, 20_000)
    payload = _automorphisms(matrix, matrix.copy(), _argv("external"))
    assert payload["status"] == "error"
    assert "external vectors deduplication refused by memory preflight" in payload["message"]


@pytest.mark.parametrize("transport", ["binding", "cli"])
def test_external_source_is_live_during_basis_preflight(tmp_path: Path, transport: str) -> None:
    """600 kB of input copies fit 1 MiB, the generator-only RREF fits, but the live
    300 kB external source must make the combined basis admission fail first."""
    if transport == "binding":
        matrix = _diag(2, 150_000)
        payload = _automorphisms(matrix, matrix.copy(), _argv("external"))
        assert int(payload["basis_memory_bytes_estimate"]) > MIB
    else:
        for name in ("matrix.bmat", "vectors.bmat"):
            (tmp_path / name).write_bytes(_zero_bmat(2, 150_000))
        argv = ["--matrix", str(tmp_path / "matrix.bmat"), "--vectors", str(tmp_path / "vectors.bmat")]
        completed, payload, _rows = _run_cli(tmp_path, [*argv, *_argv("external")])
        assert completed.returncode == 1
    assert payload["status"] == "error"
    assert payload["basis_memory_preflight_checked"] is True
    assert payload["basis_memory_preflight_feasible"] is False
    assert "basis construction refused by memory preflight" in payload["message"]


@pytest.mark.parametrize(
    ("lw_mode", "rank", "cols", "ignored_rows", "extra", "phase"),
    [
        ("random-ge", 2, 192, 4_800, ("--max-vectors", "1", "--memory-guard-rows", "1"), "heuristic"),
        ("random-ge", 0, 128, 7_168, (), "heuristic"),
        ("exhaustive", 2, 224, 4_096, ("--low-weight-class-count", "0"), "exhaustive"),
    ],
    ids=["random", "rank-zero-random", "exhaustive"],
)
def test_ignored_external_owner_is_charged_by_the_planner(lw_mode, rank, cols, ignored_rows, extra, phase):
    """Supplied vectors the method ignores are still live memory and count against the budget."""
    matrix = _diag(rank, cols)
    argv = _argv(lw_mode, 1, *extra)
    baseline = _automorphisms(matrix, np.empty((0, cols), dtype=np.int8), argv)
    payload = _automorphisms(matrix, np.zeros((ignored_rows, cols), dtype=np.int8), argv)
    assert baseline["status"] == "ok"
    assert payload["status"] == "error"
    assert payload["basis_memory_preflight_feasible"] is True
    prefix = "exhaustive_preflight" if phase == "exhaustive" else "heuristic_memory_preflight"
    assert payload[f"{prefix}_checked"] is True
    assert payload[f"{prefix}_feasible"] is False
    assert payload[f"{phase}_memory_bytes_estimate"] > payload["memory_budget_bytes"]
    refused = "random-GE search" if phase == "heuristic" else "exhaustive enumeration"
    assert f"{refused} refused by" in payload["message"]


def test_random_bounded_timeline_is_a_fixed_preflight_owner() -> None:
    payload, _blob = native.run_native_low_weight(_diag(2, 10_000), _argv())
    assert payload["status"] == "error"
    assert payload["heuristic_memory_preflight_feasible"] is False
    assert int(payload["heuristic_memory_payload_serialization_fixed_bytes"]) > 0
    assert int(payload["heuristic_memory_result_transport_per_retained_row_bytes"]) > 0
    assert "random-GE search refused by memory preflight" in payload["message"]


@pytest.mark.parametrize(("tb", "include_basis_rows"), [(1, True), (1, False), (2, True), (3, True)])
def test_random_timeline_payload_uses_event_and_metric_bounds(
    tb: int, include_basis_rows: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timeline payload reservation is bounded by insert events and metric classes, not by n."""
    monkeypatch.setenv("AUTKIT_LW_TIMELINE", "1")
    argv = [*_argv("random-ge", 4), "--tb", str(tb)]
    if not include_basis_rows:
        argv.append("--no-include-basis-rows")
    payload, _blob = native.run_native_low_weight(np.eye(3, 12, dtype=np.int8), argv)

    events = 3 + (3 if include_basis_rows else 0)
    hamming_classes = min(12, events)
    metric_classes = min(12 // tb, events)
    # Class zero runs the rank-support frontier: each strict reduction (at most
    # trials + 1 = 2 here) may force a sample, plus one forced final sample.
    samples = events + min(metric_classes, events, 2) + 1
    cumulative = metric_classes * samples - metric_classes * (metric_classes - 1) // 2
    class_occurrences = 8 * hamming_classes if tb == 1 else 6 * metric_classes + 2 * hamming_classes
    expected = 128 * 1024 + 512 * (class_occurrences + metric_classes + samples + cumulative)
    assert payload["status"] == "ok"
    assert int(payload["heuristic_memory_payload_serialization_fixed_bytes"]) == expected


# ---------------------------------------------------------------------------
# B-matrix augmentation.


def test_random_add_b_reserves_post_search_rows_within_the_budget() -> None:
    matrix = np.random.default_rng(123).integers(0, 2, size=(16, 32), dtype=np.int8)
    extra = ("--tb", "2", "--add-b", "--low-weight-class-count", "32", "--memory-guard-rows", "0", "--max-vectors", "0")
    payload, blob = native.run_native_low_weight(matrix, _argv("random-ge", 2, *extra, trials=1_000_000))

    b_rows = matrix.shape[1] // 2
    assert payload["status"] == "ok"
    # The row capacity is sized for the reference worker count, so the run fits with room to spare.
    assert payload["heuristic_memory_bytes_estimate"] <= payload["memory_budget_bytes"]
    # Reaching the row capacity evicts heavy classes; the B rows are reserved on top.
    assert b_rows < payload["rows_v"] <= payload["heuristic_memory_budget_row_capacity"] + b_rows
    assert payload["block_augmentation_preflight_feasible"] is True
    assert payload["block_augmentation_memory_bytes_estimate"] <= payload["memory_budget_bytes"]
    assert len(blob) == 32 + payload["rows_v"] * 8


def test_packed_random_ge_rows_are_materialized_with_room_for_b() -> None:
    """Packed search rows and the B block take one allocation, so the preflight admits what fits."""
    rng = np.random.default_rng(17)
    x = rng.integers(0, 2, size=(12, 2048), dtype=np.int8)
    z = rng.integers(0, 2, size=(12, 2048), dtype=np.int8)
    matrix = np.ascontiguousarray(np.hstack([x, z, x ^ z]))
    argv = _argv("random-ge", 32, "--tb", "3", "--add-b", "--low-weight-class-count", "2048", trials=2048)
    argv[argv.index("--threads") + 1] = "2"
    argv[argv.index("--stab-trials") + 1] = "32"
    payload, blob = native.run_native_low_weight(matrix, argv)
    b_rows = matrix.shape[1] // 3
    assert payload["status"] == "ok", payload.get("message")
    assert payload["rows_v"] > b_rows
    assert payload["block_augmentation_memory_bytes_estimate"] <= payload["memory_budget_bytes"]
    rows = matrix_runtime_io.read_matrix_binary_blob_packed(blob).dense()
    half = np.arange(b_rows)
    expected_b = np.zeros((b_rows, matrix.shape[1]), dtype=np.int8)
    expected_b[half, half] = expected_b[half, half + b_rows] = expected_b[half, half + 2 * b_rows] = 1
    np.testing.assert_array_equal(rows[-b_rows:], expected_b)


@pytest.mark.parametrize(
    ("lw_mode", "rank", "tb", "cols", "flags", "b_bytes"),
    [
        ("exhaustive", 2, 2, 1_024, ("--add-b", "--low-weight-class-count", "0"), 512 * 1_024),
        ("external", 1, 2, 896, ("--add-b",), 448 * 896),
        ("external", 1, 3, 1_152, ("--add-b-to-checks",), 384 * 1_152),
    ],
    ids=["exhaustive-add-b", "external-add-b", "external-add-b-to-checks"],
)
def test_augmentation_refuses_at_shared_result_boundary(lw_mode, rank, tb, cols, flags, b_bytes) -> None:
    matrix = _diag(rank, cols)
    argv = _argv(lw_mode, 1, "--tb", str(tb), *flags)
    if lw_mode == "external":
        payload = _automorphisms(matrix, matrix.copy(), argv)
    else:
        payload, blob = native.run_native_low_weight(matrix, argv)
        assert blob == b""
    assert payload["status"] == "error"
    assert payload["block_augmentation_preflight_checked"] is True
    assert payload["block_augmentation_preflight_feasible"] is False
    assert payload["block_augmentation_b_matrix_bytes"] == b_bytes
    assert payload["block_augmentation_memory_bytes_estimate"] > payload["memory_budget_bytes"]
    assert "B-matrix augmentation refused by memory preflight" in payload["message"]


@pytest.mark.parametrize(("tb", "cols"), [(2, 64), (3, 96)])
def test_rank_zero_add_b_and_checks_are_admitted_in_both_block_modes(tb: int, cols: int) -> None:
    argv = _argv("random-ge", 1, "--tb", str(tb), "--add-b", "--add-b-to-checks")
    payload, blob = native.run_native_low_weight(np.zeros((1, cols), dtype=np.int8), argv)
    b_rows = cols // tb
    assert payload["status"] == "ok"
    assert payload["rows_v"] == b_rows
    assert payload["block_augmentation_memory_bytes_estimate"] <= payload["memory_budget_bytes"]
    assert len(blob) == 32 + b_rows * (cols // 64 + (1 if cols % 64 else 0)) * 8


def test_packed_lazy_exhaustive_materializes_and_appends_b_without_width_fill_row() -> None:
    cols = 128
    argv = _argv("exhaustive", 2, "--tb", "2", "--add-b", "--exhaustive-lazy-unpack", "--low-weight-class-count", "0")
    payload, blob = native.run_native_low_weight(_diag(2, cols), argv)
    rows = matrix_runtime_io.read_matrix_binary_blob_packed(blob).dense()
    half = np.arange(cols // 2)
    expected_b = np.zeros((cols // 2, cols), dtype=np.int8)
    expected_b[half, half] = expected_b[half, half + cols // 2] = 1
    assert payload["status"] == "ok"
    assert rows.shape == (payload["rows_v"], cols)
    np.testing.assert_array_equal(rows[-(cols // 2) :], expected_b)


# ---------------------------------------------------------------------------
# Fallback (external basis) transport: admitted on the max of exclusive phases.


def _fallback_argv(tmp_path: Path, cols: int, mb: int, max_vectors: int = 0) -> list[str]:
    vectors = tmp_path / "empty-vectors.bmat"
    vectors.write_bytes(_zero_bmat(0, cols))
    return _argv("external", mb, "--vectors", str(vectors), "--max-vectors", str(max_vectors))


@pytest.mark.parametrize(
    ("transport", "fitting_rank", "route"),
    [("binding", 495, "binding-capture"), ("cli", 510, "streamed-dump")],
)
def test_fallback_phase_max_has_exact_three_mib_boundary(
    tmp_path: Path, transport: str, fitting_rank: int, route: str
) -> None:
    """The binding pays for its captured blob, so its exact boundary sits lower than the streamed CLI's."""
    argv = _fallback_argv(tmp_path, 2_000, 3)
    results = {}
    for rank in (fitting_rank, fitting_rank + 1):
        matrix = _diag(rank, 2_000)
        if transport == "binding":
            payload, blob = native.run_native_low_weight(matrix, argv)
            rows = matrix_runtime_io.read_matrix_binary_blob_packed(blob).dense() if blob else None
        else:
            completed, payload, rows = _run_cli(tmp_path, argv, matrix)
            assert completed.returncode == (0 if rank == fitting_rank else 1)
        assert payload["fallback_memory_transport_route"] == route
        results[rank] = (payload, rows, matrix)

    fitting, fitting_rows, fitting_matrix = results[fitting_rank]
    assert fitting["status"] == "ok"
    assert int(fitting["fallback_memory_bytes_estimate"]) <= 3 * MIB
    assert np.array_equal(fitting_rows, fitting_matrix)
    refusing, refusing_rows, _ = results[fitting_rank + 1]
    assert refusing_rows is None
    assert refusing["status"] == "error"
    assert refusing["fallback_memory_preflight_feasible"] is False
    assert int(refusing["fallback_memory_bytes_estimate"]) > 3 * MIB
    # Phases are mutually exclusive: admission takes their max, never their sum.
    phases = ("core", "post_core", "binding_parse", "binding_copy", "backend_cayley", "backend_result")
    peaks = [int(fitting[f"fallback_memory_{phase}_phase_peak_bytes"]) for phase in phases]
    assert int(fitting["fallback_memory_bytes_estimate"]) == max(peaks)


def test_fallback_max_vectors_truncates_transferred_owner_without_copy(tmp_path: Path) -> None:
    matrix = _diag(400, 2_000)
    argv = _fallback_argv(tmp_path, 2_000, 4, max_vectors=1)
    direct, direct_blob = native.run_native_low_weight(matrix, argv)
    completed, cli, cli_rows = _run_cli(tmp_path, argv, matrix)
    assert completed.returncode == 0
    for payload in (direct, cli):
        assert payload["status"] == "ok"
        assert int(payload["rows_v"]) == 1
        assert payload["low_weight_stop_reason"] == "vector-cap"
        assert payload["fallback_memory_basis_owner_reused"] is True
    assert np.array_equal(matrix_runtime_io.read_matrix_binary_blob_packed(direct_blob).dense(), matrix[:1])
    assert np.array_equal(cli_rows, matrix[:1])


# ---------------------------------------------------------------------------
# Backend generator graph: bounded or refused before the flat decode.


def _fake_desauto(tmp_path: Path, generator_count: int) -> tuple[list[str], dict[str, str]]:
    """A fake desauto emitting ``generator_count`` copies of the identity on one point.

    A /bin/sh wrapper runs the body with this interpreter, which may itself be a script (the sanitizer lane's
    Python shim): macOS does not run a #! file whose interpreter is another #! file.
    """
    body = tmp_path / "fake-desauto.py"
    marker = tmp_path / "backend-launched"
    body.write_text(
        "import os, sys\n"
        "open(os.environ['NATIVE_TEST_DESAUTO_MARKER'], 'wb').close()\n"
        "with open(sys.argv[-1], 'w', encoding='ascii') as out:\n"
        "    out.write('A.forder: 1;\\nA.generators:\\n')\n"
        f"    out.write('/1/,\\n' * {generator_count - 1})\n"
        "    out.write('/1/;\\nFINISH;\\n')\n"
    )
    script = tmp_path / "fake-desauto"
    script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{body}" "$@"\n')
    script.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    argv = ["--backend", "desauto", "--desauto", str(script), "--lw-mode", "external", "--memory-budget-mb", "1"]
    return [*argv, "--tmp-dir", str(work), "--quiet"], {**os.environ, "NATIVE_TEST_DESAUTO_MARKER": str(marker)}


@skip_on_large_pages
def test_nonfallback_binding_generator_graph_is_admitted_before_flat_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    matrix = np.eye(1, dtype=np.int8)
    argv, env = _fake_desauto(tmp_path, 10_000)
    monkeypatch.setenv("NATIVE_TEST_DESAUTO_MARKER", env["NATIVE_TEST_DESAUTO_MARKER"])

    refused = _automorphisms(matrix, matrix, [*argv, "--max-json-generators", "-1"])
    assert refused["status"] == "error"
    assert "desauto result refused by memory preflight" in refused["message"]
    assert refused["backend_result_memory_preflight_feasible"] is False
    assert refused["backend_result_memory_refusal_reason"] == "memory-budget"
    assert int(refused["backend_result_generator_python_graph_bytes"]) == 5_760_000
    assert int(refused["backend_result_memory_phase_peak_bytes"]) > MIB

    bounded = _automorphisms(matrix, matrix, [*argv, "--max-json-generators", "0"])
    assert bounded["status"] == "ok", bounded.get("message")
    assert bounded["generator_count"] == 10_000
    assert bounded["generators"] == []
    assert bounded["generators_truncated"] is True
    assert int(bounded["backend_result_memory_phase_peak_bytes"]) <= MIB

    # Same request through every binding route (capture, native store) is refused too.
    vectors = tmp_path / "vectors.bmat"
    matrix_runtime_io.write_matrix_binary(str(vectors), matrix)
    route_argv = [*argv, "--vectors", str(vectors), "--max-json-generators", "-1"]
    captured, blob = native.run_native_low_weight(matrix, route_argv)
    store_path = tmp_path / "refused.cw.npz"
    stored = native.run_native_low_weight_store_binary(_blob(matrix), str(store_path), route_argv)
    for payload in (captured, stored):
        assert payload["status"] == "error"
        assert "desauto result refused by memory preflight" in payload["message"]
    assert blob == b""
    assert not store_path.exists()

    # The CLI streams the generator JSON and needs no Python graph: it fits.
    completed, cli, _rows = _run_cli(
        tmp_path, ["--vectors", str(vectors), *argv, "--max-json-generators", "-1"], matrix, env=env
    )
    assert completed.returncode == 0
    assert cli["status"] == "ok"
    assert len(cli["generators"]) == 10_000
    assert int(cli["backend_result_binding_parse_phase_peak_bytes"]) == 0


def test_backend_generator_storm_is_prefix_bounded_or_refused_before_decode(tmp_path: Path) -> None:
    results = {}
    for limit in (0, -1):
        case = tmp_path / str(limit)
        case.mkdir()
        argv, env = _fake_desauto(case, 100_000)
        (case / "vectors.bmat").write_bytes(_zero_bmat(0, 1))
        cli_argv = ["--vectors", str(case / "vectors.bmat"), *argv, "--max-json-generators", str(limit)]
        results[limit] = _run_cli(case, cli_argv, np.eye(1, dtype=np.int8), env=env)

    bounded_run, bounded, _ = results[0]
    assert bounded_run.returncode == 0
    assert bounded["status"] == "ok"
    assert bounded["generator_count"] == 100_000
    assert bounded["generators"] == []
    assert bounded["generators_truncated"] is True
    assert int(bounded["backend_result_memory_phase_peak_bytes"]) <= MIB

    refused_run, refused, _ = results[-1]
    assert refused_run.returncode == 1
    assert "desauto result refused by memory preflight" in refused["message"]
    assert refused["backend_result_memory_preflight_feasible"] is False
    assert int(refused["backend_result_memory_phase_peak_bytes"]) > MIB
    assert refused["fallback_memory_refusal_reason"] == "backend-result-memory-budget"


# ---------------------------------------------------------------------------
# Retained-row capacity against the budget.

_CAPACITY_BUDGETS_MB = (64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 2048)


def _non_decreasing(values: list[int]) -> bool:
    return all(a <= b for a, b in zip(values, values[1:], strict=False))


def test_random_ge_row_capacity_never_falls_as_the_budget_grows() -> None:
    """Increasing memory preserves planned row capacity across worker-count transitions."""
    from _code_fixtures import _split_symp, _tripled, corpus

    from autkit.automorphism.automorphism_finder import find_automorphisms

    code = corpus("hyperbolic/surface_n768_k66")
    qpcm = _tripled(_split_symp(np.asarray(code["hx"]), np.asarray(code["hz"])))

    def capacity(budget_mb: int, threads: int) -> tuple[int, int]:
        payload = find_automorphisms(
            qpcm, tb=3, backend="none", low_weight_timeout_sec=1e-9, memory_budget_mb=budget_mb, threads=threads
        )
        return int(payload["heuristic_memory_retained_row_capacity"]), int(payload["heuristic_memory_planned_workers"])

    plans = [capacity(budget, 4) for budget in _CAPACITY_BUDGETS_MB]
    assert _non_decreasing([rows for rows, _workers in plans]), plans
    assert _non_decreasing([workers for _rows, workers in plans]), plans
    assert {workers for _rows, workers in plans} >= {1, 4}  # the sweep crosses the worker transitions
    # The capacity is the same at every thread count.
    assert capacity(448, 1)[0] == capacity(448, 10)[0] == plans[_CAPACITY_BUDGETS_MB.index(448)][0]


@pytest.mark.parametrize(
    ("shape", "options"),
    [((300, 1000, 290), {"p1": 3, "p2": 3, "window": 20}), ((2000, 6000, 1990), {"p1": 2, "p2": 2})],
)
def test_stern_row_capacity_never_falls_as_the_budget_grows(shape: tuple[int, int, int], options: dict) -> None:
    native = pytest.importorskip("autkit._stern_ge_lw_native")

    def plan(budget_mb: int, threads: int) -> dict | None:
        try:
            # A trial budget is the plan's stop: without a timer the native defaults have none.
            return native.plan_stern_ge_memory(
                *shape, memory_budget_mb=budget_mb, threads=threads, iter_count=1, **options
            )
        except ValueError:  # not even one worker fits
            return None

    plans = [p for p in (plan(budget, 16) for budget in _CAPACITY_BUDGETS_MB) if p is not None]
    capacities = [int(p["stern_memory_plan_merged_row_capacity"]) for p in plans]
    workers = [int(p["stern_memory_plan_seed_workers"]) for p in plans]
    assert _non_decreasing(capacities), list(zip(capacities, workers, strict=True))
    assert len(set(workers)) > 1  # the sweep crosses worker transitions
    for p in plans:
        single = plan(int(p["stern_memory_budget_requested_mb"]), 1)
        assert single is not None
        assert single["stern_memory_plan_merged_row_capacity"] == p["stern_memory_plan_merged_row_capacity"]
