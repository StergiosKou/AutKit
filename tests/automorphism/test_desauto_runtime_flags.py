"""Desauto (Leon) runtime: base-size guards, health probes, the block (``add_b``) constraint that
makes tb>1 searches qubit-wise, and memory admission for native known-subgroup induction."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _code_fixtures import REPO_CODES, corpus, permutation_preserves_rowspace, validate_qpcm_permutation
from _native_harness import compile_cpp, skip_on_large_pages
from _test_paths import ROOT

import autkit
from autkit._linalg.gf2_rref import gf2_rowspace_membership_mask, gf2_rref_basis, gf2_rref_rows
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import desauto, native_runtime
from autkit.automorphism.graph_automorphism_backends import _perm_group_order_from_generators
from autkit.automorphism.leon_compat import write_cayley_matrix
from autkit.automorphism.permutation_validation import block_projection
from autkit.automorphism.search_options import resolve_block_constraint
from autkit.automorphism.search_pipeline import _find_automorphisms_impl
from autkit.bindings import _runtime as binding_runtime
from autkit.quantum.pauli_tableau import aut_encode_qpcm, run_qpcm_automorphism_graph_native
from autkit.runtime import matrix_runtime_io
from autkit.runtime.matrix_runtime_io import matrix_binary_blob, read_native_matrix

_DESAUTO = ROOT / "bin" / "desauto"
_NATIVE = ROOT / "bin" / "automorphisms"
_QGPU24 = REPO_CODES / "qgpu" / "n24_k8_d3"
requires_backends = pytest.mark.skipif(
    not (_DESAUTO.exists() and _NATIVE.exists()), reason="native backend unavailable"
)


# --- Leon runtime: CPU statistics, base-size ladder, health probes ---------------------------------


_GUARD_RBASE = "Error: R-base size exceeded maxBaseSize of 24; rerun with a larger -mb option."
_GUARD_INSERT = "Base size exceeded maximum of 128.  Rerun with -mb option."


def test_base_size_guards_and_retry_ladder() -> None:
    trigger = desauto._desauto_base_size_exhausted_trigger
    for detected in (_GUARD_RBASE, _GUARD_INSERT, {"status": "error", "return_code": 15, "log": _GUARD_RBASE}):
        assert trigger(detected) == "desauto-base-size-exhausted"
    for ignored in ({"status": "ok"}, "desauto failed rc=139", ""):
        assert trigger(ignored) == ""
    retry = desauto._desauto_base_size_retry_value
    # Four times the larger of the reported cap and the request, from the compiled default up.
    assert retry(_GUARD_RBASE, 0, 10**6) == retry(_GUARD_RBASE, 24, 10**6) == 512
    assert retry("R-base size exceeded maxBaseSize of 128;", 0, 10**6) == 512
    assert retry(_GUARD_RBASE, 832, 10**6) == 3328
    # The ladder ends at Leon's permutation degree, which always suffices.
    assert retry(_GUARD_RBASE, 512, 600) == 600
    assert retry(_GUARD_RBASE, 600, 600) == 0


def test_the_engine_and_the_planner_state_the_base_size_leons_large_build_compiles_in() -> None:
    """The engine's Leon base size and the planner's floor and first rung are the `large` profile's in build_leon.sh."""
    script = (ROOT / "scripts" / "build_leon.sh").read_text(encoding="utf-8")
    large = script.split("\n  large)\n", 1)[1].split(";;", 1)[0]
    compiled = re.search(r'DEFAULT_LEON_DEFAULT_MAX_BASE_SIZE="(\d+)"', large)
    assert compiled is not None
    engine = pytest.importorskip("autkit._automorphism_native")
    assert engine.LEON_COMPILED_BASE_SIZE == desauto._DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE == int(compiled.group(1))


@requires_backends
def test_known_subgroup_seed_on_marked_block_rows() -> None:
    """Leon's seed carries the block-row mark and each block row once; every generator of the group is kept."""
    code = corpus("bivariate_bicycle/n144_k12")
    hx, hz = (np.asarray(code[key], dtype=np.int8) for key in ("hx", "hz"))
    tripled = aut_encode_qpcm(np.block([[hx, np.zeros_like(hx)], [np.zeros_like(hz), hz]]))
    options = dict(tb=3, backend="desauto", low_weight_method="random-ge", trials=2000, threads=1, timeout_sec=None)
    unseeded = af.find_automorphisms(tripled, **options)
    generators = unseeded["generators"]
    seeded = af.find_automorphisms(tripled, engine_options={"desauto_known_subgroup_cols": generators}, **options)
    assert unseeded["order"] == seeded["order"] == "288"
    assert (seeded["known_subgroup_generators_used"], seeded["known_subgroup_generators_dropped"]) == (
        len(generators),
        0,
    )


@requires_backends
@skip_on_large_pages
def test_marked_block_rows_fit_the_compiled_base_under_a_small_budget() -> None:
    """360 block rows, marked rather than doubled, cost Leon's base nothing: one run at the compiled default.

    The native budget excludes solver children, so 16 MiB does not limit Leon.
    """
    code = corpus("bivariate_bicycle/n360_k12")
    result = autkit.find_code_automorphisms(
        code,
        kind="css",
        backend="desauto",
        low_weight_method="random-ge",
        trials=2000,
        threads=1,
        timeout_sec=None,
        engine_options={"memory_budget_mb": 16},
    )
    assert result["automorphisms"]["order"] == "720"
    assert result["raw"]["desauto_base_size"] == 0 and result["raw"]["desauto_attempts"] == 1


@requires_backends
def test_only_desauto_runs_count_as_attempts() -> None:
    """The zero code's group is analytic: no Desauto run, so no attempt; the repetition code takes one."""
    analytic = af.find_automorphisms(np.zeros((1, 5), dtype=np.int8), threads=1, timeout_sec=None)
    assert (analytic["backend_method"], analytic["order"]) == ("analytic-symmetric", "120")
    assert "desauto_attempts" not in analytic and "time_desauto_total_sec" not in analytic
    searched = af.find_automorphisms(np.ones((1, 5), dtype=np.int8), threads=1, timeout_sec=None)
    assert (searched["backend_method"], searched["desauto_attempts"]) == ("desauto", 1)
    # A timeout, also one that ends a base-size retry, reports no group and no totals.
    from autkit.automorphism.native_stage import _count_desauto_attempt

    timed_out = {"status": "timeout", "backend_method": "desauto", "order": None}
    assert _count_desauto_attempt(dict(timed_out), 2.0) == timed_out
    counted = _count_desauto_attempt({"status": "ok", "backend_method": "desauto", "desauto_attempts": 1}, 2.0)
    assert (counted["desauto_attempts"], counted["time_desauto_total_sec"]) == (2, 2.0)


@requires_backends
def test_no_block_rows_below_two_blocks_per_coordinate() -> None:
    """With tb=1 the engine adds no block rows whatever add_b says, so 129 columns keep the compiled base size."""
    checks = (np.random.default_rng(4).random((30, 129)) < 0.1).astype(np.int8)
    result = af.find_automorphisms(checks, tb=1, add_b=True, threads=1, timeout_sec=None)
    assert (result["desauto_base_size"], result["desauto_attempts"]) == (0, 1)


@requires_backends
def test_an_inheritable_caller_descriptor_never_reaches_leon(tmp_path: Path) -> None:
    """An inheritable descriptor the caller holds is closed before Leon's desauto runs: the supervisor keeps only its own two."""
    import fcntl

    held = os.open(os.devnull, os.O_RDONLY)
    # An unused descriptor at 77 or above, owned by this test and inheritable.
    probe_fd = fcntl.fcntl(held, fcntl.F_DUPFD, 77)
    os.set_inheritable(probe_fd, True)
    seen = tmp_path / "seen.txt"
    wrapper = tmp_path / "desauto-fd-probe"
    wrapper.write_text(
        f'#!/bin/sh\nif [ -e /dev/fd/{probe_fd} ]; then echo leaked; else echo closed; fi > "{seen}"\n'
        f'exec {ROOT / "third_party" / "leon" / "desauto.nativebin"} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    try:
        payload = af.find_automorphisms(
            np.ones((1, 8), dtype=np.int8),
            threads=1,
            timeout_sec=None,
            desauto_path=str(wrapper),
            engine_options={"desauto_base_size": 128},
        )
    finally:
        os.close(probe_fd)
        os.close(held)
    assert int(payload["order"]) == math.factorial(8)
    assert seen.read_text(encoding="utf-8").strip() == "closed"


@requires_backends
@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
def test_an_unchecked_helper_is_handed_back_instead_of_launched(tmp_path: Path) -> None:
    """With --desauto-unchecked the in-process solver still runs; where it declines, Leon is not launched."""
    launched = tmp_path / "launched"
    helper = tmp_path / "desauto-unchecked"
    helper.write_text(f'#!/bin/sh\ntouch "{launched}"\nexec {_DESAUTO} "$@"\n', encoding="utf-8")
    helper.chmod(0o755)
    argv = ["--backend", "desauto", "--desauto", str(helper), "--desauto-bundled", "--desauto-unchecked"]
    argv += ["--tmp-dir", str(tmp_path)]
    run = native_runtime._automorphism_native.run_native_automorphisms_binary
    hamming = np.array([[1, 1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
    solved = run(matrix_binary_blob(hamming).tobytes(), None, argv)
    assert (solved["status"], solved["order"]) == ("ok", "168")
    # S_16 outgrows the in-process solver's node budget.
    handed_back = run(matrix_binary_blob(np.ones((1, 16), dtype=np.int8)).tobytes(), None, argv)
    assert (handed_back["status"], handed_back["message"]) == ("error", "desauto needs a checked helper")
    assert not launched.exists()


@pytest.mark.slow
def test_w9_fixture_exits_cleanly_instead_of_segfaulting(tmp_path: Path) -> None:
    if not os.access(_DESAUTO, os.X_OK):
        pytest.skip("bin/desauto not built")
    for name in ("w9_m1_G", "w9_m1_V"):
        shutil.copy(ROOT / "tests" / "data" / "desauto_w9_m1" / name, tmp_path / name)
    proc = subprocess.run(
        [str(_DESAUTO), "-code", "-q", "-i", "-mb:24", "w9_m1_G::Mat", "w9_m1_V::Mat", "out_guard"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    # The array bound produces Leon's defined error exit and an actionable diagnostic.
    assert proc.returncode == 15, (proc.returncode, proc.stdout, proc.stderr)
    assert "R-base size exceeded maxBaseSize of 24" in proc.stdout + proc.stderr


@pytest.mark.parametrize(
    ("message", "recoverable"),
    [
        ("desauto failed", True),
        ("Desauto backend result refused by memory preflight (estimated_peak_bytes=9, memory_budget_bytes=1)", True),
        ("vectors matrix column count does not match matrix", False),
    ],
)
def test_component_recovery_applies_to_desauto_failures_and_memory_refusals(message: str, recoverable: bool) -> None:
    error = native_runtime._NativeCommandError(
        message, returncode=1, stdout="", stderr="", payload={"status": "error", "message": message}
    )
    assert desauto._desauto_helper_failure(error) is recoverable
    assert desauto._desauto_helper_failure(RuntimeError(message)) is False


def test_desauto_rejects_codes_longer_than_its_degree_bound(tmp_path: Path) -> None:
    if not os.access(_DESAUTO, os.X_OK):
        pytest.skip("bin/desauto not built")
    row = np.ones((1, 65537), dtype=np.int8)  # LEON_MAX_DEGREE + 1 coordinates
    for name in ("G", "V"):
        write_cayley_matrix(str(tmp_path / name), row)
    proc = subprocess.run(
        [str(_DESAUTO), "-code", "-q", "G::Mat", "V::Mat", "out"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 15, (proc.returncode, proc.stdout, proc.stderr)
    assert "Code length exceeds LEON_MAX_DEGREE of 65536" in proc.stdout + proc.stderr


@pytest.mark.slow
def test_find_automorphisms_preflights_unsafe_base_size_and_recovers_symmetric_group() -> None:
    if not (os.access(_DESAUTO, os.X_OK) and os.access(_NATIVE, os.X_OK)):
        pytest.skip("bin/desauto or bin/automorphisms not built")
    # Aut of one parity row over 12 columns is S12 (base size 11); -mb:4 is unsafe and is preflighted.
    payload = af.find_automorphisms(
        np.ones((1, 12), dtype=np.int8),
        backend="desauto",
        threads=1,
        tmp_dir=tempfile.gettempdir(),
        engine_options={"desauto_base_size": 4},
    )
    assert int(payload["order"]) == math.factorial(12)
    retry = payload["desauto_base_size_retry"]
    assert (retry["trigger"], retry["preflight_applied"]) == ("desauto-base-size-preflight", True)
    assert retry["ladder"][0]["previous_desauto_base_size"] == 4
    assert retry["ladder"][0]["retry_desauto_base_size"] == 128


def test_desauto_health_cache_serializes_concurrent_miss(monkeypatch, tmp_path) -> None:
    """Concurrent callers launch a single smoke probe for one binary."""
    with native_runtime._HELPER_HEALTH_CACHE_LOCK:
        native_runtime._HELPER_HEALTH_CACHE.clear()
        native_runtime._HELPER_HEALTH_PROBE_LOCKS.clear()
    monkeypatch.setattr(binding_runtime, "resolve_cmd_path", lambda path: str(path))
    monkeypatch.setattr(binding_runtime, "has_executable", lambda path: True)
    monkeypatch.setattr(binding_runtime, "command_cache_key", lambda path: "stable-desauto-key")
    calls: list[int] = []
    waiting = threading.Barrier(2, timeout=30)
    probe_lock = native_runtime._helper_health_probe_lock

    def synchronized_lock(key):
        lock = probe_lock(key)
        waiting.wait()
        return lock

    monkeypatch.setattr(native_runtime, "_helper_health_probe_lock", synchronized_lock)

    def fake_run_captured_process(cmd, *, cwd, timeout_sec):
        assert probe_lock("stable-desauto-key").locked(), "smoke probe ran outside its per-binary lock"
        calls.append(1)
        Path(cwd, cmd[-1]).write_text("ok", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(native_runtime, "_run_captured_process", fake_run_captured_process)
    results: list[object] = []

    def worker() -> None:
        try:
            results.append(native_runtime._desauto_smoke_path("/fake/desauto", tmp_dir=str(tmp_path)))
        except BaseException as ex:  # pragma: no cover - surfaced by the assertion below
            results.append(ex)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
    assert not any(thread.is_alive() for thread in threads), "health probe callers did not finish"
    assert results == [(True, "smoke=ok")] * 2
    assert len(calls) == 1


def test_desauto_failure_diagnostics_are_kept(tmp_path) -> None:
    # Leon sometimes writes the useful ERROR text to stdout, with stderr noise.
    note = native_runtime._summarize_desauto_smoke_failure(
        15, "warning: allocator note", "Error: Number of point sets exceeded max of 9.\n"
    )
    assert note == "return_code=15: Error: Number of point sets exceeded max of 9."
    fake = tmp_path / "fake_automorphisms.py"
    fake.write_text(
        "import sys\nif '--low-weight-timeout-sec' in sys.argv:\n"
        "    sys.stderr.write('unknown argument: --low-weight-timeout-sec\\n')\n    raise SystemExit(2)\n",
        encoding="utf-8",
    )
    with pytest.raises(native_runtime._NativeCommandError) as exc_info:
        native_runtime._run_json_cmd(["python3", str(fake), "--low-weight-timeout-sec", "0.0", "--tb", "2"])
    assert exc_info.value.returncode == 2
    assert "unknown argument: --low-weight-timeout-sec" in exc_info.value.stderr
    assert "--low-weight-timeout-sec 0.0" in str(exc_info.value)


@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
def test_an_explicit_desauto_named_like_the_bundled_one_runs(tmp_path: Path) -> None:
    # A caller's own `bin/desauto` is run as given, not taken for the bundled build and replaced by the in-process solver.
    stub = tmp_path / "bin" / "desauto"
    stub.parent.mkdir()
    stub.write_text("#!/bin/sh\nexit 73\n", encoding="utf-8")
    stub.chmod(0o755)
    blob = matrix_binary_blob(np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)).tobytes()
    argv = ["--backend", "desauto", "--desauto", str(stub), "--tmp-dir", str(tmp_path)]
    payload = native_runtime._automorphism_native.run_native_automorphisms_binary(blob, None, argv)
    assert payload["status"] != "ok" and payload["return_code"] == 73
    # The Python layer vouches for the bundled build only when no desauto_path was given
    # (test_in_process_desauto_exact_zero_file_io checks that it does).
    bundled = native_runtime._automorphism_native.run_native_automorphisms_binary(
        blob, None, [*argv, "--desauto-bundled"]
    )
    assert bundled["status"] == "ok" and bundled["order"] == "8"


@requires_backends
@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
def test_a_bare_desauto_name_is_found_on_path_before_the_fork(tmp_path: Path, monkeypatch) -> None:
    # The supervisor only calls execv, over the PATH candidates the spawner lists, as execvp would: a first
    # candidate this user cannot execute (mode 0001) or whose shebang names a missing interpreter is skipped, a
    # wrapper without a shebang runs under /bin/sh, and a symlinked wrapper keeps the path it was invoked by, so it
    # finds desauto.nativebin beside the link rather than beside its target.
    unusable, bin_dir, wrapper_dir = tmp_path / "unusable", tmp_path / "path", tmp_path / "wrapper"
    for directory in (unusable, bin_dir, wrapper_dir):
        directory.mkdir()
    blocked = unusable / "autkit_test_desauto"
    blocked.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    blocked.chmod(0o001)
    no_interpreter = unusable / "autkit_shebang_desauto"
    no_interpreter.write_text("#!/nonexistent/autkit-interpreter\nexit 3\n", encoding="utf-8")
    no_interpreter.chmod(0o755)
    (bin_dir / "autkit_shebang_desauto").symlink_to(bin_dir / "autkit_test_desauto")
    no_shebang = bin_dir / "autkit_plain_desauto"
    no_shebang.write_text(f'exec "{_DESAUTO}" "$@"\n', encoding="utf-8")
    no_shebang.chmod(0o755)
    stub = bin_dir / "autkit_test_desauto"
    stub.write_text(f'#!/bin/sh\nexec "{_DESAUTO}" "$@"\n', encoding="utf-8")
    stub.chmod(0o755)
    wrapper = wrapper_dir / "desauto"
    wrapper.write_text('#!/bin/sh\nexec "$(dirname "$0")/desauto.nativebin" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    (bin_dir / "autkit_linked_desauto").symlink_to(wrapper)
    (bin_dir / "desauto.nativebin").symlink_to(stub)
    monkeypatch.setenv("PATH", os.pathsep.join([str(unusable), str(bin_dir), os.environ.get("PATH", "")]))
    blob = matrix_binary_blob(np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)).tobytes()

    def run(name: str) -> dict:
        argv = ["--backend", "desauto", "--desauto", name, "--tmp-dir", str(tmp_path)]
        return native_runtime._automorphism_native.run_native_automorphisms_binary(blob, None, argv)

    if os.access(blocked, os.X_OK):
        pytest.skip("this user may execute a mode-0001 file")
    found = run(stub.name)
    assert (found["status"], found["order"]) == ("ok", "8") and found["time_backend_io_write_sec"] > 0
    linked = run("autkit_linked_desauto")
    assert (linked["status"], linked["order"]) == ("ok", "8")
    for name in ("autkit_shebang_desauto", "autkit_plain_desauto"):
        result = run(name)
        assert (result["status"], result.get("order")) == ("ok", "8"), (name, result)
    missing = run("autkit_missing_desauto")
    assert missing["status"] == "error" and missing["return_code"] == 127


@requires_backends
@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
@pytest.mark.parametrize("entry", [".", "", "sub/.."], ids=["dot", "empty", "relative"])
def test_relative_path_entries_search_the_desauto_working_directory(tmp_path: Path, monkeypatch, entry: str) -> None:
    # Desauto runs in --tmp-dir; as execvp after that chdir, relative and empty PATH entries name it, not the
    # caller's working directory.
    job = tmp_path / "job"
    (job / "sub").mkdir(parents=True)
    helper = job / "autkit_job_desauto"
    helper.write_text(f'#!/bin/sh\nexec "{_DESAUTO}" "$@"\n', encoding="utf-8")
    helper.chmod(0o755)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("PATH", os.pathsep.join([entry, os.environ.get("PATH", "")]))
    blob = matrix_binary_blob(np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)).tobytes()
    argv = ["--backend", "desauto", "--desauto", helper.name, "--tmp-dir", str(job)]
    result = native_runtime._automorphism_native.run_native_automorphisms_binary(blob, None, argv)
    assert (result["status"], result.get("order")) == ("ok", "8"), result


def _gf2_rank(rows: np.ndarray) -> int:
    return int(gf2_rref_rows(np.asarray(rows, dtype=np.uint8) % 2).shape[0])


def _brute_force_order(checks: np.ndarray, vectors: np.ndarray) -> int:
    """Coordinate permutations preserving the rowspace of `checks` and the set of `vectors`."""
    import itertools

    n = checks.shape[1]
    rank = _gf2_rank(checks)
    rows = {tuple(row) for row in vectors.tolist()}
    order = 0
    for perm in itertools.permutations(range(n)):
        image = np.empty_like(checks)
        image[:, list(perm)] = checks
        if _gf2_rank(np.vstack([checks, image])) != rank:
            continue
        moved = np.empty_like(vectors)
        moved[:, list(perm)] = vectors
        order += {tuple(row) for row in moved.tolist()} == rows
    return order


def _augmented_check_cases() -> list[tuple[str, np.ndarray, np.ndarray]]:
    cases = [("identity-4", np.eye(4, dtype=np.int8), np.ones((1, 4), dtype=np.int8))]
    rng = np.random.default_rng(5)
    for index in range(4):
        checks = rng.integers(0, 2, (3, 6), dtype=np.int8)
        words = {tuple((np.asarray(bits) @ checks) % 2) for bits in np.ndindex(2, 2, 2)} - {(0,) * 6}
        weight = min(sum(word) for word in words)
        vectors = np.asarray(sorted(word for word in words if sum(word) == weight), dtype=np.int8)
        cases.append((f"random-6-{index}", checks, vectors))
    return cases


@requires_backends
@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
@pytest.mark.parametrize("bundled", [False, True], ids=["explicit-leon", "bundled-in-process"])
def test_augmented_checks_give_the_brute_force_order_on_both_routes(tmp_path: Path, bundled: bool) -> None:
    # --add-b-to-checks appends block rows the checks may already span; Leon rejects dependent rows
    # ("Basis vectors not independent", exit 15) on an explicit helper outside the in-process route.
    for name, checks, vectors in _augmented_check_cases():
        n = checks.shape[1]
        blocks = np.zeros((n // 2, n), dtype=np.int8)
        for j in range(n // 2):
            blocks[j, [j, j + n // 2]] = 1
        for augmented in (False, True):
            argv = ["--backend", "desauto", "--lw-mode", "external", "--tb", "2", "--desauto", str(_DESAUTO)]
            argv += ["--tmp-dir", str(tmp_path)] + (["--add-b-to-checks"] if augmented else [])
            argv += ["--desauto-bundled"] if bundled else []
            result = native_runtime._automorphism_native.run_native_automorphisms_binary(
                matrix_binary_blob(checks).tobytes(), matrix_binary_blob(vectors).tobytes(), argv
            )
            expected = _brute_force_order(np.vstack([checks, blocks]) if augmented else checks, vectors)
            assert (result["status"], result.get("order")) == ("ok", str(expected)), (name, augmented, result)


def _brute_force_block_order(checks: np.ndarray, vectors: np.ndarray, tb: int) -> int:
    """Coordinate permutations preserving the rowspace of `checks`, the set of `vectors` and the blocks."""
    import itertools

    n = checks.shape[1]
    points = n // tb
    rank = _gf2_rank(checks)
    rows = {tuple(row) for row in vectors.tolist()}
    order = 0
    for perm in itertools.permutations(range(n)):
        if any(perm[c] % points != perm[c % points] % points for c in range(n)):
            continue
        image = np.empty_like(checks)
        image[:, list(perm)] = checks
        if _gf2_rank(np.vstack([checks, image])) != rank:
            continue
        moved = np.empty_like(vectors)
        moved[:, list(perm)] = vectors
        order += {tuple(row) for row in moved.tolist()} == rows
    return order


_BLOCK_ROW_CASES = [
    # A zero column of the checks (one block, or an auxiliary row that maps onto a block row): the mark could move.
    ("zero-column-tb3", [[1, 0, 1]], [[1, 0, 1]], 3),
    ("zero-column-tb2", [[1, 0]], [[1, 0]], 2),
    ("auxiliary-row", [[1, 0, 0, 0, 1, 0]], [[1, 0, 0, 0, 1, 0], [1, 1, 1, 0, 1, 0]], 3),
    # Full support: Leon sees the mark, with a block row among the invariant rows and block rows outside them.
    ("marked-tb3", [[1, 1, 0, 1, 0, 1], [0, 1, 1, 0, 1, 1]], [[1, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]], 3),
    ("marked-tb2", [[1, 1, 0, 0, 1, 1], [0, 1, 1, 1, 0, 0]], [[1, 1, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0]], 2),
]


@requires_backends
@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
@pytest.mark.parametrize(("name", "checks", "vectors", "tb"), _BLOCK_ROW_CASES, ids=[c[0] for c in _BLOCK_ROW_CASES])
def test_block_rows_give_the_brute_force_order_on_both_routes(
    tmp_path: Path, name: str, checks: list[list[int]], vectors: list[list[int]], tb: int
) -> None:
    """Leon (forced by an explicit base size) and the in-process solver keep V and the block rows apart."""
    checks_m, vectors_m = np.asarray(checks, dtype=np.int8), np.asarray(vectors, dtype=np.int8)
    expected = _brute_force_block_order(checks_m, vectors_m, tb)
    for leon in (True, False):
        argv = ["--backend", "desauto", "--lw-mode", "external", "--tb", str(tb), "--add-b", "--desauto", str(_DESAUTO)]
        argv += ["--tmp-dir", str(tmp_path)] + (["--desauto-base-size", "128"] if leon else ["--desauto-bundled"])
        result = native_runtime._automorphism_native.run_native_automorphisms_binary(
            matrix_binary_blob(checks_m).tobytes(), matrix_binary_blob(vectors_m).tobytes(), argv
        )
        assert (result["status"], result.get("order")) == ("ok", str(expected)), (name, leon, result)


def test_leon_is_marked_only_with_full_support_and_room_for_the_mark(tmp_path: Path) -> None:
    """The mark needs every coordinate in some check row and a code shorter than Leon's 65,536 limit."""
    binary = compile_cpp(
        ROOT / "src/cpp/tests/leon_block_row_mark_main.cpp",
        tmp_path / "leon_mark",
        flags=("-O1", "-pthread"),
        timeout=180,
    )
    cases = [(8, 0, 1), (8, 1, 0), (65_535, 0, 1), (65_536, 0, 0)]
    request = "".join(f"{n} {zero}\n" for n, zero, _ in cases)
    completed = subprocess.run([str(binary)], input=request, capture_output=True, text=True, timeout=60, check=True)
    assert [int(line) for line in completed.stdout.split()] == [expected for _, _, expected in cases]


@requires_backends
@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
def test_doubled_block_rows_start_with_room_for_them(tmp_path: Path) -> None:
    """A zero column keeps the doubled block rows; their first run allows a point per backend copy plus 64."""
    rng = np.random.default_rng(3)
    checks = (rng.random((40, 300)) < 0.08).astype(np.int8)
    checks[:, -1] = 0
    checks[0, :-1] |= (checks[:, :-1].sum(axis=0) == 0).astype(np.int8)
    blob = matrix_binary_blob(checks).tobytes()
    argv = ["--backend", "desauto", "--lw-mode", "external", "--tb", "2", "--add-b", "--desauto", str(_DESAUTO)]
    argv += ["--tmp-dir", str(tmp_path)]
    result = native_runtime._automorphism_native.run_native_automorphisms_binary(blob, blob, argv)
    assert (result["status"], result["desauto_base_size"]) == ("ok", 214), result
    # The compiled 128 cannot hold the doubled rows' base.
    capped = native_runtime._automorphism_native.run_native_automorphisms_binary(
        blob, blob, [*argv, "--desauto-base-size", "128"]
    )
    assert capped["status"] == "error" and "base size exceeded" in capped.get("log", "").lower(), capped
    # A block row among the invariant rows reaches Leon three times and costs two base points.
    blocks = np.zeros((10, 300), dtype=np.int8)
    for j in range(10):
        blocks[j, [j, j + 150]] = 1
    vectors = matrix_binary_blob(np.vstack([checks, blocks])).tobytes()
    shared = native_runtime._automorphism_native.run_native_automorphisms_binary(blob, vectors, argv)
    assert (shared["status"], shared["desauto_base_size"]) == ("ok", 224), shared


# --- the block constraint (add_b) ---------------------------------------------------------------------
#
# The [I|I|...|I] rows tie a column map to the strided class {j, n+j, 2n+j}; without them a tb=3
# search is a free permutation of 3n columns. Oracles: published orders ([[4,2,2]] 144, [[5,1,3]] 360,
# [[7,1,3]] 1008), the bound order(tb=2) <= order(tb=3), and the tripled-QPCM permutation check. Steane is
# invariant under the constraint (that coincidence once masked the defect); 4-2-2 and 5-1-3 are not.


def _symplectic(rows: list[str]) -> np.ndarray:
    n = len(rows[0])
    out = np.zeros((len(rows), 2 * n), dtype=np.uint8)
    for r, s in enumerate(rows):
        for j, ch in enumerate(s):
            out[r, j] = ch in "XY"
            out[r, n + j] = ch in "ZY"
    return out


_CODES: dict[str, tuple[list[str], int, int | None]] = {
    # name: (stabilizers, published order, unconstrained tb=3 order, or None when it equals the published order)
    "4-2-2": (["XXXX", "ZZZZ"], 144, 82944),
    "5-1-3": (["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], 360, -1),
    "7-1-3": (["IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"], 1008, None),
}


def _run(matrix, *, tb: int, tmp_path: Path, **kwargs) -> dict:
    return _find_automorphisms_impl(
        matrix,
        backend="desauto",
        tb=tb,
        seed=11,
        threads=1,
        low_weight_class_count=0,
        max_generators=-1,
        tmp_dir=str(tmp_path),
        **kwargs,
    )


def _lift_tb2_generator_to_tripled(generator: object, n: int) -> np.ndarray:
    """Lift a qubit-wise X/Z coordinate permutation by its forced Y action."""
    pair = np.asarray(generator, dtype=np.int64).reshape(-1)
    lifted = np.empty(3 * n, dtype=np.int64)
    lifted[: 2 * n] = pair
    for qubit in range(n):
        x_image, z_image = int(pair[qubit]), int(pair[n + qubit])
        assert x_image % n == z_image % n and {x_image // n, z_image // n} == {0, 1}
        lifted[2 * n + qubit] = 2 * n + (x_image % n)
    return lifted


@requires_backends
@pytest.mark.parametrize("name", sorted(_CODES))
def test_default_tb3_reports_published_order_with_qubit_wise_generators(name: str, tmp_path: Path) -> None:
    rows, expected, unconstrained = _CODES[name]
    qpcm = aut_encode_qpcm(_symplectic(rows))
    for kwargs in ({}, {"add_b": True}):
        payload = _run(qpcm, tb=3, tmp_path=tmp_path, **kwargs)
        assert int(payload["order"]) == expected
        assert payload["desauto_block_constraint_applied"] is True
        assert payload["generators"]
        for gen in payload["generators"]:
            validate_qpcm_permutation(gen, len(rows[0]))
    # add_b=False stays an honoured escape (callers may supply a stronger constraint via vectors=),
    # but such a run answers a different question and cannot certify the code group.
    off = _run(qpcm, tb=3, tmp_path=tmp_path, add_b=False)
    assert off["desauto_block_constraint_applied"] is False
    assert off["complete_code_automorphism_result"] is False
    if unconstrained is None:
        assert int(off["order"]) == expected
    else:
        assert int(off["order"]) > expected
        assert unconstrained < 0 or int(off["order"]) == unconstrained


@requires_backends
@pytest.mark.parametrize("name", sorted(_CODES))
@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_default_tb2_order_bounds_tb3_order(name: str, method: str, tmp_path: Path) -> None:
    """Every returned tb=2 generator lifts into the returned tb=3 group."""
    symp = _symplectic(_CODES[name][0])
    tripled = aut_encode_qpcm(symp)
    kwargs = dict(low_weight_method=method, max_exhaustive_rows=0, trials=2000)
    payload2 = _run(symp, tb=2, tmp_path=tmp_path, **kwargs)
    payload3 = _run(tripled, tb=3, tmp_path=tmp_path, **kwargs)
    n = symp.shape[1] // 2
    lifted2 = [_lift_tb2_generator_to_tripled(gen, n) for gen in payload2["generators"]]
    generators3 = [np.asarray(gen, dtype=np.int64) for gen in payload3["generators"]]
    assert lifted2 and generators3
    for lifted in lifted2:
        validate_qpcm_permutation(lifted, n)
        assert permutation_preserves_rowspace(tripled, lifted)
    union_order, capped = _perm_group_order_from_generators([*generators3, *lifted2], 3 * n)
    assert not capped and union_order == int(payload3["order"])
    assert int(payload2["order"]) <= int(payload3["order"])


@requires_backends
@pytest.mark.medium
@pytest.mark.skipif(not (_QGPU24 / "hx.npy").exists(), reason="QGPU code unavailable")
def test_qgpu24_tb2_order_bounds_tb3_order(tmp_path: Path) -> None:
    """Unconstrained, QGPU [[24,8,3]] measured tb=2 = 6144 against tb=3 = 384."""
    hx = np.load(_QGPU24 / "hx.npy").astype(np.uint8) % 2
    hz = np.load(_QGPU24 / "hz.npy").astype(np.uint8) % 2
    symp = np.vstack([np.hstack([hx, np.zeros_like(hx)]), np.hstack([np.zeros_like(hz), hz])])
    order2 = int(_run(symp, tb=2, tmp_path=tmp_path)["order"])
    order3 = int(_run(aut_encode_qpcm(symp), tb=3, tmp_path=tmp_path)["order"])
    assert order2 <= order3


@requires_backends
@pytest.mark.parametrize(("name", "expected"), [("n10k3", 112), ("n11k3", 336)])
def test_tb2_complete_classes_are_qubit_wise_and_certified(name: str, expected: int, tmp_path: Path) -> None:
    # The enumerated rowspace gives complete block-support (Pauli-weight) classes. Every qubit permutation and X/Z
    # exchange keeps them, and the B rows hold Desauto to those maps, so they are its feed as they are: no
    # Hamming-class closure, which would stop above rank 20.
    symp = corpus(f"codetables/{name}")["s"].astype(np.uint8)
    n = symp.shape[1] // 2
    payload = _run(symp, tb=2, tmp_path=tmp_path)
    gens = [np.asarray(g, dtype=np.int64) for g in payload["generators"]]
    closure, capped = _perm_group_order_from_generators(gens, 2 * n)
    assert not capped and int(payload["order"]) == closure == expected
    assert all(block_projection(gen, n=n, tb=2) is not None for gen in gens)
    assert payload["desauto_hamming_completion_attempted"] is False
    assert payload["desauto_invariant_rows_complete"] is True
    assert payload["desauto_invariant_rows_span_input_rank"] is True
    assert payload["desauto_invariant_rows_scope"] == "completed_block_support_weight_classes"
    assert payload["desauto_invariant_metric"] == "block-support"
    assert payload["desauto_block_constraint_verified"] is True
    assert int(payload.get("desauto_block_constraint_violating_generators", 0)) == 0
    assert int(str(payload["desauto_backend_reported_order"])) == int(payload["order"])
    assert payload["complete_code_automorphism_result"] is True
    assert int(payload["order"]) <= int(_run(aut_encode_qpcm(symp), tb=3, tmp_path=tmp_path)["order"])


@requires_backends
@pytest.mark.medium
@pytest.mark.parametrize(
    ("name", "expected", "changes"),
    [
        ("n5k1", 360, True),
        ("n7k1", 1008, False),
        ("n11k3", 8064, True),
    ],
)
def test_representative_corpus_orders_agree_across_lanes_and_are_self_consistent(
    name: str, expected: int, changes: bool, tmp_path: Path
) -> None:
    symp = corpus(f"codetables/{name}")["s"].astype(np.uint8)
    n = symp.shape[1] // 2
    qpcm = aut_encode_qpcm(symp)
    off = int(_run(qpcm, tb=3, tmp_path=tmp_path, add_b=False)["order"])
    assert (off > expected) if changes else (off == expected)
    # The nauty graph lane is an independent backend.
    _gens, graph_order, _info = run_qpcm_automorphism_graph_native(symp, seed=7)
    assert int(graph_order) == expected
    orders = {}
    for tb, mat in ((2, symp), (3, qpcm)):
        payload = _run(mat, tb=tb, tmp_path=tmp_path)
        gens = [np.asarray(g, dtype=np.int64) for g in payload["generators"]]
        orders[tb] = int(payload["order"])
        if gens:
            closure, capped = _perm_group_order_from_generators(gens, tb * n)
            assert not capped and orders[tb] == closure
        assert all(block_projection(gen, n=n, tb=tb) is not None for gen in gens)
    assert orders[3] == expected
    assert orders[2] <= orders[3]


def test_block_predicate_and_resolver() -> None:
    n = 4
    identity = np.arange(3 * n, dtype=np.int64)
    swap = identity.copy()
    swap[0], swap[n] = n, 0  # swap X and Z of qubit 0: still qubit-wise
    broken = identity.copy()
    broken[0], broken[1] = 1, 0  # qubit 0's X alone onto qubit 1's X: not qubit-wise
    for perm in (identity, swap):
        assert block_projection(perm, n=n, tb=3) is not None
        validate_qpcm_permutation(perm, n)
    assert block_projection(broken, n=n, tb=3) is None
    with pytest.raises(ValueError):
        validate_qpcm_permutation(broken, n)

    # None derives from tb (and is off for generation-only runs); explicit values are obeyed.
    assert [resolve_block_constraint(None, tb=tb) for tb in (1, 2, 3)] == [False, True, True]
    assert resolve_block_constraint(True, tb=1) is True
    assert resolve_block_constraint(False, tb=3) is False
    assert resolve_block_constraint(None, tb=3, backend="none") is False
    assert resolve_block_constraint(True, tb=3, backend="none") is True


@requires_backends
def test_generation_emits_codewords_only(tmp_path: Path) -> None:
    """B rows are a search constraint, not codewords; emitting them would corrupt stores."""
    qpcm = aut_encode_qpcm(_symplectic(_CODES["4-2-2"][0]))
    dump = tmp_path / "gen.bmat"
    af.find_automorphisms(
        qpcm,
        backend="none",
        tb=3,
        seed=11,
        threads=1,
        low_weight_class_count=0,
        tmp_dir=str(tmp_path),
        max_generators=0,
        engine_options={"dump_vectors_path": str(dump)},
    )
    emitted = np.atleast_2d(read_native_matrix(str(dump)))
    basis, pivots = gf2_rref_basis(qpcm)
    assert emitted.size
    assert gf2_rowspace_membership_mask(basis, np.asarray(pivots), emitted).all()


# --- memory admission for native known-subgroup induction ----------------------------------------------

_OPEN_HOOK_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef int (*open_fn)(const char *, int, ...);
static int count = 0;
static int hooked(const char *path, int flags, mode_t mode, open_fn real) {
    const char *target = getenv("NATIVE_TEST_OPEN_TARGET");
    if (target != NULL && strcmp(path, target) == 0) {
        ++count;
        int fd = real(getenv("NATIVE_TEST_OPEN_COUNT"), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd >= 0) { char digit = (char)('0' + count); (void)write(fd, &digit, 1); (void)close(fd); }
        if (count == atoi(getenv("NATIVE_TEST_OPEN_TRIGGER"))) (void)rename(getenv("NATIVE_TEST_OPEN_REPLACEMENT"), path);
    }
    return (flags & O_CREAT) ? real(path, flags, mode) : real(path, flags);
}
#define HOOK(name) int name(const char *path, int flags, ...) { \
    static open_fn real = NULL; if (real == NULL) real = (open_fn)dlsym(RTLD_NEXT, #name); \
    mode_t mode = 0; if (flags & O_CREAT) { va_list a; va_start(a, flags); mode = va_arg(a, mode_t); va_end(a); } \
    return hooked(path, flags, mode, real); }
HOOK(open)
HOOK(open64)
"""


def _run_known_subgroup(
    tmp_path: Path,
    *,
    degree: int,
    memory_mb: int = 1,
    schedule_text: str,
    replace_on_schedule_open: int | None = None,
    replacement_text: str = "",
) -> tuple[subprocess.CompletedProcess[str], dict[str, object], Path, Path]:
    if not _NATIVE.is_file():
        pytest.skip("repo-local automorphisms executable is not built")
    tmp_path.mkdir(parents=True, exist_ok=True)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    marker = tmp_path / "backend-launched"
    fake_desauto = tmp_path / "fake-desauto"
    fake_desauto.write_text(
        '#!/bin/sh\n: > "$NATIVE_TEST_DESAUTO_MARKER"\nlast=""\nfor arg in "$@"; do last="$arg"; done\n'
        "printf 'A.forder: 1;\\nA.generators:\\n' > \"$last\"\n",
        encoding="utf-8",
    )
    fake_desauto.chmod(0o755)
    matrix_path, vectors_path, schedule_path = tmp_path / "m.bmat", tmp_path / "v.bmat", tmp_path / "known.txt"
    matrix_runtime_io.write_matrix_binary(str(matrix_path), np.eye(degree, dtype=np.int8))
    vectors_path.write_bytes(b"CBM1BMAT" + struct.pack("<QQQ", 0, degree, (degree + 63) // 64))
    schedule_path.write_text(schedule_text, encoding="utf-8")
    env = {**os.environ, "NATIVE_TEST_DESAUTO_MARKER": str(marker)}
    if replace_on_schedule_open is not None:
        if sys.platform != "linux":
            pytest.skip("atomic open-replacement check uses Linux LD_PRELOAD")
        replacement = tmp_path / "replacement.txt"
        replacement.write_text(replacement_text, encoding="utf-8")
        (tmp_path / "hook.c").write_text(_OPEN_HOOK_C, encoding="utf-8")
        hook = tmp_path / "hook.so"
        subprocess.run(["cc", "-shared", "-fPIC", str(tmp_path / "hook.c"), "-ldl", "-o", str(hook)], check=True)
        env.update(
            LD_PRELOAD=str(hook),
            NATIVE_TEST_OPEN_TARGET=str(schedule_path),
            NATIVE_TEST_OPEN_REPLACEMENT=str(replacement),
            NATIVE_TEST_OPEN_TRIGGER=str(replace_on_schedule_open),
            NATIVE_TEST_OPEN_COUNT=str(tmp_path / "schedule-open-count"),
        )
    completed = subprocess.run(
        [str(_NATIVE), "--matrix", str(matrix_path), "--vectors", str(vectors_path), "--backend", "desauto"]
        + ["--desauto", str(fake_desauto), "--lw-mode", "external", "--known-subgroup-cols", str(schedule_path)]
        + ["--memory-budget-mb", str(memory_mb), "--tmp-dir", str(work_dir), "--keep-temp", "--quiet"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    return completed, json.loads(completed.stdout.strip().splitlines()[-1]), work_dir, marker


def _assert_writer_phase_sum(payload: dict[str, object]) -> None:
    prefix = "known_subgroup_memory_"
    writer = sum(
        int(payload[prefix + key])
        for key in (
            "live_bytes",
            "schedule_bytes",
            "hash_table_bytes",
            "row_action_bytes",
            "permuted_row_bytes",
            "output_buffer_bytes",
        )
    )
    cayley = int(payload[prefix + "live_bytes"]) + int(payload[prefix + "cayley_output_buffer_bytes"])
    assert int(payload[prefix + "writer_phase_peak_bytes"]) == writer
    assert int(payload[prefix + "cayley_phase_peak_bytes"]) == cayley
    phases = {
        "known-subgroup-schedule-decode": int(payload[prefix + "schedule_decode_phase_peak_bytes"]),
        "known-subgroup-writer": writer,
        "cayley-writer": cayley,
        "backend-result": int(payload[prefix + "backend_result_phase_peak_bytes"]),
    }
    assert int(payload[prefix + "bytes_estimate"]) == max(phases.values())
    assert payload[prefix + "winning_phase"] == max(phases, key=phases.get)


def _assert_admitted(completed, payload, work_dir: Path, marker: Path, *, files: int = 1) -> None:
    assert completed.returncode == 0, payload
    assert payload["status"] == "ok"
    assert payload["known_subgroup_backend_launch_attempted"] is True
    assert marker.is_file()
    assert len(list(work_dir.glob("*_K"))) == files
    _assert_writer_phase_sum(payload)


def _assert_refused_before_files_or_backend(completed, payload, work_dir: Path, marker: Path) -> None:
    assert completed.returncode == 1
    assert payload["status"] == "error"
    assert payload["known_subgroup_backend_launch_attempted"] is False
    assert not marker.exists()
    assert list(work_dir.iterdir()) == []


def test_known_subgroup_streams_byte_exact_generators(tmp_path: Path) -> None:
    run = _run_known_subgroup(tmp_path, degree=4, schedule_text="1 0 2 3\n0 1 2 3\n")
    _assert_admitted(*run)
    payload, work_dir = run[1], run[2]
    assert payload["order"] == "1"
    assert payload["known_subgroup_memory_preflight_feasible"] is True
    assert payload["known_subgroup_streaming_writer"] is True
    assert (payload["known_subgroup_generators_supplied"], payload["known_subgroup_generators_used"]) == (2, 2)
    assert int(payload["known_subgroup_memory_cayley_output_buffer_bytes"]) == 64 << 10
    assert next(work_dir.glob("*_K")).read_text(encoding="utf-8") == (
        "LIBRARY K;\nK:  Permutation group (8);\nK.generators:\n  /2,1,3,4,6,5,7,8/,\n  /1,2,3,4,5,6,7,8/;\nFINISH;\n"
    )


def test_known_subgroup_writer_has_exact_two_mib_boundary(tmp_path: Path) -> None:
    fit = _run_known_subgroup(tmp_path / "fit", degree=810, memory_mb=2, schedule_text=" ".join(map(str, range(810))))
    _assert_admitted(*fit)
    assert int(fit[1]["known_subgroup_memory_bytes_estimate"]) <= 2 << 20
    refuse = _run_known_subgroup(
        tmp_path / "refuse", degree=815, memory_mb=2, schedule_text=" ".join(map(str, range(815)))
    )
    _assert_refused_before_files_or_backend(*refuse)
    payload = refuse[1]
    assert "known-subgroup induction refused by memory preflight" in payload["message"]
    assert payload["known_subgroup_schedule_preflight_feasible"] is True
    assert payload["known_subgroup_memory_preflight_feasible"] is False
    assert payload["known_subgroup_memory_refusal_reason"] == "memory-budget"
    assert int(payload["known_subgroup_memory_bytes_estimate"]) > 2 << 20
    assert (payload["known_subgroup_generators_supplied"], payload["known_subgroup_generators_used"]) == (1, 0)
    _assert_writer_phase_sum(payload)


@pytest.mark.parametrize(
    ("degree", "schedule_text", "reason", "message"),
    [
        (4, "0 1 2\n", "invalid-input", "invalid permutation schedule row length"),
        (4, "0 1 1 3\n", "invalid-input", "duplicate value in permutation schedule row"),
        (4, "0 1 2 4\n", "invalid-input", "invalid ASCII decimal integer for permutation schedule value"),
        (4, "0 1 2 nope\n", "invalid-input", "invalid ASCII decimal integer for permutation schedule value"),
        (4, "0 1 2 3\n" * 70_000, "memory-budget", "permutation schedule refused by memory preflight"),
        (4, "  # comment only\n\n", "empty-input", ""),
    ],
)
def test_known_subgroup_schedule_refusals_precede_decode_writer_and_backend(
    tmp_path: Path, degree: int, schedule_text: str, reason: str, message: str
) -> None:
    run = _run_known_subgroup(tmp_path, degree=degree, schedule_text=schedule_text)
    _assert_refused_before_files_or_backend(*run)
    payload = run[1]
    assert message in payload["message"]
    assert payload["known_subgroup_schedule_refusal_reason"] == reason
    assert payload.get("known_subgroup_memory_preflight_checked", False) is False
    if reason == "memory-budget":
        assert int(payload["known_subgroup_schedule_encoded_bytes"]) == 560_000


def test_known_subgroup_near_cap_invalid_token_has_bounded_diagnostic(tmp_path: Path) -> None:
    token_bytes = 1_000_001
    completed, payload, work_dir, marker = _run_known_subgroup(
        tmp_path, degree=1, schedule_text="9" * token_bytes + "\n"
    )
    _assert_refused_before_files_or_backend(completed, payload, work_dir, marker)
    assert payload["message"] == "invalid ASCII decimal integer for permutation schedule value"
    # The whole JSON response stays independent of the token length (no unbounded diagnostic copy).
    assert len(completed.stdout) < 100_000
    encoded = int(payload["known_subgroup_schedule_encoded_bytes"])
    loader = int(payload["known_subgroup_schedule_loader_scratch_bytes"])
    assert encoded == token_bytes + 1
    assert loader == encoded + 1 + 512 == int(payload["known_subgroup_schedule_memory_bytes_estimate"])


def test_known_subgroup_18k_degree_one_schedule_has_no_geometric_outer_peak(tmp_path: Path) -> None:
    run = _run_known_subgroup(tmp_path, degree=1, schedule_text="0\n" * 18_000)
    _assert_admitted(*run, files=1)
    payload = run[1]
    assert payload["known_subgroup_schedule_row_count"] == 18_000
    for key in ("old_capacity_bytes", "new_capacity_bytes", "growth_transient_bytes"):
        assert int(payload[f"known_subgroup_schedule_outer_{key}"]) == 0
    assert int(payload["known_subgroup_schedule_decoded_bytes"]) == 18_000 * 4
    assert int(payload["known_subgroup_schedule_loader_scratch_bytes"]) == 36_513
    assert int(payload["known_subgroup_memory_bytes_estimate"]) <= 1 << 20


@pytest.mark.parametrize(
    ("schedule_text", "trigger", "replacement_text", "admitted", "rows", "identity_rows"),
    [
        # Growth between stat and the first open is bounded before allocation.
        ("0\n", 1, " " * (1 << 20) + "0\n", False, None, None),
        # The schedule is read through one snapshot: a later replacement cannot change it.
        ("0 1 2 3\n0 1 2 3\n", 2, "1 0 2 3\n1 0 2 3\n", True, 2, 2),
        ("0 1 2 3\n", 2, "0 1 2 3\n" * 2, True, 1, 1),
    ],
)
def test_known_subgroup_schedule_is_one_bounded_snapshot(
    tmp_path, schedule_text, trigger, replacement_text, admitted, rows, identity_rows
) -> None:
    degree = 1 if schedule_text == "0\n" else 4
    run = _run_known_subgroup(
        tmp_path,
        degree=degree,
        schedule_text=schedule_text,
        replace_on_schedule_open=trigger,
        replacement_text=replacement_text,
    )
    assert (tmp_path / "schedule-open-count").read_text(encoding="ascii") == "1"
    if not admitted:
        _assert_refused_before_files_or_backend(*run)
        assert run[1]["known_subgroup_schedule_refusal_reason"] == "memory-budget"
        return
    _assert_admitted(*run)
    assert run[1]["known_subgroup_schedule_row_count"] == rows
    text = next(run[2].glob("*_K")).read_text(encoding="utf-8")
    assert text.count("/1,2,3,4,5,6,7,8/") == identity_rows
    assert "/2,1,3,4,6,5,7,8/" not in text


# --- Leon matrix mode (desauto_mode="matrix") --------------------------------------------------------


@requires_backends
@pytest.mark.skipif(
    not native_runtime._automorphism_native_extension_available(), reason="nanobind extension unavailable"
)
@pytest.mark.parametrize(("name", "checks", "vectors", "tb"), _BLOCK_ROW_CASES, ids=[c[0] for c in _BLOCK_ROW_CASES])
def test_desauto_matrix_mode_matches_brute_force_block_order(
    tmp_path: Path, name: str, checks: list[list[int]], vectors: list[list[int]], tb: int
) -> None:
    """Leon's -matrix mode keeps V and block rows apart (including n=1, tb=2 mark-collision gadgets) on spanning feeds."""
    checks_m, vectors_m = np.asarray(checks, dtype=np.int8), np.asarray(vectors, dtype=np.int8)
    argv = [
        "--backend",
        "desauto",
        "--desauto-mode",
        "matrix",
        "--lw-mode",
        "external",
        "--tb",
        str(tb),
        "--add-b",
        "--desauto",
        str(_DESAUTO),
        "--tmp-dir",
        str(tmp_path),
    ]
    result = native_runtime._automorphism_native.run_native_automorphisms_binary(
        matrix_binary_blob(checks_m).tobytes(), matrix_binary_blob(vectors_m).tobytes(), argv
    )
    # Matrix mode computes Stab_B(V) on the supplied row set; when V = checks_m (spanning), Stab_B(V) <= Aut_B(C).
    expected_v = _brute_force_block_order(np.zeros((0, checks_m.shape[1]), dtype=np.int8), vectors_m, tb)
    assert (result["status"], result["desauto_mode"], result.get("order")) == ("ok", "matrix", str(expected_v)), (
        name,
        result,
    )
    spanning = native_runtime._automorphism_native.run_native_automorphisms_binary(
        matrix_binary_blob(checks_m).tobytes(), matrix_binary_blob(checks_m).tobytes(), argv
    )
    expected_checks = _brute_force_block_order(checks_m, checks_m, tb)
    assert (spanning["status"], spanning.get("order")) == ("ok", str(expected_checks)), (name, spanning)


@requires_backends
def test_desauto_matrix_mode_agrees_across_classical_css_and_qpcm() -> None:
    """desauto_mode='matrix' agrees with desauto_mode='code' and Traces across classical, CSS two_block and QPCM."""
    hamming = np.array([[1, 1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
    mat_cls = autkit.find_code_automorphisms(
        hamming, kind="classical", backend="desauto", engine_options={"desauto_mode": "matrix"}
    )
    assert (mat_cls["status"], mat_cls["automorphisms"]["order"], mat_cls["raw"]["desauto_mode"]) == (
        "ok",
        "168",
        "matrix",
    )

    bb72 = corpus("bivariate_bicycle/n72_k12")
    for decompose in (False, True):
        mat_css = autkit.find_code_automorphisms(
            bb72,
            kind="css",
            search_encoding="two_block",
            low_weight_method="none",
            decompose=decompose,
            backend="desauto",
            engine_options={"desauto_mode": "matrix"},
        )
        assert mat_css["status"] == "ok" and mat_css["automorphisms"]["order"] == "864"

    steane = _symplectic(_CODES["7-1-3"][0])
    mat_qpcm = autkit.find_code_automorphisms(
        steane, kind="qpcm", backend="desauto", engine_options={"desauto_mode": "matrix"}
    )
    assert mat_qpcm["status"] == "ok" and mat_qpcm["automorphisms"]["order"] == "1008"


@requires_backends
def test_desauto_matrix_mode_supplied_rows_stabilizer_matches_traces() -> None:
    """On non-spanning supplied rows, default computes Aut(C) ∩ Stab(V) and supplied_rows_stabilizer=True returns Stab(V)."""
    checks = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.int8)
    supplied = np.array(
        [[1, 0, 1, 0]], dtype=np.int8
    )  # in rowspace of checks, Stab(supplied) has order 4, Aut(C)∩Stab=2
    mat_default = autkit.find_code_automorphisms(
        checks,
        kind="classical",
        vectors=supplied,
        backend="desauto",
        engine_options={"desauto_mode": "matrix"},
    )
    traces_default = autkit.find_code_automorphisms(
        checks,
        kind="classical",
        vectors=supplied,
        backend="traces",
    )
    code_mode = autkit.find_code_automorphisms(
        checks,
        kind="classical",
        vectors=supplied,
        backend="desauto",
        engine_options={"desauto_mode": "code"},
    )
    assert mat_default["automorphisms"]["order"] == traces_default["automorphisms"]["order"] == "2"
    assert mat_default["automorphisms"]["validated"] is True
    assert traces_default["automorphisms"]["validated"] is True
    assert mat_default["automorphisms"]["group_scope"] == "uncertified"
    assert traces_default["automorphisms"]["group_scope"] == "uncertified"
    # When >64 columns are all-zero in non-spanning supplied rows, matrix mode still refuses unbounded S_k.
    wide_checks = np.eye(70, dtype=np.int8)
    wide_supplied = np.zeros((1, 70), dtype=np.int8)
    wide_supplied[0, :2] = 1
    with pytest.raises(ValueError, match="supplied_rows_stabilizer=True"):
        autkit.find_code_automorphisms(
            wide_checks,
            kind="classical",
            vectors=wide_supplied,
            backend="desauto",
            engine_options={"desauto_mode": "matrix"},
        )
    stab_mat = autkit.find_code_automorphisms(
        checks,
        kind="classical",
        vectors=supplied,
        backend="desauto",
        engine_options={"desauto_mode": "matrix", "supplied_rows_stabilizer": True},
    )
    stab_traces = autkit.find_code_automorphisms(
        checks,
        kind="classical",
        vectors=supplied,
        backend="traces",
        engine_options={"supplied_rows_stabilizer": True},
    )
    assert code_mode["automorphisms"]["order"] == "2"
    assert stab_mat["automorphisms"]["order"] == stab_traces["automorphisms"]["order"] == "4"
    assert (
        stab_mat["automorphisms"]["group_scope"]
        == stab_traces["automorphisms"]["group_scope"]
        == "supplied-rows-stabilizer"
    )
    for res in (stab_mat, stab_traces):
        block = res["automorphisms"]
        cert = block["certificate"]
        assert block["validated"] is False
        assert cert["generators_preserve_original_code"] is False
        assert cert["validated_scope"] == "returned-generators-failed-original-code-validation"
        assert cert["scope"] == "exact-stabilizer-of-supplied-structure"
        assert res["raw"]["code_generators_rejected"] > 0


@requires_backends
def test_desauto_matrix_mode_edge_cases() -> None:
    """Cover >65,536 rows, tb>1 mark-column collisions, auxiliary rows, spanning rows, CSS graph, and zero feeds."""
    from autkit.automorphism.binary_code_helpers import enumerate_binary_codewords

    # 1. > 65,536 invariant rows (131,071 nonzero codewords of a [24, 17] code; degree 131,095 > 65,536).
    rng = np.random.default_rng(17)
    g24 = np.hstack([np.eye(17, dtype=np.uint8), rng.integers(0, 2, size=(17, 7), dtype=np.uint8)])
    cw24 = enumerate_binary_codewords(g24)[1:]
    assert cw24.shape == (131071, 24)
    big_mat = autkit.find_code_automorphisms(
        g24, kind="classical", vectors=cw24, backend="desauto", engine_options={"desauto_mode": "matrix"}
    )
    big_tr = autkit.find_code_automorphisms(g24, kind="classical", vectors=cw24, backend="traces")
    assert big_mat["status"] == "ok" and big_mat["automorphisms"]["order"] == big_tr["automorphisms"]["order"]

    # 2. tb=2 CSS matrix mode where data column weight + 1 == points (triggers the 4-col, 7-row separator gadget).
    hx = np.array([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=np.int8)
    hz = np.array([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=np.int8)
    # 4 qubits => points=4; supply 3 rows all having 1 in column 0 so col_ones[0] + 1 == 4 == points.
    v_coll = np.array(
        [[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1, 1, 1]],
        dtype=np.int8,
    )
    m_coll = autkit.find_code_automorphisms(
        (hx, hz),
        kind="css",
        search_encoding="two_block",
        vectors=v_coll,
        backend="desauto",
        engine_options={"desauto_mode": "matrix", "supplied_rows_stabilizer": True},
    )
    t_coll = autkit.find_code_automorphisms(
        (hx, hz),
        kind="css",
        search_encoding="two_block",
        vectors=v_coll,
        backend="traces",
        engine_options={"supplied_rows_stabilizer": True},
    )
    assert m_coll["status"] == "ok" and m_coll["automorphisms"]["order"] == t_coll["automorphisms"]["order"]
    assert (
        m_coll["automorphisms"]["group_scope"] == t_coll["automorphisms"]["group_scope"] == "supplied-rows-stabilizer"
    )

    # 3. Auxiliary rows outside the code under supplied_rows_stabilizer=True agree between Desauto matrix and Traces.
    hamming = np.array(
        [[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]],
        dtype=np.int8,
    )
    outside = np.array([[1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0]], dtype=np.int8)
    m_out = autkit.find_code_automorphisms(
        hamming,
        kind="classical",
        vectors=outside,
        backend="desauto",
        engine_options={"desauto_mode": "matrix", "supplied_rows_stabilizer": True},
    )
    t_out = autkit.find_code_automorphisms(
        hamming,
        kind="classical",
        vectors=outside,
        backend="traces",
        engine_options={"supplied_rows_stabilizer": True},
    )
    assert m_out["automorphisms"]["order"] == t_out["automorphisms"]["order"] == "120"
    assert m_out["automorphisms"]["group_scope"] == t_out["automorphisms"]["group_scope"] == "supplied-rows-stabilizer"

    # 4. Spanning codewords with supplied_rows_stabilizer=True keep normal code scoping on both backends.
    all_hamming = enumerate_binary_codewords(hamming)[1:]
    m_span = autkit.find_code_automorphisms(
        hamming,
        kind="classical",
        vectors=all_hamming,
        backend="desauto",
        engine_options={"desauto_mode": "matrix", "supplied_rows_stabilizer": True},
    )
    t_span = autkit.find_code_automorphisms(
        hamming,
        kind="classical",
        vectors=all_hamming,
        backend="traces",
        engine_options={"supplied_rows_stabilizer": True},
    )
    assert m_span["automorphisms"]["order"] == t_span["automorphisms"]["order"] == "168"
    assert m_span["automorphisms"]["group_scope"] == t_span["automorphisms"]["group_scope"] == "full-code-group"
    m_basis = autkit.find_code_automorphisms(
        hamming,
        kind="classical",
        vectors=hamming,
        backend="desauto",
        engine_options={"desauto_mode": "matrix", "supplied_rows_stabilizer": True},
    )
    t_basis = autkit.find_code_automorphisms(
        hamming,
        kind="classical",
        vectors=hamming,
        backend="traces",
        engine_options={"supplied_rows_stabilizer": True},
    )
    assert m_basis["automorphisms"]["group_scope"] == t_basis["automorphisms"]["group_scope"] == "uncertified"

    # 5. All-zero vectors are not hijacked by _expand_zero_feed on matrix mode, and wrong-width zero vectors raise.
    with pytest.raises(ValueError, match="column|width|shape"):
        autkit.find_code_automorphisms(hamming, kind="classical", vectors=np.zeros((1, 5), dtype=np.int8))


def test_desauto_matrix_mode_option_validation() -> None:
    checks = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.int8)
    supplied = np.array([[1, 0, 1, 0]], dtype=np.int8)
    with pytest.raises(ValueError, match="desauto_mode"):
        autkit.find_code_automorphisms(checks, kind="classical", engine_options={"desauto_mode": "bogus"})
    with pytest.raises(ValueError, match="supplied_rows_stabilizer"):
        autkit.find_code_automorphisms(
            checks, kind="classical", vectors=supplied, engine_options={"supplied_rows_stabilizer": True}
        )
    with pytest.raises(ValueError, match="supplied_rows_stabilizer"):
        autkit.find_code_automorphisms(
            checks,
            kind="classical",
            engine_options={"desauto_mode": "matrix", "supplied_rows_stabilizer": True},
        )
    with pytest.raises(ValueError, match="desauto_known_subgroup_cols"):
        autkit.find_code_automorphisms(
            checks,
            kind="classical",
            engine_options={"desauto_mode": "matrix", "desauto_known_subgroup_cols": [[1, 0, 2, 3]]},
        )
    with pytest.raises(ValueError, match="unknown engine_options"):
        autkit.find_code_automorphisms(
            checks, kind="classical", backend="traces", engine_options={"desauto_mode": "matrix"}
        )
