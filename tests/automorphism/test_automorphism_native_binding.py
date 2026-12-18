"""Automorphism engine: the in-process engine against the killable helper, the ``autkit automorphisms``
CLI, gate-report order/circuit consistency and block-support weight reporting."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import CODE_422, REPO_CODES, corpus
from _native_harness import compile_cpp, run_native
from _test_paths import ROOT

import autkit
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import native_runtime, search_pipeline
from autkit.bindings import _runtime as binding_runtime
from autkit.console import automorphisms as cli
from autkit.runtime import deadline
from autkit.runtime.matrix_runtime_io import write_native_matrix

_NATIVE_BIN = Path(binding_runtime.resolve_cmd_path("automorphisms"))
_HAMMING_H = np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1, 1]], dtype=np.int8)


def _native_extension_available() -> bool:
    return native_runtime._automorphism_native_extension_available() is not False or (
        getattr(af, "_automorphism_native", None) is not None
    )


requires_extension = pytest.mark.skipif(not _native_extension_available(), reason="native module not built")


# --- the in-process engine and the killable helper -------------------------------------------------


@requires_extension
def test_exact_stage_helper_matches_the_in_process_engine(tmp_path: Path, monkeypatch) -> None:
    """Under a call deadline above the in-process width the exact stage runs as the helper, with the same result."""
    if not _NATIVE_BIN.exists():
        pytest.skip("automorphisms helper not built")
    G = corpus("codetables/n4k2")["s"].astype(np.int8)
    _desauto_path, note = native_runtime.resolve_working_desauto_path(tmp_dir=str(tmp_path))
    if "smoke=ok" not in str(note):
        pytest.skip(f"desauto unavailable ({note})")
    common = dict(
        tmp_dir=str(tmp_path),
        vectors=G,
        backend="desauto",
        tb=2,
        add_b=True,
        low_weight_method="external",
        threads=2,
        max_generators=0,
        seed=7,
        profile=True,
    )
    runs = {"in-process": search_pipeline._find_automorphisms_impl(G, **common)}
    monkeypatch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", 0)
    with deadline.call_deadline(60.0):
        runs["helper"] = search_pipeline._find_automorphisms_impl(G, **common)
        runs["helper-budget"] = search_pipeline._find_automorphisms_impl(
            G, **{**common, "memory_budget_mb": 1, "profile": False}
        )
    assert (runs["in-process"]["binding_transport"], runs["in-process"]["binding_io"]) == ("nanobind", "direct_bmat")
    assert runs["helper"]["binding_transport"] == "subprocess"
    for name, payload in runs.items():
        for key in ("order", "generator_count", "method", "rows_v"):
            assert payload.get(key) == runs["in-process"].get(key), (name, key)


def test_automorphisms_desauto_parser_handles_large_generator_lines(tmp_path: Path) -> None:
    if not _NATIVE_BIN.exists():
        pytest.skip("automorphisms helper not built")
    H = np.array([[1, 0, 1, 0]], dtype=np.int8)
    write_native_matrix(str(tmp_path / "H.bmat"), H)
    write_native_matrix(str(tmp_path / "V.bmat"), H)
    generator = ",".join(str(i) for i in range(1, 6001))
    stub = tmp_path / "desauto_stub.py"
    stub.write_text(
        "#!/usr/bin/env python3\nimport sys\n"
        "with open(sys.argv[-1], 'w', encoding='utf-8') as out:\n"
        "    out.write('LIBRARY A;\\nA:  Permutation group (6000);\\nA.forder:  1;\\nA.strong generators:  [\\n')\n"
        f"    out.write('  /' + {generator!r} + '/];\\nFINISH;\\n')\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    proc = subprocess.run(
        [str(_NATIVE_BIN), "--matrix", str(tmp_path / "H.bmat"), "--vectors", str(tmp_path / "V.bmat")]
        + ["--backend", "desauto", "--desauto", str(stub), "--tmp-dir", str(tmp_path)]
        + ["--lw-mode", "external", "--max-json-generators", "0", "--quiet"],
        check=False,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    for fragment in ('"status":"ok"', '"order":"1"', '"generator_count":1'):
        assert fragment in proc.stdout


# --- tb=3 block-support headline metric; tripled Hamming is a separate diagnostic -------------------


@requires_extension
def test_automorphisms_add_b_reports_tripled_constraints_in_the_search_metric(tmp_path: Path) -> None:
    G = np.zeros((1, 9), dtype=np.int8)
    G[0, [0, 6]] = 1
    payload = search_pipeline._find_automorphisms_impl(
        G,
        vectors=np.zeros((0, 9), dtype=np.int8),
        backend="none",
        tmp_dir=str(tmp_path),
        tb=3,
        add_b=True,
        low_weight_method="external",
        max_generators=0,
    )
    assert payload["rows_v"] == payload["low_weight_output_rows"] == 3
    assert payload["weight_count_metric"] == payload["tb_weight_count_metric"] == "block-support"
    assert payload["weight_counts"] == payload["tb_weight_counts"] == {"1": 3}
    assert payload["hamming_weight_counts"] == payload["low_weight_output_weight_counts"] == {"3": 3}


@requires_extension
def test_random_ge_tripled_payload_retains_support_with_hamming_diagnostics(tmp_path: Path) -> None:
    # Valid tripled rows have Hamming weight exactly twice their Pauli support; class retention
    # follows the block-support metric used to select the rows.
    G = np.array([[1, 0, 0, 0, 1, 0], [1, 1, 0, 0, 1, 1]], dtype=np.int8)
    payload, rows = af.find_low_weight_codewords(
        G,
        tmp_dir=str(tmp_path),
        max_exhaustive_rows=0,
        max_vectors=0,
        trials=1,
        stab_trials=1,
        stab_target=1,
        threads=1,
        tb=3,
        low_weight_method="random-ge",
        low_weight_class_count=1,
    )
    assert payload["headline_weight_metric"] == payload["weight_count_metric"] == "block-support"
    assert payload["weight_counts"] == payload["tb_weight_counts"] == {"1": 2}
    assert payload["hamming_weight_counts"] == {"2": 2}
    assert payload["retained_weight_classes"] == [1]
    assert set(np.sum(rows, axis=1, dtype=np.int64).tolist()) == {2}


# --- the facade-backed ``autkit automorphisms`` CLI ------------------------------------------------


def _cli(argv: list[str], capsys) -> dict:
    assert cli.main(argv) == 0
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_cli_classical_search_no_search_and_backends(tmp_path: Path, capsys) -> None:
    matrix_path = tmp_path / "hamming.npy"
    np.save(matrix_path, _HAMMING_H)
    full = _cli(["--code", str(matrix_path), "--kind", "classical", "--threads", "1"], capsys)
    assert (full["automorphisms"]["order"], full["automorphisms"]["group_scope"]) == ("168", "full-code-group")
    rows_only = _cli(
        ["--code", str(matrix_path), "--kind", "classical", "--low-weight-method", "none", "--threads", "1"], capsys
    )
    assert (rows_only["automorphisms"]["order"], rows_only["automorphisms"]["group_scope"]) == ("6", "uncertified")
    for backend in ("desauto", "traces"):
        result = _cli(
            ["--code", str(matrix_path), "--kind", "classical", "--backend", backend, "--threads", "1"], capsys
        )
        assert (result["engine"]["name"], result["automorphisms"]["order"]) == (backend, "168")


def test_cli_quantum_vectors_imply_no_search_and_conflicting_inputs_are_refused(tmp_path: Path, capsys) -> None:
    vectors_path = tmp_path / "rows.npy"
    np.save(vectors_path, np.array([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8))
    check_path = tmp_path / "check.npy"
    np.save(check_path, CODE_422["hx"])
    result = _cli(
        ["--hx", str(check_path), "--hz", str(check_path), "--vectors", str(vectors_path), "--threads", "1"], capsys
    )
    assert (result["automorphisms"]["order"], result["raw"]["low_weight_method"]) == ("48", "none")
    with pytest.raises(SystemExit):
        cli.main(["--code", str(_QGPU24), "--hx", "x.npy", "--hz", "z.npy"])
    capsys.readouterr()


# --- gate export: every reported generator is an emitted circuit pair --------------------------------

_QGPU24 = REPO_CODES / "qgpu" / "n24_k8_d3"


@pytest.mark.medium
@pytest.mark.skipif(
    not (binding_runtime.has_executable(binding_runtime.DESAUTO_WRAPPER_PATH) and (_QGPU24 / "hx.npy").exists()),
    reason="native backend or QGPU code unavailable",
)
def test_reported_order_and_generators_match_emitted_circuits(tmp_path: Path) -> None:
    out = tmp_path / "gates"
    result = autkit.find_code_gates(
        {"hx": str(_QGPU24 / "hx.npy"), "hz": str(_QGPU24 / "hz.npy")},
        families="swap-transversal",
        out_dir=out,
        threads=1,
    )
    block = result["gates"]["swap-transversal"]
    assert block["skipped_count"] == 0 and int(block["order"]) >= 1
    assert block["count"] == len(list((out / "gates" / "swap-transversal").glob("gate_*_physical.qasm")))
    assert block["count"] == len(list((out / "gates" / "swap-transversal").glob("gate_*_logical.qasm")))


def test_in_process_desauto_solver_stays_within_its_byte_budget(tmp_path: Path) -> None:
    # The solver ignored the memory budget (a 1 MiB run held 1.5 MB); it now stops so the caller runs Leon.
    binary = compile_cpp(
        ROOT / "src/cpp/tests/in_process_desauto_budget_main.cpp",
        tmp_path / "in_process_desauto_budget",
        flags=["-O1", "-I", str(ROOT / "src/cpp"), "-I", str(ROOT / "src/cpp/core")],
        timeout=60,
    )
    assert run_native([binary], timeout=30).stdout.strip() == "in-process desauto budget passed"


def test_logical_order_and_desauto_admit_their_storage_before_allocating(tmp_path: Path) -> None:
    # Counted through the global operator new: the logical order built a 2.4 MB action under a 1 MiB budget and
    # the Desauto constructor 8 KiB of columns under 4 KiB before either refused; neither may exceed its budget.
    binary = compile_cpp(
        ROOT / "src/cpp/tests/memory_admission_main.cpp",
        tmp_path / "memory_admission",
        flags=["-O2", "-I", str(ROOT / "src/cpp"), "-I", str(ROOT / "src/cpp/core")],
        timeout=120,
    )
    assert run_native([binary], timeout=60).stdout.strip() == "memory admission passed"
