"""Graph (nauty and Traces) automorphism lanes: explicit helper paths, order-token handling, rank-safe
support rows, Desauto feeds, and QPCM graph order validation."""

from __future__ import annotations

import itertools
import json
import math
import os
import struct
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _code_fixtures import (
    _qgpu,
    _rowspace,
    corpus,
    golay24,
    hamming_generator,
    shor,
    steane,
    toric,
    validate_qpcm_permutation,
)
from _native_harness import desauto_available as _desauto_available

import autkit
from autkit import api
from autkit._finder import graph as graph_finder
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import certification, native_runtime, result_normalization, search_pipeline
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.automorphism.graph_automorphism_backends import _perm_group_order_from_generators
from autkit.automorphism.support_rows import prepare_graph_support_rows
from autkit.bindings import _runtime as binding_runtime
from autkit.quantum import codeword_store, pauli_tableau
from autkit.quantum import qpcm_constraints as qpcm
from autkit.runtime._optional_imports import optional_native_package_module
from autkit.runtime.matrix_runtime_io import write_native_matrix

_native = optional_native_package_module("autkit", "_graph_aut_native")
_pipeline = optional_native_package_module("autkit", "_graph_pipeline_native")
_GRAPH_AUT = Path(binding_runtime.resolve_cmd_path("graph_aut"))
requires_graph_aut_cli = pytest.mark.skipif(not os.access(_GRAPH_AUT, os.X_OK), reason="graph_aut not built")


def _binary_graph(n: int, colors: list[int], endpoints: list[int]) -> bytes:
    """``graph_aut --stdin-binary-graph`` input: little-endian int32 n, m, colors, endpoint pairs."""
    values = [n, len(endpoints) // 2, *colors, *endpoints]
    return struct.pack(f"<{len(values)}i", *values)


_HAMMING74 = hamming_generator(3)


def _write_executable(path: Path, text: str = "#!/bin/sh\nexit 0\n") -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _graph_ok(order: str = "1", generators=None, n_check_nodes: int = 0) -> dict[str, object]:
    return {
        "status": "ok",
        "order": order,
        "generators": generators or [],
        "graph": {"n_check_nodes": n_check_nodes},
    }


def _assert_group(payload: dict[str, object], expected_order: int, degree: int) -> None:
    assert payload["status"] == "ok"
    assert int(str(payload["order"])) == expected_order
    order, capped = _perm_group_order_from_generators(payload["generators"], degree)
    assert not capped and order == expected_order
    assert payload["generators_validated"] is True


# --- backend/solver/mode normalisation (case and whitespace of canonical names) -----------------------


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda tmp: gab.run_nauty_automorphism(0, [], [], mode="unknown", graph_aut_bin="/not/a/helper"),
            "mode must be",
        ),
    ],
)
def test_undocumented_solvers_and_modes_are_rejected_before_any_work(call, match, tmp_path) -> None:
    with pytest.raises(ValueError, match=match):
        call(tmp_path)


# --- explicit helper paths are executable assertions --------------------------------------------------


class _NativeMustNotRun:
    @staticmethod
    def build_graph(*_args, **_kwargs):
        raise AssertionError("an explicit graph helper path must bypass nanobind")

    run_graph_automorphism = build_graph


_GRAPH_HELPERS = {
    "graph-aut": (
        lambda path, _tmp: gab.run_nauty_automorphism(2, [(0, 1)], [0, 0], graph_aut_bin=path),
        "_graph_aut_nb",
    ),
}


def _fake_graph_helper_run(commands: list[list[str]]):
    def fake_run(cmd, **_kwargs):
        command = [str(part) for part in cmd]
        commands.append(command)
        stdout = '{"status":"ok","order":"1","generators":[],"generators_validated":true}\n'
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    return fake_run


@pytest.mark.parametrize("helper", sorted(_GRAPH_HELPERS))
@pytest.mark.parametrize("defect", ["missing", "non-executable", "empty"])
def test_explicit_graph_helper_path_is_an_executable_assertion(monkeypatch, tmp_path, helper, defect) -> None:
    call, native_attr = _GRAPH_HELPERS[helper]
    monkeypatch.setattr(gab, native_attr, _NativeMustNotRun)
    path = {"missing": tmp_path / "missing", "non-executable": tmp_path / "plain", "empty": ""}[defect]
    if defect == "non-executable":
        path.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="requested=''" if defect == "empty" else str(path)):
        call(str(path), tmp_path)


@pytest.mark.parametrize("helper", sorted(_GRAPH_HELPERS))
def test_explicit_graph_helper_path_forces_the_exact_subprocess(monkeypatch, tmp_path, helper) -> None:
    call, native_attr = _GRAPH_HELPERS[helper]
    executable = tmp_path / "helper-with-trailing-space "
    _write_executable(executable, "#!/bin/sh\n")
    commands: list[list[str]] = []
    monkeypatch.setattr(gab, native_attr, _NativeMustNotRun)
    monkeypatch.setattr(gab._binding_transport, "run_captured_process", _fake_graph_helper_run(commands))
    assert call(str(executable), tmp_path)["binding_transport"] == "subprocess"
    assert commands[0][0] == str(executable)


_MISSING = "missing-helper"


@pytest.mark.parametrize(
    "call",
    [
        lambda m, tmp: gab.run_tanner_graph_search(np.eye(2, dtype=np.int8), graph_aut_bin=m),
        lambda m, tmp: gab.run_nauty_automorphism(
            2, [(0, 1)], [0, 0], graph_aut_bin=m, capture_generators=False, max_generators=0
        ),
        *[
            (
                lambda kw: (
                    lambda m, tmp, kw=kw: graph_finder._find_graph_automorphisms_impl(
                        np.eye(2, dtype=np.int8), tmp_dir=str(tmp / "scratch"), **{kw: m}
                    )
                )
            )(kw)
            for kw in ("graph_aut_bin",)
        ],
    ],
)
def test_explicit_helpers_are_validated_before_shortcuts_and_irrelevant_lanes(monkeypatch, tmp_path, call) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("work ran before explicit helper validation")

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_impl", forbidden)
    monkeypatch.setattr(graph_finder, "run_tanner_graph_search", forbidden)
    missing = tmp_path / _MISSING
    with pytest.raises(FileNotFoundError, match=str(missing)):
        call(str(missing), tmp_path)


# --- order tokens and generator validation ----------------------------------------------------------


@pytest.mark.parametrize(
    ("token", "claimed_approx", "expected_order", "expected_approx"),
    [("7.878316561390e93", False, str(int(Decimal("7.878316561390e93"))), True), ("1.230e2", False, "123", True)],
)
def test_native_nauty_scientific_order_is_marked_approximate(
    monkeypatch, token, claimed_approx, expected_order, expected_approx
) -> None:
    monkeypatch.setattr(
        gab,
        "_run_native_graph_automorphism",
        lambda *_a, **_k: (
            {
                "status": "ok",
                "order": token,
                "order_is_approx": claimed_approx,
                "generators": [],
                "generators_validated": True,
            },
            True,
        ),
    )
    payload = gab.run_nauty_automorphism(3, [(0, 1), (1, 2)], [0, 0, 0], capture_generators=False)
    assert (payload["order"], payload["order_is_approx"], payload["backend_impl"]) == (
        expected_order,
        expected_approx,
        "nauty-c",
    )


@pytest.mark.parametrize("validate_generators", [True, False])
def test_helper_process_generators_are_checked_whatever_their_json_claims(monkeypatch, validate_generators) -> None:
    # The helper's JSON claims in-process validation; the transport is still a trust boundary.
    reply = {
        "status": "ok",
        "order": "2",
        "generators": [[1.9, 0.2], [True, False], [0, 0], [0, 2], [1, 0], [0, 1]],
        "generators_rejected": 0,
        "generators_validated": True,
        "binding_transport": "nanobind",
    }
    monkeypatch.setattr(gab, "_graph_aut_nb", None)
    monkeypatch.setattr(gab, "_resolve_executable", lambda *_a, **_k: "graph_aut")
    monkeypatch.setattr(
        gab._binding_transport,
        "run_captured_process",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=json.dumps(reply), stderr=""),
    )
    # Colours differ, so the identity is the only automorphism.
    payload = gab.run_nauty_automorphism(
        2, [(0, 1)], [0, 1], capture_generators=True, validate_generators=validate_generators
    )
    assert payload["generators"] == [[0, 1]]
    assert (payload["generators_rejected"], payload["binding_transport"]) == (5, "subprocess")
    assert payload["generator_validation_basis"] == "python"


def test_in_process_rows_without_native_validation_get_the_python_check(monkeypatch) -> None:
    # A false native validation flag triggers the independent Python check (colours differ here).
    monkeypatch.setattr(
        gab,
        "_run_native_graph_automorphism",
        lambda *_a, **_k: (
            {"status": "ok", "order": "2", "generators": [[1, 0, 2]], "generators_validated": False},
            True,
        ),
    )
    payload = gab.run_nauty_automorphism(
        3, [(0, 1), (1, 2)], [0, 0, 1], capture_generators=True, validate_generators=True
    )
    assert (payload["generators"], payload["generators_rejected"], payload["generators_validated"]) == ([], 1, True)


@requires_graph_aut_cli
@pytest.mark.parametrize(
    ("graph_input", "extra", "ok", "needle"),
    [
        (_binary_graph(2, [0, 0], [0, 1]), ["--backend", "NAUTY"], True, ""),
        (_binary_graph(2, [0, 0], [0, 1]), ["--mode", " traces"], True, ""),
        # A repeated edge, in either orientation, collapses to one.
        (_binary_graph(3, [0, 0, 0], [0, 1, 1, 0]), [], True, ""),
        (_binary_graph(2, [0, 0], [0, 1])[:-2], [], False, "ended early"),
        (_binary_graph(2, [0, 0], [0, 1]) + b"\0", [], False, "content after"),
        (_binary_graph(3, [0, 0, 0], [1, 3]), [], False, "out of range"),
        (_binary_graph(3, [0, 0, 0], [1, 1]), [], False, "self-loop"),
        (struct.pack("<2i", -1, 0), [], False, "non-negative"),
        # A huge declared edge count with no edge bytes fails at end of input.
        (struct.pack("<4i", 2, 2**31 - 1, 0, 0), [], False, "ended early"),
        *[
            (_binary_graph(2, [0, 0], [0, 1]), ["--max-generators", cap], False, "max-generators")
            for cap in ("2junk", "+2", "-1", "2147483648")
        ],
    ],
)
def test_graph_aut_cli_parses_input_strictly(graph_input, extra, ok, needle) -> None:
    cmd = [str(_GRAPH_AUT), "--backend", "nauty", "--mode", "traces", "--stdin-binary-graph"]
    for option, value in zip(extra[::2], extra[1::2]):
        if option in cmd:
            cmd[cmd.index(option) + 1] = value
        else:
            cmd += [option, value]
    proc = subprocess.run(cmd, input=graph_input, capture_output=True, check=False)
    out = proc.stdout.decode() + "\n" + proc.stderr.decode()
    assert (proc.returncode == 0) is ok, out
    if ok:
        assert json.loads(proc.stdout)["status"] == "ok"
    else:
        assert needle in out.lower()


def _fake_pipeline(monkeypatch, **payload) -> None:
    graph = {"n_vertices": 3, "n_edges": 1, "n_variable_nodes": 3, "n_check_nodes": 0, "n_support_nodes": 0}
    result = {"status": "ok", "method": "nauty-traces", "backend": "nauty-c", "n_vertices": 3, "n_edges": 1}
    result.update(payload)
    result["graph"] = {**graph, **payload.get("graph", {})}

    class _FakePipeline:
        @staticmethod
        def run_graph_pipeline(*_args, **_kwargs):
            return json.loads(json.dumps(result))

    monkeypatch.setattr(gab, "_graph_pipeline_nb", _FakePipeline)
    monkeypatch.setattr(gab, "_native_graph_pipeline_enabled", lambda _vertices: True)


def test_a_graph_search_stopped_at_the_deadline_raises_deadline_exceeded(monkeypatch) -> None:
    from autkit.runtime.deadline import DeadlineExceeded

    _fake_pipeline(monkeypatch, status="timeout", message="graph automorphism search reached the call deadline")
    with pytest.raises(DeadlineExceeded, match="reached the call deadline"):
        gab.run_tanner_graph_search([[1, 0], [0, 1]])


class _InProcessMustNotRun:
    """Stands in for the in-process graph bindings: a deadline-bounded search of a large graph must not reach them."""

    @staticmethod
    def _refuse(*_args, **_kwargs):
        raise AssertionError("an in-process nauty/Traces search ran under a deadline on a large graph")

    run_graph_pipeline = run_graph_automorphism = _refuse
    run_css_support_graph_pipeline = run_css_support_graph_automorphism = _refuse


def test_a_graph_wider_than_the_in_process_limit_is_searched_by_the_killable_helper_under_a_deadline(
    monkeypatch,
) -> None:
    # 200 support rows over two columns make a sparse graph, but its 202 vertices exceed the in-process limit, so
    # under a deadline its search runs in the helper whatever its edge count.
    from autkit.runtime.deadline import call_deadline

    searched = []
    monkeypatch.setattr(gab, "_graph_pipeline_nb", _InProcessMustNotRun)
    monkeypatch.setattr(gab, "run_nauty_automorphism", lambda *args, **_kwargs: searched.append(args) or {"order": "2"})
    support = np.tile(np.array([[1, 1]], dtype=np.int8), (200, 1))
    with call_deadline(60.0):
        assert gab.run_tanner_graph_search([[1, 1]], support_rows=support, dedup_supports=False)["order"] == "2"
    assert searched and searched[0][0] == 202


def test_a_wide_css_support_graph_is_searched_by_the_killable_helper_under_a_deadline(monkeypatch) -> None:
    # 4096 undeduplicated support rows over 64 columns: under a deadline the graph is built in process and searched by
    # the helper, with the same group as the fused search without a deadline.
    from autkit.runtime.deadline import call_deadline

    rng = np.random.default_rng(5)
    x_rows = np.vstack([np.eye(64, dtype=np.int8)[rng.integers(0, 64, 4096 - 64)], np.eye(64, dtype=np.int8)])
    z_rows = np.ones((1, 64), dtype=np.int8)
    fused = gab.run_css_support_graph_search(64, x_rows, z_rows, dedup_supports=False)
    helper_calls = []
    real = gab.run_nauty_automorphism

    def recording(*args, **kwargs):
        helper_calls.append(args[0])
        return real(*args, **kwargs)

    for name in ("run_graph_pipeline", "run_css_support_graph_pipeline"):
        monkeypatch.setattr(gab._graph_pipeline_nb, name, _InProcessMustNotRun._refuse)
    for name in ("run_graph_automorphism", "run_css_support_graph_automorphism"):
        monkeypatch.setattr(gab._graph_aut_nb, name, _InProcessMustNotRun._refuse)
    monkeypatch.setattr(gab, "run_nauty_automorphism", recording)
    with call_deadline(60.0):
        bounded = gab.run_css_support_graph_search(64, x_rows, z_rows, dedup_supports=False)
    assert helper_calls == [64 + 4096 + 1]
    assert bounded["order"] == fused["order"]
    assert len(bounded["generators"][0]) == 64


def test_fused_native_graph_pipeline_normalises_orders_and_marks_truncation(monkeypatch) -> None:
    _fake_pipeline(
        monkeypatch,
        order="1.230e2",
        order_is_approx=False,
        graph={"n_vertices": 3, "support_nodes_class_cap_bypassed": True, "dropped_support_weight_classes": [7]},
    )
    payload = gab.run_tanner_graph_search([[1, 0], [0, 1]], capture_generators=False)
    assert payload["order"] == "123"
    assert payload["order_is_approx"] is True
    assert payload["graph"]["dropped_support_weight_classes"] == [7]

    _fake_pipeline(
        monkeypatch,
        order="2.0e0",
        order_is_approx=True,
        generators=[[1, 0, 2]],
        generator_count_parsed=1,
        generators_rejected=0,
        generators_validated=True,
    )
    payload = gab.run_tanner_graph_search([[1, 0, 0]], capture_generators=True, max_generators=1)
    assert payload["generators_possibly_truncated"] is True
    assert payload["order_is_approx"] is True
    assert payload["order_basis"] == "backend-token"


@pytest.mark.parametrize("native_validated", [False, "false"])
def test_fused_native_graph_pipeline_never_coerces_malformed_generators(monkeypatch, native_validated) -> None:
    """Rows the native pipeline did not validate are never coerced (validated rows are trusted)."""
    _fake_pipeline(
        monkeypatch,
        order="2",
        n_vertices=2,
        generators=[[1.9, 0.2], [1, 0]],
        generators_rejected=0,
        generators_validated=native_validated,
        graph={"n_vertices": 2, "n_edges": 1, "n_variable_nodes": 2, "n_check_nodes": 0},
    )
    payload = gab.run_tanner_graph_search([[1, 0]], capture_generators=True, validate_generators=True)
    assert payload["generators"] == []
    assert payload["generators_rejected"] == 2
    assert payload["generators_validated"] is False


# --- real nauty/Traces runs: modes, prefixes, known groups ----------------------------------------


@pytest.mark.parametrize(("mode", "subprocess_transport"), [("dense", False), ("dense", True), ("traces", True)])
def test_prepared_graph_public_mode(mode: str, subprocess_transport: bool) -> None:
    if (subprocess_transport and not _GRAPH_AUT.is_file()) or (not subprocess_transport and _native is None):
        pytest.skip("optional graph backend is not built")
    payload = gab.run_nauty_automorphism(
        4,
        [(0, 1), (1, 2), (2, 3), (3, 0)],
        [0, 0, 0, 0],
        mode=mode,
        graph_aut_bin=str(_GRAPH_AUT) if subprocess_transport else None,
    )
    _assert_group(payload, 8, 4)
    assert payload["method"] == f"nauty-{mode}"
    assert not payload["generators_possibly_truncated"]


@pytest.mark.skipif(_native is None, reason="optional graph native extension is not built")
@pytest.mark.parametrize(
    ("edges", "colors", "expected"),
    [
        ([(0, 1), (1, 2), (2, 3), (3, 0)], [0, 0, 0, 0], 8),
        ([(0, 1), (1, 2), (2, 3), (3, 0)], [0, 1, 0, 1], 4),
        ([(0, 1), (1, 2), (2, 3)], [0, 0, 0, 0], 2),
        ([], [0, 0, 0, 0, 0], 120),
    ],
)
def test_dense_and_traces_native_modes_return_the_same_group(edges, colors, expected) -> None:
    degree = len(colors)
    orders = set()
    for mode in ("dense", "traces"):
        edge_array = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        payload = dict(
            _native.run_graph_automorphism(degree, edge_array, np.asarray(colors, dtype=np.int32), "nauty", mode, 128)
        )
        _assert_group(payload, expected, degree)
        orders.add(payload["order"])
    assert len(orders) == 1


@pytest.mark.skipif(_pipeline is None, reason="native graph pipeline unavailable")
def test_fused_pipeline_uses_traces() -> None:
    rows = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    payload = _pipeline.run_graph_pipeline(rows, rows, False, True, 0, True, "none", "nauty", "traces", 256, 0)
    _assert_group(dict(payload), 2, 5)
    assert payload["method"] == "nauty-traces"


@requires_graph_aut_cli
@pytest.mark.parametrize("mode", ["dense", "traces"])
def test_graph_aut_cli_modes_and_large_orders(mode) -> None:
    def run(graph_input: bytes, *extra: str):
        proc = subprocess.run(
            [str(_GRAPH_AUT), "--backend", "nauty", "--mode", mode, "--stdin-binary-graph", *extra],
            input=graph_input,
            check=True,
            capture_output=True,
        )
        return json.loads(proc.stdout)

    cycle = run(_binary_graph(4, [0, 0, 0, 0], [0, 1, 1, 2, 2, 3, 0, 3]), "--max-generators", "32")
    _assert_group(cycle, 8, 4)

    large = run(_binary_graph(30, [0] * 30, []))
    assert large["status"] == "ok" and large["order_is_approx"] is True


def test_two_block_pair_edges_collapse_spurious_block_symmetry(tmp_path) -> None:
    """[[4,2,2]] two-block Tanner graph: ii_pair_edges collapses the raw order 1152 to 48."""
    if gab._graph_aut_nb is None:
        pytest.skip("native graph automorphism backend unavailable")
    H = np.asarray([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
    common = dict(
        include_check_nodes=True,
        include_support_nodes=False,
        capture_generators=False,
    )
    unconstrained = graph_finder.run_tanner_graph_search(H, constraint_group="none", tb=1, **common)
    paired = graph_finder.run_tanner_graph_search(H, constraint_group="ii_pair_edges", tb=2, **common)
    assert unconstrained["order"] == "1152"
    assert paired["graph_constraint_group"] == "ii_pair_edges"
    assert paired["order"] == "48"


def test_graph_support_cap_cannot_claim_complete_code_group(tmp_path) -> None:
    payload = graph_finder.find_graph_automorphisms(
        np.asarray([[1, 0, 0, 0], [0, 1, 1, 0]], dtype=np.int8),
        low_weight_method="stern",
        max_exhaustive_rows=21,
        max_vectors=0,
        trials=32,
        stab_trials=1,
        stab_target=1,
        low_weight_class_count=0,
        max_generators=32,
        tmp_dir=str(tmp_path),
        engine_options={"max_support_nodes": 1, "capture_generators": True},
    )
    assert payload["graph"]["n_support_nodes"] == 1
    assert payload["dropped_support_weight_classes"]
    assert payload["graph_support_cap_complete"] is False
    assert payload["complete_code_automorphism_result"] is False


@pytest.mark.parametrize("max_generators", [0, 1, 2])
def test_tb2_generator_cap_only_shortens_the_returned_list(max_generators: int, tmp_path) -> None:
    payload = graph_finder.find_graph_automorphisms(
        np.asarray([[1, 1, 1, 1]], dtype=np.int8),
        tb=2,
        constraint_group="ii_pair_edges",
        max_exhaustive_rows=4,
        max_vectors=0,
        trials=8,
        stab_trials=1,
        stab_target=1,
        low_weight_class_count=0,
        max_generators=max_generators,
        tmp_dir=str(tmp_path),
        engine_options={"capture_generators": True},
    )
    # Validation and the order use every captured generator; the cap applies afterwards.
    assert payload["graph_order_raw"] == payload["order"] == "8"
    assert payload["validated_result"] is True
    assert len(payload["generators"]) <= max_generators


@pytest.mark.medium
@pytest.mark.parametrize("backend", ["traces", "nauty"])
def test_graph_lanes_return_every_generator_unless_a_cap_is_requested(backend: str) -> None:
    # The repetition code [260,1] has the group S_260: dense nauty finds 259 generators, all returned (a default cap
    # of 256 would cut them and withdraw the certificate that Desauto and Traces grant).
    code = np.ones((1, 260), dtype=np.uint8)
    found = autkit.find_code_automorphisms(code, kind="classical", backend=backend)["automorphisms"]
    assert found["group_scope"] == "full-code-group"
    assert found["order"] == str(math.factorial(260))
    capped = autkit.find_code_automorphisms(code, kind="classical", backend=backend, max_generators=1)["automorphisms"]
    assert capped["generator_count"] == 1
    assert capped["group_scope"] == "uncertified"
    assert capped["order"] == found["order"]


@pytest.mark.parametrize(
    ("code", "kind", "rows", "order"),
    [
        (dict(zip(("hx", "hz"), steane(), strict=True)), "css", 21, 1008),
        (golay24(), "classical", 759, 244823040),
    ],
    ids=["steane", "golay24-octads"],
)
@pytest.mark.parametrize("reader", ["desauto", "traces"])
@pytest.mark.parametrize("writer", ["desauto", "traces"])
def test_store_certifies_the_full_group_across_backends(tmp_path, code, kind, rows, order, writer, reader) -> None:
    """A store of the lightest complete spanning class, smaller than the rowspace, certifies on any reader."""
    store = tmp_path / "rows.cw.npz"
    autkit.find_code_automorphisms(code, kind=kind, backend=writer, store_out=store, threads=1, seed=1)
    assert codeword_store.load_low_weight_codewords(store)[1].shape[0] == rows
    result = autkit.find_code_automorphisms(code, kind=kind, backend=reader, store_in=store, threads=1, seed=1)
    assert result["automorphisms"]["order_int"] == order
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_store_append_keeps_existing_store_rows_out_of_the_graph_feed(tmp_path, method) -> None:
    """Hamming [7,4]: an appended weight-4 store row joins the store, not the searched rows."""
    store = tmp_path / "rows.cw.npz"
    existing = np.asarray([[0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
    codeword_store.save_low_weight_codewords(store, existing, storage="packed")
    result = autkit.find_code_automorphisms(
        hamming_generator(3),
        kind="classical",
        backend="traces",
        low_weight_method=method,
        store_out=store,
        engine_options={"store_append": True},
        threads=1,
    )
    assert result["automorphisms"]["order_int"] == 168
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    stored = {tuple(row) for row in codeword_store.load_low_weight_codewords(store)[1].tolist()}
    assert tuple(existing[0].tolist()) in stored and len(stored) > 1


def test_find_graph_automorphisms_codeword_input_class_filter_and_validation(tmp_path) -> None:
    store = tmp_path / "hamming-graph.cw.npz"
    codeword_store.save_low_weight_codewords(store, _rowspace(_HAMMING74)[1:], storage="packed")
    common = dict(
        low_weight_method="random-ge",
        trials=64,
        threads=1,
        include_check_nodes=False,
        include_support_nodes=True,
        tmp_dir=str(tmp_path),
    )
    # The graph lane forwards the class filter; the weight-3 class alone spans Hamming.
    for class_count in (0, 1):
        payload = graph_finder._find_graph_automorphisms_impl(
            _HAMMING74, store_in=store, store_class_count=class_count, **common
        )
        assert str(payload["order"]) == "168"
    alien = tmp_path / "alien-graph.cw.npz"
    codeword_store.save_low_weight_codewords(alien, np.eye(7, dtype=np.int8)[:3], storage="packed")
    with pytest.raises(ValueError, match=r"outside the GF\(2\) rowspace"):
        graph_finder._find_graph_automorphisms_impl(_HAMMING74, store_in=alien, **common)
    # The opt-out skips the load check; the finalizer still rejects the rows, as on Desauto.
    with pytest.raises(ValueError, match=r"codeword store .* outside the code's GF\(2\) rowspace"):
        graph_finder._find_graph_automorphisms_impl(_HAMMING74, store_in=alien, store_validate=False, **common)


# --- rank-safe graph support rows ----------------------------------------------------------------------

_A, _B, _AB = [1, 0, 0], [0, 1, 0], [1, 1, 0]
_X, _Y, _Z = [1, 1, 0], [0, 1, 1], [1, 0, 1]  # the weight-2 class of a rank-2 code
_POLICY = "graph_support_policy"
_APPENDED = {_POLICY: "appended-original-input-rows"}


_ONLY = {_POLICY: "original-only-no-generated-rows", "graph_support_original_rank": 2}
_NOOP = {_POLICY: "generated-spans-input", "support_rows_include_original_input": False}
_DONE = {"completion_exact": True, "retained_weight_classes": [2]}


@pytest.mark.parametrize(
    ("original", "generated", "payload", "kwargs", "rows", "report"),
    [
        ([_A, _A, _B], [], None, {}, [_A, _B], _ONLY),
        ([_A, _B], [_A], None, {}, [_A, _B], {**_APPENDED, "graph_support_original_rows_added": 1}),
        ([_A, _B], [_A, _B, _AB], None, {}, [_A, _B, _AB], {_POLICY: "generated-spans-input"}),
        # A missed original row whose weight matches a retained class joins a heuristic spanning feed.
        ([_X, _Y], [_X, _Z], None, {}, [_X, _Z, _Y], {"graph_support_weight_matched_original_rows_added": 1}),
        # Exactly completed classes already contain every member: no-op.
        ([_X, _Y], [_X, _Y, _Z], _DONE, {}, [_X, _Y, _Z], _NOOP),
        *[
            (
                [_X, _Y],
                [_X, _Z],
                {**_DONE, "completion_exact": bad},
                {"require_class_completion": True},
                [_X, _Z, _Y],
                {},
            )
            for bad in ("false", 1, np.bool_(True))
        ],
        ([_A, _B], [_A, _B], {"completion_exact": False}, {}, [_A, _B], {"graph_support_completion_exact": False}),
        ([[0, 0, 0], _A], [[0, 0, 0], _A], None, {}, [_A], {"graph_support_zero_rows_removed": 2}),
    ],
)
def test_prepare_graph_support_rows_policy(original, generated, payload, kwargs, rows, report) -> None:
    args = [np.asarray(original, dtype=np.int8), np.asarray(generated, dtype=np.int8).reshape(-1, 3)]
    if payload is not None:
        args.append(payload)
    actual, actual_report = prepare_graph_support_rows(*args, **kwargs)
    assert actual.tolist() == rows
    if payload is not None and payload.get("completion_exact") is not True:
        # Malformed or negative completion claims never count as proof. Originals are
        # appended only under required class completion; a spanning feed is used alone.
        policy = _APPENDED if kwargs.get("require_class_completion") else {_POLICY: "generated-spans-input"}
        report = {**policy, **report}
        if payload["completion_exact"] is not False:
            report["graph_support_completion_exact"] = None
    assert {key: actual_report[key] for key in report} == report


# [X|Z] rows of S = <Y1, Z2Z3, X2X3>: block support (Pauli weight) 1, 2 and 2, then Y2Y3 (2) and Y1Z2Z3 (3).
_Y1, _ZZ, _XX = [1, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1], [0, 1, 1, 0, 0, 0]
_YY, _YZZ = [0, 1, 1, 0, 1, 1], [1, 0, 0, 1, 1, 1]


@pytest.mark.parametrize(
    ("original", "generated", "added"),
    [
        # Y1Z2Z3 has the Hamming weight (4) of the retained Y2Y3 but a heavier block support (3): it is not added.
        ([_Y1, _YZZ, _XX], [_Y1, _ZZ, _XX, _YY], []),
        # Y2Y3 belongs to the retained weight-2 class the feed missed, though its Hamming weight is 4: it is added.
        ([_Y1, _YY, _XX], [_Y1, _ZZ, _XX], [_YY]),
    ],
)
def test_two_block_support_rows_match_defining_rows_by_block_support(original, generated, added) -> None:
    payload = {"retained_weight_classes": [1, 2], "resolved_weight_metric": "block-support"}
    rows, report = prepare_graph_support_rows(
        np.asarray(original, dtype=np.int8), np.asarray(generated, dtype=np.int8), payload, tb=2
    )
    assert rows.tolist() == generated + added
    assert report["graph_support_weight_matched_original_rows_added"] == len(added)


def test_prepare_graph_support_rows_validates_tb_layout() -> None:
    with pytest.raises(ValueError, match="divisible by tb"):
        prepare_graph_support_rows(np.eye(2, 4, dtype=np.int8), np.zeros((0, 4), dtype=np.int8), tb=3)


@requires_graph_aut_cli
def test_graph_inputs_are_range_checked_before_int32_narrowing() -> None:
    wide_edge = np.array([[2**32, 1]], dtype=np.int64)  # would wrap to (0, 1)
    for helper in (None, str(_GRAPH_AUT)):
        assert gab.run_nauty_automorphism(3, wide_edge, [0, 0, 0], graph_aut_bin=helper)["order"] == "6"
    with pytest.raises(ValueError, match="int32"):
        gab.run_nauty_automorphism(3, [], [0, 2**32, 1], graph_aut_bin=str(_GRAPH_AUT))


def test_dense_binary_inputs_of_any_accepted_dtype_pack() -> None:
    from autkit._linalg.gf2_rref import gf2_independent_row_mask
    from autkit.runtime.matrix_runtime_io import matrix_binary_blob

    for rows in (np.eye(2), np.eye(2, dtype=object), np.eye(2, dtype=bool)):
        assert gf2_independent_row_mask(rows).tolist() == [True, True]
        assert matrix_binary_blob(rows).tobytes() == matrix_binary_blob(np.eye(2, dtype=np.int8)).tobytes()
    checks = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    dense = gab.build_tanner_support_graph(checks, support_rows=checks)
    sparse = pytest.importorskip("scipy.sparse")
    for convert in (sparse.csr_matrix, sparse.csc_matrix):
        graph = gab.build_tanner_support_graph(checks, support_rows=convert(checks))
        assert graph["edges"].tolist() == dense["edges"].tolist()


def test_packed_support_rows_match_dense_rows() -> None:
    from autkit._linalg.packing import PackedRows

    rows = _rowspace(_HAMMING74)[1:]
    generated = np.vstack([rows[::-1], np.zeros((1, 7), dtype=np.int8), rows[:3]])
    dense, dense_report = prepare_graph_support_rows(_HAMMING74, generated)
    packed, packed_report = prepare_graph_support_rows(_HAMMING74, PackedRows.from_dense(generated))
    assert isinstance(packed, PackedRows)
    assert packed.dense().tolist() == dense.tolist() and packed_report == dense_report
    from_dense = gab.build_tanner_support_graph(_HAMMING74, support_rows=dense)
    from_packed = gab.build_tanner_support_graph(_HAMMING74, support_rows=packed)
    assert from_packed["edges"].tolist() == from_dense["edges"].tolist()
    # The native builder refuses a set padding bit rather than reading it as a column.
    padded = PackedRows(np.array([[1 << 7]], dtype=np.uint64), 7)
    with pytest.raises(ValueError, match="bits set past the column count"):
        gab.build_tanner_support_graph(_HAMMING74, support_rows=padded)
    # Bool storage holding bytes other than 1 still means True.
    bool_rows = np.array([[255, 0, 0, 0, 0, 0, 0]], dtype=np.uint8).view(bool)
    single, _ = prepare_graph_support_rows(_HAMMING74, bool_rows, require_span=False)
    assert single.tolist()[0] == [1, 0, 0, 0, 0, 0, 0]


@pytest.mark.parametrize(
    ("completion", "spans", "rows_complete"),
    # A rank-deficient feed cannot certify, a kernel completion claim without the finalizer's
    # proof does not mark the rows complete, and neither does a truthy non-boolean claim.
    [(False, False, None), (True, False, False), ("false", True, False)],
)
def test_find_graph_automorphisms_never_certifies_from_unsafe_support(
    monkeypatch, tmp_path, completion, spans, rows_complete
) -> None:
    H = np.asarray([[1, 0, 0], [0, 1, 0]] if spans is False else [[1, 0]], dtype=np.int8)
    dumped = np.asarray([[1, 0, 0]], dtype=np.int8) if spans is False else H
    captured: dict[str, np.ndarray] = {}

    def fake_low_weight(_checks, **kwargs):
        kwargs["dump_vectors_sink"].rows = dumped
        return {
            "status": "ok",
            "method": "fake-low-weight",
            "rows_v": 1,
            "cols": H.shape[1],
            "completion_exact": completion,
            **({"desauto_invariant_rows_complete": False} if completion == "false" else {}),
            "completion_truncated": False,
            "effective_threads": 1,
        }

    def fake_graph(_checks, **kwargs):
        captured["support_rows"] = kwargs["support_rows"].dense()
        return {**_graph_ok(), "graph": {"constraint_group": "none"}}

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_impl", fake_low_weight)
    monkeypatch.setattr(graph_finder, "run_tanner_graph_search", fake_graph)
    payload = graph_finder.find_graph_automorphisms(
        H,
        tmp_dir=str(tmp_path),
        max_vectors=1,
        trials=1,
        constraint_group="none",
        low_weight_method="stern" if spans else "random-ge",
        engine_options={"capture_generators": False},
    )
    assert payload["graph_support_generated_spans_input_rank"] is spans
    assert payload["complete_code_automorphism_result"] is False
    if not spans:
        assert captured["support_rows"].tolist() == [_A, _B]
        assert payload["graph_support_policy"] == "appended-original-input-rows"
    if rows_complete is not None:
        assert payload["graph_invariant_rows_complete"] is rows_complete


# --- Desauto feeds and certificates --------------------------------------------------------------------


def _static_desauto(tmp_path, matrix, feed, seed=None):
    native = Path(binding_runtime.resolve_cmd_path("automorphisms"))
    desauto = Path(binding_runtime.DESAUTO_LOCALBIN_PATH)
    if not native.is_file() or not desauto.is_file():
        pytest.skip("the automorphisms and Desauto helpers are required")
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_native_matrix(str(tmp_path / "matrix.bmat"), matrix)
    write_native_matrix(str(tmp_path / "feed.bmat"), feed)
    command = [str(native), "--matrix", str(tmp_path / "matrix.bmat"), "--vectors", str(tmp_path / "feed.bmat")]
    command += ["--lw-mode", "external", "--backend", "desauto", "--desauto", str(desauto), "--memory-budget-mb", "16"]
    command += ["--desauto-timeout-sec", "2", "--threads", "1", "--tmp-dir", str(tmp_path / "work"), "--quiet"]
    if seed is not None:
        (tmp_path / "seed.txt").write_text(" ".join(map(str, seed)) + "\n")
        command += ["--known-subgroup-cols", str(tmp_path / "seed.txt")]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=10)
    return completed, json.loads(completed.stdout.strip().splitlines()[-1])


def _binary_words(matrix):
    return {
        tuple(np.bitwise_xor.reduce(matrix[np.flatnonzero(bits)], axis=0, initial=np.uint8(0)).tolist())
        for bits in itertools.product((0, 1), repeat=len(matrix))
    }


def _generated_images(generators, degree):
    generated = {tuple(range(degree))}
    pending = list(generated)
    while pending:
        permutation = pending.pop()
        for generator in generators:
            image = tuple(generator[permutation[i]] for i in range(degree))
            if image not in generated:
                generated.add(image)
                pending.append(image)
    return generated


def _stabilizer_oracle(code, feed_words, degree):
    return {
        p
        for p in itertools.permutations(range(degree))
        if {tuple(w[i] for i in p) for w in code} == code and {tuple(w[i] for i in p) for w in feed_words} == feed_words
    }


def test_desauto_rejects_seed_that_preserves_nonspanning_feed_but_not_code(tmp_path) -> None:
    matrix = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.uint8)
    feed = np.array([[1, 1, 1]], dtype=np.uint8)
    oracle = _stabilizer_oracle(_binary_words(matrix), set(), 3)
    assert len(oracle) == 2
    # The complete weight-3 class is invariant but does not span C: its graph has S3 symmetry,
    # while Leon's code predicate cuts this down to S2.
    graph = gab.build_tanner_support_graph(matrix, support_rows=feed)
    traced = gab.run_nauty_automorphism(graph["n_vertices"], graph["edges"], graph["colors"], mode="traces")
    assert int(traced["order"]) == 6
    for name, seed in (("unseeded", None), ("valid", [0, 2, 1])):
        completed, payload = _static_desauto(tmp_path / name, matrix, feed, seed)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert _generated_images(payload["generators"], 3) == oracle
    completed, payload = _static_desauto(tmp_path / "invalid", matrix, feed, [1, 0, 2])
    assert completed.returncode != 0 and payload["status"] == "error"
    assert "Known subgroup generator does not preserve the code" in payload["log"]


@pytest.mark.parametrize("mode", ["traces", "dense"])
def test_supplied_rows_stabilizer_returns_the_group_of_nonspanning_rows(mode: str) -> None:
    # {111} is a codeword of C = <100, 011> but does not span it. By default the graph lane keeps the code in the
    # search and returns Aut(C) ∩ Stab(D), of order 2; the opt-in returns Stab(D) itself, S3, and flags it.
    matrix = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.uint8)
    feed = np.array([[1, 1, 1]], dtype=np.uint8)
    common = {"vectors": feed, "low_weight_method": "none", "nauty_mode": mode, "threads": 1}
    default = graph_finder.find_graph_automorphisms(matrix, **common)
    assert default["status"] == "ok" and int(default["order"]) == 2
    assert not default.get("graph_supplied_rows_stabilizer")
    opted = graph_finder.find_graph_automorphisms(matrix, **common, engine_options={"supplied_rows_stabilizer": True})
    assert opted["status"] == "ok" and int(opted["order"]) == 6
    assert opted["graph_supplied_rows_stabilizer"] is True


@pytest.mark.parametrize("backend", ["traces", "nauty"])
def test_supplied_rows_stabilizer_is_not_labelled_a_subgroup_of_the_code_group(backend: str) -> None:
    # Stab({111}) = S3 is not inside Aut(<100, 011>), of order 2.
    import autkit

    matrix = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.int8)
    common = {
        "kind": "classical",
        "backend": backend,
        "low_weight_method": "none",
        "vectors": np.array([[1, 1, 1]], dtype=np.int8),
        "timeout_sec": 60,
    }
    default = autkit.find_code_automorphisms(matrix, **common)
    assert default["automorphisms"]["group_scope"] == "uncertified"
    opted = autkit.find_code_automorphisms(matrix, **common, engine_options={"supplied_rows_stabilizer": True})
    assert opted["automorphisms"]["order_int"] == 6
    assert opted["automorphisms"]["group_scope"] == "supplied-rows-stabilizer"


@pytest.mark.parametrize(
    "graph_option", [{"include_check_nodes": True}, {"include_support_nodes": False}, {"max_support_nodes": 1}]
)
def test_supplied_rows_stabilizer_refuses_graphs_that_change_its_group(graph_option: dict) -> None:
    matrix = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.uint8)
    with pytest.raises(ValueError, match="supplied_rows_stabilizer needs"):
        graph_finder.find_graph_automorphisms(
            matrix,
            vectors=np.array([[1, 1, 1]], dtype=np.uint8),
            low_weight_method="none",
            nauty_mode="traces",
            threads=1,
            engine_options={"supplied_rows_stabilizer": True, **graph_option},
        )


def test_exhaustive_feed_is_an_independent_deduplicated_rowspace(tmp_path) -> None:
    matrix = np.asarray([[1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 0]], dtype=np.int8)
    payload, vectors = af.find_low_weight_codewords(
        matrix, max_exhaustive_rows=10, max_vectors=0, threads=1, low_weight_method="random-ge"
    )
    assert payload["status"] == "ok" and payload["rows_v"] == 3 and vectors.shape == (3, 4)
    assert len({tuple(row) for row in vectors.tolist()}) == 3
    assert bool(vectors.any(axis=1).all())
    _path, note = native_runtime.resolve_working_desauto_path(tmp_dir=str(tmp_path))
    if "smoke=ok" not in str(note):
        pytest.skip(f"desauto backend unavailable: {note}")
    payload = search_pipeline._find_automorphisms_impl(
        matrix,
        vectors=np.vstack([vectors, vectors, vectors[:2]]),
        backend="desauto",
        timeout_sec=5,
        threads=1,
        low_weight_method="external",
        max_generators=-1,
    )
    assert payload["status"] == "ok" and payload["rows_v"] == 3


@pytest.mark.parametrize("case", ["qgpu/n24_k8_d3", "qgpu/n56_k8_d7"])
def test_support_only_graph_matches_desauto_order(case: str) -> None:
    """The coordinate + codeword incidence graph encodes the group of the supplied rows."""
    if not _desauto_available():
        pytest.skip("desauto binary unavailable")
    matrix = np.asarray(corpus(case)["hx"], dtype=np.int8)
    common = dict(low_weight_method="random-ge", trials=512, threads=1, low_weight_class_count=0)
    desauto = af.find_automorphisms(matrix, backend="desauto", timeout_sec=120, seed=1, **common)
    graph = graph_finder.find_graph_automorphisms(
        matrix, engine_options={"include_check_nodes": False, "include_support_nodes": True}, **common
    )
    assert str(graph["order"]) == str(desauto["order"])


# --- QPCM graph lane: projected order validation and certificates ---------------------------------------


@pytest.mark.parametrize(("kind", "qubits"), [("css", 0), ("qpcm", 1), ("css", 2), ("qpcm", 40)])
def test_qpcm_graph_rank_zero_reuses_analytic_group_proof(monkeypatch, tmp_path, kind, qubits) -> None:
    def fail_search(*_args, **_kwargs):
        raise AssertionError("the zero code already has an analytic group proof")

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_impl", fail_search)
    monkeypatch.setattr(graph_finder, "run_tanner_graph_search", fail_search)
    monkeypatch.setattr(pauli_tableau, "_perm_group_order_from_generators", fail_search)
    checks = np.zeros((0, qubits), dtype=np.int8)
    code = (checks, checks) if kind == "css" else np.zeros((0, 2 * qubits), dtype=np.int8)
    result = api.find_code_automorphisms(code, kind=kind, backend="traces", threads=1, tmp_dir=str(tmp_path))
    expected_order = 6**qubits * math.factorial(qubits)
    raw = result["raw"]
    assert int(raw["order"]) == expected_order
    assert raw["backend_method"] == "analytic-block-wreath"
    assert raw["requested_method"] == "nauty-traces"
    assert raw["generator_capture_complete"] is True and raw["block_constraint_verified"] is True
    assert result["automorphisms"]["certificate"]["full_code_automorphism_certified"] is True


def test_qpcm_graph_partial_analytic_capture_remains_a_subgroup(monkeypatch, tmp_path) -> None:
    graph_payload = graph_finder.find_graph_automorphisms(
        np.zeros((0, 6), dtype=np.int8), tb=3, max_generators=1, tmp_dir=str(tmp_path)
    )
    assert graph_payload["order"] == "72"
    monkeypatch.setattr(pauli_tableau, "_find_graph_automorphisms_impl", lambda *_a, **_k: graph_payload)
    _perms, order, payload = pauli_tableau.run_qpcm_automorphism_graph_native(
        np.zeros((0, 4), dtype=np.int8), tmp_dir=str(tmp_path)
    )
    assert order == 2 and payload["generated_subgroup_order"] == "2"
    assert payload["generator_capture_complete"] is False
    assert payload["complete_code_automorphism_result"] is False
    assert (
        result_normalization._normalize_automorphisms(payload)["certificate"]["full_code_automorphism_certified"]
        is False
    )


def _qpcm_graph_payload(*, complete: bool) -> dict[str, object]:
    if complete:
        validation = {
            "method": "block-stabilizer",
            "exact": True,
            "search": "generators",
            "tb": 3,
            "identity_matrix": "[I|I|I]",
            "raw_order": "48",
            "order": "2",
            "raw_generator_count": 1,
            "generator_count": 1,
            "corrected_order": True,
        }
    else:
        validation = {
            "status": "inconclusive_generator_capture",
            "tb": 3,
            "identity_matrix": "[I|I|I]",
            "raw_order": "48",
            "order": None,
            "generator_capture_complete": False,
        }
    return {
        "status": "ok",
        "order": "2" if complete else "48",
        "generator_count_parsed": 1,
        "generators_possibly_truncated": not complete,
        "generators": [[1, 0, 2]],
        "graph_order_raw": "48",
        "order_basis": "backend-token",
        "constraint_group": "iii_triplet_edges",
        "graph_constraint_group": "iii_triplet_edges",
        "variable_order_validation": validation,
        "variable_order_validation_incomplete": not complete,
        "exact_backend": True,
        "code_generators_validated": True,
        "validated_result": True,
        "graph_invariant_rows_complete": True,
        "graph_support_generated_spans_input_rank": True,
        "graph_support_proves_full_code_automorphism_result": True,
        "complete_code_automorphism_result": True,
        "low_weight": {"tb_weight_count_metric": "block-support"},
    }


def _run_qpcm_graph(monkeypatch, tmp_path, graph_payload):
    def fake_find_graph(_qpcm, **kwargs):
        assert kwargs["constraint_group"] == "iii_triplet_edges"
        return graph_payload

    monkeypatch.setattr(pauli_tableau, "_find_graph_automorphisms_impl", fake_find_graph)
    monkeypatch.setattr(
        certification,
        "block_stabilizer",
        lambda *_a, **_k: pytest.fail("the graph layer already computed the exact block stabilizer"),
    )
    return pauli_tableau.run_qpcm_automorphism_graph_native(
        np.asarray([[1, 0]], dtype=np.int8), tmp_dir=str(tmp_path), threads=1
    )


def _certified(payload) -> bool:
    return result_normalization._normalize_automorphisms(payload)["certificate"]["full_code_automorphism_certified"]


def test_qpcm_graph_automorphism_reuses_projected_intersection_certificate(monkeypatch, tmp_path) -> None:
    perms, order, payload = _run_qpcm_graph(monkeypatch, tmp_path, _qpcm_graph_payload(complete=True))
    assert (order, perms.tolist(), payload["graph_order_raw"]) == (2, [[1, 0, 2]], 48)
    assert payload["qpcm_order_validation"] == payload["variable_order_validation"]
    assert (payload["action"], payload["action_degree"], payload["invariant_metric"]) == (
        "qpcm-local-clifford",
        3,
        "block-support",
    )
    assert payload["block_constraint_verified"] is True
    assert payload["returned_generator_order_exact"] is True
    assert payload["complete_code_automorphism_result"] is True
    assert _certified(payload) is True


@pytest.mark.parametrize("exact", [None, False, "true"])
def test_qpcm_graph_certificate_requires_a_literal_exact_block_stabilizer(monkeypatch, tmp_path, exact) -> None:
    graph_payload = _qpcm_graph_payload(complete=True)
    validation = graph_payload["variable_order_validation"]
    if exact is None:
        validation.pop("exact")
    else:
        validation["exact"] = exact
    _perms, order, payload = _run_qpcm_graph(monkeypatch, tmp_path, graph_payload)
    assert order == 2
    assert payload["block_constraint_verified"] is False
    assert payload["complete_code_automorphism_result"] is False
    assert payload["order_lower_bound_only"] is True
    assert _certified(payload) is False


@pytest.mark.parametrize("capped", [False, True])
def test_qpcm_graph_incomplete_capture_reports_only_its_generated_subgroup(monkeypatch, tmp_path, capped) -> None:
    if capped:
        monkeypatch.setattr(pauli_tableau, "_perm_group_order_from_generators", lambda *_a, **_k: (2, True))
    perms, order, payload = _run_qpcm_graph(monkeypatch, tmp_path, _qpcm_graph_payload(complete=False))
    assert (order, perms.tolist(), payload["graph_order_raw"]) == (2, [[1, 0, 2]], 48)
    assert payload["generator_capture_complete"] is False
    assert payload["order_lower_bound_only"] is True
    assert payload["complete_code_automorphism_result"] is False
    assert _certified(payload) is False
    if capped:
        # A capped closure withholds the canonical order and discloses its lower bound.
        assert payload["order"] is None
        assert payload["order_lower_bound"] == "2"
        assert payload["order_schreier_sims_capped"] is True
        assert payload["returned_generator_order_exact"] is False
        assert result_normalization._normalize_automorphisms(payload)["order"] is None
    else:
        assert payload["order"] == 2
        assert payload["qpcm_order_validation"]["status"] == "inconclusive_generator_capture"
        assert payload["generators_truncated"] is True
        assert payload["generated_subgroup_order"] == payload["order_from_returned_generators"] == "2"


def test_qpcm_graph_automorphism_rejects_disabled_constraint_group(monkeypatch, tmp_path) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("work ran for a rejected constraint group")

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_impl", forbidden)
    monkeypatch.setattr(graph_finder, "run_tanner_graph_search", forbidden)
    with pytest.raises(ValueError, match="iii_triplet_edges"):
        pauli_tableau.run_qpcm_automorphism_graph_native(
            np.asarray([[1, 0]], dtype=np.int8),
            graph_constraint_group="none",
            tmp_dir=str(tmp_path),
            threads=1,
        )


@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize(("rows", "expected"), [(["XXXX", "ZZZZ"], 144), (["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], 360)])
def test_public_quantum_graph_search_methods(rows, expected, method) -> None:
    if gab._graph_aut_nb is None:
        pytest.skip("native graph extension unavailable")
    matrix = np.array([[int(p in "XY") for p in row] + [int(p in "ZY") for p in row] for row in rows], dtype=np.uint8)
    result = api.find_code_automorphisms(
        {"stabilizers": matrix}, backend="traces", low_weight_method=method, trials=256, threads=1
    )
    group = result["automorphisms"]
    assert result["status"] == "ok" and int(group["order"]) == expected
    assert group["validated"] and group["certificate"]["block_constraint_verified"]


# --- tripled-QPCM permutation structure ------------------------------------------------------------------


def _tripled_qubit_perm(perm: list[int]) -> list[int]:
    n = len(perm)
    return [int(x) for x in perm] + [n + int(x) for x in perm] + [2 * n + int(x) for x in perm]


def test_tripled_identity_rows_are_canonical() -> None:
    assert np.array_equal(qpcm.tripled_identity_rows(2), [[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]])


def test_qpcm_permutation_validation() -> None:
    swap = np.asarray(_tripled_qubit_perm([1, 0]), dtype=np.int64)
    assert np.array_equal(validate_qpcm_permutation(swap, 2), swap)
    with pytest.raises(ValueError, match="zero-based"):
        validate_qpcm_permutation(swap + 1, 2)
    bad = np.asarray([3, 1, 0, 2, 4, 5], dtype=np.int64)
    with pytest.raises(ValueError, match="tripled-QPCM qubit triples"):
        validate_qpcm_permutation(bad, 2)


def test_vectorized_qpcm_structure_matches_scalar_oracle_for_every_s6_map() -> None:
    def scalar_projection(permutation, n):
        projection = np.empty(n, dtype=np.int64)
        for qubit in range(n):
            images = [permutation[qubit], permutation[n + qubit], permutation[2 * n + qubit]]
            if len({image % n for image in images}) != 1 or {image // n for image in images} != {0, 1, 2}:
                return None
            projection[qubit] = images[0] % n
        return projection

    accepted = 0
    for permutation in itertools.permutations(range(6)):
        expected = scalar_projection(permutation, 2)
        strict = dict(strict_zero_based=True)
        if expected is None:
            with pytest.raises(ValueError, match="tripled-QPCM qubit triples"):
                qpcm._validate_and_project_qpcm_permutation(permutation, 2, **strict)
            continue
        row, projection = qpcm._validate_and_project_qpcm_permutation(permutation, 2, **strict)
        assert row.tolist() == list(permutation) and np.array_equal(projection, expected)
        accepted += 1
    assert accepted == 72


def test_strict_qpcm_path_rejects_coercions_and_preserves_zero_qubits() -> None:
    identity = list(range(6))
    for malformed in ([*identity[:-1], 5.0], [*identity[:-1], True]):
        with pytest.raises(TypeError, match="integer"):
            qpcm._validate_and_project_qpcm_permutation(malformed, 2, strict_zero_based=True)
    with pytest.raises(ValueError, match="bijection"):
        qpcm._validate_and_project_qpcm_permutation([v + 1 for v in identity], 2, strict_zero_based=True)
    with pytest.raises(TypeError, match="integer"):
        validate_qpcm_permutation(np.asarray(identity, dtype=float), 2)
    row, projection = qpcm._validate_and_project_qpcm_permutation([], 0, strict_zero_based=True)
    assert row.shape == projection.shape == (0,)
    with pytest.raises(ValueError, match="non-empty"):
        validate_qpcm_permutation([], 0)


def test_rank_zero_orders_beyond_the_integer_text_limit_need_a_raised_limit() -> None:
    checks = np.zeros((1, 1600), dtype=np.int8)
    with pytest.raises(ValueError, match="set_int_max_str_digits"):
        autkit.find_code_automorphisms(checks, kind="classical", backend="traces")
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    try:
        result = autkit.find_code_automorphisms(checks, kind="classical", backend="traces")
        assert result["automorphisms"]["order"] == str(math.factorial(1600))
    finally:
        sys.set_int_max_str_digits(limit)


def test_order_text_helpers_accept_exactly_the_digit_limit() -> None:
    """An order with exactly the limit's digit count converts; one more digit raises the clear error."""
    from autkit.automorphism.leon_compat import order_from_text, order_to_text
    from autkit.automorphism.result_normalization import _order_int

    limit = sys.get_int_max_str_digits()
    at_limit = 10 ** (limit - 1)
    assert order_from_text(order_to_text(at_limit)) == at_limit == _order_int("1" + "0" * (limit - 1))
    for convert, value in (
        (order_to_text, 10**limit),
        (order_from_text, "1" + "0" * limit),
        (_order_int, "1" + "0" * limit),
    ):
        with pytest.raises(ValueError, match="set_int_max_str_digits"):
            convert(value)


# --- traces and nauty: one support graph, two nauty routines --------------------------------------

_FIVE_QUBIT = np.array(
    [
        [1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
    ],
    dtype=np.int8,
)
_GRAPH_PANEL = {
    "hamming": ("classical", _HAMMING74),
    "golay": ("classical", corpus("eqr/n24_k12_d8")["h"]),
    "steane": ("css", steane()),
    "shor": ("css", shor()),
    "toric3": ("css", toric()),
    "qgpu24": ("css", _qgpu("24_8_3")),
    "five-qubit": ("qpcm", {"stabilizers": _FIVE_QUBIT}),
}


@pytest.mark.parametrize("feed", ["none", "random-ge", "stern"])
@pytest.mark.parametrize("name", sorted(_GRAPH_PANEL))
def test_nauty_and_traces_return_the_same_certified_group(name, feed):
    kind, code = _GRAPH_PANEL[name]
    results = {
        backend: autkit.find_code_automorphisms(
            code, kind=kind, backend=backend, low_weight_method=feed, seed=1, threads=1
        )
        for backend in ("traces", "nauty", "desauto")
    }
    blocks = {backend: result["automorphisms"] for backend, result in results.items()}
    assert results["nauty"]["raw"]["method"] == "nauty-dense"
    assert results["traces"]["raw"]["method"] == "nauty-traces"
    assert blocks["nauty"]["order"] == blocks["traces"]["order"] == blocks["desauto"]["order"]
    assert blocks["nauty"]["group_scope"] == blocks["traces"]["group_scope"]
    assert blocks["nauty"]["validated"] is True
    if feed != "none":
        assert blocks["nauty"]["group_scope"] == "full-code-group"


@pytest.mark.parametrize(
    ("kwargs", "native", "order"),
    [
        ({"low_weight_method": "random-ge"}, True, "168"),
        ({"low_weight_method": "stern"}, False, "168"),
        # The defining rows alone are preserved by a smaller group.
        ({"low_weight_method": "none"}, True, "6"),
    ],
    ids=("random-ge", "stern", "supplied-rows"),
)
def test_graph_lanes_take_the_invariant_rows_in_process(monkeypatch, kwargs, native, order) -> None:
    """The codeword stage hands its verified rows to the graph build; no dump file is written."""
    from autkit.bindings import _transport

    captured_argv: list[list[str]] = []
    real_capture = _transport.run_native_low_weight_nanobind

    def capture(*args, **kw):
        captured_argv.append(list(kw["argv"]))
        return real_capture(*args, **kw)

    def refuse_dump_run(*_args, **_kw):
        raise AssertionError("the graph lane ran the dump-writing native call")

    monkeypatch.setattr(_transport, "run_native_low_weight_nanobind", capture)
    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", refuse_dump_run)
    payload = graph_finder.find_graph_automorphisms(
        hamming_generator(), nauty_mode="traces", seed=7, threads=1, **kwargs
    )
    assert str(payload["order"]) == order
    assert bool(captured_argv) is native
    assert all("--dump-vectors" not in argv for argv in captured_argv)


def test_rowspace_stabilizer_recovers_alternating_subgroup_and_high_rank_nonspanning_feeds() -> None:
    """`rowspace_stabilizer` finds A_3 inside S_3 = <(0 1), (1 2)> and solves rank > 28 non-spanning feeds."""
    from autkit._finder.group_intersection import rowspace_stabilizer
    from autkit._linalg.gf2_rref import gf2_rref_basis
    from autkit._linalg.packing import pack_rows

    # Block-circulant code on 6 columns: 3-cycles on pairs (0,1)->(2,3)->(4,5) preserve C, pair swaps do not.
    c6 = np.array(
        [
            [1, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 1],
            [0, 1, 0, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    basis6, pivots6 = gf2_rref_basis(c6)
    # Two reflections of order 2 generating S_3 on the 3 pairs, neither preserving C, whose product is the 3-cycle:
    s3_reflections = [
        [2, 3, 0, 1, 4, 5],  # swaps pair 0<->1
        [0, 1, 4, 5, 2, 3],  # swaps pair 1<->2
    ]
    rs = rowspace_stabilizer(s3_reflections, 6, packed_basis=pack_rows(basis6), pivots=pivots6)
    assert rs["method"] == "search" and rs["group_order"] == "6" and rs["order"] == "3"

    # Rank 32 (> max_exhaustive_rows=28): 16 copies of [1,1,0] (+) [0,1,1] (48 columns, rank 32).
    block = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    checks = np.kron(np.eye(16, dtype=np.int8), block)
    # Non-spanning invariant row: [1,0,1] on block 0 (Stab swap(0,2) preserves C) and [1,1,1] on blocks 1..15,
    # plus asymmetry breaking block 0's third bit in C so Stab(V) is strictly larger than Aut(C) ∩ Stab(V).
    checks_asym = checks.copy()
    checks_asym[0] = 0
    checks_asym[0, 0] = 1  # block 0 is now <100, 011>: Aut = {id, (1,2)} of order 2, while Stab({111}) = S_3
    supplied = np.kron(np.eye(16, dtype=np.int8), np.array([[1, 1, 1]], dtype=np.int8))
    orders = {}
    for name, backend, eng in (
        ("desauto-code", "desauto", {"desauto_mode": "code"}),
        ("desauto-matrix", "desauto", {"desauto_mode": "matrix"}),
        ("traces", "traces", {}),
        ("nauty", "nauty", {}),
    ):
        res = autkit.find_code_automorphisms(
            checks_asym,
            kind="classical",
            vectors=supplied,
            backend=backend,
            decompose=False,
            engine_options=eng,
        )
        assert res["status"] == "ok" and res["automorphisms"]["validated"] is True
        orders[name] = res["automorphisms"]["order"]
    # Block 0 contributes order 2; blocks 1..15 are 15 isomorphic copies of <110, 011> (each S_3), giving 2 * 6^15 * 15!
    expected_order = str(2 * (6**15) * math.factorial(15))
    assert set(orders.values()) == {expected_order}, orders


def test_nonspanning_class_search_preserves_symmetry_when_defining_basis_breaks_it() -> None:
    """A single-class non-spanning search keeps Aut(C) ∩ Stab(C_w1) instead of collapsing to Stab(basis)."""
    # Direct sum of two [4, 2, 2] codes (<1100, 0011> has w1=2 words {1100, 0011} of rank 2) plus one weight-3 word
    # coupling them in a skewed basis whose row-set stabilizer is smaller than Aut(C).
    # Simpler: C on 6 bits = <110000, 001100, 000011, 101010> (rank 4).
    # Lightest class w1=2 is {110000, 001100, 000011} (3 rows, rank 3 < 4 -> non-spanning, zero_cols = 0!).
    # Skew the generator matrix by replacing 001100 with 111100 (weight 4) and 000011 with 110011 (weight 4)
    # so the defining basis rows do NOT have S_3 block-permutation symmetry, while C and C_w1 DO!
    skewed_basis = np.array(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 1, 1],
            [1, 0, 1, 0, 1, 0],
        ],
        dtype=np.int8,
    )
    basis_only = autkit.find_code_automorphisms(
        skewed_basis, kind="classical", backend="traces", low_weight_method="none", decompose=False
    )
    orders = {}
    for name, backend, eng in (
        ("desauto-code", "desauto", {"desauto_mode": "code"}),
        ("desauto-matrix", "desauto", {"desauto_mode": "matrix"}),
        ("traces", "traces", {}),
        ("nauty", "nauty", {}),
    ):
        res = autkit.find_code_automorphisms(
            skewed_basis,
            kind="classical",
            backend=backend,
            low_weight_method="random-ge",
            low_weight_class_count=1,
            max_exhaustive_rows=0,
            decompose=False,
            threads=1,
            seed=1,
            engine_options=eng,
        )
        assert res["status"] == "ok" and res["automorphisms"]["validated"] is True
        orders[name] = int(res["automorphisms"]["order"])
    # Aut(C) has order 48 = 2^3 * 3! (independent pair swaps + S_3 permuting the 3 pairs),
    # strictly larger than Stab(skewed_basis)!
    assert set(orders.values()) == {48}
    assert int(basis_only["automorphisms"]["order"]) < 48
