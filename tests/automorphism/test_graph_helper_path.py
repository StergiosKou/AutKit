"""Helpers run alike: one group stop at the deadline, and one recorded smoke check before a timed call."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import signal
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

import autkit
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.automorphism import native_runtime
from autkit.bindings import _runtime as binding_runtime
from autkit.bindings import _transport
from autkit.runtime.deadline import DeadlineExceeded, call_deadline, remaining_sec

# The [[4,2,2]] code as stabilizer rows.
CODE_422 = ([[1, 1, 1, 1]], [[1, 1, 1, 1]])


def _group_is_gone(pgid: int, within: float = 2.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.01)
    return False


def test_the_graph_helper_killed_at_a_deadline_leaves_no_process(monkeypatch, tmp_path: Path) -> None:
    if not _transport._InvocationOwnership.tracking_available():
        pytest.skip("bounded process ownership tracking is unavailable")
    # A stand-in graph_aut that starts a child in its own group and then outlives any deadline.
    helper = tmp_path / "graph_aut"
    helper.write_text(
        textwrap.dedent(
            """\
            #!/bin/sh
            sleep 60 &
            sleep 60
            """
        ),
        encoding="utf-8",
    )
    helper.chmod(0o755)
    launched = []
    popen = _transport.subprocess.Popen

    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr(_transport.subprocess, "Popen", launch)
    started = time.monotonic()
    with pytest.raises(DeadlineExceeded), call_deadline(0.5):
        gab._run_native_graph_automorphism(
            2,
            [(0, 1)],
            [0, 0],
            backend="traces",
            mode="traces",
            graph_aut_bin=str(helper),
            capture_generators=False,
            max_generators=0,
            run_helper=True,
        )
    elapsed = time.monotonic() - started
    assert len(launched) == 1
    pgid = launched[0].pid
    gone = _group_is_gone(pgid)
    try:
        assert gone
        assert elapsed < 0.5 + 0.5
    finally:
        if not gone:
            # A live member keeps the group id from being reused, so this reaches only what the test started.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)


def test_the_graph_helper_smoke_record_is_written_once_and_reused(monkeypatch, tmp_path: Path) -> None:
    exe = gab._resolve_executable(binding_runtime.resolve_cmd_path("graph_aut"))
    if exe is None or not native_runtime._recordable_binary(exe):
        pytest.skip("the graph_aut binary is not built")
    monkeypatch.setenv("AUTKIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_CACHE", {})
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_PROBE_LOCKS", {})
    probes: list[str] = []
    real_probe = gab._graph_aut_smoke_probe

    def counting_probe(command: str, timeout_sec: float) -> tuple[bool, str]:
        probes.append(command)
        return real_probe(command, timeout_sec)

    monkeypatch.setattr(gab, "_graph_aut_smoke_probe", counting_probe)
    gab.check_graph_helper()
    record_path = tmp_path / "cache" / "helper_smoke.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record == {binding_runtime.command_cache_key(exe): "smoke=ok"}
    assert len(probes) == 1
    # The same process reuses its cached result; a fresh process (an empty cache) reuses the record.
    gab.check_graph_helper()
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_CACHE", {})
    gab.check_graph_helper()
    assert len(probes) == 1
    assert json.loads(record_path.read_text(encoding="utf-8")) == record


def test_every_helper_binary_is_smoke_checked_once_before_a_timer(monkeypatch, tmp_path: Path) -> None:
    built = [
        name
        for name in native_runtime.HELPER_BINARIES
        if gab._resolve_executable(binding_runtime.resolve_cmd_path(name)) is not None
    ]
    if not built:
        pytest.skip("no helper binary is built")
    monkeypatch.setenv("AUTKIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_CACHE", {})
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_PROBE_LOCKS", {})
    record_path = tmp_path / "cache" / "helper_smoke.json"
    # Without a timer nothing is checked.
    native_runtime.check_helpers_before_timer(None, native_runtime.HELPER_BINARIES)
    assert not record_path.exists()
    native_runtime.check_helpers_before_timer(5.0, native_runtime.HELPER_BINARIES, tmp_dir=str(tmp_path))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for name in built:
        if name == "desauto":
            continue  # Desauto's entry point is a wrapper script; the Desauto resolver checks its candidates
        resolved = os.path.realpath(binding_runtime.resolve_cmd_path(name))
        assert record.get(binding_runtime.command_cache_key(resolved)) == "smoke=ok", name
    with pytest.raises(ValueError, match="unknown helper"):
        native_runtime.check_helpers_before_timer(5.0, ("not-a-helper",))


_AUT_HELPERS = ("automorphisms", "desauto", "graph_aut")


@pytest.mark.parametrize(
    ("module", "call", "expected"),
    [
        (
            "autkit.api",
            lambda: autkit.find_code_automorphisms(np.eye(2, dtype=np.int8), kind="classical", timeout_sec=5),
            _AUT_HELPERS,
        ),
        (
            "autkit.api",
            lambda: autkit.find_code_automorphisms(
                np.eye(2, dtype=np.int8), kind="classical", backend="traces", timeout_sec=5
            ),
            ("graph_aut",),
        ),
        (
            "autkit.api",
            lambda: autkit.find_code_gates(CODE_422, families=("fold",), timeout_sec=5),
            _AUT_HELPERS,
        ),
        (
            "autkit.api",
            lambda: autkit.find_code_gates(CODE_422, families=("diagonal",), timeout_sec=5),
            ("css_logical_diag", "css_logical_comm"),
        ),
        (
            "autkit.api",
            lambda: autkit.find_code_isomorphism(np.eye(2, dtype=np.int8), np.eye(2, dtype=np.int8), timeout_sec=5),
            ("desauto",),
        ),
        ("autkit.logical.membership", lambda: autkit.find_logical_group(CODE_422, timeout_sec=5), _AUT_HELPERS),
        (
            "autkit.logical.membership",
            lambda: autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", group="transversal", timeout_sec=5),
            _AUT_HELPERS,
        ),
        (
            "autkit.logical.membership",
            lambda: autkit.logical_gate_membership(CODE_422, "T[0]", group="transversal", timeout_sec=5),
            ("css_logical_comm",),
        ),
    ],
    ids=[
        "automorphisms-desauto",
        "automorphisms-traces",
        "gates-fold",
        "gates-diagonal",
        "isomorphism",
        "logical-group",
        "membership-clifford",
        "membership-diagonal",
    ],
)
def test_each_timed_entry_point_checks_its_helpers_inside_its_timer(monkeypatch, module, call, expected) -> None:
    seen: list[tuple[tuple[str, ...], object]] = []

    def record(timeout_sec, helpers, **_kwargs):
        seen.append((tuple(helpers), remaining_sec()))

    monkeypatch.setattr(importlib.import_module(module), "check_helpers_before_timer", record)
    call()
    # Once, and charged to the call's own 5 s timer, which is already running.
    assert [helpers for helpers, _left in seen] == [expected]
    assert seen[0][1] is not None and 0.0 < float(seen[0][1]) <= 5.0
