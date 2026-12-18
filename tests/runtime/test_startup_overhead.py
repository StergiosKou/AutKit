"""First-call overhead: the Desauto smoke check runs only when Leon can run up front, and a passed check is recorded
on disk for fresh processes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from _test_paths import ROOT

from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import native_runtime

_NATIVEBIN = ROOT / "third_party" / "leon" / "desauto.nativebin"
requires_leon = pytest.mark.skipif(not os.access(_NATIVEBIN, os.X_OK), reason="Leon desauto not built")


@pytest.fixture
def fresh_health(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A private record directory and empty in-memory health caches."""
    record_dir = tmp_path / "cache"
    monkeypatch.setenv("AUTKIT_CACHE_DIR", str(record_dir))
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_CACHE", {})
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_PROBE_LOCKS", {})
    return record_dir


def _count_probes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real = native_runtime._run_captured_process

    def counting(cmd, **kwargs):
        calls.append(str(cmd[0]))
        return real(cmd, **kwargs)

    monkeypatch.setattr(native_runtime, "_run_captured_process", counting)
    return calls


@requires_leon
def test_a_passed_check_is_recorded_and_skipped_in_a_fresh_process(
    fresh_health: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = tmp_path / "desauto.nativebin"
    shutil.copy2(_NATIVEBIN, binary)
    probes = _count_probes(monkeypatch)
    assert native_runtime._desauto_smoke_path(str(binary), tmp_dir=str(tmp_path)) == (True, "smoke=ok")
    assert len(probes) == 1
    record = json.loads((fresh_health / "helper_smoke.json").read_text(encoding="utf-8"))
    assert list(record.values()) == ["smoke=ok"]
    # A fresh process (empty in-memory cache) reads the record instead of probing.
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_CACHE", {})
    assert native_runtime._desauto_smoke_path(str(binary), tmp_dir=str(tmp_path)) == (True, "smoke=ok (recorded)")
    assert len(probes) == 1
    # A rebuilt binary (new modification time) is checked again.
    monkeypatch.setattr(native_runtime, "_HELPER_HEALTH_CACHE", {})
    stat = binary.stat()
    os.utime(binary, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert native_runtime._desauto_smoke_path(str(binary), tmp_dir=str(tmp_path)) == (True, "smoke=ok")
    assert len(probes) == 2


@requires_leon
def test_an_unreadable_record_falls_back_to_the_check(
    fresh_health: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fresh_health.mkdir(parents=True)
    (fresh_health / "helper_smoke.json").write_text("{not json", encoding="utf-8")
    probes = _count_probes(monkeypatch)
    assert native_runtime._desauto_smoke_path(str(_NATIVEBIN), tmp_dir=str(tmp_path))[0] is True
    assert len(probes) == 1


@requires_leon
def test_failures_and_scripts_are_never_recorded(
    fresh_health: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failing = tmp_path / "desauto.nativebin"
    shutil.copy2(_NATIVEBIN, failing)
    real = native_runtime._run_captured_process

    def failed_run(cmd, **kwargs):
        if str(cmd[0]) == str(failing):
            return subprocess.CompletedProcess(list(cmd), 1, "", "Error: broken build")
        return real(cmd, **kwargs)

    monkeypatch.setattr(native_runtime, "_run_captured_process", failed_run)
    assert native_runtime._desauto_smoke_path(str(failing), tmp_dir=str(tmp_path))[0] is False
    script = tmp_path / "desauto-wrapper"
    script.write_text(f'#!/bin/sh\nexec {_NATIVEBIN} "$@"\n', encoding="utf-8")
    script.chmod(0o755)
    native_runtime._desauto_smoke_path(str(script), tmp_dir=str(tmp_path))
    assert not (fresh_health / "helper_smoke.json").exists()


_CHILD_CPU = textwrap.dedent(
    """
    import json, resource, sys
    import numpy as np
    import autkit
    from autkit.automorphism import automorphism_finder as af
    if sys.argv[1] == "steane":
        hx = np.array([[0,0,0,1,1,1,1],[0,1,1,0,0,1,1],[1,0,1,0,1,0,1]], dtype=np.int8)
        order = autkit.find_code_automorphisms({"hx": hx, "hz": hx}, kind="css")["automorphisms"]["order"]
    else:
        # S_16 outgrows the in-process solver's node budget, so Leon runs.
        order = af.find_automorphisms(np.ones((1, 16), dtype=np.int8), threads=1)["order"]
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({"order": str(order), "children": usage.ru_utime + usage.ru_stime > 0}))
    """
)


@requires_leon
@pytest.mark.parametrize(("case", "order", "children"), [("steane", "1008", False), ("leon", "20922789888000", True)])
def test_a_tiny_code_in_a_fresh_process_spawns_no_helper(tmp_path: Path, case: str, order: str, children: bool) -> None:
    """With no smoke record, Steane runs entirely in process; a code the in-process solver declines reaches Leon."""
    env = dict(os.environ, AUTKIT_CACHE_DIR=str(tmp_path / "empty-cache"), PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_CPU, case], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == {"order": order, "children": children}


@requires_leon
def test_an_unchecked_binary_is_handed_back_and_the_stage_rerun_checked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The in-process solver declines S_16: the unchecked first candidate is never launched; a checked one runs."""
    launched = tmp_path / "launched"
    broken = tmp_path / "broken-desauto"
    broken.write_text(f'#!/bin/sh\ntouch "{launched}"\nexit 127\n', encoding="utf-8")
    broken.chmod(0o755)
    real = native_runtime.resolve_working_desauto_path
    asked: list[bool] = []

    def resolve(desauto_path=None, *, tmp_dir=None, smoke=True):
        asked.append(smoke)
        return (str(broken), "not smoke-tested") if not smoke else real(desauto_path, tmp_dir=tmp_dir)

    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", resolve)
    # No selection checked by an earlier test stands in for the unchecked candidate.
    monkeypatch.setattr(native_runtime, "known_checked_desauto_path", lambda *_args, **_kwargs: None)
    result = af.find_automorphisms(np.ones((1, 16), dtype=np.int8), threads=1, timeout_sec=None)
    assert result["order"] == "20922789888000"
    assert asked[:2] == [False, True]
    assert not launched.exists()


@requires_leon
@pytest.mark.medium
def test_a_hanging_first_candidate_is_rejected_by_the_smoke_timeout(
    fresh_health: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no deadline, a first candidate that hangs is never run by the stage: the hand-back sends it to the
    smoke check, whose timeout rejects it, and the next candidate (Leon's own build) runs the search."""
    from autkit.bindings import _runtime as binding_runtime

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    hanging = bin_dir / "desauto.nativebin"
    hanging.write_text(f'#!/bin/sh\necho "$@" >> "{calls}"\nexec sleep 600\n', encoding="utf-8")
    hanging.chmod(0o755)
    monkeypatch.setattr(binding_runtime, "NATIVE_BIN_DIR", str(bin_dir))
    monkeypatch.setattr(binding_runtime, "_RESOLVED_DESAUTO_CACHE", {})
    result = af.find_automorphisms(np.ones((1, 16), dtype=np.int8), threads=1, timeout_sec=None)
    assert result["order"] == "20922789888000"
    assert result["desauto_resolved_path"] == str(_NATIVEBIN)
    # The hanging binary saw only the smoke check (no `-q`), which its five-second timeout stopped.
    invocations = calls.read_text(encoding="utf-8").splitlines()
    assert invocations and all("-q" not in line.split() for line in invocations)
    assert native_runtime._HELPER_HEALTH_CACHE[binding_runtime.command_cache_key(str(hanging))][0] is False


@requires_leon
def test_a_checked_selection_skips_the_hand_back(fresh_health: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once a check passed, an eligible stage passes the checked binary straight on instead of handing back again."""
    from autkit.automorphism import native_stage
    from autkit.bindings import _runtime as binding_runtime

    monkeypatch.setattr(binding_runtime, "_RESOLVED_DESAUTO_CACHE", {})
    flags: list[bool] = []
    build = native_stage._build_automorphisms_argv

    def recording(**kwargs):
        flags.append(bool(kwargs.get("desauto_unchecked")))
        return build(**kwargs)

    monkeypatch.setattr(native_stage, "_build_automorphisms_argv", recording)
    for _ in range(2):
        result = af.find_automorphisms(np.ones((1, 16), dtype=np.int8), threads=1, timeout_sec=None)
        assert result["order"] == "20922789888000"
    # First call: handed back, then rerun checked. Second call: checked from the start.
    assert flags == [True, False, False]


def _random_codewords(generator: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    words: dict[bytes, np.ndarray] = {}
    while len(words) < count:
        word = rng.integers(0, 2, size=generator.shape[0]) @ generator % 2
        if word.any():
            words[word.tobytes()] = word
    return np.array(list(words.values()), dtype=np.int8)


def _gate_case(kind: str, size: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """A code with a small group (so the in-process solver does not decline on its budgets) and `rows` of its words."""
    from autkit.low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

    rng = np.random.default_rng(11)
    if kind == "classical":
        generator = np.hstack([np.eye(12, dtype=np.int8), rng.integers(0, 2, size=(12, size - 12), dtype=np.int8)])
        return generator, _random_codewords(generator, rows, rng)
    # A CSS code on `size` qubits: Z rows from the kernel [A^T | I] of the systematic X rows [I | A].
    side = rng.integers(0, 2, size=(8, size - 8), dtype=np.int8)
    hx = np.hstack([np.eye(8, dtype=np.int8), side])
    hz = rng.integers(0, 2, size=(8, size - 8)) @ np.hstack([side.T, np.eye(size - 8, dtype=np.int8)]) % 2
    symplectic = np.vstack([np.hstack([hx, np.zeros_like(hx)]), np.hstack([np.zeros_like(hz), hz])]).astype(np.int8)
    words = _random_codewords(symplectic, rows, rng)
    return np.asarray(lift_symplectic_rows_to_tripled(symplectic), dtype=np.int8), np.asarray(
        lift_symplectic_rows_to_tripled(words), dtype=np.int8
    )


@requires_leon
@pytest.mark.parametrize(
    ("kind", "size", "rows", "tb", "add_b", "in_process"),
    [
        ("classical", 40, 256, 1, None, True),
        ("classical", 40, 257, 1, None, False),
        ("classical", 256, 40, 1, None, True),
        ("classical", 257, 40, 1, None, False),
        # At tb=1 the engine adds no block rows, whatever add_b says.
        ("classical", 40, 250, 1, True, True),
        # Each of the 30 block rows counts once beside the fed rows.
        ("tripled", 30, 226, 3, None, True),
        ("tripled", 30, 227, 3, None, False),
        ("tripled", 30, 227, 3, False, True),
    ],
)
def test_the_stage_predicts_the_engines_in_process_gate(
    fresh_health: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    size: int,
    rows: int,
    tb: int,
    add_b: bool | None,
    in_process: bool,
) -> None:
    """The stage's prediction (from the limits the engine exports) is the engine's own gate: an unchecked run handed
    to the engine regardless comes back for a checked helper exactly when the prediction says Leon must run."""
    from autkit.automorphism import native_stage

    predicted: list[bool] = []
    flags: list[bool] = []
    predict, build = native_stage._leon_only_as_fallback, native_stage._build_automorphisms_argv

    def forced(*args, **kwargs):
        predicted.append(predict(*args, **kwargs))
        return True

    def recording(**kwargs):
        flags.append(bool(kwargs.get("desauto_unchecked")))
        return build(**kwargs)

    monkeypatch.setattr(native_stage, "_leon_only_as_fallback", forced)
    monkeypatch.setattr(native_stage, "_build_automorphisms_argv", recording)
    monkeypatch.setattr(native_runtime, "known_checked_desauto_path", lambda *_args, **_kwargs: None)
    matrix, vectors = _gate_case(kind, size, rows)
    result = af.find_automorphisms(matrix, vectors=vectors, tb=tb, add_b=add_b, threads=1, timeout_sec=None)
    assert result["status"] == "ok"
    assert predicted == [in_process]
    # The engine ran the solver itself ([True]) or handed the unchecked run back for a checked rerun.
    assert flags == ([True] if in_process else [True, False])


@requires_leon
def test_a_probe_cut_short_by_the_deadline_is_not_cached(
    fresh_health: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from autkit.runtime.deadline import DeadlineExceeded

    hanging = tmp_path / "desauto.nativebin"
    hanging.write_text("#!/bin/sh\nexec sleep 600\n", encoding="utf-8")
    hanging.chmod(0o755)
    # The probe gets the time a helper may still take: 0.3 s, then none (the reserve reached).
    monkeypatch.setattr(native_runtime, "helper_time_left", lambda: 0.3)
    with pytest.raises(DeadlineExceeded):
        native_runtime._desauto_smoke_path(str(hanging), tmp_dir=str(tmp_path))
    assert native_runtime._HELPER_HEALTH_CACHE == {}

    def no_time_left() -> float:
        raise DeadlineExceeded("call deadline leaves no time for a helper")

    monkeypatch.setattr(native_runtime, "helper_time_left", no_time_left)
    with pytest.raises(DeadlineExceeded):
        native_runtime._desauto_smoke_path(str(hanging), tmp_dir=str(tmp_path))


@requires_leon
def test_a_binary_replaced_during_its_check_is_neither_cached_nor_recorded(
    fresh_health: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from autkit.bindings import _runtime as binding_runtime

    binary = tmp_path / "desauto.nativebin"
    shutil.copy2(_NATIVEBIN, binary)
    keys = iter(["before", "after"])
    monkeypatch.setattr(binding_runtime, "command_cache_key", lambda _path: next(keys))
    # Passed over, so the resolver moves on rather than approving what the path now names.
    assert native_runtime._desauto_smoke_path(str(binary), tmp_dir=str(tmp_path)) == (
        False,
        "changed during the smoke check",
    )
    assert native_runtime._HELPER_HEALTH_CACHE == {}
    assert not (fresh_health / "helper_smoke.json").exists()


_CHILD_MODULES = textwrap.dedent(
    """
    import json, sys
    mode = sys.argv[1]
    if mode == "call":
        import numpy as np
    base = set(sys.modules)
    if mode.startswith("help"):
        from autkit.console import cli
        argv = {"help": ["--help"], "help-automorphisms": ["automorphisms", "--help"], "help-gates": ["gates", "--help"]}[mode]
        try:
            cli.main(argv)
        except SystemExit:
            pass
    else:
        import autkit
        hx = np.array([[0,0,0,1,1,1,1],[0,1,1,0,0,1,1],[1,0,1,0,1,0,1]], dtype=np.int8)
        autkit.find_code_automorphisms(hx, kind="classical")
    print(json.dumps(sorted(set(sys.modules) - base)))
    """
)


def _modules_loaded(mode: str, tmp_path: Path) -> set[str]:
    """The modules a fresh process loads, beyond numpy and the interpreter, for one scripted action."""
    env = dict(os.environ, AUTKIT_CACHE_DIR=str(tmp_path / "cache"), PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_MODULES, mode], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    return set(json.loads(proc.stdout.strip().splitlines()[-1]))


@pytest.mark.parametrize("mode", ["help", "help-automorphisms", "help-gates"])
def test_help_loads_no_engine(tmp_path: Path, mode: str) -> None:
    """`autkit ... --help` reads the option vocabularies from `autkit._choices` and loads neither the engines nor numpy."""
    loaded = _modules_loaded(mode, tmp_path)
    light = ("autkit.console", "autkit._cli", "autkit._defaults", "autkit._choices", "autkit.low_weight")
    assert not {name for name in loaded if name.startswith("autkit.") and not name.startswith(light)}
    assert "numpy" not in loaded and "autkit.low_weight._low_weight_common" not in loaded


def test_a_desauto_call_loads_neither_the_graph_finder_nor_zipfile_nor_decimal(tmp_path: Path) -> None:
    """The graph finder, the packed-family reader and order-token parsing load when a call needs them."""
    loaded = _modules_loaded("call", tmp_path)
    assert "autkit.api" in loaded
    assert not loaded & {"autkit._finder.graph", "zipfile", "decimal"}


def test_the_option_vocabularies_have_one_definition() -> None:
    """The parsers' tuples are the engines' tuples, not copies."""
    from autkit import _choices
    from autkit._code_spec import _AUTOMORPHISM_KINDS
    from autkit.logical import gate_export, gates
    from autkit.low_weight import _low_weight_common as common
    from autkit.low_weight import symplectic_representation as representation

    assert common.LOW_WEIGHT_METHOD_CHOICES is _choices.LOW_WEIGHT_METHOD_CHOICES
    assert common.LOW_WEIGHT_COMPLETION_MODES is _choices.LOW_WEIGHT_COMPLETION_MODES
    assert representation.LW_SEARCH_REPRESENTATION_CHOICES is _choices.LW_SEARCH_REPRESENTATION_CHOICES
    assert _AUTOMORPHISM_KINDS is _choices.AUTOMORPHISM_KINDS
    assert gates._GATE_FAMILIES is _choices.GATE_FAMILIES
    assert gate_export.EXPORT_FORMATS is _choices.EXPORT_FORMATS
    assert gate_export.DEFAULT_EXPORT_FORMATS is _choices.DEFAULT_EXPORT_FORMATS


def test_the_graph_finder_entry_resolves_lazily_and_a_set_value_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    """`pauli_tableau._find_graph_automorphisms_impl` reads as the finder's function and honours a replacement."""
    from autkit._finder import graph
    from autkit.quantum import pauli_tableau

    assert pauli_tableau._find_graph_automorphisms_impl is graph._find_graph_automorphisms_impl
    sentinel = object()
    monkeypatch.setattr(pauli_tableau, "_find_graph_automorphisms_impl", sentinel)
    assert pauli_tableau._graph_impl() is sentinel
    with pytest.raises(AttributeError):
        pauli_tableau.no_such_attribute  # noqa: B018


def test_an_oversized_or_deeply_nested_record_falls_back_to_the_check(
    fresh_health: Path,
) -> None:
    fresh_health.mkdir(parents=True)
    record = fresh_health / "helper_smoke.json"
    record.write_text("[" * 10_000 + "]" * 10_000, encoding="utf-8")
    assert native_runtime._read_helper_smoke_record() == {}
    record.write_text(json.dumps({"k": "x" * (native_runtime._HELPER_SMOKE_RECORD_MAX_BYTES + 1)}), encoding="utf-8")
    assert native_runtime._read_helper_smoke_record() == {}
    record.write_text(json.dumps({"k": "smoke=ok"}), encoding="utf-8")
    assert native_runtime._read_helper_smoke_record() == {"k": "smoke=ok"}


def test_a_checked_selection_also_answers_later_unchecked_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After the check rejects the first candidate, an unchecked request returns the one the check chose."""
    from autkit.bindings import _runtime

    for name in ("desauto.nativebin", "desauto"):
        script = tmp_path / name
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
    monkeypatch.setattr(_runtime, "NATIVE_BIN_DIR", str(tmp_path))
    monkeypatch.setattr(_runtime, "LEON_BUILD_DIR", None)
    monkeypatch.setattr(_runtime, "_RESOLVED_DESAUTO_CACHE", {})

    def only_wrapper(path: str, *, tmp_dir: str) -> tuple[bool, str]:
        return (path.endswith("desauto"), "fake")

    first = _runtime.resolve_working_desauto_path(tmp_dir=str(tmp_path))
    assert first[0].endswith("desauto.nativebin")
    checked = _runtime.resolve_working_desauto_path(tmp_dir=str(tmp_path), smoke_path=only_wrapper)
    assert checked[0].endswith("desauto") and not checked[0].endswith("nativebin")
    assert _runtime.resolve_working_desauto_path(tmp_dir=str(tmp_path))[0] == checked[0]


def test_lazy_module_attributes_are_listed_and_a_set_value_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import graph_automorphism_backends as backends
    from autkit.quantum import pauli_tableau

    assert {"_graph_aut_nb", "_graph_build_nb", "_graph_pipeline_nb"} <= set(dir(backends))
    assert "_find_graph_automorphisms_impl" in dir(pauli_tableau)
    monkeypatch.setattr(pauli_tableau, "_find_graph_automorphisms_impl", None)
    assert pauli_tableau._graph_impl() is None
    monkeypatch.setattr(backends, "_graph_aut_nb", None)
    assert backends._graph_native("_graph_aut_nb") is None
