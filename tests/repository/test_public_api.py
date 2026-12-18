"""Public package surface: CLI, method names, defaults, optional imports, native stubs, config models, install."""

from __future__ import annotations

import ast
import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import CODE_422, CODE_422_TEXT
from _optional_import_blocker import OptionalImportBlocker
from _test_paths import ROOT

import autkit
import autkit.quantum.css_logical as css_logical
from autkit._native_modules import NATIVE_EXTENSION_NAMES
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import desauto, native_runtime
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.bindings import _runtime
from autkit.bindings._runtime import StaleNativeExtensionError, call_native_extension
from autkit.console import cli, doctor
from autkit.low_weight.method_params import canonicalize_method_params
from autkit.low_weight.stern_ge_low_weight import is_stern_ge_mode
from autkit.runtime import install_paths
from autkit.runtime._optional_imports import optional_module, optional_native_package_module

_H = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=np.uint8)
_ENGINE_PREFIXES = (
    "('autkit.automorphism', 'autkit.logical', 'autkit.quantum', 'autkit._automorphism_native', 'autkit._graph_')"
)


# CLI and import surface
def test_console_dispatches_a_backend_run(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    matrix = tmp_path / "hamming.npy"
    np.save(matrix, np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1, 1]], dtype=np.int8))
    argv = ["automorphisms", "--code", str(matrix), "--kind", "classical", "--backend", "traces", "--threads", "1"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["engine"]["name"] == "traces"


def test_console_exits_nonzero_for_a_failed_automorphism_search(capsys: pytest.CaptureFixture[str]) -> None:
    """A `failed` result exits 1, as `autkit gates` does, so a shell pipeline does not accept it."""
    argv = ["automorphisms", "--code", "1011\n0111", "--kind", "classical", "--backend", "traces", "--threads", "1"]
    assert cli.main([*argv, "--engine-options", '{"capture_generators": false}']) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_console_reports_an_unestablished_completion_in_one_line(monkeypatch, capsys) -> None:
    """`--completion-mode required` that cannot prove its classes exits 1 with a message, not a traceback."""
    from autkit.low_weight.exceptions import CompletionNotEstablishedError

    def unproved(_argv):
        raise CompletionNotEstablishedError("completion unproved", stop_reason="rank", completion_mode="required")

    monkeypatch.setattr(cli, "_load", lambda _module: unproved)
    assert cli.main(["automorphisms", "--completion-mode", "required"]) == 1
    assert capsys.readouterr().err.strip() == "autkit automorphisms: error: completion unproved"


def test_low_weight_params_help_examples_validate(monkeypatch, capsys) -> None:
    """Every `--low-weight-params` example in the help is valid for the method it names, the default included."""
    import re

    from autkit.low_weight.method_params import validate_method_params

    monkeypatch.setenv("COLUMNS", "1000")  # the help of each option on one line
    with pytest.raises(SystemExit):
        cli.main(["automorphisms", "--help"])
    lines = capsys.readouterr().out.splitlines()
    line = lines[next(i for i, text in enumerate(lines) if text.strip().startswith("--low-weight-params")) + 1]
    examples = re.findall(r"'(\{[^']*\})' \(([\w-]+)\)", line)
    assert {method for _example, method in examples} == {"random-ge", "stern"}
    for example, method in examples:
        validate_method_params(method, json.loads(example))


def test_console_reports_a_refused_sampler_request_as_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    # Refused when the plan is made, in public option names: no traceback, exit status 2.
    argv = ["automorphisms", "--hx", "1111", "--hz", "1111", "--max-exhaustive-rows", "0"]
    argv += ["--low-weight-params", '{"uniqueTarget": 5, "uniqueTargetWeight": 2}', "--engine-options"]
    argv += ['{"certify": false}']
    assert cli.main(argv) == 2
    assert "low_weight_params['uniqueTarget'] on random-GE needs find_low_weight_codewords" in capsys.readouterr().err


def test_console_reports_an_invalid_gate_search_option_as_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["gates", "--hx", "1111", "--hz", "1111", "--engine-options", '{"bogus": 1}']) == 2
    assert "['bogus']" in capsys.readouterr().err


def test_console_rejects_an_unknown_gate_family(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["gates", "--hx", "1111", "--hz", "1111", "--families", "nonexistent"]) == 2
    assert "unknown families entry 'nonexistent'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "script",
    (
        f"import sys, autkit\nblocked = [n for n in sys.modules if n.startswith({_ENGINE_PREFIXES})]\n"
        "assert blocked == [], blocked",
        "import autkit.logical.gate_export; import autkit.console.gates",
        "import autkit.console.gates; from autkit.quantum.two_block_gates import two_block_gates",
    ),
    ids=("root-import-is-lazy", "exporter-first", "cli-first"),
)
def test_import_orders_are_lazy_and_cycle_free(script: str) -> None:
    subprocess.run([sys.executable, "-c", script], check=True)


# Selectors are exact: only the canonical spelling is accepted.
@pytest.mark.parametrize(
    "spelling", ("STERN", " stern ", "RANDOM-GE", " random-ge ", "auto", " AUTO ", "DESAUTO", "TRACES", "NONE")
)
def test_selectors_accept_only_their_canonical_spelling(spelling: str) -> None:
    assert not is_stern_ge_mode(spelling)
    with pytest.raises(ValueError):
        desauto._resolve_backend_policy(spelling)
    with pytest.raises(ValueError):
        autkit.find_code_automorphisms(CODE_422, kind="css", backend=spelling)


# Unknown names get the one generic error listing the choices.
@pytest.mark.parametrize(
    "name",
    ("not-a-method", "random_ge", "RANDOM GE", "auto", "heuristic"),
)
def test_unknown_low_weight_methods_get_the_generic_error(name: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        af.find_low_weight_codewords(_H, low_weight_method=name, trials=8, threads=1)
    assert str(exc_info.value) == (
        f"unknown low_weight_method {name!r}; choose one of: {', '.join(af.LOW_WEIGHT_METHOD_CHOICES)}"
    )
    assert not is_stern_ge_mode(name)


# Optional dependencies: absent modules are None, broken installs are loud
def test_optional_module_returns_none_only_when_absent(tmp_path, monkeypatch) -> None:
    assert optional_module("_autkit_missing_optional_dependency_for_test") is None
    broken = tmp_path / "broken_optional_module"
    broken.mkdir()
    (broken / "__init__.py").write_text("import missing_dependency_inside_optional_module\n", encoding="utf-8")
    native = tmp_path / "broken_native_module"
    native.mkdir()
    (native / "__init__.py").write_text("raise ImportError('bad native ABI')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="missing_dependency_inside_optional_module"):
        optional_module("broken_optional_module")
    with pytest.warns(RuntimeWarning, match="bad native ABI"):
        assert optional_native_package_module(None, "broken_native_module") is None


def test_default_modules_import_without_optional_extras() -> None:
    # A fresh interpreter: evicting and re-importing modules in this process
    # would leave other modules bound to orphaned copies.
    modules = (
        "autkit.console.gates",
        "autkit.logical.gate_export",
        "autkit.quantum.embedded_codes",
        "autkit.quantum.two_block_gates",
        "autkit.console.doctor",
    )
    script = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        "from _optional_import_blocker import OptionalImportBlocker\n"
        "OptionalImportBlocker().__enter__()\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_gates_run_and_export_without_optional_extras(tmp_path: Path) -> None:
    try:
        with OptionalImportBlocker():
            result = autkit.find_code_gates(CODE_422_TEXT, families=("diagonal", "fold"), out_dir=tmp_path, threads=1)
    except RuntimeError as exc:
        if "Cannot find a working desauto" in str(exc) or "missing required native helper" in str(exc):
            pytest.skip(str(exc))
        raise
    assert result["status"] == "ok" and result["gates"]["diagonal"]["count"] > 0
    assert (tmp_path / "gates" / "diagonal" / "gate_000_logical.qasm").exists()


# Native extension boundary: `.pyi` stubs match nanobind, stale builds are named
def _stub_param_names(pyi_path: Path, func_name: str) -> list[str]:
    for node in ast.parse(pyi_path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            args = node.args
            # A keyword-only marker appears in the nanobind docline as "*", so it is compared too.
            marker = ["*"] if args.kwonlyargs and args.vararg is None else []
            return [arg.arg for arg in (*args.posonlyargs, *args.args)] + marker + [arg.arg for arg in args.kwonlyargs]
    raise AssertionError(f"{func_name} not found in {pyi_path.name}")


def _nanobind_param_names(function: object) -> list[str]:
    """Extract top-level parameter names from a nanobind signature docline."""
    signature = (getattr(function, "__doc__", "") or "").splitlines()[0]
    start = signature.index("(") + 1
    depth = 0
    fields: list[str] = []
    field_start = start
    for index, char in enumerate(signature[start:], start=start):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if char == ")" and depth == 0:
                fields.append(signature[field_start:index])
                break
            depth -= 1
        elif char == "," and depth == 0:
            fields.append(signature[field_start:index])
            field_start = index + 1
    return [field.split(":", 1)[0].strip() for field in fields if field.strip()]


@pytest.mark.parametrize("module_name", [f"autkit.{name}" for name in NATIVE_EXTENSION_NAMES])
def test_native_pyi_stubs_match_nanobind_signatures(module_name: str) -> None:
    """Every function a native ``.pyi`` declares exists at runtime with the same parameters, and vice versa."""
    module = importlib.import_module(module_name)
    stub_path = Path(module.__file__).parent / f"{module_name.rsplit('.', 1)[-1]}.pyi"
    tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    # An overloaded function is declared more than once.
    names = sorted({node.name for node in tree.body if isinstance(node, ast.FunctionDef)})
    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    exported = sorted(name for name in dir(module) if not name.startswith("__") and callable(getattr(module, name)))
    assert names and sorted(names + classes) == exported
    for name in names:
        runtime = _nanobind_param_names(getattr(module, name))
        stub = _stub_param_names(stub_path, name)
        assert stub == runtime, f"{module_name}.{name}: .pyi params {stub} != runtime {runtime}"
        if module_name == "autkit._stern_ge_lw_native" and name.startswith("run_stern_ge_low_weight"):
            assert "include_basis_rows" in stub, f"{name}: every Stern transport must expose basis-row control"


def test_stale_extension_guard_names_only_signature_mismatches() -> None:
    def native(matrix, *, seed: int = 0):
        return ("ok", int(seed), matrix.shape)

    assert call_native_extension(native, np.zeros((2, 3)), extension_name="autkit._x", seed=5) == ("ok", 5, (2, 3))

    def buggy(matrix):
        raise TypeError("unsupported operand type(s) for +: 'int' and 'str'")

    with pytest.raises(TypeError, match="unsupported operand") as excinfo:
        call_native_extension(buggy, None, extension_name="autkit._x")
    assert not isinstance(excinfo.value, StaleNativeExtensionError)

    def stale(matrix, **kwargs):
        raise TypeError("run_stern_ge_low_weight_packed(): incompatible function arguments. ...")

    with pytest.raises(StaleNativeExtensionError, match=r"stale.*`make -C \S+ PYTHON=\S+`") as excinfo:
        call_native_extension(stale, np.zeros((1, 1)), extension_name="autkit._stern_ge_lw_native", bad_kwarg=1)
    assert isinstance(excinfo.value, TypeError)
    assert isinstance(excinfo.value.__cause__, TypeError)
    assert "call-site bug" in str(excinfo.value)
    # A bad call against the current extension raises the same native message.
    module = pytest.importorskip("autkit._stern_ge_lw_native")
    with pytest.raises(StaleNativeExtensionError):
        call_native_extension(module.run_stern_ge_low_weight_packed, None, extension_name="autkit._stern_ge_lw_native")


def test_method_params_canonicalize_to_exact_spellings() -> None:
    stern = canonicalize_method_params(
        "stern", {"pqFeasibilityBound": 2, "weightMetric": "block-support", "weightFloor": 2, "weightCeiling": 4}
    )
    assert stern == {"pqFeasibilityBound": 2.0, "weightMetric": "block-support", "weightFloor": 2, "weightCeiling": 4}
    assert canonicalize_method_params("random-ge", {"uniqueTarget": 0, "geUpdate": "cc1"}) == {
        "uniqueTarget": 0,
        "geUpdate": "cc1",
    }
    with pytest.raises(ValueError):
        canonicalize_method_params("stern", {"weightFloor": 4, "weightCeiling": 3})
    # A zero ceiling is unbounded, so any floor is compatible with it.
    assert canonicalize_method_params("stern", {"weightFloor": 4, "weightCeiling": 0}) == {
        "weightFloor": 4,
        "weightCeiling": 0,
    }


# Installation: source-tree discovery, doctor readiness, out-of-tree CLIs, cleanup script
def _write_source_tree(root: Path) -> None:
    files = {
        "Makefile": "bootstrap:\n\t@true\n",
        "src/cpp/core/desauto/automorphisms.cpp": "// test\n",
        "third_party/leon/src/Makefile": "all:\n\t@true\n",
        "scripts/build_leon.sh": "#!/bin/sh\nexit 0\n",
    }
    (root / "src" / "cpp" / "cli").mkdir(parents=True)
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")


def test_checkout_root_follows_the_package_location(tmp_path, monkeypatch) -> None:
    root = tmp_path / "repo"
    _write_source_tree(root)
    monkeypatch.chdir(root)
    assert Path(str(install_paths.checkout_root(root / "src" / "autkit"))).resolve() == root.resolve()
    # An installed package is never resolved through the working directory.
    assert install_paths.checkout_root(tmp_path / "site-packages" / "autkit") is None
    missing = install_paths.missing_source_tree_entries(tmp_path)
    assert {"Makefile", "src/cpp/core/desauto/automorphisms.cpp", "scripts/build_leon.sh"} <= set(missing)


def test_minimal_doctor_report_is_ready_and_consistent_with_the_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = doctor.build_install_report(smoke_desauto=False)
    assert report["profile"] == "minimal"
    assert report["ready"] is True
    assert report["exact_backend"]["smoke_status"] == "not_run"
    native = {str(item["name"]): bool(item["ok"]) for item in report["native_extensions"]}
    assert native["_automorphism_native"] is native_runtime._automorphism_native_extension_available()
    assert native["_graph_aut_native"] is (getattr(gab, "_graph_aut_nb", None) is not None)
    assert native["_css_logical_comm_native"] is css_logical._css_logical_comm_extension_available()
    monkeypatch.setattr(_runtime, "PACKAGE_BIN_DIR", str(tmp_path / "missing_bin"))
    assert doctor._default_profile() == "minimal"
    packaged_bin = tmp_path / "_bin"
    packaged_bin.mkdir()
    monkeypatch.setattr(_runtime, "PACKAGE_BIN_DIR", str(packaged_bin))
    assert doctor._default_profile() == "development"


def test_failed_desauto_smoke_makes_the_exact_profile_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="requires profile"):
        doctor.build_install_report(profile="minimal", smoke_desauto=True)
    failed = {"ok": False, "smoke_ok": False, "smoke_status": "failed", "resolved": "", "note": "x", "smoke_note": "x"}
    monkeypatch.setattr(doctor, "_desauto_resolution_status", lambda **_kwargs: failed)
    report = doctor.build_install_report(profile="development", smoke_desauto=True)
    assert report["ready"] is False
    assert "desauto.smoke" in report["profiles"]["development"]["missing"]


def _write_matrix_txt(path: Path, rows: list[list[int]]) -> None:
    lines = [f"{len(rows)} {len(rows[0])}"] + [" ".join(map(str, row)) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _last_json(stdout: str) -> dict:
    lines = [line.strip() for line in stdout.splitlines() if line.strip().startswith("{")]
    assert lines, stdout
    return json.loads(lines[-1])


def test_native_clis_run_from_outside_the_repository(tmp_path: Path) -> None:
    automorphisms_bin = Path(_runtime.resolve_cmd_path("automorphisms"))
    if not automorphisms_bin.exists():
        pytest.skip("the automorphisms helper is not built")
    x_path = tmp_path / "X.txt"
    _write_matrix_txt(x_path, [[1, 0, 1, 1], [0, 1, 1, 0]])

    def run(*argv: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*argv, "--threads", "1"], cwd=tmp_path, capture_output=True, text=True)

    classical = run(str(automorphisms_bin), "--matrix", str(x_path), "--backend", "desauto")
    assert classical.returncode == 0, classical.stderr
    assert _last_json(classical.stdout)["status"] == "ok"
    # The Desauto scratch defaults to the system temporary directory: nothing lands in the working directory.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["X.txt"]

    # Relative helper paths are taken literally and never replaced by the repo defaults.
    relative = run(
        str(automorphisms_bin),
        "--matrix",
        str(x_path),
        "--backend",
        "desauto",
        "--desauto",
        "./third_party/leon/desauto",
    )
    assert relative.returncode != 0
    assert "./third_party/leon/desauto" in relative.stdout + relative.stderr


_PRUNE_SCRIPT = ROOT / "scripts" / "prune_local_artifacts.sh"


def _install_prune_script(root: Path) -> Path:
    (root / "scripts").mkdir()
    script = root / "scripts" / _PRUNE_SCRIPT.name
    shutil.copy2(_PRUNE_SCRIPT, script)
    script.chmod(0o755)
    return script


@pytest.mark.parametrize(
    ("relative", "flags", "kept"),
    [
        ("build/sentinel.txt", (), False),
        ("benchmarking/runs/sentinel.csv", (), True),
        ("benchmarking/runs/sentinel.csv", ("--prune-benchmark-outputs",), False),
    ],
)
def test_prune_script_flags_select_what_is_removed(
    tmp_path: Path, relative: str, flags: tuple[str, ...], kept: bool
) -> None:
    script = _install_prune_script(tmp_path)
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_text("x", encoding="utf-8")
    subprocess.run([str(script), *flags], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert target.exists() is kept


def test_prune_script_preserves_archive_locators_and_their_contents(tmp_path: Path) -> None:
    script = _install_prune_script(tmp_path)
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "saved.json").write_text("saved evidence")
    scratch = tmp_path / "build"
    (scratch / "nested").mkdir(parents=True)
    (scratch / "new.log").write_text("disposable")
    (scratch / "nested" / "old-run").symlink_to(archive, target_is_directory=True)
    (scratch / "unmounted-run").symlink_to(tmp_path / "unmounted", target_is_directory=True)
    (tmp_path / ".pytest_cache").symlink_to(archive, target_is_directory=True)

    subprocess.run([str(script)], cwd=tmp_path, check=True, capture_output=True, text=True)

    assert not (scratch / "new.log").exists()
    assert (scratch / "nested" / "old-run").is_symlink()
    assert (scratch / "unmounted-run").is_symlink()
    assert (tmp_path / ".pytest_cache").is_symlink()
    assert (archive / "saved.json").read_text() == "saved evidence"


def test_every_test_node_named_in_a_workflow_exists() -> None:
    import re

    nodes = set()
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        nodes.update(re.findall(r"(tests/[\w/]+\.py)::(\w+)", workflow.read_text(encoding="utf-8")))
    assert nodes
    for path, name in sorted(nodes):
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert name in defined, f"{path}::{name} is named in a workflow but not defined"


def test_every_dotted_autkit_reference_in_the_docs_resolves() -> None:
    """Each backticked `autkit.x.y` in the package and the docs names a real module or attribute."""
    import re

    sources = [*(ROOT / "src" / "autkit").rglob("*.py"), *(ROOT / "src" / "autkit").rglob("*.pyi")]
    tracked = [str(path.relative_to(ROOT)) for path in (*sources, *(ROOT / "docs").rglob("*.md"), ROOT / "README.md")]
    pattern = re.compile(r"`(autkit(?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
    unresolved: dict[str, str] = {}
    for relative in tracked:
        if not relative.endswith((".py", ".pyi", ".md")):
            continue
        for match in pattern.finditer((ROOT / relative).read_text(encoding="utf-8")):
            parts = match.group(1).split(".")
            for split in range(len(parts), 0, -1):
                try:
                    target: object = importlib.import_module(".".join(parts[:split]))
                except ImportError:
                    continue
                missing = object()
                for attribute in parts[split:]:
                    fields = getattr(target, "__dataclass_fields__", {})
                    target = fields[attribute] if attribute in fields else getattr(target, attribute, missing)
                    if target is missing:
                        unresolved[match.group(1)] = relative
                        break
                break
    assert unresolved == {}


@pytest.mark.parametrize("name", NATIVE_EXTENSION_NAMES)
def test_every_native_extension_is_built_and_redirected_by_the_sanitizer(name: str) -> None:
    """The Makefile builds each extension, and the sanitizer build writes its own copy, never the release one."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    script = (ROOT / "scripts" / "sanitize_native.sh").read_text(encoding="utf-8")
    assert f"src/autkit/{name}$(PY_EXT_SUFFIX)" in makefile
    redirected = re.findall(r"([A-Z_]+_NB_EXT):(_[a-z_]+_native)", script)
    assert name in {module for _variable, module in redirected}


@pytest.mark.parametrize("command", ["automorphisms", "gates"])
def test_console_reports_an_option_of_the_wrong_type_as_a_usage_error(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # The library raises TypeError for it; the console printed its traceback and exited 1.
    assert cli.main([command, "--hx", "1111", "--hz", "1111", "--engine-options", '{"certify": 1}']) == 2
    err = capsys.readouterr().err
    assert "engine option 'certify' must be a bool" in err and "Traceback" not in err
