"""The native build bootstrap: per-profile build plans and job sizing."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
from _test_paths import ROOT

from autkit.console import bootstrap


def _write_source_tree(root: Path) -> None:
    (root / "src" / "cpp" / "core" / "desauto").mkdir(parents=True)
    (root / "third_party" / "leon" / "src").mkdir(parents=True)
    (root / "scripts").mkdir(parents=True)
    (root / "Makefile").write_text("bootstrap:\n\t@true\n", encoding="utf-8")
    (root / "src" / "cpp" / "core" / "desauto" / "automorphisms.cpp").write_text("// test\n", encoding="utf-8")
    (root / "third_party" / "leon" / "src" / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
    (root / "scripts" / "build_leon.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (root / "scripts" / "build_nauty.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")


def test_resolve_source_root_requires_native_source_tree(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="source checkout"):
        bootstrap.resolve_source_root(str(tmp_path))


def _plan(root: Path, **overrides: object) -> list[list[str]]:
    options: dict[str, object] = {
        "python_executable": "/usr/bin/python",
        "jobs": 2,
        "skip_leon": False,
        "with_nauty": True,
        "openmp": False,
        "portable": False,
        "run_doctor": True,
        "profile": "development",
    }
    return bootstrap.build_commands(root=root, **{**options, **overrides})


def test_profiles_plan_only_their_targets(tmp_path) -> None:
    root = tmp_path / "repo"
    _write_source_tree(root)
    development = _plan(root, jobs=8, openmp=True, portable=True)
    assert development[0] == [str(root / "scripts" / "build_nauty.sh"), "--jobs", "8", "--portable"]
    assert [command[-1] for command in development[1:3]] == ["build", "build-leon"]
    # Leon's own make takes the bootstrap job count, not every CPU.
    assert "LEON_BUILD_JOBS=8" in development[2]
    assert "PORTABLE=1" in development[1] and "PORTABLE=1" in development[2]
    assert development[3] == ["/usr/bin/python", "-m", "autkit.console.doctor", "--profile", "development"]

    assert _plan(tmp_path, jobs=None, profile="minimal") == [
        ["/usr/bin/python", "-m", "autkit.console.doctor", "--profile", "minimal"]
    ]


def test_an_interpreter_older_than_the_package_supports_is_refused_by_name(tmp_path, monkeypatch) -> None:
    """`make` runs the bootstrap under whatever `python` names; pip enforces the same bound for an install."""
    _write_source_tree(tmp_path)
    declared = (Path(bootstrap.__file__).parents[3] / "pyproject.toml").read_text(encoding="utf-8")
    assert f'requires-python = ">={".".join(map(str, bootstrap.MINIMUM_PYTHON))}"' in declared
    monkeypatch.setattr(bootstrap.sys, "version_info", (3, 9, 6, "final", 0))
    with pytest.raises(SystemExit, match=r"needs Python 3\.10 or newer and .* is 3\.9\.6; run make with PYTHON="):
        bootstrap.main(["--root", str(tmp_path), "--profile", "development", "--dry-run"])


def test_make_names_the_packages_it_lacks_and_the_step_that_failed(tmp_path, monkeypatch, capsys) -> None:
    _write_source_tree(tmp_path)
    argv = ["--root", str(tmp_path), "--profile", "development", "--skip-nauty", "--skip-leon", "--no-doctor"]
    # An interpreter without the build requirements stops before any step runs.
    ran: list[list[str]] = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda cmd, check: ran.append(cmd))
    monkeypatch.setattr(bootstrap.importlib.util, "find_spec", lambda name: None if name == "nanobind" else object())
    with pytest.raises(SystemExit, match=r"needs nanobind in .*-m pip install nanobind` and run make again"):
        bootstrap.main(argv)
    assert ran == []
    capsys.readouterr()
    assert bootstrap.main([*argv, "--dry-run"]) == 0  # a plan needs nothing
    # The plan says which interpreter, and which extension ABI, the build is for.
    target = f"(Python {platform.python_version()}, extensions *{sysconfig.get_config_var('EXT_SUFFIX')})"
    assert f"[autkit bootstrap] python: {sys.executable} {target}\n" in capsys.readouterr().out

    # A step that fails ends the build with one line naming it, not a traceback.
    monkeypatch.setattr(bootstrap.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda cmd, check: type("Done", (), {"returncode": 2})())
    with pytest.raises(SystemExit, match=r"this step failed \(exit 2\): make -C "):
        bootstrap.main(argv)


def _interpreter(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def _make_python(root: Path, path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """`scripts/make_python.sh ROOT` with only `env` and a PATH of `path` alone (the script needs no program)."""
    return subprocess.run(
        [shutil.which("bash") or "/bin/bash", str(ROOT / "scripts" / "make_python.sh"), str(root)],
        env={"PATH": str(path), **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_make_builds_for_the_interpreter_of_the_environment_the_package_runs_in(tmp_path: Path) -> None:
    """Without PYTHON=, `make` once built for an Anaconda `python` on PATH while the checkout's .venv ran the package."""
    root, on_path = tmp_path / "checkout", tmp_path / "path"
    root.mkdir()
    _interpreter(on_path / "python")
    _interpreter(on_path / "python3")
    # Nothing but PATH: `python`, as before; `python3` when that is all there is.
    assert _make_python(root, on_path).stdout == "python PATH\n"
    (on_path / "python").unlink()
    assert _make_python(root, on_path).stdout == "python3 PATH\n"
    _interpreter(on_path / "python")
    # The checkout's own .venv comes before PATH, as an absolute path.
    venv = _interpreter(root / ".venv" / "bin" / "python")
    assert _make_python(root, on_path).stdout == f"{os.path.realpath(root)}/.venv/bin/python checkout-.venv\n"
    assert os.path.samefile(_make_python(root, on_path).stdout.split()[0], venv)
    # conda's base is the ambient interpreter, not a choice; an activated conda environment is one.
    conda = _interpreter(tmp_path / "conda" / "bin" / "python")
    prefix = str(tmp_path / "conda")
    assert _make_python(root, on_path, CONDA_PREFIX=prefix, CONDA_DEFAULT_ENV="base").stdout.endswith(
        " checkout-.venv\n"
    )
    assert _make_python(root, on_path, CONDA_PREFIX=prefix, CONDA_DEFAULT_ENV="qec").stdout == f"{conda} CONDA_PREFIX\n"
    # An active virtual environment comes first.
    active = _interpreter(tmp_path / "active" / "bin" / "python")
    chosen = _make_python(
        root, on_path, VIRTUAL_ENV=str(tmp_path / "active"), CONDA_PREFIX=prefix, CONDA_DEFAULT_ENV="qec"
    )
    assert chosen.stdout == f"{active} VIRTUAL_ENV\n" and chosen.returncode == 0

    # No guess where there is nothing to build for: a stale VIRTUAL_ENV, a path make cannot pass on, a .venv
    # whose interpreter is gone, no interpreter at all.
    stale = _make_python(root, on_path, VIRTUAL_ENV=str(tmp_path / "gone"))
    assert stale.returncode == 1 and stale.stdout == ""
    assert "has no bin/python" in stale.stderr and "PYTHON=<interpreter>" in stale.stderr
    spaced = tmp_path / "with space"
    _interpreter(spaced / "bin" / "python")
    refused = _make_python(root, on_path, VIRTUAL_ENV=str(spaced))
    assert refused.returncode == 1 and refused.stdout == "" and "white space" in refused.stderr
    broken = tmp_path / "broken"
    (broken / ".venv" / "bin").mkdir(parents=True)
    (broken / ".venv" / "bin" / "python").symlink_to(tmp_path / "removed-python")
    gone = _make_python(broken, on_path)
    assert gone.returncode == 1 and gone.stdout == "" and "bin/python does not run" in gone.stderr
    empty = tmp_path / "empty"
    empty.mkdir()
    none = _make_python(empty, empty)
    assert none.returncode == 1 and none.stdout == "" and "no python or python3 on PATH" in none.stderr


def test_default_jobs_are_cpu_and_memory_capped() -> None:
    assert bootstrap._default_jobs(cpu_count=64, available_memory_bytes=64 * 1024**3) == 4
    assert bootstrap._default_jobs(cpu_count=64, available_memory_bytes=3 * 1024**3) == 1
    assert bootstrap._default_jobs(cpu_count=2, available_memory_bytes=64 * 1024**3) == 2


@pytest.mark.parametrize(
    ("ldshared", "machine", "expected"),
    [
        (
            "clang -bundle -framework CoreFoundation -framework Python",
            "arm64",
            ["-bundle", "-framework", "CoreFoundation", "-framework", "Python"],
        ),
        (
            "clang -bundle -undefined dynamic_lookup -arch arm64 -arch x86_64 -g",
            "arm64",
            ["-bundle", "-undefined", "dynamic_lookup", "-arch", "arm64", "-g"],
        ),
        (
            "clang -shared -arch arm64 -arch x86_64 -arch arm64",
            "ppc64",
            ["-shared", "-arch", "arm64", "-arch", "x86_64"],
        ),
        ("gcc -shared -Wl,-O1 -Wl,-O1", "x86_64", ["-shared", "-Wl,-O1", "-Wl,-O1"]),
    ],
    ids=["framework-pairs", "active-arch", "cross-build", "repeats-kept"],
)
def test_linker_flags_select_the_arch_and_keep_every_other_token(ldshared, machine, expected) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "python_ldshared_flags", Path(__file__).resolve().parents[2] / "scripts" / "python_ldshared_flags.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.select_ldshared_flags(ldshared, machine) == expected
