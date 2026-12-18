"""The benchmark entry points: the driver list, the quick pass, each driver's --help and every documented command."""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
from pathlib import Path

import pytest

from benchmarking import __main__ as entry
from benchmarking._common import REPO_ROOT

PACKAGE = REPO_ROOT / "benchmarking"
# The benchmark README and the drivers' own docstrings, whose example commands must parse.
DOCUMENTS = (PACKAGE / "README.md", *sorted(PACKAGE.glob("*.py")))
_COMMAND = re.compile(r"python -m benchmarking\.([\w.]+)([^`\n]*)")


def _commands() -> list[tuple[str, str, list[str]]]:
    out = {}
    for path in DOCUMENTS:
        source = path.read_text(encoding="utf-8").replace("\\\n", " ")  # join a command's continued lines
        for match in _COMMAND.finditer(source):
            argv = tuple(shlex.split(match.group(2).split("#")[0]))
            out.setdefault((match.group(1), argv), path.relative_to(REPO_ROOT).as_posix())
    return [(where, module, list(argv)) for (module, argv), where in out.items()]


class _Parsed(Exception):
    pass


@pytest.mark.parametrize(("where", "module", "argv"), _commands(), ids=lambda value: str(value)[:60])
def test_documented_command_parses(monkeypatch, where: str, module: str, argv: list[str]) -> None:
    parse = argparse.ArgumentParser.parse_args

    def parse_only(self, args=None, namespace=None):
        parse(self, args, namespace)
        raise _Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_only)
    script = importlib.import_module(f"benchmarking.{module}")
    with pytest.raises((_Parsed, SystemExit)) as stopped:
        script.main(argv)
    if stopped.type is SystemExit:  # only --help may exit while parsing
        assert stopped.value.code == 0 and "--help" in argv, f"{where}: {module} {' '.join(argv)}"


def test_the_list_names_every_driver_on_disk(capsys) -> None:
    on_disk = sorted(path.stem for path in PACKAGE.glob("*.py") if not path.stem.startswith("_"))
    assert list(entry.drivers()) == on_disk
    assert all(entry.drivers().values()), "every driver needs a one-line docstring summary"
    assert entry.main([]) == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name in on_disk)
    assert {name for name, _ in entry.QUICK} <= set(on_disk)


@pytest.mark.parametrize("module", sorted(entry.drivers()))
def test_every_driver_has_help(module: str, capsys) -> None:
    script = importlib.import_module(f"benchmarking.{module}")
    with pytest.raises(SystemExit) as stopped:
        script.main(["--help"])
    assert stopped.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_every_documented_driver_exists() -> None:
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")
    named = set(re.findall(r"benchmarking\.(\w+)", readme))
    assert named and named <= set(entry.drivers())


@pytest.mark.medium
def test_the_quick_pass_runs_every_driver(tmp_path: Path, capsys) -> None:
    assert entry.main(["quick", "--out-dir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == [name for name, _ in entry.QUICK]
    assert all(line.split()[1] in ("ok", "skip") for line in lines)
    for name, _ in entry.QUICK:
        assert (tmp_path / name / "results.json").is_file() or name == "bench_simd"


def test_the_quick_pass_fails_when_a_driver_fails(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(entry, "QUICK", (("bench_backends", ("--code", "no-such-code")),))
    assert entry.main(["quick", "--out-dir", str(tmp_path)]) == 1
    (line,) = capsys.readouterr().out.splitlines()
    assert line.split()[:2] == ["bench_backends", "FAIL"] and "no-such-code" in line
