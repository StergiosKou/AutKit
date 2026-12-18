"""Docstrings in `src/autkit`, `tools` and `benchmarking` use one plain Google style that IDE hovers, Jupyter and pydoc render cleanly."""

from __future__ import annotations

import ast
import doctest
import importlib
import inspect
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from _test_paths import ROOT

SOURCES = sorted(
    [path for pattern in ("*.py", "*.pyi") for path in (ROOT / "src" / "autkit").rglob(pattern)]
    + [
        path
        for folder in ("tools", "benchmarking")
        for path in (ROOT / folder).rglob("*.py")
        if "runs" not in path.parts
    ]
)
PUBLIC_MODULES = ("autkit", "autkit.advanced")
# Examples that return objects of an optional extra (`pip install '.[qiskit]'`).
OPTIONAL_EXAMPLE_MODULES = {"gate_circuits": "qiskit"}

_ROLE = re.compile(r"(?<![\w`]):[a-z]+(?::[a-z]+)?:`")
_UNDERLINE = re.compile(r"^\s*(?:-{3,}|={3,}|~{3,})\s*$", re.M)
_OLD_HEADER = re.compile(r"^\s*(?:Parameters|Arguments|Keyword Args|Examples|Notes|See Also):?\s*$", re.M)
_LITERAL_BLOCK = re.compile(r"::\s*$", re.M)
_ARG_ENTRY = re.compile(r"^    (\*{0,2}\w+): \S")
_RAISES_ENTRY = re.compile(r"^    [A-Z][\w.]*: \S")


def _generator() -> ModuleType:
    saved = list(sys.path)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        return importlib.import_module("generate_api_reference")
    finally:
        sys.path[:] = saved  # the generator also puts src/ first


def _docstrings(path: Path) -> Iterator[tuple[int, str, list[str]]]:
    """Each docstring of `path`: line, text, and the parameter names of its function (else empty)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for index, stmt in enumerate(body):
            if not (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            params: list[str] = []
            if index == 0 and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                params = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
                params += [f"*{args.vararg.arg}"] if args.vararg else []
                params += [f"**{args.kwarg.arg}"] if args.kwarg else []
            yield stmt.lineno, stmt.value.value, params


def _style_problems(text: str, params: list[str]) -> list[str]:
    problems = []
    if "``" in text:
        problems.append("double backticks")
    if _ROLE.search(text):
        problems.append("Sphinx role")
    if _UNDERLINE.search(text):
        problems.append("reST section underline")
    if _OLD_HEADER.search(text):
        problems.append("non-Google section header (use Args:, Returns:, Raises:, Example:)")
    if _LITERAL_BLOCK.search(text):
        problems.append("reST literal-block marker '::'")
    names = {name.lstrip("*") for name in params}
    for match in re.finditer(r"^\s*[-*] `{1,2}\*{0,2}(\w+)`{1,2}\s*(?:\(default|,\s*`|:)", text, re.M):
        if match.group(1) in names:
            problems.append(f"bullet parameter entry for {match.group(1)!r} (use an Args: entry)")
    return problems + _entry_problems(inspect.cleandoc(text), params)


def _entry_lines(lines: list[str], header: str) -> Iterator[str]:
    """The entry-level lines (indented four spaces) of each `header` section."""
    for index, line in enumerate(lines):
        if line != header:
            continue
        for entry in lines[index + 1 :]:
            if entry.strip() and not entry.startswith(" "):
                break
            if entry.strip() and not entry.startswith("     "):
                yield entry


def _entry_problems(text: str, params: list[str]) -> list[str]:
    """`Args:` entries are `name: description` for one real parameter; `Raises:` entries name an exception."""
    problems = []
    lines = text.splitlines()
    for entry in _entry_lines(lines, "Args:"):
        match = _ARG_ENTRY.match(entry)
        if match is None:
            problems.append(f"Args line is not a 'name: description' entry: {entry.strip()!r}")
        elif match.group(1) not in params:
            problems.append(f"Args entry {match.group(1)!r} is not a parameter")
    problems += [
        f"Raises line is not an 'Error: when' entry: {entry.strip()!r}"
        for entry in _entry_lines(lines, "Raises:")
        if not _RAISES_ENTRY.match(entry)
    ]
    return problems


def test_docstrings_use_plain_google_markup() -> None:
    failures = [
        f"{path.relative_to(ROOT)}:{line}: {problem}"
        for path in SOURCES
        for line, text, params in _docstrings(path)
        for problem in _style_problems(text, params)
    ]
    assert not failures, "\n".join(failures)


def _public_functions() -> list[tuple[str, object]]:
    found = []
    for module_name in PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isfunction(obj):
                found.append((f"{module_name}.{name}", obj))
    return found


# Ids are the qualified names alone: a function's repr holds its address, which differs between xdist workers.
@pytest.mark.parametrize(
    ("qualified", "function"), [pytest.param(name, function, id=name) for name, function in _public_functions()]
)
def test_public_function_args_name_exactly_its_parameters(qualified: str, function: object) -> None:
    params = [
        ("*" if p.kind is p.VAR_POSITIONAL else "**" if p.kind is p.VAR_KEYWORD else "") + p.name
        for p in inspect.signature(function).parameters.values()  # type: ignore[arg-type]
    ]
    sections = _generator().docstring_sections(inspect.getdoc(function) or "")
    documented = [name for name, _ in sections.get("Args", [])]
    assert documented == params, f"{qualified}: Args {documented} != signature {params}"
    assert all(description for _, description in sections.get("Args", [])), f"{qualified}: empty Args entry"


def _public_examples() -> list[doctest.DocTest]:
    finder = doctest.DocTestFinder(recurse=False)
    tests = []
    for module_name in PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        for name in module.__all__:
            tests += [test for test in finder.find(getattr(module, name), name, globs={}) if test.examples]
    return tests


@pytest.mark.parametrize("example", _public_examples(), ids=lambda test: test.name)
def test_public_docstring_examples_run_as_written(example: doctest.DocTest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each example imports what it uses and prints what its docstring shows (run from the repository root)."""
    if example.name in OPTIONAL_EXAMPLE_MODULES:
        pytest.importorskip(OPTIONAL_EXAMPLE_MODULES[example.name])
    monkeypatch.chdir(ROOT)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    result = runner.run(example, clear_globs=True)
    assert result.failed == 0, f"{example.name}: {result.failed} failing example(s)"


def test_the_style_check_rejects_rest_markup() -> None:
    rest = (
        "Find a group, see :func:`autkit.load_code`.\n\n"
        "Parameters:\n    - ``code``, ``kind``: the input.\n\n"
        "Returns\n-------\nThe result.\n\nExample::\n\n    run()\n"
    )
    problems = _style_problems(rest, ["code", "kind"])
    assert {"double backticks", "Sphinx role", "reST section underline", "reST literal-block marker '::'"} <= set(
        problems
    )
    assert any(problem.startswith("bullet parameter entry for 'code'") for problem in problems)
    grouped = "Run it.\n\nArgs:\n    code, kind: The input.\n\nRaises:\n    - `ValueError`: bad input.\n"
    assert len(_style_problems(grouped, ["code", "kind"])) == 2
    google = "Find a group, see `load_code`.\n\nArgs:\n    code: The input.\n    kind: The model.\n"
    assert _style_problems(google, ["code", "kind"]) == []
    assert _generator().docstring_sections(google)["Args"] == [("code", "The input."), ("kind", "The model.")]
