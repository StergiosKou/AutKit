"""The Python examples of the docs type-check, the runnable ones print what their comments state, and links resolve."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest
from _test_paths import ROOT

DOC_FILES: tuple[Path, ...] = (
    ROOT / "README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "examples").rglob("*.md")),
)
_FENCE = re.compile(r"```python\s*\n(.*?)```", re.S)
_BLOCKQUOTE = re.compile(r"^\s*>\s?", re.M)
_AUTKIT_IMPORT = re.compile(r"^\s*(?:import autkit\b|from autkit(?:\.\w+)* import\b)", re.M)

# Names a fence uses from the surrounding prose, declared for the type check.
_CONTEXT = {
    "docs/guide.md#10": "from typing import Any\n\nsyndrome_circuit: Any  # a stim.Circuit\n",
}


def _fences() -> list[tuple[str, str]]:
    """Every Python fence that imports autkit, as `(where, code)`; blockquote markers are stripped."""
    out = []
    for path in DOC_FILES:
        for index, block in enumerate(_FENCE.findall(path.read_text(encoding="utf-8"))):
            code = _BLOCKQUOTE.sub("", block)
            if _AUTKIT_IMPORT.search(code):
                out.append((f"{path.relative_to(ROOT)}#{index}", code))
    return out


def _runnable_fences() -> list[tuple[str, str]]:
    """The fences that run on their own: they need no context from the prose."""
    return [(where, code) for where, code in _fences() if where not in _CONTEXT]


def _expected_outputs(code: str) -> dict[int, str]:
    """Line number of each ``print`` that states its output, mapped to that output."""
    comments = {
        token.start[0]: token.string[1:].strip()
        for token in tokenize.generate_tokens(io.StringIO(code).readline)
        if token.type == tokenize.COMMENT
    }
    lines = code.splitlines()
    expected: dict[int, str] = {}
    for number, line in enumerate(lines, start=1):
        if not line.lstrip().startswith("print("):
            continue
        if number in comments:
            expected[number] = comments[number]
        elif number < len(lines) and lines[number].lstrip().startswith("#"):
            expected[number] = comments[number + 1]
    return expected


def test_every_python_fence_parses_and_every_autkit_fence_is_checked() -> None:
    for path in DOC_FILES:
        for index, block in enumerate(_FENCE.findall(path.read_text(encoding="utf-8"))):
            compile(_BLOCKQUOTE.sub("", block), f"{path.relative_to(ROOT)}#{index}", "exec", dont_inherit=True)
    fences = dict(_fences())
    assert len(fences) >= 11
    assert set(_CONTEXT) <= set(fences)


@pytest.mark.parametrize(("where", "code"), _runnable_fences(), ids=[where for where, _ in _runnable_fences()])
def test_doc_example_prints_its_stated_output(where: str, code: str, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "codes").symlink_to(ROOT / "codes")
    monkeypatch.chdir(tmp_path)
    printed: dict[int, str] = {}

    def record(*values: object, sep: str = " ", **_: object) -> None:
        printed[sys._getframe(1).f_lineno] = sep.join(str(value) for value in values)

    exec(compile(code, where, "exec"), {"__name__": "__doc_example__", "print": record})
    expected = _expected_outputs(code)
    assert {line: printed.get(line) for line in expected} == expected


@pytest.mark.medium
def test_doc_examples_type_check(tmp_path: Path) -> None:
    """Mypy over every autkit fence: names, keywords and argument types match the API.

    The fences are checked under the project's mypy configuration; errors
    inside autkit's own untyped modules (outside `make check-types`) are
    not the examples' and stay silent.
    """
    files = []
    for where, code in _fences():
        path = tmp_path / (re.sub(r"\W", "_", where) + ".py")
        path.write_text(_CONTEXT.get(where, "") + code, encoding="utf-8")
        files.append(str(path))
    env = {**os.environ, "MYPYPATH": str(ROOT / "src")}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file",
            str(ROOT / "pyproject.toml"),
            "--follow-imports=silent",
            "--no-error-summary",
            "--cache-dir",
            str(ROOT / ".mypy_cache"),
            *files,
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_REPO_FILE_URL = "https://github.com/StergiosKou/autkit/blob/main/"
"""The README links into the repository with absolute URLs, so they also work where PyPI renders it."""


def test_local_markdown_links_resolve() -> None:
    """Reject tracked Markdown links to missing repository files, relative or under `_REPO_FILE_URL`."""
    missing: list[str] = []
    for path in DOC_FILES:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            raw_target, base = match.group(1).strip(), path.parent
            if raw_target.startswith(_REPO_FILE_URL):
                raw_target, base = raw_target[len(_REPO_FILE_URL) :], ROOT
            if not raw_target or raw_target.startswith("#") or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", raw_target):
                continue
            target = raw_target.split("#", 1)[0].replace("%20", " ")
            if not target:
                continue
            resolved = (base / target).resolve()
            try:
                rel = resolved.relative_to(ROOT)
            except ValueError:
                continue
            if not resolved.exists():
                line = text[: match.start()].count("\n") + 1
                missing.append(f"{path.relative_to(ROOT)}:{line}: {raw_target} -> {rel}")
    assert missing == []


def _anchors(path: Path) -> set[str]:
    """The GitHub anchors of the headings in one Markdown file, with -1, -2 suffixes on repeats."""
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    in_fence = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        if in_fence or not line.startswith("#"):
            continue
        slug = re.sub(r"[^\w\- ]", "", line.lstrip("#").strip().lower().replace("`", "")).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


def test_markdown_anchors_resolve() -> None:
    """Every `#anchor` link in the docs names a heading of its target file."""
    broken: list[str] = []
    for path in DOC_FILES:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]*\]\(([^)\s]+)\)", text):
            target = match.group(1)
            if "#" not in target or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            file_part, anchor = target.split("#", 1)
            doc = (path.parent / file_part).resolve() if file_part else path
            if doc.suffix != ".md" or not doc.exists():
                continue
            if anchor not in _anchors(doc):
                line = text[: match.start()].count("\n") + 1
                broken.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert broken == []
