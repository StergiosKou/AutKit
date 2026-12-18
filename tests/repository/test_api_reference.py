"""Public signatures are fully typed, and the docs show them as the code declares them."""

from __future__ import annotations

import enum
import importlib
import inspect
import re
import sys
from types import ModuleType

import pytest
from _test_paths import ROOT

DOCS = (
    ROOT / "README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    ROOT / "codes" / "README.md",
    ROOT / "examples" / "README.md",
)
_SIGNATURE = re.compile(
    r"(?:autkit\.(?:advanced\.)?)?\b(?P<name>\w+)\((?P<params>[^()`]*(?:\([^()`]*\)[^()`]*)*)\)\s*->\s*(?P<returns>[^`\n]+?)(?=`|:\s*\.\.\.|$)",
    re.M,
)


def _generator() -> ModuleType:
    saved = list(sys.path)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        return importlib.import_module("generate_api_reference")
    finally:
        sys.path[:] = saved  # the generator also puts src/ first


def _public() -> dict[str, object]:
    import autkit
    import autkit.advanced as advanced

    names = {name: getattr(autkit, name) for name in autkit.__all__}
    names.update({name: getattr(advanced, name) for name in advanced.__all__})
    return names


def _split(params: str) -> list[str]:
    parts: list[str] = []
    depth, current = 0, ""
    for char in params:
        if char in "[(":
            depth += 1
        elif char in "])":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current.strip())
    return parts


def test_api_reference_matches_the_code() -> None:
    generator = _generator()
    page = generator.PAGE.read_text(encoding="utf-8")
    assert generator.render(page) == page, "run tools/generate_api_reference.py"


@pytest.mark.parametrize("name", sorted(_public()))
def test_public_callable_is_fully_annotated(name: str) -> None:
    obj = _public()[name]
    if isinstance(obj, type) and issubclass(obj, enum.Enum):
        return
    target = obj.__init__ if isinstance(obj, type) else obj
    sig = inspect.signature(target)
    missing = [p.name for p in sig.parameters.values() if p.name != "self" and p.annotation is p.empty]
    assert missing == [], f"{name}: unannotated parameters {missing}"
    assert sig.return_annotation is not sig.empty, f"{name}: no return annotation"
    bare = [p.name for p in sig.parameters.values() if p.annotation in ("Any", "object")]
    assert bare == [], f"{name}: bare Any/object parameters {bare}"


def test_doc_signatures_match_the_code() -> None:
    generator = _generator()
    public = _public()
    checked, errors = 0, []
    for path in DOCS:
        if path == generator.PAGE:
            continue
        text = path.read_text(encoding="utf-8").replace("\\|", "|")  # table cells escape pipes
        for match in _SIGNATURE.finditer(text):
            name = match.group("name")
            if name not in public or ":" not in match.group("params"):
                continue
            where = f"{path.relative_to(ROOT)}:{text[: match.start()].count(chr(10)) + 1}"
            obj = public[name]
            declared, returns = generator.signature_parts(obj.__init__ if isinstance(obj, type) else obj)
            shown = [part for part in _split(match.group("params")) if part not in ("...", "/")]
            position = -1
            for part in shown:
                if part not in declared:
                    errors.append(f"{where}: {name}: {part!r} is not declared; the code has {declared}")
                    continue
                if declared.index(part) <= position:
                    errors.append(f"{where}: {name}: {part!r} is out of declaration order")
                position = declared.index(part)
            if match.group("returns").strip() != returns:
                errors.append(f"{where}: {name} returns {returns!r}, docs show {match.group('returns').strip()!r}")
            checked += 1
    assert errors == []
    assert checked >= 5, f"found only {checked} typed signatures in the docs"


def test_every_engine_option_key_has_one_meaning() -> None:
    """The Engine options table names a meaning for each accepted key, and for no other key."""
    generator = _generator()
    accepted = generator.engine_option_keys()
    meanings = set(generator.ENGINE_OPTION_MEANINGS)
    assert sorted(accepted - meanings) == [], "add a meaning to ENGINE_OPTION_MEANINGS"
    assert sorted(meanings - accepted) == [], "no lane accepts these keys"
