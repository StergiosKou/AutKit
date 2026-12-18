"""A helper or extension built from other native sources is refused, with the rebuild command."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _test_paths import ROOT

from autkit import _native_build_key as build_key
from autkit.bindings import _runtime, _transport
from autkit.console import doctor
from autkit.runtime import _optional_imports, native_build
from autkit.runtime.native_build import StaleNativeBuildError

OTHER_KEY = "0123456789abcdef" * 4


def _write_sources(root: Path) -> None:
    for relative, text in {
        "src/cpp/core/desauto/automorphisms.cpp": "int a;\n",
        "src/cpp/cli/main.cpp": "int main() { return 0; }\n",
        "src/cpp/bindings/nb.cpp": "int b;\n",
        "third_party/leon/src/desauto.c": "int c;\n",
        "third_party/leon/src/group.h": "#define G 1\n",
    }.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")


def _binary(path: Path, key: str | None) -> str:
    """An executable file that carries `key` as a linked helper would (or no key)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = b"" if key is None else build_key.MARKER_PREFIX + key.encode() + b"\0"
    path.write_bytes(b"#!/bin/sh\nexit 0\n\0" + marker)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make `tmp_path / "repo"` the checkout whose sources the package holds its binaries to."""
    root = tmp_path / "repo"
    _write_sources(root)
    monkeypatch.setattr(native_build, "CHECKOUT_DIR", str(root))
    monkeypatch.setattr(native_build, "PACKAGED_NATIVE", False)
    monkeypatch.setattr(native_build, "PACKAGE_DIR", str(root / "src" / "autkit"))
    monkeypatch.setattr(
        native_build,
        "_OWN_DIRS",
        (str(root / "bin"), str(root / "third_party" / "leon"), str(root / "src" / "autkit")),
    )
    monkeypatch.setattr(native_build, "_CURRENT", set())
    native_build.expected_build_key.cache_clear()
    yield root
    native_build.expected_build_key.cache_clear()


def test_the_key_follows_source_names_and_contents_alone(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    key = build_key.native_source_key(tmp_path)
    assert len(key) == 64 and key == build_key.native_source_key(tmp_path)

    source = tmp_path / "src/cpp/core/desauto/automorphisms.cpp"
    os.utime(source, (1, 1))
    # Build products, harness sources and other files beside the sources do not enter it.
    (tmp_path / "src/cpp/tests").mkdir()
    (tmp_path / "src/cpp/tests/harness_main.cpp").write_text("int h;\n", encoding="utf-8")
    (tmp_path / "third_party/leon/src/desauto.o").write_bytes(b"\x00object")
    (tmp_path / "third_party/leon/src/Makefile").write_text("all:\n", encoding="utf-8")
    assert build_key.native_source_key(tmp_path) == key

    source.write_text("int a = 1;\n", encoding="utf-8")
    edited = build_key.native_source_key(tmp_path)
    assert edited != key
    source.rename(source.with_name("renamed.cpp"))
    assert build_key.native_source_key(tmp_path) not in {key, edited}
    # A header of the Leon sources counts too.
    source.with_name("renamed.cpp").rename(source)
    (tmp_path / "third_party/leon/src/group.h").write_text("#define G 2\n", encoding="utf-8")
    assert build_key.native_source_key(tmp_path) != edited

    with pytest.raises(FileNotFoundError, match="no native sources"):
        build_key.native_source_key(tmp_path / "elsewhere")


def test_the_script_prints_the_key_and_the_marker_source(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    tool = [sys.executable, str(ROOT / "src" / "autkit" / "_native_build_key.py")]
    key = build_key.native_source_key(tmp_path)
    assert subprocess.run([*tool, str(tmp_path)], capture_output=True, text=True, check=True).stdout == key + "\n"
    source = subprocess.run([*tool, "--marker-source", str(tmp_path)], capture_output=True, text=True, check=True)
    assert source.stdout == build_key.marker_source(key)
    # The build runs it wherever the build is: without `site` (so no standard module is imported before the
    # script's own imports) the package's `types.py` beside it must not stand in for the standard library's,
    # also when the tool is reached through a link, as in the sanitizer's private Leon tree.
    link = tmp_path / "linked_key_tool.py"
    link.symlink_to(ROOT / "src" / "autkit" / "_native_build_key.py")
    for command in ([sys.executable, "-S", tool[1]], [sys.executable, "-S", str(link)]):
        bare = subprocess.run([*command, str(tmp_path)], capture_output=True, text=True, check=False)
        assert bare.returncode == 0 and bare.stdout == key + "\n", bare.stderr
    keyed = tmp_path / "keyed"
    keyed.write_bytes(b"\x00" + build_key.MARKER_PREFIX + key.encode() + b"\x00")
    carried = subprocess.run([*tool, "--embedded", str(keyed)], capture_output=True, text=True, check=False)
    assert carried.returncode == 0 and carried.stdout == key + "\n"
    unkeyed = subprocess.run([*tool, "--embedded", tool[1]], capture_output=True, text=True, check=False)
    assert unkeyed.returncode == 1 and "carries no build key" in unkeyed.stderr and unkeyed.stdout == ""
    missing = subprocess.run([*tool, str(tmp_path / "elsewhere")], capture_output=True, text=True, check=False)
    assert missing.returncode == 1 and "no native sources" in missing.stderr and missing.stdout == ""
    with pytest.raises(ValueError, match="64 lowercase hex"):
        build_key.marker_source("not-a-key")


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_linked_binary_keeps_the_marker_through_dead_stripping(tmp_path: Path, language: str) -> None:
    compiler = shutil.which("cc" if language == "c" else "c++")
    if compiler is None:
        pytest.skip("a C and a C++ compiler are required")
    main = tmp_path / ("main.c" if language == "c" else "main.cpp")
    main.write_text("int main(void) { return 0; }\n", encoding="utf-8")
    marker = tmp_path / "marker.o"
    flags = ["-Wall", "-Wextra", "-Werror", "-fvisibility=hidden", "-ffunction-sections", "-fdata-sections"]
    subprocess.run(
        [compiler, "-x", language, *flags, "-c", "-", "-o", str(marker)],
        input=build_key.marker_source(OTHER_KEY),
        text=True,
        check=True,
    )
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    for name, link in (("program", [strip]), ("library.so", ["-shared", strip])):
        out = tmp_path / name
        subprocess.run([compiler, "-O2", str(main), str(marker), *link, "-o", str(out)], check=True)
        assert build_key.embedded_build_key(out) == OTHER_KEY
    assert build_key.embedded_build_key(main) is None
    # Two builds in one file are no build.
    mixed = tmp_path / "mixed"
    mixed.write_bytes(
        build_key.MARKER_PREFIX + OTHER_KEY.encode() + b"\0" + build_key.MARKER_PREFIX + b"f" * 64 + b"\0"
    )
    assert build_key.embedded_build_key(mixed) is None


def test_a_checkout_refuses_its_own_binary_built_from_other_sources(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = build_key.native_source_key(checkout)
    good = _binary(checkout / "bin" / "automorphisms", current)
    native_build.require_current_build(good)
    assert native_build.build_key_mismatch(good) is None

    stale = _binary(checkout / "bin" / "graph_aut", OTHER_KEY)
    with pytest.raises(StaleNativeBuildError) as raised:
        native_build.require_current_build(stale)
    message = str(raised.value)
    assert stale in message and OTHER_KEY[:12] in message and current[:12] in message
    assert f"for this interpreter, run `make -C {checkout} PYTHON={sys.executable}`." in message
    assert native_build.build_key_mismatch(stale) == (OTHER_KEY, current)

    # A binary carrying no build key is rejected as stale too.
    unkeyed = _binary(checkout / "bin" / "css_logical_diag", None)
    with pytest.raises(StaleNativeBuildError, match="carries no build key"):
        native_build.require_current_build(unkeyed)

    # The launcher script answers for the binary it runs.
    _binary(checkout / "bin" / "desauto.nativebin", OTHER_KEY)
    launcher = checkout / "bin" / "desauto"
    launcher.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    with pytest.raises(StaleNativeBuildError, match=r"desauto\.nativebin is a stale native build"):
        native_build.require_current_build(launcher)

    # A binary the caller names outside the checkout is not this package's build, and a missing one is
    # for the caller that needs it to report.
    native_build.require_current_build(_binary(tmp_path / "elsewhere" / "automorphisms", OTHER_KEY))
    native_build.require_current_build(checkout / "bin" / "css_logical_comm")
    # Nor is another program inside the checkout: the interpreter of a virtual environment made there,
    # a build product below the helper directories, a module of the package.
    for other in (".venv/bin/python", "bin/tools/automorphisms", "third_party/leon/src/desauto", "src/autkit/api.py"):
        native_build.require_current_build(_binary(checkout / other, None))
    # A bare command name is what PATH makes of it, not a file of that name in the working directory;
    # a relative path is that file.
    _binary(checkout / "bin" / "sh", OTHER_KEY)
    monkeypatch.chdir(checkout / "bin")
    native_build.require_current_build("sh")
    with pytest.raises(StaleNativeBuildError):
        native_build.require_current_build("./sh")


def test_a_rebuild_and_a_source_edit_are_both_seen_without_a_restart(checkout: Path) -> None:
    helper = checkout / "bin" / "automorphisms"
    native_build.require_current_build(_binary(helper, build_key.native_source_key(checkout)))
    # Editing native sources without rebuilding invalidates the cached binary immediately.
    (checkout / "src/cpp/core/desauto/automorphisms.cpp").write_text("int a = 2;\n", encoding="utf-8")
    with pytest.raises(StaleNativeBuildError):
        native_build.require_current_build(helper)
    # Rebuilding the helper from the edited sources restores acceptance.
    helper.unlink()
    native_build.require_current_build(_binary(helper, build_key.native_source_key(checkout)))
    # A helper replaced by one from other sources is read again, not remembered as current. The check knows a file
    # by its identity (inode, time, size), and a real rebuild lands later than the build it replaces: a same-size
    # rewrite in the same tick of a coarse filesystem clock could reuse the inode and leave all three unchanged.
    helper.unlink()
    replaced = _binary(helper, OTHER_KEY)
    later = os.stat(replaced).st_mtime_ns + 1_000_000_000
    os.utime(replaced, ns=(later, later))
    with pytest.raises(StaleNativeBuildError):
        native_build.require_current_build(replaced)


def test_every_route_to_a_helper_refuses_a_stale_one(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stale = _binary(checkout / "bin" / "automorphisms", OTHER_KEY)
    with pytest.raises(StaleNativeBuildError, match=r"run `make -C \S+ PYTHON=\S+`"):
        _runtime.assert_executable_available(tool="automorphisms", requested="automorphisms", resolved=stale)
    with pytest.raises(StaleNativeBuildError, match=r"run `make -C \S+ PYTHON=\S+`"):
        _transport.run_captured_process([stale, "--help"])

    # Desauto: the stale binary ends the resolution; the launcher beside it is not tried in its place.
    nativebin = _binary(checkout / "bin" / "desauto.nativebin", OTHER_KEY)
    launcher = _binary(checkout / "bin" / "desauto", None)
    monkeypatch.setattr(_runtime, "NATIVE_BIN_DIR", str(checkout / "bin"))
    monkeypatch.setattr(_runtime, "LEON_BUILD_DIR", None)
    monkeypatch.setattr(_runtime, "DESAUTO_WRAPPER_PATH", launcher)
    smoked: list[str] = []
    with pytest.raises(StaleNativeBuildError, match=r"desauto\.nativebin"):
        _runtime.resolve_working_desauto_path(
            tmp_dir=str(checkout), smoke_path=lambda path, *, tmp_dir: (smoked.append(path) or True, "")
        )
    assert smoked == []
    # Named explicitly, it is still this package's binary.
    with pytest.raises(StaleNativeBuildError):
        _runtime.resolve_working_desauto_path(nativebin, tmp_dir=str(checkout), smoke_path=None)


def test_a_stale_extension_raises_and_the_doctor_reports_it(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    extension = _binary(checkout / "src" / "autkit" / f"_bz_lw_native{suffix}", OTHER_KEY)

    class Module:
        __file__ = extension

    monkeypatch.setattr(_optional_imports, "optional_module", lambda _name: Module)
    with pytest.raises(StaleNativeBuildError, match="_bz_lw_native"):
        _optional_imports.optional_native_package_module("autkit", "_bz_lw_native")

    helper = _binary(checkout / "bin" / "automorphisms", OTHER_KEY)
    monkeypatch.setitem(_runtime.KNOWN_NATIVE_EXECUTABLES, "automorphisms", helper)
    monkeypatch.setattr(doctor, "_HELPERS", (("automorphisms", helper),))
    monkeypatch.setattr(doctor, "NATIVE_EXTENSION_NAMES", ())
    monkeypatch.setattr(doctor, "PROFILE_SPECS", {"minimal": doctor.InstallProfile((), frozenset())})
    monkeypatch.setattr(doctor, "INSTALL_PROFILES", ("minimal",))
    assert len(doctor.stale_native_builds()) == 1
    report = doctor.build_install_report(profile="minimal")
    assert report["ready"] is False and helper in report["stale_native"][0]
    text = doctor.format_install_report(report)
    assert "stale native build:" in text and f"run `make -C {checkout} PYTHON={sys.executable}`" in text
    assert f"repair command: make -C {checkout} PYTHON={sys.executable} && autkit doctor" in text


def test_every_rebuild_hint_names_the_running_interpreter(checkout: Path) -> None:
    """`make` alone builds for the interpreter it finds, which may differ from the running interpreter."""
    assert native_build.rebuild_command() == f"make -C {checkout} PYTHON={sys.executable}"
    for hint in (
        _runtime.NATIVE_REBUILD_HINT,
        _runtime.NATIVE_HELPER_INSTALL_HINT,
        _runtime.STERN_NATIVE_NOT_BUILT,
        _runtime.BZ_NATIVE_NOT_BUILT,
        doctor._repair_command("development"),
    ):
        assert f"PYTHON={sys.executable}" in hint or f"`{sys.executable} -m pip install" in hint, hint


def test_the_doctor_names_its_interpreter_and_the_extensions_built_for_another(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = checkout / "src" / "autkit"
    mine = importlib.machinery.EXTENSION_SUFFIXES[0]
    current = build_key.native_source_key(checkout)
    _binary(package / f"_bz_lw_native{mine}", current)
    assert native_build.other_interpreter_builds() == []
    _binary(package / "_bz_lw_native.cpython-39-x86_64-linux-gnu.so", current)
    _binary(package / "_stern_ge_lw_native.cpython-39-x86_64-linux-gnu.so", current)
    _binary(package / "notes_native.txt", None)
    assert native_build.other_interpreter_builds() == ["cpython-39-x86_64-linux-gnu.so"]

    monkeypatch.setattr(doctor, "_HELPERS", ())
    monkeypatch.setattr(doctor, "PROFILE_SPECS", {"minimal": doctor.InstallProfile((), frozenset())})
    monkeypatch.setattr(doctor, "INSTALL_PROFILES", ("minimal",))
    # This interpreter has every extension: the other builds are not its concern.
    monkeypatch.setattr(doctor, "NATIVE_EXTENSION_NAMES", ())
    report = doctor.build_install_report(profile="minimal")
    assert report["python"]["executable"] == sys.executable and report["other_interpreter_builds"] == []
    text = doctor.format_install_report(report)
    assert f"python: {sys.executable} (Python " in text and f"extensions *{mine})" in text
    assert "another interpreter" not in text
    # It lacks one: the report says for which interpreter the extensions there were built.
    monkeypatch.setattr(doctor, "NATIVE_EXTENSION_NAMES", ("_absent_native",))
    report = doctor.build_install_report(profile="minimal")
    assert report["other_interpreter_builds"] == ["cpython-39-x86_64-linux-gnu.so"]
    assert (
        "extensions built for another interpreter (*.cpython-39-x86_64-linux-gnu.so): this one loads none of them"
        in doctor.format_install_report(report)
    )


def test_a_test_run_stops_on_a_stale_build_and_names_extensions_built_for_another_interpreter(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location("autkit_root_conftest", ROOT / "conftest.py")
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    session = type("Session", (), {"config": object()})()

    monkeypatch.setattr(doctor, "stale_native_builds", lambda: [])
    hooks.pytest_sessionstart(session)
    monkeypatch.setattr(doctor, "stale_native_builds", lambda: ["bin/automorphisms is a stale native build"])
    with pytest.raises(pytest.exit.Exception, match="the native build is stale:\n  bin/automorphisms") as stopped:
        hooks.pytest_sessionstart(session)
    assert stopped.value.returncode == 1

    # Every extension present, or none built anywhere: nothing to say.
    assert hooks.other_interpreter_note() == []
    monkeypatch.setattr(hooks.importlib.util, "find_spec", lambda name: None)
    assert hooks.other_interpreter_note() == []
    # None for this interpreter and a build for another: the report ends by saying why tests skipped, with the command.
    _binary(checkout / "src" / "autkit" / "_bz_lw_native.cpython-39-x86_64-linux-gnu.so", None)
    written: list[str] = []
    hooks.pytest_terminal_summary(
        type("Reporter", (), {"write_line": lambda self, line, **style: written.append(line)})()
    )
    first, second = written
    assert f"not built for {sys.executable}" in first and "(*.cpython-39-x86_64-linux-gnu.so)" in first
    assert second == f"autkit: to build for this one, run `make -C {checkout} PYTHON={sys.executable}`"


def test_an_installed_package_holds_its_helpers_to_the_recorded_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site-packages" / "autkit"
    helper = _binary(package / "_bin" / "automorphisms", OTHER_KEY)
    monkeypatch.setattr(native_build, "CHECKOUT_DIR", None)
    monkeypatch.setattr(native_build, "PACKAGED_NATIVE", True)
    monkeypatch.setattr(native_build, "PACKAGE_BIN_DIR", str(package / "_bin"))
    monkeypatch.setattr(native_build, "PACKAGE_DIR", str(package))
    monkeypatch.setattr(native_build, "_OWN_DIRS", (str(package / "_bin"), str(package)))
    monkeypatch.setattr(native_build, "_CURRENT", set())
    native_build.expected_build_key.cache_clear()
    try:
        with pytest.raises(StaleNativeBuildError, match="no build key at .*native-build-key.*reinstall it with"):
            native_build.require_current_build(helper)
        record = package / "_bin" / build_key.RECORDED_KEY_NAME
        record.write_text("f" * 64 + "\n", encoding="ascii")
        native_build.expected_build_key.cache_clear()
        with pytest.raises(StaleNativeBuildError, match="this installation records ffffffffffff.*reinstall it with"):
            native_build.require_current_build(helper)
        record.write_text(OTHER_KEY + "\n", encoding="ascii")
        native_build.expected_build_key.cache_clear()
        native_build.require_current_build(helper)
        assert native_build.rebuild_command() == f"{sys.executable} -m pip install --force-reinstall <autkit source>"
    finally:
        native_build.expected_build_key.cache_clear()


def test_this_checkout_s_build_carries_the_key_of_its_sources() -> None:
    """Every helper and extension `make` built here is current: the build links the key it should."""
    built = [path for _name, path in doctor._HELPERS if os.path.isfile(native_build._keyed_binary(path))]
    for name in doctor.NATIVE_EXTENSION_NAMES:
        built.extend(str(path) for path in (ROOT / "src" / "autkit").glob(f"{name}.*") if path.suffix != ".pyi")
    if not built:
        pytest.skip("no native helper or extension is built")
    expected = build_key.native_source_key(ROOT)
    carried = {path: build_key.embedded_build_key(native_build._keyed_binary(path)) for path in built}
    assert carried == dict.fromkeys(built, expected)
    assert doctor.stale_native_builds() == []
