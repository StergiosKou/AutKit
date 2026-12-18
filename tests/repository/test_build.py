"""Native build behaviour: release vs sanitizer flags, stale-build invalidation, atomic links."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import pytest
from _test_paths import ROOT

# Every test drives make, a build script or a compiler.
pytestmark = pytest.mark.slow


def _make(*args: str, input: str | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    # `input` goes in a file, not on stdin: make copies a makefile read from stdin to /tmp and leaves the copy behind
    # when it stops with an error.
    with tempfile.TemporaryDirectory() as scratch:
        makefile: list[str] = []
        if input is not None:
            path = Path(scratch) / "test.mk"
            path.write_text(input, encoding="utf-8")
            makefile = ["-s", "-f", str(path)]
        command = ["make", "--no-print-directory", *makefile, *args]
        return subprocess.run(command, cwd=ROOT, env=env, check=False, capture_output=True, text=True)


def _make_eval(*variables: str, recipe: str) -> str:
    proc = _make(*variables, "print-flags", input=f"include Makefile\n.PHONY: print-flags\nprint-flags:\n{recipe}\n")
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _fake_compiler(path: Path, body: str) -> Path:
    """A compiler stub that answers version probes, finds `-o <out>`, then runs `body`."""
    path.write_text(
        "#!/bin/sh\n"
        'case "${1:-}" in --version) echo fake-cxx 1.0; exit 0;; -dumpmachine) echo x86_64-linux-gnu; exit 0;; esac\n'
        'out=\nwhile [ "$#" -gt 0 ]; do if [ "$1" = "-o" ]; then shift; out=$1; fi; shift; done\n' + body,
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


_FAKE_BUILD = ("OPENMP=0", "PORTABLE=1", "NATIVE_ARCH_CXXFLAGS=", "ARCH_CXXFLAGS=")


def test_release_builds_disable_debug_assertions_but_sanitizers_do_not() -> None:
    # Release CLI and nanobind flags keep -DNDEBUG and -O3 even with user overrides.
    release = _make_eval(
        "OPENMP=1",
        "PORTABLE=0",
        "CXXFLAGS=-DUSER_FLAG",
        "LDLIBS=-luser",
        "OPENMP_CXXFLAGS=-DOPENMP_COMPILE",
        recipe="\t@printf 'cli=%s\\n' '$(CXXFLAGS)'\n\t@printf 'nb=%s\\n' '$(NB_COMMON_CXXFLAGS)'",
    )
    lines = dict(line.split("=", 1) for line in release.splitlines())
    for name in ("cli", "nb"):
        for flag in ("-O3", "-DUSER_FLAG", "-DOPENMP_COMPILE", "-DNDEBUG"):
            assert flag in lines[name], (name, flag)
    # Sanitizer builds keep assertions on and drop host-specific ISA flags.
    sanitizer_recipe = "\t@printf '%s\\n' '$(LW_SANITIZE_COMMON_CXXFLAGS)'"
    sanitizer = _make_eval("OPENMP=0", "PORTABLE=0", "CXXFLAGS=-O2 -march=native", recipe=sanitizer_recipe)
    assert "-fsanitize=address,undefined" in sanitizer
    assert "-DNDEBUG" not in sanitizer
    assert "-march=native" not in sanitizer
    hostile = _make(
        "-n",
        "OPENMP=0",
        "PORTABLE=0",
        "BASE_CXXFLAGS=-O2 -march=native",
        "CPPFLAGS=-DHOSTILE_CPP -mcpu=native",
        "LDLIBS=-lhost-only",
        "build/asan/bin/worker_pool_stress",
        "build/asan/bin/random_ge_parallel_stress",
    )
    assert hostile.returncode == 0, hostile.stderr
    for forbidden in ("-march=native", "-mcpu=native", "-DHOSTILE_CPP", "-lhost-only", "-DNDEBUG"):
        assert forbidden not in hostile.stdout


@pytest.mark.parametrize(
    "flags", ["-O2 -march=native", "-O2 -Wa,-march=haswell", "-O2 -Xlinker -plugin-opt=-march=haswell"]
)
def test_portable_make_rejects_direct_and_forwarded_isa_flags(flags: str) -> None:
    proc = _make("-n", "OPENMP=0", "PORTABLE=1", f"CXXFLAGS={flags}", "build-css-logical-comm")
    assert proc.returncode != 0
    assert "PORTABLE=1 rejects machine-specific flags" in proc.stderr


_V2_SPELLED = "-mcx16 -msahf -mpopcnt -msse3 -mssse3 -msse4.1 -msse4.2"


@pytest.mark.parametrize(
    ("rejects", "printed"),
    [((), "-march=x86-64-v2"), (("-march=x86-64-v2",), _V2_SPELLED), (("-march=x86-64-v2", "-msse4.2"), "")],
    ids=["named", "spelled-out", "neither"],
)
def test_portable_x86_baseline_is_x86_64_v2_or_says_it_is_not(
    tmp_path: Path, rejects: tuple[str, ...], printed: str
) -> None:
    # A compiler without the x86-64-v2 name (GCC < 11, Clang < 12) gets the same level spelled out; one that accepts
    # neither builds plain x86-64, and the script says so instead of printing nothing silently.
    compiler = tmp_path / "cc"
    compiler.write_text(
        '#!/bin/sh\nfor a in "$@"; do case "$a" in '
        + ("|".join(rejects) if rejects else "--never--")
        + ") exit 1;; esac; done\nexit 0\n",
        encoding="utf-8",
    )
    compiler.chmod(0o755)
    proc = subprocess.run(
        ["bash", str(ROOT / "scripts" / "native_arch_flags.sh"), "--portable", str(compiler)],
        env={**os.environ, "AUTKIT_COMPILER_TARGET": "x86_64-linux-gnu"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == printed
    assert ("building for plain x86-64" in proc.stderr) == (printed == "")
    # The portable build guard accepts whichever baseline was printed.
    guard = subprocess.run(
        ["bash", str(ROOT / "scripts" / "find_machine_specific_flags.sh"), f"c++ -O3 {printed}"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert guard.stdout == ""


def test_openmp_sanitizer_harness_rebuilds_when_its_build_inputs_change(tmp_path: Path) -> None:
    fake_cxx = _fake_compiler(tmp_path / "fake-cxx", 'printf x >> "$out"\n')
    harness = tmp_path / "san" / "bin" / "random_ge_materialization"

    def build(**overrides: str) -> int:
        variables = {
            "CXX": str(fake_cxx),
            "OPENMP": "1",
            "OPENMP_CXXFLAGS": "-DOPENMP_A",
            "OPENMP_LDFLAGS": "-L/openmp/a",
            "OPENMP_LDLIBS": "-lomp_a",
            "LW_SANITIZE": "asan",
            "SANITIZE_DIR": str(tmp_path / "san"),
            **overrides,
        }
        proc = _make(*(f"{name}={value}" for name, value in variables.items()), str(harness))
        assert proc.returncode == 0, proc.stderr
        return harness.stat().st_size

    size = build()
    assert build() == size
    for overrides in (
        {"OPENMP_CXXFLAGS": "-DOPENMP_B"},
        {"OPENMP_CXXFLAGS": "-DOPENMP_B", "OPENMP_LDFLAGS": "-L/openmp/b"},
        {"OPENMP_CXXFLAGS": "-DOPENMP_B", "OPENMP_LDFLAGS": "-L/openmp/b", "OPENMP_LDLIBS": "-lomp_b"},
        {
            "OPENMP_CXXFLAGS": "-DOPENMP_B",
            "OPENMP_LDFLAGS": "-L/openmp/b",
            "OPENMP_LDLIBS": "-lomp_b",
            "CXX": f"env {fake_cxx}",
        },
    ):
        rebuilt = build(**overrides)
        assert rebuilt > size, overrides
        size = rebuilt


def test_graph_build_stamp_behaviorally_invalidates_dependents(tmp_path: Path) -> None:
    prefix = tmp_path / "nauty"
    for relative in (
        "lib/libnautyS.a",
        ".autkit-nauty-build-mode",
        "include/nauty.h",
        "include/nausparse.h",
        "include/traces.h",
    ):
        path = prefix / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((path.name + "\n").encode())
    nb_dir = tmp_path / "nb"
    nb_dir.mkdir()
    dummy = tmp_path / "graph-dependent.o"
    make_input = f'include Makefile\n{dummy}: $(GRAPH_NB_BUILD_INPUT_STAMP)\n\t@printf x >> "$@"\n'

    def build(*, wordsize: int = 16, flags: str = "-DFLAG_A", cxx: str = "g++", portable: int = 1) -> int:
        proc = _make(
            "OPENMP=0",
            f"PORTABLE={portable}",
            f"CXX={cxx}",
            f"CXXFLAGS={flags}",
            f"NB_BUILD_DIR={nb_dir}",
            f"NAUTY_PREFIX={prefix}",
            f"GRAPH_AUT_LIBS={prefix / 'lib' / 'libnautyS.a'}",
            f"NAUTY_WORDSIZE={wordsize}",
            str(dummy),
            input=make_input,
        )
        assert proc.returncode == 0, proc.stderr
        return dummy.stat().st_size

    first = build()
    assert build() == first
    for kwargs in (
        {"wordsize": 64},
        {"wordsize": 64, "flags": "-DFLAG_B"},
        {"wordsize": 64, "flags": "-DFLAG_B", "cxx": "env g++"},
        {"wordsize": 64, "flags": "-DFLAG_B", "cxx": "env g++", "portable": 0},
        {"wordsize": 64, "flags": "-DFLAG_B", "cxx": "env g++", "portable": 1},
    ):
        updated = build(**kwargs)
        assert updated > first
        first = updated


def test_failed_forced_link_preserves_published_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "css_logical_comm"
    artifact.write_bytes(b"known-good-artifact")
    fake_cxx = _fake_compiler(tmp_path / "fail-linker", 'if [ -n "$out" ]; then echo damaged > "$out"; fi\nexit 71\n')
    work = tmp_path / "work"
    proc = _make(
        *_FAKE_BUILD,
        f"CXX={fake_cxx}",
        f"BIN_DIR={tmp_path / 'bin'}",
        f"CSS_LOGICAL_COMM_BIN={artifact}",
        f"CPP_CORE_BUILD_DIR={work / 'cpp'}",
        f"NB_BUILD_DIR={work / 'nb'}",
        "build-css-logical-comm",
    )
    assert proc.returncode != 0
    assert artifact.read_bytes() == b"known-good-artifact"
    assert list(tmp_path.glob("css_logical_comm.tmp.*")) == []


def test_failed_object_compile_is_deleted_and_retried(tmp_path: Path) -> None:
    calls, failed_once = tmp_path / "calls", tmp_path / "failed-once"
    fake_cxx = _fake_compiler(
        tmp_path / "fail-once-cxx",
        '[ -n "$out" ] || exit 0\necho compile >> "$FAKE_CXX_CALLS"\necho corrupt > "$out"\n'
        'if [ ! -e "$FAKE_CXX_FAILED_ONCE" ]; then : > "$FAKE_CXX_FAILED_ONCE"; exit 72; fi\necho valid > "$out"\n',
    )
    build = tmp_path / "build"
    obj = build / "automorphism_core.o"
    published = tmp_path / "automorphisms"
    published.write_bytes(b"published")
    command = (
        *_FAKE_BUILD,
        f"CXX={fake_cxx}",
        f"CPP_CORE_BUILD_DIR={build}",
        f"AUTOMORPHISM_CORE_OBJ={obj}",
        f"AUTOMORPHISMS_BIN={published}",
        str(obj),
    )
    env = {**os.environ, "FAKE_CXX_CALLS": str(calls), "FAKE_CXX_FAILED_ONCE": str(failed_once)}
    assert _make(*command, env=env).returncode != 0
    assert not obj.exists()
    second = _make(*command, env=env)
    assert second.returncode == 0, second.stdout + second.stderr
    assert obj.read_bytes() == b"valid\n"
    assert calls.read_text(encoding="utf-8").splitlines() == ["compile", "compile"]
    assert published.read_bytes() == b"published"


def test_objects_record_their_header_dependencies(tmp_path: Path) -> None:
    """Every object compile writes a dependency file, so a header edit rebuilds its includers."""
    build = tmp_path / "cpp"
    obj = build / "css_logical_comm_core.o"
    proc = _make(
        *_FAKE_BUILD,
        "BASE_CXXFLAGS=-O0 -std=c++17 -pthread",
        f"CPP_CORE_BUILD_DIR={build}",
        f"CSS_LOGICAL_COMM_CORE_OBJ={obj}",
        str(obj),
    )
    assert proc.returncode == 0, proc.stderr
    depfile = obj.with_suffix(".d").read_text(encoding="utf-8")
    assert "src/cpp/core/css_logical/css_logical_common.hpp" in depfile
    assert "io/binary_io.hpp" in depfile


_KEY_TOOL = Path("src") / "autkit" / "_native_build_key.py"


def _fake_leon_tree(root: Path) -> Path:
    """`scripts/build_leon.sh` over a Leon source tree whose make writes a trivial desauto."""
    (root / "scripts").mkdir(parents=True)
    for name in ("build_leon.sh", "native_arch_flags.sh"):
        target = root / "scripts" / name
        target.write_text((ROOT / "scripts" / name).read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)
    (root / "third_party" / "leon" / "src").mkdir(parents=True)
    (root / "third_party" / "leon" / "src" / "Makefile").write_text(
        "desauto:\n\tprintf '#!/bin/sh\\nexit 0\\n' > desauto && chmod +x desauto\n", encoding="utf-8"
    )
    # The build links the key of the tree's native sources: the key tool and one source to hash.
    (root / "third_party" / "leon" / "src" / "desauto.c").write_text("int main(void) { return 0; }\n")
    (root / _KEY_TOOL).parent.mkdir(parents=True)
    shutil.copy(ROOT / _KEY_TOOL, root / _KEY_TOOL)
    return root / "scripts" / "build_leon.sh"


def _fake_python(path: Path, body: str) -> Path:
    """A `PYTHON` stub: the real interpreter for the build key tool, `body` for every other call."""
    path.write_text(
        f'#!/bin/sh\ncase "${{1:-}}" in *_native_build_key.py) exec "{sys.executable}" "$@";; esac\n{body}\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    ("python_body", "promoted"),
    [
        # The smoke check cannot import autkit (exit 2): promoted with a warning.
        ("printf 'skip\\tno autkit\\n'; exit 2", True),
        # It runs and fails: not promoted.
        ("printf 'fail\\tbroken\\n'; exit 1", False),
    ],
    ids=["skip", "fail"],
)
def test_leon_build_honours_job_limits_and_smoke_outcomes(tmp_path: Path, python_body: str, promoted: bool) -> None:
    script = _fake_leon_tree(tmp_path / "repo")
    # The final wrapper check reports a skipped import with exit 0, as autkit's own probe does.
    python = _fake_python(
        tmp_path / "python", "if grep -q 'smoke-check skipped' 2>/dev/null; then exit 0; fi\n" + python_body
    )
    env = {**os.environ, "PYTHON": str(python), "MAKEFLAGS": "s -j3 --jobserver-auth=9,9", "COMPILE": "cc"}
    env.pop("LEON_BUILD_JOBS", None)
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert "jobs=3" in proc.stdout, proc.stdout + proc.stderr
    native = tmp_path / "repo" / "third_party" / "leon" / "desauto.nativebin"
    assert (proc.returncode == 0) is promoted and native.exists() is promoted, proc.stdout + proc.stderr
    if promoted:
        assert "without a smoke check" in proc.stderr
    env["LEON_BUILD_JOBS"] = "2"
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert "jobs=2" in proc.stdout


def test_leon_build_links_the_key_of_the_native_sources(tmp_path: Path) -> None:
    from autkit._native_build_key import embedded_build_key, native_source_key

    repo = tmp_path / "repo"
    script = _fake_leon_tree(repo)
    leon_make = repo / "third_party" / "leon" / "src" / "Makefile"
    # Leon's make receives the key object as one more object of desauto.
    leon_make.write_text(
        "desauto: $(LEON_BUILD_KEY_OBJ)\n\tcc desauto.c $(LEON_BUILD_KEY_OBJ) -o desauto\n", encoding="utf-8"
    )
    # The smoke check cannot import autkit, and the final wrapper check reports that with exit 0.
    python = _fake_python(
        tmp_path / "python",
        "if grep -q 'smoke-check skipped' 2>/dev/null; then exit 0; fi\nprintf 'skip\\tno autkit\\n'; exit 2",
    )
    env = {**os.environ, "PYTHON": str(python), "COMPILE": "cc", "LEON_BUILD_JOBS": "1"}
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    native = repo / "third_party" / "leon" / "desauto.nativebin"
    first = native_source_key(repo)
    assert embedded_build_key(native) == first
    # Other sources, another key: the same command relinks desauto with it.
    (repo / "third_party" / "leon" / "src" / "desauto.c").write_text("int main(void) { return 1 - 1; }\n")
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert embedded_build_key(native) == native_source_key(repo) != first
    # Without an interpreter for the key tool the build stops and says what to set.
    env["PYTHON"] = str(tmp_path / "no-such-python")
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 1 and "cannot compute the native build key" in proc.stderr, proc.stderr


def test_leon_build_before_the_extensions_promotes_with_a_warning(tmp_path: Path) -> None:
    """`make build-leon` alone: the probe imports an extension `make build` makes, so the check cannot run."""
    script = _fake_leon_tree(tmp_path / "repo")
    package = tmp_path / "repo" / "src" / "autkit" / "automorphism"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "native_runtime.py").write_text(
        "def _desauto_smoke_path(path, *, tmp_dir):\n    raise ImportError('_stern_ge_lw_native is not built')\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHON": sys.executable, "COMPILE": "cc", "LEON_BUILD_JOBS": "1", "PYTHONPATH": ""}
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=120, check=False)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "without a smoke check: cannot run the Desauto probe (_stern_ge_lw_native is not built)" in proc.stderr
    assert "smoke-check skipped: cannot run the Desauto probe" in proc.stdout
    assert (tmp_path / "repo" / "third_party" / "leon" / "desauto.nativebin").exists()


@pytest.mark.parametrize("parent_jobs", ["-j1", "-j2", "-j"])
def test_leon_build_beneath_make_without_a_numeric_job_limit_runs_one_job(tmp_path: Path, parent_jobs: str) -> None:
    # GNU make before 4.2 (macOS ships 3.81) exports no -jN, and -j1 is never exported: beneath a real parent make
    # the Leon build must not fall back to every CPU (an 8-CPU probe gave an inner `make -j 8`).
    make = shutil.which("make")
    if make is None:
        pytest.skip("make is required")
    script = _fake_leon_tree(tmp_path / "repo")
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "nproc").write_text("#!/bin/sh\necho 8\n", encoding="utf-8")
    (stubs / "nproc").chmod(0o755)
    python = _fake_python(
        tmp_path / "python",
        "if grep -q 'smoke-check skipped' 2>/dev/null; then exit 0; fi\nprintf 'skip\\tno autkit\\n'; exit 2",
    )
    (tmp_path / "Makefile").write_text(f"leon:\n\t{script}\n", encoding="utf-8")
    env = {**os.environ, "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}", "PYTHON": str(python), "COMPILE": "cc"}
    for name in ("LEON_BUILD_JOBS", "MAKEFLAGS", "MFLAGS", "MAKELEVEL"):
        env.pop(name, None)
    proc = subprocess.run(
        [make, parent_jobs, "-C", str(tmp_path), "leon"], env=env, capture_output=True, text=True, timeout=120
    )
    output = proc.stdout + proc.stderr
    # GNU make >= 4.2 names -j2, which then bounds the build; otherwise one job.
    allowed = ("jobs=1", "jobs=2") if parent_jobs == "-j2" else ("jobs=1",)
    assert proc.returncode == 0 and any(jobs in output for jobs in allowed), output
    assert "jobs=8" not in output
    # Run directly (no parent make), the build still uses every CPU.
    direct = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=120)
    assert "jobs=8" in direct.stdout, direct.stdout + direct.stderr


def test_build_leon_runs_its_smoke_check_under_the_make_python() -> None:
    proc = _make("-n", "build-leon", "PYTHON=/opt/autkit-test/python")
    assert proc.returncode == 0 and 'PYTHON="/opt/autkit-test/python" ./scripts/build_leon.sh' in proc.stdout


def test_make_builds_for_the_environment_interpreter_and_says_so(tmp_path: Path) -> None:
    show = "include Makefile\n.PHONY: show\nshow:\n\t@echo '$(PYTHON)|$(PYTHON_CHOSEN_BY)|$(PY_EXT_SUFFIX)'\n"
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    base = {key: value for key, value in os.environ.items() if key not in ("PYTHON", "CONDA_PREFIX", "MAKEFLAGS")}
    active = {**base, "VIRTUAL_ENV": str(venv)}
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    # The active environment's interpreter, with the suffix of the extensions it loads.
    proc = _make("show", input=show, env=active)
    assert proc.stdout == f"{venv}/bin/python|VIRTUAL_ENV|{suffix}\n", proc.stdout + proc.stderr
    # An explicit PYTHON is used as given, on the command line and from the environment.
    proc = _make("show", f"PYTHON={sys.executable}", input=show, env=active)
    assert proc.stdout == f"{sys.executable}|PYTHON=|{suffix}\n", proc.stdout + proc.stderr
    proc = _make("show", input=show, env={**active, "PYTHON": sys.executable})
    assert proc.stdout == f"{sys.executable}|PYTHON=|{suffix}\n", proc.stdout + proc.stderr
    # An environment that is gone stops make; it does not fall back to another interpreter.
    proc = _make("show", input=show, env={**base, "VIRTUAL_ENV": str(tmp_path / "gone")})
    assert proc.returncode != 0 and proc.stdout == ""
    assert "has no bin/python" in proc.stderr and "no Python interpreter to build for" in proc.stderr

    # The build names its interpreter before it starts, and the extensions say which they are for.
    proc = _make("-n", "bootstrap", "PYTHON=/opt/autkit-test/python")
    assert proc.returncode == 0, proc.stderr
    assert 'echo "[autkit] building for /opt/autkit-test/python, chosen by PYTHON="' in proc.stdout
    proc = _make("-n", "build-python-native", f"PYTHON={sys.executable}")
    assert f'echo "[autkit] extensions built for {sys.executable} (*{suffix})"' in proc.stdout, proc.stderr

    # The sanitizer script names its extensions by its own interpreter's suffix, so it hands make that interpreter.
    sanitizer = (ROOT / "scripts" / "sanitize_native.sh").read_text(encoding="utf-8")
    assert sanitizer.count("\nmake ") == 1 and '\nmake -j"$JOBS" PYTHON="$PYTHON" ' in sanitizer


@pytest.mark.parametrize("fails", [True, False], ids=["analyser-fails", "clean"])
def test_cpp_lint_fails_on_analyser_failure_and_lints_the_graph_sources(tmp_path: Path, fails: bool) -> None:
    # A checkout without staged nauty headers (a pure-Python install): the graph sources read the bundled ones.
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "third_party").mkdir()
    (root / "scripts" / "lint_cpp.sh").write_text(
        (ROOT / "scripts" / "lint_cpp.sh").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (root / "src").symlink_to(ROOT / "src")
    (root / "third_party" / "nauty").symlink_to(ROOT / "third_party" / "nauty")
    seen = tmp_path / "seen"
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    # The stub parses graph_aut.cpp for real with the flags lint_cpp passes, so every nauty header it includes,
    # directly or through another header, must be among the extracted ones. Warnings are off: they come from the
    # host's own headers (a Python's pyconfig.h, say), not from what this checks.
    tidy = tmp_path / "clang-tidy"
    tidy.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "if args[0] == '--version':\n"
        "    print('stub LLVM version 0')\n"
        "    sys.exit(0)\n"
        f"with open({str(seen)!r}, 'a') as out:\n"
        "    out.write(args[1] + '\\n')\n"
        "if args[1].endswith('graph_aut.cpp'):\n"
        "    flags = [arg for arg in args[3:] if arg != '-fopenmp']\n"
        f"    parsed = subprocess.run([{compiler!r}, '-fsyntax-only', '-w', *flags, args[1]])\n"
        "    if parsed.returncode != 0:\n"
        "        sys.exit(3)\n"
        + ("print('LLVM ERROR: allocation failure')\nsys.exit(1)\n" if fails else "sys.exit(0)\n"),
        encoding="utf-8",
    )
    tidy.chmod(0o755)
    env = {**os.environ, "CLANG_TIDY": str(tidy), "PYTHON": sys.executable}
    proc = subprocess.run(
        ["bash", str(root / "scripts" / "lint_cpp.sh")], env=env, capture_output=True, text=True, timeout=300
    )
    output = proc.stdout + proc.stderr
    assert "src/cpp/core/graph/graph_aut.cpp" in seen.read_text(encoding="utf-8").split()
    assert "clang-tidy exited 3" not in output, output
    if fails:
        assert proc.returncode == 1 and "LLVM ERROR: allocation failure" in output and "failed clang-tidy" in output
    else:
        assert proc.returncode == 0 and "lint_cpp: clean" in output, output
