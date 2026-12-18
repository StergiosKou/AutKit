"""Bounded compile/run support for small native correctness harnesses."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import pytest
from _test_paths import ROOT

# Desauto's supervisor is a fork of the calling process that holds the pages its parent writes afterwards
# (copy-on-write). With pages larger than 16 KiB that can pass the 64 MB helper floor while a busy test process
# runs, so the tests that run Desauto under a few-MB budget do not run there.
skip_on_large_pages = pytest.mark.skipif(
    sys.platform.startswith("linux") and os.sysconf("SC_PAGE_SIZE") > 16384,
    reason="the 64 MB helper floor is too tight for Desauto's supervisor with pages larger than 16 KiB",
)


def run_native(command: Sequence[str | Path], *, timeout: float) -> subprocess.CompletedProcess[str]:
    """Run a harness command; preserve complete diagnostics on failure."""
    result = subprocess.run(
        [str(arg) for arg in command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@cache
def working_asan_compiler() -> tuple[str, ...] | None:
    """Return a C++17 compiler whose ASan runtime executes a minimal binary, or None."""
    import tempfile

    candidates: list[tuple[str, ...]] = []
    configured = os.environ.get("CXX")
    if configured:
        parsed = tuple(shlex.split(configured))
        if parsed:
            candidates.append(parsed)
    else:
        for name in ("c++", "clang++", "/opt/homebrew/opt/llvm/bin/clang++", "/usr/local/opt/llvm/bin/clang++", "g++"):
            found = name if os.path.isabs(name) and os.access(name, os.X_OK) else shutil.which(name)
            if found and (found,) not in candidates:
                candidates.append((found,))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "probe.cpp"
        exe = Path(tmp) / "probe"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        for candidate in candidates:
            compile_res = subprocess.run(
                [*candidate, "-std=c++17", "-fsanitize=address", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if compile_res.returncode != 0:
                continue
            try:
                run_res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
            except subprocess.TimeoutExpired:
                continue
            if run_res.returncode == 0:
                return candidate
    return None


def compile_cpp(
    source: Path,
    binary: Path,
    *,
    flags: Sequence[str] = (),
    includes: Sequence[Path] = (),
    timeout: float = 30,
) -> Path:
    """Compile C++17 with caller-owned optimization and platform flags."""
    if any("address" in flag and flag.startswith("-fsanitize=") for flag in flags):
        asan_cc = working_asan_compiler()
        if asan_cc is None:
            pytest.skip("no C++17 compiler with a working AddressSanitizer runtime found")
        compiler = list(asan_cc)
    else:
        configured = os.environ.get("CXX")
        compiler = shlex.split(configured) if configured else []
        if not configured:
            available = shutil.which("c++") or shutil.which("g++")
            if available is None:
                pytest.skip("a C++17 compiler is required")
            compiler = [available]
        if not compiler:
            raise ValueError("CXX must name a compiler")
    run_native(
        [
            *compiler,
            "-std=c++17",
            *flags,
            *(arg for path in includes for arg in ("-I", str(path))),
            source,
            "-o",
            binary,
        ],
        timeout=timeout,
    )
    return binary


def openmp_preprocessor() -> tuple[str, tuple[str, ...]] | None:
    """Resolve a compiler and the same OpenMP flag policy as the Makefile."""
    candidates = (
        ("c++", "g++-15", "g++-14", "g++-13", "g++-12", "g++")
        if openmp_home() is not None
        else ("g++-15", "g++-14", "g++-13", "g++-12", "g++", "c++")
    )
    seen: set[str] = set()
    for candidate in candidates:
        compiler = shutil.which(candidate)
        if compiler is None or compiler in seen:
            continue
        seen.add(compiler)
        version = subprocess.run(
            [compiler, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        flags = ("-Xpreprocessor", "-fopenmp") if "Apple clang" in version else ("-fopenmp",)
        probe = subprocess.run(
            [compiler, *flags, "-dM", "-E", "-x", "c++", "-"],
            input="",
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode == 0 and "#define _OPENMP " in probe.stdout:
            return compiler, flags
    return None


@cache
def openmp_home() -> Path | None:
    """The libomp prefix the Makefile links against: `OPENMP_HOME`, else the Makefile's own detection."""
    configured = os.environ.get("OPENMP_HOME", "").strip()
    if not configured:
        probe = subprocess.run(
            ["make", "-s", "--no-print-directory", "-f", "Makefile", "-f", "-", "autkit-print-openmp-home"],
            input="autkit-print-openmp-home:\n\t@echo $(OPENMP_HOME)\n",
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        configured = probe.stdout.strip() if probe.returncode == 0 else ""
    prefix = Path(configured) if configured else None
    return prefix if prefix is not None and (prefix / "include" / "omp.h").is_file() else None


def openmp_toolchain() -> tuple[str, list[str], list[str]]:
    """Resolve the existing OpenMP compile and link policy for runtime tests."""
    resolved = openmp_preprocessor()
    if resolved is None:
        pytest.skip("an OpenMP compiler is required")
    compiler, openmp_flags = resolved
    flags = list(openmp_flags)
    libraries: list[str] = []
    if "-Xpreprocessor" in flags:
        prefix = openmp_home()
        if prefix is None:
            pytest.skip("Apple clang requires an installed libomp development runtime (set OPENMP_HOME)")
        flags.append(f"-I{prefix / 'include'}")
        libraries.extend([f"-L{prefix / 'lib'}", f"-Wl,-rpath,{prefix / 'lib'}", "-lomp"])
    return compiler, flags, libraries


def desauto_available() -> bool:
    """Whether a repository or PATH Desauto executable is available."""
    return (ROOT / "bin" / "desauto").exists() or shutil.which("desauto") is not None
