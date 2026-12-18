"""Setuptools build hook: build the native backend and ship it in the package.

Every install (`pip install .`, `pip install -e .`, wheel builds) runs the
`development` bootstrap profile through `autkit.console.bootstrap`, the same
entry point as `make`: every C++ helper, the nanobind extensions, nauty/Traces
and Leon `desauto`.

- A regular (wheel) build copies the native build inputs into a private
  temporary tree, bootstraps there, and ships the helpers in `autkit/_bin` and
  the extensions next to the package modules, so concurrent builds never share
  or package each other's artifacts.
- An editable build bootstraps the checkout itself under a lock and keeps
  using its `bin/` and `src/autkit`; strict editable mode links them.
- The source archive records root and group 0 as the owner of its members.

`AUTKIT_PURE_PYTHON=1` skips the native build. `PORTABLE=1` and `OPENMP=0/1`
are forwarded like `make` switches. `python -m build` reuses `build/lib`, so
the hook also prunes the package build tree before copying the sources.
"""

from __future__ import annotations

import contextlib
import os
import platform
import shlex
import shutil
import sys
import sysconfig
import tempfile
from collections.abc import Iterator
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

try:
    import grp
except ImportError:  # pragma: no cover - Windows
    grp = None  # type: ignore[assignment]

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
from setuptools.command.sdist import sdist as _sdist

ROOT = Path(__file__).resolve().parent
# Inputs of the native build, relative to the source root.
NATIVE_BUILD_INPUTS = (
    "Makefile",
    "scripts",
    "src/cpp",
    "src/autkit",
    "third_party/leon",
    "third_party/nauty",
)
EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
_MACOS_ARCH_SUFFIXES = ("universal2", "universal", "intel", "fat3", "fat64", "fat32", "fat", "x86_64", "arm64")


def _pure_python() -> bool:
    return os.environ.get("AUTKIT_PURE_PYTHON") == "1"


def _require_toolchain() -> None:
    tools = ["make"]
    for var, default in (("CXX", "g++"), ("CC", "cc")):
        tools.append((shlex.split(os.environ.get(var, "")) or [default])[0])
    missing = [tool for tool in tools if shutil.which(tool) is None]
    if missing:
        raise SystemExit(
            f"autkit builds its C++ backend during installation and could not find: {', '.join(missing)}. "
            "Install make and a C++17 compiler (Xcode Command Line Tools on macOS, build-essential on "
            "Debian/Ubuntu) or set CXX/CC, then retry. AUTKIT_PURE_PYTHON=1 installs the pure-Python "
            "package without the native search engines."
        )


def _bootstrap(root: Path, *, default_portable: bool = False) -> None:
    """Build the `development` profile in `root` with `autkit.console.bootstrap`."""
    _require_toolchain()
    # In-process import: pip's isolated build environment drops PYTHONPATH.
    sys.path.insert(0, str(root / "src"))
    from autkit.console.bootstrap import main

    argv = ["--root", str(root), "--profile", "development", "--no-doctor"]
    portable_env = os.environ.get("PORTABLE")
    if portable_env is None:
        portable_env = os.environ.get("AUTKIT_PORTABLE")
    portable = default_portable if portable_env is None else (portable_env == "1")
    if portable:
        argv.append("--portable")
    if os.environ.get("OPENMP") in {"0", "1"}:
        argv.append("--openmp" if os.environ["OPENMP"] == "1" else "--no-openmp")
    main(argv)


def _packaged_helpers(root: Path) -> tuple[str, ...]:
    """Every helper the Makefile `build` and Leon targets produce."""
    sys.path.insert(0, str(root / "src"))
    from autkit.bindings._runtime import KNOWN_NATIVE_EXECUTABLES

    return (*KNOWN_NATIVE_EXECUTABLES, "desauto.nativebin")


def _record_native_build_key(root: Path, bin_dir: Path) -> None:
    """Write the key of the native sources under `root`, which its build linked into every helper.

    The installed package has no sources to hash: it holds its helpers to
    this record (`autkit.runtime.native_build`).
    """
    sys.path.insert(0, str(root / "src"))
    from autkit._native_build_key import RECORDED_KEY_NAME, native_source_key

    (bin_dir / RECORDED_KEY_NAME).write_text(native_source_key(root) + "\n", encoding="ascii")


def _native_module_names(root: Path) -> list[str]:
    sys.path.insert(0, str(root / "src"))
    from autkit._native_modules import NATIVE_EXTENSION_NAMES

    return list(NATIVE_EXTENSION_NAMES)


_SOURCE_SUFFIXES = (".sh", ".py", ".pyi", ".c", ".h", ".cpp", ".hpp", ".gz", ".txt", ".md", ".typed", ".leon")
_SOURCE_FILENAMES = {"Makefile", "COPYRIGHT"}


def _skip_generated(directory: str, names: list[str]) -> list[str]:
    """`copytree` filter: drop build products, caches and stamps."""
    skipped = []
    for name in names:
        path = os.path.join(directory, name)
        generated = (
            name == "__pycache__"
            or name.startswith(".")
            or name.endswith((".o", ".a", ".so", ".dylib", ".pyd", ".dll", ".lib", ".exp", ".obj", ".pdb"))
        )
        executable = (
            os.path.isfile(path)
            and os.access(path, os.X_OK)
            and name not in _SOURCE_FILENAMES
            and not name.endswith(_SOURCE_SUFFIXES)
        )
        if generated or executable:
            skipped.append(name)
    return skipped


@contextlib.contextmanager
def _checkout_build_lock() -> Iterator[None]:
    """Serialise editable builds, which write the checkout's shared outputs."""
    if fcntl is None:
        yield
        return
    lock_path = ROOT / "build" / ".native-build.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _native_mapping(package: Path, root: Path) -> dict[str, str]:
    """Map packaged native outputs under `package` to their files in `root`."""
    mapping = {str(package / "_bin" / name): str(root / "bin" / name) for name in _packaged_helpers(root)}
    for name in _native_module_names(root):
        mapping[str(package / f"{name}{EXT_SUFFIX}")] = str(root / "src" / "autkit" / f"{name}{EXT_SUFFIX}")
    return mapping


class BuildPyWithNative(_build_py):
    """Copy the Python sources, then build and stage the native backend."""

    def run(self) -> None:
        build_lib = Path(self.build_lib)
        shutil.rmtree(build_lib / "autkit", ignore_errors=True)
        super().run()
        if self.editable_mode or _pure_python():
            return
        with tempfile.TemporaryDirectory(prefix="autkit-native-") as tmp:
            stage = Path(tmp)
            for rel in NATIVE_BUILD_INPUTS:
                source = ROOT / rel
                if source.is_dir():
                    shutil.copytree(source, stage / rel, ignore=_skip_generated)
                else:
                    (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, stage / rel)
            # Wheel builds default to portable runtime-dispatched binaries so
            # redistributed platform wheels do not emit host-only ISA opcodes;
            # set PORTABLE=0 to build a host-tuned wheel explicitly.
            _bootstrap(stage, default_portable=True)
            (build_lib / "autkit" / "_bin").mkdir(parents=True, exist_ok=True)
            for target, source in _native_mapping(build_lib / "autkit", stage).items():
                # Resolve the build tree's relative symlinks into real files.
                shutil.copy2(Path(source).resolve(strict=True), target)
            _record_native_build_key(stage, build_lib / "autkit" / "_bin")

    def get_outputs(self, include_bytecode: bool = True) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode))
        if self.editable_mode and not _pure_python():
            outputs.extend(_native_mapping(Path(self.build_lib) / "autkit", ROOT))
        return outputs

    def get_output_mapping(self) -> dict[str, str]:
        mapping = dict(super().get_output_mapping())
        if self.editable_mode and not _pure_python():
            mapping.update(_native_mapping(Path(self.build_lib) / "autkit", ROOT))
        return mapping


class EditableWheelWithNative(_editable_wheel):
    """Build the native backend in the checkout before the editable wheel.

    setuptools runs `build_py` of an editable build under a handler that turns
    errors into warnings, so the build happens here where a failure is fatal.
    """

    def run(self) -> None:
        if not _pure_python():
            with _checkout_build_lock():
                _bootstrap(ROOT)
        super().run()


class BdistWheelNative(_bdist_wheel):
    """Tag macOS wheels with the architecture the helpers were compiled for.

    A universal2 interpreter would otherwise label single-architecture
    binaries as universal2.
    """

    def get_tag(self) -> tuple[str, str, str]:
        python, abi, plat = super().get_tag()
        explicit_cross = "_PYTHON_HOST_PLATFORM" in os.environ or "-arch " in os.environ.get("ARCHFLAGS", "")
        if plat.startswith("macosx_") and not _pure_python() and not explicit_cross:
            for arch in _MACOS_ARCH_SUFFIXES:
                if plat.endswith(f"_{arch}"):
                    plat = f"{plat[: -len(arch)]}{platform.machine()}"
                    break
        return python, abi, plat


class SdistRootOwner(_sdist):
    """Record root and its group as the owner of every source-archive member.

    Group 0 is `root` on Linux and `wheel` on macOS.
    """

    def initialize_options(self) -> None:
        super().initialize_options()
        self.owner = "root"
        self.group = grp.getgrgid(0).gr_name if grp is not None else "root"


class NativeDistribution(Distribution):
    """Tag wheels for the build platform: they carry compiled helpers."""

    def has_ext_modules(self) -> bool:
        return not _pure_python()


setup(
    cmdclass={
        "build_py": BuildPyWithNative,
        "editable_wheel": EditableWheelWithNative,
        "bdist_wheel": BdistWheelNative,
        "sdist": SdistRootOwner,
    },
    distclass=NativeDistribution,
)
