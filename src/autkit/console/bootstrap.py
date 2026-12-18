"""Build the native helpers of one capability profile in a source checkout."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shlex
import subprocess
import sys
import sysconfig
from collections.abc import Sequence
from pathlib import Path

from ..runtime.install_paths import checkout_root, missing_source_tree_entries
from .doctor import INSTALL_PROFILES, PROFILE_SPECS

# `requires-python` of pyproject.toml.
MINIMUM_PYTHON = (3, 10)
_DEFAULT_JOB_CAP = 4
_MEMORY_BYTES_PER_JOB = 2 * 1024**3


def _sysconf_int(name: str) -> int:
    try:
        return int(os.sysconf(name))
    except (AttributeError, OSError, TypeError, ValueError):
        return 0


def _available_memory_bytes() -> int | None:
    """Return a conservative memory estimate without optional dependencies."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            kib = int(parts[1])
                            if kib > 0:
                                return kib * 1024
                        break
        except (OSError, ValueError):
            pass
    page_size = _sysconf_int("SC_PAGE_SIZE")
    if page_size <= 0:
        return None
    for name, divisor in (("SC_AVPHYS_PAGES", 1), ("SC_PHYS_PAGES", 2)):
        pages = _sysconf_int(name)
        if pages > 0:
            return (page_size * pages) // divisor
    return None


def _default_jobs(
    *,
    cpu_count: int | None = None,
    available_memory_bytes: int | None = None,
) -> int:
    """Return a conservative CPU- and memory-capped build parallelism."""
    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    memory = _available_memory_bytes() if available_memory_bytes is None else int(available_memory_bytes)
    memory_jobs = _DEFAULT_JOB_CAP if memory is None else max(1, int(memory) // _MEMORY_BYTES_PER_JOB)
    return max(1, min(cpus, _DEFAULT_JOB_CAP, memory_jobs))


def _requested_root(requested_root: str = "") -> Path:
    """The `--root` directory, or the checkout this package runs from."""
    package_dir = Path(__file__).resolve().parent.parent
    return Path(requested_root or checkout_root(package_dir) or package_dir).expanduser().resolve()


def resolve_source_root(requested_root: str = "") -> Path:
    """Resolve the source checkout root used for native builds."""
    root = _requested_root(requested_root)
    missing = missing_source_tree_entries(root)
    if missing:
        rels = ", ".join(missing[:4])
        if len(missing) > 4:
            rels += ", ..."
        raise FileNotFoundError(
            "the native build needs an autkit source checkout with the native build files present. "
            f"Checked root: {root}. Missing: {rels}"
        )
    return root


def build_commands(
    *,
    root: str | os.PathLike[str],
    python_executable: str,
    jobs: int | None,
    skip_leon: bool,
    with_nauty: bool,
    openmp: bool | None,
    portable: bool,
    run_doctor: bool,
    profile: str = "development",
) -> list[list[str]]:
    """Return the subprocess commands used by the bootstrap flow."""
    root_path = Path(root).expanduser().resolve()
    profile_key = str(profile)
    if profile_key not in INSTALL_PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose one of: {', '.join(INSTALL_PROFILES)}")
    jobs_value = max(1, int(jobs or _default_jobs()))
    commands: list[list[str]] = []
    spec = PROFILE_SPECS[profile_key]
    if with_nauty and spec.nauty:
        graph_cmd = [str(root_path / "scripts" / "build_nauty.sh"), "--jobs", str(jobs_value)]
        if portable:
            graph_cmd.append("--portable")
        commands.append(graph_cmd)

    make_base = [
        "make",
        "-C",
        str(root_path),
        f"PYTHON={python_executable}",
    ]
    if openmp is not None:
        make_base.append(f"OPENMP={1 if openmp else 0}")
    make_base.extend(
        [
            f"PORTABLE={1 if portable else 0}",
            "-j",
            str(jobs_value),
        ]
    )
    targets = spec.make_targets
    if targets:
        commands.append([*make_base, *targets])
    build_leon = not skip_leon and spec.leon
    if build_leon:
        # The `large` Leon profile is the default for its 128-point Schreier
        # base and its NDEBUG -O3 build (PORTABLE=1 keeps the redistributable
        # baseline through the Makefile).
        # Leon runs its own make: the job count reaches it explicitly.
        commands.append([*make_base, f"LEON_BUILD_JOBS={jobs_value}", "build-leon"])

    if run_doctor:
        commands.append(
            [
                str(python_executable),
                "-m",
                "autkit.console.doctor",
                "--profile",
                profile_key,
            ]
        )
    return commands


def _missing_build_packages() -> list[str]:
    """The packages the native build needs in this interpreter and does not find.

    They are the build requirements of pyproject.toml: nanobind's headers and
    sources for the extensions, and NumPy (with psutil on macOS) for the
    checks that run a built helper. pip installs them into its build
    environment; `make` uses the interpreter it is given.
    """
    needed = ["nanobind", "numpy", *(["psutil"] if sys.platform == "darwin" else [])]
    return [name for name in needed if importlib.util.find_spec(name) is None]


def _format_command(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def main(argv: Sequence[str] | None = None) -> int:
    """Build a native capability profile from the command line.

    Args:
        argv: Arguments; None reads sys.argv.

    Returns:
        The shell exit code.

    Raises:
        SystemExit: The interpreter is older than the package supports or
            lacks a package the build needs, or a build step failed.
    """
    if sys.version_info < MINIMUM_PYTHON:
        # `make` reaches this with whatever `python` names; pip checks the same bound from pyproject.toml.
        wanted, found = ".".join(map(str, MINIMUM_PYTHON)), ".".join(map(str, sys.version_info[:3]))
        raise SystemExit(
            f"autkit needs Python {wanted} or newer and {sys.executable} is {found}; "
            "run make with PYTHON=<a newer interpreter>, or activate an environment that has one."
        )
    parser = argparse.ArgumentParser(prog="python -m autkit.console.bootstrap", description=__doc__)
    parser.add_argument(
        "--root",
        default="",
        help="path to the autkit source checkout to build (defaults to the active checkout when detected)",
    )
    parser.add_argument(
        "--profile",
        choices=INSTALL_PROFILES,
        default="minimal",
        help="capability profile to build",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="parallel build jobs (default: min(CPUs, 4, available-memory/2GiB))",
    )
    parser.add_argument(
        "--skip-leon",
        action="store_true",
        help="build only the native helpers and skip the Leon desauto backend",
    )
    parser.add_argument(
        "--skip-nauty",
        action="store_true",
        help="skip the default nauty graph-backend bootstrap step",
    )
    parser.add_argument(
        "--openmp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable or disable OpenMP explicitly (default: let Make detect compiler support)",
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="omit host tuning (-march/-mtune=native on x86, -mcpu=native on ARM)",
    )
    parser.add_argument(
        "--no-doctor",
        action="store_true",
        help="skip the final install-health report",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the build plan without executing it")
    args = parser.parse_args(argv)

    profile = str(args.profile)
    # The pure-Python profile builds nothing, so it needs no source checkout.
    root = _requested_root(str(args.root)) if profile == "minimal" else resolve_source_root(str(args.root))
    jobs = max(1, int(args.jobs or _default_jobs()))
    commands = build_commands(
        root=root,
        python_executable=sys.executable,
        jobs=jobs,
        skip_leon=bool(args.skip_leon),
        with_nauty=not bool(args.skip_nauty),
        openmp=args.openmp,
        portable=bool(args.portable),
        run_doctor=not bool(args.no_doctor),
        profile=profile,
    )

    missing = [] if profile == "minimal" or args.dry_run else _missing_build_packages()
    if missing:
        raise SystemExit(
            f"the native build needs {', '.join(missing)} in {sys.executable}; install them with "
            f"`{sys.executable} -m pip install {' '.join(missing)}` and run make again, or let "
            "`python -m pip install -e '.[dev]'` install them and build."
        )
    print(f"[autkit bootstrap] source root: {root}", flush=True)
    print(
        f"[autkit bootstrap] python: {sys.executable} (Python {platform.python_version()}, "
        f"extensions *{sysconfig.get_config_var('EXT_SUFFIX')})",
        flush=True,
    )
    print(f"[autkit bootstrap] profile: {profile}", flush=True)
    print(f"[autkit bootstrap] jobs: {jobs}", flush=True)
    for cmd in commands:
        print(f"[autkit bootstrap] {_format_command(cmd)}", flush=True)
        if not args.dry_run:
            status = subprocess.run(cmd, check=False).returncode
            if status:
                # The step printed its own error just above: end with one line that names it.
                raise SystemExit(f"[autkit bootstrap] this step failed (exit {status}): {_format_command(cmd)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
