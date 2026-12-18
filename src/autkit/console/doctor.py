"""Profile-aware install-health checks for autkit workflows."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import sysconfig
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

from .._native_modules import NATIVE_EXTENSION_NAMES
from ..bindings import _runtime as binding_runtime
from ..runtime import native_build
from ..runtime._decoded import object_mapping
from ..runtime.install_paths import looks_like_source_tree, missing_source_tree_entries
from ..runtime.runtime_paths import scratch_dir


class _ProfileStatus(TypedDict):
    ready: bool
    required_helpers: list[str]
    missing: list[str]


# Every helper executable, named as the report shows it; Leon's desauto has a
# wrapper and the native binary it resolves to.
_HELPERS: tuple[tuple[str, str], ...] = (
    *(
        ("desauto.wrapper" if name == "desauto" else name, path)
        for name, path in binding_runtime.KNOWN_NATIVE_EXECUTABLES.items()
    ),
    ("desauto.nativebin", binding_runtime.DESAUTO_LOCALBIN_PATH),
)

_GRAPH_HELPERS = frozenset({"graph_aut"})


@dataclass(frozen=True)
class InstallProfile:
    """What one install profile builds and which helpers it requires.

    `make_targets` are the native targets the bootstrap builds, `leon` and
    `nauty` whether it also builds Leon's desauto and the bundled nauty, and
    `helpers` the executables `autkit doctor` requires.
    """

    make_targets: tuple[str, ...]
    helpers: frozenset[str]
    leon: bool = False
    nauty: bool = False


# `minimal` is the pure-Python package; `development` the full native build
# that `pip install` and `make` produce.
PROFILE_SPECS: Mapping[str, InstallProfile] = {
    "minimal": InstallProfile((), frozenset()),
    "development": InstallProfile(("build",), frozenset(name for name, _path in _HELPERS), leon=True, nauty=True),
}
INSTALL_PROFILES = tuple(PROFILE_SPECS)

_PYTHON_MODULES: tuple[str, ...] = (
    "numpy",
    "nanobind",
    "qiskit",
    "stim",
    "scipy",
    "pytest",
    "mypy",
)


def _normalize_profile(profile: str) -> str:
    key = str(profile)
    if key not in INSTALL_PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose one of: {', '.join(INSTALL_PROFILES)}")
    return key


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(str(name)) is not None


def _stale_note(path: str | None) -> str:
    """Why the package refuses to run the binary at `path`; empty for a current or absent one."""
    if not path:
        return ""
    try:
        native_build.require_current_build(path)
    except native_build.StaleNativeBuildError as exc:
        return str(exc)
    return ""


def stale_native_builds() -> list[str]:
    """One note per helper or extension of this package that was built from other native sources.

    The package refuses to run these (`runtime.native_build`); the list is empty for a current
    build and for a package without native binaries. Nothing is imported or launched.
    """
    paths = [binding_runtime.resolve_cmd_path(path) for _name, path in _HELPERS]
    for name in NATIVE_EXTENSION_NAMES:
        spec = importlib.util.find_spec(f"autkit.{name}")
        if spec is not None and spec.origin:
            paths.append(spec.origin)
    # The Desauto launcher and its binary give one note.
    return list(dict.fromkeys(note for note in map(_stale_note, paths) if note))


def _native_extension_status(name: str, *, load: bool) -> tuple[bool, str, str]:
    """Return `(ok, note, stale)`: a presence probe, or a real import when `load`.

    `stale` says why a present extension is refused (`_stale_note`); such an extension is not ok.
    """
    spec = importlib.util.find_spec(f"autkit.{name}")
    stale = _stale_note(None if spec is None else spec.origin)
    if stale:
        return False, stale, stale
    if not load:
        return spec is not None, "presence-only probe; import deferred", ""
    try:
        importlib.import_module(f"autkit.{name}")
    except ImportError as exc:
        return False, f"import failed: {exc}", ""
    return True, "imported", ""


def _helper_status(name: str, path: str, *, required: bool) -> dict[str, object]:
    resolved = binding_runtime.resolve_cmd_path(str(path))
    present = binding_runtime.has_executable(resolved)
    stale = _stale_note(resolved) if present else ""
    return {
        "name": str(name),
        "path": str(path),
        "resolved": str(resolved),
        "ok": bool(present and not stale),
        "stale": stale,
        "required": bool(required),
        "hint": binding_runtime.NATIVE_HELPER_INSTALL_HINT,
    }


def _desauto_resolution_status(*, tmp_dir: str, smoke: bool) -> dict[str, object]:
    wrapper = str(binding_runtime.DESAUTO_WRAPPER_PATH)
    if smoke:
        # The smoke path opts into the heavy exact engine; the presence-only
        # doctor skips this import.
        from ..automorphism.native_runtime import _desauto_smoke_path, resolve_working_desauto_path

        resolved, note = resolve_working_desauto_path(wrapper, tmp_dir=tmp_dir)
        ok = binding_runtime.has_executable(resolved)
        smoke_ok = False
        smoke_note = ""
        if ok:
            smoke_ok, smoke_note = _desauto_smoke_path(resolved, tmp_dir=tmp_dir)
            ok = bool(smoke_ok)
        return {
            "requested": wrapper,
            "resolved": str(resolved),
            "ok": bool(ok),
            "smoke_ok": bool(smoke_ok),
            "smoke_status": "passed" if smoke_ok else "failed",
            "note": str(note),
            "smoke_note": str(smoke_note),
        }
    resolved = binding_runtime.resolve_cmd_path(wrapper)
    if binding_runtime.has_executable(resolved):
        note = "desauto wrapper is present"
    else:
        local_binary = binding_runtime.resolve_cmd_path(binding_runtime.DESAUTO_LOCALBIN_PATH)
        if binding_runtime.has_executable(local_binary):
            resolved = local_binary
            note = "desauto.nativebin is present without wrapper"
        else:
            note = "desauto is missing"
    return {
        "requested": wrapper,
        "resolved": str(resolved),
        "ok": bool(binding_runtime.has_executable(resolved)),
        "smoke_ok": None,
        "smoke_status": "not_run",
        "note": str(note),
        "smoke_note": "",
    }


def _repair_command(profile: str) -> str:
    """How to rebuild for this interpreter: an installed package reinstalls, a source checkout runs `make`."""
    return f"{native_build.rebuild_command()} && autkit doctor --profile {profile}"


def build_install_report(
    *,
    profile: str = "minimal",
    tmp_dir: str | None = None,
    smoke_desauto: bool = False,
) -> dict[str, object]:
    """Return a capability report for one install profile."""
    tmp_dir = scratch_dir(tmp_dir)
    selected = _normalize_profile(profile)
    if smoke_desauto and not PROFILE_SPECS[selected].leon:
        raise ValueError("--smoke-desauto requires profile 'development'")
    required_helpers = PROFILE_SPECS[selected].helpers
    helper_rows = [_helper_status(name, path, required=name in required_helpers) for name, path in _HELPERS]
    helper_by_name = {str(item["name"]): item for item in helper_rows}
    python_modules = [
        {
            "name": name,
            "ok": bool(_module_available(name)),
            "required": name == "numpy",
        }
        for name in _PYTHON_MODULES
    ]
    python_by_name = {str(item["name"]): item for item in python_modules}
    exact_backend = _desauto_resolution_status(
        tmp_dir=tmp_dir,
        smoke=bool(smoke_desauto),
    )

    def profile_status(profile_name: str) -> _ProfileStatus:
        required = PROFILE_SPECS[profile_name].helpers
        missing = [name for name in sorted(required) if not bool(helper_by_name[name].get("ok", False))]
        if not bool(python_by_name["numpy"].get("ok", False)):
            missing.insert(0, "python:numpy")
        return {
            "ready": not missing,
            "required_helpers": sorted(required),
            "missing": missing,
        }

    profiles = {name: profile_status(name) for name in INSTALL_PROFILES}
    selected_status = profiles[selected]
    repo_root = binding_runtime.CHECKOUT_DIR or ""
    source_tree_missing = missing_source_tree_entries(repo_root)
    source_tree_ready = looks_like_source_tree(repo_root)
    # The development profile is the full build: every extension must import.
    extensions_required = selected == "development"
    native_extensions = []
    for name in NATIVE_EXTENSION_NAMES:
        present, note, stale = _native_extension_status(name, load=extensions_required)
        native_extensions.append(
            {
                "name": name,
                "ok": present,
                "present": present,
                "required": extensions_required,
                "note": note,
                "stale": stale,
            }
        )
    missing_extensions = [f"extension:{item['name']}" for item in native_extensions if not item["ok"]]
    if extensions_required and missing_extensions:
        selected_status["ready"] = False
        selected_status["missing"].extend(missing_extensions)
    # A binary built from other native sources is refused at run time, whichever profile asked.
    stale_native = stale_native_builds()
    if stale_native:
        selected_status["ready"] = False
    core_helpers = [item for item in helper_rows if str(item["name"]) not in _GRAPH_HELPERS]
    optional_helpers = [item for item in helper_rows if str(item["name"]) in _GRAPH_HELPERS]
    if smoke_desauto and not bool(exact_backend.get("ok", False)):
        selected_status["ready"] = False
        selected_status["missing"].append("desauto.smoke")
    return {
        "profile": selected,
        "ready": bool(selected_status["ready"]),
        "core_ready": all(
            bool(helper_by_name[name].get("ok", False)) for name in required_helpers if name not in _GRAPH_HELPERS
        ),
        "python_ready": bool(python_by_name["numpy"].get("ok", False)),
        "repair_command": _repair_command(selected),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "extension_suffix": sysconfig.get_config_var("EXT_SUFFIX") or "",
        },
        # Extensions built for another interpreter, when this one lacks one: it loads none of them.
        "other_interpreter_builds": native_build.other_interpreter_builds() if missing_extensions else [],
        "repo_root": repo_root,
        "native_bin_dir": str(binding_runtime.NATIVE_BIN_DIR),
        "source_tree": {
            "root": repo_root,
            "ok": source_tree_ready,
            # Only a checkout without packaged helpers builds from the source tree.
            "required": selected != "minimal" and binding_runtime.NATIVE_BIN_DIR != binding_runtime.PACKAGE_BIN_DIR,
            "missing": source_tree_missing,
        },
        "profiles": profiles,
        "core_helpers": core_helpers,
        "optional_helpers": optional_helpers,
        "python_modules": python_modules,
        "native_extensions": native_extensions,
        "stale_native": stale_native,
        "exact_backend": exact_backend,
    }


def _report_rows(value: object) -> list[Mapping[str, object]]:
    """Return mapping rows from one report list."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def format_install_report(report: Mapping[str, object]) -> str:
    """Render one profile-aware install-health report."""
    is_ready = bool(report.get("ready", False))
    profile = str(report.get("profile", "minimal"))
    lines = [f"autkit doctor [{profile}]: {'ready' if is_ready else 'setup needed'}"]
    if not binding_runtime.PACKAGED_NATIVE:
        # A source checkout: name it and say how to repair it in place.
        lines.append(f"repo root: {report.get('repo_root', '')}")
    python = object_mapping(report.get("python"))
    lines.append(
        f"python: {python.get('executable', '')} (Python {python.get('version', '')}, "
        f"extensions *{python.get('extension_suffix', '')})"
    )
    lines.append(f"native helpers: {report.get('native_bin_dir', '')}")
    other_builds = report.get("other_interpreter_builds")
    if isinstance(other_builds, list) and other_builds:
        lines.append(
            f"extensions built for another interpreter (*.{', *.'.join(map(str, other_builds))}): "
            "this one loads none of them"
        )
    if not is_ready:
        lines.append(f"repair command: {report.get('repair_command', _repair_command(profile))}")
    if not binding_runtime.PACKAGED_NATIVE:
        source_tree = object_mapping(report.get("source_tree"))
        required_label = "required" if bool(source_tree.get("required", False)) else "optional"
        lines.append(
            f"source tree ({required_label}): "
            f"{'ok' if bool(source_tree.get('ok', False)) else 'missing'} "
            f"[{source_tree.get('root', '')}]"
        )
    profiles = object_mapping(report.get("profiles"))
    lines.extend(["", "capability profiles:"])
    for name in INSTALL_PROFILES:
        profile_status = object_mapping(profiles.get(name))
        label = "ready" if bool(profile_status.get("ready", False)) else "missing"
        profile_missing = profile_status.get("missing", [])
        missing = ", ".join(str(item) for item in (profile_missing if isinstance(profile_missing, list) else []))
        suffix = f" ({missing})" if missing else ""
        lines.append(f"  - {name}: {label}{suffix}")

    helper_rows = [
        *_report_rows(report.get("core_helpers")),
        *_report_rows(report.get("optional_helpers")),
    ]
    required_helpers = {
        name
        for name, status in ((str(item.get("name", "")), bool(item.get("required", False))) for item in helper_rows)
        if status
    }
    lines.extend(["", "selected profile helpers:"])
    if not required_helpers:
        lines.append("  - none (pure Python)")
    for item in helper_rows:
        name = str(item.get("name", ""))
        if name not in required_helpers:
            continue
        helper_status = "ok" if bool(item.get("ok", False)) else "stale" if item.get("stale") else "missing"
        lines.append(f"  - {name}: {helper_status} [{item.get('resolved', '')}]")

    stale_native = report.get("stale_native")
    if isinstance(stale_native, list) and stale_native:
        lines.extend(["", "stale native build:", *(f"  - {note}" for note in stale_native)])

    exact = object_mapping(report.get("exact_backend"))
    lines.extend(
        [
            "",
            "exact backend:",
            f"  - status: {'ok' if bool(exact.get('ok', False)) else 'missing'}",
            f"  - resolved: {exact.get('resolved', '')}",
            f"  - note: {exact.get('note', '')}",
        ]
    )
    smoke_note = str(exact.get("smoke_note", "")).strip()
    if str(exact.get("smoke_status", "")) == "not_run":
        lines.append("  - smoke: not run")
    if smoke_note:
        lines.append(f"  - smoke: {smoke_note}")
    return "\n".join(lines)


def _default_profile() -> str:
    """The profile `autkit doctor` checks without `--profile`: the full build when the package carries it."""
    return "development" if os.path.isdir(binding_runtime.PACKAGE_BIN_DIR) else "minimal"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `autkit doctor`."""
    parser = argparse.ArgumentParser(prog="autkit doctor", description=__doc__)
    parser.add_argument(
        "--profile",
        choices=INSTALL_PROFILES,
        default=_default_profile(),
        help=(
            "capability profile to check (default: development when the installed package carries "
            "its native helpers, minimal otherwise)"
        ),
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--smoke-desauto",
        action="store_true",
        help="run the exact backend smoke test (default: presence check only)",
    )
    parser.add_argument(
        "--tmp-dir",
        default=None,
        help="scratch root for desauto smoke checks (default: system temp)",
    )
    args = parser.parse_args(argv)
    report = build_install_report(
        profile=str(args.profile),
        tmp_dir=args.tmp_dir,
        smoke_desauto=bool(args.smoke_desauto),
    )
    if bool(args.json):
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_install_report(report))
    return 0 if bool(report.get("ready", False)) else 1


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
