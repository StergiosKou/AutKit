"""`scripts/build_nauty.sh`: link compatibility, the bundled archive, staged-artifact stamps and mode transitions."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import textwrap
from functools import cache
from pathlib import Path

import pytest
from _test_paths import ROOT

SCRIPT = ROOT / "scripts" / "build_nauty.sh"


def _run(command: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged_env = {"PYTHON": sys.executable, **(env if env is not None else os.environ)}
    return subprocess.run(command, cwd=ROOT, env=merged_env, check=False, capture_output=True, text=True)


@cache
def _native_nauty_cflags() -> str:
    """Probe only when a selected test needs native flags."""
    flags = subprocess.run(
        ["bash", str(ROOT / "scripts" / "native_arch_flags.sh"), shutil.which("cc") or "cc"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    return f"-O3 -DNDEBUG -fPIC {flags}".rstrip()


@cache
def _portable_arch_flags(target: str | None = None) -> str:
    """The portable baseline `native_arch_flags.sh --portable` gives `target`, by default the host compiler's."""
    env = {k: v for k, v in os.environ.items() if k != "AUTKIT_COMPILER_TARGET"}
    if target is not None:
        env["AUTKIT_COMPILER_TARGET"] = target
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "native_arch_flags.sh"), "--portable", shutil.which("cc") or "cc"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()


def _valid_nauty_stub_source(wordsize: int) -> str:
    return textwrap.dedent(
        f"""\
        #include <stdlib.h>
        const char autkit_nauty_wordsize_marker[] = "wordsize{wordsize}";
        void nauty_check(int wordsize, int m, int n, int version) {{
            (void)m;
            (void)n;
            (void)version;
            if (wordsize != {wordsize}) abort();
        }}
        """
    )


def _write_valid_nauty_headers(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "nauty.h").write_text(
        "#define NAUTYVERSIONID 1\nvoid nauty_check(int wordsize, int m, int n, int version);\n",
        encoding="utf-8",
    )
    for name in ("nausparse.h", "traces.h"):
        (directory / name).write_text("/* valid minimal test header */\n", encoding="utf-8")


def _write_stamp(
    prefix: Path,
    *,
    mode: str,
    wordsize: int = 16,
    requested_flags: str | None = None,
) -> None:
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if requested_flags is None:
        if mode in {"portable", "portable-custom"}:
            requested_flags = f"-O3 -DNDEBUG -fPIC {_portable_arch_flags()}".rstrip()
        else:
            requested_flags = _native_nauty_cflags()
    lines = (
        "schema=autkit-nauty-artifacts-v4",
        f"mode={mode}",
        f"wordsize={wordsize}",
        f"requested_cflags_sha256={hashlib.sha256(requested_flags.encode()).hexdigest()}",
        f"libnautyS_sha256={digest(prefix / 'lib' / 'libnautyS.a')}",
        f"nauty_h_sha256={digest(prefix / 'include' / 'nauty.h')}",
        f"nausparse_h_sha256={digest(prefix / 'include' / 'nausparse.h')}",
        f"traces_h_sha256={digest(prefix / 'include' / 'traces.h')}",
    )
    (prefix / ".autkit-nauty-build-mode").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_valid_staged_nauty(
    prefix: Path,
    *,
    mode: str = "native",
    wordsize: int = 16,
    requested_flags: str | None = None,
) -> None:
    compiler = shutil.which("cc")
    archiver = shutil.which("ar")
    assert compiler is not None
    assert archiver is not None
    include_dir = prefix / "include"
    library_dir = prefix / "lib"
    library_dir.mkdir(parents=True, exist_ok=True)
    _write_valid_nauty_headers(include_dir)
    with tempfile.TemporaryDirectory(dir=prefix.parent) as build_dir_raw:
        build_dir = Path(build_dir_raw)
        source = build_dir / "nauty_stub.c"
        obj = build_dir / "nauty_stub.o"
        source.write_text(_valid_nauty_stub_source(wordsize), encoding="utf-8")
        subprocess.run([compiler, "-c", str(source), "-o", str(obj)], check=True)
        subprocess.run(
            [archiver, "rcs", str(library_dir / "libnautyS.a"), str(obj)],
            check=True,
        )
    _write_stamp(
        prefix,
        mode=mode,
        wordsize=wordsize,
        requested_flags=requested_flags,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("artifact_mode", "portable", "wordsize", "accepted"),
    (
        ("native", True, "16", False),
        ("custom", True, "16", False),
        ("portable", True, "16", True),
        ("portable-custom", True, "16", True),
        ("native", False, "16", True),
        ("portable", True, "64", False),
    ),
)
def test_link_compatibility_check_enforces_portable_mode_and_wordsize(
    tmp_path: Path, artifact_mode: str, portable: bool, wordsize: str, accepted: bool
) -> None:
    prefix = tmp_path / "local"
    _write_valid_staged_nauty(prefix, mode=artifact_mode, wordsize=16)
    proc = _run(
        [str(SCRIPT), "--check-link-compatible", "--portable" if portable else "--native", "--prefix", str(prefix)],
        env={**os.environ, "NAUTY_WORDSIZE": wordsize},
    )
    assert (proc.returncode == 0) is accepted, proc.stdout + proc.stderr
    if wordsize == "64":
        assert "WORDSIZE=64" in proc.stdout


@pytest.mark.slow
def test_check_rejects_hash_consistent_but_unlinkable_artifacts(tmp_path: Path) -> None:
    prefix = tmp_path / "local"
    for path in (
        prefix / "include" / "nauty.h",
        prefix / "include" / "nausparse.h",
        prefix / "include" / "traces.h",
        prefix / "lib" / "libnautyS.a",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("corrupt placeholder\n", encoding="utf-8")
    _write_stamp(prefix, mode="portable")

    proc = _run([str(SCRIPT), "--check", "--portable", "--prefix", str(prefix)])

    assert proc.returncode == 1
    assert "could not be compiled and linked" in proc.stdout


def _stub_nauty_archive(directory: Path) -> Path:
    """A bundled-archive stand-in whose configure writes a makefile that builds a WORDSIZE=16 stub."""
    staging = directory / "staging" / "nauty2_9_3"
    staging.mkdir(parents=True)
    _write_valid_nauty_headers(staging)
    (staging / "nauty_stub.c").write_text(_valid_nauty_stub_source(16), encoding="utf-8")
    configure = staging / "configure"
    configure.write_text(
        textwrap.dedent(
            """\
            #!/bin/sh
            cat > Makefile <<'EOF'
            all:
            \t$(CC) $(CFLAGS) -c nauty_stub.c -o nauty_stub.o
            \t$(AR) rcs libnautyS.a nauty_stub.o
            \tprintf '#!/bin/sh\\nexit 0\\n' > dreadnaut
            \tchmod +x dreadnaut
            install:
            \ttrue
            EOF
            exit 0
            """
        ),
        encoding="utf-8",
    )
    configure.chmod(configure.stat().st_mode | stat.S_IXUSR)
    archive = directory / "nauty2_9_3.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging, arcname="nauty2_9_3")
    return archive


@pytest.mark.parametrize("outcome", ["ok", "missing", "digest-error", "extract-error"])
def test_bundled_archive_is_verified_before_replacing_sources_or_building(tmp_path: Path, outcome: str) -> None:
    src_root = tmp_path / "src"
    prefix = tmp_path / "local"
    # An incomplete earlier extraction: not a usable source directory.
    broken = src_root / "nauty2_9_3"
    broken.mkdir(parents=True)
    (broken / "config.log").write_text("partial\n", encoding="utf-8")
    archive = _stub_nauty_archive(tmp_path / "archives")
    if outcome == "extract-error":
        archive.write_bytes(b"not a tar archive")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if outcome == "digest-error":
        digest = "0" * 64
    if outcome == "missing":
        archive.unlink()
    proc = _run(
        [str(SCRIPT), "--prefix", str(prefix), "--src-root", str(src_root), "--jobs", "1"],
        env={**os.environ, "NAUTY_BUNDLED_ARCHIVE": str(archive), "NAUTY_SHA256": digest},
    )
    # The extraction staging directory never survives.
    assert not list(src_root.glob(".nauty*"))
    if outcome != "ok":
        assert proc.returncode != 0
        message = {
            "missing": f"the bundled nauty archive is missing: {archive}",
            "digest-error": "does not match its SHA-256",
            "extract-error": "cannot extract the bundled nauty archive",
        }[outcome]
        assert message in proc.stderr
        assert (broken / "config.log").read_text(encoding="utf-8") == "partial\n"
        assert not (prefix / "lib" / "libnautyS.a").exists()
        return
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    for name in ("include/nauty.h", "include/nausparse.h", "include/traces.h", "lib/libnautyS.a"):
        assert (prefix / name).exists(), name
    # The extracted sources (the broken directory included) are removed once staged.
    assert not broken.exists() and not src_root.exists()


@pytest.mark.parametrize(
    ("dirname", "digest_ok"),
    [("nauty2_8_8", False), ("nauty2_9_3", False), ("nauty2_9_3", True)],
    ids=["other-release", "pinned-name", "pinned-name-replaced"],
)
def test_auto_mode_builds_no_unverified_nauty_directory(tmp_path: Path, dirname: str, digest_ok: bool) -> None:
    src_root = tmp_path / "src"
    prefix = tmp_path / "local"
    # Sources that no checksum vouches for, even under the pinned release's name.
    rogue = src_root / dirname
    rogue.mkdir(parents=True)
    marker = tmp_path / "rogue-configured"
    configure = rogue / "configure"
    configure.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 1\n", encoding="utf-8")
    configure.chmod(0o755)
    archive = _stub_nauty_archive(tmp_path / "archives")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest() if digest_ok else "0" * 64
    command = [str(SCRIPT), "--prefix", str(prefix), "--src-root", str(src_root), "--jobs", "1"]
    # Keep the extracted sources so the rebuild below can reuse them.
    env = {**os.environ, "NAUTY_BUNDLED_ARCHIVE": str(archive), "NAUTY_SHA256": digest, "NAUTY_KEEP_SOURCE": "1"}
    proc = _run(command, env=env)
    assert not marker.exists()
    if not digest_ok:
        assert proc.returncode != 0 and "does not match its SHA-256" in proc.stderr
        return
    # The verified extraction replaced the unverified directory and records the digest it was verified against.
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert (prefix / "lib" / "libnautyS.a").exists()
    assert (rogue / ".autkit-verified-archive-sha256").read_text(encoding="utf-8").strip() == digest
    # A later rebuild reuses the verified directory without extracting again.
    (prefix / "lib" / "libnautyS.a").unlink()
    proc = _run(command, env=env)
    assert proc.returncode == 0 and "autodetected nauty source" in proc.stdout, proc.stdout + proc.stderr
    assert "verified bundled nauty archive" not in proc.stderr


@pytest.mark.slow
@pytest.mark.parametrize(
    ("portable", "target"),
    [
        (False, None),
        (True, "x86_64-linux-gnu"),
        (True, "arm64-apple-darwin24.6.0"),
        (True, "aarch64-linux-gnu"),
        (True, "riscv64-linux-gnu"),
    ],
)
def test_source_mode_uses_effective_flags_and_stages_requested_wordsize(
    tmp_path: Path,
    portable: bool,
    target: str | None,
) -> None:
    if portable:
        expected_mode = "portable"
        arch = _portable_arch_flags(str(target))
        expected_flags = f"-O3 -DNDEBUG -fPIC {arch}".rstrip()
        # nauty keeps hardware popcount on the x86-64-v2 baseline and on Apple arm64 only.
        keeps_popcnt = bool({"-march=x86-64-v2", "-mpopcnt"} & set(arch.split())) or "-apple-" in str(target)
    else:
        expected_mode, expected_flags = "native", _native_nauty_cflags()
    td_path = tmp_path
    source = td_path / "nauty"
    prefix = td_path / "local"
    source.mkdir()
    _write_valid_nauty_headers(source)
    (source / "nauty_stub16.c").write_text(_valid_nauty_stub_source(16), encoding="utf-8")
    (source / "nauty_stub64.c").write_text(_valid_nauty_stub_source(64), encoding="utf-8")
    configure = source / "configure"
    configure.write_text(
        textwrap.dedent(
            """\
            #!/bin/sh
            printf '%s\\n' "$@" > configured.args
            cat > Makefile <<'EOF'
            clean:
            \trm -f nauty_stub16.o nauty_stub64.o libnautyS.a libnautyL.a dreadnaut
            all:
            \t$(CC) $(CFLAGS) -c nauty_stub16.c -o nauty_stub16.o
            \t$(CC) $(CFLAGS) -c nauty_stub64.c -o nauty_stub64.o
            \t$(AR) rcs libnautyS.a nauty_stub16.o
            \t$(AR) rcs libnautyL.a nauty_stub64.o
            \tprintf '#!/bin/sh\\nexit 0\\n' > dreadnaut
            \tchmod +x dreadnaut
            install:
            \ttrue
            EOF
            exit 0
            """
        ),
        encoding="utf-8",
    )
    configure.chmod(configure.stat().st_mode | stat.S_IXUSR)

    command = [
        str(SCRIPT),
        "--mode",
        "source",
        "--nauty-src",
        str(source),
        "--prefix",
        str(prefix),
        "--src-root",
        str(td_path / "src"),
        "--jobs",
        "1",
    ]
    if portable:
        command.append("--portable")
    env = {**os.environ, "NAUTY_WORDSIZE": "64"}
    env.pop("NAUTY_CFLAGS", None)
    env.pop("NAUTY_PORTABLE", None)
    env.pop("AUTKIT_COMPILER_TARGET", None)
    if target is not None:
        env["AUTKIT_COMPILER_TARGET"] = target
    proc = _run(command, env=env)

    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    configured_args = (source / "configured.args").read_text(encoding="utf-8")
    assert "--enable-wordsize=64" in configured_args
    assert f"CFLAGS={expected_flags}" in configured_args
    if portable:
        assert "--enable-generic" in configured_args
        assert ("--disable-popcnt" in configured_args) is not keeps_popcnt
    else:
        assert "--enable-generic" not in configured_args
        assert "--disable-popcnt" not in configured_args
    assert b"wordsize64" in (prefix / "lib" / "libnautyS.a").read_bytes()
    assert "WORDSIZE=64 archive" in combined
    stamp = (prefix / ".autkit-nauty-build-mode").read_text(encoding="utf-8")
    assert stamp.startswith("schema=autkit-nauty-artifacts-v4\n")
    assert f"mode={expected_mode}\n" in stamp


@pytest.mark.slow
def test_mode_transitions_rebuild_despite_successful_noop_clean(tmp_path: Path) -> None:
    td_path = tmp_path
    source = td_path / "nauty"
    prefix = td_path / "local"
    source.mkdir()
    _write_valid_nauty_headers(source)
    (source / "probe.c").write_text(_valid_nauty_stub_source(16), encoding="utf-8")
    (source / "Makefile").write_text(
        textwrap.dedent(
            """\
            clean:
            \t@true
            all: libnautyS.a
            probe.o: probe.c
            \t@count=$$(cat build-count 2>/dev/null || printf 0); expr $$count + 1 > build-count
            \t$(CC) $(CFLAGS) -c probe.c -o probe.o
            libnautyS.a: probe.o
            \t$(AR) rcs libnautyS.a probe.o
            """
        ),
        encoding="utf-8",
    )
    common_args = [
        str(SCRIPT),
        "--mode",
        "source",
        "--nauty-src",
        str(source),
        "--prefix",
        str(prefix),
        "--src-root",
        str(td_path / "src"),
        "--jobs",
        "1",
    ]
    for expected_count, mode_flag, expected_mode in (
        (1, "--portable", "portable"),
        (2, "--native", "native"),
        (3, "--portable", "portable"),
    ):
        proc = _run([*common_args, mode_flag], env=dict(os.environ))
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (source / "build-count").read_text(encoding="utf-8").strip() == str(expected_count)
        stamp = (prefix / ".autkit-nauty-build-mode").read_text(encoding="utf-8")
        assert f"mode={expected_mode}\n" in stamp


@pytest.mark.slow
@pytest.mark.parametrize("tampered", ["lib", "header"])
def test_portable_stamp_is_bound_to_staged_artifact_identity(tmp_path: Path, tampered: str) -> None:
    prefix = tmp_path / "local"
    paths = {
        "header": prefix / "include" / "nauty.h",
        "lib": prefix / "lib" / "libnautyS.a",
    }
    for path in (
        paths["header"],
        prefix / "include" / "nausparse.h",
        prefix / "include" / "traces.h",
        paths["lib"],
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("portable\n", encoding="utf-8")
    _write_stamp(prefix, mode="portable")
    paths[tampered].write_text("native replacement\n", encoding="utf-8")

    proc = _run([str(SCRIPT), "--check", "--portable", "--prefix", str(prefix)])

    assert proc.returncode == 1
    assert "identity changed" in proc.stdout
