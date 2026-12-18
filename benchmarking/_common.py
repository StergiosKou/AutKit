"""Shared code panel, timing, output and verification helpers."""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import autkit
from benchmarking._fixtures import CODE_422, _five_qubit_code, _split_symp, css_rows, hamming_parity, steane

REPO_ROOT = Path(__file__).resolve().parents[1]
CODES = REPO_ROOT / "codes"
RUNS_DIR = REPO_ROOT / "benchmarking" / "runs"
TIERS = ("small", "medium", "large", "xlarge")
# The selected code-table datasets of `run_saturation`: half-rate binary codes and [[n,0]] stabilizer codes.
DATA_DIR = REPO_ROOT / "benchmarking" / "datasets" / "codetables_selected"
DATASETS = {"gf2_clean": "gf2_clean.txt.gz", "qecc_k0": "qecc_k0.txt.gz"}
_HEADER = re.compile(r"^\[\[(\d+),(\d+),(\d+)\]\]$")


# ---------------------------------------------------------------------------
# Code panel
# ---------------------------------------------------------------------------


def hamming_7_4() -> np.ndarray:
    """Hamming [7,4,3] parity check; |Aut| = 168."""
    return hamming_parity(3)


@functools.cache
def _family(family: str) -> dict[str, Any]:
    return json.loads((CODES / family / "meta.json").read_text(encoding="utf-8"))


@functools.cache
def load_code(name: str) -> dict[str, Any]:
    """One corpus case `"<family>/<case>"` under `codes/`, read once per process by `autkit.load_code`.

    The arrays are shared by every caller and must not be modified in place.
    """
    return autkit.load_code(CODES / name)


def css(name: str) -> tuple[np.ndarray, np.ndarray]:
    """`(HX, HZ)` of one CSS corpus case."""
    code = load_code(name)
    return code["hx"], code["hz"]


def classical(name: str) -> np.ndarray:
    """Parity-check matrix of one classical corpus case."""
    return load_code(name)["h"]


def read_dataset(dataset: str) -> list[dict]:
    """The codes of a selected code-table dataset (`DATASETS`), in file order, each with its manifest row and matrix.

    A `gf2_clean` matrix is a `k x n` generator matrix; a `qecc_k0` matrix holds the `n` stabilizer rows `[X|Z]`.
    """
    with (DATA_DIR / "manifest.tsv").open(newline="", encoding="utf-8") as handle:
        manifest = [row for row in csv.DictReader(handle, delimiter="\t") if row["dataset"] == dataset]
    with gzip.open(DATA_DIR / DATASETS[dataset], "rt", encoding="utf-8") as handle:
        blocks = handle.read().split("[[")[1:]
    if len(blocks) != len(manifest):
        raise ValueError(f"{DATASETS[dataset]} has {len(blocks)} codes but the manifest has {len(manifest)}")
    codes = []
    for row, block in zip(manifest, blocks, strict=True):
        header, *lines = ("[[" + block).split()
        n, k, d = int(row["n"]), int(row["k"]), int(row["d"])
        match = _HEADER.fullmatch(header)
        if match is None or tuple(int(value) for value in match.groups()) != (n, k, d):
            raise ValueError(f"{row['code']}: header {header} disagrees with the manifest")
        matrix = np.array([[int(bit) for bit in line] for line in lines], dtype=np.uint8)
        if matrix.shape != ((k, n) if dataset == "gf2_clean" else (n, 2 * n)):
            raise ValueError(f"{row['code']}: matrix shape {matrix.shape} does not match n={n}, k={k}")
        codes.append({**row, "n": n, "k": k, "d": d, "matrix": matrix})
    return codes


def qpcm(stabilizers: np.ndarray) -> np.ndarray:
    """Return `[X|Z|X+Z]` from `[X|Z]` stabilizer rows (`int8`), the lift the search routes use."""
    from autkit.low_weight.symplectic_representation import lift_symplectic_rows_to_tripled

    return lift_symplectic_rows_to_tripled(stabilizers)


@functools.cache
def quantum_fixtures() -> dict[str, dict]:
    """Upstream matrix identities for the 740 Magma labels and 25 alias labels."""
    source = REPO_ROOT / "benchmarking/reference/magma_codetables/fixture_identity.json"
    return json.loads(source.read_text(encoding="utf-8"))["fixtures"]


def distinct_quantum_rows(rows: Iterable[dict]) -> list[dict]:
    """One selected measurement per matrix, preferring its canonical label when present."""
    fixtures = quantum_fixtures()
    selected = {}
    for row in rows:
        label = row["code"]
        canonical = row.get("alias_of", fixtures.get(label, {}).get("alias_of")) or label
        if canonical not in selected or canonical == label:
            selected[canonical] = row
    return list(selected.values())


CODETABLE_PROFILES: dict[str, tuple[str, dict | None]] = {
    "random-ge": ("random-ge", None),
    "stern": ("stern", None),
    "random-ge+cc1": ("random-ge", {"geUpdate": "cc1"}),
    "stern+cc1": ("stern", {"geUpdate": "cc1", "ccConfirmationBatches": 1}),
}
"""Code-table search profiles: method and parameters (CC1: the CC1 walk of `geUpdate`)."""


def resolve_codetable_profile(args: argparse.Namespace) -> str:
    """The code-table search profile that `--profile`, `--low-weight-method` and `--cc1` select.

    Either selector names the base method (random-GE when neither is given) and
    `--cc1` adds the CC1 walk. A resolved profile resolves to itself.

    Raises:
        ValueError: `--profile` and `--low-weight-method` name different methods.
    """
    profile = getattr(args, "profile", None)
    method = getattr(args, "low_weight_method", None)
    if profile is not None and method is not None and CODETABLE_PROFILES[str(profile)][0] != method:
        base = CODETABLE_PROFILES[str(profile)][0]
        raise ValueError(f"--profile {profile} searches with {base}, but --low-weight-method names {method}")
    resolved = str(profile or method or "random-ge")
    if getattr(args, "cc1", False) and not resolved.endswith("+cc1"):
        resolved += "+cc1"
    return resolved


def four_two_two_s0() -> np.ndarray:
    """[[4,2,2]] after S on qubit 0 (non-CSS: its X check gains a Y)."""
    stabilizers = css_rows(CODE_422)[0]
    stabilizers[:, 4] ^= stabilizers[:, 0]
    return stabilizers


def polar(m: int) -> tuple[np.ndarray, np.ndarray]:
    """`(HX, HZ)` of the exponent-two polar code [[2^m, 2^m-m-1, 1]] (Deger et al.).

    One weight-one X check fixes coordinate zero; the Z-check columns are the
    `m`-bit labels of the coordinates.
    """
    size = 1 << m
    hx = np.zeros((1, size), dtype=np.int8)
    hx[0, 0] = 1
    return hx, ((np.arange(size)[None, :] >> np.arange(m)[:, None]) & 1).astype(np.int8)


def polar_order(m: int) -> int:
    """Qubit-permutation, local-Clifford group order of `polar`: `2^n |GL(m,2)|`."""
    return 2 ** (1 << m) * math.prod((1 << m) - (1 << j) for j in range(m))


def dem(name: str) -> np.ndarray:
    """Detector matrix of a corpus circuit's undecomposed DEM: one column per error mechanism.

    Duplicate effects stay separate columns. Needs `stim`.
    """
    import stim

    from autkit.quantum.dem_matrices import prepare_dem_code_matrix  # No public matrix-preparation API.

    circuit = stim.Circuit.from_file(str(load_code(f"circuits/{name}")["circuit"]))
    prepared = prepare_dem_code_matrix(circuit, row_scope="detectors", duplicate_semantics="mechanisms")
    return np.asarray(prepared.matrix, dtype=np.int8)


@dataclass(frozen=True)
class Code:
    """One panel code.

    `kind` is the `autkit.find_code_automorphisms` kind. `loader`
    returns the facade input: a parity-check matrix (classical), an
    `(HX, HZ)` pair (css) or an `[X|Z]` matrix (qpcm); `load` returns it
    once per process. `order` is the reference automorphism-group order of
    that kind: the full group order when `order_scope` is `"full"`, or the
    order of an uncertified group (a lower bound that divides the full
    order) when it is `"uncertified"`.
    """

    name: str
    tier: str
    kind: str
    loader: Callable[[], Any]
    order: int | None = None
    family: str = ""
    params: tuple[int, int] | None = None
    order_scope: str = "full"

    def load(self) -> Any:
        """The facade input, built or read once per process; callers must not modify it."""
        return _loaded(self)

    def search_matrix(self) -> tuple[np.ndarray, int]:
        """Return `(matrix, tb)` for a low-weight search in the layout `find_code_automorphisms` searches.

        Classical codes search their matrix (`tb=1`); quantum codes search the
        tripled `[X|Z|X+Z]` QPCM (`tb=3`), the layout of the css and qpcm routes.
        """
        code = self.load()
        if self.kind == "classical":
            return np.asarray(code, dtype=np.int8), 1
        stabilizers = _split_symp(*code) if self.kind == "css" else np.asarray(code, dtype=np.int8)
        return qpcm(stabilizers), 3


@functools.cache
def _loaded(code: Code) -> Any:
    return code.loader()


def is_lower_bound(scope: str) -> bool:
    """Whether a reference order of this scope (`Code.order_scope`, a row's `known_scope`, a corpus entry's
    `aut_order_scope`) is a lower bound (`uncertified`) or the full order (`full`).

    Any other scope is refused: `subgroup`, the name `uncertified` had, has no alias, and reading it as either of
    the two would change what a table prints.
    """
    if scope not in ("full", "uncertified"):
        raise ValueError(
            f'the scope of a reference order is "full" or "uncertified", not {scope!r}: a row (known_scope) or a '
            'codes/*/meta.json entry (aut_order_scope) written when the label was "subgroup" must say "uncertified"'
        )
    return scope == "uncertified"


def group_standing(order: int | None, certified: int | None, largest: int = 0) -> str:
    """Classify a code subgroup against a full-group certificate or a measured lower bound in the same action."""
    if order is None:
        return "uncertified"
    if certified is None:
        return "proper subgroup" if order < largest else "uncertified"
    if order <= 0 or certified <= 0 or certified % order:
        raise ValueError(f"code subgroup order {order} does not divide certified order {certified}")
    return "full" if order == certified else "proper subgroup"


def reference_ok(order: int | None, reference: int | None, scope: str) -> bool:
    """Whether a certified full-group order is consistent with a panel reference.

    A `full` reference must equal the order; an `uncertified` reference must
    divide it (Lagrange).
    """
    if order is None or reference is None:
        return True
    return order % reference == 0 if is_lower_bound(scope) else order == reference


# Reference orders come from textbook formulas, Magma and corpus metadata.
# Metadata distinguishes full orders from uncertified lower bounds.
# FAMILIES adds corpus selections through --family.
_U = "uncertified"
PANEL: tuple[Code, ...] = (
    Code("hamming_7_4", "small", "classical", hamming_7_4, 168),
    Code("golay_24", "small", "classical", lambda: classical("eqr/n24_k12_d8"), 244_823_040),
    Code("css_4_2_2", "small", "css", lambda: (CODE_422["hx"], CODE_422["hx"]), 144),
    Code("css_4_2_2_s0", "small", "qpcm", four_two_two_s0, 144),
    Code("steane_7_1_3", "small", "css", steane, 1008),
    Code("five_qubit_5_1_3", "small", "qpcm", _five_qubit_code, 360),
    Code("polar_8", "small", "css", lambda: polar(3), polar_order(3)),
    Code("qgpu_24_8_3", "small", "css", lambda: css("qgpu/n24_k8_d3"), 384),
    Code("eqr_42_d10", "medium", "classical", lambda: classical("eqr/n42_k21_d10"), 34_440),
    Code("polar_16", "medium", "css", lambda: polar(4), polar_order(4)),
    Code("dem_surface_d3", "medium", "classical", lambda: dem("surface_d3"), 2),
    Code("dem_superdense_d3", "medium", "classical", lambda: dem("color_superdense_d3"), 4),
    Code("qgpu_56_8_7", "medium", "css", lambda: css("qgpu/n56_k8_d7"), 28, order_scope=_U),
    Code("ditile_w9_M1_52", "medium", "css", lambda: css("ditile/n2e2se2n2_w9_M1_N3_n52_k10_dx3_dz3"), 2,
         order_scope=_U),
    Code("bb_72_12_6", "medium", "css", lambda: css("bivariate_bicycle/n72_k12"), 864),
    Code("qgpu_88_8_10", "medium", "css", lambda: css("qgpu/n88_k8_d10"), 44, order_scope=_U),
    Code("polar_64", "large", "css", lambda: polar(6), polar_order(6)),
    Code("ditile_w11_M2_104", "large", "css", lambda: css("ditile/n2e2sese2n2_w11_M2_N6_n104_k14_dx6_dz6"), 2,
         order_scope=_U),
    Code("ditile_w9_M3_115", "large", "css", lambda: css("ditile/n2e2se2n2_w9_M3_N6_n115_k10_dx5_dz5"), 2,
         order_scope=_U),
    Code("qgpu_136_8_14", "large", "css", lambda: css("qgpu/n136_k8_d14"), 136, order_scope=_U),
    Code("bb_144_12_12", "large", "css", lambda: css("bivariate_bicycle/n144_k12"), 288),
    Code("dem_surface_d5", "large", "classical", lambda: dem("surface_d5")),
    Code("dem_superdense_d5", "large", "classical", lambda: dem("color_superdense_d5")),
    Code("tanner_144", "xlarge", "css", lambda: css("tanner/n144_k2")),
    Code("ditile_w9_M4_162", "xlarge", "css", lambda: css("ditile/n2e2se2n2_w9_M4_N8_n162_k10_dx6_dz6")),
    Code("ditile_w13_M3_248", "xlarge", "css", lambda: css("ditile/n2e2se3se2n2_w13_M3_N15_n248_k20_dx11_dz11")),
    Code("ditile_w9_M19_365", "xlarge", "css", lambda: css("ditile/n2e2se2n2_w9_M19_N4_n365_k10_dx31_dz4")),
    Code("ditile_w13_M16_611", "xlarge", "css", lambda: css("ditile/n2e3sese3n2_w13_M16_N9_n611_k20_dx84_dz7")),
    Code("dem_surface_d7", "xlarge", "classical", lambda: dem("surface_d7")),
    Code("dem_superdense_d7", "xlarge", "classical", lambda: dem("color_superdense_d7")),
    Code("affine_permutation_1152", "xlarge", "css", lambda: css("affine_permutation/n1152_k580")),
)  # fmt: skip


def gf2_rank(matrix: np.ndarray) -> int:
    """Rank over GF(2)."""
    from autkit._linalg.gf2_rref import gf2_rank as rank  # No public GF(2) rank API.

    return rank(np.asarray(matrix, dtype=np.uint8) & 1)


@functools.cache
def search_rank(code: Code) -> int:
    """Rank of the rows the codeword search enumerates or samples (the stabilizer rank for quantum codes)."""
    loaded = code.load()
    if code.kind == "css":
        return gf2_rank(loaded[0]) + gf2_rank(loaded[1])
    return gf2_rank(loaded)


@functools.cache
def code_params(code: Code) -> tuple[int, int]:
    """`(n, k)`: coordinates (qubits for quantum kinds) and dimension (logical qubits)."""
    if code.params is not None:
        return code.params
    rank = gf2_rank
    loaded = code.load()
    if code.kind == "classical":
        n = loaded.shape[1]
        return n, n - rank(loaded)
    if code.kind == "css":
        n = loaded[0].shape[1]
        return n, n - rank(loaded[0]) - rank(loaded[1])
    n = loaded.shape[1] // 2
    return n, n - rank(loaded)


def _family_code(path: str, kind: str, family: str) -> Code:
    """A corpus case as a panel code; the known order is its certified full order, if any."""
    owner, case = path.split("/", 1)
    meta = _family(owner)
    entry = (
        meta["cases"].get(case)
        or _family(meta["aliases"][case].split("/")[0])["cases"][meta["aliases"][case].split("/", 1)[1]]
    )
    roles = {"classical": ("g", "h"), "qpcm": ("s",)}

    def loader() -> Any:
        code = load_code(path)
        if kind == "css":
            return code["hx"], code["hz"]
        return next(code[role] for role in roles[kind] if role in code)

    order = entry.get("aut_order") if entry.get("aut_order_scope") == "full" else None
    return Code(path, "family", kind, loader, order, family, (entry["n"], entry["k"]))


def _families() -> dict[str, list[Code]]:
    """Corpus families for `--family`: the code-table samples and the LDPC families."""

    def cases(owner: str, prefix: str = "") -> list[str]:
        return [f"{owner}/{case}" for case in _family(owner)["cases"] if case.startswith(prefix)]

    groups = {
        "codetables_gf2": ("classical", _family("codetables_gf2")["sample"]),
        "codetables_qecc": ("qpcm", _family("codetables_qecc")["sample"]),
        "bivariate_bicycle": ("css", cases("bivariate_bicycle")),
        "hyperbolic_colour": ("css", cases("hyperbolic", "colour_")),
        "hyperbolic_surface": ("css", cases("hyperbolic", "surface_")),
        "lifted_product": ("css", cases("lifted_product")),
        "tanner": ("css", cases("tanner")),
        "affine_permutation": ("css", cases("affine_permutation")),
    }
    return {
        name: sorted((_family_code(path, kind, name) for path in paths), key=lambda code: code.params)
        for name, (kind, paths) in groups.items()
    }


FAMILIES: dict[str, list[Code]] = _families()


def select(tier: str, names: Iterable[str] = (), families: Iterable[str] = (), *, only: bool = False) -> list[Code]:
    """Return the panel codes up to `tier` (`all` = every tier), or the named codes and families.

    `only` keeps the codes of `tier` alone. Named codes and families
    replace the tier selection; a name is a panel code or a family case
    (`"<family>/<case>"`).
    """
    wanted, families = set(names), list(families)
    unknown_families = set(families) - set(FAMILIES)
    if unknown_families:
        raise SystemExit(f"unknown famil(ies): {', '.join(sorted(unknown_families))}")
    if wanted or families:
        everything = [*PANEL, *(code for group in FAMILIES.values() for code in group)]
        unknown = wanted - {code.name for code in everything}
        if unknown:
            raise SystemExit(f"unknown code(s): {', '.join(sorted(unknown))}")
        return [code for code in everything if code.name in wanted or code.family in families]
    if only and tier != "all":
        return [code for code in PANEL if code.tier == tier]
    limit = len(TIERS) if tier == "all" else TIERS.index(tier) + 1
    return [code for code in PANEL if code.tier in TIERS[:limit]]


# ---------------------------------------------------------------------------
# Measurement and output
# ---------------------------------------------------------------------------


def warm_up_code(kind: str, n: int) -> Any:
    """The warm-up input of `kind` before a timed call on a code of length `n`: the all-ones check on four
    coordinates, or on six when the timed code has four, so a warm-up never repeats the computation it precedes.
    A classical warm-up is that parity check, a CSS one takes it as both its X and its Z check, and a `qpcm` one is
    the same code's `[X|Z]` rows."""
    width = 6 if n == 4 else 4
    ones, zeros = np.ones((1, width), dtype=np.uint8), np.zeros((1, width), dtype=np.uint8)
    if kind == "classical":
        return ones
    if kind == "css":
        return ones, ones
    if kind == "qpcm":
        return np.block([[ones, zeros], [zeros, ones]])
    raise ValueError(f"no warm-up code for kind {kind!r}")


# The option sets this process has warmed up (`warm_up`), as JSON.
_WARMED: set[str] = set()


def warm_up(n: int, **options: Any) -> None:
    """Warm the route of a timed call up once per process: an untimed call with the timed call's own options
    (kind, backend, method and parameters, encoding, threads, deadline) on `warm_up_code`, `n` being the length of
    the code timed next. Later calls with the same options are not warmed again.

    The warm-up code is small enough to be enumerated, so a sampler or BZ step of the timed call is not itself
    warmed.
    """
    import autkit

    lane = json.dumps(options, sort_keys=True, default=str)
    if lane not in _WARMED:
        autkit.find_code_automorphisms(warm_up_code(str(options["kind"]), n), **options)
        _WARMED.add(lane)


def timed(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """Call `fn` and return `(value, wall seconds)`."""
    started = time.perf_counter()
    value = fn(*args, **kwargs)
    return value, time.perf_counter() - started


def median(values: Iterable[float]) -> float | None:
    """Median of the non-`None` values, or `None` when there are none."""
    data = [float(v) for v in values if v is not None]
    return statistics.median(data) if data else None


def cpu_model() -> str:
    """Most specific CPU model string available on this host."""
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], check=True, capture_output=True, text=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def host_info() -> dict[str, Any]:
    """Host, interpreter and source identity recorded with every result file.

    It names the CPU, platform and versions only: no host name, user name or
    absolute path.
    """
    import autkit

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    return {
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "autkit": portable_path(Path(autkit.__file__).resolve().parent),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        # 1-, 5- and 15-minute load averages when the record is written; compare with cpu_count.
        "load_average": [round(value, 2) for value in os.getloadavg()],
    }


def out_dir(path: str | None, name: str) -> Path:
    """Create and return the output directory (default `benchmarking/runs/<name>_<stamp>`)."""
    directory = Path(path) if path else RUNS_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def portable_path(path: str | os.PathLike[str]) -> str:
    """`path` relative to the repository, or its final component when it lies outside."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix() or "."
    except ValueError:
        return resolved.name


def _serialize_paths(value: Any) -> Any:
    """Convert `os.PathLike` values inside nested containers to plain strings."""
    if isinstance(value, dict):
        return {key: _serialize_paths(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_paths(item) for item in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def write_json(
    path: Path,
    payload: Any,
    *,
    atomic: bool = False,
    indent: int | None = 2,
) -> None:
    """Write JSON (optionally atomically via a PID-scoped sibling temp file)."""
    data = _serialize_paths(payload)
    text = (
        json.dumps(data, indent=indent, default=str)
        if indent is not None
        else json.dumps(data, separators=(",", ":"), default=str)
    ) + "\n"
    if not atomic:
        path.write_text(text, encoding="utf-8")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as CSV with the union of their keys as columns."""
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_serialize_paths(rows))


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Render `rows` as a Markdown table over `columns`."""

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.4g}"
        return "" if value is None else str(_serialize_paths(value))

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def low_weight_stop(raw: dict) -> str | None:
    """Stop reason of a result's low-weight search (top level, or under one of two route keys)."""
    for block in (raw, raw.get("low_weight"), raw.get("precomputed_low_weight")):
        if isinstance(block, dict) and block.get("low_weight_stop_reason") is not None:
            return str(block["low_weight_stop_reason"])
    return None


def _int_or_none(value: Any) -> int | None:
    return None if value is None else int(value)


CODE_PREDICATE_GROUP = "code-predicate-group"
"""The certificate scope of a group that Desauto's code predicate proves the code's without spanning rows: a proved
order, labelled apart from `full-code-group`."""


def proved(summary: dict[str, Any]) -> bool:
    """Whether a result's order is proved the code group's: a `full-code-group`, or a `code-predicate-group`
    certificate."""
    return summary.get("group_scope") == "full-code-group" or summary.get("certificate_scope") == CODE_PREDICATE_GROUP


def aut_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Status, order, scope, certificate scope, exact-stage seconds, low-weight stop reason and seed join of a
    `autkit.find_code_automorphisms` result (`low_weight_stop="timeout"`: the search used its whole budget).

    `seed_join` is the join's status (`joined`, `contained`, `skipped`, or
    `None` when it does not apply); `search_order` is the order the search
    found before the join, `rows_order` the order of the defining-rows group,
    `axis_maps` the number of uniform axis maps in the seed and `seed_join_sec`
    the join's time.
    """
    block = result.get("automorphisms") or {}
    raw = result.get("raw") or {}
    join = raw.get("seed_join") if isinstance(raw.get("seed_join"), dict) else {}
    order = block.get("order_int")
    status = result.get("status")
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        order = None
        if status == "ok":
            status = "error: missing or invalid group order"
    return {
        "status": status,
        "order": order,
        "group_scope": block.get("group_scope"),
        "certificate_scope": (block.get("certificate") or {}).get("scope"),
        "exact_sec": raw.get("time_backend_total_sec"),
        "low_weight_stop": low_weight_stop(raw),
        "seed_join": join.get("status"),
        "search_order": _int_or_none(join.get("search_order")),
        "rows_order": _int_or_none(join.get("rows_order")),
        "axis_maps": join.get("uniform_axis_maps"),
        "seed_join_sec": join.get("time_sec"),
    }


# ---------------------------------------------------------------------------
# Codeword-search budget sweep
# ---------------------------------------------------------------------------

SWEEP_BUDGETS = (0.1, 1.0, 5.0, 15.0)
"""Codeword-search budgets (`low_weight_timeout_sec`) of `budget_sweep`, increasing."""
STAB_TARGET = 100
"""`stab_target` of every stability-stop request: consecutive unchanged batches of `stab_trials` evaluations."""
STABLE = "stable"
"""Step label of the `stab_target=STAB_TARGET` request, capped at the largest budget."""
SWEEP_STEPS = (*(f"{budget:g}" for budget in SWEEP_BUDGETS), STABLE)


def budget_sweep(
    call: Callable[[dict[str, Any]], tuple[dict[str, Any], float, Any]],
    *,
    exact_sec: float,
    budgets: tuple[float, ...] = SWEEP_BUDGETS,
) -> tuple[dict[str, Any], Any]:
    """Sweep search budgets and return the first step reaching the best group.

    `call(options)` returns `(summary, seconds, payload)`. Each budget b sets
    `low_weight_timeout_sec=b` and `timeout_sec=2*b + exact_sec`. Stop increasing
    budgets after certification or two consecutive equal orders above 1.
    Always finish with a stability-stop request at the largest budget.

    Prefer certified groups, then larger orders. Return the selected summary
    and payload, per-step order/scope/time/status, call count and total time.
    If no group was returned, use the first step and set `sweep_budget=None`.
    `sweep_consistent` requires certified orders to agree and every returned
    order to divide them.
    """
    steps: list[tuple[str, dict[str, Any], float, Any]] = []

    def run(label: str, options: dict[str, Any], budget: float) -> dict[str, Any]:
        summary, seconds, payload = call(
            {**options, "low_weight_timeout_sec": budget, "timeout_sec": 2 * budget + exact_sec}
        )
        steps.append((label, summary, seconds, payload))
        return summary

    previous: dict[str, Any] | None = None
    for budget in budgets:
        summary = run(f"{budget:g}", {}, budget)
        if proved(summary) or (
            previous is not None and (summary.get("order") or 0) > 1 and summary.get("order") == previous.get("order")
        ):
            break
        previous = summary
    run(STABLE, {"stab_target": STAB_TARGET, "low_weight_params": {"saturationTarget": 0.0}}, budgets[-1])

    answered = [step for step in steps if step[1].get("order") is not None]
    certified = [step for step in answered if proved(step[1])]

    def rank(step: tuple) -> tuple[bool, int]:
        return proved(step[1]), step[1]["order"]

    top = max(map(rank, answered), default=None)
    best = next((step for step in answered if rank(step) == top), None)  # the first step with the best group
    chosen = best or steps[0]
    full_orders = {step[1]["order"] for step in certified}
    fields: dict[str, Any] = {
        **chosen[1],
        "sweep_budget": chosen[0] if best is not None else None,
        "sweep_sec": chosen[2],
        "sweep_calls": len(steps),
        "sweep_total_sec": sum(step[2] for step in steps),
        "sweep_consistent": len(full_orders) <= 1
        and all(not full_orders or next(iter(full_orders)) % step[1]["order"] == 0 for step in answered),
    }
    for label, summary, seconds, _ in steps:
        fields.update(
            {
                f"order_{label}": summary.get("order"),
                f"scope_{label}": summary.get("group_scope"),
                f"sec_{label}": seconds,
                f"status_{label}": summary.get("status"),
            }
        )
    return fields, chosen[3]


def kill_process_group(pid: int) -> None:
    """Send SIGKILL to the process group `pid`, ignoring processes that already exited."""
    import contextlib
    import signal

    if pid <= 0:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def format_large_order(value: int | None, *, threshold: int = 10**6, missing: str | None = "-") -> str | None:
    """An exact group order as text, in scientific notation from `threshold` (no float overflow above 2^1024)."""
    if value is None:
        return missing
    exact = int(value)
    if exact < threshold:
        return str(exact)
    exponent = len(str(exact)) - 1
    mantissa = f"{exact / 10**exponent:.2f}"
    if mantissa == "10.00":
        mantissa, exponent = "1.00", exponent + 1
    return f"{mantissa}e+{exponent:02d}"


def verify_matrix_group(matrix: np.ndarray, generators: list, *, tb: int = 1) -> dict[str, Any]:
    """Independently check returned generators and recompute the group order with SymPy.

    Each generator must be a permutation of the columns of `matrix` that
    preserves its GF(2) rowspace (and, for `tb=2` or `tb=3`, maps qubit
    pairs or triples to qubit pairs or triples). The order comes from SymPy's
    Schreier-Sims.
    """
    from sympy.combinatorics import Permutation, PermutationGroup

    from autkit._linalg.gf2_factor import GF2RowSpace  # No public GF(2) rowspace API.

    started = time.perf_counter()
    rows = np.asarray(matrix, dtype=np.uint8) & 1
    degree = rows.shape[1]
    space = GF2RowSpace(rows)
    checked = []
    for images in generators:
        perm = np.asarray(images, dtype=np.int64)
        if perm.shape != (degree,) or not np.array_equal(np.sort(perm), np.arange(degree)):
            raise ValueError("generator is not a permutation of the matrix columns")
        if tb in (2, 3):
            if degree % tb != 0:
                raise ValueError(f"degree {degree} is not divisible by tb={tb}")
            blocks = perm.reshape(tb, degree // tb) % (degree // tb)
            if not np.all(blocks == blocks[0]):
                kind_name = "qubit pairs" if tb == 2 else "qubit triples"
                raise ValueError(f"generator does not preserve {kind_name}")
        if not space.contains_many(np.ascontiguousarray(space.basis[:, perm])).all():
            raise ValueError("generator does not preserve the rowspace")
        checked.append(Permutation(perm.tolist()))
    group = PermutationGroup(checked or [Permutation(list(range(degree)))])
    group.schreier_sims()
    return {"order": int(group.order()), "seconds": time.perf_counter() - started}
