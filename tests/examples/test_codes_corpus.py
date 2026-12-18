"""Structure and cheap invariants of the cases in ``codes/`` (layout in ``codes/README.md``)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from _test_paths import ROOT

from autkit._linalg.gf2_matmul import gf2_matmul_is_zero
from autkit._linalg.gf2_rref import gf2_rank
from autkit.matrix_io import load_code

CODES = ROOT / "codes"
pytestmark = pytest.mark.skipif(not CODES.is_dir(), reason="the codes/ corpus is not in this checkout")
FAMILIES = sorted(path.name for path in CODES.iterdir() if path.is_dir()) if CODES.is_dir() else []
ROLES = {"classical": {"h", "g"}, "css": {"hx", "hz", "lx", "lz", "params"}, "qpcm": {"s"}, "circuit": {"circuit"}}
SUFFIXES = {".npy", ".mtx", ".stim", ".txt"}
MAX_ENUM_DIM = 16


def corpus(name: str) -> dict[str, object]:
    return load_code(CODES / name)


def _meta(family: str) -> dict:
    return json.loads((CODES / family / "meta.json").read_text(encoding="utf-8"))


CASES = [(family, case) for family in FAMILIES for case in _meta(family)["cases"]]


def _representatives(family: str) -> list[tuple[str, str]]:
    """The smallest case of a family (by length): one fast check per family; the rest run in the medium tier."""
    cases = _meta(family)["cases"]
    return [(family, min(cases, key=lambda case: (cases[case].get("n", 0), case)))]


def _rref(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    rows = (np.asarray(matrix) & 1).astype(np.uint8)
    pivots: list[int] = []
    r = 0
    for c in range(rows.shape[1]):
        hit = np.nonzero(rows[r:, c])[0]
        if hit.size == 0:
            continue
        rows[[r, r + hit[0]]] = rows[[r + hit[0], r]]
        mask = rows[:, c].astype(bool)
        mask[r] = False
        rows[mask] ^= rows[r]
        pivots.append(c)
        r += 1
        if r == rows.shape[0]:
            break
    return rows[:r], pivots


def _rank(matrix: np.ndarray) -> int:
    return gf2_rank(matrix) if matrix.size else 0


def _kernel(matrix: np.ndarray) -> np.ndarray:
    rows, pivots = _rref(matrix)
    n = matrix.shape[1]
    free = [c for c in range(n) if c not in set(pivots)]
    basis = np.zeros((len(free), n), dtype=np.uint8)
    for i, f in enumerate(free):
        basis[i, f] = 1
        basis[i, pivots] = rows[:, f]
    return basis


def _pack(rows: np.ndarray) -> np.ndarray:
    return (rows.astype(np.uint64) << np.arange(rows.shape[1], dtype=np.uint64)).sum(axis=1, dtype=np.uint64)


def _span(basis: np.ndarray) -> np.ndarray:
    words = np.zeros(1, dtype=np.uint64)
    for vector in _pack(basis):
        words = np.concatenate([words, words ^ vector])
    return words


def _weights(words: np.ndarray) -> np.ndarray:
    return np.unpackbits(words.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def _min_weight_outside(kernel_of: np.ndarray, quotient: np.ndarray) -> int:
    """Minimum weight of ``ker(kernel_of)`` outside ``rowspace(quotient)`` (classical: quotient empty)."""
    words = _span(_kernel(kernel_of))
    reduced = words.copy()
    if quotient.size:
        rows, pivots = _rref(quotient)
        for row, pivot in zip(_pack(rows), pivots, strict=True):
            reduced ^= np.where((reduced >> np.uint64(pivot)) & np.uint64(1), row, np.uint64(0))
    return int(_weights(words[reduced != 0]).min())


@pytest.mark.parametrize("family", FAMILIES)
def test_family_files_match_meta(family: str) -> None:
    meta = _meta(family)
    assert {"description", "source", "licence", "cases"} <= set(meta)
    for entry in meta["cases"].values():
        assert ("aut_order" in entry) == (entry.get("aut_order_scope") in {"full", "uncertified"})
    if "container" in meta:
        with np.load(CODES / family / meta["container"]) as packed:
            assert set(packed.files) == set(meta["cases"])
            assert all(packed[key].dtype == np.uint8 for key in packed.files)
        assert {path.name for path in (CODES / family).iterdir()} == {"meta.json", meta["container"]}
        return
    assert {path.name for path in (CODES / family).iterdir() if path.is_dir()} == set(meta["cases"])
    for case, entry in meta["cases"].items():
        files = list((CODES / family / case).iterdir())
        assert {path.suffix for path in files} <= SUFFIXES, case
        assert {path.stem for path in files} <= ROLES[entry["kind"]], case
        assert all(np.load(path, mmap_mode="r").dtype == np.uint8 for path in files if path.suffix == ".npy"), case


@pytest.mark.parametrize("family", FAMILIES)
def test_family_aliases_and_samples_resolve(family: str) -> None:
    meta = _meta(family)
    for alias, target in meta.get("aliases", {}).items():
        assert alias not in meta["cases"] and target.split("/", 1)[1] in _meta(target.split("/", 1)[0])["cases"]
    for name in meta.get("sample", []):
        other, case = name.split("/", 1)
        assert case in _meta(other)["cases"] or case in _meta(other).get("aliases", {})


def test_no_duplicate_matrices() -> None:
    seen: dict[str, str] = {}
    for family, case in CASES:
        for role, value in corpus(f"{family}/{case}").items():
            if role.startswith("l") or not isinstance(value, np.ndarray):
                continue
            digest = hashlib.sha256(str(value.shape).encode() + (value & 1).astype(np.uint8).tobytes()).hexdigest()
            # HX == HZ within one case is a self-dual CSS code, not a duplicate case.
            owner = seen.setdefault(digest, f"{family}/{case}:{role}")
            assert owner.startswith(f"{family}/{case}:"), f"{family}/{case}:{role} duplicates {owner}"


def _check_case(family: str, case: str) -> None:
    entry = _meta(family)["cases"][case]
    code = corpus(f"{family}/{case}")
    kind = entry["kind"]
    if kind == "circuit":
        assert code["circuit"].read_text(encoding="utf-8").strip()
        return
    n, k = entry["n"], entry["k"]
    for role, value in code.items():
        if isinstance(value, np.ndarray):
            assert value.dtype == np.int8 and set(np.unique(value)) <= {0, 1}, role
    if kind == "classical" and "g" in code:
        g = code["g"]
        assert g.shape[1] == n and _rank(g) == k
        d = entry.get("d", entry.get("d_reported"))
        if d is not None and n <= 64 and k <= MAX_ENUM_DIM:
            assert int(_weights(_span(_rref(g)[0])[1:]).min()) == d
    elif kind == "classical":
        h = code["h"]
        assert h.shape[1] == n and n - _rank(h) == k
        if "d" in entry and k <= MAX_ENUM_DIM:
            assert _min_weight_outside(h, np.zeros((0, n), np.uint8)) == entry["d"]
    elif kind == "qpcm":
        s = code["s"]
        assert s.shape[1] == 2 * n and n - _rank(s) == k
        x, z = s[:, :n].astype(np.int64), s[:, n:].astype(np.int64)
        assert gf2_matmul_is_zero(np.hstack([x, z]), np.hstack([z, x]).T)
    else:
        hx, hz = code["hx"], code["hz"]
        assert hx.shape[1] == hz.shape[1] == n
        assert gf2_matmul_is_zero(hx, hz.T)
        assert n - _rank(hx) - _rank(hz) == k
        if "lx" in code:
            lx, lz = code["lx"].astype(np.int64), code["lz"].astype(np.int64)
            assert lx.shape == lz.shape == (k, n)
            assert not (hz.astype(np.int64) @ lx.T % 2).any() and not (hx.astype(np.int64) @ lz.T % 2).any()
            assert _rank((lx @ lz.T) % 2) == k
        small = n <= 64 and n - _rank(hz) <= MAX_ENUM_DIM and n - _rank(hx) <= MAX_ENUM_DIM
        if small and "dx" in entry:
            assert _min_weight_outside(hz, hx) == entry["dx"]
            assert _min_weight_outside(hx, hz) == entry["dz"]
        if small and "d" in entry:
            assert min(_min_weight_outside(hz, hx), _min_weight_outside(hx, hz)) == entry["d"]


def _failures(cases: list[tuple[str, str]]) -> list[str]:
    failures = []
    for family, case in cases:
        try:
            _check_case(family, case)
        except AssertionError as error:
            failures.append(f"{family}/{case}: {error}")
    return failures


def test_representative_case_invariants() -> None:
    assert not _failures([pair for family in FAMILIES for pair in _representatives(family)])


@pytest.mark.medium
@pytest.mark.parametrize("family", FAMILIES)
def test_family_case_invariants(family: str) -> None:
    representatives = set(_representatives(family))
    assert not _failures([pair for pair in CASES if pair[0] == family and pair not in representatives])
