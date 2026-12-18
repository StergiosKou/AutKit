"""Code input normalization shared by the facade and the logical stage.

`_resolve_code_input` turns every accepted code form into one `CodeSpec`;
`_stabilizer_rowspace_sha256` fingerprints its stabilizer rowspace, which a
reused automorphism result must match.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ._choices import AUTOMORPHISM_KINDS as _AUTOMORPHISM_KINDS
from .matrix_io import (
    _is_code_path,
    _missing_path,
    _resolve_binary_matrix_input,
    coerce_binary_matrix,
    load_code,
)

if TYPE_CHECKING:
    from .quantum.css_code import CSSChecks


@dataclass
class CodeSpec:
    """Normalized code input shared by both facade entry points.

    A CSS code given by its checks alone keeps them reduced in `css`, and
    its logical basis (`LX`, `LZ`, `l_symp`) is derived by
    `_with_logical_basis` only for the stages that use it.
    """

    kind_resolved: str
    n: int
    matrix: np.ndarray | None = None
    SX: np.ndarray | None = None
    LX: np.ndarray | None = None
    SZ: np.ndarray | None = None
    LZ: np.ndarray | None = None
    s_symp: np.ndarray | None = None
    l_symp: np.ndarray | None = None
    k: int | None = None
    source: dict[str, Any] = field(default_factory=dict)
    css: CSSChecks | None = None
    # `s_symp` was checked to commute when the input was resolved (raw and
    # dictionary symplectic input, CSS checks).
    commuting: bool = False
    # A supplied CSS `lz` whose pairing with `lx` was not the identity was
    # replaced by the dual basis of `lx`: the basis differs from the input.
    logical_basis_repaired: bool = False
    # `_stabilizer_rowspace_sha256` and `_stabilizer_signs_sha256` of `s_symp`, kept after first computation.
    rowspace_sha256: str | None = field(default=None, repr=False, compare=False)
    signs_sha256: str | None = field(default=None, repr=False, compare=False)


def _required_matrix(spec: CodeSpec, *, lane: str) -> np.ndarray:
    if spec.matrix is None:
        raise RuntimeError(f"resolved {lane} specification has no classical matrix")
    return spec.matrix


def _required_symplectic_rows(spec: CodeSpec, *, lane: str) -> np.ndarray:
    if spec.s_symp is None:
        raise RuntimeError(f"resolved {lane} specification has no symplectic stabilizer rows")
    return spec.s_symp


def _required_logical_rows(spec: CodeSpec, *, lane: str) -> np.ndarray:
    if spec.l_symp is None:
        raise RuntimeError(f"resolved {lane} specification has no symplectic logical rows")
    return spec.l_symp


def _is_css_dict(code: Mapping[str, Any]) -> bool:
    return bool(set(code).intersection({"lx", "hx", "hz", "lz"})) and "stabilizers" not in code


def _is_symplectic_dict(code: Mapping[str, Any]) -> bool:
    return "stabilizers" in code


def _code_from_loaded(code: dict[str, Any]) -> Any:
    """Map a `load_code` dictionary to the code form its roles name.

    `s` is the `[X|Z]` stabilizer matrix, `hx`/`hz`/`lx`/`lz` a CSS
    code, and `g` or `h` a classical code (`Aut(C) = Aut(C^perp)`).
    Other dictionaries are returned unchanged.
    """
    if "s" in code:
        return {"stabilizers": code["s"], **{key: code[key] for key in ("lx", "lz") if key in code}}
    if not _is_css_dict(code) and "stabilizers" not in code:
        for role in ("g", "h"):
            if role in code:
                return code[role]
    return code


def _detect_form(code: Any) -> str:
    if isinstance(code, (str, os.PathLike)):
        return "text"
    if isinstance(code, Mapping):
        if _is_symplectic_dict(code):
            return "symplectic_dict"
        if _is_css_dict(code):
            return "css_dict"
        raise ValueError(
            "dict code input must contain CSS keys {'hx','hz','lx','lz'}, a 'stabilizers' key, "
            "or the roles of a load_code dictionary"
        )
    if isinstance(code, tuple):
        if len(code) == 2:
            return "hx_hz_tuple"
        raise ValueError("tuple code input must be a 2-tuple (HX, HZ)")
    if type(code).__module__.startswith("scipy.sparse") and len(getattr(code, "shape", ())) == 2:
        return "ndarray"
    arr = np.asarray(code)
    if arr.ndim == 2:
        return "ndarray"
    raise ValueError(
        "unsupported code input; accepted forms: matrix path/text, code directory, 2-D array, "
        "{hx/hz/lx/lz} dict, {stabilizers/lx/lz} dict, load_code dictionary, or (HX, HZ) tuple"
    )


def _css_spec_from_matrices(
    SX: object,
    LX: object,
    SZ: object,
    LZ: object,
    source: dict[str, Any],
) -> CodeSpec:
    from .quantum.css_code import css_symplectic_rows

    SX = np.asarray(SX, dtype=np.int8)
    LX = np.asarray(LX, dtype=np.int8)
    SZ = np.asarray(SZ, dtype=np.int8)
    LZ = np.asarray(LZ, dtype=np.int8)
    s_symp, l_symp = css_symplectic_rows(SX, LX, SZ, LZ)
    return CodeSpec(
        kind_resolved="css",
        SX=SX,
        LX=LX,
        SZ=SZ,
        LZ=LZ,
        s_symp=s_symp,
        l_symp=l_symp,
        n=int(SX.shape[1]),
        k=int(LX.shape[0]),
        source=source,
    )


def _css_checks_spec(SX: np.ndarray, SZ: np.ndarray, source: dict[str, Any]) -> CodeSpec:
    """The spec of a CSS code given by its checks; its logical basis is derived on request."""
    from .quantum.css_code import css_checks

    checks = css_checks(SX, SZ)
    n = checks.n
    s_symp = np.zeros((int(checks.sx.shape[0] + checks.sz.shape[0]), 2 * n), dtype=np.int8)
    s_symp[: checks.sx.shape[0], :n] = checks.sx
    s_symp[checks.sx.shape[0] :, n:] = checks.sz
    return CodeSpec(
        kind_resolved="css",
        SX=checks.sx,
        SZ=checks.sz,
        s_symp=s_symp,
        n=n,
        k=checks.k,
        source=source,
        css=checks,
        commuting=True,  # css_checks checked SX @ SZ.T
    )


def _resolve_css_code(code: Any, form: str) -> CodeSpec:
    if form == "hx_hz_tuple":
        hx, hz = code
        return _css_checks_spec(
            np.asarray(_resolve_binary_matrix_input(hx)),
            np.asarray(_resolve_binary_matrix_input(hz)),
            {"input_kind": "arrays"},
        )
    if form == "css_dict":
        return _resolve_css_dict(code)
    if form == "symplectic_dict":
        return _resolve_css_dict(_css_dict_from_symplectic(code))
    if form == "text":
        _resolve_binary_matrix_input(code)  # a missing file is reported as such
    raise ValueError(
        "a CSS code takes its X and Z checks: a {hx, hz, lx, lz} dict, an (HX, HZ) tuple, "
        "a CSS {stabilizers} dict or a code directory; one matrix was given"
    )


def _css_dict_from_symplectic(code: dict[str, Any]) -> dict[str, Any]:
    """Split CSS `[X|Z]` stabilizer rows into `hx`/`hz`; zero rows are dropped."""
    if code.get("lx") is not None or code.get("lz") is not None:
        raise ValueError("give a CSS code with logicals as {hx, hz, lx, lz}")
    symp = _resolve_binary_matrix_input(code["stabilizers"])
    if symp.ndim != 2 or symp.shape[1] % 2 != 0:
        raise ValueError("stabilizers must be a 2-D [X|Z] matrix with an even column count")
    n = int(symp.shape[1] // 2)
    has_x = np.any(symp[:, :n], axis=1)
    has_z = np.any(symp[:, n:], axis=1)
    if np.any(has_x & has_z):
        raise ValueError("stabilizers are not CSS (a row has both X and Z parts); use kind='qpcm'")
    return {"hx": symp[has_x, :n], "hz": symp[has_z, n:]}


_CSS_DICT_MATRIX_KEYS = ("lx", "hx", "hz", "lz")


def _resolve_css_dict(code: dict[str, Any]) -> CodeSpec:
    """Resolve a CSS `{hx/hz/lx/lz}` dict to a `CodeSpec`.

    Each value is normalized independently -- an ndarray (or array-like) stays
    a matrix, while a `str` is resolved as an existing path or inline binary
    text by the single matrix-I/O owner. Every valid key
    combination then routes through one consistent dispatch regardless of
    whether the values are arrays, text, paths, or a mixture, matching exactly
    the combinations the string/path form (`resolve_css_code_inputs`) accepts.
    """
    from .quantum.css_code import prepare_css_code

    unknown = sorted(set(code) - set(_CSS_DICT_MATRIX_KEYS))
    if unknown:
        raise ValueError(f"unknown CSS dict key(s) {unknown}; use hx, hz, lx and lz")
    provided = {key: code[key] for key in _CSS_DICT_MATRIX_KEYS if code.get(key) is not None}
    mats = {key: _resolve_binary_matrix_input(val) for key, val in provided.items()}
    # A str or path value came from a file or inline text; anything else is an
    # in-memory array. A mixture is reported as `paths` because at least one
    # input was read off disk/text.
    input_kind = "paths" if any(isinstance(val, (str, os.PathLike)) for val in provided.values()) else "arrays"
    source = {"input_kind": input_kind}

    x_mat = mats.get("hx")
    hz_mat = mats.get("hz")
    lx_mat = mats.get("lx")
    lz_mat = mats.get("lz")

    if x_mat is not None and hz_mat is not None:
        if (lx_mat is None) != (lz_mat is None):
            raise ValueError("provide both 'lx' and 'lz' with 'hx'/'hz', or provide neither")
        if lx_mat is None or lz_mat is None:
            return _css_checks_spec(x_mat, hz_mat, source)
        prepared = prepare_css_code(x_mat, LX=lx_mat, SZ=hz_mat, LZ=lz_mat)
        _require_kept_logical_rows(prepared, lx_mat, lz_mat)
        spec = _css_spec_from_matrices(*prepared.as_tuple(), source)
        # The supplied LZ is replaced by the dual basis of LX when their pairing is not the identity.
        spec.logical_basis_repaired = not np.array_equal(prepared.lz[:, : lz_mat.shape[1]] & 1, lz_mat & 1)
        return spec
    if x_mat is not None and lx_mat is not None and hz_mat is None and lz_mat is None:
        prepared = prepare_css_code(x_mat, LX=lx_mat, SZ=None, LZ=None)
        _require_kept_logical_rows(prepared, lx_mat, None)
        return _css_spec_from_matrices(*prepared.as_tuple(), source)
    if hz_mat is not None and lz_mat is not None and x_mat is None and lx_mat is None:
        prepared = prepare_css_code(hz_mat, LX=lz_mat, SZ=None, LZ=None)
        _require_kept_logical_rows(prepared, lz_mat, None)
        dual_sx, dual_lx, dual_sz, dual_lz = prepared.as_tuple()
        return _css_spec_from_matrices(dual_sz, dual_lz, dual_sx, dual_lx, source)
    raise ValueError(
        "unsupported CSS input combination; choose one of: ('hx' with 'hz'), ('hx' with 'lx'), or ('hz' with 'lz')"
    )


def _require_kept_logical_rows(prepared: Any, lx: np.ndarray, lz: np.ndarray | None) -> None:
    """Require that preparing a CSS code kept every supplied logical row.

    `prepare_css_code` drops logical rows that are redundant or equivalent to
    a stabilizer; a supplied basis must instead have exactly `k` rows per
    block, independent modulo the stabilizers, as a stabilizer dictionary's must.

    Raises:
        ValueError: A supplied logical row was dropped.
    """
    report = prepared.validation
    if report.dropped_redundant_lx_rows or report.dropped_redundant_lz_rows:
        counts = f"{int(lx.shape[0])}" + ("" if lz is None else f" and {int(lz.shape[0])}")
        raise ValueError(
            f"logical rows must number k = n - rank(S) = {prepared.k} per block and be independent modulo the "
            f"stabilizers; got {counts} rows"
        )


def _symplectically_orthogonal(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether every `[X | Z]` row of `a` commutes with every row of `b`, without forming the products."""
    from ._linalg.gf2_matmul import gf2_matmul_is_zero

    if not a.shape[0] or not b.shape[0]:
        return True
    n = int(b.shape[1]) // 2
    return gf2_matmul_is_zero(a, np.hstack([b[:, n:], b[:, :n]]).T)


def _validate_stabilizer_code(H: np.ndarray, LX: np.ndarray | None = None, LZ: np.ndarray | None = None) -> int:
    """Require commuting, sign-consistent stabilizers and, when given, a symplectic logical basis.

    The stabilizer rows must commute pairwise and, read as positive
    Hermitian Paulis, must not generate `-I` (`_check_stabilizer_signs`). Supplied `LX` and `LZ` rows
    must commute with every stabilizer, pair canonically (`LX_i`
    anticommutes exactly with `LZ_i`, all other pairs commute) and number
    `n - rank(H)` each. The checks run on a rowspace basis, so their cost
    scales with the rank.

    Returns:
        The rank of the stabilizer rows.

    Raises:
        ValueError: The stabilizers anticommute, generate `-I` or the logical basis is invalid.
    """
    from ._linalg.gf2_rref import gf2_rref_basis

    basis = gf2_rref_basis(H)[0] if H.shape[0] else np.zeros((0, int(H.shape[1])), dtype=np.uint8)
    if not _symplectically_orthogonal(basis, basis):
        raise ValueError("stabilizers must commute: their symplectic products are nonzero over GF(2)")
    if int(basis.shape[0]) != int(H.shape[0]):
        _check_stabilizer_signs(H)
    if LX is None or LZ is None:
        return int(basis.shape[0])
    k = int(H.shape[1] // 2) - int(basis.shape[0])
    if LX.shape[0] != k:
        raise ValueError(f"LX and LZ must each have n - rank(S) = {k} rows; got {LX.shape[0]}")
    logical = np.vstack([LX, LZ]).astype(np.uint8, copy=False)
    if not _symplectically_orthogonal(basis, logical) or not _pairs_canonically(logical[:k], logical[k:]):
        raise ValueError("logical rows must commute with the stabilizers and form symplectic LX/LZ pairs")
    return int(basis.shape[0])


# Byte budget of one block of dependent-row coordinates in `_check_stabilizer_signs`.
_SIGN_CHECK_TILE_BYTES = 8 << 20


def _check_stabilizer_signs(H: np.ndarray) -> None:
    """Require that the rows of commuting `H`, read as positive Hermitian Paulis, do not generate `-I`.

    Each row names a positive Hermitian Pauli, `x & z` read as `Y`. A row that
    depends on earlier rows must then equal the product of the independent
    rows it expands into, sign included: `XX`, `ZZ`, `YY` multiply to `-I`,
    so no state has all three as stabilizers. Independent commuting rows
    never generate `-I`, so only the dependent rows are checked, in blocks
    of at most `_SIGN_CHECK_TILE_BYTES` coordinates.

    Raises:
        ValueError: A product of the rows is `-I`.
    """
    from ._linalg.gf2_matmul import gf2_matmul
    from ._linalg.gf2_rref import gf2_independent_row_mask, gf2_reduce
    from .quantum.pauli_tableau import batch_tableau_product_phases, pauli_default_phases, tableau_cross_matrix

    rows = np.asarray(H, dtype=np.uint8) & 1
    independent = gf2_independent_row_mask(rows)
    if bool(independent.all()):
        return
    basis = np.ascontiguousarray(rows[independent])
    dependent = np.ascontiguousarray(rows[~independent])
    rank = int(basis.shape[0])
    if not rank:
        return  # every row is the identity, which is `+I`
    _reduced, transform, pivots = gf2_reduce(basis, columns=int(rows.shape[1]), transform=np.eye(rank, dtype=np.uint8))
    assert transform is not None
    transform = np.asarray(transform, dtype=np.uint8) & 1
    basis_phases = pauli_default_phases(basis)
    cross = tableau_cross_matrix(basis)
    block = max(1, _SIGN_CHECK_TILE_BYTES // rank)
    for start in range(0, int(dependent.shape[0]), block):
        chunk = dependent[start : start + block]
        # A dependent row's coordinates over the RREF rows are its pivot bits.
        coords = np.asarray(gf2_matmul(chunk[:, pivots], transform), dtype=np.uint8) & 1
        product = batch_tableau_product_phases(basis_phases, coords, cross)
        if np.any(product != pauli_default_phases(chunk)):
            raise ValueError(
                "stabilizer signs are inconsistent: read as positive Hermitian Paulis, "
                "a product of the rows is -I, so they stabilize no state"
            )


# Byte budget of one tile of the LX-LZ symplectic products in `_pairs_canonically`.
_PAIRING_TILE_BYTES = 16 << 20


def _pairs_canonically(LX: np.ndarray, LZ: np.ndarray) -> bool:
    """Whether `LX_i` anticommutes exactly with `LZ_i` and every other pair of the rows commutes.

    The rows within each block are checked with the zero-product predicate,
    and the `LX`-`LZ` products are formed in row tiles of at most
    `_PAIRING_TILE_BYTES` and compared with the identity, so no `2k x 2k`
    matrix is materialized.
    """
    from ._linalg.gf2_matmul import gf2_matmul

    if not _symplectically_orthogonal(LX, LX) or not _symplectically_orthogonal(LZ, LZ):
        return False
    k = int(LX.shape[0])
    n = int(LX.shape[1]) // 2
    swapped_t = np.hstack([LZ[:, n:], LZ[:, :n]]).T
    rows = max(1, _PAIRING_TILE_BYTES // max(1, k))
    for start in range(0, k, rows):
        tile = np.asarray(gf2_matmul(LX[start : start + rows], swapped_t), dtype=np.uint8) & 1
        count = int(tile.shape[0])
        if int(tile.sum(dtype=np.int64)) != count or not np.all(tile[np.arange(count), start + np.arange(count)]):
            return False
    return True


def _logical_text_given(value: object) -> bool:
    """Whether a `lx` / `lz` entry supplies rows: an array, or text or a path that is not blank."""
    return isinstance(value, np.ndarray) or bool(str(value).strip())


def resolve_non_css_inputs(
    *,
    stabilizers: object,
    lx: object = "",
    lz: object = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Resolve symplectic stabilizer inputs into `(H, LX, LZ, logical_basis_source)`.

    The stabilizers, and a supplied basis with them, are validated once
    (`_validate_stabilizer_code`); blank `lx` and `lz` derive a canonical
    logical basis.
    """
    from .quantum.pauli_tableau import _logical_paulis

    H = _resolve_binary_matrix_input(stabilizers)
    if H.ndim != 2:
        raise ValueError("stabilizers must be a 2D binary symplectic matrix")
    if (H.shape[1] % 2) != 0:
        raise ValueError(f"expected an even number of stabilizer columns, got {H.shape[1]}")

    lx_text = _logical_text_given(lx)
    lz_text = _logical_text_given(lz)
    if lx_text != lz_text:
        raise ValueError("provide both LX and LZ or leave both blank to derive them canonically")
    if lx_text and lz_text:
        LX = _resolve_binary_matrix_input(lx)
        LZ = _resolve_binary_matrix_input(lz)
        logical_basis_source = "provided"
    else:
        # One commutation check on a row basis; the tableau then skips its own.
        _validate_stabilizer_code(H)
        LX, LZ = _logical_paulis(H, commuting=True)
        LX = (np.asarray(LX, dtype=np.int8) & 1).astype(np.int8, copy=False)
        LZ = (np.asarray(LZ, dtype=np.int8) & 1).astype(np.int8, copy=False)
        logical_basis_source = "derived"

    if LX.ndim != 2 or LZ.ndim != 2:
        raise ValueError("LX and LZ must both be 2D binary symplectic matrices")
    if LX.shape[1] != H.shape[1] or LZ.shape[1] != H.shape[1]:
        raise ValueError("stabilizers, LX, and LZ must have matching symplectic widths")
    if LX.shape[0] != LZ.shape[0]:
        raise ValueError(
            f"LX/LZ row mismatch: expected the same number of logical generators, got {LX.shape[0]} and {LZ.shape[0]}"
        )
    if logical_basis_source == "provided":
        _validate_stabilizer_code(H, LX, LZ)
    return H, LX, LZ, logical_basis_source


def _resolve_symplectic_code(code: Any, form: str) -> CodeSpec:
    if form in ("ndarray", "text"):
        arr = coerce_binary_matrix(code) if form == "ndarray" else _resolve_binary_matrix_input(code)
        if arr.shape[1] % 2 != 0:
            raise ValueError(f"symplectic input must have an even number of columns; got {arr.shape[1]}")
        _validate_stabilizer_code(arr)
        return CodeSpec(
            kind_resolved="qpcm", s_symp=arr, n=arr.shape[1] // 2, source={"input_kind": "symplectic"}, commuting=True
        )
    if form == "symplectic_dict":
        stab = code["stabilizers"]
        lx = code.get("lx", "")
        lz = code.get("lz", "")
        if not _logical_text_given(lx) and not _logical_text_given(lz):
            # Only the gate and membership stages use a logical basis; they
            # derive it on demand (`_with_logical_basis`).
            arr = _resolve_binary_matrix_input(stab)
            if arr.ndim != 2:
                raise ValueError("stabilizers must be a 2D binary symplectic matrix")
            if arr.shape[1] % 2 != 0:
                raise ValueError(f"expected an even number of stabilizer columns, got {arr.shape[1]}")
            rank = _validate_stabilizer_code(arr)
            n = int(arr.shape[1] // 2)
            return CodeSpec(
                kind_resolved="qpcm",
                s_symp=arr,
                n=n,
                k=n - rank,
                source={"input_kind": "symplectic"},
                commuting=True,
            )
        H, LX, LZ, _basis = resolve_non_css_inputs(stabilizers=stab, lx=lx, lz=lz)
        H = coerce_binary_matrix(H)
        l_symp = coerce_binary_matrix(np.vstack([LX, LZ]))
        return CodeSpec(
            kind_resolved="qpcm",
            s_symp=H,
            l_symp=l_symp,
            n=int(H.shape[1] // 2),
            k=int(LX.shape[0]) if np.asarray(LX).ndim == 2 else None,
            source={"input_kind": "symplectic"},
            commuting=True,
        )
    raise ValueError(f"cannot resolve symplectic code from form {form!r}")


def _resolve_classical_code(code: Any, form: str) -> CodeSpec:
    if form == "text":
        matrix = _resolve_binary_matrix_input(code)
    elif form == "ndarray":
        matrix = coerce_binary_matrix(code)
    else:
        raise ValueError(f"kind requires a classical matrix (path/text or 2-D array); got form {form!r}")
    return CodeSpec(
        kind_resolved="classical",
        matrix=matrix,
        n=int(matrix.shape[1]),
        source={"input_kind": "arrays" if form == "ndarray" else "paths"},
    )


def _resolve_code_input(code: Any, *, kind: str) -> CodeSpec:
    """Normalize code input to a CodeSpec.

    Structured inputs determine kind="auto" from their matrix roles.
    Raw matrices require an explicit kind.
    """
    if _is_code_path(code):
        code = load_code(code)
    classical_dict = False
    if isinstance(code, Mapping):
        mapped = _code_from_loaded(dict(code))
        classical_dict = not isinstance(mapped, dict)
        code = mapped
    form = _detect_form(code)

    if kind == "auto":
        if classical_dict:
            kind = "classical"
        elif form in ("css_dict", "hx_hz_tuple"):
            kind = "css"
        elif form == "symplectic_dict":
            kind = "qpcm"
        else:
            missing = _missing_path(code)
            if missing is not None:
                raise FileNotFoundError(f"no code directory or matrix file at {missing}")
            raise ValueError(
                "kind='auto' is ambiguous for a raw text/path or 2-D matrix; pass an explicit kind: "
                "'classical' for the generator rows of a binary code, 'qpcm' for [X|Z] stabilizer rows "
                "(CLI: --kind)"
            )

    if kind not in _AUTOMORPHISM_KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose one of: {', '.join(_AUTOMORPHISM_KINDS)}")

    if kind in ("css", "embedded"):
        try:
            spec = _resolve_css_code(code, form)
        except ValueError:
            # The embedded route also takes a stabilizer code that is not CSS.
            if kind != "embedded" or form != "symplectic_dict":
                raise
            spec = _resolve_symplectic_code(code, form)
        spec.kind_resolved = kind
        return spec
    if kind == "qpcm":
        if form in ("css_dict", "hx_hz_tuple"):
            # CSS-defined codes have a canonical symplectic form; reuse the CSS
            # resolver so the qpcm route accepts CSS dicts and tuples too.
            spec = _resolve_css_code(code, form)
        else:
            spec = _resolve_symplectic_code(code, form)
        spec.kind_resolved = kind
        return spec
    spec = _resolve_classical_code(code, form)
    spec.kind_resolved = kind
    return spec


def _stabilizer_rowspace_sha256(spec: CodeSpec) -> str | None:
    """Digest of the stabilizer rowspace (its packed RREF), equal for every presentation of one code.

    The reduction takes no deadline: a result published after the deadline still names its code.
    """
    if spec.s_symp is None:
        return None
    if spec.rowspace_sha256 is not None:
        return spec.rowspace_sha256
    from ._hashing import array_sha256
    from ._linalg.gf2_rref import rref_packed_inplace
    from ._linalg.packing import pack_rows

    columns = int(spec.s_symp.shape[1])
    if spec.css is not None:
        reduced = spec.css.stabilizer_rref()
    else:
        work = pack_rows(spec.s_symp)
        rank, _pivots = rref_packed_inplace(work, columns=columns, check=lambda: None)
        reduced = work[:rank]
    if spec.k is None:
        spec.k = int(spec.n) - int(reduced.shape[0])
    # Packed words do not record the column count: hash n and 2n with the reduced rows.
    spec.rowspace_sha256 = array_sha256(reduced, prefix=f"{spec.n}:{columns}:".encode("ascii"))
    return spec.rowspace_sha256


def _stabilizer_signs_sha256(spec: CodeSpec) -> str | None:
    """Digest of the stabilizer group's signs: the sign each packed-RREF stabilizer row has in the group.

    Rows are Hermitian Paulis (`x & z` is `Y`), so presentations of one
    binary rowspace can generate different signed groups (`<XX, ZZ>` holds
    `-YY`, `<YY, ZZ>` holds `-XX`); a circuit that preserves one need not
    preserve the other. Together with the rowspace digest this names the
    signed group. Like the rowspace digest it takes no deadline: a result
    whose later stage timed out still names its code.
    """
    if spec.s_symp is None:
        return None
    if spec.signs_sha256 is None:
        # Reused gate families and the result stamp both need it: computed once per spec.
        spec.signs_sha256 = _signs_sha256(spec.s_symp, int(spec.n))
    return spec.signs_sha256


def _signs_sha256(s_symp: np.ndarray, n: int) -> str:
    """The digest `_stabilizer_signs_sha256` names, computed from the stabilizer rows."""
    from ._hashing import array_sha256
    from ._linalg.gf2_rref import gf2_independent_row_mask, gf2_reduce
    from .quantum.pauli_tableau import batch_tableau_product_phases, pauli_default_phases, tableau_cross_matrix
    from .runtime.deadline import without_call_deadline

    signs = np.zeros(0, dtype=np.uint8)
    with without_call_deadline():
        # Independent supplied rows generate the same group, so the transform
        # and crossing matrix are rank by rank whatever the rows supplied.
        rows = np.asarray(s_symp, dtype=np.uint8) & 1
        rows = np.ascontiguousarray(rows[gf2_independent_row_mask(rows)])
        rank = int(rows.shape[0])
        if rank:
            reduced, transform, _pivots = gf2_reduce(
                rows, columns=int(rows.shape[1]), transform=np.eye(rank, dtype=np.uint8)
            )
            assert transform is not None
            phases = batch_tableau_product_phases(pauli_default_phases(rows), transform, tableau_cross_matrix(rows))
            signs = (((phases - pauli_default_phases(reduced)) % 4) // 2).astype(np.uint8)
    return array_sha256(signs, prefix=f"{n}:signs:".encode("ascii"))


_UNSET: Any = object()


def _code_block(spec: CodeSpec, *, fingerprint: str | None = _UNSET) -> dict[str, Any]:
    """The `code` block of a result; `fingerprint` is the rowspace digest when the caller computed it."""
    digest = _stabilizer_rowspace_sha256(spec) if fingerprint is _UNSET else fingerprint
    k = spec.k
    if k is None and spec.s_symp is not None:
        from ._linalg.gf2_rref import gf2_rank

        k = int(spec.n) - gf2_rank(spec.s_symp)
    block = {
        "n": spec.n,
        "k": k,
        "input_kind": spec.source.get("input_kind"),
        "source": dict(spec.source),
    }
    if digest is not None:
        block["stabilizer_rowspace_sha256"] = digest
    return block


def _basis_text(basis: np.ndarray, spec: CodeSpec) -> dict[str, Any]:
    """`{"lx", "lz", "aligned_to_input"}` for a `[LX; LZ]` logical basis."""
    from .quantum.pauli_tableau import binary_block_text

    k = int(basis.shape[0] // 2)
    aligned = (
        spec.l_symp is not None
        and not spec.logical_basis_repaired
        and np.array_equal(np.asarray(spec.l_symp, dtype=np.uint8) & 1, basis)
    )
    return {"lx": binary_block_text(basis[:k]), "lz": binary_block_text(basis[k:]), "aligned_to_input": bool(aligned)}


def _with_logical_basis(spec: CodeSpec) -> CodeSpec:
    """Fill in the canonical logical basis (and `k`) of a stabilizer-only input once."""
    if spec.l_symp is not None or spec.s_symp is None:
        return spec
    if spec.css is not None:
        from .quantum.css_code import css_symplectic_rows

        lx, lz = spec.css.logicals()
        _s_symp, l_symp = css_symplectic_rows(spec.css.sx, lx, spec.css.sz, lz)
        return replace(spec, LX=lx, LZ=lz, l_symp=l_symp)
    from .quantum.pauli_tableau import _logical_paulis

    # Resolution already checked the commutation of validated rows.
    lx, lz = _logical_paulis(spec.s_symp, commuting=spec.commuting)
    return replace(spec, l_symp=np.vstack([lx, lz]).astype(np.uint8), k=int(lx.shape[0]))
