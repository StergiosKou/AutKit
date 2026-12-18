"""The sparse CSS evaluator gives the gates, logical actions and group orders of the dense tableau."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import (
    CODE_16_10_2_TEXT,
    CODE_422,
    SURFACE_13_TEXT,
    _bb,
    _qgpu,
    _split_symp,
    pauli_rows,
    polar,
    repo_case,
    rotated_surface,
    steane,
    toric,
)

from autkit import find_code_gates, find_logical_group, load_code
from autkit._code_spec import _resolve_code_input, _with_logical_basis
from autkit.low_weight.symplectic_representation import apply_axis_maps
from autkit.quantum import css_actions as css_module
from autkit.quantum.fold_transversal import _fold_transversal_search
from autkit.quantum.pauli_tableau import run_automorphism_actions_native

_FAMILIES = ("swap-transversal", "fold", "transversal-clifford")
_GROUPS = ("automorphism", "transversal", "clifford")

# (code, kind, CSS as given): the CSS codes run the sparse path; the twisted
# codes are not CSS as given and run the dense tableau on both sides.
_CODES = {
    "4-2-2": (CODE_422, "css", True),
    "steane": (steane(), "css", True),
    "toric3": (toric(3), "css", True),
    "surface-13": (SURFACE_13_TEXT, "css", True),
    "rotated-surface-3": (rotated_surface(3), "css", True),
    "polar-16": (polar(4), "css", True),
    "16-10-2": (CODE_16_10_2_TEXT, "css", True),
    "qgpu24": (_qgpu("24_8_3"), "css", True),
    # CSS rows given as symplectic input: the canonical tableau logicals.
    "mixed-8-2": (pauli_rows("XXIIXXII", "IIXXIIXX", "ZIIIIZII", "IZIIZIII", "IIZIIIIZ", "IIIZIIZI"), "qpcm", True),
    "4-2-2-h13": (
        _split_symp(np.ones((1, 4), dtype=np.int8), np.ones((1, 4), dtype=np.int8))[:, [0, 5, 2, 7, 4, 1, 6, 3]],
        "qpcm",
        False,
    ),
    "toric3-twisted": (apply_axis_maps(_split_symp(*toric(3)), np.arange(18) % 6, inverse=True), "qpcm", False),
    "twisted-8-2": (pauli_rows("ZIIIYIII", "IXIIIZII", "IIXIIIZI", "IIIZIIIX", "XIYIXIYI", "IZIYIXIY"), "qpcm", False),
    "colour-16-8": ("hyperbolic/colour_n16_k8", "css", True),
    "bb72": (_bb(6, 6), "css", True),
}


def _results(code, kind: str) -> tuple[dict, dict]:
    """The gate families and the three group orders, without a deadline (so both runs finish alike)."""
    gates = find_code_gates(code, kind=kind, families=_FAMILIES, seed=7, threads=1, timeout_sec=None)
    orders = {
        group: find_logical_group(code, kind=kind, group=group, gates=None, seed=7, threads=1, timeout_sec=None)[
            "order"
        ]
        for group in _GROUPS
    }
    return gates["gates"], orders


@pytest.mark.parametrize(
    "name", [pytest.param(name, marks=pytest.mark.slow) if name == "bb72" else name for name in _CODES]
)
def test_sparse_css_path_gives_the_dense_gates_actions_and_orders(name: str, monkeypatch) -> None:
    """Fold gates (ids, physical and logical circuits, Pauli corrections), automorphism gates and orders agree."""
    code, kind, css = _CODES[name]
    if isinstance(code, str):  # a case of the checkout corpus
        code = load_code(repo_case(code))
    spec = _with_logical_basis(_resolve_code_input(code, kind=kind))
    assert (css_module.css_actions(spec.s_symp, spec.l_symp) is not None) == css
    sparse = _results(code, kind)
    monkeypatch.setattr(css_module, "css_actions", lambda *args, **kwargs: None)
    dense = _results(code, kind)
    assert sparse == dense
    assert sparse[0]["fold"]["status"] == "ok"


def _random_basis(spec, rng: np.random.Generator) -> np.ndarray:
    """Another paired CSS logical basis: `A LX` and `A^-T LZ`, each row with random checks added."""
    from autkit._linalg.gf2_rref import gf2_inverse

    n, k = int(spec.n), int(spec.k)
    while True:
        a = rng.integers(0, 2, size=(k, k), dtype=np.uint8)
        try:
            a_inv = gf2_inverse(a)
            break
        except ValueError:
            continue
    lx, lz = spec.l_symp[:k, :n].astype(np.int64), spec.l_symp[k:, n:].astype(np.int64)
    hx, hz = np.asarray(spec.SX, dtype=np.int64), np.asarray(spec.SZ, dtype=np.int64)
    new_x = (a @ lx + rng.integers(0, 2, size=(k, hx.shape[0])) @ hx) % 2
    new_z = (a_inv.T.astype(np.int64) @ lz + rng.integers(0, 2, size=(k, hz.shape[0])) @ hz) % 2
    out = np.zeros((2 * k, 2 * n), dtype=np.uint8)
    out[:k, :n], out[k:, n:] = new_x, new_z
    return out


@pytest.mark.parametrize("name", ["4-2-2", "steane", "toric3", "polar-16", "qgpu24"])
def test_sparse_automorphism_actions_equal_the_dense_conversion(name: str, monkeypatch) -> None:
    """Every generator's permutation, Cliffords, logical action and Pauli correction, in both tableau forms.

    The rows come X checks first, Z checks first and shuffled, with the given,
    the canonical and a random logical basis; shuffled rows with a
    non-canonical basis convert on the dense tableau.
    """
    from autkit.logical.automorphisms import _search_qpcm_group
    from autkit.quantum.pauli_tableau import stabilizer_tableau

    code, kind, _css = _CODES[name]
    spec = _with_logical_basis(_resolve_code_input(code, kind=kind))
    group, _outcome, _payload = _search_qpcm_group(
        spec, opts={}, seed=7, threads=1, tmp_dir=None, store_in=None, store_out=None, engine_options=None
    )
    rng = np.random.default_rng(23)
    n_x = int(np.asarray(spec.SX).shape[0])
    rows = np.asarray(spec.s_symp)
    orders = {
        "x-first": rows,
        "z-first": np.vstack([rows[n_x:], rows[:n_x]]),
        "shuffled": rows[rng.permutation(rows.shape[0])],
    }
    n, k, _phases, tableau = stabilizer_tableau(rows)
    bases = {
        "given": spec.l_symp,
        "canonical": np.vstack([tableau[n - k : n], tableau[2 * n - k :]]),
        "random": _random_basis(spec, rng),
    }
    for order, stabilizers in orders.items():
        for basis, logicals in bases.items():
            engine = css_module.css_actions(stabilizers, logicals)
            assert engine is not None
            assert engine.monomial_exact is not (basis != "canonical" and _interleaved(stabilizers))
            sparse = run_automorphism_actions_native(
                stabilizers, logicals, group.generators, include_physical_symplectic=False
            )
            with monkeypatch.context() as patch:
                patch.setattr(css_module, "css_actions", lambda *args, **kwargs: None)
                dense = run_automorphism_actions_native(
                    stabilizers, logicals, group.generators, include_physical_symplectic=False
                )
            assert len(sparse["generators"]) == len(dense["generators"]) > 0
            for left, right in zip(sparse["generators"], dense["generators"], strict=True):
                assert left["qubit_permutation"] == right["qubit_permutation"]
                assert left["single_qubit_cliffords"] == right["single_qubit_cliffords"]
                np.testing.assert_array_equal(
                    np.asarray(left["uact"], dtype=np.uint8), np.asarray(right["uact"], dtype=np.uint8)
                )
                np.testing.assert_array_equal(
                    np.asarray(left["up"], dtype=np.uint8), np.asarray(right["up"], dtype=np.uint8), (order, basis)
                )
                for key in ("us_is_symplectic", "mapped_stabilizers_sign_ok", "mapped_logicals_sign_ok"):
                    assert bool(left[key]) is bool(right[key]) is True
            np.testing.assert_array_equal(
                np.asarray(sparse["logical_basis"], dtype=np.uint8), np.asarray(dense["logical_basis"], dtype=np.uint8)
            )


def _interleaved(stabilizers: np.ndarray) -> bool:
    """Whether the X and Z rows alternate more than once."""
    n = stabilizers.shape[1] // 2
    types = (~stabilizers[:, :n].any(axis=1)).astype(int)
    return int(np.count_nonzero(np.diff(types))) > 1


def test_codes_that_are_not_css_as_given_have_no_sparse_evaluator() -> None:
    hx, hz = steane()
    s_symp = _split_symp(hx, hz)
    spec = _with_logical_basis(_resolve_code_input((hx, hz), kind="css"))
    assert css_module.css_actions(s_symp, spec.l_symp) is not None
    # A mixed row, logicals that do not commute with the checks, and unpaired logicals.
    assert css_module.css_actions(np.vstack([s_symp, s_symp[0] | s_symp[-1]]), spec.l_symp) is None
    swapped = spec.l_symp.copy()
    swapped[0, :7] ^= 1
    assert css_module.css_actions(s_symp, swapped) is None
    unpaired = spec.l_symp.copy()
    unpaired[1] = unpaired[1] ^ spec.l_symp[1]
    assert css_module.css_actions(s_symp, unpaired) is None


def test_fold_search_runs_diagnostics_sparse_and_invalid_variants_on_the_tableau() -> None:
    """Diagnostics use the production evaluator; invalid variants need the tableau's residuals."""
    hx, hz = steane()
    spec = _with_logical_basis(_resolve_code_input((hx, hz), kind="css"))
    automorphisms = find_code_gates((hx, hz), kind="css", families="swap-transversal", seed=7, threads=1)
    generators = automorphisms["automorphisms"]["generators"]
    actions = run_automorphism_actions_native(spec.s_symp, spec.l_symp, generators, include_physical_symplectic=False)
    payloads = {}
    for diagnostics, invalid, backend in (
        (False, False, "sparse-css"),
        (True, False, "sparse-css"),
        (True, True, "python-exact-tableau"),
    ):
        payload, _chain = _fold_transversal_search(
            spec.s_symp,
            spec.l_symp,
            compact_generators=actions["generators"],
            include_diagnostics=diagnostics,
            keep_invalid=invalid,
        )
        assert payload["backend_impl"] == backend and payload["unique_logical_gate_count"] == 3
        payloads[(diagnostics, invalid)] = payload
    # The diagnostic matrices agree on both evaluators.
    for key in ("candidate_phase_matrix", "candidate_symplectic", "logical_symplectic", "original_physical_symplectic"):
        sparse = [g[key] for g in payloads[(True, False)]["generators"]]
        dense = [g[key] for g in payloads[(True, True)]["generators"] if g["exact_for_code_gate_with_logical_pauli"]]
        assert sparse == dense[: len(sparse)]


def test_fold_css_native_auto_threads_matches_serial() -> None:
    """Direct native `fold_css(..., threads=0)` and `threads=-1` match serial and reject `threads < -1`."""
    hx, hz = steane()
    spec = _with_logical_basis(_resolve_code_input((hx, hz), kind="css"))
    auto = css_module.css_actions(spec.s_symp, spec.l_symp, threads=0)
    serial = css_module.css_actions(spec.s_symp, spec.l_symp, threads=1)
    assert auto is not None and serial is not None
    # Also exercise threads=0, threads=-1, and invalid threads=-2 directly through the nanobind constructor.
    from autkit.logical.group import _native

    n = int(spec.s_symp.shape[1] // 2)
    k = int(spec.l_symp.shape[0] // 2)
    has_x = np.asarray(spec.s_symp[:, :n].any(axis=1), dtype=bool)
    support = np.where(has_x[:, None], spec.s_symp[:, :n], spec.s_symp[:, n:])
    rows, cols = np.nonzero(support)
    ptr = np.zeros(int(spec.s_symp.shape[0]) + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=int(spec.s_symp.shape[0])), out=ptr[1:])
    blocks, phases = css_module._local_clifford_tables()
    args = (
        n,
        k,
        np.ascontiguousarray((~has_x).astype(np.uint8)),
        ptr,
        np.ascontiguousarray(cols, dtype=np.int64),
        np.ascontiguousarray(spec.l_symp[:k, :n]),
        np.ascontiguousarray(spec.l_symp[k:, n:]),
        blocks,
        phases,
    )
    with pytest.raises(ValueError, match="threads must be >= -1"):
        _native().fold_css(*args, -2)
    direct_auto = _native().fold_css(*args, 0)
    direct_all = _native().fold_css(*args, -1)
    assert bool(direct_auto.paired) is True and bool(direct_all.paired) is True
    # Test both identity and a nontrivial Steane permutation automorphism.
    automorphisms = find_code_gates((hx, hz), kind="css", families="swap-transversal", seed=7, threads=1)
    nontrivial = next(
        np.asarray(g[:n], dtype=np.int64)
        for g in automorphisms["automorphisms"]["generators"]
        if len(g) >= n and not np.array_equal(g[:n], np.arange(n))
    )
    labels = np.zeros(n, dtype=np.uint8)
    for perm in (np.arange(n, dtype=np.int64), nontrivial):
        ref = serial._native.monomial(perm, labels)
        for candidate in (auto._native, direct_auto, direct_all):
            got = candidate.monomial(perm, labels)
            assert bool(got["preserves_stabilizers"]) is bool(ref["preserves_stabilizers"]) is True
            np.testing.assert_array_equal(got["uact_words"], ref["uact_words"])
            np.testing.assert_array_equal(got["logical_phase"], ref["logical_phase"])
