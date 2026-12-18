"""Search representation (tripled / symplectic) and the Pauli weight metric."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import (
    CODE_422,
    _assert_rows_reduce_to_zero,
    _five_qubit_code,
    _row_set,
    _split_symp,
    corpus,
    css_rows,
    steane,
)

from autkit import find_low_weight_codewords
from autkit._finder.graph import find_graph_automorphisms
from autkit._linalg.gf2_rref import gf2_rref_rows
from autkit._linalg.packing import PackedRows
from autkit.advanced import compute_weight_enumerator
from autkit.automorphism import low_weight_feed, native_runtime
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.bindings import _runtime as binding_runtime
from autkit.low_weight import finalization as lwc_finalization
from autkit.low_weight._low_weight_common import validate_tb_layout
from autkit.low_weight.finalization import (
    _block_support_row_weights,
    _complete_rows_for_weights_with_report,
    _completion_rows_for_pivot_subsets,
    _completion_subset_candidate_count,
    _completion_subset_size_factor,
    _retain_low_weight_class_candidates,
    _tb_weight_counts_dict,
    resolve_weight_metric,
)
from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight
from autkit.low_weight.symplectic_representation import (
    apply_axis_maps,
    axis_map_id_string,
    coerce_axis_map_ids,
    lift_packed_symplectic_rows,
    lift_symplectic_rows_to_tripled,
    project_tripled_to_symplectic,
    require_certified_tripled_for_symplectic,
    resolve_lw_search_representation,
    select_axis_canonicalization,
)
from autkit.quantum.codeword_store import load_low_weight_codewords
from autkit.runtime.matrix_runtime_io import read_native_matrix

_HAVE_NATIVE = binding_runtime.has_executable(binding_runtime.DESAUTO_WRAPPER_PATH)
PUBLIC_METHODS = ("random-ge", "stern")
_LW = dict(seed=1, threads=1, max_exhaustive_rows=0, max_vectors=0)
# A positive threshold below every fixture rank keeps the native search and its tb=2 Hamming closure.
_LW_CLOSED = {**_LW, "max_exhaustive_rows": 1}


def _s_transform(symp: np.ndarray, frac: float = 1.0) -> np.ndarray:
    """Transversal S on the first ``frac*n`` qubits: z ^= x (X -> Y), support preserving."""
    m = np.array(symp, dtype=np.int8) & 1
    n = m.shape[1] // 2
    qubits = np.arange(int(round(frac * n)))
    m[:, n + qubits] ^= m[:, qubits]
    return m


def _span(basis: np.ndarray) -> np.ndarray:
    """Every nonzero GF(2) combination of the basis rows (brute-force oracle)."""
    basis = np.asarray(basis, dtype=np.int8) & 1
    words = []
    for mask in range(1, 1 << basis.shape[0]):
        acc = np.zeros(basis.shape[1], dtype=np.int8)
        for i in range(basis.shape[0]):
            if (mask >> i) & 1:
                acc ^= basis[i]
        words.append(acc)
    return np.asarray(words, dtype=np.int8)


# ---------------------------------------------------------------------------
# Axis-map selection, lift invariants, set-equality
# ---------------------------------------------------------------------------


def test_axis_selection_is_identity_on_css_and_removes_y_on_y_heavy() -> None:
    assert not select_axis_canonicalization(css_rows(CODE_422)[0]).any()

    y_heavy = _s_transform(_five_qubit_code(), 1.0)
    ids = select_axis_canonicalization(y_heavy)
    canon = apply_axis_maps(y_heavy, ids)
    n = y_heavy.shape[1] // 2
    y_before = int(np.sum((y_heavy[:, :n] & y_heavy[:, n:]) & 1))
    y_after = int(np.sum((canon[:, :n] & canon[:, n:]) & 1))
    assert y_before > 0 and y_after < y_before
    assert len(axis_map_id_string(ids)) == n
    assert np.array_equal(ids, select_axis_canonicalization(y_heavy))


def test_lift_structural_invariants_on_partial_search_rows() -> None:
    symp = _s_transform(_five_qubit_code(), 1.0)
    _, rows2 = run_stern_low_weight(symp, tb=2, seed=3, trials=60, low_weight_class_count=0)
    assert rows2.shape[0] > 0
    lifted = lift_symplectic_rows_to_tripled(rows2)
    assert lifted.shape[1] == 3 * (symp.shape[1] // 2)
    _assert_rows_reduce_to_zero(lift_symplectic_rows_to_tripled(symp), lifted)
    support = _block_support_row_weights(rows2, 2)
    assert np.array_equal(_block_support_row_weights(lifted, 3), support)
    assert np.array_equal(np.sum(lifted, axis=1, dtype=np.int64), 2 * support)


@pytest.mark.parametrize("n", [5, 64, 70])
@pytest.mark.parametrize("inverse", [False, True])
def test_packed_lift_matches_the_dense_axis_map_and_lift(n: int, inverse: bool) -> None:
    rng = np.random.default_rng(n)
    rows = (rng.random((40, 2 * n)) < 0.3).astype(np.int8)
    ids = rng.integers(0, 6, n)
    dense = lift_symplectic_rows_to_tripled(apply_axis_maps(rows, ids, inverse=inverse))
    packed = lift_packed_symplectic_rows(PackedRows.from_dense(rows), ids, inverse=inverse)
    assert packed.cols == 3 * n
    np.testing.assert_array_equal(packed.dense(), dense)


@pytest.mark.parametrize(
    ("name", "symp", "expected_per_axis"),
    [("c422", css_rows(CODE_422)[0], 1), ("steane", _split_symp(*steane()), 7)],
)
@pytest.mark.parametrize("threads", [1, 4])
def test_direct_tb2_stern_finds_the_complete_minimum_axis_class_without_completion(
    name: str, symp: np.ndarray, expected_per_axis: int, threads: int
) -> None:
    payload, rows = run_stern_low_weight(
        symp, tb=2, seed=7, trials=200, threads=threads, low_weight_class_count=1, params={"autkitCompleteRank": 0}
    )
    n = int(symp.shape[1]) // 2
    support = _block_support_row_weights(rows, 2)
    minimum_rows = rows[support == int(support[support > 0].min())]
    pure_x = int(np.count_nonzero(np.all(minimum_rows[:, n:] == 0, axis=1)))
    pure_z = int(np.count_nonzero(np.all(minimum_rows[:, :n] == 0, axis=1)))
    pure_y = int(np.count_nonzero(np.all(minimum_rows[:, :n] == minimum_rows[:, n:], axis=1)))
    assert (pure_x, pure_z, pure_y) == (expected_per_axis,) * 3, name
    assert int(minimum_rows.shape[0]) == 3 * expected_per_axis
    _assert_rows_reduce_to_zero(symp, rows)
    assert payload["lw_internal_search_representation"] == "tripled-isometry"
    assert payload["completion_exact"] is False


def test_tb2_stern_raw_hamming_retention_runs_after_internal_projection() -> None:
    symp = css_rows(CODE_422)[0]
    common = {"tb": 2, "seed": 7, "trials": 200, "threads": 1, "low_weight_class_count": 1}
    common["params"] = {"autkitCompleteRank": 0}
    pauli_payload, pauli_rows = run_stern_low_weight(symp, **common)
    hamming_payload, hamming_rows = run_stern_low_weight(symp, weight_metric="hamming", **common)
    assert pauli_rows.shape[0] == 3
    assert hamming_rows.shape[0] == 2
    assert pauli_payload["resolved_weight_metric"] == "block-support"
    assert hamming_payload["hamming_weight_counts"] == {"4": 2}


@pytest.mark.parametrize(
    "name,symp,trials",
    [
        ("c513_noncss", _five_qubit_code(), 200),
        ("c513_yheavy", _s_transform(_five_qubit_code(), 1.0), 200),
        ("steane_css", _split_symp(*steane()), 300),
    ],
)
def test_lift_set_equality_at_completing_budgets(name: str, symp: np.ndarray, trials: int) -> None:
    p2, rows2 = run_stern_low_weight(symp, tb=2, seed=1, trials=trials, low_weight_class_count=0)
    p3, rows3 = run_stern_low_weight(
        lift_symplectic_rows_to_tripled(symp), tb=3, seed=1, trials=trials, low_weight_class_count=0
    )
    assert p2.get("completion_exact") and p3.get("completion_exact"), name
    assert _row_set(lift_symplectic_rows_to_tripled(rows2)) == _row_set(rows3), name


def _bb72_symplectic() -> np.ndarray:
    """IBM bivariate-bicycle [[72,12,6]] CSS checks in symplectic form."""

    def shift(dx: int, dy: int) -> np.ndarray:
        out = np.zeros((36, 36), dtype=np.uint8)
        for i in range(6):
            for j in range(6):
                out[((i + dx) % 6) * 6 + ((j + dy) % 6), i * 6 + j] = 1
        return out

    a = shift(3, 0) ^ shift(0, 1) ^ shift(0, 2)
    b = shift(0, 3) ^ shift(1, 0) ^ shift(2, 0)
    out = np.zeros((72, 144), dtype=np.int8)
    out[:36, :72] = np.hstack([a, b])
    out[36:, 72:] = np.hstack([b.T, a.T])
    return out


@pytest.mark.medium
@pytest.mark.parametrize("y_heavy", [False, True], ids=["bb72_css", "bb72_yheavy"])
def test_bb72_min_class_lift_set_equality(y_heavy: bool) -> None:
    """BB-72 minimum stabilizer class (72 rows): lift set-equality at a completing budget."""
    symp = _s_transform(_bb72_symplectic(), 1.0) if y_heavy else _bb72_symplectic()
    ids = select_axis_canonicalization(symp)
    p2, rows2 = run_stern_low_weight(apply_axis_maps(symp, ids), tb=2, seed=1, trials=3000, low_weight_class_count=1)
    p3, rows3 = run_stern_low_weight(
        lift_symplectic_rows_to_tripled(symp), tb=3, seed=1, trials=3000, low_weight_class_count=1
    )
    set2 = _row_set(lift_symplectic_rows_to_tripled(apply_axis_maps(rows2, ids, inverse=True)))
    assert len(set2) == 72
    assert set2 == _row_set(rows3)
    assert int(p2.get("min_weight", -1)) == int(p3.get("min_weight", -2)) == 6


def test_lift_set_equality_under_mixed_random_axis_map() -> None:
    """Exactness is unconditional on WHICH invertible per-qubit map is applied."""
    symp = _s_transform(_five_qubit_code(), 1.0)
    ids = np.random.default_rng(42).integers(0, 6, size=symp.shape[1] // 2).astype(np.uint8)
    p2, rows_canon = run_stern_low_weight(
        apply_axis_maps(symp, ids), tb=2, seed=1, trials=200, low_weight_class_count=0
    )
    p3, rows3 = run_stern_low_weight(
        lift_symplectic_rows_to_tripled(symp), tb=3, seed=1, trials=200, low_weight_class_count=0
    )
    assert p2.get("completion_exact") and p3.get("completion_exact")
    restored = apply_axis_maps(rows_canon, ids, inverse=True)
    assert _row_set(lift_symplectic_rows_to_tripled(restored)) == _row_set(rows3)


# ---------------------------------------------------------------------------
# Flag policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "tripled"),
        ("tripled", "tripled"),
        ("symplectic", "symplectic"),
        ("css-split", "css-split"),
        ("lc-css-split", "lc-css-split"),
    ],
)
def test_resolver_label_matrix(value: str | None, expected: str) -> None:
    assert resolve_lw_search_representation(value) == expected


@pytest.mark.parametrize(
    "value", ["gf4", "css", "default", "symplectic-tb2", "", "TRIPLED", "css_split", "lc_css_split"]
)
def test_resolver_rejects_noncanonical_labels(value: str) -> None:
    with pytest.raises(ValueError, match="low_weight_representation"):
        resolve_lw_search_representation(value)


def test_certificate_helper_accepts_tripled_and_rejects_others() -> None:
    tripled = lift_symplectic_rows_to_tripled(_five_qubit_code())
    assert require_certified_tripled_for_symplectic(tripled, 3) == 5
    with pytest.raises(ValueError, match="certificate"):
        require_certified_tripled_for_symplectic(_five_qubit_code(), 2)
    broken = tripled.copy()
    broken[0, -1] ^= 1
    with pytest.raises(ValueError, match="certificate"):
        require_certified_tripled_for_symplectic(broken, 3)


def test_flag_raises_on_non_tripled_input_and_unknown_method() -> None:
    classical = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="symplectic"):
        find_automorphisms(
            classical, backend="none", tb=1, low_weight_method="stern", low_weight_representation="symplectic"
        )
    tripled = lift_symplectic_rows_to_tripled(_five_qubit_code())
    with pytest.raises(ValueError, match="unknown low_weight_method"):
        find_automorphisms(
            tripled, backend="none", tb=3, low_weight_method="not-a-method", low_weight_representation="symplectic"
        )
    with pytest.raises(ValueError, match="low_weight_representation"):
        find_automorphisms(tripled, backend="none", tb=3, low_weight_method="stern", low_weight_representation="gf4")


@pytest.mark.parametrize(
    ("name", "symp", "expected_rows"),
    [
        ("c422", css_rows(CODE_422)[0], 3),
        (
            "steane-axis-scrambled",
            apply_axis_maps(_split_symp(*steane()), np.asarray([1, 2, 3, 4, 5, 1, 2], dtype=np.uint8)),
            21,
        ),
    ],
)
def test_random_ge_generation_only_lift_matches_tripled_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, symp: np.ndarray, expected_rows: int
) -> None:
    """Random-GE searches canonical 2n rows, then restores the original tripled frame."""
    tripled = lift_symplectic_rows_to_tripled(symp)
    reference_dump = tmp_path / "tripled.bmat"
    projected_dump = tmp_path / "symplectic.bmat"
    projected_store = tmp_path / "symplectic.cw.npz"

    def desauto_must_not_resolve(*_args: object, **_kwargs: object) -> tuple[str, str]:
        raise AssertionError("desauto must not be resolved in the generation-only lane")

    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", desauto_must_not_resolve)
    monkeypatch.setattr(binding_runtime, "resolve_working_desauto_path", desauto_must_not_resolve)
    common = dict(
        backend="none", tb=3, low_weight_method="random-ge", low_weight_class_count=0, trials=4_000, **_LW_CLOSED
    )
    common.update(stab_trials=1, stab_target=0, low_weight_timeout_sec=0.0, tmp_dir=str(tmp_path))
    reference = find_automorphisms(
        tripled,
        low_weight_representation="tripled",
        engine_options={"dump_vectors_path": str(reference_dump)},
        **common,
    )
    projected = find_automorphisms(
        tripled,
        low_weight_representation="symplectic",
        store_out=str(projected_store),
        engine_options={"dump_vectors_path": str(projected_dump)},
        **common,
    )

    reference_rows = np.atleast_2d(read_native_matrix(str(reference_dump)))
    projected_rows = np.atleast_2d(read_native_matrix(str(projected_dump)))
    store_meta, stored_rows = load_low_weight_codewords(str(projected_store))
    assert reference_rows.shape == projected_rows.shape == (expected_rows, tripled.shape[1]), name
    assert _row_set(projected_rows) == _row_set(stored_rows) == _row_set(reference_rows), name
    assert len(_row_set(projected_rows)) == projected_rows.shape[0], name
    _assert_rows_reduce_to_zero(tripled, projected_rows)
    assert (int(store_meta["tb"]), int(store_meta["search_tb"])) == (3, 2)
    assert projected["lw_search_representation"] == "symplectic-tb2"
    assert projected["lw_rows_lifted_to_tripled"] is True
    if name == "steane-axis-scrambled":
        assert set(str(projected["lw_axis_canonicalization"])) != {"0"}
    assert projected["tb_weight_counts"] == reference["tb_weight_counts"]
    assert projected["completion_exact"] is True


@pytest.mark.medium
@pytest.mark.skipif(not _HAVE_NATIVE, reason="the desauto helper is not built")
@pytest.mark.parametrize(
    "name,symp,order",
    [
        ("c422_css", css_rows(CODE_422)[0], 144),
        ("c513_yheavy", _s_transform(_five_qubit_code(), 1.0), 360),
    ],
)
def test_symplectic_representation_gives_the_tripled_order(
    tmp_path: Path, name: str, symp: np.ndarray, order: int
) -> None:
    tripled = lift_symplectic_rows_to_tripled(symp)
    kwargs = dict(backend="desauto", seed=7, tb=3, add_b=True)
    kwargs.update(low_weight_class_count=0, low_weight_method="stern", trials=400)
    off = find_automorphisms(tripled, tmp_dir=str(tmp_path / "off"), **kwargs)
    # The projected search itself, completing the [X|Z] classes: within max_exhaustive_rows an exact
    # backend would read the enumerated tripled rowspace instead.
    on = find_automorphisms(
        tripled,
        tmp_dir=str(tmp_path / "on"),
        low_weight_representation="symplectic",
        max_exhaustive_rows=0,
        low_weight_params={"autkitCompleteRank": 28},
        **kwargs,
    )
    assert str(off.get("order")) == str(on.get("order")) == str(order), name
    assert on.get("lw_search_representation") == "symplectic-tb2"


def test_coerce_axis_map_ids_validates_before_narrowing() -> None:
    """Range checks run on the wide integers, so 256 cannot wrap to a valid id."""
    ids = coerce_axis_map_ids([0, 5, 3.0], n=3)
    assert ids.dtype == np.uint8 and ids.tolist() == [0, 5, 3]
    for bad, n in (([0, 256], 2), ([6], 1), ([1.5], 1)):
        with pytest.raises(ValueError, match="0..5"):
            coerce_axis_map_ids(bad, n=n)
    with pytest.raises(ValueError, match="expected 2"):
        coerce_axis_map_ids([1, 2, 3], n=2)


# ---------------------------------------------------------------------------
# Stern kernel checks and the CC-walk gate
# ---------------------------------------------------------------------------


def test_rank1_input_skips_right_half_enumeration() -> None:
    payload, rows = run_stern_low_weight(
        np.array([[1, 1, 1]], dtype=np.int8), tb=1, seed=1, trials=50, low_weight_class_count=1, params={"window": 1}
    )
    assert int(payload.get("stern_pair_candidates", -1)) == 0
    assert rows.shape[0] == 1


@pytest.mark.parametrize("weight_metric", [None, "hamming"])
def test_seed_row_filter_uses_search_metric(weight_metric: str | None) -> None:
    n = 16
    rows = np.zeros((2, 2 * n), dtype=np.int8)
    rows[0, 0:4] = 1
    rows[0, n : n + 4] = 1  # all-Y row: support 4, Hamming 8
    rows[1, 8:12] = 1  # pure-X row: support 4
    for params, expected in (({"weightCeiling": 5}, 2), ({"weightFloor": 5}, 0)):
        payload, _ = run_stern_low_weight(
            rows, tb=2, seed=1, trials=50, low_weight_class_count=0, weight_metric=weight_metric, params=params
        )
        assert int(payload.get("input_generator_seed_rows", -1)) == expected


def test_auto_weight_ceiling_uses_resolved_metric() -> None:
    n = 432
    base = np.zeros((4, 2 * n), dtype=np.int8)
    base[0, 0:4] = 1
    base[0, n : n + 4] = 1  # all-Y support-4 row (tripled Hamming 8)
    base[1, 8:14] = 1
    base[2, n + 20 : n + 26] = 1
    base[3, 30:38] = 1
    payload, _ = run_stern_low_weight(
        lift_symplectic_rows_to_tripled(base), tb=3, seed=1, trials=4, low_weight_class_count=1
    )
    params = payload.get("params") or {}
    assert int(params.get("weightCeiling", 0)) == 8  # 2 x min support, not 2 x min Hamming
    assert bool(params.get("sternWeightCeilingAuto"))


@pytest.mark.medium
def test_cc_walk_runs_only_with_ge_update_cc1() -> None:
    """The Canteaut-Chabaud walk is strictly opt-in in every size and tb regime."""
    big = np.random.default_rng(5).integers(0, 2, size=(256, 2048)).astype(np.int8)
    off = {"includeBasisRows": False}
    frontier = dict(stab_trials=1, stab_target=1, low_weight_class_count=0)
    runs = [
        run_stern_low_weight(big, tb=1, seed=1, trials=1, low_weight_class_count=1, params=off),
        run_stern_low_weight(big, tb=2, seed=1, trials=1, low_weight_class_count=1, params=off),
        run_stern_low_weight(big, tb=2, seed=1, trials=1, params=off, **frontier),
    ]
    assert [bool(p.get("stern_cc_walk_used")) for p, _ in runs] == [False, False, False]
    opt_in, _ = run_stern_low_weight(big, tb=2, seed=1, trials=1, params={**off, "geUpdate": "cc1"}, **frontier)
    assert bool(opt_in.get("stern_cc_walk_used")) is True


# ---------------------------------------------------------------------------
# tb 1/2/3 compatibility and layout validation
# ---------------------------------------------------------------------------

FLAT_GENERATOR = np.asarray([[1, 0, 0, 1, 1, 0], [0, 1, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1]], dtype=np.int8)
HX = np.asarray([[1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 1]], dtype=np.int8)
HZ = np.asarray([[0, 1, 0, 1], [1, 0, 0, 1], [1, 0, 1, 0]], dtype=np.int8)
GENERATOR_BY_TB = {
    1: FLAT_GENERATOR,
    2: np.hstack([HX, HZ]).astype(np.int8),
    3: np.hstack([HX, HZ, HX ^ HZ]).astype(np.int8),
}


def test_tripled_lift_projects_back_and_layouts_are_validated() -> None:
    two_block = GENERATOR_BY_TB[2]
    n = two_block.shape[1] // 2
    tripled = lift_symplectic_rows_to_tripled(two_block)
    np.testing.assert_array_equal(tripled, np.hstack([two_block, two_block[:, :n] ^ two_block[:, n:]]) & 1)
    np.testing.assert_array_equal(project_tripled_to_symplectic(GENERATOR_BY_TB[3]), GENERATOR_BY_TB[2] & 1)
    with pytest.raises(ValueError, match="even column count"):
        lift_symplectic_rows_to_tripled(np.ones((2, 5), dtype=np.int8))
    inconsistent = GENERATOR_BY_TB[3].copy()
    inconsistent[0, -1] ^= 1

    # validate_tb_layout enforces the tripled relation at tb=3 unless opted out.
    with pytest.raises(ValueError, match=r"third block equal to X\+Z"):
        validate_tb_layout(inconsistent, tb=3)
    assert validate_tb_layout(inconsistent, tb=3, enforce_tripled=False).shape == inconsistent.shape
    with pytest.raises(ValueError, match="divisible by tb=3"):
        validate_tb_layout(np.ones((2, 8), dtype=np.int8), tb=3)


@pytest.mark.parametrize(
    "call",
    (
        lambda: find_low_weight_codewords(FLAT_GENERATOR, low_weight_method="random-ge", tb=0, trials=1, threads=1),
        lambda: find_automorphisms(
            FLAT_GENERATOR, backend="none", low_weight_method="random-ge", tb=0, trials=1, threads=1
        ),
        lambda: find_graph_automorphisms(FLAT_GENERATOR, tb=0, trials=1, threads=1),
        lambda: compute_weight_enumerator(FLAT_GENERATOR, tb=0),
        lambda: run_stern_low_weight(FLAT_GENERATOR, tb=0, trials=1, threads=1),
    ),
)
def test_public_low_weight_backed_apis_reject_invalid_tb_values(call) -> None:
    with pytest.raises(ValueError, match="tb must be one of 1, 2, or 3"):
        call()


# ---------------------------------------------------------------------------
# Pauli weight metric: brute-force oracles
# ---------------------------------------------------------------------------

PAULIS = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}


def _all_rows(n_qubits: int) -> np.ndarray:
    """Every n-qubit Pauli as a symplectic [x | z] row."""
    labels = list(itertools.product(PAULIS, repeat=n_qubits))
    rows = np.zeros((len(labels), 2 * n_qubits), dtype=np.int8)
    for r, label in enumerate(labels):
        for q, p in enumerate(label):
            rows[r, q], rows[r, n_qubits + q] = PAULIS[p]
    return rows


def _pauli_row(n: int, paulis: dict[int, str]) -> np.ndarray:
    """Build one [X|Z] row from a {qubit: 'X'|'Y'|'Z'} map."""
    row = np.zeros(2 * n, dtype=np.int8)
    for q, p in paulis.items():
        row[q], row[n + q] = PAULIS[p]
    return row


def _single_qubit_pauli_basis(n: int) -> np.ndarray:
    """The 2n single-qubit X_i / Z_i generators; the all-Y word needs all of them."""
    return np.vstack([np.eye(2 * n, dtype=np.int8)[[q, n + q]] for q in range(n)])


def _weight_counts(weights) -> dict[int, int]:
    vals, cnts = np.unique(np.asarray(weights), return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts, strict=True)}


def test_block_support_metric_is_pauli_weight_and_tripled_hamming_doubles_it() -> None:
    for n in (1, 2):
        xz = _all_rows(n)
        tripled = lift_symplectic_rows_to_tripled(xz)
        pauli = np.count_nonzero((xz[:, :n] | xz[:, n:]) & 1, axis=1)
        assert np.array_equal(np.count_nonzero(tripled & 1, axis=1), 2 * pauli)
        expected = _weight_counts(pauli)
        assert {int(w): int(c) for w, c in _tb_weight_counts_dict(xz, tb=2).items()} == expected
        assert {int(w): int(c) for w, c in _tb_weight_counts_dict(tripled, tb=3).items()} == expected
    # Raw [X|Z] Hamming double-counts every Y; block-support recovers the Pauli weight.
    all_y = np.ones((1, 8), dtype=np.int8)
    assert int(np.count_nonzero(all_y)) == 8
    assert int(next(iter(_tb_weight_counts_dict(all_y, tb=2)))) == 4


def test_tb2_retention_keeps_min_pauli_all_y_word() -> None:
    # X0X1, Z0Z1 (Hamming 2) and Y0Y1 (Hamming 4) are all Pauli weight 2. The
    # Hamming-2 rows span the fixture, so retaining Y tests the metric, not the
    # rank-support rule.
    rows = [np.array(r, dtype=np.int8) for r in ([1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1])]
    common = dict(class_count=1, input_rank=2, cols=4, basis=None, completion_rank=0)

    kept_h, report_h = _retain_low_weight_class_candidates(list(rows), tb=1, **common)
    assert {tuple(int(v) for v in r) for r in kept_h} == {(1, 1, 0, 0), (0, 0, 1, 1)}
    assert list(report_h["retained_weight_classes"]) == [2]
    assert int(report_h["discarded_non_retained_weight_rows"]) == 1

    kept_p, report_p = _retain_low_weight_class_candidates(list(rows), tb=2, **common)
    assert {tuple(int(v) for v in r) for r in kept_p} == {(1, 1, 0, 0), (0, 0, 1, 1), (1, 1, 1, 1)}
    assert list(report_p["retained_weight_classes"]) == [2]
    assert int(report_p["discarded_non_retained_weight_rows"]) == 0


def test_pauli_completion_widened_subset_bound_recovers_all_y_word() -> None:
    """The tb=2 subset bound must widen to ``tb * w``: Y0Y1Y2 (Pauli 3) is the XOR of all 6 generators."""
    n = 3
    widened = _completion_rows_for_pivot_subsets(_single_qubit_pauli_basis(n), {n}, weight_metric="block-support", tb=2)
    assert np.ones(2 * n, dtype=np.int8).tobytes() in _row_set(widened)


def test_pauli_and_hamming_completion_agree_with_brute_force_recall() -> None:
    """Each metric's completion recovers exactly its own brute-force class, incl. the all-Y word."""
    n = 3
    basis = _single_qubit_pauli_basis(n)
    brute = _span(basis)
    pauli_weights = _block_support_row_weights(brute, 2)
    hamming_weights = np.count_nonzero(brute, axis=1)

    pauli_rows, pauli_meta = _complete_rows_for_weights_with_report(
        basis, {n}, rank_limit=20, weight_metric="block-support", tb=2
    )
    hamming_rows, hamming_meta = _complete_rows_for_weights_with_report(
        basis, {2 * n}, rank_limit=20, weight_metric="hamming", tb=1
    )
    assert pauli_meta["completion_exact"] is True
    assert hamming_meta["completion_exact"] is True
    assert _row_set(pauli_rows) == _row_set(brute[pauli_weights == n])
    assert _row_set(hamming_rows) == _row_set(brute[hamming_weights == 2 * n])
    all_y = np.ones(2 * n, dtype=np.int8).tobytes()
    assert all_y in _row_set(pauli_rows) and all_y in _row_set(hamming_rows)


def test_completion_subset_factor_is_tripled_basis_aware() -> None:
    basis2 = _single_qubit_pauli_basis(3)
    tripled = gf2_rref_rows(lift_symplectic_rows_to_tripled(basis2))
    non_tripled = tripled.copy()
    non_tripled[0, -1] ^= 1

    assert _completion_subset_size_factor("block-support", 3, basis=tripled) == 2
    assert _completion_subset_size_factor("block-support", 3, basis=None) == 3
    assert _completion_subset_size_factor("block-support", 3, basis=non_tripled) == 3
    assert _completion_subset_size_factor("block-support", 2, basis=basis2) == 2
    assert _completion_subset_size_factor("hamming", 3, basis=tripled) == 1

    # Eight qubits: the subset space is small enough that pivot subsets beat the packed kernel.
    tripled = gf2_rref_rows(lift_symplectic_rows_to_tripled(_single_qubit_pauli_basis(8)))
    _rows, report = _complete_rows_for_weights_with_report(
        tripled, {1}, rank_limit=20, weight_metric="block-support", tb=3
    )
    rank = int(tripled.shape[0])
    assert report["completion_candidate_space"] == _completion_subset_candidate_count(rank, min(rank, 2))


def test_tripled_completion_factor_two_matches_brute_force() -> None:
    random_xz = gf2_rref_rows(np.random.default_rng(17).integers(0, 2, size=(8, 10), dtype=np.int8))
    for basis2 in (_single_qubit_pauli_basis(3), random_xz):
        basis = gf2_rref_rows(lift_symplectic_rows_to_tripled(basis2))
        brute = _span(basis)
        brute_weights = _block_support_row_weights(brute, 3)
        for weight in sorted({int(value) for value in brute_weights.tolist()}):
            completed, report = _complete_rows_for_weights_with_report(
                basis, {weight}, rank_limit=20, weight_metric="block-support", tb=3
            )
            assert report["completion_exact"] is True
            assert _row_set(completed) == _row_set(brute[brute_weights == weight])


def _finish(basis, rows=None, *, tb, weight_metric, class_count=0, completion_rank=20):
    basis = np.asarray(basis, dtype=np.int8)
    accepted = [np.asarray(r, dtype=np.int8).copy() for r in (basis if rows is None else rows) if np.any(r)]
    vectors, fragment = lwc_finalization._finish_verified_search(
        accepted,
        basis=basis,
        cols=int(basis.shape[1]),
        rank=int(basis.shape[0]),
        class_count=int(class_count),
        completion_rank=completion_rank,
        completion_combination_limit=200000 if completion_rank else 0,
        max_vectors_eff=0,
        tb_eff=int(tb),
        candidate_rows=len(accepted),
        weight_metric=weight_metric,
    )
    return vectors.dense(), fragment


def test_tb3_block_support_default_matches_hamming_path_a_reference() -> None:
    """Tripled block-support == Hamming / 2 exactly, so retention+completion rows cannot move."""
    basis = gf2_rref_rows(lift_symplectic_rows_to_tripled(_all_rows(2)))
    for class_count in (0, 1, 3):
        v_ham, _ = _finish(basis, tb=3, weight_metric="hamming", class_count=class_count)
        v_sup, _ = _finish(basis, tb=3, weight_metric="block-support", class_count=class_count)
        assert np.array_equal(v_ham, v_sup)


def test_tb2_pauli_classes_match_tb3_tripled_reference() -> None:
    xz = _all_rows(2)
    v2, _ = _finish(gf2_rref_rows(xz), tb=2, weight_metric="block-support")
    v3, _ = _finish(gf2_rref_rows(lift_symplectic_rows_to_tripled(xz)), tb=3, weight_metric="block-support")
    assert sorted(_block_support_row_weights(v2, 2).tolist()) == sorted(_block_support_row_weights(v3, 3).tolist())


@pytest.mark.parametrize(
    ("value", "tb", "expected"),
    [
        (None, 1, "hamming"),
        (None, 2, "block-support"),
        (None, 3, "block-support"),
        ("auto", 1, "hamming"),
        ("auto", 3, "block-support"),
        ("hamming", 2, "hamming"),
        ("block-support", 1, "block-support"),
    ],
)
def test_resolve_weight_metric_accepts_the_three_labels(value: str | None, tb: int, expected: str) -> None:
    assert resolve_weight_metric(value, tb) == expected


@pytest.mark.parametrize("value", ["", "pauli", "raw", "HAMMING", " auto "])
def test_resolve_weight_metric_rejects_other_spellings(value: str) -> None:
    with pytest.raises(ValueError, match="choose one of: auto, hamming, block-support"):
        resolve_weight_metric(value, 1)


# ---------------------------------------------------------------------------
# tb=2 Pauli retention (random-GE and Stern)
# ---------------------------------------------------------------------------


def _y_heavy_fixture(n: int, y_qubits: int) -> np.ndarray:
    """An all-Y row (Pauli y_qubits) and an X row (Pauli n - y_qubits): Hamming ranks them the other way."""
    y_row = _pauli_row(n, dict.fromkeys(range(y_qubits), "Y"))
    x_row = _pauli_row(n, dict.fromkeys(range(y_qubits, n), "X"))
    return np.vstack([y_row, x_row])


def _xxx_zzx_fixture() -> np.ndarray:
    # XXX and ZZX have weight 3; their dependent sum YYI has Hamming 4 but Pauli 2,
    # so Hamming-keyed native pruning loses the true minimum class.
    return np.asarray([[1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0]], dtype=np.int8)


def _rank21_xxx_zzx_fixture() -> np.ndarray:
    # The witness plus 19 disjoint weight-3 X generators: rank above the Python
    # exact-completion ceiling, so class 2 must survive the native search.
    n = 60
    out = np.zeros((21, 2 * n), dtype=np.int8)
    out[0, [0, 1, 2]] = 1
    out[1, [2, n, n + 1]] = 1
    for index in range(19):
        out[2 + index, 3 + 3 * index : 6 + 3 * index] = 1
    return out


def _run_random_ge(basis: np.ndarray, *, tb: int) -> tuple[dict[str, object], np.ndarray]:
    return find_low_weight_codewords(
        basis, low_weight_method="random-ge", tb=tb, trials=4000, low_weight_class_count=0, **_LW_CLOSED
    )


def test_tripled_random_ge_and_stern_report_support_metric_with_hamming_diagnostics() -> None:
    basis3 = lift_symplectic_rows_to_tripled(_y_heavy_fixture(7, 3))
    payload, rows = _run_random_ge(basis3, tb=3)
    assert payload["retained_weight_classes"] == [3, 4]
    assert payload["headline_weight_metric"] == payload["weight_count_metric"] == "block-support"
    assert payload["weight_counts"] == payload["tb_weight_counts"] == {"3": 1, "4": 1}
    assert payload["hamming_weight_counts"] == {"6": 1, "8": 1}
    assert _row_set(rows) == _row_set(basis3)

    stern_payload, _ = run_stern_low_weight(
        basis3, tb=3, weight_metric="block-support", seed=1, trials=4000, threads=1, low_weight_class_count=0
    )
    assert stern_payload["headline_weight_metric"] == "block-support"
    assert payload["min_weight"] == stern_payload["min_weight"] == 3


@pytest.mark.parametrize(
    "basis",
    [_y_heavy_fixture(7, 3), np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)],
    ids=["y3v4", "mixed_y"],
)
def test_tb2_random_ge_row_set_matches_stern_pauli_completion(basis: np.ndarray) -> None:
    _, rows_random = _run_random_ge(basis, tb=2)
    _, rows_stern = run_stern_low_weight(
        basis, tb=2, weight_metric="block-support", seed=1, trials=4000, threads=1, low_weight_class_count=0
    )
    assert _row_set(rows_random) == _row_set(rows_stern)
    # The lightest Pauli-support class is the brute-force minimum over the whole span.
    brute_min = int(_block_support_row_weights(_span(basis), 2).min())
    assert int(_block_support_row_weights(rows_random, 2).min()) == brute_min
    if basis.shape == (2, 4):
        assert np.ones(4, dtype=np.int8).tobytes() in _row_set(rows_random)


@pytest.mark.parametrize("low_weight_class_count", [0, 1])
@pytest.mark.parametrize(
    ("fixture", "trials", "lw_mode", "extra"),
    [
        ("xxx_zzx", 200, "random-ge", {}),
        ("xxx_zzx", 200, "stern", {"low_weight_params": {"p1": 1, "p2": 1, "window": 2}}),
        ("rank21", 1_000, "random-ge", {}),
        ("rank21", 1_000, "stern", {"low_weight_params": {"p1": 1, "p2": 1, "window": 16}}),
    ],
)
def test_dependent_yyi_is_the_native_pauli_minimum(
    fixture: str, trials: int, lw_mode: str, extra: dict[str, object], low_weight_class_count: int
) -> None:
    basis = _xxx_zzx_fixture() if fixture == "xxx_zzx" else _rank21_xxx_zzx_fixture()
    kwargs = dict(tb=2, trials=trials, low_weight_class_count=low_weight_class_count, stab_target=0, **_LW, **extra)
    payload, rows = find_low_weight_codewords(basis, low_weight_method=lw_mode, **kwargs)
    weights = _block_support_row_weights(rows, tb=2)
    assert int(weights[weights > 0].min()) == 2
    assert payload["retained_weight_classes"][0] == 2
    if fixture == "xxx_zzx":
        assert np.asarray([1, 1, 0, 1, 1, 0], dtype=np.int8).tobytes() in _row_set(rows)


@pytest.mark.skipif(not _HAVE_NATIVE, reason="the desauto helper is not built")
def test_tb2_random_ge_and_stern_have_equal_automorphism_order(tmp_path: Path) -> None:
    common = dict(backend="desauto", tb=2, trials=4000, low_weight_class_count=0, **_LW)
    common["tmp_dir"] = str(tmp_path)
    basis = _y_heavy_fixture(7, 3)
    random_payload = find_automorphisms(basis, low_weight_method="random-ge", **common)
    stern_payload = find_automorphisms(basis, low_weight_method="stern", **common)
    assert random_payload["order"] == stern_payload["order"]


def test_metric_reretention_rejects_negative_completion_cap_before_row_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        low_weight_feed,
        "_binary_rows_view_or_owned",
        lambda _rows: (_ for _ in ()).throw(AssertionError("row normalization must not run")),
    )
    with pytest.raises(ValueError, match="max_bytes must be non-negative"):
        low_weight_feed._apply_low_weight_class_retention_to_payload_rows(
            {"input_rank": 1},
            np.eye(1, dtype=np.int8),
            low_weight_class_count=1,
            max_vectors=0,
            tb=1,
            completion_basis=np.eye(1, dtype=np.int8),
            completion_rank=1,
            completion_max_bytes=-1,
        )


@pytest.mark.parametrize("threads", [1, 4])
def test_random_ge_accumulation_cap_evicts_heavy_classes_at_declared_rows(threads: int) -> None:
    generator = np.random.default_rng(1).integers(0, 2, size=(24, 80), dtype=np.int8)
    payload, _rows = find_low_weight_codewords(
        generator,
        low_weight_method="random-ge",
        tb=1,
        seed=1,
        trials=1_000,
        stab_trials=20,
        stab_target=0,
        threads=threads,
        low_weight_class_count=1,
        max_exhaustive_rows=0,
        max_vectors=60,
        memory_budget_mb=0,
    )
    # Reaching the declared capacity evicts the heaviest whole classes and keeps
    # the lightest; the search runs on to its trial budget instead of stopping.
    assert payload["low_weight_stop_reason"] == "trial-budget"
    assert payload["low_weight_accumulation_cap_hit"] is False
    assert payload["low_weight_trials_done"] == 1_000
    assert payload["low_weight_memory_guard_evicted_rows"] > 0
    assert payload["low_weight_accumulated_rows_at_stop"] <= 60
    assert 0 < payload["accepted_rows_before_class_filter"] <= 60
    retained = [int(weight) for weight in payload["weight_counts"]]
    assert max(retained) < payload["low_weight_memory_guard_reject_weight"]


def _min_pauli_class(rows: np.ndarray, n: int) -> tuple[int, set[bytes]]:
    """(min positive Pauli weight, {rows at that weight}) for a set of [X|Z] rows."""
    mat = np.asarray(rows, dtype=np.int8).reshape(-1, 2 * n) & 1
    weights = _block_support_row_weights(mat, 2) if mat.size else np.zeros(0, dtype=np.int64)
    if not np.any(weights > 0):
        return 0, set()
    wmin = int(weights[weights > 0].min())
    return wmin, _row_set(mat[weights == wmin])


def _structured_fixtures() -> list[tuple[str, int, np.ndarray]]:
    """Y-heavy, mixed-support Y and CSS (no Y) [X|Z] bases."""
    return [
        ("y_heavy_3v4", 7, _y_heavy_fixture(7, 3)),
        (
            "mixed_y",
            6,
            np.array(
                [
                    _pauli_row(6, dict.fromkeys(q, p))
                    for q, p in (((0, 1, 2), "X"), ((0, 1, 2), "Z"), ((0, 3, 4, 5), "X"))
                ]
            ),
        ),
        (
            "css_no_y",
            6,
            np.array(
                [_pauli_row(6, dict.fromkeys(q, p)) for q, p in (((0, 1, 2), "X"), ((3, 4), "Z"), ((0, 3, 4), "X"))]
            ),
        ),
    ]


@pytest.mark.parametrize(("name", "n", "basis"), _structured_fixtures(), ids=[f[0] for f in _structured_fixtures()])
def test_path_a_oracle_and_tb2_lanes_match_brute_force_min_pauli_class(name: str, n: int, basis: np.ndarray) -> None:
    """Path A (tb=3 tripled), Stern tb=2 and random-GE tb=2 recover the exact minimum-Pauli class."""
    common = dict(seed=1, seed_count=6, trials=40000, threads=1, low_weight_class_count=1)
    expected = _min_pauli_class(_span(basis), n)
    _, path_a = run_stern_low_weight(
        lift_symplectic_rows_to_tripled(basis), tb=3, weight_metric="block-support", **common
    )
    assert _min_pauli_class(np.asarray(path_a).reshape(-1, 3 * n)[:, : 2 * n], n) == expected, name
    _, stern = run_stern_low_weight(basis, tb=2, weight_metric="block-support", **common)
    assert _min_pauli_class(stern, n) == expected, name
    kwargs = dict(tb=2, trials=10000, low_weight_class_count=1, stab_target=0, **_LW_CLOSED)
    _, random_rows = find_low_weight_codewords(basis, low_weight_method="random-ge", **kwargs)
    assert _min_pauli_class(random_rows, n) == expected, name


# ---------------------------------------------------------------------------
# Published weight views: recomputed independently of the production metric
# ---------------------------------------------------------------------------


def block_support_weights(rows: np.ndarray, tb: int) -> np.ndarray:
    """Per-row block-support weight, independent of the production helpers on purpose."""
    matrix = np.asarray(rows, dtype=np.int64)
    if matrix.ndim != 2 or matrix.size == 0:
        return np.asarray([], dtype=np.int64)
    if tb <= 1:
        return np.sum(matrix, axis=1, dtype=np.int64)
    n = matrix.shape[1] // tb
    lit = np.zeros((matrix.shape[0], n), dtype=bool)
    for block in range(tb):
        lit |= matrix[:, block * n : (block + 1) * n] != 0
    return np.sum(lit, axis=1, dtype=np.int64)


def all_y_generator(n: int, tb: int) -> np.ndarray:
    """Rank-2 generator whose every nonzero codeword is pure Y: Hamming is exactly twice block support."""
    x = np.zeros((2, n), dtype=np.int8)
    x[0, : n // 2] = 1
    x[1, n // 2 :] = 1
    return np.hstack([x, x]) if tb == 2 else np.hstack([x, x, x ^ x])


def symplectic_fixture() -> np.ndarray:
    return corpus("codetables/n40k4")["s"].astype(np.uint8)


@pytest.mark.parametrize("method", PUBLIC_METHODS)
@pytest.mark.parametrize("tb", (1, 2, 3))
def test_payload_weight_fields_match_recomputed_block_support(method: str, tb: int, tmp_path: Path) -> None:
    """min/max/counts equal the metric recomputed from the returned rows; views agree with each other."""
    matrix = symplectic_fixture() if tb == 1 else all_y_generator(12, tb)
    payload, rows = find_low_weight_codewords(
        matrix,
        tb=tb,
        low_weight_method=method,
        trials=200,
        seed=1,
        threads=1,
        low_weight_class_count=1,
        tmp_dir=str(tmp_path),
    )
    metric = str(payload["weight_count_metric"])
    assert metric == ("hamming" if tb == 1 else "block-support")
    weights = block_support_weights(rows, tb)
    assert weights.size, "the search returned no rows to check"
    counts = {int(k): int(v) for k, v in dict(payload["weight_counts"]).items()}
    assert counts == _weight_counts(weights)
    assert int(payload["min_weight"]) == int(weights.min()) == min(counts)
    assert int(payload["max_weight"]) == int(weights.max())
    retained = [int(c) for c in payload.get("retained_weight_classes", []) or [] if int(c) > 0]
    positive = [w for w in counts if w > 0]
    if retained and positive:
        assert min(positive) == min(retained)
    # The headline (native summariser) and tb_weight_counts (Python helper) agree.
    assert payload["weight_counts"] == payload["tb_weight_counts"]
    assert payload["weight_classes_found"] == payload["tb_weight_classes_found"]
    if tb > 1:
        # The witness bites: Hamming is exactly doubled on every nonzero row.
        hamming = np.sum(np.asarray(rows, dtype=np.int64), axis=1)
        nonzero = weights > 0
        assert nonzero.any() and (hamming[nonzero] == 2 * weights[nonzero]).all()
        assert int(payload["hamming_min_weight"]) == int(hamming.min())
        assert int(weights[nonzero].min()) == 6
        assert payload["hamming_weight_counts"] != payload["weight_counts"]
    assert payload["tb"] == tb and payload["objective"] == "minimum-class"
    _assert_rows_reduce_to_zero(matrix, rows)


def _run_stern_native(matrix: np.ndarray, *, tb: int) -> tuple[dict, np.ndarray]:
    """One raw kernel run, below the Python metric resolution."""
    from autkit._linalg.packing import PackedRows
    from autkit.low_weight import stern_ge_low_weight as sge

    matrix = np.ascontiguousarray(matrix, dtype=np.int8)
    payload, rows = sge._stern_ge_lw_native_module().run_stern_ge_low_weight_packed(
        matrix, tb=tb, iter_count=200, seed_count=1, low_weight_class_count=1
    )
    return dict(payload), PackedRows(rows, matrix.shape[1]).dense()


@pytest.mark.parametrize(("tb", "n"), ((2, 12), (2, 66), (3, 12), (3, 66)))
def test_native_payload_reports_the_search_metric(tb: int, n: int) -> None:
    """The kernel (no Python-side metric resolution) must not report Hamming numbers for a Pauli search."""
    payload, _rows = _run_stern_native(all_y_generator(n, tb), tb=tb)
    assert payload["weight_count_metric"] == "block-support"
    # n=66 crosses packed-word and block boundaries.
    assert payload["min_weight"] == n // 2
    assert payload["hamming_min_weight"] == n
    assert str(payload["min_weight"]) in payload["weight_counts"]
    retained = [int(c) for c in payload["retained_weight_classes"] if int(c) > 0]
    assert retained and payload["min_weight"] == min(retained)


def test_native_tb1_weight_fields_equal_hamming() -> None:
    """At tb=1 the metrics coincide, so every weight field equals the plain Hamming computation."""
    payload, rows = _run_stern_native(symplectic_fixture(), tb=1)
    assert payload["weight_count_metric"] == "hamming"
    assert payload["min_weight"] == payload["hamming_min_weight"]
    assert payload["max_weight"] == payload["hamming_max_weight"]
    assert payload["weight_counts"] == payload["hamming_weight_counts"]
    hamming = np.sum(rows, axis=1, dtype=np.int64)
    assert (payload["min_weight"], payload["max_weight"]) == (int(hamming.min()), int(hamming.max()))


def _rows_for(tb: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """An RREF basis (12 cols) and candidate rows inside its rowspace."""
    rng = np.random.default_rng(20260726 + tb)
    basis = np.zeros((4, 12), dtype=np.int8)
    for index in range(4):
        basis[index, index] = 1
        basis[index, 4:] = (rng.random(8) < 0.45).astype(np.int8)
    rows = [basis[index].copy() for index in range(4)]
    rows += [basis[0] ^ basis[1], basis[1] ^ basis[2] ^ basis[3], basis[0] ^ basis[3]]
    return basis, rows


@pytest.mark.parametrize(
    ("tb", "requested", "resolved"),
    [
        pytest.param(1, None, "hamming", id="tb1-derived"),
        pytest.param(1, "block-support", "block-support", id="tb1-forced-block-support"),
        pytest.param(2, None, "block-support", id="tb2-derived"),
        pytest.param(2, "hamming", "hamming", id="tb2-forced-hamming"),
        pytest.param(3, None, "block-support", id="tb3-derived"),
        pytest.param(3, "hamming", "hamming", id="tb3-forced-hamming"),
    ],
)
def test_published_weight_views_match_an_independent_recomputation(tb: int, requested: object, resolved: str) -> None:
    """Every published weight key recomputed from the returned block; the count dicts are not aliased."""
    basis, rows = _rows_for(tb)
    vectors, fragment = _finish(basis, rows, tb=tb, weight_metric=requested, completion_rank=0)
    assert fragment["resolved_weight_metric"] == resolved
    metric = block_support_weights(vectors, 1 if resolved == "hamming" else tb)
    hamming = block_support_weights(vectors, 1)
    block = block_support_weights(vectors, tb)
    assert (fragment["min_weight"], fragment["max_weight"]) == (int(metric.min()), int(metric.max()))
    assert (fragment["hamming_min_weight"], fragment["hamming_max_weight"]) == (int(hamming.min()), int(hamming.max()))
    as_str = lambda w: {str(k): v for k, v in _weight_counts(w).items()}  # noqa: E731
    assert {str(k): v for k, v in fragment["weight_counts"].items()} == as_str(metric)
    assert {str(k): v for k, v in fragment["hamming_weight_counts"].items()} == as_str(hamming)
    assert {str(k): v for k, v in fragment["tb_weight_counts"].items()} == as_str(block)
    assert fragment["weight_classes_found"] == lwc_finalization._weight_classes_list(fragment["weight_counts"])
    published = [fragment["weight_counts"], fragment["hamming_weight_counts"], fragment["tb_weight_counts"]]
    assert len({id(d) for d in published}) == 3, "equal count dicts must still be independent objects"


def test_public_symplectic_random_ge_runs_on_desauto_and_refuses_backend_none() -> None:
    """The guide's public symplectic random-GE route: Desauto, whole classes and a stability exit."""
    import autkit

    case = corpus("bivariate_bicycle/n72_k12")
    code = {"hx": case["hx"], "hz": case["hz"]}
    options = dict(
        kind="css",
        low_weight_method="random-ge",
        low_weight_representation="symplectic",
        low_weight_class_count=0,
        stab_trials=8,
        stab_target=4,
        threads=1,
        seed=1,
    )
    result = autkit.find_code_automorphisms(code, backend="desauto", **options)
    assert result["raw"]["lw_search_representation"] == "symplectic-tb2"
    assert result["automorphisms"]["order"] == "864"
    with pytest.raises(ValueError, match="backend='none' is not available"):
        autkit.find_code_automorphisms(code, backend="none", **options)
