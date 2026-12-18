"""GF(2) linear algebra: rank/RREF/membership, row dedup, codeword enumeration,
reusable factorisations, matmul kernels, and the analytic zero-code groups."""

from __future__ import annotations

import dataclasses
import itertools
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from _automorphism_cli_test_utils import require_cli
from _code_fixtures import _canonical_rows, _gf2_rank, _random_binary_matrix
from _test_paths import ROOT

import autkit._linalg.gf2_factor as gf2_factor
from autkit._finder.graph import find_graph_automorphisms
from autkit._linalg import gf2_matmul as gf2_matmul_module
from autkit._linalg.gf2_factor import GF2RowSpace, PackedIntRowSpace
from autkit._linalg.gf2_matmul import GF2MatmulResourceError, gf2_matmul, gf2_matmul_is_zero
from autkit._linalg.gf2_rref import (
    gf2_rank,
    gf2_rowspace_membership_mask,
    gf2_rref_basis,
    gf2_rref_key,
    gf2_rref_pivots,
    gf2_rref_rows,
)
from autkit._linalg.gf2_solve import GF2SolvePlan
from autkit._linalg.packing import PackedRows
from autkit.api import find_code_automorphisms
from autkit.automorphism import binary_code_helpers as binary_helpers
from autkit.automorphism import search_options
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.automorphism.binary_code_helpers import (
    _standard_block_wreath_generators,
    _standard_symmetric_generators,
    dedup_binary_rows,
    default_memory_budget_bytes,
    enumerate_binary_codewords,
    exact_enumeration_memory_budget_bytes,
    packed_rows_strictly_ascending,
    sorted_unique_binary_rows,
    stream_binary_codeword_weight_histograms,
)
from autkit.automorphism.native_runtime import (
    _automorphism_native,
    _automorphism_native_extension_available,
)
from autkit.quantum.pauli_tableau import _sym_inverse_validated as sym_inverse
from autkit.quantum.pauli_tableau import stabilizer_tableau
from autkit.runtime.matrix_runtime_io import (
    extract_last_json_object,
    matrix_binary_blob,
    read_native_matrix,
    write_native_matrix,
)


@dataclasses.dataclass(frozen=True)
class GF2MatmulProfile:
    """The dispatch telemetry of one GF(2) product."""

    kernel: str
    shape: tuple[int, int, int]
    temporary_bytes_estimate: int
    max_temp_bytes: int
    left_density: float
    right_density: float
    predicate_only: bool


def _profile(telemetry: tuple, *, predicate_only: bool) -> tuple[object, GF2MatmulProfile]:
    result, kernel, shape, temporary, budget, left_density, right_density = telemetry
    return result, GF2MatmulProfile(kernel, shape, temporary, budget, left_density, right_density, predicate_only)


def gf2_matmul_profile(a, b, *, max_temp_bytes=None):
    """The product and the kernel that computed it."""
    telemetry = gf2_matmul_module._gf2_matmul_impl(a, b, max_temp_bytes=max_temp_bytes, profiling=True)
    return _profile(telemetry, predicate_only=False)


def gf2_matmul_is_zero_profile(a, b, *, max_temp_bytes=None):
    """The zero-product predicate and the kernel that decided it."""
    telemetry = gf2_matmul_module._gf2_matmul_is_zero_impl(a, b, max_temp_bytes=max_temp_bytes, profiling=True)
    return _profile(telemetry, predicate_only=True)


def _reference_gf2_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(int) @ b.astype(int)) % 2


def _hist(values: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {str(int(w)): int(c) for w, c in zip(unique.tolist(), counts.tolist(), strict=True)}


# --- rank / RREF / membership ---------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(0, 0), (0, 7), (5, 0), (4, 9), (12, 5), (65, 130)])
def test_packed_rank_and_rref_match_dense_reference(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(193)
    matrix = rng.integers(0, 2, size=shape, dtype=np.int16)
    basis, pivots = gf2_rref_basis(matrix)
    assert gf2_rank(matrix) == _gf2_rank(matrix) == len(pivots) == int(basis.shape[0])
    assert basis.shape[1] == shape[1]
    assert basis.dtype == np.uint8


def test_rank_rejects_nonbinary_values() -> None:
    with pytest.raises(ValueError, match="binary 0/1"):
        gf2_rank(np.asarray([[2, 3]]))


def test_rref_pivots_and_batched_membership_share_one_basis_contract() -> None:
    generator = np.asarray([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], dtype=np.int8)
    basis, pivots = gf2_rref_basis(generator)
    np.testing.assert_array_equal(gf2_rref_pivots(basis), np.asarray(pivots, dtype=np.int64))
    assert np.array_equal(gf2_rref_rows(generator), basis.astype(np.int8))
    candidates = np.asarray([[0, 0, 0, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 0, 0, 1]], dtype=np.int8)
    np.testing.assert_array_equal(
        gf2_rowspace_membership_mask(basis, np.asarray(pivots), candidates), [True, True, True, False]
    )


def test_native_and_numpy_rowspace_membership_agree(monkeypatch) -> None:
    import autkit._linalg.gf2_rref as gf2_rref_module

    if gf2_matmul_module._gf2_native_module() is None:
        pytest.skip("native GF(2) kernels not built")
    rng = np.random.default_rng(23)
    basis, pivots = gf2_rref_basis((rng.random((40, 150)) < 0.1).astype(np.int8))
    members = (rng.integers(0, 2, size=(500, basis.shape[0])) @ basis.astype(np.int64)) % 2
    rows = np.vstack([members, rng.integers(0, 2, size=(500, 150))]).astype(np.int8)
    native = gf2_rowspace_membership_mask(basis, np.asarray(pivots), rows)
    monkeypatch.setattr(gf2_rref_module, "_gf2_native_module", lambda: None)
    reference = gf2_rowspace_membership_mask(basis, np.asarray(pivots), rows)
    np.testing.assert_array_equal(native, reference)
    assert native[:500].all() and not native[500:].all()


def test_native_packed_rref_is_bit_identical_to_the_python_fallback() -> None:
    import autkit._linalg.gf2_rref as gf2_rref_module
    from autkit._linalg.packing import pack_rows

    if gf2_matmul_module._gf2_native_module() is None:
        pytest.skip("native GF(2) kernels not built")
    rng = np.random.default_rng(29)
    for case in range(400):
        rows, cols = int(rng.integers(0, 90)), int(rng.integers(0, 300))
        dense = (rng.random((rows, cols)) < (0.5, 0.05, 0.15)[case % 3]).astype(np.uint8)
        if case % 5 == 0 and rows > 2:
            dense[1] = dense[0]
            dense[2] = dense[0] ^ dense[1]
        work = pack_rows(dense)
        transform = None
        if case % 3 == 0:
            transform = pack_rows((rng.random((rows, int(rng.integers(0, 130)))) < 0.5).astype(np.uint8))
        columns: int | list[int] = cols if case % 6 else int(rng.integers(0, cols + 1))
        if case % 2 == 1 and cols:
            order = [int(c) for c in rng.permutation(cols)]
            columns = order + order[:3] if case % 7 == 1 else order
        start_row = int(rng.integers(0, rows + 2)) if case % 4 == 0 else 0
        check = (lambda: None) if case % 8 == 0 else None
        native_work, python_work = work.copy(), work.copy()
        native_transform = None if transform is None else transform.copy()
        python_transform = None if transform is None else transform.copy()
        native = gf2_rref_module.rref_packed_inplace(
            native_work, columns=columns, start_row=start_row, transform=native_transform, check=check
        )
        python = gf2_rref_module._rref_packed_python(
            python_work, columns=columns, start_row=start_row, transform=python_transform, check=check
        )
        assert native == python
        np.testing.assert_array_equal(native_work, python_work)
        if transform is not None:
            np.testing.assert_array_equal(native_transform, python_transform)


def test_native_packed_rref_polls_the_check_and_propagates_its_exception() -> None:
    import autkit._linalg.gf2_rref as gf2_rref_module
    from autkit._linalg.packing import pack_rows

    if gf2_matmul_module._gf2_native_module() is None:
        pytest.skip("native GF(2) kernels not built")

    class Stop(RuntimeError):
        pass

    calls = {"count": 0}

    def check() -> None:
        calls["count"] += 1
        if calls["count"] == 3:
            raise Stop

    work = pack_rows(np.random.default_rng(3).integers(0, 2, size=(2048, 8192), dtype=np.uint8))
    with pytest.raises(Stop):
        gf2_rref_module.rref_packed_inplace(work, columns=8192, check=check)
    assert calls["count"] == 3  # once before the kernel, then from inside it


@pytest.mark.parametrize("native", [True, False], ids=["native", "python"])
def test_rank_scan_matches_every_prefix(monkeypatch, native) -> None:
    import autkit._linalg.gf2_rref as gf2_rref_module
    from autkit._linalg.gf2_rref import PackedRankScan
    from autkit._linalg.packing import pack_rows

    rng = np.random.default_rng(31)
    generator = (rng.random((24, 150)) < 0.1).astype(np.uint8)
    rows = ((rng.integers(0, 2, size=(900, 24)) @ generator) % 2).astype(np.uint8)
    rows[::7] = rng.integers(0, 2, size=rows[::7].shape)
    if not native:
        monkeypatch.setattr(gf2_rref_module, "_gf2_native_module", lambda: None)
    elif gf2_rref_module._gf2_native_module() is None:
        pytest.skip("native GF(2) kernels not built")
    scan = PackedRankScan(3)
    for stop in range(0, 900, 113):
        scan.add(pack_rows(rows[stop : stop + 113]))
        assert scan.rank == gf2_rank(rows[: stop + 113]), f"rank differs after rows[:{stop + 113}]"
    capped = PackedRankScan(3, target_rank=10)
    capped.add(pack_rows(rows))
    assert capped.done and capped.rank >= 10


def test_native_basis_extension_checks_its_row_count() -> None:
    native = gf2_matmul_module._gf2_native_module()
    if native is None:
        pytest.skip("native GF(2) kernels not built")
    work = np.asarray([[1], [2], [4]], dtype=np.uint64)
    with pytest.raises(ValueError, match="row count"):
        native._gf2_extend_basis_u64(work, 4)


def test_native_rowspace_membership_refuses_an_output_that_aliases_an_input() -> None:
    native = gf2_matmul_module._gf2_native_module()
    if native is None:
        pytest.skip("native GF(2) kernels not built")
    rows = np.ones((3, 1), dtype=np.uint64)
    basis = np.ones((1, 1), dtype=np.uint64)
    pivots = np.zeros(1, dtype=np.int64)
    for owner in (rows, basis, pivots):
        with pytest.raises(ValueError, match="must not overlap"):
            native._gf2_rowspace_membership_u64(rows, basis, pivots, owner.view(np.uint8).ravel()[:3])
    assert basis[0, 0] == 1 and rows.tolist() == [[1], [1], [1]]


@pytest.mark.parametrize(
    ("basis", "pivots", "rows", "message"),
    (
        (np.zeros((1, 2), dtype=np.int8), np.asarray([0]), np.zeros(2, dtype=np.int8), "rows"),
        (np.zeros(2, dtype=np.int8), np.asarray([0]), np.zeros((1, 2), dtype=np.int8), "basis"),
        (np.zeros((1, 3), dtype=np.int8), np.asarray([0]), np.zeros((1, 2), dtype=np.int8), "column count"),
        (np.zeros((1, 2), dtype=np.int8), np.asarray([], dtype=np.int64), np.zeros((1, 2), dtype=np.int8), "pivots"),
        (np.zeros((1, 2), dtype=np.int8), np.asarray([2]), np.zeros((1, 2), dtype=np.int8), "pivot column"),
    ),
)
def test_rowspace_membership_rejects_invalid_basis_contract(basis, pivots, rows, message) -> None:
    with pytest.raises(ValueError, match=message):
        gf2_rowspace_membership_mask(basis, pivots, rows)


# --- row-set semantics: dedup keeps one first-seen copy (V8) -------------------------------------

_A, _B, _C = [1, 0, 0], [0, 1, 0], [0, 0, 1]


def _m(*rows: list[int], cols: int = 3) -> np.ndarray:
    return np.asarray(rows, dtype=np.int8).reshape(len(rows), cols)


@pytest.mark.parametrize(
    ("matrices", "kwargs", "expected_rows", "expected_shape", "expected_added"),
    [
        ((), {}, [], (0, 0), 0),
        ((np.zeros((0, 5), dtype=np.int8),), {}, [], (0, 5), 0),
        ((np.zeros((0, 0), dtype=np.int8), np.zeros((0, 5), dtype=np.int8)), {}, [], (0, 5), 0),
        ((_m([0, 0, 0], _A, [0, 0, 0]),), {}, [_A], (1, 3), 0),
        ((_m([0, 0, 0], _A, [0, 0, 0]),), {"drop_zero": False}, [[0, 0, 0], _A], (2, 3), 0),
        ((_m(_A, _B), _m(_A, [1, 1, 0])), {}, [_A, _B, [1, 1, 0]], (3, 3), 1),
        ((_m(_A, _B), _m(_A, _B)), {}, [_A, _B], (2, 3), 0),
        ((_m(_A), _m(_A, _A, _B)), {}, [_A, _B], (2, 3), 1),
        ((_m(_A), _m([0, 0, 0], _B)), {}, [_A, _B], (2, 3), 1),
        ((_m(_A), _m(_B), _m(_B, _C)), {}, [_A, _B, _C], (3, 3), 2),
    ],
)
def test_dedup_binary_rows_keeps_first_seen_single_copies(
    matrices, kwargs, expected_rows, expected_shape, expected_added
) -> None:
    out, added = dedup_binary_rows(*matrices, return_added=True, **kwargs)
    assert out.dtype == np.int8
    assert out.shape == expected_shape
    assert out.tolist() == expected_rows
    assert added == expected_added
    with pytest.raises(ValueError, match="column count"):
        dedup_binary_rows(_m(_A), np.array([[1, 0]], dtype=np.int8))


@pytest.mark.parametrize("shape", [(0, 5), (4, 0), (1, 1), (9, 3), (40, 8), (200, 13), (64, 130)])
def test_sorted_unique_binary_rows_equals_numpy_unique(shape) -> None:
    rows = np.random.default_rng(shape[1]).integers(0, 2, size=shape, dtype=np.int8)
    rows = np.vstack([rows, rows[::3]])
    out = sorted_unique_binary_rows(rows)
    assert out.dtype == np.int8
    np.testing.assert_array_equal(out, np.unique(rows, axis=0))


def test_low_weight_union_adapter_uses_shared_vectorized_owner() -> None:
    primary = _m([0, 0, 0], _A, _B)
    secondary = _m(_A, _C, _C)
    rows, duplicates = search_options._union_low_weight_vectors(primary, secondary, cols=3)
    assert rows.tolist() == [_A, _B, _C]
    assert duplicates == 2


# --- codeword enumeration and streaming weight histograms ----------------------------------------


def test_enumerate_binary_codewords_returns_full_rowspace_without_duplicates() -> None:
    got = enumerate_binary_codewords(np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.int8))
    expected = np.asarray([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.int8)
    assert got.dtype == np.int8 and got.shape == (4, 3)
    assert np.array_equal(_canonical_rows(got), _canonical_rows(expected))


@pytest.mark.parametrize("tb", [1, 2, 3])
def test_streaming_weight_histograms_match_dense_random_oracle(tb: int) -> None:
    rng = np.random.default_rng(20260801 + tb)
    basis, _pivots = gf2_rref_basis(rng.integers(0, 2, size=(7, 18), dtype=np.int8))
    dense = enumerate_binary_codewords(basis)
    report = stream_binary_codeword_weight_histograms(basis, tb=tb, max_bytes=1 << 20)
    assert report["weight_counts"] == _hist(np.sum(dense, axis=1))
    assert report["enumeration_mode"] == "streaming"
    assert 0 < int(report["enumeration_working_bytes"]) <= 1 << 20
    if tb > 1:
        support = np.any(dense.reshape((-1, tb, dense.shape[1] // tb)), axis=1)
        assert report["block_weight_counts"] == _hist(np.sum(support, axis=1))


@pytest.mark.usefixtures("pinned_memory_budget")
def test_exact_streaming_budget_is_finite_and_handles_wide_low_rank(monkeypatch) -> None:
    assert exact_enumeration_memory_budget_bytes(0) == default_memory_budget_bytes() >= 64 << 20
    with pytest.raises(ValueError, match="memory_budget_mb"):
        exact_enumeration_memory_budget_bytes(-1)
    wide = np.zeros((2, 20_000), dtype=np.int8)
    wide[0, 0] = wide[1, -1] = 1
    report = stream_binary_codeword_weight_histograms(wide, max_bytes=1 << 20)
    assert report["weight_counts"] == {"0": 1, "1": 2, "2": 1}
    assert int(report["enumeration_working_bytes"]) <= 1 << 20
    rank_zero = np.zeros((0, 20_000), dtype=np.int8)
    assert stream_binary_codeword_weight_histograms(rank_zero, max_bytes=1 << 20)["weight_counts"] == {"0": 1}
    with pytest.raises(ValueError, match=r"total_states=134217728, max_states=67108864"):
        stream_binary_codeword_weight_histograms(np.eye(27, dtype=np.int8), max_bytes=1 << 20)
    monkeypatch.setattr(np, "bitwise_count", None, raising=False)
    report = stream_binary_codeword_weight_histograms(np.eye(4, dtype=np.int8), max_bytes=1 << 20)
    assert report["weight_counts"] == {"0": 1, "1": 4, "2": 6, "3": 4, "4": 1}


def test_numpy_126_fallback_preflight_accounts_for_the_packed_slabs(monkeypatch) -> None:
    rank, cols = 8, 4096
    packed_cols = (cols + 7) // 8
    fixed = 4096 + 2 * rank * cols + 2 * rank * packed_cols + packed_cols + 16 * (cols + 1)
    per_row = 4 * packed_cols + 32
    budget = fixed + 5 * per_row
    generator = np.zeros((rank, cols), dtype=np.int8)
    generator[:, :rank] = np.eye(rank, dtype=np.int8)
    observed: list[int] = []
    fallback = binary_helpers.bitwise_population_count

    def popcount_spy(values: object) -> np.ndarray:
        observed.append(int(np.asarray(values).nbytes))
        return fallback(values)

    monkeypatch.setattr(np, "bitwise_count", None, raising=False)
    monkeypatch.setattr(binary_helpers, "bitwise_population_count", popcount_spy)
    report = stream_binary_codeword_weight_histograms(generator, max_bytes=budget)
    # Slabs are a power of two rows: five admitted rows run as slabs of four.
    assert report["enumeration_block_rows"] == 4
    assert report["enumeration_working_bytes"] == fixed + 4 * per_row <= budget
    assert max(observed) == 4 * packed_cols


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        *[
            ({name: bad}, name)
            for name in ("tb", "max_bytes", "max_states", "block_rows")
            for bad in (True, "1", 1.5, 0)
        ],
        *[({"timeout_sec": bad}, "timeout_sec") for bad in (True, "0.1", -0.1, float("nan"), float("inf"))],
    ],
)
def test_enumeration_controls_are_rejected_before_matrix_work(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        stream_binary_codeword_weight_histograms(object(), **kwargs)


@pytest.mark.parametrize("timeout", [0, 0.0, np.float32(0.0), Fraction(1, 2)])
def test_streaming_histogram_accepts_real_finite_timeout(timeout: object) -> None:
    report = stream_binary_codeword_weight_histograms(np.eye(2, dtype=np.int8), timeout_sec=timeout)
    assert report["weight_counts"] == {"0": 1, "1": 2, "2": 1}


# --- analytic zero-code groups (rank 0) ------------------------------------------------------------

requires_automorphisms = pytest.mark.skipif(
    not (_automorphism_native_extension_available() or (ROOT / "bin" / "automorphisms").exists()),
    reason="automorphisms native backend unavailable",
)


@requires_automorphisms
@pytest.mark.parametrize(("rows", "cols"), [(0, 0), (1, 1), (3, 5), (0, 32)])
def test_flat_zero_code_is_exact_for_direct_and_facade(rows: int, cols: int, tmp_path: Path) -> None:
    matrix = np.zeros((rows, cols), dtype=np.int8)
    direct = find_automorphisms(matrix, backend="desauto", threads=1, tmp_dir=str(tmp_path), max_generators=-1)
    facade = find_code_automorphisms(
        matrix, kind="classical", seed=7, threads=1, tmp_dir=str(tmp_path), max_generators=-1
    )
    assert facade["automorphisms"]["generators"] == direct["generators"] == _standard_symmetric_generators(cols)
    for payload in (direct, facade["raw"]):
        assert payload["status"] == "ok"
        assert payload["cols"] == cols
        assert payload["order"] == str(math.factorial(cols))
        assert payload["backend_method"] == "analytic-symmetric"
        assert payload["order_basis"] == "analytic-standard-symmetric-generators"
        assert payload["complete_code_automorphism_result"] is True


@requires_automorphisms
@pytest.mark.parametrize("low_weight_method", ("random-ge", "stern"))
def test_flat_zero_code_proof_is_independent_of_low_weight_completion(low_weight_method, tmp_path) -> None:
    payload = find_automorphisms(
        np.zeros((0, 5), dtype=np.int8),
        backend="desauto",
        low_weight_method=low_weight_method,
        max_exhaustive_rows=0,
        trials=8,
        stab_trials=1,
        stab_target=1,
        threads=1,
        tmp_dir=str(tmp_path),
        max_generators=-1,
    )
    assert payload["order"] == "120"
    assert payload["desauto_invariant_rows_scope"] == "analytic_universal_binary_code"
    assert payload["analytic_group_proof_validated"] is True
    assert payload["complete_code_automorphism_result"] is True


@requires_automorphisms
@pytest.mark.parametrize(("block_count", "points"), [(2, 0), (2, 3), (3, 1), (3, 3)])
def test_zero_block_code_uses_exact_canonical_wreath_product(block_count, points, tmp_path) -> None:
    degree = block_count * points
    matrix = np.zeros((0, degree), dtype=np.int8)
    payload = find_automorphisms(
        matrix, backend="desauto", tb=block_count, threads=1, tmp_dir=str(tmp_path), max_generators=-1
    )
    assert payload["order"] == str(math.factorial(block_count) ** points * math.factorial(points))
    assert payload["generators"] == _standard_block_wreath_generators(degree, block_count)
    assert payload["backend_method"] == "analytic-block-wreath"
    assert payload["desauto_block_constraint_verified"] is True
    assert payload["complete_code_automorphism_result"] is True
    unconstrained = find_automorphisms(
        matrix, backend="desauto", tb=block_count, add_b=False, threads=1, tmp_dir=str(tmp_path), max_generators=-1
    )
    assert unconstrained["order"] == str(math.factorial(degree))
    assert unconstrained["backend_method"] == "analytic-symmetric"
    assert unconstrained["complete_code_automorphism_result"] is False
    graph = find_graph_automorphisms(matrix, tb=block_count, threads=1, tmp_dir=str(tmp_path), max_generators=-1)
    assert graph["order"] == payload["order"]
    assert graph["generators"] == payload["generators"]
    assert graph["block_constraint_verified"] is True
    assert graph["complete_code_automorphism_result"] is True


@pytest.mark.skipif(not _automorphism_native_extension_available(), reason="nanobind extension unavailable")
def test_rank_zero_code_with_custom_invariants_is_their_stabilizer() -> None:
    """Desauto returns Stab(V) for the zero code, with the block rows of --add-b among V."""
    rows = np.asarray([[1, 1, 0, 0, 0, 0]], dtype=np.int8)
    payload = _automorphism_native.run_native_automorphisms_binary(
        matrix_binary_blob(np.zeros((0, 6), dtype=np.int8)).tobytes(),
        matrix_binary_blob(rows).tobytes(),
        ["--backend", "desauto", "--lw-mode", "external", "--tb", "2", "--add-b"],
    )
    assert payload["status"] == "ok"
    invariants = {tuple(row) for row in np.vstack([rows, np.hstack([np.eye(3, dtype=np.int8)] * 2)])}
    expected = sum(
        {tuple(row[list(np.argsort(perm))]) for row in map(np.asarray, invariants)} == invariants
        for perm in itertools.permutations(range(6))
    )
    assert int(payload["order"]) == expected == 4


@pytest.mark.skipif(not _automorphism_native_extension_available(), reason="nanobind extension unavailable")
@pytest.mark.parametrize(("cols", "extra", "total"), [(5, [], 2), (6, ["--tb", "3", "--add-b"], 3)])
def test_analytic_groups_respect_the_generator_output_cap(cols: int, extra: list[str], total: int) -> None:
    """The analytic symmetric and block-wreath groups keep the --max-json-generators cap and count the rest."""
    blob = matrix_binary_blob(np.zeros((0, cols), dtype=np.int8)).tobytes()
    for cap, kept in (("0", 0), ("1", 1), ("-1", total)):
        payload = _automorphism_native.run_native_automorphisms_binary(
            blob, None, ["--backend", "desauto", "--max-json-generators", cap, *extra]
        )
        assert payload["backend_method"].startswith("analytic-")
        assert len(payload["generators"]) == kept and payload["generator_count"] == total
        assert payload["generators_truncated"] is (kept < total)


@pytest.mark.skipif(not _automorphism_native_extension_available(), reason="nanobind extension unavailable")
def test_an_empty_invariant_feed_is_an_error_not_the_trivial_group() -> None:
    """Weight bounds that retain no class leave Desauto nothing to search; [7,3] simplex has order 168, not 1."""
    simplex = np.array([[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1]], dtype=np.int8)
    blob = matrix_binary_blob(simplex).tobytes()
    argv = ["--backend", "desauto", "--lw-mode", "exhaustive"]
    empty = _automorphism_native.run_native_automorphisms_binary(
        blob, None, [*argv, "--weight-floor", "5", "--weight-ceiling", "6"]
    )
    assert empty["status"] == "error" and "invariant" in empty["message"]
    assert (
        _automorphism_native.run_native_automorphisms_binary(blob, None, [*argv, "--weight-floor", "4"])["order"]
        == "168"
    )


@pytest.mark.skipif(not _automorphism_native_extension_available(), reason="nanobind extension unavailable")
@pytest.mark.parametrize("lane", ["in-process", "leon"])
def test_add_b_keeps_the_block_rows_a_class_of_their_own(lane: str, tmp_path: Path) -> None:
    """--add-b searches Stab(V) meet Stab(B), not the stabilizer of the union V + B."""
    desauto = ROOT / "bin" / "desauto"
    if not desauto.exists():
        pytest.skip("bin/desauto not built")
    argv = ["--backend", "desauto", "--lw-mode", "external", "--tb", "2", "--add-b", "--desauto", str(desauto)]
    argv += ["--tmp-dir", str(tmp_path), "--max-json-generators", "-1"]
    argv += ["--desauto-bundled"] if lane == "in-process" else []

    def run(code: list[list[int]], rows: list[list[int]], *extra: str) -> dict:
        return _automorphism_native.run_native_automorphisms_binary(
            matrix_binary_blob(np.asarray(code, dtype=np.int8)).tobytes(),
            matrix_binary_blob(np.asarray(rows, dtype=np.int8)).tobytes(),
            [*argv, *extra],
        )

    # [0, 1, 3, 2] preserves V + B (mapping the block rows 1010 and 0101 onto 1001 and 0110) but breaks the blocks.
    union = run([[0, 0, 1, 0], [1, 0, 0, 1], [0, 0, 0, 1]], [[1, 1, 1, 1], [0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0]])
    assert (union["status"], union["order"], union["generators"]) == ("ok", "1", [])
    # Block rows already among V join it once, and the known-subgroup seed stays a permutation.
    known = tmp_path / "known.perms"
    known.write_text("2 3 0 1\n1 0 3 2\n", encoding="utf-8")
    seeded = run(
        [[1, 0, 1, 0], [0, 1, 0, 1]], [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]], "--known-subgroup-cols", str(known)
    )
    assert (seeded["status"], seeded["order"], seeded["rows_v"]) == ("ok", "8", 3)
    assert seeded["known_subgroup_generators_used"] == 2


def test_rank_zero_code_with_block_checks_searches_their_code() -> None:
    """With the block rows among the checks, Desauto searches Aut(<B>) meeting Stab(V); no dependent row is added."""
    rows = np.asarray([[1, 1, 0, 0, 0, 0]], dtype=np.int8)
    result = find_automorphisms(
        np.zeros((1, 6), dtype=np.int8),
        vectors=rows,
        tb=2,
        backend="desauto",
        low_weight_method="none",
        engine_options={"add_b_to_checks": True},
    )
    blocks = np.hstack([np.eye(3, dtype=np.int8)] * 2)
    code = {tuple(row) for row in _canonical_rows(blocks)}
    expected = sum(
        {tuple(row) for row in _canonical_rows(blocks[:, list(perm)])} == code
        and {tuple(row[list(perm)]) for row in rows} == {tuple(row) for row in rows}
        for perm in itertools.permutations(range(6))
    )
    assert result["status"] == "ok"
    assert int(result["order"]) == expected == 4


def test_cli_preserves_zero_row_matrix_width_and_dump(tmp_path: Path) -> None:
    require_cli("automorphisms")
    matrix_path, dump_path = tmp_path / "zero.txt", tmp_path / "vectors.bmat"
    write_native_matrix(str(matrix_path), np.zeros((0, 5), dtype=np.int8))
    proc = subprocess.run(
        [str(ROOT / "bin" / "automorphisms"), "--matrix", str(matrix_path), "--backend", "desauto"]
        + ["--lw-mode", "exhaustive", "--dump-vectors", str(dump_path), "--max-json-generators", "-1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = extract_last_json_object(proc.stdout)
    assert (payload["cols"], payload["order"], payload["backend_method"]) == (5, "120", "analytic-symmetric")
    # A rank-0 code has no nonzero codeword to dump.
    assert read_native_matrix(str(dump_path)).size == 0


@pytest.mark.parametrize(
    ("rows", "low_weight_method", "cols"), [(0, "random-ge", 0), (3, "stern", 1), (3, "random-ge", 5)]
)
def test_graph_zero_code_uses_exact_symmetric_group(rows, low_weight_method, cols, tmp_path) -> None:
    payload = find_graph_automorphisms(
        np.zeros((rows, cols), dtype=np.int8),
        low_weight_method=low_weight_method,
        threads=1,
        tmp_dir=str(tmp_path),
        max_generators=-1,
    )
    expected_order = str(math.factorial(cols))
    assert payload["order"] == expected_order
    assert payload["generators"] == _standard_symmetric_generators(cols)
    assert payload["graph_support_zero_rows_removed"] == rows + 1
    assert payload["graph_pipeline_transport"] == "analytic"
    assert payload["complete_code_automorphism_result"] is True


@pytest.mark.parametrize(
    ("capture_generators", "max_generators", "expected_count", "captured_count", "capture_complete"),
    # The cap shortens only the returned list, which then is not a complete capture; the group stays proved.
    ((False, 256, 0, 0, False), (True, 0, 0, 2, False), (True, -1, 2, 2, True)),
)
def test_graph_zero_code_analytic_proof_honors_generator_capture(
    capture_generators, max_generators, expected_count, captured_count, capture_complete, tmp_path
) -> None:
    payload = find_graph_automorphisms(
        np.zeros((0, 5), dtype=np.int8),
        max_generators=max_generators,
        tmp_dir=str(tmp_path),
        engine_options={"capture_generators": capture_generators},
    )
    assert payload["order"] == "120"
    assert len(payload["generators"]) == payload["generator_count"] == expected_count
    assert payload.get("generators_found", expected_count) == captured_count
    assert payload.get("generators_truncated", False) is (expected_count < captured_count)
    assert payload["generator_count_canonical"] == 2
    assert payload["generator_capture_complete"] is capture_complete
    assert payload["complete_code_automorphism_result"] is True


@pytest.mark.parametrize(
    ("tb", "degree", "constraint_group", "expected_order"),
    ((1, 4, "ii_pair_edges", 8), (2, 6, "iii_triplet_edges", 72), (3, 6, "ii_pair_edges", 48)),
)
def test_graph_zero_code_noncanonical_constraints_are_exact_but_scoped(
    tb, degree, constraint_group, expected_order, tmp_path
) -> None:
    payload = find_graph_automorphisms(
        np.zeros((0, degree), dtype=np.int8),
        tb=tb,
        constraint_group=constraint_group,
        tmp_dir=str(tmp_path),
        max_generators=-1,
    )
    assert payload["order"] == str(expected_order)
    assert payload["complete_scoped_graph_automorphism_result"] is True
    assert payload["complete_code_automorphism_result"] is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"low_weight_method": "not-a-method"}, "unknown low_weight_method"),
        (
            {"low_weight_method": "random-ge", "low_weight_params": {"notAKey": 1}},
            "unknown random-GE parameter key",
        ),
        (
            {"low_weight_method": "none", "low_weight_params": {"geUpdate": "cc1"}},
            "low_weight_params are not supported",
        ),
        ({"tb": 0}, "tb must be one of 1, 2, or 3"),
        ({"engine_options": {"store_validate": False}}, "require store_in"),
        ({"engine_options": {"store_class_count": 1}}, "require store_in"),
        ({"engine_options": {"store_append": True}}, "requires store_out"),
    ],
)
def test_graph_zero_code_shortcut_retains_method_option_validation(kwargs, match, tmp_path) -> None:
    with pytest.raises(ValueError, match=match):
        find_graph_automorphisms(np.zeros((0, 5), dtype=np.int8), tmp_dir=str(tmp_path), **kwargs)


# --- reusable factorisations: solve plans, row spaces, incremental bases --------------------------


def _scalar_solve(source: np.ndarray, target: np.ndarray) -> tuple[int, ...] | None:
    """Independent oracle returning the pivot-supported solution."""
    source_bits = np.asarray(source, dtype=np.int8) & 1
    rows, cols = source_bits.shape
    augmented = np.empty((cols, rows + 1), dtype=np.int8)
    augmented[:, :rows] = source_bits.T
    augmented[:, rows] = np.asarray(target, dtype=np.int8) & 1
    pivot_sources: list[int] = []
    pivot_row = 0
    for source_index in range(rows):
        candidate = next((i for i in range(pivot_row, cols) if augmented[i, source_index]), None)
        if candidate is None:
            continue
        augmented[[pivot_row, candidate]] = augmented[[candidate, pivot_row]]
        for index in range(cols):
            if index != pivot_row and augmented[index, source_index]:
                augmented[index] ^= augmented[pivot_row]
        pivot_sources.append(source_index)
        pivot_row += 1
        if pivot_row == cols:
            break
    if any(augmented[index, rows] for index in range(pivot_row, cols)):
        return None
    return tuple(pivot_sources[index] for index in range(pivot_row) if augmented[index, rows])


@pytest.mark.parametrize("native", [True, False])
def test_solve_plans_match_scalar_reference(native: bool, monkeypatch) -> None:
    from autkit._linalg import gf2_solve

    if not native:
        monkeypatch.setattr(gf2_solve, "_reduce_native", lambda: None)
    elif gf2_solve._reduce_native() is None:
        pytest.skip("native GF(2) reduction not built")
    dependent = np.array(
        [[1, 0, 1, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 1, 0, 1, 1, 0], [1, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]],
        dtype=np.int8,
    )
    targets = np.array([[0, 0, 0, 0, 0, 0], [1, 0, 1, 1, 0, 0], [1, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1]], dtype=np.int8)
    for source, wanted in [
        (np.zeros((0, 0), dtype=np.int8), np.zeros((3, 0), dtype=np.int8)),
        (np.zeros((4, 5), dtype=np.int8), np.eye(2, 5, 2, dtype=np.int8)),
        (dependent, targets),
    ]:
        plan = GF2SolvePlan(source, max_batch_rows=2)
        expected = [_scalar_solve(source, target) for target in wanted]
        assert plan.solve_many(wanted) == expected
        assert [plan.solve_one(target) for target in wanted] == expected
        for target, solution in zip(wanted, expected, strict=True):
            if solution is not None:
                np.testing.assert_array_equal(np.bitwise_xor.reduce(source[list(solution)], axis=0) & 1, target)

    rng = np.random.default_rng(0xA17F1)
    for rows, cols in [(0, 7), (1, 1), (4, 11), (12, 4), (14, 14), (23, 65), (75, 140)]:
        for _ in range(6):
            source = rng.integers(0, 2, size=(rows, cols), dtype=np.int8)
            if rows >= 3:
                source[-1] = source[0] ^ source[1]
            wanted = rng.integers(0, 2, size=(19, cols), dtype=np.int8)
            if rows:
                wanted[:3] = source[: min(3, rows)].sum(axis=0, dtype=np.int64) & 1
                wanted[3:6] = (rng.integers(0, 2, size=(3, rows)) @ source) & 1
            plan = GF2SolvePlan(source, max_batch_rows=5)
            expected = [_scalar_solve(source, target) for target in wanted]
            assert plan.solve_many(wanted) == expected


def test_row_space_is_immutable_canonical_and_batched() -> None:
    rows = np.array([[1, 0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 0, 0, 0, 1]], dtype=np.int8)
    space = GF2RowSpace(rows, max_batch_rows=1)
    same_space = GF2RowSpace(np.vstack([rows[1], rows[0], rows[0] ^ rows[1], rows[1]]))
    assert (space.rank, space.pivots) == (2, (0, 1))
    assert space.canonical_key == same_space.canonical_key
    np.testing.assert_array_equal(
        space.contains_many(np.vstack([rows, rows[0] ^ rows[1], np.eye(1, 9, 8, dtype=np.int8)])),
        [True, True, True, False],
    )
    with pytest.raises(ValueError):
        space.basis[0, 0] = 0
    with pytest.raises(ValueError):
        space.basis.setflags(write=True)
    import warnings

    published = space.basis
    assert published is not space.basis
    assert not published.flags.writeable
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        published.shape = (1, published.size)
        published.dtype = np.int8
    np.testing.assert_array_equal(space.basis, same_space.basis)


def test_checkpointed_row_space_publishes_detached_copies_with_fast_path_identity() -> None:
    source = np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
    space = GF2RowSpace(source, check=lambda: None)
    fast = GF2RowSpace(source)
    original_hash = hash(space.canonical_key)
    published = space.basis
    assert not published.flags.writeable and published.flags.owndata
    published.setflags(write=True)
    published[:] = 0
    np.testing.assert_array_equal(space.basis, fast.basis)
    assert space.canonical_key == fast.canonical_key
    assert hash(space.canonical_key) == original_hash == hash(fast.canonical_key)


@pytest.mark.parametrize("cols", [0, 7, 64, 65, 257])
def test_packed_int_row_space_matches_dense_factor_without_densifying_basis(cols: int) -> None:
    rng = np.random.default_rng(0xA17F2 + cols)
    dense_space = GF2RowSpace(rng.integers(0, 2, size=(19, cols), dtype=np.int8), max_batch_rows=7)
    words = tuple(int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little") for row in dense_space.basis)
    packed = PackedIntRowSpace(cols, pivots=dense_space.pivots, basis_words=words)
    targets = rng.integers(0, 2, size=(43, cols), dtype=np.int8)
    targets[: dense_space.rank] = dense_space.basis
    expected = dense_space.contains_many(targets)
    np.testing.assert_array_equal(packed.contains_many(targets), expected)
    assert packed.rank == dense_space.rank


def test_row_space_checkpoint_interrupts_packed_rref_before_unpack(monkeypatch: pytest.MonkeyPatch) -> None:
    class DeadlineExpired(RuntimeError):
        pass

    real_rref = gf2_factor.rref_packed_inplace
    state = {"in_rref": False, "checks": 0}

    def checked_rref(*args: object, **kwargs: object):
        state["in_rref"] = True
        return real_rref(*args, **kwargs)

    def check() -> None:
        if state["in_rref"]:
            state["checks"] += 1
            if state["checks"] == 2:
                raise DeadlineExpired

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("expired packed RREF entered dense unpack")

    monkeypatch.setattr(gf2_factor, "rref_packed_inplace", checked_rref)
    monkeypatch.setattr(gf2_factor, "unpack_rows", forbidden)
    with pytest.raises(DeadlineExpired):
        GF2RowSpace(np.eye(64, dtype=np.int8), check=check)
    assert state["checks"] == 2


@pytest.mark.parametrize("shape", [(0, 0), (0, 7), (3, 0), (3, 9)])
def test_checkpointed_zero_rank_shapes_match_deadline_disabled(shape: tuple[int, int]) -> None:
    source = np.zeros(shape, dtype=np.uint8)
    fast, checkpointed = GF2RowSpace(source), GF2RowSpace(source, check=lambda: None)
    cols = shape[1]
    assert fast.rank == checkpointed.rank == 0
    assert fast.pivots == checkpointed.pivots == ()
    assert fast.basis.shape == checkpointed.basis.shape == (0, cols)
    assert fast.canonical_key == checkpointed.canonical_key
    assert hash(fast.canonical_key) == hash(checkpointed.canonical_key)
    np.testing.assert_array_equal(checkpointed.contains_many(np.zeros((3, cols), dtype=np.uint8)), [True] * 3)
    if cols:
        nonmember = np.eye(1, cols, cols - 1, dtype=np.uint8)[0]
        assert not fast.contains_many(nonmember[None])[0] and not checkpointed.contains_many(nonmember[None])[0]


def test_canonical_keys_match_rref_contract_and_little_endian_packing() -> None:
    space = GF2RowSpace(np.array([[1, 0, 0, 0, 0, 0, 0, 0, 1]], dtype=np.int8))
    assert space.canonical_key[:3] == (9, 1, (0,))
    assert space.canonical_key[3].content_equals(b"\x01\x01")
    rng = np.random.default_rng(8701)
    for rows in (0, 1, 5, 12):
        for cols in (0, 1, 8, 9, 64, 65, 129):
            matrix = rng.integers(0, 2, size=(rows, cols), dtype=np.int8)
            actual, expected = GF2RowSpace(matrix).canonical_key, gf2_rref_key(matrix)
            assert actual[:3] == expected[:3]
            assert actual[3].content_equals(expected[3])


@pytest.mark.parametrize("bad_limit", [True, False, 0, -1, 1.5])
def test_batch_bounds_are_strict(bad_limit: object) -> None:
    for build in (
        lambda: GF2SolvePlan(np.eye(2, dtype=np.int8), max_batch_rows=bad_limit),
        lambda: GF2RowSpace(np.eye(2, dtype=np.int8), max_batch_rows=bad_limit),
    ):
        with pytest.raises((TypeError, ValueError)):
            build()


def test_factorization_shape_errors_and_detached_source_rows() -> None:
    with pytest.raises(ValueError, match="source_rows must be 2D"):
        GF2SolvePlan(np.array([1, 0], dtype=np.int8))
    plan = GF2SolvePlan(np.eye(3, dtype=np.int8))
    with pytest.raises(ValueError, match="target shape"):
        plan.solve_one(np.zeros(2, dtype=np.int8))
    with pytest.raises(ValueError, match="targets must be 2D"):
        plan.solve_many(np.zeros(3, dtype=np.int8))
    with pytest.raises(ValueError, match="column count"):
        plan.solve_many(np.zeros((2, 4), dtype=np.int8))

    source = np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
    plan = GF2SolvePlan(source)
    import warnings

    published = plan.source_rows
    assert published is not plan.source_rows
    assert not published.flags.writeable
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        published.shape = (1, 6)
        published.dtype = np.int8
    with pytest.raises(ValueError):
        published.setflags(write=True)
    assert (plan.source_row_count, plan.column_count) == (2, 3)
    np.testing.assert_array_equal(plan.source_rows, source)
    assert plan.solve_many(source) == [(0,), (1,)]


@pytest.mark.parametrize("bad", [[0.1, 1.9], [2, 3], [np.nan, 0.0], ["0", "1"]])
def test_public_factorizations_reject_nonbinary_values(bad: list[object]) -> None:
    row, rows = np.asarray(bad), np.asarray([bad])
    space, plan = GF2RowSpace(np.eye(2, dtype=np.int8)), GF2SolvePlan(np.eye(2, dtype=np.int8))
    for call in (
        lambda: GF2RowSpace(rows),
        lambda: GF2SolvePlan(rows),
        lambda: space.contains_many(rows),
        lambda: plan.solve_one(row),
    ):
        with pytest.raises(ValueError, match="binary 0/1"):
            call()


# --- matmul kernels -----------------------------------------------------------------------------


# Shapes straddle the >= 96 float64-BLAS threshold plus zero-sized edges.
@pytest.mark.parametrize(
    "rows,inner,cols",
    [
        (1, 1, 1),
        (3, 5, 2),
        (7, 40, 11),
        (10, 95, 10),
        (10, 96, 10),
        (12, 130, 9),
        (50, 200, 50),
        (0, 5, 3),
        (4, 0, 6),
        (4, 5, 0),
    ],
)
def test_gf2_matmul_matches_reference_across_shapes(rows: int, inner: int, cols: int) -> None:
    rng = np.random.default_rng(20260703 + rows * 97 + inner * 13 + cols)
    a, b = _random_binary_matrix(rng, rows, inner), _random_binary_matrix(rng, inner, cols)
    result = gf2_matmul(a, b)
    assert result.dtype == np.int8
    np.testing.assert_array_equal(result, _reference_gf2_matmul(a, b))


def test_native_matmul_under_a_call_deadline_matches_the_unbounded_product(monkeypatch) -> None:
    from autkit.runtime.deadline import call_deadline

    if gf2_matmul_module._gf2_native_module() is None:
        pytest.skip("native GF(2) kernels not built")
    rng = np.random.default_rng(41)
    a, b = _random_binary_matrix(rng, 300, 700), _random_binary_matrix(rng, 700, 260)
    expected = gf2_matmul(a, b)
    monkeypatch.setattr(gf2_matmul_module, "_GF2_MATMUL_DEADLINE_CHUNK_OPS", 700 * 260 * 7)
    with call_deadline(60.0):
        chunked, profile = gf2_matmul_profile(a, b)
    assert profile.kernel == "native-xor-rows"
    np.testing.assert_array_equal(chunked, expected)


def test_css_symplectic_round_trip_via_shared_matmul() -> None:
    stabilizers = np.asarray([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
    n, _k, _phases, tableau = stabilizer_tableau(stabilizers)
    np.testing.assert_array_equal(gf2_matmul(sym_inverse(tableau), tableau), np.eye(2 * n, dtype=np.int8))


def test_matmul_dispatch_uses_shape_and_memory_not_inner_width_alone() -> None:
    result, small = gf2_matmul_profile(np.ones((1, 96), dtype=np.int8), np.ones((96, 1), dtype=np.int8))
    np.testing.assert_array_equal(result, np.zeros((1, 1), dtype=np.int8))
    assert small.kernel == "integer"
    rng = np.random.default_rng(20260801)
    # int64 operands are normalized by a charged copy.
    left = rng.integers(0, 2, size=(10, 96), dtype=np.int64)
    right = rng.integers(0, 2, size=(96, 10), dtype=np.int64)
    fast, unbounded = gf2_matmul_profile(left, right, max_temp_bytes=1 << 20)
    bounded, bounded_profile = gf2_matmul_profile(left, right, max_temp_bytes=2_000)
    np.testing.assert_array_equal(fast, _reference_gf2_matmul(left, right))
    np.testing.assert_array_equal(bounded, fast)
    assert (unbounded.kernel, bounded_profile.kernel) == ("float64-blas", "integer")
    assert (
        bounded_profile.temporary_bytes_estimate <= bounded_profile.max_temp_bytes < unbounded.temporary_bytes_estimate
    )
    with pytest.raises(GF2MatmulResourceError, match="returned output array is excluded"):
        gf2_matmul_profile(left, right, max_temp_bytes=1)


@pytest.mark.parametrize("inner", [255, 256, 65_535, 65_536])
def test_float_blas_parity_conversion_is_exact_at_unsigned_width_boundaries(inner: int) -> None:
    result, profile = gf2_matmul_profile(np.ones((4, inner), dtype=np.uint8), np.ones((inner, 5), dtype=np.uint8))
    np.testing.assert_array_equal(result, np.full((4, 5), inner & 1, dtype=np.int8))
    assert profile.kernel == "float64-blas"


def test_matmul_sparse_frontend_preserves_exact_parity() -> None:
    sparse = pytest.importorskip("scipy.sparse")
    left = np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.int8)
    right = np.asarray([[1, 1], [0, 1], [1, 0]], dtype=np.int8)
    result, profile = gf2_matmul_profile(sparse.csr_matrix(left), right)
    np.testing.assert_array_equal(result, _reference_gf2_matmul(left, right))
    assert profile.kernel == "sparse-tiled"
    assert profile.temporary_bytes_estimate <= profile.max_temp_bytes


_needs_bitwise_count = pytest.mark.skipif(not hasattr(np, "bitwise_count"), reason="NumPy 1.x fallback")


@_needs_bitwise_count
def test_matmul_packed_popcount_handles_word_tails_and_minimal_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gf2_matmul_module, "_gf2_native_module_cache", None)
    for inner in (64, 63):
        rng = np.random.default_rng(20260802 + inner)
        left = rng.integers(0, 2, size=(128, inner), dtype=np.int8)
        right = rng.integers(0, 2, size=(inner, 128), dtype=np.int8)
        result, profile = gf2_matmul_profile(left, right)
        np.testing.assert_array_equal(result, _reference_gf2_matmul(left, right))
        assert profile.kernel == "packed-popcount"
        assert profile.temporary_bytes_estimate <= profile.max_temp_bytes
    # One byte under the minimal one-cell tile (63-wide pair from the loop) falls back to integer.
    minimum = int(left.size + right.size) + 2 * int((left.shape[0] + right.shape[1]) * 8) + 32
    packed, exact_fit = gf2_matmul_profile(left, right, max_temp_bytes=minimum)
    fallback, short = gf2_matmul_profile(left, right, max_temp_bytes=minimum - 1)
    np.testing.assert_array_equal(fallback, packed)
    assert (exact_fit.kernel, exact_fit.temporary_bytes_estimate, short.kernel) == (
        "packed-popcount",
        minimum,
        "integer",
    )


@_needs_bitwise_count
def test_matmul_packed_popcount_dispatch_respects_memory_budget() -> None:
    rng = np.random.default_rng(20260803)
    left = rng.integers(0, 2, size=(16, 4096), dtype=np.int64)
    right = rng.integers(0, 2, size=(4096, 16), dtype=np.int64)
    packed, unbounded = gf2_matmul_profile(left, right)
    minimum_dense_budget = int(left.size + right.size)
    bounded, bounded_profile = gf2_matmul_profile(left, right, max_temp_bytes=minimum_dense_budget)
    np.testing.assert_array_equal(packed, bounded)
    assert (unbounded.kernel, bounded_profile.kernel) == ("packed-popcount", "integer")
    assert bounded_profile.temporary_bytes_estimate <= bounded_profile.max_temp_bytes
    with pytest.raises(GF2MatmulResourceError, match="dense-normalization"):
        gf2_matmul_profile(left, right, max_temp_bytes=minimum_dense_budget - 1)


def test_binary_byte_operands_are_read_in_place_and_the_default_cap_follows_the_memory_budget(monkeypatch) -> None:
    from autkit.automorphism import binary_code_helpers
    from autkit.runtime.deadline import own_deadline

    rng = np.random.default_rng(20261027)
    left = rng.integers(0, 2, size=(64, 96), dtype=np.int8)
    right = rng.integers(0, 2, size=(96, 64), dtype=np.uint8)
    _product, profile = gf2_matmul_profile(left, right, max_temp_bytes=0)
    assert profile.temporary_bytes_estimate == 0
    wide = left.astype(np.int64)
    floor = int(wide.size + right.size) - 1
    monkeypatch.setattr(gf2_matmul_module, "_GF2_MATMUL_DEFAULT_MAX_TEMP_BYTES", floor)
    with pytest.raises(GF2MatmulResourceError, match="dense-normalization"):
        gf2_matmul(wide, right.astype(np.int64), max_temp_bytes=floor)
    measured = []

    def budget() -> int:
        measured.append(1)
        return 4 * (floor + 1 << 4)

    monkeypatch.setattr(binary_code_helpers, "default_memory_budget_bytes", budget)
    with own_deadline(None):
        for _ in range(2):
            np.testing.assert_array_equal(gf2_matmul(wide, right.astype(np.int64)), _reference_gf2_matmul(wide, right))
    assert measured == [1]


def test_the_default_cap_follows_the_memory_budget_the_call_resolved(monkeypatch) -> None:
    """A resolved `memory_budget_mb` is the call's budget: the product cap derives from it, not a fresh probe."""
    from autkit.automorphism import binary_code_helpers
    from autkit.runtime.deadline import own_deadline

    rng = np.random.default_rng(20261029)
    left = rng.integers(0, 2, size=(64, 96), dtype=np.int64)
    right = rng.integers(0, 2, size=(96, 64), dtype=np.int64)
    floor = int(left.size + right.size) - 1
    monkeypatch.setattr(gf2_matmul_module, "_GF2_MATMUL_DEFAULT_MAX_TEMP_BYTES", floor)
    monkeypatch.setattr(binary_code_helpers, "default_memory_budget_bytes", lambda: 4 * floor)
    with own_deadline(None), pytest.raises(GF2MatmulResourceError, match="dense-normalization"):
        gf2_matmul(left, right)
    with own_deadline(None):
        assert binary_code_helpers.exact_enumeration_memory_budget_bytes(1) == 1 << 20
        np.testing.assert_array_equal(gf2_matmul(left, right), _reference_gf2_matmul(left, right))


def test_a_nested_default_budget_keeps_the_explicit_call_budget(monkeypatch) -> None:
    """A later default resolution in the same call reuses the explicit budget instead of measuring afresh."""
    from autkit.automorphism import binary_code_helpers
    from autkit.runtime.deadline import own_deadline

    monkeypatch.setattr(binary_code_helpers, "default_memory_budget_bytes", lambda: 8 << 30)
    with own_deadline(None):
        assert binary_code_helpers.exact_enumeration_memory_budget_bytes(1024) == 1 << 30
        assert binary_code_helpers.exact_enumeration_memory_budget_bytes(0) == 1 << 30


@pytest.mark.parametrize(
    ("left", "right", "budget", "match"),
    [
        (np.eye(2), np.eye(2), -1, "max_temp_bytes"),
        *[(np.eye(2), np.eye(2), bad, "max_temp_bytes") for bad in (0.0, np.float64(1.0), True)],
        (np.ones(2), np.ones((2, 1)), None, "two-dimensional"),
        (np.ones((2, 3)), np.ones((2, 1)), None, "inner dimensions"),
    ],
)
def test_matmul_resource_budget_and_shapes_are_strict(left, right, budget, match) -> None:
    kwargs = {} if budget is None else {"max_temp_bytes": budget}
    with pytest.raises(ValueError, match=match):
        gf2_matmul_profile(left.astype(np.int8), right.astype(np.int8), **kwargs)


def _native_byte_kernel():
    native = pytest.importorskip("autkit._automorphism_native")
    if not hasattr(native, "_gf2_matmul_u8_into"):
        pytest.skip("the optional native extension predates the GF(2) byte kernels")
    return native


def test_native_byte_kernel_matches_modulo_two_reference_on_randomized_shapes() -> None:
    native = _native_byte_kernel()
    rng = np.random.default_rng(20260814)
    edge_shapes = [(0, 0, 0), (0, 7, 5), (4, 0, 6), (3, 5, 0), (1, 65, 2), (7, 129, 9)]
    for case in range(250):
        if case < len(edge_shapes):
            rows, inner, cols = edge_shapes[case]
        else:
            rows, inner, cols = int(rng.integers(0, 25)), int(rng.integers(0, 193)), int(rng.integers(0, 25))
        left = rng.integers(0, 256, size=(rows, inner), dtype=np.uint8)
        right = rng.integers(0, 256, size=(inner, cols), dtype=np.uint8)
        out = np.empty((rows, cols), dtype=np.uint8)
        native._gf2_matmul_u8_into(left, right, out)
        expected = ((left & np.uint8(1)) @ (right & np.uint8(1))) & np.uint8(1)
        np.testing.assert_array_equal(out, expected, err_msg=f"case={case}")
        assert bool(native._gf2_matmul_u8_is_zero(left, right)) is (not bool(np.any(expected)))

    # Non-contiguous / non-uint8 inputs are converted; the caller's output buffer is written in place.
    left = np.asfortranarray(np.asarray([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], dtype=np.uint16))
    right = np.asarray([[9, 1, 9, 0], [9, 0, 9, 1], [9, 1, 9, 1], [9, 1, 9, 0]], dtype=np.int8)[:, 1::2]
    out = np.full((3, 2), 99, dtype=np.uint8)
    native._gf2_matmul_u8_into(left, right, out)
    np.testing.assert_array_equal(out, ((left.astype(np.uint8) & 1) @ (right.astype(np.uint8) & 1)) & 1)


def test_native_byte_kernel_rejects_bad_outputs_without_touching_them() -> None:
    native = _native_byte_kernel()
    left = np.asarray([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], dtype=np.uint8)
    right = np.asarray([[1, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)
    readonly = np.full((3, 2), 99, dtype=np.uint8)
    readonly.flags.writeable = False
    for out in [
        np.full((3, 4), 99, dtype=np.uint8)[:, ::2],
        np.full((3, 2), 99, dtype=np.uint8, order="F"),
        np.full((3, 2), 99, dtype=np.int8),
        np.full((3, 2), 99, dtype=np.float64),
        readonly,
        np.full(6, 99, dtype=np.uint8),
    ]:
        before = out.copy()
        with pytest.raises(TypeError):
            native._gf2_matmul_u8_into(left, right, out)
        np.testing.assert_array_equal(out, before)

    square = np.asarray([[1, 0], [0, 1]], dtype=np.uint8)
    with pytest.raises(ValueError, match="output shape"):
        native._gf2_matmul_u8_into(square, square, np.empty((1, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="inner dimensions"):
        native._gf2_matmul_u8_into(square, np.empty((3, 2), dtype=np.uint8), np.empty((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="must not overlap"):
        native._gf2_matmul_u8_into(square, square, square)


@pytest.mark.parametrize("nonzero", [False, True])
def test_zero_product_predicate_matches_materialized_product_without_output(nonzero: bool) -> None:
    rng = np.random.default_rng(20260817 + int(nonzero))
    left = np.zeros((128, 256), dtype=np.uint8)
    right = np.zeros((256, 96), dtype=np.uint8)
    left[:, :128] = rng.integers(0, 2, size=(128, 128), dtype=np.uint8)
    right[128:, :] = rng.integers(0, 2, size=(128, 96), dtype=np.uint8)
    if nonzero:
        left[0, 0] = right[0, 0] = 1
    observed, profile = gf2_matmul_is_zero_profile(left, right)
    assert observed is (not bool(np.any(gf2_matmul(left, right))))
    assert profile.predicate_only is True
    assert profile.temporary_bytes_estimate <= profile.max_temp_bytes
    assert profile.kernel.endswith("zero")


def test_zero_product_predicate_honors_minimal_tile_budget_and_sparse_tiles(monkeypatch) -> None:
    monkeypatch.setattr(gf2_matmul_module, "_gf2_native_module_cache", None)
    left = np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.int64)
    right = np.asarray([[1, 0, 1, 0], [0, 0, 0, 0], [1, 0, 1, 0]], dtype=np.int64)
    budget = int(left.size + right.size) + right.shape[1]
    observed, profile = gf2_matmul_is_zero_profile(left, right, max_temp_bytes=budget)
    assert observed is True
    assert (profile.kernel, profile.temporary_bytes_estimate) == ("integer-tiled-zero", budget)
    with pytest.raises(GF2MatmulResourceError, match="integer-tiled-zero"):
        gf2_matmul_is_zero(left, right, max_temp_bytes=budget - 1)

    sparse = pytest.importorskip("scipy.sparse")
    observed, profile = gf2_matmul_is_zero_profile(
        sparse.csr_matrix(left), sparse.csr_matrix(np.asarray([[1, 0], [0, 0], [1, 0]], dtype=np.uint8))
    )
    assert observed is True
    assert profile.kernel == "sparse-tiled-zero"
    assert profile.left_density == pytest.approx(0.5)


# --- packed rows -----------------------------------------------------------------------------------


def _packed(*rows: list[int], cols: int) -> PackedRows:
    return PackedRows.from_dense(np.asarray(rows, dtype=np.int8).reshape(-1, cols))


@pytest.mark.parametrize("chunk_rows", [1, 2, 65536])
def test_packed_rows_strictly_ascending_by_weight_then_bytes(chunk_rows: int) -> None:
    def ascending(rows: PackedRows) -> bool:
        return packed_rows_strictly_ascending(rows.byte_rows(), rows.hamming_weights(), chunk_rows=chunk_rows)

    a, b, c = [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]
    # Bytewise little-endian keys: column 0 sets 0x01, column 1 sets 0x02.
    assert ascending(_packed(a, b, c, cols=4))
    assert not ascending(_packed(b, a, c, cols=4))  # descending inside a weight tie
    assert not ascending(_packed(a, a, c, cols=4))  # a duplicate
    assert not ascending(_packed(c, a, cols=4))  # descending weight
    # 65 columns span two words, and the byte order is not the word order:
    # bytewise, column 64 (word 1) sorts before column 8 (byte 1 of word 0).
    col8, col64 = np.zeros(65, np.int8), np.zeros(65, np.int8)
    col8[8], col64[64] = 1, 1
    assert ascending(PackedRows.from_dense(np.vstack([col64, col8])))
    assert not ascending(PackedRows.from_dense(np.vstack([col8, col64])))


def test_packed_rows_reject_set_padding_bits_and_column_indexing() -> None:
    words = np.array([[1], [1 << 7]], dtype=np.uint64)
    with pytest.raises(ValueError, match="bits set past the column count"):
        PackedRows.from_untrusted_words(words, 7)
    rows = PackedRows.from_untrusted_words(words[:1], 7)
    assert rows.dense().tolist() == [[1, 0, 0, 0, 0, 0, 0]]
    with pytest.raises(IndexError, match="select rows only"):
        rows[:, :3]


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("cols", [7, 64, 130])
def test_permutation_rowspace_test_matches_the_permuted_rref(cols: int, native: bool, monkeypatch) -> None:
    """The test of mapped defining rows agrees with comparing permuted and original RREFs."""
    from autkit._linalg import gf2_rref as rref_module
    from autkit._linalg.gf2_rref import gf2_permutations_preserve_rowspace, gf2_rref_basis, rref_packed_inplace
    from autkit._linalg.packing import pack_rows

    native_calls: list[int] = []
    if native:
        module = rref_module._gf2_native_module()
        assert module is not None, "the native GF(2) kernels are not built"

        class _Counting:
            def __getattr__(self, name: str) -> object:
                return getattr(module, name)

            def _gf2_permutations_preserve_rowspace_u64(self, *args: object) -> None:
                native_calls.append(1)
                module._gf2_permutations_preserve_rowspace_u64(*args)

        monkeypatch.setattr(rref_module, "_gf2_native_module", _Counting)
    else:
        monkeypatch.setattr(rref_module, "_gf2_native_module", lambda: None)

    rng = np.random.default_rng(cols)
    half = cols // 2
    left = _random_binary_matrix(rng, max(1, half // 3), half)
    # A code with two equal blocks: block swaps and equal permutations of both blocks preserve it.
    rows = np.zeros((2 * left.shape[0], 2 * half), dtype=np.int8)
    rows[: left.shape[0], :half] = left
    rows[left.shape[0] :, half:] = left
    rows = np.hstack([rows, np.zeros((rows.shape[0], cols - 2 * half), dtype=np.int8)])
    basis, pivots = gf2_rref_basis(rows)
    swap = np.r_[np.arange(half, 2 * half), np.arange(half), np.arange(2 * half, cols)]
    perms = np.stack([np.arange(cols), swap, *(rng.permutation(cols) for _ in range(20))]).astype(np.int64)

    def preserved(perm: np.ndarray) -> bool:
        mapped = np.zeros_like(rows)
        mapped[:, perm] = rows
        work = pack_rows(np.vstack([basis, mapped]))
        rank, _ = rref_packed_inplace(work, columns=cols)
        return rank == basis.shape[0]

    expected = [preserved(perm) for perm in perms]
    got = gf2_permutations_preserve_rowspace(pack_rows(rows), pack_rows(basis), np.asarray(pivots), perms)
    assert got.tolist() == expected
    assert expected[:2] == [True, True] and not all(expected)
    assert bool(native_calls) is native


def test_permutation_rowspace_kernel_rejects_bits_past_the_degree() -> None:
    """A set padding bit would map through an image past the permutation; the binding refuses it."""
    from autkit._linalg.gf2_matmul import _gf2_native_module

    module = _gf2_native_module()
    assert module is not None
    rows = np.zeros((1, 2), dtype=np.uint64)
    rows[0, 1] = np.uint64(1) << np.uint64(10)  # column 74 of a degree-65 permutation
    basis = np.zeros((0, 2), dtype=np.uint64)
    with pytest.raises(ValueError, match="past the permutation degree"):
        module._gf2_permutations_preserve_rowspace_u64(
            rows, basis, np.zeros(0, dtype=np.int64), np.arange(65, dtype=np.int64)[None, :], np.zeros(1, np.uint8)
        )


def test_rref_packed_python_clamps_integer_columns_and_native_rref_is_reentrant() -> None:
    import autkit._linalg.gf2_rref as gf2_rref_module
    from autkit._linalg.packing import pack_rows

    rng = np.random.default_rng(2026)
    dense = rng.integers(0, 2, size=(12, 80), dtype=np.uint8)
    w_native = pack_rows(dense)
    w_python = w_native.copy()
    # Integer columns exceeding 64 * words (128) must clamp cleanly in both backends.
    res_native = gf2_rref_module.rref_packed_inplace(w_native, columns=200)
    res_python = gf2_rref_module._rref_packed_python(w_python, columns=200)
    assert res_native == res_python
    np.testing.assert_array_equal(w_native, w_python)

    # Reentrant RREF (>1024 rows triggers byte-table elimination path in C++) inside check callback.
    outer_dense = rng.integers(0, 2, size=(1100, 140), dtype=np.uint8)
    inner_dense = rng.integers(0, 2, size=(1100, 200), dtype=np.uint8)
    w_ref = pack_rows(outer_dense)
    ref_out = gf2_rref_module._rref_packed_python(w_ref, columns=140)

    fired = {"done": False}

    def nested_check() -> None:
        if not fired["done"]:
            fired["done"] = True
            w_inner = pack_rows(inner_dense)
            inner_rank, _ = gf2_rref_module.rref_packed_inplace(w_inner, columns=200)
            assert inner_rank > 0

    w_reentrant = pack_rows(outer_dense)
    reentrant_out = gf2_rref_module.rref_packed_inplace(w_reentrant, columns=140, check=nested_check)
    assert fired["done"] is True
    assert reentrant_out == ref_out
    np.testing.assert_array_equal(w_reentrant, w_ref)
