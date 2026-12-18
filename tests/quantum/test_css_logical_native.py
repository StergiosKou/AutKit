"""Native CSS logical-operator search: diagonal and compact scaling."""

from __future__ import annotations

import hashlib
import itertools
import math

import numpy as np
import pytest
from _automorphism_cli_test_utils import css_logical_ok
from _code_fixtures import CODE_16_10_2_TEXT, CODE_422, CODE_422_TEXT, repo_code
from _timing import NO_WORK_TIMER, assert_ends_by_timer, wall_seconds

import autkit
from autkit.bindings import _runtime as binding_runtime
from autkit.matrix_io import parse_binary_matrix_text
from autkit.quantum import css_logical
from autkit.quantum.css_code import css_code
from autkit.quantum.css_logical import (
    CommMethodData,
    DiagLOActionsData,
    _write_int_matrix_native,
)
from autkit.runtime import deadline


def _resolves(helper_name: str) -> bool:
    return binding_runtime.has_executable(binding_runtime.resolve_cmd_path(helper_name))


def _require_backends() -> None:
    if not css_logical_ok(css_logical._css_logical_diag_extension_available, "css_logical_diag"):
        pytest.skip("css_logical diagonal backend not built")
    if not css_logical_ok(css_logical._css_logical_comm_extension_available, "css_logical_comm"):
        pytest.skip("css_logical commutator backend not built")


def _mobius_cp_reference(phase_vectors: np.ndarray, v_list: np.ndarray, modulus: int) -> np.ndarray:
    masks = [sum(1 << i for i, bit in enumerate(np.asarray(row).tolist()) if int(bit) & 1) for row in v_list]
    mask_index = {mask: i for i, mask in enumerate(masks)}
    out = np.zeros_like(np.asarray(phase_vectors, dtype=np.int64))
    for row_i, phase in enumerate(np.asarray(phase_vectors, dtype=np.int64)):
        for col_i, mask in enumerate(masks):
            acc, sub = 0, mask
            while True:
                idx = mask_index.get(sub)
                if idx is not None:
                    acc += (1 if (mask.bit_count() - sub.bit_count()) % 2 == 0 else -1) * int(phase[idx])
                if sub == 0:
                    break
                sub = (sub - 1) & mask
            out[row_i, col_i] = acc % modulus
    return out


def test_diagonal_cp_vectors_match_subset_mobius_reference() -> None:
    _require_backends()
    lz_rows = np.array([[1, 2, 4, 8], [7, 0, 3, 5]], dtype=np.int64)
    data = css_logical.DiagLOActionsData(lz_rows, np.eye(4, dtype=np.int8), 16)
    expected = _mobius_cp_reference(np.asarray(data["phase_vectors"]), np.asarray(data["v_list"]), 16)
    assert np.array_equal(np.asarray(data["cp_vectors"], dtype=np.int64), expected)


def test_diagonal_actions_keep_tmp_dir_as_the_fifth_positional_argument(monkeypatch, tmp_path) -> None:
    """`threads` is keyword-only, so a positional call keeps its meaning."""
    seen = {}
    real = css_logical._diag_actions_native_payload

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(css_logical, "_diag_actions_native_payload", spy)
    css_logical.DiagLOActionsData([[1]], [[1]], 2, False, str(tmp_path))
    assert (seen["tmp_dir"], seen["threads"]) == (str(tmp_path), 0)


@pytest.mark.parametrize("threads", [-0.5, 1.9, True, -2, "2"])
def test_css_logical_kernels_reject_inexact_thread_counts(threads) -> None:
    """A thread count is an exact integer >= -1; nothing is truncated before the kernels see it."""
    _require_backends()
    with pytest.raises(ValueError, match="threads"):
        css_logical.DiagLOActionsData([[1]], [[1]], 2, profile=True, threads=threads)
    with pytest.raises(ValueError, match="threads"):
        CommMethodData([[1, 1]], [[1, 0]], None, 1, threads=threads)


def test_css_logical_kernels_accept_every_hardware_thread() -> None:
    _require_backends()
    assert css_logical.DiagLOActionsData([[1]], [[1]], 2, threads=-1)["cp_vectors"] is not None
    assert CommMethodData([[1, 1]], [[1, 0]], None, 1, threads=-1)["K_L"] is not None


def test_diagonal_kernel_runs_under_the_requested_threads(tmp_path) -> None:
    """The diagonal-action kernel applies its thread count as the commutator kernel does, in process and as a helper."""
    _require_backends()
    if not _resolves("css_logical_diag"):
        pytest.skip("css_logical_diag binary not built")
    lz_rows = np.array([[1, 2, 4, 8]], dtype=np.int64)
    lx = np.eye(4, dtype=np.int8)
    baseline_comm = css_logical._comm_method_native_payload(lx, lx, None, 2, profile=True, threads=0)
    baseline_diag = css_logical._diag_actions_native_payload(lz_rows, lx, 16, profile=True, threads=0)
    assert baseline_comm["omp_threads"] == baseline_diag["omp_threads"]
    expected_auto = int(baseline_comm["omp_threads"])
    assert expected_auto >= 1
    comm = css_logical._comm_method_native_payload(lx, lx, None, 2, profile=True, threads=2)
    diag = css_logical._diag_actions_native_payload(lz_rows, lx, 16, profile=True, threads=2)
    assert diag["omp_threads"] == comm["omp_threads"]
    _write_int_matrix_native(str(tmp_path / "lz.imat"), lz_rows)
    css_logical._write_binary_matrix_native(str(tmp_path / "lx.bmat"), lx)
    exe = css_logical._css_logical_runtime_path("css_logical_diag")
    helper = css_logical._run_json_cmd(
        [exe, "--lz", str(tmp_path / "lz.imat"), "--lx", str(tmp_path / "lx.bmat"), "--n", "16", "--threads", "2"]
        + ["--profile", "--quiet"]
    )
    assert helper["omp_threads"] == comm["omp_threads"]
    assert helper["cp_vectors"] == diag["cp_vectors"]
    # Explicit thread caps (distinct from auto when possible) are scoped per call and do not leak.
    distinct = 1 if expected_auto > 1 else 2
    css_logical._comm_method_native_payload(lx, lx, None, 2, profile=True, threads=distinct)
    css_logical._diag_actions_native_payload(lz_rows, lx, 16, profile=True, threads=distinct)
    auto_comm = css_logical._comm_method_native_payload(lx, lx, None, 2, profile=True, threads=0)
    auto_diag = css_logical._diag_actions_native_payload(lz_rows, lx, 16, profile=True, threads=0)
    assert auto_comm["omp_threads"] == expected_auto
    assert auto_diag["omp_threads"] == expected_auto
    # Direct native bindings honor threads=-1 and reject threads < -1.
    comm_nb = css_logical._css_logical_comm_native()
    diag_nb = css_logical._css_logical_diag_native()
    if comm_nb is not None and diag_nb is not None:
        empty_sz = np.zeros((0, lx.shape[1]), dtype=np.int8)
        assert comm_nb.run_comm(lx, lx, empty_sz, 2, True, action_storage="auto", threads=-1)["status"] == "ok"
        assert diag_nb.run_diag(lz_rows, lx, 16, True, True, action_storage="auto", threads=-1)["status"] == "ok"
        with pytest.raises(ValueError, match="threads must be >= -1"):
            comm_nb.run_comm(lx, lx, empty_sz, 2, True, action_storage="auto", threads=-2)
        with pytest.raises(ValueError, match="threads must be >= -1"):
            diag_nb.run_diag(lz_rows, lx, 16, True, True, action_storage="auto", threads=-2)


@pytest.mark.medium
@pytest.mark.parametrize("case", ["n24_k8_d3", "n40_k8_d5", "n136_k8_d14"])
def test_native_comm_and_diagonal_payloads_on_qgpu_codes(case: str) -> None:
    _require_backends()
    code = repo_code(f"qgpu/{case}")
    hx = code["hx"].astype(np.int8) & 1
    hz = code["hz"].astype(np.int8) & 1
    sx, lx, sz, _ = css_code(hx, SZ=hz)
    comm = css_logical.CommMethodData(sx, lx, sz, 3, compact=True, profile=True)
    assert comm["backend_impl"] == "css_logical_comm"
    assert all(np.asarray(comm[key]).ndim == 2 for key in ("K_L", "q_list", "V", "K_M"))
    diag = css_logical.DiagLOActionsData(comm["K_L"], lx, 8, profile=True)
    assert diag["backend_impl"] == "css_logical_diag"
    assert all(np.asarray(diag[key]).ndim == 2 for key in ("phase_vectors", "cp_vectors", "v_list"))
    if css_logical._css_logical_diag_extension_available():
        assert diag["native_profile"]["binding_transport"] == "nanobind"
    if css_logical._css_logical_comm_extension_available():
        assert comm["backend_profile"]["binding_transport"] == "nanobind"
    full = css_logical.transversal_diagonal_generators(sx, lx, sz, t=3, compact=True)
    assert int(full["count"]) > 0 and full["backend_impl"] == "css_logical_comm"


def _hx_lx(code: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    return parse_binary_matrix_text(code["hx"]), parse_binary_matrix_text(code["lx"])


def test_report_and_engine_rows_must_align(monkeypatch) -> None:
    with pytest.raises(ValueError):
        css_logical.format_transversal_diagonal_report(["Z0"], [])
    monkeypatch.setattr(
        css_logical,
        "CommMethodData",
        lambda *_a, **_k: {"z_strings": ["Z1", "Z2"], "logical_actions": ["S1"], "K_L": [[1, 0], [0, 1]]},
    )
    with pytest.raises(ValueError, match="misaligned: 2 Z generators, 1 logical actions, 2 physical vectors"):
        css_logical.transversal_diagonal_generators([[1, 1]], [[1, 0]])


def test_compact_commutator_formats_without_diagonal_extension(monkeypatch) -> None:
    _require_backends()
    monkeypatch.setattr(css_logical, "_css_logical_diag_native", lambda: None)
    result = CommMethodData(
        np.zeros((0, 1), np.int8), np.eye(1, dtype=np.int8), None, 2, action_storage="compact", threads=1
    )
    assert result["logical_actions"] == ["PARITY_S[0]"]


@pytest.mark.parametrize(("lx", "modulus"), [([[2]], 4), ([[-1]], 4), ([[1]], 3)])
def test_parity_terms_binding_rejects_invalid_inputs(lx, modulus: int) -> None:
    module = css_logical._css_logical_diag_native()
    if module is None:
        pytest.skip("CSS diagonal extension not built")
    with pytest.raises(ValueError):
        module._parity_terms(np.ones((1, 1), np.int64), np.array(lx, np.int8), modulus)


SX_422 = CODE_422["hx"]


LX_422 = CODE_422["lx"]


def _logical_phase_rows(k_l: np.ndarray, lx: np.ndarray, modulus: int) -> np.ndarray:
    """Evaluate physical diagonal rows on every logical computational state."""
    z_rows = np.asarray(k_l, dtype=np.int64)
    logical_x = np.asarray(lx, dtype=np.int8) & 1
    states = np.asarray(list(itertools.product((0, 1), repeat=logical_x.shape[0])), dtype=np.int8)
    physical = (states @ logical_x) & 1
    return (z_rows @ physical.T) % int(modulus)


def _generated_phase_module(rows: np.ndarray, modulus: int) -> set[tuple[int, ...]]:
    """Enumerate a tiny fixture's generated phase-function module."""
    data = np.asarray(rows, dtype=np.int64)
    zero = np.zeros(data.shape[1], dtype=np.int64)
    out: set[tuple[int, ...]] = set()
    for coefficients in itertools.product(range(int(modulus)), repeat=data.shape[0]):
        value = zero.copy()
        for coefficient, row in zip(coefficients, data, strict=True):
            value += int(coefficient) * row
        out.add(tuple(int(x) for x in (value % int(modulus)).tolist()))
    return out


@pytest.mark.parametrize("level", [1, 2, 3])
def test_compact_quotient_generates_same_422_logical_module(monkeypatch, level: int) -> None:
    """The implicit quotient must generate exactly the dense action module."""
    dense = CommMethodData(SX_422, LX_422, SX_422, level, action_storage="dense")
    compact = CommMethodData(SX_422, LX_422, SX_422, level, action_storage="compact")

    modulus = 1 << int(level)
    dense_phases = _logical_phase_rows(dense["K_L"], LX_422, modulus)
    compact_phases = _logical_phase_rows(compact["K_L"], LX_422, modulus)
    assert _generated_phase_module(compact_phases, modulus) == _generated_phase_module(dense_phases, modulus)
    assert compact["logical_action_representation"] == "parity_phase_v1"
    # The small exact-kernel path builds the orbit internally but returns no v_list.
    assert compact["materialized_logical_orbit"] is False and compact["V"].shape[0] == 0
    if level >= 2:  # compact K_M and K_L equal the dense ones entry for entry
        assert np.array_equal(compact["K_L"], dense["K_L"])
        assert np.array_equal(compact["K_M"], dense["K_M"])


def test_parity_phase_text_matches_direct_logical_phase(monkeypatch) -> None:
    """Factorized strings and their executable lowering retain the exact phase."""
    data = CommMethodData(SX_422, LX_422, SX_422, 3, action_storage="compact")
    expected = _logical_phase_rows(data["K_L"], LX_422, 8)
    states = list(itertools.product((0, 1), repeat=LX_422.shape[0]))
    for row_i, action in enumerate(data["logical_actions"]):
        terms = css_logical._css_logical_parity_terms(action)
        observed = []
        for state in states:
            phase = 0
            for support, angle, _label in terms:
                parity = sum(int(state[q]) for q in support) & 1
                phase += int(round(float(angle) * 8.0 / (2.0 * np.pi))) * parity
            for controls, target, angle in css_logical._css_logical_phase_terms(action):
                if all(int(state[q]) for q in [*controls, target]):
                    phase += int(round(float(angle) * 8.0 / (2.0 * np.pi)))
            observed.append(phase % 8)
        assert observed == expected[row_i].tolist()
        _global_phase, ops = css_logical.cp_action_to_ops(action)
        assert ops


@pytest.mark.medium
def test_compact_km_preserves_qgpu24_dense_payload_hashes(monkeypatch) -> None:
    """The implicit pair-intersection K_M basis keeps the payload."""
    code = repo_code("qgpu/n24_k8_d3")
    hx = code["hx"].astype(np.int8) & 1
    hz = code["hz"].astype(np.int8) & 1
    sx, lx, sz, _ = css_code(hx, SZ=hz)
    data = CommMethodData(sx, lx, sz, 3, profile=True, action_storage="dense")
    expected = {
        "K_L": "c2ec413388961727499c84167bb467fe2afdf1d9bbda7095b2aaf86e77f8d84f",
        "q_list": "59d8345b2cb27ec5fab8f3e81afb03600cca9475dd3910f77283bb9a27a28a00",
        "V": "54de91a5bc35ca370230c362fa276a2f4342748717331fd99f9979ff4db0edb4",
        "K_M": "42aebc2d67d2c66d0921e63bf9a0fadb6d05698326b46c241bee862fc5046823",
    }
    for key, digest in expected.items():
        observed = hashlib.sha256(np.ascontiguousarray(data[key]).tobytes()).hexdigest()
        assert observed == digest
    assert data["backend_profile"]["km_strategy"] == "li_kernel_intersection_basis"


def test_direct_diag_k400_avoids_orbit_and_subset_table() -> None:
    """The direct diagonal API must also select the exact compact renderer."""
    k = 400
    data = DiagLOActionsData(
        np.ones((1, k), dtype=np.int64),
        np.eye(k, dtype=np.int8),
        4,
        profile=True,
    )
    assert data["logical_action_representation"] == "parity_phase_v1"
    assert data["materialized_logical_orbit"] is False
    assert np.asarray(data["v_list"]).shape == (0, k)
    assert np.asarray(data["cp_vectors"]).shape == (0, 0)
    assert len(data["parity_actions"]) == 1
    assert data["native_profile"]["orbit_count"] == 1 + k + (k * (k - 1)) // 2


@pytest.mark.parametrize("helper", [False, True], ids=["in-process", "helper"])
def test_16_10_2_cross_level_quotient_keeps_one_level3_generator(monkeypatch, helper: bool) -> None:
    """The lower levels generate all but one level-3 gate: a CCZ-bearing logical action."""
    import autkit

    if helper:
        # Under a call deadline a code above the in-process width runs the killable helpers.
        monkeypatch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", 0)
    block = autkit.find_code_gates(CODE_16_10_2_TEXT, families="diagonal", timeout_sec=120)["gates"]["diagonal"]
    assert [row["new_count"] for row in block["levels"]] == [10, 4, 1]
    assert block["gates"][-1]["logical_action"] == "CZ[6,7][8,9] CCZ[6,7,8][6,7,9][6,8,9][7,8,9]"


def test_css_logical_kernels_run_killable_under_a_deadline() -> None:
    """Under a deadline the kernels run in the killable helper at every level: their work grows with the level and logical dimension."""
    _require_backends()
    if not (_resolves("css_logical_comm") and _resolves("css_logical_diag")):
        pytest.skip("css_logical helpers not built")
    lx = np.eye(4, dtype=np.int8)
    lz_rows = np.array([[1, 2, 4, 8]], dtype=np.int64)

    def transports(level: int) -> tuple[str, str]:
        comm = css_logical._comm_method_native_payload(lx, lx, None, level)
        diag = css_logical._diag_actions_native_payload(lz_rows, lx, 1 << level)
        return str(comm["binding_transport"]), str(diag["binding_transport"])

    assert transports(5) == ("nanobind", "nanobind")  # no deadline: nothing to stop
    with deadline.call_deadline(600):
        for level in (1, 3, 5):
            assert transports(level) == ("subprocess", "subprocess")


@pytest.mark.medium
def test_a_level_5_diagonal_search_stops_at_its_deadline() -> None:
    """colour [[64,20]] at level 5 runs for seconds in process; under a 0.05 s deadline the helper is killed."""

    import autkit

    _require_backends()
    code = repo_code("hyperbolic/colour_n64_k20")

    def run(timer: float) -> float:
        result, elapsed = wall_seconds(
            lambda: autkit.find_code_gates(code, families="diagonal", levels=(5,), threads=1, timeout_sec=timer)
        )
        assert result["status"] == "timeout"
        return elapsed

    # A watchdog: the in-process kernel took 3-4 s.
    assert_ends_by_timer(lambda: run(0.05), 0.05, slack=1.95, no_work=lambda: run(NO_WORK_TIMER), label="level 5")


def _random_css_128_48() -> dict[str, np.ndarray]:
    """A [[128,48]] CSS code: 40 random X checks (seed 321) and the first 40 rows of their kernel as Z checks."""
    from autkit.quantum.css_code import gf2_kernel_basis

    hx = np.random.default_rng(321).integers(0, 2, size=(40, 128)).astype(np.int8)
    hz = np.asarray(gf2_kernel_basis(hx, width=128), dtype=np.int8)[:40]
    return {"hx": hx, "hz": hz}


class _NoInProcessKernels:
    """The native CSS-logical modules with their uninterruptible kernels refused."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        if name in ("run_comm", "run_diag"):
            raise AssertionError(f"{name} ran in process under a deadline")
        return getattr(self._module, name)


@pytest.mark.medium
def test_a_large_logical_dimension_level_3_search_stops_at_its_deadline(monkeypatch) -> None:
    """[[128,48]] at level 3 is in-process work of 0.26 s: under a 0.05 s deadline the killable helper runs and
    is stopped, and the helper and in-process kernels give the same gates."""

    import autkit

    _require_backends()
    code = _random_css_128_48()
    comm, diag = css_logical._css_logical_comm_native(), css_logical._css_logical_diag_native()
    monkeypatch.setattr(css_logical, "_css_logical_comm_native", lambda: _NoInProcessKernels(comm))
    monkeypatch.setattr(css_logical, "_css_logical_diag_native", lambda: _NoInProcessKernels(diag))

    def run(timer: float) -> float:
        result, elapsed = wall_seconds(
            lambda: autkit.find_code_gates(code, families="diagonal", levels=(3,), threads=1, timeout_sec=timer)
        )
        assert result["status"] == "timeout"
        return elapsed

    # A watchdog: the in-process run took 0.4 to 1.9 s.
    assert_ends_by_timer(lambda: run(0.05), 0.05, slack=0.95, no_work=lambda: run(NO_WORK_TIMER), label="level 3")
    bounded = autkit.find_code_gates(code, families="diagonal", levels=(2,), threads=1, timeout_sec=600)
    monkeypatch.undo()
    unbounded = autkit.find_code_gates(code, families="diagonal", levels=(2,), threads=1, timeout_sec=None)
    assert bounded["gates"]["diagonal"]["gates"] == unbounded["gates"]["diagonal"]["gates"]


def test_default_compact_direct_sum_matches_dense_identity_module(monkeypatch) -> None:
    """The compact direct-sum quotient keeps every non-Pauli identity of the dense module."""
    sx, lx, sz, _ = css_code(CODE_16_10_2_TEXT["hx"], CODE_16_10_2_TEXT["lx"])

    def direct_sum(matrix):
        return np.kron(np.eye(15, dtype=np.int8), np.asarray(matrix, dtype=np.int8))

    sx_big, lx_big, sz_big = (direct_sum(matrix) for matrix in (sx, lx, sz))
    dense = CommMethodData(sx_big, lx_big, sz_big, 2, action_storage="dense")
    compact = CommMethodData(sx_big, lx_big, sz_big, 2)
    assert compact["logical_action_representation"] == "parity_phase_v1"
    assert np.array_equal(compact["K_L"], dense["K_L"])
    assert np.array_equal(compact["K_M"], dense["K_M"])


def test_module_extension_ignores_zero_phase_row() -> None:
    rows = np.array([[0]], dtype=np.int64)
    seed = np.zeros((0, 1), dtype=np.int64)
    assert css_logical._module_extension_indices(rows, seed, 4) == []


def _unimodular_mix(rng: np.random.Generator, rows: np.ndarray, modulus: int) -> np.ndarray:
    """Rows of an invertible (mod a power of two) combination of `rows`."""
    count = int(rows.shape[0])
    upper = np.triu(rng.integers(0, modulus, (count, count)), 1) + np.diag(2 * rng.integers(0, modulus, count) + 1)
    return np.mod(upper[rng.permutation(count)] @ rows, modulus)


@pytest.mark.parametrize("modulus", [2, 4, 8, 16])
def test_howell_form_is_canonical_and_residues_decompose(modulus: int) -> None:
    """The Howell form depends only on the row module, and `B = R + V @ A` with `R = 0` for members."""
    _require_backends()
    rng = np.random.default_rng(modulus)
    for rows, cols in [(1, 1), (3, 5), (6, 4), (8, 8)]:
        for _trial in range(5):
            a = rng.integers(0, modulus, (rows, cols))
            if _trial == 1:
                a = np.mod(2 * a, modulus)
            h = css_logical._howell_form(a, modulus)
            mixed = _unimodular_mix(rng, a, modulus)
            assert np.array_equal(css_logical._howell_form(mixed, modulus), h)
            assert np.array_equal(css_logical._howell_form(h, modulus), h)
            # Entries outside [0, modulus) are their residues (negatives were skipped as pivots).
            shifted = a + modulus * rng.integers(-3, 4, a.shape)
            assert np.array_equal(css_logical._howell_form(shifted, modulus), h)
            b = rng.integers(0, modulus, (2, cols))
            residual, coefficients = css_logical._howell_residue(a, b, modulus)
            assert not np.any(np.mod(residual + coefficients @ a - b, modulus))
            assert np.array_equal(css_logical._howell_residue(mixed, b, modulus)[0], residual)
            member = np.mod(rng.integers(0, modulus, rows) @ a, modulus)
            member_residual, _ = css_logical._howell_residue(a, member, modulus)
            assert member_residual.shape == (cols,)
            assert not np.any(member_residual)
    assert css_logical._howell_form(np.zeros((0, 3), dtype=np.int64), modulus).shape == (0, 3)
    assert css_logical._howell_form(np.zeros((4, 3), dtype=np.int64), modulus).shape == (0, 3)
    prefix = css_logical._howell_form(np.zeros((4, 3), dtype=np.int64), modulus, r0=2)
    assert np.array_equal(prefix, np.zeros((2, 3), dtype=np.int64))


@pytest.mark.parametrize("value", ["materialized", "parity", "DENSE?"])
def test_invalid_action_storage_is_rejected(value: str) -> None:
    with pytest.raises(RuntimeError, match="action storage must be one of"):
        css_logical._comm_method_native_payload(SX_422, LX_422, SX_422, 2, action_storage=value)


def test_css_logical_profile_off_is_math_identical_and_omits_native_timing() -> None:
    comm_off = css_logical._comm_method_native_payload(SX_422, LX_422, SX_422, 2)
    comm_on = css_logical._comm_method_native_payload(SX_422, LX_422, SX_422, 2, profile=True)
    for key in ("k_l", "q_list", "k_m", "v_list"):
        assert np.array_equal(np.asarray(comm_off[key]), np.asarray(comm_on[key]))
    for key in ("km_strategy", "logical_action_representation", "materialized_logical_orbit"):
        assert comm_off[key] == comm_on[key]
    comm_timing = ("km_sec", "comm_z_sec", "diag_action_sec", "reduce_sec", "total_sec")
    assert all(key not in comm_off for key in comm_timing)
    assert all(math.isfinite(float(comm_on[key])) and float(comm_on[key]) >= 0.0 for key in comm_timing)

    lz = np.asarray([[1, 0, 1, 0]], dtype=np.int64)
    diag_off = css_logical._diag_actions_native_payload(lz, LX_422, 4)
    diag_on = css_logical._diag_actions_native_payload(lz, LX_422, 4, profile=True)
    for key in ("v_list", "phase_vectors", "cp_vectors"):
        assert np.array_equal(np.asarray(diag_off[key]), np.asarray(diag_on[key]))
    for key in ("logical_action_representation", "materialized_logical_orbit", "orbit_count"):
        assert diag_off[key] == diag_on[key]
    diag_timing = ("orbit_sec", "phase_sec", "cp_sec", "total_sec")
    assert all(key not in diag_off for key in diag_timing)
    assert all(math.isfinite(float(diag_on[key])) and float(diag_on[key]) >= 0.0 for key in diag_timing)


@pytest.mark.parametrize("levels", [(0,), (1, -2), (1.5,), (True,)])
def test_gate_levels_must_be_positive_integers(levels) -> None:
    import autkit

    with pytest.raises(ValueError, match="levels must be positive integers"):
        autkit.find_code_gates(CODE_422_TEXT, families="diagonal", levels=levels)


@pytest.mark.parametrize("helper", [False, True], ids=["in-process", "helper"])
def test_diagonal_search_keeps_physical_width_without_checks(monkeypatch, helper: bool) -> None:
    """A code with no checks keeps its qubit, and a stabilizer state keeps its Z check width."""
    import autkit

    if helper:
        # The default call deadline then routes every CSS-logical kernel through its helper.
        monkeypatch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", -1)
    empty = np.zeros((0, 1), dtype=np.int8)
    free = autkit.find_code_gates((empty, empty), families=("diagonal",), levels=(1, 2, 3))
    diagonal = free["gates"]["diagonal"]
    assert diagonal["status"] == "ok"
    assert [level["logical_actions"] for level in diagonal["levels"]] == [["Z[0]"], ["S[0]"], ["T[0]"]]

    state = autkit.find_code_gates((empty, np.ones((1, 1), dtype=np.int8)), families=("diagonal",), levels=(1, 2, 3))
    assert state["gates"]["diagonal"]["status"] == "ok"
    assert state["gates"]["diagonal"]["count"] == 0


def test_level_62_diagonal_actions_format_without_overflow() -> None:
    """The doubled level-62 modulus 2^63 is formatted with Python integers."""
    import autkit

    result = autkit.find_code_gates(([[1, 1, 1, 1]], [[1, 1, 1, 1]]), families=("diagonal",), levels=(62,))
    assert result["gates"]["diagonal"]["status"] == "ok"
    assert result["gates"]["diagonal"]["levels"][0]["logical_actions"] == ["Z[0]", "Z[1]", "CZ[0,1]"]
    modulus = 1 << 62
    assert css_logical._cp2str([2], [[1]], modulus) == f" RZ_PI_{1 << 61}[0]"
    assert css_logical._z2str([1, 1 << 61], modulus) == f" Z[1] RZ_PI_{1 << 61}[0]"


def _reference_parity_phase_strings(z_rows: np.ndarray, lx: np.ndarray, modulus: int) -> list[str]:
    """Exact Python-integer oracle for `_parity_phase_strings`."""
    supports = [tuple(int(q) for q in np.flatnonzero(lx[:, j])) for j in range(lx.shape[1])]
    actions = []
    for z_row in z_rows.tolist():
        values = [int(v) % modulus for v in z_row]
        if all(v in (0, modulus // 2) for v in values):
            logical = [sum(values[j] for j in range(len(values)) if lx[q, j]) % modulus for q in range(lx.shape[0])]
            grouped: dict[str, list[str]] = {}
            for q, c in enumerate(logical):
                if c:
                    grouped.setdefault(css_logical._phase_coefficient_label(c, modulus), []).append(f"[{q}]")
            actions.append(" ".join(label + "".join(qs) for label, qs in grouped.items()) or "I")
            continue
        combined: dict[tuple[int, ...], int] = {}
        for value, support in zip(values, supports):
            if value and support:
                combined[support] = (combined.get(support, 0) + value) % modulus
        terms: dict[str, list[str]] = {}
        for support, c in sorted(combined.items(), key=lambda item: (len(item[0]), item[0])):
            if c:
                text = "[" + ",".join(map(str, support)) + "]"
                terms.setdefault(css_logical._phase_coefficient_label(c, modulus), []).append(text)
        actions.append(" ".join(f"PARITY_{label}{''.join(ts)}" for label, ts in terms.items()) or "I")
    return actions


@pytest.mark.parametrize("level", [1, 2, 3, 5, 62])
def test_parity_phase_strings_match_the_python_integer_oracle(level: int) -> None:
    if not css_logical._css_logical_diag_extension_available():
        pytest.skip("css_logical diagonal extension not built")
    modulus = 1 << level
    rng = np.random.default_rng(level)
    for k, n in ((1, 3), (3, 9), (70, 40), (5, 130)):
        lx = (rng.random((k, n)) < 0.3).astype(np.int8)
        lx[:, : n // 4] = lx[:, :1]  # repeated column supports combine
        general = rng.integers(-(1 << 62), 1 << 62, (3, n), dtype=np.int64)
        pauli = (modulus // 2) * rng.integers(-3, 4, (3, n), dtype=np.int64)
        cancelling = np.zeros((1, n), dtype=np.int64)
        cancelling[0, :2] = [1, modulus - 1]
        lx[:, 1] = lx[:, 0]
        rows = np.vstack([general, pauli, cancelling, np.zeros((1, n), dtype=np.int64)])
        assert css_logical._parity_phase_strings(rows, lx, modulus) == _reference_parity_phase_strings(
            rows, lx, modulus
        )


def test_the_native_helpers_write_their_inputs_under_tmp_dir(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The commutator helper runs put their input files under the caller's `tmp_dir`."""
    import tempfile

    if not binding_runtime.has_executable(binding_runtime.resolve_cmd_path("css_logical_comm")):
        pytest.skip("css_logical helpers not built")
    roots: list[object] = []
    real = tempfile.TemporaryDirectory

    def recording(*args, **kwargs):
        roots.append(kwargs.get("dir"))
        return real(*args, **kwargs)

    monkeypatch.setattr(css_logical, "_css_logical_comm_extension_available", lambda: False)
    monkeypatch.setattr(css_logical.tempfile, "TemporaryDirectory", recording)
    result = autkit.find_code_gates(CODE_422, families="diagonal", levels=(2,), tmp_dir=str(tmp_path), threads=1)
    assert result["status"] == "ok"
    assert roots and all(root == str(tmp_path) for root in roots)


def test_diagonal_gates_with_empty_hz_do_not_emit_false_phase_generators() -> None:
    import autkit

    code = {"hx": np.array([[1, 1]], dtype=np.int8), "hz": np.zeros((0, 2), dtype=np.int8)}
    result = autkit.find_code_gates(code, families="diagonal", levels=(1, 2), strict=True, threads=1)
    diagonal = result["gates"]["diagonal"]
    assert diagonal["status"] == "ok"
    vectors = [row["physical_vector"] for row in diagonal["gates"]]
    assert [1, 0] not in vectors and [0, 1] not in vectors


def test_rz_pi_high_level_formatting_and_lowering_preserve_multipliers_and_small_angles() -> None:
    assert css_logical._format_phase_symbol(256, 3) == "RZ_PI_128^3"
    tuples = css_logical.diagonal_action_to_gate_tuples("RZ_PI_128^3[0] CRZ_PI_128^5[0,1]")
    assert tuples == [("RZ_PI_128^3", 0), ("CRZ_PI_128^5", 0, 1)]
    _phase, ops = css_logical.cp_action_to_ops("RZ_PI_128^3[0]", n_qubits=1)
    assert len(ops) == 1 and ops[0][0] == "u1" and np.isclose(float(ops[0][1]), 3.0 * np.pi / 128.0)
    phys_ops = css_logical.physical_z_generator_ops("RZ_PI_128^3[0]", 1)
    assert len(phys_ops) == 1 and phys_ops[0][0] == "u1" and np.isclose(float(phys_ops[0][1]), 3.0 * np.pi / 128.0)
    _small_phase, small_ops = css_logical.cp_action_to_ops("RZ_PI_68719476736[0]", n_qubits=1)
    assert len(small_ops) == 1 and small_ops[0][0] == "u1" and float(small_ops[0][1]) > 0.0


@pytest.mark.parametrize("helper", [False, True], ids=["in-process", "helper"])
def test_the_zero_qubit_commutator_runs_on_both_transports(monkeypatch, helper: bool) -> None:
    """One empty X check and no logicals on zero qubits: the helper's reader refused the (1, 0) check matrix."""
    _require_backends()
    # Under a call deadline every CSS-logical kernel runs through its helper; without one, in process.
    monkeypatch.setattr(deadline, "IN_PROCESS_EXACT_MAX_DEGREE", -1)
    sx, lx = np.zeros((1, 0), dtype=np.int8), np.zeros((0, 0), dtype=np.int8)
    with deadline.own_deadline(60 if helper else None):
        result = CommMethodData(sx, lx, None, 1)
    assert result["backend_impl"] == "css_logical_comm"
    assert result["z_strings"] == [] and result["logical_actions"] == []
    assert result["K_L"].shape == (0, 0) and result["V"].shape == (0, 0)
