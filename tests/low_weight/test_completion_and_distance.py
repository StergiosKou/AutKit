"""Shared-GF(2) completion finalizer, exact distances, and known minimum distances."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from _code_fixtures import configuration_values as _configuration_values
from _code_fixtures import hamming_generator
from _code_fixtures import permutation_group_elements as closure

import autkit.advanced as advanced
from autkit import find_low_weight_codewords
from autkit._linalg.gf2_rref import gf2_rank, gf2_rref_basis, packed_rank_scan
from autkit._linalg.packing import PackedRows
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import completion, generation_pipeline, native_stage, search_pipeline
from autkit.automorphism.binary_code_helpers import enumerate_binary_codewords
from autkit.automorphism.completion import InvariantFinalizer
from autkit.automorphism.preparation import prepare_code
from autkit.automorphism.result import RawLowWeightResult
from autkit.low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK, LOW_WEIGHT_METHOD_CHOICES
from autkit.quantum import all_pairs_embedding as embedding
from autkit.quantum.codeword_store import save_low_weight_codewords
from autkit.quantum.distance import code_distance
from autkit.runtime.runtime_paths import scratch_dir

I8 = np.int8


def _plan(matrix: np.ndarray, *, tb: int = 1, **options):
    values = _configuration_values(
        search_pipeline._find_automorphisms_impl,
        matrix,
        backend="none",
        tb=tb,
        tmp_dir=options.pop("tmp_dir", scratch_dir(None)),
        **options,
    )
    return search_pipeline._find_automorphisms_configuration_stage(values)


def _raw(plan, rows: np.ndarray, *, payload: dict[str, object] | None = None, auxiliary=None):
    return RawLowWeightResult(
        payload=dict(payload or {"status": "ok"}),
        rows=rows,
        auxiliary_rows=auxiliary,
        transport="adversarial-test",
    )


# --- shared-GF(2) invariant finalizer ---


_E2 = [[1, 0], [0, 1]]
_CLAIM = {"completion_exact": True, "desauto_invariant_metric": "hamming"}


@pytest.mark.parametrize(
    ("matrix", "rows", "auxiliary", "payload", "message"),
    [
        ([[1, 0]], [1, 0], None, None, "non-matrix"),
        ([[1, 0]], [[1, 0, 0]], None, None, "columns"),
        ([[1, 0]], np.asarray([[0.5, 0.0]]), None, None, "non-binary"),
        ([[1, 0]], [[0, 1]], None, None, "outside"),
        (_E2, _E2, [[1, 0]], None, "disjoint"),
        (_E2, _E2, [[0, 0]], None, "zero rows"),
        (_E2, _E2, None, {"completion_exact": True}, "metric and scope"),
    ],
    ids=["non-matrix", "columns", "non-binary", "outside", "aux-overlap", "aux-zero", "claim-unscoped"],
)
def test_finalizer_independently_rejects_malformed_rows_and_claims(matrix, rows, auxiliary, payload, message) -> None:
    plan = _plan(np.asarray(matrix, dtype=I8))
    rows = np.asarray(rows) if isinstance(rows, np.ndarray) and rows.dtype.kind == "f" else np.asarray(rows, dtype=I8)
    aux = None if auxiliary is None else np.asarray(auxiliary, dtype=I8)
    with pytest.raises(ValueError, match=message):
        InvariantFinalizer().verify(plan, _raw(plan, rows, payload=payload, auxiliary=aux))


@pytest.mark.parametrize(
    "malformed",
    (
        np.asarray([[256, 0, 0]], dtype=np.uint16),
        np.asarray([[-1, 0, 0]], dtype=np.int64),
        np.asarray([[0.5, 0.0, 0.0]], dtype=np.float64),
    ),
)
def test_append_merge_rejects_nonbinary_rows_before_narrowing(tmp_path, malformed: np.ndarray) -> None:
    destination = tmp_path / "existing.cw.npz"
    save_low_weight_codewords(destination, np.asarray([[1, 0, 0]], dtype=I8), storage="packed")
    original = destination.read_bytes()
    plan = _plan(np.eye(3, dtype=I8), store_out=destination, store_append=True, tmp_dir=str(tmp_path))
    with pytest.raises(ValueError, match="generated append rows returned non-binary rows"):
        generation_pipeline._merge_generation_store_append(plan, _raw(plan, malformed), destination)
    assert destination.read_bytes() == original


def test_finalizer_recounts_metrics_deduplicates_stably_and_recomputes_span() -> None:
    plan = _plan(np.asarray([[1, 0, 0], [0, 1, 0]], dtype=I8))
    rows = np.asarray([[1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=I8)
    auxiliary = np.asarray([[0, 0, 1], [0, 0, 1]], dtype=I8)
    verified = InvariantFinalizer().verify(plan, _raw(plan, rows, auxiliary=auxiliary))
    assert verified.rows.dense().tolist() == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]
    assert verified.auxiliary_rows.tolist() == [[0, 0, 1]]
    assert verified.duplicate_rows_removed == 1
    assert verified.zero_rows == 1
    assert dict(verified.hamming_weight_counts) == {"0": 1, "1": 2}
    assert verified.invariant_rows_span_input_rank is True


@pytest.mark.parametrize(
    ("rows", "scope", "complete"),
    [
        ([[1, 0], [1, 1]], "completed_hamming_weight_classes", False),
        ([[1, 0], [0, 1]], "completed-retained-weight-classes", True),
    ],
    ids=["raw-claim-cannot-upgrade-incomplete-class", "complete-class-certified"],
)
def test_finalizer_certifies_class_completeness_independently_of_the_raw_claim(rows, scope, complete) -> None:
    plan = _plan(np.eye(2, dtype=I8))
    payload = {**_CLAIM, "desauto_invariant_rows_complete": True, "desauto_invariant_rows_scope": scope}
    verified = InvariantFinalizer().verify(plan, _raw(plan, np.asarray(rows, dtype=I8), payload=payload))
    assert verified.invariant_rows_span_input_rank is True
    assert verified.invariant_rows_complete is complete
    assert verified.payload["desauto_invariant_rows_complete"] is complete
    if complete:
        assert verified.invariant_scope == "completed_hamming_weight_classes"
        assert verified.payload["desauto_invariant_completeness_verified"] is True
    else:
        assert "source code histogram" in str(verified.reason_not_complete)


def test_finalizer_rechecks_tripled_representation_even_for_a_corrupted_prepared_plan() -> None:
    plan = _plan(np.asarray([[1, 0, 1]], dtype=I8), tb=3)
    malformed = np.asarray([[1, 0, 0]], dtype=I8)
    corrupted = replace(
        plan, prepared_code=replace(plan.prepared_code, matrix=malformed, basis=malformed, rank=1, pivots=(0,))
    )
    with pytest.raises(ValueError, match="third|Hamming"):
        InvariantFinalizer().verify(corrupted, _raw(corrupted, malformed))


def test_span_rank_scan_matches_rank_and_stops_at_target() -> None:
    rng = np.random.default_rng(23)
    for shape in ((4096, 16), (4096, 64), (300, 256), (9000, 40)):
        dense = (rng.random(shape) < 0.2).astype(I8)
        full = int(gf2_rank(dense))
        rows = PackedRows.from_dense(dense)
        assert packed_rank_scan(rows, chunk_rows=97).rank == full
        assert packed_rank_scan(rows, target_rank=full).rank == full
        # The scan stops at the first chunk that reaches the target.
        assert max(1, full - 3) <= packed_rank_scan(rows, target_rank=max(1, full - 3), chunk_rows=50).rank <= full
    assert packed_rank_scan(PackedRows.empty(5), target_rank=3).rank == 0


def _wide_basis(cols: int = 8193) -> np.ndarray:
    basis = np.zeros((3, cols), dtype=I8)
    basis[0, [0, 17, 8192]] = basis[1, [1, 31]] = basis[2, [2, 4096]] = 1
    return basis


def test_sparse_membership_spans_column_chunks() -> None:
    basis = _wide_basis()
    words = tuple(int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little") for row in basis)
    rows = np.vstack([basis, basis[0] ^ basis[1], np.eye(1, basis.shape[1], 5000, dtype=I8)])
    space = completion.PackedIntRowSpace(basis.shape[1], pivots=(0, 1, 2), basis_words=words)
    assert space.contains_many(rows).tolist() == [True, True, True, True, False]


def test_sparse_finalizer_checks_membership_against_the_sparse_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    sparse = pytest.importorskip("scipy.sparse")
    basis = _wide_basis()
    plan = replace(_plan(basis), prepared_code=prepare_code(sparse.csr_matrix(basis), tb=1))
    assert plan.prepared_code.basis is None

    def forbidden(*_args, **_kwargs):
        raise AssertionError("sparse input finalization used a dense source basis")

    monkeypatch.setattr(completion, "gf2_packed_rowspace_membership_mask", forbidden)
    rows = np.vstack([basis, basis[0] ^ basis[1]])
    verified = InvariantFinalizer().verify(plan, _raw(plan, rows, auxiliary=np.eye(1, basis.shape[1], 5000, dtype=I8)))
    assert verified.rowspace_rows_checked == 4
    assert verified.auxiliary_rows.shape == (1, basis.shape[1])


def test_row_free_truncated_search_never_enters_storage_or_exact_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(np.eye(2, dtype=I8))
    payload = {
        "status": "ok",
        "low_weight_stop_reason": "timeout",
        "low_weight_timeout_status": "search-cutoff",
        "result_truncated": True,
        "completion_exact": False,
    }
    invariants = InvariantFinalizer().verify(plan, _raw(plan, np.zeros((0, 2), dtype=I8), payload=payload))

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("row-free result entered storage or exact backend")

    monkeypatch.setattr(search_pipeline, "_persist_verified_invariant_set", forbidden)
    monkeypatch.setattr(native_stage, "_run_native_stage", forbidden)
    payload, _invariants = search_pipeline._run_verified_exact_backend(plan, invariants)
    assert payload["order"] is None
    assert payload["exact_backend"] is False


@pytest.mark.parametrize("fail", [False, True], ids=["success", "tail-failure"])
@pytest.mark.parametrize("operation", ["find", "generate"])
@pytest.mark.parametrize("existing", [False, True])
def test_deferred_output_is_published_once_or_rolled_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path, operation: str, existing: bool, fail: bool
) -> None:
    matrix = np.asarray([[1, 0, 1]], dtype=I8)
    destination = tmp_path / f"{operation}-{existing}-{fail}.cw.npz"
    original = b"existing-output"
    if existing:
        destination.write_bytes(original)

    def fake_low_weight(plan):
        return RawLowWeightResult(
            payload={"status": "ok", "completion_exact": False, "low_weight_timeout_sec": 1.0},
            rows=np.asarray(plan.prepared_code.matrix, dtype=I8).copy(),
            transport="deferred",
        )

    monkeypatch.setattr(generation_pipeline, "_run_low_weight_plan", fake_low_weight)
    if fail:

        def fail_tail(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError(f"forced {operation} tail failure")

        # Each stage fails after its store was staged and registered.
        if operation == "find":
            monkeypatch.setattr(search_pipeline, "_attach_low_weight_budget", fail_tail)
        else:
            monkeypatch.setattr(generation_pipeline, "_stamp_completion_policy", fail_tail)
    common = dict(
        low_weight_method="random-ge",
        store_out=destination,
        low_weight_timeout_sec=1.0,
        max_exhaustive_rows=0,
        tmp_dir=str(tmp_path),
        engine_options={"store_format": "packed"},
    )

    def invoke():
        if operation == "find":
            return af.find_automorphisms(matrix, backend="none", low_weight_representation="symplectic", tb=3, **common)
        payload, rows = af.find_low_weight_codewords(matrix, **common)
        assert rows.shape == (1, 3)
        return payload

    if fail:
        with pytest.raises(RuntimeError, match=f"forced {operation} tail failure"):
            invoke()
        assert destination.is_file() is existing
        if existing:
            assert destination.read_bytes() == original
    else:
        payload = invoke()
        assert payload["status"] == "ok"
        with np.load(destination, allow_pickle=False) as archive:
            assert "metadata_json" in archive.files
    assert list(tmp_path.glob(".*.pending-*")) == []


# --- exact distance: streaming parity and bounded resources ---


def _dense_code_distance(matrix: np.ndarray) -> int:
    words = enumerate_binary_codewords(gf2_rref_basis(matrix)[0])
    weights = np.sum(words, axis=1, dtype=np.int64)
    positive = weights[weights > 0]
    return int(positive.min()) if positive.size else 0


def _dense_logical_distance(logicals: np.ndarray, stabilizers: np.ndarray) -> int:
    stab_basis = gf2_rref_basis(stabilizers)[0]
    combined = gf2_rref_basis(np.vstack([stab_basis, logicals]))[0]
    stab_keys = {row.tobytes() for row in enumerate_binary_codewords(stab_basis)}
    weights = [int(np.count_nonzero(r)) for r in enumerate_binary_codewords(combined) if r.tobytes() not in stab_keys]
    return min(weights) if weights else 0


def test_distance_paths_return_known_distances() -> None:
    generator = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=I8)
    assert code_distance(generator) == 2
    assert code_distance(np.asarray([[1, 1, 1]], dtype=I8), generator[:1]) == 1
    assert code_distance([[1, 1, 0]], np.zeros((0, 3), dtype=I8)) == 2


def test_streaming_code_distance_matches_dense_reference_exhaustively_small() -> None:
    rng = np.random.default_rng(20260801)
    for rows in range(6):
        for cols in range(8):
            for _ in range(8):
                matrix = rng.integers(0, 2, size=(rows, cols), dtype=I8)
                assert code_distance(matrix, max_rank=8) == _dense_code_distance(matrix)


def test_streaming_logical_distance_matches_dense_reference_random_small() -> None:
    rng = np.random.default_rng(20260802)
    for cols in range(1, 8):
        for _ in range(30):
            stabilizers = rng.integers(0, 2, size=(int(rng.integers(0, 4)), cols), dtype=I8)
            logicals = rng.integers(0, 2, size=(int(rng.integers(0, 4)), cols), dtype=I8)
            assert code_distance(logicals, stabilizers, max_rank=8) == _dense_logical_distance(logicals, stabilizers)


def test_distance_rejects_rank_and_memory_overruns() -> None:
    with pytest.raises(ValueError, match="rank"):
        advanced.code_distance(np.eye(4, dtype=I8), max_rank=3)
    with pytest.raises(ValueError, match="rank"):
        code_distance(np.eye(4, dtype=I8)[2:], np.eye(4, dtype=I8)[:2], max_rank=3)
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError, match="memory"):
        code_distance(rng.integers(0, 2, size=(24, 65536), dtype=I8), memory_budget_mb=1)


@pytest.mark.parametrize("bad_rank", [1.0, np.float64(1.0), True])
def test_distance_max_rank_rejects_noninteger_values(bad_rank: object) -> None:
    with pytest.raises(ValueError, match="max_rank"):
        code_distance(np.eye(2, dtype=I8), max_rank=bad_rank)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_matrix",
    [np.asarray([[0.1, 1.9]]), np.asarray([[2, 0]]), np.asarray([[np.nan, 0.0]]), np.asarray([["0", "1"]])],
)
def test_distance_apis_reject_nonbinary_values(bad_matrix: np.ndarray) -> None:
    with pytest.raises(ValueError, match="binary 0/1"):
        code_distance(bad_matrix)
    with pytest.raises(ValueError, match="binary 0/1"):
        code_distance(bad_matrix, np.zeros((0, 2), dtype=I8))
    with pytest.raises(ValueError, match="binary 0/1"):
        code_distance(np.eye(2, dtype=I8), bad_matrix)


# --- known minimum distances (codetables references) ---


def _reed_muller_first_order(m: int) -> np.ndarray:
    """RM(1, m) = [2^m, m + 1, 2^(m-1)]: all-ones row plus the coordinate functions."""
    points = np.arange(1 << m)
    return np.vstack([np.ones(1 << m, dtype=I8), *[((points >> i) & 1).astype(I8) for i in range(m)]])


KNOWN_CODES = [
    ("rep-9", 9, 1, 9, np.ones((1, 9), dtype=I8)),
    ("parity-24", 24, 23, 2, np.hstack([np.eye(23, dtype=I8), np.ones((23, 1), dtype=I8)])),
    ("hamming-15-11-3", 15, 11, 3, hamming_generator(4)),
    ("rm1-4-16-5-8", 16, 5, 8, _reed_muller_first_order(4)),
]


@pytest.mark.parametrize("method", LOW_WEIGHT_METHOD_CHOICES)
@pytest.mark.parametrize("name,n,k,d,generator", KNOWN_CODES, ids=[c[0] for c in KNOWN_CODES])
def test_low_weight_method_recovers_known_minimum_distance(method, name, n, k, d, generator) -> None:
    assert generator.shape == (k, n)
    # bz and count certify their classes and take no sampling budget.
    budgets = {} if method in ("bz", "count") else {"trials": 800, "max_vectors": 0}
    payload, vectors = find_low_weight_codewords(
        generator, low_weight_method=method, threads=1, low_weight_class_count=1, **budgets
    )
    assert payload["status"] == "ok", payload
    weights = np.sum(vectors, axis=1, dtype=np.int64)
    assert vectors.shape[1] == n
    assert int(weights[weights > 0].min()) == d, f"{method} on {name}: min_weight={payload.get('min_weight')}"


# --- all-pairs embedded codeword search ---


@pytest.fixture
def exact_intersections(monkeypatch):
    """Record every group intersection and check it against an independent closure."""
    calls = []
    native = embedding.intersect_groups

    def intersect(left, right, degree, **kwargs):
        result = native(left, right, degree, **kwargs)
        common = closure(np.asarray(left).tolist(), degree) & closure(np.asarray(right).tolist(), degree)
        assert int(result["order"]) == len(common)
        calls.append((left, right))
        return result

    monkeypatch.setattr(embedding, "intersect_groups", intersect)
    return calls


# Rank one above the exhaustive limit, so the lanes search instead of enumerating.
_WIDE = EXHAUSTIVE_MAX_RANK + 4


@pytest.fixture
def wide_invariant(monkeypatch):
    invariant = np.eye(_WIDE, dtype=I8)[: EXHAUSTIVE_MAX_RANK + 1]
    monkeypatch.setattr(embedding, "all_pairs_css_invariants", lambda *args: (invariant, invariant))
    return invariant


@pytest.mark.parametrize("method,classes", [("random-ge", 0), ("random-ge", 1), ("stern", 0), ("stern", 1)])
def test_codeword_search_unions_both_lanes_as_a_lower_bound(
    monkeypatch, tmp_path, exact_intersections, wide_invariant, method, classes, clock
):
    producer_calls, solver_calls = [], []
    x, z = np.arange(_WIDE), np.arange(_WIDE)
    x[[0, 1]], z[[2, 3]] = x[[1, 0]], z[[3, 2]]

    def generate(rows, **kwargs):
        producer_calls.append(kwargs)
        return {"status": "ok", "low_weight_method": method}, rows.copy()

    def solve(rows, **kwargs):
        solver_calls.append(kwargs)
        generator = x if len(solver_calls) == 1 else z
        return dict(status="ok", order="2", generators=[generator.tolist()], complete_code_automorphism_result=True)

    monkeypatch.setattr(embedding, "_generate_low_weight_codewords_impl", generate)
    monkeypatch.setattr(embedding, "_find_automorphisms_impl", solve)
    controls = dict(seed=19, trials=37, low_weight_method=method, low_weight_class_count=classes)
    result = embedding.find_all_pairs_embedded_automorphisms(
        wide_invariant, wide_invariant, tmp_dir=str(tmp_path), search_codewords=True, timeout_sec=3, **controls
    )
    assert len(producer_calls) == len(solver_calls) == 2
    for call in producer_calls:
        assert "timeout_sec" not in call
        assert all({**call, **call.get("engine_options", {})}[key] == value for key, value in controls.items())
    for call in solver_calls:
        assert np.array_equal(call["vectors"], wide_invariant)
        assert (call["low_weight_method"], call["low_weight_class_count"], call["timeout_sec"]) == ("external", 0, 3)
    assert result["method"] == "all_pairs_xz_codeword_union"
    assert result["order"] == "4"
    assert closure(result["generators"], _WIDE) == closure([x, z], _WIDE)
    assert result["lower_bound_only"] is True
    assert result["intersection"]["complete_group"] is False


def test_common_products_survive_when_neither_lane_has_a_valid_generator(monkeypatch, tmp_path, exact_intersections):
    sx = np.asarray([[1, 1, 1, 0, 0]], I8)
    sz = np.asarray([[1, 1, 0, 1, 1]], I8)

    def cycle(*points):
        p = list(range(6))
        for a, b in zip(points, points[1:] + points[:1]):
            p[a] = b
        return p

    x = [cycle(1, 2, 3), cycle(1, 3), cycle(0, 4, 5), cycle(0, 4)]
    z = [cycle(1, 2, 4, 5), cycle(2, 4), cycle(0, 3)]
    x_invariant, _z_invariant = embedding.all_pairs_css_invariants(sx, sz)
    monkeypatch.setattr(
        embedding,
        "_find_automorphisms_impl",
        lambda rows, **kw: dict(status="ok", generators=x if np.array_equal(rows, x_invariant) else z),
    )
    monkeypatch.setattr(
        embedding, "_generate_low_weight_codewords_impl", lambda rows, **kw: ({"status": "ok"}, rows.copy())
    )
    result = embedding.find_all_pairs_embedded_automorphisms(
        sx, sz, tmp_dir=str(tmp_path), max_exhaustive_rows=1, search_codewords=True, low_weight_timeout_sec=0.1
    )
    assert result["x_code"]["validated_generator_count"] == result["z_code"]["validated_generator_count"] == 0
    assert result["order"] == "4"
    assert closure(result["generators"], 6) == closure([cycle(1, 2), cycle(4, 5)], 6)
    assert result["lower_bound_only"] is True


def test_default_keeps_presentation_search_without_codeword_generation(
    monkeypatch, tmp_path, exact_intersections, wide_invariant
):
    calls = []

    def feed(rows, **kwargs):
        calls.append(kwargs)
        assert np.array_equal(kwargs["vectors"], rows)
        assert kwargs["low_weight_method"] == "external"
        return dict(status="ok", order="1", generators=[])

    monkeypatch.setattr(embedding, "_find_automorphisms_impl", feed)
    monkeypatch.setattr(
        embedding, "_generate_low_weight_codewords_impl", lambda *a, **kw: pytest.fail("default generated codewords")
    )
    result = embedding.find_all_pairs_embedded_automorphisms(
        wide_invariant, wide_invariant, tmp_dir=str(tmp_path), low_weight_timeout_sec=0.5
    )
    assert len(calls) == 2
    assert result["method"] == "all_pairs_xz_presentation_union"
    assert "low_weight_timeout_sec" in result["search_configuration"]["ignored_low_weight_settings"]


def test_codeword_lane_cannot_supply_invalid_own_code_actions(monkeypatch, tmp_path, wide_invariant):
    bad = np.arange(_WIDE)
    bad[[0, -1]] = bad[[-1, 0]]
    monkeypatch.setattr(embedding, "_find_automorphisms_impl", lambda *a, **k: dict(generators=[bad.tolist()]))
    monkeypatch.setattr(
        embedding, "_generate_low_weight_codewords_impl", lambda rows, **kw: ({"status": "ok"}, rows.copy())
    )
    with pytest.raises(RuntimeError, match="outside its compact row space"):
        embedding.find_all_pairs_embedded_automorphisms(
            wide_invariant, wide_invariant, tmp_dir=str(tmp_path), search_codewords=True
        )


@pytest.mark.parametrize("status,reason", [("timeout", "timeout"), ("ok", "vector-cap")])
def test_retained_partial_rows_reach_solver_without_a_complete_claim(
    monkeypatch, tmp_path, exact_intersections, wide_invariant, status, reason
):
    retained = wide_invariant[:2].copy()
    swap = np.arange(_WIDE)
    swap[[0, 1]] = swap[[1, 0]]
    producer = dict(status=status, low_weight_method="stern", low_weight_stop_reason=reason, low_weight_output_rows=2)

    def solve(rows, **kwargs):
        assert kwargs["vectors"] is retained
        return dict(status="ok", order="2", generators=[swap.tolist()], complete_code_automorphism_result=False)

    monkeypatch.setattr(embedding, "_generate_low_weight_codewords_impl", lambda *a, **kw: (dict(producer), retained))
    monkeypatch.setattr(embedding, "_find_automorphisms_impl", solve)
    result = embedding.find_all_pairs_embedded_automorphisms(
        wide_invariant, wide_invariant, tmp_dir=str(tmp_path), search_codewords=True, low_weight_method="stern"
    )
    assert result["order"] == "2"
    assert all(result[lane]["codeword_producer"] == producer for lane in ("x_code", "z_code"))
    assert result["lower_bound_only"] is True
    assert result["intersection"]["complete_group"] is False


def test_expired_finalization_does_not_resurrect_cleared_rows(
    monkeypatch, tmp_path, exact_intersections, wide_invariant
):
    producer = dict(status="timeout", low_weight_stop_reason="timeout", low_weight_output_rows=0)
    monkeypatch.setattr(
        embedding,
        "_generate_low_weight_codewords_impl",
        lambda *a, **kw: (dict(producer), np.zeros((0, _WIDE), dtype=I8)),
    )
    monkeypatch.setattr(
        embedding, "_find_automorphisms_impl", lambda *a, **kw: pytest.fail("empty feed reached solver")
    )
    result = embedding.find_all_pairs_embedded_automorphisms(
        wide_invariant, wide_invariant, tmp_dir=str(tmp_path), search_codewords=True, low_weight_timeout_sec=0.25
    )
    assert (result["order"], result["generator_count"], result["lower_bound_only"]) == ("1", 0, True)
    assert all(result[lane]["low_weight_feed"]["low_weight_output_rows"] == 0 for lane in ("x_code", "z_code"))
