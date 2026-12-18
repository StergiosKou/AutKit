"""Embedded-code automorphisms: API, all-pairs, diagonal, general (no hardwiring) and budgets."""

from __future__ import annotations

import hashlib
import itertools
import os
import pathlib
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import (
    CODE_422,
    CODE_422_TEXT,
    REPO_CODES,
    STEANE_LX,
    _qgpu,
    permutation_group_elements,
    repo_code,
    rotated_surface,
    steane,
)
from _code_fixtures import _five_qubit_code as _five_qubit_stabilizer
from _test_paths import ROOT as _TEST_ROOT

from autkit._code_spec import _resolve_code_input, _with_logical_basis
from autkit._linalg.gf2_rref import gf2_rref_key
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import native_runtime
from autkit.automorphism.binary_code_helpers import exact_enumeration_memory_budget_bytes
from autkit.quantum import all_pairs_embedding as all_pairs_mod
from autkit.quantum import embedded_automorphisms as embedded_aut
from autkit.quantum import embedded_codes as ec
from autkit.quantum.all_pairs_embedding import (
    AllPairsEmbedding,
    all_pairs_css_invariants,
    find_all_pairs_embedded_automorphisms,
)
from autkit.quantum.css_code import css_code, resolve_css_code_inputs
from autkit.quantum.embedded_automorphisms import (
    EmbeddedAutomorphismResult,
    _descend_embedded_symplectic,
    find_embedded_automorphisms,
)
from autkit.quantum.embedded_codes import (
    EmbeddingSpec,
    _is_complete_graph_all_pairs,
    build_embedded_css_code,
    build_embedded_stabilizer_code,
    build_embedding_matrix,
    pair_embedding_matrix,
)
from autkit.quantum.pauli_tableau import ops_to_symplectic, swaps2sym
from autkit.runtime import deferred_cleanup


def _css(sx: np.ndarray, lx: np.ndarray, sz: np.ndarray) -> dict[str, np.ndarray]:
    """The ``{hx, hz, lx, lz}`` code with these X checks, X logicals and Z checks."""
    SX, LX, SZ, LZ = css_code(sx, LX=lx, SZ=sz)
    return {"hx": SX, "lx": LX, "hz": SZ, "lz": LZ}


def test_symplectic_css_input_ignores_redundant_zero_rows() -> None:
    stabilizers = np.asarray([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int8)
    spec = _with_logical_basis(_resolve_code_input({"stabilizers": stabilizers}, kind="css"))
    sx, lx, sz = spec.SX, spec.LX, spec.SZ
    assert gf2_rref_key(sx) == gf2_rref_key(stabilizers[:1, :2])
    assert sz.shape == (0, 2)
    assert lx.shape == (1, 2)


def test_zero_symplectic_row_cannot_hide_a_mixed_stabilizer() -> None:
    stabilizers = np.asarray([[1, 0, 0, 1], [0, 0, 0, 0]], dtype=np.int8)
    with pytest.raises(ValueError, match="stabilizers are not CSS"):
        _resolve_code_input({"stabilizers": stabilizers}, kind="css")


def _brute_force_embedded_perm_group_order(sx_emb: np.ndarray, sz_emb: np.ndarray) -> int:
    """Exact permutation-automorphism group order of the embedded CSS code."""
    n = int(sx_emb.shape[1])
    assert n <= 9, "brute force is only feasible for small embedded codes"
    key_x = gf2_rref_key(sx_emb)
    key_z = gf2_rref_key(sz_emb)
    count = 0
    for sigma in itertools.permutations(range(n)):
        cols = list(sigma)
        if gf2_rref_key(sx_emb[:, cols]) == key_x and gf2_rref_key(sz_emb[:, cols]) == key_z:
            count += 1
    return count


def test_embedded_result_defaults_to_conservative_scope_and_rejects_inexact_full_scope() -> None:
    kwargs = {
        "embedded_generators": [],
        "embedded_order": "1",
        "original_generators": [],
        "original_order": "1",
        "lower_bound_only": True,
        "degree": 0,
        "n_embedded": 0,
        "extra_qubits": 0,
        "embedding": {},
        "method": "test",
        "search_block": "permutation",
    }
    result = EmbeddedAutomorphismResult(**kwargs)
    assert result.group_scope == "uncertified"
    assert result.is_exact_for_scope is False
    with pytest.raises(ValueError, match="requires an exact scope certificate"):
        EmbeddedAutomorphismResult(**kwargs, group_scope="full-code-group")


@pytest.mark.parametrize(("x_complete", "z_complete"), [("false", True), (True, "false"), (True, 1)])
def test_dense_scope_certificate_fails_closed(monkeypatch, tmp_path: Path, x_complete, z_complete):
    """Both feeds must be literally certified complete."""
    feeds = iter((x_complete, z_complete))
    monkeypatch.setattr(
        embedded_aut,
        "_perm_automorphism_payload",
        lambda *_a, **_k: {
            "order": "2",
            "generators": [[1, 0]],
            "complete_code_automorphism_result": next(feeds),
            "desauto_invariant_rows_complete": True,
        },
    )
    intersection = {"status": "ok", "order": "2", "generators": [[1, 0]], "method": "mock"}
    monkeypatch.setattr(embedded_aut, "intersect_groups", lambda *_a, **_k: intersection)
    rows = np.zeros((0, 2), dtype=np.int8)
    payload = embedded_aut._dense_embedded_perm_group(
        rows, rows, tmp_dir=str(tmp_path), seed=7, threads=1, timeout_sec=1.0, backend="desauto"
    )
    assert payload["lower_bound_only"] is True
    assert payload["feed_completeness"]["certificate"] is False


def _backend_must_not_run(*_args, **_kwargs):
    raise AssertionError("backend must not run")


_ROWS2 = np.zeros((0, 2), dtype=np.int8)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        *[({"timeout_sec": v}, "timeout_sec") for v in (True, "1", -1, float("nan"), float("inf"))],
        *[
            ({"intersection_max_bsgs_nodes": v}, "max_bsgs_nodes must be a non-negative integer")
            for v in (1.5, "2", True)
        ],
        ({"intersection_max_bsgs_nodes": -1}, "max_bsgs_nodes must be non-negative"),
        *[
            ({name: v}, name)
            for name, v in (
                ("seed", "3"),
                ("seed", True),
                ("seed", 1 << 64),
                ("threads", 1.5),
                ("threads", 0.0),
                ("threads", False),
                ("threads", -2),
            )
        ],
        *[
            ({"materialize_embedded_permutations": v}, "materialize_embedded_permutations")
            for v in ("false", 1, np.bool_(True))
        ],
    ],
)
def test_invalid_search_controls_are_rejected_before_backend(monkeypatch, kwargs, match):
    """Lossy coercions (bool/str/float/out-of-range) never reach a native backend."""
    monkeypatch.setattr(embedded_aut, "_find_all_pairs_embedded_automorphisms", _backend_must_not_run)
    monkeypatch.setattr(embedded_aut, "_perm_automorphism_payload", _backend_must_not_run)
    with pytest.raises(ValueError, match=match):
        find_embedded_automorphisms({"hx": _ROWS2, "hz": _ROWS2}, embedding=EmbeddingSpec.all_weight_2(2), **kwargs)


def _dense_case(spec: EmbeddingSpec):
    sx, lx, sz, _lz = resolve_css_code_inputs(**CODE_422_TEXT)
    sx_emb, _lx_emb, sz_emb, _lz_emb, _meta = build_embedded_css_code(
        sx, lx, sz, embedding="custom", custom_embedding=spec.matrix
    )
    return sx, lx, sz, sx_emb, sz_emb


@pytest.mark.parametrize(
    "spec",
    [
        EmbeddingSpec.all_columns(4),
        EmbeddingSpec.pair_columns(4, [(0, 1), (2, 3)]),
        EmbeddingSpec.two_code_blocks(4),
    ],
    ids=["all_columns", "pair_columns", "two_code_blocks"],
)
def test_dense_api_matches_bruteforce_oracle_and_is_seed_stable(spec: EmbeddingSpec, tmp_path: Path) -> None:
    sx, lx, sz, sx_emb, sz_emb = _dense_case(spec)
    oracle = _brute_force_embedded_perm_group_order(sx_emb, sz_emb)

    r7 = find_embedded_automorphisms(_css(sx, lx, sz), embedding=spec, seed=7, threads=1)
    r13 = find_embedded_automorphisms(_css(sx, lx, sz), embedding=spec, seed=13, threads=1, tmp_dir=str(tmp_path))
    deferred_cleanup.drain()
    assert os.listdir(tmp_path) == []  # a supplied scratch directory is left as it was

    assert int(r7.embedded_order) == oracle
    assert int(r13.embedded_order) == oracle  # seed-stable
    assert r7.method == "dense_embedded_perm_group_intersection"
    assert r7.validation["descended_generator_count"] == len(r7.original_generators)
    assert len(r7.original_generators) >= 1
    assert r7.original_order_exact is True and r7.original_scope == "descent-of-embedded-group"
    assert r7.feed_completeness["certificate"] is True
    assert r7.group_scope == "full-code-group"
    assert r7.lower_bound_only is False
    assert r7.is_exact_for_scope is True


def test_all_weight_2_compact_free_two_qubit_order_six() -> None:
    sx = np.zeros((0, 2), dtype=np.int8)
    r = find_embedded_automorphisms(
        _css(sx, np.eye(2, dtype=np.int8), sx), embedding=EmbeddingSpec.all_weight_2(2), seed=7, threads=1
    )
    assert r.method == "compact_all_pairs_vertex_group"
    assert (r.n_embedded, int(r.embedded_order), int(r.original_order)) == (3, 6, 6)
    assert r.lower_bound_only is False and r.is_exact_for_scope is True
    assert r.group_scope == "uncertified"
    assert all(r.feed_completeness[key]["complete"] is True for key in ("x", "z", "intersection"))
    assert r.validation["descended_generator_count"] == len(r.vertex_generators) >= 1


@pytest.mark.medium
def test_dense_scope_requires_complete_feeds_on_qgpu_all_columns() -> None:
    sx, sz = _qgpu24()
    result = find_embedded_automorphisms(
        {"hx": sx, "hz": sz}, embedding=EmbeddingSpec.all_columns(24), seed=7, threads=1, timeout_sec=4.0
    )
    # The X feed completes; the Z feed stops on its time cutoff, so the dense
    # scope lacks the complete feeds it requires and must not claim exactness.
    assert result.feed_completeness["x"]["invariant_rows_complete"] is True
    assert result.feed_completeness["z"]["complete"] is False
    assert result.feed_completeness["certificate"] is False
    assert result.group_scope == "uncertified"
    assert result.lower_bound_only is True and result.is_exact_for_scope is False
    assert "Z automorphism feed" in result.lower_bound_reason


@pytest.mark.parametrize(
    ("x_certificate", "z_certificate", "reason_fragment"),
    [
        (True, True, ""),
        ("true", True, "X compact automorphism feed"),
        (True, 1, "Z compact automorphism feed"),
    ],
)
def test_compact_certificate_requires_literal_complete_feeds(
    monkeypatch, tmp_path: Path, x_certificate, z_certificate, reason_fragment
) -> None:
    invariant = np.asarray([[1, 1, 0]], dtype=np.int8)
    transposition = [1, 0, 2]
    feed_certificates = iter((x_certificate, z_certificate))
    monkeypatch.setattr(all_pairs_mod, "all_pairs_css_invariants", lambda *_a, **_k: (invariant, invariant))
    monkeypatch.setattr(
        all_pairs_mod,
        "_find_automorphisms_impl",
        lambda *_a, **_k: {
            "status": "ok",
            "order": "2",
            "generators": [transposition],
            "desauto_invariant_rows_complete": True,
            "desauto_invariant_rows_span_input_rank": True,
            "desauto_invariant_metric": "hamming",
            "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
            "complete_code_automorphism_result": next(feed_certificates),
        },
    )
    monkeypatch.setattr(
        all_pairs_mod,
        "intersect_groups",
        lambda *_a, **_k: {
            "order": "2",
            "generators": [transposition],
            "generator_count": 1,
            "status": "ok",
        },
    )
    payload = all_pairs_mod.find_all_pairs_embedded_automorphisms(_ROWS2, _ROWS2, tmp_dir=str(tmp_path))
    assert payload["order"] == "2"
    np.testing.assert_array_equal(payload["generators"][0], transposition)
    assert payload["lower_bound_only"] is bool(reason_fragment)
    assert payload["intersection"]["complete_group"] is True
    assert reason_fragment in payload["lower_bound_reason"]


def test_embedding_spec_binary_normalization_and_value_semantics() -> None:
    with pytest.raises(ValueError, match="binary 0/1"):
        EmbeddingSpec(np.asarray([[0, 2]], dtype=np.int64))

    named = EmbeddingSpec.all_weight_2(5)
    assert named.matrix is None
    custom = EmbeddingSpec.custom(named.materialize_matrix(), name="custom")
    assert named.name != custom.name
    assert named.semantic_hash == custom.semantic_hash
    assert named == custom
    assert hash(named) == hash(custom)
    assert len({named, custom}) == 1
    assert {named: "value"}[custom] == "value"
    assert custom.matrix is not None
    with pytest.raises(ValueError):
        custom.matrix[0, 0] = 0


def _qgpu24() -> tuple[np.ndarray, np.ndarray]:
    root = REPO_CODES / "qgpu" / "n24_k8_d3"
    return np.load(root / "hx.npy").astype(np.int8), np.load(root / "hz.npy").astype(np.int8)


def test_all_pairs_dispatch_precedes_dense_construction(monkeypatch) -> None:
    sx, sz = _qgpu24()
    monkeypatch.setattr(embedded_aut, "build_embedded_css_code", _backend_must_not_run)
    result = find_embedded_automorphisms(
        {"hx": sx, "hz": sz}, embedding=EmbeddingSpec.all_weight_2(24), seed=7, threads=1, timeout_sec=60.0
    )
    assert result.embedded_order == "192"
    assert result.group_scope == "uncertified"
    assert result.validation["descended_generator_count"] == 5


def test_symbolic_all_pairs_thousand_qubit_spec_is_not_materialized() -> None:
    n = 1000
    spec = EmbeddingSpec.all_weight_2(n)
    assert spec.matrix is None
    assert (spec.n_public, spec.n_embedded) == (n, n * (n + 1) // 2)
    x_invariant, z_invariant = all_pairs_css_invariants(np.zeros((1, n), np.int8), np.zeros((1, n), np.int8))
    assert (x_invariant.shape, z_invariant.shape) == ((2, n + 1), (1, n + 1))


@pytest.mark.medium
def test_qgpu_24_compact_reference_generators_are_byte_stable(tmp_path) -> None:
    sx, sz = _qgpu24()
    expected_hashes = [
        "fcf33c47201e639f9c3b023333fefef02f6fc0f408eee1070ef35eb295466ca4",
        "baa5aa4dc19c4670709d19c59bf78ba166991c087df850677ce97fa49a537f39",
        "b31e836fc6623760861ca34733871105bb00ddeb3054132458ec8338778e8efa",
        "9251cf7bf0abdeab45f35ccf8d937b094f5e2061264ec6b3a6c9cd4d4480f625",
        "7b9c76e868b446f5c2a61473b0adde7134e828db5c72984a8cdba4dcdd12377e",
    ]
    for seed in (7, 13):
        result = find_embedded_automorphisms(
            {"hx": sx, "hz": sz},
            embedding=EmbeddingSpec.all_weight_2(24),
            tmp_dir=str(tmp_path / f"seed-{seed}"),
            seed=seed,
            threads=1,
            timeout_sec=60.0,
            materialize_embedded_permutations=True,
        )
        assert result.embedded_order == "192"
        assert result.validation["descended_generator_count"] == 5
        assert result.lower_bound_only is False
        assert [hashlib.sha256(g.tobytes()).hexdigest() for g in result.embedded_generators] == expected_hashes


def test_large_rank_presentations_union_valid_generators_from_both_lanes(monkeypatch, tmp_path) -> None:
    """An invalid Z presentation must not hide a valid X-presentation subgroup."""
    rng = np.random.default_rng(12)
    n = 24
    sx = rng.integers(0, 2, size=(22, n), dtype=np.int8)
    sz = rng.integers(0, 2, size=(22, n), dtype=np.int8)
    sx[:, 1] = sx[:, 0]
    sz[:, 1] = sz[:, 0]
    valid = np.arange(n + 1, dtype=np.int64)
    valid[1], valid[2] = valid[2], valid[1]
    invalid = np.arange(n + 1, dtype=np.int64)
    invalid[2], invalid[3] = invalid[3], invalid[2]
    calls = 0

    def fake_presentation(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        generator = valid if calls == 1 else invalid
        return {
            "status": "ok",
            "order": "2",
            "generators": [generator.tolist()],
            "complete_code_automorphism_result": True,
            "desauto_invariant_rows_complete": True,
        }

    monkeypatch.setattr(all_pairs_mod, "_find_automorphisms_impl", fake_presentation)
    payload = all_pairs_mod.find_all_pairs_embedded_automorphisms(sx, sz, tmp_dir=str(tmp_path), max_exhaustive_rows=21)

    assert calls == 2
    assert payload["method"] == "all_pairs_xz_presentation_union"
    assert payload["order"] == "2"
    assert payload["generator_count"] == 1
    assert payload["x_code"]["validated_generator_count"] == 1
    assert payload["z_code"]["validated_generator_count"] == 0
    np.testing.assert_array_equal(payload["generators"][0], valid)


def test_presentation_intersection_recovers_products_of_rejected_generators(monkeypatch, tmp_path) -> None:
    """A commuting CSS example has a common order-four group but no valid raw generator."""
    sx = np.asarray([[1, 1, 1, 0, 0]], dtype=np.int8)
    sz = np.asarray([[1, 1, 0, 1, 1]], dtype=np.int8)
    assert not np.any((sx @ sz.T) & 1)
    degree = 6

    def cycle(*points: int) -> list[int]:
        permutation = list(range(degree))
        for source, target in zip(points, points[1:] + points[:1]):
            permutation[source] = target
        return permutation

    # Stabilizers of the two exact supplied row presentations:
    # X: S({1,2,3}) x S({0,4,5}); Z: S({1,2,4,5}) x S({0,3}).
    x_generators = [cycle(1, 2, 3), cycle(1, 3), cycle(0, 4, 5), cycle(0, 4)]
    z_generators = [cycle(1, 2, 4, 5), cycle(2, 4), cycle(0, 3)]

    def closure(generators) -> set[tuple[int, ...]]:
        return permutation_group_elements(generators, degree)

    x_group, z_group = closure(x_generators), closure(z_generators)
    expected = closure([cycle(1, 2), cycle(4, 5)])
    assert (len(x_group), len(z_group), len(expected)) == (36, 48, 4)
    assert x_group & z_group == expected

    x_invariant, _z_invariant = all_pairs_mod.all_pairs_css_invariants(sx, sz)

    def presentation(rows, **_kwargs):
        is_x = np.array_equal(rows, x_invariant)
        return {
            "status": "ok",
            "order": "36" if is_x else "48",
            "generators": x_generators if is_x else z_generators,
        }

    monkeypatch.setattr(all_pairs_mod, "_find_automorphisms_impl", presentation)
    payload = all_pairs_mod.find_all_pairs_embedded_automorphisms(
        sx, sz, tmp_dir=str(tmp_path), max_exhaustive_rows=1, threads=1
    )
    assert payload["x_code"]["validated_generator_count"] == 0
    assert payload["z_code"]["validated_generator_count"] == 0
    assert payload["order"] == "4"
    assert closure(payload["generators"]) == expected
    assert payload["intersection"]["common_presentation_subgroup"]["order"] == "4"
    assert payload["lower_bound_only"] is True
    assert payload["intersection"]["complete_group"] is False


_PAIRED_M = np.asarray([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int8)


def test_two_code_blocks_css_pairs_existing_halves_without_duplication() -> None:
    sx, lx, sz, _ = css_code("1111", "0101\n0011")
    sx_emb, lx_emb, sz_emb, _lz_emb, meta = build_embedded_css_code(sx, lx, sz, embedding="two_code_blocks")
    assert np.array_equal(build_embedding_matrix(4, embedding="two_code_blocks"), _PAIRED_M)
    assert meta["embedding_rule"] == "paired_halves_embedding"
    assert meta["input_was_duplicated"] is False
    assert (meta["n_original"], meta["n_embedded"], meta["extra_qubits"]) == (4, 6, 2)
    assert meta["embedding_row_supports"] == [[0, 2], [1, 3]]
    lift = lambda rows: np.hstack([rows, (rows @ _PAIRED_M.T) % 2]).astype(np.int8)  # noqa: E731
    sz_expected = np.vstack(
        [np.hstack([sz, np.zeros((sz.shape[0], 2), np.int8)]), np.hstack([_PAIRED_M, np.eye(2, dtype=np.int8)])]
    )
    assert gf2_rref_key(sx_emb) == gf2_rref_key(lift(sx))
    assert gf2_rref_key(lx_emb) == gf2_rref_key(lift(lx))
    assert gf2_rref_key(sz_emb) == gf2_rref_key(sz_expected)


def test_two_code_blocks_non_css_stabilizer_matches_reference_embedding() -> None:
    h = np.asarray([[1, 0, 1, 0, 0, 1, 0, 1], [0, 1, 1, 1, 1, 0, 0, 0]], dtype=np.int8)
    h_emb, meta = build_embedded_stabilizer_code(h, embedding="two_code_blocks")
    hx, hz = h[:, :4], h[:, 4:]
    x_top = np.hstack([hx, (hx @ _PAIRED_M.T) % 2])
    z_top = np.hstack([hz, np.zeros((2, 2), np.int8)])
    z_bottom = np.hstack([_PAIRED_M, np.eye(2, dtype=np.int8)])
    expected = np.hstack([np.vstack([x_top, np.zeros_like(x_top)]), np.vstack([z_top, z_bottom])])
    assert meta["embedding_rule"] == "paired_halves_embedding"
    assert (meta["n_original"], meta["n_embedded"], meta["extra_qubits"]) == (4, 6, 2)
    assert np.array_equal(meta["embedding_matrix"], _PAIRED_M)
    assert np.array_equal(h_emb, expected)


def test_two_code_blocks_rejects_odd_width_codes() -> None:
    h, _ = steane()
    with pytest.raises(ValueError, match="even number"):
        build_embedded_css_code(h, STEANE_LX, h, embedding="two_code_blocks")


def test_two_copy_blocks_has_explicit_duplication_semantics() -> None:
    sx, lx, sz, _ = css_code("1111", "0101\n0011")
    sx_emb, lx_emb, sz_emb, _lz_emb, meta = build_embedded_css_code(sx, lx, sz, embedding="two_copy_blocks")
    assert np.array_equal(build_embedding_matrix(4, embedding="two_copy_blocks"), np.hstack([np.eye(4)] * 2))
    assert meta["embedding_rule"] == "duplicated_two_copy_embedding"
    assert meta["input_was_duplicated"] is True
    assert (meta["n_original"], meta["n_embedded"]) == (8, 12)
    assert lx_emb.shape[0] == 2 * lx.shape[0]
    assert sx_emb.shape[1] == sz_emb.shape[1] == 12


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: build_embedding_matrix(4, embedding="pair_columns", custom_embedding=[[1, 0, 0, 0]]), "weight 2"),
        (lambda: build_embedding_matrix(4, embedding="pair_columns", custom_embedding=[[1, 1, 0, 0]] * 2), "duplicate"),
        (lambda: build_embedding_matrix(4, embedding="pair_columns", custom_embedding=[[2, 1, 0, 0]]), "binary 0/1"),
        (lambda: pair_embedding_matrix(4, [(1, 1)]), "self-pair"),
        (lambda: pair_embedding_matrix(4, [(0, 4)]), "out of range"),
        (lambda: pair_embedding_matrix(4, [(0, 2), (2, 0)]), "duplicate"),
    ],
)
def test_pair_embeddings_reject_invalid_pairs(build, match) -> None:
    with pytest.raises(ValueError, match=match):
        build()


def test_pair_embeddings_accept_unique_undirected_pairs() -> None:
    good = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    assert np.array_equal(build_embedding_matrix(4, embedding="pair_columns", custom_embedding=good), good)
    assert np.array_equal(pair_embedding_matrix(4, [(2, 0), (1, 3)]), _PAIRED_M)


@pytest.mark.parametrize("mode", ["ALL_WEIGHT_2", " all_weight_2", "all_weight_2 "])
def test_embedding_names_are_exact(mode: str) -> None:
    with pytest.raises(ValueError, match="unknown embedding"):
        build_embedding_matrix(4, embedding=mode)


def test_compact_all_pairs_matches_dense_matrix_order() -> None:
    layout = AllPairsEmbedding(6)
    dense = build_embedding_matrix(6, embedding="all_weight_2")

    assert np.array_equal(layout.materialize_matrix(), dense)
    assert np.array_equal(layout.pair_endpoints(), np.asarray([np.flatnonzero(row) for row in dense]))


def test_compact_all_pairs_rejects_one_qubit_kernel_case() -> None:
    with pytest.raises(ValueError, match="at least two"):
        AllPairsEmbedding(1)
    empty = np.zeros((0, 1), dtype=np.int8)
    with pytest.raises(ValueError, match="at least two"):
        all_pairs_css_invariants(empty, empty)
    with pytest.raises(ValueError, match="at least two"):
        find_all_pairs_embedded_automorphisms(empty, empty)


def test_all_pairs_css_invariants_depend_only_on_source_rowspaces() -> None:
    sx = np.asarray([[1, 1, 1, 0], [0, 1, 1, 1]], dtype=np.int8)
    sz = np.asarray([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int8)
    sx_equiv = sx[[1, 0]].copy()
    sx_equiv[1] ^= sx_equiv[0]
    sz_equiv = sz.copy()
    sz_equiv[0] ^= sz_equiv[1]

    x_a, z_a = all_pairs_css_invariants(sx, sz)
    x_b, z_b = all_pairs_css_invariants(sx_equiv, sz_equiv)

    assert gf2_rref_key(x_a) == gf2_rref_key(x_b)
    assert gf2_rref_key(z_a) == gf2_rref_key(z_b)


def test_compact_all_pairs_descent_matches_dense_oracle() -> None:
    for n in range(2, 5):
        layout = AllPairsEmbedding(n)
        supports = [list(pair) for pair in itertools.combinations(range(n), 2)]
        blocks = np.tile(np.eye(2, dtype=np.int8), (layout.n_embedded, 1, 1))
        for sigma in itertools.permutations(range(n + 1)):
            coordinate_perm = layout.coordinate_permutation(sigma)
            embedded_action = swaps2sym(coordinate_perm, blocks)
            dense_action = _descend_embedded_symplectic(
                embedded_action,
                n_original=n,
                embedding_row_supports=supports,
            )
            assert np.array_equal(layout.original_symplectic(sigma), dense_action)


def test_all_pairs_coordinate_permutation_uses_image_orientation() -> None:
    layout = AllPairsEmbedding(2)
    # Vertex images 0->1, 1->2, 2->0 send source edges
    # (0,1)->(1,2), (0,2)->(0,1), (1,2)->(0,2).
    assert layout.coordinate_permutation([1, 2, 0]).tolist() == [2, 0, 1]


def test_compact_vertex_predicate_matches_dense_embedded_css_preservation() -> None:
    sx, lx, sz, _lz = css_code(
        np.asarray([[0, 0, 1]], dtype=np.int8),
        SZ=np.asarray([[0, 1, 0]], dtype=np.int8),
    )
    sx_emb, _lx_emb, sz_emb, _lz_emb, _meta = build_embedded_css_code(
        sx,
        lx,
        sz,
        embedding="all_weight_2",
    )
    x_vertex, z_vertex = all_pairs_css_invariants(sx, sz)
    layout = AllPairsEmbedding(3)

    for sigma in itertools.permutations(range(4)):
        vertex = np.asarray(sigma, dtype=np.int64)
        edge = layout.coordinate_permutation(vertex)
        compact_preserves = bool(
            gf2_rref_key(x_vertex) == gf2_rref_key(x_vertex[:, vertex])
            and gf2_rref_key(z_vertex) == gf2_rref_key(z_vertex[:, vertex])
        )
        dense_preserves = bool(
            gf2_rref_key(sx_emb) == gf2_rref_key(sx_emb[:, edge])
            and gf2_rref_key(sz_emb) == gf2_rref_key(sz_emb[:, edge])
        )
        assert compact_preserves == dense_preserves


@pytest.mark.medium
@pytest.mark.parametrize(
    ("label", "n_embedded", "order", "generators", "lower_bound_only"),
    [
        ("24_8_3", 300, "192", 5, False),
        ("40_8_5", 820, "80", 4, False),
        ("56_8_7", 1596, "14", 2, True),
        ("88_8_10", 3916, "22", 2, True),
        ("104_8_11", 5460, "13", 1, True),
        ("136_8_14", 9316, "68", 3, True),
    ],
)
def test_compact_all_pairs_bb_panel(
    tmp_path: Path,
    label: str,
    n_embedded: int,
    order: str,
    generators: int,
    lower_bound_only: bool,
) -> None:
    sx, sz = _qgpu(label)
    payload = find_all_pairs_embedded_automorphisms(
        sx,
        sz,
        tmp_dir=str(tmp_path / label),
        threads=1,
        seed=7,
        max_exhaustive_rows=18,
        max_vectors=0,
        low_weight_class_count=0,
    )

    assert AllPairsEmbedding(sx.shape[1]).n_embedded == n_embedded
    assert payload["order"] == order
    assert payload["generator_count"] == generators
    assert payload["lower_bound_only"] is lower_bound_only


@pytest.mark.parametrize(
    ("build", "shape", "first_rows"),
    [
        (lambda: ec.build_embedding_matrix(6, embedding="all_weight_2"), (15, 6), None),
        (
            lambda: ec.build_embedding_matrix(100, embedding="all_weight_2", max_embedded_qubits=10),
            (10, 100),
            [(0, j) for j in range(1, 11)],
        ),
        # C(20000, 2) = 2e8 pairs: the cap must apply before materialization.
        (lambda: ec.build_embedding_matrix(20000, embedding="all_weight_2", max_embedded_qubits=50), (50, 20000), None),
        (lambda: ec.build_embedding_matrix(5, embedding="all_weight_2", max_embedded_qubits=1000), (10, 5), None),
        (
            lambda: ec.stabilizer_support_embedding_matrix(np.array([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], np.int8)),
            (6, 5),
            [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)],
        ),
        (lambda: ec.stabilizer_support_embedding_matrix(np.ones((1, 5), np.int8), max_embedded_qubits=4), (4, 5), None),
    ],
    ids=["all-pairs", "cap-triu-order", "cap-no-full-triu", "cap-not-binding", "support-dedup", "support-cap"],
)
def test_pair_embedding_matrices_and_caps(build, shape, first_rows) -> None:
    M = build()
    assert M.shape == shape
    assert (M.sum(axis=1) == 2).all()
    if first_rows is not None:
        assert sorted(tuple(int(i) for i in np.flatnonzero(r)) for r in M) == first_rows


def test_check_embedded_size_budget_rejects_the_affine_permutation_scale_report_numbers() -> None:
    """The guard must reject the exact n/m from the OOM report -- with zero allocation."""
    with pytest.raises(ValueError, match="memory budget"):
        ec._check_embedded_size_budget(mode="all_weight_2", n_public=1152, m=662_976, max_embedded_bytes=None)


def test_compact_all_pairs_represents_every_affine_permutation_pair_without_dense_constraints() -> None:
    layout = AllPairsEmbedding(1152)
    pairs = layout.pair_endpoints()

    assert layout.n_pairs == 662_976
    assert layout.n_embedded == 664_128
    assert pairs.shape == (662_976, 2)
    assert pairs.nbytes < 6_000_000
    assert pairs[0].tolist() == [0, 1]
    assert pairs[-1].tolist() == [1150, 1151]


@pytest.mark.parametrize(
    ("builder", "default_bytes", "kwarg_bytes"),
    [("css", None, 100), ("css", 100, None), ("css", 10**12, 100), ("css", None, 1), ("stabilizer", None, 50)],
    ids=["css-kwarg", "css-default", "css-kwarg-overrides-default", "css-tiny", "stabilizer-kwarg"],
)
def test_embedded_construction_refuses_over_budget_with_actionable_error(
    monkeypatch, builder: str, default_bytes, kwarg_bytes
) -> None:
    if default_bytes is not None:
        monkeypatch.setattr(ec, "_DEFAULT_EMBEDDED_MAX_BYTES", default_bytes)
    options = {} if kwarg_bytes is None else {"max_embedded_bytes": kwarg_bytes}
    # A clean ValueError, never a leaked MemoryError.
    with pytest.raises(ValueError, match="memory budget") as excinfo:
        if builder == "css":
            build_embedded_css_code(steane()[0], STEANE_LX, steane()[1], embedding="all_weight_2", **options)
        else:
            build_embedded_stabilizer_code(_five_qubit_stabilizer(), embedding="all_weight_2", **options)
    if builder == "css":
        assert all(
            token in str(excinfo.value) for token in ("all_weight_2", "n=7", "m=21", "GiB", "max_embedded_bytes")
        )


def test_embedded_construction_under_budget_still_succeeds() -> None:
    sx_emb, lx_emb, sz_emb, _lz_emb, meta = build_embedded_css_code(
        steane()[0], STEANE_LX, steane()[1], embedding="all_weight_2", max_embedded_bytes=10_000
    )
    assert int(meta["extra_qubits"]) == 21
    assert sx_emb.shape[1] == lx_emb.shape[1] == sz_emb.shape[1] == 7 + 21
    h_emb, meta = build_embedded_stabilizer_code(
        _five_qubit_stabilizer(), embedding="all_weight_2", max_embedded_bytes=10_000
    )
    assert int(meta["extra_qubits"]) == 10 and h_emb.shape[1] == 2 * (5 + 10)


def test_embedded_search_refuses_an_embedding_over_the_byte_budget() -> None:
    """The dense construction is refused before allocation when it exceeds `max_embedded_bytes`."""
    with pytest.raises(ValueError, match="max_embedded_bytes"):
        find_embedded_automorphisms(
            {"hx": [[1, 1, 1, 1]], "hz": [[1, 1, 1, 1]]},
            embedding=EmbeddingSpec.all_columns(4),
            max_embedded_bytes=10,
            seed=7,
            threads=1,
        )


def test_pair_parity_descent_matches_the_sayginel_identities() -> None:
    """S on a pair parity qubit descends to S S CZ; swapping it with an endpoint descends to a CX."""
    supports = [[0, 1]]
    descended_s = _descend_embedded_symplectic(
        ops_to_symplectic([("s", 2)], n_qubits=3), n_original=2, embedding_row_supports=supports
    )
    expected_s = ops_to_symplectic([("s", 0), ("s", 1), ("cz", 0, 1)], n_qubits=2)
    assert np.array_equal(descended_s, expected_s)
    descended_swap = _descend_embedded_symplectic(
        ops_to_symplectic([("swap", 2, 1)], n_qubits=3), n_original=2, embedding_row_supports=supports
    )
    assert np.array_equal(descended_swap, ops_to_symplectic([("cx", 0, 1)], n_qubits=2))


@pytest.mark.parametrize(
    ("embedded", "supports"),
    [
        # H on the parity qubit moves it out of its Z-stabilized state.
        (ops_to_symplectic([("h", 2)], n_qubits=3), [[0, 1]]),
        # Swapping the two data qubits leaks the data into the single-qubit parity checks.
        (swaps2sym([1, 0, 2, 3], np.tile(np.eye(2, dtype=np.int8), (4, 1, 1))), [[0], [1]]),
    ],
    ids=["parity-hadamard", "leak-into-parity"],
)
def test_embedded_actions_without_a_base_action_do_not_descend(embedded, supports) -> None:
    assert _descend_embedded_symplectic(embedded, n_original=2, embedding_row_supports=supports) is None


def test_non_complete_graph_spec_uses_supplied_matrix() -> None:
    """A custom embedding is honored, never silently rebuilt as the all_weight_2 default."""
    sx, lx, sz, _lz = resolve_css_code_inputs(**CODE_422_TEXT)
    M = EmbeddingSpec.pair_columns(4, [(0, 1), (2, 3)]).matrix
    _sx_emb, _lx_emb, sz_emb, _lz_emb, _meta = build_embedded_css_code(
        sx, lx, sz, embedding="custom", custom_embedding=M
    )
    assert np.array_equal(sz_emb[-M.shape[0] :, :4], M)
    assert build_embedding_matrix(4, embedding="all_weight_2").shape[0] != M.shape[0]


def test_duplicate_source_custom_matrix_is_honored_end_to_end() -> None:
    """A duplicate_source custom matrix is not replaced by the canonical two_copy_blocks one."""
    sx = np.zeros((0, 2), dtype=np.int8)
    lx = np.eye(2, dtype=np.int8)
    spec = EmbeddingSpec.custom(np.asarray([[1, 1, 0, 0]], np.int8), name="my_custom_dup", duplicate_source=True)
    r = find_embedded_automorphisms(_css(sx, lx, sx), embedding=spec, seed=7, threads=1)
    assert (r.n_embedded, r.extra_qubits) == (5, 1)
    assert r.embedding["row_supports"] == [[0, 1]]
    assert r.embedding["duplicate_source"] is True
    canonical = find_embedded_automorphisms(
        _css(sx, lx, sx), embedding=EmbeddingSpec.two_copy_blocks(2), seed=7, threads=1
    )
    assert canonical.n_embedded == 6
    bad = EmbeddingSpec.custom(np.asarray([[1, 1, 0, 0, 0, 0]], np.int8), duplicate_source=True)
    with pytest.raises(ValueError, match="duplicate_source embedding width"):
        find_embedded_automorphisms(_css(sx, lx, sx), embedding=bad, seed=7, threads=1)


def test_complete_graph_topology_test_is_matrix_driven() -> None:
    n = 5
    complete = build_embedding_matrix(n, embedding="all_weight_2")
    assert _is_complete_graph_all_pairs(complete)
    # A caller-supplied complete-graph matrix labelled "custom" is recognized.
    assert EmbeddingSpec.custom(complete).is_complete_graph_all_pairs()
    # A sparse pair matrix is not complete-graph.
    partial = EmbeddingSpec.pair_columns(4, [(0, 1), (2, 3)]).matrix
    assert not _is_complete_graph_all_pairs(partial)
    assert not EmbeddingSpec.custom(partial).is_complete_graph_all_pairs()


def test_api_never_inspects_a_code_or_mode_name() -> None:
    """The same code and matrix under different names gives the same result."""
    sx = np.asarray([[1, 1, 1, 1]], dtype=np.int8)
    matrix = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    results = [
        find_embedded_automorphisms(
            {"hx": sx, "hz": sx}, embedding=EmbeddingSpec.custom(matrix, name=name), seed=7, threads=1
        )
        for name in ("anonymous", "affine_permutation_1152")
    ]
    assert int(results[0].embedded_order) == int(results[1].embedded_order) >= 1
    assert len(results[0].embedded_generators) == len(results[1].embedded_generators)
    assert results[0].method == "dense_embedded_perm_group_intersection"


def test_fold_involution_embedding_runs_end_to_end() -> None:
    """A fold-pair embedding built from a fixed-point-free involution is searched and descended."""
    sx, lx, sz, _lz = resolve_css_code_inputs(**CODE_422_TEXT)
    spec = EmbeddingSpec.fold_involution(4, [(0, 1), (2, 3)])
    r = find_embedded_automorphisms(_css(sx, lx, sz), embedding=spec, seed=7, threads=1)
    assert int(r.embedded_order) >= 1
    assert r.original_order_exact is True


_NATIVE_DIRECT_RESULT = native_runtime._automorphism_native_extension_available()


_SRC_DIR = _TEST_ROOT / "src"


def _tripled_matrix(base: int, rows: int, density: float, seed: int) -> np.ndarray:
    """Return one ``[A | B | A^B]`` tripled binary matrix (tb=3 shaped)."""
    rng = np.random.default_rng(seed)
    a = (rng.random((rows, base)) < density).astype(np.int8)
    b = (rng.random((rows, base)) < density).astype(np.int8)
    return np.concatenate([a, b, (a ^ b)], axis=1).astype(np.int8)


@pytest.mark.skipif(
    not _NATIVE_DIRECT_RESULT,
    reason="native direct_result low-weight lane unavailable",
)
@pytest.mark.usefixtures("pinned_memory_budget")
def test_direct_result_stamps_its_bounded_accumulation(tmp_path: pathlib.Path) -> None:
    """The bounded in-process lane stamps the accumulation budget it applied."""
    matrix = _tripled_matrix(base=144, rows=48, density=0.05, seed=9)
    shared = dict(
        trials=3000,
        stab_trials=4,
        max_vectors=0,
        threads=2,
        seed=5,
        tb=3,
        tmp_dir=str(tmp_path),
    )

    payload_in, vectors_in = af.find_low_weight_codewords(matrix, **shared)

    assert payload_in["low_weight_result_transport"] == "direct_result"
    assert len(vectors_in) > 0
    assert payload_in.get("direct_result_accumulation_bounded") is True
    assert int(payload_in["direct_result_accumulation_budget_mb"]) == (exact_enumeration_memory_budget_bytes(0) >> 20)


# The subprocess exercises the acceptance matrix (576x3456, trials=20000)
# under an RLIMIT_AS cap above the bounded working set but below unbounded
# candidate accumulation. The bounded lane must complete under this cap.
_ADDRESS_SPACE_LIMIT_BYTES = 4 * 1024 * 1024 * 1024


_MEMORY_BOUND_SNIPPET = textwrap.dedent(
    """
    import resource
    import sys

    limit = {limit_bytes}
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    import numpy as np
    from autkit.automorphism import automorphism_finder as af

    rng = np.random.default_rng(12345)
    a = (rng.random((576, 1152)) < 0.02).astype(np.int8)
    b = (rng.random((576, 1152)) < 0.02).astype(np.int8)
    matrix = np.concatenate([a, b, (a ^ b)], axis=1).astype(np.int8)

    payload, vectors = af.find_low_weight_codewords(
        matrix,
        trials=20000,
        stab_trials=8,
        max_vectors=0,
        threads=4,
        seed=1,
        tb=3,
        tmp_dir=sys.argv[1],
    )
    assert payload["low_weight_result_transport"] == "direct_result", payload.get(
        "low_weight_result_transport"
    )
    assert payload.get("direct_result_accumulation_bounded") is True
    print("ROWS", int(vectors.shape[0]))
    """
)


@pytest.mark.medium
@pytest.mark.skipif(
    not _NATIVE_DIRECT_RESULT or (os.cpu_count() or 1) < 2,
    reason="native direct_result low-weight lane needs >=2 cores",
)
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="RLIMIT_AS is not reliably enforceable on macOS (setrlimit rejects the cap)",
)
def test_direct_result_stays_within_address_space_bound(tmp_path: pathlib.Path) -> None:
    """The bounded in-process lane finishes under a hard RLIMIT_AS cap."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_SRC_DIR), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    # Keep the address-space footprint dominated by the native accumulation,
    # not by BLAS/glibc arena reservations, so the cap tests the right thing.
    env.setdefault("MALLOC_ARENA_MAX", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _MEMORY_BOUND_SNIPPET.format(limit_bytes=_ADDRESS_SPACE_LIMIT_BYTES),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )

    assert proc.returncode == 0, (
        "bounded direct-result lane exceeded the address-space cap "
        f"(accumulation guard)\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "ROWS" in proc.stdout, proc.stdout


def test_stabilizer_support_spec_pairs_qubits_within_check_supports() -> None:
    """One embedded qubit per distinct pair inside a check support, in row-major order, capped on request."""
    checks = np.array([[1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 1, 0]], dtype=np.int8)
    spec = EmbeddingSpec.stabilizer_support(checks)
    assert spec.name == "stabilizer_support"
    assert spec.row_supports == [[0, 1], [0, 2], [1, 2], [1, 4], [2, 4]]
    assert EmbeddingSpec.stabilizer_support(checks, max_embedded_qubits=2).row_supports == [[0, 1], [0, 2]]
    assert EmbeddingSpec.all_weight_2(3).row_supports == [[0, 1], [0, 2], [1, 2]]
    assert EmbeddingSpec.pair_columns(4, [(0, 3)]).row_supports == [[0, 3]]


def _preserves_rowspace(rows: np.ndarray, image: np.ndarray) -> bool:
    from autkit._linalg.gf2_factor import GF2RowSpace

    return bool(GF2RowSpace(rows).contains_many(image % 2).all())


# (code, embedding): orders of the permutation group and of the local-Clifford
# group of the embedded code. The X-check code of the two-copy [[4,2,2]]
# embedding alone has 82944 automorphisms, not a group of the quantum code.
_EMBEDDED_ORDERS = {
    ("4-2-2", "two_copy_blocks"): ("144", "1152"),
    ("4-2-2", "all_columns"): ("384", "12288"),
    ("steane", "two_copy_blocks"): ("1008", "8064"),
    ("steane", "all_columns"): ("21504", "5505024"),
}


@pytest.mark.parametrize(("name", "mode"), list(_EMBEDDED_ORDERS))
def test_embedded_groups_preserve_the_embedded_code_and_descend_to_the_base_code(name: str, mode: str) -> None:
    """Permutations keep both check row spaces, local Cliffords the stabilizers; descents keep the base code."""
    from autkit.quantum.css_code import css_symplectic_rows
    from autkit.quantum.pauli_tableau import aut_encode_qpcm

    sx, sz = (np.ones((1, 4), dtype=np.int8),) * 2 if name == "4-2-2" else steane()
    code = _with_logical_basis(_resolve_code_input({"hx": sx, "hz": sz}, kind="css"))
    spec = getattr(EmbeddingSpec, mode)(code.n)
    sx_e, lx_e, sz_e, lz_e, meta = build_embedded_css_code(code.SX, code.LX, code.SZ, embedding=mode)
    base = css_symplectic_rows(meta["base_sx"], meta["base_lx"], meta["base_sz"])[0]
    tripled = aut_encode_qpcm(css_symplectic_rows(sx_e, lx_e, sz_e, lz_e)[0])
    for local_clifford, order in zip((False, True), _EMBEDDED_ORDERS[(name, mode)], strict=True):
        result = find_embedded_automorphisms(
            {"hx": sx, "hz": sz}, embedding=spec, local_clifford=local_clifford, seed=7, threads=1
        )
        assert (result.embedded_order, result.group_scope) == (order, "full-code-group")
        for perm in result.embedded_generators:
            if local_clifford:
                assert _preserves_rowspace(tripled, tripled[:, perm])
            else:
                assert _preserves_rowspace(sx_e, sx_e[:, perm]) and _preserves_rowspace(sz_e, sz_e[:, perm])
        assert result.original_generators
        for us in result.original_generators:
            assert _preserves_rowspace(base, base.astype(np.int64) @ us)


@pytest.mark.parametrize(("mode", "order"), [("two_copy_blocks", "40"), ("all_weight_2", "1440")])
def test_non_css_embedded_code_runs_its_local_clifford_group(mode: str, order: str) -> None:
    """The [[5,1,3]] code: the local-Clifford group of its embedded code, descended to the base code."""
    from autkit.quantum.pauli_tableau import aut_encode_qpcm

    h = _five_qubit_stabilizer()
    spec = getattr(EmbeddingSpec, mode)(5)
    with pytest.raises(ValueError, match="local_clifford=True"):
        find_embedded_automorphisms({"stabilizers": h}, embedding=spec, seed=7, threads=1)
    result = find_embedded_automorphisms({"stabilizers": h}, embedding=spec, local_clifford=True, seed=7, threads=1)
    assert (result.embedded_order, result.group_scope) == (order, "full-code-group")
    h_emb, meta = build_embedded_stabilizer_code(h, embedding=mode)
    tripled = aut_encode_qpcm(h_emb)
    assert all(_preserves_rowspace(tripled, tripled[:, perm]) for perm in result.embedded_generators)
    base = np.hstack([meta["base_x"], meta["base_z"]])
    assert len(result.original_generators) == len(result.embedded_generators)
    assert all(_preserves_rowspace(base, base.astype(np.int64) @ us) for us in result.original_generators)


_EMBEDDED_PARITY_CODES = {
    "steane": dict(zip(("hx", "hz"), steane(), strict=True)),
    "422": CODE_422,
    "surface-d3": rotated_surface(3),
}


@pytest.mark.parametrize("name", list(_EMBEDDED_PARITY_CODES))
@pytest.mark.parametrize("construction", ["all-pairs", "dense", "local-clifford"])
def test_embedded_group_is_the_same_on_every_backend(name: str, construction: str) -> None:
    """The graph lanes and Desauto return the same embedded group, scope and certificate."""
    import autkit
    from autkit.automorphism.graph_automorphism_backends import _perm_group_order_from_generators

    code = _EMBEDDED_PARITY_CODES[name]
    n = int(np.asarray(code["hx"]).shape[1])
    embedding = {"all-pairs": None, "dense": EmbeddingSpec.two_copy_blocks(n)}.get(construction)
    options = {"local_clifford": True} if construction == "local-clifford" else None
    if options is not None:
        embedding = EmbeddingSpec.all_columns(n)
    desauto, *graphs = (
        # No deadline: dense nauty takes most of the default 30 s on the local-Clifford surface-d3 graph.
        autkit.find_code_automorphisms(
            code,
            kind="embedded",
            backend=solver,
            embedding=embedding,
            engine_options=options,
            threads=1,
            seed=1,
            timeout_sec=None,
        )["automorphisms"]
        for solver in ("desauto", "traces", "nauty")
    )
    for graph in graphs:
        for key in ("order", "group_scope", "validated", "certificate"):
            assert desauto[key] == graph[key], key
        generators = desauto["generators"] + graph["generators"]
        joined, capped = _perm_group_order_from_generators(generators, len(generators[0]))
        assert not capped and joined == desauto["order_int"]  # each group contains the other


def test_embedded_non_css_code_is_the_same_on_every_backend() -> None:
    import autkit

    code = {"stabilizers": _five_qubit_stabilizer()}
    results = [
        autkit.find_code_automorphisms(
            code, kind="embedded", backend=solver, engine_options={"local_clifford": True}, threads=1, seed=1
        )
        for solver in ("desauto", "traces", "nauty")
    ]
    assert {result["automorphisms"]["order"] for result in results} == {"1440"}
    assert {result["automorphisms"]["group_scope"] for result in results} == {"full-code-group"}
    assert {result["raw"]["embedded"]["original_order"] for result in results} == {"1440"}
    assert {result["raw"]["embedded"]["original_order_exact"] for result in results} == {True}


def _group_elements(generators: list[np.ndarray], degree: int) -> list[np.ndarray]:
    """Every element of the permutation group the generators generate (image form)."""
    seen = {tuple(range(degree))}
    frontier = list(seen)
    images = [tuple(int(x) for x in g) for g in generators]
    while frontier:
        found = []
        for element in frontier:
            for generator in images:
                product = tuple(generator[i] for i in element)
                if product not in seen:
                    seen.add(product)
                    found.append(product)
        frontier = found
    return [np.asarray(element, dtype=np.int64) for element in seen]


def _brute_force_descended_order(code: dict[str, np.ndarray], spec: EmbeddingSpec, result) -> int:
    """The number of distinct source actions of the embedded-group elements that descend."""
    from autkit.quantum.css_code import css_symplectic_rows
    from autkit.quantum.pauli_tableau import logical_paulis, run_automorphism_actions_native

    elements = _group_elements(result.embedded_generators, result.degree)
    assert len(elements) == int(result.embedded_order)
    if "stabilizers" in code:
        h_emb, _ = ec.build_embedded_stabilizer_code(
            code["stabilizers"], embedding="custom", custom_embedding=spec.materialize_matrix()
        )
        stabilizers, logicals = h_emb, np.vstack(logical_paulis(h_emb))
    else:
        sx, lx, sz, _lz = css_code(code["hx"], SZ=code["hz"])
        mode = "two_copy_blocks" if spec.duplicate_source else "custom"
        embedded = build_embedded_css_code(sx, lx, sz, embedding=mode, custom_embedding=spec.materialize_matrix())
        stabilizers, logicals = css_symplectic_rows(*embedded[:4])
    if result.search_block == "permutation":
        blocks = np.tile(np.eye(2, dtype=np.int8), (result.n_embedded, 1, 1))
        actions = [swaps2sym(element, blocks) for element in elements]
    else:
        payload = run_automorphism_actions_native(stabilizers, logicals, elements, include_physical_symplectic=True)
        actions = [np.asarray(gen["us"], dtype=np.int8) for gen in payload["generators"]]
    images = {
        image.tobytes()
        for image in (
            _descend_embedded_symplectic(
                action, n_original=int(spec.n_public), embedding_row_supports=result.embedding["row_supports"]
            )
            for action in actions
        )
        if image is not None
    }
    return len(images)


_SURFACE_3 = rotated_surface(3)
_ONES_4 = np.ones((1, 4), dtype=np.int8)
_DESCENT_CASES = {
    # case: (code, spec, local_clifford, known order); None counts the descended actions of every element.
    "surface-3-two-copy": ({"hx": _SURFACE_3["hx"], "hz": _SURFACE_3["hz"]}, "two_copy_blocks", False, None),
    # Counting the descended actions of all 196608 local-Clifford elements gives 12288.
    "surface-3-two-copy-lc": ({"hx": _SURFACE_3["hx"], "hz": _SURFACE_3["hz"]}, "two_copy_blocks", True, 12288),
    "steane-two-copy": (dict(zip(("hx", "hz"), steane(), strict=True)), "two_copy_blocks", False, None),
    "4-2-2-all-columns": ({"hx": _ONES_4, "hz": _ONES_4}, "all_columns", False, None),
    "4-2-2-all-columns-lc": ({"hx": _ONES_4, "hz": _ONES_4}, "all_columns", True, None),
    "five-qubit-all-columns": ({"stabilizers": _five_qubit_stabilizer()}, "all_columns", True, None),
}


@pytest.mark.parametrize("case", list(_DESCENT_CASES))
def test_descended_order_is_exact_and_the_same_on_every_backend(case: str) -> None:
    """The descended group is the image of every descending element, not of the returned generators."""
    code, mode, local_clifford, known = _DESCENT_CASES[case]
    n = int((code["stabilizers"].shape[1] // 2) if "stabilizers" in code else code["hx"].shape[1])
    spec = EmbeddingSpec.two_copy_blocks(n) if mode == "two_copy_blocks" else EmbeddingSpec.all_columns(n)
    results = [
        find_embedded_automorphisms(code, embedding=spec, local_clifford=local_clifford, backend=backend, threads=1)
        for backend in ("desauto", "traces", "nauty")
    ]
    orders = {result.original_order for result in results}
    assert all(r.original_order_exact and r.original_scope == "descent-of-embedded-group" for r in results)
    expected = known if known is not None else _brute_force_descended_order(code, spec, results[0])
    assert orders == {str(expected)}
    if "stabilizers" in code:
        base = code["stabilizers"]
    else:
        hx, hz = (np.asarray(m, dtype=np.int8) for m in (code["hx"], code["hz"]))
        if spec.duplicate_source:
            hx, hz = ec._binary_block_diag(hx), ec._binary_block_diag(hz)
        zeros = np.zeros_like
        base = np.vstack([np.hstack([hx, zeros(hx)]), np.hstack([zeros(hz), hz])])
    for result in results:
        # Every descended action is an automorphism of the source code.
        assert all(_preserves_rowspace(base, base.astype(np.int64) @ us) for us in result.original_generators)


def test_spanning_sampled_feed_gives_the_same_all_pairs_group_on_every_backend() -> None:
    """A sampled feed that spans its code is searched as it is: no defining rows restrict the graph lanes."""
    from _code_fixtures import hamming_generator

    orders = {
        find_all_pairs_embedded_automorphisms(
            hamming_generator(3),
            np.zeros((0, 7), dtype=np.int8),
            search_codewords=True,
            max_exhaustive_rows=0,
            trials=1,
            low_weight_timeout_sec=0,
            seed=1,
            threads=1,
            backend=backend,
        )["order"]
        for backend in ("desauto", "traces", "nauty")
    }
    assert orders == {"8"}


def test_embedded_feed_reports_are_the_same_on_every_backend() -> None:
    """The graph lanes report their sampled feed's rows, classes and scopes as Desauto does."""
    from _code_fixtures import hamming_generator

    keys = (
        "low_weight_output_rows",
        "weight_classes_found",
        "retained_weight_classes",
        "desauto_invariant_rows_scope",
        "desauto_result_scope",
    )
    reports = []
    for backend in ("desauto", "traces", "nauty"):
        payload = find_all_pairs_embedded_automorphisms(
            hamming_generator(3),
            np.zeros((0, 7), dtype=np.int8),
            search_codewords=True,
            max_exhaustive_rows=0,
            trials=1,
            low_weight_timeout_sec=0,
            seed=1,
            threads=1,
            backend=backend,
        )
        feed = payload["x_code"]["low_weight_feed"]
        reports.append({key: feed[key] for key in keys})
    assert reports[0]["low_weight_output_rows"] > 0 and reports[0]["desauto_result_scope"]
    assert reports[1] == reports[0] == reports[2]
    sx, sz = steane()
    summaries = [
        find_embedded_automorphisms(
            {"hx": sx, "hz": sz}, embedding=EmbeddingSpec.two_copy_blocks(7), backend=backend, threads=1
        ).feed_completeness
        for backend in ("desauto", "traces", "nauty")
    ]
    assert {summary["x"]["result_scope"] for summary in summaries} == {"complete-code-automorphism-group"}


@pytest.mark.parametrize("entry", ["embedded", "all-pairs"])
def test_direct_embedded_entry_points_reject_an_unknown_backend_on_analytic_paths(entry: str) -> None:
    """The zero code takes an analytic path; the backend is still checked where the call enters."""
    zero = np.zeros((0, 3), dtype=np.int8)
    with pytest.raises(ValueError, match="backend='bogus' is not available"):
        if entry == "embedded":
            find_embedded_automorphisms(
                {"hx": zero, "hz": zero}, embedding=EmbeddingSpec.all_weight_2(3), backend="bogus"
            )
        else:
            find_all_pairs_embedded_automorphisms(zero, zero, backend="bogus")


def test_non_css_descent_takes_the_intersection_node_budget(monkeypatch) -> None:
    """The local-Clifford descent of a stabilizer code intersects under the caller's node budget."""
    budgets = []
    real = embedded_aut.intersect_groups

    def spy(*args, **kwargs):
        budgets.append(kwargs["max_nodes"])
        return real(*args, **kwargs)

    monkeypatch.setattr(embedded_aut, "intersect_groups", spy)
    find_embedded_automorphisms(
        {"stabilizers": np.array([[1, 1]], dtype=np.int8)},
        embedding=EmbeddingSpec.custom(np.zeros((0, 1), dtype=np.int8)),
        local_clifford=True,
        backend="traces",
        intersection_max_bsgs_nodes=1,
        threads=1,
    )
    assert budgets == [1]


def test_no_parity_search_repeats_the_z_check_search(monkeypatch) -> None:
    """With no source Z checks the embedded Z checks are the parity checks: their group is searched once."""
    searched = []
    real = embedded_aut._perm_automorphism_payload

    def spy(rows, **kwargs):
        searched.append(np.asarray(rows, dtype=np.int8).tobytes())
        return real(rows, **kwargs)

    monkeypatch.setattr(embedded_aut, "_perm_automorphism_payload", spy)
    result = find_embedded_automorphisms(
        {"hx": np.array([[1, 1]], dtype=np.int8), "hz": np.zeros((0, 2), dtype=np.int8)},
        embedding=EmbeddingSpec.custom(np.array([[1, 0]], dtype=np.int8)),
        threads=1,
    )
    assert len(searched) == len(set(searched)) == 2
    assert result.original_order_exact is True


def test_an_undecided_descent_keeps_the_embedded_group(monkeypatch) -> None:
    """A node budget or an undecided order leaves original_order None with its reason, not a false order."""
    code = dict(zip(("hx", "hz"), steane(), strict=True))
    spec = EmbeddingSpec.two_copy_blocks(7)
    monkeypatch.setattr(embedded_aut, "symplectic_group_order", lambda _matrices: None)
    capped = find_embedded_automorphisms(code, embedding=spec, threads=1)
    assert (capped.embedded_order, capped.original_order, capped.original_order_exact) == ("1008", None, False)
    assert "resource limit" in capped.validation["original_order_reason"]

    def over_budget(*_args, **_kwargs):
        raise RuntimeError("group intersection exceeded its node budget")

    monkeypatch.setattr(embedded_aut, "intersect_groups", over_budget)
    budgeted = find_embedded_automorphisms(code, embedding=spec, local_clifford=True, threads=1)
    assert budgeted.embedded_order == "8064" and budgeted.status == "ok"
    assert (budgeted.original_order, budgeted.original_order_exact) == (None, False)
    assert "node budget" in budgeted.validation["original_order_reason"]


def test_compact_descended_actions_preserve_the_source_code() -> None:
    """Every descended vertex action of the compact all-pairs route is an automorphism of the source code."""
    sx, sz = steane()
    result = find_embedded_automorphisms({"hx": sx, "hz": sz}, embedding=EmbeddingSpec.all_weight_2(7), threads=1)
    assert result.method == "compact_all_pairs_vertex_group" and result.original_generators
    zeros = np.zeros_like
    base = np.vstack([np.hstack([sx, zeros(sx)]), np.hstack([zeros(sz), sz])])
    assert all(_preserves_rowspace(base, base.astype(np.int64) @ us) for us in result.original_generators)
    assert result.original_order_exact is True


def test_analytic_compact_feeds_state_their_complete_scope() -> None:
    """A universal code's analytic feed carries the evidence of its whole group."""
    zero = np.zeros((0, 2), dtype=np.int8)
    result = find_embedded_automorphisms({"hx": zero, "hz": zero}, embedding=EmbeddingSpec.all_weight_2(2), threads=1)
    scopes = {result.feed_completeness[side]["desauto_result_scope"] for side in ("x", "z")}
    assert scopes == {"complete-code-automorphism-group"}


def test_rowspace_context_preservation_matches_the_certification_check() -> None:
    from _code_fixtures import permutation_preserves_rowspace

    from autkit.quantum.all_pairs_embedding import _rowspace_membership_context

    sx, sz = steane()
    rng = np.random.default_rng(3)
    outcomes: set[bool] = set()
    for rows in (*all_pairs_css_invariants(sx, sz), np.zeros((2, 8), dtype=np.int8)):
        context = _rowspace_membership_context(rows)
        degree = int(rows.shape[1])
        perms = np.vstack([np.arange(degree), np.arange(degree)[::-1], *(rng.permutation(degree) for _ in range(40))])
        expected = [permutation_preserves_rowspace(rows, perm) for perm in perms]
        assert context.preserved(perms.astype(np.int64)).tolist() == expected
        outcomes.update(expected)
    assert outcomes == {True, False}  # preserving and non-preserving permutations both occur


def test_embedding_spec_owns_its_matrix_so_a_view_parent_cannot_change_it() -> None:
    """The all-pairs classification and hash describe a matrix the caller can no longer change."""
    parent = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [0, 0, 0]], dtype=np.int8)
    spec = EmbeddingSpec(matrix=parent[:3])
    identity = (spec.is_complete_graph_all_pairs(), spec.semantic_hash, hash(spec))
    parent[0] = [1, 0, 0]
    np.testing.assert_array_equal(spec.matrix, [[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    fresh = EmbeddingSpec(matrix=spec.matrix.copy())
    assert identity == (fresh.is_complete_graph_all_pairs(), fresh.semantic_hash, hash(fresh)) == (True, *identity[1:])


def _identity(spec: EmbeddingSpec) -> tuple[object, ...]:
    return spec.is_complete_graph_all_pairs(), spec.semantic_hash, hash(spec), spec == EmbeddingSpec.all_weight_2(3)


def test_embedding_spec_identity_follows_changes_made_through_its_exposed_matrix() -> None:
    """A reshaped or re-enabled-and-written matrix is classified as what it now is, not as it was."""
    import warnings

    complete = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.int8)
    reshaped = EmbeddingSpec(matrix=complete.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # NumPy 2.5 deprecates shape assignment
        reshaped.matrix.shape = (1, 9)
    assert _identity(reshaped) == _identity(EmbeddingSpec(matrix=reshaped.matrix.copy()))
    assert reshaped.is_complete_graph_all_pairs() is False

    rewritten = EmbeddingSpec(matrix=complete.copy())
    rewritten.matrix.setflags(write=True)
    rewritten.matrix[0] = [1, 0, 1]
    assert _identity(rewritten) == _identity(EmbeddingSpec(matrix=rewritten.matrix.copy()))
    assert rewritten.is_complete_graph_all_pairs() is False


def test_the_embedded_route_forwards_the_search_controls(monkeypatch) -> None:
    """Every classical search of the permutation route gets the facade's search controls."""
    from autkit import find_code_automorphisms

    calls = []
    real = embedded_aut.classical_automorphism_search

    def spy(rows, **kwargs):
        calls.append(kwargs)
        return real(rows, **kwargs)

    monkeypatch.setattr(embedded_aut, "classical_automorphism_search", spy)
    hx, hz = steane()
    result = find_code_automorphisms(
        (hx, hz),
        kind="embedded",
        embedding=EmbeddingSpec.custom(np.zeros((0, 7), dtype=np.int8)),
        low_weight_params={"saturationTarget": 0.01},
        stab_target=5,
        low_weight_class_count=1,
        threads=1,
    )
    assert result["status"] == "ok" and result["automorphisms"]["order"] == "168"
    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["random_ge_params"] == {"saturationTarget": 0.01}
        assert (kwargs["stab_target"], kwargs["low_weight_class_count"]) == (5, 1)
    assert result["engine"]["options"]["low_weight_params"] == {"saturationTarget": 0.01}


def test_a_saturation_stop_ends_the_embedded_permutation_searches() -> None:
    """Above the enumeration rank the side searches stop at saturation, not at the call's time cutoff."""
    import time

    from autkit import find_code_automorphisms

    code = repo_code("bivariate_bicycle/n72_k12")
    started = time.perf_counter()
    result = find_code_automorphisms(
        (code["hx"], code["hz"]),
        kind="embedded",
        embedding=EmbeddingSpec.custom(np.zeros((0, 72), dtype=np.int8)),
        low_weight_params={"saturationTarget": 0.01},
        threads=2,
        timeout_sec=120,
    )
    assert result["status"] == "ok" and result["automorphisms"]["order"] == "432"
    assert time.perf_counter() - started < 30


def test_embedded_search_controls_are_validated() -> None:
    with pytest.raises(ValueError, match="set with low_weight_method='none'"):
        find_embedded_automorphisms(
            dict(zip(("hx", "hz"), steane(), strict=True)),
            embedding=EmbeddingSpec.custom(np.zeros((0, 7), dtype=np.int8)),
            low_weight_method="none",
            stab_target=3,
        )


@pytest.mark.parametrize(
    ("controls", "match"),
    [
        ({"trials": 1.5}, "trials"),
        ({"low_weight_class_count": -1}, "low_weight_class_count"),
        ({"low_weight_params": {"saturationMinHits": 0}}, "saturationMinHits"),
        ({"low_weight_method": "stern", "low_weight_params": {"p1": -1}}, "p1"),
    ],
)
def test_embedded_search_controls_are_validated_before_any_shortcut(controls: dict, match: str) -> None:
    # [[4,2,2]] with an empty embedding takes an analytical route that never searches: the controls are checked first.
    with pytest.raises(ValueError, match=match):
        find_embedded_automorphisms(
            {"hx": [[1, 1, 1, 1]], "hz": [[1, 1, 1, 1]]},
            embedding=EmbeddingSpec.custom(np.zeros((0, 4), dtype=np.int8)),
            **controls,
        )
