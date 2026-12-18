"""BZ on the CSS sides of a tripled stabilizer group."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from _code_fixtures import repo_code

import autkit
from autkit._linalg.gf2_rref import gf2_rref_basis
from autkit._linalg.packing import PackedRows
from autkit.automorphism import css_bz
from autkit.automorphism.css_bz import CSS_BZ_PROOF, css_bz_attempt, mixed_pairs, verify_css_bz_certificate
from autkit.low_weight.symplectic_representation import lift_symplectic_rows_to_tripled
from autkit.low_weight.weight_count import weight_distribution
from autkit.quantum.css_code import gf2_kernel_basis


def _random_css(seed: int, n: int, a: int, b: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hx = rng.integers(0, 2, (a, n), dtype=np.int8)
    dual = np.asarray(gf2_kernel_basis(np.asarray(gf2_rref_basis(hx)[0], dtype=np.int8), width=n), dtype=np.int8)
    hz = (rng.integers(0, 2, (b, int(dual.shape[0])), dtype=np.int64) @ dual % 2).astype(np.int8)
    symplectic = np.vstack([np.hstack([hx, np.zeros_like(hx)]), np.hstack([np.zeros_like(hz), hz])])
    return np.asarray(lift_symplectic_rows_to_tripled(symplectic), dtype=np.int8)


@pytest.mark.parametrize("seed", range(6))
def test_paired_sides_are_every_element_up_to_the_frontier(seed: int) -> None:
    tripled = _random_css(seed, n=int(np.random.default_rng(seed).integers(8, 16)), a=5, b=5)
    payload, rows, disclosure = css_bz_attempt(tripled, threads=2, memory_budget_mb=0, seconds=0.0)
    assert payload is not None and rows is not None, disclosure
    weight = int(disclosure["weight"])
    # Every element of Pauli weight 1..W, from the walk of the whole stabilizer group.
    walk = weight_distribution(
        tripled, metric="tripled", allow_dual=False, collect_weight=weight, max_collect_rows=1 << 20
    )
    assert walk.rows is not None
    assert {row.tobytes() for row in rows.words} == {row.tobytes() for row in walk.rows.words}
    basis = np.asarray(gf2_rref_basis(tripled)[0], dtype=np.int8)
    assert verify_css_bz_certificate(basis, payload["css_bz_certificate"], rows) == (True, None)


def _sparse_words(rng: np.random.Generator, count: int, cols: int, heaviest: int) -> PackedRows:
    dense = np.zeros((count, cols), dtype=np.uint8)
    for row in dense[1:]:  # the first word stays zero
        row[rng.choice(cols, size=int(rng.integers(1, heaviest + 1)), replace=False)] = 1
    return PackedRows.from_dense(dense)


@pytest.mark.parametrize("seed", range(8))
def test_the_column_index_keeps_exactly_the_pairs_within_the_weight(seed: int) -> None:
    """Every pair, tested densely, against the column index: the same pairs, in row-major order, in blocks too."""
    rng = np.random.default_rng(seed)
    cols = int(rng.integers(8, 90))
    heaviest = int(rng.integers(1, 9))
    x_rows = _sparse_words(rng, int(rng.integers(1, 60)), cols, heaviest)
    z_rows = _sparse_words(rng, int(rng.integers(1, 60)), cols, heaviest)
    weight = int(rng.integers(1, 2 * heaviest + 1))
    union = (x_rows.dense()[:, None, :] | z_rows.dense()[None, :, :]).sum(axis=2)
    expected = np.nonzero(union <= weight)
    found = mixed_pairs(x_rows, z_rows, weight)
    assert all(np.array_equal(a, b) and a.dtype == np.int64 for a, b in zip(found, expected, strict=True))
    # A budget that just holds the kept pairs splits the pairing into blocks of a few words.
    need = (len(x_rows) + len(z_rows)) * css_bz._row_bytes(cols) + len(expected[0]) * (16 + css_bz._row_bytes(cols))
    blocked = mixed_pairs(x_rows, z_rows, weight, max_bytes=need)
    assert all(np.array_equal(a, b) for a, b in zip(blocked, expected, strict=True))
    if len(expected[0]):
        with pytest.raises(MemoryError):
            mixed_pairs(x_rows, z_rows, weight, max_bytes=need - 1)


@pytest.mark.parametrize("dense", [True, False])
def test_the_pairing_holds_its_budget_and_stops_before_its_work(dense: bool) -> None:
    """Heavy words that share every other column take the packed test, light ones the column index; both stay within
    the budget, and an expired deadline or an empty side refuses as the packed test always did."""
    import time
    import tracemalloc

    cols, count = 512, 64
    x_dense, z_dense = np.zeros((count, cols), dtype=np.uint8), np.zeros((count, cols), dtype=np.uint8)
    for row in range(count):
        if dense:
            x_dense[row, :256], z_dense[row, 256:] = 1, 1
            x_dense[row, 2 * row : 2 * row + 2], z_dense[row, 256 + 2 * row : 256 + 2 * row + 2] = 0, 0
        else:
            x_dense[row, [row, row + 1]], z_dense[row, [row + 1, row + 2]] = 1, 1
    x_rows, z_rows = PackedRows.from_dense(x_dense), PackedRows.from_dense(z_dense)
    weight = 254 if dense else 3
    budget = 484352 if dense else 1 << 21
    tracemalloc.start()
    found = mixed_pairs(x_rows, z_rows, weight, max_bytes=budget)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    union = (x_dense[:, None, :] | z_dense[None, :, :]).sum(axis=2)
    assert all(np.array_equal(a, b) for a, b in zip(found, np.nonzero(union <= weight), strict=True))
    assert peak <= budget
    with pytest.raises(TimeoutError):
        mixed_pairs(x_rows, z_rows, weight, deadline=time.monotonic() - 1.0)
    empty = PackedRows.from_dense(np.zeros((0, cols), dtype=np.uint8))
    with pytest.raises(MemoryError):
        mixed_pairs(x_rows, empty, weight, max_bytes=0)
    with pytest.raises(TimeoutError):
        mixed_pairs(x_rows, empty, weight, deadline=time.monotonic() - 1.0)


def test_the_column_index_pairs_across_several_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget that admits the column index but holds only part of its counts at once: several indexed blocks, the
    same pairs as every pair tested densely; and a deadline that passes while the index is built stops the first
    block."""
    from types import SimpleNamespace

    cols = count = 128
    rows = PackedRows.from_dense(np.eye(count, cols, dtype=np.uint8))
    index = css_bz._index_bytes(count, count, cols, count, count)
    row_cost = css_bz._PAIR_COUNT_BYTES * count + css_bz._CANDIDATE_BYTES
    block_bytes = 2 * index
    # The index fits half a block, and what it leaves holds fewer than all the rows.
    assert index <= block_bytes // 2 and block_bytes - index < count * row_cost <= css_bz._PAIR_BLOCK_BYTES
    found = mixed_pairs(rows, rows, 1, max_bytes=4 * block_bytes)
    assert all(np.array_equal(a, b) for a, b in zip(found, (np.arange(count), np.arange(count)), strict=True))
    clock = iter([0.0, 10.0, 10.0])
    monkeypatch.setattr(css_bz, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(TimeoutError):
        mixed_pairs(rows, rows, 1, deadline=5.0)


@pytest.mark.parametrize(("cols", "density", "weight", "packed"), [(60, 0.3, 20, True), (200, 0.015, 6, False)])
def test_dense_short_words_take_the_packed_test(
    monkeypatch: pytest.MonkeyPatch, cols: int, density: float, weight: int, packed: bool
) -> None:
    """Dense short words share so many columns that the index would form several times more pairs than the packed
    test reads words, and take the packed test; sparse long words take the index. Both give the dense pairs."""
    rng = np.random.default_rng(3)
    x_dense = (rng.random((600, cols)) < density).astype(np.uint8)
    z_dense = (rng.random((600, cols)) < density).astype(np.uint8)
    calls: list[int] = []
    pauli = css_bz._pauli
    monkeypatch.setattr(css_bz, "_pauli", lambda *args: (calls.append(1), pauli(*args))[1])
    found = mixed_pairs(PackedRows.from_dense(x_dense), PackedRows.from_dense(z_dense), weight)
    union = (x_dense[:, None, :] | z_dense[None, :, :]).sum(axis=2)
    assert all(np.array_equal(a, b) for a, b in zip(found, np.nonzero(union <= weight), strict=True))
    assert bool(calls) is packed


def test_the_verifier_rejects_tampered_classes() -> None:
    tripled = _random_css(9, n=14, a=5, b=5)
    payload, rows, _disclosure = css_bz_attempt(tripled, threads=1, memory_budget_mb=0, seconds=0.0)
    assert payload is not None and rows is not None
    basis = np.asarray(gf2_rref_basis(tripled)[0], dtype=np.int8)
    certificate = payload["css_bz_certificate"]
    dropped = rows[1:]
    assert verify_css_bz_certificate(basis, certificate, dropped)[0] is False
    lower = copy.deepcopy(certificate)
    lower["weight"] = int(certificate["weight"]) + 1  # claims a heavier frontier than the sides certify
    assert verify_css_bz_certificate(basis, lower, rows)[0] is False
    non_css = np.asarray(lift_symplectic_rows_to_tripled(np.random.default_rng(1).integers(0, 2, (6, 28))), np.int8)
    non_css_basis = np.asarray(gf2_rref_basis(non_css)[0], dtype=np.int8)
    assert verify_css_bz_certificate(non_css_basis, certificate, rows)[0] is False


def test_non_css_groups_are_left_to_the_other_certificates() -> None:
    non_css = np.asarray(lift_symplectic_rows_to_tripled(np.random.default_rng(2).integers(0, 2, (6, 28))), np.int8)
    payload, rows, disclosure = css_bz_attempt(non_css, threads=1, memory_budget_mb=0, seconds=0.0)
    assert payload is None and rows is None and disclosure["applied"] is False


def test_css_bz_certifies_the_local_clifford_group() -> None:
    code = repo_code("tanner/n144_k2")
    result = autkit.find_code_automorphisms((code["hx"], code["hz"]), kind="css", threads=2, timeout_sec=60)
    block = result["automorphisms"]
    assert block["group_scope"] == "full-code-group"
    assert block["certificate"]["invariant_completeness_proof"] == CSS_BZ_PROOF
    assert block["order"] == "4"
    off = autkit.find_code_automorphisms(
        (code["hx"], code["hz"]),
        kind="css",
        threads=2,
        timeout_sec=60,
        low_weight_timeout_sec=2,
        engine_options={"css_bz": False},
    )
    assert off["automorphisms"]["certificate"]["invariant_completeness_proof"] != CSS_BZ_PROOF
    assert int(off["automorphisms"]["order"]) <= 4


def test_css_bz_matches_the_enumerated_group_on_small_codes() -> None:
    tripled = _random_css(4, n=12, a=4, b=5)
    symplectic = np.asarray(tripled[:, :24], dtype=np.int8)
    reference = autkit.find_code_automorphisms(symplectic, kind="qpcm", threads=1)
    assert reference["automorphisms"]["group_scope"] == "full-code-group"
    payload, rows, _ = css_bz_attempt(tripled, threads=1, memory_budget_mb=0, seconds=0.0)
    assert payload is not None and rows is not None
    supplied = autkit.find_code_automorphisms(symplectic, kind="qpcm", vectors=PackedRows(rows.words, 36).dense())
    assert supplied["automorphisms"]["order"] == reference["automorphisms"]["order"]


@pytest.mark.parametrize("timeout_sec", [None, 60.0])
def test_certified_classes_are_solved_at_once_without_the_sampler(monkeypatch: pytest.MonkeyPatch, timeout_sec) -> None:
    # Certified classes go straight to the exact stage, with or without a timer: the sampler never runs.
    del monkeypatch
    code = repo_code("tanner/n144_k2")
    result = autkit.find_code_automorphisms((code["hx"], code["hz"]), kind="css", threads=2, timeout_sec=timeout_sec)
    assert result["status"] == "ok"
    attempt = result["raw"]["bz_first"]
    assert attempt["certified"] is True and "certified_solve" not in attempt
    assert result["raw"].get("low_weight_trials_done", 0) == 0  # no sampler ran after the certified attempt
    assert result["automorphisms"]["group_scope"] == "full-code-group"


def test_a_failing_certified_solve_leaves_the_sampler_result(monkeypatch: pytest.MonkeyPatch) -> None:
    # The certified solve is optional: when it fails, the sampler's own exact stage decides.
    from autkit.automorphism import search_pipeline

    def failing(*_args: object, **_kwargs: object) -> dict:
        raise RuntimeError("failed while writing Cayley matrix: No space left on device")

    monkeypatch.setattr(search_pipeline, "_bz_generated_payload", failing)
    code = repo_code("tanner/n144_k2")
    result = autkit.find_code_automorphisms(
        (code["hx"], code["hz"]), kind="css", threads=2, timeout_sec=60, low_weight_timeout_sec=2
    )
    assert result["status"] == "ok" and result["automorphisms"]["order"] is not None
    assert "No space left" in result["raw"]["bz_first"]["certified_solve_error"]


def test_the_css_certificate_reports_the_stabilizer_rank_with_repeated_rows() -> None:
    side = np.hstack([np.eye(12, dtype=np.uint8)] * 2)
    hx = np.vstack([side, side[:1]])
    result = autkit.find_code_automorphisms((hx, side), kind="css", threads=1, timeout_sec=60, decompose=False)
    assert result["raw"]["rank"] == 24
