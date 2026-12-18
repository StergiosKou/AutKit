"""The minimal codewords of certified classes, and the exact stage on them (`autkit.automorphism.minimal_words`)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from _code_fixtures import corpus, hamming_parity, repo_code, steane

import autkit
from autkit._linalg.gf2_rref import gf2_rank, gf2_rref_basis
from autkit._linalg.packing import PackedRows
from autkit.automorphism.minimal_words import minimal_mask, minimal_rank_building_feed
from autkit.quantum.css_code import gf2_kernel_basis


def _codewords(basis: np.ndarray) -> np.ndarray:
    """Every nonzero codeword of the rowspace of independent `basis` rows."""
    coefficients = np.array(list(itertools.product((0, 1), repeat=len(basis)))[1:], dtype=np.int64)
    return ((coefficients @ basis.astype(np.int64)) % 2).astype(np.uint8)


def _brute_minimal(words: np.ndarray) -> np.ndarray:
    """A word is minimal when no other nonzero codeword's support lies strictly inside its own."""
    supports = words.astype(bool)
    inside = (supports[:, None, :] & ~supports[None, :, :]).any(axis=2)  # inside[i, j]: i has a column outside j
    strictly = ~inside & (supports.sum(axis=1)[:, None] < supports.sum(axis=1)[None, :])
    return ~strictly.any(axis=0)


def _tripled(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    zx, zz = np.zeros_like(hx), np.zeros_like(hz)
    return np.vstack([np.hstack([hx, zx, hx]), np.hstack([zz, hz, hz])]).astype(np.uint8)


def _codes() -> dict[str, np.ndarray]:
    sx, sz = steane()
    rng = np.random.default_rng(3)
    return {
        "hamming-7-4": gf2_kernel_basis(hamming_parity(3), width=7),
        "golay-24-12": repo_code("eqr/n24_k12_d8")["h"],
        "random-14-7": (rng.random((7, 14)) < 0.4).astype(np.uint8),
        "steane-tripled": _tripled(np.asarray(sx), np.asarray(sz)),
        "four-two-two-tripled": _tripled(np.ones((1, 4), np.uint8), np.ones((1, 4), np.uint8)),
    }


@pytest.mark.parametrize("name", list(_codes()))
def test_the_rank_test_finds_the_minimal_words_by_enumeration(name: str) -> None:
    code = np.asarray(_codes()[name], dtype=np.uint8)
    basis = np.asarray(gf2_rref_basis(code.astype(np.int8))[0], dtype=np.uint8)
    words = _codewords(basis)
    parity = np.asarray(gf2_kernel_basis(basis, width=basis.shape[1]), dtype=np.uint8)
    assert np.array_equal(minimal_mask(PackedRows.from_dense(words), parity), _brute_minimal(words))


@pytest.mark.parametrize("name", list(_codes()))
def test_the_feed_is_the_minimal_words_of_the_rank_building_classes(name: str) -> None:
    code = np.asarray(_codes()[name], dtype=np.uint8)
    basis = np.asarray(gf2_rref_basis(code.astype(np.int8))[0], dtype=np.uint8)
    words = _codewords(basis)
    weights = words.sum(axis=1)
    reduced = minimal_rank_building_feed(PackedRows.from_dense(words), basis, class_weights=weights)
    assert reduced is not None
    feed, disclosure = reduced
    dense = feed.dense()
    minimal = _brute_minimal(words)
    expected, rank, kept = [], 0, []
    for weight in sorted(set(weights[minimal].tolist())):
        members = words[minimal & (weights == weight)]
        grown = gf2_rank(np.vstack([*expected, members])) if expected else gf2_rank(members)
        if grown > rank:
            expected.append(members)
            kept.append(weight)
            rank = grown
        if rank == len(basis):
            break
    assert disclosure["fed_classes"] == kept
    assert {row.tobytes() for row in dense.astype(np.uint8)} == {row.tobytes() for row in np.vstack(expected)}
    assert gf2_rank(dense) == len(basis)


def test_the_certified_exact_stage_runs_on_the_minimal_words() -> None:
    # Hyperbolic surface [[96,10]]: BZ certifies classes whose non-minimal words the exact stage does not need.
    code = corpus("hyperbolic/surface_n96_k10")
    hx, hz = np.asarray(code["hx"], dtype=np.uint8), np.asarray(code["hz"], dtype=np.uint8)
    result = autkit.find_code_automorphisms({"hx": hx, "hz": hz}, kind="css", threads=2)
    whole = autkit.find_code_automorphisms(
        {"hx": hx, "hz": hz}, kind="css", threads=2, engine_options={"certify": False}, timeout_sec=120
    )
    feed = result["raw"].get("minimal_word_feed")
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order"] == whole["automorphisms"]["order"]
    assert feed is not None and feed["fed_rows"] < feed["certified_rows"]


def test_a_failing_reduction_leaves_the_certified_classes_as_the_feed(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import minimal_words

    # The [[96,10]] surface code reaches the reduction (see the test above).
    code = corpus("hyperbolic/surface_n96_k10")
    css = {"hx": np.asarray(code["hx"], dtype=np.uint8), "hz": np.asarray(code["hz"], dtype=np.uint8)}
    reduced = autkit.find_code_automorphisms(css, kind="css", threads=2)
    assert reduced["raw"]["minimal_word_feed"]["applied"] is True

    def out_of_memory(*_args: object, **_kwargs: object) -> None:
        raise MemoryError("the reduction's working copies do not fit")

    monkeypatch.setattr(minimal_words, "minimal_rank_building_feed", out_of_memory)
    kept = autkit.find_code_automorphisms(css, kind="css", threads=2)
    assert kept["status"] == "ok" and kept["raw"]["minimal_word_feed"]["applied"] is False
    assert kept["automorphisms"]["order"] == reduced["automorphisms"]["order"]
    assert kept["automorphisms"]["group_scope"] == reduced["automorphisms"]["group_scope"]


def test_a_feed_of_rank_rows_builds_no_parity_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import minimal_words, search_pipeline

    class Reduced(Exception):
        pass

    def no_reduction(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a feed of rank rows was reduced")

    real = search_pipeline._minimal_certified_feed

    def stop_after(plan, invariants):
        real(plan, invariants)
        raise Reduced  # the exact stage on S_4096 is not this test's business

    monkeypatch.setattr(minimal_words, "minimal_rank_building_feed", no_reduction)
    monkeypatch.setattr(search_pipeline, "_minimal_certified_feed", stop_after)
    # A repetition word, certified by BZ: its one row is the whole feed, and its dense parity checks would be
    # 4095 x 4096.
    with pytest.raises(Reduced):
        autkit.find_code_automorphisms(
            np.ones((1, 4096), dtype=np.int8), kind="classical", low_weight_method="bz", threads=1
        )


def test_the_rank_batches_fit_the_bytes_they_are_given() -> None:
    from autkit.automorphism.minimal_words import _BATCH_ROWS, _batch_rows

    assert _batch_rows(64, 1024, 16, 0) == 1  # nothing to spare: one row at a time
    rows = _batch_rows(64, 1024, 16, 1 << 20)
    assert 1 <= rows < _BATCH_ROWS and rows * (2 * 1024 + 8 * 64 + 8 * 64 * 16) <= 1 << 20
    assert _batch_rows(3, 7, 1, 1 << 40) == _BATCH_ROWS


def test_the_rank_test_stops_at_the_call_deadline(clock) -> None:
    from autkit.automorphism.minimal_words import _batched_rank
    from autkit.runtime.deadline import DeadlineExceeded, call_deadline

    vectors = np.random.default_rng(1).integers(0, 1 << 62, (8, 40, 2), dtype=np.uint64)
    with call_deadline(1.0):
        clock.advance(2.0)
        with pytest.raises(DeadlineExceeded):
            _batched_rank(vectors)
