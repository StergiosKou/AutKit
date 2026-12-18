"""What a timed-out call returns (docs/guide.md, "What a timed-out call returns").

A timer cuts the stage it reaches; the call returns the verified group it has, uncertified, never as the
full code group.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest

import autkit

SAMPLERS = {
    "random-ge": ("random-ge", None),
    "ge-cc": ("random-ge", {"geUpdate": "cc1"}),
    "stern": ("stern", None),
    "stern-cc": ("stern", {"geUpdate": "cc1"}),
}


@functools.cache
def _random_code() -> np.ndarray:
    # A random [300, 150] binary code: its lightest classes hold millions of words, so no stop but the timer ends a
    # search on it.
    return (np.random.default_rng(7).random((150, 300)) < 0.5).astype(np.uint8)


def _block(raw: dict) -> dict:
    return raw.get("low_weight") if isinstance(raw.get("low_weight"), dict) else raw


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("lane", list(SAMPLERS))
def test_a_cut_sampler_feeds_its_rows_to_the_exact_stage(lane: str, threads: int) -> None:
    method, params = SAMPLERS[lane]
    result = autkit.find_code_automorphisms(
        _random_code(),
        kind="classical",
        low_weight_method=method,
        low_weight_params=params,
        threads=threads,
        timeout_sec=60.0,
        low_weight_timeout_sec=0.3,
        engine_options={"certify": False},
    )
    raw = result["raw"]
    block = _block(raw)
    assert result["status"] == "ok"
    assert block["low_weight_stop_reason"] == "timeout"
    for key in ("incomplete_estimate", "coupon_estimate", "missing_estimate"):
        value = float(block[key])
        assert math.isfinite(value) or value == math.inf, (key, value)
    assert "saturation_classes" in block
    assert int(block["low_weight_trials_done"]) > 0
    assert int(block["rank_frontier_weight"]) > 0
    assert raw["method"] == "external-vectors+desauto"  # the exact stage ran on the retained rows
    group = result["automorphisms"]
    assert group["order"] is not None and group["validated"] is True
    assert group["group_scope"] == "uncertified"
    # The call finished, so its status is ok; the warning says its classes were cut short.
    cut = [text for text in result["warnings"] if "ended at its cutoff" in text]
    assert len(cut) == 1 and "low_weight_timeout_sec" in cut[0] and "lower bound" in cut[0]


def test_a_search_that_reaches_its_stop_carries_no_cutoff_warning() -> None:
    hamming = np.array(
        [[1, 0, 0, 0, 0, 1, 1, 1], [0, 1, 0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 1, 0]],
        dtype=np.uint8,
    )
    result = autkit.find_code_automorphisms(
        np.kron(np.eye(8, dtype=np.uint8), hamming),
        kind="classical",
        decompose=False,
        threads=2,
        low_weight_timeout_sec=60.0,
        engine_options={"certify": False},
    )
    assert result["raw"]["low_weight_stop_reason"] == "saturated"
    assert not [text for text in result["warnings"] if "cutoff" in text]


def test_a_cut_exact_stage_returns_the_verified_seed_group() -> None:
    # The group of [I30|I30] (order 2^30 * 30!) does not split once decomposition is off, and a capped sampler leaves
    # Desauto a search that only the timer ends: the call returns the defining-row group, computed in the reserve.
    matrix = np.tile(np.eye(30, dtype=np.int8), (1, 2))
    result = autkit.find_code_automorphisms(
        matrix, kind="classical", decompose=False, trials=1, max_vectors=1, threads=2, timeout_sec=4.0
    )
    group = result["automorphisms"]
    assert result["status"] == "timeout"
    assert group["order"] == str(2**30 * math.factorial(30))
    assert group["group_scope"] == "uncertified"
    assert result["raw"]["order_basis"] == "timeout-defining-rows"


def test_the_huge_direct_sum_finishes_by_decomposition() -> None:
    matrix = np.tile(np.eye(30, dtype=np.int8), (1, 2))
    result = autkit.find_code_automorphisms(matrix, kind="classical", threads=2)
    group = result["automorphisms"]
    assert result["status"] == "ok"
    assert group["order"] == str(2**30 * math.factorial(30))
    assert group["group_scope"] == "full-code-group"
    assert result["raw"]["direct_sum"]["applied"] is True
    assert result["raw"]["low_weight_stop_reason"] == "exhaustive-rowspace"  # the components' stop, at the top level


# Aut(<111>) is S3, of order 6 with two generators; fixing the supplied row 100 leaves order 2.
_REPETITION = np.array([[1, 1, 1]], dtype=np.int8)


def _cut_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Desauto search stops at the deadline, as a cut exact stage does."""
    from autkit.automorphism import search_pipeline
    from autkit.runtime.deadline import DeadlineExceeded

    real = search_pipeline._find_automorphisms_impl

    def cut(*args: object, **kwargs: object) -> object:
        if kwargs.get("backend") == "none":
            return real(*args, **kwargs)  # the defining-row seed's own search, on the graph route
        raise DeadlineExceeded("the search was cut")

    monkeypatch.setattr(search_pipeline, "_find_automorphisms_impl", cut)


def test_a_cut_search_on_supplied_rows_returns_no_defining_row_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    supplied = np.array([[1, 0, 0]], dtype=np.int8)
    whole = autkit.find_code_automorphisms(_REPETITION, kind="classical", vectors=supplied, threads=1)
    assert whole["automorphisms"]["order"] == "2"
    _cut_search(monkeypatch)
    cut = autkit.find_code_automorphisms(_REPETITION, kind="classical", vectors=supplied, threads=1, timeout_sec=30)
    # The defining-row seed (order 6) need not keep the supplied rows, so a cut call names no group.
    assert cut["status"] == "timeout" and cut["automorphisms"]["order"] is None


def test_exact_withholds_the_group_of_a_cut_search(monkeypatch: pytest.MonkeyPatch) -> None:
    _cut_search(monkeypatch)
    loose = autkit.find_code_automorphisms(_REPETITION, kind="classical", threads=1, timeout_sec=30)
    exact = autkit.find_code_automorphisms(_REPETITION, kind="classical", threads=1, timeout_sec=30, exact=True)
    assert loose["status"] == exact["status"] == "timeout"
    assert loose["automorphisms"]["order"] == "6"  # the defining-row seed, a subgroup
    block = exact["automorphisms"]
    assert block["order"] is None and block["generators"] == [] and block["exact_withheld_order"] == "6"
    assert "timeout_group" not in exact["raw"] and exact["raw"].get("order") is None


def test_a_deadline_during_publication_keeps_the_generator_cap_marked(monkeypatch, clock) -> None:
    from autkit import api

    real = api._add_digest
    calls: list[int] = []

    def late(result):
        if not calls:
            clock.advance(60.0)  # the deadline passes while the first result is published
        calls.append(1)
        return real(result)

    monkeypatch.setattr(api, "_add_digest", late)
    result = autkit.find_code_automorphisms(_REPETITION, kind="classical", threads=1, timeout_sec=30, max_generators=1)
    raw = result["raw"]
    assert result["status"] == "timeout" and result["automorphisms"]["order"] == "6"
    # One generator of the two the order rests on is returned: the list says it was cut.
    assert len(result["automorphisms"]["generators"]) == 1
    assert raw["generators_truncated"] is True and raw["generators_found"] == 2


def test_a_timed_call_takes_scipy_sparse_input() -> None:
    sparse = pytest.importorskip("scipy.sparse")
    matrix = sparse.csr_matrix(np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8))
    untimed = autkit.find_code_automorphisms(matrix, kind="classical", threads=1)
    timed = autkit.find_code_automorphisms(matrix, kind="classical", threads=1, timeout_sec=30)
    assert timed["status"] == untimed["status"] == "ok"
    assert timed["automorphisms"]["order"] == untimed["automorphisms"]["order"] == "8"
