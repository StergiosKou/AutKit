"""A search whose heavier classes are incomplete keeps the group its saturated classes give."""

from __future__ import annotations

import math

import numpy as np
import pytest

import autkit
from autkit._linalg.gf2_rref import gf2_rref_basis
from autkit.automorphism.certification import _annotate_desauto_invariant_scope
from autkit.automorphism.seed_join import SEED_JOIN_SCOPE, join_saturated_classes, saturated_weights

HAMMING_7_4 = np.array(
    [[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8
)
HAMMING_8_4 = np.array(
    [[1, 0, 0, 0, 0, 1, 1, 1], [0, 1, 0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 1, 0]],
    dtype=np.uint8,
)


def _counts(hits: int, distinct: int, below: int = 0, truncated: bool = False) -> dict[str, object]:
    return {"hits": hits, "distinct": distinct, "below_min_hits": below, "truncated": truncated}


def _search(classes: dict[int, dict[str, object]], target: float = 0.005) -> dict[str, object]:
    return {"saturation_target": target, "saturation_classes": {str(w): c for w, c in classes.items()}}


def test_the_saturated_classes_are_the_lightest_that_pass_the_stop() -> None:
    saturated = _counts(400, 7)
    assert saturated_weights(_search({3: saturated, 4: _counts(500, 7)})) == [3, 4]
    # A class with a row short of its hits ends the prefix, and so does every heavier class.
    assert saturated_weights(_search({3: saturated, 4: _counts(500, 7, below=1), 5: _counts(900, 3)})) == [3]
    # So does a class cut by a row cap, one whose every hit was new, and one whose statistic is above the target.
    assert saturated_weights(_search({3: _counts(400, 7, truncated=True)})) == []
    assert saturated_weights(_search({3: _counts(7, 7)})) == []
    assert saturated_weights(_search({3: _counts(20, 7)})) == []
    # The statistic is summed over the prefix, as the stop sums it.
    one = (7 + 1) * (7 / 8) ** 60
    assert one < 0.005 < 2 * one
    assert saturated_weights(_search({3: _counts(60, 7), 4: _counts(60, 7)})) == [3]
    # No stop, no saturated class.
    assert saturated_weights({"saturation_classes": {"3": saturated}}) == []
    assert saturated_weights(_search({3: saturated}, target=0.0)) == []
    assert saturated_weights({}) == []


def _words(code: np.ndarray) -> np.ndarray:
    k = code.shape[0]
    messages = (np.arange(1, 1 << k)[:, None] >> np.arange(k)) & 1
    return (messages @ code % 2).astype(np.uint8)


def _searched(code: np.ndarray, rows: np.ndarray) -> dict[str, object]:
    """The engine's account of the group that preserves `rows` and the code."""
    result = autkit.find_code_automorphisms(code, kind="classical", vectors=rows, threads=2)
    group = result["automorphisms"]
    assert group["validated"] is True
    return {
        "status": "ok",
        "order": group["order"],
        "generators": group["generators"],
        "validated_result": True,
        "returned_generator_order_exact": True,
        "generators_truncated": False,
        "exact_backend": True,
        "desauto_result_scope": "stabilizer_of_supplied_invariant_rows",
    }


def _join(code: np.ndarray, payload: dict[str, object], search: dict[str, object], rows: np.ndarray, **options):
    basis, pivots = gf2_rref_basis(code)
    return join_saturated_classes(
        payload, search, rows, code, tb=1, basis=basis, pivots=pivots, max_bytes=1 << 20, threads=2, **options
    )


def test_a_complete_light_class_restores_the_group_an_incomplete_heavier_one_broke() -> None:
    words = _words(HAMMING_7_4)
    weights = words.sum(axis=1)
    light, heavy = words[weights == 3], words[weights == 4]
    assert (len(light), len(heavy)) == (7, 7)
    feed = np.vstack([light, heavy[:6]])  # one word of weight 4 was never found
    payload = _searched(HAMMING_7_4, feed)
    assert int(payload["order"]) == 24  # the stabilizer of the missing word in the group of order 168
    search = _search({3: _counts(400, 7), 4: _counts(6, 6, below=6)})
    _join(HAMMING_7_4, payload, search, feed)
    record = payload["saturated_classes_join"]
    assert (record["status"], record["weights"], record["rows"]) == ("joined", [3], 7)
    assert (record["search_order"], record["stabilizer_order"], record["joined_order"]) == ("24", "168", "168")
    assert record["generators_preserving_code"] == record["stabilizer_generators"]
    assert int(payload["order"]) == 168
    assert payload["order_basis"] == "saturated-classes-join"
    assert payload["exact_backend"] is False and record["search_exact_backend"] is True
    # The joined group is not the stabilizer of the rows solved, and the result's last annotation keeps that.
    assert payload["desauto_result_scope"] == SEED_JOIN_SCOPE
    sampled = {"backend_effective": "desauto", "source": "random-ge", "invariant_rows_span_input_rank": True}
    _annotate_desauto_invariant_scope(payload, invariant_rows_complete=False, **sampled)
    assert payload["desauto_result_scope"] == SEED_JOIN_SCOPE
    unjoined = _searched(HAMMING_7_4, feed)
    _annotate_desauto_invariant_scope(unjoined, invariant_rows_complete=False, **sampled)
    assert unjoined["desauto_result_scope"] == "stabilizer_of_supplied_invariant_rows"
    # Every generator of the joined group preserves the code.
    basis, _pivots = gf2_rref_basis(HAMMING_7_4)
    code_words = {tuple(word) for word in _words(HAMMING_7_4)}
    for generator in payload["generators"]:
        image = np.zeros_like(basis)
        image[:, np.asarray(generator)] = basis
        assert all(tuple(row) in code_words for row in image)


def test_a_search_whose_every_class_saturated_is_left_alone() -> None:
    words = _words(HAMMING_7_4)
    payload = _searched(HAMMING_7_4, words[words.sum(axis=1) <= 4])
    before = dict(payload)
    _join(HAMMING_7_4, payload, _search({3: _counts(400, 7), 4: _counts(400, 7)}), words[words.sum(axis=1) <= 4])
    assert payload == before


def test_a_class_the_feed_changed_is_not_taken_as_the_class_the_search_tested() -> None:
    words = _words(HAMMING_7_4)
    weights = words.sum(axis=1)
    feed = np.vstack([words[weights == 3], words[weights == 4][:6]])
    payload = _searched(HAMMING_7_4, feed)
    # The search counted six words of weight 3; the feed holds seven (a completion or a closure added one).
    _join(HAMMING_7_4, payload, _search({3: _counts(400, 6), 4: _counts(6, 6, below=6)}), feed)
    assert "saturated_classes_join" not in payload and int(payload["order"]) == 24


def test_generators_that_leave_the_code_are_not_joined() -> None:
    # Five [8,4] Hamming codes and a code on 24 more columns that the weight-4 words never touch.
    tail = np.hstack([np.eye(12, dtype=np.uint8), 1 - np.eye(12, dtype=np.uint8)])
    code = np.zeros((32, 64), dtype=np.uint8)
    code[:20, :40] = np.kron(np.eye(5, dtype=np.uint8), HAMMING_8_4)
    code[20:, 40:] = tail
    light = np.zeros((70, 64), dtype=np.uint8)
    block_words = _words(HAMMING_8_4)
    block_light = block_words[block_words.sum(axis=1) == 4]
    for block in range(5):
        light[14 * block : 14 * (block + 1), 8 * block : 8 * (block + 1)] = block_light
    feed = np.vstack([light, code[20:]])  # the tail's twelve rows of weight 12 stand in for an incomplete class
    payload = _searched(code, feed)
    searched_order = int(payload["order"])
    _join(code, payload, _search({4: _counts(2000, 70)}), feed)
    record = payload["saturated_classes_join"]
    # The stabilizer of the light words permutes the 24 untouched columns freely, which the code does not allow.
    assert int(record["stabilizer_order"]) == 1344**5 * math.factorial(5) * math.factorial(24)
    assert 0 < record["generators_preserving_code"] < record["stabilizer_generators"]
    # The generators that pass act on the Hamming blocks, which the searched group already held.
    assert record["status"] == "contained"
    assert int(payload["order"]) == searched_order == 1344**5 * math.factorial(5) * math.factorial(12)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "failed"},
        {"validated_result": False},
        {"returned_generator_order_exact": False},
        {"generators_truncated": True},
        {"complete_code_automorphism_result": True},
        {"order": None},
    ],
)
def test_only_an_uncertified_validated_group_is_joined(change: dict[str, object]) -> None:
    words = _words(HAMMING_7_4)
    weights = words.sum(axis=1)
    feed = np.vstack([words[weights == 3], words[weights == 4][:6]])
    payload = _searched(HAMMING_7_4, feed) | change
    before = dict(payload)
    _join(HAMMING_7_4, payload, _search({3: _counts(400, 7), 4: _counts(6, 6, below=6)}), feed)
    assert payload == before


def test_rows_past_the_memory_bound_are_not_solved() -> None:
    words = _words(HAMMING_7_4)
    weights = words.sum(axis=1)
    feed = np.vstack([words[weights == 3], words[weights == 4][:6]])
    payload = _searched(HAMMING_7_4, feed)
    basis, pivots = gf2_rref_basis(HAMMING_7_4)
    join_saturated_classes(
        payload,
        _search({3: _counts(400, 7), 4: _counts(6, 6, below=6)}),
        feed,
        HAMMING_7_4,
        tb=1,
        basis=basis,
        pivots=pivots,
        max_bytes=10,
    )
    assert payload["saturated_classes_join"]["status"] == "skipped"
    assert "memory" in payload["saturated_classes_join"]["reason"]
    assert int(payload["order"]) == 24


@pytest.mark.parametrize(
    ("backend", "method"),
    [("desauto", None), ("desauto", "stern"), ("traces", None), ("traces", "stern"), ("nauty", None)],
)
def test_a_search_that_watched_only_its_lightest_class_keeps_that_class_group(backend: str, method: str | None) -> None:
    # Five [8,4] Hamming codes and the [24,12] Golay code, searched whole: the 70 words of weight 4 saturate at once
    # and do not span, so the search keeps the words of weight 8 it happened to find, which are far from complete.
    golay_tail = np.array(
        [
            [1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1],
            [1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1],
            [0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1],
            [1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1],
            [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1],
            [1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1],
            [0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1],
            [0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1],
            [0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1],
            [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1],
            [0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        ],
        dtype=np.uint8,
    )
    code = np.zeros((32, 64), dtype=np.uint8)
    code[:20, :40] = np.kron(np.eye(5, dtype=np.uint8), HAMMING_8_4)
    code[20:, 40:] = np.hstack([np.eye(12, dtype=np.uint8), golay_tail])
    result = autkit.find_code_automorphisms(
        code,
        kind="classical",
        decompose=False,
        low_weight_class_count=1,
        low_weight_method=method,
        backend=backend,
        seed=11,
        threads=2,
        engine_options={"certify": False},
    )
    raw = result["raw"]
    assert raw["low_weight_stop_reason"] == "saturated"
    counts = raw["weight_counts"] if backend == "desauto" else raw["low_weight"]["weight_counts"]
    assert counts["4"] == 70 and len(counts) > 1
    # Every route that reports its saturated classes joins their group: Desauto and the graph backends, random-GE
    # and Stern.
    record = raw["saturated_classes_join"]
    assert record["weights"] == [4] and record["rows"] == 70
    assert int(record["joined_order"]) >= int(record["search_order"])
    hamming_part = 1344**5 * math.factorial(5)
    group = result["automorphisms"]
    assert group["order_int"] % hamming_part == 0
    assert group["validated"] is True
    assert group["group_scope"] == "uncertified"
    if record["status"] == "joined":
        # The defining-row seed may be joined after it: the result holds the joined group.
        assert int(record["joined_order"]) > int(record["search_order"])
        assert group["order_int"] % int(record["joined_order"]) == 0
        assert group["certificate"]["scope"] == SEED_JOIN_SCOPE
        if backend == "desauto":
            assert raw["desauto_result_scope"] == SEED_JOIN_SCOPE
    # The graph of every class kept has no symmetry left: the saturated class alone gives the group.
    if (backend, method) in (("traces", None), ("nauty", None)):
        assert (record["status"], record["search_order"]) == ("joined", "1")


def test_small_stabilizer_recovers_code_preserving_products_when_generators_leave_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autkit.automorphism.seed_join as seed_join

    # Directed 3-cycle code on 12 coordinates: invariant under the 3-cycle
    # (0 1 2)(3 4 5)(6 7 8)(9 10 11), while neither simultaneous transposition
    # t1=(0 1)(3 4)(6 7)(9 10) nor t2=(1 2)(4 5)(7 8)(10 11) preserves C.
    light = np.array(
        [
            [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    cyclic = np.array(
        [
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
            [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1],
            [0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1],
        ],
        dtype=np.uint8,
    )
    extra = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        ],
        dtype=np.uint8,
    )
    code = np.vstack([light, cyclic, extra])
    heavy_row = ((light[0] ^ cyclic[1]) % 2).reshape(1, 12).astype(np.uint8)
    assert int(heavy_row.sum()) == 6
    feed = np.vstack([light, heavy_row])
    payload = _searched(code, feed)
    assert int(payload["order"]) == 1

    t1 = [1, 0, 2, 4, 3, 5, 7, 6, 8, 10, 9, 11]
    t2 = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10]
    monkeypatch.setattr(seed_join, "_defining_rows_group", lambda *_a, **_k: ([t1, t2], 6))

    _join(code, payload, _search({3: _counts(200, 3), 6: _counts(1, 1, below=6)}), feed)
    record = payload["saturated_classes_join"]
    assert (record["status"], record["stabilizer_order"], record["stabilizer_generators"]) == ("joined", "6", 2)
    assert record["generators_preserving_code"] == 0
    assert record["joined_order"] == "3"
    assert int(payload["order"]) == 3
