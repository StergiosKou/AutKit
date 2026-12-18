"""The uniqueTarget stop: a search ends once one weight class holds a requested number of distinct rows."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from autkit.automorphism.automorphism_finder import find_low_weight_codewords

STERN_UNBOUNDED_ITER_COUNT = (1 << 31) - 1
# The [15, 11, 3] Hamming code: its parity checks are the binary expansions of 1..15.
PARITY = np.array([[(column >> bit) & 1 for column in range(1, 16)] for bit in range(4)], dtype=np.int8)
METHODS = [
    ("stern", {}, {}),
    ("random-ge", {}, {"fixed_duration": True}),
    ("random-ge", {"geUpdate": "cc1"}, {"fixed_duration": True}),
]


def test_each_method_stops_when_the_class_reaches_the_target() -> None:
    codewords = _codewords()
    target = int(np.sum(codewords.sum(axis=1) == 3))
    for method, params, options in METHODS:
        payload, rows = _search(method, {**params, "uniqueTarget": target, "uniqueTargetWeight": 3}, options, 5.0)
        assert payload["low_weight_stop_reason"] == "unique-target", method
        assert payload["weight_counts"] == {"3": target}
        assert 0.0 <= payload["unique_target_reached_sec"] <= payload["native_search_sec"] + 1e-6
        found = {tuple(row) for row in np.asarray(rows, dtype=np.int8)}
        assert found == {tuple(word) for word in codewords if word.sum() == 3}


def test_an_unreachable_target_runs_to_the_timeout() -> None:
    for method, params, options in METHODS:
        payload, _rows = _search(method, {**params, "uniqueTarget": 36, "uniqueTargetWeight": 3}, options, 0.3)
        assert payload["low_weight_stop_reason"] == "timeout", method
        assert payload["unique_target_reached_sec"] < 0.0


@pytest.mark.parametrize(("method", "params", "options"), METHODS)
def test_more_than_one_worker_is_refused(method: str, params: dict, options: dict) -> None:
    with pytest.raises(ValueError, match=r"uniqueTarget'\] .*needs .*threads=1"):
        _search(method, {**params, "uniqueTarget": 35, "uniqueTargetWeight": 3}, options, 0.3, threads=2)


def test_random_ge_refuses_the_batch_lane() -> None:
    # Refused when the plan is made, in public option names.
    with pytest.raises(ValueError, match=r"uniqueTarget'\] on random-GE needs .*'fixed_duration': True"):
        _search("random-ge", {"uniqueTarget": 35, "uniqueTargetWeight": 3}, {}, 0.3)


def _search(method: str, params: dict, options: dict, seconds: float, threads: int = 1) -> tuple[dict, np.ndarray]:
    return find_low_weight_codewords(
        _generator(),
        low_weight_method=method,
        trials=STERN_UNBOUNDED_ITER_COUNT if method == "stern" else None,
        stab_target=0,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=seconds,
        low_weight_class_count=1,
        low_weight_params=params,
        tb=1,
        seed=11,
        threads=threads,
        decompose=False,
        timeout_sec=None,
        engine_options=options,
    )


def _codewords() -> np.ndarray:
    words = np.array(list(itertools.product((0, 1), repeat=15)), dtype=np.int8)
    return words[~np.any((words @ PARITY.T) % 2, axis=1)]


def _generator() -> np.ndarray:
    # greedily keep codewords that raise the rank
    basis: list[np.ndarray] = []
    pivots: list[tuple[int, np.ndarray]] = []
    for word in _codewords():
        reduced = word.copy()
        for pivot, row in pivots:
            if reduced[pivot]:
                reduced ^= row
        if reduced.any():
            pivots.append((int(np.flatnonzero(reduced)[0]), reduced))
            basis.append(word)
    return np.array(basis, dtype=np.int8)


def test_stern_unique_target_sees_the_merged_store_across_stability_rounds() -> None:
    # Each stability round runs on a fresh shard; the stop reads the merged classes after every round.
    payload, rows = find_low_weight_codewords(
        _generator(),
        low_weight_method="stern",
        trials=STERN_UNBOUNDED_ITER_COUNT,
        stab_trials=5,
        stab_target=1000,
        max_vectors=0,
        max_exhaustive_rows=0,
        completion_mode="off",
        low_weight_timeout_sec=20.0,
        low_weight_class_count=1,
        low_weight_params={"uniqueTarget": 35, "uniqueTargetWeight": 3},
        tb=1,
        seed=3,
        threads=1,
        timeout_sec=None,
    )
    assert payload["low_weight_stop_reason"] == "unique-target"
    assert payload["weight_counts"] == {"3": 35}


def test_store_only_stern_takes_the_unique_count_stop(tmp_path) -> None:
    common = dict(
        low_weight_method="stern",
        trials=24000,
        stab_target=0,
        max_vectors=0,
        max_exhaustive_rows=0,
        low_weight_timeout_sec=2.0,
        low_weight_class_count=1,
        low_weight_params={"uniqueTarget": 35, "uniqueTargetWeight": 3},
        tb=1,
        seed=11,
        threads=1,
        decompose=False,
    )
    plain, _rows = find_low_weight_codewords(_generator(), **common)
    stored, _ = find_low_weight_codewords(
        _generator(), store_out=str(tmp_path / "s.cw.npz"), engine_options={"store_only": True}, **common
    )
    assert plain["low_weight_stop_reason"] == stored["low_weight_stop_reason"] == "unique-target"
