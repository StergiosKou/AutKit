"""Orbit closure of retained classes under known code automorphisms."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import repo_code

import autkit
from autkit._linalg.packing import PackedRows
from autkit.automorphism.orbit_closure import _matrix_key, close_rows, defining_parts, image_rows
from autkit.automorphism.search_policy import SearchPolicy, call_cache, search_policy


def _traced_peak(call):
    """`call()`'s result and its peak traced allocation, after one untraced call that does the one-time imports.

    Queued cleanup runs first, so its worker allocates nothing while the call is traced.
    """
    import tracemalloc

    from autkit.runtime import deferred_cleanup

    call()
    deferred_cleanup.drain()
    tracemalloc.start()
    try:
        result = call()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _shifts(word: np.ndarray, count: int) -> PackedRows:
    return PackedRows.from_dense(np.asarray([np.roll(word, s) for s in range(count)], dtype=np.uint8))


def test_a_partial_orbit_closes_to_the_whole_orbit() -> None:
    word = np.zeros(15, dtype=np.uint8)
    word[[0, 1, 4]] = 1
    shift = [(j + 1) % 15 for j in range(15)]
    closure = close_rows(_shifts(word, 2), [shift])
    assert closure.complete and closure.added == 13
    assert {row.tobytes() for row in closure.rows.words} == {row.tobytes() for row in _shifts(word, 15).words}
    # A closed set stays closed, and its first rows are the input in order.
    again = close_rows(closure.rows, [shift])
    assert again.added == 0
    assert closure.rows.words[:2].tobytes() == _shifts(word, 2).words.tobytes()


def test_images_move_columns_by_the_permutation() -> None:
    rows = PackedRows.from_dense(np.asarray([[1, 0, 0, 1, 0]], dtype=np.uint8))
    image = image_rows(rows, np.asarray([2, 0, 1, 4, 3]))
    assert image.dense().tolist() == [[0, 0, 1, 0, 1]]


def test_a_closure_past_its_row_limit_keeps_the_rows_found() -> None:
    word = np.zeros(40, dtype=np.uint8)
    word[[0, 3]] = 1
    shift = [(j + 1) % 40 for j in range(40)]
    closure = close_rows(_shifts(word, 1), [shift], max_rows=5)
    assert not closure.complete and closure.stop_reason == "row-limit" and len(closure.rows) <= 5


def test_the_defining_group_is_cached_only_inside_a_call() -> None:
    matrix = repo_code("eqr/n24_k12_d8")["h"]
    assert call_cache() is None
    with search_policy(SearchPolicy()):
        first = defining_parts(matrix, tb=1)
        assert first is not None
        assert defining_parts(matrix, tb=1) == first
        assert (call_cache() or {}).get(_matrix_key(matrix, 1)) is not None
    assert call_cache() is None


@pytest.mark.parametrize("threads", [1, 4])
def test_closure_never_shrinks_the_sampled_group(threads: int) -> None:
    code = repo_code("tanner/n108_k2")
    common = {
        "kind": "css",
        "threads": threads,
        "timeout_sec": 60,
        "low_weight_timeout_sec": 0.3,
        "seed": 3,
    }
    plain = autkit.find_code_automorphisms(
        (code["hx"], code["hz"]), engine_options={"certify": False, "orbit_closure": False}, **common
    )
    closed = autkit.find_code_automorphisms((code["hx"], code["hz"]), engine_options={"certify": False}, **common)
    assert int(closed["automorphisms"]["order"]) >= int(plain["automorphisms"]["order"])
    assert "orbit_closure" not in plain["raw"]
    record = closed["raw"].get("orbit_closure")
    if record is not None:
        assert record["status"] in {"closed", "contained", "unchanged", "skipped", "stopped", "rejected"}


def test_closure_keeps_a_single_staged_store(tmp_path) -> None:  # noqa: ANN001
    # A store is staged by the first solve; the closure, which would solve again, steps aside.
    store = tmp_path / "rows.cw.npz"
    result = autkit.find_code_automorphisms(
        ([[1, 1, 1, 1]], [[1, 1, 1, 1]]),
        kind="css",
        trials=1,
        max_exhaustive_rows=0,
        seed=7,
        threads=1,
        low_weight_timeout_sec=0,
        store_out=store,
    )
    assert result["status"] == "ok" and store.is_file()
    assert "orbit_closure" not in result["raw"]


def test_a_failing_closure_keeps_the_first_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    from autkit.automorphism import orbit_closure

    def failing(*_args: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(orbit_closure, "defining_group", failing)
    result = autkit.find_code_automorphisms(
        ([[1, 1, 1, 1]], [[1, 1, 1, 1]]),
        kind="css",
        trials=1,
        max_exhaustive_rows=0,
        seed=7,
        threads=1,
        low_weight_timeout_sec=0,
    )
    assert result["status"] == "ok" and result["automorphisms"]["order_int"] >= 48
    assert "No space left" in result["raw"]["orbit_closure"]["reason"]


def test_closure_batches_stay_within_their_allowance() -> None:
    word = np.zeros(256, dtype=np.uint8)
    word[[0, 5, 9]] = 1
    rows = PackedRows.from_dense(np.asarray([np.roll(word, s) for s in range(0, 256, 32)], dtype=np.uint8))
    generators = [[(j + s) % 256 for j in range(256)] for s in range(1, 16)]
    closure, peak = _traced_peak(lambda: close_rows(rows, generators, max_bytes=1 << 16))
    assert closure.complete or closure.stop_reason == "row-limit"
    assert peak < 4 << 20


def test_a_closure_stopped_inside_a_round_keeps_the_images_it_counted() -> None:
    rows = PackedRows.from_dense(np.array([[1, 0, 0, 0]], dtype=np.uint8))
    closure = close_rows(rows, [[1, 0, 2, 3], [2, 1, 0, 3]], max_rows=2)
    assert not closure.complete
    assert len(closure.rows) == len(rows) + closure.added


def test_closure_batches_count_the_dense_rows_they_unpack() -> None:
    cols = 32768
    rows = PackedRows.from_dense(np.eye(100, cols, dtype=np.uint8))
    shift = [(j + 1) % cols for j in range(cols)]
    _, peak = _traced_peak(lambda: close_rows(rows, [shift], max_rows=200, max_bytes=4 << 20))
    # The batches fill the allowance to within a few KiB; tracemalloc also counts other threads (pytest-xdist's own).
    assert peak < (4 << 20) + (64 << 10)


def test_a_closure_whose_permutations_do_not_fit_closes_nothing() -> None:
    cols = 131072
    rows = PackedRows.from_dense(np.eye(1, cols, dtype=np.uint8))
    shift = [(j + 1) % cols for j in range(cols)]
    closure, peak = _traced_peak(lambda: close_rows(rows, [shift], max_rows=2, max_bytes=1 << 20))
    assert not closure.complete and closure.stop_reason == "memory" and closure.added == 0
    assert peak < 1 << 20


def test_rows_the_closure_adds_leave_the_sampler_bound_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tripled BB [[72,12]]: the closure is made to add whole orbits of codewords no trial produced, and the re-solve
    # reports the same rigorous bound as the run without closure.
    from autkit.automorphism import certification_first, orbit_closure, search_pipeline

    real_bz, real_close = certification_first.run_bz_feed, orbit_closure.close_rows
    monkeypatch.setattr(
        certification_first, "run_bz_feed", lambda m, **kw: real_bz(m, **{**kw, "low_weight_timeout_sec": 1e-4})
    )

    def padded(rows: PackedRows, generators: object, **_kwargs: object) -> orbit_closure.Closure:
        words = rows.words
        sums = np.bitwise_xor(words[: len(words) // 2][:20], words[len(words) // 2 :][:20])
        seeded = PackedRows(np.concatenate([words, sums]), rows.cols)
        _keys, first = np.unique(seeded.void_keys(), return_index=True)
        seeded = seeded[np.sort(first)]
        closed = real_close(seeded[seeded.nonzero()], generators, max_rows=1 << 20)
        return orbit_closure.Closure(
            closed.rows, len(closed.rows) - len(rows), closed.rounds, closed.complete, None, closed.time_sec
        )

    monkeypatch.setattr(orbit_closure, "close_rows", padded)
    monkeypatch.setattr(search_pipeline, "_group_holds", lambda *_a, **_k: False)
    code = repo_code("bivariate_bicycle/n72_k12")
    css = (np.asarray(code["hx"], np.uint8), np.asarray(code["hz"], np.uint8))
    common: dict = dict(
        kind="css",
        low_weight_method="stern",
        low_weight_params={"rigorousSampler": "ge", "boundTarget": 0.05, "boundStop": True, "saturationTarget": 0.0},
        threads=1,
        seed=3,
        timeout_sec=120,
        low_weight_timeout_sec=40,
    )
    off = {"bz_reuse": False, "orbit_bz": False, "css_bz": False}
    plain = autkit.find_code_automorphisms(css, **common, engine_options={**off, "orbit_closure": False})
    closed = autkit.find_code_automorphisms(css, **common, engine_options={**off, "orbit_closure": True})
    assert closed["raw"]["orbit_closure"]["status"] == "closed"
    assert closed["raw"]["orbit_closure"]["rows_added"] > 0

    def without_timings(bound: dict) -> dict:
        return {k: v for k, v in bound.items() if not k.endswith("_sec")}

    bound = plain["raw"]["sampler_bound"]
    assert bound["valid"] is True and bound["target_reached"] is True and bound["tripled"] is True
    assert without_timings(closed["raw"]["sampler_bound"]) == without_timings(bound)
