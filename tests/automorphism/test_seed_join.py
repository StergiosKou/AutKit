"""A searched group always contains the group of the defining rows (the seed join)."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import (
    _gf2_basis,
    _split_symp,
    _tripled,
    corpus,
    permutation_group_elements,
    repo_code,
    steane,
    validate_qpcm_permutation,
)

import autkit
from autkit.automorphism.seed_join import join_defining_rows_seed
from autkit.runtime.deadline import call_deadline


def _assert_generators_preserve(rows: np.ndarray, generators: list[list[int]]) -> None:
    """Every generator maps the rowspace of `rows` onto itself (independent RREF oracle)."""
    basis = _gf2_basis(rows).astype(np.uint8)
    pivots = [int(np.flatnonzero(row)[0]) for row in basis]
    for generator in generators:
        image = np.zeros_like(basis)
        image[:, np.asarray(generator, dtype=np.int64)] = basis
        for row, pivot in zip(basis, pivots, strict=True):
            hits = np.flatnonzero(image[:, pivot])
            image[hits] ^= row
        assert not np.any(image), "a returned generator leaves the code"


def _tripled_rows(code: dict[str, object]) -> np.ndarray:
    symplectic = code["s"] if "s" in code else _split_symp(np.asarray(code["hx"]), np.asarray(code["hz"]))
    return _tripled(np.asarray(symplectic, dtype=np.int8) & 1)


def _rows_order(code: object, kind: str, backend: str) -> int:
    result = autkit.find_code_automorphisms(code, kind=kind, backend=backend, low_weight_method="none", threads=4)
    return int(result["automorphisms"]["order_int"])


# These searches are cut short on purpose to exercise the seed join; the orbit
# closure would otherwise absorb the seed into the search (see test_orbit_closure).
_NO_CLOSURE = {"engine_options": {"orbit_closure": False}}


def _check_quantum_join(result: dict, code: dict, *, expected: int, seed_order: int) -> None:
    group = result["automorphisms"]
    record = result["raw"]["seed_join"]
    assert result["status"] == "ok"
    assert int(record["search_order"]) < expected  # the search alone came out short
    assert record["status"] == "joined" and int(record["seed_order"]) == seed_order
    assert group["order_int"] == expected >= seed_order
    assert group["group_scope"] == "uncertified"
    rows = _tripled_rows(code)
    n = rows.shape[1] // 3
    for generator in group["generators"]:
        validate_qpcm_permutation(generator, n)
    _assert_generators_preserve(rows, group["generators"])


@pytest.mark.parametrize("backend", ["traces", "desauto"])
def test_truncated_stern_search_keeps_the_axis_maps(backend: str) -> None:
    """n75k5: a 2000-trial Stern feed fixes only the identity; two axis maps generate the order-3 seed."""
    code = corpus("codetables_qecc/n75k5")
    result = autkit.find_code_automorphisms(
        code, kind="qpcm", backend=backend, low_weight_method="stern", trials=2000, threads=4, **_NO_CLOSURE
    )
    _check_quantum_join(result, code, expected=3, seed_order=3)
    assert result["raw"]["seed_join"]["uniform_axis_maps"] == 2
    elements = permutation_group_elements(result["automorphisms"]["generators"], 225)
    assert len(elements) == 3


def test_truncated_random_ge_search_keeps_the_rows_group() -> None:
    """surface_n768_k66: a 2000-trial random-GE feed fixes only the identity; the rows group has order 3072."""
    code = corpus("hyperbolic/surface_n768_k66")
    seed_order = _rows_order(code, "css", "traces")
    result = autkit.find_code_automorphisms(
        code, kind="css", backend="traces", low_weight_method="random-ge", trials=2000, threads=4
    )
    _check_quantum_join(result, code, expected=3072, seed_order=seed_order)


@pytest.mark.medium
@pytest.mark.parametrize(("backend", "trials", "deadline"), [("traces", 20000, 120), ("desauto", 2000, 60)])
def test_surface_search_feeds_never_fall_below_the_rows_group(backend: str, trials: int, deadline: int) -> None:
    """surface_n768_k66 at 20000 trials keeps an order-2 stabilizer alone; the join restores 3072."""
    code = corpus("hyperbolic/surface_n768_k66")
    seed_order = _rows_order(code, "css", "traces")
    # A trial budget, so the short feed and the join do not depend on the machine's load. Desauto runs once at its
    # compiled base size (the 768 block rows are marked, not doubled), and the call takes about 13 s at a load of
    # 12 and up to about 25 s on a loaded machine; each deadline leaves a margin of more than two.
    result = autkit.find_code_automorphisms(
        code,
        kind="css",
        backend=backend,
        low_weight_method="random-ge",
        trials=trials,
        threads=4,
        timeout_sec=deadline,
        **_NO_CLOSURE,
    )
    _check_quantum_join(result, code, expected=3072, seed_order=seed_order)
    assert len(permutation_group_elements(result["automorphisms"]["generators"], 2304)) == 3072
    if backend == "desauto":
        assert result["raw"]["desauto_attempts"] == 1


@pytest.mark.parametrize(("kind", "backend"), [("classical", "traces"), ("classical", "desauto")])
def test_classical_search_feeds_never_fall_below_the_rows_group(kind: str, backend: str) -> None:
    """The [X|Z] rows of n97k5 as a binary code: a 2000-trial Stern feed is 110x short of the rows group."""
    rows = np.asarray(corpus("codetables_qecc/n97k5")["s"], dtype=np.int8)
    seed_order = _rows_order(rows, kind, backend)
    result = autkit.find_code_automorphisms(
        rows,
        kind=kind,
        backend=backend,
        low_weight_method="stern",
        trials=2000,
        threads=4,
        decompose=False,
        **_NO_CLOSURE,
    )
    record = result["raw"]["seed_join"]
    assert int(record["search_order"]) < seed_order
    assert record["status"] == "joined"
    assert result["automorphisms"]["order_int"] == seed_order
    assert result["automorphisms"]["group_scope"] == "uncertified"
    _assert_generators_preserve(rows, result["automorphisms"]["generators"])


def test_certified_groups_skip_the_seed() -> None:
    code = dict(zip(("hx", "hz"), steane(), strict=True))
    result = autkit.find_code_automorphisms(code, kind="css")
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    record = result["raw"]["seed_join"]
    assert record["status"] == "skipped" and "seed_order" not in record


def _direct_sum(*blocks: np.ndarray) -> np.ndarray:
    out = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)), dtype=np.int8)
    row = col = 0
    for block in blocks:
        out[row : row + block.shape[0], col : col + block.shape[1]] = block
        row, col = row + block.shape[0], col + block.shape[1]
    return out


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_a_decomposed_search_records_its_seed_join(backend: str) -> None:
    # The result assembled from the components' searches carried no `low_weight_used`, so the join returned with
    # no record and never ran (codetables_qecc/n115k1: order 46,080 where the defining rows alone give 4,976,640).
    golay = np.asarray(corpus("eqr/n24_k12_d8")["h"], dtype=np.int8)
    hx, hz = (np.asarray(m, dtype=np.int8) for m in steane())
    for code, kind in (
        (_direct_sum(golay, golay), "classical"),
        ({"hx": _direct_sum(hx, hx), "hz": _direct_sum(hz, hz)}, "css"),
    ):
        result = autkit.find_code_automorphisms(
            code, kind=kind, backend=backend, max_exhaustive_rows=0, threads=1, seed=1
        )
        assert result["raw"]["direct_sum"]["applied"] is True
        record = result["raw"]["seed_join"]
        assert record["status"] in ("contained", "joined"), record
        assert int(record["joined_order"]) == result["automorphisms"]["order_int"]


@pytest.mark.medium
@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_the_decomposed_n115k1_search_joins_its_defining_rows(backend: str) -> None:

    rows = repo_code("codetables_qecc/n115k1")["s"].astype(np.int8)
    searched = autkit.find_code_automorphisms(
        rows, kind="qpcm", backend=backend, low_weight_method="random-ge", threads=1, timeout_sec=10, seed=1
    )
    rows_only = autkit.find_code_automorphisms(rows, kind="qpcm", backend=backend, low_weight_method="none")
    assert searched["raw"]["direct_sum"]["applied"] is True
    assert searched["raw"]["seed_join"]["status"] in ("contained", "joined")
    assert searched["automorphisms"]["order_int"] % rows_only["automorphisms"]["order_int"] == 0


def test_supplied_rows_carry_no_seed_join() -> None:
    rows = np.asarray(corpus("codetables_qecc/n97k5")["s"], dtype=np.int8)
    result = autkit.find_code_automorphisms(rows, kind="classical", backend="traces", vectors=rows)
    assert "seed_join" not in result["raw"]


def _short_search_payload() -> dict[str, object]:
    """A validated search result of order 1 (no generators) on `rows`."""
    return {
        "status": "ok",
        "order": "1",
        "generators": [],
        "generator_count": 0,
        "validated_result": True,
        "returned_generator_order_exact": True,
        "generators_truncated": False,
        "complete_code_automorphism_result": False,
        "tb": 1,
        "low_weight_method": "stern",
        "low_weight_used": True,
    }


def test_a_timed_call_that_finishes_never_computes_the_timeout_seed(monkeypatch) -> None:
    from autkit.automorphism import seed_join

    calls: list[int] = []
    real = seed_join.defining_seed

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(seed_join, "defining_seed", counted)
    hamming = np.array([[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]])
    timed = autkit.find_code_automorphisms(hamming, kind="classical", threads=1, timeout_sec=120.0)
    plain = autkit.find_code_automorphisms(hamming, kind="classical", threads=1)
    assert calls == []
    assert timed["status"] == "ok" and timed["automorphisms"]["order"] == plain["automorphisms"]["order"] == "168"


def test_a_cut_call_meets_its_deadline_and_carries_the_seed() -> None:
    import math

    from _timing import NO_WORK_TIMER, assert_ends_by_timer, wall_seconds

    # As in test_no_search: Desauto on [I30|I30] with a capped sampler ends only at its timer, the deadline less the
    # helper reserve, and the call then computes the defining-row seed in that reserve.
    matrix = np.tile(np.eye(30, dtype=np.int8), (1, 2))

    def run(timer: float) -> tuple[dict, float]:
        return wall_seconds(
            lambda: autkit.find_code_automorphisms(
                matrix, kind="classical", decompose=False, trials=1, max_vectors=1, threads=2, timeout_sec=timer
            )
        )

    def cut() -> float:
        result, elapsed = run(4.0)
        assert result["status"] == "timeout"
        assert result["raw"]["order_basis"] == "timeout-defining-rows"
        assert result["automorphisms"]["order"] == str(2**30 * math.factorial(30))
        return elapsed

    # No slack: the seed fits in the reserve, so the explicit timer holds.
    assert_ends_by_timer(cut, 4.0, slack=0.0, no_work=lambda: run(NO_WORK_TIMER)[1], label="cut call")


def test_the_timeout_seed_is_computed_only_while_time_is_left(clock) -> None:
    from autkit.automorphism import seed_join
    from autkit.automorphism.search_policy import SearchPolicy, search_policy

    hamming = np.array([[1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]])
    with search_policy(SearchPolicy()):
        with call_deadline(0.05):
            seed_join.prepare_timeout_seed(hamming, tb=1)
            clock.advance(0.1)
            assert seed_join.ensure_timeout_seed() is None  # no time left: the seed is not computed
        with call_deadline(30.0):
            seed_join.prepare_timeout_seed(hamming, tb=1)
            seed = seed_join.ensure_timeout_seed()
        expected = seed_join.defining_seed(hamming, tb=1)  # the group of the four defining rows
    assert seed is not None and expected is not None and seed["source"] == "defining-rows"
    assert seed["order"] == str(expected[1])


def test_seed_is_skipped_when_the_deadline_has_passed(clock) -> None:
    rows = np.asarray(corpus("codetables_qecc/n97k5")["s"], dtype=np.int8)
    payload = _short_search_payload()
    with call_deadline(0.001):
        clock.advance(0.01)
        join_defining_rows_seed(payload, rows, tb=1)
    assert payload["seed_join"]["status"] == "skipped"
    assert "deadline" in payload["seed_join"]["reason"]
    assert payload["order"] == "1" and payload["generators"] == []


def test_joined_payload_states_the_seed_and_its_order() -> None:
    rows = np.asarray(corpus("codetables_qecc/n97k5")["s"], dtype=np.int8)
    payload = join_defining_rows_seed(_short_search_payload(), rows, tb=1)
    record = payload["seed_join"]
    assert record["status"] == "joined" and record["search_order"] == "1"
    assert (
        payload["order"]
        == record["seed_order"]
        == record["joined_order"]
        == str(_rows_order(rows, "classical", "traces"))
    )
    assert payload["generator_count"] == len(payload["generators"]) > 0
    assert payload["returned_generator_order_exact"] is True
    _assert_generators_preserve(rows, payload["generators"])


@pytest.mark.parametrize("backend", ["traces", "desauto"])
def test_joined_group_is_scoped_as_a_validated_subgroup(backend: str) -> None:
    """[[4,2,2]]: a one-trial search stabilizes an order-48 support; the join (144) no longer stabilizes it."""
    result = autkit.find_code_automorphisms(
        ([[1, 1, 1, 1]], [[1, 1, 1, 1]]),
        kind="css",
        backend=backend,
        max_exhaustive_rows=0,
        trials=1,
        seed=7,
        threads=1,
        low_weight_timeout_sec=0,
        **_NO_CLOSURE,
    )
    group = result["automorphisms"]
    record = result["raw"]["seed_join"]
    assert record["status"] == "joined" and record["search_order"] == "48"
    assert record["search_exact_backend"] is True
    assert group["order_int"] == 144
    certificate = group["certificate"]
    assert certificate["backend_exact_for_supplied_structure"] is False
    assert certificate["scope"] == "validated-subgroup-of-code-automorphisms"
    assert certificate["mathematical_object"] == "validated subgroup of the original code automorphism group"
    assert certificate["exact_scope"] == "not-established"
    assert certificate["order_scope"] == "exact-returned-generator-group"


def test_orbit_closure_absorbs_the_seed_into_the_search() -> None:
    """[[4,2,2]] cut to one trial: the closure under the rows group gives the joined order as a stabilizer."""
    result = autkit.find_code_automorphisms(
        ([[1, 1, 1, 1]], [[1, 1, 1, 1]]),
        kind="css",
        max_exhaustive_rows=0,
        trials=1,
        seed=7,
        threads=1,
        low_weight_timeout_sec=0,
    )
    closure = result["raw"]["orbit_closure"]
    assert closure["status"] == "closed" and closure["order_before"] == "48" and closure["rows_added"] > 0
    assert result["automorphisms"]["order_int"] == 144
    assert result["raw"]["seed_join"]["status"] == "contained"
