"""Saturation and certification, separately and together: every sampler, with certification on and off, under the
default saturation stop, an explicit `saturationTarget` and a cutoff alone, at one and four threads, on the classical,
CSS permutation, tripled and embedded routes.

Each code is above the exhaustive-enumeration rank, so the sampler (or the certification attempt) runs. Cells check
that the call succeeds or is refused with a clear message, that a certified scope carries a completeness proof, and
how the sampler stopped; the fixed-trial tests check thread-count agreement and that certification never lowers the
order. Further cells cover random-GE's merge lanes (batch, fixed duration, merge at the end), the rigorous sampler
under each stop, all threads against one, and Stern's walks and seed streams merged in rounds, whose rows and stop
must not depend on the thread count."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from _code_fixtures import corpus, repo_code

import autkit

pytestmark = pytest.mark.medium

SAMPLERS = {
    "random-ge": ("random-ge", {}),
    "ge-cc": ("random-ge", {"geUpdate": "cc1"}),
    "stern": ("stern", {}),
    "stern-cc": ("stern", {"geUpdate": "cc1"}),
}
STOPS = {"default": {}, "explicit": {"saturationTarget": 0.01}, "cutoff": {"saturationTarget": 0.0}}
ROUTES = ("classical", "perm", "tripled", "embedded")
# Stern's CC walks keep one store per walk, so the saturation stop needs one merged store.
MULTI_STORE_REFUSAL = "one merged Stern store"


@functools.cache
def _code(route: str) -> tuple[object, str]:
    if route == "classical":
        return np.asarray(repo_code("codetables_gf2/n68k34")["g"], dtype=np.uint8), "classical"
    if route == "tripled":
        return np.asarray(repo_code("codetables/n32k0")["s"], dtype=np.uint8), "qpcm"
    code = corpus("hyperbolic/surface_n48_k6")
    pair = {"hx": np.asarray(code["hx"], dtype=np.uint8), "hz": np.asarray(code["hz"], dtype=np.uint8)}
    return pair, "css" if route == "perm" else "embedded"


def _call(route: str, sampler: str, *, certify: bool, threads: int, stop: str | None = None, trials: int = 0):
    code, kind = _code(route)
    method, params = SAMPLERS[sampler]
    options: dict[str, object] = {
        "kind": kind,
        "low_weight_method": method,
        "threads": threads,
        "seed": 3,
        "timeout_sec": 60,
        "low_weight_params": {**params, **(STOPS[stop] if stop else {})},
    }
    if trials:
        options["trials"] = trials
    else:
        # A saturation stop ends these searches well within a generous cutoff, so a loaded machine cannot turn it into
        # a timeout; a cutoff alone, and a lane with no saturation stop, end at a short one.
        options["low_weight_timeout_sec"] = 0.3 if stop == "cutoff" else 30.0
    if not certify:
        options["engine_options"] = {"certify": False}
    return autkit.find_code_automorphisms(code, **options)


def _stop_reason(raw: dict) -> str | None:
    for block in (raw, raw.get("low_weight"), raw.get("precomputed_low_weight")):
        if isinstance(block, dict) and block.get("low_weight_stop_reason") is not None:
            return str(block["low_weight_stop_reason"])
    return None


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("stop", list(STOPS))
@pytest.mark.parametrize("certify", [True, False], ids=["certify", "no-certify"])
@pytest.mark.parametrize("sampler", list(SAMPLERS))
@pytest.mark.parametrize("route", ROUTES)
def test_every_cell_runs_and_labels_its_scope_honestly(
    route: str, sampler: str, certify: bool, stop: str, threads: int
) -> None:
    searches = route != "embedded"  # the embedded route here solves without a sampler (all-pairs vertex group)
    result = _call(route, sampler, certify=certify, threads=threads, stop=stop)
    assert result["status"] == "ok"
    aut = result["automorphisms"]
    proof = (aut.get("certificate") or {}).get("invariant_completeness_proof")
    # A full-group scope only ever comes with a completeness proof.
    assert aut["group_scope"] != "full-code-group" or proof, aut
    if not searches:
        return
    reason = _stop_reason(result["raw"])
    if certify and stop == "cutoff":
        # The attempt runs within half the cutoff: it certifies, or the sampler then ends at the cutoff.
        assert (aut["group_scope"], reason) in (("full-code-group", "certified"), ("uncertified", "timeout"))
    elif certify:
        # Every one of these codes is certified by the attempt that runs before the sampler.
        assert (aut["group_scope"], reason) == ("full-code-group", "certified")
    else:
        assert aut["group_scope"] == "uncertified" and not proof
        if stop == "cutoff":
            # A cutoff alone ends at the cutoff.
            assert reason == "timeout"
        else:
            assert reason == "saturated"


FIXED_TRIALS = 400


@pytest.mark.parametrize("sampler", list(SAMPLERS))
@pytest.mark.parametrize("route", ("classical", "perm", "tripled"))
def test_fixed_trials_agree_across_threads_and_certification_never_lowers_the_order(route: str, sampler: str) -> None:
    orders = {}
    for threads in (1, 4):
        for certify in (True, False):
            result = _call(route, sampler, certify=certify, threads=threads, trials=FIXED_TRIALS)
            assert result["status"] == "ok"
            orders[threads, certify] = result["automorphisms"]["order_int"]
    # A trial budget caps the sampler, which keeps it off the certification attempt: certify changes nothing.
    assert orders[1, True] == orders[1, False]
    assert orders[1, False] == orders[4, False] and orders[1, True] == orders[4, True]
    certified = _call(route, sampler, certify=True, threads=1, stop="default")
    assert certified["automorphisms"]["order_int"] >= orders[1, False]


# The random-GE merge lanes of find_low_weight_codewords: the batch lane (one store merged after every batch), the
# fixed-duration worker-local lane (one store per worker, merged at the stop) and fixed duration on the batch merge.
LW_LANES = {
    "batch": {},
    "fixed": {"fixed_duration": True},
    "fixed-end": {"fixed_duration": True, "ge_merge": "end"},
    "fixed-batch": {"fixed_duration": True, "ge_merge": "batch"},
}
WORKER_LOCAL_REFUSAL = "worker-local lane needs one worker"


@pytest.mark.parametrize("threads", [1, 4, 0])
@pytest.mark.parametrize("stop", ["default", "explicit"])
@pytest.mark.parametrize("sampler", ["random-ge", "ge-cc"])
@pytest.mark.parametrize("lane", list(LW_LANES))
def test_every_random_ge_merge_lane_takes_or_refuses_the_stop(lane: str, sampler: str, stop: str, threads: int) -> None:
    code, _ = _code("classical")
    _, params = SAMPLERS[sampler]
    options = LW_LANES[lane]

    def search() -> dict:
        payload, _rows = autkit.find_low_weight_codewords(
            code,
            low_weight_method="random-ge",
            threads=threads,
            seed=3,
            low_weight_timeout_sec=1.0 if stop == "default" and options else 30.0,
            low_weight_params={**params, **STOPS[stop]},
            engine_options=options,
        )
        return payload

    if stop == "explicit" and options.get("ge_merge") == "end" and threads != 1:
        # Refused up front: a native refusal would surface as a RuntimeError.
        with pytest.raises(ValueError, match=WORKER_LOCAL_REFUSAL):
            search()
        return
    payload = search()
    if stop == "default" and options:
        # fixed_duration keeps its own stop: it runs to the cutoff.
        assert payload["low_weight_stop_reason"] == "timeout"
    else:
        assert payload["low_weight_stop_reason"] == "saturated"
        assert payload["windowed_hits"] is (sampler == "ge-cc")
    # An unset merge under fixed_duration takes the batch merge for the stop on several workers, and says so.
    chosen = lane == "fixed" and stop == "explicit" and threads != 1
    assert ("ge_merge_reason" in payload) is chosen


TRUSTED = {"rigorousSampler": "ge", "p1": 2, "boundStop": True, "boundTarget": 0.01}


@pytest.mark.parametrize("threads", [1, 4, 0])
@pytest.mark.parametrize(
    ("params", "expected"),
    [
        (TRUSTED, "bound-target"),
        ({**TRUSTED, "saturationTarget": 0.01}, "saturated"),
        ({"rigorousSampler": "ge", "p1": 2}, "saturated"),
        ({"rigorousSampler": "ge", "geUpdate": "cc1", "saturationTarget": 0.01}, MULTI_STORE_REFUSAL),
    ],
    ids=["bound-stop", "bound-and-explicit-saturation", "default", "cc-explicit"],
)
def test_the_rigorous_sampler_under_each_stop(params: dict, expected: str, threads: int) -> None:
    code, kind = _code("tripled")

    def search() -> dict:
        return autkit.find_code_automorphisms(
            code,
            kind=kind,
            low_weight_method="stern",
            threads=threads,
            seed=2,
            timeout_sec=120,
            low_weight_params=params,
            engine_options={"certify": False},
        )["raw"]

    if expected == MULTI_STORE_REFUSAL:
        if threads == 1:
            # One thread runs one CC walk: one store, so the stop is taken.
            assert search()["low_weight_stop_reason"] == "saturated"
            return
        with pytest.raises(ValueError, match=MULTI_STORE_REFUSAL):
            search()
        return
    raw = search()
    assert raw["low_weight_stop_reason"] == expected
    bound = raw["sampler_bound"]
    # The bound stop returns only once its target is reached; the saturation stop may end the search before it.
    assert bound["target_reached"] is (expected == "bound-target")
    assert bound["valid"]


@pytest.mark.parametrize("sampler", ["random-ge", "ge-cc", "stern"])
def test_all_threads_stop_like_one_thread(sampler: str) -> None:
    # The default stop decides on one merged store between batches, so the decision does not depend on the threads.
    one = _call("tripled", sampler, certify=False, threads=1, stop="default")
    every = _call("tripled", sampler, certify=False, threads=0, stop="default")
    assert _stop_reason(one["raw"]) == _stop_reason(every["raw"]) == "saturated"
    assert one["automorphisms"]["order_int"] == every["automorphisms"]["order_int"]


# Stern lanes whose walks or streams keep their own stores: 16 CC walks, and three explicit seed streams.
ROUND_LANES = {
    "stern-cc-walks": ({"geUpdate": "cc1"}, {}),
    "stern-seed-streams": ({}, {"stern_seed_count": 3}),
}


@pytest.mark.parametrize("route", ["classical", "tripled"])
@pytest.mark.parametrize("lane", list(ROUND_LANES))
def test_streams_with_their_own_stores_saturate_alike_on_every_thread_count(lane: str, route: str) -> None:
    # The rounds merge in stream order into one store and end where each stream's own seed puts them, so the rows and
    # the stopping round do not depend on the threads. On the tripled layout the walk moves whole qubits.
    code, _ = _code(route)
    if route == "tripled":
        # The [X|Z] rows tripled to [X|Z|X+Z], coordinate v at columns v, v + n and v + 2n.
        x, z = np.hsplit(np.asarray(code, dtype=np.uint8), 2)
        code = np.hstack([x, z, x ^ z])
    params, options = ROUND_LANES[lane]
    results = {}
    for threads in (1, 2, 4, 0):
        payload, rows = autkit.find_low_weight_codewords(
            code,
            low_weight_method="stern",
            tb=3 if route == "tripled" else 1,
            threads=threads,
            seed=3,
            low_weight_timeout_sec=60.0,
            low_weight_params={**params, "saturationTarget": 0.01},
            engine_options=options,
        )
        assert payload["low_weight_stop_reason"] == "saturated", (threads, payload["low_weight_stop_reason"])
        results[threads] = (
            sorted(map(bytes, np.packbits(np.asarray(rows, dtype=np.uint8), axis=1))),
            payload["saturation_classes"],
            payload["incomplete_estimate"],
        )
    assert all(result == results[1] for result in results.values())
