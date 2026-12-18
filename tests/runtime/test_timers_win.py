"""An explicit timer always wins: no lane or stop, default or explicit, runs past `low_weight_timeout_sec` or
`timeout_sec` (docs/guide.md, "Stopping rules").

Each cell gives a small timer to a search on a code it cannot finish in that time, so only the timer can end it, and
checks that the call returns by the timer plus a small slack, reporting the timer as its stop. A search cell's slack
also allows the overhead the same call measures with a cutoff it reaches at once, in the same run, and a cell fails
only when it overruns on two attempts in a row: a lane that runs past its cutoff does so every time, while a loaded
host that descheduled one call does not repeat it.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from _code_fixtures import corpus
from _timing import NO_WORK_TIMER, assert_ends_by_timer, wall_seconds

import autkit

# Seconds a call may take past its timer and the overhead its no-work call measures: the return path and the payload.
SLACK = 0.25
SEARCH_TIMER = 0.3
CALL_TIMER = 0.8
# Fixed-duration random-GE merges its workers' stores after they stop, a merge that grows with the rows they hold:
# it took up to half a second past a 1 s cutoff on four workers before the workers reserved time for it.
LANE_TIMERS = {"random-ge-fixed-duration": 1.0}


@functools.cache
def _random_code() -> np.ndarray:
    # A random [300, 150] binary code: its lightest classes hold millions of words, so no stop but a timer ends a
    # search on it within a second.
    return (np.random.default_rng(7).random((150, 300)) < 0.5).astype(np.uint8)


@functools.cache
def _count_code() -> np.ndarray:
    # A random [84, 42] binary code: walked dimension 42 <= 48 (accepted by count) with 2^42 words (only a timer ends it).
    return (np.random.default_rng(11).random((42, 84)) < 0.5).astype(np.uint8)


@functools.cache
def _css_code() -> tuple[np.ndarray, np.ndarray]:
    code = corpus("hyperbolic/surface_n384_k34")
    return np.asarray(code["hx"], dtype=np.uint8), np.asarray(code["hz"], dtype=np.uint8)


@pytest.fixture(scope="module", autouse=True)
def _warm() -> None:
    # First calls load native modules and helpers outside any timer; the cells time warm calls.
    autkit.find_low_weight_codewords(_random_code()[:8], low_weight_method="random-ge", trials=8, threads=1)
    hx, hz = _css_code()
    for code, kind in ((_random_code(), "classical"), ({"hx": hx, "hz": hz}, "css")):
        autkit.find_code_automorphisms(code, kind=kind, threads=1, timeout_sec=0.2)
    # A timer sends Traces on this code to the graph_aut helper: one timed call launches it once.
    autkit.find_code_automorphisms(
        _random_code(),
        kind="classical",
        backend="traces",
        threads=1,
        timeout_sec=0.2,
        engine_options={"certify": False},
    )


# (method, method parameters, engine options): every sampler lane of find_low_weight_codewords.
LANES = {
    "random-ge": ("random-ge", {}, {}),
    "random-ge-fixed-duration": ("random-ge", {}, {"fixed_duration": True}),
    "ge-cc": ("random-ge", {"geUpdate": "cc1"}, {}),
    "stern": ("stern", {}, {}),
    "stern-seed-streams": ("stern", {}, {"stern_seed_count": 3}),
    "stern-cc-walks": ("stern", {"geUpdate": "cc1"}, {}),
    "rigorous": ("stern", {"rigorousSampler": "ge", "p1": 2}, {}),
    "rigorous-stern": ("stern", {"rigorousSampler": "stern", "p1": 1}, {}),
    "bz": ("bz", None, {}),
    "count": ("count", None, {}),
}
# Stops a timer must outrank: the default stop, an explicit saturation target no search reaches, a stability target,
# and the rigorous sampler's bound stop.
STOPS = {
    "default": {},
    "explicit-saturation": {"saturationTarget": 1e-12},
    "stability": {"stab_target": 100_000},
    "bound": {"boundStop": True, "boundTarget": 1e-9},
}
# Every lane under every stop it takes: BZ and count have no stop of their own to set, only the rigorous samplers
# take a bound, and fixed_duration refuses an explicit stability target (it ignores the stability stop).
SEARCH_CELLS = [
    (lane, stop)
    for lane in LANES
    for stop in STOPS
    if (lane not in ("bz", "count") or stop == "default")
    and (stop != "bound" or lane in ("rigorous", "rigorous-stern"))
    and (lane, stop) != ("random-ge-fixed-duration", "stability")
]


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(("lane", "stop"), SEARCH_CELLS, ids=[f"{lane}-{stop}" for lane, stop in SEARCH_CELLS])
def test_the_search_cutoff_ends_every_lane(lane: str, stop: str, threads: int) -> None:
    method, params, options = LANES[lane]
    timer = LANE_TIMERS.get(lane, SEARCH_TIMER)
    stop_params = dict(STOPS[stop])
    stab_target = stop_params.pop("stab_target", None)
    kwargs: dict[str, object] = {"engine_options": dict(options)}
    if params is not None:
        kwargs["low_weight_params"] = {**params, **stop_params}
    if stab_target is not None:
        kwargs.update(stab_target=stab_target, stab_trials=5)

    def run(cutoff: float) -> float:
        code = _count_code() if lane == "count" else _random_code()
        (payload, _rows), elapsed = wall_seconds(
            lambda: autkit.find_low_weight_codewords(
                code,
                low_weight_method=method,
                threads=threads,
                seed=1,
                low_weight_timeout_sec=cutoff,
                timeout_sec=None,
                **kwargs,
            )
        )
        assert payload["low_weight_stop_reason"] == "timeout"
        return elapsed

    assert_ends_by_timer(
        lambda: run(timer), timer, slack=SLACK, no_work=lambda: run(NO_WORK_TIMER), label=f"{lane}-{stop}-{threads}"
    )


def _routes() -> dict[str, tuple[object, str, dict[str, object]]]:
    hx, hz = _css_code()
    tripled = np.vstack([np.hstack([hx, 0 * hx]), np.hstack([0 * hz, hz])])
    return {
        # Certification first, then the sampler, then the exact stage.
        "classical-default": (_random_code(), "classical", {}),
        "css-default": ({"hx": hx, "hz": hz}, "css", {}),
        "tripled-default": (tripled, "qpcm", {}),
        "count-walk": (tripled, "qpcm", {"engine_options": {"count_certificate": True}}),
        "stern-cc-walks": (
            tripled,
            "qpcm",
            {
                "low_weight_method": "stern",
                "low_weight_params": {"geUpdate": "cc1"},
                "engine_options": {"certify": False},
            },
        ),
        "leon": (_random_code(), "classical", {"backend": "desauto", "engine_options": {"certify": False}}),
        "graph": (_random_code(), "classical", {"backend": "traces", "engine_options": {"certify": False}}),
        "nauty": (_random_code(), "classical", {"backend": "nauty", "engine_options": {"certify": False}}),
        "two-block": (
            {"hx": hx, "hz": hz},
            "css",
            {"search_encoding": "two_block", "engine_options": {"certify": False}},
        ),
        "qubit-permutation": (
            {"hx": hx, "hz": hz},
            "css",
            {"backend": "traces", "search_encoding": "qubit_permutation", "engine_options": {"certify": False}},
        ),
    }


ROUTES = (
    "classical-default",
    "css-default",
    "tripled-default",
    "count-walk",
    "stern-cc-walks",
    "leon",
    "graph",
    "nauty",
    "two-block",
    "qubit-permutation",
)


def _low_weight_stop_reasons(raw: dict[str, object]) -> set[str]:
    """Collect every non-empty low_weight_stop_reason reported at top level or nested blocks."""
    reasons: set[str] = set()
    top = raw.get("low_weight_stop_reason")
    if isinstance(top, str) and top:
        reasons.add(top)
    nested = raw.get("low_weight")
    if isinstance(nested, dict):
        sub = nested.get("low_weight_stop_reason")
        if isinstance(sub, str) and sub:
            reasons.add(sub)
    bz = raw.get("bz_first")
    if isinstance(bz, dict):
        sub = bz.get("stop_reason")
        if isinstance(sub, str) and sub:
            reasons.add(sub)
    ds = raw.get("direct_sum")
    if isinstance(ds, dict):
        for comp in ds.get("components") or []:
            if isinstance(comp, dict):
                sub = comp.get("low_weight_stop_reason")
                if isinstance(sub, str) and sub:
                    reasons.add(sub)
    return reasons


@pytest.mark.parametrize("tb", [2, 3])
@pytest.mark.parametrize("lane", ["random-ge", "ge-cc", "stern", "stern-cc-walks"])
def test_the_search_cutoff_ends_block_layouts(tb: int, lane: str) -> None:
    # A dense graph state [I | Z] has commuting rows and few low-weight words to return.
    # This keeps the wall check sensitive to the search timer in both block layouts.
    random = _random_code()
    square = random[:, : len(random)]
    z = square ^ square.T
    x = np.eye(len(z), dtype=np.uint8)
    matrix = np.hstack((x, z) if tb == 2 else (x, z, x ^ z))
    method, params, options = LANES[lane]
    search_params = {**(params or {}), "saturationTarget": 1e-12}

    def run(cutoff: float) -> float:
        (payload, _rows), elapsed = wall_seconds(
            lambda: autkit.find_low_weight_codewords(
                matrix,
                low_weight_method=method,
                low_weight_params=dict(search_params),
                tb=tb,
                threads=2,
                seed=1,
                low_weight_timeout_sec=cutoff,
                timeout_sec=None,
                engine_options=dict(options),
            )
        )
        assert payload["low_weight_stop_reason"] == "timeout"
        assert 0.0 <= payload["native_search_sec"] <= elapsed
        return elapsed

    assert_ends_by_timer(
        lambda: run(SEARCH_TIMER),
        SEARCH_TIMER,
        slack=SLACK,
        no_work=lambda: run(NO_WORK_TIMER),
        label=f"tb{tb}-{lane}",
    )


@pytest.mark.parametrize("route", ROUTES)
def test_the_call_deadline_ends_every_route(route: str) -> None:
    code, kind, kwargs = _routes()[route]

    def run(timer: float) -> float:
        result, elapsed = wall_seconds(
            lambda: autkit.find_code_automorphisms(code, kind=kind, threads=2, seed=1, timeout_sec=timer, **kwargs)
        )
        # The deadline ended the call, or the search it capped ended on its cutoff and the rest finished in time.
        raw = result.get("raw") or {}
        assert result["status"] == "timeout" or "timeout" in _low_weight_stop_reasons(raw), (
            route,
            result["status"],
            _low_weight_stop_reasons(raw),
        )
        return elapsed

    assert_ends_by_timer(
        lambda: run(CALL_TIMER), CALL_TIMER, slack=SLACK, no_work=lambda: run(NO_WORK_TIMER), label=route
    )


@pytest.mark.parametrize("surface", ["find_code_gates", "find_logical_group", "find_code_isomorphism"])
def test_the_call_deadline_ends_gate_logical_and_isomorphism_calls(surface: str) -> None:
    hx, hz = _css_code()
    code = {"hx": hx, "hz": hz}
    rand = _random_code()
    perm = np.random.default_rng(19).permutation(rand.shape[1])
    rand_perm = rand[:, perm]

    def invoke(timer: float) -> tuple[dict[str, object], float]:
        if surface == "find_code_gates":
            return wall_seconds(
                lambda: autkit.find_code_gates(code, families=["fold"], threads=2, seed=1, timeout_sec=timer)
            )
        if surface == "find_logical_group":
            return wall_seconds(
                lambda: autkit.find_logical_group(code, group="clifford", threads=2, seed=1, timeout_sec=timer)
            )
        return wall_seconds(lambda: autkit.find_code_isomorphism(rand, rand_perm, kind="classical", timeout_sec=timer))

    def run(timer: float) -> float:
        result, elapsed = invoke(timer)
        if surface == "find_code_isomorphism":
            assert result["status"] in ("timeout", "inconclusive")
        else:
            # The contract is the elapsed bound below. A fast machine may finish the capped search in time with
            # `ok`, but then it must not claim a certified group.
            group = result if surface == "find_logical_group" else result.get("automorphisms") or {}
            certified = (
                group.get("group_scope") != "uncertified" if surface == "find_logical_group" else group.get("certified")
            )
            assert result["status"] == "timeout" or (result["status"] == "ok" and not certified), result["status"]
        return elapsed

    assert_ends_by_timer(
        lambda: run(CALL_TIMER), CALL_TIMER, slack=SLACK, no_work=lambda: run(NO_WORK_TIMER), label=surface
    )
