"""No time limit by default (docs/guide.md, "Stopping rules").

The automorphism, low-weight, gate and logical calls take no timer unless given one: a search ends at saturation,
the certification attempt at its work caps (`bz_max_combinations`, `count_max_states`), and the exact stage runs to
completion. Without a timer nothing depends on the clock, so a fixed seed repeats exactly.
"""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest
from _code_fixtures import corpus

import autkit
from autkit._linalg.gf2_rref import gf2_rank
from autkit.automorphism.certification_first import certification_attempt
from autkit.automorphism.search_policy import (
    BZ_MAX_COMBINATIONS,
    COUNT_MAX_STATES,
    SearchPolicy,
    search_policy,
    split_policy_options,
)


def _classical(case: str) -> np.ndarray:
    return np.asarray(corpus(case)["h"], dtype=np.uint8)


def _stop(result: dict) -> str | None:
    raw = result.get("raw") or {}
    for block in (raw, raw.get("low_weight")):
        if isinstance(block, dict) and block.get("low_weight_stop_reason") is not None:
            return str(block["low_weight_stop_reason"])
    return None


@pytest.mark.parametrize(
    "function",
    [
        autkit.find_code_automorphisms,
        autkit.find_low_weight_codewords,
        autkit.find_code_gates,
        autkit.find_logical_group,
        autkit.logical_gate_membership,
        autkit.find_code_isomorphism,
    ],
)
def test_the_search_calls_have_no_default_timer(function) -> None:
    parameters = inspect.signature(function).parameters
    assert parameters["timeout_sec"].default is None
    if "low_weight_timeout_sec" in parameters:
        assert parameters["low_weight_timeout_sec"].default is None


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        pytest.param(lambda: _classical("eqr/n42_k21_d10"), "classical", id="small-classical"),
        pytest.param(lambda: corpus("bivariate_bicycle/n72_k12"), "css", id="mid-css"),
    ],
)
def test_a_default_call_ends_certified_or_saturated_without_a_timer(code, kind) -> None:
    result = autkit.find_code_automorphisms(code(), kind=kind, threads=2)
    assert result["status"] == "ok"
    raw = result["raw"]
    assert raw.get("low_weight_timeout_sec", 0.0) == 0.0
    assert _stop(result) in ("certified", "saturated", "exhaustive-rowspace")
    assert _stop(result) != "timeout"


def test_the_sampler_saturates_without_a_timer_when_the_attempt_cannot_certify() -> None:
    # One combination certifies nothing: the sampler runs with no cutoff and stops at its default saturation stop.
    result = autkit.find_code_automorphisms(
        corpus("bivariate_bicycle/n72_k12"), kind="css", threads=2, engine_options={"bz_max_combinations": 1}
    )
    assert result["status"] == "ok"
    assert result["raw"]["bz_first"]["certified"] is False
    assert _stop(result) == "saturated"


def _fingerprint(result: dict) -> str:
    block = result["automorphisms"]
    raw = result["raw"]
    lw = raw.get("low_weight") if isinstance(raw.get("low_weight"), dict) else raw
    return json.dumps(
        {
            "order": str(block["order_int"]),
            "generators": block["generators"],
            "stop": _stop(result),
            "counts": lw.get("low_weight_output_weight_counts"),
            "trials": lw.get("low_weight_trials_done"),
        },
        sort_keys=True,
    )


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("engine_options", [None, {"bz_max_combinations": 1}], ids=["certified", "sampled"])
def test_a_call_without_a_timer_repeats_exactly(threads, engine_options) -> None:
    code = corpus("bivariate_bicycle/n72_k12")
    runs = [
        autkit.find_code_automorphisms(code, kind="css", threads=threads, seed=3, engine_options=engine_options)
        for _ in range(2)
    ]
    assert _fingerprint(runs[0]) == _fingerprint(runs[1])


def test_the_work_caps_are_engine_options() -> None:
    policy, rest = split_policy_options({"bz_max_combinations": 5, "count_max_states": 1 << 10, "other": 1})
    assert (policy.bz_max_combinations, policy.count_max_states, rest) == (5, 1 << 10, {"other": 1})
    # The default caps hold without a timer; under one the time shares decide unless the caller sets a cap.
    default = SearchPolicy()
    assert (default.bz_cap(timed=False), default.count_cap(timed=False)) == (BZ_MAX_COMBINATIONS, COUNT_MAX_STATES)
    assert (default.bz_cap(timed=True), default.count_cap(timed=True)) == (0, 0)
    assert (policy.bz_cap(timed=True), policy.count_cap(timed=True)) == (5, 1 << 10)
    for bad, error in ((0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)):
        with pytest.raises(error):
            split_policy_options({"bz_max_combinations": bad})


def _attempt(matrix: np.ndarray, *, cap: int | None, seconds: float = 0.0) -> dict:
    with search_policy(SearchPolicy(bz_max_combinations=cap, css_bz=False)):
        attempt = certification_attempt(
            matrix,
            tb=1,
            rank=gf2_rank(matrix),
            threads=2,
            memory_budget_mb=0,
            seconds=seconds,
            class_count=0,
        )
    return {key: value for key, value in attempt.disclosure.items() if key not in ("time_sec",)}


def test_the_work_cap_decides_the_certification_attempt() -> None:
    matrix = _classical("eqr/n42_k21_d10").astype(np.int8)
    certified = _attempt(matrix, cap=None)
    assert certified["certified"] is True and certified["certificate"] == "bz"
    assert certified["bz_max_combinations"] == BZ_MAX_COMBINATIONS
    used = int(certified["combinations"])
    # A cap below what certification needs stops BZ before it, the same way every time.
    capped = [_attempt(matrix, cap=max(1, used // 4)) for _ in range(2)]
    assert capped[0]["certified"] is False
    assert capped[0]["stop_reason"] in ("projected-over-budget", "combination-limit")
    assert int(capped[0]["combinations"]) <= max(1, used // 4)
    stable = [{k: v for k, v in run.items() if k != "orbit_bz"} for run in capped]
    assert stable[0] == stable[1]
    # Under a timer the default cap is lifted and the time share decides; an explicit cap still holds.
    timed = _attempt(matrix, cap=None, seconds=30.0)
    assert timed["bz_max_combinations"] == 0 and timed["certified"] is True
    assert _attempt(matrix, cap=max(1, used // 4), seconds=30.0)["certified"] is False
    assert _attempt(matrix, cap=None, seconds=1e-9)["stop_reason"] == "timeout"
