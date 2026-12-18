"""Explicit settings that would run as other values raise when the call is planned."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import golay24

import autkit

# Three Golay codes: rank 36, above the enumeration rank, so the sampler searches.
THREE_GOLAY = np.kron(np.eye(3, dtype=np.int8), golay24())


def _search(**options: object) -> tuple[dict, np.ndarray]:
    return autkit.find_low_weight_codewords(THREE_GOLAY, threads=1, decompose=False, **options)


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_no_stability_batch_cannot_run_the_saturation_stop(method: str) -> None:
    # Stern ran 40-trial batches and random-GE 1-trial batches, while the payload said stab_trials=0.
    with pytest.raises(ValueError, match="stab_trials=0 cannot run the saturation stop"):
        _search(low_weight_method=method, stab_trials=0)
    with pytest.raises(ValueError, match="stab_trials=0 cannot run the saturation stop"):
        autkit.find_code_automorphisms(
            THREE_GOLAY, kind="classical", low_weight_method=method, stab_trials=0, decompose=False, threads=1
        )


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_no_stability_batch_runs_without_the_saturation_stop(method: str) -> None:
    payload, _rows = _search(low_weight_method=method, stab_trials=0, trials=64)
    assert payload["low_weight_stop_reason"] == "trial-budget"


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ({"trials": 77}, "trials"),
        ({"stab_trials": 11}, "stab_trials"),
        ({"stab_trials": 11, "stab_target": 3}, "stab_target, stab_trials"),
    ],
)
def test_the_adaptive_budget_does_not_replace_an_explicit_one(options: dict, named: str) -> None:
    # trials=77 ran 148,486 trials, and the budget still said 77.
    with pytest.raises(ValueError, match=rf"adaptive'\] .*explicit {named};"):
        autkit.find_code_automorphisms(
            THREE_GOLAY,
            kind="classical",
            decompose=False,
            threads=1,
            engine_options={"adaptive": True, "certify": False},
            **options,
        )


def test_the_adaptive_budget_reports_what_it_ran() -> None:
    result = autkit.find_code_automorphisms(
        THREE_GOLAY, kind="classical", decompose=False, threads=1, engine_options={"adaptive": True, "certify": False}
    )
    raw = result["raw"]
    assert raw["trials"] == raw["native_params"]["trials"] > 0
    assert raw["stab_trials"] == raw["native_params"]["stabTrials"] > 0


@pytest.mark.parametrize("window", [30, 60])
def test_a_stern_window_wider_than_the_code_hosts_raises(window: int) -> None:
    # 36 free columns host a window of at most 18; 30 and 60 both ran at 18.
    with pytest.raises(ValueError, match=rf"window'\]={window} is wider .* at most 18"):
        _search(low_weight_method="stern", low_weight_params={"window": window})
    with pytest.raises(ValueError, match=rf"window'\]={window} is wider .* at most 18"):
        autkit.find_code_automorphisms(
            THREE_GOLAY,
            kind="classical",
            low_weight_method="stern",
            low_weight_params={"window": window},
            decompose=False,
            threads=1,
        )
    payload, _rows = _search(low_weight_method="stern", low_weight_params={"window": 18})
    assert int(payload["params"]["window"]) == 18


def test_two_different_stern_enumeration_ranks_raise() -> None:
    # max_exhaustive_rows=10 enumerated the rank-12 Golay code, at the autkitCompleteRank of 30.
    with pytest.raises(ValueError, match=r"max_exhaustive_rows=10 and low_weight_params\['autkitCompleteRank'\]=30"):
        autkit.find_low_weight_codewords(
            golay24(),
            low_weight_method="stern",
            max_exhaustive_rows=10,
            low_weight_params={"autkitCompleteRank": 30},
            threads=1,
        )
    payload, _rows = autkit.find_low_weight_codewords(
        golay24(), low_weight_method="stern", max_exhaustive_rows=30, low_weight_params={"autkitCompleteRank": 30}
    )
    assert payload["low_weight_stop_reason"] == "exhaustive-rowspace"


@pytest.mark.parametrize(
    ("method", "options"),
    [
        (None, {"certify": True}),
        (None, {"bz_max_combinations": 10}),
        ("random-ge", {"count_certificate": True}),
        ("stern", {"css_bz": False}),
        ("bz", {"orbit_bz": False}),
        ("bz", {"count_max_states": 10}),
        ("count", {"bz_reuse": False}),
        ("count", {"bz_max_combinations": 10}),
    ],
)
def test_the_standalone_search_refuses_call_wide_options_it_does_not_read(method: str | None, options: dict) -> None:
    # It runs no certification attempt: these were accepted and did nothing.
    with pytest.raises(ValueError, match=r"not read by find_low_weight_codewords"):
        _search(low_weight_method=method, engine_options=options)


def test_an_explicit_bz_search_keeps_the_callers_combination_cap() -> None:
    # The cap was ignored: the search certified, with 74,517 combinations on the probe that found this.
    payload, _rows = _search(low_weight_method="bz", engine_options={"bz_max_combinations": 10})
    assert payload["low_weight_stop_reason"] == "combination-limit"
    result = autkit.find_code_automorphisms(
        THREE_GOLAY,
        kind="classical",
        low_weight_method="bz",
        decompose=False,
        threads=1,
        engine_options={"bz_max_combinations": 10},
    )
    assert result["raw"]["low_weight_stop_reason"] == "combination-limit"
    assert result["automorphisms"]["group_scope"] != "full-code-group"
