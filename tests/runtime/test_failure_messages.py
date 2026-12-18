"""Every main failure mode says what went wrong and what to do (docs/guide.md, "Stopping rules")."""

from __future__ import annotations

import numpy as np
import pytest

import autkit
from autkit.bindings import _runtime


def _small() -> np.ndarray:
    return (np.random.default_rng(1).random((40, 80)) < 0.5).astype(np.uint8)


def test_a_search_with_no_stop_names_the_missing_stop() -> None:
    with pytest.raises(ValueError, match=r"no stopping criterion: without a timer .* saturationTarget=0"):
        autkit.find_low_weight_codewords(
            _small(), low_weight_method="random-ge", low_weight_params={"saturationTarget": 0}, threads=1
        )


def test_fixed_duration_without_a_timer_says_how_to_bound_it() -> None:
    with pytest.raises(ValueError, match=r"fixed_duration runs until its cutoff .* pass a timer or trials"):
        autkit.find_low_weight_codewords(
            _small(), low_weight_method="random-ge", threads=1, engine_options={"fixed_duration": True}
        )


def test_a_memory_refusal_gives_the_estimate_and_the_remedy() -> None:
    code = (np.random.default_rng(7).random((150, 300)) < 0.5).astype(np.uint8)
    with pytest.raises(RuntimeError, match=r"memory preflight.*memory_budget_bytes=.*raise memory_budget_mb"):
        autkit.find_code_automorphisms(
            code, kind="classical", threads=1, timeout_sec=30, engine_options={"memory_budget_mb": 1}
        )


def test_a_missing_helper_names_it_and_how_to_build_it() -> None:
    with pytest.raises(FileNotFoundError, match=r"unable to find executable for 'automorphisms'.*"):
        _runtime.assert_executable_available(
            tool="automorphisms", requested="automorphisms", resolved="/nonexistent/automorphisms"
        )
    with pytest.raises(FileNotFoundError, match=r"the desauto executable '/nonexistent/desauto' does not exist"):
        _runtime.assert_executable_available(
            tool="desauto", requested="/nonexistent/desauto", resolved="/nonexistent/desauto"
        )


@pytest.mark.parametrize(
    ("options", "pattern"),
    [
        ({"decompose": "yes"}, r"decompose must be a boolean"),
        ({"engine_options": {"bogus": 1}}, r"unknown engine_options key\(s\) \['bogus'\]; choose one of"),
        ({"backend": "magic"}, r"backend='magic' is not available for kind='classical'; choose one of"),
        ({"engine_options": {"bz_max_combinations": 0}}, r"'bz_max_combinations' must be positive"),
    ],
)
def test_an_invalid_option_names_it_and_the_valid_choices(options: dict, pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        autkit.find_code_automorphisms(_small(), kind="classical", **options)


def test_a_reached_timer_says_so_and_what_the_result_holds() -> None:
    matrix = np.tile(np.eye(30, dtype=np.int8), (1, 2))
    result = autkit.find_code_automorphisms(
        matrix, kind="classical", decompose=False, trials=1, max_vectors=1, threads=1, timeout_sec=4.0
    )
    assert result["status"] == "timeout"
    assert result["raw"]["message"].startswith("timeout_sec=4 was reached before the search finished")
    # The group found before the timer, labelled uncertified; a timer reached before any group leaves no scope.
    group = result["automorphisms"]
    assert group["group_scope"] == ("uncertified" if group["order"] is not None else None)
