"""A search the rowspace enumeration answers says so, and names the sampler settings it did not read."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import golay24

import autkit

GOLAY = golay24()  # rank 12: the enumeration answers at the default max_exhaustive_rows of 28


def _unread(warnings: list[str]) -> str:
    (warning,) = warnings
    assert warning.endswith("pass max_exhaustive_rows=0 to run the sampler")
    return warning.split("these settings were not read: ", 1)[1].split(";", 1)[0]


@pytest.mark.parametrize("backend", ["desauto", "traces"])
def test_an_explicit_sampler_and_its_budgets_are_named(backend: str) -> None:
    # The Stern request, its trial and row budgets ran as nothing, with no warning, under the label "stern".
    result = autkit.find_code_automorphisms(
        GOLAY,
        kind="classical",
        backend=backend,
        low_weight_method="stern",
        trials=3,
        max_vectors=5,
        low_weight_params={"p1": 2, "weightCeiling": 8},
        threads=1,
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["raw"]["low_weight_stop_reason"] == "exhaustive-rowspace"
    assert result["raw"]["low_weight_method"] == "exhaustive"
    # The weight bounds restrict the enumeration's classes: it reads them.
    assert _unread(result["warnings"]) == "low_weight_method='stern', trials, max_vectors, low_weight_params['p1']"


def test_the_standalone_search_names_them_too() -> None:
    payload, rows = autkit.find_low_weight_codewords(GOLAY, trials=3, max_vectors=5, threads=1)
    assert rows.shape == (759, 24)
    assert payload["low_weight_method"] == "exhaustive"
    assert _unread(payload["warnings"]) == "trials, max_vectors"


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"low_weight_method": "random-ge"},
        {"trials": 0},
        {"max_vectors": 0},
        {"stab_trials": 40},
        {"stab_target": 0},
    ],
)
def test_a_setting_that_requests_nothing_is_not_named(options: dict[str, object]) -> None:
    result = autkit.find_code_automorphisms(GOLAY, kind="classical", threads=1, **options)
    assert result["raw"]["low_weight_method"] == "exhaustive"
    assert result["warnings"] == []


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_no_enumeration_runs_the_sampler_as_configured(method: str) -> None:
    payload, rows = autkit.find_low_weight_codewords(
        GOLAY, low_weight_method=method, trials=3, max_vectors=5, max_exhaustive_rows=0, threads=1
    )
    assert payload["low_weight_method"] == method
    assert payload["low_weight_stop_reason"] != "exhaustive-rowspace"
    assert payload["warnings"] == []


def test_a_direct_sum_whose_components_are_all_enumerated_is_named() -> None:
    three = np.kron(np.eye(3, dtype=np.int8), GOLAY)
    result = autkit.find_code_automorphisms(three, kind="classical", trials=3, threads=1)
    assert result["raw"]["direct_sum"]["applied"] is True
    assert _unread(result["warnings"]) == "trials"
