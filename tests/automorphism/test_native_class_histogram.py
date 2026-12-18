"""An in-process exhaustive enumeration's class histogram certifies its classes without a second enumeration."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest
from _code_fixtures import CODE_422, hamming_parity, steane

import autkit
from autkit.automorphism import binary_code_helpers, completion
from autkit.automorphism.result import RawLowWeightResult


def _count_streams(monkeypatch):
    calls = []
    real = binary_code_helpers.stream_binary_codeword_weight_histograms

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(completion, "stream_binary_codeword_weight_histograms", counted)
    return calls


@pytest.mark.parametrize("code", [CODE_422, steane()], ids=["422", "steane"])
def test_exhaustive_classes_are_certified_from_the_native_histogram(monkeypatch, code):
    streams = _count_streams(monkeypatch)
    result = autkit.find_code_automorphisms(code, kind="css", seed=7, threads=1)
    assert streams == []
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    raw = result["raw"]
    histogram = raw["exhaustive_weight_counts"]
    rank = int(raw["rows_basis"])
    assert sum(histogram.values()) == (1 << rank) - 1  # every nonzero codeword once


def test_a_store_keeps_the_independent_proof(monkeypatch, tmp_path):
    store = tmp_path / "rows.cw.npz"
    autkit.find_code_automorphisms(steane(), kind="css", store_out=str(store), seed=7, threads=1)
    streams = _count_streams(monkeypatch)
    again = autkit.find_code_automorphisms(steane(), kind="css", store_in=str(store), seed=7, threads=1)
    assert again["automorphisms"]["group_scope"] == "full-code-group"
    assert len(streams) == 1


def test_a_histogram_from_outside_the_process_is_not_used():
    raw = RawLowWeightResult(
        payload={"exhaustive_weight_counts": {"4": 3}, "exhaustive_weight_count_metric": "block-support"},
        rows=np.zeros((0, 12), dtype=np.int8),
        transport="dump_bmat",
    )
    assert completion.native_exhaustive_counts(raw.payload, raw.transport) == (None, "")
    counts, metric = completion.native_exhaustive_counts(raw.payload, "direct_result")
    assert dict(counts) == {"4": 3} and metric == "block-support"


def test_a_class_count_short_of_the_source_histogram_is_not_complete():
    plan = None  # the native histogram replaces the plan's enumeration
    source = MappingProxyType({"8": 3, "4": 2})
    complete, reason = completion._verify_complete_classes(plan, counts={"8": 2}, source_counts=source)
    assert complete is False and "differ" in str(reason)
    complete, reason = completion._verify_complete_classes(plan, counts={"8": 3}, source_counts=source)
    assert complete is True and reason is None


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_generation_certifies_from_the_native_histogram_with_no_second_pass(monkeypatch, method):
    streams = _count_streams(monkeypatch)
    payload, _rows = autkit.find_low_weight_codewords(hamming_parity(), low_weight_method=method, seed=7, threads=1)
    assert payload["completion_mode"] == "exhaustive-rowspace"
    assert payload["desauto_invariant_completeness_verified"] is True
    assert streams == []


def test_a_stern_automorphism_feed_certifies_from_the_native_histogram(monkeypatch):
    streams = _count_streams(monkeypatch)
    result = autkit.find_code_automorphisms(
        hamming_parity(), kind="classical", low_weight_method="stern", seed=7, threads=1
    )
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert streams == []
