"""Low-weight class-atomic retention, completion, and row-set semantics."""

from __future__ import annotations

import gc
import shutil
import subprocess
import tracemalloc
import weakref
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import REPO_CODES, _canonical_rows, _rowspace, _split_symp, _tripled
from _low_weight_invariant_fixtures import (
    PUBLIC_METHODS,
    SUPPORTED_CELLS,
    fixture_for_representation,
    row_set,
    run_emission,
)
from _test_paths import ROOT

from autkit._linalg.gf2_rref import gf2_rank, gf2_rowspace_membership_mask, gf2_rref_basis, gf2_rref_rows
from autkit._linalg.packing import PackedRows, bitwise_population_count
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import search_options
from autkit.automorphism.binary_code_helpers import enumerate_binary_codewords
from autkit.low_weight import _low_weight_common as lc
from autkit.low_weight import css_split
from autkit.low_weight import finalization as lwf
from autkit.low_weight._low_weight_common import _VERIFY_CHUNK_VALUES, _verify_rows
from autkit.low_weight.css_split import pair_complete_css_rows
from autkit.low_weight.finalization import (
    _block_support_row_weights,
    _rank_supporting_frontier,
    _retain_low_weight_class_candidates,
)
from autkit.low_weight.symplectic_representation import lift_symplectic_rows_to_tripled
from autkit.matrix_io import read_binary_matrix_file
from autkit.quantum.codeword_store import save_low_weight_codewords
from autkit.quantum.pauli_tableau import aut_encode_qpcm

_complete = lwf._complete_rows_for_weights_with_report


def _canon(rows) -> np.ndarray:
    return _canonical_rows(np.asarray(rows, dtype=np.int8))


def _weights(rows) -> list[int]:
    return [int(np.sum(row, dtype=np.int64)) for row in rows]


def _compile_and_run(tmp_path: Path, source: str, include: Path, opt: str = "-O0") -> None:
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    src = tmp_path / "check.cpp"
    src.write_text(source)
    binary = tmp_path / "check"
    cmd = [compiler, "-std=c++17", opt, "-pthread", "-I", str(include), str(src), "-o", str(binary)]
    built = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([str(binary)], check=False, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, (ran.returncode, ran.stderr)


# ---------------------------------------------------------------------------
# Native class-retaining row store
# ---------------------------------------------------------------------------


def test_batched_rank_frontier_absorb_preserves_the_exact_frontier(tmp_path: Path) -> None:
    """Worker shards never run rank-frontier work; the merged store checks once per shard."""
    _compile_and_run(
        tmp_path,
        r"""
#include <cstdint>
#include <set>
#include <utility>
#include <vector>
#include "src/cpp/core/low_weight/row_store.hpp"
using Store = low_weight::ClassRetainingRowDeduper;
static std::set<std::uint64_t> rows_of(const Store& s, std::vector<int>* w = nullptr) {
  std::set<std::uint64_t> out;
  s.for_each_row([&](const std::uint64_t* row, std::size_t, int weight) {
    out.insert(row[0]);
    if (w) w->push_back(weight);
  });
  return out;
}
int main() {
  Store merged;
  merged.configure(0, true, 0, 0, 5U, 5, true);
  Store first;
  first.configure(0, true, 0, 0, 5U, 5, false);
  std::set<std::uint64_t> expected_first;
  for (std::uint64_t bits = 1U; bits < 16U; ++bits) {
    if (!first.insert(&bits, 1U, __builtin_popcountll(bits))) return 1;
    expected_first.insert(bits);
  }
  const std::uint64_t dup = 1U;
  if (first.insert(&dup, 1U, 1)) return 2;
  if (first.rank_frontier_enabled || first.rank_frontier_checks != 0U) return 3;
  merged.absorb(std::move(first));
  if (merged.rank_frontier_checks != 1U || merged.rank_frontier_weight != 0 || merged.size() != 15U) return 4;
  if (rows_of(merged) != expected_first) return 5;
  Store spanning;
  spanning.configure(0, true, 0, 0, 5U, 5, false);
  const std::uint64_t span_bits = 16U;
  if (!spanning.insert(&span_bits, 1U, 1)) return 6;
  merged.absorb(std::move(spanning));
  std::vector<int> weights;
  const std::set<std::uint64_t> expected{1U, 2U, 4U, 8U, 16U};
  if (rows_of(merged, &weights) != expected || weights != std::vector<int>(5, 1)) return 7;
  return (merged.rank_frontier_checks == 2U && merged.rank_frontier_weight == 1) ? 0 : 8;
}
""",
        ROOT,
    )


def test_streamed_classes_preserve_every_discovered_requested_word(tmp_path: Path) -> None:
    """Arbitrary discovery order and shard merging must match an exact set oracle."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    source = tmp_path / "class_prefix_oracle.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <set>
#include <vector>
#include "low_weight/row_store.hpp"
using Store = low_weight::ClassRetainingRowDeduper;
static std::set<std::uint64_t> expected(const std::set<std::uint64_t>& seen, int limit) {
  std::map<int, std::set<std::uint64_t>> classes;
  for (auto row : seen) if (row) classes[__builtin_popcountll(row)].insert(row);
  std::set<std::uint64_t> out;
  for (const auto& entry : classes) {
    if (limit-- == 0) break;
    out.insert(entry.second.begin(), entry.second.end());
  }
  return out;
}
static std::set<std::uint64_t> actual(const Store& store) {
  std::set<std::uint64_t> out;
  store.for_each_row([&](const std::uint64_t* row, std::size_t, int) { out.insert(row[0]); });
  return out;
}
int main() {
  for (int limit : {1, 2, 3, 10}) for (int seed = 0; seed < 8; ++seed) {
    Store serial, merged;
    serial.configure(limit, true, 0, 0, 10);
    merged.configure(limit, true, 0, 0, 10);
    std::vector<std::uint64_t> inputs;
    for (std::uint64_t row = 0; row < 1024; ++row) {
      inputs.push_back(row); inputs.push_back(row);
    }
    std::mt19937 rng(seed);
    std::shuffle(inputs.begin(), inputs.end(), rng);
    std::set<std::uint64_t> seen;
    for (std::size_t begin = 0; begin < inputs.size(); begin += 64) {
      Store shard;
      shard.configure(limit, true, 0, 0, 10);
      for (std::size_t i = begin; i < std::min(begin + 64, inputs.size()); ++i) {
        auto row = inputs[i]; int weight = __builtin_popcountll(row);
        const auto before = actual(serial);
        const bool reject = serial.rejects_without_allocation(weight);
        serial.insert(&row, 1, weight);
        if (reject && actual(serial) != before) return 1;
        shard.insert(&row, 1, weight);
        seen.insert(row);
        if (actual(serial) != expected(seen, limit)) return 2;
      }
      merged.absorb(std::move(shard));
      if (actual(merged) != expected(seen, limit)) return 3;
    }
    if (serial.guard_pruned_rows || serial.row_cap_pruned_rows) return 4;
  }
}
""")
    binary = tmp_path / "class_prefix_oracle"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(ROOT / "src/cpp/core"), str(source), "-o", str(binary)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, timeout=60)


# ---------------------------------------------------------------------------
# Completion
# ---------------------------------------------------------------------------


def test_completion_param_keys_are_exact() -> None:
    assert lc._param_value({"autkitCompleteRank": 2}, "autkitCompleteRank", 8) == 2
    assert lc._canonical_param_map({"autkitCompleteRank": 2}, method="stern", allowed_keys=("autkitCompleteRank",)) == {
        "autkitCompleteRank": 2
    }
    with pytest.raises(ValueError, match="unknown"):
        lc._canonical_param_map({"autkit_complete_rank": 2}, method="stern", allowed_keys=("autkitCompleteRank",))


@pytest.mark.parametrize(
    ("basis", "weights", "kwargs", "expected"),
    [
        (np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], np.int8), {4}, {}, None),
        # Pivot subsets keep working above the full-rank limit.
        (np.eye(8, dtype=np.int8), {1}, {"combination_limit": 64}, np.eye(8, dtype=np.int8)),
    ],
    ids=["hamming-full-rank", "pivot-above-rank-limit"],
)
def test_completion_rows_are_deterministic(basis, weights, kwargs, expected) -> None:
    serial, _ = _complete(basis, weights, rank_limit=3, **kwargs)
    repeated, _ = _complete(basis, weights, rank_limit=3, **kwargs)
    assert np.array_equal(_canon(serial), _canon(repeated))
    if expected is not None:
        assert np.array_equal(_canon(serial), _canonical_rows(expected))


def test_completion_refusals_report_inexact_modes(monkeypatch) -> None:
    rows, report = _complete(np.zeros((0, 4), dtype=np.int8), {1}, rank_limit=0, combination_limit=64)
    assert rows == [] and report["completion_exact"] is False
    assert report["completion_mode"] == "disabled-rank-limit"

    def fail_count(*_args, **_kwargs):
        raise AssertionError("combination count should not run when the pivot-subset cap is disabled")

    monkeypatch.setattr(lwf, "_completion_subset_candidate_count", fail_count)
    rows, report = _complete(np.eye(300, dtype=np.int8), {1}, rank_limit=3, combination_limit=0)
    assert rows == [] and report["completion_exact"] is False
    assert report["completion_mode"] == "skipped-combination-limit"
    assert report["completion_candidate_space"] == 0


def test_pivot_subset_completion_includes_larger_coefficient_subsets_and_affordable_classes() -> None:
    rows, _ = _complete(np.eye(6, dtype=np.int8), {2}, rank_limit=3, combination_limit=64)
    assert len(rows) == 15 and set(_weights(rows)) == {2}

    basis = np.eye(8, dtype=np.int8)
    rows, report = _complete(basis, {1, 4}, rank_limit=3, combination_limit=8)
    assert np.array_equal(_canon(rows), _canonical_rows(basis))
    assert report["completion_exact"] is False
    assert report["completion_mode"] == "partial-pivot-combinations"
    assert report["completion_candidate_space"] == 8
    assert report["completion_attempted_weight_classes"] == [1]
    assert report["completion_skipped_weight_classes"] == [4]


def test_pivot_subset_completion_matches_gray_code_enumeration() -> None:
    """Both exact strategies must produce the same row set for any class mix."""
    rng = np.random.default_rng(11)
    for _ in range(6):
        basis = gf2_rref_rows(rng.integers(0, 2, size=(rng.integers(3, 9), rng.integers(8, 20)), dtype=np.int8))
        if int(basis.shape[0]) == 0:
            continue
        words = enumerate_binary_codewords(basis)
        word_weights = np.sum(words, axis=1, dtype=np.int64)
        positive = sorted({int(w) for w in word_weights.tolist() if w > 0})
        for requested in ({positive[0]}, set(positive[:2]), set(positive)):
            subset_rows = lwf._completion_rows_for_pivot_subsets(basis, requested)
            reference = words[np.isin(word_weights, sorted(requested)) & np.any(words, axis=1)]
            assert {np.asarray(r, dtype=np.int8).tobytes() for r in subset_rows} == {
                np.asarray(r, dtype=np.int8).tobytes() for r in reference
            }


def test_completion_report_prefers_smaller_candidate_space() -> None:
    basis = np.eye(12, dtype=np.int8)
    rows_small, report_small = _complete(basis, {1}, rank_limit=12)
    assert (report_small["completion_mode"], report_small["completion_exact"]) == ("pivot-combinations", True)
    assert report_small["completion_candidate_space"] == 12 and len(rows_small) == 12

    rows_full, report_full = _complete(np.eye(6, dtype=np.int8), {1, 2, 3, 4, 5, 6}, rank_limit=6)
    assert (report_full["completion_mode"], report_full["completion_exact"]) == ("packed-rowspace", True)
    assert len(rows_full) == 63


def test_completion_default_refuses_before_enumerator_and_cache_distinguishes_unsafe_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis = np.eye(20, dtype=np.int8)
    entered: list[set[int]] = []

    def fake_pivot_completion(_basis: np.ndarray, requested: set[int], **_kwargs: object) -> list[np.ndarray]:
        entered.append(set(requested))
        return []

    monkeypatch.setattr(lwf, "_completion_rows_for_pivot_subsets", fake_pivot_completion)
    # The default cap is RAM/cgroup derived; pin it through its override.
    monkeypatch.setenv("AUTKIT_MEMORY_BUDGET_MB", "8")
    cache: dict[object, object] = {}

    rows_safe, report_safe = lwf._complete_rows_for_weights_with_report_cached(cache, basis, {10}, rank_limit=20)
    assert rows_safe == [] and entered == []
    assert report_safe["completion_mode"] == "skipped-memory-budget"
    assert report_safe["completion_exact"] is False
    assert report_safe["completion_memory_budget_bytes"] == 8 << 20
    assert report_safe["completion_memory_budget_source"] == "default-safety-cap"

    rows_unsafe, report_unsafe = lwf._complete_rows_for_weights_with_report_cached(
        cache, basis, {10}, rank_limit=20, max_bytes=0
    )
    # The packed rowspace kernel serves this rank, so the Python enumerator is not entered.
    assert len(rows_unsafe) == 184756 and entered == []
    # The reserved timing accumulator is not a memoized completion result.
    assert len([key for key in cache if key != lwf.COMPLETION_SECONDS_CACHE_KEY]) == 2
    assert (report_unsafe["completion_mode"], report_unsafe["completion_exact"]) == ("packed-rowspace", True)
    assert report_unsafe["completion_memory_budget_source"] == "unsafe-override-unbounded"
    assert report_unsafe["completion_memory_limited"] is False


def test_packed_membership_mask_matches_unpacked_reference() -> None:
    rng = np.random.default_rng(7)
    for cols in (5, 8, 9, 63, 64, 65, 130):
        rows = rng.integers(0, 2, size=(64, cols), dtype=np.int8)
        basis, pivots = gf2_rref_basis(rows[:8])
        candidates = np.vstack([rows, basis]) if int(basis.shape[0]) else rows
        mask = gf2_rowspace_membership_mask(basis, np.asarray(pivots), candidates)
        rank = gf2_rank(basis)
        reference = [gf2_rank(np.vstack([basis, row])) == rank for row in candidates]
        assert mask.tolist() == reference


# ---------------------------------------------------------------------------
# Class retention: prefix vs frontier
# ---------------------------------------------------------------------------


def _rows(*bits: str) -> list[np.ndarray]:
    return [np.array([int(c) for c in b], dtype=np.int8) for b in bits]


def test_retain_low_weight_class_candidates_keeps_whole_requested_classes() -> None:
    rows = _rows("1000", "0100", "1100", "1010", "1110")
    common = dict(input_rank=4, cols=4, basis=None, completion_rank=0)
    kept, report = _retain_low_weight_class_candidates(rows, [1, 1, 2, 2, 3], class_count=2, **common)
    assert _weights(kept) == [1, 1, 2, 2]
    assert report["retained_weight_classes"] == [1, 2]
    assert report["discarded_non_retained_weight_rows"] == 1
    assert (report["accepted_rows_before_class_filter"], report["accepted_rows_after_class_filter"]) == (5, 4)

    # class_count=0 keeps the rank-supporting frontier.
    kept, report = _retain_low_weight_class_candidates(_rows("1000", "0110", "1110"), class_count=0, **common)
    assert _weights(kept) == [1, 2]
    assert report["retained_weight_classes"] == report["rank_supporting_weight_classes"] == [1, 2]
    assert report["rank_support_span_rank"] == 2
    assert report["discarded_non_retained_weight_rows"] == 1


def test_requested_class_prefix_survives_exact_lowest_class_span() -> None:
    """A positive class count is a prefix request: proving the lowest class spans must not narrow it."""
    rows = _rows("100", "010", "001", "110", "101", "011", "111")
    kept, report = _retain_low_weight_class_candidates(
        rows, class_count=2, input_rank=3, cols=3, basis=np.eye(3, dtype=np.int8), completion_rank=3
    )
    assert report["completed_lowest_class_spans_input_rank"] is True
    assert report["lowest_class_span_rank"] == 3
    assert report["retained_weight_classes"] == [1, 2]
    assert sorted(_weights(kept)) == [1, 1, 1, 2, 2, 2]
    assert report["discarded_non_retained_weight_rows"] == 1


def test_frontier_request_collapses_to_the_spanning_lowest_class() -> None:
    rows = _rows("100", "010", "001", "110", "111")
    kept, report = _retain_low_weight_class_candidates(
        rows, class_count=0, input_rank=3, cols=3, basis=np.eye(3, dtype=np.int8), completion_rank=3
    )
    assert report["stable_rank_support_applied"] is True
    assert report["lowest_class_span_rank"] == report["rank_support_span_rank"] == 3
    assert report["retained_weight_classes"] == report["rank_supporting_weight_classes"] == [1]
    assert _weights(kept) == [1, 1, 1]


def test_exhaustive_tb2_generation_retains_the_requested_class_prefix() -> None:
    kwargs = dict(max_exhaustive_rows=4, max_vectors=0, low_weight_class_count=3, stab_trials=1, stab_target=0)
    payload, vectors = af.find_low_weight_codewords(
        np.eye(4, 8, dtype=np.int8), low_weight_method="random-ge", threads=1, tb=2, progress=False, **kwargs
    )
    assert payload["retained_weight_classes"] == [1, 2, 3]
    assert payload["weight_count_metric"] == "block-support"
    # C(4,1) + C(4,2) + C(4,3) rows of block support 1, 2 and 3; never the zero word.
    assert payload["weight_counts"] == {"1": 4, "2": 6, "3": 4}
    assert int(vectors.shape[0]) == 14


@pytest.mark.parametrize("method", ("random-ge", "stern"))
@pytest.mark.parametrize("class_count", (2, 3))
@pytest.mark.parametrize("tb", (1, 3), ids=("direct-sum", "Steane"))
def test_small_completion_recovers_requested_classes(method: str, class_count: int, tb: int) -> None:
    if tb == 1:
        generator = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
        expected_counts = {2: 2, 4: 1}
    else:
        simplex = np.array([[1, 1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
        generator = _tripled(_split_symp(simplex, simplex))
        # Seven pure X, pure Z and equal X/Z words; 7*6 unequal pairs.
        expected_counts = {8: 21, 12: 42}
    oracle = {tuple(row) for row in _rowspace(generator) if any(row)}
    assert {weight: sum(sum(row) == weight for row in oracle) for weight in expected_counts} == expected_counts
    payload, vectors = af.find_low_weight_codewords(
        generator,
        low_weight_method=method,
        low_weight_class_count=class_count,
        tb=tb,
        completion_mode="auto-small",
        trials=64,
        threads=1,
        seed=7,
        low_weight_timeout_sec=10,
    )
    # Exactly two classes exist, so asking for a third must return the same
    # exhaustive nonzero set, with no invented class or discarded cross-sum.
    assert {tuple(row) for row in vectors if any(row)} == oracle
    assert payload["completion_exact"] is True
    assert {int(w): int(c) for w, c in payload["hamming_weight_counts"].items() if int(w) > 0} == expected_counts


def _finish(sampled, basis, *, tb=1, **kwargs):
    rows, report = lwf._finish_verified_search(
        sampled,
        basis=basis,
        cols=basis.shape[1],
        rank=3,
        class_count=2,
        completion_rank=3,
        completion_combination_limit=100,
        max_vectors_eff=0,
        tb_eff=tb,
        candidate_rows=len(sampled),
        **kwargs,
    )
    return rows.dense(), report


@pytest.mark.parametrize("outcome", ("lighter", "frontier", "memory"))
def test_prefix_discovery_reselects_lighter_classes_or_withholds_proof(monkeypatch, outcome: str) -> None:
    basis = np.eye(3, dtype=np.int8)
    sampled = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=np.int8)
    if outcome == "frontier":
        basis = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [1, 1, 0, 1]], dtype=np.int8)
        sampled = basis.copy()
    if outcome == "memory":

        def refuse(*args, **kwargs):
            raise ValueError("exact Gray-code streaming memory preflight failed")

        monkeypatch.setattr(lwf, "stream_binary_codeword_weight_histograms", refuse)
    rows, report = _finish(sampled, basis)
    assert report["completion_exact"] is (outcome != "memory")
    if outcome != "memory":
        assert {tuple(row) for row in rows} == {tuple(row) for row in _rowspace(basis) if 0 < sum(row) <= 2}
        assert report["retained_weight_classes"] == report["completion_weight_classes"] == [1, 2]
        # Completion can change the final class policy, not search-stage counts.
        assert report["accepted_rows_before_class_filter"] == len(sampled)
        assert report["accepted_rows_before_completion"] == len(sampled)
        assert report["completion_rows_added"] == len({tuple(row) for row in rows} - {tuple(row) for row in sampled})
    else:
        assert {tuple(row) for row in sampled} <= {tuple(row) for row in rows}
        assert report["completion_mode"] == "skipped-prefix-resource"


@pytest.mark.parametrize("tb", (2, 3))
def test_prefix_bounds_use_native_support_when_retaining_hamming_classes(tb: int) -> None:
    symp = np.hstack((np.eye(3, dtype=np.int8), np.zeros((3, 3), dtype=np.int8)))
    basis = _tripled(symp) if tb == 3 else symp
    sampled = np.vstack((basis, basis[0] ^ basis[1]))
    rows, report = _finish(sampled, basis, tb=tb, weight_metric="hamming", weight_ceiling=2)
    scale = 2 if tb == 3 else 1
    assert {tuple(row) for row in rows} == {tuple(row) for row in _rowspace(basis) if 0 < sum(row) <= 2 * scale}
    assert report["retained_weight_classes"] == [scale, 2 * scale]
    assert report["completion_exact"] is (tb == 3)
    if tb == 2:
        # General two-block inputs have no fixed Hamming/support ratio.
        assert report["completion_mode"] == "skipped-prefix-metric"


# ---------------------------------------------------------------------------
# Transport parity: generation API vs combined automorphism API
# ---------------------------------------------------------------------------

_SEARCH = dict(tb=1, seed=1, threads=1, trials=8, low_weight_timeout_sec=0.0, stab_trials=1, stab_target=0)
_SEARCH["low_weight_method"] = "random-ge"
_NON_SPANNING = np.array([[1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 1, 1]], dtype=np.int8)


def _generate(matrix: np.ndarray, *, class_count: int, max_exhaustive_rows: int = 21, **overrides: object):
    return af.find_low_weight_codewords(
        matrix, low_weight_class_count=class_count, max_exhaustive_rows=max_exhaustive_rows, **{**_SEARCH, **overrides}
    )


def _combined(matrix: np.ndarray, *, class_count: int, max_exhaustive_rows: int = 21, **overrides: object):
    return af.find_automorphisms(
        matrix,
        backend="none",
        low_weight_class_count=class_count,
        max_exhaustive_rows=max_exhaustive_rows,
        **{**_SEARCH, **overrides},
    )


@pytest.mark.parametrize(("class_count", "expected_rows", "expected_classes"), [(1, 759, [8]), (2, 3335, [8, 12])])
def test_exhaustive_transports_retain_the_same_golay_classes(
    class_count: int, expected_rows: int, expected_classes: list[int]
) -> None:
    matrix = read_binary_matrix_file(REPO_CODES / "eqr/n24_k12_d8/h.npy")
    generated, rows = _generate(matrix, class_count=class_count)
    combined = _combined(matrix, class_count=class_count)
    assert generated["heuristic_ge_backend"] == combined["heuristic_ge_backend"] == "exhaustive"
    assert rows.shape == (expected_rows, 24)
    assert int(combined["rows_v"]) == expected_rows
    assert generated["retained_weight_classes"] == combined["retained_weight_classes"] == expected_classes


@pytest.mark.parametrize("max_exhaustive_rows", [21, 0], ids=["exhaustive", "forced-heuristic"])
def test_positive_retention_reaches_a_rank_supporting_frontier(max_exhaustive_rows: int) -> None:
    generated, rows = _generate(_NON_SPANNING, class_count=1, max_exhaustive_rows=max_exhaustive_rows)
    combined = _combined(_NON_SPANNING, class_count=1, max_exhaustive_rows=max_exhaustive_rows)
    for payload in (generated, combined):
        assert (payload["heuristic_ge_backend"] == "exhaustive") is (max_exhaustive_rows > 0)
        assert payload["retained_weight_classes"] == payload["rank_supporting_weight_classes"] == [2, 3]
        assert int(payload["rank_support_span_rank"]) == 3
    assert gf2_rank(rows) == 3
    assert rows.shape[0] == int(combined["rows_v"])
    if max_exhaustive_rows:
        assert rows.shape[0] == 3
        assert generated["completion_spans_input_rank"] is combined["completion_spans_input_rank"] is True


@pytest.mark.parametrize(
    ("rows_basis", "span", "expected"),
    [(3, 3, True), (3, 2, False), (3, None, False), (3, "invalid", False)]
    + [(bad, 3, False) for bad in (None, "invalid", -1)],
)
def test_retained_span_certificate_fails_closed(rows_basis: object, span: object, expected: bool) -> None:
    payload: dict[str, object] = {"native_class_retention_applied": True}
    if rows_basis is not None:
        payload["rows_basis"] = rows_basis
    if span is not None:
        payload["rank_support_span_rank"] = span
    search_options._annotate_low_weight_payload(payload, requested_lw_mode="exhaustive", native_lw_mode="exhaustive")
    assert payload["completion_spans_input_rank"] is expected


def test_exhaustive_tb3_retention_uses_block_support_weight() -> None:
    h = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
    zero = np.zeros_like(h)
    qpcm = aut_encode_qpcm(np.block([[h, zero], [zero, h]]).astype(np.int8))
    full, full_rows = _generate(qpcm, class_count=0, tb=3)
    weights = [int(weight) for weight in _block_support_row_weights(full_rows, 3)]
    frontier, span, _lowest_rank = _rank_supporting_frontier(
        list(full_rows), weights, cols=21, input_rank=int(full["rows_basis"])
    )
    generated, rows = _generate(qpcm, class_count=1, tb=3)
    combined = _combined(qpcm, class_count=1, tb=3)
    assert (sorted(frontier), span) == ([4], 6)
    assert generated["retained_weight_classes"] == combined["retained_weight_classes"] == [4]
    assert rows.shape == (21, 21)
    assert int(combined["rows_v"]) == 21
    assert gf2_rank(rows) == 6


@pytest.mark.parametrize("threads", [1, 4])
# One packed word at tb=1 with 40 extra columns; two or more otherwise.
@pytest.mark.parametrize("extra_cols", [40, 60])
@pytest.mark.parametrize("tb", [1, 3])
def test_exhaustive_worker_paths_match_all_subset_sums(threads: int, extra_cols: int, tb: int) -> None:
    """Every worker count and row width must emit every nonzero sum and never the zero word."""
    rank = 18  # 2^18 states: one worker per 2^16 states, so four can run
    rng = np.random.default_rng(17)
    x = np.hstack([np.eye(rank, dtype=np.uint8), rng.integers(0, 2, (rank, extra_cols), dtype=np.uint8)])
    z = np.hstack([np.zeros((rank, rank), dtype=np.uint8), rng.integers(0, 2, (rank, extra_cols), dtype=np.uint8)])
    matrix = x if tb == 1 else np.hstack([x, z, x ^ z])
    coefficients = ((np.arange(1, 1 << rank)[:, None] >> np.arange(rank)) & 1).astype(np.uint8)
    expected = {row.tobytes() for row in (coefficients @ matrix) % 2}

    payload, rows = _generate(
        matrix.astype(np.int8),
        class_count=matrix.shape[1],
        max_exhaustive_rows=rank,
        threads=threads,
        tb=tb,
        max_vectors=0,
    )
    assert payload["heuristic_ge_backend"] == "exhaustive"
    assert payload["effective_threads"] == threads
    assert len(rows) == len(expected) == (1 << rank) - 1
    assert {row.tobytes() for row in rows.astype(np.uint8)} == expected


# ---------------------------------------------------------------------------
# V8 row-set semantics: one copy per distinct row in every lane and store
# ---------------------------------------------------------------------------


def _packed_key_count(rows: np.ndarray) -> int:
    matrix = np.ascontiguousarray(np.asarray(rows, dtype=np.uint8) & 1)
    if matrix.shape[0] == 0:
        return 0
    packed = np.packbits(matrix, axis=1, bitorder="little")
    return int(np.unique(packed.view(np.dtype((np.void, packed.shape[1]))).reshape(-1)).size)


def _assert_unique_payload_store(payload: dict[str, object], dumped: np.ndarray, stored: np.ndarray | None) -> None:
    assert stored is not None
    assert dumped.shape[0] > 0
    assert int(dumped.shape[0]) == _packed_key_count(dumped)
    assert int(stored.shape[0]) == _packed_key_count(stored)
    assert row_set(dumped) == row_set(stored)
    assert int(payload["codeword_output_rows"]) == int(stored.shape[0])


SUCCESS_CASES = tuple(
    (method, representation, class_count)
    for class_count in (0, 1)
    for method, representation in sorted(SUPPORTED_CELLS)
    if not (method == "random-ge" and representation == "symplectic" and class_count > 0)
)


@pytest.mark.parametrize(
    ("method", "representation", "class_count"),
    SUCCESS_CASES,
    ids=[f"{m}-{r}-classes-{c}" for m, r, c in SUCCESS_CASES],
)
def test_every_supported_retention_lane_emits_one_copy_per_row(
    tmp_path: Path, method: str, representation: str, class_count: int
) -> None:
    payload, dumped, stored = run_emission(
        fixture_for_representation("c422", representation),
        method=method,
        representation=representation,
        output_dir=tmp_path,
        tag="rows",
        save_store=True,
        class_count=class_count,
    )
    _assert_unique_payload_store(payload, dumped, stored)


@pytest.mark.parametrize("class_count", [0, 1])
def test_random_ge_symplectic_generation_only_lane_emits_lifted_set(tmp_path: Path, class_count: int) -> None:
    payload, dumped, stored = run_emission(
        fixture_for_representation("c422", "symplectic"),
        method="random-ge",
        representation="symplectic",
        output_dir=tmp_path,
        tag="generation-only",
        backend="none",
        save_store=True,
        class_count=class_count,
    )
    assert payload["lw_rows_lifted_to_tripled"] is True
    _assert_unique_payload_store(payload, dumped, stored)


def test_random_ge_symplectic_refuses_positive_class_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_emission(
            fixture_for_representation("c422", "symplectic"),
            method="random-ge",
            representation="symplectic",
            output_dir=tmp_path,
            tag="refused",
            save_store=True,
            class_count=1,
        )


@pytest.mark.parametrize(("method", "representation"), sorted(SUPPORTED_CELLS))
def test_larger_budget_append_is_the_distinct_set_union(tmp_path: Path, method: str, representation: str) -> None:
    matrix = fixture_for_representation("c422", representation)
    common = dict(method=method, representation=representation, output_dir=tmp_path)
    _, _, stored_small = run_emission(matrix, tag="store", save_store=True, trials=8, **common)
    assert stored_small is not None
    _, dumped_large, _ = run_emission(matrix, tag="larger-run", trials=64, **common)
    payload_final, _, stored_final = run_emission(
        matrix, tag="store", save_store=True, append_store=True, trials=64, **common
    )
    assert stored_final is not None
    expected = row_set(stored_small) | row_set(dumped_large)
    assert row_set(stored_final) == expected
    assert int(stored_final.shape[0]) == len(expected) == _packed_key_count(stored_final)
    assert int(payload_final["codeword_output_rows"]) == len(expected)
    overlap = len(row_set(stored_small) & row_set(dumped_large))
    assert int(payload_final["codeword_output_duplicate_rows_removed"]) >= overlap


@pytest.mark.parametrize("method", PUBLIC_METHODS)
@pytest.mark.parametrize("threads", [1, 2])
def test_high_symmetry_duplicate_forcing_retains_one_distinct_row(tmp_path: Path, method: str, threads: int) -> None:
    x = np.ones((1, 6), dtype=np.int8)
    tripled = np.hstack([x, np.zeros_like(x), x]).astype(np.int8)
    payload, dumped, stored = run_emission(
        tripled,
        method=method,
        representation="tripled",
        output_dir=tmp_path,
        tag=method,
        save_store=True,
        trials=64,
        max_exhaustive_rows=0,
        threads=threads,
    )
    _assert_unique_payload_store(payload, dumped, stored)
    positive = dumped[np.any(dumped, axis=1)]
    assert np.array_equal(positive, tripled)
    if method == "random-ge":
        assert int(payload["low_weight_trials_done"]) > 1
        assert int(payload["low_weight_candidate_rows"]) == 1
    else:
        assert int(payload["duplicate_rows"]) > 0


def test_css_pair_completion_and_symplectic_lift_preserve_cardinality() -> None:
    x_unique = np.asarray([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.int8)
    z_unique = np.asarray([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int8)
    x_repeated = np.vstack([x_unique, x_unique, x_unique[:1]])
    z_repeated = np.vstack([z_unique, z_unique[:1], z_unique])

    mixed, report = pair_complete_css_rows(x_repeated, z_repeated, weights_keep={2, 3, 4})
    assert (int(report["x_rows"]), int(report["z_rows"])) == (2, 2)
    assert int(report["survivors"]) == int(mixed.shape[0])
    assert mixed.shape[0] == _packed_key_count(mixed) > 0

    zeros = np.zeros_like(x_unique)
    symplectic = np.vstack([np.hstack([x_unique, zeros]), np.hstack([zeros, z_unique]), mixed]).astype(np.int8)
    assert symplectic.shape[0] == _packed_key_count(symplectic)
    lifted = lift_symplectic_rows_to_tripled(symplectic)
    assert lifted.shape[0] == symplectic.shape[0] == _packed_key_count(lifted)
    assert np.array_equal(lifted[:, : symplectic.shape[1]], symplectic)


@pytest.mark.parametrize("representation", ["css-split", "lc-css-split"])
def test_completed_css_assembly_and_store_remain_distinct(tmp_path: Path, representation: str) -> None:
    payload, dumped, stored = run_emission(
        fixture_for_representation("steane", representation),
        method="stern",
        representation=representation,
        output_dir=tmp_path,
        tag=representation,
        save_store=True,
        class_count=1,
    )
    _assert_unique_payload_store(payload, dumped, stored)
    assert payload["completion_exact"] is True
    css_report = payload["css_split"]
    assert min(int(css_report[k]) for k in ("pure_rows_x", "pure_rows_z", "mixed_rows")) > 0
    assert int(css_report["assembled_rows"]) == int(dumped.shape[0])


# ---------------------------------------------------------------------------
# Bounded live row storage
# ---------------------------------------------------------------------------


def _traced_peak(fn):
    gc.collect()
    tracemalloc.start()
    try:
        out = fn()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("packed", [False, True])
def test_verification_bounds_live_rows(packed: bool) -> None:
    """Dense input is packed into one owner chunk by chunk; packed input is adopted in place."""
    rows = np.random.default_rng(19).integers(0, 2, (12_000, 432), dtype=np.int8)
    if not packed:
        rows[::7] = 0
    expected = rows[rows.any(axis=1)].copy()
    candidates = PackedRows.from_dense(rows) if packed else rows
    basis, pivots = np.eye(432, dtype=np.int8), np.arange(432, dtype=np.int64)
    (accepted, zero_rows, invalid_rows), peak = _traced_peak(
        lambda: _verify_rows(candidates, basis=basis, rowspace_pivots=pivots, cols=432, weight_metric="hamming", tb=1)
    )
    assert invalid_rows == 0
    assert zero_rows == int(rows.shape[0]) - int(expected.shape[0])
    assert np.array_equal(accepted.rows.dense(), expected)
    if packed:
        assert accepted.rows.words is candidates.words
    bound = 2 * _VERIFY_CHUNK_VALUES + (0 if packed else int(rows.nbytes))
    assert int(peak) <= bound


@pytest.mark.parametrize(
    "malformed",
    (
        np.asarray([[2, 0, 0, 0]], dtype=np.int64),
        np.asarray([[-1, 0, 0, 0]], dtype=np.int64),
        np.asarray([[256, 0, 0, 0]], dtype=np.uint16),
        np.asarray([[0.5, 0.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[-1, 0, 0, 0]], dtype=np.int8),
        np.asarray([[2, 0, 0, 0]], dtype=np.int8),
    ),
)
def test_verification_rejects_nonbinary_rows_before_narrowing(malformed: np.ndarray) -> None:
    valid = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=malformed.dtype)
    candidates = np.concatenate((valid[:1], malformed, valid[1:]), axis=0)
    accepted, zero_rows, invalid_rows = _verify_rows(
        candidates,
        basis=np.eye(4, dtype=np.int8),
        rowspace_pivots=np.arange(4, dtype=np.int64),
        cols=4,
        weight_metric="hamming",
        tb=1,
    )
    assert np.array_equal(accepted.rows.dense(), np.asarray([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.int8))
    assert (zero_rows, invalid_rows) == (0, 1)


def _wide_unique_rows() -> np.ndarray:
    rows = np.zeros((1200, 4320), dtype=np.int8)
    indices = np.arange(1200)
    for offset in (0, 1200, 2400):
        rows[indices, indices + offset] = 1
    return rows


@pytest.mark.medium
def test_wide_packed_save_has_one_owned_dense_normalization(tmp_path: Path) -> None:
    rows = _wide_unique_rows()
    row_bytes = int(rows.nbytes)
    written, peak = _traced_peak(lambda: save_low_weight_codewords(tmp_path / "w.cw.npz", rows, storage="packed"))
    assert int(written["rows"]) == int(rows.shape[0])
    assert int(written["duplicate_rows_removed"]) == 0
    assert row_bytes + int(peak) <= int(2.5 * row_bytes) + 256 * 1024


def test_css_assembly_releases_side_owners_before_tripled_lift(monkeypatch) -> None:
    n = 32
    side_output = {"x": np.eye(2, n, dtype=np.int8), "z": np.eye(2, n, k=2, dtype=np.int8)}
    owners: dict[str, weakref.ReferenceType[np.ndarray]] = {}

    def run_side(matrix, *, side, seed, low_weight_class_count, weight_ceiling):
        native = {"iterCount": 4, "lowWeightTimeoutSec": 0.0, "stabTrials": 1, "stabTarget": 0}
        payload = {"completion_exact": True, "input_rank": 2, "native_params": native, "low_weight_trials_done": 4}
        payload |= {"low_weight_stability_enabled": False, "low_weight_stop_reason": "trial-budget"}
        return payload, side_output[side]

    def fake_pair(x_rows, z_rows, *, weights_keep, block_rows):
        owners["x"], owners["z"] = weakref.ref(x_rows), weakref.ref(z_rows)
        mixed = np.hstack([x_rows[:2], z_rows[:2]])
        mixed = mixed[np.isin((mixed[:, :n] | mixed[:, n:]).astype(bool).sum(axis=1), list(weights_keep))]
        owners["mixed"] = weakref.ref(mixed)
        return mixed, {"exact": True, "survivors": int(mixed.shape[0])}

    def checked_lift(assembled):
        gc.collect()
        assert all(owner() is None for owner in owners.values())
        return lift_symplectic_rows_to_tripled(assembled)

    monkeypatch.setattr(css_split, "pair_complete_css_rows", fake_pair)
    monkeypatch.setattr(css_split, "lift_symplectic_rows_to_tripled", checked_lift)
    payload, tripled = css_split.generate_css_split_low_weight(
        side_output["x"].copy(),
        side_output["z"].copy(),
        run_side=run_side,
        seed=3,
        low_weight_class_count=1,
        completion_rank=0,
    )
    assert tripled.shape == (4, 3 * n)
    assert int(payload["css_split"]["assembled_rows"]) == 4


# ---------------------------------------------------------------------------
# Packed native-row prefilter: dedup, class-atomic caps, OOM refusal
# ---------------------------------------------------------------------------


def _prefilter(dense: np.ndarray, *, max_vectors: int = 0, **kwargs):
    out = lc._prefilter_packed_native_rows(PackedRows.from_dense(dense), max_vectors=max_vectors, **kwargs)
    assert out is not None
    return out, out.rows.dense()


def _tuple_set(matrix: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(int(x) for x in row) for row in np.asarray(matrix, dtype=np.int8)}


def _staircase(*weights: int) -> np.ndarray:
    """Distinct 8-column rows; a repeated weight shifts the run so rows stay distinct."""
    rows, seen = [], {}
    for w in weights:
        shift = seen.get(w, 0)
        seen[w] = shift + 1
        row = np.zeros(8, dtype=np.int8)
        row[shift : shift + w] = 1
        rows.append(row)
    return np.asarray(rows, dtype=np.int8)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_portable_population_count_matches_python(dtype: type[np.unsignedinteger]) -> None:
    values = np.random.default_rng(7).integers(0, np.iinfo(dtype).max, size=(17, 5), dtype=dtype)
    expected = np.vectorize(lambda value: int(value).bit_count(), otypes=[np.uint8])(values)
    assert np.array_equal(bitwise_population_count(values), expected)


def test_class_atomic_cap_never_splits_a_weight_class() -> None:
    # A cap of 3 lands inside the weight-2 class; the boundary extends to the full class.
    out, kept = _prefilter(_staircase(1, 1, 2, 2, 2, 3), max_vectors=3)
    assert sorted(int(r.sum()) for r in kept) == [1, 1, 2, 2, 2]
    assert out.rows_dropped == 1


@pytest.mark.parametrize("tb", [2, 3])
def test_class_atomic_cap_uses_block_support_for_grouped_layouts(tb: int) -> None:
    block_cols = 4
    dense = np.zeros((3, tb * block_cols), dtype=np.int8)
    # Rows 0 and 1 are support-weight 1 with different Hamming weights; a raw
    # Hamming prefilter would split this search-metric class.
    dense[0, [block * block_cols for block in range(tb)]] = 1
    dense[1, 1] = 1
    dense[2, [2, 3]] = 1  # support-weight 2
    out, kept = _prefilter(dense, max_vectors=1, tb=tb)
    assert out.rows_dropped == 1
    assert _tuple_set(kept) == _tuple_set(dense[:2])


def test_budget_degradation_drops_whole_classes_highest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    # The weight pass needs 192 bytes here; that budget retains two classes, not three.
    monkeypatch.setattr(lc, "exact_enumeration_memory_budget_bytes", lambda _request=0: 192)
    out, kept = _prefilter(_staircase(1, 1, 2, 3))
    assert out.memory_limited is True
    assert sorted(int(r.sum()) for r in kept) == [1, 1, 2]
    assert out.rows_dropped == 1


def test_too_small_budget_refuses_before_the_weight_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc, "exact_enumeration_memory_budget_bytes", lambda _request=0: 191)
    with pytest.raises(RuntimeError, match=r"stage=packed-popcount.*memory_budget_bytes=191"):
        _prefilter(np.eye(4, 8, dtype=np.int8))


def test_finish_payload_records_prefilter_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTKIT_MEMORY_BUDGET_MB", "128")
    dense = _staircase(1, 2, 3)
    payload_raw = {"rows_v": dense.shape[0], "packed_row_words": 1, "weight_counts": {}}
    payload, vectors = lc._finish_native_low_weight_payload(
        payload_raw, PackedRows.from_dense(dense).words, params={}, cols=8, elapsed_sec=0.1, max_vectors=2
    )
    assert payload["packed_prefilter_input_rows"] == dense.shape[0]
    assert payload["packed_prefilter_rows_dropped"] == 1
    assert payload["rows_v"] == vectors.shape[0] == 2
    assert vectors.dense().tolist() == dense[:2].tolist()
    assert payload["postprocess_memory_budget_bytes"] == 128 * 1024 * 1024


def test_frontier_scan_reports_the_lowest_class_span_rank() -> None:
    from autkit._linalg.gf2_rref import gf2_rank
    from autkit.low_weight.finalization import _rank_supporting_frontier

    rng = np.random.default_rng(17)
    basis = rng.integers(0, 2, size=(12, 40), dtype=np.int8)
    for _ in range(10):
        block = (rng.integers(0, 2, size=(30, 12)) @ basis % 2).astype(np.int8)
        block = block[block.any(axis=1)]
        weights = block.sum(axis=1).astype(np.int64)
        weights[: len(weights) // 4] = 1  # a light class of a few rows
        rank = gf2_rank(basis)
        _, _, lowest = _rank_supporting_frontier(block, weights, cols=40, input_rank=rank)
        assert lowest == gf2_rank(block[weights == weights.min()])
