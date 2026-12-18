// Exact weight distribution of a binary code by a Gray-code walk.
//
// The input rows are independent generators of a code of dimension k. Every
// one of the 2^k codewords is visited once: the k rows split into t low rows,
// whose 2^t sums form a table, and k - t high rows walked in Gray-code order,
// so each high step costs one row XOR and each codeword one table XOR and a
// population count. Under the Hamming metric the rows are first fully reduced
// and only the non-pivot columns are walked: a codeword's weight is the weight
// of its message (one bit per pivot column) plus the weight of its non-pivot
// part. Under the Pauli metric the rows are `[X|Z]` over n qubits and a
// codeword's weight is the number of qubits where X or Z is set.
//
// The high states are cut into fixed chunks taken by the workers in any
// order; each worker counts into its own histogram and the histograms are
// summed, so the counts never depend on the thread count or the schedule.
// Codewords up to `collect_weight` can be returned as well: they are then
// every codeword of those weights, which completes their classes.
#pragma once

#include <cstddef>
#include <cstdint>

#include "low_weight_native_types.hpp"

namespace low_weight_native {

struct WeightCountOptions {
  // Zero uses the available CPUs and -1 every hardware thread.
  int threads = 0;
  // Zero is unbounded.
  double timeout_sec = 0.0;
  // Zero selects the finite default safety cap.
  int memory_budget_mb = 0;
  // Stop ("projected-over-budget") once the states left, at the rate
  // measured so far, need more than twice the time left.
  bool stop_when_infeasible = false;
  // Rows are `[X|Z]` with cols = 2n; the weight counts qubits.
  bool pauli = false;
  // Return the codewords of weight 1..collect_weight; negative returns none.
  // Past `max_collect_rows` rows the walk keeps counting and returns none.
  int collect_weight = -1;
  std::uint64_t max_collect_rows = 0U;
  bool environment_controls_prepared = false;
  std::uint64_t resolved_default_memory_budget_bytes = 0U;
};

void prepare_weight_count_options_from_environment(WeightCountOptions &options);

// Payload: one JSON object with `status` ("complete", "timeout",
// "projected-over-budget" or "memory"), the dimension, and `counts` (index =
// weight, the zero word included) when complete. Rows: the collected
// codewords ordered by weight and packed words, when `collected` is true.
// Throws std::invalid_argument when the rows are dependent.
LowWeightResponse count_weights(PackedMatrixView matrix, const WeightCountOptions &options);

}  // namespace low_weight_native
