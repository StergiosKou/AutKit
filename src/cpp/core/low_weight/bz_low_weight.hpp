// Brouwer-Zimmermann enumeration of complete low-weight classes.
//
// For a binary linear code of dimension k the core packs information sets
// I_1, I_2, ... greedily (each a set of k columns on which the code is
// systematic, the earlier sets' columns avoided where the rank allows), and
// writes the systematic generator of each. f_j counts the columns of I_j that
// no earlier set holds. Enumerating every message of weight at most p_j on
// generator j produces every codeword whose restriction to I_j has weight at
// most p_j. A codeword missed by all of them has more than p_j ones on I_j,
// hence more than p_j - (k - f_j) ones on its f_j fresh columns, and the fresh
// column sets are pairwise disjoint, so its weight is at least
//
//   LB = sum_j max(0, p_j + 1 - (k - f_j)).
//
// Every codeword of weight at most LB - 1 has therefore been produced. The
// core raises one p_j at a time, cheapest gain first, until LB - 1 reaches the
// target weight: the heaviest of the lightest classes that span the code (the
// rank frontier), extended to `class_count` classes when that is positive. The
// target is the frontier of the rows seen so far, an upper bound on the code's
// frontier that only falls as rows are found, so rows above it are dropped.
// The certified classes are then exactly the code's classes up to its
// frontier.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "low_weight_native_types.hpp"

namespace low_weight_native {

struct BzOptions {
  // Zero uses the available CPUs and -1 every hardware thread.
  int threads = 0;
  // Zero selects the finite default safety cap.
  int memory_budget_mb = 0;
  // Zero is unbounded.
  double timeout_sec = 0.0;
  // Zero certifies the classes up to the rank frontier; a positive count
  // certifies at least that many lightest classes, extended to the frontier.
  int class_count = 0;
  // Certify every class up to at least this weight (zero: the classes above
  // alone decide the target).
  int min_target_weight = 0;
  // Stop before a step would take the enumerated combinations past this
  // count; zero is unbounded.
  std::uint64_t max_combinations = 0U;
  // Stop once the combinations left need more than infeasible_factor times
  // what the run has left ("projected-over-budget"): under a deadline, the
  // time left at the rate measured so far; under max_combinations, the
  // combinations left before the cap, which decides the same way on every
  // machine and at every load. Twice lets a run whose projection is
  // pessimistic go on; once suits a caller that has no use for a run that
  // does not finish.
  bool stop_when_infeasible = false;
  double infeasible_factor = 2.0;
  // Column permutations that are automorphisms of the code (the caller
  // checks). When given, images of enumerated information sets under the
  // group they generate join the bound without an enumeration of their own
  // whenever that reaches the target in fewer combinations.
  std::vector<std::vector<int>> image_generators;
  // Native adapters resolve process-environment controls while Python still
  // owns the GIL; run_bz rejects an unprepared options object.
  bool environment_controls_prepared = false;
  std::uint64_t resolved_default_memory_budget_bytes = 0U;
};

void prepare_bz_options_from_environment(BzOptions &options);

// Rows: the certified classes (or, when uncertified, the rows found up to the
// current target), ordered by weight and then by packed words. The payload is
// one JSON object describing the information sets, the message weights, the
// bound and the stop reason.
LowWeightResponse run_bz(PackedMatrixView matrix, const BzOptions &options);

}  // namespace low_weight_native
