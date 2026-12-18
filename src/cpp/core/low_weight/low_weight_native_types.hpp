// Dependency-light contracts for the separately compiled Stern core.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "random_ge_defaults.hpp"
#include "row_store_allocator.hpp"

namespace low_weight_native {

struct DenseMatrixView {
  const std::int8_t *data = nullptr;
  std::size_t rows = 0U;
  std::size_t cols = 0U;
};

// Little-endian packed rows: column c of row r is bit c % 64 of word
// data[r * words + c / 64], and bits past the last column are zero.
struct PackedMatrixView {
  const std::uint64_t *data = nullptr;
  std::size_t rows = 0U;
  std::size_t cols = 0U;
  std::size_t words = 0U;
};

// True when any row sets a padding bit at or beyond `matrix.cols` (either in the
// partial tail word `cols / 64` or in any extra trailing words up to `matrix.words`).
inline bool has_padding_bits(const PackedMatrixView &matrix) {
  const std::size_t tail_word = matrix.cols / 64U;
  const std::size_t tail_bit = matrix.cols % 64U;
  if (matrix.rows == 0U || matrix.words == 0U || matrix.data == nullptr || tail_word >= matrix.words) {
    return false;
  }
  for (std::size_t row = 0U; row < matrix.rows; ++row) {
    const std::uint64_t *r = matrix.data + row * matrix.words;
    if (tail_bit != 0U && (r[tail_word] >> tail_bit) != 0U) {
      return true;
    }
    const std::size_t extra_start = tail_bit != 0U ? tail_word + 1U : tail_word;
    for (std::size_t w = extra_start; w < matrix.words; ++w) {
      if (r[w] != 0ULL) {
        return true;
      }
    }
  }
  return false;
}

// Contiguous packed rows of one width: row i occupies `words` words starting
// at slab[i * words]. No per-row allocation.
struct PackedRows {
  std::size_t words = 0U;
  RowStoreVector<std::uint64_t> slab;

  std::size_t size() const { return words == 0U ? 0U : slab.size() / words; }
  bool empty() const { return slab.empty(); }
  const std::uint64_t *row(std::size_t index) const {
    return slab.data() + index * words;
  }
  void append(const std::uint64_t *row_words) {
    slab.insert(slab.end(), row_words, row_words + words);
  }
};

struct LowWeightResponse {
  std::string payload_json;
  std::size_t cols = 0U;
  std::size_t words = 0U;
  PackedRows rows;
};

struct SternOptions {
  std::uint64_t seed = 7;
  // Zero runs one independent permutation stream per worker thread and splits
  // iter_count (then a total budget) across them.
  int seed_count = 0;
  // Native CLI defaults leave iter_count unbounded; callers (including the
  // Python wrapper, which sets saturation_target=0.005) configure a stop.
  int iter_count = 2147483647;
  int threads = 0;
  // Zero retains every discovered row.
  int max_vectors = 0;
  // Zero selects the finite default safety cap.  Unbounded native allocation
  // requires both zero and unsafe_unbounded_memory=true; a positive request is
  // always authoritative.
  int memory_budget_mb = 0;
  bool unsafe_unbounded_memory = false;
  // Internal transport live-set selector: 0 streams/stores, 1 returns packed
  // rows. It is set by the binding; plan_stern_ge_memory accepts it to price
  // either transport.
  int result_transport = 0;
  // Zero places the class-evicting guard just below the planned row capacity.
  std::size_t memory_guard_rows = 0;
  int low_weight_class_count = 1;
  int tb = 1;
  // Cardinalities of the two basis-row subsets used in each birthday match.
  int p1 = 1;
  int p2 = 1;
  int window = 12;
  int windows_per_eval = 1;
  bool adaptive_window = false;
  int window_target_matches = 256;
  // Refuse runs whose optimistic birthday-match estimate already exceeds this
  // per-window bound.  Zero selects the finite automatic bound; the same
  // convention memory_budget_mb uses.  Disabling the check requires both zero
  // and unsafe_unbounded_work=true; a positive request is always
  // authoritative.
  double pq_feasibility_bound = 0.0;
  bool unsafe_unbounded_work = false;
  bool prune_by_best = true;
  // Inclusive accepted-weight bounds; zero disables the corresponding bound.
  int weight_floor = 0;
  int weight_ceiling = 0;
  int stab_trials = 0;
  int stab_target = 0;
  // Stop once the retained class at unique_target_weight holds unique_target distinct rows; zero disables it.
  int unique_target = 0;
  int unique_target_weight = 0;
  // Stop once the one-more test, summed over the retained classes (the lightest low_weight_class_count, or every
  // class up to the rank frontier when that is zero), falls below this and each of their rows was produced
  // saturation_min_hits times; zero disables it. Checked every stab_trials evaluations.
  double saturation_target = 0.0;
  // Hits every retained row of the watched classes needs before the saturation stop may fire (1..255); the default
  // is low_weight::kSaturationMinRowHits.
  int saturation_min_hits = 6;
  // On a CC walk, the saturation stop counts a row at most once per walk window, for both its conditions.
  bool windowed_hits = true;
  // Independent no-growth full-RREF batches required to accept a stability
  // stop reached by the opt-in Canteaut-Chabaud walk. Zero inherits
  // stab_target; a positive request above stab_target is clamped to it, so the control only
  // ever lowers the confirmation cost.
  int cc_confirmation_batches = 0;
  // Column swaps between full random re-eliminations of that walk. Zero
  // selects the shape-derived max(64, 2 * rows) cadence.
  int cc_restart_interval = 0;
  // Opt-in Canteaut-Chabaud walk (--cc-walk; Python geUpdate="cc1").
  bool cc_walk = false;
  bool stable_cw = false;
  // Permit an early spanning-rank stop. This may omit members of the complete
  // lowest-weight orbit, so it is disabled for invariant-set generation.
  bool rank_aware_exit = false;
  int input_rank = 0;
  double low_weight_timeout_sec = autkit_generated::kLowWeightTimeoutSec;
  bool include_basis_rows = true;
  // Throttled stderr progress bar (--progress).
  bool progress = false;
  // Rigorous subset sampler (rigorous_trial.hpp): 0 off, 1 GE, 2 Stern. Each evaluation (each CC restart with
  // cc_walk) draws uniform coordinate sets and produces every codeword of its event, so the search can report a
  // miss-probability bound that does not depend on the code's matroid.
  int rigorous_sampler = 0;
  // |Q| in coordinates (qubits for tripled rows); zero: ceil(rank / pivots per coordinate).
  int rigorous_subset = 0;
  // |L| for the Stern sampler; negative: automatic.
  int rigorous_window = -1;
  // Trials whose vanishing subcode has a larger dimension are counted as detecting nothing; zero: no cap.
  int rigorous_deficiency_cap = 0;
  // The bound's reporting target (first point at or below it) and, with bound_stop, the stop "bound-target".
  double bound_target = 0.0;
  bool bound_stop = false;
  // Probability charged for the data-driven class-size bound (and for the capped-rate bound); zero disables it.
  double bound_data_slack = 0.0;
  // Native adapters resolve process-environment controls while Python still
  // owns the GIL. The core rejects an unsnapshotted options object, so
  // getenv() never races after the GIL has been released.
  bool environment_controls_prepared = false;
  bool resolved_timeline_enabled = false;
  // low_weight::default_memory_budget_bytes() snapshotted with the other
  // environment controls (it reads AUTKIT_MEMORY_BUDGET_MB).
  std::uint64_t resolved_default_memory_budget_bytes = 0;
  // low_weight::resolve_worker_threads(threads) snapshotted once per call so
  // repeated internal queries do not re-read /proc/self/cgroup and mountinfo.
  int resolved_worker_threads = 0;
};

void prepare_stern_options_from_environment(SternOptions &options);

LowWeightResponse run_stern(DenseMatrixView matrix,
                            const SternOptions &options,
                            const std::string &store_path = {});

LowWeightResponse run_stern(PackedMatrixView matrix,
                            const SternOptions &options,
                            const std::string &store_path = {});

std::string plan_stern_memory(std::size_t rows,
                              std::size_t cols,
                              std::size_t rank,
                              const SternOptions &options);

int stern_cli_main(int argc, char **argv);

// One rigorous-sampler trial on the rowspace of `matrix`, for tests: the coordinate parts (0 none, 1 Q1, 2 Q2, 3 L),
// the vanishing subcode's dimension, the produced rows of weight <= weight_cap and the per-weight detections. The
// trial is the one a search with this seed runs at evaluation `index`.
struct RigorousProbe {
  std::vector<int> parts;
  int deficiency = 0;
  bool capped = false;
  int s1 = 0, s2 = 0, window = 0, p1 = 0, p2 = 0;
  PackedRows rows;
  std::vector<std::uint64_t> detections;
};

RigorousProbe rigorous_trial_probe(PackedMatrixView matrix, int tb, int sampler, int subset, int window, int p1,
                                   int p2, int deficiency_cap, int weight_cap, std::uint64_t seed,
                                   std::uint64_t index);

// q_w of the trial event (sampler_bound.hpp), for tests and reports.
double rigorous_detection_probability(int n, int s1, int s2, int l, int p1, int p2, int w);

}  // namespace low_weight_native
