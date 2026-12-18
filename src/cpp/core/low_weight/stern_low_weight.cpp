// stern_low_weight.cpp
// Stern-style information-set decoding (ISD) helper for low-weight row generation.
//
// This is a separate, self-contained module that combines two known ideas in one
// per-evaluation kernel:
//   * Random column-permutation Gaussian elimination (bitpacked uint64 rows).
//   * Stern's windowed birthday match on the systematic [I_k | A] form, which
//     cheaply enumerates XOR combinations of `p1 + p2` basis rows whose
//     restriction to a length-`l` redundancy window is zero.  This prunes
//     candidate codewords aggressively (roughly by a factor of 2^l) and lifts
//     the per-evaluation yield far beyond the single-row case.
//
// The module exposes:
//   * a CLI helper (matrix in, vectors out) for direct A/B benchmarking, and
//   * the nanobind entry points run_stern_ge_low_weight_packed/_store and
//     plan_stern_ge_memory via nb_stern_ge_lw.cpp.
//
// Pruning levers (per-permutation evaluation):
//   * Skip Stern enumeration if the cheapest possible codeword weight from a
//     subset of size p1+p2 is strictly greater than the current best.
//   * Capped popcount: the weight of left^right is computed with an early exit
//     at the active cap (ceiling or rank frontier), and the row is materialized
//     only below it.
//   * Honor an evaluation budget across the whole search (so the caller can
//     trade quality for wall time directly).

#include <algorithm>
#include <cassert>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <forward_list>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../io/cli.hpp"
#include "../algebra/deadline_clock.hpp"
#include "../io/json.hpp"
#include "codeword_store.hpp"
#include "packed_matrix.hpp"
#include "packed_weight.hpp"
#include "search_control.hpp"
#include "cc_walk.hpp"
#include "rigorous_trial.hpp"
#include "row_store.hpp"
#include "search_timeline.hpp"
#include "threading.hpp"
// Compile-time pin: the generated header asserts every SternOptions default
// against the Python option schema that owns it.
#include "stern_defaults.hpp"
#include "low_weight_native_core.hpp"
#include "low_weight_native_types.hpp"

namespace {

using native_common::require_cli_value;
using native_common::parse_ascii_double;
using native_common::parse_ascii_int;
using native_common::parse_ascii_size;
using native_common::parse_ascii_u64;
using native_common::json_escape;
using low_weight::Matrix;
using low_weight::effective_seed_worker_count;
using low_weight::read_matrix;
using low_weight::independent_rows;
using low_weight::stable_cw_enabled;
using low_weight::stability_monitor_enabled;
using low_weight::start_low_weight_timeout;
using low_weight::low_weight_timeout_expired;
using low_weight::mark_timeout_if_expired;
using low_weight::merge_stop_reason;
using low_weight::reconcile_final_timeline_rank;
using low_weight::native_stream_retention_enabled;
using low_weight::update_stability_state;
using low_weight::summarize_weight_counts;
using low_weight::write_weight_counts_json;
using low_weight::write_rows;
using low_weight::write_search_timeline_fields;

struct SternConfig : low_weight_native::SternOptions {
  std::string matrix_path;
  std::string output_path;
  bool prune_by_best_explicit = false;
  // seed_count=0: evaluation i of the uniform lane is seeded by (seed, i) and
  // drawn from one shared counter, so the evaluated set -- and therefore the
  // result of a trial budget -- does not depend on the worker count.
  bool indexed_evaluations = false;
  // Independent CC walks (one seed each) share one total iter_count budget,
  // the first `iter_count % seed_count` walks taking one evaluation more.
  bool split_iter_count = false;

  long long total_evaluations() const {
    const long long budget = std::max(1, iter_count);
    return split_iter_count ? budget : budget * std::max(1, seed_count);
  }

  // Python's unbounded iterCount is INT_MAX; the evaluation loops then stop only on time or another rule.
  bool iter_count_unbounded() const { return iter_count == std::numeric_limits<int>::max(); }

  std::uint64_t evaluation_budget() const {
    return iter_count_unbounded() ? std::numeric_limits<std::uint64_t>::max()
                                  : static_cast<std::uint64_t>(std::max(1, iter_count));
  }

  std::uint64_t seed_evaluations(std::uint64_t seed_index) const {
    if (!split_iter_count || iter_count_unbounded()) {
      return evaluation_budget();
    }
    const auto seeds = static_cast<std::uint64_t>(std::max(1, seed_count));
    const std::uint64_t budget = evaluation_budget();
    return budget / seeds + (seed_index < budget % seeds ? 1U : 0U);
  }
  // Sampled once at the CLI/binding boundary and never re-read during seed
  // execution, including while nanobind has released the GIL.
  low_weight::GeUpdateMode resolved_ge_update_mode =
      low_weight::GeUpdateMode::Uniform;
  std::uint64_t resolved_memory_budget_bytes = 0U;
  bool memory_budget_defaulted = false;
  double resolved_pq_feasibility_bound = 0.0;
  bool pq_feasibility_bound_defaulted = false;
  int planned_seed_workers = 0;
  int planned_inner_workers = 0;
  std::size_t planned_worker_row_capacity = 0U;
  std::size_t planned_active_seed_row_capacity = 0U;
  std::size_t planned_merged_row_capacity = 0U;
  // The merged store's eviction guard (zero: none), fixed by the plan.
  std::size_t planned_merged_guard_rows = 0U;
  int resolved_threads = 1;
  bool planned_timeline_enabled = false;
  bool planned_progress_enabled = false;
  // Bindings retain their caller-owned dense or packed view while native packed
  // slabs are live. The CLI decodes directly into packed storage and only
  // overlaps that slab with bounded text-line scratch during ingestion.
  bool input_dense_source_live = true;
  std::uint64_t caller_input_bytes = 0U;
  std::size_t unprojected_cols = 0U;
  int rigorous_max_workers = 0;
  std::uint64_t input_scan_scratch_bytes = 0U;
  std::uint64_t input_decode_scratch_bytes = 0U;
  autkit_clock::Clock::time_point timeout_deadline =
      autkit_clock::Clock::time_point::max();
  // Every seed timeline measures from this one search start.
  autkit_clock::Clock::time_point search_start{};
  // The rigorous sampler's resolved trial shape and the tracker every stream reports its completed trials to.
  low_weight::RigorousPlan rigorous_plan;
  std::shared_ptr<low_weight::RigorousBoundTracker> rigorous_tracker;
  // Shared read-only word-aligned `[X_0 | Z_0]` basis for paired 2q-bit RREF on tripled `tb == 3` (`q >= 22`).
  std::shared_ptr<const Matrix> pair_basis;

  bool rigorous() const { return rigorous_sampler != 0; }
  bool bound_stop_requested() const { return rigorous_tracker && rigorous_tracker->stop_requested(); }
};

struct SternLeftSubsetRef {
  std::size_t index_offset = 0U;
  std::size_t index_count = 0U;
  std::size_t row_slab_offset = 0U;
  bool has_row_slab = false;
};

struct SternSubsetPlan {
  std::size_t row_begin = 0U;
  std::size_t row_count = 0U;
  int subset_size = 0;
  std::vector<std::uint32_t> index_slab;
  std::vector<SternLeftSubsetRef> refs;
};

// Canteaut–Chabaud walk for `stern`: STRICTLY OPT-IN via --cc-walk (the
// geUpdate="cc1" method parameter), mirroring the random-GE lane's knob.
//
// Successive walk trials are correlated and can cover fewer independent
// information sets than uniform trials at the same budget. Confirmation
// batches protect a stability stop when enough budget remains, but cannot make
// every fixed-budget run equivalent. Keep the uniform schedule as the default
// when invariant-class coverage feeds an exact backend; telemetry records
// whether the opt-in walk and its confirmation batches ran.
static void apply_prepared_stern_controls(SternConfig &cfg) {
  if (!cfg.environment_controls_prepared) {
    throw std::logic_error(
        "Stern environment controls must be prepared at the native boundary");
  }
  cfg.resolved_ge_update_mode =
      cfg.cc_walk ? low_weight::GeUpdateMode::CanteautChabaud
                  : low_weight::GeUpdateMode::Uniform;
  cfg.resolved_threads =
      cfg.resolved_worker_threads > 0
          ? cfg.resolved_worker_threads
          : low_weight::resolve_worker_threads(cfg.threads);
  cfg.planned_timeline_enabled = cfg.resolved_timeline_enabled;
  cfg.planned_progress_enabled = cfg.progress;
}

static void resolve_stern_memory_controls(SternConfig &cfg) {
  if (cfg.memory_budget_mb < 0) {
    throw std::invalid_argument("memory_budget_mb must be non-negative");
  }
  if (cfg.memory_budget_mb > 0) {
    cfg.resolved_memory_budget_bytes =
        static_cast<std::uint64_t>(cfg.memory_budget_mb) * 1024ULL * 1024ULL;
    cfg.memory_budget_defaulted = false;
    return;
  }
  if (cfg.unsafe_unbounded_memory) {
    cfg.resolved_memory_budget_bytes = 0U;
    cfg.memory_budget_defaulted = false;
    return;
  }
  cfg.resolved_memory_budget_bytes =
      cfg.resolved_default_memory_budget_bytes > 0U
          ? cfg.resolved_default_memory_budget_bytes
          : low_weight::default_memory_budget_bytes();
  cfg.memory_budget_defaulted = true;
}

// Automatic per-window birthday-match bound applied when no explicit bound is
// declared.  One evaluation reconstructing this many matches cannot finish:
// even at the optimistic 1e8 matches/second the Python preflight prices, it is
// months of match processing before the first evaluation returns, so no
// timeout can turn such a configuration into a result.  The bound sits about
// three orders of magnitude above the largest estimate the Stern lanes produce
// on the benchmark grid (about 1.3e12 matches); the refusal is for
// configurations that are infeasible, not merely expensive.
static constexpr double kSternDefaultPqFeasibilityBound = 1e15;

// Same convention as resolve_stern_memory_controls: a positive request is
// authoritative, zero selects the finite automatic bound, and removing the
// bound altogether requires the explicit unsafe opt-out.  A caller cannot
// request astronomically infeasible (p1, p2) by omission.
static void resolve_stern_feasibility_controls(SternConfig &cfg) {
  if (cfg.pq_feasibility_bound > 0.0) {
    cfg.resolved_pq_feasibility_bound = cfg.pq_feasibility_bound;
    cfg.pq_feasibility_bound_defaulted = false;
    return;
  }
  if (cfg.unsafe_unbounded_work) {
    cfg.resolved_pq_feasibility_bound = 0.0;
    cfg.pq_feasibility_bound_defaulted = false;
    return;
  }
  cfg.resolved_pq_feasibility_bound = kSternDefaultPqFeasibilityBound;
  cfg.pq_feasibility_bound_defaulted = true;
}

static void validate_stern_options(
    const low_weight_native::SternOptions &options) {
  const auto require_nonnegative = [](int value, const char *name) {
    if (value < 0) {
      throw std::invalid_argument(std::string(name) + " must be non-negative");
    }
  };
  const auto require_positive = [](int value, const char *name) {
    if (value < 1) {
      throw std::invalid_argument(std::string(name) + " must be >= 1");
    }
  };
  require_nonnegative(options.seed_count, "seed_count");
  require_positive(options.iter_count, "iter_count");
  if (options.threads < -1) {
    throw std::invalid_argument("threads must be >= -1");
  }
  require_nonnegative(options.max_vectors, "max_vectors");
  if (options.rigorous_sampler < 0 || options.rigorous_sampler > 2) {
    throw std::invalid_argument("rigorous_sampler must be 0 (off), 1 (GE) or 2 (Stern)");
  }
  require_nonnegative(options.rigorous_subset, "rigorous_subset");
  require_nonnegative(options.rigorous_deficiency_cap, "rigorous_deficiency_cap");
  if (options.rigorous_window < -1) {
    throw std::invalid_argument("rigorous_window must be -1 (automatic) or non-negative");
  }
  if (!(options.bound_target >= 0.0 && options.bound_target < 1.0)) {
    throw std::invalid_argument("bound_target must be in [0, 1)");
  }
  if (!(options.bound_data_slack >= 0.0 && options.bound_data_slack < 1.0)) {
    throw std::invalid_argument("bound_data_slack must be in [0, 1)");
  }
  if (options.bound_stop && !(options.bound_target > 0.0)) {
    throw std::invalid_argument("bound_stop needs a positive bound_target");
  }
  if (options.rigorous_sampler == 0 &&
      (options.bound_stop || options.bound_target > 0.0 || options.bound_data_slack > 0.0 ||
       options.rigorous_subset > 0 || options.rigorous_window >= 0 || options.rigorous_deficiency_cap > 0)) {
    throw std::invalid_argument("the rigorous-sampler controls need rigorous_sampler set");
  }
  if (options.rigorous_sampler != 0 && options.bound_stop) {
    // The reported bound is never below its confidence slack: the data slack, and the capped-rate slack (the data
    // slack, or 0.0025 without one) under a deficiency cap.
    const double capped = options.rigorous_deficiency_cap > 0
                              ? (options.bound_data_slack > 0.0 ? options.bound_data_slack : 0.0025)
                              : 0.0;
    if (!(options.bound_target > options.bound_data_slack + capped)) {
      throw std::invalid_argument("bound_target must exceed the bound's confidence slack (bound_data_slack, doubled "
                                  "under a deficiency cap), or bound_stop can never fire");
    }
  }
  if (options.rigorous_sampler != 0 && options.seed_count != 0) {
    throw std::invalid_argument(
        "the rigorous sampler credits one indexed trial sequence; it needs seed_count=0 (the shared counter, or the "
        "CC walks' shared restart counter)");
  }
  require_nonnegative(options.memory_budget_mb, "memory_budget_mb");
  if (options.result_transport < 0 || options.result_transport > 1) {
    throw std::invalid_argument("result_transport must be 0 or 1");
  }
  require_nonnegative(options.low_weight_class_count,
                      "low_weight_class_count");
  if (options.tb < 1 || options.tb > 3) {
    throw std::invalid_argument("tb must be one of 1, 2, or 3");
  }
  require_nonnegative(options.p1, "p1");
  require_nonnegative(options.p2, "p2");
  require_nonnegative(options.window, "window");
  require_positive(options.windows_per_eval, "windows_per_eval");
  require_positive(options.window_target_matches, "window_target_matches");
  if (!std::isfinite(options.pq_feasibility_bound) ||
      options.pq_feasibility_bound < 0.0) {
    throw std::invalid_argument(
        "pq_feasibility_bound must be a non-negative finite number");
  }
  require_nonnegative(options.weight_floor, "weight_floor");
  require_nonnegative(options.weight_ceiling, "weight_ceiling");
  require_nonnegative(options.stab_trials, "stab_trials");
  require_nonnegative(options.stab_target, "stab_target");
  if (options.stab_target > 0 && options.stab_trials == 0) {
    throw std::invalid_argument(
        "stab_trials must be positive when stab_target > 0");
  }
  require_nonnegative(options.unique_target, "unique_target");
  if (!(options.saturation_target >= 0.0) || !std::isfinite(options.saturation_target)) {
    throw std::invalid_argument("saturation_target must be a finite non-negative number");
  }
  if (options.saturation_target > 0.0 && options.stab_trials == 0) {
    throw std::invalid_argument("stab_trials must be positive when saturation_target > 0");
  }
  if (options.saturation_min_hits < 1 || options.saturation_min_hits > 255) {
    throw std::invalid_argument("saturation_min_hits must be between 1 and 255");
  }
  require_nonnegative(options.unique_target_weight, "unique_target_weight");
  // Each worker keeps its own store, so a live unique count exists only with one worker.
  if (options.unique_target > 0 && (options.threads != 1 || options.unique_target_weight < 1)) {
    throw std::invalid_argument(
        "unique_target needs threads=1 and a positive unique_target_weight");
  }
  require_nonnegative(options.cc_confirmation_batches,
                      "cc_confirmation_batches");
  require_nonnegative(options.cc_restart_interval, "cc_restart_interval");
  require_nonnegative(options.input_rank, "input_rank");
  if (!std::isfinite(options.low_weight_timeout_sec) ||
      options.low_weight_timeout_sec < 0.0) {
    throw std::invalid_argument(
        "low_weight_timeout_sec must be a non-negative finite number");
  }
}

// seed_count=0 gives every worker thread its own independently seeded
// permutation stream; iter_count is then the total budget split across them.
static void resolve_stern_seed_controls(SternConfig &cfg) {
  if (cfg.iter_count == std::numeric_limits<int>::max() &&
      !(cfg.low_weight_timeout_sec > 0.0) && !stable_cw_enabled(cfg) &&
      cfg.unique_target <= 0 && !(cfg.saturation_target > 0.0) && !(cfg.rigorous_sampler != 0 && cfg.bound_stop)) {
    throw std::invalid_argument(
        "Stern search has no stopping criterion: without a timer (timeout_sec or low_weight_timeout_sec) it "
        "needs an iter_count/trials, stability, saturation or unique-count budget; saturationTarget=0 leaves it none");
  }
  if (cfg.seed_count <= 0) {
    if (cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud) {
      // A CC walk is stateful and cannot consume the shared evaluation counter.
      // A fixed number of independent walks split the total budget, so the
      // result depends on neither the thread count nor the host.
      // The rigorous sampler runs one walk per worker instead: its credited restarts are interleaved across the
      // walks, and a walk that never runs would hold the credited prefix at zero.
      const int walks = cfg.rigorous_sampler != 0 ? cfg.resolved_threads
                                                  : low_weight::kCcWalkCount;
      cfg.seed_count = std::max(1, std::min(walks, std::max(1, cfg.iter_count)));
      cfg.split_iter_count = true;
    } else {
      // One stream per worker schedules the shared evaluation counter; the
      // budget stays total and the evaluated set is thread-independent.
      // Runtime pools (e.g. run_indexed_rounds) cap active workers by
      // the remaining evaluation budget so small iter_count calls never spawn
      // excess threads while plan_stern_ge_memory still scales across workers.
      cfg.seed_count = cfg.resolved_threads;
      cfg.indexed_evaluations = true;
    }
  }
}

// Several CC walks or explicit seed streams keep one store each and run
// concurrently, so neither stop would decide on the rows the search returns;
// the indexed streams merge in order between rounds.
// Whether the search runs its streams in rounds merged into one store (run_stream_rounds): several seed streams or
// CC walks, each keeping its own store, under the saturation stop, and several explicit seed streams without a stop
// of their own, which would otherwise hand their rows to one store in the order they arrive and stop when it fills,
// whenever the other streams notice. The stable-codeword stop keeps its per-stream monitors (a CC walk's stability
// needs its own full-RREF confirmation), so it keeps those lanes off the rounds, and the rigorous sampler credits its
// walks' restarts as one sequence. CC walks without a stop keep their own stores to the end, and a search timeline
// follows one store.
static bool stream_rounds_configured(const SternConfig &cfg) {
  return cfg.seed_count > 1 && !cfg.indexed_evaluations && !cfg.rigorous() && !stable_cw_enabled(cfg) &&
         (cfg.saturation_target > 0.0 ||
          (!cfg.planned_timeline_enabled &&
           cfg.resolved_ge_update_mode != low_weight::GeUpdateMode::CanteautChabaud));
}

static_assert(low_weight_native::SternOptions{}.saturation_min_hits == low_weight::kSaturationMinRowHits,
              "the native Stern default saturationMinHits drifted from the shared default");

static void require_merged_store_for_stops(const SternConfig &cfg) {
  if (((cfg.saturation_target > 0.0 && !stream_rounds_configured(cfg)) || cfg.unique_target > 0) &&
      cfg.seed_count > 1 && !cfg.indexed_evaluations) {
    throw std::invalid_argument(
        "unique_target, and saturation_target with the rigorous sampler or stableCw, need one merged Stern store: "
        "several CC walks or seed streams keep separate stores; use one walk or stream (stern_seed_count=1)");
  }
}

static SternConfig stern_config_from_options(
    const low_weight_native::SternOptions &options) {
  validate_stern_options(options);
  SternConfig cfg;
  static_cast<low_weight_native::SternOptions &>(cfg) = options;
  cfg.prune_by_best_explicit = true;
  apply_prepared_stern_controls(cfg);
  resolve_stern_memory_controls(cfg);
  resolve_stern_feasibility_controls(cfg);
  resolve_stern_seed_controls(cfg);
  return cfg;
}

struct SearchState;

// Round-length parameters of the epoch lane (run_stream_rounds): non-CC streams use a first-round floor of
// max(stab_trials, 64) (unstopped indexed streams merge every kSternRoundEvaluations evaluations), CC walks start
// at 1 walk window, and subsequent rounds grow to an eighth of the stream's evaluations so far.
static constexpr std::uint64_t kSternRoundEvaluations = 512U;
static constexpr std::uint64_t kSternRoundGrowthDivisor = 8U;

// The epoch barrier of a search whose streams keep their own walk and store (explicit seed streams, CC walks) under
// the saturation stop. Each stream runs one round and waits here; the last stream to arrive (or to leave) merges every
// stream's round in stream order into the one store and decides on it, and the streams then run their next round. At
// most `workers` streams run at once (a waiting stream gives up its slot), so the thread budget holds with more
// streams than workers. A round ends at a point fixed by the stream's own seed and evaluations, so the rows and every
// decision do not depend on the schedule.
class SternRounds {
 public:
  SternRounds(int streams, int workers, std::function<bool()> merge_and_decide)
      : live_(streams), slots_(std::max(1, workers)), workers_(std::max(1, workers)),
        merge_and_decide_(std::move(merge_and_decide)), start_(autkit_clock::Clock::now()), last_(start_) {}

  // Takes a worker slot before a stream starts. Returns false, holding no slot, once the search stopped.
  bool enter() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&]() { return slots_ > 0 || stopped_; });
    if (stopped_) {
      return false;
    }
    note_slots();
    --slots_;
    return true;
  }

  // A stream at the end of its round: gives up its slot, waits for the merge and takes a slot again. Returns false,
  // holding no slot, once the search stopped or was abandoned.
  bool arrive() {
    std::unique_lock<std::mutex> lock(mutex_);
    note_slots();
    ++slots_;
    const std::uint64_t generation = generation_;
    if (++arrived_ == live_) {
      complete_round();
    } else {
      cv_.notify_all();
      cv_.wait(lock, [&]() { return generation_ != generation || abandoned_; });
    }
    if (stopped_) {
      return false;
    }
    cv_.wait(lock, [&]() { return slots_ > 0 || stopped_; });
    if (stopped_) {
      return false;
    }
    note_slots();
    --slots_;
    return true;
  }

  // A stream that ran out (budget, deadline, error, or a stop): gives up its slot for good. A stream's last call.
  void leave(bool holds_slot) noexcept {
    std::unique_lock<std::mutex> lock(mutex_);
    note_slots();
    if (holds_slot) {
      ++slots_;
    }
    --live_;
    if (live_ > 0 && arrived_ == live_) {
      complete_round();
    } else {
      cv_.notify_all();
    }
  }

  // Stops the search after a failure (a stream's exception, a thread that could not start): every waiting stream
  // returns from enter() or arrive() at once, holding no slot, and no further merge runs. The first failure is kept.
  void abandon(const std::exception_ptr &failure) noexcept {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!failure_) {
      failure_ = failure;
    }
    stopped_ = true;
    abandoned_ = true;
    ++generation_;
    cv_.notify_all();
  }

  // The first failure, from abandon() or a throwing merge; null if none.
  std::exception_ptr failure() {
    std::unique_lock<std::mutex> lock(mutex_);
    return failure_;
  }

  // Completed rounds, and the share of worker time no stream ran (waiting at the barrier, for the merge, or for a
  // stream to start); call once every stream has left.
  std::uint64_t rounds() {
    std::unique_lock<std::mutex> lock(mutex_);
    return rounds_;
  }
  double idle_share() {
    std::unique_lock<std::mutex> lock(mutex_);
    note_slots();
    const double total = std::chrono::duration<double>(last_ - start_).count() * static_cast<double>(workers_);
    return total > 0.0 ? idle_seconds_ / total : 0.0;
  }

 private:
  // Charges the free worker slots since the last change of slots_ as idle worker time (under the lock).
  void note_slots() noexcept {
    const auto now = autkit_clock::Clock::now();
    idle_seconds_ += static_cast<double>(std::max(0, slots_)) * std::chrono::duration<double>(now - last_).count();
    last_ = now;
  }

  // Runs with every live stream waiting, so it alone touches their states. A throwing merge abandons the search
  // instead of escaping, so every waiter still wakes.
  void complete_round() noexcept {
    if (!abandoned_) {
      try {
        stopped_ = merge_and_decide_() || stopped_;
        ++rounds_;
      } catch (...) {
        if (!failure_) {
          failure_ = std::current_exception();
        }
        stopped_ = true;
        abandoned_ = true;
      }
    }
    arrived_ = 0;
    ++generation_;
    cv_.notify_all();
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  int live_ = 0;
  int arrived_ = 0;
  int slots_ = 1;
  std::uint64_t generation_ = 0U;
  bool stopped_ = false;
  bool abandoned_ = false;
  std::exception_ptr failure_;
  int workers_ = 1;
  std::uint64_t rounds_ = 0U;
  double idle_seconds_ = 0.0;
  std::function<bool()> merge_and_decide_;
  autkit_clock::Clock::time_point start_;
  autkit_clock::Clock::time_point last_;
};

// The deduplicated store every parallel seed shard flushes into. Shards keep
// only a bounded slab locally; the shared store owns retention, the rank
// frontier and the class-evicting memory guard.
struct SternSharedStore {
  std::mutex mutex;
  // Set once the merged store refuses a row at its hard capacity, so every
  // shard stops instead of searching on for rows that cannot be kept.
  std::atomic<bool> memory_stop{false};
  SearchState *state = nullptr;
  std::size_t flush_rows = 0U;
  const SternConfig *cfg = nullptr;
  std::size_t cols = 0U;
};

struct SearchState {
  low_weight::ClassRetainingRowDeduper row_store;
  SternSharedStore *shared_store = nullptr;
  bool is_inner_shard = false;
  // A stream of an indexed round runs its round out when the merged store fills: the round's rows are then a fixed
  // set of evaluations, and the stop is taken on the merged store after the round.
  bool defer_memory_stop = false;
  // Set on an indexed round's merged state while its streams merge: merge_state() leaves the memory stop to the
  // round, which takes it once every stream is in, so a store that a heavier class filled before the lighter rows
  // merged is judged as one that holds them all.
  bool merging_round = false;
  // The one stream of an indexed round records its rows in the search's timeline as it finds them, so they keep
  // their discovery times though they reach the merged store (`discovery_store`) at the round's end: a row new to
  // that store and one it admits, stamped at the search's evaluations before the round (`discovery_evaluations`)
  // plus the stream's own.
  low_weight::BoundedSearchTimeline *discovery_timeline = nullptr;
  const low_weight::ClassRetainingRowDeduper *discovery_store = nullptr;
  std::uint64_t discovery_evaluations = 0U;
  std::atomic<std::uint64_t> *evaluation_counter = nullptr;
  // Indexed lane: the shared counter's indices below this end are this
  // state's to claim.
  std::uint64_t evaluation_end = std::numeric_limits<std::uint64_t>::max();
  // False on a stream whose rows a caller-side monitor judges after merging.
  bool stability_monitor = true;
  // The epoch lane (run_stream_rounds): the barrier this stream waits at, and the evaluations (counted from the
  // stream's start) at which its current round ends; on a CC walk the round runs on to the walk's next scheduled
  // re-initialization, so no walk window spans two rounds.
  SternRounds *rounds = nullptr;
  std::uint64_t round_end = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t round_length = 0U;
  bool round_slot_held = false;
  // The epoch lane's completed rounds and the share of worker time no stream ran (payload stern_rounds,
  // stern_round_idle_share); zero off that lane.
  std::uint64_t stern_rounds = 0U;
  double stern_round_idle_share = 0.0;
  bool add_seed_rows = true;
  int best_weight = 0;
  std::uint64_t best_weight_trial_count = 0U;
  bool cc_walk_used = false;
  bool cc_confirmation_used = false;
  bool cc_confirmation_completed = false;
  bool cc_confirmation_passed = false;
  std::uint64_t cc_confirmation_batches = 0U;
  // Phase-separated cost of the opt-in walk. The walk's advantage is spent on
  // the full-RREF confirmation, so a single aggregate duration cannot say
  // whether a run was cheap; these are collected only while the walk is
  // enabled and stay zero on every default path.
  std::uint64_t cc_walk_evaluations = 0U;
  double cc_walk_seconds = 0.0;
  std::uint64_t cc_confirmation_rrefs = 0U;
  double cc_confirmation_seconds = 0.0;
  std::uint64_t cc_restarts = 0U;
  std::uint64_t evaluations = 0;
  // Every positive, in-range row offered to the retained-row store.  This is
  // distinct from the store's bounded unique/pruned count and costs no row
  // allocation or second lookup.
  std::uint64_t candidate_rows = 0;
  // Nonzero subset-collision rows are additional to the input rows and the
  // per-evaluation basis rows counted by trial_generated_rows.
  std::uint64_t candidate_generated_rows = 0;
  std::uint64_t seed_rows_offered = 0;
  std::vector<std::size_t> occurrence_weight_counts;
  std::uint64_t stern_pair_candidates = 0;
  std::uint64_t stern_window_matches = 0;
  std::uint64_t prune_skipped_pairs = 0;
  std::uint64_t stern_inner_parallel_windows = 0;
  int stern_inner_threads_used = 1;
  std::uint64_t stern_subset_plan_cache_hits = 0;
  std::uint64_t stern_subset_plan_cache_builds = 0;
  std::uint64_t stern_subset_plan_cached_entries = 0;
  std::uint64_t stern_adaptive_window_raises = 0;
  std::uint64_t stern_adaptive_window_lowers = 0;
  int stern_effective_window_min = std::numeric_limits<int>::max();
  int stern_effective_window_max = 0;
  // Set whenever a requested window exceeds the 63-bit native key width, so
  // the windowed birthday match is skipped for that evaluation (see the
  // `window_len > 63` guard below); direct native and subprocess callers see
  // it in the payload.
  bool stern_window_exceeds_key_width = false;
  // Positive witness that the defining Stern phase ran: at least one windowed
  // evaluation cleared the key-width guard, built the left subset table, and
  // dispatched the right subset enumeration against it. The key-width flag
  // names only one of the ways the phase can be skipped (the prune-by-best
  // lower bound, an empty right half and the granular deadline are others), so
  // a "completed" run is only a Stern run when this witness is set.
  bool stern_birthday_executed = false;
  bool memory_capacity_reached = false;
  bool timeline_collection_enabled = false;
  int seed_runs = 0;
  int stable_batches = 0;
  std::int64_t batches_done = 0;
  bool stopped_by_stability = false;
  std::string stop_reason = "disabled";
  bool stability_initialized = false;
  std::uint64_t last_stability_eval = 0;
  std::uint64_t last_frontier_change_eval = 0;
  std::vector<std::size_t> stability_seen_counts;
  // Reused by the shared stability monitor; one allocation per search state
  // instead of one allocation per stability batch.
  std::vector<std::size_t> stability_count_scratch;
  int stability_rank_frontier = 0;
  std::uint64_t stability_rank_prune_generation = 0U;
  low_weight::BoundedSearchTimeline active_search_timeline;
  std::vector<low_weight::BoundedSearchTimeline> search_timelines;
  std::unique_ptr<low_weight::ProgressReporter> progress_reporter;
  double native_search_sec = 0.0;
  double native_drain_sec = 0.0;
  // Search time and evaluations when the unique target was reached; -1 when it was not.
  double unique_target_reached_sec = -1.0;
  // At the last check, summed over the stop's classes: the one-more test the stop compares with its target (the
  // coupon estimates are reported from saturation_classes).
  double incomplete_estimate = -1.0;
  // Retained rows of the stop's classes produced fewer than saturation_min_hits times at the last check.
  std::uint64_t rows_below_min_hits = 0U;
  // The watched classes' counts at the last check (saturation_classes in the payload).
  std::vector<std::pair<int, low_weight::ClassCounts>> saturation_classes;
  std::uint64_t unique_target_reached_evaluations = 0U;
  // The retained rows after the search, lightest class first.
  low_weight_native::PackedRows final_rows;
  // The rigorous bound's weight range at the end (the returned rows' rank frontier) and, when the store dropped rows
  // the bound relies on, why it is void.
  int rigorous_frontier = 0;
  std::string rigorous_invalid;

  void begin_search_timeline(std::uint64_t seed,
                             autkit_clock::Clock::time_point origin) {
    if (!timeline_collection_enabled) {
      return;
    }
    active_search_timeline = low_weight::BoundedSearchTimeline();
    active_search_timeline.begin(
        seed, row_store.rank_frontier_target, origin,
        true);
    active_search_timeline.rebuild_retained_store_rank(
        [&](auto &&visit) {
          row_store.for_each_row(
              [&](const std::uint64_t *row, std::size_t words, int) {
                visit(row, words);
              });
        });
  }

  void finish_search_timeline(bool independent_seed_trace) {
    if (!timeline_collection_enabled || !active_search_timeline.started()) {
      return;
    }
    const bool trace_eligible =
        independent_seed_trace &&
        row_store.guard_pruned_rows == 0U &&
        row_store.row_cap_pruned_rows == 0U;
    active_search_timeline.finish(
        evaluations, trace_eligible, trace_eligible);
    search_timelines.push_back(std::move(active_search_timeline));
    active_search_timeline = low_weight::BoundedSearchTimeline();
  }
};

static void configure_row_store(SearchState &state,
                                const SternConfig &cfg,
                                std::size_t cols,
                                bool merged_store = true,
                                bool inner_shard = false);
static void merge_state(SearchState &dst, SearchState &&src);

static int effective_seed_thread_count_for_stern(const SternConfig &cfg) {
  if (cfg.planned_seed_workers > 0) {
    return cfg.planned_seed_workers;
  }
  const int seed_count = std::max(1, cfg.seed_count);
  const long long eval_budget = cfg.total_evaluations();
  // Each seed owns a SearchState with its own stability monitor, and the
  // completed states are merged in seed order, so a stable seed does not
  // stop or serialize the others.
  return effective_seed_worker_count(
      cfg.resolved_threads,
      seed_count,
      eval_budget);
}

static int configured_stern_inner_thread_count(const SternConfig &cfg) {
  if (cfg.planned_inner_workers > 0) {
    return cfg.planned_inner_workers;
  }
  if (effective_seed_thread_count_for_stern(cfg) > 1) {
    return 1;
  }
  return cfg.resolved_threads;
}

static constexpr std::size_t kSternInnerParallelMinSubsets = 4096U;
static constexpr std::size_t kSternSubsetPlanCacheMaxEntries = 2'000'000U;

template <typename Fn>
static void parallel_chunks(low_weight::WorkerPool *pool,
                            std::size_t count,
                            int requested_workers,
                            Fn &&fn) {
  if (count == 0U) {
    return;
  }
  if (pool == nullptr) {
    fn(0U, count, 0);
    return;
  }
  pool->parallel_chunks(count, requested_workers, std::forward<Fn>(fn));
}

static std::size_t pair_offset_for_first_index(std::size_t n, std::size_t a) {
  return a * (2U * n - a - 1U) / 2U;
}

template <typename Fn>
static void parallel_pair_first_indices(low_weight::WorkerPool *pool,
                                        std::size_t n,
                                        int requested_workers,
                                        Fn &&fn) {
  if (n < 2U) {
    return;
  }
  if (pool == nullptr) {
    fn(0U, n, 0);
    return;
  }
  const std::size_t total = n * (n - 1U) / 2U;
  const int workers = static_cast<int>(std::min(
      n - 1U, static_cast<std::size_t>(
                  std::max(1, std::min(requested_workers, pool->worker_count())))));
  if (workers <= 1) {
    fn(0U, n, 0);
    return;
  }
  const auto parts = static_cast<std::size_t>(workers);
  std::vector<std::size_t> bounds(parts + 1U, n);
  bounds[0] = 0U;
  for (std::size_t k = 1U; k < parts; ++k) {
    const std::size_t target = (total / parts) * k + ((total % parts) * k) / parts;
    std::size_t lo = bounds[k - 1U];
    std::size_t hi = n;
    while (lo < hi) {
      const std::size_t mid = lo + (hi - lo) / 2U;
      if (pair_offset_for_first_index(n, mid) < target) {
        lo = mid + 1U;
      } else {
        hi = mid;
      }
    }
    bounds[k] = lo;
  }
  pool->run_indexed(workers, [&](int worker) {
    const auto w = static_cast<std::size_t>(worker);
    if (bounds[w] < bounds[w + 1U]) {
      fn(bounds[w], bounds[w + 1U], worker);
    }
  });
}

// C(n, p), exact, saturating at the largest uint64; zero when p is negative
// or exceeds n.
static std::uint64_t stern_combination_saturating(std::size_t n, int p) {
  return checked_math::choose_u64_saturating(n, p);
}

// C(n, p) when it is at most `cap`, else cap + 1 (also for negative p).
static std::size_t combination_count_capped(std::size_t n, int p, std::size_t cap) {
  if (p < 0) {
    return cap + 1U;
  }
  const std::uint64_t count = stern_combination_saturating(n, p);
  return count > static_cast<std::uint64_t>(cap) ? cap + 1U
                                                 : static_cast<std::size_t>(count);
}

static void append_subset_plan_rec(SternSubsetPlan &plan,
                                   std::size_t next_row,
                                   std::size_t end_row,
                                   int remaining,
                                   std::vector<std::uint32_t> &scratch) {
  if (remaining == 0) {
    SternLeftSubsetRef ref;
    ref.index_offset = plan.index_slab.size();
    ref.index_count = scratch.size();
    plan.index_slab.insert(plan.index_slab.end(), scratch.begin(), scratch.end());
    plan.refs.push_back(ref);
    return;
  }
  const std::size_t need = static_cast<std::size_t>(remaining);
  for (std::size_t row = next_row; row + need <= end_row; ++row) {
    scratch.push_back(static_cast<std::uint32_t>(row));
    append_subset_plan_rec(plan, row + 1U, end_row, remaining - 1, scratch);
    scratch.pop_back();
  }
}

// An empty cache allocates nothing. Inserting the right plan preserves pointers to the left plan.
static thread_local std::forward_list<SternSubsetPlan> stern_subset_plan_cache;

struct SternSubsetPlanCacheScope {
  bool active = true;
  explicit SternSubsetPlanCacheScope(bool enabled = true) : active(enabled) {
    if (active) {
      stern_subset_plan_cache.clear();
    }
  }
  ~SternSubsetPlanCacheScope() {
    if (active) {
      stern_subset_plan_cache.clear();
    }
  }

  SternSubsetPlanCacheScope(const SternSubsetPlanCacheScope &) = delete;
  SternSubsetPlanCacheScope &operator=(const SternSubsetPlanCacheScope &) =
      delete;
};

static const SternSubsetPlan *get_subset_plan(SearchState &state,
                                              std::size_t row_begin,
                                              std::size_t row_count,
                                              int subset_size) {
  if (subset_size < 0 || static_cast<std::size_t>(subset_size) > row_count) {
    return nullptr;
  }
  const std::size_t entries =
      combination_count_capped(row_count, subset_size, kSternSubsetPlanCacheMaxEntries);
  if (entries > kSternSubsetPlanCacheMaxEntries) {
    return nullptr;
  }
  for (const SternSubsetPlan &plan : stern_subset_plan_cache) {
    if (plan.row_begin == row_begin && plan.row_count == row_count &&
        plan.subset_size == subset_size) {
      state.stern_subset_plan_cache_hits += 1U;
      return &plan;
    }
  }

  SternSubsetPlan plan;
  plan.row_begin = row_begin;
  plan.row_count = row_count;
  plan.subset_size = subset_size;
  plan.refs.reserve(entries);
  plan.index_slab.reserve(entries * static_cast<std::size_t>(std::max(0, subset_size)));
  std::vector<std::uint32_t> scratch;
  scratch.reserve(static_cast<std::size_t>(std::max(0, subset_size)));
  append_subset_plan_rec(plan, row_begin, row_begin + row_count, subset_size, scratch);
  state.stern_subset_plan_cache_builds += 1U;
  state.stern_subset_plan_cached_entries += static_cast<std::uint64_t>(plan.refs.size());
  return &stern_subset_plan_cache.emplace_front(std::move(plan));
}

static std::uint64_t subset_window_xor(const std::vector<std::uint64_t> &row_window_value,
                                       const std::vector<std::uint32_t> &index_slab,
                                       const SternLeftSubsetRef &ref) {
  std::uint64_t v = 0ULL;
  for (std::size_t i = 0; i < ref.index_count; ++i) {
    v ^= row_window_value[static_cast<std::size_t>(index_slab[ref.index_offset + i])];
  }
  return v;
}

// The single definition of the window rule. The enumerator calls it with the
// subset-plan entry counts it is about to use; the pre-run feasibility estimate
// calls it with the modeled counts for the same (p1, p2, rank) split. Entry
// counts are taken as `long double` so both callers reach the same arithmetic.
static int choose_effective_window_len(const SternConfig &cfg,
                                       int configured_window,
                                       std::size_t n_free,
                                       long double left_entries,
                                       long double right_entries) {
  if (!cfg.adaptive_window || configured_window <= 0 || n_free == 0U ||
      left_entries <= 0.0L || right_entries <= 0.0L) {
    return configured_window;
  }
  const int target = std::max(1, cfg.window_target_matches);
  const long double product = left_entries * right_entries;
  const long double target_ld = static_cast<long double>(target);
  // The window length that puts the expected match count at the target is
  // ceil(log2(L1*L2 / T)), and the window moves in both directions: at the
  // default window of 12, L1*L2 / 2^12 is usually below the target, so
  // lowering is the common adjustment; a window longer than the balance point
  // spends elimination work buying matches the search does not have.
  const int needed =
      product <= target_ld
          ? 0
          : static_cast<int>(std::ceil(std::log2(product / target_ld)));
  const int dense_cap = configured_window <= 20 ? 20 : 63;
  // Keep the adaptive window a strict subset of the free columns (n_free - 1).
  const int cap = std::max(0, std::min<int>({dense_cap, static_cast<int>(n_free) - 1, 63}));
  // Keep at least one keyed bit when two or more free columns exist. With one
  // free column the strict-subset cap is zero, so keyed matching is disabled.
  const int floor_len = std::min(1, cap);
  return std::max(floor_len, std::min(needed, cap));
}

static void observe_effective_window(SearchState &state, int configured_window, int effective_window) {
  if (effective_window <= 0) {
    return;
  }
  state.stern_effective_window_min = std::min(state.stern_effective_window_min, effective_window);
  state.stern_effective_window_max = std::max(state.stern_effective_window_max, effective_window);
  if (effective_window > configured_window) {
    state.stern_adaptive_window_raises += 1U;
  } else if (effective_window < configured_window) {
    state.stern_adaptive_window_lowers += 1U;
  }
}

static void flush_to_shared_store(SearchState &state,
                                  const SternConfig &cfg,
                                  std::size_t cols);

static void note_memory_stop(SearchState &state) {
  if (state.memory_capacity_reached) {
    return;
  }
  state.memory_capacity_reached = true;
  state.stopped_by_stability = true;
  merge_stop_reason(state.stop_reason, "memory-budget");
}

// Mirrors a store-side capacity refusal onto the state that drives the search.
static void note_store_capacity(SearchState &state) {
  if (state.row_store.capacity_reached) {
    note_memory_stop(state);
  }
}

// Whether a row a round's one stream just kept is new to the search: a row the merged store would still take, so
// each row is recorded once, whether the store holds it already or refused it.
static bool discovered(const SearchState &state, const std::uint64_t *row, std::size_t words, int weight) {
  return state.discovery_timeline != nullptr && state.discovery_store->would_store(row, words, weight);
}

// The timeline's retained-store rank after the merged store `store` dropped or refused rows the timeline recorded.
static void rebuild_timeline_store_rank(low_weight::BoundedSearchTimeline &timeline,
                                        const low_weight::ClassRetainingRowDeduper &store) {
  timeline.rebuild_retained_store_rank([&](auto &&visit) {
    store.for_each_row([&](const std::uint64_t *row, std::size_t words, int) { visit(row, words); });
  });
}

// `exact_below`: the weight is exact below it (a capped weight at or above it is
// only a lower bound). Every exact positive weight of a search row enters the
// occurrence histogram, the saturation stop's hit counts, before the floor and
// ceiling filters; seeded rows pass 0.
static void add_candidate(SearchState &state,
                          const std::uint64_t *row,
                          std::size_t words,
                          int weight,
                          int floor_weight,
                          int ceiling_weight,
                          std::uint64_t evaluation,
                          int exact_below) {
  if (weight <= 0) {
    return;
  }
  if (weight < exact_below && static_cast<std::size_t>(weight) < state.occurrence_weight_counts.size()) {
    state.occurrence_weight_counts[static_cast<std::size_t>(weight)] += 1U;
  }
  if (floor_weight > 0 && weight < floor_weight) {
    return;
  }
  if (ceiling_weight > 0 && weight > ceiling_weight) {
    return;
  }
  state.candidate_rows += 1U;
  if (state.best_weight == 0 || weight < state.best_weight) {
    state.best_weight = weight;
    state.best_weight_trial_count = 1;
  } else if (weight == state.best_weight) {
    state.best_weight_trial_count += 1;
  }
  const bool rejected_without_allocation =
      state.row_store.rejects_without_allocation(weight);
  if (rejected_without_allocation) {
    // Same counters insert() applies to a rejected weight; the row is never
    // read, so a capped-out collision may pass no row at all.
    state.row_store.note_rejected_weight(weight);
    return;
  }
  const std::uint64_t prune_generation_before =
      state.row_store.prune_generation;
  const bool discovery = discovered(state, row, words, weight);
  // The store refuses a row at its planned hard capacity before allocating;
  // a full lowest class cannot be split without changing the exact feed, so
  // the search stops with the verified prefix and discloses incompleteness.
  const bool retained =
      state.row_store.insert(row, words, weight, exact_below == 0);
  if (retained && discovery) {
    state.discovery_timeline->retained_insert(row, words, weight, state.discovery_evaluations + evaluation);
  }
  note_store_capacity(state);
  if (state.active_search_timeline.started()) {
    const bool store_pruned =
        state.row_store.prune_generation !=
        prune_generation_before;
    if (store_pruned) {
      state.active_search_timeline.rebuild_retained_store_rank(
          [&](auto &&visit) {
            state.row_store.for_each_row(
                [&](const std::uint64_t *retained_row, std::size_t row_words, int) {
                  visit(retained_row, row_words);
                });
          });
    }
    if (retained) {
      state.active_search_timeline.retained_insert(
          row, words, weight, evaluation);
    } else if (store_pruned) {
      state.active_search_timeline.retained_store_changed(
          evaluation);
    }
  }
  // A seed or inner shard hands its rows to the merged store before reaching
  // its own capacity.
  if (state.shared_store != nullptr) {
    const std::size_t worker_flush =
        (state.is_inner_shard && state.shared_store->cfg != nullptr &&
         state.shared_store->cfg->planned_worker_row_capacity > 0U)
            ? (state.shared_store->cfg->planned_worker_row_capacity > 1U
                   ? state.shared_store->cfg->planned_worker_row_capacity - 1U
                   : 1U)
            : state.shared_store->flush_rows;
    if (state.row_store.size() >= std::min(state.shared_store->flush_rows, worker_flush)) {
      flush_to_shared_store(state, *state.shared_store->cfg,
                            state.shared_store->cols);
    }
  }
}

// Dense Stern bucket for practical windows, with a sorted flat fallback for
// larger windows.  The common `window <= 20` case gets O(1) lookup in a
// 2^window table and avoids per-bucket heap allocations.  Larger windows stay
// supported without allocating enormous empty tables.
struct SternDenseBucketTable {
  static constexpr std::uint32_t kInvalid = std::numeric_limits<std::uint32_t>::max();

  bool dense = false;
  std::vector<std::uint32_t> heads;
  std::vector<std::uint32_t> tails;
  std::vector<std::uint32_t> next;
  std::vector<std::uint64_t> values;
  std::vector<std::uint32_t> sparse_order;
  std::vector<SternLeftSubsetRef> refs;

  // Dense tables hold 2^window_len buckets; every stored and queried value is
  // masked to window_len bits, so each value indexes a bucket directly.
  void reset(int window_len, std::size_t expected_entries) {
    if (expected_entries >= static_cast<std::size_t>(kInvalid)) {
      throw std::length_error("Stern left subset table exceeds uint32 capacity");
    }
    const bool was_dense = dense;
    dense = window_len >= 0 && window_len <= 20;
    if (dense) {
      const std::size_t bucket_count = std::size_t{1} << static_cast<unsigned int>(window_len);
      if (was_dense && heads.size() == bucket_count && tails.size() == bucket_count &&
          values.size() <= (bucket_count >> 2U)) {
        for (std::uint64_t v : values) {
          const auto b = static_cast<std::size_t>(v);
          heads[b] = kInvalid;
          tails[b] = kInvalid;
        }
      } else {
        heads.assign(bucket_count, kInvalid);
        tails.assign(bucket_count, kInvalid);
      }
    } else {
      heads.clear();
      tails.clear();
      sparse_order.reserve(expected_entries);
    }
    values.clear();
    next.clear();
    sparse_order.clear();
    refs.clear();
    values.reserve(expected_entries);
    next.reserve(expected_entries);
    refs.reserve(expected_entries);
  }

  void prepare_prefilled(int window_len, std::size_t entry_count) {
    reset(window_len, entry_count);
    refs.resize(entry_count);
    values.resize(entry_count, 0ULL);
    next.assign(entry_count, kInvalid);
  }

  void rebuild_links_from_prefilled() {
    if (!dense) {
      finalize();
      return;
    }
    for (std::uint32_t idx = 0; idx < refs.size(); ++idx) {
      const std::size_t bucket = static_cast<std::size_t>(values[idx]);
      if (heads[bucket] == kInvalid) {
        heads[bucket] = idx;
        tails[bucket] = idx;
      } else {
        next[tails[bucket]] = idx;
        tails[bucket] = idx;
      }
    }
  }

  void add(std::uint64_t value, const SternLeftSubsetRef &ref) {
    if (refs.size() >= static_cast<std::size_t>(kInvalid)) {
      throw std::length_error("Stern left subset table exceeds uint32 capacity");
    }
    const auto idx = static_cast<std::uint32_t>(refs.size());
    refs.push_back(ref);
    values.push_back(value);
    next.push_back(kInvalid);
    if (!dense) {
      return;
    }
    const std::size_t bucket = static_cast<std::size_t>(value);
    if (heads[bucket] == kInvalid) {
      heads[bucket] = idx;
      tails[bucket] = idx;
    } else {
      next[tails[bucket]] = idx;
      tails[bucket] = idx;
    }
  }

  void finalize() {
    if (dense) {
      return;
    }
    sparse_order.resize(refs.size());
    std::iota(sparse_order.begin(), sparse_order.end(), 0U);
    std::sort(sparse_order.begin(), sparse_order.end(), [&](std::uint32_t a, std::uint32_t b) {
      if (values[a] != values[b]) {
        return values[a] < values[b];
      }
      return a < b;
    });
  }

  template <typename Fn>
  std::uint64_t for_each(std::uint64_t value, Fn &&fn) const {
    std::uint64_t count = 0U;
    if (dense) {
      const std::size_t bucket = static_cast<std::size_t>(value);
      for (std::uint32_t idx = heads[bucket]; idx != kInvalid; idx = next[idx]) {
        ++count;
        fn(refs[idx]);
      }
      return count;
    }
    const auto lower = std::lower_bound(
        sparse_order.begin(), sparse_order.end(), value, [&](std::uint32_t idx, std::uint64_t needle) {
          return values[idx] < needle;
        });
    for (auto it = lower; it != sparse_order.end() && values[*it] == value; ++it) {
      ++count;
      fn(refs[*it]);
    }
    return count;
  }
};

struct SternRightScratch {
  std::vector<std::uint64_t> xor1;
  std::vector<std::uint64_t> xor2;
  std::vector<std::uint64_t> combined;
  std::vector<std::size_t> subset;

  void prepare(std::size_t words, int subset_size) {
    xor1.resize(words);
    xor2.resize(words);
    combined.resize(words);
    subset.clear();
    subset.reserve(
        static_cast<std::size_t>(std::max(1, subset_size)));
  }
};

// One instance belongs to one seed and is reused by all its evaluations.
// Seeds themselves remain independent and may run concurrently. The bucket
// table is deliberately included: recreating its 2^window heads/tails arrays
// for every permutation dominated small and medium Stern runs.
// Independent redundancy columns available to Stern window matching.
// validate_stern_layout guarantees tripled tb==3 rows satisfy col[q] ^ col[q+nB] == col[q+2*nB]
// on every row, so each qubit contributes at most 2 independent columns (2 * (cols / 3) total);
// the dependent 3rd column of every qubit is excluded from free_cols to prevent hash-bucket collapse.
static inline std::size_t stern_independent_free_cols(std::size_t cols, std::size_t rank, int tb) {
  const std::size_t indep_cols = (tb == 3 && (cols % 3U) == 0U) ? (2U * (cols / 3U)) : cols;
  return indep_cols > rank ? indep_cols - rank : 0U;
}

// Paired 2q-bit `[X'|Z']` execution context for tripled `tb == 3` rows (including `[X|Z]` lifted from `tb == 2`).
// Eliminating on two `ceil(q/64)`-word halves drops each qubit's dependent 3rd column up front and lets both the
// single-row baseline and collision checks weigh Pauli support via word-aligned SIMD OR / XOR-OR popcounts.
struct SternPairedContext {
  std::size_t n_qubits = 0U;
  std::size_t half_words = 0U;
  std::size_t full_cols = 0U;
  std::size_t full_words = 0U;
  const std::uint64_t *mask_x = nullptr;
  const std::uint64_t *mask_z = nullptr;

  void expand_row(const std::uint64_t *pair_row, std::uint64_t *full_out) const noexcept {
    low_weight::zero_words(full_out, full_words);
    const std::uint64_t *x = pair_row;
    const std::uint64_t *z = pair_row + half_words;
    const auto put = [&](std::size_t bit, std::uint64_t value) noexcept {
      const std::size_t shift = bit & 63U;
      full_out[bit >> 6U] |= value << shift;
      if (shift != 0U && (bit >> 6U) + 1U < full_words) {
        full_out[(bit >> 6U) + 1U] |= value >> (64U - shift);
      }
    };
    for (std::size_t word = 0U; word < half_words; ++word) {
      const std::uint64_t x_orig = x[word] ^ (z[word] & mask_x[word]);
      const std::uint64_t z_orig = z[word] ^ (x[word] & mask_z[word]);
      put(64U * word, x_orig);
      put(n_qubits + 64U * word, z_orig);
      put(2U * n_qubits + 64U * word, x_orig ^ z_orig);
    }
  }

  void expand_xor(const std::uint64_t *left_row,
                  const std::uint64_t *right_row,
                  std::uint64_t *full_out) const noexcept {
    low_weight::zero_words(full_out, full_words);
    const std::uint64_t *xa = left_row;
    const std::uint64_t *za = left_row + half_words;
    const std::uint64_t *xb = right_row;
    const std::uint64_t *zb = right_row + half_words;
    const auto put = [&](std::size_t bit, std::uint64_t value) noexcept {
      const std::size_t shift = bit & 63U;
      full_out[bit >> 6U] |= value << shift;
      if (shift != 0U && (bit >> 6U) + 1U < full_words) {
        full_out[(bit >> 6U) + 1U] |= value >> (64U - shift);
      }
    };
    for (std::size_t word = 0U; word < half_words; ++word) {
      const std::uint64_t x = xa[word] ^ xb[word];
      const std::uint64_t z = za[word] ^ zb[word];
      const std::uint64_t x_orig = x ^ (z & mask_x[word]);
      const std::uint64_t z_orig = z ^ (x & mask_z[word]);
      put(64U * word, x_orig);
      put(n_qubits + 64U * word, z_orig);
      put(2U * n_qubits + 64U * word, x_orig ^ z_orig);
    }
  }
};

struct SternEvaluationScratch {
  std::vector<int> free_cols;
  std::vector<unsigned char> is_pivot_col;
  std::vector<unsigned char> qubit_cols_used;
  std::vector<unsigned char> coord_pivot_count;
  std::vector<unsigned char> coord_seen;
  std::vector<std::uint32_t> row_order;
  std::vector<std::uint64_t> full_row_scratch;
  std::vector<std::uint64_t> row_group_value;
  std::vector<std::uint64_t> row_window_value;
  SternDenseBucketTable bucket;
  std::vector<std::uint32_t> left_index_slab;
  std::vector<std::uint64_t> left_row_slab;
  std::vector<SternRightScratch> right;
};

static void materialize_subset_xor(const Matrix &basis_rref,
                                   const std::vector<std::uint32_t> &row_order,
                                   const std::vector<std::uint32_t> &index_slab,
                                   const SternLeftSubsetRef &ref,
                                   std::vector<std::uint64_t> &out) {
  if (ref.index_count == 2U) {
    const std::size_t r0 = static_cast<std::size_t>(row_order[index_slab[ref.index_offset]]);
    const std::size_t r1 = static_cast<std::size_t>(row_order[index_slab[ref.index_offset + 1U]]);
    low_weight::xor_words_into(out.data(), basis_rref.row(r0), basis_rref.row(r1), basis_rref.words);
    return;
  }
  low_weight::zero_words(out.data(), basis_rref.words);
  for (std::size_t i = 0; i < ref.index_count; ++i) {
    const std::size_t row = static_cast<std::size_t>(row_order[index_slab[ref.index_offset + i]]);
    low_weight::xor_words(out.data(), basis_rref.row(row), basis_rref.words);
  }
}

static void materialize_subset_xor(const Matrix &basis_rref,
                                   const std::vector<std::uint32_t> &row_order,
                                   const std::vector<std::size_t> &indices,
                                   std::vector<std::uint64_t> &out) {
  if (indices.size() == 2U) {
    low_weight::xor_words_into(
        out.data(),
        basis_rref.row(row_order[indices[0]]),
        basis_rref.row(row_order[indices[1]]),
        basis_rref.words);
    return;
  }
  low_weight::zero_words(out.data(), basis_rref.words);
  for (std::size_t idx : indices) {
    low_weight::xor_words(out.data(), basis_rref.row(row_order[idx]), basis_rref.words);
  }
}

static int active_retention_cap(const SearchState &state,
                                int floor_weight,
                                int ceiling_weight) {
  int target_cap = ceiling_weight > 0 ? ceiling_weight : std::numeric_limits<int>::max();
  if (state.row_store.rank_frontier_weight > 0) {
    target_cap = std::min(target_cap, state.row_store.rank_frontier_weight);
  }
  if (ceiling_weight <= 0 &&
      state.row_store.enabled &&
      state.row_store.class_limit > 0 &&
      static_cast<int>(state.row_store.classes.size()) >= state.row_store.class_limit &&
      !state.row_store.classes.empty()) {
    const int class_cap = state.row_store.heaviest_class_weight();
    if (floor_weight <= class_cap + 1 &&
        state.best_weight > 0 &&
        state.best_weight <= class_cap) {
      target_cap = std::min(target_cap, class_cap);
    }
  }
  return target_cap;
}

static inline void record_capped_rejections_fast(SearchState &sink,
                                                 int reject_cap,
                                                 int floor_weight,
                                                 int ceiling_weight,
                                                 std::size_t count) {
  if (count == 0U) {
    return;
  }
  if ((floor_weight > 0 && reject_cap < floor_weight) ||
      (ceiling_weight > 0 && reject_cap > ceiling_weight)) {
    return;
  }
  sink.candidate_rows += count;
  sink.row_store.note_rejected_weight_count(reject_cap, count);
}

static void stern_single_row_baseline(const Matrix &rref,
                                      std::size_t pivot_count,
                                      SearchState &state,
                                      int floor_weight,
                                      int ceiling_weight,
                                      int tb,
                                      const SternPairedContext *paired,
                                      std::vector<std::uint64_t> &full_row_scratch,
                                      const std::vector<std::uint32_t> *changed_rows_only = nullptr) {
  int target_cap = active_retention_cap(state, floor_weight, ceiling_weight);
  int reject_cap = target_cap == std::numeric_limits<int>::max() ? target_cap : target_cap + 1;
  if (paired != nullptr) {
    full_row_scratch.resize(paired->full_words);
    const std::size_t row_total = changed_rows_only != nullptr ? changed_rows_only->size() : pivot_count;
    for (std::size_t idx = 0; idx < row_total; ++idx) {
      const std::size_t r = changed_rows_only != nullptr ? static_cast<std::size_t>((*changed_rows_only)[idx]) : idx;
      if (r >= pivot_count) {
        continue;
      }
      const std::uint64_t *pair_row = rref.row(r);
      const int w = packed_popcount::or_popcount_words_capped(
          pair_row, pair_row + paired->half_words, paired->half_words, reject_cap);
      if (w <= 0) {
        continue;
      }
      if (__builtin_expect(w >= reject_cap && state.best_weight > 0 && reject_cap > state.best_weight, 1)) {
        record_capped_rejections_fast(state, w, floor_weight, ceiling_weight, 1U);
        continue;
      }
      const bool skip_materialize =
          w >= reject_cap ||
          (floor_weight > 0 && w < floor_weight) ||
          (ceiling_weight > 0 && w > ceiling_weight) ||
          state.row_store.rejects_without_allocation(w);
      if (!skip_materialize) {
        paired->expand_row(pair_row, full_row_scratch.data());
      }
      add_candidate(
          state, skip_materialize ? nullptr : full_row_scratch.data(),
          paired->full_words, w, floor_weight, ceiling_weight, state.evaluations + 1U, reject_cap);
      target_cap = active_retention_cap(state, floor_weight, ceiling_weight);
      reject_cap = target_cap == std::numeric_limits<int>::max() ? target_cap : target_cap + 1;
    }
    return;
  }
  // validate_stern_layout admits only tripled tb=3 rows
  const low_weight::MetricLayout metric_layout(rref.words, rref.cols, tb, tb == 3);
  const std::size_t row_total = changed_rows_only != nullptr ? changed_rows_only->size() : pivot_count;
  for (std::size_t idx = 0; idx < row_total; ++idx) {
    const std::size_t r = changed_rows_only != nullptr ? static_cast<std::size_t>((*changed_rows_only)[idx]) : idx;
    if (r >= pivot_count) {
      continue;
    }
    const int w = low_weight::metric_weight_capped(rref.row(r), metric_layout, reject_cap);
    if (w <= 0) {
      continue;
    }
    if (__builtin_expect(w >= reject_cap && state.best_weight > 0 && reject_cap > state.best_weight, 1)) {
      record_capped_rejections_fast(state, w, floor_weight, ceiling_weight, 1U);
      continue;
    }
    add_candidate(
        state, rref.row(r), rref.words, w, floor_weight, ceiling_weight,
        state.evaluations + 1U, reject_cap);
    target_cap = active_retention_cap(state, floor_weight, ceiling_weight);
    reject_cap = target_cap == std::numeric_limits<int>::max() ? target_cap : target_cap + 1;
  }
}

// Advance strictly increasing `indices` (size `p`) to the next p-subset of
// {0, ..., bound - 1} in lexicographic order; false once exhausted.
static inline bool advance_combination(std::vector<std::size_t> &indices, std::size_t bound, int p) {
  int j = p - 1;
  while (j >= 0 && indices[static_cast<std::size_t>(j)] == bound - static_cast<std::size_t>(p - j)) {
    --j;
  }
  if (j < 0) {
    return false;
  }
  ++indices[static_cast<std::size_t>(j)];
  for (int q = j + 1; q < p; ++q) {
    indices[static_cast<std::size_t>(q)] = indices[static_cast<std::size_t>(q - 1)] + 1U;
  }
  return indices.front() < bound;
}

// Number of p-subsets one half enumerates: the cached plan when there is one.
static std::size_t subset_family_entry_count(const SternSubsetPlan *plan, int p, std::size_t rows) {
  if (plan != nullptr) {
    return plan->refs.size();
  }
  if (p == 0) {
    return 1U;
  }
  if (p == 1) {
    return rows;
  }
  if (p == 2) {
    return rows * (rows > 0 ? (rows - 1U) : 0U) / 2U;
  }
  return combination_count_capped(rows, p, kSternSubsetPlanCacheMaxEntries);
}

// Per-permutation Stern-style enumeration after RREF.
//
// Strategy:
//   * basis_rref has rank-many rows, each in [I_k | A] form over the original
//     columns; weights come from popcounts of full rows.
//   * The free columns are the non-pivot entries of `perm` in `perm` order
//     (or the caller's precomputed list). Each window is `len` consecutive
//     entries of that list; adjacent windows are gathered as one group from a
//     uniformly random start (or from the start of the list when
//     `force_prefix_window` is set).
//   * We split the rank rows into halves L1 (rows 0..k1) and L2 (rows k1..k).
//     For each subset of size p1 from L1 we hash on the window value.
//     For each subset of size p2 from L2 we look up matching window values
//     and reconstruct the codeword by XORing the basis rows.
//
// Non-negative p1/p2 values are accepted. Values above two use the generic
// cached combination-index plan and grow combinatorially.
//
// Every candidate reaches `state`; state.best_weight drives pruning.
template <class ScanFn>
static inline bool dispatch_batch_xor_scan(std::size_t width,
                                           bool pauli_halves,
                                           const std::uint64_t *acc,
                                           const std::uint64_t *rows,
                                           std::size_t count,
                                           int cap,
                                           ScanFn &&on_hit) {
  if (pauli_halves) {
    switch (width) {
      case 1U: packed_popcount::for_each_pauli_xor_popcount_below_cap<1U>(acc, rows, count, cap, on_hit); return true;
      case 2U: packed_popcount::for_each_pauli_xor_popcount_below_cap<2U>(acc, rows, count, cap, on_hit); return true;
      case 3U: packed_popcount::for_each_pauli_xor_popcount_below_cap<3U>(acc, rows, count, cap, on_hit); return true;
      case 4U: packed_popcount::for_each_pauli_xor_popcount_below_cap<4U>(acc, rows, count, cap, on_hit); return true;
      case 5U: packed_popcount::for_each_pauli_xor_popcount_below_cap<5U>(acc, rows, count, cap, on_hit); return true;
      case 6U: packed_popcount::for_each_pauli_xor_popcount_below_cap<6U>(acc, rows, count, cap, on_hit); return true;
      case 7U: packed_popcount::for_each_pauli_xor_popcount_below_cap<7U>(acc, rows, count, cap, on_hit); return true;
      case 8U: packed_popcount::for_each_pauli_xor_popcount_below_cap<8U>(acc, rows, count, cap, on_hit); return true;
      default: return false;
    }
  }
  switch (width) {
    case 1U: packed_popcount::for_each_xor_popcount_below_cap<1U>(acc, rows, count, cap, on_hit); return true;
    case 2U: packed_popcount::for_each_xor_popcount_below_cap<2U>(acc, rows, count, cap, on_hit); return true;
    case 3U: packed_popcount::for_each_xor_popcount_below_cap<3U>(acc, rows, count, cap, on_hit); return true;
    case 4U: packed_popcount::for_each_xor_popcount_below_cap<4U>(acc, rows, count, cap, on_hit); return true;
    case 5U: packed_popcount::for_each_xor_popcount_below_cap<5U>(acc, rows, count, cap, on_hit); return true;
    case 6U: packed_popcount::for_each_xor_popcount_below_cap<6U>(acc, rows, count, cap, on_hit); return true;
    case 7U: packed_popcount::for_each_xor_popcount_below_cap<7U>(acc, rows, count, cap, on_hit); return true;
    case 8U: packed_popcount::for_each_xor_popcount_below_cap<8U>(acc, rows, count, cap, on_hit); return true;
    default: return false;
  }
}

static void run_stern_for_permutation(const Matrix &basis_rref,
                                     const std::vector<int> &perm,
                                     const std::vector<int> &pivot_cols_orig,
                                     const SternConfig &cfg,
                                     low_weight::WorkerPool *worker_pool,
                                     int inner_thread_budget,
                                     low_weight::Rng &rng,
                                     SearchState &state,
                                     SternEvaluationScratch &scratch,
                                     const std::vector<int> *free_cols_override = nullptr,
                                     bool force_prefix_window = false,
                                     const SternPairedContext *paired = nullptr,
                                     const std::vector<std::uint32_t> *changed_rows_only = nullptr) {
  const int p1 = std::max(0, cfg.p1);
  const int p2 = std::max(0, cfg.p2);
  int window_len = std::max(0, cfg.window);
  const int windows_per_eval = std::max(1, cfg.windows_per_eval);
  const int floor_weight = cfg.weight_floor;
  const int ceiling_weight = cfg.weight_ceiling;
  const bool prune_by_best = cfg.prune_by_best;
  const std::size_t k = pivot_cols_orig.size();
  if (k == 0U) {
    return;
  }
  const std::size_t cols = basis_rref.cols;
  const std::size_t words = basis_rref.words;
  const std::size_t store_cols = paired != nullptr ? paired->full_cols : cols;
  const std::size_t store_words = paired != nullptr ? paired->full_words : words;

  // Identify the "free" columns: every column in `perm` that did not
  // become a pivot.  They are the redundancy columns of the systematic form.
  // A CC-walk caller passes them precomputed (and pre-shuffled) instead.
  scratch.free_cols.clear();
  const std::vector<int> *free_cols_ptr = nullptr;
  if (free_cols_override != nullptr) {
    free_cols_ptr = free_cols_override;
  } else {
    // `perm` is a permutation of every column and the pivots are a subset of
    // it, so the free columns are its non-pivot entries. On paired 2q-bit runs
    // `perm` (`pair_order`) already dropped each qubit's dependent 3rd column;
    // on unpaired tripled tb==3 layouts, filter it out here.
    scratch.is_pivot_col.assign(cols, 0U);
    const bool filter_tripled = paired == nullptr && cfg.tb == 3 && (cols % 3U) == 0U;
    const std::size_t n_qubits = filter_tripled ? cols / 3U : 0U;
    if (filter_tripled) {
      scratch.qubit_cols_used.assign(n_qubits, 0U);
    }
    for (int pc : pivot_cols_orig) {
      assert(pc >= 0 && static_cast<std::size_t>(pc) < cols);
      scratch.is_pivot_col[static_cast<std::size_t>(pc)] = 1U;
      if (filter_tripled) {
        scratch.qubit_cols_used[static_cast<std::size_t>(pc) % n_qubits] += 1U;
      }
    }
    const std::size_t expected_free =
        paired != nullptr ? (2U * paired->n_qubits > k ? 2U * paired->n_qubits - k : 0U)
                          : stern_independent_free_cols(cols, k, cfg.tb);
    scratch.free_cols.reserve(expected_free);
    for (int c : perm) {
      assert(c >= 0 && static_cast<std::size_t>(c) < cols);
      if (!scratch.is_pivot_col[static_cast<std::size_t>(c)]) {
        if (filter_tripled) {
          const std::size_t q = static_cast<std::size_t>(c) % n_qubits;
          if (scratch.qubit_cols_used[q] >= 2U) {
            continue;
          }
          scratch.qubit_cols_used[q] += 1U;
        }
        scratch.free_cols.push_back(c);
      }
    }
    assert(scratch.free_cols.size() == expected_free);
    free_cols_ptr = &scratch.free_cols;
  }
  const std::vector<int> &free_cols = *free_cols_ptr;

  // The heuristic reserves at least one free column outside its
  // non-empty window. With zero or one free column it uses only the single-row
  // baseline. Collisions over all free columns can still be valid nonzero
  // words; excluding those windows is a search-policy restriction.
  if (free_cols.size() <= 1U) {
    window_len = 0;
  } else if (window_len > static_cast<int>(free_cols.size()) - 1) {
    window_len = static_cast<int>(free_cols.size()) - 1;
  }

  // Single-row baseline: every nonzero row of the RREF (or changed rows on a CC walk step) is a candidate.
  stern_single_row_baseline(
      basis_rref, k, state, floor_weight, ceiling_weight, cfg.tb, paired, scratch.full_row_scratch, changed_rows_only);

  if (free_cols.empty() || window_len <= 0) {
    return;
  }
  if (window_len > 63) {
    state.stern_window_exceeds_key_width = true;
    return;
  }
  const std::size_t k1 = std::max<std::size_t>(1U, std::min(k - 1U, k / 2U));
  const std::size_t right_rows = k - k1;
  // The memory planner prices impossible subset families as empty. Match that
  // decision before adding caller-sized integers or reserving subset scratch.
  if (static_cast<std::size_t>(p1) > k1 ||
      static_cast<std::size_t>(p2) > right_rows) {
    return;
  }
  const int subset_size_total = p1 + p2;  // bounded by the admitted input rank
  const int current_cap = (state.best_weight > 0 && prune_by_best)
                              ? state.best_weight
                              : (ceiling_weight > 0 ? ceiling_weight : std::numeric_limits<int>::max());
  // `subset_size_total` is a lower bound on the Hamming weight.  Equality can
  // still be part of the current retained minimum class, so only prune when
  // the lower bound is strictly above the active cap.
  // A tb=2 coordinate holds at most two bits. For tb=3, validate_stern_layout
  // certifies even triplet parity before search, preserved by row operations,
  // so each supported coordinate also has exactly two bits.
  const int metric_subset_lower_bound =
      cfg.tb <= 1 ? subset_size_total
                  : (cfg.tb <= 3 ? subset_size_total / 2 + subset_size_total % 2 : 0);
  if (metric_subset_lower_bound > current_cap) {
    state.prune_skipped_pairs += 1U;
    return;
  }

  // Partition the k systematic rows into L1 (0..k1-1) and L2 (k1..k-1).
  // On block layouts (tb > 1), a two-pivot coordinate's two systematic rows sit
  // adjacent in RREF; placing its first row in L1 and its partner in L2 ensures
  // every two-pivot coordinate's 3rd-Pauli partner sum is in L1 x L2 while
  // keeping cross-coordinate pairs uniformly distributed.
  scratch.row_order.resize(k);
  const std::size_t pair_half_bits = paired != nullptr ? 64U * paired->half_words : 0U;
  const std::size_t n_coords =
      paired != nullptr ? paired->n_qubits
                        : ((cfg.tb > 1 && (cols % static_cast<std::size_t>(cfg.tb)) == 0U)
                               ? cols / static_cast<std::size_t>(cfg.tb)
                               : 0U);
  if (k >= 2U && n_coords > 0U) {
    auto coord_of = [&](std::size_t r) noexcept -> std::size_t {
      const auto pc = static_cast<std::size_t>(pivot_cols_orig[r]);
      return paired != nullptr ? (pc >= pair_half_bits ? pc - pair_half_bits : pc) : (pc % n_coords);
    };
    scratch.coord_pivot_count.assign(n_coords, 0U);
    for (std::size_t r = 0U; r < k; ++r) {
      const std::size_t q = coord_of(r);
      if (scratch.coord_pivot_count[q] < 3U) {
        scratch.coord_pivot_count[q] += 1U;
      }
    }
    std::size_t m2 = 0U;
    for (std::size_t q = 0U; q < n_coords; ++q) {
      if (scratch.coord_pivot_count[q] == 2U) {
        ++m2;
      }
    }
    if (m2 > 0U) {
      std::size_t w_left_pair = 0U;
      std::size_t w_left_single = m2;
      std::size_t w_right_pair = k1;
      std::size_t w_right_single = k1 + m2;
      scratch.coord_seen.assign(n_coords, 0U);
      for (std::size_t r = 0U; r < k; ++r) {
        const std::size_t q = coord_of(r);
        if (scratch.coord_pivot_count[q] == 2U) {
          if (scratch.coord_seen[q]++ == 0U) {
            scratch.row_order[w_left_pair++] = static_cast<std::uint32_t>(r);
          } else {
            scratch.row_order[w_right_pair++] = static_cast<std::uint32_t>(r);
          }
        } else if (w_left_single < k1) {
          scratch.row_order[w_left_single++] = static_cast<std::uint32_t>(r);
        } else {
          scratch.row_order[w_right_single++] = static_cast<std::uint32_t>(r);
        }
      }
    } else {
      std::iota(scratch.row_order.begin(), scratch.row_order.end(), 0U);
    }
  } else {
    std::iota(scratch.row_order.begin(), scratch.row_order.end(), 0U);
  }
  const std::vector<std::uint32_t> &row_order = scratch.row_order;
  const auto rref_row = [&](std::size_t idx) -> const std::uint64_t * {
    return basis_rref.row(row_order[idx]);
  };

  // Halve the rank rows.  For p1=p2=1 we only need a single split; for higher
  // p we still split into two halves but enumerate p1 / p2 from each half.
  const SternSubsetPlan *left_plan = p1 > 2 ? get_subset_plan(state, 0U, k1, p1) : nullptr;
  const SternSubsetPlan *right_plan = p2 > 2 ? get_subset_plan(state, k1, right_rows, p2) : nullptr;
  const std::size_t expected_left_entries = subset_family_entry_count(left_plan, p1, k1);
  const std::size_t right_entry_count = subset_family_entry_count(right_plan, p2, right_rows);

  // Multi-window amortization: instead of one independent random start (and
  // one k x span column gather) per window, take groups of adjacent disjoint
  // windows from a single random start and gather the whole group span once;
  // each window inside a group is then a shift+mask slice of the packed group
  // value. With the CC walk this is what lets one cheap elimination state
  // feed several birthday windows for ~one window's setup cost.
  const std::size_t n_free = free_cols.size();
  const int effective_window_len = choose_effective_window_len(
      cfg, window_len, n_free, expected_left_entries, right_entry_count);
  const std::size_t span = static_cast<std::size_t>(std::max(0, effective_window_len));
  std::size_t group_capacity = 1U;
  if (span > 0U && span <= 63U) {
    group_capacity = std::max<std::size_t>(1U, 63U / span);
    group_capacity = std::min<std::size_t>(group_capacity, n_free / std::max<std::size_t>(1U, span));
    group_capacity = std::max<std::size_t>(1U, group_capacity);
  }
  scratch.row_group_value.resize(k);
  scratch.row_window_value.resize(k);
  std::vector<std::uint64_t> &row_group_value =
      scratch.row_group_value;
  std::vector<std::uint64_t> &row_window_value =
      scratch.row_window_value;
  std::size_t group_windows_left = 0U;
  std::size_t group_window_index = 0U;
  for (int win_idx = 0; win_idx < std::max(1, windows_per_eval); ++win_idx) {
    // Granular timeout (per window offset): a single trial's window-matching
    // cost is otherwise unbounded, so a heavy tail trial could overrun the
    // wall-clock budget by a whole trial's worth of work. The check only
    // early-exits -- it never reorders or reseeds work -- so results are
    // bit-identical for runs that do not hit the timeout.
    if (low_weight_timeout_expired(cfg)) {
      break;
    }
    observe_effective_window(state, window_len, effective_window_len);
    if (span > n_free) {
      break;
    }
    if (group_windows_left == 0U) {
      // Start a fresh group: how many remaining windows fit one packed gather?
      const std::size_t remaining =
          static_cast<std::size_t>(std::max(1, windows_per_eval) - win_idx);
      const std::size_t group_n =
          std::max<std::size_t>(1U, std::min({group_capacity, remaining,
                                              span > 0U ? n_free / span : 1U}));
      const std::size_t group_span = group_n * span;
      const std::size_t start_in_free = [&]() {
        if (force_prefix_window) {
          return std::size_t{0};
        }
        return low_weight::uniform_index(rng, 0U, n_free - group_span);
      }();
      std::size_t col_word[64];
      unsigned int col_shift[64];
      for (std::size_t b = 0; b < group_span; ++b) {
        const std::size_t col = static_cast<std::size_t>(free_cols[start_in_free + b]);
        col_word[b] = col >> 6U;
        col_shift[b] = static_cast<unsigned int>(col & 63U);
      }
      for (std::size_t r = 0; r < k; ++r) {
        const std::uint64_t *row_ptr = rref_row(r);
        std::uint64_t v = 0ULL;
        for (std::size_t b = 0; b < group_span; ++b) {
          v |= ((row_ptr[col_word[b]] >> col_shift[b]) & 1ULL) << b;
        }
        row_group_value[r] = v;
      }
      group_windows_left = group_n;
      group_window_index = 0U;
    }
    const std::uint64_t window_mask =
        span >= 64U ? ~0ULL : ((1ULL << span) - 1ULL);
    const std::size_t shift = group_window_index * span;
    for (std::size_t r = 0; r < k; ++r) {
      row_window_value[r] = (row_group_value[r] >> shift) & window_mask;
    }
    group_windows_left -= 1U;
    group_window_index += 1U;

    const std::size_t parallelizable_work = std::max<std::size_t>(
        (p1 == 2 || (left_plan != nullptr && p1 > 2)) ? expected_left_entries : 0U,
        (p2 == 1 || p2 == 2 || (right_plan != nullptr && p2 > 2)) ? right_entry_count : 0U);
    const int window_inner_threads =
        (inner_thread_budget > 1 && parallelizable_work >= kSternInnerParallelMinSubsets)
            ? std::max(
                  1,
                  static_cast<int>(std::min<std::size_t>(
                      static_cast<std::size_t>(inner_thread_budget), parallelizable_work)))
            : 1;
    if (window_inner_threads > 1) {
      state.stern_inner_parallel_windows += 1U;
      state.stern_inner_threads_used = std::max(state.stern_inner_threads_used, window_inner_threads);
    }

    SternDenseBucketTable &bucket = scratch.bucket;
    std::vector<std::uint64_t> &left_row_slab = scratch.left_row_slab;
    left_row_slab.clear();
    const std::size_t approx_buckets =
        std::size_t{1} << static_cast<unsigned int>(std::min(20, std::max(0, effective_window_len)));
    const std::size_t row_slab_limit =
        (8U * 1024U * 1024U) /
        std::max<std::size_t>(sizeof(std::uint64_t), words * sizeof(std::uint64_t));
    const std::size_t batch_scan_width = paired != nullptr ? paired->half_words : words;
    const bool flat_p1_p2_one =
        p1 == 1 && p2 == 1 && window_inner_threads == 1 &&
        effective_window_len > 0 && effective_window_len <= 20 &&
        (paired != nullptr || cfg.tb <= 1 || cfg.tb == 3) &&
        batch_scan_width >= 1U && batch_scan_width <= 8U &&
        (approx_buckets <= 256U || k1 > (approx_buckets >> 2U)) &&
        k1 <= row_slab_limit;
    if (flat_p1_p2_one) {
      bucket.dense = false;
      bucket.values.clear();
      bucket.heads.assign(approx_buckets, 0U);
      bucket.tails.resize(approx_buckets);
      left_row_slab.resize(k1 * words);
      for (std::size_t a = 0U; a < k1; ++a) {
        bucket.heads[static_cast<std::size_t>(row_window_value[a])] += 1U;
      }
      std::uint32_t running = 0U;
      for (std::size_t b = 0U; b < approx_buckets; ++b) {
        const std::uint32_t cnt = bucket.heads[b];
        bucket.heads[b] = running;
        bucket.tails[b] = running;
        running += cnt;
      }
      for (std::size_t a = 0U; a < k1; ++a) {
        const std::size_t v1 = static_cast<std::size_t>(row_window_value[a]);
        const std::size_t slot = bucket.tails[v1]++;
        std::memcpy(left_row_slab.data() + slot * words, rref_row(a), words * sizeof(std::uint64_t));
      }
      if (low_weight_timeout_expired(cfg)) {
        break;
      }
      if (scratch.right.empty()) {
        scratch.right.resize(1U);
      }
      std::vector<std::uint64_t> &local_combined = scratch.right[0].combined;
      local_combined.resize(store_words);
      const low_weight::MetricLayout metric_layout(words, basis_rref.cols, cfg.tb, cfg.tb == 3);
      int cached_target_cap = active_retention_cap(state, floor_weight, ceiling_weight);
      int cached_reject_cap =
          cached_target_cap == std::numeric_limits<int>::max() ? cached_target_cap : cached_target_cap + 1;
      auto record_one_hit = [&](const std::uint64_t *left_row, const std::uint64_t *right_row) {
        if (cfg.tb <= 1 && 2 > cached_target_cap) {
          return;
        }
        const int retained_weight =
            (cfg.tb <= 1 && 2 >= cached_reject_cap)
                ? cached_reject_cap
                : (paired != nullptr
                       ? packed_popcount::pauli_xor_popcount_words_capped(
                             left_row, left_row + paired->half_words,
                             right_row, right_row + paired->half_words,
                             paired->half_words, cached_reject_cap)
                       : low_weight::metric_weight_xor_capped(
                             left_row, right_row, metric_layout, cached_reject_cap));
        if (retained_weight <= 0) {
          return;
        }
        state.candidate_generated_rows += 1U;
        if (__builtin_expect(
                retained_weight >= cached_reject_cap && state.best_weight > 0 && cached_reject_cap > state.best_weight,
                1)) {
          record_capped_rejections_fast(state, retained_weight, floor_weight, ceiling_weight, 1U);
          return;
        }
        const bool skip_materialize =
            retained_weight >= cached_reject_cap ||
            (floor_weight > 0 && retained_weight < floor_weight) ||
            (ceiling_weight > 0 && retained_weight > ceiling_weight) ||
            state.row_store.rejects_without_allocation(retained_weight);
        if (!skip_materialize) {
          if (paired != nullptr) {
            paired->expand_xor(left_row, right_row, local_combined.data());
          } else {
            low_weight::xor_words_into(local_combined.data(), left_row, right_row, words);
          }
        }
        add_candidate(
            state, skip_materialize ? nullptr : local_combined.data(),
            store_words, retained_weight, floor_weight, ceiling_weight, state.evaluations + 1U, cached_reject_cap);
        cached_target_cap = active_retention_cap(state, floor_weight, ceiling_weight);
        cached_reject_cap =
            cached_target_cap == std::numeric_limits<int>::max() ? cached_target_cap : cached_target_cap + 1;
      };
      std::uint64_t right_timeout_poll = 0U;
      std::uint64_t match_timeout_poll = 0U;
      bool match_deadline_hit = false;
      for (std::size_t a_offset = 0U; a_offset < right_rows; ++a_offset) {
        if (match_deadline_hit || state.memory_capacity_reached ||
            (((++right_timeout_poll & 255U) == 0U) && low_weight_timeout_expired(cfg))) {
          break;
        }
        const std::size_t a = k1 + a_offset;
        state.stern_pair_candidates += 1U;
        const std::size_t v2 = static_cast<std::size_t>(row_window_value[a]);
        const std::size_t begin = bucket.heads[v2];
        const std::size_t end = bucket.tails[v2];
        const std::size_t count = end - begin;
        if (count == 0U) {
          continue;
        }
        const std::uint64_t *right_row = rref_row(a);
        const std::uint64_t *bucket_ptr = left_row_slab.data() + begin * words;
        const bool poll_crosses = ((match_timeout_poll & 8191U) + count >= 8192U);
        const int initial_reject_cap = cached_reject_cap;
        const bool can_batch =
            !poll_crosses &&
            initial_reject_cap < std::numeric_limits<int>::max() &&
            state.best_weight > 0 && initial_reject_cap > state.best_weight &&
            (ceiling_weight <= 0 || initial_reject_cap > ceiling_weight);
        if (can_batch) {
          match_timeout_poll += count;
          state.stern_window_matches += count;
          if (cfg.tb <= 1 && 2 > cached_target_cap) {
            continue;
          }
          const int scan_cap =
              (paired == nullptr && cfg.tb == 3) ? low_weight::tripled_bit_cap(initial_reject_cap) : initial_reject_cap;
          std::size_t prev_end = 0U;
          dispatch_batch_xor_scan(
              batch_scan_width, paired != nullptr, right_row, bucket_ptr, count, scan_cap,
              [&](std::size_t offset) {
                const std::size_t skipped = offset - prev_end;
                if (skipped > 0U) {
                  state.candidate_generated_rows += skipped;
                  record_capped_rejections_fast(state, initial_reject_cap, floor_weight, ceiling_weight, skipped);
                }
                record_one_hit(bucket_ptr + offset * words, right_row);
                prev_end = offset + 1U;
              });
          const std::size_t trailing = count - prev_end;
          if (trailing > 0U) {
            state.candidate_generated_rows += trailing;
            record_capped_rejections_fast(state, initial_reject_cap, floor_weight, ceiling_weight, trailing);
          }
        } else {
          for (std::size_t m = 0U; m < count; ++m) {
            state.stern_window_matches += 1U;
            if (((++match_timeout_poll & 8191U) == 0U) && low_weight_timeout_expired(cfg)) {
              match_deadline_hit = true;
              break;
            }
            record_one_hit(bucket_ptr + m * words, right_row);
          }
        }
      }
      continue;
    }

    bucket.reset(effective_window_len, expected_left_entries);
    std::vector<std::uint32_t> &left_index_slab =
        scratch.left_index_slab;
    left_index_slab.clear();
    if (p1 >= 2 && (left_plan == nullptr || p1 <= 2)) {
      left_index_slab.reserve(expected_left_entries * static_cast<std::size_t>(p1));
    }
    const bool cache_left_rows =
        p1 == 2 &&
        right_entry_count >= approx_buckets &&
        expected_left_entries <= row_slab_limit;
    if (cache_left_rows) {
      left_row_slab.reserve(expected_left_entries * words);
    }

    auto push_left_subset = [&](const std::vector<std::size_t> &S1) {
      std::uint64_t v = 0ULL;
      SternLeftSubsetRef ref;
      ref.index_offset = left_index_slab.size();
      ref.index_count = S1.size();
      for (std::size_t r : S1) {
        v ^= row_window_value[r];
        left_index_slab.push_back(static_cast<std::uint32_t>(r));
      }
      bucket.add(v, ref);
    };

    if (left_plan != nullptr && p1 > 2) {
      if (window_inner_threads > 1 && expected_left_entries >= kSternInnerParallelMinSubsets) {
        bucket.prepare_prefilled(effective_window_len, expected_left_entries);
        parallel_chunks(worker_pool, expected_left_entries, window_inner_threads, [&](std::size_t begin, std::size_t end, int) {
          for (std::size_t i = begin; i < end; ++i) {
            bucket.refs[i] = left_plan->refs[i];
            bucket.values[i] = subset_window_xor(row_window_value, left_plan->index_slab, left_plan->refs[i]);
          }
        });
        bucket.rebuild_links_from_prefilled();
      } else {
        for (const SternLeftSubsetRef &ref : left_plan->refs) {
          bucket.add(subset_window_xor(row_window_value, left_plan->index_slab, ref), ref);
        }
      }
    } else if (p1 == 1) {
      for (std::size_t a = 0; a < k1; ++a) {
        SternLeftSubsetRef ref;
        ref.index_offset = a;
        ref.index_count = 1U;
        ref.has_row_slab = false;
        bucket.add(row_window_value[a], ref);
      }
    } else if (p1 == 2) {
      if (window_inner_threads > 1 && expected_left_entries >= kSternInnerParallelMinSubsets) {
        bucket.prepare_prefilled(effective_window_len, expected_left_entries);
        left_index_slab.resize(expected_left_entries * 2U);
        if (cache_left_rows) {
          left_row_slab.resize(expected_left_entries * words, 0ULL);
        }
        parallel_pair_first_indices(worker_pool, k1, window_inner_threads, [&](std::size_t a_begin, std::size_t a_end, int) {
          for (std::size_t a = a_begin; a < a_end; ++a) {
            const std::size_t base = pair_offset_for_first_index(k1, a);
            for (std::size_t b = a + 1U; b < k1; ++b) {
              const std::size_t index = base + (b - a - 1U);
              SternLeftSubsetRef ref;
              ref.index_offset = index * 2U;
              ref.index_count = 2U;
              if (cache_left_rows) {
                ref.has_row_slab = true;
                ref.row_slab_offset = index * words;
                low_weight::xor_words_into(
                    left_row_slab.data() + ref.row_slab_offset,
                    rref_row(a),
                    rref_row(b),
                    words);
              }
              left_index_slab[ref.index_offset] = static_cast<std::uint32_t>(a);
              left_index_slab[ref.index_offset + 1U] = static_cast<std::uint32_t>(b);
              bucket.values[index] = row_window_value[a] ^ row_window_value[b];
              bucket.refs[index] = ref;
            }
          }
        });
        bucket.rebuild_links_from_prefilled();
      } else {
        left_index_slab.resize(expected_left_entries * 2U);
        if (cache_left_rows) {
          left_row_slab.resize(expected_left_entries * words);
        }
        std::size_t index = 0U;
        for (std::size_t a = 0; a < k1; ++a) {
          const std::uint64_t va = row_window_value[a];
          for (std::size_t b = a + 1U; b < k1; ++b) {
            SternLeftSubsetRef ref;
            ref.index_offset = index * 2U;
            ref.index_count = 2U;
            if (cache_left_rows) {
              ref.has_row_slab = true;
              ref.row_slab_offset = index * words;
              low_weight::xor_words_into(
                  left_row_slab.data() + ref.row_slab_offset,
                  rref_row(a),
                  rref_row(b),
                  words);
            }
            left_index_slab[ref.index_offset] = static_cast<std::uint32_t>(a);
            left_index_slab[ref.index_offset + 1U] = static_cast<std::uint32_t>(b);
            bucket.add(va ^ row_window_value[b], ref);
            ++index;
          }
        }
      }
    } else if (p1 == 0) {
      // empty subset (zero vector contribution)
      SternLeftSubsetRef ref;
      ref.index_offset = 0U;
      ref.index_count = 0U;
      ref.has_row_slab = false;
      bucket.add(0ULL, ref);
    } else {
      std::vector<std::size_t> idx(p1);
      std::iota(idx.begin(), idx.end(), 0U);
      std::uint64_t left_timeout_poll = 0;
      while (true) {
        // Granular timeout: the C(k1, p1) enumeration is combinatorial, so
        // poll the deadline every 256 subsets. Early-exit only; a partially
        // built bucket is discarded by the pre-match deadline check below.
        if (((++left_timeout_poll & 255U) == 0U) && low_weight_timeout_expired(cfg)) {
          break;
        }
        push_left_subset(idx);
        if (!advance_combination(idx, k1, p1)) break;
      }
    }
    // Deadline passed while building the left bucket: skip the (potentially
    // much heavier) right-side matching pass entirely. Only reachable when
    // the timeout already expired, so non-timeout runs are unaffected.
    if (low_weight_timeout_expired(cfg)) {
      break;
    }
    bucket.finalize();
    const std::vector<std::uint32_t> &active_left_index_slab =
        (left_plan != nullptr && p1 > 2) ? left_plan->index_slab : left_index_slab;

    // === Match against right halves ===
    if (scratch.right.size() <
        static_cast<std::size_t>(std::max(1, window_inner_threads))) {
      scratch.right.resize(
          static_cast<std::size_t>(std::max(1, window_inner_threads)));
    }
    auto run_right_first_index_range = [&](SearchState &sink,
                                           std::size_t first_begin,
                                           std::size_t first_end,
                                           int worker_index) {
      SternRightScratch &right_scratch =
          scratch.right[static_cast<std::size_t>(worker_index)];
      right_scratch.prepare(words, p2);
      std::vector<std::uint64_t> &local_xor1 = right_scratch.xor1;
      std::vector<std::uint64_t> &local_xor2 = right_scratch.xor2;
      std::vector<std::uint64_t> &local_combined =
          right_scratch.combined;
      local_combined.resize(store_words);
      std::vector<std::size_t> &local_subset = right_scratch.subset;
      // Granular timeout: the right-subset count grows combinatorially with
      // p2, so a single trial's matching pass is otherwise unbounded. Poll
      // the wall-clock deadline every 256 right-subset candidates; the check
      // only early-exits (never reorders work), so results are bit-identical
      // for runs that do not hit the timeout. The counter is local to each
      // invocation, so parallel right-range workers poll independently.
      std::uint64_t right_timeout_poll = 0;
      std::uint64_t match_timeout_poll = 0;
      bool match_deadline_hit = false;
      const auto right_timeout_hit =
          [&right_timeout_poll, &match_deadline_hit, &cfg, &sink]() -> bool {
        return match_deadline_hit || sink.memory_capacity_reached ||
               (((++right_timeout_poll & 255U) == 0U) &&
                low_weight_timeout_expired(cfg));
      };

      // One collision: the candidate is left ^ right. Its capped search
      // weight is computed without writing it, and the row is materialized
      // only when it is under the cap. A capped-out candidate still reaches add_candidate with its
      // capped weight so every counter matches the materialized path; that
      // weight exceeds the retention/ceiling cap, so the row is never read.
      const low_weight::MetricLayout metric_layout(words, basis_rref.cols, cfg.tb, cfg.tb == 3);
      int cached_target_cap = active_retention_cap(sink, floor_weight, ceiling_weight);
      int cached_reject_cap =
          cached_target_cap == std::numeric_limits<int>::max() ? cached_target_cap : cached_target_cap + 1;
      auto record_collision = [&](const std::uint64_t *left_row,
                                  const std::uint64_t *right_row,
                                  int subset_size) {
        if (cfg.tb <= 1 && subset_size > cached_target_cap) {
          return;
        }
        const int retained_weight =
            (cfg.tb <= 1 && subset_size >= cached_reject_cap)
                ? cached_reject_cap
                : (paired != nullptr
                       ? packed_popcount::pauli_xor_popcount_words_capped(
                             left_row, left_row + paired->half_words,
                             right_row, right_row + paired->half_words,
                             paired->half_words, cached_reject_cap)
                       : low_weight::metric_weight_xor_capped(
                             left_row, right_row, metric_layout, cached_reject_cap));
        if (retained_weight <= 0) {
          return;
        }
        sink.candidate_generated_rows += 1U;
        if (__builtin_expect(
                retained_weight >= cached_reject_cap &&
                    sink.best_weight > 0 && cached_reject_cap > sink.best_weight,
                1)) {
          record_capped_rejections_fast(sink, retained_weight, floor_weight, ceiling_weight, 1U);
          return;
        }
        const bool skip_materialize =
            retained_weight >= cached_reject_cap ||
            (floor_weight > 0 && retained_weight < floor_weight) ||
            (ceiling_weight > 0 && retained_weight > ceiling_weight) ||
            sink.row_store.rejects_without_allocation(retained_weight);
        if (!skip_materialize) {
          if (paired != nullptr) {
            paired->expand_xor(left_row, right_row, local_combined.data());
          } else {
            low_weight::xor_words_into(local_combined.data(), left_row, right_row, words);
          }
        }
        add_candidate(
            sink, skip_materialize ? nullptr : local_combined.data(),
            store_words, retained_weight, floor_weight, ceiling_weight, sink.evaluations + 1U, cached_reject_cap);
        cached_target_cap = active_retention_cap(sink, floor_weight, ceiling_weight);
        cached_reject_cap =
            cached_target_cap == std::numeric_limits<int>::max() ? cached_target_cap : cached_target_cap + 1;
      };

      auto resolve_left_row = [&](const SternLeftSubsetRef &left_ref) -> const std::uint64_t * {
        if (left_ref.has_row_slab) {
          return left_row_slab.data() + left_ref.row_slab_offset;
        }
        if (p1 == 1 && left_ref.index_count == 1U) {
          return rref_row(left_ref.index_offset);
        }
        materialize_subset_xor(basis_rref, row_order, active_left_index_slab, left_ref, local_xor1);
        return local_xor1.data();
      };

      auto check_subset_row = [&](std::uint64_t v2,
                                  const std::uint64_t *right_row,
                                  int subset_size) {
        const std::uint64_t matches = bucket.for_each(v2, [&](const SternLeftSubsetRef &left_ref) {
          if (match_deadline_hit) {
            return;
          }
          if (((++match_timeout_poll & 8191U) == 0U) &&
              low_weight_timeout_expired(cfg)) {
            match_deadline_hit = true;
            return;
          }
          record_collision(resolve_left_row(left_ref), right_row, subset_size);
        });
        sink.stern_window_matches += matches;
      };

      auto check_subset_generic = [&](std::uint64_t v2,
                                      int subset_size,
                                      auto &&materialize_right) {
        // The subset-size pre-check above bounds a tb <= 1 subset size by the
        // weight ceiling (best_weight never exceeds it), so every match here
        // counts as a window match.
        bool right_materialized = false;
        const std::uint64_t matches = bucket.for_each(v2, [&](const SternLeftSubsetRef &left_ref) {
          if (match_deadline_hit) {
            return;
          }
          if (((++match_timeout_poll & 8191U) == 0U) &&
              low_weight_timeout_expired(cfg)) {
            match_deadline_hit = true;
            return;
          }
          if (!right_materialized) {
            materialize_right(local_xor2);
            right_materialized = true;
          }
          record_collision(resolve_left_row(left_ref), local_xor2.data(), subset_size);
        });
        sink.stern_window_matches += matches;
      };

      auto check_subset = [&](std::uint64_t v2,
                              const std::vector<std::size_t> &right_rows_for_match,
                              int subset_size) {
        check_subset_generic(v2, subset_size, [&](std::vector<std::uint64_t> &out) {
          materialize_subset_xor(basis_rref, row_order, right_rows_for_match, out);
        });
      };

      auto check_subset_ref = [&](std::uint64_t v2,
                                  const std::vector<std::uint32_t> &right_index_slab,
                                  const SternLeftSubsetRef &right_ref,
                                  int subset_size) {
        check_subset_generic(v2, subset_size, [&](std::vector<std::uint64_t> &out) {
          materialize_subset_xor(basis_rref, row_order, right_index_slab, right_ref, out);
        });
      };

      if (right_plan != nullptr && p2 > 2) {
        const int subset_size = p1 + p2;
        for (std::size_t ref_index = first_begin; ref_index < first_end; ++ref_index) {
          if (right_timeout_hit()) {
            return;
          }
          const SternLeftSubsetRef &right_ref = right_plan->refs[ref_index];
          sink.stern_pair_candidates += 1U;
          const std::uint64_t v2 = subset_window_xor(row_window_value, right_plan->index_slab, right_ref);
          check_subset_ref(v2, right_plan->index_slab, right_ref, subset_size);
        }
      } else if (p2 == 1) {
        const int subset_size = p1 + p2;
        for (std::size_t a_offset = first_begin; a_offset < first_end; ++a_offset) {
          if (right_timeout_hit()) {
            return;
          }
          const std::size_t a = k1 + a_offset;
          sink.stern_pair_candidates += 1U;
          check_subset_row(row_window_value[a], rref_row(a), subset_size);
        }
      } else if (p2 == 2) {
        const int subset_size = p1 + p2;
        for (std::size_t a_offset = first_begin; a_offset < first_end; ++a_offset) {
          const std::size_t a = k1 + a_offset;
          const std::uint64_t va = row_window_value[a];
          for (std::size_t b = a + 1U; b < k; ++b) {
            if (right_timeout_hit()) {
              return;
            }
            sink.stern_pair_candidates += 1U;
            check_subset_generic(va ^ row_window_value[b], subset_size, [&](std::vector<std::uint64_t> &out) {
              low_weight::xor_words_into(out.data(), rref_row(a), rref_row(b), words);
            });
          }
        }
      } else if (p2 == 0 && first_begin == 0U) {
        local_subset.clear();
        check_subset(0ULL, local_subset, p1);
      } else if (p2 > 2 && first_begin == 0U) {
        local_subset.resize(static_cast<std::size_t>(p2));
        for (int j = 0; j < p2; ++j) {
          local_subset[static_cast<std::size_t>(j)] =
              k1 + static_cast<std::size_t>(j);
        }
        while (true) {
          if (right_timeout_hit()) {
            return;
          }
          std::uint64_t v2 = 0ULL;
          for (std::size_t r : local_subset) {
            v2 ^= row_window_value[r];
          }
          sink.stern_pair_candidates += 1U;
          check_subset(v2, local_subset, p1 + p2);
          if (!advance_combination(local_subset, k, p2)) break;
        }
      }
      return;
    };

    // Split `count` first indices across the inner workers when the half has
    // at least `parallel_entries` subsets; each worker's state is merged back
    // in worker order.
    const auto dispatch_right_half = [&](std::size_t count, std::size_t parallel_entries, bool triangular = false) {
      if (window_inner_threads > 1 && parallel_entries >= kSternInnerParallelMinSubsets) {
        SternSharedStore local_shared;
        SternSharedStore *target_shared = state.shared_store;
        if (target_shared == nullptr && cfg.planned_worker_row_capacity > 0U) {
          local_shared.state = &state;
          local_shared.flush_rows =
              cfg.planned_worker_row_capacity > 1U ? cfg.planned_worker_row_capacity - 1U : 1U;
          local_shared.cfg = &cfg;
          local_shared.cols = store_cols;
          target_shared = &local_shared;
        }
        std::vector<SearchState> locals(static_cast<std::size_t>(window_inner_threads));
        for (SearchState &local : locals) {
          local.is_inner_shard = true;
          local.defer_memory_stop = state.defer_memory_stop;
          configure_row_store(local, cfg, store_cols, false, true);
          local.row_store.rank_frontier_weight = state.row_store.rank_frontier_weight;
          local.row_store.memory_guard_reject_weight = state.row_store.memory_guard_reject_weight;
          local.row_store.row_cap_drop_weight = state.row_store.row_cap_drop_weight;
          local.shared_store = target_shared;
        }
        if (triangular) {
          parallel_pair_first_indices(worker_pool, count, window_inner_threads,
                                      [&](std::size_t begin, std::size_t end, int worker) {
                                        run_right_first_index_range(locals[static_cast<std::size_t>(worker)], begin, end,
                                                                    worker);
                                      });
        } else {
          parallel_chunks(worker_pool, count, window_inner_threads, [&](std::size_t begin, std::size_t end, int worker) {
            run_right_first_index_range(locals[static_cast<std::size_t>(worker)], begin, end, worker);
          });
        }
        for (SearchState &local : locals) {
          local.shared_store = nullptr;
          merge_state(state, std::move(local));
        }
        if (local_shared.memory_stop.load(std::memory_order_relaxed) && !state.defer_memory_stop) {
          note_memory_stop(state);
        }
      } else {
        run_right_first_index_range(state, 0U, count, 0);
      }
    };

    // The subset-family guard above admits only p2 <= right_rows, so every
    // branch below has a right half to enumerate.
    if (right_plan != nullptr && p2 > 2 && !right_plan->refs.empty()) {
      dispatch_right_half(right_plan->refs.size(), right_plan->refs.size(), false);
    } else if (p2 == 1 || p2 == 2) {
      dispatch_right_half(right_rows, right_entry_count, p2 == 2);
    } else {
      run_right_first_index_range(state, 0U, 1U, 0);
    }
    // Both subset tables were enumerated against each other, so this window
    // carried the birthday phase. Recorded on `state` rather than on the inner
    // `locals`, which the parallel branches merge back.
    state.stern_birthday_executed = true;
  }
}

// Reusable per-worker buffers lifted across rounds in run_indexed_rounds so
// repeated small rounds (e.g. stab_trials=40 across 20 threads) do not
// allocate and free RREF/bucket scratch on every round.
struct SternSeedWorkspace {
  Matrix rref_scratch;
  std::vector<std::uint64_t> pair_mask_x;
  std::vector<std::uint64_t> pair_mask_z;
  std::vector<int> pair_order;
  std::vector<int> pivot_scratch;
  SternEvaluationScratch evaluation_scratch;
  low_weight::RigorousScratch rigorous_scratch;
  std::vector<int> regroup_out;
  std::vector<int> regroup_counts;
  std::vector<int> regroup_offsets;
  std::vector<int> trial_perm;
};

// Scratch buffers (rref_scratch, pivot_scratch) are reused across every
// evaluation by the caller (run_one_seed) to avoid the per-evaluation Matrix
// allocation that a return-by-value RREF would pay. Returns false when the
// low-weight deadline passed during the elimination, before any match.
static bool score_permutation_stern(const Matrix &basis,
                                   const SternConfig &cfg,
                                   const std::vector<int> &perm,
                                   low_weight::WorkerPool *worker_pool,
                                   low_weight::Rng &rng,
                                   SearchState &state,
                                   SternSeedWorkspace &ws,
                                   bool pair_mode) {
  if (pair_mode && cfg.pair_basis != nullptr && perm.size() == basis.cols && (perm.size() % 3U) == 0U) {
    const Matrix &pbasis = *cfg.pair_basis;
    const std::size_t pair_qubits = basis.cols / 3U;
    const std::size_t half = pbasis.words / 2U;
    const std::size_t pair_half_bits = 64U * half;
    const int qubits = static_cast<int>(pair_qubits);
    const int two_qubits = 2 * qubits;
    bool grouped = true;
    for (std::size_t k = 0U; k < perm.size(); k += 3U) {
      const int q0 = perm[k] % qubits;
      if ((perm[k + 1U] % qubits) != q0 || (perm[k + 2U] % qubits) != q0) {
        grouped = false;
        break;
      }
    }
    if (grouped) {
      ws.pair_mask_x.assign(half, 0ULL);
      ws.pair_mask_z.assign(half, 0ULL);
      ws.pair_order.clear();
      ws.pair_order.reserve(2U * pair_qubits);
      for (std::size_t k = 0U; k < perm.size(); k += 3U) {
        const int p0 = perm[k];
        const int first = p0 >= two_qubits ? 2 : (p0 >= qubits ? 1 : 0);
        const int qubit = p0 - first * qubits;
        const int p1 = perm[k + 1U];
        const int second = p1 >= two_qubits ? 2 : (p1 >= qubits ? 1 : 0);
        const int dropped = 3 - first - second;
        if (dropped == 0) {
          low_weight::set_bit(ws.pair_mask_x.data(), static_cast<std::size_t>(qubit));
        } else if (dropped == 1) {
          low_weight::set_bit(ws.pair_mask_z.data(), static_cast<std::size_t>(qubit));
        }
        for (const int kind : {first, second}) {
          const bool z_slot = kind == 1 || (kind == 2 && dropped == 1);
          ws.pair_order.push_back(qubit + (z_slot ? static_cast<int>(pair_half_bits) : 0));
        }
      }
      Matrix &pair_rows = ws.rref_scratch;
      pair_rows.rows = pbasis.rows;
      pair_rows.cols = pbasis.cols;
      pair_rows.words = pbasis.words;
      pair_rows.data.resize(Matrix::checked_element_count(pair_rows.rows, pair_rows.words));
      for (std::size_t i = 0U; i < pbasis.rows; ++i) {
        const std::uint64_t *src_x = pbasis.row(i);
        const std::uint64_t *src_z = src_x + half;
        std::uint64_t *x = pair_rows.row(i);
        std::uint64_t *z = x + half;
        for (std::size_t w = 0U; w < half; ++w) {
          const std::uint64_t x0 = src_x[w];
          const std::uint64_t z1 = src_z[w] ^ (x0 & ws.pair_mask_z[w]);
          z[w] = z1;
          x[w] = x0 ^ (z1 & ws.pair_mask_x[w]);
        }
      }
      ws.pivot_scratch.clear();
      ws.pivot_scratch.reserve(pair_rows.rows);
      bool stopped = false;
      gf2_rref::PolledStop stop([&]() {
        stopped = stopped || low_weight_timeout_expired(cfg);
        return stopped;
      });
      gf2_rref::eliminate(
          gf2_rref::SlabRows{pair_rows.data.data(), pair_rows.words},
          pair_rows.rows, pair_rows.words, pair_rows.cols,
          gf2_rref::PermutedOrder<std::vector<int>>{ws.pair_order}, 0U,
          [&](long long column) { ws.pivot_scratch.push_back(static_cast<int>(column)); }, stop);
      if (stopped) {
        return false;
      }
      const SternPairedContext paired_ctx{
          pair_qubits, half, basis.cols, basis.words,
          ws.pair_mask_x.data(), ws.pair_mask_z.data()};
      run_stern_for_permutation(pair_rows,
                                ws.pair_order,
                                ws.pivot_scratch,
                                cfg,
                                worker_pool,
                                configured_stern_inner_thread_count(cfg),
                                rng,
                                state,
                                ws.evaluation_scratch,
                                nullptr,
                                false,
                                &paired_ctx);
      return true;
    }
  }
  if (!low_weight::rref_with_columns_into(basis, perm, ws.pivot_scratch, ws.rref_scratch,
                                         [&cfg]() { return low_weight_timeout_expired(cfg); })) {
    return false;
  }
  run_stern_for_permutation(ws.rref_scratch,
                            perm,
                            ws.pivot_scratch,
                            cfg,
                            worker_pool,
                            configured_stern_inner_thread_count(cfg),
                            rng,
                            state,
                            ws.evaluation_scratch);
  return true;
}

static void configure_row_store(SearchState &state,
                                const SternConfig &cfg,
                                std::size_t cols,
                                bool merged_store,
                                bool inner_shard) {
  state.timeline_collection_enabled = cfg.planned_timeline_enabled;
  if (state.occurrence_weight_counts.size() < cols + 1U) {
    state.occurrence_weight_counts.resize(cols + 1U, 0U);
  }
  // Retention and stopping are independent: a deadline-only class-zero run
  // still requests the lightest whole-class prefix spanning the input.
  const bool rank_support_mode =
      cfg.low_weight_class_count == 0;
  const std::size_t hard_row_limit = merged_store
      ? cfg.planned_merged_row_capacity
      : (inner_shard ? cfg.planned_worker_row_capacity
                     : cfg.planned_active_seed_row_capacity);
  // A shard's own rank frontier is an upper bound on the code-level one (the
  // merged rows are a superset), so shards prune heavier classes too. Only
  // the merged store evicts through the memory guard, which the plan fixed
  // independently of the worker count; a shard's eviction would depend on
  // the thread schedule, so shards flush or merge instead.
  const std::size_t guard_rows = merged_store ? cfg.planned_merged_guard_rows : 0U;
  state.row_store.configure(cfg.low_weight_class_count,
                            native_stream_retention_enabled(cfg),
                            cfg.max_vectors,
                            guard_rows,
                            cols,
                            cfg.input_rank,
                            rank_support_mode);
  state.row_store.hard_row_limit = hard_row_limit;
  // A merged store keeps its rows by hash where the workers hand them over in the order they run: the indexed
  // rounds, the rigorous sampler and a single stream's inner shards. The epoch lane's streams and the CC walks
  // merge in stream order, and a shard, walk or stream store fills in its own fixed order, so those refuse the rows
  // past their capacity as before, which keeps more of them.
  const bool ordered_merge =
      stream_rounds_configured(cfg) ||
      (cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud && !cfg.rigorous());
  state.row_store.capacity_by_hash = merged_store && !ordered_merge;
  state.row_store.min_row_hits = cfg.saturation_target > 0.0 ? cfg.saturation_min_hits : 0;
  // A CC walk's successive information sets share all but one column and re-find the same rows, so a row counts
  // one hit per walk re-initialization (or independent confirmation evaluation).
  state.row_store.windowed_hits =
      cfg.windowed_hits && cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud;
  if (cfg.planned_progress_enabled && !state.progress_reporter) {
    state.progress_reporter =
        std::make_unique<low_weight::ProgressReporter>(true, "lw stern");
  }
}





// Whether the opt-in walk is the configured permutation source. The two
// resolved CC1 controls are reported as zero when it is not, so a lane that
// never walks cannot publish a confirmation budget it would not have spent.
static bool cc_walk_configured(const SternConfig &cfg, std::size_t rows) {
  return cfg.resolved_ge_update_mode ==
             low_weight::GeUpdateMode::CanteautChabaud &&
         rows > 0U;
}

// Independent no-growth batches the walk's confirmation phase must observe.
// An unset control inherits cfg.stab_target exactly; a positive request is clamped to that inheritance
// because the shared stability monitor still stops at cfg.stab_target, and a
// control that cannot be honored must not be reported as applied.
static int resolved_cc_confirmation_target(const SternConfig &cfg) {
  return cfg.cc_confirmation_batches > 0
             ? std::min(cfg.cc_confirmation_batches, cfg.stab_target)
             : cfg.stab_target;
}

// Column swaps between full random re-eliminations of the walk.
static std::uint64_t resolved_cc_restart_interval(const SternConfig &cfg,
                                                  std::size_t rows) {
  if (cfg.cc_restart_interval > 0) {
    return static_cast<std::uint64_t>(cfg.cc_restart_interval);
  }
  return std::max<std::uint64_t>(64U, 2U * static_cast<std::uint64_t>(rows));
}

static void flush_to_shared_store(SearchState &state,
                                  const SternConfig &cfg,
                                  std::size_t cols) {
  SternSharedStore *shared = state.shared_store;
  if (shared == nullptr) {
    return;
  }
  const std::size_t worker_flush =
      (state.is_inner_shard && cfg.planned_worker_row_capacity > 0U)
          ? (cfg.planned_worker_row_capacity > 1U ? cfg.planned_worker_row_capacity - 1U : 1U)
          : shared->flush_rows;
  if (state.row_store.size() < std::min(shared->flush_rows, worker_flush)) {
    return;
  }
  int frontier_weight = 0;
  int reject_weight = 0;
  int cap_drop_weight = 0;
  bool memory_stop = false;
  {
    std::lock_guard<std::mutex> lock(shared->mutex);
    const std::uint64_t generation = shared->state->row_store.prune_generation;
    const std::size_t refused = shared->state->row_store.capacity_rejected_rows;
    low_weight::BoundedSearchTimeline *inner_tl =
        state.is_inner_shard
            ? (shared->state->discovery_timeline != nullptr
                   ? shared->state->discovery_timeline
                   : (shared->state->active_search_timeline.started()
                          ? &shared->state->active_search_timeline
                          : nullptr))
            : nullptr;
    // absorb() admits every row through the merged store's guard and hard
    // capacity, so a merge never allocates past the planned capacity.
    if (inner_tl != nullptr) {
      const std::uint64_t stamp =
          shared->state->discovery_evaluations + shared->state->evaluations + 1U;
      inner_tl->mark_recall_ineligible();
      shared->state->row_store.absorb(
          std::move(state.row_store),
          [&](const std::uint64_t *row, std::size_t words, int weight) {
            if (shared->state->discovery_store == nullptr ||
                shared->state->discovery_store->would_store(row, words, weight)) {
              inner_tl->retained_insert_deferred(row, words, weight, stamp);
            }
          },
          false);
      rebuild_timeline_store_rank(*inner_tl, shared->state->row_store);
      inner_tl->retained_store_changed(stamp);
    } else {
      shared->state->row_store.absorb(std::move(state.row_store), false);
      if (state.discovery_timeline != nullptr && (shared->state->row_store.prune_generation != generation ||
                                                  shared->state->row_store.capacity_rejected_rows != refused)) {
        rebuild_timeline_store_rank(*state.discovery_timeline, shared->state->row_store);
      }
      if (state.discovery_timeline != nullptr && shared->state->row_store.capacity_rejected_rows != refused) {
        // The full store refused or dropped rows the timeline recorded: its class counts no longer describe the store.
        state.discovery_timeline->mark_recall_ineligible();
      }
    }
    frontier_weight = shared->state->row_store.rank_frontier_weight;
    reject_weight = shared->state->row_store.memory_guard_reject_weight;
    cap_drop_weight = shared->state->row_store.row_cap_drop_weight;
    memory_stop = shared->state->row_store.capacity_reached;
  }
  if (memory_stop) {
    shared->memory_stop.store(true, std::memory_order_relaxed);
    if (!state.defer_memory_stop) {
      note_memory_stop(state);
    }
  }
  state.row_store = low_weight::ClassRetainingRowDeduper{};
  configure_row_store(state, cfg, cols, false, state.is_inner_shard);
  // Rows the shared store would reject are not worth keeping in the shard:
  // its proved frontier and its guard ceiling only ever move down.
  state.row_store.rank_frontier_weight = frontier_weight;
  state.row_store.memory_guard_reject_weight = reject_weight;
  state.row_store.row_cap_drop_weight = cap_drop_weight;
}

// Stops the search once the class at unique_target_weight holds unique_target
// distinct rows of `state`'s store.
static bool check_unique_target(SearchState &state, const SternConfig &cfg) {
  if (cfg.unique_target <= 0 || state.stopped_by_stability ||
      state.row_store.class_size(cfg.unique_target_weight) < static_cast<std::size_t>(cfg.unique_target)) {
    return false;
  }
  state.stopped_by_stability = true;
  state.stop_reason = "unique-target";
  state.unique_target_reached_sec =
      std::chrono::duration<double>(autkit_clock::Clock::now() - cfg.search_start).count();
  state.unique_target_reached_evaluations = state.evaluations;
  return true;
}

// Also drives the opt-in progress bar (--progress). The cheap readiness probe
// runs per evaluation; class-count collection and output run only at the
// throttled redraw cadence.
static void maybe_update_stability_state(SearchState &state, const SternConfig &cfg, std::size_t cols) {
  if (state.shared_store != nullptr && !state.defer_memory_stop &&
      state.shared_store->memory_stop.load(std::memory_order_relaxed)) {
    note_memory_stop(state);
  }
  if (state.progress_reporter && state.progress_reporter->ready()) {
    int min_w = 0;
    long long hits = 0;
    if (!state.row_store.classes.empty()) {
      min_w = state.row_store.classes.begin()->first;
      hits = static_cast<long long>(state.row_store.classes.begin()->second.size());
    }
    state.progress_reporter->update(
        static_cast<long long>(state.evaluations),
        static_cast<long long>(cfg.iter_count), min_w, hits,
        static_cast<long long>(state.stable_batches),
        static_cast<long long>(cfg.stab_target));
  }
  if (state.discovery_timeline != nullptr) {
    state.discovery_timeline->evaluation(state.discovery_evaluations + state.evaluations);
  }
  if (state.timeline_collection_enabled) {
    state.active_search_timeline.evaluation(state.evaluations);
  }
  // A stability-round stream holds one round's rows; the merged store is
  // checked after each round instead.
  if (state.stability_monitor && check_unique_target(state, cfg)) {
    return;
  }
  if (!stability_monitor_enabled(cfg) || !state.stability_monitor || state.stopped_by_stability) {
    return;
  }
  const std::uint64_t batch = static_cast<std::uint64_t>(std::max(1, cfg.stab_trials));
  if (state.evaluations >= state.last_stability_eval + batch) {
    update_stability_state(state, cfg, cols);
  }
}

// Persistent per-stream state when run_stream_rounds executes streams inline on a single worker, avoiding OS thread
// creation and barrier contention while remaining bit-for-bit identical to the multi-worker SternRounds schedule.
struct SternStreamSession {
  low_weight::Rng rng{0U};
  low_weight::CcWalk walk;
  std::uint64_t rigorous_restarts = 0U;
  bool initialized_rng = false;
  bool seeded = false;
  bool cc_confirmation_pass = false;
  bool paused_at_round = false;
  bool finished = false;
};

static void run_one_seed_with_workspace(const Matrix &basis,
                                        const Matrix &seed_rows,
                                        const SternConfig &cfg,
                                        std::uint64_t seed,
                                        SearchState &state,
                                        SternSeedWorkspace *workspace,
                                        bool manage_subset_cache,
                                        SternStreamSession *session = nullptr) {
  // When running standalone, the thread-local cache is bounded to this seed
  // and released promptly on every return/exception; run_indexed_rounds keeps
  // the cache across its rounds and clears every worker thread once on exit.
  SternSubsetPlanCacheScope subset_plan_cache_scope(manage_subset_cache);
  if (session != nullptr) {
    session->paused_at_round = false;
  }
  const bool should_seed = session == nullptr ? state.add_seed_rows : (state.add_seed_rows && !session->seeded);
  if (cfg.include_basis_rows && should_seed) {
    state.seed_rows_offered += static_cast<std::uint64_t>(seed_rows.rows);
    // Under the saturation stop every retained row must gather saturation_min_hits empirical hits,
    // so only rows a trial can produce are seeded (unproducible rows would stay at 0 hits and lack orbit-mates).
    low_weight::SeedProducibility producible(
        basis, seed_rows.rows, cfg.saturation_target > 0.0, cfg.tb);
    for (std::size_t i = 0; i < seed_rows.rows; ++i) {
      if (!producible(seed_rows.row(i))) {
        continue;
      }
      const int weight = low_weight::metric_weight(
          seed_rows.row(i), seed_rows.words, seed_rows.cols, cfg.tb, cfg.tb == 3);
      add_candidate(
          state, seed_rows.row(i), seed_rows.words, weight,
          cfg.weight_floor, cfg.weight_ceiling, state.evaluations, 0);
    }
  }
  if (session != nullptr) {
    session->seeded = true;
  }
  if (basis.rows == 0U || basis.cols == 0U) {
    if (session != nullptr) {
      session->finished = true;
    }
    return;
  }
  const std::uint64_t budget = cfg.seed_evaluations(seed - cfg.seed);
  // Per-seed (or per-worker across indexed rounds) scratch buffers reused
  // across every evaluation: rref_with_columns_into writes elimination output
  // in place into rref_scratch and pivot_scratch instead of allocating a fresh
  // Matrix per trial.
  SternSeedWorkspace owned_workspace;
  SternSeedWorkspace &ws = workspace != nullptr ? *workspace : owned_workspace;
  SternEvaluationScratch &evaluation_scratch = ws.evaluation_scratch;
  const bool rigorous = cfg.rigorous() && cfg.rigorous_tracker != nullptr;
  const bool pair_mode = !rigorous && cfg.pair_basis != nullptr;
  low_weight::RigorousScratch &rigorous_scratch = ws.rigorous_scratch;
  low_weight::RigorousTrialResult rigorous_result;
  const low_weight::MetricLayout rigorous_layout(basis.words, basis.cols, cfg.tb, cfg.rigorous_plan.tripled);
  low_weight::Rng rigorous_rng(0U);
  // A CC walk's restarts are trials r * walks + walk of the credited sequence, so each walk's restarts, and the
  // rows it finds, do not depend on how the walks are scheduled.
  std::uint64_t owned_rigorous_restarts = 0U;
  std::uint64_t &rigorous_restarts = session != nullptr ? session->rigorous_restarts : owned_rigorous_restarts;
  const std::uint64_t rigorous_walk = seed - cfg.seed;
  const std::uint64_t rigorous_walks = static_cast<std::uint64_t>(std::max(1, cfg.seed_count));
  // One rigorous trial, index `index` of the credited sequence, seeded by (seed, index) alone: its rows reach the
  // store, and the tracker credits it once it completes.
  // The weight cap: the tracker's frontier, which the indexed lane moves only between rounds; a CC walk uses its own
  // store's frontier instead, so its trials do not depend on what the other walks found. Either is at least the
  // tracker's frontier when the bound reads the counts, so the counts are exact for every weight the bound sums.
  const auto run_rigorous_trial = [&](std::uint64_t index) -> bool {
    int cap = cfg.rigorous_tracker->frontier();
    int own_before = 0;
    if (cc_walk_configured(cfg, basis.rows)) {
      own_before = state.row_store.rank_support_frontier(cfg.input_rank);
      cap = own_before > 0 ? own_before : cfg.rigorous_plan.tally_weight;
    }
    const std::size_t rows_before = state.row_store.size();
    const std::uint64_t prune_before = state.row_store.prune_generation;
    rigorous_rng.seed(splitmix64(cfg.seed ^ (0xD1B54A32D192ED03ULL * (index + 1U))));
    const bool done = low_weight::rigorous_trial(
        basis, cfg.rigorous_plan, rigorous_layout, rigorous_rng, rigorous_scratch, rigorous_result,
        cap,
        [&](const std::uint64_t *row, int weight) {
          state.candidate_generated_rows += 1U;
          add_candidate(state, row, basis.words, weight, cfg.weight_floor, cfg.weight_ceiling, state.evaluations,
                        cfg.rigorous_plan.tally_weight + 1);
        },
        [&cfg]() { return low_weight_timeout_expired(cfg); });
    if (done) {
      if (cc_walk_configured(cfg, basis.rows)) {
        const bool store_changed =
            state.row_store.size() != rows_before || state.row_store.prune_generation != prune_before;
        const int own_after = store_changed ? state.row_store.rank_support_frontier(cfg.input_rank) : own_before;
        if (own_after > 0) {
          // Update the shared tracker frontier only once the trial completes, right before complete().
          cfg.rigorous_tracker->note_frontier(own_after);
        }
      }
      cfg.rigorous_tracker->complete(index, rigorous_result);
    }
    return done;
  };
  std::vector<int> &regroup_out = ws.regroup_out;
  std::vector<int> &regroup_counts = ws.regroup_counts;
  std::vector<int> &regroup_offsets = ws.regroup_offsets;
  auto fill_random_factor = [&](std::vector<int> &perm,
                                low_weight::Rng &rng) {
    perm.resize(basis.cols);
    std::iota(perm.begin(), perm.end(), 0);
    low_weight::shuffle(perm.begin(), perm.end(), rng);
    low_weight::regroup_permutation_by_tb_inplace_scratch(
        perm, cfg.tb, regroup_out, regroup_counts, regroup_offsets);
  };

  {
    // Pure random-trial Stern search (textbook ISD): every trial is an
    // independent uniform column permutation at tb=1, or a uniform
    // coordinate-grouped schedule with randomized local-axis order at tb>1,
    // scored by the windowed birthday match. The iter_count budget is spent
    // directly on these schedules. That independence holds on every default path: the
    // walk below is opt-in only.
    //
    // With --cc-walk (geUpdate="cc1") the search uses the
    // Canteaut–Chabaud walk: one column swap per trial on a persistent
    // systematic form, with a full random re-elimination every
    // cc_restart_interval swaps.
    // Opting in deliberately trades the independent-uniform premise above for
    // speed: consecutive trials share all but one column of their information
    // set. A stability stop is therefore accepted only after the configured
    // number of independent full-RREF stability batches, provided enough of
    // the configured budget remains.
    low_weight::Rng owned_rng(session != nullptr ? 0U : splitmix64(seed));
    if (session != nullptr && !session->initialized_rng) {
      session->rng.seed(splitmix64(seed));
      session->initialized_rng = true;
    }
    low_weight::Rng &rng = session != nullptr ? session->rng : owned_rng;
    const int inner_thread_budget = configured_stern_inner_thread_count(cfg);
    std::unique_ptr<low_weight::WorkerPool> worker_pool;
    if (inner_thread_budget > 1) {
      worker_pool = std::make_unique<low_weight::WorkerPool>(inner_thread_budget);
    }
    const bool cc_mode =
        cfg.resolved_ge_update_mode ==
            low_weight::GeUpdateMode::CanteautChabaud &&
        basis.rows > 0U;
    bool owned_cc_confirmation_pass = false;
    bool &cc_confirmation_pass = session != nullptr ? session->cc_confirmation_pass : owned_cc_confirmation_pass;
    low_weight::CcWalk owned_walk;
    low_weight::CcWalk &walk = session != nullptr ? session->walk : owned_walk;
    const std::uint64_t cc_restart_interval =
        resolved_cc_restart_interval(cfg, basis.rows);
    const int cc_confirmation_target = resolved_cc_confirmation_target(cfg);
    std::vector<int> walk_pivots;
    std::vector<int> walk_free;
    // Scratch for the tb>1 coordinate-granular walk shuffle (hoisted out of
    // the per-evaluation loop to avoid churn).
    std::vector<int> walk_class_count;
    std::vector<int> walk_class_offset;
    std::vector<int> walk_class_order;
    std::vector<int> walk_free_grouped;
    std::vector<int> &trial_perm = ws.trial_perm;
    const std::vector<int> empty_perm;
    const std::uint64_t seed_start_evals = session != nullptr ? 0U : state.evaluations;
    std::atomic<std::uint64_t> *const evaluation_counter =
        cc_mode ? nullptr : state.evaluation_counter;
    std::uint64_t claimed_index = 0U;
    // The epoch lane (run_stream_rounds): whether this stream's round is due, and the barrier at its end; false once
    // the search stopped. The next round is at least round_length and an eighth of the stream's evaluations so far:
    // short rounds let a quick search stop soon, longer ones keep the barrier rare later, and the stop overshoots by
    // at most about an eighth. Both depend only on the stream's own evaluations.
    const auto round_due = [&]() {
      return (state.rounds != nullptr || session != nullptr) &&
             state.evaluations - seed_start_evals >= state.round_end;
    };
    const auto advance_round_end = [&]() {
      const std::uint64_t done = state.evaluations - seed_start_evals;
      state.round_end = done + std::max(state.round_length, done / kSternRoundGrowthDivisor);
    };
    const auto end_round = [&]() -> bool {
#if defined(AUTKIT_STREAM_ROUNDS_TEST_ARRIVE)
      AUTKIT_STREAM_ROUNDS_TEST_ARRIVE();
#endif
      state.round_slot_held = state.rounds->arrive();
      if (!state.round_slot_held) {
        return false;
      }
      advance_round_end();
      return true;
    };
    while ((evaluation_counter != nullptr ||
            state.evaluations - seed_start_evals < budget) &&
           !state.stopped_by_stability &&
           !low_weight_timeout_expired(cfg) && !(cc_mode && cfg.bound_stop_requested())) {
      if (round_due() &&
          (!cc_mode || cc_confirmation_pass || !walk.initialized || walk.swaps_since_init >= cc_restart_interval)) {
        // The round's end: the next evaluation opens a new window (an independent trial, or the walk's scheduled
        // re-initialization), so the merged hits stay exact.
        if (session != nullptr) {
          advance_round_end();
          session->paused_at_round = true;
          return;
        }
        if (!end_round()) {
          break;
        }
      }
      if (evaluation_counter != nullptr) {
        const std::uint64_t index =
            evaluation_counter->fetch_add(1U, std::memory_order_relaxed);
        if (index >= std::min(budget, state.evaluation_end)) {
          break;
        }
        claimed_index = index;
        rng.seed(splitmix64(
            cfg.seed ^ (0x9E3779B97F4A7C15ULL * (index + 1U))));
      }
      const bool cc_active = cc_mode && !cc_confirmation_pass;
      if (!cc_active) {
        // A full elimination is independent of every earlier one.
        state.row_store.hit_window += 1U;
      }
      // Both clock reads are gated on cc_mode: the default lane must not pay a
      // per-evaluation timestamp for telemetry it never emits.
      autkit_clock::Clock::time_point cc_phase_begin =
          cc_mode ? autkit_clock::Clock::now()
                  : autkit_clock::Clock::time_point{};
      if (cc_active) {
        bool stepped = false;
        if (walk.initialized && walk.swaps_since_init < cc_restart_interval) {
          stepped = walk.step(rng);
        }
        if (!stepped) {
          // A step that found no swap restarts the walk early: that restart opens a new window too, so a round that
          // is due ends here. A walk whose steps keep failing would otherwise never reach its scheduled restart.
          if (walk.initialized && round_due()) {
            if (session != nullptr) {
              // Mark the walk uninitialized so the next round restarts directly without repeating the failed step.
              walk.initialized = false;
              advance_round_end();
              session->paused_at_round = true;
              return;
            }
            if (!end_round()) {
              break;
            }
            // The barrier wait is not walk time.
            cc_phase_begin = autkit_clock::Clock::now();
          }
          if (rigorous) {
            // A restart is one credited rigorous trial (r-th restart of this walk: trial r * walks + walk); the walk
            // then starts from an information set grown from that trial's subset Q. Walk steps are never credited.
            // The restart's window opens before its rows are counted, so the trial and the walk's first harvest of
            // the same rows give one hit.
            state.row_store.hit_window += 1U;
            if (!run_rigorous_trial(rigorous_restarts++ * rigorous_walks + rigorous_walk)) {
              break;
            }
            trial_perm = rigorous_scratch.perm;
            if (!walk.init(basis, trial_perm,
                           cfg.rigorous_plan.sampler == low_weight::RigorousSampler::Ge ? cfg.tb : 1,
                           [&cfg]() { return low_weight_timeout_expired(cfg); })) {
              break;
            }
          } else {
            fill_random_factor(trial_perm, rng);
            // On block layouts the walk moves whole qubits, as GE+CC's does, so the qubit-grouped pivots of the
            // restart stay paired; the rigorous Stern sampler above keeps column moves.
            if (!walk.init(basis, trial_perm, cfg.tb,
                           [&cfg]() { return low_weight_timeout_expired(cfg); })) {
              break;
            }
          }
          state.cc_restarts += 1U;
          if (!rigorous) {
            state.row_store.hit_window += 1U;
          }
        }
        if (rigorous && cfg.rigorous_plan.sampler == low_weight::RigorousSampler::Ge) {
          // GE+CC: the walk's systematic rows are the step's candidates (all of them after a restart, the changed
          // ones after a swap).
          const low_weight::MetricLayout &layout = rigorous_layout;
          const auto offer_row = [&](const std::uint64_t *row) {
            state.candidate_generated_rows += 1U;
            const int weight = low_weight::metric_weight_capped(row, layout, cfg.rigorous_plan.tally_weight + 1);
            if (weight > 0 && weight <= cfg.rigorous_plan.tally_weight) {
              add_candidate(state, row, basis.words, weight, cfg.weight_floor, cfg.weight_ceiling,
                            state.evaluations, cfg.rigorous_plan.tally_weight + 1);
            }
          };
          if (stepped) {
            for (const std::uint32_t row : walk.changed_rows) {
              offer_row(walk.B.row(row));
            }
          } else {
            for (std::size_t row = 0U; row < walk.B.rows; ++row) {
              offer_row(walk.B.row(row));
            }
          }
          state.cc_walk_used = true;
        } else {
          walk_pivots.clear();
          for (int pc : walk.pivot_col) {
            if (pc >= 0) {
              walk_pivots.push_back(pc);
            }
          }
          // Free columns: non-pivot independent columns, re-shuffled per evaluation so
          // the window keeps sampling fresh column adjacencies between swaps.
          walk_free.clear();
          if (cfg.tb > 1 && (basis.cols % static_cast<std::size_t>(cfg.tb)) == 0U) {
            // Coordinate-granular grouping: keep each coordinate's surviving free
            // columns together and randomize only the order of coordinate groups.
            // On tripled layouts (tb == 3, X+Z=Y per qubit), also drop the dependent
            // 3rd column per qubit while keeping exact X/Z/Y orbit symmetry:
            //   2 pivots -> 0 free cols;
            //   1 pivot  -> pick 1 of the 2 non-pivot columns uniformly;
            //   0 pivots -> pick a uniformly random ordered pair of the 3 columns.
            const std::size_t nB = basis.cols / static_cast<std::size_t>(cfg.tb);
            walk_class_count.assign(nB, 0);
            walk_class_offset.assign(nB, 0);
            walk_class_order.clear();
            walk_free_grouped.clear();
            walk_free_grouped.reserve(stern_independent_free_cols(basis.cols, walk_pivots.size(), cfg.tb));
            if (cfg.tb == 3) {
              static constexpr int kPairs6[6][2] = {{0, 1}, {1, 0}, {0, 2}, {2, 0}, {1, 2}, {2, 1}};
              for (std::size_t q = 0; q < nB; ++q) {
                int non_piv[3];
                int cnt = 0;
                for (int a = 0; a < 3; ++a) {
                  const std::size_t col = q + static_cast<std::size_t>(a) * nB;
                  if (!walk.is_pivot[col]) {
                    non_piv[cnt++] = static_cast<int>(col);
                  }
                }
                walk_class_offset[q] = static_cast<int>(walk_free_grouped.size());
                if (cnt == 2) {
                  const int pick = static_cast<int>(rng() & 1ULL);
                  walk_free_grouped.push_back(non_piv[pick]);
                  walk_class_count[q] = 1;
                  walk_class_order.push_back(static_cast<int>(q));
                } else if (cnt == 3) {
                  const std::size_t pick = static_cast<std::size_t>(low_weight::uniform_index(rng, 0U, 5U));
                  walk_free_grouped.push_back(non_piv[kPairs6[pick][0]]);
                  walk_free_grouped.push_back(non_piv[kPairs6[pick][1]]);
                  walk_class_count[q] = 2;
                  walk_class_order.push_back(static_cast<int>(q));
                }
              }
            } else {
              for (std::size_t q = 0; q < nB; ++q) {
                walk_class_offset[q] = static_cast<int>(walk_free_grouped.size());
                int cnt = 0;
                for (int a = 0; a < cfg.tb; ++a) {
                  const std::size_t col = q + static_cast<std::size_t>(a) * nB;
                  if (!walk.is_pivot[col]) {
                    walk_free_grouped.push_back(static_cast<int>(col));
                    ++cnt;
                  }
                }
                walk_class_count[q] = cnt;
                if (cnt > 0) {
                  walk_class_order.push_back(static_cast<int>(q));
                }
              }
            }
            if (cfg.windows_per_eval == 1) {
              std::size_t prefix_columns = 0U;
              for (std::size_t i = 0U; i < walk_class_order.size() && prefix_columns < 63U; ++i) {
                std::swap(walk_class_order[i],
                          walk_class_order[low_weight::uniform_index(rng, i, walk_class_order.size() - 1U)]);
                prefix_columns += static_cast<std::size_t>(
                    walk_class_count[static_cast<std::size_t>(walk_class_order[i])]);
              }
            } else {
              low_weight::shuffle(walk_class_order.begin(), walk_class_order.end(), rng);
            }
            for (int q : walk_class_order) {
              const std::size_t qi = static_cast<std::size_t>(q);
              const int begin = walk_class_offset[qi];
              const int end = begin + walk_class_count[qi];
              for (int i = begin; i < end; ++i) {
                walk_free.push_back(walk_free_grouped[static_cast<std::size_t>(i)]);
              }
            }
          } else {
            walk_free.reserve(basis.cols > walk.B.rows ? basis.cols - walk.B.rows : 0U);
            for (std::size_t w = 0U; w < walk.free_col_bits.size(); ++w) {
              std::uint64_t mask = walk.free_col_bits[w];
              const std::size_t base_c = w << 6U;
              while (mask != 0ULL) {
                const unsigned b = static_cast<unsigned>(__builtin_ctzll(mask));
                mask &= (mask - 1ULL);
                const std::size_t c = base_c + static_cast<std::size_t>(b);
                if (c < basis.cols) {
                  walk_free.push_back(static_cast<int>(c));
                }
              }
            }
            if (cfg.windows_per_eval == 1) {
              const std::size_t prefix = std::min<std::size_t>(63U, walk_free.size());
              for (std::size_t i = 0U; i < prefix; ++i) {
                std::swap(walk_free[i], walk_free[low_weight::uniform_index(rng, i, walk_free.size() - 1U)]);
              }
            } else {
              low_weight::shuffle(walk_free.begin(), walk_free.end(), rng);
            }
          }
          run_stern_for_permutation(walk.B, empty_perm, walk_pivots, cfg,
                                    worker_pool.get(), inner_thread_budget, rng, state,
                                    evaluation_scratch, &walk_free,
                                    cfg.windows_per_eval == 1, nullptr,
                                    stepped ? &walk.changed_rows : nullptr);
          state.cc_walk_used = true;
        }
      } else if (rigorous) {
        // A CC walk's independent confirmation evaluations are credited trials of its own index sequence.
        const std::uint64_t index = evaluation_counter != nullptr
                                        ? claimed_index
                                        : (cc_mode ? rigorous_restarts++ * rigorous_walks + rigorous_walk
                                                   : cfg.rigorous_tracker->claim());
        if (!run_rigorous_trial(index)) {
          break;
        }
      } else {
        fill_random_factor(trial_perm, rng);
        if (!score_permutation_stern(basis, cfg, trial_perm,
                                     worker_pool.get(), rng, state,
                                     ws, pair_mode)) {
          break;
        }
      }
      if (cc_mode) {
        const double cc_phase_seconds =
            std::chrono::duration<double>(
                autkit_clock::Clock::now() - cc_phase_begin)
                .count();
        if (cc_active) {
          state.cc_walk_evaluations += 1U;
          state.cc_walk_seconds += cc_phase_seconds;
        } else {
          state.cc_confirmation_rrefs += 1U;
          state.cc_confirmation_seconds += cc_phase_seconds;
        }
      }
      state.evaluations += 1U;
      maybe_update_stability_state(state, cfg, basis.cols);
      if (cc_confirmation_pass && cc_confirmation_target < cfg.stab_target &&
          !state.stopped_by_stability &&
          state.last_stability_eval == state.evaluations &&
          state.stable_batches >= cc_confirmation_target) {
        // A lowered confirmation budget is applied here rather than inside the
        // shared monitor, which owns cfg.stab_target for every lane. The guard
        // is a strict inequality, so an unset control leaves this branch dead
        // and the walk's stopping decisions bit-identical.
        state.stopped_by_stability = true;
        state.stop_reason = "stability-target";
      }
      bool started_cc_confirmation = false;
      if (cc_mode && !cc_confirmation_pass &&
          state.stopped_by_stability &&
          state.stop_reason == "stability-target" &&
          state.evaluations - seed_start_evals < budget &&
          !low_weight_timeout_expired(cfg)) {
        // Correlated walk samples may appear stable prematurely. Spend the
        // next stability batch on independent full-RREF information sets. A
        // discovery resets stability and resumes the walk; no discovery
        // confirms the stop. The budget remains a strict upper bound.
        state.stopped_by_stability = false;
        state.stop_reason = "disabled";
        // Require cc_confirmation_target *independent* stable batches. The
        // walk's preceding stable batches are correlated evidence and do not
        // count toward this confirmation.
        state.stable_batches = 0;
        state.last_stability_eval = state.evaluations;
        state.cc_confirmation_used = true;
        cc_confirmation_pass = true;
        started_cc_confirmation = true;
      } else if (cc_mode && !cc_confirmation_pass &&
                 state.stopped_by_stability &&
                 state.stop_reason == "stability-target" &&
                 (state.evaluations - seed_start_evals) >= budget) {
        // The walk reached its correlated stability target exactly at the
        // hard cap, leaving no budget for independent confirmation. Report
        // budget exhaustion, not an unconfirmed stability conclusion.
        state.stopped_by_stability = false;
        state.stop_reason = "trial-budget";
      }
      if (!started_cc_confirmation && cc_confirmation_pass &&
          state.last_stability_eval == state.evaluations) {
        state.cc_confirmation_batches += 1U;
        // Growth is what the stability monitor, which just judged this batch, calls a change: the watched classes
        // moved and its stable count restarted. Rows the retention gate rejects (heavier words, repeats too) are not
        // growth; counting them made every batch grow and the confirmation never pass.
        const bool found_growth = state.stable_batches == 0;
        if (state.stopped_by_stability) {
          state.cc_confirmation_completed = true;
          state.cc_confirmation_passed =
              state.stop_reason == "stability-target";
        } else if (found_growth) {
          // The independent batch found growth; the walk was prematurely
          // stable. Resume it from a fresh random systematic form.
          state.cc_confirmation_completed = true;
          cc_confirmation_pass = false;
          walk.initialized = false;
        }
        // Otherwise one no-growth independent batch is evidence, but acceptance requires cc_confirmation_target such
        // batches (cfg.stab_target unless ccConfirmationBatches lowered it): keep using full RREFs.
      }
    }
    if (cc_mode && !state.stopped_by_stability &&
        state.evaluations - seed_start_evals >= budget) {
      // This covers both ways an opt-in walk can reach the hard cap without
      // an accepted independent confirmation: before correlated stability is
      // reached, or partway through the full-RREF confirmation phase.
      state.stop_reason = "trial-budget";
    }
    mark_timeout_if_expired(state, cfg);
    if (session != nullptr) {
      session->finished = true;
    }
    return;
  }

}

static void run_one_seed(const Matrix &basis,
                         const Matrix &seed_rows,
                         const SternConfig &cfg,
                         std::uint64_t seed,
                         SearchState &state) {
  run_one_seed_with_workspace(basis, seed_rows, cfg, seed, state, nullptr, true);
}

static void merge_state(SearchState &dst, SearchState &&src) {
  dst.evaluations += src.evaluations;
  dst.seed_runs += src.seed_runs;
  dst.candidate_rows += src.candidate_rows;
  dst.candidate_generated_rows += src.candidate_generated_rows;
  dst.seed_rows_offered += src.seed_rows_offered;
  if (dst.occurrence_weight_counts.size() < src.occurrence_weight_counts.size()) {
    dst.occurrence_weight_counts.resize(src.occurrence_weight_counts.size(), 0U);
  }
  for (std::size_t weight = 1U; weight < src.occurrence_weight_counts.size(); ++weight) {
    dst.occurrence_weight_counts[weight] += src.occurrence_weight_counts[weight];
  }
  dst.stern_pair_candidates += src.stern_pair_candidates;
  dst.stern_window_matches += src.stern_window_matches;
  dst.prune_skipped_pairs += src.prune_skipped_pairs;
  dst.cc_walk_used = dst.cc_walk_used || src.cc_walk_used;
  dst.cc_confirmation_used =
      dst.cc_confirmation_used || src.cc_confirmation_used;
  dst.cc_confirmation_completed =
      dst.cc_confirmation_completed || src.cc_confirmation_completed;
  dst.cc_confirmation_passed =
      dst.cc_confirmation_passed || src.cc_confirmation_passed;
  dst.cc_confirmation_batches += src.cc_confirmation_batches;
  dst.cc_walk_evaluations += src.cc_walk_evaluations;
  dst.cc_walk_seconds += src.cc_walk_seconds;
  dst.cc_confirmation_rrefs += src.cc_confirmation_rrefs;
  dst.cc_confirmation_seconds += src.cc_confirmation_seconds;
  dst.cc_restarts += src.cc_restarts;
  dst.stern_inner_parallel_windows += src.stern_inner_parallel_windows;
  dst.stern_inner_threads_used = std::max(dst.stern_inner_threads_used, src.stern_inner_threads_used);
  dst.stern_subset_plan_cache_hits += src.stern_subset_plan_cache_hits;
  dst.stern_subset_plan_cache_builds += src.stern_subset_plan_cache_builds;
  dst.stern_subset_plan_cached_entries += src.stern_subset_plan_cached_entries;
  dst.stern_adaptive_window_raises += src.stern_adaptive_window_raises;
  dst.stern_adaptive_window_lowers += src.stern_adaptive_window_lowers;
  dst.stern_effective_window_min = std::min(dst.stern_effective_window_min, src.stern_effective_window_min);
  dst.stern_effective_window_max = std::max(dst.stern_effective_window_max, src.stern_effective_window_max);
  dst.stern_window_exceeds_key_width = dst.stern_window_exceeds_key_width || src.stern_window_exceeds_key_width;
  dst.stern_birthday_executed = dst.stern_birthday_executed || src.stern_birthday_executed;
  dst.batches_done += src.batches_done;
  dst.stable_batches = std::max(dst.stable_batches, src.stable_batches);
  const std::string prev_stop_reason = dst.stop_reason;
  // During multi-shard round merges (`dst.merging_round`), shard-only memory-budget stops are re-evaluated
  // after absorb() via note_store_capacity(dst) so a shard rejecting weights the merged store already discards
  // never prematurely poisons the merged search. Outside round merges, propagate capacity/memory stops faithfully.
  const bool defer_shard_memory_stop = dst.merging_round && src.stop_reason == "memory-budget";
  if (!defer_shard_memory_stop) {
    dst.memory_capacity_reached = dst.memory_capacity_reached || src.memory_capacity_reached;
    dst.stopped_by_stability = dst.stopped_by_stability || src.stopped_by_stability;
    merge_stop_reason(dst.stop_reason, src.stop_reason);
  }
  if (dst.unique_target_reached_sec < 0.0) {
    dst.unique_target_reached_sec = src.unique_target_reached_sec;
    dst.unique_target_reached_evaluations = src.unique_target_reached_evaluations;
  }
  const bool src_saturated = src.stop_reason == "saturated" || src.stop_reason == "memory-guard";
  const bool prev_saturated = prev_stop_reason == "saturated" || prev_stop_reason == "memory-guard";
  if ((src_saturated && !prev_saturated) ||
      (dst.incomplete_estimate < 0.0 && std::isfinite(src.incomplete_estimate) && src.incomplete_estimate >= 0.0)) {
    dst.incomplete_estimate = src.incomplete_estimate;
    dst.rows_below_min_hits = src.rows_below_min_hits;
    dst.saturation_classes = src.saturation_classes;
  }
  if (src.best_weight > 0) {
    if (dst.best_weight == 0 || src.best_weight < dst.best_weight) {
      dst.best_weight = src.best_weight;
      dst.best_weight_trial_count = src.best_weight_trial_count;
    } else if (src.best_weight == dst.best_weight) {
      dst.best_weight_trial_count += src.best_weight_trial_count;
    }
  }
  const bool inner_parallel_merge =
      dst.active_search_timeline.started() &&
      src.search_timelines.empty();
  if (src.discovery_timeline != nullptr) {
    // A round's one stream recorded its rows as it found them; the merge only changes the retained store.
    const std::uint64_t generation = dst.row_store.prune_generation;
    const std::size_t refused = dst.row_store.capacity_rejected_rows;
    dst.row_store.absorb(std::move(src.row_store), false);
    if (dst.row_store.prune_generation != generation || dst.row_store.capacity_rejected_rows != refused) {
      rebuild_timeline_store_rank(dst.active_search_timeline, dst.row_store);
      dst.active_search_timeline.retained_store_changed(dst.evaluations);
    }
    if (dst.row_store.capacity_rejected_rows != refused) {
      // The full store refused or dropped rows the timeline recorded: its class counts no longer describe the store.
      dst.active_search_timeline.mark_recall_ineligible();
    }
  } else if (dst.discovery_timeline != nullptr) {
    // Inner workers of a round's one stream are merged after their window, so their rows are stamped at the merge,
    // not at discovery: kept as samples, but not decision-grade.
    dst.discovery_timeline->mark_recall_ineligible();
    dst.row_store.absorb(
        std::move(src.row_store),
        [&](const std::uint64_t *row, std::size_t words, int weight) {
          if (dst.discovery_store->would_store(row, words, weight)) {
            dst.discovery_timeline->retained_insert_deferred(row, words, weight,
                                                             dst.discovery_evaluations + dst.evaluations + 1U);
          }
        },
        false);
  } else if (inner_parallel_merge) {
    // Inner workers discover rows concurrently and are merged after the
    // window completes, so their merge-time timestamps are not an exact
    // discovery chronology. Keep the diagnostic samples, but prevent recall
    // metrics from treating them as decision-grade.
    dst.active_search_timeline.mark_recall_ineligible();
    dst.row_store.absorb(
        std::move(src.row_store),
        [&](const std::uint64_t *row, std::size_t words, int weight) {
          dst.active_search_timeline.retained_insert_deferred(
              row, words, weight, dst.evaluations + 1U);
        },
        false);
    dst.active_search_timeline.rebuild_retained_store_rank(
        [&](auto &&visit) {
          dst.row_store.for_each_row(
              [&](const std::uint64_t *row, std::size_t words, int) {
                visit(row, words);
              });
        });
    dst.active_search_timeline.retained_store_changed(
        dst.evaluations + 1U);
  } else {
    // The rank frontier is applied by the store's own probes and finalized
    // once at the drain, not rescanned per merged state.
    dst.row_store.absorb(std::move(src.row_store), false);
  }
  if (!dst.merging_round) {
    note_store_capacity(dst);
  }
  for (auto &timeline : src.search_timelines) {
    dst.search_timelines.push_back(std::move(timeline));
  }
}

// With a stability stop the indexed lane runs in rounds of stab_trials
// evaluations: the streams share one round's indices, their rows merge in
// stream order, and one monitor judges the merged store after each complete
// round. The evaluated set and every stopping decision are those of a
// one-stream run, whatever the thread count.
// Evaluations per merge round of a rigorous search that has no stability window.
static constexpr int kRigorousRoundTrials = 64;

static void run_indexed_rounds(
    const Matrix &basis, const Matrix &seed_rows, const SternConfig &cfg, SearchState &state,
    SternSharedStore &shared) {
  configure_row_store(state, cfg, basis.cols, true);
  state.begin_search_timeline(cfg.seed, cfg.search_start);
  const int streams = std::max(1, effective_seed_thread_count_for_stern(cfg));
  const std::uint64_t budget = cfg.evaluation_budget();
  // A rigorous search without a stability window still merges in rounds, so its bound sees the merged frontier; a
  // search without a stop of its own merges every kSternRoundEvaluations evaluations, where a full store stops it.
  // Fixed by the configuration, never by the thread count.
  const auto window = static_cast<std::uint64_t>(
      stability_monitor_enabled(cfg) || cfg.rigorous()
          ? (cfg.stab_trials > 0 ? cfg.stab_trials : (cfg.rigorous() ? kRigorousRoundTrials : 1))
          : kSternRoundEvaluations);
  const int max_round_streams = static_cast<int>(std::min<std::uint64_t>(
      static_cast<std::uint64_t>(streams), std::max<std::uint64_t>(1U, std::min(budget, window))));
  std::atomic<std::uint64_t> evaluation_counter{0U};
  // Reuse one passive-wait WorkerPool across rounds instead of entering a fresh
  // OpenMP parallel region every `window` evaluations (libgomp's default active
  // spin-wait causes severe barrier contention when threads oversubscribe free
  // cores on a loaded host).
  std::unique_ptr<low_weight::WorkerPool> round_pool;
  if (max_round_streams > 1) {
    round_pool = std::make_unique<low_weight::WorkerPool>(max_round_streams);
  }
  // Keep per-worker RREF/bucket scratch and the caller thread's subset plan
  // cache alive across all rounds; pool workers own their own thread-local
  // caches for the lifetime of `round_pool` and release them on join.
  std::vector<SternSeedWorkspace> workspaces(static_cast<std::size_t>(max_round_streams));
  stern_subset_plan_cache.clear();
  struct IndexedSubsetCacheGuard {
    ~IndexedSubsetCacheGuard() { stern_subset_plan_cache.clear(); }
  } indexed_subset_cache_guard;

  std::uint64_t begin = 0U;
  std::uint64_t rounds_completed = 0U;
  // On small/medium codes where one `window` round finishes in milliseconds, sharing a single 40-trial round
  // across 20 workers spends almost all time in barrier/merge overhead. Dispatching 1 whole round per worker
  // in a wave and replaying rounds sequentially (stopping immediately if the frontier/guard/capacity changes)
  // eliminates barrier thrashing while keeping every row, histogram, and stop bit-for-bit identical to 1 thread.
  bool allow_whole_round_waves =
      max_round_streams > 1 && !cfg.rigorous() && !cfg.prune_by_best && cfg.unique_target <= 0 &&
      !state.active_search_timeline.started() &&
      checked_math::saturating_u64_mul(static_cast<std::uint64_t>(basis.rows),
                                       static_cast<std::uint64_t>(basis.cols)) <= 65536U &&
      window > 0U && window < static_cast<std::uint64_t>(max_round_streams) * 32U;
  while (begin < budget && !state.stopped_by_stability && !low_weight_timeout_expired(cfg) &&
         !cfg.bound_stop_requested()) {
    const std::uint64_t remaining_full_rounds = window > 0U ? (budget - begin) / window : 0U;
    const int wave_rounds =
        (allow_whole_round_waves && rounds_completed >= 1U && remaining_full_rounds >= 2U)
            ? static_cast<int>(std::min<std::uint64_t>(
                  {static_cast<std::uint64_t>(max_round_streams), remaining_full_rounds, rounds_completed}))
            : 1;
    if (wave_rounds > 1) {
      const std::uint64_t wave_begin = begin;
      std::vector<SearchState> locals(static_cast<std::size_t>(wave_rounds));
      struct alignas(128) AlignedAtomicCounter {
        std::atomic<std::uint64_t> value{0U};
      };
      std::vector<AlignedAtomicCounter> round_counters(static_cast<std::size_t>(wave_rounds));
      for (int w = 0; w < wave_rounds; ++w) {
        round_counters[static_cast<std::size_t>(w)].value.store(
            wave_begin + static_cast<std::uint64_t>(w) * window, std::memory_order_relaxed);
      }
      state.merging_round = true;
      round_pool->run_indexed(wave_rounds, [&](int w) {
        SearchState &local = locals[static_cast<std::size_t>(w)];
        configure_row_store(local, cfg, basis.cols, false);
        local.row_store.rank_frontier_weight = state.row_store.rank_frontier_weight;
        local.row_store.memory_guard_reject_weight = state.row_store.memory_guard_reject_weight;
        local.row_store.row_cap_drop_weight = state.row_store.row_cap_drop_weight;
        // Never flush future wave rounds early into `shared`: rounds must be replayed and judged strictly in order.
        local.shared_store = nullptr;
        local.defer_memory_stop = true;
        local.evaluation_counter = &round_counters[static_cast<std::size_t>(w)].value;
        local.evaluation_end = wave_begin + static_cast<std::uint64_t>(w + 1) * window;
        local.stability_monitor = false;
        local.add_seed_rows = false;
        run_one_seed_with_workspace(basis, seed_rows, cfg, cfg.seed, local,
                                    &workspaces[static_cast<std::size_t>(w)], false);
      });
      for (int w = 0; w < wave_rounds; ++w) {
        if (cfg.bound_stop_requested()) {
          break;
        }
        if (locals[static_cast<std::size_t>(w)].row_store.capacity_reached) {
          // A single round filled its per-worker shard without flushing; fall back to the shared-store single-round
          // lane from this round onward so tight memory budgets stay exact and never spin.
          allow_whole_round_waves = false;
          break;
        }
        const std::uint64_t round_begin = wave_begin + static_cast<std::uint64_t>(w) * window;
        const std::uint64_t round_end = round_begin + window;
        const int prev_frontier = state.row_store.rank_frontier_weight;
        const int prev_guard = state.row_store.memory_guard_reject_weight;
        const int prev_drop = state.row_store.row_cap_drop_weight;
        const bool prev_cap = state.row_store.capacity_reached;
        const bool worker_timed_out = locals[static_cast<std::size_t>(w)].stop_reason == "timeout";
        merge_state(state, std::move(locals[static_cast<std::size_t>(w)]));
        state.merging_round = false;
        note_store_capacity(state);
        const std::uint64_t reached =
            std::min(round_counters[static_cast<std::size_t>(w)].value.load(std::memory_order_relaxed), round_end);
        const bool round_complete = reached == round_end && !worker_timed_out;
        if (!state.stopped_by_stability && round_complete) {
          update_stability_state(state, cfg, basis.cols);
        }
        begin = reached;
        rounds_completed += 1U;
        const bool state_bounds_changed =
            state.row_store.rank_frontier_weight != prev_frontier ||
            state.row_store.memory_guard_reject_weight != prev_guard ||
            state.row_store.row_cap_drop_weight != prev_drop ||
            state.row_store.capacity_reached != prev_cap;
        if (state.stopped_by_stability || !round_complete || state_bounds_changed) {
          break;
        }
        state.merging_round = true;
      }
      state.merging_round = false;
      continue;
    }
    const std::uint64_t end = std::min(budget, begin + window);
    const int active = static_cast<int>(std::min<std::uint64_t>(
        static_cast<std::uint64_t>(max_round_streams), std::max<std::uint64_t>(1U, end - begin)));
    evaluation_counter.store(begin);
    const int init_frontier_weight = state.row_store.rank_frontier_weight;
    const int init_reject_weight = state.row_store.memory_guard_reject_weight;
    const int init_cap_drop_weight = state.row_store.row_cap_drop_weight;
    const auto run_stream = [&](SearchState &local, int stream) {
      configure_row_store(local, cfg, basis.cols, false);
      local.row_store.rank_frontier_weight = init_frontier_weight;
      local.row_store.memory_guard_reject_weight = init_reject_weight;
      local.row_store.row_cap_drop_weight = init_cap_drop_weight;
      // A stream that nears its capacity hands its rows to the merged store, and runs its round out once it fills.
      local.shared_store = &shared;
      local.defer_memory_stop = true;
      local.evaluation_counter = &evaluation_counter;
      local.evaluation_end = end;
      local.stability_monitor = false;
      local.add_seed_rows = begin == 0U && stream == 0;
      if (active <= 1 && state.active_search_timeline.started()) {
        local.discovery_timeline = &state.active_search_timeline;
        local.discovery_store = &state.row_store;
        local.discovery_evaluations = state.evaluations;
      }
      run_one_seed_with_workspace(basis, seed_rows, cfg, cfg.seed + static_cast<std::uint64_t>(stream), local,
                                  &workspaces[static_cast<std::size_t>(stream)], false);
    };
    state.merging_round = true;
    if (active <= 1) {
      SearchState local;
      run_stream(local, 0);
      merge_state(state, std::move(local));
    } else {
      std::vector<SearchState> locals(static_cast<std::size_t>(active));
      round_pool->run_indexed(active, [&](int stream) {
        run_stream(locals[static_cast<std::size_t>(stream)], stream);
      });
      for (SearchState &local : locals) {
        merge_state(state, std::move(local));
      }
    }
    state.merging_round = false;
    // The merged store holds the round's rows, whatever order they arrived in (its capacity keeps rows by hash, and a
    // lighter row drops a class that filled it), so a full store stops the search here, after the same evaluations on
    // every run and thread count.
    note_store_capacity(state);
    check_unique_target(state, cfg);
    if (cfg.rigorous_tracker) {
      // The merged store's frontier, once its rows span, bounds the code's frontier: the bound's weight range.
      cfg.rigorous_tracker->note_frontier(state.row_store.rank_support_frontier(cfg.input_rank));
      if (cfg.bound_stop_requested() && !state.stopped_by_stability) {
        state.stopped_by_stability = true;
        state.stop_reason = "bound-target";
        break;
      }
    }
    if (!state.stopped_by_stability && std::min(evaluation_counter.load(), end) == end && end - begin == window &&
        !low_weight_timeout_expired(cfg)) {
      update_stability_state(state, cfg, basis.cols);
    }
    begin = end;
    rounds_completed += 1U;
  }
  state.finish_search_timeline(true);
  state.seed_runs = max_round_streams;
  mark_timeout_if_expired(state, cfg);
  if (!state.stopped_by_stability && begin >= budget && state.stop_reason == "disabled") {
    state.stop_reason = "trial-budget";
  }
}


// Explicit seed streams and CC walks under the saturation stop. Each stream keeps its walk, RNG and store across
// rounds of at least stab_trials evaluations (starting at max(stab_trials, 64) on non-CC streams and 1 walk window
// on CC walks, then growing to an eighth of the stream's evaluations; a CC walk's round runs on to its next scheduled
// re-initialization). At each barrier the rounds merge in stream order into `state`, the one store the search returns,
// through its guard, row cap and rank frontier, with every row's hits exact (absorb_round), and the stop decides on it.
// Seeds and round ends are fixed by the configuration, so a run returns the same rows and stops at the same round on
// any thread count.
static void run_stream_rounds(const Matrix &basis, const Matrix &seed_rows, const SternConfig &cfg,
                              SearchState &state) {
  configure_row_store(state, cfg, basis.cols, true);
  state.timeline_collection_enabled = false;
  const int streams = std::max(1, cfg.seed_count);
  const int workers = std::max(1, std::min(streams, effective_seed_thread_count_for_stern(cfg)));
  // Evaluations per stream in its first round: at least stab_trials, and at least one walk window on CC walks (or 64
  // trials on non-CC streams); later rounds grow with the stream's evaluations. Fixed by the configuration, the code's
  // rank and the stream's own evaluations, never by time, so the rounds do not depend on the host.
  const bool cc_walks = cc_walk_configured(cfg, basis.rows);
  const std::uint64_t stab_floor = static_cast<std::uint64_t>(std::max(1, cfg.stab_trials));
  // Size the first round to honor stab_trials without imposing a multi-window floor on CC walks: with `streams`
  // independent walks, one restart window per walk already provides `streams` independent hit windows for saturation.
  const std::uint64_t cc_restart = cc_walks ? resolved_cc_restart_interval(cfg, basis.rows) : 0U;
  const std::uint64_t cc_round_floor = cc_restart;
  const std::uint64_t round =
      std::max<std::uint64_t>(stab_floor, cc_walks ? cc_round_floor : 64U);
  std::vector<SearchState> locals(static_cast<std::size_t>(streams));
  const auto prepare_local = [&](SearchState &local) {
    configure_row_store(local, cfg, basis.cols, false);
    local.row_store.rank_frontier_weight = state.row_store.rank_frontier_weight;
    local.row_store.memory_guard_reject_weight = state.row_store.memory_guard_reject_weight;
    local.row_store.row_cap_drop_weight = state.row_store.row_cap_drop_weight;
    // The stores are replaced at every barrier, which a search timeline cannot follow.
    local.timeline_collection_enabled = false;
  };
  // Moves every stream's round into `state`; returns the streams' evaluations so far.
  const auto merge_rounds = [&]() {
    std::uint64_t evaluations = 0U;
    for (SearchState &local : locals) {
      state.row_store.absorb_round(std::move(local.row_store));
      local.row_store = low_weight::ClassRetainingRowDeduper();
      prepare_local(local);
      const std::size_t weights = std::min(state.occurrence_weight_counts.size(), local.occurrence_weight_counts.size());
      for (std::size_t w = 0U; w < weights; ++w) {
        state.occurrence_weight_counts[w] += local.occurrence_weight_counts[w];
        local.occurrence_weight_counts[w] = 0U;
      }
      evaluations += local.evaluations;
    }
    note_store_capacity(state);
    return evaluations;
  };
#if !defined(AUTKIT_STREAM_ROUNDS_TEST_MERGE) && !defined(AUTKIT_STREAM_ROUNDS_TEST_STREAM) && \
    !defined(AUTKIT_STREAM_ROUNDS_TEST_LAUNCH) && !defined(AUTKIT_STREAM_ROUNDS_TEST_ARRIVE)
  const bool inline_single_worker = workers == 1 && configured_stern_inner_thread_count(cfg) <= 1;
#else
  const bool inline_single_worker = false;
#endif
  if (inline_single_worker) {
    SternSeedWorkspace workspace;
    std::vector<SternStreamSession> sessions(static_cast<std::size_t>(streams));
    stern_subset_plan_cache.clear();
    struct InlineSubsetCacheGuard {
      ~InlineSubsetCacheGuard() { stern_subset_plan_cache.clear(); }
    } inline_subset_cache_guard;
    for (int stream = 0; stream < streams; ++stream) {
      SearchState &local = locals[static_cast<std::size_t>(stream)];
      prepare_local(local);
      local.stability_monitor = false;
      local.add_seed_rows = stream == 0;
      local.round_length = round;
      local.round_end = round;
    }
    std::uint64_t completed_rounds = 0U;
    while (!state.stopped_by_stability) {
      bool any_paused = false;
      for (int stream = 0; stream < streams; ++stream) {
        SternStreamSession &session = sessions[static_cast<std::size_t>(stream)];
        if (session.finished) {
          continue;
        }
        SearchState &local = locals[static_cast<std::size_t>(stream)];
        run_one_seed_with_workspace(basis, seed_rows, cfg, cfg.seed + static_cast<std::uint64_t>(stream), local,
                                    &workspace, false, &session);
        if (session.paused_at_round) {
          any_paused = true;
        }
      }
      if (!any_paused) {
        break;
      }
      const std::uint64_t evaluations = merge_rounds();
      const std::uint64_t own = state.evaluations;
      state.evaluations = own + evaluations;
      update_stability_state(state, cfg, basis.cols);
      state.evaluations = own;
      completed_rounds += 1U;
    }
    for (SearchState &local : locals) {
      local.seed_runs = local.evaluations > 0 ? 1 : 0;
    }
    state.stern_rounds = completed_rounds;
    state.stern_round_idle_share = 0.0;
  } else {
    SternRounds rounds(streams, workers, [&]() {
#if defined(AUTKIT_STREAM_ROUNDS_TEST_MERGE)
      AUTKIT_STREAM_ROUNDS_TEST_MERGE();
#endif
      const std::uint64_t evaluations = merge_rounds();
      // The decision sees the evaluations so far; the streams' own counts are added once, at the end.
      const std::uint64_t own = state.evaluations;
      state.evaluations = own + evaluations;
      update_stability_state(state, cfg, basis.cols);
      state.evaluations = own;
      return state.stopped_by_stability;
    });
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(streams));
    const auto run_stream = [&](int stream) {
      SearchState &local = locals[static_cast<std::size_t>(stream)];
      local.round_slot_held = false;
      try {
        prepare_local(local);
        local.stability_monitor = false;
        local.add_seed_rows = stream == 0;
        local.rounds = &rounds;
        local.round_length = round;
        local.round_end = round;
        local.round_slot_held = rounds.enter();
        if (local.round_slot_held) {
#if defined(AUTKIT_STREAM_ROUNDS_TEST_STREAM)
          AUTKIT_STREAM_ROUNDS_TEST_STREAM(stream);
#endif
          run_one_seed(basis, seed_rows, cfg, cfg.seed + static_cast<std::uint64_t>(stream), local);
          local.seed_runs = local.evaluations > 0 ? 1 : 0;
        }
      } catch (...) {
        rounds.abandon(std::current_exception());
      }
      rounds.leave(local.round_slot_held);
    };
    try {
      for (int stream = 0; stream < streams; ++stream) {
#if defined(AUTKIT_STREAM_ROUNDS_TEST_LAUNCH)
        AUTKIT_STREAM_ROUNDS_TEST_LAUNCH(stream);
#endif
        threads.emplace_back(run_stream, stream);
      }
    } catch (...) {
      // A thread that could not start never arrives: abandon, so the started ones return, then join them.
      rounds.abandon(std::current_exception());
    }
    for (std::thread &thread : threads) {
      thread.join();
    }
    if (const std::exception_ptr failure = rounds.failure()) {
      std::rethrow_exception(failure);
    }
    state.stern_rounds = rounds.rounds();
    state.stern_round_idle_share = rounds.idle_share();
  }
  // The rows of the last rounds, then the streams' counters (their stores are empty by now).
  merge_rounds();
  for (SearchState &local : locals) {
    local.rounds = nullptr;
    merge_state(state, std::move(local));
  }
  // The stop decides once more on the rows the search returns: streams that spent their trial budget before a round
  // ended were never judged together. A deadline, or any stop already taken, keeps its reason, and so does a trial
  // budget spent less than a stability batch after the last decision: a partial batch is not a stable one.
  const std::uint64_t closing_batch = static_cast<std::uint64_t>(std::max(1, cfg.stab_trials));
  if (!state.stopped_by_stability && !low_weight_timeout_expired(cfg) &&
      state.evaluations >= state.last_stability_eval + closing_batch) {
    update_stability_state(state, cfg, basis.cols);
  }
  low_weight::finish_seed_batch(cfg, state);
}

static void run_seed_batch(
    const Matrix &basis, const Matrix &seed_rows, const SternConfig &cfg, SearchState &state) {
  // Seed shards flush into `state` when they near their capacity, unless a
  // lane reads its own shard store (per-seed stability, timeline, CC
  // confirmation).
  SternSharedStore shared;
  shared.state = &state;
  shared.cfg = &cfg;
  shared.cols = basis.cols;
  const std::size_t shard_capacity = cfg.planned_active_seed_row_capacity;
  // A shard keeps its own complete dedup set until it nears its planned
  // capacity, so re-found rows never queue on the shared lock; only then does
  // it hand its rows over and start afresh.
  shared.flush_rows =
      shard_capacity > 0U
          ? std::max<std::size_t>(1U, shard_capacity - shard_capacity / 4U)
          : std::numeric_limits<std::size_t>::max();
  // Every indexed search merges its streams in rounds of fixed evaluations, so a full store stops it after the same
  // evaluations whatever the schedule.
  if (cfg.indexed_evaluations) {
    run_indexed_rounds(basis, seed_rows, cfg, state, shared);
    return;
  }
  if (stream_rounds_configured(cfg)) {
    run_stream_rounds(basis, seed_rows, cfg, state);
    return;
  }
  const bool flush_shards =
      !stability_monitor_enabled(cfg) && !cfg.planned_timeline_enabled && cfg.unique_target == 0 &&
      cfg.resolved_ge_update_mode != low_weight::GeUpdateMode::CanteautChabaud;
  low_weight::run_seed_batch_parallel(
      basis,
      seed_rows,
      cfg,
      state,
      [&](SearchState &seed_state, bool merged_store) {
        configure_row_store(seed_state, cfg, basis.cols, merged_store);
        if (!merged_store && flush_shards) {
          seed_state.shared_store = &shared;
        }
      },
      run_one_seed,
      merge_state,
      effective_seed_thread_count_for_stern);
  if (cfg.bound_stop_requested() && state.stop_reason != "timeout") {
    state.stopped_by_stability = true;
    state.stop_reason = "bound-target";
  }
}

static SternConfig parse_args(int argc, char **argv) {
  SternConfig cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--matrix") {
      cfg.matrix_path = require_cli_value(i, argc, argv, arg);
    } else if (arg == "--output") {
      cfg.output_path = require_cli_value(i, argc, argv, arg);
    } else if (arg == "--seed") {
      cfg.seed = parse_ascii_u64(
          require_cli_value(i, argc, argv, arg),
          0ULL,
          std::numeric_limits<std::uint64_t>::max(),
          arg);
    } else if (arg == "--seed-count") {
      cfg.seed_count = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--iter-count") {
      cfg.iter_count = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 1, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--threads") {
      cfg.threads = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), -1, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--max-vectors") {
      cfg.max_vectors = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--memory-budget-mb") {
      cfg.memory_budget_mb = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0,
          std::numeric_limits<int>::max(), arg);
    } else if (arg == "--unsafe-unbounded-memory") {
      cfg.unsafe_unbounded_memory = true;
    } else if (arg == "--memory-guard-rows") {
      cfg.memory_guard_rows = parse_ascii_size(
          require_cli_value(i, argc, argv, arg),
          0U,
          std::numeric_limits<std::size_t>::max(),
          arg);
    } else if (arg == "--low-weight-class-count") {
      cfg.low_weight_class_count = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--tb") {
      cfg.tb = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 1,
          std::numeric_limits<int>::max(), arg);
    } else if (arg == "--p1") {
      cfg.p1 = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--p2") {
      cfg.p2 = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--window") {
      cfg.window = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--windows-per-eval") {
      cfg.windows_per_eval = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 1, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--adaptive-window") {
      cfg.adaptive_window = true;
    } else if (arg == "--no-adaptive-window") {
      cfg.adaptive_window = false;
    } else if (arg == "--window-target-matches") {
      cfg.window_target_matches = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 1, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--pq-feasibility-bound") {
      cfg.pq_feasibility_bound = parse_ascii_double(
          require_cli_value(i, argc, argv, arg),
          0.0,
          std::numeric_limits<double>::max(),
          arg);
    } else if (arg == "--unsafe-unbounded-work") {
      cfg.unsafe_unbounded_work = true;
    } else if (arg == "--no-prune-by-best") {
      cfg.prune_by_best = false;
      cfg.prune_by_best_explicit = true;
    } else if (arg == "--prune-by-best") {
      cfg.prune_by_best = true;
      cfg.prune_by_best_explicit = true;
    } else if (arg == "--weight-floor") {
      cfg.weight_floor = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--weight-ceiling") {
      cfg.weight_ceiling = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--unique-target") {
      cfg.unique_target = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--saturation-target") {
      cfg.saturation_target = parse_ascii_double(
          require_cli_value(i, argc, argv, arg), 0.0, std::numeric_limits<double>::max(), arg);
    } else if (arg == "--saturation-min-hits") {
      cfg.saturation_min_hits = parse_ascii_int(require_cli_value(i, argc, argv, arg), 1, 255, arg);
    } else if (arg == "--windowed-hits") {
      cfg.windowed_hits = parse_ascii_int(require_cli_value(i, argc, argv, arg), 0, 1, arg) != 0;
    } else if (arg == "--unique-target-weight") {
      cfg.unique_target_weight = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--stable-cw") {
      cfg.stable_cw = true;
    } else if (arg == "--no-stable-cw") {
      cfg.stable_cw = false;
    } else if (arg == "--include-basis-rows") {
      cfg.include_basis_rows = true;
    } else if (arg == "--no-include-basis-rows") {
      cfg.include_basis_rows = false;
    } else if (arg == "--stab-trials") {
      cfg.stab_trials = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--stab-target") {
      cfg.stab_target = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--cc-walk") {
      cfg.cc_walk = true;
    } else if (arg == "--progress") {
      cfg.progress = true;
    } else if (arg == "--cc-confirmation-batches") {
      cfg.cc_confirmation_batches = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--cc-restart-interval") {
      cfg.cc_restart_interval = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--low-weight-timeout-sec") {
      cfg.low_weight_timeout_sec = parse_ascii_double(
          require_cli_value(i, argc, argv, arg),
          0.0,
          std::numeric_limits<double>::max(),
          arg);
    } else if (arg == "--rank-aware-exit") {
      cfg.rank_aware_exit = true;
    } else if (arg == "--no-rank-aware-exit") {
      cfg.rank_aware_exit = false;
    } else if (arg == "--input-rank") {
      cfg.input_rank = parse_ascii_int(
          require_cli_value(i, argc, argv, arg), 0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "usage: stern_low_weight --matrix M --output V "
                << "[--p1 1] [--p2 1] [--window 12] [--tb N] [--seed-count N] "
                << "[--iter-count N] [--stable-cw --stab-trials N --stab-target N] "
                << "[--low-weight-timeout-sec SEC] "
                << "[--memory-budget-mb N] [--unsafe-unbounded-memory] "
                << "[--pq-feasibility-bound X] [--unsafe-unbounded-work] "
                << "[--no-include-basis-rows] "
                << "[--rank-aware-exit --input-rank N]\n";
      std::cout << "\n"
                << "Stern-family low-weight codeword search over rowspan(M).\n"
                << "  --seed N             base RNG seed for the permutation schedule (default 7)\n"
                << "  --threads N          worker threads; 0 respects process limits, -1 uses all hardware\n"
                << "  --max-vectors N      cap on emitted rows (default 0: every retained row)\n"
                << "  --seed-count N       independent seed streams (default 0: one shared seed-indexed\n"
                << "                       evaluation counter, one stream per worker thread)\n"
                << "  --iter-count N       permutation/RREF evaluations per seed (total with --seed-count 0;\n"
                << "                       default unbounded: the time cutoff stops the search)\n"
                << "  --p1 N --p2 N        row-sum list sizes; 1/1 is default Stern, larger values use larger sums\n"
                << "  --window N           redundancy-window width used for birthday matches\n"
                << "  --windows-per-eval N sliding windows sampled per permutation evaluation\n"
                << "  --adaptive-window    move window length to the match-count balance point\n"
                << "                         (either direction; also moves the feasibility estimate)\n"
                << "  --no-adaptive-window keep the configured window length (default)\n"
                << "  --window-target-matches N\n"
                << "                         target expected matches per sampled window when adaptive;\n"
                << "                         lower values are faster but can reduce low-weight recall\n"
      "  --pq-feasibility-bound X\n"
      "                       refuse the run when the estimated birthday matches per\n"
      "                         window exceed X; 0 uses a finite automatic bound and\n"
      "                         the estimate is reported in the refusal message\n"
      "  --unsafe-unbounded-work\n"
      "                       with pq-feasibility-bound 0 only, explicitly disable the\n"
      "                         automatic infeasibility bound\n"
                << "  --low-weight-class-count N\n"
                << "                         retain N lowest positive classes; 0 uses the rank-support frontier\n"
                << "  --memory-guard-rows N\n"
                << "                         row guard at which the heaviest whole classes are evicted\n"
                << "                         (default 0: just below the budget-derived capacity)\n"
                << "  --memory-budget-mb N\n"
                << "                         authoritative native live-set cap in MiB; 0 uses the RAM-derived default\n"
                << "  --unsafe-unbounded-memory\n"
                << "                         with memory-budget 0 only, explicitly disable the safety cap\n"
                << "  --tb N               column block layout (1 flat, 2 [X|Z], 3 [X|Z|X+Z]); sets the\n"
                << "                         block-support weight metric and the permutation grouping\n"
                << "  --prune-by-best      force current-best pruning even for multi-class runs\n"
                << "  --no-prune-by-best   keep candidates above the current best-weight class\n"
                << "  --weight-floor N     discard rows below search-metric weight N (0=off)\n"
                << "  --weight-ceiling N   discard rows above search-metric weight N (0=off)\n"
                << "  --unique-target N --unique-target-weight W\n"
                << "                         stop once weight class W holds N distinct rows (threads=1)\n"
                << "  --saturation-target X\n"
                << "                         stop once the one-more test over the retained classes falls\n"
                << "                         below X and each of their rows was found --saturation-min-hits\n"
                << "                         times (checked each --stab-trials batch)\n"
                << "  --saturation-min-hits M\n"
                << "                         hits each retained row needs before a saturation stop (default "
                << low_weight::kSaturationMinRowHits << ")\n"
                << "  --windowed-hits 0|1  on a CC walk, count a row at most once per walk window for the\n"
                << "                         saturation stop (default 1)\n"
                << "  --stable-cw          stop when weight-class counts stabilize\n"
                << "  --no-stable-cw       run until the evaluation budget or time cutoff (default)\n"
                << "  --stab-trials N --stab-target N\n"
                << "                         (0,0) disables; a positive target requires positive trials\n"
                << "  --cc-walk            opt-in Canteaut-Chabaud walk (Python geUpdate=\"cc1\")\n"
                << "  --progress           draw a throttled progress bar on stderr\n"
                << "  --cc-confirmation-batches N\n"
                << "                         independent no-growth batches required to accept a\n"
                << "                         CC1 walk stability stop; 0 inherits --stab-target and a\n"
                << "                         larger request is clamped to it\n"
                << "  --cc-restart-interval N\n"
                << "                         column swaps between full CC1 re-eliminations;\n"
                << "                         0 uses max(64, 2 * rows)\n"
                << "  --include-basis-rows seed supplied generator rows before RREF search (default)\n"
                << "  --no-include-basis-rows\n"
                << "                         do not seed supplied generator rows before RREF search\n"
                << "  --low-weight-timeout-sec SEC\n"
                << "                         wall-clock timeout for the low-weight search (0=off)\n"
                << "  --rank-aware-exit    stop when retained min-weight rows span input-rank\n"
                << "  --no-rank-aware-exit keep searching after the rank target is spanned (default)\n"
                << "  --input-rank N       rank target (default: computed input rank)\n"
                << "\nRows are written as a text matrix (binary .bmat when the output path ends in .bmat); JSON counters are printed on stdout.\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  if (cfg.matrix_path.empty()) {
    throw std::runtime_error("--matrix is required");
  }
  if (cfg.output_path.empty()) {
    throw std::runtime_error("--output is required");
  }
  if (cfg.low_weight_class_count != 1 && !cfg.prune_by_best_explicit) {
    cfg.prune_by_best = false;
  }
  return cfg;
}

// Estimated birthday matches per window for the configured (p1, p2, window)
// over a rank-`k` RREF, using the same row split the enumerator uses.
//
// The window key of a subset is `window` bits wide, so the independence model
// gives L1 * L2 / 2^window expected matches. Real window submatrices can have
// column rank rho < window (systematically so in the tripled layout, where each
// coordinate's three columns span only two dimensions), and then the true count
// is L1 * L2 / 2^rho, which is LARGER. This estimate is therefore a lower bound
// on realized matches under the model, which is what makes the refusal below
// one-sided.
struct SternFeasibilityEstimate {
  double left_entries = 0.0;
  double right_entries = 0.0;
  // The selector's requested window. The enumerator may still clamp it below
  // the number of free columns or disable keyed matching for an invalid width.
  int window_bits = 0;
  double estimated_matches = 0.0;
};

static double combination_count_double(std::size_t n, int p) {
  if (p < 0) {
    return 0.0;
  }
  const auto k = static_cast<std::size_t>(p);
  if (k > n) {
    return 0.0;
  }
  if (k == 0U || k == n) {
    return 1.0;
  }
  const std::size_t kk = std::min(k, n - k);
  double out = 1.0;
  for (std::size_t i = 1; i <= kk; ++i) {
    out *= static_cast<double>(n - kk + i);
    out /= static_cast<double>(i);
  }
  return out;
}

static SternFeasibilityEstimate estimate_stern_window_matches(const SternConfig &cfg,
                                                              std::size_t rank,
                                                              std::size_t n_free) {
  SternFeasibilityEstimate out;
  if (rank == 0U) {
    return out;
  }
  const std::size_t k1 = std::max<std::size_t>(1U, std::min(rank - 1U, rank / 2U));
  const std::size_t right_rows = rank - k1;
  out.left_entries = combination_count_double(k1, cfg.p1);
  out.right_entries = combination_count_double(right_rows, cfg.p2);
  const int configured_bits = std::max(0, std::min(63, cfg.window));
  // Use the enumerator's effective window: adaptation can widen it and reduce
  // match work. Using the configured width could reject feasible work.
  out.window_bits = std::max(
      0,
      std::min(63, choose_effective_window_len(cfg, configured_bits, n_free,
                                               static_cast<long double>(out.left_entries),
                                               static_cast<long double>(out.right_entries))));
  out.estimated_matches =
      out.left_entries * out.right_entries / std::ldexp(1.0, out.window_bits);
  return out;
}

// Shared by the CLI and the in-process binding so both transports refuse the
// same configurations. A guard present on only one transport is a guard in name.
static std::string stern_feasibility_refusal(const SternConfig &cfg,
                                             std::size_t rank,
                                             std::size_t n_free) {
  if (cfg.resolved_pq_feasibility_bound <= 0.0) {
    return std::string();
  }
  const SternFeasibilityEstimate estimate = estimate_stern_window_matches(cfg, rank, n_free);
  if (estimate.estimated_matches <= cfg.resolved_pq_feasibility_bound) {
    return std::string();
  }
  std::ostringstream detail;
  detail.setf(std::ios::scientific);
  detail.precision(3);
  detail << "stern p1/p2 configuration refused as combinatorially infeasible: "
         << "estimated " << estimate.estimated_matches
         << " birthday matches per window exceeds the "
         << (cfg.pq_feasibility_bound_defaulted ? "automatic bound "
                                                : "declared bound ")
         << cfg.resolved_pq_feasibility_bound
         << " (p1=" << cfg.p1 << ", p2=" << cfg.p2
         << ", window=" << cfg.window
         // Named separately: with `adaptiveWindow` armed the refusal is about
         // the window the search would have used, not the one requested, and a
         // caller cannot act on a number the message does not disclose.
         << ", effective_window=" << estimate.window_bits << ", input_rank=" << rank
         << ", left_entries=" << estimate.left_entries
         << ", right_entries=" << estimate.right_entries
         << "); raise the feasibility bound to accept it, or lower p1/p2 or "
            "raise the window"
         << (cfg.pq_feasibility_bound_defaulted
                 ? ", or pass unsafe_unbounded_work to remove the automatic "
                   "bound"
                 : "");
  return detail.str();
}

// Saturating, allocation-free accounting for the largest simultaneously live
// Stern buffers.  Saturation is a refusal signal under a finite budget; it is
// never allowed to wrap into a small, apparently safe estimate.
static constexpr std::uint64_t kSternMemorySaturated =
    std::numeric_limits<std::uint64_t>::max();
static constexpr std::uint64_t kSternSearchStateAccountingBytes = 4096U;

static std::uint64_t stern_sat_add(std::uint64_t left,
                                  std::uint64_t right) {
  return low_weight::saturating_u64_add(left, right);
}

static std::uint64_t stern_sat_mul(std::uint64_t left,
                                  std::uint64_t right) {
  return low_weight::saturating_u64_mul(left, right);
}

struct SternMemoryPlan {
  std::uint64_t budget_bytes = 0U;
  std::uint64_t total_bytes = 0U;
  std::uint64_t input_basis_bytes = 0U;
  std::uint64_t search_state_bytes = 0U;
  std::uint64_t rref_seed_scratch_bytes = 0U;
  std::uint64_t subset_plan_bytes = 0U;
  std::uint64_t bucket_slab_bytes = 0U;
  std::uint64_t retained_row_store_bytes = 0U;
  std::uint64_t stability_bytes = 0U;
  std::uint64_t timeline_bytes = 0U;
  std::uint64_t payload_serialization_bytes = 0U;
  std::uint64_t rank_frontier_drain_bytes = 0U;
  std::uint64_t result_transport_bytes = 0U;
  std::uint64_t post_search_bytes = 0U;
  std::uint64_t left_entries = 0U;
  std::uint64_t right_entries = 0U;
  std::uint64_t row_bytes = 0U;
  std::size_t worker_row_capacity = 0U;
  std::size_t active_seed_row_capacity = 0U;
  std::size_t merged_row_capacity = 0U;
  int effective_window = 0;
  int seed_workers = 1;
  int inner_workers = 1;
  bool dense_bucket = false;
  bool saturated = false;
  bool feasible = true;
  bool concurrency_reduced = false;
  std::string refusal;
};

static SternMemoryPlan plan_stern_memory(SternConfig &cfg,
                                         std::size_t input_rows,
                                         std::size_t cols,
                                         std::size_t rank) {
  SternMemoryPlan base;
  base.budget_bytes = cfg.resolved_memory_budget_bytes;
  if (cols > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      input_rows >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    SternMemoryPlan refused;
    refused.budget_bytes = cfg.resolved_memory_budget_bytes;
    refused.feasible = false;
    refused.saturated = true;
    refused.total_bytes = kSternMemorySaturated;
    refused.refusal =
        "Stern matrix dimensions exceed the signed-int permutation/pivot "
        "index limit";
    return refused;
  }
  const std::uint64_t words = static_cast<std::uint64_t>(
      native_common::packed_word_count(cols));
  const std::uint64_t cols_u64 = static_cast<std::uint64_t>(cols);
  const std::uint64_t rank_u64 = static_cast<std::uint64_t>(rank);
  const std::uint64_t input_rows_u64 =
      static_cast<std::uint64_t>(input_rows);
  const std::size_t k1 = rank == 0U
                             ? 0U
                             : std::max<std::size_t>(
                                   1U, std::min(rank - 1U, rank / 2U));
  const std::size_t k2 = rank - k1;
  base.left_entries = stern_combination_saturating(k1, cfg.p1);
  base.right_entries = stern_combination_saturating(k2, cfg.p2);
  const std::size_t n_free = stern_independent_free_cols(cols, rank, cfg.tb);
  int configured_window = cfg.window;
  if (n_free <= 1U) {
    configured_window = 0;
  } else {
    configured_window = std::min<int>(
        configured_window, static_cast<int>(n_free - 1U));
  }
  base.effective_window = choose_effective_window_len(
      cfg, configured_window, n_free,
      static_cast<long double>(base.left_entries),
      static_cast<long double>(base.right_entries));
  const bool cc_mode =
      cfg.resolved_ge_update_mode ==
      low_weight::GeUpdateMode::CanteautChabaud;
  const bool matching_active =
      rank > 0U && n_free > 1U && base.effective_window > 0 &&
      base.effective_window <= 63 && base.left_entries > 0U &&
      base.right_entries > 0U;
  base.dense_bucket = matching_active && base.effective_window <= 20;

  std::uint64_t rigorous_per_worker = 0U;
  std::uint64_t rigorous_tracker_bytes = 0U;
  if (cfg.rigorous() && rank > 0U) {
    low_weight::RigorousPlan rplan = cfg.rigorous_plan;
    bool have_plan = rplan.sampler != low_weight::RigorousSampler::Off;
    if (!have_plan && (cfg.tb == 1 || (cfg.tb == 3 && cols > 0U && (cols % 3U) == 0U))) {
      rplan = low_weight::resolve_rigorous_plan(
          static_cast<low_weight::RigorousSampler>(cfg.rigorous_sampler), cols, static_cast<int>(rank), cfg.tb,
          cfg.tb == 3, cfg.rigorous_subset, cfg.rigorous_window, cfg.p1, cfg.p2, cfg.rigorous_deficiency_cap,
          static_cast<int>(cfg.tb == 3 ? cols / 3U : cols));
      have_plan = true;
    }
    if (have_plan) {
      const int atoms_per = rplan.tripled ? 3 : 1;
      const std::uint64_t n1 =
          low_weight::rigorous_detail::combination_count_bound(rplan.shape.s1, atoms_per, rplan.shape.p1);
      const std::uint64_t n2 =
          rplan.sampler == low_weight::RigorousSampler::Stern
              ? low_weight::rigorous_detail::combination_count_bound(rplan.shape.s2, atoms_per, rplan.shape.p2)
              : 0U;
      constexpr std::uint64_t kMaxListEntries = std::uint64_t{1} << 31U;
      if (n1 > kMaxListEntries || n2 > kMaxListEntries) {
        SternMemoryPlan refused = base;
        refused.feasible = false;
        refused.saturated = true;
        refused.total_bytes = kSternMemorySaturated;
        refused.refusal = "the rigorous sampler's combination lists exceed 2^31 entries; lower p1/p2";
        return refused;
      }
      const int max_v_dim =
          rplan.deficiency_cap > 0 ? std::min(rplan.rank, rplan.deficiency_cap) : rplan.rank;
      const std::uint64_t all_left =
          max_v_dim >= 62
              ? std::numeric_limits<std::uint64_t>::max()
              : low_weight::saturating_u64_mul(n1, std::uint64_t{1} << static_cast<unsigned>(max_v_dim));
      const std::uint64_t left =
          rplan.sampler == low_weight::RigorousSampler::Stern
              ? std::min(all_left, std::max<std::uint64_t>(n1, std::uint64_t{1} << 20U))
              : 0U;
      const std::uint64_t rbytes = stern_sat_mul(words, sizeof(std::uint64_t));
      rigorous_per_worker = stern_sat_add(
          stern_sat_mul(stern_sat_add(n1, n2), stern_sat_add(rbytes, 8U)),
          stern_sat_mul(left, stern_sat_add(rbytes, 16U)));
      rigorous_tracker_bytes = stern_sat_mul(
          static_cast<std::uint64_t>(std::max(0, rplan.tally_weight)) + 1U,
          sizeof(std::uint64_t) + 3U * sizeof(long double));
    }
  }

  // Binding transports can retain a caller-owned dense or packed source matrix
  // while packed input/RREF owners coexist (and on lifted tb==2, unprojected 2q
  // input/basis coexist with 3q lifted input/basis). CLI files decode directly
  // to packed words, so no caller source buffer is charged there.
  const std::size_t orig_cols = cfg.unprojected_cols > 0U ? cfg.unprojected_cols : cols;
  const std::uint64_t orig_cols_u64 = static_cast<std::uint64_t>(orig_cols);
  const std::uint64_t dense_input = stern_sat_mul(input_rows_u64, orig_cols_u64);
  const std::uint64_t packed_input = stern_sat_mul(
      stern_sat_mul(input_rows_u64, words), sizeof(std::uint64_t));
  const std::uint64_t packed_basis = stern_sat_mul(
      stern_sat_mul(rank_u64, words), sizeof(std::uint64_t));
  const std::uint64_t pair_basis_bytes =
      (!cfg.rigorous() && cfg.tb == 3 && cols > 0U && (cols % 3U) == 0U &&
       2U * native_common::packed_word_count(cols / 3U) <= words)
          ? stern_sat_mul(
                stern_sat_mul(rank_u64, 2U * static_cast<std::uint64_t>(native_common::packed_word_count(cols / 3U))),
                sizeof(std::uint64_t))
          : 0U;
  std::uint64_t basis_work = 0U;
  if (cfg.unprojected_cols > 0U) {
    const std::uint64_t orig_words = static_cast<std::uint64_t>(native_common::packed_word_count(orig_cols));
    const std::uint64_t orig_packed_input =
        stern_sat_mul(stern_sat_mul(input_rows_u64, orig_words), sizeof(std::uint64_t));
    const std::uint64_t orig_packed_basis =
        stern_sat_mul(stern_sat_mul(rank_u64, orig_words), sizeof(std::uint64_t));
    const std::uint64_t rref_phase_2q = stern_sat_add(
        stern_sat_add(stern_sat_mul(2U, orig_packed_input), orig_packed_basis),
        stern_sat_mul(input_rows_u64, sizeof(std::size_t)));
    const std::uint64_t search_phase_live = stern_sat_add(
        stern_sat_add(orig_packed_input, orig_packed_basis),
        stern_sat_add(packed_input, stern_sat_add(packed_basis, pair_basis_bytes)));
    basis_work = std::max(rref_phase_2q, search_phase_live);
  } else {
    basis_work = stern_sat_add(
        stern_sat_add(stern_sat_mul(2U, packed_input), stern_sat_add(packed_basis, pair_basis_bytes)),
        stern_sat_mul(input_rows_u64, sizeof(std::size_t)));
  }
  const std::uint64_t caller_live =
      cfg.caller_input_bytes > 0U ? cfg.caller_input_bytes : (cfg.input_dense_source_live ? dense_input : 0U);
  base.input_basis_bytes = stern_sat_add(caller_live, basis_work);

  const int requested_seed_workers = [&]() {
    const int saved = cfg.planned_seed_workers;
    cfg.planned_seed_workers = 0;
    const int workers = effective_seed_thread_count_for_stern(cfg);
    cfg.planned_seed_workers = saved;
    return workers;
  }();
  const int requested_inner_workers =
      requested_seed_workers > 1
          ? 1
          : cfg.resolved_threads;

  // Stores and stability monitors per plan: the indexed lane runs one stream
  // per seed worker, the other lanes a fixed number of seeds.
  const auto seeds_for = [&](int seed_workers) -> std::uint64_t {
    return cfg.indexed_evaluations ? static_cast<std::uint64_t>(std::max(1, seed_workers))
                                   : static_cast<std::uint64_t>(std::max(1, cfg.seed_count));
  };
  const std::uint64_t row_payload =
      stern_sat_mul(words, sizeof(std::uint64_t));
  // The shared per-row model (row_store.hpp): the search-store part is
  // charged per live store (shards and the merged store), the post-search
  // part once per merged row.
  const low_weight::RetainedRowCost row_cost = low_weight::retained_row_cost(cols);
  base.row_bytes = row_cost.search_bytes;
  const std::uint64_t post_search_row_bytes = row_cost.post_search_bytes;

  const std::uint64_t stability_per_seed = stability_monitor_enabled(cfg)
      ? stern_sat_mul(stern_sat_add(cols_u64, 1U), 2U * sizeof(std::size_t))
      : 0U;

  // The plan is sized by the merged store's row capacity; each seed store
  // holds its share and an inner window worker its share of that.
  auto fixed_for = [&](int seed_workers, int inner_workers,
                       std::size_t merged_rows,
                       SternMemoryPlan &out) -> std::uint64_t {
    const std::uint64_t seed_count = seeds_for(seed_workers);
    const std::uint64_t seed_workers_u64 =
        static_cast<std::uint64_t>(std::max(1, seed_workers));
    // The scratch a running seed holds: on the epoch lane every stream keeps its own across rounds, waiting or not, so
    // it is charged per stream rather than per worker.
    const std::uint64_t scratch_holders = stream_rounds_configured(cfg) ? seed_count : seed_workers_u64;
    const std::uint64_t inner_workers_u64 =
        static_cast<std::uint64_t>(std::max(1, inner_workers));
    const std::uint64_t active_multiplier =
        inner_workers > 1 ? inner_workers_u64 + 1U : 1U;
    const std::uint64_t merged_capacity =
        std::max<std::uint64_t>(1U, static_cast<std::uint64_t>(merged_rows));
    const std::uint64_t active_capacity =
        std::max<std::uint64_t>(1U, (merged_capacity + seed_count - 1U) / seed_count);
    const std::uint64_t row_capacity =
        std::max<std::uint64_t>(1U, active_capacity / active_multiplier);
    out.stability_bytes = stern_sat_mul(seed_count, stability_per_seed);
    out.worker_row_capacity = static_cast<std::size_t>(row_capacity);
    out.active_seed_row_capacity =
        active_capacity > static_cast<std::uint64_t>(
                              std::numeric_limits<std::size_t>::max())
            ? std::numeric_limits<std::size_t>::max()
            : static_cast<std::size_t>(active_capacity);
    out.merged_row_capacity =
        merged_capacity > static_cast<std::uint64_t>(
                              std::numeric_limits<std::size_t>::max())
            ? std::numeric_limits<std::size_t>::max()
            : static_cast<std::size_t>(merged_capacity);

    // During serial merge the destination vector/hash grows while source
    // vector shells remain live; during an inner window the active seed store
    // coexists with every local shard. Cover the larger phase.
    const std::uint64_t seed_rows = stern_sat_mul(seed_count, active_capacity);
    const std::uint64_t live_rows = stern_sat_add(
        seed_rows,
        std::max(merged_capacity,
                 inner_workers > 1 ? stern_sat_mul(inner_workers_u64, row_capacity) : 0U));
    out.retained_row_store_bytes = stern_sat_mul(live_rows, out.row_bytes);
    // Each live store also owns one map node per occupied weight class.
    const std::uint64_t live_stores = stern_sat_add(
        seed_count + 1U, inner_workers > 1 ? inner_workers_u64 : 0U);
    out.retained_row_store_bytes = stern_sat_add(
        out.retained_row_store_bytes,
        stern_sat_mul(
            stern_sat_mul(live_stores,
                          std::min<std::uint64_t>(cols_u64 + 1U, active_capacity)),
            low_weight::kRetainedClassBytes));

    const std::uint64_t state_count = stern_sat_add(
        seed_count + 1U, inner_workers > 1 ? inner_workers_u64 : 0U);
    out.search_state_bytes = stern_sat_mul(
        state_count, kSternSearchStateAccountingBytes);

    // Per active seed: RREF slab, pivots, permutations/regrouping, free/pivot
    // selectors, two rank-sized window vectors, and CC walk slabs when used.
    std::uint64_t seed_scratch = stern_sat_mul(
        stern_sat_mul(rank_u64, words), sizeof(std::uint64_t));
    seed_scratch = stern_sat_add(
        seed_scratch, stern_sat_mul(rank_u64, sizeof(int)));
    const std::uint64_t ordinary_column_scratch =
        stern_sat_mul(cols_u64, 9U * sizeof(int) + sizeof(unsigned char));
    seed_scratch = stern_sat_add(seed_scratch, ordinary_column_scratch);
    seed_scratch = stern_sat_add(
        seed_scratch, stern_sat_mul(rank_u64, 2U * sizeof(std::uint64_t)));
    if (cc_mode) {
      seed_scratch = stern_sat_add(
          seed_scratch,
          stern_sat_mul(stern_sat_mul(rank_u64, words),
                        sizeof(std::uint64_t)));
      seed_scratch = stern_sat_add(
          seed_scratch, stern_sat_mul(cols_u64, 9U * sizeof(int)));
      seed_scratch = stern_sat_add(
          seed_scratch,
          (rank_u64 > 0U && rank_u64 <= 64U)
              ? stern_sat_mul(cols_u64, sizeof(std::uint64_t))
              : 0U);
      seed_scratch = stern_sat_add(
          seed_scratch, 2U * 64U * sizeof(std::uint64_t));
    }
    out.rref_seed_scratch_bytes =
        stern_sat_mul(scratch_holders, seed_scratch);

    out.bucket_slab_bytes = 0U;
    out.subset_plan_bytes = 0U;
    if (matching_active) {
      std::uint64_t bucket_per_seed = stern_sat_mul(
          out.left_entries,
          static_cast<std::uint64_t>(sizeof(std::uint64_t) +
                                     sizeof(std::uint32_t) +
                                     sizeof(SternLeftSubsetRef)));
      if (out.dense_bucket) {
        const std::uint64_t bucket_count =
            1ULL << static_cast<unsigned int>(out.effective_window);
        bucket_per_seed = stern_sat_add(
            bucket_per_seed,
            stern_sat_mul(bucket_count, 2U * sizeof(std::uint32_t)));
      } else {
        bucket_per_seed = stern_sat_add(
            bucket_per_seed,
            stern_sat_mul(out.left_entries, sizeof(std::uint32_t)));
      }
      // The evaluation slab reserves left indices even when a cached subset
      // plan owns an identical index list.
      bucket_per_seed = stern_sat_add(
          bucket_per_seed,
          stern_sat_mul(
              stern_sat_mul(out.left_entries,
                            static_cast<std::uint64_t>(std::max(1, cfg.p1))),
              sizeof(std::uint32_t)));
      const std::uint64_t eval_row_payload =
          (pair_basis_bytes > 0U && !cc_mode)
              ? stern_sat_mul(
                    2U * static_cast<std::uint64_t>(native_common::packed_word_count(cols / 3U)),
                    sizeof(std::uint64_t))
              : row_payload;
      const std::uint64_t row_slab_limit =
          (8ULL * 1024ULL * 1024ULL) /
          std::max<std::uint64_t>(sizeof(std::uint64_t), eval_row_payload);
      const bool left_rows_cached =
          cfg.p1 <= 1 || (cfg.p1 == 2 && out.left_entries <= row_slab_limit);
      if (left_rows_cached) {
        bucket_per_seed = stern_sat_add(
            bucket_per_seed,
            stern_sat_mul(out.left_entries, eval_row_payload));
      }
      bucket_per_seed = stern_sat_add(
          bucket_per_seed,
          stern_sat_mul(rank_u64, 2U * sizeof(std::uint64_t)));
      const std::uint64_t right_scratch = stern_sat_add(
          stern_sat_mul(3U, row_payload),
          stern_sat_mul(static_cast<std::uint64_t>(std::max(1, cfg.p2)),
                        sizeof(std::size_t)));
      bucket_per_seed = stern_sat_add(
          bucket_per_seed,
          stern_sat_mul(inner_workers_u64, right_scratch));
      out.bucket_slab_bytes =
          stern_sat_mul(scratch_holders, bucket_per_seed);

      std::uint64_t cached_per_seed = 0U;
      if (cfg.p1 > 2 &&
          out.left_entries <= kSternSubsetPlanCacheMaxEntries) {
        cached_per_seed = stern_sat_add(
            cached_per_seed,
            stern_sat_mul(out.left_entries,
                          sizeof(SternLeftSubsetRef) +
                              static_cast<std::uint64_t>(cfg.p1) *
                                  sizeof(std::uint32_t)));
      }
      if (cfg.p2 > 2 &&
          out.right_entries <= kSternSubsetPlanCacheMaxEntries) {
        cached_per_seed = stern_sat_add(
            cached_per_seed,
            stern_sat_mul(out.right_entries,
                          sizeof(SternLeftSubsetRef) +
                              static_cast<std::uint64_t>(cfg.p2) *
                                  sizeof(std::uint32_t)));
      }
      out.subset_plan_bytes =
          stern_sat_mul(scratch_holders, cached_per_seed);
    }
    if (rigorous_per_worker > 0U) {
      out.bucket_slab_bytes = stern_sat_add(
          out.bucket_slab_bytes, stern_sat_mul(scratch_holders, rigorous_per_worker));
    }
    if (rigorous_tracker_bytes > 0U) {
      out.search_state_bytes = stern_sat_add(out.search_state_bytes, rigorous_tracker_bytes);
    }

    const std::uint64_t class_bound = std::min<std::uint64_t>(
        cols_u64 + 1U, std::max<std::uint64_t>(1U, active_capacity));
    out.timeline_bytes = 0U;
    if (cfg.planned_timeline_enabled) {
      // Compact shared timeline representation: two packed rank trackers per
      // seed, sparse class maps, and at most 128 sparse absolute-delta samples.
      const std::uint64_t rank_tracker = stern_sat_add(
          stern_sat_mul(cols_u64, sizeof(int)),
          stern_sat_mul(stern_sat_mul(rank_u64 + 1U, words),
                        sizeof(std::uint64_t)));
      const std::uint64_t timeline_cpp_sparse = stern_sat_add(
          stern_sat_mul(class_bound, 3U * 64U),
          stern_sat_mul(stern_sat_mul(class_bound, 128U),
                        32U));
      out.timeline_bytes = stern_sat_mul(
          seed_count,
          stern_sat_add(stern_sat_mul(2U, rank_tracker),
                        timeline_cpp_sparse));
    }

    // `write_payload_json` serializes each bounded timeline while native
    // rows/input are live.  C++17 ostringstream::str() can briefly own the
    // stream buffer and a copied string; json.loads later owns that string,
    // parsed dict/list shells and all cumulative class-count entries while
    // the returned packed rows remain live.  Account the larger phase with a
    // fixed payload allowance plus 512 bytes per possible cumulative Python
    // entry/sample. This is separate from the compact C++ timeline above so
    // binding serialization cannot hide inside an implementation-size guess.
    const std::uint64_t timeline_payload_entries =
        cfg.planned_timeline_enabled
            ? stern_sat_mul(seed_count, stern_sat_mul(class_bound, 128U))
            : 0U;
    const std::uint64_t timeline_sample_shells =
        cfg.planned_timeline_enabled
            ? stern_sat_mul(seed_count, 128U)
            : 0U;
    const std::uint64_t timeline_first_entries =
        cfg.planned_timeline_enabled
            ? stern_sat_mul(seed_count, class_bound)
            : 0U;
    out.payload_serialization_bytes = stern_sat_add(
        128U * 1024U,
        stern_sat_add(
            stern_sat_mul(timeline_payload_entries, 512U),
            stern_sat_add(
                stern_sat_mul(timeline_sample_shells, 512U),
                stern_sat_mul(timeline_first_entries, 256U))));

    // Exit-time exact rank-frontier probing and class filtering run while the
    // retained store and timeline trackers are still live. Account the packed
    // pivot slab/work/order plus the move-keyed sort shells and two dense
    // summary histograms.
    const std::uint64_t frontier_rank = std::min<std::uint64_t>(
        rank_u64, merged_capacity);
    const std::uint64_t rank_frontier = stern_sat_add(
        stern_sat_mul(merged_capacity,
                      sizeof(int) + sizeof(std::size_t)),
        stern_sat_add(
            stern_sat_mul(stern_sat_mul(frontier_rank, words),
                          sizeof(std::uint64_t)),
            stern_sat_add(stern_sat_mul(words * 64U, sizeof(int)),
                          row_payload)));
    const std::uint64_t filter_and_summary = stern_sat_add(
        stern_sat_mul(merged_capacity, 64U),
        stern_sat_mul(cols_u64 + 1U, 2U * sizeof(std::size_t)));
    out.rank_frontier_drain_bytes =
        stern_sat_add(rank_frontier, filter_and_summary);

    out.result_transport_bytes = 0U;
    if (cfg.result_transport == 1) {
      out.result_transport_bytes =
          stern_sat_mul(merged_capacity, row_payload);
    }
    out.post_search_bytes = stern_sat_mul(merged_capacity, post_search_row_bytes);

    std::uint64_t total = out.input_basis_bytes;
    total = stern_sat_add(total, out.search_state_bytes);
    total = stern_sat_add(total, out.rref_seed_scratch_bytes);
    total = stern_sat_add(total, out.subset_plan_bytes);
    total = stern_sat_add(total, out.bucket_slab_bytes);
    total = stern_sat_add(total, out.retained_row_store_bytes);
    total = stern_sat_add(total, out.stability_bytes);
    total = stern_sat_add(total, out.timeline_bytes);
    total = stern_sat_add(total, out.payload_serialization_bytes);
    total = stern_sat_add(total, out.rank_frontier_drain_bytes);
    total = stern_sat_add(total, out.result_transport_bytes);
    total = stern_sat_add(total, out.post_search_bytes);
    return total;
  };

  const std::size_t required_rows =
      cfg.include_basis_rows && rank > 0U
          ? std::max<std::size_t>(1U, input_rows)
          : 1U;
  // The merged store's capacity and eviction guard depend on neither the
  // worker count nor the transport, so a search stops and evicts at the same
  // rows on every thread count. An explicit guard is the eviction point as
  // given, with an eighth more capacity behind it; otherwise the capacity is
  // the reference capacity (`reference_row_capacity`) of seed workers
  // returning packed rows (or the actual transport, if that costs more), and
  // the guard sits an eighth below it.
  // The worker count is then the largest that fits beside that capacity.
  const std::size_t explicit_rows =
      cfg.memory_guard_rows > 0U ? cfg.memory_guard_rows + cfg.memory_guard_rows / 8U : 0U;
  SternMemoryPlan chosen = base;
  bool found = false;
  std::size_t merged_rows = std::max(required_rows, explicit_rows);
  std::size_t guard_rows = cfg.memory_guard_rows;
  if (base.budget_bytes == 0U) {
    chosen.seed_workers = requested_seed_workers;
    chosen.inner_workers = requested_inner_workers;
    chosen.total_bytes = fixed_for(
        chosen.seed_workers, chosen.inner_workers, merged_rows, chosen);
    chosen.saturated = chosen.total_bytes == kSternMemorySaturated;
    chosen.feasible = true;
    chosen.worker_row_capacity = 0U;
    chosen.active_seed_row_capacity = 0U;
    chosen.merged_row_capacity = 0U;
    found = true;
  } else {
    const std::size_t budget_row_bound = static_cast<std::size_t>(std::min<std::uint64_t>(
        base.budget_bytes / std::max<std::uint64_t>(1U, base.row_bytes),
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())));
    const std::size_t desired_rows =
        std::max(required_rows, explicit_rows > 0U ? explicit_rows : budget_row_bound);
    // The reference merged capacity (`reference_row_capacity`), or 0 if
    // not even one seed worker fits.
    const auto largest_rows = [&](const SternMemoryPlan &plan_base) -> std::size_t {
      const auto fits = [&](int workers, std::uint64_t budget) {
        SternMemoryPlan probe = plan_base;
        return fixed_for(workers, 1, required_rows, probe) <= budget;
      };
      const auto rows_for = [&](int workers, std::uint64_t budget) -> std::uint64_t {
        if (!fits(workers, budget)) {
          return 0U;
        }
        std::size_t low = required_rows;
        std::size_t high = desired_rows;
        while (low < high) {
          const std::size_t midpoint = low + (high - low + 1U) / 2U;
          SternMemoryPlan probe = plan_base;
          if (fixed_for(workers, 1, midpoint, probe) <= budget) {
            low = midpoint;
          } else {
            high = midpoint - 1U;
          }
        }
        return low;
      };
      return static_cast<std::size_t>(low_weight::reference_row_capacity(rows_for, fits, base.budget_bytes));
    };
    const int saved_transport = cfg.result_transport;
    cfg.result_transport = 1;
    SternMemoryPlan packed_base = base;
    packed_base.input_basis_bytes = stern_sat_add(dense_input, basis_work);
    const std::size_t packed_rows = largest_rows(packed_base);
    cfg.result_transport = saved_transport;
    const std::size_t actual_rows = largest_rows(base);
    // A transport the packed return cannot serve at all keeps its own size.
    merged_rows = packed_rows > 0U ? std::min(packed_rows, actual_rows) : actual_rows;
    if (merged_rows > 0U) {
      const std::size_t evict_at = std::max<std::size_t>(1U, merged_rows - merged_rows / 8U);
      if (explicit_rows == 0U || merged_rows < explicit_rows) {
        guard_rows = guard_rows == 0U ? evict_at : std::min(guard_rows, evict_at);
      }
      const int max_seed_workers =
          cfg.rigorous_max_workers > 0
              ? std::min(requested_seed_workers, cfg.rigorous_max_workers)
              : requested_seed_workers;
      for (int seed_workers = max_seed_workers;
           seed_workers >= 1 && !found; --seed_workers) {
        const int inner_max =
            seed_workers > 1
                ? 1
                : cfg.resolved_threads;
        for (int inner_workers = inner_max;
             inner_workers >= 1 && !found; --inner_workers) {
          SternMemoryPlan probe = base;
          const std::uint64_t total = fixed_for(seed_workers, inner_workers, merged_rows, probe);
          if (total <= base.budget_bytes) {
            chosen = probe;
            chosen.seed_workers = seed_workers;
            chosen.inner_workers = inner_workers;
            chosen.total_bytes = total;
            chosen.feasible = true;
            chosen.saturated = total == kSternMemorySaturated;
            found = true;
          }
        }
      }
    }
  }

  if (!found) {
    chosen = base;
    chosen.feasible = false;
    chosen.saturated = true;
    chosen.total_bytes = kSternMemorySaturated;
    std::ostringstream message;
    message << "Stern native live-set plan exceeds memory budget before "
               "worker launch: even the serial minimum row capacity "
            << required_rows << " does not fit in "
            << base.budget_bytes << " bytes; reduce p1/p2/window, seeds, "
               "iterations, input size, or raise "
               "memory_budget_mb";
    chosen.refusal = message.str();
    return chosen;
  }

  chosen.concurrency_reduced =
      chosen.seed_workers != requested_seed_workers ||
      chosen.inner_workers != requested_inner_workers;
  cfg.planned_seed_workers = chosen.seed_workers;
  cfg.planned_inner_workers = chosen.inner_workers;
  cfg.planned_worker_row_capacity = chosen.worker_row_capacity;
  cfg.planned_active_seed_row_capacity = chosen.active_seed_row_capacity;
  cfg.planned_merged_row_capacity = chosen.merged_row_capacity;
  cfg.planned_merged_guard_rows = guard_rows;
  return chosen;
}

static native_common::DenseBinaryMatrixDimensions
read_stern_matrix_dimensions(
    const std::string &path,
    std::uint64_t memory_budget_bytes) {
  return native_common::read_dense_binary_matrix_file_dimensions(
      path, true,
      native_common::matrix_text_line_limit_for_budget(
          memory_budget_bytes));
}

static void admit_stern_dimensions_before_allocation(
    const SternConfig &cfg,
    std::size_t rows,
    std::size_t cols) {
  if (rows == 0U || cols == 0U) {
    throw std::invalid_argument("Stern matrix must have positive dimensions");
  }
  if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "Stern matrix dimensions exceed the signed-int permutation/pivot "
        "index limit");
  }
  if (cfg.tb > 1 &&
      cols % static_cast<std::size_t>(cfg.tb) != 0U) {
    std::ostringstream message;
    message << "Stern matrix column count " << cols
            << " must be divisible by tb=" << cfg.tb;
    throw std::invalid_argument(message.str());
  }
  const std::size_t search_cols =
      (cfg.tb == 2 && cols > 0U && cols % 2U == 0U)
          ? (cols / 2U <= static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3U
                 ? (cols / 2U) * 3U
                 : throw std::invalid_argument(
                       "Stern tb=2 tripled-lift column count exceeds the signed-int permutation/pivot index limit"))
          : cols;
  const std::uint64_t rows_u64 = static_cast<std::uint64_t>(rows);
  const std::uint64_t cols_u64 = static_cast<std::uint64_t>(cols);
  const std::uint64_t words = static_cast<std::uint64_t>(
      native_common::packed_word_count(search_cols));
  const std::uint64_t orig_words = static_cast<std::uint64_t>(
      native_common::packed_word_count(cols));
  const std::uint64_t dense = stern_sat_mul(rows_u64, cols_u64);
  const std::uint64_t packed = stern_sat_mul(
      stern_sat_mul(rows_u64, words), sizeof(std::uint64_t));
  const std::uint64_t orig_packed = stern_sat_mul(
      stern_sat_mul(rows_u64, orig_words), sizeof(std::uint64_t));
  // Bindings retain the dense caller owner throughout RREF; on tb==2, the 2q
  // input/basis coexist with the 3q lifted input/basis (`2 * orig_packed + 2 * packed`).
  const std::uint64_t packed_rref_peak =
      search_cols != cols
          ? stern_sat_mul(2U, stern_sat_add(orig_packed, packed))
          : stern_sat_mul(3U, packed);
  const std::uint64_t caller_live =
      cfg.caller_input_bytes > 0U ? cfg.caller_input_bytes : (cfg.input_dense_source_live ? dense : 0U);
  const std::uint64_t minimum_input = caller_live > 0U
      ? stern_sat_add(caller_live, packed_rref_peak)
      : std::max(
            {packed_rref_peak,
             cfg.input_scan_scratch_bytes,
             stern_sat_add(packed, cfg.input_decode_scratch_bytes)});
  std::uint64_t minimum = minimum_input;
  minimum = stern_sat_add(
      minimum,
      stern_sat_mul(
          static_cast<std::uint64_t>(std::max(1, cfg.seed_count)) + 1U,
          kSternSearchStateAccountingBytes));
  if (cfg.resolved_memory_budget_bytes > 0U &&
      minimum > cfg.resolved_memory_budget_bytes) {
    std::ostringstream message;
    message << "Stern matrix dimensions require at least " << minimum
            << " bytes for input/RREF admission, exceeding the resolved "
               "memory budget of "
            << cfg.resolved_memory_budget_bytes
            << " bytes before matrix copy or elimination";
    throw std::invalid_argument(message.str());
  }
}

static void write_native_params_json(std::ostream &out, const SternConfig &cfg) {
  // The configuration this process actually ran with, echoed from the parsed
  // native config itself. This is the only params record a caller may treat
  // as applied evidence; wrapper-side merges are request bookkeeping.
  out << ",\"native_params\":{"
      << "\"iterCount\":" << cfg.iter_count
      << ",\"nThreads\":" << cfg.threads
      << ",\"maxVectors\":" << cfg.max_vectors
      << ",\"uniqueTarget\":" << cfg.unique_target
      << ",\"uniqueTargetWeight\":" << cfg.unique_target_weight
      << ",\"saturationTarget\":" << cfg.saturation_target
      << ",\"saturationMinHits\":" << cfg.saturation_min_hits
      << ",\"windowedHits\":" << (cfg.windowed_hits ? "true" : "false")
      << ",\"memoryBudgetMb\":" << cfg.memory_budget_mb
      << ",\"memoryBudgetBytes\":" << cfg.resolved_memory_budget_bytes
      << ",\"unsafeUnboundedMemory\":"
      << (cfg.unsafe_unbounded_memory ? 1 : 0)
      << ",\"memoryGuardRows\":" << cfg.memory_guard_rows
      << ",\"lowWeightClassCount\":" << cfg.low_weight_class_count
      << ",\"tb\":" << cfg.tb
      << ",\"p1\":" << cfg.p1
      << ",\"p2\":" << cfg.p2
      << ",\"window\":" << cfg.window
      << ",\"windowsPerEval\":" << cfg.windows_per_eval
      << ",\"adaptiveWindow\":" << (cfg.adaptive_window ? 1 : 0)
      << ",\"windowTargetMatches\":" << cfg.window_target_matches
      // The feasibility-guard request as this process parsed it. The `params`
      // block also carries it, but on the binding lane the Python wrapper
      // overwrites `params` with its own resolved request before a caller sees
      // it. The bound the engine applied is `stern_feasibility_bound_applied`.
      << ",\"pqFeasibilityBound\":" << cfg.pq_feasibility_bound
      << ",\"unsafeUnboundedWork\":" << (cfg.unsafe_unbounded_work ? 1 : 0)
      << ",\"pruneByBest\":" << (cfg.prune_by_best ? 1 : 0)
      << ",\"weightFloor\":" << cfg.weight_floor
      << ",\"weightCeiling\":" << cfg.weight_ceiling
      << ",\"stableCw\":" << (cfg.stable_cw ? 1 : 0)
      << ",\"includeBasisRows\":" << (cfg.include_basis_rows ? 1 : 0)
      << ",\"stabTrials\":" << cfg.stab_trials
      << ",\"stabTarget\":" << cfg.stab_target
      << ",\"ccConfirmationBatches\":" << cfg.cc_confirmation_batches
      << ",\"ccRestartInterval\":" << cfg.cc_restart_interval
      << ",\"lowWeightTimeoutSec\":" << cfg.low_weight_timeout_sec
      << ",\"seedCount\":" << cfg.seed_count
      << ",\"rankAwareExit\":" << (cfg.rank_aware_exit ? 1 : 0)
      << "}";
}

// Refine this engine's capacity terminal, exactly as random-GE refines
// `vector-cap`. `memory-budget` is emitted for every retained-store capacity
// refusal and says nothing about the emitted result, so the terminal alone
// cannot separate a run whose answer the capacity cut short from one whose
// store filled only after the objective had already been met. The vocabulary
// is deliberately the one random-GE publishes: `low_weight_stop_detail` is a
// low-weight payload field, not a per-engine one, and a consumer must not need
// an engine-keyed string table to read it. At the rank-frontier objective
// (`low_weight_class_count == 0`) the emitted classes are complete for what was
// asked whenever they still span the input rank -- the capacity refused
// surplus rows inside classes the answer already contains, not the answer. Any
// positive class limit asks for class closure instead, which a capacity
// refusal can always have cut into, so it never qualifies. Neither value
// certifies minimality: a lighter class could still have appeared later, and
// `completion_exact` remains the closure evidence.
//
// The span is measured here rather than read off `row_store.rank_frontier_weight`
// because the live rank frontier can be explicitly disabled. Such a run must
// not be reported as truncated merely because no watermark was tracked.
// The measurement is paid only on the capacity terminal.
//
// Every other terminal needs no refinement and reports `not-applicable`, so the
// field is present on every Stern payload from both transports -- this emitter
// is the single owner of both -- just as it is on every random-GE payload.
static std::string stern_low_weight_stop_detail(const SternConfig &cfg,
                                                const Matrix &basis,
                                                const SearchState &state) {
  if (state.stop_reason != "memory-budget") {
    return "not-applicable";
  }
  const low_weight_native::PackedRows &rows = state.final_rows;
  if (cfg.low_weight_class_count != 0) {
    return "accumulation-cap-truncated";
  }
  const auto feed_rows = [&](auto &&sink) {
    for (std::size_t index = 0U; index < rows.size(); ++index) {
      if (sink(rows.row(index), 0)) {
        return;
      }
    }
  };
  const bool spans_input_rank =
      low_weight::gf2_rank_scan(rows.words, static_cast<int>(basis.rows), feed_rows).first >=
      static_cast<int>(basis.rows);
  return spans_input_rank ? "rank-frontier-saturated"
                          : "accumulation-cap-truncated";
}

// The stern_memory_plan_* fields of a feasible or refused plan, shared by the
// search payload and the standalone memory-plan payload.
static void write_stern_memory_plan_json(std::ostream &out,
                                         const SternConfig &cfg,
                                         const SternMemoryPlan &plan) {
  out << ",\"stern_memory_plan_feasible\":"
      << (plan.feasible ? "true" : "false")
      << ",\"stern_memory_plan_saturated\":"
      << (plan.saturated ? "true" : "false")
      << ",\"stern_memory_plan_total_bytes\":"
      << plan.total_bytes
      << ",\"stern_memory_plan_input_basis_bytes\":"
      << plan.input_basis_bytes
      << ",\"stern_memory_plan_search_state_bytes\":"
      << plan.search_state_bytes
      << ",\"stern_memory_plan_rref_seed_scratch_bytes\":"
      << plan.rref_seed_scratch_bytes
      << ",\"stern_memory_plan_subset_plan_bytes\":"
      << plan.subset_plan_bytes
      << ",\"stern_memory_plan_bucket_slab_bytes\":"
      << plan.bucket_slab_bytes
      << ",\"stern_memory_plan_retained_row_store_bytes\":"
      << plan.retained_row_store_bytes
      << ",\"stern_memory_plan_stability_bytes\":"
      << plan.stability_bytes
      << ",\"stern_memory_plan_timeline_enabled\":"
      << (cfg.planned_timeline_enabled ? "true" : "false")
      << ",\"stern_memory_plan_timeline_bytes\":"
      << plan.timeline_bytes
      << ",\"stern_memory_plan_payload_serialization_bytes\":"
      << plan.payload_serialization_bytes
      << ",\"stern_memory_plan_rank_frontier_drain_bytes\":"
      << plan.rank_frontier_drain_bytes
      << ",\"stern_memory_plan_result_transport_bytes\":"
      << plan.result_transport_bytes
      << ",\"stern_memory_plan_post_search_bytes\":"
      << plan.post_search_bytes
      << ",\"stern_memory_plan_left_entries\":"
      << plan.left_entries
      << ",\"stern_memory_plan_right_entries\":"
      << plan.right_entries
      << ",\"stern_memory_plan_effective_window\":"
      << plan.effective_window
      << ",\"stern_memory_plan_dense_bucket\":"
      << (plan.dense_bucket ? "true" : "false")
      << ",\"stern_memory_plan_worker_row_capacity\":"
      << plan.worker_row_capacity
      << ",\"stern_memory_plan_active_seed_row_capacity\":"
      << plan.active_seed_row_capacity
      << ",\"stern_memory_plan_merged_row_capacity\":"
      << plan.merged_row_capacity
      << ",\"stern_memory_plan_seed_workers\":"
      << plan.seed_workers
      << ",\"stern_memory_plan_inner_workers\":"
      << plan.inner_workers
      << ",\"stern_memory_plan_concurrency_reduced\":"
      << (plan.concurrency_reduced ? "true" : "false");
}

// The rigorous sampler's disclosure: the trial shape, the credited trials and the miss-probability bound over the
// classes up to the returned rows' rank frontier, with each weight's terms.
static void write_rigorous_bound_json(std::ostream &out, const SternConfig &cfg, const SearchState &state) {
  if (!cfg.rigorous_tracker) {
    out << "null";
    return;
  }
  const low_weight::RigorousPlan &plan = cfg.rigorous_plan;
  const auto summary = cfg.rigorous_tracker->summary(state.rigorous_frontier);
  const bool valid = state.rigorous_invalid.empty();
  const auto num = [&](long double value) {
    const double v = static_cast<double>(value);
    if (std::isfinite(v)) {
      out << v;
    } else {
      out << "null";
    }
  };
  const long double ln10 = std::log(10.0L);
  const std::streamsize precision = out.precision(17);
  out << "{\"sampler\":\"" << (plan.sampler == low_weight::RigorousSampler::Ge ? "ge" : "stern") << "\""
      << ",\"cc_walk\":" << (cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud ? "true" : "false")
      << ",\"coordinates\":" << plan.n << ",\"tripled\":" << (plan.tripled ? "true" : "false")
      << ",\"rank\":" << plan.rank << ",\"s1\":" << plan.shape.s1 << ",\"s2\":" << plan.shape.s2
      << ",\"window\":" << plan.shape.l << ",\"p1\":" << plan.shape.p1 << ",\"p2\":" << plan.shape.p2
      << ",\"deficiency_cap\":" << plan.deficiency_cap << ",\"tally_weight\":" << plan.tally_weight
      << ",\"credited_trials\":" << summary.credited << ",\"completed_trials\":" << summary.completed
      << ",\"capped_trials\":" << summary.capped << ",\"max_deficiency\":" << summary.max_deficiency
      << ",\"deficiency_histogram\":[";
  for (std::size_t i = 0U; i < summary.deficiency_hist.size(); ++i) {
    out << (i ? "," : "") << summary.deficiency_hist[i];
  }
  out << "],\"frontier_weight\":" << summary.frontier << ",\"valid\":" << (valid ? "true" : "false")
      << ",\"invalid_reason\":";
  if (valid) {
    out << "null";
  } else {
    out << "\"" << state.rigorous_invalid << "\"";
  }
  out << ",\"miss_probability_bound\":";
  num(valid ? summary.bound : 1.0L);
  out << ",\"bound_sum\":";
  num(summary.sum);
  out << ",\"bound_slack\":";
  num(summary.slack);
  out << ",\"capped_rate_upper\":";
  num(summary.pi_upper);
  out << ",\"data_slack\":" << cfg.bound_data_slack << ",\"checkpoints\":" << summary.checkpoints
      << ",\"target\":" << cfg.bound_target << ",\"stop\":" << (cfg.bound_stop ? "true" : "false")
      << ",\"target_reached\":" << (summary.reached && valid ? "true" : "false")
      << ",\"target_reached_trials\":" << summary.reached_trials << ",\"target_reached_sec\":";
  num(summary.reached_sec);
  out << ",\"weights\":[";
  bool first = true;
  for (std::size_t w = 1U; w < summary.q.size() && static_cast<int>(w) <= summary.frontier; ++w) {
    out << (first ? "" : ",") << "{\"weight\":" << w << ",\"q\":";
    first = false;
    num(summary.q[w]);
    out << ",\"log10_count_cap\":";
    num(summary.log_cap[w] / ln10);
    // The data-driven count bound: null when none holds yet, 0 when the class is empty on the confidence event.
    out << ",\"data_count_bound\":";
    if (summary.log_data[w] == -std::numeric_limits<long double>::infinity()) {
      out << 0;
    } else {
      num(std::exp(summary.log_data[w]));
    }
    out << ",\"detections\":" << summary.tally[w] << "}";
  }
  out << "]}";
  out.precision(precision);
}

static void write_payload_json(
    std::ostream &out,
    const SternConfig &cfg,
    const Matrix &input,
    const Matrix &basis,
    const SearchState &state,
    const low_weight::RowRetentionResult &retention,
    const low_weight::WeightSummary &weights,
    const SternFeasibilityEstimate &feasibility,
    const SternMemoryPlan &memory_plan,
    bool timed_out,
    const codeword_store::StoreWriteResult *store = nullptr,
    const std::string &store_path = {}) {
  // Single owner of the Stern payload, called by both transports. The only
  // difference between the transports is the store block, which the CLI cannot
  // produce because it has no store flag: it writes its rows as text instead.
  //
  // The capacity refinement is resolved before the first byte is written: it
  // is the one field here whose value is computed rather than read, so a
  // failure inside it must not be able to leave a half-written payload on the
  // stream.
  const std::string stop_detail =
      stern_low_weight_stop_detail(cfg, basis, state);
  // The histogram bound is the lightest returned class. Retention always keeps
  // the lightest class, and every worker's cap (its classes, its rank frontier,
  // the ceiling) stays at or above it, so rows up to it were counted whatever
  // the scheduling, row limit or memory guard; heavier entries can depend on
  // them and are dropped.
  const int occurrence_exact_to = static_cast<int>(
      std::min<std::size_t>(input.cols, static_cast<std::size_t>(std::max(0, weights.min_weight))));
  std::vector<std::size_t> occurrence_counts = state.occurrence_weight_counts;
  occurrence_counts.resize(input.cols + 1U, 0U);
  for (std::size_t weight = static_cast<std::size_t>(occurrence_exact_to) + 1U; weight < occurrence_counts.size();
       ++weight) {
    occurrence_counts[weight] = 0U;
  }
  // A rigorous trial counts what it emits (candidate_generated_rows); the rank-rows-per-evaluation baseline
  // describes the greedy elimination only.
  const std::uint64_t trial_generated_rows =
      static_cast<std::uint64_t>(input.rows) +
      static_cast<std::uint64_t>(basis.rows) *
          (!cfg.rigorous() ? state.evaluations
                           // Stern+CC walk steps still return the walk's single-row baseline.
                           : (cfg.rigorous_plan.sampler == low_weight::RigorousSampler::Stern ? state.cc_walk_evaluations
                                                                                               : 0U));
  const std::uint64_t seed_rows_replayed =
      state.seed_rows_offered > input.rows
          ? state.seed_rows_offered - static_cast<std::uint64_t>(input.rows)
          : 0U;
  const std::uint64_t generated_rows =
      trial_generated_rows + seed_rows_replayed + state.candidate_generated_rows;
  // Stern skips some collisions before weighing them, by a scheduling-dependent
  // retention cap, so "0" totals the listed entries rather than every collision.
  occurrence_counts[0] = 0U;
  for (std::size_t weight = 1U; weight < occurrence_counts.size(); ++weight) {
    occurrence_counts[0] += occurrence_counts[weight];
  }
  // The reported coupon estimates come from the last check's classes, computed once here.
  const low_weight::CouponReport coupon = std::isfinite(state.incomplete_estimate) && state.incomplete_estimate >= 0.0
                                              ? low_weight::coupon_report(state.saturation_classes)
                                              : low_weight::CouponReport{};
  out.precision(17);
  out << "{\"status\":\"ok\",\"method\":\"autkit-stern-ge-cpp\""
      << ",\"backend\":\"autkit-cpp\",\"search_matrix\":\"rowspace-generator\""
      << ",\"rows_h\":" << input.rows << ",\"cols\":" << input.cols
      << ",\"tb\":" << cfg.tb;
  out << ",\"lw_search_representation\":\""
      << low_weight::raw_search_representation(cfg.tb)
      << "\"";
  if (cfg.tb == 2 && input.cols > 0U && (input.cols % 2U) == 0U) {
    out << ",\"lw_internal_search_representation\":\"tripled-isometry\"";
  }
  write_native_params_json(out, cfg);
  out << ",\"stern_memory_budget_requested_mb\":"
      << cfg.memory_budget_mb
      << ",\"stern_memory_budget_bytes\":"
      << memory_plan.budget_bytes
      << ",\"stern_memory_budget_defaulted\":"
      << (cfg.memory_budget_defaulted ? "true" : "false")
      << ",\"stern_memory_budget_unbounded\":"
      << (memory_plan.budget_bytes == 0U ? "true" : "false")
      << ",\"stern_memory_unsafe_override_requested\":"
      << (cfg.unsafe_unbounded_memory ? "true" : "false");
  write_stern_memory_plan_json(out, cfg, memory_plan);
  out << ",\"input_rank\":" << basis.rows
      << ",\"generated_rows\":" << generated_rows
  << ",\"trial_generated_rows\":" << trial_generated_rows
  << ",\"seed_rows_replayed\":" << seed_rows_replayed
  << ",\"candidate_generated_rows\":" << state.candidate_generated_rows
  << ",\"occurrence_weight_counts\":";
  out << "{";
  bool first_occurrence_class = true;
  for (std::size_t weight = 0U; weight < occurrence_counts.size(); ++weight) {
    if (occurrence_counts[weight] == 0U) {
      continue;
    }
    if (!first_occurrence_class) {
      out << ",";
    }
    first_occurrence_class = false;
    out << "\"" << weight << "\":" << occurrence_counts[weight];
  }
  out << "}";
  out << ",\"occurrence_weight_counts_exact_to\":" << occurrence_exact_to;
  out << ",\"occurrence_weight_count_metric\":\""
      << (cfg.tb > 1 ? "block-support" : "hamming") << "\""
      << ",\"rows_v\":" << state.final_rows.size()
      << ",\"candidate_rows\":" << state.candidate_rows
      << ",\"native_duplicate_rows\":" << state.row_store.duplicate_rows
      << ",\"native_best_permutation_rows\":" << state.row_store.rows_seen_before_prune
      << ",\"native_stream_retention_enabled\":" << (state.row_store.enabled ? "true" : "false")
      << ",\"native_stream_pruned_rows\":" << state.row_store.pruned_rows
      << ",\"native_stream_rows_seen_before_prune\":" << state.row_store.rows_seen_before_prune
      << ",\"native_stream_max_rows_held\":" << state.row_store.max_rows_held
      << ",\"native_row_store_memory_guard_rows\":"
      << state.row_store.memory_guard_rows
      << ",\"native_row_store_guard_pruned_rows\":"
      << state.row_store.guard_pruned_rows
      << ",\"rank_frontier_weight\":" << state.row_store.rank_frontier_weight
      << ",\"native_rank_frontier_checks\":" << state.row_store.rank_frontier_checks
      << ",\"search_driver\":\"random-trial\""
      << ",\"low_weight_trials_done\":" << state.evaluations
      << ",\"stern_best_weight_trial_count\":" << state.best_weight_trial_count
      << ",\"low_weight_stability_enabled\":" << (stable_cw_enabled(cfg) ? "true" : "false")
      << ",\"low_weight_batches_done\":" << state.batches_done
      << ",\"low_weight_stable_batches\":" << state.stable_batches
      << ",\"low_weight_stop_reason\":\"" << json_escape(state.stop_reason) << "\""
      << ",\"low_weight_stop_detail\":\"" << json_escape(stop_detail) << "\""
      << ",\"low_weight_timeout_sec\":" << cfg.low_weight_timeout_sec
      << ",\"low_weight_timeout_scope\":\"native-search-including-seed-setup\""
      << ",\"native_search_sec\":" << state.native_search_sec
      << ",\"native_drain_sec\":" << state.native_drain_sec
      << ",\"incomplete_estimate\":" << (std::isfinite(state.incomplete_estimate) ? state.incomplete_estimate : -1.0)
      << ",\"coupon_estimate\":" << coupon.coupon
      << ",\"low_weight_rows_below_min_hits\":" << state.rows_below_min_hits
      << ",\"windowed_hits\":" << (state.row_store.windowed_hits ? "true" : "false")
      << ",\"stern_rounds\":" << state.stern_rounds
      << ",\"stern_round_idle_share\":" << state.stern_round_idle_share
      << ",\"saturation_classes\":" << low_weight::saturation_classes_json(state.saturation_classes)
      << ",\"missing_estimate\":" << coupon.missing
      << ",\"sampler_bound\":";
  write_rigorous_bound_json(out, cfg, state);
  out
      << ",\"unique_target_reached_sec\":" << state.unique_target_reached_sec
      << ",\"unique_target_reached_evaluations\":" << state.unique_target_reached_evaluations
      << ",\"native_timing_complete\":true"
      << ",\"deadline_exceeded\":false"
      << ",\"result_truncated\":"
      << (timed_out || state.memory_capacity_reached ? "true" : "false");
  if (timed_out) {
    // The cutoff stopped the search; every row it kept was finalized.
    out << ",\"low_weight_timeout_status\":\"search-cutoff\""
        << ",\"low_weight_class_complete\":false";
  }
  out << ",\"stern_pair_candidates\":" << state.stern_pair_candidates
      << ",\"stern_window_matches\":" << state.stern_window_matches
      << ",\"stern_prune_skipped_pairs\":" << state.prune_skipped_pairs
      << ",\"stern_memory_capacity_reached\":"
      << (state.memory_capacity_reached ? "true" : "false")
      << ",\"stern_memory_capacity_rejected_rows\":"
      << state.row_store.capacity_rejected_rows
      << ",\"stern_cc_walk_used\":" << (state.cc_walk_used ? "true" : "false")
      << ",\"stern_cc_confirmation_used\":"
      << (state.cc_confirmation_used ? "true" : "false")
      << ",\"stern_cc_confirmation_completed\":"
      << (state.cc_confirmation_completed ? "true" : "false")
      << ",\"stern_cc_confirmation_passed\":"
      << (state.cc_confirmation_passed ? "true" : "false")
      << ",\"stern_cc_confirmation_batches\":"
      << state.cc_confirmation_batches
      << ",\"stern_cc_confirmation_target\":"
      << (cc_walk_configured(cfg, basis.rows)
              ? resolved_cc_confirmation_target(cfg)
              : 0)
      << ",\"stern_cc_restart_interval\":"
      << (cc_walk_configured(cfg, basis.rows)
              ? resolved_cc_restart_interval(cfg, basis.rows)
              : 0U)
      << ",\"stern_cc_walk_evaluations\":" << state.cc_walk_evaluations
      << ",\"stern_cc_walk_seconds\":" << state.cc_walk_seconds
      << ",\"stern_cc_confirmation_rrefs\":" << state.cc_confirmation_rrefs
      << ",\"stern_cc_confirmation_seconds\":" << state.cc_confirmation_seconds
      << ",\"stern_cc_restarts\":" << state.cc_restarts
      << ",\"stern_inner_threads\":" << state.stern_inner_threads_used
      << ",\"stern_inner_parallel_windows\":" << state.stern_inner_parallel_windows
      << ",\"stern_subset_plan_cache_hits\":" << state.stern_subset_plan_cache_hits
      << ",\"stern_subset_plan_cache_builds\":" << state.stern_subset_plan_cache_builds
      << ",\"stern_subset_plan_cached_entries\":" << state.stern_subset_plan_cached_entries
      << ",\"stern_adaptive_window_raises\":" << state.stern_adaptive_window_raises
      << ",\"stern_adaptive_window_lowers\":" << state.stern_adaptive_window_lowers
      << ",\"stern_effective_window_min\":"
      << (state.stern_effective_window_min == std::numeric_limits<int>::max()
              ? 0 : state.stern_effective_window_min)
      << ",\"stern_effective_window_max\":" << state.stern_effective_window_max
      << ",\"stern_window_exceeds_key_width\":"
      << (state.stern_window_exceeds_key_width ? "true" : "false")
      << ",\"stern_birthday_executed\":"
      << (state.stern_birthday_executed ? "true" : "false");
  out << ",\"search_timeline_enabled\":"
      << (cfg.planned_timeline_enabled ? "true" : "false");
  write_search_timeline_fields(out, state.search_timelines);
  out << ",\"seed_count\":" << cfg.seed_count
      << ",\"seed_runs\":" << (state.seed_runs > 0 ? state.seed_runs : cfg.seed_count)
      << ",\"effective_threads\":" << effective_seed_thread_count_for_stern(cfg)
      << ",\"thread_budget_total\":" << cfg.resolved_threads
      << ",\"thread_budget_seed_workers\":"
      << effective_seed_thread_count_for_stern(cfg)
      << ",\"thread_budget_inner_workers\":"
      << configured_stern_inner_thread_count(cfg)
      << ",\"seeds\":[";
  {
    const int reported_seed_runs = state.seed_runs > 0 ? state.seed_runs : cfg.seed_count;
    for (int s = 0; s < reported_seed_runs; ++s) {
      if (s) {
        out << ",";
      }
      out << (cfg.seed + static_cast<std::uint64_t>(s));
    }
  }
  out << "],\"min_weight\":" << weights.min_weight << ",\"max_weight\":" << weights.max_weight
      << ",\"weight_count_metric\":\"" << weights.metric << "\""
      << ",\"stern_estimated_window_matches\":" << feasibility.estimated_matches
      << ",\"stern_window_left_entries\":" << feasibility.left_entries
      << ",\"stern_window_right_entries\":" << feasibility.right_entries
      << ",\"stern_estimated_window_bits\":" << feasibility.window_bits
      // Applied provenance for the guard the estimate above is measured
      // against, in the same shape the memory block uses: what was requested,
      // what was applied, whether the automatic bound supplied it, and whether
      // the unsafe opt-out was asked for. Zero applied means no bound at all,
      // which only the opt-out can produce.
      << ",\"stern_feasibility_bound_requested\":" << cfg.pq_feasibility_bound
      << ",\"stern_feasibility_bound_applied\":"
      << cfg.resolved_pq_feasibility_bound
      << ",\"stern_feasibility_bound_defaulted\":"
      << (cfg.pq_feasibility_bound_defaulted ? "true" : "false")
      << ",\"stern_feasibility_unsafe_override_requested\":"
      << (cfg.unsafe_unbounded_work ? "true" : "false")
      << ",\"hamming_min_weight\":" << weights.hamming_min_weight
      << ",\"hamming_max_weight\":" << weights.hamming_max_weight
      << ",\"low_weight_class_count\":" << cfg.low_weight_class_count
      << ",\"retained_weight_classes\":[";
  low_weight_native::detail::emit_int_vector(out, retention.retained_classes);
  out << "],\"weight_counts\":{";
  write_weight_counts_json(out, weights.counts);
  out << "},\"hamming_weight_counts\":{";
  write_weight_counts_json(out, weights.hamming_counts);
  out << "},\"max_vectors_class_cap_bypassed\":"
      << (retention.max_vectors_class_cap_bypassed ? "true" : "false")
      << ",\"params\":{\"iterCount\":" << cfg.iter_count
      << ",\"p1\":" << cfg.p1 << ",\"p2\":" << cfg.p2
      << ",\"window\":" << cfg.window << ",\"windowsPerEval\":" << cfg.windows_per_eval
      << ",\"adaptiveWindow\":" << (cfg.adaptive_window ? "true" : "false")
      << ",\"windowTargetMatches\":" << cfg.window_target_matches
      << ",\"pqFeasibilityBound\":" << cfg.pq_feasibility_bound
      << ",\"nThreads\":" << cfg.threads
      << ",\"includeBasisRows\":" << (cfg.include_basis_rows ? "true" : "false")
      << ",\"effectiveThreads\":" << effective_seed_thread_count_for_stern(cfg)
      << ",\"sternInnerThreads\":" << state.stern_inner_threads_used
      << ",\"pruneByBest\":" << (cfg.prune_by_best ? "true" : "false")
      << ",\"stableCw\":" << (cfg.stable_cw ? "true" : "false")
      << ",\"stabTrials\":" << cfg.stab_trials << ",\"stabTarget\":" << cfg.stab_target
      << ",\"ccConfirmationBatches\":" << cfg.cc_confirmation_batches
      << ",\"ccRestartInterval\":" << cfg.cc_restart_interval
      << ",\"memoryGuardRows\":" << cfg.memory_guard_rows
      << ",\"lowWeightTimeoutSec\":" << cfg.low_weight_timeout_sec
      << ",\"rankAwareExit\":" << (cfg.rank_aware_exit ? "true" : "false")
      << ",\"inputRank\":" << cfg.input_rank
      << ",\"lowWeightClassCount\":" << cfg.low_weight_class_count
      << ",\"tb\":" << cfg.tb;
  out << "},\"progress\":\"evaluated permutation/RREF/Stern trials\"";
  if (store != nullptr) {
    out << ",\"packed_row_bytes\":" << store->packed_bytes_per_row
        << ",\"codeword_output_native_direct\":true"
        << ",\"codeword_output_path\":\"" << json_escape(store_path) << "\""
        << ",\"codeword_output_rows\":" << store->rows
        << ",\"codeword_output_storage\":\"packed\""
        << ",\"codeword_output_bytes\":" << store->bytes
        << ",\"codeword_output_compression\":\"zip-stored\"";
  }
  out << '}';
}


// Everything the CLI and the nanobind entrypoint share once the input and its
// RREF basis exist: window feasibility, the memory plan, row-store setup, the
// timed seed batch, the timeout drain, frontier finalization, class filtering,
// and the weight summary. `RefusalError` is the exception type the transport
// raises for a feasibility or memory refusal.
// The heaviest weight of the lightest rows of `rows` that span `rank`: every spanning set bounds the code's own rank
// frontier from above, so the bound never needs heavier classes. Zero when the rows do not span.
static int spanning_weight(const Matrix &rows, const SternConfig &cfg, int rank) {
  std::vector<std::pair<int, std::size_t>> order;
  order.reserve(rows.rows);
  for (std::size_t i = 0U; i < rows.rows; ++i) {
    const int weight = low_weight::metric_weight(rows.row(i), rows.words, rows.cols, cfg.tb, cfg.tb == 3);
    if (weight > 0) {
      order.emplace_back(weight, i);
    }
  }
  std::sort(order.begin(), order.end());
  return low_weight::gf2_rank_scan(rows.words, rank, [&](auto &&sink) {
           for (const auto &entry : order) {
             if (sink(rows.row(entry.second), entry.first)) {
               return;
             }
           }
         }).second;
}

// Resolves the rigorous trial shape and worker bounds before memory-plan admission (without allocating the tracker).
static void prepare_rigorous_plan_before_admission(SternConfig &cfg, const Matrix &input, const Matrix &basis) {
  const bool tripled = cfg.tb == 3 && low_weight::rows_are_tripled(basis);
  const int rank = static_cast<int>(basis.rows);
  const std::uint64_t scan_rows = static_cast<std::uint64_t>(std::max(input.rows, basis.rows));
  const std::uint64_t scan_scratch = stern_sat_add(
      stern_sat_mul(scan_rows, sizeof(std::pair<int, std::size_t>)),
      stern_sat_mul(
          stern_sat_mul(static_cast<std::uint64_t>(basis.rows), static_cast<std::uint64_t>(basis.words)),
          sizeof(std::uint64_t)));
  if (cfg.resolved_memory_budget_bytes > 0U && scan_scratch > cfg.resolved_memory_budget_bytes / 2U) {
    throw std::invalid_argument(
        "Stern rigorous spanning-weight scan exceeds half the memory budget before launch; raise memory_budget_mb");
  }
  int tally = std::max(spanning_weight(input, cfg, rank), spanning_weight(basis, cfg, rank));
  if (tally <= 0) {
    tally = static_cast<int>(tripled ? basis.cols / 3U : basis.cols);
  }
  if (cfg.weight_ceiling > 0) {
    tally = std::min(tally, cfg.weight_ceiling);
  }
  cfg.rigorous_plan = low_weight::resolve_rigorous_plan(
      static_cast<low_weight::RigorousSampler>(cfg.rigorous_sampler), basis.cols, rank, cfg.tb, tripled,
      cfg.rigorous_subset, cfg.rigorous_window, cfg.p1, cfg.p2, cfg.rigorous_deficiency_cap, tally);
  // Each worker's trial buffers: the combination lists and, for Stern, one left table of at most
  // max(2^20, left list) rows with its sort keys. Refuse a shape whose buffers exceed half the memory budget.
  {
    const auto &shape = cfg.rigorous_plan.shape;
    const int atoms_per = tripled ? 3 : 1;
    const std::uint64_t n1 = low_weight::rigorous_detail::combination_count_bound(shape.s1, atoms_per, shape.p1);
    const std::uint64_t n2 = cfg.rigorous_plan.sampler == low_weight::RigorousSampler::Stern
                                 ? low_weight::rigorous_detail::combination_count_bound(shape.s2, atoms_per, shape.p2)
                                 : 0U;
    // A left table holds at most max(2^20, n1) rows of one V chunk, and never more than n1 2^max_v_dim.
    const int max_v_dim =
        cfg.rigorous_plan.deficiency_cap > 0 ? std::min(rank, cfg.rigorous_plan.deficiency_cap) : rank;
    const std::uint64_t all_left =
        max_v_dim >= 62 ? std::numeric_limits<std::uint64_t>::max()
                        : low_weight::saturating_u64_mul(n1, std::uint64_t{1} << static_cast<unsigned>(max_v_dim));
    const std::uint64_t left = cfg.rigorous_plan.sampler == low_weight::RigorousSampler::Stern
                                   ? std::min(all_left, std::max<std::uint64_t>(n1, std::uint64_t{1} << 20U))
                                   : 0U;
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(basis.words) * 8U;
    const std::uint64_t per_worker = low_weight::saturating_u64_add(
        low_weight::saturating_u64_mul(low_weight::saturating_u64_add(n1, n2), row_bytes + 8U),
        low_weight::saturating_u64_mul(left, row_bytes + 16U));
    const std::uint64_t workers = static_cast<std::uint64_t>(std::max(1, effective_seed_thread_count_for_stern(cfg)));
    const std::uint64_t total = low_weight::saturating_u64_mul(per_worker, workers);
    // Lists beyond 2^31 entries are refused whatever the budget: a trial would take hours, and no list index may
    // wrap.
    constexpr std::uint64_t kMaxListEntries = std::uint64_t{1} << 31U;
    if (n1 > kMaxListEntries || n2 > kMaxListEntries) {
      throw std::invalid_argument("the rigorous sampler's combination lists exceed 2^31 entries; lower p1/p2");
    }
    if (cfg.resolved_memory_budget_bytes > 0U && total > cfg.resolved_memory_budget_bytes / 2U) {
      const std::uint64_t half_budget = cfg.resolved_memory_budget_bytes / 2U;
      if (cfg.threads == 0 && per_worker > 0U && per_worker <= half_budget) {
        const int clamped = static_cast<int>(
            std::max<std::uint64_t>(1U, std::min<std::uint64_t>(workers, half_budget / per_worker)));
        cfg.rigorous_max_workers = clamped;
        if (cfg.indexed_evaluations || cc_walk_configured(cfg, basis.rows)) {
          cfg.seed_count = std::max(1, std::min(cfg.seed_count, clamped));
        }
      } else {
        throw std::invalid_argument("the rigorous sampler's trial buffers (" + std::to_string(total) +
                                    " bytes for " + std::to_string(workers) +
                                    " workers) exceed half the memory budget; lower p1/p2, rigorousSubset, or threads");
      }
    }
  }
  const bool bound_is_only_stop = cfg.bound_stop && cfg.iter_count_unbounded() && !(cfg.low_weight_timeout_sec > 0.0) &&
                                  !stable_cw_enabled(cfg) && cfg.unique_target <= 0 && !(cfg.saturation_target > 0.0);
  if (bound_is_only_stop) {
    // A weight of the initial bound range that no trial can detect (q_w = 0), or a shape whose every trial is capped
    // (its smallest possible deficiency exceeds the cap), keeps the bound at 1: without another stop the search
    // would never end.
    bool unreachable = false;
    for (int w = 1; w <= cfg.rigorous_plan.tally_weight && !unreachable; ++w) {
      unreachable = !(low_weight::sampler_bound::detection_probability(cfg.rigorous_plan.shape, w) > 0.0L);
    }
    // Whether some subset Q has a deficiency within the cap depends on correlations between coordinates that no cheap
    // test settles, so a capped sampler needs another stop.
    unreachable = unreachable || cfg.rigorous_plan.deficiency_cap > 0;
    if (unreachable) {
      throw std::invalid_argument(
          "bound_stop cannot fire with this trial shape (a weight it never detects, or every trial capped) and no "
          "other stop is set; add a timeout or a trial budget");
    }
  }
}

static void start_rigorous_tracker(SternConfig &cfg) {
  low_weight::RigorousBoundTracker::Options options;
  options.target = cfg.bound_target;
  options.stop = cfg.bound_stop;
  options.data_slack = cfg.bound_data_slack;
  options.capped_slack =
      cfg.rigorous_deficiency_cap > 0 ? (cfg.bound_data_slack > 0.0 ? cfg.bound_data_slack : 0.0025) : 0.0;
  cfg.rigorous_tracker = std::make_shared<low_weight::RigorousBoundTracker>();
  cfg.rigorous_tracker->configure(cfg.rigorous_plan, options);
}

struct SternSearchOutcome {
  SternFeasibilityEstimate feasibility;
  SternMemoryPlan memory_plan;
  bool timed_out = false;
  low_weight::RowRetentionResult retention;
  low_weight::WeightSummary weights;
};

template <class RefusalError>
static SternSearchOutcome execute_stern_search(SternConfig &cfg,
                                               const Matrix &input,
                                               const Matrix &basis,
                                               SearchState &state) {
  require_merged_store_for_stops(cfg);
  // The standalone CLI has no caller-supplied rank by default. Resolve it
  // from the same basis used by both transports before configuring retention;
  // a zero target otherwise silently disables the live rank frontier.
  if (cfg.input_rank == 0) {
    cfg.input_rank = static_cast<int>(basis.rows);
  }
  if (cfg.rigorous() && cfg.input_rank != static_cast<int>(basis.rows)) {
    // The bound's frontier and the store's retention both rest on the rank; an asserted rank that differs from the
    // rowspace's would let the store prune classes the bound counts as kept.
    throw RefusalError("the rigorous sampler needs input_rank equal to the rowspace rank (" +
                       std::to_string(basis.rows) + "), got " + std::to_string(cfg.input_rank));
  }
  // Redundancy columns of the systematic form: exactly what the enumerator
  // builds `free_cols` from, and what caps the adaptive window. Both
  // transports derive it here, so they resolve the same effective window and
  // refuse the same configurations.
  const std::size_t n_free = stern_independent_free_cols(input.cols, basis.rows, cfg.tb);
  SternSearchOutcome outcome;
  outcome.feasibility = estimate_stern_window_matches(cfg, basis.rows, n_free);
  {
    const std::string refusal = stern_feasibility_refusal(cfg, basis.rows, n_free);
    if (!refusal.empty()) {
      throw RefusalError(refusal);
    }
  }
  cfg.rigorous_max_workers = 0;
  cfg.rigorous_plan = low_weight::RigorousPlan{};
  cfg.rigorous_tracker.reset();
  if (cfg.rigorous() && basis.rows > 0U) {
    prepare_rigorous_plan_before_admission(cfg, input, basis);
  }
  outcome.memory_plan = plan_stern_memory(cfg, input.rows, input.cols, basis.rows);
  if (!outcome.memory_plan.feasible) {
    throw RefusalError(outcome.memory_plan.refusal);
  }
  if (cfg.rigorous() && basis.rows > 0U) {
    start_rigorous_tracker(cfg);
  }
  if (cfg.rigorous() && cc_walk_configured(cfg, basis.rows)) {
    // The credited restarts interleave the walks, so every walk must run at once: never more walks than the plan's
    // concurrent workers, or a walk waiting for a worker would hold the credited prefix still.
    cfg.seed_count = std::max(1, std::min(cfg.seed_count, effective_seed_thread_count_for_stern(cfg)));
  }
  configure_row_store(state, cfg, input.cols);

  cfg.pair_basis.reset();
  if (!cfg.rigorous() && cfg.tb == 3 && basis.rows > 0U && basis.cols > 0U && (basis.cols % 3U) == 0U) {
    const std::size_t pair_qubits = basis.cols / 3U;
    const std::size_t pair_half_words = native_common::packed_word_count(pair_qubits);
    if (2U * pair_half_words <= basis.words) {
      auto built = std::make_shared<Matrix>(basis.rows, 2U * 64U * pair_half_words);
      const std::size_t last_mask_bits = pair_qubits & 63U;
      const std::uint64_t tail_mask =
          last_mask_bits == 0U ? ~std::uint64_t{0} : ((std::uint64_t{1} << last_mask_bits) - 1U);
      for (std::size_t i = 0U; i < basis.rows; ++i) {
        const std::uint64_t *row = basis.row(i);
        const auto row_word = [row](std::size_t k) { return row[k]; };
        std::uint64_t *dst_x = built->row(i);
        std::uint64_t *dst_z = dst_x + pair_half_words;
        for (std::size_t w = 0U; w < pair_half_words; ++w) {
          const std::uint64_t m = (w + 1U == pair_half_words) ? tail_mask : ~std::uint64_t{0};
          dst_x[w] = packed_block_support::slice(row_word, basis.words, 64U * w) & m;
          dst_z[w] = packed_block_support::slice(row_word, basis.words, pair_qubits + 64U * w) & m;
        }
      }
      cfg.pair_basis = std::move(built);
    }
  }

  const auto native_search_start = autkit_clock::Clock::now();
  // Match GE's measured search phase. Loading, basis reduction and admission
  // precede this budget; seed insertion and all evaluations consume it.
  start_low_weight_timeout(cfg, native_search_start);
  cfg.search_start = native_search_start;
  if (cfg.rigorous_tracker) {
    cfg.rigorous_tracker->set_clock_origin(native_search_start);
  }
  run_seed_batch(basis, input, cfg, state);
  const auto native_search_end = autkit_clock::Clock::now();

  state.native_search_sec =
      std::chrono::duration<double>(
          native_search_end - native_search_start)
          .count();
  // A unique-count, saturation, bound or guard-limited stop is terminal even when it lands at the deadline.
  outcome.timed_out = state.stop_reason != "unique-target" && state.stop_reason != "saturated" &&
                      state.stop_reason != "memory-guard" && state.stop_reason != "bound-target" &&
                      (state.stop_reason == "timeout" || low_weight_timeout_expired(cfg));
  if (outcome.timed_out) {
    state.stopped_by_stability = true;
    state.stop_reason = "timeout";
  }
  // Drain is deliberately in-memory only: frontier finalization, class
  // filtering, and summaries. It has no deadline: the cutoff bounds the
  // search, and every row the search kept is finalized. File/store writes
  // are transport I/O and are excluded from native_drain_sec.
  const auto native_drain_start = autkit_clock::Clock::now();
  state.row_store.finalize_rank_frontier();
  reconcile_final_timeline_rank(state);
  if (cfg.rigorous_tracker) {
    state.rigorous_frontier = state.row_store.rank_support_frontier(cfg.input_rank);
    const auto &store = state.row_store;
    if (store.capacity_reached || store.guard_pruned_rows > 0U || store.memory_guard_reject_weight > 0) {
      state.rigorous_invalid = "memory-guard";
    } else if (store.row_cap_pruned_rows > 0U || store.row_cap_drop_weight > 0) {
      state.rigorous_invalid = "row-cap";
    } else if (cfg.weight_floor > 1) {
      state.rigorous_invalid = "weight-floor";
    } else if (cfg.weight_ceiling > 0 && state.rigorous_frontier > cfg.weight_ceiling) {
      state.rigorous_invalid = "weight-ceiling";
    } else if (state.rigorous_frontier <= 0) {
      state.rigorous_invalid = "rows-do-not-span";
    }
  }
  // The store already holds exactly the retained classes (class window,
  // guard and rank frontier are applied at insertion and just above).
  outcome.retention.retained_classes = state.row_store.class_weights();
  state.final_rows = state.row_store.take_rows();
  outcome.retention.max_vectors_class_cap_bypassed =
      cfg.max_vectors > 0 &&
      state.final_rows.size() > static_cast<std::size_t>(cfg.max_vectors);
  outcome.weights = summarize_weight_counts(input.cols, state.final_rows, cfg.tb);
  state.native_drain_sec =
      std::chrono::duration<double>(
          autkit_clock::Clock::now() - native_drain_start)
          .count();
  return outcome;
}

template <typename RefusalError>
static SternSearchOutcome execute_stern_with_two_block_lift(
    SternConfig &cfg,
    const Matrix &input,
    const Matrix &basis,
    SearchState &state) {
  if (cfg.tb == 2 && input.cols > 0U && input.cols % 2U == 0U) {
    const Matrix lifted_input = low_weight::tripled_lift_matrix(input, input.cols);
    const Matrix lifted_basis = low_weight::tripled_lift_matrix(basis, basis.cols);
    struct RestoreLift {
      SternConfig &c;
      int orig_tb;
      std::size_t orig_unprojected;
      ~RestoreLift() {
        c.tb = orig_tb;
        c.unprojected_cols = orig_unprojected;
      }
    } restore_lift{cfg, cfg.tb, cfg.unprojected_cols};
    cfg.tb = 3;
    cfg.unprojected_cols = input.cols;
    SternSearchOutcome outcome =
        execute_stern_search<RefusalError>(cfg, lifted_input, lifted_basis, state);
    cfg.pair_basis.reset();
    low_weight::project_tripled_rows_inplace(state.final_rows, input.cols);
    outcome.weights = summarize_weight_counts(input.cols, state.final_rows, 2);
    return outcome;
  }
  return execute_stern_search<RefusalError>(cfg, input, basis, state);
}

static int run(int argc, char **argv) {
  SternConfig cfg = parse_args(argc, argv);
  validate_stern_options(cfg);
  low_weight_native::prepare_stern_options_from_environment(cfg);
  apply_prepared_stern_controls(cfg);
  resolve_stern_memory_controls(cfg);
  resolve_stern_feasibility_controls(cfg);
  resolve_stern_seed_controls(cfg);
  const native_common::DenseBinaryMatrixDimensions dimensions =
      read_stern_matrix_dimensions(
          cfg.matrix_path, cfg.resolved_memory_budget_bytes);
  cfg.input_dense_source_live = false;
  cfg.input_scan_scratch_bytes = dimensions.binary_format
      ? 0U
      : native_common::matrix_text_scan_scratch_bytes(dimensions);
  cfg.input_decode_scratch_bytes = dimensions.binary_format
      ? 0U
      : native_common::matrix_text_second_pass_scratch_bytes(dimensions);
  admit_stern_dimensions_before_allocation(
      cfg, dimensions.rows, dimensions.cols);
  const Matrix input = read_matrix(cfg.matrix_path, &dimensions);
  low_weight_native::detail::validate_stern_layout(input, cfg.tb);
  const Matrix basis = independent_rows(input);
  SearchState state;
  const SternSearchOutcome outcome =
      execute_stern_with_two_block_lift<std::runtime_error>(cfg, input, basis, state);
  write_rows(cfg.output_path, input.cols, state.final_rows);
  write_payload_json(std::cout, cfg, input, basis, state, outcome.retention,
                     outcome.weights, outcome.feasibility, outcome.memory_plan,
                     outcome.timed_out);
  std::cout << '\n';
  return 0;
}

}  // namespace

namespace low_weight_native {

void prepare_stern_options_from_environment(SternOptions &options) {
  options.resolved_timeline_enabled =
      low_weight::timeline_collection_enabled();
  // Only a defaulted, bounded budget measures the host/cgroup (and can be
  // refused); an explicit budget or the unbounded opt-out never does.
  options.resolved_default_memory_budget_bytes =
      options.memory_budget_mb == 0 && !options.unsafe_unbounded_memory
          ? low_weight::default_memory_budget_bytes()
          : 0U;
  options.resolved_worker_threads =
      options.threads >= -1 ? low_weight::resolve_worker_threads(options.threads) : 0;
  options.environment_controls_prepared = true;
}

std::string plan_stern_memory(std::size_t rows,
                              std::size_t cols,
                              std::size_t rank,
                              const SternOptions &options) {
  SternConfig cfg = stern_config_from_options(options);
  if (rank > std::min(rows, cols)) {
    throw std::invalid_argument(
        "rank must not exceed min(rows, cols)");
  }
  admit_stern_dimensions_before_allocation(cfg, rows, cols);
  SternConfig search_cfg = cfg;
  std::size_t search_cols = cols;
  if (cfg.tb == 2 && cols > 0U && cols % 2U == 0U) {
    search_cfg.tb = 3;
    search_cfg.unprojected_cols = cols;
    search_cols = (cols / 2U) * 3U;
  }
  const SternMemoryPlan plan =
      ::plan_stern_memory(search_cfg, rows, search_cols, rank);
  cfg.planned_seed_workers = search_cfg.planned_seed_workers;
  cfg.planned_inner_workers = search_cfg.planned_inner_workers;
  cfg.planned_worker_row_capacity = search_cfg.planned_worker_row_capacity;
  cfg.planned_active_seed_row_capacity = search_cfg.planned_active_seed_row_capacity;
  cfg.planned_merged_row_capacity = search_cfg.planned_merged_row_capacity;
  cfg.planned_merged_guard_rows = search_cfg.planned_merged_guard_rows;
  if (!plan.feasible) {
    throw std::invalid_argument(plan.refusal);
  }
  std::ostringstream out;
  out << "{\"status\":\"ok\",\"method\":\"autkit-stern-memory-plan-cpp\""
      << ",\"rows_h\":" << rows
      << ",\"cols\":" << cols
      << ",\"input_rank\":" << rank
      << ",\"stern_memory_budget_requested_mb\":"
      << cfg.memory_budget_mb
      << ",\"stern_memory_budget_bytes\":" << plan.budget_bytes
      << ",\"stern_memory_budget_defaulted\":"
      << (cfg.memory_budget_defaulted ? "true" : "false")
      << ",\"stern_memory_budget_unbounded\":"
      << (plan.budget_bytes == 0U ? "true" : "false");
  write_stern_memory_plan_json(out, cfg, plan);
  out << "}";
  return out.str();
}

static LowWeightResponse run_stern_on(SternConfig &cfg,
                                      const Matrix &input,
                                      const std::string &store_path) {
  detail::validate_stern_layout(input, cfg.tb);
  const Matrix basis = independent_rows(input);
  SearchState state;
  const SternSearchOutcome outcome =
      execute_stern_with_two_block_lift<std::invalid_argument>(cfg, input, basis, state);

  codeword_store::StoreWriteResult store;
  if (!store_path.empty()) {
    store = codeword_store::write_packed_codeword_store(
        store_path, input.cols, state.final_rows, outcome.weights,
        outcome.retention.retained_classes, "autkit-stern-ge-cpp",
        "autkit-cpp-nanobind-store", state.stop_reason);
  }

  std::ostringstream out;
  write_payload_json(out, cfg, input, basis, state, outcome.retention,
                     outcome.weights, outcome.feasibility, outcome.memory_plan,
                     outcome.timed_out,
                     store_path.empty() ? nullptr : &store, store_path);
  return {out.str(), input.cols, input.words, std::move(state.final_rows)};
}

LowWeightResponse run_stern(DenseMatrixView view,
                            const SternOptions &options,
                            const std::string &store_path) {
  SternConfig cfg = stern_config_from_options(options);
  admit_stern_dimensions_before_allocation(cfg, view.rows, view.cols);
  return run_stern_on(cfg, detail::dense_matrix(view), store_path);
}

LowWeightResponse run_stern(PackedMatrixView view,
                            const SternOptions &options,
                            const std::string &store_path) {
  SternConfig cfg = stern_config_from_options(options);
  admit_stern_dimensions_before_allocation(cfg, view.rows, view.cols);
  return run_stern_on(cfg, detail::packed_matrix(view), store_path);
}

RigorousProbe rigorous_trial_probe(PackedMatrixView view, int tb, int sampler, int subset, int window, int p1,
                                   int p2, int deficiency_cap, int weight_cap, std::uint64_t seed,
                                   std::uint64_t index) {
  if (sampler != 1 && sampler != 2) {
    throw std::invalid_argument("sampler must be 1 (GE) or 2 (Stern)");
  }
  if (tb != 1 && tb != 2 && tb != 3) {
    throw std::invalid_argument("the rigorous sampler supports tb=1, tb=2 and tripled tb=3 rows");
  }
  if (view.cols == 0U) {
    throw std::invalid_argument("Stern matrix must have positive dimensions");
  }
  if (tb > 1 && (view.cols % static_cast<std::size_t>(tb)) != 0U) {
    throw std::invalid_argument("Stern matrix column count must be divisible by tb");
  }
  const std::size_t search_cols = tb == 2 ? (view.cols / 2U) * 3U : view.cols;
  if (view.rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      search_cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "Stern matrix dimensions exceed the signed-int permutation/pivot index limit");
  }
  const Matrix input = detail::packed_matrix(view);
  const bool lift_two_block = tb == 2;
  const Matrix raw_basis = independent_rows(input);
  const Matrix basis = lift_two_block ? low_weight::tripled_lift_matrix(raw_basis, input.cols) : raw_basis;
  const int search_tb = lift_two_block ? 3 : tb;
  const bool tripled = search_tb == 3 && low_weight::rows_are_tripled(basis);
  const int n = static_cast<int>(tripled ? basis.cols / 3U : basis.cols);
  const int cap = weight_cap > 0 ? std::min(weight_cap, n) : n;
  const low_weight::RigorousPlan plan = low_weight::resolve_rigorous_plan(
      static_cast<low_weight::RigorousSampler>(sampler), basis.cols, static_cast<int>(basis.rows), search_tb, tripled,
      subset, window, p1, p2, deficiency_cap, cap);
  const low_weight::MetricLayout layout(basis.words, basis.cols, search_tb, tripled);
  low_weight::Rng rng(splitmix64(seed ^ (0xD1B54A32D192ED03ULL * (index + 1U))));
  low_weight::RigorousScratch scratch;
  low_weight::RigorousTrialResult result;
  RigorousProbe probe;
  probe.rows.words = basis.words;
  if (basis.rows > 0U) {
    low_weight::rigorous_trial(
        basis, plan, layout, rng, scratch, result, cap,
        [&](const std::uint64_t *row, int) { probe.rows.append(row); }, []() { return false; });
  }
  if (lift_two_block) {
    low_weight::project_tripled_rows_inplace(probe.rows, input.cols);
  }
  probe.parts.assign(static_cast<std::size_t>(n), 0);
  for (std::size_t i = 0U; i < scratch.part.size(); ++i) {
    probe.parts[i] = scratch.part[i];
  }
  probe.deficiency = result.deficiency;
  probe.capped = result.capped;
  probe.s1 = plan.shape.s1;
  probe.s2 = plan.shape.s2;
  probe.window = plan.shape.l;
  probe.p1 = plan.shape.p1;
  probe.p2 = plan.shape.p2;
  probe.detections = result.detections;
  return probe;
}

double rigorous_detection_probability(int n, int s1, int s2, int l, int p1, int p2, int w) {
  low_weight::sampler_bound::TrialShape shape;
  shape.n = n;
  shape.s1 = s1;
  shape.s2 = s2;
  shape.l = l;
  shape.p1 = p1;
  shape.p2 = p2;
  return static_cast<double>(low_weight::sampler_bound::detection_probability(shape, w));
}

int stern_cli_main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &ex) {
    std::cout << "{\"status\":\"error\",\"message\":\"" << json_escape(ex.what()) << "\"}\n";
    return 1;
  }
}

}  // namespace low_weight_native
