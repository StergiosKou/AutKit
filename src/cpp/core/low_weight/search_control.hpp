// Low-weight budgets, deadlines, stability, seed batching and progress.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <ios>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../algebra/checked_math.hpp"
#include "../algebra/deadline_clock.hpp"
#include "../io/cli.hpp"
#include "packed_matrix.hpp"
#include "packed_weight.hpp"
#include "saturation.hpp"
#include "threading.hpp"

namespace low_weight {

// One overflow policy for every low-weight live-set planner, re-exported from
// checked_math.hpp so every subsystem shares identical saturating semantics.
using checked_math::saturating_u64_add;
using checked_math::saturating_u64_mul;

static_assert(saturating_u64_add(0U, 0U) == 0U);
static_assert(saturating_u64_add(
                  std::numeric_limits<std::uint64_t>::max() - 1U, 1U) ==
              std::numeric_limits<std::uint64_t>::max());
static_assert(saturating_u64_add(
                  std::numeric_limits<std::uint64_t>::max(), 1U) ==
              std::numeric_limits<std::uint64_t>::max());
static_assert(saturating_u64_mul(
                  0U, std::numeric_limits<std::uint64_t>::max()) == 0U);
static_assert(saturating_u64_mul(
                  std::numeric_limits<std::uint64_t>::max() / 2U, 2U) ==
              std::numeric_limits<std::uint64_t>::max() - 1U);
static_assert(saturating_u64_mul(
                  std::numeric_limits<std::uint64_t>::max(), 2U) ==
              std::numeric_limits<std::uint64_t>::max());

// The stability monitor runs for a requested stable-batch target (stable_cw) and,
// on its own, for a positive saturation target.
template <typename Cfg>
static bool stable_cw_enabled(const Cfg &cfg) {
  return cfg.stable_cw && cfg.stab_trials > 0 && cfg.stab_target > 0;
}

template <typename Cfg>
static bool stability_monitor_enabled(const Cfg &cfg) {
  return cfg.stab_trials > 0 &&
         ((cfg.stable_cw && cfg.stab_target > 0) || cfg.saturation_target > 0.0);
}

static inline autkit_clock::Clock::time_point deadline_after_seconds(
    double budget_sec,
    autkit_clock::Clock::time_point now =
        autkit_clock::Clock::now()) {
  return checked_math::clock_deadline_after_finite(budget_sec, now);
}

template <typename Cfg>
static void start_low_weight_timeout(
    Cfg &cfg,
    autkit_clock::Clock::time_point started =
        autkit_clock::Clock::now()) {
  cfg.timeout_deadline = autkit_clock::Clock::time_point::max();
  if (cfg.low_weight_timeout_sec > 0.0) {
    cfg.timeout_deadline = deadline_after_seconds(cfg.low_weight_timeout_sec, started);
  }
}

template <typename Cfg>
static bool low_weight_timeout_expired(const Cfg &cfg) {
  return cfg.low_weight_timeout_sec > 0.0 &&
         autkit_clock::Clock::now() >= cfg.timeout_deadline;
}


static inline int low_weight_stop_reason_priority(const std::string &reason) {
  if (reason.empty() || reason == "disabled") {
    return 0;
  }
  if (reason == "zero-rank") {
    return 10;
  }
  if (reason == "stability-target" || reason == "rank-complete") {
    return 20;
  }
  if (reason == "no-active-weights") {
    return 30;
  }
  if (reason == "trial-budget") {
    return 40;
  }
  if (reason == "vector-cap") {
    return 50;
  }
  if (reason == "timeout") {
    return 60;
  }
  // Reaching a requested unique count, saturation or the guard-limited classes is terminal even if the deadline then
  // passes.
  if (reason == "unique-target" || reason == "saturated" || reason == "memory-guard" || reason == "bound-target") {
    return 70;
  }
  // Preserve an unrecognized terminal condition over heuristic completion,
  // while a known truncation or timeout takes precedence.
  return 45;
}

static inline void merge_stop_reason(std::string &current,
                                     const std::string &incoming) {
  if (low_weight_stop_reason_priority(incoming) >
      low_weight_stop_reason_priority(current)) {
    current = incoming;
  }
}

template <typename Cfg, typename State>
static void mark_timeout_if_expired(State &state, const Cfg &cfg) {
  if (low_weight_timeout_expired(cfg)) {
    state.stopped_by_stability = true;
    merge_stop_reason(state.stop_reason, "timeout");
  }
}

template <typename Cfg>
static bool native_stream_retention_enabled(const Cfg &cfg) {
  // Explicit class windows can only move towards lighter weights. Stability
  // observes that same window, so retaining heavier rows cannot help it and
  // can exhaust the store before the requested classes have been recovered.
  // Class count zero is the separate rank-support objective and stays unpruned.
  return cfg.low_weight_class_count > 0;
}

template <typename Cfg, typename State>
static void update_stability_state(State &state, const Cfg &cfg, std::size_t cols) {
  if (!stability_monitor_enabled(cfg) || state.stopped_by_stability) {
    return;
  }
  if (state.stability_seen_counts.size() != cols + 1U) {
    state.stability_seen_counts.assign(cols + 1U, 0U);
  }
  auto &counts = state.stability_count_scratch;
  if (counts.size() != cols + 1U) {
    counts.assign(cols + 1U, 0U);
  } else {
    std::fill(counts.begin(), counts.end(), 0U);
  }
  bool has_rows = false;
  int min_weight = static_cast<int>(cols + 1U);
  for (const auto &entry : state.row_store.classes) {
    const int w = entry.first;
    if (w > 0 && static_cast<std::size_t>(w) <= cols && !entry.second.empty()) {
      counts[static_cast<std::size_t>(w)] = entry.second.size();
      has_rows = true;
      if (w < min_weight) {
        min_weight = w;
      }
    }
  }

  std::size_t window_lo = 1U;
  std::size_t window_hi = counts.size();
  const int prev_rank_frontier = state.stability_rank_frontier;
  if (cfg.low_weight_class_count > 0 && has_rows) {
    window_lo = static_cast<std::size_t>(min_weight);
    const std::size_t kept_classes = static_cast<std::size_t>(cfg.low_weight_class_count);
    int classes_seen = 0;
    std::size_t walk = window_lo;
    while (walk < counts.size() && classes_seen < static_cast<int>(kept_classes)) {
      if (counts[walk] > 0U || state.stability_seen_counts[walk] > 0U) {
        classes_seen += 1;
      }
      walk += 1U;
    }
    window_hi = walk;
  } else if (cfg.input_rank > 0 && has_rows) {
    // Adding rows solely to the current frontier class (without removing any rows or modifying strictly lighter
    // classes) preserves both rank(C_{< F}) < input_rank and rank(C_{<= F}) == input_rank, so F cannot change.
    bool prefix_changed = state.stability_rank_frontier <= 0 ||
                          state.row_store.prune_generation != state.stability_rank_prune_generation;
    if (!prefix_changed) {
      const std::size_t frontier_w = static_cast<std::size_t>(state.stability_rank_frontier);
      const std::size_t seen_size = state.stability_seen_counts.size();
      if (frontier_w >= seen_size) {
        prefix_changed = true;
      } else {
        const std::size_t strict_hi = std::min<std::size_t>(counts.size(), frontier_w);
        for (std::size_t w = 1U; w < strict_hi; ++w) {
          if (counts[w] != state.stability_seen_counts[w]) {
            prefix_changed = true;
            break;
          }
        }
        if (!prefix_changed && frontier_w < counts.size() &&
            counts[frontier_w] < state.stability_seen_counts[frontier_w]) {
          prefix_changed = true;
        }
      }
    }
    if (prefix_changed) {
      // A frontier the retained rows no longer span (a guard evicted its classes) is retired, not kept.
      state.stability_rank_frontier = std::max(0, state.row_store.rank_support_frontier(cfg.input_rank));
      state.stability_rank_prune_generation = state.row_store.prune_generation;
    }
    if (state.stability_rank_frontier > 0) {
      window_hi = std::min<std::size_t>(
          counts.size(), static_cast<std::size_t>(state.stability_rank_frontier) + 1U);
    }
  }

  bool stable = has_rows && state.stability_initialized;
  if (cfg.low_weight_class_count > 0 && has_rows) {
    for (std::size_t w = 1; w < window_lo; ++w) {
      if (state.stability_seen_counts[w] != 0U) {
        state.stability_seen_counts[w] = 0U;
        stable = false;
      }
    }
  }
  for (std::size_t w = window_lo; w < window_hi; ++w) {
    if (counts[w] != state.stability_seen_counts[w]) {
      stable = false;
      state.stability_seen_counts[w] = counts[w];
    }
  }
  if (cfg.low_weight_class_count == 0 && state.stability_rank_frontier <= 0) {
    for (std::size_t w = window_hi; w < counts.size(); ++w) {
      if (counts[w] != state.stability_seen_counts[w]) {
        stable = false;
        state.stability_seen_counts[w] = counts[w];
      }
    }
  } else {
    for (std::size_t w = window_hi; w < counts.size(); ++w) {
      state.stability_seen_counts[w] = counts[w];
    }
  }
  state.stability_initialized = true;
  state.batches_done += 1;
  const bool rank_span_mode =
      cfg.rank_aware_exit && cfg.low_weight_class_count == 0 && cfg.input_rank > 0;
  std::size_t frontier_rows = 0U;
  if (rank_span_mode && state.stability_rank_frontier > 0) {
    for (std::size_t w = window_lo; w < window_hi; ++w) {
      frontier_rows += counts[w];
    }
  }
  const bool rank_span_unchanged =
      !rank_span_mode ||
      (state.stability_rank_frontier > 0 &&
       state.stability_rank_frontier == prev_rank_frontier && stable);
  if (!rank_span_unchanged) {
    state.last_frontier_change_eval = state.evaluations;
  }
  const std::uint64_t quiet_evals =
      state.evaluations > state.last_frontier_change_eval
          ? state.evaluations - state.last_frontier_change_eval
          : 0U;
  const std::uint64_t min_rank_aware_quiet_evals = std::max<std::uint64_t>(
      2U * state.last_frontier_change_eval,
      static_cast<std::uint64_t>(frontier_rows));
  const bool rank_aware_ready_to_stop =
      !rank_span_mode || quiet_evals >= min_rank_aware_quiet_evals;
  if (stable_cw_enabled(cfg)) {
    if (stable && rank_span_unchanged) {
      state.stable_batches += 1;
      if (state.stable_batches >= cfg.stab_target && rank_aware_ready_to_stop) {
        state.stopped_by_stability = true;
        state.stop_reason = "stability-target";
      }
    } else {
      state.stable_batches = 0;
    }
  }
  // The saturation stop watches the retained classes: the lightest low_weight_class_count, or those up to the rank
  // frontier. It runs between evaluations, on the one store the search returns, so nothing changes the store while it
  // decides.
  if (cfg.saturation_target > 0.0 && !state.stopped_by_stability && has_rows) {
    const int window = std::max(0, state.stability_rank_frontier);
    const SaturationCheck check{counts.size() - 1U, cfg.low_weight_class_count, window,
                                guard_window_weight(state.row_store.memory_guard_reject_weight), state.evaluations,
                                cfg.saturation_target};
    // A windowed store's class totals count a row once per walk window; otherwise every produced row counts.
    const auto hits = [&](std::size_t w) -> std::uint64_t {
      if (state.row_store.windowed_hits) {
        return state.row_store.windowed_class_hits(static_cast<int>(w));
      }
      return w < state.occurrence_weight_counts.size() ? state.occurrence_weight_counts[w] : std::size_t{0};
    };
    const MissingEstimate estimate = saturation_decision(check, [&](std::size_t w) {
      const int cap_drop = state.row_store.row_cap_drop_weight;
      return ClassCounts{hits(w), counts[w], state.row_store.rows_below_min_hits(static_cast<int>(w)),
                         cap_drop > 0 && static_cast<int>(w) >= cap_drop};
    });
    state.incomplete_estimate = estimate.incomplete;
    state.rows_below_min_hits = estimate.below;
    state.saturation_classes = estimate.inputs;
    if (estimate.stop) {
      state.stopped_by_stability = true;
      state.stop_reason = saturation_stop_reason(estimate);
    }
  }
  if (cfg.rank_aware_exit && !state.stopped_by_stability && cfg.input_rank > 0 &&
      has_rows && cfg.low_weight_class_count > 0) {
    const int rank = state.row_store.class_rank(min_weight, cfg.input_rank);
    if (rank >= cfg.input_rank) {
      state.stopped_by_stability = true;
      state.stop_reason = "rank-complete";
    }
  }
  state.last_stability_eval = state.evaluations;
}

static inline int effective_seed_worker_count(int requested_threads,
                                              int seed_count,
                                              long long eval_budget) {
  const int seeds = std::max(1, seed_count);
  // Very small seed batches are faster serial: thread launch/scheduling costs
  // dominate the few RREF/score evaluations.
  constexpr int kParallelSeedBatchMin = 3;
  constexpr long long kTinyParallelEvalBudget = 512;
  if (seeds < kParallelSeedBatchMin &&
      std::max<long long>(1, eval_budget) <= kTinyParallelEvalBudget) {
    return 1;
  }
  const int requested = resolve_worker_threads(requested_threads);
  return std::max(1, std::min(requested, seeds));
}

template <typename ConfigT, typename StateT>
static inline void finish_seed_batch(const ConfigT &cfg, StateT &state) {
  mark_timeout_if_expired(state, cfg);
  if (!state.stopped_by_stability &&
      state.evaluations == static_cast<std::uint64_t>(cfg.total_evaluations()) &&
      state.stop_reason == "disabled") {
    state.stop_reason = "trial-budget";
  }
}

// Runs run_local(local, index) for every index in [0, count), each in its
// own state, on up to worker_count threads, and merges the states into
// `state` in index order, so one worker and many reach the same merged state.
// One worker merges each state as it finishes.
template <typename StateT, typename RunLocal, typename MergeState>
static inline void run_states_merged_in_order(int count,
                                              int worker_count,
                                              StateT &state,
                                              RunLocal &&run_local,
                                              MergeState &&merge_state) {
  if (count <= 0) {
    return;
  }
  const int effective = std::max(1, std::min(worker_count, count));
  if (effective <= 1) {
    for (int index = 0; index < count; ++index) {
      StateT local;
#if defined(AUTKIT_RUN_STATES_TEST_BEFORE_RUN)
      AUTKIT_RUN_STATES_TEST_BEFORE_RUN(index);
#endif
      run_local(local, index);
      merge_state(state, std::move(local));
    }
    return;
  }
  std::vector<StateT> locals(static_cast<std::size_t>(count));
  std::atomic<int> next_index{0};
  std::atomic<bool> faulted{false};
  WorkerPool pool(effective);
  pool.run_indexed(
      effective,
      [&](int) {
        while (!faulted.load(std::memory_order_relaxed)) {
          const int index = next_index.fetch_add(1, std::memory_order_relaxed);
          if (index >= count) {
            return;
          }
#if defined(AUTKIT_RUN_STATES_TEST_BEFORE_RUN)
          AUTKIT_RUN_STATES_TEST_BEFORE_RUN(index);
#endif
          run_local(locals[static_cast<std::size_t>(index)], index);
        }
      },
      &faulted);
  for (auto &local : locals) {
    merge_state(state, std::move(local));
  }
}

template <typename ConfigT,
          typename StateT,
          typename PrepareState,
          typename RunOneSeed,
          typename MergeState,
          typename EffectiveThreads>
static inline void run_seed_batch_parallel(const Matrix &basis,
                                           const Matrix &seed_rows,
                                           const ConfigT &cfg,
                                           StateT &state,
                                           PrepareState &&prepare_state,
                                           RunOneSeed &&run_one_seed,
                                           MergeState &&merge_state,
                                           EffectiveThreads &&effective_threads) {
  if (cfg.seed_count <= 1) {
    prepare_state(state, true);
    state.begin_search_timeline(cfg.seed, cfg.search_start);
    run_one_seed(basis, seed_rows, cfg, cfg.seed, state);
    state.finish_search_timeline(true);
    state.seed_runs += 1;
    finish_seed_batch(cfg, state);
    return;
  }
  // Every seed runs in its own state with its own stability monitor.
  run_states_merged_in_order(
      cfg.seed_count, effective_threads(cfg), state,
      [&](StateT &local, int index) {
        prepare_state(local, false);
        local.begin_search_timeline(cfg.seed + static_cast<std::uint64_t>(index), cfg.search_start);
        run_one_seed(basis, seed_rows, cfg, cfg.seed + static_cast<std::uint64_t>(index), local);
        local.finish_search_timeline(false);
        local.seed_runs = local.evaluations > 0 ? 1 : 0;
      },
      merge_state);
  finish_seed_batch(cfg, state);
}

// Throttled tqdm-style progress bar on stderr for the low-weight searches.
// Disabled by default. Callers may probe `ready()` inside a hot loop, but
// expensive count collection and terminal output happen only when the redraw
// interval has elapsed.
// Shows percent of the trial budget, a 20-cell bar, the lowest discovered
// positive weight class with its hit count, stability progress, elapsed
// wall time, and a simple rate-based ETA.
class ProgressReporter {
 public:
  ProgressReporter(bool enabled, std::string label)
      : enabled_(enabled),
        label_(std::move(label)),
        start_(enabled ? autkit_clock::Clock::now()
                       : autkit_clock::Clock::time_point{}),
        last_emit_(enabled ? start_ - std::chrono::seconds(3600)
                           : autkit_clock::Clock::time_point{}) {}

  bool enabled() const { return enabled_; }

  bool ready() const {
    return enabled_ &&
           std::chrono::duration<double>(
               autkit_clock::Clock::now() - last_emit_)
                   .count() >= min_interval_sec_;
  }

  void update(long long trials_done,
              long long trials_total,
              int min_weight,
              long long min_weight_hits,
              long long stable_batches,
              long long stab_target) {
    if (!enabled_) {
      return;
    }
    const auto now = autkit_clock::Clock::now();
    if (std::chrono::duration<double>(now - last_emit_).count() < min_interval_sec_) {
      return;
    }
    last_emit_ = now;
    emit(trials_done, trials_total, min_weight, min_weight_hits, stable_batches,
         stab_target, now, /*final_line=*/false);
  }

  void finish(long long trials_done,
              long long trials_total,
              int min_weight,
              long long min_weight_hits,
              const std::string &stop_reason) {
    if (!enabled_) {
      return;
    }
    const auto now = autkit_clock::Clock::now();
    emit(trials_done, trials_total, min_weight, min_weight_hits, -1, -1, now,
         /*final_line=*/true, stop_reason);
  }

 private:
  void emit(long long trials_done,
            long long trials_total,
            int min_weight,
            long long min_weight_hits,
            long long stable_batches,
            long long stab_target,
            autkit_clock::Clock::time_point now,
            bool final_line,
            const std::string &stop_reason = std::string()) {
    const double elapsed = std::chrono::duration<double>(now - start_).count();
    const double frac = trials_total > 0
                            ? std::min(1.0, static_cast<double>(trials_done) /
                                                static_cast<double>(trials_total))
                            : 0.0;
    constexpr int kCells = 20;
    const int filled = static_cast<int>(std::lround(frac * kCells));
    std::string bar(static_cast<std::size_t>(filled), '#');
    bar.append(static_cast<std::size_t>(kCells - filled), '-');

    std::ostringstream os;
    os << "\r[" << label_ << "] " << static_cast<int>(frac * 100.0) << "%|" << bar << "| "
       << trials_done << "/" << trials_total << " trials";
    if (min_weight > 0) {
      os << " | min w=" << min_weight << " (" << min_weight_hits << " hits)";
    }
    if (stable_batches >= 0 && stab_target > 0) {
      os << " | stable " << stable_batches << "/" << stab_target;
    }
    os << " | " << format_seconds(elapsed);
    if (final_line) {
      if (!stop_reason.empty()) {
        os << " | stop=" << stop_reason;
      }
    } else if (trials_done > 0 && frac > 0.0 && frac < 1.0) {
      const double eta = elapsed * (1.0 - frac) / frac;
      os << " eta " << format_seconds(eta);
    }
    os << "    ";  // pad over shorter previous lines
    if (final_line) {
      os << "\n";
    }
    std::fputs(os.str().c_str(), stderr);
    std::fflush(stderr);
  }

  static std::string format_seconds(double sec) {
    std::ostringstream os;
    if (sec >= 3600.0) {
      os << static_cast<int>(sec / 3600.0) << "h" << (static_cast<int>(sec / 60.0) % 60) << "m";
    } else if (sec >= 60.0) {
      os << static_cast<int>(sec / 60.0) << "m" << (static_cast<int>(sec) % 60) << "s";
    } else {
      os.precision(1);
      os << std::fixed << sec << "s";
    }
    return os.str();
  }

  bool enabled_ = false;
  std::string label_;
  autkit_clock::Clock::time_point start_;
  autkit_clock::Clock::time_point last_emit_;
  double min_interval_sec_ = 0.5;
};

}  // namespace low_weight
