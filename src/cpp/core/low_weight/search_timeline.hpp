// Bounded low-weight discovery/retained-rank traces and their JSON output.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "packed_weight.hpp"
#include "../algebra/deadline_clock.hpp"

namespace low_weight {

// Decision-grade low-weight search trace. Counts and discovery_rank describe
// cumulative distinct discoveries, so class-atomic pruning cannot make them
// move backwards. retained_store_rank separately describes the mutable native
// retained store and is rebuilt only when a whole-class prune changes that
// store. The trace is bounded: once full, existing samples are
// halved and the insert/evaluation sampling strides double. Exact first- and
// last-insert timestamps remain undecimated in the separate per-weight map.
struct SearchTimelineSample {
  std::uint64_t t_ns = 0U;
  std::uint64_t evaluations = 0U;
  // Absolute counts only for weights changed since the preceding retained
  // sample. JSON replay reconstructs the same cumulative class_counts object.
  // This prevents 128 dense (width+1)-entry snapshots from dominating a wide
  // low-rank search's memory.
  std::vector<std::pair<int, std::size_t>> class_counts;
  int discovery_rank = 0;
  int retained_store_rank = 0;
};

// The first and the last retained insert of one weight class. The last
// insert brought the class to its final count, so a class whose final count
// is its true size was complete from that time on.
struct RetainedClassTimes {
  std::uint64_t first_t_ns = 0U;
  std::uint64_t first_evaluations = 0U;
  std::uint64_t last_t_ns = 0U;
  std::uint64_t last_evaluations = 0U;
  std::size_t count = 0U;
};

// Timeline capture is diagnostic and can dominate memory on large searches.
// Keep it strictly opt-in and centralize the spelling so planners can snapshot
// the same boundary value that the collector uses.
static inline bool timeline_collection_enabled() {
  const char *raw = std::getenv("AUTKIT_LW_TIMELINE");
  return raw != nullptr &&
         ((std::strcmp(raw, "1") == 0) ||
          (std::strcmp(raw, "on") == 0) ||
          (std::strcmp(raw, "true") == 0) ||
          (std::strcmp(raw, "True") == 0) ||
          (std::strcmp(raw, "TRUE") == 0));
}

class BoundedSearchTimeline {
 public:
  static constexpr std::size_t kMaxSamples = 128U;
  static constexpr std::uint64_t kBaseInsertStride = 1U;
  static constexpr std::uint64_t kBaseEvaluationStride = 2048U;

  void begin(std::uint64_t seed,
             int target_rank = 0,
             autkit_clock::Clock::time_point start =
                 autkit_clock::Clock::time_point{},
             bool collection_enabled = timeline_collection_enabled()) {
    enabled_ = collection_enabled;
    seed_ = seed;
    started_ = true;
    start_ =
        !enabled_
            ? autkit_clock::Clock::time_point{}
            : (start == autkit_clock::Clock::time_point{}
                   ? autkit_clock::Clock::now()
                   : start);
    insert_events_ = 0U;
    evaluation_sample_events_ = 0U;
    decimation_passes_ = 0U;
    sample_stride_ = 1U;
    next_insert_sample_ = kBaseInsertStride;
    next_evaluation_sample_ = kBaseEvaluationStride;
    recall_eligible_ = true;
    retained_store_rank_eligible_ = true;
    class_counts_.clear();
    pending_class_counts_.clear();
    retained_classes_.clear();
    target_rank_ = std::max(0, target_rank);
    discovery_rank_.reset(0U, target_rank_);
    retained_store_rank_.reset(0U, target_rank_);
    discovery_rank_complete_ = false;
    samples_.clear();
  }

  bool started() const { return started_; }
  bool enabled() const { return enabled_; }
  std::uint64_t seed() const { return seed_; }

  void retained_insert(const std::uint64_t *row,
                       std::size_t words,
                       int weight,
                       std::uint64_t evaluations) {
    record_retained_insert(
        row, words, weight, evaluations, true);
  }

  void retained_insert_deferred(const std::uint64_t *row,
                                std::size_t words,
                                int weight,
                                std::uint64_t evaluations) {
    record_retained_insert(
        row, words, weight, evaluations, false);
  }

  template <typename VisitRows>
  void rebuild_retained_store_rank(VisitRows &&visit_rows) {
    if (!started_ || !enabled_) {
      return;
    }
    retained_store_rank_.reset(0U, target_rank_);
    visit_rows([&](const std::uint64_t *row, std::size_t words) {
      rank_insert(retained_store_rank_, row, words);
    });
  }

  template <typename VisitRows>
  void reconcile_final_retained_store_rank(
      VisitRows &&visit_rows) {
    if (!enabled_) {
      retained_store_rank_eligible_ = false;
      return;
    }
    const int search_end_rank =
        retained_store_rank_.rank();
    retained_store_rank_.reset(0U, target_rank_);
    visit_rows([&](const std::uint64_t *row, std::size_t words) {
      rank_insert(retained_store_rank_, row, words);
    });
    if (samples_.empty()) {
      retained_store_rank_eligible_ = false;
      return;
    }
    const int final_rank = retained_store_rank_.rank();
    samples_.back().retained_store_rank = final_rank;
    if (final_rank != search_end_rank) {
      // A post-search drain changed rank after the trace clock stopped. The
      // final value is exact, but its transition time is unavailable.
      retained_store_rank_eligible_ = false;
    }
  }

  void retained_store_changed(std::uint64_t evaluations) {
    if (!started_ || !enabled_) {
      return;
    }
    append_sample(elapsed_ns(), evaluations, true);
  }

  void evaluation(std::uint64_t evaluations) {
    if (!started_ || !enabled_) {
      return;
    }
    if (evaluations > 0U &&
        evaluations >= next_evaluation_sample_) {
      evaluation_sample_events_ += 1U;
      append_sample(elapsed_ns(), evaluations);
      next_evaluation_sample_ =
          evaluations +
          kBaseEvaluationStride *
              static_cast<std::uint64_t>(sample_stride_);
    }
  }

  void finish(std::uint64_t evaluations,
              bool recall_eligible = true,
              bool retained_store_rank_eligible = true) {
    recall_eligible_ = recall_eligible_ && recall_eligible;
    retained_store_rank_eligible_ =
        retained_store_rank_eligible_ &&
        retained_store_rank_eligible;
    if (!enabled_) {
      recall_eligible_ = false;
      retained_store_rank_eligible_ = false;
      started_ = false;
      return;
    }
    append_sample(elapsed_ns(), evaluations, true);
    started_ = false;
  }

  const std::vector<SearchTimelineSample> &samples() const {
    return samples_;
  }
  const std::map<int, RetainedClassTimes> &retained_classes() const {
    return retained_classes_;
  }
  std::size_t raw_insert_events() const { return insert_events_; }
  std::size_t evaluation_sample_events() const {
    return evaluation_sample_events_;
  }
  std::size_t decimation_passes() const { return decimation_passes_; }
  std::size_t final_sample_stride() const { return sample_stride_; }
  bool recall_eligible() const { return recall_eligible_; }
  bool retained_store_rank_eligible() const {
    return retained_store_rank_eligible_;
  }
  void mark_recall_ineligible() {
    recall_eligible_ = false;
    retained_store_rank_eligible_ = false;
  }

 private:
  // The trace learns the row width from its first row.
  void rank_insert(IncrementalPackedRank &rank,
                   const std::uint64_t *row,
                   std::size_t words) const {
    if (rank.words() != words) {
      rank.reset(words, target_rank_);
    }
    rank.insert(row);
  }

  void record_retained_insert(const std::uint64_t *row,
                              std::size_t words,
                              int weight,
                              std::uint64_t evaluations,
                              bool allow_sample) {
    if (!started_ || !enabled_ || weight <= 0) {
      return;
    }
    const std::size_t count = ++class_counts_[weight];
    pending_class_counts_[weight] = count;
    if (!discovery_rank_complete_) {
      rank_insert(discovery_rank_, row, words);
      discovery_rank_complete_ =
          target_rank_ > 0 &&
          discovery_rank_.rank() >= target_rank_;
    }
    rank_insert(retained_store_rank_, row, words);
    insert_events_ += 1U;
    const bool sample_now =
        allow_sample && insert_events_ >= next_insert_sample_;
    const std::uint64_t t_ns = elapsed_ns();
    RetainedClassTimes &times = retained_classes_[weight];
    if (count == 1U) {
      times.first_t_ns = t_ns;
      times.first_evaluations = evaluations;
    }
    times.last_t_ns = t_ns;
    times.last_evaluations = evaluations;
    times.count = count;
    if (sample_now) {
      append_sample(t_ns, evaluations);
      next_insert_sample_ =
          static_cast<std::uint64_t>(insert_events_) +
          kBaseInsertStride *
              static_cast<std::uint64_t>(sample_stride_);
    }
  }

  std::uint64_t elapsed_ns() const {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            autkit_clock::Clock::now() - start_)
            .count());
  }

  void decimate() {
    std::vector<SearchTimelineSample> kept;
    kept.reserve((samples_.size() + 2U) / 2U);
    std::map<int, std::size_t> changes_since_kept;
    for (std::size_t index = 0U; index < samples_.size(); ++index) {
      for (const auto &change : samples_[index].class_counts) {
        changes_since_kept[change.first] = change.second;
      }
      const bool keep = (index & 1U) == 0U ||
                        index + 1U == samples_.size();
      if (!keep) {
        continue;
      }
      SearchTimelineSample sample = std::move(samples_[index]);
      sample.class_counts.assign(
          changes_since_kept.begin(), changes_since_kept.end());
      changes_since_kept.clear();
      kept.push_back(std::move(sample));
    }
    samples_ = std::move(kept);
    sample_stride_ *= 2U;
    next_insert_sample_ =
        static_cast<std::uint64_t>(insert_events_) +
        kBaseInsertStride *
            static_cast<std::uint64_t>(sample_stride_);
    next_evaluation_sample_ +=
        kBaseEvaluationStride *
        static_cast<std::uint64_t>(sample_stride_);
    decimation_passes_ += 1U;
  }

  void append_sample(std::uint64_t t_ns,
                     std::uint64_t evaluations,
                     bool force = false) {
    if (!samples_.empty()) {
      const auto &last = samples_.back();
      if (!force && last.evaluations == evaluations &&
          pending_class_counts_.empty() &&
          last.discovery_rank == discovery_rank_.rank() &&
          last.retained_store_rank ==
              retained_store_rank_.rank()) {
        return;
      }
      t_ns = std::max(t_ns, last.t_ns);
      evaluations = std::max(evaluations, last.evaluations);
    }
    if (samples_.size() >= kMaxSamples) {
      decimate();
    }
    std::vector<std::pair<int, std::size_t>> changes;
    changes.assign(
        pending_class_counts_.begin(), pending_class_counts_.end());
    pending_class_counts_.clear();
    samples_.push_back(
        {t_ns,
         evaluations,
         std::move(changes),
         discovery_rank_.rank(),
         retained_store_rank_.rank()});
    if (samples_.size() > kMaxSamples) {
      decimate();
    }
  }

  std::uint64_t seed_ = 0U;
  bool enabled_ = false;
  bool started_ = false;
  autkit_clock::Clock::time_point start_{};
  std::size_t insert_events_ = 0U;
  std::size_t evaluation_sample_events_ = 0U;
  std::size_t decimation_passes_ = 0U;
  std::size_t sample_stride_ = 1U;
  std::uint64_t next_insert_sample_ = kBaseInsertStride;
  std::uint64_t next_evaluation_sample_ =
      kBaseEvaluationStride;
  bool recall_eligible_ = true;
  bool retained_store_rank_eligible_ = true;
  std::map<int, std::size_t> class_counts_;
  std::map<int, std::size_t> pending_class_counts_;
  std::map<int, RetainedClassTimes> retained_classes_;
  IncrementalPackedRank discovery_rank_;
  IncrementalPackedRank retained_store_rank_;
  int target_rank_ = 0;
  bool discovery_rank_complete_ = false;
  std::vector<SearchTimelineSample> samples_;
};

static inline void write_one_search_timeline_json(
    std::ostream &out, const BoundedSearchTimeline &timeline) {
  out << "{\"seed\":" << timeline.seed()
      << ",\"collection_enabled\":"
      << (timeline.enabled() ? "true" : "false")
      << ",\"recall_eligible\":"
      << (timeline.recall_eligible() ? "true" : "false")
      << ",\"retained_store_rank_eligible\":"
      << (timeline.retained_store_rank_eligible()
              ? "true"
              : "false")
      << ",\"class_counts_scope\":"
         "\"cumulative-distinct-discoveries\""
      << ",\"discovery_rank_scope\":"
         "\"cumulative-distinct-discoveries-capped-at-input-rank\""
      << ",\"retained_store_rank_scope\":"
         "\"mutable-native-retained-store-capped-at-input-rank\""
      << ",\"raw_retained_insert_events\":"
      << timeline.raw_insert_events()
      << ",\"evaluation_sample_events\":"
      << timeline.evaluation_sample_events()
      << ",\"decimation_passes\":"
      << timeline.decimation_passes()
      << ",\"final_sample_stride\":"
      << timeline.final_sample_stride()
      << ",\"sample_cap\":" << BoundedSearchTimeline::kMaxSamples
      << ",\"base_retained_insert_stride\":"
      << BoundedSearchTimeline::kBaseInsertStride
      << ",\"base_evaluation_stride\":"
      << BoundedSearchTimeline::kBaseEvaluationStride
      << ",\"first_retained_by_weight\":{";
  std::size_t first_index = 0U;
  for (const auto &entry : timeline.retained_classes()) {
    if (first_index++ != 0U) {
      out << ',';
    }
    out << '"' << entry.first << "\":{\"t_ns\":"
        << entry.second.first_t_ns << ",\"evaluations\":"
        << entry.second.first_evaluations << '}';
  }
  out << "},\"last_retained_by_weight\":{";
  std::size_t last_index = 0U;
  for (const auto &entry : timeline.retained_classes()) {
    if (last_index++ != 0U) {
      out << ',';
    }
    out << '"' << entry.first << "\":{\"t_ns\":"
        << entry.second.last_t_ns << ",\"evaluations\":"
        << entry.second.last_evaluations << ",\"count\":"
        << entry.second.count << '}';
  }
  out << "},\"samples\":[";
  const auto &samples = timeline.samples();
  std::map<int, std::size_t> cumulative_class_counts;
  for (std::size_t sample_index = 0U;
       sample_index < samples.size(); ++sample_index) {
    if (sample_index != 0U) {
      out << ',';
    }
    const auto &sample = samples[sample_index];
    for (const auto &change : sample.class_counts) {
      cumulative_class_counts[change.first] = change.second;
    }
    out << "{\"t_ns\":" << sample.t_ns
        << ",\"evaluations\":" << sample.evaluations
        << ",\"class_counts\":{";
    std::size_t class_index = 0U;
    for (const auto &entry : cumulative_class_counts) {
      if (entry.first <= 0 || entry.second == 0U) {
        continue;
      }
      if (class_index++ != 0U) {
        out << ',';
      }
      out << '"' << entry.first << "\":" << entry.second;
    }
    out << "},\"discovery_rank\":" << sample.discovery_rank
        << ",\"retained_store_rank\":"
        << sample.retained_store_rank << '}';
  }
  out << "]}";
}

// Re-read the retained store's rank once the search is over, so the single-seed
// timeline reports the rank of what was kept. It
// is a template on the state type, like `update_stability_state` in
// search_control.hpp. Only the single-seed shape is reconciled: with several seeds the
// per-seed timelines describe disjoint stores and there is no merged store rank
// to attribute to any one of them.
template <typename State>
static void reconcile_final_timeline_rank(State &state) {
  if (state.search_timelines.size() != 1U) {
    return;
  }
  state.search_timelines.front().reconcile_final_retained_store_rank(
      [&](auto &&visit) {
        state.row_store.for_each_row(
            [&](const std::uint64_t *row, std::size_t words, int) {
              visit(row, words);
            });
      });
}

static inline void write_search_timeline_fields(
    std::ostream &out,
    const std::vector<BoundedSearchTimeline> &timelines) {
  if (timelines.size() == 1U) {
    out << ",\"search_timeline_scope\":\"single-seed\""
        << ",\"search_timeline\":";
    write_one_search_timeline_json(out, timelines.front());
    return;
  }
  out << ",\"search_timeline_scope\":\"per-seed\""
      << ",\"search_timelines\":[";
  for (std::size_t index = 0U; index < timelines.size(); ++index) {
    if (index != 0U) {
      out << ',';
    }
    write_one_search_timeline_json(out, timelines[index]);
  }
  out << ']';
}

}  // namespace low_weight
