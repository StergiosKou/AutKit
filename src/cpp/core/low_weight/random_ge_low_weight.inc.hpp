// random_ge_low_weight.inc.hpp
// Native exact and randomized Gaussian-elimination low-weight codeword generators.
//
// This is the one intentional private core amalgamation: automorphisms.cpp includes
// it after defining Matrix/WeightResult internals. That enclosing translation
// unit is compiled exactly once as automorphism_core.o and linked by both adapters;
// neither the CLI adapter nor any binding includes algorithm implementation.

#include "../algebra/byte_row_packing.hpp"
#include "../algebra/deadline_clock.hpp"
#include "pair_scan.hpp"

// Allocation sizes in this file are controlled by code width, rank, trial
// count, or a combination of them.  Keep one saturating arithmetic primitive
// near the top of the amalgamation so every preflight and last-line guard uses
// identical overflow semantics.
static std::uint64_t saturating_add_bytes(std::uint64_t left,
                                          std::uint64_t right) {
  return low_weight::saturating_u64_add(left, right);
}

static std::uint64_t saturating_mul_bytes(std::uint64_t left,
                                          std::uint64_t right) {
  return low_weight::saturating_u64_mul(left, right);
}

static std::uint64_t saturating_sum_bytes(
    std::initializer_list<std::uint64_t> values) {
  std::uint64_t out = 0U;
  for (std::uint64_t value : values) {
    out = saturating_add_bytes(out, value);
  }
  return out;
}

// Shared result-boundary estimate for every automorphisms lane. Native emission
// briefly owns an ostringstream buffer and payload string; nanobind then owns
// that string together with the parsed Python graph. A captured .bmat also
// coexists with the Python bytes copy. Keep these transport terms separate
// from search storage so exhaustive, random, and external paths cannot each
// drift to a different underestimate.
static constexpr std::uint64_t kResultPayloadFixedBytes = 128ULL * 1024ULL;
static constexpr std::uint64_t kParsedPayloadEntryBytes = 512ULL;
static constexpr std::uint64_t kTimelinePayloadSampleCount =
    static_cast<std::uint64_t>(low_weight::BoundedSearchTimeline::kMaxSamples);

static std::uint64_t result_payload_serialization_sparse_bytes(
    std::uint64_t class_entries,
    std::uint64_t timeline_samples,
    std::uint64_t cumulative_timeline_class_entries) {
  return saturating_sum_bytes({
      kResultPayloadFixedBytes,
      saturating_mul_bytes(class_entries, kParsedPayloadEntryBytes),
      saturating_mul_bytes(timeline_samples, kParsedPayloadEntryBytes),
      saturating_mul_bytes(cumulative_timeline_class_entries,
                           kParsedPayloadEntryBytes),
  });
}

static std::uint64_t result_payload_serialization_bytes(
    std::uint64_t class_count,
    std::uint64_t timeline_samples) {
  return result_payload_serialization_sparse_bytes(
      class_count, timeline_samples,
      saturating_mul_bytes(class_count, timeline_samples));
}

// Upper bound for the compact JSON text itself. The larger helper above
// prices the parsed object graph; native binding serialization owns an
// ostringstream buffer and one returned string at the same time, while the
// later Python parse owns one JSON source string plus the parsed graph.
static std::uint64_t result_payload_json_text_sparse_bytes(
    std::uint64_t class_entries,
    std::uint64_t timeline_samples,
    std::uint64_t cumulative_timeline_class_entries) {
  static constexpr std::uint64_t kJsonFixedBytes = 64ULL * 1024ULL;
  static constexpr std::uint64_t kJsonEntryBytes = 128ULL;
  return saturating_sum_bytes({
      kJsonFixedBytes,
      saturating_mul_bytes(class_entries, kJsonEntryBytes),
      saturating_mul_bytes(timeline_samples, kJsonEntryBytes),
      saturating_mul_bytes(cumulative_timeline_class_entries,
                           kJsonEntryBytes),
  });
}

static std::uint64_t result_payload_json_text_bytes(
    std::uint64_t class_count,
    std::uint64_t timeline_samples) {
  return result_payload_json_text_sparse_bytes(
      class_count, timeline_samples,
      saturating_mul_bytes(class_count, timeline_samples));
}

static std::uint64_t captured_binary_blob_bytes(
    std::uint64_t rows,
    std::uint64_t words) {
  return saturating_add_bytes(
      32ULL,
      saturating_mul_bytes(
          saturating_mul_bytes(rows, words),
          static_cast<std::uint64_t>(sizeof(std::uint64_t))));
}

static std::uint64_t captured_result_transport_bytes(
    std::uint64_t rows,
    std::uint64_t words,
    bool capture_vectors_for_binding) {
  if (!capture_vectors_for_binding) {
    return 0U;
  }
  const std::uint64_t one_blob =
      captured_binary_blob_bytes(rows, words);
  // Native std::string plus the Python bytes constructed from it.
  return saturating_mul_bytes(one_blob, 2ULL);
}

// One shared contiguous packed-matrix owner serves the random, CC, and Stern
// kernels. Keeping the random lane on that slab preserves the one-allocation,
// cache-linear hot path while removing a second implementation of the same
// overflow and row-addressing rules.
using PackedMatrix = low_weight::Matrix;

static PackedMatrix pack_matrix_rows(const Matrix &A, std::size_t ncols) {
  if (A.empty() || ncols == 0U) {
    return PackedMatrix();
  }
  PackedMatrix P(A.size(), ncols);
  for (std::size_t i = 0; i < A.size(); ++i) {
    const auto &row = A[i];
    const std::size_t lim = std::min<std::size_t>(ncols, row.size());
    byte_pack::pack_byte_row(
        row.data(), lim, ncols, P.row(i),
        byte_pack::BinaryBytePolicy::NonzeroIsOne);
  }
  return P;
}

// An [X|Z] search (tb=2) samples the rows' tripled lift [X|Z|X+Z] and returns their first 2n columns. The X+Z column
// is a third axis of each qubit with the same Pauli weight, so a qubit's pivots can be any two of X, Z and X+Z, as on
// tripled input. On [X|Z] alone the two pivots of a qubit are its X and Z columns, a Y there has a 1 on both, and a
// word with Y on pivot qubits is never a row of the elimination: Y-heavy words come out far less often (Stern's [X|Z]
// route lifts the same way). A permutation schedule names [X|Z] columns, so a scheduled search stays on them.
static bool random_ge_lifts_two_blocks(int tb, std::size_t ncols, bool use_schedule) {
  return tb == 2 && ncols > 0U && ncols % 2U == 0U && !use_schedule;
}

// [X|Z] rows over `ncols` = 2q columns as [X|Z|X+Z] rows over 3q columns.
static PackedMatrix tripled_lift(const PackedMatrix &rows, std::size_t ncols) {
  return low_weight::tripled_lift_matrix(rows, ncols);
}

// Writes the low `ncols` bits of `src` into `dst`, one 0/1 byte per column.
template <typename DstRow>
static inline void unpack_packed_words_into(const std::uint64_t *src,
                                            std::size_t ncols,
                                            DstRow &dst) {
  if (ncols == 0U) {
    return;
  }
  byte_pack::unpack_row(src, ncols, dst.data());
}

static inline void unpack_packed_words_to_row(const std::uint64_t *src,
                                              std::size_t ncols,
                                              Row &dst) {
  if (dst.size() != ncols) {
    dst.assign(ncols, 0U);
  }
  unpack_packed_words_into(src, ncols, dst);
}

static inline void unpack_packed_words_to_row(const std::uint64_t *src,
                                              std::size_t ncols,
                                              Matrix::RowView dst) {
  unpack_packed_words_into(src, ncols, dst);
}

static inline std::size_t packed_row_count(std::size_t packed_size, std::size_t words) {
  if (words == 0U) {
    return 0U;
  }
  return packed_size / words;
}

static std::size_t weight_result_row_count(const WeightResult &w) {
  if (!w.rows.empty()) {
    return w.rows.size();
  }
  if (w.packed_words > 0U && !w.packed_rows.empty()) {
    return packed_row_count(w.packed_rows.size(), w.packed_words);
  }
  return 0U;
}

struct ResultWeightCounts {
  WeightCountHistogram hamming;
  WeightCountHistogram block_support;
};


static ResultWeightCounts weight_counts_for_weight_result(
    const WeightResult &w,
    int tb) {
  ResultWeightCounts counts;
  const bool dense = !w.rows.empty();
  const bool packed =
      !dense && w.packed_words > 0U && !w.packed_rows.empty();
  if (!dense && !packed) {
    return counts;
  }

  const std::size_t ncols =
      dense ? w.rows.front().size() : w.packed_ncols;
  counts.hamming.assign(ncols + 1U, 0U);
  counts.block_support.assign(ncols + 1U, 0U);
  const bool distinct_block_metric =
      tb > 1 && static_cast<std::size_t>(tb) <= ncols &&
      (ncols % static_cast<std::size_t>(tb)) == 0U;

  const auto add = [&](const low_weight::HammingBlockSupportWeight &weights) {
    if (weights.hamming >= 0 &&
        static_cast<std::size_t>(weights.hamming) < counts.hamming.size()) {
      ++counts.hamming[static_cast<std::size_t>(weights.hamming)];
    }
    if (weights.block_support >= 0 &&
        static_cast<std::size_t>(weights.block_support) <
            counts.block_support.size()) {
      ++counts.block_support[static_cast<std::size_t>(
          weights.block_support)];
    }
  };

  if (dense) {
    for (const auto &row : w.rows) {
      add(byte_ops::hamming_and_block_support(row.data(), row.size(), tb));
    }
  } else {
    const std::size_t nrows =
        packed_row_count(w.packed_rows.size(), w.packed_words);
    const auto row_at = [&w](std::size_t i) {
      return w.packed_rows.data() + i * w.packed_words;
    };
    if (distinct_block_metric) {
      // One layout for every row (built with tb a constant for two and three blocks).
      packed_block_support::hamming_and_support_rows(nrows, row_at, ncols, tb, add);
    } else {
      for (std::size_t i = 0U; i < nrows; ++i) {
        const int hamming = low_weight::metric_weight(
            row_at(i), w.packed_words, ncols, 1);
        add({hamming, hamming});
      }
    }
  }
  return counts;
}

static void set_result_weight_counts(AutomorphismRunResult &result,
                                     const WeightResult &lw,
                                     int tb) {
  ResultWeightCounts counts = weight_counts_for_weight_result(lw, tb);
  result.weight_counts = std::move(counts.hamming);
  result.tb_weight_counts = std::move(counts.block_support);
  if (tb <= 1 && result.weight_counts.empty() &&
      !lw.weight_counts.empty()) {
    result.weight_counts = lw.weight_counts;
  }
  if (result.tb_weight_counts.empty() && !lw.weight_counts.empty()) {
    result.tb_weight_counts = lw.weight_counts;
  }
}

// `tb` is mandatory: the counts handed in are already in the search metric, and
// the summary must carry the name of that metric so the store header cannot
// present a block-support distribution under a Hamming label.
static low_weight::WeightSummary weight_summary_from_counts(
    std::size_t cols,
    const WeightCountHistogram &counts,
    int tb) {
  low_weight::WeightSummary out;
  out.metric = (tb > 1 && cols > 0U) ? "block-support" : "hamming";
  out.counts.assign(cols + 1U, 0);
  const std::size_t limit = std::min(counts.size(), out.counts.size());
  for (std::size_t weight = 0U; weight < limit; ++weight) {
    if (counts[weight] == 0U) {
      continue;
    }
    out.counts[weight] = static_cast<int>(std::min<std::size_t>(
        counts[weight],
        static_cast<std::size_t>(std::numeric_limits<int>::max())));
    const int weight_int = static_cast<int>(weight);
    if (out.min_weight == 0 || weight_int < out.min_weight) {
      out.min_weight = weight_int;
    }
    if (weight_int > out.max_weight) {
      out.max_weight = weight_int;
    }
  }
  return out;
}

static void pack_dense_row_to_exact_bytes(Matrix::ConstRowView row,
                                          std::size_t cols,
                                          std::vector<std::uint8_t> &buffer) {
  const std::size_t bytes_per_row = (cols + 7U) / 8U;
  buffer.assign(bytes_per_row, 0U);
  for (std::size_t bit = 0; bit < cols && bit < row.size(); ++bit) {
    if (row[bit] != 0U) {
      buffer[bit >> 3U] |= static_cast<std::uint8_t>(1U << (bit & 7U));
    }
  }
}

static codeword_store::StoreWriteResult write_weight_result_codeword_store(
    const std::string &path,
    const WeightResult &lw,
    std::size_t cols,
    const WeightCountHistogram &weight_counts,
    const std::vector<int> &retained_weight_classes,
    const std::string &method,
    const std::string &transport,
    const std::string &stop_reason,
    int tb) {
  const std::size_t row_count = weight_result_row_count(lw);
  const low_weight::WeightSummary summary = weight_summary_from_counts(cols, weight_counts, tb);
  if (!lw.rows.empty()) {
    return codeword_store::write_generated_packed_codeword_store(
        path,
        cols,
        row_count,
        summary,
        retained_weight_classes,
        method,
        transport,
        stop_reason,
        [&](std::size_t row_index, std::vector<std::uint8_t> &buffer) {
          pack_dense_row_to_exact_bytes(lw.rows[row_index], cols, buffer);
        });
  }
  return codeword_store::write_generated_packed_codeword_store(
      path,
      cols,
      row_count,
      summary,
      retained_weight_classes,
      method,
      transport,
      stop_reason,
      [&](std::size_t row_index, std::vector<std::uint8_t> &buffer) {
        codeword_store::fill_packed_row_buffer(
            lw.packed_rows.data() + row_index * lw.packed_words, lw.packed_words, cols, buffer);
      });
}

static void unpack_packed_matrix_to_rows(const std::vector<std::uint64_t> &packed,
                                         std::size_t nrows,
                                         std::size_t ncols,
                                         std::size_t words,
                                         Matrix &out_rows,
                                         int worker_threads,
                                         std::size_t block_rows = 256U,
                                         std::size_t extra_rows = 0U) {
  if (nrows == 0U || ncols == 0U || words == 0U) {
    out_rows = Matrix(nrows, ncols);
    return;
  }
  // Allocate the zeroed slab once, with room for `extra_rows` appended later,
  // and without a width-sized temporary row.
  out_rows = Matrix(0U, ncols);
  if (extra_rows > std::numeric_limits<std::size_t>::max() - nrows) {
    throw std::length_error("materialized row reserve overflow");
  }
  out_rows.reserve(nrows + extra_rows);
  out_rows.resize_rows(nrows);
#if defined(_OPENMP)
  (void)block_rows;
  const int unpack_threads = std::max(1, worker_threads);
  const bool use_omp_unpack =
      (unpack_threads > 1 && nrows >= 512U && words >= 2U && !omp_in_parallel());
#pragma omp parallel for schedule(static) if(use_omp_unpack) num_threads(unpack_threads)
  for (long long rll = 0; rll < static_cast<long long>(nrows); ++rll) {
#if defined(AUTKIT_TEST_UNPACK_ROW)
    AUTKIT_TEST_UNPACK_ROW();
#endif
    const std::size_t r = static_cast<std::size_t>(rll);
    const std::uint64_t *src = packed.data() + r * words;
    unpack_packed_words_to_row(src, ncols, out_rows[r]);
  }
#else
  (void)worker_threads;
  (void)block_rows;
  for (std::size_t r = 0U; r < nrows; ++r) {
    const std::uint64_t *src = packed.data() + r * words;
    unpack_packed_words_to_row(src, ncols, out_rows[r]);
  }
#endif
}

// `extra_rows`: rows appended right after (the B block), allocated with the
// materialized rows so the append does not grow the slab.
static void materialize_weight_result_rows(WeightResult &w,
                                           int memory_budget_mb,
                                           std::size_t extra_rows = 0U) {
  constexpr std::size_t block_rows = 256U;
  if (!w.rows.empty()) {
    return;
  }
  if (w.packed_words == 0U || w.packed_ncols == 0U || w.packed_rows.empty()) {
    return;
  }
  const std::size_t nrows = packed_row_count(w.packed_rows.size(), w.packed_words);
  const std::uint64_t bytes_mat = saturating_add_bytes(
      saturating_mul_bytes(saturating_add_bytes(static_cast<std::uint64_t>(nrows),
                                                static_cast<std::uint64_t>(extra_rows)),
                           static_cast<std::uint64_t>(w.packed_ncols)),
      static_cast<std::uint64_t>(sizeof(Matrix)));
  const std::uint64_t bytes_packed = saturating_mul_bytes(
      static_cast<std::uint64_t>(w.packed_rows.size()),
      static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  enforce_memory_budget(
      saturating_add_bytes(bytes_packed, bytes_mat),
      memory_budget_mb,
      "packed and materialized vectors");
  unpack_packed_matrix_to_rows(
      w.packed_rows, nrows, w.packed_ncols, w.packed_words, w.rows,
      w.effective_threads > 0 ? w.effective_threads : resolve_worker_threads(w.requested_threads),
      block_rows, extra_rows);
  w.packed_lazy = false;
  // Release packed storage once dense rows own the result.
  decltype(w.packed_rows) released_packed_rows;
  w.packed_rows.swap(released_packed_rows);
  w.packed_words = 0U;
  w.packed_ncols = 0U;
}

struct BlockAugmentationMemoryPreflight {
  bool feasible = false;
  std::string refusal_reason;
  std::uint64_t peak_bytes = 0U;
  std::uint64_t b_matrix_bytes = 0U;
};

// `--add-b` builds n/tb dense rows of width n after the low-weight search.
// That is quadratic in the degree and, during vector growth, old and new slabs
// can coexist. Account for the full live process-owned matrix set before
// materializing packed output or allocating B.
static BlockAugmentationMemoryPreflight preflight_block_augmentation(
    const Matrix &input_rows,
    const Matrix *external_input_rows,
    const Matrix &vector_basis,
    const Matrix &checks,
    const WeightResult &lw,
    std::size_t cols,
    int tb,
    bool add_b,
    bool add_b_to_checks,
    int memory_budget_mb,
    bool write_native_store,
    bool stream_dump,
    bool write_cayley_backend_inputs) {
  BlockAugmentationMemoryPreflight plan;
  const std::uint64_t maximum =
      std::numeric_limits<std::uint64_t>::max();
  if (tb <= 1 || (!add_b && !add_b_to_checks)) {
    plan.feasible = true;
    return plan;
  }
  if (cols == std::numeric_limits<std::size_t>::max() ||
      cols % static_cast<std::size_t>(tb) != 0U) {
    plan.refusal_reason = cols == std::numeric_limits<std::size_t>::max()
                              ? "address-space-unrepresentable"
                              : "invalid-block-layout";
    plan.peak_bytes = maximum;
    return plan;
  }
  const std::uint64_t n = static_cast<std::uint64_t>(cols);
  const std::uint64_t b_rows =
      n / static_cast<std::uint64_t>(tb);
  plan.b_matrix_bytes = saturating_mul_bytes(b_rows, n);
  const std::uint64_t input_bytes =
      static_cast<std::uint64_t>(input_rows.capacity_bytes());
  const std::uint64_t external_input_bytes =
      external_input_rows == nullptr
          ? 0ULL
          : static_cast<std::uint64_t>(
                external_input_rows->capacity_bytes());
  const std::uint64_t basis_bytes =
      static_cast<std::uint64_t>(vector_basis.capacity_bytes());
  const std::uint64_t checks_bytes =
      static_cast<std::uint64_t>(checks.capacity_bytes());
  const std::uint64_t lw_rows = static_cast<std::uint64_t>(
      weight_result_row_count(lw));
  const std::uint64_t final_lw_rows = saturating_add_bytes(
      lw_rows, add_b ? b_rows : 0ULL);
  // Packed (or no) rows are materialized with room for B, and an empty owner
  // takes B at its exact size: either way one allocation of the final size.
  const std::uint64_t lw_dense_capacity_bytes =
      lw.rows.empty()
          ? saturating_mul_bytes(final_lw_rows, n)
          : static_cast<std::uint64_t>(lw.rows.capacity_bytes());
  const std::uint64_t lw_packed_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(lw.packed_rows.capacity()),
      static_cast<std::uint64_t>(sizeof(std::uint64_t)));

  const std::uint64_t final_lw_size_bytes =
      saturating_mul_bytes(final_lw_rows, n);
  const std::uint64_t final_lw_capacity_bytes =
      final_lw_size_bytes <= lw_dense_capacity_bytes
          ? lw_dense_capacity_bytes
          : saturating_mul_bytes(final_lw_size_bytes, 2ULL);
  const std::uint64_t final_check_rows = saturating_add_bytes(
      static_cast<std::uint64_t>(checks.size()),
      add_b_to_checks ? b_rows : 0ULL);
  const std::uint64_t final_checks_size_bytes =
      saturating_mul_bytes(final_check_rows, n);
  const std::uint64_t final_checks_capacity_bytes =
      final_checks_size_bytes <= checks_bytes
          ? checks_bytes
          : saturating_mul_bytes(final_checks_size_bytes, 2ULL);

  // Account for every low-weight owner that survives the search. The sparse
  // timeline estimate mirrors the randomized planner: four map-node
  // allowances cover persistent/decimation maps, two sparse/sample factors
  // cover growth transients, and two incremental rank trackers remain live.
  const std::uint64_t words =
      n / 64ULL + (n % 64ULL == 0ULL ? 0ULL : 1ULL);
  const std::uint64_t one_timeline_rank_tracker_bytes =
      saturating_sum_bytes({
          saturating_mul_bytes(
              saturating_mul_bytes(words, 64ULL), sizeof(int)),
          saturating_mul_bytes(
              saturating_mul_bytes(
                  saturating_add_bytes(
                      static_cast<std::uint64_t>(vector_basis.size()), 1ULL),
                  words),
              sizeof(std::uint64_t)),
      });
  std::uint64_t timeline_native_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(lw.search_timelines.capacity()),
      static_cast<std::uint64_t>(
          sizeof(low_weight::BoundedSearchTimeline)));
  std::uint64_t timeline_first_entries = 0U;
  std::uint64_t timeline_sample_entries = 0U;
  std::uint64_t timeline_cumulative_entries = 0U;
  for (const auto &timeline : lw.search_timelines) {
    const std::uint64_t classes = static_cast<std::uint64_t>(
        timeline.retained_classes().size());
    const std::uint64_t samples = static_cast<std::uint64_t>(
        timeline.samples().size());
    std::uint64_t delta_capacity = 0U;
    for (const auto &sample : timeline.samples()) {
      delta_capacity = saturating_add_bytes(
          delta_capacity,
          static_cast<std::uint64_t>(sample.class_counts.capacity()));
    }
    // Each class appears in the first- and the last-insert maps.
    timeline_first_entries = saturating_add_bytes(
        timeline_first_entries, 2U * classes);
    timeline_sample_entries = saturating_add_bytes(
        timeline_sample_entries, samples);
    // Every emitted cumulative map is a subset of the exact first-retained
    // keys. C*S is allocation-free to compute and safely bounds JSON replay.
    timeline_cumulative_entries = saturating_add_bytes(
        timeline_cumulative_entries,
        saturating_mul_bytes(classes, samples));
    timeline_native_bytes = saturating_add_bytes(
        timeline_native_bytes,
        saturating_sum_bytes({
            saturating_mul_bytes(classes, 4ULL * 64ULL),
            saturating_mul_bytes(
                saturating_mul_bytes(delta_capacity, 2ULL),
                static_cast<std::uint64_t>(
                    sizeof(std::pair<int, std::size_t>))),
            saturating_mul_bytes(
                saturating_mul_bytes(
                    static_cast<std::uint64_t>(
                        timeline.samples().capacity()),
                    2ULL),
                static_cast<std::uint64_t>(
                    sizeof(low_weight::SearchTimelineSample))),
            saturating_mul_bytes(one_timeline_rank_tracker_bytes, 2ULL),
        }));
  }
  const std::uint64_t runtime_class_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.retained_weight_classes.capacity()),
          sizeof(int)),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.rank_supporting_weight_classes.capacity()),
          sizeof(int)),
  });
  const std::uint64_t result_class_copy_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          static_cast<std::uint64_t>(lw.retained_weight_classes.size()),
          sizeof(int)),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.rank_supporting_weight_classes.size()),
          sizeof(int)),
  });
  const std::uint64_t existing_histogram_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(lw.weight_counts.capacity()),
      sizeof(std::size_t));
  const std::uint64_t histogram_slots = saturating_add_bytes(n, 1ULL);
  const std::uint64_t one_result_histogram_bytes = saturating_mul_bytes(
      histogram_slots, sizeof(std::size_t));
  const std::uint64_t result_histogram_bytes = saturating_mul_bytes(
      one_result_histogram_bytes, 2ULL);
  const std::uint64_t runtime_nonpacked_auxiliary_bytes =
      saturating_sum_bytes({runtime_class_bytes, timeline_native_bytes,
                            existing_histogram_bytes});

  // Packed materialization, B construction and both appends are distinct
  // phases. G_for_vectors is still live here; it is released only after the
  // fallback decision, before dumps/backends/capture.
  const std::uint64_t augmentation_matrix_base_bytes =
      saturating_sum_bytes({input_bytes, external_input_bytes, basis_bytes,
                            checks_bytes,
                            runtime_nonpacked_auxiliary_bytes});
  const std::uint64_t materialization_peak = saturating_sum_bytes(
      {augmentation_matrix_base_bytes, lw_packed_bytes,
       lw_dense_capacity_bytes});
  const std::uint64_t b_construction_peak = saturating_sum_bytes(
      {augmentation_matrix_base_bytes, final_lw_capacity_bytes,
       plan.b_matrix_bytes});
  std::uint64_t append_vectors_peak = b_construction_peak;
  if (add_b && final_lw_capacity_bytes > lw_dense_capacity_bytes) {
    append_vectors_peak = saturating_sum_bytes(
        {augmentation_matrix_base_bytes, lw_dense_capacity_bytes,
         final_lw_capacity_bytes, plan.b_matrix_bytes});
  }
  std::uint64_t append_checks_peak = b_construction_peak;
  if (add_b_to_checks) {
    append_checks_peak = saturating_sum_bytes(
        {input_bytes, external_input_bytes, basis_bytes,
         runtime_nonpacked_auxiliary_bytes, plan.b_matrix_bytes,
         final_lw_capacity_bytes, checks_bytes,
         final_checks_capacity_bytes});
  }

  // B can add at most one nonzero class to each histogram. It does not change
  // retention/rank lists or search timelines because augmentation is a
  // post-search operation.
  const std::uint64_t hamming_classes_before =
      std::min(lw_rows, histogram_slots);
  const std::uint64_t block_histogram_slots = saturating_add_bytes(
      n / static_cast<std::uint64_t>(tb), 1ULL);
  const std::uint64_t block_classes_before =
      std::min(lw_rows, block_histogram_slots);
  const std::uint64_t hamming_classes =
      add_b && hamming_classes_before < histogram_slots
          ? hamming_classes_before + 1ULL
          : hamming_classes_before;
  const std::uint64_t block_classes =
      add_b && block_classes_before < block_histogram_slots
          ? block_classes_before + 1ULL
          : block_classes_before;
  const std::uint64_t result_class_occurrences = saturating_sum_bytes({
      saturating_mul_bytes(block_classes, 4ULL),
      saturating_mul_bytes(hamming_classes, 2ULL),
      static_cast<std::uint64_t>(lw.retained_weight_classes.size()),
      static_cast<std::uint64_t>(
          lw.rank_supporting_weight_classes.size()),
  });
  const std::uint64_t payload_class_entries = saturating_add_bytes(
      result_class_occurrences, timeline_first_entries);
  // This shared disclosure is transport-portable. Price the
  // largest supported result boundary (binding capture + JSON parse + bytes
  // copy) for CLI, file and nanobind callers alike, then also take the maximum
  // with route-specific store/dump scratch. Identical work therefore has one
  // admission contract and one telemetry value across transports.
  const std::uint64_t parsed_payload_bytes =
      result_payload_serialization_sparse_bytes(
          payload_class_entries, timeline_sample_entries,
          timeline_cumulative_entries);
  const std::uint64_t json_text_bytes =
      result_payload_json_text_sparse_bytes(
          payload_class_entries, timeline_sample_entries,
          timeline_cumulative_entries);
  const std::uint64_t one_blob_bytes =
      captured_binary_blob_bytes(final_lw_rows, words);
  static constexpr std::uint64_t kStreamedOutputScratchBytes =
      64ULL * 1024ULL;
  const std::uint64_t store_scratch_bytes =
      write_native_store
          ? saturating_add_bytes(
                kStreamedOutputScratchBytes,
                saturating_add_bytes(n, 7ULL) / 8ULL)
          : 0ULL;
  const std::uint64_t dump_scratch_bytes =
      stream_dump ? kStreamedOutputScratchBytes : 0ULL;

  const std::uint64_t post_search_matrix_bytes = saturating_sum_bytes({
      input_bytes, external_input_bytes, final_checks_capacity_bytes,
      final_lw_capacity_bytes,
  });
  const std::uint64_t core_result_live_bytes = saturating_sum_bytes({
      post_search_matrix_bytes,
      runtime_class_bytes,
      timeline_native_bytes,
      existing_histogram_bytes,
      result_class_copy_bytes,
      result_histogram_bytes,
  });
  const std::uint64_t core_result_peak = saturating_add_bytes(
      core_result_live_bytes,
      std::max(one_blob_bytes, store_scratch_bytes));
  const std::uint64_t core_dump_peak = saturating_sum_bytes({
      post_search_matrix_bytes,
      runtime_class_bytes,
      timeline_native_bytes,
      existing_histogram_bytes,
      dump_scratch_bytes,
  });
  const std::uint64_t cayley_peak = write_cayley_backend_inputs
                                        ? saturating_add_bytes(
                                              core_result_live_bytes,
                                              kStreamedOutputScratchBytes)
                                        : 0ULL;

  // Once run_automorphism_core_result returns, only decoded adapter inputs,
  // result state, one native blob and the two native JSON text owners coexist.
  // Python parsing and the bytes copy are later disjoint phases.
  const std::uint64_t post_core_result_state_bytes = saturating_sum_bytes({
      result_histogram_bytes,
      result_class_copy_bytes,
      timeline_native_bytes,
  });
  const std::uint64_t post_core_peak = saturating_sum_bytes({
      input_bytes,
      external_input_bytes,
      post_core_result_state_bytes,
      one_blob_bytes,
      saturating_mul_bytes(json_text_bytes, 2ULL),
  });
  const std::uint64_t binding_parse_peak = saturating_sum_bytes(
      {one_blob_bytes, parsed_payload_bytes,
       saturating_mul_bytes(json_text_bytes, 2ULL)});
  const std::uint64_t binding_copy_peak = saturating_sum_bytes(
      {parsed_payload_bytes, saturating_mul_bytes(one_blob_bytes, 2ULL)});

  plan.peak_bytes = std::max(
      {materialization_peak, b_construction_peak, append_vectors_peak,
       append_checks_peak, core_result_peak, core_dump_peak, cayley_peak,
       post_core_peak, binding_parse_peak, binding_copy_peak});
  const std::uint64_t budget_bytes =
      memory_budget_mb > 0
          ? saturating_mul_bytes(static_cast<std::uint64_t>(memory_budget_mb),
                                 1024ULL * 1024ULL)
          : 0U;
  if (plan.peak_bytes == maximum ||
      plan.b_matrix_bytes > static_cast<std::uint64_t>(
                                std::vector<std::uint8_t>().max_size())) {
    plan.refusal_reason = "address-space-unrepresentable";
    return plan;
  }
  plan.feasible = budget_bytes > 0U && plan.peak_bytes <= budget_bytes;
  if (!plan.feasible) {
    plan.refusal_reason = "memory-budget";
  }
  return plan;
}

static std::string block_augmentation_preflight_failure_message(
    const BlockAugmentationMemoryPreflight &plan,
    int memory_budget_mb) {
  std::ostringstream message;
  message << "B-matrix augmentation refused by memory preflight: "
          << plan.refusal_reason << " (B_bytes=" << plan.b_matrix_bytes
          << ", estimated_peak_bytes=" << plan.peak_bytes
          << ", memory_budget_bytes="
          << saturating_mul_bytes(
                 static_cast<std::uint64_t>(std::max(0, memory_budget_mb)),
                 1024ULL * 1024ULL)
          << ")";
  return message.str();
}

static inline void bitslice64_swap_and_elim_default(
    std::uint64_t *col_masks, std::size_t ncols, unsigned r, unsigned pivot,
    std::uint64_t swap_bits, std::uint64_t elim_rows) {
  std::size_t j = 0U;
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
  const uint64x2_t v_bit_r = vdupq_n_u64(1ULL << r);
  const uint64x2_t v_bit_p = vdupq_n_u64(1ULL << pivot);
  const uint64x2_t v_swap = vdupq_n_u64(swap_bits);
  const uint64x2_t v_elim = vdupq_n_u64(elim_rows);
  for (; j + 4U <= ncols; j += 4U) {
    uint64x2_t m0 = vld1q_u64(col_masks + j);
    uint64x2_t m1 = vld1q_u64(col_masks + j + 2U);
    const uint64x2_t r0 = vceqq_u64(vandq_u64(m0, v_bit_r), v_bit_r);
    const uint64x2_t p0 = vceqq_u64(vandq_u64(m0, v_bit_p), v_bit_p);
    const uint64x2_t r1 = vceqq_u64(vandq_u64(m1, v_bit_r), v_bit_r);
    const uint64x2_t p1 = vceqq_u64(vandq_u64(m1, v_bit_p), v_bit_p);
    m0 = veorq_u64(m0, veorq_u64(vandq_u64(veorq_u64(r0, p0), v_swap),
                                 vandq_u64(p0, v_elim)));
    m1 = veorq_u64(m1, veorq_u64(vandq_u64(veorq_u64(r1, p1), v_swap),
                                 vandq_u64(p1, v_elim)));
    vst1q_u64(col_masks + j, m0);
    vst1q_u64(col_masks + j + 2U, m1);
  }
  for (; j + 2U <= ncols; j += 2U) {
    uint64x2_t m0 = vld1q_u64(col_masks + j);
    const uint64x2_t r0 = vceqq_u64(vandq_u64(m0, v_bit_r), v_bit_r);
    const uint64x2_t p0 = vceqq_u64(vandq_u64(m0, v_bit_p), v_bit_p);
    m0 = veorq_u64(m0, veorq_u64(vandq_u64(veorq_u64(r0, p0), v_swap),
                                 vandq_u64(p0, v_elim)));
    vst1q_u64(col_masks + j, m0);
  }
#endif
  for (; j < ncols; ++j) {
    std::uint64_t mask = col_masks[j];
    const std::uint64_t diff = ((mask >> r) ^ (mask >> pivot)) & 1ULL;
    mask ^= (0ULL - diff) & swap_bits;
    const std::uint64_t has_r = (mask >> r) & 1ULL;
    mask ^= (0ULL - has_r) & elim_rows;
    col_masks[j] = mask;
  }
}

static inline void bitslice64_elim_default(
    std::uint64_t *col_masks, std::size_t ncols, unsigned r,
    std::uint64_t elim_rows) {
  std::size_t j = 0U;
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
  const uint64x2_t v_bit_r = vdupq_n_u64(1ULL << r);
  const uint64x2_t v_elim = vdupq_n_u64(elim_rows);
  for (; j + 4U <= ncols; j += 4U) {
    uint64x2_t m0 = vld1q_u64(col_masks + j);
    uint64x2_t m1 = vld1q_u64(col_masks + j + 2U);
    const uint64x2_t r0 = vceqq_u64(vandq_u64(m0, v_bit_r), v_bit_r);
    const uint64x2_t r1 = vceqq_u64(vandq_u64(m1, v_bit_r), v_bit_r);
    vst1q_u64(col_masks + j, veorq_u64(m0, vandq_u64(r0, v_elim)));
    vst1q_u64(col_masks + j + 2U, veorq_u64(m1, vandq_u64(r1, v_elim)));
  }
  for (; j + 2U <= ncols; j += 2U) {
    uint64x2_t m0 = vld1q_u64(col_masks + j);
    const uint64x2_t r0 = vceqq_u64(vandq_u64(m0, v_bit_r), v_bit_r);
    vst1q_u64(col_masks + j, veorq_u64(m0, vandq_u64(r0, v_elim)));
  }
#endif
  for (; j < ncols; ++j) {
    const std::uint64_t has_r = (col_masks[j] >> r) & 1ULL;
    col_masks[j] ^= (0ULL - has_r) & elim_rows;
  }
}

#if defined(AUTKIT_SIMD_HAS_AVX2)
AUTKIT_AVX2_TARGET static inline void bitslice64_swap_and_elim_avx2(
    std::uint64_t *col_masks, std::size_t ncols, unsigned r, unsigned pivot,
    std::uint64_t swap_bits, std::uint64_t elim_rows) {
  const __m256i v_bit_r = _mm256_set1_epi64x(static_cast<long long>(1ULL << r));
  const __m256i v_bit_p = _mm256_set1_epi64x(static_cast<long long>(1ULL << pivot));
  const __m256i v_swap = _mm256_set1_epi64x(static_cast<long long>(swap_bits));
  const __m256i v_elim = _mm256_set1_epi64x(static_cast<long long>(elim_rows));
  std::size_t j = 0U;
  for (; j + 8U <= ncols; j += 8U) {
    __m256i m0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(col_masks + j));
    __m256i m1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(col_masks + j + 4U));
    const __m256i r0 = _mm256_cmpeq_epi64(_mm256_and_si256(m0, v_bit_r), v_bit_r);
    const __m256i p0 = _mm256_cmpeq_epi64(_mm256_and_si256(m0, v_bit_p), v_bit_p);
    const __m256i r1 = _mm256_cmpeq_epi64(_mm256_and_si256(m1, v_bit_r), v_bit_r);
    const __m256i p1 = _mm256_cmpeq_epi64(_mm256_and_si256(m1, v_bit_p), v_bit_p);
    m0 = _mm256_xor_si256(m0, _mm256_xor_si256(_mm256_and_si256(_mm256_xor_si256(r0, p0), v_swap),
                                               _mm256_and_si256(p0, v_elim)));
    m1 = _mm256_xor_si256(m1, _mm256_xor_si256(_mm256_and_si256(_mm256_xor_si256(r1, p1), v_swap),
                                               _mm256_and_si256(p1, v_elim)));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(col_masks + j), m0);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(col_masks + j + 4U), m1);
  }
  for (; j + 4U <= ncols; j += 4U) {
    __m256i m0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(col_masks + j));
    const __m256i r0 = _mm256_cmpeq_epi64(_mm256_and_si256(m0, v_bit_r), v_bit_r);
    const __m256i p0 = _mm256_cmpeq_epi64(_mm256_and_si256(m0, v_bit_p), v_bit_p);
    m0 = _mm256_xor_si256(m0, _mm256_xor_si256(_mm256_and_si256(_mm256_xor_si256(r0, p0), v_swap),
                                               _mm256_and_si256(p0, v_elim)));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(col_masks + j), m0);
  }
  for (; j < ncols; ++j) {
    std::uint64_t mask = col_masks[j];
    const std::uint64_t diff = ((mask >> r) ^ (mask >> pivot)) & 1ULL;
    mask ^= (0ULL - diff) & swap_bits;
    const std::uint64_t has_r = (mask >> r) & 1ULL;
    mask ^= (0ULL - has_r) & elim_rows;
    col_masks[j] = mask;
  }
}

AUTKIT_AVX2_TARGET static inline void bitslice64_elim_avx2(
    std::uint64_t *col_masks, std::size_t ncols, unsigned r,
    std::uint64_t elim_rows) {
  const __m256i v_bit_r = _mm256_set1_epi64x(static_cast<long long>(1ULL << r));
  const __m256i v_elim = _mm256_set1_epi64x(static_cast<long long>(elim_rows));
  std::size_t j = 0U;
  for (; j + 8U <= ncols; j += 8U) {
    __m256i m0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(col_masks + j));
    __m256i m1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(col_masks + j + 4U));
    const __m256i r0 = _mm256_cmpeq_epi64(_mm256_and_si256(m0, v_bit_r), v_bit_r);
    const __m256i r1 = _mm256_cmpeq_epi64(_mm256_and_si256(m1, v_bit_r), v_bit_r);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(col_masks + j),
                        _mm256_xor_si256(m0, _mm256_and_si256(r0, v_elim)));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(col_masks + j + 4U),
                        _mm256_xor_si256(m1, _mm256_and_si256(r1, v_elim)));
  }
  for (; j + 4U <= ncols; j += 4U) {
    __m256i m0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(col_masks + j));
    const __m256i r0 = _mm256_cmpeq_epi64(_mm256_and_si256(m0, v_bit_r), v_bit_r);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(col_masks + j),
                        _mm256_xor_si256(m0, _mm256_and_si256(r0, v_elim)));
  }
  for (; j < ncols; ++j) {
    const std::uint64_t has_r = (col_masks[j] >> r) & 1ULL;
    col_masks[j] ^= (0ULL - has_r) & elim_rows;
  }
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
AUTKIT_AVX512_BWVL_TARGET static inline void bitslice64_swap_and_elim_avx512(
    std::uint64_t *col_masks, std::size_t ncols, unsigned r, unsigned pivot,
    std::uint64_t swap_bits, std::uint64_t elim_rows) {
  const __m512i v_bit_r = _mm512_set1_epi64(static_cast<long long>(1ULL << r));
  const __m512i v_bit_p = _mm512_set1_epi64(static_cast<long long>(1ULL << pivot));
  const __m512i v_swap = _mm512_set1_epi64(static_cast<long long>(swap_bits));
  const __m512i v_elim = _mm512_set1_epi64(static_cast<long long>(elim_rows));
  std::size_t j = 0U;
  for (; j + 16U <= ncols; j += 16U) {
    __m512i m0 = _mm512_loadu_si512(col_masks + j);
    __m512i m1 = _mm512_loadu_si512(col_masks + j + 8U);
    const __mmask8 r0 = _mm512_test_epi64_mask(m0, v_bit_r);
    const __mmask8 p0 = _mm512_test_epi64_mask(m0, v_bit_p);
    const __mmask8 r1 = _mm512_test_epi64_mask(m1, v_bit_r);
    const __mmask8 p1 = _mm512_test_epi64_mask(m1, v_bit_p);
    m0 = _mm512_mask_xor_epi64(m0, static_cast<__mmask8>(r0 ^ p0), m0, v_swap);
    m0 = _mm512_mask_xor_epi64(m0, p0, m0, v_elim);
    m1 = _mm512_mask_xor_epi64(m1, static_cast<__mmask8>(r1 ^ p1), m1, v_swap);
    m1 = _mm512_mask_xor_epi64(m1, p1, m1, v_elim);
    _mm512_storeu_si512(col_masks + j, m0);
    _mm512_storeu_si512(col_masks + j + 8U, m1);
  }
  for (; j + 8U <= ncols; j += 8U) {
    __m512i m0 = _mm512_loadu_si512(col_masks + j);
    const __mmask8 r0 = _mm512_test_epi64_mask(m0, v_bit_r);
    const __mmask8 p0 = _mm512_test_epi64_mask(m0, v_bit_p);
    m0 = _mm512_mask_xor_epi64(m0, static_cast<__mmask8>(r0 ^ p0), m0, v_swap);
    m0 = _mm512_mask_xor_epi64(m0, p0, m0, v_elim);
    _mm512_storeu_si512(col_masks + j, m0);
  }
  for (; j < ncols; ++j) {
    std::uint64_t mask = col_masks[j];
    const std::uint64_t diff = ((mask >> r) ^ (mask >> pivot)) & 1ULL;
    mask ^= (0ULL - diff) & swap_bits;
    const std::uint64_t has_r = (mask >> r) & 1ULL;
    mask ^= (0ULL - has_r) & elim_rows;
    col_masks[j] = mask;
  }
}

AUTKIT_AVX512_BWVL_TARGET static inline void bitslice64_elim_avx512(
    std::uint64_t *col_masks, std::size_t ncols, unsigned r,
    std::uint64_t elim_rows) {
  const __m512i v_bit_r = _mm512_set1_epi64(static_cast<long long>(1ULL << r));
  const __m512i v_elim = _mm512_set1_epi64(static_cast<long long>(elim_rows));
  std::size_t j = 0U;
  for (; j + 16U <= ncols; j += 16U) {
    const __m512i m0 = _mm512_loadu_si512(col_masks + j);
    const __m512i m1 = _mm512_loadu_si512(col_masks + j + 8U);
    const __mmask8 r0 = _mm512_test_epi64_mask(m0, v_bit_r);
    const __mmask8 r1 = _mm512_test_epi64_mask(m1, v_bit_r);
    _mm512_storeu_si512(col_masks + j, _mm512_mask_xor_epi64(m0, r0, m0, v_elim));
    _mm512_storeu_si512(col_masks + j + 8U, _mm512_mask_xor_epi64(m1, r1, m1, v_elim));
  }
  for (; j + 8U <= ncols; j += 8U) {
    const __m512i m0 = _mm512_loadu_si512(col_masks + j);
    const __mmask8 r0 = _mm512_test_epi64_mask(m0, v_bit_r);
    _mm512_storeu_si512(col_masks + j, _mm512_mask_xor_epi64(m0, r0, m0, v_elim));
  }
  for (; j < ncols; ++j) {
    const std::uint64_t has_r = (col_masks[j] >> r) & 1ULL;
    col_masks[j] ^= (0ULL - has_r) & elim_rows;
  }
}
#endif

template <class Columns, class RowFn, class Expired>
static bool rref_packed_for_each_row_bitslice64_scratch(
    const PackedMatrix &A,
    std::size_t ncols,
    const Columns &cols,
    std::vector<std::uint64_t> &scratch_col_masks,
    std::vector<std::uint64_t> &scratch_rows,
    RowFn &&row_fn,
    Expired &&expired,
    bool &stopped) {
  // Bit-sliced elimination for m <= 64: each column is one u64 mask over the
  // rows, so a pivot step updates a column with a few word operations. It is
  // most effective at larger ncols.
  if (A.rows == 0U || ncols == 0U || A.rows > 64U) {
    return false;
  }
  const std::size_t m = A.rows;
  const std::size_t words =
      native_common::packed_word_count(ncols);
  const std::size_t tail_bits = ncols & 63U;
  const std::uint64_t tail_mask = (tail_bits == 0U) ? ~0ULL : ((1ULL << tail_bits) - 1ULL);

  scratch_col_masks.assign(ncols, 0ULL);
  std::vector<std::uint64_t> &col_masks = scratch_col_masks;
  for (std::size_t i = 0; i < m; ++i) {
    const std::uint64_t *src = A.row(i);
    const std::size_t lim = std::min<std::size_t>(words, A.words);
    const std::uint64_t row_bit = (1ULL << i);
    for (std::size_t w = 0; w < lim; ++w) {
      std::uint64_t x = src[w];
      if (w + 1U == words) {
        x &= tail_mask;
      }
      while (x != 0ULL) {
        const unsigned b = static_cast<unsigned>(__builtin_ctzll(x));
        const std::size_t c = (w << 6U) + static_cast<std::size_t>(b);
        if (c < ncols) {
          col_masks[c] |= row_bit;
        }
        x &= (x - 1ULL);
      }
    }
  }

  int simd_tier = 0;
#if defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  simd_tier = 2;
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
#if defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
  simd_tier = (ncols >= 16U && autkit_simd::cpu_has_avx512_bwvl()) ? 2 : 1;
#else
  simd_tier = 1;
#endif
#else
#if defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
  if (ncols >= 16U && autkit_simd::cpu_has_avx512_bwvl()) {
    simd_tier = 2;
  }
#endif
#if defined(AUTKIT_SIMD_AVX2_RUNTIME)
  if (simd_tier == 0 && ncols >= 8U && autkit_simd::cpu_has_avx2()) {
    simd_tier = 1;
  }
#endif
#endif
  (void)simd_tier;

  std::size_t r = 0U;
  std::size_t col_steps = 0U;
  for (int c_int : cols) {
    if (r >= m) {
      break;
    }
    if ((col_steps++ & 63U) == 63U && expired()) {
      stopped = true;
      return true;
    }
    if (c_int < 0 || static_cast<std::size_t>(c_int) >= ncols) {
      continue;
    }
    const std::size_t c = static_cast<std::size_t>(c_int);
    const std::uint64_t lower_mask = (r == 0U) ? ~0ULL : (~0ULL << r);
    const std::uint64_t avail = col_masks[c] & lower_mask;
    if (avail == 0ULL) {
      continue;
    }
    const std::size_t pivot = static_cast<std::size_t>(__builtin_ctzll(avail));

    if (pivot != r) {
      const std::uint64_t bit_r = (1ULL << r);
      const std::uint64_t bit_p = (1ULL << pivot);
      const std::uint64_t swap_bits = bit_r | bit_p;
      std::uint64_t pivot_col_mask = col_masks[c];
      const std::uint64_t p_diff =
          ((pivot_col_mask >> r) ^ (pivot_col_mask >> pivot)) & 1ULL;
      pivot_col_mask ^= (0ULL - p_diff) & swap_bits;
      const std::uint64_t elim_rows = pivot_col_mask & ~bit_r;
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
      if (simd_tier == 2) {
        bitslice64_swap_and_elim_avx512(
            col_masks.data(), ncols, static_cast<unsigned>(r),
            static_cast<unsigned>(pivot), swap_bits, elim_rows);
        ++r;
        continue;
      }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
      if (simd_tier == 1) {
        bitslice64_swap_and_elim_avx2(
            col_masks.data(), ncols, static_cast<unsigned>(r),
            static_cast<unsigned>(pivot), swap_bits, elim_rows);
        ++r;
        continue;
      }
#endif
      bitslice64_swap_and_elim_default(
          col_masks.data(), ncols, static_cast<unsigned>(r),
          static_cast<unsigned>(pivot), swap_bits, elim_rows);
    } else {
      const std::uint64_t pivot_bit = (1ULL << r);
      const std::uint64_t elim_rows = col_masks[c] & ~pivot_bit;
      if (elim_rows != 0ULL) {
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
        if (simd_tier == 2) {
          bitslice64_elim_avx512(
              col_masks.data(), ncols, static_cast<unsigned>(r), elim_rows);
          ++r;
          continue;
        }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
        if (simd_tier == 1) {
          bitslice64_elim_avx2(
              col_masks.data(), ncols, static_cast<unsigned>(r), elim_rows);
          ++r;
          continue;
        }
#endif
        bitslice64_elim_default(
            col_masks.data(), ncols, static_cast<unsigned>(r), elim_rows);
      }
    }
    ++r;
  }

  scratch_rows.assign(m * words, 0ULL);
  std::vector<std::uint64_t> &B = scratch_rows;
  for (std::size_t c = 0; c < ncols; ++c) {
    std::uint64_t mask = col_masks[c];
    while (mask != 0ULL) {
      const std::size_t i = static_cast<std::size_t>(__builtin_ctzll(mask));
      B[i * words + (c >> 6U)] |= (1ULL << (c & 63U));
      mask &= (mask - 1ULL);
    }
  }
  for (std::size_t i = 0; i < m; ++i) {
    row_fn(B.data() + i * words, words);
  }
  return true;
}

template <class Columns, class RowFn, class Expired>
static bool rref_packed_for_each_row_ex_scratch(const PackedMatrix &A,
                                                std::size_t ncols,
                                                const Columns &cols,
                                                bool use_bitslice64,
                                                int bitslice_min_cols,
                                                std::vector<std::uint64_t> &scratch_rows,
                                                std::vector<std::uint64_t> &scratch_col_masks,
                                                RowFn &&row_fn,
                                                Expired &&expired) {
  // Packed Four Russians elimination core: operate on one contiguous u64 slab and
  // stream rows to a callback to avoid per-trial PackedMatrix re-allocation.
  // `expired()` is polled at coarse intervals; an elimination it ends streams
  // no rows.
  if (A.rows == 0U || ncols == 0U) {
    return false;
  }
  if (use_bitslice64 &&
      bitslice_min_cols > 0 &&
      ncols >= static_cast<std::size_t>(bitslice_min_cols) &&
      A.rows <= 64U) {
    bool bitslice_stopped = false;
    if (rref_packed_for_each_row_bitslice64_scratch(
            A, ncols, cols, scratch_col_masks, scratch_rows, row_fn, expired, bitslice_stopped)) {
      return !bitslice_stopped;
    }
  }

  const std::size_t m = A.rows;
  const std::size_t words =
      native_common::packed_word_count(ncols);
  std::vector<std::uint64_t> &B = scratch_rows;
  if (words == A.words && A.data.size() >= m * words) {
    B.resize(m * words);
    if (m * words > 0U) {
      std::memcpy(B.data(), A.data.data(), m * words * sizeof(std::uint64_t));
    }
  } else {
    B.assign(m * words, 0ULL);
    for (std::size_t i = 0; i < m; ++i) {
      const std::uint64_t *src = A.row(i);
      const std::size_t lim = std::min<std::size_t>(words, A.words);
      if (lim > 0U) {
        std::memcpy(B.data() + i * words, src, lim * sizeof(std::uint64_t));
      }
    }
  }

  bool stopped = false;
  gf2_rref::PolledStop stop([&]() {
    stopped = stopped || expired();
    return stopped;
  });
  gf2_rref::eliminate(
      gf2_rref::SlabRows{B.data(), words}, m, words, ncols,
      gf2_rref::PermutedOrder<Columns>{cols}, 0U, [](long long) {}, stop);
  if (stopped) {
    return false;
  }

  for (std::size_t i = 0; i < m; ++i) {
    const std::uint64_t *row_i = B.data() + i * words;
    row_fn(row_i, words);
  }
  return false;
}

static Matrix build_b_matrix(std::size_t ncols, int tb) {
  if (tb <= 1) {
    return Matrix(0U, ncols);
  }
  const std::size_t tb_sz = static_cast<std::size_t>(tb);
  if (ncols % tb_sz != 0U) {
    throw std::runtime_error("number of columns is not divisible by tb for B-matrix constraints");
  }
  const std::size_t nB = ncols / tb_sz;
  Matrix B(nB, ncols);
  for (std::size_t i = 0; i < nB; ++i) {
    for (std::size_t b = 0; b < tb_sz; ++b) {
      B[i][i + b * nB] = 1;
    }
  }
  return B;
}

static Matrix independent_basis(const Matrix &A) {
  if (A.empty()) {
    return Matrix(0U, A.cols());
  }
  // The independent ORIGINAL rows (in original order), not the transformed
  // pivot rows: those seed/check rows carry caller-visible low-weight
  // semantics. The selection is the packed natural-order elimination's.
  const std::vector<std::size_t> ids =
      low_weight::independent_row_ids(pack_matrix_rows(A, A.front().size()));
  Matrix basis;
  basis.reserve(ids.size());
  for (std::size_t idx : ids) {
    basis.push_back(A[idx]);
  }
  return basis;
}

static Matrix dedup_binary_rows(const Matrix &A) {
  Matrix out;
  out.reserve(A.size());
  const std::size_t cols = A.empty() ? 0U : A.front().size();
  const std::size_t words =
      native_common::packed_word_count(cols);
  if (words != 0U &&
      A.size() > std::numeric_limits<std::size_t>::max() / words) {
    throw std::length_error("external vector packed dedup size overflow");
  }
  std::vector<std::uint64_t> slab;
  slab.reserve(A.size() * words);
  std::vector<std::uint64_t> scratch(words, 0ULL);
  low_weight::FlatRowIndex32 index;
  index.reserve(A.size());
  for (const auto &row : A) {
    if (row.size() != cols) {
      throw std::runtime_error("inconsistent row length in vectors matrix");
    }
    if (words == 0U) {
      if (out.empty()) {
        out.push_back(row);
      }
      continue;
    }
    byte_pack::pack_byte_row(
        row.data(), cols, cols, scratch.data(),
        byte_pack::BinaryBytePolicy::NonzeroIsOne);
    const std::uint64_t hash =
        low_weight::hash_words(scratch.data(), words);
    if (index.contains(hash, [&](std::uint32_t row_index) {
          return low_weight::equal_words(
              slab.data() + static_cast<std::size_t>(row_index) * words,
              scratch.data(), words);
        })) {
      continue;
    }
    const std::size_t row_index = out.size();
    slab.insert(slab.end(), scratch.begin(), scratch.end());
    index.append(hash, row_index);
    out.push_back(row);
  }
  return out;
}

static std::uint64_t external_vector_peak_bytes(
    std::uint64_t existing_matrix_bytes,
    std::size_t rows,
    std::size_t cols,
    std::uint64_t source_capacity_bytes,
    bool capture_vectors_for_binding) {
  const std::uint64_t row_count = static_cast<std::uint64_t>(rows);
  const std::uint64_t column_count = static_cast<std::uint64_t>(cols);
  // An empty feed allocates neither an output slab nor dedup keys. Its later
  // basis fallback has a dedicated phase-aware result-boundary preflight;
  // charging JSON/capture here would sum two mutually exclusive plans and can
  // prevent that authoritative fallback check from ever running.
  if (row_count == 0U) {
    return saturating_add_bytes(
        existing_matrix_bytes, source_capacity_bytes);
  }
  const std::uint64_t output_bytes =
      saturating_mul_bytes(row_count, column_count);
  const std::uint64_t words = static_cast<std::uint64_t>(
      native_common::packed_word_count(cols));
  std::uint64_t index_capacity = std::numeric_limits<std::uint64_t>::max();
  try {
    index_capacity = static_cast<std::uint64_t>(
        low_weight::FlatRowIndex32::capacity_for(rows));
  } catch (const std::length_error &) {
    // Beyond the 32-bit index: price the request as unbounded.
    index_capacity = std::numeric_limits<std::uint64_t>::max();
  }
  const std::uint64_t dedup_hash_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          saturating_mul_bytes(row_count, words),
          static_cast<std::uint64_t>(sizeof(std::uint64_t))),
      saturating_mul_bytes(
          index_capacity,
          static_cast<std::uint64_t>(sizeof(std::uint32_t) +
                                     sizeof(std::uint64_t))),
      saturating_mul_bytes(
          words, static_cast<std::uint64_t>(sizeof(std::uint64_t))),
  });
  const std::uint64_t captured_blob_bytes =
      captured_result_transport_bytes(
          row_count, words, capture_vectors_for_binding);
  const std::uint64_t report_bytes = result_payload_serialization_bytes(
      saturating_add_bytes(column_count, 1ULL), 0U);
  return saturating_sum_bytes(
      {existing_matrix_bytes, source_capacity_bytes, output_bytes,
       dedup_hash_bytes, captured_blob_bytes, report_bytes});
}

struct FallbackBasisMemoryPreflight {
  bool feasible = false;
  std::string refusal_reason;
  std::string transport_route;
  std::uint64_t peak_bytes = 0U;
  std::uint64_t live_matrix_bytes = 0U;
  std::uint64_t low_weight_auxiliary_bytes = 0U;
  std::uint64_t low_weight_runtime_auxiliary_bytes = 0U;
  std::uint64_t result_class_copy_bytes = 0U;
  std::uint64_t histogram_bytes = 0U;
  std::uint64_t runtime_histogram_bytes = 0U;
  std::uint64_t result_histogram_bytes = 0U;
  std::uint64_t dense_rows = 0U;
  std::uint64_t dense_bytes = 0U;
  std::uint64_t payload_serialization_bytes = 0U;
  std::uint64_t result_transport_bytes = 0U;
  std::uint64_t transport_peak_bytes = 0U;
  std::uint64_t core_live_bytes = 0U;
  std::uint64_t core_native_blob_bytes = 0U;
  std::uint64_t core_store_scratch_bytes = 0U;
  std::uint64_t core_dump_scratch_bytes = 0U;
  std::uint64_t core_result_phase_peak_bytes = 0U;
  std::uint64_t core_dump_live_bytes = 0U;
  std::uint64_t core_dump_phase_peak_bytes = 0U;
  std::uint64_t core_phase_peak_bytes = 0U;
  std::uint64_t backend_cayley_buffer_bytes = 0U;
  std::uint64_t backend_cayley_phase_peak_bytes = 0U;
  std::uint64_t post_core_surviving_input_bytes = 0U;
  std::uint64_t post_core_result_state_bytes = 0U;
  std::uint64_t post_core_json_text_bytes = 0U;
  std::uint64_t post_core_phase_peak_bytes = 0U;
  std::uint64_t binding_parsed_payload_bytes = 0U;
  std::uint64_t binding_parse_phase_peak_bytes = 0U;
  std::uint64_t binding_native_json_source_bytes = 0U;
  std::uint64_t binding_python_json_source_bytes = 0U;
  bool binding_json_sources_released_before_blob_copy = false;
  std::uint64_t binding_native_blob_bytes = 0U;
  std::uint64_t binding_python_blob_bytes = 0U;
  std::uint64_t binding_copy_phase_peak_bytes = 0U;
  std::string winning_phase;
};

// The fallback transfers the existing basis slab and truncates it in place;
// dense_bytes describes its logical prefix, not an additional allocation.
// Admit the maximum of the core, JSON parsing and bytes-copy phases, which
// run separately, before transferring ownership.
static FallbackBasisMemoryPreflight preflight_fallback_basis(
    const Matrix &input_rows,
    const Matrix &vector_basis,
    const Matrix &checks,
    const Matrix *external_input_rows,
    const WeightResult &lw,
    std::size_t cols,
    std::size_t fallback_rows,
    int memory_budget_mb,
    bool capture_vectors_for_binding,
    bool binding_transport,
    bool write_native_store,
    bool stream_dump,
    bool write_cayley_backend_inputs,
    std::size_t pending_basis_rows = 0U,
    std::uint64_t packed_input_bytes = 0U,
    std::uint64_t packed_basis_bytes = 0U) {
  FallbackBasisMemoryPreflight plan;
  const std::uint64_t maximum =
      std::numeric_limits<std::uint64_t>::max();
  if (cols == std::numeric_limits<std::size_t>::max() ||
      fallback_rows > std::max(vector_basis.size(), pending_basis_rows)) {
    plan.refusal_reason = "address-space-unrepresentable";
    plan.peak_bytes = maximum;
    plan.transport_peak_bytes = maximum;
    return plan;
  }

  plan.dense_rows = static_cast<std::uint64_t>(fallback_rows);
  plan.dense_bytes = saturating_mul_bytes(
      plan.dense_rows, static_cast<std::uint64_t>(cols));
  plan.live_matrix_bytes = saturating_sum_bytes({
      static_cast<std::uint64_t>(input_rows.capacity_bytes()),
      std::max(static_cast<std::uint64_t>(vector_basis.capacity_bytes()),
               saturating_mul_bytes(pending_basis_rows, cols)),
      packed_input_bytes,
      packed_basis_bytes,
      static_cast<std::uint64_t>(checks.capacity_bytes()),
      external_input_rows == nullptr
          ? 0ULL
          : static_cast<std::uint64_t>(
                external_input_rows->capacity_bytes()),
      static_cast<std::uint64_t>(lw.rows.capacity_bytes()),
  });
  plan.low_weight_runtime_auxiliary_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          static_cast<std::uint64_t>(lw.packed_rows.capacity()),
          static_cast<std::uint64_t>(sizeof(std::uint64_t))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.retained_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.rank_supporting_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(lw.search_timelines.capacity()),
          static_cast<std::uint64_t>(
              sizeof(low_weight::BoundedSearchTimeline))),
  });
  plan.result_class_copy_bytes = saturating_sum_bytes({
      // These two class lists are copied into AutomorphismRunResult before the
      // capture/store boundary. The timeline is moved, so it is counted only
      // once above.
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.retained_weight_classes.size()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.rank_supporting_weight_classes.size()),
          static_cast<std::uint64_t>(sizeof(int))),
  });
  plan.low_weight_auxiliary_bytes = saturating_add_bytes(
      plan.low_weight_runtime_auxiliary_bytes,
      plan.result_class_copy_bytes);

  const std::uint64_t histogram_slots =
      saturating_add_bytes(static_cast<std::uint64_t>(cols), 1ULL);
  const std::uint64_t one_histogram_bytes = saturating_mul_bytes(
      histogram_slots, static_cast<std::uint64_t>(sizeof(std::size_t)));
  const std::uint64_t existing_histogram_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(lw.weight_counts.capacity()),
      static_cast<std::uint64_t>(sizeof(std::size_t)));
  // lw.weight_counts plus the Hamming and block-support result histograms are
  // simultaneously live after set_result_weight_counts().
  plan.runtime_histogram_bytes =
      std::max(existing_histogram_bytes, one_histogram_bytes);
  plan.result_histogram_bytes =
      saturating_mul_bytes(2ULL, one_histogram_bytes);
  plan.histogram_bytes = saturating_add_bytes(
      plan.runtime_histogram_bytes, plan.result_histogram_bytes);

  const std::uint64_t timeline_samples = saturating_mul_bytes(
      static_cast<std::uint64_t>(lw.search_timelines.size()),
      kTimelinePayloadSampleCount);
  const std::uint64_t reported_class_count = std::min(
      plan.dense_rows, histogram_slots);
  const std::uint64_t json_text_bytes = result_payload_json_text_bytes(
      reported_class_count, timeline_samples);
  plan.payload_serialization_bytes = binding_transport
                                         ? saturating_mul_bytes(
                                               2ULL, json_text_bytes)
                                         : 0ULL;

  const std::uint64_t words =
      static_cast<std::uint64_t>(native_common::packed_word_count(cols));
  const std::uint64_t one_blob_bytes =
      capture_vectors_for_binding
          ? captured_binary_blob_bytes(plan.dense_rows, words)
          : 0ULL;
  static constexpr std::uint64_t kStreamedOutputScratchBytes =
      64ULL * 1024ULL;
  const std::uint64_t streamed_store_row_bytes = write_native_store
      ? saturating_add_bytes(static_cast<std::uint64_t>(cols), 7ULL) /
            8ULL
      : 0ULL;
  plan.core_native_blob_bytes = one_blob_bytes;
  plan.core_store_scratch_bytes = write_native_store
      ? saturating_add_bytes(
            kStreamedOutputScratchBytes, streamed_store_row_bytes)
      : 0ULL;
  plan.core_dump_scratch_bytes =
      stream_dump ? kStreamedOutputScratchBytes : 0ULL;
  plan.result_transport_bytes = std::max({
      captured_result_transport_bytes(
          plan.dense_rows, words, capture_vectors_for_binding),
      plan.core_store_scratch_bytes,
      plan.core_dump_scratch_bytes,
  });
  if (capture_vectors_for_binding && write_native_store) {
    plan.transport_route = "binding-capture+native-store";
  } else if (capture_vectors_for_binding) {
    plan.transport_route = "binding-capture";
  } else if (write_native_store) {
    plan.transport_route = "native-store";
  } else if (stream_dump) {
    plan.transport_route = "streamed-dump";
  } else {
    plan.transport_route = binding_transport ? "binding-json" : "cli-json";
  }

  // Phase 1a: after result state is populated, run_automorphism_core_result still
  // owns the independent/check basis, low-weight rows and three histograms. A
  // capture owns ONE native .bmat; the Python bytes copy does not exist yet.
  // Store precedes capture, so only their maximum coexists with this live set.
  plan.core_live_bytes = saturating_sum_bytes({
      plan.live_matrix_bytes,
      plan.low_weight_auxiliary_bytes,
      plan.histogram_bytes,
  });
  plan.core_result_phase_peak_bytes = saturating_add_bytes(
      plan.core_live_bytes,
      std::max({plan.core_native_blob_bytes,
                plan.core_store_scratch_bytes}));

  // Phase 1b: --dump-vectors runs earlier, before the two result histograms
  // and copied result class lists exist. Keep its bounded stream buffer out of
  // the later result/capture phase: the two phases are never live together.
  plan.core_dump_live_bytes = saturating_sum_bytes({
      plan.live_matrix_bytes,
      plan.low_weight_runtime_auxiliary_bytes,
      plan.runtime_histogram_bytes,
  });
  plan.core_dump_phase_peak_bytes = saturating_add_bytes(
      plan.core_dump_live_bytes, plan.core_dump_scratch_bytes);
  plan.core_phase_peak_bytes = std::max(
      plan.core_result_phase_peak_bytes,
      plan.core_dump_phase_peak_bytes);
  plan.backend_cayley_buffer_bytes = write_cayley_backend_inputs
      ? 64ULL * 1024ULL
      : 0ULL;
  plan.backend_cayley_phase_peak_bytes = saturating_add_bytes(
      plan.core_live_bytes, plan.backend_cayley_buffer_bytes);

  // Phase 2: core locals are dead. The outer binding/file adapter still owns
  // its decoded input(s), while execute() owns result state, the native blob,
  // the ostringstream buffer and payload.str() copy. CLI JSON streams directly
  // and therefore has no native JSON string owner here.
  plan.post_core_surviving_input_bytes = saturating_sum_bytes({
      static_cast<std::uint64_t>(input_rows.capacity_bytes()),
      packed_input_bytes,
      external_input_rows == nullptr
          ? 0ULL
          : static_cast<std::uint64_t>(
                external_input_rows->capacity_bytes())});
  const std::uint64_t result_class_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.retained_weight_classes.size()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.rank_supporting_weight_classes.size()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(lw.search_timelines.capacity()),
          static_cast<std::uint64_t>(
              sizeof(low_weight::BoundedSearchTimeline))),
  });
  plan.post_core_result_state_bytes = saturating_add_bytes(
      saturating_mul_bytes(2ULL, one_histogram_bytes),
      result_class_bytes);
  plan.post_core_json_text_bytes =
      binding_transport ? json_text_bytes : 0ULL;
  plan.post_core_phase_peak_bytes = saturating_sum_bytes({
      plan.post_core_surviving_input_bytes,
      plan.post_core_result_state_bytes,
      one_blob_bytes,
      plan.payload_serialization_bytes,
  });

  // Phase 3a: after the adapter returns, decoded native inputs and result
  // vectors are dead. json.loads first creates a Python Unicode source while
  // the native std::string remains live, so both JSON sources coexist with
  // the parsed object graph and the one native captured blob.
  plan.binding_parsed_payload_bytes = binding_transport
      ? result_payload_serialization_bytes(
            reported_class_count, timeline_samples)
      : 0ULL;
  plan.binding_native_json_source_bytes =
      binding_transport ? json_text_bytes : 0ULL;
  plan.binding_python_json_source_bytes =
      binding_transport ? json_text_bytes : 0ULL;
  plan.binding_parse_phase_peak_bytes = binding_transport
      ? saturating_sum_bytes({
            one_blob_bytes,
            plan.binding_native_json_source_bytes,
            plan.binding_python_json_source_bytes,
            plan.binding_parsed_payload_bytes,
        })
      : 0ULL;

  // Phase 3b: low_weight_tuple explicitly releases the JSON source before
  // constructing Python bytes. The parsed graph remains, and exactly one
  // native plus one Python packed blob coexist during that copy.
  plan.binding_native_blob_bytes = one_blob_bytes;
  plan.binding_python_blob_bytes = one_blob_bytes;
  plan.binding_json_sources_released_before_blob_copy =
      binding_transport && capture_vectors_for_binding;
  plan.binding_copy_phase_peak_bytes = capture_vectors_for_binding
      ? saturating_sum_bytes({
            plan.binding_parsed_payload_bytes,
            plan.binding_native_blob_bytes,
            plan.binding_python_blob_bytes,
        })
      : 0ULL;

  plan.peak_bytes = plan.core_phase_peak_bytes;
  plan.winning_phase = "core";
  if (plan.backend_cayley_phase_peak_bytes > plan.peak_bytes) {
    plan.peak_bytes = plan.backend_cayley_phase_peak_bytes;
    plan.winning_phase = "cayley-writer";
  }
  if (plan.post_core_phase_peak_bytes > plan.peak_bytes) {
    plan.peak_bytes = plan.post_core_phase_peak_bytes;
    plan.winning_phase = "post-core-json";
  }
  if (plan.binding_parse_phase_peak_bytes > plan.peak_bytes) {
    plan.peak_bytes = plan.binding_parse_phase_peak_bytes;
    plan.winning_phase = "binding-json-parse";
  }
  if (plan.binding_copy_phase_peak_bytes > plan.peak_bytes) {
    plan.peak_bytes = plan.binding_copy_phase_peak_bytes;
    plan.winning_phase = "binding-bytes-copy";
  }
  plan.transport_peak_bytes = plan.peak_bytes;
  const std::uint64_t budget_bytes =
      memory_budget_mb > 0
          ? saturating_mul_bytes(
                static_cast<std::uint64_t>(memory_budget_mb),
                1024ULL * 1024ULL)
          : 0U;
  if (plan.peak_bytes == maximum || plan.dense_bytes == maximum ||
      plan.dense_bytes > static_cast<std::uint64_t>(
                             std::vector<std::uint8_t>().max_size())) {
    plan.refusal_reason = "address-space-unrepresentable";
    return plan;
  }
  plan.feasible = budget_bytes > 0U && plan.peak_bytes <= budget_bytes;
  if (!plan.feasible) {
    plan.refusal_reason = "memory-budget";
  }
  return plan;
}

static std::string fallback_basis_preflight_failure_message(
    const FallbackBasisMemoryPreflight &plan,
    int memory_budget_mb) {
  std::ostringstream message;
  message << "fallback basis refused by memory preflight: "
          << plan.refusal_reason
          << " (admitted_rows=" << plan.dense_rows
          << ", admitted_dense_bytes=" << plan.dense_bytes
          << ", estimated_peak_bytes=" << plan.peak_bytes
          << ", memory_budget_bytes="
          << saturating_mul_bytes(
                 static_cast<std::uint64_t>(
                     std::max(0, memory_budget_mb)),
                 1024ULL * 1024ULL)
          << ")";
  return message.str();
}

struct PermutationScheduleMemoryTelemetry {
  bool checked = false;
  bool feasible = false;
  std::uint64_t encoded_bytes = 0U;
  std::uint64_t decoded_bytes = 0U;
  std::uint64_t loader_scratch_bytes = 0U;
  std::uint64_t row_count = 0U;
  std::uint64_t outer_old_capacity_bytes = 0U;
  std::uint64_t outer_new_capacity_bytes = 0U;
  std::uint64_t outer_growth_transient_bytes = 0U;
  std::uint64_t peak_bytes = 0U;
  std::string refusal_reason;
};

// Malformed-input diagnostics are constant literals. Reserve fixed headroom
// for the exception message, its bounded propagation copy, and JSON escaping
// while the admitted snapshot may still be live. No diagnostic may append a
// pathname, token, line, or snapshot excerpt to this fixed-size allowance.
static constexpr std::uint64_t
    kPermutationScheduleDiagnosticScratchBytes = 512U;

static FlatPermutationSchedule read_perm_schedule_file(
    const std::string &path,
    std::size_t n,
    std::uint64_t available_budget_bytes,
    PermutationScheduleMemoryTelemetry *telemetry = nullptr) {
  if (n == 0U) {
    throw std::runtime_error(
        "permutation schedule degree must be positive");
  }
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error(
        "permutation schedule degree exceeds native integer range");
  }

  // One pathname lookup and one descriptor define the input identity. Both
  // validation passes below consume the same admitted immutable byte owner;
  // atomic pathname replacement can neither enlarge pass two nor change it.
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason = "file-open";
    }
    throw std::runtime_error(
        "cannot open permutation schedule file");
  }
  struct ScheduleFileDescriptorGuard {
    int fd = -1;
    ~ScheduleFileDescriptorGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } fd_guard{fd};

  struct stat stat_before {};
  if (::fstat(fd, &stat_before) != 0 || stat_before.st_size < 0 ||
      !S_ISREG(stat_before.st_mode)) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason = "file-stat";
    }
    throw std::runtime_error(
        "cannot stat permutation schedule file");
  }
  const std::uint64_t encoded_size =
      static_cast<std::uint64_t>(stat_before.st_size);
  const std::uint64_t seen_bytes = static_cast<std::uint64_t>(n);
  const std::uint64_t loader_scratch_bytes = saturating_sum_bytes({
      encoded_size,
      seen_bytes,
      kPermutationScheduleDiagnosticScratchBytes,
  });
  if (telemetry != nullptr) {
    telemetry->checked = true;
    telemetry->encoded_bytes = encoded_size;
    telemetry->loader_scratch_bytes = loader_scratch_bytes;
    telemetry->peak_bytes = loader_scratch_bytes;
  }
  if (encoded_size > static_cast<std::uint64_t>(
                         std::numeric_limits<std::size_t>::max()) ||
      loader_scratch_bytes == std::numeric_limits<std::uint64_t>::max() ||
      available_budget_bytes == 0U ||
      loader_scratch_bytes > available_budget_bytes) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason =
          encoded_size > static_cast<std::uint64_t>(
                             std::numeric_limits<std::size_t>::max()) ||
                  loader_scratch_bytes ==
                      std::numeric_limits<std::uint64_t>::max()
              ? "address-space-unrepresentable"
              : "memory-budget";
    }
    throw std::runtime_error(
        "permutation schedule refused by memory preflight");
  }

  const std::size_t snapshot_size = static_cast<std::size_t>(encoded_size);
  static char kEmptyScheduleSnapshot = '\0';
  std::unique_ptr<char[]> snapshot_owner;
  if (snapshot_size != 0U) {
    snapshot_owner = std::unique_ptr<char[]>(new char[snapshot_size]);
  }
  char *const snapshot_data = snapshot_size == 0U
      ? &kEmptyScheduleSnapshot
      : snapshot_owner.get();
  std::unique_ptr<std::uint8_t[]> seen_owner(
      new std::uint8_t[n]);

  std::size_t read_offset = 0U;
  while (read_offset < snapshot_size) {
    const std::size_t read_count = std::min(
        snapshot_size - read_offset,
        static_cast<std::size_t>(
            std::numeric_limits<ssize_t>::max()));
    const ssize_t got = ::read(
        fd, snapshot_data + read_offset, read_count);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (telemetry != nullptr) {
        telemetry->refusal_reason = "file-read";
      }
      throw std::runtime_error(
          "cannot read permutation schedule file");
    }
    if (got == 0) {
      if (telemetry != nullptr) {
        telemetry->refusal_reason = "source-mutated";
      }
      throw std::runtime_error(
          "permutation schedule changed while being snapshotted");
    }
    read_offset += static_cast<std::size_t>(got);
  }
  char extra = 0;
  ssize_t extra_read = -1;
  do {
    extra_read = ::read(fd, &extra, 1U);
  } while (extra_read < 0 && errno == EINTR);
  if (extra_read != 0) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason =
          extra_read < 0 ? "file-read" : "source-mutated";
    }
    throw std::runtime_error(
        extra_read < 0
            ? "cannot read permutation schedule file"
            : "permutation schedule changed while being snapshotted");
  }

  struct stat stat_after {};
  if (::fstat(fd, &stat_after) != 0) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason = "file-stat";
    }
    throw std::runtime_error(
        "cannot restat permutation schedule file");
  }
  const bool stable_metadata =
      stat_before.st_dev == stat_after.st_dev &&
      stat_before.st_ino == stat_after.st_ino &&
      stat_before.st_size == stat_after.st_size &&
#if defined(__APPLE__)
      stat_before.st_mtimespec.tv_sec == stat_after.st_mtimespec.tv_sec &&
      stat_before.st_mtimespec.tv_nsec == stat_after.st_mtimespec.tv_nsec &&
      stat_before.st_ctimespec.tv_sec == stat_after.st_ctimespec.tv_sec &&
      stat_before.st_ctimespec.tv_nsec == stat_after.st_ctimespec.tv_nsec;
#else
      stat_before.st_mtim.tv_sec == stat_after.st_mtim.tv_sec &&
      stat_before.st_mtim.tv_nsec == stat_after.st_mtim.tv_nsec &&
      stat_before.st_ctim.tv_sec == stat_after.st_ctim.tv_sec &&
      stat_before.st_ctim.tv_nsec == stat_after.st_ctim.tv_nsec;
#endif
  if (!stable_metadata) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason = "source-mutated";
    }
    throw std::runtime_error(
        "permutation schedule changed while being snapshotted");
  }

  const std::string_view snapshot(snapshot_data, snapshot_size);
  const auto is_separator = [](unsigned char ch) {
    return ch == static_cast<unsigned char>(',') || std::isspace(ch);
  };
  // Parse directly from string_view. Success-path state is only scalar plus
  // the admitted n-byte marker array; no line, token, or temporary row owns
  // heap storage. The first pass (no output) validates every row; the second
  // re-reads the same immutable snapshot and writes directly into its final
  // slab.
  const auto decode_snapshot = [&](FlatPermutationSchedule *output) {
    std::uint64_t rows = 0U;
    std::size_t cursor = 0U;
    while (cursor < snapshot.size()) {
      const std::size_t line_start = cursor;
      while (cursor < snapshot.size() && snapshot[cursor] != '\n') {
        ++cursor;
      }
      const std::size_t line_end = cursor;
      if (cursor < snapshot.size()) {
        ++cursor;
      }
      std::size_t begin = line_start;
      std::size_t end = line_end;
      while (begin < end &&
             std::isspace(static_cast<unsigned char>(snapshot[begin]))) {
        ++begin;
      }
      while (end > begin &&
             std::isspace(static_cast<unsigned char>(snapshot[end - 1U]))) {
        --end;
      }
      if (begin == end || snapshot[begin] == '#') {
        continue;
      }
      if (rows == std::numeric_limits<std::uint64_t>::max()) {
        throw std::runtime_error(
            "permutation schedule row count is unrepresentable");
      }
      if (output == nullptr) {
        std::memset(seen_owner.get(), 0, n * sizeof(std::uint8_t));
      }
      int *const destination = output == nullptr
          ? nullptr
          : output->mutable_row(static_cast<std::size_t>(rows));
      std::size_t token_count = 0U;
      std::size_t token_cursor = begin;
      while (token_cursor < end) {
        while (token_cursor < end &&
               is_separator(
                   static_cast<unsigned char>(snapshot[token_cursor]))) {
          ++token_cursor;
        }
        if (token_cursor == end) {
          break;
        }
        const auto throw_invalid_value = []() {
          throw std::runtime_error(
              "invalid ASCII decimal integer for permutation schedule "
              "value");
        };
        std::uint64_t value = 0U;
        bool have_digit = false;
        while (token_cursor < end &&
               !is_separator(
                   static_cast<unsigned char>(snapshot[token_cursor]))) {
          const unsigned char ch =
              static_cast<unsigned char>(snapshot[token_cursor]);
          if (ch < static_cast<unsigned char>('0') ||
              ch > static_cast<unsigned char>('9')) {
            throw_invalid_value();
          }
          have_digit = true;
          const std::uint64_t digit =
              static_cast<std::uint64_t>(ch - static_cast<unsigned char>('0'));
          const std::uint64_t maximum_value =
              static_cast<std::uint64_t>(n - 1U);
          if (digit > maximum_value ||
              value > (maximum_value - digit) / 10U) {
            throw_invalid_value();
          }
          value = value * 10U + digit;
          ++token_cursor;
        }
        if (!have_digit || value >= static_cast<std::uint64_t>(n)) {
          throw_invalid_value();
        }
        if (destination != nullptr) {
          destination[token_count] = static_cast<int>(value);
        } else {
          if (token_count >= n) {
            throw std::runtime_error(
                "invalid permutation schedule row length");
          }
          const std::size_t value_index = static_cast<std::size_t>(value);
          if (seen_owner[value_index] != 0U) {
            throw std::runtime_error(
                "duplicate value in permutation schedule row");
          }
          seen_owner[value_index] = 1U;
        }
        ++token_count;
      }
      if (token_count != n) {
        throw std::runtime_error(
            "invalid permutation schedule row length");
      }
      ++rows;
    }
    return rows;
  };

  const std::uint64_t row_count = decode_snapshot(nullptr);
  if (row_count == 0U) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason = "empty-input";
    }
    throw std::runtime_error(
        "permutation schedule file is empty");
  }

  const std::uint64_t decoded_bytes = saturating_mul_bytes(
      saturating_mul_bytes(row_count, static_cast<std::uint64_t>(n)),
      static_cast<std::uint64_t>(sizeof(int)));
  const std::uint64_t schedule_peak = saturating_add_bytes(
      decoded_bytes, loader_scratch_bytes);
  if (telemetry != nullptr) {
    telemetry->row_count = row_count;
    telemetry->outer_old_capacity_bytes = 0U;
    telemetry->outer_new_capacity_bytes = 0U;
    telemetry->outer_growth_transient_bytes = 0U;
    telemetry->decoded_bytes = decoded_bytes;
    telemetry->peak_bytes = schedule_peak;
  }
  const std::uint64_t size_max = static_cast<std::uint64_t>(
      std::numeric_limits<std::size_t>::max());
  const bool address_unrepresentable =
      row_count > size_max ||
      row_count > size_max / static_cast<std::uint64_t>(n) ||
      row_count * static_cast<std::uint64_t>(n) >
          size_max / static_cast<std::uint64_t>(sizeof(int)) ||
      schedule_peak == std::numeric_limits<std::uint64_t>::max();
  if (address_unrepresentable || schedule_peak > available_budget_bytes) {
    if (telemetry != nullptr) {
      telemetry->refusal_reason = address_unrepresentable
          ? "address-space-unrepresentable"
          : "memory-budget";
    }
    throw std::runtime_error(
        "permutation schedule refused by memory preflight");
  }

  FlatPermutationSchedule out = FlatPermutationSchedule::allocate(
      static_cast<std::size_t>(row_count), n);
  decode_snapshot(&out);
  if (telemetry != nullptr) {
    telemetry->feasible = true;
  }
  return out;
}

// One packed-row hash set per weight class, shared with the Stern store.
using low_weight::PackedRowSet;

// Shared-state contract for a random-GE dispatch. Every object a trial can
// MUTATE belongs to exactly one logical worker: the indexed RandomGeWorkerState
// below and nothing else. Objects a trial may READ fall into three classes:
//
//   (a) immutable for the whole search -- the packed basis, the permutation
//       schedule, the timeout deadline;
//   (b) per-batch frozen copies taken before dispatch -- the active mask, the
//       capped weight bound, the frontier weight, the trial base;
//   (c) caller-owned and mutable across batches, but provably not mutated by
//       any thread between WorkerPool::run_indexed's fork and its join -- the
//       global retained sets `by_weight`.
//
// Class (c) is what lets a worker skip a row the search already retained.
// `by_weight` is mutated in five places. Four run on the caller thread outside
// the dispatch window: the pre-loop seeding, the merge that drains the
// worker-local slabs, `update_rank_frontier`'s class prune, and the post-loop
// output selection. run_indexed runs index 0 on the caller and then blocks
// until every background worker has finished, so the caller cannot reach any
// of those while a worker is live.
//
// The fifth is the single-worker path of the batch loop (worker_capacity ==
// 1), which calls insert_global_row on the caller thread with no background
// worker running, so no other thread exists when that write happens. The
// memory guard's make_room evictions run inside insert_global_row, so they
// happen only at the seeding, merge and single-worker sites.
//
// The pool's mutex supplies the happens-before edges in both directions.
// Concurrent const member calls on the underlying containers are not data
// races, and reaching the set through the non-const `std::vector::operator[]`
// is covered because implementations must treat it as const for race purposes
// ([container.requirements.dataraces]/1), not by [res.on.data.races] alone.
// Anything that would mutate a retained set from inside a trial at width
// greater than one -- a mid-batch frontier prune, say -- breaks this and must
// move the mutation back behind the join.
struct alignas(128) RandomGeWorkerState {
  std::vector<std::uint64_t> scratch_rows;
  std::vector<std::uint64_t> scratch_col_masks;
  std::vector<int> perm_owned;
  std::vector<int> regroup_out;
  std::vector<int> regroup_counts;
  std::vector<int> regroup_offsets;
  low_weight::Rng rng_perm{0ULL};
  // The worker-local lane's own Canteaut-Chabaud walk (the batch replay
  // shares a fixed set of walks between workers instead).
  low_weight::CcWalk own_walk;
  // Paired tb=3 elimination: the trial's 2-block copy, its pivot order, the qubits whose X (Z) slot holds X+Z, and
  // the rebuilt [X|Z|X+Z] row.
  PackedMatrix pair_rows;
  std::vector<int> pair_order;
  std::vector<std::uint64_t> pair_mask_x;
  std::vector<std::uint64_t> pair_mask_z;
  std::vector<std::uint64_t> full_row;
  bool paired_executed = false;
  bool bitslice64_executed = false;

  explicit RandomGeWorkerState(std::size_t n)
      : perm_owned(n, 0) {}
};

// One trial's pair pass (pair_scan.hpp): its bound (0: no pass) and the worker's buffer for the pair being offered,
// which a search holds only when the gate enables the pass, the one case the preflight charges it.
struct RandomGePairPass {
  int bound = 0;
  std::vector<std::uint64_t> *row = nullptr;
};

// The pairs a trial's pass weighed and offered.
struct RandomGePairCounts {
  std::uint64_t weighed = 0U;
  std::uint64_t offered = 0U;
};

// What one worker's trials of one dispatch unit offered, indexed by trial:
// every produced row's (capped) weight, and each candidate row the worker
// had not already recorded at an earlier trial of this unit (of the same
// walk, for CC walks). The caller replays them in trial order.
struct alignas(128) RandomGeTrialRecords {
  struct Span {
    std::size_t rows_begin = 0U;
    std::size_t rows_end = 0U;
    std::size_t weights_begin = 0U;
    std::size_t weights_end = 0U;
    std::uint32_t capped_weight_rows = 0U;
    std::uint32_t trial_offset = 0U;
    // The trial's hit window under windowed counting (RowHitCounter::kNoWindow for an independent trial).
    std::uint32_t window = low_weight::RowHitCounter::kNoWindow;
    // The trial's pair pass: pairs weighed and offered (pair_scan.hpp).
    std::uint64_t pairs_weighed = 0U;
    std::uint64_t pairs_offered = 0U;
  };
  std::vector<std::uint64_t> rows;
  std::vector<int> row_weights;
  std::vector<int> all_weights;
  std::vector<Span> spans;
  PackedRowSet seen;
  // Under the saturation stop: repeats of retained rows still short of the hit target (every repeat under windowed
  // counting), as weight << 32 | row index, and where each trial's repeats end.
  std::vector<std::uint64_t> repeats;
  std::vector<std::size_t> repeat_ends;
  // Worker-local deduplication of repeated hits within a single walk window.
  low_weight::WalkWindowHits::FlatWindowSet window_repeats;

  void reset(std::size_t ncols, bool reset_seen = true, bool reset_window = true) {
    rows.clear();
    repeats.clear();
    repeat_ends.clear();
    row_weights.clear();
    all_weights.clear();
    spans.clear();
    if (reset_seen) {
      seen.clear_reuse(ncols);
    }
    if (reset_window) {
      window_repeats.reset_window();
    }
  }
};

// Trials per worker in one random-GE dispatch unit: enough work between
// barriers that dispatch and the caller-side replay stay a small fraction,
// capped so high-core-count reference plans do not over-reserve or overspeculate.
inline constexpr std::uint64_t kRandomGeUnitTrialsPerWorker = 32U;
inline constexpr std::uint64_t kRandomGeMaxUnitTrials = 1024U;
// CC1 walk steps are ~25x faster than full eliminations, so small/medium codes
// widen units up to 256 trials/worker (cap 4096) while two-unit record memory
// stays within kRandomGeCcUnitMemoryCapBytes.
inline constexpr std::uint64_t kRandomGeCcUnitTrialsPerWorker = 256U;
inline constexpr std::uint64_t kRandomGeCcMaxUnitTrials = 4096U;
inline constexpr std::uint64_t kRandomGeCcUnitMemoryCapBytes = 32ULL * 1024ULL * 1024ULL;

static inline std::uint64_t random_ge_unit_trials_for(int workers,
                                                      bool cc_mode,
                                                      std::size_t rank,
                                                      std::size_t words) {
  const std::uint64_t w = static_cast<std::uint64_t>(std::max(1, workers));
  const std::uint64_t base = std::min<std::uint64_t>(
      kRandomGeMaxUnitTrials,
      saturating_mul_bytes(kRandomGeUnitTrialsPerWorker, w));
  if (!cc_mode) {
    return base;
  }
  const std::uint64_t per_trial_bytes = saturating_mul_bytes(
      saturating_mul_bytes(2ULL, static_cast<std::uint64_t>(std::max<std::size_t>(1U, rank))),
      saturating_add_bytes(
          saturating_mul_bytes(static_cast<std::uint64_t>(words), 3ULL * sizeof(std::uint64_t)),
          32ULL + sizeof(int)));
  const std::uint64_t byte_capped =
      per_trial_bytes > 0U ? kRandomGeCcUnitMemoryCapBytes / per_trial_bytes : 0U;
  const std::uint64_t cc_target = std::min<std::uint64_t>(
      kRandomGeCcMaxUnitTrials,
      saturating_mul_bytes(kRandomGeCcUnitTrialsPerWorker, w));
  return std::max(base, std::min(cc_target, byte_capped));
}

struct RandomGeMemoryPreflight {
  bool feasible = false;
  std::string refusal_reason;
  std::uint64_t budget_bytes = 0U;
  std::uint64_t fixed_bytes = 0U;
  std::uint64_t peak_bytes = 0U;
  std::uint64_t per_retained_row_bytes = 0U;
  std::uint64_t payload_serialization_fixed_bytes = 0U;
  std::uint64_t result_transport_per_retained_row_bytes = 0U;
  std::size_t memory_retained_row_capacity = 0U;
  std::size_t retained_row_capacity = 0U;
  int requested_worker_count = 0;
  int worker_count = 0;
  // The pair pass's share of the admitted plan (pair_scan.hpp), which its record discloses: the width the pass was
  // planned at and the bytes charged for it. Both are zero where the preflight did not plan the pass.
  std::size_t pair_scan_planned_columns = 0U;
  std::uint64_t pair_scan_planned_bytes = 0U;
};

// Conservative live-set planner for the randomized GE lane.  The retained
// row budget alone is not a memory plan: width-indexed bucket/scheduler state,
// packed RREF scratch and per-worker permutation/regroup buffers are live
// before a retained row is materialized.  Plan
// those allocations first, reduce parallelism to the largest safe width, then
// spend only the remaining bytes on retained rows.
// The pair pass's plan for a search of the independent rows `basis` (pair_scan.hpp): its gate on the search's shape
// and lane. The native boundary resolves it for the preflight and the search resolves it again, from the same rows and
// flags, so the rows the preflight charges a trial with and the rows the trial offers agree. The pass runs on the
// batch lane's full eliminations of flat or tripled rows; its gain is estimated at the maximum basis row weight when
// that lies within the hypergeometric support ceiling (otherwise falling back to the median basis weight so a single
// unusually heavy row cannot push a dense code past the ceiling).
static low_weight::PairScanPlan plan_random_ge_pair_scan(const PackedMatrix &basis, std::size_t n, int tb,
                                                         bool cc_update_enabled, bool use_schedule,
                                                         bool fixed_duration, bool merge_at_end, int random_ge_paired,
                                                         int random_ge_pair_scan, bool will_lift_two_block = false) {
  if (random_ge_pair_scan == 0) {
    // Off: the plan needs neither the layout nor the basis weights.
    return low_weight::resolve_pair_scan(0, 0U, 0U, false, 0, 0U, false);
  }
  const std::size_t r = basis.rows;
  const std::size_t search_n = will_lift_two_block ? (n / 2U) * 3U : n;
  const int search_tb = will_lift_two_block ? 3 : tb;
  const bool cc_mode = cc_update_enabled && !use_schedule && r > 0U;
  const bool worker_local_lane = fixed_duration && merge_at_end && !use_schedule;
  const bool tripled =
      will_lift_two_block ? (r > 0U) : (tb == 3 && r > 0U && low_weight::rows_are_tripled(basis));
  const std::size_t words = native_common::packed_word_count(search_n);
  const std::size_t pair_half_words = native_common::packed_word_count(search_tb == 3 ? search_n / 3U : 0U);
  // The search's paired two-block elimination, whose rows the pass then weighs.
  const bool pair_mode = tripled && !use_schedule && random_ge_paired != 0 &&
                         (random_ge_paired == 1 || 2U * 64U * pair_half_words <= search_n);
  const low_weight::MetricLayout layout(basis.words, n, tb, tb == 3 && tripled);
  int bound_weight = 0;
  if (r > 0U) {
    const std::ptrdiff_t feasible_max =
        (tripled && pair_mode && (search_n % 3U) == 0U)
            ? static_cast<std::ptrdiff_t>(search_n / 3U) - static_cast<std::ptrdiff_t>(r / 2U) + 2
            : (tripled ? (static_cast<std::ptrdiff_t>(search_n) - static_cast<std::ptrdiff_t>(r) + 2) / 2
                       : static_cast<std::ptrdiff_t>(search_n) - static_cast<std::ptrdiff_t>(r) + 2);
    std::vector<int> basis_weights(r);
    int max_overall = 0;
    for (std::size_t i = 0U; i < r; ++i) {
      const int w = low_weight::metric_weight_capped(basis.row(i), layout, std::numeric_limits<int>::max());
      basis_weights[i] = w;
      if (w > max_overall) {
        max_overall = w;
      }
    }
    if (static_cast<std::ptrdiff_t>(max_overall) <= feasible_max) {
      bound_weight = max_overall;
    } else {
      const std::size_t mid = r / 2U;
      std::nth_element(basis_weights.begin(), basis_weights.begin() + static_cast<std::ptrdiff_t>(mid),
                       basis_weights.end());
      bound_weight = static_cast<std::ptrdiff_t>(basis_weights[mid]) <= feasible_max ? basis_weights[mid] : max_overall;
    }
  }
  return low_weight::resolve_pair_scan(random_ge_pair_scan, r, search_n, tripled, bound_weight,
                                       pair_mode ? 2U * pair_half_words : words,
                                       (tripled || search_tb == 1) && !cc_mode && !use_schedule && !worker_local_lane,
                                       pair_mode);
}

static RandomGeMemoryPreflight preflight_randomized_low_weight_rows(
    std::size_t rank,
    std::size_t cols,
    std::size_t seed_row_count,
    std::uint64_t external_input_owner_bytes,
    int trials,
    int stab_trials,
    int low_weight_class_count,
    int threads,
    int tb,
    std::size_t post_search_vector_rows,
    std::size_t post_search_check_rows,
    int max_vectors,
    long long memory_guard_rows,
    int memory_budget_mb,
    bool cc_update_enabled,
    bool use_schedule,
    std::size_t schedule_row_count,
    bool use_bitslice64,
    int bitslice_min_cols,
    bool adaptive_weight_trials,
    bool include_basis_rows,
    bool capture_vectors_for_binding,
    bool binding_transport,
    bool timeline_enabled,
    bool packed_input = false,
    bool fixed_duration = false,
    bool merge_at_end = false,
    int random_ge_paired = -1,
    bool pair_scan_enabled = false) {
  // `packed_input`: the supplied rows and the basis are owned as packed rows
  // (the packed low-weight lane), so no byte-dense copy of either exists.
  RandomGeMemoryPreflight plan;
  const std::uint64_t maximum =
      std::numeric_limits<std::uint64_t>::max();
  plan.budget_bytes =
      memory_budget_mb > 0
          ? saturating_mul_bytes(static_cast<std::uint64_t>(memory_budget_mb),
                                 1024ULL * 1024ULL)
          : 0U;
  if (cols == std::numeric_limits<std::size_t>::max() ||
      cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    plan.refusal_reason = "address-space-unrepresentable";
    plan.fixed_bytes = maximum;
    plan.peak_bytes = maximum;
    return plan;
  }
  const std::uint64_t slots = static_cast<std::uint64_t>(cols) + 1ULL;
  const std::uint64_t words =
      static_cast<std::uint64_t>(native_common::packed_word_count(cols));
  // Bytes one supplied or basis row occupies in its owner.
  const std::uint64_t input_row_bytes =
      packed_input ? saturating_mul_bytes(words, sizeof(std::uint64_t))
                   : static_cast<std::uint64_t>(cols);
  const std::uint64_t post_vector_rows =
      static_cast<std::uint64_t>(post_search_vector_rows);
  const std::uint64_t post_check_rows =
      static_cast<std::uint64_t>(post_search_check_rows);
  const std::uint64_t post_vector_dense_bytes = saturating_mul_bytes(
      post_vector_rows, static_cast<std::uint64_t>(cols));
  if (rank == 0U) {
    const std::uint64_t one_histogram_bytes = saturating_mul_bytes(
        slots, static_cast<std::uint64_t>(sizeof(std::size_t)));
    const std::uint64_t histogram_bytes = saturating_mul_bytes(
        one_histogram_bytes, 4ULL);
    const std::uint64_t final_vector_rows = saturating_add_bytes(
        1ULL, post_vector_rows);
    const std::uint64_t final_vector_bytes = saturating_mul_bytes(
        final_vector_rows, static_cast<std::uint64_t>(cols));
    const std::uint64_t final_check_capacity_bytes =
        post_check_rows == 0U
            ? 0ULL
            : saturating_mul_bytes(
                  saturating_mul_bytes(
                      post_check_rows, static_cast<std::uint64_t>(cols)),
                  2ULL);
    const std::uint64_t b_matrix_bytes = saturating_mul_bytes(
        std::max(post_vector_rows, post_check_rows),
        static_cast<std::uint64_t>(cols));
    const std::uint64_t hamming_classes =
        post_vector_rows > 0U ? 2ULL : 1ULL;
    const std::uint64_t block_classes = hamming_classes;
    const std::uint64_t payload_class_entries =
        tb > 1
            ? saturating_add_bytes(
                  saturating_mul_bytes(block_classes, 4ULL),
                  saturating_mul_bytes(hamming_classes, 2ULL))
            : saturating_mul_bytes(hamming_classes, 8ULL);
    plan.payload_serialization_fixed_bytes =
        binding_transport
            ? result_payload_serialization_sparse_bytes(
                  payload_class_entries, 0U, 0U)
            : 0ULL;
    const std::uint64_t json_text_bytes =
        binding_transport
            ? result_payload_json_text_sparse_bytes(
                  payload_class_entries, 0U, 0U)
            : 0ULL;
    const std::uint64_t one_blob_bytes =
        capture_vectors_for_binding
            ? captured_binary_blob_bytes(final_vector_rows, words)
            : 0ULL;
    plan.result_transport_per_retained_row_bytes =
        capture_vectors_for_binding
            ? saturating_mul_bytes(words, 2ULL * sizeof(std::uint64_t))
            : 0U;
    const std::uint64_t input_bytes = saturating_add_bytes(
        saturating_mul_bytes(
            static_cast<std::uint64_t>(seed_row_count), input_row_bytes),
        external_input_owner_bytes);
    const std::uint64_t core_matrix_bytes = saturating_sum_bytes(
        {input_bytes, final_vector_bytes, final_check_capacity_bytes});
    const std::uint64_t augmentation_peak = saturating_sum_bytes(
        {core_matrix_bytes, b_matrix_bytes, one_histogram_bytes});
    const std::uint64_t core_capture_peak = saturating_sum_bytes(
        {core_matrix_bytes, histogram_bytes, one_blob_bytes});
    const std::uint64_t post_core_peak = saturating_sum_bytes({
        input_bytes,
        saturating_mul_bytes(one_histogram_bytes, 2ULL),
        one_blob_bytes,
        binding_transport ? saturating_mul_bytes(json_text_bytes, 2ULL)
                          : 0ULL,
    });
    const std::uint64_t binding_parse_peak =
        binding_transport
            ? saturating_sum_bytes({
                  one_blob_bytes,
                  plan.payload_serialization_fixed_bytes,
                  saturating_mul_bytes(json_text_bytes, 2ULL),
              })
            : 0ULL;
    const std::uint64_t binding_copy_peak =
        binding_transport && capture_vectors_for_binding
            ? saturating_sum_bytes({
                  plan.payload_serialization_fixed_bytes,
                  saturating_mul_bytes(one_blob_bytes, 2ULL),
              })
            : 0ULL;
    plan.fixed_bytes = std::max(
        {augmentation_peak, core_capture_peak, post_core_peak,
         binding_parse_peak, binding_copy_peak});
    plan.peak_bytes = plan.fixed_bytes;
    plan.per_retained_row_bytes = static_cast<std::uint64_t>(cols);
    plan.memory_retained_row_capacity = 1U;
    plan.retained_row_capacity = 1U;
    plan.requested_worker_count = 0;
    plan.worker_count = 0;
    if (plan.peak_bytes == maximum ||
        slots > static_cast<std::uint64_t>(
                    std::vector<std::size_t>().max_size()) ||
        static_cast<std::uint64_t>(cols) >
            static_cast<std::uint64_t>(
                std::vector<std::uint8_t>().max_size())) {
      plan.refusal_reason = "address-space-unrepresentable";
      return plan;
    }
    plan.feasible = plan.budget_bytes > 0U &&
                    plan.peak_bytes <= plan.budget_bytes;
    if (!plan.feasible) {
      plan.refusal_reason = "memory-budget";
    }
    return plan;
  }
  // Zero is the unbounded trial budget (the time cutoff stops the search).
  const std::uint64_t trials_eff = static_cast<std::uint64_t>(
      trials < 1 ? std::numeric_limits<int>::max() : trials);
  const std::uint64_t stab_eff =
      static_cast<std::uint64_t>(std::max(1, stab_trials));
  const std::uint64_t maximum_batch_width =
      adaptive_weight_trials
          ? std::max(stab_eff,
                     std::min(trials_eff,
                              saturating_mul_bytes(stab_eff, 4ULL)))
          : std::min(trials_eff, stab_eff);
  const bool cc_mode = cc_update_enabled && !use_schedule && rank > 0U;
  const bool worker_local_lane = fixed_duration && merge_at_end && !use_schedule;
  // Where the pair pass runs (plan_random_ge_pair_scan, resolved by the caller on the search's rows), a trial also
  // emits up to as many pair rows as reduced rows.
  const bool pair_scan_possible = pair_scan_enabled && rank >= 2U;
  const std::uint64_t trial_row_bound =
      saturating_mul_bytes(static_cast<std::uint64_t>(rank), pair_scan_possible ? 2ULL : 1ULL);
  const int resolved_threads = resolve_worker_threads(threads);
  // Mirrors the search: a fixed number of CC walks, trials claimed per unit.
  const std::uint64_t cc_walk_count =
      cc_mode ? std::min<std::uint64_t>(static_cast<std::uint64_t>(low_weight::kCcWalkCount), trials_eff) : 0U;
  plan.requested_worker_count = std::max(
      1, static_cast<int>(std::min<std::uint64_t>(static_cast<std::uint64_t>(resolved_threads),
                                                   cc_mode ? cc_walk_count : trials_eff)));
  const std::uint64_t max_search_weight =
      tb > 1 && static_cast<std::size_t>(tb) <= cols &&
              cols % static_cast<std::size_t>(tb) == 0U
          ? static_cast<std::uint64_t>(cols / static_cast<std::size_t>(tb))
          : static_cast<std::uint64_t>(cols);

  // Empty bucket objects are O(width), but their packed scratch is lazy.  The
  // scheduler owns five width arrays plus transient batch/retention views.
  // Four conservative node allowances cover active_weights plus the stored,
  // returned-support, and protected sets that can coexist during pruning and
  // rank-frontier checks.
  const std::uint64_t bucket_table_bytes = saturating_mul_bytes(
      slots, static_cast<std::uint64_t>(sizeof(PackedRowSet)));
  const std::uint64_t width_array_bytes = saturating_mul_bytes(
      slots,
      static_cast<std::uint64_t>(
          3U * sizeof(std::size_t) + 3U * sizeof(int) +
          sizeof(double) + 2U * sizeof(std::uint8_t)));
  const std::uint64_t ordered_set_node_estimate =
      static_cast<std::uint64_t>(sizeof(int) + 4U * sizeof(void *) + 8U);
  const std::uint64_t active_set_bytes = saturating_mul_bytes(
      saturating_mul_bytes(max_search_weight, 4ULL),
      ordered_set_node_estimate);
  const std::uint64_t packed_basis_bytes = saturating_mul_bytes(
      saturating_mul_bytes(static_cast<std::uint64_t>(rank), words),
      static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  const std::size_t pair_half_words_sz =
      (tb == 3 && cols % 3U == 0U) ? native_common::packed_word_count(cols / 3U) : 0U;
  const bool pair_possible =
      tb == 3 && cols % 3U == 0U && !use_schedule && rank > 0U &&
      random_ge_paired != 0 &&
      (random_ge_paired == 1 || 2U * 64U * pair_half_words_sz <= cols);
  const std::uint64_t pair_half_words =
      pair_possible ? static_cast<std::uint64_t>(pair_half_words_sz) : 0ULL;
  const std::uint64_t pair_basis_bytes =
      pair_possible
          ? saturating_mul_bytes(
                saturating_mul_bytes(static_cast<std::uint64_t>(rank),
                                     saturating_mul_bytes(pair_half_words, 2ULL)),
                static_cast<std::uint64_t>(sizeof(std::uint64_t)))
          : 0ULL;
  const std::uint64_t packed_seed_bytes =
      include_basis_rows
          ? saturating_mul_bytes(
                saturating_mul_bytes(
                    static_cast<std::uint64_t>(seed_row_count), words),
                static_cast<std::uint64_t>(sizeof(std::uint64_t)))
          : 0U;
  const std::uint64_t schedule_bytes =
      use_schedule
          ? saturating_mul_bytes(
                static_cast<std::uint64_t>(schedule_row_count),
                saturating_mul_bytes(static_cast<std::uint64_t>(cols),
                                     sizeof(int)))
          : 0U;
  const std::uint64_t one_cc_walk_bytes = saturating_sum_bytes({
      // One persistent systematic CcWalk::B and its column/row state.
      packed_basis_bytes,
      saturating_mul_bytes(static_cast<std::uint64_t>(cols),
                           2ULL * sizeof(int) + 2ULL * sizeof(std::uint8_t)),
      (rank > 0U && rank <= 64U)
          ? saturating_mul_bytes(static_cast<std::uint64_t>(cols),
                                 sizeof(std::uint64_t))
          : 0ULL,
      saturating_mul_bytes(static_cast<std::uint64_t>(rank),
                           sizeof(int) + sizeof(std::uint32_t)),
      2ULL * 64ULL * sizeof(std::uint64_t),
  });
  // Every walk; each copies the shared packed basis into its own CcWalk::B.
  const std::uint64_t cc_state_bytes =
      (cc_mode && !worker_local_lane) ? saturating_mul_bytes(one_cc_walk_bytes, cc_walk_count) : 0U;
  // At the search boundary G_input, G_checks, and G_for_vectors coexist.  The
  // latter two each own the independent dense basis, while G_input owns the
  // supplied (possibly dependent) seed rows. Matrix itself is a contiguous
  // slab, so there is no hidden per-row allocation to add.
  // The packed lane owns no dense matrix: its packed input is the seed slab
  // charged above, or is charged here when seeding does not read it.
  const std::uint64_t dense_input_and_basis_bytes =
      packed_input
          ? (include_basis_rows
                 ? 0ULL
                 : saturating_mul_bytes(
                       saturating_mul_bytes(static_cast<std::uint64_t>(seed_row_count), words),
                       static_cast<std::uint64_t>(sizeof(std::uint64_t))))
          : saturating_add_bytes(
                saturating_mul_bytes(
                    saturating_add_bytes(
                        saturating_mul_bytes(static_cast<std::uint64_t>(rank), 2ULL),
                        static_cast<std::uint64_t>(seed_row_count)),
                    static_cast<std::uint64_t>(cols)),
                external_input_owner_bytes);
  // The rank-support and lowest-bucket probe trackers are always live. Two
  // additional trackers belong exclusively to opt-in timeline collection.
  const std::uint64_t one_timeline_rank_tracker_bytes =
      saturating_sum_bytes({
          saturating_mul_bytes(
              saturating_mul_bytes(words, 64ULL), sizeof(int)),
          saturating_mul_bytes(
              saturating_mul_bytes(
                  saturating_add_bytes(static_cast<std::uint64_t>(rank), 1ULL),
                  words),
              sizeof(std::uint64_t)),
      });
  const std::uint64_t timeline_rank_bytes = saturating_mul_bytes(
      timeline_enabled ? 4ULL : 2ULL,
      one_timeline_rank_tracker_bytes);

  // Each successful insertion changes one pending class. A trial emits at
  // most `rank` RREF rows, and as many pair rows again where the pair pass can
  // run (pair_scan.hpp; at most as many pairs as rows), and optional basis seeding
  // emits at most one event per supplied row, so E is a hard bound on
  // retained_insert calls even when frontier pruning later removes rows from
  // the mutable store.
  const std::uint64_t retained_insert_event_bound = saturating_add_bytes(
      include_basis_rows ? static_cast<std::uint64_t>(seed_row_count) : 0ULL,
      saturating_mul_bytes(trial_row_bound, trials_eff));
  const std::uint64_t retained_class_bound = std::min<std::uint64_t>(
      max_search_weight, retained_insert_event_bound);
  const std::uint64_t timeline_class_bound =
      timeline_enabled ? retained_class_bound : 0U;
  const bool rank_frontier_can_prune = low_weight_class_count == 0;
  // retained_store_changed is forced only after a strict frontier reduction.
  // Such a reduction permanently removes at least one active nonempty class
  // and can be attempted only before the loop and after a completed batch.
  const std::uint64_t frontier_sample_bound =
      timeline_enabled && rank_frontier_can_prune
          ? std::min<std::uint64_t>(
                timeline_class_bound,
                std::min<std::uint64_t>(
                    retained_insert_event_bound,
                    saturating_add_bytes(trials_eff, 1ULL)))
          : 0ULL;
  // evaluation() cannot append before the public base stride and is called at
  // most once per completed batch. Decimation only increases that stride.
  const std::uint64_t evaluation_sample_bound =
      timeline_enabled
          ? trials_eff /
                low_weight::BoundedSearchTimeline::kBaseEvaluationStride
          : 0U;
  const std::uint64_t append_event_bound =
      timeline_enabled
          ? saturating_sum_bytes({
                retained_insert_event_bound,
                frontier_sample_bound,
                evaluation_sample_bound,
                1ULL,  // finish(..., force=true)
            })
          : 0U;
  const std::uint64_t timeline_sample_bound = std::min<std::uint64_t>(
      kTimelinePayloadSampleCount, append_event_bound);
  // Current sparse sample intervals partition the insertion history; every
  // stored delta therefore requires at least one retained insertion.
  const std::uint64_t timeline_delta_entry_bound = std::min<std::uint64_t>(
      retained_insert_event_bound,
      saturating_mul_bytes(timeline_class_bound, timeline_sample_bound));
  std::uint64_t cumulative_timeline_entry_bound = saturating_mul_bytes(
      timeline_class_bound, timeline_sample_bound);
  if (append_event_bound <= kTimelinePayloadSampleCount &&
      timeline_class_bound > 0U) {
    // Before the first decimation insertion sampling has stride one. A class
    // first appears on an insertion sample, so C classes remove at least
    // 0+1+...+(C-1) entries from the dense C*S rectangle. Forced/evaluation
    // samples can all occur after discovery, making this bound tight.
    const std::uint64_t discovery_triangle = saturating_mul_bytes(
        timeline_class_bound, timeline_class_bound - 1ULL) / 2ULL;
    cumulative_timeline_entry_bound -= discovery_triangle;
  }

  // decimate() can transiently own the old sample vector, reserved kept
  // vector, and changes_since_kept map together. Four map-node allowances
  // cover the three persistent maps plus that transient/cumulative map; the
  // factors of two cover old+kept sparse entries and sample shells.
  const std::uint64_t timeline_cpp_sparse_bytes = saturating_sum_bytes({
      saturating_mul_bytes(timeline_class_bound, 4ULL * 64ULL),
      saturating_mul_bytes(
          saturating_mul_bytes(timeline_delta_entry_bound, 2ULL),
          static_cast<std::uint64_t>(
              sizeof(std::pair<int, std::size_t>))),
      saturating_mul_bytes(
          saturating_mul_bytes(timeline_sample_bound, 2ULL),
          static_cast<std::uint64_t>(
              sizeof(low_weight::SearchTimelineSample))),
  });

  // The payload repeats each nonzero weight in maps/lists: for tb=1 the
  // headline, Hamming and tb aliases plus retained/rank lists produce eight
  // occurrences; for tb>1 the search metric contributes six and Hamming two.
  // Timeline first-retained entries, sample shells and cumulative maps are
  // separate owners. Hamming stays bounded by cols even when block support
  // shrinks max_search_weight for tb=2/3.
  const std::uint64_t hamming_class_bound = std::min<std::uint64_t>(
      static_cast<std::uint64_t>(cols), retained_insert_event_bound);
  const std::uint64_t added_block_class_bound =
      post_vector_rows > 0U && retained_class_bound < max_search_weight
          ? 1ULL
          : 0ULL;
  const std::uint64_t added_hamming_class_bound =
      post_vector_rows > 0U &&
              hamming_class_bound < static_cast<std::uint64_t>(cols)
          ? 1ULL
          : 0ULL;
  // B rows are appended after retention. They can add one class to each
  // histogram, but they do not retroactively enter the retained/rank class
  // lists or the search timeline. In the tb>1 payload a block class occurs in
  // the headline and tb map/list pairs (four entries), while a Hamming class
  // occurs in its map/list pair (two entries).
  const std::uint64_t post_search_class_occurrence_bound =
      tb > 1
          ? saturating_add_bytes(
                saturating_mul_bytes(added_block_class_bound, 4ULL),
                saturating_mul_bytes(added_hamming_class_bound, 2ULL))
          : 0ULL;
  const std::uint64_t result_class_occurrence_bound = saturating_add_bytes(
      tb > 1
          ? saturating_add_bytes(
                saturating_mul_bytes(retained_class_bound, 6ULL),
                saturating_mul_bytes(hamming_class_bound, 2ULL))
          : saturating_mul_bytes(hamming_class_bound, 8ULL),
      post_search_class_occurrence_bound);
  const std::uint64_t payload_class_entries = saturating_add_bytes(
      result_class_occurrence_bound, timeline_class_bound);
  plan.payload_serialization_fixed_bytes =
      binding_transport
          ? result_payload_serialization_sparse_bytes(
                payload_class_entries, timeline_sample_bound,
                cumulative_timeline_entry_bound)
          : 0ULL;
  const std::uint64_t payload_json_text_bytes =
      binding_transport
          ? result_payload_json_text_sparse_bytes(
                payload_class_entries, timeline_sample_bound,
                cumulative_timeline_entry_bound)
          : 0ULL;
  // Two class vectors are built in WeightResult and copied into the outer
  // result before capture. A factor of two per vector covers geometric
  // capacity, so all four coexisting vectors require eight class slots.
  const std::uint64_t drain_class_vector_bytes = saturating_mul_bytes(
      saturating_mul_bytes(retained_class_bound, 8ULL),
      static_cast<std::uint64_t>(sizeof(int)));

  const std::uint64_t search_base_bytes = saturating_sum_bytes(
      {bucket_table_bytes, width_array_bytes, active_set_bytes,
       dense_input_and_basis_bytes, packed_basis_bytes, pair_basis_bytes,
       packed_seed_bytes, schedule_bytes, cc_state_bytes, timeline_rank_bytes,
       timeline_cpp_sparse_bytes, drain_class_vector_bytes,
       // Final drain reserves search rows and the admitted B suffix in one
       // dense slab while packed retained buckets are still live.
       post_vector_dense_bytes});
  const std::uint64_t packed_rref_bytes = saturating_mul_bytes(
      saturating_mul_bytes(static_cast<std::uint64_t>(rank), words),
      static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  const bool bitslice_executes =
      use_bitslice64 && bitslice_min_cols > 0 &&
      cols >= static_cast<std::size_t>(bitslice_min_cols) && rank <= 64U;
  const std::uint64_t rref_scratch_bytes = saturating_add_bytes(
      packed_rref_bytes,
      bitslice_executes
          ? saturating_mul_bytes(
                static_cast<std::uint64_t>(cols),
                static_cast<std::uint64_t>(sizeof(std::uint64_t)))
          : 0U);
  const std::uint64_t pair_worker_bytes =
      pair_possible
          ? saturating_sum_bytes({
                pair_basis_bytes,
                saturating_mul_bytes(static_cast<std::uint64_t>(cols / 3U),
                                     2ULL * sizeof(int)),
                saturating_mul_bytes(pair_half_words, 2ULL * sizeof(std::uint64_t)),
                saturating_mul_bytes(words, sizeof(std::uint64_t)),
            })
          : 0ULL;
  const std::uint64_t worker_local_extra_bytes =
      worker_local_lane
          ? saturating_sum_bytes({
                saturating_mul_bytes(slots, static_cast<std::uint64_t>(sizeof(std::size_t))),
                static_cast<std::uint64_t>(sizeof(low_weight::ClassRetainingRowDeduper)),
                cc_mode ? one_cc_walk_bytes : 0ULL,
            })
          : 0ULL;
  const std::uint64_t worker_width_bytes = saturating_sum_bytes({
      // With the pass, one row more: its buffer (RandomGePairPass), which a worker holds only when the gate enables it.
      saturating_mul_bytes(words, (pair_scan_possible ? 3ULL : 2ULL) * sizeof(std::uint64_t)),
      pair_scan_enabled ? static_cast<std::uint64_t>(sizeof(std::vector<std::uint64_t>)) : 0ULL,
      saturating_mul_bytes(static_cast<std::uint64_t>(cols),
                           5ULL * sizeof(int)),
      rref_scratch_bytes,
      pair_worker_bytes,
      worker_local_extra_bytes,
      static_cast<std::uint64_t>(sizeof(RandomGeWorkerState) +
                                 64U * (sizeof(PackedRowSet) +
                                        sizeof(std::size_t) +
                                        2U * sizeof(void *))),
  });
  // Before replay, the two live dispatch units together may hold one packed
  // candidate (slab, per-worker dedup set and its index) and one weight for
  // each row emitted by each of their trials (trial_row_bound per trial). A unit is at most the wider of
  // kRandomGeUnitTrialsPerWorker trials per worker and one batch.
  const auto batch_candidate_bytes_for = [&](int workers) {
    const std::uint64_t unit_trials = std::min<std::uint64_t>(
        trials_eff,
        std::max<std::uint64_t>(
            maximum_batch_width,
            random_ge_unit_trials_for(workers, cc_mode, rank, static_cast<std::size_t>(words))));
    return saturating_mul_bytes(
        saturating_mul_bytes(saturating_mul_bytes(unit_trials, 2ULL), trial_row_bound),
        saturating_add_bytes(saturating_mul_bytes(words, 3ULL * sizeof(std::uint64_t)), 32ULL + sizeof(int)));
  };

  const std::uint64_t packed_blob_row_bytes = saturating_mul_bytes(
      words, static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  plan.result_transport_per_retained_row_bytes =
      capture_vectors_for_binding
          ? saturating_mul_bytes(packed_blob_row_bytes, 2ULL)
          : 0U;
  const std::uint64_t search_per_retained_row_bytes = saturating_sum_bytes({
      static_cast<std::uint64_t>(cols),
      saturating_mul_bytes(
          words,
          3ULL * sizeof(std::uint64_t)),
      // Slab/hash metadata. Timeline and result-transport owners are accounted
      // in their own phase below.
      256ULL,
  });
  // Search/drain, native capture/serialization, Python JSON parsing and the
  // final bytes copy are disjoint lifetimes. Capacity is the minimum of their
  // individual capacities; adding their fixed and per-row terms would charge
  // dead worker/scheduler storage alongside the Python object graph.
  const std::uint64_t result_histogram_bytes = saturating_mul_bytes(
      saturating_mul_bytes(slots, 4ULL),
      static_cast<std::uint64_t>(sizeof(std::size_t)));
  const std::uint64_t result_timeline_native_bytes =
      timeline_enabled
          ? saturating_add_bytes(
                static_cast<std::uint64_t>(
                    sizeof(low_weight::BoundedSearchTimeline)),
                saturating_add_bytes(
                    timeline_cpp_sparse_bytes,
                    saturating_mul_bytes(
                        one_timeline_rank_tracker_bytes, 2ULL)))
          : 0U;
  const std::uint64_t result_class_vector_bytes = saturating_mul_bytes(
      saturating_mul_bytes(retained_class_bound, 4ULL),
      static_cast<std::uint64_t>(sizeof(int)));
  const std::uint64_t final_check_capacity_bytes =
      post_check_rows == 0U
          ? saturating_mul_bytes(static_cast<std::uint64_t>(rank), input_row_bytes)
          : saturating_mul_bytes(
                saturating_mul_bytes(
                    saturating_add_bytes(static_cast<std::uint64_t>(rank),
                                         post_check_rows),
                    static_cast<std::uint64_t>(cols)),
                2ULL);
  const std::uint64_t post_search_matrix_bytes = saturating_add_bytes(
      saturating_add_bytes(
          saturating_mul_bytes(static_cast<std::uint64_t>(seed_row_count), input_row_bytes),
          external_input_owner_bytes),
      final_check_capacity_bytes);
  const std::uint64_t post_vector_blob_bytes = saturating_mul_bytes(
      post_vector_rows, packed_blob_row_bytes);
  const std::uint64_t capture_fixed_bytes = saturating_sum_bytes({
      post_search_matrix_bytes,
      result_histogram_bytes,
      result_timeline_native_bytes,
      drain_class_vector_bytes,
      post_vector_dense_bytes,
      capture_vectors_for_binding ? post_vector_blob_bytes : 0ULL,
      capture_vectors_for_binding ? 32ULL : 0ULL,
  });
  const std::uint64_t capture_per_row_bytes =
      capture_vectors_for_binding
          ? saturating_add_bytes(static_cast<std::uint64_t>(cols),
                                 packed_blob_row_bytes)
          : 0ULL;
  const std::uint64_t native_json_fixed_bytes =
      binding_transport
          ? saturating_sum_bytes({
                saturating_mul_bytes(
                    static_cast<std::uint64_t>(seed_row_count), input_row_bytes),
                external_input_owner_bytes,
                result_histogram_bytes,
                result_timeline_native_bytes,
                result_class_vector_bytes,
                saturating_mul_bytes(payload_json_text_bytes, 2ULL),
                capture_vectors_for_binding ? post_vector_blob_bytes : 0ULL,
                capture_vectors_for_binding ? 32ULL : 0ULL,
            })
          : 0ULL;
  const std::uint64_t native_json_per_row_bytes =
      capture_vectors_for_binding ? packed_blob_row_bytes : 0ULL;
  const std::uint64_t binding_parse_fixed_bytes =
      binding_transport
          ? saturating_sum_bytes({
                plan.payload_serialization_fixed_bytes,
                saturating_mul_bytes(payload_json_text_bytes, 2ULL),
                capture_vectors_for_binding ? post_vector_blob_bytes : 0ULL,
                capture_vectors_for_binding ? 32ULL : 0ULL,
            })
          : 0ULL;
  const std::uint64_t binding_parse_per_row_bytes =
      capture_vectors_for_binding ? packed_blob_row_bytes : 0ULL;
  const std::uint64_t binding_copy_fixed_bytes =
      binding_transport && capture_vectors_for_binding
          ? saturating_sum_bytes({
                plan.payload_serialization_fixed_bytes,
                saturating_mul_bytes(post_vector_blob_bytes, 2ULL),
                64ULL,
            })
          : 0ULL;
  const std::uint64_t binding_copy_per_row_bytes =
      plan.result_transport_per_retained_row_bytes;

  const auto phase_capacity = [&](std::uint64_t fixed,
                                  std::uint64_t per_row,
                                  bool enabled,
                                  std::uint64_t budget) -> std::uint64_t {
    if (!enabled) {
      return maximum;
    }
    if (fixed == maximum || fixed > budget) {
      return static_cast<std::uint64_t>(0U);
    }
    if (per_row == 0U) {
      return maximum;
    }
    return (budget - fixed) / per_row;
  };
  const std::uint64_t minimum_search_fixed = saturating_add_bytes(
      search_base_bytes, worker_width_bytes);
  // The shared per-row model (row_store.hpp): a retained row lives in the
  // search store and in every post-search copy at once, so those costs add.
  // The search phase charges the larger of that model and the planner's own
  // row/slab/hash term, in its capacity and in its published peak alike.
  const low_weight::RetainedRowCost retained_cost =
      low_weight::retained_row_cost(cols);
  const std::uint64_t search_row_bytes =
      std::max(search_per_retained_row_bytes, retained_cost.total());
  // The admitted retained-row capacity for `workers` workers at `budget`
  // bytes and the phase that limits it; capacity 0 when nothing fits.
  struct PhaseLimit {
    std::uint64_t capacity = 0U;
    std::uint64_t fixed = 0U;
    std::uint64_t per_row = 0U;
  };
  const auto limit_for = [&](int workers, std::uint64_t budget) -> PhaseLimit {
    const std::uint64_t search_fixed = saturating_sum_bytes({
        search_base_bytes,
        saturating_mul_bytes(static_cast<std::uint64_t>(workers),
                             worker_width_bytes),
        (!worker_local_lane && workers > 1) ? batch_candidate_bytes_for(workers) : 0U,
    });
    PhaseLimit limit{phase_capacity(search_fixed, search_row_bytes, true, budget), search_fixed, search_row_bytes};
    const auto consider_phase = [&](std::uint64_t fixed,
                                    std::uint64_t per_row,
                                    bool enabled) {
      if (!enabled) {
        return;
      }
      const std::uint64_t capacity = phase_capacity(fixed, per_row, true, budget);
      if (capacity < limit.capacity) {
        limit = PhaseLimit{capacity, fixed, per_row};
      }
    };
    consider_phase(capture_fixed_bytes, capture_per_row_bytes,
                   capture_vectors_for_binding);
    consider_phase(native_json_fixed_bytes, native_json_per_row_bytes,
                   binding_transport);
    consider_phase(binding_parse_fixed_bytes,
                   binding_parse_per_row_bytes, binding_transport);
    consider_phase(binding_copy_fixed_bytes,
                   binding_copy_per_row_bytes,
                   binding_transport && capture_vectors_for_binding);
    const bool usable = limit.capacity > 0U && limit.capacity != maximum &&
                        limit.capacity <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    if (!usable) {
      limit.capacity = 0U;
    }
    return limit;
  };
  // The capacity is the reference one (the same at every thread count and
  // non-decreasing in the budget); the worker count is then the largest that
  // fits beside it.
  const auto capacity_for = [&](int workers, std::uint64_t budget) { return limit_for(workers, budget).capacity; };
  const std::uint64_t reference_capacity = low_weight::reference_row_capacity(
      capacity_for, [&](int workers, std::uint64_t budget) { return capacity_for(workers, budget) > 0U; },
      plan.budget_bytes);
  if (reference_capacity > 0U) {
    for (int workers = plan.requested_worker_count; workers >= 1; --workers) {
      const PhaseLimit limit = limit_for(workers, plan.budget_bytes);
      if (limit.capacity >= reference_capacity) {
        plan.worker_count = workers;
        plan.fixed_bytes = limit.fixed;
        plan.per_retained_row_bytes = limit.per_row;
        plan.memory_retained_row_capacity = static_cast<std::size_t>(reference_capacity);
        break;
      }
    }
  }
  if (plan.worker_count == 0) {
    plan.refusal_reason =
        minimum_search_fixed == maximum ||
                capture_fixed_bytes == maximum ||
                native_json_fixed_bytes == maximum ||
                binding_parse_fixed_bytes == maximum ||
                binding_copy_fixed_bytes == maximum
            ? "address-space-unrepresentable"
            : "memory-budget";
    plan.fixed_bytes = std::max({
        minimum_search_fixed,
        capture_vectors_for_binding
            ? capture_fixed_bytes
            : static_cast<std::uint64_t>(0U),
        binding_transport
            ? native_json_fixed_bytes
            : static_cast<std::uint64_t>(0U),
        binding_transport
            ? binding_parse_fixed_bytes
            : static_cast<std::uint64_t>(0U),
        binding_transport && capture_vectors_for_binding
            ? binding_copy_fixed_bytes
            : static_cast<std::uint64_t>(0U),
    });
    plan.peak_bytes = std::max({
        saturating_add_bytes(minimum_search_fixed, search_row_bytes),
        capture_vectors_for_binding
            ? saturating_add_bytes(capture_fixed_bytes,
                                   capture_per_row_bytes)
            : static_cast<std::uint64_t>(0U),
        binding_transport
            ? saturating_add_bytes(native_json_fixed_bytes,
                                   native_json_per_row_bytes)
            : static_cast<std::uint64_t>(0U),
        binding_transport
            ? saturating_add_bytes(binding_parse_fixed_bytes,
                                   binding_parse_per_row_bytes)
            : static_cast<std::uint64_t>(0U),
        binding_transport && capture_vectors_for_binding
            ? saturating_add_bytes(binding_copy_fixed_bytes,
                                   binding_copy_per_row_bytes)
            : static_cast<std::uint64_t>(0U),
    });
    if (plan.peak_bytes == maximum) {
      plan.refusal_reason = "address-space-unrepresentable";
    }
    return plan;
  }
  std::uint64_t memory_rows = static_cast<std::uint64_t>(
      plan.memory_retained_row_capacity);
  if (max_vectors > 0) {
    memory_rows = std::min<std::uint64_t>(
        memory_rows, static_cast<std::uint64_t>(max_vectors));
  }
  if (memory_guard_rows > 0) {
    memory_rows = std::min<std::uint64_t>(
        memory_rows, static_cast<std::uint64_t>(memory_guard_rows));
  }
  if (memory_rows == 0U) {
    plan.refusal_reason = "memory-budget";
    plan.peak_bytes = plan.fixed_bytes;
    return plan;
  }
  plan.retained_row_capacity = static_cast<std::size_t>(memory_rows);
  const std::uint64_t selected_search_fixed = saturating_sum_bytes({
      search_base_bytes,
      saturating_mul_bytes(static_cast<std::uint64_t>(plan.worker_count),
                           worker_width_bytes),
      (!worker_local_lane && plan.worker_count > 1) ? batch_candidate_bytes_for(plan.worker_count) : 0U,
  });
  if (pair_scan_enabled) {
    // The pass's share of that fixed part: per worker its pair row and the buffer's header, and, when the pass can
    // run, the pair rows the two live dispatch units hold beside the reduced rows (half of their candidates, since a
    // trial's row bound doubles with the pass).
    const std::uint64_t pass_worker_bytes = saturating_add_bytes(
        pair_scan_possible ? saturating_mul_bytes(words, static_cast<std::uint64_t>(sizeof(std::uint64_t))) : 0ULL,
        static_cast<std::uint64_t>(sizeof(std::vector<std::uint64_t>)));
    const std::uint64_t candidates = (pair_scan_possible && !worker_local_lane && plan.worker_count > 1)
                                         ? batch_candidate_bytes_for(plan.worker_count)
                                         : 0ULL;
    plan.pair_scan_planned_columns = cols;
    plan.pair_scan_planned_bytes = saturating_add_bytes(
        saturating_mul_bytes(static_cast<std::uint64_t>(plan.worker_count), pass_worker_bytes),
        candidates - candidates / 2U);
  }
  const std::uint64_t search_peak = saturating_add_bytes(
      selected_search_fixed,
      saturating_mul_bytes(memory_rows, search_row_bytes));
  const std::uint64_t capture_peak =
      capture_vectors_for_binding
          ? saturating_add_bytes(
                capture_fixed_bytes,
                saturating_mul_bytes(memory_rows, capture_per_row_bytes))
          : 0ULL;
  const std::uint64_t native_json_peak =
      binding_transport
          ? saturating_add_bytes(
                native_json_fixed_bytes,
                saturating_mul_bytes(memory_rows,
                                     native_json_per_row_bytes))
          : 0ULL;
  const std::uint64_t binding_parse_peak =
      binding_transport
          ? saturating_add_bytes(
                binding_parse_fixed_bytes,
                saturating_mul_bytes(memory_rows,
                                     binding_parse_per_row_bytes))
          : 0ULL;
  const std::uint64_t binding_copy_peak =
      binding_transport && capture_vectors_for_binding
          ? saturating_add_bytes(
                binding_copy_fixed_bytes,
                saturating_mul_bytes(memory_rows,
                                     binding_copy_per_row_bytes))
          : 0ULL;
  plan.peak_bytes = std::max(
      {search_peak, capture_peak, native_json_peak, binding_parse_peak,
       binding_copy_peak});
  plan.feasible = plan.peak_bytes != maximum &&
                  plan.peak_bytes <= plan.budget_bytes;
  if (!plan.feasible) {
    plan.refusal_reason = plan.peak_bytes == maximum
                              ? "address-space-unrepresentable"
                              : "memory-budget";
  }
  return plan;
}

static std::string randomized_preflight_failure_message(
    const RandomGeMemoryPreflight &plan) {
  std::ostringstream message;
  message << "random-GE search refused by memory preflight: "
          << plan.refusal_reason << " (estimated_fixed_bytes="
          << plan.fixed_bytes << ", estimated_peak_bytes=" << plan.peak_bytes
          << ", memory_budget_bytes=" << plan.budget_bytes << ")";
  return message.str();
}

struct RankSupportingWeightClasses {
  std::set<int> classes;
  int span_rank = 0;
  int lowest_class_span_rank = 0;
};

static int rank_of_weight_bucket(const PackedRowSet &bucket,
                                 std::size_t n,
                                 std::size_t target_rank) {
  if (target_rank == 0U) {
    return 0;
  }
  low_weight::IncrementalPackedRank tracker(native_common::packed_word_count(n),
                                            static_cast<int>(target_rank));
  // The capped rank does not depend on the insertion order.
  for (std::size_t index = 0; index < bucket.size(); ++index) {
    tracker.insert(bucket.row(index));
    if (static_cast<std::size_t>(tracker.rank()) >= target_rank) {
      break;
    }
  }
  return tracker.rank();
}

static RankSupportingWeightClasses rank_supporting_weight_subset(
    const std::vector<PackedRowSet> &by_weight,
    const std::set<int> &active_weights,
    std::size_t n,
    std::size_t target_rank,
    std::size_t max_consecutive_no_gain = 0) {
  // `max_consecutive_no_gain` bounds the work: keys are processed lowest-weight
  // first, and once this many consecutive inserts add no rank the span is taken
  // to be saturated and the scan stops. 0 disables the bound (exact behavior).
  // This is only enabled on the wall-clock-timeout path, where the invariant set
  // is already partial and the search may have accumulated millions of redundant
  // higher-weight codewords whose exact rank scan would otherwise run unbounded.
  RankSupportingWeightClasses out;
  if (n == 0 || active_weights.empty()) {
    return out;
  }
  low_weight::IncrementalPackedRank tracker(native_common::packed_word_count(n),
                                            static_cast<int>(target_rank));
  bool saw_lowest = false;
  std::size_t no_gain_run = 0U;
  bool saturated = false;

  for (int w : active_weights) {
    if (saturated || static_cast<std::size_t>(tracker.rank()) >= target_rank) {
      break;
    }
    const std::size_t idx = static_cast<std::size_t>(w);
    if (idx >= by_weight.size() || by_weight[idx].empty()) {
      continue;
    }
    const bool lowest_class = !saw_lowest;
    if (lowest_class && max_consecutive_no_gain != 0U) {
      // The bounded selection may stop inside this class, but its standalone
      // rank remains exact. The common exact path reuses the cumulative pass.
      out.lowest_class_span_rank = rank_of_weight_bucket(by_weight[idx], n, target_rank);
    }
    saw_lowest = true;
    // Without the no-gain bound, the selected classes and ranks do not depend
    // on the insertion order, so the slab is read in index order. The bounded
    // scan keeps the lexicographic order its stopping rule counts in.
    const PackedRowSet &bucket = by_weight[idx];
    std::vector<std::uint32_t> order;
    if (max_consecutive_no_gain != 0U) {
      order = bucket.sorted_indices();
    }
    for (std::size_t position = 0; position < bucket.size(); ++position) {
      const std::size_t index = order.empty() ? position : order[position];
      if (tracker.insert(bucket.row(index))) {
        out.classes.insert(w);
        no_gain_run = 0U;
      } else if (max_consecutive_no_gain != 0U) {
        if (++no_gain_run >= max_consecutive_no_gain) {
          saturated = true;
          break;
        }
      }
      if (static_cast<std::size_t>(tracker.rank()) >= target_rank) {
        break;
      }
    }
    if (lowest_class && max_consecutive_no_gain == 0U) {
      out.lowest_class_span_rank = tracker.rank();
    }
  }
  out.span_rank = tracker.rank();
  return out;
}

static std::vector<int> lowest_nonempty_weight_classes(
    const std::vector<PackedRowSet> &by_weight,
    const std::set<int> &active_weights,
    int low_weight_class_count) {
  std::vector<int> out;
  const int limit = std::max(0, low_weight_class_count);
  for (int w : active_weights) {
    if (w <= 0 || static_cast<std::size_t>(w) >= by_weight.size()) {
      continue;
    }
    if (by_weight[static_cast<std::size_t>(w)].empty()) {
      continue;
    }
    out.push_back(w);
    if (limit > 0 && static_cast<int>(out.size()) >= limit) {
      break;
    }
  }
  return out;
}

// Largest rank the exhaustive enumeration admits (2^31 states).
static constexpr std::size_t kExhaustiveMaxRank = 31U;
static constexpr std::uint64_t kExhaustiveMaxOperationalStates = 1ULL << kExhaustiveMaxRank;
// Rows per block when unpacking exhaustive output.
static constexpr std::size_t kExhaustiveBlockRows = 256U;

// Span of r-bit coefficient vectors (r <= kExhaustiveMaxRank). The
// exhaustive enumeration tracks spans on Gray indices: the basis rows are
// independent, so x -> xG is injective and linear, and a set of codewords has
// the rank of its set of coefficient vectors. The span keeps a basis of its
// annihilator, so a membership test costs one parity per missing dimension.
// A weight class often never reaches full rank (weight parity is a linear
// function of the coefficients), so the common test is a single parity.
struct CoefficientSpan {
  std::array<std::uint32_t, kExhaustiveMaxRank> basis{};
  std::array<std::uint32_t, kExhaustiveMaxRank> dual{};
  int rank = 0;
  int dual_rank = 0;

  explicit CoefficientSpan(std::size_t r) : dual_rank(static_cast<int>(r)) {
    for (std::size_t i = 0U; i < r; ++i) {
      dual[i] = 1U << i;
    }
  }

  bool full() const { return dual_rank == 0; }

  bool insert(std::uint32_t v) {
    int hit = 0;
    while (hit < dual_rank && __builtin_parity(v & dual[static_cast<std::size_t>(hit)]) == 0) {
      ++hit;
    }
    if (hit == dual_rank) {
      return false;
    }
    // Keep the annihilator vectors orthogonal to v, then drop the one used.
    const std::uint32_t pivot = dual[static_cast<std::size_t>(hit)];
    dual[static_cast<std::size_t>(hit)] = dual[static_cast<std::size_t>(--dual_rank)];
    for (int i = 0; i < dual_rank; ++i) {
      if (__builtin_parity(v & dual[static_cast<std::size_t>(i)]) != 0) {
        dual[static_cast<std::size_t>(i)] ^= pivot;
      }
    }
    basis[static_cast<std::size_t>(rank++)] = v;
    return true;
  }
};

// Contiguous Gray-index chunks per worker: workers claim chunks as they
// finish, so slower cores take fewer of them.
static constexpr std::uint64_t kExhaustiveChunksPerWorker = 16U;

static std::size_t exhaustive_chunk_count(std::uint64_t state_count, int worker_count) {
  return worker_count <= 1
             ? 1U
             : static_cast<std::size_t>(std::min<std::uint64_t>(
                   state_count, kExhaustiveChunksPerWorker * static_cast<std::uint64_t>(worker_count)));
}

struct ExhaustiveEnumerationPreflight {
  bool feasible = false;
  // The low-weight time limit stopped the enumeration before it finished.
  bool interrupted = false;
  std::string refusal_reason;
  std::uint64_t state_count = 0U;
  std::uint64_t peak_bytes = 0U;
  std::uint64_t payload_serialization_bytes = 0U;
  std::uint64_t result_transport_bytes = 0U;
  std::uint64_t transport_peak_bytes = 0U;
  std::size_t cols = 0U;
  std::size_t words = 0U;
  int worker_count = 0;
  // Inputs of the retained-row pricing, which is repeated once the counting
  // pass knows how many rows the retained classes hold.
  std::uint64_t existing_live_bytes = 0U;
  std::uint64_t working_bytes = 0U;
  bool dense_output = false;
  bool capture_vectors_for_binding = false;
};

// Price `retained_rows` output rows on top of the enumeration working set and
// decide feasibility. The preflight calls it with zero retained rows; the
// counting pass calls it again with the exact count.
static void price_exhaustive_retention(ExhaustiveEnumerationPreflight &plan,
                                       std::uint64_t retained_rows,
                                       int memory_budget_mb) {
  const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t budget_bytes =
      memory_budget_mb > 0
          ? static_cast<std::uint64_t>(memory_budget_mb) * 1024ULL * 1024ULL
          : 0U;
  const std::uint64_t histogram_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(plan.cols) + 1ULL,
      static_cast<std::uint64_t>(sizeof(std::size_t)));
  const std::uint64_t packed_output_bytes = saturating_mul_bytes(
      saturating_mul_bytes(retained_rows, static_cast<std::uint64_t>(plan.words)),
      static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  const std::uint64_t dense_output_bytes =
      plan.dense_output
          ? saturating_add_bytes(
                saturating_mul_bytes(retained_rows, static_cast<std::uint64_t>(plan.cols)),
                static_cast<std::uint64_t>(sizeof(Matrix)))
          : 0U;
  const std::uint64_t output_bytes = saturating_add_bytes(packed_output_bytes, dense_output_bytes);
  plan.result_transport_bytes = captured_result_transport_bytes(
      retained_rows, static_cast<std::uint64_t>(plan.words), plan.capture_vectors_for_binding);
  plan.transport_peak_bytes = saturating_sum_bytes(
      {plan.existing_live_bytes, output_bytes, plan.result_transport_bytes,
       histogram_bytes, plan.payload_serialization_bytes});
  plan.peak_bytes = std::max(saturating_add_bytes(plan.working_bytes, output_bytes),
                             plan.transport_peak_bytes);
  plan.refusal_reason.clear();
  plan.feasible = false;
  if (plan.peak_bytes == maximum ||
      saturating_mul_bytes(retained_rows, static_cast<std::uint64_t>(plan.words)) >
          static_cast<std::uint64_t>(std::vector<std::uint64_t>().max_size())) {
    plan.refusal_reason = "address-space-unrepresentable";
    return;
  }
  if (budget_bytes == 0U || plan.peak_bytes > budget_bytes) {
    plan.refusal_reason = "memory-budget";
    return;
  }
  plan.feasible = true;
}

// Pure, saturating preflight of the streaming exhaustive enumeration. It runs
// before any allocation whose size depends on the rank or the code width.
// The enumeration never holds the whole rowspace: a counting pass keeps, per
// worker, one counter and one coefficient span basis per weight class, and a
// second pass writes only the retained classes. Their size is known after the
// counting pass, which prices them again (price_exhaustive_retention).
static ExhaustiveEnumerationPreflight preflight_exhaustive_enumeration(
    std::size_t rank,
    std::size_t cols,
    std::uint64_t existing_live_bytes,
    int threads,
    int memory_budget_mb,
    bool lazy_unpack,
    bool require_dense_materialization,
    bool capture_vectors_for_binding) {
  ExhaustiveEnumerationPreflight plan;
  const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
  if (cols == std::numeric_limits<std::size_t>::max()) {
    plan.refusal_reason = "address-space-unrepresentable";
    plan.peak_bytes = maximum;
    return plan;
  }
  if (rank >= 63U) {
    plan.refusal_reason = "state-space-unrepresentable";
    plan.peak_bytes = maximum;
    return plan;
  }
  plan.state_count = 1ULL << rank;
  if (plan.state_count > kExhaustiveMaxOperationalStates) {
    plan.refusal_reason = "state-space-infeasible";
    plan.peak_bytes = maximum;
    return plan;
  }
  plan.cols = cols;
  plan.words = native_common::packed_word_count(cols);
  // One worker per 2^16 states: a small enumeration runs on the calling thread.
  plan.worker_count = std::max<int>(
      1,
      std::min<int>(resolve_worker_threads(threads),
                    static_cast<int>(std::min<std::uint64_t>(plan.state_count >> 16U, 256ULL))));
  plan.existing_live_bytes = existing_live_bytes;
  plan.dense_output = !lazy_unpack || require_dense_materialization;
  plan.capture_vectors_for_binding = capture_vectors_for_binding;

  const std::uint64_t histogram_slots = static_cast<std::uint64_t>(cols) + 1ULL;
  if (histogram_slots > static_cast<std::uint64_t>(std::vector<std::size_t>().max_size())) {
    plan.refusal_reason = "address-space-unrepresentable";
    plan.peak_bytes = maximum;
    return plan;
  }
  // A worker holds one slot per weight value and one span per weight class
  // it meets (at most one per codeword and per weight); each chunk holds one
  // counter per weight value.
  const std::uint64_t span_bytes = static_cast<std::uint64_t>(sizeof(CoefficientSpan));
  const std::uint64_t worker_bytes = saturating_sum_bytes(
      {saturating_mul_bytes(histogram_slots,
                            static_cast<std::uint64_t>(sizeof(std::size_t) + sizeof(int))),
       saturating_mul_bytes(std::min(histogram_slots, plan.state_count), span_bytes),
       saturating_mul_bytes(static_cast<std::uint64_t>(plan.words),
                            static_cast<std::uint64_t>(sizeof(std::uint64_t)))});
  const std::uint64_t packed_basis_bytes = saturating_mul_bytes(
      saturating_mul_bytes(static_cast<std::uint64_t>(rank), static_cast<std::uint64_t>(plan.words)),
      static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  const std::uint64_t chunk_count_bytes = saturating_mul_bytes(
      saturating_mul_bytes(static_cast<std::uint64_t>(exhaustive_chunk_count(plan.state_count, plan.worker_count)),
                           histogram_slots),
      static_cast<std::uint64_t>(sizeof(std::size_t)));
  // Per-chunk counts, merged counts, slots and spans, the keep mask, the
  // packed basis, the workers and the published class histogram.
  plan.working_bytes = saturating_sum_bytes(
      {existing_live_bytes, chunk_count_bytes, worker_bytes, histogram_slots, packed_basis_bytes,
       saturating_mul_bytes(static_cast<std::uint64_t>(plan.worker_count), worker_bytes),
       saturating_mul_bytes(histogram_slots, static_cast<std::uint64_t>(sizeof(std::size_t)))});
  plan.payload_serialization_bytes = result_payload_serialization_bytes(histogram_slots, 0U);
  price_exhaustive_retention(plan, 0U, memory_budget_mb);
  return plan;
}

static std::string exhaustive_preflight_failure_message(
    const ExhaustiveEnumerationPreflight &plan,
    int memory_budget_mb) {
  std::ostringstream message;
  message << "exhaustive enumeration refused by preflight: "
          << plan.refusal_reason << " (states=" << plan.state_count
          << ", estimated_peak_bytes=" << plan.peak_bytes
          << ", memory_budget_bytes="
          << (static_cast<std::uint64_t>(std::max(0, memory_budget_mb)) *
              1024ULL * 1024ULL)
          << ")";
  return message.str();
}

// Reflected Gray walk over the rowspace of an independent basis, cut into
// contiguous Gray-index chunks. Per-chunk results concatenated in chunk order
// are in Gray-index order whichever worker ran each chunk, so the output is
// the same for every thread count. Each worker reads the clock once per
// kExhaustivePollStates states; once `deadline` passes every worker stops and
// `stopped` stays set.
static constexpr std::uint64_t kExhaustivePollStates = 1ULL << 14U;

struct ExhaustiveWalk {
  PackedMatrix basis;
  std::size_t r = 0U;
  std::size_t n = 0U;
  std::size_t words = 0U;
  std::uint64_t total = 0U;
  int worker_count = 1;
  std::size_t chunk_count = 1U;
  low_weight::MetricLayout layout;
  autkit_clock::Clock::time_point deadline;
  mutable std::atomic<bool> stopped{false};

  ExhaustiveWalk(const Matrix &rows,
                 std::size_t ncols,
                 int tb,
                 std::size_t row_words,
                 int workers,
                 autkit_clock::Clock::time_point stop_at)
      : basis(pack_matrix_rows(rows, ncols)),
        r(rows.size()),
        n(ncols),
        words(row_words),
        total(1ULL << rows.size()),
        worker_count(workers),
        chunk_count(exhaustive_chunk_count(1ULL << rows.size(), workers)),
        layout(row_words, ncols, tb, tb == 3 && low_weight::rows_are_tripled(basis)),
        deadline(stop_at) {}

  bool poll() const {
    if (stopped.load(std::memory_order_relaxed)) {
      return true;
    }
    if (deadline != autkit_clock::Clock::time_point::max() &&
        autkit_clock::Clock::now() >= deadline) {
      stopped.store(true, std::memory_order_relaxed);
      return true;
    }
    return false;
  }

  std::pair<std::uint64_t, std::uint64_t> interval(std::size_t chunk) const {
    const auto chunks = static_cast<std::uint64_t>(chunk_count);
    const std::uint64_t start =
        std::max<std::uint64_t>(1U, (total * static_cast<std::uint64_t>(chunk)) / chunks);
    const std::uint64_t end = (total * static_cast<std::uint64_t>(chunk + 1U)) / chunks;
    return {start, end};
  }

  // visit(row, metric weight, Gray coefficient vector) for every nonzero
  // codeword of the chunk, in order.
  template <typename Visit>
  void walk(std::size_t chunk, Visit &&visit) const {
    const auto [start, end] = interval(chunk);
    if (start >= end) {
      return;
    }
    std::vector<std::uint64_t> acc(words, 0ULL);
    const std::uint64_t gray_start = start ^ (start >> 1U);
    for (std::size_t bit = 0U; bit < r; ++bit) {
      if (((gray_start >> bit) & 1ULL) != 0ULL) {
        low_weight::xor_words(acc.data(), basis.row(bit), words);
      }
    }
    for (std::uint64_t x = start; x < end; ++x) {
      if (((x - start) % kExhaustivePollStates) == 0U && poll()) {
        return;
      }
      const std::uint64_t *step = x != start ? basis.row(static_cast<std::size_t>(__builtin_ctzll(x))) : nullptr;
      int weight = 0;
      if (layout.tripled) {
        // Tripled [X|Z|X+Z] rows satisfy w_Pauli == w_Hamming / 2: fuse XOR + popcount.
        weight = (step != nullptr ? low_weight::xor_popcount_words(acc.data(), step, words)
                                  : low_weight::popcount_words(acc.data(), words)) /
                 2;
      } else if (layout.block) {
        if (step != nullptr) {
          low_weight::xor_words(acc.data(), step, words);
        }
        weight = packed_block_support::support_weight_capped(
            acc.data(), nullptr, layout.geometry, std::numeric_limits<int>::max());
      } else {
        // One fused pass: XOR the step row in and count the result.
        weight = step != nullptr ? low_weight::xor_popcount_words(acc.data(), step, words)
                                 : low_weight::popcount_words(acc.data(), words);
      }
      visit(acc.data(), weight, static_cast<std::uint32_t>(x ^ (x >> 1U)));
    }
  }

  // work(worker, chunk) once per chunk; each worker claims the next chunk.
  template <typename Work>
  void run(Work &&work) const {
    std::atomic<std::size_t> next{0U};
    auto worker = [&](int tid) {
      for (std::size_t chunk = next.fetch_add(1U); chunk < chunk_count && !poll();
           chunk = next.fetch_add(1U)) {
        work(tid, chunk);
      }
    };
    if (worker_count == 1) {
      worker(0);
    } else {
      low_weight::WorkerPool workers(worker_count);
      workers.run_indexed(worker_count, worker);
    }
  }
};

// Result of the counting pass: per-chunk class counts, the retained classes
// and their exact row count.
// Inclusive metric-weight bounds on the classes an exhaustive enumeration
// retains; a zero ceiling is unbounded.
struct ExhaustiveWeightBounds {
  int floor = 0;
  int ceiling = 0;

  bool active() const { return floor > 0 || ceiling > 0; }
  bool admits(std::size_t weight) const {
    return weight >= static_cast<std::size_t>(std::max(floor, 1)) &&
           (ceiling <= 0 || weight <= static_cast<std::size_t>(ceiling));
  }
};

struct ExhaustiveClassCounts {
  bool interrupted = false;
  std::vector<std::vector<std::size_t>> chunk_counts;
  std::vector<char> keep;
  std::size_t total_rows = 0U;
  std::size_t retained_rows = 0U;
  bool retention_applied = false;
  std::vector<int> retained_weight_classes;
  std::vector<int> rank_supporting_weight_classes;
  int rank_support_span_rank = 0;
  int lowest_class_span_rank = 0;
};

// Counting pass: one counter and one coefficient span per metric class. The
// classes kept are the rank-support frontier (the lightest classes whose
// union spans the input rank; whether a class raises the rank of the lighter
// ones does not depend on row order) plus the `class_count` lightest classes,
// both taken among the classes inside `bounds`.
static ExhaustiveClassCounts count_exhaustive_classes(
    const Matrix &rows,
    std::size_t n,
    int tb,
    int class_count,
    std::size_t input_rank,
    const ExhaustiveEnumerationPreflight &preflight,
    autkit_clock::Clock::time_point deadline,
    ExhaustiveWeightBounds bounds) {
  ExhaustiveClassCounts out;
  out.keep.assign(n + 1U, 1);
  if (rows.empty()) {
    return out;
  }
  const ExhaustiveWalk walk(rows, n, tb, preflight.words, preflight.worker_count, deadline);
  const auto workers = static_cast<std::size_t>(walk.worker_count);
  out.total_rows = static_cast<std::size_t>(walk.total - 1U);
  out.chunk_counts.assign(walk.chunk_count, std::vector<std::size_t>(n + 1U, 0U));
  std::vector<std::vector<int>> slots(workers, std::vector<int>(n + 1U, -1));
  std::vector<std::vector<CoefficientSpan>> spans(workers);
  walk.run([&](int tid, std::size_t chunk) {
    const auto t = static_cast<std::size_t>(tid);
    auto &count = out.chunk_counts[chunk];
    auto &slot = slots[t];
    auto &span = spans[t];
    walk.walk(chunk, [&](const std::uint64_t *, int weight, std::uint32_t coefficients) {
      const auto w = static_cast<std::size_t>(weight);
      ++count[w];
      if (slot[w] < 0) {
        slot[w] = static_cast<int>(span.size());
        span.emplace_back(walk.r);
      }
      CoefficientSpan &class_span = span[static_cast<std::size_t>(slot[w])];
      if (!class_span.full()) {
        class_span.insert(coefficients);
      }
    });
  });
  if (walk.stopped.load()) {
    out.interrupted = true;
    return out;
  }

  std::vector<std::size_t> class_counts(n + 1U, 0U);
  std::vector<int> class_slot(n + 1U, -1);
  std::vector<CoefficientSpan> class_spans;
  for (const auto &chunk_count : out.chunk_counts) {
    for (std::size_t w = 0U; w <= n; ++w) {
      class_counts[w] += chunk_count[w];
    }
  }
  // A span is order independent, so merging worker spans in any order is exact.
  for (std::size_t t = 0U; t < workers; ++t) {
    for (std::size_t w = 0U; w <= n; ++w) {
      if (slots[t][w] < 0) {
        continue;
      }
      if (class_slot[w] < 0) {
        class_slot[w] = static_cast<int>(class_spans.size());
        class_spans.emplace_back(walk.r);
      }
      CoefficientSpan &merged = class_spans[static_cast<std::size_t>(class_slot[w])];
      const CoefficientSpan &part = spans[t][static_cast<std::size_t>(slots[t][w])];
      for (int i = 0; i < part.rank; ++i) {
        merged.insert(part.basis[static_cast<std::size_t>(i)]);
      }
    }
  }
  std::vector<int> active_weights;
  for (std::size_t w = 1U; w <= n; ++w) {
    if (class_counts[w] > 0U && bounds.admits(w)) {
      active_weights.push_back(static_cast<int>(w));
    }
  }
  if (!active_weights.empty() || bounds.active()) {
    std::set<int> frontier;
    CoefficientSpan tracker(walk.r);
    for (int weight : active_weights) {
      const CoefficientSpan &class_span =
          class_spans[static_cast<std::size_t>(class_slot[static_cast<std::size_t>(weight)])];
      for (int i = 0; i < class_span.rank; ++i) {
        if (static_cast<std::size_t>(tracker.rank) < input_rank &&
            tracker.insert(class_span.basis[static_cast<std::size_t>(i)])) {
          frontier.insert(weight);
        }
      }
      if (weight == active_weights.front()) {
        out.lowest_class_span_rank = tracker.rank;
      }
      if (input_rank > 0U && static_cast<std::size_t>(tracker.rank) >= input_rank) {
        break;
      }
    }
    std::set<int> retained = frontier;
    for (std::size_t i = 0U;
         class_count > 0 && i < active_weights.size() && i < static_cast<std::size_t>(class_count);
         ++i) {
      retained.insert(active_weights[i]);
    }
    for (std::size_t w = 1U; w <= n; ++w) {
      out.keep[w] = retained.count(static_cast<int>(w)) > 0U ? 1 : 0;
    }
    out.retained_weight_classes.assign(retained.begin(), retained.end());
    out.rank_supporting_weight_classes.assign(frontier.begin(), frontier.end());
    out.rank_support_span_rank = tracker.rank;
    out.retention_applied = true;
  }
  for (std::size_t w = 0U; w <= n; ++w) {
    if (out.keep[w] != 0) {
      out.retained_rows += class_counts[w];
    }
  }
  return out;
}

// Second pass: write the retained classes as packed rows in Gray-index order
// at the offsets the counting pass fixed; unpack them unless the caller keeps
// packed output.
static WeightResult enumerate_retained_codewords(
    const Matrix &rows,
    std::size_t n,
    int tb,
    int class_count,
    bool lazy_unpack,
    const ExhaustiveClassCounts &counts,
    const ExhaustiveEnumerationPreflight &preflight,
    int requested_threads,
    autkit_clock::Clock::time_point deadline,
    bool &interrupted) {
  WeightResult out;
  out.method = "exhaustive";
  out.ge_backend = "exhaustive";
  out.requested_threads = requested_threads;
  out.effective_threads = preflight.worker_count;
  out.weight_counts.assign(n + 1U, 0U);
  if (rows.empty()) {
    out.effective_threads = 1;
    return out;
  }
  const ExhaustiveWalk walk(rows, n, tb, preflight.words, preflight.worker_count, deadline);
  const std::size_t chunks = walk.chunk_count;
  std::vector<std::size_t> offsets(chunks + 1U, 0U);
  // Every class's count, retained or not: the source code's exact histogram.
  out.exhaustive_weight_counts.assign(n + 1U, 0U);
  for (std::size_t c = 0U; c < chunks; ++c) {
    std::size_t kept = 0U;
    for (std::size_t w = 0U; w <= n; ++w) {
      out.exhaustive_weight_counts[w] += counts.chunk_counts[c][w];
      if (counts.keep[w] != 0) {
        kept += counts.chunk_counts[c][w];
        out.weight_counts[w] += counts.chunk_counts[c][w];
      }
    }
    offsets[c + 1U] = offsets[c] + kept;
  }
  const std::size_t retained_rows = offsets[chunks];
  const std::size_t words = walk.words;
  out.packed_rows.assign(retained_rows * words, 0ULL);
  out.packed_words = words;
  out.packed_ncols = n;
  out.packed_lazy = lazy_unpack;
  walk.run([&](int, std::size_t chunk) {
    std::size_t write = offsets[chunk];
    walk.walk(chunk, [&](const std::uint64_t *row, int weight, std::uint32_t) {
      if (counts.keep[static_cast<std::size_t>(weight)] == 0) {
        return;
      }
      std::memcpy(out.packed_rows.data() + write * words, row, words * sizeof(std::uint64_t));
      ++write;
    });
  });
  if (walk.stopped.load()) {
    interrupted = true;
    return out;
  }
  if (counts.retention_applied) {
    out.retained_weight_classes = counts.retained_weight_classes;
    out.stable_rank_support_applied = class_count <= 0;
    out.rank_supporting_weight_classes = counts.rank_supporting_weight_classes;
    out.rank_support_span_rank = counts.rank_support_span_rank;
    out.lowest_class_span_rank = counts.lowest_class_span_rank;
    out.accepted_rows_before_class_filter = counts.total_rows;
    out.native_class_retention_applied = true;
    out.accepted_rows_after_class_filter = retained_rows;
    out.discarded_non_retained_weight_rows = counts.total_rows - retained_rows;
  }
  if (!lazy_unpack) {
    unpack_packed_matrix_to_rows(
        out.packed_rows, retained_rows, n, words, out.rows, walk.worker_count, kExhaustiveBlockRows);
    // Dense rows own the result; release the packed allocation before
    // augmentation and result transport.
    decltype(out.packed_rows) released_packed_rows;
    out.packed_rows.swap(released_packed_rows);
    out.packed_words = 0U;
    out.packed_ncols = 0U;
    out.packed_lazy = false;
  }
  return out;
}

// Count every nonzero codeword's metric class, price the retained classes
// and write them when they fit. Gray index 0 is the zero vector, which is not
// a codeword the search reports, so a rank-0 rowspace yields no rows. Returns
// nullopt when the retained rows exceed the budget or `deadline` passes
// before both passes finish; `preflight` then carries the refusal (and
// `interrupted` for the deadline).
static std::optional<WeightResult> enumerate_exhaustive_codewords(
    const Matrix &rows,
    std::size_t cols,
    int tb,
    int class_count,
    std::size_t input_rank,
    bool lazy_unpack,
    int requested_threads,
    int memory_budget_mb,
    ExhaustiveEnumerationPreflight &preflight,
    autkit_clock::Clock::time_point deadline = autkit_clock::Clock::time_point::max(),
    ExhaustiveWeightBounds bounds = {}) {
  if (!preflight.feasible) {
    return std::nullopt;
  }
  const auto interrupt = [&preflight]() -> std::optional<WeightResult> {
    preflight.feasible = false;
    preflight.interrupted = true;
    preflight.refusal_reason = "low-weight time limit reached during exhaustive enumeration";
    return std::nullopt;
  };
  const ExhaustiveClassCounts counts =
      count_exhaustive_classes(rows, cols, tb, class_count, input_rank, preflight, deadline, bounds);
  if (counts.interrupted) {
    return interrupt();
  }
  price_exhaustive_retention(preflight, counts.retained_rows, memory_budget_mb);
  if (!preflight.feasible) {
    return std::nullopt;
  }
  bool interrupted = false;
  WeightResult out = enumerate_retained_codewords(
      rows, cols, tb, class_count, lazy_unpack, counts, preflight, requested_threads, deadline, interrupted);
  if (interrupted) {
    return interrupt();
  }
  return out;
}

static std::size_t capped_pow2(int shift) {
  if (shift <= 0) {
    return 1;
  }
  if (shift >= 60) {
    return (static_cast<std::size_t>(1) << 60);
  }
  return (static_cast<std::size_t>(1) << shift);
}


static constexpr int kRankSpanningStabTarget = 2;

// A search of the tripled lift of [X|Z] rows over `ncols` columns: each retained row back as its first `ncols`
// columns, its [X|Z] row (the lift adds X+Z after them), and the weight histograms to the [X|Z] width.
static void project_tripled_lift(WeightResult &out, std::size_t ncols) {
  const std::size_t words = native_common::packed_word_count(ncols);
  const std::uint64_t tail_mask = ncols % 64U == 0U ? ~0ULL : (1ULL << (ncols % 64U)) - 1ULL;
  if (out.packed_words > 0U && !out.packed_rows.empty()) {
    const std::size_t count = out.packed_rows.size() / out.packed_words;
    std::vector<std::uint64_t> projected(count * words, 0ULL);
    for (std::size_t i = 0; i < count; ++i) {
      std::uint64_t *dst = projected.data() + i * words;
      std::memcpy(dst, out.packed_rows.data() + i * out.packed_words, words * sizeof(std::uint64_t));
      dst[words - 1U] &= tail_mask;
    }
    out.packed_rows.swap(projected);
    out.packed_words = words;
    out.packed_ncols = ncols;
  }
  if (out.rows.size() > 0U) {
    Matrix projected(out.rows.size(), ncols);
    for (std::size_t i = 0; i < out.rows.size(); ++i) {
      std::memcpy(projected[i].data(), out.rows[i].data(), ncols);
    }
    out.rows = std::move(projected);
  }
  if (out.weight_counts.size() > ncols + 1U) {
    out.weight_counts.resize(ncols + 1U);
  }
  if (out.occurrence_weight_counts.size() > ncols + 1U) {
    out.occurrence_weight_counts.resize(ncols + 1U);
  }
  // Tripled rows are weighed exactly, so the occurrences are exact through the [X|Z] width.
  out.occurrence_exact_to = std::min(out.occurrence_exact_to, static_cast<int>(ncols));
  out.two_block_tripled_lift = true;
}

// The search over packed rows: `basis_packed` holds independent rows spanning
// the rowspace and `seed_rows_packed` the supplied generator rows (read only
// when `include_basis_rows`). `n` is the column count, also for an empty basis.
// Seconds per row the worker-local lane reserves for merging its workers' stores when they stop: measured at 0.14 to
// 0.23 us per row on 1 and 4 workers, and set above that so a loaded host still merges within the cutoff.
inline constexpr double kWorkerLocalMergeSecPerRow = 0.4e-6;

static WeightResult randomized_low_weight_rows_packed(const PackedMatrix &basis_packed,
                                               const PackedMatrix &seed_rows_packed,
                                               std::size_t n,
                                               int trials,
                                               int stab_trials,
                                               int stab_target,
                                               double low_weight_timeout_sec,
                                               std::uint64_t seed,
                                               int max_vectors,
                                               int low_weight_class_count,
                                               int tb,
                                               int threads,
                                               bool cc_update_enabled,
                                               std::size_t post_search_vector_rows,
                                               int memory_budget_mb,
                                               long long memory_guard_rows,
                                               const RandomGeMemoryPreflight &memory_preflight,
                                               const FlatPermutationSchedule *perm_schedule,
                                               bool use_bitslice64,
                                               int bitslice_min_cols,
                                               bool adaptive_weight_trials,
                                               bool heuristic_merge_reserve,
                                               bool include_basis_rows,
                                               bool timeline_enabled,
                                               bool show_progress = false,
                                               int *observed_effective_threads = nullptr,
                                               bool rank_aware_exit = false,
                                               bool fixed_duration = false,
                                               bool merge_at_end = false,
                                               int unique_target = 0,
                                               int unique_target_weight = 0,
                                               double saturation_target = 0.0,
                                               int random_ge_paired = -1,
                                               int saturation_min_hits = low_weight::kSaturationMinRowHits,
                                               bool windowed_hits = true,
                                               int random_ge_pair_scan = -1) {
  const int requested_threads = threads;
  if (!(saturation_target >= 0.0) || !std::isfinite(saturation_target)) {
    throw std::invalid_argument("saturation_target must be a finite non-negative number");
  }
  if (saturation_min_hits < 1 || saturation_min_hits > 255) {
    throw std::invalid_argument("saturation_min_hits must be between 1 and 255");
  }
  if (!memory_preflight.feasible) {
    throw std::runtime_error(
        randomized_preflight_failure_message(memory_preflight));
  }
  if (random_ge_lifts_two_blocks(tb, n, perm_schedule != nullptr && !perm_schedule->empty())) {
    // The tripled lift's Pauli weights, classes and rank frontier are the [X|Z] rows' own; only the rows narrow.
    WeightResult out = randomized_low_weight_rows_packed(
        tripled_lift(basis_packed, n), tripled_lift(seed_rows_packed, n), n / 2U * 3U, trials, stab_trials,
        stab_target, low_weight_timeout_sec, seed, max_vectors, low_weight_class_count, 3, threads, cc_update_enabled,
        post_search_vector_rows, memory_budget_mb, memory_guard_rows, memory_preflight, perm_schedule, use_bitslice64,
        bitslice_min_cols, adaptive_weight_trials, heuristic_merge_reserve, include_basis_rows, timeline_enabled,
        show_progress, observed_effective_threads, rank_aware_exit, fixed_duration, merge_at_end, unique_target,
        unique_target_weight, saturation_target, random_ge_paired, saturation_min_hits, windowed_hits,
        random_ge_pair_scan);
    project_tripled_lift(out, n);
    return out;
  }
  if (basis_packed.rows == 0U) {
    // A rank-0 rowspace has no nonzero codeword.
    WeightResult empty_out;
    empty_out.rows.reserve(post_search_vector_rows);
    empty_out.weight_counts.assign(n + 1U, 0U);
    empty_out.trials_requested = std::max(1, trials);
    empty_out.trials_done = 0;
    empty_out.requested_threads = requested_threads;
    empty_out.effective_threads = 1;
    empty_out.low_weight_timeout_sec = std::max(0.0, low_weight_timeout_sec);
    empty_out.stop_reason = "zero-rank";
    empty_out.method = "random-ge-empty";
    empty_out.ge_backend = "empty";
    return empty_out;
  }
  const bool trials_unbounded = trials < 1;
  if (trials_unbounded) {
    // Zero is the unbounded trial budget: the time cutoff stops the search.
    trials = std::numeric_limits<int>::max();
  }
  // The trial loops count in 64 bits: an unbounded CC walk passes 2^31 steps within minutes.
  const std::int64_t trial_budget = trials_unbounded ? std::numeric_limits<std::int64_t>::max() : trials;
  const int retained_class_limit = std::max(0, low_weight_class_count);
  if (stab_trials < 0 ||
      ((stab_target > 0 || rank_aware_exit) && stab_trials == 0)) {
    throw std::invalid_argument(
        "stab_trials must be positive when stab_target is positive or rank_aware_exit is enabled");
  }
  const int configured_stab_trials = stab_trials;
  stab_trials = std::max(1, stab_trials);
  stab_target = std::max(0, stab_target);
  const int effective_stab_target =
      stab_target > 0 ? stab_target
                      : (rank_aware_exit ? kRankSpanningStabTarget : 0);
  const bool stability_stop_enabled =
      !fixed_duration && configured_stab_trials > 0 && effective_stab_target > 0;
  if (trials_unbounded && !(low_weight_timeout_sec > 0.0) &&
      !stability_stop_enabled && !(saturation_target > 0.0) && unique_target == 0) {
    throw std::invalid_argument(
        "random-GE search has no stopping criterion: without a timer (timeout_sec or low_weight_timeout_sec) it "
        "needs a positive trials, stab_target, saturation_target or unique_target budget; fixed_duration and "
        "saturationTarget=0 leave it none");
  }
  threads = std::min(resolve_worker_threads(threads),
                     std::max(1, memory_preflight.worker_count));
  // Independent full-RREF trials use worker-owned scratch and a deterministic
  // post-barrier merge. Each CC walk is sequential; kCcWalkCount independent
  // walks run in parallel.

  const std::size_t r = basis_packed.rows;
  if (tb > 1 && n % static_cast<std::size_t>(tb) != 0U) {
    throw std::invalid_argument("random-GE matrix column count must be divisible by tb");
  }
  // Rows produced at each weight, repeats included; [0] counts every produced
  // row. The batch lane fills a weight's entry only while that weight is exact
  // for every thread count (at most the batch's scheduling bound); the
  // worker-local lane weighs every row exactly and fills every entry.
  WeightCountHistogram occurrence_weight_counts(n + 1U, 0U);
  // Entries up to this weight count every produced row; heavier ones are partial.
  int occurrence_exact_to = static_cast<int>(n);
  const bool use_schedule = (perm_schedule != nullptr && !perm_schedule->empty());
  // The Canteaut-Chabaud walk set up below runs on unscheduled, nonempty bases.
  const bool cc_mode = cc_update_enabled && !use_schedule && r > 0U;
  const std::size_t words_n =
      native_common::packed_word_count(n);
  // Every elimination, and every CC walk, runs on the shared packed matrix.
  // tb=3 rows are [X|Z|X+Z], and at most two of a qubit's three columns can be pivots: the last of the three in
  // trial order is the sum of the other two. Plain GE therefore eliminates a 2-block copy whose two slots per qubit
  // hold the trial's first two columns, at 2/3 of the row width, and rebuilds full rows for the output. Setting
  // AUTKIT_RANDOM_GE_PAIRED=0 eliminates the full rows instead; both give the same rows.
  const std::size_t pair_qubits = tb == 3 ? n / 3U : 0U;
  const std::size_t pair_half_words = native_common::packed_word_count(pair_qubits);
  const std::size_t pair_half_bits = pair_half_words * 64U;
  // Tripled rows (third block X+Z) span only tripled rows, so one check of the basis covers every row the search makes,
  // and their weight is half their bit count.
  const bool tripled = tb == 3 && basis_packed.rows > 0U && low_weight::rows_are_tripled(basis_packed);
  const bool paired_forced_on = random_ge_paired == 1;
  const bool paired_forced_off = random_ge_paired == 0;
  // Each half of the paired copy is padded to whole words, so by default it
  // runs only while its width stays within the tripled width (q = 72 pads 144
  // columns to 256, more than the 216 it replaces, and ran 13% slower).
  const bool pair_mode = tripled && !use_schedule && !paired_forced_off &&
                         (paired_forced_on || 2U * pair_half_bits <= n);
  PackedMatrix pair_basis;
  if (pair_mode) {
    pair_basis = PackedMatrix(basis_packed.rows, 2U * pair_half_bits);
    const std::size_t last_mask_bits = pair_qubits & 63U;
    const std::uint64_t tail_mask =
        last_mask_bits == 0U ? ~std::uint64_t{0} : ((std::uint64_t{1} << last_mask_bits) - 1U);
    for (std::size_t i = 0; i < basis_packed.rows; ++i) {
      const std::uint64_t *row = basis_packed.row(i);
      const auto row_word = [&](std::size_t idx) noexcept { return row[idx]; };
      std::uint64_t *dst_x = pair_basis.row(i);
      std::uint64_t *dst_z = dst_x + pair_half_words;
      for (std::size_t w = 0; w < pair_half_words; ++w) {
        const std::uint64_t m = (w + 1U == pair_half_words) ? tail_mask : ~std::uint64_t{0};
        dst_x[w] = packed_block_support::slice(row_word, words_n, 64U * w) & m;
        dst_z[w] = packed_block_support::slice(row_word, words_n, pair_qubits + 64U * w) & m;
      }
    }
  }
  const std::string ge_backend_used = "packed";
  // This is the actual retained-row capacity.  Keep its derivation next to
  // the store so seed rows and search discoveries are subject to exactly the
  // same bound.
  const std::size_t accumulation_max_vectors_rows =
      max_vectors > 0 ? static_cast<std::size_t>(max_vectors) : 0U;
  std::size_t accumulation_memory_budget_rows = 0U;
  const std::size_t accumulation_memory_guard_rows =
      memory_guard_rows > 0
          ? static_cast<std::size_t>(memory_guard_rows)
          : 0U;
  std::size_t accumulation_cap = accumulation_max_vectors_rows;
  if (memory_budget_mb > 0) {
    accumulation_memory_budget_rows =
        memory_preflight.memory_retained_row_capacity;
    accumulation_cap =
        accumulation_cap == 0U
            ? accumulation_memory_budget_rows
            : std::min(accumulation_cap,
                       accumulation_memory_budget_rows);
  }
  if (accumulation_memory_guard_rows > 0U) {
    accumulation_cap =
        accumulation_cap == 0U
            ? accumulation_memory_guard_rows
            : std::min(accumulation_cap,
                       accumulation_memory_guard_rows);
  }
  std::vector<std::string> accumulation_cap_sources;
  if (accumulation_cap > 0U) {
    if (accumulation_max_vectors_rows == accumulation_cap) {
      accumulation_cap_sources.emplace_back("max_vectors");
    }
    if (accumulation_memory_budget_rows == accumulation_cap) {
      accumulation_cap_sources.emplace_back("memory_budget_mb");
    }
    if (accumulation_memory_guard_rows == accumulation_cap) {
      accumulation_cap_sources.emplace_back("memory_guard_rows");
    }
  }
  std::string accumulation_cap_source = "unbounded";
  if (!accumulation_cap_sources.empty()) {
    accumulation_cap_source.clear();
    for (std::size_t index = 0U;
         index < accumulation_cap_sources.size(); ++index) {
      if (index != 0U) {
        accumulation_cap_source += "+";
      }
      accumulation_cap_source += accumulation_cap_sources[index];
    }
  }

  std::vector<PackedRowSet> by_weight(n + 1);
  for (std::size_t w = 0; w <= n; ++w) {
    by_weight[w].init(n);
  }
  // The supplied rows each class still holds, which the pair pass's out-of-reach estimate leaves out: a class keeps
  // them until it is dropped whole.
  std::vector<std::size_t> seeded_rows(n + 1, 0U);
  // The saturation stop's per-row hit counts, beside by_weight (same row index). The worker-local lane counts in its
  // workers' stores instead.
  const bool count_row_hits = saturation_target > 0.0;
  std::vector<low_weight::RowHitCounter> row_hits(count_row_hits ? n + 1U : 0U);
  // Windowed counting (windowedHits) on a CC walk: a row gains at most one hit per walk window, for both the per-row
  // minimum and the one-more test, whose hits are then the classes' windowed totals. Each walk numbers its windows by
  // its re-initializations; walks interleave, so a window is the pair (walk, re-initialization), and each walk keeps
  // the rows of its current window (walk_window_hits), so a row found alternately by two walks counts once in each
  // walk's window.
  const bool windowed_row_hits = count_row_hits && cc_mode && windowed_hits;
  low_weight::WalkWindowHits walk_window_hits;
  // The walk and window of the rows insert_global_row() is offered now.
  std::uint32_t current_hit_window = low_weight::RowHitCounter::kNoWindow;
  std::size_t current_hit_walk = 0U;
  // Whether a windowed repeat of row `index` of class `weight` is its first hit in the current walk window; an
  // independent trial's hit (kNoWindow) always counts.
  const auto first_in_walk_window = [&](std::uint32_t window, std::size_t walk, std::size_t weight,
                                        std::size_t index) {
    return window == low_weight::RowHitCounter::kNoWindow ||
           walk_window_hits.first(walk, window, low_weight::WalkWindowHits::key(weight, index));
  };
  const auto native_search_start = autkit_clock::Clock::now();
  low_weight::BoundedSearchTimeline search_timeline;
  search_timeline.begin(
      seed, static_cast<int>(r), native_search_start,
      timeline_enabled);
  std::size_t accumulated_row_count = 0U;
  bool hit_accumulation_cap = false;
  // The frontier is a pure function of the retained row sets and the current
  // frontier weight. `by_weight` only ever gains a row when an acceptance
  // succeeds -- in the batch merge, or directly in a width-one trial, always
  // through insert_global_row -- and only ever loses rows when
  // update_rank_frontier itself prunes a class or the memory guard's
  // make_room evicts whole classes, so a batch that accepted and evicted
  // nothing leaves the rank-supporting subset, and therefore the frontier,
  // exactly where the previous call left it. Recomputing the subset then
  // costs a full GF(2) rank pass over every retained row for a guaranteed
  // no-op, and most batches of a converged search accept nothing.
  // `retained_rows_version` is bumped at every accepting site and at every
  // eviction, so the recomputation runs only when the retained sets changed.
  std::uint64_t retained_rows_version = 1U;
  std::uint64_t frontier_checked_version = 0U;
  int minimum_inserted_weight = std::numeric_limits<int>::max();
  bool inserted_new_class = false;
  // Memory guard: a new row arriving at the accumulation cap is admitted
  // through the shared class-atomic plan_class_eviction() (row_store.hpp),
  // the Stern store guard's rule: duplicates are found first, the incoming
  // class takes part in the decision, heavier whole classes are evicted and
  // never split, and a heavier incoming class is refused without touching
  // lighter ones. Rows at or above the lowest evicted weight are rejected
  // from then on. Only a lightest class that alone fills the cap stops the
  // search.
  int guard_reject_weight = 0;
  std::size_t guard_evicted_rows = 0U;
  bool guard_evicted_since_sync = false;
  int rank_frontier_weight = 0;
  int rank_support_frontier_weight = 0;
  // The retained rows lighter than rank_support_frontier_weight, ranked as they arrive (below_frontier_weight is the
  // boundary they were collected for, zero while none is known). Rows at or below a known boundary are never dropped
  // while it stands, so it moves down exactly when the lighter rows span on their own; until then update_rank_frontier()
  // keeps it without ranking every retained row again.
  low_weight::IncrementalPackedRank below_frontier;
  int below_frontier_weight = 0;
  const auto rank_rows_below = [&](int weight) {
    below_frontier.reset(native_common::packed_word_count(n), static_cast<int>(r));
    below_frontier_weight = weight;
    for (std::size_t w = 1U; w < static_cast<std::size_t>(weight) && w < by_weight.size(); ++w) {
      const PackedRowSet &bucket = by_weight[w];
      for (std::size_t index = 0U; index < bucket.size(); ++index) {
        below_frontier.insert(bucket.row(index));
      }
    }
  };
  // Drop every retained class at or above `drop_from` and refuse those
  // weights from then on.
  const auto evict_from = [&](int drop_from) {
    for (std::size_t w = static_cast<std::size_t>(drop_from); w < by_weight.size(); ++w) {
      const std::size_t dropped = by_weight[w].size();
      if (dropped == 0U) {
        continue;
      }
      by_weight[w].reset(n);
      seeded_rows[w] = 0U;
      if (count_row_hits) {
        row_hits[w].clear();
      }
      accumulated_row_count -= dropped;
      guard_evicted_rows += dropped;
    }
    guard_reject_weight = guard_reject_weight == 0 ? drop_from : std::min(guard_reject_weight, drop_from);
    if (rank_frontier_weight > 0 && drop_from <= rank_frontier_weight) {
      rank_frontier_weight = 0;
      rank_support_frontier_weight = 0;
      below_frontier_weight = 0;
    }
    guard_evicted_since_sync = true;
    retained_rows_version += 1U;
    search_timeline.rebuild_retained_store_rank(
        [&](auto &&visit) {
          for (const auto &bucket : by_weight) {
            for (std::size_t index = 0U; index < bucket.size(); ++index) {
              visit(bucket.row(index), bucket.words);
            }
          }
        });
  };
  const auto make_room = [&](int incoming_weight) -> bool {
    std::vector<std::pair<int, std::size_t>> counts;
    for (std::size_t w = 1U; w < by_weight.size(); ++w) {
      if (!by_weight[w].empty()) {
        counts.emplace_back(static_cast<int>(w), by_weight[w].size());
      }
    }
    const low_weight::ClassEviction plan = low_weight::plan_class_eviction(
        std::move(counts), accumulation_cap, incoming_weight);
    if (plan.drop_from > 0) {
      evict_from(plan.drop_from);
    }
    if (plan.lightest_full) {
      hit_accumulation_cap = true;
    }
    return plan.admit;
  };
  const auto insert_global_row =
      [&](const std::uint64_t *row, int weight,
          std::uint64_t evaluations) -> bool {
    // Positive classes must not charge zero seed rows to the guard.
    if (weight <= 0 || static_cast<std::size_t>(weight) >= by_weight.size()) {
      return false;
    }
    if (guard_reject_weight > 0 && weight >= guard_reject_weight) {
      return false;
    }
    PackedRowSet &bucket = by_weight[static_cast<std::size_t>(weight)];
    if (count_row_hits) {
      const std::size_t existing = bucket.find(row);
      if (existing != PackedRowSet::npos) {
        low_weight::RowHitCounter &counter = row_hits[static_cast<std::size_t>(weight)];
        if (windowed_row_hits && evaluations != 0U) {
          if (first_in_walk_window(current_hit_window, current_hit_walk, static_cast<std::size_t>(weight), existing)) {
            counter.add_window_hit(saturation_min_hits, existing);
          }
        } else if (evaluations != 0U) {
          counter.add_hits(saturation_min_hits, existing, 1U);
        }
        return false;
      }
    }
    if (accumulation_cap != 0U && accumulated_row_count >= accumulation_cap &&
        (bucket.contains(row) || !make_room(weight))) {
      return false;
    }
    const bool new_class = bucket.empty();
    if (!bucket.insert(row)) {
      return false;
    }
    if (count_row_hits) {
      // Seeded rows (evaluations == 0) are supplied words, not sampled hits.
      const std::uint32_t initial_hits = evaluations == 0U ? 0U : 1U;
      if (windowed_row_hits) {
        low_weight::RowHitCounter &counter = row_hits[static_cast<std::size_t>(weight)];
        counter.add_row_in_window(saturation_min_hits, initial_hits, current_hit_window);
        if (initial_hits > 0U) {
          first_in_walk_window(current_hit_window, current_hit_walk, static_cast<std::size_t>(weight),
                               counter.counts.size() - 1U);
        }
      } else {
        row_hits[static_cast<std::size_t>(weight)].add_row(saturation_min_hits, initial_hits);
      }
    }
    ++accumulated_row_count;
    if (weight < below_frontier_weight) {
      below_frontier.insert(row);
    }
    retained_rows_version += 1U;
    minimum_inserted_weight = std::min(minimum_inserted_weight, weight);
    inserted_new_class = inserted_new_class || new_class;
    search_timeline.retained_insert(
        row, words_n, weight, evaluations);
    return true;
  };
  const low_weight::MetricLayout metric_layout(words_n, n, tb, tripled);
  const auto search_weight = [&](const std::uint64_t *row) {
    return low_weight::metric_weight_capped(
        row, metric_layout, std::numeric_limits<int>::max());
  };
  const std::size_t max_search_weight =
      (tb > 1 && static_cast<std::size_t>(tb) <= n &&
       (n % static_cast<std::size_t>(tb)) == 0U)
          ? n / static_cast<std::size_t>(tb)
          : n;
  std::vector<std::size_t> seen_counts(n + 1, 0);
  // These are search-scheduling state only. `by_weight` owns every discovery
  // independently of search scheduling, within the retained rank/class frontier.
  std::set<int> active_weights;
  std::vector<uint8_t> active_mask(n + 1U, 0U);
  // SEARCH scheduling and class retention use block support for every valid
  // tb>1 layout. Raw Hamming counts remain a payload diagnostic and are
  // recomputed from the returned rows by set_result_weight_counts().
  for (std::size_t w = 1; w <= max_search_weight; ++w) {
    active_weights.insert(static_cast<int>(w));
    active_mask[w] = 1U;
  }

  // Seeding the supplied generator rows is not a pre-populated output set: the
  // rows land in `by_weight` before the batch loop, and `seen_counts` is primed
  // from them immediately below. Those primed counts are the per-class growth
  // baseline the stability monitor and the adaptive class-pruning decision read
  // every batch, and at class-count 0 they also feed the rank frontier. So
  // `include_basis_rows=false` excludes the rows from the SEARCH; it is not
  // reproducible by filtering the returned rows afterwards.
  if (include_basis_rows && !(use_schedule && count_row_hits)) {
    // Under the saturation stop every retained row must gather saturation_min_hits empirical hits,
    // so only rows a trial can produce are seeded (unproducible rows would stay at 0 hits and lack orbit-mates).
    low_weight::SeedProducibility producible(basis_packed, seed_rows_packed.rows, count_row_hits,
                                             tripled ? 3 : 1);
    for (std::size_t i = 0; i < seed_rows_packed.rows; ++i) {
      const std::uint64_t *row = seed_rows_packed.row(i);
      const int w = search_weight(row);
      if (w >= 0 && static_cast<std::size_t>(w) <= n && producible(row)) {
        insert_global_row(row, w, 0U);
      }
      // Seeded rows are found words but not sampled hits: the occurrence
      // histogram, which the saturation stop reads, counts search rows only.
    }
  }
  for (std::size_t w = 1; w <= n; ++w) {
    seen_counts[w] = by_weight[w].size();
    seeded_rows[w] = by_weight[w].size();
  }

  std::vector<double> growth_ema(n + 1U, 0.0);
  std::vector<int> stall_rounds(n + 1U, 0);
  std::size_t rank_frontier_pruned_rows = 0U;
  // 64-bit: an unbounded fixed-duration CC walk passes 2^31 steps in well under an hour.
  std::int64_t trials_done = 0;
  auto update_rank_frontier = [&]() {
    // Positive requests keep the N lowest observed classes AND enough lower
    // classes to span the input; class zero keeps the lightest whole-class
    // prefix spanning the input. Once these boundaries are known, heavier
    // rows cannot be needed later: either boundary can only move down.
    if (retained_rows_version == frontier_checked_version) {
      return;
    }
    frontier_checked_version = retained_rows_version;
    const int new_minimum = minimum_inserted_weight;
    minimum_inserted_weight = std::numeric_limits<int>::max();
    const bool new_class = inserted_new_class;
    inserted_new_class = false;
    // Cache the spanning boundary separately from the N-class boundary. Once
    // the lightest classes span, words at or above the spanning boundary
    // cannot lower it; with a class count, only a new class can then move the
    // N-class boundary.
    if (rank_support_frontier_weight > 0 && new_minimum >= rank_support_frontier_weight &&
        (retained_class_limit == 0 || !new_class)) {
      return;
    }
    std::set<int> stored;
    for (std::size_t w = 1U; w < by_weight.size(); ++w) {
      if (!by_weight[w].empty() &&
          (rank_frontier_weight <= 0 || static_cast<int>(w) <= rank_frontier_weight)) {
        stored.insert(static_cast<int>(w));
      }
    }
    if (retained_class_limit > 0 &&
        stored.size() < static_cast<std::size_t>(retained_class_limit)) {
      return;
    }
    int frontier = rank_support_frontier_weight;
    // A known boundary moves down only once the rows lighter than it span on their own.
    if ((retained_class_limit == 0 || frontier == 0 || new_minimum < frontier) &&
        (frontier == 0 || below_frontier.rank() >= static_cast<int>(r))) {
      const RankSupportingWeightClasses support =
          rank_supporting_weight_subset(by_weight, stored, n, r);
      if (support.span_rank < static_cast<int>(r) || support.classes.empty()) {
        return;
      }
      frontier = *support.classes.rbegin();
      rank_support_frontier_weight = frontier;
      rank_rows_below(frontier);
    }
    if (retained_class_limit > 0) {
      int remaining_classes = retained_class_limit;
      for (int weight : stored) {
        if (--remaining_classes == 0) {
          frontier = std::max(frontier, weight);
          break;
        }
      }
    }
    if (rank_frontier_weight > 0 && frontier >= rank_frontier_weight) {
      return;
    }
    rank_frontier_weight = frontier;
    bool pruned_any = false;
    for (std::size_t w = static_cast<std::size_t>(frontier) + 1U; w < by_weight.size(); ++w) {
      const std::size_t pruned = by_weight[w].size();
      rank_frontier_pruned_rows += pruned;
      accumulated_row_count -= pruned;
      pruned_any = pruned_any || pruned > 0U;
      by_weight[w].reset(n);
      seeded_rows[w] = 0U;
      if (count_row_hits) {
        row_hits[w].clear();
      }
      active_mask[w] = 0U;
      seen_counts[w] = 0U;
      growth_ema[w] = 0.0;
      stall_rounds[w] = 0;
      active_weights.erase(static_cast<int>(w));
    }
    if (pruned_any) {
      search_timeline.rebuild_retained_store_rank(
          [&](auto &&visit) {
            for (const auto &bucket : by_weight) {
              for (std::size_t index = 0U;
                   index < bucket.size(); ++index) {
                visit(bucket.row(index), bucket.words);
              }
            }
          });
      search_timeline.retained_store_changed(
          static_cast<std::uint64_t>(trials_done));
    }
  };
  if (!hit_accumulation_cap) {
    update_rank_frontier();
  }

  int stable_count = 0;
  std::int64_t last_frontier_change_trial = 0;
  // Batches, or 32-trial chunks on the worker-local lane: a 16-worker CC walk passes 2^31 chunks in about 80 minutes.
  std::int64_t outer = 0;
  const int base_stab_trials = stab_trials;
  const int loop_hint = std::max(1, trials / std::max(1, base_stab_trials));
  const int min_batch_trials = std::max(1, base_stab_trials / 2);
  const int max_batch_trials = std::max(
      base_stab_trials,
      static_cast<int>(std::min<std::int64_t>(trials, 4LL * base_stab_trials)));
  std::size_t prev_total_growth = 0U;
  const double timeout_sec_eff = std::max(0.0, low_weight_timeout_sec);
  // Seed insertion and frontier setup are part of native_search_sec and must
  // consume the same budget as subsequent trials, as in the Stern engine.
  const auto timeout_start = native_search_start;
  auto low_weight_timed_out = [&]() -> bool {
    if (timeout_sec_eff <= 0.0) {
      return false;
    }
    return std::chrono::duration<double>(autkit_clock::Clock::now() - timeout_start).count() >=
           timeout_sec_eff;
  };

  // Canteaut–Chabaud incremental walk (shared low_weight::CcWalk). One counted
  // trial is one column swap; a fresh random full elimination re-seeds the walk
  // every cc_reinit_interval swaps. Consecutive walk trials are correlated, so
  // reaching the stability target also requires an independent full-RREF
  // confirmation batch. A newly discovered row resets stability and continues
  // the search. Budget-bound walk runs can cover fewer independent information
  // sets than full-RREF runs at the same trial count, so the walk is opt-in.
  const std::uint64_t cc_reinit_interval =
      std::max<std::uint64_t>(64U, 2U * static_cast<std::uint64_t>(r));
  // Independent Canteaut-Chabaud walks, a fixed number of them: trial t
  // always advances walk t mod cc_walk_count, so every thread count and host
  // finds the same rows.
  const bool worker_local_lane = fixed_duration && merge_at_end && !use_schedule;
  // The pair pass (pair_scan.hpp): a CC walk step, a permutation schedule and the worker-local lane keep the plain
  // trial. The preflight was planned with this same resolution.
  const low_weight::PairScanPlan pair_scan =
      plan_random_ge_pair_scan(basis_packed, n, tb, cc_update_enabled, use_schedule, fixed_duration, merge_at_end,
                               random_ge_paired, random_ge_pair_scan);
  // Whether batches still run the pass: cleared once the watched classes look out of reach (pair_scan.hpp), from the
  // replayed store at a batch boundary, so the same trial ends it on any thread count.
  bool pair_scan_active = pair_scan.enabled;
  std::int64_t pair_scan_stopped_at = -1;
  const char *pair_scan_stop_reason = "";
  const std::size_t cc_walk_count =
      cc_mode ? static_cast<std::size_t>(std::max(1, std::min(low_weight::kCcWalkCount, trials))) : 0U;
  std::vector<low_weight::CcWalk> cc_walks(worker_local_lane ? 0U : cc_walk_count);
  walk_window_hits.resize(cc_walks.size());
  // The hit window of a batch-lane trial once it has run: its walk and that walk's re-initialization count.
  const auto walk_hit_window = [&](std::uint64_t trial, bool walk_step) -> std::uint32_t {
    if (!windowed_row_hits || !walk_step || cc_walks.empty()) {
      return low_weight::RowHitCounter::kNoWindow;
    }
    const std::uint64_t index = trial % cc_walks.size();
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(cc_walks[index].inits) * cc_walks.size() + index) %
                                      low_weight::RowHitCounter::kNoWindow);
  };
  // `cc_confirmation_active` schedules the NEXT batch as independent full
  // RREFs. It is not proof that such a batch ran: the trial cap can be reached
  // in the walk batch that first raises it. Only `cc_stability_accepted`, set
  // after a completed stable confirmation batch, authorizes a stability stop.
  bool cc_confirmation_active = false;
  bool cc_stability_accepted = false;
  bool broke_on_stability = false;
  const int worker_capacity =
      std::max(1, cc_mode ? std::min<int>(threads, static_cast<int>(cc_walk_count))
                          : std::min(threads, trials));
  std::unique_ptr<low_weight::WorkerPool> worker_pool;
  if (worker_capacity > 1) {
    worker_pool =
        std::make_unique<low_weight::WorkerPool>(worker_capacity);
  }
  std::vector<RandomGeWorkerState> worker_states;
  worker_states.reserve(static_cast<std::size_t>(worker_capacity));
  for (int tid = 0; tid < worker_capacity; ++tid) {
    worker_states.emplace_back(n);
  }
  // The pair pass's buffers, one per worker, held only when the gate enables the pass.
  std::vector<std::vector<std::uint64_t>> pair_scan_rows(pair_scan.enabled ? static_cast<std::size_t>(worker_capacity)
                                                                           : 0U);
  const auto pair_pass_for = [&](int tid, int bound) {
    return RandomGePairPass{bound, pair_scan_rows.empty() ? nullptr : &pair_scan_rows[static_cast<std::size_t>(tid)]};
  };
  int maximum_effective_threads = 0;

  // Throttled progress bar (off by default; gated outside the hot loop).
  low_weight::ProgressReporter progress_reporter(
      show_progress, "lw random-ge");
  const auto lowest_active_class = [&]() -> std::pair<int, long long> {
    for (int w : active_weights) {
      if (w > 0 && !by_weight[static_cast<std::size_t>(w)].empty()) {
        return {w, static_cast<long long>(by_weight[static_cast<std::size_t>(w)].size())};
      }
    }
    return {0, 0};
  };

  // One trial: its permutation (or walk step) is a pure function of the seed
  // and the absolute trial index, so a trial produces the same rows on any
  // worker. `offer(row, weight)` sees every row the elimination produced,
  // with a weight capped at `weight_cap` (exact below it; tripled rows exact). With
  // `own_walk` a walk step advances the worker's own walk, whose state then
  // depends on which trials that worker ran. A positive `pair_pass.bound` runs the
  // pair pass (pair_scan.hpp) after a full elimination: it offers, after the
  // single rows, the XOR of each two reduced rows of weight at most
  // that bound, in increasing (i, j) and at most as many as there are rows (the
  // first ones), with its exact weight. The trial returns the pairs its pass
  // weighed and offered.
  const auto run_trial = [&](RandomGeWorkerState &state, std::uint64_t trial, bool walk_step, int weight_cap,
                             auto &&offer, bool own_walk, auto &&need_row,
                             RandomGePairPass pair_pass) -> RandomGePairCounts {
    // tripled rows get exact weights, so paired and full elimination report the same occurrence counts
    const int offer_cap = tripled ? std::numeric_limits<int>::max() : weight_cap;
    const auto offer_row = [&](const std::uint64_t *row, std::size_t) {
      offer(row, low_weight::metric_weight_capped(row, metric_layout, offer_cap));
    };
    const auto shuffled_columns = [&]() -> const std::vector<int> & {
      state.rng_perm.seed(splitmix64(seed ^ (0xA24BAED4963EE407ULL * (trial + 1U))));
      std::iota(state.perm_owned.begin(), state.perm_owned.end(), 0);
      low_weight::shuffle(state.perm_owned.begin(), state.perm_owned.end(), state.rng_perm);
      if (tb > 1) {
        low_weight::regroup_permutation_by_tb_inplace_scratch(
            state.perm_owned, tb, state.regroup_out,
            state.regroup_counts, state.regroup_offsets);
      }
      return state.perm_owned;
    };
    if (walk_step) {
      low_weight::CcWalk &walk =
          own_walk ? state.own_walk : cc_walks[static_cast<std::size_t>(trial % cc_walk_count)];
      state.rng_perm.seed(splitmix64(seed ^ (0x9FB21C651E98DF25ULL * (trial + 1U))));
      if (walk.initialized && walk.swaps_since_init < cc_reinit_interval &&
          walk.step(state.rng_perm, offer_row)) {
        return {};
      }
      if (!walk.init(basis_packed, shuffled_columns(), tb, low_weight_timed_out)) {
        return {};
      }
      for (std::size_t ri = 0; ri < walk.B.rows; ++ri) {
        offer_row(walk.B.row(ri), walk.B.words);
      }
      return {};
    }
    const auto eliminate = [&](const auto &perm, auto &&row_fn) {
      if (rref_packed_for_each_row_ex_scratch(basis_packed, n, perm, use_bitslice64, bitslice_min_cols,
                                              state.scratch_rows, state.scratch_col_masks, row_fn,
                                              low_weight_timed_out)) {
        state.bitslice64_executed = true;
      }
    };
    // The pair pass over the `streamed` reduced rows the elimination left in scratch_rows (none when the cutoff
    // ended it). Reduced echelon form puts the pivot rows first and a dependent input row's zero row after them, so
    // trimming the zero rows leaves rows whose XORs are distinct codewords, none of them a single row: each codeword
    // is offered at most once per trial.
    const auto offer_pairs = [&](std::size_t streamed, std::size_t stride, low_weight::PairWeight metric,
                                 std::size_t width, int max_raw, auto &&offer_one) {
      RandomGePairCounts counts;
      if (pair_pass.bound <= 0 || pair_pass.row == nullptr || streamed < 2U) {
        return counts;
      }
      const std::uint64_t *rows = state.scratch_rows.data();
      std::size_t count = streamed;
      while (count > 0U && std::all_of(rows + (count - 1U) * stride, rows + count * stride,
                                       [](std::uint64_t word) { return word == 0ULL; })) {
        --count;
      }
      std::vector<std::uint64_t> &pair_row = *pair_pass.row;
      pair_row.resize(stride);
      counts.weighed = low_weight::scan_row_pairs(
          rows, count, width, metric, max_raw, pair_pass.bound, [&](std::size_t i, std::size_t j) {
            packed_words::xor_words_into(pair_row.data(), rows + i * stride, rows + j * stride, stride);
            offer_one(pair_row.data(), stride);
            // At most as many pairs as rows, the first in (i, j) order: the preflight charges a trial with twice its
            // rows.
            return ++counts.offered < count;
          },
          // The cutoff is polled once per row, so a scan with no qualifying pair still stops at it.
          low_weight_timed_out);
      return counts;
    };
    if (pair_mode) {
      const std::vector<int> &perm = shuffled_columns();
      const std::size_t half = pair_half_words;
      const int qubits = static_cast<int>(pair_qubits);
      state.pair_mask_x.assign(half, 0ULL);
      state.pair_mask_z.assign(half, 0ULL);
      state.pair_order.resize(2U * pair_qubits);
      int *pair_order_out = state.pair_order.data();
      // perm holds each qubit's three columns together; keep the first two, and store X+Z in the slot of the dropped one
      const int two_qubits = 2 * qubits;
      const int half_bits_i = static_cast<int>(pair_half_bits);
      for (std::size_t k = 0; k < perm.size(); k += 3U) {
        const int p0 = perm[k];
        const int first = p0 >= two_qubits ? 2 : (p0 >= qubits ? 1 : 0);
        const int qubit = p0 - first * qubits;
        const int p1 = perm[k + 1U];
        const int second = p1 >= two_qubits ? 2 : (p1 >= qubits ? 1 : 0);
        const int dropped = 3 - first - second;
        if (dropped == 0) {
          low_weight::set_bit(state.pair_mask_x.data(), static_cast<std::size_t>(qubit));
        } else if (dropped == 1) {
          low_weight::set_bit(state.pair_mask_z.data(), static_cast<std::size_t>(qubit));
        }
        const bool z_slot_0 = first == 1 || (first == 2 && dropped == 1);
        const bool z_slot_1 = second == 1 || (second == 2 && dropped == 1);
        *pair_order_out++ = qubit + (z_slot_0 ? half_bits_i : 0);
        *pair_order_out++ = qubit + (z_slot_1 ? half_bits_i : 0);
      }
      if (state.pair_rows.rows != pair_basis.rows || state.pair_rows.cols != pair_basis.cols) {
        state.pair_rows = PackedMatrix(pair_basis.rows, pair_basis.cols);
      }
      for (std::size_t i = 0; i < pair_basis.rows; ++i) {
        const std::uint64_t *src_x = pair_basis.row(i);
        const std::uint64_t *src_z = src_x + half;
        std::uint64_t *x = state.pair_rows.row(i);
        std::uint64_t *z = x + half;
        for (std::size_t w = 0; w < half; ++w) {
          const std::uint64_t x0 = src_x[w];
          const std::uint64_t z1 = src_z[w] ^ (x0 & state.pair_mask_z[w]);
          z[w] = z1;
          x[w] = x0 ^ (z1 & state.pair_mask_x[w]);
        }
      }
      state.full_row.resize(words_n);
      state.paired_executed = true;
      const auto offer_pair_row = [&](const std::uint64_t *row, std::size_t) {
        const std::uint64_t *x = row;
        const std::uint64_t *z = row + half;
        const int w = packed_popcount::or_popcount_words(x, z, half);
        if (!need_row(w)) {
          offer(nullptr, w);
          return;
        }
        std::fill(state.full_row.begin(), state.full_row.end(), 0ULL);
        // undo the trial's slot change and write X, Z and X+Z at their tb=3 offsets
        const auto put = [&](std::size_t bit, std::uint64_t value) {
          const std::size_t shift = bit & 63U;
          state.full_row[bit >> 6U] |= value << shift;
          if (shift != 0U && (bit >> 6U) + 1U < words_n) {
            state.full_row[(bit >> 6U) + 1U] |= value >> (64U - shift);
          }
        };
        for (std::size_t word = 0; word < half; ++word) {
          const std::uint64_t x_original = x[word] ^ (z[word] & state.pair_mask_x[word]);
          const std::uint64_t z_original = z[word] ^ (x[word] & state.pair_mask_z[word]);
          put(64U * word, x_original);
          put(pair_qubits + 64U * word, z_original);
          put(2U * pair_qubits + 64U * word, x_original ^ z_original);
        }
        offer(state.full_row.data(), w);
      };
      std::size_t streamed = 0U;
      const auto stream_pair_row = [&](const std::uint64_t *row, std::size_t words) {
        ++streamed;
        offer_pair_row(row, words);
      };
      if (rref_packed_for_each_row_ex_scratch(state.pair_rows, 2U * pair_half_bits, state.pair_order, use_bitslice64,
                                              bitslice_min_cols, state.scratch_rows, state.scratch_col_masks,
                                              stream_pair_row, low_weight_timed_out)) {
        state.bitslice64_executed = true;
      }
      return offer_pairs(streamed, 2U * half, low_weight::PairWeight::PauliHalves, half, qubits, offer_pair_row);
    }
    if (use_schedule) {
      eliminate((*perm_schedule)[static_cast<std::size_t>(trial % static_cast<std::uint64_t>(perm_schedule->size()))],
                offer_row);
      return RandomGePairCounts{};
    }
    std::size_t streamed = 0U;
    const auto stream_row = [&](const std::uint64_t *row, std::size_t words) {
      ++streamed;
      offer_row(row, words);
    };
    eliminate(shuffled_columns(), stream_row);
    const low_weight::PairWeight metric =
        tripled ? low_weight::PairWeight::TripledFlat : low_weight::PairWeight::Hamming;
    return offer_pairs(streamed, words_n, metric, words_n, static_cast<int>(tripled ? 2U * (n / 3U) : n), offer_row);
  };

  // Parallel trials run in dispatch units far wider than one batch and are
  // replayed in trial order on this thread, batch by batch, with the batch's
  // own scheduling state. A unit collects with the scheduling state at its
  // start, which only ever narrows (classes are only deactivated and the
  // frontier only moves down), so the replay filter sees every row a trial
  // offered under the narrower state, and the retained rows, counters and
  // stop decisions are exactly those of a one-trial-at-a-time run: they do
  // not depend on the thread count. Trials computed past a stop are discarded.
  struct DispatchUnit {
    std::uint64_t begin = 0U;
    std::uint64_t end = 0U;
    // The pair bound its trials ran under (pair_scan.hpp; 0: no pass).
    int pair_bound = 0;
    // The weight cap represented by Span::capped_weight_rows (non-tripled runs; covers all w >= weight_cap).
    int weight_cap = 0;
    std::vector<RandomGeTrialRecords> records;
    std::vector<std::int32_t> owner;
    std::vector<std::uint32_t> span;
  };
  DispatchUnit units[2];
  std::uint64_t computed_end = 0U;
  // The pair bound of the last batch, and the trial from which batches have had it (the lookahead below).
  int pair_bound_in_force = -1;
  std::uint64_t pair_bound_since = 0U;
  // The pair pass over the replayed trials, whichever worker ran them.
  std::uint64_t pair_scan_weighed_total = 0U;
  std::uint64_t pair_scan_offered_total = 0U;
  const auto effective_pair_bound = [&](bool walk_steps, int frontier_weight, int cap_fallback) -> int {
    if (!pair_scan_active || walk_steps) {
      return 0;
    }
    if (frontier_weight > 0) {
      return frontier_weight;
    }
    for (auto it = active_weights.rbegin(); it != active_weights.rend(); ++it) {
      if (*it > 0 && static_cast<std::size_t>(*it) < by_weight.size() &&
          !by_weight[static_cast<std::size_t>(*it)].empty()) {
        return *it;
      }
    }
    return cap_fallback;
  };
  const auto dispatch_unit = [&](DispatchUnit &unit, std::uint64_t begin, std::uint64_t end,
                                 bool walk_steps) {
    const int unit_cap = [&]() {
      int cap = 0;
      for (int w : active_weights) {
        cap = std::max(cap, w);
      }
      return cap;
    }();
    // Capped counts stay exact up to both the collection cap and the
    // frontier, so the replay can decide both with any narrower state.
    const int weight_cap = std::max(unit_cap, rank_frontier_weight) + 1;
    // Pair rows reach the frontier at dispatch (or the heaviest active non-empty class before a frontier spans,
    // avoiding unbounded full-weight pair scans on batch 0).
    // The batch loop recomputes a unit whose batch has another bound before replaying it, so its pair
    // rows are those a one-worker run offers.
    const int unit_pair_bound = effective_pair_bound(walk_steps, rank_frontier_weight, unit_cap);
    const std::vector<std::uint8_t> &unit_mask = active_mask;  // not mutated while the unit runs
    const std::size_t count = static_cast<std::size_t>(end - begin);
    const int workers =
        walk_steps ? static_cast<int>(std::min<std::uint64_t>(
                         static_cast<std::uint64_t>(std::min<int>(worker_capacity, static_cast<int>(cc_walk_count))),
                         std::max<std::uint64_t>(1U, count)))
                   : static_cast<int>(std::min<std::uint64_t>(
                         static_cast<std::uint64_t>(worker_capacity), std::max<std::uint64_t>(1U, count)));
    unit.begin = begin;
    unit.end = end;
    unit.pair_bound = unit_pair_bound;
    unit.weight_cap = weight_cap;
    unit.owner.assign(count, -1);
    unit.span.assign(count, 0U);
    unit.records.resize(static_cast<std::size_t>(worker_capacity));
    const bool use_seen = !count_row_hits;
    const bool use_window = count_row_hits && windowed_row_hits;
    for (int tid = 0; tid < workers; ++tid) {
      unit.records[static_cast<std::size_t>(tid)].reset(n, use_seen, use_window);
    }
    alignas(128) std::atomic<std::uint64_t> next_item{walk_steps ? 0U : begin};
    const auto record_trial = [&](int tid, std::uint64_t trial) {
      RandomGeTrialRecords &records = unit.records[static_cast<std::size_t>(tid)];
      RandomGeTrialRecords::Span span;
      span.rows_begin = records.row_weights.size();
      span.weights_begin = records.all_weights.size();
      span.trial_offset = static_cast<std::uint32_t>(trial - begin);
      const RandomGePairCounts pairs = run_trial(
          worker_states[static_cast<std::size_t>(tid)], trial, walk_steps, weight_cap,
          [&](const std::uint64_t *row, int w) {
            if (!tripled && w >= weight_cap) {
              span.capped_weight_rows += 1U;
              return;
            }
            records.all_weights.push_back(w);
            if (w <= 0 || w > unit_cap || !unit_mask[static_cast<std::size_t>(w)] || row == nullptr) {
              return;
            }
            // `by_weight` is frozen while the unit runs: a row it already
            // retained would be a no-op at replay.
            const PackedRowSet &retained = by_weight[static_cast<std::size_t>(w)];
            if (count_row_hits) {
              // A repeat counts only while its row is short of the hit target. A row new to the store is recorded
              // at every hit, and the replay counts the later ones as repeats.
              const std::size_t existing = retained.find(row);
              if (existing != PackedRowSet::npos) {
                if (windowed_row_hits) {
                  const std::uint64_t rep_key = low_weight::WalkWindowHits::key(static_cast<std::size_t>(w), existing);
                  const std::uint32_t wnd = walk_hit_window(trial, walk_steps);
                  if (wnd == low_weight::RowHitCounter::kNoWindow || records.window_repeats.insert(wnd, rep_key)) {
                    records.repeats.push_back(rep_key);
                  }
                } else if (row_hits[static_cast<std::size_t>(w)].short_of(saturation_min_hits, existing)) {
                  records.repeats.push_back(low_weight::WalkWindowHits::key(static_cast<std::size_t>(w), existing));
                }
                return;
              }
              records.rows.insert(records.rows.end(), row, row + words_n);
              records.row_weights.push_back(w);
              return;
            }
            if (!retained.empty() && retained.contains(row)) {
              return;
            }
            if (records.seen.insert(row)) {
              records.rows.insert(records.rows.end(), row, row + words_n);
              records.row_weights.push_back(w);
            }
          },
          false,
          [&](int w) {
            return w > 0 && w <= unit_cap && unit_mask[static_cast<std::size_t>(w)] != 0U;
          },
          pair_pass_for(tid, unit_pair_bound));
      span.pairs_weighed = pairs.weighed;
      span.pairs_offered = pairs.offered;
      span.rows_end = records.row_weights.size();
      span.weights_end = records.all_weights.size();
      span.window = walk_hit_window(trial, walk_steps);
      records.repeat_ends.push_back(records.repeats.size());
      records.spans.push_back(span);
    };
    alignas(128) std::atomic<bool> batch_faulted{false};
    const auto worker_faulted = [&]() {
      return batch_faulted.load(std::memory_order_relaxed);
    };
    const std::uint64_t trial_chunk =
        workers > 1 ? std::max<std::uint64_t>(
                          1U, std::min<std::uint64_t>(4U, count / (4U * static_cast<std::uint64_t>(workers))))
                    : std::max<std::uint64_t>(1U, count);
    const auto run_worker = [&](int tid) {
      if (walk_steps) {
        // A walk's trials are sequential; whole walks are claimed.
        for (;;) {
          if (worker_faulted()) {
            return;
          }
          const std::uint64_t walk = next_item.fetch_add(1U, std::memory_order_relaxed);
          if (walk >= cc_walk_count) {
            return;
          }
          // A worker's walks are not in trial order, so its dedup sets are per
          // walk: a row or window repeat it suppresses was offered earlier in trial order.
          if (use_seen) {
            unit.records[static_cast<std::size_t>(tid)].seen.clear_reuse(n);
          }
          if (use_window) {
            unit.records[static_cast<std::size_t>(tid)].window_repeats.reset_window();
          }
          std::uint64_t trial = begin + (walk + cc_walk_count - begin % cc_walk_count) % cc_walk_count;
          for (; trial < end; trial += cc_walk_count) {
            if (worker_faulted() || low_weight_timed_out()) {
              return;
            }
            record_trial(tid, trial);
          }
        }
      }
      for (;;) {
        if (worker_faulted() || low_weight_timed_out()) {
          return;
        }
        const std::uint64_t chunk_begin = next_item.fetch_add(trial_chunk, std::memory_order_relaxed);
        if (chunk_begin >= end) {
          return;
        }
        const std::uint64_t chunk_end = std::min<std::uint64_t>(end, chunk_begin + trial_chunk);
        for (std::uint64_t trial = chunk_begin; trial < chunk_end; ++trial) {
          if (worker_faulted() || low_weight_timed_out()) {
            return;
          }
          record_trial(tid, trial);
        }
      }
    };
    maximum_effective_threads = std::max(maximum_effective_threads, workers);
    if (observed_effective_threads != nullptr) {
      *observed_effective_threads = std::max(*observed_effective_threads, workers);
    }
    if (workers <= 1) {
      run_worker(0);
    } else {
      worker_pool->run_indexed(workers, run_worker, &batch_faulted);
    }
    // Fill owner/span index tables after the join so workers never write to shared unit arrays.
    for (int tid = 0; tid < workers; ++tid) {
      const auto &spans = unit.records[static_cast<std::size_t>(tid)].spans;
      for (std::size_t s = 0U; s < spans.size(); ++s) {
        unit.owner[spans[s].trial_offset] = tid;
        unit.span[spans[s].trial_offset] = static_cast<std::uint32_t>(s);
      }
    }
  };
  // The trials a unit computes ahead of its batch, at most.
  const std::uint64_t unit_trials = random_ge_unit_trials_for(worker_capacity, cc_mode, r, words_n);
  // Makes [first, need_end) computed (or as much as the time cutoff allows), each unit reaching at least
  // `lookahead` trials past the computed ones, never exceeding max(need_end, max_speculate_end).
  const auto ensure_computed = [&](std::uint64_t first, std::uint64_t need_end, bool walk_steps,
                                   std::uint64_t lookahead, std::uint64_t max_speculate_end) {
    while (computed_end < need_end && !low_weight_timed_out()) {
      DispatchUnit *free_unit = nullptr;
      for (DispatchUnit &unit : units) {
        if (unit.end <= first) {
          free_unit = &unit;
          break;
        }
      }
      if (free_unit == nullptr) {
        throw std::logic_error("random-GE dispatch unit still holds unreplayed trials");
      }
      const std::uint64_t spec_limit =
          std::min<std::uint64_t>(static_cast<std::uint64_t>(trial_budget),
                                  std::max(need_end, max_speculate_end));
      const std::uint64_t end =
          lookahead > 0U ? std::min<std::uint64_t>(spec_limit,
                                                   std::max(need_end, computed_end + lookahead))
                         : need_end;
      dispatch_unit(*free_unit, computed_end, end, walk_steps);
      std::uint64_t contiguous_end = computed_end;
      while (contiguous_end < end &&
             free_unit->owner[static_cast<std::size_t>(contiguous_end - computed_end)] >= 0) {
        ++contiguous_end;
      }
      free_unit->end = contiguous_end;
      computed_end = contiguous_end;
    }
  };

  // Worker-local lane (fixed duration, `merge_at_end`). A fixed-duration run
  // needs none of the in-order replay's services -- stability, adaptive class
  // scheduling, per-batch rank frontier -- so each worker runs its own trials,
  // counts every row's weight, keeps its own lightest classes, and the stores
  // merge into `by_weight` once, at the stop. Trial content is a pure function
  // of (seed, trial index), and chunk c of trials always runs on worker
  // c mod workers, so a trial budget gives the same rows on every run with the
  // same thread count: each worker's walk and memory guard see a fixed trial
  // sequence. Without a guard or CC walks the rows are also the same on any
  // thread count. Only a time cutoff makes the completed trials
  // timing-dependent.
  // Each worker keeps its own store, so a live unique count exists only on this lane with one worker.
  if (unique_target > 0 && (!worker_local_lane || worker_capacity > 1 || unique_target_weight < 1)) {
    throw std::invalid_argument(
        "unique_target needs the fixed-duration worker-local lane, one worker and a positive "
        "unique_target_weight");
  }
  // Several workers mutate their own stores concurrently, so no decision could see the merged result; with one
  // worker it decides between trials on exactly the rows the merge returns.
  if (saturation_target > 0.0 && worker_local_lane && worker_capacity > 1) {
    throw std::invalid_argument("saturation_target on the fixed-duration worker-local lane needs one worker");
  }
  double incomplete_estimate = -1.0;
  std::uint64_t rows_below_min_hits = 0U;
  std::vector<std::pair<int, low_weight::ClassCounts>> saturation_classes;
  bool saturated = false;
  const char *saturation_reason = "saturated";
  // The reported estimates, summed over the retained classes (the lightest low_weight_class_count, or those up to the
  // rank frontier), so the stop waits for the heaviest: the one-more test it decides on and the coupon estimates.
  const auto report_saturation = [&](const low_weight::MissingEstimate &estimate) {
    const bool reported = estimate.covered && std::isfinite(estimate.incomplete);
    incomplete_estimate = reported ? estimate.incomplete : -1.0;
    rows_below_min_hits = estimate.below;
    saturation_classes = estimate.inputs;
    saturation_reason = low_weight::saturation_stop_reason(estimate);
    return estimate.stop;
  };
  const std::uint64_t missing_check_trials = static_cast<std::uint64_t>(std::max(1, base_stab_trials));
  std::int64_t missing_checked_trials = 0;
  std::optional<autkit_clock::Clock::time_point> lane_search_end;
  bool lane_timed_out = false;
  // The rows the worker-local lane's merge reserve charged when its workers stopped, the rows their stores held, and
  // the rows the stores held and dropped on the way.
  std::uint64_t lane_rows_held = 0U;
  std::uint64_t lane_rows_stored = 0U;
  std::uint64_t lane_rows_dropped = 0U;
  double unique_target_reached_sec = -1.0;
  std::int64_t unique_target_reached_trials = 0;
  if (worker_local_lane && !hit_accumulation_cap && !low_weight_timed_out()) {
    const int workers = worker_capacity;
    const std::size_t room =
        accumulation_cap > accumulated_row_count ? accumulation_cap - accumulated_row_count : 1U;
    const std::size_t worker_row_cap =
        accumulation_cap == 0U
            ? 0U
            : std::max<std::size_t>(1U, room / static_cast<std::size_t>(workers));
    std::vector<low_weight::ClassRetainingRowDeduper> worker_stores(static_cast<std::size_t>(workers));
    std::vector<WeightCountHistogram> worker_occurrences(static_cast<std::size_t>(workers),
                                                         WeightCountHistogram(n + 1U, 0U));
    std::vector<std::uint64_t> worker_trials(static_cast<std::size_t>(workers), 0U);
    std::vector<std::uint64_t> worker_chunks(static_cast<std::size_t>(workers), 0U);
    for (auto &store : worker_stores) {
      store.configure(retained_class_limit, true, 0, static_cast<long long>(worker_row_cap), n, 0, false);
      store.hard_row_limit = worker_row_cap;
    }
    const std::uint64_t trial_limit = static_cast<std::uint64_t>(trial_budget);
    // Uncapped weights keep the whole occurrence histogram exact.
    const int exact_weight_cap = static_cast<int>(n) + 1;
    // A worker whose own store fills stops by itself: cancelling the others at
    // a scheduling-dependent trial would make the merge nondeterministic. A
    // worker that throws stops the others.
    std::vector<std::uint8_t> worker_full(static_cast<std::size_t>(workers), 0U);
    // The saturation stop runs on the one worker (refused with more): between its trials it decides on the rows the
    // merge below returns, its store and the supplied rows `by_weight` already holds, without the weights its guard
    // refused. The frontier is searched within the saturated lightest classes and kept until they change.
    const bool saturation_stop = saturation_target > 0.0;
    struct FrontierCache {
      int prefix = -1;
      std::size_t rows = 0U;
      int window = 0;
    };
    FrontierCache frontier_cache;
    if (saturation_stop) {
      worker_stores[0].min_row_hits = saturation_min_hits;
      // The one worker runs one walk, its own: its re-initializations number the windows.
      worker_stores[0].windowed_hits = cc_mode && windowed_hits;
    }
    // Supplied rows of `w` the worker's store does not hold: the merge adds them.
    const auto supplied_beyond = [&](const low_weight::ClassRetainingRowDeduper &store, std::size_t w) {
      std::size_t extra = 0U;
      for (std::size_t index = 0U; index < by_weight[w].size(); ++index) {
        extra += store.contains(by_weight[w].row(index), words_n, static_cast<int>(w)) ? 0U : 1U;
      }
      return extra;
    };
    const auto merged_frontier = [&](const low_weight::ClassRetainingRowDeduper &store, int max_weight) {
      return low_weight::gf2_rank_scan(words_n, static_cast<int>(r), [&](auto &&sink) {
               for (std::size_t w = 1U; w < by_weight.size() && static_cast<int>(w) <= max_weight; ++w) {
                 for (std::size_t index = 0U; index < by_weight[w].size(); ++index) {
                   if (sink(by_weight[w].row(index), static_cast<int>(w))) {
                     return;
                   }
                 }
                 const auto found = store.classes.find(static_cast<int>(w));
                 if (found == store.classes.end()) {
                   continue;
                 }
                 for (std::size_t index = 0U; index < found->second.size(); ++index) {
                   if (sink(found->second.row(index), static_cast<int>(w))) {
                     return;
                   }
                 }
               }
             }).second;
    };
    std::atomic<bool> any_worker_timed_out{false};
    std::atomic<bool> batch_faulted{false};
    const auto worker_faulted = [&]() {
      return batch_faulted.load(std::memory_order_relaxed);
    };
    // The workers' stores merge only after they stop, and that merge is part of the cutoff: with millions of rows held
    // it took a fifth to two thirds of a second past it. The workers therefore stop once the time left would no longer
    // cover merging the rows they hold, at a deliberately high cost per row.
    std::atomic<std::uint64_t> rows_held{0U};
    // The rows each worker's store held and then dropped, which rows_held no longer charges.
    std::vector<std::uint64_t> worker_rows_dropped(static_cast<std::size_t>(workers), 0U);
    const auto out_of_time = [&]() {
      if (timeout_sec_eff <= 0.0) {
        return false;
      }
      const double elapsed = std::chrono::duration<double>(autkit_clock::Clock::now() - timeout_start).count();
      const double merge = static_cast<double>(rows_held.load(std::memory_order_relaxed)) * kWorkerLocalMergeSecPerRow;
      return elapsed + merge >= timeout_sec_eff;
    };
    const std::uint64_t chunk_trials = std::max<std::uint64_t>(
        1U, std::min<std::uint64_t>(kRandomGeUnitTrialsPerWorker,
                                    trial_limit / static_cast<std::uint64_t>(std::max(1, workers))));
    const auto run_worker = [&](int tid) {
      const std::size_t index = static_cast<std::size_t>(tid);
      RandomGeWorkerState &state = worker_states[index];
      low_weight::ClassRetainingRowDeduper &store = worker_stores[index];
      WeightCountHistogram &occurrences = worker_occurrences[index];
      std::size_t counted_rows = 0U;  // the rows of this worker's store rows_held counts
      // Each worker adds what its store gained and takes back what it dropped (a class or row cap evicts rows), so
      // rows_held is the rows the stores hold now; once more as the worker stops, so the lane's count is exact.
      const auto sync_rows_held = [&]() {
        if (store.row_count > counted_rows) {
          rows_held.fetch_add(static_cast<std::uint64_t>(store.row_count - counted_rows), std::memory_order_relaxed);
        } else if (store.row_count < counted_rows) {
          rows_held.fetch_sub(static_cast<std::uint64_t>(counted_rows - store.row_count), std::memory_order_relaxed);
          worker_rows_dropped[index] += static_cast<std::uint64_t>(counted_rows - store.row_count);
        }
        counted_rows = store.row_count;
      };
      struct SyncAtExit {
        const decltype(sync_rows_held) &sync;
        ~SyncAtExit() { sync(); }
      } sync_at_exit{sync_rows_held};
      for (std::uint64_t chunk = index;; chunk += static_cast<std::uint64_t>(workers)) {
        if (worker_faulted()) {
          return;
        }
        const std::uint64_t begin = chunk * chunk_trials;
        if (begin >= trial_limit) {
          return;
        }
        const std::uint64_t end = std::min(trial_limit, begin + chunk_trials);
        worker_chunks[index] += 1U;
        for (std::uint64_t trial = begin; trial < end; ++trial) {
          if (worker_faulted()) {
            return;
          }
          sync_rows_held();
          if (out_of_time()) {
            any_worker_timed_out.store(true, std::memory_order_relaxed);
            return;
          }
          // An elimination the cutoff ends streams no rows and is not counted;
          // a walk step always completes, even when it changes no row.
          bool produced_rows = false;
          run_trial(
              state, trial, cc_mode, exact_weight_cap,
              [&](const std::uint64_t *row, int w) {
                produced_rows = true;
                if (w <= 0 || static_cast<std::size_t>(w) >= occurrences.size()) {
                  return;
                }
                occurrences[0] += 1U;
                occurrences[static_cast<std::size_t>(w)] += 1U;
                if (row == nullptr) {
                  store.note_rejected_weight(w);
                } else {
                  store.hit_window = state.own_walk.inits;
                  store.insert(row, words_n, w);
                }
              },
              true,
              [&](int w) { return !store.rejects_without_allocation(w); },
              RandomGePairPass{});
          if (!produced_rows && (!cc_mode || low_weight_timed_out())) {
            if (low_weight_timed_out()) {
              any_worker_timed_out.store(true, std::memory_order_relaxed);
              return;
            }
          } else {
            worker_trials[index] += 1U;
          }
          if (unique_target > 0 && unique_target_weight > 0 &&
              static_cast<std::size_t>(unique_target_weight) < by_weight.size()) {
            const std::size_t uw = static_cast<std::size_t>(unique_target_weight);
            const std::size_t extra_unique = by_weight[uw].empty() ? 0U : supplied_beyond(store, uw);
            if (store.class_size(unique_target_weight) + extra_unique >=
                static_cast<std::size_t>(unique_target)) {
              unique_target_reached_sec =
                  std::chrono::duration<double>(autkit_clock::Clock::now() - native_search_start).count();
              unique_target_reached_trials = static_cast<std::int64_t>(worker_trials[index]);
              return;
            }
          }
          if (saturation_stop && worker_trials[index] > 0U && worker_trials[index] % missing_check_trials == 0U) {
            const int refused = store.memory_guard_reject_weight;
            const auto counts = [&](std::size_t w) {
              low_weight::ClassCounts c;
              if (refused > 0 && static_cast<int>(w) >= refused) {
                return c;  // the merge drops the weights the guard refused, supplied rows included
              }
              const std::size_t extra = by_weight[w].empty() ? 0U : supplied_beyond(store, w);
              c.hits = store.windowed_hits ? store.windowed_class_hits(static_cast<int>(w)) : occurrences[w];
              c.distinct = store.class_size(static_cast<int>(w)) + extra;
              c.below = store.rows_below_min_hits(static_cast<int>(w)) + (saturation_min_hits > 0 ? extra : 0U);
              return c;
            };
            low_weight::SaturationCheck check{occurrences.size() - 1U, low_weight_class_count, 0,
                                              low_weight::guard_window_weight(refused), worker_trials[index],
                                              saturation_target};
            if (low_weight_class_count <= 0) {
              // The store keeps no rank frontier, so it is found among the saturated lightest classes: only they can
              // make up a saturated window, and the rank scan stays within them.
              const int prefix = low_weight::saturated_prefix_weight(check.max_weight, saturation_target, counts);
              std::size_t rows = 0U;
              for (auto it = store.classes.begin(); it != store.classes.end() && it->first <= prefix; ++it) {
                rows += it->second.size();
              }
              if (frontier_cache.prefix != prefix || frontier_cache.rows != rows) {
                frontier_cache = {prefix, rows, prefix > 0 ? std::max(0, merged_frontier(store, prefix)) : 0};
              }
              check.window_weight = frontier_cache.window;
            }
            const low_weight::MissingEstimate estimate = low_weight::saturation_decision(check, counts);
            saturated = report_saturation(estimate);
            if (saturated) {
              return;
            }
          }
          if (store.capacity_reached) {
            worker_full[index] = 1U;
            return;
          }
        }
      }
    };
    maximum_effective_threads = std::max(maximum_effective_threads, workers);
    if (observed_effective_threads != nullptr) {
      *observed_effective_threads = std::max(*observed_effective_threads, workers);
    }
    if (workers <= 1) {
      run_worker(0);
    } else {
      worker_pool->run_indexed(workers, run_worker, &batch_faulted);
    }

    std::uint64_t completed_trials = 0U;
    for (int tid = 0; tid < workers; ++tid) {
      const std::size_t index = static_cast<std::size_t>(tid);
      completed_trials += worker_trials[index];
      outer += static_cast<std::int64_t>(worker_chunks[index]);
      for (std::size_t w = 0U; w < occurrence_weight_counts.size(); ++w) {
        occurrence_weight_counts[w] += worker_occurrences[index][w];
      }
    }
    trials_done = static_cast<std::int64_t>(completed_trials);
    lane_rows_held = rows_held.load(std::memory_order_relaxed);
    for (const auto &store : worker_stores) {
      lane_rows_stored += static_cast<std::uint64_t>(store.row_count);
    }
    for (const std::uint64_t dropped : worker_rows_dropped) {
      lane_rows_dropped += dropped;
    }
    // The search ends when the workers stop; the merge below is drain work.
    lane_search_end = autkit_clock::Clock::now();
    lane_timed_out = unique_target_reached_sec < 0.0 && !saturated &&
                     any_worker_timed_out.load(std::memory_order_relaxed);
    // Merge only the lightest classes across all stores. A worker drops a
    // class only beneath N lighter ones, which are then lighter globally too,
    // so every merged class holds every row any trial found at its weight and
    // the merge does not depend on how trials fell to workers.
    //
    // A worker's memory guard drops its heaviest classes and then refuses
    // their weights. Take the lightest weight any guard refused first: every
    // class below it is whole in every store, so only those classes merge and
    // the result does not depend on which store merges first. The guard's
    // drops are disclosed as the shared guard's are; the count adds each
    // worker's dropped and refused rows, so it flags that a guard acted rather
    // than counting distinct rows.
    int lane_reject_weight = 0;
    for (const auto &store : worker_stores) {
      guard_evicted_rows += store.guard_pruned_rows;
      const int refused = store.memory_guard_reject_weight;
      if (refused > 0) {
        lane_reject_weight = lane_reject_weight == 0 ? refused : std::min(lane_reject_weight, refused);
      }
    }
    if (lane_reject_weight > 0) {
      // The seeded rows at refused weights go too, as under the shared guard.
      evict_from(lane_reject_weight);
    }
    std::set<int> merged_weights;
    for (const auto &store : worker_stores) {
      for (int w : store.class_weights()) {
        if (lane_reject_weight == 0 || w < lane_reject_weight) {
          merged_weights.insert(w);
        }
      }
    }
    if (retained_class_limit > 0) {
      while (merged_weights.size() > static_cast<std::size_t>(retained_class_limit)) {
        merged_weights.erase(std::prev(merged_weights.end()));
      }
    }
    // Drop non-retained worker slabs upfront before allocating global buckets.
    for (auto &store : worker_stores) {
      for (auto it = store.classes.begin(); it != store.classes.end();) {
        if (merged_weights.count(it->first) == 0U) {
          it = store.classes.erase(it);
        } else {
          ++it;
        }
      }
    }
    // Merge-time insertion has no discovery chronology.
    search_timeline.mark_recall_ineligible();
    for (auto &store : worker_stores) {
      while (!store.classes.empty()) {
        auto it = store.classes.begin();
        const int w = it->first;
        const PackedRowSet &rows = it->second;
        if (!hit_accumulation_cap) {
          for (std::size_t idx = 0U; idx < rows.size() && !hit_accumulation_cap; ++idx) {
            insert_global_row(rows.row(idx), w, completed_trials);
          }
        }
        store.classes.erase(it);
      }
      store = low_weight::ClassRetainingRowDeduper{};
    }
    // A worker store whose lightest class alone filled its share stopped the
    // search, as the shared store's cap stop does.
    hit_accumulation_cap =
        hit_accumulation_cap || std::any_of(worker_full.begin(), worker_full.end(), [](std::uint8_t full) {
          return full != 0U;
        });
    search_timeline.evaluation(completed_trials);
  }

  // The next trial to replay. At the time cutoff no new trial is claimed, but
  // trials the workers already completed are still replayed in order.
  std::int64_t replay_position = 0;
  std::vector<std::size_t> incoming_scratch;
  std::vector<int> to_remove;
  std::vector<int> active_snapshot;
  std::vector<std::uint8_t> protected_mask(n + 1U, 0U);
  while (!worker_local_lane && replay_position < trial_budget && (fixed_duration || !active_weights.empty()) &&
         !hit_accumulation_cap &&
         (!low_weight_timed_out() || static_cast<std::uint64_t>(replay_position) < computed_end)) {
    if (fixed_duration && active_weights.empty()) {
      // A fixed-duration run keeps searching every weight a row can have,
      // below any weight the memory guard rejects.
      const std::size_t reactivate_end =
          guard_reject_weight > 0
              ? std::min<std::size_t>(max_search_weight + 1U, static_cast<std::size_t>(guard_reject_weight))
              : max_search_weight + 1U;
      for (std::size_t w = 1U; w < reactivate_end; ++w) {
        active_mask[w] = 1U;
        active_weights.insert(static_cast<int>(w));
      }
    }
    const int remaining_trials =
        static_cast<int>(std::min<std::int64_t>(std::numeric_limits<int>::max(), trial_budget - replay_position));
    int batch_trials = std::min(base_stab_trials, remaining_trials);
    if (adaptive_weight_trials && outer > 0) {
      if (prev_total_growth == 0U) {
        // A stability target is defined in complete `stab_trials` windows.
        // A no-growth batch therefore keeps the full window while stability
        // is enabled; the smaller adaptive probe applies only when stability
        // is disabled.
        const int adaptive_floor =
            stability_stop_enabled ? base_stab_trials : min_batch_trials;
        batch_trials = std::min(remaining_trials, adaptive_floor);
      } else {
        const std::size_t active_n = std::max<std::size_t>(1U, active_weights.size());
        const std::size_t hi_growth = active_n * static_cast<std::size_t>(2 + (n >= 64U ? 2 : 1));
        if (prev_total_growth >= hi_growth) {
          batch_trials = std::min(remaining_trials, max_batch_trials);
        }
      }
    }
    batch_trials = std::max(1, batch_trials);

    const int progress_left = static_cast<int>(std::max<std::int64_t>(
        0, static_cast<std::int64_t>(loop_hint) - trials_done / std::max(1, base_stab_trials)));
    const std::size_t cap = capped_pow2(progress_left / 10);
    if (pair_scan_active && rank_frontier_weight > 0) {
      std::uint64_t produced_rows = 0U;
      std::uint64_t watched_hits = 0U;
      for (std::size_t w = 1U; w <= static_cast<std::size_t>(rank_frontier_weight) && w < by_weight.size(); ++w) {
        const std::size_t held = by_weight[w].size();
        // A production of a supplied row then counts as a repeat, which errs towards keeping the pass.
        produced_rows += held - std::min(seeded_rows[w], held);
        watched_hits += occurrence_weight_counts[w];
      }
      if (low_weight::pair_scan_classes_out_of_reach(produced_rows, watched_hits)) {
        pair_scan_active = false;
        pair_scan_stopped_at = trials_done;
        pair_scan_stop_reason = "out-of-reach";
      }
    }
    // The most rows a batch can add to one class: a trial's reduced rows, and as many pair rows under the pair pass.
    const std::size_t max_inc = std::max<std::size_t>(
        1, std::min<std::size_t>((pair_scan_active ? 2U : 1U) * r * static_cast<std::size_t>(batch_trials), cap));

    // Confirmation batches run independent full-RREF trials so the stability
    // acceptance rests on uncorrelated information sets.
    const bool cc_confirmation_batch =
        cc_mode && cc_confirmation_active;
    const bool walk_steps = cc_mode && !cc_confirmation_batch;
    // The batch's scheduling state, read by the replay filter below.
    int batch_max_active_weight = 0;
    for (int w : active_weights) {
      batch_max_active_weight = std::max(batch_max_active_weight, w);
    }
    const int batch_rank_frontier_weight = rank_frontier_weight;
    // Every path weighs rows exactly up to this bound (the dispatch caps are at
    // least as wide), so occurrences up to it do not depend on the thread count.
    const int batch_occurrence_bound = std::max(batch_max_active_weight, batch_rank_frontier_weight);
    if (!tripled) {
      occurrence_exact_to = std::min(occurrence_exact_to, batch_occurrence_bound);
    }
    const std::uint64_t batch_begin = static_cast<std::uint64_t>(replay_position);
    const std::uint64_t batch_end = batch_begin + static_cast<std::uint64_t>(batch_trials);
    int completed_this_batch = 0;
    // The batch's produced rows, added to occurrence_weight_counts[0] once.
    std::uint64_t batch_produced_rows = 0U;
    const int occurrence_counted_to = tripled ? static_cast<int>(n) : batch_occurrence_bound;
    // Every row a trial produced is counted against the frontier; a retained
    // candidate passes the batch's class filter and the shared store.
    const auto replay_row = [&](const std::uint64_t *row, int w, std::uint64_t trial, bool count_frontier) {
      if (count_frontier && w > 0) {
        batch_produced_rows += 1U;
        if (w <= occurrence_counted_to) {
          occurrence_weight_counts[static_cast<std::size_t>(w)] += 1U;
        }
      }
      if (count_frontier && batch_rank_frontier_weight > 0 && w > batch_rank_frontier_weight) {
        rank_frontier_pruned_rows += 1U;
      }
          if (w > 0 && w <= batch_max_active_weight && active_mask[static_cast<std::size_t>(w)] != 0U &&
            row != nullptr) {
        insert_global_row(row, w, trial + 1U);
      }
    };
    const int batch_effective_pair_bound =
        effective_pair_bound(walk_steps, batch_rank_frontier_weight, batch_max_active_weight);
    if (worker_capacity == 1) {
      // One worker: trials run and are accepted in order on this thread.
      const int weight_cap = std::max(batch_max_active_weight, batch_rank_frontier_weight) + 1;
      maximum_effective_threads = std::max(maximum_effective_threads, 1);
      if (observed_effective_threads != nullptr) {
        *observed_effective_threads = std::max(*observed_effective_threads, 1);
      }
      for (std::uint64_t trial = batch_begin; trial < batch_end && !hit_accumulation_cap; ++trial) {
        if (low_weight_timed_out()) {
          break;
        }
        const RandomGePairCounts pairs = run_trial(
            worker_states[0], trial, walk_steps, weight_cap,
            [&](const std::uint64_t *row, int w) {
              // Past the cap the trial's remaining rows still count, as the parallel replay counts every weight of
              // the trial it caps in, but none is stored.
              current_hit_window = walk_hit_window(trial, walk_steps);
              current_hit_walk = cc_walks.empty() ? 0U : static_cast<std::size_t>(trial % cc_walks.size());
              replay_row(hit_accumulation_cap ? nullptr : row, w, trial, true);
            },
            false,
            [&](int w) {
              return w > 0 && w <= batch_max_active_weight &&
                     active_mask[static_cast<std::size_t>(w)] != 0U;
            },
            pair_pass_for(0, batch_effective_pair_bound));
        pair_scan_weighed_total += pairs.weighed;
        pair_scan_offered_total += pairs.offered;
        completed_this_batch += 1;
      }
    } else {
      // Walk state cannot be rewound, so walk units must never cover trials of
      // a confirmation batch (and confirmation batches must not run past
      // `batch_end` in case growth resumes the walk). Bound walk speculation by
      // a strict lower bound on the earliest trial where both stability and
      // rank-aware conditions can trigger confirmation:
      // - `stable_count` grows by <= 1 per completed batch of >= `base_stab_trials`
      //   trials;
      // - rank-aware exit needs quiet >= 2*L (`trials_done >= 3*L`), where
      //   `L = last_frontier_change_trial` is non-decreasing (omit any
      //   `accumulated_row_count` term, since eviction/prune shrinks it and
      //   would break 1-vs-N-thread parity).
      // Under the pair pass a unit computed ahead runs its pass under the frontier of its dispatch, so none is
      // computed ahead before there is one: every such unit would be computed again once the frontier appears.
      std::uint64_t max_end = static_cast<std::uint64_t>(trial_budget);
      if (cc_mode && stability_stop_enabled) {
        if (cc_confirmation_batch) {
          max_end = batch_end;
        } else {
          const std::uint64_t stable_floor =
              batch_begin +
              static_cast<std::uint64_t>(std::max(1, effective_stab_target - stable_count)) *
                  static_cast<std::uint64_t>(base_stab_trials);
          const bool span_now =
              rank_frontier_weight > 0 &&
              (guard_reject_weight == 0 || rank_frontier_weight < guard_reject_weight);
          const std::uint64_t L =
              span_now ? static_cast<std::uint64_t>(std::max<std::int64_t>(0, last_frontier_change_trial))
                       : batch_end;
          const std::uint64_t ra_floor =
              rank_aware_exit
                  ? (L <= std::numeric_limits<std::uint64_t>::max() / 3ULL
                         ? 3ULL * L
                         : std::numeric_limits<std::uint64_t>::max())
                  : 0ULL;
          max_end = std::min<std::uint64_t>(
              static_cast<std::uint64_t>(trial_budget),
              std::max(batch_end, std::max(stable_floor, ra_floor)));
        }
      }
      const bool speculate = !(pair_scan_active && batch_rank_frontier_weight <= 0);
      std::uint64_t lookahead = speculate ? unit_trials : 0U;
      // Once the frontier has moved (it falls as lighter rows are found, and a memory guard can clear it) a unit's
      // pair rows, and where its pass stopped, differ from what this batch's trials offer, so the trials it still
      // holds are computed again. Past the time cutoff nothing is computed: those trials are dropped, and the search
      // returns the retained rows of the trials it replayed, a prefix of the trial sequence as ever.
      if (pair_scan.enabled) {
        const int batch_pair_bound = batch_effective_pair_bound;
        if (batch_pair_bound != pair_bound_in_force) {
          pair_bound_in_force = batch_pair_bound;
          pair_bound_since = batch_begin;
        }
        // Units look ahead no further than the trials replayed since the bound last changed, so the trials a change
        // discards never outnumber those replayed before it, however often the frontier moves.
        lookahead = std::min<std::uint64_t>(lookahead, batch_begin - pair_bound_since);
        const bool stale = std::any_of(std::begin(units), std::end(units), [&](const DispatchUnit &unit) {
          return unit.end > batch_begin && unit.pair_bound != batch_pair_bound;
        });
        if (stale) {
          for (DispatchUnit &unit : units) {
            unit.begin = 0U;
            unit.end = 0U;
            unit.pair_bound = 0;
            unit.weight_cap = 0;
          }
          computed_end = batch_begin;
        }
      }
      ensure_computed(batch_begin, batch_end, walk_steps, lookahead, max_end);
      const auto unit_of = [&](std::uint64_t trial) -> DispatchUnit * {
        for (DispatchUnit &unit : units) {
          if (trial >= unit.begin && trial < unit.end) {
            return &unit;
          }
        }
        return nullptr;
      };
      if (heuristic_merge_reserve) {
        incoming_scratch.assign(by_weight.size(), 0U);
        for (std::uint64_t trial = batch_begin; trial < batch_end; ++trial) {
          const DispatchUnit *unit = unit_of(trial);
          if (unit == nullptr || unit->owner[static_cast<std::size_t>(trial - unit->begin)] < 0) {
            break;
          }
          const RandomGeTrialRecords &records =
              unit->records[static_cast<std::size_t>(unit->owner[static_cast<std::size_t>(trial - unit->begin)])];
          const RandomGeTrialRecords::Span &span =
              records.spans[unit->span[static_cast<std::size_t>(trial - unit->begin)]];
          for (std::size_t i = span.rows_begin; i < span.rows_end; ++i) {
            incoming_scratch[static_cast<std::size_t>(records.row_weights[i])] += 1U;
          }
        }
        for (std::size_t w = 1U; w < incoming_scratch.size(); ++w) {
          if (incoming_scratch[w] > 0U) {
            by_weight[w].reserve(by_weight[w].size() + incoming_scratch[w]);
          }
        }
      }
      for (std::uint64_t trial = batch_begin; trial < batch_end && !hit_accumulation_cap; ++trial) {
        const DispatchUnit *unit = unit_of(trial);
        if (unit == nullptr || unit->owner[static_cast<std::size_t>(trial - unit->begin)] < 0) {
          break;  // stop at the first unrun trial after the time cutoff to keep contiguous prefix order
        }
        const RandomGeTrialRecords &records =
            unit->records[static_cast<std::size_t>(unit->owner[static_cast<std::size_t>(trial - unit->begin)])];
        const RandomGeTrialRecords::Span &span =
            records.spans[unit->span[static_cast<std::size_t>(trial - unit->begin)]];
        current_hit_window = span.window;
        current_hit_walk = cc_walks.empty() ? 0U : static_cast<std::size_t>(trial % cc_walks.size());
        pair_scan_weighed_total += span.pairs_weighed;
        pair_scan_offered_total += span.pairs_offered;
        const auto note_weight = [&](int w, std::uint64_t count) {
          batch_produced_rows += count;
          if (w <= occurrence_counted_to) {
            occurrence_weight_counts[static_cast<std::size_t>(w)] += count;
          }
          if (batch_rank_frontier_weight > 0 && w > batch_rank_frontier_weight) {
            rank_frontier_pruned_rows += count;
          }
        };
        if (span.capped_weight_rows > 0U) {
          note_weight(unit->weight_cap, span.capped_weight_rows);
        }
        const int *const all_w = records.all_weights.data();
        for (std::size_t i = span.weights_begin; i < span.weights_end; ++i) {
          const int w = all_w[i];
          if (w > 0) {
            note_weight(w, 1U);
          }
        }
        for (std::size_t i = span.rows_begin; i < span.rows_end && !hit_accumulation_cap; ++i) {
          replay_row(records.rows.data() + i * words_n, records.row_weights[i], trial, false);
        }
        if (count_row_hits) {
          const std::size_t span_index = unit->span[static_cast<std::size_t>(trial - unit->begin)];
          const std::size_t repeats_begin = span_index == 0U ? 0U : records.repeat_ends[span_index - 1U];
          for (std::size_t k = repeats_begin; k < records.repeat_ends[span_index]; ++k) {
            const std::size_t w = static_cast<std::size_t>(records.repeats[k] >> 32U);
            const std::size_t row_index = static_cast<std::size_t>(records.repeats[k] & 0xffffffffULL);
            // A class pruned since the unit ran fails the batch filter, and its index is stale.
            if (static_cast<int>(w) <= batch_max_active_weight && active_mask[w] != 0U &&
                row_index < row_hits[w].counts.size()) {
              if (windowed_row_hits) {
                if (first_in_walk_window(span.window, current_hit_walk, w, row_index)) {
                  row_hits[w].add_window_hit(saturation_min_hits, row_index);
                }
              } else {
                row_hits[w].add_hits(saturation_min_hits, row_index, 1U);
              }
            }
          }
        }
        completed_this_batch += 1;
      }
    }
    occurrence_weight_counts[0] += batch_produced_rows;
    if (guard_evicted_since_sync) {
      // Evicted classes stay rejected; stop scheduling them.
      guard_evicted_since_sync = false;
      for (std::size_t w = static_cast<std::size_t>(guard_reject_weight);
           w < by_weight.size(); ++w) {
        active_mask[w] = 0U;
        seen_counts[w] = 0U;
        growth_ema[w] = 0.0;
        stall_rounds[w] = 0;
        active_weights.erase(static_cast<int>(w));
      }
    }

    replay_position = static_cast<std::int64_t>(batch_begin) + completed_this_batch;
    if (completed_this_batch == 0 && low_weight_timed_out()) {
      break;
    }
    if (hit_accumulation_cap) {
      trials_done += completed_this_batch;
      search_timeline.evaluation(
          static_cast<std::uint64_t>(trials_done));
      ++outer;
      break;
    }

    update_rank_frontier();

    if (outer == 0 && active_weights.size() > 1) {
      const RankSupportingWeightClasses initial_support =
          rank_supporting_weight_subset(by_weight, active_weights, n, r);
      if (initial_support.span_rank >= static_cast<int>(r)) {
        std::set<int> keep = initial_support.classes;
        const std::vector<int> protected_initial =
            lowest_nonempty_weight_classes(by_weight, active_weights, retained_class_limit);
        keep.insert(protected_initial.begin(), protected_initial.end());
        // An unseen class can still displace the current retention boundary.
        // Keep every lighter weight searchable, or all weights until N classes exist.
        if (retained_class_limit > 0 &&
            protected_initial.size() < static_cast<std::size_t>(retained_class_limit)) {
          keep.insert(active_weights.begin(), active_weights.end());
        } else {
          const int max_keep = std::max(
              protected_initial.empty() ? 0 : protected_initial.back(),
              initial_support.classes.empty() ? 0 : *initial_support.classes.rbegin());
          if (max_keep > 0) {
            keep.insert(active_weights.begin(), active_weights.lower_bound(max_keep));
          }
        }
        if (!keep.empty() && keep.size() < active_weights.size()) {
          for (int w : active_weights) {
            if (keep.find(w) == keep.end()) {
              const std::size_t idx = static_cast<std::size_t>(w);
              active_mask[idx] = 0U;
              growth_ema[idx] = 0.0;
              stall_rounds[idx] = 0;
            }
          }
          active_weights = keep;
          for (int w : active_weights) {
            active_mask[static_cast<std::size_t>(w)] = 1U;
          }
        }
      }
    }

    bool stable = true;
    std::size_t total_growth = 0U;
    to_remove.clear();
    active_snapshot.assign(active_weights.begin(), active_weights.end());
    for (int w : active_snapshot) {
      protected_mask[static_cast<std::size_t>(w)] = 0U;
    }
    if (!active_weights.empty()) {
      const std::vector<int> protected_classes =
          lowest_nonempty_weight_classes(by_weight, active_weights, retained_class_limit);
      for (int w : protected_classes) {
        protected_mask[static_cast<std::size_t>(w)] = 1U;
      }
      // Every emitted rank-supporting class (and weights up to the settled frontier) must stay protected
      // from mid-search pruning so partial non-invariant classes are never emitted.
      if (rank_frontier_weight > 0) {
        for (int w : active_snapshot) {
          if (w <= rank_frontier_weight) {
            protected_mask[static_cast<std::size_t>(w)] = 1U;
          }
        }
      } else {
        const RankSupportingWeightClasses protected_support =
            rank_supporting_weight_subset(by_weight, active_weights, n, r);
        for (int w : protected_support.classes) {
          protected_mask[static_cast<std::size_t>(w)] = 1U;
        }
      }
    }
    const std::size_t min_seen_for_drop =
        std::max<std::size_t>(32U, 2U * r);
    for (int w : active_snapshot) {
      const std::size_t idx = static_cast<std::size_t>(w);
      const std::size_t now = by_weight[idx].size();
      const std::size_t prev = seen_counts[idx];
      const std::size_t diff = (now >= prev) ? (now - prev) : 0U;
      total_growth += diff;
      if (adaptive_weight_trials) {
        growth_ema[idx] = 0.8 * growth_ema[idx] + 0.2 * static_cast<double>(diff);
        if (diff == 0U) {
          stall_rounds[idx] = stall_rounds[idx] == std::numeric_limits<int>::max() ? stall_rounds[idx]
                                                                                    : stall_rounds[idx] + 1;
        } else {
          stall_rounds[idx] = 0;
        }
      }
      if (diff > 0U) {
        seen_counts[idx] = now;
        if (diff > max_inc && active_weights.size() > 1) {
          const bool safe_drop =
              protected_mask[idx] == 0U &&
              (!adaptive_weight_trials ||
               (seen_counts[idx] >= min_seen_for_drop &&
                static_cast<std::size_t>(w) > (n / 8U) &&
                active_weights.size() > 2U));
          if (safe_drop) {
            to_remove.push_back(w);
          } else {
            stable = false;
          }
        } else {
          stable = false;
        }
      }
    }

    if (adaptive_weight_trials && outer >= 3 && active_weights.size() > 2U) {
      for (int w : active_snapshot) {
        if (std::find(to_remove.begin(), to_remove.end(), w) != to_remove.end()) {
          continue;
        }
        const std::size_t idx = static_cast<std::size_t>(w);
        if (protected_mask[idx] != 0U) {
          continue;
        }
        int stall_limit = 4;
        if (static_cast<std::size_t>(w) <= n / 4U) {
          stall_limit = 8;
        } else if (static_cast<std::size_t>(w) <= n / 2U) {
          stall_limit = 6;
        }
        if (stall_rounds[idx] >= stall_limit &&
            growth_ema[idx] < 0.25 &&
            seen_counts[idx] >= min_seen_for_drop &&
            static_cast<std::size_t>(w) > (n / 8U) &&
            active_weights.size() > (to_remove.size() + 2U)) {
          to_remove.push_back(w);
        }
      }
    }

    if (!to_remove.empty()) {
      std::sort(to_remove.begin(), to_remove.end());
      to_remove.erase(std::unique(to_remove.begin(), to_remove.end()), to_remove.end());
      while (active_weights.size() > 2U &&
             to_remove.size() > (active_weights.size() - 2U)) {
        to_remove.pop_back();
      }
    }
    // Pruning stops future collection only; discoveries remain final candidates.
    for (int w : to_remove) {
      const std::size_t idx = static_cast<std::size_t>(w);
      active_mask[idx] = 0U;
      growth_ema[idx] = 0.0;
      stall_rounds[idx] = 0;
      active_weights.erase(w);
    }

    trials_done += completed_this_batch;
    // The final budget fragment is not a stability window.  Only a completed
    // configured stab_trials window may advance any stability monitor or
    // authorize CC confirmation; a one-evaluation remainder at the
    // hard cap remains trial-budget evidence.
    const bool stability_batch_completed =
        completed_this_batch == batch_trials &&
        batch_trials >= base_stab_trials && completed_this_batch > 0 &&
        !low_weight_timed_out();
    search_timeline.evaluation(
        static_cast<std::uint64_t>(trials_done));
    ++outer;
    if (progress_reporter.enabled()) {
      const auto low = lowest_active_class();
      progress_reporter.update(trials_done, trials, low.first, low.second, stable_count,
                               effective_stab_target);
    }
    const bool retained_classes_span_rank =
        rank_frontier_weight > 0 &&
        (guard_reject_weight == 0 || rank_frontier_weight < guard_reject_weight);
    const bool rank_span_unchanged =
        retained_classes_span_rank &&
        rank_frontier_weight == batch_rank_frontier_weight &&
        total_growth == 0U;
    if (!rank_span_unchanged) {
      last_frontier_change_trial = trials_done;
    }
    const std::size_t quiet_trials =
        trials_done > last_frontier_change_trial
            ? static_cast<std::size_t>(trials_done - last_frontier_change_trial)
            : 0U;
    const std::size_t min_rank_aware_quiet_trials = std::max<std::size_t>(
        2U * static_cast<std::size_t>(std::max<std::int64_t>(0, last_frontier_change_trial)),
        4U * accumulated_row_count);
    const bool rank_span_stable_this_batch =
        !rank_aware_exit || rank_span_unchanged;
    const bool rank_aware_ready_to_stop =
        !rank_aware_exit || quiet_trials >= min_rank_aware_quiet_trials;
    if (stable && rank_span_stable_this_batch && stability_batch_completed) {
      stable_count = stable_count == std::numeric_limits<int>::max() ? stable_count : stable_count + 1;
      if (stability_stop_enabled && stable_count >= effective_stab_target &&
          rank_aware_ready_to_stop) {
        if (cc_mode && !cc_confirmation_batch) {
          // Walk-mode stability reached: verify with one batch of
          // independent full-RREF trials before accepting the stop.
          cc_confirmation_active = true;
        } else if (cc_confirmation_batch) {
          cc_stability_accepted = true;
          broke_on_stability = true;
          break;
        } else {
          broke_on_stability = true;
          break;
        }
      }
    } else if (!stable || !rank_span_stable_this_batch) {
      stable_count = 0;
      // Growth resets the monitor; the CC predecessor walk resumes its own
      // correlated phase.
      cc_confirmation_active = false;
      cc_stability_accepted = false;
    }
    // Batches can be shorter than stab_trials, so the check counts trials since the last one. A batch the deadline
    // cut short is not judged: which of its trials ran depends on the thread count, so the stop would too.
    if (saturation_target > 0.0 && completed_this_batch == batch_trials &&
        static_cast<std::uint64_t>(trials_done - missing_checked_trials) >= missing_check_trials) {
      missing_checked_trials = trials_done;
      // A watched class no longer scheduled gains no rows, so its count would look saturated;
      // reactivate any such class below the memory guard so saturation cannot deadlock.
      std::vector<int> frozen_weights;
      const low_weight::SaturationCheck check{
          std::min(by_weight.size(), occurrence_weight_counts.size()) - 1U, low_weight_class_count,
          std::max(0, rank_frontier_weight), low_weight::guard_window_weight(guard_reject_weight),
          static_cast<std::uint64_t>(trials_done), saturation_target};
      const auto estimate = low_weight::saturation_decision(check, [&](std::size_t w) {
        if (!by_weight[w].empty() && active_mask[w] == 0U) {
          frozen_weights.push_back(static_cast<int>(w));
        }
        return low_weight::ClassCounts{windowed_row_hits ? row_hits[w].windowed_total : occurrence_weight_counts[w],
                                       by_weight[w].size(), row_hits[w].below};
      });
      if (!frozen_weights.empty()) {
        for (int fw : frozen_weights) {
          if (guard_reject_weight == 0 || fw < guard_reject_weight) {
            const std::size_t idx = static_cast<std::size_t>(fw);
            active_mask[idx] = 1U;
            active_weights.insert(fw);
            seen_counts[idx] = by_weight[idx].size();
            growth_ema[idx] = 0.0;
            stall_rounds[idx] = 0;
          }
        }
        incomplete_estimate = -1.0;
        saturation_classes.clear();
      } else {
        saturated = report_saturation(estimate);
        if (saturated) {
          break;
        }
      }
    }

    prev_total_growth = total_growth;
  }

  for (DispatchUnit &unit : units) {
    unit = DispatchUnit{};  // speculative trials past the stop are discarded
  }
  // One deadline reading decides both the stop reason and the class drain
  // below, so the two always agree.
  const bool timed_out_at_stop =
      lane_search_end ? lane_timed_out : (!saturated && low_weight_timed_out());
  const std::size_t accumulated_rows_at_stop = accumulated_row_count;
  // A guard eviction removed retained classes mid-search, like a cap stop.
  const bool timeline_recall_eligible =
      !hit_accumulation_cap && guard_evicted_rows == 0U;
  search_timeline.finish(
      static_cast<std::uint64_t>(trials_done),
      timeline_recall_eligible,
      timeline_recall_eligible);
  const auto native_search_end = lane_search_end.value_or(autkit_clock::Clock::now());
  const double native_search_sec =
      std::chrono::duration<double>(
          native_search_end - native_search_start)
          .count();
  // native_drain_sec is only the in-memory class/rank materialization below
  // (and the worker-local lane's store merge). Any caller-side dump/store
  // serialization is transport I/O and excluded.
  const auto native_drain_start = lane_search_end.value_or(autkit_clock::Clock::now());

  WeightResult out;
  out.weight_counts.assign(n + 1U, 0U);
  out.occurrence_weight_counts = std::move(occurrence_weight_counts);
  out.occurrence_exact_to = occurrence_exact_to;
  if (timeline_enabled) {
    out.search_timelines.push_back(std::move(search_timeline));
  }
  out.native_search_sec = native_search_sec;
  out.accumulation_cap_rows = accumulation_cap;
  out.accumulation_max_vectors_rows =
      accumulation_max_vectors_rows;
  out.accumulation_memory_budget_rows =
      accumulation_memory_budget_rows;
  out.accumulation_memory_guard_rows =
      accumulation_memory_guard_rows;
  out.accumulated_rows_at_stop = accumulated_rows_at_stop;
  out.memory_guard_evicted_rows = guard_evicted_rows;
  out.memory_guard_reject_weight = guard_reject_weight;
  out.accumulation_cap_applicable = true;
  out.accumulation_cap_hit = hit_accumulation_cap;
  out.accumulation_cap_source =
      std::move(accumulation_cap_source);
  out.trials_requested = trials;
  out.trials_done = trials_done;
  out.requested_threads = requested_threads;
  // A run that never dispatched a trial still ran on the calling thread.
  out.effective_threads = std::max(1, maximum_effective_threads);
  out.low_weight_timeout_sec = timeout_sec_eff;
  out.stab_trials = configured_stab_trials;
  out.stab_target = effective_stab_target;
  out.unique_target_reached_sec = unique_target_reached_sec;
  out.unique_target_reached_trials = unique_target_reached_trials;
  out.incomplete_estimate = incomplete_estimate;
  out.saturation_classes = std::move(saturation_classes);
  out.windowed_hits = saturation_target > 0.0 && cc_mode && windowed_hits;
  // The reported coupon estimates come from the last check's classes, computed once here.
  const low_weight::CouponReport coupon =
      incomplete_estimate >= 0.0 ? low_weight::coupon_report(out.saturation_classes) : low_weight::CouponReport{};
  out.coupon_estimate = coupon.coupon;
  out.rows_below_min_hits = rows_below_min_hits;
  out.missing_estimate = coupon.missing;
  out.stability_stop_enabled = stability_stop_enabled;
  out.stable_batches = stable_count;
  out.batches_done = outer;
  out.active_weight_count = active_weights.size();
  if (unique_target_reached_sec >= 0.0) {
    out.stop_reason = "unique-target";
  } else if (saturated) {
    out.stop_reason = saturation_reason;
  } else if (timed_out_at_stop) {
    out.stop_reason = "timeout";
  } else if (active_weights.empty()) {
    out.stop_reason = "no-active-weights";
  } else if (broke_on_stability && stability_stop_enabled && stable_count >= effective_stab_target &&
             (!cc_mode || cc_stability_accepted)) {
    out.stop_reason = "stability-target";
  } else if (hit_accumulation_cap) {
    out.stop_reason = "vector-cap";
  } else if (trials_done >= trial_budget) {
    out.stop_reason = "trial-budget";
  } else {
    out.stop_reason = "unknown";
  }
  if (progress_reporter.enabled()) {
    const auto low = lowest_active_class();
    progress_reporter.finish(trials_done, trials, low.first, low.second, out.stop_reason);
  }
  out.method = "random-ge";
  out.ge_backend = ge_backend_used;
  out.retained_weight_classes.clear();
  out.rank_frontier_retention_applied = rank_frontier_weight > 0;
  out.rank_frontier_weight = rank_frontier_weight;
  out.rank_frontier_pruned_rows = rank_frontier_pruned_rows;
  if (cc_mode) {
    out.method += "-cc1";
  }
  out.ge_merge_at_end = worker_local_lane;
  out.ge_worker_rows_held = lane_rows_held;
  out.ge_worker_rows_stored = lane_rows_stored;
  out.ge_worker_rows_dropped = lane_rows_dropped;
  if (worker_local_lane) {
    out.method += "-merge-end";
  }
  const bool bitslice64_executed =
      std::any_of(
          worker_states.begin(), worker_states.end(),
          [](const RandomGeWorkerState &state) {
            return state.bitslice64_executed;
          });
  if (bitslice64_executed) {
    out.method += "-bitslice64";
  }
  if (adaptive_weight_trials) {
    out.method += "-adaptive";
  }
  if (tb > 1) {
    out.method += "-fasttb";
  }
  // CC walk steps never use the paired elimination; only full eliminations do
  if (std::any_of(worker_states.begin(), worker_states.end(),
                  [](const RandomGeWorkerState &state) { return state.paired_executed; })) {
    out.method += "-paired";
  }
  out.pair_scan_enabled = pair_scan.enabled;
  out.pair_scan_reason = pair_scan.reason;
  out.pair_scan_gain = pair_scan.gain;
  out.pair_scan_cost = pair_scan.cost;
  out.pair_scan_weighed = pair_scan_weighed_total;
  out.pair_scan_offered = pair_scan_offered_total;
  out.pair_scan_stopped_at = pair_scan_stopped_at;
  out.pair_scan_stop_reason = pair_scan_stop_reason;
  if (pair_scan_weighed_total > 0U) {
    out.method += "-pairscan";
  }
  if (heuristic_merge_reserve) {
    out.method += "-reserve";
  }
  std::set<int> stored_weights;
  for (std::size_t w = 1U; w < by_weight.size(); ++w) {
    if (!by_weight[w].empty() && active_mask[w] != 0U) {
      stored_weights.insert(static_cast<int>(w));
    }
  }

  std::size_t accepted_rows_before_filter = 0U;
  for (int w : stored_weights) {
    if (w <= 0 || static_cast<std::size_t>(w) >= by_weight.size()) {
      continue;
    }
    accepted_rows_before_filter += by_weight[static_cast<std::size_t>(w)].size();
  }

  // Every retained set includes the rank-supporting frontier. A positive class
  // limit adds the requested lowest classes; zero keeps just the frontier.
  // A live frontier has already proved that the retained prefix spans. Do
  // not let the timeout shortcut stop inside a large dependent class and
  // discard the heavier class carrying the remaining independent rows.
  const std::size_t no_gain_bound =
      timed_out_at_stop && rank_frontier_weight == 0
          ? (4U * n + 4096U)
          : 0U;
  const RankSupportingWeightClasses support =
      rank_supporting_weight_subset(
          by_weight, stored_weights, n, r, no_gain_bound);
  std::set<int> output_weights = support.classes;
  out.rank_support_span_rank = support.span_rank;
  out.lowest_class_span_rank = support.lowest_class_span_rank;
  out.rank_supporting_weight_classes.assign(
      support.classes.begin(), support.classes.end());
  if (retained_class_limit == 0) {
    out.stable_rank_support_applied = true;
  } else {
    int emitted_classes = 0;
    for (int w : stored_weights) {
      const auto idx = static_cast<std::size_t>(w);
      if (w <= 0 || idx >= by_weight.size() || by_weight[idx].empty()) {
        continue;
      }
      if (emitted_classes >= retained_class_limit) {
        break;
      }
      output_weights.insert(w);
      ++emitted_classes;
    }
  }

  // Refine the accumulation-cap terminal. `vector-cap` is emitted for every
  // cap owner and says nothing about the emitted result, so a reader cannot
  // tell a run that was cut short from one whose retained store outgrew the
  // cap only because it kept surplus rows the retention policy then discarded.
  // At the rank-frontier objective the emitted classes are complete for what
  // was asked whenever they still span the input rank -- the cap truncated the
  // discarded surplus, not the answer. Any positive class limit asks for class
  // closure, which a cap hit can always have cut into, so it does not
  // qualify. Neither value certifies minimality: a lighter class could still
  // have appeared later, and `completion_exact` remains the closure evidence.
  if (out.stop_reason == "vector-cap") {
    out.stop_detail =
        (retained_class_limit == 0 &&
         support.span_rank >= static_cast<int>(r))
            ? "rank-frontier-saturated"
            : "accumulation-cap-truncated";
  }

  std::vector<std::pair<int, PackedRowSet>> output_buckets;
  output_buckets.reserve(output_weights.size());
  std::size_t output_row_count = 0U;
  for (std::size_t idx = 0U; idx < by_weight.size(); ++idx) {
    const int weight = static_cast<int>(idx);
    if (output_weights.find(weight) != output_weights.end() &&
        !by_weight[idx].empty()) {
      output_row_count += by_weight[idx].size();
      output_buckets.emplace_back(weight, std::move(by_weight[idx]));
    } else {
      by_weight[idx].release();
    }
  }
  {
    decltype(by_weight) released_by_weight;
    by_weight.swap(released_by_weight);
  }

  // The retained rows leave packed: a consumer that needs byte rows (the B
  // augmentation) unpacks them once, and the binding blob copies the words.
  const std::size_t out_words = native_common::packed_word_count(n);
  const std::uint64_t out_tail_mask =
      n % 64U == 0U ? ~0ULL : (1ULL << (n % 64U)) - 1ULL;
  out.packed_rows.assign(output_row_count * out_words, 0ULL);
  out.packed_words = out_words;
  out.packed_ncols = n;
  out.packed_lazy = true;
  std::size_t written_rows = 0U;
  for (auto &[w, bucket] : output_buckets) {
    out.weight_counts[w] = bucket.size();
    for (std::uint32_t index : bucket.sorted_indices()) {
      std::uint64_t *dst = out.packed_rows.data() + written_rows * out_words;
      std::memcpy(dst, bucket.row(index), out_words * sizeof(std::uint64_t));
      dst[out_words - 1U] &= out_tail_mask;
      ++written_rows;
    }
    out.retained_weight_classes.push_back(w);
    if (max_vectors > 0 && static_cast<int>(written_rows) > max_vectors) {
      out.max_vectors_class_cap_bypassed = true;
    }
    bucket.release();
  }
  if (written_rows == 0U) {
    out.packed_rows.clear();
    out.packed_words = 0U;
    out.packed_ncols = 0U;
    out.packed_lazy = false;
  }
  {
    decltype(output_buckets) released_output_buckets;
    output_buckets.swap(released_output_buckets);
  }
  // An exact capacity stop can split the currently merged weight class; that
  // incompleteness is disclosed through accumulation_cap_hit. This flag records
  // only that the native class-retention pass ran.
  out.native_class_retention_applied = true;
  out.accepted_rows_before_class_filter = accepted_rows_before_filter;
  out.accepted_rows_after_class_filter = written_rows;
  if (accepted_rows_before_filter > written_rows) {
    out.discarded_non_retained_weight_rows = accepted_rows_before_filter - written_rows;
  }

  out.native_drain_sec =
      std::chrono::duration<double>(
          autkit_clock::Clock::now() - native_drain_start)
          .count();
  return out;
}

// The search over byte-dense rows: packs `basis` and, when they are read, the
// `seed_rows`, then runs the packed search.
static WeightResult randomized_low_weight_rows(const Matrix &basis,
                                               const Matrix &seed_rows,
                                               int trials,
                                               int stab_trials,
                                               int stab_target,
                                               double low_weight_timeout_sec,
                                               std::uint64_t seed,
                                               int max_vectors,
                                               int low_weight_class_count,
                                               int tb,
                                               int threads,
                                               bool cc_update_enabled,
                                               std::size_t post_search_vector_rows,
                                               int memory_budget_mb,
                                               long long memory_guard_rows,
                                               const RandomGeMemoryPreflight &memory_preflight,
                                               const FlatPermutationSchedule *perm_schedule,
                                               bool use_bitslice64,
                                               int bitslice_min_cols,
                                               bool adaptive_weight_trials,
                                               bool heuristic_merge_reserve,
                                               bool include_basis_rows,
                                               bool timeline_enabled,
                                               bool show_progress = false,
                                               int *observed_effective_threads = nullptr,
                                               bool rank_aware_exit = false,
                                               bool fixed_duration = false,
                                               bool merge_at_end = false,
                                               int unique_target = 0,
                                               int unique_target_weight = 0,
                                               double saturation_target = 0.0,
                                               int random_ge_paired = -1,
                                               int saturation_min_hits = low_weight::kSaturationMinRowHits,
                                               bool windowed_hits = true,
                                               int random_ge_pair_scan = -1) {
  const std::size_t n = !basis.empty()       ? basis.front().size()
                        : !seed_rows.empty() ? seed_rows.front().size()
                                             : 0U;
  const PackedMatrix basis_packed = pack_matrix_rows(basis, n);
  const PackedMatrix seed_rows_packed =
      include_basis_rows ? pack_matrix_rows(seed_rows, n) : PackedMatrix();
  return randomized_low_weight_rows_packed(
      basis_packed, seed_rows_packed, n, trials, stab_trials, stab_target,
      low_weight_timeout_sec, seed, max_vectors, low_weight_class_count, tb,
      threads, cc_update_enabled, post_search_vector_rows,
      memory_budget_mb, memory_guard_rows, memory_preflight, perm_schedule,
      use_bitslice64, bitslice_min_cols, adaptive_weight_trials,
      heuristic_merge_reserve, include_basis_rows, timeline_enabled,
      show_progress, observed_effective_threads, rank_aware_exit, fixed_duration,
      merge_at_end, unique_target, unique_target_weight, saturation_target,
      random_ge_paired, saturation_min_hits, windowed_hits, random_ge_pair_scan);
}
