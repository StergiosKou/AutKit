// Packed Hamming/block-support weights and rank-support frontier queries.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../algebra/packed_block_support.hpp"
#include "../algebra/packed_popcount.hpp"
#include "packed_matrix.hpp"

namespace low_weight {

// Weight of one packed row. packed_popcount.hpp dispatches the scalar, NEON,
// AVX2 and AVX-512 kernels so the CLI, the bindings, and the benchmarks share
// one decision; the sum is an integer, so every backend returns the same value
// for the same row.
static inline int popcount_words(const std::uint64_t *row, std::size_t words) {
  return packed_popcount::popcount_words(row, words);
}

// Dispatching wrapper for the fused step. The wide fallback is the shared
// owner in packed_popcount.hpp, so keeping it out of line still lets
// Clang optimize it independently of the short NEON branch.
static inline int xor_popcount_words(
    std::uint64_t *dst,
    const std::uint64_t *src,
    std::size_t words) {
#if defined(AUTKIT_SIMD_AVX2_BUILD)
  // AVX2 has no vector integer popcount.  On the one-word boundary the shared
  // XOR owner followed by the shared scalar-popcount owner is measurably faster
  // than the otherwise preferable fused loop; keep that narrow crossover
  // explicit without duplicating either operation.
  if (words == 1U) {
    xor_words(dst, src, words);
    return popcount_words(dst, words);
  }
#endif
  return packed_popcount::xor_popcount_words(dst, src, words);
}

// Early-exit count; contract in algebra/simd/scalar_popcount.hpp.
static inline int popcount_words_capped(const std::uint64_t *row, std::size_t words, int cap) {
  return packed_popcount::popcount_words_capped(row, words, cap);
}

static inline std::string raw_search_representation(int tb) {
  if (tb <= 1) {
    return "flat";
  }
  if (tb == 2) {
    return "block-support-tb2";
  }
  if (tb == 3) {
    return "tripled";
  }
  return "block-support-tb" + std::to_string(tb);
}

// Weight in the public tb layout: column i + block*nB describes one logical
// coordinate, so a coordinate contributes once when any of its tb bits is set.
// Invalid/non-block layouts use the Hamming metric. Kernels and the capped
// partial-sum contract live in algebra/packed_block_support.hpp.
static inline int block_support_weight_capped(const std::uint64_t *row,
                                              std::size_t ncols,
                                              int tb,
                                              int cap) {
  if (!packed_block_support::is_block_layout(ncols, tb)) {
    return popcount_words_capped(row, native_common::packed_word_count(ncols), cap);
  }
  return packed_block_support::support_weight_capped(
      row, nullptr, packed_block_support::Geometry(ncols, tb), cap);
}

static inline int block_support_weight(const std::uint64_t *row,
                                       std::size_t ncols,
                                       int tb) {
  return block_support_weight_capped(
      row, ncols, tb, std::numeric_limits<int>::max());
}

using HammingBlockSupportWeight = packed_block_support::HammingAndSupport;

// Compute both reporting metrics while extracting each block slice once.
static inline HammingBlockSupportWeight hamming_and_block_support_weight(
    const std::uint64_t *row,
    std::size_t ncols,
    int tb) {
  if (!packed_block_support::is_block_layout(ncols, tb)) {
    HammingBlockSupportWeight out;
    out.hamming = popcount_words(row, native_common::packed_word_count(ncols));
    out.block_support = out.hamming;
    return out;
  }
  return packed_block_support::hamming_and_support(row, ncols, tb);
}

static inline int metric_weight(const std::uint64_t *row,
                                std::size_t words,
                                std::size_t ncols,
                                int tb) {
  return (tb > 1 && ncols > 0U) ? block_support_weight(row, ncols, tb)
                                : popcount_words(row, words);
}

// Weight of a tripled [X|Z|X+Z] row: every non-identity Pauli sets exactly two of its qubit's three bits, so the weight
// is half the bit count. Callers must know the rows are tripled (checked once per input; row operations preserve it).
// Same capped contract as popcount_words_capped.
// Whether every row of a 3n-column matrix is tripled: its third block equals
// the XOR of the first two. Row operations preserve it.
inline bool rows_are_tripled(const Matrix &matrix) {
  if (matrix.cols % 3U != 0U) {
    return false;
  }
  const std::size_t block_cols = matrix.cols / 3U;
  for (std::size_t row = 0; row < matrix.rows; ++row) {
    const packed_block_support::Row packed{matrix.row(row)};
    for (std::size_t bit = 0; bit < block_cols; bit += 64U) {
      const std::size_t remaining = block_cols - bit;
      const std::uint64_t mask = remaining >= 64U ? ~0ULL : (1ULL << remaining) - 1ULL;
      if (((packed_block_support::slice(packed, matrix.words, bit) ^
            packed_block_support::slice(packed, matrix.words, block_cols + bit) ^
            packed_block_support::slice(packed, matrix.words, 2U * block_cols + bit)) &
           mask) != 0ULL) {
        return false;
      }
    }
  }
  return true;
}

// The bit-count cap of a tripled weight cap, saturating at INT_MAX.
static inline int tripled_bit_cap(int cap) {
  return cap > std::numeric_limits<int>::max() / 2 ? std::numeric_limits<int>::max() : 2 * cap;
}

static inline int tripled_weight_capped(const std::uint64_t *row, std::size_t words, int cap) {
  if (cap > 0 && words > 0U &&
      words <= static_cast<std::size_t>(cap - 1) / 32U) {
    return popcount_words(row, words) / 2;
  }
  return popcount_words_capped(row, words, tripled_bit_cap(cap)) / 2;
}

static inline int metric_weight(const std::uint64_t *row, std::size_t words, std::size_t ncols, int tb, bool tripled) {
  return tripled ? tripled_weight_capped(row, words, std::numeric_limits<int>::max())
                 : metric_weight(row, words, ncols, tb);
}

// Search-metric layout for repeated weight queries on rows of one width:
// the block geometry is derived once per layout.
struct MetricLayout {
  std::size_t words = 0;
  bool block = false;
  bool tripled = false;
  packed_block_support::Geometry geometry;

  MetricLayout(std::size_t row_words, std::size_t ncols, int tb, bool tripled_rows = false)
      : words(row_words),
        block(tb > 1 && ncols > 0U && packed_block_support::is_block_layout(ncols, tb)),
        tripled(tripled_rows && tb == 3),
        geometry(ncols, block ? tb : 1) {
    // tb > 1 on an invalid block layout falls back to Hamming over ncols.
    if (tb > 1 && ncols > 0U && !block) words = native_common::packed_word_count(ncols);
  }
};

static inline int metric_weight_capped(const std::uint64_t *a,
                                       const MetricLayout &layout,
                                       int cap) {
  if (layout.tripled) {
    return tripled_weight_capped(a, layout.words, cap);
  }
  if (!layout.block && cap > 0 && layout.words > 0U &&
      layout.words <= static_cast<std::size_t>(cap - 1) / 64U) {
    return packed_popcount::popcount_words(a, layout.words);
  }
  return layout.block
             ? packed_block_support::support_weight_capped(a, nullptr, layout.geometry, cap)
             : packed_popcount::popcount_words_capped(a, layout.words, cap);
}

// Capped search-metric weight of `a ^ b`, computed without writing it. The
// return value equals the capped search weight of the materialized row, so a
// collision check materializes the row only when it is below its cap.
static inline int metric_weight_xor_capped(const std::uint64_t *a,
                                           const std::uint64_t *b,
                                           const MetricLayout &layout,
                                           int cap) {
  if (layout.tripled) {
    return packed_popcount::xor_popcount_words_capped(a, b, layout.words, tripled_bit_cap(cap)) / 2;
  }
  return layout.block
             ? packed_block_support::support_weight_capped(a, b, layout.geometry, cap)
             : packed_popcount::xor_popcount_words_capped(a, b, layout.words, cap);
}

// Online GF(2) rank over packed rows fed one at a time. Pivots are keyed by
// their lowest set column and kept in a slab bounded by the target rank, so
// very wide low-rank inputs need no width-squared buffer. Reducing by
// a pivot clears its lead and touches no lower column, so the lead scan resumes
// at the current lead word. Rows keep bits above the logical width clear (the
// packed-row invariant).
class IncrementalPackedRank {
 public:
  IncrementalPackedRank() = default;
  IncrementalPackedRank(std::size_t words, int target_rank) {
    reset(words, target_rank);
  }

  // `target_rank <= 0` bounds the rank by the width only.
  void reset(std::size_t words, int target_rank) {
    if (words > std::numeric_limits<std::size_t>::max() / 64U) {
      throw std::length_error("GF(2) rank width overflow");
    }
    const std::size_t columns = words * 64U;
    words_ = words;
    capacity_ = target_rank > 0
                    ? std::min(static_cast<std::size_t>(target_rank), columns)
                    : columns;
    pivot_slots_.assign(columns, -1);
    pivot_slab_.clear();
    if (target_rank > 0 && words > 0U) {
      if (capacity_ > std::numeric_limits<std::size_t>::max() / words) {
        throw std::length_error("GF(2) rank pivot slab overflow");
      }
      pivot_slab_.reserve(capacity_ * words);
    }
    work_.assign(words, 0ULL);
    rank_ = 0U;
  }

  // True when `row` raised the rank; false when it is dependent or the
  // target rank is already reached.
  bool insert(const std::uint64_t *row) {
    if (rank_ >= capacity_) {
      return false;
    }
    // Locals: the row words are uint64_t and would otherwise alias the
    // size_t members on LP64, forcing a reload after every XOR.
    const std::size_t words = words_;
    std::uint64_t *work = work_.data();
    const std::uint64_t *slab = pivot_slab_.data();
    std::copy(row, row + words, work);
    std::size_t word = 0U;
    for (;;) {
      while (word < words && work[word] == 0ULL) {
        ++word;
      }
      if (word == words) {
        return false;
      }
      const std::size_t lead =
          (word << 6U) + static_cast<std::size_t>(__builtin_ctzll(work[word]));
      const int slot = pivot_slots_[lead];
      if (slot < 0) {
        pivot_slots_[lead] = static_cast<int>(rank_);
        pivot_slab_.insert(pivot_slab_.end(), work, work + words);
        ++rank_;
        return true;
      }
      xor_words(work, slab + static_cast<std::size_t>(slot) * words, words);
    }
  }

  int rank() const { return static_cast<int>(rank_); }
  std::size_t words() const { return words_; }

  // Copies pivot state from `other`, reusing existing vector capacity to avoid per-call allocations.
  void copy_from(const IncrementalPackedRank &other) {
    words_ = other.words_;
    capacity_ = other.capacity_;
    pivot_slots_.assign(other.pivot_slots_.begin(), other.pivot_slots_.end());
    pivot_slab_.assign(other.pivot_slab_.begin(), other.pivot_slab_.end());
    work_.resize(other.work_.size(), 0ULL);
    rank_ = other.rank_;
  }

  // Whether `row` lies in the span of the stored pivots (does not mutate state).
  bool contains(const std::uint64_t *row, std::vector<std::uint64_t> &scratch) const {
    const std::size_t words = words_;
    scratch.assign(row, row + words);
    std::uint64_t *work = scratch.data();
    const std::uint64_t *slab = pivot_slab_.data();
    std::size_t word = 0U;
    for (;;) {
      while (word < words && work[word] == 0ULL) {
        ++word;
      }
      if (word == words) {
        return true;
      }
      const std::size_t lead =
          (word << 6U) + static_cast<std::size_t>(__builtin_ctzll(work[word]));
      const int slot = pivot_slots_[lead];
      if (slot < 0) {
        return false;
      }
      xor_words(work, slab + static_cast<std::size_t>(slot) * words, words);
    }
  }

  // Calls `visit(row_words)` for each stored basis row in increasing pivot column.
  template <class Visit>
  void for_each_row_by_pivot(Visit &&visit) const {
    for (const int slot : pivot_slots_) {
      if (slot >= 0) {
        visit(pivot_slab_.data() + static_cast<std::size_t>(slot) * words_);
      }
    }
  }

 private:
  std::vector<int> pivot_slots_;
  std::vector<std::uint64_t> pivot_slab_;
  std::vector<std::uint64_t> work_;
  std::size_t words_ = 0U;
  std::size_t capacity_ = 0U;
  std::size_t rank_ = 0U;
};

// Rank scan over rows supplied by `for_each(sink)`, which calls
// `sink(row_words, weight)` per row and stops when the sink returns true.
// Returns {rank reached (at most target_rank), weight of the row that reached
// target_rank or -1}.
template <typename ForEach>
static inline std::pair<int, int> gf2_rank_scan(std::size_t words,
                                                int target_rank,
                                                ForEach &&for_each) {
  if (target_rank <= 0 || words == 0U) {
    return {0, -1};
  }
  IncrementalPackedRank tracker(words, target_rank);
  int reached_weight = -1;
  for_each([&](const std::uint64_t *row, int weight) -> bool {
    if (tracker.insert(row) && tracker.rank() >= target_rank) {
      reached_weight = weight;
      return true;
    }
    return false;
  });
  return {tracker.rank(), reached_weight};
}

}  // namespace low_weight
