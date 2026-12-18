// The one packed GF(2) reduced-row-echelon owner (namespace gf2_rref).
//
// Columns are visited in a caller-supplied order (the natural order, or a
// permutation for information-set sampling). For each column the first row at
// or below the current pivot row that has the bit becomes the pivot, is
// swapped into place, and is cleared from every other row, so the result is
// fully reduced. Out-of-range column indices are skipped.
//
// The elimination is Four-Russians (M4RI): up to kGroup consecutive pivots are
// found first (each candidate row reduced by the group's earlier pivots before
// its bit is tested, and earlier pivots cleared in each new pivot column), then
// a Gray-code table of all 2^g combinations of the group's pivot rows clears
// the group's columns from every other row with one XOR. The output -- rank,
// pivot order and every row, pivot or not -- is word-for-word the result of
// the one-pivot-at-a-time elimination.
//
// In natural column order every row from the group's first pivot row on is
// zero before the group's first pivot word, so the XORs start there.
//
// Pivots may be searched from a later start row: rows above it are never
// pivots but are still cleared of every pivot column. A stop predicate ends
// the elimination early (rows are then partially reduced and the return value
// is the pivot row reached). It is charged the words of row work done since
// its last call: before each group (the previous group's table XORs) and
// after each column without a pivot (that column's scan), so a long run of
// pivotless columns is polled like any other work.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "bit_scan.hpp"
#include "packed_words.hpp"

namespace gf2_rref {

// Contiguous row-major slab (`words` words per row).
struct SlabRows {
  std::uint64_t *data;
  std::size_t words;
  std::uint64_t *row(std::size_t i) const { return data + i * words; }
  void swap(std::size_t i, std::size_t j) const {
    packed_words::swap_words(row(i), row(j), words);
  }
};

// Column orders: natural 0..ncols-1, or a permutation of int column indices.
struct NaturalOrder {
  std::size_t count;
  static constexpr bool kNatural = true;
  std::size_t size() const { return count; }
  long long operator[](std::size_t k) const { return static_cast<long long>(k); }
};

template <class IntVector>
struct PermutedOrder {
  const IntVector &columns;
  static constexpr bool kNatural = false;
  std::size_t size() const { return columns.size(); }
  long long operator[](std::size_t k) const { return static_cast<long long>(columns[k]); }
};

// Pivots per Four-Russians group: 2^kGroup table rows.
inline constexpr int kGroup = 6;

// Group size for `nrows` rows: a 2^g table pays off once enough other rows
// share it; tiny matrices fall back to one pivot per group.
inline int group_size(std::size_t nrows) {
  if (nrows >= 192U) {
    return kGroup;
  }
  if (nrows >= 96U) {
    return 5;
  }
  if (nrows >= 32U) {
    return 4;
  }
  if (nrows >= 12U) {
    return 3;
  }
  return 1;
}

namespace detail {

// One Four-Russians table per nesting level, reused across calls on a thread:
// eliminate() and reduce_by_basis() can nest (a pivot callback may eliminate),
// so a single thread-local table would be overwritten, and a fresh table per
// call allocates on every elimination. A deque keeps outer levels' tables in
// place when a deeper level adds one.
class ScratchTable {
 public:
  explicit ScratchTable(std::size_t size) {
    State &state = tls();
    if (state.depth == state.tables.size()) {
      state.tables.emplace_back();
    }
    std::vector<std::uint64_t> &table = state.tables[state.depth];
    table.resize(size);  // may throw: the depth moves only once the table is ready
    table_ = &table;
    ++state.depth;
  }
  ~ScratchTable() { --tls().depth; }
  ScratchTable(const ScratchTable &) = delete;
  ScratchTable &operator=(const ScratchTable &) = delete;
  std::uint64_t *data() { return table_->data(); }

 private:
  struct State {
    std::deque<std::vector<std::uint64_t>> tables;
    std::size_t depth = 0;
  };
  static State &tls() {
    static thread_local State state;
    return state;
  }
  std::vector<std::uint64_t> *table_;
};

struct DefaultRrefWordOps {
  static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
    packed_words::xor_words(dst, src, words);
  }
  static inline void xor_words_into(std::uint64_t *dst, const std::uint64_t *a,
                                    const std::uint64_t *b, std::size_t words) {
    packed_words::xor_words_into(dst, a, b, words);
  }
  static inline void zero_words(std::uint64_t *dst, std::size_t words) {
    packed_words::zero_words(dst, words);
  }
  template <class Rows>
  static inline void swap_rows(const Rows &rows, std::size_t i, std::size_t j) {
    rows.swap(i, j);
  }
};

#if defined(AUTKIT_SIMD_HAS_AVX2)
struct Avx2RrefWordOps {
  AUTKIT_AVX2_TARGET static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
    packed_words::avx2::xor_words(dst, src, words);
  }
  AUTKIT_AVX2_TARGET static inline void xor_words_into(std::uint64_t *dst, const std::uint64_t *a,
                                                       const std::uint64_t *b, std::size_t words) {
    packed_words::avx2::xor_words_into(dst, a, b, words);
  }
  AUTKIT_AVX2_TARGET static inline void zero_words(std::uint64_t *dst, std::size_t words) {
    packed_words::avx2::zero_words(dst, words);
  }
  template <class Rows>
  AUTKIT_AVX2_TARGET static inline void swap_rows(const Rows &rows, std::size_t i, std::size_t j) {
    if constexpr (std::is_same_v<Rows, SlabRows>) {
      packed_words::avx2::swap_words(rows.row(i), rows.row(j), rows.words);
    } else {
      rows.swap(i, j);
    }
  }
};
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
struct Avx512RrefWordOps {
  AUTKIT_AVX512_BWVL_TARGET static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src,
                                                         std::size_t words) {
    packed_words::avx512::xor_words(dst, src, words);
  }
  AUTKIT_AVX512_BWVL_TARGET static inline void xor_words_into(std::uint64_t *dst, const std::uint64_t *a,
                                                              const std::uint64_t *b, std::size_t words) {
    packed_words::avx512::xor_words_into(dst, a, b, words);
  }
  AUTKIT_AVX512_BWVL_TARGET static inline void zero_words(std::uint64_t *dst, std::size_t words) {
    packed_words::avx512::zero_words(dst, words);
  }
  template <class Rows>
  AUTKIT_AVX512_BWVL_TARGET static inline void swap_rows(const Rows &rows, std::size_t i, std::size_t j) {
    if constexpr (std::is_same_v<Rows, SlabRows>) {
      packed_words::avx512::swap_words(rows.row(i), rows.row(j), rows.words);
    } else {
      rows.swap(i, j);
    }
  }
};
#endif

template <int G>
inline std::size_t extract_group_index(const std::uint64_t *row, const std::size_t *group_word,
                                       const unsigned int *group_shift) {
  std::size_t index = 0U;
  if constexpr (G >= 1) index |= static_cast<std::size_t>((row[group_word[0]] >> group_shift[0]) & 1ULL);
  if constexpr (G >= 2) index |= static_cast<std::size_t>((row[group_word[1]] >> group_shift[1]) & 1ULL) << 1U;
  if constexpr (G >= 3) index |= static_cast<std::size_t>((row[group_word[2]] >> group_shift[2]) & 1ULL) << 2U;
  if constexpr (G >= 4) index |= static_cast<std::size_t>((row[group_word[3]] >> group_shift[3]) & 1ULL) << 3U;
  if constexpr (G >= 5) index |= static_cast<std::size_t>((row[group_word[4]] >> group_shift[4]) & 1ULL) << 4U;
  if constexpr (G >= 6) index |= static_cast<std::size_t>((row[group_word[5]] >> group_shift[5]) & 1ULL) << 5U;
  return index;
}

template <int G, std::size_t Span, class Rows>
inline void apply_group_range_fixed(const Rows &rows, std::size_t row_begin, std::size_t row_end,
                                    const std::uint64_t *table, const std::size_t *group_word,
                                    const unsigned int *group_shift, std::size_t start) {
  for (std::size_t i = row_begin; i < row_end; ++i) {
    std::uint64_t *row_i = rows.row(i);
    const std::size_t index = extract_group_index<G>(row_i, group_word, group_shift);
    const std::uint64_t *t = table + index * Span;
    std::uint64_t *dst = row_i + start;
    for (std::size_t w = 0U; w < Span; ++w) {
      dst[w] ^= t[w];
    }
  }
}

#if defined(AUTKIT_SIMD_HAS_AVX2)
template <int G, std::size_t Span, class Rows>
AUTKIT_AVX2_TARGET inline void apply_group_range_fixed_avx2(
    const Rows &rows, std::size_t row_begin, std::size_t row_end,
    const std::uint64_t *table, const std::size_t *group_word,
    const unsigned int *group_shift, std::size_t start) {
  for (std::size_t i = row_begin; i < row_end; ++i) {
    std::uint64_t *row_i = rows.row(i);
    const std::size_t index = extract_group_index<G>(row_i, group_word, group_shift);
    const std::uint64_t *t = table + index * Span;
    std::uint64_t *dst = row_i + start;
    for (std::size_t w = 0U; w < Span; ++w) {
      dst[w] ^= t[w];
    }
  }
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
template <int G, std::size_t Span, class Rows>
AUTKIT_AVX512_BWVL_TARGET inline void apply_group_range_fixed_avx512(
    const Rows &rows, std::size_t row_begin, std::size_t row_end,
    const std::uint64_t *table, const std::size_t *group_word,
    const unsigned int *group_shift, std::size_t start) {
  for (std::size_t i = row_begin; i < row_end; ++i) {
    std::uint64_t *row_i = rows.row(i);
    const std::size_t index = extract_group_index<G>(row_i, group_word, group_shift);
    const std::uint64_t *t = table + index * Span;
    std::uint64_t *dst = row_i + start;
    for (std::size_t w = 0U; w < Span; ++w) {
      dst[w] ^= t[w];
    }
  }
}
#endif

template <int G, class Rows>
inline void apply_group_range(const Rows &rows, std::size_t row_begin, std::size_t row_end,
                              const std::uint64_t *table, const std::size_t *group_word,
                              const unsigned int *group_shift, std::size_t start, std::size_t span) {
  switch (span) {
    case 1U:
      apply_group_range_fixed<G, 1U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 2U:
      apply_group_range_fixed<G, 2U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 3U:
      apply_group_range_fixed<G, 3U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 4U:
      apply_group_range_fixed<G, 4U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 5U:
      apply_group_range_fixed<G, 5U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 6U:
      apply_group_range_fixed<G, 6U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 7U:
      apply_group_range_fixed<G, 7U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 8U:
      apply_group_range_fixed<G, 8U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    default:
      break;
  }
  for (std::size_t i = row_begin; i < row_end; ++i) {
    std::uint64_t *row_i = rows.row(i);
    const std::size_t index = extract_group_index<G>(row_i, group_word, group_shift);
    if (index != 0U) {
      packed_words::xor_words(row_i + start, table + index * span, span);
    }
  }
}

#if defined(AUTKIT_SIMD_HAS_AVX2)
template <int G, class Rows>
AUTKIT_AVX2_TARGET inline void apply_group_range_avx2(
    const Rows &rows, std::size_t row_begin, std::size_t row_end,
    const std::uint64_t *table, const std::size_t *group_word,
    const unsigned int *group_shift, std::size_t start, std::size_t span) {
  switch (span) {
    case 1U:
      apply_group_range_fixed_avx2<G, 1U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 2U:
      apply_group_range_fixed_avx2<G, 2U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 3U:
      apply_group_range_fixed_avx2<G, 3U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 4U:
      apply_group_range_fixed_avx2<G, 4U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 5U:
      apply_group_range_fixed_avx2<G, 5U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 6U:
      apply_group_range_fixed_avx2<G, 6U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 7U:
      apply_group_range_fixed_avx2<G, 7U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 8U:
      apply_group_range_fixed_avx2<G, 8U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    default:
      break;
  }
  for (std::size_t i = row_begin; i < row_end; ++i) {
    std::uint64_t *row_i = rows.row(i);
    const std::size_t index = extract_group_index<G>(row_i, group_word, group_shift);
    if (index != 0U) {
      packed_words::avx2::xor_words(row_i + start, table + index * span, span);
    }
  }
}

template <class Rows>
AUTKIT_AVX2_TARGET inline void dispatch_group_range_avx2(
    int g, const Rows &rows, std::size_t row_begin, std::size_t row_end,
    const std::uint64_t *table, const std::size_t *group_word,
    const unsigned int *group_shift, std::size_t start, std::size_t span) {
  if (row_begin >= row_end) {
    return;
  }
  switch (g) {
    case 1:
      apply_group_range_avx2<1>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 2:
      apply_group_range_avx2<2>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 3:
      apply_group_range_avx2<3>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 4:
      apply_group_range_avx2<4>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 5:
      apply_group_range_avx2<5>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    default:
      apply_group_range_avx2<6>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
  }
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
template <int G, class Rows>
AUTKIT_AVX512_BWVL_TARGET inline void apply_group_range_avx512(
    const Rows &rows, std::size_t row_begin, std::size_t row_end,
    const std::uint64_t *table, const std::size_t *group_word,
    const unsigned int *group_shift, std::size_t start, std::size_t span) {
  switch (span) {
    case 1U:
      apply_group_range_fixed_avx512<G, 1U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 2U:
      apply_group_range_fixed_avx512<G, 2U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 3U:
      apply_group_range_fixed_avx512<G, 3U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 4U:
      apply_group_range_fixed_avx512<G, 4U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 5U:
      apply_group_range_fixed_avx512<G, 5U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 6U:
      apply_group_range_fixed_avx512<G, 6U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 7U:
      apply_group_range_fixed_avx512<G, 7U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    case 8U:
      apply_group_range_fixed_avx512<G, 8U>(rows, row_begin, row_end, table, group_word, group_shift, start);
      return;
    default:
      break;
  }
  for (std::size_t i = row_begin; i < row_end; ++i) {
    std::uint64_t *row_i = rows.row(i);
    const std::size_t index = extract_group_index<G>(row_i, group_word, group_shift);
    if (index != 0U) {
      packed_words::avx512::xor_words(row_i + start, table + index * span, span);
    }
  }
}

template <class Rows>
AUTKIT_AVX512_BWVL_TARGET inline void dispatch_group_range_avx512(
    int g, const Rows &rows, std::size_t row_begin, std::size_t row_end,
    const std::uint64_t *table, const std::size_t *group_word,
    const unsigned int *group_shift, std::size_t start, std::size_t span) {
  if (row_begin >= row_end) {
    return;
  }
  switch (g) {
    case 1:
      apply_group_range_avx512<1>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 2:
      apply_group_range_avx512<2>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 3:
      apply_group_range_avx512<3>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 4:
      apply_group_range_avx512<4>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 5:
      apply_group_range_avx512<5>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    default:
      apply_group_range_avx512<6>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
  }
}
#endif

template <class Rows>
inline void dispatch_group_range(int g, const Rows &rows, std::size_t row_begin, std::size_t row_end,
                                 const std::uint64_t *table, const std::size_t *group_word,
                                 const unsigned int *group_shift, std::size_t start, std::size_t span) {
  if (row_begin >= row_end) {
    return;
  }
  switch (g) {
    case 1:
      apply_group_range<1>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 2:
      apply_group_range<2>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 3:
      apply_group_range<3>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 4:
      apply_group_range<4>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    case 5:
      apply_group_range<5>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
    default:
      apply_group_range<6>(rows, row_begin, row_end, table, group_word, group_shift, start, span);
      return;
  }
}

template <class WordOps, class DispatchFn, class Rows, class Order, class OnPivot, class Stop>
inline std::size_t eliminate_impl(const Rows &rows, std::size_t nrows, std::size_t words, std::size_t ncols,
                                  const Order &order, std::size_t start_row, OnPivot &on_pivot, Stop &stop,
                                  int max_group, std::uint64_t *table_data, DispatchFn dispatch_fn) {
  std::size_t r = start_row;
  std::size_t k = 0U;
  std::size_t work = 0U;
  while (k < order.size() && r < nrows && !stop(work)) {
    work = 0U;
    std::size_t group_word[kGroup];
    std::uint64_t group_mask[kGroup];
    unsigned int group_shift[kGroup];
    long long group_column[kGroup];
    int g = 0;
    for (; k < order.size() && g < max_group && r + static_cast<std::size_t>(g) < nrows; ++k) {
      const long long column = order[k];
      if (column < 0 || static_cast<std::size_t>(column) >= ncols) {
        continue;
      }
      const std::size_t c = static_cast<std::size_t>(column);
      const std::size_t word = c >> 6U;
      const unsigned int shift = static_cast<unsigned int>(c & 63U);
      const std::uint64_t mask = 1ULL << shift;
      const std::size_t slot = r + static_cast<std::size_t>(g);
      const std::size_t start_j = Order::kNatural ? (g == 0 ? word : group_word[0]) : 0U;
      const std::size_t span_j = words - start_j;
      std::uint64_t earlier_word[kGroup];
      for (int j = 0; j < g; ++j) {
        earlier_word[j] = rows.row(r + static_cast<std::size_t>(j))[word];
      }
      std::size_t pivot = slot;
      for (; pivot < nrows; ++pivot) {
        std::uint64_t *candidate = rows.row(pivot);
        ++work;
        std::uint64_t w = candidate[word];
        for (int j = 0; j < g; ++j) {
          w ^= ((candidate[group_word[j]] & group_mask[j]) != 0ULL) ? earlier_word[j] : 0ULL;
        }
        if ((w & mask) != 0ULL) {
          for (int j = 0; j < g; ++j) {
            if ((candidate[group_word[j]] & group_mask[j]) != 0ULL) {
              WordOps::xor_words(
                  candidate + start_j,
                  rows.row(r + static_cast<std::size_t>(j)) + start_j,
                  span_j);
              work += span_j;
            }
          }
          break;
        }
      }
      if (pivot == nrows) {
        if (stop(work)) {
          return r;
        }
        work = 0U;
        continue;
      }
      if (pivot != slot) {
        WordOps::swap_rows(rows, pivot, slot);
      }
      for (int j = 0; j < g; ++j) {
        std::uint64_t *earlier = rows.row(r + static_cast<std::size_t>(j));
        if ((earlier[word] & mask) != 0ULL) {
          WordOps::xor_words(earlier + start_j, rows.row(slot) + start_j, span_j);
        }
      }
      group_word[g] = word;
      group_mask[g] = mask;
      group_shift[g] = shift;
      group_column[g] = column;
      ++g;
    }
    if (g == 0) {
      break;
    }
    const std::size_t start = Order::kNatural ? group_word[0] : 0U;
    const std::size_t span = words - start;
    WordOps::zero_words(table_data, span);
    for (std::size_t i = 1; i < (std::size_t{1} << g); ++i) {
      const unsigned int bit = bit_scan::ctz64(static_cast<std::uint64_t>(i));
      const std::size_t previous = i ^ (std::size_t{1} << bit);
      WordOps::xor_words_into(table_data + i * span, table_data + previous * span,
                              rows.row(r + bit) + start, span);
    }
    dispatch_fn(g, rows, 0U, r, table_data, group_word, group_shift, start, span);
    dispatch_fn(g, rows, r + static_cast<std::size_t>(g), nrows, table_data,
                group_word, group_shift, start, span);
    work += (nrows + (std::size_t{1} << g)) * span;
    for (int j = 0; j < g; ++j) {
      on_pivot(group_column[j]);
    }
    r += static_cast<std::size_t>(g);
  }
  return r;
}

template <class WordOps, class DispatchFn>
inline void reduce_by_basis_impl(std::uint64_t *rows, std::size_t nrows, const std::uint64_t *basis,
                                 const std::int64_t *pivots, std::size_t rank, std::size_t words,
                                 std::size_t max_group, std::uint64_t *table_data, DispatchFn dispatch_fn) {
  const SlabRows slab{rows, words};
  for (std::size_t first = 0; first < rank; first += max_group) {
    const int g = static_cast<int>(std::min<std::size_t>(max_group, rank - first));
    std::size_t group_word[kGroup];
    unsigned int group_shift[kGroup];
    for (int j = 0; j < g; ++j) {
      const auto column = static_cast<std::size_t>(pivots[first + static_cast<std::size_t>(j)]);
      group_word[j] = column >> 6U;
      group_shift[j] = static_cast<unsigned int>(column & 63U);
    }
    std::size_t start = 0U;
    while (start < words) {
      std::uint64_t any = 0ULL;
      for (int j = 0; j < g; ++j) {
        any |= basis[(first + static_cast<std::size_t>(j)) * words + start];
      }
      if (any != 0ULL) {
        break;
      }
      ++start;
    }
    const std::size_t span = words - start;
    if (span == 0U) {
      continue;
    }
    WordOps::zero_words(table_data, span);
    for (std::size_t i = 1; i < (std::size_t{1} << g); ++i) {
      const unsigned int bit = bit_scan::ctz64(static_cast<std::uint64_t>(i));
      WordOps::xor_words_into(table_data + i * span,
                              table_data + (i ^ (std::size_t{1} << bit)) * span,
                              basis + (first + bit) * words + start, span);
    }
    dispatch_fn(g, slab, 0U, nrows, table_data, group_word, group_shift, start, span);
  }
}

#if defined(AUTKIT_SIMD_HAS_AVX2)
template <class Rows, class Order, class OnPivot, class Stop>
AUTKIT_AVX2_TARGET inline std::size_t eliminate_avx2(
    const Rows &rows, std::size_t nrows, std::size_t words, std::size_t ncols,
    const Order &order, std::size_t start_row, OnPivot &on_pivot, Stop &stop,
    int max_group, std::uint64_t *table_data) {
  return eliminate_impl<Avx2RrefWordOps>(
      rows, nrows, words, ncols, order, start_row, on_pivot, stop, max_group,
      table_data, &dispatch_group_range_avx2<Rows>);
}

AUTKIT_AVX2_TARGET inline void reduce_by_basis_avx2(
    std::uint64_t *rows, std::size_t nrows, const std::uint64_t *basis,
    const std::int64_t *pivots, std::size_t rank, std::size_t words,
    std::size_t max_group, std::uint64_t *table_data) {
  reduce_by_basis_impl<Avx2RrefWordOps>(
      rows, nrows, basis, pivots, rank, words, max_group, table_data,
      &dispatch_group_range_avx2<SlabRows>);
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
template <class Rows, class Order, class OnPivot, class Stop>
AUTKIT_AVX512_BWVL_TARGET inline std::size_t eliminate_avx512(
    const Rows &rows, std::size_t nrows, std::size_t words, std::size_t ncols,
    const Order &order, std::size_t start_row, OnPivot &on_pivot, Stop &stop,
    int max_group, std::uint64_t *table_data) {
  return eliminate_impl<Avx512RrefWordOps>(
      rows, nrows, words, ncols, order, start_row, on_pivot, stop, max_group,
      table_data, &dispatch_group_range_avx512<Rows>);
}

AUTKIT_AVX512_BWVL_TARGET inline void reduce_by_basis_avx512(
    std::uint64_t *rows, std::size_t nrows, const std::uint64_t *basis,
    const std::int64_t *pivots, std::size_t rank, std::size_t words,
    std::size_t max_group, std::uint64_t *table_data) {
  reduce_by_basis_impl<Avx512RrefWordOps>(
      rows, nrows, basis, pivots, rank, words, max_group, table_data,
      &dispatch_group_range_avx512<SlabRows>);
}
#endif

}  // namespace detail

// The stop predicate of an elimination that always runs to the end.
struct NeverStop {
  bool operator()(std::size_t /*work*/) const { return false; }
};

// A stop predicate for long eliminations: `expired()` (a clock or callback
// check) runs once per `interval` words of charged row work, so its cost
// stays negligible on small matrices.
template <class Expired>
class PolledStop {
 public:
  static constexpr std::size_t kDefaultInterval = std::size_t{1} << 22U;

  explicit PolledStop(Expired expired, std::size_t interval = kDefaultInterval)
      : interval_(interval), expired_(std::move(expired)) {}

  bool operator()(std::size_t work) {
    since_poll_ += work;
    if (since_poll_ < interval_) {
      return false;
    }
    since_poll_ = 0U;
    return expired_();
  }

 private:
  std::size_t interval_;
  std::size_t since_poll_ = 0U;
  Expired expired_;
};

// Reduce `nrows` rows of `words` words over columns [0, ncols) in `order`,
// searching pivots from `start_row` down. `on_pivot(column)` is called for
// each pivot in pivot-row order; `stop(work)` is polled as described above.
// Returns the next pivot row (the rank when `start_row` is 0).
template <class Rows, class Order, class OnPivot, class Stop>
inline std::size_t eliminate(const Rows &rows, std::size_t nrows, std::size_t words, std::size_t ncols,
                             const Order &order, std::size_t start_row, OnPivot &&on_pivot, Stop &&stop) {
  const int max_group = group_size(nrows);
  detail::ScratchTable table((std::size_t{1} << max_group) * words);
#if !defined(AUTKIT_SIMD_NEON) && !defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
#if defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
  if (words >= 4U && nrows >= 2U && autkit_simd::cpu_has_avx512_bwvl()) {
    return detail::eliminate_avx512(rows, nrows, words, ncols, order, start_row,
                                    on_pivot, stop, max_group, table.data());
  }
#endif
#if defined(AUTKIT_SIMD_AVX2_RUNTIME)
  if (words >= 2U && nrows >= 2U && autkit_simd::cpu_has_avx2()) {
    return detail::eliminate_avx2(rows, nrows, words, ncols, order, start_row,
                                  on_pivot, stop, max_group, table.data());
  }
#endif
#endif
  return detail::eliminate_impl<detail::DefaultRrefWordOps>(
      rows, nrows, words, ncols, order, start_row, on_pivot, stop, max_group,
      table.data(), &detail::dispatch_group_range<Rows>);
}

template <class Rows, class Order, class OnPivot>
inline std::size_t eliminate(const Rows &rows, std::size_t nrows, std::size_t words,
                             std::size_t ncols, const Order &order, OnPivot &&on_pivot) {
  return eliminate(rows, nrows, words, ncols, order, 0U, std::forward<OnPivot>(on_pivot), NeverStop{});
}

template <class Rows, class Order>
inline std::size_t eliminate(const Rows &rows, std::size_t nrows, std::size_t words,
                             std::size_t ncols, const Order &order) {
  return eliminate(rows, nrows, words, ncols, order, 0U, [](long long) {}, NeverStop{});
}

// Reduces `nrows` packed rows by a fully reduced `basis` (`rank` rows; basis
// row b holds the pivot of column pivots[b] and is zero in every other pivot
// column). The basis rows go up to kGroup at a time through a Gray-code table of
// their combinations, so one XOR clears a row of a whole group's pivot
// columns. A row ends at zero exactly when it lies in the basis's row space.
inline void reduce_by_basis(std::uint64_t *rows, std::size_t nrows, const std::uint64_t *basis,
                            const std::int64_t *pivots, std::size_t rank, std::size_t words) {
  if (nrows == 0U || rank == 0U || words == 0U) {
    return;
  }
  const auto max_group = static_cast<std::size_t>(group_size(nrows));
  detail::ScratchTable table((std::size_t{1} << max_group) * words);
#if !defined(AUTKIT_SIMD_NEON) && !defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
#if defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
  if (words >= 4U && autkit_simd::cpu_has_avx512_bwvl()) {
    detail::reduce_by_basis_avx512(rows, nrows, basis, pivots, rank, words, max_group, table.data());
    return;
  }
#endif
#if defined(AUTKIT_SIMD_AVX2_RUNTIME)
  if (words >= 2U && autkit_simd::cpu_has_avx2()) {
    detail::reduce_by_basis_avx2(rows, nrows, basis, pivots, rank, words, max_group, table.data());
    return;
  }
#endif
#endif
  detail::reduce_by_basis_impl<detail::DefaultRrefWordOps>(
      rows, nrows, basis, pivots, rank, words, max_group, table.data(),
      &detail::dispatch_group_range<SlabRows>);
}

// Marks each of `nrows` packed rows that lies in the row space of the fully
// reduced `basis` (see reduce_by_basis).
inline void rowspace_membership(const std::uint64_t *rows, std::size_t nrows, const std::uint64_t *basis,
                                const std::int64_t *pivots, std::size_t rank, std::size_t words,
                                std::uint8_t *member) {
  std::vector<std::uint64_t> work(rows, rows + nrows * words);
  reduce_by_basis(work.data(), nrows, basis, pivots, rank, words);
  for (std::size_t i = 0; i < nrows; ++i) {
    const std::uint64_t *row = work.data() + i * words;
    member[i] = std::all_of(row, row + words, [](std::uint64_t w) { return w == 0ULL; }) ? 1U : 0U;
  }
}

// Marks each of `count` column permutations (`perms` holds `degree` images
// per permutation: column c moves to column perm[c]) that maps every one of
// the `nrows` packed rows into the row space of the fully reduced `basis`.
// A basis row is zero in every other pivot column, so an image reduces to
// zero exactly when XORing the basis rows of its own pivot columns clears
// it: one XOR per pivot column the image meets. Every image entry must be
// below `degree`, and `degree` at most 64 * `words`.
inline void permutations_preserve_rowspace(const std::uint64_t *rows, std::size_t nrows, const std::uint64_t *basis,
                                           const std::int64_t *pivots, std::size_t rank, std::size_t words,
                                           const std::int64_t *perms, std::size_t count, std::size_t degree,
                                           std::uint8_t *member) {
  std::vector<std::int64_t> basis_row(64U * words, -1);
  for (std::size_t b = 0; b < rank; ++b) {
    basis_row[static_cast<std::size_t>(pivots[b])] = static_cast<std::int64_t>(b);
  }
  std::vector<std::uint64_t> image(words);
  std::vector<std::size_t> columns;
  for (std::size_t g = 0; g < count; ++g) {
    const std::int64_t *perm = perms + g * degree;
    bool preserved = true;
    for (std::size_t i = 0; i < nrows && preserved; ++i) {
      const std::uint64_t *row = rows + i * words;
      std::fill(image.begin(), image.end(), 0ULL);
      columns.clear();
      for (std::size_t w = 0; w < words; ++w) {
        for (std::uint64_t bits = row[w]; bits != 0ULL; bits &= bits - 1U) {
          const auto target = static_cast<std::size_t>(perm[64U * w + bit_scan::ctz64(bits)]);
          image[target >> 6U] |= 1ULL << (target & 63U);
          columns.push_back(target);
        }
      }
      for (const std::size_t column : columns) {
        const std::int64_t b = basis_row[column];
        if (b >= 0) {
          packed_words::xor_words(image.data(), basis + static_cast<std::size_t>(b) * words, words);
        }
      }
      preserved = std::all_of(image.begin(), image.end(), [](std::uint64_t w) { return w == 0ULL; });
    }
    member[g] = preserved ? 1U : 0U;
  }
}

// Labels each of the `n = cols / tb` positions (column c is position c % n)
// with the smallest position of its component, two positions sharing a
// component when one row meets both: union-find over the set bits.
inline void component_labels(const std::uint64_t *rows, std::size_t count, std::size_t words, std::size_t cols,
                             std::size_t tb, std::int32_t *labels) {
  const std::size_t n = cols / tb;
  std::vector<std::int32_t> parent(n);
  for (std::size_t p = 0; p < n; ++p) {
    parent[p] = static_cast<std::int32_t>(p);
  }
  auto find = [&parent](std::int32_t p) {
    while (parent[static_cast<std::size_t>(p)] != p) {
      parent[static_cast<std::size_t>(p)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(p)])];
      p = parent[static_cast<std::size_t>(p)];
    }
    return p;
  };
  for (std::size_t r = 0; r < count; ++r) {
    const std::uint64_t *row = rows + r * words;
    std::int32_t first = -1;
    for (std::size_t w = 0; w < words; ++w) {
      for (std::uint64_t bits = row[w]; bits != 0ULL; bits &= bits - 1ULL) {
        const std::size_t column = 64U * w + bit_scan::ctz64(bits);
        // The binding validates the packed width: n == 0 implies words == 0.
        // NOLINTNEXTLINE(clang-analyzer-core.DivideZero)
        const std::int32_t root = find(static_cast<std::int32_t>(column % n));
        if (first < 0) {
          first = root;
        } else if (root != first) {
          // The smaller root survives, so every root is its component's minimum.
          const std::int32_t low = std::min(root, first);
          parent[static_cast<std::size_t>(std::max(root, first))] = low;
          first = low;
        }
      }
    }
  }
  for (std::size_t p = 0; p < n; ++p) {
    labels[p] = find(static_cast<std::int32_t>(p));
  }
}

// Pivot (first set bit) of each of `count` nonzero packed rows.
inline std::vector<std::int64_t> row_pivots(const std::uint64_t *rows, std::size_t count, std::size_t words) {
  std::vector<std::int64_t> pivots(count);
  for (std::size_t b = 0; b < count; ++b) {
    const std::uint64_t *row = rows + b * words;
    std::size_t w = 0;
    while (w < words && row[w] == 0ULL) {
      ++w;
    }
    if (w >= words) {
      throw std::invalid_argument("basis row in extend_basis must be nonzero");
    }
    pivots[b] = static_cast<std::int64_t>(64U * w + bit_scan::ctz64(row[w]));
  }
  return pivots;
}

// Extends the fully reduced natural-order basis held in the first `reduced`
// of `nrows` rows (the output of a previous call) by the rows after it. The
// new rows are reduced by the basis and only their remainders are
// eliminated; the new pivot columns are then cleared from the old basis rows
// and the two blocks merged in pivot order. Returns the rank; the first rank
// rows are then the fully reduced natural-order basis.
inline std::size_t extend_basis(std::uint64_t *rows, std::size_t nrows, std::size_t reduced, std::size_t words) {
  const std::vector<std::int64_t> pivots = row_pivots(rows, reduced, words);
  reduce_by_basis(rows + reduced * words, nrows - reduced, rows, pivots.data(), reduced, words);
  std::size_t kept = reduced;
  for (std::size_t i = reduced; i < nrows; ++i) {
    const std::uint64_t *row = rows + i * words;
    if (std::any_of(row, row + words, [](std::uint64_t w) { return w != 0ULL; })) {
      if (i != kept) {
        std::copy(row, row + words, rows + kept * words);
      }
      ++kept;
    }
  }
  std::uint64_t *fresh = rows + reduced * words;
  const std::size_t added = eliminate(SlabRows{fresh, words}, kept - reduced, words, 64U * words, NaturalOrder{64U * words});
  if (added == 0U) {
    return reduced;
  }
  const std::vector<std::int64_t> new_pivots = row_pivots(fresh, added, words);
  reduce_by_basis(rows, reduced, fresh, new_pivots.data(), added, words);
  std::vector<std::uint64_t> merged((reduced + added) * words);
  std::size_t a = 0;
  std::size_t b = 0;
  for (std::size_t out = 0; out < reduced + added; ++out) {
    const bool take_old = b == added || (a < reduced && pivots[a] < new_pivots[b]);
    const std::uint64_t *source = take_old ? rows + (a++) * words : fresh + (b++) * words;
    std::copy(source, source + words, merged.data() + out * words);
  }
  std::copy(merged.begin(), merged.end(), rows);
  return reduced + added;
}

}  // namespace gf2_rref
