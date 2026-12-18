// Block-support (tb > 1) weights: scalar reference owner.
//
// Layout: a row of ncols = tb * nB columns holds tb blocks of nB columns, and
// coordinate j owns bits j + block * nB. A coordinate counts once when any of
// its tb bits is set. Blocks need not start on a 64-bit boundary: block b,
// support word w is the 64-bit funnel slice starting at bit b * nB + 64 * w,
// and the final support word is masked to nB % 64 bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include "scalar_popcount.hpp"

namespace packed_block_support {

// Row sources. `XorRows` reads `a ^ b` without materializing it.
struct Row {
  const std::uint64_t *a;
  std::uint64_t operator()(std::size_t i) const { return a[i]; }
};
struct XorRows {
  const std::uint64_t *a;
  const std::uint64_t *b;
  std::uint64_t operator()(std::size_t i) const { return a[i] ^ b[i]; }
};

// Per-layout constants, computed once per search.
struct Geometry {
  static constexpr int kMaxVectorBlocks = 4;

  std::size_t nB = 0;
  std::size_t total_words = 0;
  std::size_t support_words = 0;
  std::uint64_t tail_mask = ~0ULL;
  int tb = 1;
  // Vector kernels: block b starts at word first[b] with bit offset shift[b];
  // two-word groups starting below vector_end read only inside the row and
  // never touch the masked final word.
  std::size_t first[kMaxVectorBlocks] = {};
  unsigned shift[kMaxVectorBlocks] = {};
  std::size_t vector_end = 0;

  Geometry(std::size_t ncols, int blocks) : tb(blocks) {
    nB = ncols / static_cast<std::size_t>(blocks);
    total_words = (ncols + 63U) >> 6U;
    support_words = (nB + 63U) >> 6U;
    tail_mask = nB % 64U == 0U ? ~0ULL : (1ULL << (nB % 64U)) - 1ULL;
    if (tb > kMaxVectorBlocks) return;
    vector_end = support_words - (tail_mask == ~0ULL ? 0U : 1U);
    for (int block = 0; block < tb; ++block) {
      const std::size_t start = static_cast<std::size_t>(block) * nB;
      first[block] = start >> 6U;
      shift[block] = static_cast<unsigned>(start & 63U);
      // A group at word w reads up to first + w + 1 (+1 when shifted), which
      // must stay below total_words: w + 2 <= total_words - first - shifted.
      const std::size_t reach = first[block] + (shift[block] != 0U ? 1U : 0U);
      const std::size_t limit = total_words > reach ? total_words - reach : 0U;
      if (limit < vector_end) vector_end = limit;
    }
  }
};

// True when tb describes a block layout; otherwise callers use Hamming weight.
static inline bool is_block_layout(std::size_t ncols, int tb) {
  return tb > 1 && ncols != 0U && static_cast<std::size_t>(tb) <= ncols &&
         ncols % static_cast<std::size_t>(tb) == 0U;
}

template <class Src>
static inline std::uint64_t slice(const Src &src, std::size_t total_words,
                                  std::size_t start_bit) {
  const std::size_t q = start_bit >> 6U;
  const unsigned s = static_cast<unsigned>(start_bit & 63U);
  std::uint64_t out = 0ULL;
  if (q < total_words) {
    out = src(q) >> s;
    if (s != 0U && q + 1U < total_words) {
      out |= src(q + 1U) << (64U - s);
    }
  }
  return out;
}

// Capped support weight from `first_word` on, starting at `weight`. The
// running sum is checked after every support word (same contract as
// popcount_capped_scalar), so every backend returns the same partial sum.
template <class Src>
static inline int support_capped_scalar(const Src &src, const Geometry &g, int cap,
                                        std::size_t first_word = 0U, int weight = 0,
                                        std::size_t end_word = ~std::size_t{0}) {
  const std::size_t end = end_word < g.support_words ? end_word : g.support_words;
  for (std::size_t word = first_word; word < end; ++word) {
    std::uint64_t support = 0ULL;
    for (int block = 0; block < g.tb; ++block) {
      support |= slice(src, g.total_words,
                       static_cast<std::size_t>(block) * g.nB + (word << 6U));
    }
    if (word + 1U == g.support_words) support &= g.tail_mask;
    weight += packed_popcount::popcount64(support);
    if (weight >= cap) return weight;
  }
  return weight;
}

struct HammingAndSupport {
  int hamming = 0;
  int block_support = 0;
};

// Both reporting metrics in one pass. Each final block slice is masked before
// its count, which matters when a block straddles a word boundary.
static inline HammingAndSupport hamming_and_support_scalar(const std::uint64_t *row,
                                                           const Geometry &g,
                                                           std::size_t first_word = 0U,
                                                           HammingAndSupport out = {}) {
  const Row src{row};
  for (std::size_t word = first_word; word < g.support_words; ++word) {
    std::uint64_t support = 0ULL;
    for (int block = 0; block < g.tb; ++block) {
      std::uint64_t part = slice(src, g.total_words,
                                 static_cast<std::size_t>(block) * g.nB + (word << 6U));
      if (word + 1U == g.support_words) part &= g.tail_mask;
      out.hamming += packed_popcount::popcount64(part);
      support |= part;
    }
    out.block_support += packed_popcount::popcount64(support);
  }
  return out;
}

}  // namespace packed_block_support
