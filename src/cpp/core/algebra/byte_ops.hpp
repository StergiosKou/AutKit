// Shared dense-byte GF(2) row kernels (one byte per bit, the low bit is the
// value). Packed rows use packed_words.hpp / packed_popcount.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "packed_block_support.hpp"
#include "packed_popcount.hpp"

namespace byte_ops {

static constexpr std::uint64_t kByteLsbMask = 0x0101010101010101ULL;

// Number of bytes with the low bit set.
static inline int lsb_popcount(const std::uint8_t *data, std::size_t n) {
  int w = 0;
  std::size_t i = 0U;
  for (; i + sizeof(std::uint64_t) <= n; i += sizeof(std::uint64_t)) {
    std::uint64_t word = 0ULL;
    std::memcpy(&word, data + i, sizeof(word));
    w += packed_popcount::popcount64(word & kByteLsbMask);
  }
  for (; i < n; ++i) {
    w += static_cast<int>(data[i] & 1U);
  }
  return w;
}

using HammingAndSupport = packed_block_support::HammingAndSupport;

// Hamming and tb-block support of a dense row of ncols bytes (layout as in
// packed_block_support.hpp: coordinate j owns bytes j + block * ncols / tb).
// Non-block layouts report Hamming weight for both.
static inline HammingAndSupport hamming_and_block_support(const std::uint8_t *row,
                                                          std::size_t ncols, int tb) {
  HammingAndSupport out;
  if (!packed_block_support::is_block_layout(ncols, tb)) {
    out.hamming = lsb_popcount(row, ncols);
    out.block_support = out.hamming;
    return out;
  }
  const std::size_t block_cols = ncols / static_cast<std::size_t>(tb);
  std::size_t col = 0U;
  for (; col + sizeof(std::uint64_t) <= block_cols; col += sizeof(std::uint64_t)) {
    std::uint64_t support = 0ULL;
    for (int block = 0; block < tb; ++block) {
      std::uint64_t word = 0ULL;
      std::memcpy(&word, row + static_cast<std::size_t>(block) * block_cols + col, sizeof(word));
      out.hamming += packed_popcount::popcount64(word & kByteLsbMask);
      support |= word;
    }
    out.block_support += packed_popcount::popcount64(support & kByteLsbMask);
  }
  for (; col < block_cols; ++col) {
    std::uint8_t support = 0U;
    for (int block = 0; block < tb; ++block) {
      const std::uint8_t bit = row[col + static_cast<std::size_t>(block) * block_cols] & 1U;
      out.hamming += static_cast<int>(bit);
      support |= bit;
    }
    out.block_support += support != 0U ? 1 : 0;
  }
  return out;
}

}  // namespace byte_ops
