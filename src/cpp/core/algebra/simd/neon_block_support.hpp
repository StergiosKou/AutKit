// Block-support (tb > 1) weights: NEON kernel for two support words at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include "cpu_features.hpp"
#include "scalar_block_support.hpp"

#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
namespace packed_block_support {

struct NeonRow {
  const std::uint64_t *a;
  uint64x2_t operator()(std::size_t i) const { return vld1q_u64(a + i); }
};
struct NeonXorRows {
  const std::uint64_t *a;
  const std::uint64_t *b;
  uint64x2_t operator()(std::size_t i) const {
    return veorq_u64(vld1q_u64(a + i), vld1q_u64(b + i));
  }
};

// Whole words in two or three aligned blocks, with a cap above the maximum support weight.
static inline bool use_full_aligned_neon(const Geometry &g, int cap) {
  return g.support_words >= 8U && (g.tb == 2 || g.tb == 3) && g.tail_mask == ~0ULL &&
         cap > 0 && static_cast<std::size_t>(cap) > g.nB;
}

// Every block's bit offset is fixed, so one unaligned slice pair is
// `(lo >> s) | (hi << (64 - s))` over two overlapping 2-word loads; aligned
// blocks need one load. Groups past Geometry::vector_end are finished by the
// scalar owner, which shares the per-word partial-sum contract.
template <class VecSrc, class Src>
static inline int support_capped_neon(const VecSrc &vsrc, const Src &src,
                                      const Geometry &g, int cap) {
  if (use_full_aligned_neon(g, cap)) {
    int total = 0;
    std::size_t word = 0;
    while (word + 2U <= g.support_words) {
      const std::size_t chunk_end = std::min(g.support_words, word + 4096U);
      uint16x8_t acc16 = vdupq_n_u16(0);
      for (; word + 2U <= chunk_end; word += 2U) {
        uint64x2_t support = vorrq_u64(vsrc(word), vsrc(g.first[1] + word));
        if (g.tb == 3) support = vorrq_u64(support, vsrc(g.first[2] + word));
        acc16 = vpadalq_u8(acc16, vcntq_u8(vreinterpretq_u8_u64(support)));
      }
      total += static_cast<int>(vaddvq_u32(vpaddlq_u16(acc16)));
    }
    return support_capped_scalar(src, g, cap, word, total);
  }
  // Most capped queries stop after the first support word, where the scalar
  // slice is cheaper than a two-word group; vector groups start at word 1.
  int weight = support_capped_scalar(src, g, cap, 0U, 0, 1U);
  if (weight >= cap) return weight;
  std::size_t word = 1U;
  if (g.tb <= Geometry::kMaxVectorBlocks && word + 2U <= g.vector_end) {
    int64x2_t rshift[Geometry::kMaxVectorBlocks];
    int64x2_t lshift[Geometry::kMaxVectorBlocks];
    for (int block = 0; block < g.tb; ++block) {
      const unsigned s = g.shift[block];
      if (s != 0U) {
        rshift[block] = vdupq_n_s64(-static_cast<std::int64_t>(s));
        lshift[block] = vdupq_n_s64(static_cast<std::int64_t>(64U - s));
      }
    }
    if (cap > 0 && static_cast<std::size_t>(cap) > g.nB) {
      while (word + 2U <= g.vector_end) {
        const std::size_t chunk_end = std::min(g.vector_end, word + 4096U);
        uint16x8_t acc16 = vdupq_n_u16(0);
        for (; word + 2U <= chunk_end; word += 2U) {
          uint64x2_t support = vdupq_n_u64(0ULL);
          for (int block = 0; block < g.tb; ++block) {
            const std::size_t q = g.first[block] + word;
            uint64x2_t part = vsrc(q);
            if (g.shift[block] != 0U) {
              part = vorrq_u64(
                  vshlq_u64(part, rshift[block]),
                  vshlq_u64(vsrc(q + 1U), lshift[block]));
            }
            support = vorrq_u64(support, part);
          }
          acc16 = vpadalq_u8(acc16, vcntq_u8(vreinterpretq_u8_u64(support)));
        }
        weight += static_cast<int>(vaddvq_u32(vpaddlq_u16(acc16)));
      }
    } else {
      for (; word + 2U <= g.vector_end; word += 2U) {
        uint64x2_t support = vdupq_n_u64(0ULL);
        for (int block = 0; block < g.tb; ++block) {
          const std::size_t q = g.first[block] + word;
          uint64x2_t part = vsrc(q);
          if (g.shift[block] != 0U) {
            part = vorrq_u64(
                vshlq_u64(part, rshift[block]),
                vshlq_u64(vsrc(q + 1U), lshift[block]));
          }
          support = vorrq_u64(support, part);
        }
        const uint8x16_t counts = vcntq_u8(vreinterpretq_u8_u64(support));
        weight += static_cast<int>(vaddv_u8(vget_low_u8(counts)));
        if (weight >= cap) return weight;
        weight += static_cast<int>(vaddv_u8(vget_high_u8(counts)));
        if (weight >= cap) return weight;
      }
    }
  }
  return support_capped_scalar(src, g, cap, word, weight);
}

static inline HammingAndSupport hamming_and_support_neon(
    const std::uint64_t *row, const Geometry &g) {
  HammingAndSupport out;
  std::size_t word = 0U;
  if (g.tb <= Geometry::kMaxVectorBlocks && word + 2U <= g.vector_end) {
    int64x2_t rshift[Geometry::kMaxVectorBlocks];
    int64x2_t lshift[Geometry::kMaxVectorBlocks];
    for (int block = 1; block < g.tb; ++block) {
      const unsigned s = g.shift[block];
      if (s != 0U) {
        rshift[block] = vdupq_n_s64(-static_cast<std::int64_t>(s));
        lshift[block] = vdupq_n_s64(static_cast<std::int64_t>(64U - s));
      }
    }
    while (word + 2U <= g.vector_end) {
      // Each 2-word iteration adds at most g.tb * 16 <= 64 per uint16 lane;
      // 512 iterations (1024 words) add at most 32,768 < 65,535.
      const std::size_t chunk_end = std::min(g.vector_end, word + 1024U);
      uint16x8_t ham_acc = vdupq_n_u16(0);
      uint16x8_t sup_acc = vdupq_n_u16(0);
      for (; word + 2U <= chunk_end; word += 2U) {
        uint64x2_t support = vld1q_u64(row + word);
        ham_acc = vpadalq_u8(ham_acc, vcntq_u8(vreinterpretq_u8_u64(support)));
        for (int block = 1; block < g.tb; ++block) {
          const std::size_t q = g.first[block] + word;
          uint64x2_t part = vld1q_u64(row + q);
          if (g.shift[block] != 0U) {
            part = vorrq_u64(
                vshlq_u64(part, rshift[block]),
                vshlq_u64(vld1q_u64(row + q + 1U), lshift[block]));
          }
          ham_acc = vpadalq_u8(ham_acc, vcntq_u8(vreinterpretq_u8_u64(part)));
          support = vorrq_u64(support, part);
        }
        sup_acc = vpadalq_u8(sup_acc, vcntq_u8(vreinterpretq_u8_u64(support)));
      }
      out.hamming += static_cast<int>(vaddvq_u32(vpaddlq_u16(ham_acc)));
      out.block_support += static_cast<int>(vaddvq_u32(vpaddlq_u16(sup_acc)));
    }
  }
  return hamming_and_support_scalar(row, g, word, out);
}

}  // namespace packed_block_support
#endif
