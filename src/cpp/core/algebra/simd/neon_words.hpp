// Packed word operations: neon implementation.
#pragma once

#include "scalar_words.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>
#include "cpu_features.hpp"

#if defined(AUTKIT_SIMD_NEON)
namespace packed_words::neon {

static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
  std::size_t i = 0U;
  for (; i + 8U <= words; i += 8U) {
    const uint64x2_t a0 = vld1q_u64(dst + i), a1 = vld1q_u64(dst + i + 2U);
    const uint64x2_t a2 = vld1q_u64(dst + i + 4U), a3 = vld1q_u64(dst + i + 6U);
    const uint64x2_t b0 = vld1q_u64(src + i), b1 = vld1q_u64(src + i + 2U);
    const uint64x2_t b2 = vld1q_u64(src + i + 4U), b3 = vld1q_u64(src + i + 6U);
    vst1q_u64(dst + i, veorq_u64(a0, b0));
    vst1q_u64(dst + i + 2U, veorq_u64(a1, b1));
    vst1q_u64(dst + i + 4U, veorq_u64(a2, b2));
    vst1q_u64(dst + i + 6U, veorq_u64(a3, b3));
  }
  for (; i + 2U <= words; i += 2U) {
    const uint64x2_t a = vld1q_u64(dst + i);
    const uint64x2_t b = vld1q_u64(src + i);
    vst1q_u64(dst + i, veorq_u64(a, b));
  }
  if (i < words) {
    dst[i] ^= src[i];
  }
}

static inline void xor_words_into(std::uint64_t *dst,
                                  const std::uint64_t *a,
                                  const std::uint64_t *b,
                                  std::size_t words) {
  std::size_t i = 0U;
  for (; i + 8U <= words; i += 8U) {
    const uint64x2_t a0 = vld1q_u64(a + i), a1 = vld1q_u64(a + i + 2U);
    const uint64x2_t a2 = vld1q_u64(a + i + 4U), a3 = vld1q_u64(a + i + 6U);
    const uint64x2_t b0 = vld1q_u64(b + i), b1 = vld1q_u64(b + i + 2U);
    const uint64x2_t b2 = vld1q_u64(b + i + 4U), b3 = vld1q_u64(b + i + 6U);
    vst1q_u64(dst + i, veorq_u64(a0, b0));
    vst1q_u64(dst + i + 2U, veorq_u64(a1, b1));
    vst1q_u64(dst + i + 4U, veorq_u64(a2, b2));
    vst1q_u64(dst + i + 6U, veorq_u64(a3, b3));
  }
  for (; i + 2U <= words; i += 2U) {
    const uint64x2_t av = vld1q_u64(a + i);
    const uint64x2_t bv = vld1q_u64(b + i);
    vst1q_u64(dst + i, veorq_u64(av, bv));
  }
  if (i < words) {
    dst[i] = a[i] ^ b[i];
  }
}

static inline void swap_words(std::uint64_t *a, std::uint64_t *b, std::size_t words) {
  if (a == b) return;
  std::size_t i = 0U;
  for (; i + 8U <= words; i += 8U) {
    const uint64x2_t a0 = vld1q_u64(a + i), a1 = vld1q_u64(a + i + 2U);
    const uint64x2_t a2 = vld1q_u64(a + i + 4U), a3 = vld1q_u64(a + i + 6U);
    const uint64x2_t b0 = vld1q_u64(b + i), b1 = vld1q_u64(b + i + 2U);
    const uint64x2_t b2 = vld1q_u64(b + i + 4U), b3 = vld1q_u64(b + i + 6U);
    vst1q_u64(a + i, b0);
    vst1q_u64(a + i + 2U, b1);
    vst1q_u64(a + i + 4U, b2);
    vst1q_u64(a + i + 6U, b3);
    vst1q_u64(b + i, a0);
    vst1q_u64(b + i + 2U, a1);
    vst1q_u64(b + i + 4U, a2);
    vst1q_u64(b + i + 6U, a3);
  }
  for (; i + 2U <= words; i += 2U) {
    const uint64x2_t av = vld1q_u64(a + i);
    const uint64x2_t bv = vld1q_u64(b + i);
    vst1q_u64(a + i, bv);
    vst1q_u64(b + i, av);
  }
  if (i < words) {
    std::swap(a[i], b[i]);
  }
}

static inline void zero_words(std::uint64_t *dst, std::size_t words) {
  std::size_t i = 0U;
  const uint64x2_t z = vdupq_n_u64(0ULL);
  for (; i + 8U <= words; i += 8U) {
    vst1q_u64(dst + i, z);
    vst1q_u64(dst + i + 2U, z);
    vst1q_u64(dst + i + 4U, z);
    vst1q_u64(dst + i + 6U, z);
  }
  for (; i + 2U <= words; i += 2U) {
    vst1q_u64(dst + i, z);
  }
  if (i < words) {
    dst[i] = 0ULL;
  }
}

static inline bool equal_words(const std::uint64_t *a, const std::uint64_t *b, std::size_t words) {
  std::size_t i = 0U;
  for (; i + 8U <= words; i += 8U) {
    const uint64x2_t d0 = veorq_u64(vld1q_u64(a + i), vld1q_u64(b + i));
    const uint64x2_t d1 = veorq_u64(vld1q_u64(a + i + 2U), vld1q_u64(b + i + 2U));
    const uint64x2_t d2 = veorq_u64(vld1q_u64(a + i + 4U), vld1q_u64(b + i + 4U));
    const uint64x2_t d3 = veorq_u64(vld1q_u64(a + i + 6U), vld1q_u64(b + i + 6U));
    const uint64x2_t any = vorrq_u64(vorrq_u64(d0, d1), vorrq_u64(d2, d3));
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
    if (vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0U) {
      return false;
    }
#else
    const uint64x1_t folded = vorr_u64(vget_low_u64(any), vget_high_u64(any));
    if (vget_lane_u64(folded, 0) != 0ULL) {
      return false;
    }
#endif
  }
  for (; i + 2U <= words; i += 2U) {
    const uint64x2_t diff = veorq_u64(vld1q_u64(a + i), vld1q_u64(b + i));
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
    if (vmaxvq_u32(vreinterpretq_u32_u64(diff)) != 0U) {
      return false;
    }
#else
    const uint64x1_t folded = vorr_u64(vget_low_u64(diff), vget_high_u64(diff));
    if (vget_lane_u64(folded, 0) != 0ULL) {
      return false;
    }
#endif
  }
  return i == words || a[i] == b[i];
}

static inline int dot_parity_words(const std::uint64_t *a,
                                   const std::uint64_t *b,
                                   std::size_t words) {
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
  if (words < 2U) {
    return words == 1U ? (__builtin_popcountll(a[0] & b[0]) & 1) : 0;
  }
  std::size_t i = 0U;
  uint64x2_t acc0 = vdupq_n_u64(0ULL);
  uint64x2_t acc1 = vdupq_n_u64(0ULL);
  for (; i + 8U <= words; i += 8U) {
    const uint64x2_t p0 = vandq_u64(vld1q_u64(a + i), vld1q_u64(b + i));
    const uint64x2_t p1 = vandq_u64(vld1q_u64(a + i + 2U), vld1q_u64(b + i + 2U));
    const uint64x2_t p2 = vandq_u64(vld1q_u64(a + i + 4U), vld1q_u64(b + i + 4U));
    const uint64x2_t p3 = vandq_u64(vld1q_u64(a + i + 6U), vld1q_u64(b + i + 6U));
    acc0 = veorq_u64(acc0, veorq_u64(p0, p1));
    acc1 = veorq_u64(acc1, veorq_u64(p2, p3));
  }
  acc0 = veorq_u64(acc0, acc1);
  for (; i + 2U <= words; i += 2U) {
    acc0 = veorq_u64(acc0, vandq_u64(vld1q_u64(a + i), vld1q_u64(b + i)));
  }
  std::uint64_t folded = vgetq_lane_u64(acc0, 0) ^ vgetq_lane_u64(acc0, 1);
  if (i < words) {
    folded ^= a[i] & b[i];
  }
  return __builtin_popcountll(folded) & 1;
#else
  return scalar::dot_parity_words(a, b, words);
#endif
}

}  // namespace packed_words::neon
#endif
