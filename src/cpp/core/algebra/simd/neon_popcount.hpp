// NEON read-only, fused, capped and multi-row batched population counts.
#pragma once

#include <cstddef>
#include <cstdint>
#include "cpu_features.hpp"
#include "scalar_popcount.hpp"

#if defined(AUTKIT_SIMD_NEON)
namespace packed_popcount {

static inline int horizontal_sum_u8(uint8x16_t counts) {
#if defined(__aarch64__)
  return static_cast<int>(vaddlvq_u8(counts));
#else
  const uint64x2_t sums = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(counts)));
  return static_cast<int>(vgetq_lane_u64(sums, 0) + vgetq_lane_u64(sums, 1));
#endif
}

static inline uint64x2_t neon_and_u64(uint64x2_t a, uint64x2_t b) {
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
  return vandq_u64(a, b);
#else
  return veorq_u64(vorrq_u64(a, b), veorq_u64(a, b));
#endif
}

enum class NeonReadOp : std::uint8_t {
  Single = 0,
  XorStore = 1,
  Or = 2,
  XorRead = 3,
  PauliXor = 4,
  And = 5,
};

// Short rows (up to 8 words): at most four byte-count vectors accumulate, so
// each u8 lane is at most 4*8=32 before the one widening horizontal sum.
template <NeonReadOp Op>
static inline int count_neon_short(const std::uint64_t *row,
                                   const std::uint64_t *other,
                                   std::uint64_t *dst,
                                   std::size_t words,
                                   const std::uint64_t *z_row = nullptr,
                                   const std::uint64_t *z_other = nullptr) {
  uint8x16_t counts = vdupq_n_u8(0U);
  std::size_t index = 0U;
  for (; index + 2U <= words; index += 2U) {
    uint64x2_t value = vld1q_u64(row + index);
    if constexpr (Op == NeonReadOp::XorStore) {
      value = veorq_u64(value, vld1q_u64(dst + index));
      vst1q_u64(dst + index, value);
    } else if constexpr (Op == NeonReadOp::Or) {
      value = vorrq_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::And) {
      value = neon_and_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::XorRead) {
      value = veorq_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = vorrq_u64(veorq_u64(value, vld1q_u64(other + index)),
                        veorq_u64(vld1q_u64(z_row + index), vld1q_u64(z_other + index)));
    }
    counts = vaddq_u8(counts, vcntq_u8(vreinterpretq_u8_u64(value)));
  }
  int out = horizontal_sum_u8(counts);
  if (index < words) {
    std::uint64_t value = row[index];
    if constexpr (Op == NeonReadOp::XorStore) {
      value ^= dst[index];
      dst[index] = value;
    } else if constexpr (Op == NeonReadOp::Or) {
      value |= other[index];
    } else if constexpr (Op == NeonReadOp::And) {
      value &= other[index];
    } else if constexpr (Op == NeonReadOp::XorRead) {
      value ^= other[index];
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = (value ^ other[index]) | (z_row[index] ^ z_other[index]);
    }
    out += popcount64(value);
  }
  return out;
}

#if defined(AUTKIT_SIMD_NEON_DOTPROD) || defined(AUTKIT_SIMD_NEON_DOTPROD_RUNTIME)
template <NeonReadOp Op>
AUTKIT_NEON_DOTPROD_TARGET static inline int count_neon_long_dotprod(
    const std::uint64_t *row,
    const std::uint64_t *other,
    std::uint64_t *dst,
    std::size_t words,
    const std::uint64_t *z_row = nullptr,
    const std::uint64_t *z_other = nullptr) {
  auto load = [&](std::size_t index) -> uint8x16_t {
    uint64x2_t value = vld1q_u64(row + index);
    if constexpr (Op == NeonReadOp::XorStore) {
      value = veorq_u64(value, vld1q_u64(dst + index));
      vst1q_u64(dst + index, value);
    } else if constexpr (Op == NeonReadOp::Or) {
      value = vorrq_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::And) {
      value = neon_and_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::XorRead) {
      value = veorq_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = vorrq_u64(veorq_u64(value, vld1q_u64(other + index)),
                        veorq_u64(vld1q_u64(z_row + index), vld1q_u64(z_other + index)));
    }
    return vcntq_u8(vreinterpretq_u8_u64(value));
  };
  auto udot = [](uint32x4_t acc, uint8x16_t cnt, uint8x16_t ones) -> uint32x4_t {
#if defined(AUTKIT_SIMD_NEON_DOTPROD)
    return vdotq_u32(acc, cnt, ones);
#else
    __asm__("udot %0.4s, %1.16b, %2.16b" : "+w"(acc) : "w"(cnt), "w"(ones));
    return acc;
#endif
  };
  std::size_t index = 0U;
  const uint8x16_t ones = vdupq_n_u8(1U);
  uint32x4_t acc0 = vdupq_n_u32(0U);
  uint32x4_t acc1 = vdupq_n_u32(0U);
  uint32x4_t acc2 = vdupq_n_u32(0U);
  uint32x4_t acc3 = vdupq_n_u32(0U);
  for (; index + 8U <= words; index += 8U) {
    acc0 = udot(acc0, load(index), ones);
    acc1 = udot(acc1, load(index + 2U), ones);
    acc2 = udot(acc2, load(index + 4U), ones);
    acc3 = udot(acc3, load(index + 6U), ones);
  }
  for (; index + 2U <= words; index += 2U) {
    acc0 = udot(acc0, load(index), ones);
  }
  int out = static_cast<int>(
      vaddvq_u32(vaddq_u32(vaddq_u32(acc0, acc1), vaddq_u32(acc2, acc3))));
  if (index < words) {
    std::uint64_t value = row[index];
    if constexpr (Op == NeonReadOp::XorStore) {
      value ^= dst[index];
      dst[index] = value;
    } else if constexpr (Op == NeonReadOp::Or) {
      value |= other[index];
    } else if constexpr (Op == NeonReadOp::And) {
      value &= other[index];
    } else if constexpr (Op == NeonReadOp::XorRead) {
      value ^= other[index];
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = (value ^ other[index]) | (z_row[index] ^ z_other[index]);
    }
    out += popcount64(value);
  }
  return out;
}
#endif

// Long rows. `cnt` gives per-byte counts; independent accumulators hide
// the reduction latency. With dot-product support (`udot` against ones) each
// u32 lane gains at most 32 per step, so it cannot wrap within an `int`
// total. Without it, `uadalp` pairwise-accumulates into u16 lanes, which gain
// at most 16 per step and are therefore folded every 2048 steps.
template <NeonReadOp Op>
static inline int count_neon_long(const std::uint64_t *row,
                                  const std::uint64_t *other,
                                  std::uint64_t *dst,
                                  std::size_t words,
                                  const std::uint64_t *z_row = nullptr,
                                  const std::uint64_t *z_other = nullptr) {
#if defined(AUTKIT_SIMD_NEON_DOTPROD)
  return count_neon_long_dotprod<Op>(row, other, dst, words, z_row, z_other);
#else
#if defined(AUTKIT_SIMD_NEON_DOTPROD_RUNTIME)
  if (autkit_simd::cpu_has_neon_dotprod()) {
    return count_neon_long_dotprod<Op>(row, other, dst, words, z_row, z_other);
  }
#endif
  auto load = [&](std::size_t index) -> uint8x16_t {
    uint64x2_t value = vld1q_u64(row + index);
    if constexpr (Op == NeonReadOp::XorStore) {
      value = veorq_u64(value, vld1q_u64(dst + index));
      vst1q_u64(dst + index, value);
    } else if constexpr (Op == NeonReadOp::Or) {
      value = vorrq_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::And) {
      value = neon_and_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::XorRead) {
      value = veorq_u64(value, vld1q_u64(other + index));
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = vorrq_u64(veorq_u64(value, vld1q_u64(other + index)),
                        veorq_u64(vld1q_u64(z_row + index), vld1q_u64(z_other + index)));
    }
    return vcntq_u8(vreinterpretq_u8_u64(value));
  };
  std::size_t index = 0U;
  int out = 0;
  while (index + 2U <= words) {
    uint16x8_t acc0 = vdupq_n_u16(0U);
    uint16x8_t acc1 = vdupq_n_u16(0U);
    const std::size_t remaining = words - index;
    const std::size_t chunk = remaining < 8192U ? (remaining & ~std::size_t{1}) : 8192U;
    const std::size_t end = index + chunk;
    for (; index + 4U <= end; index += 4U) {
      acc0 = vpadalq_u8(acc0, load(index));
      acc1 = vpadalq_u8(acc1, load(index + 2U));
    }
    if (index < end) {
      acc0 = vpadalq_u8(acc0, load(index));
      index += 2U;
    }
    const uint32x4_t wide = vaddq_u32(vpaddlq_u16(acc0), vpaddlq_u16(acc1));
#if defined(__aarch64__)
    out += static_cast<int>(vaddvq_u32(wide));
#else
    const uint64x2_t sums = vpaddlq_u32(wide);
    out += static_cast<int>(vgetq_lane_u64(sums, 0) + vgetq_lane_u64(sums, 1));
#endif
  }
  if (index < words) {
    std::uint64_t value = row[index];
    if constexpr (Op == NeonReadOp::XorStore) {
      value ^= dst[index];
      dst[index] = value;
    } else if constexpr (Op == NeonReadOp::Or) {
      value |= other[index];
    } else if constexpr (Op == NeonReadOp::And) {
      value &= other[index];
    } else if constexpr (Op == NeonReadOp::XorRead) {
      value ^= other[index];
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = (value ^ other[index]) | (z_row[index] ^ z_other[index]);
    }
    out += popcount64(value);
  }
  return out;
#endif
}

static inline int popcount_neon(const std::uint64_t *row, std::size_t words) {
  if (words <= 8U) return count_neon_short<NeonReadOp::Single>(row, nullptr, nullptr, words);
  return count_neon_long<NeonReadOp::Single>(row, nullptr, nullptr, words);
}

static inline int or_popcount_neon(const std::uint64_t *a,
                                   const std::uint64_t *b,
                                   std::size_t words) {
  if (words <= 8U) return count_neon_short<NeonReadOp::Or>(a, b, nullptr, words);
  return count_neon_long<NeonReadOp::Or>(a, b, nullptr, words);
}

static inline int and_popcount_neon(const std::uint64_t *a,
                                    const std::uint64_t *b,
                                    std::size_t words) {
  if (words <= 8U) return count_neon_short<NeonReadOp::And>(a, b, nullptr, words);
  return count_neon_long<NeonReadOp::And>(a, b, nullptr, words);
}

static inline int xor_popcount_readonly_neon(const std::uint64_t *a,
                                             const std::uint64_t *b,
                                             std::size_t words) {
  if (words <= 8U) return count_neon_short<NeonReadOp::XorRead>(a, b, nullptr, words);
  return count_neon_long<NeonReadOp::XorRead>(a, b, nullptr, words);
}

static inline int xor_popcount_neon(std::uint64_t *dst,
                                    const std::uint64_t *src,
                                    std::size_t words) {
  if (words <= 8U) return count_neon_short<NeonReadOp::XorStore>(src, nullptr, dst, words);
  return count_neon_long<NeonReadOp::XorStore>(src, nullptr, dst, words);
}

static inline int pauli_xor_popcount_neon(const std::uint64_t *xa,
                                          const std::uint64_t *za,
                                          const std::uint64_t *xb,
                                          const std::uint64_t *zb,
                                          std::size_t words) {
  if (words <= 8U) return count_neon_short<NeonReadOp::PauliXor>(xa, xb, nullptr, words, za, zb);
  return count_neon_long<NeonReadOp::PauliXor>(xa, xb, nullptr, words, za, zb);
}

#if !defined(__aarch64__)
// Per-word counts of one 2-word vector, in word order.
static inline uint64x2_t word_counts_neon(uint64x2_t value) {
  return vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(value)))));
}
#endif

// Capped weight of `a`, `a | b`, `a & b`, `a ^ b`, or `(xa ^ xb) | (za ^ zb)`,
// with the exact scalar partial-sum contract (see popcount_capped_scalar): the
// running sum is checked after every word.
template <NeonReadOp Op>
static inline int count_capped_neon_op(const std::uint64_t *a,
                                       const std::uint64_t *b,
                                       std::size_t words, int cap,
                                       const std::uint64_t *za = nullptr,
                                       const std::uint64_t *zb = nullptr) {
  if (cap > 0 && words <= static_cast<std::size_t>(cap - 1) / 64U) {
    if constexpr (Op == NeonReadOp::XorRead) {
      return xor_popcount_readonly_neon(a, b, words);
    } else if constexpr (Op == NeonReadOp::Or) {
      return or_popcount_neon(a, b, words);
    } else if constexpr (Op == NeonReadOp::And) {
      return and_popcount_neon(a, b, words);
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      return pauli_xor_popcount_neon(a, za, b, zb, words);
    }
    return popcount_neon(a, words);
  }
  int out = 0;
  std::size_t index = 0U;
  for (; index + 2U <= words; index += 2U) {
    uint64x2_t value = vld1q_u64(a + index);
    if constexpr (Op == NeonReadOp::XorRead) {
      value = veorq_u64(value, vld1q_u64(b + index));
    } else if constexpr (Op == NeonReadOp::Or) {
      value = vorrq_u64(value, vld1q_u64(b + index));
    } else if constexpr (Op == NeonReadOp::And) {
      value = neon_and_u64(value, vld1q_u64(b + index));
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = vorrq_u64(veorq_u64(value, vld1q_u64(b + index)),
                        veorq_u64(vld1q_u64(za + index), vld1q_u64(zb + index)));
    }
#if defined(__aarch64__)
    const uint8x16_t counts = vcntq_u8(vreinterpretq_u8_u64(value));
    out += static_cast<int>(vaddv_u8(vget_low_u8(counts)));
    if (out >= cap) return out;
    out += static_cast<int>(vaddv_u8(vget_high_u8(counts)));
    if (out >= cap) return out;
#else
    const uint64x2_t counts = word_counts_neon(value);
    out += static_cast<int>(vgetq_lane_u64(counts, 0));
    if (out >= cap) return out;
    out += static_cast<int>(vgetq_lane_u64(counts, 1));
    if (out >= cap) return out;
#endif
  }
  if (index < words) {
    std::uint64_t value = a[index];
    if constexpr (Op == NeonReadOp::XorRead) {
      value ^= b[index];
    } else if constexpr (Op == NeonReadOp::Or) {
      value |= b[index];
    } else if constexpr (Op == NeonReadOp::And) {
      value &= b[index];
    } else if constexpr (Op == NeonReadOp::PauliXor) {
      value = (value ^ b[index]) | (za[index] ^ zb[index]);
    }
    out += popcount64(value);
  }
  return out;
}

template <bool Xor>
static inline int count_capped_neon(const std::uint64_t *a, const std::uint64_t *b,
                                    std::size_t words, int cap) {
  return count_capped_neon_op<Xor ? NeonReadOp::XorRead : NeonReadOp::Single>(
      a, b, words, cap);
}

#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
static inline uint8x16_t reduce_two_row_u8_neon(const uint8x16_t (&counts)[8]) {
  const uint8x16_t a0 = vpaddq_u8(counts[0], counts[1]);
  const uint8x16_t a1 = vpaddq_u8(counts[2], counts[3]);
  const uint8x16_t a2 = vpaddq_u8(counts[4], counts[5]);
  const uint8x16_t a3 = vpaddq_u8(counts[6], counts[7]);
  return vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(a2, a3));
}

static inline uint8x16_t reduce_one_row_u8_neon(const uint8x16_t (&counts)[16]) {
  uint8x16_t pairs[8];
  for (int i = 0; i < 8; ++i) {
    pairs[i] = vpaddq_u8(counts[2 * i], counts[2 * i + 1]);
  }
  return reduce_two_row_u8_neon(pairs);
}

static inline uint16x8_t reduce_eight_row_u16_neon(const uint16x8_t (&c)[8]) {
  const uint16x8_t p0 = vpaddq_u16(c[0], c[1]);
  const uint16x8_t p1 = vpaddq_u16(c[2], c[3]);
  const uint16x8_t p2 = vpaddq_u16(c[4], c[5]);
  const uint16x8_t p3 = vpaddq_u16(c[6], c[7]);
  return vpaddq_u16(vpaddq_u16(p0, p1), vpaddq_u16(p2, p3));
}
#endif

template <std::size_t Width, class HitFn>
static inline void for_each_xor_popcount_below_cap_neon(
    const std::uint64_t *acc, const std::uint64_t *rows, std::size_t count,
    int cap, HitFn &&on_hit) {
  if (cap <= 0 || count == 0U) return;
  if (static_cast<std::size_t>(cap) > Width * 64U) {
    for (std::size_t offset = 0U; offset < count; ++offset) {
      on_hit(offset);
    }
    return;
  }
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
  std::size_t offset = 0U;
  if constexpr (Width == 1U) {
    const uint64x2_t vacc = vdupq_n_u64(acc[0]);
    const uint8x16_t vcap = vdupq_n_u8(static_cast<std::uint8_t>(cap));
    for (; offset + 16U <= count; offset += 16U) {
      uint8x16_t counts[8];
      for (int pair = 0; pair < 8; ++pair) {
        const uint64x2_t v =
            vld1q_u64(rows + offset + 2U * static_cast<std::size_t>(pair));
        counts[pair] = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vacc, v)));
      }
      const uint8x16_t under = vcltq_u8(reduce_two_row_u8_neon(counts), vcap);
      if (__builtin_expect(vmaxvq_u8(under) != 0U, 0)) {
        std::uint8_t lanes[16];
        vst1q_u8(lanes, under);
        for (std::size_t lane = 0U; lane < 16U; ++lane) {
          if (lanes[lane] != 0U) on_hit(offset + lane);
        }
      }
    }
    for (; offset + 2U <= count; offset += 2U) {
      const uint8x16_t cnt = vcntq_u8(vreinterpretq_u8_u64(
          veorq_u64(vacc, vld1q_u64(rows + offset))));
      const int w0 = static_cast<int>(vaddv_u8(vget_low_u8(cnt)));
      const int w1 = static_cast<int>(vaddv_u8(vget_high_u8(cnt)));
      if (__builtin_expect(w0 < cap, 0)) on_hit(offset);
      if (__builtin_expect(w1 < cap, 0)) on_hit(offset + 1U);
    }
    if (offset < count) {
      const uint8x8_t cnt = vcnt_u8(vreinterpret_u8_u64(
          veor_u64(vld1_u64(acc), vld1_u64(rows + offset))));
      if (__builtin_expect(static_cast<int>(vaddv_u8(cnt)) < cap, 0)) {
        on_hit(offset);
      }
    }
    return;
  } else if constexpr (Width == 2U) {
    const uint64x2_t vacc = vld1q_u64(acc);
    const uint8x16_t vcap = vdupq_n_u8(static_cast<std::uint8_t>(cap));
    for (; offset + 16U <= count; offset += 16U) {
      uint8x16_t counts[16];
      for (int row = 0; row < 16; ++row) {
        const uint64x2_t v =
            vld1q_u64(rows + 2U * (offset + static_cast<std::size_t>(row)));
        counts[row] = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vacc, v)));
      }
      const uint8x16_t under = vcltq_u8(reduce_one_row_u8_neon(counts), vcap);
      if (__builtin_expect(vmaxvq_u8(under) != 0U, 0)) {
        std::uint8_t lanes[16];
        vst1q_u8(lanes, under);
        for (std::size_t lane = 0U; lane < 16U; ++lane) {
          if (lanes[lane] != 0U) on_hit(offset + lane);
        }
      }
    }
    for (; offset < count; ++offset) {
      const uint8x16_t cnt = vcntq_u8(vreinterpretq_u8_u64(
          veorq_u64(vacc, vld1q_u64(rows + 2U * offset))));
      if (__builtin_expect(static_cast<int>(vaddlvq_u8(cnt)) < cap, 0)) {
        on_hit(offset);
      }
    }
    return;
  } else if constexpr (Width == 3U) {
    const uint64x2_t vacc_lo = vld1q_u64(acc);
    const uint64x1_t vacc_hi = vld1_u64(acc + 2U);
    const uint8x8_t zero8 = vdup_n_u8(0U);
    const uint8x16_t vcap = vdupq_n_u8(static_cast<std::uint8_t>(cap));
    for (; offset + 16U <= count; offset += 16U) {
      uint8x16_t counts[16];
      for (int row = 0; row < 16; ++row) {
        const std::uint64_t *at =
            rows + 3U * (offset + static_cast<std::size_t>(row));
        const uint8x16_t lo =
            vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vacc_lo, vld1q_u64(at))));
        const uint8x8_t hi =
            vcnt_u8(vreinterpret_u8_u64(veor_u64(vacc_hi, vld1_u64(at + 2U))));
        counts[row] = vaddq_u8(lo, vcombine_u8(hi, zero8));
      }
      const uint8x16_t under = vcltq_u8(reduce_one_row_u8_neon(counts), vcap);
      if (__builtin_expect(vmaxvq_u8(under) != 0U, 0)) {
        std::uint8_t lanes[16];
        vst1q_u8(lanes, under);
        for (std::size_t lane = 0U; lane < 16U; ++lane) {
          if (lanes[lane] != 0U) on_hit(offset + lane);
        }
      }
    }
    for (; offset < count; ++offset) {
      const std::uint64_t *at = rows + 3U * offset;
      const uint8x16_t lo =
          vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vacc_lo, vld1q_u64(at))));
      const uint8x8_t hi =
          vcnt_u8(vreinterpret_u8_u64(veor_u64(vacc_hi, vld1_u64(at + 2U))));
      const int w =
          static_cast<int>(vaddlvq_u8(lo)) + static_cast<int>(vaddv_u8(hi));
      if (__builtin_expect(w < cap, 0)) on_hit(offset);
    }
    return;
  } else if constexpr (Width >= 4U && Width <= 1023U) {
    const uint16x8_t vcap16 = vdupq_n_u16(static_cast<std::uint16_t>(cap));
    const uint8x8_t zero8 = vdup_n_u8(0U);
    for (; offset + 8U <= count; offset += 8U) {
      uint16x8_t c[8];
      for (int row = 0; row < 8; ++row) {
        const std::uint64_t *at =
            rows + Width * (offset + static_cast<std::size_t>(row));
        if constexpr (Width <= 8U) {
          uint8x16_t bytes = vdupq_n_u8(0U);
          for (std::size_t word = 0U; word + 2U <= Width; word += 2U) {
            bytes = vaddq_u8(
                bytes, vcntq_u8(vreinterpretq_u8_u64(
                           veorq_u64(vld1q_u64(acc + word), vld1q_u64(at + word)))));
          }
          if constexpr (Width % 2U != 0U) {
            constexpr std::size_t kTail = Width - 1U;
            const uint8x8_t tail = vcnt_u8(vreinterpret_u8_u64(
                veor_u64(vld1_u64(acc + kTail), vld1_u64(at + kTail))));
            bytes = vaddq_u8(bytes, vcombine_u8(tail, zero8));
          }
          c[row] = vpaddlq_u8(bytes);
        } else {
          uint16x8_t acc16 = vdupq_n_u16(0U);
          for (std::size_t word = 0U; word + 2U <= Width; word += 2U) {
            acc16 = vpadalq_u8(
                acc16, vcntq_u8(vreinterpretq_u8_u64(
                           veorq_u64(vld1q_u64(acc + word), vld1q_u64(at + word)))));
          }
          if constexpr (Width % 2U != 0U) {
            constexpr std::size_t kTail = Width - 1U;
            const uint8x8_t tail = vcnt_u8(vreinterpret_u8_u64(
                veor_u64(vld1_u64(acc + kTail), vld1_u64(at + kTail))));
            acc16 = vpadalq_u8(acc16, vcombine_u8(tail, zero8));
          }
          c[row] = acc16;
        }
      }
      const uint16x8_t under = vcltq_u16(reduce_eight_row_u16_neon(c), vcap16);
      if (__builtin_expect(vmaxvq_u16(under) != 0U, 0)) {
        std::uint16_t lanes[8];
        vst1q_u16(lanes, under);
        for (std::size_t lane = 0U; lane < 8U; ++lane) {
          if (lanes[lane] != 0U) on_hit(offset + lane);
        }
      }
    }
    for (; offset < count; ++offset) {
      const int weight = count_capped_neon_op<NeonReadOp::XorRead>(
          acc, rows + offset * Width, Width, cap);
      if (__builtin_expect(weight < cap, 0)) {
        on_hit(offset);
      }
    }
    return;
  }
#else
  if constexpr (Width == 1U) {
    const uint64x2_t vacc = vdupq_n_u64(acc[0]);
    std::size_t offset = 0U;
    for (; offset + 2U <= count; offset += 2U) {
      const uint8x16_t cnt = vcntq_u8(vreinterpretq_u8_u64(
          veorq_u64(vacc, vld1q_u64(rows + offset))));
#if defined(__aarch64__)
      const int w0 = static_cast<int>(vaddv_u8(vget_low_u8(cnt)));
      const int w1 = static_cast<int>(vaddv_u8(vget_high_u8(cnt)));
#else
      const uint64x2_t wpair = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(cnt)));
      const int w0 = static_cast<int>(vgetq_lane_u64(wpair, 0));
      const int w1 = static_cast<int>(vgetq_lane_u64(wpair, 1));
#endif
      if (__builtin_expect(w0 < cap, 0)) on_hit(offset);
      if (__builtin_expect(w1 < cap, 0)) on_hit(offset + 1U);
    }
    if (offset < count) {
      const uint8x16_t cnt = vcntq_u8(vreinterpretq_u8_u64(
          veorq_u64(vacc, vdupq_n_u64(rows[offset]))));
#if defined(__aarch64__)
      const int w0 = static_cast<int>(vaddv_u8(vget_low_u8(cnt)));
#else
      const uint64x2_t wpair = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(cnt)));
      const int w0 = static_cast<int>(vgetq_lane_u64(wpair, 0));
#endif
      if (__builtin_expect(w0 < cap, 0)) on_hit(offset);
    }
    return;
  }
#endif
  for (std::size_t offset = 0U; offset < count; ++offset) {
    const int weight =
        count_capped_neon_op<NeonReadOp::XorRead>(acc, rows + offset * Width, Width, cap);
    if (__builtin_expect(weight < cap, 0)) {
      on_hit(offset);
    }
  }
}

template <std::size_t HalfWidth, class HitFn>
static inline void for_each_pauli_xor_popcount_below_cap_neon(
    const std::uint64_t *acc, const std::uint64_t *rows, std::size_t count,
    int cap, HitFn &&on_hit) {
  if (cap <= 0 || count == 0U) return;
  if (static_cast<std::size_t>(cap) > HalfWidth * 64U) {
    for (std::size_t offset = 0U; offset < count; ++offset) {
      on_hit(offset);
    }
    return;
  }
  constexpr std::size_t kStride = 2U * HalfWidth;
#if defined(AUTKIT_SIMD_AARCH64_NEON_FULL)
  std::size_t offset = 0U;
  if constexpr (HalfWidth == 1U) {
    const uint64x2_t vx = vdupq_n_u64(acc[0]);
    const uint64x2_t vz = vdupq_n_u64(acc[1]);
    const uint8x16_t vcap = vdupq_n_u8(static_cast<std::uint8_t>(cap));
    for (; offset + 16U <= count; offset += 16U) {
      uint8x16_t counts[8];
      for (int pair = 0; pair < 8; ++pair) {
        const uint64x2x2_t xz =
            vld2q_u64(rows + 2U * (offset + 2U * static_cast<std::size_t>(pair)));
        const uint64x2_t joined =
            vorrq_u64(veorq_u64(xz.val[0], vx), veorq_u64(xz.val[1], vz));
        counts[pair] = vcntq_u8(vreinterpretq_u8_u64(joined));
      }
      const uint8x16_t under = vcltq_u8(reduce_two_row_u8_neon(counts), vcap);
      if (__builtin_expect(vmaxvq_u8(under) != 0U, 0)) {
        std::uint8_t lanes[16];
        vst1q_u8(lanes, under);
        for (std::size_t lane = 0U; lane < 16U; ++lane) {
          if (lanes[lane] != 0U) on_hit(offset + lane);
        }
      }
    }
    for (; offset + 2U <= count; offset += 2U) {
      const uint64x2x2_t xz = vld2q_u64(rows + 2U * offset);
      const uint8x16_t cnt = vcntq_u8(vreinterpretq_u8_u64(
          vorrq_u64(veorq_u64(xz.val[0], vx), veorq_u64(xz.val[1], vz))));
      const int w0 = static_cast<int>(vaddv_u8(vget_low_u8(cnt)));
      const int w1 = static_cast<int>(vaddv_u8(vget_high_u8(cnt)));
      if (__builtin_expect(w0 < cap, 0)) on_hit(offset);
      if (__builtin_expect(w1 < cap, 0)) on_hit(offset + 1U);
    }
    if (offset < count) {
      const uint64x2_t diff = veorq_u64(vld1q_u64(acc), vld1q_u64(rows + 2U * offset));
      const uint64x1_t sup = vorr_u64(vget_low_u64(diff), vget_high_u64(diff));
      const int w0 = static_cast<int>(vaddv_u8(vcnt_u8(vreinterpret_u8_u64(sup))));
      if (__builtin_expect(w0 < cap, 0)) on_hit(offset);
    }
    return;
  } else if constexpr (HalfWidth >= 2U && HalfWidth <= 1023U) {
    const uint16x8_t vcap16 = vdupq_n_u16(static_cast<std::uint16_t>(cap));
    const uint8x8_t zero8 = vdup_n_u8(0U);
    for (; offset + 8U <= count; offset += 8U) {
      uint16x8_t c[8];
      for (int row = 0; row < 8; ++row) {
        const std::uint64_t *at =
            rows + kStride * (offset + static_cast<std::size_t>(row));
        if constexpr (HalfWidth <= 8U) {
          uint8x16_t bytes = vdupq_n_u8(0U);
          for (std::size_t word = 0U; word + 2U <= HalfWidth; word += 2U) {
            const uint64x2_t joined = vorrq_u64(
                veorq_u64(vld1q_u64(acc + word), vld1q_u64(at + word)),
                veorq_u64(vld1q_u64(acc + HalfWidth + word),
                          vld1q_u64(at + HalfWidth + word)));
            bytes = vaddq_u8(bytes, vcntq_u8(vreinterpretq_u8_u64(joined)));
          }
          if constexpr (HalfWidth % 2U != 0U) {
            constexpr std::size_t kTail = HalfWidth - 1U;
            const uint64x1_t tail = vorr_u64(
                veor_u64(vld1_u64(acc + kTail), vld1_u64(at + kTail)),
                veor_u64(vld1_u64(acc + HalfWidth + kTail),
                         vld1_u64(at + HalfWidth + kTail)));
            bytes = vaddq_u8(bytes,
                             vcombine_u8(vcnt_u8(vreinterpret_u8_u64(tail)), zero8));
          }
          c[row] = vpaddlq_u8(bytes);
        } else {
          uint16x8_t acc16 = vdupq_n_u16(0U);
          for (std::size_t word = 0U; word + 2U <= HalfWidth; word += 2U) {
            const uint64x2_t joined = vorrq_u64(
                veorq_u64(vld1q_u64(acc + word), vld1q_u64(at + word)),
                veorq_u64(vld1q_u64(acc + HalfWidth + word),
                          vld1q_u64(at + HalfWidth + word)));
            acc16 = vpadalq_u8(acc16, vcntq_u8(vreinterpretq_u8_u64(joined)));
          }
          if constexpr (HalfWidth % 2U != 0U) {
            constexpr std::size_t kTail = HalfWidth - 1U;
            const uint64x1_t tail = vorr_u64(
                veor_u64(vld1_u64(acc + kTail), vld1_u64(at + kTail)),
                veor_u64(vld1_u64(acc + HalfWidth + kTail),
                         vld1_u64(at + HalfWidth + kTail)));
            acc16 = vpadalq_u8(acc16,
                               vcombine_u8(vcnt_u8(vreinterpret_u8_u64(tail)), zero8));
          }
          c[row] = acc16;
        }
      }
      const uint16x8_t under = vcltq_u16(reduce_eight_row_u16_neon(c), vcap16);
      if (__builtin_expect(vmaxvq_u16(under) != 0U, 0)) {
        std::uint16_t lanes[8];
        vst1q_u16(lanes, under);
        for (std::size_t lane = 0U; lane < 8U; ++lane) {
          if (lanes[lane] != 0U) on_hit(offset + lane);
        }
      }
    }
    for (; offset < count; ++offset) {
      const std::uint64_t *row = rows + offset * kStride;
      const int weight = count_capped_neon_op<NeonReadOp::PauliXor>(
          acc, row, HalfWidth, cap, acc + HalfWidth, row + HalfWidth);
      if (__builtin_expect(weight < cap, 0)) {
        on_hit(offset);
      }
    }
    return;
  }
#endif
  for (std::size_t offset = 0U; offset < count; ++offset) {
    const std::uint64_t *row = rows + offset * kStride;
    const int weight = count_capped_neon_op<NeonReadOp::PauliXor>(
        acc, row, HalfWidth, cap, acc + HalfWidth, row + HalfWidth);
    if (__builtin_expect(weight < cap, 0)) {
      on_hit(offset);
    }
  }
}

}  // namespace packed_popcount
#endif
