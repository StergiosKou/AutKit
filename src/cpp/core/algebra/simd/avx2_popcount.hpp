// Packed population counts: AVX2 implementation.
#pragma once

#include <cstddef>
#include <cstdint>
#include "cpu_features.hpp"
#include "scalar_popcount.hpp"

namespace packed_popcount {

#if defined(AUTKIT_SIMD_HAS_AVX2)
// Nibble population counts, duplicated across both 128-bit lanes because
// `vpshufb` shuffles within lanes.
AUTKIT_AVX2_TARGET static inline __m256i nibble_count_table() {
  return _mm256_setr_epi8(
      0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
      0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
}

// Per-byte population counts of `value`. Each byte of the result is at most 8.
AUTKIT_AVX2_TARGET static inline __m256i byte_counts_avx2(
    __m256i value, __m256i table, __m256i low_nibble_mask) {
  const __m256i low = _mm256_and_si256(value, low_nibble_mask);
  const __m256i high =
      _mm256_and_si256(_mm256_srli_epi16(value, 4), low_nibble_mask);
  return _mm256_add_epi8(_mm256_shuffle_epi8(table, low),
                         _mm256_shuffle_epi8(table, high));
}

// Sum the four 64-bit lanes. The fold stays in registers -- an `alignas(32)`
// spill slot would force every caller, including the short rows that never
// reach this kernel, to realign the stack -- and reads back the low 32 bits,
// which is exact because the callers' `int` accumulator already bounds the
// total. `_mm_extract_epi64` is avoided because it is x86-64 only.
AUTKIT_AVX2_TARGET static inline int reduce_lanes_avx2(
    __m256i accumulator) {
  const __m128i folded =
      _mm_add_epi64(_mm256_castsi256_si128(accumulator),
                    _mm256_extracti128_si256(accumulator, 1));
  return _mm_cvtsi128_si32(
      _mm_add_epi64(folded, _mm_unpackhi_epi64(folded, folded)));
}

enum class Avx2ReadOp : std::uint8_t { Single = 0, Or = 1, Xor = 2, PauliXor = 3, And = 4 };

template <Avx2ReadOp Op>
AUTKIT_AVX2_TARGET static inline __m256i load_read_avx2(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t index,
    const std::uint64_t *za = nullptr, const std::uint64_t *zb = nullptr) {
  const __m256i va =
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + index));
  if constexpr (Op == Avx2ReadOp::Or) {
    return _mm256_or_si256(
        va, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + index)));
  } else if constexpr (Op == Avx2ReadOp::And) {
    return _mm256_and_si256(
        va, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + index)));
  } else if constexpr (Op == Avx2ReadOp::Xor) {
    return _mm256_xor_si256(
        va, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + index)));
  } else if constexpr (Op == Avx2ReadOp::PauliXor) {
    const __m256i dx = _mm256_xor_si256(
        va, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + index)));
    const __m256i dz = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(za + index)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(zb + index)));
    return _mm256_or_si256(dx, dz);
  }
  return va;
}

// Up to 16 byte-count vectors (64 words, max byte sum 16 * 8 = 128 <= 255)
// accumulate in uint8 lanes before a single `vpsadbw` fold into uint64 lanes.
template <Avx2ReadOp Op>
AUTKIT_AVX2_TARGET static inline int count_read_avx2(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words,
    const std::uint64_t *za = nullptr, const std::uint64_t *zb = nullptr) {
  const __m256i table = nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  __m256i accumulator = zero;
  std::size_t index = 0U;
  for (; index + 64U <= words; index += 64U) {
    __m256i local0 = zero;
    __m256i local1 = zero;
    for (std::size_t step = 0U; step < 64U; step += 16U) {
      const std::size_t off = index + step;
      const __m256i c0 = byte_counts_avx2(
          load_read_avx2<Op>(a, b, off, za, zb), table, low_nibble_mask);
      const __m256i c1 = byte_counts_avx2(
          load_read_avx2<Op>(a, b, off + 4U, za, zb), table, low_nibble_mask);
      const __m256i c2 = byte_counts_avx2(
          load_read_avx2<Op>(a, b, off + 8U, za, zb), table, low_nibble_mask);
      const __m256i c3 = byte_counts_avx2(
          load_read_avx2<Op>(a, b, off + 12U, za, zb), table, low_nibble_mask);
      local0 = _mm256_add_epi8(local0, _mm256_add_epi8(c0, c1));
      local1 = _mm256_add_epi8(local1, _mm256_add_epi8(c2, c3));
    }
    accumulator = _mm256_add_epi64(
        accumulator, _mm256_sad_epu8(_mm256_add_epi8(local0, local1), zero));
  }
  if (index + 4U <= words) {
    __m256i tail_counts = zero;
    for (; index + 4U <= words; index += 4U) {
      tail_counts = _mm256_add_epi8(
          tail_counts,
          byte_counts_avx2(load_read_avx2<Op>(a, b, index, za, zb), table,
                           low_nibble_mask));
    }
    accumulator =
        _mm256_add_epi64(accumulator, _mm256_sad_epu8(tail_counts, zero));
  }
  int out = reduce_lanes_avx2(accumulator);
  for (; index < words; ++index) {
    std::uint64_t value = a[index];
    if constexpr (Op == Avx2ReadOp::Or) {
      value |= b[index];
    } else if constexpr (Op == Avx2ReadOp::And) {
      value &= b[index];
    } else if constexpr (Op == Avx2ReadOp::Xor) {
      value ^= b[index];
    } else if constexpr (Op == Avx2ReadOp::PauliXor) {
      value = (value ^ b[index]) | (za[index] ^ zb[index]);
    }
    out += popcount64(value);
  }
  return out;
}

AUTKIT_AVX2_TARGET static inline int popcount_avx2(const std::uint64_t *row,
                                                   std::size_t words) {
  return count_read_avx2<Avx2ReadOp::Single>(row, nullptr, words);
}

AUTKIT_AVX2_TARGET static inline int or_popcount_avx2(const std::uint64_t *a,
                                                      const std::uint64_t *b,
                                                      std::size_t words) {
  return count_read_avx2<Avx2ReadOp::Or>(a, b, words);
}

AUTKIT_AVX2_TARGET static inline int and_popcount_avx2(const std::uint64_t *a,
                                                       const std::uint64_t *b,
                                                       std::size_t words) {
  return count_read_avx2<Avx2ReadOp::And>(a, b, words);
}

AUTKIT_AVX2_TARGET static inline int pauli_xor_popcount_avx2(
    const std::uint64_t *xa, const std::uint64_t *za,
    const std::uint64_t *xb, const std::uint64_t *zb, std::size_t words) {
  return count_read_avx2<Avx2ReadOp::PauliXor>(xa, xb, words, za, zb);
}

AUTKIT_AVX2_TARGET static inline int xor_popcount_avx2(
    std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
  const __m256i table = nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  __m256i accumulator = zero;
  std::size_t index = 0U;
  for (; index + 64U <= words; index += 64U) {
    __m256i local0 = zero;
    __m256i local1 = zero;
    for (std::size_t step = 0U; step < 64U; step += 8U) {
      std::uint64_t *d = dst + index + step;
      const std::uint64_t *s = src + index + step;
      const __m256i v0 = _mm256_xor_si256(
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d)),
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s)));
      const __m256i v1 = _mm256_xor_si256(
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + 4U)),
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + 4U)));
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(d), v0);
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 4U), v1);
      local0 = _mm256_add_epi8(local0,
                               byte_counts_avx2(v0, table, low_nibble_mask));
      local1 = _mm256_add_epi8(local1,
                               byte_counts_avx2(v1, table, low_nibble_mask));
    }
    accumulator = _mm256_add_epi64(
        accumulator, _mm256_sad_epu8(_mm256_add_epi8(local0, local1), zero));
  }
  if (index + 4U <= words) {
    __m256i tail_counts = zero;
    for (; index + 4U <= words; index += 4U) {
      const __m256i value = _mm256_xor_si256(
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + index)),
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + index)));
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + index), value);
      tail_counts = _mm256_add_epi8(
          tail_counts, byte_counts_avx2(value, table, low_nibble_mask));
    }
    accumulator =
        _mm256_add_epi64(accumulator, _mm256_sad_epu8(tail_counts, zero));
  }
  int out = reduce_lanes_avx2(accumulator);
  for (; index < words; ++index) {
    const std::uint64_t value = dst[index] ^ src[index];
    dst[index] = value;
    out += popcount64(value);
  }
  return out;
}

// Capped weight of `a`, `a | b`, `a ^ b`, or `(xa ^ xb) | (za ^ zb)` under the
// exact per-word partial-sum contract (see popcount_capped_scalar).
template <Avx2ReadOp Op>
AUTKIT_AVX2_TARGET static inline int count_capped_avx2_op(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words,
    int cap, const std::uint64_t *za = nullptr,
    const std::uint64_t *zb = nullptr) {
  if (cap > 0 && words <= static_cast<std::size_t>((cap - 1) / 64)) {
    return count_read_avx2<Op>(a, b, words, za, zb);
  }
  const __m256i table = nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  int out = 0;
  std::size_t index = 0U;
  for (; index + 16U <= words && out < cap && cap - out > 1024; index += 16U) {
    const __m256i c0 = byte_counts_avx2(
        load_read_avx2<Op>(a, b, index, za, zb), table, low_nibble_mask);
    const __m256i c1 = byte_counts_avx2(
        load_read_avx2<Op>(a, b, index + 4U, za, zb), table, low_nibble_mask);
    const __m256i c2 = byte_counts_avx2(
        load_read_avx2<Op>(a, b, index + 8U, za, zb), table, low_nibble_mask);
    const __m256i c3 = byte_counts_avx2(
        load_read_avx2<Op>(a, b, index + 12U, za, zb), table, low_nibble_mask);
    const __m256i sad = _mm256_sad_epu8(
        _mm256_add_epi8(_mm256_add_epi8(c0, c1), _mm256_add_epi8(c2, c3)), zero);
    out += reduce_lanes_avx2(sad);
  }
  for (; index + 4U <= words; index += 4U) {
    const __m256i value = load_read_avx2<Op>(a, b, index, za, zb);
    const __m256i sad =
        _mm256_sad_epu8(byte_counts_avx2(value, table, low_nibble_mask), zero);
    const int total4 = reduce_lanes_avx2(sad);
    if (out < cap && total4 < cap - out) {
      out += total4;
      continue;
    }
    const __m128i lo = _mm256_castsi256_si128(sad);
    out += _mm_cvtsi128_si32(lo);
    if (out >= cap) return out;
    out += _mm_cvtsi128_si32(_mm_unpackhi_epi64(lo, lo));
    if (out >= cap) return out;
    const __m128i hi = _mm256_extracti128_si256(sad, 1);
    out += _mm_cvtsi128_si32(hi);
    if (out >= cap) return out;
    out += _mm_cvtsi128_si32(_mm_unpackhi_epi64(hi, hi));
    if (out >= cap) return out;
  }
  for (; index < words; ++index) {
    std::uint64_t value = a[index];
    if constexpr (Op == Avx2ReadOp::Or) {
      value |= b[index];
    } else if constexpr (Op == Avx2ReadOp::And) {
      value &= b[index];
    } else if constexpr (Op == Avx2ReadOp::Xor) {
      value ^= b[index];
    } else if constexpr (Op == Avx2ReadOp::PauliXor) {
      value = (value ^ b[index]) | (za[index] ^ zb[index]);
    }
    out += popcount64(value);
    if (out >= cap) return out;
  }
  return out;
}

template <bool Xor>
AUTKIT_AVX2_TARGET static inline int count_capped_avx2(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words,
    int cap) {
  return count_capped_avx2_op<Xor ? Avx2ReadOp::Xor : Avx2ReadOp::Single>(
      a, b, words, cap);
}

// Gather 4 strided 64-bit words `p[0]`, `p[stride]`, `p[2*stride]`,
// `p[3*stride]` into an AVX2 vector using XMM vector loads (avoids the
// 4x64->256 store-to-load-forwarding stall of `_mm256_setr_epi64x`).
AUTKIT_AVX2_TARGET static inline __m256i load_strided4_avx2(
    const std::uint64_t *p, std::size_t stride) {
  const __m128i lo = _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)),
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + stride)));
  const __m128i hi = _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 2U * stride)),
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 3U * stride)));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Pack two 128-bit (2-word) slices `q0[0..1]` and `q1[0..1]` into `[q0, q1]`.
AUTKIT_AVX2_TARGET static inline __m256i load_pair2_avx2(
    const std::uint64_t *q0, const std::uint64_t *q1) {
  return _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(q0))),
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(q1)), 1);
}

// Broadcast a 128-bit (2-word) pair `acc_pair[0..1]` to both 128-bit lanes.
AUTKIT_AVX2_TARGET static inline __m256i bcast_pair_avx2(
    const std::uint64_t *acc_pair) {
  const __m128i a =
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(acc_pair));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(a), a, 1);
}

// Fold byte popcounts of two 2-word row pairs `b01 = [r0_w0, r0_w1, r1_w0, r1_w1]`
// and `b23 = [r2_w0, r2_w1, r3_w0, r3_w1]` into per-row 64-bit byte-count lanes
// `[r0, r1, r2, r3]` so a single `vpsadbw` can sum all words at the end.
AUTKIT_AVX2_TARGET static inline __m256i fold2x4_bytes_avx2(__m256i b01,
                                                            __m256i b23) {
  const __m256i u = _mm256_add_epi8(_mm256_unpacklo_epi64(b01, b23),
                                    _mm256_unpackhi_epi64(b01, b23));
  return _mm256_permute4x64_epi64(u, 0xD8);
}

// Fold byte popcounts of four 4-word row slices `b0..b3` into per-row 64-bit
// byte-count lanes `[r0, r1, r2, r3]`.
AUTKIT_AVX2_TARGET static inline __m256i fold4x4_bytes_avx2(
    __m256i b0, __m256i b1, __m256i b2, __m256i b3) {
  const __m256i u01 = _mm256_add_epi8(_mm256_unpacklo_epi64(b0, b1),
                                      _mm256_unpackhi_epi64(b0, b1));
  const __m256i u23 = _mm256_add_epi8(_mm256_unpacklo_epi64(b2, b3),
                                      _mm256_unpackhi_epi64(b2, b3));
  return _mm256_add_epi8(_mm256_permute2x128_si256(u01, u23, 0x20),
                         _mm256_permute2x128_si256(u01, u23, 0x31));
}

template <std::size_t Width>
AUTKIT_AVX2_TARGET static inline __m256i row_lo_bytes_avx2(
    const std::uint64_t *q, __m256i vacc0, __m256i vacc1, __m256i table,
    __m256i low_nibble_mask) {
  (void)vacc1;
  __m256i b = byte_counts_avx2(
      _mm256_xor_si256(
          vacc0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q))),
      table, low_nibble_mask);
  if constexpr (Width == 8U) {
    b = _mm256_add_epi8(
        b,
        byte_counts_avx2(
            _mm256_xor_si256(
                vacc1,
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 4U))),
            table, low_nibble_mask));
  }
  return b;
}

template <std::size_t HalfWidth>
AUTKIT_AVX2_TARGET static inline __m256i pauli_row_lo_bytes_avx2(
    const std::uint64_t *q, __m256i vax0, __m256i vaz0, __m256i vax1,
    __m256i vaz1, __m256i table, __m256i low_nibble_mask) {
  (void)vax1;
  (void)vaz1;
  const __m256i p0 = _mm256_or_si256(
      _mm256_xor_si256(
          vax0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q))),
      _mm256_xor_si256(
          vaz0, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(q + HalfWidth))));
  __m256i b = byte_counts_avx2(p0, table, low_nibble_mask);
  if constexpr (HalfWidth == 8U) {
    const __m256i p1 = _mm256_or_si256(
        _mm256_xor_si256(
            vax1,
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 4U))),
        _mm256_xor_si256(
            vaz1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                      q + HalfWidth + 4U))));
    b = _mm256_add_epi8(b, byte_counts_avx2(p1, table, low_nibble_mask));
  }
  return b;
}

// Compute four 64-bit Hamming weights `[w0, w1, w2, w3]` for `acc ^ rows[0..3]`
// (`Width` in 1..8). Constants `c0, c1, c2` are preloaded outside the loop.
template <std::size_t Width>
AUTKIT_AVX2_TARGET static inline __m256i xor_weights4_avx2(
    const std::uint64_t *p, __m256i c0, __m256i c1, __m256i c2, __m256i table,
    __m256i low_nibble_mask, __m256i zero) {
  (void)c1;
  (void)c2;
  if constexpr (Width == 1U) {
    const __m256i v = _mm256_xor_si256(
        c0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
    return _mm256_sad_epu8(byte_counts_avx2(v, table, low_nibble_mask), zero);
  } else if constexpr (Width == 2U || Width == 3U) {
    const __m256i r01 =
        Width == 2U
            ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))
            : load_pair2_avx2(p, p + 3U);
    const __m256i r23 =
        Width == 2U
            ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 4U))
            : load_pair2_avx2(p + 6U, p + 9U);
    const __m256i b01 =
        byte_counts_avx2(_mm256_xor_si256(c0, r01), table, low_nibble_mask);
    const __m256i b23 =
        byte_counts_avx2(_mm256_xor_si256(c0, r23), table, low_nibble_mask);
    __m256i bytes = fold2x4_bytes_avx2(b01, b23);
    if constexpr (Width == 3U) {
      const __m256i col2 = load_strided4_avx2(p + 2U, 3U);
      bytes = _mm256_add_epi8(
          bytes,
          byte_counts_avx2(_mm256_xor_si256(col2, c1), table, low_nibble_mask));
    }
    return _mm256_sad_epu8(bytes, zero);
  } else {
    __m256i bytes = fold4x4_bytes_avx2(
        row_lo_bytes_avx2<Width>(p, c0, c1, table, low_nibble_mask),
        row_lo_bytes_avx2<Width>(p + Width, c0, c1, table, low_nibble_mask),
        row_lo_bytes_avx2<Width>(p + 2U * Width, c0, c1, table,
                                 low_nibble_mask),
        row_lo_bytes_avx2<Width>(p + 3U * Width, c0, c1, table,
                                 low_nibble_mask));
    if constexpr (Width == 6U || Width == 7U) {
      const __m256i r01 = load_pair2_avx2(p + 4U, p + Width + 4U);
      const __m256i r23 =
          load_pair2_avx2(p + 2U * Width + 4U, p + 3U * Width + 4U);
      const __m256i b01 =
          byte_counts_avx2(_mm256_xor_si256(c1, r01), table, low_nibble_mask);
      const __m256i b23 =
          byte_counts_avx2(_mm256_xor_si256(c1, r23), table, low_nibble_mask);
      bytes = _mm256_add_epi8(bytes, fold2x4_bytes_avx2(b01, b23));
    }
    if constexpr (Width == 5U || Width == 7U) {
      const __m256i col = load_strided4_avx2(p + (Width - 1U), Width);
      bytes = _mm256_add_epi8(
          bytes,
          byte_counts_avx2(_mm256_xor_si256(col, c2), table, low_nibble_mask));
    }
    return _mm256_sad_epu8(bytes, zero);
  }
}

// Compute four 64-bit Pauli weights `[w0, w1, w2, w3]` for rows of X and Z
// halves of `HalfWidth` words each (stride `2 * HalfWidth`, `HalfWidth` 1..8).
template <std::size_t HalfWidth>
AUTKIT_AVX2_TARGET static inline __m256i pauli_xor_weights4_avx2(
    const std::uint64_t *p, __m256i ax0, __m256i az0, __m256i ax1, __m256i az1,
    __m256i ax2, __m256i az2, __m256i table, __m256i low_nibble_mask,
    __m256i zero) {
  (void)az0;
  (void)ax1;
  (void)az1;
  (void)ax2;
  (void)az2;
  constexpr std::size_t kStride = 2U * HalfWidth;
  if constexpr (HalfWidth == 1U) {
    const __m256i d01 = _mm256_xor_si256(
        ax0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
    const __m256i d23 = _mm256_xor_si256(
        ax0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 4U)));
    const __m256i joined = _mm256_permute4x64_epi64(
        _mm256_or_si256(_mm256_unpacklo_epi64(d01, d23),
                        _mm256_unpackhi_epi64(d01, d23)),
        0xD8);
    return _mm256_sad_epu8(byte_counts_avx2(joined, table, low_nibble_mask),
                           zero);
  } else if constexpr (HalfWidth == 2U) {
    const __m256i d0 = _mm256_xor_si256(
        ax0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
    const __m256i d1 = _mm256_xor_si256(
        ax0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 4U)));
    const __m256i d2 = _mm256_xor_si256(
        ax0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 8U)));
    const __m256i d3 = _mm256_xor_si256(
        ax0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 12U)));
    const __m256i p01 = _mm256_or_si256(_mm256_permute2x128_si256(d0, d1, 0x20),
                                        _mm256_permute2x128_si256(d0, d1, 0x31));
    const __m256i p23 = _mm256_or_si256(_mm256_permute2x128_si256(d2, d3, 0x20),
                                        _mm256_permute2x128_si256(d2, d3, 0x31));
    return _mm256_sad_epu8(
        fold2x4_bytes_avx2(byte_counts_avx2(p01, table, low_nibble_mask),
                           byte_counts_avx2(p23, table, low_nibble_mask)),
        zero);
  } else if constexpr (HalfWidth == 3U) {
    const __m256i p01 = _mm256_or_si256(
        _mm256_xor_si256(ax0, load_pair2_avx2(p, p + 6U)),
        _mm256_xor_si256(az0, load_pair2_avx2(p + 3U, p + 9U)));
    const __m256i p23 = _mm256_or_si256(
        _mm256_xor_si256(ax0, load_pair2_avx2(p + 12U, p + 18U)),
        _mm256_xor_si256(az0, load_pair2_avx2(p + 15U, p + 21U)));
    __m256i bytes =
        fold2x4_bytes_avx2(byte_counts_avx2(p01, table, low_nibble_mask),
                           byte_counts_avx2(p23, table, low_nibble_mask));
    const __m256i p_hi = _mm256_or_si256(
        _mm256_xor_si256(ax1, load_strided4_avx2(p + 2U, 6U)),
        _mm256_xor_si256(az1, load_strided4_avx2(p + 5U, 6U)));
    bytes =
        _mm256_add_epi8(bytes, byte_counts_avx2(p_hi, table, low_nibble_mask));
    return _mm256_sad_epu8(bytes, zero);
  } else {
    __m256i bytes = fold4x4_bytes_avx2(
        pauli_row_lo_bytes_avx2<HalfWidth>(p, ax0, az0, ax1, az1, table,
                                           low_nibble_mask),
        pauli_row_lo_bytes_avx2<HalfWidth>(p + kStride, ax0, az0, ax1, az1,
                                           table, low_nibble_mask),
        pauli_row_lo_bytes_avx2<HalfWidth>(p + 2U * kStride, ax0, az0, ax1, az1,
                                           table, low_nibble_mask),
        pauli_row_lo_bytes_avx2<HalfWidth>(p + 3U * kStride, ax0, az0, ax1, az1,
                                           table, low_nibble_mask));
    if constexpr (HalfWidth == 6U || HalfWidth == 7U) {
      const __m256i p01 = _mm256_or_si256(
          _mm256_xor_si256(ax1, load_pair2_avx2(p + 4U, p + kStride + 4U)),
          _mm256_xor_si256(az1, load_pair2_avx2(p + HalfWidth + 4U,
                                                p + kStride + HalfWidth + 4U)));
      const __m256i p23 = _mm256_or_si256(
          _mm256_xor_si256(
              ax1, load_pair2_avx2(p + 2U * kStride + 4U, p + 3U * kStride + 4U)),
          _mm256_xor_si256(
              az1, load_pair2_avx2(p + 2U * kStride + HalfWidth + 4U,
                                   p + 3U * kStride + HalfWidth + 4U)));
      bytes = _mm256_add_epi8(
          bytes,
          fold2x4_bytes_avx2(byte_counts_avx2(p01, table, low_nibble_mask),
                             byte_counts_avx2(p23, table, low_nibble_mask)));
    }
    if constexpr (HalfWidth == 5U || HalfWidth == 7U) {
      constexpr std::size_t kLast = HalfWidth - 1U;
      const __m256i p_last = _mm256_or_si256(
          _mm256_xor_si256(ax2, load_strided4_avx2(p + kLast, kStride)),
          _mm256_xor_si256(az2,
                           load_strided4_avx2(p + HalfWidth + kLast, kStride)));
      bytes = _mm256_add_epi8(
          bytes, byte_counts_avx2(p_last, table, low_nibble_mask));
    }
    return _mm256_sad_epu8(bytes, zero);
  }
}

template <std::size_t Width>
AUTKIT_AVX2_TARGET static inline void preload_xor_acc_avx2(
    const std::uint64_t *acc, __m256i zero, __m256i &c0, __m256i &c1,
    __m256i &c2) {
  c0 = zero;
  c1 = zero;
  c2 = zero;
  if constexpr (Width == 1U) {
    c0 = _mm256_set1_epi64x(static_cast<long long>(acc[0]));
  } else if constexpr (Width == 2U || Width == 3U) {
    c0 = bcast_pair_avx2(acc);
    if constexpr (Width == 3U) {
      c1 = _mm256_set1_epi64x(static_cast<long long>(acc[2]));
    }
  } else if constexpr (Width >= 4U && Width <= 8U) {
    c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc));
    if constexpr (Width == 8U) {
      c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + 4U));
    } else if constexpr (Width >= 6U) {
      c1 = bcast_pair_avx2(acc + 4U);
    }
    if constexpr (Width == 5U || Width == 7U) {
      c2 = _mm256_set1_epi64x(static_cast<long long>(acc[Width - 1U]));
    }
  }
}

template <std::size_t HalfWidth>
AUTKIT_AVX2_TARGET static inline void preload_pauli_acc_avx2(
    const std::uint64_t *acc, __m256i zero, __m256i &ax0, __m256i &az0,
    __m256i &ax1, __m256i &az1, __m256i &ax2, __m256i &az2) {
  ax0 = az0 = ax1 = az1 = ax2 = az2 = zero;
  if constexpr (HalfWidth == 1U) {
    ax0 = bcast_pair_avx2(acc);
  } else if constexpr (HalfWidth == 2U) {
    ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc));
  } else if constexpr (HalfWidth == 3U) {
    ax0 = bcast_pair_avx2(acc);
    az0 = bcast_pair_avx2(acc + 3U);
    ax1 = _mm256_set1_epi64x(static_cast<long long>(acc[2]));
    az1 = _mm256_set1_epi64x(static_cast<long long>(acc[5]));
  } else if constexpr (HalfWidth >= 4U && HalfWidth <= 8U) {
    ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc));
    az0 = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(acc + HalfWidth));
    if constexpr (HalfWidth == 8U) {
      ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + 4U));
      az1 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(acc + HalfWidth + 4U));
    } else if constexpr (HalfWidth >= 6U) {
      ax1 = bcast_pair_avx2(acc + 4U);
      az1 = bcast_pair_avx2(acc + HalfWidth + 4U);
    }
    if constexpr (HalfWidth == 5U || HalfWidth == 7U) {
      ax2 = _mm256_set1_epi64x(static_cast<long long>(acc[HalfWidth - 1U]));
      az2 = _mm256_set1_epi64x(
          static_cast<long long>(acc[2U * HalfWidth - 1U]));
    }
  }
}

// Batch scan for BZ enumeration leaves and flat pair scans: invokes
// `on_hit(offset)` in strictly increasing order for every `offset` in
// `[0, count)` whose `Width`-word row has `popcount(acc ^ row) < cap`.
template <std::size_t Width, class HitFn>
AUTKIT_AVX2_TARGET static inline void for_each_xor_popcount_below_cap_avx2(
    const std::uint64_t *acc, const std::uint64_t *rows, std::size_t count,
    int cap, HitFn &&on_hit) {
  if (cap <= 0 || count == 0U) return;
  const __m256i table = nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vcap = _mm256_set1_epi64x(cap);
  std::size_t offset = 0U;
  if constexpr (Width >= 1U && Width <= 8U) {
    __m256i c0, c1, c2;
    preload_xor_acc_avx2<Width>(acc, zero, c0, c1, c2);
    for (; offset + 4U <= count; offset += 4U) {
      const __m256i w4 = xor_weights4_avx2<Width>(
          rows + offset * Width, c0, c1, c2, table, low_nibble_mask, zero);
      unsigned mask = static_cast<unsigned>(_mm256_movemask_pd(
          _mm256_castsi256_pd(_mm256_cmpgt_epi64(vcap, w4))));
      while (__builtin_expect(mask != 0U, 0)) {
        const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
        on_hit(offset + lane);
        mask &= mask - 1U;
      }
    }
  }
  for (; offset < count; ++offset) {
    int weight = 0;
    for (std::size_t word = 0U; word < Width; ++word) {
      weight += popcount64(acc[word] ^ rows[offset * Width + word]);
    }
    if (__builtin_expect(weight < cap, 0)) {
      on_hit(offset);
    }
  }
}

// Batch scan for Pauli-half `[X|Z]` rows of `HalfWidth` words per half
// (stride `2 * HalfWidth`): invokes `on_hit(offset)` in strictly increasing
// order for every row with `popcount((ax ^ rx) | (az ^ rz)) < cap`.
template <std::size_t HalfWidth, class HitFn>
AUTKIT_AVX2_TARGET static inline void
for_each_pauli_xor_popcount_below_cap_avx2(const std::uint64_t *acc,
                                           const std::uint64_t *rows,
                                           std::size_t count, int cap,
                                           HitFn &&on_hit) {
  if (cap <= 0 || count == 0U) return;
  constexpr std::size_t kStride = 2U * HalfWidth;
  const __m256i table = nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vcap = _mm256_set1_epi64x(cap);
  std::size_t offset = 0U;
  if constexpr (HalfWidth >= 1U && HalfWidth <= 8U) {
    __m256i ax0, az0, ax1, az1, ax2, az2;
    preload_pauli_acc_avx2<HalfWidth>(acc, zero, ax0, az0, ax1, az1, ax2, az2);
    for (; offset + 4U <= count; offset += 4U) {
      const __m256i w4 = pauli_xor_weights4_avx2<HalfWidth>(
          rows + offset * kStride, ax0, az0, ax1, az1, ax2, az2, table,
          low_nibble_mask, zero);
      unsigned mask = static_cast<unsigned>(_mm256_movemask_pd(
          _mm256_castsi256_pd(_mm256_cmpgt_epi64(vcap, w4))));
      while (__builtin_expect(mask != 0U, 0)) {
        const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
        on_hit(offset + lane);
        mask &= mask - 1U;
      }
    }
  }
  for (; offset < count; ++offset) {
    const std::uint64_t *row = rows + offset * kStride;
    int weight = 0;
    for (std::size_t word = 0U; word < HalfWidth; ++word) {
      weight += popcount64((acc[word] ^ row[word]) |
                           (acc[HalfWidth + word] ^ row[HalfWidth + word]));
    }
    if (__builtin_expect(weight < cap, 0)) {
      on_hit(offset);
    }
  }
}

// Accumulate exact weight histogram over `entries` contiguous table rows into
// 4 interleaved histogram copies (`histogram[copy * stride + weight]`), 4 rows
// at a time. Returns the next unprocessed entry index (`entries & ~3U`).
template <std::size_t Width, bool Pauli, bool DoCollect, class CollectFn>
AUTKIT_AVX2_TARGET static inline std::size_t accumulate_weight_histogram_avx2_impl(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, int base,
    std::uint64_t *histogram, std::size_t stride, int collect_weight,
    CollectFn &&on_collect) {
  constexpr std::size_t kStride = Pauli ? 2U * Width : Width;
  const __m256i table = nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  __m256i c0 = zero, c1 = zero, c2 = zero, c3 = zero, c4 = zero, c5 = zero;
  if constexpr (Pauli) {
    preload_pauli_acc_avx2<Width>(acc, zero, c0, c1, c2, c3, c4, c5);
  } else {
    preload_xor_acc_avx2<Width>(acc, zero, c0, c1, c2);
  }
  std::uint64_t *const h0 = histogram;
  std::uint64_t *const h1 = histogram + stride;
  std::uint64_t *const h2 = histogram + 2U * stride;
  std::uint64_t *const h3 = histogram + 3U * stride;
  std::size_t entry = 0U;
  for (; entry + 4U <= entries; entry += 4U) {
    const __m256i w4 =
        Pauli ? pauli_xor_weights4_avx2<Width>(table_rows + entry * kStride,
                                               c0, c1, c2, c3, c4, c5, table,
                                               low_nibble_mask, zero)
              : xor_weights4_avx2<Width>(table_rows + entry * kStride, c0, c1,
                                         c2, table, low_nibble_mask, zero);
    const __m128i lo = _mm256_castsi256_si128(w4);
    const __m128i hi = _mm256_extracti128_si256(w4, 1);
    int ws[4] = {
        _mm_cvtsi128_si32(lo),
        _mm_cvtsi128_si32(_mm_unpackhi_epi64(lo, lo)),
        _mm_cvtsi128_si32(hi),
        _mm_cvtsi128_si32(_mm_unpackhi_epi64(hi, hi)),
    };
    if constexpr (!Pauli) {
      ws[0] += base + static_cast<int>(message[entry]);
      ws[1] += base + static_cast<int>(message[entry + 1U]);
      ws[2] += base + static_cast<int>(message[entry + 2U]);
      ws[3] += base + static_cast<int>(message[entry + 3U]);
    }
    ++h0[static_cast<std::size_t>(ws[0])];
    ++h1[static_cast<std::size_t>(ws[1])];
    ++h2[static_cast<std::size_t>(ws[2])];
    ++h3[static_cast<std::size_t>(ws[3])];
    if constexpr (DoCollect) {
      for (std::size_t lane = 0U; lane < 4U; ++lane) {
        if (__builtin_expect(ws[lane] <= collect_weight && ws[lane] > 0, 0)) {
          on_collect(entry + lane, ws[lane]);
        }
      }
    }
  }
  return entry;
}

template <std::size_t Width, bool Pauli, class CollectFn>
AUTKIT_AVX2_TARGET static inline std::size_t accumulate_weight_histogram_avx2(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, int base,
    std::uint64_t *histogram, std::size_t stride, int collect_weight,
    bool do_collect, CollectFn &&on_collect) {
  return do_collect
             ? accumulate_weight_histogram_avx2_impl<Width, Pauli, true>(
                   acc, table_rows, message, entries, base, histogram, stride,
                   collect_weight, on_collect)
             : accumulate_weight_histogram_avx2_impl<Width, Pauli, false>(
                   acc, table_rows, message, entries, base, histogram, stride,
                   collect_weight, on_collect);
}

// Load `rem` (1..3) contiguous words from `p` into one `__m256i` with all upper
// unused lanes zeroed.
AUTKIT_AVX2_TARGET static inline __m256i load_tail1to3_avx2(
    const std::uint64_t *p, std::size_t rem, __m256i zero) {
  if (rem == 1U) {
    return _mm256_inserti128_si256(
        zero, _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), 0);
  }
  const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
  if (rem == 2U) {
    return _mm256_inserti128_si256(zero, lo, 0);
  }
  const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 2U));
  return _mm256_inserti128_si256(_mm256_inserti128_si256(zero, lo, 0), hi, 1);
}

// Wide (`block_words > 8`) histogram accumulation over 64-row batches, tiling
// across 8-word chunks (plus 1..7-word tail) using 4-row AVX2 byte-popcount +
// `vpsadbw` reductions into per-row `totals[64]`.
template <bool Pauli, bool DoCollect, class CollectFn>
AUTKIT_AVX2_TARGET static inline std::size_t
accumulate_weight_histogram_wide_avx2_impl(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, std::size_t block_words,
    int base, std::uint64_t *histogram, std::size_t stride, int collect_weight,
    CollectFn &&on_collect) {
  if (block_words == 0U || entries < 4U) {
    return 0U;
  }
  const std::size_t row_stride = Pauli ? 2U * block_words : block_words;
  const __m256i table = nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  std::uint64_t *const h0 = histogram;
  std::uint64_t *const h1 = histogram + stride;
  std::uint64_t *const h2 = histogram + 2U * stride;
  std::uint64_t *const h3 = histogram + 3U * stride;

  std::uint32_t totals[64];
  std::size_t entry = 0U;
  while (entry + 4U <= entries) {
    const std::size_t batch =
        std::min<std::size_t>(64U, (entries - entry) & ~std::size_t{3U});
    if constexpr (Pauli) {
      for (std::size_t r = 0U; r < batch; ++r) {
        totals[r] = 0U;
      }
    } else {
      for (std::size_t r = 0U; r < batch; ++r) {
        totals[r] = static_cast<std::uint32_t>(
            base + static_cast<int>(message[entry + r]));
      }
    }
    std::size_t w_off = 0U;
    for (; w_off + 8U <= block_words; w_off += 8U) {
      const __m256i ax0 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(acc + w_off));
      const __m256i ax1 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(acc + w_off + 4U));
      __m256i az0 = zero;
      __m256i az1 = zero;
      if constexpr (Pauli) {
        az0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(acc + block_words + w_off));
        az1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(acc + block_words + w_off + 4U));
      }
      for (std::size_t r = 0U; r < batch; r += 4U) {
        const std::uint64_t *base_ptr =
            table_rows + (entry + r) * row_stride + w_off;
        __m256i b[4];
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          const std::uint64_t *q = base_ptr + lane * row_stride;
          if constexpr (Pauli) {
            const __m256i p0 = _mm256_or_si256(
                _mm256_xor_si256(ax0, _mm256_loadu_si256(
                                          reinterpret_cast<const __m256i *>(q))),
                _mm256_xor_si256(az0, _mm256_loadu_si256(
                                          reinterpret_cast<const __m256i *>(
                                              q + block_words))));
            const __m256i p1 = _mm256_or_si256(
                _mm256_xor_si256(
                    ax1, _mm256_loadu_si256(
                             reinterpret_cast<const __m256i *>(q + 4U))),
                _mm256_xor_si256(az1, _mm256_loadu_si256(
                                          reinterpret_cast<const __m256i *>(
                                              q + block_words + 4U))));
            b[lane] = _mm256_add_epi8(
                byte_counts_avx2(p0, table, low_nibble_mask),
                byte_counts_avx2(p1, table, low_nibble_mask));
          } else {
            b[lane] = row_lo_bytes_avx2<8U>(q, ax0, ax1, table, low_nibble_mask);
          }
        }
        const __m256i w4 = _mm256_sad_epu8(
            fold4x4_bytes_avx2(b[0], b[1], b[2], b[3]), zero);
        const __m128i lo = _mm256_castsi256_si128(w4);
        const __m128i hi = _mm256_extracti128_si256(w4, 1);
        totals[r] += static_cast<std::uint32_t>(_mm_cvtsi128_si32(lo));
        totals[r + 1U] += static_cast<std::uint32_t>(
            _mm_cvtsi128_si32(_mm_unpackhi_epi64(lo, lo)));
        totals[r + 2U] += static_cast<std::uint32_t>(_mm_cvtsi128_si32(hi));
        totals[r + 3U] += static_cast<std::uint32_t>(
            _mm_cvtsi128_si32(_mm_unpackhi_epi64(hi, hi)));
      }
    }
    const std::size_t rem = block_words - w_off;
    if (rem > 0U) {
      __m256i ax0 = zero, ax_tail = zero, az0 = zero, az_tail = zero;
      if (rem >= 4U) {
        ax0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(acc + w_off));
        if constexpr (Pauli) {
          az0 = _mm256_loadu_si256(
              reinterpret_cast<const __m256i *>(acc + block_words + w_off));
        }
      }
      const std::size_t sub = rem & 3U;
      const std::size_t sub_off = rem & 4U;
      if (sub > 0U) {
        ax_tail = load_tail1to3_avx2(acc + w_off + sub_off, sub, zero);
        if constexpr (Pauli) {
          az_tail = load_tail1to3_avx2(
              acc + block_words + w_off + sub_off, sub, zero);
        }
      }
      for (std::size_t r = 0U; r < batch; r += 4U) {
        const std::uint64_t *base_ptr =
            table_rows + (entry + r) * row_stride + w_off;
        __m256i b[4];
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          const std::uint64_t *q = base_ptr + lane * row_stride;
          __m256i bl = zero;
          if (rem >= 4U) {
            if constexpr (Pauli) {
              const __m256i p0 = _mm256_or_si256(
                  _mm256_xor_si256(
                      ax0, _mm256_loadu_si256(
                               reinterpret_cast<const __m256i *>(q))),
                  _mm256_xor_si256(
                      az0, _mm256_loadu_si256(
                               reinterpret_cast<const __m256i *>(
                                   q + block_words))));
              bl = byte_counts_avx2(p0, table, low_nibble_mask);
            } else {
              bl = byte_counts_avx2(
                  _mm256_xor_si256(
                      ax0, _mm256_loadu_si256(
                               reinterpret_cast<const __m256i *>(q))),
                  table, low_nibble_mask);
            }
          }
          if (sub > 0U) {
            const __m256i rx = load_tail1to3_avx2(q + sub_off, sub, zero);
            if constexpr (Pauli) {
              const __m256i rz =
                  load_tail1to3_avx2(q + block_words + sub_off, sub, zero);
              const __m256i pt = _mm256_or_si256(
                  _mm256_xor_si256(ax_tail, rx), _mm256_xor_si256(az_tail, rz));
              bl = _mm256_add_epi8(
                  bl, byte_counts_avx2(pt, table, low_nibble_mask));
            } else {
              bl = _mm256_add_epi8(
                  bl, byte_counts_avx2(_mm256_xor_si256(ax_tail, rx), table,
                                       low_nibble_mask));
            }
          }
          b[lane] = bl;
        }
        const __m256i w4 = _mm256_sad_epu8(
            fold4x4_bytes_avx2(b[0], b[1], b[2], b[3]), zero);
        const __m128i lo = _mm256_castsi256_si128(w4);
        const __m128i hi = _mm256_extracti128_si256(w4, 1);
        totals[r] += static_cast<std::uint32_t>(_mm_cvtsi128_si32(lo));
        totals[r + 1U] += static_cast<std::uint32_t>(
            _mm_cvtsi128_si32(_mm_unpackhi_epi64(lo, lo)));
        totals[r + 2U] += static_cast<std::uint32_t>(_mm_cvtsi128_si32(hi));
        totals[r + 3U] += static_cast<std::uint32_t>(
            _mm_cvtsi128_si32(_mm_unpackhi_epi64(hi, hi)));
      }
    }
    for (std::size_t r = 0U; r < batch; r += 4U) {
      ++h0[totals[r]];
      ++h1[totals[r + 1U]];
      ++h2[totals[r + 2U]];
      ++h3[totals[r + 3U]];
      if constexpr (DoCollect) {
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          const int w = static_cast<int>(totals[r + lane]);
          if (__builtin_expect(w <= collect_weight && w > 0, 0)) {
            on_collect(entry + r + lane, w);
          }
        }
      }
    }
    entry += batch;
  }
  return entry;
}

template <bool Pauli, class CollectFn>
AUTKIT_AVX2_TARGET static inline std::size_t
accumulate_weight_histogram_wide_avx2(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, std::size_t block_words,
    int base, std::uint64_t *histogram, std::size_t stride, int collect_weight,
    bool do_collect, CollectFn &&on_collect) {
  return do_collect
             ? accumulate_weight_histogram_wide_avx2_impl<Pauli, true>(
                   acc, table_rows, message, entries, block_words, base,
                   histogram, stride, collect_weight, on_collect)
             : accumulate_weight_histogram_wide_avx2_impl<Pauli, false>(
                   acc, table_rows, message, entries, block_words, base,
                   histogram, stride, collect_weight, on_collect);
}
#endif

}  // namespace packed_popcount
