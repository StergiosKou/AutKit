// Packed population counts: AVX-512 VPOPCNTDQ implementation.
#pragma once

#include <cstddef>
#include <cstdint>
#include "cpu_features.hpp"
#include "scalar_popcount.hpp"

namespace packed_popcount {

#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
enum class Avx512ReadOp : std::uint8_t {
  Single = 0,
  XorStore = 1,
  Or = 2,
  XorRead = 3,
  PauliXor = 4,
  And = 5,
};

template <Avx512ReadOp Op>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i step_avx512(
    const std::uint64_t *a, const std::uint64_t *b, std::uint64_t *dst,
    std::size_t index, const std::uint64_t *za = nullptr,
    const std::uint64_t *zb = nullptr) {
  __m512i value = _mm512_loadu_si512(a + index);
  if constexpr (Op == Avx512ReadOp::XorStore) {
    value = _mm512_xor_si512(value, _mm512_loadu_si512(dst + index));
    _mm512_storeu_si512(dst + index, value);
  } else if constexpr (Op == Avx512ReadOp::Or) {
    value = _mm512_or_si512(value, _mm512_loadu_si512(b + index));
  } else if constexpr (Op == Avx512ReadOp::And) {
    value = _mm512_and_si512(value, _mm512_loadu_si512(b + index));
  } else if constexpr (Op == Avx512ReadOp::XorRead) {
    value = _mm512_xor_si512(value, _mm512_loadu_si512(b + index));
  } else if constexpr (Op == Avx512ReadOp::PauliXor) {
    value = _mm512_or_si512(
        _mm512_xor_si512(value, _mm512_loadu_si512(b + index)),
        _mm512_xor_si512(_mm512_loadu_si512(za + index),
                         _mm512_loadu_si512(zb + index)));
  }
  return _mm512_popcnt_epi64(value);
}

// Eight words per `vpopcntq`; read-only tails use a masked load while XorStore
// uses unmasked scalar stores to avoid masked-store forwarding stalls.
template <Avx512ReadOp Op>
AUTKIT_AVX512_POPCNT_TARGET static inline int count_avx512(
    const std::uint64_t *a, const std::uint64_t *b, std::uint64_t *dst,
    std::size_t words, const std::uint64_t *za = nullptr,
    const std::uint64_t *zb = nullptr) {
  __m512i acc0 = _mm512_setzero_si512();
  const std::size_t end8 = words & ~std::size_t{7U};
  std::size_t index = 0U;
  for (; index < end8; index += 8U) {
    acc0 = _mm512_add_epi64(acc0, step_avx512<Op>(a, b, dst, index, za, zb));
  }
  int tail = 0;
  if constexpr (Op == Avx512ReadOp::XorStore) {
    for (; index < words; ++index) {
      const std::uint64_t value = dst[index] ^ a[index];
      dst[index] = value;
      tail += popcount64(value);
    }
  } else if (index < words) {
    const __mmask8 mask =
        static_cast<__mmask8>((1U << static_cast<unsigned>(words - index)) - 1U);
    __m512i value = _mm512_maskz_loadu_epi64(mask, a + index);
    if constexpr (Op == Avx512ReadOp::Or) {
      value =
          _mm512_or_si512(value, _mm512_maskz_loadu_epi64(mask, b + index));
    } else if constexpr (Op == Avx512ReadOp::And) {
      value =
          _mm512_and_si512(value, _mm512_maskz_loadu_epi64(mask, b + index));
    } else if constexpr (Op == Avx512ReadOp::XorRead) {
      value =
          _mm512_xor_si512(value, _mm512_maskz_loadu_epi64(mask, b + index));
    } else if constexpr (Op == Avx512ReadOp::PauliXor) {
      value = _mm512_or_si512(
          _mm512_xor_si512(value, _mm512_maskz_loadu_epi64(mask, b + index)),
          _mm512_xor_si512(_mm512_maskz_loadu_epi64(mask, za + index),
                           _mm512_maskz_loadu_epi64(mask, zb + index)));
    }
    acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(value));
  }
  return static_cast<int>(_mm512_reduce_add_epi64(acc0)) + tail;
}

AUTKIT_AVX512_POPCNT_TARGET static inline int popcount_avx512(
    const std::uint64_t *row, std::size_t words) {
  return count_avx512<Avx512ReadOp::Single>(row, nullptr, nullptr, words);
}

AUTKIT_AVX512_POPCNT_TARGET static inline int or_popcount_avx512(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words) {
  return count_avx512<Avx512ReadOp::Or>(a, b, nullptr, words);
}

AUTKIT_AVX512_POPCNT_TARGET static inline int and_popcount_avx512(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words) {
  return count_avx512<Avx512ReadOp::And>(a, b, nullptr, words);
}

AUTKIT_AVX512_POPCNT_TARGET static inline int pauli_xor_popcount_avx512(
    const std::uint64_t *xa, const std::uint64_t *za,
    const std::uint64_t *xb, const std::uint64_t *zb, std::size_t words) {
  return count_avx512<Avx512ReadOp::PauliXor>(xa, xb, nullptr, words, za, zb);
}

AUTKIT_AVX512_POPCNT_TARGET static inline int xor_popcount_avx512(
    std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
  return count_avx512<Avx512ReadOp::XorStore>(src, nullptr, dst, words);
}

// Capped weight of `a`, `a | b`, `a ^ b`, or `(xa ^ xb) | (za ^ zb)` under the
// exact per-word partial-sum contract (see popcount_capped_scalar).
template <Avx512ReadOp Op>
AUTKIT_AVX512_POPCNT_TARGET static inline int count_capped_avx512_op(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words,
    int cap, const std::uint64_t *za = nullptr,
    const std::uint64_t *zb = nullptr) {
  if (cap > 0 && words <= static_cast<std::size_t>((cap - 1) / 64)) {
    return count_avx512<Op>(a, b, nullptr, words, za, zb);
  }
  int out = 0;
  const std::size_t end8 = words & ~std::size_t{7U};
  std::size_t index = 0U;
  for (; index + 32U <= words && out < cap && cap - out > 2048; index += 32U) {
    const __m512i s0 = _mm512_add_epi64(step_avx512<Op>(a, b, nullptr, index, za, zb),
                                        step_avx512<Op>(a, b, nullptr, index + 8U, za, zb));
    const __m512i s1 = _mm512_add_epi64(step_avx512<Op>(a, b, nullptr, index + 16U, za, zb),
                                        step_avx512<Op>(a, b, nullptr, index + 24U, za, zb));
    out += static_cast<int>(_mm512_reduce_add_epi64(_mm512_add_epi64(s0, s1)));
  }
  for (; index < end8; index += 8U) {
    const __m512i counts = step_avx512<Op>(a, b, nullptr, index, za, zb);
    const int total8 = static_cast<int>(_mm512_reduce_add_epi64(counts));
    // Finish the group containing the cutoff in the scalar tail, in word order.
    if (out >= cap || total8 >= cap - out) break;
    out += total8;
  }
  for (; index < words; ++index) {
    std::uint64_t value = a[index];
    if constexpr (Op == Avx512ReadOp::Or) {
      value |= b[index];
    } else if constexpr (Op == Avx512ReadOp::And) {
      value &= b[index];
    } else if constexpr (Op == Avx512ReadOp::XorRead) {
      value ^= b[index];
    } else if constexpr (Op == Avx512ReadOp::PauliXor) {
      value = (value ^ b[index]) | (za[index] ^ zb[index]);
    }
    out += popcount64(value);
    if (out >= cap) return out;
  }
  return out;
}

template <bool Xor>
AUTKIT_AVX512_POPCNT_TARGET static inline int count_capped_avx512(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words,
    int cap) {
  return count_capped_avx512_op<Xor ? Avx512ReadOp::XorRead
                                    : Avx512ReadOp::Single>(a, b, words, cap);
}

// Vector gather helpers for 4-row AVX-512 VPOPCNTDQ batch scans (AVX-512F only;
// avoids 8-way scalar `_mm512_setr_epi64` store-to-load stalls).
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i load_pair4_avx512(
    const std::uint64_t *q0, const std::uint64_t *q1, const std::uint64_t *q2,
    const std::uint64_t *q3) {
  const __m256i lo = _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(q0))),
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(q1)), 1);
  const __m256i hi = _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(q2))),
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(q3)), 1);
  return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

AUTKIT_AVX512_POPCNT_TARGET static inline __m512i load_quad2_avx512(
    const std::uint64_t *q0, const std::uint64_t *q1) {
  return _mm512_inserti64x4(
      _mm512_castsi256_si512(
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0))),
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1)), 1);
}

AUTKIT_AVX512_POPCNT_TARGET static inline __m512i load_strided4_avx512(
    const std::uint64_t *p, std::size_t stride) {
  const __m128i lo = _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)),
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + stride)));
  const __m128i hi = _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 2U * stride)),
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 3U * stride)));
  const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
  return _mm512_castsi256_si512(v);
}

AUTKIT_AVX512_POPCNT_TARGET static inline __m512i bcast_pair_avx512(
    const std::uint64_t *pair) {
  const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pair));
  const __m256i a2 = _mm256_inserti128_si256(_mm256_castsi128_si256(a), a, 1);
  return _mm512_inserti64x4(_mm512_castsi256_si512(a2), a2, 1);
}

AUTKIT_AVX512_POPCNT_TARGET static inline __m512i bcast_quad_avx512(
    const std::uint64_t *quad) {
  const __m256i a =
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(quad));
  return _mm512_inserti64x4(_mm512_castsi256_si512(a), a, 1);
}

// Fold 4 rows of 2-word popcounts `[r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1]`
// into low 4 lanes `[w0, w1, w2, w3, ...]`.
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i fold2x4_avx512(__m512i c) {
  const __m512i even_idx = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
  const __m512i odd_idx = _mm512_setr_epi64(1, 3, 5, 7, 1, 3, 5, 7);
  return _mm512_add_epi64(_mm512_permutexvar_epi64(even_idx, c),
                          _mm512_permutexvar_epi64(odd_idx, c));
}

// Fold 8 rows of 2-word popcounts `c03` (`r0..r3`) and `c47` (`r4..r7`) into
// all 8 lanes `[w0, w1, w2, w3, w4, w5, w6, w7]`.
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i fold2x8_avx512(__m512i c03,
                                                                 __m512i c47) {
  const __m512i even_idx = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
  const __m512i odd_idx = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
  return _mm512_add_epi64(_mm512_permutex2var_epi64(c03, even_idx, c47),
                          _mm512_permutex2var_epi64(c03, odd_idx, c47));
}

// Fold 4 rows of 4-word popcounts `c01 = [r0_0..3, r1_0..3]` and
// `c23 = [r2_0..3, r3_0..3]` into low 4 lanes `[w0, w1, w2, w3, ...]`.
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i fold4x4_avx512(__m512i c01,
                                                                 __m512i c23) {
  const __m512i s = _mm512_add_epi64(_mm512_unpacklo_epi64(c01, c23),
                                     _mm512_unpackhi_epi64(c01, c23));
  const __m512i idx_a = _mm512_setr_epi64(0, 4, 1, 5, 0, 4, 1, 5);
  const __m512i idx_b = _mm512_setr_epi64(2, 6, 3, 7, 2, 6, 3, 7);
  return _mm512_add_epi64(_mm512_permutexvar_epi64(idx_a, s),
                          _mm512_permutexvar_epi64(idx_b, s));
}

// Fold 8 rows of 4-word popcounts `c01, c23` (`r0..r3`) and `c45, c67` (`r4..r7`)
// into all 8 lanes `[w0, w1, w2, w3, w4, w5, w6, w7]`.
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i fold4x8_avx512(
    __m512i c01, __m512i c23, __m512i c45, __m512i c67) {
  const __m512i s03 = _mm512_add_epi64(_mm512_unpacklo_epi64(c01, c23),
                                       _mm512_unpackhi_epi64(c01, c23));
  const __m512i s47 = _mm512_add_epi64(_mm512_unpacklo_epi64(c45, c67),
                                       _mm512_unpackhi_epi64(c45, c67));
  const __m512i idx_a = _mm512_setr_epi64(0, 4, 1, 5, 8, 12, 9, 13);
  const __m512i idx_b = _mm512_setr_epi64(2, 6, 3, 7, 10, 14, 11, 15);
  return _mm512_add_epi64(_mm512_permutex2var_epi64(s03, idx_a, s47),
                          _mm512_permutex2var_epi64(s03, idx_b, s47));
}

// Compute 8 rows' Hamming weights (all 8 lanes) for `Width` in {2, 4}.
template <std::size_t Width>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i xor_weights8_avx512(
    const std::uint64_t *p, __m512i c0) {
  if constexpr (Width == 2U) {
    const __m512i c03 =
        _mm512_popcnt_epi64(_mm512_xor_si512(c0, _mm512_loadu_si512(p)));
    const __m512i c47 =
        _mm512_popcnt_epi64(_mm512_xor_si512(c0, _mm512_loadu_si512(p + 8U)));
    return fold2x8_avx512(c03, c47);
  } else {
    static_assert(Width == 4U);
    const __m512i c01 =
        _mm512_popcnt_epi64(_mm512_xor_si512(c0, _mm512_loadu_si512(p)));
    const __m512i c23 =
        _mm512_popcnt_epi64(_mm512_xor_si512(c0, _mm512_loadu_si512(p + 8U)));
    const __m512i c45 =
        _mm512_popcnt_epi64(_mm512_xor_si512(c0, _mm512_loadu_si512(p + 16U)));
    const __m512i c67 =
        _mm512_popcnt_epi64(_mm512_xor_si512(c0, _mm512_loadu_si512(p + 24U)));
    return fold4x8_avx512(c01, c23, c45, c67);
  }
}

// Compute 4 rows' Hamming weights (in low 4 lanes) for `Width` in 2..8.
template <std::size_t Width>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i xor_weights4_avx512(
    const std::uint64_t *p, __m512i c0, __m512i c1, __m512i c2) {
  (void)c1;
  (void)c2;
  if constexpr (Width == 2U) {
    return fold2x4_avx512(
        _mm512_popcnt_epi64(_mm512_xor_si512(c0, _mm512_loadu_si512(p))));
  } else if constexpr (Width == 3U) {
    const __m512i lo = load_pair4_avx512(p, p + 3U, p + 6U, p + 9U);
    __m512i w4 =
        fold2x4_avx512(_mm512_popcnt_epi64(_mm512_xor_si512(c0, lo)));
    const __m512i hi = load_strided4_avx512(p + 2U, 3U);
    return _mm512_add_epi64(w4, _mm512_popcnt_epi64(_mm512_xor_si512(c1, hi)));
  } else {
    const __m512i r01 =
        Width == 4U ? _mm512_loadu_si512(p) : load_quad2_avx512(p, p + Width);
    const __m512i r23 =
        Width == 4U
            ? _mm512_loadu_si512(p + 8U)
            : load_quad2_avx512(p + 2U * Width, p + 3U * Width);
    __m512i c01 = _mm512_popcnt_epi64(_mm512_xor_si512(c0, r01));
    __m512i c23 = _mm512_popcnt_epi64(_mm512_xor_si512(c0, r23));
    if constexpr (Width == 8U) {
      const __m512i s01 = load_quad2_avx512(p + 4U, p + 12U);
      const __m512i s23 = load_quad2_avx512(p + 20U, p + 28U);
      c01 = _mm512_add_epi64(c01, _mm512_popcnt_epi64(_mm512_xor_si512(c1, s01)));
      c23 = _mm512_add_epi64(c23, _mm512_popcnt_epi64(_mm512_xor_si512(c1, s23)));
    }
    __m512i w4 = fold4x4_avx512(c01, c23);
    if constexpr (Width == 6U || Width == 7U) {
      const __m512i mid =
          load_pair4_avx512(p + 4U, p + Width + 4U, p + 2U * Width + 4U,
                            p + 3U * Width + 4U);
      w4 = _mm512_add_epi64(
          w4, fold2x4_avx512(_mm512_popcnt_epi64(_mm512_xor_si512(c1, mid))));
    }
    if constexpr (Width == 5U || Width == 7U) {
      const __m512i col = load_strided4_avx512(p + (Width - 1U), Width);
      w4 = _mm512_add_epi64(
          w4, _mm512_popcnt_epi64(_mm512_xor_si512(c2, col)));
    }
    return w4;
  }
}

AUTKIT_AVX512_POPCNT_TARGET static inline __m512i pauli_pair4_popcnt_avx512(
    const std::uint64_t *q, __m512i vacc) {
  const __m512i d0 = _mm512_xor_si512(vacc, _mm512_loadu_si512(q));
  const __m512i d1 = _mm512_xor_si512(vacc, _mm512_loadu_si512(q + 8U));
  return _mm512_popcnt_epi64(_mm512_or_si512(
      _mm512_shuffle_i64x2(d0, d1, 0x44), _mm512_shuffle_i64x2(d0, d1, 0xEE)));
}

// Compute 8 rows' Pauli weights (all 8 lanes) for `HalfWidth` in {2, 4}.
template <std::size_t HalfWidth>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i pauli_xor_weights8_avx512(
    const std::uint64_t *p, __m512i vacc) {
  if constexpr (HalfWidth == 2U) {
    const __m512i d01 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p));
    const __m512i d23 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 8U));
    const __m512i d45 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 16U));
    const __m512i d67 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 24U));
    const __m512i c03 = _mm512_popcnt_epi64(
        _mm512_or_si512(_mm512_shuffle_i64x2(d01, d23, 0x88),
                        _mm512_shuffle_i64x2(d01, d23, 0xDD)));
    const __m512i c47 = _mm512_popcnt_epi64(
        _mm512_or_si512(_mm512_shuffle_i64x2(d45, d67, 0x88),
                        _mm512_shuffle_i64x2(d45, d67, 0xDD)));
    return fold2x8_avx512(c03, c47);
  } else {
    static_assert(HalfWidth == 4U);
    return fold4x8_avx512(pauli_pair4_popcnt_avx512(p, vacc),
                          pauli_pair4_popcnt_avx512(p + 16U, vacc),
                          pauli_pair4_popcnt_avx512(p + 32U, vacc),
                          pauli_pair4_popcnt_avx512(p + 48U, vacc));
  }
}

// Compute 4 rows' Pauli weights (in low 4 lanes) for `HalfWidth` in 2..8.
template <std::size_t HalfWidth>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i pauli_xor_weights4_avx512(
    const std::uint64_t *p, __m512i ax0, __m512i az0, __m512i ax1, __m512i az1,
    __m512i ax2, __m512i az2) {
  (void)az0;
  (void)ax1;
  (void)az1;
  (void)ax2;
  (void)az2;
  constexpr std::size_t kStride = 2U * HalfWidth;
  if constexpr (HalfWidth == 2U) {
    const __m512i d01 = _mm512_xor_si512(ax0, _mm512_loadu_si512(p));
    const __m512i d23 = _mm512_xor_si512(ax0, _mm512_loadu_si512(p + 8U));
    const __m512i joined = _mm512_or_si512(_mm512_shuffle_i64x2(d01, d23, 0x88),
                                           _mm512_shuffle_i64x2(d01, d23, 0xDD));
    return fold2x4_avx512(_mm512_popcnt_epi64(joined));
  } else if constexpr (HalfWidth == 4U) {
    const __m512i vacc = _mm512_inserti64x4(
        ax0, _mm512_castsi512_si256(az0), 1);
    const __m512i d0 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p));
    const __m512i d1 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 8U));
    const __m512i d2 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 16U));
    const __m512i d3 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 24U));
    const __m512i c01 = _mm512_popcnt_epi64(
        _mm512_or_si512(_mm512_shuffle_i64x2(d0, d1, 0x44),
                        _mm512_shuffle_i64x2(d0, d1, 0xEE)));
    const __m512i c23 = _mm512_popcnt_epi64(
        _mm512_or_si512(_mm512_shuffle_i64x2(d2, d3, 0x44),
                        _mm512_shuffle_i64x2(d2, d3, 0xEE)));
    return fold4x4_avx512(c01, c23);
  } else if constexpr (HalfWidth == 3U) {
    const __m512i x01 = load_pair4_avx512(p, p + 6U, p + 12U, p + 18U);
    const __m512i z01 = load_pair4_avx512(p + 3U, p + 9U, p + 15U, p + 21U);
    __m512i w4 = fold2x4_avx512(_mm512_popcnt_epi64(
        _mm512_or_si512(_mm512_xor_si512(ax0, x01), _mm512_xor_si512(az0, z01))));
    const __m512i x2 = load_strided4_avx512(p + 2U, 6U);
    const __m512i z2 = load_strided4_avx512(p + 5U, 6U);
    return _mm512_add_epi64(
        w4, _mm512_popcnt_epi64(_mm512_or_si512(_mm512_xor_si512(ax1, x2),
                                                _mm512_xor_si512(az1, z2))));
  } else {
    const __m512i p01 = _mm512_or_si512(
        _mm512_xor_si512(ax0, load_quad2_avx512(p, p + kStride)),
        _mm512_xor_si512(
            az0, load_quad2_avx512(p + HalfWidth, p + kStride + HalfWidth)));
    const __m512i p23 = _mm512_or_si512(
        _mm512_xor_si512(ax0,
                         load_quad2_avx512(p + 2U * kStride, p + 3U * kStride)),
        _mm512_xor_si512(
            az0, load_quad2_avx512(p + 2U * kStride + HalfWidth,
                                   p + 3U * kStride + HalfWidth)));
    __m512i c01 = _mm512_popcnt_epi64(p01);
    __m512i c23 = _mm512_popcnt_epi64(p23);
    if constexpr (HalfWidth == 8U) {
      const __m512i q01 = _mm512_or_si512(
          _mm512_xor_si512(ax1, load_quad2_avx512(p + 4U, p + kStride + 4U)),
          _mm512_xor_si512(az1, load_quad2_avx512(p + HalfWidth + 4U,
                                                  p + kStride + HalfWidth + 4U)));
      const __m512i q23 = _mm512_or_si512(
          _mm512_xor_si512(
              ax1, load_quad2_avx512(p + 2U * kStride + 4U,
                                     p + 3U * kStride + 4U)),
          _mm512_xor_si512(
              az1, load_quad2_avx512(p + 2U * kStride + HalfWidth + 4U,
                                     p + 3U * kStride + HalfWidth + 4U)));
      c01 = _mm512_add_epi64(c01, _mm512_popcnt_epi64(q01));
      c23 = _mm512_add_epi64(c23, _mm512_popcnt_epi64(q23));
    }
    __m512i w4 = fold4x4_avx512(c01, c23);
    if constexpr (HalfWidth == 6U || HalfWidth == 7U) {
      const __m512i xm = load_pair4_avx512(
          p + 4U, p + kStride + 4U, p + 2U * kStride + 4U, p + 3U * kStride + 4U);
      const __m512i zm = load_pair4_avx512(
          p + HalfWidth + 4U, p + kStride + HalfWidth + 4U,
          p + 2U * kStride + HalfWidth + 4U, p + 3U * kStride + HalfWidth + 4U);
      w4 = _mm512_add_epi64(
          w4, fold2x4_avx512(_mm512_popcnt_epi64(_mm512_or_si512(
                  _mm512_xor_si512(ax1, xm), _mm512_xor_si512(az1, zm)))));
    }
    if constexpr (HalfWidth == 5U || HalfWidth == 7U) {
      constexpr std::size_t kLast = HalfWidth - 1U;
      const __m512i xl = load_strided4_avx512(p + kLast, kStride);
      const __m512i zl = load_strided4_avx512(p + HalfWidth + kLast, kStride);
      w4 = _mm512_add_epi64(
          w4, _mm512_popcnt_epi64(_mm512_or_si512(_mm512_xor_si512(ax2, xl),
                                                  _mm512_xor_si512(az2, zl))));
    }
    return w4;
  }
}

template <std::size_t Width>
AUTKIT_AVX512_POPCNT_TARGET static inline void preload_xor_acc_avx512(
    const std::uint64_t *acc, __m512i &c0, __m512i &c1, __m512i &c2) {
  const __m512i zero = _mm512_setzero_si512();
  c0 = c1 = c2 = zero;
  if constexpr (Width == 1U) {
    c0 = _mm512_set1_epi64(static_cast<long long>(acc[0]));
  } else if constexpr (Width == 2U || Width == 3U) {
    c0 = bcast_pair_avx512(acc);
    if constexpr (Width == 3U) {
      c1 = _mm512_set1_epi64(static_cast<long long>(acc[2]));
    }
  } else if constexpr (Width >= 4U && Width <= 8U) {
    c0 = bcast_quad_avx512(acc);
    if constexpr (Width == 8U) {
      c1 = bcast_quad_avx512(acc + 4U);
    } else if constexpr (Width >= 6U) {
      c1 = bcast_pair_avx512(acc + 4U);
    }
    if constexpr (Width == 5U || Width == 7U) {
      c2 = _mm512_set1_epi64(static_cast<long long>(acc[Width - 1U]));
    }
  }
}

template <std::size_t HalfWidth>
AUTKIT_AVX512_POPCNT_TARGET static inline void preload_pauli_acc_avx512(
    const std::uint64_t *acc, __m512i &ax0, __m512i &az0, __m512i &ax1,
    __m512i &az1, __m512i &ax2, __m512i &az2) {
  const __m512i zero = _mm512_setzero_si512();
  ax0 = az0 = ax1 = az1 = ax2 = az2 = zero;
  if constexpr (HalfWidth == 1U) {
    ax0 = bcast_pair_avx512(acc);
  } else if constexpr (HalfWidth == 2U) {
    ax0 = bcast_quad_avx512(acc);
  } else if constexpr (HalfWidth == 3U) {
    ax0 = bcast_pair_avx512(acc);
    az0 = bcast_pair_avx512(acc + 3U);
    ax1 = _mm512_set1_epi64(static_cast<long long>(acc[2]));
    az1 = _mm512_set1_epi64(static_cast<long long>(acc[5]));
  } else if constexpr (HalfWidth >= 4U && HalfWidth <= 8U) {
    ax0 = bcast_quad_avx512(acc);
    az0 = bcast_quad_avx512(acc + HalfWidth);
    if constexpr (HalfWidth == 8U) {
      ax1 = bcast_quad_avx512(acc + 4U);
      az1 = bcast_quad_avx512(acc + HalfWidth + 4U);
    } else if constexpr (HalfWidth >= 6U) {
      ax1 = bcast_pair_avx512(acc + 4U);
      az1 = bcast_pair_avx512(acc + HalfWidth + 4U);
    }
    if constexpr (HalfWidth == 5U || HalfWidth == 7U) {
      ax2 = _mm512_set1_epi64(static_cast<long long>(acc[HalfWidth - 1U]));
      az2 = _mm512_set1_epi64(static_cast<long long>(acc[2U * HalfWidth - 1U]));
    }
  }
}

template <std::size_t Width, class HitFn>
AUTKIT_AVX512_POPCNT_TARGET static inline void
for_each_xor_popcount_below_cap_avx512(const std::uint64_t *acc,
                                       const std::uint64_t *rows,
                                       std::size_t count, int cap,
                                       HitFn &&on_hit) {
  if (cap <= 0 || count == 0U) return;
  const __m512i vcap = _mm512_set1_epi64(cap);
  std::size_t offset = 0U;
  if constexpr (Width == 1U) {
    const __m512i vacc = _mm512_set1_epi64(static_cast<long long>(acc[0]));
    for (; offset + 8U <= count; offset += 8U) {
      const __m512i v =
          _mm512_xor_si512(vacc, _mm512_loadu_si512(rows + offset));
      const __m512i w8 = _mm512_popcnt_epi64(v);
      unsigned mask =
          autkit_simd::mask8_to_u32(_mm512_cmplt_epi64_mask(w8, vcap));
      while (__builtin_expect(mask != 0U, 0)) {
        const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
        on_hit(offset + lane);
        mask &= mask - 1U;
      }
    }
  } else if constexpr (Width >= 2U && Width <= 8U) {
    __m512i c0, c1, c2;
    preload_xor_acc_avx512<Width>(acc, c0, c1, c2);
    if constexpr (Width == 2U || Width == 4U) {
      for (; offset + 8U <= count; offset += 8U) {
        const __m512i w8 =
            xor_weights8_avx512<Width>(rows + offset * Width, c0);
        unsigned mask =
            autkit_simd::mask8_to_u32(_mm512_cmplt_epi64_mask(w8, vcap));
        while (__builtin_expect(mask != 0U, 0)) {
          const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
          on_hit(offset + lane);
          mask &= mask - 1U;
        }
      }
    }
    for (; offset + 4U <= count; offset += 4U) {
      const __m512i w4 =
          xor_weights4_avx512<Width>(rows + offset * Width, c0, c1, c2);
      unsigned mask =
          autkit_simd::mask8_to_u32(_mm512_cmplt_epi64_mask(w4, vcap)) & 0x0fU;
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

template <std::size_t HalfWidth, class HitFn>
AUTKIT_AVX512_POPCNT_TARGET static inline void
for_each_pauli_xor_popcount_below_cap_avx512(const std::uint64_t *acc,
                                             const std::uint64_t *rows,
                                             std::size_t count, int cap,
                                             HitFn &&on_hit) {
  if (cap <= 0 || count == 0U) return;
  constexpr std::size_t kStride = 2U * HalfWidth;
  const __m512i vcap = _mm512_set1_epi64(cap);
  std::size_t offset = 0U;
  if constexpr (HalfWidth == 1U) {
    const __m512i vacc = bcast_pair_avx512(acc);
    const __m512i idx_x = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_z = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    for (; offset + 8U <= count; offset += 8U) {
      const std::uint64_t *p = rows + offset * 2U;
      const __m512i d03 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p));
      const __m512i d47 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 8U));
      const __m512i w8 = _mm512_popcnt_epi64(
          _mm512_or_si512(_mm512_permutex2var_epi64(d03, idx_x, d47),
                          _mm512_permutex2var_epi64(d03, idx_z, d47)));
      unsigned mask =
          autkit_simd::mask8_to_u32(_mm512_cmplt_epi64_mask(w8, vcap));
      while (__builtin_expect(mask != 0U, 0)) {
        const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
        on_hit(offset + lane);
        mask &= mask - 1U;
      }
    }
  } else if constexpr (HalfWidth >= 2U && HalfWidth <= 8U) {
    __m512i ax0, az0, ax1, az1, ax2, az2;
    preload_pauli_acc_avx512<HalfWidth>(acc, ax0, az0, ax1, az1, ax2, az2);
    if constexpr (HalfWidth == 2U || HalfWidth == 4U) {
      const __m512i vacc =
          HalfWidth == 2U ? ax0 : _mm512_loadu_si512(acc);
      for (; offset + 8U <= count; offset += 8U) {
        const __m512i w8 = pauli_xor_weights8_avx512<HalfWidth>(
            rows + offset * kStride, vacc);
        unsigned mask =
            autkit_simd::mask8_to_u32(_mm512_cmplt_epi64_mask(w8, vcap));
        while (__builtin_expect(mask != 0U, 0)) {
          const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
          on_hit(offset + lane);
          mask &= mask - 1U;
        }
      }
    }
    for (; offset + 4U <= count; offset += 4U) {
      const __m512i w4 = pauli_xor_weights4_avx512<HalfWidth>(
          rows + offset * kStride, ax0, az0, ax1, az1, ax2, az2);
      unsigned mask =
          autkit_simd::mask8_to_u32(_mm512_cmplt_epi64_mask(w4, vcap)) & 0x0fU;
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

AUTKIT_AVX512_POPCNT_TARGET static inline void extract_low4_avx512(
    __m256i v, int (&ws)[4]) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  ws[0] = _mm_cvtsi128_si32(lo);
  ws[1] = _mm_cvtsi128_si32(_mm_unpackhi_epi64(lo, lo));
  ws[2] = _mm_cvtsi128_si32(hi);
  ws[3] = _mm_cvtsi128_si32(_mm_unpackhi_epi64(hi, hi));
}

template <std::size_t Width, bool Pauli, bool DoCollect, class CollectFn>
AUTKIT_AVX512_POPCNT_TARGET static inline std::size_t
accumulate_weight_histogram_avx512_impl(const std::uint64_t *acc,
                                        const std::uint64_t *table_rows,
                                        const std::uint8_t *message,
                                        std::size_t entries, int base,
                                        std::uint64_t *histogram,
                                        std::size_t stride, int collect_weight,
                                        CollectFn &&on_collect) {
  constexpr std::size_t kStride = Pauli ? 2U * Width : Width;
  std::uint64_t *const h0 = histogram;
  std::uint64_t *const h1 = histogram + stride;
  std::uint64_t *const h2 = histogram + 2U * stride;
  std::uint64_t *const h3 = histogram + 3U * stride;
  std::size_t entry = 0U;
  if constexpr (Width == 1U) {
    if constexpr (!Pauli) {
      const __m512i vacc = _mm512_set1_epi64(static_cast<long long>(acc[0]));
      for (; entry + 8U <= entries; entry += 8U) {
        const __m512i w8 = _mm512_popcnt_epi64(
            _mm512_xor_si512(vacc, _mm512_loadu_si512(table_rows + entry)));
        const __m256i halves[2] = {_mm512_castsi512_si256(w8),
                                   _mm512_extracti64x4_epi64(w8, 1)};
        for (std::size_t half_idx = 0U; half_idx < 2U; ++half_idx) {
          const std::size_t at = entry + 4U * half_idx;
          int ws[4];
          extract_low4_avx512(halves[half_idx], ws);
          ws[0] += base + static_cast<int>(message[at]);
          ws[1] += base + static_cast<int>(message[at + 1U]);
          ws[2] += base + static_cast<int>(message[at + 2U]);
          ws[3] += base + static_cast<int>(message[at + 3U]);
          ++h0[static_cast<std::size_t>(ws[0])];
          ++h1[static_cast<std::size_t>(ws[1])];
          ++h2[static_cast<std::size_t>(ws[2])];
          ++h3[static_cast<std::size_t>(ws[3])];
          if constexpr (DoCollect) {
            for (std::size_t lane = 0U; lane < 4U; ++lane) {
              if (__builtin_expect(ws[lane] <= collect_weight && ws[lane] > 0, 0)) {
                on_collect(at + lane, ws[lane]);
              }
            }
          }
        }
      }
    } else {
      const __m512i vacc = bcast_pair_avx512(acc);
      const __m512i idx_x = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
      const __m512i idx_z = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
      for (; entry + 8U <= entries; entry += 8U) {
        const std::uint64_t *p = table_rows + entry * 2U;
        const __m512i d03 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p));
        const __m512i d47 = _mm512_xor_si512(vacc, _mm512_loadu_si512(p + 8U));
        const __m512i w8 = _mm512_popcnt_epi64(
            _mm512_or_si512(_mm512_permutex2var_epi64(d03, idx_x, d47),
                            _mm512_permutex2var_epi64(d03, idx_z, d47)));
        const __m256i halves[2] = {_mm512_castsi512_si256(w8),
                                   _mm512_extracti64x4_epi64(w8, 1)};
        for (std::size_t half_idx = 0U; half_idx < 2U; ++half_idx) {
          const std::size_t at = entry + 4U * half_idx;
          int ws[4];
          extract_low4_avx512(halves[half_idx], ws);
          ++h0[static_cast<std::size_t>(ws[0])];
          ++h1[static_cast<std::size_t>(ws[1])];
          ++h2[static_cast<std::size_t>(ws[2])];
          ++h3[static_cast<std::size_t>(ws[3])];
          if constexpr (DoCollect) {
            for (std::size_t lane = 0U; lane < 4U; ++lane) {
              if (__builtin_expect(ws[lane] <= collect_weight && ws[lane] > 0, 0)) {
                on_collect(at + lane, ws[lane]);
              }
            }
          }
        }
      }
    }
  } else {
    __m512i c0, c1, c2, c3, c4, c5;
    if constexpr (Pauli) {
      preload_pauli_acc_avx512<Width>(acc, c0, c1, c2, c3, c4, c5);
    } else {
      preload_xor_acc_avx512<Width>(acc, c0, c1, c2);
      c3 = c4 = c5 = _mm512_setzero_si512();
    }
    if constexpr (Width == 2U || Width == 4U) {
      const __m512i vacc =
          (Pauli && Width == 4U) ? _mm512_loadu_si512(acc) : c0;
      for (; entry + 8U <= entries; entry += 8U) {
        const __m512i w8 =
            Pauli ? pauli_xor_weights8_avx512<Width>(
                        table_rows + entry * kStride, vacc)
                  : xor_weights8_avx512<Width>(table_rows + entry * kStride,
                                               vacc);
        const __m256i halves[2] = {_mm512_castsi512_si256(w8),
                                   _mm512_extracti64x4_epi64(w8, 1)};
        for (std::size_t half_idx = 0U; half_idx < 2U; ++half_idx) {
          const std::size_t at = entry + 4U * half_idx;
          int ws[4];
          extract_low4_avx512(halves[half_idx], ws);
          if constexpr (!Pauli) {
            ws[0] += base + static_cast<int>(message[at]);
            ws[1] += base + static_cast<int>(message[at + 1U]);
            ws[2] += base + static_cast<int>(message[at + 2U]);
            ws[3] += base + static_cast<int>(message[at + 3U]);
          }
          ++h0[static_cast<std::size_t>(ws[0])];
          ++h1[static_cast<std::size_t>(ws[1])];
          ++h2[static_cast<std::size_t>(ws[2])];
          ++h3[static_cast<std::size_t>(ws[3])];
          if constexpr (DoCollect) {
            for (std::size_t lane = 0U; lane < 4U; ++lane) {
              if (__builtin_expect(ws[lane] <= collect_weight && ws[lane] > 0, 0)) {
                on_collect(at + lane, ws[lane]);
              }
            }
          }
        }
      }
    }
    for (; entry + 4U <= entries; entry += 4U) {
      const __m512i w4 =
          Pauli ? pauli_xor_weights4_avx512<Width>(table_rows + entry * kStride,
                                                   c0, c1, c2, c3, c4, c5)
                : xor_weights4_avx512<Width>(table_rows + entry * kStride, c0,
                                             c1, c2);
      int ws[4];
      extract_low4_avx512(_mm512_castsi512_si256(w4), ws);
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
  }
  return entry;
}

template <std::size_t Width, bool Pauli, class CollectFn>
AUTKIT_AVX512_POPCNT_TARGET static inline std::size_t
accumulate_weight_histogram_avx512(const std::uint64_t *acc,
                                   const std::uint64_t *table_rows,
                                   const std::uint8_t *message,
                                   std::size_t entries, int base,
                                   std::uint64_t *histogram, std::size_t stride,
                                   int collect_weight, bool do_collect,
                                   CollectFn &&on_collect) {
  return do_collect
             ? accumulate_weight_histogram_avx512_impl<Width, Pauli, true>(
                   acc, table_rows, message, entries, base, histogram, stride,
                   collect_weight, on_collect)
             : accumulate_weight_histogram_avx512_impl<Width, Pauli, false>(
                   acc, table_rows, message, entries, base, histogram, stride,
                   collect_weight, on_collect);
}

// Tree-reduce eight 8-word popcount vectors `c0..c7` into one 8-lane vector
// `[sum(c0), sum(c1), ..., sum(c7)]`.
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i fold8x8_avx512(
    __m512i c0, __m512i c1, __m512i c2, __m512i c3,
    __m512i c4, __m512i c5, __m512i c6, __m512i c7) {
  const __m512i u01 = _mm512_add_epi64(_mm512_unpacklo_epi64(c0, c1),
                                       _mm512_unpackhi_epi64(c0, c1));
  const __m512i u23 = _mm512_add_epi64(_mm512_unpacklo_epi64(c2, c3),
                                       _mm512_unpackhi_epi64(c2, c3));
  const __m512i u45 = _mm512_add_epi64(_mm512_unpacklo_epi64(c4, c5),
                                       _mm512_unpackhi_epi64(c4, c5));
  const __m512i u67 = _mm512_add_epi64(_mm512_unpacklo_epi64(c6, c7),
                                       _mm512_unpackhi_epi64(c6, c7));
  const __m512i v03 = _mm512_add_epi64(_mm512_shuffle_i64x2(u01, u23, 0x88),
                                       _mm512_shuffle_i64x2(u01, u23, 0xDD));
  const __m512i v47 = _mm512_add_epi64(_mm512_shuffle_i64x2(u45, u67, 0x88),
                                       _mm512_shuffle_i64x2(u45, u67, 0xDD));
  const __m512i idx_lo = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
  const __m512i idx_hi = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
  return _mm512_add_epi64(_mm512_permutex2var_epi64(v03, idx_lo, v47),
                          _mm512_permutex2var_epi64(v03, idx_hi, v47));
}

template <bool Pauli, bool DoCollect, class CollectFn>
AUTKIT_AVX512_POPCNT_TARGET static inline std::size_t
accumulate_weight_histogram_wide_avx512_impl(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, std::size_t block_words,
    int base, std::uint64_t *histogram, std::size_t stride, int collect_weight,
    CollectFn &&on_collect) {
  if (block_words == 0U || entries < 8U) {
    return 0U;
  }
  const std::size_t row_stride = Pauli ? 2U * block_words : block_words;
  std::uint64_t *const h0 = histogram;
  std::uint64_t *const h1 = histogram + stride;
  std::uint64_t *const h2 = histogram + 2U * stride;
  std::uint64_t *const h3 = histogram + 3U * stride;

  std::uint32_t totals[64];
  std::size_t entry = 0U;
  while (entry + 8U <= entries) {
    const std::size_t batch =
        std::min<std::size_t>(64U, (entries - entry) & ~std::size_t{7U});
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
      const __m512i ax = _mm512_loadu_si512(acc + w_off);
      __m512i az = _mm512_setzero_si512();
      if constexpr (Pauli) {
        az = _mm512_loadu_si512(acc + block_words + w_off);
      }
      for (std::size_t r = 0U; r < batch; r += 8U) {
        const std::uint64_t *base_ptr =
            table_rows + (entry + r) * row_stride + w_off;
        __m512i c[8];
        for (std::size_t lane = 0U; lane < 8U; ++lane) {
          const std::uint64_t *q = base_ptr + lane * row_stride;
          if constexpr (Pauli) {
            c[lane] = _mm512_popcnt_epi64(_mm512_or_si512(
                _mm512_xor_si512(ax, _mm512_loadu_si512(q)),
                _mm512_xor_si512(az, _mm512_loadu_si512(q + block_words))));
          } else {
            c[lane] = _mm512_popcnt_epi64(
                _mm512_xor_si512(ax, _mm512_loadu_si512(q)));
          }
        }
        const __m512i w8 =
            fold8x8_avx512(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
        int ws_lo[4];
        int ws_hi[4];
        extract_low4_avx512(_mm512_castsi512_si256(w8), ws_lo);
        extract_low4_avx512(_mm512_extracti64x4_epi64(w8, 1), ws_hi);
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          totals[r + lane] += static_cast<std::uint32_t>(ws_lo[lane]);
          totals[r + 4U + lane] += static_cast<std::uint32_t>(ws_hi[lane]);
        }
      }
    }
    const std::size_t rem = block_words - w_off;
    if (rem > 0U) {
      const __mmask8 tail_mask =
          static_cast<__mmask8>((1U << static_cast<unsigned>(rem)) - 1U);
      const __m512i ax = _mm512_maskz_loadu_epi64(tail_mask, acc + w_off);
      __m512i az = _mm512_setzero_si512();
      if constexpr (Pauli) {
        az = _mm512_maskz_loadu_epi64(tail_mask, acc + block_words + w_off);
      }
      for (std::size_t r = 0U; r < batch; r += 8U) {
        const std::uint64_t *base_ptr =
            table_rows + (entry + r) * row_stride + w_off;
        __m512i c[8];
        for (std::size_t lane = 0U; lane < 8U; ++lane) {
          const std::uint64_t *q = base_ptr + lane * row_stride;
          if constexpr (Pauli) {
            c[lane] = _mm512_popcnt_epi64(_mm512_or_si512(
                _mm512_xor_si512(ax, _mm512_maskz_loadu_epi64(tail_mask, q)),
                _mm512_xor_si512(
                    az, _mm512_maskz_loadu_epi64(tail_mask, q + block_words))));
          } else {
            c[lane] = _mm512_popcnt_epi64(_mm512_xor_si512(
                ax, _mm512_maskz_loadu_epi64(tail_mask, q)));
          }
        }
        const __m512i w8 =
            fold8x8_avx512(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
        int ws_lo[4];
        int ws_hi[4];
        extract_low4_avx512(_mm512_castsi512_si256(w8), ws_lo);
        extract_low4_avx512(_mm512_extracti64x4_epi64(w8, 1), ws_hi);
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          totals[r + lane] += static_cast<std::uint32_t>(ws_lo[lane]);
          totals[r + 4U + lane] += static_cast<std::uint32_t>(ws_hi[lane]);
        }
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
AUTKIT_AVX512_POPCNT_TARGET static inline std::size_t
accumulate_weight_histogram_wide_avx512(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, std::size_t block_words,
    int base, std::uint64_t *histogram, std::size_t stride, int collect_weight,
    bool do_collect, CollectFn &&on_collect) {
  return do_collect
             ? accumulate_weight_histogram_wide_avx512_impl<Pauli, true>(
                   acc, table_rows, message, entries, block_words, base,
                   histogram, stride, collect_weight, on_collect)
             : accumulate_weight_histogram_wide_avx512_impl<Pauli, false>(
                   acc, table_rows, message, entries, block_words, base,
                   histogram, stride, collect_weight, on_collect);
}
#endif

}  // namespace packed_popcount
