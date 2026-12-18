// Packed word operations: AVX-512 implementation (8 x uint64_t per vector, 32-word unrolled).
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include "cpu_features.hpp"

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
namespace packed_words::avx512 {

AUTKIT_AVX512_BWVL_TARGET static inline void xor_words(std::uint64_t *dst,
                                                       const std::uint64_t *src,
                                                       std::size_t words) {
  std::size_t i = 0U;
  for (; i + 32U <= words; i += 32U) {
    const __m512i a0 = _mm512_loadu_si512(dst + i);
    const __m512i a1 = _mm512_loadu_si512(dst + i + 8U);
    const __m512i a2 = _mm512_loadu_si512(dst + i + 16U);
    const __m512i a3 = _mm512_loadu_si512(dst + i + 24U);
    const __m512i b0 = _mm512_loadu_si512(src + i);
    const __m512i b1 = _mm512_loadu_si512(src + i + 8U);
    const __m512i b2 = _mm512_loadu_si512(src + i + 16U);
    const __m512i b3 = _mm512_loadu_si512(src + i + 24U);
    _mm512_storeu_si512(dst + i, _mm512_xor_si512(a0, b0));
    _mm512_storeu_si512(dst + i + 8U, _mm512_xor_si512(a1, b1));
    _mm512_storeu_si512(dst + i + 16U, _mm512_xor_si512(a2, b2));
    _mm512_storeu_si512(dst + i + 24U, _mm512_xor_si512(a3, b3));
  }
  for (; i + 8U <= words; i += 8U) {
    const __m512i a = _mm512_loadu_si512(dst + i);
    const __m512i b = _mm512_loadu_si512(src + i);
    _mm512_storeu_si512(dst + i, _mm512_xor_si512(a, b));
  }
  // Unmasked sub-vector tails avoid masked-store forwarding stalls on Zen 4/5.
  if (i + 4U <= words) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(a, b));
    i += 4U;
  }
  if (i + 2U <= words) {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst + i));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_xor_si128(a, b));
    i += 2U;
  }
  if (i < words) {
    dst[i] ^= src[i];
  }
}

AUTKIT_AVX512_BWVL_TARGET static inline void xor_words_into(std::uint64_t *dst,
                                                            const std::uint64_t *a,
                                                            const std::uint64_t *b,
                                                            std::size_t words) {
  std::size_t i = 0U;
  for (; i + 32U <= words; i += 32U) {
    const __m512i a0 = _mm512_loadu_si512(a + i);
    const __m512i a1 = _mm512_loadu_si512(a + i + 8U);
    const __m512i a2 = _mm512_loadu_si512(a + i + 16U);
    const __m512i a3 = _mm512_loadu_si512(a + i + 24U);
    const __m512i b0 = _mm512_loadu_si512(b + i);
    const __m512i b1 = _mm512_loadu_si512(b + i + 8U);
    const __m512i b2 = _mm512_loadu_si512(b + i + 16U);
    const __m512i b3 = _mm512_loadu_si512(b + i + 24U);
    _mm512_storeu_si512(dst + i, _mm512_xor_si512(a0, b0));
    _mm512_storeu_si512(dst + i + 8U, _mm512_xor_si512(a1, b1));
    _mm512_storeu_si512(dst + i + 16U, _mm512_xor_si512(a2, b2));
    _mm512_storeu_si512(dst + i + 24U, _mm512_xor_si512(a3, b3));
  }
  for (; i + 8U <= words; i += 8U) {
    const __m512i av = _mm512_loadu_si512(a + i);
    const __m512i bv = _mm512_loadu_si512(b + i);
    _mm512_storeu_si512(dst + i, _mm512_xor_si512(av, bv));
  }
  if (i + 4U <= words) {
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(av, bv));
    i += 4U;
  }
  if (i + 2U <= words) {
    const __m128i av = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
    const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_xor_si128(av, bv));
    i += 2U;
  }
  if (i < words) {
    dst[i] = a[i] ^ b[i];
  }
}

AUTKIT_AVX512_BWVL_TARGET static inline void swap_words(std::uint64_t *a,
                                                        std::uint64_t *b,
                                                        std::size_t words) {
  if (a == b) return;
  std::size_t i = 0U;
  for (; i + 16U <= words; i += 16U) {
    const __m512i a0 = _mm512_loadu_si512(a + i);
    const __m512i a1 = _mm512_loadu_si512(a + i + 8U);
    const __m512i b0 = _mm512_loadu_si512(b + i);
    const __m512i b1 = _mm512_loadu_si512(b + i + 8U);
    _mm512_storeu_si512(a + i, b0);
    _mm512_storeu_si512(a + i + 8U, b1);
    _mm512_storeu_si512(b + i, a0);
    _mm512_storeu_si512(b + i + 8U, a1);
  }
  for (; i + 8U <= words; i += 8U) {
    const __m512i av = _mm512_loadu_si512(a + i);
    const __m512i bv = _mm512_loadu_si512(b + i);
    _mm512_storeu_si512(a + i, bv);
    _mm512_storeu_si512(b + i, av);
  }
  if (i + 4U <= words) {
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(a + i), bv);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(b + i), av);
    i += 4U;
  }
  if (i + 2U <= words) {
    const __m128i av = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
    const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(a + i), bv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(b + i), av);
    i += 2U;
  }
  if (i < words) {
    std::swap(a[i], b[i]);
  }
}

AUTKIT_AVX512_BWVL_TARGET static inline void zero_words(std::uint64_t *dst,
                                                        std::size_t words) {
  std::size_t i = 0U;
  const __m512i z = _mm512_setzero_si512();
  for (; i + 32U <= words; i += 32U) {
    _mm512_storeu_si512(dst + i, z);
    _mm512_storeu_si512(dst + i + 8U, z);
    _mm512_storeu_si512(dst + i + 16U, z);
    _mm512_storeu_si512(dst + i + 24U, z);
  }
  for (; i + 8U <= words; i += 8U) {
    _mm512_storeu_si512(dst + i, z);
  }
  if (i + 4U <= words) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_setzero_si256());
    i += 4U;
  }
  if (i + 2U <= words) {
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_setzero_si128());
    i += 2U;
  }
  if (i < words) {
    dst[i] = 0ULL;
  }
}

AUTKIT_AVX512_BWVL_TARGET static inline bool equal_words(const std::uint64_t *a,
                                                         const std::uint64_t *b,
                                                         std::size_t words) {
  std::size_t i = 0U;
  for (; i + 16U <= words; i += 16U) {
    const __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(a + i),
                                        _mm512_loadu_si512(b + i));
    const __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 8U),
                                        _mm512_loadu_si512(b + i + 8U));
    const __m512i any = _mm512_or_si512(d0, d1);
    if (autkit_simd::mask8_to_u32(_mm512_test_epi64_mask(any, any)) != 0U) {
      return false;
    }
  }
  for (; i + 8U <= words; i += 8U) {
    const __m512i av = _mm512_loadu_si512(a + i);
    const __m512i bv = _mm512_loadu_si512(b + i);
    if (autkit_simd::mask8_to_u32(_mm512_cmpeq_epi64_mask(av, bv)) != 0xffU) {
      return false;
    }
  }
  if (i < words) {
    const unsigned mask_u32 = (1U << static_cast<unsigned>(words - i)) - 1U;
    const __mmask8 mask = static_cast<__mmask8>(mask_u32);
    const __m512i av = _mm512_maskz_loadu_epi64(mask, a + i);
    const __m512i bv = _mm512_maskz_loadu_epi64(mask, b + i);
    return (autkit_simd::mask8_to_u32(_mm512_cmpeq_epi64_mask(av, bv)) &
            mask_u32) == mask_u32;
  }
  return true;
}

AUTKIT_AVX512_BWVL_TARGET static inline int dot_parity_words(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t words) {
  std::size_t i = 0U;
  __m512i acc0 = _mm512_setzero_si512();
  __m512i acc1 = _mm512_setzero_si512();
  for (; i + 32U <= words; i += 32U) {
    const __m512i p0 =
        _mm512_and_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
    const __m512i p1 = _mm512_and_si512(_mm512_loadu_si512(a + i + 8U),
                                        _mm512_loadu_si512(b + i + 8U));
    const __m512i p2 = _mm512_and_si512(_mm512_loadu_si512(a + i + 16U),
                                        _mm512_loadu_si512(b + i + 16U));
    const __m512i p3 = _mm512_and_si512(_mm512_loadu_si512(a + i + 24U),
                                        _mm512_loadu_si512(b + i + 24U));
    acc0 = _mm512_xor_si512(acc0, _mm512_xor_si512(p0, p1));
    acc1 = _mm512_xor_si512(acc1, _mm512_xor_si512(p2, p3));
  }
  acc0 = _mm512_xor_si512(acc0, acc1);
  for (; i + 8U <= words; i += 8U) {
    acc0 = _mm512_xor_si512(
        acc0,
        _mm512_and_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
  }
  __m256i acc256 = _mm256_xor_si256(_mm512_castsi512_si256(acc0),
                                    _mm512_extracti64x4_epi64(acc0, 1));
  if (i + 4U <= words) {
    acc256 = _mm256_xor_si256(
        acc256,
        _mm256_and_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i))));
    i += 4U;
  }
  __m128i acc128 = _mm_xor_si128(_mm256_castsi256_si128(acc256),
                                 _mm256_extracti128_si256(acc256, 1));
  if (i + 2U <= words) {
    acc128 = _mm_xor_si128(
        acc128, _mm_and_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i))));
    i += 2U;
  }
  const __m128i x = _mm_xor_si128(acc128, _mm_unpackhi_epi64(acc128, acc128));
  const std::uint64_t tail = i < words ? (a[i] & b[i]) : 0ULL;
#if defined(__x86_64__) || defined(_M_X64)
  const std::uint64_t folded =
      static_cast<std::uint64_t>(_mm_cvtsi128_si64(x)) ^ tail;
#else
  const unsigned lo = static_cast<unsigned>(_mm_cvtsi128_si32(x));
  const unsigned hi =
      static_cast<unsigned>(_mm_cvtsi128_si32(_mm_srli_epi64(x, 32)));
  const std::uint64_t folded =
      static_cast<std::uint64_t>(lo ^ hi) ^ (tail ^ (tail >> 32U));
#endif
  return __builtin_popcountll(folded) & 1;
}

}  // namespace packed_words::avx512
#endif
