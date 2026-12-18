// Packed word operations: AVX2 implementation (4 x uint64_t per vector, 16-word unrolled).
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include "cpu_features.hpp"

#if defined(AUTKIT_SIMD_HAS_AVX2)
namespace packed_words::avx2 {

AUTKIT_AVX2_TARGET static inline void xor_words(std::uint64_t *dst,
                                                const std::uint64_t *src,
                                                std::size_t words) {
  if (words < 4U) {
    if (words >= 2U) {
      const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst));
      const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), _mm_xor_si128(a, b));
      if (words == 3U) dst[2] ^= src[2];
    } else if (words == 1U) {
      dst[0] ^= src[0];
    }
    return;
  }
  std::size_t i = 0U;
  for (; i + 16U <= words; i += 16U) {
    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i));
    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i + 4U));
    const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i + 8U));
    const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i + 12U));
    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i + 4U));
    const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i + 8U));
    const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i + 12U));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(a0, b0));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 4U), _mm256_xor_si256(a1, b1));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 8U), _mm256_xor_si256(a2, b2));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 12U), _mm256_xor_si256(a3, b3));
  }
  for (; i + 4U <= words; i += 4U) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(a, b));
  }
  if (i + 2U <= words) {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst + i));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_xor_si128(a, b));
    i += 2U;
  }
  if (i < words) dst[i] ^= src[i];
}

AUTKIT_AVX2_TARGET static inline void xor_words_into(std::uint64_t *dst,
                                                     const std::uint64_t *a,
                                                     const std::uint64_t *b,
                                                     std::size_t words) {
  if (words < 4U) {
    if (words >= 2U) {
      const __m128i av = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a));
      const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), _mm_xor_si128(av, bv));
      if (words == 3U) dst[2] = a[2] ^ b[2];
    } else if (words == 1U) {
      dst[0] = a[0] ^ b[0];
    }
    return;
  }
  std::size_t i = 0U;
  for (; i + 16U <= words; i += 16U) {
    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 4U));
    const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 8U));
    const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 12U));
    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 4U));
    const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 8U));
    const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 12U));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(a0, b0));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 4U), _mm256_xor_si256(a1, b1));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 8U), _mm256_xor_si256(a2, b2));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 12U), _mm256_xor_si256(a3, b3));
  }
  for (; i + 4U <= words; i += 4U) {
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(av, bv));
  }
  if (i + 2U <= words) {
    const __m128i av = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
    const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_xor_si128(av, bv));
    i += 2U;
  }
  if (i < words) dst[i] = a[i] ^ b[i];
}

AUTKIT_AVX2_TARGET static inline void swap_words(std::uint64_t *a,
                                                 std::uint64_t *b,
                                                 std::size_t words) {
  if (a == b) return;
  if (words < 4U) {
    if (words >= 2U) {
      const __m128i av = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a));
      const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(a), bv);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(b), av);
      if (words == 3U) std::swap(a[2], b[2]);
    } else if (words == 1U) {
      std::swap(a[0], b[0]);
    }
    return;
  }
  std::size_t i = 0U;
  for (; i + 8U <= words; i += 8U) {
    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 4U));
    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 4U));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(a + i), b0);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(a + i + 4U), b1);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(b + i), a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(b + i + 4U), a1);
  }
  for (; i + 4U <= words; i += 4U) {
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(a + i), bv);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(b + i), av);
  }
  if (i + 2U <= words) {
    const __m128i av = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
    const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(a + i), bv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(b + i), av);
    i += 2U;
  }
  if (i < words) std::swap(a[i], b[i]);
}

AUTKIT_AVX2_TARGET static inline void zero_words(std::uint64_t *dst,
                                                 std::size_t words) {
  if (words < 4U) {
    if (words >= 2U) {
      _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), _mm_setzero_si128());
      if (words == 3U) dst[2] = 0ULL;
    } else if (words == 1U) {
      dst[0] = 0ULL;
    }
    return;
  }
  std::size_t i = 0U;
  const __m256i z = _mm256_setzero_si256();
  for (; i + 16U <= words; i += 16U) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), z);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 4U), z);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 8U), z);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 12U), z);
  }
  for (; i + 4U <= words; i += 4U) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), z);
  }
  if (i + 2U <= words) {
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm256_castsi256_si128(z));
    i += 2U;
  }
  if (i < words) dst[i] = 0ULL;
}

AUTKIT_AVX2_TARGET static inline bool equal_words(const std::uint64_t *a,
                                                  const std::uint64_t *b,
                                                  std::size_t words) {
  if (words < 4U) {
    if (words >= 2U) {
      const __m128i diff = _mm_xor_si128(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(a)),
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(b)));
      if (!_mm_testz_si128(diff, diff)) {
        return false;
      }
      return words == 2U || a[2] == b[2];
    }
    return words == 0U || a[0] == b[0];
  }
  std::size_t i = 0U;
  for (; i + 8U <= words; i += 8U) {
    const __m256i d0 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i)));
    const __m256i d1 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 4U)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 4U)));
    const __m256i any = _mm256_or_si256(d0, d1);
    if (!_mm256_testz_si256(any, any)) {
      return false;
    }
  }
  for (; i + 4U <= words; i += 4U) {
    const __m256i diff = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i)));
    if (!_mm256_testz_si256(diff, diff)) {
      return false;
    }
  }
  if (i + 2U <= words) {
    const __m128i diff = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
    if (!_mm_testz_si128(diff, diff)) {
      return false;
    }
    i += 2U;
  }
  return i == words || a[i] == b[i];
}

AUTKIT_AVX2_TARGET static inline int fold_m128i_parity_avx2(__m128i v,
                                                            std::uint64_t tail) {
  const __m128i x = _mm_xor_si128(v, _mm_unpackhi_epi64(v, v));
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

AUTKIT_AVX2_TARGET static inline int dot_parity_words(const std::uint64_t *a,
                                                      const std::uint64_t *b,
                                                      std::size_t words) {
  if (words < 4U) {
    if (words >= 2U) {
      const __m128i prod = _mm_and_si128(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(a)),
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(b)));
      return fold_m128i_parity_avx2(prod, words == 3U ? (a[2] & b[2]) : 0ULL);
    }
    return words == 1U ? (__builtin_popcountll(a[0] & b[0]) & 1) : 0;
  }
  std::size_t i = 0U;
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  for (; i + 16U <= words; i += 16U) {
    const __m256i p0 = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i)));
    const __m256i p1 = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 4U)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 4U)));
    const __m256i p2 = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 8U)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 8U)));
    const __m256i p3 = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 12U)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 12U)));
    acc0 = _mm256_xor_si256(acc0, _mm256_xor_si256(p0, p1));
    acc1 = _mm256_xor_si256(acc1, _mm256_xor_si256(p2, p3));
  }
  acc0 = _mm256_xor_si256(acc0, acc1);
  for (; i + 4U <= words; i += 4U) {
    acc0 = _mm256_xor_si256(
        acc0, _mm256_and_si256(
                  _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i))));
  }
  __m128i acc128 = _mm_xor_si128(_mm256_castsi256_si128(acc0),
                                 _mm256_extracti128_si256(acc0, 1));
  if (i + 2U <= words) {
    acc128 = _mm_xor_si128(
        acc128, _mm_and_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i))));
    i += 2U;
  }
  return fold_m128i_parity_avx2(acc128, i < words ? (a[i] & b[i]) : 0ULL);
}

}  // namespace packed_words::avx2
#endif
