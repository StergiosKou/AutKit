// Shared packed-word dispatch for every low-weight search method.
#pragma once

#include "simd/cpu_features.hpp"
#include "simd/scalar_words.hpp"
#include "simd/neon_words.hpp"
#include "simd/avx2_words.hpp"
#include "simd/avx512_words.hpp"

namespace packed_words {

// Minimum width at which a baseline (portable) x86 build crosses an isolated
// target-attribute call boundary instead of staying in the inline SSE2-vectorized
// scalar loop (measured on Core Ultra 7 265KF, GCC 13.3: AVX2 wins from 24 words).
static constexpr std::size_t kRuntimeSimdMinWords = 24U;

static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
#if defined(AUTKIT_SIMD_NEON)
  // Measured by benchmarking/bench_simd.py: the NEON kernel matches or beats
  // the scalar loop at every width.
  neon::xor_words(dst, src, words);
#elif defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  avx512::xor_words(dst, src, words);
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
  avx2::xor_words(dst, src, words);
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx512_bwvl()) {
    avx512::xor_words(dst, src, words);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx2()) {
    avx2::xor_words(dst, src, words);
    return;
  }
#endif
  scalar::xor_words(dst, src, words);
#endif
}

static inline void xor_words_into(std::uint64_t *dst,
                                  const std::uint64_t *a,
                                  const std::uint64_t *b,
                                  std::size_t words) {
#if defined(AUTKIT_SIMD_NEON)
  neon::xor_words_into(dst, a, b, words);
  return;
#elif defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  avx512::xor_words_into(dst, a, b, words);
  return;
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
  avx2::xor_words_into(dst, a, b, words);
  return;
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx512_bwvl()) {
    avx512::xor_words_into(dst, a, b, words);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx2()) {
    avx2::xor_words_into(dst, a, b, words);
    return;
  }
#endif
  scalar::xor_words_into(dst, a, b, words);
#endif
}

static inline void swap_words(std::uint64_t *a, std::uint64_t *b, std::size_t words) {
#if defined(AUTKIT_SIMD_NEON)
  neon::swap_words(a, b, words);
  return;
#elif defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  avx512::swap_words(a, b, words);
  return;
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
  avx2::swap_words(a, b, words);
  return;
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx512_bwvl()) {
    avx512::swap_words(a, b, words);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx2()) {
    avx2::swap_words(a, b, words);
    return;
  }
#endif
  scalar::swap_words(a, b, words);
#endif
}

static inline void zero_words(std::uint64_t *dst, std::size_t words) {
#if defined(AUTKIT_SIMD_NEON)
  neon::zero_words(dst, words);
  return;
#elif defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  avx512::zero_words(dst, words);
  return;
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
  avx2::zero_words(dst, words);
  return;
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx512_bwvl()) {
    avx512::zero_words(dst, words);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx2()) {
    avx2::zero_words(dst, words);
    return;
  }
#endif
  scalar::zero_words(dst, words);
#endif
}

static inline bool equal_words(const std::uint64_t *a, const std::uint64_t *b, std::size_t words) {
#if defined(AUTKIT_SIMD_NEON)
  return neon::equal_words(a, b, words);
#elif defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  return avx512::equal_words(a, b, words);
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
  return avx2::equal_words(a, b, words);
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx512_bwvl()) {
    return avx512::equal_words(a, b, words);
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx2()) {
    return avx2::equal_words(a, b, words);
  }
#endif
  return scalar::equal_words(a, b, words);
#endif
}

// GF(2) inner product parity (`popcount(a & b) & 1`), XOR-accumulating
// `a[i] & b[i]` across words and executing a single `popcount64` at the end.
static inline int dot_parity_words(const std::uint64_t *a,
                                   const std::uint64_t *b,
                                   std::size_t words) {
#if defined(AUTKIT_SIMD_NEON)
  return neon::dot_parity_words(a, b, words);
#elif defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  return avx512::dot_parity_words(a, b, words);
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
  return avx2::dot_parity_words(a, b, words);
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx512_bwvl()) {
    return avx512::dot_parity_words(a, b, words);
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (words >= kRuntimeSimdMinWords && autkit_simd::cpu_has_avx2()) {
    return avx2::dot_parity_words(a, b, words);
  }
#endif
  return scalar::dot_parity_words(a, b, words);
#endif
}

}  // namespace packed_words
