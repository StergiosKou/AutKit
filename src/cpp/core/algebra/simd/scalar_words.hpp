// Packed word operations: scalar implementation.
#pragma once

#include "cpu_features.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>

namespace packed_words::scalar {

// Apple Clang cannot honor a forced `#pragma omp simd` transform after an
// explicit short-row NEON dispatch is inlined into the caller and emits
// -Wpass-failed. Let it choose the tail on Apple Clang + NEON; OpenMP SIMD on
// other targets stays active.
#if defined(_OPENMP) && \
    !(defined(__APPLE__) && defined(__clang__) && defined(AUTKIT_SIMD_NEON))
#define AUTKIT_SCALAR_OMP_SIMD _Pragma("omp simd")
#else
#define AUTKIT_SCALAR_OMP_SIMD
#endif

static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
  AUTKIT_SCALAR_OMP_SIMD
  for (std::size_t j = 0U; j < words; ++j) {
    dst[j] ^= src[j];
  }
}

static inline void xor_words_into(std::uint64_t *dst,
                                  const std::uint64_t *a,
                                  const std::uint64_t *b,
                                  std::size_t words) {
  AUTKIT_SCALAR_OMP_SIMD
  for (std::size_t j = 0U; j < words; ++j) {
    dst[j] = a[j] ^ b[j];
  }
}

static inline void swap_words(std::uint64_t *a, std::uint64_t *b, std::size_t words) {
  if (a == b) return;
  AUTKIT_SCALAR_OMP_SIMD
  for (std::size_t j = 0U; j < words; ++j) {
    std::swap(a[j], b[j]);
  }
}

static inline void zero_words(std::uint64_t *dst, std::size_t words) {
  AUTKIT_SCALAR_OMP_SIMD
  for (std::size_t j = 0U; j < words; ++j) {
    dst[j] = 0ULL;
  }
}

#undef AUTKIT_SCALAR_OMP_SIMD

static inline bool equal_words(const std::uint64_t *a, const std::uint64_t *b, std::size_t words) {
  std::size_t i = 0U;
  for (; i < words; ++i) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

static inline int dot_parity_words(const std::uint64_t *a,
                                   const std::uint64_t *b,
                                   std::size_t words) {
  std::uint64_t acc0 = 0ULL;
  std::uint64_t acc1 = 0ULL;
  std::size_t i = 0U;
  for (; i + 2U <= words; i += 2U) {
    acc0 ^= a[i] & b[i];
    acc1 ^= a[i + 1U] & b[i + 1U];
  }
  if (i < words) {
    acc0 ^= a[i] & b[i];
  }
  const std::uint64_t folded = acc0 ^ acc1;
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(folded) & 1;
#else
  std::uint64_t x = folded;
  x ^= x >> 32U;
  x ^= x >> 16U;
  x ^= x >> 8U;
  x ^= x >> 4U;
  x ^= x >> 2U;
  x ^= x >> 1U;
  return static_cast<int>(x & 1ULL);
#endif
}

}  // namespace packed_words::scalar
