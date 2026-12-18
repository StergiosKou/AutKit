// Packed population counts: scalar reference owners.
#pragma once

#include <cstddef>
#include <cstdint>

namespace packed_popcount {

// The one scalar word count every other native file uses.
static inline int popcount64(std::uint64_t value) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(value);
#else
  value -= (value >> 1U) & 0x5555555555555555ULL;
  value = (value & 0x3333333333333333ULL) + ((value >> 2U) & 0x3333333333333333ULL);
  value = (value + (value >> 4U)) & 0x0f0f0f0f0f0f0f0fULL;
  return static_cast<int>((value * 0x0101010101010101ULL) >> 56U);
#endif
}

// `#pragma omp simd` keeps the reduction vectorizable on targets whose
// compilers have hardware vector popcount (AVX-512 VPOPCNTDQ, SVE); on x86
// without VPOPCNTDQ, dual-chain scalar `popcnt` hides 3-cycle latency on 2..11
// words and avoids Clang's slower single-vector vpshufb lowering.
static inline int popcount_scalar(const std::uint64_t *row, std::size_t words) {
#if defined(_OPENMP) && (defined(__AVX512VPOPCNTDQ__) || defined(__ARM_FEATURE_SVE))
  int out = 0;
#pragma omp simd reduction(+ : out)
  for (std::size_t index = 0; index < words; ++index) {
    out += popcount64(row[index]);
  }
  return out;
#else
  int out0 = 0;
  int out1 = 0;
  std::size_t index = 0;
  for (; index + 1U < words; index += 2U) {
    out0 += popcount64(row[index]);
    out1 += popcount64(row[index + 1U]);
  }
  if (index < words) {
    out0 += popcount64(row[index]);
  }
  return out0 + out1;
#endif
}

static inline int or_popcount_scalar(const std::uint64_t *a,
                                     const std::uint64_t *b,
                                     std::size_t words) {
#if defined(_OPENMP) && (defined(__AVX512VPOPCNTDQ__) || defined(__ARM_FEATURE_SVE))
  int out = 0;
#pragma omp simd reduction(+ : out)
  for (std::size_t index = 0; index < words; ++index) {
    out += popcount64(a[index] | b[index]);
  }
  return out;
#else
  int out0 = 0;
  int out1 = 0;
  std::size_t index = 0;
  for (; index + 1U < words; index += 2U) {
    out0 += popcount64(a[index] | b[index]);
    out1 += popcount64(a[index + 1U] | b[index + 1U]);
  }
  if (index < words) {
    out0 += popcount64(a[index] | b[index]);
  }
  return out0 + out1;
#endif
}

static inline int and_popcount_scalar(const std::uint64_t *a,
                                      const std::uint64_t *b,
                                      std::size_t words) {
#if defined(_OPENMP) && (defined(__AVX512VPOPCNTDQ__) || defined(__ARM_FEATURE_SVE))
  int out = 0;
#pragma omp simd reduction(+ : out)
  for (std::size_t index = 0; index < words; ++index) {
    out += popcount64(a[index] & b[index]);
  }
  return out;
#else
  int out0 = 0;
  int out1 = 0;
  std::size_t index = 0;
  for (; index + 1U < words; index += 2U) {
    out0 += popcount64(a[index] & b[index]);
    out1 += popcount64(a[index + 1U] & b[index + 1U]);
  }
  if (index < words) {
    out0 += popcount64(a[index] & b[index]);
  }
  return out0 + out1;
#endif
}

// One fused packed Gray-code step: XOR into `dst` and return the weight of
// the result without reading `dst` a second time.
static inline int xor_popcount_scalar(std::uint64_t *dst,
                                      const std::uint64_t *src,
                                      std::size_t words) {
#if defined(_OPENMP) && (defined(__AVX512VPOPCNTDQ__) || defined(__ARM_FEATURE_SVE))
  int out = 0;
#pragma omp simd reduction(+ : out)
  for (std::size_t index = 0; index < words; ++index) {
    const std::uint64_t value = dst[index] ^ src[index];
    dst[index] = value;
    out += popcount64(value);
  }
  return out;
#else
  int out0 = 0;
  int out1 = 0;
  std::size_t index = 0;
  for (; index + 1U < words; index += 2U) {
    const std::uint64_t v0 = dst[index] ^ src[index];
    const std::uint64_t v1 = dst[index + 1U] ^ src[index + 1U];
    dst[index] = v0;
    dst[index + 1U] = v1;
    out0 += popcount64(v0);
    out1 += popcount64(v1);
  }
  if (index < words) {
    const std::uint64_t v0 = dst[index] ^ src[index];
    dst[index] = v0;
    out0 += popcount64(v0);
  }
  return out0 + out1;
#endif
}

// Capped-count contract (shared by every backend): words are counted in
// order and the running sum is returned as soon as it reaches `cap` after a
// word. The returned partial sum is therefore identical across backends, and
// any value below `cap` is the exact weight.
static inline int popcount_capped_scalar(const std::uint64_t *row,
                                         std::size_t words, int cap) {
  int out = 0;
  for (std::size_t i = 0; i < words; ++i) {
    out += popcount64(row[i]);
    if (out >= cap) {
      return out;
    }
  }
  return out;
}

// Capped weight of `a ^ b` without materializing it.
static inline int xor_popcount_capped_scalar(const std::uint64_t *a,
                                             const std::uint64_t *b,
                                             std::size_t words, int cap) {
  int out = 0;
  for (std::size_t i = 0; i < words; ++i) {
    out += popcount64(a[i] ^ b[i]);
    if (out >= cap) {
      return out;
    }
  }
  return out;
}

// Capped weight of `a | b` without materializing it.
static inline int or_popcount_capped_scalar(const std::uint64_t *a,
                                            const std::uint64_t *b,
                                            std::size_t words, int cap) {
  int out = 0;
  for (std::size_t i = 0; i < words; ++i) {
    out += popcount64(a[i] | b[i]);
    if (out >= cap) {
      return out;
    }
  }
  return out;
}

// Pauli support weight of `(xa ^ xb) | (za ^ zb)` over `words`-word halves.
static inline int pauli_xor_popcount_scalar(const std::uint64_t *xa,
                                            const std::uint64_t *za,
                                            const std::uint64_t *xb,
                                            const std::uint64_t *zb,
                                            std::size_t words) {
#if defined(_OPENMP) && (defined(__AVX512VPOPCNTDQ__) || defined(__ARM_FEATURE_SVE))
  int out = 0;
#pragma omp simd reduction(+ : out)
  for (std::size_t index = 0; index < words; ++index) {
    out += popcount64((xa[index] ^ xb[index]) | (za[index] ^ zb[index]));
  }
  return out;
#else
  int out0 = 0;
  int out1 = 0;
  std::size_t index = 0;
  for (; index + 1U < words; index += 2U) {
    out0 += popcount64((xa[index] ^ xb[index]) | (za[index] ^ zb[index]));
    out1 += popcount64((xa[index + 1U] ^ xb[index + 1U]) | (za[index + 1U] ^ zb[index + 1U]));
  }
  if (index < words) {
    out0 += popcount64((xa[index] ^ xb[index]) | (za[index] ^ zb[index]));
  }
  return out0 + out1;
#endif
}

// Capped Pauli support weight of `(xa ^ xb) | (za ^ zb)` over `words`-word halves.
static inline int pauli_xor_popcount_capped_scalar(const std::uint64_t *xa,
                                                   const std::uint64_t *za,
                                                   const std::uint64_t *xb,
                                                   const std::uint64_t *zb,
                                                   std::size_t words, int cap) {
  int out = 0;
  for (std::size_t i = 0; i < words; ++i) {
    out += popcount64((xa[i] ^ xb[i]) | (za[i] ^ zb[i]));
    if (out >= cap) {
      return out;
    }
  }
  return out;
}

}  // namespace packed_popcount
