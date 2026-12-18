// Shared population-count owners for packed GF(2) rows.
//
// Every native weight computation counts set bits through this header, so the
// CLIs, the bindings and the benchmarks share one dispatch decision. The
// scalar loop is the reference; explicit kernels are selected as follows.
//
//   ARM NEON   2..8 words: short `cnt` accumulation. More than 8 words:
//              `cnt` + `udot` (with dotprod) or `cnt` + `uadalp`.
//   AVX-512    VPOPCNTDQ for every row of 8+ words. Used directly when the
//              translation unit is built for it (-march=native on such a
//              host); otherwise reached through a one-time CPU probe.
//   AVX2       Batched Mula `vpshufb` + `vpsadbw` for 12+ words. Below 12 words
//              the scalar `popcnt` loop wins (measured on an AVX2-only Core
//              Ultra 7 265KF, GCC 13.3: break-even at 8, 1.25-2.35x from 12).
//
// Feature gates and CPU probes live in simd/cpu_features.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "simd/cpu_features.hpp"
#include "simd/scalar_popcount.hpp"
#include "simd/neon_popcount.hpp"
#include "simd/avx2_popcount.hpp"
#include "simd/avx512_popcount.hpp"

namespace packed_popcount {

// Explicit selectors are C++-only: they make every compiled
// implementation independently testable without a production debug option.
enum class Backend : std::uint8_t {
  Auto = 0,
  Scalar = 1,
  Avx2 = 2,
  Neon = 3,
  Avx512 = 4,
};

static constexpr std::size_t kAvx2MinWords = 12U;
static constexpr std::size_t kAvx512MinWords = 8U;
static constexpr int kX86CappedSimdMinCap = 65;

static inline bool avx2_available() { return autkit_simd::cpu_has_avx2(); }
static inline bool avx512_available() {
  return autkit_simd::cpu_has_avx512_popcnt();
}

static inline bool backend_available(Backend backend) {
  switch (backend) {
    case Backend::Auto:
    case Backend::Scalar:
      return true;
    case Backend::Avx2:
      return avx2_available();
    case Backend::Avx512:
      return avx512_available();
    case Backend::Neon:
      return autkit_simd::cpu_has_neon();
  }
  return false;
}

[[noreturn]] static inline void throw_unavailable_backend() {
  throw std::runtime_error("requested packed popcount backend is unavailable");
}

// Resolve Auto for one row width (`words <= INT_MAX / 64` for `int`-returning
// population counts). An explicit request is honored as given,
// so a test that asks for a vector path always gets it.
static inline Backend resolve_backend(std::size_t words, Backend backend) {
  if (backend != Backend::Auto) {
    if (!backend_available(backend)) throw_unavailable_backend();
    return backend;
  }
#if defined(AUTKIT_SIMD_NEON)
  return words >= 2U ? Backend::Neon : Backend::Scalar;
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  if (words >= kAvx512MinWords && avx512_available()) return Backend::Avx512;
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
#if defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD)
  // The scalar loop already compiles to `vpopcntq` here, so keep it.
  return Backend::Scalar;
#else
  if (words >= kAvx2MinWords && avx2_available()) return Backend::Avx2;
#endif
#endif
  (void)words;
  return Backend::Scalar;
#endif
}

static inline Backend resolve_capped_backend(std::size_t words, int cap,
                                             Backend backend) {
  if (backend != Backend::Auto) {
    if (!backend_available(backend)) throw_unavailable_backend();
    return backend;
  }
#if defined(AUTKIT_SIMD_NEON)
  (void)cap;
  return words >= 2U ? Backend::Neon : Backend::Scalar;
#else
  if (cap < kX86CappedSimdMinCap) {
    return Backend::Scalar;
  }
  return resolve_backend(words, Backend::Auto);
#endif
}

static inline int popcount_words(const std::uint64_t *row,
                                 std::size_t words,
                                 Backend backend = Backend::Auto) {
  switch (resolve_backend(words, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return popcount_neon(row, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return popcount_avx2(row, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return popcount_avx512(row, words);
#endif
    default:
      return popcount_scalar(row, words);
  }
}

static inline int or_popcount_words(const std::uint64_t *a,
                                    const std::uint64_t *b,
                                    std::size_t words,
                                    Backend backend = Backend::Auto) {
  switch (resolve_backend(words, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return or_popcount_neon(a, b, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return or_popcount_avx2(a, b, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return or_popcount_avx512(a, b, words);
#endif
    default:
      return or_popcount_scalar(a, b, words);
  }
}

static inline int and_popcount_words(const std::uint64_t *a,
                                     const std::uint64_t *b,
                                     std::size_t words,
                                     Backend backend = Backend::Auto) {
  switch (resolve_backend(words, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return and_popcount_neon(a, b, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return and_popcount_avx2(a, b, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return and_popcount_avx512(a, b, words);
#endif
    default:
      return and_popcount_scalar(a, b, words);
  }
}

static inline int pauli_xor_popcount_words(const std::uint64_t *xa,
                                           const std::uint64_t *za,
                                           const std::uint64_t *xb,
                                           const std::uint64_t *zb,
                                           std::size_t words,
                                           Backend backend = Backend::Auto) {
  switch (resolve_backend(words, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return pauli_xor_popcount_neon(xa, za, xb, zb, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return pauli_xor_popcount_avx2(xa, za, xb, zb, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return pauli_xor_popcount_avx512(xa, za, xb, zb, words);
#endif
    default:
      return pauli_xor_popcount_scalar(xa, za, xb, zb, words);
  }
}

static inline int xor_popcount_words(std::uint64_t *dst,
                                     const std::uint64_t *src,
                                     std::size_t words,
                                     Backend backend = Backend::Auto) {
  switch (resolve_backend(words, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return xor_popcount_neon(dst, src, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return xor_popcount_avx2(dst, src, words);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return xor_popcount_avx512(dst, src, words);
#endif
    default:
      return xor_popcount_scalar(dst, src, words);
  }
}

// Capped counts (contract in simd/scalar_popcount.hpp). Tight caps (<= 64) on
// x86 stop after the first word with 1-cycle scalar `popcnt`, while wide rows
// with loose caps use AVX2/AVX-512 and NEON uses `cnt` across all caps.
static inline int popcount_words_capped(const std::uint64_t *row,
                                        std::size_t words, int cap,
                                        Backend backend = Backend::Auto) {
  switch (resolve_capped_backend(words, cap, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return count_capped_neon<false>(row, nullptr, words, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return count_capped_avx2<false>(row, nullptr, words, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return count_capped_avx512<false>(row, nullptr, words, cap);
#endif
    default:
      return popcount_capped_scalar(row, words, cap);
  }
}

// Capped weight of `a ^ b`; nothing is written.
static inline int xor_popcount_words_capped(const std::uint64_t *a,
                                            const std::uint64_t *b,
                                            std::size_t words, int cap,
                                            Backend backend = Backend::Auto) {
  switch (resolve_capped_backend(words, cap, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return count_capped_neon<true>(a, b, words, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return count_capped_avx2<true>(a, b, words, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return count_capped_avx512<true>(a, b, words, cap);
#endif
    default:
      return xor_popcount_capped_scalar(a, b, words, cap);
  }
}

// Capped weight of `a | b`; nothing is written.
static inline int or_popcount_words_capped(const std::uint64_t *a,
                                           const std::uint64_t *b,
                                           std::size_t words, int cap,
                                           Backend backend = Backend::Auto) {
  switch (resolve_capped_backend(words, cap, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return count_capped_neon_op<NeonReadOp::Or>(a, b, words, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return count_capped_avx2_op<Avx2ReadOp::Or>(a, b, words, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return count_capped_avx512_op<Avx512ReadOp::Or>(a, b, words, cap);
#endif
    default:
      return or_popcount_capped_scalar(a, b, words, cap);
  }
}

// Capped Pauli support weight of `(xa ^ xb) | (za ^ zb)` over `words`-word halves.
static inline int pauli_xor_popcount_words_capped(
    const std::uint64_t *xa, const std::uint64_t *za,
    const std::uint64_t *xb, const std::uint64_t *zb,
    std::size_t words, int cap, Backend backend = Backend::Auto) {
  switch (resolve_capped_backend(words, cap, backend)) {
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return count_capped_neon_op<NeonReadOp::PauliXor>(xa, xb, words, cap, za, zb);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return count_capped_avx2_op<Avx2ReadOp::PauliXor>(xa, xb, words, cap, za, zb);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return count_capped_avx512_op<Avx512ReadOp::PauliXor>(xa, xb, words, cap, za, zb);
#endif
    default:
      return pauli_xor_popcount_capped_scalar(xa, za, xb, zb, words, cap);
  }
}

template <std::size_t Width, class HitFn>
static inline void for_each_xor_popcount_below_cap_scalar(
    const std::uint64_t *acc, const std::uint64_t *rows, std::size_t count,
    int cap, HitFn &&on_hit) {
  if (cap <= 0) return;
  for (std::size_t offset = 0U; offset < count; ++offset) {
    int weight = 0;
    for (std::size_t word = 0U; word < Width; ++word) {
      weight += popcount64(acc[word] ^ rows[offset * Width + word]);
    }
    if (__builtin_expect(weight < cap, 0)) {
      on_hit(offset);
    }
  }
}

// Batch scan over `count` contiguous `Width`-word rows: invokes
// `on_hit(offset)` in strictly increasing order for every `offset` whose
// `popcount(acc ^ row) < cap`.
template <std::size_t Width, class HitFn>
static inline void for_each_xor_popcount_below_cap(
    const std::uint64_t *acc, const std::uint64_t *rows, std::size_t count,
    int cap, HitFn &&on_hit, Backend backend = Backend::Auto) {
  if (backend != Backend::Auto && !backend_available(backend)) {
    throw_unavailable_backend();
  }
  if (cap <= 0 || count == 0U) return;
#if defined(AUTKIT_SIMD_NEON)
  if (backend == Backend::Neon ||
      (backend == Backend::Auto && Width >= 1U && count >= 2U)) {
    for_each_xor_popcount_below_cap_neon<Width>(acc, rows, count, cap, on_hit);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  if (backend == Backend::Avx512 ||
      (backend == Backend::Auto && Width >= 1U && Width <= 8U &&
       count >= (Width == 1U ? 8U : 4U) && avx512_available())) {
    for_each_xor_popcount_below_cap_avx512<Width>(acc, rows, count, cap, on_hit);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (backend == Backend::Avx2 ||
      (backend == Backend::Auto &&
#if defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD)
       false &&
#endif
       Width >= 1U && Width <= 8U && count >= 8U && avx2_available())) {
    for_each_xor_popcount_below_cap_avx2<Width>(acc, rows, count, cap, on_hit);
    return;
  }
#endif
  for_each_xor_popcount_below_cap_scalar<Width>(acc, rows, count, cap, on_hit);
}

template <std::size_t HalfWidth, class HitFn>
static inline void for_each_pauli_xor_popcount_below_cap_scalar(
    const std::uint64_t *acc, const std::uint64_t *rows, std::size_t count,
    int cap, HitFn &&on_hit) {
  if (cap <= 0) return;
  constexpr std::size_t kStride = 2U * HalfWidth;
  for (std::size_t offset = 0U; offset < count; ++offset) {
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

// Batch scan over `count` contiguous Pauli-half rows (`2 * HalfWidth` words
// each: X half then Z half): invokes `on_hit(offset)` in strictly increasing
// order for every `offset` whose `popcount((ax ^ rx) | (az ^ rz)) < cap`.
template <std::size_t HalfWidth, class HitFn>
static inline void for_each_pauli_xor_popcount_below_cap(
    const std::uint64_t *acc, const std::uint64_t *rows, std::size_t count,
    int cap, HitFn &&on_hit, Backend backend = Backend::Auto) {
  if (backend != Backend::Auto && !backend_available(backend)) {
    throw_unavailable_backend();
  }
  if (cap <= 0 || count == 0U) return;
#if defined(AUTKIT_SIMD_NEON)
  if (backend == Backend::Neon ||
      (backend == Backend::Auto && HalfWidth >= 1U && count >= 2U)) {
    for_each_pauli_xor_popcount_below_cap_neon<HalfWidth>(acc, rows, count, cap,
                                                          on_hit);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  if (backend == Backend::Avx512 ||
      (backend == Backend::Auto && HalfWidth >= 1U && HalfWidth <= 8U &&
       count >= (HalfWidth == 1U ? 8U : 4U) && avx512_available())) {
    for_each_pauli_xor_popcount_below_cap_avx512<HalfWidth>(acc, rows, count,
                                                            cap, on_hit);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (backend == Backend::Avx2 ||
      (backend == Backend::Auto &&
#if defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD)
       false &&
#endif
       HalfWidth >= 1U && HalfWidth <= 8U && count >= 8U && avx2_available())) {
    for_each_pauli_xor_popcount_below_cap_avx2<HalfWidth>(acc, rows, count, cap,
                                                          on_hit);
    return;
  }
#endif
  for_each_pauli_xor_popcount_below_cap_scalar<HalfWidth>(acc, rows, count, cap,
                                                          on_hit);
}

// Accumulate exact weight histogram over `entries` contiguous rows into four
// interleaved histogram copies on x86 SIMD backends (`Width` in 1..8 words,
// per row for flat or per half for Pauli). Returns the next unprocessed entry.
template <std::size_t Width, bool Pauli, class CollectFn>
static inline std::size_t accumulate_weight_histogram_x86(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, int base,
    std::uint64_t *histogram, std::size_t stride, int collect_weight,
    bool do_collect, CollectFn &&on_collect, Backend backend = Backend::Auto) {
  if (backend != Backend::Auto && !backend_available(backend)) {
    throw_unavailable_backend();
  }
  if constexpr (Width >= 1U && Width <= 8U) {
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    if ((backend == Backend::Avx512 || backend == Backend::Auto) &&
        entries >= (Width == 1U ? 8U : 4U) && avx512_available()) {
      return accumulate_weight_histogram_avx512<Width, Pauli>(
          acc, table_rows, message, entries, base, histogram, stride,
          collect_weight, do_collect, on_collect);
    }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    if ((backend == Backend::Avx2 ||
#if !defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD)
         backend == Backend::Auto
#else
         false
#endif
         ) &&
        entries >= 8U && avx2_available()) {
      return accumulate_weight_histogram_avx2<Width, Pauli>(
          acc, table_rows, message, entries, base, histogram, stride,
          collect_weight, do_collect, on_collect);
    }
#endif
  }
  (void)acc;
  (void)table_rows;
  (void)message;
  (void)entries;
  (void)base;
  (void)histogram;
  (void)stride;
  (void)collect_weight;
  (void)do_collect;
  (void)on_collect;
  return 0U;
}

// Wide (`block_words > 8`) weight-histogram accumulation over `entries`
// contiguous rows (`block_words` words per row for flat or per half for Pauli)
// into four interleaved histogram copies on x86 SIMD backends.
template <bool Pauli, class CollectFn>
static inline std::size_t accumulate_weight_histogram_wide_x86(
    const std::uint64_t *acc, const std::uint64_t *table_rows,
    const std::uint8_t *message, std::size_t entries, std::size_t block_words,
    int base, std::uint64_t *histogram, std::size_t stride, int collect_weight,
    bool do_collect, CollectFn &&on_collect, Backend backend = Backend::Auto) {
  if (backend != Backend::Auto && !backend_available(backend)) {
    throw_unavailable_backend();
  }
  if (block_words == 0U) {
    return 0U;
  }
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  if ((backend == Backend::Avx512 || backend == Backend::Auto) &&
      entries >= 8U && avx512_available()) {
    return accumulate_weight_histogram_wide_avx512<Pauli>(
        acc, table_rows, message, entries, block_words, base, histogram, stride,
        collect_weight, do_collect, on_collect);
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if ((backend == Backend::Avx2 ||
#if !defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD)
       backend == Backend::Auto
#else
       false
#endif
       ) &&
      entries >= 4U && avx2_available()) {
    return accumulate_weight_histogram_wide_avx2<Pauli>(
        acc, table_rows, message, entries, block_words, base, histogram, stride,
        collect_weight, do_collect, on_collect);
  }
#endif
  (void)acc;
  (void)table_rows;
  (void)message;
  (void)entries;
  (void)block_words;
  (void)base;
  (void)histogram;
  (void)stride;
  (void)collect_weight;
  (void)do_collect;
  (void)on_collect;
  return 0U;
}

}  // namespace packed_popcount
