// Shared block-support (tb > 1) weight owners for packed GF(2) rows.
// Layout and the capped partial-sum contract: simd/scalar_block_support.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "simd/cpu_features.hpp"
#include "simd/scalar_block_support.hpp"
#include "simd/neon_block_support.hpp"
#include "simd/avx2_block_support.hpp"
#include "simd/avx512_block_support.hpp"

namespace packed_block_support {

// C++-only selector so tests can run every compiled kernel.
//
// For the capped support weight, Auto selects SIMD for wide rows that are
// uncapped or capped above 64:
//   - NEON (AArch64): 16+ support words, or 8+ for an aligned two- or three-block full count.
//   - AVX-512 VPOPCNTDQ: 8+ support words (8 support words/step).
//   - AVX2: 4+ support words (4 support words/step).
// Tight caps (<= 64) stop on the first support word, where scalar is fastest.
// For both metrics at once (hamming_and_support), Auto selects a vector kernel
// once it beats scalar (Geometry::vector_end words): NEON from 2, AVX2 from 8
// and AVX-512 from 8.
enum class Backend : std::uint8_t {
  Auto = 0,
  Scalar = 1,
  Neon = 2,
  Avx2 = 3,
  Avx512 = 4,
};

static constexpr std::size_t kNeonMinSupportWords = 16U;
static constexpr std::size_t kAvx512MinSupportWords = 8U;
static constexpr std::size_t kAvx2MinSupportWords = 4U;
static constexpr int kSimdMinCap = 65;
// hamming_and_support: the vector_end from which Auto takes each vector kernel.
static constexpr std::size_t kNeonMinHammingVectorWords = 2U;
static constexpr std::size_t kAvx2MinHammingVectorWords = 8U;
static constexpr std::size_t kAvx512MinHammingVectorWords = 8U;

static inline bool backend_available(Backend backend) {
  switch (backend) {
    case Backend::Auto:
    case Backend::Scalar:
      return true;
    case Backend::Neon:
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
      return true;
#else
      return false;
#endif
    case Backend::Avx2:
      return autkit_simd::cpu_has_avx2();
    case Backend::Avx512:
      return autkit_simd::cpu_has_avx512_popcnt();
  }
  return false;
}

[[noreturn]] static inline void throw_unavailable_block_backend() {
  throw std::runtime_error("requested block-support backend is unavailable");
}

static inline Backend resolve_backend(const Geometry &g, int cap,
                                      Backend backend) {
  if (backend != Backend::Auto) {
    if (!backend_available(backend)) throw_unavailable_block_backend();
    return backend;
  }
  if (cap < kSimdMinCap) {
    return Backend::Scalar;
  }
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  return g.support_words >= kNeonMinSupportWords || use_full_aligned_neon(g, cap)
             ? Backend::Neon : Backend::Scalar;
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  {
    const std::size_t min_vec =
        kAvx512MinSupportWords +
        (cap > 0 && static_cast<std::uint64_t>(cap) >
                        static_cast<std::uint64_t>(g.vector_end) * 64U
             ? 0U
             : 1U);
    if (g.vector_end >= min_vec && autkit_simd::cpu_has_avx512_popcnt()) {
      return Backend::Avx512;
    }
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  {
    const std::size_t min_vec =
        kAvx2MinSupportWords +
        (cap > 0 && static_cast<std::uint64_t>(cap) >
                        static_cast<std::uint64_t>(g.vector_end) * 64U
             ? 0U
             : 1U);
    if (g.vector_end >= min_vec && autkit_simd::cpu_has_avx2()) {
      return Backend::Avx2;
    }
  }
#endif
  (void)g;
  return Backend::Scalar;
#endif
}

// Capped support weight of `a`, or of `a ^ b` when `b` is non-null (nothing
// is written). `g` must describe a block layout (is_block_layout).
static inline int support_weight_capped(const std::uint64_t *a,
                                        const std::uint64_t *b,
                                        const Geometry &g, int cap,
                                        Backend backend = Backend::Auto) {
  switch (resolve_backend(g, cap, backend)) {
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
    case Backend::Neon:
      return b == nullptr
                 ? support_capped_neon(NeonRow{a}, Row{a}, g, cap)
                 : support_capped_neon(NeonXorRows{a, b}, XorRows{a, b}, g, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return b == nullptr
                 ? support_capped_avx2<false>(a, nullptr, Row{a}, g, cap)
                 : support_capped_avx2<true>(a, b, XorRows{a, b}, g, cap);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return b == nullptr
                 ? support_capped_avx512<false>(a, nullptr, Row{a}, g, cap)
                 : support_capped_avx512<true>(a, b, XorRows{a, b}, g, cap);
#endif
    default:
      return b == nullptr ? support_capped_scalar(Row{a}, g, cap)
                          : support_capped_scalar(XorRows{a, b}, g, cap);
  }
}

// The kernel `hamming_and_support` runs on layout `g` for `backend`; Auto's
// thresholds are the kMin*HammingVectorWords above.
static inline Backend resolve_hamming_backend(const Geometry &g,
                                              Backend backend) {
  if (backend != Backend::Auto) {
    if (!backend_available(backend)) throw_unavailable_block_backend();
    return backend;
  }
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  return g.vector_end >= kNeonMinHammingVectorWords ? Backend::Neon
                                                    : Backend::Scalar;
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  if (g.vector_end >= kAvx512MinHammingVectorWords &&
      autkit_simd::cpu_has_avx512_popcnt()) {
    return Backend::Avx512;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (g.vector_end >= kAvx2MinHammingVectorWords && autkit_simd::cpu_has_avx2()) {
    return Backend::Avx2;
  }
#endif
  (void)g;
  return Backend::Scalar;
#endif
}

// Hamming weight and block support of `row` on layout `g` (is_block_layout),
// for callers that build the layout once for many rows. Always inlined, so a
// caller whose layout is a constant gets kernels specialised for it.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline HammingAndSupport
hamming_and_support(const std::uint64_t *row, const Geometry &g,
                    Backend backend = Backend::Auto) {
  switch (resolve_hamming_backend(g, backend)) {
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
    case Backend::Neon:
      return hamming_and_support_neon(row, g);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return hamming_and_support_avx2(row, g);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    case Backend::Avx512:
      return hamming_and_support_avx512(row, g);
#endif
    default:
      return hamming_and_support_scalar(row, g);
  }
}

// The same for a row of `ncols` columns in `tb` blocks, building the layout
// per call. The two- and three-block layouts (`[X|Z]`, tripled `[X|Z|X+Z]`)
// build it with `tb` a constant, so the layout's division and every kernel's
// block loop are specialised for it; other block counts take the general
// layout.
template <int Tb>
static inline HammingAndSupport hamming_and_support_blocks(
    const std::uint64_t *row, std::size_t ncols, Backend backend) {
  return hamming_and_support(row, Geometry(ncols, Tb), backend);
}

static inline HammingAndSupport hamming_and_support(
    const std::uint64_t *row, std::size_t ncols, int tb,
    Backend backend = Backend::Auto) {
  switch (tb) {
    case 2:
      return hamming_and_support_blocks<2>(row, ncols, backend);
    case 3:
      return hamming_and_support_blocks<3>(row, ncols, backend);
    default:
      return hamming_and_support(row, Geometry(ncols, tb), backend);
  }
}

// Both metrics of `count` rows (`row_at(i)` is row `i`) in one block layout,
// passed to `fn` in order: the layout is built once, with the block count a
// constant for two and three blocks, for a loop over many rows.
template <int Tb, class RowAt, class Fn>
static inline void hamming_and_support_rows_blocks(std::size_t count, RowAt &row_at,
                                                   std::size_t ncols, Fn &fn) {
  const Geometry g(ncols, Tb);
  for (std::size_t i = 0; i < count; ++i) fn(hamming_and_support(row_at(i), g));
}

template <class RowAt, class Fn>
static inline void hamming_and_support_rows(std::size_t count, RowAt &&row_at,
                                            std::size_t ncols, int tb, Fn &&fn) {
  switch (tb) {
    case 2:
      hamming_and_support_rows_blocks<2>(count, row_at, ncols, fn);
      return;
    case 3:
      hamming_and_support_rows_blocks<3>(count, row_at, ncols, fn);
      return;
    default: {
      const Geometry g(ncols, tb);
      for (std::size_t i = 0; i < count; ++i) fn(hamming_and_support(row_at(i), g));
      return;
    }
  }
}

}  // namespace packed_block_support
