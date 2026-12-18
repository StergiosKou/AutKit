// First nonzero byte of a dense byte row, dispatched across the SIMD tiers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "simd/cpu_features.hpp"
#include "simd/scalar_byte_scan.hpp"
#include "simd/avx2_byte_scan.hpp"
#include "simd/avx512_byte_scan.hpp"
#include "simd/neon_byte_scan.hpp"

namespace byte_scan {

// Explicit selectors make every compiled implementation testable from C++.
enum class Backend : std::uint8_t {
  Auto = 0,
  Scalar = 1,
  Avx2 = 2,
  Neon = 3,
  Avx512 = 4,
};

static inline bool backend_available(Backend backend) {
  switch (backend) {
    case Backend::Auto:
    case Backend::Scalar:
      return true;
    case Backend::Avx2:
      return autkit_simd::cpu_has_avx2();
    case Backend::Neon:
      return autkit_simd::cpu_has_neon();
    case Backend::Avx512:
      return autkit_simd::cpu_has_avx512_bwvl();
  }
  return false;
}

// Index of the first nonzero byte of `source[0, count)`, or `count`. Every
// backend returns the same index and reads no byte past the row.
static inline std::size_t first_nonzero_byte(const std::uint8_t *source,
                                             std::size_t count,
                                             Backend backend = Backend::Auto) {
  if (backend != Backend::Auto && !backend_available(backend)) {
    throw std::runtime_error("requested byte-scan backend is unavailable");
  }
  if (count == 0U) {
    return 0U;
  }
#if defined(AUTKIT_SIMD_NEON)
  if (backend == Backend::Neon || (backend == Backend::Auto && count >= 16U)) {
    return first_nonzero_byte_neon(source, count);
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (backend == Backend::Avx512 ||
      (backend == Backend::Auto && count >= 64U && autkit_simd::cpu_has_avx512_bwvl())) {
    return first_nonzero_byte_avx512(source, count);
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (backend == Backend::Avx2 ||
      (backend == Backend::Auto && count >= 32U && autkit_simd::cpu_has_avx2())) {
    return first_nonzero_byte_avx2(source, count);
  }
#endif
  return first_nonzero_byte_scalar(source, count);
}

}  // namespace byte_scan
