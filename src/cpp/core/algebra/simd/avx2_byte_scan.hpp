// First nonzero byte of a dense byte row: AVX2 implementation.
#pragma once

#include "cpu_features.hpp"
#include "scalar_byte_scan.hpp"

namespace byte_scan {

#if defined(AUTKIT_SIMD_HAS_AVX2)
AUTKIT_AVX2_TARGET static inline std::size_t first_nonzero_byte_avx2(const std::uint8_t *source,
                                                                     std::size_t count) {
  const __m256i zero = _mm256_setzero_si256();
  std::size_t i = 0U;
  for (; i + 32U <= count; i += 32U) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source + i));
    const unsigned nonzero = ~static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
    if (nonzero != 0U) {
      return i + static_cast<std::size_t>(__builtin_ctz(nonzero));
    }
  }
  return i + first_nonzero_byte_scalar(source + i, count - i);
}
#endif

}  // namespace byte_scan
