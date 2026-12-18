// First nonzero byte of a dense byte row: AVX-512 implementation.
#pragma once

#include "cpu_features.hpp"
#include "scalar_byte_scan.hpp"

namespace byte_scan {

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
AUTKIT_AVX512_BWVL_TARGET static inline std::size_t first_nonzero_byte_avx512(const std::uint8_t *source,
                                                                              std::size_t count) {
  std::size_t i = 0U;
  for (; i + 64U <= count; i += 64U) {
    const __m512i v = _mm512_loadu_si512(static_cast<const void *>(source + i));
    const __mmask64 nonzero = _mm512_test_epi8_mask(v, v);
    if (nonzero != 0U) {
      return i + static_cast<std::size_t>(__builtin_ctzll(static_cast<unsigned long long>(nonzero)));
    }
  }
  return i + first_nonzero_byte_scalar(source + i, count - i);
}
#endif

}  // namespace byte_scan
