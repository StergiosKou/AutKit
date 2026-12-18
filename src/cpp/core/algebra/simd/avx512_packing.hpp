// Dense-byte packing, unpacking, and binary validation: AVX-512 BW/VL owners.
#pragma once

#include "cpu_features.hpp"
#include "scalar_packing.hpp"

namespace byte_pack {

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
AUTKIT_AVX512_BWVL_TARGET static inline bool has_nonbinary_avx512(
    const std::uint8_t *source, std::size_t count) {
  const __m512i mask_fe = _mm512_set1_epi8(static_cast<char>(0xFE));
  std::size_t index = 0U;
  for (; index + 64U <= count; index += 64U) {
    const __m512i values = _mm512_loadu_si512(source + index);
    if (_mm512_test_epi8_mask(values, mask_fe) != 0ULL) {
      return true;
    }
  }
  return has_nonbinary_scalar(source + index, count - index);
}

AUTKIT_AVX512_BWVL_TARGET static inline std::uint64_t pack_nonzero_mask_avx512(
    const std::uint8_t *source, BinaryBytePolicy policy) {
  const __m512i values = _mm512_loadu_si512(source);
  if (policy == BinaryBytePolicy::LowBitIsOne) {
    return static_cast<std::uint64_t>(
        _mm512_test_epi8_mask(values, _mm512_set1_epi8(1)));
  }
  if (policy == BinaryBytePolicy::RequireZeroOrOne) {
    if (_mm512_test_epi8_mask(values, _mm512_set1_epi8(static_cast<char>(0xFE))) !=
        0ULL) {
      throw_nonbinary_byte();
    }
  }
  return static_cast<std::uint64_t>(_mm512_test_epi8_mask(values, values));
}

AUTKIT_AVX512_BWVL_TARGET static inline void pack_avx512(
    const std::uint8_t *source, std::size_t source_columns,
    std::uint64_t *packed, BinaryBytePolicy policy) {
  const std::size_t full_words = source_columns / 64U;
  for (std::size_t word_index = 0U; word_index < full_words; ++word_index) {
    packed[word_index] =
        pack_nonzero_mask_avx512(source + word_index * 64U, policy);
  }
  pack_scalar_tail(source, source_columns, full_words * 64U, packed, policy);
}

AUTKIT_AVX512_BWVL_TARGET static inline void unpack_avx512(
    const std::uint64_t *packed, std::size_t columns, std::uint8_t *out) {
  const std::size_t full_words = columns / 64U;
  for (std::size_t word_index = 0U; word_index < full_words; ++word_index) {
    const __mmask64 mask = static_cast<__mmask64>(packed[word_index]);
    _mm512_storeu_si512(out + word_index * 64U, _mm512_maskz_set1_epi8(mask, 1));
  }
  unpack_scalar_tail(packed, full_words * 64U, columns, out);
}
#endif

}  // namespace byte_pack
