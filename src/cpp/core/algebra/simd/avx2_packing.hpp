// Dense-byte packing, unpacking, and binary validation: AVX2 implementation.
#pragma once

#include "cpu_features.hpp"
#include "scalar_packing.hpp"

namespace byte_pack {

#if defined(AUTKIT_SIMD_HAS_AVX2)
AUTKIT_AVX2_TARGET static inline bool has_nonbinary_avx2(
    const std::uint8_t *source, std::size_t count) {
  const __m256i mask_fe = _mm256_set1_epi8(static_cast<char>(0xFE));
  std::size_t index = 0U;
  for (; index + 32U <= count; index += 32U) {
    const __m256i values =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source + index));
    if (_mm256_testz_si256(values, mask_fe) == 0) {
      return true;
    }
  }
  return has_nonbinary_scalar(source + index, count - index);
}

AUTKIT_AVX2_TARGET static inline std::uint32_t
pack_nonzero_mask_avx2(const std::uint8_t *source,
                       BinaryBytePolicy policy) {
  const __m256i values = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(source));
  if (policy == BinaryBytePolicy::LowBitIsOne) {
    return static_cast<std::uint32_t>(
        _mm256_movemask_epi8(_mm256_slli_epi16(values, 7)));
  }
  const __m256i zero = _mm256_setzero_si256();
  const __m256i equals_zero = _mm256_cmpeq_epi8(values, zero);
  if (policy == BinaryBytePolicy::RequireZeroOrOne) {
    const __m256i equals_one =
        _mm256_cmpeq_epi8(values, _mm256_set1_epi8(1));
    const __m256i valid = _mm256_or_si256(equals_zero, equals_one);
    if (static_cast<std::uint32_t>(_mm256_movemask_epi8(valid)) !=
        0xffffffffU) {
      throw_nonbinary_byte();
    }
  }
  return ~static_cast<std::uint32_t>(_mm256_movemask_epi8(equals_zero));
}

AUTKIT_AVX2_TARGET static inline void
pack_avx2(const std::uint8_t *source, std::size_t source_columns,
          std::uint64_t *packed, BinaryBytePolicy policy) {
  const std::size_t full_chunks = source_columns / 32U;
  for (std::size_t chunk = 0U; chunk < full_chunks; ++chunk) {
    const std::uint64_t mask = static_cast<std::uint64_t>(
        pack_nonzero_mask_avx2(source + chunk * 32U, policy));
    const std::size_t word_index = chunk / 2U;
    if ((chunk & 1U) == 0U) {
      packed[word_index] = mask;
    } else {
      packed[word_index] |= mask << 32U;
    }
  }

  pack_scalar_tail(source, source_columns, full_chunks * 32U, packed, policy);
}

AUTKIT_AVX2_TARGET static inline void unpack_avx2(const std::uint64_t *packed,
                                                  std::size_t columns,
                                                  std::uint8_t *out) {
  const __m256i shuf = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i bit_mask = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
  const __m256i ones = _mm256_set1_epi8(1);
  const std::size_t full_chunks = columns / 32U;
  for (std::size_t chunk = 0U; chunk < full_chunks; ++chunk) {
    const std::uint32_t mask32 = static_cast<std::uint32_t>(
        packed[chunk >> 1U] >> ((chunk & 1U) * 32U));
    const __m256i bcast = _mm256_set1_epi32(static_cast<int>(mask32));
    const __m256i isolated =
        _mm256_and_si256(_mm256_shuffle_epi8(bcast, shuf), bit_mask);
    const __m256i unpacked =
        _mm256_and_si256(_mm256_cmpeq_epi8(isolated, bit_mask), ones);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + chunk * 32U),
                        unpacked);
  }
  unpack_scalar_tail(packed, full_chunks * 32U, columns, out);
}
#endif

}  // namespace byte_pack
