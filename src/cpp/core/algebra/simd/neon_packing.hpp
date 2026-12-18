// Dense-byte packing, unpacking, and binary validation: NEON implementation.
#pragma once

#include "cpu_features.hpp"
#include "scalar_packing.hpp"

namespace byte_pack {

#if defined(AUTKIT_SIMD_NEON)
static inline bool has_nonbinary_neon(const std::uint8_t *source,
                                      std::size_t count) {
  const uint8x16_t mask_fe = vdupq_n_u8(0xFEU);
  std::size_t index = 0U;
  for (; index + 16U <= count; index += 16U) {
    const uint8x16_t bad = vandq_u8(vld1q_u8(source + index), mask_fe);
    const uint64x2_t words = vreinterpretq_u64_u8(bad);
    if (vgetq_lane_u64(words, 0) != 0ULL || vgetq_lane_u64(words, 1) != 0ULL) {
      return true;
    }
  }
  return has_nonbinary_scalar(source + index, count - index);
}

static inline std::uint16_t pack_nonzero_mask_neon(
    const std::uint8_t *source, BinaryBytePolicy policy) {
  const uint8x16_t values = vld1q_u8(source);
  const uint8x16_t equals_zero = vceqq_u8(values, vdupq_n_u8(0U));
  if (policy == BinaryBytePolicy::RequireZeroOrOne) {
    const uint8x16_t equals_one = vceqq_u8(values, vdupq_n_u8(1U));
    const uint8x16_t valid = vorrq_u8(equals_zero, equals_one);
    const uint64x2_t valid_words = vreinterpretq_u64_u8(valid);
    if (vgetq_lane_u64(valid_words, 0) != UINT64_MAX ||
        vgetq_lane_u64(valid_words, 1) != UINT64_MAX) {
      throw_nonbinary_byte();
    }
  }

  static const std::uint8_t kBitWeights[16] = {
      1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U,
      1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U,
  };
  const uint8x16_t selected =
      policy == BinaryBytePolicy::LowBitIsOne
          ? vceqq_u8(vandq_u8(values, vdupq_n_u8(1U)), vdupq_n_u8(1U))
          : vmvnq_u8(equals_zero);
  const uint8x16_t weighted =
      vandq_u8(selected, vld1q_u8(kBitWeights));
  const uint16x8_t pairs = vpaddlq_u8(weighted);
  const uint32x4_t quads = vpaddlq_u16(pairs);
  const uint64x2_t octets = vpaddlq_u32(quads);
  return static_cast<std::uint16_t>(vgetq_lane_u64(octets, 0)) |
         static_cast<std::uint16_t>(vgetq_lane_u64(octets, 1) << 8U);
}

static inline void pack_neon(const std::uint8_t *source,
                             std::size_t source_columns,
                             std::uint64_t *packed,
                             BinaryBytePolicy policy) {
  const std::size_t full_chunks = source_columns / 16U;
  for (std::size_t chunk = 0U; chunk < full_chunks; ++chunk) {
    const std::uint64_t mask = static_cast<std::uint64_t>(
        pack_nonzero_mask_neon(source + chunk * 16U, policy));
    const std::size_t word_index = chunk / 4U;
    const std::size_t bit_offset = (chunk & 3U) * 16U;
    if (bit_offset == 0U) {
      packed[word_index] = mask;
    } else {
      packed[word_index] |= mask << bit_offset;
    }
  }

  pack_scalar_tail(source, source_columns, full_chunks * 16U, packed, policy);
}

static inline void unpack_neon(const std::uint64_t *packed,
                               std::size_t columns, std::uint8_t *out) {
  static const std::uint8_t kBitWeights[16] = {
      1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U,
      1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U,
  };
  const uint8x16_t weights = vld1q_u8(kBitWeights);
  const uint8x16_t zero = vdupq_n_u8(0U);
  const uint8x16_t one = vdupq_n_u8(1U);
  const std::size_t full_chunks = columns / 16U;
  for (std::size_t chunk = 0U; chunk < full_chunks; ++chunk) {
    const std::uint64_t word = packed[chunk >> 2U];
    const unsigned shift = static_cast<unsigned>((chunk & 3U) * 16U);
    const std::uint64_t lo8 =
        ((word >> shift) & 0xFFULL) * 0x0101010101010101ULL;
    const std::uint64_t hi8 =
        ((word >> (shift + 8U)) & 0xFFULL) * 0x0101010101010101ULL;
    const std::uint64_t pair[2] = {lo8, hi8};
    const uint8x16_t repeated = vreinterpretq_u8_u64(vld1q_u64(pair));
    const uint8x16_t isolated = vandq_u8(repeated, weights);
    const uint8x16_t unpacked =
        vandq_u8(vmvnq_u8(vceqq_u8(isolated, zero)), one);
    vst1q_u8(out + chunk * 16U, unpacked);
  }
  unpack_scalar_tail(packed, full_chunks * 16U, columns, out);
}
#endif

}  // namespace byte_pack
