// First nonzero byte of a dense byte row: NEON implementation.
#pragma once

#include "cpu_features.hpp"
#include "scalar_byte_scan.hpp"

namespace byte_scan {

#if defined(AUTKIT_SIMD_NEON)
static inline std::size_t first_nonzero_byte_neon(const std::uint8_t *source, std::size_t count) {
  std::size_t i = 0U;
#if defined(__aarch64__)
  // Skip zero runs 64 bytes at a time; the 16-byte step below finds the byte.
  for (; i + 64U <= count; i += 64U) {
    const uint8x16_t a = vld1q_u8(source + i);
    const uint8x16_t b = vld1q_u8(source + i + 16U);
    const uint8x16_t c = vld1q_u8(source + i + 32U);
    const uint8x16_t d = vld1q_u8(source + i + 48U);
    if (vmaxvq_u8(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d))) != 0U) {
      break;
    }
  }
#endif
  for (; i + 16U <= count; i += 16U) {
    const uint8x16_t v = vld1q_u8(source + i);
    // One nibble per byte: 0xF where the byte is nonzero.
    const uint64_t nibbles =
        vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vtstq_u8(v, v)), 4)), 0);
    if (nibbles != 0U) {
      return i + static_cast<std::size_t>(__builtin_ctzll(nibbles)) / 4U;
    }
  }
  return i + first_nonzero_byte_scalar(source + i, count - i);
}
#endif

}  // namespace byte_scan
