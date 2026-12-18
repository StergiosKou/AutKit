// First nonzero byte of a dense byte row: scalar (64-bit SWAR) implementation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace byte_scan {

// Index of the first nonzero byte of `source[0, count)`, or `count`.
static inline std::size_t first_nonzero_byte_scalar(const std::uint8_t *source, std::size_t count) {
  std::size_t i = 0U;
  for (; i + 32U <= count; i += 32U) {
    std::uint64_t words[4];
    std::memcpy(words, source + i, sizeof(words));
    if ((words[0] | words[1] | words[2] | words[3]) != 0U) {
      break;
    }
  }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  for (; i + 8U <= count; i += 8U) {
    std::uint64_t word = 0U;
    std::memcpy(&word, source + i, sizeof(word));
    if (word != 0U) {
      return i + static_cast<std::size_t>(__builtin_ctzll(word)) / 8U;
    }
  }
#endif
  for (; i < count; ++i) {
    if (source[i] != 0U) {
      return i;
    }
  }
  return count;
}

}  // namespace byte_scan
