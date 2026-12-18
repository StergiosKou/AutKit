// 64-bit trailing-zero scan for nonzero words.
#pragma once

#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace bit_scan {

// Precondition: value != 0ULL.
inline unsigned int ctz64(std::uint64_t value) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long index = 0UL;
#if defined(_M_X64) || defined(_M_ARM64)
  _BitScanForward64(&index, value);
  return static_cast<unsigned int>(index);
#else
  if (_BitScanForward(&index, static_cast<unsigned long>(value)) != 0) {
    return static_cast<unsigned int>(index);
  }
  _BitScanForward(&index, static_cast<unsigned long>(value >> 32U));
  return static_cast<unsigned int>(index + 32UL);
#endif
#else
  return static_cast<unsigned int>(__builtin_ctzll(value));
#endif
}

}  // namespace bit_scan
