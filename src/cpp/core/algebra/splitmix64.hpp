// SplitMix64 finalizer (Steele, Lea and Flood 2014): the shared 64-bit hash
// mixer and seed expander.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

inline constexpr std::uint64_t splitmix64(std::uint64_t value) noexcept {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

inline constexpr std::uint64_t splitmix64_words(
    const std::uint64_t *data,
    std::size_t count,
    std::uint64_t seed = 0ULL) noexcept {
  std::uint64_t h = seed;
  for (std::size_t i = 0U; i < count; ++i) {
    h = splitmix64(h ^ data[i]);
  }
  return h;
}

inline std::uint64_t splitmix64_bytes(const void *data, std::size_t byte_count) noexcept {
  const auto *bytes = static_cast<const unsigned char *>(data);
  std::uint64_t hash = splitmix64(static_cast<std::uint64_t>(byte_count));
  std::size_t offset = 0U;
  for (; offset + sizeof(std::uint64_t) <= byte_count; offset += sizeof(std::uint64_t)) {
    std::uint64_t chunk = 0ULL;
    std::memcpy(&chunk, bytes + offset, sizeof(chunk));
    hash ^= splitmix64(chunk ^ static_cast<std::uint64_t>(offset));
  }
  if (offset < byte_count) {
    std::uint64_t chunk = 0ULL;
    std::memcpy(&chunk, bytes + offset, byte_count - offset);
    hash ^= splitmix64(chunk ^ static_cast<std::uint64_t>(offset));
  }
  return hash;
}
