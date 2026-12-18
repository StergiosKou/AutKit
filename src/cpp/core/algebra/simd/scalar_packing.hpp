// Dense-byte packing, unpacking, and binary validation: scalar/SWAR owners.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace byte_pack {

enum class BinaryBytePolicy : std::uint8_t {
  NonzeroIsOne = 0,
  LowBitIsOne = 1,
  RequireZeroOrOne = 2,
};

static constexpr std::size_t packed_word_count(std::size_t columns) {
  return columns / 64U + (columns % 64U != 0U ? 1U : 0U);
}

[[noreturn]] static inline void throw_nonbinary_byte() {
  throw std::invalid_argument("binary matrix must contain only 0/1 values");
}

static inline bool byte_selects_bit(std::uint8_t value,
                                    BinaryBytePolicy policy) {
  return policy == BinaryBytePolicy::LowBitIsOne ? (value & 1U) != 0U
                                                  : value != 0U;
}

// SWAR check: true if any byte in `source[0..count)` exceeds 1.
static inline bool has_nonbinary_scalar(const std::uint8_t *source,
                                        std::size_t count) {
  std::size_t index = 0U;
  for (; index + 8U <= count; index += 8U) {
    std::uint64_t chunk = 0ULL;
    std::memcpy(&chunk, source + index, 8U);
    if ((chunk & 0xFEFEFEFEFEFEFEFEULL) != 0ULL) {
      return true;
    }
  }
  for (; index < count; ++index) {
    if (source[index] > 1U) {
      return true;
    }
  }
  return false;
}

// Packs the columns from `packed_columns` (a chunk boundary) up to
// `source_columns` one byte at a time into the word that holds them.
static inline void pack_scalar_tail(const std::uint8_t *source,
                                    std::size_t source_columns,
                                    std::size_t packed_columns,
                                    std::uint64_t *packed,
                                    BinaryBytePolicy policy) {
  if (packed_columns >= source_columns) {
    return;
  }
  const std::size_t word_index = packed_columns / 64U;
  const std::size_t bit_offset = packed_columns & 63U;
  std::uint64_t tail = 0ULL;
  for (std::size_t column = packed_columns; column < source_columns;
       ++column) {
    const std::uint8_t value = source[column];
    if (policy == BinaryBytePolicy::RequireZeroOrOne && value > 1U) {
      throw_nonbinary_byte();
    }
    tail |= static_cast<std::uint64_t>(byte_selects_bit(value, policy))
            << (column - packed_columns);
  }
  if (bit_offset == 0U) {
    packed[word_index] = tail;
  } else {
    packed[word_index] |= tail << bit_offset;
  }
}

static inline void pack_scalar(const std::uint8_t *source,
                               std::size_t source_columns,
                               std::uint64_t *packed,
                               BinaryBytePolicy policy) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  const std::size_t full_octets = source_columns / 8U;
  for (std::size_t octet = 0U; octet < full_octets; ++octet) {
    std::uint64_t chunk = 0ULL;
    std::memcpy(&chunk, source + octet * 8U, 8U);
    std::uint64_t bits01 = 0ULL;
    if (policy == BinaryBytePolicy::LowBitIsOne) {
      bits01 = chunk & 0x0101010101010101ULL;
    } else if (policy == BinaryBytePolicy::RequireZeroOrOne) {
      if ((chunk & 0xFEFEFEFEFEFEFEFEULL) != 0ULL) {
        throw_nonbinary_byte();
      }
      bits01 = chunk;
    } else {
      bits01 = ((((chunk & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) |
                 chunk) &
                0x8080808080808080ULL) >>
               7U;
    }
    const std::uint64_t mask8 = (bits01 * 0x0102040810204080ULL) >> 56U;
    const std::size_t word_index = octet >> 3U;
    const std::size_t bit_offset = (octet & 7U) * 8U;
    if (bit_offset == 0U) {
      packed[word_index] = mask8;
    } else {
      packed[word_index] |= mask8 << bit_offset;
    }
  }
  pack_scalar_tail(source, source_columns, full_octets * 8U, packed, policy);
#else
  const std::size_t words = packed_word_count(source_columns);
  for (std::size_t word_index = 0U; word_index < words; ++word_index) {
    const std::size_t base = word_index * 64U;
    const std::size_t stop = std::min(source_columns, base + 64U);
    std::uint64_t word = 0ULL;
    for (std::size_t column = base; column < stop; ++column) {
      const std::uint8_t value = source[column];
      if (policy == BinaryBytePolicy::RequireZeroOrOne && value > 1U) {
        throw_nonbinary_byte();
      }
      word |= static_cast<std::uint64_t>(byte_selects_bit(value, policy))
              << (column - base);
    }
    packed[word_index] = word;
  }
#endif
}

static inline void unpack_scalar_tail(const std::uint64_t *packed,
                                      std::size_t start_col,
                                      std::size_t columns, std::uint8_t *out) {
  for (std::size_t col = start_col; col < columns; ++col) {
    out[col] =
        static_cast<std::uint8_t>((packed[col >> 6U] >> (col & 63U)) & 1ULL);
  }
}

static inline void unpack_scalar(const std::uint64_t *packed,
                                 std::size_t columns, std::uint8_t *out) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  const std::size_t full_octets = columns / 8U;
  for (std::size_t octet = 0U; octet < full_octets; ++octet) {
    std::uint64_t x =
        (packed[octet >> 3U] >> ((octet & 7U) * 8U)) & 0xFFULL;
    x = (x | (x << 28U)) & 0x0000000F0000000FULL;
    x = (x | (x << 14U)) & 0x0003000300030003ULL;
    x = (x | (x << 7U)) & 0x0101010101010101ULL;
    std::memcpy(out + octet * 8U, &x, 8U);
  }
  unpack_scalar_tail(packed, full_octets * 8U, columns, out);
#else
  unpack_scalar_tail(packed, 0U, columns, out);
#endif
}

}  // namespace byte_pack
