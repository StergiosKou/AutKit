// Exact GF(2) matrix products over packed 64-bit rows and dense byte matrices
// (low bit = value). Shared by the native Python adapters and fold_css.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../parallel/for_each_index.hpp"
#include "bit_scan.hpp"
#include "byte_row_packing.hpp"
#include "packed_popcount.hpp"
#include "packed_words.hpp"

namespace gf2_matmul {

namespace detail {

// Packs `rows` x `cols` bytes (low bit only) into caller-owned `rows` x `words` words.
inline void pack_rows_into(const std::uint8_t *bytes, std::size_t rows,
                           std::size_t cols, std::uint64_t *packed, std::size_t words) {
  const std::size_t row_words = byte_pack::packed_word_count(cols);
  for (std::size_t row = 0; row < rows; ++row) {
    std::uint64_t *dst = packed + row * words;
    byte_pack::pack_byte_row(bytes + row * cols, cols, cols, dst,
                             byte_pack::BinaryBytePolicy::LowBitIsOne);
    if (words > row_words) {
      std::fill_n(dst + row_words, words - row_words, 0ULL);
    }
  }
}

// Packs `rows` x `cols` bytes (low bit only) into rows of `words` words.
inline std::vector<std::uint64_t> pack_rows(const std::uint8_t *bytes, std::size_t rows,
                                            std::size_t cols, std::size_t words) {
  std::vector<std::uint64_t> packed(rows * words, 0ULL);
  pack_rows_into(bytes, rows, cols, packed.data(), words);
  return packed;
}

static inline void xor_words_8way_scalar(
    std::uint64_t *dst,
    const std::uint64_t *p0, const std::uint64_t *p1,
    const std::uint64_t *p2, const std::uint64_t *p3,
    const std::uint64_t *p4, const std::uint64_t *p5,
    const std::uint64_t *p6, const std::uint64_t *p7,
    std::size_t words) {
  for (std::size_t k = 0U; k < words; ++k) {
    dst[k] ^= ((p0[k] ^ p1[k]) ^ (p2[k] ^ p3[k])) ^
              ((p4[k] ^ p5[k]) ^ (p6[k] ^ p7[k]));
  }
}

#if defined(AUTKIT_SIMD_NEON)
static inline void xor_words_8way_neon(
    std::uint64_t *dst,
    const std::uint64_t *p0, const std::uint64_t *p1,
    const std::uint64_t *p2, const std::uint64_t *p3,
    const std::uint64_t *p4, const std::uint64_t *p5,
    const std::uint64_t *p6, const std::uint64_t *p7,
    std::size_t words) {
  std::size_t k = 0U;
  for (; k + 2U <= words; k += 2U) {
    const uint64x2_t x01 = veorq_u64(vld1q_u64(p0 + k), vld1q_u64(p1 + k));
    const uint64x2_t x23 = veorq_u64(vld1q_u64(p2 + k), vld1q_u64(p3 + k));
    const uint64x2_t x45 = veorq_u64(vld1q_u64(p4 + k), vld1q_u64(p5 + k));
    const uint64x2_t x67 = veorq_u64(vld1q_u64(p6 + k), vld1q_u64(p7 + k));
    const uint64x2_t sum = veorq_u64(veorq_u64(x01, x23), veorq_u64(x45, x67));
    vst1q_u64(dst + k, veorq_u64(vld1q_u64(dst + k), sum));
  }
  if (k < words) {
    dst[k] ^= ((p0[k] ^ p1[k]) ^ (p2[k] ^ p3[k])) ^
              ((p4[k] ^ p5[k]) ^ (p6[k] ^ p7[k]));
  }
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX2)
AUTKIT_AVX2_TARGET static inline void xor_words_8way_avx2(
    std::uint64_t *dst,
    const std::uint64_t *p0, const std::uint64_t *p1,
    const std::uint64_t *p2, const std::uint64_t *p3,
    const std::uint64_t *p4, const std::uint64_t *p5,
    const std::uint64_t *p6, const std::uint64_t *p7,
    std::size_t words) {
  std::size_t k = 0U;
  for (; k + 4U <= words; k += 4U) {
    const __m256i x01 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + k)));
    const __m256i x23 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p3 + k)));
    const __m256i x45 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p4 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p5 + k)));
    const __m256i x67 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p6 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p7 + k)));
    const __m256i sum = _mm256_xor_si256(_mm256_xor_si256(x01, x23),
                                         _mm256_xor_si256(x45, x67));
    const __m256i cur =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + k),
                        _mm256_xor_si256(cur, sum));
  }
  if (k + 2U <= words) {
    const __m128i x01 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + k)));
    const __m128i x23 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p3 + k)));
    const __m128i x45 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p4 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p5 + k)));
    const __m128i x67 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p6 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p7 + k)));
    const __m128i sum =
        _mm_xor_si128(_mm_xor_si128(x01, x23), _mm_xor_si128(x45, x67));
    const __m128i cur =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst + k));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + k),
                     _mm_xor_si128(cur, sum));
    k += 2U;
  }
  if (k < words) {
    dst[k] ^= ((p0[k] ^ p1[k]) ^ (p2[k] ^ p3[k])) ^
              ((p4[k] ^ p5[k]) ^ (p6[k] ^ p7[k]));
  }
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
AUTKIT_AVX512_BWVL_TARGET static inline void xor_words_8way_avx512(
    std::uint64_t *dst,
    const std::uint64_t *p0, const std::uint64_t *p1,
    const std::uint64_t *p2, const std::uint64_t *p3,
    const std::uint64_t *p4, const std::uint64_t *p5,
    const std::uint64_t *p6, const std::uint64_t *p7,
    std::size_t words) {
  std::size_t k = 0U;
  for (; k + 8U <= words; k += 8U) {
    const __m512i x01 =
        _mm512_xor_si512(_mm512_loadu_si512(p0 + k), _mm512_loadu_si512(p1 + k));
    const __m512i x23 =
        _mm512_xor_si512(_mm512_loadu_si512(p2 + k), _mm512_loadu_si512(p3 + k));
    const __m512i x45 =
        _mm512_xor_si512(_mm512_loadu_si512(p4 + k), _mm512_loadu_si512(p5 + k));
    const __m512i x67 =
        _mm512_xor_si512(_mm512_loadu_si512(p6 + k), _mm512_loadu_si512(p7 + k));
    const __m512i sum =
        _mm512_xor_si512(_mm512_xor_si512(x01, x23), _mm512_xor_si512(x45, x67));
    _mm512_storeu_si512(dst + k,
                        _mm512_xor_si512(_mm512_loadu_si512(dst + k), sum));
  }
  if (k + 4U <= words) {
    const __m256i x01 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + k)));
    const __m256i x23 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p3 + k)));
    const __m256i x45 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p4 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p5 + k)));
    const __m256i x67 = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p6 + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p7 + k)));
    const __m256i sum = _mm256_xor_si256(_mm256_xor_si256(x01, x23),
                                         _mm256_xor_si256(x45, x67));
    const __m256i cur =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + k),
                        _mm256_xor_si256(cur, sum));
    k += 4U;
  }
  if (k + 2U <= words) {
    const __m128i x01 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + k)));
    const __m128i x23 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p3 + k)));
    const __m128i x45 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p4 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p5 + k)));
    const __m128i x67 = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p6 + k)),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p7 + k)));
    const __m128i sum =
        _mm_xor_si128(_mm_xor_si128(x01, x23), _mm_xor_si128(x45, x67));
    const __m128i cur =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst + k));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + k),
                     _mm_xor_si128(cur, sum));
    k += 2U;
  }
  if (k < words) {
    dst[k] ^= ((p0[k] ^ p1[k]) ^ (p2[k] ^ p3[k])) ^
              ((p4[k] ^ p5[k]) ^ (p6[k] ^ p7[k]));
  }
}
#endif

struct DefaultMatmulOps {
  static inline void zero_words(std::uint64_t *dst, std::size_t words) {
    packed_words::zero_words(dst, words);
  }
  static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
    packed_words::xor_words(dst, src, words);
  }
  static inline void xor_words_into(std::uint64_t *dst, const std::uint64_t *a,
                                    const std::uint64_t *b, std::size_t words) {
    packed_words::xor_words_into(dst, a, b, words);
  }
  static inline void xor_words_8way(
      std::uint64_t *dst,
      const std::uint64_t *p0, const std::uint64_t *p1,
      const std::uint64_t *p2, const std::uint64_t *p3,
      const std::uint64_t *p4, const std::uint64_t *p5,
      const std::uint64_t *p6, const std::uint64_t *p7,
      std::size_t words) {
#if defined(AUTKIT_SIMD_NEON)
    xor_words_8way_neon(dst, p0, p1, p2, p3, p4, p5, p6, p7, words);
#elif defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
    xor_words_8way_avx512(dst, p0, p1, p2, p3, p4, p5, p6, p7, words);
#elif defined(AUTKIT_SIMD_AVX2_BUILD)
    xor_words_8way_avx2(dst, p0, p1, p2, p3, p4, p5, p6, p7, words);
#else
    xor_words_8way_scalar(dst, p0, p1, p2, p3, p4, p5, p6, p7, words);
#endif
  }
  static inline void pack_low_bit(const std::uint8_t *src, std::size_t cols, std::uint64_t *dst) {
    byte_pack::pack_byte_row(src, cols, cols, dst, byte_pack::BinaryBytePolicy::LowBitIsOne);
  }
  static inline void unpack(const std::uint64_t *src, std::size_t cols, std::uint8_t *dst) {
    byte_pack::unpack_row(src, cols, dst);
  }
};

#if defined(AUTKIT_SIMD_HAS_AVX2)
struct Avx2MatmulOps {
  AUTKIT_AVX2_TARGET static inline void zero_words(std::uint64_t *dst, std::size_t words) {
    packed_words::avx2::zero_words(dst, words);
  }
  AUTKIT_AVX2_TARGET static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
    packed_words::avx2::xor_words(dst, src, words);
  }
  AUTKIT_AVX2_TARGET static inline void xor_words_into(std::uint64_t *dst, const std::uint64_t *a,
                                                       const std::uint64_t *b, std::size_t words) {
    packed_words::avx2::xor_words_into(dst, a, b, words);
  }
  AUTKIT_AVX2_TARGET static inline void xor_words_8way(
      std::uint64_t *dst,
      const std::uint64_t *p0, const std::uint64_t *p1,
      const std::uint64_t *p2, const std::uint64_t *p3,
      const std::uint64_t *p4, const std::uint64_t *p5,
      const std::uint64_t *p6, const std::uint64_t *p7,
      std::size_t words) {
    xor_words_8way_avx2(dst, p0, p1, p2, p3, p4, p5, p6, p7, words);
  }
  AUTKIT_AVX2_TARGET static inline void pack_low_bit(const std::uint8_t *src, std::size_t cols, std::uint64_t *dst) {
    byte_pack::pack_avx2(src, cols, dst, byte_pack::BinaryBytePolicy::LowBitIsOne);
  }
  AUTKIT_AVX2_TARGET static inline void unpack(const std::uint64_t *src, std::size_t cols, std::uint8_t *dst) {
    byte_pack::unpack_avx2(src, cols, dst);
  }
};
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
struct Avx512BwVlMatmulOps {
  AUTKIT_AVX512_BWVL_TARGET static inline void zero_words(std::uint64_t *dst, std::size_t words) {
    packed_words::avx512::zero_words(dst, words);
  }
  AUTKIT_AVX512_BWVL_TARGET static inline void xor_words(std::uint64_t *dst, const std::uint64_t *src,
                                                         std::size_t words) {
    packed_words::avx512::xor_words(dst, src, words);
  }
  AUTKIT_AVX512_BWVL_TARGET static inline void xor_words_into(std::uint64_t *dst, const std::uint64_t *a,
                                                              const std::uint64_t *b, std::size_t words) {
    packed_words::avx512::xor_words_into(dst, a, b, words);
  }
  AUTKIT_AVX512_BWVL_TARGET static inline void xor_words_8way(
      std::uint64_t *dst,
      const std::uint64_t *p0, const std::uint64_t *p1,
      const std::uint64_t *p2, const std::uint64_t *p3,
      const std::uint64_t *p4, const std::uint64_t *p5,
      const std::uint64_t *p6, const std::uint64_t *p7,
      std::size_t words) {
    xor_words_8way_avx512(dst, p0, p1, p2, p3, p4, p5, p6, p7, words);
  }
  AUTKIT_AVX512_BWVL_TARGET static inline void pack_low_bit(const std::uint8_t *src, std::size_t cols,
                                                            std::uint64_t *dst) {
    byte_pack::pack_avx512(src, cols, dst, byte_pack::BinaryBytePolicy::LowBitIsOne);
  }
  AUTKIT_AVX512_BWVL_TARGET static inline void unpack(const std::uint64_t *src, std::size_t cols, std::uint8_t *dst) {
    byte_pack::unpack_avx512(src, cols, dst);
  }
};
#endif

// Lazy 4-bit Method-of-Four-Russians lookup table over `packed_right`, built once after
// enough dense left rows are seen and bounded within `max_table_bytes`.
struct M4riTable4 {
  static constexpr std::size_t kMaxTableBytes = 2U * 1024U * 1024U;
  std::size_t max_table_bytes = kMaxTableBytes;
  std::vector<std::uint64_t> table;
  std::size_t dense_rows_seen = 0U;
  bool built = false;
  bool usable = false;

  template <class Ops = DefaultMatmulOps>
  void prepare_with(const std::uint64_t *right, std::size_t inner, std::size_t row_words) {
    if (built) {
      return;
    }
    built = true;
    const std::size_t blocks = (inner + 3U) / 4U;
    const std::size_t cap_bytes = std::min(max_table_bytes, kMaxTableBytes);
    const std::size_t max_words_total = cap_bytes / sizeof(std::uint64_t);
    if (blocks == 0U || row_words == 0U || row_words > max_words_total / 16U ||
        blocks > (max_words_total / 16U) / row_words) {
      usable = false;
      return;
    }
    table.assign(blocks * 16U * row_words, 0ULL);
    for (std::size_t b = 0U; b < blocks; ++b) {
      std::uint64_t *blk = table.data() + b * 16U * row_words;
      const std::size_t base = b * 4U;
      for (std::size_t bit = 0U; bit < 4U && base + bit < inner; ++bit) {
        const std::uint64_t *src = right + (base + bit) * row_words;
        const std::size_t step = std::size_t{1} << bit;
        for (std::size_t mask = 0U; mask < step; ++mask) {
          Ops::xor_words_into(blk + (mask | step) * row_words, blk + mask * row_words, src, row_words);
        }
      }
    }
    usable = true;
  }

  void prepare(const std::uint64_t *right, std::size_t inner, std::size_t row_words) {
    prepare_with<DefaultMatmulOps>(right, inner, row_words);
  }
};

// acc = XOR of right rows selected by the low bits of left_row.
// Packs `left_row` via SIMD byte packing; sparse rows iterate set bits via ctz64 while dense
// rows reuse the 4-bit M4RI table once `min_dense_before_build` dense rows have been observed.
template <class Ops = DefaultMatmulOps>
inline void accumulate_row_fast_with(const std::uint8_t *left_row, std::size_t inner,
                                     const std::uint64_t *right, std::size_t words,
                                     std::vector<std::uint64_t> &left_packed,
                                     M4riTable4 &m4ri, bool allow_m4ri,
                                     std::size_t min_dense_before_build,
                                     std::uint64_t *acc) {
  Ops::zero_words(acc, words);
  if (inner == 0U || words == 0U) {
    return;
  }
  Ops::pack_low_bit(left_row, inner, left_packed.data());
  const std::size_t left_words = left_packed.size();
  std::size_t weight = 0U;
  if (allow_m4ri) {
    for (std::size_t lw = 0U; lw < left_words; ++lw) {
      weight += static_cast<std::size_t>(packed_popcount::popcount64(left_packed[lw]));
    }
  }
  if (allow_m4ri && weight * 4U > inner) {
    m4ri.dense_rows_seen += 1U;
    if (m4ri.dense_rows_seen >= min_dense_before_build) {
      m4ri.prepare_with<Ops>(right, inner, words);
    }
    if (m4ri.usable) {
      for (std::size_t lw = 0U; lw < left_words; ++lw) {
        std::uint64_t bits = left_packed[lw];
        if (bits == 0ULL) {
          continue;
        }
        const std::size_t blk_base = lw * 16U;
        for (std::size_t nib = 0U; bits != 0ULL; ++nib, bits >>= 4U) {
          const std::size_t code = static_cast<std::size_t>(bits & 0xFULL);
          if (code != 0U) {
            Ops::xor_words(acc, m4ri.table.data() + ((blk_base + nib) * 16U + code) * words, words);
          }
        }
      }
      return;
    }
  }
  for (std::size_t lw = 0U; lw < left_words; ++lw) {
    std::uint64_t bits = left_packed[lw];
    const std::size_t base = lw << 6U;
    while (bits != 0ULL) {
      const std::size_t pivot = base + static_cast<std::size_t>(bit_scan::ctz64(bits));
      Ops::xor_words(acc, right + pivot * words, words);
      bits &= bits - 1ULL;
    }
  }
}

inline void accumulate_row_fast(const std::uint8_t *left_row, std::size_t inner,
                                const std::uint64_t *right, std::size_t words,
                                std::vector<std::uint64_t> &left_packed,
                                M4riTable4 &m4ri, bool allow_m4ri,
                                std::size_t min_dense_before_build,
                                std::uint64_t *acc) {
  accumulate_row_fast_with<DefaultMatmulOps>(
      left_row, inner, right, words, left_packed, m4ri, allow_m4ri, min_dense_before_build, acc);
}

#if defined(AUTKIT_SIMD_HAS_AVX2)
AUTKIT_AVX2_TARGET static inline void matmul_xor_packed_right_avx2(
    const std::uint8_t *left, const std::uint64_t *packed_right, std::uint8_t *out,
    std::size_t rows, std::size_t inner, std::size_t cols, std::size_t words,
    std::vector<std::uint64_t> &left_packed, std::vector<std::uint64_t> &acc,
    M4riTable4 &m4ri, bool allow_m4ri) {
  for (std::size_t row = 0; row < rows; ++row) {
    accumulate_row_fast_with<Avx2MatmulOps>(
        left + row * inner, inner, packed_right, words, left_packed, m4ri, allow_m4ri, 1U, acc.data());
    Avx2MatmulOps::unpack(acc.data(), cols, out + row * cols);
  }
}

AUTKIT_AVX2_TARGET static inline bool matmul_is_zero_xor_packed_right_avx2(
    const std::uint8_t *left, const std::uint64_t *packed_right,
    std::size_t rows, std::size_t inner, std::size_t words,
    std::vector<std::uint64_t> &left_packed, std::vector<std::uint64_t> &acc,
    M4riTable4 &m4ri, bool allow_m4ri) {
  for (std::size_t row = 0; row < rows; ++row) {
    accumulate_row_fast_with<Avx2MatmulOps>(
        left + row * inner, inner, packed_right, words, left_packed, m4ri, allow_m4ri, 4U, acc.data());
    for (std::uint64_t word : acc) {
      if (word != 0ULL) return false;
    }
  }
  return true;
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
AUTKIT_AVX512_BWVL_TARGET static inline void matmul_xor_packed_right_avx512(
    const std::uint8_t *left, const std::uint64_t *packed_right, std::uint8_t *out,
    std::size_t rows, std::size_t inner, std::size_t cols, std::size_t words,
    std::vector<std::uint64_t> &left_packed, std::vector<std::uint64_t> &acc,
    M4riTable4 &m4ri, bool allow_m4ri) {
  for (std::size_t row = 0; row < rows; ++row) {
    accumulate_row_fast_with<Avx512BwVlMatmulOps>(
        left + row * inner, inner, packed_right, words, left_packed, m4ri, allow_m4ri, 1U, acc.data());
    Avx512BwVlMatmulOps::unpack(acc.data(), cols, out + row * cols);
  }
}

AUTKIT_AVX512_BWVL_TARGET static inline bool matmul_is_zero_xor_packed_right_avx512(
    const std::uint8_t *left, const std::uint64_t *packed_right,
    std::size_t rows, std::size_t inner, std::size_t words,
    std::vector<std::uint64_t> &left_packed, std::vector<std::uint64_t> &acc,
    M4riTable4 &m4ri, bool allow_m4ri) {
  for (std::size_t row = 0; row < rows; ++row) {
    accumulate_row_fast_with<Avx512BwVlMatmulOps>(
        left + row * inner, inner, packed_right, words, left_packed, m4ri, allow_m4ri, 4U, acc.data());
    for (std::uint64_t word : acc) {
      if (word != 0ULL) return false;
    }
  }
  return true;
}
#endif

// Core Four-Russians packed matrix product over row block `[begin, end)`:
// builds up to eight 256-entry Gray-code byte tables per 64-bit word of `left`
// and fuses all eight byte lookups per full word via `Ops::xor_words_8way`.
template <class Ops>
inline void matmul_packed_block_impl(const std::uint64_t *left,
                                     std::size_t begin,
                                     std::size_t end,
                                     std::size_t inner,
                                     std::size_t left_words,
                                     const std::uint64_t *right,
                                     std::size_t right_words,
                                     std::uint64_t *out,
                                     std::uint64_t *tables) {
  constexpr std::size_t kMaxTileWords = 64U;
  Ops::zero_words(out + begin * right_words, (end - begin) * right_words);
  const std::size_t active_left_words = std::min(left_words, (inner + 63U) >> 6U);
  if (active_left_words == 0U) {
    return;
  }
  const std::uint64_t last_word_mask =
      (inner & 63U) == 0U ? ~0ULL : ((1ULL << (inner & 63U)) - 1ULL);
  for (std::size_t col_off = 0U; col_off < right_words; col_off += kMaxTileWords) {
    const std::size_t width = std::min(kMaxTileWords, right_words - col_off);
    for (std::size_t w = 0U; w < active_left_words; ++w) {
      const std::size_t base = w << 6U;
      int used = 0;
      for (int t = 0; t < 8; ++t) {
        const std::size_t first = base + static_cast<std::size_t>(t) * 8U;
        if (first >= inner) break;
        used = t + 1;
        std::uint64_t *table = tables + static_cast<std::size_t>(t) * 256U * width;
        Ops::zero_words(table, width);
        for (std::size_t v = 1U; v < 256U; ++v) {
          const auto low = static_cast<std::size_t>(bit_scan::ctz64(static_cast<std::uint64_t>(v)));
          std::uint64_t *entry = table + v * width;
          const std::uint64_t *previous = table + (v & (v - 1U)) * width;
          if (first + low < inner) {
            Ops::xor_words_into(entry, previous, right + (first + low) * right_words + col_off, width);
          } else {
            std::memcpy(entry, previous, width * sizeof(std::uint64_t));
          }
        }
      }
      if (used == 8) {
        const std::uint64_t *const t0 = tables;
        const std::uint64_t *const t1 = tables + 1U * 256U * width;
        const std::uint64_t *const t2 = tables + 2U * 256U * width;
        const std::uint64_t *const t3 = tables + 3U * 256U * width;
        const std::uint64_t *const t4 = tables + 4U * 256U * width;
        const std::uint64_t *const t5 = tables + 5U * 256U * width;
        const std::uint64_t *const t6 = tables + 6U * 256U * width;
        const std::uint64_t *const t7 = tables + 7U * 256U * width;
        for (std::size_t i = begin; i < end; ++i) {
          std::uint64_t word = left[i * left_words + w];
          if (w + 1U == active_left_words) word &= last_word_mask;
          if (word == 0ULL) continue;
          Ops::xor_words_8way(
              out + i * right_words + col_off,
              t0 + static_cast<std::size_t>(word & 0xffULL) * width,
              t1 + static_cast<std::size_t>((word >> 8U) & 0xffULL) * width,
              t2 + static_cast<std::size_t>((word >> 16U) & 0xffULL) * width,
              t3 + static_cast<std::size_t>((word >> 24U) & 0xffULL) * width,
              t4 + static_cast<std::size_t>((word >> 32U) & 0xffULL) * width,
              t5 + static_cast<std::size_t>((word >> 40U) & 0xffULL) * width,
              t6 + static_cast<std::size_t>((word >> 48U) & 0xffULL) * width,
              t7 + static_cast<std::size_t>((word >> 56U) & 0xffULL) * width,
              width);
        }
      } else {
        for (std::size_t i = begin; i < end; ++i) {
          std::uint64_t word = left[i * left_words + w];
          if (w + 1U == active_left_words) word &= last_word_mask;
          if (word == 0ULL) continue;
          std::uint64_t *dst = out + i * right_words + col_off;
          for (int t = 0; t < used; ++t) {
            const auto byte = static_cast<std::size_t>((word >> (8 * t)) & 0xffULL);
            if (byte != 0U) {
              Ops::xor_words(dst, tables + (static_cast<std::size_t>(t) * 256U + byte) * width, width);
            }
          }
        }
      }
    }
  }
}

#if defined(AUTKIT_SIMD_HAS_AVX2)
AUTKIT_AVX2_TARGET static inline void matmul_packed_block_avx2(
    const std::uint64_t *left, std::size_t begin, std::size_t end,
    std::size_t inner, std::size_t left_words,
    const std::uint64_t *right, std::size_t right_words,
    std::uint64_t *out, std::uint64_t *tables) {
  matmul_packed_block_impl<Avx2MatmulOps>(
      left, begin, end, inner, left_words, right, right_words, out, tables);
}
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
AUTKIT_AVX512_BWVL_TARGET static inline void matmul_packed_block_avx512(
    const std::uint64_t *left, std::size_t begin, std::size_t end,
    std::size_t inner, std::size_t left_words,
    const std::uint64_t *right, std::size_t right_words,
    std::uint64_t *out, std::uint64_t *tables) {
  matmul_packed_block_impl<Avx512BwVlMatmulOps>(
      left, begin, end, inner, left_words, right, right_words, out, tables);
}
#endif

enum class RuntimeSimdTier : std::uint8_t { Default = 0, Avx2 = 1, Avx512 = 2 };

static inline RuntimeSimdTier select_runtime_simd_tier() {
#if !defined(AUTKIT_SIMD_NEON) && !defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
#if defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
  if (autkit_simd::cpu_has_avx512_bwvl()) {
    return RuntimeSimdTier::Avx512;
  }
#endif
#if defined(AUTKIT_SIMD_AVX2_RUNTIME)
  if (autkit_simd::cpu_has_avx2()) {
    return RuntimeSimdTier::Avx2;
  }
#endif
#endif
  return RuntimeSimdTier::Default;
}

}  // namespace detail

// Packed GF(2) matrix product `out = left * right` (`left` is `rows` x `inner`
// with row stride `left_words`; `right` is `inner` x `right_words`; `out` is
// `rows` x `right_words` and is overwritten). Dispatches once per matrix
// multiply to the widest available SIMD tier (512-bit AVX-512 BW/VL, 256-bit
// AVX2, 128-bit NEON, or scalar).
inline void matmul_packed(const std::uint64_t *left,
                          std::size_t rows,
                          std::size_t inner,
                          std::size_t left_words,
                          const std::uint64_t *right,
                          std::size_t right_words,
                          std::uint64_t *out,
                          int threads = 1) {
  if (rows == 0U || right_words == 0U) {
    return;
  }
  if (inner == 0U || left_words == 0U) {
    std::fill_n(out, rows * right_words, 0ULL);
    return;
  }
  constexpr std::size_t kMaxTileWords = 64U;
  constexpr std::size_t kMinBlockRows = 512U;
  const std::size_t table_width = std::min(kMaxTileWords, right_words);
  const std::size_t blocks =
      threads > 1 ? std::max<std::size_t>(1U, std::min<std::size_t>(64U, rows / kMinBlockRows)) : 1U;
  const std::size_t block_rows = (rows + blocks - 1U) / blocks;
  [[maybe_unused]] const detail::RuntimeSimdTier tier = detail::select_runtime_simd_tier();
  native_parallel::for_each_index(
      static_cast<int>(blocks), threads > 1, std::max(1, threads), [&](int index) {
        const std::size_t begin = static_cast<std::size_t>(index) * block_rows;
        const std::size_t end = std::min(rows, begin + block_rows);
        if (begin >= end) {
          return;
        }
        std::vector<std::uint64_t> tables(8U * 256U * table_width, 0ULL);
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
        if (tier == detail::RuntimeSimdTier::Avx512) {
          detail::matmul_packed_block_avx512(
              left, begin, end, inner, left_words, right, right_words, out, tables.data());
          return;
        }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
        if (tier == detail::RuntimeSimdTier::Avx2) {
          detail::matmul_packed_block_avx2(
              left, begin, end, inner, left_words, right, right_words, out, tables.data());
          return;
        }
#endif
        detail::matmul_packed_block_impl<detail::DefaultMatmulOps>(
            left, begin, end, inner, left_words, right, right_words, out, tables.data());
      });
}

inline void matmul_packed(const std::uint64_t *left,
                          std::size_t rows,
                          std::size_t inner,
                          const std::uint64_t *right,
                          std::size_t right_words,
                          std::uint64_t *out,
                          int threads = 1) {
  matmul_packed(left, rows, inner, byte_pack::packed_word_count(inner), right, right_words, out, threads);
}

inline void matmul_xor_packed_right(
    const std::uint8_t *left,
    const std::uint64_t *packed_right,
    std::uint8_t *out,
    std::size_t rows,
    std::size_t inner,
    std::size_t cols,
    std::size_t words,
    std::size_t max_table_bytes = detail::M4riTable4::kMaxTableBytes) {
  if (rows == 0U || cols == 0U) {
    return;
  }
  if (inner == 0U) {
    std::memset(out, 0, rows * cols);
    return;
  }
  std::vector<std::uint64_t> left_packed(byte_pack::packed_word_count(inner), 0ULL);
  std::vector<std::uint64_t> acc(words, 0ULL);
  detail::M4riTable4 m4ri;
  m4ri.max_table_bytes = max_table_bytes;
  const bool allow_m4ri = rows >= 16U && inner >= 16U && max_table_bytes > 0U;
  [[maybe_unused]] const detail::RuntimeSimdTier tier = detail::select_runtime_simd_tier();
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (tier == detail::RuntimeSimdTier::Avx512) {
    detail::matmul_xor_packed_right_avx512(
        left, packed_right, out, rows, inner, cols, words, left_packed, acc, m4ri, allow_m4ri);
    return;
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (tier == detail::RuntimeSimdTier::Avx2) {
    detail::matmul_xor_packed_right_avx2(
        left, packed_right, out, rows, inner, cols, words, left_packed, acc, m4ri, allow_m4ri);
    return;
  }
#endif
  for (std::size_t row = 0; row < rows; ++row) {
    detail::accumulate_row_fast(left + row * inner, inner, packed_right, words, left_packed, m4ri,
                                allow_m4ri, 1U, acc.data());
    byte_pack::unpack_row(acc.data(), cols, out + row * cols);
  }
}

inline void matmul_xor_rows(
    const std::uint8_t *left,
    const std::uint8_t *right,
    std::uint8_t *out,
    std::size_t rows,
    std::size_t inner,
    std::size_t cols,
    std::size_t max_table_bytes = detail::M4riTable4::kMaxTableBytes) {
  if (rows == 0U || cols == 0U) {
    return;
  }
  if (inner == 0U) {
    std::memset(out, 0, rows * cols);
    return;
  }
  const std::size_t words = byte_pack::packed_word_count(cols);
  const std::vector<std::uint64_t> packed_right = detail::pack_rows(right, inner, cols, words);
  matmul_xor_packed_right(left, packed_right.data(), out, rows, inner, cols, words, max_table_bytes);
}

inline bool matmul_is_zero_xor_packed_right(
    const std::uint8_t *left,
    const std::uint64_t *packed_right,
    std::size_t rows,
    std::size_t inner,
    std::size_t words,
    std::size_t max_table_bytes = detail::M4riTable4::kMaxTableBytes) {
  if (rows == 0U || inner == 0U || words == 0U) {
    return true;
  }
  std::vector<std::uint64_t> left_packed(byte_pack::packed_word_count(inner), 0ULL);
  std::vector<std::uint64_t> acc(words, 0ULL);
  detail::M4riTable4 m4ri;
  m4ri.max_table_bytes = max_table_bytes;
  const bool allow_m4ri = rows >= 16U && inner >= 16U && max_table_bytes > 0U;
  [[maybe_unused]] const detail::RuntimeSimdTier tier = detail::select_runtime_simd_tier();
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (tier == detail::RuntimeSimdTier::Avx512) {
    return detail::matmul_is_zero_xor_packed_right_avx512(
        left, packed_right, rows, inner, words, left_packed, acc, m4ri, allow_m4ri);
  }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (tier == detail::RuntimeSimdTier::Avx2) {
    return detail::matmul_is_zero_xor_packed_right_avx2(
        left, packed_right, rows, inner, words, left_packed, acc, m4ri, allow_m4ri);
  }
#endif
  for (std::size_t row = 0; row < rows; ++row) {
    // Wait until 4 dense rows pass zero-check before amortizing M4RI table construction so early exits pay zero build cost.
    detail::accumulate_row_fast(left + row * inner, inner, packed_right, words, left_packed, m4ri,
                                allow_m4ri, 4U, acc.data());
    for (std::uint64_t word : acc) {
      if (word != 0ULL) return false;
    }
  }
  return true;
}

inline bool matmul_is_zero_xor_rows(
    const std::uint8_t *left,
    const std::uint8_t *right,
    std::size_t rows,
    std::size_t inner,
    std::size_t cols,
    std::size_t max_table_bytes = detail::M4riTable4::kMaxTableBytes) {
  if (rows == 0U || inner == 0U || cols == 0U) {
    return true;
  }
  const std::size_t words = byte_pack::packed_word_count(cols);
  const std::vector<std::uint64_t> packed_right = detail::pack_rows(right, inner, cols, words);
  return matmul_is_zero_xor_packed_right(left, packed_right.data(), rows, inner, words, max_table_bytes);
}

}  // namespace gf2_matmul
