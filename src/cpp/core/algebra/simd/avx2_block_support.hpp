// Block-support (tb > 1) weights: AVX2 kernel for four support words at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include "avx2_popcount.hpp"
#include "cpu_features.hpp"
#include "scalar_block_support.hpp"

#if defined(AUTKIT_SIMD_HAS_AVX2)
namespace packed_block_support {

template <bool Xor>
AUTKIT_AVX2_TARGET static inline __m256i load_avx2_words(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t index) {
  const __m256i va =
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + index));
  if constexpr (Xor) {
    return _mm256_xor_si256(
        va, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + index)));
  }
  return va;
}

template <bool Xor>
AUTKIT_AVX2_TARGET static inline __m256i slice_avx2_block(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t q, unsigned s,
    __m128i rshift, __m128i lshift) {
  const __m256i part = load_avx2_words<Xor>(a, b, q);
  if (s == 0U) {
    return part;
  }
  return _mm256_or_si256(
      _mm256_srl_epi64(part, rshift),
      _mm256_sll_epi64(load_avx2_words<Xor>(a, b, q + 1U), lshift));
}

template <bool Xor, int Tb>
AUTKIT_AVX2_TARGET static inline __m256i support_avx2_group(
    const std::uint64_t *a, const std::uint64_t *b, const Geometry &g,
    std::size_t word, const __m128i *rshift, const __m128i *lshift) {
  // Block 0 always starts at bit 0 (first[0] == 0, shift[0] == 0).
  __m256i support = load_avx2_words<Xor>(a, b, word);
  if constexpr (Tb == 2) {
    support = _mm256_or_si256(
        support, slice_avx2_block<Xor>(a, b, g.first[1] + word, g.shift[1],
                                       rshift[1], lshift[1]));
  } else if constexpr (Tb == 3) {
    const __m256i p1 = slice_avx2_block<Xor>(a, b, g.first[1] + word,
                                             g.shift[1], rshift[1], lshift[1]);
    const __m256i p2 = slice_avx2_block<Xor>(a, b, g.first[2] + word,
                                             g.shift[2], rshift[2], lshift[2]);
    support = _mm256_or_si256(support, _mm256_or_si256(p1, p2));
  } else {
    for (int block = 1; block < g.tb; ++block) {
      support = _mm256_or_si256(
          support,
          slice_avx2_block<Xor>(a, b, g.first[block] + word, g.shift[block],
                                rshift[block], lshift[block]));
    }
  }
  return support;
}

template <bool Xor, int Tb>
AUTKIT_AVX2_TARGET static inline int support_capped_avx2_vec(
    const std::uint64_t *a, const std::uint64_t *b, const Geometry &g, int cap,
    std::size_t &word, int weight) {
  const __m256i table = packed_popcount::nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  __m128i rshift[Geometry::kMaxVectorBlocks] = {};
  __m128i lshift[Geometry::kMaxVectorBlocks] = {};
  for (int block = 1; block < g.tb; ++block) {
    const unsigned s = g.shift[block];
    if (s != 0U) {
      rshift[block] = _mm_cvtsi32_si128(static_cast<int>(s));
      lshift[block] = _mm_cvtsi32_si128(static_cast<int>(64U - s));
    }
  }

  // Uncapped / large-headroom fast path: accumulate up to 16 vectors (64
  // support words, max byte sum 16 * 8 = 128 <= 255) before each `vpsadbw`
  // fold, reducing across lanes once at the end.
  if (weight < cap &&
      g.vector_end - word <= static_cast<std::size_t>(cap - 1 - weight) / 64U) {
    __m256i total = zero;
    while (word + 64U <= g.vector_end) {
      __m256i local0 = zero;
      __m256i local1 = zero;
      for (int iter = 0; iter < 8; ++iter, word += 8U) {
        const __m256i s0 =
            support_avx2_group<Xor, Tb>(a, b, g, word, rshift, lshift);
        const __m256i s1 =
            support_avx2_group<Xor, Tb>(a, b, g, word + 4U, rshift, lshift);
        local0 = _mm256_add_epi8(
            local0,
            packed_popcount::byte_counts_avx2(s0, table, low_nibble_mask));
        local1 = _mm256_add_epi8(
            local1,
            packed_popcount::byte_counts_avx2(s1, table, low_nibble_mask));
      }
      total = _mm256_add_epi64(
          total, _mm256_sad_epu8(_mm256_add_epi8(local0, local1), zero));
    }
    if (word + 4U <= g.vector_end) {
      __m256i local = zero;
      for (; word + 4U <= g.vector_end; word += 4U) {
        const __m256i s =
            support_avx2_group<Xor, Tb>(a, b, g, word, rshift, lshift);
        local = _mm256_add_epi8(
            local,
            packed_popcount::byte_counts_avx2(s, table, low_nibble_mask));
      }
      total = _mm256_add_epi64(total, _mm256_sad_epu8(local, zero));
    }
    return weight + packed_popcount::reduce_lanes_avx2(total);
  }

  // Batched 16-support-word step (1024 support bits): max byte lane sum is
  // 4 * 8 = 32 <= 255, and cannot reach cap while cap - weight > 1024.
  while (word + 16U <= g.vector_end && weight < cap && cap - weight > 1024) {
    const __m256i s0 =
        support_avx2_group<Xor, Tb>(a, b, g, word, rshift, lshift);
    const __m256i s1 =
        support_avx2_group<Xor, Tb>(a, b, g, word + 4U, rshift, lshift);
    const __m256i s2 =
        support_avx2_group<Xor, Tb>(a, b, g, word + 8U, rshift, lshift);
    const __m256i s3 =
        support_avx2_group<Xor, Tb>(a, b, g, word + 12U, rshift, lshift);
    const __m256i c01 = _mm256_add_epi8(
        packed_popcount::byte_counts_avx2(s0, table, low_nibble_mask),
        packed_popcount::byte_counts_avx2(s1, table, low_nibble_mask));
    const __m256i c23 = _mm256_add_epi8(
        packed_popcount::byte_counts_avx2(s2, table, low_nibble_mask),
        packed_popcount::byte_counts_avx2(s3, table, low_nibble_mask));
    weight += packed_popcount::reduce_lanes_avx2(
        _mm256_sad_epu8(_mm256_add_epi8(c01, c23), zero));
    word += 16U;
  }

  for (; word + 4U <= g.vector_end; word += 4U) {
    const __m256i support =
        support_avx2_group<Xor, Tb>(a, b, g, word, rshift, lshift);
    const __m256i sad = _mm256_sad_epu8(
        packed_popcount::byte_counts_avx2(support, table, low_nibble_mask),
        zero);
    const int total4 = packed_popcount::reduce_lanes_avx2(sad);
    if (weight < cap && total4 < cap - weight) {
      weight += total4;
      continue;
    }
    const __m128i lo = _mm256_castsi256_si128(sad);
    weight += _mm_cvtsi128_si32(lo);
    if (weight >= cap) return weight;
    weight += _mm_cvtsi128_si32(_mm_unpackhi_epi64(lo, lo));
    if (weight >= cap) return weight;
    const __m128i hi = _mm256_extracti128_si256(sad, 1);
    weight += _mm_cvtsi128_si32(hi);
    if (weight >= cap) return weight;
    weight += _mm_cvtsi128_si32(_mm_unpackhi_epi64(hi, hi));
    if (weight >= cap) return weight;
  }
  return weight;
}

template <bool Xor, class Src>
static inline int support_capped_avx2(const std::uint64_t *a,
                                      const std::uint64_t *b, const Src &src,
                                      const Geometry &g, int cap) {
  std::size_t word = 0U;
  int weight = 0;
  // When all vector words cannot reach `cap`, start at word 0 so aligned
  // widths (e.g. 8, 12, 16 support words) avoid an extra scalar head + tail.
  const bool uncapped_vec =
      cap > 0 && g.vector_end <= static_cast<std::size_t>(cap - 1) / 64U;
  if (!uncapped_vec) {
    weight = support_capped_scalar(src, g, cap, 0U, 0, 1U);
    if (weight >= cap) return weight;
    word = 1U;
  }
  if (g.tb <= Geometry::kMaxVectorBlocks && word + 4U <= g.vector_end) {
    if (g.tb == 2) {
      weight = support_capped_avx2_vec<Xor, 2>(a, b, g, cap, word, weight);
    } else if (g.tb == 3) {
      weight = support_capped_avx2_vec<Xor, 3>(a, b, g, cap, word, weight);
    } else {
      weight = support_capped_avx2_vec<Xor, 0>(a, b, g, cap, word, weight);
    }
    if (weight >= cap) return weight;
  }
  return support_capped_scalar(src, g, cap, word, weight);
}

template <int Tb>
AUTKIT_AVX2_TARGET static inline HammingAndSupport
hamming_and_support_avx2_vec(const std::uint64_t *row, const Geometry &g,
                             std::size_t &word) {
  const __m256i table = packed_popcount::nibble_count_table();
  const __m256i low_nibble_mask = _mm256_set1_epi8(0x0f);
  const __m256i zero = _mm256_setzero_si256();
  __m128i rshift[Geometry::kMaxVectorBlocks] = {};
  __m128i lshift[Geometry::kMaxVectorBlocks] = {};
  for (int block = 1; block < g.tb; ++block) {
    const unsigned s = g.shift[block];
    if (s != 0U) {
      rshift[block] = _mm_cvtsi32_si128(static_cast<int>(s));
      lshift[block] = _mm_cvtsi32_si128(static_cast<int>(64U - s));
    }
  }
  __m256i total_ham = zero;
  __m256i total_sup = zero;
  // Max groups per byte-accumulator flush: keeps byte lanes <= 192 <= 255.
  constexpr int kBatch = (Tb == 2) ? 12 : (Tb == 3 ? 8 : 4);
  while (word + 4U <= g.vector_end) {
    __m256i local_ham = zero;
    __m256i local_sup = zero;
    for (int iter = 0; iter < kBatch && word + 4U <= g.vector_end;
         ++iter, word += 4U) {
      __m256i support = load_avx2_words<false>(row, nullptr, word);
      local_ham = _mm256_add_epi8(
          local_ham,
          packed_popcount::byte_counts_avx2(support, table, low_nibble_mask));
      if constexpr (Tb == 2) {
        const __m256i p1 = slice_avx2_block<false>(
            row, nullptr, g.first[1] + word, g.shift[1], rshift[1], lshift[1]);
        local_ham = _mm256_add_epi8(
            local_ham,
            packed_popcount::byte_counts_avx2(p1, table, low_nibble_mask));
        support = _mm256_or_si256(support, p1);
      } else if constexpr (Tb == 3) {
        const __m256i p1 = slice_avx2_block<false>(
            row, nullptr, g.first[1] + word, g.shift[1], rshift[1], lshift[1]);
        const __m256i p2 = slice_avx2_block<false>(
            row, nullptr, g.first[2] + word, g.shift[2], rshift[2], lshift[2]);
        local_ham = _mm256_add_epi8(
            local_ham,
            _mm256_add_epi8(
                packed_popcount::byte_counts_avx2(p1, table, low_nibble_mask),
                packed_popcount::byte_counts_avx2(p2, table, low_nibble_mask)));
        support = _mm256_or_si256(support, _mm256_or_si256(p1, p2));
      } else {
        for (int block = 1; block < g.tb; ++block) {
          const __m256i part = slice_avx2_block<false>(
              row, nullptr, g.first[block] + word, g.shift[block],
              rshift[block], lshift[block]);
          local_ham = _mm256_add_epi8(
              local_ham,
              packed_popcount::byte_counts_avx2(part, table, low_nibble_mask));
          support = _mm256_or_si256(support, part);
        }
      }
      local_sup = _mm256_add_epi8(
          local_sup,
          packed_popcount::byte_counts_avx2(support, table, low_nibble_mask));
    }
    total_ham = _mm256_add_epi64(total_ham, _mm256_sad_epu8(local_ham, zero));
    total_sup = _mm256_add_epi64(total_sup, _mm256_sad_epu8(local_sup, zero));
  }
  return HammingAndSupport{packed_popcount::reduce_lanes_avx2(total_ham),
                           packed_popcount::reduce_lanes_avx2(total_sup)};
}

static inline HammingAndSupport hamming_and_support_avx2(
    const std::uint64_t *row, const Geometry &g) {
  HammingAndSupport out;
  std::size_t word = 0U;
  if (g.tb <= Geometry::kMaxVectorBlocks && word + 4U <= g.vector_end) {
    if (g.tb == 2) {
      out = hamming_and_support_avx2_vec<2>(row, g, word);
    } else if (g.tb == 3) {
      out = hamming_and_support_avx2_vec<3>(row, g, word);
    } else {
      out = hamming_and_support_avx2_vec<0>(row, g, word);
    }
  }
  return hamming_and_support_scalar(row, g, word, out);
}

}  // namespace packed_block_support
#endif
