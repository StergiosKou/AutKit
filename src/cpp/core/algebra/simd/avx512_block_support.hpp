// Block-support (tb > 1) weights: AVX-512 VPOPCNTDQ kernel for eight support words.
#pragma once

#include <cstddef>
#include <cstdint>
#include "cpu_features.hpp"
#include "scalar_block_support.hpp"

#if defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
namespace packed_block_support {

template <bool Xor>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i load_avx512_words(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t index) {
  const __m512i va = _mm512_loadu_si512(a + index);
  if constexpr (Xor) {
    return _mm512_xor_si512(va, _mm512_loadu_si512(b + index));
  }
  return va;
}

template <bool Xor>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i slice_avx512_block(
    const std::uint64_t *a, const std::uint64_t *b, std::size_t q, unsigned s,
    __m128i rshift, __m128i lshift) {
  const __m512i part = load_avx512_words<Xor>(a, b, q);
  if (s == 0U) {
    return part;
  }
  return _mm512_or_si512(
      _mm512_srl_epi64(part, rshift),
      _mm512_sll_epi64(load_avx512_words<Xor>(a, b, q + 1U), lshift));
}

template <bool Xor, int Tb>
AUTKIT_AVX512_POPCNT_TARGET static inline __m512i support_avx512_group(
    const std::uint64_t *a, const std::uint64_t *b, const Geometry &g,
    std::size_t word, const __m128i (&rshift)[Geometry::kMaxVectorBlocks],
    const __m128i (&lshift)[Geometry::kMaxVectorBlocks]) {
  const __m512i p0 = load_avx512_words<Xor>(a, b, word);
  if constexpr (Tb == 2) {
    return _mm512_or_si512(
        p0, slice_avx512_block<Xor>(a, b, g.first[1] + word, g.shift[1],
                                    rshift[1], lshift[1]));
  } else if constexpr (Tb == 3) {
    const __m512i p1 = slice_avx512_block<Xor>(
        a, b, g.first[1] + word, g.shift[1], rshift[1], lshift[1]);
    const __m512i p2 = slice_avx512_block<Xor>(
        a, b, g.first[2] + word, g.shift[2], rshift[2], lshift[2]);
    // 0xFE is the 3-input OR truth table (p0 | p1 | p2) in one vpternlogq.
    return _mm512_ternarylogic_epi64(p0, p1, p2, 0xFE);
  } else {
    __m512i support = p0;
    for (int block = 1; block < g.tb; ++block) {
      support = _mm512_or_si512(
          support,
          slice_avx512_block<Xor>(a, b, g.first[block] + word, g.shift[block],
                                  rshift[block], lshift[block]));
    }
    return support;
  }
}

template <bool Xor, int Tb>
AUTKIT_AVX512_POPCNT_TARGET static inline int support_capped_avx512_vec(
    const std::uint64_t *a, const std::uint64_t *b, const Geometry &g, int cap,
    std::size_t &word, int weight) {
  __m128i rshift[Geometry::kMaxVectorBlocks] = {};
  __m128i lshift[Geometry::kMaxVectorBlocks] = {};
  for (int block = 1; block < g.tb; ++block) {
    const unsigned s = g.shift[block];
    if (s != 0U) {
      rshift[block] = _mm_cvtsi32_si128(static_cast<int>(s));
      lshift[block] = _mm_cvtsi32_si128(static_cast<int>(64U - s));
    }
  }
  // Uncapped / large-headroom fast path: accumulate all 8-word groups in
  // vector registers and reduce once when the remaining vector groups cannot
  // reach `cap`.
  if (weight < cap &&
      g.vector_end - word <= static_cast<std::size_t>(cap - 1 - weight) / 64U) {
    __m512i vtotal0 = _mm512_setzero_si512();
    __m512i vtotal1 = _mm512_setzero_si512();
    for (; word + 16U <= g.vector_end; word += 16U) {
      vtotal0 = _mm512_add_epi64(
          vtotal0, _mm512_popcnt_epi64(support_avx512_group<Xor, Tb>(
                       a, b, g, word, rshift, lshift)));
      vtotal1 = _mm512_add_epi64(
          vtotal1, _mm512_popcnt_epi64(support_avx512_group<Xor, Tb>(
                       a, b, g, word + 8U, rshift, lshift)));
    }
    for (; word + 8U <= g.vector_end; word += 8U) {
      vtotal0 = _mm512_add_epi64(
          vtotal0, _mm512_popcnt_epi64(support_avx512_group<Xor, Tb>(
                       a, b, g, word, rshift, lshift)));
    }
    return weight + static_cast<int>(
                        _mm512_reduce_add_epi64(_mm512_add_epi64(vtotal0, vtotal1)));
  }

  // Batched 32-support-word step (2048 support bits) while cap - weight > 2048.
  while (word + 32U <= g.vector_end && weight < cap && cap - weight > 2048) {
    const __m512i c0 = _mm512_popcnt_epi64(
        support_avx512_group<Xor, Tb>(a, b, g, word, rshift, lshift));
    const __m512i c1 = _mm512_popcnt_epi64(
        support_avx512_group<Xor, Tb>(a, b, g, word + 8U, rshift, lshift));
    const __m512i c2 = _mm512_popcnt_epi64(
        support_avx512_group<Xor, Tb>(a, b, g, word + 16U, rshift, lshift));
    const __m512i c3 = _mm512_popcnt_epi64(
        support_avx512_group<Xor, Tb>(a, b, g, word + 24U, rshift, lshift));
    weight += static_cast<int>(_mm512_reduce_add_epi64(
        _mm512_add_epi64(_mm512_add_epi64(c0, c1), _mm512_add_epi64(c2, c3))));
    word += 32U;
  }

  for (; word + 8U <= g.vector_end; word += 8U) {
    const __m512i support =
        support_avx512_group<Xor, Tb>(a, b, g, word, rshift, lshift);
    const __m512i counts = _mm512_popcnt_epi64(support);
    const int total8 = static_cast<int>(_mm512_reduce_add_epi64(counts));
    // Finish the group containing the cutoff in the scalar tail, in word order.
    if (weight >= cap || total8 >= cap - weight) break;
    weight += total8;
  }
  return weight;
}

template <bool Xor, class Src>
static inline int support_capped_avx512(const std::uint64_t *a,
                                        const std::uint64_t *b, const Src &src,
                                        const Geometry &g, int cap) {
  std::size_t word = 0U;
  int weight = 0;
  const bool uncapped_vec =
      cap > 0 && g.vector_end <= static_cast<std::size_t>(cap - 1) / 64U;
  if (!uncapped_vec) {
    weight = support_capped_scalar(src, g, cap, 0U, 0, 1U);
    if (weight >= cap) return weight;
    word = 1U;
  }
  if (g.tb <= Geometry::kMaxVectorBlocks && word + 8U <= g.vector_end) {
    if (g.tb == 2) {
      weight = support_capped_avx512_vec<Xor, 2>(a, b, g, cap, word, weight);
    } else if (g.tb == 3) {
      weight = support_capped_avx512_vec<Xor, 3>(a, b, g, cap, word, weight);
    } else {
      weight = support_capped_avx512_vec<Xor, 0>(a, b, g, cap, word, weight);
    }
    if (weight >= cap) return weight;
  }
  return support_capped_scalar(src, g, cap, word, weight);
}

template <int Tb>
AUTKIT_AVX512_POPCNT_TARGET static inline HammingAndSupport
hamming_and_support_avx512_vec(const std::uint64_t *row, const Geometry &g,
                               std::size_t &word) {
  __m128i rshift[Geometry::kMaxVectorBlocks] = {};
  __m128i lshift[Geometry::kMaxVectorBlocks] = {};
  for (int block = 1; block < g.tb; ++block) {
    const unsigned s = g.shift[block];
    if (s != 0U) {
      rshift[block] = _mm_cvtsi32_si128(static_cast<int>(s));
      lshift[block] = _mm_cvtsi32_si128(static_cast<int>(64U - s));
    }
  }
  __m512i vham = _mm512_setzero_si512();
  __m512i vsup = _mm512_setzero_si512();
  for (; word + 8U <= g.vector_end; word += 8U) {
    const __m512i p0 = load_avx512_words<false>(row, nullptr, word);
    vham = _mm512_add_epi64(vham, _mm512_popcnt_epi64(p0));
    __m512i support = p0;
    if constexpr (Tb == 2) {
      const __m512i p1 = slice_avx512_block<false>(
          row, nullptr, g.first[1] + word, g.shift[1], rshift[1], lshift[1]);
      vham = _mm512_add_epi64(vham, _mm512_popcnt_epi64(p1));
      support = _mm512_or_si512(p0, p1);
    } else if constexpr (Tb == 3) {
      const __m512i p1 = slice_avx512_block<false>(
          row, nullptr, g.first[1] + word, g.shift[1], rshift[1], lshift[1]);
      const __m512i p2 = slice_avx512_block<false>(
          row, nullptr, g.first[2] + word, g.shift[2], rshift[2], lshift[2]);
      vham = _mm512_add_epi64(
          vham, _mm512_add_epi64(_mm512_popcnt_epi64(p1),
                                 _mm512_popcnt_epi64(p2)));
      support = _mm512_ternarylogic_epi64(p0, p1, p2, 0xFE);
    } else {
      for (int block = 1; block < g.tb; ++block) {
        const __m512i part = slice_avx512_block<false>(
            row, nullptr, g.first[block] + word, g.shift[block], rshift[block],
            lshift[block]);
        vham = _mm512_add_epi64(vham, _mm512_popcnt_epi64(part));
        support = _mm512_or_si512(support, part);
      }
    }
    vsup = _mm512_add_epi64(vsup, _mm512_popcnt_epi64(support));
  }
  return HammingAndSupport{static_cast<int>(_mm512_reduce_add_epi64(vham)),
                           static_cast<int>(_mm512_reduce_add_epi64(vsup))};
}

static inline HammingAndSupport hamming_and_support_avx512(
    const std::uint64_t *row, const Geometry &g) {
  HammingAndSupport out;
  std::size_t word = 0U;
  if (g.tb <= Geometry::kMaxVectorBlocks && word + 8U <= g.vector_end) {
    if (g.tb == 2) {
      out = hamming_and_support_avx512_vec<2>(row, g, word);
    } else if (g.tb == 3) {
      out = hamming_and_support_avx512_vec<3>(row, g, word);
    } else {
      out = hamming_and_support_avx512_vec<0>(row, g, word);
    }
  }
  return hamming_and_support_scalar(row, g, word, out);
}

}  // namespace packed_block_support
#endif
