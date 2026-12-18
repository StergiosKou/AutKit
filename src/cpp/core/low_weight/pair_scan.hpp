// The pair pass of a random-GE trial (Lee-Brickell with p = 2), its kernel and its gate.
//
// A full random-GE trial reduces the basis on a random column order. Its reduced echelon rows are the systematic
// generator of the trial's information set I: row i is the codeword whose restriction to I is the unit vector e_i,
// and the trial produces exactly the codewords c with |c & I| = 1. The pair pass also produces row_i ^ row_j for
// every i < j whose weight is at most the trial's watched bound: the codewords with |c & I| = 2 that the search can
// keep, the first r of them in increasing (i, j) when there are more (r the rank, so a trial emits at most 2r rows).
// A trial produces a codeword at most once, since its restriction to I names the one row or pair it is.
//
// Why it pays: when a codeword's support holds K of the N eliminated columns and I is r of them, drawn without
// replacement, P(|c & I| = 2) / P(|c & I| = 1) = (K - 1)(r - 1) / (2 (N - K - r + 2)). The dense tripled k=0 codes
// reach ratios above ten, whereas sparse LDPC codes stay below the gain-to-cost threshold (e.g. 3.2-3.9 on weight-9
// Tanner checks) because the pass adds C(r, 2) row XORs on top of the elimination. resolve_pair_scan() gates the pass
// on that estimate.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "../algebra/packed_popcount.hpp"
#include "../algebra/simd/cpu_features.hpp"

namespace low_weight {

// How a pair is weighed: popcount(x | z) over the paired elimination's X and Z halves of `width` words each (Pauli
// weight of tripled rows), popcount over `width` words of flat rows (Hamming weight), or half of that popcount for flat
// tripled [X|Z|X+Z] rows (Pauli weight). Raw weights are the popcounts before that halving.
enum class PairWeight : std::uint8_t { PauliHalves = 0, Hamming = 1, TripledFlat = 2 };

// Words per stored row of the layout: two halves of `width` words, or `width` flat words.
inline std::size_t pair_row_stride(PairWeight metric, std::size_t width) {
  return metric == PairWeight::PauliHalves ? 2U * width : width;
}

// The raw weight of row_a ^ row_b.
inline int pair_raw_weight(const std::uint64_t *a, const std::uint64_t *b, std::size_t width, PairWeight metric) {
  int weight = 0;
  if (metric == PairWeight::PauliHalves) {
    for (std::size_t word = 0U; word < width; ++word) {
      weight += packed_popcount::popcount64((a[word] ^ b[word]) | (a[width + word] ^ b[width + word]));
    }
  } else {
    for (std::size_t word = 0U; word < width; ++word) {
      weight += packed_popcount::popcount64(a[word] ^ b[word]);
    }
  }
  return weight;
}

// The raw weight below which a pair of metric weight at most `bound` falls: tripled flat rows count each Pauli twice.
inline long long pair_raw_cap(PairWeight metric, int bound) {
  return metric == PairWeight::TripledFlat ? 2LL * bound + 1LL : static_cast<long long>(bound) + 1LL;
}

namespace pair_scan_detail {

// Pairs a scan weighs between two polls of its stop predicate, at most, plus the rest of the row it was weighing.
inline constexpr std::uint64_t kPairScanPollPairs = 4096U;

// The stop predicate behind the scans' polls: asked at the first row and then at the first row after another
// kPairScanPollPairs pairs were weighed, so a pass with no qualifying pair still sees it, and a short scan asks once.
template <class Stop>
struct StopPoll {
  Stop &stop;
  std::uint64_t next = 0U;
  bool operator()(std::uint64_t weighed) {
    if (weighed < next) {
      return false;
    }
    next = weighed + kPairScanPollPairs;
    return static_cast<bool>(stop());
  }
};

// The explicit blocks use AArch64's full-width pairwise adds, maximum reduction and two-register loads; other NEON
// targets take the portable scan.
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
// Byte sums of 16 rows: each input vector holds the byte counts of two rows (eight bytes each, in row order), and
// three pairwise-add levels leave one byte per row, rows in order. A row's total must stay below 256.
inline uint8x16_t reduce_two_row_vectors(const uint8x16_t (&counts)[8]) {
  const uint8x16_t a0 = vpaddq_u8(counts[0], counts[1]);
  const uint8x16_t a1 = vpaddq_u8(counts[2], counts[3]);
  const uint8x16_t a2 = vpaddq_u8(counts[4], counts[5]);
  const uint8x16_t a3 = vpaddq_u8(counts[6], counts[7]);
  return vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(a2, a3));
}

// The same for sixteen vectors of one row each: one more pairwise level first.
inline uint8x16_t reduce_one_row_vectors(const uint8x16_t (&counts)[16]) {
  uint8x16_t pairs[8];
  for (int index = 0; index < 8; ++index) {
    pairs[index] = vpaddq_u8(counts[2 * index], counts[2 * index + 1]);
  }
  return reduce_two_row_vectors(pairs);
}

// Raw weights of row i ^ rows[first + t] for t = 0..15 as one byte each (a raw weight below 256 is required).
// Width is in words per half (PauliHalves) or per row (flat); every layout here keeps the loads inside the 16 rows.
template <PairWeight Metric, std::size_t Width>
inline uint8x16_t block_weights(const std::uint64_t *row_i, const std::uint64_t *rows, std::size_t first) {
  if constexpr (Metric == PairWeight::PauliHalves && Width == 1U) {
    // Rows are (x, z): one de-interleaving load holds the x and the z of two rows.
    const uint64x2_t xi = vdupq_n_u64(row_i[0]);
    const uint64x2_t zi = vdupq_n_u64(row_i[1]);
    uint8x16_t counts[8];
    for (int pair = 0; pair < 8; ++pair) {
      const uint64x2x2_t xz = vld2q_u64(rows + 2U * (first + 2U * static_cast<std::size_t>(pair)));
      const uint64x2_t joined = vorrq_u64(veorq_u64(xz.val[0], xi), veorq_u64(xz.val[1], zi));
      counts[pair] = vcntq_u8(vreinterpretq_u8_u64(joined));
    }
    return reduce_two_row_vectors(counts);
  } else if constexpr (Metric == PairWeight::PauliHalves && Width == 2U) {
    const uint64x2_t xi = vld1q_u64(row_i);
    const uint64x2_t zi = vld1q_u64(row_i + 2);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const std::uint64_t *at = rows + 4U * (first + static_cast<std::size_t>(row));
      const uint64x2_t joined = vorrq_u64(veorq_u64(vld1q_u64(at), xi), veorq_u64(vld1q_u64(at + 2), zi));
      counts[row] = vcntq_u8(vreinterpretq_u8_u64(joined));
    }
    return reduce_one_row_vectors(counts);
  } else if constexpr (Metric == PairWeight::PauliHalves && Width == 3U) {
    // Halves of three words: two words through one register, the third through a half register.
    const uint64x2_t xi = vld1q_u64(row_i);
    const uint64x2_t zi = vld1q_u64(row_i + 3);
    const uint64x1_t xi_high = vld1_u64(row_i + 2);
    const uint64x1_t zi_high = vld1_u64(row_i + 5);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const std::uint64_t *at = rows + 6U * (first + static_cast<std::size_t>(row));
      const uint64x2_t low = vorrq_u64(veorq_u64(vld1q_u64(at), xi), veorq_u64(vld1q_u64(at + 3), zi));
      const uint64x1_t high = vorr_u64(veor_u64(vld1_u64(at + 2), xi_high), veor_u64(vld1_u64(at + 5), zi_high));
      counts[row] = vaddq_u8(vcntq_u8(vreinterpretq_u8_u64(low)),
                             vcombine_u8(vcnt_u8(vreinterpret_u8_u64(high)), vdup_n_u8(0U)));
    }
    return reduce_one_row_vectors(counts);
  } else if constexpr (Metric == PairWeight::PauliHalves && Width == 4U) {
    const uint64x2_t xi_low = vld1q_u64(row_i);
    const uint64x2_t xi_high = vld1q_u64(row_i + 2);
    const uint64x2_t zi_low = vld1q_u64(row_i + 4);
    const uint64x2_t zi_high = vld1q_u64(row_i + 6);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const std::uint64_t *at = rows + 8U * (first + static_cast<std::size_t>(row));
      const uint64x2_t low = vorrq_u64(veorq_u64(vld1q_u64(at), xi_low), veorq_u64(vld1q_u64(at + 4), zi_low));
      const uint64x2_t high =
          vorrq_u64(veorq_u64(vld1q_u64(at + 2), xi_high), veorq_u64(vld1q_u64(at + 6), zi_high));
      counts[row] = vaddq_u8(vcntq_u8(vreinterpretq_u8_u64(low)), vcntq_u8(vreinterpretq_u8_u64(high)));
    }
    return reduce_one_row_vectors(counts);
  } else if constexpr (Width == 1U) {
    // Flat one-word rows: one load holds two rows.
    const uint64x2_t ri = vdupq_n_u64(row_i[0]);
    uint8x16_t counts[8];
    for (int pair = 0; pair < 8; ++pair) {
      const uint64x2_t two = vld1q_u64(rows + first + 2U * static_cast<std::size_t>(pair));
      counts[pair] = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(two, ri)));
    }
    return reduce_two_row_vectors(counts);
  } else if constexpr (Width == 2U) {
    const uint64x2_t ri = vld1q_u64(row_i);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const uint64x2_t value = vld1q_u64(rows + 2U * (first + static_cast<std::size_t>(row)));
      counts[row] = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(value, ri)));
    }
    return reduce_one_row_vectors(counts);
  } else if constexpr (Width == 3U) {
    const uint64x2_t low_i = vld1q_u64(row_i);
    const uint64x1_t high_i = vld1_u64(row_i + 2);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const std::uint64_t *at = rows + 3U * (first + static_cast<std::size_t>(row));
      const uint8x16_t low = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at), low_i)));
      const uint8x8_t high = vcnt_u8(vreinterpret_u8_u64(veor_u64(vld1_u64(at + 2), high_i)));
      counts[row] = vaddq_u8(low, vcombine_u8(high, vdup_n_u8(0U)));
    }
    return reduce_one_row_vectors(counts);
  } else if constexpr (Width == 4U) {
    const uint64x2_t low_i = vld1q_u64(row_i);
    const uint64x2_t high_i = vld1q_u64(row_i + 2);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const std::uint64_t *at = rows + 4U * (first + static_cast<std::size_t>(row));
      counts[row] = vaddq_u8(vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at), low_i))),
                             vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + 2), high_i))));
    }
    return reduce_one_row_vectors(counts);
  } else if constexpr (Width == 5U) {
    // Tripled flat rows with n <= 106 (3n <= 318, max_raw = 2n <= 212 <= 255).
    const uint64x2_t w01_i = vld1q_u64(row_i);
    const uint64x2_t w23_i = vld1q_u64(row_i + 2);
    const uint64x1_t w4_i = vld1_u64(row_i + 4);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const std::uint64_t *at = rows + 5U * (first + static_cast<std::size_t>(row));
      const uint8x16_t c03 = vaddq_u8(vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at), w01_i))),
                                      vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + 2), w23_i))));
      const uint8x8_t c4 = vcnt_u8(vreinterpret_u8_u64(veor_u64(vld1_u64(at + 4), w4_i)));
      counts[row] = vaddq_u8(c03, vcombine_u8(c4, vdup_n_u8(0U)));
    }
    return reduce_one_row_vectors(counts);
  } else {
    static_assert(Width == 6U, "flat NEON pair weights cover one to six words when max_raw <= 255");
    // Tripled flat rows with n <= 127 (3n <= 381, max_raw = 2n <= 254 <= 255).
    const uint64x2_t w01_i = vld1q_u64(row_i);
    const uint64x2_t w23_i = vld1q_u64(row_i + 2);
    const uint64x2_t w45_i = vld1q_u64(row_i + 4);
    uint8x16_t counts[16];
    for (int row = 0; row < 16; ++row) {
      const std::uint64_t *at = rows + 6U * (first + static_cast<std::size_t>(row));
      const uint8x16_t c03 = vaddq_u8(vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at), w01_i))),
                                      vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + 2), w23_i))));
      counts[row] = vaddq_u8(c03, vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + 4), w45_i))));
    }
    return reduce_one_row_vectors(counts);
  }
}

// Raw 16-bit weights of row i ^ rows[first + t] for t = 0..7 (`Width` in 4..8 words per half for PauliHalves or per
// row for Hamming; per-byte counts stay <= 32 before widening to 16-bit lanes, so no 255 raw-weight ceiling applies).
template <PairWeight Metric, std::size_t Width>
inline uint16x8_t block_weights8_u16(const std::uint64_t *row_i, const std::uint64_t *rows, std::size_t first) {
  static_assert(Width >= 4U && Width <= 8U, "16-bit NEON block weights cover 4 to 8 words");
  constexpr std::size_t kStride = Metric == PairWeight::PauliHalves ? 2U * Width : Width;
  uint16x8_t c[8];
  for (int row = 0; row < 8; ++row) {
    const std::uint64_t *at = rows + kStride * (first + static_cast<std::size_t>(row));
    uint8x16_t bytes = vdupq_n_u8(0U);
    for (std::size_t word = 0U; word + 2U <= Width; word += 2U) {
      if constexpr (Metric == PairWeight::PauliHalves) {
        const uint64x2_t joined = vorrq_u64(veorq_u64(vld1q_u64(at + word), vld1q_u64(row_i + word)),
                                            veorq_u64(vld1q_u64(at + Width + word), vld1q_u64(row_i + Width + word)));
        bytes = vaddq_u8(bytes, vcntq_u8(vreinterpretq_u8_u64(joined)));
      } else {
        bytes = vaddq_u8(bytes, vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + word), vld1q_u64(row_i + word)))));
      }
    }
    if constexpr (Width % 2U != 0U) {
      constexpr std::size_t kTail = Width - 1U;
      if constexpr (Metric == PairWeight::PauliHalves) {
        const uint64x1_t tail = vorr_u64(veor_u64(vld1_u64(at + kTail), vld1_u64(row_i + kTail)),
                                         veor_u64(vld1_u64(at + Width + kTail), vld1_u64(row_i + Width + kTail)));
        bytes = vaddq_u8(bytes, vcombine_u8(vcnt_u8(vreinterpret_u8_u64(tail)), vdup_n_u8(0U)));
      } else {
        const uint64x1_t tail = veor_u64(vld1_u64(at + kTail), vld1_u64(row_i + kTail));
        bytes = vaddq_u8(bytes, vcombine_u8(vcnt_u8(vreinterpret_u8_u64(tail)), vdup_n_u8(0U)));
      }
    }
    c[row] = vpaddlq_u8(bytes);
  }
  const uint16x8_t p0 = vpaddq_u16(c[0], c[1]);
  const uint16x8_t p1 = vpaddq_u16(c[2], c[3]);
  const uint16x8_t p2 = vpaddq_u16(c[4], c[5]);
  const uint16x8_t p3 = vpaddq_u16(c[6], c[7]);
  return vpaddq_u16(vpaddq_u16(p0, p1), vpaddq_u16(p2, p3));
}

template <PairWeight Metric, std::size_t Width, class Hit, class Stop>
inline bool scan_blocks8_u16(const std::uint64_t *rows, std::size_t count, int raw_cap, Hit &hit, Stop &poll,
                             std::uint64_t &weighed) {
  constexpr PairWeight kLayout = Metric == PairWeight::TripledFlat ? PairWeight::Hamming : Metric;
  const std::size_t stride = pair_row_stride(Metric, Width);
  const uint16x8_t cap = vdupq_n_u16(static_cast<std::uint16_t>(raw_cap));
  for (std::size_t i = 0U; i + 1U < count; ++i) {
    if (poll(weighed)) {
      return false;
    }
    const std::uint64_t *row_i = rows + i * stride;
    std::size_t j = i + 1U;
    for (; j + 8U <= count; j += 8U) {
      const uint16x8_t under = vcltq_u16(block_weights8_u16<kLayout, Width>(row_i, rows, j), cap);
      if (vmaxvq_u16(under) != 0U) {
        std::uint16_t lanes[8];
        vst1q_u16(lanes, under);
        for (std::size_t lane = 0U; lane < 8U; ++lane) {
          if (lanes[lane] != 0U && !hit(i, j + lane)) {
            weighed += lane + 1U;
            return false;
          }
        }
      }
      weighed += 8U;
    }
    for (; j < count; ++j) {
      weighed += 1U;
      if (pair_raw_weight(row_i, rows + j * stride, Width, kLayout) < raw_cap && !hit(i, j)) {
        return false;
      }
    }
  }
  return true;
}

// The pairs (i, j > i) below the raw cap, sixteen rows j at a time; the last fewer than sixteen are weighed one by one.
// Returns false once hit() asked to stop or the stop poll said so (checked before each row i); `weighed` counts the
// pairs weighed.
template <PairWeight Metric, std::size_t Width, class Hit, class Stop>
inline bool scan_blocks(const std::uint64_t *rows, std::size_t count, int raw_cap, Hit &hit, Stop &poll,
                        std::uint64_t &weighed) {
  constexpr PairWeight kLayout = Metric == PairWeight::TripledFlat ? PairWeight::Hamming : Metric;
  const std::size_t stride = pair_row_stride(Metric, Width);
  const uint8x16_t cap = vdupq_n_u8(static_cast<std::uint8_t>(raw_cap));
  for (std::size_t i = 0U; i + 1U < count; ++i) {
    if (poll(weighed)) {
      return false;
    }
    const std::uint64_t *row_i = rows + i * stride;
    std::size_t j = i + 1U;
    for (; j + 16U <= count; j += 16U) {
      const uint8x16_t under = vcltq_u8(block_weights<kLayout, Width>(row_i, rows, j), cap);
      if (vmaxvq_u8(under) != 0U) {
        std::uint8_t lanes[16];
        vst1q_u8(lanes, under);
        for (std::size_t lane = 0U; lane < 16U; ++lane) {
          if (lanes[lane] != 0U && !hit(i, j + lane)) {
            // Counted up to the stopping pair, as the portable scan counts.
            weighed += lane + 1U;
            return false;
          }
        }
      }
      weighed += 16U;
    }
    for (; j < count; ++j) {
      weighed += 1U;
      if (pair_raw_weight(row_i, rows + j * stride, Width, kLayout) < raw_cap && !hit(i, j)) {
        return false;
      }
    }
  }
  return true;
}

template <PairWeight Layout, class Hit, class Stop>
inline bool scan_blocks8_u16_dispatch(const std::uint64_t *rows, std::size_t count, std::size_t width, int raw_cap,
                                      Hit &hit, Stop &poll, std::uint64_t &weighed) {
  switch (width) {
    case 4U: scan_blocks8_u16<Layout, 4U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 5U: scan_blocks8_u16<Layout, 5U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 6U: scan_blocks8_u16<Layout, 6U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 7U: scan_blocks8_u16<Layout, 7U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 8U: scan_blocks8_u16<Layout, 8U>(rows, count, raw_cap, hit, poll, weighed); return true;
    default: return false;
  }
}
#endif

#if !(defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)) && \
    (defined(AUTKIT_SIMD_HAS_AVX2) || defined(AUTKIT_SIMD_HAS_AVX512_POPCNT))
// Flat and Pauli-half rows on x86: row i against rows i+1.. through the batched
// AVX2 / AVX-512 kernel, which reports the rows below the raw cap in increasing
// order. The row's remaining hits after a stop are ignored, and `weighed` counts
// up to the stopping pair, as the other scans count.
template <PairWeight Layout, std::size_t Width, class Hit, class Stop>
inline bool scan_batched(const std::uint64_t *rows, std::size_t count, int raw_cap, Hit &hit, Stop &poll,
                         std::uint64_t &weighed) {
  constexpr std::size_t kStride = Layout == PairWeight::PauliHalves ? 2U * Width : Width;
  for (std::size_t i = 0U; i + 1U < count; ++i) {
    if (poll(weighed)) {
      return false;
    }
    bool go = true;
    std::size_t stopped_at = 0U;
    auto on_hit = [&](std::size_t offset) {
      if (go && !hit(i, i + 1U + offset)) {
        go = false;
        stopped_at = offset;
      }
    };
    if constexpr (Layout == PairWeight::PauliHalves) {
      packed_popcount::for_each_pauli_xor_popcount_below_cap<Width>(
          rows + i * kStride, rows + (i + 1U) * kStride, count - i - 1U, raw_cap, on_hit);
    } else {
      packed_popcount::for_each_xor_popcount_below_cap<Width>(
          rows + i * kStride, rows + (i + 1U) * kStride, count - i - 1U, raw_cap, on_hit);
    }
    weighed += go ? count - i - 1U : stopped_at + 1U;
    if (!go) {
      return false;
    }
  }
  return true;
}

template <PairWeight Layout, class Hit, class Stop>
inline bool scan_batched_dispatch(const std::uint64_t *rows, std::size_t count, std::size_t width, int raw_cap,
                                  Hit &hit, Stop &poll, std::uint64_t &weighed) {
  switch (width) {
    case 1U: scan_batched<Layout, 1U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 2U: scan_batched<Layout, 2U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 3U: scan_batched<Layout, 3U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 4U: scan_batched<Layout, 4U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 5U: scan_batched<Layout, 5U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 6U: scan_batched<Layout, 6U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 7U: scan_batched<Layout, 7U>(rows, count, raw_cap, hit, poll, weighed); return true;
    case 8U: scan_batched<Layout, 8U>(rows, count, raw_cap, hit, poll, weighed); return true;
    default: return false;
  }
}
#endif

// The portable scan: one pair at a time, the width fixed at compile time up to eight words (Width == 0: any width).
template <PairWeight Layout, std::size_t Width, class Hit, class Stop>
inline bool scan_scalar(const std::uint64_t *rows, std::size_t count, std::size_t width, int raw_cap, Hit &hit,
                        Stop &poll, std::uint64_t &weighed) {
  const std::size_t words = Width == 0U ? width : Width;
  const std::size_t stride = pair_row_stride(Layout, words);
  for (std::size_t i = 0U; i + 1U < count; ++i) {
    if (poll(weighed)) {
      return false;
    }
    const std::uint64_t *row_i = rows + i * stride;
    for (std::size_t j = i + 1U; j < count; ++j) {
      const std::uint64_t *row_j = rows + j * stride;
      int weight = 0;
      for (std::size_t word = 0U; word < words; ++word) {
        const std::uint64_t value = Layout == PairWeight::PauliHalves
                                        ? (row_i[word] ^ row_j[word]) | (row_i[words + word] ^ row_j[words + word])
                                        : row_i[word] ^ row_j[word];
        weight += packed_popcount::popcount64(value);
      }
      weighed += 1U;
      if (weight < raw_cap && !hit(i, j)) {
        return false;
      }
    }
  }
  return true;
}

template <PairWeight Layout, class Hit, class Stop>
inline bool scan_scalar_dispatch(const std::uint64_t *rows, std::size_t count, std::size_t width, int raw_cap,
                                 Hit &hit, Stop &poll, std::uint64_t &weighed) {
  switch (width) {
    case 1U: return scan_scalar<Layout, 1U>(rows, count, width, raw_cap, hit, poll, weighed);
    case 2U: return scan_scalar<Layout, 2U>(rows, count, width, raw_cap, hit, poll, weighed);
    case 3U: return scan_scalar<Layout, 3U>(rows, count, width, raw_cap, hit, poll, weighed);
    case 4U: return scan_scalar<Layout, 4U>(rows, count, width, raw_cap, hit, poll, weighed);
    case 5U: return scan_scalar<Layout, 5U>(rows, count, width, raw_cap, hit, poll, weighed);
    case 6U: return scan_scalar<Layout, 6U>(rows, count, width, raw_cap, hit, poll, weighed);
    case 7U: return scan_scalar<Layout, 7U>(rows, count, width, raw_cap, hit, poll, weighed);
    case 8U: return scan_scalar<Layout, 8U>(rows, count, width, raw_cap, hit, poll, weighed);
    default: return scan_scalar<Layout, 0U>(rows, count, width, raw_cap, hit, poll, weighed);
  }
}

}  // namespace pair_scan_detail

// A scan that never stops early.
struct NeverStop {
  bool operator()() const { return false; }
};

// Calls hit(i, j) for the pairs i < j < count of the stored rows whose metric weight is at most `bound`, in increasing
// (i, j), until hit() returns false or stop() returns true. stop() is asked before the first row and then before the
// first row after every kPairScanPollPairs pairs weighed, so at most that many plus `count` pairs are weighed between
// two polls, whether or not any pair qualifies. `rows` holds `count` rows of
// pair_row_stride(metric, width) words; `max_raw` bounds the raw weight of any XOR of two of them (the qubit count for
// PauliHalves, the column count for Hamming, twice the qubit count for TripledFlat). Returns the pairs weighed.
template <class Hit, class Stop = NeverStop>
inline std::uint64_t scan_row_pairs(const std::uint64_t *rows, std::size_t count, std::size_t width,
                                    PairWeight metric, int max_raw, int bound, Hit &&hit, Stop &&stop = Stop{}) {
  std::uint64_t weighed = 0U;
  if (count < 2U || bound < 1) {
    return weighed;
  }
  pair_scan_detail::StopPoll<std::remove_reference_t<Stop>> poll{stop};
  const long long raw_cap_wide = pair_raw_cap(metric, bound);
  if (raw_cap_wide > static_cast<long long>(max_raw)) {
    // Every pair is at most the bound.
    for (std::size_t i = 0U; i + 1U < count; ++i) {
      if (poll(weighed)) {
        return weighed;
      }
      for (std::size_t j = i + 1U; j < count; ++j) {
        weighed += 1U;
        if (!hit(i, j)) {
          return weighed;
        }
      }
    }
    return weighed;
  }
  const int raw_cap = static_cast<int>(raw_cap_wide);
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  if (max_raw <= 255) {
    if (metric == PairWeight::PauliHalves) {
      switch (width) {
        case 1U:
          pair_scan_detail::scan_blocks<PairWeight::PauliHalves, 1U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 2U:
          pair_scan_detail::scan_blocks<PairWeight::PauliHalves, 2U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 3U:
          pair_scan_detail::scan_blocks<PairWeight::PauliHalves, 3U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 4U:
          pair_scan_detail::scan_blocks<PairWeight::PauliHalves, 4U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        default:
          break;
      }
    } else {
      switch (width) {
        case 1U:
          pair_scan_detail::scan_blocks<PairWeight::Hamming, 1U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 2U:
          pair_scan_detail::scan_blocks<PairWeight::Hamming, 2U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 3U:
          pair_scan_detail::scan_blocks<PairWeight::Hamming, 3U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 4U:
          pair_scan_detail::scan_blocks<PairWeight::Hamming, 4U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 5U:
          pair_scan_detail::scan_blocks<PairWeight::Hamming, 5U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        case 6U:
          pair_scan_detail::scan_blocks<PairWeight::Hamming, 6U>(rows, count, raw_cap, hit, poll, weighed);
          return weighed;
        default:
          break;
      }
    }
  }
  if (raw_cap <= 65535) {
    if (metric == PairWeight::PauliHalves) {
      if (pair_scan_detail::scan_blocks8_u16_dispatch<PairWeight::PauliHalves>(rows, count, width, raw_cap, hit, poll,
                                                                               weighed)) {
        return weighed;
      }
    } else if (pair_scan_detail::scan_blocks8_u16_dispatch<PairWeight::Hamming>(rows, count, width, raw_cap, hit, poll,
                                                                                weighed)) {
      return weighed;
    }
  }
#elif defined(AUTKIT_SIMD_HAS_AVX2) || defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  if (metric == PairWeight::PauliHalves) {
    if (pair_scan_detail::scan_batched_dispatch<PairWeight::PauliHalves>(rows, count, width, raw_cap, hit, poll,
                                                                         weighed)) {
      return weighed;
    }
  } else if (pair_scan_detail::scan_batched_dispatch<PairWeight::Hamming>(rows, count, width, raw_cap, hit, poll,
                                                                          weighed)) {
    return weighed;
  }
#endif
  if (metric == PairWeight::PauliHalves) {
    pair_scan_detail::scan_scalar_dispatch<PairWeight::PauliHalves>(rows, count, width, raw_cap, hit, poll, weighed);
  } else {
    pair_scan_detail::scan_scalar_dispatch<PairWeight::Hamming>(rows, count, width, raw_cap, hit, poll, weighed);
  }
  return weighed;
}

// The gate: whether a search's full trials run the pair pass.
//
// The gain is estimated at `bound_weight`, the heaviest metric weight among the input basis rows. Those rows are
// independent and span the code, so the code's rank frontier, and every class the frontier retention watches, is at
// most that weight. A codeword of that weight holds K = 2 * bound_weight of the 3n tripled columns (K = bound_weight
// of n flat ones), and pair_scan_gain() gives the pairs' hits per single-row hit with r = `rank`. The cost compares
// the pass with the trial under a model fitted to batch-lane trials on one core (Apple M4, explicit NEON): a trial
// costs about kTrialFixedNs plus kTrialCellNs per row and column, and a pair weighing kPairFixedNs plus kPairWordNs per
// weighed word. The pass runs when the hits per unit of time grow by (1 + gain) / (1 + cost) >= kPairScanMinSpeedup,
// with r at least kPairScanMinRank and C(r, 2) at most kPairScanMaxPairs. Light words of sparse codes (low-density
// checks) estimate well below that and keep the plain trial. A gated request (-1) is the default; a forced request
// (1) needs only the structural conditions (`structural`: a full elimination on flat or tripled rows in the batch
// lane); 0 (AUTKIT_RANDOM_GE_PAIR_SCAN=0) never runs it.
inline constexpr int kPairScanMinRank = 16;
inline constexpr std::uint64_t kPairScanMaxPairs = std::uint64_t{1} << 17U;
inline constexpr double kPairScanMinSpeedup = 6.0;
inline constexpr double kTrialFixedNs = 8800.0;
inline constexpr double kTrialCellNs = 1.5;
inline constexpr double kPairFixedNs = 0.1;
inline constexpr double kPairWordNs = 0.35;

// The pass completes moderate classes. A watched class far beyond reach (a dense code's minimum-weight words, say)
// only grows the rows the exact stage must read, so the search ends the pass once its watched classes hold at least
// kPairScanEstimateRows rows and look larger than kPairScanMaxClassRows: N rows sampled evenly give about
// rows^2 / (2 N) repeats while rows << N, and uneven sampling only adds repeats, so the estimate errs towards keeping
// it.
inline constexpr std::uint64_t kPairScanEstimateRows = std::uint64_t{1} << 14U;
inline constexpr std::uint64_t kPairScanMaxClassRows = std::uint64_t{1} << 20U;

// Whether watched classes holding `rows` distinct rows after `hits` productions look out of reach. Both count the
// search's own productions: a supplied row is a found word, not a sample.
inline bool pair_scan_classes_out_of_reach(std::uint64_t rows, std::uint64_t hits) {
  if (rows < kPairScanEstimateRows) {
    return false;
  }
  const std::uint64_t repeats = hits > rows ? hits - rows : 0U;
  return static_cast<unsigned __int128>(rows) * rows >
         static_cast<unsigned __int128>(2U * kPairScanMaxClassRows) * std::max<std::uint64_t>(1U, repeats);
}

struct PairScanPlan {
  bool enabled = false;
  // Why it is off ("off", "lane", "rank" or "gain"); empty when it runs.
  const char *reason = "";
  double gain = 0.0;
  double cost = 0.0;
};

// P(|c & I| = 2) / P(|c & I| = 1) for a support of `support` among `columns` columns and an `rank`-subset I drawn
// uniformly: an estimate, since elimination's information sets are greedy bases, not uniform subsets. Every subset
// meets the support in at least support + rank - columns columns, so the ratio is infinite when that is exactly two
// (only pairs can produce the word) and zero beyond (neither single rows nor pairs can).
inline double pair_scan_gain(std::size_t support, std::size_t columns, std::size_t rank) {
  if (support < 2U || rank < 2U) {
    return 0.0;
  }
  const double rest = static_cast<double>(columns) - static_cast<double>(support) - static_cast<double>(rank) + 2.0;
  if (rest < 0.0) {
    return 0.0;
  }
  if (rest == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return (static_cast<double>(support) - 1.0) * (static_cast<double>(rank) - 1.0) / (2.0 * rest);
}

// P(|c & I| = 2) / P(|c & I| = 1) for a tripled (`tb == 3`) Pauli codeword of Pauli weight `weight` on `qubits`
// qubits under paired-qubit elimination of rank `rank`. Each chosen 2-pivot qubit draws a uniform pair of its 3
// columns {X, Z, Y}: a support qubit contributes 1 pivot bit with probability 2/3 and 2 pivot bits with probability 1/3.
// For even rank = 2m, this equals 1/2 + (w - 1)(m - 1) / (3 (q - w - m + 2)), zero when q - w - m + 2 < 0 and +inf
// when q - w - m + 2 == 0. For odd rank = 2m + 1, the residual half-qubit contributes 0 bits with probability 1/3 and
// 1 bit with probability 2/3 on a support qubit; all five hypergeometric terms are computed directly without overflow.
inline double pair_scan_gain_tripled(std::size_t weight, std::size_t qubits, std::size_t rank) {
  if (weight == 0U || qubits == 0U || rank < 2U || weight > qubits) {
    return 0.0;
  }
  const std::size_t m = rank / 2U;
  const bool odd = (rank & 1U) != 0U;
  if (m + (odd ? 1U : 0U) > qubits) {
    return 0.0;
  }
  const std::size_t u = qubits - weight;  // non-support qubits
  if (!odd) {
    if (u + 2U < m) {
      return 0.0;
    }
    const double rest = static_cast<double>(u + 2U - m);
    if (rest == 0.0) {
      return (weight >= 2U && m >= 2U) ? std::numeric_limits<double>::infinity() : 0.0;
    }
    return 0.5 + (static_cast<double>(weight) - 1.0) * (static_cast<double>(m) - 1.0) / (3.0 * rest);
  }
  // Odd rank = 2m + 1 (m >= 1 full 2-pivot qubits + 1 half 1-pivot qubit).
  if (u + 2U < m) {
    return 0.0;
  }
  if (u + 2U == m) {
    // Forced X = 2 on full qubits and half-qubit in support: P(1) = 0, P(2) > 0 iff weight >= 3 and m >= 2.
    return (weight >= 3U && m >= 2U) ? std::numeric_limits<double>::infinity() : 0.0;
  }
  // u >= m - 1: divide every hypergeometric count by C(w, 1) * C(u, m - 1) > 0.
  const double dw = static_cast<double>(weight);
  const double dm = static_cast<double>(m);
  const double rest = static_cast<double>(u + 2U - m);  // >= 1.0
  const double t_no_h_1 = static_cast<double>(u + 1U - m);  // >= 0.0
  const double t_h_0 = t_no_h_1 / dm;
  const double t_h_1 = dw - 1.0;
  const double t_no_h_2 = (weight >= 2U && m >= 2U) ? 0.5 * (dw - 1.0) * (dm - 1.0) : 0.0;
  const double t_h_2 = (weight >= 3U && m >= 2U) ? 0.5 * (dw - 1.0) * (dm - 1.0) * (dw - 2.0) / rest : 0.0;
  const double p1 = (2.0 / 3.0) * (t_no_h_1 + t_h_0) + (2.0 / 9.0) * t_h_1;
  const double p2 = (1.0 / 3.0) * t_no_h_1 + (4.0 / 9.0) * t_no_h_2 + (5.0 / 9.0) * t_h_1 + (4.0 / 27.0) * t_h_2;
  if (p1 <= 0.0) {
    return p2 > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
  }
  return p2 / p1;
}

// `columns` is the code length in columns (3n for tripled rows), `pair_words` the words one pair weighing reads.
// `paired_elimination` indicates whether tripled rows use paired 2-pivot-per-qubit elimination (where the exact
// paired-qubit hypergeometric formula applies) vs unpaired flat column elimination (support 2*weight in 3q columns).
inline PairScanPlan resolve_pair_scan(int request, std::size_t rank, std::size_t columns, bool tripled,
                                      int bound_weight, std::size_t pair_words, bool structural,
                                      bool paired_elimination = true) {
  PairScanPlan plan;
  if (request == 0) {
    plan.reason = "off";
    return plan;
  }
  if (!structural) {
    plan.reason = "lane";
    return plan;
  }
  const std::uint64_t pairs = rank < 2U ? 0U : static_cast<std::uint64_t>(rank) * (rank - 1U) / 2U;
  if (rank < 2U || pairs > kPairScanMaxPairs) {
    plan.reason = "rank";
    return plan;
  }
  const std::size_t weight = bound_weight <= 0 ? 0U : static_cast<std::size_t>(bound_weight);
  plan.gain = tripled && paired_elimination && (columns % 3U) == 0U
                  ? pair_scan_gain_tripled(weight, columns / 3U, rank)
                  : pair_scan_gain(tripled ? 2U * weight : weight, columns, rank);
  const double trial_ns = kTrialFixedNs + kTrialCellNs * static_cast<double>(rank) * static_cast<double>(columns);
  plan.cost = static_cast<double>(pairs) * (kPairFixedNs + kPairWordNs * static_cast<double>(pair_words)) / trial_ns;
  if (request == 1) {
    plan.enabled = true;
    return plan;
  }
  if (rank < static_cast<std::size_t>(kPairScanMinRank)) {
    plan.reason = "rank";
    return plan;
  }
  if (!(1.0 + plan.gain >= kPairScanMinSpeedup * (1.0 + plan.cost))) {
    plan.reason = "gain";
    return plan;
  }
  plan.enabled = true;
  return plan;
}

}  // namespace low_weight
