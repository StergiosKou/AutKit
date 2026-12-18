// Exact weight distribution by a Gray-code walk (contract in weight_count.hpp).
#include "weight_count.hpp"
#include "../algebra/deadline_clock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../algebra/checked_math.hpp"
#include "../algebra/packed_popcount.hpp"
#include "../algebra/packed_rref.hpp"
#include "../io/binary_io.hpp"
#include "pair_scan.hpp"
#include "threading.hpp"

namespace low_weight_native {
namespace {

using Clock = autkit_clock::Clock;
using Word = std::uint64_t;

// The largest dimension whose 2^k states fit the 64-bit counters with room.
constexpr std::size_t kMaxDimension = 62U;
// The low-row table holds at most this many bytes, to stay in the L1/L2 cache.
constexpr std::size_t kTableBytes = std::size_t{1} << 16U;
constexpr std::size_t kMaxLowRows = 12U;
// States one chunk covers, and chunks per worker at least, where the high
// rows allow.
constexpr std::size_t kChunkStateBits = 22U;
constexpr std::size_t kChunksPerWorker = 16U;
// Histogram copies, interleaved so that consecutive equal weights do not
// serialize on one counter.
constexpr std::size_t kCopies = 4U;
// The projection is read only after this much wall time.
constexpr double kProjectionMinSec = 0.02;
constexpr double kInfeasibleFactor = 2.0;

enum class Stop : int { None = 0, Timeout = 1, Projected = 2 };

std::uint64_t saturating_mul(std::uint64_t left, std::uint64_t right) {
  return checked_math::saturating_u64_mul(left, right);
}

std::uint64_t saturating_add(std::uint64_t left, std::uint64_t right) {
  return checked_math::saturating_u64_add(left, right);
}

void set_bit(Word *row, std::size_t col) { row[col >> 6U] |= Word{1} << (col & 63U); }

bool get_bit(const Word *row, std::size_t col) { return ((row[col >> 6U] >> (col & 63U)) & 1U) != 0U; }

// What the walk reads: `walk` holds, per generator, the `width` words whose
// weight is counted (the non-pivot part under the Hamming metric, X then Z
// halves of `half` words each under the Pauli metric), and `full` the whole
// row for the collected codewords.
struct Walk {
  std::size_t dimension = 0U;
  std::size_t cols = 0U;
  std::size_t words = 0U;
  bool pauli = false;
  std::size_t half = 0U;
  std::size_t width = 0U;
  std::size_t max_weight = 0U;
  std::vector<Word> walk;
  std::vector<Word> full;
};

// Reduces the rows, refusing dependent ones, and lays out what the walk reads.
Walk prepare_walk(const PackedMatrixView &matrix, bool pauli, Clock::time_point deadline, bool &timed_out) {
  Walk out;
  timed_out = false;
  out.cols = matrix.cols;
  out.words = native_common::packed_word_count(matrix.cols);
  out.pauli = pauli;
  if (deadline != Clock::time_point::max() && Clock::now() >= deadline) {
    timed_out = true;
    return out;
  }
  std::vector<Word> basis(matrix.data, matrix.data + matrix.rows * out.words);
  std::vector<long long> pivots;
  pivots.reserve(matrix.rows);
  gf2_rref::PolledStop elimination_stop(
      [&]() {
        if (deadline != Clock::time_point::max() && Clock::now() >= deadline) {
          timed_out = true;
        }
        return timed_out;
      },
      256U);
  const std::size_t rank = gf2_rref::eliminate(
      gf2_rref::SlabRows{basis.data(), out.words}, matrix.rows, out.words, matrix.cols,
      gf2_rref::NaturalOrder{matrix.cols}, 0U, [&](long long column) { pivots.push_back(column); }, elimination_stop);
  if (timed_out) {
    return out;
  }
  if (rank != matrix.rows) {
    throw std::invalid_argument("weight count rows must be linearly independent");
  }
  if (rank > kMaxDimension) {
    throw std::invalid_argument("weight count dimension exceeds 62");
  }
  out.dimension = rank;
  out.full = basis;
  if (pauli) {
    if (matrix.cols % 2U != 0U) {
      throw std::invalid_argument("Pauli weight count rows need an even column count [X|Z]");
    }
    const std::size_t qubits = matrix.cols / 2U;
    out.half = native_common::packed_word_count(qubits);
    out.width = 2U * out.half;
    out.max_weight = qubits;
    out.walk.assign(rank * out.width, 0U);
    for (std::size_t row = 0U; row < rank; ++row) {
      const Word *source = basis.data() + row * out.words;
      Word *target = out.walk.data() + row * out.width;
      for (std::size_t qubit = 0U; qubit < qubits; ++qubit) {
        if (get_bit(source, qubit)) {
          set_bit(target, qubit);
        }
        if (get_bit(source, qubits + qubit)) {
          set_bit(target + out.half, qubit);
        }
      }
    }
    return out;
  }
  // Each reduced row is the only one set on its pivot column, so a codeword
  // has one pivot bit per message bit: only the other columns are walked.
  std::vector<char> pivot(matrix.cols, 0);
  for (const long long column : pivots) {
    pivot[static_cast<std::size_t>(column)] = 1;
  }
  std::vector<std::size_t> rest;
  rest.reserve(matrix.cols - rank);
  for (std::size_t col = 0U; col < matrix.cols; ++col) {
    if (pivot[col] == 0) {
      rest.push_back(col);
    }
  }
  out.width = native_common::packed_word_count(rest.size());
  out.max_weight = matrix.cols;
  out.walk.assign(rank * std::max<std::size_t>(out.width, 1U), 0U);
  out.width = std::max<std::size_t>(out.width, 1U);
  for (std::size_t row = 0U; row < rank; ++row) {
    const Word *source = basis.data() + row * out.words;
    Word *target = out.walk.data() + row * out.width;
    for (std::size_t bit = 0U; bit < rest.size(); ++bit) {
      if (get_bit(source, rest[bit])) {
        set_bit(target, bit);
      }
    }
  }
  return out;
}

// The tables of every sum of the `low` first generators: the walked words,
// the message weight (Hamming), and the whole row when rows are collected.
struct Tables {
  std::size_t low = 0U;
  std::vector<Word> walk;
  std::vector<std::uint8_t> message;
  std::vector<Word> full;
};

Tables build_tables(const Walk &walk, std::size_t low, bool with_full) {
  Tables out;
  out.low = low;
  const std::size_t entries = std::size_t{1} << low;
  out.walk.assign(entries * walk.width, 0U);
  out.message.assign(entries, 0U);
  if (with_full) {
    out.full.assign(entries * walk.words, 0U);
  }
  for (std::size_t entry = 1U; entry < entries; ++entry) {
    const std::size_t bit = static_cast<std::size_t>(__builtin_ctzll(entry));
    const std::size_t previous = entry & (entry - 1U);
    packed_words::xor_words_into(out.walk.data() + entry * walk.width, out.walk.data() + previous * walk.width,
                                 walk.walk.data() + bit * walk.width, walk.width);
    out.message[entry] = static_cast<std::uint8_t>(out.message[previous] + 1U);
    if (with_full) {
      packed_words::xor_words_into(out.full.data() + entry * walk.words, out.full.data() + previous * walk.words,
                                   walk.full.data() + bit * walk.words, walk.words);
    }
  }
  return out;
}

// One worker's counts and collected rows.
struct WorkerState {
  std::vector<std::uint64_t> histogram;
  std::vector<Word> acc;
  std::vector<Word> acc_full;
  std::vector<Word> collected;
  std::vector<int> collected_weights;
};

struct Shared {
  const Walk *walk = nullptr;
  const Tables *tables = nullptr;
  std::size_t chunk_bits = 0U;
  std::size_t chunks = 0U;
  int collect_weight = -1;
  std::uint64_t max_collect_rows = 0U;
  // Polled inside a chunk too, since one chunk of wide rows can take far longer than the cutoff.
  Clock::time_point deadline = Clock::time_point::max();
  alignas(128) std::atomic<std::size_t> next_chunk{0U};
  alignas(128) std::atomic<int> stop{0};
  alignas(128) std::atomic<std::uint64_t> states_done{0U};
  alignas(128) std::atomic<std::uint64_t> collected_rows{0U};
  alignas(128) std::atomic<bool> overflow{false};
};

#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
template <bool Pauli>
std::size_t count_block_wide_neon(const Word *acc, const Word *table, const std::uint8_t *message, std::size_t entries,
                                  std::size_t block_words, int base, std::uint64_t *histogram, std::size_t stride,
                                  int collect_weight, const std::function<void(std::size_t, int)> *collect) {
  if (block_words == 0U || entries < 8U || block_words > 1023U) {
    return 0U;
  }
  const std::size_t row_stride = Pauli ? 2U * block_words : block_words;
  const uint8x8_t zero8 = vdup_n_u8(0U);
  std::uint16_t totals[64];
  std::size_t entry = 0U;
  while (entry + 8U <= entries) {
    const std::size_t batch = std::min<std::size_t>(64U, (entries - entry) & ~std::size_t{7U});
    if constexpr (Pauli) {
      std::memset(totals, 0, batch * sizeof(std::uint16_t));
    } else {
      for (std::size_t r = 0U; r < batch; ++r) {
        totals[r] = static_cast<std::uint16_t>(base + static_cast<int>(message[entry + r]));
      }
    }
    std::size_t w_off = 0U;
    for (; w_off + 8U <= block_words; w_off += 8U) {
      const uint64x2_t ax0 = vld1q_u64(acc + w_off);
      const uint64x2_t ax1 = vld1q_u64(acc + w_off + 2U);
      const uint64x2_t ax2 = vld1q_u64(acc + w_off + 4U);
      const uint64x2_t ax3 = vld1q_u64(acc + w_off + 6U);
      uint64x2_t az0 = vdupq_n_u64(0ULL), az1 = az0, az2 = az0, az3 = az0;
      if constexpr (Pauli) {
        az0 = vld1q_u64(acc + block_words + w_off);
        az1 = vld1q_u64(acc + block_words + w_off + 2U);
        az2 = vld1q_u64(acc + block_words + w_off + 4U);
        az3 = vld1q_u64(acc + block_words + w_off + 6U);
      }
      for (std::size_t r = 0U; r < batch; r += 8U) {
        const Word *base_ptr = table + (entry + r) * row_stride + w_off;
        uint16x8_t c[8];
        for (std::size_t lane = 0U; lane < 8U; ++lane) {
          const Word *at = base_ptr + lane * row_stride;
          uint8x16_t b0, b1;
          if constexpr (Pauli) {
            const Word *atz = at + block_words;
            const uint8x16_t c0 = vcntq_u8(vreinterpretq_u8_u64(
                vorrq_u64(veorq_u64(vld1q_u64(at), ax0), veorq_u64(vld1q_u64(atz), az0))));
            const uint8x16_t c1 = vcntq_u8(vreinterpretq_u8_u64(
                vorrq_u64(veorq_u64(vld1q_u64(at + 2U), ax1), veorq_u64(vld1q_u64(atz + 2U), az1))));
            const uint8x16_t c2 = vcntq_u8(vreinterpretq_u8_u64(
                vorrq_u64(veorq_u64(vld1q_u64(at + 4U), ax2), veorq_u64(vld1q_u64(atz + 4U), az2))));
            const uint8x16_t c3 = vcntq_u8(vreinterpretq_u8_u64(
                vorrq_u64(veorq_u64(vld1q_u64(at + 6U), ax3), veorq_u64(vld1q_u64(atz + 6U), az3))));
            b0 = vaddq_u8(c0, c1);
            b1 = vaddq_u8(c2, c3);
          } else {
            const uint8x16_t c0 = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at), ax0)));
            const uint8x16_t c1 = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + 2U), ax1)));
            const uint8x16_t c2 = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + 4U), ax2)));
            const uint8x16_t c3 = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(at + 6U), ax3)));
            b0 = vaddq_u8(c0, c1);
            b1 = vaddq_u8(c2, c3);
          }
          c[lane] = vpaddlq_u8(vaddq_u8(b0, b1));
        }
        const uint16x8_t p0 = vpaddq_u16(c[0], c[1]);
        const uint16x8_t p1 = vpaddq_u16(c[2], c[3]);
        const uint16x8_t p2 = vpaddq_u16(c[4], c[5]);
        const uint16x8_t p3 = vpaddq_u16(c[6], c[7]);
        const uint16x8_t chunk_w8 = vpaddq_u16(vpaddq_u16(p0, p1), vpaddq_u16(p2, p3));
        vst1q_u16(totals + r, vaddq_u16(vld1q_u16(totals + r), chunk_w8));
      }
    }
    const std::size_t rem = block_words - w_off;
    if (rem > 0U) {
      for (std::size_t r = 0U; r < batch; r += 8U) {
        const Word *base_ptr = table + (entry + r) * row_stride + w_off;
        uint16x8_t c[8];
        for (std::size_t lane = 0U; lane < 8U; ++lane) {
          const Word *at = base_ptr + lane * row_stride;
          uint8x16_t bytes = vdupq_n_u8(0U);
          std::size_t w = 0U;
          for (; w + 2U <= rem; w += 2U) {
            if constexpr (Pauli) {
              const uint64x2_t joined = vorrq_u64(
                  veorq_u64(vld1q_u64(at + w), vld1q_u64(acc + w_off + w)),
                  veorq_u64(vld1q_u64(at + block_words + w), vld1q_u64(acc + block_words + w_off + w)));
              bytes = vaddq_u8(bytes, vcntq_u8(vreinterpretq_u8_u64(joined)));
            } else {
              bytes = vaddq_u8(bytes, vcntq_u8(vreinterpretq_u8_u64(
                                          veorq_u64(vld1q_u64(at + w), vld1q_u64(acc + w_off + w)))));
            }
          }
          if (w < rem) {
            if constexpr (Pauli) {
              const uint64x1_t tail = vorr_u64(
                  veor_u64(vld1_u64(at + w), vld1_u64(acc + w_off + w)),
                  veor_u64(vld1_u64(at + block_words + w), vld1_u64(acc + block_words + w_off + w)));
              bytes = vaddq_u8(bytes, vcombine_u8(vcnt_u8(vreinterpret_u8_u64(tail)), zero8));
            } else {
              const uint64x1_t tail = veor_u64(vld1_u64(at + w), vld1_u64(acc + w_off + w));
              bytes = vaddq_u8(bytes, vcombine_u8(vcnt_u8(vreinterpret_u8_u64(tail)), zero8));
            }
          }
          c[lane] = vpaddlq_u8(bytes);
        }
        const uint16x8_t p0 = vpaddq_u16(c[0], c[1]);
        const uint16x8_t p1 = vpaddq_u16(c[2], c[3]);
        const uint16x8_t p2 = vpaddq_u16(c[4], c[5]);
        const uint16x8_t p3 = vpaddq_u16(c[6], c[7]);
        const uint16x8_t chunk_w8 = vpaddq_u16(vpaddq_u16(p0, p1), vpaddq_u16(p2, p3));
        vst1q_u16(totals + r, vaddq_u16(vld1q_u16(totals + r), chunk_w8));
      }
    }
    for (std::size_t r = 0U; r < batch; ++r) {
      const std::size_t at = entry + r;
      const int weight = static_cast<int>(totals[r]);
      ++histogram[(at & (kCopies - 1U)) * stride + static_cast<std::size_t>(weight)];
      if (weight <= collect_weight && weight > 0 && collect != nullptr) {
        (*collect)(at, weight);
      }
    }
    entry += batch;
  }
  return entry;
}
#endif

// Counts the 2^low codewords that extend the high sum `acc_words` (message
// weight `base`), one weight per entry of the table.
template <std::size_t Width, bool Pauli>
void count_block(const Word *acc_words, const Word *table, const std::uint8_t *message, std::size_t entries,
                 std::size_t width, std::size_t half, int base, std::uint64_t *histogram, std::size_t stride,
                 int collect_weight, const std::function<void(std::size_t, int)> *collect) {
  const std::size_t count_width = Width == 0U ? width : Width;
  // A fixed width reads the sum from a local copy: the histogram increments
  // are stores of the sum's own type, so the compiler would otherwise reload
  // every word of it for each entry.
  std::array<Word, Width == 0U ? 1U : Width> local{};
  const Word *acc = acc_words;
  if constexpr (Width != 0U) {
    std::copy(acc_words, acc_words + Width, local.begin());
    acc = local.data();
  }
  std::size_t entry = 0U;
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  // Sixteen table rows per step for 1..3 words (weights <= 192 fit in a byte),
  // eight table rows per step for 4..8 words widened to 16-bit lanes, and
  // 64-row 8-word chunk tiling above 8 words.
  constexpr std::size_t kBlockWords = Pauli ? Width / 2U : Width;
  constexpr low_weight::PairWeight kLayout = Pauli ? low_weight::PairWeight::PauliHalves : low_weight::PairWeight::Hamming;
  if constexpr (Width != 0U && kBlockWords >= 1U && kBlockWords <= 3U) {
    for (; entry + 16U <= entries; entry += 16U) {
      const uint8x16_t weights = low_weight::pair_scan_detail::block_weights<kLayout, kBlockWords>(acc, table, entry);
      std::uint8_t lanes[16];
      vst1q_u8(lanes, weights);
      for (std::size_t lane = 0U; lane < 16U; ++lane) {
        const std::size_t at = entry + lane;
        const int weight = Pauli ? static_cast<int>(lanes[lane])
                                 : base + static_cast<int>(message[at]) + static_cast<int>(lanes[lane]);
        ++histogram[(at & (kCopies - 1U)) * stride + static_cast<std::size_t>(weight)];
        if (weight <= collect_weight && weight > 0 && collect != nullptr) {
          (*collect)(at, weight);
        }
      }
    }
  } else if constexpr (Width != 0U && kBlockWords >= 4U && kBlockWords <= 8U) {
    for (; entry + 8U <= entries; entry += 8U) {
      const uint16x8_t weights = low_weight::pair_scan_detail::block_weights8_u16<kLayout, kBlockWords>(acc, table, entry);
      std::uint16_t lanes[8];
      vst1q_u16(lanes, weights);
      for (std::size_t lane = 0U; lane < 8U; ++lane) {
        const std::size_t at = entry + lane;
        const int weight = Pauli ? static_cast<int>(lanes[lane])
                                 : base + static_cast<int>(message[at]) + static_cast<int>(lanes[lane]);
        ++histogram[(at & (kCopies - 1U)) * stride + static_cast<std::size_t>(weight)];
        if (weight <= collect_weight && weight > 0 && collect != nullptr) {
          (*collect)(at, weight);
        }
      }
    }
  } else {
    const std::size_t block_words = Pauli ? (Width == 0U ? half : kBlockWords) : count_width;
    entry = count_block_wide_neon<Pauli>(
        acc, table, message, entries, block_words, base, histogram, stride, collect_weight, collect);
  }
#elif defined(AUTKIT_SIMD_HAS_AVX2) || defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  constexpr std::size_t kBlockWords = Pauli ? Width / 2U : Width;
  if constexpr (Width != 0U && kBlockWords >= 1U && kBlockWords <= 8U) {
    entry = packed_popcount::accumulate_weight_histogram_x86<kBlockWords, Pauli>(
        acc, table, message, entries, base, histogram, stride, collect_weight,
        collect_weight > 0 && collect != nullptr, [&](std::size_t at, int weight) { (*collect)(at, weight); });
  } else {
    const std::size_t block_words = Pauli ? (Width == 0U ? half : kBlockWords) : count_width;
    entry = packed_popcount::accumulate_weight_histogram_wide_x86<Pauli>(
        acc, table, message, entries, block_words, base, histogram, stride, collect_weight,
        collect_weight > 0 && collect != nullptr, [&](std::size_t at, int weight) { (*collect)(at, weight); });
  }
#endif
  for (; entry < entries; ++entry) {
    const Word *row = table + entry * count_width;
    int weight = 0;
    if constexpr (Pauli) {
      const std::size_t h = Width == 0U ? half : Width / 2U;
      for (std::size_t word = 0U; word < h; ++word) {
        weight += packed_popcount::popcount64((acc[word] ^ row[word]) | (acc[h + word] ^ row[h + word]));
      }
    } else {
      weight = base + static_cast<int>(message[entry]);
      for (std::size_t word = 0U; word < count_width; ++word) {
        weight += packed_popcount::popcount64(acc[word] ^ row[word]);
      }
    }
    ++histogram[(entry & (kCopies - 1U)) * stride + static_cast<std::size_t>(weight)];
    if (weight <= collect_weight && weight > 0 && collect != nullptr) {
      (*collect)(entry, weight);
    }
  }
}

using BlockFn = void (*)(const Word *, const Word *, const std::uint8_t *, std::size_t, std::size_t, std::size_t, int,
                         std::uint64_t *, std::size_t, int, const std::function<void(std::size_t, int)> *);

template <bool Pauli>
BlockFn block_for_width(std::size_t width) {
  if constexpr (Pauli) {
    switch (width) {
      case 2U: return &count_block<2U, true>;
      case 4U: return &count_block<4U, true>;
      case 6U: return &count_block<6U, true>;
      case 8U: return &count_block<8U, true>;
      case 10U: return &count_block<10U, true>;
      case 12U: return &count_block<12U, true>;
      case 14U: return &count_block<14U, true>;
      case 16U: return &count_block<16U, true>;
      default: return &count_block<0U, true>;
    }
  } else {
    switch (width) {
      case 1U: return &count_block<1U, false>;
      case 2U: return &count_block<2U, false>;
      case 3U: return &count_block<3U, false>;
      case 4U: return &count_block<4U, false>;
      case 5U: return &count_block<5U, false>;
      case 6U: return &count_block<6U, false>;
      case 7U: return &count_block<7U, false>;
      case 8U: return &count_block<8U, false>;
      case 9U: return &count_block<9U, false>;
      case 10U: return &count_block<10U, false>;
      case 11U: return &count_block<11U, false>;
      case 12U: return &count_block<12U, false>;
      case 13U: return &count_block<13U, false>;
      case 14U: return &count_block<14U, false>;
      case 15U: return &count_block<15U, false>;
      case 16U: return &count_block<16U, false>;
      default: return &count_block<0U, false>;
    }
  }
}

// Walks chunk `chunk` of the high states in Gray-code order; returns the high states it walked (fewer than the
// chunk's when a stop or the deadline cut it short).
std::uint64_t walk_chunk(Shared &shared, WorkerState &state, std::size_t chunk, BlockFn block) {
  const Walk &walk = *shared.walk;
  const Tables &tables = *shared.tables;
  const std::size_t high_rows = walk.dimension - tables.low;
  const std::size_t entries = std::size_t{1} << tables.low;
  const std::size_t stride = walk.max_weight + 1U;
  const bool collecting = shared.collect_weight > 0;
  const std::uint64_t first = static_cast<std::uint64_t>(chunk) << shared.chunk_bits;
  const std::uint64_t states = std::uint64_t{1} << shared.chunk_bits;
  std::fill(state.acc.begin(), state.acc.end(), 0U);
  if (collecting) {
    std::fill(state.acc_full.begin(), state.acc_full.end(), 0U);
  }
  const std::uint64_t gray = first ^ (first >> 1U);
  for (std::size_t bit = 0U; bit < high_rows; ++bit) {
    if (((gray >> bit) & 1U) != 0U) {
      const std::size_t row = tables.low + bit;
      packed_words::xor_words(state.acc.data(), walk.walk.data() + row * walk.width, walk.width);
      if (collecting) {
        packed_words::xor_words(state.acc_full.data(), walk.full.data() + row * walk.words, walk.words);
      }
    }
  }
  const std::function<void(std::size_t, int)> collect = [&](std::size_t entry, int weight) {
    if (shared.overflow.load(std::memory_order_relaxed)) {
      return;
    }
    if (shared.collected_rows.fetch_add(1U, std::memory_order_relaxed) + 1U > shared.max_collect_rows) {
      shared.overflow.store(true, std::memory_order_relaxed);
      return;
    }
    const std::size_t at = state.collected.size();
    state.collected.resize(at + walk.words);
    packed_words::xor_words_into(state.collected.data() + at, state.acc_full.data(),
                                 tables.full.data() + entry * walk.words, walk.words);
    state.collected_weights.push_back(weight);
  };
  for (std::uint64_t step = 0U; step < states; ++step) {
    if ((step & 63U) == 63U) {
      if (shared.stop.load(std::memory_order_relaxed) != 0) {
        return step;
      }
      if (shared.deadline != Clock::time_point::max() && Clock::now() >= shared.deadline) {
        int expected = 0;
        shared.stop.compare_exchange_strong(expected, static_cast<int>(Stop::Timeout));
        return step;
      }
    }
    const std::uint64_t high = first + step;
    const int base = __builtin_popcountll(high ^ (high >> 1U));
    block(state.acc.data(), tables.walk.data(), tables.message.data(), entries, walk.width, walk.half, base,
          state.histogram.data(), stride, shared.collect_weight, collecting ? &collect : nullptr);
    if (step + 1U < states) {
      const std::size_t row = tables.low + static_cast<std::size_t>(__builtin_ctzll(high + 1U));
      packed_words::xor_words(state.acc.data(), walk.walk.data() + row * walk.width, walk.width);
      if (collecting) {
        packed_words::xor_words(state.acc_full.data(), walk.full.data() + row * walk.words, walk.words);
      }
    }
  }
  return states;
}

const char *stop_name(Stop stop) {
  switch (stop) {
    case Stop::Timeout: return "timeout";
    case Stop::Projected: return "projected-over-budget";
    case Stop::None: break;
  }
  return "complete";
}

}  // namespace

void prepare_weight_count_options_from_environment(WeightCountOptions &options) {
  options.resolved_default_memory_budget_bytes =
      options.memory_budget_mb == 0 ? low_weight::default_memory_budget_bytes() : 0U;
  options.environment_controls_prepared = true;
}

LowWeightResponse count_weights(PackedMatrixView matrix, const WeightCountOptions &options) {
  if (!options.environment_controls_prepared) {
    throw std::logic_error("weight count options must be prepared from the environment before the walk");
  }
  if (options.memory_budget_mb < 0 || !(options.timeout_sec >= 0.0)) {
    throw std::invalid_argument("weight count memory_budget_mb and timeout_sec must be non-negative");
  }
  const Clock::time_point started = Clock::now();
  if (matrix.cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("weight count column count exceeds the supported signed-int weight range");
  }
  const std::size_t words = native_common::packed_word_count(matrix.cols);
  if (matrix.rows != 0U && matrix.words != words) {
    throw std::invalid_argument("weight count rows have the wrong packed width");
  }
  if (has_padding_bits(matrix)) {
    throw std::invalid_argument("weight count rows have bits set past the column count");
  }
  const Clock::time_point deadline = checked_math::clock_deadline_after_finite(options.timeout_sec, started);
  const std::uint64_t budget = options.memory_budget_mb > 0
                                   ? static_cast<std::uint64_t>(options.memory_budget_mb) << 20U
                                   : options.resolved_default_memory_budget_bytes;
  // Preparation copies the rows twice and lays out the walked rows, a pivot mask and the other columns' list: admit
  // that by shape before allocating any of it.
  const std::uint64_t row_bytes = saturating_mul(saturating_mul(matrix.rows, words), sizeof(Word));
  const std::uint64_t preparation =
      saturating_add(saturating_add(saturating_mul(row_bytes, 3U), saturating_mul(matrix.rows, sizeof(long long))),
                     saturating_mul(matrix.cols, 1U + sizeof(std::size_t)));
  const auto early_response = [&](const char *status) {
    LowWeightResponse resp;
    resp.cols = matrix.cols;
    resp.words = words;
    resp.rows.words = words;
    std::ostringstream out;
    out << "{\"method\":\"weight-count\",\"status\":\"" << status << "\",\"dimension\":" << matrix.rows
        << ",\"cols\":" << matrix.cols << ",\"metric\":\"" << (options.pauli ? "pauli" : "hamming") << "\""
        << ",\"states_done\":0,\"low_rows\":0,\"chunks\":0,\"collect_weight\":" << options.collect_weight
        << ",\"collected\":false,\"collected_rows\":0,\"counts\":[],\"effective_threads\":0"
        << ",\"memory_budget_bytes\":" << budget << ",\"memory_fixed_bytes\":" << preparation
        << ",\"time_sec\":" << std::chrono::duration<double>(Clock::now() - started).count() << '}';
    resp.payload_json = out.str();
    return resp;
  };
  if (preparation > budget) {
    return early_response("memory");
  }
  bool prep_timed_out = false;
  const Walk walk = prepare_walk(matrix, options.pauli, deadline, prep_timed_out);
  if (prep_timed_out) {
    return early_response("timeout");
  }
  const std::uint64_t max_state_workers = std::max<std::uint64_t>(
      1U, (std::uint64_t{1} << std::min<std::size_t>(walk.dimension, 62U)) >> 16U);
  const int threads = static_cast<int>(std::min<std::uint64_t>(
      static_cast<std::uint64_t>(std::max(1, low_weight::resolve_worker_threads(options.threads))),
      max_state_workers));
  // Low rows whose table fits kTableBytes (a zero-width walk still takes one word per entry).
  const std::uint64_t entry_bytes = std::max<std::size_t>(1U, walk.width) * sizeof(Word);
  const std::uint64_t table_entries = std::max<std::uint64_t>(1U, kTableBytes / entry_bytes);
  const std::size_t table_rows = std::max<std::size_t>(
      1U, std::min<std::size_t>(kMaxLowRows, static_cast<std::size_t>(63 - __builtin_clzll(table_entries))));
  const std::size_t low = std::min(walk.dimension, table_rows);
  const std::size_t high_rows = walk.dimension - low;
  std::size_t chunk_bits = kChunkStateBits > low ? kChunkStateBits - low : 0U;
  std::size_t spread_bits = 0U;
  while ((std::size_t{1} << spread_bits) < kChunksPerWorker * static_cast<std::size_t>(threads)) {
    ++spread_bits;
  }
  chunk_bits = std::min(chunk_bits, high_rows > spread_bits ? high_rows - spread_bits : 0U);
  const std::size_t chunks = std::size_t{1} << (high_rows - chunk_bits);
  const int workers = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(threads), chunks));
  const bool collecting = options.collect_weight > 0;
  const std::size_t stride = walk.max_weight + 1U;
  // Every allocation is fixed by the shape and the worker count, except the
  // collected rows, bounded by `max_collect_rows` (twice while sorted).
  std::uint64_t fixed = saturating_mul(walk.walk.size() + walk.full.size(), sizeof(Word));
  fixed = saturating_add(fixed, saturating_mul(std::uint64_t{1} << low,
                                               (walk.width + (collecting ? words : 0U)) * sizeof(Word) + 1U));
  fixed = saturating_add(fixed, saturating_mul(static_cast<std::uint64_t>(workers),
                                               kCopies * stride * sizeof(std::uint64_t) +
                                                   (walk.width + words) * sizeof(Word)));
  if (collecting) {
    // Per collected row: the worker vectors at up to three times their size
    // while they grow, the sort index, and the returned copy.
    const std::uint64_t per_row = 3U * (words * sizeof(Word) + sizeof(int)) +
                                  2U * sizeof(std::pair<int, const Word *>) + words * sizeof(Word);
    fixed = saturating_add(fixed, saturating_mul(options.max_collect_rows, per_row));
  }
  std::vector<std::uint64_t> counts;
  std::string status;
  LowWeightResponse response;
  response.cols = matrix.cols;
  response.words = words;
  response.rows.words = words;
  bool collected = false;
  std::uint64_t states_done = 0U;
  if (fixed > budget) {
    status = "memory";
  } else {
    const Tables tables = build_tables(walk, low, collecting);
    Shared shared;
    shared.walk = &walk;
    shared.tables = &tables;
    shared.chunk_bits = chunk_bits;
    shared.chunks = chunks;
    shared.collect_weight = options.collect_weight;
    shared.max_collect_rows = options.max_collect_rows;
    shared.deadline = deadline;
    std::vector<WorkerState> states(static_cast<std::size_t>(workers));
    for (WorkerState &state : states) {
      state.histogram.assign(kCopies * stride, 0U);
      state.acc.assign(walk.width, 0U);
      state.acc_full.assign(collecting ? words : 0U, 0U);
    }
    const BlockFn block = walk.pauli ? block_for_width<true>(walk.width) : block_for_width<false>(walk.width);
    const std::uint64_t total = walk.dimension >= 64U ? 0U : std::uint64_t{1} << walk.dimension;
    auto work = [&](int worker) {
      WorkerState &state = states[static_cast<std::size_t>(worker)];
      while (shared.stop.load(std::memory_order_relaxed) == 0) {
        const std::size_t chunk = shared.next_chunk.fetch_add(1U, std::memory_order_relaxed);
        if (chunk >= chunks) {
          break;
        }
        const std::uint64_t walked = walk_chunk(shared, state, chunk, block) << low;
        const std::uint64_t done = shared.states_done.fetch_add(walked, std::memory_order_relaxed) + walked;
        const Clock::time_point now = Clock::now();
        if (now >= deadline) {
          int expected = 0;
          shared.stop.compare_exchange_strong(expected, static_cast<int>(Stop::Timeout));
          break;
        }
        const double elapsed = std::chrono::duration<double>(now - started).count();
        if (options.stop_when_infeasible && deadline != Clock::time_point::max() && elapsed >= kProjectionMinSec &&
            done < total) {
          const double rate = static_cast<double>(done) / elapsed;
          const double needed = static_cast<double>(total - done) / rate;
          if (needed > kInfeasibleFactor * std::chrono::duration<double>(deadline - now).count()) {
            int expected = 0;
            shared.stop.compare_exchange_strong(expected, static_cast<int>(Stop::Projected));
            break;
          }
        }
      }
    };
    if (workers > 1) {
      low_weight::WorkerPool pool(workers);
      pool.run_indexed(workers, work);
    } else {
      work(0);
    }
    states_done = shared.states_done.load();
    const Stop stop = static_cast<Stop>(shared.stop.load());
    status = stop_name(stop);
    if (stop == Stop::None) {
      counts.assign(stride, 0U);
      for (const WorkerState &state : states) {
        for (std::size_t copy = 0U; copy < kCopies; ++copy) {
          for (std::size_t weight = 0U; weight < stride; ++weight) {
            counts[weight] += state.histogram[copy * stride + weight];
          }
        }
      }
      collected = collecting && !shared.overflow.load();
      if (collected) {
        std::vector<std::pair<int, const Word *>> order;
        for (const WorkerState &state : states) {
          for (std::size_t index = 0U; index < state.collected_weights.size(); ++index) {
            order.emplace_back(state.collected_weights[index], state.collected.data() + index * words);
          }
        }
        std::sort(order.begin(), order.end(), [&](const auto &a, const auto &b) {
          if (a.first != b.first) {
            return a.first < b.first;
          }
          return std::lexicographical_compare(a.second, a.second + words, b.second, b.second + words);
        });
        response.rows.slab.reserve(order.size() * words);
        for (const auto &item : order) {
          response.rows.append(item.second);
        }
      }
    }
  }
  std::ostringstream out;
  out << "{\"method\":\"weight-count\",\"status\":\"" << status << "\",\"dimension\":" << walk.dimension
      << ",\"cols\":" << matrix.cols << ",\"metric\":\"" << (walk.pauli ? "pauli" : "hamming") << "\""
      << ",\"states_done\":" << states_done << ",\"low_rows\":" << low << ",\"chunks\":" << chunks
      << ",\"collect_weight\":" << options.collect_weight << ",\"collected\":" << (collected ? "true" : "false")
      << ",\"collected_rows\":" << (collected ? response.rows.size() : 0U) << ",\"counts\":[";
  for (std::size_t weight = 0U; weight < counts.size(); ++weight) {
    out << (weight == 0U ? "" : ",") << counts[weight];
  }
  out << "],\"effective_threads\":" << workers << ",\"memory_budget_bytes\":" << budget
      << ",\"memory_fixed_bytes\":" << fixed
      << ",\"time_sec\":" << std::chrono::duration<double>(Clock::now() - started).count() << '}';
  response.payload_json = out.str();
  return response;
}

}  // namespace low_weight_native
