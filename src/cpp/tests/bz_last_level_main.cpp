// BZ's last message index against scalar counts. The walker (MessageWalker::last_level, through a weight-2 walk
// whose first index p leaves the start p + 1, and through the whole weight-2 walk, whose two indices run in one
// loop) emits exactly the codewords under the cap, in row order, at ranks below, at and above 16, every start (the
// 16-row, 8-row and scalar tails where start > rank - 16 included) and rows of 1 to 9 words (9: the generic path).
// On AArch64 NEON the 16-row and 8-row lane filters (rows_below_cap) are also compared with popcounts row by row:
// random, sparse, near and maximal-weight rows, caps at the row weights and at the lane limits (192, 255, 256, 64
// per word and one more). Prints "bz last level passed", or "bz last level passed
// without NEON lanes" where the lane kernel is not built.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <numeric>
#include <random>
#include <vector>

#include "core/low_weight/bz_low_weight.cpp"

namespace {

using low_weight_native::Word;

template <std::size_t Width>
long walker_mismatches(std::mt19937_64 &rng) {
  using namespace low_weight_native;
  long bad = 0;
  for (const std::size_t rank : {4U, 15U, 16U, 17U, 20U, 31U, 32U, 33U, 40U}) {
    InformationSet set;
    set.red_words = Width;
    set.columns.resize(rank);
    std::iota(set.columns.begin(), set.columns.end(), 0);
    set.redundancy.resize(64U * Width);
    std::iota(set.redundancy.begin(), set.redundancy.end(), static_cast<int>(rank));
    set.red_rows.resize(rank * Width);
    for (Word &word : set.red_rows) {
      word = rng() & rng();
    }
    const std::size_t words = (rank + 64U * Width + 63U) / 64U;
    auto weight_of = [&](std::size_t a, std::size_t b) {
      int weight = 0;
      for (std::size_t word = 0U; word < Width; ++word) {
        weight += __builtin_popcountll(set.red_rows[a * Width + word] ^ set.red_rows[b * Width + word]);
      }
      return weight;
    };
    const int typical = weight_of(0U, 1U);
    for (const int keep : {1, 2, typical - 4, typical, typical + 2, static_cast<int>(64U * Width) + 2}) {
      StepPlan plan;
      plan.set = &set;
      plan.rank = rank;
      plan.message_weight = 2U;
      plan.keep = keep;
      plan.words = words;
      plan.hit_row_limit = std::uint64_t{1} << 40U;
      std::atomic<bool> stop{false};
      std::atomic<int> reason{0};
      std::atomic<std::uint64_t> hit_rows{0U};
      HitBuffer hits;
      hits.reset(words, 64U);
      MessageWalker walker(plan, stop, reason, hit_rows, hits);
      const int cap = keep - 2 + 1;
      std::vector<Word> every;
      for (std::size_t first = 0U; first < rank; ++first) {
        hits.clear();
        const std::size_t prefix[1] = {first};
        walker.walk(prefix, 1U);
        std::vector<Word> want;
        for (std::size_t last = first + 1U; last < rank; ++last) {
          if (weight_of(first, last) >= cap) {
            continue;
          }
          std::vector<Word> row(words, 0U);
          row[first / 64U] |= Word{1} << (first % 64U);
          row[last / 64U] |= Word{1} << (last % 64U);
          for (std::size_t bit = 0U; bit < 64U * Width; ++bit) {
            const Word sum = set.red_rows[first * Width + bit / 64U] ^ set.red_rows[last * Width + bit / 64U];
            if (((sum >> (bit % 64U)) & 1U) != 0U) {
              const std::size_t col = rank + bit;
              row[col / 64U] |= Word{1} << (col % 64U);
            }
          }
          want.insert(want.end(), row.begin(), row.end());
        }
        std::vector<Word> got;
        hits.for_each_row([&](const Word *row) { got.insert(got.end(), row, row + words); });
        if (got != want) {
          ++bad;
        }
        every.insert(every.end(), want.begin(), want.end());
      }
      // The whole weight-2 walk from no prefix runs both indices in one loop: every pair, in order.
      hits.clear();
      walker.walk(nullptr, 0U);
      std::vector<Word> got;
      hits.for_each_row([&](const Word *row) { got.insert(got.end(), row, row + words); });
      if (got != every) {
        ++bad;
      }
    }
  }
  return bad;
}

#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
template <std::size_t Width>
long lane_mismatches(std::mt19937_64 &rng) {
  long bad = 0;
  std::vector<Word> rows(16U * Width);
  std::vector<Word> acc(Width);
  for (int trial = 0; trial < 20000; ++trial) {
    const int mode = trial % 5;
    for (Word &word : acc) {
      word = mode == 4 ? ~Word{0} : rng();
    }
    for (std::size_t index = 0U; index < rows.size(); ++index) {
      const Word sum = acc[index % Width];
      switch (mode) {
        case 1: rows[index] = rng() & rng(); break;                   // sparse
        case 2: rows[index] = sum ^ (rng() & rng() & rng()); break;  // near the sum: light rows
        case 3: rows[index] = ~sum; break;                           // every bit differs: weight 64 per word
        case 4: rows[index] = 0U; break;                             // an all-ones sum: weight 64 per word
        default: rows[index] = rng(); break;
      }
    }
    int weights[16];
    for (std::size_t row = 0U; row < 16U; ++row) {
      weights[row] = 0;
      for (std::size_t word = 0U; word < Width; ++word) {
        weights[row] += __builtin_popcountll(acc[word] ^ rows[row * Width + word]);
      }
    }
    const int top = static_cast<int>(64U * Width);
    for (int cap : {1, 2, weights[0], weights[0] + 1, weights[7], weights[15] + 1, 192, 193, 255, 256, top, top + 1,
                    static_cast<int>(rng() % (static_cast<std::uint64_t>(top) + 2U))}) {
      if (cap <= 0) {
        continue;
      }
      std::uint64_t want = 0U;
      for (std::size_t row = 0U; row < 16U; ++row) {
        if (weights[row] < cap) {
          want |= std::uint64_t{0xFU} << (4U * row);
        }
      }
      if (low_weight_native::rows_below_cap16<Width>(acc.data(), rows.data(), cap) != want) {
        ++bad;
      }
      // The 8-row filter on the first and on the last eight rows.
      if (low_weight_native::rows_below_cap<8U, Width>(acc.data(), rows.data(), cap) != (want & 0xFFFFFFFFU) ||
          low_weight_native::rows_below_cap<8U, Width>(acc.data(), rows.data() + 8U * Width, cap) != (want >> 32U)) {
        ++bad;
      }
    }
  }
  return bad;
}

#endif

}  // namespace

int main() {
  std::mt19937_64 rng(7);
  long bad = walker_mismatches<1>(rng) + walker_mismatches<2>(rng) + walker_mismatches<3>(rng) +
             walker_mismatches<4>(rng) + walker_mismatches<5>(rng) + walker_mismatches<6>(rng) +
             walker_mismatches<7>(rng) + walker_mismatches<8>(rng) + walker_mismatches<9>(rng);
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  bad += lane_mismatches<1>(rng) + lane_mismatches<2>(rng) + lane_mismatches<3>(rng) + lane_mismatches<4>(rng) +
         lane_mismatches<5>(rng) + lane_mismatches<6>(rng) + lane_mismatches<7>(rng) + lane_mismatches<8>(rng);
  const char *done = "bz last level passed";
#else
  const char *done = "bz last level passed without NEON lanes";
#endif
  if (bad != 0) {
    std::printf("bz last level: %ld mismatches\n", bad);
    return 1;
  }
  std::printf("%s\n", done);
  return 0;
}
