// Differential harness for random-GE's pair pass (src/cpp/core/low_weight/pair_scan.hpp).
//
// 1. scan_row_pairs() reports exactly the pairs a brute-force enumeration finds at or below the bound, in increasing
//    (i, j), for every metric and width (explicit NEON and portable paths alike), including row counts below and
//    across a sixteen-row block, bounds below every weight and above every weight, and a hit() that stops the scan;
//    and its stop predicate is polled at bounded intervals of pairs whether or not any pair qualifies.
// 2. On reduced echelon rows (each a distinct unit vector on the information set) the pairs and the single rows are
//    pairwise distinct codewords, so a trial offers each codeword at most once.
// 3. The gate keeps sparse low-weight shapes on the plain trial and admits dense ones; forced requests behave.
// 4. Invariance: for a code automorphism g (a cyclic shift of a quasi-cyclic code), eliminating under the column
//    order g(pi) gives exactly the g-images of the reduced rows under pi, row by row, and the pass offers the g-images
//    of the same pairs, where it stops included. So a trial and its image are equally likely and produce orbit-mates:
//    the saturation stop's premise that orbit-mates are produced with the same probability per trial holds.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "algebra/packed_rref.hpp"
#include "low_weight/pair_scan.hpp"

using low_weight::PairWeight;

namespace {

int failures = 0;
// Pairs the invariance cases offered, and the cases where the pass reached its one-pair-per-row stop.
std::size_t invariance_pairs = 0U;
std::size_t invariance_stops = 0U;

void check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

// The metric weight of row_a ^ row_b, bit by bit.
int reference_weight(const std::vector<std::uint64_t> &rows, std::size_t a, std::size_t b, std::size_t width,
                     PairWeight metric) {
  const std::size_t stride = low_weight::pair_row_stride(metric, width);
  const std::uint64_t *ra = rows.data() + a * stride;
  const std::uint64_t *rb = rows.data() + b * stride;
  int weight = 0;
  for (std::size_t word = 0U; word < width; ++word) {
    for (int bit = 0; bit < 64; ++bit) {
      const std::uint64_t mask = std::uint64_t{1} << bit;
      if (metric == PairWeight::PauliHalves) {
        weight += (((ra[word] ^ rb[word]) | (ra[width + word] ^ rb[width + word])) & mask) != 0U ? 1 : 0;
      } else {
        weight += ((ra[word] ^ rb[word]) & mask) != 0U ? 1 : 0;
      }
    }
  }
  return metric == PairWeight::TripledFlat ? weight / 2 : weight;
}

// Random rows whose bits stay within `bits` per half (PauliHalves) or row; tripled flat rows get even popcounts.
std::vector<std::uint64_t> random_rows(std::mt19937_64 &rng, std::size_t count, std::size_t width, PairWeight metric,
                                       std::size_t bits, double density) {
  const std::size_t stride = low_weight::pair_row_stride(metric, width);
  std::vector<std::uint64_t> rows(count * stride, 0U);
  std::bernoulli_distribution one(density);
  for (std::size_t row = 0U; row < count; ++row) {
    for (std::size_t half = 0U; half < (metric == PairWeight::PauliHalves ? 2U : 1U); ++half) {
      for (std::size_t bit = 0U; bit < bits; ++bit) {
        if (one(rng)) {
          rows[row * stride + half * width + bit / 64U] |= std::uint64_t{1} << (bit % 64U);
        }
      }
    }
    if (metric == PairWeight::TripledFlat) {
      // Keep popcounts even, as for [X|Z|X+Z] rows: clear the lowest set bit of an odd row.
      int parity = 0;
      for (std::size_t word = 0U; word < width; ++word) {
        parity ^= __builtin_popcountll(rows[row * stride + word]) & 1;
      }
      for (std::size_t word = 0U; parity != 0 && word < width; ++word) {
        std::uint64_t &value = rows[row * stride + word];
        if (value != 0U) {
          value &= value - 1U;
          parity = 0;
        }
      }
    }
  }
  return rows;
}

void differential(std::mt19937_64 &rng, PairWeight metric, std::size_t width, std::size_t count, int bound,
                  std::size_t stop_after) {
  const std::size_t bits = 64U * width - (width > 1U ? rng() % 64U : 0U);
  const std::vector<std::uint64_t> rows = random_rows(rng, count, width, metric, bits, 0.3 + 0.4 * (rng() % 3) / 2.0);
  const int max_raw = static_cast<int>(bits);
  // The qualifying pairs in order, and the pairs a scan stopped by hit() has weighed: every pair up to and including
  // the stopping one, on every path.
  std::vector<std::pair<std::size_t, std::size_t>> expected;
  std::uint64_t expected_weighed = 0U;
  for (std::size_t i = 0U; i + 1U < count; ++i) {
    for (std::size_t j = i + 1U; j < count; ++j) {
      if (stop_after == 0U || expected.size() < stop_after) {
        expected_weighed += 1U;
      }
      if (reference_weight(rows, i, j, width, metric) <= bound) {
        expected.emplace_back(i, j);
      }
    }
  }
  std::vector<std::pair<std::size_t, std::size_t>> got;
  const std::uint64_t weighed = low_weight::scan_row_pairs(
      rows.data(), count, width, metric, max_raw, bound, [&](std::size_t i, std::size_t j) {
        got.emplace_back(i, j);
        return stop_after == 0U || got.size() < stop_after;
      });
  if (stop_after != 0U && expected.size() > stop_after) {
    expected.resize(stop_after);
  }
  check(got == expected, "scan_row_pairs equals the brute-force pairs, in order");
  const std::uint64_t all = count < 2U ? 0U : static_cast<std::uint64_t>(count) * (count - 1U) / 2U;
  check(weighed <= all, "pairs weighed stay within C(count, 2)");
  if (bound >= 1) {
    check(weighed == expected_weighed, "a scan weighs every pair up to the one it stops at, and a full scan all");
  }
}

// The stop predicate is polled before the first row and then after at most kPairScanPollPairs + count pairs, whether
// or not a pair qualifies: a scan that never stops is polled at least C(count, 2) / (kPairScanPollPairs + count) times
// and weighs every pair; one told to stop at poll `polls` + 1 weighs at most `polls` intervals' pairs, on every path
// (explicit NEON blocks, portable scan, and the all-pairs loop of a bound above every weight); and every pair it
// reported was weighed.
void stop_polls(std::mt19937_64 &rng, PairWeight metric, std::size_t width, std::size_t count, int bound,
                std::size_t polls) {
  const std::size_t bits = 64U * width;
  const std::vector<std::uint64_t> rows = random_rows(rng, count, width, metric, bits, 0.5);
  const std::uint64_t all = count < 2U ? 0U : static_cast<std::uint64_t>(count) * (count - 1U) / 2U;
  const std::uint64_t interval = low_weight::pair_scan_detail::kPairScanPollPairs + count;
  const auto hit_all = [](std::size_t, std::size_t) { return true; };
  std::size_t never_polled = 0U;
  const std::uint64_t full = low_weight::scan_row_pairs(rows.data(), count, width, metric, static_cast<int>(bits),
                                                        bound, hit_all, [&]() {
                                                          ++never_polled;
                                                          return false;
                                                        });
  check(full == all, "a scan whose stop never says so weighs every pair");
  check(static_cast<std::uint64_t>(never_polled) * interval >= all, "the stop is polled at bounded intervals");
  std::size_t polled = 0U;
  std::size_t hits = 0U;
  const std::uint64_t weighed = low_weight::scan_row_pairs(
      rows.data(), count, width, metric, static_cast<int>(bits), bound,
      [&](std::size_t, std::size_t) {
        ++hits;
        return true;
      },
      [&]() { return ++polled > polls; });
  check(polled <= polls + 1U, "the scan stops at the first poll that says so");
  check(weighed <= static_cast<std::uint64_t>(polls) * interval, "at most one interval of pairs between two polls");
  check(polls * interval >= all || weighed < all, "a stopped scan does not weigh every pair");
  check(hits <= weighed, "every reported pair was weighed");
}

// Rows of a reduced echelon basis: unit vectors on `rank` information columns plus random redundancy, so every
// single row and every pair XOR differ on the information set.
void distinct_offers(std::mt19937_64 &rng, std::size_t rank, std::size_t width) {
  std::vector<std::uint64_t> rows(rank * width, 0U);
  for (std::size_t row = 0U; row < rank; ++row) {
    for (std::size_t word = 0U; word < width; ++word) {
      rows[row * width + word] = rng();
    }
    // Columns 0..rank-1 are the information set: row i holds e_i there.
    for (std::size_t column = 0U; column < rank; ++column) {
      std::uint64_t &value = rows[row * width + column / 64U];
      value = (value & ~(std::uint64_t{1} << (column % 64U))) |
              (static_cast<std::uint64_t>(column == row) << (column % 64U));
    }
  }
  std::set<std::vector<std::uint64_t>> offered;
  for (std::size_t row = 0U; row < rank; ++row) {
    offered.insert(std::vector<std::uint64_t>(rows.begin() + static_cast<std::ptrdiff_t>(row * width),
                                              rows.begin() + static_cast<std::ptrdiff_t>((row + 1U) * width)));
  }
  std::size_t pairs = 0U;
  low_weight::scan_row_pairs(rows.data(), rank, width, PairWeight::Hamming, static_cast<int>(64U * width),
                             static_cast<int>(64U * width), [&](std::size_t i, std::size_t j) {
                               std::vector<std::uint64_t> sum(width);
                               for (std::size_t word = 0U; word < width; ++word) {
                                 sum[word] = rows[i * width + word] ^ rows[j * width + word];
                               }
                               offered.insert(sum);
                               ++pairs;
                               return true;
                             });
  check(pairs == rank * (rank - 1U) / 2U, "a bound above every weight offers every pair");
  check(offered.size() == rank + pairs, "single rows and pair rows of one trial are pairwise distinct");
}

void gate() {
  using low_weight::resolve_pair_scan;
  // Dense tripled k=0 shapes (rank n, 3n columns, heaviest basis row about n/3 to n/2): on.
  check(resolve_pair_scan(-1, 61, 183, true, 31, 2, true).enabled, "gate runs the pass on a dense tripled code");
  check(resolve_pair_scan(-1, 95, 285, true, 47, 4, true).enabled, "gate runs the pass on n=95, k=0");
  // Sparse checks: weight-6 to weight-11 rows of codes with hundreds of qubits keep the plain trial.
  check(!resolve_pair_scan(-1, 132, 432, true, 6, 6, true).enabled, "gate keeps a weight-6 LDPC code plain");
  check(!resolve_pair_scan(-1, 350, 1152, true, 8, 12, true).enabled, "gate keeps a hyperbolic code plain");
  check(!resolve_pair_scan(-1, 309, 969, true, 11, 12, true).enabled, "gate keeps a tiled weight-11 code plain");
  // Small rank, too many pairs, the lane and the requests.
  check(std::string(resolve_pair_scan(-1, 12, 36, true, 6, 1, true).reason) == "rank", "small rank is refused");
  check(std::string(resolve_pair_scan(-1, 600, 1800, true, 300, 20, true).reason) == "rank", "C(r, 2) is bounded");
  check(std::string(resolve_pair_scan(-1, 61, 183, true, 31, 2, false).reason) == "lane", "the lane decides first");
  check(std::string(resolve_pair_scan(0, 61, 183, true, 31, 2, true).reason) == "off", "0 keeps the plain trial");
  check(resolve_pair_scan(1, 132, 432, true, 6, 6, true).enabled, "1 forces the pass where it applies");
  check(!resolve_pair_scan(1, 132, 432, true, 6, 6, false).enabled, "1 does not force it outside its lane");
  // The gain formula: P(2) / P(1) of a hypergeometric draw.
  check(low_weight::pair_scan_gain(34, 183, 61) > 10.0, "a dense support gains more than tenfold");
  check(low_weight::pair_scan_gain(1, 183, 61) == 0.0, "a single-column support gains nothing");
  // A subset meets the support in at least support + rank - columns columns: exactly two leaves only pairs, more
  // leaves neither (the whole space, say), and the gate keeps such a code plain.
  check(low_weight::pair_scan_gain(2, 128, 128) == std::numeric_limits<double>::infinity(), "only pairs reach it");
  check(low_weight::pair_scan_gain(64, 128, 128) == 0.0, "neither single rows nor pairs reach it");
  check(std::string(resolve_pair_scan(-1, 128, 128, false, 64, 2, true).reason) == "gain",
        "a full-rank code with heavy rows keeps the plain trial");
  // Paired-pivot tripled gain: exact hypergeometric ratio over qubits.
  const double g_even = low_weight::pair_scan_gain_tripled(50, 100, 100);
  check(std::abs(g_even - (0.5 + 49.0 * 49.0 / 6.0)) < 1e-9, "tripled paired gain matches exact formula at q=100,r=100,w=50");
  check(low_weight::pair_scan_gain_tripled(55, 100, 100) == 0.0, "tripled paired gain is zero beyond q - r/2 + 2");
  check(low_weight::pair_scan_gain_tripled(52, 100, 100) == std::numeric_limits<double>::infinity(),
        "tripled paired gain is infinite when X=2 is forced");
  check(low_weight::pair_scan_gain_tripled(1, 100, 100) == 0.5, "weight-1 tripled gain is 1/2");
  const double g_odd = low_weight::pair_scan_gain_tripled(5, 10, 11);
  check(std::abs(g_odd - (197.22222222222223 / 42.22222222222222)) < 1e-9,
        "odd-rank tripled paired gain matches exact rational probability ratio");
}

// Columns a word maps to under `shift` (column c to c + shift mod n).
std::vector<std::uint64_t> shifted(const std::uint64_t *row, std::size_t n, std::size_t words, std::size_t shift) {
  std::vector<std::uint64_t> out(words, 0U);
  for (std::size_t c = 0U; c < n; ++c) {
    if (((row[c / 64U] >> (c % 64U)) & 1U) != 0U) {
      const std::size_t d = (c + shift) % n;
      out[d / 64U] |= std::uint64_t{1} << (d % 64U);
    }
  }
  return out;
}

// The reduced rows of `basis` under the column order `order` (pivot rows first, in pivot order).
std::vector<std::uint64_t> reduced(std::vector<std::uint64_t> rows, std::size_t count, std::size_t n,
                                   std::size_t words, const std::vector<int> &order) {
  gf2_rref::eliminate(gf2_rref::SlabRows{rows.data(), words}, count, words, n,
                      gf2_rref::PermutedOrder<std::vector<int>>{order});
  return rows;
}

void invariance(std::mt19937_64 &rng, std::size_t n, std::size_t generators, std::size_t shift) {
  if (n == 0U) {
    return;
  }
  const std::size_t words = (n + 63U) / 64U;
  // The code spanned by every cyclic shift of a few random words: the shift by one is an automorphism.
  std::vector<std::uint64_t> spanning;
  for (std::size_t g = 0U; g < generators; ++g) {
    std::vector<std::uint64_t> word(words, 0U);
    for (std::size_t c = 0U; c < n; ++c) {
      if ((rng() & 3U) == 0U) {
        word[c / 64U] |= std::uint64_t{1} << (c % 64U);
      }
    }
    for (std::size_t s = 0U; s < n; ++s) {
      const std::vector<std::uint64_t> image = shifted(word.data(), n, words, s);
      spanning.insert(spanning.end(), image.begin(), image.end());
    }
  }
  const std::size_t total = spanning.size() / words;
  std::vector<int> natural(n);
  for (std::size_t c = 0U; c < n; ++c) natural[c] = static_cast<int>(c);
  std::vector<std::uint64_t> basis = spanning;
  const std::size_t rank = gf2_rref::eliminate(gf2_rref::SlabRows{basis.data(), words}, total, words, n,
                                               gf2_rref::PermutedOrder<std::vector<int>>{natural});
  basis.resize(rank * words);
  std::vector<int> order(n);
  for (std::size_t c = 0U; c < n; ++c) order[c] = static_cast<int>(c);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int> image_order(n);
  for (std::size_t c = 0U; c < n; ++c) {
    image_order[c] = static_cast<int>((static_cast<std::size_t>(order[c]) + shift) % n);
  }
  const std::vector<std::uint64_t> rows = reduced(basis, rank, n, words, order);
  const std::vector<std::uint64_t> image_rows = reduced(basis, rank, n, words, image_order);
  bool rows_map = true;
  for (std::size_t i = 0U; i < rank; ++i) {
    const std::vector<std::uint64_t> expected = shifted(rows.data() + i * words, n, words, shift);
    rows_map = rows_map && std::equal(expected.begin(), expected.end(),
                                      image_rows.begin() + static_cast<std::ptrdiff_t>(i * words));
  }
  check(rows_map, "the reduced rows under g(pi) are the g-images of those under pi, in order");
  // The pass under a bound near the typical weight, stopped after as many pairs as rows, as in a trial.
  const int bound = static_cast<int>(n) / 3;
  const auto offered = [&](const std::vector<std::uint64_t> &trial) {
    std::vector<std::vector<std::uint64_t>> out;
    low_weight::scan_row_pairs(trial.data(), rank, words, PairWeight::Hamming, static_cast<int>(n), bound,
                               [&](std::size_t i, std::size_t j) {
                                 std::vector<std::uint64_t> sum(words);
                                 for (std::size_t w = 0U; w < words; ++w) {
                                   sum[w] = trial[i * words + w] ^ trial[j * words + w];
                                 }
                                 out.push_back(sum);
                                 return out.size() < rank;
                               });
    return out;
  };
  const std::vector<std::vector<std::uint64_t>> pairs = offered(rows);
  const std::vector<std::vector<std::uint64_t>> image_pairs = offered(image_rows);
  bool pairs_map = pairs.size() == image_pairs.size();
  for (std::size_t k = 0U; pairs_map && k < pairs.size(); ++k) {
    pairs_map = shifted(pairs[k].data(), n, words, shift) == image_pairs[k];
  }
  check(pairs_map, "the pass under g(pi) offers the g-images of the pairs under pi, where it stops included");
  invariance_pairs += pairs.size();
  invariance_stops += pairs.size() == rank ? 1U : 0U;
}

}  // namespace

int main() {
  std::mt19937_64 rng(0x5eedULL);
  const PairWeight metrics[] = {PairWeight::PauliHalves, PairWeight::Hamming, PairWeight::TripledFlat};
  for (const PairWeight metric : metrics) {
    for (std::size_t width = 1U; width <= 9U; ++width) {
      for (const std::size_t count : {0U, 1U, 2U, 3U, 15U, 16U, 17U, 18U, 33U, 40U}) {
        const int max_bound = static_cast<int>(64U * width);
        for (const int bound : {0, 1, max_bound / 8, max_bound / 3, max_bound / 2, max_bound}) {
          for (const std::size_t stop_after : {std::size_t{0}, std::size_t{1}, std::size_t{7}}) {
            differential(rng, metric, width, count, bound, stop_after);
          }
        }
      }
    }
  }
  // Exercise genuine [X|Z|X+Z] TripledFlat rows at 5 and 6 words with max_raw <= 254 (n = 100, 127), including early stop.
  for (std::size_t width : {std::size_t{5}, std::size_t{6}}) {
    const std::size_t qubits = width == 5U ? 100U : 127U;
    const int max_raw = static_cast<int>(2U * qubits);
    for (const std::size_t count : {2U, 16U, 17U, 35U}) {
      std::vector<std::uint64_t> rows(count * width, 0U);
      for (std::size_t r = 0U; r < count; ++r) {
        std::uint64_t *dst = rows.data() + r * width;
        for (std::size_t q = 0U; q < qubits; ++q) {
          const int pauli = static_cast<int>(rng() % 10U);
          const bool x = pauli == 1 || pauli == 3;
          const bool z = pauli == 2 || pauli == 3;
          const bool y = x ^ z;
          if (x) dst[q / 64U] |= std::uint64_t{1} << (q % 64U);
          if (z) dst[(qubits + q) / 64U] |= std::uint64_t{1} << ((qubits + q) % 64U);
          if (y) dst[(2U * qubits + q) / 64U] |= std::uint64_t{1} << ((2U * qubits + q) % 64U);
        }
      }
      for (const int bound : {1, 20, 60, static_cast<int>(qubits)}) {
        for (const std::size_t stop_after : {std::size_t{0}, std::size_t{3}}) {
          std::vector<std::pair<std::size_t, std::size_t>> expected;
          std::uint64_t expected_weighed = 0U;
          bool stopped = false;
          for (std::size_t i = 0U; i + 1U < count && !stopped; ++i) {
            for (std::size_t j = i + 1U; j < count; ++j) {
              expected_weighed += 1U;
              if (reference_weight(rows, i, j, width, PairWeight::TripledFlat) <= bound) {
                expected.emplace_back(i, j);
                if (stop_after > 0U && expected.size() == stop_after) {
                  stopped = true;
                  break;
                }
              }
            }
          }
          std::vector<std::pair<std::size_t, std::size_t>> got;
          const std::uint64_t got_weighed = low_weight::scan_row_pairs(
              rows.data(), count, width, PairWeight::TripledFlat, max_raw, bound,
              [&](std::size_t i, std::size_t j) {
                got.emplace_back(i, j);
                return stop_after == 0U || got.size() < stop_after;
              });
          check(got == expected, "TripledFlat 5..6-word NEON/SIMD scan matches brute force");
          check(got_weighed == expected_weighed, "TripledFlat 5..6-word scan weighed count matches brute force");
        }
      }
    }
  }
  // Exact 255 vs 256 byte-lane wraparound boundary on 4 words (Hamming & PauliHalves) and raw_cap > 65535.
  for (const PairWeight metric : {PairWeight::Hamming, PairWeight::PauliHalves}) {
    constexpr std::size_t kWidth = 4U;
    const std::size_t stride = low_weight::pair_row_stride(metric, kWidth);
    std::vector<std::uint64_t> rows(18U * stride, 0U);
    // Row 1 differs from row 0 in all 256 bits; row 2 differs in 255 bits.
    for (std::size_t w = 0U; w < kWidth; ++w) {
      rows[1U * stride + w] = ~std::uint64_t{0};
      rows[2U * stride + w] = w == 3U ? (~std::uint64_t{0} >> 1U) : ~std::uint64_t{0};
    }
    for (const int bound : {1, 254, 255, 256}) {
      std::vector<std::pair<std::size_t, std::size_t>> expected;
      for (std::size_t i = 0U; i + 1U < 18U; ++i) {
        for (std::size_t j = i + 1U; j < 18U; ++j) {
          if (reference_weight(rows, i, j, kWidth, metric) <= bound) {
            expected.emplace_back(i, j);
          }
        }
      }
      std::vector<std::pair<std::size_t, std::size_t>> got;
      low_weight::scan_row_pairs(rows.data(), 18U, kWidth, metric, 256, bound,
                                 [&](std::size_t i, std::size_t j) {
                                   got.emplace_back(i, j);
                                   return true;
                                 });
      check(got == expected, "exact 255/256 raw-weight boundary matches brute force");
    }
    // raw_cap > 65535 forces portable fallback even on 16-bit NEON path.
    std::vector<std::pair<std::size_t, std::size_t>> got_high_cap;
    low_weight::scan_row_pairs(rows.data(), 18U, kWidth, metric, 70000, 65536,
                               [&](std::size_t i, std::size_t j) {
                                 got_high_cap.emplace_back(i, j);
                                 return true;
                               });
    check(got_high_cap.size() == 18U * 17U / 2U, "raw_cap > 65535 matches all pairs");
  }
  for (const PairWeight metric : metrics) {
    for (std::size_t width = 1U; width <= 9U; ++width) {
      const int max_bound = static_cast<int>(64U * width);
      // A bound of 1 (no pair of these dense rows qualifies), a middling one, and one above every weight; a scan of
      // fewer pairs than one interval and one of many (C(300, 2) = 44850).
      for (const int bound : {1, max_bound / 3, max_bound}) {
        for (const std::size_t count : {std::size_t{40}, std::size_t{300}}) {
          for (const std::size_t polls : {std::size_t{0}, std::size_t{1}, std::size_t{5}}) {
            stop_polls(rng, metric, width, count, bound, polls);
          }
        }
      }
    }
  }
  for (const std::size_t rank : {2U, 16U, 17U, 40U}) {
    for (std::size_t width = (rank + 63U) / 64U; width <= 3U; ++width) {
      distinct_offers(rng, rank, width);
    }
  }
  gate();
  for (const std::size_t n : {24U, 63U, 70U, 130U}) {
    for (const std::size_t shift : {1U, 5U}) {
      invariance(rng, n, 2U, shift);
    }
  }
  check(invariance_pairs > 0U && invariance_stops > 0U, "the invariance cases offer pairs and reach the pass's stop");
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("random-GE pair scan: ok\n");
  return 0;
}
