// The saturation stop: stop a low-weight search once the retained classes look complete.
//
// saturation_decision() is the whole stopping rule; a lane calls it with the counts of the one store its result is
// drawn from, at a point where nothing changes that store. Walks and seed streams that keep their own stores merge
// them into that store at every round first; lanes that merge only at the end refuse the stop.
//
// The rule watches the classes the retention keeps (the lightest low_weight_class_count, or every class up to the rank
// frontier) and stops once (1) the one-more test, summed over them, is below the target and (2) every retained row of
// them was produced at least min_hits times. The one-more test of a class with `distinct` rows after `hits` uniform
// draws is (distinct + 1) (distinct / (distinct + 1))^hits, the likelihood ratio of a class one row larger against the
// rows seen: a heuristic statistic, not the probability that a row is missing, and checked repeatedly it is not a bound
// on stopping early either. Unlike the coupon-collector point estimate (still reported) it does not trust a class of a
// few rows after a few hits. Sampling is uniform within an orbit of the code's automorphism group but not across
// orbits: a trial produces a codeword at most once (a random-GE trial as one of its reduced rows, or under its pair
// pass as the sum of two; pair_scan.hpp), and its column order is drawn uniformly, so a code automorphism maps a trial
// to an equally likely one and orbit-mates are produced with the same probability per trial. So (1) alone can stop
// while a rarely produced orbit is only partly found, and the group preserving the kept rows then shrinks; a whole
// missing orbit cannot shrink it. Orbit-mates are produced equally often, so for a fixed pair of them the chance that
// one reaches min_hits hits while the other is never produced is at most 2^-min_hits (2^-(min_hits - 1) for either of
// the two). That bound holds per pair, not per row or per orbit; for a CC walk a trial is a walk re-initialization.
// Neither condition bounds the chance that the returned group is smaller.
//
// On a Canteaut-Chabaud walk successive information sets share all but one column and re-find the same rows. With
// windowed counting (windowedHits, the default) a row gains at most one hit per walk window, the steps between two
// re-initializations, and both (1) and (2) use those counts: (1) takes `hits` as the class total of the windowed row
// counts. The occurrence histogram, every row the search produced, is not windowed.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "packed_matrix.hpp"
#include "packed_weight.hpp"

namespace low_weight {

// Default saturationMinHits: the hits every retained row of a watched class needs before the search may stop. It
// guards against orbits produced at different rates; 1 leaves the stop to the one-more test alone and is opt-in.
inline constexpr int kSaturationMinRowHits = 6;

// Coupon-collector estimate of the rows a class still misses, m = N - distinct, from `hits` uniform draws that found
// `distinct` rows: N (1 - exp(-hits / N)) = distinct, that is m = (distinct + m) exp(-hits / (distinct + m)).
// Infinite while every hit was new. m is solved for directly, to a precision relative to m itself, so a target far
// below the class size (1e-14 rows missing from a class of a few) is resolved.
static inline double coupon_missing_estimate(double hits, double distinct) {
  if (hits <= distinct) {
    return std::numeric_limits<double>::infinity();
  }
  // g increases in m (g' = 1 - e^-x (1 + x) with x = hits / (distinct + m)); g(m0) <= 0 at m0 = distinct e^-(hits /
  // distinct), since x e^-(hits / x) increases in x, and g tends to hits - distinct > 0.
  const auto g = [&](double m) { return m - (distinct + m) * std::exp(-hits / (distinct + m)); };
  double low = distinct * std::exp(-hits / distinct);
  // Below the smallest normal double no target can tell m from zero, and subnormal spacing would stall the bisection.
  if (!(low >= std::numeric_limits<double>::min())) {
    return 0.0;
  }
  double high = 2.0 * low;
  while (g(high) < 0.0) {
    low = high;
    high *= 2.0;
  }
  while (high - low > 1e-12 * high) {
    const double middle = 0.5 * (low + high);
    if (middle <= low || middle >= high) {
      break;
    }
    (g(middle) < 0.0 ? low : high) = middle;
  }
  return high;
}

// The one-more test of a class with `distinct` rows after `hits` uniform draws, (distinct + 1) (distinct / (distinct +
// 1))^hits: the likelihood ratio of a class one row larger against the rows seen (a union-bound expression under that
// one hypothesis, not a probability). For large classes it is close to the coupon estimate distinct e^-(hits /
// distinct). Infinite while every hit was new.
static inline double one_more_incomplete(double hits, double distinct) {
  if (hits <= distinct) {
    return std::numeric_limits<double>::infinity();
  }
  return std::exp(std::log1p(distinct) + hits * std::log1p(-1.0 / (distinct + 1.0)));
}

// Per-row hit counts beside one class's rows (same row index), saturating at 255, and how many rows are still short
// of min_hits. A supplied (seeded) row is a found word, not a sampled hit, and starts at 0 so it must still gather
// min_hits empirical hits before saturation can fire (preventing a supplied word from a slow/unvisited orbit from
// bypassing saturationMinHits). One byte per retained row; O(1) per produced row.
struct RowHitCounter {
  // The window of a hit from an independent trial (a full elimination between walks): it opens no walk window, so the
  // row's next walk hit counts.
  static constexpr std::uint32_t kNoWindow = std::numeric_limits<std::uint32_t>::max();

  std::vector<std::uint8_t> counts;
  // With windowed counting, the window of each row's last counted hit (same row index).
  std::vector<std::uint32_t> windows;
  std::uint64_t below = 0U;
  // With windowed counting, the class's windowed hits: the one-more test's hit count. Not saturated at 255.
  std::uint64_t windowed_total = 0U;

  void clear() {
    counts.clear();
    windows.clear();
    below = 0U;
    windowed_total = 0U;
  }

  // A new row, appended at index counts.size(), produced `hits` times so far (0 for a seeded row).
  void add_row(int min_hits, std::uint32_t hits) {
    const std::uint8_t start = static_cast<std::uint8_t>(std::min<std::uint32_t>(hits, 255U));
    counts.push_back(start);
    if (static_cast<int>(start) < min_hits) {
      below += 1U;
    }
  }

  // add_row() for windowed counting, the row's first hit falling in `window` (0 hits for a seeded row).
  void add_row_in_window(int min_hits, std::uint32_t hits, std::uint32_t window) {
    add_row(min_hits, hits);
    windows.push_back(window);
    windowed_total += hits;
  }

  // A repeat of the row at `index` under windowed counting: it counts only in a window the row has no hit in yet,
  // so correlated samples within one window add one hit. kNoWindow (an independent trial) always counts. Returns
  // whether it counted.
  bool add_hit_in_window(int min_hits, std::size_t index, std::uint32_t window) {
    if (window != kNoWindow && windows[index] == window) {
      return false;
    }
    windows[index] = window;
    add_hits(min_hits, index, 1U);
    windowed_total += 1U;
    return true;
  }

  // A windowed hit of the row at `index` that the caller already found to be its first in the window.
  void add_window_hit(int min_hits, std::size_t index) {
    add_hits(min_hits, index, 1U);
    windowed_total += 1U;
  }

  // The retained row at `index` was produced `hits` more times.
  void add_hits(int min_hits, std::size_t index, std::uint32_t hits) {
    std::uint8_t &count = counts[index];
    const bool was_below = static_cast<int>(count) < min_hits;
    count = static_cast<std::uint8_t>(std::min<std::uint32_t>(255U, count + hits));
    if (was_below && static_cast<int>(count) >= min_hits) {
      below -= 1U;
    }
  }

  // Whether another hit of the row at `index` can still change the rule's view of it.
  bool short_of(int min_hits, std::size_t index) const { return static_cast<int>(counts[index]) < min_hits; }
};

// The rows each CC walk has hit in its current window, for a lane that interleaves several walks over one store
// (random-GE's batch lane). RowHitCounter keeps one window per row, so a row that walks A and B find alternately within
// their windows would count at every switch; here a row counts once per window of each walk however the walks
// alternate. A flat open-addressed table with generation stamps clears in O(1) when a walk opens its next window,
// avoiding per-node heap churn on long CC searches.
class WalkWindowHits {
 public:
  struct FlatWindowSet {
    std::uint32_t current_window = RowHitCounter::kNoWindow;
    std::uint32_t stamp = 0U;
    std::size_t count = 0U;
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> stamps;

    static std::uint64_t mix(std::uint64_t x) noexcept {
      x ^= x >> 33U;
      x *= 0xff51afd7ed558ccdULL;
      x ^= x >> 33U;
      x *= 0xc4ceb9fe1a85ec53ULL;
      return x ^ (x >> 33U);
    }

    void advance_stamp() noexcept {
      count = 0U;
      if (stamp == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(stamps.begin(), stamps.end(), 0U);
        stamp = 1U;
      } else {
        stamp += 1U;
      }
    }

    void reset_window() noexcept {
      current_window = RowHitCounter::kNoWindow;
      if (count > 0U) {
        advance_stamp();
      }
    }

    void rehash(std::size_t new_cap) {
      std::vector<std::uint64_t> new_keys(new_cap, 0ULL);
      std::vector<std::uint32_t> new_stamps(new_cap, 0U);
      const std::size_t mask = new_cap - 1U;
      for (std::size_t i = 0U; i < keys.size(); ++i) {
        if (stamps[i] != stamp) {
          continue;
        }
        std::size_t pos = static_cast<std::size_t>(mix(keys[i])) & mask;
        while (new_stamps[pos] == 1U) {
          pos = (pos + 1U) & mask;
        }
        new_keys[pos] = keys[i];
        new_stamps[pos] = 1U;
      }
      keys.swap(new_keys);
      stamps.swap(new_stamps);
      stamp = 1U;
    }

    bool insert(std::uint32_t window, std::uint64_t key) {
      if (current_window != window) {
        current_window = window;
        advance_stamp();
      }
      if (keys.empty()) {
        keys.assign(64U, 0ULL);
        stamps.assign(64U, 0U);
        if (stamp == 0U) {
          stamp = 1U;
        }
      } else if ((count + 1U) * 10U > keys.size() * 7U) {
        rehash(keys.size() * 2U);
      }
      const std::size_t mask = keys.size() - 1U;
      std::size_t pos = static_cast<std::size_t>(mix(key)) & mask;
      while (stamps[pos] == stamp) {
        if (keys[pos] == key) {
          return false;
        }
        pos = (pos + 1U) & mask;
      }
      keys[pos] = key;
      stamps[pos] = stamp;
      count += 1U;
      return true;
    }
  };

  void resize(std::size_t walks) {
    tables_.clear();
    tables_.resize(walks);
  }

  // Whether this is the first hit of the row `key` (weight << 32 | row index) in window `window` of walk `walk`.
  bool first(std::size_t walk, std::uint32_t window, std::uint64_t key) {
    return tables_[walk].insert(window, key);
  }

  static std::uint64_t key(std::size_t weight, std::size_t index) {
    return (static_cast<std::uint64_t>(weight) << 32U) | static_cast<std::uint64_t>(index);
  }

 private:
  std::vector<FlatWindowSet> tables_;
};

// Whether a search trial can be shown to produce a seeded row, a codeword of the code the r independent rows of `basis`
// span. A trial's single rows are the codewords whose support meets its information set in one column (the rows of
// random-GE's RREF and Stern's single-row baseline), and some information set does that exactly when the basis
// restricted to the columns outside the support keeps rank r - 1; a codeword whose support contains another one's is
// never such a row. On tripled (`tb == 3`) layouts where trials pivot whole qubits in pairs, the qubit-grouped
// reachability test additionally verifies that a qubit ordering exists taking at most one pivot bit where `row` is 1.
// Stern's p1 + p2 combinations and random-GE's pair pass (pair_scan.hpp) can produce more, but a row only they produce
// is not admitted. When `required` is false every row passes. The test costs r^2 words per row; when the worst-case
// total r^2 * words * seeds exceeds kWorkBound, no row is tested and none passes.
class SeedProducibility {
 public:
  SeedProducibility(const Matrix &basis, std::size_t seeds, bool required, int tb = 1)
      : basis_(basis), work_(required ? basis.words : 0U, 0ULL), required_(required) {
    if (!required_) {
      return;
    }
    const std::uint64_t r = basis.rows;
    within_bound_ = r > 0U && r * r <= kWorkBound / std::max<std::uint64_t>(1U, basis.words * seeds);
    if (within_bound_ && tb == 3 && basis.cols > 0U && (basis.cols % 3U) == 0U && rows_are_tripled(basis)) {
      tripled_ = true;
      css_basis_ = detect_css_basis();
    }
  }

  bool operator()(const std::uint64_t *row) {
    if (!required_) {
      return true;
    }
    if (!within_bound_) {
      return false;
    }
    rank_.reset(basis_.words, static_cast<int>(basis_.rows));
    for (std::size_t i = 0U; i < basis_.rows; ++i) {
      const std::uint64_t *basis_row = basis_.row(i);
      for (std::size_t word = 0U; word < basis_.words; ++word) {
        work_[word] = basis_row[word] & ~row[word];
      }
      rank_.insert(work_.data());
    }
    if (static_cast<std::size_t>(rank_.rank()) + 1U != basis_.rows) {
      return false;
    }
    if (!tripled_) {
      return true;
    }
    // On a CSS basis (every basis row pure-X or pure-Z), any pure-X or pure-Z codeword
    // whose zero-columns already keep rank r - 1 is guaranteed paired-qubit producible:
    // visiting S^c, then one support qubit with its zero axis first, spans the active side
    // completely and leaves all remaining support qubits zero-cost on the opposite axis.
    if (css_basis_ && row_is_pure_x_or_z(row, basis_.cols / 3U)) {
      return true;
    }
    return paired_tripled_producible(row);
  }

 private:
  struct SupportQubit {
    std::size_t qubit;
    std::uint8_t zero_axis;  // 0=X, 1=Z, 2=Y (the unique axis where `row` has bit 0)
  };

  struct PairedState {
    std::size_t r_words = 0U;
    std::uint64_t work_steps = 0U;
    IncrementalPackedRank base;
    IncrementalPackedRank cur;
    std::vector<std::uint64_t> col_x;
    std::vector<std::uint64_t> col_z;
    std::vector<std::uint64_t> tmp_col;
    std::vector<std::uint64_t> tmp_b0;
    std::vector<std::uint64_t> tmp_a1;
    std::vector<std::uint64_t> tmp_a2;
    std::vector<SupportQubit> support;
    std::vector<std::uint8_t> used_base;
    std::vector<std::uint8_t> used;
  };

  static bool bit_range_nonzero(const std::uint64_t *row, std::size_t begin, std::size_t end) noexcept {
    if (begin >= end) {
      return false;
    }
    const std::size_t first_word = begin >> 6U;
    const std::size_t last_word = (end - 1U) >> 6U;
    const std::uint64_t first_mask = ~std::uint64_t{0} << (begin & 63U);
    const std::size_t end_bit = end & 63U;
    const std::uint64_t last_mask = end_bit == 0U ? ~std::uint64_t{0} : ((std::uint64_t{1} << end_bit) - 1ULL);
    if (first_word == last_word) {
      return (row[first_word] & first_mask & last_mask) != 0ULL;
    }
    if ((row[first_word] & first_mask) != 0ULL) {
      return true;
    }
    for (std::size_t w = first_word + 1U; w < last_word; ++w) {
      if (row[w] != 0ULL) {
        return true;
      }
    }
    return (row[last_word] & last_mask) != 0ULL;
  }

  static bool row_is_pure_x_or_z(const std::uint64_t *row, std::size_t q) noexcept {
    const bool has_x = bit_range_nonzero(row, 0U, q);
    const bool has_z = bit_range_nonzero(row, q, 2U * q);
    return !(has_x && has_z);
  }

  bool detect_css_basis() const noexcept {
    const std::size_t q = basis_.cols / 3U;
    for (std::size_t i = 0U; i < basis_.rows; ++i) {
      if (!row_is_pure_x_or_z(basis_.row(i), q)) {
        return false;
      }
    }
    return true;
  }

  PairedState &ensure_paired_state() {
    if (!paired_) {
      paired_ = std::make_unique<PairedState>();
      const std::size_t q = basis_.cols / 3U;
      paired_->r_words = (basis_.rows + 63U) / 64U;
      // Pre-transpose basis columns (X and Z halves per qubit; Y = X ^ Z) into r-bit packed vectors.
      paired_->col_x.assign(q * paired_->r_words, 0ULL);
      paired_->col_z.assign(q * paired_->r_words, 0ULL);
      for (std::size_t row = 0U; row < basis_.rows; ++row) {
        const std::uint64_t *b = basis_.row(row);
        const std::size_t rw = row >> 6U;
        const std::uint64_t rbit = 1ULL << (row & 63U);
        for (std::size_t qubit = 0U; qubit < q; ++qubit) {
          if (get_bit(b, qubit)) {
            paired_->col_x[qubit * paired_->r_words + rw] |= rbit;
          }
          if (get_bit(b, q + qubit)) {
            paired_->col_z[qubit * paired_->r_words + rw] |= rbit;
          }
        }
      }
      paired_->tmp_col.assign(paired_->r_words, 0ULL);
      paired_->tmp_b0.assign(paired_->r_words, 0ULL);
      paired_->tmp_a1.assign(paired_->r_words, 0ULL);
      paired_->tmp_a2.assign(paired_->r_words, 0ULL);
    }
    return *paired_;
  }

  bool paired_tripled_producible(const std::uint64_t *row) {
    PairedState &p = ensure_paired_state();
    const std::size_t q = basis_.cols / 3U;
    const std::size_t r = basis_.rows;
    const std::size_t r_words = p.r_words;
    p.base.reset(r_words, static_cast<int>(r));
    p.support.clear();
    for (std::size_t qubit = 0U; qubit < q; ++qubit) {
      const bool bx = get_bit(row, qubit);
      const bool bz = get_bit(row, q + qubit);
      if (!bx && !bz) {
        p.work_steps += static_cast<std::uint64_t>(p.base.rank() + 1) * r_words;
        p.base.insert(p.col_x.data() + qubit * r_words);
        p.work_steps += static_cast<std::uint64_t>(p.base.rank() + 1) * r_words;
        p.base.insert(p.col_z.data() + qubit * r_words);
        if (p.work_steps > kPairedGlobalWorkBudget) {
          within_bound_ = false;
          return false;
        }
      } else {
        // X=(1,0) -> Z is zero (1); Z=(0,1) -> X is zero (0); Y=(1,1) -> Y is zero (2).
        const std::uint8_t zero_axis = (bx && bz) ? 2U : (bx ? 1U : 0U);
        p.support.push_back({qubit, zero_axis});
      }
    }
    // If S^c alone already spans r - 1 or r - 2, putting S^c first leaves at most 2 rows,
    // which a single qubit j* in S (plus optionally one final b0 pivot) always resolves
    // under random intra-qubit axis ordering.
    if (static_cast<std::size_t>(p.base.rank()) + 2U >= r) {
      return true;
    }
    const auto fill_axes = [&](const SupportQubit &sq, std::vector<std::uint64_t> &b0,
                               std::vector<std::uint64_t> &a1, std::vector<std::uint64_t> &a2) {
      const std::uint64_t *cx = p.col_x.data() + sq.qubit * r_words;
      const std::uint64_t *cz = p.col_z.data() + sq.qubit * r_words;
      if (sq.zero_axis == 0U) {
        for (std::size_t w = 0U; w < r_words; ++w) {
          b0[w] = cx[w];
          a1[w] = cz[w];
          a2[w] = cx[w] ^ cz[w];
        }
      } else if (sq.zero_axis == 1U) {
        for (std::size_t w = 0U; w < r_words; ++w) {
          b0[w] = cz[w];
          a1[w] = cx[w];
          a2[w] = cx[w] ^ cz[w];
        }
      } else {
        for (std::size_t w = 0U; w < r_words; ++w) {
          b0[w] = cx[w] ^ cz[w];
          a1[w] = cx[w];
          a2[w] = cz[w];
        }
      }
    };
    const auto close_zero_cost = [&](IncrementalPackedRank &span, std::vector<std::uint8_t> &used) -> bool {
      bool progress = true;
      while (progress && static_cast<std::size_t>(span.rank()) < r) {
        progress = false;
        for (std::size_t idx = 0U; idx < p.support.size(); ++idx) {
          if (used[idx] != 0U) {
            continue;
          }
          // Charge realistic rank * r_words cost for the two contains() checks against the global budget.
          p.work_steps += 2U * static_cast<std::uint64_t>(span.rank() + 1) * r_words;
          if (p.work_steps > kPairedGlobalWorkBudget) {
            within_bound_ = false;
            return false;
          }
          fill_axes(p.support[idx], p.tmp_b0, p.tmp_a1, p.tmp_a2);
          // Qubit `idx` can be visited without adding a `v=1` pivot iff `a1` lies in span(cur, b0),
          // i.e., a1 in span or a2 (= a1 ^ b0) in span.
          if (span.contains(p.tmp_a1.data(), p.tmp_col) || span.contains(p.tmp_a2.data(), p.tmp_col)) {
            used[idx] = 1U;
            if (span.insert(p.tmp_b0.data())) {
              progress = true;
            }
          }
        }
      }
      return true;
    };
    // Close base once before looping over `star` candidates: 0-cost eligibility is monotone in the spanned subspace.
    p.used_base.assign(p.support.size(), 0U);
    if (!close_zero_cost(p.base, p.used_base)) {
      return false;
    }
    if (static_cast<std::size_t>(p.base.rank()) + 2U >= r) {
      return true;
    }
    for (std::size_t star = 0U; star < p.support.size(); ++star) {
      if (p.used_base[star] != 0U) {
        continue;
      }
      p.cur.copy_from(p.base);
      p.work_steps += static_cast<std::uint64_t>(p.cur.rank() + 1) * r_words;
      if (p.work_steps > kPairedGlobalWorkBudget) {
        within_bound_ = false;
        return false;
      }
      fill_axes(p.support[star], p.tmp_b0, p.tmp_a1, p.tmp_a2);
      p.cur.insert(p.tmp_b0.data());
      p.cur.insert(p.tmp_a1.data());
      p.used.assign(p.used_base.begin(), p.used_base.end());
      p.used[star] = 1U;
      if (!close_zero_cost(p.cur, p.used)) {
        return false;
      }
      if (static_cast<std::size_t>(p.cur.rank()) == r) {
        return true;
      }
    }
    return false;
  }

  static constexpr std::uint64_t kWorkBound = std::uint64_t{1} << 32U;
  static constexpr std::uint64_t kPairedGlobalWorkBudget = std::uint64_t{1} << 27U;
  const Matrix &basis_;
  std::vector<std::uint64_t> work_;
  IncrementalPackedRank rank_;
  std::unique_ptr<PairedState> paired_;
  bool required_ = false;
  bool tripled_ = false;
  bool css_basis_ = false;
  bool within_bound_ = false;
};

// One watched class at a check: rows produced at its weight (repeats included), its distinct retained rows, how many
// of those were produced fewer than min_hits times, and whether a row cap dropped rows of it the search found
// (`truncated`): its retained rows then no longer show what was found, so it can never look saturated.
struct ClassCounts {
  std::uint64_t hits = 0U;
  std::uint64_t distinct = 0U;
  std::uint64_t below = 0U;
  bool truncated = false;
};

// The decision of one check: the summed one-more tests the stop compares with its target (infinite far from
// saturation), the watched classes found, whether every watched class was (`covered`), the watched rows still short of
// min_hits, and whether to stop. A `guard_limited` decision watched the classes a memory guard left whole because the
// kept classes do not span the code: its stop is the guard's ("memory-guard"), never a saturation stop. The coupon
// estimates are computed from `inputs` for the report only (coupon_report()).
struct MissingEstimate {
  double incomplete = 0.0;
  int classes = 0;
  std::uint64_t below = 0U;
  bool covered = false;
  bool guard_limited = false;
  bool stop = false;
  // The watched classes' counts the decision used, lightest first: Σ one_more_incomplete(hits, distinct) over them
  // reproduces `incomplete` while it is finite.
  std::vector<std::pair<int, ClassCounts>> inputs;
};

// `inputs` as a JSON object keyed by weight, the `saturation_classes` payload field.
static inline std::string saturation_classes_json(const std::vector<std::pair<int, ClassCounts>> &inputs) {
  std::string out = "{";
  for (std::size_t i = 0U; i < inputs.size(); ++i) {
    const ClassCounts &c = inputs[i].second;
    out += (i == 0U ? "\"" : ",\"") + std::to_string(inputs[i].first) + "\":{\"hits\":" + std::to_string(c.hits) +
           ",\"distinct\":" + std::to_string(c.distinct) + ",\"below_min_hits\":" + std::to_string(c.below) +
           ",\"truncated\":" + (c.truncated ? "true" : "false") + "}";
  }
  return out + "}";
}

// The reported coupon estimates over a check's `inputs`: the summed coupon class sizes and rows still missing; -1 (not
// reported) without inputs, or when a class was truncated or saw only new rows. Computed once for the payload rather
// than at every check: the bisection costs about 40 one-more tests.
struct CouponReport {
  double coupon = -1.0;
  double missing = -1.0;
};

static inline CouponReport coupon_report(const std::vector<std::pair<int, ClassCounts>> &inputs) {
  CouponReport report;
  double coupon = 0.0;
  double missing = 0.0;
  for (const auto &input : inputs) {
    const ClassCounts &c = input.second;
    const double class_missing =
        c.truncated ? std::numeric_limits<double>::infinity()
                    : coupon_missing_estimate(static_cast<double>(c.hits), static_cast<double>(c.distinct));
    if (!std::isfinite(class_missing)) {
      return report;
    }
    coupon += static_cast<double>(c.distinct) + class_missing;
    missing += class_missing;
  }
  if (!inputs.empty()) {
    report.coupon = coupon;
    report.missing = missing;
  }
  return report;
}

// The stop reason of a stopping decision.
static inline const char *saturation_stop_reason(const MissingEstimate &estimate) {
  return estimate.guard_limited ? "memory-guard" : "saturated";
}

// What the rule sees at one check.
struct SaturationCheck {
  // Weights 1..max_weight can hold rows.
  std::size_t max_weight = 0U;
  // low_weight_class_count: a positive count watches the lightest that many non-empty classes; zero watches the
  // rank-frontier retention, every non-empty class up to window_weight.
  int class_count = 0;
  // The rank frontier: the heaviest weight of the lightest classes that span the code; zero while they do not.
  int window_weight = 0;
  // Without a frontier, the heaviest weight a memory guard leaves whole (guard_window_weight()); zero without a guard.
  int guard_weight = 0;
  // Trials or evaluations completed so far.
  std::uint64_t evaluations = 0U;
  // saturationTarget: the summed one-more test must fall below this.
  double target = 0.0;
};

// One class's one-more test in `total`; false when the class was truncated (the total is then infinite) or its test
// exceeds twice the target. Finite terms far from saturation are still summed, so the reported value is the test itself
// rather than a sentinel; only the stop needs it below the target.
static inline bool add_class_missing_estimate(MissingEstimate &total, const ClassCounts &c, double target) {
  if (!std::isfinite(total.incomplete) || c.truncated) {
    total.incomplete = std::numeric_limits<double>::infinity();
    return false;
  }
  const double incomplete = one_more_incomplete(static_cast<double>(c.hits), static_cast<double>(c.distinct));
  total.incomplete += incomplete;
  return std::isfinite(incomplete) && incomplete <= 2.0 * target;
}

// The saturation stopping rule. `counts(w)` gives weight w's ClassCounts in the rows the search would return. The
// search stops once every watched class was found, their summed one-more test is below check.target, and none of
// their rows is short of min_hits. At class count zero the watched
// classes are those up to the rank frontier. Without one nothing is watched, so the search waits for the retained
// classes to span, unless a memory guard keeps them from ever spanning: the classes it leaves whole are then watched
// and a stop is the guard's (`guard_limited`).
template <typename Counts>
static inline MissingEstimate saturation_decision(const SaturationCheck &check, Counts &&counts) {
  MissingEstimate total;
  std::size_t last = check.max_weight;
  if (check.class_count <= 0) {
    const int window = check.window_weight > 0 ? check.window_weight : check.guard_weight;
    if (window <= 0) {
      total.incomplete = std::numeric_limits<double>::infinity();
      return total;
    }
    total.guard_limited = check.window_weight <= 0;
    last = std::min(check.max_weight, static_cast<std::size_t>(window));
  } else if (check.guard_weight > 0 && static_cast<std::size_t>(check.guard_weight) < last) {
    last = static_cast<std::size_t>(check.guard_weight);
  }
  for (std::size_t w = 1U; w <= last && (check.class_count <= 0 || total.classes < check.class_count); ++w) {
    const ClassCounts c = counts(w);
    if (c.distinct == 0U) {
      continue;
    }
    total.classes += 1;
    total.below += c.below;
    total.inputs.emplace_back(static_cast<int>(w), c);
    add_class_missing_estimate(total, c, check.target);
  }
  const bool window_complete =
      check.window_weight <= 0 || last >= static_cast<std::size_t>(check.window_weight);
  total.covered = check.class_count > 0 ? total.classes == check.class_count : (window_complete && total.classes > 0);
  total.stop = total.covered && std::isfinite(total.incomplete) && total.incomplete < check.target && total.below == 0U;
  return total;
}

// The heaviest weight a memory guard leaves whole: the one below the lightest weight it refused, whose lighter classes
// are all that can still be kept; zero without a refusal.
static inline int guard_window_weight(int guard_reject_weight) {
  return guard_reject_weight > 1 ? guard_reject_weight - 1 : 0;
}

// The heaviest weight W whose non-empty classes 1..W have a summed one-more test below `target`; zero
// when the lightest class is not that saturated. Only those classes can make up a saturated rank-frontier window, so a
// lane without a live frontier looks for one there.
template <typename Counts>
static inline int saturated_prefix_weight(std::size_t max_weight, double target, Counts &&counts) {
  MissingEstimate total;
  int prefix = 0;
  for (std::size_t w = 1U; w <= max_weight; ++w) {
    const ClassCounts c = counts(w);
    if (c.distinct == 0U) {
      continue;
    }
    if (!add_class_missing_estimate(total, c, target) || !(total.incomplete < target)) {
      break;
    }
    prefix = static_cast<int>(w);
  }
  return prefix;
}

}  // namespace low_weight
