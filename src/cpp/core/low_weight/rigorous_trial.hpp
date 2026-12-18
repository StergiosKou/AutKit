// The subset trial behind the rigorous sampler bound (sampler_bound.hpp), and the tracker that turns completed
// trials into a miss-probability bound.
//
// The greedy samplers eliminate on a random column order, so their information set is the greedy basis of the column
// matroid and the chance that it meets a given codeword's support in few columns depends on the code. This trial
// does not use the matroid for its sample. It draws disjoint coordinate sets (Q1, Q2, L) uniformly, eliminates on
// the columns of Q = Q1 + Q2 only, and then enumerates enough to produce EVERY codeword c with |S(c) & Q1| <= p1,
// |S(c) & Q2| <= p2 and S(c) & L empty:
//
//   * the elimination leaves r pivot rows (identity on r pivot columns P inside Q) and k - r rows spanning V, the
//     subcode that vanishes on Q;
//   * c - sum_{j in P, c_j = 1} row_j vanishes on P, hence on Q (rows restricted to Q are fixed by their P part), so
//     it lies in V; the pivots with c_j = 1 sit on the coordinates of S(c) & Q;
//   * so c = x1 + x2 + v, x1 a sum of pivot rows on at most p1 coordinates of Q1, x2 on at most p2 coordinates of
//     Q2, v in V. GE (no Q2, no L) lists every x1 + v; Stern lists x1 + v on the left, x2 on the right and keeps the
//     pairs that agree on L's columns.
//
// The enumeration covers V completely (2^(k - r) words), so detection is exactly the event above for every code and
// a trial's detection probability is the hypergeometric q_w. An optional deficiency cap skips the V enumeration of a
// trial with k - r above it; such a trial detects nothing and the tracker charges an upper confidence bound on the
// capped rate. Produced rows outside the event are offered too (they are codewords), but only rows inside it are
// counted as detections.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "packed_matrix.hpp"
#include "../algebra/deadline_clock.hpp"
#include "../algebra/packed_popcount.hpp"
#include "packed_weight.hpp"
#include "rng.hpp"
#include "sampler_bound.hpp"

namespace low_weight {

enum class RigorousSampler : int { Off = 0, Ge = 1, Stern = 2 };

// The resolved shape of every trial of one search.
struct RigorousPlan {
  RigorousSampler sampler = RigorousSampler::Off;
  std::size_t cols = 0U;
  std::size_t words = 0U;
  int rank = 0;
  // Coordinates: qubits of tripled [X|Z|X+Z] rows (column c belongs to qubit c mod n), columns otherwise.
  int n = 0;
  bool tripled = false;
  sampler_bound::TrialShape shape;
  // Zero enumerates V whatever its dimension.
  int deficiency_cap = 0;
  // Rows of weight at most this are weighed exactly, counted and offered; the classes up to the input basis's own
  // rank frontier, which bounds the code's frontier from above.
  int tally_weight = 0;
};

// Pivot coordinates per coordinate block: at most two of a qubit's three tripled columns are independent.
inline int rigorous_pivots_per_coordinate(bool tripled) { return tripled ? 2 : 1; }

// Resolves the shape. `subset` is |Q| (zero: ceil(rank / pivots per coordinate), the smallest Q that can hold an
// information set); `window` is |L| for Stern (negative: about log2 of the left list over the key bits per
// coordinate). p2 and L are zero for GE.
inline RigorousPlan resolve_rigorous_plan(RigorousSampler sampler, std::size_t cols, int rank, int tb, bool tripled,
                                          int subset, int window, int p1, int p2, int deficiency_cap,
                                          int tally_weight) {
  RigorousPlan plan;
  plan.sampler = sampler;
  plan.cols = cols;
  plan.words = native_common::packed_word_count(cols);
  plan.rank = rank;
  if (tb == 3 && !tripled) {
    throw std::invalid_argument("the rigorous sampler needs tripled [X|Z|X+Z] rows at tb=3");
  }
  if (tb != 1 && tb != 3) {
    throw std::invalid_argument("the rigorous sampler supports tb=1 and tripled tb=3 rows");
  }
  plan.tripled = tripled;
  plan.n = static_cast<int>(tripled ? cols / 3U : cols);
  const int ppb = rigorous_pivots_per_coordinate(tripled);
  int s = subset > 0 ? subset : (rank + ppb - 1) / ppb;
  s = std::max(1, std::min(s, plan.n));
  plan.shape.n = plan.n;
  if (sampler == RigorousSampler::Stern) {
    plan.shape.s1 = s / 2;
    plan.shape.s2 = s - s / 2;
    // A threshold above its set's size changes no event; clamp it so no arithmetic sees it.
    plan.shape.p1 = std::max(0, std::min(p1, plan.shape.s1));
    plan.shape.p2 = std::max(0, std::min(p2, plan.shape.s2));
    int l = window;
    if (l < 0) {
      // Left list: sum_{j <= p1} C(s1, j) (2^ppb - 1)^j entries; the key holds ppb bits per window coordinate.
      long double left = 0.0L;
      for (int j = 0; j <= plan.shape.p1; ++j) {
        left += std::exp(sampler_bound::log_binomial(plan.shape.s1, j)) *
                std::pow(static_cast<long double>((1 << ppb) - 1), j);
      }
      l = std::max(1, static_cast<int>(std::lround(std::log2(static_cast<double>(left)) / ppb)));
    }
    const int key_limit = 64 / ppb;
    plan.shape.l = std::max(0, std::min({l, plan.n - s, key_limit}));
  } else {
    plan.shape.s1 = s;
    plan.shape.s2 = 0;
    plan.shape.p1 = std::max(0, std::min(p1, s));
    plan.shape.p2 = 0;
    plan.shape.l = 0;
  }
  plan.deficiency_cap = std::max(0, deficiency_cap);
  plan.tally_weight = std::max(1, std::min(tally_weight, plan.n));
  return plan;
}

// Per-worker buffers, reused by every trial.
struct RigorousScratch {
  Matrix m;
  std::vector<int> order;            // coordinate permutation
  std::vector<std::uint8_t> part;    // per coordinate: 0 none, 1 Q1, 2 Q2, 3 L
  std::vector<std::uint64_t> mask1, mask2, maskl;  // column masks of Q1, Q2, L
  std::vector<int> pivot_col;
  std::vector<int> key_cols;
  std::vector<std::uint64_t> atoms1, atoms2;       // pivot-row sums per coordinate subset
  std::vector<int> atom1_coord, atom2_coord;
  std::vector<std::uint64_t> list1, list2;         // enumerated combinations (rows)
  std::vector<std::uint64_t> key1, key2;
  std::vector<std::uint64_t> left;                 // Stern: list1 + v rows of one V chunk
  std::vector<std::uint64_t> left_key;
  std::vector<std::uint32_t> left_order;
  std::vector<std::uint64_t> v_cur, row;
  std::vector<int> perm;                           // column order handed to a CC walk
};

// What one trial did.
struct RigorousTrialResult {
  int deficiency = 0;
  bool capped = false;
  // detections[w] for 1 <= w <= tally_weight: produced rows of weight w inside the trial's event.
  std::vector<std::uint64_t> detections;
  std::uint64_t produced = 0U;
};

namespace rigorous_detail {

inline std::uint64_t key_of(const std::uint64_t *row, const std::vector<int> &key_cols) {
  std::uint64_t key = 0U;
  for (std::size_t i = 0U; i < key_cols.size(); ++i) {
    key |= static_cast<std::uint64_t>(get_bit(row, static_cast<std::size_t>(key_cols[i]))) << i;
  }
  return key;
}

inline int masked_count(const std::uint64_t *row, const std::vector<std::uint64_t> &mask, bool tripled) {
  const int bits = packed_popcount::and_popcount_words(row, mask.data(), mask.size());
  return tripled ? bits / 2 : bits;
}

// Appends every XOR of at most `p` atoms taken from distinct coordinates (the empty sum included) to `out`;
// false when `expired()` stopped it.
template <class Expired>
inline bool enumerate_combinations(const std::vector<std::uint64_t> &atoms, const std::vector<int> &atom_coord,
                                   std::size_t words, int p, std::vector<std::uint64_t> &out,
                                   std::vector<std::uint64_t> &scratch, Expired &&expired) {
  out.assign(words, 0ULL);  // the empty sum
  const std::size_t count = atom_coord.size();
  if (p <= 0 || count == 0U) {
    return true;
  }
  bool stopped = false;
  std::uint64_t polls = 0U;
  // Depth-first over atoms in coordinate order; `scratch` holds the running sums of each depth.
  scratch.assign(static_cast<std::size_t>(p + 1) * words, 0ULL);
  // Iterative recursion: at depth d choose an atom index > the previous one with a larger coordinate.
  const auto recurse = [&](auto &&self, std::size_t start, int depth, int previous_coord) -> void {
    for (std::size_t i = start; i < count && !stopped; ++i) {
      if (atom_coord[i] == previous_coord) {
        continue;
      }
      if ((++polls & 4095U) == 0U && expired()) {
        stopped = true;
        return;
      }
      const std::uint64_t *base = scratch.data() + static_cast<std::size_t>(depth) * words;
      std::uint64_t *next = scratch.data() + static_cast<std::size_t>(depth + 1) * words;
      const std::uint64_t *atom = atoms.data() + i * words;
      for (std::size_t w = 0U; w < words; ++w) {
        next[w] = base[w] ^ atom[w];
      }
      out.insert(out.end(), next, next + words);
      if (depth + 1 < p) {
        // Atoms of one coordinate are adjacent, so skip to the first atom of a later coordinate.
        std::size_t j = i + 1U;
        while (j < count && atom_coord[j] == atom_coord[i]) {
          ++j;
        }
        self(self, j, depth + 1, atom_coord[i]);
      }
    }
  };
  recurse(recurse, 0U, 0, -1);
  return !stopped;
}

// The number of combinations enumerate_combinations lists for `coords` coordinates with at most `atoms_per` atoms
// each and at most `p` of them, saturating at UINT64_MAX: sum_{j <= p} C(coords, j) atoms_per^j.
inline std::uint64_t combination_count_bound(int coords, int atoms_per, int p) {
  const long double cap = static_cast<long double>(std::numeric_limits<std::uint64_t>::max());
  long double total = 0.0L;
  for (int j = 0; j <= std::min(p, coords); ++j) {
    total += std::exp(sampler_bound::log_binomial(coords, j)) * std::pow(static_cast<long double>(atoms_per), j);
    if (total >= cap) {
      return std::numeric_limits<std::uint64_t>::max();
    }
  }
  return static_cast<std::uint64_t>(total);
}

}  // namespace rigorous_detail

// One trial. `offer(row, weight)` receives every produced row of weight <= weight_cap (exact weight), and only those
// rows are counted, so the counts are exact for every weight <= weight_cap: callers pass an upper bound on the
// code's rank frontier that only decreases (the tracker's), and the bound never reads a heavier weight. Returns false
// when `expired()` stopped it; an unfinished trial must not be credited. The column order the trial eliminated on
// (Q's columns, then the other coordinates in random order) is left in scratch.perm for a CC walk.
template <class Offer, class Expired>
inline bool rigorous_trial(const Matrix &basis, const RigorousPlan &plan, const MetricLayout &layout, Rng &rng,
                           RigorousScratch &s, RigorousTrialResult &out, int weight_cap, Offer &&offer,
                           Expired &&expired) {
  const std::size_t words = basis.words;
  const int n = plan.n;
  const std::size_t ncoord = static_cast<std::size_t>(n);
  const auto &shape = plan.shape;
  out.deficiency = 0;
  out.capped = false;
  out.produced = 0U;
  out.detections.assign(static_cast<std::size_t>(plan.tally_weight) + 1U, 0U);

  // 1. The uniform ordered triple (Q1, Q2, L): the first s1, next s2 and next l coordinates of a uniform shuffle.
  s.order.resize(ncoord);
  std::iota(s.order.begin(), s.order.end(), 0);
  shuffle(s.order.begin(), s.order.end(), rng);
  s.part.assign(ncoord, 0U);
  const std::size_t e1 = static_cast<std::size_t>(shape.s1);
  const std::size_t e2 = e1 + static_cast<std::size_t>(shape.s2);
  const std::size_t el = e2 + static_cast<std::size_t>(shape.l);
  s.mask1.assign(words, 0ULL);
  s.mask2.assign(words, 0ULL);
  s.maskl.assign(words, 0ULL);
  s.key_cols.clear();
  const int slices = plan.tripled ? 3 : 1;
  for (std::size_t i = 0U; i < el; ++i) {
    const int coord = s.order[i];
    const std::uint8_t part = i < e1 ? 1U : (i < e2 ? 2U : 3U);
    s.part[static_cast<std::size_t>(coord)] = part;
    std::vector<std::uint64_t> &mask = part == 1U ? s.mask1 : (part == 2U ? s.mask2 : s.maskl);
    for (int t = 0; t < slices; ++t) {
      set_bit(mask.data(), static_cast<std::size_t>(coord + t * n));
    }
    if (part == 3U) {
      // X and Z decide the tripled third column, so they make the key.
      for (int t = 0; t < (plan.tripled ? 2 : 1); ++t) {
        s.key_cols.push_back(coord + t * n);
      }
    }
  }
  // The column order: each coordinate's columns together, in the shuffled coordinate order.
  s.perm.clear();
  s.perm.reserve(plan.cols);
  for (std::size_t i = 0U; i < ncoord; ++i) {
    for (int t = 0; t < slices; ++t) {
      s.perm.push_back(s.order[i] + t * n);
    }
  }

  // 2. Eliminate on Q's independent columns (X and Z of a tripled qubit; X+Z is their sum and never a pivot).
  s.m = basis;
  const std::size_t k = s.m.rows;
  s.pivot_col.clear();
  std::size_t r = 0U;
  for (std::size_t i = 0U; i < e2 && r < k; ++i) {
    const int coord = s.order[i];
    for (int t = 0; t < (plan.tripled ? 2 : 1) && r < k; ++t) {
      const std::size_t col = static_cast<std::size_t>(coord + t * n);
      std::size_t found = r;
      while (found < k && !get_bit(s.m.row(found), col)) {
        ++found;
      }
      if (found == k) {
        continue;
      }
      if (found != r) {
        std::swap_ranges(s.m.row(found), s.m.row(found) + words, s.m.row(r));
      }
      const std::uint64_t *pivot = s.m.row(r);
      for (std::size_t j = 0U; j < k; ++j) {
        if (j != r && get_bit(s.m.row(j), col)) {
          std::uint64_t *dst = s.m.row(j);
          for (std::size_t w = 0U; w < words; ++w) {
            dst[w] ^= pivot[w];
          }
        }
      }
      s.pivot_col.push_back(static_cast<int>(col));
      ++r;
    }
    if ((i & 15U) == 15U && expired()) {
      return false;
    }
  }
  const std::size_t dim_v = k - r;
  out.deficiency = static_cast<int>(dim_v);
  out.capped = plan.deficiency_cap > 0 && static_cast<int>(dim_v) > plan.deficiency_cap;
  // A capped trial still lists its pivot combinations (v = 0), but detects nothing.
  const std::size_t v_dims = out.capped ? 0U : dim_v;
  if (v_dims >= 63U) {
    throw std::runtime_error("rigorous sampler: the vanishing subcode is too large to enumerate");
  }

  // 3. Atoms: per coordinate of Q1 (Q2), every nonempty subset of its pivot rows, summed.
  const auto build_atoms = [&](std::uint8_t part, std::vector<std::uint64_t> &atoms, std::vector<int> &coords) {
    atoms.clear();
    coords.clear();
    std::map<int, std::vector<std::size_t>> rows_of;
    for (std::size_t row = 0U; row < r; ++row) {
      const int coord = s.pivot_col[row] % n;
      if (s.part[static_cast<std::size_t>(coord)] == part) {
        rows_of[coord].push_back(row);
      }
    }
    for (const auto &entry : rows_of) {
      const std::size_t count = entry.second.size();
      for (std::size_t subset = 1U; subset < (std::size_t{1} << count); ++subset) {
        const std::size_t at = atoms.size();
        atoms.resize(at + words, 0ULL);
        for (std::size_t b = 0U; b < count; ++b) {
          if ((subset >> b) & 1U) {
            const std::uint64_t *src = s.m.row(entry.second[b]);
            for (std::size_t w = 0U; w < words; ++w) {
              atoms[at + w] ^= src[w];
            }
          }
        }
        coords.push_back(entry.first);
      }
    }
  };
  build_atoms(1U, s.atoms1, s.atom1_coord);
  std::vector<std::uint64_t> combo_scratch;
  if (!rigorous_detail::enumerate_combinations(s.atoms1, s.atom1_coord, words, shape.p1, s.list1, combo_scratch,
                                               expired)) {
    return false;
  }
  const std::size_t n1 = s.list1.size() / words;

  s.row.assign(words, 0ULL);
  std::uint64_t polls = 0U;
  // Rows above `weight_cap` (at most tally_weight) are neither counted nor offered; see rigorous_trial's contract.
  const int cap = std::max(1, std::min(weight_cap, plan.tally_weight));
  const auto emit = [&](const std::uint64_t *a, const std::uint64_t *b) -> bool {
    if ((++polls & 4095U) == 0U && expired()) {
      return false;
    }
    // The weight of a ^ b without writing it; the zero row has weight zero.
    const int weight = metric_weight_xor_capped(a, b, layout, cap + 1);
    if (weight <= 0 || weight > cap) {
      return true;
    }
    for (std::size_t w = 0U; w < words; ++w) {
      s.row[w] = a[w] ^ b[w];
    }
    out.produced += 1U;
    if (!out.capped && rigorous_detail::masked_count(s.row.data(), s.mask1, plan.tripled) <= shape.p1 &&
        rigorous_detail::masked_count(s.row.data(), s.mask2, plan.tripled) <= shape.p2 &&
        rigorous_detail::masked_count(s.row.data(), s.maskl, plan.tripled) == 0) {
      out.detections[static_cast<std::size_t>(weight)] += 1U;
    }
    offer(s.row.data(), weight);
    return true;
  };

  const std::uint64_t v_count = std::uint64_t{1} << v_dims;
  s.v_cur.assign(words, 0ULL);
  if (plan.sampler == RigorousSampler::Ge) {
    // Every x1 + v over the Gray walk of V.
    for (std::uint64_t g = 0U; g < v_count; ++g) {
      if (g > 0U) {
        const std::size_t flip = static_cast<std::size_t>(__builtin_ctzll(g));
        const std::uint64_t *vb = s.m.row(r + flip);
        for (std::size_t w = 0U; w < words; ++w) {
          s.v_cur[w] ^= vb[w];
        }
      }
      for (std::size_t i = 0U; i < n1; ++i) {
        if (!emit(s.list1.data() + i * words, s.v_cur.data())) {
          return false;
        }
      }
    }
    return true;
  }

  // Stern: the right list and the keys on L's columns; keys are linear, so key(x1 + v) = key(x1) ^ key(v).
  build_atoms(2U, s.atoms2, s.atom2_coord);
  if (!rigorous_detail::enumerate_combinations(s.atoms2, s.atom2_coord, words, shape.p2, s.list2, combo_scratch,
                                               expired)) {
    return false;
  }
  const std::size_t n2 = s.list2.size() / words;
  s.key1.resize(n1);
  for (std::size_t i = 0U; i < n1; ++i) {
    if ((i & 1023U) == 1023U && expired()) {
      return false;
    }
    s.key1[i] = rigorous_detail::key_of(s.list1.data() + i * words, s.key_cols);
  }
  s.key2.resize(n2);
  for (std::size_t i = 0U; i < n2; ++i) {
    if ((i & 1023U) == 1023U && expired()) {
      return false;
    }
    s.key2[i] = rigorous_detail::key_of(s.list2.data() + i * words, s.key_cols);
  }
  std::vector<std::uint64_t> v_key(v_dims, 0U);
  for (std::size_t b = 0U; b < v_dims; ++b) {
    v_key[b] = rigorous_detail::key_of(s.m.row(r + b), s.key_cols);
  }
  // V in chunks so the left table stays near 2^20 rows.
  const std::uint64_t chunk = std::max<std::uint64_t>(1U, (std::uint64_t{1} << 20U) / std::max<std::size_t>(1U, n1));
  std::uint64_t v_key_cur = 0U;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> table;
  for (std::uint64_t g0 = 0U; g0 < v_count; g0 += chunk) {
    const std::uint64_t g1 = std::min(v_count, g0 + chunk);
    s.left.clear();
    table.clear();
    for (std::uint64_t g = g0; g < g1; ++g) {
      if (g > 0U) {
        const std::size_t flip = static_cast<std::size_t>(__builtin_ctzll(g));
        const std::uint64_t *vb = s.m.row(r + flip);
        for (std::size_t w = 0U; w < words; ++w) {
          s.v_cur[w] ^= vb[w];
        }
        v_key_cur ^= v_key[flip];
      }
      for (std::size_t i = 0U; i < n1; ++i) {
        if ((++polls & 4095U) == 0U && expired()) {
          return false;
        }
        const std::uint64_t *x1 = s.list1.data() + i * words;
        const std::size_t at = s.left.size();
        s.left.resize(at + words);
        for (std::size_t w = 0U; w < words; ++w) {
          s.left[at + w] = x1[w] ^ s.v_cur[w];
        }
        table.emplace_back(s.key1[i] ^ v_key_cur, static_cast<std::uint64_t>(at / words));
      }
    }
    if (expired()) {
      return false;
    }
    std::sort(table.begin(), table.end());
    for (std::size_t j = 0U; j < n2; ++j) {
      if ((j & 1023U) == 1023U && expired()) {
        return false;
      }
      const std::uint64_t key = s.key2[j];
      auto it = std::lower_bound(table.begin(), table.end(), std::make_pair(key, std::uint64_t{0}));
      for (; it != table.end() && it->first == key; ++it) {
        if (!emit(s.left.data() + static_cast<std::size_t>(it->second) * words, s.list2.data() + j * words)) {
          return false;
        }
      }
    }
    if (expired()) {
      return false;
    }
  }
  return true;
}

// Turns completed trials into the bound. Thread-safe: workers claim trial indices, run them and report completion;
// the credited count is the longest prefix 0..N-1 of indices that all completed, and the tallies are summed over
// exactly that prefix.
class RigorousBoundTracker {
 public:
  struct Options {
    double target = 0.0;       // report (and with stop, stop at) the first point the bound is <= target
    bool stop = false;
    double data_slack = 0.0;   // delta_A; zero disables the data-driven class bound
    double capped_slack = 0.0; // delta_pi when a deficiency cap is set
  };

  void configure(const RigorousPlan &plan, const Options &options) {
    std::lock_guard<std::mutex> lock(mutex_);
    plan_ = plan;
    options_ = options;
    const std::size_t top = static_cast<std::size_t>(plan.tally_weight);
    q_.assign(top + 1U, 0.0L);
    log_cap_.assign(top + 1U, std::numeric_limits<long double>::infinity());
    log_data_.assign(top + 1U, std::numeric_limits<long double>::infinity());
    tally_.assign(top + 1U, 0U);
    for (std::size_t w = 1U; w <= top; ++w) {
      q_[w] = sampler_bound::detection_probability(plan.shape, static_cast<int>(w));
      log_cap_[w] = sampler_bound::log_weight_class_cap(plan.n, static_cast<int>(w), plan.tripled, plan.rank);
    }
    frontier_ = static_cast<int>(top);
    frontier_atomic_.store(frontier_);
    prefix_ = 0U;
    capped_ = 0U;
    checkpoint_ = 0U;
    pi_upper_ = plan.deficiency_cap > 0 ? 1.0L : 0.0L;
    next_index_.store(0U);
    stop_flag_.store(false);
    reached_trials_ = 0U;
    reached_ = false;
    completed_ = 0U;
    max_deficiency_ = 0;
    deficiency_hist_.assign(8U, 0U);
    configured_ = true;
  }

  bool configured() const { return configured_; }
  // The smallest frontier any store reported (the tally weight before one): trials count rows up to it.
  int frontier() const { return frontier_atomic_.load(std::memory_order_relaxed); }
  std::uint64_t claim() { return next_index_.fetch_add(1U, std::memory_order_relaxed); }
  bool stop_requested() const { return stop_flag_.load(std::memory_order_relaxed); }

  // A store whose retained rows span the code reports its rank frontier: an upper bound on the code's own.
  void note_frontier(int weight) {
    if (weight <= 0) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (weight < frontier_) {
      frontier_ = weight;
      frontier_atomic_.store(weight, std::memory_order_relaxed);
      evaluate_locked();
    }
  }

  void complete(std::uint64_t index, const RigorousTrialResult &result) {
    std::lock_guard<std::mutex> lock(mutex_);
    completed_ += 1U;
    max_deficiency_ = std::max(max_deficiency_, result.deficiency);
    const std::size_t bucket = std::min<std::size_t>(deficiency_hist_.size() - 1U,
                                                     static_cast<std::size_t>(std::max(0, result.deficiency)));
    deficiency_hist_[bucket] += 1U;
    Record record{result.capped, {}};
    for (std::size_t w = 1U; w < result.detections.size() && w < tally_.size(); ++w) {
      if (result.detections[w] != 0U) {
        record.detections.emplace_back(static_cast<int>(w), result.detections[w]);
      }
    }
    if (index != prefix_) {
      pending_.emplace(index, std::move(record));
      return;
    }
    absorb_locked(record);
    for (auto it = pending_.find(prefix_); it != pending_.end(); it = pending_.find(prefix_)) {
      absorb_locked(it->second);
      pending_.erase(it);
    }
  }

  struct Summary {
    std::uint64_t credited = 0U;
    std::uint64_t completed = 0U;
    std::uint64_t capped = 0U;
    int max_deficiency = 0;
    std::vector<std::uint64_t> deficiency_hist;
    int frontier = 0;
    long double bound = 1.0L;
    long double sum = 0.0L;
    long double slack = 0.0L;
    long double pi_upper = 0.0L;
    std::size_t checkpoints = 0U;
    bool reached = false;
    std::uint64_t reached_trials = 0U;
    double reached_sec = -1.0;
    std::vector<long double> q, log_cap, log_data;
    std::vector<std::uint64_t> tally;
  };

  Summary summary(int frontier_weight) const {
    std::lock_guard<std::mutex> lock(mutex_);
    Summary out;
    out.credited = prefix_;
    out.completed = completed_;
    out.capped = capped_;
    out.max_deficiency = max_deficiency_;
    out.deficiency_hist = deficiency_hist_;
    const int frontier = frontier_weight > 0 ? std::min(frontier_weight, frontier_) : frontier_;
    out.frontier = frontier;
    const sampler_bound::BoundTerms terms = terms_locked(frontier, prefix_);
    out.bound = terms.total();
    out.sum = terms.sum;
    out.slack = terms.slack;
    out.pi_upper = pi_upper_;
    out.checkpoints = checkpoint_;
    out.reached = reached_;
    out.reached_trials = reached_trials_;
    out.reached_sec = reached_sec_;
    out.q = q_;
    out.log_cap = log_cap_;
    out.log_data = log_data_;
    out.tally = tally_;
    return out;
  }

  // The clock the first-reached time is measured from (the search start).
  void set_clock_origin(autkit_clock::Clock::time_point origin) {
    std::lock_guard<std::mutex> lock(mutex_);
    origin_ = origin;
  }

 private:
  struct Record {
    bool capped = false;
    std::vector<std::pair<int, std::uint64_t>> detections;
  };

  void absorb_locked(const Record &record) {
    prefix_ += 1U;
    if (record.capped) {
      capped_ += 1U;
    }
    for (const auto &entry : record.detections) {
      tally_[static_cast<std::size_t>(entry.first)] += entry.second;
    }
    // Refresh the confidence bounds at each checkpoint, on exactly the first c_j trials.
    while (prefix_ == sampler_bound::checkpoint_trials(checkpoint_)) {
      refresh_locked();
      checkpoint_ += 1U;
    }
    // Judge the bound at every credited count, so the first count reaching the target does not depend on the order
    // completions arrived in.
    evaluate_locked();
  }

  void refresh_locked() {
    if (plan_.deficiency_cap > 0 && options_.capped_slack > 0.0) {
      const long double delta = static_cast<long double>(options_.capped_slack) /
                                ((static_cast<long double>(checkpoint_) + 1.0L) *
                                 (static_cast<long double>(checkpoint_) + 2.0L));
      pi_upper_ = std::min(pi_upper_, sampler_bound::capped_rate_upper(capped_, prefix_, delta));
    }
    if (options_.data_slack > 0.0) {
      // delta_A is split over the checkpoints and over the tally_weight classes fixed before the search, so every
      // class bound of every checkpoint holds together with probability >= 1 - delta_A.
      const long double log_inv =
          sampler_bound::checkpoint_log_inv_delta(checkpoint_, static_cast<long double>(options_.data_slack)) +
          std::log(static_cast<long double>(std::max(1, plan_.tally_weight)));
      const std::size_t top =
          std::min<std::size_t>(tally_.size() - 1U, static_cast<std::size_t>(std::max(0, frontier_)));
      for (std::size_t w = 1U; w <= top; ++w) {
        const long double q_low = q_[w] - pi_upper_;
        log_data_[w] = std::min(log_data_[w], sampler_bound::log_data_class_bound(tally_[w], prefix_, q_low, log_inv));
      }
    }
  }

  sampler_bound::BoundTerms terms_locked(int frontier, std::uint64_t trials) const {
    sampler_bound::BoundTerms terms;
    if (options_.data_slack > 0.0) {
      terms.slack += static_cast<long double>(options_.data_slack);
    }
    if (plan_.deficiency_cap > 0) {
      terms.slack += static_cast<long double>(options_.capped_slack);
    }
    const std::size_t top = std::min<std::size_t>(static_cast<std::size_t>(std::max(0, frontier)), tally_.size() - 1U);
    for (std::size_t w = 1U; w <= top; ++w) {
      const long double log_u = std::min(log_cap_[w], log_data_[w]);
      if (log_u == -std::numeric_limits<long double>::infinity()) {
        continue;
      }
      const long double q_low = q_[w] - pi_upper_;
      long double term = 1.0L;
      if (q_low > 0.0L) {
        const long double log_term = log_u + static_cast<long double>(trials) * std::log1p(-q_low);
        term = log_term >= 0.0L ? 1.0L : std::exp(log_term);
      }
      terms.sum += term;
    }
    return terms;
  }

  void evaluate_locked() {
    if (!(options_.target > 0.0) || reached_) {
      return;
    }
    const sampler_bound::BoundTerms terms = terms_locked(frontier_, prefix_);
    if (terms.total() <= static_cast<long double>(options_.target)) {
      reached_ = true;
      reached_trials_ = prefix_;
      reached_sec_ = std::chrono::duration<double>(autkit_clock::Clock::now() - origin_).count();
      if (options_.stop) {
        stop_flag_.store(true, std::memory_order_relaxed);
      }
    }
  }

  mutable std::mutex mutex_;
  RigorousPlan plan_;
  Options options_;
  bool configured_ = false;
  std::vector<long double> q_, log_cap_, log_data_;
  std::vector<std::uint64_t> tally_;
  std::map<std::uint64_t, Record> pending_;
  std::uint64_t prefix_ = 0U;
  std::uint64_t capped_ = 0U;
  std::uint64_t completed_ = 0U;
  int max_deficiency_ = 0;
  std::vector<std::uint64_t> deficiency_hist_;
  std::size_t checkpoint_ = 0U;
  long double pi_upper_ = 0.0L;
  int frontier_ = 0;
  std::atomic<int> frontier_atomic_{0};
  std::atomic<std::uint64_t> next_index_{0U};
  std::atomic<bool> stop_flag_{false};
  bool reached_ = false;
  std::uint64_t reached_trials_ = 0U;
  double reached_sec_ = -1.0;
  autkit_clock::Clock::time_point origin_ = autkit_clock::Clock::now();
};

}  // namespace low_weight
