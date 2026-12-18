// Order of the logical action of a permutation automorphism group, from its
// generators: the generators act on a set Omega of logical classes, a
// stabilizer chain with Omega first gives |G : G_Omega|, and every strong
// generator of G_Omega is checked to act as the logical identity. A failed
// check adds a moved class to Omega, so the returned order is exact.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../algebra/bit_scan.hpp"
#include "../algebra/permutation_group.hpp"
#include "../algebra/splitmix64.hpp"

namespace logical_action_order {

using permutation::Perm;
using Words = std::vector<std::uint64_t>;

struct WordsHash {
  std::size_t operator()(const Words &w) const noexcept {
    return static_cast<std::size_t>(splitmix64_words(w.data(), w.size()));
  }
};

struct Result {
  std::string order;
  std::size_t classes = 0U;  // |Omega|
  std::size_t checks = 0U;   // exact identity checks
  bool capped = false;       // Omega would exceed max_classes
};

class LogicalAction {
 public:
  // `logicals`: 2k rows of 2n bytes ([X|Z], low bit), a basis of the logical
  // operators modulo the stabilizers.
  LogicalAction(const std::uint8_t *logicals, std::size_t rows, std::size_t cols)
      : n_(cols / 2U), rows_(rows), vw_((cols + 63U) / 64U), lw_((rows + 63U) / 64U),
        basis_(rows, Words(vw_, 0U)), pairing_(cols, Words(lw_, 0U)) {
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t c = 0; c < cols; ++c) {
        if ((logicals[i * cols + c] & 1U) == 0U) continue;
        basis_[i][c / 64U] |= 1ULL << (c % 64U);
        // Column c pairs with logical i through the other half: Omega L^T.
        const std::size_t p = c < n_ ? c + n_ : c - n_;
        pairing_[p][i / 64U] |= 1ULL << (i % 64U);
      }
    }
  }

  // Budget entries an action over `rows` x `cols` allocates: its packed rows,
  // their vector headers and the row each vector is filled from.
  static std::uint64_t storage_entries(std::size_t rows, std::size_t cols) {
    using permutation_group::entries_for;
    const std::uint64_t vw = (static_cast<std::uint64_t>(cols) + 63U) / 64U;
    const std::uint64_t lw = (static_cast<std::uint64_t>(rows) + 63U) / 64U;
    return entries_for<Words>(static_cast<std::uint64_t>(rows) + cols) +
           entries_for<std::uint64_t>((static_cast<std::uint64_t>(rows) + 1U) * vw +
                                      (static_cast<std::uint64_t>(cols) + 1U) * lw);
  }

  std::size_t rows() const { return rows_; }
  std::size_t vector_words() const { return vw_; }
  std::size_t label_words() const { return lw_; }
  const Words &basis(std::size_t i) const { return basis_[i]; }

  // The class label of u: its symplectic products with every logical.
  Words label(const Words &u) const {
    Words out(lw_, 0U);
    for (std::size_t w = 0; w < vw_; ++w) {
      for (std::uint64_t bits = u[w]; bits != 0U; bits &= bits - 1U) {
        const auto &row = pairing_[w * 64U + bit_scan::ctz64(bits)];
        for (std::size_t j = 0; j < lw_; ++j) out[j] ^= row[j];
      }
    }
    return out;
  }

  // The image of u under a tripled-QPCM permutation (column c moves to g[c]).
  Words apply(const Words &u, const Perm &g) const {
    Words out(vw_, 0U);
    for (std::size_t q = 0; q < n_; ++q) {
      const bool x = bit(u, q), z = bit(u, n_ + q);
      const bool values[3] = {x, z, x != z};
      for (std::size_t b = 0; b < 3U; ++b) {
        const auto target = static_cast<std::size_t>(g[b * n_ + q]);
        if (values[b] && target < 2U * n_) out[target / 64U] |= 1ULL << (target % 64U);
      }
    }
    return out;
  }

  // The first logical row g moves to another class, or -1 for the identity.
  long moved_row(const Perm &g) const {
    for (std::size_t i = 0; i < rows_; ++i) {
      Words w = apply(basis_[i], g);
      for (std::size_t j = 0; j < vw_; ++j) w[j] ^= basis_[i][j];
      if (!zero(label(w))) return static_cast<long>(i);
    }
    return -1;
  }

  static bool zero(const Words &w) {
    for (const auto x : w) {
      if (x != 0U) return false;
    }
    return true;
  }

 private:
  static bool bit(const Words &u, std::size_t c) { return ((u[c / 64U] >> (c % 64U)) & 1U) != 0U; }

  std::size_t n_, rows_, vw_, lw_;
  std::vector<Words> basis_;    // logical rows, packed
  std::vector<Words> pairing_;  // row c: products of column c with every logical
};

// |<generators>| acting on the logical classes. `generators` are tripled-QPCM
// permutations (degree 3n); the order is undecided (`capped`) when Omega
// would exceed `max_classes` classes. The budget's entry limit bounds the
// classes, their images, the scratch and the chain; the caller charges the
// action and the generators (see `bounded_logical_action_order`).
inline Result logical_action_order(const LogicalAction &action, const std::vector<Perm> &generators,
                                   std::size_t max_classes, std::uint64_t seed,
                                   permutation_group::GroupBudget &budget) {
  Result result;
  if (action.rows() == 0U || generators.empty()) {
    result.order = "1";
    return result;
  }
  const int physical = static_cast<int>(generators.front().size());
  const std::uint64_t gens = generators.size();
  const std::uint64_t vw = action.vector_words();
  const std::uint64_t lw = action.label_words();
  using permutation_group::entries_for;
  // Vectors grow by doubling, so while one reallocates its old and new
  // buffers hold up to three slots per element; every per-element charge
  // below counts three.
  // One class: its words, its label key in a hash node (next pointer, hash,
  // key header, index), three slots of the class list, four of the bucket
  // array (rehashing rounds its size up to a prime) and three image slots per
  // generator.
  const std::uint64_t class_entries = entries_for<std::uint64_t>(vw + lw) + entries_for<Words>(4U) +
                                      entries_for<void *>(7U) + entries_for<int>(3U * gens);
  // One seed: its words and three slots of the seed list.
  const std::uint64_t seed_entries = entries_for<std::uint64_t>(vw) + entries_for<Words>(3U);
  permutation_group::ScopedCharge fixed_charge(budget);
  // The words, labels and images in flight (two of each) and the image lists' headers.
  fixed_charge.add(entries_for<std::uint64_t>(2U * (vw + lw)) + entries_for<std::vector<int>>(gens));
  fixed_charge.add(8U * seed_entries);
  std::vector<Words> seeds;
  // Random logical combinations seed Omega: a non-identity action moves one with probability >= 1/2.
  std::uint64_t state = seed;
  auto random_class = [&]() {
    Words u(action.basis(0).size(), 0U);
    for (std::size_t i = 0; i < action.rows(); ++i) {
      state = splitmix64(state);
      if ((state & 1U) == 0U) continue;
      for (std::size_t j = 0; j < u.size(); ++j) u[j] ^= action.basis(i)[j];
    }
    return u;
  };
  seeds.reserve(8U);
  for (int i = 0; i < 8; ++i) seeds.push_back(random_class());
  for (;;) {
    // Omega: the orbits of the seeds; perms[g][i] is the class g maps class i to.
    permutation_group::ScopedCharge omega_charge(budget);
    std::vector<Words> classes;
    std::unordered_map<Words, int, WordsHash> index;
    auto add = [&](const Words &u) {
      Words key = action.label(u);
      const auto found = index.find(key);
      if (found != index.end()) return found->second;
      if (classes.size() >= max_classes) return -1;
      omega_charge.add(class_entries);
      index.emplace(std::move(key), static_cast<int>(classes.size()));
      classes.push_back(u);
      return static_cast<int>(classes.size()) - 1;
    };
    std::vector<std::vector<int>> images(generators.size());
    for (const auto &u : seeds) {
      if (add(u) < 0) {
        result.capped = true;
        return result;
      }
    }
    for (std::size_t i = 0; i < classes.size(); ++i) {
      for (std::size_t g = 0; g < generators.size(); ++g) {
        budget.spend(static_cast<std::uint64_t>(physical));
        const int image = add(action.apply(classes[i], generators[g]));
        if (image < 0) {
          result.capped = true;
          return result;
        }
        images[g].push_back(image);
      }
    }
    // The chain's base lists Omega first, then the physical points; one
    // physical permutation is checked at a time.
    const int omega = static_cast<int>(classes.size());
    omega_charge.add(gens * (static_cast<std::uint64_t>(omega + physical) + entries_for<Perm>(1U)) +
                     static_cast<std::uint64_t>(physical));
    std::vector<Perm> combined;
    combined.reserve(generators.size());
    for (std::size_t g = 0; g < generators.size(); ++g) {
      Perm p(static_cast<std::size_t>(omega + physical));
      for (int i = 0; i < omega; ++i) p[static_cast<std::size_t>(i)] = images[g][static_cast<std::size_t>(i)];
      for (int c = 0; c < physical; ++c) p[static_cast<std::size_t>(omega + c)] = omega + generators[g][c];
      combined.push_back(std::move(p));
    }
    const auto chain = permutation_group::build_chain(combined, omega + physical, budget);
    bool faithful = true;
    const auto &strong = chain.strong_generators();
    const auto &levels = chain.strong_generator_levels();
    for (std::size_t s = 0; s < strong.size(); ++s) {
      if (levels[s] < omega) continue;
      const Perm &h = strong[s];
      Perm g(h.begin() + omega, h.end());
      for (auto &x : g) x -= omega;
      ++result.checks;
      const long row = action.moved_row(g);
      if (row >= 0) {
        fixed_charge.add(seed_entries);
        seeds.push_back(action.basis(static_cast<std::size_t>(row)));
        faithful = false;
        break;
      }
    }
    if (faithful) {
      result.order = chain.prefix_order(omega).str();
      result.classes = classes.size();
      return result;
    }
  }
}

// The order of the logical action from raw rows: `logicals` (rows x cols
// bytes) and `count` tripled-QPCM permutations of width `perm_cols`. The
// validation scratch, the generators and the action are charged to the budget
// before they are allocated, so a budget too small for them stops before any
// of them exists. Throws std::invalid_argument for malformed input.
inline Result bounded_logical_action_order(const std::uint8_t *logicals, std::size_t rows, std::size_t cols,
                                           const std::int64_t *perms, std::size_t count, std::size_t perm_cols,
                                           std::size_t max_classes, std::uint64_t seed,
                                           permutation_group::GroupBudget &budget) {
  if ((cols & 1U) != 0U) {
    throw std::invalid_argument("logicals must have an even column count 2n");
  }
  const std::size_t degree = 3U * (cols / 2U);
  if (count != 0U && perm_cols != degree) {
    throw std::invalid_argument("permutations must have width 3n matching logicals width 2n");
  }
  using permutation_group::entries_for;
  permutation_group::ScopedCharge input_charge(budget);
  input_charge.add(entries_for<std::uint8_t>(degree));
  std::vector<std::uint8_t> seen(degree, 0U);
  for (std::size_t r = 0; r < count; ++r) {
    const std::int64_t *row = perms + r * perm_cols;
    for (std::size_t c = 0; c < degree; ++c) {
      if (row[c] < 0 || static_cast<std::uint64_t>(row[c]) >= degree) {
        throw std::invalid_argument("permutation entry out of range [0, 3n)");
      }
    }
    std::fill(seen.begin(), seen.end(), std::uint8_t{0});
    for (std::size_t c = 0; c < degree; ++c) {
      auto &mark = seen[static_cast<std::size_t>(row[c])];
      if (mark != 0U) {
        throw std::invalid_argument("every row of permutations must be a permutation of range(3n)");
      }
      mark = 1U;
    }
  }
  input_charge.add(entries_for<Perm>(count) + static_cast<std::uint64_t>(count) * degree);
  std::vector<Perm> generators;
  generators.reserve(count);
  for (std::size_t r = 0; r < count; ++r) {
    const std::int64_t *row = perms + r * perm_cols;
    Perm p(degree);
    for (std::size_t c = 0; c < degree; ++c) p[c] = static_cast<int>(row[c]);
    generators.push_back(std::move(p));
  }
  input_charge.add(LogicalAction::storage_entries(rows, cols));
  const LogicalAction action(logicals, rows, cols);
  return logical_action_order(action, generators, max_classes, seed, budget);
}

}  // namespace logical_action_order
