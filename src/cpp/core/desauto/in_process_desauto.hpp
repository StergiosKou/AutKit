// in_process_desauto.hpp
// In-process Leon-compatible partition-backtrack code-automorphism solver for
// binary linear codes of degree up to kInProcessExactMaxDegree (256) and up to
// kInProcessExactMaxInvariantRows (256) invariant rows.
// Eliminates temporary file I/O and subprocess spawn overhead on small codes.
//
// Structure:
//   §1. Fixed-Width 256-Bit Coordinate/Row Mask (Mask256)
//   §2. Cayley Library Output Formatter
//   §3. In-Process Partition-Backtrack Solver (InProcessCodeAutSolver)
//     §3.1. R-Base Construction & Backtrack Search with Orbit Pruning
//     §3.2. Check-Basis & Invariant-Row Initialization
//     §3.3. Partition Refinement (Row-vs-Column, Column-vs-Row & Matroid Span)
//     §3.4. Stabilizer-Chain Orbit Pruning Helpers
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../algebra/big_integer.hpp"
#include "../algebra/permutation.hpp"
#include "../algebra/permutation_group.hpp"
#include "../algebra/splitmix64.hpp"
#include "desauto_limits.hpp"

namespace in_process_desauto {

inline constexpr std::size_t kInProcessExactMaxDegree = desauto_limits::kInProcessMaxDegree;
inline constexpr std::size_t kMaskWords = kInProcessExactMaxDegree / 64U;
inline constexpr std::size_t kInProcessExactMaxInvariantRows = desauto_limits::kInProcessMaxInvariantRows;
inline constexpr std::uint64_t kInProcessDefaultMaxNodes = 64U;
// Decimal digits of the largest group order at degree 256 (256! has 507).
inline constexpr std::uint64_t kOrderDigitsBound = 512U;

// ============================================================================
// §1. Fixed-Width 256-Bit Coordinate/Row Mask (Mask256)
// ============================================================================

struct Mask256 {
  std::array<std::uint64_t, kMaskWords> w{};

  constexpr bool empty() const noexcept {
    return (w[0] | w[1] | w[2] | w[3]) == 0ULL;
  }

  constexpr bool operator==(const Mask256 &other) const noexcept {
    return ((w[0] ^ other.w[0]) | (w[1] ^ other.w[1]) |
            (w[2] ^ other.w[2]) | (w[3] ^ other.w[3])) == 0ULL;
  }

  constexpr bool operator!=(const Mask256 &other) const noexcept {
    return !(*this == other);
  }

  constexpr bool operator<(const Mask256 &other) const noexcept {
    if (((w[1] | w[2] | w[3]) | (other.w[1] | other.w[2] | other.w[3])) == 0ULL) {
      return w[0] < other.w[0];
    }
    for (std::size_t i = kMaskWords; i-- > 0U;) {
      if (w[i] != other.w[i]) {
        return w[i] < other.w[i];
      }
    }
    return false;
  }

  inline bool test(int bit) const noexcept {
    return ((w[static_cast<std::size_t>(bit) >> 6U] >> (bit & 63)) & 1ULL) != 0ULL;
  }

  inline void set(int bit) noexcept {
    w[static_cast<std::size_t>(bit) >> 6U] |= (1ULL << (bit & 63));
  }

  inline void clear(int bit) noexcept {
    w[static_cast<std::size_t>(bit) >> 6U] &= ~(1ULL << (bit & 63));
  }

  inline int popcount() const noexcept {
    return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
           __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
  }

  inline int overlap(const Mask256 &other) const noexcept {
    return __builtin_popcountll(w[0] & other.w[0]) +
           __builtin_popcountll(w[1] & other.w[1]) +
           __builtin_popcountll(w[2] & other.w[2]) +
           __builtin_popcountll(w[3] & other.w[3]);
  }

  inline int first_bit() const noexcept {
    if (w[0] != 0ULL) {
      return __builtin_ctzll(w[0]);
    }
    for (std::size_t i = 1U; i < kMaskWords; ++i) {
      if (w[i] != 0ULL) {
        return static_cast<int>(i * 64U) + __builtin_ctzll(w[i]);
      }
    }
    return -1;
  }

  inline Mask256 &operator^=(const Mask256 &other) noexcept {
    w[0] ^= other.w[0];
    w[1] ^= other.w[1];
    w[2] ^= other.w[2];
    w[3] ^= other.w[3];
    return *this;
  }
};

template <class Callback>
inline void for_each_bit256(const Mask256 &mask, Callback &&cb) {
  std::uint64_t w0 = mask.w[0];
  while (w0 != 0ULL) {
    const int bit = __builtin_ctzll(w0);
    cb(bit);
    w0 &= (w0 - 1ULL);
  }
  if ((mask.w[1] | mask.w[2] | mask.w[3]) == 0ULL) {
    return;
  }
  for (std::size_t i = 1U; i < kMaskWords; ++i) {
    std::uint64_t word = mask.w[i];
    const int base = static_cast<int>(i * 64U);
    while (word != 0ULL) {
      const int bit = base + __builtin_ctzll(word);
      cb(bit);
      word &= (word - 1ULL);
    }
  }
}

inline Mask256 permute_mask256(
    const Mask256 &row,
    const permutation::Perm &pi) noexcept {
  Mask256 out;
  for_each_bit256(row, [&](int bit) {
    out.set(pi[static_cast<std::size_t>(bit)]);
  });
  return out;
}

// ============================================================================
// §2. Cayley Library Output Formatter
// ============================================================================

// Characters the formatted text can take beside the order's digits: the
// fixed lines and, per generator, at most three digits and a separator per
// point (degrees up to 999) and its delimiters.
inline std::size_t cayley_output_capacity(std::size_t degree, std::size_t generator_count) {
  return 160U + generator_count * (degree * 4U + 8U);
}

inline std::string format_cayley_automorphism_output(
    std::size_t degree,
    const std::string &order,
    const std::vector<permutation::Perm> &generators) {
  std::string out;
  out.reserve(cayley_output_capacity(degree, generators.size()) + order.size());
  out += "LIBRARY A;\nA = PERM GROUP(\"A\");\nA.degree: ";
  out += std::to_string(degree);
  out += ";\nA.generators:\n";
  for (std::size_t g_idx = 0U; g_idx < generators.size(); ++g_idx) {
    const auto &gen = generators[g_idx];
    out += "  /";
    for (std::size_t i = 0U; i < gen.size(); ++i) {
      if (i > 0U) {
        out.push_back(' ');
      }
      out += std::to_string(gen[i] + 1);
    }
    out += (g_idx + 1U < generators.size()) ? "/,\n" : "/\n";
  }
  out += ";\nA.forder: ";
  out += order;
  out += ";\nFINISH;\n";
  return out;
}

// ============================================================================
// §3. In-Process Partition-Backtrack Solver (InProcessCodeAutSolver)
// ============================================================================

class InProcessCodeAutSolver {
 public:
  static constexpr std::uint32_t kVUsedBit = 1U << 31U;

  struct SearchState {
    std::vector<Mask256> u_cells;
    std::vector<std::uint8_t> u_used;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> v_cells;
    std::vector<std::uint32_t> v_order;
    std::size_t singleton_checked = 0U;
  };

  InProcessCodeAutSolver(
      std::size_t degree,
      const std::vector<Mask256> &check_rows,
      const std::vector<Mask256> &raw_inv_rows,
      double timeout_sec,
      std::uint64_t max_nodes = kInProcessDefaultMaxNodes,
      std::uint64_t max_bytes = 0U)
      : n_(static_cast<int>(degree)),
        timeout_sec_(timeout_sec),
        max_nodes_(max_nodes),
        max_bytes_(max_bytes) {
    // A budget the rows built here cannot fit stops before any is allocated.
    const std::uint64_t max_entries = budget_entries();
    if (max_entries != 0U &&
        construction_entries(degree, check_rows.size(), raw_inv_rows.size()) > max_entries) {
      throw permutation_group::BudgetExceeded(
          "in-process Desauto solver exceeded its memory budget", false);
    }
    build_check_basis(check_rows);
    build_invariant_rows(raw_inv_rows);
  }

  // Budget entries the constructor allocates at most: the reduced check basis
  // and its pivots (reserved at the largest possible rank), the column
  // vectors, the sorted copy of the invariant rows and the distinct rows with
  // their multiplicities.
  static std::uint64_t construction_entries(
      std::size_t degree, std::size_t check_count, std::size_t inv_count) {
    using permutation_group::entries_for;
    const std::uint64_t rank = std::min(check_count, degree);
    return entries_for<Mask256>(rank + degree + 2U * static_cast<std::uint64_t>(inv_count)) +
           entries_for<int>(rank + inv_count);
  }

  // --------------------------------------------------------------------------
  // §3.1. R-Base Construction & Backtrack Search with Orbit Pruning
  // --------------------------------------------------------------------------
  std::optional<std::string> solve_cayley_text() {
    if (n_ <= 0 || static_cast<std::size_t>(n_) > kInProcessExactMaxDegree) {
      return std::nullopt;
    }

    // `max_bytes_` (0: unlimited) bounds the chain, the solver's rows and
    // scratch and every live search state; a stop falls back to Leon.
    permutation_group::GroupBudget budget(
        0U, budget_entries(), timeout_sec_ > 0.0 ? timeout_sec_ : 0.0);
    permutation_group::ScopedCharge fixed_charge(budget);
    fixed_charge.add(fixed_storage_entries());
    // Every state is charged at its largest: at most n coordinate cells and
    // one cell per invariant row, with up to twice that capacity after growth.
    const std::uint64_t state_entries = search_state_entries();

    fixed_charge.add(state_entries);
    SearchState root;
    Mask256 full_u;
    for (int c = 0; c < n_; ++c) {
      full_u.set(c);
    }
    root.u_cells.push_back(full_u);
    root.u_used.push_back(0U);

    const std::size_t m_unique = inv_rows_.size();
    root.v_order.resize(m_unique);
    for (std::size_t i = 0U; i < m_unique; ++i) {
      root.v_order[i] = static_cast<std::uint32_t>(i);
    }
    // Partition V initially by (multiplicity, weight).
    std::sort(
        root.v_order.begin(),
        root.v_order.end(),
        [&](std::uint32_t a, std::uint32_t b) {
          if (inv_mult_[a] != inv_mult_[b]) {
            return inv_mult_[a] < inv_mult_[b];
          }
          const int wa = inv_rows_[a].popcount();
          const int wb = inv_rows_[b].popcount();
          if (wa != wb) {
            return wa < wb;
          }
          return a < b;
        });
    std::uint32_t start = 0U;
    while (start < m_unique) {
      std::uint32_t end = start + 1U;
      const int mult = inv_mult_[root.v_order[start]];
      const int wt = inv_rows_[root.v_order[start]].popcount();
      while (end < m_unique &&
             inv_mult_[root.v_order[end]] == mult &&
             inv_rows_[root.v_order[end]].popcount() == wt) {
        ++end;
      }
      root.v_cells.emplace_back(start, end);
      start = end;
    }

    std::uint64_t root_sig = 0ULL;
    refine(root, root_sig);

    // Construct R-base by individualizing the first coordinate of the smallest
    // non-singleton coordinate cell until u_cells is discrete.
    std::vector<SearchState> base_states;
    std::vector<std::size_t> target_cell_idx;
    std::vector<int> base_points;
    std::vector<std::uint64_t> base_sigs;

    fixed_charge.add(state_entries);
    SearchState cur = root;
    // The per-level vectors at full depth; each saved state is charged as it is saved.
    fixed_charge.add(permutation_group::entries_for<SearchState>(static_cast<std::uint64_t>(n_)) +
                     static_cast<std::uint64_t>(n_) +
                     permutation_group::entries_for<std::size_t>(static_cast<std::uint64_t>(n_)) +
                     permutation_group::entries_for<std::uint64_t>(static_cast<std::uint64_t>(n_)));
    base_states.reserve(static_cast<std::size_t>(n_));
    target_cell_idx.reserve(static_cast<std::size_t>(n_));
    base_points.reserve(static_cast<std::size_t>(n_));
    base_sigs.reserve(static_cast<std::size_t>(n_));
    while (static_cast<int>(cur.u_cells.size()) < n_) {
      std::size_t best_idx = cur.u_cells.size();
      int best_size = n_ + 1;
      for (std::size_t i = 0U; i < cur.u_cells.size(); ++i) {
        const int sz = cur.u_cells[i].popcount();
        if (sz > 1 && sz < best_size) {
          best_size = sz;
          best_idx = i;
          if (sz == 2) {
            break;
          }
        }
      }
      if (best_idx >= cur.u_cells.size()) {
        break;
      }
      const int b_pt = cur.u_cells[best_idx].first_bit();
      fixed_charge.add(state_entries);
      base_states.push_back(cur);
      target_cell_idx.push_back(best_idx);
      base_points.push_back(b_pt);

      individualize(cur, best_idx, b_pt);
      std::uint64_t step_sig = 0ULL;
      refine(cur, step_sig);
      base_sigs.push_back(step_sig);
    }

    if (cur.u_cells.size() != static_cast<std::size_t>(n_)) {
      return std::nullopt;
    }
    std::vector<int> discrete_base_order(static_cast<std::size_t>(n_), 0);
    for (int j = 0; j < n_; ++j) {
      discrete_base_order[static_cast<std::size_t>(j)] =
          cur.u_cells[static_cast<std::size_t>(j)].first_bit();
    }

    const std::size_t base_depth = base_points.size();
    std::vector<int> full_base = base_points;
    full_base.reserve(static_cast<std::size_t>(n_));
    Mask256 in_base;
    for (int b_pt : base_points) {
      in_base.set(b_pt);
    }
    for (int c = 0; c < n_; ++c) {
      if (!in_base.test(c)) {
        full_base.push_back(c);
      }
    }

    permutation_group::StabChain found(n_, budget, full_base);
    std::uint64_t nodes = 0U;
    std::vector<int> chosen_prefix(base_depth, -1);
    for (std::size_t i = 0U; i < base_depth; ++i) {
      chosen_prefix[i] = base_points[i];
    }

    permutation::Perm leaf_perm(static_cast<std::size_t>(n_), 0);

    auto first_member = [&](auto &&self,
                            std::size_t depth,
                            const SearchState &state) -> bool {
      if (depth >= base_depth) {
        if (static_cast<int>(state.u_cells.size()) != n_) {
          return false;
        }
        for (int j = 0; j < n_; ++j) {
          const int from_coord =
              discrete_base_order[static_cast<std::size_t>(j)];
          const int to_coord =
              state.u_cells[static_cast<std::size_t>(j)].first_bit();
          leaf_perm[static_cast<std::size_t>(from_coord)] = to_coord;
        }
        return preserves_checks(leaf_perm) && preserves_inv_rows(leaf_perm);
      }

      const std::size_t cell_idx = target_cell_idx[depth];
      if (cell_idx >= state.u_cells.size()) {
        return false;
      }
      const Mask256 cell_mask = state.u_cells[cell_idx];
      const Mask256 orbit_reps =
          pointwise_stabilizer_orbit_reps(found, chosen_prefix, depth, cell_mask);

      bool found_any = false;
      for_each_bit256(orbit_reps, [&](int cand) {
        if (found_any) {
          return;
        }
        if (++nodes > max_nodes_) {
          throw permutation_group::BudgetExceeded("node budget exceeded", false);
        }
        budget.spend(static_cast<std::uint64_t>(n_));
        permutation_group::ScopedCharge state_charge(budget);
        state_charge.add(state_entries);
        SearchState next_state = state;
        individualize(next_state, cell_idx, cand);
        std::uint64_t sig = 0ULL;
        refine(next_state, sig);
        if (sig != base_sigs[depth]) {
          return;
        }
        chosen_prefix[depth] = cand;
        if (self(self, depth + 1U, next_state)) {
          found_any = true;
        }
      });
      return found_any;
    };

    for (std::size_t d = base_depth; d-- > 0U;) {
      for (std::size_t i = 0U; i < d; ++i) {
        chosen_prefix[i] = base_points[i];
      }
      const int b_pt = base_points[d];
      const std::size_t cell_idx = target_cell_idx[d];
      const Mask256 cell_mask = base_states[d].u_cells[cell_idx];
      Mask256 tested_orbits;
      tested_orbits.set(b_pt);

      for_each_bit256(cell_mask, [&](int cand) {
        if (cand == b_pt || found.in_orbit(static_cast<int>(d), cand) ||
            tested_orbits.test(cand)) {
          return;
        }
        // Mark the entire orbit of `cand` under the stabilizer of base[0..d)
        // as tested so dead-end orbits are tested at most once.
        mark_stabilizer_orbit(found, d, cand, tested_orbits);

        if (++nodes > max_nodes_) {
          throw permutation_group::BudgetExceeded("node budget exceeded", false);
        }
        budget.spend(static_cast<std::uint64_t>(n_));

        permutation_group::ScopedCharge state_charge(budget);
        state_charge.add(state_entries);
        SearchState branch_state = base_states[d];
        individualize(branch_state, cell_idx, cand);
        std::uint64_t sig = 0ULL;
        refine(branch_state, sig);
        if (sig != base_sigs[d]) {
          return;
        }
        chosen_prefix[d] = cand;
        if (first_member(first_member, d + 1U, branch_state)) {
          found.add_generators({leaf_perm}, budget);
        }
      });
    }

    // The deduplicated copy of the strong generators (its hash index: a node
    // of six words, up to three bucket slots and an index list per generator,
    // and a minimal bucket array), the order's digits and the text, all
    // charged before they are built.
    using permutation_group::entries_for;
    const std::uint64_t gen_count = found.strong_generators().size();
    const auto n = static_cast<std::uint64_t>(n_);
    permutation_group::ScopedCharge output_charge(budget);
    output_charge.add(gen_count * (n + entries_for<permutation::Perm>(1U) +
                                   entries_for<void *>(9U) + entries_for<std::size_t>(1U)) +
                      entries_for<void *>(4U));
    output_charge.add(entries_for<char>(2U * kOrderDigitsBound));
    const std::string order_text = found.order().str();
    output_charge.add(entries_for<char>(
        cayley_output_capacity(static_cast<std::size_t>(n_), gen_count) + order_text.size() + 1U));
    const std::vector<permutation::Perm> gens =
        permutation_group::dedup_nonidentity_perms(found.strong_generators());
    return format_cayley_automorphism_output(
        static_cast<std::size_t>(n_), order_text, gens);
  }

 private:
  // --------------------------------------------------------------------------
  // §3.2. Check-Basis & Invariant-Row Initialization
  // --------------------------------------------------------------------------
  // `max_bytes_` in budget entries (0: unlimited).
  std::uint64_t budget_entries() const {
    return max_bytes_ == 0U ? 0U : std::max<std::uint64_t>(1U, max_bytes_ / sizeof(int));
  }

  void build_check_basis(const std::vector<Mask256> &check_rows) {
    basis_rows_.clear();
    pivot_cols_.clear();
    const std::size_t rank_bound = std::min(check_rows.size(), static_cast<std::size_t>(n_));
    basis_rows_.reserve(rank_bound);
    pivot_cols_.reserve(rank_bound);
    for (Mask256 row : check_rows) {
      for (std::size_t i = 0U; i < basis_rows_.size(); ++i) {
        if (row.test(pivot_cols_[i])) {
          row ^= basis_rows_[i];
        }
      }
      if (!row.empty()) {
        const int piv = row.first_bit();
        for (std::size_t i = 0U; i < basis_rows_.size(); ++i) {
          if (basis_rows_[i].test(piv)) {
            basis_rows_[i] ^= row;
          }
        }
        basis_rows_.push_back(row);
        pivot_cols_.push_back(piv);
      }
    }
    col_vec_.assign(static_cast<std::size_t>(n_), Mask256{});
    for (std::size_t r = 0U; r < basis_rows_.size(); ++r) {
      for_each_bit256(basis_rows_[r], [&](int c) {
        col_vec_[static_cast<std::size_t>(c)].set(static_cast<int>(r));
      });
    }
  }

  void build_invariant_rows(const std::vector<Mask256> &raw_inv_rows) {
    std::vector<Mask256> sorted = raw_inv_rows;
    std::sort(sorted.begin(), sorted.end());
    inv_rows_.clear();
    inv_mult_.clear();
    inv_rows_.reserve(sorted.size());
    inv_mult_.reserve(sorted.size());
    std::size_t i = 0U;
    while (i < sorted.size()) {
      std::size_t j = i + 1U;
      while (j < sorted.size() && sorted[j] == sorted[i]) {
        ++j;
      }
      inv_rows_.push_back(sorted[i]);
      inv_mult_.push_back(static_cast<int>(j - i));
      i = j;
    }
  }

  inline bool in_check_rowspace(Mask256 v) const noexcept {
    for (std::size_t i = 0U; i < basis_rows_.size(); ++i) {
      if (v.test(pivot_cols_[i])) {
        v ^= basis_rows_[i];
      }
    }
    return v.empty();
  }

  inline bool preserves_checks(const permutation::Perm &pi) const noexcept {
    for (const Mask256 &b : basis_rows_) {
      if (!in_check_rowspace(permute_mask256(b, pi))) {
        return false;
      }
    }
    return true;
  }

  inline bool preserves_inv_rows(const permutation::Perm &pi) const noexcept {
    for (std::size_t i = 0U; i < inv_rows_.size(); ++i) {
      const Mask256 img = permute_mask256(inv_rows_[i], pi);
      const auto it = std::lower_bound(inv_rows_.begin(), inv_rows_.end(), img);
      if (it == inv_rows_.end() || !(*it == img)) {
        return false;
      }
      const auto found_idx = static_cast<std::size_t>(it - inv_rows_.begin());
      if (inv_mult_[found_idx] != inv_mult_[i]) {
        return false;
      }
    }
    return true;
  }

  static void individualize(SearchState &state, std::size_t cell_idx, int pt) {
    Mask256 single;
    single.set(pt);
    Mask256 rem = state.u_cells[cell_idx];
    rem.clear(pt);
    state.u_cells[cell_idx] = single;
    state.u_used[cell_idx] = 0U;
    if (!rem.empty()) {
      state.u_cells.insert(
          state.u_cells.begin() + static_cast<std::ptrdiff_t>(cell_idx + 1U),
          rem);
      state.u_used.insert(
          state.u_used.begin() + static_cast<std::ptrdiff_t>(cell_idx + 1U),
          0U);
    }
  }

  static inline void mix_sig(std::uint64_t &sig, std::uint64_t val) noexcept {
    sig = ::splitmix64(sig ^ val);
  }

  static inline void mix_mask(std::uint64_t &sig, const Mask256 &m) noexcept {
    for (std::size_t i = 0U; i < kMaskWords; ++i) {
      mix_sig(sig, m.w[i]);
    }
  }

  // --------------------------------------------------------------------------
  // §3.3. Partition Refinement (Row-vs-Column, Column-vs-Row & Matroid Span)
  // --------------------------------------------------------------------------
  void refine(SearchState &state, std::uint64_t &sig) const {
    sig = ::splitmix64(state.u_cells.size());
    std::array<int, kInProcessExactMaxDegree> deg{};
    auto &v_scratch = v_scratch_;
    auto &next_v_cells = next_v_cells_;
    auto &next_u_cells = next_u_cells_;
    auto &next_u_used = next_u_used_;

    bool changed = true;
    while (changed) {
      changed = false;

      // Step A: Refine V cells by overlap count with each un-used U cell.
      if (!state.v_cells.empty()) {
        for (std::size_t u_idx = 0U; u_idx < state.u_cells.size(); ++u_idx) {
          if (state.u_used[u_idx] != 0U) {
            continue;
          }
          state.u_used[u_idx] = 1U;
          const Mask256 u_mask = state.u_cells[u_idx];
          bool split_any_v = false;
          next_v_cells.clear();
          for (std::size_t v_idx = 0U; v_idx < state.v_cells.size(); ++v_idx) {
            const std::uint32_t b = state.v_cells[v_idx].first;
            const std::uint32_t raw_e = state.v_cells[v_idx].second;
            const std::uint32_t e = raw_e & ~kVUsedBit;
            if (e - b <= 1U) {
              const int ov = inv_rows_[state.v_order[b]].overlap(u_mask);
              mix_sig(sig, (static_cast<std::uint64_t>(u_idx) << 32U) ^
                               static_cast<std::uint64_t>(ov + 1));
              next_v_cells.emplace_back(b, raw_e);
              continue;
            }
            const int first_ov = inv_rows_[state.v_order[b]].overlap(u_mask);
            bool all_same = true;
            for (std::uint32_t k = b + 1U; k < e; ++k) {
              if (inv_rows_[state.v_order[k]].overlap(u_mask) != first_ov) {
                all_same = false;
                break;
              }
            }
            if (all_same) {
              mix_sig(sig, (static_cast<std::uint64_t>(u_idx) << 32U) ^
                               (static_cast<std::uint64_t>(first_ov) << 16U) ^
                               static_cast<std::uint64_t>(e - b));
              next_v_cells.emplace_back(b, raw_e);
              continue;
            }
            split_any_v = true;
            v_scratch.resize(e - b);
            for (std::uint32_t k = b; k < e; ++k) {
              const std::uint32_t r = state.v_order[k];
              v_scratch[k - b] = {inv_rows_[r].overlap(u_mask), r};
            }
            std::sort(v_scratch.begin(), v_scratch.end());
            for (std::uint32_t k = 0U; k < e - b; ++k) {
              state.v_order[b + k] = v_scratch[k].second;
            }
            std::uint32_t sb = b;
            while (sb < e) {
              std::uint32_t se = sb + 1U;
              const int ov = v_scratch[sb - b].first;
              while (se < e && v_scratch[se - b].first == ov) {
                ++se;
              }
              mix_sig(sig, (static_cast<std::uint64_t>(u_idx) << 32U) ^
                               (static_cast<std::uint64_t>(ov) << 16U) ^
                               static_cast<std::uint64_t>(se - sb));
              next_v_cells.emplace_back(sb, se);
              sb = se;
            }
          }
          if (split_any_v) {
            state.v_cells.swap(next_v_cells);
            changed = true;
          }
        }
      }

      // Step B: Refine U cells by coordinate degree in each un-used V cell.
      if (static_cast<int>(state.u_cells.size()) < n_ && !state.v_cells.empty()) {
        for (std::size_t v_idx = 0U; v_idx < state.v_cells.size(); ++v_idx) {
          if (static_cast<int>(state.u_cells.size()) == n_) {
            break;
          }
          if ((state.v_cells[v_idx].second & kVUsedBit) != 0U) {
            continue;
          }
          state.v_cells[v_idx].second |= kVUsedBit;
          const std::uint32_t b = state.v_cells[v_idx].first;
          const std::uint32_t e = state.v_cells[v_idx].second & ~kVUsedBit;
          std::fill_n(deg.begin(), static_cast<std::size_t>(n_), 0);
          for (std::uint32_t k = b; k < e; ++k) {
            for_each_bit256(inv_rows_[state.v_order[k]], [&](int c) {
              deg[static_cast<std::size_t>(c)] += 1;
            });
          }
          bool split_any_u = false;
          next_u_cells.clear();
          next_u_used.clear();
          for (std::size_t u_idx = 0U; u_idx < state.u_cells.size(); ++u_idx) {
            const Mask256 cell = state.u_cells[u_idx];
            const int first_c = cell.first_bit();
            const int first_deg = deg[static_cast<std::size_t>(first_c)];
            if (cell.popcount() <= 1) {
              mix_sig(sig, (static_cast<std::uint64_t>(v_idx) << 32U) ^
                               static_cast<std::uint64_t>(first_deg + 1));
              next_u_cells.push_back(cell);
              next_u_used.push_back(state.u_used[u_idx]);
              continue;
            }
            bool all_same = true;
            for_each_bit256(cell, [&](int c) {
              if (deg[static_cast<std::size_t>(c)] != first_deg) {
                all_same = false;
              }
            });
            if (all_same) {
              mix_sig(sig, (static_cast<std::uint64_t>(v_idx) << 32U) ^
                               (static_cast<std::uint64_t>(first_deg) << 8U) ^
                               static_cast<std::uint64_t>(cell.popcount()));
              next_u_cells.push_back(cell);
              next_u_used.push_back(state.u_used[u_idx]);
              continue;
            }
            split_any_u = true;
            std::array<std::pair<int, int>, kInProcessExactMaxDegree> pts{};
            std::size_t pt_count = 0U;
            for_each_bit256(cell, [&](int c) {
              pts[pt_count++] = {deg[static_cast<std::size_t>(c)], c};
            });
            std::sort(pts.begin(), pts.begin() + pt_count);
            std::size_t sb = 0U;
            while (sb < pt_count) {
              std::size_t se = sb + 1U;
              const int d_val = pts[sb].first;
              Mask256 sub;
              sub.set(pts[sb].second);
              while (se < pt_count && pts[se].first == d_val) {
                sub.set(pts[se].second);
                ++se;
              }
              mix_sig(sig, (static_cast<std::uint64_t>(v_idx) << 32U) ^
                               (static_cast<std::uint64_t>(d_val) << 8U) ^
                               static_cast<std::uint64_t>(se - sb));
              next_u_cells.push_back(sub);
              next_u_used.push_back(0U);
              sb = se;
            }
          }
          if (split_any_u) {
            state.u_cells.swap(next_u_cells);
            state.u_used.swap(next_u_used);
            changed = true;
          }
        }
      }

      // Step C: Column-matroid linear-span refinement from singleton U cells.
      if (!basis_rows_.empty()) {
        std::size_t singleton_count = 0U;
        for (const Mask256 &cell : state.u_cells) {
          if (cell.popcount() == 1) {
            ++singleton_count;
          }
        }
        if (singleton_count > state.singleton_checked) {
          state.singleton_checked = singleton_count;
          std::array<Mask256, kInProcessExactMaxDegree> col_basis{};
          std::array<Mask256, kInProcessExactMaxDegree> col_comb{};
          std::array<int, kInProcessExactMaxDegree> col_piv{};
          std::size_t s = 0U;

          for (std::size_t u_idx = 0U; u_idx < state.u_cells.size(); ++u_idx) {
            if (state.u_cells[u_idx].popcount() != 1) {
              continue;
            }
            const int x = state.u_cells[u_idx].first_bit();
            Mask256 v = col_vec_[static_cast<std::size_t>(x)];
            Mask256 comb{};
            for (std::size_t a = 0U; a < s; ++a) {
              if (v.test(col_piv[a])) {
                v ^= col_basis[a];
                comb ^= col_comb[a];
              }
            }
            if (v.empty()) {
              mix_sig(sig, (static_cast<std::uint64_t>(u_idx) << 16U) ^ 1ULL);
              mix_mask(sig, comb);
            } else {
              mix_sig(sig, (static_cast<std::uint64_t>(u_idx) << 16U) ^ 2ULL);
              const int piv = v.first_bit();
              comb.set(static_cast<int>(s));
              for (std::size_t a = 0U; a < s; ++a) {
                if (col_basis[a].test(piv)) {
                  col_basis[a] ^= v;
                  col_comb[a] ^= comb;
                }
              }
              col_basis[s] = v;
              col_comb[s] = comb;
              col_piv[s] = piv;
              ++s;
            }
          }

          if (s > 0U && static_cast<int>(state.u_cells.size()) < n_) {
            bool split_any_u = false;
            next_u_cells.clear();
            next_u_used.clear();
            struct SpanKey {
              bool in_span = false;
              Mask256 coord{};
              bool operator==(const SpanKey &o) const noexcept {
                return in_span == o.in_span && coord == o.coord;
              }
              bool operator<(const SpanKey &o) const noexcept {
                if (in_span != o.in_span) {
                  return in_span < o.in_span;
                }
                return coord < o.coord;
              }
            };
            auto compute_key = [&](int c) noexcept -> SpanKey {
              Mask256 v = col_vec_[static_cast<std::size_t>(c)];
              Mask256 comb{};
              for (std::size_t a = 0U; a < s; ++a) {
                if (v.test(col_piv[a])) {
                  v ^= col_basis[a];
                  comb ^= col_comb[a];
                }
              }
              if (v.empty()) {
                return SpanKey{true, comb};
              }
              return SpanKey{false, Mask256{}};
            };

            for (std::size_t u_idx = 0U; u_idx < state.u_cells.size(); ++u_idx) {
              const Mask256 cell = state.u_cells[u_idx];
              if (cell.popcount() <= 1) {
                next_u_cells.push_back(cell);
                next_u_used.push_back(state.u_used[u_idx]);
                continue;
              }
              const int first_c = cell.first_bit();
              const SpanKey first_key = compute_key(first_c);
              bool all_same = true;
              for_each_bit256(cell, [&](int c) {
                if (!(compute_key(c) == first_key)) {
                  all_same = false;
                }
              });
              if (all_same) {
                mix_sig(sig, first_key.in_span ? 10ULL : 20ULL);
                mix_mask(sig, first_key.coord);
                next_u_cells.push_back(cell);
                next_u_used.push_back(state.u_used[u_idx]);
                continue;
              }
              split_any_u = true;
              std::array<std::pair<SpanKey, int>, kInProcessExactMaxDegree> pts{};
              std::size_t pt_count = 0U;
              for_each_bit256(cell, [&](int c) {
                pts[pt_count++] = {compute_key(c), c};
              });
              std::sort(pts.begin(), pts.begin() + pt_count);
              std::size_t sb = 0U;
              while (sb < pt_count) {
                std::size_t se = sb + 1U;
                const SpanKey &k_val = pts[sb].first;
                Mask256 sub;
                sub.set(pts[sb].second);
                while (se < pt_count && pts[se].first == k_val) {
                  sub.set(pts[se].second);
                  ++se;
                }
                mix_sig(sig, (k_val.in_span ? 100ULL : 200ULL) ^
                                 static_cast<std::uint64_t>(se - sb));
                mix_mask(sig, k_val.coord);
                next_u_cells.push_back(sub);
                next_u_used.push_back(0U);
                sb = se;
              }
            }
            if (split_any_u) {
              state.u_cells.swap(next_u_cells);
              state.u_used.swap(next_u_used);
              changed = true;
            }
          }
        }
      }
    }

    mix_sig(sig, state.u_cells.size());
    for (const Mask256 &cell : state.u_cells) {
      mix_sig(sig, static_cast<std::uint64_t>(cell.popcount()));
    }
    mix_sig(sig, state.v_cells.size());
    for (const auto &[b, raw_e] : state.v_cells) {
      mix_sig(sig, static_cast<std::uint64_t>((raw_e & ~kVUsedBit) - b));
    }
  }

  // --------------------------------------------------------------------------
  // §3.4. Stabilizer-Chain Orbit Pruning Helpers
  // --------------------------------------------------------------------------
  static void mark_stabilizer_orbit(
      const permutation_group::StabChain &found,
      std::size_t level,
      int start_pt,
      Mask256 &visited) {
    const auto &gens = found.strong_generators();
    const auto &levels = found.strong_generator_levels();
    if (gens.empty()) {
      visited.set(start_pt);
      return;
    }
    std::array<int, kInProcessExactMaxDegree> queue{};
    std::size_t head = 0U;
    std::size_t tail = 0U;
    visited.set(start_pt);
    queue[tail++] = start_pt;
    while (head < tail) {
      const int u = queue[head++];
      for (std::size_t s = 0U; s < gens.size(); ++s) {
        if (levels[s] < static_cast<int>(level)) {
          continue;
        }
        const int img = gens[s][static_cast<std::size_t>(u)];
        if (!visited.test(img)) {
          visited.set(img);
          queue[tail++] = img;
        }
      }
    }
  }

  static Mask256 pointwise_stabilizer_orbit_reps(
      const permutation_group::StabChain &found,
      const std::vector<int> &chosen_prefix,
      std::size_t depth,
      const Mask256 &cell_mask) {
    const auto &all_gens = found.strong_generators();
    if (all_gens.empty() || cell_mask.popcount() <= 1) {
      return cell_mask;
    }
    std::vector<const permutation::Perm *> fixing_gens;
    for (const auto &g : all_gens) {
      bool fixes_all = true;
      for (std::size_t i = 0U; i < depth; ++i) {
        const int pt = chosen_prefix[i];
        if (g[static_cast<std::size_t>(pt)] != pt) {
          fixes_all = false;
          break;
        }
      }
      if (fixes_all) {
        fixing_gens.push_back(&g);
      }
    }
    if (fixing_gens.empty()) {
      return cell_mask;
    }
    Mask256 reps;
    Mask256 visited;
    std::array<int, kInProcessExactMaxDegree> queue{};
    for_each_bit256(cell_mask, [&](int pt) {
      if (visited.test(pt)) {
        return;
      }
      reps.set(pt);
      visited.set(pt);
      std::size_t head = 0U;
      std::size_t tail = 0U;
      queue[tail++] = pt;
      while (head < tail) {
        const int u = queue[head++];
        for (const auto *g : fixing_gens) {
          const int img = (*g)[static_cast<std::size_t>(u)];
          if (cell_mask.test(img) && !visited.test(img)) {
            visited.set(img);
            queue[tail++] = img;
          }
        }
      }
    });
    return reps;
  }

  // Budget entries of the rows and refinement scratch the solver keeps, and of
  // the search's per-run vectors, at their largest.
  std::uint64_t fixed_storage_entries() const {
    using permutation_group::entries_for;
    const auto n = static_cast<std::uint64_t>(n_);
    const auto m = static_cast<std::uint64_t>(inv_rows_.size());
    return entries_for<Mask256>(basis_rows_.capacity() + col_vec_.capacity() + inv_rows_.capacity()) +
           entries_for<int>(pivot_cols_.capacity() + inv_mult_.capacity()) +
           entries_for<std::pair<int, std::uint32_t>>(2U * m) +
           entries_for<std::pair<std::uint32_t, std::uint32_t>>(2U * m) +
           entries_for<Mask256>(2U * n) + entries_for<std::uint8_t>(2U * n) +
           // full_base, chosen_prefix, discrete_base_order and leaf_perm.
           4U * n;
  }

  // Budget entries of one search state at its largest.
  std::uint64_t search_state_entries() const {
    using permutation_group::entries_for;
    const auto n = static_cast<std::uint64_t>(n_);
    const auto m = static_cast<std::uint64_t>(inv_rows_.size());
    return entries_for<SearchState>(1U) + entries_for<Mask256>(2U * n) +
           entries_for<std::uint8_t>(2U * n) +
           entries_for<std::pair<std::uint32_t, std::uint32_t>>(2U * m) +
           entries_for<std::uint32_t>(m);
  }

  int n_ = 0;
  double timeout_sec_ = 0.0;
  std::uint64_t max_nodes_ = kInProcessDefaultMaxNodes;
  std::uint64_t max_bytes_ = 0U;
  std::vector<Mask256> basis_rows_;
  std::vector<int> pivot_cols_;
  std::vector<Mask256> col_vec_;
  std::vector<Mask256> inv_rows_;
  std::vector<int> inv_mult_;
  mutable std::vector<std::pair<int, std::uint32_t>> v_scratch_;
  mutable std::vector<std::pair<std::uint32_t, std::uint32_t>> next_v_cells_;
  mutable std::vector<Mask256> next_u_cells_;
  mutable std::vector<std::uint8_t> next_u_used_;
};

}  // namespace in_process_desauto
