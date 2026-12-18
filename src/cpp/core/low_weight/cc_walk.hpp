// GE update mode, the CC1 walk and the tb-grouped column regroup.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../algebra/packed_block_support.hpp"
#include "../algebra/simd/cpu_features.hpp"
#include "packed_matrix.hpp"
#include "packed_weight.hpp"
#include "rng.hpp"

namespace low_weight {

#if defined(AUTKIT_SIMD_HAS_FAST_BMI2)
AUTKIT_BMI2_TARGET static inline std::size_t select_nth_set_bit64_bmi2(
    std::uint64_t mask, std::size_t n) noexcept {
  return static_cast<std::size_t>(
      __builtin_ctzll(_pdep_u64(1ULL << n, mask)));
}
#endif

// Return the 0-based bit position (0..63) of the `n`-th set bit (0-indexed)
// in `mask`. Precondition: `n < __builtin_popcountll(mask)`.
static inline std::size_t select_nth_set_bit64(std::uint64_t mask,
                                               std::size_t n) noexcept {
#if defined(AUTKIT_SIMD_FAST_BMI2_BUILD)
  return select_nth_set_bit64_bmi2(mask, n);
#else
#if defined(AUTKIT_SIMD_FAST_BMI2_RUNTIME)
  if (n > 4U && autkit_simd::cpu_has_fast_bmi2()) {
    return select_nth_set_bit64_bmi2(mask, n);
  }
#endif
  for (std::size_t k = 0U; k < n; ++k) {
    mask &= (mask - 1ULL);
  }
  return static_cast<std::size_t>(__builtin_ctzll(mask));
#endif
}

enum class GeUpdateMode : std::uint8_t {
  Uniform = 0,
  CanteautChabaud = 1,
};

// Independent CC walks per search. The count is fixed, independent of the
// host and `threads`, so a seeded search finds the same rows everywhere; the
// worker threads share the walks out between them.
inline constexpr int kCcWalkCount = 16;

// On block layouts one walk step in this many, drawn at random, is a single-column exchange instead of a qubit
// move. Qubit moves keep every pivot qubit's two pivots together, which makes light words rows often but confines
// the walk to the information sets a qubit-grouped elimination reaches: on a CSS code whose X and Z checks span one
// code, no product X(u)Z(v) with u != v is ever a row there. A column exchange breaks a pair, so with both moves the
// walk can reach every information set and every word a single systematic row can be, while fifteen steps in
// sixteen are still qubit moves. The rate is fixed, the same for every code; it is not fitted to any benchmark.
inline constexpr std::size_t kCcColumnStepOneIn = 16U;

// Shared Canteaut–Chabaud incremental information-set walk over a packed
// Matrix in systematic (fully reduced) form. One step swaps a random free
// column into the pivot set with an O(rank * words) patch; `changed_rows`
// lists the rows whose content changed so callers can re-harvest only those.
// This is the single shared implementation used by random-GE and the optional
// Stern walk. Both make qubit moves on block layouts; only the rigorous Stern
// sampler initialises it without blocks, so it keeps column moves.
//
// When `B.rows <= 64`, column-holder masks are reconstructed in O(popcount)
// word-parallel operations from `base_col_masks` and `t_col`/`t_row` without
// scanning `B.data`, across both flat (`tb = 1`) and qubit (`tb > 1`) moves.
//
// With `tb = 2` (`[X|Z]`) or tripled `tb = 3` (`[X|Z|X+Z]`) blocks, a step
// moves whole coordinates (qubits): a full elimination over a tb-grouped column
// order puts at most two pivots on each pivot qubit, and a low-weight word must
// then avoid every pivot qubit. A step enters a column of a qubit holding fewer
// than two pivots and, when that qubit was empty and the leaving qubit held
// two, moves the leaving qubit's other pivot across too. Single pivots, which
// an odd rank or a column exchange leaves, move and merge the same way. One step
// in kCcColumnStepOneIn is a single-column exchange (see there).
struct alignas(128) CcWalk {
  Matrix B;                                  // systematic-form rows
  std::vector<int> pivot_col;                // per row; -1 for dependent rows
  std::vector<int> free_cols;                // sampleable free cols (nonzero only)
  std::vector<int> free_pos;                 // col -> index in free_cols, or -1
  std::vector<std::uint8_t> is_pivot;        // col -> currently a pivot
  std::vector<std::uint64_t> free_col_bits;  // bit c == 1 iff !is_pivot[c] (c < columns)
  std::vector<std::uint8_t> col_nonzero;     // rowspace-invariant column support
  std::vector<std::uint32_t> changed_rows;   // rows updated by the last step
  std::vector<std::uint64_t> base_col_masks; // col -> 64-bit row mask of initial RREF (when r <= 64)
  std::array<std::uint64_t, 64> t_col{};     // column b of T in bits [0..r)
  std::array<std::uint64_t, 64> t_row{};     // row i of T in bits [0..r)
  std::vector<std::uint32_t> holders;        // scratch: filtered leaving-row candidates
  std::vector<std::uint32_t> all_holders;    // scratch: all rows holding column f (r > 64)
  std::vector<std::uint8_t> qubit_pivots;    // coordinate -> pivots it holds (0..2)
  std::vector<int> q_row0;                   // coordinate -> first pivot row, or -1
  std::vector<int> q_row1;                   // coordinate -> second pivot row, or -1
  std::size_t columns = 0U;
  std::size_t qubits = 0U;                   // coordinates when qubit_moves is active
  bool qubit_moves = false;
  std::uint64_t swaps_since_init = 0U;
  // Completed init() calls: the walk's window number for windowed hit counting.
  std::uint32_t inits = 0U;
  bool initialized = false;

  template <class Expired>
  [[nodiscard]] bool init(const Matrix &basis, const std::vector<int> &perm, int tb, Expired &&expired) {
    initialized = false;
    if (expired()) {
      B.rows = 0U;
      B.data.clear();
      pivot_col.clear();
      is_pivot.clear();
      free_col_bits.clear();
      columns = 0U;
      return false;
    }
    B = basis;
    columns = B.cols;
    const std::size_t m = B.rows;
    pivot_col.assign(m, -1);
    is_pivot.assign(columns, 0U);
    std::size_t r = 0U;
    bool stopped = false;
    gf2_rref::PolledStop stop(
        [&]() {
          if (expired()) {
            stopped = true;
          }
          return stopped;
        },
        256U);
    gf2_rref::eliminate(
        gf2_rref::SlabRows{B.data.data(), B.words}, m, B.words, B.cols,
        gf2_rref::PermutedOrder<std::vector<int>>{perm}, 0U,
        [&](long long column) {
          pivot_col[r++] = static_cast<int>(column);
          is_pivot[static_cast<std::size_t>(column)] = 1U;
        },
        stop);
    if (stopped) {
      B.rows = 0U;
      B.data.clear();
      pivot_col.clear();
      is_pivot.clear();
      free_col_bits.clear();
      columns = 0U;
      return false;
    }
    B.rows = r;
    B.data.resize(r * B.words);
    pivot_col.resize(r);
    const bool blocked =
        tb > 1 && columns > 0U && columns % static_cast<std::size_t>(tb) == 0U;
    const std::size_t cand_qubits =
        blocked ? columns / static_cast<std::size_t>(tb) : columns;
    qubit_moves =
        blocked && (tb == 2 || (tb == 3 && rows_are_tripled(B)));
    qubits = qubit_moves ? cand_qubits : columns;

    col_nonzero.assign(columns, 0U);
    if (r > 0U && r <= 64U) {
      base_col_masks.assign(columns, 0ULL);
      for (std::size_t w = 0; w < B.words; ++w) {
        const std::size_t base_c = w << 6U;
        for (std::size_t i = 0; i < r; ++i) {
          std::uint64_t word = B.row(i)[w];
          const std::uint64_t row_bit = 1ULL << i;
          while (word != 0ULL) {
            const unsigned b = static_cast<unsigned>(__builtin_ctzll(word));
            const std::size_t c = base_c + static_cast<std::size_t>(b);
            if (c < B.cols) {
              base_col_masks[c] |= row_bit;
              col_nonzero[c] = 1U;
            }
            word &= (word - 1ULL);
          }
        }
      }
      for (std::size_t i = 0; i < r; ++i) {
        t_col[i] = 1ULL << i;
        t_row[i] = 1ULL << i;
      }
      for (std::size_t i = r; i < 64U; ++i) {
        t_col[i] = 0ULL;
        t_row[i] = 0ULL;
      }
    } else {
      base_col_masks.clear();
      for (std::size_t w = 0; w < B.words; ++w) {
        std::uint64_t x = 0ULL;
        for (std::size_t i = 0; i < r; ++i) {
          x |= B.row(i)[w];
        }
        while (x != 0ULL) {
          const unsigned b = static_cast<unsigned>(__builtin_ctzll(x));
          const std::size_t c = (w << 6U) + static_cast<std::size_t>(b);
          if (c < columns) {
            col_nonzero[c] = 1U;
          }
          x &= (x - 1ULL);
        }
      }
    }
    if (qubit_moves) {
      qubit_pivots.assign(qubits, 0U);
      q_row0.assign(qubits, -1);
      q_row1.assign(qubits, -1);
      for (std::size_t i = 0U; i < r; ++i) {
        const int column = pivot_col[i];
        if (column >= 0) {
          const std::size_t q = static_cast<std::size_t>(column) % qubits;
          qubit_pivots[q] += 1U;
          if (q_row0[q] < 0) {
            q_row0[q] = static_cast<int>(i);
          } else {
            q_row1[q] = static_cast<int>(i);
          }
        }
      }
    } else {
      qubit_pivots.clear();
      q_row0.clear();
      q_row1.clear();
    }
    free_cols.clear();
    free_pos.assign(columns, -1);
    free_col_bits.assign(native_common::packed_word_count(columns), 0ULL);
    for (std::size_t c = 0; c < columns; ++c) {
      if (!is_pivot[c]) {
        free_col_bits[c >> 6U] |= (std::uint64_t{1} << (c & 63U));
        if (col_nonzero[c]) {
          free_pos[c] = static_cast<int>(free_cols.size());
          free_cols.push_back(static_cast<int>(c));
        }
      }
    }
    swaps_since_init = 0U;
    inits += 1U;
    initialized = true;
    return true;
  }

  void init(const Matrix &basis, const std::vector<int> &perm, int tb = 1) {
    (void)init(basis, perm, tb, []() { return false; });
  }

  // One walk step; invokes `row_fn(row_ptr, words)` on every updated row (once,
  // after a qubit step). Returns false when no usable free column exists
  // (caller should fall back to a full re-init).
  template <typename RowFn>
  bool step(Rng &rng, RowFn &&row_fn) {
    if (!initialized || free_cols.empty() || B.rows == 0U) {
      return false;
    }
    if (qubit_moves) {
      changed_rows.clear();
      // A single-column exchange one step in kCcColumnStepOneIn (and whenever no qubit move turns up), a qubit move
      // otherwise (and when the exchange finds no holder).
      const bool column_first = uniform_index(rng, 0U, kCcColumnStepOneIn - 1U) == 0U;
      const bool moved = column_first ? (column_step(rng) || qubit_step(rng)) : (qubit_step(rng) || column_step(rng));
      if (!moved) {
        return false;
      }
      for (const std::uint32_t i : changed_rows) {
        row_fn(B.row(i), B.words);
      }
      return true;
    }
    const std::size_t f = static_cast<std::size_t>(free_cols[uniform_index(rng, 0U, free_cols.size() - 1U)]);
    std::size_t j = 0U;

    if (B.rows <= 64U) {
      const std::uint64_t f_mask = col_holder_mask64(f);
      if (f_mask == 0ULL) {
        changed_rows.clear();
        return false;  // col_nonzero guarantees a holder; defensive
      }
      const auto holder_count =
          static_cast<std::size_t>(__builtin_popcountll(f_mask));
      const std::size_t pick = uniform_index(rng, 0U, holder_count - 1U);
      j = select_nth_set_bit64(f_mask, pick);
      if (pivot_col[j] < 0) {
        return false;  // zero rows hold no bits; defensive
      }

      changed_rows.clear();
      changed_rows.reserve(holder_count - 1U);
      apply_elim_mask64(j, f_mask ^ (1ULL << j));
      const std::size_t words = B.words;
      for (const std::uint32_t i : changed_rows) {
        row_fn(B.row(i), words);
      }
    } else {
      collect_col_holders(f, changed_rows);
      if (changed_rows.empty()) {
        return false;  // col_nonzero guarantees a holder; defensive
      }
      const std::size_t pick = uniform_index(rng, 0U, changed_rows.size() - 1U);
      j = static_cast<std::size_t>(changed_rows[pick]);
      if (pivot_col[j] < 0) {
        return false;  // zero rows hold no bits; defensive
      }

      for (std::size_t k = pick + 1U; k < changed_rows.size(); ++k) {
        changed_rows[k - 1U] = changed_rows[k];
      }
      changed_rows.pop_back();
      apply_elim_holders(j, changed_rows.data(), changed_rows.size());
      const std::size_t words = B.words;
      for (const std::uint32_t i : changed_rows) {
        row_fn(B.row(i), words);
      }
    }
    move_pivot(f, j);
    return true;
  }

  bool step(Rng &rng) {
    return step(rng, [](const std::uint64_t *, std::size_t) {});
  }

 private:
  std::uint64_t col_holder_mask64(std::size_t col) const noexcept {
    std::uint64_t src_mask = base_col_masks[col];
    std::uint64_t mask = 0ULL;
    while (src_mask != 0ULL) {
      const unsigned b = static_cast<unsigned>(__builtin_ctzll(src_mask));
      mask ^= t_col[b];
      src_mask &= (src_mask - 1ULL);
    }
    return mask;
  }

  void collect_col_holders(std::size_t col,
                           std::vector<std::uint32_t> &out) const {
    const std::size_t col_word = col >> 6U;
    const unsigned col_shift = static_cast<unsigned>(col & 63U);
    const std::size_t words = B.words;
    const std::size_t rows = B.rows;
    const std::uint64_t *col_ptr = B.data.data() + col_word;
    out.clear();
    for (std::size_t base_i = 0U; base_i < rows; base_i += 64U) {
      const std::size_t blk_len = std::min<std::size_t>(64U, rows - base_i);
      std::uint64_t block_mask = 0ULL;
      for (std::size_t k = 0U; k < blk_len; ++k) {
        block_mask |= ((col_ptr[(base_i + k) * words] >> col_shift) & 1ULL)
                      << k;
      }
      while (block_mask != 0ULL) {
        const unsigned b = static_cast<unsigned>(__builtin_ctzll(block_mask));
        out.push_back(static_cast<std::uint32_t>(base_i + b));
        block_mask &= (block_mask - 1ULL);
      }
    }
  }

  // A uniform single-column swap, for block layouts when no qubit step is available.
  bool column_step(Rng &rng) {
    const std::size_t f = static_cast<std::size_t>(free_cols[uniform_index(rng, 0U, free_cols.size() - 1U)]);
    if (B.rows <= 64U) {
      const std::uint64_t f_mask = col_holder_mask64(f);
      if (f_mask == 0ULL) {
        return false;
      }
      const auto holder_count =
          static_cast<std::size_t>(__builtin_popcountll(f_mask));
      const std::size_t j = select_nth_set_bit64(
          f_mask, uniform_index(rng, 0U, holder_count - 1U));
      if (pivot_col[j] < 0) {
        return false;
      }
      swap_in_mask64(f, j, f_mask);
      return true;
    }
    collect_col_holders(f, all_holders);
    if (all_holders.empty()) {
      return false;  // col_nonzero guarantees a holder; defensive
    }
    const std::size_t j = static_cast<std::size_t>(
        all_holders[uniform_index(rng, 0U, all_holders.size() - 1U)]);
    if (pivot_col[j] < 0) {
      return false;  // zero rows hold no bits; defensive
    }
    swap_in(f, j, &all_holders);
    return true;
  }

  // Enter a column of a qubit holding fewer than two pivots from a row pivoted
  // on another qubit; when the entering qubit was empty and the leaving one
  // held two, a second swap moves the leaving qubit's other pivot across too.
  bool qubit_step(Rng &rng) {
    const std::size_t blocks = columns / qubits;  // 2 or 3 when qubit_moves
    for (int attempt = 0; attempt < 8; ++attempt) {
      std::size_t f = columns;
      for (int tries = 0; tries < 64 && f == columns; ++tries) {
        const std::size_t column = static_cast<std::size_t>(
            free_cols[uniform_index(rng, 0U, free_cols.size() - 1U)]);
        if (qubit_pivots[column % qubits] < 2U) {
          f = column;
        }
      }
      if (f == columns) {
        return false;
      }
      const std::size_t qubit = f % qubits;
      const bool empty = qubit_pivots[qubit] == 0U;
      std::size_t other_cols[3] = {};
      std::size_t n_other = 0U;
      if (empty) {
        for (std::size_t k = 0U; k < blocks; ++k) {
          const std::size_t g = k * qubits + qubit;
          if (g != f && col_nonzero[g] != 0U) {
            other_cols[n_other++] = g;
          }
        }
      }
      holders.clear();
      std::uint64_t f_mask = 0ULL;
      if (B.rows <= 64U) {
        f_mask = col_holder_mask64(f);
        std::uint64_t rem = f_mask;
        while (rem != 0ULL) {
          const std::size_t i = static_cast<std::size_t>(__builtin_ctzll(rem));
          rem &= (rem - 1ULL);
          if (pivot_col[i] < 0) {
            continue;
          }
          const std::size_t qi = static_cast<std::size_t>(pivot_col[i]) % qubits;
          if (qi == qubit) {
            continue;
          }
          if (empty && qubit_pivots[qi] == 2U) {
            if (n_other == 0U) {
              continue;
            }
            const int partner_idx =
                q_row0[qi] == static_cast<int>(i) ? q_row1[qi] : q_row0[qi];
            const auto j2 = static_cast<std::size_t>(partner_idx);
            const bool f_j2 = ((f_mask >> j2) & 1ULL) != 0ULL;
            const std::uint64_t *row_i = B.row(i);
            const std::uint64_t *row_j2 = B.row(j2);
            bool viable = false;
            for (std::size_t m = 0U; m < n_other; ++m) {
              const std::size_t g = other_cols[m];
              if (get_bit(row_j2, g) != (f_j2 && get_bit(row_i, g))) {
                viable = true;
                break;
              }
            }
            if (!viable) {
              continue;
            }
          }
          holders.push_back(static_cast<std::uint32_t>(i));
        }
      } else {
        collect_col_holders(f, all_holders);
        for (const std::uint32_t row_idx : all_holders) {
          const auto i = static_cast<std::size_t>(row_idx);
          if (pivot_col[i] < 0) {
            continue;
          }
          const std::size_t qi = static_cast<std::size_t>(pivot_col[i]) % qubits;
          if (qi == qubit) {
            continue;
          }
          if (empty && qubit_pivots[qi] == 2U) {
            if (n_other == 0U) {
              continue;
            }
            const int partner_idx =
                q_row0[qi] == static_cast<int>(i) ? q_row1[qi] : q_row0[qi];
            const auto j2 = static_cast<std::size_t>(partner_idx);
            const std::uint64_t *row_i = B.row(i);
            const std::uint64_t *row_j2 = B.row(j2);
            const bool f_j2 = get_bit(row_j2, f);
            bool viable = false;
            for (std::size_t m = 0U; m < n_other; ++m) {
              const std::size_t g = other_cols[m];
              if (get_bit(row_j2, g) != (f_j2 && get_bit(row_i, g))) {
                viable = true;
                break;
              }
            }
            if (!viable) {
              continue;
            }
          }
          holders.push_back(row_idx);
        }
      }
      if (holders.empty()) {
        continue;
      }
      const std::size_t j = static_cast<std::size_t>(
          holders[uniform_index(rng, 0U, holders.size() - 1U)]);
      const std::size_t qj = static_cast<std::size_t>(pivot_col[j]) % qubits;
      const bool follow = empty && qubit_pivots[qj] == 2U;
      const std::size_t j2 =
          follow ? static_cast<std::size_t>(
                       q_row0[qj] == static_cast<int>(j) ? q_row1[qj] : q_row0[qj])
                 : 0U;
      if (B.rows <= 64U) {
        swap_in_mask64(f, j, f_mask);
      } else {
        swap_in(f, j, &all_holders);
      }
      if (follow) {
        std::size_t valid_g[3] = {};
        std::size_t n_valid = 0U;
        for (std::size_t k = 0U; k < blocks; ++k) {
          const std::size_t g = k * qubits + qubit;
          if (free_pos[g] >= 0 && get_bit(B.row(j2), g)) {
            valid_g[n_valid++] = g;
          }
        }
        if (n_valid > 0U) {
          const std::size_t pick_g =
              n_valid == 1U ? valid_g[0]
                            : valid_g[uniform_index(rng, 0U, n_valid - 1U)];
          if (B.rows <= 64U) {
            swap_in_mask64(pick_g, j2, col_holder_mask64(pick_g));
          } else {
            collect_col_holders(pick_g, all_holders);
            swap_in(pick_g, j2, &all_holders);
          }
        }
        // A row changed by both swaps is offered once.
        std::sort(changed_rows.begin(), changed_rows.end());
        changed_rows.erase(
            std::unique(changed_rows.begin(), changed_rows.end()),
            changed_rows.end());
      }
      return true;
    }
    return false;
  }

  void apply_elim_mask64_default(std::size_t j, std::uint64_t elim_mask) {
    const std::uint64_t row_j_t = t_row[j];
    std::uint64_t tr_mask = row_j_t;
    while (tr_mask != 0ULL) {
      const unsigned b = static_cast<unsigned>(__builtin_ctzll(tr_mask));
      t_col[b] ^= elim_mask;
      tr_mask &= (tr_mask - 1ULL);
    }
    const std::uint64_t *row_j = B.row(j);
    const std::size_t words = B.words;
    std::uint64_t rem = elim_mask;
    while (rem != 0ULL) {
      const std::size_t i = static_cast<std::size_t>(__builtin_ctzll(rem));
      rem &= (rem - 1ULL);
      t_row[i] ^= row_j_t;
      xor_words(B.row(i), row_j, words);
      changed_rows.push_back(static_cast<std::uint32_t>(i));
    }
  }

  void apply_elim_holders_default(std::size_t j, const std::uint32_t *indices,
                                  std::size_t count) {
    const std::uint64_t *row_j = B.row(j);
    const std::size_t words = B.words;
    for (std::size_t k = 0U; k < count; ++k) {
      xor_words(B.row(indices[k]), row_j, words);
    }
  }

#if defined(AUTKIT_SIMD_HAS_AVX2)
  AUTKIT_AVX2_TARGET void apply_elim_mask64_avx2(std::size_t j,
                                                 std::uint64_t elim_mask) {
    const std::uint64_t row_j_t = t_row[j];
    if (elim_mask != 0ULL && row_j_t != 0ULL) {
      const __m256i v_elim =
          _mm256_set1_epi64x(static_cast<long long>(elim_mask));
      const __m256i bit_sel = _mm256_setr_epi64x(1, 2, 4, 8);
      std::uint64_t tr_mask = row_j_t;
      for (std::size_t base = 0U; tr_mask != 0ULL; base += 4U, tr_mask >>= 4U) {
        const unsigned nib = static_cast<unsigned>(tr_mask & 0xfULL);
        if (nib != 0U) {
          const __m256i bcast = _mm256_set1_epi64x(static_cast<long long>(nib));
          const __m256i active =
              _mm256_cmpeq_epi64(_mm256_and_si256(bcast, bit_sel), bit_sel);
          const __m256i cur = _mm256_loadu_si256(
              reinterpret_cast<const __m256i *>(t_col.data() + base));
          _mm256_storeu_si256(
              reinterpret_cast<__m256i *>(t_col.data() + base),
              _mm256_xor_si256(cur, _mm256_and_si256(active, v_elim)));
        }
      }
    }
    const std::uint64_t *row_j = B.row(j);
    const std::size_t words = B.words;
    std::uint64_t rem = elim_mask;
    while (rem != 0ULL) {
      const std::size_t i = static_cast<std::size_t>(__builtin_ctzll(rem));
      rem &= (rem - 1ULL);
      t_row[i] ^= row_j_t;
      packed_words::avx2::xor_words(B.row(i), row_j, words);
      changed_rows.push_back(static_cast<std::uint32_t>(i));
    }
  }

  AUTKIT_AVX2_TARGET void apply_elim_holders_avx2(
      std::size_t j, const std::uint32_t *indices, std::size_t count) {
    const std::uint64_t *row_j = B.row(j);
    const std::size_t words = B.words;
    for (std::size_t k = 0U; k < count; ++k) {
      packed_words::avx2::xor_words(B.row(indices[k]), row_j, words);
    }
  }
#endif

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  AUTKIT_AVX512_BWVL_TARGET void apply_elim_mask64_avx512(
      std::size_t j, std::uint64_t elim_mask) {
    const std::uint64_t row_j_t = t_row[j];
    if (elim_mask != 0ULL && row_j_t != 0ULL) {
      const __m512i v_elim =
          _mm512_set1_epi64(static_cast<long long>(elim_mask));
      std::uint64_t tr_mask = row_j_t;
      for (std::size_t base = 0U; tr_mask != 0ULL; base += 8U, tr_mask >>= 8U) {
        const __mmask8 m = static_cast<__mmask8>(tr_mask & 0xffULL);
        if (m != 0U) {
          const __m512i cur = _mm512_loadu_si512(t_col.data() + base);
          _mm512_storeu_si512(t_col.data() + base,
                              _mm512_mask_xor_epi64(cur, m, cur, v_elim));
        }
      }
    }
    const std::uint64_t *row_j = B.row(j);
    const std::size_t words = B.words;
    std::uint64_t rem = elim_mask;
    while (rem != 0ULL) {
      const std::size_t i = static_cast<std::size_t>(__builtin_ctzll(rem));
      rem &= (rem - 1ULL);
      t_row[i] ^= row_j_t;
      packed_words::avx512::xor_words(B.row(i), row_j, words);
      changed_rows.push_back(static_cast<std::uint32_t>(i));
    }
  }

  AUTKIT_AVX512_BWVL_TARGET void apply_elim_holders_avx512(
      std::size_t j, const std::uint32_t *indices, std::size_t count) {
    const std::uint64_t *row_j = B.row(j);
    const std::size_t words = B.words;
    for (std::size_t k = 0U; k < count; ++k) {
      packed_words::avx512::xor_words(B.row(indices[k]), row_j, words);
    }
  }
#endif

  void apply_elim_mask64(std::size_t j, std::uint64_t elim_mask) {
    if (elim_mask == 0ULL) {
      return;
    }
#if !defined(AUTKIT_SIMD_NEON)
#if defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
    apply_elim_mask64_avx512(j, elim_mask);
    return;
#elif defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
    if (autkit_simd::cpu_has_avx512_bwvl()) {
      apply_elim_mask64_avx512(j, elim_mask);
      return;
    }
#endif
#if defined(AUTKIT_SIMD_AVX2_BUILD)
    apply_elim_mask64_avx2(j, elim_mask);
    return;
#elif defined(AUTKIT_SIMD_AVX2_RUNTIME)
    if (autkit_simd::cpu_has_avx2()) {
      apply_elim_mask64_avx2(j, elim_mask);
      return;
    }
#endif
#endif
    apply_elim_mask64_default(j, elim_mask);
  }

  void apply_elim_holders(std::size_t j, const std::uint32_t *indices,
                          std::size_t count) {
    if (count == 0U) {
      return;
    }
#if !defined(AUTKIT_SIMD_NEON) && !defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
#if defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
    if (B.words >= 4U && autkit_simd::cpu_has_avx512_bwvl()) {
      apply_elim_holders_avx512(j, indices, count);
      return;
    }
#endif
#if defined(AUTKIT_SIMD_AVX2_RUNTIME)
    if (B.words >= 2U && autkit_simd::cpu_has_avx2()) {
      apply_elim_holders_avx2(j, indices, count);
      return;
    }
#endif
#endif
    apply_elim_holders_default(j, indices, count);
  }

  void swap_in_mask64(std::size_t f, std::size_t j, std::uint64_t f_mask) {
    apply_elim_mask64(j, f_mask ^ (1ULL << j));
    move_pivot(f, j);
  }

  // Make free column f row j's pivot; rows that held f (all of them in `with_f` when given) absorb row j and are
  // appended to changed_rows.
  void swap_in(std::size_t f, std::size_t j, const std::vector<std::uint32_t> *with_f = nullptr) {
    const std::size_t prev_changed = changed_rows.size();
    if (with_f != nullptr) {
      for (const std::uint32_t i : *with_f) {
        if (i != j) {
          changed_rows.push_back(i);
        }
      }
    } else {
      for (std::size_t i = 0; i < B.rows; ++i) {
        if (i != j && get_bit(B.row(i), f)) {
          changed_rows.push_back(static_cast<std::uint32_t>(i));
        }
      }
    }
    apply_elim_holders(j, changed_rows.data() + prev_changed,
                       changed_rows.size() - prev_changed);
    move_pivot(f, j);
  }

  // f becomes row j's pivot; row j's old pivot re-enters the free set. Other pivot columns are untouched (row j holds 0
  // in each of them).
  void move_pivot(std::size_t f, std::size_t j) {
    const int old_pivot = pivot_col[j];
    const auto old_col = static_cast<std::size_t>(old_pivot);
    pivot_col[j] = static_cast<int>(f);
    is_pivot[f] = 1U;
    is_pivot[old_col] = 0U;
    free_col_bits[f >> 6U] &= ~(std::uint64_t{1} << (f & 63U));
    free_col_bits[old_col >> 6U] |= (std::uint64_t{1} << (old_col & 63U));
    if (qubit_moves) {
      const std::size_t old_q = static_cast<std::size_t>(old_pivot) % qubits;
      const std::size_t new_q = f % qubits;
      qubit_pivots[old_q] -= 1U;
      qubit_pivots[new_q] += 1U;
      if (q_row0[old_q] == static_cast<int>(j)) {
        q_row0[old_q] = q_row1[old_q];
        q_row1[old_q] = -1;
      } else if (q_row1[old_q] == static_cast<int>(j)) {
        q_row1[old_q] = -1;
      }
      if (q_row0[new_q] < 0) {
        q_row0[new_q] = static_cast<int>(j);
      } else if (q_row1[new_q] < 0) {
        q_row1[new_q] = static_cast<int>(j);
      }
    }
    const int f_pos = free_pos[f];
    const int last_col = free_cols.back();
    free_cols[static_cast<std::size_t>(f_pos)] = last_col;
    free_pos[static_cast<std::size_t>(last_col)] = f_pos;
    free_cols.pop_back();
    free_pos[f] = -1;
    free_pos[static_cast<std::size_t>(old_pivot)] = static_cast<int>(free_cols.size());
    free_cols.push_back(old_pivot);
    // The restart intervals count pivot swaps: a two-pivot qubit move counts twice.
    swaps_since_init += 1U;
  }
};

static inline void regroup_permutation_by_tb_inplace_scratch(
    std::vector<int> &perm,
    int tb,
    std::vector<int> &scratch_out,
    std::vector<int> &scratch_counts,
    std::vector<int> &scratch_offsets) {
  if (tb == 1 || perm.empty()) {
    return;
  }
  // Callers pass a shuffled identity of a degree divisible by tb (checked
  // where the search is admitted), so the input is a permutation.
  const std::size_t n = perm.size();
  const std::size_t tb_sz = static_cast<std::size_t>(tb);
  assert(tb > 1 && n % tb_sz == 0U);
  const std::size_t nB = n / tb_sz;
  if (scratch_counts.size() != nB) {
    scratch_counts.assign(nB, 0);
  } else {
    std::fill(scratch_counts.begin(), scratch_counts.end(), 0);
  }
  if (scratch_offsets.size() != nB) {
    scratch_offsets.resize(nB);
  }
  if (scratch_out.size() != n) {
    scratch_out.resize(n);
  }
  // Every coordinate class holds exactly tb labels, so the first-seen class
  // ordinal gives its final fixed-width output block: grouping is one pass.
  const std::size_t two_nB = 2U * nB;
  std::size_t outer_count = 0U;
  for (int v : perm) {
    assert(v >= 0 && static_cast<std::size_t>(v) < n);
    const auto uv = static_cast<std::size_t>(v);
    const std::size_t cls =
        tb_sz == 3U ? (uv >= two_nB ? uv - two_nB : (uv >= nB ? uv - nB : uv))
                    : (tb_sz == 2U ? (uv >= nB ? uv - nB : uv) : (uv % nB));
    if (scratch_counts[cls] == 0) {
      scratch_offsets[cls] = static_cast<int>(outer_count * tb_sz);
      ++outer_count;
    }
    const int fill = scratch_counts[cls]++;
    assert(fill < tb);
    scratch_out[static_cast<std::size_t>(scratch_offsets[cls] + fill)] = v;
  }
  assert(outer_count == nB);
  perm.swap(scratch_out);
}

}  // namespace low_weight
