// automorphism_actions.hpp
// Convert automorphism permutations into exact physical and logical Clifford
// actions (Us = E P E^-1, local Cliffords + SWAPs, Pauli correction, signed
// stabilizer/logical checks) on a packed uint64 representation.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../low_weight/packed_matrix.hpp"
#include "../low_weight/packed_weight.hpp"

namespace automorphism_actions {

using Row = std::vector<std::uint8_t>;
using Matrix = std::vector<Row>;
using IntRow = std::vector<int>;
using IntMatrix = std::vector<IntRow>;
using low_weight::get_bit;
using low_weight::set_bit;
using low_weight::xor_words;
using low_weight::xor_words_into;
using low_weight::popcount_words;
using low_weight::zero_words;


// -------------------------------------------------------------------------
// Packed GF(2) representations.
//
// PackedSymp: symplectic rows over `n` qubits (width 2n).  The X-half and the
// Z-half of every row are packed independently (each n bits, wn = ceil(n/64)
// words), so the half-boundary is word-aligned for ANY n.  Row r occupies the
// contiguous 2*wn word block `[x-half | z-half]`.  Column j maps to X-half bit
// j (j<n) or Z-half bit j-n (j>=n).  Bit order is LSB-first per word, matching
// `.bmat` transport and `packed_matrix.hpp`.
//
// PackedBits: plain packed rows (column c -> word c>>6, bit c&63), used for the
// 3n-wide E / EInv work.
// -------------------------------------------------------------------------
struct PackedSymp {
  std::size_t rows = 0;
  std::size_t n = 0;
  std::size_t wn = 0;
  std::vector<std::uint64_t> w;

  void init(std::size_t r, std::size_t nn) {
    rows = r;
    n = nn;
    wn = (nn + 63U) / 64U;
    w.assign(r * 2U * wn, 0ULL);
  }
  std::uint64_t *row(std::size_t r) { return w.data() + r * 2U * wn; }
  const std::uint64_t *row(std::size_t r) const { return w.data() + r * 2U * wn; }
  std::uint64_t *x(std::size_t r) { return w.data() + r * 2U * wn; }
  const std::uint64_t *x(std::size_t r) const { return w.data() + r * 2U * wn; }
  std::uint64_t *z(std::size_t r) { return w.data() + r * 2U * wn + wn; }
  const std::uint64_t *z(std::size_t r) const { return w.data() + r * 2U * wn + wn; }
};

struct PackedBits {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t words = 0;
  std::vector<std::uint64_t> w;

  void init(std::size_t r, std::size_t c) {
    rows = r;
    cols = c;
    words = (c + 63U) / 64U;
    w.assign(r * words, 0ULL);
  }
  std::uint64_t *row(std::size_t r) { return w.data() + r * words; }
  const std::uint64_t *row(std::size_t r) const { return w.data() + r * words; }
};

inline bool symp_get(const PackedSymp &M, std::size_t r, std::size_t col) {
  return col < M.n ? get_bit(M.x(r), col) : get_bit(M.z(r), col - M.n);
}
inline void symp_set(PackedSymp &M, std::size_t r, std::size_t col) {
  if (col < M.n) {
    set_bit(M.x(r), col);
  } else {
    set_bit(M.z(r), col - M.n);
  }
}

inline int popcount_and(const std::uint64_t *a, const std::uint64_t *b, std::size_t words) {
  return packed_popcount::and_popcount_words(a, b, words);
}

// Copy `count` bits from src[src_off..] into dst[dst_off..].  Fast path when
// both offsets are 64-aligned (the common n%64==0 case); otherwise per-bit.
inline void copy_bit_range(std::uint64_t *dst, std::size_t dst_off, const std::uint64_t *src,
                                  std::size_t src_off, std::size_t count) {
  if (((dst_off & 63U) == 0U) && ((src_off & 63U) == 0U)) {
    const std::size_t dw = dst_off >> 6U;
    const std::size_t sw = src_off >> 6U;
    const std::size_t full = count >> 6U;
    for (std::size_t k = 0; k < full; ++k) {
      dst[dw + k] |= src[sw + k];
    }
    const std::size_t rem = count & 63U;
    if (rem != 0U) {
      dst[dw + full] |= (src[sw + full] & ((1ULL << rem) - 1ULL));
    }
    return;
  }
  for (std::size_t k = 0; k < count; ++k) {
    if (get_bit(src, src_off + k)) {
      set_bit(dst, dst_off + k);
    }
  }
}

inline PackedSymp pack_symp(const Matrix &M, std::size_t n) {
  PackedSymp P;
  P.init(M.size(), n);
  for (std::size_t r = 0; r < M.size(); ++r) {
    const Row &src = M[r];
    std::uint64_t *xr = P.x(r);
    std::uint64_t *zr = P.z(r);
    for (std::size_t j = 0; j < n; ++j) {
      if (src[j]) {
        set_bit(xr, j);
      }
      if (src[n + j]) {
        set_bit(zr, j);
      }
    }
  }
  return P;
}

inline PackedBits pack_bits(const Matrix &M) {
  const std::size_t rows = M.size();
  const std::size_t cols = M.empty() ? 0U : M.front().size();
  PackedBits P;
  P.init(rows, cols);
  for (std::size_t r = 0; r < rows; ++r) {
    std::uint64_t *dst = P.row(r);
    const Row &src = M[r];
    for (std::size_t c = 0; c < cols; ++c) {
      if (src[c]) {
        set_bit(dst, c);
      }
    }
  }
  return P;
}

struct GeneratorSummary {
  int index = 0;
  std::vector<int> qubit_permutation;
  std::vector<std::string> single_qubit_cliffords;
  PackedSymp us;
  bool us_is_symplectic = false;
  PackedSymp uact;
  PackedSymp up;  // single row [x|z]
  bool mapped_stabilizers_sign_ok = false;
  bool mapped_logicals_sign_ok = false;
};

// out = A * B over GF(2), row method: dst row i = XOR of B rows selected by the
// set bits of A row i.  A and B are symplectic-packed; A.n columns index B's
// 2*A.n rows (X-half bits -> rows [0,n), Z-half bits -> rows [n,2n)).
inline void packed_matmul_symp(const PackedSymp &A, const PackedSymp &B, PackedSymp &out) {
  out.init(A.rows, B.n);
  const std::size_t brow_words = 2U * B.wn;
  for (std::size_t i = 0; i < A.rows; ++i) {
    std::uint64_t *dst = out.row(i);
    const std::uint64_t *ax = A.x(i);
    for (std::size_t wd = 0; wd < A.wn; ++wd) {
      std::uint64_t word = ax[wd];
      while (word != 0ULL) {
        const std::size_t t = (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
        xor_words(dst, B.row(t), brow_words);
        word &= (word - 1ULL);
      }
    }
    const std::uint64_t *az = A.z(i);
    for (std::size_t wd = 0; wd < A.wn; ++wd) {
      std::uint64_t word = az[wd];
      while (word != 0ULL) {
        const std::size_t t = A.n + (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
        xor_words(dst, B.row(t), brow_words);
        word &= (word - 1ULL);
      }
    }
  }
}

inline std::vector<int> pauli_default_phases(const PackedSymp &S) {
  std::vector<int> out(S.rows, 0);
  for (std::size_t i = 0; i < S.rows; ++i) {
    out[i] = popcount_and(S.x(i), S.z(i), S.wn) & 3;
  }
  return out;
}

// Product phase of the Pauli rows of S selected by `sel` (a 2n-bit row given as
// its X-half `sx` and Z-half `sz`, wn words each).  Accumulation order is
// ascending selected-index i (X-half bits 0..n-1, then Z-half bits n..2n-1);
// the tracked phase depends on this order.  `scratch`
// is a caller-owned 2*wn word buffer.
inline int pauli_prod_phase(const PackedSymp &S, const std::vector<int> &p, const std::uint64_t *sx,
                            const std::uint64_t *sz, std::vector<std::uint64_t> &scratch) {
  const std::size_t wn = S.wn;
  zero_words(scratch.data(), 2U * wn);
  std::uint64_t *xzx = scratch.data();
  std::uint64_t *xzz = scratch.data() + wn;
  int phase = 0;
  for (std::size_t wd = 0; wd < wn; ++wd) {
    std::uint64_t word = sx[wd];
    while (word != 0ULL) {
      const std::size_t i = (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
      const int cross = packed_words::dot_parity_words(xzz, S.x(i), wn);
      phase += p[i] + 2 * cross;
      xor_words(xzx, S.x(i), wn);
      xor_words(xzz, S.z(i), wn);
      word &= (word - 1ULL);
    }
  }
  for (std::size_t wd = 0; wd < wn; ++wd) {
    std::uint64_t word = sz[wd];
    while (word != 0ULL) {
      const std::size_t i = S.n + (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
      const int cross = packed_words::dot_parity_words(xzz, S.x(i), wn);
      phase += p[i] + 2 * cross;
      xor_words(xzx, S.x(i), wn);
      xor_words(xzz, S.z(i), wn);
      word &= (word - 1ULL);
    }
  }
  return ((phase % 4) + 4) % 4;
}

inline PackedSymp sym_inverse(const PackedSymp &S) {
  const std::size_t n2 = S.rows;
  const std::size_t n = S.n;
  if ((n2 % 2U) != 0U || n2 != 2U * n) {
    throw std::runtime_error("sym_inverse expects square 2n x 2n matrix");
  }
  PackedSymp out;
  out.init(n2, n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      if (symp_get(S, n + j, n + i)) {
        symp_set(out, i, j);
      }
      if (symp_get(S, j, n + i)) {
        symp_set(out, i, n + j);
      }
      if (symp_get(S, n + j, i)) {
        symp_set(out, n + i, j);
      }
      if (symp_get(S, j, i)) {
        symp_set(out, n + i, n + j);
      }
    }
  }
  return out;
}

// Returns whether S (2n x 2n) is symplectic: S^T * Omega * S == Omega.
// M = S^T (Omega S): M[i] = XOR over t with S[t][i]=1 of (Omega S)[t] where
// (Omega S)[t] is S with row-halves swapped (row t -> row t+-n).  Compared row
// by row against Omega.  Uses a column->rows adjacency so cost scales with
// nnz(S) (<= ~2 per row for a genuine local-Clifford x permutation).
inline bool is_symplectic(const PackedSymp &S) {
  const std::size_t n = S.n;
  const std::size_t n2 = 2U * n;
  const std::size_t wn = S.wn;
  if (S.rows != n2) {
    return false;
  }
  std::vector<std::vector<std::uint32_t>> col_rows(n2);
  for (std::size_t t = 0; t < n2; ++t) {
    const std::uint64_t *xr = S.x(t);
    for (std::size_t wd = 0; wd < wn; ++wd) {
      std::uint64_t word = xr[wd];
      while (word != 0ULL) {
        const std::size_t c = (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
        col_rows[c].push_back(static_cast<std::uint32_t>(t));
        word &= (word - 1ULL);
      }
    }
    const std::uint64_t *zr = S.z(t);
    for (std::size_t wd = 0; wd < wn; ++wd) {
      std::uint64_t word = zr[wd];
      while (word != 0ULL) {
        const std::size_t c = n + (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
        col_rows[c].push_back(static_cast<std::uint32_t>(t));
        word &= (word - 1ULL);
      }
    }
  }
  std::vector<std::uint64_t> m(2U * wn, 0ULL);
  std::uint64_t *mx = m.data();
  std::uint64_t *mz = m.data() + wn;
  for (std::size_t i = 0; i < n2; ++i) {
    zero_words(m.data(), 2U * wn);
    for (std::uint32_t t : col_rows[i]) {
      const std::size_t st = (t < n) ? (t + n) : (t - n);
      xor_words(m.data(), S.row(st), 2U * wn);
    }
    // Compare m against Omega row i: i<n -> only Z-half bit i; else only X-half
    // bit i-n.
    const std::uint64_t *want_zero = (i < n) ? mx : mz;
    const std::uint64_t *want_one = (i < n) ? mz : mx;
    const std::size_t bit = (i < n) ? i : (i - n);
    bool ok = true;
    for (std::size_t wd = 0; wd < wn && ok; ++wd) {
      if (want_zero[wd] != 0ULL) {
        ok = false;
      }
    }
    for (std::size_t wd = 0; wd < wn && ok; ++wd) {
      const std::uint64_t expect = (wd == (bit >> 6U)) ? (1ULL << (bit & 63U)) : 0ULL;
      if (want_one[wd] != expect) {
        ok = false;
      }
    }
    if (!ok) {
      return false;
    }
  }
  return true;
}

inline PackedSymp logical_action_from_t1inv(const PackedSymp &T1inv, int k) {
  const std::size_t n = T1inv.n;
  const std::size_t ks = static_cast<std::size_t>(std::max(0, k));
  const std::size_t r = n - ks;
  PackedSymp U;
  U.init(2U * ks, ks);
  for (std::size_t i = 0; i < ks; ++i) {
    for (std::size_t j = 0; j < ks; ++j) {
      if (symp_get(T1inv, r + i, r + j)) {
        symp_set(U, i, j);
      }
      if (symp_get(T1inv, r + i, n + r + j)) {
        symp_set(U, i, ks + j);
      }
      if (symp_get(T1inv, n + r + i, r + j)) {
        symp_set(U, ks + i, j);
      }
      if (symp_get(T1inv, n + r + i, n + r + j)) {
        symp_set(U, ks + i, ks + j);
      }
    }
  }
  return U;
}

inline unsigned local_clifford_key(const std::array<std::uint8_t, 4> &b) {
  return (static_cast<unsigned>(b[0] & 1U) << 3U) |
         (static_cast<unsigned>(b[1] & 1U) << 2U) |
         (static_cast<unsigned>(b[2] & 1U) << 1U) |
         static_cast<unsigned>(b[3] & 1U);
}

inline std::vector<std::array<std::uint8_t, 4>> extract_local_blocks(
    const PackedSymp &S, std::vector<int> *perm_out = nullptr) {
  const std::size_t n = S.n;
  std::vector<std::array<std::uint8_t, 4>> blocks(n, {0U, 0U, 0U, 0U});
  if (perm_out != nullptr) {
    perm_out->assign(n, 0);
  }
  // Visit x ascending, then z ascending; this order fixes which entry the
  // `perm[z%n] = i` overwrite keeps.
  for (std::size_t x = 0; x < 2U * n; ++x) {
    const std::size_t i = x % n;
    const std::size_t j = (x < n) ? 0U : 1U;
    const std::uint64_t *xr = S.x(x);
    for (std::size_t wd = 0; wd < S.wn; ++wd) {
      std::uint64_t word = xr[wd];
      while (word != 0ULL) {
        const std::size_t z = (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
        blocks[i][2U * j + 0U] = 1U;
        if (perm_out != nullptr) {
          (*perm_out)[z % n] = static_cast<int>(i);
        }
        word &= (word - 1ULL);
      }
    }
    const std::uint64_t *zr = S.z(x);
    for (std::size_t wd = 0; wd < S.wn; ++wd) {
      std::uint64_t word = zr[wd];
      while (word != 0ULL) {
        const std::size_t z = n + (wd << 6U) + static_cast<std::size_t>(__builtin_ctzll(word));
        blocks[i][2U * j + 1U] = 1U;
        if (perm_out != nullptr) {
          (*perm_out)[z % n] = static_cast<int>(i);
        }
        word &= (word - 1ULL);
      }
    }
  }
  return blocks;
}

inline std::pair<std::vector<int>, std::vector<std::string>> sym2swaps_and_cliffords(
    const PackedSymp &S, std::vector<std::array<std::uint8_t, 4>> *blocks_out = nullptr) {
  std::vector<int> perm;
  std::vector<std::array<std::uint8_t, 4>> blocks = extract_local_blocks(S, &perm);
  std::vector<std::string> labels;
  labels.reserve(S.n);
  for (const auto &b : blocks) {
    switch (local_clifford_key(b)) {
      case 0b1001U:
        labels.push_back("I");
        break;
      case 0b0110U:
        labels.push_back("H");
        break;
      case 0b1101U:
        labels.push_back("S");
        break;
      case 0b1110U:
        labels.push_back("HS");
        break;
      case 0b1011U:
        labels.push_back("HSH");
        break;
      case 0b0111U:
        labels.push_back("SH");
        break;
      default:
        labels.push_back(
            "UNK(" + std::to_string(static_cast<int>(b[0])) + ", " +
            std::to_string(static_cast<int>(b[1])) + ", " +
            std::to_string(static_cast<int>(b[2])) + ", " +
            std::to_string(static_cast<int>(b[3])) + ")");
        break;
    }
  }
  if (blocks_out != nullptr) {
    *blocks_out = std::move(blocks);
  }
  return {perm, labels};
}

// Six per-qubit phase-dot masks derived from Us's local single-qubit blocks.
// ones_* / threes_* bit q is set when the phase-dot coefficient for that slot
// is 1 / 3 respectively.  Slot layout: x-slot -> out[q], z-slot -> out[n+q],
// xz-slot -> out[2n+q].
struct CliffordPhaseMasks {
  std::size_t wn = 0;
  std::vector<std::uint64_t> ones_x, ones_z, ones_xz;
  std::vector<std::uint64_t> threes_x, threes_z, threes_xz;
};

inline CliffordPhaseMasks clifford_phase_masks_from_blocks(
    std::size_t n, std::size_t wn, const std::vector<std::array<std::uint8_t, 4>> &blocks) {
  CliffordPhaseMasks out;
  out.wn = wn;
  out.ones_x.assign(wn, 0ULL);
  out.ones_z.assign(wn, 0ULL);
  out.ones_xz.assign(wn, 0ULL);
  out.threes_x.assign(wn, 0ULL);
  out.threes_z.assign(wn, 0ULL);
  out.threes_xz.assign(wn, 0ULL);
  for (std::size_t q = 0; q < n; ++q) {
    int a = 0;
    int bb = 0;
    int c = 0;
    switch (local_clifford_key(blocks[q])) {
      case 0b0110U:  // H
        a = 3;
        bb = 3;
        c = 1;
        break;
      case 0b1101U:  // S
        a = 1;
        break;
      case 0b1110U:  // HS -> s; h
        bb = 1;
        c = 3;
        break;
      case 0b1011U:  // HSH
        bb = 3;
        break;
      case 0b0111U:  // SH
        a = 3;
        c = 1;
        break;
      default:
        break;
    }
    if (a == 1) {
      set_bit(out.ones_x.data(), q);
    } else if (a == 3) {
      set_bit(out.threes_x.data(), q);
    }
    if (bb == 1) {
      set_bit(out.ones_z.data(), q);
    } else if (bb == 3) {
      set_bit(out.threes_z.data(), q);
    }
    if (c == 1) {
      set_bit(out.ones_xz.data(), q);
    } else if (c == 3) {
      set_bit(out.threes_xz.data(), q);
    }
  }
  return out;
}

// out_phases (length src.rows) and out_rows = src * Us.  Applies the Pauli
// correction commutator with Up and the local-Clifford phase-dot, both mod 4.
// `masks` is clifford_phase_masks(Us).
inline void apply_swap_trans(const std::uint64_t *up_x, const std::uint64_t *up_z,
                             const PackedSymp &Us, const CliffordPhaseMasks &masks,
                             const PackedSymp &src, const std::vector<int> &src_phase,
                             std::vector<int> &out_phases, PackedSymp &out_rows) {
  const std::size_t wn = src.wn;
  out_phases = src_phase;
  std::vector<std::uint64_t> xz(wn, 0ULL);
  for (std::size_t i = 0; i < src.rows; ++i) {
    // Symplectic commutator of Up with src row i.
    const int comm = packed_words::dot_parity_words(up_x, src.z(i), wn) ^
                     packed_words::dot_parity_words(up_z, src.x(i), wn);
    int add = 2 * comm;
    // Phase-dot: sum_q p_dot[q] * stacked[i][q] mod 4, where stacked[i] =
    // [x | z | x^z].  Split by coefficient value (1 vs 3).
    xor_words_into(xz.data(), src.x(i), src.z(i), wn);
    const int c1 = popcount_and(src.x(i), masks.ones_x.data(), wn) +
                   popcount_and(src.z(i), masks.ones_z.data(), wn) +
                   popcount_and(xz.data(), masks.ones_xz.data(), wn);
    const int c3 = popcount_and(src.x(i), masks.threes_x.data(), wn) +
                   popcount_and(src.z(i), masks.threes_z.data(), wn) +
                   popcount_and(xz.data(), masks.threes_xz.data(), wn);
    add += c1 + 3 * c3;
    out_phases[i] = (out_phases[i] + (add & 3)) & 3;
  }
  packed_matmul_symp(src, Us, out_rows);
}

inline std::pair<PackedSymp, PackedSymp> pauli_correction(const PackedSymp &Us,
                                                          const CliffordPhaseMasks &masks,
                                                          const PackedSymp &T,
                                                          const std::vector<int> &pT,
                                                          const PackedSymp &Tinv, int k,
                                                          std::vector<std::uint64_t> &scratch) {
  const std::size_t n = T.n;
  PackedSymp Up;
  Up.init(1, n);  // single [x|z] row, zero
  std::vector<int> pT1;
  PackedSymp T1;
  apply_swap_trans(Up.x(0), Up.z(0), Us, masks, T, pT, pT1, T1);
  PackedSymp T1inv;
  packed_matmul_symp(T1, Tinv, T1inv);
  PackedSymp UAct = logical_action_from_t1inv(T1inv, k);
  const std::vector<int> pL = pauli_default_phases(UAct);
  const std::size_t ks = static_cast<std::size_t>(std::max(0, k));
  const std::size_t r = n - ks;
  for (std::size_t i = 0; i < ks; ++i) {
    pT1[r + i] = (pT1[r + i] + 4 - pL[i]) & 3;
    pT1[n + r + i] = (pT1[n + r + i] + 4 - pL[ks + i]) & 3;
  }
  for (std::size_t i = 0; i < T1inv.rows; ++i) {
    if (i >= n && i < n + r) {
      continue;
    }
    const int p = pauli_prod_phase(T, pT, T1inv.x(i), T1inv.z(i), scratch);
    const int delta = ((pT1[i] - p) % 4 + 4) % 4;
    if (delta == 2) {
      const std::size_t j = (i < n) ? (i + n) : (i - n);
      xor_words(Up.row(0), T.row(j), 2U * T.wn);
    }
  }
  return {Up, UAct};
}

inline bool mapped_sign_check(const PackedSymp &T, const std::vector<int> &pT, const PackedSymp &Tinv,
                              const PackedSymp &src, const std::vector<int> &src_phase,
                              const PackedSymp &Up, const PackedSymp &Us,
                              const CliffordPhaseMasks &masks,
                              const std::vector<std::uint64_t> &logical_mask,
                              std::vector<std::uint64_t> &scratch,
                              std::vector<std::uint64_t> &and_scratch) {
  std::vector<int> moved_phase;
  PackedSymp moved_rows;
  apply_swap_trans(Up.x(0), Up.z(0), Us, masks, src, src_phase, moved_phase, moved_rows);
  PackedSymp coeffs;
  packed_matmul_symp(moved_rows, Tinv, coeffs);
  if (coeffs.rows != moved_phase.size()) {
    return false;
  }
  const std::size_t wn = T.wn;
  for (std::size_t i = 0; i < coeffs.rows; ++i) {
    for (std::size_t wd = 0; wd < wn; ++wd) {
      and_scratch[wd] = coeffs.x(i)[wd] & coeffs.z(i)[wd] & logical_mask[wd];
    }
    const int y_logical = popcount_words(and_scratch.data(), wn);
    const int want = (moved_phase[i] + 4 - (y_logical & 3)) & 3;
    const int got = pauli_prod_phase(T, pT, coeffs.x(i), coeffs.z(i), scratch);
    if ((((got - want) % 4) + 4) % 4 != 0) {
      return false;
    }
  }
  return true;
}

// Convert tripled/2-block/1-block permutation generators into exact physical
// and logical Clifford actions, one summary per generator.
inline std::vector<GeneratorSummary> compute_actions(const Matrix &S, const Matrix &L, const Matrix &T,
                                const std::vector<int> &phases, const Matrix &E,
                                const Matrix &EInv, const IntMatrix &perms, int k,
                                int tb_mode, bool include_us) {
  if (tb_mode < 1 || tb_mode > 3) {
    throw std::runtime_error("tb_mode must be 1, 2, or 3");
  }
  if (k < 0) {
    throw std::runtime_error("k must be >= 0");
  }
  if (T.empty()) {
    throw std::runtime_error("tableau matrix is empty");
  }
  if (phases.size() != T.size()) {
    throw std::runtime_error("phases must have one entry per tableau row");
  }
  const std::size_t n_phys = T.size() / 2U;
  if (!S.empty() && S.front().size() != 2U * n_phys) {
    throw std::runtime_error("S matrix width must match tableau width");
  }
  if (!L.empty() && L.front().size() != 2U * n_phys) {
    throw std::runtime_error("L matrix width must match tableau width");
  }
  if (k > static_cast<int>(n_phys)) {
    throw std::runtime_error("k exceeds physical qubit count");
  }
  if ((T.size() % 2U) != 0U || T.front().size() != T.size()) {
    throw std::runtime_error("sym_inverse expects square 2n x 2n matrix");
  }

  const PackedSymp T_p = pack_symp(T, n_phys);
  const PackedSymp Tinv_p = sym_inverse(T_p);
  const PackedSymp S_p = pack_symp(S, n_phys);
  const PackedSymp L_p = pack_symp(L, n_phys);

  std::vector<int> pT(phases.size(), 0);
  for (std::size_t i = 0; i < pT.size(); ++i) {
    pT[i] = ((phases[i] % 4) + 4) % 4;
  }
  const std::vector<int> pS = pauli_default_phases(S_p);
  const std::vector<int> pL_src = pauli_default_phases(L_p);  // identical for every generator

  // E sparse per-row columns; EInv packed.
  const std::size_t e_rows = E.size();
  const std::size_t e_ncols = E.empty() ? 0U : E.front().size();
  const std::size_t einv_rows = EInv.size();
  const std::size_t einv_ncols = EInv.empty() ? 0U : EInv.front().size();
  std::vector<std::vector<std::uint32_t>> e_cols(e_rows);
  for (std::size_t i = 0; i < e_rows; ++i) {
    const Row &er = E[i];
    for (std::size_t c = 0; c < e_ncols; ++c) {
      if (er[c]) {
        e_cols[i].push_back(static_cast<std::uint32_t>(c));
      }
    }
  }
  const PackedBits einv_p = pack_bits(EInv);

  // Logical overlap mask for mapped_sign_check: bits [r, n).
  const std::size_t ks_all = static_cast<std::size_t>(std::max(0, k));
  const std::size_t r_all = n_phys - ks_all;
  std::vector<std::uint64_t> logical_mask(T_p.wn, 0ULL);
  for (std::size_t b = r_all; b < n_phys; ++b) {
    set_bit(logical_mask.data(), b);
  }

  std::vector<std::uint64_t> pp_scratch(2U * T_p.wn, 0ULL);
  std::vector<std::uint64_t> and_scratch(T_p.wn, 0ULL);

  std::vector<GeneratorSummary> gens;
  gens.reserve(perms.size());

  for (std::size_t gi = 0; gi < perms.size(); ++gi) {
    const IntRow &P = perms[gi];
    // Every permutation index must select an EInv row, and the permutation
    // length must equal E's column count.
    for (int idx : P) {
      if (idx < 0 || static_cast<std::size_t>(idx) >= einv_rows) {
        throw std::runtime_error("permutation index out of range in EInv row selection");
      }
    }
    if (e_ncols != P.size()) {
      throw std::runtime_error("permutation length does not match E's column count");
    }

    PackedSymp Us;
    std::vector<std::uint64_t> acc(einv_p.words, 0ULL);
    if (tb_mode == 3) {
      if (e_rows < 2U * n_phys || einv_ncols < 2U * n_phys) {
        throw std::runtime_error("E/EInv dimensions too small for tb-mode=3");
      }
      Us.init(2U * n_phys, n_phys);
      for (std::size_t i = 0; i < 2U * n_phys; ++i) {
        zero_words(acc.data(), einv_p.words);
        for (std::uint32_t t : e_cols[i]) {
          xor_words(acc.data(), einv_p.row(static_cast<std::size_t>(P[t])), einv_p.words);
        }
        copy_bit_range(Us.x(i), 0, acc.data(), 0, n_phys);
        copy_bit_range(Us.z(i), 0, acc.data(), n_phys, n_phys);
      }
    } else if (tb_mode == 1) {
      if (e_rows != n_phys || einv_ncols != n_phys) {
        throw std::runtime_error("E/EInv dimensions must be n x n for tb-mode=1");
      }
      Us.init(2U * n_phys, n_phys);
      for (std::size_t i = 0; i < n_phys; ++i) {
        zero_words(acc.data(), einv_p.words);
        for (std::uint32_t t : e_cols[i]) {
          xor_words(acc.data(), einv_p.row(static_cast<std::size_t>(P[t])), einv_p.words);
        }
        copy_bit_range(Us.x(i), 0, acc.data(), 0, n_phys);
        copy_bit_range(Us.z(n_phys + i), 0, acc.data(), 0, n_phys);
      }
    } else {  // tb_mode == 2: Us = E * permEInv (no truncation).
      if (e_rows != 2U * n_phys || einv_ncols != 2U * n_phys) {
        throw std::runtime_error("E/EInv dimensions must be 2n x 2n for tb-mode=2");
      }
      const std::size_t us_n = einv_ncols / 2U;
      Us.init(e_rows, us_n);
      for (std::size_t i = 0; i < e_rows; ++i) {
        zero_words(acc.data(), einv_p.words);
        for (std::uint32_t t : e_cols[i]) {
          xor_words(acc.data(), einv_p.row(static_cast<std::size_t>(P[t])), einv_p.words);
        }
        copy_bit_range(Us.x(i), 0, acc.data(), 0, us_n);
        copy_bit_range(Us.z(i), 0, acc.data(), us_n, us_n);
      }
    }

    GeneratorSummary gen;
    gen.index = static_cast<int>(gi);
    std::vector<std::array<std::uint8_t, 4>> local_blocks;
    auto swap_desc = sym2swaps_and_cliffords(Us, &local_blocks);
    gen.qubit_permutation = std::move(swap_desc.first);
    gen.single_qubit_cliffords = std::move(swap_desc.second);
    gen.us_is_symplectic = is_symplectic(Us);
    const CliffordPhaseMasks masks =
        clifford_phase_masks_from_blocks(Us.n, Us.wn, local_blocks);
    auto corr = pauli_correction(Us, masks, T_p, pT, Tinv_p, k, pp_scratch);
    PackedSymp Up = std::move(corr.first);
    gen.uact = std::move(corr.second);
    gen.mapped_stabilizers_sign_ok =
        mapped_sign_check(T_p, pT, Tinv_p, S_p, pS, Up, Us, masks, logical_mask, pp_scratch,
                          and_scratch);
    gen.mapped_logicals_sign_ok =
        mapped_sign_check(T_p, pT, Tinv_p, L_p, pL_src, Up, Us, masks, logical_mask, pp_scratch,
                          and_scratch);
    gen.up = std::move(Up);
    if (include_us) {
      gen.us = std::move(Us);
    }
    gens.push_back(std::move(gen));
  }

  return gens;
}

}  // namespace automorphism_actions
