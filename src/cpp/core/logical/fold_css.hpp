// fold_css.hpp
// Exact signed actions of fold layers and monomial automorphisms on a CSS code,
// computed from its sparse checks and packed logical rows without a stabilizer
// tableau.
//
// A CSS code is given by its stabilizer rows (each pure X or pure Z, in input
// order) and logical rows LX, LZ with LX LZ^T = I. A Pauli is in the stabilizer
// group exactly when its syndrome and its logical label (commutation with LZ
// and LX) vanish, so the images of the sparse checks decide validity. The
// ordered product of CSS tableau rows carries no phase, so the sign residual of
// an image is its tracked phase (in the i^p X^x Z^z convention) less, for a
// logical row, the overlap |c & d| of its logical coordinates. Pauli
// corrections are the canonical solutions that the dense tableau path returns:
// each is supported on the greedily independent columns of its system.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../algebra/bit_scan.hpp"
#include "../algebra/gf2_matmul.hpp"
#include "../algebra/packed_popcount.hpp"
#include "../algebra/packed_rref.hpp"
#include "../algebra/packed_words.hpp"
#include "../parallel/omp_threads.hpp"

namespace fold_css {

using Word = std::uint64_t;

inline std::size_t word_count(std::size_t bits) { return (bits + 63U) >> 6U; }
inline bool get_bit(const Word *row, std::size_t i) { return ((row[i >> 6U] >> (i & 63U)) & 1ULL) != 0ULL; }
inline void set_bit(Word *row, std::size_t i) { row[i >> 6U] |= 1ULL << (i & 63U); }
inline void flip_bit(Word *row, std::size_t i) { row[i >> 6U] ^= 1ULL << (i & 63U); }

inline int popcount_and(const Word *a, const Word *b, std::size_t words) {
  return packed_popcount::and_popcount_words(a, b, words);
}

inline int dot_parity_and3(const Word *a, const Word *b, const Word *c, std::size_t words) {
  Word acc = 0ULL;
  for (std::size_t i = 0; i < words; ++i) acc ^= a[i] & b[i] & c[i];
  return packed_popcount::popcount64(acc) & 1;
}

inline bool any_word(const Word *a, std::size_t words) {
  for (std::size_t i = 0; i < words; ++i) {
    if (a[i] != 0ULL) return true;
  }
  return false;
}

// Row-major packed binary matrix.
struct Bits {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t words = 0;
  std::vector<Word> data;

  Bits() = default;
  Bits(std::size_t r, std::size_t c) : rows(r), cols(c), words(word_count(c)), data(r * word_count(c), 0ULL) {}
  Word *row(std::size_t i) { return data.data() + i * words; }
  const Word *row(std::size_t i) const { return data.data() + i * words; }
};

inline Bits transpose(const Bits &a) {
  Bits out(a.cols, a.rows);
  for (std::size_t i = 0; i < a.rows; ++i) {
    const Word *src = a.row(i);
    for (std::size_t w = 0; w < a.words; ++w) {
      Word word = src[w];
      while (word != 0ULL) {
        const std::size_t c = (w << 6U) + bit_scan::ctz64(word);
        set_bit(out.row(c), i);
        word &= word - 1ULL;
      }
    }
  }
  return out;
}

inline Bits stack(const Bits &top, const Bits &bottom) {
  if (top.cols != bottom.cols) throw std::invalid_argument("stacked matrices differ in width");
  Bits out(top.rows + bottom.rows, top.cols);
  std::copy(top.data.begin(), top.data.end(), out.data.begin());
  std::copy(bottom.data.begin(), bottom.data.end(), out.data.begin() + static_cast<std::ptrdiff_t>(top.data.size()));
  return out;
}

// Run fn(0..count-1) on at most `threads` OpenMP workers (serially for one);
// the first worker exception is rethrown after the join.
template <class Fn>
inline void parallel_for(int count, int threads, Fn &&fn) {
  native_parallel::for_each_index(count, threads > 1, std::max(1, threads), std::forward<Fn>(fn));
}

// out = a * b over GF(2), delegated to gf2_matmul::matmul_packed (Four-Russians
// 8x256 byte lookup tables with 8-way SIMD XOR accumulation and L2 column tiling).
inline Bits multiply(const Bits &a, const Bits &b, int threads) {
  if (a.cols != b.rows) throw std::invalid_argument("GF(2) product inner dimensions differ");
  Bits out(a.rows, b.cols);
  if (b.words == 0U || a.rows == 0U) return out;
  gf2_matmul::matmul_packed(a.data.data(), a.rows, a.cols, a.words, b.data.data(), b.words, out.data.data(), threads);
  return out;
}

// The canonical solutions of A u = t: u is supported on the greedily
// independent columns of A (in `order`), the coefficient vector the dense
// `GF2SolvePlan` returns. `transform` row i maps a target to the value of
// pivot column `pivots[i]`; `reduced` keeps the reduced rows of A.
struct Plan {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t rank = 0;
  std::vector<std::uint32_t> pivots;
  Bits transform;
  Bits reduced;

  // `out` (cols bits) receives the solution; it is overwritten.
  void solve(const Word *target, Word *out) const {
    std::fill(out, out + word_count(cols), 0ULL);
    for (std::size_t i = 0; i < rank; ++i) {
      if (packed_words::dot_parity_words(transform.row(i), target, transform.words) != 0) set_bit(out, pivots[i]);
    }
  }
};

inline Plan make_plan(const Bits &a, const std::vector<long long> *order) {
  const std::size_t m = a.rows;
  const std::size_t left = a.words;
  const std::size_t right = word_count(m);
  const std::size_t words = left + right;
  std::vector<Word> slab(m * words, 0ULL);
  for (std::size_t i = 0; i < m; ++i) {
    std::copy(a.row(i), a.row(i) + left, slab.data() + i * words);
    set_bit(slab.data() + i * words, left * 64U + i);
  }
  gf2_rref::SlabRows rows{slab.data(), words};
  Plan plan;
  plan.rows = m;
  plan.cols = a.cols;
  auto record = [&](long long column) { plan.pivots.push_back(static_cast<std::uint32_t>(column)); };
  if (order == nullptr) {
    plan.rank = gf2_rref::eliminate(rows, m, words, a.cols, gf2_rref::NaturalOrder{a.cols}, record);
  } else {
    plan.rank = gf2_rref::eliminate(rows, m, words, a.cols, gf2_rref::PermutedOrder<std::vector<long long>>{*order},
                                    record);
  }
  plan.transform = Bits(plan.rank, m);
  plan.reduced = Bits(plan.rank, a.cols);
  for (std::size_t i = 0; i < plan.rank; ++i) {
    const Word *src = slab.data() + i * words;
    std::copy(src, src + left, plan.reduced.row(i));
    std::copy(src + left, src + words, plan.transform.row(i));
  }
  return plan;
}

// Per-label tables of the six single-qubit Cliffords: block[label] = (b00, b01,
// b10, b11) in the row-vector [x z] convention and phase[label] = (a, b, c), the
// mod-4 phase x a + z b + (x ^ z) c a source Pauli picks up.
struct LocalCliffords {
  std::uint8_t block[6][4];
  std::uint8_t phase[6][3];
};

struct LayerResult {
  bool preserves_stabilizers = false;
  bool preserves_normalizer = false;
  std::vector<std::int8_t> stabilizer_phase;  // per stabilizer row: tracked phase mod 4
  Bits uact;                                  // 2k x 2k, rows LX images then LZ images
  std::vector<std::int8_t> logical_phase;     // per logical row: tracked phase less |c & d|, mod 4
  std::vector<std::uint8_t> up;               // 2n: the physical Pauli correction [x | z]
  std::vector<std::uint8_t> up_logical_comm;  // 2k: commutation of `up` with each logical row
};

// The validity system of the fold layers of one involution, compressed check by
// check. A layer maps check s to s + sum_q <s_q, P_q> P'_{sigma(q)} over its
// gated qubits, so its residue is a sum of single-qubit Pauli classes modulo
// the stabilizer group, one block per check. Each cell (a fixed point or a
// two-cycle) has options; a choice of one option per cell is valid exactly when
// the residues of the chosen options sum to zero. Per check, the projection on
// the pivot columns of the span of the option differences and of the base
// residue is injective on that span, so the concatenated projections decide the
// same linear system with one bit per independent local constraint.
struct System {
  std::size_t n = 0;
  std::size_t m = 0;  // checks
  // Check rows: supports and the Pauli (bit 0 = x, bit 1 = z) on each.
  std::vector<std::uint32_t> ptr, index;
  std::vector<std::uint8_t> pauli;
  // The checks containing each qubit.
  std::vector<std::uint32_t> qubit_ptr, qubit_checks;
  // Classes modulo the stabilizer group: row 2q is X_q, row 2q + 1 is Z_q.
  Bits classes;

  void index_qubits() {
    qubit_ptr.assign(n + 1U, 0U);
    for (std::uint32_t q : index) ++qubit_ptr[q + 1U];
    for (std::size_t q = 0; q < n; ++q) qubit_ptr[q + 1U] += qubit_ptr[q];
    qubit_checks.resize(qubit_ptr[n]);
    std::vector<std::uint32_t> fill(qubit_ptr.begin(), qubit_ptr.end() - 1);
    for (std::size_t s = 0; s < m; ++s) {
      for (std::uint32_t j = ptr[s]; j < ptr[s + 1U]; ++j) qubit_checks[fill[index[j]]++] = static_cast<std::uint32_t>(s);
    }
  }

  std::uint8_t pauli_on(std::size_t s, std::uint32_t q) const {
    const auto first = index.begin() + ptr[s];
    const auto last = index.begin() + ptr[s + 1U];
    const auto it = std::lower_bound(first, last, q);
    return (it != last && *it == q) ? pauli[static_cast<std::size_t>(it - index.begin())] : 0U;
  }
};

// Anticommutation of a Pauli (bit 0 = x, bit 1 = z) with the axis of frame f
// (0 = Z, 1 = X, 2 = Y), and the Pauli of that axis.
inline int frame_charge(std::uint8_t pauli, int frame) {
  const int x = pauli & 1U;
  const int z = (pauli >> 1U) & 1U;
  return frame == 0 ? x : (frame == 1 ? z : (x ^ z));
}
inline std::uint8_t frame_axis(int frame) { return frame == 0 ? 2U : (frame == 1 ? 1U : 3U); }

struct CompressedSystem {
  std::size_t width = 0;
  std::vector<std::int64_t> target;       // set bits of the base residue
  std::vector<std::int64_t> option_ptr;   // per option, into option_bits
  std::vector<std::int64_t> option_bits;  // set bits of option - base option of its cell
};

// `qubits[2 o]`, `qubits[2 o + 1]` (the second -1 for a fixed point) and
// `frames[2 o]`, `frames[2 o + 1]` (`kUngated` for an ungated fixed point)
// describe option o; cell c owns options cell_ptr[c] .. cell_ptr[c + 1] - 1, the first
// of which is its base option.
inline constexpr std::uint8_t kUngated = 3U;

inline CompressedSystem compress(const System &sys, const std::int64_t *qubits, const std::uint8_t *frames,
                                 std::size_t options, const std::int64_t *cell_ptr, std::size_t cells) {
  const std::size_t width = sys.classes.words;
  if (cells == 0U) {
    if (options != 0U || cell_ptr[0] != 0) {
      throw std::invalid_argument("fold system cells do not cover the options");
    }
  } else {
    if (cell_ptr[0] != 0) {
      throw std::invalid_argument("fold system cells do not cover the options");
    }
    for (std::size_t c = 0; c < cells; ++c) {
      if (cell_ptr[c] < 0 || cell_ptr[c + 1U] <= cell_ptr[c]) {
        throw std::invalid_argument("fold system cell has no option");
      }
    }
    if (static_cast<std::size_t>(cell_ptr[cells]) != options) {
      throw std::invalid_argument("fold system cells do not cover the options");
    }
  }
  for (std::size_t o = 0; o < options; ++o) {
    const std::int64_t q0 = qubits[2U * o];
    const std::int64_t q1 = qubits[2U * o + 1U];
    if (q0 < 0 || static_cast<std::size_t>(q0) >= sys.n || q1 < -1 || q1 >= static_cast<std::int64_t>(sys.n) ||
        q1 == q0 ||
        frames[2U * o] > kUngated || frames[2U * o + 1U] > kUngated ||
        (q1 >= 0 && (frames[2U * o] > 2U || frames[2U * o + 1U] > 2U))) {
      throw std::invalid_argument("fold system option is out of range");
    }
  }
  for (std::size_t c = 0; c < cells; ++c) {
    const auto first = static_cast<std::size_t>(cell_ptr[c]);
    const auto end = static_cast<std::size_t>(cell_ptr[c + 1U]);
    const std::int64_t a0 = qubits[2U * first];
    const std::int64_t a1 = qubits[2U * first + 1U];
    for (std::size_t o = first + 1U; o < end; ++o) {
      const std::int64_t b0 = qubits[2U * o];
      const std::int64_t b1 = qubits[2U * o + 1U];
      if (!((b0 == a0 && b1 == a1) || (a1 >= 0 && b0 == a1 && b1 == a0))) {
        throw std::invalid_argument("fold system cell options must act on the same qubits");
      }
    }
  }
  // The checks each cell touches, gathered per check.
  std::vector<std::uint32_t> check_ptr(sys.m + 1U, 0U);
  std::vector<std::uint32_t> mark(sys.m, 0U);
  std::uint32_t stamp = 0U;
  auto for_checks = [&](std::size_t c, auto &&visit) {
    ++stamp;
    const std::size_t o = static_cast<std::size_t>(cell_ptr[c]);
    for (std::size_t side = 0; side < 2U; ++side) {
      const std::int64_t q = qubits[2U * o + side];
      if (q < 0) continue;
      for (std::uint32_t j = sys.qubit_ptr[static_cast<std::size_t>(q)]; j < sys.qubit_ptr[static_cast<std::size_t>(q) + 1U];
           ++j) {
        const std::uint32_t s = sys.qubit_checks[j];
        if (mark[s] == stamp) continue;
        mark[s] = stamp;
        visit(s);
      }
    }
  };
  for (std::size_t c = 0; c < cells; ++c) {
    for_checks(c, [&](std::uint32_t s) { ++check_ptr[s + 1U]; });
  }
  for (std::size_t s = 0; s < sys.m; ++s) check_ptr[s + 1U] += check_ptr[s];
  std::vector<std::uint32_t> check_cells(check_ptr[sys.m]);
  {
    std::vector<std::uint32_t> fill(check_ptr.begin(), check_ptr.end() - 1);
    for (std::size_t c = 0; c < cells; ++c) {
      for_checks(c, [&](std::uint32_t s) { check_cells[fill[s]++] = static_cast<std::uint32_t>(c); });
    }
  }
  // The class of the residue of option o on check s.
  auto residue = [&](std::size_t s, std::size_t o, Word *out) {
    std::fill(out, out + width, 0ULL);
    auto add = [&](std::int64_t q, int frame) {
      const std::uint8_t axis = frame_axis(frame);
      const std::size_t row = 2U * static_cast<std::size_t>(q);
      if ((axis & 1U) != 0U) packed_words::xor_words(out, sys.classes.row(row), width);
      if ((axis & 2U) != 0U) packed_words::xor_words(out, sys.classes.row(row + 1U), width);
    };
    const std::int64_t a = qubits[2U * o];
    const std::int64_t b = qubits[2U * o + 1U];
    const int fa = frames[2U * o];
    const int fb = frames[2U * o + 1U];
    if (b < 0) {
      if (fa != kUngated && frame_charge(sys.pauli_on(s, static_cast<std::uint32_t>(a)), fa) != 0) add(a, fa);
      return;
    }
    if (frame_charge(sys.pauli_on(s, static_cast<std::uint32_t>(a)), fa) != 0) add(b, fb);
    if (frame_charge(sys.pauli_on(s, static_cast<std::uint32_t>(b)), fb) != 0) add(a, fa);
  };
  std::vector<std::vector<std::int64_t>> bits(options);
  CompressedSystem out;
  std::vector<Word> base(width), current(width), target(width);
  std::vector<Word> basis;          // reduced local vectors
  std::vector<std::size_t> pivots;  // their pivot columns
  std::vector<Word> vectors;        // the local vectors as they came
  std::vector<std::size_t> owners;  // the option of each local vector
  for (std::size_t s = 0; s < sys.m; ++s) {
    std::fill(target.begin(), target.end(), 0ULL);
    vectors.clear();
    owners.clear();
    for (std::uint32_t j = check_ptr[s]; j < check_ptr[s + 1U]; ++j) {
      const std::size_t c = check_cells[j];
      const std::size_t first = static_cast<std::size_t>(cell_ptr[c]);
      residue(s, first, base.data());
      packed_words::xor_words(target.data(), base.data(), width);
      for (std::size_t o = first + 1U; o < static_cast<std::size_t>(cell_ptr[c + 1U]); ++o) {
        residue(s, o, current.data());
        packed_words::xor_words(current.data(), base.data(), width);
        if (!any_word(current.data(), width)) continue;
        vectors.insert(vectors.end(), current.begin(), current.end());
        owners.push_back(o);
      }
    }
    const std::size_t count = owners.size();
    if (count == 0U && !any_word(target.data(), width)) continue;
    // Pivot columns of the span of the local vectors and the base residue: each
    // vector is reduced by the earlier pivots, so projecting on them is injective.
    basis.clear();
    pivots.clear();
    for (std::size_t v = 0; v <= count; ++v) {
      const Word *source = v < count ? vectors.data() + v * width : target.data();
      std::copy(source, source + width, current.begin());
      for (std::size_t b = 0; b < pivots.size(); ++b) {
        if (get_bit(current.data(), pivots[b])) packed_words::xor_words(current.data(), basis.data() + b * width, width);
      }
      for (std::size_t w = 0; w < width; ++w) {
        if (current[w] != 0ULL) {
          pivots.push_back((w << 6U) + static_cast<std::size_t>(bit_scan::ctz64(current[w])));
          basis.insert(basis.end(), current.begin(), current.end());
          break;
        }
      }
    }
    for (std::size_t v = 0; v <= count; ++v) {
      const Word *source = v < count ? vectors.data() + v * width : target.data();
      auto &dest = v < count ? bits[owners[v]] : out.target;
      for (std::size_t b = 0; b < pivots.size(); ++b) {
        if (get_bit(source, pivots[b])) dest.push_back(static_cast<std::int64_t>(out.width + b));
      }
    }
    out.width += pivots.size();
  }
  out.option_ptr.assign(options + 1U, 0);
  for (std::size_t o = 0; o < options; ++o) {
    out.option_ptr[o + 1U] = out.option_ptr[o] + static_cast<std::int64_t>(bits[o].size());
  }
  out.option_bits.reserve(static_cast<std::size_t>(out.option_ptr[options]));
  for (const auto &list : bits) out.option_bits.insert(out.option_bits.end(), list.begin(), list.end());
  return out;
}

// The system of a dense stabilizer tableau: its stabilizer rows (r x 2n) and the
// classes of X_q and Z_q (their non-stabilizer tableau coordinates, n x width each).
inline System dense_system(std::size_t n, std::size_t r, const std::uint8_t *rows, std::size_t width,
                           const std::uint8_t *class_x, const std::uint8_t *class_z) {
  System sys;
  sys.n = n;
  sys.m = r;
  sys.ptr.assign(1, 0U);
  for (std::size_t s = 0; s < r; ++s) {
    for (std::size_t q = 0; q < n; ++q) {
      const std::uint8_t p =
          static_cast<std::uint8_t>((rows[s * 2U * n + q] & 1U) | ((rows[s * 2U * n + n + q] & 1U) << 1U));
      if (p != 0U) {
        sys.index.push_back(static_cast<std::uint32_t>(q));
        sys.pauli.push_back(p);
      }
    }
    sys.ptr.push_back(static_cast<std::uint32_t>(sys.index.size()));
  }
  sys.index_qubits();
  sys.classes = Bits(2U * n, width);
  for (std::size_t q = 0; q < n; ++q) {
    for (std::size_t c = 0; c < width; ++c) {
      if ((class_x[q * width + c] & 1U) != 0U) set_bit(sys.classes.row(2U * q), c);
      if ((class_z[q * width + c] & 1U) != 0U) set_bit(sys.classes.row(2U * q + 1U), c);
    }
  }
  return sys;
}

class Context {
 public:
  Context(std::size_t n, std::size_t k, const std::uint8_t *row_type, std::size_t m, const std::int64_t *row_ptr,
          const std::int64_t *row_index, const std::uint8_t *lx, const std::uint8_t *lz, const LocalCliffords &local,
          int threads)
      : n_(n), k_(k), m_(m), threads_(native_parallel::resolve_omp_threads(threads)), local_(local) {
    type_.assign(row_type, row_type + m);
    if (row_ptr[0] != 0) {
      throw std::invalid_argument("row_ptr must start at 0");
    }
    ptr_.resize(m + 1U);
    ptr_[0] = 0U;
    for (std::size_t i = 0; i < m; ++i) {
      if (row_ptr[i + 1U] < row_ptr[i] ||
          static_cast<std::uint64_t>(row_ptr[i + 1U]) > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("row_ptr must be non-decreasing and fit in uint32_t");
      }
      ptr_[i + 1U] = static_cast<std::uint32_t>(row_ptr[i + 1U]);
    }
    index_.resize(ptr_[m]);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::uint32_t j = ptr_[i]; j < ptr_[i + 1U]; ++j) {
        const std::int64_t q = row_index[j];
        if (q < 0 || static_cast<std::size_t>(q) >= n) {
          throw std::invalid_argument("stabilizer support is out of range");
        }
        const auto col = static_cast<std::uint32_t>(q);
        if (j > ptr_[i] && col <= index_[j - 1U]) {
          throw std::invalid_argument("stabilizer support indices must be strictly ascending within each row");
        }
        index_[j] = col;
      }
    }
    local_index_.resize(m);
    // The order of the row types: every X row first, every Z row first, or interleaved.
    std::size_t switches = 0;
    for (std::size_t i = 1; i < m; ++i) switches += type_[i] != type_[i - 1U] ? 1U : 0U;
    rows_order_ = switches == 0U ? (m != 0U && type_[0] == 1U ? kZFirst : kXFirst)
                                 : (switches == 1U ? (type_[0] == 0U ? kXFirst : kZFirst) : kInterleaved);
    for (std::size_t i = 0; i < m; ++i) {
      if (type_[i] > 1U) throw std::invalid_argument("stabilizer row type must be 0 (X) or 1 (Z)");
      auto &rows = type_[i] == 0U ? x_rows_ : z_rows_;
      local_index_[i] = static_cast<std::uint32_t>(rows.size());
      rows.push_back(static_cast<std::uint32_t>(i));
    }
    // Rows of each type that contain each qubit.
    for (int t = 0; t < 2; ++t) {
      auto &col_ptr = t == 0 ? x_of_ptr_ : z_of_ptr_;
      auto &col = t == 0 ? x_of_ : z_of_;
      col_ptr.assign(n + 1U, 0U);
      for (std::size_t i = 0; i < m; ++i) {
        if (type_[i] != t) continue;
        for (std::uint32_t j = ptr_[i]; j < ptr_[i + 1U]; ++j) ++col_ptr[index_[j] + 1U];
      }
      for (std::size_t q = 0; q < n; ++q) col_ptr[q + 1U] += col_ptr[q];
      col.resize(col_ptr[n]);
      std::vector<std::uint32_t> fill(col_ptr.begin(), col_ptr.end() - 1);
      for (std::size_t i = 0; i < m; ++i) {
        if (type_[i] != t) continue;
        for (std::uint32_t j = ptr_[i]; j < ptr_[i + 1U]; ++j) col[fill[index_[j]]++] = static_cast<std::uint32_t>(i);
      }
    }
    lx_ = Bits(k, n);
    lz_ = Bits(k, n);
    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t q = 0; q < n; ++q) {
        if ((lx[i * n + q] & 1U) != 0U) set_bit(lx_.row(i), q);
        if ((lz[i * n + q] & 1U) != 0U) set_bit(lz_.row(i), q);
      }
    }
    lz_col_ = transpose(lz_);
    lx_col_ = transpose(lx_);
    hx_ = check_matrix(x_rows_);
    hz_ = check_matrix(z_rows_);
    // Logicals that commute with the checks and pair as LX LZ^T = I make
    // [S; LX; D; LZ] a symplectic basis in which they are the logical rows.
    const Bits pairing = multiply(lx_, lz_col_, threads_);
    paired_ = commute_with_checks();
    for (std::size_t i = 0; i < k && paired_; ++i) {
      for (std::size_t j = 0; j < pairing.words; ++j) {
        const Word expect = (j == (i >> 6U)) ? (1ULL << (i & 63U)) : 0ULL;
        if (pairing.row(i)[j] != expect) {
          paired_ = false;
          break;
        }
      }
    }
    // Small codes spend far more time waking an OpenMP team than computing
    // two tiny RREFs; only parallelize the two sides on larger CSS codes.
    const int plan_threads = (n_ >= 256U && m_ >= 128U) ? threads_ : 1;
    parallel_for(2, plan_threads, [&](int side) {
      if (side == 0) px_ = make_plan(hx_, nullptr);
      else pz_ = make_plan(hz_, nullptr);
    });
    if (px_.rank + pz_.rank + k != n) throw std::invalid_argument("check ranks and k do not add up to n");
  }

  std::size_t n() const { return n_; }
  std::size_t k() const { return k_; }

  // The layer system of this code: the syndrome on every check, then the labels.
  const System &system() const {
    std::call_once(system_once_, [&]() {
      if (n_ == 0U) return;
      System sys;
      sys.n = n_;
      sys.m = m_;
      sys.ptr = ptr_;
      sys.index = index_;
      sys.pauli.resize(index_.size());
      for (std::size_t s = 0; s < m_; ++s) {
        for (std::uint32_t j = ptr_[s]; j < ptr_[s + 1U]; ++j) sys.pauli[j] = type_[s] == 0U ? 1U : 2U;
      }
      sys.index_qubits();
      sys.classes = Bits(2U * n_, m_ + 2U * k_);
      for (std::size_t q = 0; q < n_; ++q) {
        Word *x = sys.classes.row(2U * q);
        Word *z = sys.classes.row(2U * q + 1U);
        for (std::uint32_t j = z_of_ptr_[q]; j < z_of_ptr_[q + 1U]; ++j) set_bit(x, z_of_[j]);
        for (std::uint32_t j = x_of_ptr_[q]; j < x_of_ptr_[q + 1U]; ++j) set_bit(z, x_of_[j]);
        for (std::size_t i = 0; i < k_; ++i) {
          if (get_bit(lz_col_.row(q), i)) set_bit(x, m_ + i);
          if (get_bit(lx_col_.row(q), i)) set_bit(z, m_ + k_ + i);
        }
      }
      system_ = std::move(sys);
    });
    return system_;
  }
  bool paired() const { return paired_; }
  // Whether `evaluate_monomial` returns the dense automorphism tableau's
  // correction: always for its canonical form, and for its aligned form when the
  // rows are not interleaved by type (the aligned destabilizers then have a
  // closed form).
  bool monomial_exact() const {
    automorphism_plans();
    return canonical_ || rows_order_ != kInterleaved;
  }

  // One fold layer: `perm` an involution, `frames[q]` in {0 Z, 1 X, 2 Y}, `diag[q]`
  // gates fixed point q. The logical action and the corrections follow for a
  // layer that preserves the stabilizers.
  LayerResult evaluate_layer(const std::int64_t *perm, const std::int8_t *frames, const std::uint8_t *diag) const {
    Layer layer = make_layer(perm, frames, diag);
    LayerResult out;
    out.stabilizer_phase.assign(m_, 0);
    bool stab_ok = true;
    bool norm_ok = true;
    {
      Scratch scratch(*this);
      for (std::size_t s = 0; s < m_; ++s) {
        const Check check = image_check(layer, s, scratch);
        stab_ok = stab_ok && check.in_stabilizers;
        norm_ok = norm_ok && check.label_zero;
        out.stabilizer_phase[s] = static_cast<std::int8_t>(check.phase & 3);
      }
    }
    out.preserves_stabilizers = stab_ok;
    out.preserves_normalizer = norm_ok;
    if (!stab_ok) return out;
    Bits images_x(2U * k_, n_);
    Bits images_z(2U * k_, n_);
    std::vector<int> logical_phase(2U * k_, 0);
    parallel_for(static_cast<int>(2U * k_), k_ >= 64U ? threads_ : 1, [&](int index) {
      const std::size_t i = static_cast<std::size_t>(index);
      Word *x = images_x.row(i);
      Word *z = images_z.row(i);
      if (i < k_) {
        std::copy(lx_.row(i), lx_.row(i) + lx_.words, x);
      } else {
        std::copy(lz_.row(i - k_), lz_.row(i - k_) + lz_.words, z);
      }
      logical_phase[i] = apply_layer_dense(layer, x, z);
    });
    finish_logical(images_x, images_z, logical_phase, out);
    // Physical correction: canonical solutions on the X and the Z checks.
    std::vector<Word> target_x(word_count(x_rows_.size()), 0ULL);
    std::vector<Word> target_z(word_count(z_rows_.size()), 0ULL);
    for (std::size_t s = 0; s < m_; ++s) {
      if ((out.stabilizer_phase[s] & 2) == 0) continue;
      set_bit(type_[s] == 0U ? target_x.data() : target_z.data(), local_index_[s]);
    }
    std::vector<Word> up_x(word_count(n_), 0ULL);
    std::vector<Word> up_z(word_count(n_), 0ULL);
    pz_.solve(target_z.data(), up_x.data());
    px_.solve(target_x.data(), up_z.data());
    write_up(up_x, up_z, out);
    return out;
  }

  // The logical Pauli byproduct of a kept layer: the canonical solution of
  // comm(u, S) = 0 and comm(u, L) = `residual` / 2 (residual has 2k entries).
  std::vector<std::uint8_t> byproduct(const std::int8_t *residual) const {
    std::vector<Word> target_x(word_count(x_rows_.size() + k_), 0ULL);
    std::vector<Word> target_z(word_count(z_rows_.size() + k_), 0ULL);
    for (std::size_t j = 0; j < k_; ++j) {
      if ((residual[j] & 2) != 0) set_bit(target_x.data(), x_rows_.size() + j);
      if ((residual[k_ + j] & 2) != 0) set_bit(target_z.data(), z_rows_.size() + j);
    }
    std::call_once(byproduct_once_, [this]() {
      const int plan_threads = (n_ >= 256U && m_ >= 128U) ? threads_ : 1;
      parallel_for(2, plan_threads, [&](int side) {
        if (side == 0) pxl_ = make_plan(stack(hx_, lx_), nullptr);
        else pzl_ = make_plan(stack(hz_, lz_), nullptr);
      });
    });
    std::vector<Word> up_x(word_count(n_), 0ULL);
    std::vector<Word> up_z(word_count(n_), 0ULL);
    pzl_.solve(target_z.data(), up_x.data());
    pxl_.solve(target_x.data(), up_z.data());
    std::vector<std::uint8_t> out(2U * n_, 0U);
    for (std::size_t q = 0; q < n_; ++q) {
      out[q] = get_bit(up_x.data(), q) ? 1U : 0U;
      out[n_ + q] = get_bit(up_z.data(), q) ? 1U : 0U;
    }
    return out;
  }

  // One monomial automorphism (`perm[target] = source`, one Clifford label per
  // source qubit): its logical action, the tracked residuals and the Pauli
  // correction of the dense automorphism tableau.
  LayerResult evaluate_monomial(const std::int64_t *perm, const std::uint8_t *labels) const {
    constexpr std::uint32_t kUnset = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> target(n_, kUnset);
    for (std::size_t t = 0; t < n_; ++t) {
      const std::int64_t source = perm[t];
      if (source < 0 || static_cast<std::size_t>(source) >= n_) throw std::invalid_argument("permutation out of range");
      auto &slot = target[static_cast<std::size_t>(source)];
      if (slot != kUnset) throw std::invalid_argument("permutation must be bijective");
      slot = static_cast<std::uint32_t>(t);
    }
    for (std::size_t q = 0; q < n_; ++q) {
      if (labels[q] >= 6U) throw std::invalid_argument("Clifford label out of range");
    }
    LayerResult out;
    out.preserves_stabilizers = true;
    out.preserves_normalizer = true;
    out.stabilizer_phase.assign(m_, 0);
    for (std::size_t s = 0; s < m_; ++s) {
      int phase = 0;
      const int x = type_[s] == 0U ? 1 : 0;
      const int z = 1 - x;
      for (std::uint32_t j = ptr_[s]; j < ptr_[s + 1U]; ++j) {
        const std::uint8_t *ph = local_.phase[labels[index_[j]]];
        phase += x * ph[0] + z * ph[1] + ph[2];
      }
      out.stabilizer_phase[s] = static_cast<std::int8_t>(phase & 3);
    }
    Bits images_x(2U * k_, n_);
    Bits images_z(2U * k_, n_);
    std::vector<int> logical_phase(2U * k_, 0);
    parallel_for(static_cast<int>(2U * k_), k_ >= 64U ? threads_ : 1, [&](int index) {
      const std::size_t i = static_cast<std::size_t>(index);
      const Word *src = i < k_ ? lx_.row(i) : lz_.row(i - k_);
      const int is_x = i < k_ ? 1 : 0;
      Word *x = images_x.row(i);
      Word *z = images_z.row(i);
      int phase = 0;
      for (std::size_t w = 0; w < lx_.words; ++w) {
        Word word = src[w];
        while (word != 0ULL) {
          const std::size_t q = (w << 6U) + static_cast<std::size_t>(bit_scan::ctz64(word));
          const std::uint8_t *b = local_.block[labels[q]];
          const std::uint8_t *ph = local_.phase[labels[q]];
          phase += is_x * ph[0] + (1 - is_x) * ph[1] + ph[2];
          const std::size_t t = target[q];
          if ((is_x ? b[0] : b[2]) != 0U) set_bit(x, t);
          if ((is_x ? b[1] : b[3]) != 0U) set_bit(z, t);
          word &= word - 1ULL;
        }
      }
      logical_phase[i] = phase & 3;
    });
    finish_logical(images_x, images_z, logical_phase, out);
    automorphism_plans();
    std::vector<Word> target_x(word_count(x_rows_.size()), 0ULL);
    std::vector<Word> target_z(word_count(z_rows_.size()), 0ULL);
    for (std::size_t s = 0; s < m_; ++s) {
      if ((out.stabilizer_phase[s] & 2) == 0) continue;
      set_bit(type_[s] == 0U ? target_x.data() : target_z.data(), local_index_[s]);
    }
    std::vector<Word> up_x(word_count(n_), 0ULL);
    std::vector<Word> up_z(word_count(n_), 0ULL);
    pzq_.solve(target_z.data(), up_x.data());
    px_.solve(target_x.data(), up_z.data());
    if (!canonical_) {
      if (rows_order_ == kInterleaved) throw std::invalid_argument("interleaved X and Z rows need the dense tableau");
      // The aligned tableau: each dual carries the logical components that make
      // it commute with the logicals, and the duals of the earlier rows add the
      // later checks that bring them to zero on those checks' pivots (the Z
      // pivots for X rows first, the X pivots for Z rows first).
      for (std::size_t j = 0; j < k_; ++j) {
        if (packed_words::dot_parity_words(lz_.row(j), up_x.data(), lz_.words) != 0) {
          packed_words::xor_words(up_x.data(), lx_.row(j), lx_.words);
        }
        if (packed_words::dot_parity_words(lx_.row(j), up_z.data(), lx_.words) != 0) {
          packed_words::xor_words(up_z.data(), lz_.row(j), lz_.words);
        }
      }
      const bool x_first = rows_order_ == kXFirst;
      const Plan &later = x_first ? pzq_ : px_;
      Word *earlier = x_first ? up_z.data() : up_x.data();
      std::vector<Word> pivot_values(word_count(later.rank), 0ULL);
      for (std::size_t i = 0; i < later.rank; ++i) {
        if (get_bit(earlier, later.pivots[i])) set_bit(pivot_values.data(), i);
      }
      for (std::size_t i = 0; i < later.rank; ++i) {
        if (get_bit(pivot_values.data(), i)) packed_words::xor_words(earlier, later.reduced.row(i), later.reduced.words);
      }
    }
    // A negative logical image is corrected by its partner logical.
    for (std::size_t j = 0; j < k_; ++j) {
      if ((out.logical_phase[j] & 2) != 0) packed_words::xor_words(up_z.data(), lz_.row(j), lz_.words);
      if ((out.logical_phase[k_ + j] & 2) != 0) packed_words::xor_words(up_x.data(), lx_.row(j), lx_.words);
    }
    write_up(up_x, up_z, out);
    return out;
  }

 private:
  struct Layer {
    std::vector<std::uint32_t> partner;  // partner[q] = perm[q]
    std::vector<std::int8_t> frame;
    std::vector<std::uint8_t> gated;  // two-cycle or diagonal fixed point
    std::vector<Word> mask_x, mask_y, mask_diag;  // gated qubits in the X / Y frame; diagonal fixed points
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;  // (a, b), a < b
  };

  struct Scratch {
    explicit Scratch(const Context &ctx)
        : syndrome(ctx.m_, 0U), seen(ctx.m_, 0U), label(2U * ctx.lz_col_.words, 0ULL) {}
    std::vector<std::uint8_t> syndrome;
    std::vector<std::uint8_t> seen;
    std::vector<std::uint32_t> touched;
    std::vector<Word> label;  // commutation with LZ, then with LX
    std::vector<std::pair<std::uint32_t, std::uint8_t>> paulis;  // (qubit, x | z << 1)
  };

  struct Check {
    bool in_stabilizers = false;
    bool label_zero = false;
    int phase = 0;
  };

  Bits check_matrix(const std::vector<std::uint32_t> &rows) const {
    Bits out(rows.size(), n_);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      for (std::uint32_t j = ptr_[rows[i]]; j < ptr_[rows[i] + 1U]; ++j) flip_bit(out.row(i), index_[j]);
    }
    return out;
  }

  bool commute_with_checks() const {
    std::vector<Word> label(lz_col_.words, 0ULL);
    for (std::size_t s = 0; s < m_; ++s) {
      const Bits &columns = type_[s] == 0U ? lz_col_ : lx_col_;
      std::fill(label.begin(), label.end(), 0ULL);
      for (std::uint32_t j = ptr_[s]; j < ptr_[s + 1U]; ++j) {
        packed_words::xor_words(label.data(), columns.row(index_[j]), columns.words);
      }
      if (any_word(label.data(), label.size())) return false;
    }
    return true;
  }

  // The Z checks reduced with pivots outside the X pivots (the canonical
  // automorphism tableau) and whether LX, LZ are that tableau's logicals.
  void automorphism_plans() const {
    std::call_once(automorphism_once_, [this]() {
      std::vector<bool> is_x_pivot(n_, false);
      for (std::uint32_t p : px_.pivots) is_x_pivot[p] = true;
      std::vector<long long> outside;
      for (std::size_t q = 0; q < n_; ++q) {
        if (!is_x_pivot[q]) outside.push_back(static_cast<long long>(q));
      }
      pzq_ = make_plan(hz_, &outside);
      canonical_ = canonical_logicals(is_x_pivot);
    });
  }

  // Whether LX, LZ are the logicals of the canonical stabilizer tableau, which
  // the automorphism actions keep when the supplied logicals equal them.
  bool canonical_logicals(const std::vector<bool> &is_x_pivot) const {
    std::vector<bool> taken(is_x_pivot);
    for (std::uint32_t q : pzq_.pivots) taken[q] = true;
    std::vector<std::size_t> free;
    for (std::size_t q = 0; q < n_; ++q) {
      if (!taken[q]) free.push_back(q);
    }
    if (free.size() != k_) return false;
    std::vector<Word> row(word_count(n_), 0ULL);
    for (std::size_t i = 0; i < k_; ++i) {
      const std::size_t c = free[i];
      std::fill(row.begin(), row.end(), 0ULL);
      set_bit(row.data(), c);
      for (std::size_t j = 0; j < pzq_.rank; ++j) {
        if (get_bit(pzq_.reduced.row(j), c)) set_bit(row.data(), pzq_.pivots[j]);
      }
      if (!std::equal(row.begin(), row.end(), lx_.row(i))) return false;
      std::fill(row.begin(), row.end(), 0ULL);
      set_bit(row.data(), c);
      for (std::size_t j = 0; j < px_.rank; ++j) {
        if (get_bit(px_.reduced.row(j), c)) set_bit(row.data(), px_.pivots[j]);
      }
      if (!std::equal(row.begin(), row.end(), lz_.row(i))) return false;
    }
    return true;
  }

  Layer make_layer(const std::int64_t *perm, const std::int8_t *frames, const std::uint8_t *diag) const {
    Layer layer;
    layer.partner.resize(n_);
    layer.frame.assign(frames, frames + n_);
    layer.gated.assign(n_, 0U);
    const std::size_t wn = word_count(n_);
    layer.mask_x.assign(wn, 0ULL);
    layer.mask_y.assign(wn, 0ULL);
    layer.mask_diag.assign(wn, 0ULL);
    for (std::size_t q = 0; q < n_; ++q) {
      const std::int64_t p = perm[q];
      if (p < 0 || static_cast<std::size_t>(p) >= n_) throw std::invalid_argument("layer permutation out of range");
      if (frames[q] < 0 || frames[q] > 2) throw std::invalid_argument("layer frame must be 0, 1 or 2");
      layer.partner[q] = static_cast<std::uint32_t>(p);
    }
    for (std::size_t q = 0; q < n_; ++q) {
      const std::size_t p = layer.partner[q];
      if (layer.partner[p] != q) throw std::invalid_argument("layer permutation is not an involution");
      if (p != q) {
        layer.gated[q] = 1U;
        if (q < p) layer.pairs.emplace_back(static_cast<std::uint32_t>(q), static_cast<std::uint32_t>(p));
      } else if (diag[q] != 0U) {
        layer.gated[q] = 1U;
        set_bit(layer.mask_diag.data(), q);
      }
      if (layer.gated[q] != 0U) {
        if (frames[q] == 1) set_bit(layer.mask_x.data(), q);
        if (frames[q] == 2) set_bit(layer.mask_y.data(), q);
      }
    }
    return layer;
  }

  // The image of check s, its phase and whether it lies in the stabilizer group.
  // Ungated qubits are unchanged: their basis changes cancel exactly.
  Check image_check(const Layer &layer, std::size_t s, Scratch &scratch) const {
    auto &paulis = scratch.paulis;
    paulis.clear();
    const std::uint8_t start = type_[s] == 0U ? 1U : 2U;
    int phase = 0;
    for (std::uint32_t j = ptr_[s]; j < ptr_[s + 1U]; ++j) {
      const std::uint32_t q = index_[j];
      if (layer.gated[q] == 0U) continue;
      paulis.emplace_back(q, start);
    }
    // Into the Z frame.
    for (auto &entry : paulis) entry.second = to_z_frame(layer.frame[entry.first], entry.second, phase);
    // The S/CZ core: phase diag.x + 2 sum_{pairs} x_a x_b, then z += x M.
    const std::size_t count = paulis.size();
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t q = paulis[i].first;
      if ((paulis[i].second & 1U) == 0U) continue;
      const std::uint32_t p = layer.partner[q];
      if (p == q) {
        phase += 1;
        paulis[i].second ^= 2U;
        continue;
      }
      // Pair (q, p): the 2 x_q x_p term once per pair, and Z added on p.
      bool found = false;
      for (std::size_t j = 0; j < paulis.size(); ++j) {
        if (paulis[j].first != p) continue;
        found = true;
        if (j < count && (paulis[j].second & 1U) != 0U && q < p) phase += 2;
        paulis[j].second ^= 2U;
        break;
      }
      if (!found) paulis.emplace_back(p, std::uint8_t{2U});
    }
    for (auto &entry : paulis) entry.second = from_z_frame(layer.frame[entry.first], entry.second, phase);
    // Syndrome and label of the gated part; the ungated part is the check itself.
    Check out;
    out.phase = phase;
    std::fill(scratch.label.begin(), scratch.label.end(), 0ULL);
    scratch.touched.clear();
    for (const auto &entry : paulis) {
      const std::uint32_t q = entry.first;
      bool x = (entry.second & 1U) != 0U;
      bool z = (entry.second & 2U) != 0U;
      // Remove the check's own Pauli on gated qubits (the check is in the group).
      const bool own = in_support(s, q);
      if (own) {
        if (type_[s] == 0U) x = !x;
        else z = !z;
      }
      if (x) {
        for (std::uint32_t j = z_of_ptr_[q]; j < z_of_ptr_[q + 1U]; ++j) touch(scratch, z_of_[j]);
        packed_words::xor_words(scratch.label.data(), lz_col_.row(q), lz_col_.words);
      }
      if (z) {
        for (std::uint32_t j = x_of_ptr_[q]; j < x_of_ptr_[q + 1U]; ++j) touch(scratch, x_of_[j]);
        packed_words::xor_words(scratch.label.data() + lz_col_.words, lx_col_.row(q), lx_col_.words);
      }
    }
    bool syndrome_zero = true;
    for (std::uint32_t row : scratch.touched) {
      if (scratch.syndrome[row] != 0U) syndrome_zero = false;
      scratch.syndrome[row] = 0U;
      scratch.seen[row] = 0U;
    }
    out.label_zero = !any_word(scratch.label.data(), scratch.label.size());
    out.in_stabilizers = syndrome_zero && out.label_zero;
    return out;
  }

  static void touch(Scratch &scratch, std::uint32_t row) {
    if (scratch.seen[row] == 0U) {
      scratch.seen[row] = 1U;
      scratch.touched.push_back(row);
    }
    scratch.syndrome[row] ^= 1U;
  }

  bool in_support(std::size_t s, std::uint32_t q) const {
    const auto first = index_.begin() + ptr_[s];
    const auto last = index_.begin() + ptr_[s + 1U];
    return std::binary_search(first, last, q);
  }

  // Basis change of one Pauli (bit 0 = x, bit 1 = z) into the Z frame (H for the
  // X frame, sqrt_x for the Y frame) and back (H, sqrt_x_dag), with their phases.
  static std::uint8_t to_z_frame(std::int8_t frame, std::uint8_t pauli, int &phase) {
    const int x = pauli & 1U;
    const int z = (pauli >> 1U) & 1U;
    if (frame == 1) {
      phase += 2 * (x & z);
      return static_cast<std::uint8_t>(z | (x << 1));
    }
    if (frame == 2) {
      phase += 3 * z;
      return static_cast<std::uint8_t>((x ^ z) | (z << 1));
    }
    return pauli;
  }

  static std::uint8_t from_z_frame(std::int8_t frame, std::uint8_t pauli, int &phase) {
    const int x = pauli & 1U;
    const int z = (pauli >> 1U) & 1U;
    if (frame == 1) {
      phase += 2 * (x & z);
      return static_cast<std::uint8_t>(z | (x << 1));
    }
    if (frame == 2) {
      phase += z;
      return static_cast<std::uint8_t>((x ^ z) | (z << 1));
    }
    return pauli;
  }

  static void toggle_z_frame_words(const Layer &layer, Word *x, Word *z, std::size_t wn) {
    for (std::size_t w = 0; w < wn; ++w) {
      const Word swap = (x[w] ^ z[w]) & layer.mask_x[w];
      x[w] ^= swap;
      z[w] ^= swap;
      x[w] ^= z[w] & layer.mask_y[w];
    }
  }

  // Apply the layer to one packed Pauli row in place; returns its phase increment mod 4.
  int apply_layer_dense(const Layer &layer, Word *x, Word *z) const {
    const std::size_t wn = lx_.words;
    int phase = 0;
    // Into the Z frame: H on the X frame, sqrt_x on the Y frame.
    phase += 2 * dot_parity_and3(x, z, layer.mask_x.data(), wn);
    phase += 3 * popcount_and(z, layer.mask_y.data(), wn);
    toggle_z_frame_words(layer, x, z, wn);
    // Core: phase diag.x + 2 sum_pairs x_a x_b; z += x M.
    phase += popcount_and(x, layer.mask_diag.data(), wn);
    for (const auto &pair : layer.pairs) {
      const bool xa = get_bit(x, pair.first);
      const bool xb = get_bit(x, pair.second);
      if (xa && xb) phase += 2;
      if (xa) flip_bit(z, pair.second);
      if (xb) flip_bit(z, pair.first);
    }
    for (std::size_t w = 0; w < wn; ++w) z[w] ^= x[w] & layer.mask_diag[w];
    // Back: H on the X frame, sqrt_x_dag on the Y frame.
    phase += 2 * dot_parity_and3(x, z, layer.mask_x.data(), wn);
    phase += popcount_and(z, layer.mask_y.data(), wn);
    toggle_z_frame_words(layer, x, z, wn);
    return phase & 3;
  }

  // The logical action rows [x LZ^T | z LX^T] of the images, and their residuals.
  void finish_logical(const Bits &images_x, const Bits &images_z, const std::vector<int> &phase,
                      LayerResult &out) const {
    const Bits c = multiply(images_x, lz_col_, threads_);
    const Bits d = multiply(images_z, lx_col_, threads_);
    out.uact = Bits(2U * k_, 2U * k_);
    out.logical_phase.assign(2U * k_, 0);
    for (std::size_t i = 0; i < 2U * k_; ++i) {
      Word *row = out.uact.row(i);
      for (std::size_t j = 0; j < k_; ++j) {
        if (get_bit(c.row(i), j)) set_bit(row, j);
        if (get_bit(d.row(i), j)) set_bit(row, k_ + j);
      }
      const int overlap = popcount_and(c.row(i), d.row(i), c.words);
      out.logical_phase[i] = static_cast<std::int8_t>(((phase[i] - overlap) % 4 + 4) % 4);
    }
  }

  void write_up(const std::vector<Word> &up_x, const std::vector<Word> &up_z, LayerResult &out) const {
    out.up.assign(2U * n_, 0U);
    for (std::size_t q = 0; q < n_; ++q) {
      out.up[q] = get_bit(up_x.data(), q) ? 1U : 0U;
      out.up[n_ + q] = get_bit(up_z.data(), q) ? 1U : 0U;
    }
    out.up_logical_comm.assign(2U * k_, 0U);
    for (std::size_t j = 0; j < k_; ++j) {
      out.up_logical_comm[j] =
          static_cast<std::uint8_t>(packed_words::dot_parity_words(lx_.row(j), up_z.data(), lx_.words));
      out.up_logical_comm[k_ + j] =
          static_cast<std::uint8_t>(packed_words::dot_parity_words(lz_.row(j), up_x.data(), lz_.words));
    }
  }

  std::size_t n_ = 0;
  std::size_t k_ = 0;
  std::size_t m_ = 0;
  int threads_ = 1;
  LocalCliffords local_{};
  std::vector<std::uint8_t> type_;
  std::vector<std::uint32_t> ptr_, index_, local_index_;
  std::vector<std::uint32_t> x_rows_, z_rows_;
  std::vector<std::uint32_t> x_of_ptr_, x_of_, z_of_ptr_, z_of_;
  Bits lx_, lz_, lx_col_, lz_col_;
  bool paired_ = false;
  static constexpr int kXFirst = 0;
  static constexpr int kZFirst = 1;
  static constexpr int kInterleaved = 2;
  int rows_order_ = kXFirst;
  mutable bool canonical_ = false;
  Bits hx_, hz_;
  Plan px_, pz_;
  mutable Plan pxl_, pzl_, pzq_;
  mutable std::once_flag byproduct_once_, automorphism_once_, system_once_;
  mutable System system_;
};

}  // namespace fold_css
