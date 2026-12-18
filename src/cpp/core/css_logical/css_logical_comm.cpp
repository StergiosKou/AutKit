// css_logical_comm.cpp
// Native CSS-logical commutator helpers used by the Python binding layer and the
// diagonal gate family.
// Ported from CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster, who
// licenses this code to autkit under the MIT License.

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../io/binary_io.hpp"
#include "../low_weight/packed_weight.hpp"
#include "../io/cli.hpp"
#include "css_logical_common.hpp"
#include "css_logical_orbit.hpp"
#include "css_logical_environment.hpp"
#include "css_logical_native_types.hpp"
#include "css_logical_profile_timer.hpp"
#include "../io/json.hpp"
#include "../parallel/for_each_index.hpp"

using Row = std::vector<std::uint8_t>;
using Matrix = std::vector<Row>;
using IntRow = std::vector<long long>;
using IntMatrix = std::vector<IntRow>;
using PackedRow = std::vector<std::uint64_t>;
using PackedMatrix = std::vector<PackedRow>;
using native_common::json_escape;
using native_common::parse_ascii_i64;
using native_common::parse_ascii_int;

struct Config {
  std::string sx_path;
  std::string lx_path;
  std::string sz_path;
  long long qubits = -1LL;
  int t = 3;
  int threads = 0;
  std::string action_storage = "auto";
  bool profile = false;
  bool quiet = true;
};

// The profile contract is owned by css_logical_native_types.hpp; the helpers in
// this TU fill the canonical struct directly.
using CommProfile = css_logical_native::CommProfile;

static Matrix read_binary_matrix(const std::string &path) {
  return native_common::read_dense_binary_matrix_file<Matrix, Row>(path);
}

// Howell-form helpers from css_logical_common.hpp; their rows are
// `std::vector<long long>`, this TU's `IntRow`.
using css_logical::add_mod;
using css_logical::get_howell;
using css_logical::get_howell_prefix;
using css_logical::is_zero_row;
using css_logical::log2_pow2;
using css_logical::mod_pos;
using css_logical::mul_mod;

static IntMatrix zeros_matrix(std::size_t rows, std::size_t cols) {
  return IntMatrix(rows, IntRow(cols, 0LL));
}

static IntMatrix identity_matrix(std::size_t n) {
  IntMatrix I(n, IntRow(n, 0LL));
  for (std::size_t i = 0; i < n; ++i) {
    I[i][i] = 1LL;
  }
  return I;
}

static IntMatrix transpose(const IntMatrix &A) {
  if (A.empty()) {
    return IntMatrix();
  }
  const std::size_t rows = A.size();
  const std::size_t cols = A.front().size();
  IntMatrix out(cols, IntRow(rows, 0LL));
  for (std::size_t i = 0; i < rows; ++i) {
    if (A[i].size() != cols) {
      throw std::runtime_error("inconsistent integer matrix row widths");
    }
    for (std::size_t j = 0; j < cols; ++j) {
      out[j][i] = A[i][j];
    }
  }
  return out;
}

static IntMatrix hstack(const IntMatrix &A, const IntMatrix &B) {
  const std::size_t rows = std::max(A.size(), B.size());
  if (rows == 0U) {
    return IntMatrix();
  }
  const std::size_t a_cols = A.empty() ? 0U : A.front().size();
  const std::size_t b_cols = B.empty() ? 0U : B.front().size();
  IntMatrix out(rows, IntRow(a_cols + b_cols, 0LL));
  if (!A.empty() && A.size() != rows) {
    throw std::runtime_error("hstack row mismatch");
  }
  if (!B.empty() && B.size() != rows) {
    throw std::runtime_error("hstack row mismatch");
  }
  for (std::size_t i = 0; i < rows; ++i) {
    if (!A.empty()) {
      if (A[i].size() != a_cols) {
        throw std::runtime_error("inconsistent integer matrix row widths");
      }
      std::copy(A[i].begin(), A[i].end(), out[i].begin());
    }
    if (!B.empty()) {
      if (B[i].size() != b_cols) {
        throw std::runtime_error("inconsistent integer matrix row widths");
      }
      std::copy(B[i].begin(), B[i].end(), out[i].begin() + static_cast<std::ptrdiff_t>(a_cols));
    }
  }
  return out;
}

static IntMatrix vstack(const IntMatrix &A, const IntMatrix &B) {
  if (A.empty()) {
    return B;
  }
  if (B.empty()) {
    return A;
  }
  const std::size_t cols = A.front().size();
  if (B.front().size() != cols) {
    throw std::runtime_error("vstack column mismatch");
  }
  IntMatrix out = A;
  out.insert(out.end(), B.begin(), B.end());
  return out;
}

// The kernel rows of `[A^T | I]` by the word-level elimination: the rows that
// the elimination over the `A^T` columns leaves zero there span the kernel
// `{y : A y^T = 0}` (the Howell property), whatever rows represent it.
template <typename W>
static IntMatrix kernel_rows_pow2(const IntMatrix &A, long long N, int bits) {
  const std::size_t r = A.size();
  const std::size_t n = A.front().size();
  css_logical::pow2::Rows<W> rows(r + n, n + r, bits);
  for (std::size_t j = 0; j < n; ++j) {
    W *row = rows.row(rows.append());
    for (std::size_t i = 0; i < r; ++i) {
      row[i] = static_cast<W>(mod_pos(A[i][j], N));
    }
    row[r + j] = W{1};
  }
  std::vector<int> pivot;
  std::vector<int> pivot_bits;
  std::vector<std::size_t> rest;
  css_logical::pow2::forward_eliminate(rows, 0U, r, {}, pivot, pivot_bits, rest);
  IntMatrix K;
  K.reserve(rest.size());
  for (const std::size_t i : rest) {
    const W *row = rows.row(i);
    K.emplace_back(row + r, row + r + n);
  }
  return K;
}

static IntMatrix kernel_basis(const IntMatrix &A, long long N) {
  if (A.empty()) {
    return identity_matrix(0U);
  }
  const int bits = css_logical::pow2::modulus_bits(N);
  if (bits <= 0) {
    throw std::runtime_error("kernel modulus must be a power of two");
  }
  const std::size_t n = A.front().size();
  if (!std::all_of(A.begin(), A.end(), [n](const IntRow &row) { return row.size() == n; })) {
    throw std::runtime_error("inconsistent integer matrix row widths");
  }
  if (n == 0U) {
    return IntMatrix();
  }
  // The reduced Howell form below is unique, so any spanning rows of the
  // kernel give the same basis.
  const IntMatrix K = css_logical::pow2::dispatch_word(
      bits, [&](auto word) { return kernel_rows_pow2<decltype(word)>(A, N, bits); });
  return K.empty() ? IntMatrix() : get_howell(K, N);
}

static IntMatrix matmul_mod(const IntMatrix &A, const IntMatrix &B, long long N) {
  if (A.empty()) {
    return IntMatrix();
  }
  const std::size_t rows = A.size();
  const std::size_t inner = A.front().size();
  const std::size_t cols = B.empty() ? 0U : B.front().size();
  if (!B.empty() && B.size() != inner) {
    throw std::runtime_error("matmul shape mismatch");
  }
  IntMatrix out(rows, IntRow(cols, 0LL));
  // The only caller, `ns_intersection_pair`, provides Howell-form matrices
  // whose entries are already in [0, N), so only the accumulator is reduced.
  native_parallel::for_each_index(static_cast<int>(rows), rows * cols > 4096, [&](int i) {
    for (std::size_t k = 0; k < inner; ++k) {
      const long long a = A[static_cast<std::size_t>(i)][k];
      if (a == 0LL) {
        continue;
      }
      for (std::size_t j = 0; j < cols; ++j) {
        out[static_cast<std::size_t>(i)][j] =
            add_mod(
                out[static_cast<std::size_t>(i)][j],
                mul_mod(a, B[k][j], N),
                N);
      }
    }
  });
  return out;
}

static IntMatrix ns_intersection_pair(const IntMatrix &A_in, const IntMatrix &B_in, long long N) {
  if (A_in.empty() || B_in.empty()) {
    return IntMatrix();
  }
  IntMatrix A = A_in;
  IntMatrix B = B_in;
  if (B.size() < A.size()) {
    std::swap(A, B);
  }
  const IntMatrix AB = vstack(A, B);
  const IntMatrix Kt = kernel_basis(transpose(AB), N);
  const IntMatrix A0 = vstack(A, zeros_matrix(B.size(), A.front().size()));
  const IntMatrix C = matmul_mod(Kt, A0, N);
  return get_howell(C, N);
}

static IntMatrix ns_intersection_many(std::vector<IntMatrix> spaces, long long N) {
  if (spaces.empty()) {
    return IntMatrix();
  }
  while (spaces.size() > 1U) {
    std::vector<IntMatrix> next((spaces.size() + 1U) / 2U);
    native_parallel::for_each_index(static_cast<int>(spaces.size() / 2U), spaces.size() > 2U, [&](int i) {
      next[static_cast<std::size_t>(i)] =
          ns_intersection_pair(spaces[static_cast<std::size_t>(2 * i)],
                               spaces[static_cast<std::size_t>(2 * i + 1)], N);
    });
    if ((spaces.size() & 1U) != 0U) {
      next.back() = spaces.back();
    }
    spaces.swap(next);
  }
  return spaces.front();
}

static IntMatrix bin_to_int_matrix(const Matrix &M) {
  IntMatrix out(M.size());
  for (std::size_t i = 0; i < M.size(); ++i) {
    out[i].reserve(M[i].size());
    for (std::uint8_t x : M[i]) {
      out[i].push_back(static_cast<long long>(x & 1U));
    }
  }
  return out;
}

static void orbit2dist_rec(const Matrix &M, int choose, int start, Row &cur, Matrix &out) {
  if (choose == 0) {
    out.push_back(cur);
    return;
  }
  const int rows = static_cast<int>(M.size());
  for (int i = start; i <= rows - choose; ++i) {
    for (std::size_t j = 0; j < cur.size(); ++j) {
      cur[j] ^= M[static_cast<std::size_t>(i)][j];
    }
    orbit2dist_rec(M, choose - 1, i + 1, cur, out);
    for (std::size_t j = 0; j < cur.size(); ++j) {
      cur[j] ^= M[static_cast<std::size_t>(i)][j];
    }
  }
}

static Matrix orbit2dist(const Matrix &M, int t) {
  if (M.empty()) {
    return Matrix(1U, Row());
  }
  const std::size_t cols = M.front().size();
  Row cur(cols, 0U);
  Matrix out;
  out.push_back(cur);
  const int limit = std::min(t, static_cast<int>(M.size()));
  for (int weight = 1; weight <= limit; ++weight) {
    orbit2dist_rec(M, weight, 0, cur, out);
  }
  return out;
}

// Exact compact form of the level-3 K_M input. The uncompressed definition builds
// [xor(S), 1] for every |S|<=2 over Z4. Its row module is generated by [0,1],
// [g,0], and [2(g&h),0], because g xor h = g+h-2(g&h). Pair
// intersections matter only modulo two, so a GF(2) row basis (rank <= n)
// preserves the exact Z4 kernel while avoiding the O(m^2*n) materialization.
static IntMatrix compute_km_quadratic_compact(const Matrix &M, CommProfile &prof) {
  const std::size_t n = M.empty() ? 0U : M.front().size();
  const PackedMatrix packed = css_logical::pack_rows<PackedMatrix>(M);
  const std::size_t words = (n + 63U) / 64U;
  low_weight::IncrementalPackedRank pair_basis(words, static_cast<int>(n));
  PackedRow intersection(words, 0ULL);
  for (std::size_t i = 0; i < packed.size() && static_cast<std::size_t>(pair_basis.rank()) < n; ++i) {
    for (std::size_t j = i + 1U; j < packed.size() && static_cast<std::size_t>(pair_basis.rank()) < n; ++j) {
      for (std::size_t w = 0; w < words; ++w) {
        intersection[w] = packed[i][w] & packed[j][w];
      }
      pair_basis.insert(intersection.data());
    }
  }
  const std::size_t pair_rank = static_cast<std::size_t>(pair_basis.rank());

  IntMatrix constraints;
  constraints.reserve(1U + M.size() + pair_rank);
  IntRow phase_row(n + 1U, 0LL);
  phase_row[n] = 1LL;
  constraints.push_back(std::move(phase_row));
  for (const Row &row : M) {
    IntRow constraint(n + 1U, 0LL);
    for (std::size_t c = 0; c < n; ++c) {
      constraint[c] = static_cast<long long>(row[c] & 1U);
    }
    constraints.push_back(std::move(constraint));
  }
  pair_basis.for_each_row_by_pivot([&](const std::uint64_t *row) {
    IntRow constraint(n + 1U, 0LL);
    for (std::size_t w = 0; w < words; ++w) {
      for (std::uint64_t word = row[w]; word != 0ULL; word &= (word - 1ULL)) {
        constraint[w * 64U + static_cast<std::size_t>(__builtin_ctzll(word))] = 2LL;
      }
    }
    constraints.push_back(std::move(constraint));
  });
  prof.km_constraint_rows = constraints.size();
  return kernel_basis(constraints, 4LL);
}

using OrbitData = css_logical::OrbitData<PackedMatrix, Matrix>;

static bool is_pauli_phase_module(const IntMatrix &rows, long long N) {
  const long long scale = N / 2LL;
  for (const IntRow &row : rows) {
    for (long long value : row) {
      const long long reduced = mod_pos(value, N);
      if (reduced != 0LL && reduced != scale) {
        return false;
      }
    }
  }
  return true;
}

static IntMatrix compute_pauli_logical_signature(const IntMatrix &rows,
                                                 const Matrix &LX,
                                                 long long N) {
  const long long scale = N / 2LL;
  const std::size_t n = rows.empty() ? (LX.empty() ? 0U : LX.front().size()) : rows.front().size();
  const std::size_t words = (n + 63U) / 64U;
  const PackedMatrix lx_packed = css_logical::pack_rows<PackedMatrix>(LX);
  IntMatrix out(rows.size(), IntRow(LX.size(), 0LL));
  native_parallel::for_each_index(static_cast<int>(rows.size()), rows.size() * LX.size() > 4096U, [&](int row_i) {
    PackedRow z_packed(words, 0ULL);
    for (std::size_t c = 0; c < n; ++c) {
      if (mod_pos(rows[static_cast<std::size_t>(row_i)][c], N) == scale) {
        z_packed[c / 64U] |= (1ULL << (c % 64U));
      }
    }
    for (std::size_t logical_i = 0; logical_i < LX.size(); ++logical_i) {
      unsigned parity = 0U;
      for (std::size_t w = 0; w < words; ++w) {
        parity ^= static_cast<unsigned>(packed_popcount::popcount64(z_packed[w] & lx_packed[logical_i][w]) & 1);
      }
      out[static_cast<std::size_t>(row_i)][logical_i] = parity != 0U ? scale : 0LL;
    }
  });
  return out;
}

static void split_action_howell(const IntMatrix &H,
                                std::size_t q_cols,
                                std::size_t z_cols,
                                long long N,
                                css_logical_native::CommResult &result) {
  for (const IntRow &row : H) {
    if (row.size() != q_cols + z_cols) {
      throw std::runtime_error("unexpected Howell row width");
    }
    bool q_nonzero = false;
    IntRow q(q_cols, 0LL);
    IntRow z(z_cols, 0LL);
    for (std::size_t i = 0; i < q_cols; ++i) {
      q[i] = mod_pos(row[i], N);
      q_nonzero = q_nonzero || q[i] != 0LL;
    }
    for (std::size_t i = 0; i < z_cols; ++i) {
      z[i] = mod_pos(row[q_cols + i], N);
    }
    if (is_zero_row(z)) {
      continue;
    }
    if (q_nonzero) {
      result.q_list.push_back(std::move(q));
      result.k_l.push_back(std::move(z));
    } else {
      result.k_m.push_back(std::move(z));
    }
  }
}

static IntMatrix compute_km(const Matrix &SX, const Matrix &LX, long long N, CommProfile &prof) {
  Matrix SXLX = SX;
  SXLX.insert(SXLX.end(), LX.begin(), LX.end());
  const int t = log2_pow2(N);
  prof.orbit_rows = css_logical::orbit_count_saturating(SXLX.size(), t);
  IntMatrix out;
  if (N == 4LL) {
    out = compute_km_quadratic_compact(SXLX, prof);
    prof.km_strategy = "li_kernel_intersection_basis";
  } else {
    constexpr std::size_t kMaxDenseKmOrbitRows = 250000U;
    if (prof.orbit_rows > kMaxDenseKmOrbitRows) {
      throw std::runtime_error(
          "dense CSS-logical K_M subset count exceeds memory cap at level > 3; "
          "use a smaller stabilizer/logical basis or request level <= 3");
    }
    const Matrix orbit = orbit2dist(SXLX, t);
    IntMatrix A = bin_to_int_matrix(orbit);
    for (IntRow &row : A) {
      row.push_back(1LL);
    }
    prof.km_constraint_rows = A.size();
    out = kernel_basis(A, N);
    prof.km_strategy = "li_kernel";
  }
  return out;
}

static IntMatrix compute_km_with_sz(const Matrix &SX,
                                    const Matrix &LX,
                                    const Matrix &SZ,
                                    std::size_t n,
                                    long long N,
                                    CommProfile &prof) {
  IntMatrix out;
  if (N == 2LL) {
    out = IntMatrix(1U, IntRow(n + 1U, 0LL));
    prof.km_strategy = "t1_zero";
  } else if (N == 4LL && !SZ.empty()) {
    out.reserve(SZ.size());
    for (const Row &z : SZ) {
      IntRow row;
      row.reserve(z.size() + 1U);
      for (std::uint8_t bit : z) {
        row.push_back(static_cast<long long>(bit & 1U) * 2LL);
      }
      row.push_back(0LL);
      out.push_back(std::move(row));
    }
    prof.km_strategy = "sz_shortcut";
  } else {
    const IntMatrix km_half = compute_km(SX, LX, N / 2LL, prof);
    out = km_half;
    for (IntRow &row : out) {
      for (long long &x : row) {
        x *= 2LL;
      }
    }
  }
  return out;
}

static IntMatrix comm_z(const Row &x, const IntMatrix &K_M, long long N) {
  const std::size_t n = x.size();
  std::vector<int> xset;
  xset.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (x[i] != 0U) {
      xset.push_back(static_cast<int>(i));
    }
  }
  if (xset.empty()) {
    return identity_matrix(n);
  }
  IntMatrix Ix(xset.size(), IntRow(n, 0LL));
  for (std::size_t r = 0; r < xset.size(); ++r) {
    Ix[r][static_cast<std::size_t>(xset[r])] = 1LL;
  }
  IntMatrix Rx(xset.size(), IntRow(n + 1U, 0LL));
  for (std::size_t r = 0; r < xset.size(); ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      Rx[r][c] = (N - 2LL) * Ix[r][c];
    }
    Rx[r][n] = 1LL;
  }
  Rx = ns_intersection_pair(K_M, Rx, N);
  IntMatrix out;
  out.reserve(Rx.size() + xset.size() + n);
  const std::size_t adjusted_column =
      static_cast<std::size_t>(xset.back());
  const __int128 doubled_modulus = 2 * static_cast<__int128>(N);
  for (const IntRow &row : Rx) {
    __int128 sum = 0;
    for (std::size_t c = 0; c < n; ++c) {
      sum += static_cast<__int128>(row[c]);
    }
    IntRow z(n, 0LL);
    for (std::size_t c = 0; c < n; ++c) {
      __int128 value = static_cast<__int128>(row[c]);
      if (c == adjusted_column) {
        value += sum - 2 * static_cast<__int128>(row[n]);
      }
      // comm_z works modulo 2N before dividing by two. At level 62,
      // 2N == 2^63 is not representable as a positive signed long long;
      // reduce in the wide domain and only then narrow the quotient (< N).
      __int128 reduced = value % doubled_modulus;
      if (reduced < 0) {
        reduced += doubled_modulus;
      }
      z[c] = static_cast<long long>(reduced / 2);
    }
    out.push_back(std::move(z));
  }
  if ((N & 1LL) == 0LL && xset.size() > 1U) {
    const int last = xset.back();
    for (std::size_t r = 0; r + 1U < Ix.size(); ++r) {
      IntRow extra = Ix[r];
      extra[static_cast<std::size_t>(last)] = 1LL;
      for (long long &val : extra) {
        val *= (N / 2LL);
      }
      out.push_back(std::move(extra));
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (x[i] == 0U) {
      IntRow extra(n, 0LL);
      extra[i] = 1LL;
      out.push_back(std::move(extra));
    }
  }
  return out;
}

static IntMatrix diag_lo_comm(const Matrix &SX,
                              const IntMatrix &K_M,
                              std::size_t n,
                              long long N,
                              std::size_t requested_batch_size,
                              CommProfile &prof) {
  if (SX.empty()) {
    // No X checks constrain the commutator: every diagonal vector qualifies.
    prof.comm_spaces = 0U;
    return identity_matrix(n);
  }
  // Building every n-wide commutator space at once makes peak memory grow as
  // O(|SX|*n^2).  Reduce bounded batches immediately, retaining OpenMP within
  // each batch while keeping only one accumulated intersection alive.
  // Sixteen exposes useful parallelism without retaining one space per SX
  // row.
  std::size_t batch_size = requested_batch_size;
  batch_size = std::max<std::size_t>(1U, std::min(batch_size, SX.size()));
  std::vector<IntMatrix> partials;
  std::vector<bool> occupied_levels;
  for (std::size_t start_i = 0U; start_i < SX.size(); start_i += batch_size) {
    const std::size_t count = std::min(batch_size, SX.size() - start_i);
    std::vector<IntMatrix> spaces(count);
    native_parallel::for_each_index(static_cast<int>(count), count > 1U, [&](int i) {
      spaces[static_cast<std::size_t>(i)] =
          comm_z(SX[start_i + static_cast<std::size_t>(i)], K_M, N);
    });
    IntMatrix carry = ns_intersection_many(std::move(spaces), N);
    std::size_t merge_level = 0U;
    while (merge_level < occupied_levels.size() && occupied_levels[merge_level]) {
      carry = ns_intersection_pair(partials[merge_level], carry, N);
      partials[merge_level].clear();
      occupied_levels[merge_level] = false;
      ++merge_level;
    }
    if (merge_level == partials.size()) {
      partials.emplace_back();
      occupied_levels.push_back(false);
    }
    partials[merge_level] = std::move(carry);
    occupied_levels[merge_level] = true;
  }
  IntMatrix accumulated;
  bool has_accumulated = false;
  for (std::size_t merge_level = 0U; merge_level < partials.size(); ++merge_level) {
    if (!occupied_levels[merge_level]) {
      continue;
    }
    if (!has_accumulated) {
      accumulated = std::move(partials[merge_level]);
      has_accumulated = true;
    } else {
      accumulated = ns_intersection_pair(accumulated, partials[merge_level], N);
    }
  }
  prof.comm_spaces = SX.size();
  return accumulated;
}


static void usage() {
  std::cerr
      << "Usage: css_logical_comm --sx <file> --lx <file> --t <int>\n"
      << "Options:\n"
      << "  --sx <file>       binary/text X-check matrix\n"
      << "  --lx <file>       binary/text X-logical matrix\n"
      << "  --sz <file>       binary/text Z-check matrix (optional)\n"
      << "  --qubits <int>    physical qubit count (default: width of the first non-empty matrix)\n"
      << "  --t <int>         Clifford hierarchy level\n"
      << "  --threads <int>   OpenMP threads (0 keeps the runtime default)\n"
      << "  --action-storage <auto|dense|compact>  logical-action storage (default auto)\n"
      << "  --profile         emit timing fields in JSON output\n"
      << "  --quiet           suppress stderr diagnostics (default)\n"
      << "  --verbose         allow stderr diagnostics\n";
}

static Config parse_args(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--sx") {
      cfg.sx_path = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--lx") {
      cfg.lx_path = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--sz") {
      cfg.sz_path = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--t") {
      cfg.t = parse_ascii_int(
          native_common::require_cli_value(i, argc, argv, arg),
          1, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--qubits") {
      cfg.qubits = static_cast<long long>(parse_ascii_i64(
          native_common::require_cli_value(i, argc, argv, arg),
          0, std::numeric_limits<long long>::max(), arg));
    } else if (arg == "--threads") {
      cfg.threads = parse_ascii_int(
          native_common::require_cli_value(i, argc, argv, arg),
          0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--action-storage") {
      cfg.action_storage = native_common::require_cli_value(i, argc, argv, arg);
    } else {
      native_common::handle_common_tail_option(arg, cfg.profile, cfg.quiet, usage);
    }
  }
  if (cfg.sx_path.empty() || cfg.lx_path.empty()) {
    throw std::runtime_error("--sx and --lx are required");
  }
  return cfg;
}

// Stabilizer rows reduced per commutator batch.
static constexpr std::size_t kCommBatchSize = 16U;

namespace css_logical_native {

CommIntMatrix howell_form(const CommIntMatrix &rows,
                          long long modulus,
                          std::size_t pivot_cols,
                          std::size_t r0) {
  if (modulus <= 0LL || (modulus & (modulus - 1LL)) != 0LL) {
    throw std::runtime_error("Howell modulus must be a positive power of two");
  }
  const std::size_t width = rows.empty() ? 0U : rows.front().size();
  // The eliminations take entries in [0, modulus): reduce the caller's rows.
  IntMatrix residues = rows;
  for (IntRow &row : residues) {
    for (long long &value : row) {
      value = mod_pos(value, modulus);
    }
  }
  // With every column a pivot column the reduced form is unique, and
  // `get_howell` takes the word-level elimination for it.
  IntMatrix reduced = pivot_cols >= width ? get_howell(residues, modulus, r0)
                                          : get_howell_prefix(residues, modulus, pivot_cols, r0);
  // The all-zero shortcut returns every input row; keep the prefix only.
  CommIntMatrix out;
  out.reserve(reduced.size());
  for (std::size_t i = 0U; i < reduced.size(); ++i) {
    if (i < r0 || !is_zero_row(reduced[i])) {
      out.push_back(std::move(reduced[i]));
    }
  }
  return out;
}

std::vector<std::size_t> module_extension_indices(const CommIntMatrix &rows,
                                                  const CommIntMatrix &seed,
                                                  long long modulus) {
  if (modulus <= 0LL || (modulus & (modulus - 1LL)) != 0LL) {
    throw std::runtime_error("module modulus must be a positive power of two");
  }
  std::size_t width = 0U;
  if (!rows.empty()) {
    width = rows.front().size();
  } else if (!seed.empty()) {
    width = seed.front().size();
  }
  for (const CommIntRow &row : rows) {
    if (row.size() != width) {
      throw std::runtime_error("inconsistent module row widths");
    }
  }
  for (const CommIntRow &row : seed) {
    if (row.size() != width) {
      throw std::runtime_error("inconsistent seed-module row widths");
    }
  }
  auto normalized_module = [modulus](const IntMatrix &matrix) {
    const IntMatrix howell = matrix.empty() ? IntMatrix() : get_howell(matrix, modulus);
    IntMatrix out;
    out.reserve(howell.size());
    for (const IntRow &row : howell) {
      if (!is_zero_row(row)) {
        out.push_back(row);
      }
    }
    return out;
  };
  IntMatrix span = normalized_module(seed);
  auto reduce_against_howell = [modulus, width](const IntMatrix &basis, IntRow cand) {
    for (std::size_t i = 0U; i < width; ++i) {
      cand[i] = mod_pos(cand[i], modulus);
    }
    for (const IntRow &basis_row : basis) {
      std::size_t piv = 0U;
      while (piv < width && basis_row[piv] == 0LL) {
        ++piv;
      }
      if (piv < width && cand[piv] >= basis_row[piv]) {
        const long long q = cand[piv] / basis_row[piv];
        for (std::size_t c = piv; c < width; ++c) {
          if (basis_row[c] != 0LL) {
            cand[c] = css_logical::sub_mod(cand[c], mul_mod(basis_row[c], q, modulus), modulus);
          }
        }
      }
    }
    return cand;
  };
  std::vector<std::size_t> indices;
  for (std::size_t i = 0U; i < rows.size(); ++i) {
    const IntRow reduced_cand = reduce_against_howell(span, rows[i]);
    if (is_zero_row(reduced_cand)) {
      continue;
    }
    const IntMatrix candidate = normalized_module(
        span.empty() ? IntMatrix{reduced_cand} : vstack(span, IntMatrix{reduced_cand}));
    if (candidate != span) {
      indices.push_back(i);
      span = candidate;
    }
  }
  return indices;
}

CommResult run_comm(const BinaryMatrix &SX,
                    const BinaryMatrix &LX,
                    const BinaryMatrix &SZ,
                    std::size_t physical_width,
                    int level,
                    bool collect_profile,
                    const CssLogicalRunControls &controls) {
  const OptionalProfileTimer total_timer(collect_profile);
  if (level < 1) {
    throw std::runtime_error("t must be >= 1");
  }
  if (level > 62) {
    throw std::runtime_error("t must be <= 62 for the signed 64-bit phase modulus");
  }
  const long long N = 1LL << level;
  const auto require_width = [physical_width](const BinaryMatrix &matrix, const char *message) {
    for (const BinaryRow &row : matrix) {
      if (row.size() != physical_width) {
        throw std::runtime_error(message);
      }
    }
  };
  require_width(SX, "SX width mismatch");
  require_width(LX, "LX width mismatch");
  require_width(SZ, "SZ width mismatch");

  CommProfile prof;
  const ScopedOmpThreads omp_scope(controls.thread_override);
  if (collect_profile) {
    prof.omp_threads = omp_scope.threads();
  }
  const std::size_t logical_orbit_count = css_logical::orbit_count_saturating(LX.size(), level);
  prof.logical_orbit = logical_orbit_count;
  prof.materialized_logical_orbit = css_logical::should_materialize_logical_orbit(
      LX.size(), physical_width, level, logical_orbit_count,
      controls.action_storage_mode);
  if (!prof.materialized_logical_orbit && level > 3) {
    throw std::runtime_error(
        "exact compact CSS-logical K_M is implemented through level 3; "
        "use a small dense input or request level <= 3");
  }
  const OptionalProfileTimer km_timer(collect_profile);
  const IntMatrix K_M_initial = compute_km_with_sz(SX, LX, SZ, physical_width, N, prof);
  prof.km_sec = km_timer.elapsed_seconds();
  const OptionalProfileTimer comm_timer(collect_profile);
  const IntMatrix K_L_raw = diag_lo_comm(
      SX, K_M_initial, physical_width, N, kCommBatchSize, prof);
  prof.comm_z_sec = comm_timer.elapsed_seconds();
  const std::size_t z_cols = physical_width;
  CommResult result;
  result.level = level;
  result.n = N;
  if (prof.materialized_logical_orbit) {
    const OptionalProfileTimer diag_timer(collect_profile);
    const OrbitData orbit =
        css_logical::build_orbit<OrbitData, Matrix, Row, PackedMatrix, PackedRow>(LX, level);
    const IntMatrix q_list_raw =
        css_logical::compute_cp_vectors_direct<long long>(K_L_raw, orbit, N);
    prof.diag_action_sec = diag_timer.elapsed_seconds();

    const OptionalProfileTimer reduce_timer(collect_profile);
    const IntMatrix H = get_howell(hstack(q_list_raw, K_L_raw), N);
    const std::size_t q_cols = orbit.logical_rows.size();
    result.v_list = orbit.logical_rows;
    split_action_howell(H, q_cols, z_cols, N, result);
    prof.reduce_sec = reduce_timer.elapsed_seconds();
  } else {
    prof.logical_action_representation = "parity_phase_v1";
    const OptionalProfileTimer diag_timer(collect_profile);
    constexpr std::size_t compact_dense_kernel_limit = 50000U;
    IntMatrix q_signature;
    if (logical_orbit_count <= compact_dense_kernel_limit) {
      const OrbitData orbit =
          css_logical::build_orbit<OrbitData, Matrix, Row, PackedMatrix, PackedRow>(LX, level);
      // The orbit only computes the signature; the result carries no v_list.
      q_signature = css_logical::compute_cp_vectors_direct<long long>(K_L_raw, orbit, N);
    } else if (is_pauli_phase_module(K_L_raw, N)) {
      q_signature = compute_pauli_logical_signature(K_L_raw, LX, N);
    } else {
      throw std::runtime_error(
          "exact compact CSS-logical identity quotient for a large non-Pauli module is not implemented; "
          "reduce the code, use a small dense input, or request a lower level");
    }
    prof.diag_action_sec = diag_timer.elapsed_seconds();
    const OptionalProfileTimer reduce_timer(collect_profile);
    const std::size_t q_cols = q_signature.empty() ? 0U : q_signature.front().size();
    const IntMatrix H = get_howell(hstack(q_signature, K_L_raw), N);
    split_action_howell(H, q_cols, z_cols, N, result);
    result.q_list.clear();
    prof.reduce_sec = reduce_timer.elapsed_seconds();
  }
  prof.total_sec = total_timer.elapsed_seconds();
  result.profile = prof;
  return result;
}

int comm_cli_main(int argc, char **argv) {
  // Errors are always reported in the JSON payload; --verbose also echoes
  // them to stderr.
  bool quiet = true;
  try {
    const Config cfg = parse_args(argc, argv);
    quiet = cfg.quiet;
    const Matrix SX = read_binary_matrix(cfg.sx_path);
    const Matrix LX = read_binary_matrix(cfg.lx_path);
    const Matrix SZ = cfg.sz_path.empty() ? Matrix() : read_binary_matrix(cfg.sz_path);
    const CssLogicalRunControls controls =
        css_logical_run_controls(cfg.action_storage, cfg.threads);
    std::size_t width = 0U;
    if (cfg.qubits >= 0LL) {
      width = static_cast<std::size_t>(cfg.qubits);
    } else {
      for (const Matrix *matrix : {&SX, &LX, &SZ}) {
        if (!matrix->empty()) {
          width = matrix->front().size();
          break;
        }
      }
    }
    const CommResult result = run_comm(
        SX, LX, SZ, width, cfg.t, cfg.profile, controls);

    std::cout << "{";
    std::cout << "\"status\":\"ok\"";
    std::cout << ",\"backend_impl\":\"css_logical_comm\"";
    std::cout << ",\"level\":" << result.level;
    std::cout << ",\"n\":" << result.n;
    std::cout << ",\"k_l\":";
    native_common::print_json_int_matrix(std::cout, result.k_l);
    std::cout << ",\"q_list\":";
    native_common::print_json_int_matrix(std::cout, result.q_list);
    std::cout << ",\"k_m\":";
    native_common::print_json_int_matrix(std::cout, result.k_m);
    std::cout << ",\"v_list\":";
    native_common::print_json_int_matrix(std::cout, result.v_list);
    std::cout << ",\"km_strategy\":\"" << result.profile.km_strategy << "\"";
    std::cout << ",\"logical_action_representation\":\""
              << result.profile.logical_action_representation << "\"";
    std::cout << ",\"materialized_logical_orbit\":"
              << (result.profile.materialized_logical_orbit ? "true" : "false");
    if (cfg.profile) {
      std::cout << ",\"km_sec\":" << result.profile.km_sec;
      std::cout << ",\"comm_z_sec\":" << result.profile.comm_z_sec;
      std::cout << ",\"diag_action_sec\":" << result.profile.diag_action_sec;
      std::cout << ",\"reduce_sec\":" << result.profile.reduce_sec;
      std::cout << ",\"total_sec\":" << result.profile.total_sec;
      std::cout << ",\"orbit_rows\":" << result.profile.orbit_rows;
      std::cout << ",\"comm_spaces\":" << result.profile.comm_spaces;
      std::cout << ",\"logical_orbit\":" << result.profile.logical_orbit;
      std::cout << ",\"km_constraint_rows\":" << result.profile.km_constraint_rows;
      std::cout << ",\"omp_threads\":" << result.profile.omp_threads;
    }
    std::cout << "}\n";
    return 0;
  } catch (const std::exception &ex) {
    const std::string msg = ex.what();
    std::cout << "{\"status\":\"error\",\"message\":\"" << json_escape(msg) << "\"}\n";
    if (!quiet && !msg.empty()) {
      std::cerr << "[css_logical_comm] error: " << msg << "\n";
    }
    return 1;
  }
}

}  // namespace css_logical_native
