// Shared CSS-logical Howell-form modular arithmetic helpers.
//
// All functions operate on signed `long long` representatives modulo a
// non-negative modulus `N` (a power of two for the CSS-logical cores). `mod_pos`
// normalizes a value into `[0, N)`; the others assume their arguments are
// already representatives in this range.
//
// Ported from CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster, who
// licenses this code to autkit under the MIT License.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../algebra/byte_scan.hpp"

namespace css_logical {

// Positive representative of `a` modulo `N`. `N == 0` is a passthrough.
inline long long mod_pos(long long a, long long N) {
  long long out = (N == 0LL) ? a : (a % N);
  if (out < 0LL) {
    out += N;
  }
  return out;
}

// Overflow-safe arithmetic in Z/NZ. The CSS-logical cores accept moduli through 2^62, so
// multiplying two valid representatives in a signed long long before taking
// `% N` is undefined for perfectly valid inputs. Keep the wide intermediate
// in this shared owner so every Howell and matrix kernel follows the same
// rule. All callers below require a positive modulus.
inline long long mod_pos_wide(__int128 a, long long N) {
  if (N <= 0LL) {
    throw std::runtime_error("modulus must be positive");
  }
  __int128 out = a % static_cast<__int128>(N);
  if (out < 0) {
    out += static_cast<__int128>(N);
  }
  return static_cast<long long>(out);
}

inline long long add_mod(long long a, long long b, long long N) {
  if (N > 0LL && (N & (N - 1LL)) == 0LL) {
    const std::uint64_t mask = static_cast<std::uint64_t>(N - 1LL);
    return static_cast<long long>(
        (static_cast<std::uint64_t>(a) +
         static_cast<std::uint64_t>(b)) &
        mask);
  }
  return mod_pos_wide(
      static_cast<__int128>(a) + static_cast<__int128>(b), N);
}

inline long long sub_mod(long long a, long long b, long long N) {
  if (N > 0LL && (N & (N - 1LL)) == 0LL) {
    const std::uint64_t mask = static_cast<std::uint64_t>(N - 1LL);
    return static_cast<long long>(
        (static_cast<std::uint64_t>(a) -
         static_cast<std::uint64_t>(b)) &
        mask);
  }
  return mod_pos_wide(
      static_cast<__int128>(a) - static_cast<__int128>(b), N);
}

inline long long mul_mod(long long a, long long b, long long N) {
  // Every public CSS-logical modulus is a power of two. Unsigned wraparound keeps
  // the low 64 product bits by definition, and masking then gives the exact
  // residue without a wide division in the Howell hot path.
  if (N > 0LL && (N & (N - 1LL)) == 0LL) {
    const std::uint64_t mask = static_cast<std::uint64_t>(N - 1LL);
    return static_cast<long long>(
        (static_cast<std::uint64_t>(a) *
         static_cast<std::uint64_t>(b)) &
        mask);
  }
  return mod_pos_wide(
      static_cast<__int128>(mod_pos(a, N)) *
          static_cast<__int128>(mod_pos(b, N)),
      N);
}

inline long long inverse_mod_coprime(long long value, long long modulus) {
  if (modulus <= 0LL) {
    throw std::runtime_error("modulus must be positive");
  }
  if (modulus == 1LL) {
    return 0LL;
  }
  long long old_r = modulus;
  long long r = mod_pos(value, modulus);
  __int128 old_coefficient = 0;
  __int128 coefficient = 1;
  while (r != 0LL) {
    const long long quotient = old_r / r;
    const long long next_r = old_r % r;
    old_r = r;
    r = next_r;
    const __int128 next_coefficient =
        old_coefficient -
        static_cast<__int128>(quotient) * coefficient;
    old_coefficient = coefficient;
    coefficient = next_coefficient;
  }
  if (old_r != 1LL) {
    throw std::runtime_error("modular inverse does not exist");
  }
  return mod_pos_wide(old_coefficient, modulus);
}

// Discrete log base 2 of a positive power of two; throws otherwise.
inline int log2_pow2(long long n) {
  if (n <= 0LL || (n & (n - 1LL)) != 0LL) {
    throw std::runtime_error("N must be a positive power of two");
  }
  return __builtin_ctzll(static_cast<unsigned long long>(n));
}

// Standard non-negative GCD of `a` and `b`.
inline long long gcd_ll(long long a, long long b) {
  a = std::llabs(a);
  b = std::llabs(b);
  while (b != 0LL) {
    const long long next = a % b;
    a = b;
    b = next;
  }
  return a;
}

// Extended GCD in the ring Z/NZ. Returns the 2x2 matrix [[s0, t0], [u, v]]
// from the standard signed-determinant Howell construction.
inline std::array<std::array<long long, 2>, 2> gcdex(long long a, long long b, long long N) {
  a = mod_pos(a, N);
  b = mod_pos(b, N);
  long long s = 0LL;
  long long old_s = 1LL;
  long long t = 1LL;
  long long old_t = 0LL;
  long long r = b;
  long long old_r = a;
  while (r != 0LL) {
    const long long q = old_r / r;
    const long long next_r = old_r - q * r;
    old_r = r;
    r = next_r;
    const long long next_s = old_s - q * s;
    old_s = s;
    s = next_s;
    const long long next_t = old_t - q * t;
    old_t = t;
    t = next_t;
  }
  // The determinant is exactly +/-1, but either product can exceed the
  // signed 64-bit range before cancellation for large valid moduli.
  const __int128 det =
      static_cast<__int128>(t) * static_cast<__int128>(old_s) -
      static_cast<__int128>(s) * static_cast<__int128>(old_t);
  const long long p = (det > 0) ? 1LL : (det < 0 ? -1LL : 0LL);
  const long long u = p * s;
  const long long v = p * t;
  return {{{old_s, old_t}, {u, v}}};
}

// Annihilator of `a` in Z/NZ: smallest `x` such that `a * x == 0 (mod N)`.
inline long long ann(long long a, long long N) {
  a = mod_pos(a, N);
  if (a == 0LL) {
    return 1LL;
  }
  const long long g = gcd_ll(a, N);
  return mod_pos(N / g, N);
}

// "Split value": the part of `N` that fails to split off as a unit relative
// to `a`. Used in Howell normalization.
inline long long split_val(long long a, long long N) {
  a = mod_pos(a, N);
  if (N == 0LL) {
    return 0LL;
  }
  if (a == 0LL) {
    return 1LL;
  }
  const double ln = (N > 1LL) ? std::log2(static_cast<double>(N)) : 0.0;
  const int r = (N > 1LL) ? static_cast<int>(std::ceil(std::log2(std::max(ln, 1.0)))) : 1;
  for (int i = 0; i < r; ++i) {
    a = mul_mod(a, a, N);
  }
  return N / gcd_ll(a, N);
}

// Stabilizer constant used when reducing a 2-row block to Howell form.
inline long long stab(long long a, long long b, long long N) {
  a = mod_pos(a, N);
  b = mod_pos(b, N);
  const long long g = gcd_ll(gcd_ll(a, b), N);
  const long long c = split_val(a / std::max(1LL, g), N / std::max(1LL, g));
  return mod_pos(c, N);
}

// Modular division `a / b (mod N)` with the Howell convention; returns -1
// when the equation has no solution.
inline long long div_mod(long long a, long long b, long long N) {
  a = mod_pos(a, N);
  b = mod_pos(b, N);
  if (b < 1LL) {
    return -1LL;
  }
  const long long g = gcd_ll(b, N);
  if (mod_pos(a, g) == 0LL) {
    // The smallest non-negative lift k with a + kN divisible by b, solved
    // directly in O(log N): the lifted numerator can reach N*b, which a signed
    // long long cannot hold for valid level-62 inputs.
    const long long reduced_b = b / g;
    const long long reduced_n = N / g;
    const long long reduced_a = a / g;
    const long long lift =
        reduced_b == 1LL
            ? 0LL
            : mul_mod(
                  mod_pos_wide(-static_cast<__int128>(reduced_a), reduced_b),
                  inverse_mod_coprime(
                      mod_pos(reduced_n, reduced_b), reduced_b),
                  reduced_b);
    const __int128 quotient =
        (static_cast<__int128>(a) +
         static_cast<__int128>(lift) * static_cast<__int128>(N)) /
        static_cast<__int128>(b);
    return mod_pos_wide(quotient, N);
  }
  return -1LL;
}

// Howell "unit" function: the canonical unit by which to scale a row whose
// leading non-zero entry is `a`, so the row reaches Howell form.
inline long long unit(long long a, long long N) {
  a = mod_pos(a, N);
  if (a == 0LL) {
    return 1LL;
  }
  const long long g = gcd_ll(a, N);
  const long long s = div_mod(g, a, N);
  if (g == 1LL) {
    return s;
  }
  const long long d = stab(s, N / g, N);
  return add_mod(s, mul_mod(d, N / g, N), N);
}

// Matrix-level Howell-form helpers shared by css_logical_comm.cpp and
// css_logical_depth1.cpp. Rows are signed `long long` representatives mod
// `N` and include prefix-pivot and row-width validation.
using HowellRow = std::vector<long long>;
using HowellMatrix = std::vector<HowellRow>;

inline bool is_zero_row(const HowellRow &row) {
  for (long long x : row) {
    if (x != 0LL) {
      return false;
    }
  }
  return true;
}

inline HowellRow scaled_row(const HowellRow &row, long long scale, long long N) {
  HowellRow out(row.size(), 0LL);
  for (std::size_t i = 0; i < row.size(); ++i) {
    out[i] = mul_mod(row[i], scale, N);
  }
  return out;
}

inline HowellRow row_lincomb(const HowellRow &a, long long sa, const HowellRow &b, long long sb, long long N) {
  if (a.size() != b.size()) {
    throw std::runtime_error("row linear-combination width mismatch");
  }
  HowellRow out(a.size(), 0LL);
  for (std::size_t i = 0; i < a.size(); ++i) {
    out[i] = add_mod(
        mul_mod(a[i], sa, N),
        mul_mod(b[i], sb, N),
        N);
  }
  return out;
}

// Howell form of `A` mod `N`, scanning only the first `pivot_cols` columns
// for pivots (columns beyond that are carried but not reduced). Rows before
// `r0` are treated as a fixed prefix that is always retained.
inline HowellMatrix get_howell_prefix(const HowellMatrix &A, long long N, std::size_t pivot_cols, std::size_t r0 = 0U) {
  if (A.empty()) {
    return A;
  }
  HowellMatrix B = A;
  const std::size_t total_cols = B.front().size();
  for (const HowellRow &row : B) {
    if (row.size() != total_cols) {
      throw std::runtime_error("inconsistent integer matrix row widths");
    }
  }
  std::size_t r = r0;
  if (std::all_of(B.begin(), B.end(), [](const HowellRow &row) { return is_zero_row(row); })) {
    B.resize(std::min(r0, B.size()));
    return B;
  }
  const std::size_t scan_cols = std::min(pivot_cols, total_cols);
  std::vector<std::size_t> j_list;
  for (std::size_t c = 0; c < scan_cols; ++c) {
    j_list.clear();
    for (std::size_t j = r; j < B.size(); ++j) {
      if (B[j][c] > 0LL) {
        j_list.push_back(j);
      }
    }
    if (j_list.empty()) {
      continue;
    }
    const std::size_t j0 = j_list.front();
    if (j0 > r) {
      std::swap(B[j0], B[r]);
    }
    long long b = B[r][c];
    const long long x = unit(b, N);
    if (x > 1LL) {
      const long long xm = mod_pos(x, N);
      for (std::size_t cc = c; cc < total_cols; ++cc) {
        if (B[r][cc] != 0LL) {
          B[r][cc] = mul_mod(B[r][cc], xm, N);
        }
      }
    }
    for (std::size_t idx = 1U; idx < j_list.size(); ++idx) {
      const std::size_t j = j_list[idx];
      const long long a = B[r][c];
      const long long bj = B[j][c];
      const auto C = gcdex(a, bj, N);
      const long long c00 = mod_pos(C[0][0], N);
      const long long c01 = mod_pos(C[0][1], N);
      const long long c10 = mod_pos(C[1][0], N);
      const long long c11 = mod_pos(C[1][1], N);
      for (std::size_t cc = c; cc < total_cols; ++cc) {
        const long long vr = B[r][cc];
        const long long vj = B[j][cc];
        if ((vr | vj) == 0LL) {
          continue;
        }
        B[r][cc] = add_mod(mul_mod(vr, c00, N), mul_mod(vj, c01, N), N);
        B[j][cc] = add_mod(mul_mod(vr, c10, N), mul_mod(vj, c11, N), N);
      }
    }
    b = B[r][c];
    if (b > 0LL) {
      for (std::size_t j = 0; j < r; ++j) {
        if (B[j][c] >= b) {
          const long long q = B[j][c] / b;
          for (std::size_t cc = c; cc < total_cols; ++cc) {
            if (B[r][cc] != 0LL) {
              B[j][cc] = sub_mod(
                  B[j][cc], mul_mod(B[r][cc], q, N), N);
            }
          }
        }
      }
    }
    const long long ann_x = ann(b, N);
    if (ann_x > 0LL) {
      B.push_back(scaled_row(B[r], ann_x, N));
    }
    ++r;
  }
  HowellMatrix H;
  H.reserve(B.size());
  for (std::size_t i = 0; i < B.size(); ++i) {
    if (i < r0 || !is_zero_row(B[i])) {
      H.push_back(std::move(B[i]));
    }
  }
  return H;
}

// Word-level elimination modulo a power of two `2^bits`. Entries are unsigned
// words `W` wide enough for the modulus; arithmetic wraps modulo the word size
// and masks, which is exact because the modulus divides it.
namespace pow2 {

// Index of the first nonzero entry of `row[from, m)`, or `m`: the entry of the
// first nonzero byte, found by the dispatched byte scan.
template <typename W>
inline std::size_t first_nonzero(const W *row, std::size_t from, std::size_t m) {
  if (from >= m) {
    return m;
  }
  const std::size_t byte = byte_scan::first_nonzero_byte(reinterpret_cast<const std::uint8_t *>(row + from),
                                                         (m - from) * sizeof(W));
  return from + byte / sizeof(W);
}

// The unsigned type `W` arithmetic is carried out in: narrow words promote to
// `int`, whose products can overflow, so they compute in `unsigned` instead.
template <typename W>
using Wide = std::common_type_t<W, unsigned>;

// `dst[c, m) -= f * src[c, m)`.
template <typename W>
inline void row_submul(W *__restrict dst, const W *__restrict src, W f, std::size_t c, std::size_t m, W mask) {
  const Wide<W> wf = f;
  const Wide<W> wmask = mask;
  for (std::size_t p = c; p < m; ++p) {
    dst[p] = static_cast<W>((static_cast<Wide<W>>(dst[p]) - wf * static_cast<Wide<W>>(src[p])) & wmask);
  }
}

// `dst[c, m) = f * src[c, m)`.
template <typename W>
inline void row_mul(W *dst, const W *src, W f, std::size_t c, std::size_t m, W mask) {
  const Wide<W> wf = f;
  const Wide<W> wmask = mask;
  for (std::size_t p = c; p < m; ++p) {
    dst[p] = static_cast<W>((wf * static_cast<Wide<W>>(src[p])) & wmask);
  }
}

// Inverse of the odd `u` modulo 2^64 (Newton iteration).
inline std::uint64_t odd_inverse(std::uint64_t u) {
  std::uint64_t inv = u;
  for (int i = 0; i < 6; ++i) {
    inv *= 2U - u * inv;
  }
  return inv;
}

// Dense row-major rows of `width` words with room for `capacity` rows.
template <typename W>
struct Rows {
  std::size_t width = 0U;
  int bits = 0;
  W mask = 0U;
  std::size_t count = 0U;
  std::vector<W> data;

  Rows(std::size_t width_in, std::size_t capacity, int bits_in)
      : width(width_in),
        bits(bits_in),
        mask(static_cast<W>((bits_in >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << bits_in) - 1U)))),
        data(width_in * capacity, W{0}) {}

  W *row(std::size_t i) { return data.data() + i * width; }
  // Grows on demand (zero-filled): a row pointer taken before an append is
  // invalid after it.
  std::size_t append() {
    if ((count + 1U) * width > data.size()) {
      data.resize(std::max(2U * data.size(), (count + 1U) * width), W{0});
    }
    return count++;
  }
};

// Forward Howell elimination of the rows `[first, rows.count)` over the
// columns `[0, pivot_cols)`. Each column takes the row of least 2-adic
// valuation among those leading there as its pivot, normalized to `2^v`,
// clears the column from the others and appends the pivot's annihilator
// multiple `2^(bits - v)` times it, so the rows leading past every column span
// exactly the elements of the row module that vanish up to it (the Howell
// property). `prefix` rows are never pivots: each is reduced below every pivot
// as the pivot appears, which leaves it the lexicographically least element of
// its coset of the module (on the pivot columns). Annihilator rows are appended
// as they arise, so `rows` grows only as far as the elimination needs.
//
// On return `pivot[c]` is the pivot row of column `c` (or -1), `pivot_bits[c]`
// the valuation of its pivot, and `rest` lists the nonzero rows leading at or
// past `pivot_cols`, in no particular order.
template <typename W>
inline void forward_eliminate(Rows<W> &rows,
                              std::size_t first,
                              std::size_t pivot_cols,
                              const std::vector<std::size_t> &prefix,
                              std::vector<int> &pivot,
                              std::vector<int> &pivot_bits,
                              std::vector<std::size_t> &rest) {
  const std::size_t m = rows.width;
  const W mask = rows.mask;
  const int bits = rows.bits;
  pivot.assign(pivot_cols, -1);
  pivot_bits.assign(pivot_cols, 0);
  rest.clear();
  std::vector<int> head(pivot_cols, -1);
  std::vector<int> next(rows.count, -1);
  const auto place = [&](std::size_t i, std::size_t lead) {
    if (i >= next.size()) {
      next.resize(i + 1U, -1);
    }
    if (lead < pivot_cols) {
      next[i] = head[lead];
      head[lead] = static_cast<int>(i);
    } else if (lead < m) {
      rest.push_back(i);
    }
  };
  for (std::size_t i = first; i < rows.count; ++i) {
    place(i, first_nonzero(rows.row(i), 0U, m));
  }
  for (std::size_t c = 0; c < pivot_cols; ++c) {
    int best_row = -1;
    int best = bits;
    for (int i = head[c]; i >= 0; i = next[static_cast<std::size_t>(i)]) {
      const int v = __builtin_ctzll(static_cast<std::uint64_t>(rows.row(static_cast<std::size_t>(i))[c]));
      if (v < best) {
        best = v;
        best_row = i;
      }
    }
    if (best_row < 0) {
      continue;
    }
    W *prow = rows.row(static_cast<std::size_t>(best_row));
    const W unit_part = static_cast<W>(prow[c] >> best);
    if (unit_part != 1U) {
      row_mul(prow, prow, static_cast<W>(odd_inverse(unit_part)), c, m, mask);
    }
    for (int i = head[c]; i >= 0;) {
      const int following = next[static_cast<std::size_t>(i)];
      if (i != best_row) {
        W *row = rows.row(static_cast<std::size_t>(i));
        row_submul(row, prow, static_cast<W>(row[c] >> best), c, m, mask);
        place(static_cast<std::size_t>(i), first_nonzero(row, c + 1U, m));
      }
      i = following;
    }
    pivot[c] = best_row;
    pivot_bits[c] = best;
    if (best > 0) {
      const std::size_t a = rows.append();
      prow = rows.row(static_cast<std::size_t>(best_row));  // the append may have moved the rows
      W *arow = rows.row(a);
      row_mul(arow, prow, static_cast<W>(W{1} << (bits - best)), c, m, mask);
      place(a, first_nonzero(arow, c + 1U, m));
    }
    for (const std::size_t p : prefix) {
      W *row = rows.row(p);
      const W f = static_cast<W>(row[c] >> best);
      if (f != 0U) {
        row_submul(row, prow, f, c, m, mask);
      }
    }
  }
}

// Reduces every pivot row below the pivots of the later columns, from the last
// pivot back, which makes the pivot rows the reduced Howell form.
template <typename W>
inline void back_reduce(Rows<W> &rows, const std::vector<int> &pivot, const std::vector<int> &pivot_bits) {
  std::vector<std::size_t> cols;
  for (std::size_t c = 0; c < pivot.size(); ++c) {
    if (pivot[c] >= 0) {
      cols.push_back(c);
    }
  }
  for (std::size_t k = cols.size(); k-- > 0U;) {
    W *row = rows.row(static_cast<std::size_t>(pivot[cols[k]]));
    for (std::size_t l = k + 1U; l < cols.size(); ++l) {
      const std::size_t c = cols[l];
      const W f = static_cast<W>(row[c] >> pivot_bits[c]);
      if (f != 0U) {
        row_submul(row, rows.row(static_cast<std::size_t>(pivot[c])), f, c, rows.width, rows.mask);
      }
    }
  }
}

template <typename W>
inline HowellRow to_howell_row(const W *row, std::size_t width) {
  HowellRow out(width);
  for (std::size_t j = 0; j < width; ++j) {
    out[j] = static_cast<long long>(row[j]);
  }
  return out;
}

// The reduced Howell form of the rows `A` (entries in `[0, 2^bits)`) with the
// first `r0` rows a reduced prefix, as `get_howell_prefix` returns it when
// every column is a pivot column: the reduced Howell form of a module is
// unique, and so is each prefix row's least element of its coset.
template <typename W>
inline HowellMatrix howell(const HowellMatrix &A, int bits, std::size_t r0) {
  const std::size_t width = A.front().size();
  const std::size_t prefix_count = std::min(r0, A.size());
  Rows<W> rows(width, A.size(), bits);  // annihilator rows are appended as needed
  for (const HowellRow &src : A) {
    W *row = rows.row(rows.append());
    for (std::size_t j = 0; j < width; ++j) {
      row[j] = static_cast<W>(src[j]);
    }
  }
  std::vector<std::size_t> prefix(prefix_count);
  for (std::size_t i = 0; i < prefix_count; ++i) {
    prefix[i] = i;
  }
  std::vector<int> pivot;
  std::vector<int> pivot_bits;
  std::vector<std::size_t> rest;
  forward_eliminate(rows, prefix_count, width, prefix, pivot, pivot_bits, rest);
  back_reduce(rows, pivot, pivot_bits);
  HowellMatrix out;
  out.reserve(prefix_count + width);
  for (std::size_t i = 0; i < prefix_count; ++i) {
    out.push_back(to_howell_row(rows.row(i), width));
  }
  for (std::size_t c = 0; c < width; ++c) {
    if (pivot[c] >= 0) {
      out.push_back(to_howell_row(rows.row(static_cast<std::size_t>(pivot[c])), width));
    }
  }
  return out;
}

// The modulus exponent when `N` is a power of two of at least 2, else -1.
inline int modulus_bits(long long N) {
  if (N < 2LL || (N & (N - 1LL)) != 0LL) {
    return -1;
  }
  return __builtin_ctzll(static_cast<unsigned long long>(N));
}

template <typename F>
inline auto dispatch_word(int bits, F &&f) {
  if (bits <= 8) {
    return f(std::uint8_t{});
  }
  if (bits <= 16) {
    return f(std::uint16_t{});
  }
  if (bits <= 32) {
    return f(std::uint32_t{});
  }
  return f(std::uint64_t{});
}

}  // namespace pow2

// Howell form of `A` mod `N`, scanning every column for pivots. A power-of-two
// modulus with every entry in `[0, N)` (what every caller passes) takes the
// word-level elimination, which returns the same unique reduced form.
inline HowellMatrix get_howell(const HowellMatrix &A, long long N, std::size_t r0 = 0U) {
  const std::size_t cols = A.empty() ? 0U : A.front().size();
  const int bits = pow2::modulus_bits(N);
  bool fast = bits > 0 && cols > 0U;
  for (std::size_t i = 0; fast && i < A.size(); ++i) {
    if (A[i].size() != cols) {
      fast = false;
      break;
    }
    for (const long long x : A[i]) {
      if (x < 0LL || x >= N) {
        fast = false;
        break;
      }
    }
  }
  if (!fast) {
    return get_howell_prefix(A, N, cols, r0);
  }
  return pow2::dispatch_word(bits, [&](auto word) { return pow2::howell<decltype(word)>(A, bits, r0); });
}

}  // namespace css_logical
