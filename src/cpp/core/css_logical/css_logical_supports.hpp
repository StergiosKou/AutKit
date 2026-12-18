// Implicit support family of the depth-one embedding: every qubit subset of
// weight 1..t of an n-qubit code, identified by its rank instead of a stored
// n-bit row.
//
// Rank order: weights descend from t to 1; within weight k, a subset
// c_0 < ... < c_{k-1} ranks by the colexicographic rank of its reflection
// d_j = n - 1 - c_{k-1-j}, so that
//   rank(c) = start(k) + sum_{j=0}^{k-1} C(n - 1 - c_{k-1-j}, j + 1),
// with start(k) the number of subsets of weight above k. This is the reversed
// lexicographic listing of all subsets of weight 1..t by increasing weight.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../algebra/checked_math.hpp"
#include "../algebra/deadline_clock.hpp"

namespace css_logical_supports {

// Largest supported family size: rank arithmetic and the `t`-bit subset masks
// stay well inside 64 bits.
inline constexpr std::uint64_t kMaxSupports = std::uint64_t{1} << 62;
inline constexpr int kMaxLevel = 62;

class SupportTimeout : public std::runtime_error {
 public:
  SupportTimeout() : std::runtime_error("call deadline passed during a support-family transform") {}
};

class SupportDeadline {
 public:
  explicit SupportDeadline(double seconds = 0.0)
      : timed_(std::isfinite(seconds) && seconds > 0.0),
        end_(checked_math::clock_deadline_or_max(seconds)) {}

  void check() const {
    if (timed_ && autkit_clock::Clock::now() >= end_) {
      throw SupportTimeout();
    }
  }

 private:
  bool timed_;
  autkit_clock::Clock::time_point end_;
};

class SupportFamily {
 public:
  // Throws std::invalid_argument when `n`, `t` or the family size is out of
  // range.
  SupportFamily(long long n, long long t, const SupportDeadline &deadline = SupportDeadline()) {
    if (n < 0 || t < 1 || t > kMaxLevel) {
      throw std::invalid_argument("support family needs n >= 0 and 1 <= t <= " +
                                  std::to_string(kMaxLevel));
    }
    if (n > static_cast<long long>(std::numeric_limits<std::uint32_t>::max())) {
      throw std::invalid_argument("support family qubit count exceeds 32 bits");
    }
    n_ = static_cast<std::uint32_t>(n);
    level_ = static_cast<int>(t);
    t_ = static_cast<int>(std::min(n, t));
    // Count before allocating the table. Every intermediate product fits in
    // 128 bits: the previous binomial is at most 2^62 and n is 32-bit.
    std::uint64_t choose = 1U;
    for (int k = 1; k <= t_; ++k) {
      const auto next = static_cast<__uint128_t>(choose) * (n_ - static_cast<std::uint32_t>(k) + 1U) / k;
      if (next > kMaxSupports - count_) {
        throw std::invalid_argument("support family exceeds 2^62 supports");
      }
      choose = static_cast<std::uint64_t>(next);
      count_ += choose;
    }
    deadline.check();
    binom_.assign(static_cast<std::size_t>(t_ + 1) * (static_cast<std::size_t>(n_) + 1U), 0U);
    for (std::uint64_t m = 0; m <= n_; ++m) {
      if ((m & 1023U) == 0U) {
        deadline.check();
      }
      binom_at(m, 0) = 1U;
      for (int j = 1; j <= t_; ++j) {
        if (m == 0U) {
          continue;
        }
        const std::uint64_t value = binom_at(m - 1U, j - 1) + binom_at(m - 1U, j);
        binom_at(m, j) = value;
      }
    }
    // start_[k]: the number of supports of weight above k.
    start_.assign(static_cast<std::size_t>(t_) + 1U, 0U);
    for (int k = t_ - 1; k >= 1; --k) {
      start_[static_cast<std::size_t>(k)] =
          start_[static_cast<std::size_t>(k) + 1U] + binom(n_, k + 1);
    }
  }

  std::uint32_t n() const { return n_; }
  int t() const { return t_; }
  int level() const { return level_; }
  std::uint64_t count() const { return count_; }

  std::uint64_t binom(std::uint32_t m, int j) const {
    if (j < 0 || j > t_ || m > n_) {
      return 0U;
    }
    return binom_[static_cast<std::size_t>(m) * static_cast<std::size_t>(t_ + 1) +
                  static_cast<std::size_t>(j)];
  }

  // Rank of the ascending qubit list `c[0..k-1]` (1 <= k <= t).
  std::uint64_t rank(const std::uint32_t *c, int k) const {
    std::uint64_t r = start_[static_cast<std::size_t>(k)];
    for (int j = 0; j < k; ++j) {
      r += binom(n_ - 1U - c[k - 1 - j], j + 1);
    }
    return r;
  }

  // Weight of the support with rank `r` (r < count()).
  int weight_of(std::uint64_t r) const {
    int k = t_;
    while (k > 1 && r >= start_[static_cast<std::size_t>(k)] + binom(n_, k)) {
      --k;
    }
    return k;
  }

  // Writes the ascending qubits of the support with rank `r` to `c` and
  // returns its weight.
  int unrank(std::uint64_t r, std::uint32_t *c) const {
    const int k = weight_of(r);
    std::uint64_t rest = r - start_[static_cast<std::size_t>(k)];
    std::uint32_t hi = n_;
    for (int j = k; j >= 1; --j) {
      // Largest d < hi with C(d, j) <= rest.
      std::uint32_t lo = static_cast<std::uint32_t>(j - 1);
      std::uint32_t top = hi - 1U;
      while (lo < top) {
        const std::uint32_t mid = top - (top - lo) / 2U;
        if (binom(mid, j) <= rest) {
          lo = mid;
        } else {
          top = mid - 1U;
        }
      }
      rest -= binom(lo, j);
      c[k - j] = n_ - 1U - lo;
      hi = lo;
    }
    return k;
  }

  // Ascending qubit lists of every support in rank order, `t` slots per
  // support (unused slots of lighter supports are left as zero), and the
  // weight of each support.
  void enumerate(std::vector<std::uint32_t> &qubits, std::vector<std::uint8_t> &weights,
                 const SupportDeadline &deadline = SupportDeadline()) const {
    deadline.check();
    const std::size_t stride = static_cast<std::size_t>(t_);
    const std::size_t total_slots =
        checked_math::checked_mul_size(static_cast<std::size_t>(count_), stride,
                                       "support family qubit table size overflow");
    qubits.assign(total_slots, 0U);
    weights.assign(static_cast<std::size_t>(count_), 0U);
    std::vector<std::uint32_t> d(stride + 1U, 0U);
    std::size_t at = 0U;
    for (int k = t_; k >= 1; --k) {
      if (binom(n_, k) == 0U) {
        continue;
      }
      // Colexicographic walk over the reflections d_0 < ... < d_{k-1}.
      for (int j = 0; j < k; ++j) {
        d[static_cast<std::size_t>(j)] = static_cast<std::uint32_t>(j);
      }
      const std::uint64_t block = binom(n_, k);
      for (std::uint64_t b = 0; b < block; ++b, ++at) {
        if ((b & 1023U) == 0U) {
          deadline.check();
        }
        std::uint32_t *row = qubits.data() + at * stride;
        for (int j = 0; j < k; ++j) {
          row[k - 1 - j] = n_ - 1U - d[static_cast<std::size_t>(j)];
        }
        weights[at] = static_cast<std::uint8_t>(k);
        int j = 0;
        while (j + 1 < k && d[static_cast<std::size_t>(j)] + 1U == d[static_cast<std::size_t>(j) + 1U]) {
          d[static_cast<std::size_t>(j)] = static_cast<std::uint32_t>(j);
          ++j;
        }
        ++d[static_cast<std::size_t>(j)];
      }
    }
  }

 private:
  std::uint64_t &binom_at(std::uint32_t m, int j) {
    return binom_[static_cast<std::size_t>(m) * static_cast<std::size_t>(t_ + 1) +
                  static_cast<std::size_t>(j)];
  }

  std::uint32_t n_ = 0U;
  int t_ = 0;
  int level_ = 0;
  std::uint64_t count_ = 0U;
  std::vector<std::uint64_t> binom_;
  std::vector<std::uint64_t> start_;
};

// Parities `out[r * count + s] = sum_{q in support s} rows[r][q] mod 2`: the
// rows of `rows` embedded in the support family.
template <typename RowMatrix>
std::vector<std::int8_t> embed_rows(const SupportFamily &family, const RowMatrix &rows,
                                   const SupportDeadline &deadline = SupportDeadline()) {
  std::vector<std::uint32_t> qubits;
  std::vector<std::uint8_t> weights;
  family.enumerate(qubits, weights, deadline);
  const std::size_t count = static_cast<std::size_t>(family.count());
  const std::size_t stride = static_cast<std::size_t>(family.t());
  const std::size_t total =
      checked_math::checked_mul_size(rows.size(), count, "support embedding matrix size overflow");
  std::vector<std::int8_t> out(total, 0);
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const auto &row = rows[r];
    std::int8_t *dst = out.data() + r * count;
    for (std::size_t s = 0; s < count; ++s) {
      if ((s & 1023U) == 0U) {
        deadline.check();
      }
      const std::uint32_t *c = qubits.data() + s * stride;
      std::uint8_t parity = 0U;
      for (std::uint8_t j = 0; j < weights[s]; ++j) {
        parity ^= static_cast<std::uint8_t>(row[c[j]] & 1U);
      }
      dst[s] = static_cast<std::int8_t>(parity);
    }
  }
  return out;
}

// Converts each row of `q` (`rows` x count, row-major) between the
// controlled-phase (CP) and the R-phase (RP) form over the support family,
// modulo 2^{t+1}. Every support u spreads its coefficient to all its nonempty
// subsets v with sign (-1)^{|v|+1}; from CP the term is
// floor(2 q[u] / 2^{|u|}), towards CP it is q[u] 2^{|v|-1}.
inline std::vector<std::int64_t> convert_cp_rp(const SupportFamily &family,
                                               const std::int64_t *q,
                                               std::size_t rows,
                                               bool from_cp,
                                               const SupportDeadline &deadline = SupportDeadline()) {
  deadline.check();
  const std::size_t count = static_cast<std::size_t>(family.count());
  const int t = family.level();
  const std::uint64_t mask = (std::uint64_t{1} << (t + 1)) - 1U;
  const std::size_t total =
      checked_math::checked_mul_size(rows, count, "CP/RP coefficient matrix size overflow");
  std::vector<std::int64_t> out(total, 0);
  std::vector<std::uint64_t> acc(count, 0U);
  std::uint32_t c[kMaxLevel];
  std::uint32_t sub[kMaxLevel];
  for (std::size_t r = 0; r < rows; ++r) {
    const std::int64_t *src = q + r * count;
    std::fill(acc.begin(), acc.end(), 0U);
    for (std::size_t s = 0; s < count; ++s) {
      if ((s & 1023U) == 0U) {
        deadline.check();
      }
      const std::int64_t value = src[s];
      if (value == 0) {
        continue;
      }
      const int k = family.unrank(static_cast<std::uint64_t>(s), c);
      std::uint64_t term = 0U;
      if (from_cp) {
        // floor(2 * value / 2^k) = floor(value / 2^(k-1)),
        // without overflowing even at either signed int64 extreme.
        const std::int64_t divisor = std::int64_t{1} << (k - 1);
        std::int64_t quotient = value / divisor;
        if ((value % divisor) != 0 && value < 0) {
          --quotient;
        }
        term = static_cast<std::uint64_t>(quotient);
      } else {
        term = static_cast<std::uint64_t>(value);
      }
      const std::uint64_t subsets = (std::uint64_t{1} << k) - 1U;
      for (std::uint64_t m = 1; m <= subsets; ++m) {
        if ((m & 1023U) == 0U) {
          deadline.check();
        }
        int w = 0;
        for (int j = 0; j < k; ++j) {
          if ((m >> j) & 1U) {
            sub[w++] = c[j];
          }
        }
        std::uint64_t contribution = from_cp ? term : (term << (w - 1));
        if ((w & 1) == 0) {
          contribution = std::uint64_t{0} - contribution;
        }
        acc[static_cast<std::size_t>(family.rank(sub, w))] += contribution;
      }
    }
    std::int64_t *dst = out.data() + r * count;
    for (std::size_t s = 0; s < count; ++s) {
      dst[s] = static_cast<std::int64_t>(acc[s] & mask);
    }
  }
  return out;
}

}  // namespace css_logical_supports
