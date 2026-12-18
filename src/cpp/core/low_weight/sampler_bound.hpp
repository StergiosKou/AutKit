// Rigorous miss-probability bounds for the subset samplers (rigorous_trial.hpp).
//
// A trial draws an ordered triple (Q1, Q2, L) of disjoint coordinate sets of sizes s1, s2 and l uniformly among the
// n coordinates (qubits for tripled rows, columns otherwise), whatever the code. It produces every codeword whose
// support S meets Q1 in at most p1 coordinates, Q2 in at most p2 and L in none (the trial's event E(S)), so a
// codeword of weight w is detected by one trial with the exact multivariate-hypergeometric probability
//
//   q_w = sum_{a <= p1, b <= p2} C(w, a) C(w - a, b) C(n - w, s1 - a) C(n - w - s1 + a, s2 - b)
//                                C(n - w - s1 + a - s2 + b, l) / (C(n, s1) C(n - s1, s2) C(n - s1 - s2, l)).
//
// The plain GE trial is s2 = l = 0: q_w = P(Hyp(n, w, s1) <= p1).
//
// Trials are independent (an ideal random source is assumed), so after the first N trials a fixed codeword of weight
// w is still unseen with probability (1 - q_w)^N, and by the union bound some codeword of weight w <= W is unseen with
// probability at most sum_w A_w (1 - q_w)^N, A_w the code's number of weight-w words. A_w is replaced by an upper
// bound: the count of all words of that weight (C(n, w), times 3^w for Pauli rows, at most 2^k - 1), and, when the
// data slack delta_A is positive, a data-driven bound valid on an event of probability >= 1 - delta_A (below).
//
// Only a prefix of the trial sequence is credited (every trial below the credited count completed), so the event
// "a codeword is unseen after the credited trials and the credited count is at least N" is contained in "it is unseen
// in trials 0..N-1", whatever decided the count (deadline, threads, other trials' cost).
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace low_weight {
namespace sampler_bound {

// log C(n, k); -inf outside 0 <= k <= n.
inline long double log_binomial(long long n, long long k) {
  if (k < 0 || n < 0 || k > n) {
    return -std::numeric_limits<long double>::infinity();
  }
  return std::lgamma(static_cast<long double>(n) + 1.0L) - std::lgamma(static_cast<long double>(k) + 1.0L) -
         std::lgamma(static_cast<long double>(n - k) + 1.0L);
}

// The sizes and thresholds of one trial event.
struct TrialShape {
  int n = 0;   // coordinates
  int s1 = 0;  // |Q1|
  int s2 = 0;  // |Q2|
  int l = 0;   // |L|
  int p1 = 0;  // at most p1 coordinates of S in Q1
  int p2 = 0;  // at most p2 coordinates of S in Q2
};

// log P(Hyp(N, K, m) = a): K marked items among N, m drawn without replacement. Evaluated as
//   C(K, a) prod_{i < a} (m - i) / (N - i) prod_{i < K - a} (N - m - i) / (N - a - i),
// a sum of 2a + K logarithms of ratios of exactly represented integers (N below 2^53). Each ratio is rounded once, a
// relative error of one ulp, so each logarithm is off by at most about 2 epsilon in absolute terms and the result by
// about 2 (2a + K) epsilon: no large log-gamma values cancel. The product stops once it underflows, which only
// lowers the value.
// Below this a term's exponential is zero in long double; dropping it only lowers q.
inline constexpr long double kNegligibleLog = -20000.0L;

inline long double log_hypergeometric_pmf(long long N, long long K, long long m, long long a) {
  if (a < 0 || a > K || a > m || K - a > N - m || m > N) {
    return -std::numeric_limits<long double>::infinity();
  }
  // The law is symmetric in K and m (marked items drawn = drawn items marked), so the product runs over the smaller.
  if (m < K) {
    std::swap(K, m);
  }
  long double out = 0.0L;
  for (long long j = 0; j < a; ++j) {
    out += std::log(static_cast<long double>(K - j) / static_cast<long double>(j + 1));
    out += std::log(static_cast<long double>(m - j) / static_cast<long double>(N - j));
  }
  for (long long i = 0; i < K - a; ++i) {
    out += std::log(static_cast<long double>(N - m - i) / static_cast<long double>(N - a - i));
    if (out < kNegligibleLog) {
      return -std::numeric_limits<long double>::infinity();
    }
  }
  return out;
}

// A lower bound on q_w, the probability that one trial detects a fixed codeword of weight w (formula above).
// Q1, Q2 and L are drawn in turn, so a term is P(|S & Q1| = a) P(|S & Q2| = b | a) P(S & L empty | a, b), three
// hypergeometric factors. The sum is shrunk by a relative margin of at least 1e-9 that exceeds the accumulated
// rounding (a few epsilon per logarithm), so 1 - q also stays an upper bound on the miss probability where 1 - q_w is
// below the resolution of q (q_w = 1 - 1/C(n, w) for a tiny code, say).
inline long double detection_probability(const TrialShape &shape, int w) {
  const long long n = shape.n;
  if (w <= 0 || w > n || shape.s1 < 0 || shape.s2 < 0 || shape.l < 0 ||
      static_cast<long long>(shape.s1) + shape.s2 + shape.l > n) {
    return 0.0L;
  }
  // Certain: every split of the support satisfies the thresholds and there is no window to avoid.
  if (shape.l == 0 && shape.p1 >= std::min(w, shape.s1) && shape.p2 >= std::min(w, shape.s2)) {
    return 1.0L - 1e-9L;
  }
  long double q = 0.0L;
  long double worst_log = 0.0L;
  for (int a = 0; a <= std::min(shape.p1, w); ++a) {
    for (int b = 0; b <= std::min(shape.p2, w - a); ++b) {
      const long double term =
          log_hypergeometric_pmf(n, w, shape.s1, a) + log_hypergeometric_pmf(n - shape.s1, w - a, shape.s2, b) +
          log_hypergeometric_pmf(n - shape.s1 - shape.s2, w - a - b, shape.l, 0);
      if (term > -std::numeric_limits<long double>::infinity()) {
        q += std::exp(term);
        worst_log = std::max(worst_log, -term);
      }
    }
  }
  const long double epsilon = std::numeric_limits<long double>::epsilon();
  const long double margin = std::max<long double>(
      1e-9L, 64.0L * epsilon * (3.0L * static_cast<long double>(w) + worst_log + 64.0L));
  return std::min<long double>(1.0L, q) * (1.0L - margin);
}

// log of the count of all nonzero words of weight w: C(n, w) m^w (m = 3 Pauli symbols per qubit for tripled rows,
// 1 otherwise), capped at the 2^rank - 1 words of the code.
inline long double log_weight_class_cap(int n, int w, bool pauli, int rank) {
  const long double all = log_binomial(n, w) + (pauli ? static_cast<long double>(w) * std::log(3.0L) : 0.0L);
  // log(2^rank - 1), stable for every rank >= 1.
  const long double code =
      static_cast<long double>(rank) * std::log(2.0L) + std::log1p(-std::exp2(-static_cast<long double>(rank)));
  return std::min(all, code);
}

// The data-driven class-size bound. X_t, the number of weight-w words trial t detects, is nonnegative and i.i.d.
// with mean mu = A_w q_w and E[X_t^2] = sum over pairs of P(both detected) <= A_w^2 q_w = mu^2 / q_w. The lower tail
// of a sum of nonnegative variables (Maurer 2003) gives P(mu - Xbar >= t) <= exp(-N t^2 / (2 E[X^2])), so with
// probability >= 1 - delta, mu (1 - sqrt(2 L / (N q_w))) <= Xbar with L = log(1 / delta), and
//
//   A_w <= T_w / (N q_w (1 - sqrt(2 L / (N q_w)))),   T_w = sum_t X_t,
//
// when N q_w > 2 L; +inf otherwise. Returned as a log; q is a lower bound on the detection probability.
inline long double log_data_class_bound(std::uint64_t detections, std::uint64_t trials, long double q,
                                        long double log_inv_delta) {
  if (trials == 0U || !(q > 0.0L)) {
    return std::numeric_limits<long double>::infinity();
  }
  const long double nq = static_cast<long double>(trials) * q;
  const long double ratio = 2.0L * log_inv_delta / nq;
  if (!(ratio < 1.0L)) {
    return std::numeric_limits<long double>::infinity();
  }
  const long double shrink = 1.0L - std::sqrt(ratio);
  // Zero detections bound A_w by zero on the event; the log is then -inf.
  if (detections == 0U) {
    return -std::numeric_limits<long double>::infinity();
  }
  return std::log(static_cast<long double>(detections)) - std::log(nq) - std::log(shrink);
}

// Checkpoints at which the data-driven bound is refreshed: trial counts c_j = ceil(first * ratio^j), distinct and
// increasing; checkpoint j spends delta_A / ((j + 1)(j + 2)), so the bounds of every checkpoint hold together with
// probability >= 1 - delta_A. A_w is a constant, so a bound from any earlier checkpoint stays valid for every later N.
inline std::uint64_t checkpoint_trials(std::size_t j, std::uint64_t first = 64U, long double ratio = 1.25L) {
  std::uint64_t value = first;
  for (std::size_t i = 0U; i < j; ++i) {
    const long double next = std::ceil(static_cast<long double>(value) * ratio);
    value = std::max<std::uint64_t>(value + 1U, static_cast<std::uint64_t>(next));
  }
  return value;
}

inline long double checkpoint_log_inv_delta(std::size_t j, long double delta) {
  return std::log((static_cast<long double>(j) + 1.0L) * (static_cast<long double>(j) + 2.0L)) - std::log(delta);
}

// Upper confidence bound on the capped-trial rate pi from x capped trials among N, valid with probability >= 1 -
// delta: up to 4096 capped trials the Clopper-Pearson upper limit (the largest pi with P(Bin(N, pi) <= x) >= delta,
// from the exact binomial tail), above that the Chernoff limit, which is never smaller; both with an outward margin.
inline long double capped_rate_upper(std::uint64_t capped, std::uint64_t trials, long double delta) {
  if (trials == 0U || capped >= trials) {
    return 1.0L;
  }
  if (capped > 4096U) {
    // Large counts: the Chernoff limit sup{pi : N KL(x / N || pi) <= log(1 / delta)}, since
    // P(Bin(N, pi) <= x) <= exp(-N KL(x / N || pi)) for pi above x / N. It is at least the exact limit and costs
    // O(1) per step.
    const long double rate = static_cast<long double>(capped) / static_cast<long double>(trials);
    const long double budget = std::log(1.0L / delta) / static_cast<long double>(trials);
    const auto kl = [&](long double pi) {
      return rate * std::log(rate / pi) + (1.0L - rate) * std::log((1.0L - rate) / (1.0L - pi));
    };
    long double low = rate;
    long double high = 1.0L;
    for (int iteration = 0; iteration < 128; ++iteration) {
      const long double middle = 0.5L * (low + high);
      if (!(middle > low && middle < high)) {
        break;
      }
      (kl(middle) <= budget ? low : high) = middle;
    }
    return std::min(1.0L, high * (1.0L + 1e-9L) + 1e-12L);
  }
  const auto cdf = [&](long double pi) {
    // P(Bin(N, pi) <= x) by the term recurrence t_{i+1} = t_i (N - i) / (i + 1) pi / (1 - pi), in log space from
    // t_0 = (1 - pi)^N: one logarithm of an exact integer ratio per term, no large log-gamma differences.
    const long double log_odds = std::log(pi) - std::log1p(-pi);
    long double log_term = static_cast<long double>(trials) * std::log1p(-pi);
    long double total = 0.0L;
    for (std::uint64_t i = 0U; i <= capped; ++i) {
      total += std::exp(log_term);
      log_term += std::log(static_cast<long double>(trials - i) / static_cast<long double>(i + 1U)) + log_odds;
    }
    return total;
  };
  long double low = static_cast<long double>(capped) / static_cast<long double>(trials);
  long double high = 1.0L;
  // Bisection until the endpoints stop moving. The tail sum's own rounding (relative ~1e-15) can misplace the
  // crossing by a relative amount of the same order, so the upper end is returned with an outward margin.
  for (int iteration = 0; iteration < 128; ++iteration) {
    const long double middle = 0.5L * (low + high);
    if (!(middle > low && middle < high)) {
      break;
    }
    (cdf(middle) >= delta ? low : high) = middle;
  }
  return std::min(1.0L, high * (1.0L + 1e-9L) + 1e-12L);
}

// The bound at one point: sum over w <= W of min(1, U_w (1 - q_w + pi_U)^N) plus the slack of every confidence
// event the U_w and pi_U rest on.
struct BoundTerms {
  long double sum = 0.0L;
  long double slack = 0.0L;
  long double total() const { return std::min<long double>(1.0L, sum + slack); }
};

}  // namespace sampler_bound
}  // namespace low_weight
