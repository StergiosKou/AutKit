// Checked size arithmetic, exact saturating binomials, and overflow-safe
// deadlines on the shared deadline clock (deadline_clock.hpp) used across native C++ subsystems.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include "deadline_clock.hpp"

namespace checked_math {

constexpr std::uint64_t saturating_u64_add(std::uint64_t left,
                                           std::uint64_t right) noexcept {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  return left > kMax - right ? kMax : left + right;
}

constexpr std::uint64_t saturating_u64_mul(std::uint64_t left,
                                           std::uint64_t right) noexcept {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  if (left == 0U || right == 0U) {
    return 0U;
  }
  return left > kMax / right ? kMax : left * right;
}

inline std::size_t checked_mul_size(
    std::size_t a,
    std::size_t b,
    const char *what = "size multiplication overflow") {
  if (a != 0U && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::length_error(what);
  }
  return a * b;
}

// Exact C(n, p), saturating at UINT64_MAX; returns 0 when p < 0 or p > n.
// Reduces each step by gcd(num, den) before dividing and multiplying so no
// intermediate product can overflow uint64_t unless the exact binomial does.
inline std::uint64_t choose_u64_saturating(std::size_t n, int p) noexcept {
  constexpr std::uint64_t kSaturated = std::numeric_limits<std::uint64_t>::max();
  if (p < 0 || static_cast<std::size_t>(p) > n) {
    return 0ULL;
  }
  const std::uint64_t nn = static_cast<std::uint64_t>(n);
  const std::uint64_t pp = static_cast<std::uint64_t>(p);
  const std::uint64_t k = std::min(pp, nn - pp);
  std::uint64_t value = 1ULL;
  for (std::uint64_t i = 1ULL; i <= k; ++i) {
    const std::uint64_t num = nn - k + i;
    const std::uint64_t g = std::gcd(num, i);
    const std::uint64_t reduced_den = i / g;
    const std::uint64_t reduced_num = num / g;
    value /= reduced_den;
    if (reduced_num != 0ULL && value > kSaturated / reduced_num) {
      return kSaturated;
    }
    value *= reduced_num;
  }
  return value;
}

inline std::size_t choose_size_saturating(std::size_t n, int p) noexcept {
  const std::uint64_t value = choose_u64_saturating(n, p);
  constexpr auto kMaxSize =
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
  return value > kMaxSize ? std::numeric_limits<std::size_t>::max()
                          : static_cast<std::size_t>(value);
}

// Converts a finite timeout budget (seconds) to a deadline-clock deadline without
// signed duration overflow; budgets <= 0 return time_point::max(), and
// non-finite budgets throw std::invalid_argument.
inline autkit_clock::Clock::time_point clock_deadline_after_finite(
    double budget_sec,
    autkit_clock::Clock::time_point now =
        autkit_clock::Clock::now()) {
  using Clock = autkit_clock::Clock;
  if (!std::isfinite(budget_sec)) {
    throw std::invalid_argument("timeout budget must be finite");
  }
  const auto maximum = Clock::time_point::max();
  if (budget_sec <= 0.0) {
    return maximum;
  }
  using FloatingTicks = std::chrono::duration<long double, Clock::period>;
  const long double ticks =
      FloatingTicks(std::chrono::duration<long double>(budget_sec)).count();
  if (ticks >= static_cast<long double>(Clock::duration::max().count())) {
    return maximum;
  }
  const auto delta = Clock::duration(static_cast<Clock::rep>(ticks));
  return now >= maximum - delta ? maximum : now + delta;
}

// Like clock_deadline_after_finite, except +inf is treated as unbounded
// (time_point::max()); NaN still throws std::invalid_argument.
inline autkit_clock::Clock::time_point clock_deadline_or_max(
    double budget_sec,
    autkit_clock::Clock::time_point now =
        autkit_clock::Clock::now()) {
  if (std::isnan(budget_sec)) {
    throw std::invalid_argument("timeout budget must not be NaN");
  }
  if (budget_sec <= 0.0 || !std::isfinite(budget_sec)) {
    return autkit_clock::Clock::time_point::max();
  }
  return clock_deadline_after_finite(budget_sec, now);
}

}  // namespace checked_math
