// The one random source of the low-weight searches: xoshiro256** seeded
// through splitmix64, Lemire's unbiased bounded integers and a Fisher-Yates
// shuffle built on them. Every draw is a pure function of the seed, so a seeded
// search is reproducible on every platform and standard library.
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>

#include "../algebra/splitmix64.hpp"

namespace low_weight {

class Rng {
 public:
  using result_type = std::uint64_t;
  static constexpr result_type min() { return 0U; }
  static constexpr result_type max() { return ~result_type{0}; }

  explicit Rng(std::uint64_t seed_value = 0U) { seed(seed_value); }

  void seed(std::uint64_t seed_value) {
    std::uint64_t x = seed_value;
    for (std::uint64_t &word : state_) {
      word = splitmix64(x);  // the SplitMix64 stream from seed_value
      x += 0x9E3779B97F4A7C15ULL;
    }
  }

  result_type operator()() {
    const std::uint64_t result = rotl(state_[1] * 5U, 7) * 9U;
    const std::uint64_t t = state_[1] << 17U;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return result;
  }

 private:
  static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  std::uint64_t state_[4] = {0U, 0U, 0U, 0U};
};

// Uniform integer in [0, bound), bound > 0, without modulo bias (Lemire 2019).
inline std::uint64_t bounded(Rng &rng, std::uint64_t bound) {
  unsigned __int128 product = static_cast<unsigned __int128>(rng()) * bound;
  auto low = static_cast<std::uint64_t>(product);
  if (low < bound) {
    const std::uint64_t threshold = (0U - bound) % bound;
    while (low < threshold) {
      product = static_cast<unsigned __int128>(rng()) * bound;
      low = static_cast<std::uint64_t>(product);
    }
  }
  return static_cast<std::uint64_t>(product >> 64U);
}

// Uniform integer in [lo, hi], lo <= hi.
inline std::size_t uniform_index(Rng &rng, std::size_t lo, std::size_t hi) {
  const auto span = static_cast<std::uint64_t>(hi - lo);
  if (span == ~std::uint64_t{0}) {
    return lo + static_cast<std::size_t>(rng());  // the full 64-bit range
  }
  return lo + static_cast<std::size_t>(bounded(rng, span + 1U));
}

// Fisher-Yates shuffle of [first, last).
template <class RandomIt>
inline void shuffle(RandomIt first, RandomIt last, Rng &rng) {
  const auto n = static_cast<std::uint64_t>(std::distance(first, last));
  for (std::uint64_t i = n; i > 1U; --i) {
    const std::uint64_t j = bounded(rng, i);
    using std::swap;
    swap(first[static_cast<std::ptrdiff_t>(i - 1U)], first[static_cast<std::ptrdiff_t>(j)]);
  }
}

}  // namespace low_weight
