// High-modulus checks for the shared CSS-logical arithmetic.
// This executable is intentionally dependency-light so ASan/UBSan can run it
// without Python or nanobind in the process.

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/css_logical/css_logical_common.hpp"
#include "../core/css_logical/css_logical_orbit.hpp"
#include "../core/css_logical/css_logical_native_types.hpp"

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

long long reference_div_mod(
    long long a, long long b, long long modulus) {
  a = css_logical::mod_pos(a, modulus);
  b = css_logical::mod_pos(b, modulus);
  if (b < 1LL) {
    return -1LL;
  }
  const long long divisor = css_logical::gcd_ll(b, modulus);
  if (css_logical::mod_pos(a, divisor) != 0LL) {
    return -1LL;
  }
  __int128 lifted = static_cast<__int128>(a);
  while (lifted % static_cast<__int128>(b) != 0) {
    lifted += static_cast<__int128>(modulus);
  }
  return css_logical::mod_pos_wide(
      lifted / static_cast<__int128>(b), modulus);
}

void check_small_division_parity() {
  for (long long modulus = 1LL; modulus <= 128LL; modulus *= 2LL) {
    for (long long a = -2LL * modulus; a <= 2LL * modulus; ++a) {
      for (long long b = -2LL * modulus; b <= 2LL * modulus; ++b) {
        require(
            css_logical::div_mod(a, b, modulus) ==
                reference_div_mod(a, b, modulus),
            "direct modular division disagrees with the lift definition");
      }
    }
  }
}

void check_level_62_arithmetic() {
  constexpr long long modulus = 1LL << 62;
  constexpr long long high = modulus - 1LL;
  require(css_logical::add_mod(high, high, modulus) == modulus - 2LL,
          "high-modulus addition failed");
  require(css_logical::sub_mod(0LL, high, modulus) == 1LL,
          "high-modulus subtraction failed");
  require(css_logical::mul_mod(high, high, modulus) == 1LL,
          "high-modulus multiplication failed");
  require(css_logical::div_mod(1LL, 7LL, modulus) ==
              reference_div_mod(1LL, 7LL, modulus),
          "high-modulus division failed");

  const css_logical::HowellRow scaled =
      css_logical::scaled_row({high, high - 1LL}, high, modulus);
  require(scaled.size() == 2U && scaled[0] == 1LL && scaled[1] == 2LL,
          "overflow-safe Howell row scaling failed");
  const css_logical::HowellRow combined =
      css_logical::row_lincomb(
          {high, high - 1LL}, high, {high - 2LL, high - 3LL}, high, modulus);
  require(combined.size() == 2U &&
              combined[0] == 4LL && combined[1] == 6LL,
          "overflow-safe Howell row combination failed");

  const long long a = high - 1234567LL;
  const long long b = high - 7654321LL;
  const auto transform = css_logical::gcdex(a, b, modulus);
  const long long expected_gcd =
      css_logical::gcd_ll(css_logical::gcd_ll(a, b), modulus);
  require(
      css_logical::add_mod(
          css_logical::mul_mod(transform[0][0], a, modulus),
          css_logical::mul_mod(transform[0][1], b, modulus),
          modulus) == expected_gcd,
      "extended-GCD first row failed");
  require(
      css_logical::add_mod(
          css_logical::mul_mod(transform[1][0], a, modulus),
          css_logical::mul_mod(transform[1][1], b, modulus),
          modulus) == 0LL,
      "extended-GCD annihilator row failed");

  const css_logical::HowellMatrix howell =
      css_logical::get_howell(
          {{high, high - 1LL}, {high - 2LL, high - 3LL}},
          modulus);
  for (const auto &row : howell) {
    for (const long long value : row) {
      require(value >= 0LL && value < modulus,
              "Howell output escaped its canonical residue range");
    }
  }

  const std::vector<long long> phase_source(8U, high);
  const std::vector<std::uint64_t> all_eight_bits{0xffULL};
  require(
      css_logical::dot_mod_int_row_packed<long long>(
          phase_source, all_eight_bits, modulus) == modulus - 8LL,
      "packed phase dot product overflowed before modular reduction");

  struct LogicalOrbit {
    std::vector<std::vector<std::uint64_t>> logical_packed;
  } orbit{{{0ULL}, {1ULL}, {2ULL}, {3ULL}}};
  const auto mask_index =
      css_logical::compute_logical_mask_index(orbit);
  const std::vector<long long> phases{high, high, high, high};
  const std::vector<long long> cp =
      css_logical::action_to_cp_submask<long long>(
          mask_index, orbit, phases, modulus);
  require(cp.size() == 4U && cp[3] == 0LL,
          "submask phase transform overflowed before modular reduction");
}

void check_compiled_comm_core() {
  using namespace css_logical_native;
  constexpr long long modulus = 1LL << 62;
  const BinaryMatrix sx{{1U, 0U}};
  const BinaryMatrix lx{{0U, 1U}};
  const CssLogicalRunControls controls{};
  const CommResult result =
      run_comm(sx, lx, BinaryMatrix(), 2U, 62, false, controls);
  require(result.level == 62 && result.n == modulus,
          "compiled comm core lost the level-62 modulus");
  for (const CommIntMatrix *matrix :
       {&result.k_l, &result.q_list, &result.k_m}) {
    for (const CommIntRow &row : *matrix) {
      for (const long long value : row) {
        require(value >= 0LL && value < modulus,
                "compiled comm core emitted a non-canonical residue");
      }
    }
  }

  const css_logical::HowellMatrix zero_prefix =
      css_logical::get_howell_prefix(
          {{0LL, 0LL}, {0LL, 0LL}, {0LL, 0LL}}, 4LL, 2U, 1U);
  require(zero_prefix.size() == 1U,
          "get_howell_prefix all-zero shortcut failed to trim rows past r0");

  const CommResult xx_comm =
      run_comm({{1U, 1U}}, {{1U, 0U}}, BinaryMatrix(), 2U, 2, false, controls);
  for (const CommIntRow &row : xx_comm.k_l) {
    for (const long long value : row) {
      require((value & 1LL) == 0LL,
              "trivial SZ at level 2 admitted a non-Pauli phase generator");
    }
  }
}

}  // namespace

int main() {
  try {
    check_small_division_parity();
    check_level_62_arithmetic();
    check_compiled_comm_core();
    std::cout << "all CSS-logical modular arithmetic checks PASSED\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "CSS-logical modular arithmetic check FAILED: "
              << error.what() << '\n';
    return 1;
  }
}
