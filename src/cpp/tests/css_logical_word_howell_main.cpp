// Randomized cross-checks of the word-level CSS-logical kernels against the
// original long-long arithmetic: the reduced Howell form `get_howell` takes for
// a power-of-two modulus against `get_howell_prefix`, and the masked-sum orbit
// phases of `compute_cp_vectors_direct` against `dot_mod_int_row_packed`, and
// every compiled first-nonzero byte scan against a plain loop.
// Header-only, so a test can compile it with any flags.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/algebra/byte_scan.hpp"
#include "../core/css_logical/css_logical_common.hpp"
#include "../core/css_logical/css_logical_orbit.hpp"

namespace {

using Matrix = std::vector<std::vector<std::uint8_t>>;
using PackedMatrix = std::vector<std::vector<std::uint64_t>>;
using OrbitData = css_logical::OrbitData<PackedMatrix, Matrix>;

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

long long random_entry(std::mt19937_64 &rng, long long modulus, double density) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  if (unit(rng) >= density) {
    return 0LL;
  }
  // Favour small 2-adic valuations and the top of the range alike.
  const std::uint64_t raw = rng();
  const int shift = static_cast<int>(rng() % 4U) == 0 ? static_cast<int>(rng() % 62U) : 0;
  return static_cast<long long>((raw << shift) & static_cast<std::uint64_t>(modulus - 1LL));
}

void check_howell(std::mt19937_64 &rng, int trials) {
  const int bits_choices[] = {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 62};
  for (int trial = 0; trial < trials; ++trial) {
    const int bits = bits_choices[rng() % (sizeof(bits_choices) / sizeof(bits_choices[0]))];
    const long long modulus = 1LL << bits;
    const std::size_t rows = rng() % 14U;
    const std::size_t cols = 1U + rng() % 14U;
    const std::size_t r0 = rng() % 3U;
    const double density = 0.1 + 0.9 * static_cast<double>(rng() % 100U) / 100.0;
    css_logical::HowellMatrix A(rows, css_logical::HowellRow(cols, 0LL));
    for (auto &row : A) {
      for (auto &x : row) {
        x = random_entry(rng, modulus, density);
      }
    }
    // Duplicate and scaled rows exercise annihilator chains.
    if (rows >= 2U && rng() % 2U == 0U) {
      for (std::size_t j = 0; j < cols; ++j) {
        A[rows - 1U][j] = css_logical::mul_mod(A[0][j], 2LL, modulus);
      }
    }
    const css_logical::HowellMatrix fast = css_logical::get_howell(A, modulus, r0);
    const css_logical::HowellMatrix reference = css_logical::get_howell_prefix(A, modulus, cols, r0);
    require(fast == reference,
            "word-level Howell form differs from the reference (trial " + std::to_string(trial) +
                ", bits " + std::to_string(bits) + ")");
  }
}

void check_orbit_phases(std::mt19937_64 &rng, int trials) {
  const int levels[] = {1, 2, 3, 4, 5, 31, 32, 33, 62};
  for (int trial = 0; trial < trials; ++trial) {
    const int level = levels[rng() % (sizeof(levels) / sizeof(levels[0]))];
    const long long modulus = 1LL << level;
    const std::size_t n = 1U + rng() % 150U;
    const std::size_t k = 1U + rng() % 5U;
    Matrix lx(k, std::vector<std::uint8_t>(n, 0U));
    for (auto &row : lx) {
      for (auto &bit : row) {
        bit = static_cast<std::uint8_t>(rng() & 1U);
      }
    }
    const OrbitData orbit = css_logical::build_orbit<OrbitData, Matrix, std::vector<std::uint8_t>, PackedMatrix,
                                                     std::vector<std::uint64_t>>(lx, std::min(level, 3));
    std::vector<std::vector<long long>> rows(1U + rng() % 6U, std::vector<long long>(n, 0LL));
    for (auto &row : rows) {
      for (auto &x : row) {
        x = random_entry(rng, modulus, 0.7);
      }
    }
    const auto fast = css_logical::compute_cp_vectors_direct<long long>(rows, orbit, modulus);
    const auto mask_index = css_logical::compute_logical_mask_index(orbit);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      std::vector<long long> phases(orbit.physical_rows.size());
      for (std::size_t j = 0; j < phases.size(); ++j) {
        phases[j] = css_logical::dot_mod_int_row_packed<long long>(rows[i], orbit.physical_rows[j], modulus);
      }
      const auto reference = css_logical::action_to_cp_submask<long long>(mask_index, orbit, phases, modulus);
      require(fast[i] == reference, "masked-sum orbit phases differ from the reference (trial " +
                                        std::to_string(trial) + ")");
    }
  }
}


// Every compiled byte-scan backend, and `pow2::first_nonzero` for every word
// width, against a plain loop: rows of 0-300 bytes at every alignment offset,
// with the first nonzero byte anywhere (or none) and noise after it.
void check_byte_scan(std::mt19937_64 &rng) {
  const byte_scan::Backend backends[] = {byte_scan::Backend::Auto, byte_scan::Backend::Scalar,
                                         byte_scan::Backend::Neon, byte_scan::Backend::Avx2,
                                         byte_scan::Backend::Avx512};
  std::vector<std::uint8_t> buffer(400U);
  for (std::size_t offset = 0; offset < 16U; ++offset) {
    for (std::size_t count = 0; count <= 300U; ++count) {
      for (std::size_t first = 0; first <= count; first += 1U + (count > 70U ? rng() % 7U : 0U)) {
        std::fill(buffer.begin(), buffer.end(), std::uint8_t{0});
        // Nonzero bytes outside the row must not be read as part of it.
        if (offset > 0U) {
          buffer[offset - 1U] = 0xA5U;
        }
        buffer[offset + count] = 0x5AU;
        for (std::size_t i = first; i < count; ++i) {
          buffer[offset + i] = i == first ? static_cast<std::uint8_t>(1U + rng() % 255U)
                                          : static_cast<std::uint8_t>(rng() & 0xFFU);
        }
        for (const byte_scan::Backend backend : backends) {
          if (!byte_scan::backend_available(backend)) {
            continue;
          }
          require(byte_scan::first_nonzero_byte(buffer.data() + offset, count, backend) == first,
                  "byte scan backend " + std::to_string(static_cast<int>(backend)) + " missed byte " +
                      std::to_string(first) + " of " + std::to_string(count));
        }
      }
    }
  }
  const auto check_width = [&](auto word) {
    using W = decltype(word);
    std::vector<W> row(70U);
    for (std::size_t from = 0; from <= row.size(); ++from) {
      for (std::size_t at = 0; at <= row.size(); ++at) {
        std::fill(row.begin(), row.end(), W{0});
        if (at < row.size()) {
          row[at] = static_cast<W>(W{1} << (rng() % (8U * sizeof(W))));
        }
        const std::size_t expected = at >= from ? at : row.size();
        require(css_logical::pow2::first_nonzero(row.data(), from, row.size()) == expected,
                "pow2::first_nonzero missed an entry");
      }
    }
  };
  check_width(std::uint8_t{});
  check_width(std::uint16_t{});
  check_width(std::uint32_t{});
  check_width(std::uint64_t{});
}
}  // namespace

int main(int argc, char **argv) {
  try {
    const int trials = argc > 1 ? std::stoi(argv[1]) : 3000;
    std::mt19937_64 rng(20261113ULL);
    check_howell(rng, trials);
    check_orbit_phases(rng, trials / 10);
    check_byte_scan(rng);
    std::cout << "byte scan backends run: scalar";
    for (const auto &[backend, name] : {std::pair{byte_scan::Backend::Neon, "neon"},
                                        std::pair{byte_scan::Backend::Avx2, "avx2"},
                                        std::pair{byte_scan::Backend::Avx512, "avx512"}}) {
      if (byte_scan::backend_available(backend)) std::cout << " " << name;
    }
    std::cout << "\nword-level css-logical kernels match the reference\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
