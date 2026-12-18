// Exact parity-phase terms of physical diagonal rows on logical X supports.
//
// A physical diagonal row `z` acts on logical bits `x` with phase
// `sum_j z[j] * parity(LX[:, j] & x)` modulo `modulus`. Columns with the same
// logical support combine into one parity term, so a row has at most one
// term per distinct nonempty column support.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace css_logical_native {

struct ParityTerms {
  // Distinct nonempty column supports ordered by weight, then by their
  // ascending qubit lists: group g is written `[q0,q1,...]` in
  // support_text[support_offsets[g] .. support_offsets[g + 1]).
  std::vector<std::int64_t> support_offsets;
  std::string support_text;
  // Row r has the nonzero terms [row_offsets[r], row_offsets[r + 1]) in group
  // order: term_group names the support, term_coefficient the phase in
  // [1, modulus).
  std::vector<std::int64_t> row_offsets;
  std::vector<std::int64_t> term_group;
  std::vector<std::int64_t> term_coefficient;
};

// `z` is rows x n (row-major), `lx` is k x n with 0/1 bytes, `modulus` >= 1.
inline ParityTerms parity_terms(const std::int64_t *z, std::size_t rows, const std::int8_t *lx, std::size_t k,
                                std::size_t n, std::int64_t modulus) {
  const std::size_t words = (k + 63U) / 64U;
  std::vector<std::uint64_t> keys(n * words, 0U);
  for (std::size_t q = 0; q < k; ++q) {
    const std::int8_t *row = lx + q * n;
    const std::uint64_t bit = 1ULL << (q & 63U);
    const std::size_t word = q >> 6U;
    for (std::size_t j = 0; j < n; ++j) {
      if (row[j] != 0) {
        keys[j * words + word] |= bit;
      }
    }
  }
  std::vector<std::uint32_t> weight(n, 0U);
  std::vector<std::size_t> order;
  order.reserve(n);
  for (std::size_t j = 0; j < n; ++j) {
    std::uint32_t w = 0;
    for (std::size_t t = 0; t < words; ++t) {
      w += static_cast<std::uint32_t>(__builtin_popcountll(keys[j * words + t]));
    }
    weight[j] = w;
    if (w != 0U) {
      order.push_back(j);
    }
  }
  // Same weight: the support holding the lowest differing qubit comes first,
  // which is the order of the ascending qubit lists. Ties keep column order.
  auto compare = [&](std::size_t a, std::size_t b) {
    if (weight[a] != weight[b]) {
      return weight[a] < weight[b];
    }
    for (std::size_t t = 0; t < words; ++t) {
      const std::uint64_t x = keys[a * words + t] ^ keys[b * words + t];
      if (x != 0U) {
        return (keys[a * words + t] & (x & (~x + 1U))) != 0U;
      }
    }
    return false;
  };
  std::stable_sort(order.begin(), order.end(), compare);

  ParityTerms out;
  std::vector<std::int64_t> group(n, -1);
  out.support_offsets.push_back(0);
  for (std::size_t i = 0; i < order.size(); ++i) {
    const std::size_t j = order[i];
    if (i == 0U || compare(order[i - 1U], j)) {
      char separator = '[';
      for (std::size_t t = 0; t < words; ++t) {
        for (std::uint64_t w = keys[j * words + t]; w != 0U; w &= w - 1U) {
          out.support_text.push_back(separator);
          out.support_text += std::to_string(64U * t + static_cast<std::size_t>(__builtin_ctzll(w)));
          separator = ',';
        }
      }
      out.support_text.push_back(']');
      out.support_offsets.push_back(static_cast<std::int64_t>(out.support_text.size()));
    }
    group[j] = static_cast<std::int64_t>(out.support_offsets.size()) - 2;
  }

  const std::size_t groups = out.support_offsets.size() - 1U;
  const auto m = static_cast<unsigned __int128>(modulus);
  std::vector<unsigned __int128> sums(groups, 0U);
  out.row_offsets.push_back(0);
  for (std::size_t r = 0; r < rows; ++r) {
    std::fill(sums.begin(), sums.end(), 0U);
    const std::int64_t *row = z + r * n;
    for (std::size_t j = 0; j < n; ++j) {
      const std::int64_t value = ((row[j] % modulus) + modulus) % modulus;
      if (value != 0 && group[j] >= 0) {
        sums[static_cast<std::size_t>(group[j])] += static_cast<unsigned __int128>(value);
      }
    }
    for (std::size_t g = 0; g < groups; ++g) {
      const auto value = static_cast<std::int64_t>(sums[g] % m);
      if (value != 0) {
        out.term_group.push_back(static_cast<std::int64_t>(g));
        out.term_coefficient.push_back(value);
      }
    }
    out.row_offsets.push_back(static_cast<std::int64_t>(out.term_group.size()));
  }
  return out;
}

}  // namespace css_logical_native
