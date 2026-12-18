// Shared column-permutation helpers used by quantum and intersection kernels.
//
// `Perm` is the `std::vector<int>` representation of a permutation
// of `{0, ..., n-1}` where `Perm[i]` is the image of `i`. All helpers are
// `inline` so one header-owned implementation can be optimized at each call
// site without violating the one-definition rule.
//
// `perm_compose` uses `__restrict__` pointers and a 4-way unroll because it
// runs in the Schreier-chain hot path.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef NATIVE_RESTRICT
#if defined(__GNUC__) || defined(__clang__)
#define NATIVE_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define NATIVE_RESTRICT __restrict
#else
#define NATIVE_RESTRICT
#endif
#endif

namespace permutation {

using Perm = std::vector<int>;

// Identity permutation of length `n`.
inline Perm perm_identity(int n) {
  Perm p(static_cast<std::size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    p[static_cast<std::size_t>(i)] = i;
  }
  return p;
}

// A full cycle and one adjacent transposition generate the symmetric group.
// Degree 2 needs only the transposition; degrees 0 and 1 are trivial. Keeping
// this construction here prevents analytic code-automorphism lanes from
// drifting onto different generator conventions.
inline std::vector<Perm> standard_symmetric_group_generators(int degree) {
  std::vector<Perm> generators;
  if (degree <= 1) {
    return generators;
  }
  Perm transposition = perm_identity(degree);
  std::swap(transposition[0], transposition[1]);
  if (degree >= 3) {
    Perm cycle(static_cast<std::size_t>(degree), 0);
    for (int point = 0; point < degree; ++point) {
      cycle[static_cast<std::size_t>(point)] = (point + 1) % degree;
    }
    generators.push_back(std::move(cycle));
  }
  generators.push_back(std::move(transposition));
  return generators;
}

// Canonical constant-size generators for S_block_count wr S_points in the
// block-major layout point + block*points used by QPCM/CSS transports.  Lift
// S_points across every block and add S_block_count on the first local tuple;
// conjugation supplies the independent local action at every other tuple.
inline std::vector<Perm> standard_block_wreath_group_generators(
    int degree,
    int block_count) {
  if (degree < 0 || block_count <= 1 || degree % block_count != 0) {
    throw std::invalid_argument(
        "block-wreath generators require nonnegative divisible degree and block_count > 1");
  }
  const int points = degree / block_count;
  std::vector<Perm> generators;
  if (points == 0) {
    return generators;
  }

  for (const Perm &point_perm : standard_symmetric_group_generators(points)) {
    Perm permutation = perm_identity(degree);
    for (int block = 0; block < block_count; ++block) {
      const int offset = block * points;
      for (int point = 0; point < points; ++point) {
        permutation[static_cast<std::size_t>(offset + point)] =
            offset + point_perm[static_cast<std::size_t>(point)];
      }
    }
    generators.push_back(std::move(permutation));
  }
  for (const Perm &block_perm : standard_symmetric_group_generators(block_count)) {
    Perm permutation = perm_identity(degree);
    for (int block = 0; block < block_count; ++block) {
      permutation[static_cast<std::size_t>(block * points)] =
          block_perm[static_cast<std::size_t>(block)] * points;
    }
    generators.push_back(std::move(permutation));
  }
  return generators;
}

// True when `p` is the identity permutation, returning at the first moved
// point.
inline bool perm_is_identity(const Perm &p) {
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (p[i] != static_cast<int>(i)) {
      return false;
    }
  }
  return true;
}

// Validate a full image-list permutation, reusing caller-owned marker storage.
inline bool perm_is_valid(
    const Perm &permutation,
    int degree,
    std::vector<std::uint8_t> &seen) {
  if (degree < 0 ||
      permutation.size() != static_cast<std::size_t>(degree)) {
    return false;
  }
  seen.assign(static_cast<std::size_t>(degree), 0U);
  for (int image : permutation) {
    if (image < 0 || image >= degree ||
        seen[static_cast<std::size_t>(image)] != 0U) {
      return false;
    }
    seen[static_cast<std::size_t>(image)] = 1U;
  }
  return true;
}

// out = a * b, reusing `out`'s storage. The 4-way unroll plus `__restrict__`
// pointer hints preserve the tight contiguous inner loop used by intersection.
inline void perm_compose_into(const Perm &a, const Perm &b, Perm &out) {
  const std::size_t n = a.size();
  out.resize(n);
  const int *NATIVE_RESTRICT ap = a.data();
  const int *NATIVE_RESTRICT bp = b.data();
  int *NATIVE_RESTRICT cp = out.data();
  std::size_t i = 0;
  for (; i + 4U <= n; i += 4U) {
    cp[i] = ap[static_cast<std::size_t>(bp[i])];
    cp[i + 1U] = ap[static_cast<std::size_t>(bp[i + 1U])];
    cp[i + 2U] = ap[static_cast<std::size_t>(bp[i + 2U])];
    cp[i + 3U] = ap[static_cast<std::size_t>(bp[i + 3U])];
  }
  for (; i < n; ++i) {
    cp[i] = ap[static_cast<std::size_t>(bp[i])];
  }
}

// (a * b)[i] = a[b[i]].
inline Perm perm_compose(const Perm &a, const Perm &b) {
  Perm c;
  perm_compose_into(a, b, c);
  return c;
}

// Compute a * b * c directly, avoiding the temporary permutation created by
// two nested compositions.
inline Perm perm_compose_three(
    const Perm &a,
    const Perm &b,
    const Perm &c) {
  const std::size_t n = a.size();
  Perm result(n, 0);
  const int *NATIVE_RESTRICT ap = a.data();
  const int *NATIVE_RESTRICT bp = b.data();
  const int *NATIVE_RESTRICT cp = c.data();
  int *NATIVE_RESTRICT rp = result.data();
  std::size_t i = 0;
  for (; i + 4U <= n; i += 4U) {
    rp[i] = ap[static_cast<std::size_t>(
        bp[static_cast<std::size_t>(cp[i])])];
    rp[i + 1U] = ap[static_cast<std::size_t>(
        bp[static_cast<std::size_t>(cp[i + 1U])])];
    rp[i + 2U] = ap[static_cast<std::size_t>(
        bp[static_cast<std::size_t>(cp[i + 2U])])];
    rp[i + 3U] = ap[static_cast<std::size_t>(
        bp[static_cast<std::size_t>(cp[i + 3U])])];
  }
  for (; i < n; ++i) {
    rp[i] = ap[static_cast<std::size_t>(
        bp[static_cast<std::size_t>(cp[i])])];
  }
  return result;
}

// `inv[p[i]] = i`. Out-of-range image positions are ignored so the helper is
// well-defined for partial mappings as well as validated permutations.
inline Perm perm_inverse(const Perm &p) {
  const std::size_t n = p.size();
  Perm inv(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const int img = p[i];
    if (img >= 0 && static_cast<std::size_t>(img) < n) {
      inv[static_cast<std::size_t>(img)] = static_cast<int>(i);
    }
  }
  return inv;
}

// Validates the digit body of a single "/n1,n2,.../"-delimited permutation
// listing and optionally decodes it.  A null output performs a count-only
// pass without allocating.  automorphisms uses that pass to reserve only the
// configured emitted prefix before decoding; the ordinary parser below keeps
// the same shared syntax implementation for all native callers.
template <class Emit>
static inline bool visit_slash_permutation(const std::string_view src,
                                            std::size_t body_start,
                                            std::size_t body_end,
                                            std::size_t &value_count,
                                            Emit &&emit) {
  value_count = 0U;
  long long value = 0;
  bool in_number = false;
  bool saw_number = false;

  auto finish_number = [&]() -> bool {
    if (!in_number) {
      return true;
    }
    if (value <= 0 || value > static_cast<long long>(std::numeric_limits<int>::max())) {
      return false;
    }
    if (!emit(value_count, static_cast<int>(value) - 1)) {
      return false;
    }
    ++value_count;
    value = 0;
    in_number = false;
    saw_number = true;
    return true;
  };

  for (std::size_t i = body_start; i < body_end; ++i) {
    const unsigned char ch = static_cast<unsigned char>(src[i]);
    if (std::isdigit(ch)) {
      in_number = true;
      const int digit = static_cast<int>(ch - static_cast<unsigned char>('0'));
      if (value > (std::numeric_limits<long long>::max() - digit) / 10) {
        return false;
      }
      value = value * 10 + digit;
    } else if (ch == static_cast<unsigned char>(',') || std::isspace(ch)) {
      if (!finish_number()) {
        return false;
      }
    } else {
      return false;
    }
  }
  if (!finish_number()) {
    return false;
  }
  return saw_number && value_count != 0U;
}

static inline bool scan_slash_permutation(const std::string_view src,
                                           std::size_t body_start,
                                           std::size_t body_end,
                                           std::size_t &value_count) {
  return visit_slash_permutation(
      src, body_start, body_end, value_count,
      [](std::size_t, int) { return true; });
}

// Parses directly into caller-owned storage of `capacity` values and reports
// the parsed count in `value_count`; false when the body is invalid or holds
// more than `capacity` values. This overload keeps the memory-admitted flat
// backend-result path allocation-free while sharing the same syntax owner as
// the ordinary `Perm` parser below.
static inline bool parse_slash_permutation(
    const std::string_view src,
    std::size_t body_start,
    std::size_t body_end,
    int *output,
    std::size_t capacity,
    std::size_t &value_count) {
  return visit_slash_permutation(
      src, body_start, body_end, value_count,
      [output, capacity](std::size_t index, int value) {
        if (index >= capacity) {
          return false;
        }
        output[index] = value;
        return true;
      });
}

// Parses into a 0-based `Perm`. Returns false on overflow, a non-digit,
// non-comma, non-whitespace byte, or an empty result.
static inline bool parse_slash_permutation(const std::string_view src,
                                            std::size_t body_start,
                                            std::size_t body_end,
                                            Perm &perm) {
  perm.clear();
  std::size_t value_count = 0U;
  return visit_slash_permutation(
      src, body_start, body_end, value_count,
      [&perm](std::size_t, int value) {
        perm.push_back(value);
        return true;
      });
}

}  // namespace permutation
