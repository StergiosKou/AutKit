// Shared CSS-logical orbit enumeration helpers.
//
// The diagonal and commutator native tools need the same orbit of logical-row
// combinations, but they own different downstream arithmetic.  This header
// keeps only the common combinatorial walk here and leaves each tool's phase
// or commutator logic local.
// Ported from CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster, who
// licenses this code to autkit under the MIT License.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../algebra/byte_row_packing.hpp"
#include "../algebra/checked_math.hpp"
#include "../algebra/packed_popcount.hpp"
#include "../parallel/for_each_index.hpp"
#include "css_logical_common.hpp"
#include "../io/json.hpp"

namespace css_logical {

template <typename PackedMatrix, typename Matrix>
struct OrbitData {
  PackedMatrix physical_rows;
  Matrix logical_rows;
  PackedMatrix logical_packed;
};

template <typename PackedMatrix, typename Matrix>
static inline PackedMatrix pack_rows(const Matrix &matrix) {
  if (matrix.empty()) {
    return PackedMatrix();
  }
  const std::size_t cols = matrix.front().size();
  const std::size_t words = (cols + 63U) / 64U;
  PackedMatrix out(matrix.size(), typename PackedMatrix::value_type(words, 0ULL));
  for (std::size_t i = 0; i < matrix.size(); ++i) {
    if (matrix[i].size() != cols) {
      throw std::runtime_error("inconsistent matrix row widths");
    }
    byte_pack::pack_byte_row(
        matrix[i].data(), cols, cols, out[i].data(),
        byte_pack::BinaryBytePolicy::LowBitIsOne);
  }
  return out;
}

template <typename PackedRow>
static inline bool subset_packed(const PackedRow &u, const PackedRow &v) {
  const std::size_t words = std::min(u.size(), v.size());
  for (std::size_t w = 0; w < words; ++w) {
    if ((u[w] & ~v[w]) != 0ULL) {
      return false;
    }
  }
  return true;
}

static inline std::size_t add_saturating(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    return std::numeric_limits<std::size_t>::max();
  }
  return a + b;
}

static inline std::size_t choose_saturating(std::size_t n, int r) {
  return checked_math::choose_size_saturating(n, r);
}

static inline std::size_t orbit_count_saturating(std::size_t rows, int degree) {
  std::size_t count = 0U;
  const std::size_t capped_rows = std::min(rows, static_cast<std::size_t>(std::numeric_limits<int>::max()));
  const int limit = std::min(degree, static_cast<int>(capped_rows));
  for (int d = 0; d <= limit; ++d) {
    count = add_saturating(count, choose_saturating(rows, d));
  }
  return count;
}

static inline bool should_materialize_logical_orbit(std::size_t k,
                                                     std::size_t n,
                                                     int level,
                                                     std::size_t logical_orbit,
                                                     int action_storage_mode) {
  if (action_storage_mode > 0) {
    return true;
  }
  if (action_storage_mode < 0) {
    return false;
  }
  if (k > 64U && level >= 2 && logical_orbit > 10000U) {
    return false;
  }
  const std::size_t per_row = ((n + 63U) / 64U) * 8U + k + ((k + 63U) / 64U) * 8U;
  constexpr std::size_t max_raw_orbit_bytes = 256U * 1024U * 1024U;
  return per_row == 0U || logical_orbit <= max_raw_orbit_bytes / per_row;
}

template <typename OrbitData, typename Row, typename PackedMatrix, typename PackedRow>
static inline void generate_combinations(const PackedMatrix &lx_packed,
                                         int rows_available,
                                         int choose,
                                         PackedRow &cur_phys,
                                         Row &cur_logical,
                                         PackedRow &cur_logical_packed,
                                         OrbitData &out) {
  if (choose == 0) {
    out.physical_rows.push_back(cur_phys);
    out.logical_rows.push_back(cur_logical);
    out.logical_packed.push_back(cur_logical_packed);
    return;
  }
  if (rows_available < choose || rows_available < 1) {
    return;
  }
  // Emit combinations from earlier rows first, then combinations including the
  // current highest row. The order is part of the native report contract.
  if (rows_available > choose) {
    generate_combinations<OrbitData, Row, PackedMatrix, PackedRow>(
        lx_packed, rows_available - 1, choose, cur_phys, cur_logical, cur_logical_packed, out);
  }
  const int i = rows_available - 1;
  for (std::size_t w = 0; w < cur_phys.size(); ++w) {
    cur_phys[w] ^= lx_packed[static_cast<std::size_t>(i)][w];
  }
  cur_logical[static_cast<std::size_t>(i)] = 1U;
  cur_logical_packed[static_cast<std::size_t>(i / 64)] ^=
      (1ULL << static_cast<std::size_t>(i % 64));
  generate_combinations<OrbitData, Row, PackedMatrix, PackedRow>(
      lx_packed, rows_available - 1, choose - 1, cur_phys, cur_logical, cur_logical_packed, out);
  cur_logical_packed[static_cast<std::size_t>(i / 64)] ^=
      (1ULL << static_cast<std::size_t>(i % 64));
  cur_logical[static_cast<std::size_t>(i)] = 0U;
  for (std::size_t w = 0; w < cur_phys.size(); ++w) {
    cur_phys[w] ^= lx_packed[static_cast<std::size_t>(i)][w];
  }
}

template <typename OrbitData, typename Matrix, typename Row, typename PackedMatrix, typename PackedRow>
static inline OrbitData build_orbit_from_packed(const Matrix &LX, int t, const PackedMatrix &lx_packed) {
  OrbitData out;
  const int k = static_cast<int>(LX.size());
  const std::size_t n = LX.empty() ? 0U : LX.front().size();
  const std::size_t phys_words = (n + 63U) / 64U;
  const std::size_t logical_words = (static_cast<std::size_t>(k) + 63U) / 64U;
  PackedRow cur_phys(phys_words, 0ULL);
  Row cur_logical(static_cast<std::size_t>(k), 0U);
  PackedRow cur_logical_packed(logical_words, 0ULL);

  out.physical_rows.push_back(cur_phys);
  out.logical_rows.push_back(cur_logical);
  out.logical_packed.push_back(cur_logical_packed);
  const int limit = std::min(t, k);
  for (int weight = 1; weight <= limit; ++weight) {
    generate_combinations<OrbitData, Row, PackedMatrix, PackedRow>(
        lx_packed, k, weight, cur_phys, cur_logical, cur_logical_packed, out);
  }
  return out;
}

template <typename OrbitDataT, typename Matrix, typename Row, typename PackedMatrix, typename PackedRow>
static inline OrbitDataT build_orbit(const Matrix &logical, int level) {
  const PackedMatrix packed = pack_rows<PackedMatrix>(logical);
  return build_orbit_from_packed<OrbitDataT, Matrix, Row, PackedMatrix, PackedRow>(logical, level, packed);
}

template <typename Int, typename IntRow, typename PackedRow>
static inline Int dot_mod_int_row_packed(const IntRow &z, const PackedRow &x, Int modulus) {
  __int128 total = 0;
  for (std::size_t w = 0; w < x.size(); ++w) {
    std::uint64_t word = x[w];
    while (word != 0ULL) {
      const unsigned bit = static_cast<unsigned>(__builtin_ctzll(word));
      const std::size_t index = w * 64U + static_cast<std::size_t>(bit);
      if (index < z.size()) {
        total += static_cast<__int128>(z[index]);
      }
      word &= word - 1ULL;
    }
  }
  return static_cast<Int>(
      mod_pos_wide(total, static_cast<long long>(modulus)));
}

template <typename OrbitDataT>
static inline std::vector<std::vector<int>> compute_subset_index_lists(const OrbitDataT &orbit) {
  const std::size_t size = orbit.logical_packed.size();
  std::vector<std::vector<int>> out(size);
  for (std::size_t i = 0; i < size; ++i) {
    for (std::size_t j = 0; j < size; ++j) {
      if (subset_packed(orbit.logical_packed[i], orbit.logical_packed[j])) {
        out[i].push_back(static_cast<int>(j));
      }
    }
  }
  return out;
}

template <typename OrbitDataT>
static inline bool logical_orbit_fits_u64(const OrbitDataT &orbit) {
  return orbit.logical_packed.empty() || orbit.logical_packed.front().size() <= 1U;
}

template <typename OrbitDataT>
static inline std::unordered_map<std::uint64_t, std::size_t> compute_logical_mask_index(
    const OrbitDataT &orbit) {
  std::unordered_map<std::uint64_t, std::size_t> out;
  out.reserve(orbit.logical_packed.size() * 2U + 1U);
  for (std::size_t i = 0; i < orbit.logical_packed.size(); ++i) {
    const std::uint64_t mask = orbit.logical_packed[i].empty() ? 0ULL : orbit.logical_packed[i][0];
    out.emplace(mask, i);
  }
  return out;
}

template <typename Int, typename IntRow, typename OrbitDataT>
static inline IntRow action_to_cp_submask(
    const std::unordered_map<std::uint64_t, std::size_t> &mask_index,
    const OrbitDataT &orbit,
    const IntRow &phase_row,
    Int modulus) {
  IntRow out(phase_row.size(), static_cast<Int>(0));
  for (std::size_t i = 0; i < orbit.logical_packed.size(); ++i) {
    const std::uint64_t mask = orbit.logical_packed[i].empty() ? 0ULL : orbit.logical_packed[i][0];
    const unsigned mask_weight = static_cast<unsigned>(packed_popcount::popcount64(mask));
    __int128 acc = 0;
    for (std::uint64_t sub = mask;; sub = (sub - 1ULL) & mask) {
      const auto it = mask_index.find(sub);
      if (it != mask_index.end()) {
        const unsigned sub_weight = static_cast<unsigned>(packed_popcount::popcount64(sub));
        const __int128 phase =
            static_cast<__int128>(phase_row[it->second]);
        acc += ((mask_weight - sub_weight) & 1U) == 0U ? phase : -phase;
      }
      if (sub == 0ULL) {
        break;
      }
    }
    out[i] = static_cast<Int>(
        mod_pos_wide(acc, static_cast<long long>(modulus)));
  }
  return out;
}

template <typename Int, typename IntRow>
static inline IntRow action_to_cp(const std::vector<std::vector<int>> &subset_indices,
                                  const IntRow &phase_row,
                                  Int modulus) {
  IntRow out = phase_row;
  for (std::size_t i = 0; i < out.size(); ++i) {
    Int pivot = static_cast<Int>(out[i] % modulus);
    if (pivot < 0) {
      pivot += modulus;
    }
    if (pivot <= 0) {
      continue;
    }
    for (int raw_index : subset_indices[i]) {
      const std::size_t index = static_cast<std::size_t>(raw_index);
      Int value = static_cast<Int>((out[index] - pivot) % modulus);
      out[index] = value < 0 ? static_cast<Int>(value + modulus) : value;
    }
    out[i] = pivot;
  }
  return out;
}

// Every phase `rows[i] . orbit.physical_rows[j]` modulo the power of two
// `modulus`, as `out[i][j]`. Unsigned sums wrap modulo the word size, which
// the modulus divides, so this equals the exact residue. The orbit rows are
// unpacked to all-ones / zero lanes a block at a time (bounded memory), which
// makes each dot product a branch-free masked sum.
template <typename Lane, typename Int, typename IntMatrix, typename OrbitDataT>
static inline IntMatrix orbit_phases_pow2(const IntMatrix &rows, const OrbitDataT &orbit, Int modulus) {
  using IntRow = typename IntMatrix::value_type;
  const std::size_t columns = orbit.physical_rows.size();
  const std::size_t n = rows.empty() ? 0U : rows.front().size();
  const Lane mask = static_cast<Lane>(static_cast<std::uint64_t>(modulus) - 1U);
  IntMatrix out(rows.size(), IntRow(columns, static_cast<Int>(0)));
  constexpr std::size_t kBlockBytes = std::size_t{16} << 20U;
  const std::size_t block = std::max<std::size_t>(1U, kBlockBytes / std::max<std::size_t>(1U, n * sizeof(Lane)));
  std::vector<Lane> lanes;
  for (std::size_t start = 0; start < columns; start += block) {
    const std::size_t count = std::min(block, columns - start);
    lanes.assign(count * n, Lane{0});
    for (std::size_t j = 0; j < count; ++j) {
      const auto &packed = orbit.physical_rows[start + j];
      Lane *dst = lanes.data() + j * n;
      for (std::size_t w = 0; w < packed.size(); ++w) {
        for (std::uint64_t word = packed[w]; word != 0ULL; word &= word - 1ULL) {
          const std::size_t index = w * 64U + static_cast<std::size_t>(__builtin_ctzll(word));
          if (index < n) {
            dst[index] = static_cast<Lane>(~Lane{0});
          }
        }
      }
    }
    native_parallel::for_each_index(static_cast<int>(rows.size()), rows.size() * count > 4096, [&](int i) {
      const IntRow &src = rows[static_cast<std::size_t>(i)];
      std::vector<Lane> z(n);
      for (std::size_t p = 0; p < n; ++p) {
        z[p] = static_cast<Lane>(static_cast<std::uint64_t>(src[p]));
      }
      IntRow &dst = out[static_cast<std::size_t>(i)];
      for (std::size_t j = 0; j < count; ++j) {
        const Lane *x = lanes.data() + j * n;
        Lane total = 0U;
        for (std::size_t p = 0; p < n; ++p) {
          total = static_cast<Lane>(total + (z[p] & x[p]));
        }
        dst[start + j] = static_cast<Int>(total & mask);
      }
    });
  }
  return out;
}

template <typename Int, typename IntMatrix, typename OrbitDataT>
static inline IntMatrix compute_cp_vectors_direct(const IntMatrix &rows,
                                                  const OrbitDataT &orbit,
                                                  Int modulus) {
  using IntRow = typename IntMatrix::value_type;
  const bool use_submask = logical_orbit_fits_u64(orbit);
  const bool pow2_modulus = modulus > 1 && (modulus & (modulus - 1)) == 0;
  bool uniform = pow2_modulus && !orbit.physical_rows.empty();
  const std::size_t width = rows.empty() ? 0U : rows.front().size();
  for (std::size_t i = 0; uniform && i < rows.size(); ++i) {
    uniform = rows[i].size() == width;
  }
  if (uniform) {
    // The masked sums scan every coordinate of every orbit row; the packed dot
    // products cost about one step per set bit. Unpack only dense orbits.
    std::size_t set_bits = 0U;
    for (const auto &packed : orbit.physical_rows) {
      for (const std::uint64_t word : packed) {
        set_bits += static_cast<std::size_t>(__builtin_popcountll(word));
      }
    }
    uniform = 4U * set_bits >= orbit.physical_rows.size() * width;
  }
  if (uniform) {
    // The masked-sum phases equal `dot_mod_int_row_packed`'s, which ignores
    // orbit bits past the row width just as the unpacking does.
    const IntMatrix phases =
        static_cast<std::uint64_t>(modulus) <= (std::uint64_t{1} << 32U)
            ? orbit_phases_pow2<std::uint32_t>(rows, orbit, modulus)
            : orbit_phases_pow2<std::uint64_t>(rows, orbit, modulus);
    const auto mask_index = use_submask ? compute_logical_mask_index(orbit)
                                        : std::unordered_map<std::uint64_t, std::size_t>();
    const auto subset_indices = use_submask ? std::vector<std::vector<int>>()
                                            : compute_subset_index_lists(orbit);
    IntMatrix out(rows.size());
    native_parallel::for_each_index(static_cast<int>(rows.size()), rows.size() * orbit.physical_rows.size() > 4096,
                                    [&](int i) {
      const IntRow &phase_row = phases[static_cast<std::size_t>(i)];
      out[static_cast<std::size_t>(i)] =
          use_submask ? action_to_cp_submask<Int>(mask_index, orbit, phase_row, modulus)
                      : action_to_cp<Int>(subset_indices, phase_row, modulus);
    });
    return out;
  }
  const auto mask_index = use_submask ? compute_logical_mask_index(orbit)
                                      : std::unordered_map<std::uint64_t, std::size_t>();
  const auto subset_indices = use_submask ? std::vector<std::vector<int>>()
                                          : compute_subset_index_lists(orbit);
  const std::size_t columns = orbit.physical_rows.size();
  IntMatrix out(rows.size());
  native_parallel::for_each_index(static_cast<int>(rows.size()), rows.size() * columns > 4096, [&](int i) {
    IntRow phase_row(columns, static_cast<Int>(0));
    for (int j = 0; j < static_cast<int>(columns); ++j) {
      phase_row[static_cast<std::size_t>(j)] = dot_mod_int_row_packed<Int>(
          rows[static_cast<std::size_t>(i)], orbit.physical_rows[static_cast<std::size_t>(j)], modulus);
    }
    out[static_cast<std::size_t>(i)] =
        use_submask ? action_to_cp_submask<Int>(mask_index, orbit, phase_row, modulus)
                    : action_to_cp<Int>(subset_indices, phase_row, modulus);
  });
  return out;
}

}  // namespace css_logical
