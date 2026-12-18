// Packed GF(2) matrix storage, row operations, RREF and text/binary IO.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../io/binary_io.hpp"
#include "../algebra/packed_block_support.hpp"
#include "../algebra/packed_rref.hpp"
#include "../algebra/packed_words.hpp"
#include "low_weight_native_types.hpp"

namespace low_weight {

struct Matrix {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t words = 0;
  std::vector<std::uint64_t> data;

  Matrix() = default;
  Matrix(std::size_t r, std::size_t c)
      : rows(r), cols(c), words(checked_word_count(c)),
        data(checked_element_count(r, words), 0ULL) {}

  static std::size_t checked_word_count(std::size_t column_count) {
    return native_common::packed_word_count(column_count);
  }

  static std::size_t checked_element_count(std::size_t row_count,
                                           std::size_t word_count) {
    const std::size_t element_count = native_common::checked_size_product(
        row_count, word_count, "packed matrix allocation");
    if (element_count > std::vector<std::uint64_t>().max_size()) {
      throw std::length_error("packed matrix exceeds vector capacity");
    }
    return element_count;
  }

  std::uint64_t *row(std::size_t r) { return data.data() + r * words; }
  const std::uint64_t *row(std::size_t r) const { return data.data() + r * words; }
};

static inline bool get_bit(const std::uint64_t *row, std::size_t col) {
  return ((row[col >> 6U] >> (col & 63U)) & 1ULL) != 0ULL;
}

static inline void set_bit(std::uint64_t *row, std::size_t col) {
  row[col >> 6U] |= (1ULL << (col & 63U));
}

using packed_words::xor_words;
using packed_words::xor_words_into;
using packed_words::swap_words;
using packed_words::zero_words;
using packed_words::equal_words;

static inline void copy_words(std::uint64_t *dst, const std::uint64_t *src, std::size_t words) {
  std::memcpy(dst, src, words * sizeof(std::uint64_t));
}

static inline Matrix read_matrix(
    const std::string &path,
    const native_common::DenseBinaryMatrixDimensions *known_dimensions =
        nullptr) {
  // Stern's hot representation is already bit-packed. Decode .bmat payload
  // words directly and stream text bits into the preallocated packed slab;
  // materializing an intermediate byte-dense matrix would double memory and
  // needlessly unpack/repack the native transport.
  return native_common::read_packed_dense_binary_matrix_file<Matrix>(
      path, true, known_dimensions);
}

// The indices, in increasing order, of the rows of A chosen as pivots by
// natural-order elimination: the first independent row set of A.
static inline std::vector<std::size_t> independent_row_ids(const Matrix &A) {
  Matrix B = A;
  std::vector<std::size_t> ids(B.rows);
  std::iota(ids.begin(), ids.end(), std::size_t{0});
  struct TrackedRows {
    std::uint64_t *data;
    std::size_t words;
    std::vector<std::size_t> *ids;
    std::uint64_t *row(std::size_t i) const { return data + i * words; }
    void swap(std::size_t i, std::size_t j) const {
      packed_words::swap_words(row(i), row(j), words);
      std::swap((*ids)[i], (*ids)[j]);
    }
  };
  const std::size_t r = gf2_rref::eliminate(TrackedRows{B.data.data(), B.words, &ids}, B.rows, B.words,
                                            B.cols, gf2_rref::NaturalOrder{B.cols});
  ids.resize(r);
  std::sort(ids.begin(), ids.end());
  return ids;
}

// The rows of A chosen as pivots by natural-order elimination, as the ORIGINAL
// rows in their input order: an independent row set spanning the same row
// space, kept sparse. Per-evaluation eliminations start from these rows; the
// reduced form of a column order is unique, so the start basis changes only
// the cost (a sparse code's RREF basis is dense); the result is the same.
static inline Matrix independent_rows(const Matrix &A) {
  const std::vector<std::size_t> ids = independent_row_ids(A);
  Matrix R(ids.size(), A.cols);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    copy_words(R.row(i), A.row(ids[i]), A.words);
  }
  return R;
}

// Scratch-reusing RREF: writes the elimination in place into `B`, avoiding the
// per-call Matrix allocation that a return-by-value form would pay on every
// call. Stern's `run_one_seed` evaluation loop declares one
// Matrix scratch per seed and passes it here each evaluation;
// std::vector::resize reuses capacity so the slab is grown at most once per
// seed. `expired()` is polled at coarse intervals; returns false when it ended
// the elimination early (`B` is then partially reduced).
template <class Expired>
static inline bool rref_with_columns_into(
    const Matrix &basis,
    const std::vector<int> &perm,
    std::vector<int> &pivot_cols_orig,
    Matrix &B,
    Expired &&expired) {
  B.rows = basis.rows;
  B.cols = basis.cols;
  B.words = basis.words;
  B.data.resize(Matrix::checked_element_count(basis.rows, basis.words));
  if (!basis.data.empty()) {
    std::memcpy(B.data.data(), basis.data.data(),
                basis.data.size() * sizeof(std::uint64_t));
  }
  pivot_cols_orig.clear();
  pivot_cols_orig.reserve(B.rows);
  bool stopped = false;
  gf2_rref::PolledStop stop([&]() {
    stopped = stopped || expired();
    return stopped;
  });
  gf2_rref::eliminate(
      gf2_rref::SlabRows{B.data.data(), B.words}, B.rows, B.words, B.cols,
      gf2_rref::PermutedOrder<std::vector<int>>{perm}, 0U,
      [&](long long column) { pivot_cols_orig.push_back(static_cast<int>(column)); }, stop);
  return !stopped;
}

static inline void write_rows(const std::string &path,
                              std::size_t cols,
                              const low_weight_native::PackedRows &rows) {
  const std::size_t words = native_common::packed_word_count(cols);
  if (!rows.empty() && rows.words != words) {
    throw std::invalid_argument("output row has the wrong packed width");
  }
  const bool binary = std::filesystem::path(path).extension() == ".bmat";
  std::ofstream out(path, binary ? std::ios::binary : std::ios::out);
  if (!out) {
    throw std::runtime_error("cannot open output file");
  }
  if (binary) {
    native_common::write_dense_bmat(
        [&out](const char *data, std::size_t size) {
          out.write(data, static_cast<std::streamsize>(size));
        },
        rows.size(), cols, words,
        [&rows](std::size_t row, std::size_t word) { return rows.row(row)[word]; });
  } else {
    out << rows.size() << " " << cols << "\n";
    for (std::size_t index = 0U; index < rows.size(); ++index) {
      for (std::size_t c = 0; c < cols; ++c) {
        if (c) {
          out << ' ';
        }
        out << (get_bit(rows.row(index), c) ? 1 : 0);
      }
      out << "\n";
    }
  }
  out.flush();
  if (!out) {
    throw std::runtime_error("cannot write output file: " + path);
  }
}

// Lift `[X|Z]` rows over `ncols = 2q` columns into tripled `[X|Z|X+Z]` rows over `3q` columns, word-by-word.
static inline Matrix tripled_lift_matrix(const Matrix &rows, std::size_t ncols) {
  if (ncols == 0U) {
    return Matrix();
  }
  if ((ncols & 1U) != 0U) {
    throw std::invalid_argument("tripled_lift_matrix requires an even column count");
  }
  const std::size_t q = ncols / 2U;
  Matrix lifted(rows.rows, 3U * q);
  if (rows.rows == 0U) {
    return lifted;
  }
  const std::size_t prefix_words = native_common::packed_word_count(ncols);
  const std::uint64_t prefix_tail_mask = ncols % 64U == 0U ? ~0ULL : ((1ULL << (ncols % 64U)) - 1ULL);
  const std::size_t q_words = native_common::packed_word_count(q);
  const std::uint64_t q_tail_mask = q % 64U == 0U ? ~0ULL : ((1ULL << (q % 64U)) - 1ULL);
  const std::size_t y_bit_base = 2U * q;
  for (std::size_t i = 0U; i < rows.rows; ++i) {
    const std::uint64_t *src = rows.row(i);
    const auto src_word = [src](std::size_t k) { return src[k]; };
    std::uint64_t *dst = lifted.row(i);
    std::memcpy(dst, src, prefix_words * sizeof(std::uint64_t));
    dst[prefix_words - 1U] &= prefix_tail_mask;
    for (std::size_t w = 0U; w < q_words; ++w) {
      const std::uint64_t x_word = packed_block_support::slice(src_word, rows.words, 64U * w);
      const std::uint64_t z_word = packed_block_support::slice(src_word, rows.words, q + 64U * w);
      std::uint64_t y_word = x_word ^ z_word;
      if (w + 1U == q_words) {
        y_word &= q_tail_mask;
      }
      const std::size_t bit = y_bit_base + 64U * w;
      const std::size_t shift = bit & 63U;
      dst[bit >> 6U] |= y_word << shift;
      if (shift != 0U && (bit >> 6U) + 1U < lifted.words) {
        dst[(bit >> 6U) + 1U] |= y_word >> (64U - shift);
      }
    }
  }
  return lifted;
}

// Project tripled `[X|Z|X+Z]` packed rows in-place down to their `[X|Z]` prefix of `ncols = 2q` columns.
static inline void project_tripled_rows_inplace(low_weight_native::PackedRows &rows, std::size_t ncols) {
  const std::size_t dst_words = native_common::packed_word_count(ncols);
  if (rows.empty() || dst_words == 0U || dst_words > rows.words) {
    rows.words = dst_words;
    rows.slab.clear();
    return;
  }
  const std::size_t count = rows.size();
  const std::uint64_t tail_mask = ncols % 64U == 0U ? ~0ULL : ((1ULL << (ncols % 64U)) - 1ULL);
  for (std::size_t i = 0U; i < count; ++i) {
    const std::uint64_t *src = rows.slab.data() + i * rows.words;
    std::uint64_t *dst = rows.slab.data() + i * dst_words;
    if (dst != src) {
      std::memmove(dst, src, dst_words * sizeof(std::uint64_t));
    }
    dst[dst_words - 1U] &= tail_mask;
  }
  rows.slab.resize(count * dst_words);
  rows.words = dst_words;
}

}  // namespace low_weight
