// Thin nanobind adapter for the separately compiled automorphisms core.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "../core/desauto/automorphism_core.hpp"
#include "../core/desauto/desauto_limits.hpp"
#include "../core/algebra/deadline_clock.hpp"
#include "../core/algebra/checked_math.hpp"
#include "../core/algebra/gf2_matmul.hpp"
#include "../core/algebra/packed_rref.hpp"
#include "nb_aligned_array.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using BinMatrixArray = nb::ndarray<nb::numpy, const std::int8_t, nb::ndim<2>, nb::c_contig>;
using U8MatrixArray = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>, nb::c_contig>;
using MutableU8MatrixArray = nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<2>, nb::c_contig>;
using U64MatrixArray = nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<2>, nb::c_contig>;
using PivotArray = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<1>, nb::c_contig>;
using MutableU8VectorArray = nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<1>, nb::c_contig>;
using MutableU64MatrixArray = nb::ndarray<nb::numpy, std::uint64_t, nb::ndim<2>, nb::c_contig>;

static std::size_t checked_cells(std::size_t rows, std::size_t cols) {
  return checked_math::checked_mul_size(rows, cols, "GF(2) matrix dimensions overflow addressable storage");
}

static std::size_t checked_bytes(std::size_t cells, std::size_t elem_size) {
  return checked_math::checked_mul_size(cells, elem_size, "GF(2) matrix dimensions overflow addressable storage");
}

static std::vector<std::int64_t> copy_validated_pivots(const PivotArray &pivots,
                                                       std::size_t upper_bound,
                                                       const char *error_message) {
  std::vector<std::int64_t> out(pivots.shape(0));
  if (!out.empty()) {
    std::memcpy(out.data(), pivots.data(), out.size() * sizeof(std::int64_t));
  }
  for (const std::int64_t pivot : out) {
    if (pivot < 0 || static_cast<std::uint64_t>(pivot) >= upper_bound) {
      throw std::invalid_argument(error_message);
    }
  }
  return out;
}

static void require_clear_tail_bits(const std::uint64_t *data,
                                    std::size_t rows,
                                    std::size_t words,
                                    std::size_t bit_limit,
                                    const char *error_message) {
  if ((bit_limit & 63U) == 0U || words == 0U) {
    return;
  }
  const std::uint64_t padding = ~0ULL << (bit_limit & 63U);
  for (std::size_t i = 0; i < rows; ++i) {
    if ((data[i * words + words - 1U] & padding) != 0ULL) {
      throw std::invalid_argument(error_message);
    }
  }
}

static bool byte_ranges_overlap(const std::uint8_t *first,
                                std::size_t first_size,
                                const std::uint8_t *second,
                                std::size_t second_size) {
  if (first_size == 0U || second_size == 0U) {
    return false;
  }
  const auto first_begin = reinterpret_cast<std::uintptr_t>(first);
  const auto second_begin = reinterpret_cast<std::uintptr_t>(second);
  if (first_size > std::numeric_limits<std::uintptr_t>::max() - first_begin ||
      second_size > std::numeric_limits<std::uintptr_t>::max() - second_begin) {
    throw std::length_error("GF(2) matrix byte range overflows an address");
  }
  const auto first_end = first_begin + first_size;
  const auto second_end = second_begin + second_size;
  return first_begin < second_end && second_begin < first_end;
}

static void require_gf2_shapes(const U8MatrixArray &left,
                               const U8MatrixArray &right) {
  if (left.shape(1) != right.shape(0)) {
    throw std::invalid_argument("GF(2) matrix inner dimensions differ");
  }
  checked_cells(left.shape(0), left.shape(1));
  checked_cells(right.shape(0), right.shape(1));
  checked_cells(left.shape(0), right.shape(1));
}

static void gf2_matmul_u8_into_impl(const U8MatrixArray &left,
                                    const U8MatrixArray &right,
                                    const MutableU8MatrixArray &out,
                                    std::size_t max_table_bytes) {
  require_gf2_shapes(left, right);
  if (out.shape(0) != left.shape(0) || out.shape(1) != right.shape(1)) {
    throw std::invalid_argument("GF(2) output shape does not match the product");
  }
  const std::size_t left_cells = checked_cells(left.shape(0), left.shape(1));
  const std::size_t right_cells = checked_cells(right.shape(0), right.shape(1));
  const std::size_t out_cells = checked_cells(out.shape(0), out.shape(1));
  if (byte_ranges_overlap(out.data(), out_cells, left.data(), left_cells) ||
      byte_ranges_overlap(out.data(), out_cells, right.data(), right_cells)) {
    throw std::invalid_argument("GF(2) output must not overlap either input");
  }
  if (out_cells == 0U) {
    return;
  }
  nb::gil_scoped_release release;
  gf2_matmul::matmul_xor_rows(left.data(), right.data(), out.data(),
                              left.shape(0), left.shape(1), right.shape(1),
                              max_table_bytes);
}

static bool gf2_matmul_u8_is_zero_impl(const U8MatrixArray &left,
                                       const U8MatrixArray &right,
                                       std::size_t max_table_bytes) {
  require_gf2_shapes(left, right);
  if (left.shape(0) == 0U || right.shape(1) == 0U || left.shape(1) == 0U) {
    return true;
  }
  nb::gil_scoped_release release;
  return gf2_matmul::matmul_is_zero_xor_rows(
      left.data(), right.data(), left.shape(0), left.shape(1), right.shape(1),
      max_table_bytes);
}

static void gf2_pack_rows_u8_into_impl(const U8MatrixArray &matrix,
                                       const MutableU64MatrixArray &packed) {
  const std::size_t rows = matrix.shape(0);
  const std::size_t cols = matrix.shape(1);
  const std::size_t words = byte_pack::packed_word_count(cols);
  if (packed.shape(0) != rows || packed.shape(1) != words) {
    throw std::invalid_argument("packed output shape does not match byte matrix");
  }
  const std::size_t byte_cells = checked_cells(rows, cols);
  const std::size_t packed_bytes = checked_bytes(checked_cells(rows, words), sizeof(std::uint64_t));
  if (byte_ranges_overlap(reinterpret_cast<const std::uint8_t *>(packed.data()), packed_bytes,
                          matrix.data(), byte_cells)) {
    throw std::invalid_argument("packed output must not overlap input bytes");
  }
  if (rows == 0U || words == 0U) {
    return;
  }
  std::uint64_t *packed_ptr = nb_aligned_array::require_aligned_mutable(packed.data(), "packed");
  nb::gil_scoped_release release;
  gf2_matmul::detail::pack_rows_into(matrix.data(), rows, cols, packed_ptr, words);
}

static void gf2_matmul_u8_packed_right_into_impl(const U8MatrixArray &left,
                                                 const U64MatrixArray &packed_right,
                                                 const MutableU8MatrixArray &out,
                                                 std::size_t cols,
                                                 std::size_t max_table_bytes) {
  const std::size_t rows = left.shape(0);
  const std::size_t inner = left.shape(1);
  const std::size_t words = byte_pack::packed_word_count(cols);
  if (packed_right.shape(0) != inner || packed_right.shape(1) != words) {
    throw std::invalid_argument("packed right matrix shape does not match inner x words");
  }
  if (out.shape(0) != rows || out.shape(1) != cols) {
    throw std::invalid_argument("GF(2) output shape does not match the product");
  }
  const std::size_t left_cells = checked_cells(rows, inner);
  const std::size_t right_bytes = checked_bytes(checked_cells(inner, words), sizeof(std::uint64_t));
  const std::size_t out_cells = checked_cells(rows, cols);
  if (byte_ranges_overlap(out.data(), out_cells, left.data(), left_cells) ||
      byte_ranges_overlap(out.data(), out_cells, reinterpret_cast<const std::uint8_t *>(packed_right.data()),
                          right_bytes)) {
    throw std::invalid_argument("GF(2) output must not overlap either input");
  }
  if (out_cells == 0U) {
    return;
  }
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_right(packed_right.data(), inner * words);
  require_clear_tail_bits(aligned_right.data(), inner, words, cols, "a packed right row has a bit set past cols");
  nb::gil_scoped_release release;
  gf2_matmul::matmul_xor_packed_right(left.data(), aligned_right.data(), out.data(), rows, inner, cols, words,
                                      max_table_bytes);
}

static bool gf2_matmul_u8_packed_right_is_zero_impl(const U8MatrixArray &left,
                                                    const U64MatrixArray &packed_right,
                                                    std::size_t cols,
                                                    std::size_t max_table_bytes) {
  const std::size_t rows = left.shape(0);
  const std::size_t inner = left.shape(1);
  const std::size_t words = byte_pack::packed_word_count(cols);
  if (packed_right.shape(0) != inner || packed_right.shape(1) != words) {
    throw std::invalid_argument("packed right matrix shape does not match inner x words");
  }
  checked_cells(rows, inner);
  checked_cells(inner, words);
  if (rows == 0U || inner == 0U || words == 0U) {
    return true;
  }
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_right(packed_right.data(), inner * words);
  require_clear_tail_bits(aligned_right.data(), inner, words, cols, "a packed right row has a bit set past cols");
  nb::gil_scoped_release release;
  return gf2_matmul::matmul_is_zero_xor_packed_right(left.data(), aligned_right.data(), rows, inner, words,
                                                     max_table_bytes);
}

static void gf2_rowspace_membership_u64_impl(const U64MatrixArray &rows,
                                             const U64MatrixArray &basis,
                                             const PivotArray &pivots,
                                             const MutableU8VectorArray &member) {
  const std::size_t words = rows.shape(1);
  if (basis.shape(1) != words) {
    throw std::invalid_argument("rows and basis must have the same packed width");
  }
  if (pivots.shape(0) != basis.shape(0)) {
    throw std::invalid_argument("pivots must hold one column per basis row");
  }
  if (member.shape(0) != rows.shape(0)) {
    throw std::invalid_argument("member must hold one entry per row");
  }
  const auto *member_bytes = member.data();
  const std::size_t member_size = member.shape(0);
  const std::size_t bit_width = checked_cells(words, 64U);
  if (byte_ranges_overlap(member_bytes, member_size, reinterpret_cast<const std::uint8_t *>(rows.data()),
                          checked_bytes(checked_cells(rows.shape(0), words), sizeof(std::uint64_t))) ||
      byte_ranges_overlap(member_bytes, member_size, reinterpret_cast<const std::uint8_t *>(basis.data()),
                          checked_bytes(checked_cells(basis.shape(0), words), sizeof(std::uint64_t))) ||
      byte_ranges_overlap(member_bytes, member_size, reinterpret_cast<const std::uint8_t *>(pivots.data()),
                          checked_bytes(pivots.shape(0), sizeof(std::int64_t)))) {
    throw std::invalid_argument("member must not overlap rows, basis or pivots");
  }
  // The kernel indexes by pivot: it reads the copy checked here, not the caller's buffer.
  const std::vector<std::int64_t> pivot_columns =
      copy_validated_pivots(pivots, bit_width, "pivot column is outside the packed width");
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_rows(rows.data(), rows.shape(0) * words);
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_basis(basis.data(), basis.shape(0) * words);
  nb::gil_scoped_release release;
  gf2_rref::rowspace_membership(aligned_rows.data(), rows.shape(0), aligned_basis.data(), pivot_columns.data(),
                                basis.shape(0), words, member.data());
}

// Reduces the packed rows of `work` in place by the fully reduced `basis`
// (gf2_rref::reduce_by_basis). Rows may carry trailing words past the pivot
// columns, such as coefficient words beside a basis transform.
static void gf2_reduce_by_basis_u64_impl(const MutableU64MatrixArray &work, const U64MatrixArray &basis,
                                         const PivotArray &pivots) {
  const std::size_t words = work.shape(1);
  if (basis.shape(1) != words) {
    throw std::invalid_argument("work and basis must have the same packed width");
  }
  if (pivots.shape(0) != basis.shape(0)) {
    throw std::invalid_argument("pivots must hold one column per basis row");
  }
  const std::size_t bit_width = checked_cells(words, 64U);
  const std::size_t work_bytes = checked_bytes(checked_cells(work.shape(0), words), sizeof(std::uint64_t));
  if (byte_ranges_overlap(reinterpret_cast<const std::uint8_t *>(work.data()), work_bytes,
                          reinterpret_cast<const std::uint8_t *>(basis.data()),
                          checked_bytes(checked_cells(basis.shape(0), words), sizeof(std::uint64_t))) ||
      byte_ranges_overlap(reinterpret_cast<const std::uint8_t *>(work.data()), work_bytes,
                          reinterpret_cast<const std::uint8_t *>(pivots.data()),
                          checked_bytes(pivots.shape(0), sizeof(std::int64_t)))) {
    throw std::invalid_argument("work must not overlap basis or pivots");
  }
  const std::vector<std::int64_t> pivot_columns =
      copy_validated_pivots(pivots, bit_width, "pivot column is outside the packed width");
  std::uint64_t *work_ptr = nb_aligned_array::require_aligned_mutable(work.data(), "work");
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_basis(basis.data(), basis.shape(0) * words);
  nb::gil_scoped_release release;
  gf2_rref::reduce_by_basis(work_ptr, work.shape(0), aligned_basis.data(), pivot_columns.data(), basis.shape(0), words);
}

using MutableI32VectorArray = nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>;

// Direct-sum component labels of the positions of packed rows
// (gf2_rref::component_labels): `labels` receives cols / tb entries.
static void gf2_component_labels_u64_impl(const U64MatrixArray &rows, std::size_t cols, std::size_t tb,
                                          const MutableI32VectorArray &labels) {
  const std::size_t words = rows.shape(1);
  if (tb == 0U || cols % tb != 0U || cols / 64U + (cols % 64U != 0U) != words) {
    throw std::invalid_argument("cols must fill the packed width and be a multiple of tb");
  }
  if (cols / tb > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("too many positions for int32 labels");
  }
  if (labels.shape(0) != cols / tb) {
    throw std::invalid_argument("labels must hold one entry per position");
  }
  if (byte_ranges_overlap(reinterpret_cast<const std::uint8_t *>(labels.data()),
                          checked_bytes(labels.shape(0), sizeof(std::int32_t)),
                          reinterpret_cast<const std::uint8_t *>(rows.data()),
                          checked_bytes(checked_cells(rows.shape(0), words), sizeof(std::uint64_t)))) {
    throw std::invalid_argument("labels must not overlap rows");
  }
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_rows(rows.data(), rows.shape(0) * words);
  std::int32_t *labels_ptr = nb_aligned_array::require_aligned_mutable(labels.data(), "labels");
  require_clear_tail_bits(aligned_rows.data(), rows.shape(0), words, cols, "a packed row has a bit set past cols");
  nb::gil_scoped_release release;
  gf2_rref::component_labels(aligned_rows.data(), rows.shape(0), words, cols, tb, labels_ptr);
}

using PermutationArray = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<2>, nb::c_contig>;

static void gf2_permutations_preserve_rowspace_u64_impl(const U64MatrixArray &rows, const U64MatrixArray &basis,
                                                        const PivotArray &pivots, const PermutationArray &perms,
                                                        const MutableU8VectorArray &member) {
  const std::size_t words = rows.shape(1);
  const std::size_t degree = perms.shape(1);
  if (basis.shape(1) != words) {
    throw std::invalid_argument("rows and basis must have the same packed width");
  }
  if (pivots.shape(0) != basis.shape(0)) {
    throw std::invalid_argument("pivots must hold one column per basis row");
  }
  if (member.shape(0) != perms.shape(0)) {
    throw std::invalid_argument("member must hold one entry per permutation");
  }
  if (degree / 64U + (degree % 64U != 0U) != words) {
    throw std::invalid_argument("the permutation degree must match the packed width");
  }
  const std::size_t entries = checked_cells(perms.shape(0), degree);
  const auto *member_bytes = member.data();
  const std::size_t member_size = member.shape(0);
  if (byte_ranges_overlap(member_bytes, member_size, reinterpret_cast<const std::uint8_t *>(rows.data()),
                          checked_bytes(checked_cells(rows.shape(0), words), sizeof(std::uint64_t))) ||
      byte_ranges_overlap(member_bytes, member_size, reinterpret_cast<const std::uint8_t *>(basis.data()),
                          checked_bytes(checked_cells(basis.shape(0), words), sizeof(std::uint64_t))) ||
      byte_ranges_overlap(member_bytes, member_size, reinterpret_cast<const std::uint8_t *>(pivots.data()),
                          checked_bytes(pivots.shape(0), sizeof(std::int64_t))) ||
      byte_ranges_overlap(member_bytes, member_size, reinterpret_cast<const std::uint8_t *>(perms.data()),
                          checked_bytes(entries, sizeof(std::int64_t)))) {
    throw std::invalid_argument("member must not overlap rows, basis, pivots or perms");
  }
  const std::vector<std::int64_t> pivot_columns =
      copy_validated_pivots(pivots, degree, "pivot column is outside the permutation degree");
  const std::size_t row_count = rows.shape(0);
  const std::size_t basis_count = basis.shape(0);
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_rows(rows.data(), row_count * words);
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_basis(basis.data(), basis_count * words);
  // The kernel maps every set bit through the permutation: bits past the degree must be clear.
  require_clear_tail_bits(
      aligned_rows.data(), row_count, words, degree, "a packed row has a bit set past the permutation degree");
  require_clear_tail_bits(
      aligned_basis.data(), basis_count, words, degree, "a packed basis row has a bit set past the permutation degree");
  std::vector<std::int64_t> validated_images(entries);
  if (!validated_images.empty()) {
    std::memcpy(validated_images.data(), perms.data(), entries * sizeof(std::int64_t));
  }
  if (std::any_of(validated_images.begin(), validated_images.end(),
                  [degree](std::int64_t image) { return image < 0 || static_cast<std::uint64_t>(image) >= degree; })) {
    throw std::invalid_argument("permutation image is outside the degree");
  }
  const std::size_t perm_count = perms.shape(0);
  std::uint8_t *member_ptr = member.data();
  nb::gil_scoped_release release;
  gf2_rref::permutations_preserve_rowspace(aligned_rows.data(), row_count, aligned_basis.data(), pivot_columns.data(),
                                           basis_count, words, validated_images.data(), perm_count, degree, member_ptr);
}

// Extends the fully reduced basis in the first `reduced` rows by the rows
// after it, in place; the first `rank` rows become the reduced basis.
static std::size_t gf2_extend_basis_u64_impl(const MutableU64MatrixArray &work, std::size_t reduced) {
  const std::size_t rows = work.shape(0);
  const std::size_t words = work.shape(1);
  checked_cells(rows, words);
  if (reduced > rows) {
    throw std::invalid_argument("reduced must not exceed the row count");
  }
  std::uint64_t *work_ptr = nb_aligned_array::require_aligned_mutable(work.data(), "work");
  nb::gil_scoped_release release;
  return gf2_rref::extend_basis(work_ptr, rows, reduced, words);
}

// Row-reduces the packed rows of `work` in place with gf2_rref::eliminate,
// searching pivots from `start_row` down. `transform` (or None) receives the
// same row operations. `columns` (or None) is an explicit column order;
// otherwise columns 0..column_count-1 are taken in order. At coarse
// intervals (gf2_rref::PolledStop) the call stops once `timeout_sec` (0 =
// none) has passed, and calls `check` (or None) with the GIL held; an
// exception it raises ends the call. Returns (next pivot row, pivot columns, timed out).
static nb::tuple gf2_rref_u64_impl(const MutableU64MatrixArray &work, const nb::object &transform_obj,
                                   const nb::object &columns_obj, std::size_t column_count,
                                   std::size_t start_row, double timeout_sec, const nb::object &check) {
  const std::size_t rows = work.shape(0);
  const std::size_t words = work.shape(1);
  checked_cells(rows, words);
  const std::size_t width = checked_cells(words, 64U);
  std::optional<MutableU64MatrixArray> transform;
  if (!transform_obj.is_none()) {
    try {
      transform.emplace(nb::cast<MutableU64MatrixArray>(transform_obj, false));
    } catch (const nb::cast_error &) {
      throw nb::type_error("transform must be a writable C-contiguous two-dimensional uint64 ndarray");
    }
    if (transform->shape(0) != rows) {
      throw std::invalid_argument("work and transform must have the same row count");
    }
    if (byte_ranges_overlap(reinterpret_cast<const std::uint8_t *>(work.data()),
                            checked_bytes(checked_cells(rows, words), sizeof(std::uint64_t)),
                            reinterpret_cast<const std::uint8_t *>(transform->data()),
                            checked_bytes(checked_cells(rows, transform->shape(1)), sizeof(std::uint64_t)))) {
      throw std::invalid_argument("transform must not overlap work");
    }
  }
  std::uint64_t *work_ptr = nb_aligned_array::require_aligned_mutable(work.data(), "work");
  std::uint64_t *transform_ptr =
      transform.has_value() ? nb_aligned_array::require_aligned_mutable(transform->data(), "transform") : nullptr;
  const bool natural = columns_obj.is_none();
  std::vector<std::int64_t> order;
  if (!natural) {
    PivotArray columns;
    try {
      columns = nb::cast<PivotArray>(columns_obj, false);
    } catch (const nb::cast_error &) {
      throw nb::type_error("columns must be a C-contiguous one-dimensional int64 ndarray");
    }
    order.resize(columns.shape(0));
    if (!order.empty()) {
      std::memcpy(order.data(), columns.data(), order.size() * sizeof(std::int64_t));
    }
    for (const std::int64_t column : order) {
      if (column < 0 || static_cast<std::uint64_t>(column) >= width) {
        throw std::invalid_argument("column index is outside the packed width");
      }
    }
  }
  const std::size_t ncols = natural ? std::min(column_count, width) : width;
  const std::size_t transform_words = transform.has_value() ? transform->shape(1) : 0U;
  if (words > std::numeric_limits<std::size_t>::max() - transform_words) {
    throw std::overflow_error("packed RREF stride overflow");
  }
  const std::size_t stride = words + transform_words;
  const std::size_t group_words = checked_cells(rows, stride);
  const bool timed = std::isfinite(timeout_sec) && timeout_sec > 0.0;
  const auto deadline = checked_math::clock_deadline_or_max(timeout_sec);
  const bool checked = !check.is_none();
  bool timed_out = false;
  auto expired = [&]() -> bool {
    if (timed && autkit_clock::Clock::now() >= deadline) {
      timed_out = true;
      return true;
    }
    if (checked) {
      nb::gil_scoped_acquire acquire;
      check();
    }
    return false;
  };
  gf2_rref::PolledStop<decltype(expired)> stop(expired);
  std::vector<long long> pivots;
  auto on_pivot = [&](long long column) { pivots.push_back(column); };
  auto run = [&](std::uint64_t *data) {
    const gf2_rref::SlabRows slab{data, stride};
    if (natural) {
      return gf2_rref::eliminate(slab, rows, stride, ncols, gf2_rref::NaturalOrder{ncols}, start_row, on_pivot,
                                 stop);
    }
    return gf2_rref::eliminate(slab, rows, stride, ncols, gf2_rref::PermutedOrder<std::vector<std::int64_t>>{order},
                               start_row, on_pivot, stop);
  };
  std::size_t next_row = 0U;
  {
    nb::gil_scoped_release release;
    if (!transform.has_value()) {
      next_row = run(work_ptr);
    } else {
      // One slab holds each row followed by its transform row, so every row
      // operation reaches both.
      std::vector<std::uint64_t> joined(group_words);
      for (std::size_t i = 0; i < rows; ++i) {
        std::copy_n(work_ptr + i * words, words, joined.data() + i * stride);
        std::copy_n(transform_ptr + i * transform_words, transform_words, joined.data() + i * stride + words);
      }
      next_row = run(joined.data());
      for (std::size_t i = 0; i < rows; ++i) {
        std::copy_n(joined.data() + i * stride, words, work_ptr + i * words);
        std::copy_n(joined.data() + i * stride + words, transform_words, transform_ptr + i * transform_words);
      }
    }
  }
  nb::list pivot_list;
  for (const long long column : pivots) {
    pivot_list.append(column);
  }
  return nb::make_tuple(next_row, pivot_list, timed_out);
}

static std::vector<std::string> list_to_strings(const nb::list &items) {
  std::vector<std::string> out;
  out.reserve(items.size());
  for (nb::handle item : items) {
    out.push_back(nb::cast<std::string>(nb::borrow<nb::object>(item)));
  }
  return out;
}

static automorphism_core::MatrixView matrix_view(const BinMatrixArray &array) {
  return {
      reinterpret_cast<const std::uint8_t *>(array.data()),
      static_cast<std::size_t>(array.shape(0)),
      static_cast<std::size_t>(array.shape(1)),
  };
}

static automorphism_core::ByteView byte_view(const nb::bytes &blob) {
  return {
      static_cast<const std::uint8_t *>(blob.data()),
      static_cast<std::size_t>(blob.size()),
  };
}

static automorphism_core::RunOptions options_from(const nb::list &argv,
                                               bool capture_vectors = false,
                                               const std::string &store_path = {}) {
  automorphism_core::RunOptions options;
  options.argv = list_to_strings(argv);
  options.capture_vectors = capture_vectors;
  options.codeword_store_path = store_path;
  // Resolve low-weight environment controls before the adapter releases the
  // GIL; the native parser consumes these immutable values.
  automorphism_core::prepare_run_options_from_environment(options);
  return options;
}

// Consumes `response.payload_json`; the vectors blob is left for the caller.
static nb::dict payload_from_response(automorphism_core::RunResponse &&response,
                                      bool native_store = false) {
  nb::dict payload;
  {
    std::string native_json;
    native_json.swap(response.payload_json);
    nb::object parsed =
        nb::module_::import_("json").attr("loads")(native_json);
    payload = nb::cast<nb::dict>(parsed);
    // The temporary Python Unicode argument is gone when loads returns. Swap
    // the native source into a temporary whose destructor runs at this
    // statement, making its release deterministic too.
    std::string().swap(native_json);
  }
  payload["binding_transport"] = "nanobind";
  payload["binding_rc"] = response.return_code;

  if (native_store) {
    payload["low_weight_result_transport"] = "native-store";
  }
  return payload;
}

static automorphism_core::RunResponse run_dense_core(const BinMatrixArray &matrix,
                                                  const nb::list &argv,
                                                  bool capture_vectors,
                                                  const std::string &store_path) {
  const auto options = options_from(argv, capture_vectors, store_path);
  automorphism_core::RunResponse response;
  {
    nb::gil_scoped_release release;
    response = automorphism_core::run_dense(matrix_view(matrix), options);
  }
  return response;
}

static automorphism_core::RunResponse run_binary_core(const nb::bytes &matrix,
                                                   const nb::object &vectors_obj,
                                                   const nb::list &argv,
                                                   bool capture_vectors,
                                                   const std::string &store_path) {
  std::optional<nb::bytes> vectors;
  if (!vectors_obj.is_none()) {
    try {
      vectors.emplace(nb::cast<nb::bytes>(vectors_obj, false));
    } catch (const nb::cast_error &) {
      throw nb::type_error("vectors_blob must be exact bytes");
    }
  }
  const auto options = options_from(argv, capture_vectors, store_path);
  automorphism_core::RunResponse response;
  {
    nb::gil_scoped_release release;
    response = automorphism_core::run_binary(
        byte_view(matrix),
        vectors.has_value()
            ? std::optional<automorphism_core::ByteView>(byte_view(*vectors))
            : std::nullopt,
        options);
  }
  return response;
}

static nb::dict run_native_binary_impl(const nb::bytes &matrix,
                                         const nb::object &vectors,
                                         const nb::list &argv) {
  nb::dict payload = payload_from_response(
      run_binary_core(matrix, vectors, argv, false, {}));
  payload["binding_io"] = "direct_bmat";
  return payload;
}

static nb::tuple low_weight_tuple(automorphism_core::RunResponse response,
                                  const char *binding_io) {
  std::string blob;
  blob.swap(response.vectors_binary_blob);
  nb::dict payload = payload_from_response(std::move(response));
  payload["binding_io"] = binding_io;
  // Both native and Python JSON sources have deterministic lexical lifetimes
  // ending above, before the captured matrix is copied into Python bytes.
  const nb::bytes vectors(blob.data(), blob.size());
  std::string().swap(blob);
  return nb::make_tuple(payload, vectors);
}

static nb::tuple run_native_low_weight_impl(const BinMatrixArray &matrix,
                                              const nb::list &argv) {
  return low_weight_tuple(
      run_dense_core(matrix, argv, true, {}), "direct_matrix");
}

static nb::tuple run_native_low_weight_binary_impl(const nb::bytes &matrix,
                                                     const nb::list &argv,
                                                     const nb::object &vectors) {
  return low_weight_tuple(
      run_binary_core(matrix, vectors, argv, true, {}), "direct_bmat");
}

static nb::dict run_native_low_weight_store_binary_impl(const nb::bytes &matrix,
                                                          const std::string &output_path,
                                                          const nb::list &argv) {
  nb::dict payload = payload_from_response(
      run_binary_core(matrix, nb::none(), argv, false, output_path), true);
  payload["binding_io"] = "direct_bmat";
  return payload;
}

NB_MODULE(_automorphism_native, m) {
  m.doc() = "In-process nanobind bindings for the separately compiled automorphisms core.";
  m.attr("IN_PROCESS_DESAUTO_MAX_DEGREE") = desauto_limits::kInProcessMaxDegree;
  m.attr("IN_PROCESS_DESAUTO_MAX_INVARIANT_ROWS") = desauto_limits::kInProcessMaxInvariantRows;
  m.attr("LEON_COMPILED_BASE_SIZE") = desauto_limits::kLeonCompiledBaseSize;
  m.def("_gf2_matmul_u8_into", &gf2_matmul_u8_into_impl, "left"_a,
        "right"_a, "out"_a.noconvert(),
        "max_table_bytes"_a = gf2_matmul::detail::M4riTable4::kMaxTableBytes,
        "Fill a writable C-contiguous two-dimensional uint8 output; out is "
        "never converted.");
  m.def("_gf2_matmul_u8_is_zero", &gf2_matmul_u8_is_zero_impl, "left"_a,
        "right"_a,
        "max_table_bytes"_a = gf2_matmul::detail::M4riTable4::kMaxTableBytes);
  m.def("_gf2_pack_rows_u8_into", &gf2_pack_rows_u8_into_impl, "matrix"_a.noconvert(),
        "packed"_a.noconvert());
  m.def("_gf2_matmul_u8_packed_right_into", &gf2_matmul_u8_packed_right_into_impl,
        "left"_a.noconvert(), "packed_right"_a.noconvert(), "out"_a.noconvert(), "cols"_a,
        "max_table_bytes"_a = gf2_matmul::detail::M4riTable4::kMaxTableBytes);
  m.def("_gf2_matmul_u8_packed_right_is_zero", &gf2_matmul_u8_packed_right_is_zero_impl,
        "left"_a.noconvert(), "packed_right"_a.noconvert(), "cols"_a,
        "max_table_bytes"_a = gf2_matmul::detail::M4riTable4::kMaxTableBytes);
  m.def("_gf2_rowspace_membership_u64", &gf2_rowspace_membership_u64_impl, "rows"_a.noconvert(),
        "basis"_a.noconvert(), "pivots"_a.noconvert(), "member"_a.noconvert(),
        "Mark packed rows that lie in the row space of a fully reduced packed basis.");
  m.def("_gf2_component_labels_u64", &gf2_component_labels_u64_impl, "rows"_a.noconvert(), "cols"_a, "tb"_a,
        "labels"_a.noconvert());
  m.def("_gf2_reduce_by_basis_u64", &gf2_reduce_by_basis_u64_impl, "work"_a.noconvert(), "basis"_a.noconvert(),
        "pivots"_a.noconvert());
  m.def("_gf2_permutations_preserve_rowspace_u64", &gf2_permutations_preserve_rowspace_u64_impl,
        "rows"_a.noconvert(), "basis"_a.noconvert(), "pivots"_a.noconvert(), "perms"_a.noconvert(),
        "member"_a.noconvert(),
        "Mark the column permutations that map every packed row into the row space of a reduced packed basis.");
  m.def("_gf2_extend_basis_u64", &gf2_extend_basis_u64_impl, "work"_a.noconvert(), "reduced"_a,
        "Extend the reduced basis in the leading rows by the rest, in place; return the rank.");
  m.def("_gf2_rref_u64", &gf2_rref_u64_impl, "work"_a.noconvert(), "transform"_a = nb::none(),
        "columns"_a = nb::none(), "column_count"_a = 0, "start_row"_a = 0, "timeout_sec"_a = 0.0,
        "check"_a = nb::none(),
        "Row-reduce packed rows in place; return (next pivot row, pivots, timed out).");
  m.def("run_native_automorphisms_binary", &run_native_binary_impl,
        "matrix_blob"_a.noconvert(),
        "vectors_blob"_a = nb::none(), "argv"_a = nb::list());
  m.def("run_native_low_weight", &run_native_low_weight_impl,
        "matrix"_a.noconvert(),
        "argv"_a = nb::list());
  m.def("run_native_low_weight_binary", &run_native_low_weight_binary_impl,
        "matrix_blob"_a.noconvert(), "argv"_a = nb::list(),
        "vectors_blob"_a = nb::none());
  m.def("run_native_low_weight_store_binary",
        &run_native_low_weight_store_binary_impl,
        "matrix_blob"_a.noconvert(), "output_path"_a,
        "argv"_a = nb::list());
}
