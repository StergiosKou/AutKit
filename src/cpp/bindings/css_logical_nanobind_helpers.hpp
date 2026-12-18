// Shared ndarray conversions for the CSS-logical nanobind adapters.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "../core/css_logical/css_logical_native_types.hpp"
#include "nb_aligned_array.hpp"
#include "nb_binary_matrix.hpp"

namespace css_logical_nanobind {

using nb_binary_matrix::BinMatrixArray;
using IntMatrixArray64 =
    nanobind::ndarray<nanobind::numpy, const std::int64_t, nanobind::ndim<2>, nanobind::c_contig>;

inline css_logical_native::BinaryMatrix to_bin_matrix(const BinMatrixArray &array) {
  return nb_binary_matrix::copy_binary_matrix<css_logical_native::BinaryMatrix>(
      array, "binary CSS-logical matrix entries must be 0 or 1");
}

template <typename MatrixType>
MatrixType to_int_matrix(const IntMatrixArray64 &array) {
  using RowType = typename MatrixType::value_type;
  using ValueType = typename RowType::value_type;
  static_assert(std::is_integral_v<ValueType>);
  static_assert(std::is_signed_v<ValueType>);
  const std::size_t rows = array.shape(0);
  const std::size_t cols = array.shape(1);
  const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned(array.data(), rows * cols);
  const std::int64_t *raw = aligned.data();
  MatrixType out(rows, RowType(cols, ValueType{}));
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const std::int64_t value = raw[i * cols + j];
      if constexpr (sizeof(ValueType) < sizeof(std::int64_t)) {
        if (value < static_cast<std::int64_t>(
                        std::numeric_limits<ValueType>::min()) ||
            value > static_cast<std::int64_t>(
                        std::numeric_limits<ValueType>::max())) {
          throw std::overflow_error(
              "integer matrix value exceeds the native element range");
        }
      }
      out[i][j] = static_cast<ValueType>(value);
    }
  }
  return out;
}

template <typename MatrixType>
nanobind::list matrix_to_list(const MatrixType &matrix) {
  nanobind::list out;
  for (const auto &row : matrix) {
    nanobind::list py_row;
    for (const auto value : row) {
      py_row.append(nanobind::int_(static_cast<long long>(value)));
    }
    out.append(std::move(py_row));
  }
  return out;
}

}  // namespace css_logical_nanobind
