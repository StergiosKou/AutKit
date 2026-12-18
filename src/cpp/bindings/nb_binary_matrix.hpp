// Dense 0/1 int8 NumPy matrix to owned byte rows, shared by the nanobind adapters.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "../core/algebra/byte_row_packing.hpp"

namespace nb_binary_matrix {

using BinMatrixArray =
    nanobind::ndarray<nanobind::numpy, const std::int8_t, nanobind::ndim<2>, nanobind::c_contig>;

inline constexpr std::uint64_t kBinaryByteMask = 0x0101010101010101ULL;

inline void validate_binary_entries(const std::int8_t *data,
                                    std::size_t count,
                                    const char *error_message) {
  if (count != 0U &&
      byte_pack::has_nonbinary_byte(reinterpret_cast<const std::uint8_t *>(data), count)) {
    throw std::invalid_argument(error_message);
  }
}

inline void validate_binary_matrix(const BinMatrixArray &array,
                                   const char *error_message) {
  const std::size_t rows = array.shape(0);
  const std::size_t cols = array.shape(1);
  if (rows == 0U || cols == 0U) {
    return;
  }
  validate_binary_entries(array.data(), rows * cols, error_message);
}

// Copies `array` into rows of one byte per entry. Entries other than 0 or 1
// (negative values included) throw std::invalid_argument(`error_message`).
template <typename MatrixType>
MatrixType copy_binary_matrix(const BinMatrixArray &array, const char *error_message) {
  using RowType = typename MatrixType::value_type;
  const std::size_t rows = array.shape(0);
  const std::size_t cols = array.shape(1);
  MatrixType out(rows, RowType(cols, 0U));
  if (rows == 0U || cols == 0U) {
    return out;
  }
  const std::int8_t *source = array.data();
  validate_binary_entries(source, rows * cols, error_message);
  for (std::size_t row = 0; row < rows; ++row) {
    std::memcpy(out[row].data(), source + row * cols, cols * sizeof(std::int8_t));
  }
  return out;
}

}  // namespace nb_binary_matrix
