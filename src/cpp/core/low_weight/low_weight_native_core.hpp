// Internal transport helpers for the compiled Stern core.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <stdexcept>
#include <vector>

#include "../algebra/byte_row_packing.hpp"
#include "../algebra/packed_block_support.hpp"
#include "cc_walk.hpp"
#include "packed_matrix.hpp"
#include "packed_weight.hpp"
#include "low_weight_native_types.hpp"

namespace low_weight_native::detail {

inline low_weight::Matrix dense_matrix(DenseMatrixView view) {
  if (view.rows != 0U && view.cols != 0U && view.data == nullptr) {
    throw std::runtime_error("matrix data is null");
  }
  low_weight::Matrix matrix(view.rows, view.cols);
  for (std::size_t row = 0; row < view.rows; ++row) {
    const std::uint8_t *source =
        view.cols == 0U
            ? nullptr
            : reinterpret_cast<const std::uint8_t *>(
                  view.data + row * view.cols);
    std::uint64_t *packed =
        matrix.words == 0U ? nullptr : matrix.row(row);
    try {
      byte_pack::pack_byte_row(
          source, view.cols, view.cols, packed,
          byte_pack::BinaryBytePolicy::RequireZeroOrOne);
    } catch (const std::invalid_argument &) {
      throw std::invalid_argument(
          "matrix entries must be binary (0 or 1)");
    }
  }
  return matrix;
}

inline low_weight::Matrix packed_matrix(PackedMatrixView view) {
  if (view.words != native_common::packed_word_count(view.cols)) {
    throw std::invalid_argument("packed matrix word count does not match its column count");
  }
  if (view.rows != 0U && view.words != 0U && view.data == nullptr) {
    throw std::runtime_error("matrix data is null");
  }
  low_weight::Matrix matrix(view.rows, view.cols);
  if (!matrix.data.empty()) {
    std::memcpy(matrix.data.data(), view.data, matrix.data.size() * sizeof(std::uint64_t));
  }
  if ((view.cols & 63U) != 0U) {
    const std::uint64_t padding = ~((1ULL << (view.cols & 63U)) - 1ULL);
    for (std::size_t row = 0; row < view.rows; ++row) {
      if ((matrix.row(row)[view.words - 1U] & padding) != 0ULL) {
        throw std::invalid_argument("packed matrix has bits set past its last column");
      }
    }
  }
  return matrix;
}

// Native callers must establish the same tripled certificate as the Python
// adapter before Stern uses Hamming/2 as a block-support lower bound.
inline void validate_stern_layout(const low_weight::Matrix &matrix, int tb) {
  if (tb != 3) {
    return;
  }
  if (matrix.cols % 3U != 0U) {
    throw std::invalid_argument("matrix column count must be divisible by tb=3");
  }
  if (!low_weight::rows_are_tripled(matrix)) {
    throw std::invalid_argument("tb=3 layout requires the third block equal to X+Z over GF(2)");
  }
}

inline void emit_int_vector(std::ostream &out, const std::vector<int> &values) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0U) {
      out << ',';
    }
    out << values[i];
  }
}

}  // namespace low_weight_native::detail
