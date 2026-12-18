// Shared dependency-free JSON string escaping for native CLI emitters.
//
// The native CLIs write compact JSON directly, without a C++ JSON dependency.
// Escaping is centralized so all emitted diagnostics and result payloads
// follow the same rules.
#pragma once

#include <cstddef>
#include <ostream>
#include <sstream>
#include <string>

namespace native_common {

// Emit one integer row as a compact JSON array. `+row[i]` promotes narrow
// integer element types (for example std::uint8_t) so they print as numbers.
template <typename RowT>
static inline void print_json_int_row(std::ostream &os, const RowT &row) {
  os << "[";
  for (std::size_t i = 0; i < row.size(); ++i) {
    if (i != 0U) {
      os << ",";
    }
    os << +row[i];
  }
  os << "]";
}

template <typename MatrixT>
static inline void print_json_int_matrix(
    std::ostream &os, const MatrixT &matrix) {
  os << "[";
  for (std::size_t row = 0; row < matrix.size(); ++row) {
    if (row != 0U) {
      os << ",";
    }
    print_json_int_row(os, matrix[row]);
  }
  os << "]";
}

static inline std::string json_escape(const std::string &s) {
  std::ostringstream out;
  for (char ch : s) {
    switch (ch) {
      case '\\':
        out << "\\\\";
        break;
      case '"':
        out << "\\\"";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20U) {
          out << '?';
        } else {
          out << ch;
        }
        break;
    }
  }
  return out.str();
}

}  // namespace native_common
