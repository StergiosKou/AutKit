// Boundary checks for the shared native binary-matrix transport.

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/io/binary_io.hpp"

namespace {

void append_u64_le_bytes(std::string &out, std::uint64_t v) {
  unsigned char buf[8];
  native_common::store_u64_le(buf, v);
  out.append(reinterpret_cast<const char *>(buf), sizeof(buf));
}

using Row = std::vector<std::uint8_t>;
using Matrix = std::vector<Row>;

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Function>
void require_throws(Function &&function, const char *message) {
  try {
    function();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(message);
}

std::string header(
    std::uint64_t rows, std::uint64_t columns, std::uint64_t words) {
  std::string blob(native_common::kDenseBinaryMatrixMagic, 8U);
  append_u64_le_bytes(blob, rows);
  append_u64_le_bytes(blob, columns);
  append_u64_le_bytes(blob, words);
  return blob;
}

void check_valid_round_trip() {
  std::string blob = header(1ULL, 65ULL, 2ULL);
  append_u64_le_bytes(blob, 1ULL);
  append_u64_le_bytes(blob, 1ULL);
  const Matrix matrix =
      native_common::read_dense_bmat_blob<Matrix, Row>(
          reinterpret_cast<const std::uint8_t *>(blob.data()),
          blob.size(),
          "test");
  require(matrix.size() == 1U && matrix[0].size() == 65U,
          "valid blob shape was not preserved");
  require(matrix[0][0] == 1U && matrix[0][64] == 1U,
          "valid blob bits were not decoded");
}

void check_malformed_dimensions() {
  const std::string wrapped_word_count = header(
      1ULL, std::numeric_limits<std::uint64_t>::max(), 0ULL);
  require_throws(
      [&] {
        (void)native_common::read_dense_bmat_blob<Matrix, Row>(
            reinterpret_cast<const std::uint8_t *>(
                wrapped_word_count.data()),
            wrapped_word_count.size(),
            "test");
      },
      "overflowed packed word count was accepted");

  const std::string wrapped_payload = header(
      std::numeric_limits<std::uint64_t>::max(), 64ULL, 1ULL);
  require_throws(
      [&] {
        (void)native_common::read_dense_bmat_blob<Matrix, Row>(
            reinterpret_cast<const std::uint8_t *>(wrapped_payload.data()),
            wrapped_payload.size(),
            "test");
      },
      "overflowed payload length was accepted");

  require_throws(
      [] {
        (void)native_common::read_dense_bmat_blob<Matrix, Row>(
            nullptr, 32U, "test");
      },
      "null blob data was accepted");
}

void check_zero_width_rows() {
  // Separately stored rows cost memory the empty payload does not bound.
  const std::string zero_width = header(1ULL << 22U, 0ULL, 0ULL);
  require_throws(
      [&] {
        (void)native_common::read_dense_bmat_blob<Matrix, Row>(
            reinterpret_cast<const std::uint8_t *>(zero_width.data()), zero_width.size(), "test");
      },
      "zero-width rows were allocated for nested-vector rows");
  // A few zero-width rows (the empty checks of a zero-qubit code) are read as such.
  const std::string few = header(1ULL, 0ULL, 0ULL);
  const Matrix one_row = native_common::read_dense_bmat_blob<Matrix, Row>(
      reinterpret_cast<const std::uint8_t *>(few.data()), few.size(), "test");
  require(one_row.size() == 1U && one_row.front().empty(), "a 1 x 0 blob was not read as one empty row");
  const std::string empty = header(0ULL, 0ULL, 0ULL);
  require(native_common::read_dense_bmat_blob<Matrix, Row>(
              reinterpret_cast<const std::uint8_t *>(empty.data()), empty.size(), "test")
              .empty(),
          "an empty blob was not read as an empty matrix");
}

void check_shared_size_guards() {
  require(native_common::packed_word_count(0U) == 0U &&
              native_common::packed_word_count(64U) == 1U &&
              native_common::packed_word_count(65U) == 2U,
          "packed word count is incorrect");
  require_throws(
      [] {
        (void)native_common::checked_size_product(
            std::numeric_limits<std::size_t>::max(),
            2U,
            "test product");
      },
      "overflowed size product was accepted");
}

}  // namespace

int main() {
  try {
    check_valid_round_trip();
    check_malformed_dimensions();
    check_zero_width_rows();
    check_shared_size_guards();
    std::cout << "all native binary I/O checks PASSED\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "native binary I/O check FAILED: "
              << error.what() << '\n';
    return 1;
  }
}
