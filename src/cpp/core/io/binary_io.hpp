// Matrix I/O with checked dimensions and little-endian uint64_t binary fields.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../algebra/simd/scalar_packing.hpp"
#include "text.hpp"

namespace native_common {

// Zero-width rows a nested-vector reader accepts: each costs a row header
// (about 24 bytes) that no payload bounds, so this caps them at 96 KiB.
static constexpr std::size_t kMaxZeroWidthNestedRows = 4096U;

// Allocate one zeroed slab for contiguous owners; nested vectors use a fill row.
// Nested vectors pay for every row even at zero width, and neither a .bmat
// payload nor a text header bounds that row count (a 32-byte file named 4M
// rows), so they refuse more than kMaxZeroWidthNestedRows rows of zero
// columns; a few (the empty checks of a zero-qubit code) are valid input.
template <typename MatrixT, typename RowT>
static inline void assign_zero_matrix(MatrixT &matrix,
                                      std::size_t rows,
                                      std::size_t cols) {
  if constexpr (
      std::is_constructible_v<MatrixT, std::size_t, std::size_t>) {
    matrix = MatrixT(rows, cols);
  } else {
    if (cols == 0U && rows > kMaxZeroWidthNestedRows) {
      throw std::runtime_error("matrix names more zero-width rows than it can bound");
    }
    matrix.assign(
        rows, RowT(cols, static_cast<typename RowT::value_type>(0)));
  }
}

static constexpr char kDenseBinaryMatrixMagic[8] = {'C', 'B', 'M', '1', 'B', 'M', 'A', 'T'};

using byte_pack::packed_word_count;

static inline std::size_t checked_size_product(
    std::size_t left, std::size_t right, const std::string &label) {
  if (right != 0U &&
      left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::runtime_error(label + " exceeds the native size range");
  }
  return left * right;
}

struct DenseBinaryMatrixDimensions {
  std::size_t rows = 0U;
  std::size_t cols = 0U;
  std::size_t words = 0U;
  bool binary_format = false;
  bool text_header_present = false;
  std::size_t text_max_logical_line_bytes = 0U;
  std::size_t text_peak_line_storage_bytes = 0U;
  std::size_t text_peak_scan_storage_bytes = 0U;
};

// Text is a debug transport. Keep its transient allocation
// bounded even for a hostile file containing one unterminated line; very wide
// production matrices use the packed .bmat transport.
static constexpr std::size_t kMatrixTextMaxLogicalLineBytes =
    8U * 1024U * 1024U;
// std::string growth may briefly retain its previous allocation. Admission
// planners use this conservative bound.
static constexpr std::uint64_t kMatrixTextStreamScratchBytes = 64ULL * 1024ULL;

static inline std::size_t matrix_text_line_limit_for_budget(
    std::uint64_t budget_bytes) {
  if (budget_bytes == 0U) {
    return kMatrixTextMaxLogicalLineBytes;
  }
  if (budget_bytes <= kMatrixTextStreamScratchBytes + 4ULL) {
    return 1U;
  }
  // Bound scan-time string growth before dimensions are trusted. Four bytes
  // of budget per accepted source byte conservatively covers the old+new
  // allocation during geometric growth plus the stream allowance above.
  const std::uint64_t available =
      (budget_bytes - kMatrixTextStreamScratchBytes) / 4ULL;
  return static_cast<std::size_t>(std::max<std::uint64_t>(
      1ULL,
      std::min<std::uint64_t>(
          available,
          static_cast<std::uint64_t>(kMatrixTextMaxLogicalLineBytes))));
}

static inline std::uint64_t matrix_text_second_pass_scratch_bytes(
    const DenseBinaryMatrixDimensions &dimensions) {
  const std::uint64_t line_storage = std::max<std::uint64_t>(
      static_cast<std::uint64_t>(dimensions.text_max_logical_line_bytes),
      static_cast<std::uint64_t>(dimensions.text_peak_line_storage_bytes));
  if (line_storage >
      std::numeric_limits<std::uint64_t>::max() -
          kMatrixTextStreamScratchBytes) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return line_storage + kMatrixTextStreamScratchBytes;
}

static inline std::uint64_t matrix_text_scan_scratch_bytes(
    const DenseBinaryMatrixDimensions &dimensions) {
  const std::uint64_t scan_storage = static_cast<std::uint64_t>(
      dimensions.text_peak_scan_storage_bytes);
  if (scan_storage >
      std::numeric_limits<std::uint64_t>::max() -
          kMatrixTextStreamScratchBytes) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return scan_storage + kMatrixTextStreamScratchBytes;
}

static inline std::uint64_t load_u64_le(const void *ptr) {
  const auto *bytes = static_cast<const unsigned char *>(ptr);
  std::uint64_t out = 0ULL;
  for (int i = 0; i < 8; ++i) {
    out |= static_cast<std::uint64_t>(bytes[i]) << (8U * static_cast<unsigned int>(i));
  }
  return out;
}

static inline bool read_u64_le(std::istream &in, std::uint64_t &out) {
  unsigned char buf[8];
  if (!in.read(reinterpret_cast<char *>(buf), sizeof(buf))) {
    return false;
  }
  out = load_u64_le(buf);
  return true;
}

static inline void store_u64_le(unsigned char *buf, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    buf[i] = static_cast<unsigned char>((v >> (8U * static_cast<unsigned int>(i))) & 0xffU);
  }
}

template <typename SinkT, typename RowWordFn>
static inline void write_dense_bmat(SinkT &&sink,
                                    std::size_t rows,
                                    std::size_t cols,
                                    std::size_t words,
                                    RowWordFn row_word) {
  if (words != packed_word_count(cols)) {
    throw std::invalid_argument("invalid binary matrix word count");
  }
  sink(kDenseBinaryMatrixMagic, 8U);
  unsigned char buf[8];
  for (const std::uint64_t value : {static_cast<std::uint64_t>(rows),
                                    static_cast<std::uint64_t>(cols),
                                    static_cast<std::uint64_t>(words)}) {
    store_u64_le(buf, value);
    sink(reinterpret_cast<const char *>(buf), sizeof(buf));
  }
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t word = 0; word < words; ++word) {
      std::uint64_t value = row_word(row, word);
      if (word + 1U == words && (cols & 63U) != 0U) {
        value &= (1ULL << (cols & 63U)) - 1ULL;
      }
      store_u64_le(buf, value);
      sink(reinterpret_cast<const char *>(buf), sizeof(buf));
    }
  }
}

// Outcome of checking the dimension fields of a .bmat header; each caller
// words its own error.
enum class BmatHeaderCheck {
  kOk,
  kExceedsPlatform,
  kWordCount,
  kSizeOverflow,
  kPayloadOverflow,
};

struct BmatDimensions {
  std::size_t rows = 0U;
  std::size_t cols = 0U;
  std::size_t words = 0U;
  std::size_t required_bytes = 0U;  // header plus payload
};

// Checks, in order, that each field fits size_t, that the word count matches
// the column count, that rows x cols and rows x words are representable (and
// cols is at most `max_cols`), and that the byte size is representable.
static inline BmatHeaderCheck check_bmat_dimensions(std::uint64_t rows64,
                                                    std::uint64_t cols64,
                                                    std::uint64_t words64,
                                                    std::size_t max_cols,
                                                    BmatDimensions &out) {
  if (rows64 > static_cast<std::uint64_t>(
                   std::numeric_limits<std::size_t>::max()) ||
      cols64 > static_cast<std::uint64_t>(
                   std::numeric_limits<std::size_t>::max()) ||
      words64 > static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max())) {
    return BmatHeaderCheck::kExceedsPlatform;
  }
  const std::size_t rows = static_cast<std::size_t>(rows64);
  const std::size_t cols = static_cast<std::size_t>(cols64);
  const std::size_t words = static_cast<std::size_t>(words64);
  if (words != packed_word_count(cols)) {
    return BmatHeaderCheck::kWordCount;
  }
  if (cols > max_cols ||
      (cols != 0U && rows > std::numeric_limits<std::size_t>::max() / cols) ||
      (words != 0U && rows > std::numeric_limits<std::size_t>::max() / words)) {
    return BmatHeaderCheck::kSizeOverflow;
  }
  const std::size_t payload_words = rows * words;
  if (payload_words >
      (std::numeric_limits<std::size_t>::max() - 32U) / 8U) {
    return BmatHeaderCheck::kPayloadOverflow;
  }
  out = {rows, cols, words, 32U + payload_words * 8U};
  return BmatHeaderCheck::kOk;
}

static inline bool try_read_dense_bmat_stream_dimensions(
    std::istream &in,
    const std::string &path,
    DenseBinaryMatrixDimensions &dimensions) {
  char magic[8];
  if (!in.read(magic, 8)) {
    return false;
  }
  if (std::memcmp(magic, kDenseBinaryMatrixMagic, 8) != 0) {
    return false;
  }
  std::uint64_t rows64 = 0ULL;
  std::uint64_t cols64 = 0ULL;
  std::uint64_t words64 = 0ULL;
  if (!read_u64_le(in, rows64) || !read_u64_le(in, cols64) || !read_u64_le(in, words64)) {
    throw std::runtime_error("truncated binary matrix header: " + path);
  }
  BmatDimensions header;
  switch (check_bmat_dimensions(rows64, cols64, words64,
                                std::numeric_limits<std::size_t>::max(), header)) {
    case BmatHeaderCheck::kExceedsPlatform:
      throw std::length_error("binary matrix dimensions exceed platform size limits: " + path);
    case BmatHeaderCheck::kWordCount:
      throw std::runtime_error("invalid binary matrix word count: " + path);
    case BmatHeaderCheck::kSizeOverflow:
      throw std::length_error("binary matrix size overflow: " + path);
    case BmatHeaderCheck::kPayloadOverflow:
      throw std::length_error("binary matrix payload size overflow: " + path);
    case BmatHeaderCheck::kOk:
      break;
  }
  in.seekg(0, std::ios::end);
  const std::streampos end = in.tellg();
  if (end == std::streampos(-1) ||
      static_cast<std::uintmax_t>(end) !=
          static_cast<std::uintmax_t>(header.required_bytes)) {
    throw std::runtime_error("invalid binary matrix payload length: " + path);
  }
  dimensions = {header.rows, header.cols, header.words, true, false, 0U, 0U, 0U};
  return true;
}

static inline bool try_read_dense_bmat_file_dimensions(
    const std::string &path,
    DenseBinaryMatrixDimensions &dimensions) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open matrix file: " + path);
  }
  return try_read_dense_bmat_stream_dimensions(in, path, dimensions);
}

template <typename MatrixT, typename RowT>
static inline void load_dense_bmat_stream(
    std::istream &in,
    const std::string &path,
    const DenseBinaryMatrixDimensions &dimensions,
    MatrixT &M) {
  const std::size_t rows = dimensions.rows;
  const std::size_t cols = dimensions.cols;
  const std::size_t words = dimensions.words;
  if (cols > RowT().max_size()) {
    throw std::length_error("binary matrix size overflow: " + path);
  }
  assign_zero_matrix<MatrixT, RowT>(M, rows, cols);
  in.clear();
  in.seekg(32, std::ios::beg);
  if (!in) {
    throw std::runtime_error("cannot seek to binary matrix payload: " + path);
  }
  for (std::size_t i = 0; i < rows; ++i) {
    // Some native tools use std::vector rows while the main automorphisms engine
    // uses a lightweight mutable row view into one contiguous byte slab.
    decltype(auto) row = M[i];
    for (std::size_t w = 0; w < words; ++w) {
      std::uint64_t word = 0ULL;
      if (!read_u64_le(in, word)) {
        throw std::runtime_error("truncated binary matrix payload: " + path);
      }
      const std::size_t start = w * 64U;
      const std::size_t stop = std::min(cols, start + 64U);
      for (std::size_t bit = start; bit < stop; ++bit) {
        row[bit] = static_cast<typename RowT::value_type>(
            (word >> (bit - start)) & 1ULL);
      }
    }
  }
}

// Validates an in-memory `.bmat` payload and returns its dimensions.
static inline BmatDimensions checked_bmat_blob_dimensions(
    const std::uint8_t *src, std::size_t nbytes, std::size_t max_cols,
    const std::string &label) {
  if (src == nullptr && nbytes != 0U) {
    throw std::runtime_error(label + " native blob has a null data pointer");
  }
  if (nbytes < 32U) {
    throw std::runtime_error(label + " native blob is too small for a .bmat header");
  }
  if (std::memcmp(src, kDenseBinaryMatrixMagic, 8) != 0) {
    throw std::runtime_error(label + " native blob has invalid .bmat magic");
  }
  const std::uint64_t rows64 = load_u64_le(src + 8);
  const std::uint64_t cols64 = load_u64_le(src + 16);
  const std::uint64_t words64 = load_u64_le(src + 24);
  BmatDimensions header;
  switch (check_bmat_dimensions(rows64, cols64, words64, max_cols, header)) {
    case BmatHeaderCheck::kExceedsPlatform:
      throw std::length_error(label + " native blob dimensions exceed platform size limits");
    case BmatHeaderCheck::kWordCount:
      throw std::runtime_error(label + " native blob has invalid .bmat word count");
    case BmatHeaderCheck::kSizeOverflow:
      throw std::length_error(label + " native blob matrix size overflow");
    case BmatHeaderCheck::kPayloadOverflow:
      throw std::length_error(label + " native blob payload size overflow");
    case BmatHeaderCheck::kOk:
      break;
  }
  if (nbytes != header.required_bytes) {
    throw std::runtime_error(label + " native blob has invalid .bmat payload length");
  }
  return header;
}

template <typename MatrixT, typename RowT>
static inline MatrixT read_dense_bmat_blob(
    const std::uint8_t *src, std::size_t nbytes, const std::string &label) {
  const BmatDimensions header =
      checked_bmat_blob_dimensions(src, nbytes, RowT().max_size(), label);
  const std::size_t rows = header.rows;
  const std::size_t cols = header.cols;
  const std::size_t words = header.words;

  MatrixT M;
  assign_zero_matrix<MatrixT, RowT>(M, rows, cols);
  const std::uint8_t *payload = src + 32U;
  for (std::size_t i = 0; i < rows; ++i) {
    decltype(auto) row = M[i];
    for (std::size_t w = 0; w < words; ++w) {
      const std::uint64_t word = load_u64_le(payload + 8U * (i * words + w));
      const std::size_t start = w * 64U;
      const std::size_t stop = std::min(cols, start + 64U);
      for (std::size_t bit = start; bit < stop; ++bit) {
        row[bit] = static_cast<typename RowT::value_type>((word >> (bit - start)) & 1ULL);
      }
    }
  }
  return M;
}

// Decodes an in-memory `.bmat` payload straight into packed rows, without a
// byte-dense intermediate. Padding bits past the last column are cleared,
// matching the dense decoder, which never reads them.
template <typename PackedMatrixT>
static inline PackedMatrixT read_packed_bmat_blob(
    const std::uint8_t *src, std::size_t nbytes, const std::string &label) {
  const BmatDimensions header = checked_bmat_blob_dimensions(
      src, nbytes, std::numeric_limits<std::size_t>::max(), label);
  PackedMatrixT matrix(header.rows, header.cols);
  const std::uint8_t *payload = src + 32U;
  const std::uint64_t tail_mask =
      (header.cols & 63U) != 0U ? (1ULL << (header.cols & 63U)) - 1ULL : ~0ULL;
  for (std::size_t row = 0U; row < header.rows; ++row) {
    std::uint64_t *out = matrix.row(row);
    for (std::size_t word = 0U; word < header.words; ++word) {
      out[word] = load_u64_le(payload + 8U * (row * header.words + word));
    }
    if (header.words != 0U) {
      out[header.words - 1U] &= tail_mask;
    }
  }
  return matrix;
}

static inline bool read_bounded_matrix_text_line(
    std::istream &in,
    std::string &line,
    const std::string &path,
    const char *matrix_kind,
    std::size_t *maximum_line_bytes = nullptr,
    std::size_t *maximum_line_storage_bytes = nullptr,
    std::size_t logical_line_limit = kMatrixTextMaxLogicalLineBytes) {
  if (logical_line_limit == 0U ||
      logical_line_limit > kMatrixTextMaxLogicalLineBytes) {
    logical_line_limit = kMatrixTextMaxLogicalLineBytes;
  }
  line.clear();
  bool extracted = false;
  char ch = '\0';
  while (in.get(ch)) {
    extracted = true;
    if (ch == '\n') {
      break;
    }
    if (line.size() >= logical_line_limit) {
      throw std::length_error(
          std::string(matrix_kind) + " logical line exceeds " +
          std::to_string(logical_line_limit) +
          " bytes; use the binary matrix transport: " + path);
    }
    const std::size_t old_capacity = line.capacity();
    line.push_back(ch);
    if (maximum_line_storage_bytes != nullptr) {
      const std::size_t new_capacity = line.capacity();
      const std::size_t growth_peak =
          new_capacity > old_capacity &&
                  old_capacity <= std::numeric_limits<std::size_t>::max() -
                                      new_capacity
              ? old_capacity + new_capacity
              : new_capacity;
      *maximum_line_storage_bytes = std::max(
          *maximum_line_storage_bytes, growth_peak);
    }
  }
  if (in.bad()) {
    throw std::runtime_error(
        std::string("failed while reading ") + matrix_kind + " file: " + path);
  }
  if (maximum_line_bytes != nullptr) {
    *maximum_line_bytes = std::max(*maximum_line_bytes, line.size());
  }
  return extracted;
}

static inline bool next_dense_text_matrix_line(
    std::istream &in,
    std::string &line,
    const std::string &path,
    const char *matrix_kind = "matrix text",
    std::size_t *maximum_line_bytes = nullptr,
    std::size_t *maximum_line_storage_bytes = nullptr,
    std::size_t logical_line_limit = kMatrixTextMaxLogicalLineBytes) {
  while (read_bounded_matrix_text_line(
      in, line, path, matrix_kind, maximum_line_bytes,
      maximum_line_storage_bytes, logical_line_limit)) {
    trim_ascii_in_place(line);
    if (!line.empty() && line[0] != '#') {
      return true;
    }
  }
  line.clear();
  return false;
}

static inline bool is_ascii_matrix_separator(char ch) {
  return ch == ',' || std::isspace(static_cast<unsigned char>(ch));
}

template <typename VisitToken>
static inline std::size_t for_each_ascii_matrix_token(
    const std::string &line,
    VisitToken &&visit_token) {
  std::size_t count = 0U;
  std::size_t cursor = 0U;
  while (cursor < line.size()) {
    while (cursor < line.size() && is_ascii_matrix_separator(line[cursor])) {
      ++cursor;
    }
    if (cursor == line.size()) {
      break;
    }
    const std::size_t begin = cursor;
    while (cursor < line.size() && !is_ascii_matrix_separator(line[cursor])) {
      ++cursor;
    }
    visit_token(begin, cursor);
    if (count == std::numeric_limits<std::size_t>::max()) {
      throw std::length_error("matrix token count overflow");
    }
    ++count;
  }
  return count;
}

struct TwoUnsignedTextTokens {
  bool valid = false;
  std::uint64_t first = 0ULL;
  std::uint64_t second = 0ULL;
  bool first_is_single_bit = false;
  bool second_is_single_bit = false;
};

static inline TwoUnsignedTextTokens parse_two_unsigned_text_tokens(
    const std::string &line) {
  std::array<std::pair<std::size_t, std::size_t>, 2U> ranges{};
  std::size_t stored = 0U;
  const std::size_t count = for_each_ascii_matrix_token(
      line,
      [&](std::size_t begin, std::size_t end) {
        if (stored < ranges.size()) {
          ranges[stored] = {begin, end};
          ++stored;
        }
      });
  TwoUnsignedTextTokens parsed;
  if (count != 2U || stored != 2U ||
      !try_parse_ascii_u64(line.data() + ranges[0].first,
                           line.data() + ranges[0].second, parsed.first) ||
      !try_parse_ascii_u64(line.data() + ranges[1].first,
                           line.data() + ranges[1].second, parsed.second)) {
    return parsed;
  }
  parsed.valid = true;
  parsed.first_is_single_bit =
      ranges[0].second - ranges[0].first == 1U &&
      (line[ranges[0].first] == '0' || line[ranges[0].first] == '1');
  parsed.second_is_single_bit =
      ranges[1].second - ranges[1].first == 1U &&
      (line[ranges[1].first] == '0' || line[ranges[1].first] == '1');
  return parsed;
}

template <typename ConsumeValue>
static inline std::size_t consume_dense_binary_text_row(
    const std::string &line,
    const std::string &path,
    ConsumeValue &&consume_value) {
  const bool has_separator = std::any_of(
      line.begin(), line.end(), is_ascii_matrix_separator);
  const bool unspaced_bits =
      !has_separator && line.size() > 1U &&
      std::all_of(
          line.begin(), line.end(),
          [](char ch) { return ch == '0' || ch == '1'; });
  if (unspaced_bits) {
    for (const char ch : line) {
      consume_value(static_cast<std::uint8_t>(ch - '0'));
    }
    return line.size();
  }
  const std::size_t count = for_each_ascii_matrix_token(
      line,
      [&](std::size_t begin, std::size_t end) {
        if (end - begin != 1U ||
            (line[begin] != '0' && line[begin] != '1')) {
          throw std::runtime_error(
              "invalid binary matrix token in file: " + path);
        }
        consume_value(static_cast<std::uint8_t>(line[begin] - '0'));
      });
  if (count == 0U) {
    throw std::runtime_error("empty matrix row in file: " + path);
  }
  return count;
}

// First pass for text input: retain one logical line and O(columns) tokenizer
// scratch, independent of file size. This is the allocation-admission pass
// used by Stern before the dense/packed matrix is materialized.
static inline DenseBinaryMatrixDimensions scan_dense_text_matrix_file(
    const std::string &path,
    bool require_nonempty,
    std::size_t maximum_logical_line_bytes =
        kMatrixTextMaxLogicalLineBytes) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open matrix file: " + path);
  }
  std::string first_line;
  std::size_t maximum_line_bytes = 0U;
  std::size_t first_line_storage_bytes = 0U;
  if (!next_dense_text_matrix_line(
          in, first_line, path, "binary matrix text", &maximum_line_bytes,
          &first_line_storage_bytes, maximum_logical_line_bytes)) {
    if (require_nonempty) {
      throw std::runtime_error("matrix file is empty: " + path);
    }
    return {};
  }

  bool header_candidate = false;
  bool unambiguous_header = false;
  std::size_t candidate_rows = 0U;
  std::size_t candidate_cols = 0U;
  const TwoUnsignedTextTokens hdr =
      parse_two_unsigned_text_tokens(first_line);
  if (hdr.valid) {
    const std::uint64_t parsed_rows = hdr.first;
    const std::uint64_t parsed_cols = hdr.second;
    if (parsed_rows <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) &&
        parsed_cols <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      header_candidate = true;
      candidate_rows = static_cast<std::size_t>(parsed_rows);
      candidate_cols = static_cast<std::size_t>(parsed_cols);
      unambiguous_header =
          !hdr.first_is_single_bit || !hdr.second_is_single_bit;
    }
  }

  std::size_t following_rows = 0U;
  std::size_t following_cols = 0U;
  bool following_widths_consistent = true;
  bool candidate_dimensions_match = header_candidate;
  std::string line;
  std::size_t following_line_storage_bytes = 0U;
  while (next_dense_text_matrix_line(
      in, line, path, "binary matrix text", &maximum_line_bytes,
      &following_line_storage_bytes, maximum_logical_line_bytes)) {
    const std::size_t width = consume_dense_binary_text_row(
        line, path, [](std::uint8_t) {});
    if (following_rows == 0U) {
      following_cols = width;
    } else if (width != following_cols) {
      following_widths_consistent = false;
    }
    if (header_candidate && width != candidate_cols) {
      candidate_dimensions_match = false;
    }
    if (following_rows == std::numeric_limits<std::size_t>::max()) {
      throw std::length_error("matrix row count overflow: " + path);
    }
    ++following_rows;
  }
  const bool implicit_zero_width_rows =
      header_candidate && candidate_cols == 0U && following_rows == 0U;
  if (header_candidate && following_rows != candidate_rows &&
      !implicit_zero_width_rows) {
    candidate_dimensions_match = false;
  }
  const std::size_t maximum_line_storage_bytes =
      std::max(first_line_storage_bytes, following_line_storage_bytes);
  const std::size_t first_retained_capacity = first_line.capacity();
  const std::size_t peak_scan_storage_bytes =
      following_line_storage_bytes >
              std::numeric_limits<std::size_t>::max() -
                  first_retained_capacity
          ? std::numeric_limits<std::size_t>::max()
          : std::max(
                first_line_storage_bytes,
                first_retained_capacity + following_line_storage_bytes);

  const bool ambiguous_data_shape_valid =
      following_widths_consistent &&
      (following_rows == 0U || following_cols == 2U);
  const bool header_present =
      header_candidate &&
      (unambiguous_header ||
       (candidate_dimensions_match && !ambiguous_data_shape_valid));
  if (header_present) {
    if (following_rows != candidate_rows && !implicit_zero_width_rows) {
      throw std::runtime_error(
          "row count does not match matrix header: " + path);
    }
    if (candidate_rows != 0U &&
        (!following_widths_consistent || following_cols != candidate_cols)) {
      throw std::runtime_error(
          "column count does not match matrix header: " + path);
    }
    return {
        candidate_rows,
        candidate_cols,
        packed_word_count(candidate_cols),
        false,
        true,
        maximum_line_bytes,
        maximum_line_storage_bytes,
        peak_scan_storage_bytes};
  }

  const std::size_t first_cols = consume_dense_binary_text_row(
      first_line, path, [](std::uint8_t) {});
  if (!following_widths_consistent ||
      (following_rows != 0U && first_cols != following_cols)) {
      throw std::runtime_error("inconsistent row lengths in matrix file: " + path);
  }
  if (following_rows == std::numeric_limits<std::size_t>::max()) {
    throw std::length_error("matrix row count overflow: " + path);
  }
  return {
      following_rows + 1U,
      first_cols,
      packed_word_count(first_cols),
      false,
      false,
      maximum_line_bytes,
      maximum_line_storage_bytes,
      peak_scan_storage_bytes};
}

template <typename ConsumeValue>
static inline void load_dense_text_matrix_values(
    const std::string &path,
    const DenseBinaryMatrixDimensions &dimensions,
    ConsumeValue &&consume_value) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open matrix file: " + path);
  }
  std::size_t logical_line = 0U;
  std::size_t loaded_rows = 0U;
  std::string line;
  const std::size_t logical_line_limit =
      dimensions.text_max_logical_line_bytes == 0U
          ? kMatrixTextMaxLogicalLineBytes
          : dimensions.text_max_logical_line_bytes;
  while (next_dense_text_matrix_line(
      in, line, path, "binary matrix text", nullptr, nullptr,
      logical_line_limit)) {
    if (dimensions.text_header_present && logical_line++ == 0U) {
      const TwoUnsignedTextTokens header =
          parse_two_unsigned_text_tokens(line);
      if (!header.valid ||
          header.first != static_cast<std::uint64_t>(dimensions.rows) ||
          header.second != static_cast<std::uint64_t>(dimensions.cols)) {
        throw std::runtime_error(
            "matrix changed after dimension scan: " + path);
      }
      continue;
    }
    if (loaded_rows >= dimensions.rows) {
      throw std::runtime_error(
          "matrix changed after dimension scan: " + path);
    }
    std::size_t column = 0U;
    const std::size_t width = consume_dense_binary_text_row(
        line, path,
        [&](std::uint8_t value) {
          if (column >= dimensions.cols) {
            throw std::runtime_error(
                "matrix changed after dimension scan or has inconsistent row lengths: " +
                path);
          }
          consume_value(loaded_rows, column, value);
          ++column;
        });
    if (width != dimensions.cols || column != dimensions.cols) {
      throw std::runtime_error(
          "matrix changed after dimension scan or has inconsistent row lengths: " +
          path);
    }
    ++loaded_rows;
  }
  const bool implicit_zero_width_rows =
      dimensions.text_header_present && dimensions.cols == 0U &&
      loaded_rows == 0U;
  if (loaded_rows != dimensions.rows && !implicit_zero_width_rows) {
    throw std::runtime_error(
        "matrix changed after dimension scan: " + path);
  }
}

template <typename RowT, typename ConsumeRow>
static inline void load_dense_text_matrix_file(
    const std::string &path,
    const DenseBinaryMatrixDimensions &dimensions,
    ConsumeRow &&consume_row) {
  if (dimensions.cols == 0U) {
    load_dense_text_matrix_values(path, dimensions, [](std::size_t, std::size_t, std::uint8_t) {});
    for (std::size_t r = 0U; r < dimensions.rows; ++r) {
      consume_row(RowT{});
    }
    return;
  }
  RowT row;
  row.reserve(dimensions.cols);
  std::size_t current_row = 0U;
  load_dense_text_matrix_values(
      path, dimensions,
      [&](std::size_t row_index, std::size_t, std::uint8_t value) {
        if (row_index != current_row) {
          consume_row(std::move(row));
          row.clear();
          row.reserve(dimensions.cols);
          current_row = row_index;
        }
        row.push_back(static_cast<typename RowT::value_type>(value));
      });
  if (dimensions.rows != 0U) {
    consume_row(std::move(row));
  }
}

static inline DenseBinaryMatrixDimensions
read_dense_binary_matrix_file_dimensions(
    const std::string &path,
    bool require_nonempty = false,
    std::size_t maximum_text_logical_line_bytes =
        kMatrixTextMaxLogicalLineBytes) {
  DenseBinaryMatrixDimensions dimensions;
  if (try_read_dense_bmat_file_dimensions(path, dimensions)) {
    return dimensions;
  }
  return scan_dense_text_matrix_file(
      path, require_nonempty, maximum_text_logical_line_bytes);
}

template <typename MatrixT, typename RowT>
static inline MatrixT read_dense_binary_matrix_file(const std::string &path,
                                                    bool require_nonempty = false,
                                                    const DenseBinaryMatrixDimensions *known_dimensions = nullptr) {
  if (known_dimensions != nullptr && known_dimensions->binary_format) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw std::runtime_error("cannot open matrix file: " + path);
    }
    DenseBinaryMatrixDimensions observed;
    if (!try_read_dense_bmat_stream_dimensions(in, path, observed) ||
        observed.rows != known_dimensions->rows ||
        observed.cols != known_dimensions->cols ||
        observed.words != known_dimensions->words) {
      throw std::runtime_error(
          "binary matrix changed after dimension scan: " + path);
    }
    MatrixT M;
    // The header was checked using this same open stream before allocation;
    // replacement of the pathname cannot redirect the payload decode.
    load_dense_bmat_stream<MatrixT, RowT>(
        in, path, *known_dimensions, M);
    return M;
  }
  if (known_dimensions == nullptr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw std::runtime_error("cannot open matrix file: " + path);
    }
    DenseBinaryMatrixDimensions observed;
    if (try_read_dense_bmat_stream_dimensions(in, path, observed)) {
      MatrixT matrix;
      load_dense_bmat_stream<MatrixT, RowT>(
          in, path, observed, matrix);
      return matrix;
    }
  }
  const DenseBinaryMatrixDimensions dimensions =
      known_dimensions == nullptr
          ? scan_dense_text_matrix_file(path, require_nonempty)
          : *known_dimensions;
  if (dimensions.binary_format) {
    throw std::runtime_error(
        "binary matrix changed after dimension scan: " + path);
  }
  MatrixT M;
  if constexpr (
      std::is_constructible_v<MatrixT, std::size_t, std::size_t>) {
    assign_zero_matrix<MatrixT, RowT>(M, dimensions.rows, dimensions.cols);
    load_dense_text_matrix_values(
        path, dimensions,
        [&](std::size_t row, std::size_t col, std::uint8_t value) {
          M[row][col] = static_cast<typename RowT::value_type>(value);
        });
  } else {
    if (dimensions.text_header_present && dimensions.cols == 0U) {
      load_dense_text_matrix_values(
          path, dimensions,
          [](std::size_t, std::size_t, std::uint8_t) {});
      assign_zero_matrix<MatrixT, RowT>(
          M, dimensions.rows, dimensions.cols);
    } else {
      M.reserve(dimensions.rows);
      load_dense_text_matrix_file<RowT>(
          path, dimensions,
          [&](RowT &&row) { M.push_back(std::move(row)); });
    }
  }
  return M;
}

template <typename PackedMatrixT>
static inline PackedMatrixT load_packed_dense_bmat_stream(
    std::istream &in,
    const std::string &path,
    const DenseBinaryMatrixDimensions &dimensions) {
  PackedMatrixT matrix(dimensions.rows, dimensions.cols);
  in.clear();
  in.seekg(32, std::ios::beg);
  if (!in) {
    throw std::runtime_error(
        "cannot seek to binary matrix payload: " + path);
  }
  for (std::size_t row = 0U; row < dimensions.rows; ++row) {
    for (std::size_t word = 0U; word < dimensions.words; ++word) {
      std::uint64_t value = 0ULL;
      if (!read_u64_le(in, value)) {
        throw std::runtime_error(
            "truncated binary matrix payload: " + path);
      }
      if (word + 1U == dimensions.words &&
          (dimensions.cols & 63U) != 0U) {
        value &= (1ULL << (dimensions.cols & 63U)) - 1ULL;
      }
      matrix.row(row)[word] = value;
    }
  }
  return matrix;
}

template <typename PackedMatrixT>
static inline PackedMatrixT read_packed_dense_binary_matrix_file(
    const std::string &path,
    bool require_nonempty = false,
    const DenseBinaryMatrixDimensions *known_dimensions = nullptr) {
  const DenseBinaryMatrixDimensions dimensions =
      known_dimensions == nullptr
          ? read_dense_binary_matrix_file_dimensions(path, require_nonempty)
          : *known_dimensions;
  if (dimensions.binary_format) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw std::runtime_error("cannot open matrix file: " + path);
    }
    DenseBinaryMatrixDimensions observed;
    if (!try_read_dense_bmat_stream_dimensions(in, path, observed) ||
        observed.rows != dimensions.rows || observed.cols != dimensions.cols ||
        observed.words != dimensions.words) {
      throw std::runtime_error(
          "binary matrix changed after dimension scan: " + path);
    }
    return load_packed_dense_bmat_stream<PackedMatrixT>(
        in, path, dimensions);
  }
  PackedMatrixT matrix(dimensions.rows, dimensions.cols);
  load_dense_text_matrix_values(
      path, dimensions,
      [&](std::size_t row, std::size_t col, std::uint8_t value) {
        if (value != 0U) {
          matrix.row(row)[col >> 6U] |= 1ULL << (col & 63U);
        }
      });
  return matrix;
}

static constexpr char kBinaryIntMatrixMagic[8] = {'C', 'I', 'M', '1', 'I', 'M', 'A', 'T'};

// Shared mechanics for the CIM1IMAT integer-matrix transport. The binary
// decode loop and the strict text parser (comment skipping, optional
// `rows cols` header, row-width consistency, header-count validation) are one
// definition here, while each executable keeps its own element policy: how a
// 64-bit payload word (`decode_word`) or a text token (`parse_token`) becomes
// a matrix element, including any integer-width range validation.
template <typename MatrixT, typename RowT, typename WordFn>
static inline bool try_read_binary_int_matrix_file(const std::string &path, MatrixT &M, WordFn decode_word) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open integer matrix file: " + path);
  }
  char magic[8];
  if (!in.read(magic, 8)) {
    return false;
  }
  if (std::memcmp(magic, kBinaryIntMatrixMagic, 8) != 0) {
    return false;
  }
  std::uint64_t rows64 = 0ULL;
  std::uint64_t cols64 = 0ULL;
  if (!read_u64_le(in, rows64) || !read_u64_le(in, cols64)) {
    throw std::runtime_error("truncated binary integer matrix header: " + path);
  }
  if (rows64 > static_cast<std::uint64_t>(
                   std::numeric_limits<std::size_t>::max()) ||
      cols64 > static_cast<std::uint64_t>(
                   std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("binary integer matrix dimensions exceed platform size limits: " + path);
  }
  const std::size_t rows = static_cast<std::size_t>(rows64);
  const std::size_t cols = static_cast<std::size_t>(cols64);
  if (rows > MatrixT().max_size() || cols > RowT().max_size()) {
    throw std::length_error("binary integer matrix dimensions exceed container limits: " + path);
  }
  if (rows != 0U && cols == 0U) {
    throw std::runtime_error(
        "binary integer matrix cannot have nonzero rows and zero columns: " + path);
  }
  if (cols != 0U && rows > std::numeric_limits<std::size_t>::max() / cols) {
    throw std::length_error("binary integer matrix element count overflows: " + path);
  }
  const std::size_t cells = rows * cols;
  if (cells > (std::numeric_limits<std::size_t>::max() - 24U) / 8U) {
    throw std::length_error("binary integer matrix payload size overflows: " + path);
  }
  const std::size_t required_bytes = 24U + cells * 8U;
  in.seekg(0, std::ios::end);
  const std::streampos end = in.tellg();
  if (end == std::streampos(-1) ||
      static_cast<std::uintmax_t>(end) !=
          static_cast<std::uintmax_t>(required_bytes)) {
    throw std::runtime_error("invalid binary integer matrix payload length: " + path);
  }
  in.seekg(24, std::ios::beg);
  if (!in) {
    throw std::runtime_error("cannot seek to binary integer matrix payload: " + path);
  }
  assign_zero_matrix<MatrixT, RowT>(M, rows, cols);
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      std::uint64_t raw = 0ULL;
      if (!read_u64_le(in, raw)) {
        throw std::runtime_error("truncated binary integer matrix payload: " + path);
      }
      M[i][j] = decode_word(raw);
    }
  }
  return true;
}

template <typename MatrixT, typename RowT, typename TokenFn>
static inline MatrixT read_text_int_matrix_file(const std::string &path, TokenFn parse_token) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open integer matrix file: " + path);
  }
  std::string first_line;
  if (!next_dense_text_matrix_line(
          in, first_line, path, "integer matrix text")) {
    return MatrixT();
  }
  const TwoUnsignedTextTokens hdr =
      parse_two_unsigned_text_tokens(first_line);
  const bool header_candidate = hdr.valid &&
      hdr.first <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) &&
      hdr.second <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
  const std::size_t candidate_rows = header_candidate
      ? static_cast<std::size_t>(hdr.first)
      : 0U;
  const std::size_t candidate_cols = header_candidate
      ? static_cast<std::size_t>(hdr.second)
      : 0U;
  const bool unambiguous_header =
      header_candidate &&
      (!hdr.first_is_single_bit || !hdr.second_is_single_bit);

  std::size_t following_rows = 0U;
  std::size_t following_cols = 0U;
  bool following_widths_consistent = true;
  bool candidate_dimensions_match = header_candidate;
  for (std::string line; next_dense_text_matrix_line(
           in, line, path, "integer matrix text");) {
    const std::size_t width = for_each_ascii_matrix_token(
        line, [](std::size_t, std::size_t) {});
    if (following_rows == 0U) {
      following_cols = width;
    } else if (following_cols != width) {
      following_widths_consistent = false;
    }
    if (header_candidate && width != candidate_cols) {
      candidate_dimensions_match = false;
    }
    if (following_rows == std::numeric_limits<std::size_t>::max()) {
      throw std::length_error("integer matrix row count overflow: " + path);
    }
    ++following_rows;
  }
  if (header_candidate && following_rows != candidate_rows) {
    candidate_dimensions_match = false;
  }
  const bool ambiguous_data_shape_valid =
      following_widths_consistent &&
      (following_rows == 0U || following_cols == 2U);
  const bool header_present =
      header_candidate &&
      (unambiguous_header ||
       (candidate_dimensions_match && !ambiguous_data_shape_valid));

  const std::size_t first_cols = for_each_ascii_matrix_token(
      first_line, [](std::size_t, std::size_t) {});
  if (!header_present &&
      following_rows == std::numeric_limits<std::size_t>::max()) {
    throw std::length_error("integer matrix row count overflow: " + path);
  }
  std::size_t expected_rows = header_present
      ? candidate_rows
      : following_rows + 1U;
  std::size_t expected_cols = header_present
      ? candidate_cols
      : first_cols;
  if (header_present) {
    if (following_rows != expected_rows) {
      throw std::runtime_error(
          "row count does not match integer matrix header: " + path);
    }
    if (expected_rows != 0U &&
        (!following_widths_consistent || following_cols != expected_cols)) {
      throw std::runtime_error(
          "column count does not match integer matrix header: " + path);
    }
  } else if (!following_widths_consistent ||
             (following_rows != 0U && following_cols != first_cols)) {
    throw std::runtime_error(
        "inconsistent row lengths in integer matrix file: " + path);
  }

  MatrixT M;
  if (expected_rows > M.max_size() || expected_cols > RowT().max_size()) {
    throw std::length_error(
        "integer matrix dimensions exceed container limits: " + path);
  }
  if (expected_rows != 0U && expected_cols == 0U) {
    throw std::runtime_error(
        "integer matrix cannot have nonzero rows and zero columns: " + path);
  }
  M.reserve(expected_rows);
  auto append_line = [&](const std::string &line) {
    const std::size_t token_count = for_each_ascii_matrix_token(
        line, [](std::size_t, std::size_t) {});
    if (token_count == 0U) {
      return;
    }
    if (token_count > RowT().max_size()) {
      throw std::length_error(
          "integer matrix row exceeds container limits: " + path);
    }
    RowT row;
    row.reserve(token_count);
    for_each_ascii_matrix_token(
        line,
        [&](std::size_t begin, std::size_t end) {
          row.push_back(parse_token(line.substr(begin, end - begin)));
        });
    if (!M.empty() && row.size() != M.front().size()) {
      throw std::runtime_error("inconsistent row lengths in integer matrix file: " + path);
    }
    if (row.size() != expected_cols) {
      throw std::runtime_error(
          "integer matrix changed after dimension scan: " + path);
    }
    if (M.size() == M.max_size()) {
      throw std::length_error("integer matrix row count overflow: " + path);
    }
    M.push_back(std::move(row));
  };
  in.close();
  in.open(path);
  if (!in) {
    throw std::runtime_error("cannot reopen integer matrix file: " + path);
  }
  std::size_t logical_line = 0U;
  for (std::string line; next_dense_text_matrix_line(
           in, line, path, "integer matrix text");) {
    if (header_present && logical_line++ == 0U) {
      const TwoUnsignedTextTokens header =
          parse_two_unsigned_text_tokens(line);
      if (!header.valid || header.first != hdr.first ||
          header.second != hdr.second) {
        throw std::runtime_error(
            "integer matrix changed after dimension scan: " + path);
      }
      continue;
    }
    append_line(line);
  }
  if (expected_rows != M.size()) {
    throw std::runtime_error("integer matrix changed after dimension scan: " + path);
  }
  return M;
}

template <typename MatrixT, typename RowT, typename WordFn, typename TokenFn>
static inline MatrixT read_int_matrix_file(const std::string &path, WordFn decode_word, TokenFn parse_token) {
  MatrixT M_bin;
  if (try_read_binary_int_matrix_file<MatrixT, RowT>(path, M_bin, decode_word)) {
    return M_bin;
  }
  return read_text_int_matrix_file<MatrixT, RowT>(path, parse_token);
}

}  // namespace native_common
