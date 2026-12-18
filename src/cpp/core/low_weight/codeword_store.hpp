// Native writer for autkit `.cw.npz` low-weight codeword stores.
//
// The format is a small NumPy `.npz` archive containing `metadata_json.npy`
// and `packed.npy`.  We write ZIP method 0 (stored) so the helper has no zlib
// dependency; Python's `np.load` reads the archive exactly like
// `np.savez_compressed`.  Codeword rows are packed and streamed directly into
// the `packed.npy` member, avoiding an intermediate dense Python matrix and a
// second full-size archive buffer in C++.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../io/json.hpp"
#include "row_store.hpp"

namespace codeword_store {

struct StoreWriteResult {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t packed_bytes_per_row = 0;
  std::size_t bytes = 0;
};

struct ZipEntry {
  std::string name;
  std::uint32_t crc = 0;
  std::uint32_t size = 0;
  std::uint32_t offset = 0;
  std::uint16_t flags = 0;
};

static inline void append_u16(std::vector<std::uint8_t> &out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xffU));
  out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xffU));
}

// Stores use the ZIP32 container: sizes and offsets fit in 32 bits.
inline constexpr std::uint64_t kZip32MaxBytes = 4294967295ULL;

static inline void checked_u32_size(std::size_t value, const char *what) {
  if (value > kZip32MaxBytes) {
    throw std::runtime_error(std::string("native codeword store exceeds ZIP32 limit for ") + what);
  }
}

static inline void checked_stream_pos(std::streamoff value, const char *what) {
  if (value < 0 || static_cast<std::uint64_t>(value) > kZip32MaxBytes) {
    throw std::runtime_error(std::string("native codeword store exceeds ZIP32 limit for ") + what);
  }
}

static inline std::uint32_t tell_u32(std::ostream &out, const char *what) {
  const std::streamoff pos = out.tellp();
  checked_stream_pos(pos, what);
  return static_cast<std::uint32_t>(pos);
}

static inline void write_u16(std::ostream &out, std::uint16_t value) {
  const char bytes[] = {
      static_cast<char>(value & 0xffU),
      static_cast<char>((value >> 8U) & 0xffU),
  };
  out.write(bytes, sizeof(bytes));
}

static inline void write_u32(std::ostream &out, std::uint32_t value) {
  const char bytes[] = {
      static_cast<char>(value & 0xffU),
      static_cast<char>((value >> 8U) & 0xffU),
      static_cast<char>((value >> 16U) & 0xffU),
      static_cast<char>((value >> 24U) & 0xffU),
  };
  out.write(bytes, sizeof(bytes));
}

static inline void write_bytes(std::ostream &out, const std::vector<std::uint8_t> &data) {
  if (!data.empty()) {
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
  }
}

static inline void write_string(std::ostream &out, const std::string &data) {
  if (!data.empty()) {
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
  }
}

// Slice-by-8 tables of the reflected CRC-32 (polynomial 0xedb88320):
// eight bytes per step.
struct Crc32Tables {
  std::uint32_t t[8][256];
  Crc32Tables() {
    for (std::uint32_t i = 0; i < 256U; ++i) {
      std::uint32_t crc = i;
      for (int bit = 0; bit < 8; ++bit) {
        crc = (crc >> 1U) ^ (0xedb88320U & (0U - (crc & 1U)));
      }
      t[0][i] = crc;
    }
    for (std::uint32_t i = 0; i < 256U; ++i) {
      for (int k = 1; k < 8; ++k) {
        t[k][i] = (t[k - 1][i] >> 8U) ^ t[0][t[k - 1][i] & 0xffU];
      }
    }
  }
};

struct Crc32 {
  std::uint32_t state = 0xffffffffU;

  void update(const std::uint8_t *data, std::size_t size) {
    static const Crc32Tables tables;
    const auto &t = tables.t;
    std::uint32_t crc = state;
    std::size_t i = 0;
    for (; i + 8U <= size; i += 8U) {
      const std::uint32_t lo = crc ^ (static_cast<std::uint32_t>(data[i]) | static_cast<std::uint32_t>(data[i + 1U]) << 8U |
                                      static_cast<std::uint32_t>(data[i + 2U]) << 16U |
                                      static_cast<std::uint32_t>(data[i + 3U]) << 24U);
      crc = t[7][lo & 0xffU] ^ t[6][(lo >> 8U) & 0xffU] ^ t[5][(lo >> 16U) & 0xffU] ^ t[4][lo >> 24U] ^
            t[3][data[i + 4U]] ^ t[2][data[i + 5U]] ^ t[1][data[i + 6U]] ^ t[0][data[i + 7U]];
    }
    for (; i < size; ++i) {
      crc = (crc >> 8U) ^ t[0][(crc ^ data[i]) & 0xffU];
    }
    state = crc;
  }

  void update(const std::vector<std::uint8_t> &data) { update(data.data(), data.size()); }

  std::uint32_t finish() const { return state ^ 0xffffffffU; }
};

static inline std::uint32_t crc32_bytes(const std::vector<std::uint8_t> &data) {
  Crc32 crc;
  crc.update(data);
  return crc.finish();
}

static inline std::string shape_tuple_2d(std::size_t rows, std::size_t cols) {
  std::ostringstream out;
  out << "(" << rows << ", " << cols << ")";
  return out.str();
}

static inline std::vector<std::uint8_t> npy_header_prefix(const std::string &descr,
                                                          const std::string &shape) {
  std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
  const std::size_t prefix = 10U;  // magic + version + uint16 header length
  std::size_t header_len = header.size() + 1U;
  const std::size_t padding = (16U - ((prefix + header_len) % 16U)) % 16U;
  header.append(padding, ' ');
  header.push_back('\n');
  if (header.size() > std::numeric_limits<std::uint16_t>::max()) {
    throw std::runtime_error("native codeword store NPY header is too large");
  }

  std::vector<std::uint8_t> out;
  out.reserve(prefix + header.size());
  const char magic[] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
  out.insert(out.end(), magic, magic + 6);
  out.push_back(1U);
  out.push_back(0U);
  append_u16(out, static_cast<std::uint16_t>(header.size()));
  out.insert(out.end(), header.begin(), header.end());
  return out;
}

static inline std::vector<std::uint8_t> npy_scalar_bytes(const std::string &value) {
  std::vector<std::uint8_t> out = npy_header_prefix("|S" + std::to_string(value.size()), "()");
  out.insert(out.end(), value.begin(), value.end());
  return out;
}

static inline std::vector<std::uint8_t> npy_u8_matrix_header(std::size_t rows, std::size_t cols) {
  return npy_header_prefix("|u1", shape_tuple_2d(rows, cols));
}

static inline void fill_packed_row_buffer(const std::uint64_t *row,
                                          std::size_t words,
                                          std::size_t cols,
                                          std::vector<std::uint8_t> &buffer) {
  const std::size_t bytes_per_row = (cols + 7U) / 8U;
  buffer.assign(bytes_per_row, 0U);
  for (std::size_t b = 0; b < bytes_per_row; ++b) {
    const std::size_t bit_offset = b * 8U;
    const std::size_t word = bit_offset >> 6U;
    const std::size_t shift = bit_offset & 63U;
    if (word < words) {
      buffer[b] = static_cast<std::uint8_t>((row[word] >> shift) & 0xffU);
    }
  }
}

static inline void write_zip_local_header(std::ostream &out,
                                          const std::string &name,
                                          std::uint16_t flags,
                                          std::uint32_t crc,
                                          std::uint32_t size) {
  checked_u32_size(name.size(), "entry name");
  write_u32(out, 0x04034b50U);
  write_u16(out, 20U);
  write_u16(out, flags);
  write_u16(out, 0U);  // stored, no compression
  write_u16(out, 0U);
  write_u16(out, 0U);
  write_u32(out, crc);
  write_u32(out, size);
  write_u32(out, size);
  write_u16(out, static_cast<std::uint16_t>(name.size()));
  write_u16(out, 0U);
  write_string(out, name);
}

static inline void write_zip_data_descriptor(std::ostream &out, std::uint32_t crc, std::uint32_t size) {
  write_u32(out, 0x08074b50U);
  write_u32(out, crc);
  write_u32(out, size);
  write_u32(out, size);
}

static inline void write_zip_central_directory(std::ostream &out, const std::vector<ZipEntry> &entries) {
  if (entries.size() > std::numeric_limits<std::uint16_t>::max()) {
    throw std::runtime_error("native codeword store exceeds ZIP32 entry count");
  }
  const std::uint32_t central_offset = tell_u32(out, "central directory offset");
  for (const auto &entry : entries) {
    write_u32(out, 0x02014b50U);
    write_u16(out, 20U);
    write_u16(out, 20U);
    write_u16(out, entry.flags);
    write_u16(out, 0U);
    write_u16(out, 0U);
    write_u16(out, 0U);
    write_u32(out, entry.crc);
    write_u32(out, entry.size);
    write_u32(out, entry.size);
    write_u16(out, static_cast<std::uint16_t>(entry.name.size()));
    write_u16(out, 0U);
    write_u16(out, 0U);
    write_u16(out, 0U);
    write_u16(out, 0U);
    write_u32(out, 0U);
    write_u32(out, entry.offset);
    write_string(out, entry.name);
  }
  const std::uint32_t central_end = tell_u32(out, "central directory end");

  write_u32(out, 0x06054b50U);
  write_u16(out, 0U);
  write_u16(out, 0U);
  write_u16(out, static_cast<std::uint16_t>(entries.size()));
  write_u16(out, static_cast<std::uint16_t>(entries.size()));
  write_u32(out, central_end - central_offset);
  write_u32(out, central_offset);
  write_u16(out, 0U);
}

static inline void write_stored_zip_member(std::ostream &out,
                                           std::vector<ZipEntry> &entries,
                                           const std::string &name,
                                           const std::vector<std::uint8_t> &data) {
  checked_u32_size(data.size(), "entry size");
  ZipEntry entry{name, crc32_bytes(data), static_cast<std::uint32_t>(data.size()), tell_u32(out, "entry offset"), 0U};
  write_zip_local_header(out, entry.name, entry.flags, entry.crc, entry.size);
  write_bytes(out, data);
  entries.push_back(std::move(entry));
}

template <typename FillPackedRow>
static inline void write_generated_packed_zip_member(std::ostream &out,
                                                     std::vector<ZipEntry> &entries,
                                                     const std::string &name,
                                                     const std::vector<std::uint8_t> &header,
                                                     std::size_t row_count,
                                                     std::size_t bytes_per_row,
                                                     FillPackedRow fill_row) {
  const std::size_t payload_size = header.size() + row_count * bytes_per_row;
  checked_u32_size(payload_size, "entry size");

  ZipEntry entry{
      name,
      0U,
      static_cast<std::uint32_t>(payload_size),
      tell_u32(out, "entry offset"),
      0x0008U,  // CRC and sizes are written after the streamed member.
  };
  write_zip_local_header(out, entry.name, entry.flags, 0U, 0U);

  Crc32 crc;
  crc.update(header);
  write_bytes(out, header);
  std::vector<std::uint8_t> row_buffer(bytes_per_row, 0U);
  for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
    fill_row(row_index, row_buffer);  // assigns exactly bytes_per_row bytes
    crc.update(row_buffer);
    write_bytes(out, row_buffer);
  }
  entry.crc = crc.finish();
  write_zip_data_descriptor(out, entry.crc, entry.size);
  entries.push_back(std::move(entry));
}

static inline std::string weight_counts_json(const std::vector<int> &counts) {
  std::ostringstream out;
  out << "{";
  low_weight::write_weight_counts_json(out, counts);
  out << "}";
  return out.str();
}

// `stop_reason` is the generating search's own stop reason, forwarded verbatim
// from the kernel that filled the store. It distinguishes a truncated store
// from a complete one, since `status` describes only the write; it is read by
// `_attach_codeword_input_payload`. An empty reason is omitted.
static inline std::string metadata_json(std::size_t rows,
                                        std::size_t cols,
                                        const low_weight::WeightSummary &summary,
                                        const std::vector<int> &retained_classes,
                                        const std::string &method,
                                        const std::string &transport,
                                        const std::string &stop_reason) {
  const std::string counts = weight_counts_json(summary.counts);
  std::ostringstream payload;
  payload << "{"
          << "\"status\":\"ok\","
          << "\"method\":\"" << native_common::json_escape(method) << "\","
          << "\"backend\":\"autkit-cpp\","
          << "\"rows_v\":" << rows << ","
          << "\"cols\":" << cols << ","
          << "\"min_weight\":" << summary.min_weight << ","
          << "\"max_weight\":" << summary.max_weight << ","
          << "\"weight_count_metric\":\"" << summary.metric << "\","
          << "\"weight_counts\":" << counts << ","
          << "\"retained_weight_classes\":";
  native_common::print_json_int_row(payload, retained_classes);
  payload << ",";
  if (!stop_reason.empty()) {
    payload << "\"low_weight_stop_reason\":\""
            << native_common::json_escape(stop_reason) << "\",";
    if (stop_reason == "timeout") {
      // Use the live-payload vocabulary in persisted metadata: the search
      // stopped on its cutoff and every kept row is stored, truncated.
      payload << "\"low_weight_timeout_status\":\"search-cutoff\","
              << "\"result_truncated\":true,"
              << "\"low_weight_class_complete\":false,";
    }
  }
  payload << "\"low_weight_result_transport\":\"" << native_common::json_escape(transport) << "\""
          << "}";

  std::ostringstream meta;
  meta << "{"
       << "\"format\":\"autkit.low_weight_codewords\","
       << "\"version\":1,"
       << "\"storage\":\"packed\","
       << "\"compression\":\"zip-stored\","
       << "\"rows\":" << rows << ","
       << "\"cols\":" << cols << ","
       << "\"dtype\":\"uint8-binary\","
       << "\"bitorder\":\"little\","
       << "\"weight_counts\":" << counts << ","
       << "\"native_direct\":true,"
       << "\"payload\":" << payload.str()
       << "}";
  return meta.str();
}

template <typename FillPackedRow>
static inline StoreWriteResult write_generated_packed_codeword_store(
    const std::string &path,
    std::size_t cols,
    std::size_t row_count,
    const low_weight::WeightSummary &summary,
    const std::vector<int> &retained_classes,
    const std::string &method,
    const std::string &transport,
    const std::string &stop_reason,
    FillPackedRow fill_row) {
  std::filesystem::path out_path(path);
  if (out_path.has_parent_path()) {
    std::filesystem::create_directories(out_path.parent_path());
  }

  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot open native codeword store for writing: " + path);
  }

  const std::size_t packed_bytes_per_row = (cols + 7U) / 8U;
  const std::string meta = metadata_json(row_count, cols, summary, retained_classes, method, transport, stop_reason);
  std::vector<ZipEntry> entries;
  entries.reserve(2U);
  write_stored_zip_member(out, entries, "metadata_json.npy", npy_scalar_bytes(meta));
  write_generated_packed_zip_member(out,
                                    entries,
                                    "packed.npy",
                                    npy_u8_matrix_header(row_count, packed_bytes_per_row),
                                    row_count,
                                    packed_bytes_per_row,
                                    fill_row);
  write_zip_central_directory(out, entries);
  const std::uint32_t archive_size = tell_u32(out, "archive size");
  if (!out) {
    throw std::runtime_error("cannot write native codeword store: " + path);
  }
  return StoreWriteResult{row_count, cols, packed_bytes_per_row, archive_size};
}

static inline StoreWriteResult write_packed_codeword_store(
    const std::string &path,
    std::size_t cols,
    const low_weight_native::PackedRows &rows,
    const low_weight::WeightSummary &summary,
    const std::vector<int> &retained_classes,
    const std::string &method,
    const std::string &transport,
    const std::string &stop_reason) {
  return write_generated_packed_codeword_store(
      path, cols, rows.size(), summary, retained_classes, method, transport, stop_reason,
      [&](std::size_t index, std::vector<std::uint8_t> &buffer) {
        fill_packed_row_buffer(rows.row(index), rows.words, cols, buffer);
      });
}

}  // namespace codeword_store
