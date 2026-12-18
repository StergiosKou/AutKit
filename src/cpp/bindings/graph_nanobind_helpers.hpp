// Shared matrix conversion and graph construction for graph nanobind adapters.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "../core/graph/graph_native_types.hpp"
#include "../core/algebra/deadline_clock.hpp"
#include "nb_aligned_array.hpp"
#include "nb_binary_matrix.hpp"

namespace graph_nanobind {

using nb_binary_matrix::BinMatrixArray;
using PackedRowsArray =
    nanobind::ndarray<nanobind::numpy, const std::uint64_t, nanobind::ndim<2>, nanobind::c_contig>;

inline void require_supported_matrix_shape(const BinMatrixArray &matrix) {
  const auto max_int =
      static_cast<std::size_t>(std::numeric_limits<int>::max() - 2);
  if (static_cast<std::size_t>(matrix.shape(0)) > max_int ||
      static_cast<std::size_t>(matrix.shape(1)) > max_int) {
    throw std::length_error(
        "binary matrix dimensions exceed the supported signed-int range");
  }
}

inline GraphMatrix to_bin_matrix(const BinMatrixArray &array) {
  require_supported_matrix_shape(array);
  return nb_binary_matrix::copy_binary_matrix<GraphMatrix>(
      array, "binary graph matrix entries must be 0 or 1");
}

// Support lists read straight from raw dense bytes, without touching Python objects.
inline SupportLists support_lists_from_raw_dense(const std::int8_t *data,
                                                 std::size_t rows,
                                                 std::size_t cols,
                                                 const GraphBuildClock &clock) {
  SupportLists out;
  out.reserve(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    clock.poll(row);
    const std::int8_t *source_row = data + row * cols;
    std::size_t weight = 0;
    std::size_t column = 0U;
    for (; column + sizeof(std::uint64_t) <= cols; column += sizeof(std::uint64_t)) {
      std::uint64_t word = 0ULL;
      std::memcpy(&word, source_row + column, sizeof(word));
      if ((word & ~nb_binary_matrix::kBinaryByteMask) != 0ULL) {
        throw std::invalid_argument("binary graph matrix entries must be 0 or 1");
      }
      weight += static_cast<std::size_t>(__builtin_popcountll(word));
    }
    for (; column < cols; ++column) {
      if (source_row[column] != 0 && source_row[column] != 1) {
        throw std::invalid_argument("binary graph matrix entries must be 0 or 1");
      }
      weight += static_cast<std::size_t>(source_row[column]);
    }
    if (weight == 0U) {
      continue;
    }
    std::vector<int> supp;
    supp.reserve(weight);
    column = 0U;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    for (; column + sizeof(std::uint64_t) <= cols; column += sizeof(std::uint64_t)) {
      std::uint64_t word = 0ULL;
      std::memcpy(&word, source_row + column, sizeof(word));
      while (word != 0ULL) {
        supp.push_back(static_cast<int>(
            column + (static_cast<std::size_t>(__builtin_ctzll(word)) >> 3U)));
        word &= word - 1ULL;
      }
    }
#endif
    for (; column < cols; ++column) {
      if (source_row[column] != 0) {
        supp.push_back(static_cast<int>(column));
      }
    }
    out.push_back(std::move(supp));
  }
  return out;
}

// Support lists of little-endian raw packed rows (column c is bit c % 64 of word c / 64).
inline SupportLists support_lists_from_raw_packed(const std::uint64_t *data,
                                                  std::size_t rows,
                                                  std::size_t words,
                                                  std::size_t cols,
                                                  const GraphBuildClock &clock) {
  if (words != (cols + 63U) / 64U) {
    throw std::invalid_argument(
        "packed support rows must hold ceil(columns / 64) words per row");
  }
  const std::size_t tail = cols % 64U;
  SupportLists out;
  out.reserve(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    clock.poll(row);
    const std::uint64_t *source_row = data + row * words;
    if (tail != 0U && (source_row[words - 1U] >> tail) != 0U) {
      throw std::invalid_argument("packed support rows have bits set past the column count");
    }
    std::size_t weight = 0U;
    for (std::size_t word = 0; word < words; ++word) {
      weight += static_cast<std::size_t>(__builtin_popcountll(source_row[word]));
    }
    if (weight == 0U) {
      continue;
    }
    std::vector<int> supp;
    supp.reserve(weight);
    for (std::size_t word = 0; word < words; ++word) {
      std::uint64_t bits = source_row[word];
      while (bits != 0ULL) {
        supp.push_back(static_cast<int>(word * 64U + static_cast<std::size_t>(__builtin_ctzll(bits))));
        bits &= bits - 1ULL;
      }
    }
    out.push_back(std::move(supp));
  }
  return out;
}

inline nanobind::list ints_to_list(const std::vector<int> &values) {
  nanobind::list out;
  for (int value : values) {
    out.append(nanobind::int_(value));
  }
  return out;
}

inline nanobind::list generators_to_list(
    const std::vector<std::vector<int>> &generators) {
  nanobind::list out;
  for (const auto &generator : generators) {
    out.append(ints_to_list(generator));
  }
  return out;
}

// Search fields of a graph-automorphism result; a failure carries `message`.
inline void fill_graph_aut_result(nanobind::dict &out, const GraphAutResult &result) {
  out["status"] = result.status;
  if (!result.ok) {
    out["message"] = result.message;
    return;
  }
  out["backend"] = result.backend;
  out["method"] = result.method;
  out["order"] = result.order;
  out["order_is_approx"] = result.order_is_approx;
  out["n_vertices"] = result.n_vertices;
  out["n_edges"] = result.n_edges;
  out["generator_count_parsed"] = nanobind::int_(static_cast<long long>(result.generators.size()));
  out["generators_rejected"] = result.generators_rejected;
  out["generators_validated"] = result.generators_validated;
  out["generators"] = generators_to_list(result.generators);
}

inline GraphAutResult run_graph_aut_serialized(
    const GraphData &graph,
    const std::string &backend,
    const std::string &mode,
    int max_generators,
    const GraphBuildClock &clock) {
  // This helper also supports callers inside an existing GIL-release scope.
  // Python owns one lock across both graph DSOs; a file-static C++ mutex would
  // be copied into each extension and would not protect interposed nauty state.
  nanobind::gil_scoped_acquire acquire;
  const nanobind::object lock =
      nanobind::module_::import_("autkit.runtime._native_graph_lock")
          .attr("_solver_lock");
  GraphAutResult result;
  // threading.Lock releases the GIL while waiting. Do not cache the lock:
  // the runtime module replaces it in a forked child. A bounded call waits
  // at most until its deadline, then returns "timeout" without searching.
  bool acquired = true;
  if (clock.timed()) {
    const double wait_sec =
        std::chrono::duration<double>(clock.deadline() - autkit_clock::Clock::now()).count();
    const double timeout_max =
        nanobind::cast<double>(nanobind::module_::import_("threading").attr("TIMEOUT_MAX"));
    acquired = wait_sec > 0.0 &&
               nanobind::cast<bool>(lock.attr("acquire")(true, std::min(wait_sec, timeout_max)));
  } else {
    lock.attr("acquire")();
  }
  if (!acquired) {
    result.ok = false;
    result.status = "timeout";
    result.message = "graph automorphism search reached the call deadline waiting for the solver lock";
    return result;
  }
  try {
    nanobind::gil_scoped_release release;
    result = run_graph_aut_core(graph, backend, mode, max_generators, clock);
  } catch (...) {
    lock.attr("release")();
    throw;
  }
  lock.attr("release")();
  return result;
}

struct TimedGraphBuild {
  GraphData graph;
  double elapsed_sec = 0.0;
};

// The payload of a graph build or search stopped by the call deadline.
inline nanobind::dict graph_timeout_payload(const char *message) {
  nanobind::dict out;
  out["binding_transport"] = "nanobind";
  out["status"] = "timeout";
  out["message"] = message;
  return out;
}

#if defined(__GNUC__) || defined(__clang__)
struct __attribute__((visibility("hidden"))) ExtractedSupportInput {
#else
struct ExtractedSupportInput {
#endif
  enum class Kind { None, Dense, Packed };
  Kind kind = Kind::None;
  const std::int8_t *dense_data = nullptr;
  const std::uint64_t *packed_data = nullptr;
  std::size_t rows = 0U;
  std::size_t width = 0U;
  BinMatrixArray dense_keepalive;
  PackedRowsArray packed_keepalive;
  std::vector<std::uint64_t> aligned_packed;
};

inline ExtractedSupportInput extract_support_input(
    const nanobind::object &support_rows,
    std::size_t cols,
    const char *mismatch_msg = "support rows must match the coordinate column count") {
  ExtractedSupportInput out;
  if (support_rows.is_none()) {
    return out;
  }
  if (nanobind::try_cast<BinMatrixArray>(support_rows, out.dense_keepalive, false)) {
    require_supported_matrix_shape(out.dense_keepalive);
    if (out.dense_keepalive.shape(1) != cols) {
      throw std::invalid_argument(mismatch_msg);
    }
    out.kind = ExtractedSupportInput::Kind::Dense;
    out.dense_data = out.dense_keepalive.data();
    out.rows = out.dense_keepalive.shape(0);
    out.width = out.dense_keepalive.shape(1);
    return out;
  }
  if (nanobind::try_cast<PackedRowsArray>(support_rows, out.packed_keepalive, false)) {
    out.kind = ExtractedSupportInput::Kind::Packed;
    out.rows = out.packed_keepalive.shape(0);
    out.width = out.packed_keepalive.shape(1);
    const std::uint64_t *raw = out.packed_keepalive.data();
    const std::size_t count = out.rows * out.width;
    if (count != 0U && reinterpret_cast<std::uintptr_t>(raw) % alignof(std::uint64_t) != 0U) {
      out.aligned_packed.resize(count);
      std::memcpy(out.aligned_packed.data(), raw, count * sizeof(std::uint64_t));
      out.packed_data = out.aligned_packed.data();
    } else {
      out.packed_data = raw;
    }
    return out;
  }
  throw nanobind::type_error(
      "support_rows must be a C-contiguous two-dimensional int8 ndarray "
      "or uint64 packed rows");
}

inline SupportLists convert_extracted_support_input(
    const ExtractedSupportInput &input,
    std::size_t cols,
    const GraphBuildClock &clock) {
  if (input.kind == ExtractedSupportInput::Kind::Dense) {
    return support_lists_from_raw_dense(input.dense_data, input.rows, input.width, clock);
  }
  if (input.kind == ExtractedSupportInput::Kind::Packed) {
    return support_lists_from_raw_packed(input.packed_data, input.rows, input.width, cols, clock);
  }
  return {};
}

inline TimedGraphBuild build_graph_from_arrays(
    const BinMatrixArray &checks,
    const nanobind::object &support_rows,
    bool include_check_nodes,
    bool include_support_nodes,
    int max_support_nodes,
    bool dedup_supports,
    const std::string &constraint_group,
    int threads,
    const GraphBuildClock &clock) {
  // The deadline covers conversion and construction; Python type checks run under the GIL,
  // then array validation, support extraction, and graph construction run with the GIL released.
  if (threads < -1) {
    throw std::invalid_argument("threads must be >= -1");
  }
  require_supported_matrix_shape(checks);
  const std::size_t cols = static_cast<std::size_t>(checks.shape(1));
  const ExtractedSupportInput extracted_supports = extract_support_input(
      support_rows, cols, "support rows and checks must have the same number of columns");
  GraphData graph;
  double build_sec = 0.0;
  {
    nanobind::gil_scoped_release release;
    GraphMatrix check_matrix;
    if (include_check_nodes) {
      check_matrix = nb_binary_matrix::copy_binary_matrix<GraphMatrix>(
          checks, "binary graph matrix entries must be 0 or 1");
    } else {
      nb_binary_matrix::validate_binary_matrix(
          checks, "binary graph matrix entries must be 0 or 1");
    }
    clock.check();
    SupportLists supports = convert_extracted_support_input(extracted_supports, cols, clock);
    const auto started = autkit_clock::Clock::now();
    graph = build_graph_native(
        check_matrix,
        cols,
        std::move(supports),
        include_check_nodes,
        include_support_nodes,
        max_support_nodes,
        dedup_supports,
        constraint_group,
        threads,
        clock);
    build_sec = std::chrono::duration<double>(autkit_clock::Clock::now() - started).count();
  }
  return {std::move(graph), build_sec};
}

inline TimedGraphBuild build_css_support_graph_from_arrays(
    std::size_t cols,
    const nanobind::object &x_support_rows,
    const nanobind::object &z_support_rows,
    bool dedup_supports,
    int threads,
    const GraphBuildClock &clock) {
  if (threads < -1) {
    throw std::invalid_argument("threads must be >= -1");
  }
  const ExtractedSupportInput extracted_x = extract_support_input(x_support_rows, cols);
  const ExtractedSupportInput extracted_z = extract_support_input(z_support_rows, cols);
  GraphData graph;
  double build_sec = 0.0;
  {
    nanobind::gil_scoped_release release;
    SupportLists x_supports = convert_extracted_support_input(extracted_x, cols, clock);
    SupportLists z_supports = convert_extracted_support_input(extracted_z, cols, clock);
    const auto started = autkit_clock::Clock::now();
    graph = build_css_support_graph_native(
        cols,
        std::move(x_supports),
        std::move(z_supports),
        dedup_supports,
        threads,
        clock);
    build_sec = std::chrono::duration<double>(autkit_clock::Clock::now() - started).count();
  }
  return {std::move(graph), build_sec};
}

inline void populate_graph_summary_fields(nanobind::dict &target,
                                          const GraphData &g,
                                          double graph_build_sec) {
  target["n_vertices"] = g.n_vertices;
  target["n_edges"] = static_cast<long long>(g.edges.size());
  target["n_variable_nodes"] = g.n_variable_nodes;
  target["n_check_nodes"] = g.n_check_nodes;
  target["n_support_nodes"] = g.n_support_nodes;
  target["n_constraint_nodes"] = g.n_constraint_nodes;
  target["support_nodes_class_cap_bypassed"] = g.support_cap_bypassed;
  target["dropped_support_weight_classes"] = ints_to_list(g.dropped_support_weight_classes);
  target["edge_density"] = g.edge_density;
  target["avg_degree"] = g.avg_degree;
  target["max_degree"] = g.max_degree;
  target["constraint_group"] = g.constraint_group;
  target["graph_build_sec"] = graph_build_sec;
  target["recommended_nauty_mode"] = g.recommended_nauty_mode;
  target["used_parallel_edge_build"] = g.used_parallel_edge_build;
  target["omp_threads_used"] = g.omp_threads_used;
#if defined(_OPENMP)
  target["omp_enabled"] = true;
#else
  target["omp_enabled"] = false;
#endif
}

}  // namespace graph_nanobind
