// nb_graph_build.cpp
// Nanobind bridge for the native graph-construction helpers.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "graph_nanobind_helpers.hpp"
#include "nb_owned_array.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using namespace graph_nanobind;

using Int32Array = nb::ndarray<nb::numpy, std::int32_t>;

// Hand `values` to NumPy without a copy; the capsule owns the buffer.
static Int32Array owned_int32_array(std::vector<std::int32_t> &&values, std::size_t rows, std::size_t cols) {
  if (cols == 0) {
    return nb_owned_array::make_owned_ndarray(std::move(values), {rows});
  }
  return nb_owned_array::make_owned_ndarray(std::move(values), {rows, cols});
}

static Int32Array edges_to_array(const std::vector<std::pair<int, int>> &edges) {
  std::vector<std::int32_t> flat;
  flat.reserve(2 * edges.size());
  for (const auto &e : edges) {
    flat.push_back(e.first);
    flat.push_back(e.second);
  }
  return owned_int32_array(std::move(flat), edges.size(), 2);
}

static nb::list range_list(int start, int count) {
  nb::list out;
  for (int i = 0; i < count; ++i) {
    out.append(nb::int_(start + i));
  }
  return out;
}

static nb::dict build_graph_impl(const BinMatrixArray &checks,
                                 const nb::object &support_rows_obj,
                                 bool include_check_nodes,
                                 bool include_support_nodes,
                                 int max_support_nodes,
                                 bool dedup_supports,
                                 const std::string &constraint_group,
                                 int threads,
                                 double time_limit_sec) {
  TimedGraphBuild built = build_graph_from_arrays(
      checks,
      support_rows_obj,
      include_check_nodes,
      include_support_nodes,
      max_support_nodes,
      dedup_supports,
      constraint_group,
      threads,
      GraphBuildClock(time_limit_sec));
  const GraphData &g = built.graph;

  const int check_start = g.n_variable_nodes;
  const int support_start = check_start + g.n_check_nodes;
  const int constraint_start = support_start + g.n_support_nodes;

  nb::dict out;
  out["status"] = "ok";
  out["binding_transport"] = "nanobind";
  out["edges"] = edges_to_array(g.edges);
  out["colors"] = owned_int32_array(std::vector<std::int32_t>(g.colors.begin(), g.colors.end()), g.colors.size(), 0);
  out["variable_nodes"] = range_list(0, g.n_variable_nodes);
  out["check_nodes"] = range_list(check_start, g.n_check_nodes);
  out["support_nodes"] = range_list(support_start, g.n_support_nodes);
  out["constraint_nodes"] = range_list(constraint_start, g.n_constraint_nodes);
  populate_graph_summary_fields(out, g, built.elapsed_sec);
  return out;
}

// The 3-colored CSS support graph the fused CSS search builds, returned for a search in the killable helper.
static nb::dict build_css_support_graph_impl(int cols,
                                             const nb::object &x_support_rows,
                                             const nb::object &z_support_rows,
                                             bool dedup_supports,
                                             int threads,
                                             double time_limit_sec) {
  if (cols < 0) {
    throw std::invalid_argument("cols must be non-negative");
  }
  TimedGraphBuild built = build_css_support_graph_from_arrays(
      static_cast<std::size_t>(cols),
      x_support_rows,
      z_support_rows,
      dedup_supports,
      threads,
      GraphBuildClock(time_limit_sec));
  const GraphData &g = built.graph;
  nb::dict out;
  out["status"] = "ok";
  out["binding_transport"] = "nanobind";
  out["edges"] = edges_to_array(g.edges);
  out["colors"] = owned_int32_array(std::vector<std::int32_t>(g.colors.begin(), g.colors.end()), g.colors.size(), 0);
  out["variable_nodes"] = range_list(0, g.n_variable_nodes);
  out["check_nodes"] = range_list(g.n_variable_nodes, g.n_check_nodes);
  out["support_nodes"] = range_list(g.n_variable_nodes + g.n_check_nodes, g.n_support_nodes);
  out["constraint_nodes"] = nb::list();
  populate_graph_summary_fields(out, g, built.elapsed_sec);
  return out;
}

NB_MODULE(_graph_build_native, m) {
  m.doc() = "In-process nanobind bindings for Tanner or support-codeword graph construction.";
  // A subclass of TimeoutError raised when conversion or construction passes `time_limit_sec`.
  nb::exception<GraphBuildTimeout>(m, "GraphBuildTimeout", PyExc_TimeoutError);  // NOLINT(bugprone-unused-raii,bugprone-throw-keyword-missing)
  m.def(
      "build_graph",
      &build_graph_impl,
      "checks"_a.noconvert(),
      "support_rows"_a = nb::none(),
      "include_check_nodes"_a = false,
      "include_support_nodes"_a = true,
      "max_support_nodes"_a = 0,
      "dedup_supports"_a = true,
      "constraint_group"_a = std::string("none"),
      "threads"_a = 0,
      "time_limit_sec"_a = 0.0,
      "Build Tanner or support-codeword graphs directly in-process and return the graph payload.");
  m.def(
      "build_css_support_graph",
      &build_css_support_graph_impl,
      "cols"_a,
      "x_support_rows"_a.none(),
      "z_support_rows"_a.none(),
      "dedup_supports"_a = true,
      "threads"_a = 0,
      "time_limit_sec"_a = 0.0,
      "Build the 3-colored bipartite CSS support graph in-process and return the graph payload.");
}
