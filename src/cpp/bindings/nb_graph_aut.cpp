// nb_graph_aut.cpp
// Nanobind bridge for the graph-automorphism runners.

#include <string>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;
using namespace nb::literals;

#include "graph_nanobind_helpers.hpp"
#include "../core/algebra/deadline_clock.hpp"

using EdgeArray = nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ColorArray = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A C-contiguous int32 array can still start off an int32 boundary (a view
// at a byte offset); reading it through `const std::int32_t *` is undefined.
static const std::int32_t *aligned_int32_data(const std::int32_t *data, const char *name) {
  if (reinterpret_cast<std::uintptr_t>(data) % alignof(std::int32_t) != 0U) {
    throw nb::type_error((std::string(name) + " must be an aligned int32 array").c_str());
  }
  return data;
}

static nb::dict run_graph_aut_impl(int n_vertices,
                                   const EdgeArray &edges,
                                   const ColorArray &colors,
                                   const std::string &backend,
                                   const std::string &mode,
                                   int max_generators,
                                   double time_limit_sec) {
  const GraphBuildClock clock(time_limit_sec);
  if (n_vertices < 0) {
    throw std::invalid_argument("n_vertices must be non-negative");
  }
  GraphData g;
  g.n_vertices = n_vertices;
  if (static_cast<long long>(colors.shape(0)) != static_cast<long long>(g.n_vertices)) {
    throw std::runtime_error("colors length mismatch");
  }
  if (edges.shape(1) != 2) {
    throw std::invalid_argument("edge must be a length-2 sequence");
  }
  const std::int32_t *color_data = aligned_int32_data(colors.data(), "colors");
  const std::int32_t *edge_data = aligned_int32_data(edges.data(), "edges");
  const std::size_t color_count = colors.shape(0);
  const std::size_t edge_count = edges.shape(0);
  try {
    nb::gil_scoped_release release;
    g.colors.assign(color_data, color_data + color_count);
    g.edges.reserve(edge_count);
    for (std::size_t i = 0; i < edge_count; ++i) {
      if ((i & 1023U) == 0U) {
        clock.check();
      }
      int a = edge_data[2 * i];
      int b = edge_data[2 * i + 1];
      if (a < 0 || b < 0 || a >= g.n_vertices || b >= g.n_vertices || a == b) {
        throw std::invalid_argument("graph edge endpoint is out of range or a self-loop");
      }
      if (a > b) {
        std::swap(a, b);
      }
      g.edges.emplace_back(a, b);
    }
    clock.check();
    std::sort(g.edges.begin(), g.edges.end());
    g.edges.erase(std::unique(g.edges.begin(), g.edges.end()), g.edges.end());
  } catch (const GraphBuildTimeout &ex) {
    return graph_nanobind::graph_timeout_payload(ex.what());
  }
  const GraphAutResult result = graph_nanobind::run_graph_aut_serialized(
      g, backend, mode, std::max(0, max_generators), clock);
  nb::dict out;
  out["binding_transport"] = "nanobind";
  graph_nanobind::fill_graph_aut_result(out, result);
  return out;
}

static nb::dict run_css_support_graph_aut_impl(
    int cols,
    const nb::object &x_support_rows,
    const nb::object &z_support_rows,
    bool dedup_supports,
    const std::string &backend,
    const std::string &mode,
    int max_generators,
    int threads,
    double time_limit_sec) {
  if (cols < 0) {
    throw std::invalid_argument("cols must be non-negative");
  }
  const GraphBuildClock clock(time_limit_sec);
  graph_nanobind::TimedGraphBuild built;
  try {
    built = graph_nanobind::build_css_support_graph_from_arrays(
        static_cast<std::size_t>(cols),
        x_support_rows,
        z_support_rows,
        dedup_supports,
        threads,
        clock);
  } catch (const GraphBuildTimeout &ex) {
    return graph_nanobind::graph_timeout_payload(ex.what());
  }
  const auto aut_started = autkit_clock::Clock::now();
  const GraphAutResult result = graph_nanobind::run_graph_aut_serialized(
      built.graph, backend, mode, std::max(0, max_generators), clock);
  const double graph_aut_sec =
      std::chrono::duration<double>(
          autkit_clock::Clock::now() - aut_started)
          .count();
  nb::dict out;
  out["binding_transport"] = "nanobind";
  out["graph_build_sec"] = built.elapsed_sec;
  out["graph_aut_sec"] = graph_aut_sec;
  out["graph_total_sec"] = built.elapsed_sec + graph_aut_sec;
  out["n_variable_nodes"] = built.graph.n_variable_nodes;
  out["n_x_support_nodes"] = built.graph.n_check_nodes;
  out["n_z_support_nodes"] = built.graph.n_support_nodes;
  graph_nanobind::fill_graph_aut_result(out, result);
  return out;
}

NB_MODULE(_graph_aut_native, m) {
  m.doc() = "In-process nanobind bindings for nauty graph automorphism helpers.";
  m.def(
      "run_graph_automorphism",
      &run_graph_aut_impl,
      "n_vertices"_a,
      "edges"_a.noconvert(),
      "colors"_a.noconvert(),
      "backend"_a,
      "mode"_a,
      "max_generators"_a,
      "time_limit_sec"_a = 0.0,
      "Run nauty graph automorphism search directly in-process and return the JSON payload.");
  m.def(
      "run_css_support_graph_automorphism",
      &run_css_support_graph_aut_impl,
      "cols"_a,
      "x_support_rows"_a.none(),
      "z_support_rows"_a.none(),
      "dedup_supports"_a = true,
      "backend"_a = "nauty",
      "mode"_a = "traces",
      "max_generators"_a = 256,
      "threads"_a = 0,
      "time_limit_sec"_a = 0.0,
      "Build a 3-colored bipartite CSS support graph (X supports color 1, Z supports color 2) and run nauty/Traces in one call.");
}
