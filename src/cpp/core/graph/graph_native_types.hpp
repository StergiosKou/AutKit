// graph_native_types.hpp
// Shared lightweight POD types used by the native graph helpers and their
// nanobind shims to keep cross-file graph schemas consistent.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../algebra/checked_math.hpp"
#include "../algebra/deadline_clock.hpp"

// Most undirected edges a graph may have: nauty stores 2 * edges int-indexed
// adjacency entries.
inline constexpr std::uint64_t kMaxGraphEdges = static_cast<std::uint64_t>(2147483647 / 2);

using GraphRow = std::vector<std::uint8_t>;
using GraphMatrix = std::vector<GraphRow>;
// Ascending column indices of each nonzero support row.
using SupportLists = std::vector<std::vector<int>>;

inline std::uint64_t edge_key(int a, int b) {
  const std::uint32_t ua = static_cast<std::uint32_t>(a);
  const std::uint32_t ub = static_cast<std::uint32_t>(b);
  return (static_cast<std::uint64_t>(ua) << 32U) | static_cast<std::uint64_t>(ub);
}

struct GraphData {
  int n_vertices = 0;
  std::vector<int> colors;
  std::vector<std::pair<int, int>> edges;
  int n_variable_nodes = 0;
  int n_check_nodes = 0;
  int n_support_nodes = 0;
  int n_constraint_nodes = 0;
  double edge_density = 0.0;
  double avg_degree = 0.0;
  int max_degree = 0;
  bool used_parallel_edge_build = false;
  int omp_threads_used = 1;
  std::string recommended_nauty_mode = "nauty-traces";
  std::string constraint_group = "none";
  // Class-atomic support cap reporting: true when the lowest weight class
  // alone exceeded max_support_nodes and was kept whole anyway; the list
  // records whole weight classes dropped to honor the cap.
  bool support_cap_bypassed = false;
  std::vector<int> dropped_support_weight_classes;
};

struct GraphAutResult {
  bool ok = false;
  std::string status = "error";
  std::string message;
  std::string backend;
  std::string method;
  std::string order = "0";
  bool order_is_approx = false;
  int n_vertices = 0;
  int n_edges = 0;
  std::vector<std::vector<int>> generators;
  int generators_rejected = 0;
  bool generators_validated = false;
};

// Thrown when graph conversion or construction passes the call deadline.
struct GraphBuildTimeout : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The call deadline of one graph build and its automorphism search; a nonpositive limit never expires.
class GraphBuildClock {
 public:
  explicit GraphBuildClock(double limit_sec = 0.0)
      : timed_(std::isfinite(limit_sec) && limit_sec > 0.0),
        deadline_(checked_math::clock_deadline_or_max(limit_sec)) {}

  bool timed() const { return timed_; }
  autkit_clock::Clock::time_point deadline() const { return deadline_; }
  bool expired() const { return timed_ && autkit_clock::Clock::now() >= deadline_; }

  void check() const {
    if (expired()) {
      throw GraphBuildTimeout("graph construction reached the call deadline");
    }
  }

  // Checks the clock when `index` is a multiple of the polling interval.
  void poll(std::size_t index) const {
    if (timed_ && (index & kPollMask) == 0U) {
      check();
    }
  }

 private:
  static constexpr std::size_t kPollMask = (std::size_t{1} << 12U) - 1U;
  bool timed_;
  autkit_clock::Clock::time_point deadline_;
};

GraphData build_graph_native(
    const GraphMatrix &checks,
    std::size_t n_columns,
    SupportLists supports,
    bool include_check_nodes,
    bool include_support_nodes,
    int max_support_nodes,
    bool dedup_supports,
    const std::string &constraint_group_raw,
    int threads,
    const GraphBuildClock &clock = GraphBuildClock());

GraphData build_css_support_graph_native(
    std::size_t n_columns,
    SupportLists x_supports,
    SupportLists z_supports,
    bool dedup_supports,
    int threads,
    const GraphBuildClock &clock = GraphBuildClock());

// Status "timeout" once the clock's deadline passes: a clock already past it searches nothing, and a timed dense
// nauty search stops at it (nauty's kill request, set by a timer thread). A Traces search is never cut: it runs to its
// end, and its caller reads the clock when it returns. An untimed search runs to its end and starts no thread.
GraphAutResult run_graph_aut_core(
    const GraphData &g,
    const std::string &backend,
    const std::string &mode,
    int max_generators,
    const GraphBuildClock &clock = GraphBuildClock());

int graph_aut_cli_main(int argc, char **argv);
