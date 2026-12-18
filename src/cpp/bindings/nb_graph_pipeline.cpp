// nb_graph_pipeline.cpp
// Nanobind bridge for the combined graph-build + graph-automorphism pipeline
// used by the Python graph helper layer.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "../core/algebra/permutation_group.hpp"
#include "../core/algebra/deadline_clock.hpp"
#include "graph_nanobind_helpers.hpp"
#include "nb_aligned_array.hpp"
#include "nb_owned_array.hpp"
#include "../core/graph/graph_native_types.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using namespace graph_nanobind;

static void require_permutations(const std::vector<std::vector<int>> &generators, int degree) {
  if (degree < 0) {
    throw std::invalid_argument("degree must be nonnegative");
  }
  std::vector<std::uint8_t> seen;
  for (const auto &generator : generators) {
    if (!permutation::perm_is_valid(generator, degree, seen)) {
      throw std::invalid_argument("every generator must be a permutation of range(degree)");
    }
  }
}

using PermArray = nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<2>, nb::c_contig>;
using PackedBasisArray = nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<2>, nb::c_contig>;
using PivotArray = nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>, nb::c_contig>;

// One owned copy of an image-row array, validated as permutations of range(degree).
static std::vector<permutation::Perm> snapshot_permutations(const PermArray &rows, int degree) {
  if (degree < 0 || static_cast<std::size_t>(rows.shape(1)) != static_cast<std::size_t>(degree)) {
    throw std::invalid_argument("generator rows must have length degree");
  }
  std::vector<permutation::Perm> out(rows.shape(0));
  const std::size_t udeg = static_cast<std::size_t>(degree);
  const nb_aligned_array::AlignedConstPtr<std::int32_t> aligned_rows(rows.data(), out.size() * udeg);
  const std::int32_t *data = aligned_rows.data();
  for (std::size_t r = 0; r < out.size(); ++r) {
    out[r].assign(data + r * udeg, data + (r + 1U) * udeg);
  }
  require_permutations(out, degree);
  return out;
}

// Hand `values` (rows x cols) to NumPy without a copy; the capsule owns the buffer.
static nb::ndarray<nb::numpy, std::int32_t, nb::ndim<2>> owned_int32_rows(std::vector<std::int32_t> &&values,
                                                                          std::size_t rows, std::size_t cols) {
  return nb_owned_array::make_owned_matrix(std::move(values), rows, cols);
}

static nb::list perms_to_list(const std::vector<permutation::Perm> &perms) {
  nb::list out;
  for (const auto &perm : perms) {
    out.append(nb::cast(perm));
  }
  return out;
}

// Order of <generators>. A work, memory or time limit stops the chain;
// `capped` then marks `order` as the partial chain's lower bound and
// `timed_out` says the time limit stopped it.
static nb::dict run_permutation_group_order_impl(
    const std::vector<std::vector<int>> &generators,
    int degree,
    std::uint64_t max_work,
    std::uint64_t max_permutation_entries,
    double time_limit_sec) {
  require_permutations(generators, degree);
  std::string order = "1";
  bool capped = false;
  bool timed_out = false;
  std::uint64_t work = 0U;
  if (!generators.empty()) {
    nb::gil_scoped_release release;
    permutation_group::GroupBudget budget(max_work, max_permutation_entries, time_limit_sec);
    std::unique_ptr<permutation_group::StabChain> chain;
    try {
      chain = std::make_unique<permutation_group::StabChain>(degree, budget);
      chain->add_generators(generators, budget);
    } catch (const permutation_group::BudgetExceeded &ex) {
      capped = true;
      timed_out = ex.timed_out;
    }
    if (chain) {
      order = chain->order().str();
    }
    work = budget.work();
  }
  nb::dict out;
  out["order"] = order;
  out["capped"] = capped;
  out["timed_out"] = timed_out;
  out["work"] = work;
  return out;
}

// Elements of <generators> mapping the blocks {j, n+j, ...} onto blocks
// (`fix_blocks=false`) or fixing every block (`fix_blocks=true`).
static nb::dict run_block_stabilizer_impl(
    const PermArray &generator_rows,
    int degree,
    int n_blocks,
    bool fix_blocks,
    std::uint64_t max_nodes,
    std::uint64_t max_entries,
    double time_limit_sec) {
  const std::vector<permutation::Perm> generators = snapshot_permutations(generator_rows, degree);
  permutation_group::SubgroupResult result;
  std::string error;
  bool timed_out = false;
  {
    nb::gil_scoped_release release;
    permutation_group::GroupBudget budget(0U, max_entries, time_limit_sec);
    try {
      result = permutation_group::block_stabilizer(
          generators, degree, permutation_group::BlockSystem{n_blocks}, fix_blocks, budget, max_nodes);
    } catch (const permutation_group::BudgetExceeded &ex) {
      error = ex.what();
      timed_out = ex.timed_out;
    }
  }
  nb::dict out;
  if (!error.empty()) {
    out["status"] = timed_out ? "timeout" : "capped";
    out["message"] = error;
    return out;
  }
  out["status"] = "ok";
  out["generators"] = perms_to_list(result.generators);
  out["order"] = result.order.str();
  out["group_order"] = result.group_order.str();
  out["method"] = result.method;
  out["nodes"] = result.nodes;
  return out;
}

// Elements of <generators> preserving the GF(2) rowspace of the RREF basis
// `(packed_basis, pivots)`.
static nb::dict run_rowspace_stabilizer_impl(
    const PermArray &generator_rows,
    int degree,
    const PackedBasisArray &packed_basis,
    const PivotArray &pivot_cols,
    std::uint64_t max_nodes,
    std::uint64_t max_entries,
    double time_limit_sec) {
  const std::vector<permutation::Perm> generators = snapshot_permutations(generator_rows, degree);
  const std::size_t rank = static_cast<std::size_t>(packed_basis.shape(0));
  const std::size_t words_per_row = static_cast<std::size_t>(packed_basis.shape(1));
  if (static_cast<std::size_t>(pivot_cols.shape(0)) != rank) {
    throw std::invalid_argument("pivots length must match packed_basis row count");
  }
  const nb_aligned_array::AlignedConstPtr<std::int32_t> aligned_pivots(pivot_cols.data(), rank);
  const std::vector<int> pivots(aligned_pivots.data(), aligned_pivots.data() + rank);
  std::vector<std::uint64_t> basis_copy(rank * words_per_row);
  if (!basis_copy.empty()) {
    std::memcpy(basis_copy.data(), packed_basis.data(), basis_copy.size() * sizeof(std::uint64_t));
  }
  permutation_group::SubgroupResult result;
  std::string error;
  bool timed_out = false;
  {
    nb::gil_scoped_release release;
    permutation_group::GroupBudget budget(0U, max_entries, time_limit_sec);
    try {
      result = permutation_group::rowspace_stabilizer(
          generators, degree, basis_copy.data(), rank, words_per_row, pivots, budget, max_nodes);
    } catch (const permutation_group::BudgetExceeded &ex) {
      error = ex.what();
      timed_out = ex.timed_out;
    }
  }
  nb::dict out;
  if (!error.empty()) {
    out["status"] = timed_out ? "timeout" : "capped";
    out["message"] = error;
    return out;
  }
  out["status"] = "ok";
  out["generators"] = perms_to_list(result.generators);
  out["order"] = result.order.str();
  out["group_order"] = result.group_order.str();
  out["method"] = result.method;
  out["nodes"] = result.nodes;
  return out;
}

// The lexicographically first generating set of <generators>
// (permutation_group::lex_first_generators). A work, memory or time limit
// stops the search: `status` is then "capped" or "timeout".
static nb::dict run_lex_first_generators_impl(
    const PermArray &generator_rows,
    int degree,
    std::uint64_t max_work,
    std::uint64_t max_entries,
    double time_limit_sec) {
  const std::vector<permutation::Perm> generators = snapshot_permutations(generator_rows, degree);
  std::vector<permutation::Perm> chosen;
  std::string error;
  bool timed_out = false;
  std::uint64_t work = 0U;
  {
    nb::gil_scoped_release release;
    permutation_group::GroupBudget budget(max_work, max_entries, time_limit_sec);
    try {
      chosen = permutation_group::lex_first_generators(generators, degree, budget);
    } catch (const permutation_group::BudgetExceeded &ex) {
      error = ex.what();
      timed_out = ex.timed_out;
    }
    work = budget.work();
  }
  nb::dict out;
  out["work"] = work;
  if (!error.empty()) {
    out["status"] = timed_out ? "timeout" : "capped";
    out["message"] = error;
    return out;
  }
  out["status"] = "ok";
  out["generators"] = perms_to_list(chosen);
  return out;
}

// Conjugacy classes of the involutive qubit permutations of a local Clifford
// group on 3n axis points (point a*n+q is axis a of qubit q) under the image
// of its axis-uniform subgroup; one lifted automorphism per class.
static nb::dict run_involution_classes_impl(
    const PermArray &generator_rows,
    int n_qubits,
    std::uint64_t max_nodes,
    std::uint64_t max_entries,
    double time_limit_sec) {
  if (n_qubits < 0 || n_qubits > std::numeric_limits<int>::max() / 3) {
    throw std::invalid_argument("n_qubits must be non-negative and fit in 3 * n_qubits");
  }
  const std::vector<permutation::Perm> generators = snapshot_permutations(generator_rows, 3 * n_qubits);
  permutation_group::InvolutionClassResult result;
  {
    nb::gil_scoped_release release;
    permutation_group::GroupBudget budget(0U, max_entries, time_limit_sec);
    try {
      result = permutation_group::involution_classes(generators, n_qubits, budget, max_nodes);
    } catch (const permutation_group::BudgetExceeded &ex) {
      result = permutation_group::InvolutionClassResult{};
      result.stop_reason = ex.what();
      result.timed_out = ex.timed_out;
      result.peak_entries = budget.peak_entries();
    }
  }
  const auto width = static_cast<std::size_t>(3 * n_qubits);
  const std::size_t rows = width > 0U ? result.representatives.size() / width : 0U;
  const std::size_t conjugator_rows = width > 0U ? result.conjugators.size() / width : 0U;
  nb::dict out;
  out["status"] = result.complete ? "ok" : (result.timed_out ? "timeout" : "capped");
  out["message"] = result.stop_reason;
  // The rows go to NumPy without a copy; their storage was charged to the budget.
  out["representatives"] = owned_int32_rows(std::move(result.representatives), rows, width);
  out["class_sizes"] = nb::cast(result.class_sizes);
  out["conjugators"] = owned_int32_rows(std::move(result.conjugators), conjugator_rows, width);
  out["group_order"] = result.group_order.str();
  out["qubit_group_order"] = result.qubit_group_order.str();
  out["conjugating_order"] = result.conjugating_order.str();
  out["conjugating_is_group"] = result.conjugating_is_group;
  out["sylow_order"] = result.sylow_order.str();
  out["sylow_classes"] = result.sylow_classes;
  out["conjugacy_tests"] = result.conjugacy_tests;
  out["cosets"] = result.cosets;
  out["nodes"] = result.nodes;
  out["peak_entries"] = result.peak_entries;
  return out;
}

static nb::dict run_group_intersection_impl(
    const PermArray &left_rows,
    const PermArray &right_rows,
    int degree,
    std::uint64_t max_nodes,
    std::uint64_t max_entries,
    double time_limit_sec) {
  const std::vector<permutation::Perm> left = snapshot_permutations(left_rows, degree);
  const std::vector<permutation::Perm> right = snapshot_permutations(right_rows, degree);
  permutation_group::IntersectionResult result;
  std::string error;
  bool timed_out = false;
  {
    nb::gil_scoped_release release;
    permutation_group::GroupBudget budget(0U, max_entries, time_limit_sec);
    try {
      result = permutation_group::intersect_groups(left, right, degree, budget, max_nodes);
    } catch (const permutation_group::BudgetExceeded &ex) {
      error = ex.what();
      timed_out = ex.timed_out;
    }
  }
  nb::dict out;
  if (!error.empty()) {
    out["status"] = timed_out ? "timeout" : "capped";
    out["message"] = error;
    return out;
  }
  out["status"] = "ok";
  out["generators"] = perms_to_list(result.generators);
  out["order"] = result.order.str();
  out["method"] = result.method;
  out["left_in_right"] = result.left_in_right;
  out["right_in_left"] = result.right_in_left;
  out["left_order"] = result.left_order;
  out["right_order"] = result.right_order;
  out["nodes"] = result.nodes;
  return out;
}

static nb::dict graph_summary_to_dict(const GraphData &g, double graph_build_sec) {
  nb::dict graph;
  populate_graph_summary_fields(graph, g, graph_build_sec);
  return graph;
}

static nb::dict finish_graph_pipeline(const TimedGraphBuild &built,
                                      const std::string &backend,
                                      const std::string &mode,
                                      int max_generators,
                                      const GraphBuildClock &clock) {
  const GraphData &g = built.graph;
  const auto aut_started = autkit_clock::Clock::now();
  const GraphAutResult aut =
      run_graph_aut_serialized(g, backend, mode, std::max(0, max_generators), clock);
  const auto aut_finished = autkit_clock::Clock::now();

  const double graph_build_sec = built.elapsed_sec;
  const double graph_aut_sec =
      std::chrono::duration<double>(aut_finished - aut_started).count();

  nb::dict out;
  out["binding_transport"] = "nanobind";
  out["graph_build_sec"] = graph_build_sec;
  out["graph_aut_sec"] = graph_aut_sec;
  out["graph_total_sec"] = graph_build_sec + graph_aut_sec;
  out["graph"] = graph_summary_to_dict(g, graph_build_sec);
  fill_graph_aut_result(out, aut);
  return out;
}

static nb::dict run_graph_pipeline_impl(
    const BinMatrixArray &checks,
    const nb::object &support_rows_obj,
    bool include_check_nodes,
    bool include_support_nodes,
    int max_support_nodes,
    bool dedup_supports,
    const std::string &constraint_group,
    const std::string &backend,
    const std::string &mode,
    int max_generators,
    int threads,
    double time_limit_sec) {
  const GraphBuildClock clock(time_limit_sec);
  TimedGraphBuild built;
  try {
    built = build_graph_from_arrays(
        checks,
        support_rows_obj,
        include_check_nodes,
        include_support_nodes,
        max_support_nodes,
        dedup_supports,
        constraint_group,
        threads,
        clock);
  } catch (const GraphBuildTimeout &ex) {
    return graph_timeout_payload(ex.what());
  }
  return finish_graph_pipeline(built, backend, mode, max_generators, clock);
}

static nb::dict run_css_support_graph_pipeline_impl(
    int cols,
    const nb::object &x_support_rows_obj,
    const nb::object &z_support_rows_obj,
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
  TimedGraphBuild built;
  try {
    built = build_css_support_graph_from_arrays(
        static_cast<std::size_t>(cols),
        x_support_rows_obj,
        z_support_rows_obj,
        dedup_supports,
        threads,
        clock);
  } catch (const GraphBuildTimeout &ex) {
    return graph_timeout_payload(ex.what());
  }
  return finish_graph_pipeline(built, backend, mode, max_generators, clock);
}

NB_MODULE(_graph_pipeline_native, m) {
  m.doc() = "Fused in-process nanobind bindings for Tanner or support-codeword graph build + nauty automorphism search.";
  m.def(
      "run_permutation_group_order",
      &run_permutation_group_order_impl,
      "generators"_a,
      "degree"_a,
      "max_work"_a,
      "max_permutation_entries"_a,
      "time_limit_sec"_a = 0.0,
      "Order of a permutation group from its stabilizer chain; a stopped chain gives a lower bound.");
  m.def(
      "run_block_stabilizer",
      &run_block_stabilizer_impl,
      "generators"_a.noconvert(),
      "degree"_a,
      "n_blocks"_a,
      "fix_blocks"_a,
      "max_nodes"_a,
      "max_entries"_a,
      "time_limit_sec"_a = 0.0,
      "Subgroup of a permutation group preserving (or fixing) the blocks {j, n+j, ...}.");
  m.def(
      "run_rowspace_stabilizer",
      &run_rowspace_stabilizer_impl,
      "generators"_a.noconvert(),
      "degree"_a,
      "packed_basis"_a.noconvert(),
      "pivots"_a.noconvert(),
      "max_nodes"_a,
      "max_entries"_a,
      "time_limit_sec"_a = 0.0,
      "Subgroup of a permutation group preserving the GF(2) rowspace of a packed RREF basis.");
  m.def(
      "run_lex_first_generators",
      &run_lex_first_generators_impl,
      "generators"_a.noconvert(),
      "degree"_a,
      "max_work"_a,
      "max_entries"_a,
      "time_limit_sec"_a = 0.0,
      "The lexicographically first generating set of a permutation group.");
  m.def(
      "run_involution_classes",
      &run_involution_classes_impl,
      "generators"_a.noconvert(),
      "n_qubits"_a,
      "max_nodes"_a,
      "max_entries"_a,
      "time_limit_sec"_a = 0.0,
      "Conjugacy classes of the involutive qubit permutations of a local Clifford group on 3n axis points.");
  m.def(
      "run_group_intersection",
      &run_group_intersection_impl,
      "left"_a.noconvert(),
      "right"_a.noconvert(),
      "degree"_a,
      "max_nodes"_a,
      "max_entries"_a,
      "time_limit_sec"_a = 0.0,
      "Exact intersection of two permutation groups given by generators.");
  m.def(
      "run_graph_pipeline",
      &run_graph_pipeline_impl,
      "checks"_a.noconvert(),
      "support_rows"_a.none(),
      "include_check_nodes"_a,
      "include_support_nodes"_a,
      "max_support_nodes"_a,
      "dedup_supports"_a,
      "constraint_group"_a,
      "backend"_a,
      "mode"_a,
      "max_generators"_a,
      "threads"_a,
      "time_limit_sec"_a = 0.0,
      "Build the Tanner or support-codeword graph and run nauty in one native call, without materializing graph edges/colors in Python.");
  m.def(
      "run_css_support_graph_pipeline",
      &run_css_support_graph_pipeline_impl,
      "cols"_a,
      "x_support_rows"_a.none(),
      "z_support_rows"_a.none(),
      "dedup_supports"_a = true,
      "backend"_a = "nauty",
      "mode"_a = "traces",
      "max_generators"_a = 256,
      "threads"_a = 0,
      "time_limit_sec"_a = 0.0,
      "Build the 3-colored bipartite CSS support graph and run nauty/Traces in one native call.");
}
