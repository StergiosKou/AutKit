// graph_build.cpp
// Native Tanner and support-codeword graph construction helpers shared by the graph
// automorphism backends and Python graph-build bindings.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "../io/text.hpp"
#include "../parallel/omp_threads.hpp"
#include "graph_native_types.hpp"

using Row = GraphRow;
using Matrix = GraphMatrix;

struct SupportPtrHash {
  std::size_t operator()(const std::vector<int> *supp) const noexcept {
    std::uint64_t h = 1469598103934665603ULL;
    for (const int v : *supp) {
      h = (h ^ static_cast<std::uint32_t>(v)) * 1099511628211ULL;
    }
    return static_cast<std::size_t>(h);
  }
};

struct SupportPtrEqual {
  bool operator()(const std::vector<int> *a, const std::vector<int> *b) const noexcept { return *a == *b; }
};

// Keep the first occurrence of each nonempty support, in input order.
static std::vector<std::vector<int>> dedup_support_lists(std::vector<std::vector<int>> in,
                                                         const GraphBuildClock &clock) {
  std::vector<char> keep(in.size(), 0);
  {
    std::unordered_set<const std::vector<int> *, SupportPtrHash, SupportPtrEqual> seen;
    seen.reserve(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
      clock.poll(i);
      keep[i] = static_cast<char>(!in[i].empty() && seen.insert(&in[i]).second);
    }
  }
  std::size_t kept = 0;
  for (std::size_t i = 0; i < in.size(); ++i) {
    if (keep[i] != 0) {
      if (kept != i) {
        in[kept] = std::move(in[i]);
      }
      ++kept;
    }
  }
  in.resize(kept);
  return in;
}

// Cap support nodes by dropping whole heaviest weight classes (support size =
// codeword weight). A truncated class is not permutation-invariant and would
// silently change the graph's automorphism group, so classes are kept
// lowest-weight-first while they fit and the lowest class is always kept
// whole even if it alone exceeds the cap (reported via cap_bypassed).
static std::vector<std::vector<int>> cap_supports_class_atomic(
    std::vector<std::vector<int>> supports,
    int max_support_nodes,
    bool &cap_bypassed,
    std::vector<int> &dropped_weight_classes) {
  cap_bypassed = false;
  dropped_weight_classes.clear();
  if (max_support_nodes <= 0 || static_cast<int>(supports.size()) <= max_support_nodes) {
    return supports;
  }
  std::map<int, std::vector<std::vector<int>>> by_weight;
  for (auto &supp : supports) {
    by_weight[static_cast<int>(supp.size())].push_back(std::move(supp));
  }
  std::vector<std::vector<int>> kept;
  kept.reserve(static_cast<std::size_t>(max_support_nodes));
  bool dropping = false;
  for (auto &entry : by_weight) {
    if (dropping) {
      dropped_weight_classes.push_back(entry.first);
      continue;
    }
    if (!kept.empty() &&
        kept.size() + entry.second.size() > static_cast<std::size_t>(max_support_nodes)) {
      dropping = true;
      dropped_weight_classes.push_back(entry.first);
      continue;
    }
    for (auto &supp : entry.second) {
      kept.push_back(std::move(supp));
    }
  }
  cap_bypassed = static_cast<int>(kept.size()) > max_support_nodes;
  return kept;
}

static std::pair<int, int> edge_from_key(std::uint64_t k) {
  const int a = static_cast<int>(static_cast<std::uint32_t>(k >> 32U));
  const int b = static_cast<int>(static_cast<std::uint32_t>(k & 0xffffffffULL));
  return {a, b};
}

// Sorts `keys` in fixed-size runs merged pairwise, checking the deadline
// between runs and merges. The result equals one std::sort of the keys.
static void sort_keys_with_deadline(std::vector<std::uint64_t> &keys, const GraphBuildClock &clock) {
  constexpr std::size_t kRun = std::size_t{1} << 18U;
  const std::size_t size = keys.size();
  for (std::size_t begin = 0U; begin < size; begin += kRun) {
    clock.check();
    std::sort(keys.begin() + static_cast<std::ptrdiff_t>(begin),
              keys.begin() + static_cast<std::ptrdiff_t>(std::min(size, begin + kRun)));
  }
  for (std::size_t width = kRun; width < size; width *= 2U) {
    for (std::size_t begin = 0U; begin + width < size; begin += 2U * width) {
      clock.check();
      std::inplace_merge(keys.begin() + static_cast<std::ptrdiff_t>(begin),
                         keys.begin() + static_cast<std::ptrdiff_t>(begin + width),
                         keys.begin() + static_cast<std::ptrdiff_t>(std::min(size, begin + 2U * width)));
    }
  }
}

static void finalize_graph_metadata(GraphData &g) {
  const int n = std::max(0, g.n_vertices);
  if (n <= 0) {
    g.edge_density = 0.0;
    g.avg_degree = 0.0;
    g.max_degree = 0;
    g.omp_threads_used = std::max(1, g.omp_threads_used);
    return;
  }
  const std::size_t m = g.edges.size();
  g.avg_degree =
      (n > 0) ? (2.0 * static_cast<double>(m) / static_cast<double>(n)) : 0.0;
  const double denom =
      static_cast<double>(n) * static_cast<double>(std::max(0, n - 1));
  g.edge_density =
      (denom > 0.0) ? (2.0 * static_cast<double>(m) / denom) : 0.0;
  std::vector<int> degrees(static_cast<std::size_t>(n), 0);
  for (const auto &e : g.edges) {
    ++degrees[static_cast<std::size_t>(e.first)];
    ++degrees[static_cast<std::size_t>(e.second)];
  }
  g.max_degree =
      degrees.empty() ? 0 : *std::max_element(degrees.begin(), degrees.end());
  g.omp_threads_used = std::max(1, g.omp_threads_used);
}

template <class WriteItem>
static GraphData materialize_and_finalize_edges(
    GraphData out,
    std::vector<std::uint64_t> &ekeys,
    std::size_t item_count,
    int threads,
    const GraphBuildClock &clock,
    WriteItem &&write_item) {
  const int max_threads = native_parallel::resolve_omp_threads(threads);
#if !defined(_OPENMP)
  (void)max_threads;
#endif
  out.used_parallel_edge_build = false;
  out.omp_threads_used = 1;
#if defined(_OPENMP)
  const std::size_t edge_count = ekeys.size();
  const int team_cap = max_threads > 1
      ? static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(max_threads), item_count))
      : 1;
  if (edge_count >= 32768U && team_cap > 1 && !omp_in_parallel()) {
    int team = 1;
    // An exception cannot leave the parallel region: workers stop at the
    // first expired poll and the build throws after the region.
    std::atomic<bool> expired{false};
#pragma omp parallel num_threads(team_cap)
    {
      if (omp_get_thread_num() == 0) {
        team = omp_get_num_threads();
      }
#pragma omp for schedule(static)
      for (long long item = 0; item < static_cast<long long>(item_count); ++item) {
        if (expired.load(std::memory_order_relaxed)) {
          continue;
        }
        if ((static_cast<std::size_t>(item) & 255U) == 0U && clock.expired()) {
          expired.store(true, std::memory_order_relaxed);
          continue;
        }
        write_item(static_cast<std::size_t>(item));
      }
    }
    if (expired.load(std::memory_order_relaxed)) {
      clock.check();
    }
    out.used_parallel_edge_build = true;
    out.omp_threads_used = team;
  } else
#endif
  {
    for (std::size_t item = 0U; item < item_count; ++item) {
      clock.poll(item);
      write_item(item);
    }
  }

  // Deduplicate after sorting in case a caller passed duplicate column indices
  // in a support row, so dense nauty and sparse Traces see identical simple graphs.
  sort_keys_with_deadline(ekeys, clock);
  ekeys.erase(std::unique(ekeys.begin(), ekeys.end()), ekeys.end());
  out.edges.reserve(ekeys.size());
  for (std::size_t i = 0U; i < ekeys.size(); ++i) {
    clock.poll(i);
    out.edges.push_back(edge_from_key(ekeys[i]));
  }
  clock.check();
  finalize_graph_metadata(out);
  return out;
}

static std::string normalize_constraint_group(const std::string &raw) {
  const std::string s = native_common::ascii_to_lower(raw);
  if (s == "none") {
    return "none";
  }
  if (s == "ii_pair_edges") {
    return "ii_pair_edges";
  }
  if (s == "ii_oriented_pair_edges") {
    return "ii_oriented_pair_edges";
  }
  if (s == "iii_wreath") {
    return "iii_wreath";
  }
  if (s == "iii_triplet_edges") {
    return "iii_triplet_edges";
  }
  throw std::runtime_error("unsupported constraint group: " + raw +
                           " (expected none, ii_pair_edges, ii_oriented_pair_edges, iii_wreath, or iii_triplet_edges)");
}

GraphData build_graph_native(
    const Matrix &checks,
    std::size_t n_columns,
    SupportLists supports,
    bool include_check_nodes,
    bool include_support_nodes,
    int max_support_nodes,
    bool dedup_supports,
    const std::string &constraint_group_raw,
    int threads,
    const GraphBuildClock &clock) {
  clock.check();
  (void)native_parallel::resolve_omp_threads(threads);
  GraphData out;
  const auto max_int =
      static_cast<std::size_t>(std::numeric_limits<int>::max() - 2);
  if (checks.size() > max_int || n_columns > max_int) {
    throw std::length_error(
        "binary matrix dimensions exceed the supported signed-int range");
  }
  const int m = static_cast<int>(checks.size());
  const int n = static_cast<int>(n_columns);
  const std::string constraint_group = normalize_constraint_group(constraint_group_raw);
  out.constraint_group = constraint_group;
  if (n == 0) {
    return out;
  }
  // ii_oriented_pair_edges joins each qubit's X and Z columns like ii_pair_edges and gives the Z columns a colour
  // of their own, so no automorphism exchanges a qubit's X and Z: the column action is p (+) p.
  const bool orient_pairs = (constraint_group == "ii_oriented_pair_edges");
  const bool use_ii_pair_edges = (constraint_group == "ii_pair_edges") || orient_pairs;
  const bool use_iii_wreath = (constraint_group == "iii_wreath");
  const bool use_iii_triplet_edges = (constraint_group == "iii_triplet_edges");
  const bool use_iii_threeblock = (use_iii_wreath || use_iii_triplet_edges);
  if (use_iii_threeblock && (n % 3 != 0)) {
    throw std::runtime_error("constraint group " + constraint_group +
                             " requires n_variables divisible by 3, got " + std::to_string(n));
  }
  if (use_ii_pair_edges && (n % 2 != 0)) {
    throw std::runtime_error("constraint group " + constraint_group +
                             " requires n_variables divisible by 2, got " + std::to_string(n));
  }
  const int n_qubits = use_iii_threeblock ? (n / 3) : (use_ii_pair_edges ? (n / 2) : 0);

  out.n_variable_nodes = n;
  out.n_check_nodes = include_check_nodes ? m : 0;
  if (static_cast<std::size_t>(out.n_check_nodes) > max_int - static_cast<std::size_t>(n)) {
    throw std::length_error("Tanner graph vertex count exceeds the supported signed-int range");
  }
  const int check_base = n;
  int cur = check_base + out.n_check_nodes;

  if (!include_support_nodes) {
    supports.clear();
  }
  if (!supports.empty()) {
    if (dedup_supports) {
      supports = dedup_support_lists(std::move(supports), clock);
    }
    // max_support_nodes<=0 means no cap; a positive cap drops whole heaviest
    // weight classes (class-atomic).
    supports = cap_supports_class_atomic(std::move(supports),
                                         max_support_nodes,
                                         out.support_cap_bypassed,
                                         out.dropped_support_weight_classes);
  }
  const int constraint_nodes = use_iii_wreath ? n_qubits : 0;
  if (supports.size() > max_int - static_cast<std::size_t>(cur) ||
      static_cast<std::size_t>(constraint_nodes) > max_int - static_cast<std::size_t>(cur) - supports.size()) {
    throw std::length_error("Tanner graph vertex count exceeds the supported signed-int range");
  }
  out.n_support_nodes = static_cast<int>(supports.size());
  const int support_base = cur;
  cur += out.n_support_nodes;
  out.n_constraint_nodes = constraint_nodes;
  const int constraint_base = cur;
  cur += out.n_constraint_nodes;
  out.n_vertices = cur;
  // Variable nodes keep color 0 (the Z columns color 4 under oriented pairs).
  out.colors.assign(static_cast<std::size_t>(out.n_vertices), 0);
  if (orient_pairs) {
    std::fill_n(out.colors.begin() + n_qubits, n_qubits, 4);
  }
  std::fill_n(out.colors.begin() + check_base, out.n_check_nodes, 1);
  std::fill_n(out.colors.begin() + support_base, out.n_support_nodes, 2);
  std::fill_n(out.colors.begin() + constraint_base, out.n_constraint_nodes, 3);

  // One emitter for every edge source. Items are laid out as check rows,
  // support codewords, then one item per qubit of the constraint group; a
  // counting pass sizes each item's slice, so the serial and parallel writes
  // fill the same exact buffer.
  const std::size_t check_items = include_check_nodes ? static_cast<std::size_t>(m) : 0U;
  for (std::size_t item = 0U; item < check_items; ++item) {
    if (checks[item].size() != static_cast<std::size_t>(n)) {
      throw std::invalid_argument("check row width does not match n_columns");
    }
  }
  const std::size_t support_items = supports.size();
  for (const auto &supp : supports) {
    for (int j : supp) {
      if (j < 0 || j >= n) {
        throw std::invalid_argument("support column index out of range");
      }
    }
  }
  const std::size_t qubit_items =
      (use_iii_threeblock || use_ii_pair_edges) ? static_cast<std::size_t>(n_qubits) : 0U;
  const std::size_t item_count = check_items + support_items + qubit_items;
  const auto emit_item_edges = [&](std::size_t item, auto &&emit) {
    const auto emit_pair = [&](int u, int v) { emit(edge_key(std::min(u, v), std::max(u, v))); };
    if (item < check_items) {
      const int cnode = check_base + static_cast<int>(item);
      const Row &row = checks[item];
      for (int j = 0; j < n; ++j) {
        if (row[static_cast<std::size_t>(j)] != 0U) {
          emit_pair(j, cnode);
        }
      }
      return;
    }
    item -= check_items;
    if (item < support_items) {
      const int snode = support_base + static_cast<int>(item);
      for (int j : supports[item]) {
        emit_pair(j, snode);
      }
      return;
    }
    const int i = static_cast<int>(item - support_items);
    const int v0 = i;
    const int v1 = n_qubits + i;
    const int v2 = 2 * n_qubits + i;
    if (use_iii_wreath) {
      const int cnode = constraint_base + i;
      emit_pair(v0, cnode);
      emit_pair(v1, cnode);
      emit_pair(v2, cnode);
    } else if (use_iii_triplet_edges) {
      emit_pair(v0, v1);
      emit_pair(v0, v2);
      emit_pair(v1, v2);
    } else {
      emit_pair(v0, v1);
    }
  };

  std::vector<std::size_t> item_offsets(item_count + 1U, 0U);
  for (std::size_t item = 0U; item < item_count; ++item) {
    clock.poll(item);
    std::size_t count = 0U;
    emit_item_edges(item, [&count](std::uint64_t) { ++count; });
    item_offsets[item + 1U] = item_offsets[item] + count;
  }
  const std::size_t edge_count = item_offsets[item_count];
  if (edge_count > kMaxGraphEdges) {
    throw std::length_error("Tanner graph edge count exceeds kMaxGraphEdges");
  }
  std::vector<std::uint64_t> ekeys(edge_count, 0ULL);
  const auto write_item = [&](std::size_t item) {
    std::size_t write = item_offsets[item];
    emit_item_edges(item, [&](std::uint64_t key) { ekeys[write++] = key; });
  };
  return materialize_and_finalize_edges(
      std::move(out), ekeys, item_count, threads, clock, write_item);
}

GraphData build_css_support_graph_native(
    std::size_t n_columns,
    SupportLists x_supports,
    SupportLists z_supports,
    bool dedup_supports,
    int threads,
    const GraphBuildClock &clock) {
  clock.check();
  (void)native_parallel::resolve_omp_threads(threads);
  GraphData out;
  const auto max_int =
      static_cast<std::size_t>(std::numeric_limits<int>::max() - 2);
  if (n_columns > max_int) {
    throw std::length_error(
        "binary matrix dimensions exceed the supported signed-int range");
  }
  const int n = static_cast<int>(n_columns);
  out.constraint_group = "none";
  if (n == 0) {
    return out;
  }
  if (dedup_supports) {
    x_supports = dedup_support_lists(std::move(x_supports), clock);
    z_supports = dedup_support_lists(std::move(z_supports), clock);
  } else {
    auto strip_empty = [](SupportLists &lists) {
      lists.erase(
          std::remove_if(lists.begin(), lists.end(),
                         [](const std::vector<int> &s) { return s.empty(); }),
          lists.end());
    };
    strip_empty(x_supports);
    strip_empty(z_supports);
  }
  if (x_supports.size() > max_int - n_columns ||
      z_supports.size() > max_int - n_columns - x_supports.size()) {
    throw std::length_error(
        "CSS support graph vertex count exceeds the supported signed-int range");
  }
  const int n_x = static_cast<int>(x_supports.size());
  const int n_z = static_cast<int>(z_supports.size());
  out.n_variable_nodes = n;
  out.n_check_nodes = n_x;
  out.n_support_nodes = n_z;
  out.n_constraint_nodes = 0;
  out.n_vertices = n + n_x + n_z;
  out.colors.assign(static_cast<std::size_t>(out.n_vertices), 0);
  std::fill_n(out.colors.begin() + n, n_x, 1);
  std::fill_n(out.colors.begin() + n + n_x, n_z, 2);

  const std::size_t x_items = x_supports.size();
  const std::size_t z_items = z_supports.size();
  const std::size_t item_count = x_items + z_items;
  std::vector<std::size_t> item_offsets(item_count + 1U, 0U);
  for (std::size_t item = 0U; item < item_count; ++item) {
    clock.poll(item);
    const auto &supp =
        (item < x_items) ? x_supports[item] : z_supports[item - x_items];
    for (int col : supp) {
      if (col < 0 || col >= n) {
        throw std::invalid_argument("CSS support column index out of range");
      }
    }
    item_offsets[item + 1U] = item_offsets[item] + supp.size();
  }
  const std::size_t edge_count = item_offsets[item_count];
  if (edge_count > kMaxGraphEdges) {
    throw std::length_error(
        "CSS support graph edge count exceeds kMaxGraphEdges");
  }
  std::vector<std::uint64_t> ekeys(edge_count, 0ULL);
  const auto write_item = [&](std::size_t item) {
    std::size_t write = item_offsets[item];
    const int aux = n + static_cast<int>(item);
    const auto &supp =
        (item < x_items) ? x_supports[item] : z_supports[item - x_items];
    for (int col : supp) {
      ekeys[write++] = edge_key(col, aux);
    }
  };

  return materialize_and_finalize_edges(
      std::move(out), ekeys, item_count, threads, clock, write_item);
}
