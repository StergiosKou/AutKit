// css_logical_depth1.cpp
// Native depth-one CSS transversal-gate search behind the depth-one gate
// family.
// Ported from CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster, who
// licenses this code to autkit under the MIT License.

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../core/io/binary_io.hpp"
#include "../core/algebra/deadline_clock.hpp"
#include "../core/io/cli.hpp"
#include "../core/css_logical/css_logical_common.hpp"
#include "../core/css_logical/css_logical_supports.hpp"
#include "../core/io/json.hpp"
#include "../core/low_weight/threading.hpp"
#include "../core/io/caller_lifeline.hpp"

using IntRow = std::vector<long long>;
using IntMatrix = std::vector<IntRow>;
using native_common::json_escape;
using native_common::parse_ascii_i64;
using native_common::parse_ascii_int;

struct Config {
  std::string kl_path;
  std::string q_path;
  long long support_n = -1;
  long long support_t = -1;
  int N = 8;
  int threads = 0;
  bool profile = false;
  bool quiet = true;
  bool reference = false;
};

struct SearchProfile {
  bool found = false;
  IntRow solution_qvec;
  std::size_t nodes_popped = 0U;
  std::size_t states_enqueued = 0U;
  std::size_t max_queue = 0U;
  int threads_used = 1;
  double total_sec = 0.0;
};

// Element policy for this tool: signed 64-bit entries preserved exactly from
// the binary payload words. Text tokens use the shared strict full-token
// decimal parser. The reader mechanics are shared in binary_io.hpp.
static IntMatrix read_int_matrix(const std::string &path) {
  const auto decode_word = [](std::uint64_t raw) -> long long {
    return static_cast<long long>(static_cast<std::int64_t>(raw));
  };
  const auto parse_token = [](const std::string &t) -> long long {
    return static_cast<long long>(parse_ascii_i64(
        t,
        std::numeric_limits<long long>::min(),
        std::numeric_limits<long long>::max(),
        "integer matrix token"));
  };
  return native_common::read_int_matrix_file<IntMatrix, IntRow>(path, decode_word, parse_token);
}

// The validated Howell-form owner lives in css_logical_common.hpp and uses
// this translation unit's `std::vector<long long>` matrix representation.
using css_logical::get_howell_prefix;
namespace pow2 = css_logical::pow2;

static IntRow how_res_permuted(const IntMatrix &A,
                               const IntRow &b,
                               const std::vector<int> &ix,
                               IntMatrix &BA,
                               long long N) {
  if (b.empty()) {
    return IntRow();
  }
  const std::size_t m = ix.size();
  BA.resize(A.size() + 1U);
  BA[0].resize(m);
  for (std::size_t j = 0; j < m; ++j) {
    BA[0][j] = b[static_cast<std::size_t>(ix[j])];
  }
  for (std::size_t r = 0; r < A.size(); ++r) {
    BA[r + 1U].resize(m);
    for (std::size_t j = 0; j < m; ++j) {
      BA[r + 1U][j] = A[r][static_cast<std::size_t>(ix[j])];
    }
  }
  // The original elimination, kept independent of the word-level one.
  const IntMatrix HBA = get_howell_prefix(BA, N, m, 1U);
  if (HBA.empty()) {
    return IntRow(m, 0LL);
  }
  return HBA.front();
}

// The nonzero entries of `KL`, row by row, reduced modulo the power-of-two
// search modulus.
struct SparseRows {
  std::vector<std::size_t> start;
  std::vector<std::uint32_t> col;
  std::vector<std::uint64_t> val;

  std::size_t size() const { return start.empty() ? 0U : start.size() - 1U; }
};

static SparseRows sparse_rows(const IntMatrix &KL, std::uint64_t mask) {
  SparseRows rows;
  rows.start.assign(1U, 0U);
  for (const IntRow &row : KL) {
    for (std::size_t c = 0; c < row.size(); ++c) {
      const std::uint64_t v = static_cast<std::uint64_t>(row[c]) & mask;
      if (v != 0U) {
        rows.col.push_back(static_cast<std::uint32_t>(c));
        rows.val.push_back(v);
      }
    }
    rows.start.push_back(rows.col.size());
  }
  return rows;
}

// Scratch of `lexmin_residue`: a dense row-major work matrix in the permuted
// column order and the per-column buckets of rows by leading column.
template <typename W>
struct LexminScratch {
  std::vector<W> mat;
  std::vector<W> b;
  std::vector<std::size_t> pos;
  std::vector<int> head;
  std::vector<int> next;
};

// The residue `how_res_permuted` returns, computed without the full Howell
// form: the lexicographically least element of the coset `qvec + span(KL)`
// with the columns read in the order `ix` and entries in `[0, modulus)`.
// `modulus` is the power of two `mask + 1`, at most 2^(8 sizeof(W)).
//
// A Howell form reduces the target row to that least element, whatever
// elimination produced it: at each pivot column the entry is reduced below the
// pivot, which generates the ideal of that column over the elements of the
// span vanishing on every earlier column, and a non-pivot column is forced.
// This elimination takes the row of least 2-adic valuation as the pivot of each
// column, clears the column from the other rows and adds the pivot's
// annihilator multiple, so the rows below every column span exactly the
// elements vanishing up to it (the Howell property), and reduces the target
// row as it goes. It keeps no reduction above the pivots, which the residue
// does not need.
//
// Returns `false`, leaving `q_res` unspecified, as soon as the residue is
// nonzero on one of the first `left_count` columns of the order (the search
// prunes such a state); otherwise `q_res` holds the residue in the order `ix`.
template <typename W>
static bool lexmin_residue(const SparseRows &rows,
                           const IntRow &qvec,
                           const std::vector<int> &ix,
                           std::size_t left_count,
                           std::uint64_t mask64,
                           LexminScratch<W> &s,
                           IntRow &q_res) {
  const std::size_t m = ix.size();
  const std::size_t nrows = rows.size();
  const W mask = static_cast<W>(mask64);
  const int bits = __builtin_popcountll(mask64);
  s.pos.resize(m);
  for (std::size_t p = 0; p < m; ++p) {
    s.pos[static_cast<std::size_t>(ix[p])] = p;
  }
  // Room for the input rows; annihilator rows (at most one per pivot column)
  // are added as they arise, so a trivial reduction allocates almost nothing.
  if (s.mat.size() < nrows * m) {
    s.mat.resize(nrows * m);
  }
  std::fill(s.mat.begin(), s.mat.begin() + static_cast<std::ptrdiff_t>(nrows * m), W{0});
  s.head.assign(m, -1);
  if (s.next.size() < nrows) {
    s.next.resize(nrows);
  }
  W *mat = s.mat.data();
  for (std::size_t i = 0; i < nrows; ++i) {
    std::size_t lead = m;
    W *row = mat + i * m;
    for (std::size_t at = rows.start[i]; at < rows.start[i + 1U]; ++at) {
      const std::size_t p = s.pos[rows.col[at]];
      row[p] = static_cast<W>(rows.val[at]);
      lead = std::min(lead, p);
    }
    if (lead < m) {
      s.next[i] = s.head[lead];
      s.head[lead] = static_cast<int>(i);
    }
  }
  s.b.resize(m);
  for (std::size_t p = 0; p < m; ++p) {
    s.b[p] = static_cast<W>(static_cast<std::uint64_t>(qvec[static_cast<std::size_t>(ix[p])]) & mask64);
  }
  W *b = s.b.data();
  std::size_t used = nrows;

  for (std::size_t c = 0; c < m; ++c) {
    int pivot = -1;
    int best = bits;
    for (int i = s.head[c]; i >= 0; i = s.next[static_cast<std::size_t>(i)]) {
      const int v = __builtin_ctzll(static_cast<std::uint64_t>(mat[static_cast<std::size_t>(i) * m + c]));
      if (v < best) {
        best = v;
        pivot = i;
      }
    }
    if (pivot >= 0) {
      W *prow = mat + static_cast<std::size_t>(pivot) * m;
      const W unit = static_cast<W>(prow[c] >> best);
      if (unit != 1U) {
        pow2::row_mul(prow, prow, static_cast<W>(pow2::odd_inverse(unit)), c, m, mask);
      }
      for (int i = s.head[c]; i >= 0;) {
        const int following = s.next[static_cast<std::size_t>(i)];
        if (i != pivot) {
          W *row = mat + static_cast<std::size_t>(i) * m;
          pow2::row_submul(row, prow, static_cast<W>(row[c] >> best), c, m, mask);
          const std::size_t lead = pow2::first_nonzero(row, c + 1U, m);
          if (lead < m) {
            s.next[static_cast<std::size_t>(i)] = s.head[lead];
            s.head[lead] = i;
          }
        }
        i = following;
      }
      if (best > 0) {
        if ((used + 1U) * m > s.mat.size()) {
          s.mat.resize(std::max(2U * s.mat.size(), (used + 1U) * m));
          mat = s.mat.data();
          prow = mat + static_cast<std::size_t>(pivot) * m;
        }
        if (used >= s.next.size()) {
          s.next.resize(std::max<std::size_t>(2U * s.next.size(), used + 1U));
        }
        W *arow = mat + used * m;
        pow2::row_mul(arow, prow, static_cast<W>(W{1} << (bits - best)), c, m, mask);
        const std::size_t lead = pow2::first_nonzero(arow, c + 1U, m);
        if (lead < m) {
          s.next[used] = s.head[lead];
          s.head[lead] = static_cast<int>(used);
          ++used;
        }
      }
      const W f = static_cast<W>(b[c] >> best);
      if (f != 0U) {
        pow2::row_submul(b, prow, f, c, m, mask);
      }
    }
    if (c < left_count && b[c] != 0U) {
      return false;
    }
  }
  q_res.resize(m);
  for (std::size_t p = 0; p < m; ++p) {
    q_res[p] = static_cast<long long>(b[p]);
  }
  return true;
}

// Qubit lists of the operator supports (CSR rows) and, per qubit, the
// supports that contain it.
struct Supports {
  std::size_t qubits = 0U;
  std::vector<std::size_t> row_start;
  std::vector<std::uint32_t> row_qubits;
  std::vector<std::size_t> qubit_start;
  std::vector<std::uint32_t> qubit_rows;

  std::size_t size() const { return row_start.empty() ? 0U : row_start.size() - 1U; }
};

static void index_qubits(Supports &supports) {
  const std::size_t m = supports.size();
  if (m > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("depth-one search supports more than 2^32 operators");
  }
  supports.qubit_start.assign(supports.qubits + 1U, 0U);
  for (const std::uint32_t q : supports.row_qubits) {
    ++supports.qubit_start[static_cast<std::size_t>(q) + 1U];
  }
  for (std::size_t q = 0; q < supports.qubits; ++q) {
    supports.qubit_start[q + 1U] += supports.qubit_start[q];
  }
  supports.qubit_rows.assign(supports.row_qubits.size(), 0U);
  std::vector<std::size_t> fill(supports.qubit_start.begin(), supports.qubit_start.end() - 1);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t at = supports.row_start[i]; at < supports.row_start[i + 1U]; ++at) {
      supports.qubit_rows[fill[supports.row_qubits[at]]++] = static_cast<std::uint32_t>(i);
    }
  }
}

static Supports supports_from_family(const css_logical_supports::SupportFamily &family) {
  std::vector<std::uint32_t> padded;
  std::vector<std::uint8_t> weights;
  family.enumerate(padded, weights);
  const std::size_t stride = static_cast<std::size_t>(family.t());
  Supports supports;
  supports.qubits = family.n();
  supports.row_start.assign(weights.size() + 1U, 0U);
  supports.row_qubits.reserve(padded.size());
  for (std::size_t i = 0; i < weights.size(); ++i) {
    for (std::size_t j = 0; j < weights[i]; ++j) {
      supports.row_qubits.push_back(padded[i * stride + j]);
    }
    supports.row_start[i + 1U] = supports.row_qubits.size();
  }
  index_qubits(supports);
  return supports;
}

// True when two of the supports `active_ix` share a qubit. `qubit_seen` has
// one zeroed entry per qubit and is left zeroed.
static bool has_any_overlap(const std::vector<int> &active_ix,
                            const Supports &supports,
                            std::vector<unsigned char> &qubit_seen) {
  bool overlap = false;
  std::size_t marked = 0U;
  for (; marked < active_ix.size() && !overlap; ++marked) {
    const std::size_t i = static_cast<std::size_t>(active_ix[marked]);
    for (std::size_t at = supports.row_start[i]; at < supports.row_start[i + 1U]; ++at) {
      unsigned char &seen = qubit_seen[supports.row_qubits[at]];
      if (seen != 0U) {
        overlap = true;
      }
      seen = 1U;
    }
  }
  for (std::size_t a = 0; a < marked; ++a) {
    const std::size_t i = static_cast<std::size_t>(active_ix[a]);
    for (std::size_t at = supports.row_start[i]; at < supports.row_start[i + 1U]; ++at) {
      qubit_seen[supports.row_qubits[at]] = 0U;
    }
  }
  return overlap;
}

struct SearchProblem {
  const IntMatrix &KL;
  const IntRow &qvec;
  const Supports &supports;
  long long modulus = 0LL;
  // `KL` modulo `modulus`, the rows `lexmin_residue` scatters per state.
  const SparseRows &rows;
  // Compute each residue with the full Howell form instead (the cross-check
  // oracle of `lexmin_residue`).
  bool reference = false;
};

template <typename W>
struct WorkerScratch {
  std::vector<int> ix;
  IntMatrix ba;
  LexminScratch<W> lexmin;
  IntRow q_res;
  IntRow q_orig;
  std::vector<unsigned char> qubit_seen;
  std::vector<int> active_ix;
  std::vector<std::string> children;
};

template <typename W>
static bool process_state(
    const SearchProblem &problem,
    const std::string &state,
    WorkerScratch<W> &scratch,
    IntRow &solution,
    std::vector<std::string> &children) {
  const std::size_t m = state.size();
  int left_count = 0;
  auto &ix = scratch.ix;
  ix.clear();
  ix.reserve(m);
  for (std::size_t i = 0; i < m; ++i) {
    if (state[i] == '0') {
      ix.push_back(static_cast<int>(i));
      ++left_count;
    }
  }
  for (std::size_t i = 0; i < m; ++i) {
    if (state[i] == '1') {
      ix.push_back(static_cast<int>(i));
    }
  }
  for (std::size_t i = 0; i < m; ++i) {
    if (state[i] == '2') {
      ix.push_back(static_cast<int>(i));
    }
  }

  IntRow &q_res = scratch.q_res;
  if (problem.reference) {
    q_res = how_res_permuted(problem.KL, problem.qvec, ix, scratch.ba, problem.modulus);
  } else if (!lexmin_residue(problem.rows,
                             problem.qvec,
                             ix,
                             static_cast<std::size_t>(left_count),
                             static_cast<std::uint64_t>(problem.modulus) - 1U,
                             scratch.lexmin,
                             q_res)) {
    return false;
  }

  int first_support = -1;
  for (std::size_t i = 0; i < q_res.size(); ++i) {
    if (q_res[i] != 0LL) {
      first_support = static_cast<int>(i);
      break;
    }
  }
  if (first_support >= 0 && first_support < left_count) {
    return false;
  }

  auto &q_orig = scratch.q_orig;
  q_orig.assign(m, 0LL);
  auto &active_ix = scratch.active_ix;
  active_ix.clear();
  active_ix.reserve(q_res.size());
  for (std::size_t i = 0; i < m; ++i) {
    const long long val = q_res[i];
    const int orig = ix[i];
    q_orig[static_cast<std::size_t>(orig)] = val;
    if (val != 0LL) {
      active_ix.push_back(orig);
    }
  }
  if (!has_any_overlap(active_ix, problem.supports, scratch.qubit_seen)) {
    solution = q_orig;
    return true;
  }

  // An overlap needs a nonzero entry, so first_support is set here.
  const int oix = ix[static_cast<std::size_t>(first_support)];
  children.clear();
  children.reserve(2U);
  std::string child_left = state;
  child_left[static_cast<std::size_t>(oix)] = '0';
  // The right child keeps `oix` and drops every support that overlaps it.
  std::string child_right = state;
  const Supports &supports = problem.supports;
  const std::size_t o = static_cast<std::size_t>(oix);
  for (std::size_t at = supports.row_start[o]; at < supports.row_start[o + 1U]; ++at) {
    const std::uint32_t q = supports.row_qubits[at];
    for (std::size_t k = supports.qubit_start[q]; k < supports.qubit_start[q + 1U]; ++k) {
      child_right[supports.qubit_rows[k]] = '0';
    }
  }
  child_right[o] = '2';
  children.push_back(std::move(child_left));
  children.push_back(std::move(child_right));
  return false;
}

// One state of the search and its place in the order of the single-worker
// search: the branch taken at each level from the root, 0 for the right child
// (searched first) and 1 for the left.
struct Task {
  std::string state;
  std::vector<std::uint8_t> path;
};

// Whether the state at `path` comes after the state at `other` in the order
// of the single-worker search (a depth-first preorder, right child first).
static bool path_after(const std::vector<std::uint8_t> &path, const std::vector<std::uint8_t> &other) {
  return std::lexicographical_compare(other.begin(), other.end(), path.begin(), path.end());
}

// The depth-one search: a depth-first search from the state that allows every
// support, each state branching on the first support of its residue that
// overlaps another (the right child chooses it, the left excludes it), until a
// residue's supports are disjoint.
//
// The states form a tree: two branches part where one excludes a support the
// other chooses, and neither is ever undone, so no state is reached twice and
// no set of seen states is kept; the search holds only its queue. A single
// worker searches it depth-first, right child first. Several workers
// take the most recently added states, drop the states that come after the
// first solution found so far in that order (its subtree and every state
// after it hold no earlier one), and keep searching the states before it. The
// result is the first solution of the single-worker order whatever the worker
// count; only the work done around it varies.
template <typename W>
static SearchProfile find_depth_one_parallel(const SearchProblem &problem, int threads) {
  SearchProfile profile;
  const auto t0 = autkit_clock::Clock::now();
  const std::size_t m = problem.supports.size();
  if (problem.qvec.size() != m || (!problem.KL.empty() && problem.KL.front().size() != m)) {
    throw std::runtime_error("KL/q/V dimension mismatch for depth-one search");
  }
  // `0` sizes the pool to the smallest hardware/cgroup/affinity limit.
  threads = low_weight::resolve_worker_threads(threads);
  profile.threads_used = threads;
  // One worker searches in order, so it needs no branch paths: everything
  // still queued at its first solution comes after it.
  const bool track_order = threads > 1;

  std::vector<Task> todo(1U, Task{std::string(m, '1'), {}});
  profile.states_enqueued = 1U;
  profile.max_queue = 1U;

  std::mutex mu;
  std::condition_variable cv;
  std::size_t active = 0U;
  bool found = false;
  bool aborted = false;
  std::exception_ptr worker_exception;
  IntRow solution;
  std::vector<std::uint8_t> solution_path;
  const auto after_solution = [&](const std::vector<std::uint8_t> &path) {
    return found && !path_after(solution_path, path);
  };

  auto worker = [&]() {
    try {
#if defined(AUTKIT_DEPTH1_TEST_WORKER_START)
      AUTKIT_DEPTH1_TEST_WORKER_START();
#endif
      WorkerScratch<W> scratch;
      scratch.ix.reserve(m);
      scratch.q_orig.reserve(m);
      scratch.qubit_seen.assign(problem.supports.qubits, 0U);
      scratch.active_ix.reserve(m);
      scratch.children.reserve(2U);
      while (true) {
        Task task;
        {
          std::unique_lock<std::mutex> lock(mu);
          cv.wait(lock, [&]() { return aborted || !todo.empty() || active == 0U; });
          if (aborted) {
            return;
          }
          if (todo.empty()) {
            if (active == 0U) {
              return;
            }
            continue;
          }
          task = std::move(todo.back());
          todo.pop_back();
          ++active;
          ++profile.nodes_popped;
        }

        IntRow local_solution;
        auto &children = scratch.children;
        // A pruned state leaves `children` as it was; the last ones were moved.
        children.clear();
        const bool local_found = process_state(problem, task.state, scratch, local_solution, children);

        {
          std::lock_guard<std::mutex> lock(mu);
          if (after_solution(task.path)) {
            // A solution earlier in the order turned up meanwhile.
          } else if (local_found) {
            found = true;
            solution = std::move(local_solution);
            solution_path = std::move(task.path);
            if (track_order) {
              todo.erase(std::remove_if(todo.begin(), todo.end(),
                                        [&](const Task &pending) { return after_solution(pending.path); }),
                         todo.end());
            } else {
              todo.clear();
            }
          } else {
            // `children` holds the left child, then the right one.
            for (std::size_t i = 0; i < children.size(); ++i) {
              Task child{std::move(children[i]), {}};
              if (track_order) {
                child.path.reserve(task.path.size() + 1U);
                child.path = task.path;
                child.path.push_back(i + 1U == children.size() ? 0U : 1U);
              }
              if (!after_solution(child.path)) {
                todo.push_back(std::move(child));
                ++profile.states_enqueued;
              }
            }
            profile.max_queue = std::max(profile.max_queue, todo.size());
          }
          --active;
          cv.notify_all();
        }
      }
    } catch (...) {
      // Capture the first worker exception and wake the pool so every thread
      // exits; the joining thread rethrows it instead of letting an exception
      // escape a std::thread and call std::terminate.
      std::lock_guard<std::mutex> lock(mu);
      if (!worker_exception) {
        worker_exception = std::current_exception();
      }
      aborted = true;
      cv.notify_all();
    }
  };

  std::vector<std::thread> pool;
  const auto join_all = [&]() {
    for (auto &th : pool) {
      th.join();
    }
  };
  try {
    pool.reserve(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; ++i) {
#if defined(AUTKIT_DEPTH1_TEST_BEFORE_THREAD)
      AUTKIT_DEPTH1_TEST_BEFORE_THREAD(i);
#endif
      pool.emplace_back(worker);
    }
  } catch (...) {
    // A thread that cannot start stops the ones already running; a joinable
    // std::thread destroyed during unwinding would call std::terminate.
    {
      std::lock_guard<std::mutex> lock(mu);
      aborted = true;
    }
    cv.notify_all();
    join_all();
    throw;
  }
  join_all();
  if (worker_exception) {
    std::rethrow_exception(worker_exception);
  }

  profile.found = found;
  profile.solution_qvec = std::move(solution);
  profile.total_sec = std::chrono::duration<double>(autkit_clock::Clock::now() - t0).count();
  return profile;
}

static void usage() {
  std::cerr
      << "Usage: css_logical_depth1 --kl <file> --q <file>\n"
      << "       --support-n <int> --support-t <int> [--n <power-of-two>]\n"
      << "Options:\n"
      << "  --kl <file>       integer matrix of logical identities/operators\n"
      << "  --q <file>        integer row vector for target CP operator\n"
      << "  --support-n <int> qubit count of the implicit embedding of every\n"
      << "                    qubit subset of weight 1..t\n"
      << "  --support-t <int> largest subset weight t of the implicit embedding\n"
      << "  --n <int>         XP precision (power of two, default 8)\n"
      << "  --threads <int>   worker count (0 => sized by the hardware, cgroup and\n"
      << "                    affinity CPU limits)\n"
      << "  --reference       reduce each state with the full Howell form (the\n"
      << "                    cross-check oracle of the default residue)\n"
      << "  --profile         emit timing fields in JSON output\n"
      << "  --quiet           suppress stderr diagnostics (default)\n"
      << "  --verbose         allow stderr diagnostics\n";
}

static Config parse_args(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--kl") {
      cfg.kl_path = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--q") {
      cfg.q_path = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--support-n") {
      cfg.support_n = parse_ascii_i64(
          native_common::require_cli_value(i, argc, argv, arg),
          0, std::numeric_limits<std::uint32_t>::max(), arg);
    } else if (arg == "--support-t") {
      cfg.support_t = parse_ascii_i64(
          native_common::require_cli_value(i, argc, argv, arg),
          1, css_logical_supports::kMaxLevel, arg);
    } else if (arg == "--n") {
      cfg.N = parse_ascii_int(
          native_common::require_cli_value(i, argc, argv, arg),
          1, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--threads") {
      cfg.threads = parse_ascii_int(
          native_common::require_cli_value(i, argc, argv, arg),
          0, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--reference") {
      cfg.reference = true;
    } else {
      native_common::handle_common_tail_option(arg, cfg.profile, cfg.quiet, usage);
    }
  }
  if (cfg.kl_path.empty() || cfg.q_path.empty()) {
    throw std::runtime_error("--kl and --q are required");
  }
  if (cfg.support_n < 0 || cfg.support_t < 0) {
    throw std::runtime_error("--support-n and --support-t are required");
  }
  if (cfg.N <= 0 || (cfg.N & (cfg.N - 1)) != 0) {
    throw std::runtime_error("--n must be a positive power of two");
  }
  return cfg;
}

int main(int argc, char **argv) {
  autkit_watch_inherited_lifeline(nullptr);  // exits once the caller is gone (caller_lifeline.hpp)
  // Errors are always reported in the JSON payload; --verbose also echoes
  // them to stderr.
  bool quiet = true;
  try {
    const Config cfg = parse_args(argc, argv);
    quiet = cfg.quiet;
    IntMatrix KL = read_int_matrix(cfg.kl_path);
    const IntMatrix qmat = read_int_matrix(cfg.q_path);
    // The depth-one search targets a single q vector. Require exactly one row
    // rather than silently using qmat.front() and ignoring extra target rows.
    if (qmat.size() != 1U) {
      throw std::runtime_error(
          "q must contain exactly one target row; got " + std::to_string(qmat.size()) + " row(s)");
    }
    IntRow qvec = qmat.front();
    const Supports supports =
        supports_from_family(css_logical_supports::SupportFamily(cfg.support_n, cfg.support_t));
    if (!KL.empty() && KL.front().size() != qvec.size()) {
      throw std::runtime_error("KL/q width mismatch");
    }
    if (supports.size() != qvec.size()) {
      throw std::runtime_error("support count must match q width");
    }
    const long long modulus = 2LL * static_cast<long long>(cfg.N);
    // Both reductions see the coefficients in [0, modulus), so the default and
    // --reference agree on any integer input.
    const auto residue = [modulus](long long v) { return ((v % modulus) + modulus) % modulus; };
    for (IntRow &row : KL) {
      for (long long &v : row) {
        v = residue(v);
      }
    }
    for (long long &v : qvec) {
      v = residue(v);
    }
    const SparseRows rows = sparse_rows(KL, static_cast<std::uint64_t>(modulus) - 1U);
    const SearchProblem problem{KL, qvec, supports, modulus, rows, cfg.reference};
    // The narrowest word that holds every residue modulo `modulus`.
    const SearchProfile prof =
        modulus <= (1LL << 8)    ? find_depth_one_parallel<std::uint8_t>(problem, cfg.threads)
        : modulus <= (1LL << 16) ? find_depth_one_parallel<std::uint16_t>(problem, cfg.threads)
        : modulus <= (1LL << 32) ? find_depth_one_parallel<std::uint32_t>(problem, cfg.threads)
                                 : find_depth_one_parallel<std::uint64_t>(problem, cfg.threads);

    std::cout << "{";
    std::cout << "\"status\":\"ok\"";
    std::cout << ",\"backend_impl\":\"css_logical_depth1\"";
    std::cout << ",\"found\":" << (prof.found ? "true" : "false");
    std::cout << ",\"solution_qvec\":";
    native_common::print_json_int_row(std::cout, prof.solution_qvec);
    if (cfg.profile) {
      std::cout << ",\"nodes_popped\":" << prof.nodes_popped;
      std::cout << ",\"states_enqueued\":" << prof.states_enqueued;
      std::cout << ",\"max_queue\":" << prof.max_queue;
      std::cout << ",\"threads_used\":" << prof.threads_used;
      std::cout << ",\"total_sec\":" << prof.total_sec;
    }
    std::cout << "}\n";
    return 0;
  } catch (const std::exception &ex) {
    const std::string msg = ex.what();
    std::cout << "{\"status\":\"error\",\"message\":\"" << json_escape(msg) << "\"}\n";
    if (!quiet) {
      std::cerr << "[css_logical_depth1] error: " << msg << "\n";
    }
    return 1;
  }
}
