// graph_aut.cpp
// Graph-automorphism runner for the native nauty Traces path.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <pthread.h>
#include <unistd.h>

extern "C" {
#include "nausparse.h"
#include "traces.h"
#include "naurng.h"
}

#include "../io/json.hpp"
#include "../io/cli.hpp"
#include "../io/text.hpp"
#include "graph_native_types.hpp"

using native_common::json_escape;
using native_common::parse_ascii_int;
using native_common::trim_ascii;

struct Config {
  std::string backend = "nauty";
  std::string mode = "traces";
  bool graph_stdin_binary = false;
  int max_generators = std::numeric_limits<int>::max();
  bool quiet = true;
};

struct GeneratorCapture {
  int max_generators = 0;
  bool failed = false;
  std::string error;
  std::vector<std::vector<int>> generators;
};

// Capture pointers consumed by the C callbacks below. Nauty and Traces report
// each discovered generator through their `userautomproc` callbacks, which
// carry no user context, so the hand-off goes through file-scope state. The
// pointers are thread_local so each calling thread reads its own capture; the
// in-process bindings additionally serialize solver calls under the shared
// Python solver lock because nauty keeps process-wide state.
thread_local GeneratorCapture *g_nauty_capture = nullptr;
thread_local GeneratorCapture *g_traces_capture = nullptr;

static std::string to_lower(std::string s) {
  return native_common::ascii_to_lower(std::move(s));
}

struct ScopedCapture {
  GeneratorCapture *&slot;
  explicit ScopedCapture(GeneratorCapture *&s, GeneratorCapture *val) noexcept : slot(s) { slot = val; }
  ~ScopedCapture() noexcept { slot = nullptr; }
};

// Binary graph input on stdin: little-endian int32 values n, m (each in
// 0..2^31-1), n vertex colors, then m endpoint pairs. Storage grows only as
// bytes arrive, so a short stream never forces an allocation sized by its
// declared counts. Duplicate edges collapse; out-of-range endpoints and
// self-loops are rejected.
template <typename Consume>
static void read_le_int32(std::FILE *in, std::size_t count, Consume &&consume) {
  constexpr std::size_t kChunkValues = std::size_t{1} << 16;
  std::vector<unsigned char> buffer(4 * std::min(count, kChunkValues));
  while (count > 0) {
    const std::size_t want = std::min(count, kChunkValues);
    if (std::fread(buffer.data(), 4, want, in) != want) {
      throw std::runtime_error("binary graph input ended early");
    }
    for (std::size_t i = 0; i < want; ++i) {
      const unsigned char *b = buffer.data() + 4 * i;
      const std::uint32_t value = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8U) |
                                  (static_cast<std::uint32_t>(b[2]) << 16U) |
                                  (static_cast<std::uint32_t>(b[3]) << 24U);
      consume(static_cast<std::int32_t>(value));
    }
    count -= want;
  }
}

static GraphData read_binary_graph(std::FILE *in) {
  std::vector<std::int32_t> header;
  read_le_int32(in, 2, [&](std::int32_t v) { header.push_back(v); });
  if (header[0] < 0 || header[1] < 0) {
    throw std::runtime_error("binary graph header must hold non-negative counts");
  }
  GraphData g;
  g.n_vertices = header[0];
  read_le_int32(in, static_cast<std::size_t>(header[0]), [&](std::int32_t v) { g.colors.push_back(v); });
  bool have_first = false;
  bool canonical_sorted = true;
  int first = 0;
  read_le_int32(in, 2 * static_cast<std::size_t>(header[1]), [&](std::int32_t v) {
    if (!have_first) {
      first = v;
      have_first = true;
      return;
    }
    have_first = false;
    int a = first;
    int b = v;
    if (a < 0 || b < 0 || a >= g.n_vertices || b >= g.n_vertices || a == b) {
      throw std::runtime_error("graph edge endpoint is out of range or a self-loop");
    }
    if (a > b) {
      std::swap(a, b);
    }
    const std::pair<int, int> edge{a, b};
    if (!g.edges.empty() && g.edges.back() >= edge) {
      canonical_sorted = false;
    }
    g.edges.push_back(edge);
  });
  if (!canonical_sorted) {
    std::sort(g.edges.begin(), g.edges.end());
    g.edges.erase(std::unique(g.edges.begin(), g.edges.end()), g.edges.end());
  }
  if (std::fgetc(in) != EOF) {
    throw std::runtime_error("binary graph input has content after the declared edge list");
  }
  return g;
}

static void usage() {
  std::cerr
      << "Usage: graph_aut --stdin-binary-graph [--backend nauty] [options]\n"
      << "Options:\n"
      << "  --mode <traces|dense>          mode for nauty backend (default: traces)\n"
      << "  --stdin-binary-graph           read the graph from stdin (required): little-endian int32\n"
      << "                                 n, m (0..2^31-1), n colors, then m endpoint pairs\n"
      << "  --max-generators <int>         capture at most this many generators (default: all)\n"
      << "  --quiet                        print JSON only (default)\n"
      << "  --verbose                      print diagnostics to stderr\n"
      << "  --help                         show this message\n";
}

static bool parse_args(int argc, char **argv, Config &cfg, std::string &err) {
  if (argc <= 1) {
    usage();
    err = "missing arguments";
    return false;
  }
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg(argv[i]);
      if (arg == "--backend") {
        cfg.backend = to_lower(trim_ascii(
            native_common::require_cli_value(i, argc, argv, arg)));
      } else if (arg == "--mode") {
        cfg.mode = to_lower(trim_ascii(
            native_common::require_cli_value(i, argc, argv, arg)));
      } else if (arg == "--stdin-binary-graph") {
        cfg.graph_stdin_binary = true;
      } else if (arg == "--max-generators") {
        cfg.max_generators = parse_ascii_int(
            native_common::require_cli_value(i, argc, argv, arg),
            0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--quiet") {
        cfg.quiet = true;
      } else if (arg == "--verbose") {
        cfg.quiet = false;
      } else if (arg == "--help" || arg == "-h") {
        usage();
        std::exit(0);
      } else {
        throw std::runtime_error("unknown argument: " + arg);
      }
    }
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
  if (!cfg.graph_stdin_binary) {
    err = "--stdin-binary-graph is required";
    return false;
  }
  if (cfg.backend != "nauty") {
    err = "--backend must be: nauty";
    return false;
  }
  if (cfg.mode != "traces" && cfg.mode != "dense") {
    err = "--mode must be one of: traces, dense";
    return false;
  }
  return true;
}

static std::string groupsize_to_string(double grpsize1, int grpsize2) {
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
  char *buffer = nullptr;
  std::size_t length = 0U;
  FILE *memory_stream = open_memstream(&buffer, &length);
  if (memory_stream != nullptr) {
    writegroupsize(memory_stream, grpsize1, grpsize2);
    std::fclose(memory_stream);
    std::string raw;
    if (buffer != nullptr && length > 0U) {
      raw.assign(buffer, length);
    }
    const std::string out = trim_ascii(raw);
    std::free(buffer);
    return out;
  }
#endif
  FILE *fp = std::tmpfile();
  if (!fp) {
    std::ostringstream os;
    os << std::setprecision(17) << grpsize1;
    if (grpsize2 != 0) {
      os << "e" << grpsize2;
    }
    return os.str();
  }
  writegroupsize(fp, grpsize1, grpsize2);
  std::fflush(fp);
  std::fseek(fp, 0, SEEK_END);
  const long len = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  std::string s;
  if (len > 0) {
    s.resize(static_cast<std::size_t>(len));
    const std::size_t got = std::fread(&s[0], 1, static_cast<std::size_t>(len), fp);
    s.resize(got);
  }
  std::fclose(fp);
  return trim_ascii(s);
}

// Nauty scales large orders through a floating mantissa. Its printed value is
// not an exact certificate once scaling or integer precision limits apply.
static bool groupsize_is_approx(double mantissa, int exponent) {
  return exponent != 0 || !std::isfinite(mantissa) ||
         mantissa >= std::ldexp(1.0, std::numeric_limits<double>::digits);
}

static GraphAutResult make_graph_aut_error(const std::string &msg) {
  GraphAutResult out;
  out.ok = false;
  out.status = "error";
  out.message = msg;
  return out;
}

static GraphAutResult make_graph_aut_timeout() {
  GraphAutResult out;
  out.ok = false;
  out.status = "timeout";
  out.message = "graph automorphism search reached the call deadline";
  return out;
}

// Stops a started dense nauty search at the call deadline: nauty reads nauty's kill request between search-tree nodes
// and returns with errstatus NAUKILLED once it is set. Traces reads the same request, but returns from a kill without
// freeing its search state (traces.c in nauty 2.9.3 skips its cleanup: about 19 KB lost per cut at 120 vertices), and a
// nauty built elsewhere (NAUTY_PREFIX) cannot be patched, so a Traces search is never cut: it runs to its end, the
// deadline is checked before it starts, and its caller reads the clock when it returns.
//
// The request is one process-wide flag (nautil.c declares it without TLS on purpose), so one search at a time may use
// it: an in-process search holds the solver lock (run_graph_aut_serialized) and the graph_aut helper runs one. Every
// search starts with the request clear, and only an armed timer sets it.
//
// One timer thread per process sets it: a timed search arms it with its deadline and disarms it when it returns, each
// a lock and a wake-up, so a search that finishes early pays no thread start. The flag is set and cleared only under
// the timer's mutex while armed, so a timer that fires as a search ends cannot reach the next one. The thread exits
// after an idle second, so a process that stops timing searches is single-threaded again, and the next timed search
// starts a new one. An untimed search arms nothing and starts no thread. A child of fork() has no timer thread and may
// have copied the timer's mutex locked: KillTimer::instance() keys on getpid() and lazily allocates a new timer in the
// child without any pthread_atfork handler.
namespace {

class KillTimer {
 public:
  // Created by the first timed search in each PID and never destroyed, since a thread may wait on it until the process
  // ends. A child's copy of its parent's timer is neither used nor destroyed (its mutex may be locked): the child's new
  // timer keeps it reachable.
  static KillTimer &instance() {
    static_assert(std::atomic<KillTimer *>::is_always_lock_free,
                  "KillTimer current_ pointer must be lock-free");
    const pid_t pid = ::getpid();
    KillTimer *cur = current_.load(std::memory_order_acquire);
    while (cur == nullptr || cur->owner_pid_ != pid) {
      auto *fresh = new KillTimer(cur, pid);
      if (current_.compare_exchange_strong(cur, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return *fresh;
      }
      delete fresh;
    }
    return *cur;
  }

  void arm(autkit_clock::Clock::time_point deadline) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!started_) {
      std::thread(&KillTimer::run, this).detach();
      started_ = true;
    }
    __atomic_store_n(&nauty_kill_request, 0, __ATOMIC_SEQ_CST);
    deadline_ = deadline;
    armed_ = true;
    wake_.notify_one();
  }

  void disarm() {
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = false;
    __atomic_store_n(&nauty_kill_request, 0, __ATOMIC_SEQ_CST);
    wake_.notify_one();
  }

 private:
  void run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      if (!armed_) {
        if (wake_.wait_for(lock, std::chrono::seconds(1)) == std::cv_status::timeout && !armed_) {
          started_ = false;
          return;
        }
        continue;
      }
      const autkit_clock::Clock::duration left = deadline_ - autkit_clock::Clock::now();
      if (left <= autkit_clock::Clock::duration::zero()) {
        __atomic_store_n(&nauty_kill_request, 1, __ATOMIC_SEQ_CST);
        armed_ = false;
        continue;
      }
      // The wait runs on the condition variable's own clock: the loop reads the deadline's clock again on waking.
      // It waits at most an hour at a time: libstdc++ adds the wait to its clock's now(), which overflows for a
      // deadline at or near the clock's maximum (a limit of about 9.2e9 s), and its wait then returns at once.
      wake_.wait_for(lock, std::min<autkit_clock::Clock::duration>(left, std::chrono::hours(1)));
    }
  }

  static std::atomic<KillTimer *> current_;
  KillTimer *const forked_from_;  // only keeps it reachable
  const pid_t owner_pid_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool started_ = false;
  bool armed_ = false;
  autkit_clock::Clock::time_point deadline_{};

  KillTimer(KillTimer *forked_from, pid_t owner_pid) : forked_from_(forked_from), owner_pid_(owner_pid) {
    static_cast<void>(forked_from_);  // never read
  }
};

std::atomic<KillTimer *> KillTimer::current_{nullptr};

// Arms the kill timer for one timed search, and disarms it when the search returns. An untimed search (it holds the
// solver lock, so no timer is armed) only clears the request, which a search can find set from no other source.
class SearchDeadline {
 public:
  explicit SearchDeadline(const GraphBuildClock &clock) : timer_(clock.timed() ? &KillTimer::instance() : nullptr) {
    if (timer_ != nullptr) {
      timer_->arm(clock.deadline());
    } else {
      __atomic_store_n(&nauty_kill_request, 0, __ATOMIC_SEQ_CST);
    }
  }

  SearchDeadline(const SearchDeadline &) = delete;
  SearchDeadline &operator=(const SearchDeadline &) = delete;

  ~SearchDeadline() {
    if (timer_ != nullptr) {
      timer_->disarm();
    }
  }

 private:
  KillTimer *timer_;
};

}  // namespace

static GraphAutResult make_graph_aut_success(const std::string &backend,
                                             const std::string &method,
                                             const std::string &order,
                                             bool order_is_approx,
                                             int n_vertices,
                                             int n_edges,
                                             std::vector<std::vector<int>> generators,
                                             int generators_rejected = 0,
                                             bool generators_validated = false) {
  GraphAutResult out;
  out.ok = true;
  out.status = "ok";
  out.backend = backend;
  out.method = method;
  out.order = order;
  out.order_is_approx = order_is_approx;
  out.n_vertices = n_vertices;
  out.n_edges = n_edges;
  out.generators = std::move(generators);
  out.generators_rejected = generators_rejected;
  out.generators_validated = generators_validated;
  return out;
}

static void emit_graph_aut_result_json(std::ostream &os, const GraphAutResult &result) {
  if (!result.ok) {
    os << "{\"status\":\"error\",\"message\":\"" << json_escape(result.message) << "\"}\n";
    return;
  }
  os << "{"
     << "\"status\":\"ok\""
     << ",\"backend\":\"" << json_escape(result.backend) << "\""
     << ",\"method\":\"" << json_escape(result.method) << "\""
     << ",\"order\":\"" << json_escape(result.order) << "\""
     << ",\"order_is_approx\":" << (result.order_is_approx ? "true" : "false")
     << ",\"n_vertices\":" << result.n_vertices
     << ",\"n_edges\":" << result.n_edges
     << ",\"generator_count_parsed\":" << result.generators.size()
     << ",\"generators_rejected\":" << result.generators_rejected
     << ",\"generators_validated\":" << (result.generators_validated ? "true" : "false")
     << ",\"generators\":";
  native_common::print_json_int_matrix(os, result.generators);
  os << "}\n";
}

static void build_initial_partition(const std::vector<int> &colors,
                                    std::vector<int> &lab,
                                    std::vector<int> &ptn) {
  const int n = static_cast<int>(colors.size());
  lab.assign(static_cast<std::size_t>(n), 0);
  ptn.assign(static_cast<std::size_t>(n), 0);
  if (std::is_sorted(colors.begin(), colors.end())) {
    for (int i = 0; i < n; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      lab[idx] = i;
      ptn[idx] =
          (i + 1 < n && colors[idx] == colors[idx + 1U]) ? 1 : 0;
    }
    return;
  }
  std::vector<int> palette = colors;
  std::sort(palette.begin(), palette.end());
  palette.erase(std::unique(palette.begin(), palette.end()), palette.end());
  if (palette.size() <= 64U) {
    std::vector<std::size_t> counts(palette.size(), 0U);
    for (const int color : colors) {
      const std::size_t cell = static_cast<std::size_t>(
          std::lower_bound(palette.begin(), palette.end(), color) -
          palette.begin());
      counts[cell] += 1U;
    }
    std::vector<std::size_t> write_offsets(palette.size(), 0U);
    for (std::size_t cell = 1U; cell < palette.size(); ++cell) {
      write_offsets[cell] =
          write_offsets[cell - 1U] + counts[cell - 1U];
    }
    for (int vertex = 0; vertex < n; ++vertex) {
      const int color = colors[static_cast<std::size_t>(vertex)];
      const std::size_t cell = static_cast<std::size_t>(
          std::lower_bound(palette.begin(), palette.end(), color) -
          palette.begin());
      lab[write_offsets[cell]++] = vertex;
    }
  } else {
    std::iota(lab.begin(), lab.end(), 0);
    std::stable_sort(lab.begin(), lab.end(), [&](int a, int b) {
      return colors[static_cast<std::size_t>(a)] <
             colors[static_cast<std::size_t>(b)];
    });
  }
  for (int i = 0; i < n; ++i) {
    const bool same_next =
        (i + 1 < n &&
         colors[static_cast<std::size_t>(lab[static_cast<std::size_t>(i)])] ==
             colors[static_cast<std::size_t>(
                 lab[static_cast<std::size_t>(i + 1)])]);
    ptn[static_cast<std::size_t>(i)] = same_next ? 1 : 0;
  }
}

static void fill_sparse_graph(const GraphData &g, sparsegraph &sg) {
  const int n = g.n_vertices;
  if (g.edges.size() > kMaxGraphEdges) {
    throw std::length_error("graph exceeds the supported edge count");
  }
  const std::size_t nde = 2U * g.edges.size();
  SG_INIT(sg);
  // nauty macro: assigns inside its own allocation check.
  SG_ALLOC(sg, n, nde, "graph_aut sparse graph");  // NOLINT(bugprone-assignment-in-if-condition)
  sg.nv = n;
  sg.nde = nde;

  std::vector<int> deg(static_cast<std::size_t>(n), 0);
  for (const auto &e : g.edges) {
    deg[static_cast<std::size_t>(e.first)]++;
    deg[static_cast<std::size_t>(e.second)]++;
  }
  std::size_t off = 0;
  for (int v = 0; v < n; ++v) {
    sg.v[static_cast<std::size_t>(v)] = off;
    sg.d[static_cast<std::size_t>(v)] = deg[static_cast<std::size_t>(v)];
    off += static_cast<std::size_t>(deg[static_cast<std::size_t>(v)]);
  }
  std::vector<int> cur(static_cast<std::size_t>(n), 0);
  bool canonical_sorted = true;
  for (std::size_t i = 0U; i < g.edges.size(); ++i) {
    const auto &e = g.edges[i];
    if (e.first >= e.second || (i > 0U && g.edges[i - 1U] >= e)) {
      canonical_sorted = false;
    }
    const int a = e.first;
    const int b = e.second;
    const std::size_t pa = sg.v[static_cast<std::size_t>(a)] + static_cast<std::size_t>(cur[static_cast<std::size_t>(a)]++);
    const std::size_t pb = sg.v[static_cast<std::size_t>(b)] + static_cast<std::size_t>(cur[static_cast<std::size_t>(b)]++);
    sg.e[pa] = b;
    sg.e[pb] = a;
  }
  if (!canonical_sorted) {
    sortlists_sg(&sg);
  }
}

static std::vector<graph> make_dense_graph(const GraphData &g, int m) {
  const int n = g.n_vertices;
  if (n <= 0 || m <= 0) {
    return {};
  }
  const std::size_t words_per_row = static_cast<std::size_t>(m);
  const std::size_t rows = static_cast<std::size_t>(n);
  if (words_per_row >
      std::numeric_limits<std::size_t>::max() / rows) {
    throw std::length_error("dense nauty graph size overflow");
  }
  std::vector<graph> dense(words_per_row * rows, 0);
  EMPTYGRAPH(dense.data(), m, n);
  for (const auto &edge : g.edges) {
    ADDONEEDGE(dense.data(), edge.first, edge.second, m);
  }
  return dense;
}

template <typename Capture>
static void capture_generator(Capture *capture, const int *perm, int n) noexcept {
  if (capture == nullptr || capture->failed ||
      static_cast<int>(capture->generators.size()) >= capture->max_generators) {
    return;
  }
  try {
    capture->generators.emplace_back(perm, perm + n);
  } catch (const std::exception &ex) {
    capture->failed = true;
    try {
      capture->error = ex.what();
    } catch (...) {
      capture->error.clear();
    }
  } catch (...) {
    capture->failed = true;
  }
}

extern "C" void nauty_userautomproc(int, int *perm, int *, int, int, int n) noexcept {
  capture_generator(g_nauty_capture, perm, n);
}

extern "C" void traces_userautomproc(int, int *perm, int n) noexcept {
  capture_generator(g_traces_capture, perm, n);
}

// Keeps the solver generators that are colour-preserving bijections mapping
// every edge onto an edge; `rejected` counts the others. Solver output is a
// trust boundary, so every captured generator is checked against the graph.
static std::vector<std::vector<int>> validate_generators(
    const GraphData &g,
    std::vector<std::vector<int>> generators,
    int &rejected) {
  rejected = 0;
  const int n = g.n_vertices;
  bool canonical_sorted = true;
  for (std::size_t i = 0; i < g.edges.size(); ++i) {
    if (g.edges[i].first >= g.edges[i].second ||
        (i > 0U && g.edges[i - 1U] >= g.edges[i])) {
      canonical_sorted = false;
      break;
    }
  }
  std::vector<std::size_t> row_offsets;
  std::vector<std::uint64_t> edge_keys;
  if (canonical_sorted && n > 0) {
    row_offsets.assign(static_cast<std::size_t>(n + 1), 0U);
    for (const auto &e : g.edges) {
      row_offsets[static_cast<std::size_t>(e.first) + 1U] += 1U;
    }
    for (int u = 0; u < n; ++u) {
      row_offsets[static_cast<std::size_t>(u + 1)] +=
          row_offsets[static_cast<std::size_t>(u)];
    }
  } else if (!canonical_sorted) {
    edge_keys.reserve(g.edges.size());
    for (const auto &e : g.edges) {
      edge_keys.push_back(edge_key(std::min(e.first, e.second), std::max(e.first, e.second)));
    }
    std::sort(edge_keys.begin(), edge_keys.end());
    edge_keys.erase(std::unique(edge_keys.begin(), edge_keys.end()), edge_keys.end());
  }
  std::vector<std::vector<int>> valid;
  valid.reserve(generators.size());
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(std::max(n, 0)), 0U);
  for (auto &gen : generators) {
    bool ok = static_cast<int>(gen.size()) == n;
    if (ok) {
      std::fill(seen.begin(), seen.end(), 0U);
      for (int i = 0; i < n; ++i) {
        const int pi = gen[static_cast<std::size_t>(i)];
        if (pi < 0 || pi >= n || seen[static_cast<std::size_t>(pi)] != 0U ||
            g.colors[static_cast<std::size_t>(i)] != g.colors[static_cast<std::size_t>(pi)]) {
          ok = false;
          break;
        }
        seen[static_cast<std::size_t>(pi)] = 1U;
      }
    }
    if (ok) {
      for (const auto &e : g.edges) {
        const int a = gen[static_cast<std::size_t>(e.first)];
        const int b = gen[static_cast<std::size_t>(e.second)];
        const int u = std::min(a, b);
        const int v = std::max(a, b);
        if (canonical_sorted && u == e.first && v == e.second) {
          continue;
        }
        const bool found =
            canonical_sorted
                ? std::binary_search(
                      g.edges.begin() + static_cast<std::ptrdiff_t>(row_offsets[static_cast<std::size_t>(u)]),
                      g.edges.begin() + static_cast<std::ptrdiff_t>(row_offsets[static_cast<std::size_t>(u + 1)]),
                      std::make_pair(u, v))
                : std::binary_search(edge_keys.begin(), edge_keys.end(), edge_key(u, v));
        if (!found) {
          ok = false;
          break;
        }
      }
    }
    if (ok) {
      valid.push_back(std::move(gen));
    } else {
      ++rejected;
    }
  }
  return valid;
}

static GraphAutResult run_nauty_backend_result(const GraphData &g, const Config &cfg, const GraphBuildClock &clock) {
  if (g.edges.size() > kMaxGraphEdges) {
    throw std::length_error("graph exceeds the supported edge count");
  }
  const int n = g.n_vertices;
  if (n <= 0) {
    return make_graph_aut_success(
        "nauty-c", "nauty-" + cfg.mode, "1", false, n, static_cast<int>(g.edges.size()), {}, 0, true);
  }
  std::vector<int> lab;
  std::vector<int> ptn;
  std::vector<int> orbits(static_cast<std::size_t>(n), 0);
  build_initial_partition(g.colors, lab, ptn);

  GeneratorCapture capture;
  capture.max_generators = std::max(0, cfg.max_generators);
  if (cfg.mode != "traces" && cfg.mode != "dense") {
    throw std::runtime_error("unsupported nauty mode: " + cfg.mode);
  }
  if (clock.expired()) {
    return make_graph_aut_timeout();
  }

  if (cfg.mode == "dense") {
    const int m = SETWORDSNEEDED(n);
    std::vector<graph> dense = make_dense_graph(g, m);
    DEFAULTOPTIONS_GRAPH(options);
    options.defaultptn = FALSE;
    options.writeautoms = FALSE;
    options.userautomproc =
        (capture.max_generators > 0) ? nauty_userautomproc : NULL;
    statsblk stats{};
    {
      ScopedCapture guard(g_nauty_capture, (capture.max_generators > 0) ? &capture : nullptr);
      const SearchDeadline stop(clock);
      densenauty(
          dense.data(),
          lab.data(),
          ptn.data(),
          orbits.data(),
          &options,
          &stats,
          m,
          n,
          nullptr);
    }
    if (capture.failed) {
      throw std::runtime_error(capture.error.empty() ? "generator capture allocation failed" : capture.error);
    }
    if (stats.errstatus == NAUKILLED) {
      return make_graph_aut_timeout();
    }
    if (stats.errstatus != 0) {
      throw std::runtime_error("dense nauty failed errstatus=" +
                               std::to_string(stats.errstatus));
    }
    int rejected = 0;
    auto valid = validate_generators(g, std::move(capture.generators), rejected);
    return make_graph_aut_success(
        "nauty-c",
        "nauty-dense",
        groupsize_to_string(stats.grpsize1, stats.grpsize2),
        groupsize_is_approx(stats.grpsize1, stats.grpsize2),
        n,
        static_cast<int>(g.edges.size()),
        std::move(valid),
        rejected,
        true);
  }

  SG_DECL(sg);
  try {
    fill_sparse_graph(g, sg);
    DEFAULTOPTIONS_TRACES(topts);
    topts.defaultptn = FALSE;
    topts.writeautoms = FALSE;
    topts.verbosity = 0;
    topts.userautomproc = (capture.max_generators > 0) ? traces_userautomproc : NULL;
    TracesStats stats{};
    {
      ScopedCapture guard(g_traces_capture, (capture.max_generators > 0) ? &capture : nullptr);
      // Traces draws from nauty's process-wide generator; reseed so repeated
      // calls in one process return the same generators.
      ran_init(1234);
      // Never cut (see KillTimer): untimed, it runs to its end with the kill request clear.
      const SearchDeadline stop{GraphBuildClock()};
      Traces(&sg, lab.data(), ptn.data(), orbits.data(), &topts, &stats, NULL);
    }
    if (capture.failed) {
      throw std::runtime_error(capture.error.empty() ? "generator capture allocation failed" : capture.error);
    }
    if (stats.errstatus == NAUKILLED) {
      SG_FREE(sg);
      return make_graph_aut_timeout();
    }
    if (stats.errstatus != 0) {
      throw std::runtime_error("Traces failed errstatus=" + std::to_string(stats.errstatus));
    }
    int rejected = 0;
    auto valid = validate_generators(g, std::move(capture.generators), rejected);
    GraphAutResult result = make_graph_aut_success(
        "nauty-c",
        "nauty-traces",
        groupsize_to_string(stats.grpsize1, stats.grpsize2),
        groupsize_is_approx(stats.grpsize1, stats.grpsize2),
        n,
        static_cast<int>(g.edges.size()),
        std::move(valid),
        rejected,
        true);
    SG_FREE(sg);
    return result;
  } catch (...) {
    SG_FREE(sg);
    throw;
  }
}

GraphAutResult run_graph_aut_core(const GraphData &g,
                                  const std::string &backend,
                                  const std::string &mode,
                                  int max_generators,
                                  const GraphBuildClock &clock) {
  Config cfg;
  cfg.backend = to_lower(trim_ascii(backend));
  cfg.mode = to_lower(trim_ascii(mode));
  cfg.max_generators = std::max(0, max_generators);
  cfg.quiet = true;
  try {
    if (cfg.backend == "nauty") {
      return run_nauty_backend_result(g, cfg, clock);
    }
    return make_graph_aut_error("unsupported backend: " + cfg.backend);
  } catch (const std::exception &ex) {
    return make_graph_aut_error(ex.what());
  }
}

int graph_aut_cli_main(int argc, char **argv) {
  Config cfg;
  std::string err;
  if (!parse_args(argc, argv, cfg, err)) {
    emit_graph_aut_result_json(std::cout, make_graph_aut_error(err));
    return 2;
  }

  try {
    const GraphData g = read_binary_graph(stdin);
    const GraphAutResult result = run_graph_aut_core(g, cfg.backend, cfg.mode, cfg.max_generators);
    emit_graph_aut_result_json(std::cout, result);
    return result.ok ? 0 : 1;
  } catch (const std::exception &ex) {
    emit_graph_aut_result_json(std::cout, make_graph_aut_error(ex.what()));
    if (!cfg.quiet) {
      std::cerr << "[graph_aut] error: " << ex.what() << "\n";
    }
    return 1;
  }
}
