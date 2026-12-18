// A timed dense nauty search stops at its deadline, a Traces search is never cut, and every other search is untouched
// by the kill timer.
//
// Run under ThreadSanitizer and AddressSanitizer (make sanitize-cpp-tests, make tsan). A twisted Cai-Furer-Immerman
// graph over a random cubic graph keeps dense nauty searching for seconds: with a short deadline it must return
// "timeout" soon after it, and a search after it must find the whole group, so the kill request was cleared. Traces
// on the same graph under the same deadline runs to its end (a cut Traces search frees none of its state). Small timed
// searches, finishing before their deadline or racing it, must give the untimed group. A set kill request does not cut
// an untimed search, a limit whose deadline saturates (1e10 s) does not spin the timer, the timer thread exits once
// idle, and a child forked while the timer runs starts with a working timer of its own.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <thread>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#else
#include <dirent.h>
#endif

extern "C" {
#include "nauty.h"
}

#include "../core/graph/graph_native_types.hpp"

namespace {

// Memcheck serializes the timer and search threads. Allow for its scheduling delay
// while still requiring the real deadline to interrupt the long search.
#ifndef DEADLINE_TEST_SLACK_SEC
#define DEADLINE_TEST_SLACK_SEC 1
#endif
constexpr double deadline_slack_sec = DEADLINE_TEST_SLACK_SEC;
int failures = 0;

void expect(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

// A random simple cubic graph on `n` vertices (pairing model, resampled until simple).
std::vector<std::pair<int, int>> random_cubic(int n, unsigned seed) {
  std::mt19937 rng(seed);
  for (;;) {
    std::vector<int> stubs;
    for (int v = 0; v < n; ++v) {
      stubs.insert(stubs.end(), 3, v);
    }
    std::shuffle(stubs.begin(), stubs.end(), rng);
    std::vector<std::pair<int, int>> edges;
    std::map<std::pair<int, int>, int> seen;
    bool simple = true;
    for (std::size_t i = 0; i < stubs.size() && simple; i += 2) {
      const int a = std::min(stubs[i], stubs[i + 1]);
      const int b = std::max(stubs[i], stubs[i + 1]);
      simple = a != b && seen.emplace(std::make_pair(a, b), 0).second;
      edges.emplace_back(a, b);
    }
    if (simple) {
      return edges;
    }
  }
}

// The Cai-Furer-Immerman graph over a cubic base graph, twisted on its first edge.
GraphData cfi_graph(int base_vertices, unsigned seed) {
  const auto base = random_cubic(base_vertices, seed);
  std::vector<std::vector<int>> incident(static_cast<std::size_t>(base_vertices));
  for (int k = 0; k < static_cast<int>(base.size()); ++k) {
    incident[static_cast<std::size_t>(base[static_cast<std::size_t>(k)].first)].push_back(k);
    incident[static_cast<std::size_t>(base[static_cast<std::size_t>(k)].second)].push_back(k);
  }
  std::map<std::tuple<int, int, int>, int> ends;  // (vertex, edge, bit) -> its vertex
  GraphData g;
  auto end_vertex = [&](int v, int e, int bit) {
    const auto key = std::make_tuple(v, e, bit);
    const auto found = ends.find(key);
    if (found != ends.end()) {
      return found->second;
    }
    ends.emplace(key, g.n_vertices);
    return g.n_vertices++;
  };
  for (int v = 0; v < base_vertices; ++v) {
    const auto &inc = incident[static_cast<std::size_t>(v)];
    for (int bits = 0; bits < 8; ++bits) {
      if (__builtin_popcount(static_cast<unsigned>(bits)) % 2 != 0) {
        continue;
      }
      const int middle = g.n_vertices++;
      for (int j = 0; j < 3; ++j) {
        g.edges.emplace_back(middle, end_vertex(v, inc[static_cast<std::size_t>(j)], (bits >> j) & 1));
      }
    }
  }
  for (int k = 0; k < static_cast<int>(base.size()); ++k) {
    for (int bit = 0; bit < 2; ++bit) {
      const int other = k == 0 ? bit ^ 1 : bit;
      g.edges.emplace_back(end_vertex(base[static_cast<std::size_t>(k)].first, k, bit),
                           end_vertex(base[static_cast<std::size_t>(k)].second, k, other));
    }
  }
  g.colors.assign(static_cast<std::size_t>(g.n_vertices), 0);
  return g;
}

// A Gurevich-Shelah multipede: a pair of feet per segment, and per random triple of segments an even-parity gadget
// of four vertices. Its parity constraints defeat refinement, so Traces branches through many search-tree nodes. The
// triples are drawn from mt19937's raw output (std::shuffle differs between standard libraries), so every platform
// searches the same graph.
GraphData multipede(int segments, unsigned seed) {
  std::mt19937 rng(seed);
  GraphData g;
  g.n_vertices = 2 * segments;
  for (int v = 0; v < segments; ++v) {
    g.colors.insert(g.colors.end(), 2, v);
  }
  std::vector<int> pick(static_cast<std::size_t>(segments));
  for (int w = 0; w < segments; ++w) {
    std::iota(pick.begin(), pick.end(), 0);
    for (std::size_t i = 0; i < 3U; ++i) {
      std::swap(pick[i], pick[i + rng() % (pick.size() - i)]);
    }
    for (const int mask : {0, 3, 5, 6}) {
      g.colors.push_back(segments + w);
      for (int i = 0; i < 3; ++i) {
        g.edges.emplace_back(g.n_vertices, 2 * pick[static_cast<std::size_t>(i)] + ((mask >> i) & 1));
      }
      ++g.n_vertices;
    }
  }
  return g;
}

GraphData cycle(int n) {
  GraphData g;
  g.n_vertices = n;
  g.colors.assign(static_cast<std::size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    g.edges.emplace_back(i, (i + 1) % n);
  }
  return g;
}

double seconds_since(autkit_clock::Clock::time_point started) {
  return std::chrono::duration<double>(autkit_clock::Clock::now() - started).count();
}

// The process's operating-system threads.
int thread_count() {
#if defined(__APPLE__)
  thread_act_array_t threads = nullptr;
  mach_msg_type_number_t count = 0;
  if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) {
    return -1;
  }
  for (mach_msg_type_number_t i = 0; i < count; ++i) {
    mach_port_deallocate(mach_task_self(), threads[i]);
  }
  vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads), count * sizeof(thread_act_t));
  return static_cast<int>(count);
#else
  DIR *dir = opendir("/proc/self/task");
  if (dir == nullptr) {
    return -1;
  }
  int count = 0;
  while (const dirent *entry = readdir(dir)) {
    count += entry->d_name[0] != '.';
  }
  closedir(dir);
  return count;
#endif
}

// Waits up to `seconds` for the process to have `want` threads.
bool threads_drop_to(int want, double seconds) {
  const auto started = autkit_clock::Clock::now();
  while (thread_count() != want) {
    if (seconds_since(started) > seconds) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return true;
}

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GRAPH_DEADLINE_TSAN 1
#endif
#endif
#if defined(__SANITIZE_THREAD__)
#define GRAPH_DEADLINE_TSAN 1
#endif

}  // namespace

int main() {
  // 1. A long dense search stops at its deadline; the next untimed search on a small graph is whole.
  const GraphData hard = cfi_graph(120, 1U);
  for (const double limit : {0.02, 0.2}) {
    const auto started = autkit_clock::Clock::now();
    const GraphAutResult cut = run_graph_aut_core(hard, "nauty", "dense", 0, GraphBuildClock(limit));
    const double elapsed = seconds_since(started);
    expect(cut.status == "timeout", "dense search at " + std::to_string(limit) + " s: status " + cut.status);
    expect(elapsed < limit + deadline_slack_sec, "dense search at " + std::to_string(limit) + " s took " + std::to_string(elapsed));
  }
  // 2. Small searches, timed and finishing early, timed so the timer races the end, and untimed, give one group.
  const GraphData small = cycle(12);
  for (const char *mode : {"dense", "traces"}) {
    const GraphAutResult whole = run_graph_aut_core(small, "nauty", mode, 64);
    expect(whole.ok && whole.order == "24", std::string(mode) + " untimed order " + whole.order);
    for (int round = 0; round < 200; ++round) {
      const double limit = round % 2 == 0 ? 30.0 : 1e-5 * (round % 7 + 1);
      const GraphAutResult timed = run_graph_aut_core(small, "nauty", mode, 64, GraphBuildClock(limit));
      expect(timed.status == "timeout" || (timed.ok && timed.order == "24" && timed.generators == whole.generators),
             std::string(mode) + " timed round " + std::to_string(round) + ": " + timed.status + " " + timed.order);
    }
  }
  // 3. After the cut searches the kill request is clear: a long-limit search of the hard graph's small cousin ends ok.
  const GraphAutResult after = run_graph_aut_core(cfi_graph(20, 1U), "nauty", "dense", 0, GraphBuildClock(60.0));
  expect(after.ok, "search after the cuts: " + after.status + " " + after.message);
  // 4. Traces is never cut: a multipede it searches for 0.15 s gives the untimed group at a 0.02 s deadline.
  const GraphData branching = multipede(100, 5U);  // order 32; 0.15 s at -O1 on an M4 (libc++ and libstdc++)
  const GraphAutResult traces_whole = run_graph_aut_core(branching, "nauty", "traces", 0);
  const GraphAutResult traces_timed = run_graph_aut_core(branching, "nauty", "traces", 0, GraphBuildClock(0.02));
  expect(traces_whole.ok && traces_timed.ok && traces_timed.order == traces_whole.order,
         "timed traces search: " + traces_timed.status + " " + traces_timed.order + ", untimed " + traces_whole.order);
  // 5. A kill request left set (as a fork inside a timed search copies it) does not cut an untimed search.
  for (const char *mode : {"dense", "traces"}) {
    __atomic_store_n(&nauty_kill_request, 1, __ATOMIC_SEQ_CST);
    const GraphAutResult stale = run_graph_aut_core(small, "nauty", mode, 64);
    expect(stale.ok && stale.order == "24", std::string(mode) + " untimed search after a set request: " + stale.status);
  }
  // 6. A limit whose deadline saturates at the clock's maximum waits like any other (libstdc++ spun on it, and the
  //    search could not take the timer's mutex to disarm it).
  for (const double limit : {1e10, 1e300}) {
    const auto started = autkit_clock::Clock::now();
    GraphAutResult far;
    for (int round = 0; round < 20; ++round) {
      far = run_graph_aut_core(cfi_graph(20, 1U), "nauty", "dense", 0, GraphBuildClock(limit));
    }
    expect(far.ok && seconds_since(started) < 30.0,
           "search at " + std::to_string(limit) + " s: " + far.status + " after " + std::to_string(seconds_since(started)));
  }
  // 7. The idle timer thread exits, so the process is left with the threads it had without it (a sanitizer may run
  //    a thread of its own, so the count is taken while the timer runs).
  run_graph_aut_core(small, "nauty", "dense", 64, GraphBuildClock(30.0));
  const int with_timer = thread_count();
  expect(threads_drop_to(with_timer - 1, 5.0),
         "the idle timer thread did not exit: " + std::to_string(thread_count()) + " threads, " +
             std::to_string(with_timer) + " with it");
  // 8. A child forked by a plain fork() (no Python hook) while the timer thread runs: its untimed search is whole and
  //    its timed search is cut by a timer of its own. ThreadSanitizer stops a child of a multi-threaded process that
  //    starts a thread, so there the fork waits for the timer thread to exit.
  run_graph_aut_core(small, "nauty", "dense", 64, GraphBuildClock(30.0));
#if defined(GRAPH_DEADLINE_TSAN)
  expect(threads_drop_to(with_timer - 1, 5.0), "the idle timer thread did not exit before the fork");
#endif
  std::fflush(nullptr);
  const pid_t child = ::fork();
  if (child == 0) {
    const GraphAutResult untimed = run_graph_aut_core(small, "nauty", "dense", 64);
    const auto started = autkit_clock::Clock::now();
    const GraphAutResult cut = run_graph_aut_core(hard, "nauty", "dense", 0, GraphBuildClock(0.05));
    const bool ok = untimed.ok && untimed.order == "24" && cut.status == "timeout" && seconds_since(started) < 0.05 + deadline_slack_sec;
    if (!ok) {
      std::fprintf(stderr, "FAIL: forked child: untimed %s, timed %s\n", untimed.status.c_str(), cut.status.c_str());
    }
    std::fflush(nullptr);
    ::_exit(ok ? 0 : 1);
  }
  int child_status = 0;
  expect(child > 0 && ::waitpid(child, &child_status, 0) == child && WIFEXITED(child_status) &&
             WEXITSTATUS(child_status) == 0,
         "forked child failed");
  if (failures != 0) {
    return 1;
  }
  std::printf("graph search deadline: ok\n");
  return 0;
}
