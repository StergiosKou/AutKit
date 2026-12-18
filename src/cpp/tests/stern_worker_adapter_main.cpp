// Integration checks for Stern's private adapter, without repeating pool stress.
#include <stdexcept>

namespace {
int g_fault_index = -1;  // run_states index whose worker throws; -1 for none
void run_states_test_before_run(int index) {
  if (index == g_fault_index) throw std::runtime_error("injected worker fault");
}
}  // namespace
#define AUTKIT_RUN_STATES_TEST_BEFORE_RUN run_states_test_before_run
#include "../core/low_weight/stern_low_weight.cpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <limits>

namespace {
int g_failures = 0;

void check(bool condition, const char *message) {
  std::fprintf(condition ? stdout : stderr, "%s: %s\n", condition ? "PASS" : "FAIL", message);
  if (!condition) ++g_failures;
}

void test_serial_adapter() {
  int calls = 0;
  bool full_range = false;
  parallel_chunks(nullptr, 0U, 4, [&](std::size_t, std::size_t, int) { ++calls; });
  check(calls == 0, "Stern adapter: empty range is a no-op");
  parallel_chunks(nullptr, 997U, 4, [&](std::size_t begin, std::size_t end, int worker) {
    ++calls;
    full_range = begin == 0U && end == 997U && worker == 0;
  });
  check(calls == 1 && full_range, "Stern adapter: absent pool runs one full serial range");
}

void test_pooled_adapter_count_width() {
  low_weight::WorkerPool pool(4);
  std::atomic<int> callbacks{0};
  parallel_chunks(&pool, 0U, 4, [&](std::size_t, std::size_t, int) { ++callbacks; });
  check(callbacks.load() == 0, "Stern adapter: empty pooled range is a no-op");

  for (std::size_t count : {static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U,
                           std::numeric_limits<std::size_t>::max()}) {
    std::array<std::size_t, 4> begins{}, ends{};
    callbacks.store(0);
    // Inspect logical ranges without allocating INT_MAX/SIZE_MAX elements.
    parallel_chunks(&pool, count, 4, [&](std::size_t begin, std::size_t end, int worker) {
      begins[static_cast<std::size_t>(worker)] = begin;
      ends[static_cast<std::size_t>(worker)] = end;
      callbacks.fetch_add(1, std::memory_order_relaxed);
    });
    bool forwarded = callbacks.load() == 4 && begins.front() == 0U && ends.back() == count;
    for (std::size_t index = 0; forwarded && index < begins.size(); ++index) {
      forwarded = begins[index] < ends[index] &&
                  (index == 0U || begins[index] == ends[index - 1U]);
    }
    check(forwarded, "Stern adapter: count wider than int reaches the shared pool unchanged");
  }
}
struct CountState {
  int runs = 0;
};

void test_run_states_rethrows_a_worker_fault() {
  for (const int fault : {-1, 3}) {
    g_fault_index = fault;
    CountState merged;
    bool caught = false;
    try {
      low_weight::run_states_merged_in_order(
          8, 4, merged, [](CountState &local, int) { local.runs = 1; },
          [](CountState &into, CountState &&local) { into.runs += local.runs; });
    } catch (const std::runtime_error &) {
      caught = true;
    }
    check(fault < 0 ? (!caught && merged.runs == 8) : caught,
          fault < 0 ? "run_states: every state merges without a fault"
                    : "run_states: a worker fault is rethrown after the parallel region");
  }
  g_fault_index = -1;
}
}  // namespace

int main() {
  test_serial_adapter();
  test_pooled_adapter_count_width();
  test_run_states_rethrows_a_worker_fault();
  if (g_failures) {
    std::fprintf(stderr, "%d Stern worker-adapter case(s) FAILED\n", g_failures);
    return 1;
  }
  std::fprintf(stdout, "all Stern worker-adapter cases PASSED\n");
  return 0;
}
