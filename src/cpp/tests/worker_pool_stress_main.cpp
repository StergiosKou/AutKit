// Shared GE/Stern pool contracts under ASan/UBSan/TSan.
void worker_pool_test_before_enqueue();
#define AUTKIT_WORKER_POOL_TEST_BEFORE_ENQUEUE worker_pool_test_before_enqueue
#include "../core/low_weight/threading.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static thread_local std::function<void()> enqueue_test_hook;

void worker_pool_test_before_enqueue() {
  if (enqueue_test_hook) enqueue_test_hook();
}

namespace {
int g_failures = 0;

enum class PoolApi { Indexed, Chunks };

const char *api_name(PoolApi api) {
  return api == PoolApi::Indexed ? "run_indexed" : "parallel_chunks";
}

void check(bool condition, PoolApi api, const std::string &message) {
  std::fprintf(condition ? stdout : stderr, "%s: %s: %s\n",
               condition ? "PASS" : "FAIL", api_name(api), message.c_str());
  if (!condition) ++g_failures;
}

template <typename Fn>
void run_workers(low_weight::WorkerPool &pool, PoolApi api, Fn &&fn) {
  if (api == PoolApi::Indexed) {
    pool.run_indexed(4, std::forward<Fn>(fn));
  } else {
    pool.parallel_chunks(997U, 4, [&](std::size_t, std::size_t, int worker) { fn(worker); });
  }
}

void test_pool_lifetime(PoolApi api) {
  { low_weight::WorkerPool idle(4); }
  bool valid = true;
  for (int repeat = 0; repeat < 50; ++repeat) {
    low_weight::WorkerPool pool(4);
    std::array<std::atomic<int>, 4> visits{{0, 0, 0, 0}};
    run_workers(pool, api, [&](int worker) {
      visits[static_cast<std::size_t>(worker)].fetch_add(1, std::memory_order_relaxed);
    });
    for (const auto &count : visits) valid = valid && count.load() == 1;
  }
  check(valid, api, "idle and repeated lifetimes complete every worker exactly once");
}

void test_exceptions_and_reuse(PoolApi api) {
  for (int failing_worker : {0, 2}) {
    low_weight::WorkerPool pool(4);
    bool caught = false;
    std::atomic<int> completed{0};
    try {
      run_workers(pool, api, [&](int worker) {
        if (worker == failing_worker) throw std::runtime_error("worker failed");
        completed.fetch_add(1, std::memory_order_relaxed);
      });
    } catch (const std::runtime_error &error) {
      caught = std::string(error.what()) == "worker failed";
    }
    const bool drained = completed.load() == 3;
    completed.store(0);
    run_workers(pool, api, [&](int) { completed.fetch_add(1, std::memory_order_relaxed); });
    check(caught && drained && completed.load() == 4, api,
          failing_worker == 0 ? "caller error drains work and permits reuse"
                              : "background error drains work and permits reuse");
  }
}

void test_nested_calls() {
  low_weight::WorkerPool pool(4);
  std::atomic<int> total{0};
  pool.run_indexed(4, [&](int) {
    low_weight::WorkerPool inner(2);
    inner.parallel_chunks(2U, 2, [&](std::size_t begin, std::size_t end, int) {
      total.fetch_add(static_cast<int>(end - begin), std::memory_order_relaxed);
    });
  });
  check(total.load() == 8, PoolApi::Indexed, "nested calls into a separate chunk pool");
}

void test_concurrent_calls(PoolApi api, bool mixed_apis = false) {
  low_weight::WorkerPool pool(4);
  std::atomic<int> total{0};
  std::vector<std::thread> callers;
  callers.reserve(4);
  for (int caller = 0; caller < 4; ++caller) {
    callers.emplace_back([&]() {
      auto run = [&](PoolApi selected) {
        if (selected == PoolApi::Indexed) {
          pool.run_indexed(4, [&](int) { total.fetch_add(1, std::memory_order_relaxed); });
        } else {
          pool.parallel_chunks(400U, 4, [&](std::size_t begin, std::size_t end, int) {
            total.fetch_add(static_cast<int>(end - begin), std::memory_order_relaxed);
          });
        }
      };
      run(api);
      if (mixed_apis) run(api == PoolApi::Indexed ? PoolApi::Chunks : PoolApi::Indexed);
    });
  }
  // Join every caller before the owning pool leaves scope.
  for (auto &caller : callers) caller.join();
  const int per_caller = mixed_apis ? 4 + 400 : api == PoolApi::Indexed ? 4 : 400;
  check(total.load() == 4 * per_caller, api,
        mixed_apis ? "concurrent callers complete both APIs" : "concurrent callers complete all work");
}

void test_worker_pool_submission_failure_drains_and_stays_usable(PoolApi api) {
  low_weight::WorkerPool pool(4);
  std::promise<void> task_started;
  std::promise<void> submission_failed;
  std::promise<void> allow_task_finish;
  std::promise<void> call_returned;
  auto started = task_started.get_future();
  auto failed = submission_failed.get_future();
  auto finish = allow_task_finish.get_future().share();
  auto returned = call_returned.get_future();
  std::atomic<int> completed{0};
  auto task = [&](int) {
    task_started.set_value();
    finish.wait();
    completed.fetch_add(1, std::memory_order_relaxed);
  };
  bool caught = false;
  std::thread caller([&]() {
    int submissions = 0;
    enqueue_test_hook = [&]() {
      if (++submissions == 2) {
        started.wait();
        submission_failed.set_value();
        throw std::bad_alloc();
      }
    };
    try {
      run_workers(pool, api, task);
    } catch (const std::bad_alloc &) {
      caught = true;
    }
    enqueue_test_hook = {};
    call_returned.set_value();
  });
  // Keep the accepted task blocked while observing the failed submission.
  // Releasing it immediately would let an unsafe unwind win this test's race.
  failed.wait();
  const bool waited_for_task = returned.wait_for(std::chrono::milliseconds(50)) ==
                               std::future_status::timeout;
  allow_task_finish.set_value();
  caller.join();
  check(caught && waited_for_task && completed.load() == 1, api,
        "submission failure drains accepted tasks before rethrow");
  completed.store(0);
  run_workers(pool, api, [&](int) { completed.fetch_add(1, std::memory_order_relaxed); });
  check(completed.load() == 4, api, "reusable after submission allocation failure");
}

void test_chunk_ranges() {
  low_weight::WorkerPool pool(4);
  for (std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{997},
                           static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U,
                           std::numeric_limits<std::size_t>::max()}) {
    std::array<std::size_t, 4> begins{}, ends{};
    std::atomic<int> callbacks{0};
    // No element allocation: these are logical ranges, including SIZE_MAX.
    pool.parallel_chunks(count, 4, [&](std::size_t begin, std::size_t end, int worker) {
      begins[static_cast<std::size_t>(worker)] = begin;
      ends[static_cast<std::size_t>(worker)] = end;
      callbacks.fetch_add(1, std::memory_order_relaxed);
    });
    const auto used = static_cast<std::size_t>(callbacks.load());
    bool contiguous = used == std::min(count, std::size_t{4}) &&
                      (used == 0U || (begins.front() == 0U && ends[used - 1U] == count));
    for (std::size_t index = 0; contiguous && index < used; ++index) {
      contiguous = begins[index] < ends[index] && (index == 0U || begins[index] == ends[index - 1U]);
    }
    check(contiguous, PoolApi::Chunks,
          "exact contiguous coverage for count=" + std::to_string(count));
  }
}

}  // namespace

int main() {
  for (PoolApi api : {PoolApi::Indexed, PoolApi::Chunks}) {
    test_pool_lifetime(api);
    test_exceptions_and_reuse(api);
    test_worker_pool_submission_failure_drains_and_stays_usable(api);
    test_concurrent_calls(api);
  }
  test_concurrent_calls(PoolApi::Indexed, true);
  test_nested_calls();
  test_chunk_ranges();
  if (g_failures) {
    std::fprintf(stderr, "%d worker-pool stress case(s) FAILED\n", g_failures);
    return 1;
  }
  std::fprintf(stdout, "all worker-pool stress cases PASSED\n");
  return 0;
}
