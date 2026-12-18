// Exercise actual OpenMP execution and drain-before-rethrow ownership.
#include "../core/parallel/for_each_index.hpp"
#include <atomic>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

int main() {
  std::vector<int> serial;
  native_parallel::for_each_index(8, false, [&](int i) { serial.push_back(i); });
  for (int i = 0; i < 8; ++i) {
    if (serial[static_cast<std::size_t>(i)] != i) return 1;
  }
  bool caught = false;
  try {
    native_parallel::for_each_index(4, false, [](int i) {
      if (i == 1) throw std::runtime_error("serial marker");
    });
  } catch (const std::runtime_error &error) {
    caught = std::string(error.what()) == "serial marker";
  }
  if (!caught) return 2;

#if defined(_OPENMP)
  omp_set_dynamic(0);
  omp_set_num_threads(2);
  std::atomic<unsigned> workers{0};
#endif
  std::vector<int> out(64, -1);
  native_parallel::for_each_index(64, true, [&](int i) {
    out[static_cast<std::size_t>(i)] = i * i;
#if defined(_OPENMP)
    workers.fetch_or(1U << omp_get_thread_num(), std::memory_order_relaxed);
#endif
  });
  for (int i = 0; i < 64; ++i) {
    if (out[static_cast<std::size_t>(i)] != i * i) return 3;
  }
#if defined(_OPENMP)
  if (workers.load() != 3U || omp_get_max_threads() != 2) return 4;
  std::atomic<int> entered{0}, active{0};
  std::atomic<bool> throwing{false}, finished{false};
  struct Active {
    std::atomic<int> &count;
    explicit Active(std::atomic<int> &value) : count(value) { ++count; }
    ~Active() { --count; }
  };
  caught = false;
  try {
    native_parallel::for_each_index(2, true, [&](int i) {
      Active guard(active);
      ++entered;
      while (entered.load() != 2) std::this_thread::yield();
      if (i == 0) {
        throwing.store(true);
        throw std::bad_alloc();
      }
      while (!throwing.load()) std::this_thread::yield();
      finished.store(true);
    });
  } catch (const std::bad_alloc &) {
    caught = true;
  }
  if (!caught || active.load() != 0 || !finished.load()) return 5;
#else
  caught = false;
  try {
    native_parallel::for_each_index(2, true, [](int) { throw std::bad_alloc(); });
  } catch (const std::bad_alloc &) {
    caught = true;
  }
  if (!caught) return 5;
#endif
  native_parallel::for_each_index(64, true, [&](int i) { out[static_cast<std::size_t>(i)] = i; });
  for (int i = 0; i < 64; ++i) {
    if (out[static_cast<std::size_t>(i)] != i) return 6;
  }
  std::cout << "parallel exception ownership passed\n";
}
