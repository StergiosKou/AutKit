// Shared OpenMP thread-count resolution for native kernels and bindings.
// Enforces the library-wide threads >= -1 contract:
//   threads > 0  : explicit OpenMP team size
//   threads == -1: all hardware threads
//   threads == 0 : preserve an active thread-local ScopedOmpThreads cap, or
//                  auto-size to min(omp_get_max_threads(), process quota/affinity)
// Non-OpenMP builds always validate threads >= -1 and return 1.
#pragma once

#include <algorithm>
#include <stdexcept>
#if defined(_OPENMP)
#include <omp.h>
#endif

#include "../low_weight/threading.hpp"
#include "for_each_index.hpp"

namespace native_parallel {

inline int resolve_omp_threads(int requested) {
  if (requested < -1) {
    throw std::invalid_argument("threads must be >= -1");
  }
#if defined(_OPENMP)
  if (requested > 0) {
    return requested;
  }
  if (requested == -1) {
    return std::max(1, low_weight::resolve_worker_threads(-1));
  }
  const int scoped = scoped_thread_limit_slot();
  if (scoped > 0) {
    return scoped;
  }
  return std::max(1, std::min(std::max(1, omp_get_max_threads()),
                              low_weight::resolve_worker_threads(0)));
#else
  (void)requested;
  return 1;
#endif
}

// Applies a thread-local OpenMP team cap for one run and restores the previous
// cap on exit. Non-OpenMP builds still validate requested_threads >= -1 and
// report threads() == 1.
class ScopedOmpThreads {
 public:
  explicit ScopedOmpThreads(int requested_threads)
      : previous_(scoped_thread_limit_slot()),
        effective_(resolve_omp_threads(requested_threads)) {
    scoped_thread_limit_slot() = effective_;
  }

  ~ScopedOmpThreads() {
    scoped_thread_limit_slot() = previous_;
  }

  int threads() const noexcept { return effective_; }

  ScopedOmpThreads(const ScopedOmpThreads &) = delete;
  ScopedOmpThreads &operator=(const ScopedOmpThreads &) = delete;

 private:
  int previous_ = 0;
  int effective_ = 1;
};

}  // namespace native_parallel
