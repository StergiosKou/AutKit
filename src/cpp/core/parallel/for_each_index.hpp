// Exception-safe indexed OpenMP work with the caller's scoped or ambient thread policy.
#pragma once

#include <atomic>
#include <exception>
#if defined(_OPENMP)
#include <algorithm>
#include <omp.h>
#endif

namespace native_parallel {

// Thread-local OpenMP team cap used by ScopedOmpThreads so nested calls avoid
// mutating ambient OpenMP state across unrelated threads. Zero defers to the
// ambient omp_get_max_threads().
inline int &scoped_thread_limit_slot() noexcept {
  thread_local int limit = 0;
  return limit;
}

// Preserve the ordinary OpenMP loop schedule and the caller's parallelism
// threshold. A positive `team_cap` bounds the team size alongside any active
// `ScopedOmpThreads` limit (using `omp_get_max_threads()` only when neither is
// set). Each index owns its output; the callable must not share mutable scratch
// between workers. Worker exceptions are caught inside the OpenMP region and
// the first one is rethrown after the join.
template <typename Fn>
inline void for_each_index(int count, bool parallel, int team_cap, Fn &&fn) {
#if defined(_OPENMP)
  const int scoped = scoped_thread_limit_slot();
  const int limit = team_cap > 0
      ? (scoped > 0 ? std::min(scoped, team_cap) : team_cap)
      : (scoped > 0 ? scoped : omp_get_max_threads());
  const int team = std::min(count, limit);
  if (!parallel || count <= 1 || team <= 1 || omp_in_parallel()) {
    for (int index = 0; index < count; ++index) {
      fn(index);
    }
    return;
  }
  std::atomic<bool> failed{false};
  std::exception_ptr error;
#pragma omp parallel for num_threads(team)
  for (int index = 0; index < count; ++index) {
    if (failed.load(std::memory_order_relaxed)) {
      continue;
    }
    try {
      fn(index);
    } catch (...) {
      // Only the first failing worker writes error. The region's implicit
      // join publishes it and drains every callback already in progress.
      if (!failed.exchange(true, std::memory_order_relaxed)) {
        error = std::current_exception();
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
#else
  (void)parallel;
  (void)team_cap;
  for (int index = 0; index < count; ++index) {
    fn(index);
  }
#endif
}

template <typename Fn>
inline void for_each_index(int count, bool parallel, Fn &&fn) {
  for_each_index(count, parallel, 0, std::forward<Fn>(fn));
}

}  // namespace native_parallel
