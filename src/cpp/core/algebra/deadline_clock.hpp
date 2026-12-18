// The one clock of every native time budget, deadline and elapsed time.
//
// Python bounds a call with time.monotonic(), which stops while the system sleeps (mach_absolute_time on macOS,
// CLOCK_MONOTONIC on Linux), and hands each native stage a budget cut from what is left. A native timer has to read
// the same kind of clock, or a sleep spends the budget on one side only: libc++'s std::chrono::steady_clock reads
// CLOCK_MONOTONIC_RAW on macOS, which counts sleep, so after a laptop slept a search cutoff or a Desauto timeout ran
// out early (a Desauto run returned a timeout 34 s into a 60 s call). Clock reads CLOCK_UPTIME_RAW there, the
// clock mach_absolute_time counts, and steady_clock elsewhere (CLOCK_MONOTONIC, which excludes suspend on Linux).
// tests/repository/test_deadline_clock.py keeps every other native file off steady_clock and checks that a budget
// started here ends where the Python deadline does.
#pragma once

#include <chrono>
#include <cstdint>
#if defined(__APPLE__)
#include <time.h>
#endif

namespace autkit_clock {

struct Clock {
  using duration = std::chrono::nanoseconds;
  using rep = duration::rep;
  using period = duration::period;
  using time_point = std::chrono::time_point<Clock, duration>;
  static constexpr bool is_steady = true;

  static time_point now() noexcept {
#if defined(__APPLE__)
    return time_point(duration(static_cast<rep>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))));
#else
    return time_point(std::chrono::duration_cast<duration>(std::chrono::steady_clock::now().time_since_epoch()));
#endif
  }
};

inline Clock::time_point now() noexcept { return Clock::now(); }

}  // namespace autkit_clock
