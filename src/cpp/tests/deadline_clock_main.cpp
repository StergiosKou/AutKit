// The deadline clock against Python's call deadline (tests/repository/test_deadline_clock.py): prints the clock's
// reading and the deadline checked_math sets for a 2.5 s budget from it, both in seconds on the clock.
#include <chrono>
#include <cstdio>

#include "../core/algebra/checked_math.hpp"
#include "../core/algebra/deadline_clock.hpp"

int main() {
  const autkit_clock::Clock::time_point now = autkit_clock::Clock::now();
  const autkit_clock::Clock::time_point deadline = checked_math::clock_deadline_after_finite(2.5, now);
  std::printf("%.6f %.6f\n", std::chrono::duration<double>(now.time_since_epoch()).count(),
              std::chrono::duration<double>(deadline.time_since_epoch()).count());
  return 0;
}
