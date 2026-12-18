// Shared zero-work-when-disabled profiling timer for the CSS-logical native cores.
#pragma once

#include <chrono>
#include "../algebra/deadline_clock.hpp"

namespace css_logical_native {

class OptionalProfileTimer {
 public:
  explicit OptionalProfileTimer(bool enabled)
      : enabled_(enabled),
        start_(enabled ? Clock::now() : Clock::time_point{}) {}

  double elapsed_seconds() const {
    if (!enabled_) {
      return 0.0;
    }
    return std::chrono::duration<double>(Clock::now() - start_).count();
  }

 private:
  using Clock = autkit_clock::Clock;

  bool enabled_ = false;
  Clock::time_point start_{};
};

}  // namespace css_logical_native
