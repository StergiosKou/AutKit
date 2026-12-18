// Shared CSS-logical run-control parsing. Callers pass explicit values; adapters
// resolve them before they release the Python GIL.
#pragma once

#include <cctype>
#include <stdexcept>
#include <string>

#include "../parallel/omp_threads.hpp"
#include "css_logical_native_types.hpp"

namespace css_logical_native {

// "auto" (0) selects storage automatically, "dense" (1) materializes the
// logical orbit, and "compact" (-1) forces the parity-phase quotient.
inline int css_logical_action_storage_mode(const std::string &raw) {
  std::string mode = raw;
  for (char &value : mode) {
    value = static_cast<char>(
        std::tolower(static_cast<unsigned char>(value)));
  }
  if (mode.empty() || mode == "auto") {
    return 0;
  }
  if (mode == "dense") {
    return 1;
  }
  if (mode == "compact") {
    return -1;
  }
  throw std::runtime_error(
      "action storage must be one of: auto, dense, compact; got '" + raw + "'");
}

inline CssLogicalRunControls css_logical_run_controls(
    const std::string &action_storage,
    int threads) {
  if (threads < -1) {
    throw std::invalid_argument("threads must be >= -1");
  }
  CssLogicalRunControls controls;
  controls.action_storage_mode = css_logical_action_storage_mode(action_storage);
  controls.thread_override = threads;
  return controls;
}

using native_parallel::ScopedOmpThreads;

}  // namespace css_logical_native
