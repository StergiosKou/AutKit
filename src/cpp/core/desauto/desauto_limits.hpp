// Limits of the Desauto stage, exported by the automorphisms nanobind module:
// the Python planner reads the in-process solver's, and a test pins its own
// copy of Leon's base size (it needs that one on the helper route too).
#pragma once

#include <cstddef>

namespace desauto_limits {

// The in-process solver's largest degree and invariant-row count (the block
// rows each counted once); a run beyond either goes to Leon.
inline constexpr std::size_t kInProcessMaxDegree = 256U;
inline constexpr std::size_t kInProcessMaxInvariantRows = 256U;

// The base size Leon's `large` build compiles in, the one it uses when no
// `-mb` is passed (DEFAULT_LEON_DEFAULT_MAX_BASE_SIZE in scripts/build_leon.sh).
inline constexpr std::size_t kLeonCompiledBaseSize = 128U;

}  // namespace desauto_limits
