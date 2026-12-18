// The in-process Desauto solver keeps its chain, rows, scratch and search
// states within the byte budget it is given: a budget too small for them stops
// it (the caller then runs Leon), and any budget that fits returns the
// unlimited result.
#include "../core/desauto/in_process_desauto.hpp"

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

using in_process_desauto::InProcessCodeAutSolver;
using in_process_desauto::Mask256;

Mask256 mask(std::initializer_list<int> bits) {
  Mask256 out;
  for (int bit : bits) {
    out.set(bit);
  }
  return out;
}

// `0` when the run stopped at its memory budget.
std::optional<std::string> solve(const std::vector<Mask256> &rows, std::size_t degree, std::uint64_t max_bytes,
                                 bool &stopped) {
  stopped = false;
  try {
    InProcessCodeAutSolver solver(degree, rows, rows, 0.0, in_process_desauto::kInProcessDefaultMaxNodes, max_bytes);
    return solver.solve_cayley_text();
  } catch (const permutation_group::BudgetExceeded &ex) {
    stopped = !ex.timed_out;
    return std::nullopt;
  }
}

}  // namespace

int main() {
  // Four disjoint coordinate pairs: Aut = S_2 wr S_4, order 384.
  const std::vector<Mask256> rows = {mask({0, 1}), mask({2, 3}), mask({4, 5}), mask({6, 7})};
  bool stopped = false;
  const std::optional<std::string> unlimited = solve(rows, 8, 0U, stopped);
  if (!unlimited.has_value() || unlimited->find("384") == std::string::npos) return 1;
  // The solver's own rows and scratch alone exceed 64 bytes.
  if (solve(rows, 8, 64U, stopped).has_value() || !stopped) return 2;
  // Every budget either stops at its limit or returns the unlimited result.
  bool fitted = false;
  for (std::uint64_t bytes = 256U; bytes <= (1U << 20U); bytes *= 2U) {
    const std::optional<std::string> bounded = solve(rows, 8, bytes, stopped);
    if (bounded.has_value()) {
      if (*bounded != *unlimited) return 3;
      fitted = true;
    } else if (!stopped || fitted) {
      return 4;
    }
  }
  if (!fitted) return 5;
  std::cout << "in-process desauto budget passed\n";
  return 0;
}
