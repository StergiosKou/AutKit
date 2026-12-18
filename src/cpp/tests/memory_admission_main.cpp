// The logical-class-chain order and the in-process Desauto solver admit their
// storage before allocating it: every heap allocation is counted through the
// global operator new, and the bytes live at once during a call never exceed
// the call's byte budget (beyond the stop's own exception message), whether
// the call stops at its budget or returns its unlimited result.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <string>
#include <vector>

#include "core/desauto/in_process_desauto.hpp"
#include "core/logical/action_order.hpp"

namespace {

std::atomic<std::uint64_t> live_bytes{0U};
std::atomic<std::uint64_t> peak_bytes{0U};
constexpr std::size_t kHeader = 16U;

void *counted_allocate(std::size_t size) {
  void *block = std::malloc(size + kHeader);
  if (block == nullptr) {
    throw std::bad_alloc();
  }
  *static_cast<std::size_t *>(block) = size;
  const std::uint64_t now = live_bytes.fetch_add(size) + size;
  std::uint64_t peak = peak_bytes.load();
  while (now > peak && !peak_bytes.compare_exchange_weak(peak, now)) {
  }
  return static_cast<char *>(block) + kHeader;
}

void counted_release(void *pointer) noexcept {
  if (pointer == nullptr) {
    return;
  }
  void *block = static_cast<char *>(pointer) - kHeader;
  live_bytes.fetch_sub(*static_cast<std::size_t *>(block));
  std::free(block);
}

}  // namespace

void *operator new(std::size_t size) { return counted_allocate(size); }
void *operator new[](std::size_t size) { return counted_allocate(size); }
void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return counted_allocate(size);
  } catch (...) {
    return nullptr;
  }
}
void *operator new[](std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return counted_allocate(size);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void *pointer) noexcept { counted_release(pointer); }
void operator delete[](void *pointer) noexcept { counted_release(pointer); }
void operator delete(void *pointer, std::size_t) noexcept { counted_release(pointer); }
void operator delete[](void *pointer, std::size_t) noexcept { counted_release(pointer); }

namespace {

// The message of a budget stop is allocated once the stop is decided.
constexpr std::uint64_t kStopMessageBytes = 256U;

struct Outcome {
  std::optional<std::string> value;  // the result, when the call finished
  bool stopped = false;              // the call stopped at its memory budget
  std::uint64_t peak = 0U;           // the most bytes the call held at once
};

template <class Call>
Outcome measure(Call &&call) {
  Outcome out;
  const std::uint64_t base = live_bytes.load();
  peak_bytes.store(base);
  try {
    out.value = call();
  } catch (const permutation_group::BudgetExceeded &ex) {
    if (ex.timed_out) {
      std::printf("unexpected time stop\n");
      std::exit(1);
    }
    out.stopped = true;
  }
  out.peak = peak_bytes.load() - base;
  return out;
}

bool within(const Outcome &out, std::uint64_t budget, const char *what) {
  const std::uint64_t allowed = budget + (out.stopped ? kStopMessageBytes : 0U);
  if (out.peak > allowed) {
    std::printf("%s held %llu bytes with a %llu-byte budget\n", what, static_cast<unsigned long long>(out.peak),
                static_cast<unsigned long long>(budget));
    return false;
  }
  return true;
}

// --- logical-class-chain order ---------------------------------------------

struct OrderCase {
  std::size_t rows;
  std::size_t cols;
  std::vector<std::uint8_t> logicals;
  std::vector<std::int64_t> perms;
};

// I_size as the logical rows of a code on size/2 qubits, with the cyclic qubit
// shift as its one tripled-QPCM generator.
OrderCase identity_with_shift(std::size_t size) {
  OrderCase c{size, size, std::vector<std::uint8_t>(size * size, 0U), {}};
  for (std::size_t i = 0; i < size; ++i) c.logicals[i * size + i] = 1U;
  const std::size_t n = size / 2U;
  for (std::size_t b = 0; b < 3U; ++b) {
    for (std::size_t q = 0; q < n; ++q) c.perms.push_back(static_cast<std::int64_t>(b * n + (q + 1U) % n));
  }
  return c;
}

Outcome order(const OrderCase &c, std::uint64_t max_bytes) {
  return measure([&]() -> std::optional<std::string> {
    const std::uint64_t max_entries = max_bytes == 0U ? 0U : std::max<std::uint64_t>(1U, max_bytes / sizeof(int));
    permutation_group::GroupBudget budget(0U, max_entries, 0.0);
    const std::size_t degree = 3U * (c.cols / 2U);
    const auto result = logical_action_order::bounded_logical_action_order(
        c.logicals.data(), c.rows, c.cols, c.perms.data(), c.perms.size() / degree, degree, 1U << 20U, 1U, budget);
    return result.order;
  });
}

bool order_cases() {
  // A large action under a small budget stops before the action is built.
  const OrderCase wide = identity_with_shift(3000U);
  const Outcome stopped = order(wide, 1U << 20U);
  if (!stopped.stopped) {
    std::printf("the 3000-row action ran within 1 MiB\n");
    return false;
  }
  if (!within(stopped, 1U << 20U, "the 3000-row logical order")) return false;
  // Every budget either stops within itself or returns the unlimited order.
  const OrderCase small = identity_with_shift(16U);
  const Outcome unlimited = order(small, 0U);
  if (!unlimited.value.has_value() || *unlimited.value != "8") {
    std::printf("unexpected unlimited logical order\n");
    return false;
  }
  bool fitted = false;
  for (std::uint64_t bytes = 64U; bytes <= (1U << 22U); bytes += bytes / 4U) {
    const Outcome bounded = order(small, bytes);
    if (!within(bounded, bytes, "the 16-row logical order")) return false;
    if (bounded.value.has_value()) {
      if (*bounded.value != *unlimited.value) return false;
      fitted = true;
    }
  }
  if (!fitted) {
    std::printf("no budget fitted the 16-row logical order\n");
    return false;
  }
  return true;
}

// --- in-process Desauto ------------------------------------------------------

using in_process_desauto::InProcessCodeAutSolver;
using in_process_desauto::Mask256;

Outcome desauto(const std::vector<Mask256> &rows, std::size_t degree, std::uint64_t max_bytes) {
  return measure([&]() -> std::optional<std::string> {
    InProcessCodeAutSolver solver(degree, rows, rows, 0.0, in_process_desauto::kInProcessDefaultMaxNodes, max_bytes);
    return solver.solve_cayley_text();
  });
}

// `count` disjoint coordinate pairs.
std::vector<Mask256> pairs(int count) {
  std::vector<Mask256> rows(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    rows[static_cast<std::size_t>(i)].set(2 * i);
    rows[static_cast<std::size_t>(i)].set(2 * i + 1);
  }
  return rows;
}

bool desauto_cases() {
  // Degree 256: the column vectors alone take 8 KiB, so 4 KiB stops before them.
  const std::vector<Mask256> wide = pairs(128);
  const Outcome stopped = desauto(wide, 256U, 4096U);
  if (!stopped.stopped) {
    std::printf("the degree-256 solver ran within 4 KiB\n");
    return false;
  }
  if (!within(stopped, 4096U, "the degree-256 solver")) return false;
  for (const int count : {4, 6}) {
    const std::vector<Mask256> rows = pairs(count);
    const auto degree = static_cast<std::size_t>(2 * count);
    const Outcome unlimited = desauto(rows, degree, 0U);
    if (!unlimited.value.has_value()) {
      std::printf("the unlimited solver gave no result\n");
      return false;
    }
    bool fitted = false;
    for (std::uint64_t bytes = 64U; bytes <= (1U << 22U); bytes += bytes / 4U) {
      const Outcome bounded = desauto(rows, degree, bytes);
      if (!within(bounded, bytes, "the pairs solver")) return false;
      if (bounded.value.has_value()) {
        if (*bounded.value != *unlimited.value) return false;
        fitted = true;
      } else if (!bounded.stopped) {
        std::printf("the bounded solver gave up without a stop\n");
        return false;
      }
    }
    if (!fitted) {
      std::printf("no budget fitted the pairs solver\n");
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!order_cases() || !desauto_cases()) return 1;
  std::printf("memory admission passed\n");
  return 0;
}
