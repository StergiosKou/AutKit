// Resource bounds shared by logical-group compilation and queries.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "../algebra/deadline_clock.hpp"

namespace logical_group {
using U64 = std::uint64_t;
using Id = std::uint32_t;
struct ResourceLimit : std::runtime_error { using std::runtime_error::runtime_error; };
// Every bound comes from the caller (Python's Limits.as_native); zero is
// unset and fails validate(), so no native default can apply silently.
struct Limits {
  std::size_t max_orbit = 0, max_total_orbit = 0;
  std::size_t max_strong = 0, max_slp = 0, max_generators = 0;
  U64 max_work = 0;
  double seconds = 0.0;
  void validate() const {
    if (!max_orbit || !max_total_orbit || !max_strong || !max_slp || !max_generators ||
        !max_work || !std::isfinite(seconds) || seconds <= 0 ||
        max_orbit > std::numeric_limits<Id>::max() || max_slp > std::numeric_limits<Id>::max())
      throw std::invalid_argument("resource limits must be positive, finite, and representable");
  }
};
struct SharedBudget {
  alignas(128) std::atomic<U64> work{0};
  alignas(128) std::atomic<bool> cancelled{false};
  std::size_t workers = 1;
};
struct Budget {
  using Clock = autkit_clock::Clock;
  Limits limits;
  U64 work = 0, products = 0, actions = 0, shared_credit = 0;
  Clock::time_point start;
  SharedBudget* shared;
  explicit Budget(Limits l, Clock::time_point begun=Clock::now(), SharedBudget* batch=nullptr)
      : limits(l), start(begun), shared(batch) { l.validate(); }
  Budget(const Budget&) = delete;
  Budget& operator=(const Budget&) = delete;
  Budget(Budget&& other) noexcept
      : limits(other.limits),
        work(other.work),
        products(other.products),
        actions(other.actions),
        shared_credit(other.shared_credit),
        start(other.start),
        shared(other.shared) {
    other.shared_credit = 0U;
    other.shared = nullptr;
  }
  Budget& operator=(Budget&& other) noexcept {
    if (this != &other) {
      release_shared_credit();
      limits = other.limits;
      work = other.work;
      products = other.products;
      actions = other.actions;
      shared_credit = other.shared_credit;
      start = other.start;
      shared = other.shared;
      other.shared_credit = 0U;
      other.shared = nullptr;
    }
    return *this;
  }
  ~Budget() noexcept { release_shared_credit(); }
  void release_shared_credit() noexcept {
    if (shared && shared_credit > 0U) {
      shared->work.fetch_sub(shared_credit, std::memory_order_relaxed);
      shared_credit = 0U;
    }
  }
  void check_time() const {
    if (shared && shared->cancelled.load(std::memory_order_relaxed))
      throw ResourceLimit("query stopped: another target of the batch reached a limit; no verdict");
    if (std::chrono::duration<double>(autkit_clock::Clock::now() - start).count() >= limits.seconds)
      throw ResourceLimit("time limit reached before a verdict");
  }
  // Structural loops are not charged as group products/actions. Poll at
  // entry and then once per block of 64 steps.
  void poll(std::size_t step) const { if ((step & 63U) == 0) check_time(); }
  void tick(bool product) {
    if (work >= limits.max_work) throw ResourceLimit("work budget exceeded");
    if (shared) {
      if (shared_credit == 0U) {
        const U64 reserve_floor = 128U * std::max<U64>(1U, static_cast<U64>(shared->workers));
        U64 used = shared->work.load(std::memory_order_relaxed);
        U64 take = 0U;
        do {
          if (used >= limits.max_work) throw ResourceLimit("work budget exceeded");
          const U64 rem = limits.max_work - used;
          // Reserve 64 ticks per atomic only when headroom comfortably covers
          // every active worker; fall back to 1 near the limit so tight shared
          // budgets stay exact without stranding credits.
          take = rem < reserve_floor ? 1U : 64U;
        } while (!shared->work.compare_exchange_weak(used, used + take, std::memory_order_relaxed));
        shared_credit = take;
      }
      --shared_credit;
    }
    ++work; if (product) ++products; else ++actions;
    if ((work & 255U) == 0) check_time();
  }
};
}  // namespace logical_group
