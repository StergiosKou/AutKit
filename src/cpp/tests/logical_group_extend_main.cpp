// A failed logical-group extension discards the engine unless the input was
// refused before the chain changed (std::invalid_argument).
#include "../core/logical/logical_group_engine.hpp"

#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

namespace {

using logical_group::Engine;

template <class Exception>
struct ThrowingEngine final : Engine {
  ThrowingEngine() : Engine(1, false) {}
  const logical_group::Statistics &stats() const override { return statistics; }
  bool is_abelian(logical_group::Budget *) const override { return true; }
  logical_group::Answer query(const std::uint8_t *, const std::uint8_t *, bool, bool, std::size_t,
                              logical_group::Budget *) const override {
    return {};
  }
  std::size_t elements(std::vector<std::uint8_t> &, std::size_t, logical_group::Budget *) const override { return 0; }
  std::map<std::size_t, std::size_t> element_orders(std::size_t, logical_group::Budget *) const override { return {}; }
  void extend(const std::uint8_t *, std::size_t, const std::uint8_t *, logical_group::Limits) override {
    throw Exception("injected extension failure");
  }
  logical_group::Statistics statistics;
};

struct BadAlloc : std::bad_alloc {
  explicit BadAlloc(const char *) {}
};

// True when extend_or_discard rethrows Exception and leaves the engine
// present exactly when `kept`.
template <class Exception>
bool check(bool kept) {
  std::unique_ptr<Engine> engine = std::make_unique<ThrowingEngine<Exception>>();
  try {
    logical_group::extend_or_discard(engine, nullptr, 0, nullptr, logical_group::Limits{});
  } catch (const Exception &) {
    return (engine != nullptr) == kept;
  }
  return false;
}

}  // namespace

int main() {
  if (!check<std::invalid_argument>(true)) return 1;
  if (!check<logical_group::ResourceLimit>(false)) return 2;
  if (!check<BadAlloc>(false)) return 3;
  if (!check<std::logic_error>(false)) return 4;
  // SharedBudget credit reservation must refund unspent ticks on release/destruction
  // so tight or moderate shared budgets never strand work across threads.
  {
    logical_group::Limits limits;
    limits.max_orbit = 16;
    limits.max_total_orbit = 64;
    limits.max_strong = 16;
    limits.max_slp = 64;
    limits.max_generators = 16;
    limits.max_work = 600;
    limits.seconds = 5.0;
    logical_group::SharedBudget shared;
    shared.workers = 2;
    {
      logical_group::Budget b1(limits, logical_group::Budget::Clock::now(), &shared);
      b1.tick(true);
      b1.release_shared_credit();
      if (shared.work.load(std::memory_order_relaxed) != 1U) return 5;
      b1.tick(false);
    }
    if (shared.work.load(std::memory_order_relaxed) != 2U) return 6;
    logical_group::Budget b2(limits, logical_group::Budget::Clock::now(), &shared);
    for (std::uint64_t i = 0; i < 598U; ++i) b2.tick(true);
    b2.release_shared_credit();
    if (shared.work.load(std::memory_order_relaxed) != 600U) return 7;
  }
  std::cout << "logical group extension ownership passed\n";
  return 0;
}
