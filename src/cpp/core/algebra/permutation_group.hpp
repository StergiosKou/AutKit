// Permutation groups: one stabilizer chain (Schreier-Sims with sifting) and
// one subgroup search over it. Group orders, membership, intersections,
// block-system stabilizers, centralizers, Sylow 2-subgroups and involution
// classes are all computed here.
//
// A chain has one level per base point, the base being a fixed ordering of
// every point (0..degree-1 by default). Level i keeps the orbit of base[i]
// under the strong generators that fix base[0..i-1], with a forward and an
// inverse transversal element per orbit point. The group order is the product
// of the orbit sizes.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "big_integer.hpp"
#include "deadline_clock.hpp"
#include "checked_math.hpp"
#include "permutation.hpp"
#include "splitmix64.hpp"

namespace permutation_group {

using big_integer::BigInt;
using permutation::Perm;
using permutation::perm_compose;
using permutation::perm_compose_into;
using permutation::perm_identity;
using permutation::perm_inverse;
using permutation::perm_is_identity;

inline std::uint64_t hash_byte_storage(const void *data, std::size_t byte_count) noexcept {
  return splitmix64_bytes(data, byte_count);
}

inline std::uint64_t hash_perm_storage(const int *data, std::size_t count) noexcept {
  return hash_byte_storage(data, count * sizeof(int));
}

// Removes duplicates and the identity, keeping the first occurrence of each
// permutation in order.
inline std::vector<Perm> dedup_nonidentity_perms(std::vector<Perm> generators) {
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> hash_buckets;
  hash_buckets.reserve(generators.size());
  std::size_t kept = 0U;
  for (std::size_t index = 0U; index < generators.size(); ++index) {
    Perm &candidate = generators[index];
    if (perm_is_identity(candidate)) {
      continue;
    }
    std::vector<std::size_t> &bucket = hash_buckets[hash_perm_storage(candidate.data(), candidate.size())];
    bool duplicate = false;
    for (std::size_t prior : bucket) {
      if (generators[prior] == candidate) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) {
      continue;
    }
    if (kept != index) {
      generators[kept] = std::move(candidate);
    }
    bucket.push_back(kept);
    ++kept;
  }
  generators.resize(kept);
  return generators;
}

// Thrown when a group computation runs out of its work, memory or time budget.
struct BudgetExceeded : std::runtime_error {
  bool timed_out;
  BudgetExceeded(const std::string &what, bool timed_out_)
      : std::runtime_error(what), timed_out(timed_out_) {}
};

// Work (permutation entries touched), stored permutation entries and wall
// time for one group computation; `0` disables a limit.
class GroupBudget {
 public:
  GroupBudget(std::uint64_t max_work, std::uint64_t max_entries, double time_limit_sec)
      : max_work_(max_work == 0U ? std::numeric_limits<std::uint64_t>::max() : max_work),
        max_entries_(max_entries == 0U ? std::numeric_limits<std::uint64_t>::max() : max_entries),
        timed_(std::isfinite(time_limit_sec) && time_limit_sec > 0.0),
        deadline_(checked_math::clock_deadline_or_max(time_limit_sec)) {}

  void spend(std::uint64_t amount) {
    if (amount > max_work_ - std::min(max_work_, work_)) {
      throw BudgetExceeded("group computation exceeded its work budget", false);
    }
    work_ += amount;
    since_clock_ += amount;
    if (timed_ && since_clock_ >= kClockInterval) {
      since_clock_ = 0U;
      if (autkit_clock::Clock::now() >= deadline_) {
        throw BudgetExceeded("group computation reached its time limit", true);
      }
    }
  }

  void hold(std::uint64_t entries) {
    if (entries > available()) {
      throw BudgetExceeded("group computation exceeded its memory budget", false);
    }
    entries_ += entries;
    peak_ = std::max(peak_, entries_);
  }

  // Returns entries of storage that has been freed.
  void release(std::uint64_t entries) { entries_ -= std::min(entries_, entries); }

  // Entries that can still be held.
  std::uint64_t available() const { return max_entries_ - std::min(max_entries_, entries_); }

  std::uint64_t work() const { return work_; }
  // The most entries held at once.
  std::uint64_t peak_entries() const { return peak_; }

 private:
  static constexpr std::uint64_t kClockInterval = 1U << 16U;
  std::uint64_t max_work_;
  std::uint64_t max_entries_;
  bool timed_;
  autkit_clock::Clock::time_point deadline_;
  std::uint64_t work_ = 0U;
  std::uint64_t entries_ = 0U;
  std::uint64_t peak_ = 0U;
  std::uint64_t since_clock_ = 0U;
};

// The charge of storage that lives in one scope, released on every exit.
class ScopedCharge {
 public:
  explicit ScopedCharge(GroupBudget &budget) : budget_(budget) {}
  ScopedCharge(const ScopedCharge &) = delete;
  ScopedCharge &operator=(const ScopedCharge &) = delete;
  ~ScopedCharge() { budget_.release(held_); }
  void add(std::uint64_t entries) {
    budget_.hold(entries);
    held_ += entries;
  }

 private:
  GroupBudget &budget_;
  std::uint64_t held_ = 0U;
};

// Budget entries (4-byte permutation entries) that `count` objects of type T occupy.
template <class T>
constexpr std::uint64_t entries_for(std::uint64_t count) {
  return (count * sizeof(T) + sizeof(int) - 1U) / sizeof(int);
}

// A chain owns the budget charge of its storage: it charges every store
// before allocating it (vector capacity included), releases the charge when
// destroyed, a copy charges its own storage and a move carries the charge, so
// every exit path (a budget stop included) returns what the chain held. A
// level whose orbit is only its base point stores nothing.
class StabChain {
 public:
  // The points of one orbit, the base point first.
  class OrbitView {
   public:
    OrbitView(const int *first, std::size_t count) : first_(first), count_(count) {}
    const int *begin() const { return first_; }
    const int *end() const { return first_ + count_; }
    std::size_t size() const { return count_; }
    int operator[](std::size_t index) const { return first_[index]; }

   private:
    const int *first_;
    std::size_t count_;
  };

  // `base` orders every point; empty means 0..degree-1.
  StabChain(int degree, GroupBudget &budget, std::vector<int> base = {})
      : degree_(std::max(0, degree)), base_(std::move(base)) {
    const auto points = static_cast<std::size_t>(degree_);
    if (!base_.empty() && base_.size() != points) {
      throw std::invalid_argument("a chain base must order every point");
    }
    // The base and the identity.
    charge(2U * static_cast<std::uint64_t>(points), budget);
    try {
      if (base_.empty()) {
        base_.resize(points);
        for (int i = 0; i < degree_; ++i) {
          base_[static_cast<std::size_t>(i)] = i;
        }
      }
      identity_ = perm_identity(degree_);
    } catch (...) {
      budget.release(held_);
      throw;
    }
  }

  StabChain(const StabChain &other) : degree_(other.degree_), depth_(other.depth_), budget_(other.budget_) {
    if (budget_ != nullptr) {
      // A copy's capacities never exceed the original's, whose charge covers them.
      budget_->hold(other.held_);
      held_ = other.held_;
    }
    try {
      base_ = other.base_;
      levels_ = other.levels_;
      identity_ = other.identity_;
      gens_ = other.gens_;
      gens_inv_ = other.gens_inv_;
      gen_level_ = other.gen_level_;
    } catch (...) {
      if (budget_ != nullptr) {
        budget_->release(held_);
      }
      throw;
    }
  }
  StabChain(StabChain &&other) noexcept
      : degree_(other.degree_), base_(std::move(other.base_)), levels_(std::move(other.levels_)),
        identity_(std::move(other.identity_)), gens_(std::move(other.gens_)), gens_inv_(std::move(other.gens_inv_)),
        gen_level_(std::move(other.gen_level_)), depth_(other.depth_), held_(other.held_), budget_(other.budget_) {
    other.held_ = 0U;
    other.budget_ = nullptr;
  }
  StabChain &operator=(StabChain other) noexcept {
    swap(other);
    return *this;
  }
  ~StabChain() {
    if (budget_ != nullptr) {
      budget_->release(held_);
    }
  }
  void swap(StabChain &other) noexcept {
    std::swap(degree_, other.degree_);
    base_.swap(other.base_);
    levels_.swap(other.levels_);
    identity_.swap(other.identity_);
    gens_.swap(other.gens_);
    gens_inv_.swap(other.gens_inv_);
    gen_level_.swap(other.gen_level_);
    std::swap(depth_, other.depth_);
    std::swap(held_, other.held_);
    std::swap(budget_, other.budget_);
  }

  int degree() const { return degree_; }
  const std::vector<int> &base() const { return base_; }
  int base_point(int level) const { return base_[static_cast<std::size_t>(level)]; }
  // One past the deepest level with a nontrivial orbit.
  int depth() const { return depth_; }
  const std::vector<Perm> &strong_generators() const { return gens_; }

  // Strong generators of the stabilizer of base[0..level): those stored at
  // a level at or below `level` fix every earlier base point.
  const std::vector<int> &strong_generator_levels() const { return gen_level_; }

  std::vector<Perm> stabilizer_generators(int level) const {
    std::vector<Perm> out;
    for (std::size_t s = 0; s < gens_.size(); ++s) {
      if (gen_level_[s] >= level) {
        out.push_back(gens_[s]);
      }
    }
    return out;
  }

  // The orbit of base[level].
  OrbitView orbit(int level) const {
    const Level *l = stored(level);
    if (l == nullptr) {
      return OrbitView(&base_[static_cast<std::size_t>(level)], 1U);
    }
    return OrbitView(l->orbit.data(), l->orbit.size());
  }

  bool in_orbit(int level, int point) const {
    const Level *l = stored(level);
    return l == nullptr ? point == base_point(level) : l->slot[static_cast<std::size_t>(point)] >= 0;
  }

  // The transversal element u with u(base[level]) = point (point in the orbit).
  const Perm &transversal(int level, int point) const {
    const Level *l = stored(level);
    return l == nullptr ? identity_ : l->u[static_cast<std::size_t>(l->slot[static_cast<std::size_t>(point)])];
  }

  BigInt prefix_order(int upto_level) const {
    const int stop = std::max(0, std::min(upto_level, depth_));
    BigInt value(1U);
    for (int level = 0; level < stop; ++level) {
      value.mul_small(static_cast<std::uint32_t>(orbit(level).size()));
    }
    return value;
  }

  BigInt order() const { return prefix_order(depth_); }

  // Sifts g through levels [from, upto); `cur` ends as the residue. Returns
  // the first level where g leaves the chain, or `upto` when it sifts through.
  int sift(const Perm &g, int from, int upto, Perm &cur, Perm &tmp) const {
    cur = g;
    for (int level = from; level < upto; ++level) {
      const int b = base_point(level);
      const int image = cur[static_cast<std::size_t>(b)];
      if (image == b) {
        continue;
      }
      if (!in_orbit(level, image)) {
        return level;
      }
      const Level &l = levels_[static_cast<std::size_t>(level)];
      perm_compose_into(l.uinv[static_cast<std::size_t>(l.slot[static_cast<std::size_t>(image)])], cur, tmp);
      cur.swap(tmp);
    }
    return upto;
  }

  bool contains(const Perm &g) const {
    Perm cur;
    Perm tmp;
    return sift(g, 0, degree_, cur, tmp) == degree_;
  }

  // Adds generators and completes the chain (Schreier-Sims with sifting).
  void add_generators(const std::vector<Perm> &generators, GroupBudget &budget) {
    Perm cur;
    Perm tmp;
    for (const Perm &g : generators) {
      budget.spend(static_cast<std::uint64_t>(degree_));
      const int level = sift(g, 0, degree_, cur, tmp);
      if (level < degree_) {
        insert(cur, 0, level, budget);
        complete(level, budget);
      }
    }
  }

 private:
  // A level stores its orbit, slots and transversals once its orbit grows
  // past the base point; until then every vector is empty.
  struct Level {
    std::vector<int> orbit;            // orbit[0] is the base point
    std::vector<int> slot;             // point -> orbit index, -1 outside
    std::vector<Perm> u;               // u[k](base) = orbit[k]
    std::vector<Perm> uinv;            // inverses of u
    std::vector<std::size_t> checked;  // per orbit point: next generator to test
    struct TreeEdge {
      std::size_t parent;
      std::size_t gen;
    };
    std::vector<TreeEdge> tree_edge;   // spanning-tree discovery edge (SIZE_MAX at root)
  };

  // The stored level `level`, or null when its orbit is the base point alone.
  const Level *stored(int level) const {
    const auto index = static_cast<std::size_t>(level);
    return index < levels_.size() && !levels_[index].slot.empty() ? &levels_[index] : nullptr;
  }

  void charge(std::uint64_t entries, GroupBudget &budget) {
    budget.hold(entries);
    budget_ = &budget;
    held_ += entries;
  }

  void uncharge(std::uint64_t entries) {
    budget_->release(entries);
    held_ -= std::min(held_, entries);
  }

  // Makes room for one more item of `items` (at most `limit` items), charging
  // the new capacity before it is allocated and releasing the old one after.
  template <class T>
  void reserve_one(std::vector<T> &items, std::size_t limit, GroupBudget &budget) {
    const std::size_t capacity = items.capacity();
    if (items.size() < capacity) {
      return;
    }
    const std::size_t next = std::min(std::max<std::size_t>(4U, 2U * capacity), std::max(limit, capacity + 1U));
    charge(entries_for<T>(next), budget);
    items.reserve(next);
    uncharge(entries_for<T>(capacity));
  }

  // Stores levels [0, count).
  void store_levels(std::size_t count, GroupBudget &budget) {
    const std::size_t capacity = levels_.capacity();
    if (count > capacity) {
      const auto limit = static_cast<std::size_t>(degree_);
      const std::size_t next = std::min(std::max(count, 2U * capacity), std::max(limit, count));
      charge(entries_for<Level>(next), budget);
      levels_.reserve(next);
      uncharge(entries_for<Level>(capacity));
    }
    if (levels_.size() < count) {
      levels_.resize(count);
    }
  }

  void add_point(Level &l, int point, Perm u, Perm uinv, Level::TreeEdge edge, GroupBudget &budget) {
    const auto limit = static_cast<std::size_t>(degree_);
    reserve_one(l.orbit, limit, budget);
    reserve_one(l.u, limit, budget);
    reserve_one(l.uinv, limit, budget);
    reserve_one(l.checked, limit, budget);
    reserve_one(l.tree_edge, limit, budget);
    charge(2U * static_cast<std::uint64_t>(degree_), budget);
    l.slot[static_cast<std::size_t>(point)] = static_cast<int>(l.u.size());
    l.orbit.push_back(point);
    l.u.push_back(std::move(u));
    l.uinv.push_back(std::move(uinv));
    l.checked.push_back(0U);
    l.tree_edge.push_back(edge);
  }

  // Closes the orbit of `level` under the new generator `gi`, then under
  // every generator for the points that join.
  void extend(int level, std::size_t gi, GroupBudget &budget) {
    Level &l = levels_[static_cast<std::size_t>(level)];
    if (l.slot.empty()) {
      if (gens_[gi][static_cast<std::size_t>(base_point(level))] == base_point(level)) {
        return;  // the orbit stays {base point}
      }
      budget.spend(static_cast<std::uint64_t>(degree_));
      charge(static_cast<std::uint64_t>(degree_), budget);
      l.slot.assign(static_cast<std::size_t>(degree_), -1);
      constexpr std::size_t kRoot = std::numeric_limits<std::size_t>::max();
      try {
        add_point(l, base_point(level), identity_, identity_, {kRoot, kRoot}, budget);
      } catch (...) {
        // A level with slots but no orbit would read as order 0; restore the
        // unstored level so a stopped chain keeps a valid partial order.
        std::vector<int>().swap(l.slot);
        uncharge(static_cast<std::uint64_t>(degree_));
        throw;
      }
    }
    const std::size_t old_size = l.orbit.size();
    for (std::size_t k = 0; k < old_size; ++k) {
      grow(l, k, gi, budget);
    }
    for (std::size_t k = old_size; k < l.orbit.size(); ++k) {
      for (std::size_t s = 0; s < gens_.size(); ++s) {
        if (gen_level_[s] >= level) {
          grow(l, k, s, budget);
        }
      }
    }
    if (l.orbit.size() > 1U) {
      depth_ = std::max(depth_, level + 1);
    }
  }

  void grow(Level &l, std::size_t k, std::size_t s, GroupBudget &budget) {
    const int image = gens_[s][static_cast<std::size_t>(l.orbit[k])];
    if (l.slot[static_cast<std::size_t>(image)] >= 0) {
      return;
    }
    budget.spend(2U * static_cast<std::uint64_t>(degree_));
    add_point(l, image, perm_compose(gens_[s], l.u[k]), perm_compose(l.uinv[k], gens_inv_[s]), {k, s}, budget);
  }

  // Stores strong generator h (moving base[level] first) and extends the
  // orbits of levels [from, level].
  void insert(const Perm &h, int from, int level, GroupBudget &budget) {
    const std::size_t unbounded = std::numeric_limits<std::size_t>::max();
    store_levels(static_cast<std::size_t>(level) + 1U, budget);
    reserve_one(gens_, unbounded, budget);
    reserve_one(gens_inv_, unbounded, budget);
    reserve_one(gen_level_, unbounded, budget);
    charge(2U * static_cast<std::uint64_t>(degree_), budget);
    gens_.push_back(h);
    gens_inv_.push_back(perm_inverse(h));
    gen_level_.push_back(level);
    for (int l = from; l <= level; ++l) {
      extend(l, gens_.size() - 1U, budget);
    }
  }

  // Tests every untested Schreier generator from level `top` up to level 0;
  // a generator that does not sift becomes a strong generator and the test
  // resumes at its level.
  void complete(int top, GroupBudget &budget) {
    Perm y;
    Perm cur;
    Perm tmp;
    int i = top;
    while (i >= 0) {
      // Indexed on every use: an insert may move the levels.
      const auto index = static_cast<std::size_t>(i);
      if (levels_[index].orbit.size() <= 1U) {
        // A trivial level adds no Schreier generator beyond the deeper ones.
        --i;
        continue;
      }
      int restart = -1;
      for (std::size_t k = 0; restart < 0 && k < levels_[index].orbit.size(); ++k) {
        for (std::size_t s = levels_[index].checked[k]; s < gens_.size(); ++s) {
          Level &l = levels_[index];
          l.checked[k] = s + 1U;
          if (gen_level_[s] < i) {
            continue;
          }
          const int image = gens_[s][static_cast<std::size_t>(l.orbit[k])];
          const auto image_slot = static_cast<std::size_t>(l.slot[static_cast<std::size_t>(image)]);
          if (l.tree_edge[image_slot].parent == k && l.tree_edge[image_slot].gen == s) {
            // Tree edge: u[image_slot] = gens_[s] * u[k], so the Schreier generator is the identity.
            continue;
          }
          const Perm &uinv = l.uinv[image_slot];
          budget.spend(3U * static_cast<std::uint64_t>(degree_));
          y = permutation::perm_compose_three(uinv, gens_[s], l.u[k]);
          const int level = sift(y, i + 1, degree_, cur, tmp);
          if (level < degree_) {
            insert(cur, i + 1, level, budget);
            restart = level;
            break;
          }
        }
      }
      i = restart >= 0 ? restart : i - 1;
    }
  }

  int degree_;
  std::vector<int> base_;
  std::vector<Level> levels_;
  Perm identity_;
  std::vector<Perm> gens_;
  std::vector<Perm> gens_inv_;
  std::vector<int> gen_level_;
  int depth_ = 0;
  std::uint64_t held_ = 0U;
  GroupBudget *budget_ = nullptr;
};

inline StabChain build_chain(const std::vector<Perm> &generators, int degree, GroupBudget &budget,
                             std::vector<int> base = {}) {
  StabChain chain(degree, budget, std::move(base));
  chain.add_generators(generators, budget);
  return chain;
}

// The subgroup {g in G : member(g)} of the group of `g_chain`. `member` must
// define a subgroup, and `prefix_ok(depth, g)` must hold for every member
// whose images of base[0..depth) agree with g's. `max_nodes` bounds the
// search nodes (0 = no bound). The search runs over G's
// chain only: level by level from the deepest, each orbit point of G that the
// subgroup found so far does not reach is tried once, and the first member in
// that branch extends the subgroup.
template <class PrefixOk, class Member>
StabChain subgroup_search(const StabChain &g_chain, PrefixOk prefix_ok, Member member, GroupBudget &budget,
                          std::uint64_t max_nodes, std::uint64_t &nodes) {
  const int degree = g_chain.degree();
  // Only levels with a nontrivial orbit branch; a trivial level's transversal
  // is the identity, and the prefix test of the next active level covers its
  // base point.
  std::vector<int> active;
  for (int level = 0; level < g_chain.depth(); ++level) {
    if (g_chain.orbit(level).size() > 1U) {
      active.push_back(level);
    }
  }
  const std::size_t depth = active.size();
  StabChain found(degree, budget, g_chain.base());
  ScopedCharge scratch(budget);
  scratch.add((static_cast<std::uint64_t>(depth) + 1U) * static_cast<std::uint64_t>(degree));
  std::vector<Perm> stack(depth + 1U, perm_identity(degree));
  const std::uint64_t node_limit = max_nodes == 0U ? std::numeric_limits<std::uint64_t>::max() : max_nodes;
  const auto visit = [&]() {
    if (++nodes > node_limit) {
      throw BudgetExceeded("subgroup search exceeded its node budget", false);
    }
    budget.spend(static_cast<std::uint64_t>(degree));
  };
  // First member in the subtree below active level `j` whose prefix is stack[j].
  const auto first_member = [&](auto &&self, std::size_t j) -> bool {
    if (j >= depth) {
      return member(stack[j]);
    }
    const int level = active[j];
    for (int point : g_chain.orbit(level)) {
      visit();
      perm_compose_into(stack[j], g_chain.transversal(level, point), stack[j + 1U]);
      if (prefix_ok(level + 1, stack[j + 1U]) && self(self, j + 1U)) {
        return true;
      }
    }
    return false;
  };
  for (std::size_t j = depth; j-- > 0U;) {
    const int level = active[j];
    const int b = g_chain.base_point(level);
    for (int point : g_chain.orbit(level)) {
      if (point == b || found.in_orbit(level, point)) {
        continue;
      }
      visit();
      stack[j + 1U] = g_chain.transversal(level, point);
      if (prefix_ok(level + 1, stack[j + 1U]) && first_member(first_member, j + 1U)) {
        found.add_generators({stack[depth]}, budget);
      }
    }
  }
  return found;
}

// Point p of a degree tb*n layout lies in block p % n.
struct BlockSystem {
  int n = 0;
  int block(int point) const { return point % n; }
};

// Block-major base: every point of block 0, then block 1, ...
inline std::vector<int> block_major_base(int degree, const BlockSystem &blocks) {
  std::vector<int> base;
  base.reserve(static_cast<std::size_t>(degree));
  for (int j = 0; j < blocks.n; ++j) {
    for (int p = j; p < degree; p += blocks.n) {
      base.push_back(p);
    }
  }
  return base;
}

struct SubgroupResult {
  std::vector<Perm> generators;
  BigInt order;
  BigInt group_order;  // order of the input group G
  std::string method;
  std::uint64_t nodes = 0U;
};

// Elements of <generators> that map blocks onto blocks (`fix_blocks=false`)
// or fix every block (`fix_blocks=true`). When every generator qualifies the
// answer is the group itself; otherwise a subgroup search runs over its chain.
inline SubgroupResult block_stabilizer(const std::vector<Perm> &generators, int degree, BlockSystem blocks,
                                       bool fix_blocks, GroupBudget &budget, std::uint64_t max_nodes) {
  if (blocks.n <= 0 || degree % blocks.n != 0) {
    throw std::invalid_argument("block count must divide the degree");
  }
  std::vector<int> forward(static_cast<std::size_t>(blocks.n), -1);
  std::vector<int> backward(static_cast<std::size_t>(blocks.n), -1);
  std::vector<int> touched;
  const std::vector<int> base = block_major_base(degree, blocks);
  // Whether g respects the blocks on base[0..count).
  const auto respects = [&](int count, const Perm &g) {
    bool ok = true;
    for (int a = 0; a < count && ok; ++a) {
      const int p = base[static_cast<std::size_t>(a)];
      const int source = blocks.block(p);
      const int target = blocks.block(g[static_cast<std::size_t>(p)]);
      if (fix_blocks) {
        ok = source == target;
        continue;
      }
      int &f = forward[static_cast<std::size_t>(source)];
      int &r = backward[static_cast<std::size_t>(target)];
      if (f < 0 && r < 0) {
        f = target;
        r = source;
        touched.push_back(source);
        touched.push_back(target);
      } else {
        ok = f == target && r == source;
      }
    }
    for (std::size_t k = 0; k < touched.size(); k += 2U) {
      forward[static_cast<std::size_t>(touched[k])] = -1;
      backward[static_cast<std::size_t>(touched[k + 1U])] = -1;
    }
    touched.clear();
    return ok;
  };
  const std::vector<Perm> gens = dedup_nonidentity_perms(generators);
  const bool all_respect = std::all_of(gens.begin(), gens.end(), [&](const Perm &g) { return respects(degree, g); });
  const StabChain chain = build_chain(gens, degree, budget, base);
  SubgroupResult out;
  out.group_order = chain.order();
  if (all_respect) {
    out.generators = gens;
    out.order = out.group_order;
    out.method = "generators";
    return out;
  }
  const StabChain found = subgroup_search(
      chain, respects, [&](const Perm &g) { return respects(degree, g); }, budget, max_nodes, out.nodes);
  out.generators = found.strong_generators();
  out.order = found.order();
  out.method = "search";
  return out;
}

// Elements of <generators> that map the GF(2) rowspace of the RREF basis
// `(packed_basis, pivots)` onto itself. `packed_basis` has `rank` rows of
// `words_per_row` little-endian 64-bit words, and `pivots[i]` is the unique
// pivot column of row `i` (`B[i, pivots[j]] == (i == j)`). Ordering the base
// by ascending basis-row support lets `subgroup_search` prune a partial image
// as soon as any basis row's support has been mapped outside the rowspace.
inline SubgroupResult rowspace_stabilizer(const std::vector<Perm> &generators, int degree,
                                          const std::uint64_t *packed_basis, std::size_t rank,
                                          std::size_t words_per_row, const std::vector<int> &pivots,
                                          GroupBudget &budget, std::uint64_t max_nodes) {
  if (degree < 0) {
    throw std::invalid_argument("degree must be non-negative");
  }
  const std::size_t deg = static_cast<std::size_t>(degree);
  const std::size_t needed_words = (deg + 63U) / 64U;
  if (pivots.size() != rank) {
    throw std::invalid_argument("pivots length must equal rank");
  }
  if (rank > 0U && (packed_basis == nullptr || words_per_row < needed_words)) {
    throw std::invalid_argument("packed_basis row width is smaller than degree");
  }

  std::vector<std::uint64_t> pivot_mask(needed_words, 0ULL);
  std::vector<int> pivot_row_at(deg, -1);
  for (std::size_t r = 0; r < rank; ++r) {
    const int p = pivots[r];
    if (p < 0 || p >= degree || pivot_row_at[static_cast<std::size_t>(p)] >= 0) {
      throw std::invalid_argument("pivots must be distinct columns in range(degree)");
    }
    const std::size_t word = static_cast<std::size_t>(p) >> 6U;
    const std::uint64_t bit = 1ULL << (static_cast<unsigned>(p) & 63U);
    if ((packed_basis[r * words_per_row + word] & bit) == 0ULL) {
      throw std::invalid_argument("each basis row must have 1 at its pivot column");
    }
    pivot_mask[word] |= bit;
    pivot_row_at[static_cast<std::size_t>(p)] = static_cast<int>(r);
  }
  for (std::size_t r = 0; r < rank; ++r) {
    const std::size_t p_word = static_cast<std::size_t>(pivots[r]) >> 6U;
    const std::uint64_t p_bit = 1ULL << (static_cast<unsigned>(pivots[r]) & 63U);
    for (std::size_t w = 0; w < needed_words; ++w) {
      const std::uint64_t expected = (w == p_word) ? p_bit : 0ULL;
      if ((packed_basis[r * words_per_row + w] & pivot_mask[w]) != expected) {
        throw std::invalid_argument("packed_basis must be reduced at every pivot column");
      }
    }
  }

  std::vector<std::vector<int>> supports(rank);
  std::vector<std::size_t> by_weight(rank);
  for (std::size_t r = 0; r < rank; ++r) {
    by_weight[r] = r;
    const std::uint64_t *brow = packed_basis + r * words_per_row;
    for (std::size_t w = 0; w < needed_words; ++w) {
      std::uint64_t bits = brow[w];
      if (w + 1U == needed_words && (deg & 63U) != 0U) {
        bits &= (1ULL << (deg & 63U)) - 1ULL;
      }
      while (bits != 0ULL) {
        const std::size_t col = (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
        bits &= bits - 1ULL;
        supports[r].push_back(static_cast<int>(col));
      }
    }
  }
  std::sort(by_weight.begin(), by_weight.end(),
            [&](std::size_t a, std::size_t b) { return supports[a].size() < supports[b].size(); });

  std::vector<int> base;
  base.reserve(deg);
  std::vector<int> base_pos(deg, -1);
  for (std::size_t r : by_weight) {
    for (int col : supports[r]) {
      if (base_pos[static_cast<std::size_t>(col)] < 0) {
        base_pos[static_cast<std::size_t>(col)] = static_cast<int>(base.size());
        base.push_back(col);
      }
    }
  }
  for (int col = 0; col < degree; ++col) {
    if (base_pos[static_cast<std::size_t>(col)] < 0) {
      base_pos[static_cast<std::size_t>(col)] = static_cast<int>(base.size());
      base.push_back(col);
    }
  }

  std::vector<std::pair<int, std::size_t>> ordered_rows;
  ordered_rows.reserve(rank);
  for (std::size_t r = 0; r < rank; ++r) {
    int max_pos = -1;
    for (int col : supports[r]) {
      max_pos = std::max(max_pos, base_pos[static_cast<std::size_t>(col)]);
    }
    ordered_rows.emplace_back(max_pos, r);
  }
  std::sort(ordered_rows.begin(), ordered_rows.end());

  std::vector<std::uint64_t> scratch(needed_words, 0ULL);
  std::vector<int> active_rows;
  active_rows.reserve(rank);

  const auto row_in_space = [&](std::size_t row_idx, const Perm &g) {
    std::fill(scratch.begin(), scratch.end(), 0ULL);
    for (int col : supports[row_idx]) {
      const std::size_t img = static_cast<std::size_t>(g[static_cast<std::size_t>(col)]);
      scratch[img >> 6U] |= (1ULL << (img & 63U));
    }
    active_rows.clear();
    for (std::size_t w = 0; w < needed_words; ++w) {
      std::uint64_t piv_bits = scratch[w] & pivot_mask[w];
      while (piv_bits != 0ULL) {
        const std::size_t col = (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(piv_bits));
        piv_bits &= piv_bits - 1ULL;
        active_rows.push_back(pivot_row_at[col]);
      }
    }
    for (int piv_row : active_rows) {
      const std::uint64_t *brow = packed_basis + static_cast<std::size_t>(piv_row) * words_per_row;
      for (std::size_t w = 0; w < needed_words; ++w) {
        scratch[w] ^= brow[w];
      }
    }
    if (needed_words > 0U && (deg & 63U) != 0U) {
      scratch[needed_words - 1U] &= (1ULL << (deg & 63U)) - 1ULL;
    }
    for (std::size_t w = 0; w < needed_words; ++w) {
      if (scratch[w] != 0ULL) {
        return false;
      }
    }
    return true;
  };

  const auto respects = [&](int count, const Perm &g) {
    for (const auto &[max_pos, row_idx] : ordered_rows) {
      if (max_pos >= count) {
        break;
      }
      if (!row_in_space(row_idx, g)) {
        return false;
      }
    }
    return true;
  };

  const std::vector<Perm> gens = dedup_nonidentity_perms(generators);
  const bool all_respect =
      rank == 0U || std::all_of(gens.begin(), gens.end(), [&](const Perm &g) { return respects(degree, g); });
  const StabChain chain = build_chain(gens, degree, budget, base);
  SubgroupResult out;
  out.group_order = chain.order();
  if (all_respect) {
    out.generators = gens;
    out.order = out.group_order;
    out.method = "generators";
    return out;
  }
  const StabChain found = subgroup_search(
      chain, respects, [&](const Perm &g) { return respects(degree, g); }, budget, max_nodes, out.nodes);
  out.generators = found.strong_generators();
  out.order = found.order();
  out.method = "search";
  return out;
}

struct IntersectionResult {
  std::vector<Perm> generators;
  BigInt order;
  std::string method;
  bool left_in_right = false;
  bool right_in_left = false;
  std::uint64_t nodes = 0U;
  // Orders of the inputs whose chains were built (empty otherwise).
  std::string left_order;
  std::string right_order;
};

namespace detail {
// Orbit label of every point under `generators`.
inline std::vector<int> orbit_labels(const std::vector<Perm> &generators, int degree) {
  std::vector<int> label(static_cast<std::size_t>(degree), -1);
  std::vector<int> queue;
  for (int start = 0; start < degree; ++start) {
    if (label[static_cast<std::size_t>(start)] >= 0) {
      continue;
    }
    label[static_cast<std::size_t>(start)] = start;
    queue.assign(1, start);
    for (std::size_t k = 0; k < queue.size(); ++k) {
      for (const Perm &g : generators) {
        const int image = g[static_cast<std::size_t>(queue[k])];
        if (label[static_cast<std::size_t>(image)] < 0) {
          label[static_cast<std::size_t>(image)] = start;
          queue.push_back(image);
        }
      }
    }
  }
  return label;
}

// False when some generator moves a point out of its orbit under the other
// group: then <generators> is not contained in that group.
inline bool may_be_contained(const std::vector<Perm> &generators, const std::vector<int> &other_orbits) {
  for (const Perm &g : generators) {
    for (std::size_t p = 0; p < g.size(); ++p) {
      if (other_orbits[p] != other_orbits[static_cast<std::size_t>(g[p])]) {
        return false;
      }
    }
  }
  return true;
}
}  // namespace detail

// <left> ∩ <right>. Containment is decided first (an orbit test, then
// membership in the other side's chain); each side's chain is built at most
// once and only when needed, and a proper intersection searches the chain of
// the smaller group filtered by the other.
inline IntersectionResult intersect_groups(const std::vector<Perm> &left_in, const std::vector<Perm> &right_in,
                                           int degree, GroupBudget &budget, std::uint64_t max_nodes) {
  const std::vector<Perm> left = dedup_nonidentity_perms(left_in);
  const std::vector<Perm> right = dedup_nonidentity_perms(right_in);
  IntersectionResult out;
  if (left.empty() || right.empty()) {
    out.order = BigInt(1U);
    out.method = "trivial";
    out.left_in_right = left.empty();
    out.right_in_left = right.empty();
    out.left_order = left.empty() ? "1" : "";
    out.right_order = right.empty() ? "1" : "";
    return out;
  }
  StabChain left_chain(degree, budget);
  StabChain right_chain(degree, budget);
  bool left_built = false;
  bool right_built = false;
  const auto chain_of = [&](bool use_left) -> StabChain & {
    bool &built = use_left ? left_built : right_built;
    StabChain &chain = use_left ? left_chain : right_chain;
    if (!built) {
      chain.add_generators(use_left ? left : right, budget);
      built = true;
      (use_left ? out.left_order : out.right_order) = chain.order().str();
    }
    return chain;
  };
  const auto all_in = [&](const std::vector<Perm> &gens, const StabChain &chain) {
    return std::all_of(gens.begin(), gens.end(), [&](const Perm &g) {
      budget.spend(static_cast<std::uint64_t>(degree));
      return chain.contains(g);
    });
  };
  ScopedCharge scratch(budget);
  scratch.add(2U * static_cast<std::uint64_t>(degree));  // orbit labels and their queue
  if (detail::may_be_contained(left, detail::orbit_labels(right, degree))) {
    out.left_in_right = all_in(left, chain_of(false));
  }
  if (!out.left_in_right && detail::may_be_contained(right, detail::orbit_labels(left, degree))) {
    out.right_in_left = all_in(right, chain_of(true));
  }
  if (out.left_in_right || out.right_in_left) {
    out.generators = out.left_in_right ? left : right;
    out.order = chain_of(out.left_in_right).order();
    // Containment plus equal orders is equality.
    const bool equal = out.order == chain_of(!out.left_in_right).order();
    out.left_in_right = out.left_in_right || equal;
    out.right_in_left = out.right_in_left || equal;
    out.method = "subgroup-membership";
    return out;
  }
  const StabChain &lc = chain_of(true);
  const StabChain &rc = chain_of(false);
  const bool search_left = !(rc.order() < lc.order());
  const StabChain &small = search_left ? lc : rc;
  const StabChain &large = search_left ? rc : lc;
  Perm cur;
  Perm tmp;
  const StabChain found = subgroup_search(
      small, [&](int count, const Perm &g) { return large.sift(g, 0, count, cur, tmp) == count; },
      [&](const Perm &g) { return large.contains(g); }, budget, max_nodes, out.nodes);
  out.generators = found.strong_generators();
  out.order = found.order();
  out.method = "bsgs-pruned-search";
  return out;
}

namespace detail {

// Prime exponents of a group order, read from the orbit sizes of its chain,
// so that quotients of orders are exact.
using OrderFactors = std::map<std::uint64_t, std::int64_t>;

inline void add_factors(OrderFactors &factors, std::uint64_t value, std::int64_t sign) {
  for (std::uint64_t p = 2U; p * p <= value; ++p) {
    while (value % p == 0U) {
      factors[p] += sign;
      value /= p;
    }
  }
  if (value > 1U) {
    factors[value] += sign;
  }
}

inline OrderFactors chain_factors(const StabChain &chain) {
  OrderFactors factors;
  for (int level = 0; level < chain.depth(); ++level) {
    add_factors(factors, chain.orbit(level).size(), 1);
  }
  return factors;
}

inline BigInt factors_value(const OrderFactors &factors) {
  BigInt value(1U);
  for (const auto &[prime, exponent] : factors) {
    for (std::int64_t e = 0; e < exponent; ++e) {
      if (prime <= std::numeric_limits<std::uint32_t>::max()) {
        value.mul_small(static_cast<std::uint32_t>(prime));
      } else {
        value *= BigInt(prime);
      }
    }
  }
  return value;
}

inline std::int64_t two_exponent(const OrderFactors &factors) {
  const auto it = factors.find(2U);
  return it == factors.end() ? 0 : it->second;
}

// Shared state of one class computation: budget, node count, and the
// deterministic generator of the random group elements the Sylow search
// draws.
struct ClassSearch {
  GroupBudget &budget;
  std::uint64_t max_nodes;
  std::uint64_t nodes = 0U;
  std::uint64_t state = 0x2545f4914f6cdd1dULL;

  std::uint64_t below(std::uint64_t bound) {
    state = splitmix64(state);
    return state % bound;
  }
};

// A uniformly random element of the stabilizer of base[0..from): one random
// transversal element per level from `from` on.
inline Perm random_element(const StabChain &chain, ClassSearch &search, int from = 0) {
  Perm g = perm_identity(chain.degree());
  Perm next;
  for (int level = from; level < chain.depth(); ++level) {
    const StabChain::OrbitView orbit = chain.orbit(level);
    search.budget.spend(static_cast<std::uint64_t>(chain.degree()));
    perm_compose_into(g, chain.transversal(level, orbit[search.below(orbit.size())]), next);
    g.swap(next);
  }
  return g;
}

// x^(m/2) for x of even order m (the identity for odd order): on every cycle
// whose length has the largest power of two it is the half turn, and the
// identity elsewhere.
inline Perm involution_power(const Perm &x) {
  const std::size_t n = x.size();
  std::vector<char> seen(n, 0);
  std::vector<std::vector<int>> cycles;
  int top = 0;
  for (std::size_t start = 0; start < n; ++start) {
    if (seen[start] != 0) {
      continue;
    }
    std::vector<int> cycle;
    for (int p = static_cast<int>(start); seen[static_cast<std::size_t>(p)] == 0; p = x[static_cast<std::size_t>(p)]) {
      seen[static_cast<std::size_t>(p)] = 1;
      cycle.push_back(p);
    }
    top = std::max(top, __builtin_ctzll(static_cast<unsigned long long>(cycle.size())));
    cycles.push_back(std::move(cycle));
  }
  Perm z = perm_identity(static_cast<int>(n));
  if (top == 0) {
    return z;
  }
  for (const std::vector<int> &cycle : cycles) {
    const std::size_t length = cycle.size();
    if (__builtin_ctzll(static_cast<unsigned long long>(length)) != top) {
      continue;
    }
    for (std::size_t i = 0; i < length; ++i) {
      z[static_cast<std::size_t>(cycle[i])] = cycle[(i + length / 2U) % length];
    }
  }
  return z;
}

// C_G(z) for an involution z: a subgroup search over a chain whose base puts
// each point next to its image under z, so that every second level tests
// g(z(x)) = z(g(x)).
inline StabChain centralizer(const StabChain &chain, const Perm &z, ClassSearch &search) {
  const int degree = chain.degree();
  ScopedCharge scratch(search.budget);
  scratch.add(2U * static_cast<std::uint64_t>(degree));  // base and positions
  std::vector<int> base;
  std::vector<int> position(static_cast<std::size_t>(degree), -1);
  for (int x = 0; x < degree; ++x) {
    for (int p : {x, z[static_cast<std::size_t>(x)]}) {
      if (position[static_cast<std::size_t>(p)] < 0) {
        position[static_cast<std::size_t>(p)] = static_cast<int>(base.size());
        base.push_back(p);
      }
    }
  }
  const StabChain adapted = build_chain(chain.strong_generators(), degree, search.budget, base);
  const auto prefix_ok = [&](int count, const Perm &g) {
    for (int i = 0; i < count; ++i) {
      const int x = base[static_cast<std::size_t>(i)];
      const int zx = z[static_cast<std::size_t>(x)];
      if (position[static_cast<std::size_t>(zx)] < count &&
          g[static_cast<std::size_t>(zx)] != z[static_cast<std::size_t>(g[static_cast<std::size_t>(x)])]) {
        return false;
      }
    }
    return true;
  };
  const auto member = [&](const Perm &g) { return prefix_ok(degree, g); };
  return subgroup_search(adapted, prefix_ok, member, search.budget, search.max_nodes, search.nodes);
}

// The action of a group on a block system: the group acts on its points and
// on the block labels (point `degree + b` is block b), and the chain's base
// lists the labels first. The levels on the labels form the chain of the
// image group, the deeper levels the kernel.
struct BlockAction {
  int degree;
  int labels;
  StabChain chain;

  BlockAction(const std::vector<Perm> &gens, int degree_in, const std::vector<int> &label_of, int labels_in,
              GroupBudget &budget)
      : degree(degree_in), labels(labels_in),
        chain(degree_in + labels_in, budget, label_first_base(degree_in, labels_in)) {
    ScopedCharge scratch(budget);
    scratch.add(static_cast<std::uint64_t>(gens.size()) * static_cast<std::uint64_t>(degree + labels));
    std::vector<Perm> extended;
    for (const Perm &g : gens) {
      Perm e(static_cast<std::size_t>(degree + labels));
      for (int p = 0; p < degree; ++p) {
        e[static_cast<std::size_t>(p)] = g[static_cast<std::size_t>(p)];
        e[static_cast<std::size_t>(degree + label_of[static_cast<std::size_t>(p)])] =
            degree + label_of[static_cast<std::size_t>(g[static_cast<std::size_t>(p)])];
      }
      extended.push_back(std::move(e));
    }
    chain.add_generators(extended, budget);
  }

  static std::vector<int> label_first_base(int degree, int labels) {
    std::vector<int> base(static_cast<std::size_t>(degree + labels));
    for (int b = 0; b < labels; ++b) {
      base[static_cast<std::size_t>(b)] = degree + b;
    }
    for (int p = 0; p < degree; ++p) {
      base[static_cast<std::size_t>(labels + p)] = p;
    }
    return base;
  }

  Perm points(const Perm &e) const { return Perm(e.begin(), e.begin() + degree); }

  // An element whose action on the labels is `image` (which must lie in the
  // image group), restricted to the points: sifting the labels through the
  // first levels leaves g = image * residue^{-1} with residue fixing them.
  Perm lift(const Perm &image) const {
    Perm e = perm_identity(degree + labels);
    for (int b = 0; b < labels; ++b) {
      e[static_cast<std::size_t>(degree + b)] = degree + image[static_cast<std::size_t>(b)];
    }
    Perm residue;
    Perm tmp;
    if (chain.sift(e, 0, labels, residue, tmp) != labels) {
      throw std::logic_error("block action image is outside the image group");
    }
    return points(perm_compose(e, perm_inverse(residue)));
  }

  std::vector<Perm> kernel() const {
    std::vector<Perm> out;
    for (const Perm &e : chain.stabilizer_generators(labels)) {
      out.push_back(points(e));
    }
    return out;
  }
};

// A Sylow 2-subgroup (its generators), by the centralizer descent of Butler
// and Cannon: a Sylow 2-subgroup P centralizes every involution z of Z(P),
// so P is a Sylow 2-subgroup of C_G(z) for any z with |C_G(z)|_2 = |G|_2.
// Such a z is found among the involutions x^(m/2) of random elements x. When
// C_G(z) < G the search continues there; when z is central, G maps onto its
// action on the orbits of z with a kernel that is a 2-group (it only swaps
// points inside those orbits), and P is the preimage of a Sylow 2-subgroup
// of the image.
inline std::vector<Perm> sylow2(const std::vector<Perm> &gens, int degree, ClassSearch &search) {
  const StabChain chain = build_chain(gens, degree, search.budget);
  const OrderFactors factors = chain_factors(chain);
  const std::int64_t twos = two_exponent(factors);
  const bool two_group = std::all_of(factors.begin(), factors.end(),
                                     [](const auto &f) { return f.first == 2U || f.second == 0; });
  if (two_group) {
    return gens;
  }
  if (twos == 0) {
    return {};
  }
  for (;;) {
    const Perm z = involution_power(random_element(chain, search));
    if (perm_is_identity(z)) {
      continue;
    }
    {
      const StabChain c = centralizer(chain, z, search);
      if (two_exponent(chain_factors(c)) != twos) {
        continue;
      }
      if (!(c.order() == chain.order())) {
        return sylow2(c.strong_generators(), degree, search);
      }
    }
    ScopedCharge scratch(search.budget);
    scratch.add(static_cast<std::uint64_t>(degree) +
                static_cast<std::uint64_t>(chain.strong_generators().size()) * static_cast<std::uint64_t>(degree));
    std::vector<int> label_of(static_cast<std::size_t>(degree), -1);
    int labels = 0;
    for (int x = 0; x < degree; ++x) {
      if (label_of[static_cast<std::size_t>(x)] < 0) {
        label_of[static_cast<std::size_t>(x)] = labels;
        label_of[static_cast<std::size_t>(z[static_cast<std::size_t>(x)])] = labels;
        ++labels;
      }
    }
    const BlockAction action(chain.strong_generators(), degree, label_of, labels, search.budget);
    std::vector<Perm> image_gens;
    for (const Perm &g : chain.strong_generators()) {
      Perm image(static_cast<std::size_t>(labels));
      for (int x = 0; x < degree; ++x) {
        image[static_cast<std::size_t>(label_of[static_cast<std::size_t>(x)])] =
            label_of[static_cast<std::size_t>(g[static_cast<std::size_t>(x)])];
      }
      image_gens.push_back(std::move(image));
    }
    std::vector<Perm> out = action.kernel();
    for (const Perm &p : sylow2(dedup_nonidentity_perms(image_gens), labels, search)) {
      out.push_back(action.lift(p));
    }
    return dedup_nonidentity_perms(out);
  }
}

// Whether some g in the group of `chain` (base 0..n-1) has g t g^{-1} = u
// for involutions t and u: a backtrack over the chain in which the image of
// a point whose partner under t comes earlier is forced to u(g(partner)).
inline bool conjugate_involutions(const StabChain &q_chain, const Perm &t, const Perm &u, ClassSearch &search) {
  const int degree = q_chain.degree();
  ScopedCharge scratch(search.budget);
  scratch.add(3U * static_cast<std::uint64_t>(degree));  // base, positions and marks
  // A base that lists each two-cycle of t as consecutive points, then the
  // fixed points: once x is placed, the image of t(x) is forced to u(g(x)),
  // so every second level has a single consistent branch.
  std::vector<int> base;
  base.reserve(static_cast<std::size_t>(degree));
  for (int x = 0; x < degree; ++x) {
    const int tx = t[static_cast<std::size_t>(x)];
    if (x < tx) {
      base.push_back(x);
      base.push_back(tx);
    }
  }
  for (int x = 0; x < degree; ++x) {
    if (t[static_cast<std::size_t>(x)] == x) {
      base.push_back(x);
    }
  }
  const StabChain chain = build_chain(q_chain.strong_generators(), degree, search.budget, base);
  std::vector<int> position(static_cast<std::size_t>(degree));
  for (int i = 0; i < degree; ++i) {
    position[static_cast<std::size_t>(base[static_cast<std::size_t>(i)])] = i;
  }
  std::vector<int> active;
  for (int level = 0; level < chain.depth(); ++level) {
    if (chain.orbit(level).size() > 1U) {
      active.push_back(level);
    }
  }
  const std::size_t depth = active.size();
  scratch.add((static_cast<std::uint64_t>(depth) + 1U) * static_cast<std::uint64_t>(degree));
  std::vector<Perm> stack(depth + 1U, perm_identity(degree));
  const std::uint64_t node_limit =
      search.max_nodes == 0U ? std::numeric_limits<std::uint64_t>::max() : search.max_nodes;
  // g respects t -> u on the base points base[0..count), whose images are
  // final: a fixed point goes to a fixed point, a two-cycle inside the
  // prefix to a two-cycle, and the image u(g(x)) reserved for a partner t(x)
  // beyond the prefix is not taken by a prefix point.
  std::vector<std::uint64_t> used(static_cast<std::size_t>(degree), 0U);
  std::uint64_t stamp = 0U;
  const auto consistent = [&](int count, const Perm &g) {
    ++stamp;
    for (int i = 0; i < count; ++i) {
      used[static_cast<std::size_t>(g[static_cast<std::size_t>(base[static_cast<std::size_t>(i)])])] = stamp;
    }
    for (int i = 0; i < count; ++i) {
      const int x = base[static_cast<std::size_t>(i)];
      const int gx = g[static_cast<std::size_t>(x)];
      const int tx = t[static_cast<std::size_t>(x)];
      const int ugx = u[static_cast<std::size_t>(gx)];
      if (tx == x ? ugx != gx
                  : (position[static_cast<std::size_t>(tx)] < count ? g[static_cast<std::size_t>(tx)] != ugx
                                                                    : used[static_cast<std::size_t>(ugx)] == stamp)) {
        return false;
      }
    }
    return true;
  };
  const auto walk = [&](auto &&self, std::size_t j) -> bool {
    if (j >= depth) {
      return consistent(degree, stack[j]);
    }
    const int level = active[j];
    for (int point : chain.orbit(level)) {
      if (++search.nodes > node_limit) {
        throw BudgetExceeded("involution class search exceeded its node budget", false);
      }
      search.budget.spend(static_cast<std::uint64_t>(degree));
      perm_compose_into(stack[j], chain.transversal(level, point), stack[j + 1U]);
      if (consistent(level + 1, stack[j + 1U]) && self(self, j + 1U)) {
        return true;
      }
    }
    return false;
  };
  return walk(walk, 0U);
}

// Orbits of a group on the unordered pairs of points; pair {i, j} (i < j)
// has index j (j - 1) / 2 + i.
inline std::size_t pair_index(int i, int j) {
  if (i > j) {
    std::swap(i, j);
  }
  return static_cast<std::size_t>(j) * static_cast<std::size_t>(j - 1) / 2U + static_cast<std::size_t>(i);
}

// The caller charges the returned labels (pair_index(degree - 2, degree - 1) + 1 entries).
inline std::vector<std::size_t> pair_orbit_labels(const std::vector<Perm> &gens, int degree, GroupBudget &budget) {
  const std::size_t pairs = pair_index(degree - 2, degree - 1) + 1U;
  std::vector<std::size_t> parent(pairs);
  for (std::size_t k = 0; k < pairs; ++k) {
    parent[k] = k;
  }
  const auto find = [&](std::size_t k) {
    while (parent[k] != k) {
      parent[k] = parent[parent[k]];
      k = parent[k];
    }
    return k;
  };
  std::size_t components = pairs;
  for (const Perm &g : gens) {
    if (components <= 1U) {
      break;
    }
    budget.spend(pairs);
    for (int j = 1; j < degree && components > 1U; ++j) {
      for (int i = 0; i < j; ++i) {
        const std::size_t a = find(pair_index(i, j));
        const std::size_t b = find(pair_index(g[static_cast<std::size_t>(i)], g[static_cast<std::size_t>(j)]));
        if (a != b) {
          parent[std::max(a, b)] = std::min(a, b);
          --components;
          if (components <= 1U) {
            break;
          }
        }
      }
    }
  }
  for (std::size_t k = 0; k < pairs; ++k) {
    parent[k] = find(k);
  }
  return parent;
}

// Conjugation invariant of an involution: the orbits of its fixed points and
// the orbits (on unordered pairs) of its two-cycles, sorted.
inline std::vector<std::int64_t> involution_signature(const Perm &t, const std::vector<int> &point_orbit,
                                                      const std::vector<std::size_t> &pair_orbit) {
  std::vector<std::int64_t> out;
  for (std::size_t x = 0; x < t.size(); ++x) {
    const auto y = static_cast<std::size_t>(t[x]);
    if (y == x) {
      out.push_back(-1 - static_cast<std::int64_t>(point_orbit[x]));
    } else if (x < y) {
      out.push_back(static_cast<std::int64_t>(pair_orbit[pair_index(static_cast<int>(x), static_cast<int>(y))]));
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

// The normal closure of `seeds` under conjugation by `conjugators`: each
// element added to the chain is conjugated by every conjugator until the
// chain contains all conjugates.
inline StabChain normal_closure(const std::vector<Perm> &seeds, const std::vector<Perm> &conjugators, int degree,
                                GroupBudget &budget) {
  StabChain chain(degree, budget);
  // Every element added and every conjugator inverse is charged before it is stored.
  ScopedCharge scratch(budget);
  std::vector<Perm> added;
  const auto add = [&](const Perm &x) {
    budget.spend(static_cast<std::uint64_t>(degree) * static_cast<std::uint64_t>(chain.depth() + 1));
    if (!perm_is_identity(x) && !chain.contains(x)) {
      chain.add_generators({x}, budget);
      scratch.add(static_cast<std::uint64_t>(degree) + entries_for<Perm>(1U));
      added.push_back(x);
    }
  };
  for (const Perm &s : seeds) {
    add(s);
  }
  std::vector<Perm> inverses;
  scratch.add(static_cast<std::uint64_t>(conjugators.size()) *
              (static_cast<std::uint64_t>(degree) + entries_for<Perm>(1U)));
  inverses.reserve(conjugators.size());
  for (const Perm &c : conjugators) {
    inverses.push_back(perm_inverse(c));
  }
  for (std::size_t k = 0; k < added.size(); ++k) {
    for (std::size_t c = 0; c < conjugators.size(); ++c) {
      add(permutation::perm_compose_three(conjugators[c], added[k], inverses[c]));
    }
  }
  return chain;
}

// One layer V = N / M of a central series of a 2-group P with elementary
// abelian layers: N = <M, basis[0..s)>, and chains[j] is the chain of
// <M, basis[0..j)>, so chains[0] is M and every chains[j] is normal in P
// (it contains M and lies in N, and N / M is central in P / M).
struct CentralLayer {
  std::vector<Perm> basis;
  std::vector<Perm> basis_inverse;
  std::vector<StabChain> chains;

  std::size_t dimension() const { return basis.size(); }

  // The coordinates of x in N modulo M over `basis`: x lies in chains[j]
  // and, from j = s down, x leaves chains[j - 1] exactly when its coordinate
  // j - 1 is one, and then x basis[j - 1]^{-1} lies in chains[j - 1].
  std::vector<char> coordinates(Perm x, GroupBudget &budget) const {
    std::vector<char> e(basis.size(), 0);
    Perm next;
    for (std::size_t j = basis.size(); j-- > 0U;) {
      budget.spend(static_cast<std::uint64_t>(x.size()) * static_cast<std::uint64_t>(chains[j].depth() + 1));
      if (!chains[j].contains(x)) {
        e[j] = 1;
        perm_compose_into(x, basis_inverse[j], next);
        x.swap(next);
      }
    }
    return e;
  }
};

// The lower exponent-2 central series P = L_1 > L_2 > ... > 1 of a 2-group,
// L_{i+1} = [L_i, P] L_i^2: the normal closure in P of the commutators of the
// generators of L_i with those of P and the squares of the generators of
// L_i (L_i / [L_i, P] is central, so squares of products are products of
// squares modulo [L_i, P]). Each layer L_i / L_{i+1} is elementary abelian
// and central in P / L_{i+1}; its basis is drawn from the generators of L_i.
inline std::vector<CentralLayer> exponent2_central_series(const std::vector<Perm> &p_gens, int degree,
                                                          GroupBudget &budget) {
  std::vector<CentralLayer> layers;
  StabChain current = build_chain(p_gens, degree, budget);
  while (current.depth() > 0) {
    const std::vector<Perm> &l_gens = current.strong_generators();
    ScopedCharge scratch(budget);
    scratch.add(static_cast<std::uint64_t>(l_gens.size()) * (1U + static_cast<std::uint64_t>(p_gens.size())) *
                (static_cast<std::uint64_t>(degree) + entries_for<Perm>(1U)));
    std::vector<Perm> seeds;
    for (const Perm &x : l_gens) {
      seeds.push_back(perm_compose(x, x));
      const Perm x_inverse = perm_inverse(x);
      for (const Perm &y : p_gens) {
        budget.spend(4U * static_cast<std::uint64_t>(degree));
        seeds.push_back(perm_compose(permutation::perm_compose_three(x_inverse, perm_inverse(y), x), y));
      }
    }
    StabChain lower = normal_closure(seeds, p_gens, degree, budget);
    CentralLayer layer;
    layer.chains.push_back(lower);
    for (const Perm &x : l_gens) {
      if (layer.chains.back().contains(x)) {
        continue;
      }
      StabChain grown = layer.chains.back();
      grown.add_generators({x}, budget);
      layer.basis.push_back(x);
      layer.basis_inverse.push_back(perm_inverse(x));
      layer.chains.push_back(std::move(grown));
    }
    current = std::move(lower);
    layers.push_back(std::move(layer));
  }
  return layers;
}

// One representative of every conjugacy class of nonidentity involutions of
// a 2-group P, from its central series, without listing the involutions.
//
// A node is an element g of P with g^2 in L_i representing a class of P / L_i,
// with generators of C, the preimage of its centralizer in P / L_i. Its
// children represent the classes of P / L_{i+1} inside it. For c in C,
// c g c^{-1} = g d(c) with d(c) = g^{-1} c g c^{-1} in L_i, and as L_i / L_{i+1}
// is central, d : C -> L_i / L_{i+1} is a homomorphism and c g m c^{-1} =
// g d(c) m modulo L_{i+1}. So the classes in g L_i are the cosets of the image
// of d, one per vector m supported on the columns outside the pivots of the
// row-reduced images of C's generators, every child has centralizer
// preimage ker d, and (g m)^2 = g^2 modulo L_{i+1}: the node has children of
// order at most two in P / L_{i+1} exactly when g^2 lies in L_{i+1}. ker d is
// the normal closure in C of the generators with zero image, the squares of
// the pivot generators and their commutators, since modulo those C is
// generated by commuting involutions whose images are independent. The
// leaves (L_i = 1) are the classes of elements of order at most two; the
// identity is skipped. Work per node is polynomial in the degree and log |P|.
template <class Visit>
inline void each_involution_class(const std::vector<Perm> &p_gens, int degree, ClassSearch &search,
                                  Visit &&visit) {
  GroupBudget &budget = search.budget;
  const std::vector<CentralLayer> layers = exponent2_central_series(p_gens, degree, budget);
  const std::uint64_t node_limit =
      search.max_nodes == 0U ? std::numeric_limits<std::uint64_t>::max() : search.max_nodes;
  const auto descend = [&](auto &&self, std::size_t i, const Perm &g, const std::vector<Perm> &c_gens) -> void {
    if (++search.nodes > node_limit) {
      throw BudgetExceeded("involution class search exceeded its node budget", false);
    }
    if (i == layers.size()) {
      if (!perm_is_identity(g)) {
        visit(g);
      }
      return;
    }
    const CentralLayer &layer = layers[i];
    budget.spend(static_cast<std::uint64_t>(degree) * static_cast<std::uint64_t>(layer.chains[0].depth() + 2));
    if (!layer.chains[0].contains(perm_compose(g, g))) {
      return;
    }
    const std::size_t s = layer.dimension();
    // One pivot or seed per generator of C, then the squares and
    // commutators of the pivots.
    const std::uint64_t perm_entries = static_cast<std::uint64_t>(degree) + entries_for<Perm>(1U);
    const auto c_count = static_cast<std::uint64_t>(c_gens.size());
    ScopedCharge scratch(budget);
    scratch.add(c_count * (perm_entries + entries_for<char>(s) + entries_for<std::vector<char>>(1U) +
                           entries_for<std::size_t>(1U)));
    const Perm g_inverse = perm_inverse(g);
    std::vector<std::vector<char>> pivot_rows;
    std::vector<std::size_t> pivot_columns;
    std::vector<Perm> pivots;
    std::vector<Perm> seeds;
    for (const Perm &c_in : c_gens) {
      budget.spend(4U * static_cast<std::uint64_t>(degree));
      Perm c = c_in;
      std::vector<char> v = layer.coordinates(
          perm_compose(permutation::perm_compose_three(g_inverse, c, g), perm_inverse(c)), budget);
      for (std::size_t k = 0; k < pivots.size(); ++k) {
        if (v[pivot_columns[k]] != 0) {
          for (std::size_t j = 0; j < s; ++j) {
            v[j] ^= pivot_rows[k][j];
          }
          c = perm_compose(c, pivots[k]);
        }
      }
      const auto lead = std::find(v.begin(), v.end(), char{1});
      if (lead == v.end()) {
        seeds.push_back(std::move(c));
      } else {
        pivot_columns.push_back(static_cast<std::size_t>(lead - v.begin()));
        pivot_rows.push_back(std::move(v));
        pivots.push_back(std::move(c));
      }
    }
    const auto p_count = static_cast<std::uint64_t>(pivots.size());
    scratch.add(p_count * (p_count + 1U) / 2U * perm_entries + entries_for<Perm>(c_count));
    seeds.reserve(seeds.size() + static_cast<std::size_t>(p_count * (p_count + 1U) / 2U));
    for (std::size_t a = 0; a < pivots.size(); ++a) {
      seeds.push_back(perm_compose(pivots[a], pivots[a]));
      const Perm a_inverse = perm_inverse(pivots[a]);
      for (std::size_t b = a + 1U; b < pivots.size(); ++b) {
        budget.spend(4U * static_cast<std::uint64_t>(degree));
        seeds.push_back(perm_compose(permutation::perm_compose_three(a_inverse, perm_inverse(pivots[b]), pivots[a]),
                                     pivots[b]));
      }
    }
    const StabChain kernel = normal_closure(seeds, pivots, degree, budget);
    const std::vector<Perm> &k_gens = kernel.strong_generators();
    std::vector<char> pivot_column(s, 0);
    for (std::size_t column : pivot_columns) {
      pivot_column[column] = 1;
    }
    std::vector<std::size_t> free;
    for (std::size_t j = 0; j < s; ++j) {
      if (pivot_column[j] == 0) {
        free.push_back(j);
      }
    }
    // Children g m in binary-counter order over the free columns.
    std::vector<char> chosen(free.size(), 0);
    for (;;) {
      Perm child = g;
      for (std::size_t f = 0; f < free.size(); ++f) {
        if (chosen[f] != 0) {
          child = perm_compose(child, layer.basis[free[f]]);
        }
      }
      self(self, i + 1U, child, k_gens);
      std::size_t f = 0;
      while (f < chosen.size() && chosen[f] != 0) {
        chosen[f++] = 0;
      }
      if (f == chosen.size()) {
        break;
      }
      chosen[f] = 1;
    }
  };
  descend(descend, 0U, perm_identity(degree), p_gens);
}

// The lexicographically smallest element of the left coset q D, from the
// chain of D (base 0..n-1): level by level the element of the level's
// transversal that minimizes the image of its base point.
inline Perm smallest_in_coset(const StabChain &d_chain, Perm q) {
  Perm next;
  for (int level = 0; level < d_chain.depth(); ++level) {
    int best = -1;
    for (int y : d_chain.orbit(level)) {
      if (best < 0 || q[static_cast<std::size_t>(y)] < q[static_cast<std::size_t>(best)]) {
        best = y;
      }
    }
    perm_compose_into(q, d_chain.transversal(level, best), next);
    q.swap(next);
  }
  return q;
}

// The axis-uniform subgroup C of a local Clifford group G on 3n points
// (point 3q+a is axis a of qubit q): the elements that apply the same
// single-qubit Clifford on every qubit. `gens` are the nonidentity
// generators of G and `lifting` its action on the qubits and points.
//
// A colouring gives the three points of every qubit the three colours, and
// G moves colourings with the points: (g c)(g(p)) = c(p). An element is
// axis-uniform exactly when it maps the standard colouring c0(3q+a) = a to
// a recolouring v c0, v in S3. The kernel K of the qubit action is normal in
// G, so G permutes the K-orbits of colourings taken up to recolouring, and
// the stabilizer of the class of c0 is C K, whose image in Q is D, the image
// of C: if g c0 = v k c0 with k in K then k^{-1} g is uniform. D comes from
// the orbit of that class under the generators, [Q : D] classes each kept
// as its least member (the least p -> v(c(k(p))) over v in S3 and k in K,
// read level by level from the chain of K, whose orbits lie inside qubits
// and so never tie), and the Schreier generators of its stabilizer, sifted
// into a chain of D. An element g over a generator of D, with L_q the axis map of g on
// qubit q, has the uniform element g k in g K, where k applies
// L_q^{-1} v on every qubit, for the v that puts k in K; these elements and
// the uniform elements of K (the recolourings v that lie in K) generate C.
//
// The generators returned are those of the subgroup search over the chain
// of G with the block-major base (all X points, then Z, then Y), its prefix
// test decided exactly by the chain of C on the same base: the first member
// of C in every branch the search opens. They depend on C and the chain of G
// only, and the search never enters a branch without a member.
inline SubgroupResult axis_uniform_subgroup(const std::vector<Perm> &gens, int n, const BlockAction &lifting,
                                            GroupBudget &budget, std::uint64_t max_nodes) {
  static constexpr int kAxisMaps[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  using Colouring = std::vector<std::uint8_t>;
  const int degree = 3 * n;
  const auto points = static_cast<std::size_t>(degree);
  const StabChain &kernel = lifting.chain;  // its levels from n on are the chain of K
  const int width = kernel.degree();
  ScopedCharge scratch(budget);
  // The working permutations (those of one lift included), the colourings
  // and the qubit permutations of the generators.
  scratch.add(12U * static_cast<std::uint64_t>(width) + 4U * entries_for<std::uint8_t>(points) +
              static_cast<std::uint64_t>(gens.size()) * (static_cast<std::uint64_t>(n) + entries_for<Perm>(1U)));
  Perm extended(static_cast<std::size_t>(width));
  Perm residue;
  Perm tmp;
  const auto in_kernel = [&](const Perm &k) {
    std::copy(k.begin(), k.end(), extended.begin());
    for (int b = degree; b < width; ++b) {
      extended[static_cast<std::size_t>(b)] = b;
    }
    budget.spend(static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(kernel.depth() + 1));
    return kernel.sift(extended, 0, width, residue, tmp) == width;
  };
  Colouring work(points);
  Colouring next(points);
  const auto least = [&](const Colouring &c, Colouring &out) {
    budget.spend(6U * static_cast<std::uint64_t>(degree) * static_cast<std::uint64_t>(kernel.depth() + 1));
    for (std::size_t m = 0; m < 6U; ++m) {
      for (std::size_t p = 0; p < points; ++p) {
        work[p] = static_cast<std::uint8_t>(kAxisMaps[m][c[p]]);
      }
      for (int level = n; level < kernel.depth(); ++level) {
        const StabChain::OrbitView orbit = kernel.orbit(level);
        int y = orbit[0];
        for (int z : orbit) {
          if (work[static_cast<std::size_t>(z)] < work[static_cast<std::size_t>(y)]) {
            y = z;
          }
        }
        if (y != orbit[0]) {
          const Perm &t = kernel.transversal(level, y);
          for (std::size_t p = 0; p < points; ++p) {
            next[p] = work[static_cast<std::size_t>(t[p])];
          }
          work.swap(next);
        }
      }
      if (m == 0U || work < out) {
        out = work;
      }
    }
  };
  std::vector<Perm> sigmas;
  for (const Perm &g : gens) {
    Perm sigma(static_cast<std::size_t>(n));
    for (int q = 0; q < n; ++q) {
      sigma[static_cast<std::size_t>(q)] = g[static_cast<std::size_t>(3 * q)] / 3;
    }
    sigmas.push_back(std::move(sigma));
  }
  // The orbit: per class its least colouring and a qubit permutation that
  // carries the class of c0 to it, with a hash index. A class is charged both
  // rows twice (for the growth of the vectors) and its index entry.
  std::vector<std::uint8_t> colourings;
  std::vector<int> carriers;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> index;
  std::size_t classes = 0U;
  const std::uint64_t class_entries =
      2U * (entries_for<std::uint8_t>(points) + static_cast<std::uint64_t>(n)) + 32U;
  const auto find = [&](const Colouring &key) -> std::ptrdiff_t {
    const auto it = index.find(hash_byte_storage(key.data(), points));
    if (it != index.end()) {
      for (std::size_t k : it->second) {
        if (std::memcmp(&colourings[k * points], key.data(), points) == 0) {
          return static_cast<std::ptrdiff_t>(k);
        }
      }
    }
    return -1;
  };
  const auto add = [&](const Colouring &key, const Perm &carrier) {
    scratch.add(class_entries);
    index[hash_byte_storage(key.data(), points)].push_back(classes);
    colourings.insert(colourings.end(), key.begin(), key.end());
    carriers.insert(carriers.end(), carrier.begin(), carrier.end());
    ++classes;
  };
  Colouring key(points);
  Colouring image(points);
  for (std::size_t p = 0; p < points; ++p) {
    image[p] = static_cast<std::uint8_t>(p % 3U);
  }
  least(image, key);
  add(key, perm_identity(n));
  StabChain d_chain(n, budget);
  std::vector<Perm> d_gens;
  for (std::size_t i = 0; i < classes; ++i) {
    for (std::size_t s = 0; s < gens.size(); ++s) {
      const Perm &g = gens[s];
      for (std::size_t p = 0; p < points; ++p) {
        image[static_cast<std::size_t>(g[p])] = colourings[i * points + p];
      }
      least(image, key);
      budget.spend(2U * static_cast<std::uint64_t>(n));
      const Perm carried(carriers.begin() + static_cast<std::ptrdiff_t>(i) * n,
                         carriers.begin() + static_cast<std::ptrdiff_t>(i + 1U) * n);
      const Perm moved = perm_compose(sigmas[s], carried);
      const std::ptrdiff_t j = find(key);
      if (j < 0) {
        add(key, moved);
        continue;
      }
      // A Schreier generator: it fixes the class of c0, so it lies in D.
      const Perm back(carriers.begin() + j * n, carriers.begin() + (j + 1) * n);
      Perm schreier = perm_compose(perm_inverse(back), moved);
      budget.spend(static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(d_chain.depth() + 1));
      if (!perm_is_identity(schreier) && !d_chain.contains(schreier)) {
        scratch.add(static_cast<std::uint64_t>(n) + entries_for<Perm>(2U));
        d_chain.add_generators({schreier}, budget);
        d_gens.push_back(std::move(schreier));
      }
    }
  }
  // Generators of C: a uniform element over every generator of D, and the
  // uniform elements of K.
  std::vector<Perm> c_gens;
  Perm k(points);
  for (const Perm &sigma : d_gens) {
    const Perm g = lifting.lift(sigma);
    bool lifted = false;
    for (const auto &v : kAxisMaps) {
      for (int q = 0; q < n; ++q) {
        int inverse[3];
        for (int b = 0; b < 3; ++b) {
          inverse[g[static_cast<std::size_t>(3 * q + b)] % 3] = b;
        }
        for (int a = 0; a < 3; ++a) {
          k[static_cast<std::size_t>(3 * q + a)] = 3 * q + inverse[v[a]];
        }
      }
      if (in_kernel(k)) {
        scratch.add(static_cast<std::uint64_t>(degree) + entries_for<Perm>(2U));
        c_gens.push_back(perm_compose(g, k));
        lifted = true;
        break;
      }
    }
    if (!lifted) {
      throw std::logic_error("an element of the uniform image has no uniform element over it");
    }
  }
  for (std::size_t m = 1; m < 6U; ++m) {
    for (std::size_t p = 0; p < points; ++p) {
      k[p] = static_cast<int>(p - p % 3U) + kAxisMaps[m][p % 3U];
    }
    if (in_kernel(k)) {
      scratch.add(static_cast<std::uint64_t>(degree) + entries_for<Perm>(2U));
      c_gens.push_back(k);
    }
  }
  const std::vector<int> base = block_major_base(degree, BlockSystem{3});
  const StabChain g_chain = build_chain(gens, degree, budget, base);
  const StabChain c_chain = build_chain(c_gens, degree, budget, base);
  const auto prefix_ok = [&](int count, const Perm &g) {
    budget.spend(static_cast<std::uint64_t>(degree) * static_cast<std::uint64_t>(count));
    return c_chain.sift(g, 0, count, residue, tmp) == count;
  };
  const auto member = [&](const Perm &g) { return c_chain.contains(g); };
  SubgroupResult out;
  out.group_order = g_chain.order();
  const StabChain found = subgroup_search(g_chain, prefix_ok, member, budget, max_nodes, out.nodes);
  out.generators = found.strong_generators();
  out.order = found.order();
  out.method = "search";
  return out;
}

}  // namespace detail

struct InvolutionClassResult {
  // One automorphism per class (input point labels) whose qubit permutation
  // is the class representative, as consecutive rows of 3n entries; the
  // identity class, when present, first.
  std::vector<std::int32_t> representatives;
  std::vector<std::string> class_sizes;  // qubit permutations in each class
  std::vector<std::int32_t> conjugators;  // generators of the axis-uniform subgroup, rows of 3n, input labels
  BigInt group_order;
  BigInt qubit_group_order;
  BigInt conjugating_order;
  bool conjugating_is_group = false;     // every generator acts uniformly on the axes
  BigInt sylow_order;
  std::uint64_t sylow_classes = 0U;      // classes of involutions of the Sylow 2-subgroup
  std::uint64_t conjugacy_tests = 0U;
  std::uint64_t cosets = 0U;             // cosets of the conjugating image, when it is proper and Q has an involution
  std::uint64_t nodes = 0U;
  std::uint64_t peak_entries = 0U;       // the most budget entries held at once
  bool complete = false;
  bool timed_out = false;
  std::string stop_reason;
};

// Conjugacy classes of the involutive qubit permutations of a local Clifford
// group G.
//
// G acts on 3n points, point `a * n + q` being Pauli axis `a` of qubit `q`;
// each element permutes the qubits and applies one single-qubit Clifford per
// qubit. Its image Q in Sym(n) is the group of qubit permutations. The
// classes are the orbits of the involutions of Q under conjugation by D, the
// image of the subgroup C of elements whose single-qubit Cliffords are all
// equal, and the identity when an involution fixes every qubit. C is G when
// every generator is uniform, otherwise it comes from axis_uniform_subgroup.
//
// Completeness rests on Sylow's theorem: an involution generates a 2-group,
// so it is Q-conjugate to an involution of any Sylow 2-subgroup P. The
// P-classes of involutions come from the central series of P (one
// representative each, see each_involution_class) and are fused into
// Q-classes by a conjugation invariant and an exact conjugacy test; the first
// representative met represents its class. When D < Q the Q-class of t splits into the D-classes
// of q t q^{-1}, one per double coset D q C_Q(t), found as the orbits of
// C_Q(t) on the left cosets of D. Class sizes are |Q : C_Q(t)|, resp.
// |D| |orbit| / |C_Q(t)|. Each representative is lifted to an element of G
// through the chain of G acting on qubits and axes. Time grows with the
// classes of P and of Q times a polynomial in n and log |P|, never with the
// number of involutions; when D < Q and Q has an involution, the [Q : D]
// cosets of D are listed once and each is visited once per generator of Q and
// of every centralizer C_Q(t); a C < G lists the [Q : D] points of the orbit
// that gives D once more. Memory holds the chains, the representatives, that
// orbit while D is computed and (when D < Q) the cosets. A budget stop clears
// `complete` and keeps the classes found.
inline InvolutionClassResult involution_classes(const std::vector<Perm> &generators_in, int n_qubits,
                                                GroupBudget &budget, std::uint64_t max_nodes) {
  if (n_qubits <= 0) {
    throw std::invalid_argument("involution classes need at least one qubit");
  }
  const int n = n_qubits;
  const int degree = 3 * n;
  // The relabelling maps and the relabelled generators live for the whole call.
  ScopedCharge setup(budget);
  setup.add(2U * static_cast<std::uint64_t>(degree) +
            static_cast<std::uint64_t>(generators_in.size()) *
                (static_cast<std::uint64_t>(degree) + entries_for<Perm>(1U)));
  // Relabel point a*n+q as 3q+a: the qubit of a point is then p / 3 and its
  // axis p % 3.
  std::vector<int> to_inner(static_cast<std::size_t>(degree));
  std::vector<int> to_outer(static_cast<std::size_t>(degree));
  for (int a = 0; a < 3; ++a) {
    for (int q = 0; q < n; ++q) {
      to_inner[static_cast<std::size_t>(a * n + q)] = 3 * q + a;
      to_outer[static_cast<std::size_t>(3 * q + a)] = a * n + q;
    }
  }
  const auto relabel = [&](const Perm &g, const std::vector<int> &into) {
    Perm image(static_cast<std::size_t>(degree));
    for (int p = 0; p < degree; ++p) {
      image[static_cast<std::size_t>(into[static_cast<std::size_t>(p)])] =
          into[static_cast<std::size_t>(g[static_cast<std::size_t>(p)])];
    }
    return image;
  };
  std::vector<Perm> gens;
  for (const Perm &g : dedup_nonidentity_perms(generators_in)) {
    if (static_cast<int>(g.size()) != degree) {
      throw std::invalid_argument("involution classes need permutations of degree 3n");
    }
    gens.push_back(relabel(g, to_inner));
  }
  const auto qubit_action = [&](const Perm &g) {
    Perm sigma(static_cast<std::size_t>(n));
    for (int q = 0; q < n; ++q) {
      sigma[static_cast<std::size_t>(q)] = g[static_cast<std::size_t>(3 * q)] / 3;
    }
    return sigma;
  };
  const auto uniform = [](const Perm &g) {
    int map[3] = {-1, -1, -1};
    for (std::size_t p = 0; p < g.size(); ++p) {
      int &target = map[p % 3U];
      const int axis = g[p] % 3;
      if (target < 0) {
        target = axis;
      } else if (target != axis) {
        return false;
      }
    }
    return true;
  };
  // Entries charged for one class (or coset): its qubit permutation, its
  // record with the growth of the vector holding it, its hash-index entry
  // and the Python list slots of its size; a known size adds the native
  // string and the Python string and integer made from it.
  const std::uint64_t class_entries = static_cast<std::uint64_t>(n) + 48U;
  const auto size_entries = [](const std::string &size) -> std::uint64_t {
    return size.empty() ? 0U : 48U + static_cast<std::uint64_t>(size.size());
  };
  InvolutionClassResult out;
  detail::ClassSearch search{budget, max_nodes};
  const Perm identity_q = perm_identity(n);
  std::unique_ptr<detail::BlockAction> lifting;
  std::vector<Perm> q_reps;
  std::vector<std::pair<Perm, std::string>> classes;
  try {
    // Pair-orbit labels and cosets live in this block only.
    ScopedCharge scratch(budget);
    // The qubit labels, the qubit images of the generators and the point orbits.
    scratch.add(static_cast<std::uint64_t>(degree) + 2U * static_cast<std::uint64_t>(n) +
                2U * static_cast<std::uint64_t>(gens.size()) *
                    (static_cast<std::uint64_t>(n) + entries_for<Perm>(1U)));
    std::vector<int> qubit_of(static_cast<std::size_t>(degree));
    for (int p = 0; p < degree; ++p) {
      qubit_of[static_cast<std::size_t>(p)] = p / 3;
    }
    lifting = std::make_unique<detail::BlockAction>(gens, degree, qubit_of, n, budget);
    out.group_order = lifting->chain.order();
    std::vector<Perm> conjugators;
    if (std::all_of(gens.begin(), gens.end(), uniform)) {
      conjugators = gens;
      out.conjugating_order = out.group_order;
      out.conjugating_is_group = true;
    } else {
      const SubgroupResult sub = detail::axis_uniform_subgroup(gens, n, *lifting, budget, max_nodes);
      conjugators = sub.generators;
      out.conjugating_order = sub.order;
    }
    budget.hold(static_cast<std::uint64_t>(conjugators.size()) * static_cast<std::uint64_t>(degree));
    for (const Perm &c : conjugators) {
      const Perm outer = relabel(c, to_outer);
      out.conjugators.insert(out.conjugators.end(), outer.begin(), outer.end());
    }
    std::vector<Perm> q_gens(gens.size());
    std::vector<Perm> d_gens(conjugators.size());
    std::transform(gens.begin(), gens.end(), q_gens.begin(), qubit_action);
    std::transform(conjugators.begin(), conjugators.end(), d_gens.begin(), qubit_action);
    q_gens = dedup_nonidentity_perms(q_gens);
    d_gens = dedup_nonidentity_perms(d_gens);
    const StabChain q_chain = build_chain(q_gens, n, budget);
    out.qubit_group_order = q_chain.order();
    const detail::OrderFactors q_factors = detail::chain_factors(q_chain);
    const std::vector<Perm> p_gens = detail::sylow2(q_gens, n, search);
    out.sylow_order = build_chain(p_gens, n, budget).order();
    std::vector<int> orbit;
    std::vector<std::size_t> pair_orbit;
    if (!p_gens.empty()) {
      orbit = detail::orbit_labels(q_gens, n);
      if (n > 1) {
        const std::size_t pairs = detail::pair_index(n - 2, n - 1) + 1U;
        scratch.add((pairs * sizeof(std::size_t) + sizeof(int) - 1U) / sizeof(int));
        pair_orbit = detail::pair_orbit_labels(q_gens, n, budget);
      }
    }

    // Build D's chain up front so we know whether coset splitting needs each
    // non-central representative's centralizer strong generators.
    const StabChain d_chain = out.conjugating_is_group ? StabChain(n, budget) : build_chain(d_gens, n, budget);
    const bool proper = !out.conjugating_is_group && !(d_chain.order() == out.qubit_group_order);
    const std::string q_order_str = out.qubit_group_order.str();
    const auto is_central = [&](const Perm &t) {
      return std::all_of(q_gens.begin(), q_gens.end(), [&](const Perm &g) {
        for (std::size_t i = 0; i < g.size(); ++i) {
          if (g[static_cast<std::size_t>(t[i])] != t[static_cast<std::size_t>(g[i])]) {
            return false;
          }
        }
        return true;
      });
    };

    // Q-classes: the first class representative of P met in each class.
    // Conjugate involutions share their signature and their centralizer
    // order, so only such pairs reach the conjugacy backtrack, which must
    // exhaust its tree to rule a pair out.
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> by_signature;
    std::vector<std::vector<std::int64_t>> q_signatures;
    std::vector<std::string> centralizer_orders;
    std::vector<detail::OrderFactors> centralizer_factors;
    std::vector<std::vector<Perm>> centralizer_gens;
    std::vector<bool> rep_central;
    detail::each_involution_class(p_gens, n, search, [&](const Perm &t) {
      ++out.sylow_classes;
      const std::vector<std::int64_t> signature = detail::involution_signature(t, orbit, pair_orbit);
      const std::uint64_t key =
          hash_byte_storage(signature.data(), signature.size() * sizeof(std::int64_t));
      std::vector<std::size_t> &bucket = by_signature[key];
      bool central = false;
      bool computed_centre = false;
      std::string centralizer_order;
      detail::OrderFactors centre_factors;
      std::vector<Perm> centre_gens;
      const auto ensure_centre = [&]() {
        if (computed_centre) {
          return;
        }
        computed_centre = true;
        central = is_central(t);
        if (central) {
          centralizer_order = q_order_str;
          centre_factors = q_factors;
        } else {
          const StabChain c = detail::centralizer(q_chain, t, search);
          centralizer_order = c.order().str();
          centre_factors = detail::chain_factors(c);
          if (proper) {
            centre_gens = c.strong_generators();
          }
        }
      };
      for (std::size_t index : bucket) {
        if (q_signatures[index] != signature) {
          continue;
        }
        ensure_centre();
        if (centralizer_orders[index] != centralizer_order) {
          continue;
        }
        ++out.conjugacy_tests;
        if (detail::conjugate_involutions(q_chain, t, q_reps[index], search)) {
          return;
        }
      }
      ensure_centre();
      budget.hold(class_entries);
      scratch.add(static_cast<std::uint64_t>(centre_gens.size()) * static_cast<std::uint64_t>(n));
      bucket.push_back(q_reps.size());
      q_reps.push_back(t);
      q_signatures.push_back(signature);
      centralizer_orders.push_back(std::move(centralizer_order));
      centralizer_factors.push_back(std::move(centre_factors));
      centralizer_gens.push_back(std::move(centre_gens));
      rep_central.push_back(central);
    });
    std::vector<std::size_t> rep_order(q_reps.size());
    std::iota(rep_order.begin(), rep_order.end(), std::size_t{0});
    std::sort(rep_order.begin(), rep_order.end(),
              [&](std::size_t a, std::size_t b) { return q_reps[a] < q_reps[b]; });

    // D-classes and their sizes.
    std::vector<Perm> cosets;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> coset_index;
    const auto find_coset = [&](const Perm &rep) -> std::ptrdiff_t {
      const auto it = coset_index.find(hash_perm_storage(rep.data(), rep.size()));
      if (it != coset_index.end()) {
        for (std::size_t index : it->second) {
          if (cosets[index] == rep) {
            return static_cast<std::ptrdiff_t>(index);
          }
        }
      }
      return -1;
    };
    const auto coset_of = [&](const Perm &g, const Perm &rep) {
      budget.spend(static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(d_chain.depth() + 1));
      return detail::smallest_in_coset(d_chain, perm_compose(g, rep));
    };
    // The cosets split classes; without a nonidentity involution there is none to split.
    if (proper && !q_reps.empty()) {
      cosets.push_back(detail::smallest_in_coset(d_chain, identity_q));
      coset_index[hash_perm_storage(cosets[0].data(), cosets[0].size())].push_back(0U);
      for (std::size_t k = 0; k < cosets.size(); ++k) {
        for (const Perm &g : q_gens) {
          Perm rep = coset_of(g, cosets[k]);
          if (find_coset(rep) < 0) {
            scratch.add(class_entries);
            coset_index[hash_perm_storage(rep.data(), rep.size())].push_back(cosets.size());
            cosets.push_back(std::move(rep));
          }
        }
      }
      out.cosets = cosets.size();
    }
    const detail::OrderFactors d_factors = detail::chain_factors(d_chain);
    for (std::size_t rep_idx : rep_order) {
      Perm &t = q_reps[rep_idx];
      const detail::OrderFactors &c_factors = centralizer_factors[rep_idx];
      const std::vector<Perm> &c_gens = rep_central[rep_idx] ? q_chain.strong_generators() : centralizer_gens[rep_idx];
      const auto size_of = [&](detail::OrderFactors size) {
        for (const auto &[prime, exponent] : c_factors) {
          size[prime] -= exponent;
        }
        return detail::factors_value(size).str();
      };
      if (!proper) {
        // The class takes over the storage (and the charge) of t.
        std::string size = size_of(q_factors);
        budget.hold(size_entries(size));
        classes.emplace_back(std::move(t), std::move(size));
      } else {
        // Orbits of C_Q(t) on the left cosets of D: the orbit through r D
        // gives the D-class of r^{-1} t r, of size |D| |orbit| / |C_Q(t)|.
        std::vector<char> seen(cosets.size(), 0);
        std::vector<std::size_t> queue;
        for (std::size_t start = 0; start < cosets.size(); ++start) {
          if (seen[start] != 0) {
            continue;
          }
          seen[start] = 1;
          queue.assign(1, start);
          for (std::size_t k = 0; k < queue.size(); ++k) {
            for (const Perm &c : c_gens) {
              const std::ptrdiff_t found_coset = find_coset(coset_of(c, cosets[queue[k]]));
              if (found_coset < 0) {
                throw std::logic_error("centralizer coset image missing");
              }
              const auto image = static_cast<std::size_t>(found_coset);
              if (seen[image] == 0) {
                seen[image] = 1;
                queue.push_back(image);
              }
            }
          }
          detail::OrderFactors size = d_factors;
          detail::add_factors(size, queue.size(), 1);
          std::string text = size_of(size);
          budget.hold(class_entries + size_entries(text));
          const Perm &r = cosets[start];
          classes.emplace_back(perm_compose(perm_inverse(r), perm_compose(t, r)), std::move(text));
        }
      }
    }
    out.complete = true;
  } catch (const BudgetExceeded &ex) {
    out.stop_reason = ex.what();
    out.timed_out = ex.timed_out;
  }
  const auto stop = [&](const BudgetExceeded &ex) {
    out.complete = false;
    if (out.stop_reason.empty()) {
      out.stop_reason = ex.what();
      out.timed_out = ex.timed_out;
    }
  };
  // A stop keeps the classes found: with their sizes once the split ran,
  // otherwise the Q-classes met so far, size unknown. Each class
  // representative of Q is moved into a class or dropped.
  if (classes.empty()) {
    for (Perm &t : q_reps) {
      classes.emplace_back(std::move(t), std::string());
    }
  }
  for (const Perm &t : q_reps) {
    if (!t.empty()) {
      budget.release(class_entries);
    }
  }
  std::vector<Perm>().swap(q_reps);
  std::sort(classes.begin(), classes.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  if (lifting) {
    try {
      // The identity permutation is the permutation of an involution exactly
      // when the kernel of the qubit action (the levels of the lifting chain
      // past the qubit labels) has even order; an involution of the kernel,
      // found as a power of a random kernel element, represents the class.
      std::int64_t kernel_twos = 0;
      for (int level = n; level < lifting->chain.depth(); ++level) {
        kernel_twos += __builtin_ctzll(static_cast<unsigned long long>(lifting->chain.orbit(level).size()));
      }
      // The temporaries of one lift (a few permutations of degree 4n), then
      // the rows of the representatives. When the rows do not fit, the last
      // classes are dropped first, which frees their storage for the rows of
      // the classes kept.
      const auto width = static_cast<std::uint64_t>(degree);
      const std::uint64_t workspace = 8U * static_cast<std::uint64_t>(lifting->chain.degree());
      const std::uint64_t extra = kernel_twos > 0 ? 1U : 0U;
      budget.hold(workspace + extra * size_entries("1"));
      const std::uint64_t wanted = classes.size() + extra;
      if (wanted * width > budget.available()) {
        // A dropped class frees its permutation (n entries) and its size;
        // its slot in `classes` stays until the end.
        const auto freed = static_cast<std::uint64_t>(n);
        const std::uint64_t fit = (budget.available() + classes.size() * freed) / (width + freed);
        const std::uint64_t keep = std::min<std::uint64_t>(classes.size(), fit - std::min(fit, extra));
        for (std::size_t index = static_cast<std::size_t>(keep); index < classes.size(); ++index) {
          budget.release(freed + size_entries(classes[index].second));
        }
        classes.resize(static_cast<std::size_t>(keep));
      }
      const std::uint64_t rows = std::min<std::uint64_t>(classes.size() + extra, budget.available() / width);
      budget.hold(rows * width);
      out.representatives.reserve(static_cast<std::size_t>(rows * width));
      out.class_sizes.reserve(static_cast<std::size_t>(rows));
      const auto append = [&](const Perm &g, std::string size) {
        const Perm outer = relabel(g, to_outer);
        out.representatives.insert(out.representatives.end(), outer.begin(), outer.end());
        out.class_sizes.push_back(std::move(size));
      };
      for (Perm z; kernel_twos > 0 && out.class_sizes.size() < rows && out.class_sizes.empty();) {
        z = detail::involution_power(lifting->points(detail::random_element(lifting->chain, search, n)));
        if (!perm_is_identity(z)) {
          append(z, "1");
        }
      }
      for (auto &[sigma, size] : classes) {
        if (out.class_sizes.size() == rows) {
          break;
        }
        append(lifting->lift(sigma), std::move(size));
        Perm().swap(sigma);
        budget.release(static_cast<std::uint64_t>(n));
      }
      budget.release(workspace);
      if (rows < wanted) {
        throw BudgetExceeded("group computation exceeded its memory budget", false);
      }
    } catch (const BudgetExceeded &ex) {
      stop(ex);
    }
  }
  out.nodes = search.nodes;
  out.peak_entries = budget.peak_entries();
  return out;
}

// The lexicographically first generating set of <generators>: repeatedly the
// least element, read as its image tuple, outside the group H of the
// elements chosen so far, until H is the whole group G.
//
// The chain of G has base 0..degree-1, so fixing the images of its first
// base points one level at a time visits the elements of G in increasing
// order: below a representative t at level j the images of base[j] are t(o)
// for o in the orbit of level j, and the child for o is t u_o. The subtree
// at level j is the coset t G_j of the stabilizer G_j of base[0..j). Once
// G_j lies in H the coset lies in H or misses it, decided by testing t; the
// least element of a coset outside H follows by taking the least image at
// every remaining level.
inline std::vector<Perm> lex_first_generators(const std::vector<Perm> &generators, int degree, GroupBudget &budget) {
  StabChain group(degree, budget);
  group.add_generators(generators, budget);
  const BigInt order = group.order();
  const int depth = group.depth();
  const auto d = static_cast<std::uint64_t>(degree);
  StabChain chosen_chain(degree, budget);
  std::vector<Perm> chosen;
  // A strong generator is stored at the level of the first base point it moves.
  const std::vector<Perm> &strong = group.strong_generators();
  const std::vector<int> &strong_levels = group.strong_generator_levels();
  std::vector<std::vector<std::size_t>> stored_at(static_cast<std::size_t>(depth));
  for (std::size_t s = 0; s < strong.size(); ++s) {
    stored_at[static_cast<std::size_t>(strong_levels[s])].push_back(s);
  }
  // H only grows: a strong generator found in H stays there.
  std::vector<char> in_h(strong.size(), 0);
  Perm cur;
  Perm tmp;
  // A sift scans every level and composes once per nontrivial level of H.
  std::uint64_t sift_work = d;
  auto member = [&](const Perm &g) {
    budget.spend(sift_work);
    return chosen_chain.sift(g, 0, degree, cur, tmp) == degree;
  };
  auto least_at = [&](int level, const Perm &rep) {
    int best = -1;
    for (int o : group.orbit(level)) {
      if (best < 0 || rep[static_cast<std::size_t>(o)] < rep[static_cast<std::size_t>(best)]) {
        best = o;
      }
    }
    return best;
  };
  // The levels with a nontrivial orbit, then depth: a trivial level fixes its
  // base point, so G_j = G_(j+1) and the search passes it unchanged.
  std::vector<int> moved;
  for (int level = 0; level < depth; ++level) {
    if (group.orbit(level).size() > 1U) {
      moved.push_back(level);
    }
  }
  moved.push_back(depth);
  struct Frame {
    std::size_t index;  // into `moved`
    Perm rep;
    std::vector<int> points;  // orbit points by increasing image, once opened
    std::size_t next = 0U;
    bool opened = false;
  };
  std::vector<char> inside(static_cast<std::size_t>(depth) + 1U, 0);
  while (!(chosen_chain.order() == order)) {
    // inside[j]: G_j lies in H, i.e. every strong generator stored at level >= j
    // is in H. Levels are tested from the deepest up to the first miss.
    std::fill(inside.begin(), inside.end(), 0);
    inside[static_cast<std::size_t>(depth)] = 1;
    for (int level = depth - 1; level >= 0; --level) {
      bool all_in = true;
      for (std::size_t s : stored_at[static_cast<std::size_t>(level)]) {
        if (in_h[s] == 0) {
          in_h[s] = static_cast<char>(member(strong[s]));
        }
        if (in_h[s] == 0) {
          all_in = false;
          break;
        }
      }
      if (!all_in) {
        break;
      }
      inside[static_cast<std::size_t>(level)] = 1;
    }
    Perm found;
    std::vector<Frame> stack;
    stack.push_back(Frame{0U, perm_identity(degree), {}, 0U, false});
    while (found.empty()) {
      Frame &frame = stack.back();
      const int level = moved[frame.index];
      if (!frame.opened) {
        frame.opened = true;
        if (inside[static_cast<std::size_t>(level)] != 0) {
          if (member(frame.rep)) {
            stack.pop_back();
            continue;
          }
          Perm rep = frame.rep;
          for (std::size_t index = frame.index; moved[index] < depth; ++index) {
            budget.spend(d);
            perm_compose_into(rep, group.transversal(moved[index], least_at(moved[index], rep)), tmp);
            rep.swap(tmp);
          }
          found = std::move(rep);
          break;
        }
        const auto orbit = group.orbit(level);
        budget.spend(static_cast<std::uint64_t>(orbit.size()));
        frame.points.assign(orbit.begin(), orbit.end());
        const Perm &rep = frame.rep;
        std::sort(frame.points.begin(), frame.points.end(), [&rep](int a, int b) {
          return rep[static_cast<std::size_t>(a)] < rep[static_cast<std::size_t>(b)];
        });
      }
      if (frame.next == frame.points.size()) {
        stack.pop_back();
        continue;
      }
      const int point = frame.points[frame.next++];
      budget.spend(d);
      Frame child{frame.index + 1U, perm_compose(frame.rep, group.transversal(level, point)), {}, 0U, false};
      stack.push_back(std::move(child));
    }
    chosen.push_back(found);
    chosen_chain.add_generators({found}, budget);
    sift_work = d;
    for (int level = 0; level < chosen_chain.depth(); ++level) {
      sift_work += chosen_chain.orbit(level).size() > 1U ? d : 0U;
    }
  }
  return chosen;
}

}  // namespace permutation_group
