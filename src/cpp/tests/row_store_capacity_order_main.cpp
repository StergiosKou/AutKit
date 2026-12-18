// A row store at its hard capacity keeps the same rows whatever order they arrive in: inserted directly in many
// shuffled orders, or split into shards that are absorbed in many orders. Supplied rows are always among them. A
// lighter class that arrives after a heavier one filled the store ends the same way as when it arrives first: the
// heavier class dropped by the guard and the store no longer full.
#include "../core/low_weight/row_store.hpp"

#include <array>
#include <iostream>
#include <random>
#include <set>
#include <tuple>

namespace {

constexpr std::size_t kCols = 100U;
constexpr std::size_t kWords = 2U;

using Row = std::array<std::uint64_t, kWords>;
using Contents = std::vector<std::pair<int, Row>>;

// An offered row: its weight, its words, and whether it is a supplied (input) row.
struct Offer {
  int weight;
  Row row;
  bool supplied;
  bool operator<(const Offer &other) const { return std::tie(weight, row) < std::tie(other.weight, other.row); }
};

Row row_of(std::initializer_list<std::size_t> bits) {
  Row row{};
  for (std::size_t bit : bits) {
    row[bit / 64U] |= 1ULL << (bit % 64U);
  }
  return row;
}

low_weight::ClassRetainingRowDeduper store(std::size_t guard, std::size_t hard_limit, int min_hits) {
  low_weight::ClassRetainingRowDeduper out;
  out.configure(0, false, 0, static_cast<long long>(guard), kCols);
  out.hard_row_limit = hard_limit;
  out.capacity_by_hash = true;
  out.min_row_hits = min_hits;
  return out;
}

struct Outcome {
  Contents rows;
  bool full;
  int reject_weight;
  bool operator==(const Outcome &other) const {
    return rows == other.rows && full == other.full && reject_weight == other.reject_weight;
  }
  bool operator!=(const Outcome &other) const { return !(*this == other); }
};

Contents contents(const low_weight::ClassRetainingRowDeduper &rows) {
  Contents out;
  rows.for_each_row([&](const std::uint64_t *row, std::size_t words, int weight) {
    Row copy{};
    std::copy_n(row, words, copy.begin());
    out.emplace_back(weight, copy);
  });
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

int main() {
  // 4,950 rows of weight 2, the lightest class, which alone passes both the guard and the capacity, and up to 600 rows
  // of weight 4; each weight-2 row comes three times. The 30 path rows {i, i + 1} are supplied: the input's rows.
  std::vector<Offer> offered;
  for (std::size_t i = 0U; i < kCols; ++i) {
    for (std::size_t j = i + 1U; j < kCols; ++j) {
      for (int copy = 0; copy < 3; ++copy) {
        offered.push_back({2, row_of({i, j}), copy == 0 && j == i + 1U && i < 30U});
      }
    }
  }
  for (std::size_t i = 0U; i < 600U; ++i) {
    offered.push_back({4, row_of({i % kCols, (i + 7U) % kCols, (i + 31U) % kCols, (i + 64U) % kCols}), false});
  }
  std::mt19937_64 rng(71);
  for (int min_hits : {0, 6}) {
    // At 1000 and 37 rows the 30 supplied rows fit with found rows beside them; at 16 they do not fit alone.
    for (std::size_t hard_limit : {std::size_t{1000}, std::size_t{37}, std::size_t{16}}) {
      const std::size_t guard = hard_limit - hard_limit / 8U;
      Contents reference;
      for (int order = 0; order < 40; ++order) {
        std::shuffle(offered.begin(), offered.end(), rng);
        auto direct = store(guard, hard_limit, min_hits);
        for (const Offer &entry : offered) {
          direct.insert(entry.row.data(), kWords, entry.weight, entry.supplied);
        }
        if (direct.row_count > hard_limit || !direct.capacity_reached) return 1;
        const Contents kept = contents(direct);
        if (order == 0) {
          reference = kept;
          if (kept.empty() || kept.front().first != 2 || kept.back().first != 2) return 2;
          std::size_t supplied_kept = 0U;
          for (const Offer &entry : offered) {
            if (entry.supplied && std::binary_search(kept.begin(), kept.end(), std::make_pair(2, entry.row))) {
              supplied_kept += 1U;
            }
          }
          // Every supplied row while they fit, else supplied rows alone.
          if (supplied_kept != std::min<std::size_t>(30U, kept.size()) || (hard_limit < 30U && supplied_kept == 0U)) {
            return 6;
          }
        } else if (kept != reference) {
          return 3;
        }
        // Three shards (no capacity of their own, as Stern's seed shards flush before theirs), absorbed in a
        // different order each time.
        std::vector<low_weight::ClassRetainingRowDeduper> shards;
        shards.reserve(3U);
        for (int shard = 0; shard < 3; ++shard) {
          shards.push_back(store(0U, 0U, min_hits));
        }
        for (std::size_t at = 0U; at < offered.size(); ++at) {
          shards[(at * 7U + static_cast<std::size_t>(order)) % 3U].insert(offered[at].row.data(), kWords,
                                                                           offered[at].weight, offered[at].supplied);
        }
        std::vector<int> absorb_order{0, 1, 2};
        std::shuffle(absorb_order.begin(), absorb_order.end(), rng);
        auto merged = store(guard, hard_limit, min_hits);
        for (int shard : absorb_order) {
          merged.absorb(std::move(shards[static_cast<std::size_t>(shard)]));
        }
        if (contents(merged) != reference) return 4;
      }
    }
  }
  // A class that alone fills the store (weight 6), lighter classes found before, between or after its rows (one class
  // that fills it too, weight 4, and three rows of weight 2), inserted directly or through shards: whatever the order,
  // the lightest class stays, the heavier ones are held out by the guard, and the store is full only while a class that
  // alone passes the capacity is in it.
  std::vector<Offer> heavy;
  heavy.reserve(600U);
  for (std::size_t i = 0U; i < 600U; ++i) {
    heavy.push_back({6, row_of({i % kCols, (i + 3U) % kCols, (i + 11U) % kCols, (i + 29U) % kCols, (i + 47U) % kCols,
                                (i + 71U) % kCols}),
                     false});
  }
  std::vector<Offer> middle;
  middle.reserve(600U);
  for (std::size_t i = 0U; i < 600U; ++i) {
    middle.push_back({4, row_of({i % kCols, (i + 7U) % kCols, (i + 31U) % kCols, (i + 64U) % kCols}), false});
  }
  std::vector<Offer> light;
  light.reserve(3U);
  for (std::size_t i = 0U; i < 3U; ++i) {
    light.push_back({2, row_of({i, i + 50U}), false});
  }
  const auto outcome = [](const low_weight::ClassRetainingRowDeduper &rows) {
    return Outcome{contents(rows), rows.capacity_reached, rows.memory_guard_reject_weight};
  };
  struct Mix {
    std::vector<const std::vector<Offer> *> parts;
    bool full;
    int lightest;
  };
  const std::vector<Mix> mixes{{{&heavy, &light}, false, 2}, {{&heavy, &middle}, true, 4},
                               {{&heavy, &middle, &light}, false, 2}, {{&middle, &light}, false, 2}};
  for (const Mix &mix : mixes) {
    std::vector<Offer> rows;
    for (const std::vector<Offer> *part : mix.parts) {
      rows.insert(rows.end(), part->begin(), part->end());
    }
    for (std::size_t hard_limit : {std::size_t{37}, std::size_t{16}}) {
      const std::size_t guard = hard_limit - hard_limit / 8U;
      Outcome reference;
      for (int order = 0; order < 400; ++order) {
        if (order == 0) {
          // The heaviest rows first, so the store fills before any lighter row arrives.
          std::sort(rows.begin(), rows.end(), [](const Offer &a, const Offer &b) { return a.weight > b.weight; });
        } else {
          std::shuffle(rows.begin(), rows.end(), rng);
        }
        auto direct = store(guard, hard_limit, 0);
        for (const Offer &entry : rows) {
          direct.insert(entry.row.data(), kWords, entry.weight, false);
        }
        const Outcome got = outcome(direct);
        if (order == 0) {
          reference = got;
          if (got.full != mix.full || got.rows.empty() || got.rows.front().first != mix.lightest ||
              got.rows.back().first != mix.lightest || direct.row_count > hard_limit) {
            return 7;
          }
        } else if (got != reference) {
          return 8;
        }
        std::vector<low_weight::ClassRetainingRowDeduper> shards;
        shards.reserve(3U);
        for (int shard = 0; shard < 3; ++shard) {
          shards.push_back(store(0U, 0U, 0));
        }
        for (std::size_t at = 0U; at < rows.size(); ++at) {
          shards[(at * 5U + static_cast<std::size_t>(order)) % 3U].insert(rows[at].row.data(), kWords,
                                                                          rows[at].weight, false);
        }
        std::vector<int> absorb_order{0, 1, 2};
        std::shuffle(absorb_order.begin(), absorb_order.end(), rng);
        auto merged = store(guard, hard_limit, 0);
        for (int shard : absorb_order) {
          merged.absorb(std::move(shards[static_cast<std::size_t>(shard)]));
        }
        if (outcome(merged) != reference) return 9;
      }
    }
  }
  // Below the capacity every row is kept, as before.
  auto roomy = store(0U, 1U << 20U, 0);
  for (const Offer &entry : offered) {
    roomy.insert(entry.row.data(), kWords, entry.weight, entry.supplied);
  }
  const std::set<Offer> distinct(offered.begin(), offered.end());
  if (roomy.row_count != distinct.size() || roomy.capacity_reached) return 5;
  std::cout << "a full row store keeps the same rows in every arrival order\n";
  return 0;
}
