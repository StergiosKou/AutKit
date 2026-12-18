// Exact indexed key/row storage, class retention and weight summaries.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <map>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../algebra/splitmix64.hpp"
#include "packed_matrix.hpp"
#include "packed_weight.hpp"
#include "search_control.hpp"

namespace low_weight {

using low_weight_native::RowStoreVector;


// Weight distribution of a retained row set under BOTH weight metrics.
//
// `min_weight` / `max_weight` / `counts` are always expressed in the SEARCH
// metric, i.e. the same metric the class store retained by, so `min_weight` is
// always a key of `counts` and always equals the smallest positive entry of
// `RowRetentionResult::retained_classes`.
// `metric` names it ("hamming" or "block-support"). The Hamming view is carried
// alongside unconditionally so consumers can read it directly.
struct WeightSummary {
  int min_weight = 0;
  int max_weight = 0;
  std::vector<int> counts;
  int hamming_min_weight = 0;
  int hamming_max_weight = 0;
  std::vector<int> hamming_counts;
  const char *metric = "hamming";
};

struct RowRetentionResult {
  std::vector<int> retained_classes;
  bool max_vectors_class_cap_bypassed = false;
};

// `tb` is mandatory and has no default: the search metric is a property of the
// run, so every call site states it and a block-support search reports
// block-support numbers.
static inline WeightSummary summarize_weight_counts(std::size_t cols,
                                                    const low_weight_native::PackedRows &rows,
                                                    int tb) {
  WeightSummary out;
  const bool block_support = tb > 1 && cols > 0U;
  out.metric = block_support ? "block-support" : "hamming";
  out.counts.assign(cols + 1U, 0);
  out.hamming_counts.assign(cols + 1U, 0);
  const auto add = [&out](const HammingBlockSupportWeight &weights) {
    const int hw = weights.hamming;
    const int w = weights.block_support;
    if (out.min_weight == 0 || w < out.min_weight) {
      out.min_weight = w;
    }
    if (w > out.max_weight) {
      out.max_weight = w;
    }
    if (w >= 0 && static_cast<std::size_t>(w) < out.counts.size()) {
      out.counts[static_cast<std::size_t>(w)] += 1;
    }
    if (out.hamming_min_weight == 0 || hw < out.hamming_min_weight) {
      out.hamming_min_weight = hw;
    }
    if (hw > out.hamming_max_weight) {
      out.hamming_max_weight = hw;
    }
    if (hw >= 0 && static_cast<std::size_t>(hw) < out.hamming_counts.size()) {
      out.hamming_counts[static_cast<std::size_t>(hw)] += 1;
    }
  };
  if (block_support && packed_block_support::is_block_layout(cols, tb)) {
    // One layout for every row (built with tb a constant for two and three blocks).
    packed_block_support::hamming_and_support_rows(
        rows.size(), [&rows](std::size_t index) { return rows.row(index); }, cols, tb, add);
    return out;
  }
  for (std::size_t index = 0U; index < rows.size(); ++index) {
    const std::uint64_t *row = rows.row(index);
    HammingBlockSupportWeight weights;
    if (block_support) {
      weights = hamming_and_block_support_weight(row, cols, tb);
    } else {
      weights.hamming = static_cast<int>(popcount_words(row, rows.words));
      weights.block_support = weights.hamming;
    }
    add(weights);
  }
  return out;
}

static inline void write_weight_counts_json(std::ostream &out, const std::vector<int> &weight_counts) {
  bool first = true;
  for (std::size_t w = 0; w < weight_counts.size(); ++w) {
    if (weight_counts[w] == 0) {
      continue;
    }
    if (!first) {
      out << ",";
    }
    first = false;
    out << "\"" << w << "\":" << weight_counts[w];
  }
}

static inline std::uint64_t hash_words(const std::uint64_t *row, std::size_t words) {
  std::uint64_t h = 0x6a09e667f3bcc909ULL ^ (static_cast<std::uint64_t>(words) * 0x9e3779b97f4a7c15ULL);
  for (std::size_t i = 0; i < words; ++i) {
    h ^= splitmix64(row[i] + i * 0x9e3779b97f4a7c15ULL);
    h *= 0x100000001b3ULL;
  }
  return splitmix64(h);
}

static inline std::uint64_t hash_words_masked(const std::uint64_t *row,
                                              std::size_t words,
                                              std::uint64_t tail_mask) {
  if (words == 0U) {
    return hash_words(row, 0U);
  }
  std::uint64_t h = 0x6a09e667f3bcc909ULL ^ (static_cast<std::uint64_t>(words) * 0x9e3779b97f4a7c15ULL);
  for (std::size_t i = 0; i + 1U < words; ++i) {
    h ^= splitmix64(row[i] + i * 0x9e3779b97f4a7c15ULL);
    h *= 0x100000001b3ULL;
  }
  const std::size_t last = words - 1U;
  h ^= splitmix64((row[last] & tail_mask) + last * 0x9e3779b97f4a7c15ULL);
  h *= 0x100000001b3ULL;
  return splitmix64(h);
}

static inline bool equal_words_masked(const std::uint64_t *stored,
                                      const std::uint64_t *candidate,
                                      std::size_t words,
                                      std::uint64_t tail_mask) {
  if (words == 0U) {
    return true;
  }
  if (stored[words - 1U] != (candidate[words - 1U] & tail_mask)) {
    return false;
  }
  return words == 1U || equal_words(stored, candidate, words - 1U);
}

// Compact open-addressed index for rows stored elsewhere. A slot contains only
// a hash and the row's 32-bit slab/vector index, avoiding an unordered-map
// node and a heap-allocated collision vector for almost every unique row.
// Equality remains word-exact and is supplied by the owning row container.
struct FlatRowIndex32 {
  static constexpr std::uint32_t kEmpty =
      std::numeric_limits<std::uint32_t>::max();
  RowStoreVector<std::uint32_t> slots;
  RowStoreVector<std::uint64_t> hashes;
  std::size_t entry_count = 0U;

  static std::size_t max_entries_for_capacity(std::size_t capacity) {
    // Compute floor(capacity * 0.7) without overflowing near SIZE_MAX.
    return (capacity / 10U) * 7U + ((capacity % 10U) * 7U) / 10U;
  }

  static std::size_t capacity_for(std::size_t expected_entries) {
    std::size_t capacity = 16U;
    while (expected_entries > max_entries_for_capacity(capacity)) {
      if (capacity > std::numeric_limits<std::size_t>::max() / 2U) {
        throw std::length_error("row hash index capacity overflow");
      }
      capacity *= 2U;
    }
    return capacity;
  }

  void rehash(std::size_t requested_capacity) {
    std::size_t capacity = capacity_for(entry_count);
    while (capacity < requested_capacity) {
      if (capacity > std::numeric_limits<std::size_t>::max() / 2U) {
        throw std::length_error("row hash index capacity overflow");
      }
      capacity *= 2U;
    }
    RowStoreVector<std::uint32_t> new_slots(capacity, kEmpty);
    RowStoreVector<std::uint64_t> new_hashes(capacity, 0ULL);
    const std::size_t mask = capacity - 1U;
    for (std::size_t old_pos = 0U; old_pos < slots.size(); ++old_pos) {
      const std::uint32_t index = slots[old_pos];
      if (index == kEmpty) {
        continue;
      }
      const std::uint64_t hash = hashes[old_pos];
      std::size_t pos = static_cast<std::size_t>(hash) & mask;
      while (new_slots[pos] != kEmpty) {
        pos = (pos + 1U) & mask;
      }
      new_slots[pos] = index;
      new_hashes[pos] = hash;
    }
    slots.swap(new_slots);
    hashes.swap(new_hashes);
  }

  void reserve(std::size_t expected_entries) {
    const std::size_t requested = capacity_for(expected_entries);
    if (slots.size() < requested) {
      rehash(requested);
    }
  }

  void clear() {
    std::fill(slots.begin(), slots.end(), kEmpty);
    entry_count = 0U;
  }

  void release() {
    RowStoreVector<std::uint32_t>().swap(slots);
    RowStoreVector<std::uint64_t>().swap(hashes);
    entry_count = 0U;
  }

  template <typename Equals>
  bool contains(std::uint64_t hash, Equals &&equals) const {
    if (slots.empty()) {
      return false;
    }
    const std::size_t mask = slots.size() - 1U;
    std::size_t pos = static_cast<std::size_t>(hash) & mask;
    while (slots[pos] != kEmpty) {
      if (hashes[pos] == hash && equals(slots[pos])) {
        return true;
      }
      pos = (pos + 1U) & mask;
    }
    return false;
  }

  void append(std::uint64_t hash, std::size_t index) {
    if (index >= static_cast<std::size_t>(kEmpty)) {
      throw std::length_error("row hash index exceeds 32-bit capacity");
    }
    if (slots.empty() ||
        entry_count + 1U > max_entries_for_capacity(slots.size())) {
      if (!slots.empty() &&
          slots.size() > std::numeric_limits<std::size_t>::max() / 2U) {
        throw std::length_error("row hash index capacity overflow");
      }
      rehash(slots.empty() ? 16U : slots.size() * 2U);
    }
    const std::size_t mask = slots.size() - 1U;
    std::size_t pos = static_cast<std::size_t>(hash) & mask;
    while (slots[pos] != kEmpty) {
      pos = (pos + 1U) & mask;
    }
    slots[pos] = static_cast<std::uint32_t>(index);
    hashes[pos] = hash;
    entry_count += 1U;
  }
};

// Packed-row hash set for one weight class (random-GE buckets and the Stern
// class store). Rows live in one
// contiguous u64 slab and the hash buckets store slab indices, so insertion
// costs a hash, a memcmp equality probe, and an amortized slab append without
// per-row heap allocation. Insert masks the tail word so byte-path and packed
// rows deduplicate identically.
struct PackedRowSet {
  static constexpr std::size_t kLinearIndexThreshold = 8U;
  std::size_t words = 0U;
  std::size_t ncols = 0U;
  std::uint64_t tail_mask = ~0ULL;
  RowStoreVector<std::uint64_t> slab;
  FlatRowIndex32 index;
  std::size_t count = 0U;

  void init(std::size_t cols) {
    ncols = cols;
    words = native_common::packed_word_count(cols);
    const std::size_t tail_bits = cols & 63U;
    tail_mask = (tail_bits == 0U) ? ~0ULL : ((1ULL << tail_bits) - 1ULL);
  }

  bool initialized() const { return words != 0U; }
  std::size_t size() const { return count; }
  bool empty() const { return count == 0U; }
  const std::uint64_t *row(std::size_t index) const { return slab.data() + index * words; }

  // Membership probe with exactly `insert`'s key derivation (tail mask, hash,
  // word equality), so `contains(x)` is true if and only if `insert(x)` would
  // return false. It is a const member and needs no scratch buffer, so several
  // threads may probe one set concurrently as long as nobody mutates it.
  bool contains(const std::uint64_t *row_in) const {
    if (count == 0U) {
      return false;
    }
    if (index.slots.empty()) {
      for (std::size_t row_index = 0U; row_index < count; ++row_index) {
        if (equal_words_masked(row(row_index), row_in, words, tail_mask)) {
          return true;
        }
      }
      return false;
    }
    const std::uint64_t h = hash_words_masked(row_in, words, tail_mask);
    return index.contains(h, [&](std::uint32_t row_index) {
      return equal_words_masked(
          row(static_cast<std::size_t>(row_index)), row_in, words, tail_mask);
    });
  }

  // The index of `row_in` in the set, or npos; `contains` with the position, under the same concurrency rule.
  static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();
  std::size_t find(const std::uint64_t *row_in) const {
    if (count == 0U) {
      return npos;
    }
    if (index.slots.empty()) {
      for (std::size_t row_index = 0U; row_index < count; ++row_index) {
        if (equal_words_masked(row(row_index), row_in, words, tail_mask)) {
          return row_index;
        }
      }
      return npos;
    }
    std::size_t found = npos;
    index.contains(hash_words_masked(row_in, words, tail_mask), [&](std::uint32_t row_index) {
      if (equal_words_masked(row(static_cast<std::size_t>(row_index)), row_in, words, tail_mask)) {
        found = static_cast<std::size_t>(row_index);
        return true;
      }
      return false;
    });
    return found;
  }

  void reserve(std::size_t rows) {
    if (words > 0U && rows > std::numeric_limits<std::size_t>::max() / words) {
      throw std::length_error("packed row-set reserve size overflow");
    }
    slab.reserve(rows * words);
    if (rows > kLinearIndexThreshold) {
      index.reserve(rows);
      if (index.entry_count == 0U && count > 0U) {
        for (std::size_t row_index = 0U; row_index < count; ++row_index) {
          index.append(
              hash_words(row(row_index), words), row_index);
        }
      }
    }
  }

  void clear() {
    slab.clear();
    index.clear();
    count = 0U;
  }

  void release() {
    PackedRowSet empty;
    *this = std::move(empty);
  }

  // Probe for duplicates before appending to the slab, using inline tail-word
  // masking so neither a scratch buffer nor a transient slab resize is needed.
  bool insert(const std::uint64_t *row_in) {
    if (words == 0U) {
      return false;
    }
    if (index.slots.empty()) {
      for (std::size_t row_index = 0U; row_index < count; ++row_index) {
        if (equal_words_masked(row(row_index), row_in, words, tail_mask)) {
          return false;
        }
      }
      const std::size_t start = slab.size();
      slab.insert(slab.end(), row_in, row_in + words);
      slab[start + words - 1U] &= tail_mask;
      count += 1U;
      if (count >= kLinearIndexThreshold) {
        index.reserve(count);
        for (std::size_t existing = 0U; existing < count; ++existing) {
          index.append(
              hash_words(row(existing), words), existing);
        }
      }
      return true;
    }
    const std::uint64_t h = hash_words_masked(row_in, words, tail_mask);
    if (index.contains(h, [&](std::uint32_t row_index) {
          return equal_words_masked(
              row(static_cast<std::size_t>(row_index)), row_in, words, tail_mask);
        })) {
      return false;
    }
    const std::size_t start = slab.size();
    slab.insert(slab.end(), row_in, row_in + words);
    slab[start + words - 1U] &= tail_mask;
    try {
      index.append(h, count);
    } catch (...) {
      slab.resize(start);
      throw;
    }
    count += 1U;
    return true;
  }

  // The index's hash of `row_in` (its tail masked).
  std::uint64_t row_hash(const std::uint64_t *row_in) const { return hash_words_masked(row_in, words, tail_mask); }

  // Keeps the rows `keep(row, hash)` accepts, in their order, and rebuilds the index in place: the slab only shrinks
  // and the index keeps its slots, so nothing is allocated. `moved(from, to)` follows each kept row to its new index.
  // Returns the rows dropped.
  template <typename Keep, typename Moved>
  std::size_t retain_if(Keep &&keep, Moved &&moved) {
    std::size_t kept = 0U;
    for (std::size_t from = 0U; from < count; ++from) {
      if (!keep(row(from), row_hash(row(from)))) {
        continue;
      }
      if (kept != from) {
        std::copy_n(slab.data() + from * words, words, slab.data() + kept * words);
      }
      moved(from, kept);
      kept += 1U;
    }
    const std::size_t dropped = count - kept;
    count = kept;
    slab.resize(kept * words);
    if (!index.slots.empty()) {
      index.clear();
      for (std::size_t at = 0U; at < count; ++at) {
        index.append(row_hash(row(at)), at);
      }
    }
    return dropped;
  }

  // Slab indices in packed-row byte order: the lexicographic order of emitted
  // rows and of the bounded rank scan.
  std::vector<std::uint32_t> sorted_indices() const {
    std::vector<std::uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0U);
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    auto bswap64 = [](std::uint64_t x) noexcept -> std::uint64_t {
#if defined(__GNUC__) || defined(__clang__)
      return __builtin_bswap64(x);
#else
      return ((x & 0x00000000000000ffULL) << 56U) | ((x & 0x000000000000ff00ULL) << 40U) |
             ((x & 0x0000000000ff0000ULL) << 24U) | ((x & 0x00000000ff000000ULL) << 8U) |
             ((x & 0x000000ff00000000ULL) >> 8U) | ((x & 0x0000ff0000000000ULL) >> 24U) |
             ((x & 0x00ff000000000000ULL) >> 40U) | ((x & 0xff00000000000000ULL) >> 56U);
#endif
    };
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
      const std::uint64_t *ra = row(a);
      const std::uint64_t *rb = row(b);
      for (std::size_t w = 0U; w < words; ++w) {
        if (ra[w] != rb[w]) {
          return bswap64(ra[w]) < bswap64(rb[w]);
        }
      }
      return false;
    });
#else
    const std::size_t bytes = words * sizeof(std::uint64_t);
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
      return std::memcmp(row(a), row(b), bytes) < 0;
    });
#endif
    return order;
  }

  void clear_reuse(std::size_t cols) {
    if (ncols != cols) {
      reset(cols);
      return;
    }
    if (count == 0U) {
      return;
    }
    count = 0U;
    slab.clear();
    if (!index.slots.empty()) {
      index.clear();
    }
  }

  void reset(std::size_t ncols) {
    PackedRowSet fresh;
    fresh.init(ncols);
    *this = std::move(fresh);
  }

};

// The one per-row memory model both engines size their retained stores with.
// A retained row is charged for its place in the search store (a packed
// PackedRowSet slab, up to 2x during slab growth, plus its index slot and
// hash at <=70% load including a rehash) and for every post-search copy that
// coexists with it until the caller releases the rows: the contiguous output
// slab, the transported bytes and the caller's dense one-byte-per-column
// working copies.
inline constexpr std::uint64_t kRetainedRowIndexBytes = 48U;
inline constexpr std::uint64_t kPostSearchPackedCopies = 2U;
inline constexpr std::uint64_t kPostSearchDenseCopies = 3U;

struct RetainedRowCost {
  std::uint64_t search_bytes = 0U;
  std::uint64_t post_search_bytes = 0U;
  std::uint64_t total() const { return search_bytes + post_search_bytes; }
};

static inline RetainedRowCost retained_row_cost(std::size_t cols) {
  const std::uint64_t payload =
      static_cast<std::uint64_t>(native_common::packed_word_count(cols)) * sizeof(std::uint64_t);
  RetainedRowCost cost;
  cost.search_bytes = 2U * payload + kRetainedRowIndexBytes;
  cost.post_search_bytes = kPostSearchPackedCopies * payload +
                           kPostSearchDenseCopies * static_cast<std::uint64_t>(cols);
  return cost;
}

// Each occupied class of a ClassRetainingRowDeduper is one ordered-map node
// holding a PackedRowSet header. Planners charge it once per class that can
// exist, on top of the per-row cost.
inline constexpr std::uint64_t kRetainedClassBytes = sizeof(PackedRowSet) + 64U;

// Class-atomic eviction shared by the Stern store guard and random-GE's
// accumulation cap. A store holding at least `capacity` rows receives one new,
// already deduplicated row of weight `incoming`. The row joins its class and
// whole classes are dropped heaviest first until the rows fit; the lightest
// class is always kept. Every class at or above `drop_from` goes, so what is
// kept is the longest lightest-class prefix that fits, whatever the arrival
// order, and a heavier incoming class is refused without touching lighter ones.
struct ClassEviction {
  int drop_from = 0;            // drop stored classes of weight >= drop_from; 0: none
  bool admit = true;            // the incoming row may be stored after the drop
  bool lightest_full = false;   // the incoming row's class is the lightest and alone overflows
};

static inline ClassEviction plan_class_eviction(
    std::vector<std::pair<int, std::size_t>> classes,  // stored (weight, rows), ascending
    std::size_t capacity,
    int incoming) {
  std::size_t total = 1U;
  for (const auto &entry : classes) {
    total += entry.second;
  }
  const auto at = std::lower_bound(
      classes.begin(), classes.end(), std::make_pair(incoming, std::size_t{0}));
  if (at != classes.end() && at->first == incoming) {
    at->second += 1U;
  } else {
    classes.insert(at, {incoming, 1U});
  }
  ClassEviction out;
  while (total > capacity && classes.size() > 1U) {
    total -= classes.back().second;
    out.drop_from = classes.back().first;
    classes.pop_back();
  }
  // Only the incoming row's own class may stay over capacity; a heavier
  // incoming class was dropped above and is refused.
  out.lightest_full = total > capacity && classes.front().first == incoming;
  out.admit = !out.lightest_full && (out.drop_from == 0 || incoming < out.drop_from);
  return out;
}

// Class-retaining store of exact, deduplicated rows. Each occupied
// search-metric weight class owns one PackedRowSet (one contiguous slab plus a
// 32-bit index) in an ordered map, so a retained row costs its packed words plus
// a few index bytes, empty weights cost nothing, and dropping a class is O(1).
// The map is the only record of which classes are retained and their sizes.
//
// The invariant is class-atomic: all rows in the active lowest positive weights
// are retained, while heavier classes are dropped whole. `rows_seen_before_prune`
// counts unique accepted rows plus rows rejected by the stream gate;
// `duplicate_rows` counts failed inserts.
struct ClassRetainingRowDeduper {
  std::map<int, PackedRowSet> classes;  // occupied classes, lightest first
  int heaviest_class_weight_ = 0;       // cached classes.rbegin()->first (0 when empty)
  std::size_t row_count = 0U;
  std::size_t row_words = 0U;
  int class_limit = 0;
  bool enabled = false;
  std::size_t rows_seen_before_prune = 0;
  std::size_t duplicate_rows = 0;
  std::size_t pruned_rows = 0;
  std::size_t row_cap_pruned_rows = 0;
  std::size_t rank_frontier_pruned_rows = 0;
  std::uint64_t prune_generation = 0U;
  std::size_t max_rows_held = 0;
  std::size_t max_rows_cap = 0;  // 0 = unbounded; class-window streaming cap
  // Memory guard: a new row that would take the store past this many rows is
  // admitted through plan_class_eviction(), dropping the heaviest whole classes
  // (each class kept or dropped whole) and keeping the lightest; rows at or above the
  // lowest dropped weight stay rejected. The final reject weight is the
  // lightest W whose classes <= W exceed the guard over all rows found --
  // independent of discovery order and thread schedule. In rank-support mode
  // the proved frontier is tried first. 0 disables the guard. Hits are
  // disclosed via `guard_pruned_rows`.
  std::size_t memory_guard_rows = 0;
  std::size_t guard_pruned_rows = 0;
  int memory_guard_reject_weight = 0;
  // Planned hard capacity: the store never holds more rows, and
  // `capacity_reached` records the memory stop. Only a lightest class that
  // alone fills the guard can reach it. A store whose rows arrive in an order
  // the schedule chooses sets `capacity_by_hash`; one that fills in a fixed
  // order (a CC walk's, a seed stream's) refuses the rows past its capacity,
  // which keeps more of them. With it, the class keeps its supplied
  // rows (the input's, `supplied_rows`) and exactly its other rows whose hash
  // (the class index's) is below `capacity_hash_limit`: the limit starts at
  // the largest hash and drops by an eighth (in integers, the same on every
  // platform) each time the rows kept would pass the capacity. Should it reach
  // zero, with the supplied rows alone still too many, `capacity_supplied_limit`
  // drops the same way over them. The rows kept are those below the first
  // limits at which they fit, whatever the order they arrive in, so no row
  // survives by arriving first, and while the class's supplied rows fit they
  // are all kept: the input's rows of that class stay, as arriving first used
  // to keep them. Rows heavier than that class are rejected from then on. A
  // capped class passed the guard alone, so the guard holds it out once any
  // lighter row is stored, and the capacity state leaves with the class: a
  // store whose lighter rows arrive after a heavier class filled it ends where
  // it ends when they arrive first, with the memory stop withdrawn. 0 disables
  // it.
  std::size_t hard_row_limit = 0U;
  bool capacity_by_hash = false;
  bool capacity_reached = false;
  int capacity_hit_weight = 0;
  std::size_t capacity_rejected_rows = 0U;
  int capacity_hash_weight = 0;
  std::uint64_t capacity_hash_limit = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t capacity_supplied_limit = std::numeric_limits<std::uint64_t>::max();
  // The supplied rows (insert()'s `seeded`), and those of the stores absorbed into this one: the input's own rows, so
  // at most as many as it has.
  PackedRowSet supplied_rows;
  std::size_t metric_ncols = 0U;
  int rank_frontier_target = 0;
  bool rank_frontier_enabled = false;
  int rank_frontier_weight = 0;
  std::size_t rank_frontier_checks = 0U;
  std::size_t next_frontier_probe_rows = 0U;
  // With a positive min_row_hits (the saturation stop's saturationMinHits), each class keeps its rows' hit counts.
  int min_row_hits = 0;
  std::map<int, RowHitCounter> row_hits;
  // The lightest weight the max_vectors row cap dropped a class at: that class and heavier ones lost rows the search
  // found, so the saturation stop can no longer judge them; zero while the cap has dropped none.
  int row_cap_drop_weight = 0;
  // Windowed counting for correlated samplers (a CC walk, windowedHits): a row gains at most one hit per hit_window,
  // which the sampler advances at each re-initialization; rows absorbed from the sampler's own shards count the same
  // way. The class totals are the one-more test's hits (windowed_class_hits).
  bool windowed_hits = false;
  std::uint32_t hit_window = 0U;
  // Set while absorb_round() runs: rows keep their exact hits instead of one per window.
  bool absorb_exact_hits = false;

  // Weight `weight`'s windowed hits; zero while hits are not counted or not windowed.
  std::uint64_t windowed_class_hits(int weight) const {
    const auto found = row_hits.find(weight);
    return found == row_hits.end() ? 0U : found->second.windowed_total;
  }

  void configure(int low_weight_class_count,
                 bool enable_streaming,
                 int max_vectors_cap = 0,
                 long long guard_rows = 0,
                 std::size_t ncols = 0U,
                 int input_rank = 0,
                 bool enable_rank_frontier = false) {
    const int new_class_limit = std::max(0, low_weight_class_count);
    const bool stream_by_class = enable_streaming && new_class_limit > 0;
    const std::size_t new_cap =
        stream_by_class && max_vectors_cap > 0 ? static_cast<std::size_t>(max_vectors_cap) : 0U;
    const std::size_t new_guard = guard_rows > 0 ? static_cast<std::size_t>(guard_rows) : 0U;
    // Streaming retention is safe only for explicit "keep the N lowest
    // classes" requests. In rank-support mode (class count 0) a heavier
    // class can be needed to span the rowspace, so `max_vectors` stays a
    // final soft cap.
    const int new_rank_target = std::max(0, input_rank);
    const bool new_rank_frontier = enable_rank_frontier && new_class_limit == 0 && new_rank_target > 0;
    if (memory_guard_rows != new_guard) {
      memory_guard_reject_weight = 0;
    }
    class_limit = new_class_limit;
    enabled = stream_by_class;
    max_rows_cap = new_cap;
    memory_guard_rows = new_guard;
    if (ncols > 0U) {
      metric_ncols = ncols;
    }
    rank_frontier_target = new_rank_target;
    rank_frontier_enabled = new_rank_frontier;
    rank_frontier_weight = 0;
    next_frontier_probe_rows = static_cast<std::size_t>(new_rank_target);
    // A store reconfigured while it holds rows trims to the new limits.
    if (enabled) {
      prune_to_class_limit();
      prune_to_row_cap();
    }
    while (memory_guard_rows > 0U && row_count > memory_guard_rows && classes.size() > 1U) {
      const int dropped_weight = classes.rbegin()->first;
      guard_pruned_rows += drop_class(dropped_weight);
      memory_guard_reject_weight = dropped_weight;
    }
  }

  std::size_t size() const { return row_count; }
  bool empty() const { return row_count == 0U; }
  int heaviest_class_weight() const noexcept { return heaviest_class_weight_; }

  // Distinct rows retained at one weight; zero when the class is absent.
  std::size_t class_size(int weight) const {
    const auto found = classes.find(weight);
    return found == classes.end() ? 0U : found->second.size();
  }

  // Ascending occupied class weights.
  std::vector<int> class_weights() const {
    std::vector<int> out;
    out.reserve(classes.size());
    for (const auto &entry : classes) {
      out.push_back(entry.first);
    }
    return out;
  }

  // Capacity admission and insertion must agree on which candidates need no
  // storage. Keep the decision here so callers cannot drift from retention.
  bool rejects_without_allocation(int weight) const {
    return rejection_reason(weight) != Rejection::None;
  }

  // Whether a row this store does not hold would be stored: of a weight it admits and, past its capacity, one the
  // capacity's hash limits keep. A row it refused once is refused again, since the limits and the reject weights only
  // move down.
  bool would_store(const std::uint64_t *row, std::size_t words, int weight) const {
    if (rejects_without_allocation(weight) || contains(row, words, weight)) {
      return false;
    }
    return capacity_hash_weight == 0 || weight < capacity_hash_weight ||
           (weight == capacity_hash_weight && capacity_keeps(row, capacity_row_hash(row, words)));
  }

  // Records `count` weights that rejects_without_allocation() refused, with the
  // same counters insert() applies, without touching any row.
  void note_rejected_weight(int weight) { reject_before_insert(weight); }
  void note_rejected_weight_count(int weight, std::size_t count) {
    if (count == 0U) return;
    const Rejection reason = rejection_reason(weight);
    if (reason != Rejection::None && reason != Rejection::Nonpositive) {
      rows_seen_before_prune += count;
      if (reason == Rejection::Guard) guard_pruned_rows += count;
      else pruned_rows += count;
    }
  }

  bool contains(const std::uint64_t *row, std::size_t words, int weight) const {
    const auto found = classes.find(weight);
    if (found == classes.end() || words != row_words) {
      return false;
    }
    return found->second.contains(row);
  }

  // Retained rows of `weight` produced fewer than min_row_hits times; zero while hits are not counted.
  std::uint64_t rows_below_min_hits(int weight) const {
    const auto found = row_hits.find(weight);
    return found == row_hits.end() ? 0U : found->second.below;
  }

  // Returns whether the row is retained after the insertion's own pruning. A seeded row is a supplied word, not a
  // search hit.
  bool insert(const std::uint64_t *row, std::size_t words, int weight, bool seeded = false) {
    if (store_row(row, words, weight, seeded ? 0U : 1U, seeded, windowed_hits) == nullptr) {
      return false;
    }
    if (enabled) {
      prune_to_class_limit();
      prune_to_row_cap();
    }
    if (rank_frontier_enabled &&
        (rank_frontier_weight == 0 || weight < rank_frontier_weight) &&
        row_count >= next_frontier_probe_rows) {
      prune_to_rank_frontier();
    }
    return classes.count(weight) != 0U;
  }

  // Merges `other` into this store, lightest class first, through the same
  // admission as insert() (class window, memory guard, hard capacity).
  // `on_retained` fires once per row retained for the first time at
  // insertion; a reported row can still be dropped later by a class-atomic
  // prune. A rank-support store probes its frontier once per absorb
  // (`force_frontier`) or on its geometric schedule (periodic shard flushes).
  template <typename OnRetained,
            typename = decltype(std::declval<OnRetained &>()(
                static_cast<const std::uint64_t *>(nullptr),
                std::size_t{0},
                0))>
  void absorb(ClassRetainingRowDeduper &&other,
              OnRetained &&on_retained,
              bool force_frontier = true) {
    const std::size_t seen_before_absorb = rows_seen_before_prune;
    const std::size_t pruned_before_absorb = pruned_rows;
    const std::size_t row_cap_pruned_before_absorb = row_cap_pruned_rows;
    const std::size_t rank_frontier_pruned_before_absorb = rank_frontier_pruned_rows;
    const std::size_t guard_pruned_before_absorb = guard_pruned_rows;
    duplicate_rows += other.duplicate_rows;
    rank_frontier_checks += other.rank_frontier_checks;
    capacity_rejected_rows += other.capacity_rejected_rows;
    if (other.capacity_reached &&
        (other.capacity_hit_weight <= 0 || !rejects_without_allocation(other.capacity_hit_weight))) {
      const bool was_unconditional = capacity_reached && capacity_hit_weight == 0;
      capacity_reached = true;
      if (!was_unconditional) {
        if (other.capacity_hit_weight <= 0) {
          capacity_hit_weight = 0;
        } else {
          capacity_hit_weight = capacity_hit_weight == 0
                                    ? other.capacity_hit_weight
                                    : std::min(capacity_hit_weight, other.capacity_hit_weight);
        }
      }
    }
    // Rows the other store's cap dropped are missing here too, whatever this store keeps.
    if (other.row_cap_drop_weight > 0) {
      note_row_cap_drop(other.row_cap_drop_weight);
    }
    max_rows_held = std::max(max_rows_held, other.max_rows_held);
    for (std::size_t index = 0U; index < other.supplied_rows.size(); ++index) {
      note_supplied(other.supplied_rows.row(index));
    }
    for (auto &entry : other.classes) {
      const int weight = entry.first;
      const PackedRowSet &source = entry.second;
      const auto source_hits = other.row_hits.find(weight);
      for (std::size_t index = 0U; index < source.size(); ++index) {
        // Rows keep the hits they gathered in `other`; a windowed store counts them in its current window.
        const std::uint32_t hits = source_hits == other.row_hits.end() ? 1U : source_hits->second.counts[index];
        const std::uint64_t *stored =
            store_row(source.row(index), other.row_words, weight, hits, false, windowed_hits);
        if (stored == nullptr) {
          continue;
        }
        on_retained(stored, row_words, weight);
        if (!rank_frontier_enabled && enabled) {
          prune_to_class_limit();
          prune_to_row_cap();
        }
      }
      entry.second.release();
    }
    if (rank_frontier_enabled) {
      prune_to_rank_frontier(force_frontier);
    }
    rows_seen_before_prune = seen_before_absorb + other.rows_seen_before_prune;
    pruned_rows = std::max(pruned_rows, pruned_before_absorb + other.pruned_rows);
    row_cap_pruned_rows =
        std::max(row_cap_pruned_rows, row_cap_pruned_before_absorb + other.row_cap_pruned_rows);
    rank_frontier_pruned_rows =
        std::max(rank_frontier_pruned_rows,
                 rank_frontier_pruned_before_absorb + other.rank_frontier_pruned_rows);
    guard_pruned_rows =
        std::max(guard_pruned_rows, guard_pruned_before_absorb + other.guard_pruned_rows);
    other.release_owned_storage();
  }

  void absorb(ClassRetainingRowDeduper &&other, bool force_frontier = true) {
    absorb(std::move(other),
           [](const std::uint64_t *, std::size_t, int) {},
           force_frontier);
  }

  // absorb() for one round of a stream that keeps its own store (the epoch lane): each row keeps exactly the hits it
  // gathered in `other`, and each class's windowed total gains `other`'s, where absorb() counts a repeat once per
  // window of this store. Exact because a round ends where `other` opens a new window, so no window of `other` spans
  // two rounds and every window it counted is new here.
  void absorb_round(ClassRetainingRowDeduper &&other) {
    std::vector<std::pair<int, std::uint64_t>> totals;
    totals.reserve(other.row_hits.size());
    for (const auto &entry : other.row_hits) {
      totals.emplace_back(entry.first, entry.second.windowed_total);
    }
    struct ExactHits {
      bool &flag;
      explicit ExactHits(bool &f) : flag(f) { flag = true; }
      ~ExactHits() { flag = false; }
      ExactHits(const ExactHits &) = delete;
      ExactHits &operator=(const ExactHits &) = delete;
    } exact(absorb_exact_hits);
    absorb(std::move(other), false);
    if (windowed_hits) {
      for (const auto &total : totals) {
        const auto found = row_hits.find(total.first);
        if (found != row_hits.end()) {
          found->second.windowed_total += total.second;
        }
      }
    }
  }

  // Visits every retained row, lightest class first, insertion order within a
  // class: f(row_words_ptr, words, weight).
  template <typename Visit>
  void for_each_row(Visit &&visit) const {
    for (const auto &entry : classes) {
      const PackedRowSet &rows = entry.second;
      for (std::size_t index = 0U; index < rows.size(); ++index) {
        visit(rows.row(index), row_words, entry.first);
      }
    }
  }

  // Lightest weight W* <= max_weight whose classes <= W* span `input_rank`; -1 if none.
  int rank_support_frontier(int input_rank, int max_weight = std::numeric_limits<int>::max()) const {
    return gf2_rank_scan(row_words, input_rank, [&](auto &&sink) {
             for (const auto &entry : classes) {
               if (entry.first > max_weight) {
                 return;
               }
               const PackedRowSet &rows = entry.second;
               for (std::size_t index = 0U; index < rows.size(); ++index) {
                 if (sink(rows.row(index), entry.first)) {
                   return;
                 }
               }
             }
           }).second;
  }

  // GF(2) rank (capped at `target_rank`) of one retained class.
  int class_rank(int weight, int target_rank) const {
    const auto found = classes.find(weight);
    if (found == classes.end()) {
      return 0;
    }
    const PackedRowSet &rows = found->second;
    return gf2_rank_scan(row_words, target_rank, [&](auto &&sink) {
             for (std::size_t index = 0U; index < rows.size(); ++index) {
               if (sink(rows.row(index), weight)) {
                 return;
               }
             }
           }).first;
  }

  void finalize_rank_frontier() { prune_to_rank_frontier(true); }

  // Moves every retained row into one contiguous slab, ordered by (class
  // weight, packed row bytes), copying each row once and releasing each class as
  // soon as it is copied.
  low_weight_native::PackedRows take_rows() {
    low_weight_native::PackedRows out;
    out.words = row_words;
    out.slab.reserve(row_count * row_words);
    std::vector<std::uint32_t> order;
    while (!classes.empty()) {
      const PackedRowSet &rows = classes.begin()->second;
      order.resize(rows.size());
      std::iota(order.begin(), order.end(), 0U);
      // Byte order of the little-endian packed row: the order Python's
      // canonical dedup sorts by, so a Hamming-ordered result needs no gather.
      std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return std::memcmp(rows.row(a), rows.row(b), row_words * sizeof(std::uint64_t)) < 0;
      });
      for (std::uint32_t index : order) {
        out.append(rows.row(index));
      }
      classes.erase(classes.begin());
    }
    release_owned_storage();
    return out;
  }

 private:
  enum class Rejection { None, Nonpositive, Retention, Guard };

  std::size_t bucket_cols() const {
    return metric_ncols > 0U ? metric_ncols : row_words * 64U;
  }

  PackedRowSet &bucket(int weight, std::size_t words) {
    row_words = words;  // every row of one store shares its packed width
    const auto inserted = classes.try_emplace(weight);
    if (inserted.second) {
      inserted.first->second.init(bucket_cols());
      if (weight > heaviest_class_weight_) {
        heaviest_class_weight_ = weight;
      }
    }
    return inserted.first->second;
  }

  // The one admission path for insert() and absorb(): class window, memory
  // guard, hard capacity, then deduplicating storage. Returns the stored copy,
  // or nullptr when the row is refused or already present. With hit counting,
  // a row already present gains `hits`, or under `windowed` one hit per window.
  const std::uint64_t *store_row(const std::uint64_t *row, std::size_t words, int weight, std::uint32_t hits,
                                 bool seeded, bool windowed) {
    if (reject_before_insert(weight)) {
      return nullptr;
    }
    if (seeded) {
      note_supplied(row);
    }
    if (capacity_hash_weight != 0 && weight >= capacity_hash_weight &&
        (weight > capacity_hash_weight || !capacity_keeps(row, capacity_row_hash(row, words)))) {
      rows_seen_before_prune += 1U;
      capacity_rejected_rows += 1U;
      if (weight > capacity_hash_weight && memory_guard_rows > 0U) {
        // The guard holds out every class heavier than one that alone passes it, as it does for the heavier rows
        // stored before the class filled: its reject weight is the lightest of them, whichever came first.
        memory_guard_reject_weight =
            memory_guard_reject_weight == 0 ? weight : std::min(memory_guard_reject_weight, weight);
      }
      return nullptr;
    }
    if (min_row_hits > 0) {
      const auto found = classes.find(weight);
      const std::size_t index = found == classes.end() ? PackedRowSet::npos : found->second.find(row);
      if (index != PackedRowSet::npos) {
        RowHitCounter &counter = row_hits[weight];
        if (absorb_exact_hits) {
          // A round's rows carry their exact hits (absorb_round()); the class total is added there.
          counter.add_hits(min_row_hits, index, hits);
        } else if (windowed && hits > 0U) {
          // Every repeat is checked against its window: the class total feeds the one-more test.
          counter.add_hit_in_window(min_row_hits, index, hit_window);
        } else if (hits > 0U && counter.short_of(min_row_hits, index)) {
          counter.add_hits(min_row_hits, index, hits);
        }
        duplicate_rows += 1U;
        return nullptr;
      }
    }
    const bool at_guard = memory_guard_rows > 0U && row_count >= memory_guard_rows;
    const bool at_limit = hard_row_limit > 0U && row_count >= hard_row_limit;
    if (at_guard || at_limit) {
      // Deduplicate before evicting: a rediscovered row needs no room
      // (when min_row_hits > 0, the lookup above already returned on hit).
      if (min_row_hits == 0 && contains(row, words, weight)) {
        duplicate_rows += 1U;
        return nullptr;
      }
      if (!make_room(row, words, weight)) {
        return nullptr;
      }
    }
    PackedRowSet &target = bucket(weight, words);
    if (!target.insert(row)) {
      duplicate_rows += 1U;
      return nullptr;
    }
    rows_seen_before_prune += 1U;
    row_count += 1U;
    max_rows_held = std::max(max_rows_held, row_count);
    const std::uint64_t *stored = target.row(target.size() - 1U);
    if (capacity_hash_weight != 0 && weight < capacity_hash_weight && memory_guard_rows > 0U) {
      // The capped class alone passed the guard, so beside this lighter row the guard rejects it: drop it, as the guard
      // does when the lighter row came first. Its capacity state leaves with it (drop_class()).
      const int capped = capacity_hash_weight;
      if (classes.count(capped) != 0U) {
        guard_pruned_rows += drop_class(capped);
      } else {
        clear_capacity();
      }
      memory_guard_reject_weight =
          memory_guard_reject_weight == 0 ? capped : std::min(memory_guard_reject_weight, capped);
    }
    if (min_row_hits > 0) {
      RowHitCounter &counter = row_hits[weight];
      if (absorb_exact_hits) {
        counter.add_row(min_row_hits, hits);
        if (windowed_hits) {
          counter.windows.push_back(hit_window);
        }
      } else if (windowed_hits) {
        // Every row of a windowed store carries a window, whichever path added it.
        counter.add_row_in_window(min_row_hits, hits, hit_window);
      } else {
        counter.add_row(min_row_hits, hits);
      }
    }
    return stored;
  }

  // Makes room for one new row of `weight` in a store at its guard or hard
  // capacity. Returns false when the row is refused.
  bool make_room(const std::uint64_t *row, std::size_t words, int weight) {
    if (memory_guard_rows > 0U && row_count >= memory_guard_rows &&
        rank_frontier_enabled) {
      prune_to_rank_frontier();
      if (reject_before_insert(weight)) {
        return false;
      }
    }
    if (memory_guard_rows > 0U && row_count >= memory_guard_rows) {
      std::vector<std::pair<int, std::size_t>> counts;
      counts.reserve(classes.size());
      for (const auto &entry : classes) {
        counts.emplace_back(entry.first, entry.second.size());
      }
      const ClassEviction plan =
          plan_class_eviction(std::move(counts), memory_guard_rows, weight);
      if (plan.drop_from > 0) {
        while (!classes.empty() && classes.rbegin()->first >= plan.drop_from) {
          guard_pruned_rows += drop_class(classes.rbegin()->first);
        }
        memory_guard_reject_weight =
            memory_guard_reject_weight == 0
                ? plan.drop_from
                : std::min(memory_guard_reject_weight, plan.drop_from);
      }
      if (!plan.admit && !plan.lightest_full) {
        rows_seen_before_prune += 1U;
        guard_pruned_rows += 1U;
        return false;
      }
    }
    if (hard_row_limit > 0U && row_count >= hard_row_limit) {
      capacity_reached = true;
      capacity_hit_weight = capacity_hit_weight == 0 ? weight : std::min(capacity_hit_weight, weight);
      // The planned guard sits below the capacity and evicts heavier classes
      // first, so only the row's own class is left here; anything else is
      // refused as before.
      if (!capacity_by_hash || classes.size() != 1U || classes.begin()->first != weight) {
        capacity_rejected_rows += 1U;
        return false;
      }
      if (capacity_hash_weight != weight) {
        capacity_hash_weight = weight;
        capacity_hash_limit = std::numeric_limits<std::uint64_t>::max();
        capacity_supplied_limit = std::numeric_limits<std::uint64_t>::max();
      }
      const std::uint64_t hash = capacity_row_hash(row, words);
      // Each step drops the rows the lower limit no longer keeps; the loop ends once the row fits or falls outside.
      while (row_count >= hard_row_limit && capacity_keeps(row, hash)) {
        std::uint64_t &limit = capacity_hash_limit > 0U ? capacity_hash_limit : capacity_supplied_limit;
        limit -= std::max<std::uint64_t>(1U, limit >> 3U);
        capacity_rejected_rows += retain_capacity_rows();
      }
      if (!capacity_keeps(row, hash)) {
        capacity_rejected_rows += 1U;
        return false;
      }
    }
    return true;
  }

  void note_supplied(const std::uint64_t *row) {
    if (!supplied_rows.initialized()) {
      supplied_rows.init(bucket_cols());
    }
    supplied_rows.insert(row);
  }

  // Whether the capacity limits keep a row of the capped class with this hash.
  bool capacity_keeps(const std::uint64_t *row, std::uint64_t hash) const {
    return hash < capacity_hash_limit || (hash < capacity_supplied_limit && supplied_rows.contains(row));
  }

  // The class index's hash of a row of this store (its tail masked), the key of the capacity limit.
  std::uint64_t capacity_row_hash(const std::uint64_t *row, std::size_t words) const {
    const std::size_t tail_bits = bucket_cols() & 63U;
    return hash_words_masked(row, words, tail_bits == 0U ? ~0ULL : ((1ULL << tail_bits) - 1ULL));
  }

  // Drops the capped class's rows the capacity limits no longer keep, with their hit counts. Returns the rows dropped.
  std::size_t retain_capacity_rows() {
    const auto found = classes.find(capacity_hash_weight);
    if (found == classes.end()) {
      return 0U;
    }
    const auto hits = row_hits.find(capacity_hash_weight);
    RowHitCounter *counter = hits == row_hits.end() ? nullptr : &hits->second;
    const auto keep = [&](const std::uint64_t *row, std::uint64_t hash) { return capacity_keeps(row, hash); };
    const std::size_t dropped = found->second.retain_if(keep, [&](std::size_t from, std::size_t to) {
      if (counter != nullptr) {
        counter->counts[to] = counter->counts[from];
        if (!counter->windows.empty()) {
          counter->windows[to] = counter->windows[from];
        }
      }
    });
    if (counter != nullptr) {
      const std::size_t kept = found->second.size();
      counter->counts.resize(kept);
      if (!counter->windows.empty()) {
        counter->windows.resize(kept);
      }
      counter->below = static_cast<std::uint64_t>(std::count_if(
          counter->counts.begin(), counter->counts.end(),
          [&](std::uint8_t count) { return static_cast<int>(count) < min_row_hits; }));
    }
    if (found->second.empty()) {
      classes.erase(found);
      row_hits.erase(capacity_hash_weight);
      heaviest_class_weight_ = classes.empty() ? 0 : classes.rbegin()->first;
    }
    row_count -= dropped;
    if (dropped > 0U) {
      prune_generation += 1U;
    }
    return dropped;
  }

  Rejection rejection_reason(int weight) const {
    if (weight <= 0) return Rejection::Nonpositive;
    if (enabled && should_reject_weight(weight)) return Rejection::Retention;
    if (memory_guard_reject_weight > 0 && weight >= memory_guard_reject_weight) {
      return Rejection::Guard;
    }
    if (rank_frontier_weight > 0 && weight > rank_frontier_weight) {
      return Rejection::Retention;
    }
    return Rejection::None;
  }

  bool reject_before_insert(int weight) {
    const Rejection reason = rejection_reason(weight);
    if (reason == Rejection::None) return false;
    if (reason != Rejection::Nonpositive) {
      rows_seen_before_prune += 1U;
      if (reason == Rejection::Guard) guard_pruned_rows += 1U;
      else pruned_rows += 1U;
    }
    return true;
  }

  std::size_t drop_class(int weight) {
    const auto found = classes.find(weight);
    const std::size_t dropped = found->second.size();
    classes.erase(found);
    row_hits.erase(weight);
    heaviest_class_weight_ = classes.empty() ? 0 : classes.rbegin()->first;
    row_count -= dropped;
    prune_generation += 1U;
    if (weight == capacity_hash_weight) {
      clear_capacity();
    }
    return dropped;
  }

  // The capped class left the store: the store is no longer full, and the class's hash limits no longer apply.
  void clear_capacity() {
    capacity_hash_weight = 0;
    capacity_hash_limit = std::numeric_limits<std::uint64_t>::max();
    capacity_supplied_limit = std::numeric_limits<std::uint64_t>::max();
    capacity_hit_weight = 0;
    capacity_reached = false;
  }

  void release_owned_storage() {
    decltype(classes)().swap(classes);
    decltype(row_hits)().swap(row_hits);
    supplied_rows.release();
    heaviest_class_weight_ = 0;
    row_count = 0U;
  }

  bool should_reject_weight(int weight) const {
    return class_limit > 0 && static_cast<int>(classes.size()) >= class_limit &&
           weight > heaviest_class_weight_;
  }

  void prune_to_class_limit() {
    if (!enabled || class_limit <= 0) {
      return;
    }
    while (static_cast<int>(classes.size()) > class_limit) {
      const std::size_t dropped = drop_class(classes.rbegin()->first);
      pruned_rows += dropped;
    }
  }

  void prune_to_rank_frontier(bool force = false) {
    if (!rank_frontier_enabled ||
        row_count < static_cast<std::size_t>(rank_frontier_target)) {
      return;
    }
    if (!force && row_count < next_frontier_probe_rows) {
      return;
    }
    if (!force) {
      const std::size_t growth = std::max<std::size_t>(1U, row_count / 2U);
      next_frontier_probe_rows =
          row_count > std::numeric_limits<std::size_t>::max() - growth
              ? std::numeric_limits<std::size_t>::max()
              : row_count + growth;
    }
    rank_frontier_checks += 1U;
    const int frontier = rank_support_frontier(rank_frontier_target);
    if (frontier <= 0) {
      return;
    }
    rank_frontier_weight = frontier;
    while (!classes.empty() && classes.rbegin()->first > rank_frontier_weight) {
      const std::size_t dropped = drop_class(classes.rbegin()->first);
      pruned_rows += dropped;
      rank_frontier_pruned_rows += dropped;
    }
  }

  void prune_to_row_cap() {
    if (max_rows_cap == 0U || row_count <= max_rows_cap) {
      return;
    }
    // Drop the highest-weight classes first; one class is always kept. If
    // that single lowest class alone exceeds the cap, the class is kept whole
    // and the cap exceeded (`max_vectors_class_cap_bypassed` records it).
    while (row_count > max_rows_cap && classes.size() > 1U) {
      const int weight = classes.rbegin()->first;
      const std::size_t dropped = drop_class(weight);
      pruned_rows += dropped;
      row_cap_pruned_rows += dropped;
      note_row_cap_drop(weight);
    }
  }

  // The cap dropped rows of `weight`, here or in a store merged in: that class and heavier ones can no longer look
  // saturated.
  void note_row_cap_drop(int weight) {
    row_cap_drop_weight = row_cap_drop_weight == 0 ? weight : std::min(row_cap_drop_weight, weight);
  }
};

}  // namespace low_weight
