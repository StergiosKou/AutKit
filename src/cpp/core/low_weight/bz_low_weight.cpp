// Brouwer-Zimmermann low-weight core (contract in bz_low_weight.hpp).
#include "bz_low_weight.hpp"
#include "../algebra/deadline_clock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../algebra/checked_math.hpp"
#include "../algebra/packed_popcount.hpp"
#include "../algebra/packed_rref.hpp"
#include "../algebra/packed_words.hpp"
#include "../algebra/simd/cpu_features.hpp"
#include "../algebra/splitmix64.hpp"
#include "../io/binary_io.hpp"
#include "threading.hpp"

namespace low_weight_native {
namespace {

using Clock = autkit_clock::Clock;
using Word = std::uint64_t;

constexpr std::uint64_t kSaturated = std::numeric_limits<std::uint64_t>::max();
constexpr std::int64_t kUnbounded = std::numeric_limits<std::int64_t>::max();
// A step lists at most this many message prefixes as its parallel tasks, and
// stops expanding prefixes once target task count and heaviest-share balance
// are both satisfied.
constexpr std::uint64_t kMaxTasks = std::uint64_t{1} << 20U;
constexpr std::uint64_t kTargetTasks = 1024U;
// Steps with fewer combinations than this run inline without waking the pool.
constexpr std::uint64_t kInlineMinCombinations = std::uint64_t{1} << 16U;
// Innermost loops between two clock reads.
constexpr unsigned kPollInterval = 64U;
// Words of elimination work between two clock reads.
constexpr std::size_t kEliminationPollWords = std::size_t{1} << 14U;
// Rows the frontier computation reduces between two clock reads.
constexpr std::size_t kFrontierPollRows = 4096U;
// The enumeration rate is that of the fastest step of at least this many
// combinations; a projection stops the search only beyond this factor of the
// time left.
constexpr std::uint64_t kRateMinCombinations = std::uint64_t{1} << 20U;
// Generous physical throughput ceiling (64-bit redundancy words/sec/thread)
// used only to guard a single upcoming step (w >= 2) whose own combination
// count cannot physically finish before the deadline even before `rate` is
// measured.
constexpr double kMaxHardwareWordsPerSecPerThread = 4.0e9;
// Above this RREF work threshold (rank^2 * words), optional infeasible-gated
// runs avoid repeated matroid-partitioning shuffles during packing setup.
constexpr std::uint64_t kFastPackingRrefWords = std::uint64_t{1} << 20U;
// Column priorities tried for the information-set packing.
constexpr std::uint64_t kPackingAttempts = 4U;

std::uint64_t saturating_add(std::uint64_t left, std::uint64_t right) {
  return checked_math::saturating_u64_add(left, right);
}

std::uint64_t saturating_mul(std::uint64_t left, std::uint64_t right) {
  return checked_math::saturating_u64_mul(left, right);
}

// C(n, r), saturated at 2^64 - 1.
std::uint64_t binomial(std::size_t n, std::size_t r) {
  if (r > n) {
    return 0U;
  }
  r = std::min(r, n - r);
  std::uint64_t out = 1U;
  for (std::size_t i = 1U; i <= r; ++i) {
    // out is C(n - r + i - 1, i - 1); the product divides exactly by i.
    const unsigned __int128 value = static_cast<unsigned __int128>(out) * (n - r + i) / i;
    if (value > kSaturated) {
      return kSaturated;
    }
    out = static_cast<std::uint64_t>(value);
  }
  return out;
}

void set_bit(Word *row, std::size_t col) { row[col >> 6U] |= Word{1} << (col & 63U); }

bool get_bit(const Word *row, std::size_t col) { return ((row[col >> 6U] >> (col & 63U)) & 1U) != 0U; }

enum class Halt : int { None = 0, Timeout = 1, Memory = 2 };

// Thrown when the deadline passes or the memory budget cannot hold the next
// allocation; the search then stops uncertified.
struct Halted {
  Halt why;
};

// The deadline and memory budget of one run. Every allocation beyond a few
// words is charged before it is made: `held` counts persistent and temporary
// capacities, `found` the codeword store, which grows separately.
class Budget {
 public:
  Budget(Clock::time_point deadline, std::uint64_t limit) : deadline_(deadline), limit_(limit) {}

  Clock::time_point deadline() const { return deadline_; }
  bool expired() const { return Clock::now() >= deadline_; }
  void poll() const {
    if (expired()) {
      throw Halted{Halt::Timeout};
    }
  }

  // Bytes left beside what is held and the codeword store.
  std::uint64_t free_bytes() const {
    const std::uint64_t used = saturating_add(held_, found_);
    return used >= limit_ ? 0U : limit_ - used;
  }
  void charge(std::uint64_t bytes) {
    if (bytes > free_bytes()) {
      throw Halted{Halt::Memory};
    }
    held_ += bytes;
    peak_ = std::max(peak_, held_ + found_);
  }
  // Record bytes already allocated within the budget, for the peak.
  void charge_held(std::uint64_t bytes) {
    held_ = saturating_add(held_, bytes);
    peak_ = std::max(peak_, saturating_add(held_, found_));
  }
  // Record a peak of `extra` bytes held beside the charges for a moment.
  void note_peak(std::uint64_t extra) { peak_ = std::max(peak_, saturating_add(saturating_add(held_, found_), extra)); }
  void release(std::uint64_t bytes) { held_ -= std::min(held_, bytes); }
  void hold_found(std::uint64_t bytes) {
    found_ = bytes;
    peak_ = std::max(peak_, saturating_add(held_, found_));
  }
  std::uint64_t held() const { return held_; }
  void restore(std::uint64_t held) { held_ = held; }
  std::uint64_t limit() const { return limit_; }
  std::uint64_t peak() const { return peak_; }

 private:
  Clock::time_point deadline_;
  std::uint64_t limit_;
  std::uint64_t held_ = 0U;
  std::uint64_t found_ = 0U;
  std::uint64_t peak_ = 0U;
};

// A charge held for the lifetime of the object.
class Charge {
 public:
  Charge(Budget &budget, std::uint64_t bytes) : budget_(budget), bytes_(bytes) { budget.charge(bytes); }
  ~Charge() { budget_.release(bytes_); }
  Charge(const Charge &) = delete;
  Charge &operator=(const Charge &) = delete;

 private:
  Budget &budget_;
  std::uint64_t bytes_;
};

std::uint64_t word_bytes(std::uint64_t count) { return saturating_mul(count, sizeof(Word)); }

// The fixed cost of one heap vector beyond its elements: its slot in an outer
// vector (three slots while that grows) and the allocator's minimum block.
constexpr std::uint64_t kVectorOverhead = 3U * sizeof(std::vector<int>) + 64U;

// Charges that accumulate while their containers live and are released together.
class Hold {
 public:
  explicit Hold(Budget &budget) : budget_(budget) {}
  ~Hold() { budget_.release(total_); }
  Hold(const Hold &) = delete;
  Hold &operator=(const Hold &) = delete;
  void add(std::uint64_t bytes) {
    budget_.charge(bytes);
    total_ = saturating_add(total_, bytes);
  }

 private:
  Budget &budget_;
  std::uint64_t total_ = 0U;
};

std::uint64_t index_bytes(std::uint64_t count) { return saturating_mul(count, sizeof(std::size_t)); }

std::uint64_t int_bytes(std::uint64_t count) { return saturating_mul(count, sizeof(int)); }

// The smallest index (64 slots, rebuilt) a codeword set holds.
constexpr std::uint64_t kIndexFloorBytes = 2U * 64U * sizeof(std::size_t);

// Deduplicated codeword rows with their weights, indexed by an
// open-addressing hash table of row positions.
class CodewordSet {
 public:
  explicit CodewordSet(std::size_t words) : words_(words) {}

  std::size_t size() const { return weights_.size(); }
  const Word *row(std::size_t index) const { return slab_.data() + index * words_; }
  int weight(std::size_t index) const { return weights_[index]; }
  std::uint64_t bytes() const {
    return saturating_add(saturating_add(word_bytes(slab_.capacity()), int_bytes(weights_.capacity())),
                          index_bytes(slots_.capacity()));
  }
  // An upper bound on the bytes allocated at any moment while the set grows
  // to `rows` rows: vector growth at most doubles a capacity and briefly holds
  // the old buffer beside the new one (three times the rows), and the index
  // keeps a power of two of at least twice the rows (six times while rebuilt).
  std::uint64_t bytes_for(std::uint64_t rows) const {
    return saturating_add(saturating_mul(rows, 3U * (words_ * sizeof(Word) + sizeof(int)) + 6U * sizeof(std::size_t)),
                          kIndexFloorBytes);
  }

  bool insert(const Word *row, int weight) {
    if (2U * (size() + 1U) > slots_.size()) {
      reindex(std::max<std::size_t>(64U, 2U * slots_.size()));
    }
    const std::size_t mask = slots_.size() - 1U;
    std::size_t slot = hash(row) & mask;
    while (slots_[slot] != 0U) {
      if (std::memcmp(this->row(slots_[slot] - 1U), row, words_ * sizeof(Word)) == 0) {
        return false;
      }
      slot = (slot + 1U) & mask;
    }
    slab_.insert(slab_.end(), row, row + words_);
    weights_.push_back(weight);
    slots_[slot] = size();
    return true;
  }

  // Keep the rows of weight at most `max_weight`, in their current order.
  void retain_at_most(int max_weight) {
    std::size_t kept = 0U;
    for (std::size_t index = 0U; index < size(); ++index) {
      if (weights_[index] > max_weight) {
        continue;
      }
      if (kept != index) {
        std::memmove(slab_.data() + kept * words_, row(index), words_ * sizeof(Word));
        weights_[kept] = weights_[index];
      }
      ++kept;
    }
    if (kept == size()) {
      return;
    }
    slab_.resize(kept * words_);
    weights_.resize(kept);
    std::size_t capacity = 64U;
    while (capacity < 2U * kept + 2U) {
      capacity *= 2U;
    }
    reindex(capacity);
  }

 private:
  std::uint64_t hash(const Word *row) const { return splitmix64_words(row, words_); }

  void reindex(std::size_t capacity) {
    slots_.assign(capacity, 0U);
    const std::size_t mask = capacity - 1U;
    for (std::size_t index = 0U; index < size(); ++index) {
      std::size_t slot = hash(row(index)) & mask;
      while (slots_[slot] != 0U) {
        slot = (slot + 1U) & mask;
      }
      slots_[slot] = index + 1U;
    }
  }

  std::size_t words_;
  std::vector<Word> slab_;
  std::vector<int> weights_;
  std::vector<std::size_t> slots_;
};

constexpr int kNoTarget = std::numeric_limits<int>::max();

// The heaviest weight among the lightest classes of `rows` that span a space
// of dimension `rank` (the rank frontier), extended to `class_count` classes.
// When the rows hold fewer classes than requested, every weight up to `cols`
// is needed; when they do not span, there is no target.
int target_weight(const CodewordSet &rows, std::size_t rank, std::size_t cols, std::size_t words,
                  int class_count, Budget &budget) {
  if (rank == 0U) {
    return 0;
  }
  const Charge scratch(budget, saturating_add(saturating_add(index_bytes(rows.size()), word_bytes(rank * words)),
                                              saturating_add(index_bytes(cols), word_bytes(words))));
  std::vector<std::size_t> order(rows.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  // An in-place sort with the index as tie-break: the stable order without a merge buffer outside the charge.
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return rows.weight(a) != rows.weight(b) ? rows.weight(a) < rows.weight(b) : a < b;
  });
  // Echelon basis keyed by each row's lowest set column.
  std::vector<Word> basis;
  basis.reserve(rank * words);
  std::vector<std::size_t> pivot_row(cols, kSaturated);
  std::vector<Word> scratch_row(words);
  std::size_t found_rank = 0U;
  int frontier = kNoTarget;
  int classes = 0;
  int previous = -1;
  for (std::size_t position = 0U; position < order.size(); ++position) {
    if (position % kFrontierPollRows == kFrontierPollRows - 1U) {
      budget.poll();
    }
    const std::size_t index = order[position];
    const int weight = rows.weight(index);
    if (weight != previous) {
      if (frontier != kNoTarget && classes >= class_count) {
        return previous;
      }
      ++classes;
      previous = weight;
    }
    if (found_rank == rank) {
      continue;
    }
    std::memcpy(scratch_row.data(), rows.row(index), words * sizeof(Word));
    for (;;) {
      std::size_t word = 0U;
      while (word < words && scratch_row[word] == 0U) {
        ++word;
      }
      if (word == words) {
        break;
      }
      const std::size_t column = word * 64U + static_cast<std::size_t>(__builtin_ctzll(scratch_row[word]));
      if (pivot_row[column] == kSaturated) {
        pivot_row[column] = found_rank;
        basis.insert(basis.end(), scratch_row.begin(), scratch_row.end());
        ++found_rank;
        break;
      }
      packed_words::xor_words(scratch_row.data(), basis.data() + pivot_row[column] * words, words);
    }
    if (found_rank == rank) {
      frontier = weight;
    }
  }
  if (frontier == kNoTarget) {
    return kNoTarget;
  }
  return classes >= class_count ? previous : static_cast<int>(cols);
}

// The target raised to the caller's floor (clamped to cols); no target stays none.
int raised_target(int target, const BzOptions &options, std::size_t cols) {
  const int floor = std::min(options.min_target_weight, static_cast<int>(cols));
  return target == kNoTarget ? target : std::max(target, floor);
}

// One information set with its systematic generator: row i is the unit vector
// on columns[i], and red_rows holds every row restricted to `redundancy`.
// `bytes` is what the set holds against the budget.
struct InformationSet {
  std::vector<int> columns;
  std::vector<int> redundancy;
  std::size_t fresh = 0U;
  std::size_t red_words = 0U;
  std::vector<Word> red_rows;
  std::uint64_t bytes = 0U;
};

// The scheduling state of one information set: its fresh columns and the
// message weight enumerated so far.
struct Counter {
  std::size_t fresh = 0U;
  std::size_t message_weight = 0U;
  // Fresh columns of this set's images under code automorphisms: an image
  // g(I) holds exactly the g-images of the codewords enumerated on I, so it
  // takes this set's message weight without an enumeration of its own.
  std::vector<std::size_t> image_fresh;
};

std::uint64_t counter_bytes(std::size_t count, std::size_t images = 0U) {
  return saturating_add(saturating_add(saturating_mul(count, sizeof(Counter) + kVectorOverhead),
                                       saturating_mul(2U * images, sizeof(std::size_t))),
                        kVectorOverhead);
}

std::vector<Counter> counters_of(const std::vector<InformationSet> &sets) {
  std::vector<Counter> out(sets.size());
  for (std::size_t index = 0U; index < sets.size(); ++index) {
    out[index].fresh = sets[index].fresh;
  }
  return out;
}

void release_sets(Budget &budget, const std::vector<InformationSet> &sets) {
  for (const InformationSet &set : sets) {
    budget.release(set.bytes);
  }
}

// The pivot columns of an elimination of `basis` visiting columns in `order`;
// `work` (charged by the caller) receives the reduced rows.
std::vector<int> pivot_columns(const std::vector<Word> &basis, std::size_t rank, std::size_t cols,
                               std::size_t words, const std::vector<int> &order, std::vector<Word> &work,
                               const Budget &budget) {
  work = basis;
  std::vector<int> pivots;
  pivots.reserve(rank);
  bool stopped = false;
  gf2_rref::PolledStop stop(
      [&]() {
        stopped = stopped || budget.expired();
        return stopped;
      },
      kEliminationPollWords);
  gf2_rref::eliminate(gf2_rref::SlabRows{work.data(), words}, rank, words, cols,
                      gf2_rref::PermutedOrder<std::vector<int>>{order}, 0U,
                      [&](long long column) { pivots.push_back(static_cast<int>(column)); }, stop);
  if (stopped) {
    throw Halted{Halt::Timeout};
  }
  if (pivots.size() != rank) {
    throw std::logic_error("information-set elimination lost rank");
  }
  return pivots;
}

// The bytes of one elimination's scratch: reduced rows and pivots.
std::uint64_t elimination_bytes(std::size_t rank, std::size_t words) {
  return saturating_add(word_bytes(rank * words), int_bytes(rank));
}

// The systematic generator on the first `rank` independent columns of
// `order`, charged to the budget as it is held.
InformationSet systematic_set(const std::vector<Word> &basis, std::size_t rank, std::size_t cols,
                              std::size_t words, const std::vector<int> &order, Budget &budget) {
  const std::size_t redundancy = cols - rank;
  const std::size_t red_words = native_common::packed_word_count(redundancy);
  InformationSet set;
  set.bytes = saturating_add(saturating_add(saturating_add(int_bytes(rank), int_bytes(redundancy)),
                                            word_bytes(rank * red_words)),
                             3U * kVectorOverhead);
  const Charge scratch(budget, saturating_add(elimination_bytes(rank, words), cols));
  budget.charge(set.bytes);
  try {
    std::vector<Word> work;
    set.columns = pivot_columns(basis, rank, cols, words, order, work, budget);
    std::vector<char> member(cols, 0);
    for (const int column : set.columns) {
      member[static_cast<std::size_t>(column)] = 1;
    }
    set.redundancy.reserve(redundancy);
    for (std::size_t col = 0U; col < cols; ++col) {
      if (member[col] == 0) {
        set.redundancy.push_back(static_cast<int>(col));
      }
    }
    set.red_words = red_words;
    set.red_rows.assign(rank * red_words, 0U);
    for (std::size_t row = 0U; row < rank; ++row) {
      const Word *source = work.data() + row * words;
      Word *target = set.red_rows.data() + row * red_words;
      for (std::size_t bit = 0U; bit < redundancy; ++bit) {
        if (get_bit(source, static_cast<std::size_t>(set.redundancy[bit]))) {
          set_bit(target, bit);
        }
      }
    }
  } catch (...) {
    budget.release(set.bytes);
    throw;
  }
  return set;
}

// Which columns an independent column set spans, and through which members:
// an elimination visiting the members first puts them on the first pivot
// rows, so a column lies in their span exactly when it is zero on every later
// row, and its fundamental circuit is the members whose rows it meets.
class SetSpan {
 public:
  SetSpan(const std::vector<Word> &basis, std::size_t rank, std::size_t cols, std::size_t words,
          const std::vector<int> &members, const Budget &budget)
      : words_(words), members_(members.size()) {
    std::vector<int> order;
    order.reserve(cols);
    order.assign(members.begin(), members.end());
    std::vector<char> member(cols, 0);
    for (const int column : members) {
      member[static_cast<std::size_t>(column)] = 1;
    }
    for (std::size_t col = 0U; col < cols; ++col) {
      if (member[col] == 0) {
        order.push_back(static_cast<int>(col));
      }
    }
    pivots_ = pivot_columns(basis, rank, cols, words, order, reduced_, budget);
  }

  bool spans(std::size_t column) const {
    for (std::size_t row = members_; row < pivots_.size(); ++row) {
      if (get_bit(reduced_.data() + row * words_, column)) {
        return false;
      }
    }
    return true;
  }

  template <class Fn>
  void for_each_circuit_member(std::size_t column, Fn &&fn) const {
    for (std::size_t row = 0U; row < members_; ++row) {
      if (get_bit(reduced_.data() + row * words_, column)) {
        fn(pivots_[row]);
      }
    }
  }

 private:
  std::size_t words_;
  std::size_t members_;
  std::vector<Word> reduced_;
  std::vector<int> pivots_;
};

// Knuth's matroid partitioning: adds to the pairwise disjoint independent
// column sets `parts` each column of `candidates` that a shortest augmenting
// exchange path admits, which maximizes their total size.
void augment_partition(const std::vector<Word> &basis, std::size_t rank, std::size_t cols, std::size_t words,
                       std::vector<std::vector<int>> &parts, const std::vector<int> &candidates, Budget &budget) {
  if (candidates.empty()) {
    return;
  }
  const std::size_t count = parts.size();
  // The spans with their vectors, one being rebuilt, the column order and
  // marks one span builds at a time, and the search's owner, parent, queue
  // and change marks.
  const std::uint64_t span_bytes =
      saturating_add(saturating_add(elimination_bytes(rank, words), sizeof(SetSpan)), 2U * kVectorOverhead);
  const Charge scratch(
      budget, saturating_add(saturating_add(saturating_mul(count + 1U, span_bytes), saturating_add(int_bytes(cols), cols)),
                             saturating_add(int_bytes(3U * cols), count + 4U * kVectorOverhead)));
  std::vector<int> owner(cols, -1);
  std::vector<SetSpan> spans;
  spans.reserve(count);
  for (std::size_t part = 0U; part < count; ++part) {
    for (const int column : parts[part]) {
      owner[static_cast<std::size_t>(column)] = static_cast<int>(part);
    }
    spans.emplace_back(basis, rank, cols, words, parts[part], budget);
  }
  constexpr int kUnseen = -2;
  constexpr int kRoot = -1;
  std::vector<int> parent(cols);
  std::vector<int> queue;
  queue.reserve(cols);
  std::vector<char> changed(count);
  for (const int start : candidates) {
    if (owner[static_cast<std::size_t>(start)] >= 0) {
      continue;
    }
    if (std::all_of(parts.begin(), parts.end(), [&](const std::vector<int> &part) { return part.size() == rank; })) {
      return;
    }
    budget.poll();
    std::fill(parent.begin(), parent.end(), kUnseen);
    parent[static_cast<std::size_t>(start)] = kRoot;
    queue.assign(1U, start);
    int end_column = -1;
    int end_part = -1;
    for (std::size_t head = 0U; head < queue.size() && end_column < 0; ++head) {
      const int column = queue[head];
      for (std::size_t part = 0U; part < count; ++part) {
        if (owner[static_cast<std::size_t>(column)] == static_cast<int>(part)) {
          continue;
        }
        if (!spans[part].spans(static_cast<std::size_t>(column))) {
          end_column = column;
          end_part = static_cast<int>(part);
          break;
        }
        spans[part].for_each_circuit_member(static_cast<std::size_t>(column), [&](int member) {
          if (parent[static_cast<std::size_t>(member)] == kUnseen) {
            parent[static_cast<std::size_t>(member)] = column;
            queue.push_back(member);
          }
        });
      }
    }
    if (end_column < 0) {
      continue;
    }
    // Along the path each column enters the set its successor leaves.
    std::fill(changed.begin(), changed.end(), 0);
    int column = end_column;
    int part = end_part;
    while (true) {
      const int left = owner[static_cast<std::size_t>(column)];
      if (left >= 0) {
        std::vector<int> &members = parts[static_cast<std::size_t>(left)];
        members.erase(std::find(members.begin(), members.end(), column));
      }
      parts[static_cast<std::size_t>(part)].push_back(column);
      owner[static_cast<std::size_t>(column)] = part;
      changed[static_cast<std::size_t>(part)] = 1;
      if (parent[static_cast<std::size_t>(column)] == kRoot) {
        break;
      }
      part = left;
      column = parent[static_cast<std::size_t>(column)];
    }
    for (std::size_t index = 0U; index < count; ++index) {
      if (changed[index] != 0) {
        spans[index] = SetSpan(basis, rank, cols, words, parts[index], budget);
      }
    }
  }
}

// Disjoint independent column sets for the information sets, in `priority`
// order: greedy eliminations (unused columns first) give a start; matroid
// partitioning then raises the number of disjoint information sets to the
// most the columns hold and grows one further set as far as it goes; greedy
// sets cover the columns left.
std::vector<std::vector<int>> disjoint_parts(const std::vector<Word> &basis, std::size_t rank, std::size_t cols,
                                             std::size_t words, const std::vector<int> &priority, Budget &budget) {
  if (rank == 0U) {
    return {};
  }
  // The elimination scratch, the column order and marks, and the greedy,
  // trial and kept parts with the columns outside them: each holds at most
  // every column, at twice its size while a vector grows.
  const Charge scratch(budget, saturating_add(elimination_bytes(rank, words),
                                              saturating_add(int_bytes(9U * cols), 3U * cols)));
  std::vector<char> used(cols, 0);
  std::vector<int> order;
  order.reserve(cols);
  std::vector<Word> work;
  Hold parts_held(budget);
  // One part, reserved to `rank` columns so it never grows.
  const std::uint64_t part_bytes = saturating_add(int_bytes(rank), kVectorOverhead);
  const auto greedy_fill = [&](std::vector<std::vector<int>> &parts) {
    while (true) {
      budget.poll();
      order.clear();
      for (const int pass : {0, 1}) {
        for (const int col : priority) {
          if ((used[static_cast<std::size_t>(col)] == 0) == (pass == 0)) {
            order.push_back(col);
          }
        }
      }
      const std::vector<int> pivots = pivot_columns(basis, rank, cols, words, order, work, budget);
      parts_held.add(part_bytes);
      std::vector<int> fresh;
      fresh.reserve(rank);
      for (const int column : pivots) {
        if (used[static_cast<std::size_t>(column)] == 0) {
          fresh.push_back(column);
          used[static_cast<std::size_t>(column)] = 1;
        }
      }
      if (fresh.empty()) {
        return;
      }
      parts.push_back(std::move(fresh));
    }
  };
  const auto outside = [&](const std::vector<std::vector<int>> &sets) {
    std::vector<char> member(cols, 0);
    for (const std::vector<int> &set : sets) {
      for (const int column : set) {
        member[static_cast<std::size_t>(column)] = 1;
      }
    }
    std::vector<int> out;
    for (const int col : priority) {
      if (member[static_cast<std::size_t>(col)] == 0) {
        out.push_back(col);
      }
    }
    return out;
  };
  const auto all_full = [&](const std::vector<std::vector<int>> &sets) {
    return std::all_of(sets.begin(), sets.end(), [&](const std::vector<int> &set) { return set.size() == rank; });
  };
  std::vector<std::vector<int>> greedy;
  greedy_fill(greedy);
  std::size_t full = 0U;
  while (full < greedy.size() && greedy[full].size() == rank) {
    ++full;
  }
  std::size_t nonzero = 0U;
  for (std::size_t col = 0U; col < cols; ++col) {
    bool any = false;
    for (std::size_t row = 0U; row < rank && !any; ++row) {
      any = get_bit(basis.data() + row * words, col);
    }
    nonzero += any ? 1U : 0U;
  }
  parts_held.add(saturating_mul(full + 1U, part_bytes));
  std::vector<std::vector<int>> parts(greedy.begin(), greedy.begin() + static_cast<std::ptrdiff_t>(full));
  for (std::size_t target = nonzero / rank; target > full; --target) {
    // A trial's parts may each grow to `rank` columns, twice that while growing.
    Hold trial_held(budget);
    trial_held.add(saturating_mul(target, saturating_add(int_bytes(2U * rank), kVectorOverhead)));
    std::vector<std::vector<int>> trial(target);
    for (std::size_t index = 0U; index < target && index < greedy.size(); ++index) {
      trial[index] = greedy[index];
    }
    augment_partition(basis, rank, cols, words, trial, outside(trial), budget);
    if (all_full(trial)) {
      parts = std::move(trial);
      break;
    }
  }
  const bool improved = parts.size() > full;
  // The kept parts may grow while the last one is augmented.
  parts_held.add(saturating_mul(parts.size() + 1U, saturating_add(int_bytes(2U * rank), kVectorOverhead)));
  parts.emplace_back(!improved && full < greedy.size() ? greedy[full] : std::vector<int>{});
  augment_partition(basis, rank, cols, words, parts, outside(parts), budget);
  if (parts.back().empty()) {
    parts.pop_back();
  }
  std::fill(used.begin(), used.end(), 0);
  for (const std::vector<int> &part : parts) {
    for (const int column : part) {
      used[static_cast<std::size_t>(column)] = 1;
    }
  }
  greedy_fill(parts);
  return parts;
}

// Information sets extending each disjoint part to a basis, with columns an
// earlier set already holds where possible, then unassigned columns, so each
// set's fresh columns include its whole part. Each set holds its charge.
std::vector<InformationSet> pack_information_sets(const std::vector<Word> &basis, std::size_t rank,
                                                  std::size_t cols, std::size_t words,
                                                  const std::vector<int> &priority, Budget &budget) {
  std::vector<InformationSet> sets;
  if (rank == 0U) {
    return sets;
  }
  const std::vector<std::vector<int>> parts = disjoint_parts(basis, rank, cols, words, priority, budget);
  const Charge scratch(budget, saturating_add(saturating_add(int_bytes(2U * cols), cols),
                                              saturating_mul(2U * parts.size(), sizeof(InformationSet))));
  sets.reserve(parts.size());
  std::vector<int> part_of(cols, -1);
  for (std::size_t index = 0U; index < parts.size(); ++index) {
    for (const int column : parts[index]) {
      part_of[static_cast<std::size_t>(column)] = static_cast<int>(index);
    }
  }
  std::vector<char> used(cols, 0);
  std::vector<int> order;
  order.reserve(cols);
  try {
    for (std::size_t index = 0U; index < parts.size(); ++index) {
      budget.poll();
      order.assign(parts[index].begin(), parts[index].end());
      for (const int pass : {0, 1, 2}) {
        for (const int col : priority) {
          const std::size_t column = static_cast<std::size_t>(col);
          const int owner = part_of[column];
          const bool earlier = used[column] != 0;
          const bool unassigned = !earlier && owner < 0;
          const bool later = !earlier && owner > static_cast<int>(index);
          if ((pass == 0 && earlier) || (pass == 1 && unassigned) || (pass == 2 && later)) {
            order.push_back(col);
          }
        }
      }
      InformationSet set = systematic_set(basis, rank, cols, words, order, budget);
      for (const int column : set.columns) {
        if (used[static_cast<std::size_t>(column)] == 0) {
          used[static_cast<std::size_t>(column)] = 1;
          ++set.fresh;
        }
      }
      sets.push_back(std::move(set));
    }
  } catch (...) {
    release_sets(budget, sets);
    throw;
  }
  return sets;
}

// The weight every codeword not yet enumerated reaches; unbounded once one
// set has enumerated every message. Each image of a set adds its own term
// with the set's message weight.
std::int64_t lower_bound(const std::vector<Counter> &counters, std::size_t rank) {
  if (rank == 0U) {
    return kUnbounded;
  }
  std::int64_t bound = 0;
  for (const Counter &counter : counters) {
    if (counter.message_weight >= rank) {
      return kUnbounded;
    }
    const std::int64_t reach = static_cast<std::int64_t>(counter.message_weight) + 1;
    bound += std::max<std::int64_t>(0, reach - static_cast<std::int64_t>(rank - counter.fresh));
    for (const std::size_t fresh : counter.image_fresh) {
      bound += std::max<std::int64_t>(0, reach - static_cast<std::int64_t>(rank - fresh));
    }
  }
  return bound;
}

// The message weight at which one set's next bound increment happens, and
// the number of terms (the set and its images) that grow there.
std::pair<std::size_t, std::uint64_t> next_gain(const Counter &counter, std::size_t rank) {
  std::size_t reach = std::max(counter.message_weight + 1U, rank - counter.fresh);
  for (const std::size_t fresh : counter.image_fresh) {
    reach = std::min(reach, std::max(counter.message_weight + 1U, rank - fresh));
  }
  std::uint64_t gain = rank - counter.fresh <= reach ? 1U : 0U;
  for (const std::size_t fresh : counter.image_fresh) {
    gain += rank - fresh <= reach ? 1U : 0U;
  }
  return {reach, gain};
}

// Combinations still to enumerate on one set before its next bound increment.
std::uint64_t cost_to_next_gain(const Counter &counter, std::size_t rank) {
  const std::size_t reach = next_gain(counter, rank).first;
  std::uint64_t cost = 0U;
  for (std::size_t weight = counter.message_weight + 1U; weight <= std::min(reach, rank); ++weight) {
    cost = saturating_add(cost, binomial(rank, weight));
  }
  return cost;
}

// The set whose next bound increment is cheapest per term gained (lowest
// index on ties); without images every increment gains one term.
int next_set(const std::vector<Counter> &counters, std::size_t rank) {
  int best = -1;
  std::uint64_t best_cost = kSaturated;
  std::uint64_t best_gain = 1U;
  for (std::size_t index = 0U; index < counters.size(); ++index) {
    if (counters[index].message_weight >= rank) {
      continue;
    }
    const std::uint64_t cost = cost_to_next_gain(counters[index], rank);
    const std::uint64_t gain = std::max<std::uint64_t>(1U, next_gain(counters[index], rank).second);
    if (best < 0 || static_cast<unsigned __int128>(cost) * best_gain <
                        static_cast<unsigned __int128>(best_cost) * gain) {
      best = static_cast<int>(index);
      best_cost = cost;
      best_gain = gain;
    }
  }
  return best;
}

// Combinations the greedy schedule still needs before the bound passes
// `target`, saturated.
std::uint64_t projected_combinations(const std::vector<Counter> &schedule, std::size_t rank, int target,
                                     Budget &budget) {
  if (target == kNoTarget) {
    return kSaturated;
  }
  std::size_t images = 0U;
  for (const Counter &counter : schedule) {
    images += counter.image_fresh.size();
  }
  const Charge copy(budget, counter_bytes(schedule.size(), images));
  std::vector<Counter> counters(schedule);
  std::uint64_t total = 0U;
  while (lower_bound(counters, rank) - 1 < target) {
    const int index = next_set(counters, rank);
    if (index < 0) {
      return kSaturated;
    }
    Counter &counter = counters[static_cast<std::size_t>(index)];
    total = saturating_add(total, binomial(rank, counter.message_weight + 1U));
    ++counter.message_weight;
    if (total == kSaturated) {
      return total;
    }
  }
  return total;
}

// RAII guard releasing information-set budget charges on exception or early exit.
struct SetsGuard {
  Budget &budget;
  std::vector<InformationSet> *sets;
  ~SetsGuard() {
    if (sets != nullptr) {
      release_sets(budget, *sets);
    }
  }
  void release() { sets = nullptr; }
};

// The packing, among the natural column order and seeded shuffles of it,
// whose schedule reaches `target` in the fewest combinations (more fresh
// columns first on ties).
std::vector<InformationSet> best_packing(const std::vector<Word> &basis, std::size_t rank, std::size_t cols,
                                         std::size_t words, int target, Budget &budget,
                                         bool stop_when_infeasible = false,
                                         Clock::time_point started = Clock::time_point{}, double timeout_sec = 0.0) {
  const Charge scratch(budget, int_bytes(cols));
  std::vector<int> priority(cols);
  std::iota(priority.begin(), priority.end(), 0);
  std::vector<InformationSet> best;
  SetsGuard best_guard{budget, &best};
  std::uint64_t best_cost = kSaturated;
  const std::size_t red_words = std::max<std::size_t>(1U, native_common::packed_word_count(cols - rank));
  const std::uint64_t rref_words = saturating_mul(saturating_mul(rank, rank), words);
  std::size_t nonzero = 0U;
  for (std::size_t col = 0U; col < cols; ++col) {
    bool any = false;
    for (std::size_t row = 0U; row < rank && !any; ++row) {
      any = get_bit(basis.data() + row * words, col);
    }
    nonzero += any ? 1U : 0U;
  }
  const std::size_t ideal_full = rank > 0U ? nonzero / rank : 0U;
  const std::size_t ideal_rem = rank > 0U ? nonzero % rank : 0U;
  const std::size_t ideal_sets = ideal_full + (ideal_rem > 0U ? 1U : 0U);
  const auto is_majorizing_optimal = [&](const std::vector<InformationSet> &sets) {
    if (rank == 0U) {
      return true;
    }
    if (sets.size() != ideal_sets) {
      return false;
    }
    std::size_t full_count = 0U;
    std::size_t total_fresh = 0U;
    for (const InformationSet &set : sets) {
      if (set.fresh == rank) {
        ++full_count;
      }
      total_fresh += set.fresh;
    }
    return full_count == ideal_full && total_fresh == nonzero;
  };
  for (std::uint64_t attempt = 0U; attempt < kPackingAttempts; ++attempt) {
    budget.poll();
    if (attempt > 0U) {
      std::uint64_t state = attempt;
      for (std::size_t index = cols; index > 1U; --index) {
        state = splitmix64(state);
        std::swap(priority[index - 1U], priority[static_cast<std::size_t>(state % index)]);
      }
    }
    std::vector<InformationSet> candidate = pack_information_sets(basis, rank, cols, words, priority, budget);
    SetsGuard candidate_guard{budget, &candidate};
    std::uint64_t cost = kSaturated;
    {
      const Charge schedule(budget, counter_bytes(candidate.size()));
      cost = projected_combinations(counters_of(candidate), rank, target, budget);
    }
    const auto fresh_greater = [&]() {
      return std::lexicographical_compare(
          best.begin(), best.end(), candidate.begin(), candidate.end(),
          [](const InformationSet &a, const InformationSet &b) { return a.fresh < b.fresh; });
    };
    if (attempt == 0U || cost < best_cost || (cost == best_cost && fresh_greater())) {
      release_sets(budget, best);
      best = std::move(candidate);
      candidate_guard.release();
      best_cost = cost;
    }
    if (best_cost == 0U || is_majorizing_optimal(best) ||
        saturating_mul(best_cost, red_words) <= saturating_mul(2U, rref_words)) {
      break;
    }
    if (stop_when_infeasible &&
        (rref_words > kFastPackingRrefWords ||
         (timeout_sec > 0.0 && std::chrono::duration<double>(Clock::now() - started).count() > 0.1 * timeout_sec))) {
      break;
    }
  }
  best_guard.release();
  return best;
}

// An image g(I) of an enumerated information set I under a code
// automorphism g. Applying g to the codewords enumerated on I yields every
// codeword whose restriction to g(I) has weight at most I's message weight
// (g maps I's systematic messages onto g(I)'s and preserves weight), so the
// image adds its term to the bound without an enumeration of its own.
struct ImageSet {
  std::size_t base = 0U;
  std::size_t after = 0U;
  std::size_t element = 0U;
  std::vector<int> columns;
  std::size_t fresh = 0U;
};

// The enumerated sets, their images (in sequence order) and the group
// elements the images use.
struct OrbitPacking {
  std::vector<InformationSet> sets;
  std::vector<ImageSet> images;
  std::vector<std::vector<int>> elements;
};

// Group elements tried as image maps: the generators, then a seeded walk of
// products of them.
constexpr std::size_t kPoolSize = 96U;
// Images kept per packing, and column priorities tried.
constexpr std::size_t kMaxImages = 64U;
constexpr std::size_t kOrbitPriorities = 4U;

std::vector<std::vector<int>> element_pool(const std::vector<std::vector<int>> &generators, std::size_t cols,
                                           Hold &held) {
  std::vector<std::vector<int>> pool;
  const std::uint64_t element_bytes = saturating_add(int_bytes(cols), kVectorOverhead);
  for (const std::vector<int> &generator : generators) {
    if (pool.size() == kPoolSize) {
      break;
    }
    held.add(element_bytes);
    pool.push_back(generator);
  }
  std::vector<int> walk(cols);
  std::iota(walk.begin(), walk.end(), 0);
  std::vector<int> next(cols);
  std::uint64_t state = 0x6f7262697442ULL;
  while (!generators.empty() && pool.size() < kPoolSize) {
    state = splitmix64(state);
    const std::vector<int> &generator = generators[static_cast<std::size_t>(state % generators.size())];
    for (std::size_t col = 0U; col < cols; ++col) {
      next[col] = generator[static_cast<std::size_t>(walk[col])];
    }
    walk.swap(next);
    held.add(element_bytes);
    pool.push_back(walk);
  }
  return pool;
}

// Columns ordered by their position along the cycles of `element`, so a set
// taken from the front avoids its own images under the element's powers.
std::vector<int> cycle_priority(const std::vector<int> &element, std::size_t cols) {
  std::vector<std::size_t> position(cols, 0U);
  std::vector<char> seen(cols, 0);
  for (std::size_t start = 0U; start < cols; ++start) {
    std::size_t at = start;
    std::size_t step = 0U;
    while (seen[at] == 0) {
      seen[at] = 1;
      position[at] = step++;
      at = static_cast<std::size_t>(element[at]);
    }
  }
  std::vector<int> order(cols);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return position[static_cast<std::size_t>(a)] < position[static_cast<std::size_t>(b)];
  });
  return order;
}

std::vector<Counter> counters_of(const OrbitPacking &packing) {
  std::vector<Counter> out = counters_of(packing.sets);
  for (const ImageSet &image : packing.images) {
    out[image.base].image_fresh.push_back(image.fresh);
  }
  return out;
}

void release_packing(Budget &budget, OrbitPacking &packing, std::uint64_t image_bytes) {
  release_sets(budget, packing.sets);
  budget.release(image_bytes);
  packing = OrbitPacking{};
}

// RAII guard releasing orbit-packing budget charges on exception or early exit.
struct PackingGuard {
  Budget &budget;
  OrbitPacking *packing;
  std::uint64_t *bytes;
  ~PackingGuard() {
    if (packing != nullptr) {
      release_packing(budget, *packing, bytes != nullptr ? *bytes : 0U);
      if (bytes != nullptr) {
        *bytes = 0U;
      }
    }
  }
  void release() {
    packing = nullptr;
    bytes = nullptr;
  }
};

std::uint64_t image_set_bytes(std::size_t rank) {
  return saturating_add(int_bytes(rank), saturating_add(sizeof(ImageSet), kVectorOverhead));
}

// Information sets and images in one sequence: each step takes the greedy
// set on the uncovered columns (in `priority` order), unless an image of an
// earlier set under a pool element has at least as many uncovered columns,
// which then takes its place at no enumeration cost. Fresh columns count in
// that sequence; `after` records how many sets precede each image.
OrbitPacking orbit_packing(const std::vector<Word> &basis, std::size_t rank, std::size_t cols, std::size_t words,
                           const std::vector<int> &priority, const std::vector<std::vector<int>> &pool,
                           Budget &budget, std::uint64_t &image_bytes) {
  OrbitPacking out;
  std::vector<char> covered(cols, 0);
  std::vector<int> order;
  order.reserve(cols);
  const Charge scratch(budget, saturating_add(saturating_add(int_bytes(cols), cols), kVectorOverhead));
  try {
    while (out.images.size() < kMaxImages) {
      budget.poll();
      order.clear();
      for (const int pass : {0, 1}) {
        for (const int col : priority) {
          if ((covered[static_cast<std::size_t>(col)] == 0) == (pass == 0)) {
            order.push_back(col);
          }
        }
      }
      InformationSet set = systematic_set(basis, rank, cols, words, order, budget);
      for (const int column : set.columns) {
        set.fresh += covered[static_cast<std::size_t>(column)] == 0 ? 1U : 0U;
      }
      std::size_t best_fresh = 0U;
      std::size_t best_base = 0U;
      std::size_t best_element = 0U;
      for (std::size_t base = 0U; base < out.sets.size(); ++base) {
        for (std::size_t element = 0U; element < pool.size(); ++element) {
          std::size_t fresh = 0U;
          for (const int column : out.sets[base].columns) {
            fresh += covered[static_cast<std::size_t>(pool[element][static_cast<std::size_t>(column)])] == 0 ? 1U : 0U;
          }
          if (fresh > best_fresh) {
            best_fresh = fresh;
            best_base = base;
            best_element = element;
          }
        }
      }
      if (best_fresh == 0U && set.fresh == 0U) {
        budget.release(set.bytes);
        break;
      }
      if (best_fresh >= set.fresh) {
        budget.release(set.bytes);
        budget.charge(image_set_bytes(rank));
        image_bytes = saturating_add(image_bytes, image_set_bytes(rank));
        ImageSet image;
        image.base = best_base;
        image.after = out.sets.size();
        image.element = best_element;
        image.fresh = best_fresh;
        image.columns.reserve(rank);
        for (const int column : out.sets[best_base].columns) {
          const int target = pool[best_element][static_cast<std::size_t>(column)];
          image.columns.push_back(target);
          covered[static_cast<std::size_t>(target)] = 1;
        }
        out.images.push_back(std::move(image));
        continue;
      }
      for (const int column : set.columns) {
        covered[static_cast<std::size_t>(column)] = 1;
      }
      out.sets.push_back(std::move(set));
    }
  } catch (...) {
    release_packing(budget, out, image_bytes);
    image_bytes = 0U;
    throw;
  }
  return out;
}

// The cheapest orbit packing, when it reaches `target` in fewer combinations
// than `plain_cost` and half of it in at most `plain_low`; otherwise an empty
// packing. Only the elements the
// images use are kept.
OrbitPacking best_orbit_packing(const std::vector<Word> &basis, std::size_t rank, std::size_t cols,
                                std::size_t words, int target, const std::vector<std::vector<int>> &generators,
                                std::uint64_t plain_cost, std::uint64_t plain_low, Budget &budget,
                                std::uint64_t &image_bytes) {
  OrbitPacking best;
  std::uint64_t best_bytes = 0U;
  if (generators.empty() || rank == 0U || target == kNoTarget) {
    return best;
  }
  Hold pool_held(budget);
  const std::vector<std::vector<int>> pool = element_pool(generators, cols, pool_held);
  std::vector<std::vector<int>> priorities;
  pool_held.add(saturating_mul(kOrbitPriorities, saturating_add(int_bytes(cols), kVectorOverhead)));
  priorities.emplace_back(cols);
  std::iota(priorities.back().begin(), priorities.back().end(), 0);
  for (std::size_t index = 0U; index < generators.size() && priorities.size() < kOrbitPriorities; ++index) {
    priorities.push_back(cycle_priority(generators[index], cols));
  }
  std::uint64_t best_cost = plain_cost;
  PackingGuard best_guard{budget, &best, &best_bytes};
  for (const std::vector<int> &priority : priorities) {
    std::uint64_t bytes = 0U;
    OrbitPacking candidate = orbit_packing(basis, rank, cols, words, priority, pool, budget, bytes);
    PackingGuard candidate_guard{budget, &candidate, &bytes};
    std::uint64_t cost = kSaturated;
    bool cheaper_low = false;
    if (!candidate.images.empty()) {
      std::vector<Counter> counters = counters_of(candidate);
      const Charge schedule(budget, counter_bytes(counters.size(), candidate.images.size()));
      cost = projected_combinations(counters, rank, target, budget);
      // The target only falls as rows are found: the packing must also win
      // at half of it.
      cheaper_low = projected_combinations(counters, rank, target / 2, budget) <= plain_low;
    }
    if (cost < best_cost && cheaper_low) {
      release_packing(budget, best, best_bytes);
      best = std::move(candidate);
      best_bytes = bytes;
      candidate_guard.release();
      best_cost = cost;
    }
  }
  // Keep the elements the images use, renumbered in first use.
  std::vector<std::size_t> renumber(pool.size(), kSaturated);
  for (ImageSet &image : best.images) {
    if (renumber[image.element] == kSaturated) {
      renumber[image.element] = best.elements.size();
      budget.charge(saturating_add(int_bytes(cols), kVectorOverhead));
      best_bytes = saturating_add(best_bytes, saturating_add(int_bytes(cols), kVectorOverhead));
      best.elements.push_back(pool[image.element]);
    }
    image.element = renumber[image.element];
  }
  best_guard.release();
  image_bytes = best_bytes;
  return best;
}

// Inserts the image of `row` under `element` into `found` (same weight).
bool insert_image(CodewordSet &found, const Word *row, int weight, const std::vector<int> &element,
                  std::vector<Word> &scratch, std::size_t words) {
  std::fill(scratch.begin(), scratch.end(), 0U);
  for (std::size_t chunk = 0U; chunk < words; ++chunk) {
    Word bits = row[chunk];
    while (bits != 0U) {
      const std::size_t bit = chunk * 64U + static_cast<std::size_t>(__builtin_ctzll(bits));
      set_bit(scratch.data(), static_cast<std::size_t>(element[bit]));
      bits &= bits - 1U;
    }
  }
  return found.insert(scratch.data(), weight);
}

// Whether the schedule left needs, at `rate` combinations per second, more
// than `factor` times the time left. No rate yet decides nothing.
bool infeasible(const std::vector<Counter> &counters, std::size_t rank, int target, double rate,
                Clock::duration left, double factor, Budget &budget) {
  if (!(rate > 0.0)) {
    return false;
  }
  const double needed = static_cast<double>(projected_combinations(counters, rank, target, budget)) / rate;
  return needed > factor * std::chrono::duration<double>(left).count();
}

// Whether the schedule left needs more than `factor` times the `left`
// combinations a cap allows: the deterministic counterpart of `infeasible`.
// Like it, the run judges it only after a step large enough to time, whose
// words have lowered the target and with it the projection.
bool over_cap(const std::vector<Counter> &counters, std::size_t rank, int target, std::uint64_t left, double factor,
              Budget &budget) {
  const double needed = static_cast<double>(projected_combinations(counters, rank, target, budget));
  return needed > factor * static_cast<double>(left);
}

// Hit rows held in zeroed chunks of a fixed capacity: a chunk never
// reallocates, so the bytes held are the chunks plus their small table.
class alignas(64) HitBuffer {
 public:
  void reset(std::size_t row_words, std::size_t chunk_rows) {
    std::vector<std::vector<Word>>().swap(chunks_);
    row_words_ = row_words;
    chunk_rows_ = chunk_rows;
    rows_in_last_ = chunk_rows;
    rows_ = 0U;
  }

  Word *append() {
    if (rows_in_last_ == chunk_rows_) {
      chunks_.emplace_back(chunk_rows_ * row_words_, 0U);
      rows_in_last_ = 0U;
    }
    Word *row = chunks_.back().data() + rows_in_last_ * row_words_;
    ++rows_in_last_;
    ++rows_;
    return row;
  }

  std::uint64_t rows() const { return rows_; }

  std::uint64_t bytes() const {
    return saturating_add(saturating_mul(chunks_.size(), word_bytes(chunk_rows_ * row_words_)),
                          saturating_mul(chunks_.capacity(), sizeof(std::vector<Word>)));
  }

  template <class Fn>
  void for_each_row(Fn &&fn) const {
    std::uint64_t left = rows_;
    for (const std::vector<Word> &chunk : chunks_) {
      for (std::size_t row = 0U; row < chunk_rows_ && left > 0U; ++row, --left) {
        fn(chunk.data() + row * row_words_);
      }
    }
  }

  void clear() { reset(row_words_, chunk_rows_); }

 private:
  std::vector<std::vector<Word>> chunks_;
  std::size_t row_words_ = 0U;
  std::size_t chunk_rows_ = 1U;
  std::size_t rows_in_last_ = 1U;
  std::uint64_t rows_ = 0U;
};

// Words per hit chunk, rounded down to whole rows.
constexpr std::size_t kHitChunkWords = 4096U;
// The bytes the chunk table may hold per chunk: growth keeps the old table
// beside a new one of twice its capacity.
constexpr std::uint64_t kChunkTableBytes = 3U * sizeof(std::vector<Word>);

struct StepPlan {
  const InformationSet *set = nullptr;
  std::size_t rank = 0U;
  std::size_t message_weight = 0U;
  int keep = 0;
  std::size_t words = 0U;
  Clock::time_point deadline = Clock::time_point::max();
  // Hit rows the step may hold across its workers, and the bound on the
  // bytes they occupy: `hit_slack` plus `hit_row_cost` per row. Both depend
  // only on the step and the worker count, never on which worker found a row.
  std::uint64_t hit_row_limit = 0U;
  std::uint64_t hit_slack = 0U;
  std::uint64_t hit_row_cost = 0U;
};

#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
// The rows among `Rows` (16 or 8) consecutive rows of `Width` words (1..8)
// with fewer than `cap` ones in `acc ^ row`, for a positive `cap`: bits
// 4r..4r+3 of the result are set exactly for each such row r. Two rows share
// a vector of byte counts and are summed pairwise: a pair lane holds at most
// 64 and a quad lane at most 128 at eight words, both below 256; the last two
// sums stay in byte lanes up to three words, where a weight is at most 192,
// and widen to 16-bit lanes beyond. Lane r ends up as row r.
template <std::size_t Rows, std::size_t Width>
inline std::uint64_t rows_below_cap(const Word *acc, const Word *rows, int cap) {
  static_assert(Width >= 1U && Width <= 8U, "the row filter takes rows of 1 to 8 words");
  static_assert(Rows == 16U || Rows == 8U, "the row filter takes 16 or 8 rows");
  constexpr std::uint64_t kAll = Rows == 16U ? ~std::uint64_t{0} : 0xFFFFFFFFU;
  if (cap > static_cast<int>(64U * Width)) {
    return kAll;
  }
  // pairs[p]: rows 2p (lanes 0-7) and 2p + 1 (lanes 8-15).
  uint8x16_t pairs[Rows / 2U];
  if constexpr (Width == 1U) {
    const uint64x2_t sum = vdupq_n_u64(acc[0]);
    for (std::size_t pair = 0U; pair < Rows / 2U; ++pair) {
      pairs[pair] = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(rows + 2U * pair), sum)));
    }
  } else {
    for (std::size_t pair = 0U; pair < Rows / 2U; ++pair) {
      const Word *first = rows + 2U * pair * Width;
      const Word *second = first + Width;
      uint8x16_t first_count = vdupq_n_u8(0U);
      uint8x16_t second_count = vdupq_n_u8(0U);
      for (std::size_t word = 0U; word + 2U <= Width; word += 2U) {
        const uint64x2_t sum = vld1q_u64(acc + word);
        first_count = vaddq_u8(first_count, vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(first + word), sum))));
        second_count =
            vaddq_u8(second_count, vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(second + word), sum))));
      }
      uint8x16_t counts = vpaddq_u8(first_count, second_count);
      if constexpr (Width % 2U != 0U) {
        const uint64x2_t tail = veorq_u64(vcombine_u64(vld1_u64(first + Width - 1U), vld1_u64(second + Width - 1U)),
                                          vdupq_n_u64(acc[Width - 1U]));
        counts = vaddq_u8(counts, vcntq_u8(vreinterpretq_u8_u64(tail)));
      }
      pairs[pair] = counts;
    }
  }
  // quads[q]: rows 4q to 4q + 3, four lanes each.
  uint8x16_t quads[Rows / 4U];
  for (std::size_t quad = 0U; quad < Rows / 4U; ++quad) {
    quads[quad] = vpaddq_u8(pairs[2U * quad], pairs[2U * quad + 1U]);
  }
  uint8x16_t below;
  if constexpr (Width <= 3U) {
    // Two lanes per row, then one; an 8-row filter repeats its rows in lanes 8-15, dropped below.
    uint8x16_t weights;
    if constexpr (Rows == 16U) {
      weights = vpaddq_u8(vpaddq_u8(quads[0], quads[1]), vpaddq_u8(quads[2], quads[3]));
    } else {
      const uint8x16_t halves = vpaddq_u8(quads[0], quads[1]);
      weights = vpaddq_u8(halves, halves);
    }
    below = vcltq_u8(weights, vdupq_n_u8(static_cast<std::uint8_t>(cap)));
  } else {
    const uint16x8_t limit = vdupq_n_u16(static_cast<std::uint16_t>(cap));
    const uint16x8_t low = vpaddq_u16(vpaddlq_u8(quads[0]), vpaddlq_u8(quads[1]));
    if constexpr (Rows == 16U) {
      const uint16x8_t high = vpaddq_u16(vpaddlq_u8(quads[2]), vpaddlq_u8(quads[3]));
      below = vcombine_u8(vmovn_u16(vcltq_u16(low, limit)), vmovn_u16(vcltq_u16(high, limit)));
    } else {
      below = vcombine_u8(vmovn_u16(vcltq_u16(low, limit)), vdup_n_u8(0U));
    }
  }
  // Four bits per lane.
  return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(below), 4)), 0) & kAll;
}

template <std::size_t Width>
inline std::uint64_t rows_below_cap16(const Word *acc, const Word *rows, int cap) {
  return rows_below_cap<16U, Width>(acc, rows, cap);
}

// Below this many rows the scalar count beats a lane filter on a tail.
constexpr std::size_t kLaneTailMinRows = 3U;
#endif

// Enumerates the messages of weight exactly `message_weight` that extend one
// prefix; each codeword of weight at most `keep` is written to `hits`.
class MessageWalker {
 public:
  MessageWalker(const StepPlan &plan, std::atomic<bool> &stop, std::atomic<int> &reason,
                std::atomic<std::uint64_t> &hit_rows, HitBuffer &hits)
      : plan_(plan),
        set_(*plan.set),
        stride_(std::max<std::size_t>(1U, set_.red_words)),
        cap_(plan.keep - static_cast<int>(plan.message_weight) + 1),
        acc_((plan.message_weight + 1U) * stride_, 0U),
        scratch_(stride_, 0U),
        index_(plan.message_weight, 0U),
        stop_(stop),
        reason_(reason),
        hit_rows_(hit_rows),
        hits_(hits) {}

  // The bytes one walker holds.
  static std::uint64_t bytes(const StepPlan &plan) {
    const std::uint64_t stride = std::max<std::size_t>(1U, plan.set->red_words);
    return saturating_add(word_bytes((plan.message_weight + 2U) * stride), index_bytes(plan.message_weight));
  }

  // Walks every message whose first `length` indices are `prefix`.
  bool walk(const std::size_t *prefix, std::size_t length) {
    const std::size_t rw = set_.red_words;
    for (std::size_t level = 0U; level < length; ++level) {
      index_[level] = prefix[level];
      packed_words::xor_words_into(acc_.data() + (level + 1U) * stride_, acc_.data() + level * stride_,
                                   row(prefix[level]), rw);
    }
    return descend(length, length == 0U ? 0U : prefix[length - 1U] + 1U);
  }

 private:
  const Word *row(std::size_t index) const { return set_.red_rows.data() + index * set_.red_words; }

  bool poll() {
    if (stop_.load(std::memory_order_relaxed)) {
      return false;
    }
    if (++polls_ % kPollInterval == 0U && Clock::now() >= plan_.deadline) {
      halt(Halt::Timeout);
      return false;
    }
    return true;
  }

  void halt(Halt why) {
    int expected = 0;
    reason_.compare_exchange_strong(expected, static_cast<int>(why));
    stop_.store(true, std::memory_order_relaxed);
  }

  void emit(std::size_t last, const Word *redundancy) {
    if (hit_rows_.fetch_add(1U, std::memory_order_relaxed) + 1U > plan_.hit_row_limit) {
      halt(Halt::Memory);
      return;
    }
    Word *word = hits_.append();
    for (std::size_t level = 0U; level + 1U < plan_.message_weight; ++level) {
      set_bit(word, static_cast<std::size_t>(set_.columns[index_[level]]));
    }
    set_bit(word, static_cast<std::size_t>(set_.columns[last]));
    for (std::size_t chunk = 0U; chunk < set_.red_words; ++chunk) {
      Word bits = redundancy[chunk];
      while (bits != 0U) {
        const std::size_t bit = chunk * 64U + static_cast<std::size_t>(__builtin_ctzll(bits));
        set_bit(word, static_cast<std::size_t>(set_.redundancy[bit]));
        bits &= bits - 1U;
      }
    }
  }

  // The last message index over narrow rows. With NEON and at least 16 rows,
  // 16 rows at a time are counted in vector lanes and only the rows under
  // the cap are emitted, in row order. The rows left over end in one group
  // that ends at the last row and drops the rows before it: 16 lanes for more
  // than 8 rows, 8 lanes down to kLaneTailMinRows rows, and the scalar count
  // below that, since most last indices start near the end. Otherwise the
  // rows are counted one block at a time.
  template <std::size_t Width>
  void last_level(const Word *acc, std::size_t start) {
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
    if (plan_.rank >= 16U) {
      if (cap_ <= 0) {
        return;
      }
      std::size_t index = start;
      for (; index + 16U <= plan_.rank; index += 16U) {
        emit_below<Width>(acc, index, rows_below_cap16<Width>(acc, row(index), cap_));
      }
      const std::size_t left = plan_.rank - index;
      if (left > 8U) {
        const std::size_t first = plan_.rank - 16U;
        emit_below<Width>(acc, first,
                          rows_below_cap16<Width>(acc, row(first), cap_) & (~std::uint64_t{0} << (4U * (index - first))));
      } else if (left >= kLaneTailMinRows) {
        const std::size_t first = plan_.rank - 8U;
        emit_below<Width>(acc, first,
                          rows_below_cap<8U, Width>(acc, row(first), cap_) & (~std::uint64_t{0} << (4U * (index - first))));
      } else {
        scan_tail<Width>(acc, index);
      }
      return;
    }
#endif
    scan_rows<Width>(acc, start, plan_.rank);
  }

#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  // Emits row `first + r` for each lane r that `below` (rows_below_cap16) marks, in row order.
  template <std::size_t Width>
  void emit_below(const Word *acc, std::size_t first, std::uint64_t below) {
    while (below != 0U) {
      const std::size_t lane = static_cast<std::size_t>(__builtin_ctzll(below)) / 4U;
      below &= ~(std::uint64_t{0xFU} << (4U * lane));
      const Word *words = row(first + lane);
      for (std::size_t word = 0U; word < Width; ++word) {
        scratch_[word] = acc[word] ^ words[word];
      }
      emit(first + lane, scratch_.data());
    }
  }
#endif

  // Rows [begin, end) of the last index over narrow rows: vectorized
  // multi-row XOR+popcount scan via packed_popcount::for_each_xor_popcount_below_cap.
  template <std::size_t Width>
  void scan_rows(const Word *acc, std::size_t begin, std::size_t end) {
    if (begin >= end) {
      return;
    }
    const Word *base_rows = set_.red_rows.data() + begin * Width;
    packed_popcount::for_each_xor_popcount_below_cap<Width>(
        acc, base_rows, end - begin, cap_, [&](std::size_t offset) {
          for (std::size_t word = 0U; word < Width; ++word) {
            scratch_[word] = acc[word] ^ base_rows[offset * Width + word];
          }
          emit(begin + offset, scratch_.data());
        });
  }

#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  // The few rows [begin, rank) left after the lane groups, counted and emitted one at a time in row order.
  template <std::size_t Width>
  void scan_tail(const Word *acc, std::size_t begin) {
    for (std::size_t index = begin; index < plan_.rank; ++index) {
      const Word *words = row(index);
      int weight = 0;
      for (std::size_t word = 0U; word < Width; ++word) {
        weight += packed_popcount::popcount64(acc[word] ^ words[word]);
      }
      if (weight < cap_) {
        for (std::size_t word = 0U; word < Width; ++word) {
          scratch_[word] = acc[word] ^ words[word];
        }
        emit(index, scratch_.data());
      }
    }
  }
#endif

  // The last two message indices over narrow rows: the walk below descend()
  // without a call per second-to-last index.
  template <std::size_t Width>
  bool last_two_levels(std::size_t level, std::size_t start) {
    const Word *acc = acc_.data() + level * stride_;
    Word *next = acc_.data() + (level + 1U) * stride_;
    for (std::size_t index = start; index + 2U <= plan_.rank; ++index) {
      index_[level] = index;
      const Word *words = row(index);
      for (std::size_t word = 0U; word < Width; ++word) {
        next[word] = acc[word] ^ words[word];
      }
      last_level<Width>(next, index + 1U);
      if (!poll()) {
        return false;
      }
    }
    return true;
  }

  bool descend(std::size_t level, std::size_t start) {
    const std::size_t rank = plan_.rank;
    const std::size_t rw = set_.red_words;
    const std::size_t remaining = plan_.message_weight - level;
    const Word *acc = acc_.data() + level * stride_;
    if (remaining == 1U) {
      switch (rw) {
        case 1U:
          last_level<1U>(acc, start);
          break;
        case 2U:
          last_level<2U>(acc, start);
          break;
        case 3U:
          last_level<3U>(acc, start);
          break;
        case 4U:
          last_level<4U>(acc, start);
          break;
        case 5U:
          last_level<5U>(acc, start);
          break;
        case 6U:
          last_level<6U>(acc, start);
          break;
        case 7U:
          last_level<7U>(acc, start);
          break;
        case 8U:
          last_level<8U>(acc, start);
          break;
        default:
          for (std::size_t index = start; index < rank; ++index) {
            if ((index & 63U) == 63U && !poll()) {
              return false;
            }
            if (packed_popcount::xor_popcount_words_capped(acc, row(index), rw, cap_) < cap_) {
              packed_words::xor_words_into(scratch_.data(), acc, row(index), rw);
              emit(index, scratch_.data());
            }
          }
      }
      return poll();
    }
    if (remaining == 2U) {
      switch (rw) {
        case 1U:
          return last_two_levels<1U>(level, start);
        case 2U:
          return last_two_levels<2U>(level, start);
        case 3U:
          return last_two_levels<3U>(level, start);
        case 4U:
          return last_two_levels<4U>(level, start);
        case 5U:
          return last_two_levels<5U>(level, start);
        case 6U:
          return last_two_levels<6U>(level, start);
        case 7U:
          return last_two_levels<7U>(level, start);
        case 8U:
          return last_two_levels<8U>(level, start);
        default:
          break;
      }
    }
    for (std::size_t index = start; index + remaining <= rank; ++index) {
      index_[level] = index;
      packed_words::xor_words_into(acc_.data() + (level + 1U) * stride_, acc, row(index), rw);
      if (!descend(level + 1U, index + 1U)) {
        return false;
      }
    }
    return true;
  }

  const StepPlan &plan_;
  const InformationSet &set_;
  std::size_t stride_;
  int cap_;
  std::vector<Word> acc_;
  std::vector<Word> scratch_;
  std::vector<std::size_t> index_;
  std::atomic<bool> &stop_;
  std::atomic<int> &reason_;
  std::atomic<std::uint64_t> &hit_rows_;
  HitBuffer &hits_;
  unsigned polls_ = 0U;
};

// Whether the heaviest task's share C(k - l, w - l) / C(k, w) <= 1 / (4 * threads).
bool task_share_within_bound(std::size_t rank, std::size_t weight, std::size_t length, std::uint64_t workers) {
  const std::uint64_t denominator = 4U * workers;
  const std::uint64_t total = binomial(rank, weight);
  if (total < kSaturated) {
    const std::uint64_t heaviest = binomial(rank - length, weight - length);
    return static_cast<unsigned __int128>(heaviest) * denominator <= static_cast<unsigned __int128>(total);
  }
  double share = 1.0;
  for (std::size_t i = 0U; i < length; ++i) {
    share *= static_cast<double>(weight - i) / static_cast<double>(rank - i);
  }
  return share * static_cast<double>(denominator) <= 1.0;
}

// The prefix length of a step's tasks: the smallest `l` with at least
// max(kTargetTasks, 64 * workers) tasks (within kMaxTasks) whose heaviest task
// carries at most 1 / (4 * workers) of the step's combinations. Falls back to
// the longest prefix within kMaxTasks when no `l` satisfies both, leaving at
// least one index to the walker.
std::size_t prefix_length(std::size_t rank, std::size_t weight, int workers) {
  const std::uint64_t threads = static_cast<std::uint64_t>(std::max(1, workers));
  const std::uint64_t target_tasks = std::max<std::uint64_t>(kTargetTasks, std::uint64_t{64} * threads);
  std::size_t fallback = 0U;
  for (std::size_t candidate = 1U; candidate < weight; ++candidate) {
    if (rank < weight - candidate) {
      continue;
    }
    const std::uint64_t tasks = binomial(rank - (weight - candidate), candidate);
    if (tasks > kMaxTasks) {
      break;
    }
    fallback = candidate;
    if (tasks >= target_tasks && task_share_within_bound(rank, weight, candidate, threads)) {
      return candidate;
    }
  }
  return fallback;
}

// Every message of weight exactly plan.message_weight on plan.set. Returns
// the stop that cut the step short, or Halt::None once it is complete.
Halt run_step(StepPlan &plan, low_weight::WorkerPool *pool, int workers, std::vector<HitBuffer> &hits,
              int &step_workers, int &step_active, int &max_active, Budget &budget) {
  step_workers = 1;
  step_active = 0;
  const std::size_t weight = plan.message_weight;
  if (weight > plan.rank || plan.keep < static_cast<int>(weight)) {
    // Each such codeword has `weight` ones on the information set alone.
    return Halt::None;
  }
  const std::uint64_t step_combinations = binomial(plan.rank, weight);
  const bool use_pool = pool != nullptr && workers > 1 && step_combinations >= kInlineMinCombinations;
  const std::size_t length = use_pool ? prefix_length(plan.rank, weight, workers) : 0U;
  const std::uint64_t task_bound = length == 0U ? 1U : binomial(plan.rank - (weight - length), length);
  const int active = use_pool
                         ? static_cast<int>(std::min<std::uint64_t>(
                               static_cast<std::uint64_t>(std::max(1, workers)), task_bound))
                         : 1;
  step_workers = active;
  const Charge scratch(budget, saturating_add(saturating_mul(task_bound, index_bytes(length)),
                                              saturating_mul(static_cast<std::uint64_t>(active),
                                                             MessageWalker::bytes(plan))));
  // Each worker may leave one chunk partly filled; the rest of the free bytes
  // hold whole rows with their share of the chunk table.
  const std::size_t chunk_rows = std::max<std::size_t>(1U, kHitChunkWords / std::max<std::size_t>(1U, plan.words));
  const std::uint64_t chunk_bytes = word_bytes(chunk_rows * plan.words);
  const std::uint64_t slack = saturating_mul(static_cast<std::uint64_t>(active), chunk_bytes + kChunkTableBytes);
  const std::uint64_t row_cost = word_bytes(plan.words) + (kChunkTableBytes + chunk_rows - 1U) / chunk_rows;
  const std::uint64_t free_bytes = budget.free_bytes();
  plan.hit_slack = slack;
  plan.hit_row_cost = std::max<std::uint64_t>(1U, row_cost);
  plan.hit_row_limit = free_bytes > slack ? (free_bytes - slack) / plan.hit_row_cost : 0U;
  if (hits.size() < static_cast<std::size_t>(active)) {
    hits.resize(static_cast<std::size_t>(active));
  }
  for (int worker = 0; worker < active; ++worker) {
    hits[static_cast<std::size_t>(worker)].reset(plan.words, chunk_rows);
  }
  step_active = active;
  max_active = std::max(max_active, active);
  std::vector<std::size_t> prefixes;
  std::size_t tasks = 1U;
  if (length > 0U) {
    prefixes.reserve(static_cast<std::size_t>(task_bound * length));
    const std::size_t last = plan.rank - 1U - (weight - length);
    std::vector<std::size_t> current(length);
    std::iota(current.begin(), current.end(), std::size_t{0});
    tasks = 0U;
    while (true) {
      prefixes.insert(prefixes.end(), current.begin(), current.end());
      ++tasks;
      std::size_t position = length;
      while (position > 0U && current[position - 1U] == last - (length - position)) {
        --position;
      }
      if (position == 0U) {
        break;
      }
      ++current[position - 1U];
      for (std::size_t next = position; next < length; ++next) {
        current[next] = current[next - 1U] + 1U;
      }
    }
  }
  alignas(128) std::atomic<std::size_t> next_task{0U};
  alignas(128) std::atomic<bool> stop{false};
  alignas(128) std::atomic<int> reason{0};
  alignas(128) std::atomic<std::uint64_t> hit_rows{0U};
  const std::size_t grain =
      std::max<std::size_t>(1U, std::min<std::size_t>(32U, tasks / (static_cast<std::size_t>(active) * 8U)));
  auto work = [&](int worker) {
    MessageWalker walker(plan, stop, reason, hit_rows, hits[static_cast<std::size_t>(worker)]);
    while (!stop.load(std::memory_order_relaxed)) {
      const std::size_t first = next_task.fetch_add(grain, std::memory_order_relaxed);
      if (first >= tasks) {
        break;
      }
      const std::size_t last = std::min(tasks, first + grain);
      for (std::size_t task = first; task < last; ++task) {
        if (!walker.walk(prefixes.data() + task * length, length)) {
          return;
        }
      }
    }
  };
  if (use_pool && active > 1) {
    pool->run_indexed(active, work);
  } else {
    work(0);
  }
  // The hits sit beside the step's scratch until it is released.
  std::uint64_t rows = 0U;
  for (int worker = 0; worker < active; ++worker) {
    rows += hits[static_cast<std::size_t>(worker)].rows();
  }
  if (rows != 0U) {
    budget.note_peak(saturating_add(plan.hit_slack, saturating_mul(rows, plan.hit_row_cost)));
  }
  return static_cast<Halt>(reason.load());
}

void write_int_list(std::ostringstream &out, const std::vector<int> &values) {
  out << '[';
  for (std::size_t index = 0U; index < values.size(); ++index) {
    out << (index == 0U ? "" : ",") << values[index];
  }
  out << ']';
}

const char *halt_reason(Halt why) { return why == Halt::Timeout ? "timeout" : "memory-budget"; }

}  // namespace

void prepare_bz_options_from_environment(BzOptions &options) {
  options.resolved_default_memory_budget_bytes =
      options.memory_budget_mb == 0 ? low_weight::default_memory_budget_bytes() : 0U;
  options.environment_controls_prepared = true;
}

LowWeightResponse run_bz(PackedMatrixView matrix, const BzOptions &options) {
  if (!options.environment_controls_prepared) {
    throw std::logic_error("BZ options must be prepared from the environment before the search");
  }
  if (options.class_count < 0 || options.memory_budget_mb < 0 || options.min_target_weight < 0 ||
      !(options.timeout_sec >= 0.0)) {
    throw std::invalid_argument(
        "BZ class_count, memory_budget_mb, min_target_weight and timeout_sec must be non-negative");
  }
  if (!(options.infeasible_factor > 0.0) || !std::isfinite(options.infeasible_factor)) {
    throw std::invalid_argument("BZ infeasible_factor must be positive and finite");
  }
  const Clock::time_point started = Clock::now();
  const std::size_t cols = matrix.cols;
  if (cols >= static_cast<std::size_t>(kNoTarget)) {
    throw std::invalid_argument("BZ column count exceeds the supported signed-int weight range");
  }
  const std::size_t words = native_common::packed_word_count(cols);
  if (matrix.rows != 0U && matrix.words != words) {
    throw std::invalid_argument("BZ input rows have the wrong packed width");
  }
  if (has_padding_bits(matrix)) {
    throw std::invalid_argument("BZ input rows have bits set past the column count");
  }
  Budget budget(checked_math::clock_deadline_after_finite(options.timeout_sec, started),
                options.memory_budget_mb > 0 ? static_cast<std::uint64_t>(options.memory_budget_mb) << 20U
                                             : options.resolved_default_memory_budget_bytes);
  const int threads = low_weight::resolve_worker_threads(options.threads);
  CodewordSet found(words);
  std::vector<Word> basis;
  std::size_t rank = 0U;
  std::vector<InformationSet> sets;
  std::vector<Counter> counters;
  std::vector<ImageSet> images;
  std::vector<std::vector<int>> elements;
  std::uint64_t image_bytes = 0U;
  for (const std::vector<int> &element : options.image_generators) {
    std::vector<char> seen(cols, 0);
    bool valid = element.size() == cols;
    for (std::size_t col = 0U; valid && col < cols; ++col) {
      const int image = element[col];
      valid = image >= 0 && static_cast<std::size_t>(image) < cols && seen[static_cast<std::size_t>(image)] == 0;
      if (valid) {
        seen[static_cast<std::size_t>(image)] = 1;
      }
    }
    if (!valid) {
      throw std::invalid_argument("BZ image generators must be permutations of the columns");
    }
  }
  int target = kNoTarget;
  std::uint64_t combinations = 0U;
  std::size_t steps = 0U;
  std::string stop;
  try {
    budget.charge(saturating_add(word_bytes(matrix.rows * words), found.bytes_for(matrix.rows)));
    basis.assign(matrix.data, matrix.data + matrix.rows * words);
    bool stopped = false;
    gf2_rref::PolledStop elimination_stop(
        [&]() {
          stopped = stopped || budget.expired();
          return stopped;
        },
        kEliminationPollWords);
    rank = gf2_rref::eliminate(gf2_rref::SlabRows{basis.data(), words}, matrix.rows, words, cols,
                               gf2_rref::NaturalOrder{cols}, 0U, [](long long) {}, elimination_stop);
    if (stopped) {
      throw Halted{Halt::Timeout};
    }
    basis.resize(rank * words);
    if (!options.image_generators.empty() && rank > 0U) {
      const std::size_t validate_scratch =
          saturating_add(rank * sizeof(std::size_t), word_bytes(words));
      budget.charge(validate_scratch);
      std::vector<std::size_t> pivots(rank, 0U);
      for (std::size_t r = 0U; r < rank; ++r) {
        const Word *row = basis.data() + r * words;
        for (std::size_t w = 0U; w < words; ++w) {
          if (row[w] != 0U) {
            pivots[r] = w * 64U + static_cast<std::size_t>(__builtin_ctzll(row[w]));
            break;
          }
        }
      }
      std::vector<Word> permuted(words, 0U);
      for (const std::vector<int> &element : options.image_generators) {
        if (budget.expired()) {
          throw Halted{Halt::Timeout};
        }
        for (std::size_t r = 0U; r < rank; ++r) {
          if ((r & 63U) == 0U && budget.expired()) {
            throw Halted{Halt::Timeout};
          }
          std::fill(permuted.begin(), permuted.end(), Word{0});
          const Word *src = basis.data() + r * words;
          for (std::size_t w = 0U; w < words; ++w) {
            Word bits = src[w];
            while (bits != 0U) {
              const std::size_t c = w * 64U + static_cast<std::size_t>(__builtin_ctzll(bits));
              const auto img = static_cast<std::size_t>(element[c]);
              permuted[img >> 6U] |= Word{1} << (img & 63U);
              bits &= bits - 1U;
            }
          }
          for (std::size_t j = 0U; j < rank; ++j) {
            const std::size_t p = pivots[j];
            if (((permuted[p >> 6U] >> (p & 63U)) & Word{1}) != 0U) {
              packed_words::xor_words(permuted.data(), basis.data() + j * words, words);
            }
          }
          if (std::any_of(permuted.begin(), permuted.end(), [](Word v) { return v != 0U; })) {
            throw std::invalid_argument("BZ image generators must preserve the code");
          }
        }
      }
      budget.release(validate_scratch);
    }
    // The defining rows are codewords: they bound the target from the start.
    for (std::size_t index = 0U; index < matrix.rows; ++index) {
      const Word *source = matrix.data + index * words;
      const int weight = packed_popcount::popcount_words(source, words);
      if (weight > 0) {
        found.insert(source, weight);
      }
    }
    budget.release(found.bytes_for(matrix.rows));
    budget.hold_found(found.bytes());
    target = raised_target(target_weight(found, rank, cols, words, options.class_count, budget), options, cols);
    found.retain_at_most(target);
    budget.hold_found(found.bytes());
    sets = best_packing(basis, rank, cols, words, target, budget, options.stop_when_infeasible, started,
                        options.timeout_sec);
    SetsGuard sets_guard{budget, &sets};
    const std::uint64_t plain_counter_bytes = counter_bytes(sets.size());
    std::uint64_t charged_counter_bytes = 0U;
    struct CounterChargeGuard {
      Budget &budget;
      std::uint64_t *bytes;
      ~CounterChargeGuard() {
        if (bytes != nullptr && *bytes > 0U) {
          budget.release(*bytes);
          *bytes = 0U;
        }
      }
      void release() { bytes = nullptr; }
    } counter_guard{budget, &charged_counter_bytes};
    budget.charge(plain_counter_bytes);
    charged_counter_bytes = plain_counter_bytes;
    counters = counters_of(sets);
    if (!options.image_generators.empty()) {
      const std::uint64_t plain_cost = projected_combinations(counters, rank, target, budget);
      const std::uint64_t plain_low =
          target == kNoTarget ? kSaturated : projected_combinations(counters, rank, target / 2, budget);
      std::uint64_t bytes = 0U;
      OrbitPacking orbit = best_orbit_packing(basis, rank, cols, words, target, options.image_generators, plain_cost,
                                              plain_low, budget, bytes);
      PackingGuard orbit_guard{budget, &orbit, &bytes};
      if (!orbit.images.empty()) {
        const std::uint64_t new_counter_bytes = counter_bytes(orbit.sets.size(), orbit.images.size());
        std::vector<Counter> new_counters = counters_of(orbit);
        budget.release(charged_counter_bytes);
        charged_counter_bytes = 0U;
        counters.clear();
        release_sets(budget, sets);
        sets_guard.release();
        budget.charge(new_counter_bytes);
        charged_counter_bytes = new_counter_bytes;
        counters = std::move(new_counters);
        sets = std::move(orbit.sets);
        images = std::move(orbit.images);
        elements = std::move(orbit.elements);
        image_bytes = bytes;
        orbit_guard.release();
      }
    }
    sets_guard.release();
    counter_guard.release();
  } catch (const Halted &halted) {
    stop = halt_reason(halted.why);
  }

  std::unique_ptr<low_weight::WorkerPool> pool;
  std::vector<HitBuffer> hits;
  int max_active = 1;
  // Combinations per second of the fastest step large enough to measure.
  double rate = 0.0;
  bool sized_step = false;
  while (stop.empty()) {
    if (rank == 0U || (target != kNoTarget && lower_bound(counters, rank) - 1 >= target)) {
      stop = "certified";
      break;
    }
    const int index = next_set(counters, rank);
    if (index < 0 || target == kNoTarget) {
      throw std::logic_error("BZ enumeration has no step left before certification");
    }
    Counter &counter = counters[static_cast<std::size_t>(index)];
    const std::uint64_t cost = binomial(rank, counter.message_weight + 1U);
    if (options.max_combinations != 0U && saturating_add(combinations, cost) > options.max_combinations) {
      stop = "combination-limit";
      break;
    }
    const Clock::time_point now = Clock::now();
    if (now >= budget.deadline()) {
      stop = "timeout";
      break;
    }
    try {
      const std::size_t step_red_words = std::max<std::size_t>(1U, sets[static_cast<std::size_t>(index)].red_words);
      const double ceiling_rate =
          (kMaxHardwareWordsPerSecPerThread * static_cast<double>(threads)) / static_cast<double>(step_red_words);
      const bool next_step_infeasible =
          rate <= 0.0 && counter.message_weight >= 1U && budget.deadline() != Clock::time_point::max() &&
          static_cast<double>(cost) / ceiling_rate >
              options.infeasible_factor * std::chrono::duration<double>(budget.deadline() - now).count();
      if (options.stop_when_infeasible &&
          (next_step_infeasible ||
           (budget.deadline() != Clock::time_point::max() &&
            infeasible(counters, rank, target, rate, budget.deadline() - now, options.infeasible_factor, budget)) ||
           (options.max_combinations != 0U && sized_step &&
            over_cap(counters, rank, target, options.max_combinations - combinations, options.infeasible_factor,
                     budget)))) {
        stop = "projected-over-budget";
        break;
      }
    } catch (const Halted &halted) {
      stop = halt_reason(halted.why);
      break;
    }
    if (threads > 1 && pool == nullptr && cost >= kInlineMinCombinations && cost > binomial(rank, 1U)) {
      pool = std::make_unique<low_weight::WorkerPool>(threads);
    }
    StepPlan plan;
    plan.set = &sets[static_cast<std::size_t>(index)];
    plan.rank = rank;
    plan.message_weight = counter.message_weight + 1U;
    plan.keep = target;
    plan.words = words;
    plan.deadline = budget.deadline();
    // This set's images: each hit's image under the image's element is a
    // codeword of the same weight.
    std::vector<const std::vector<int> *> step_images;
    for (const ImageSet &image : images) {
      if (image.base == static_cast<std::size_t>(index)) {
        step_images.push_back(&elements[image.element]);
      }
    }
    // Each worker of a parallel step reserves its own walker and hit chunk, so
    // the step's memory decisions are at least as strict as one worker's: a
    // parallel step that fits fits on one worker too, with the same rows. A
    // parallel step stopped by memory runs again on one worker, so the rows and
    // the stop never depend on the worker count.
    Halt step_stop = Halt::None;
    int step_active = 0;
    std::uint64_t hit_rows = 0U;
    std::uint64_t hit_bytes = 0U;
    double step_sec = 0.0;
    for (low_weight::WorkerPool *step_pool : {pool.get(), static_cast<low_weight::WorkerPool *>(nullptr)}) {
      const Clock::time_point attempt = Clock::now();
      int step_workers = 1;
      step_stop = Halt::None;
      try {
        step_stop = run_step(plan, step_pool, threads, hits, step_workers, step_active, max_active, budget);
      } catch (const Halted &halted) {
        step_stop = halted.why;
      }
      step_sec = std::chrono::duration<double>(Clock::now() - attempt).count();
      hit_rows = 0U;
      for (int worker = 0; worker < step_active; ++worker) {
        hit_rows += hits[static_cast<std::size_t>(worker)].rows();
      }
      // The bound, not the chunks' actual bytes, decides: it depends on the row
      // count alone, so the outcome does not depend on scheduling.
      hit_bytes = hit_rows == 0U ? 0U : saturating_add(plan.hit_slack, saturating_mul(hit_rows, plan.hit_row_cost));
      // Only a complete step is published, so a stopped run publishes the rows
      // of its complete steps alone. The hits are held while the store grows,
      // and the growth must fit beside them.
      budget.charge_held(hit_bytes);
      if (step_stop == Halt::None &&
          found.bytes_for(found.size() + saturating_mul(hit_rows, 1U + step_images.size())) >
              saturating_add(budget.free_bytes(), found.bytes())) {
        step_stop = Halt::Memory;
      }
      if (step_stop != Halt::Memory || step_workers <= 1) {
        break;
      }
      for (int worker = 0; worker < step_active; ++worker) {
        hits[static_cast<std::size_t>(worker)].clear();
      }
      budget.release(hit_bytes);
    }
    bool grew = false;
    std::vector<Word> image_row(step_images.empty() ? 0U : words);
    for (int worker = 0; worker < step_active; ++worker) {
      HitBuffer &buffer = hits[static_cast<std::size_t>(worker)];
      if (step_stop == Halt::None) {
        buffer.for_each_row([&](const Word *row) {
          const int weight = packed_popcount::popcount_words(row, words);
          if (weight > target) {
            return;
          }
          grew = found.insert(row, weight) || grew;
          for (const std::vector<int> *element : step_images) {
            grew = insert_image(found, row, weight, *element, image_row, words) || grew;
          }
        });
      }
      buffer.clear();
    }
    budget.release(hit_bytes);
    budget.hold_found(found.bytes());
    if (step_stop != Halt::None) {
      stop = halt_reason(step_stop);
      break;
    }
    if (cost >= kRateMinCombinations && step_sec > 0.0) {
      rate = std::max(rate, static_cast<double>(cost) / step_sec);
    }
    ++counter.message_weight;
    combinations = saturating_add(combinations, cost);
    ++steps;
    // The step the deadline projection waits for (one large enough to time),
    // counted without the clock.
    sized_step = sized_step || cost >= kRateMinCombinations;
    if (grew) {
      try {
        target = raised_target(target_weight(found, rank, cols, words, options.class_count, budget), options, cols);
      } catch (const Halted &halted) {
        stop = halt_reason(halted.why);
        break;
      }
      found.retain_at_most(target);
      budget.hold_found(found.bytes());
    }
  }

  // The images' columns stay held until the payload lists them.
  static_cast<void>(image_bytes);
  // The published copy and its order must fit as well; a certificate whose
  // rows cannot be returned is withheld.
  bool certified = stop == "certified";
  LowWeightResponse response;
  response.cols = cols;
  response.words = words;
  response.rows.words = words;
  std::vector<std::pair<int, std::size_t>> counts;
  const std::uint64_t output_bytes = saturating_add(index_bytes(found.size()), word_bytes(found.size() * words));
  bool withheld = false;
  if (output_bytes > budget.free_bytes()) {
    certified = false;
    withheld = found.size() != 0U;
    stop = "memory-budget";
  } else {
    budget.charge(output_bytes);
    std::vector<std::size_t> order(found.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      if (found.weight(a) != found.weight(b)) {
        return found.weight(a) < found.weight(b);
      }
      return std::lexicographical_compare(found.row(a), found.row(a) + words, found.row(b), found.row(b) + words);
    });
    response.rows.slab.reserve(found.size() * words);
    for (const std::size_t index : order) {
      response.rows.append(found.row(index));
      if (counts.empty() || counts.back().first != found.weight(index)) {
        counts.emplace_back(found.weight(index), 0U);
      }
      ++counts.back().second;
    }
  }
  const std::int64_t bound = lower_bound(counters, rank);
  std::uint64_t projected = kSaturated;
  try {
    projected = projected_combinations(counters, rank, target, budget);
  } catch (const Halted &) {
    projected = kSaturated;
  }
  // The payload text holds every information set: about twelve characters
  // per column, held by the stream and its copy, each up to twice its size.
  std::uint64_t text_bytes = 4096U;
  for (const InformationSet &set : sets) {
    text_bytes = saturating_add(text_bytes, saturating_mul(set.columns.size(), 12U));
  }
  text_bytes = saturating_add(text_bytes, saturating_mul(counters.size() + counts.size() + images.size(), 48U));
  text_bytes = saturating_add(text_bytes, saturating_mul(elements.size(), saturating_mul(cols, 12U)));
  text_bytes = saturating_mul(text_bytes, 4U);
  const bool list_sets = text_bytes <= budget.free_bytes();
  if (!list_sets) {
    certified = false;
    stop = "memory-budget";
  }

  std::ostringstream out;
  out << "{\"method\":\"bz\",\"rank\":" << rank << ",\"cols\":" << cols << ",\"input_rows\":" << matrix.rows
      << ",\"bz_certified\":" << (certified ? "true" : "false") << ",\"low_weight_stop_reason\":\"" << stop << "\""
      << ",\"bz_rows_withheld\":" << (withheld ? "true" : "false")
      << ",\"bz_target_weight\":" << (target == kNoTarget ? -1 : target)
      << ",\"bz_certified_weight\":" << (bound == kUnbounded ? static_cast<std::int64_t>(cols) : bound - 1)
      << ",\"bz_lower_bound\":" << (bound == kUnbounded ? static_cast<std::int64_t>(cols) + 1 : bound)
      << ",\"bz_combinations\":" << combinations << ",\"bz_steps\":" << steps
      << ",\"bz_projected_combinations\":" << projected << ",\"bz_class_count\":" << options.class_count
      << ",\"bz_information_sets\":[";
  const std::size_t listed = list_sets ? sets.size() : 0U;
  for (std::size_t index = 0U; index < listed; ++index) {
    out << (index == 0U ? "" : ",");
    write_int_list(out, sets[index].columns);
  }
  out << "],\"bz_fresh_counts\":[";
  for (std::size_t index = 0U; index < listed; ++index) {
    out << (index == 0U ? "" : ",") << counters[index].fresh;
  }
  out << "],\"bz_message_weights\":[";
  for (std::size_t index = 0U; index < listed; ++index) {
    out << (index == 0U ? "" : ",") << counters[index].message_weight;
  }
  out << "],\"bz_image_sets\":[";
  const std::size_t listed_images = list_sets ? images.size() : 0U;
  for (std::size_t index = 0U; index < listed_images; ++index) {
    out << (index == 0U ? "" : ",") << "{\"base\":" << images[index].base << ",\"after\":" << images[index].after
        << ",\"element\":" << images[index].element
        << ",\"fresh\":" << images[index].fresh << '}';
  }
  out << "],\"bz_image_elements\":[";
  for (std::size_t index = 0U; index < (list_sets ? elements.size() : 0U); ++index) {
    out << (index == 0U ? "" : ",");
    write_int_list(out, elements[index]);
  }
  out << "],\"weight_counts\":{";
  for (std::size_t index = 0U; index < counts.size(); ++index) {
    out << (index == 0U ? "" : ",") << '"' << counts[index].first << "\":" << counts[index].second;
  }
  out << "},\"effective_threads\":" << max_active << ",\"memory_budget_bytes\":" << budget.limit()
      << ",\"bz_memory_peak_bytes\":" << budget.peak()
      << ",\"time_sec\":" << std::chrono::duration<double>(Clock::now() - started).count() << '}';
  response.payload_json = out.str();
  return response;
}

}  // namespace low_weight_native
