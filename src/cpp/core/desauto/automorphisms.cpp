// automorphisms.cpp
// Native automorphism-search engine for low-weight and Desauto workflows.
// This file owns low-weight row generation, exact backend dispatch, result
// assembly, and the shared core used by both the CLI and nanobind bindings.
//
// Structure:
//   §1. Dense Matrix Container & Row/Permutation Views
//   §2. Run Configuration, Telemetry & Result Contracts
//   §3. Memory Budget Enforcement & Binary Matrix I/O
//   §4. Cayley Format Serialization & Desauto Output Parsing
//   §5. Known-Subgroup (-k) Induction & Memory Preflight
//   §6. Subprocess Supervision & Lifeline Cleanup
//   §7. JSON Result & Telemetry Serialization
//   §8. CLI Usage & Argument Parsing
//   §9. Pipeline Stages: Basis Admission, Low-Weight Search & Backend Dispatch
//   §10. Public Native Entrypoints (automorphism_core Namespace)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <pthread.h>
#include <memory>
#include <optional>
#include <random>
#include <queue>
#include <array>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cerrno>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <thread>
#include <numeric>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <signal.h>
#include <unistd.h>
#if defined(__linux__)
#include <dirent.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <libproc.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

#include "../algebra/big_integer.hpp"
#include "../algebra/deadline_clock.hpp"
#include "../algebra/byte_ops.hpp"
#include "../algebra/byte_row_packing.hpp"
#include "../io/binary_io.hpp"
#include "../io/caller_lifeline.hpp"
#include "../io/cli.hpp"
#include "automorphism_core.hpp"
#include "desauto_limits.hpp"
#include "in_process_desauto.hpp"
#include "../low_weight/codeword_store.hpp"
#include "../io/json.hpp"
#include "../low_weight/packed_matrix.hpp"
#include "../low_weight/packed_weight.hpp"
#include "../low_weight/search_control.hpp"
#include "../low_weight/cc_walk.hpp"
#include "../low_weight/row_store.hpp"
#include "../low_weight/search_timeline.hpp"
#include "../low_weight/threading.hpp"
#include "../algebra/permutation.hpp"
#include "../low_weight/random_ge_defaults.hpp"

namespace fs = std::filesystem;

// The default native memory budget is low_weight::default_memory_budget_mb()
// (RAM/cgroup derived). Python resolves the same helper through the binding
// and always transports the effective cap.
// G and V are written sequentially, so only one bounded buffer is ever live.
// Keep this equal to the value priced by the known-subgroup phase planner.
static constexpr std::size_t kCayleyOutputBufferBytes = 64U * 1024U;

using Row = std::vector<uint8_t>;
using Perm = std::vector<int>;
using native_common::parse_ascii_double;
using native_common::parse_ascii_i64;
using native_common::parse_ascii_int;
using native_common::parse_ascii_u64;
using native_common::require_cli_value;
using native_common::json_escape;
using low_weight::resolve_worker_threads;

// ============================================================================
// §1. Dense Matrix Container & Row/Permutation Views
// ============================================================================

static std::string fixed_width_lower_hex(std::uint64_t value) {
  static constexpr char kHexDigits[] = "0123456789abcdef";
  char encoded[16];
  for (std::size_t i = sizeof(encoded); i > 0U; --i) {
    encoded[i - 1U] = kHexDigits[value & 0x0fU];
    value >>= 4U;
  }
  return std::string(encoded, sizeof(encoded));
}

// Store rows in one contiguous byte buffer to avoid per-row allocation during
// nanobind ingestion and keep hot scans cache-friendly. RowView provides
// row-like access, and pack_matrix_rows() bit-packs directly from it.
class Matrix {
 public:
  class ConstRowView {
   public:
    ConstRowView(const std::uint8_t *ptr = nullptr, std::size_t n = 0U) : ptr_(ptr), n_(n) {}

    const std::uint8_t *data() const { return ptr_; }
    std::size_t size() const { return n_; }
    bool empty() const { return n_ == 0U; }
    const std::uint8_t &operator[](std::size_t idx) const { return ptr_[idx]; }
    const std::uint8_t *begin() const { return ptr_; }
    const std::uint8_t *end() const { return ptr_ + n_; }

   private:
    const std::uint8_t *ptr_;
    std::size_t n_;
  };

  class RowView {
   public:
    RowView(std::uint8_t *ptr = nullptr, std::size_t n = 0U) : ptr_(ptr), n_(n) {}

    std::uint8_t *data() { return ptr_; }
    const std::uint8_t *data() const { return ptr_; }
    std::size_t size() const { return n_; }
    std::uint8_t &operator[](std::size_t idx) { return ptr_[idx]; }
    const std::uint8_t &operator[](std::size_t idx) const { return ptr_[idx]; }
    std::uint8_t *begin() { return ptr_; }
    std::uint8_t *end() { return ptr_ + n_; }
    const std::uint8_t *begin() const { return ptr_; }
    const std::uint8_t *end() const { return ptr_ + n_; }

    RowView &operator=(const Row &row) {
      assign_from(row.data(), row.size());
      return *this;
    }

   private:
    void assign_from(const std::uint8_t *src, std::size_t count) {
      if (count != n_) {
        throw std::runtime_error("row length mismatch while assigning Matrix row");
      }
      if (count != 0U) {
        std::memmove(ptr_, src, count * sizeof(std::uint8_t));
      }
    }

    std::uint8_t *ptr_;
    std::size_t n_;
  };

  class iterator {
   public:
    iterator(Matrix *matrix = nullptr, std::size_t idx = 0U) : matrix_(matrix), idx_(idx) {}
    RowView operator*() const { return (*matrix_)[idx_]; }
    iterator &operator++() {
      ++idx_;
      return *this;
    }
    bool operator!=(const iterator &other) const {
      return matrix_ != other.matrix_ || idx_ != other.idx_;
    }

   private:
    Matrix *matrix_;
    std::size_t idx_;
  };

  class const_iterator {
   public:
    const_iterator(const Matrix *matrix = nullptr, std::size_t idx = 0U)
        : matrix_(matrix), idx_(idx) {}
    ConstRowView operator*() const { return (*matrix_)[idx_]; }
    const_iterator &operator++() {
      ++idx_;
      return *this;
    }
    bool operator!=(const const_iterator &other) const {
      return matrix_ != other.matrix_ || idx_ != other.idx_;
    }

   private:
    const Matrix *matrix_;
    std::size_t idx_;
  };

  Matrix() = default;
  Matrix(std::size_t rows, std::size_t cols)
      : rows_(rows), cols_(cols),
        data_(checked_elements(rows, cols, "matrix construction"), 0U) {}
  Matrix(std::size_t rows, const Row &row) { assign(rows, row); }

  std::size_t size() const { return rows_; }
  std::size_t cols() const { return cols_; }
  bool empty() const { return rows_ == 0U; }
  std::uint8_t *data() { return data_.data(); }
  std::size_t size_bytes() const { return data_.size(); }
  std::size_t capacity_bytes() const { return data_.capacity(); }

  RowView operator[](std::size_t idx) {
    return RowView(
        cols_ == 0U ? data_.data() : data_.data() + idx * cols_, cols_);
  }
  ConstRowView operator[](std::size_t idx) const {
    return ConstRowView(
        cols_ == 0U ? data_.data() : data_.data() + idx * cols_, cols_);
  }
  RowView front() { return (*this)[0]; }
  ConstRowView front() const { return (*this)[0]; }

  iterator begin() { return iterator(this, 0U); }
  iterator end() { return iterator(this, rows_); }
  const_iterator begin() const { return const_iterator(this, 0U); }
  const_iterator end() const { return const_iterator(this, rows_); }

  void reserve(std::size_t rows) {
    reserved_rows_ = std::max(reserved_rows_, rows);
    if (cols_ > 0U) {
      data_.reserve(checked_elements(
          reserved_rows_, cols_, "matrix reserve"));
    }
  }

  void assign(std::size_t rows, const Row &row) {
    const std::size_t cols = row.size();
    const std::size_t elements =
        checked_elements(rows, cols, "matrix assignment");
    rows_ = rows;
    cols_ = cols;
    data_.assign(elements, 0U);
    for (std::size_t r = 0U; r < rows_; ++r) {
      if (cols_ != 0U) {
        std::memcpy(data_.data() + r * cols_, row.data(), cols_ * sizeof(std::uint8_t));
      }
    }
  }

  void push_back(const Row &row) { append_row(row.data(), row.size()); }
  void push_back(Row &&row) { append_row(row.data(), row.size()); }
  void push_back(ConstRowView row) { append_row(row.data(), row.size()); }

  void append(const Matrix &other) {
    if (other.empty()) {
      return;
    }
    if (rows_ == 0U) {
      cols_ = other.cols_;
      data_.reserve(checked_elements(
          std::max(reserved_rows_, other.rows_), cols_,
          "matrix append reserve"));
    } else if (cols_ != other.cols_) {
      throw std::runtime_error("matrix column mismatch while appending rows");
    }
    const std::size_t old_rows = rows_;
    if (other.rows_ > std::numeric_limits<std::size_t>::max() - rows_) {
      throw std::length_error("matrix append row-count overflow");
    }
    const std::size_t new_rows = rows_ + other.rows_;
    const std::size_t new_elements =
        checked_elements(new_rows, cols_, "matrix append");
    data_.resize(new_elements);
    rows_ = new_rows;
    if (!other.data_.empty()) {
      std::memcpy(
          data_.data() + old_rows * cols_,
          other.data_.data(),
          other.data_.size() * sizeof(std::uint8_t));
    }
  }

  // Sets the row count, zero-filling new rows; growth within the reserved
  // capacity does not reallocate.
  void resize_rows(std::size_t rows) {
    rows_ = rows;
    data_.resize(checked_elements(rows_, cols_, "matrix resize"));
  }

  void truncate_rows(std::size_t rows) {
    if (rows > rows_) {
      throw std::out_of_range("cannot grow Matrix with truncate_rows");
    }
    rows_ = rows;
    data_.resize(checked_elements(rows_, cols_, "matrix truncation"));
  }

  friend bool operator==(const Matrix &left, const Matrix &right) {
    return left.rows_ == right.rows_ && left.cols_ == right.cols_ && left.data_ == right.data_;
  }

 private:
  static std::size_t checked_elements(std::size_t rows,
                                      std::size_t cols,
                                      const char *what) {
    if (cols != 0U &&
        rows > std::numeric_limits<std::size_t>::max() / cols) {
      throw std::length_error(std::string(what) + " size overflow");
    }
    const std::size_t elements = rows * cols;
    if (elements > std::vector<std::uint8_t>().max_size()) {
      throw std::length_error(std::string(what) + " exceeds vector capacity");
    }
    return elements;
  }

  void append_row(const std::uint8_t *row, std::size_t count) {
    if (rows_ == 0U) {
      cols_ = count;
      data_.reserve(checked_elements(
          std::max<std::size_t>(reserved_rows_, 1U), cols_,
          "matrix row reserve"));
    } else if (count != cols_) {
      throw std::runtime_error("inconsistent row length while appending Matrix row");
    }
    const std::size_t old_size = data_.size();
    if (cols_ > std::numeric_limits<std::size_t>::max() - old_size ||
        rows_ == std::numeric_limits<std::size_t>::max()) {
      throw std::length_error("matrix row append size overflow");
    }
    data_.resize(old_size + cols_);
    if (cols_ != 0U) {
      std::memcpy(data_.data() + old_size, row, cols_ * sizeof(std::uint8_t));
    }
    rows_ += 1U;
  }

  std::size_t rows_ = 0U;
  std::size_t cols_ = 0U;
  std::size_t reserved_rows_ = 0U;
  std::vector<std::uint8_t> data_;
};

class IntRowView {
 public:
  IntRowView(const int *data = nullptr, std::size_t size = 0U)
      : data_(data), size_(size) {}

  const int *begin() const { return data_; }
  const int *end() const { return size_ == 0U ? data_ : data_ + size_; }
  const int &operator[](std::size_t index) const { return data_[index]; }
  std::size_t size() const { return size_; }
  bool empty() const { return size_ == 0U; }

 private:
  const int *data_;
  std::size_t size_;
};

// Exact flat owner for fixed-degree permutation schedules. There is no outer
// vector and no per-row allocator request: one pre-admitted int[] contains all
// rows, and a row is a non-owning view into that slab.
class FlatPermutationSchedule {
 public:
  FlatPermutationSchedule() = default;
  FlatPermutationSchedule(FlatPermutationSchedule &&other) noexcept
      : rows_(std::exchange(other.rows_, 0U)),
        degree_(std::exchange(other.degree_, 0U)),
        values_(std::move(other.values_)) {}
  FlatPermutationSchedule &operator=(
      FlatPermutationSchedule &&other) noexcept {
    if (this != &other) {
      values_ = std::move(other.values_);
      rows_ = std::exchange(other.rows_, 0U);
      degree_ = std::exchange(other.degree_, 0U);
    }
    return *this;
  }
  FlatPermutationSchedule(const FlatPermutationSchedule &) = delete;
  FlatPermutationSchedule &operator=(const FlatPermutationSchedule &) =
      delete;

  static FlatPermutationSchedule allocate(std::size_t rows,
                                          std::size_t degree) {
    FlatPermutationSchedule out;
    out.rows_ = rows;
    out.degree_ = degree;
    if (rows != 0U && degree != 0U) {
      if (rows > std::numeric_limits<std::size_t>::max() / degree) {
        throw std::length_error("permutation schedule element-count overflow");
      }
      out.values_ = std::unique_ptr<int[]>(new int[rows * degree]);
    }
    return out;
  }

  IntRowView operator[](std::size_t row) const {
    return IntRowView(values_.get() + row * degree_, degree_);
  }
  int *mutable_row(std::size_t row) {
    return values_.get() + row * degree_;
  }
  std::size_t size() const { return rows_; }
  std::size_t degree() const { return degree_; }
  bool empty() const { return rows_ == 0U; }
  std::uint64_t capacity_bytes() const {
    return low_weight::saturating_u64_mul(
        low_weight::saturating_u64_mul(
            static_cast<std::uint64_t>(rows_),
            static_cast<std::uint64_t>(degree_)),
        static_cast<std::uint64_t>(sizeof(int)));
  }
  void reset() { *this = FlatPermutationSchedule(); }

 private:
  std::size_t rows_ = 0U;
  std::size_t degree_ = 0U;
  std::unique_ptr<int[]> values_;
};

// Exact output text owner used for the backend-authored group order. Default
// order one is inline and heap-free; nontrivial text owns exactly size() bytes.
class ExactText {
 public:
  ExactText() = default;
  ExactText(ExactText &&other) noexcept
      : owner_(std::move(other.owner_)),
        size_(std::exchange(other.size_, 1U)) {}
  ExactText &operator=(ExactText &&other) noexcept {
    if (this != &other) {
      owner_ = std::move(other.owner_);
      size_ = std::exchange(other.size_, 1U);
      inline_one_[0] = '1';
      other.inline_one_[0] = '1';
    }
    return *this;
  }
  ExactText(const ExactText &) = delete;
  ExactText &operator=(const ExactText &) = delete;

  static ExactText allocate(std::size_t size) {
    ExactText out;
    out.size_ = size;
    if (size != 0U) {
      out.owner_ = std::unique_ptr<char[]>(new char[size]);
    }
    return out;
  }

  char *mutable_data() { return owner_.get(); }
  const char *data() const {
    return owner_ == nullptr ? inline_one_ : owner_.get();
  }
  std::size_t size() const { return size_; }
  void reset_one() {
    owner_.reset();
    size_ = 1U;
  }

 private:
  std::unique_ptr<char[]> owner_;
  std::size_t size_ = 1U;
  char inline_one_[1] = {'1'};
};

static std::ostream &operator<<(std::ostream &out, const ExactText &text) {
  std::size_t offset = 0U;
  while (offset < text.size()) {
    const std::size_t chunk = std::min(
        text.size() - offset,
        static_cast<std::size_t>(
            std::numeric_limits<std::streamsize>::max()));
    out.write(text.data() + offset, static_cast<std::streamsize>(chunk));
    offset += chunk;
  }
  return out;
}

using big_integer::BigInt;

static ExactText to_exact_text(const BigInt &value) {
  ExactText out = ExactText::allocate(value.decimal_size());
  value.write_decimal(out.mutable_data());
  return out;
}

// ============================================================================
// §2. Run Configuration, Telemetry & Result Contracts
// ============================================================================

struct Config {
  std::string matrix_path;
  std::string vectors_path;
  std::string dump_vectors_path;
  std::string desauto_path = "desauto";
  bool desauto_path_explicit = false;
  // The caller vouches that --desauto names autkit's own Leon build, which the
  // in-process solver may replace; any other explicit command always runs.
  bool desauto_bundled = false;
  // The caller has not yet smoke-checked --desauto: when the in-process solver
  // declines, the run stops with kDesautoNeedsCheckMessage instead of launching
  // it, so the caller can check the binary first.
  bool desauto_unchecked = false;
  std::string backend = "desauto";
  // Scratch root for the Desauto files; empty selects the system temporary directory.
  std::string tmp_dir;
  // Cayley library variable name written into the desauto input files.
  std::string var_name = "Mat";
  double desauto_timeout_sec = 0.0;
  std::string desauto_mode = "code";
  int desauto_base_size = 0;
  int desauto_strong_gens = 0;
  int desauto_reduce_threshold = 0;
  int desauto_max_word_length = 0;
  // Optional known-subgroup seeding: a text file of column
  // permutations (one per line, 0-based images over the matrix columns)
  // already known to lie in Aut(code). Their induced action on the invariant
  // vectors is computed after low-weight generation and the resulting
  // full-degree group is passed to Leon desauto via -k:, which prunes the
  // backtrack by L-cosets.
  std::string known_subgroup_cols_path;
  std::uint64_t seed = 7;
  // Native CLI defaults leave trials=0 (unbounded), stab_target=0,
  // saturation_target=0.0, and low_weight_timeout_sec=0.0 (disabled); callers
  // (including the Python wrapper, which sets saturation_target=0.005) pick
  // their stopping criterion explicitly.
  int trials = 0;
  int stab_trials = 40;
  int stab_target = 0;
  // Stop once the class at unique_target_weight holds unique_target distinct rows; zero disables it.
  int unique_target = 0;
  int unique_target_weight = 0;
  // Stop once the one-more test over the retained classes falls below this and each of their rows was produced
  // saturation_min_hits times; zero disables it.
  double saturation_target = 0.0;
  int saturation_min_hits = low_weight::kSaturationMinRowHits;
  // On a CC walk, the saturation stop counts a row at most once per walk window, for both its conditions.
  bool windowed_hits = true;
  double low_weight_timeout_sec = autkit_generated::kLowWeightTimeoutSec;
  int max_exhaustive_rows = autkit_generated::kMaxExhaustiveRows;
  int max_vectors = 0;
  int low_weight_class_count = 0;
  // Inclusive metric-weight bounds on the classes an exhaustive enumeration
  // retains; a zero ceiling is unbounded.
  int weight_floor = 0;
  int weight_ceiling = 0;
  int threads = 0;
  int worker_thread_budget = 0;
  bool show_progress = false;
  int tb = 1;
  int memory_budget_requested_mb = 0;
  int memory_budget_mb = 0;  // 0 until parse_args resolves a defaulted budget
  bool memory_budget_defaulted = true;
  long long memory_guard_rows = 0;
  std::string perm_schedule_path;
  int bitslice_min_cols = 192;
  bool add_b = false;
  bool add_b_to_checks = false;
  // The 64-row bitslice RREF/pivot sweep is the default; the word-slab path
  // handles inputs outside its row/column gate.
  bool use_bitslice64 = true;
  bool adaptive_weight_trials = true;
  bool fixed_duration = false;
  // Random-GE merge lane: empty selects `end` exactly under --fixed-duration.
  std::string ge_merge;
  bool ge_merge_at_end = false;
  bool exhaustive_lazy_unpack = false;
  bool heuristic_merge_reserve = false;
  // Seed the supplied generator rows into the heuristic retained store before
  // the batch loop. Same meaning and spelling as the Stern kernel; ON is the
  // shipped behavior, 0 is a search-only diagnostic.
  bool include_basis_rows = true;
  bool rank_aware_exit = false;
  bool adaptive = false;
  bool keep_temp = false;
  // Read end of a pipe whose write end the caller holds; -1 when absent.
  int lifeline_fd = -1;
  bool quiet = true;
  bool profile = false;
  bool capture_vectors_for_binding = false;
  bool binding_transport = false;
  std::string codeword_store_path;
  int max_json_generators = 64;
  std::string lw_mode = "random-ge";
  // Set by --cc-walk (the geUpdate="cc1" method parameter).
  low_weight::GeUpdateMode resolved_ge_update_mode =
      low_weight::GeUpdateMode::Uniform;
  bool planned_timeline_enabled = false;
  int planned_random_ge_paired = -1;
  // Explicit --pair-scan override (-2: unset, -1: auto gate, 0: off, 1: forced).
  int pair_scan_override = -2;
  // AUTKIT_RANDOM_GE_PAIR_SCAN: -1 (the default) lets the gate decide, 0 keeps the plain trial, 1 runs the pair pass
  // wherever it can.
  int planned_random_ge_pair_scan = -1;
};

// Every codeword weight lies in [0, cols].  Keeping result histograms indexed
// by weight avoids hashing a tiny, bounded integer domain and also lets JSON
// emission walk the classes in their natural order without a sort.
using WeightCountHistogram = std::vector<std::size_t>;

// Low-weight search telemetry that the run result carries verbatim from the
// search result: weight-class retention, the rank frontier, the accumulation
// cap. Both result structs derive from
// it so the two field lists cannot drift apart.
struct LowWeightSearchTelemetry {
  std::vector<int> retained_weight_classes;
  bool native_class_retention_applied = false;
  bool stable_rank_support_applied = false;
  std::vector<int> rank_supporting_weight_classes;
  int rank_support_span_rank = 0;
  int lowest_class_span_rank = 0;
  std::size_t accepted_rows_before_class_filter = 0U;
  std::size_t accepted_rows_after_class_filter = 0U;
  std::size_t discarded_non_retained_weight_rows = 0U;
  bool max_vectors_class_cap_bypassed = false;
  bool rank_frontier_retention_applied = false;
  int rank_frontier_weight = 0;
  std::size_t rank_frontier_pruned_rows = 0U;
  std::vector<low_weight::BoundedSearchTimeline> search_timelines;
  double native_search_sec = 0.0;
  double native_drain_sec = 0.0;
  std::size_t accumulation_cap_rows = 0U;
  std::size_t accumulation_max_vectors_rows = 0U;
  std::size_t accumulation_memory_budget_rows = 0U;
  std::size_t accumulation_memory_guard_rows = 0U;
  std::size_t accumulated_rows_at_stop = 0U;
  std::size_t memory_guard_evicted_rows = 0U;
  int memory_guard_reject_weight = 0;
  bool accumulation_cap_applicable = false;
  bool accumulation_cap_hit = false;
  std::string accumulation_cap_source = "unbounded";
  // The exhaustive enumeration's count of every nonzero codeword per metric
  // class (block support for tb > 1, else Hamming), retained or not; empty
  // for every other producer.
  WeightCountHistogram exhaustive_weight_counts;
  // Random-GE searched the tripled lift of [X|Z] rows (tb=2) and returned their [X|Z] columns.
  bool two_block_tripled_lift = false;
};

struct WeightResult : LowWeightSearchTelemetry {
  Matrix rows;
  std::vector<std::uint64_t> packed_rows;
  std::size_t packed_words = 0U;
  std::size_t packed_ncols = 0U;
  bool packed_lazy = false;
  int trials_requested = 0;
  std::int64_t trials_done = 0;
  int requested_threads = 0;
  int effective_threads = 0;
  double low_weight_timeout_sec = 0.0;
  int stab_trials = 0;
  int stab_target = 0;
  // Search time and trials when the unique target was reached; -1 when it was not.
  double unique_target_reached_sec = -1.0;
  std::int64_t unique_target_reached_trials = 0;
  // At the last saturation_target check, summed over the watched classes: the one-more test the stop compares with its
  // target, and the coupon-collector size and rows estimated missing; -1 if none.
  double incomplete_estimate = -1.0;
  double coupon_estimate = -1.0;
  double missing_estimate = -1.0;
  // Retained rows of the watched classes produced fewer than saturation_min_hits times at that check.
  std::uint64_t rows_below_min_hits = 0U;
  // The watched classes' counts at that check, and whether the stop counted hits per walk window.
  std::vector<std::pair<int, low_weight::ClassCounts>> saturation_classes;
  bool windowed_hits = false;
  bool stability_stop_enabled = false;
  int stable_batches = 0;
  std::int64_t batches_done = 0;
  std::size_t active_weight_count = 0U;
  std::string stop_reason;
  // Closed refinement of `stop_reason`, never a replacement for it. The
  // accumulation-cap terminal is named `vector-cap` for every cap owner
  // (`max_vectors`, `memory_budget_mb`, `memory_guard_rows`), so the reason
  // alone cannot say whether the emitted result is short of what was asked
  // for. `stop_detail` answers exactly that; `accumulation_cap_source` names
  // which cap bound.
  std::string stop_detail = "not-applicable";
  WeightCountHistogram weight_counts;
  WeightCountHistogram occurrence_weight_counts;
  int occurrence_exact_to = 0;
  std::string method;
  std::string ge_backend;
  // The random-GE search ran the worker-local, merge-at-end lane.
  bool ge_merge_at_end = false;
  // On that lane, when the workers stopped: the rows its merge reserve charged, the rows the workers' stores held, and
  // the rows the stores had held and dropped (a class or row cap's evictions).
  std::uint64_t ge_worker_rows_held = 0U;
  std::uint64_t ge_worker_rows_stored = 0U;
  std::uint64_t ge_worker_rows_dropped = 0U;
  // The random-GE pair pass (pair_scan.hpp): its gate's decision, why it is off, the gain and cost it estimated, and
  // the pairs the replayed trials weighed and offered.
  bool pair_scan_enabled = false;
  std::string pair_scan_reason;
  double pair_scan_gain = 0.0;
  double pair_scan_cost = 0.0;
  std::uint64_t pair_scan_weighed = 0U;
  std::uint64_t pair_scan_offered = 0U;
  // Trials done when the pass ended, -1 when it never did, and why: "out-of-reach" when the watched classes looked too
  // large to complete.
  std::int64_t pair_scan_stopped_at = -1;
  std::string pair_scan_stop_reason;
  // Set by --add-b, one entry per block row j (ones at j, j + n/tb, ...):
  // whether it was already an invariant row. `rows` holds each block row once.
  // The backends see each once more, and once more again when it was among
  // the invariant rows, so V \ B, B \ V and V meet B stay apart under the row
  // multiplicities that Leon and the in-process solver preserve. Leon sees a
  // mark coordinate instead when it can (see leon_marks_block_rows).
  std::vector<std::uint8_t> block_rows_in_vectors;
};

// The block rows the backends see beyond `rows` (see block_rows_in_vectors):
// every block row j in order, then the ones that were invariant rows.
template <class Visit>
static void for_each_backend_block_row(const WeightResult &lw, Visit &&visit) {
  const std::size_t points = lw.block_rows_in_vectors.size();
  for (std::size_t j = 0U; j < points; ++j) {
    visit(j);
  }
  for (std::size_t j = 0U; j < points; ++j) {
    if (lw.block_rows_in_vectors[j] != 0U) {
      visit(j);
    }
  }
}

static std::size_t backend_block_row_count(const WeightResult &lw) {
  return lw.block_rows_in_vectors.size() +
         static_cast<std::size_t>(std::count(
             lw.block_rows_in_vectors.begin(), lw.block_rows_in_vectors.end(), std::uint8_t{1}));
}

// The block row j (ones at j, j + points, ...) that `row` is, or `points`.
static std::size_t block_row_index(Matrix::ConstRowView row, std::size_t points) {
  if (points == 0U || row.size() % points != 0U) {
    return points;
  }
  std::size_t j = points;
  for (std::size_t col = 0U; col < row.size(); ++col) {
    if (row[col] != 0U) {
      j = col % points;
      break;
    }
  }
  if (j == points) {
    return points;
  }
  for (std::size_t col = 0U; col < row.size(); ++col) {
    if ((row[col] != 0U) != (col % points == j)) {
      return points;
    }
  }
  return j;
}

// Leon has no row colours, and a row it sees twice is a pair of points that
// swap, costing its base one point per block row. When it can, it gets one
// more coordinate instead, the mark: zero in every check row and invariant
// row, one in each block row, which it sees once. The block rows that --add-b
// appended to `rows` (those not among the invariant rows) are left to their
// marked copies.
//
// A code automorphism maps the coordinates where every codeword is zero among
// themselves. When every column of the checks is nonzero the mark is the only
// such coordinate, so every automorphism of Leon's input fixes it, the marked
// rows stay a class of their own and V \ B, B \ V and V meet B stay apart.
// With a zero column the mark could trade places with it (one block, or an
// auxiliary row mapped to a block row), and a code already at Leon's length
// limit has no room for it; both get the doubled block rows.
static constexpr std::size_t kLeonMaxCodeLength = 65536U;  // LEON_MAX_DEGREE, third_party/leon/src/group.h

static bool leon_marks_block_rows(const WeightResult &lw, const Matrix &checks, std::size_t n) {
  if (lw.block_rows_in_vectors.empty() || n >= kLeonMaxCodeLength) {
    return false;
  }
  std::vector<std::uint8_t> covered(n, 0U);
  std::size_t missing = n;
  for (std::size_t r = 0U; r < checks.size() && missing != 0U; ++r) {
    const auto row = checks[r];
    const std::size_t lim = std::min(n, row.size());
    for (std::size_t c = 0U; c < lim; ++c) {
      if (row[c] != 0U && covered[c] == 0U) {
        covered[c] = 1U;
        --missing;
      }
    }
  }
  return missing == 0U;
}

// Each backend copy of a doubled block row (one for a block row outside the
// invariant rows, two for one among them) costs Leon's base a point, so
// without a requested size a doubled run whose copies outnumber the compiled
// size (desauto_limits::kLeonCompiledBaseSize) allows them plus
// kLeonDoubledBaseHeadroom points for the code's own group; marked runs keep
// the compiled size.
static constexpr std::size_t kLeonDoubledBaseHeadroom = 64U;

static int leon_base_size(const Config &cfg, const WeightResult &lw, bool marked) {
  const std::size_t copies = backend_block_row_count(lw);
  if (cfg.desauto_base_size != 0 || marked || copies <= desauto_limits::kLeonCompiledBaseSize) {
    return cfg.desauto_base_size;
  }
  return static_cast<int>(std::min<std::size_t>(copies + kLeonDoubledBaseHeadroom,
                                                static_cast<std::size_t>(std::numeric_limits<int>::max())));
}

static bool leon_row_is_appended_block_row(const WeightResult &lw, Matrix::ConstRowView row) {
  const std::size_t points = lw.block_rows_in_vectors.size();
  const std::size_t j = block_row_index(row, points);
  return j < points && lw.block_rows_in_vectors[j] == 0U;
}

// Variable-length retained generators use two exact owners: count+1 offsets
// and one flat int slab. There is no std::vector capacity policy and no inner
// allocation whose actual request can exceed the admitted element count.
class FlatGeneratorList {
 public:
  FlatGeneratorList() = default;
  FlatGeneratorList(FlatGeneratorList &&other) noexcept
      : count_(std::exchange(other.count_, 0U)),
        value_count_(std::exchange(other.value_count_, 0U)),
        offsets_(std::move(other.offsets_)),
        values_(std::move(other.values_)) {}
  FlatGeneratorList &operator=(FlatGeneratorList &&other) noexcept {
    if (this != &other) {
      offsets_ = std::move(other.offsets_);
      values_ = std::move(other.values_);
      count_ = std::exchange(other.count_, 0U);
      value_count_ = std::exchange(other.value_count_, 0U);
    }
    return *this;
  }
  FlatGeneratorList(const FlatGeneratorList &) = delete;
  FlatGeneratorList &operator=(const FlatGeneratorList &) = delete;

  static FlatGeneratorList allocate(std::size_t count,
                                    std::size_t value_count) {
    FlatGeneratorList out;
    out.count_ = count;
    out.value_count_ = value_count;
    if (count != 0U) {
      if (count == std::numeric_limits<std::size_t>::max()) {
        throw std::length_error("generator offset-count overflow");
      }
      out.offsets_ =
          std::unique_ptr<std::size_t[]>(new std::size_t[count + 1U]);
    }
    if (value_count != 0U) {
      out.values_ = std::unique_ptr<int[]>(new int[value_count]);
    }
    return out;
  }

  IntRowView operator[](std::size_t index) const {
    const std::size_t begin = offsets_[index];
    return IntRowView(values_.get() + begin, offsets_[index + 1U] - begin);
  }
  void set_offset(std::size_t index, std::size_t offset) {
    offsets_[index] = offset;
  }
  int *mutable_values(std::size_t offset) { return values_.get() + offset; }
  std::size_t size() const { return count_; }
  bool empty() const { return count_ == 0U; }
  void clear() { *this = FlatGeneratorList(); }

 private:
  std::size_t count_ = 0U;
  std::size_t value_count_ = 0U;
  std::unique_ptr<std::size_t[]> offsets_;
  std::unique_ptr<int[]> values_;
};

struct ParsedAut {
  ExactText order_text;
  std::size_t generator_count = 0;
  FlatGeneratorList generators;
};

struct BackendResultMemoryTelemetry {
  bool checked = false;
  bool feasible = false;
  std::string refusal_reason;
  std::uint64_t budget_bytes = 0U;
  std::uint64_t live_bytes = 0U;
  std::uint64_t file_bytes = 0U;
  std::uint64_t text_owner_bytes = 0U;
  std::uint64_t order_scratch_bytes = 0U;
  std::uint64_t order_text_bytes = 0U;
  std::uint64_t generator_count = 0U;
  std::uint64_t retained_generator_count = 0U;
  std::uint64_t generator_outer_bytes = 0U;
  std::uint64_t generator_inner_bytes = 0U;
  std::uint64_t generator_json_text_bytes = 0U;
  std::uint64_t generator_python_graph_bytes = 0U;
  std::uint64_t post_core_transport_base_bytes = 0U;
  std::uint64_t binding_parse_base_bytes = 0U;
  std::uint64_t binding_copy_base_bytes = 0U;
  std::uint64_t order_phase_peak_bytes = 0U;
  std::uint64_t generator_phase_peak_bytes = 0U;
  std::uint64_t post_core_transport_phase_peak_bytes = 0U;
  std::uint64_t binding_parse_phase_peak_bytes = 0U;
  std::uint64_t binding_copy_phase_peak_bytes = 0U;
  std::uint64_t parser_peak_bytes = 0U;
  std::uint64_t peak_bytes = 0U;
};

static BigInt factorial_bigint(std::size_t degree) {
  BigInt value(1U);
  for (std::size_t factor = 2U; factor <= degree; ++factor) {
    value *= BigInt(static_cast<std::uint64_t>(factor));
  }
  return value;
}

static FlatGeneratorList flatten_generators(
    const std::vector<Perm> &generators) {
  std::size_t value_count = 0U;
  for (const Perm &generator : generators) {
    if (generator.size() >
        std::numeric_limits<std::size_t>::max() - value_count) {
      throw std::length_error("analytic generator element-count overflow");
    }
    value_count += generator.size();
  }
  FlatGeneratorList out =
      FlatGeneratorList::allocate(generators.size(), value_count);
  std::size_t offset = 0U;
  for (std::size_t index = 0U; index < generators.size(); ++index) {
    out.set_offset(index, offset);
    std::copy(
        generators[index].begin(), generators[index].end(),
        out.mutable_values(offset));
    offset += generators[index].size();
  }
  if (!generators.empty()) {
    out.set_offset(generators.size(), offset);
  }
  return out;
}

// The first `max_json_generators` (-1: all) of `generators`, flattened, as
// parse_desauto_text retains a parsed group's; `generator_count` stays the total.
static FlatGeneratorList retained_generators(std::vector<Perm> generators, int max_json_generators) {
  if (max_json_generators >= 0 && generators.size() > static_cast<std::size_t>(max_json_generators)) {
    generators.resize(static_cast<std::size_t>(max_json_generators));
  }
  return flatten_generators(generators);
}

static ParsedAut analytic_symmetric_automorphism_group(std::size_t degree, int max_json_generators) {
  if (degree > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("coordinate degree exceeds permutation index range");
  }
  const std::vector<Perm> generators =
      permutation::standard_symmetric_group_generators(
          static_cast<int>(degree));
  ParsedAut out;
  out.order_text = to_exact_text(factorial_bigint(degree));
  out.generator_count = generators.size();
  out.generators = retained_generators(generators, max_json_generators);
  return out;
}

static ParsedAut analytic_block_wreath_automorphism_group(
    std::size_t degree,
    int block_count,
    int max_json_generators) {
  if (degree > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      block_count <= 1 || degree % static_cast<std::size_t>(block_count) != 0U) {
    throw std::runtime_error("invalid degree/block count for analytic block-wreath group");
  }
  const std::size_t points = degree / static_cast<std::size_t>(block_count);
  const BigInt local_factor = factorial_bigint(static_cast<std::size_t>(block_count));
  BigInt order = factorial_bigint(points);
  for (std::size_t point = 0U; point < points; ++point) {
    order *= local_factor;
  }
  const std::vector<Perm> generators =
      permutation::standard_block_wreath_group_generators(
          static_cast<int>(degree), block_count);
  ParsedAut out;
  out.order_text = to_exact_text(order);
  out.generator_count = generators.size();
  out.generators = retained_generators(generators, max_json_generators);
  return out;
}

static bool invariant_rows_are_zero_or_complete_b(
    const WeightResult &invariants,
    std::size_t degree,
    int block_count) {
  if (block_count <= 1 || degree % static_cast<std::size_t>(block_count) != 0U ||
      !invariants.packed_rows.empty()) {
    return false;
  }
  const std::size_t points = degree / static_cast<std::size_t>(block_count);
  std::vector<std::uint8_t> seen(points, 0U);
  for (const auto &row : invariants.rows) {
    if (row.size() != degree) {
      return false;
    }
    std::size_t tuple = points;
    for (std::size_t col = 0U; col < degree; ++col) {
      const std::uint8_t value = row[col];
      if (value > 1U) {
        return false;
      }
      if (value != 0U && tuple == points) {
        tuple = points == 0U ? 0U : col % points;
      }
    }
    if (tuple == points) {
      continue;
    }
    for (std::size_t col = 0U; col < degree; ++col) {
      const std::uint8_t expected =
          static_cast<std::uint8_t>(col % points == tuple ? 1U : 0U);
      if (row[col] != expected) {
        return false;
      }
    }
    seen[tuple] = 1U;
  }
  return std::all_of(seen.begin(), seen.end(), [](std::uint8_t value) {
    return value != 0U;
  });
}

// The stop of a --desauto-unchecked run that would launch Leon.
inline constexpr const char *kDesautoNeedsCheckMessage = "desauto needs a checked helper";
inline constexpr int kDesautoNeedsCheckReturnCode = 75;

struct AutomorphismBackendFailure : public std::runtime_error {
  int return_code = 1;
  std::string desauto_cmd;
  std::string log_excerpt;
  std::string hint;

  AutomorphismBackendFailure(const std::string &message,
                         int rc,
                         std::string cmd,
                         std::string log,
                         std::string backend_hint)
      : std::runtime_error(message),
        return_code(rc),
        desauto_cmd(std::move(cmd)),
        log_excerpt(std::move(log)),
        hint(std::move(backend_hint)) {}
};

struct AutomorphismRunResult : LowWeightSearchTelemetry {
  bool ok = false;
  std::string message;
  int return_code = 0;
  std::string desauto_cmd;
  std::string log_excerpt;
  std::string hint;
  // The Desauto footprint at which the memory watchdog stopped it; 0 when it did not.
  std::uint64_t helper_memory_footprint_bytes = 0U;

  ExactText order;
  std::size_t generator_count = 0U;
  FlatGeneratorList generators;
  bool generators_truncated = false;
  // Known-subgroup seeding; -1 = seeding not requested.
  int known_subgroup_generators_supplied = -1;
  int known_subgroup_generators_used = -1;
  int known_subgroup_generators_dropped = -1;
  std::size_t rows_in = 0U;
  std::size_t rows_basis = 0U;
  std::size_t rows_v = 0U;
  std::size_t cols = 0U;
  std::uint64_t seed = 0U;
  bool timeline_collection_enabled = false;
  int tb = 1;
  bool add_b = false;
  bool add_b_to_checks = false;
  bool bitslice64 = false;
  int bitslice_min_cols = 0;
  bool adaptive_weight_trials = false;
  bool fixed_duration = false;
  bool ge_merge_at_end = false;
  std::uint64_t ge_worker_rows_held = 0U;
  std::uint64_t ge_worker_rows_stored = 0U;
  std::uint64_t ge_worker_rows_dropped = 0U;
  bool pair_scan_enabled = false;
  std::string pair_scan_reason;
  double pair_scan_gain = 0.0;
  double pair_scan_cost = 0.0;
  std::uint64_t pair_scan_weighed = 0U;
  std::uint64_t pair_scan_offered = 0U;
  std::int64_t pair_scan_stopped_at = -1;
  std::string pair_scan_stop_reason;
  // The memory preflight's plan for the pass: the width it was planned at and the bytes it charged (zero if none).
  std::size_t pair_scan_planned_columns = 0U;
  std::uint64_t pair_scan_planned_bytes = 0U;
  bool exhaustive_lazy_unpack = false;
  bool heuristic_merge_reserve = false;
  bool include_basis_rows = true;
  bool rank_aware_exit = false;
  bool adaptive = false;
  int requested_threads = 0;
  int effective_threads = 0;
  int parsed_threads = 0;
  int parsed_worker_thread_budget = 0;
  int trials = 0;
  int stab_trials = 0;
  int stab_target = 0;
  int unique_target = 0;
  int unique_target_weight = 0;
  double unique_target_reached_sec = -1.0;
  std::int64_t unique_target_reached_trials = 0;
  double saturation_target = 0.0;
  int saturation_min_hits = low_weight::kSaturationMinRowHits;
  double incomplete_estimate = -1.0;
  double coupon_estimate = -1.0;
  double missing_estimate = -1.0;
  std::uint64_t rows_below_min_hits = 0U;
  std::vector<std::pair<int, low_weight::ClassCounts>> saturation_classes;
  bool windowed_hits = false;
  double low_weight_timeout_sec = 0.0;
  int max_exhaustive_rows = 0;
  int max_vectors = 0;
  int low_weight_class_count = 0;
  std::int64_t low_weight_trials_done = 0;
  std::int64_t low_weight_batches_done = 0;
  int low_weight_stable_batches = 0;
  bool low_weight_stability_enabled = false;
  std::size_t low_weight_active_weight_count = 0U;
  std::string low_weight_stop_reason;
  std::string low_weight_stop_detail = "not-applicable";
  WeightCountHistogram occurrence_weight_counts;
  int occurrence_exact_to = 0;
  std::string lw_mode;
  std::string heuristic_ge_backend;
  int memory_budget_requested_mb = 0;
  int memory_budget_mb = 0;
  std::uint64_t memory_budget_bytes = 0U;
  bool memory_budget_defaulted = false;
  std::string memory_budget_source;
  bool basis_memory_preflight_checked = false;
  bool basis_memory_preflight_feasible = false;
  std::uint64_t basis_memory_bytes_estimate = 0U;
  bool exhaustive_preflight_checked = false;
  bool exhaustive_preflight_feasible = false;
  std::uint64_t exhaustive_memory_bytes_estimate = 0U;
  std::uint64_t exhaustive_memory_payload_serialization_bytes = 0U;
  std::uint64_t exhaustive_memory_result_transport_bytes = 0U;
  std::uint64_t exhaustive_memory_transport_peak_bytes = 0U;
  std::uint64_t exhaustive_state_count = 0U;
  std::string exhaustive_skipped_reason;
  bool heuristic_memory_preflight_checked = false;
  bool heuristic_memory_preflight_feasible = false;
  std::uint64_t heuristic_memory_bytes_estimate = 0U;
  std::uint64_t heuristic_memory_fixed_bytes = 0U;
  std::uint64_t heuristic_memory_per_retained_row_bytes = 0U;
  std::uint64_t heuristic_memory_payload_serialization_fixed_bytes = 0U;
  std::uint64_t heuristic_memory_result_transport_per_retained_row_bytes = 0U;
  std::size_t heuristic_memory_budget_row_capacity = 0U;
  std::size_t heuristic_memory_retained_row_capacity = 0U;
  int heuristic_memory_requested_workers = 0;
  int heuristic_memory_planned_workers = 0;
  std::string heuristic_memory_refusal_reason;
  bool block_augmentation_preflight_checked = false;
  bool block_augmentation_preflight_feasible = false;
  std::uint64_t block_augmentation_memory_bytes_estimate = 0U;
  std::uint64_t block_augmentation_b_matrix_bytes = 0U;
  std::string block_augmentation_refusal_reason;
  bool fallback_memory_preflight_checked = false;
  bool fallback_memory_preflight_feasible = false;
  std::uint64_t fallback_memory_bytes_estimate = 0U;
  std::uint64_t fallback_memory_live_matrix_bytes = 0U;
  std::uint64_t fallback_memory_low_weight_auxiliary_bytes = 0U;
  std::uint64_t fallback_memory_low_weight_runtime_auxiliary_bytes = 0U;
  std::uint64_t fallback_memory_result_class_copy_bytes = 0U;
  std::uint64_t fallback_memory_histogram_bytes = 0U;
  std::uint64_t fallback_memory_runtime_histogram_bytes = 0U;
  std::uint64_t fallback_memory_result_histogram_bytes = 0U;
  std::uint64_t fallback_memory_dense_rows = 0U;
  std::uint64_t fallback_memory_dense_bytes = 0U;
  std::uint64_t fallback_memory_payload_serialization_bytes = 0U;
  std::uint64_t fallback_memory_result_transport_bytes = 0U;
  std::uint64_t fallback_memory_transport_peak_bytes = 0U;
  std::uint64_t fallback_memory_core_live_bytes = 0U;
  std::uint64_t fallback_memory_core_native_blob_bytes = 0U;
  std::uint64_t fallback_memory_core_store_scratch_bytes = 0U;
  std::uint64_t fallback_memory_core_dump_scratch_bytes = 0U;
  std::uint64_t fallback_memory_core_result_phase_peak_bytes = 0U;
  std::uint64_t fallback_memory_core_dump_live_bytes = 0U;
  std::uint64_t fallback_memory_core_dump_phase_peak_bytes = 0U;
  std::uint64_t fallback_memory_core_phase_peak_bytes = 0U;
  std::uint64_t fallback_memory_backend_cayley_buffer_bytes = 0U;
  std::uint64_t fallback_memory_backend_cayley_phase_peak_bytes = 0U;
  std::uint64_t fallback_memory_post_core_surviving_input_bytes = 0U;
  std::uint64_t fallback_memory_post_core_result_state_bytes = 0U;
  std::uint64_t fallback_memory_post_core_json_text_bytes = 0U;
  std::uint64_t fallback_memory_post_core_phase_peak_bytes = 0U;
  std::uint64_t fallback_memory_binding_parsed_payload_bytes = 0U;
  std::uint64_t fallback_memory_binding_parse_phase_peak_bytes = 0U;
  std::uint64_t fallback_memory_binding_native_json_source_bytes = 0U;
  std::uint64_t fallback_memory_binding_python_json_source_bytes = 0U;
  bool fallback_memory_binding_json_sources_released_before_blob_copy = false;
  std::uint64_t fallback_memory_binding_native_blob_bytes = 0U;
  std::uint64_t fallback_memory_binding_python_blob_bytes = 0U;
  std::uint64_t fallback_memory_binding_copy_phase_peak_bytes = 0U;
  std::string fallback_memory_transport_route;
  std::string fallback_memory_winning_phase;
  std::string fallback_memory_refusal_reason;
  std::uint64_t fallback_memory_backend_live_bytes = 0U;
  std::uint64_t fallback_memory_backend_text_owner_bytes = 0U;
  std::uint64_t fallback_memory_backend_order_scratch_bytes = 0U;
  std::uint64_t fallback_memory_backend_order_text_bytes = 0U;
  std::uint64_t fallback_memory_backend_generator_outer_bytes = 0U;
  std::uint64_t fallback_memory_backend_generator_inner_bytes = 0U;
  std::uint64_t fallback_memory_backend_result_phase_peak_bytes = 0U;
  bool known_subgroup_schedule_preflight_checked = false;
  bool known_subgroup_schedule_preflight_feasible = false;
  std::uint64_t known_subgroup_schedule_memory_bytes_estimate = 0U;
  std::uint64_t known_subgroup_schedule_encoded_bytes = 0U;
  std::uint64_t known_subgroup_schedule_decoded_bytes = 0U;
  std::uint64_t known_subgroup_schedule_loader_scratch_bytes = 0U;
  std::uint64_t known_subgroup_schedule_row_count = 0U;
  std::uint64_t known_subgroup_schedule_outer_old_capacity_bytes = 0U;
  std::uint64_t known_subgroup_schedule_outer_new_capacity_bytes = 0U;
  std::uint64_t known_subgroup_schedule_outer_growth_transient_bytes = 0U;
  std::string known_subgroup_schedule_refusal_reason;
  bool known_subgroup_memory_preflight_checked = false;
  bool known_subgroup_memory_preflight_feasible = false;
  std::uint64_t known_subgroup_memory_bytes_estimate = 0U;
  std::uint64_t known_subgroup_memory_live_bytes = 0U;
  std::uint64_t known_subgroup_memory_schedule_bytes = 0U;
  std::uint64_t known_subgroup_memory_schedule_decode_phase_peak_bytes = 0U;
  std::uint64_t known_subgroup_memory_hash_table_entries = 0U;
  std::uint64_t known_subgroup_memory_hash_table_bytes = 0U;
  std::uint64_t known_subgroup_memory_row_action_bytes = 0U;
  std::uint64_t known_subgroup_memory_permuted_row_bytes = 0U;
  std::uint64_t known_subgroup_memory_output_buffer_bytes = 0U;
  std::uint64_t known_subgroup_memory_writer_phase_peak_bytes = 0U;
  std::uint64_t known_subgroup_memory_cayley_output_buffer_bytes = 0U;
  std::uint64_t known_subgroup_memory_cayley_phase_peak_bytes = 0U;
  std::uint64_t known_subgroup_memory_backend_result_phase_peak_bytes = 0U;
  std::string known_subgroup_memory_winning_phase;
  bool known_subgroup_streaming_writer = false;
  bool known_subgroup_backend_launch_attempted = false;
  std::string known_subgroup_memory_refusal_reason;
  bool backend_result_memory_preflight_checked = false;
  bool backend_result_memory_preflight_feasible = false;
  std::uint64_t backend_result_memory_budget_bytes = 0U;
  std::uint64_t backend_result_memory_live_bytes = 0U;
  std::uint64_t backend_result_file_bytes = 0U;
  std::uint64_t backend_result_text_owner_bytes = 0U;
  std::uint64_t backend_result_order_scratch_bytes = 0U;
  std::uint64_t backend_result_order_text_bytes = 0U;
  std::uint64_t backend_result_generator_count = 0U;
  std::uint64_t backend_result_retained_generator_count = 0U;
  std::uint64_t backend_result_generator_outer_bytes = 0U;
  std::uint64_t backend_result_generator_inner_bytes = 0U;
  std::uint64_t backend_result_generator_json_text_bytes = 0U;
  std::uint64_t backend_result_generator_python_graph_bytes = 0U;
  std::uint64_t backend_result_post_core_transport_base_bytes = 0U;
  std::uint64_t backend_result_binding_parse_base_bytes = 0U;
  std::uint64_t backend_result_binding_copy_base_bytes = 0U;
  std::uint64_t backend_result_order_phase_peak_bytes = 0U;
  std::uint64_t backend_result_generator_phase_peak_bytes = 0U;
  std::uint64_t backend_result_post_core_transport_phase_peak_bytes = 0U;
  std::uint64_t backend_result_binding_parse_phase_peak_bytes = 0U;
  std::uint64_t backend_result_binding_copy_phase_peak_bytes = 0U;
  std::uint64_t backend_result_parser_peak_bytes = 0U;
  std::uint64_t backend_result_memory_phase_peak_bytes = 0U;
  std::string backend_result_memory_refusal_reason;
  long long memory_guard_rows = 0;
  std::string backend;
  std::string backend_method;
  std::string method;
  double time_heuristic_sec = 0.0;
  double time_desauto_sec = 0.0;
  double time_backend_total_sec = 0.0;
  double time_backend_compute_sec = 0.0;
  double time_backend_io_write_sec = 0.0;
  double time_backend_io_read_sec = 0.0;
  double desauto_timeout_sec = 0.0;
  std::string desauto_mode = "code";
  int desauto_base_size = 0;
  int desauto_strong_gens = 0;
  int desauto_reduce_threshold = 0;
  int desauto_max_word_length = 0;
  double time_total_sec = 0.0;
  WeightCountHistogram weight_counts;
  WeightCountHistogram tb_weight_counts;
  bool profile_enabled = false;
  double peak_rss_mb = 0.0;
  std::string vectors_binary_blob;
  bool codeword_output_native_direct = false;
  std::string codeword_output_path;
  std::size_t codeword_output_rows = 0U;
  std::size_t codeword_output_bytes = 0U;
  std::size_t codeword_output_packed_row_bytes = 0U;
  std::string codeword_output_storage;
  std::string codeword_output_compression;
};

// ============================================================================
// §3. Memory Budget Enforcement & Binary Matrix I/O
// ============================================================================

static std::uint64_t peak_rss_bytes() {
  const auto rss_for = [](int who) -> std::uint64_t {
    struct rusage ru;
    if (getrusage(who, &ru) != 0 || ru.ru_maxrss <= 0) {
      return 0ULL;
    }
#ifdef __APPLE__
    return static_cast<std::uint64_t>(ru.ru_maxrss);
#else
    return static_cast<std::uint64_t>(ru.ru_maxrss) * 1024ULL;
#endif
  };
  return std::max(rss_for(RUSAGE_SELF), rss_for(RUSAGE_CHILDREN));
}

static double bytes_to_mb(std::uint64_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

static void enforce_memory_budget(std::uint64_t required_bytes,
                                  int budget_mb,
                                  const std::string &what) {
  if (budget_mb <= 0) {
    return;
  }
  const std::uint64_t budget_bytes =
      static_cast<std::uint64_t>(budget_mb) * 1024ULL * 1024ULL;
  if (required_bytes > budget_bytes) {
    std::ostringstream msg;
    msg << "memory budget exceeded for " << what << " (need ~"
        << std::llround(bytes_to_mb(required_bytes)) << " MB, budget "
        << budget_mb << " MB)";
    throw std::runtime_error(msg.str());
  }
}

template <class RowLike>
static int row_weight_hamming(const RowLike &row) {
  return byte_ops::lsb_popcount(row.data(), row.size());
}

static bool path_prefers_binary_matrix(const fs::path &path) {
  return path.extension() == ".bmat";
}

static std::size_t checked_binary_blob_capacity(std::size_t nrows,
                                                std::size_t words,
                                                std::size_t max_size) {
  if (words != 0U && nrows > std::numeric_limits<std::size_t>::max() / words) {
    throw std::length_error("binary matrix blob element-count overflow");
  }
  const std::size_t elements = nrows * words;
  constexpr std::size_t header_bytes = 32U;
  if (elements > (std::numeric_limits<std::size_t>::max() - header_bytes) /
                     sizeof(std::uint64_t)) {
    throw std::length_error("binary matrix blob byte-count overflow");
  }
  const std::size_t bytes = header_bytes + elements * sizeof(std::uint64_t);
  if (bytes > max_size) {
    throw std::length_error("binary matrix blob exceeds string max_size");
  }
  return bytes;
}

// Packed words of dense rows (column c is bit c % 64 of word c / 64) for a
// row-major word walk: each row is packed once, when its first word is read.
class DenseRowWords {
 public:
  DenseRowWords(const Matrix &M, std::size_t ncols)
      : M_(M), ncols_(ncols), words_(native_common::packed_word_count(ncols), 0ULL) {}

  std::uint64_t operator()(std::size_t i, std::size_t w) {
    if (i != row_) {
      const auto &row = M_[i];
      byte_pack::pack_byte_row(row.data(), std::min(row.size(), ncols_), ncols_, words_.data(),
                               byte_pack::BinaryBytePolicy::NonzeroIsOne);
      row_ = i;
    }
    return words_[w];
  }

 private:
  const Matrix &M_;
  std::size_t ncols_;
  std::vector<std::uint64_t> words_;
  std::size_t row_ = std::numeric_limits<std::size_t>::max();
};

static void write_binary_matrix_compact(const Matrix &M,
                                        const fs::path &path,
                                        std::size_t empty_ncols = 0U) {
  const std::size_t nrows = M.size();
  const std::size_t ncols =
      M.empty() && M.cols() == 0U ? empty_ncols : M.cols();
  const std::size_t words = native_common::packed_word_count(ncols);
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot write binary matrix file: " + path.string());
  }
  native_common::write_dense_bmat(
      [&out](const char *data, std::size_t size) { out.write(data, static_cast<std::streamsize>(size)); },
      nrows,
      ncols,
      words,
      DenseRowWords(M, ncols));
}

static std::string binary_matrix_blob_from_matrix(
    const Matrix &M,
    std::size_t empty_ncols = 0U) {
  const std::size_t nrows = M.size();
  const std::size_t ncols =
      M.empty() && M.cols() == 0U ? empty_ncols : M.cols();
  const std::size_t words = native_common::packed_word_count(ncols);
  std::string out;
  out.reserve(checked_binary_blob_capacity(nrows, words, out.max_size()));
  native_common::write_dense_bmat(
      [&out](const char *data, std::size_t size) { out.append(data, size); },
      nrows,
      ncols,
      words,
      DenseRowWords(M, ncols));
  return out;
}

static Matrix read_binary_matrix(
    const std::string &path,
    const native_common::DenseBinaryMatrixDimensions *known_dimensions =
        nullptr,
    bool require_nonempty = true) {
  return native_common::read_dense_binary_matrix_file<Matrix, Row>(
      path, require_nonempty, known_dimensions);
}

static void write_binary_matrix(const Matrix &M,
                                const fs::path &path,
                                std::size_t empty_ncols = 0U) {
  if (path_prefers_binary_matrix(path)) {
    write_binary_matrix_compact(M, path, empty_ncols);
    return;
  }
  const std::size_t ncols =
      M.empty() && M.cols() == 0U ? empty_ncols : M.cols();
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot write binary matrix file: " + path.string());
  }
  out << M.size() << " " << ncols << "\n";
  for (const auto &row : M) {
    for (std::size_t j = 0; j < ncols; ++j) {
      const int v = (j < row.size() && row[j]) ? 1 : 0;
      out << v;
      if (j + 1U < ncols) {
        out << " ";
      }
    }
    out << "\n";
  }
}

static void write_binary_matrix_packed(const std::vector<std::uint64_t> &packed_rows,
                                       std::size_t nrows,
                                       std::size_t ncols,
                                       std::size_t words,
                                       const fs::path &path) {
  if (path_prefers_binary_matrix(path)) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
      throw std::runtime_error("cannot write binary packed matrix file: " + path.string());
    }
    native_common::write_dense_bmat(
        [&out](const char *data, std::size_t size) {
          out.write(data, static_cast<std::streamsize>(size));
        },
        nrows,
        ncols,
        words,
        [&packed_rows, words](std::size_t i, std::size_t w) {
          return packed_rows[i * words + w];
        });
    return;
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot write binary packed matrix file: " + path.string());
  }
  out << nrows << " " << ncols << "\n";
  if (words == 0U || ncols == 0U || nrows == 0U) {
    return;
  }
  std::vector<std::uint8_t> bits(ncols);
  for (std::size_t i = 0; i < nrows; ++i) {
    byte_pack::unpack_row(packed_rows.data() + i * words, ncols, bits.data());
    for (std::size_t j = 0; j < ncols; ++j) {
      out << static_cast<int>(bits[j]);
      if (j + 1U < ncols) {
        out << " ";
      }
    }
    out << "\n";
  }
}

static std::string binary_matrix_blob_from_packed(const std::vector<std::uint64_t> &packed_rows,
                                                  std::size_t nrows,
                                                  std::size_t ncols,
                                                  std::size_t words) {
  const std::size_t expected_words =
      native_common::packed_word_count(ncols);
  if (words != expected_words) {
    throw std::invalid_argument("packed binary matrix word stride does not match its column count");
  }
  std::string out;
  const std::size_t blob_capacity =
      checked_binary_blob_capacity(nrows, words, out.max_size());
  const std::size_t packed_elements =
      (blob_capacity - 32U) / sizeof(std::uint64_t);
  if (packed_elements > packed_rows.size()) {
    throw std::invalid_argument("packed binary matrix payload is shorter than its dimensions");
  }
  out.reserve(blob_capacity);
  native_common::write_dense_bmat(
      [&out](const char *data, std::size_t size) { out.append(data, size); },
      nrows,
      ncols,
      words,
      [&packed_rows, words](std::size_t i, std::size_t w) {
        return packed_rows[i * words + w];
      });
  return out;
}

#include "../low_weight/random_ge_low_weight.inc.hpp"

// ============================================================================
// §4. Cayley Format Serialization & Desauto Output Parsing
// ============================================================================

class CayleyOutputBuffer {
 public:
  explicit CayleyOutputBuffer(std::ofstream &out)
      : out_(out), storage_(std::make_unique<char[]>(
                       kCayleyOutputBufferBytes)) {}

  void put(char ch) {
    if (used_ == kCayleyOutputBufferBytes) {
      flush();
    }
    storage_[used_++] = ch;
  }

  void append(const std::string &text) {
    std::size_t offset = 0U;
    while (offset < text.size()) {
      if (used_ == kCayleyOutputBufferBytes) {
        flush();
      }
      const std::size_t count = std::min(
          text.size() - offset, kCayleyOutputBufferBytes - used_);
      std::memcpy(storage_.get() + used_, text.data() + offset, count);
      used_ += count;
      offset += count;
    }
  }

  void finish() {
    flush();
    // Push the stream's own buffer out too, so a full disk is seen here.
    errno = 0;
    out_.flush();
    if (!out_ && error_ == 0) {
      error_ = errno;
    }
    if (!out_) {
      // The OS reason (a full disk, a file size limit) tells the caller whether a retry can help.
      throw std::runtime_error(std::string("failed while writing Cayley matrix: ") +
                               (error_ != 0 ? std::strerror(error_) : "stream error"));
    }
  }

 private:
  void flush() {
    if (used_ == 0U) {
      return;
    }
    errno = 0;
    out_.write(storage_.get(), static_cast<std::streamsize>(used_));
    if (!out_ && error_ == 0) {
      error_ = errno;
    }
    used_ = 0U;
  }

  std::ofstream &out_;
  int error_ = 0;
  std::unique_ptr<char[]> storage_;
  std::size_t used_ = 0U;
};

// With `marked`, every row gains Leon's mark coordinate (see
// leon_marks_block_rows), zero in the rows of `M`. `block_rows`, when given,
// then drops the block rows --add-b appended to `M` and adds every block row
// once, marked; without `marked` it appends the backend copies that
// for_each_backend_block_row lists.
static void write_cayley_matrix(const Matrix &M,
                                std::size_t ncols,
                                const std::string &var_name,
                                const fs::path &file_path,
                                bool marked = false,
                                const WeightResult *block_rows = nullptr) {
  // Keep the stream's own buffer: an unbuffered libc++ filebuf turns every
  // 64 KiB block write into one syscall per byte (measured 25 s for 22 MiB
  // on macOS), which dominated large invariant feeds.
  std::ofstream out(file_path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot write matrix file: " + file_path.string());
  }
  CayleyOutputBuffer buf(out);
  buf.append("LIBRARY ");
  buf.append(var_name);
  buf.append(";\n");
  buf.append(var_name);
  const std::size_t points = block_rows == nullptr ? 0U : block_rows->block_rows_in_vectors.size();
  const bool marked_blocks = marked && block_rows != nullptr;
  // --add-b appended each block row outside the invariant rows to `M` once.
  const std::size_t kept_rows =
      M.size() - (marked_blocks ? static_cast<std::size_t>(std::count(block_rows->block_rows_in_vectors.begin(),
                                                                       block_rows->block_rows_in_vectors.end(),
                                                                       std::uint8_t{0}))
                                : 0U);
  const std::size_t extra_rows =
      block_rows == nullptr ? 0U : (marked ? points : backend_block_row_count(*block_rows));
  const std::size_t total_rows = kept_rows + extra_rows;
  const std::size_t width = ncols + (marked ? 1U : 0U);
  buf.append(" = seq( 2, ");
  buf.append(std::to_string(total_rows));
  buf.append(", ");
  buf.append(std::to_string(width));
  buf.append(", seq(\n");
  std::size_t written = 0U;
  const auto end_row = [&]() {
    if (++written < total_rows) {
      buf.append(",\n");
    } else {
      buf.put('\n');
    }
  };
  for (std::size_t i = 0; i < M.size(); ++i) {
    const auto &row = M[i];
    if (marked_blocks && leon_row_is_appended_block_row(*block_rows, row)) {
      continue;
    }
    const std::size_t lim = std::min<std::size_t>(ncols, row.size());
    for (std::size_t j = 0; j < lim; ++j) {
      buf.put(row[j] ? '1' : '0');
      if (j + 1U < width) {
        buf.put(',');
      }
    }
    for (std::size_t j = lim; j < width; ++j) {
      buf.put('0');
      if (j + 1U < width) {
        buf.put(',');
      }
    }
    end_row();
  }
  if (marked_blocks) {
    for (std::size_t block = 0U; block < points; ++block) {
      for (std::size_t j = 0; j < ncols; ++j) {
        buf.put(j % points == block ? '1' : '0');
        buf.put(',');
      }
      buf.put('1');
      end_row();
    }
  } else if (block_rows != nullptr) {
    for_each_backend_block_row(*block_rows, [&](std::size_t block) {
      for (std::size_t j = 0; j < ncols; ++j) {
        buf.put(j % points == block ? '1' : '0');
        if (j + 1U < ncols) {
          buf.put(',');
        }
      }
      end_row();
    });
  }
  buf.append("));\nFINISH;\n");
  buf.finish();
}

static void write_cayley_matrix_packed(const std::vector<std::uint64_t> &packed_rows,
                                       std::size_t nrows,
                                       std::size_t ncols,
                                       std::size_t words,
                                       const std::string &var_name,
                                       const fs::path &file_path) {
  std::ofstream out(file_path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot write packed matrix file: " + file_path.string());
  }
  CayleyOutputBuffer buf(out);
  buf.append("LIBRARY ");
  buf.append(var_name);
  buf.append(";\n");
  buf.append(var_name);
  buf.append(" = seq( 2, ");
  buf.append(std::to_string(nrows));
  buf.append(", ");
  buf.append(std::to_string(ncols));
  buf.append(", seq(\n");
  std::vector<std::uint8_t> bits(ncols, 0U);
  for (std::size_t i = 0; i < nrows; ++i) {
    if (words > 0U) {
      byte_pack::unpack_row(packed_rows.data() + i * words, ncols, bits.data());
    }
    for (std::size_t j = 0; j < ncols; ++j) {
      buf.put(bits[j] != 0U ? '1' : '0');
      if (j + 1U < ncols) {
        buf.put(',');
      }
    }
    if (i + 1U < nrows) {
      buf.append(",\n");
    } else {
      buf.put('\n');
    }
  }
  buf.append("));\nFINISH;\n");
  buf.finish();
}

// Write the invariant matrix for `desauto -matrix` (Stab(V)), returning
// `(total_rows, mark_cols)`. Every row written is distinct so the action on
// the columns is faithful and `.forder` equals |Stab(V)|. For `tb > 1` with
// `--add-b`, block rows are separated from `V` by `mark_cols` trailing mark
// columns whose column weights in the written matrix are pairwise distinct and
// distinct from every data column's weight, so every matrix automorphism fixes
// each mark column individually.
static std::pair<std::size_t, std::size_t> write_cayley_matrix_mode_v(
    const WeightResult &lw,
    std::size_t ncols,
    const std::string &var_name,
    const fs::path &file_path) {
  static constexpr std::size_t kLeonMaxMatrixDegree = (std::size_t{1} << 30);
  if (lw.block_rows_in_vectors.empty()) {
    const bool packed = lw.rows.empty() && !lw.packed_rows.empty() && lw.packed_words > 0U;
    const std::size_t total_rows =
        packed ? packed_row_count(lw.packed_rows.size(), lw.packed_words) : lw.rows.size();
    if (total_rows == 0U) {
      throw std::runtime_error("desauto -matrix requires at least one invariant row");
    }
    if (total_rows > kLeonMaxMatrixDegree || ncols > kLeonMaxMatrixDegree - total_rows) {
      throw std::invalid_argument(
          "desauto_mode='matrix' degree (" + std::to_string(total_rows + ncols) +
          ") exceeds Leon's 32-bit matrix degree bound (" + std::to_string(kLeonMaxMatrixDegree) + ")");
    }
    if (packed) {
      write_cayley_matrix_packed(lw.packed_rows, total_rows, lw.packed_ncols, lw.packed_words, var_name, file_path);
    } else {
      write_cayley_matrix(lw.rows, ncols, var_name, file_path, false, nullptr);
    }
    return {total_rows, 0U};
  }

  const std::size_t points = lw.block_rows_in_vectors.size();
  std::size_t kept_rows = 0U;
  std::vector<std::size_t> col_ones(ncols, 0U);
  for (std::size_t i = 0U; i < lw.rows.size(); ++i) {
    const auto &row = lw.rows[i];
    if (leon_row_is_appended_block_row(lw, row)) {
      continue;
    }
    ++kept_rows;
    const std::size_t lim = std::min<std::size_t>(ncols, row.size());
    for (std::size_t c = 0U; c < lim; ++c) {
      if (row[c] != 0U) {
        ++col_ones[c];
      }
    }
  }
  bool collides = false;
  for (std::size_t c = 0U; c < ncols; ++c) {
    if (col_ones[c] + 1U == points) {
      collides = true;
      break;
    }
  }
  // When no data column has weight `points`, a single mark column equal to 1
  // on the `points` block rows has unique column weight `points`. When some
  // data column collides with `points`, 4 mark columns and 7 distinct gadget
  // rows (`{14, 13, 12, 10, 8, 5, 2}` on the mark columns, 0 on data columns;
  // data rows carry `1111` and block rows `0000`) give column weights
  // `kept_rows + {5, 4, 3, 2}` strictly above every data column's weight
  // `col_ones[c] + 1 <= kept_rows + 1`, while keeping all rows distinct.
  const std::size_t mark_cols = collides ? 4U : 1U;
  const std::size_t gadget_rows = collides ? 7U : 0U;
  const std::size_t total_rows = kept_rows + points + gadget_rows;
  const std::size_t width = ncols + mark_cols;
  if (total_rows > kLeonMaxMatrixDegree || width > kLeonMaxMatrixDegree - total_rows) {
    throw std::invalid_argument(
        "desauto_mode='matrix' degree (" + std::to_string(total_rows + width) +
        ") exceeds Leon's 32-bit matrix degree bound (" + std::to_string(kLeonMaxMatrixDegree) + ")");
  }

  std::ofstream out(file_path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot write matrix file: " + file_path.string());
  }
  CayleyOutputBuffer buf(out);
  buf.append("LIBRARY ");
  buf.append(var_name);
  buf.append(";\n");
  buf.append(var_name);
  buf.append(" = seq( 2, ");
  buf.append(std::to_string(total_rows));
  buf.append(", ");
  buf.append(std::to_string(width));
  buf.append(", seq(\n");
  std::size_t written = 0U;
  const auto end_row = [&]() {
    if (++written < total_rows) {
      buf.append(",\n");
    } else {
      buf.put('\n');
    }
  };
  for (std::size_t i = 0U; i < lw.rows.size(); ++i) {
    const auto &row = lw.rows[i];
    if (leon_row_is_appended_block_row(lw, row)) {
      continue;
    }
    const std::size_t lim = std::min<std::size_t>(ncols, row.size());
    for (std::size_t j = 0U; j < lim; ++j) {
      buf.put(row[j] ? '1' : '0');
      buf.put(',');
    }
    for (std::size_t j = lim; j < ncols; ++j) {
      buf.put('0');
      buf.put(',');
    }
    for (std::size_t m = 0U; m < mark_cols; ++m) {
      buf.put(collides ? '1' : '0');
      if (m + 1U < mark_cols) {
        buf.put(',');
      }
    }
    end_row();
  }
  for (std::size_t block = 0U; block < points; ++block) {
    for (std::size_t j = 0U; j < ncols; ++j) {
      buf.put(j % points == block ? '1' : '0');
      buf.put(',');
    }
    for (std::size_t m = 0U; m < mark_cols; ++m) {
      buf.put(collides ? '0' : '1');
      if (m + 1U < mark_cols) {
        buf.put(',');
      }
    }
    end_row();
  }
  if (collides) {
    static constexpr unsigned kGadgetPatterns[7][4] = {
        {1U, 1U, 1U, 0U},
        {1U, 1U, 0U, 1U},
        {1U, 1U, 0U, 0U},
        {1U, 0U, 1U, 0U},
        {1U, 0U, 0U, 0U},
        {0U, 1U, 0U, 1U},
        {0U, 0U, 1U, 0U},
    };
    for (const auto &pat : kGadgetPatterns) {
      for (std::size_t j = 0U; j < ncols; ++j) {
        buf.put('0');
        buf.put(',');
      }
      for (std::size_t m = 0U; m < 4U; ++m) {
        buf.put(pat[m] != 0U ? '1' : '0');
        if (m + 1U < 4U) {
          buf.put(',');
        }
      }
      end_row();
    }
  }
  buf.append("));\nFINISH;\n");
  buf.finish();
  return {total_rows, mark_cols};
}

struct BackendResultTransportContext {
  bool full_json_transport = false;
  bool binding_copy = false;
  std::uint64_t post_core_base_bytes = 0U;
  std::uint64_t binding_parse_base_bytes = 0U;
  std::uint64_t binding_copy_base_bytes = 0U;
};

// Price the result route that survives the backend parser independently of
// the low-weight producer. The fallback-basis lane already publishes an exact
// baseline, while ordinary external/exhaustive/random lanes derive the same
// three disjoint phases here. CLI JSON is streamed and therefore deliberately
// has no full-JSON or Python-graph phase.
static BackendResultTransportContext backend_result_transport_context(
    const Config &cfg,
    const AutomorphismRunResult &result,
    const Matrix &input_rows,
    const Matrix *external_input_rows,
    std::size_t cols) {
  BackendResultTransportContext context;
  if (!cfg.binding_transport) {
    return context;
  }
  context.full_json_transport = true;
  context.binding_copy = cfg.capture_vectors_for_binding;
  if (result.fallback_memory_preflight_checked) {
    context.post_core_base_bytes =
        result.fallback_memory_post_core_phase_peak_bytes;
    context.binding_parse_base_bytes =
        result.fallback_memory_binding_parse_phase_peak_bytes;
    context.binding_copy_base_bytes =
        result.fallback_memory_binding_copy_phase_peak_bytes;
    return context;
  }

  const std::uint64_t reported_class_count = saturating_sum_bytes({
      static_cast<std::uint64_t>(result.weight_counts.size()),
      static_cast<std::uint64_t>(result.tb_weight_counts.size()),
      static_cast<std::uint64_t>(result.retained_weight_classes.size()),
      static_cast<std::uint64_t>(
          result.rank_supporting_weight_classes.size()),
  });
  const std::uint64_t timeline_samples = saturating_mul_bytes(
      static_cast<std::uint64_t>(result.search_timelines.size()),
      kTimelinePayloadSampleCount);
  const std::uint64_t json_text_bytes = result_payload_json_text_bytes(
      reported_class_count, timeline_samples);
  const std::uint64_t parsed_payload_bytes =
      result_payload_serialization_bytes(
          reported_class_count, timeline_samples);
  const std::uint64_t result_state_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          static_cast<std::uint64_t>(result.weight_counts.capacity()),
          static_cast<std::uint64_t>(sizeof(std::size_t))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(result.tb_weight_counts.capacity()),
          static_cast<std::uint64_t>(sizeof(std::size_t))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              result.retained_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              result.rank_supporting_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(result.search_timelines.capacity()),
          static_cast<std::uint64_t>(
              sizeof(low_weight::BoundedSearchTimeline))),
  });
  const std::uint64_t surviving_input_bytes = saturating_add_bytes(
      static_cast<std::uint64_t>(input_rows.capacity_bytes()),
      external_input_rows == nullptr
          ? 0ULL
          : static_cast<std::uint64_t>(
                external_input_rows->capacity_bytes()));
  const std::uint64_t words = static_cast<std::uint64_t>(
      native_common::packed_word_count(cols));
  const std::uint64_t native_blob_bytes = cfg.capture_vectors_for_binding
      ? captured_binary_blob_bytes(
            static_cast<std::uint64_t>(result.rows_v), words)
      : 0U;

  // execute() owns the caller's decoded input, result state, optional native
  // blob, ostringstream storage and payload.str() simultaneously.
  context.post_core_base_bytes = saturating_sum_bytes({
      surviving_input_bytes,
      result_state_bytes,
      native_blob_bytes,
      saturating_mul_bytes(2U, json_text_bytes),
  });
  // json.loads owns both JSON sources, its parsed base graph, and the native
  // blob. Generator list/int nodes are added after the backend count pass.
  context.binding_parse_base_bytes = saturating_sum_bytes({
      native_blob_bytes,
      saturating_mul_bytes(2U, json_text_bytes),
      parsed_payload_bytes,
  });
  // The JSON sources are released before a captured blob is copied. A route
  // without capture has no later copy phase.
  context.binding_copy_base_bytes = cfg.capture_vectors_for_binding
      ? saturating_sum_bytes({
            parsed_payload_bytes,
            saturating_mul_bytes(2U, native_blob_bytes),
        })
      : 0U;
  return context;
}

static ParsedAut parse_desauto_text(
    std::string_view text,
    std::uint64_t file_bytes,
    int max_json_generators,
    std::uint64_t live_bytes,
    std::uint64_t memory_budget_bytes,
    const BackendResultTransportContext &transport_context,
    BackendResultMemoryTelemetry &telemetry) {
  static constexpr std::string_view kOrderMarker = ".forder:";
  const std::size_t order_pos = text.find(kOrderMarker);
  if (order_pos == std::string_view::npos) {
    throw std::runtime_error("cannot parse order in desauto output");
  }
  std::size_t order_start = order_pos + kOrderMarker.size();
  const std::size_t order_end = text.find(';', order_start);
  if (order_end == std::string_view::npos) {
    throw std::runtime_error("malformed .forder field");
  }
  while (order_start < order_end &&
         std::isspace(static_cast<unsigned char>(text[order_start]))) {
    ++order_start;
  }
  std::size_t trimmed_order_end = order_end;
  while (trimmed_order_end > order_start &&
         std::isspace(
             static_cast<unsigned char>(text[trimmed_order_end - 1U]))) {
    --trimmed_order_end;
  }
  const std::string_view order_expr = text.substr(
      order_start, trimmed_order_end - order_start);
  const std::uint64_t order_digit_bound =
      big_integer::order_expression_digit_bound(order_expr);
  const std::uint64_t bigint_limb_bytes = saturating_mul_bytes(
      saturating_add_bytes(order_digit_bound, 8U) / 9U,
      static_cast<std::uint64_t>(sizeof(std::uint32_t)));
  telemetry.order_scratch_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          4U, static_cast<std::uint64_t>(order_expr.size())),
      saturating_mul_bytes(6U, bigint_limb_bytes),
      saturating_mul_bytes(2U, order_digit_bound),
      4096U,
  });
  telemetry.order_phase_peak_bytes = saturating_sum_bytes({
      live_bytes, file_bytes, telemetry.order_scratch_bytes,
  });

  static constexpr std::string_view kGeneratorsMarker = "generators:";
  const std::size_t marker_pos = text.find(kGeneratorsMarker);
  const std::size_t generator_scan_start =
      marker_pos == std::string_view::npos ? 0U : marker_pos;
  const std::uint64_t retain_limit = max_json_generators < 0
      ? std::numeric_limits<std::uint64_t>::max()
      : static_cast<std::uint64_t>(
            std::max(0, max_json_generators));
  std::uint64_t generator_count = 0U;
  std::uint64_t retained_count = 0U;
  std::uint64_t retained_values = 0U;
  std::uint64_t retained_json_body_bytes = 0U;
  std::size_t slash = text.find('/', generator_scan_start);
  while (slash != std::string_view::npos) {
    const std::size_t close = text.find('/', slash + 1U);
    if (close == std::string_view::npos) {
      throw std::runtime_error(
          "unterminated generator in desauto output");
    }
    std::size_t value_count = 0U;
    if (!permutation::scan_slash_permutation(
            text, slash + 1U, close, value_count)) {
      throw std::runtime_error(
          "invalid generator in desauto output");
    }
    generator_count = saturating_add_bytes(generator_count, 1U);
    if (generator_count <= retain_limit) {
      retained_count = saturating_add_bytes(retained_count, 1U);
      retained_values = saturating_add_bytes(
          retained_values, static_cast<std::uint64_t>(value_count));
      retained_json_body_bytes = saturating_add_bytes(
          retained_json_body_bytes,
          saturating_add_bytes(
              static_cast<std::uint64_t>(close - slash - 1U), 2U));
    }
    slash = text.find('/', close + 1U);
  }
  telemetry.generator_count = generator_count;
  telemetry.retained_generator_count = retained_count;
  telemetry.generator_outer_bytes = retained_count == 0U
      ? 0U
      : saturating_mul_bytes(
            saturating_add_bytes(retained_count, 1U),
            static_cast<std::uint64_t>(sizeof(std::size_t)));
  telemetry.generator_inner_bytes = saturating_mul_bytes(
      retained_values, static_cast<std::uint64_t>(sizeof(int)));
  telemetry.generator_json_text_bytes = retained_count == 0U
      ? 0U
      : saturating_sum_bytes({
            retained_json_body_bytes,
            2U,
            retained_count - 1U,
        });
  telemetry.generator_python_graph_bytes = saturating_sum_bytes({
      saturating_mul_bytes(retained_count, kParsedPayloadEntryBytes),
      saturating_mul_bytes(retained_values, 64U),
  });
  telemetry.order_text_bytes = order_digit_bound;
  telemetry.generator_phase_peak_bytes = saturating_sum_bytes({
      live_bytes,
      file_bytes,
      order_digit_bound,
      telemetry.generator_outer_bytes,
      telemetry.generator_inner_bytes,
  });
  telemetry.parser_peak_bytes = std::max(
      telemetry.order_phase_peak_bytes,
      telemetry.generator_phase_peak_bytes);
  telemetry.peak_bytes = telemetry.parser_peak_bytes;
  if (generator_count == std::numeric_limits<std::uint64_t>::max() ||
      generator_count > static_cast<std::uint64_t>(
                            std::numeric_limits<std::size_t>::max()) ||
      retained_count > static_cast<std::uint64_t>(
                           std::numeric_limits<std::size_t>::max()) ||
      retained_values > static_cast<std::uint64_t>(
                            std::numeric_limits<std::size_t>::max()) ||
      (retained_count != 0U &&
       retained_count == static_cast<std::uint64_t>(
                             std::numeric_limits<std::size_t>::max())) ||
      telemetry.peak_bytes == std::numeric_limits<std::uint64_t>::max() ||
      telemetry.peak_bytes > memory_budget_bytes) {
    telemetry.refusal_reason =
        generator_count == std::numeric_limits<std::uint64_t>::max() ||
                generator_count > static_cast<std::uint64_t>(
                                      std::numeric_limits<std::size_t>::max()) ||
                retained_count > static_cast<std::uint64_t>(
                                     std::numeric_limits<std::size_t>::max()) ||
                retained_values > static_cast<std::uint64_t>(
                                      std::numeric_limits<std::size_t>::max()) ||
                (retained_count != 0U &&
                 retained_count == static_cast<std::uint64_t>(
                                       std::numeric_limits<std::size_t>::max())) ||
                telemetry.peak_bytes ==
                    std::numeric_limits<std::uint64_t>::max()
            ? "address-space-unrepresentable"
            : "memory-budget";
    throw std::runtime_error(
        "desauto result refused by memory preflight");
  }

  ParsedAut out;
  {
    const BigInt parsed_order = big_integer::parse_order_expression(order_expr);
    const std::size_t exact_order_text_size = parsed_order.decimal_size();
    telemetry.order_text_bytes =
        static_cast<std::uint64_t>(exact_order_text_size);
    telemetry.generator_phase_peak_bytes = saturating_sum_bytes({
        live_bytes,
        file_bytes,
        telemetry.order_text_bytes,
        telemetry.generator_outer_bytes,
        telemetry.generator_inner_bytes,
    });
    telemetry.parser_peak_bytes = std::max(
        telemetry.order_phase_peak_bytes,
        telemetry.generator_phase_peak_bytes);
    if (transport_context.full_json_transport) {
      const std::uint64_t generator_storage_bytes = saturating_add_bytes(
          telemetry.generator_outer_bytes,
          telemetry.generator_inner_bytes);
      telemetry.post_core_transport_phase_peak_bytes =
          saturating_sum_bytes({
              transport_context.post_core_base_bytes,
              telemetry.order_text_bytes,
              generator_storage_bytes,
              saturating_mul_bytes(
                  2U, telemetry.generator_json_text_bytes),
          });
      telemetry.binding_parse_phase_peak_bytes = saturating_sum_bytes({
          transport_context.binding_parse_base_bytes,
          saturating_mul_bytes(
              2U, telemetry.generator_json_text_bytes),
          telemetry.generator_python_graph_bytes,
      });
      telemetry.binding_copy_phase_peak_bytes =
          transport_context.binding_copy
          ? saturating_add_bytes(
                transport_context.binding_copy_base_bytes,
                telemetry.generator_python_graph_bytes)
          : 0U;
    }
    telemetry.peak_bytes = std::max({
        telemetry.parser_peak_bytes,
        telemetry.post_core_transport_phase_peak_bytes,
        telemetry.binding_parse_phase_peak_bytes,
        telemetry.binding_copy_phase_peak_bytes,
    });
    if (telemetry.peak_bytes == std::numeric_limits<std::uint64_t>::max() ||
        telemetry.peak_bytes > memory_budget_bytes) {
      telemetry.refusal_reason =
          telemetry.peak_bytes == std::numeric_limits<std::uint64_t>::max()
          ? "address-space-unrepresentable"
          : "memory-budget";
      throw std::runtime_error(
          "desauto result refused by memory preflight");
    }
    out.order_text = to_exact_text(parsed_order);
  }

  out.generator_count = static_cast<std::size_t>(generator_count);
  out.generators = FlatGeneratorList::allocate(
      static_cast<std::size_t>(retained_count),
      static_cast<std::size_t>(retained_values));
  std::uint64_t decoded_count = 0U;
  std::size_t decoded_value_offset = 0U;
  slash = text.find('/', generator_scan_start);
  while (slash != std::string_view::npos && decoded_count < retained_count) {
    const std::size_t close = text.find('/', slash + 1U);
    if (close == std::string_view::npos) {
      throw std::runtime_error(
          "desauto output changed during generator decode");
    }
    const std::size_t decoded_index =
        static_cast<std::size_t>(decoded_count);
    out.generators.set_offset(decoded_index, decoded_value_offset);
    std::size_t value_count = 0U;
    if (!permutation::parse_slash_permutation(
            text, slash + 1U, close,
            out.generators.mutable_values(decoded_value_offset),
            static_cast<std::size_t>(retained_values) - decoded_value_offset,
            value_count)) {
      throw std::runtime_error(
          "desauto output changed during generator decode");
    }
    decoded_value_offset += value_count;
    ++decoded_count;
    slash = text.find('/', close + 1U);
  }
  if (retained_count != 0U) {
    out.generators.set_offset(
        static_cast<std::size_t>(retained_count), decoded_value_offset);
  }
  if (decoded_count != retained_count ||
      decoded_value_offset != static_cast<std::size_t>(retained_values)) {
    telemetry.refusal_reason = "source-changed";
    throw std::runtime_error(
        "desauto output changed during generator decode");
  }
  telemetry.feasible = true;
  return out;
}

static ParsedAut parse_desauto_file(
    const fs::path &file_path,
    int max_json_generators,
    std::uint64_t live_bytes,
    std::uint64_t memory_budget_bytes,
    const BackendResultTransportContext &transport_context,
    BackendResultMemoryTelemetry &telemetry) {
  telemetry.checked = true;
  telemetry.budget_bytes = memory_budget_bytes;
  telemetry.live_bytes = live_bytes;
  telemetry.post_core_transport_base_bytes =
      transport_context.post_core_base_bytes;
  telemetry.binding_parse_base_bytes =
      transport_context.binding_parse_base_bytes;
  telemetry.binding_copy_base_bytes =
      transport_context.binding_copy_base_bytes;

  const int fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    telemetry.refusal_reason = "file-open";
    throw std::runtime_error(
        "cannot open desauto output file: " + file_path.string());
  }
  struct FileDescriptorGuard {
    int fd = -1;
    ~FileDescriptorGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } fd_guard{fd};

  struct stat stat_buffer {};
  if (::fstat(fd, &stat_buffer) != 0 || stat_buffer.st_size < 0) {
    telemetry.refusal_reason = "file-stat";
    throw std::runtime_error(
        "cannot stat desauto output file: " + file_path.string());
  }
  const std::uint64_t file_bytes =
      static_cast<std::uint64_t>(stat_buffer.st_size);
  telemetry.file_bytes = file_bytes;
  telemetry.text_owner_bytes = file_bytes;
  // One exact native byte owner is filled directly by read(2). There is no
  // ostringstream, payload copy, getline buffer, or second full-file string.
  telemetry.peak_bytes = saturating_add_bytes(live_bytes, file_bytes);
  if (file_bytes > static_cast<std::uint64_t>(
                       std::numeric_limits<std::size_t>::max()) ||
      telemetry.peak_bytes == std::numeric_limits<std::uint64_t>::max() ||
      memory_budget_bytes == 0U ||
      telemetry.peak_bytes > memory_budget_bytes) {
    telemetry.refusal_reason =
        file_bytes > static_cast<std::uint64_t>(
                         std::numeric_limits<std::size_t>::max()) ||
                telemetry.peak_bytes ==
                    std::numeric_limits<std::uint64_t>::max()
            ? "address-space-unrepresentable"
            : "memory-budget";
    throw std::runtime_error(
        "desauto result refused by memory preflight");
  }

  const std::size_t text_size = static_cast<std::size_t>(file_bytes);
  // An empty backend result has no byte owner at all.  string_view still
  // requires a valid pointer on some library implementations, so its
  // zero-length view uses static storage rather than a hidden heap sentinel.
  static char kEmptyText = '\0';
  std::unique_ptr<char[]> text_owner;
  if (text_size != 0U) {
    text_owner = std::unique_ptr<char[]>(new char[text_size]);
  }
  char *const text_data = text_size == 0U ? &kEmptyText : text_owner.get();
  std::size_t offset = 0U;
  while (offset < text_size) {
    const std::size_t read_count = std::min(
        text_size - offset,
        static_cast<std::size_t>(
            std::numeric_limits<ssize_t>::max()));
    const ssize_t got = ::read(
        fd, text_data + offset, read_count);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      telemetry.refusal_reason = "file-read";
      throw std::runtime_error(
          "cannot read desauto output file: " + file_path.string());
    }
    if (got == 0) {
      telemetry.refusal_reason = "file-changed";
      throw std::runtime_error(
          "desauto output file changed while being read");
    }
    offset += static_cast<std::size_t>(got);
  }
  char extra = 0;
  ssize_t extra_read = -1;
  do {
    extra_read = ::read(fd, &extra, 1U);
  } while (extra_read < 0 && errno == EINTR);
  if (extra_read != 0) {
    telemetry.refusal_reason = "file-changed";
    throw std::runtime_error(
        "desauto output file changed while being read");
  }
  const std::string_view text(text_data, text_size);
  return parse_desauto_text(
      text,
      file_bytes,
      max_json_generators,
      live_bytes,
      memory_budget_bytes,
      transport_context,
      telemetry);
}

// Drop Leon's mark coordinate (index n, see leon_marks_block_rows) from each
// retained generator in place. leon_marks_block_rows admits the mark only when
// every automorphism fixes it; the check guards that argument.
static void strip_leon_mark(FlatGeneratorList &generators, std::size_t n) {
  std::size_t offset = 0U;
  for (std::size_t index = 0U; index < generators.size(); ++index) {
    const IntRowView images = generators[index];
    if (images.size() != n + 1U || static_cast<std::size_t>(images[n]) != n) {
      throw std::runtime_error("desauto output moved the block-row mark");
    }
    int *const out = generators.mutable_values(offset);
    for (std::size_t c = 0U; c < n; ++c) {
      out[c] = images[c];
    }
    generators.set_offset(index, offset);
    offset += n;
  }
  if (!generators.empty()) {
    generators.set_offset(generators.size(), offset);
  }
}

// Extract 0-based column images on `0..n-1` from `desauto -matrix` output,
// where points `0..total_rows-1` are rows, `total_rows..total_rows+n-1` are
// columns, and `total_rows+n..total_rows+n+mark_cols-1` are fixed mark columns.
static void strip_leon_matrix_rows_and_mark(FlatGeneratorList &generators,
                                            std::size_t total_rows,
                                            std::size_t n,
                                            std::size_t mark_cols) {
  const std::size_t full_degree = total_rows + n + mark_cols;
  std::size_t offset = 0U;
  for (std::size_t index = 0U; index < generators.size(); ++index) {
    const IntRowView images = generators[index];
    if (images.size() != full_degree) {
      throw std::runtime_error("desauto -matrix output generator degree mismatch");
    }
    for (std::size_t r = 0U; r < total_rows; ++r) {
      if (images[r] < 0 || static_cast<std::size_t>(images[r]) >= total_rows) {
        throw std::runtime_error("desauto -matrix output mapped a row onto a column");
      }
    }
    for (std::size_t m = 0U; m < mark_cols; ++m) {
      const std::size_t mark_idx = total_rows + n + m;
      if (images[mark_idx] < 0 || static_cast<std::size_t>(images[mark_idx]) != mark_idx) {
        throw std::runtime_error("desauto -matrix output moved a block-row mark");
      }
    }
    int *const out = generators.mutable_values(offset);
    for (std::size_t c = 0U; c < n; ++c) {
      const int img = images[total_rows + c];
      if (img < static_cast<int>(total_rows) ||
          static_cast<std::size_t>(img) >= total_rows + n) {
        throw std::runtime_error("desauto -matrix output mapped a column outside the data columns");
      }
      out[c] = img - static_cast<int>(total_rows);
    }
    generators.set_offset(index, offset);
    offset += n;
  }
  if (!generators.empty()) {
    generators.set_offset(generators.size(), offset);
  }
}

static bool is_backend_result_memory_refusal(const std::string &reason) {
  return reason == "memory-budget" ||
         reason == "address-space-unrepresentable" ||
         reason == "allocator-capacity";
}

static void publish_backend_result_memory(
    AutomorphismRunResult &result,
    const BackendResultMemoryTelemetry &telemetry) {
  result.backend_result_memory_preflight_checked = telemetry.checked;
  result.backend_result_memory_preflight_feasible = telemetry.feasible;
  result.backend_result_memory_budget_bytes = telemetry.budget_bytes;
  result.backend_result_memory_live_bytes = telemetry.live_bytes;
  result.backend_result_file_bytes = telemetry.file_bytes;
  result.backend_result_text_owner_bytes = telemetry.text_owner_bytes;
  result.backend_result_order_scratch_bytes = telemetry.order_scratch_bytes;
  result.backend_result_order_text_bytes = telemetry.order_text_bytes;
  result.backend_result_generator_count = telemetry.generator_count;
  result.backend_result_retained_generator_count =
      telemetry.retained_generator_count;
  result.backend_result_generator_outer_bytes =
      telemetry.generator_outer_bytes;
  result.backend_result_generator_inner_bytes =
      telemetry.generator_inner_bytes;
  result.backend_result_generator_json_text_bytes =
      telemetry.generator_json_text_bytes;
  result.backend_result_generator_python_graph_bytes =
      telemetry.generator_python_graph_bytes;
  result.backend_result_post_core_transport_base_bytes =
      telemetry.post_core_transport_base_bytes;
  result.backend_result_binding_parse_base_bytes =
      telemetry.binding_parse_base_bytes;
  result.backend_result_binding_copy_base_bytes =
      telemetry.binding_copy_base_bytes;
  result.backend_result_order_phase_peak_bytes =
      telemetry.order_phase_peak_bytes;
  result.backend_result_generator_phase_peak_bytes =
      telemetry.generator_phase_peak_bytes;
  result.backend_result_post_core_transport_phase_peak_bytes =
      telemetry.post_core_transport_phase_peak_bytes;
  result.backend_result_binding_parse_phase_peak_bytes =
      telemetry.binding_parse_phase_peak_bytes;
  result.backend_result_binding_copy_phase_peak_bytes =
      telemetry.binding_copy_phase_peak_bytes;
  result.backend_result_parser_peak_bytes = telemetry.parser_peak_bytes;
  result.backend_result_memory_phase_peak_bytes = telemetry.peak_bytes;
  result.backend_result_memory_refusal_reason = telemetry.refusal_reason;

  if (result.fallback_memory_preflight_checked) {
    result.fallback_memory_backend_live_bytes = telemetry.live_bytes;
    result.fallback_memory_backend_text_owner_bytes =
        telemetry.text_owner_bytes;
    result.fallback_memory_backend_order_scratch_bytes =
        telemetry.order_scratch_bytes;
    result.fallback_memory_backend_order_text_bytes =
        telemetry.order_text_bytes;
    result.fallback_memory_backend_generator_outer_bytes =
        telemetry.generator_outer_bytes;
    result.fallback_memory_backend_generator_inner_bytes =
        telemetry.generator_inner_bytes;
    result.fallback_memory_backend_result_phase_peak_bytes =
        telemetry.parser_peak_bytes;
    if (telemetry.post_core_transport_phase_peak_bytes != 0U) {
      const std::uint64_t generator_storage_bytes = saturating_add_bytes(
          telemetry.generator_outer_bytes,
          telemetry.generator_inner_bytes);
      result.fallback_memory_post_core_result_state_bytes =
          saturating_sum_bytes({
              result.fallback_memory_post_core_result_state_bytes,
              telemetry.order_text_bytes,
              generator_storage_bytes,
          });
      result.fallback_memory_payload_serialization_bytes =
          saturating_add_bytes(
              result.fallback_memory_payload_serialization_bytes,
              saturating_mul_bytes(
                  2U, telemetry.generator_json_text_bytes));
      result.fallback_memory_post_core_json_text_bytes =
          saturating_add_bytes(
              result.fallback_memory_post_core_json_text_bytes,
              telemetry.generator_json_text_bytes);
      result.fallback_memory_post_core_phase_peak_bytes =
          telemetry.post_core_transport_phase_peak_bytes;
      result.fallback_memory_binding_native_json_source_bytes =
          saturating_add_bytes(
              result.fallback_memory_binding_native_json_source_bytes,
              telemetry.generator_json_text_bytes);
      result.fallback_memory_binding_python_json_source_bytes =
          saturating_add_bytes(
              result.fallback_memory_binding_python_json_source_bytes,
              telemetry.generator_json_text_bytes);
      result.fallback_memory_binding_parsed_payload_bytes =
          saturating_add_bytes(
              result.fallback_memory_binding_parsed_payload_bytes,
              telemetry.generator_python_graph_bytes);
      result.fallback_memory_binding_parse_phase_peak_bytes =
          telemetry.binding_parse_phase_peak_bytes;
      if (telemetry.binding_copy_phase_peak_bytes != 0U) {
        result.fallback_memory_binding_copy_phase_peak_bytes =
            telemetry.binding_copy_phase_peak_bytes;
      }
    }
    if (telemetry.peak_bytes > result.fallback_memory_bytes_estimate) {
      result.fallback_memory_bytes_estimate = telemetry.peak_bytes;
      result.fallback_memory_transport_peak_bytes = telemetry.peak_bytes;
      result.fallback_memory_winning_phase = "backend-result";
    }
    if (!telemetry.feasible &&
        is_backend_result_memory_refusal(telemetry.refusal_reason)) {
      result.fallback_memory_preflight_feasible = false;
      result.fallback_memory_refusal_reason =
          "backend-result-" + telemetry.refusal_reason;
    }
  }

  if (result.known_subgroup_memory_preflight_checked) {
    result.known_subgroup_memory_backend_result_phase_peak_bytes =
        telemetry.peak_bytes;
    if (telemetry.peak_bytes >
        result.known_subgroup_memory_bytes_estimate) {
      result.known_subgroup_memory_bytes_estimate = telemetry.peak_bytes;
      result.known_subgroup_memory_winning_phase = "backend-result";
    }
    if (!telemetry.feasible &&
        is_backend_result_memory_refusal(telemetry.refusal_reason)) {
      result.known_subgroup_memory_preflight_feasible = false;
      result.known_subgroup_memory_refusal_reason =
          "backend-result-" + telemetry.refusal_reason;
    }
  }
}

// ============================================================================
// §5. Known-Subgroup (-k) Induction & Memory Preflight
// ============================================================================

static void cleanup_files(const std::vector<fs::path> &paths) {
  for (const fs::path &p : paths) {
    std::error_code ec;
    fs::remove(p, ec);
  }
}

// Desauto supervisors and scratch files owned by this PID. Keyed by `getpid()`
// so a multi-threaded `fork()` in another thread never leaves the child blocked
// on a mutex held in the parent at fork time, while keeping the `pthread_atfork`
// child handler strictly async-signal-safe (no allocation or lock operations).
struct DesautoProcessState {
  [[maybe_unused]] DesautoProcessState *const forked_from = nullptr;
  pid_t owner_pid = 0;
  std::mutex supervisors_mutex;
  std::vector<pid_t> supervisors;
  std::mutex spawn_mutex;
  std::vector<fs::path> owned_scratch_files;
  DesautoProcessState(DesautoProcessState *prev, pid_t pid) : forked_from(prev), owner_pid(pid) {}
};

static DesautoProcessState &desauto_process_state() {
  static std::atomic<DesautoProcessState *> current{nullptr};
  const pid_t self = ::getpid();
  DesautoProcessState *state = current.load(std::memory_order_acquire);
  while (state == nullptr || state->owner_pid != self) {
    auto *fresh = new DesautoProcessState(state, self);
    if (current.compare_exchange_strong(state, fresh, std::memory_order_acq_rel)) {
      return *fresh;
    }
    delete fresh;
  }
  return *state;
}

// Removes one backend run's scratch files however the run ends (success,
// a failed or timed-out backend, or any exception), unless `keep` is set.
struct ScratchFiles {
  std::vector<fs::path> paths;
  bool keep = false;
  ScratchFiles(std::vector<fs::path> files, bool keep_files)
      : paths(std::move(files)), keep(keep_files) {
    if (!keep) {
      DesautoProcessState &state = desauto_process_state();
      const std::lock_guard<std::mutex> lock(state.supervisors_mutex);
      state.owned_scratch_files.insert(state.owned_scratch_files.end(), paths.begin(), paths.end());
    }
  }
  void add(const fs::path &file) {
    paths.push_back(file);
    if (!keep) {
      DesautoProcessState &state = desauto_process_state();
      const std::lock_guard<std::mutex> lock(state.supervisors_mutex);
      state.owned_scratch_files.push_back(file);
    }
  }
  ScratchFiles(const ScratchFiles &) = delete;
  ScratchFiles &operator=(const ScratchFiles &) = delete;
  ~ScratchFiles() {
    if (!keep) {
      {
        DesautoProcessState &state = desauto_process_state();
        const std::lock_guard<std::mutex> lock(state.supervisors_mutex);
        for (const fs::path &p : paths) {
          state.owned_scratch_files.erase(
              std::remove(state.owned_scratch_files.begin(), state.owned_scratch_files.end(), p),
              state.owned_scratch_files.end());
        }
      }
      cleanup_files(paths);
    }
  }
};

struct KnownSubgroupSeed {
  int generators_supplied = 0;
  int generators_used = 0;
  int generators_dropped = 0;
};

struct KnownSubgroupMemoryPreflight {
  bool feasible = false;
  std::string refusal_reason;
  std::string winning_phase;
  std::uint64_t peak_bytes = 0U;
  std::uint64_t live_bytes = 0U;
  std::uint64_t schedule_bytes = 0U;
  std::uint64_t schedule_decode_phase_peak_bytes = 0U;
  std::uint64_t hash_table_entries = 0U;
  std::uint64_t hash_table_bytes = 0U;
  std::uint64_t row_action_bytes = 0U;
  std::uint64_t permuted_row_bytes = 0U;
  std::uint64_t output_buffer_bytes = 0U;
  std::uint64_t writer_phase_peak_bytes = 0U;
  std::uint64_t cayley_output_buffer_bytes = 0U;
  std::uint64_t cayley_phase_peak_bytes = 0U;
};

static std::uint64_t known_subgroup_live_owner_bytes(
    const Matrix &input_rows,
    const Matrix *external_input_rows,
    const Matrix &checks,
    const WeightResult &lw,
    const AutomorphismRunResult &result) {
  const std::uint64_t packed_lw_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(lw.packed_rows.capacity()),
      static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  const std::uint64_t lw_auxiliary_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          static_cast<std::uint64_t>(lw.weight_counts.capacity()),
          static_cast<std::uint64_t>(sizeof(std::size_t))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.retained_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              lw.rank_supporting_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(lw.search_timelines.capacity()),
          static_cast<std::uint64_t>(
              sizeof(low_weight::BoundedSearchTimeline))),
  });
  const std::uint64_t result_state_bytes = saturating_sum_bytes({
      saturating_mul_bytes(
          static_cast<std::uint64_t>(result.weight_counts.capacity()),
          static_cast<std::uint64_t>(sizeof(std::size_t))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(result.tb_weight_counts.capacity()),
          static_cast<std::uint64_t>(sizeof(std::size_t))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              result.retained_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(
              result.rank_supporting_weight_classes.capacity()),
          static_cast<std::uint64_t>(sizeof(int))),
      saturating_mul_bytes(
          static_cast<std::uint64_t>(result.search_timelines.capacity()),
          static_cast<std::uint64_t>(
              sizeof(low_weight::BoundedSearchTimeline))),
  });
  return saturating_sum_bytes({
      static_cast<std::uint64_t>(input_rows.capacity_bytes()),
      external_input_rows == nullptr
          ? 0ULL
          : static_cast<std::uint64_t>(
                external_input_rows->capacity_bytes()),
      static_cast<std::uint64_t>(checks.capacity_bytes()),
      static_cast<std::uint64_t>(lw.rows.capacity_bytes()),
      packed_lw_bytes,
      lw_auxiliary_bytes,
      result_state_bytes,
  });
}

static KnownSubgroupMemoryPreflight preflight_known_subgroup_writer(
    const Matrix &input_rows,
    const Matrix *external_input_rows,
    const Matrix &checks,
    const WeightResult &lw,
    bool marked,
    const AutomorphismRunResult &result,
    const FlatPermutationSchedule &search_schedule,
    const FlatPermutationSchedule &col_generators,
    std::uint64_t schedule_decode_phase_peak_bytes,
    std::size_t ncols,
    int memory_budget_mb) {
  KnownSubgroupMemoryPreflight plan;
  const std::uint64_t maximum =
      std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t nrows = static_cast<std::uint64_t>(
      weight_result_row_count(lw));
  if (ncols == std::numeric_limits<std::size_t>::max() ||
      col_generators.size() > static_cast<std::size_t>(
                                  std::numeric_limits<int>::max()) ||
      nrows > maximum - static_cast<std::uint64_t>(ncols)) {
    plan.refusal_reason = "address-space-unrepresentable";
    plan.peak_bytes = maximum;
    return plan;
  }

  plan.live_bytes = known_subgroup_live_owner_bytes(
      input_rows, external_input_rows, checks, lw, result);
  plan.schedule_bytes = saturating_add_bytes(
      search_schedule.capacity_bytes(), col_generators.capacity_bytes());
  plan.schedule_decode_phase_peak_bytes =
      schedule_decode_phase_peak_bytes;

  const std::uint64_t desired_hash_entries =
      saturating_mul_bytes(std::max<std::uint64_t>(1ULL, nrows), 2ULL);
  std::uint64_t hash_entries = 1ULL;
  while (hash_entries < desired_hash_entries &&
         hash_entries <= maximum / 2ULL) {
    hash_entries *= 2ULL;
  }
  if (hash_entries < desired_hash_entries) {
    hash_entries = maximum;
  }
  plan.hash_table_entries = hash_entries;
  plan.hash_table_bytes = saturating_mul_bytes(
      hash_entries, static_cast<std::uint64_t>(sizeof(std::size_t)));
  // One image per row and, under --add-b, an image per block row plus a Leon
  // index per row (marked) or a rank per block row (doubled).
  const std::uint64_t block_points = static_cast<std::uint64_t>(lw.block_rows_in_vectors.size());
  plan.row_action_bytes = saturating_mul_bytes(
      saturating_add_bytes(saturating_add_bytes(nrows, block_points), marked ? nrows : block_points),
      static_cast<std::uint64_t>(sizeof(std::size_t)));
  const std::uint64_t words =
      static_cast<std::uint64_t>(native_common::packed_word_count(ncols));
  plan.permuted_row_bytes = saturating_mul_bytes(
      words, static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  plan.output_buffer_bytes = 64ULL * 1024ULL;
  // The writer emits each accepted generator immediately and reuses one row
  // action. It retains no generator-wide action matrix.
  plan.writer_phase_peak_bytes = saturating_sum_bytes({
      plan.live_bytes,
      plan.schedule_bytes,
      plan.hash_table_bytes,
      plan.row_action_bytes,
      plan.permuted_row_bytes,
      plan.output_buffer_bytes,
  });
  // The K writer's allocations and both schedules are destroyed before the
  // sequential G/V writers start.  Those two writers reuse one fixed buffer,
  // so this phase contains one Cayley buffer, never two.
  plan.cayley_output_buffer_bytes =
      static_cast<std::uint64_t>(kCayleyOutputBufferBytes);
  plan.cayley_phase_peak_bytes = saturating_add_bytes(
      plan.live_bytes, plan.cayley_output_buffer_bytes);
  plan.peak_bytes = plan.writer_phase_peak_bytes;
  plan.winning_phase = "known-subgroup-writer";
  if (plan.schedule_decode_phase_peak_bytes > plan.peak_bytes) {
    plan.peak_bytes = plan.schedule_decode_phase_peak_bytes;
    plan.winning_phase = "known-subgroup-schedule-decode";
  }
  if (plan.cayley_phase_peak_bytes > plan.peak_bytes) {
    plan.peak_bytes = plan.cayley_phase_peak_bytes;
    plan.winning_phase = "cayley-writer";
  }

  const std::uint64_t budget_bytes = memory_budget_mb > 0
      ? saturating_mul_bytes(
            static_cast<std::uint64_t>(memory_budget_mb),
            1024ULL * 1024ULL)
      : 0U;
  if (plan.peak_bytes == maximum || hash_entries == maximum ||
      hash_entries > static_cast<std::uint64_t>(
                         std::vector<std::size_t>().max_size()) ||
      nrows > static_cast<std::uint64_t>(
                  std::vector<std::size_t>().max_size()) ||
      words > static_cast<std::uint64_t>(
                  std::vector<std::uint64_t>().max_size())) {
    plan.refusal_reason = "address-space-unrepresentable";
    return plan;
  }
  plan.feasible = budget_bytes > 0U && plan.peak_bytes <= budget_bytes;
  if (!plan.feasible) {
    plan.refusal_reason = "memory-budget";
  }
  return plan;
}

static std::string known_subgroup_preflight_failure_message(
    const KnownSubgroupMemoryPreflight &plan,
    int memory_budget_mb) {
  std::ostringstream message;
  message << "known-subgroup induction refused by memory preflight: "
          << plan.refusal_reason
          << " (estimated_peak_bytes=" << plan.peak_bytes
          << ", memory_budget_bytes="
          << saturating_mul_bytes(
                 static_cast<std::uint64_t>(
                     std::max(0, memory_budget_mb)),
                 1024ULL * 1024ULL)
          << ")";
  return message.str();
}

// Build the Leon `-k:` known-subgroup file from column generators.
//
// desauto's `-code` points are coordinates 1..n followed by the invariant
// vectors n+1..n+m, so each column generator must be extended by its induced
// action on the vector rows. A generator whose permuted vector falls outside
// the set does not stabilize it (possible only when retained weight classes
// are incomplete) and is dropped rather than corrupting L-coset pruning.
// Returns false when no generator survives (the -k flag is then omitted).
static bool write_known_subgroup_file(
    const FlatPermutationSchedule &col_generators,
    const WeightResult &lw,
    bool marked,
    std::size_t ncols,
    const fs::path &out_path,
    const std::string &lib_name,
    const KnownSubgroupMemoryPreflight &memory_preflight,
    KnownSubgroupSeed &seed_info) {
  if (!memory_preflight.feasible) {
    throw std::logic_error(
        "known-subgroup writer entered without feasible memory admission");
  }
  seed_info.generators_supplied = static_cast<int>(col_generators.size());
  const std::size_t nrows = weight_result_row_count(lw);
  if (ncols == 0U || nrows == 0U || col_generators.empty()) {
    return false;
  }
  const std::size_t words =
      native_common::packed_word_count(ncols);
  const bool use_packed =
      lw.rows.empty() && lw.packed_words > 0U && !lw.packed_rows.empty();
  const std::uint64_t tail_mask =
      ncols % 64U == 0U
          ? std::numeric_limits<std::uint64_t>::max()
          : (1ULL << (ncols % 64U)) - 1ULL;

  const auto row_bit = [&](std::size_t row_index,
                           std::size_t col) -> bool {
    if (use_packed) {
      const std::uint64_t *row = lw.packed_rows.data() + row_index * lw.packed_words;
      return low_weight::get_bit(row, col);
    }
    auto row = lw.rows[row_index];
    return col < row.size() && row[col] != 0U;
  };
  const auto stored_word = [&](std::size_t row_index,
                               std::size_t word_index) -> std::uint64_t {
    if (use_packed) {
      std::uint64_t word =
          lw.packed_rows[row_index * lw.packed_words + word_index];
      if (word_index + 1U == words) {
        word &= tail_mask;
      }
      return word;
    }
    const std::size_t start = word_index * 64U;
    const std::size_t stop = std::min(ncols, start + 64U);
    std::uint64_t word = 0ULL;
    for (std::size_t col = start; col < stop; ++col) {
      word |= static_cast<std::uint64_t>(row_bit(row_index, col))
              << (col - start);
    }
    return word;
  };
  const auto hash_words = [&](const std::uint64_t *row_words) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::size_t word_index = 0U; word_index < words; ++word_index) {
      hash ^= row_words[word_index];
      hash *= 1099511628211ULL;
    }
    return hash;
  };
  const auto hash_stored_row = [&](std::size_t row_index) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::size_t word_index = 0U; word_index < words; ++word_index) {
      hash ^= stored_word(row_index, word_index);
      hash *= 1099511628211ULL;
    }
    return hash;
  };
  const auto stored_row_equals = [&](std::size_t row_index,
                                     const std::uint64_t *row_words) {
    for (std::size_t word_index = 0U; word_index < words; ++word_index) {
      if (stored_word(row_index, word_index) != row_words[word_index]) {
        return false;
      }
    }
    return true;
  };

  const std::size_t empty_slot = std::numeric_limits<std::size_t>::max();
  const std::size_t hash_table_entries =
      static_cast<std::size_t>(memory_preflight.hash_table_entries);
  const std::size_t hash_mask = hash_table_entries - 1U;
  std::vector<std::size_t> row_index_table(
      hash_table_entries, empty_slot);
  for (std::size_t row_index = 0U; row_index < nrows; ++row_index) {
    std::size_t slot =
        static_cast<std::size_t>(hash_stored_row(row_index)) & hash_mask;
    while (row_index_table[slot] != empty_slot) {
      const std::size_t existing = row_index_table[slot];
      bool equal = true;
      for (std::size_t word_index = 0U;
           word_index < words;
           ++word_index) {
        if (stored_word(existing, word_index) !=
            stored_word(row_index, word_index)) {
          equal = false;
          break;
        }
      }
      if (equal) {
        break;
      }
      slot = (slot + 1U) & hash_mask;
    }
    if (row_index_table[slot] == empty_slot) {
      row_index_table[slot] = row_index;
    }
  }

  std::vector<std::size_t> row_image(nrows, 0U);
  // Leon's points are the columns, then with `marked` the mark, the rows other
  // than the appended block rows (in order, at `leon_row`) and each block row
  // once (see leon_marks_block_rows); otherwise every row and then the backend
  // copies of the block rows. A generator fixes the mark and moves the block
  // rows as it moves the blocks; only one that maps blocks to blocks and the
  // block rows among the invariant rows to each other is kept.
  const std::size_t block_points = lw.block_rows_in_vectors.size();
  const std::size_t mark_points = marked ? 1U : 0U;
  std::vector<std::size_t> block_image(block_points, 0U);
  std::vector<std::size_t> block_rank(marked ? 0U : block_points, 0U);
  for (std::size_t j = 0U, rank = 0U; j < block_rank.size(); ++j) {
    block_rank[j] = rank;
    rank += lw.block_rows_in_vectors[j] != 0U ? 1U : 0U;
  }
  // An appended block row has no Leon row of its own: kNoLeonRow.
  constexpr std::size_t kNoLeonRow = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> leon_row(marked ? nrows : 0U, 0U);
  std::size_t leon_rows = nrows;
  if (marked) {
    leon_rows = 0U;
    for (std::size_t i = 0U; i < nrows; ++i) {
      if (leon_row_is_appended_block_row(lw, static_cast<const Matrix &>(lw.rows)[i])) {
        leon_row[i] = kNoLeonRow;
      } else {
        leon_row[i] = leon_rows++;
      }
    }
  }
  std::vector<std::uint64_t> permuted_words(words, 0ULL);
  std::vector<char> output_buffer(
      static_cast<std::size_t>(memory_preflight.output_buffer_bytes), '\0');
  std::ofstream out;
  for (std::size_t generator_index = 0U;
       generator_index < col_generators.size();
       ++generator_index) {
    // The schedule loader admits only length-ncols bijections.
    const IntRowView sigma = col_generators[generator_index];
    bool closes = true;
    for (std::size_t i = 0; i < nrows && closes; ++i) {
      std::fill(permuted_words.begin(), permuted_words.end(), 0ULL);
      for (std::size_t word_index = 0U; word_index < words; ++word_index) {
        std::uint64_t bits = stored_word(i, word_index);
        while (bits != 0ULL) {
          const std::size_t c =
              (word_index << 6U) +
              static_cast<std::size_t>(__builtin_ctzll(bits));
          bits &= bits - 1ULL;
          const std::size_t image_col =
              static_cast<std::size_t>(sigma[c]);
          permuted_words[image_col >> 6U] |=
              1ULL << (image_col & 63U);
        }
      }
      std::size_t slot =
          static_cast<std::size_t>(hash_words(permuted_words.data())) &
          hash_mask;
      while (row_index_table[slot] != empty_slot &&
             !stored_row_equals(
                 row_index_table[slot], permuted_words.data())) {
        slot = (slot + 1U) & hash_mask;
      }
      if (row_index_table[slot] == empty_slot) {
        closes = false;
      } else {
        row_image[i] = row_index_table[slot];
      }
    }
    for (std::size_t j = 0U; j < block_points && closes; ++j) {
      const std::size_t image = static_cast<std::size_t>(sigma[j]) % block_points;
      for (std::size_t col = j; col < ncols && closes; col += block_points) {
        closes = static_cast<std::size_t>(sigma[col]) % block_points == image;
      }
      closes = closes && lw.block_rows_in_vectors[image] == lw.block_rows_in_vectors[j];
      block_image[j] = image;
    }
    if (!closes) {
      seed_info.generators_dropped += 1;
      continue;
    }
    if (!out.is_open()) {
      out.rdbuf()->pubsetbuf(
          output_buffer.data(),
          static_cast<std::streamsize>(output_buffer.size()));
      out.open(out_path);
      if (!out) {
        throw std::runtime_error(
            "cannot write known-subgroup file: " + out_path.string());
      }
      const std::size_t degree =
          ncols + mark_points + leon_rows + (marked ? block_points : backend_block_row_count(lw));
      out << "LIBRARY " << lib_name << ";\n";
      out << lib_name << ":  Permutation group (" << degree << ");\n";
      out << lib_name << ".generators:\n";
    }
    if (seed_info.generators_used > 0) {
      out << ",\n";
    }
    out << "  /";
    for (std::size_t c = 0; c < ncols; ++c) {
      if (c) {
        out << ",";
      }
      out << (sigma[c] + 1);
    }
    if (mark_points != 0U) {
      out << "," << (ncols + 1U);
    }
    for (std::size_t i = 0; i < nrows; ++i) {
      if (!marked) {
        out << "," << (ncols + row_image[i] + 1U);
      } else if (leon_row[i] != kNoLeonRow) {
        out << "," << (ncols + 1U + leon_row[row_image[i]] + 1U);
      }
    }
    for (std::size_t j = 0U; j < block_points; ++j) {
      out << "," << (ncols + mark_points + leon_rows + block_image[j] + 1U);
    }
    for (std::size_t j = 0U; j < block_rank.size(); ++j) {
      if (lw.block_rows_in_vectors[j] != 0U) {
        out << "," << (ncols + nrows + block_points + block_rank[block_image[j]] + 1U);
      }
    }
    out << "/";
    seed_info.generators_used += 1;
  }
  if (!out.is_open()) {
    return false;
  }
  out << ";\nFINISH;\n";
  if (!out) {
    throw std::runtime_error(
        "cannot write known-subgroup file: " + out_path.string());
  }
  return true;
}

// ============================================================================
// §6. Subprocess Supervision & Lifeline Cleanup
// ============================================================================

// Set by the Desauto supervisor's SIGCHLD handler (see run_desauto_spawn).
static int desauto_supervisor_wake_fd = -1;

// Supervisor exit code for a failure of its own setup, distinct from 127
// (Desauto could not be executed).
constexpr int kDesautoSupervisorSetupFailed = 71;

// execvp's search, which is not async-signal-safe, with only execv: each
// candidate in order (the PATH entries joined with a bare name, or the one
// path given), a file the kernel cannot exec as a binary or script (ENOEXEC)
// run under /bin/sh with `shell_argv` (slot 1 receives the candidate), and a
// candidate that is missing, not executable by this user or names a missing
// interpreter skipped for the next. Returns only on failure: 126 when a
// candidate exists but cannot be run, 127 when none exists.
static int exec_desauto_candidates(const std::vector<const char *> &candidates,
                                   char *const *argv,
                                   char **shell_argv) {
  bool denied = false;
  for (const char *candidate : candidates) {
    ::execv(candidate, argv);
    switch (errno) {
      case ENOEXEC:
        shell_argv[1] = const_cast<char *>(candidate);
        ::execv("/bin/sh", shell_argv);
        return 126;
      case EACCES:
        denied = true;
        break;
      case ENOENT:
      case ENOTDIR:
      case ELOOP:
      case ENAMETOOLONG:
      case ESTALE:
      case ENODEV:
      case ETIMEDOUT:
        break;
      default:
        return 126;
    }
  }
  return denied ? 126 : 127;
}

static void desauto_supervisor_on_sigchld(int) {
  const int saved_errno = errno;
  const char byte = 0;
  const ssize_t written = ::write(desauto_supervisor_wake_fd, &byte, 1);
  (void)written;
  errno = saved_errno;
}

static bool desauto_lifeline_closed(int lifeline_fd, int timeout_ms) {
  struct pollfd lifeline {lifeline_fd, POLLIN, 0};
  return ::poll(&lifeline, 1, timeout_ms) > 0 && lifeline.revents != 0;
}

// Runs in the forked supervisor, which may use only async-signal-safe calls.
// It first closes every descriptor it inherited except the lifeline and the
// log, so that it holds no other spawn's lifeline open. It then execs Desauto
// as its own child and exits with Desauto's status (a signal becomes
// 128 + signal). When the spawner dies first, its end of `lifeline` closes:
// the supervisor kills Desauto and its process group and removes `scratch`
// and then the working directory when it is empty, so an orphaned Desauto
// neither keeps running nor leaves its files behind.
// Close the descriptors [first, end) in the forked supervisor (async-signal-safe).
static void close_descriptor_range(int first, int end);

// In the forked supervisor, close every descriptor from 3 up but `keep_a` and
// `keep_b`, including any another thread opened without FD_CLOEXEC after the
// parent read `max_fd`. On macOS the child lists its own descriptors (a
// syscall, no allocation); otherwise, or when the list does not fit, it closes
// everything below `max_fd` (close_range on Linux).
static void close_inherited_descriptors(int keep_a, int keep_b, int max_fd) {
#if defined(__APPLE__)
  struct proc_fdinfo listed[1024];
  const int bytes = ::proc_pidinfo(::getpid(), PROC_PIDLISTFDS, 0, listed, sizeof(listed));
  if (bytes > 0 && static_cast<std::size_t>(bytes) < sizeof(listed)) {
    const int count = bytes / static_cast<int>(sizeof(struct proc_fdinfo));
    for (int i = 0; i < count; ++i) {
      const int fd = listed[i].proc_fd;
      if (fd > STDERR_FILENO && fd != keep_a && fd != keep_b) {
        ::close(fd);
      }
    }
    return;
  }
#endif
  const int low = std::min(keep_a, keep_b);
  const int high = std::max(keep_a, keep_b);
  close_descriptor_range(STDERR_FILENO + 1, std::min(low, max_fd));
  close_descriptor_range(low + 1, std::min(high, max_fd));
#if defined(__linux__) && defined(SYS_close_range)
  // Every descriptor above the kept ones, past any limit read before the fork.
  if (::syscall(SYS_close_range, static_cast<unsigned>(high + 1), ~0U, 0U) == 0) {
    return;
  }
#endif
  close_descriptor_range(high + 1, max_fd);
}

static void close_descriptor_range(int first, int end) {
  if (first >= end) {
    return;
  }
#if defined(__linux__) && defined(SYS_close_range)
  if (::syscall(SYS_close_range, static_cast<unsigned>(first), static_cast<unsigned>(end - 1), 0U) == 0) {
    return;
  }
#endif
  for (int fd = first; fd < end; ++fd) {
    ::close(fd);
  }
}

[[noreturn]] static void supervise_desauto(int lifeline_fd,
                                           int log_fd,
                                           int max_fd,
                                           const char *cwd,
                                           const std::vector<const char *> &candidates,
                                           char *const *argv,
                                           char **shell_argv,
                                           const std::vector<const char *> &scratch) {
  close_inherited_descriptors(lifeline_fd, log_fd, max_fd);
  int wake[2];
  if (::pipe(wake) != 0) {
    _exit(kDesautoSupervisorSetupFailed);
  }
  desauto_supervisor_wake_fd = wake[1];
  struct sigaction action {};
  action.sa_handler = desauto_supervisor_on_sigchld;
  sigemptyset(&action.sa_mask);
  action.sa_flags = SA_NOCLDSTOP | SA_RESTART;
  sigset_t child_signal;
  sigemptyset(&child_signal);
  sigaddset(&child_signal, SIGCHLD);
  if (::sigaction(SIGCHLD, &action, nullptr) != 0 ||
      ::sigprocmask(SIG_UNBLOCK, &child_signal, nullptr) != 0) {
    _exit(kDesautoSupervisorSetupFailed);
  }
  const pid_t leon = ::fork();
  if (leon < 0) {
    _exit(kDesautoSupervisorSetupFailed);
  }
  if (leon == 0) {
    ::close(lifeline_fd);
    ::close(wake[0]);
    ::close(wake[1]);
    if (::dup2(log_fd, STDOUT_FILENO) < 0 || ::dup2(log_fd, STDERR_FILENO) < 0) {
      _exit(127);
    }
    ::close(log_fd);
    if (cwd[0] != '\0' && ::chdir(cwd) != 0) {
      _exit(127);
    }
    _exit(exec_desauto_candidates(candidates, argv, shell_argv));
  }
  ::close(log_fd);
  // The scratch directory goes too once it is empty: a caller killed in the
  // middle of an in-process run leaves nothing behind.
  const auto remove_scratch = [&scratch, cwd]() {
    for (const char *path : scratch) {
      ::unlink(path);
    }
    if (cwd[0] != '\0') {
      ::rmdir(cwd);
    }
  };
  for (;;) {
    int status = 0;
    const pid_t done = ::waitpid(leon, &status, WNOHANG);
    if (done == leon) {
      // The spawner may have died while Desauto was finishing: nothing alive
      // would remove the files then.
      if (desauto_lifeline_closed(lifeline_fd, 0)) {
        remove_scratch();
      }
      if (WIFEXITED(status)) {
        _exit(WEXITSTATUS(status));
      }
      _exit(WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1);
    }
    struct pollfd fds[2] = {{lifeline_fd, POLLIN, 0}, {wake[0], POLLIN, 0}};
    // The wake pipe ends the wait as soon as Desauto exits; the timeout only
    // bounds a missed wake-up.
    if (::poll(fds, 2, 100) <= 0) {
      continue;
    }
    if (fds[0].revents != 0) {
      ::kill(leon, SIGKILL);
      while (::waitpid(leon, &status, 0) < 0 && errno == EINTR) {
      }
      remove_scratch();
      // Anything Desauto itself started goes with the process group.
      ::kill(0, SIGKILL);
      _exit(1);
    }
    char drained[64];
    // The supervisor is a forked child: the spawn lock it was forked under
    // belongs to its parent, so this read blocks no other thread.
    const ssize_t ignored = ::read(wake[0], drained, sizeof(drained));  // NOLINT(clang-analyzer-unix.BlockInCriticalSection)
    (void)ignored;
  }
}

// The write ends of the live Desauto lifelines, each stored as descriptor + 1
// (0 is an empty slot). Any process forked from this one (another thread's
// fork, Python's os.fork, a multiprocessing child) would otherwise keep a
// supervisor's lifeline open after this process dies, until it execs. A fork
// child handler closes them; it runs where no lock can be taken, so the slots
// are atomics.
static constexpr std::size_t kDesautoLifelineSlots = 256U;
static std::atomic<int> desauto_lifeline_writers[kDesautoLifelineSlots];

static void close_desauto_lifelines_in_child() {
  for (std::atomic<int> &slot : desauto_lifeline_writers) {
    const int stored = slot.exchange(0);
    if (stored > 0) {
      ::close(stored - 1);
    }
  }
}

static void register_desauto_lifeline(int writer) {
  static const int installed = ::pthread_atfork(nullptr, nullptr, close_desauto_lifelines_in_child);
  if (installed != 0) {
    throw std::runtime_error("cannot install the desauto lifeline fork handler");
  }
  for (std::atomic<int> &slot : desauto_lifeline_writers) {
    int empty = 0;
    if (slot.compare_exchange_strong(empty, writer + 1)) {
      return;
    }
  }
  throw std::runtime_error("more than " + std::to_string(kDesautoLifelineSlots) +
                           " desauto runs at once: no slot left to track their lifelines");
}

// Called before the writer is closed, so a fork never closes a reused descriptor.
static void unregister_desauto_lifeline(int writer) {
  for (std::atomic<int> &slot : desauto_lifeline_writers) {
    int stored = writer + 1;
    if (slot.compare_exchange_strong(stored, 0)) {
      return;
    }
  }
}

// Highest descriptor open in this process, read from /dev/fd; without that
// listing, the highest one the open-file limit allows (at most 65535).
static int highest_open_fd() {
  int highest = STDERR_FILENO;
  std::error_code error;
  for (fs::directory_iterator entry("/dev/fd", error), end; !error && entry != end; entry.increment(error)) {
    const std::string name = entry->path().filename().string();
    if (!name.empty() && std::all_of(name.begin(), name.end(), [](char c) { return c >= '0' && c <= '9'; })) {
      char *endptr = nullptr;
      errno = 0;
      const long parsed = std::strtol(name.c_str(), &endptr, 10);
      if (errno == 0 && endptr == name.c_str() + name.size() && parsed >= 0 &&
          parsed <= static_cast<long>(std::numeric_limits<int>::max())) {
        highest = std::max(highest, static_cast<int>(parsed));
      }
    }
  }
  if (error) {
    struct rlimit open_files {};
    rlim_t limit = rlim_t{1} << 16U;
    if (::getrlimit(RLIMIT_NOFILE, &open_files) == 0 && open_files.rlim_cur < limit) {
      limit = open_files.rlim_cur;
    }
    return static_cast<int>(limit) - 1;
  }
  return highest;
}

// Descriptors the forked supervisor closes: [3, the result). It covers every
// descriptor open now and every one the soft open-file limit allows, so a
// descriptor another thread opens between this call and the fork is closed
// too.
static int descriptor_close_bound() {
  struct rlimit open_files {};
  const bool limited = ::getrlimit(RLIMIT_NOFILE, &open_files) == 0 && open_files.rlim_cur != RLIM_INFINITY;
  constexpr rlim_t kUnlimitedBound = rlim_t{1} << 20U;
  const int soft_limit = static_cast<int>(std::min(limited ? open_files.rlim_cur : kUnlimitedBound, kUnlimitedBound));
  return std::max(soft_limit, highest_open_fd() + 1);
}

// The scratch directory the caller lifeline's hook removes; empty for none.
static fs::path lifeline_scratch_dir;
static bool lifeline_owns_whole_dir = false;

static bool path_is_same_or_ancestor(const fs::path &ancestor, const fs::path &descendant) {
  if (ancestor.empty() || descendant.empty()) {
    return false;
  }
  const fs::path rel = descendant.lexically_relative(ancestor);
  return !rel.empty() && *rel.begin() != "..";
}

static bool is_safe_private_scratch_dir(const fs::path &dir, bool explicit_lifeline) {
  if (dir.empty()) {
    return false;
  }
  fs::path norm = dir.lexically_normal();
  while (!norm.empty() && norm.filename().empty() && norm != norm.root_path()) {
    norm = norm.parent_path();
  }
  if (norm.empty() || norm == norm.root_path()) {
    return false;
  }
  std::error_code ec_dir;
  const fs::path canonical = fs::weakly_canonical(norm, ec_dir);
  if (ec_dir || canonical.empty() || canonical == canonical.root_path()) {
    return false;
  }
  std::error_code ec_tmp_raw, ec_tmp;
  const fs::path raw_tmp = fs::temp_directory_path(ec_tmp_raw);
  const fs::path sys_tmp = ec_tmp_raw ? fs::path{} : fs::weakly_canonical(raw_tmp, ec_tmp);
  if (!ec_tmp_raw && !ec_tmp && !sys_tmp.empty() && path_is_same_or_ancestor(canonical, sys_tmp)) {
    return false;
  }
  std::error_code ec_cwd_raw, ec_cwd;
  const fs::path raw_cwd = fs::current_path(ec_cwd_raw);
  const fs::path cwd = ec_cwd_raw ? fs::path{} : fs::weakly_canonical(raw_cwd, ec_cwd);
  if (!ec_cwd_raw && !ec_cwd && !cwd.empty() && path_is_same_or_ancestor(canonical, cwd)) {
    return false;
  }
  if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') {
    std::error_code ec_home;
    const fs::path home_canon = fs::weakly_canonical(fs::path(home), ec_home);
    if (!ec_home && !home_canon.empty() && path_is_same_or_ancestor(canonical, home_canon)) {
      return false;
    }
  }
  const std::string name = canonical.filename().string();
  if (name.rfind("autkit_", 0) == 0) {
    return true;
  }
  if (explicit_lifeline && !ec_tmp_raw && !ec_tmp && !sys_tmp.empty() && canonical != sys_tmp &&
      path_is_same_or_ancestor(sys_tmp, canonical)) {
    return true;
  }
  return false;
}

// The caller died (caller_lifeline.hpp): stop the Desauto runs and remove the caller's scratch directory before the
// helper exits, rather than computing for nobody.
static void stop_desauto_runs_and_remove_scratch() {
  DesautoProcessState &state = desauto_process_state();
  const std::lock_guard<std::mutex> lock(state.supervisors_mutex);
  for (const pid_t pid : state.supervisors) {
    ::killpg(pid, SIGKILL);
  }
  cleanup_files(state.owned_scratch_files);
  if (!lifeline_scratch_dir.empty()) {
    if (lifeline_owns_whole_dir) {
      std::error_code ignored;
      fs::remove_all(lifeline_scratch_dir, ignored);
    } else {
      ::rmdir(lifeline_scratch_dir.c_str());
    }
  }
}

// For a helper started with a caller lifeline (--lifeline-fd, or the runner's AUTKIT_LIFELINE_FD): the caller holds
// the write end of that pipe and owns `scratch_dir` (empty: none). At end-of-file the helper stops its Desauto runs,
// removes the scratch directory and exits.
static void watch_caller_lifeline(int fd, const fs::path &scratch_dir, bool explicit_lifeline) {
  lifeline_scratch_dir = scratch_dir;
  lifeline_owns_whole_dir = is_safe_private_scratch_dir(scratch_dir, explicit_lifeline);
  if (autkit_watch_caller_lifeline(fd, stop_desauto_runs_and_remove_scratch) != 0) {
    throw std::invalid_argument("--lifeline-fd is not an open descriptor");
  }
}

// The summed physical footprint of the processes in group `pgid`, in bytes: ri_phys_footprint on macOS (resident,
// compressed and swapped pages), resident plus swapped pages on Linux, and 0 where it is unknown. Pages a fork still
// shares copy-on-write with its parent are charged to the parent alone, as macOS does: on Linux `forked_copy`, a fork
// that has not exec'd (Desauto's supervisor), is charged its private and swapped pages from smaps_rollup, or its
// resident and swapped pages where that cannot be read. The helper runner's watchdog charges the same pages.
static std::uint64_t process_group_footprint_bytes(pid_t pgid, pid_t forked_copy = 0) {
  std::uint64_t total = 0U;
#if defined(__APPLE__)
  (void)forked_copy;  // ri_phys_footprint already leaves copy-on-write pages to the parent
  std::vector<pid_t> pids(4096);
  const int count = ::proc_listpgrppids(pgid, pids.data(), static_cast<int>(pids.size() * sizeof(pid_t)));
  for (int i = 0; i < count && i < static_cast<int>(pids.size()); ++i) {
    rusage_info_v2 info{};
    if (::proc_pid_rusage(pids[static_cast<std::size_t>(i)], RUSAGE_INFO_V2, reinterpret_cast<rusage_info_t *>(&info)) ==
        0) {
      total += info.ri_phys_footprint;
    }
  }
#elif defined(__linux__)
  const std::string forked_name = forked_copy > 0 ? std::to_string(static_cast<long long>(forked_copy)) : std::string();
  DIR *proc = ::opendir("/proc");
  if (proc == nullptr) {
    return 0U;
  }
  while (const struct dirent *entry = ::readdir(proc)) {
    const std::string name = entry->d_name;
    if (name.empty() || name.find_first_not_of("0123456789") != std::string::npos) {
      continue;
    }
    std::ifstream stat_file("/proc/" + name + "/stat");
    std::string stat;
    if (!std::getline(stat_file, stat)) {
      continue;
    }
    // Fields after the parenthesised command: state, ppid, pgrp.
    const std::size_t rparen = stat.rfind(')');
    if (rparen == std::string::npos) {
      continue;
    }
    std::istringstream fields(stat.substr(rparen + 1U));
    std::string state;
    long long ppid = 0;
    long long group = 0;
    if (!(fields >> state >> ppid >> group) || group != static_cast<long long>(pgid)) {
      continue;
    }
    std::string line;
    if (name == forked_name) {
      std::ifstream rollup("/proc/" + name + "/smaps_rollup");
      bool read_rollup = false;
      while (std::getline(rollup, line)) {
        if (line.rfind("Private_Clean:", 0) == 0 || line.rfind("Private_Dirty:", 0) == 0 ||
            line.rfind("Swap:", 0) == 0) {
          std::istringstream value(line.substr(line.find(':') + 1U));
          unsigned long long kib = 0U;
          if (value >> kib) {
            total += static_cast<std::uint64_t>(kib) * 1024U;
            read_rollup = true;
          }
        }
      }
      if (read_rollup) {
        continue;
      }
    }
    std::ifstream status_file("/proc/" + name + "/status");
    while (std::getline(status_file, line)) {
      if (line.rfind("VmRSS:", 0) == 0 || line.rfind("VmSwap:", 0) == 0) {
        std::istringstream value(line.substr(line.find(':') + 1U));
        unsigned long long kib = 0U;
        if (value >> kib) {
          total += static_cast<std::uint64_t>(kib) * 1024U;
        }
      }
    }
  }
  ::closedir(proc);
#else
  (void)pgid;
  (void)forked_copy;
#endif
  return total;
}

// A Desauto run the memory watchdog stopped returns this code.
static constexpr int kDesautoMemoryStopped = 125;

// The footprint a helper may always reach (HELPER_MEMORY_FLOOR_BYTES in Python): its limit is the run's memory
// budget, at least this, since a budget meant for the run's data can sit below what a started process needs.
static constexpr std::uint64_t kHelperMemoryFloorBytes = 64ULL << 20U;

static std::uint64_t helper_memory_limit_bytes(std::uint64_t budget_bytes) {
  return budget_bytes == 0U ? 0U : std::max(budget_bytes, kHelperMemoryFloorBytes);
}

// What a helper stopped at `limit_bytes` passed, in the Python runner's words (helper_memory_message): the call's
// memory budget, or, when that sat below the floor, the limit and the budget both.
static std::string helper_memory_bound_text(std::uint64_t limit_bytes, std::uint64_t budget_bytes) {
  const std::string limit_mb = std::to_string(limit_bytes >> 20U);
  if (budget_bytes >= limit_bytes) {
    return "the call's memory budget of " + limit_mb + " MB";
  }
  return "the helper limit of " + limit_mb + " MB (the call's memory budget of " + std::to_string(budget_bytes >> 20U) +
         " MB, raised to the " + std::to_string(kHelperMemoryFloorBytes >> 20U) + " MB floor any helper may reach)";
}

// The shortest wait between two footprint readings (_WATCHDOG_MIN_POLL_SEC in Python): a macOS reading asks the kernel
// for the group's few processes, a Linux one reads all of /proc.
#if defined(__APPLE__)
static constexpr double kHelperWatchdogMinWaitSec = 0.002;
#else
static constexpr double kHelperWatchdogMinWaitSec = 0.01;
#endif

// The wait before the next footprint reading of a watched helper (_watchdog_wait_sec in Python): half the time its
// headroom lasts at the growth last seen, at least 2 GiB/s, between kHelperWatchdogMinWaitSec and 100 ms.
static double helper_watchdog_wait_sec(std::uint64_t used, std::uint64_t limit, double growth_bytes_per_sec) {
  const double rate = std::max(growth_bytes_per_sec, 2.0 * static_cast<double>(1ULL << 30U));
  const double headroom = used >= limit ? 0.0 : static_cast<double>(limit - used);
  return std::clamp(0.5 * headroom / rate, kHelperWatchdogMinWaitSec, 0.1);
}

static int run_desauto_spawn(const std::string &desauto_cmd,
                             const std::vector<fs::path> &scratch_paths,
                             const fs::path &cwd,
                             const std::string &code_spec,
                             const std::string &vec_spec,
                             const std::string &out_name,
                             const fs::path &log_file,
                             double timeout_sec,
                             int desauto_base_size,
                             int desauto_strong_gens,
                             int desauto_reduce_threshold,
                             int desauto_max_word_length,
                             const std::string &known_subgroup_spec = std::string(),
                             std::uint64_t memory_budget_bytes = 0U,
                             std::uint64_t *memory_footprint_bytes = nullptr,
                             bool matrix_mode = false) {
  int log_fd = ::open(log_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (log_fd < 0) {
    throw std::runtime_error("cannot open desauto log file: " + log_file.string());
  }

  std::vector<std::string> args = {desauto_cmd};
  args.push_back(matrix_mode ? "-matrix" : "-code");
  args.push_back("-q");
  args.push_back("-i");
  if (!known_subgroup_spec.empty()) {
    args.push_back("-k:" + known_subgroup_spec);
  }
  if (desauto_base_size > 0) {
    args.push_back("-mb:" + std::to_string(desauto_base_size));
  }
  if (desauto_strong_gens > 0) {
    args.push_back("-g:" + std::to_string(desauto_strong_gens));
  }
  if (desauto_reduce_threshold > 0) {
    args.push_back("-r:" + std::to_string(desauto_reduce_threshold));
  }
  if (desauto_max_word_length > 0) {
    args.push_back("-mw:" + std::to_string(desauto_max_word_length));
  }
  if (!matrix_mode) {
    args.push_back(code_spec);
  }
  args.push_back(vec_spec);
  args.push_back(out_name);
  std::vector<char *> argv;
  argv.reserve(args.size() + 1);
  for (std::string &a : args) {
    argv.push_back(const_cast<char *>(a.c_str()));
  }
  argv.push_back(nullptr);

  // Everything the supervisor needs is prepared before fork: after it, the
  // child may make only async-signal-safe calls.
  const std::string cwd_text = cwd.string();
  std::vector<std::string> scratch_text;
  std::vector<const char *> scratch;
  scratch_text.reserve(scratch_paths.size());
  scratch.reserve(scratch_paths.size());
  for (const fs::path &path : scratch_paths) {
    scratch_text.push_back(path.string());
  }
  for (const std::string &path : scratch_text) {
    scratch.push_back(path.c_str());
  }
  // execvp is not async-signal-safe, so its search is prepared here and the
  // child walks it with execv (exec_desauto_candidates): a bare name is joined
  // with every PATH entry in order (the system default path when PATH is
  // unset). Nothing is canonicalised, so a symlinked wrapper locates its
  // siblings from the name it was invoked by, and relative and empty entries
  // (the current directory) stay relative: the child resolves them after it
  // changes to `cwd`, as execvp there would.
  std::vector<std::string> candidate_text;
  if (native_common::has_slash(desauto_cmd)) {
    candidate_text.push_back(desauto_cmd);
  } else {
    std::string search_path;
    if (const char *path_env = std::getenv("PATH")) {
      search_path = path_env;
    } else {
      const std::size_t size = ::confstr(_CS_PATH, nullptr, 0);
      std::string fallback(size, '\0');
      if (size > 0U && ::confstr(_CS_PATH, fallback.data(), size) == size) {
        fallback.resize(size - 1U);
        search_path = fallback;
      } else {
        search_path = "/usr/bin:/bin";
      }
    }
    std::size_t start = 0U;
    for (;;) {
      const std::size_t end = search_path.find(':', start);
      const std::string entry = search_path.substr(start, end == std::string::npos ? std::string::npos : end - start);
      // "./name" rather than "name", so the /bin/sh fallback runs this file
      // instead of searching PATH for it.
      candidate_text.push_back((fs::path(entry.empty() ? "." : entry) / desauto_cmd).string());
      if (end == std::string::npos) {
        break;
      }
      start = end + 1U;
    }
  }
  std::vector<const char *> candidates;
  candidates.reserve(candidate_text.size());
  for (const std::string &candidate : candidate_text) {
    candidates.push_back(candidate.c_str());
  }
  // The /bin/sh fallback argv: sh, the candidate, then Desauto's arguments.
  std::string shell_name = "sh";
  std::vector<char *> shell_argv;
  shell_argv.reserve(argv.size() + 1U);
  shell_argv.push_back(shell_name.data());
  shell_argv.push_back(nullptr);
  shell_argv.insert(shell_argv.end(), argv.begin() + 1, argv.end());
  // Spawns are serialized from the lifeline's creation to the fork, so the
  // descriptor scan below sees every other spawn's lifeline and the
  // supervisor closes it.
  DesautoProcessState &proc_state = desauto_process_state();
  std::unique_lock<std::mutex> spawning(proc_state.spawn_mutex);
  int lifeline[2];
#if defined(__linux__) && defined(O_CLOEXEC)
  if (::pipe2(lifeline, O_CLOEXEC) != 0) {
    ::close(log_fd);
    throw std::runtime_error("cannot create the desauto lifeline pipe");
  }
#else
  if (::pipe(lifeline) != 0) {
    ::close(log_fd);
    throw std::runtime_error("cannot create the desauto lifeline pipe");
  }
  ::fcntl(lifeline[0], F_SETFD, FD_CLOEXEC);
  ::fcntl(lifeline[1], F_SETFD, FD_CLOEXEC);
#endif
  try {
    register_desauto_lifeline(lifeline[1]);
  } catch (...) {
    ::close(log_fd);
    ::close(lifeline[0]);
    ::close(lifeline[1]);
    throw;
  }
  const int max_fd = descriptor_close_bound();
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(log_fd);
    ::close(lifeline[0]);
    unregister_desauto_lifeline(lifeline[1]);
    ::close(lifeline[1]);
    throw std::runtime_error("fork failed for desauto");
  }
  if (pid == 0) {
    // Both sides put the supervisor in its own process group (the classic
    // race-free pattern): whichever call runs first, the group exists before
    // the parent can signal it. On macOS/XNU, concurrent setpgid(pid, pid) in
    // the parent and setpgid(0, 0) in the child can return EPERM to the child
    // when the parent's call places it into group `pid`.
    if (::setpgid(0, 0) < 0 && ::getpgrp() != ::getpid()) {
      for (int attempt = 0; attempt < 16 && ::getpgrp() != ::getpid(); ++attempt) {
        if (::setpgid(0, 0) == 0) {
          break;
        }
      }
      if (::getpgrp() != ::getpid()) {
        _exit(kDesautoSupervisorSetupFailed);
      }
    }
    supervise_desauto(lifeline[0], log_fd, max_fd, cwd_text.c_str(), candidates, argv.data(), shell_argv.data(),
                      scratch);
  }
  // The child has not exec'd and is not reaped, so this cannot fail.
  ::setpgid(pid, pid);
  spawning.unlock();
  ::close(log_fd);
  ::close(lifeline[0]);

  // Desauto runs in the supervisor's process group. On every exit from this
  // function (the timeout and exceptions included) that group is killed while
  // the unreaped supervisor still reserves its id, then the supervisor is
  // reaped, so nothing it started outlives the call. The lifeline closes only
  // after that, so the supervisor never mistakes a normal return for the
  // spawner's death.
  struct ChildReaper {
    pid_t pid;
    int lifeline;
    bool reaped = false;
    int reap() {
      {
        DesautoProcessState &state = desauto_process_state();
        const std::lock_guard<std::mutex> lock(state.supervisors_mutex);
        state.supervisors.erase(
            std::remove(state.supervisors.begin(), state.supervisors.end(), pid),
            state.supervisors.end());
      }
      ::killpg(pid, SIGKILL);
      int status = 0;
      while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
      }
      // A child the supervisor was forking when the signal arrived can miss
      // it; the group id stays reserved while such a member lives, so a
      // second signal reaches it (and fails harmlessly when none is left).
      ::killpg(pid, SIGKILL);
      reaped = true;
      unregister_desauto_lifeline(lifeline);
      ::close(lifeline);
      return status;
    }
    ~ChildReaper() {
      if (!reaped) {
        reap();
      }
    }
  } reaper{pid, lifeline[1]};
  {
    const std::lock_guard<std::mutex> lock(proc_state.supervisors_mutex);
    proc_state.supervisors.push_back(pid);
  }

  const auto t0 = autkit_clock::Clock::now();
  // The memory watchdog reads the group's footprint while the supervisor is unreaped (its group id is then this
  // run's) and stops the group at the budget, timer or not: first kHelperWatchdogMinWaitSec after the spawn, then as
  // helper_watchdog_wait_sec says, sooner the closer the group is to the limit.
  const bool watched = memory_budget_bytes > 0U;
  double next_footprint_check = kHelperWatchdogMinWaitSec;
  double last_footprint_check = 0.0;
  std::uint64_t last_footprint = 0U;
  // Sleep about a sixteenth of the time already waited (20 us to 5 ms): a
  // short Desauto run is reaped within microseconds and a long one is polled
  // rarely, with at most ~6% added wait.
  for (;;) {
    siginfo_t info {};
    const int waited = ::waitid(P_PID, static_cast<id_t>(pid), &info,
                                WEXITED | WNOWAIT | (timeout_sec > 0.0 || watched ? WNOHANG : 0));
    if (waited < 0 && errno == EINTR) {
      continue;
    }
    if (waited < 0) {
      throw std::runtime_error("waitid failed for desauto");
    }
    if (info.si_pid == pid) {
      break;
    }
    const double elapsed = std::chrono::duration<double>(autkit_clock::Clock::now() - t0).count();
    if (timeout_sec > 0.0 && elapsed >= timeout_sec) {
      return 124;
    }
    if (watched && elapsed >= next_footprint_check) {
      const std::uint64_t used = process_group_footprint_bytes(pid, pid);
      if (used > memory_budget_bytes) {
        if (memory_footprint_bytes != nullptr) {
          *memory_footprint_bytes = used;
        }
        return kDesautoMemoryStopped;  // the reaper kills the group and reaps the supervisor
      }
      const double growth =
          elapsed > last_footprint_check && used > last_footprint
              ? static_cast<double>(used - last_footprint) / (elapsed - last_footprint_check)
              : 0.0;
      last_footprint_check = elapsed;
      last_footprint = used;
      next_footprint_check = elapsed + helper_watchdog_wait_sec(used, memory_budget_bytes, growth);
    }
    long long sleep_us = std::clamp<long long>(static_cast<long long>(elapsed * 1e6 / 16.0), 20, 5000);
    if (watched) {
      sleep_us = std::min<long long>(
          sleep_us, std::max<long long>(20, static_cast<long long>((next_footprint_check - elapsed) * 1e6)));
    }
    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
  }
  const int status = reaper.reap();
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  if (WIFSIGNALED(status)) {
    return 128 + WTERMSIG(status);
  }
  return 1;
}

// ============================================================================
// §7. JSON Result & Telemetry Serialization
// ============================================================================

// The headline weight distribution uses the same metric the search used to
// pick `retained_weight_classes`: block support for every tb > 1 layout. The
// Hamming view is emitted separately as `hamming_weight_counts`.
static const WeightCountHistogram &headline_weight_counts(
    const AutomorphismRunResult &result) {
  return result.tb > 1 ? result.tb_weight_counts : result.weight_counts;
}

static const char *headline_weight_metric(const AutomorphismRunResult &result) {
  return result.tb > 1 ? "block-support" : "hamming";
}

static void emit_weight_counts_json(std::ostream &os,
                                    const WeightCountHistogram &weight_counts) {
  bool first = true;
  for (std::size_t weight = 0U; weight < weight_counts.size(); ++weight) {
    if (weight_counts[weight] == 0U) {
      continue;
    }
    if (!first) {
      os << ",";
    }
    first = false;
    os << "\"" << weight << "\":" << weight_counts[weight];
  }
}

static void emit_weight_classes_json(std::ostream &os,
                                     const WeightCountHistogram &weight_counts) {
  bool first = true;
  for (std::size_t weight = 0U; weight < weight_counts.size(); ++weight) {
    if (weight_counts[weight] == 0U) {
      continue;
    }
    if (!first) {
      os << ",";
    }
    first = false;
    os << weight;
  }
}

static void emit_memory_and_exhaustive_disclosure_json(
    std::ostream &os,
    const AutomorphismRunResult &result) {
  os << ",\"memory_budget_requested_mb\":"
     << result.memory_budget_requested_mb
     << ",\"memory_budget_mb\":" << result.memory_budget_mb
     << ",\"memory_budget_bytes\":" << result.memory_budget_bytes
     << ",\"memory_budget_source\":\""
     << json_escape(result.memory_budget_source) << "\""
     << ",\"memory_budget_defaulted\":"
     << (result.memory_budget_defaulted ? "true" : "false")
     << ",\"memory_budget_scope\":\"run-core-owned-native-heap-after-input-construction;input-owner-counted-live;caller-transport-and-thread-stacks-excluded\""
     << ",\"basis_memory_preflight_checked\":"
     << (result.basis_memory_preflight_checked ? "true" : "false")
     << ",\"basis_memory_preflight_feasible\":"
     << (result.basis_memory_preflight_feasible ? "true" : "false")
     << ",\"basis_memory_bytes_estimate\":"
     << result.basis_memory_bytes_estimate
     << ",\"exhaustive_preflight_checked\":"
     << (result.exhaustive_preflight_checked ? "true" : "false")
     << ",\"exhaustive_preflight_feasible\":"
     << (result.exhaustive_preflight_feasible ? "true" : "false")
     << ",\"exhaustive_memory_bytes_estimate\":"
     << result.exhaustive_memory_bytes_estimate
     << ",\"exhaustive_memory_payload_serialization_bytes\":"
     << result.exhaustive_memory_payload_serialization_bytes
     << ",\"exhaustive_memory_result_transport_bytes\":"
     << result.exhaustive_memory_result_transport_bytes
     << ",\"exhaustive_memory_transport_peak_bytes\":"
     << result.exhaustive_memory_transport_peak_bytes
     << ",\"exhaustive_memory_budget_bytes\":"
     << result.memory_budget_bytes
     << ",\"exhaustive_state_count\":"
     << result.exhaustive_state_count
     << ",\"heuristic_memory_preflight_checked\":"
     << (result.heuristic_memory_preflight_checked ? "true" : "false")
     << ",\"heuristic_memory_preflight_feasible\":"
     << (result.heuristic_memory_preflight_feasible ? "true" : "false")
     << ",\"heuristic_memory_bytes_estimate\":"
     << result.heuristic_memory_bytes_estimate
     << ",\"heuristic_memory_fixed_bytes\":"
     << result.heuristic_memory_fixed_bytes
     << ",\"heuristic_memory_per_retained_row_bytes\":"
     << result.heuristic_memory_per_retained_row_bytes
     << ",\"heuristic_memory_payload_serialization_fixed_bytes\":"
     << result.heuristic_memory_payload_serialization_fixed_bytes
     << ",\"heuristic_memory_result_transport_per_retained_row_bytes\":"
     << result.heuristic_memory_result_transport_per_retained_row_bytes
     << ",\"heuristic_memory_budget_row_capacity\":"
     << result.heuristic_memory_budget_row_capacity
     << ",\"heuristic_memory_retained_row_capacity\":"
     << result.heuristic_memory_retained_row_capacity
     << ",\"heuristic_memory_requested_workers\":"
     << result.heuristic_memory_requested_workers
     << ",\"heuristic_memory_planned_workers\":"
     << result.heuristic_memory_planned_workers
     << ",\"heuristic_memory_scope\":\"max(native-search-drain,native-capture,native-json,python-json-parse,python-bytes-copy);decoded-native-input-counted;original-caller-buffer-and-thread-stacks-excluded\""
     << ",\"block_augmentation_preflight_checked\":"
     << (result.block_augmentation_preflight_checked ? "true" : "false")
     << ",\"block_augmentation_preflight_feasible\":"
     << (result.block_augmentation_preflight_feasible ? "true" : "false")
     << ",\"block_augmentation_memory_bytes_estimate\":"
     << result.block_augmentation_memory_bytes_estimate
     << ",\"block_augmentation_b_matrix_bytes\":"
     << result.block_augmentation_b_matrix_bytes;
  // Each preflight discloses its plan only when it ran.
  if (result.fallback_memory_preflight_checked) {
    os << ",\"fallback_memory_preflight_checked\":"
       << (result.fallback_memory_preflight_checked ? "true" : "false")
       << ",\"fallback_memory_preflight_feasible\":"
       << (result.fallback_memory_preflight_feasible ? "true" : "false")
       << ",\"fallback_memory_bytes_estimate\":"
       << result.fallback_memory_bytes_estimate
       << ",\"fallback_memory_live_matrix_bytes\":"
       << result.fallback_memory_live_matrix_bytes
       << ",\"fallback_memory_low_weight_auxiliary_bytes\":"
       << result.fallback_memory_low_weight_auxiliary_bytes
       << ",\"fallback_memory_low_weight_runtime_auxiliary_bytes\":"
       << result.fallback_memory_low_weight_runtime_auxiliary_bytes
       << ",\"fallback_memory_result_class_copy_bytes\":"
       << result.fallback_memory_result_class_copy_bytes
       << ",\"fallback_memory_histogram_bytes\":"
       << result.fallback_memory_histogram_bytes
       << ",\"fallback_memory_runtime_histogram_bytes\":"
       << result.fallback_memory_runtime_histogram_bytes
       << ",\"fallback_memory_result_histogram_bytes\":"
       << result.fallback_memory_result_histogram_bytes
       << ",\"fallback_memory_dense_rows\":"
       << result.fallback_memory_dense_rows
       << ",\"fallback_memory_dense_bytes\":"
       << result.fallback_memory_dense_bytes
       << ",\"fallback_memory_payload_serialization_bytes\":"
       << result.fallback_memory_payload_serialization_bytes
       << ",\"fallback_memory_result_transport_bytes\":"
       << result.fallback_memory_result_transport_bytes
       << ",\"fallback_memory_transport_peak_bytes\":"
       << result.fallback_memory_transport_peak_bytes
       << ",\"fallback_memory_core_live_bytes\":"
       << result.fallback_memory_core_live_bytes
       << ",\"fallback_memory_core_native_blob_bytes\":"
       << result.fallback_memory_core_native_blob_bytes
       << ",\"fallback_memory_core_store_scratch_bytes\":"
       << result.fallback_memory_core_store_scratch_bytes
       << ",\"fallback_memory_core_dump_scratch_bytes\":"
       << result.fallback_memory_core_dump_scratch_bytes
       << ",\"fallback_memory_core_result_phase_peak_bytes\":"
       << result.fallback_memory_core_result_phase_peak_bytes
       << ",\"fallback_memory_core_dump_live_bytes\":"
       << result.fallback_memory_core_dump_live_bytes
       << ",\"fallback_memory_core_dump_phase_peak_bytes\":"
       << result.fallback_memory_core_dump_phase_peak_bytes
       << ",\"fallback_memory_core_phase_peak_bytes\":"
       << result.fallback_memory_core_phase_peak_bytes
       << ",\"fallback_memory_backend_cayley_buffer_bytes\":"
       << result.fallback_memory_backend_cayley_buffer_bytes
       << ",\"fallback_memory_backend_cayley_phase_peak_bytes\":"
       << result.fallback_memory_backend_cayley_phase_peak_bytes
       << ",\"fallback_memory_post_core_surviving_input_bytes\":"
       << result.fallback_memory_post_core_surviving_input_bytes
       << ",\"fallback_memory_post_core_result_state_bytes\":"
       << result.fallback_memory_post_core_result_state_bytes
       << ",\"fallback_memory_post_core_json_text_bytes\":"
       << result.fallback_memory_post_core_json_text_bytes
       << ",\"fallback_memory_post_core_phase_peak_bytes\":"
       << result.fallback_memory_post_core_phase_peak_bytes
       << ",\"fallback_memory_binding_parsed_payload_bytes\":"
       << result.fallback_memory_binding_parsed_payload_bytes
       << ",\"fallback_memory_binding_parse_phase_peak_bytes\":"
       << result.fallback_memory_binding_parse_phase_peak_bytes
       << ",\"fallback_memory_binding_native_json_source_bytes\":"
       << result.fallback_memory_binding_native_json_source_bytes
       << ",\"fallback_memory_binding_python_json_source_bytes\":"
       << result.fallback_memory_binding_python_json_source_bytes
       << ",\"fallback_memory_binding_json_sources_released_before_blob_copy\":"
       << (result.fallback_memory_binding_json_sources_released_before_blob_copy
               ? "true"
               : "false")
       << ",\"fallback_memory_binding_native_blob_bytes\":"
       << result.fallback_memory_binding_native_blob_bytes
       << ",\"fallback_memory_binding_python_blob_bytes\":"
       << result.fallback_memory_binding_python_blob_bytes
       << ",\"fallback_memory_binding_copy_phase_peak_bytes\":"
       << result.fallback_memory_binding_copy_phase_peak_bytes
       << ",\"fallback_memory_backend_live_bytes\":"
       << result.fallback_memory_backend_live_bytes
       << ",\"fallback_memory_backend_text_owner_bytes\":"
       << result.fallback_memory_backend_text_owner_bytes
       << ",\"fallback_memory_backend_order_scratch_bytes\":"
       << result.fallback_memory_backend_order_scratch_bytes
       << ",\"fallback_memory_backend_order_text_bytes\":"
       << result.fallback_memory_backend_order_text_bytes
       << ",\"fallback_memory_backend_generator_outer_bytes\":"
       << result.fallback_memory_backend_generator_outer_bytes
       << ",\"fallback_memory_backend_generator_inner_bytes\":"
       << result.fallback_memory_backend_generator_inner_bytes
       << ",\"fallback_memory_backend_result_phase_peak_bytes\":"
       << result.fallback_memory_backend_result_phase_peak_bytes
       << ",\"fallback_memory_basis_owner_reused\":"
       << (result.fallback_memory_preflight_checked &&
                   result.fallback_memory_preflight_feasible
               ? "true"
               : "false")
       << ",\"fallback_memory_scope\":\"max(core-result,core-dump,cayley-writer,bounded-backend-result,post-core-native-json,binding-native+python-json-parse,binding-native+python-bytes-copy);basis-owner-transfer-and-generator-prefix-use-move-only-storage\"";
  }
  if (result.known_subgroup_schedule_preflight_checked ||
      result.known_subgroup_memory_preflight_checked) {
    os << ",\"known_subgroup_schedule_preflight_checked\":"
       << (result.known_subgroup_schedule_preflight_checked ? "true" : "false")
       << ",\"known_subgroup_schedule_preflight_feasible\":"
       << (result.known_subgroup_schedule_preflight_feasible ? "true" : "false")
       << ",\"known_subgroup_schedule_memory_bytes_estimate\":"
       << result.known_subgroup_schedule_memory_bytes_estimate
       << ",\"known_subgroup_schedule_encoded_bytes\":"
       << result.known_subgroup_schedule_encoded_bytes
       << ",\"known_subgroup_schedule_decoded_bytes\":"
       << result.known_subgroup_schedule_decoded_bytes
       << ",\"known_subgroup_schedule_loader_scratch_bytes\":"
       << result.known_subgroup_schedule_loader_scratch_bytes
       << ",\"known_subgroup_schedule_row_count\":"
       << result.known_subgroup_schedule_row_count
       << ",\"known_subgroup_schedule_outer_old_capacity_bytes\":"
       << result.known_subgroup_schedule_outer_old_capacity_bytes
       << ",\"known_subgroup_schedule_outer_new_capacity_bytes\":"
       << result.known_subgroup_schedule_outer_new_capacity_bytes
       << ",\"known_subgroup_schedule_outer_growth_transient_bytes\":"
       << result.known_subgroup_schedule_outer_growth_transient_bytes
       << ",\"known_subgroup_memory_preflight_checked\":"
       << (result.known_subgroup_memory_preflight_checked ? "true" : "false")
       << ",\"known_subgroup_memory_preflight_feasible\":"
       << (result.known_subgroup_memory_preflight_feasible ? "true" : "false")
       << ",\"known_subgroup_memory_bytes_estimate\":"
       << result.known_subgroup_memory_bytes_estimate
       << ",\"known_subgroup_memory_live_bytes\":"
       << result.known_subgroup_memory_live_bytes
       << ",\"known_subgroup_memory_schedule_bytes\":"
       << result.known_subgroup_memory_schedule_bytes
       << ",\"known_subgroup_memory_schedule_decode_phase_peak_bytes\":"
       << result.known_subgroup_memory_schedule_decode_phase_peak_bytes
       << ",\"known_subgroup_memory_hash_table_entries\":"
       << result.known_subgroup_memory_hash_table_entries
       << ",\"known_subgroup_memory_hash_table_bytes\":"
       << result.known_subgroup_memory_hash_table_bytes
       << ",\"known_subgroup_memory_row_action_bytes\":"
       << result.known_subgroup_memory_row_action_bytes
       << ",\"known_subgroup_memory_permuted_row_bytes\":"
       << result.known_subgroup_memory_permuted_row_bytes
       << ",\"known_subgroup_memory_output_buffer_bytes\":"
       << result.known_subgroup_memory_output_buffer_bytes
       << ",\"known_subgroup_memory_writer_phase_peak_bytes\":"
       << result.known_subgroup_memory_writer_phase_peak_bytes
       << ",\"known_subgroup_memory_cayley_output_buffer_bytes\":"
       << result.known_subgroup_memory_cayley_output_buffer_bytes
       << ",\"known_subgroup_memory_cayley_phase_peak_bytes\":"
       << result.known_subgroup_memory_cayley_phase_peak_bytes
       << ",\"known_subgroup_memory_backend_result_phase_peak_bytes\":"
       << result.known_subgroup_memory_backend_result_phase_peak_bytes
       << ",\"known_subgroup_streaming_writer\":"
       << (result.known_subgroup_streaming_writer ? "true" : "false")
       << ",\"known_subgroup_backend_launch_attempted\":"
       << (result.known_subgroup_backend_launch_attempted ? "true" : "false")
       << ",\"known_subgroup_memory_scope\":\"max(single-open-immutable-snapshot+exact-flat-schedule,known-subgroup-writer,cayley-writer,bounded-backend-result);zero-schedule-outer-owner;one-sequential-cayley-buffer\"";
  }
  os << ",\"backend_result_memory_preflight_checked\":"
     << (result.backend_result_memory_preflight_checked ? "true" : "false")
     << ",\"backend_result_memory_preflight_feasible\":"
     << (result.backend_result_memory_preflight_feasible ? "true" : "false")
     << ",\"backend_result_memory_budget_bytes\":"
     << result.backend_result_memory_budget_bytes
     << ",\"backend_result_memory_live_bytes\":"
     << result.backend_result_memory_live_bytes
     << ",\"backend_result_file_bytes\":"
     << result.backend_result_file_bytes
     << ",\"backend_result_text_owner_bytes\":"
     << result.backend_result_text_owner_bytes
     << ",\"backend_result_order_scratch_bytes\":"
     << result.backend_result_order_scratch_bytes
     << ",\"backend_result_order_text_bytes\":"
     << result.backend_result_order_text_bytes
     << ",\"backend_result_generator_count\":"
     << result.backend_result_generator_count
     << ",\"backend_result_retained_generator_count\":"
     << result.backend_result_retained_generator_count
     << ",\"backend_result_generator_outer_bytes\":"
     << result.backend_result_generator_outer_bytes
     << ",\"backend_result_generator_inner_bytes\":"
     << result.backend_result_generator_inner_bytes
     << ",\"backend_result_generator_json_text_bytes\":"
     << result.backend_result_generator_json_text_bytes
     << ",\"backend_result_generator_python_graph_bytes\":"
     << result.backend_result_generator_python_graph_bytes
     << ",\"backend_result_post_core_transport_base_bytes\":"
     << result.backend_result_post_core_transport_base_bytes
     << ",\"backend_result_binding_parse_base_bytes\":"
     << result.backend_result_binding_parse_base_bytes
     << ",\"backend_result_binding_copy_base_bytes\":"
     << result.backend_result_binding_copy_base_bytes
     << ",\"backend_result_order_phase_peak_bytes\":"
     << result.backend_result_order_phase_peak_bytes
     << ",\"backend_result_generator_phase_peak_bytes\":"
     << result.backend_result_generator_phase_peak_bytes
     << ",\"backend_result_post_core_transport_phase_peak_bytes\":"
     << result.backend_result_post_core_transport_phase_peak_bytes
     << ",\"backend_result_binding_parse_phase_peak_bytes\":"
     << result.backend_result_binding_parse_phase_peak_bytes
     << ",\"backend_result_binding_copy_phase_peak_bytes\":"
     << result.backend_result_binding_copy_phase_peak_bytes
     << ",\"backend_result_parser_peak_bytes\":"
     << result.backend_result_parser_peak_bytes
     << ",\"backend_result_memory_phase_peak_bytes\":"
     << result.backend_result_memory_phase_peak_bytes
     << ",\"backend_result_memory_scope\":\"max(parser-order,parser-exact-flat-prefix,post-core-generator-json,binding-two-json-sources+python-generator-graph,binding-blob-copy);cli-generator-json-streamed-no-full-json-or-python-graph-owner;zero-byte-input-owner;all-generators-count-validated;zero-generator-copy\"";
  if (result.known_subgroup_generators_supplied >= 0) {
    os << ",\"known_subgroup_generators_supplied\":"
       << result.known_subgroup_generators_supplied
       << ",\"known_subgroup_generators_used\":"
       << result.known_subgroup_generators_used
       << ",\"known_subgroup_generators_dropped\":"
       << result.known_subgroup_generators_dropped;
  }
  if (!result.fallback_memory_transport_route.empty()) {
    os << ",\"fallback_memory_transport_route\":\""
       << json_escape(result.fallback_memory_transport_route) << "\"";
  }
  if (!result.fallback_memory_winning_phase.empty()) {
    os << ",\"fallback_memory_winning_phase\":\""
       << json_escape(result.fallback_memory_winning_phase) << "\"";
  }
  if (!result.known_subgroup_memory_winning_phase.empty()) {
    os << ",\"known_subgroup_memory_winning_phase\":\""
       << json_escape(result.known_subgroup_memory_winning_phase) << "\"";
  }
  if (!result.exhaustive_skipped_reason.empty()) {
    os << ",\"exhaustive_skipped_reason\":\""
       << json_escape(result.exhaustive_skipped_reason) << "\"";
  }
  if (!result.heuristic_memory_refusal_reason.empty()) {
    os << ",\"heuristic_memory_refusal_reason\":\""
       << json_escape(result.heuristic_memory_refusal_reason) << "\"";
  }
  if (!result.block_augmentation_refusal_reason.empty()) {
    os << ",\"block_augmentation_refusal_reason\":\""
       << json_escape(result.block_augmentation_refusal_reason) << "\"";
  }
  if (!result.fallback_memory_refusal_reason.empty()) {
    os << ",\"fallback_memory_refusal_reason\":\""
       << json_escape(result.fallback_memory_refusal_reason) << "\"";
  }
  if (!result.known_subgroup_schedule_refusal_reason.empty()) {
    os << ",\"known_subgroup_schedule_refusal_reason\":\""
       << json_escape(result.known_subgroup_schedule_refusal_reason) << "\"";
  }
  if (!result.known_subgroup_memory_refusal_reason.empty()) {
    os << ",\"known_subgroup_memory_refusal_reason\":\""
       << json_escape(result.known_subgroup_memory_refusal_reason) << "\"";
  }
  if (!result.backend_result_memory_refusal_reason.empty()) {
    os << ",\"backend_result_memory_refusal_reason\":\""
       << json_escape(result.backend_result_memory_refusal_reason) << "\"";
  }
}

// A search that stops on its time cutoff reports a usable, truncated result:
// every row it kept is finalized and returned.
static void emit_low_weight_cutoff_json(std::ostream &os,
                                        const AutomorphismRunResult &result) {
  const bool cutoff = result.low_weight_stop_reason == "timeout";
  os << ",\"result_truncated\":"
     << (cutoff || result.accumulation_cap_hit ? "true" : "false");
  if (cutoff) {
    os << ",\"low_weight_timeout_status\":\"search-cutoff\""
       << ",\"low_weight_class_complete\":false"
       << ",\"deadline_exceeded\":false";
  }
}

static void emit_native_low_weight_disclosure_json(
  std::ostream &os,
    const AutomorphismRunResult &result) {
  os << ",\"lw_search_representation\":\""
     << low_weight::raw_search_representation(result.tb)
     << "\"";
  if (result.two_block_tripled_lift) {
    os << ",\"lw_internal_search_representation\":\"tripled-isometry\"";
  }
  os
     << ",\"seed\":" << result.seed
     << ",\"timeline_collection_enabled\":"
     << (result.timeline_collection_enabled ? "true" : "false")
     << ",\"native_params\":{"
     << "\"seed\":" << result.seed
     << ",\"threads\":" << result.parsed_threads
     << ",\"workerThreadBudget\":" << result.parsed_worker_thread_budget
     << ",\"trials\":" << result.trials
     << ",\"stabTrials\":" << result.stab_trials
     << ",\"stabTarget\":" << result.stab_target
     << ",\"lowWeightTimeoutSec\":" << result.low_weight_timeout_sec
     << ",\"maxExhaustiveRows\":" << result.max_exhaustive_rows
     << ",\"maxVectors\":" << result.max_vectors
     << ",\"lowWeightClassCount\":" << result.low_weight_class_count
     << ",\"tb\":" << result.tb
     << ",\"memoryBudgetRequestedMb\":"
     << result.memory_budget_requested_mb
     << ",\"memoryBudgetMb\":" << result.memory_budget_mb
     << ",\"memoryBudgetBytes\":" << result.memory_budget_bytes
     << ",\"memoryBudgetSource\":\""
     << json_escape(result.memory_budget_source) << "\""
     << ",\"memoryBudgetDefaulted\":"
     << (result.memory_budget_defaulted ? "true" : "false")
     << ",\"heuristicMemoryPlannedWorkers\":"
     << result.heuristic_memory_planned_workers
     << ",\"heuristicMemoryBudgetRowCapacity\":"
     << result.heuristic_memory_budget_row_capacity
     << ",\"heuristicMemoryRetainedRowCapacity\":"
     << result.heuristic_memory_retained_row_capacity
     << ",\"memoryGuardRows\":" << result.memory_guard_rows
     << "}";
  // Scalar timings are collected regardless of optional timeline logging.
  // Leave them absent for paths that never entered the measured search.
  if (result.native_search_sec > 0.0) {
    os << ",\"native_search_sec\":" << result.native_search_sec
       << ",\"native_drain_sec\":" << result.native_drain_sec
       << ",\"native_timing_complete\":true";
  }
  if (!result.search_timelines.empty()) {
    low_weight::write_search_timeline_fields(os, result.search_timelines);
  }
  os << ",\"low_weight_stop_detail\":\""
     << json_escape(result.low_weight_stop_detail) << "\""
     << ",\"low_weight_accumulation_cap_applicable\":"
     << (result.accumulation_cap_applicable ? "true" : "false")
     << ",\"low_weight_accumulation_cap_scope\":\""
     << (result.accumulation_cap_applicable
             ? "persistent-global-distinct-row-store"
             : "not-applicable")
     << "\""
     << ",\"low_weight_accumulation_cap_rows\":"
     << result.accumulation_cap_rows
     << ",\"low_weight_accumulation_cap_source\":\""
     << json_escape(result.accumulation_cap_source) << "\""
     << ",\"low_weight_accumulation_cap_components\":{"
     << "\"max_vectors_rows\":"
     << result.accumulation_max_vectors_rows
     << ",\"memory_budget_rows\":"
     << result.accumulation_memory_budget_rows
     << ",\"memory_guard_rows\":"
     << result.accumulation_memory_guard_rows
     << "}"
     << ",\"low_weight_accumulated_rows_at_stop\":"
     << result.accumulated_rows_at_stop
     << ",\"low_weight_memory_guard_evicted_rows\":"
     << result.memory_guard_evicted_rows
     << ",\"low_weight_memory_guard_reject_weight\":"
     << result.memory_guard_reject_weight
     << ",\"low_weight_accumulation_cap_hit\":"
     << (result.accumulation_cap_hit ? "true" : "false");
}

// Weight-class summary shared by the ok payload and the partial_low_weight
// disclosure: the headline, Hamming, and block-support histograms, the
// retained and rank-supporting classes, and the class-filter row accounting.
// Emits from the "weight_counts" key through the closing bracket of
// "tb_weight_classes_found"; the caller closes the enclosing object.
static void emit_weight_class_summary_json(std::ostream &os,
                                           const AutomorphismRunResult &result) {
  os << ",\"weight_counts\":{";
  emit_weight_counts_json(os, headline_weight_counts(result));
  os << "},\"weight_count_metric\":\"" << headline_weight_metric(result) << "\""
     << ",\"occurrence_weight_counts\":{";
  emit_weight_counts_json(os, result.occurrence_weight_counts);
  os << "},\"occurrence_weight_count_metric\":\""
     << (result.tb > 1 ? "block-support" : "hamming") << "\""
     << ",\"occurrence_weight_counts_exact_to\":" << result.occurrence_exact_to
     << ",\"weight_classes_found\":[";
  emit_weight_classes_json(os, headline_weight_counts(result));
  os << "],\"hamming_weight_counts\":{";
  emit_weight_counts_json(os, result.weight_counts);
  os << "},\"hamming_weight_classes_found\":[";
  emit_weight_classes_json(os, result.weight_counts);
  os << "],\"retained_weight_classes\":";
  native_common::print_json_int_row(os, result.retained_weight_classes);
  os << ",\"native_class_retention_applied\":"
     << (result.native_class_retention_applied ? "true" : "false")
     << ",\"discarded_non_retained_weight_rows\":" << result.discarded_non_retained_weight_rows
     // This key asserts that a completion pass ran on the lowest class and
     // that the completed set spans the input rank. The native lane runs no
     // completion pass, so the value is `false`.
     << ",\"completed_lowest_class_spans_input_rank\":false"
     << ",\"lowest_class_span_rank\":" << result.lowest_class_span_rank
     << ",\"stable_rank_support_applied\":"
     << (result.stable_rank_support_applied ? "true" : "false")
     << ",\"rank_supporting_weight_classes\":";
  native_common::print_json_int_row(os, result.rank_supporting_weight_classes);
  os << ",\"rank_support_span_rank\":" << result.rank_support_span_rank
     << ",\"accepted_rows_before_class_filter\":" << result.accepted_rows_before_class_filter
     << ",\"accepted_rows_after_class_filter\":" << result.accepted_rows_after_class_filter
     << ",\"accepted_rows_before_completion\":" << result.accepted_rows_after_class_filter
     << ",\"tb_weight_counts\":{";
  emit_weight_counts_json(os, result.tb_weight_counts);
  os << "},\"tb_weight_count_metric\":\""
     << (result.tb > 1 ? "block-support" : "hamming")
     << "\",\"tb_weight_classes_found\":[";
  emit_weight_classes_json(os, result.tb_weight_counts);
  os << "]";
  if (!result.exhaustive_weight_counts.empty()) {
    os << ",\"exhaustive_weight_counts\":{";
    emit_weight_counts_json(os, result.exhaustive_weight_counts);
    os << "},\"exhaustive_weight_count_metric\":\"" << (result.tb > 1 ? "block-support" : "hamming") << "\"";
  }
}

static void emit_automorphisms_result_json(std::ostream &os, const AutomorphismRunResult &result) {
  if (!result.ok) {
    os << "{\"status\":\"error\",\"message\":\"" << json_escape(result.message) << "\""
       << ",\"requested_threads\":" << result.requested_threads
       << ",\"effective_threads\":" << result.effective_threads;
    emit_memory_and_exhaustive_disclosure_json(os, result);
    if (result.return_code != 0) {
      os << ",\"return_code\":" << result.return_code;
    }
    if (!result.desauto_cmd.empty()) {
      os << ",\"desauto_cmd\":\"" << json_escape(result.desauto_cmd) << "\"";
    }
    if (result.desauto_base_size != 0) {
      os << ",\"desauto_base_size\":" << result.desauto_base_size;
    }
    if (result.desauto_strong_gens != 0) {
      os << ",\"desauto_strong_gens\":" << result.desauto_strong_gens;
    }
    if (result.desauto_reduce_threshold != 0) {
      os << ",\"desauto_reduce_threshold\":" << result.desauto_reduce_threshold;
    }
    if (result.desauto_max_word_length != 0) {
      os << ",\"desauto_max_word_length\":" << result.desauto_max_word_length;
    }
    if (result.desauto_mode != "code") {
      os << ",\"desauto_mode\":\"" << json_escape(result.desauto_mode) << "\"";
    }
    if (!result.log_excerpt.empty()) {
      os << ",\"log\":\"" << json_escape(result.log_excerpt) << "\"";
    }
    if (!result.hint.empty()) {
      os << ",\"hint\":\"" << json_escape(result.hint) << "\"";
    }
    if (result.helper_memory_footprint_bytes != 0U) {
      os << ",\"helper_memory_footprint_bytes\":" << result.helper_memory_footprint_bytes
         << ",\"helper_memory_budget_bytes\":" << result.memory_budget_bytes
         << ",\"helper_memory_limit_bytes\":" << helper_memory_limit_bytes(result.memory_budget_bytes);
    }
    if (result.rows_in != 0U || result.rows_basis != 0U || result.rows_v != 0U ||
        result.cols != 0U || !result.weight_counts.empty() || !result.tb_weight_counts.empty()) {
      os << ",\"partial_low_weight\":{"
         << "\"completed\":" << (result.rows_v != 0U ? "true" : "false")
         << ",\"rows_in\":" << result.rows_in
         << ",\"rows_basis\":" << result.rows_basis
         << ",\"rows_v\":" << result.rows_v
         << ",\"cols\":" << result.cols
         << ",\"tb\":" << result.tb
         << ",\"method\":\"" << json_escape(result.method) << "\""
         << ",\"native_lw_mode\":\"" << json_escape(result.lw_mode) << "\""
         << ",\"heuristic_ge_backend\":\"" << json_escape(result.heuristic_ge_backend) << "\""
         << ",\"requested_threads\":" << result.requested_threads
         << ",\"effective_threads\":" << result.effective_threads
         << ",\"trials\":" << result.trials
         << ",\"stab_trials\":" << result.stab_trials
         << ",\"stab_target\":" << result.stab_target
         << ",\"unique_target\":" << result.unique_target
         << ",\"unique_target_weight\":" << result.unique_target_weight
         << ",\"unique_target_reached_sec\":" << result.unique_target_reached_sec
         << ",\"unique_target_reached_trials\":" << result.unique_target_reached_trials
         << ",\"saturation_target\":" << result.saturation_target
         << ",\"saturation_min_hits\":" << result.saturation_min_hits
         << ",\"incomplete_estimate\":"
         << (std::isfinite(result.incomplete_estimate) ? result.incomplete_estimate : -1.0)
         << ",\"coupon_estimate\":" << (std::isfinite(result.coupon_estimate) ? result.coupon_estimate : -1.0)
         << ",\"missing_estimate\":" << (std::isfinite(result.missing_estimate) ? result.missing_estimate : -1.0)
         << ",\"low_weight_rows_below_min_hits\":" << result.rows_below_min_hits
         << ",\"windowed_hits\":" << (result.windowed_hits ? "true" : "false")
         << ",\"saturation_classes\":" << low_weight::saturation_classes_json(result.saturation_classes)
         << ",\"low_weight_timeout_sec\":" << result.low_weight_timeout_sec
         << ",\"low_weight_timeout_scope\":\""
         << (result.native_search_sec > 0.0 ? "native-search-including-seed-setup" : "not-applicable")
         << "\""
         << ",\"max_exhaustive_rows\":" << result.max_exhaustive_rows
         << ",\"max_vectors\":" << result.max_vectors
         << ",\"low_weight_class_count\":" << result.low_weight_class_count
         << ",\"max_vectors_class_cap_bypassed\":"
         << (result.max_vectors_class_cap_bypassed ? "true" : "false")
         << ",\"rank_frontier_retention_applied\":"
         << (result.rank_frontier_retention_applied ? "true" : "false")
         << ",\"rank_frontier_weight\":" << result.rank_frontier_weight
         << ",\"rank_frontier_pruned_rows\":" << result.rank_frontier_pruned_rows
         << ",\"low_weight_trials_done\":" << result.low_weight_trials_done
         << ",\"low_weight_batches_done\":" << result.low_weight_batches_done
         << ",\"low_weight_stable_batches\":" << result.low_weight_stable_batches
         << ",\"low_weight_stability_enabled\":"
         << (result.low_weight_stability_enabled ? "true" : "false")
         << ",\"low_weight_active_weight_count\":" << result.low_weight_active_weight_count
         << ",\"low_weight_stop_reason\":\"" << json_escape(result.low_weight_stop_reason) << "\"";
      emit_low_weight_cutoff_json(os, result);
      emit_native_low_weight_disclosure_json(os, result);
      os << ",\"heuristic_merge_reserve\":" << (result.heuristic_merge_reserve ? "true" : "false")
         << ",\"includeBasisRows\":" << (result.include_basis_rows ? "true" : "false")
         << ",\"rankAwareExit\":" << (result.rank_aware_exit ? "true" : "false")
         << ",\"adaptive\":" << (result.adaptive ? "true" : "false")
         << ",\"time_heuristic_sec\":" << result.time_heuristic_sec;
      emit_weight_class_summary_json(os, result);
      os << "}";
    }
    os << "}\n";
    return;
  }

  os << "{\"status\":\"ok\""
     << ",\"order\":\"" << result.order << "\""
     << ",\"generator_count\":" << result.generator_count
     << ",\"generators\":";
  native_common::print_json_int_matrix(os, result.generators);
  os << ",\"generators_truncated\":" << (result.generators_truncated ? "true" : "false")
     << ",\"rows_in\":" << result.rows_in
     << ",\"rows_basis\":" << result.rows_basis
     << ",\"rows_v\":" << result.rows_v
     << ",\"cols\":" << result.cols
     << ",\"tb\":" << result.tb
     << ",\"add_b\":" << (result.add_b ? "true" : "false")
     << ",\"add_b_to_checks\":" << (result.add_b_to_checks ? "true" : "false")
     << ",\"bitslice64\":" << (result.bitslice64 ? "true" : "false")
     << ",\"bitslice_min_cols\":" << result.bitslice_min_cols
     << ",\"adaptive_weight_trials\":" << (result.adaptive_weight_trials ? "true" : "false")
     << ",\"fixed_duration\":" << (result.fixed_duration ? "true" : "false")
     << ",\"ge_merge\":\"" << (result.ge_merge_at_end ? "end" : "batch") << "\""
     << ",\"ge_worker_rows_held\":" << result.ge_worker_rows_held
     << ",\"ge_worker_rows_stored\":" << result.ge_worker_rows_stored
     << ",\"ge_worker_rows_dropped\":" << result.ge_worker_rows_dropped
     << ",\"random_ge_pair_scan\":{\"enabled\":" << (result.pair_scan_enabled ? "true" : "false")
     << ",\"reason\":\"" << result.pair_scan_reason << "\",\"gain\":";
  // An infinite gain (no information set meets the bound's support in one column) is null.
  if (std::isfinite(result.pair_scan_gain)) {
    os << result.pair_scan_gain;
  } else {
    os << "null";
  }
  os << ",\"cost\":" << result.pair_scan_cost << ",\"pairs_weighed\":" << result.pair_scan_weighed
     << ",\"pairs_offered\":" << result.pair_scan_offered
     << ",\"stopped_at_trial\":" << result.pair_scan_stopped_at << ",\"stop_reason\":\""
     << result.pair_scan_stop_reason << "\",\"planned_columns\":" << result.pair_scan_planned_columns
     << ",\"planned_bytes\":" << result.pair_scan_planned_bytes << "}"
     << ",\"exhaustive_lazy_unpack\":"
     << (result.exhaustive_lazy_unpack ? "true" : "false")
     << ",\"requested_threads\":" << result.requested_threads
     << ",\"effective_threads\":" << result.effective_threads
     << ",\"trials\":" << result.trials
     << ",\"stab_trials\":" << result.stab_trials
     << ",\"stab_target\":" << result.stab_target
     << ",\"unique_target\":" << result.unique_target
     << ",\"unique_target_weight\":" << result.unique_target_weight
     << ",\"unique_target_reached_sec\":" << result.unique_target_reached_sec
     << ",\"unique_target_reached_trials\":" << result.unique_target_reached_trials
     << ",\"saturation_target\":" << result.saturation_target
     << ",\"saturation_min_hits\":" << result.saturation_min_hits
     << ",\"incomplete_estimate\":" << (std::isfinite(result.incomplete_estimate) ? result.incomplete_estimate : -1.0)
     << ",\"coupon_estimate\":" << (std::isfinite(result.coupon_estimate) ? result.coupon_estimate : -1.0)
     << ",\"missing_estimate\":" << (std::isfinite(result.missing_estimate) ? result.missing_estimate : -1.0)
     << ",\"low_weight_rows_below_min_hits\":" << result.rows_below_min_hits
     << ",\"windowed_hits\":" << (result.windowed_hits ? "true" : "false")
     << ",\"saturation_classes\":" << low_weight::saturation_classes_json(result.saturation_classes)
     << ",\"low_weight_timeout_sec\":" << result.low_weight_timeout_sec
     << ",\"low_weight_timeout_scope\":\""
     << (result.native_search_sec > 0.0 ? "native-search-including-seed-setup" : "not-applicable")
     << "\""
     << ",\"max_exhaustive_rows\":" << result.max_exhaustive_rows
     << ",\"max_vectors\":" << result.max_vectors
     << ",\"low_weight_class_count\":" << result.low_weight_class_count
     << ",\"max_vectors_class_cap_bypassed\":"
     << (result.max_vectors_class_cap_bypassed ? "true" : "false")
     << ",\"rank_frontier_retention_applied\":"
     << (result.rank_frontier_retention_applied ? "true" : "false")
     << ",\"rank_frontier_weight\":" << result.rank_frontier_weight
     << ",\"rank_frontier_pruned_rows\":" << result.rank_frontier_pruned_rows
     << ",\"low_weight_trials_done\":" << result.low_weight_trials_done
     << ",\"low_weight_batches_done\":" << result.low_weight_batches_done
     << ",\"low_weight_stable_batches\":" << result.low_weight_stable_batches
     << ",\"low_weight_stability_enabled\":"
     << (result.low_weight_stability_enabled ? "true" : "false")
     << ",\"low_weight_active_weight_count\":" << result.low_weight_active_weight_count
     << ",\"low_weight_stop_reason\":\"" << json_escape(result.low_weight_stop_reason) << "\"";
  emit_memory_and_exhaustive_disclosure_json(os, result);
  emit_low_weight_cutoff_json(os, result);
  emit_native_low_weight_disclosure_json(os, result);
  os << ",\"heuristic_merge_reserve\":" << (result.heuristic_merge_reserve ? "true" : "false")
     << ",\"includeBasisRows\":" << (result.include_basis_rows ? "true" : "false")
     << ",\"rankAwareExit\":" << (result.rank_aware_exit ? "true" : "false")
     << ",\"adaptive\":" << (result.adaptive ? "true" : "false")
     << ",\"native_lw_mode\":\"" << result.lw_mode << "\""
     << ",\"heuristic_ge_backend\":\"" << result.heuristic_ge_backend << "\""
     << ",\"memory_guard_rows\":" << result.memory_guard_rows
     << ",\"backend\":\"" << result.backend << "\""
     << ",\"backend_method\":\"" << result.backend_method << "\""
     << ",\"method\":\"" << result.method << "\""
     << ",\"time_heuristic_sec\":" << result.time_heuristic_sec
     << ",\"time_desauto_sec\":" << result.time_desauto_sec
     << ",\"time_backend_total_sec\":" << result.time_backend_total_sec
     << ",\"time_backend_compute_sec\":" << result.time_backend_compute_sec
     << ",\"time_backend_io_write_sec\":" << result.time_backend_io_write_sec
     << ",\"time_backend_io_read_sec\":" << result.time_backend_io_read_sec
     << ",\"desauto_timeout_sec\":" << result.desauto_timeout_sec
     << ",\"desauto_base_size\":" << result.desauto_base_size
     << ",\"desauto_strong_gens\":" << result.desauto_strong_gens
     << ",\"desauto_reduce_threshold\":" << result.desauto_reduce_threshold
     << ",\"desauto_max_word_length\":" << result.desauto_max_word_length
     << ",\"desauto_mode\":\"" << json_escape(result.desauto_mode) << "\"";
  os << ",\"time_total_sec\":" << result.time_total_sec;
  emit_weight_class_summary_json(os, result);
  if (result.codeword_output_native_direct) {
    os << ",\"codeword_output_native_direct\":true"
       << ",\"codeword_output_path\":\"" << json_escape(result.codeword_output_path) << "\""
       << ",\"codeword_output_rows\":" << result.codeword_output_rows
       << ",\"codeword_output_storage\":\"" << json_escape(result.codeword_output_storage) << "\""
       << ",\"codeword_output_bytes\":" << result.codeword_output_bytes
       << ",\"codeword_output_packed_row_bytes\":" << result.codeword_output_packed_row_bytes
       << ",\"codeword_output_compression\":\"" << json_escape(result.codeword_output_compression) << "\"";
  }
  if (result.profile_enabled) {
    os << ",\"profile\":{\"peak_rss_mb\":" << result.peak_rss_mb << "}";
  }
  os << "}\n";
}

// ============================================================================
// §8. CLI Usage & Argument Parsing
// ============================================================================

static void usage() {
  std::cout
      << "Usage: automorphisms --matrix <file> [options]\n"
      << "Options:\n"
      << "  --vectors <file>            optional explicit invariant vectors matrix\n"
      << "  --backend <desauto|none>    automorphism backend (default: desauto)\n"
      << "  --desauto <path>            desauto executable path (default: repo-local third_party/leon/desauto when available, otherwise desauto)\n"
      << "  --desauto-bundled           --desauto names autkit's bundled Leon build: small codes may use the\n"
         "                              in-process solver instead (an explicit --desauto otherwise always runs)\n"
      << "  --desauto-unchecked         --desauto is not yet smoke-checked: when the in-process solver declines,\n"
         "                              stop with \"desauto needs a checked helper\" instead of launching it\n"
      << "  --desauto-mode <code|matrix> Leon desauto mode: code (default, Aut(C) meet Stab(V)) or matrix (Stab(V))\n"
      << "  --desauto-base-size <int>   pass -mb:<int> to Leon desauto for larger Schreier bases (default: 0=disabled)\n"
      << "  --tmp-dir <dir>             scratch directory (default: the system temporary directory)\n"
      << "  --desauto-timeout-sec <sec> hard timeout for desauto child process, 0 disables (default: 0)\n"
      << "  --desauto-strong-gens <int> pass -g:<int> to Leon desauto (default: 0=disabled)\n"
      << "  --desauto-reduce-threshold <int> pass -r:<int> to Leon desauto (default: 0=disabled)\n"
      << "  --desauto-max-word-length <int> pass -mw:<int> to Leon desauto (default: 0=disabled)\n"
      << "  --known-subgroup-cols <path>  column permutations (one per line, 0-based images)\n"
      << "                                known to lie in Aut(code); extended by their induced\n"
      << "                                action on the invariant rows and passed to desauto -k:\n"
      << "  --dump-vectors <file>       dump low-weight vector matrix in text-binary format\n"
      << "  --trials <int>              random-GE outer budget; 0 is unbounded (default: 0)\n"
      << "  --stab-trials <int>         random-GE batch size (default: 40); also caps its\n"
         "                              worker concurrency, since a batch dispatches at most one\n"
         "                              worker per trial (see --threads)\n"
      << "  --stab-target <int>         stability target; 0 disables stability stopping (default: 0)\n"
      << "  --unique-target <int>       stop at N unique codewords of --unique-target-weight (0 disables)\n"
      << "  --unique-target-weight <int> target weight class for --unique-target\n"
      << "  --saturation-target <float> stop when the one-more test < target (0 disables)\n"
      << "  --saturation-min-hits <int> hits each retained row needs before a saturation stop (default: "
      << low_weight::kSaturationMinRowHits << ")\n"
      << "  --windowed-hits <0|1>       on a CC walk, count a row once per walk window for the saturation stop\n"
         "                              (default: 1)\n"
      << "  --pair-scan <0|1|auto>      Lee-Brickell (p=2) pair pass on full random-GE trials\n"
      << "  --low-weight-timeout-sec <sec> wall-clock timeout for low-weight search, 0 disables\n"
         "                              (default: "
      << autkit_generated::kLowWeightTimeoutSec
      << "; pass a timer, --trials, --stab-target, or --saturation-target)\n"
      << "  --max-exhaustive-rows <int> exhaustive threshold on independent rank (default: " << autkit_generated::kMaxExhaustiveRows << ")\n"
      << "  --max-vectors <int>         soft low-weight vector budget; 0 disables (default: 0)\n"
      << "  --low-weight-class-count <int> retain N lowest positive classes plus the rank-support frontier; 0 keeps the frontier\n"
      << "  --weight-floor <int>        exhaustive mode: retain only classes of metric weight >= N (default: 0)\n"
      << "  --weight-ceiling <int>      exhaustive mode: retain only classes of metric weight <= N; 0 is unbounded\n"
      << "  --max-json-generators <int> max generators emitted in JSON (-1: all, default: 64)\n"
      << "  --lw-mode <random-ge|external|exhaustive> low-weight vector mode (default: random-ge)\n"
      << "  --memory-budget-mb <int>    admission/planning budget in MiB for the modeled native\n"
         "                              allocations; 0 selects the RAM-derived safety default. It refuses a\n"
         "                              run whose pre-run estimate does not fit, sizes the worker count,\n"
         "                              and derives a retained-row cap. It is NOT an RSS bound: measured\n"
         "                              process RSS can exceed it several-fold. Use a cgroup or ulimit\n"
         "                              to bound RSS\n"
      << "  --memory-guard-rows <int>   extra row guard below the budget-derived capacity; heaviest\n"
         "                              classes are evicted at the guard (default: 0, budget only)\n"
      << "  --perm-schedule <file>      optional fixed permutation schedule for random-GE search\n"
      << "  --bitslice-min-cols <int>   min columns to enable bitsliced packed GE (default: 192)\n"
      << "  --threads <int>             worker threads (0 => available CPUs, -1 => all hardware threads);\n"
         "                              effective_threads reports the widest dispatch that ran\n"
      << "  --worker-thread-budget <n>  random-GE outer-scheduler ceiling for --threads 0\n"
      << "  --progress                  draw a throttled progress bar on stderr (trials %, lowest class + hits, ETA)\n"
      << "  --cc-walk                   opt-in Canteaut-Chabaud random-GE walk (Python geUpdate=\"cc1\")\n"
      << "  --tb <int>                  block count for symplectic constraints and diagnostics (default: 1)\n"
      << "  --add-b                     append B constraints to invariant vectors\n"
      << "  --add-b-to-checks           append B constraints to check/code rows\n"
      << "  --bitslice64                enable bitsliced packed GE path for m<=64 (default)\n"
      << "  --no-bitslice64             disable bitsliced packed GE path\n"
      << "  --include-basis-rows        seed the supplied generator rows into the random-GE\n"
         "                              retained store before the batch loop (default)\n"
      << "  --no-include-basis-rows     exclude them from the search; search-only diagnostic\n"
      << "  --adaptive-weight-trials    adapt random-GE trial batches by weight growth (default)\n"
      << "  --no-adaptive-weight-trials disable adaptive weight trial batching\n"
      << "  --exhaustive-lazy-unpack      defer unpacking exhaustive packed vectors until needed\n"
      << "  --no-exhaustive-lazy-unpack   disable deferred unpacking of exhaustive vectors (default)\n"
      << "  --fixed-duration            ignore random-GE's stability and exhausted-class stops: run until\n"
         "                              the trial budget, the time cutoff or a capacity stop\n"
      << "  --ge-merge <batch|end>      random-GE merge lane: batch (one shared store after every batch) or end\n"
         "                              (worker-local stores merged once at the stop; requires --fixed-duration\n"
         "                              and is its default)\n"
      << "  --heuristic-merge-reserve   reserve destination buckets before random-GE merge\n"
      << "  --no-heuristic-merge-reserve disable destination reserve step in random-GE merge\n"
      << "  --rank-aware-exit           allow rank-spanning stability stop when stab-target is 0\n"
      << "  --no-rank-aware-exit        disable rank-spanning stability stop when stab-target is 0 (default)\n"
      << "  --seed <int>                RNG seed (default: 7)\n"
      << "  --adaptive                  use adaptive heuristic parameters\n"
      << "  --profile                   emit extra timing/memory profile fields in JSON\n"
      << "  --keep-temp                 keep intermediate Cayley files\n"
      << "  --lifeline-fd <fd>          caller-held pipe; at end-of-file stop, remove --tmp-dir and exit\n"
      << "  --quiet                     print JSON only (default)\n"
      << "  --verbose                   print status messages to stderr\n"
      << "  --help                      show this message\n";
}

static bool parse_args(
    int argc,
    char **argv,
    Config &cfg,
    std::string &err,
    const automorphism_core::RunOptions *prepared_options) {
  if (argc <= 1) {
    usage();
    err = "missing arguments";
    return false;
  }
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const std::string &name) -> std::string {
      return require_cli_value(i, argc, argv, name);
    };
    try {
      if (arg == "--matrix") {
        cfg.matrix_path = need_value(arg);
      } else if (arg == "--vectors") {
        cfg.vectors_path = need_value(arg);
      } else if (arg == "--dump-vectors") {
        cfg.dump_vectors_path = need_value(arg);
      } else if (arg == "--backend") {
        cfg.backend = need_value(arg);
      } else if (arg == "--desauto") {
        cfg.desauto_path = need_value(arg);
        cfg.desauto_path_explicit = true;
      } else if (arg == "--desauto-bundled") {
        cfg.desauto_bundled = true;
      } else if (arg == "--desauto-unchecked") {
        cfg.desauto_unchecked = true;
      } else if (arg == "--desauto-mode") {
        const std::string mode = need_value(arg);
        if (mode != "code" && mode != "matrix") {
          throw std::invalid_argument("--desauto-mode must be code or matrix");
        }
        cfg.desauto_mode = mode;
      } else if (arg == "--desauto-base-size") {
        cfg.desauto_base_size = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--tmp-dir") {
        cfg.tmp_dir = need_value(arg);
      } else if (arg == "--desauto-timeout-sec") {
        cfg.desauto_timeout_sec = parse_ascii_double(
            need_value(arg), 0.0, std::numeric_limits<double>::max(), arg);
      } else if (arg == "--desauto-strong-gens") {
        cfg.desauto_strong_gens = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--desauto-reduce-threshold") {
        cfg.desauto_reduce_threshold = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--desauto-max-word-length") {
        cfg.desauto_max_word_length = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--known-subgroup-cols") {
        cfg.known_subgroup_cols_path = need_value(arg);
      } else if (arg == "--trials") {
        cfg.trials = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--stab-trials") {
        cfg.stab_trials = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--stab-target") {
        cfg.stab_target = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--unique-target") {
        cfg.unique_target = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--unique-target-weight") {
        cfg.unique_target_weight = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--saturation-target") {
        cfg.saturation_target = parse_ascii_double(
            need_value(arg), 0.0, std::numeric_limits<double>::max(), arg);
      } else if (arg == "--saturation-min-hits") {
        cfg.saturation_min_hits = parse_ascii_int(need_value(arg), 1, 255, arg);
      } else if (arg == "--windowed-hits") {
        cfg.windowed_hits = parse_ascii_int(need_value(arg), 0, 1, arg) != 0;
      } else if (arg == "--pair-scan") {
        const std::string val = need_value(arg);
        if (val == "auto") {
          cfg.pair_scan_override = -1;
        } else if (val == "1") {
          cfg.pair_scan_override = 1;
        } else if (val == "0") {
          cfg.pair_scan_override = 0;
        } else {
          throw std::invalid_argument("--pair-scan must be 0, 1, or auto");
        }
      } else if (arg == "--low-weight-timeout-sec") {
        cfg.low_weight_timeout_sec = parse_ascii_double(
            need_value(arg), 0.0, std::numeric_limits<double>::max(), arg);
      } else if (arg == "--max-exhaustive-rows") {
        cfg.max_exhaustive_rows = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--max-vectors") {
        cfg.max_vectors = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--low-weight-class-count") {
        cfg.low_weight_class_count = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--weight-floor") {
        cfg.weight_floor = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--weight-ceiling") {
        cfg.weight_ceiling = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--max-json-generators") {
        cfg.max_json_generators = parse_ascii_int(
            need_value(arg), -1, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--lw-mode") {
        cfg.lw_mode = need_value(arg);
      } else if (arg == "--memory-budget-mb") {
        cfg.memory_budget_requested_mb = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
        cfg.memory_budget_defaulted = cfg.memory_budget_requested_mb == 0;
        cfg.memory_budget_mb = cfg.memory_budget_requested_mb;
      } else if (arg == "--memory-budget-defaulted") {
        // Internal transport-provenance flag: Python already resolved its
        // public zero request to the finite value carried immediately before
        // this flag. Preserve requested/effective distinction in JSON.
        cfg.memory_budget_requested_mb = 0;
        cfg.memory_budget_defaulted = true;
      } else if (arg == "--memory-guard-rows") {
        cfg.memory_guard_rows = static_cast<long long>(parse_ascii_i64(
            need_value(arg), 0, std::numeric_limits<long long>::max(), arg));
      } else if (arg == "--perm-schedule") {
        cfg.perm_schedule_path = need_value(arg);
      } else if (arg == "--bitslice-min-cols") {
        cfg.bitslice_min_cols = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--progress") {
        cfg.show_progress = true;
      } else if (arg == "--cc-walk") {
        cfg.resolved_ge_update_mode = low_weight::GeUpdateMode::CanteautChabaud;
      } else if (arg == "--threads") {
        cfg.threads = parse_ascii_int(
            need_value(arg), -1, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--worker-thread-budget") {
        cfg.worker_thread_budget = parse_ascii_int(
            need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--tb") {
        cfg.tb = parse_ascii_int(
            need_value(arg), 1, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--add-b") {
        cfg.add_b = true;
      } else if (arg == "--add-b-to-checks") {
        cfg.add_b_to_checks = true;
      } else if (arg == "--bitslice64") {
        cfg.use_bitslice64 = true;
      } else if (arg == "--no-bitslice64") {
        cfg.use_bitslice64 = false;
      } else if (arg == "--adaptive-weight-trials") {
        cfg.adaptive_weight_trials = true;
      } else if (arg == "--no-adaptive-weight-trials") {
        cfg.adaptive_weight_trials = false;
      } else if (arg == "--fixed-duration") {
        cfg.fixed_duration = true;
      } else if (arg == "--ge-merge") {
        const std::string mode = need_value(arg);
        if (mode != "batch" && mode != "end") {
          throw std::invalid_argument("--ge-merge must be batch or end");
        }
        cfg.ge_merge = mode;
      } else if (arg == "--exhaustive-lazy-unpack") {
        cfg.exhaustive_lazy_unpack = true;
      } else if (arg == "--no-exhaustive-lazy-unpack") {
        cfg.exhaustive_lazy_unpack = false;
      } else if (arg == "--heuristic-merge-reserve") {
        cfg.heuristic_merge_reserve = true;
      } else if (arg == "--no-heuristic-merge-reserve") {
        cfg.heuristic_merge_reserve = false;
      } else if (arg == "--include-basis-rows") {
        cfg.include_basis_rows = true;
      } else if (arg == "--no-include-basis-rows") {
        cfg.include_basis_rows = false;
      } else if (arg == "--rank-aware-exit") {
        cfg.rank_aware_exit = true;
      } else if (arg == "--no-rank-aware-exit") {
        cfg.rank_aware_exit = false;
      } else if (arg == "--seed") {
        cfg.seed = parse_ascii_u64(
            need_value(arg), 0ULL, std::numeric_limits<std::uint64_t>::max(), arg);
      } else if (arg == "--adaptive") {
        cfg.adaptive = true;
      } else if (arg == "--profile") {
        cfg.profile = true;
      } else if (arg == "--keep-temp") {
        cfg.keep_temp = true;
      } else if (arg == "--lifeline-fd") {
        cfg.lifeline_fd = parse_ascii_int(need_value(arg), 0, std::numeric_limits<int>::max(), arg);
      } else if (arg == "--quiet") {
        cfg.quiet = true;
      } else if (arg == "--verbose") {
        cfg.quiet = false;
      } else if (arg == "--help" || arg == "-h") {
        usage();
        std::exit(0);
      } else {
        throw std::runtime_error("unknown argument: " + arg);
      }
    } catch (const std::exception &ex) {
      err = ex.what();
      return false;
    }
  }

  if (cfg.matrix_path.empty()) {
    err = "--matrix is required";
    return false;
  }
  if (cfg.backend != "desauto" && cfg.backend != "none") {
    err = "--backend must be one of: desauto, none";
    return false;
  }
  if (cfg.desauto_mode == "matrix" && !cfg.known_subgroup_cols_path.empty()) {
    err = "--known-subgroup-cols is only supported with --desauto-mode code";
    return false;
  }
  if (cfg.desauto_mode == "matrix" && cfg.add_b_to_checks) {
    err = "--add-b-to-checks is only supported with --desauto-mode code";
    return false;
  }
  if (cfg.worker_thread_budget > 0 && cfg.threads != 0) {
    err = "--worker-thread-budget is only valid with --threads 0";
    return false;
  }
  if (cfg.worker_thread_budget > 0 &&
      cfg.lw_mode != "random-ge") {
    err = "--worker-thread-budget is only valid with random-ge";
    return false;
  }
  if (cfg.memory_budget_defaulted && cfg.memory_budget_mb == 0) {
    // Only a defaulted budget measures the host/cgroup (and can be refused).
    try {
      cfg.memory_budget_mb = low_weight::default_memory_budget_mb();
    } catch (const std::exception &e) {
      err = e.what();
      return false;
    }
  }
  if (cfg.lw_mode == "random-ge" &&
      (cfg.stab_target > 0 || cfg.rank_aware_exit) && cfg.stab_trials == 0) {
    err = "--stab-trials must be positive when --stab-target is positive or --rank-aware-exit is enabled";
    return false;
  }
  if (cfg.lw_mode != "random-ge" &&
      cfg.lw_mode != "external" &&
      cfg.lw_mode != "exhaustive") {
    err = "--lw-mode must be one of: random-ge, external, exhaustive";
    return false;
  }
  if ((cfg.weight_floor > 0 || cfg.weight_ceiling > 0) && cfg.lw_mode != "exhaustive") {
    err = "--weight-floor and --weight-ceiling apply only to --lw-mode exhaustive";
    return false;
  }
  if (cfg.weight_ceiling > 0 && cfg.weight_floor > cfg.weight_ceiling) {
    err = "--weight-floor must be less than or equal to a positive --weight-ceiling";
    return false;
  }
  try {
    if (prepared_options == nullptr ||
        !prepared_options->environment_controls_prepared) {
      throw std::logic_error(
          "random-GE environment controls were not prepared at the native boundary");
    }
    cfg.planned_timeline_enabled =
        prepared_options->prepared_timeline_enabled;
    cfg.planned_random_ge_paired =
        prepared_options->prepared_random_ge_paired;
    cfg.planned_random_ge_pair_scan =
        cfg.pair_scan_override != -2 ? cfg.pair_scan_override
                                     : prepared_options->prepared_random_ge_pair_scan;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
  if (cfg.ge_merge == "end" && !cfg.fixed_duration) {
    err = "--ge-merge end requires --fixed-duration";
    return false;
  }
  cfg.ge_merge_at_end = cfg.ge_merge.empty() ? cfg.fixed_duration : cfg.ge_merge == "end";
  const bool random_ge_cc_requested =
      cfg.resolved_ge_update_mode ==
          low_weight::GeUpdateMode::CanteautChabaud &&
      cfg.lw_mode == "random-ge";
  if (random_ge_cc_requested) {
    if (!cfg.perm_schedule_path.empty()) {
      err = "geUpdate=cc1 cannot be combined with "
            "--perm-schedule; choose the CC walk or the fixed schedule";
      return false;
    }
  }
  return true;
}

// ============================================================================
// §9. Pipeline Stages: Basis Admission, Low-Weight Search & Backend Dispatch
// ============================================================================

// State shared by the stages of one automorphism run. The single `result`
// object is stamped as each stage completes, so a stage that throws leaves the
// telemetry of every stage before it in the error payload.
struct CoreRun {
  Config &cfg;
  AutomorphismRunResult &result;
  const Matrix &G_raw;
  const Matrix *vectors_override;
  // The packed low-weight lane (see packed_low_weight_lane) owns its input
  // and basis as packed rows; `G_raw`, `G_checks` and `G_for_vectors` then
  // stay empty unless a stage that reads byte rows materializes the basis.
  const PackedMatrix *G_raw_packed = nullptr;
  PackedMatrix G_basis_packed;
  std::size_t n = 0U;
  std::uint64_t external_input_capacity_bytes = 0U;
  Matrix G_checks;
  // A second copy of the basis that the low-weight search and the fallback
  // consume; released before the backend runs.
  Matrix G_for_vectors;
  bool input_rank_zero = false;
  int r_rows = 0;
  int low_weight_threads = 1;
  FlatPermutationSchedule perm_schedule;
  bool automatic_exhaustive_candidate = false;
  ExhaustiveEnumerationPreflight exhaustive_preflight;
  std::size_t post_search_vector_rows = 0U;
  RandomGeMemoryPreflight randomized_memory_preflight;
  WeightResult lw;
  std::size_t lw_rows_count = 0U;

  // A non-null `packed` input selects the packed lane; `matrix` is then empty.
  CoreRun(Config &config, AutomorphismRunResult &out, const Matrix &matrix, const Matrix *vectors,
          const PackedMatrix *packed)
      : cfg(config), result(out), G_raw(matrix), vectors_override(vectors), G_raw_packed(packed),
        n(packed == nullptr ? matrix.cols() : packed->cols) {}
  CoreRun(const CoreRun &) = delete;
  CoreRun &operator=(const CoreRun &) = delete;
};

// Low-weight rows kept only in the packed row store (no dense copy).
static bool uses_packed_rows(const WeightResult &lw) {
  return lw.rows.empty() && !lw.packed_rows.empty() && lw.packed_words > 0U;
}

static void add_hamming_counts(WeightCountHistogram &weight_counts, const Matrix &rows) {
  for (const auto &row : rows) {
    weight_counts[row_weight_hamming(row)] += 1U;
  }
}

static std::uint64_t packed_capacity_bytes(const PackedMatrix &matrix) {
  return saturating_mul_bytes(
      static_cast<std::uint64_t>(matrix.data.capacity()), sizeof(std::uint64_t));
}

// Capacity of the live input and basis matrices, optionally with the caller's
// external vectors.
static std::uint64_t core_live_matrix_bytes(const CoreRun &run, bool with_external) {
  return saturating_sum_bytes(
      {static_cast<std::uint64_t>(run.G_raw.capacity_bytes()),
       run.G_raw_packed == nullptr ? 0ULL : packed_capacity_bytes(*run.G_raw_packed),
       packed_capacity_bytes(run.G_basis_packed),
       with_external ? run.external_input_capacity_bytes : 0ULL,
       static_cast<std::uint64_t>(run.G_checks.capacity_bytes()),
       static_cast<std::uint64_t>(run.G_for_vectors.capacity_bytes())});
}

static std::size_t input_row_count(const CoreRun &run) {
  return run.G_raw_packed == nullptr ? run.G_raw.size() : run.G_raw_packed->rows;
}

static std::size_t basis_row_count(const CoreRun &run) {
  return run.G_raw_packed == nullptr ? run.G_checks.size() : run.G_basis_packed.rows;
}

static Matrix dense_rows_from_packed(const PackedMatrix &packed) {
  Matrix out(packed.rows, packed.cols);
  for (std::size_t i = 0U; i < packed.rows; ++i) {
    auto row = out[i];
    unpack_packed_words_into(packed.row(i), packed.cols, row);
  }
  return out;
}

// The packed lane keeps the basis packed; a stage that reads byte rows (the
// exhaustive enumeration, the fallback basis) materializes it once here.
static void materialize_dense_basis(CoreRun &run) {
  if (run.G_raw_packed != nullptr && run.G_for_vectors.empty() && run.G_basis_packed.rows != 0U) {
    run.G_for_vectors = dense_rows_from_packed(run.G_basis_packed);
  }
}

static std::string memory_refusal_message(const char *what,
                                          std::uint64_t estimated_peak_bytes,
                                          std::uint64_t memory_budget_bytes) {
  std::ostringstream message;
  message << what << " refused by memory preflight"
          << " (estimated_peak_bytes=" << estimated_peak_bytes
          << ", memory_budget_bytes=" << memory_budget_bytes << ")";
  return message.str();
}

static void stamp_config_telemetry(const Config &cfg, AutomorphismRunResult &result) {
  result.backend = cfg.backend;
  result.tb = cfg.tb;
  result.seed = cfg.seed;
  result.timeline_collection_enabled = cfg.planned_timeline_enabled;
  result.add_b = cfg.add_b;
  result.add_b_to_checks = cfg.add_b_to_checks;
  result.bitslice64 = cfg.use_bitslice64;
  result.bitslice_min_cols = cfg.bitslice_min_cols;
  result.adaptive_weight_trials = cfg.adaptive_weight_trials;
  result.fixed_duration = cfg.fixed_duration;
  result.exhaustive_lazy_unpack = cfg.exhaustive_lazy_unpack;
  result.heuristic_merge_reserve = cfg.heuristic_merge_reserve;
  result.include_basis_rows = cfg.include_basis_rows;
  result.rank_aware_exit = cfg.rank_aware_exit;
  result.adaptive = cfg.adaptive;
  result.requested_threads = cfg.threads;
  result.effective_threads = 1;
  result.parsed_threads = cfg.threads;
  result.parsed_worker_thread_budget = cfg.worker_thread_budget;
  result.lw_mode = cfg.lw_mode;
  result.heuristic_ge_backend = "packed";
  result.memory_budget_requested_mb = cfg.memory_budget_requested_mb;
  result.memory_budget_mb = cfg.memory_budget_mb;
  result.memory_budget_bytes =
      static_cast<std::uint64_t>(cfg.memory_budget_mb) * 1024ULL * 1024ULL;
  result.memory_budget_defaulted = cfg.memory_budget_defaulted;
  result.memory_budget_source =
      cfg.memory_budget_defaulted ? "default-safety-cap" : "memory_budget_mb";
  result.memory_guard_rows = cfg.memory_guard_rows;
  result.desauto_timeout_sec = cfg.desauto_timeout_sec;
  result.desauto_base_size = cfg.desauto_base_size;
  result.desauto_strong_gens = cfg.desauto_strong_gens;
  result.desauto_reduce_threshold = cfg.desauto_reduce_threshold;
  result.desauto_max_word_length = cfg.desauto_max_word_length;
  result.desauto_mode = cfg.desauto_mode;
  result.profile_enabled = cfg.profile;
}

// Dimension guards, then the basis memory preflight, then the basis and its
// working copy.
static void admit_packed_input_basis(CoreRun &run) {
  AutomorphismRunResult &result = run.result;
  const PackedMatrix &input = *run.G_raw_packed;
  if (input.rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      run.n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::length_error("matrix dimensions exceed the native signed-index limit");
  }
  // independent_rows owns one packed elimination copy of the input and
  // returns the selected rows; admit both beside the input before either.
  const std::uint64_t input_bytes = packed_capacity_bytes(input);
  const std::uint64_t basis_index_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(input.rows), 2ULL * sizeof(std::size_t));
  result.basis_memory_preflight_checked = true;
  result.basis_memory_bytes_estimate = saturating_sum_bytes(
      {input_bytes, saturating_mul_bytes(input_bytes, 2ULL), basis_index_bytes});
  result.basis_memory_preflight_feasible =
      result.basis_memory_bytes_estimate != std::numeric_limits<std::uint64_t>::max() &&
      result.memory_budget_bytes > 0U &&
      result.basis_memory_bytes_estimate <= result.memory_budget_bytes;
  if (!result.basis_memory_preflight_feasible) {
    throw std::runtime_error(memory_refusal_message(
        "basis construction", result.basis_memory_bytes_estimate, result.memory_budget_bytes));
  }
  // The same natural-order selection independent_basis makes, on packed rows.
  run.G_basis_packed = low_weight::independent_rows(input);
  run.input_rank_zero = run.G_basis_packed.rows == 0U;
  run.r_rows = static_cast<int>(run.G_basis_packed.rows);
}

static void admit_input_basis(CoreRun &run) {
  if (run.G_raw_packed != nullptr) {
    admit_packed_input_basis(run);
    return;
  }
  AutomorphismRunResult &result = run.result;
  const Matrix &G_raw = run.G_raw;
  const std::size_t n = run.n;
  if (G_raw.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::length_error("matrix dimensions exceed the native signed-index limit");
  }
  if (run.vectors_override != nullptr) {
    const std::size_t vector_cols = run.vectors_override->cols();
    if (run.vectors_override->size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        vector_cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::length_error("external vector dimensions exceed the native signed-index limit");
    }
  }
  // independent_basis owns a full RREF working copy and constructs its
  // result before that copy dies; G_for_vectors then copies the result once
  // more. Admit the worst-case full-row-rank peak before making either copy,
  // so a wide input fails cleanly instead of discovering the cap after RREF.
  const std::uint64_t dense_input_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(G_raw.size()), static_cast<std::uint64_t>(n));
  const std::uint64_t input_capacity_bytes = static_cast<std::uint64_t>(G_raw.capacity_bytes());
  run.external_input_capacity_bytes =
      run.vectors_override == nullptr
          ? 0ULL
          : static_cast<std::uint64_t>(run.vectors_override->capacity_bytes());
  const std::uint64_t basis_index_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(G_raw.size()), 2ULL * sizeof(std::size_t));
  result.basis_memory_preflight_checked = true;
  result.basis_memory_bytes_estimate = saturating_sum_bytes(
      {input_capacity_bytes,
       run.external_input_capacity_bytes,
       saturating_mul_bytes(dense_input_bytes, 2ULL),
       basis_index_bytes});
  result.basis_memory_preflight_feasible =
      result.basis_memory_bytes_estimate != std::numeric_limits<std::uint64_t>::max() &&
      result.memory_budget_bytes > 0U &&
      result.basis_memory_bytes_estimate <= result.memory_budget_bytes;
  if (!result.basis_memory_preflight_feasible) {
    throw std::runtime_error(memory_refusal_message(
        "basis construction", result.basis_memory_bytes_estimate, result.memory_budget_bytes));
  }
  run.G_checks = independent_basis(G_raw);
  run.input_rank_zero = run.G_checks.empty();
  run.G_for_vectors = run.G_checks;
  run.r_rows = static_cast<int>(run.G_for_vectors.size());
}

// Adaptive trial counts from the code size.
static void apply_adaptive_trials(CoreRun &run) {
  Config &cfg = run.cfg;
  if (!cfg.adaptive) {
    return;
  }
  const double r = static_cast<double>(run.r_rows);
  const double nd = static_cast<double>(run.n);
  const double n_eff = nd - r;
  const double base = std::max(0.0, (n_eff - 20.0) / 10.0) + (nd / 200.0);
  const double grow = std::log1p(base) * (1.0 + base);
  cfg.trials = static_cast<int>(std::llround(std::min(1'000'000.0, 20'000.0 + 40'000.0 * grow)));
  cfg.stab_trials = static_cast<int>(std::llround(std::min(100.0, 10.0 + 6.0 * grow)));
  if (cfg.stab_target > 0) {
    cfg.stab_target = static_cast<int>(std::llround(std::min(1000.0, 100.0 + 50.0 * grow)));
  }
}

static void publish_exhaustive_preflight(AutomorphismRunResult &result,
                                         const ExhaustiveEnumerationPreflight &preflight) {
  result.exhaustive_preflight_checked = true;
  result.exhaustive_preflight_feasible = preflight.feasible;
  result.exhaustive_memory_bytes_estimate = preflight.peak_bytes;
  result.exhaustive_memory_payload_serialization_bytes = preflight.payload_serialization_bytes;
  result.exhaustive_memory_result_transport_bytes = preflight.result_transport_bytes;
  result.exhaustive_memory_transport_peak_bytes = preflight.transport_peak_bytes;
  result.exhaustive_state_count = preflight.state_count;
  if (!preflight.feasible) {
    result.exhaustive_skipped_reason = preflight.refusal_reason;
  }
}

static void publish_randomized_preflight(AutomorphismRunResult &result,
                                         const RandomGeMemoryPreflight &preflight) {
  result.heuristic_memory_preflight_checked = true;
  result.heuristic_memory_preflight_feasible = preflight.feasible;
  result.heuristic_memory_bytes_estimate = preflight.peak_bytes;
  result.heuristic_memory_fixed_bytes = preflight.fixed_bytes;
  result.heuristic_memory_per_retained_row_bytes = preflight.per_retained_row_bytes;
  result.heuristic_memory_payload_serialization_fixed_bytes =
      preflight.payload_serialization_fixed_bytes;
  result.heuristic_memory_result_transport_per_retained_row_bytes =
      preflight.result_transport_per_retained_row_bytes;
  result.heuristic_memory_budget_row_capacity = preflight.memory_retained_row_capacity;
  result.heuristic_memory_retained_row_capacity = preflight.retained_row_capacity;
  result.heuristic_memory_requested_workers = preflight.requested_worker_count;
  result.heuristic_memory_planned_workers = preflight.worker_count;
  result.heuristic_memory_refusal_reason = preflight.refusal_reason;
  result.pair_scan_planned_columns = preflight.pair_scan_planned_columns;
  result.pair_scan_planned_bytes = preflight.pair_scan_planned_bytes;
}

// One B row per qubit block when the block layout divides the width.
static std::size_t configured_b_rows(const CoreRun &run) {
  const int tb = run.cfg.tb;
  return tb > 1 && run.n % static_cast<std::size_t>(tb) == 0U ? run.n / static_cast<std::size_t>(tb) : 0U;
}

static void plan_randomized_search(CoreRun &run);

// Admit the exhaustive and the randomized search before either runs. The
// exhaustive admission is repeated once its counting pass knows the retained
// rows; a refusal there falls back to the randomized search.
static void plan_low_weight_search(CoreRun &run) {
  const Config &cfg = run.cfg;
  AutomorphismRunResult &result = run.result;
  const std::size_t n = run.n;
  run.low_weight_threads =
      cfg.worker_thread_budget > 0
          ? std::min(resolve_worker_threads(cfg.threads), cfg.worker_thread_budget)
          : cfg.threads;
  const bool randomized_mode = cfg.lw_mode == "random-ge";
  run.automatic_exhaustive_candidate =
      randomized_mode && cfg.max_exhaustive_rows > 0 && run.r_rows <= cfg.max_exhaustive_rows;
  if (cfg.lw_mode == "exhaustive" || run.automatic_exhaustive_candidate) {
    const std::uint64_t pending_dense_bytes =
        run.G_raw_packed != nullptr && run.G_for_vectors.empty()
            ? saturating_mul_bytes(run.G_basis_packed.rows, n)
            : 0ULL;
    run.exhaustive_preflight = preflight_exhaustive_enumeration(
        static_cast<std::size_t>(std::max(0, run.r_rows)),
        n,
        saturating_add_bytes(core_live_matrix_bytes(run, true), pending_dense_bytes),
        run.low_weight_threads,
        cfg.memory_budget_mb,
        cfg.exhaustive_lazy_unpack,
        cfg.add_b || cfg.add_b_to_checks,
        cfg.capture_vectors_for_binding);
    publish_exhaustive_preflight(result, run.exhaustive_preflight);
  }
  const bool randomized_search_required =
      randomized_mode && !(run.automatic_exhaustive_candidate && run.exhaustive_preflight.feasible);
  run.post_search_vector_rows = cfg.add_b ? configured_b_rows(run) : 0U;
  if (randomized_search_required) {
    plan_randomized_search(run);
  }
}

// Admit the randomized search. Reading a permutation schedule is part of the
// admission.
static void plan_randomized_search(CoreRun &run) {
  const Config &cfg = run.cfg;
  AutomorphismRunResult &result = run.result;
  const std::size_t n = run.n;
  const std::size_t post_search_check_rows = cfg.add_b_to_checks ? configured_b_rows(run) : 0U;
  if (!cfg.perm_schedule_path.empty()) {
    const std::uint64_t live_matrix_bytes = core_live_matrix_bytes(run, true);
    const std::uint64_t schedule_budget_bytes =
        live_matrix_bytes < result.memory_budget_bytes ? result.memory_budget_bytes - live_matrix_bytes : 0U;
    run.perm_schedule = read_perm_schedule_file(cfg.perm_schedule_path, n, schedule_budget_bytes);
  }
  // A lifted [X|Z] search holds its rows tripled (random_ge_lifts_two_blocks), so it is priced at that width.
  const bool lifted = random_ge_lifts_two_blocks(cfg.tb, n, !run.perm_schedule.empty());
  // The pair pass's plan on the rows the search reads (the packed basis, or the dense one packed here as the search
  // packs it, and for a lifted search their tripled lift; the copy is gone before the search allocates its own), so the
  // preflight charges exactly what it runs.
  const auto pair_scan_plan_for = [&](const PackedMatrix &basis) {
    return plan_random_ge_pair_scan(basis, n, cfg.tb,
                                    cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud,
                                    !run.perm_schedule.empty(), cfg.fixed_duration, cfg.ge_merge_at_end,
                                    cfg.planned_random_ge_paired, cfg.planned_random_ge_pair_scan, lifted);
  };
  // A pass that is off needs no plan, and so no packed copy.
  const bool pair_scan_enabled = cfg.planned_random_ge_pair_scan != 0 &&
                                 (run.G_raw_packed != nullptr
                                      ? pair_scan_plan_for(run.G_basis_packed).enabled
                                      : pair_scan_plan_for(pack_matrix_rows(run.G_for_vectors, n)).enabled);
  run.randomized_memory_preflight = preflight_randomized_low_weight_rows(
      static_cast<std::size_t>(std::max(0, run.r_rows)),
      lifted ? n / 2U * 3U : n,
      input_row_count(run),
      run.external_input_capacity_bytes,
      cfg.trials,
      cfg.stab_trials,
      cfg.low_weight_class_count,
      run.low_weight_threads,
      lifted ? 3 : cfg.tb,
      run.post_search_vector_rows,
      post_search_check_rows,
      cfg.max_vectors,
      cfg.memory_guard_rows,
      cfg.memory_budget_mb,
      cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud,
      !run.perm_schedule.empty(),
      run.perm_schedule.size(),
      cfg.use_bitslice64,
      cfg.bitslice_min_cols,
      cfg.adaptive_weight_trials,
      cfg.include_basis_rows,
      cfg.capture_vectors_for_binding,
      cfg.binding_transport,
      cfg.planned_timeline_enabled,
      run.G_raw_packed != nullptr,
      cfg.fixed_duration,
      cfg.ge_merge_at_end,
      cfg.planned_random_ge_paired,
      pair_scan_enabled);
  publish_randomized_preflight(result, run.randomized_memory_preflight);
}

static WeightResult load_external_vectors(CoreRun &run) {
  const Config &cfg = run.cfg;
  const std::size_t n = run.n;
  WeightResult out;
  const std::uint64_t existing_matrix_bytes = core_live_matrix_bytes(run, false);
  Matrix loaded_vectors;
  const Matrix *source = run.vectors_override;
  if (source == nullptr) {
    loaded_vectors = read_binary_matrix(cfg.vectors_path, nullptr, false);
    source = &loaded_vectors;
  }
  const std::size_t source_cols = source->empty() ? n : source->front().size();
  const std::uint64_t external_peak = external_vector_peak_bytes(
      existing_matrix_bytes,
      source->size(),
      source_cols,
      static_cast<std::uint64_t>(source->capacity_bytes()),
      cfg.capture_vectors_for_binding);
  if (external_peak == std::numeric_limits<std::uint64_t>::max() ||
      external_peak > run.result.memory_budget_bytes) {
    throw std::runtime_error(memory_refusal_message(
        "external vectors deduplication", external_peak, run.result.memory_budget_bytes));
  }
  // Deduplicate directly from the caller/file-owned source, without a dense
  // copy ahead of the deduper's own output.
  out.rows = dedup_binary_rows(*source);
  out.requested_threads = cfg.threads;
  out.effective_threads = 1;
  out.method = "external-vectors";
  out.ge_backend = "external";
  out.weight_counts.assign(n + 1U, 0U);
  if (!out.rows.empty()) {
    // Matrix stores every row at one width.
    if (out.rows.cols() != n) {
      throw std::runtime_error("vectors matrix column count does not match --matrix");
    }
    add_hamming_counts(out.weight_counts, out.rows);
  }
  return out;
}

// Returns false when the retained classes do not fit the memory budget or the
// low-weight time limit (`deadline`) passes first.
static bool run_exhaustive_search(CoreRun &run, autkit_clock::Clock::time_point deadline) {
  if (!run.exhaustive_preflight.feasible) {
    return false;
  }
  materialize_dense_basis(run);
  const Config &cfg = run.cfg;
  std::optional<WeightResult> out = enumerate_exhaustive_codewords(
      run.G_for_vectors,
      run.n,
      cfg.tb,
      cfg.low_weight_class_count,
      static_cast<std::size_t>(std::max(0, run.r_rows)),
      cfg.exhaustive_lazy_unpack,
      run.low_weight_threads,
      cfg.memory_budget_mb,
      run.exhaustive_preflight,
      deadline,
      ExhaustiveWeightBounds{cfg.weight_floor, cfg.weight_ceiling});
  publish_exhaustive_preflight(run.result, run.exhaustive_preflight);
  if (!out) {
    return false;
  }
  run.lw = std::move(*out);
  return true;
}

static WeightResult run_randomized_search(CoreRun &run, double low_weight_timeout_sec) {
  const Config &cfg = run.cfg;
  if (run.G_raw_packed != nullptr) {
    return randomized_low_weight_rows_packed(
        run.G_basis_packed,
        *run.G_raw_packed,
        run.n,
        cfg.trials,
        cfg.stab_trials,
        cfg.stab_target,
        low_weight_timeout_sec,
        cfg.seed,
        cfg.max_vectors,
        cfg.low_weight_class_count,
        cfg.tb,
        run.low_weight_threads,
        cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud,
        run.post_search_vector_rows,
        cfg.memory_budget_mb,
        cfg.memory_guard_rows,
        run.randomized_memory_preflight,
        run.perm_schedule.empty() ? nullptr : &run.perm_schedule,
        cfg.use_bitslice64,
        cfg.bitslice_min_cols,
        cfg.adaptive_weight_trials,
        cfg.heuristic_merge_reserve,
        cfg.include_basis_rows,
        cfg.planned_timeline_enabled,
        cfg.show_progress,
        &run.result.effective_threads,
        cfg.rank_aware_exit,
        cfg.fixed_duration,
        cfg.ge_merge_at_end,
        cfg.unique_target,
        cfg.unique_target_weight,
        cfg.saturation_target,
        cfg.planned_random_ge_paired,
        cfg.saturation_min_hits,
        cfg.windowed_hits,
        cfg.planned_random_ge_pair_scan);
  }
  return randomized_low_weight_rows(
      run.G_for_vectors,
      run.G_raw,
      cfg.trials,
      cfg.stab_trials,
      cfg.stab_target,
      low_weight_timeout_sec,
      cfg.seed,
      cfg.max_vectors,
      cfg.low_weight_class_count,
      cfg.tb,
      run.low_weight_threads,
      cfg.resolved_ge_update_mode == low_weight::GeUpdateMode::CanteautChabaud,
      run.post_search_vector_rows,
      cfg.memory_budget_mb,
      cfg.memory_guard_rows,
      run.randomized_memory_preflight,
      run.perm_schedule.empty() ? nullptr : &run.perm_schedule,
      cfg.use_bitslice64,
      cfg.bitslice_min_cols,
      cfg.adaptive_weight_trials,
      cfg.heuristic_merge_reserve,
      cfg.include_basis_rows,
      cfg.planned_timeline_enabled,
      cfg.show_progress,
      &run.result.effective_threads,
      cfg.rank_aware_exit,
      cfg.fixed_duration,
      cfg.ge_merge_at_end,
      cfg.unique_target,
      cfg.unique_target_weight,
      cfg.saturation_target,
      cfg.planned_random_ge_paired,
      cfg.saturation_min_hits,
      cfg.windowed_hits,
      cfg.planned_random_ge_pair_scan);
}

static void run_low_weight_search(CoreRun &run) {
  const Config &cfg = run.cfg;
  // One low-weight time limit covers the exhaustive enumeration and any
  // randomized search that follows it.
  const auto started = autkit_clock::Clock::now();
  const auto deadline = low_weight::deadline_after_seconds(cfg.low_weight_timeout_sec, started);
  if (cfg.lw_mode == "external") {
    if (cfg.vectors_path.empty()) {
      throw std::runtime_error("--lw-mode external requires --vectors");
    }
    run.lw = load_external_vectors(run);
  } else if (cfg.lw_mode == "exhaustive") {
    if (!run_exhaustive_search(run, deadline)) {
      throw std::runtime_error(
          exhaustive_preflight_failure_message(run.exhaustive_preflight, cfg.memory_budget_mb));
    }
  } else if (cfg.lw_mode == "random-ge") {
    // The rank threshold is a property of the code, not of the permutation
    // source. Below the cap, exact rowspace enumeration supersedes the
    // heuristic search unless its retained classes do not fit the budget or
    // the time limit stops the enumeration; the randomized search then gets
    // the time left (at least one tick, since 0 disables its cutoff).
    const bool exhaustive_admitted =
        run.automatic_exhaustive_candidate && run.exhaustive_preflight.feasible;
    if (!exhaustive_admitted || !run_exhaustive_search(run, deadline)) {
      if (exhaustive_admitted) {
        if (run.G_raw_packed != nullptr) {
          run.G_for_vectors = Matrix();
        }
        plan_randomized_search(run);
      }
      double timeout_left = cfg.low_weight_timeout_sec;
      if (exhaustive_admitted && timeout_left > 0.0) {
        const double left =
            std::chrono::duration<double>(deadline - autkit_clock::Clock::now()).count();
        timeout_left = std::max(left, std::numeric_limits<double>::min());
      }
      run.lw = run_randomized_search(run, timeout_left);
      run.lw.low_weight_timeout_sec = std::max(0.0, cfg.low_weight_timeout_sec);
    }
  } else {
    throw std::runtime_error("unsupported low-weight mode");
  }
  run.lw.requested_threads = cfg.threads;
  // Keep the requested thread count in the telemetry if a later augmentation or output operation
  // fails after the low-weight search itself completed.
  run.result.requested_threads = run.lw.requested_threads;
  run.result.effective_threads = run.lw.effective_threads;
}


// Appends to `checks` the rows of `extra` that enlarge its rowspace, after
// dropping any check row the earlier ones span: Leon's code mode needs an
// independent generator matrix (it refuses dependent rows), and the rowspace,
// so the automorphism group, is unchanged. Rows are taken greedily in order,
// checks first, so an independent check matrix keeps every row in place. The
// packed echelon basis takes an eighth of the dense rows, within the growth
// allowance of the block-augmentation preflight, and is freed before the
// checks are resized.
static void append_independent_rows(Matrix &checks, const Matrix &extra, std::size_t n) {
  if (extra.empty() || n == 0U) {
    return;
  }
  const std::size_t words = native_common::packed_word_count(n);
  const std::size_t old_rows = checks.size();
  std::vector<std::uint8_t> keep(old_rows + extra.size(), 0U);
  {
    std::vector<std::uint64_t> basis;
    std::vector<std::size_t> pivots;
    std::vector<std::uint64_t> scratch(words, 0ULL);
    basis.reserve(std::min(keep.size(), n) * words);
    pivots.reserve(std::min(keep.size(), n));
    const auto independent = [&](const std::uint8_t *row, std::size_t count) {
      std::fill(scratch.begin(), scratch.end(), 0ULL);
      byte_pack::pack_byte_row(row, std::min(count, n), n, scratch.data(),
                               byte_pack::BinaryBytePolicy::NonzeroIsOne);
      // Each basis row is zero at the earlier rows' pivots, so one pass in
      // order reduces the row completely.
      for (std::size_t k = 0U; k < pivots.size(); ++k) {
        if (((scratch[pivots[k] >> 6U] >> (pivots[k] & 63U)) & 1ULL) != 0ULL) {
          packed_words::xor_words(scratch.data(), basis.data() + k * words, words);
        }
      }
      for (std::size_t w = 0U; w < words; ++w) {
        if (scratch[w] != 0ULL) {
          pivots.push_back(w * 64U + static_cast<std::size_t>(__builtin_ctzll(scratch[w])));
          basis.insert(basis.end(), scratch.begin(), scratch.end());
          return true;
        }
      }
      return false;
    };
    for (std::size_t r = 0U; r < old_rows; ++r) {
      keep[r] = independent(checks[r].data(), checks[r].size()) ? 1U : 0U;
    }
    for (std::size_t r = 0U; r < extra.size(); ++r) {
      keep[old_rows + r] = independent(extra[r].data(), extra[r].size()) ? 1U : 0U;
    }
  }
  std::size_t kept = 0U;
  for (std::size_t r = 0U; r < old_rows; ++r) {
    if (keep[r] != 0U) {
      if (kept != r) {
        std::copy_n(checks[r].data(), checks.cols(), checks[kept].data());
      }
      ++kept;
    }
  }
  checks.truncate_rows(kept);
  const std::size_t added = static_cast<std::size_t>(std::count(keep.begin() + static_cast<std::ptrdiff_t>(old_rows),
                                                                keep.end(), std::uint8_t{1}));
  checks.reserve(kept + added);
  for (std::size_t r = 0U; r < extra.size(); ++r) {
    if (keep[old_rows + r] != 0U) {
      checks.push_back(extra[r]);
    }
  }
}

// Append the B block rows to the invariant rows and/or the checks.
static void augment_with_block_rows(CoreRun &run) {
  const Config &cfg = run.cfg;
  AutomorphismRunResult &result = run.result;
  WeightResult &lw = run.lw;
  const std::size_t n = run.n;
  if (!(cfg.tb > 1 && (cfg.add_b || cfg.add_b_to_checks))) {
    return;
  }
  const BlockAugmentationMemoryPreflight preflight = preflight_block_augmentation(
      run.G_raw, run.vectors_override, run.G_for_vectors, run.G_checks, lw, n,
      cfg.tb, cfg.add_b, cfg.add_b_to_checks,
      cfg.memory_budget_mb, !cfg.codeword_store_path.empty(),
      !cfg.dump_vectors_path.empty(),
      cfg.backend != "none" && !run.G_checks.empty() &&
          (weight_result_row_count(lw) != 0U || run.post_search_vector_rows != 0U) && n != 0U);
  result.block_augmentation_preflight_checked = true;
  result.block_augmentation_preflight_feasible = preflight.feasible;
  result.block_augmentation_memory_bytes_estimate = preflight.peak_bytes;
  result.block_augmentation_b_matrix_bytes = preflight.b_matrix_bytes;
  result.block_augmentation_refusal_reason = preflight.refusal_reason;
  if (!preflight.feasible) {
    throw std::runtime_error(block_augmentation_preflight_failure_message(preflight, cfg.memory_budget_mb));
  }
  if (lw.rows.empty() && !lw.packed_rows.empty()) {
    materialize_weight_result_rows(lw, cfg.memory_budget_mb, cfg.add_b ? n / static_cast<std::size_t>(cfg.tb) : 0U);
  }
  Matrix B = build_b_matrix(n, cfg.tb);
  if (cfg.add_b) {
    // Each block row joins the invariant rows once; the backends separate the
    // block rows by multiplicity (see block_rows_in_vectors).
    const std::size_t points = B.size();
    std::vector<std::uint8_t> present(points, 0U);
    for (std::size_t r = 0U; r < lw.rows.size(); ++r) {
      const std::size_t j = block_row_index(static_cast<const Matrix &>(lw.rows)[r], points);
      if (j < points) {
        present[j] = 1U;
      }
    }
    const std::size_t missing = static_cast<std::size_t>(std::count(present.begin(), present.end(), std::uint8_t{0}));
    if (lw.weight_counts.size() < n + 1U) {
      lw.weight_counts.resize(n + 1U, 0U);
    }
    lw.rows.reserve(lw.rows.size() + missing);
    for (std::size_t j = 0U; j < points; ++j) {
      if (present[j] == 0U) {
        lw.rows.push_back(static_cast<const Matrix &>(B)[j]);
        lw.weight_counts[static_cast<std::size_t>(cfg.tb)] += 1U;
      }
    }
    lw.block_rows_in_vectors = std::move(present);
  }
  if (cfg.add_b_to_checks) {
    append_independent_rows(run.G_checks, B, n);
  }
}

static void publish_fallback_preflight(AutomorphismRunResult &result, const FallbackBasisMemoryPreflight &p) {
  result.fallback_memory_preflight_checked = true;
  result.fallback_memory_preflight_feasible = p.feasible;
  result.fallback_memory_bytes_estimate = p.peak_bytes;
  result.fallback_memory_live_matrix_bytes = p.live_matrix_bytes;
  result.fallback_memory_low_weight_auxiliary_bytes = p.low_weight_auxiliary_bytes;
  result.fallback_memory_low_weight_runtime_auxiliary_bytes = p.low_weight_runtime_auxiliary_bytes;
  result.fallback_memory_result_class_copy_bytes = p.result_class_copy_bytes;
  result.fallback_memory_histogram_bytes = p.histogram_bytes;
  result.fallback_memory_runtime_histogram_bytes = p.runtime_histogram_bytes;
  result.fallback_memory_result_histogram_bytes = p.result_histogram_bytes;
  result.fallback_memory_dense_rows = p.dense_rows;
  result.fallback_memory_dense_bytes = p.dense_bytes;
  result.fallback_memory_payload_serialization_bytes = p.payload_serialization_bytes;
  result.fallback_memory_result_transport_bytes = p.result_transport_bytes;
  result.fallback_memory_transport_peak_bytes = p.transport_peak_bytes;
  result.fallback_memory_core_live_bytes = p.core_live_bytes;
  result.fallback_memory_core_native_blob_bytes = p.core_native_blob_bytes;
  result.fallback_memory_core_store_scratch_bytes = p.core_store_scratch_bytes;
  result.fallback_memory_core_dump_scratch_bytes = p.core_dump_scratch_bytes;
  result.fallback_memory_core_result_phase_peak_bytes = p.core_result_phase_peak_bytes;
  result.fallback_memory_core_dump_live_bytes = p.core_dump_live_bytes;
  result.fallback_memory_core_dump_phase_peak_bytes = p.core_dump_phase_peak_bytes;
  result.fallback_memory_core_phase_peak_bytes = p.core_phase_peak_bytes;
  result.fallback_memory_backend_cayley_buffer_bytes = p.backend_cayley_buffer_bytes;
  result.fallback_memory_backend_cayley_phase_peak_bytes = p.backend_cayley_phase_peak_bytes;
  result.fallback_memory_post_core_surviving_input_bytes = p.post_core_surviving_input_bytes;
  result.fallback_memory_post_core_result_state_bytes = p.post_core_result_state_bytes;
  result.fallback_memory_post_core_json_text_bytes = p.post_core_json_text_bytes;
  result.fallback_memory_post_core_phase_peak_bytes = p.post_core_phase_peak_bytes;
  result.fallback_memory_binding_parsed_payload_bytes = p.binding_parsed_payload_bytes;
  result.fallback_memory_binding_parse_phase_peak_bytes = p.binding_parse_phase_peak_bytes;
  result.fallback_memory_binding_native_json_source_bytes = p.binding_native_json_source_bytes;
  result.fallback_memory_binding_python_json_source_bytes = p.binding_python_json_source_bytes;
  result.fallback_memory_binding_json_sources_released_before_blob_copy =
      p.binding_json_sources_released_before_blob_copy;
  result.fallback_memory_binding_native_blob_bytes = p.binding_native_blob_bytes;
  result.fallback_memory_binding_python_blob_bytes = p.binding_python_blob_bytes;
  result.fallback_memory_binding_copy_phase_peak_bytes = p.binding_copy_phase_peak_bytes;
  result.fallback_memory_transport_route = p.transport_route;
  result.fallback_memory_winning_phase = p.winning_phase;
  result.fallback_memory_refusal_reason = p.refusal_reason;
}

// An empty search result falls back to the basis rows, capped by max_vectors.
static void apply_fallback_basis(CoreRun &run) {
  const Config &cfg = run.cfg;
  WeightResult &lw = run.lw;
  const std::size_t n = run.n;
  run.lw_rows_count = weight_result_row_count(lw);
  if (run.lw_rows_count != 0U || lw.native_class_retention_applied) {
    return;
  }
  // The fallback is still an output producer and obeys the same hard
  // max-vectors ceiling as every search route. It transfers the live basis
  // owner instead of allocating a second dense matrix, after admitting the
  // full result-boundary owner graph for the selected output route.
  const std::size_t pending_basis_rows =
      run.G_raw_packed != nullptr && run.G_for_vectors.empty() ? run.G_basis_packed.rows : 0U;
  const std::size_t fallback_available = std::max(run.G_for_vectors.size(), pending_basis_rows);
  const std::size_t fallback_limit =
      cfg.max_vectors > 0 ? std::min(fallback_available, static_cast<std::size_t>(cfg.max_vectors))
                          : fallback_available;
  const FallbackBasisMemoryPreflight preflight = preflight_fallback_basis(
      run.G_raw,
      run.G_for_vectors,
      run.G_checks,
      run.vectors_override,
      lw,
      n,
      fallback_limit,
      cfg.memory_budget_mb,
      cfg.capture_vectors_for_binding,
      cfg.binding_transport,
      !cfg.codeword_store_path.empty(),
      !cfg.dump_vectors_path.empty(),
      cfg.backend != "none" && !run.G_checks.empty() && fallback_limit != 0U && n != 0U,
      pending_basis_rows,
      run.G_raw_packed == nullptr ? 0ULL : packed_capacity_bytes(*run.G_raw_packed),
      packed_capacity_bytes(run.G_basis_packed));
  publish_fallback_preflight(run.result, preflight);
  if (!preflight.feasible) {
    throw std::runtime_error(fallback_basis_preflight_failure_message(preflight, cfg.memory_budget_mb));
  }
  materialize_dense_basis(run);
  lw.rows = std::move(run.G_for_vectors);
  run.G_for_vectors = Matrix();
  lw.rows.truncate_rows(fallback_limit);
  lw.method = "fallback-basis";
  lw.ge_backend = "fallback-basis";
  lw.effective_threads = 1;
  run.lw_rows_count = lw.rows.size();
  if (run.lw_rows_count == 0U) {
    lw.stop_reason = "zero-rank";
  }
  lw.weight_counts.assign(n + 1U, 0U);
  add_hamming_counts(lw.weight_counts, lw.rows);
  lw.accepted_rows_before_class_filter = run.lw_rows_count;
  lw.accepted_rows_after_class_filter = run.lw_rows_count;
  lw.accumulated_rows_at_stop = run.lw_rows_count;
  if (fallback_limit < fallback_available) {
    lw.accumulation_cap_applicable = true;
    lw.accumulation_cap_hit = true;
    lw.accumulation_cap_rows = fallback_limit;
    lw.accumulation_max_vectors_rows = fallback_limit;
    lw.accumulation_cap_source = "max_vectors";
    lw.stop_reason = "vector-cap";
    // A truncated basis prefix is a truncated answer by construction: the
    // dropped rows were already available, so it is no saturated frontier.
    lw.stop_detail = "accumulation-cap-truncated";
  }
}

static void dump_low_weight_rows(const CoreRun &run) {
  const Config &cfg = run.cfg;
  const WeightResult &lw = run.lw;
  if (cfg.dump_vectors_path.empty()) {
    return;
  }
  if (uses_packed_rows(lw)) {
    write_binary_matrix_packed(
        lw.packed_rows,
        packed_row_count(lw.packed_rows.size(), lw.packed_words),
        lw.packed_ncols,
        lw.packed_words,
        fs::path(cfg.dump_vectors_path));
  } else {
    write_binary_matrix(lw.rows, fs::path(cfg.dump_vectors_path), run.n);
  }
}

static void publish_low_weight_telemetry(CoreRun &run, double t_lw_partial) {
  AutomorphismRunResult &result = run.result;
  WeightResult &lw = run.lw;
  result.rows_in = input_row_count(run);
  result.rows_basis = basis_row_count(run);
  result.rows_v = weight_result_row_count(lw);
  result.cols = run.n;
  result.requested_threads = lw.requested_threads;
  result.effective_threads = lw.effective_threads;
  result.low_weight_trials_done = lw.trials_done;
  result.low_weight_timeout_sec = lw.low_weight_timeout_sec;
  result.low_weight_batches_done = lw.batches_done;
  result.low_weight_stable_batches = lw.stable_batches;
  result.low_weight_stability_enabled = lw.stability_stop_enabled;
  result.low_weight_active_weight_count = lw.active_weight_count;
  result.low_weight_stop_reason = lw.stop_reason;
  result.low_weight_stop_detail = lw.stop_detail;
  result.retained_weight_classes = lw.retained_weight_classes;
  result.native_class_retention_applied = lw.native_class_retention_applied;
  result.stable_rank_support_applied = lw.stable_rank_support_applied;
  result.rank_supporting_weight_classes = lw.rank_supporting_weight_classes;
  result.rank_support_span_rank = lw.rank_support_span_rank;
  result.lowest_class_span_rank = lw.lowest_class_span_rank;
  result.accepted_rows_before_class_filter = lw.accepted_rows_before_class_filter;
  result.accepted_rows_after_class_filter = lw.accepted_rows_after_class_filter;
  result.discarded_non_retained_weight_rows = lw.discarded_non_retained_weight_rows;
  result.max_vectors_class_cap_bypassed = lw.max_vectors_class_cap_bypassed;
  result.rank_frontier_retention_applied = lw.rank_frontier_retention_applied;
  result.rank_frontier_weight = lw.rank_frontier_weight;
  result.rank_frontier_pruned_rows = lw.rank_frontier_pruned_rows;
  result.two_block_tripled_lift = lw.two_block_tripled_lift;
  // The timelines move to the result; later live-memory accounting reads both owners.
  result.search_timelines = std::exchange(lw.search_timelines, {});
  result.native_search_sec = lw.native_search_sec;
  result.native_drain_sec = lw.native_drain_sec;
  result.accumulation_cap_rows = lw.accumulation_cap_rows;
  result.accumulation_max_vectors_rows = lw.accumulation_max_vectors_rows;
  result.accumulation_memory_budget_rows = lw.accumulation_memory_budget_rows;
  result.accumulation_memory_guard_rows = lw.accumulation_memory_guard_rows;
  result.accumulated_rows_at_stop = lw.accumulated_rows_at_stop;
  result.memory_guard_evicted_rows = lw.memory_guard_evicted_rows;
  result.memory_guard_reject_weight = lw.memory_guard_reject_weight;
  result.accumulation_cap_applicable = lw.accumulation_cap_applicable;
  result.accumulation_cap_hit = lw.accumulation_cap_hit;
  result.accumulation_cap_source = std::move(lw.accumulation_cap_source);
  result.occurrence_weight_counts = std::move(lw.occurrence_weight_counts);
  result.occurrence_exact_to = lw.occurrence_exact_to;
  result.ge_merge_at_end = lw.ge_merge_at_end;
  result.ge_worker_rows_held = lw.ge_worker_rows_held;
  result.ge_worker_rows_stored = lw.ge_worker_rows_stored;
  result.ge_worker_rows_dropped = lw.ge_worker_rows_dropped;
  result.pair_scan_enabled = lw.pair_scan_enabled;
  result.pair_scan_reason = lw.pair_scan_reason;
  result.pair_scan_gain = lw.pair_scan_gain;
  result.pair_scan_cost = lw.pair_scan_cost;
  result.pair_scan_weighed = lw.pair_scan_weighed;
  result.pair_scan_offered = lw.pair_scan_offered;
  result.pair_scan_stopped_at = lw.pair_scan_stopped_at;
  result.pair_scan_stop_reason = lw.pair_scan_stop_reason;
  result.unique_target_reached_sec = lw.unique_target_reached_sec;
  result.unique_target_reached_trials = lw.unique_target_reached_trials;
  result.incomplete_estimate = lw.incomplete_estimate;
  result.coupon_estimate = lw.coupon_estimate;
  result.rows_below_min_hits = lw.rows_below_min_hits;
  result.saturation_classes = std::move(lw.saturation_classes);
  result.windowed_hits = lw.windowed_hits;
  result.missing_estimate = lw.missing_estimate;
  result.exhaustive_weight_counts = std::move(lw.exhaustive_weight_counts);
  result.heuristic_ge_backend = lw.ge_backend.empty() ? std::string("packed") : lw.ge_backend;
  result.backend_method = "pending";
  result.method = lw.method;
  result.time_heuristic_sec = t_lw_partial;
  set_result_weight_counts(result, lw, run.cfg.tb);
}

// One exact-backend outcome; timers stay zero for analytic and skipped backends.
struct BackendOutcome {
  ParsedAut aut;
  std::string method;
  double t_desauto = 0.0;
  double t_total = 0.0;
  double t_compute = 0.0;
  double t_io_write = 0.0;
  double t_io_read = 0.0;
};

static std::string desauto_failure_hint(int rc, const std::string &desauto_cmd) {
  const bool nativebin_requested = desauto_cmd.find("desauto.nativebin") != std::string::npos;
  if (rc == 139) {
    return "desauto segfaulted (SIGSEGV). Rebuild the bundled Leon from clean objects: "
           "rm -f third_party/leon/src/*.o third_party/leon/src/desauto && "
           "./scripts/build_leon.sh";
  }
  if (rc == 134) {
    return "desauto aborted (SIGABRT). Rebuild the bundled Leon via "
           "./scripts/build_leon.sh and prefer the wrapper "
           "--desauto ./third_party/leon/desauto unless the repo-local native binary passes smoke checks.";
  }
  if (rc == 124) {
    if (nativebin_requested) {
      return "repo-local Leon desauto timed out. Prefer --desauto ./third_party/leon/desauto "
             "(wrapper/system binary), or rebuild the bundled Leon and verify the native bin "
             "passes the post-build smoke check before forcing it.";
    }
    return "desauto timed out. Increase --desauto-timeout-sec or reduce invariant vectors.";
  }
  return {};
}

// Write the optional known-subgroup seed file; returns the desauto -k: spec.
static std::string write_known_subgroup_seed(CoreRun &run,
                                             const fs::path &file_k,
                                             const std::function<void()> &ensure_tmp_dir) {
  const Config &cfg = run.cfg;
  AutomorphismRunResult &result = run.result;
  const std::size_t n = run.n;
  // Column generators are extended by their induced action on invariant rows
  // and handed to desauto via -k:. Admit this work before its row index or
  // backend Cayley buffers.
  const std::uint64_t known_subgroup_live_bytes =
      known_subgroup_live_owner_bytes(run.G_raw, run.vectors_override, run.G_checks, run.lw, result);
  const std::uint64_t schedule_phase_live_bytes =
      saturating_add_bytes(known_subgroup_live_bytes, run.perm_schedule.capacity_bytes());
  const std::uint64_t known_subgroup_schedule_budget =
      schedule_phase_live_bytes < result.memory_budget_bytes
          ? result.memory_budget_bytes - schedule_phase_live_bytes
          : 0U;
  PermutationScheduleMemoryTelemetry schedule_telemetry;
  FlatPermutationSchedule col_generators;
  const auto publish_schedule_telemetry = [&]() {
    result.known_subgroup_schedule_preflight_checked = schedule_telemetry.checked;
    result.known_subgroup_schedule_memory_bytes_estimate = schedule_telemetry.peak_bytes;
    result.known_subgroup_schedule_encoded_bytes = schedule_telemetry.encoded_bytes;
    result.known_subgroup_schedule_decoded_bytes = schedule_telemetry.decoded_bytes;
    result.known_subgroup_schedule_loader_scratch_bytes = schedule_telemetry.loader_scratch_bytes;
    result.known_subgroup_schedule_row_count = schedule_telemetry.row_count;
    result.known_subgroup_schedule_outer_old_capacity_bytes = schedule_telemetry.outer_old_capacity_bytes;
    result.known_subgroup_schedule_outer_new_capacity_bytes = schedule_telemetry.outer_new_capacity_bytes;
    result.known_subgroup_schedule_outer_growth_transient_bytes =
        schedule_telemetry.outer_growth_transient_bytes;
  };
  try {
    col_generators = read_perm_schedule_file(
        cfg.known_subgroup_cols_path, n, known_subgroup_schedule_budget, &schedule_telemetry);
  } catch (...) {
    publish_schedule_telemetry();
    result.known_subgroup_schedule_preflight_feasible = false;
    result.known_subgroup_schedule_refusal_reason =
        schedule_telemetry.refusal_reason.empty() ? std::string("invalid-input")
                                                  : schedule_telemetry.refusal_reason;
    throw;
  }
  publish_schedule_telemetry();
  result.known_subgroup_schedule_preflight_feasible = schedule_telemetry.feasible;

  const std::uint64_t schedule_decode_phase_peak_bytes =
      saturating_add_bytes(schedule_phase_live_bytes, schedule_telemetry.peak_bytes);
  const bool marked = leon_marks_block_rows(run.lw, run.G_checks, n);
  const KnownSubgroupMemoryPreflight preflight = preflight_known_subgroup_writer(
      run.G_raw,
      run.vectors_override,
      run.G_checks,
      run.lw,
      marked,
      result,
      run.perm_schedule,
      col_generators,
      schedule_decode_phase_peak_bytes,
      n,
      cfg.memory_budget_mb);
  if (col_generators.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    result.known_subgroup_generators_supplied = static_cast<int>(col_generators.size());
    // A preflight refusal means the writer used and dropped no generators;
    // publish zero rather than the absent-option sentinel.
    result.known_subgroup_generators_used = 0;
    result.known_subgroup_generators_dropped = 0;
  }
  result.known_subgroup_memory_preflight_checked = true;
  result.known_subgroup_memory_preflight_feasible = preflight.feasible;
  result.known_subgroup_memory_bytes_estimate = preflight.peak_bytes;
  result.known_subgroup_memory_live_bytes = preflight.live_bytes;
  result.known_subgroup_memory_schedule_bytes = preflight.schedule_bytes;
  result.known_subgroup_memory_schedule_decode_phase_peak_bytes = preflight.schedule_decode_phase_peak_bytes;
  result.known_subgroup_memory_hash_table_entries = preflight.hash_table_entries;
  result.known_subgroup_memory_hash_table_bytes = preflight.hash_table_bytes;
  result.known_subgroup_memory_row_action_bytes = preflight.row_action_bytes;
  result.known_subgroup_memory_permuted_row_bytes = preflight.permuted_row_bytes;
  result.known_subgroup_memory_output_buffer_bytes = preflight.output_buffer_bytes;
  result.known_subgroup_memory_writer_phase_peak_bytes = preflight.writer_phase_peak_bytes;
  result.known_subgroup_memory_cayley_output_buffer_bytes = preflight.cayley_output_buffer_bytes;
  result.known_subgroup_memory_cayley_phase_peak_bytes = preflight.cayley_phase_peak_bytes;
  result.known_subgroup_memory_winning_phase = preflight.winning_phase;
  result.known_subgroup_streaming_writer = true;
  result.known_subgroup_memory_refusal_reason = preflight.refusal_reason;
  if (!preflight.feasible) {
    throw std::runtime_error(known_subgroup_preflight_failure_message(preflight, cfg.memory_budget_mb));
  }
  ensure_tmp_dir();
  KnownSubgroupSeed seed_info;
  std::string spec;
  if (write_known_subgroup_file(col_generators, run.lw, marked, n, file_k, "K", preflight, seed_info)) {
    spec = file_k.filename().string() + "::K";
  }
  result.known_subgroup_generators_supplied = seed_info.generators_supplied;
  result.known_subgroup_generators_used = seed_info.generators_used;
  result.known_subgroup_generators_dropped = seed_info.generators_dropped;
  return spec;
}

static bool try_run_in_process_desauto(
    CoreRun &run,
    BackendOutcome &outcome,
    const std::string &backend_label) {
  const Config &cfg = run.cfg;
  AutomorphismRunResult &result = run.result;
  const WeightResult &lw = run.lw;
  const std::size_t n = run.n;
  if (n == 0U ||
      cfg.desauto_mode != "code" ||
      n > in_process_desauto::kInProcessExactMaxDegree ||
      cfg.keep_temp ||
      !cfg.known_subgroup_cols_path.empty() ||
      cfg.desauto_base_size > 0 ||
      cfg.desauto_strong_gens > 0 ||
      cfg.desauto_reduce_threshold > 0 ||
      cfg.desauto_max_word_length > 0 ||
      run.lw_rows_count > in_process_desauto::kInProcessExactMaxInvariantRows ||
      (cfg.desauto_path_explicit && !cfg.desauto_bundled)) {
    return false;
  }

  std::string desauto_cmd = cfg.desauto_path;
  if (native_common::has_slash(desauto_cmd)) {
    desauto_cmd = fs::absolute(desauto_cmd).string();
  }

  std::vector<in_process_desauto::Mask256> check_masks;
  check_masks.reserve(run.G_checks.size());
  for (const auto &row : run.G_checks) {
    in_process_desauto::Mask256 mask{};
    const std::size_t cols = std::min(n, row.size());
    for (std::size_t c = 0U; c < cols; ++c) {
      if (row[c] != 0U) {
        mask.set(static_cast<int>(c));
      }
    }
    check_masks.push_back(mask);
  }

  std::vector<in_process_desauto::Mask256> inv_masks;
  if (uses_packed_rows(lw)) {
    const std::size_t row_count =
        packed_row_count(lw.packed_rows.size(), lw.packed_words);
    inv_masks.reserve(row_count);
    const std::size_t words = std::min<std::size_t>(
        lw.packed_words, in_process_desauto::kMaskWords);
    for (std::size_t r = 0U; r < row_count; ++r) {
      const std::uint64_t *row_ptr = lw.packed_rows.data() + r * lw.packed_words;
      in_process_desauto::Mask256 mask{};
      for (std::size_t w = 0U; w < words; ++w) {
        const std::size_t bit_offset = w * 64U;
        if (bit_offset >= n) {
          break;
        }
        const std::size_t rem = n - bit_offset;
        const std::uint64_t tail_mask =
            rem >= 64U ? ~std::uint64_t{0} : ((std::uint64_t{1} << rem) - 1ULL);
        mask.w[w] = row_ptr[w] & tail_mask;
      }
      inv_masks.push_back(mask);
    }
  } else {
    inv_masks.reserve(lw.rows.size());
    for (const auto &row : lw.rows) {
      in_process_desauto::Mask256 mask{};
      const std::size_t cols = std::min(n, row.size());
      for (std::size_t c = 0U; c < cols; ++c) {
        if (row[c] != 0U) {
          mask.set(static_cast<int>(c));
        }
      }
      inv_masks.push_back(mask);
    }
  }
  const std::size_t block_points = lw.block_rows_in_vectors.size();
  inv_masks.reserve(inv_masks.size() + backend_block_row_count(lw));
  for_each_backend_block_row(lw, [&](std::size_t j) {
    in_process_desauto::Mask256 mask{};
    for (std::size_t col = j; col < n; col += block_points) {
      mask.set(static_cast<int>(col));
    }
    inv_masks.push_back(mask);
  });

  // The solver gets what the budget leaves beside the run's live owners and
  // the masks above; a budget it cannot fit falls back to Leon.
  const std::uint64_t solver_live_bytes = saturating_add_bytes(
      known_subgroup_live_owner_bytes(run.G_raw, run.vectors_override, run.G_checks, lw, result),
      static_cast<std::uint64_t>((check_masks.capacity() + inv_masks.capacity()) *
                                 sizeof(in_process_desauto::Mask256)));
  if (result.memory_budget_bytes == 0U || solver_live_bytes >= result.memory_budget_bytes) {
    return false;
  }
  const std::uint64_t solver_budget_bytes = result.memory_budget_bytes - solver_live_bytes;

  const auto t_c0 = autkit_clock::Clock::now();
  std::optional<std::string> cayley_text;
  try {
    in_process_desauto::InProcessCodeAutSolver solver(
        n, check_masks, inv_masks, cfg.desauto_timeout_sec,
        in_process_desauto::kInProcessDefaultMaxNodes, solver_budget_bytes);
    cayley_text = solver.solve_cayley_text();
  } catch (const permutation_group::BudgetExceeded &exc) {
    const auto t_c1 = autkit_clock::Clock::now();
    outcome.t_compute += std::chrono::duration<double>(t_c1 - t_c0).count();
    if (exc.timed_out) {
      throw AutomorphismBackendFailure(
          backend_label + " failed",
          124,
          desauto_cmd,
          "in-process partition-backtrack solver timed out",
          desauto_failure_hint(124, desauto_cmd));
    }
    return false;
  } catch (const std::bad_alloc &) {
    const auto t_c1 = autkit_clock::Clock::now();
    outcome.t_compute += std::chrono::duration<double>(t_c1 - t_c0).count();
    return false;
  }
  const auto t_c1 = autkit_clock::Clock::now();
  if (!cayley_text.has_value()) {
    return false;
  }
  outcome.t_compute += std::chrono::duration<double>(t_c1 - t_c0).count();
  run.perm_schedule.reset();

  const auto t_r0 = autkit_clock::Clock::now();
  BackendResultMemoryTelemetry backend_result_telemetry;
  try {
    const std::uint64_t backend_result_live_bytes =
        known_subgroup_live_owner_bytes(
            run.G_raw, run.vectors_override, run.G_checks, lw, result);
    const BackendResultTransportContext transport_context =
        backend_result_transport_context(
            cfg, result, run.G_raw, run.vectors_override, n);
    const std::uint64_t file_bytes =
        static_cast<std::uint64_t>(cayley_text->size());
    backend_result_telemetry.checked = true;
    backend_result_telemetry.budget_bytes = result.memory_budget_bytes;
    backend_result_telemetry.live_bytes = backend_result_live_bytes;
    backend_result_telemetry.post_core_transport_base_bytes =
        transport_context.post_core_base_bytes;
    backend_result_telemetry.binding_parse_base_bytes =
        transport_context.binding_parse_base_bytes;
    backend_result_telemetry.binding_copy_base_bytes =
        transport_context.binding_copy_base_bytes;
    backend_result_telemetry.file_bytes = file_bytes;
    backend_result_telemetry.text_owner_bytes = file_bytes;
    backend_result_telemetry.peak_bytes =
        saturating_add_bytes(backend_result_live_bytes, file_bytes);
    if (backend_result_telemetry.peak_bytes ==
            std::numeric_limits<std::uint64_t>::max() ||
        result.memory_budget_bytes == 0U ||
        backend_result_telemetry.peak_bytes > result.memory_budget_bytes) {
      backend_result_telemetry.refusal_reason =
          backend_result_telemetry.peak_bytes ==
                  std::numeric_limits<std::uint64_t>::max()
              ? "address-space-unrepresentable"
              : "memory-budget";
      throw std::runtime_error("desauto result refused by memory preflight");
    }
    outcome.aut = parse_desauto_text(
        *cayley_text,
        file_bytes,
        cfg.max_json_generators,
        backend_result_live_bytes,
        result.memory_budget_bytes,
        transport_context,
        backend_result_telemetry);
  } catch (...) {
    if (backend_result_telemetry.refusal_reason.empty()) {
      backend_result_telemetry.refusal_reason = "invalid-output";
    }
    publish_backend_result_memory(result, backend_result_telemetry);
    throw;
  }
  publish_backend_result_memory(result, backend_result_telemetry);
  const auto t_r1 = autkit_clock::Clock::now();
  outcome.t_io_read += std::chrono::duration<double>(t_r1 - t_r0).count();
  return true;
}

// Write the checks and invariant rows, run Leon's desauto on them and parse
// its group. The scratch files are removed when this returns or throws.
static void run_leon_desauto(CoreRun &run, BackendOutcome &outcome, const std::string &backend_label) {
  const auto t_in_process = autkit_clock::Clock::now();
  if (try_run_in_process_desauto(run, outcome, backend_label)) {
    return;
  }
  if (run.cfg.desauto_unchecked) {
    throw AutomorphismBackendFailure(kDesautoNeedsCheckMessage, kDesautoNeedsCheckReturnCode, run.cfg.desauto_path,
                                     "", "smoke-check --desauto, then rerun without --desauto-unchecked");
  }
  // Leon takes the Desauto time the in-process attempt left, not a fresh one.
  double leon_timeout_sec = run.cfg.desauto_timeout_sec;
  if (leon_timeout_sec > 0.0) {
    leon_timeout_sec -=
        std::chrono::duration<double>(autkit_clock::Clock::now() - t_in_process).count();
    if (!(leon_timeout_sec > 0.0)) {
      throw AutomorphismBackendFailure(
          backend_label + " failed",
          124,
          run.cfg.desauto_path,
          "the in-process solver used the Desauto time limit",
          desauto_failure_hint(124, run.cfg.desauto_path));
    }
  }
  const Config &cfg = run.cfg;
  AutomorphismRunResult &result = run.result;
  const WeightResult &lw = run.lw;
  const std::size_t n = run.n;
  // Leon repeats the supplied group name in its result. Fixed-width,
  // locale-free numeric components keep that result size (and therefore exact
  // memory telemetry) independent of PID/time/counter decimal digit counts.
  // The per-process counter separates concurrent in-process runs that read the
  // same clock tick.
  static std::atomic<std::uint64_t> scratch_sequence{0};
  const auto now_ticks =
      static_cast<std::uint64_t>(autkit_clock::Clock::now().time_since_epoch().count());
  const std::uint64_t sequence = scratch_sequence.fetch_add(1U, std::memory_order_relaxed);
  const std::string prefix = "automorphisms_" + fixed_width_lower_hex(static_cast<std::uint64_t>(::getpid())) +
                             "_" + backend_label + "_" + fixed_width_lower_hex(now_ticks) + "_" +
                             fixed_width_lower_hex(sequence);
  const fs::path tmp_dir = cfg.tmp_dir.empty() ? fs::temp_directory_path() : fs::path(cfg.tmp_dir);
  bool tmp_dir_ready = false;
  const std::function<void()> ensure_tmp_dir = [&]() {
    if (!tmp_dir_ready) {
      fs::create_directories(tmp_dir);
      tmp_dir_ready = true;
    }
  };
  const fs::path file_g = tmp_dir / (prefix + "_G");
  const fs::path file_v = tmp_dir / (prefix + "_V");
  const fs::path file_a = tmp_dir / (prefix + "_A");
  const fs::path file_log = tmp_dir / (prefix + ".log");
  ScratchFiles scratch({file_g, file_v, file_a, file_log}, cfg.keep_temp);

  std::string known_subgroup_spec;
  if (!cfg.known_subgroup_cols_path.empty()) {
    const fs::path file_k = tmp_dir / (prefix + "_K");
    scratch.add(file_k);
    known_subgroup_spec = write_known_subgroup_seed(run, file_k, ensure_tmp_dir);
  }

  // The low-weight search and K induction have ended. Release both schedules
  // before the Cayley writer phase priced above.
  run.perm_schedule.reset();
  ensure_tmp_dir();
  std::string desauto_cmd = cfg.desauto_path;
  if (native_common::has_slash(desauto_cmd)) {
    desauto_cmd = fs::absolute(desauto_cmd).string();
  }
  const bool matrix_mode = cfg.desauto_mode == "matrix";
  const auto t_w0 = autkit_clock::Clock::now();
  bool marked = false;
  std::size_t matrix_rows = 0U;
  std::size_t matrix_mark_cols = 0U;
  if (matrix_mode) {
    const auto [written_rows, mark_cols] =
        write_cayley_matrix_mode_v(lw, n, cfg.var_name, file_v);
    matrix_rows = written_rows;
    matrix_mark_cols = mark_cols;
    marked = mark_cols > 0U;
  } else {
    marked = leon_marks_block_rows(lw, run.G_checks, n);
    write_cayley_matrix(run.G_checks, n, cfg.var_name, file_g, marked);
    if (uses_packed_rows(lw)) {
      if (!lw.block_rows_in_vectors.empty()) {
        throw std::logic_error("block rows reached the Desauto writer as packed rows");
      }
      write_cayley_matrix_packed(
          lw.packed_rows,
          packed_row_count(lw.packed_rows.size(), lw.packed_words),
          lw.packed_ncols,
          lw.packed_words,
          cfg.var_name,
          file_v);
    } else {
      write_cayley_matrix(lw.rows, n, cfg.var_name, file_v, marked, &lw);
    }
  }
  const auto t_w1 = autkit_clock::Clock::now();
  outcome.t_io_write += std::chrono::duration<double>(t_w1 - t_w0).count();

  const auto t_c0 = autkit_clock::Clock::now();
  if (!cfg.known_subgroup_cols_path.empty()) {
    result.known_subgroup_backend_launch_attempted = true;
  }
  const int base_size = matrix_mode ? cfg.desauto_base_size : leon_base_size(cfg, lw, marked);
  result.desauto_base_size = base_size;
  const int rc = run_desauto_spawn(
      desauto_cmd,
      cfg.keep_temp ? std::vector<fs::path>{} : scratch.paths,
      tmp_dir,
      file_g.filename().string() + "::" + cfg.var_name,
      file_v.filename().string() + "::" + cfg.var_name,
      file_a.filename().string(),
      file_log,
      leon_timeout_sec,
      base_size,
      cfg.desauto_strong_gens,
      cfg.desauto_reduce_threshold,
      cfg.desauto_max_word_length,
      known_subgroup_spec,
      helper_memory_limit_bytes(result.memory_budget_bytes),
      &result.helper_memory_footprint_bytes,
      matrix_mode);
  const auto t_c1 = autkit_clock::Clock::now();
  outcome.t_compute += std::chrono::duration<double>(t_c1 - t_c0).count();
  if (rc == kDesautoMemoryStopped && result.helper_memory_footprint_bytes > 0U) {
    throw AutomorphismBackendFailure(
        "desauto was stopped at its footprint: " + std::to_string(result.helper_memory_footprint_bytes >> 20U) +
            " MB, above " +
            helper_memory_bound_text(helper_memory_limit_bytes(result.memory_budget_bytes), result.memory_budget_bytes),
        rc, desauto_cmd, std::string(), "pass timeout_sec, a larger memory_budget_mb, or fewer invariant rows");
  }
  if (rc != 0) {
    std::string log_excerpt;
    std::ifstream inlog(file_log);
    if (inlog) {
      std::ostringstream b;
      b << inlog.rdbuf();
      log_excerpt = b.str();
      if (log_excerpt.size() > 1200) {
        log_excerpt.resize(1200);
        log_excerpt += "...";
      }
    }
    throw AutomorphismBackendFailure(
        backend_label + " failed", rc, desauto_cmd, log_excerpt, desauto_failure_hint(rc, desauto_cmd));
  }
  const auto t_r0 = autkit_clock::Clock::now();
  BackendResultMemoryTelemetry backend_result_telemetry;
  try {
    const std::uint64_t backend_result_live_bytes =
        known_subgroup_live_owner_bytes(run.G_raw, run.vectors_override, run.G_checks, lw, result);
    const BackendResultTransportContext transport_context =
        backend_result_transport_context(cfg, result, run.G_raw, run.vectors_override, n);
    outcome.aut = parse_desauto_file(
        file_a,
        cfg.max_json_generators,
        backend_result_live_bytes,
        result.memory_budget_bytes,
        transport_context,
        backend_result_telemetry);
  } catch (...) {
    if (backend_result_telemetry.refusal_reason.empty()) {
      backend_result_telemetry.refusal_reason = "invalid-output";
    }
    publish_backend_result_memory(result, backend_result_telemetry);
    throw;
  }
  publish_backend_result_memory(result, backend_result_telemetry);
  if (matrix_mode) {
    strip_leon_matrix_rows_and_mark(outcome.aut.generators, matrix_rows, n, matrix_mark_cols);
  } else if (marked) {
    strip_leon_mark(outcome.aut.generators, n);
  }
  const auto t_r1 = autkit_clock::Clock::now();
  outcome.t_io_read += std::chrono::duration<double>(t_r1 - t_r0).count();
}

static BackendOutcome run_automorphism_backend(CoreRun &run) {
  const Config &cfg = run.cfg;
  const WeightResult &lw = run.lw;
  const std::size_t n = run.n;
  BackendOutcome outcome;
  bool invariant_rows_all_zero = true;
  for (std::size_t weight = 1U; weight < lw.weight_counts.size(); ++weight) {
    invariant_rows_all_zero = invariant_rows_all_zero && lw.weight_counts[weight] == 0U;
  }
  const bool block_constraint_requested = cfg.tb > 1 && (cfg.add_b || cfg.add_b_to_checks);
  const bool canonical_block_invariants =
      block_constraint_requested &&
      (!cfg.add_b || invariant_rows_are_zero_or_complete_b(lw, n, cfg.tb)) &&
      (cfg.add_b || invariant_rows_all_zero);
  if (cfg.backend == "none") {
    outcome.aut.order_text.reset_one();
    outcome.method = "none";
  } else if (run.input_rank_zero && block_constraint_requested && canonical_block_invariants) {
    // The zero code plus canonical [I|...|I] structure has exactly the
    // block-major wreath product S_tb wr S_(n/tb). Leon's desauto takes a
    // nonzero-row basis, so return a constant-size canonical proof family.
    outcome.aut = analytic_block_wreath_automorphism_group(n, cfg.tb, cfg.max_json_generators);
    outcome.method = "analytic-block-wreath";
  } else if (run.input_rank_zero && !block_constraint_requested && invariant_rows_all_zero) {
    // Aut({0}) is S_n. Leon desauto reads nonzero-row check matrices, so
    // discharge this exact case analytically and return the standard
    // generators that the Python layer independently validates and orders.
    outcome.aut = analytic_symmetric_automorphism_group(n, cfg.max_json_generators);
    outcome.method = "analytic-symmetric";
  } else if (run.input_rank_zero) {
    // Aut({0}) meets Stab(V) in Stab(V), which is also Aut(<1...1>) meet Stab(V):
    // every permutation keeps the all-ones word. Leon reads nonzero-row check
    // matrices, so it searches the repetition code with the invariant rows
    // (block rows appended to the checks already sum to the all-ones word).
    if (run.G_checks.empty()) {
      run.G_checks.push_back(Row(n, 1U));
    }
    const auto t_b0 = autkit_clock::Clock::now();
    run_leon_desauto(run, outcome, "desauto");
    outcome.method = "desauto";
    outcome.t_total = std::chrono::duration<double>(autkit_clock::Clock::now() - t_b0).count();
    outcome.t_desauto = outcome.t_total;
  } else if (n == 0U) {
    outcome.aut.order_text.reset_one();
    outcome.method = "none";
  } else if (run.lw_rows_count == 0U) {
    // A nonzero code whose search retained no class (weight bounds that hold
    // none, say) gives Desauto no invariant rows: its group is not the trivial one.
    throw std::runtime_error(
        "the low-weight search retained no invariant rows for a nonzero code; Desauto cannot run");
  } else if (cfg.backend == "desauto") {
    const auto t_b0 = autkit_clock::Clock::now();
    run_leon_desauto(run, outcome, "desauto");
    outcome.method = "desauto";
    const auto t_b1 = autkit_clock::Clock::now();
    outcome.t_total = std::chrono::duration<double>(t_b1 - t_b0).count();
    outcome.t_desauto = outcome.t_total;
  }
  return outcome;
}

static void finalize_core_result(CoreRun &run,
                                 BackendOutcome &outcome,
                                 autkit_clock::Clock::time_point t_start) {
  const Config &cfg = run.cfg;
  AutomorphismRunResult &result = run.result;
  const WeightResult &lw = run.lw;
  const std::size_t n = run.n;
  const auto t_end = autkit_clock::Clock::now();
  const double t_tot = std::chrono::duration<double>(t_end - t_start).count();
  result.ok = true;
  result.return_code = 0;
  result.generators_truncated = outcome.aut.generators.size() < outcome.aut.generator_count;
  result.order = std::move(outcome.aut.order_text);
  result.generator_count = outcome.aut.generator_count;
  result.generators = std::move(outcome.aut.generators);
  // Row counts, columns, the GE backend and the heuristic time were published
  // by publish_low_weight_telemetry before the backend ran.
  result.backend_method = outcome.method;
  result.method = lw.method + "+" + outcome.method;
  result.time_desauto_sec = outcome.t_desauto;
  result.time_backend_total_sec = outcome.t_total;
  result.time_backend_compute_sec = outcome.t_compute;
  result.time_backend_io_write_sec = outcome.t_io_write;
  result.time_backend_io_read_sec = outcome.t_io_read;
  result.time_total_sec = t_tot;
  // The weight histogram was computed before the backend ran, so failure
  // payloads carry it too; it is reused here instead of traversing every row.
  if (!cfg.codeword_store_path.empty()) {
    // The store header's min/max/weight_counts are in the same metric as
    // retained_weight_classes, which is block support whenever tb > 1.
    const auto store = write_weight_result_codeword_store(cfg.codeword_store_path,
                                                          lw,
                                                          n,
                                                          headline_weight_counts(result),
                                                          result.retained_weight_classes,
                                                          result.method,
                                                          "native-store",
                                                          result.low_weight_stop_reason,
                                                          cfg.tb);
    result.codeword_output_native_direct = true;
    result.codeword_output_path = cfg.codeword_store_path;
    result.codeword_output_rows = store.rows;
    result.codeword_output_bytes = store.bytes;
    result.codeword_output_packed_row_bytes = store.packed_bytes_per_row;
    result.codeword_output_storage = "packed";
    result.codeword_output_compression = "zip-stored";
  }
  if (cfg.capture_vectors_for_binding) {
    // The Python binding receives the generated rows in memory, without an
    // intermediate dump and readback.
    if (uses_packed_rows(lw)) {
      result.vectors_binary_blob = binary_matrix_blob_from_packed(
          lw.packed_rows,
          packed_row_count(lw.packed_rows.size(), lw.packed_words),
          lw.packed_ncols,
          lw.packed_words);
    } else {
      result.vectors_binary_blob = binary_matrix_blob_from_matrix(lw.rows, n);
    }
  }
  if (cfg.profile) {
    result.peak_rss_mb = bytes_to_mb(peak_rss_bytes());
  }
}

static AutomorphismRunResult run_automorphism_core_result(Config cfg,
                                                  const Matrix &G_input,
                                                  const Matrix *vectors_override,
                                                  const PackedMatrix *packed_input = nullptr) {
  const auto t_start = autkit_clock::Clock::now();
  AutomorphismRunResult result;
  stamp_config_telemetry(cfg, result);
  try {
    CoreRun run(cfg, result, G_input, vectors_override, packed_input);
    admit_input_basis(run);
    apply_adaptive_trials(run);
    result.trials = cfg.trials;
    result.stab_trials = cfg.stab_trials;
    result.stab_target = cfg.stab_target;
    result.unique_target = cfg.unique_target;
    result.unique_target_weight = cfg.unique_target_weight;
    result.saturation_target = cfg.saturation_target;
    result.saturation_min_hits = cfg.saturation_min_hits;
    result.low_weight_timeout_sec = cfg.low_weight_timeout_sec;
    result.max_exhaustive_rows = cfg.max_exhaustive_rows;
    result.max_vectors = cfg.max_vectors;
    result.low_weight_class_count = cfg.low_weight_class_count;

    const auto t_lw0 = autkit_clock::Clock::now();
    plan_low_weight_search(run);
    run_low_weight_search(run);
    augment_with_block_rows(run);
    apply_fallback_basis(run);
    // G_for_vectors has no consumer beyond search, augmentation and the
    // fallback transfer. Release its duplicate basis slab before dumps,
    // automorphism backends, result serialization or capture buffers.
    run.G_for_vectors = Matrix();
    dump_low_weight_rows(run);
    const auto t_lw1 = autkit_clock::Clock::now();
    const double t_lw = std::chrono::duration<double>(t_lw1 - t_lw0).count();
    publish_low_weight_telemetry(run, t_lw);

    BackendOutcome outcome = run_automorphism_backend(run);
    finalize_core_result(run, outcome, t_start);
    return result;
  } catch (const AutomorphismBackendFailure &ex) {
    result.ok = false;
    result.message = ex.what();
    result.return_code = ex.return_code;
    result.desauto_cmd = ex.desauto_cmd;
    result.log_excerpt = ex.log_excerpt;
    result.hint = ex.hint;
    return result;
  } catch (const std::exception &ex) {
    result.ok = false;
    result.message = ex.what();
    result.return_code = 1;
    return result;
  }
}


static int run_cli_result(Config cfg,
                                   const Matrix &G_input,
                                   const Matrix *vectors_override) {
  const bool quiet = cfg.quiet;
  AutomorphismRunResult result = run_automorphism_core_result(std::move(cfg), G_input, vectors_override);
  emit_automorphisms_result_json(std::cout, result);
  if (result.ok && !quiet) {
    std::cerr << "[automorphisms] order=" << result.order
              << " rows_v=" << result.rows_v
              << " method=" << result.method << "\n";
  }
  return result.ok ? 0 : 1;
}

// ============================================================================
// §10. Public Native Entrypoints (automorphism_core Namespace)
// ============================================================================

namespace automorphism_core {

void prepare_run_options_from_environment(RunOptions &options) {
  options.prepared_timeline_enabled =
      low_weight::timeline_collection_enabled();
  const char *paired_env = std::getenv("AUTKIT_RANDOM_GE_PAIRED");
  if (paired_env != nullptr && std::string(paired_env) == "1") {
    options.prepared_random_ge_paired = 1;
  } else if (paired_env != nullptr && std::string(paired_env) == "0") {
    options.prepared_random_ge_paired = 0;
  } else {
    options.prepared_random_ge_paired = -1;
  }
  // AUTKIT_RANDOM_GE_PAIR_SCAN=0 keeps random-GE's plain trial and 1 runs its pair pass wherever it applies; unset,
  // or any other value (auto, say), its gate decides.
  const char *pair_scan_env = std::getenv("AUTKIT_RANDOM_GE_PAIR_SCAN");
  if (pair_scan_env != nullptr && std::string(pair_scan_env) == "1") {
    options.prepared_random_ge_pair_scan = 1;
  } else if (pair_scan_env != nullptr && std::string(pair_scan_env) == "0") {
    options.prepared_random_ge_pair_scan = 0;
  } else {
    options.prepared_random_ge_pair_scan = -1;
  }
  options.environment_controls_prepared = true;
}

namespace {

Config parse_library_config(const std::vector<std::string> &extra,
                            const std::string &matrix_path,
                            bool have_vectors,
                            const RunOptions &options) {
  std::vector<std::string> args;
  args.reserve(extra.size() + 5U);
  args.push_back("automorphisms");
  args.push_back("--matrix");
  args.push_back(matrix_path);
  if (have_vectors) {
    args.push_back("--vectors");
    args.push_back("__native_vectors__");
  }
  args.insert(args.end(), extra.begin(), extra.end());

  std::vector<char *> argv;
  argv.reserve(args.size() + 1U);
  for (std::string &arg : args) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);

  Config cfg;
  std::string parse_err;
  if (!parse_args(
          static_cast<int>(args.size()), argv.data(), cfg, parse_err,
          &options)) {
    throw std::runtime_error(parse_err);
  }
  cfg.capture_vectors_for_binding = options.capture_vectors;
  cfg.binding_transport = true;
  cfg.codeword_store_path = options.codeword_store_path;
  return cfg;
}

RunResponse execute(Config cfg, const Matrix &matrix, const Matrix *vectors,
                    const PackedMatrix *packed_matrix = nullptr) {
  AutomorphismRunResult result =
      run_automorphism_core_result(std::move(cfg), matrix, vectors, packed_matrix);
  std::ostringstream payload;
  // Preserve the full native double precision expected by Python callers.
  payload.precision(17);
  emit_automorphisms_result_json(payload, result);
  RunResponse response;
  response.payload_json = payload.str();
  response.vectors_binary_blob = std::move(result.vectors_binary_blob);
  response.return_code = result.return_code;
  return response;
}

struct NativeMatrixAdmission {
  std::size_t rows = 0U;
  std::size_t cols = 0U;
  std::uint64_t dense_bytes = 0U;
  std::uint64_t decode_peak_bytes = 0U;
};

static std::uint64_t native_budget_bytes(const Config &cfg) {
  return saturating_mul_bytes(
      static_cast<std::uint64_t>(std::max(0, cfg.memory_budget_mb)),
      1024ULL * 1024ULL);
}

static NativeMatrixAdmission native_matrix_dimensions(
    std::size_t rows,
    std::size_t cols) {
  if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::length_error(
        "native matrix dimensions exceed the signed-index limit");
  }
  NativeMatrixAdmission plan;
  plan.rows = rows;
  plan.cols = cols;
  plan.dense_bytes = saturating_mul_bytes(
      static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(cols));
  plan.decode_peak_bytes = plan.dense_bytes;
  return plan;
}

static void enforce_native_input_admission(
    std::uint64_t estimate,
    std::uint64_t budget,
    const char *label) {
  if (budget == 0U ||
      estimate == std::numeric_limits<std::uint64_t>::max() ||
      estimate > budget) {
    std::ostringstream message;
    message << label << " refused by native input memory preflight"
            << " (estimated_peak_bytes=" << estimate
            << ", memory_budget_bytes=" << budget << ")";
    throw std::runtime_error(message.str());
  }
}

static NativeMatrixAdmission inspect_bmat_header(
    const std::uint8_t *header,
    std::size_t total_bytes,
    const char *label) {
  if (header == nullptr || total_bytes < 32U ||
      std::memcmp(header, native_common::kDenseBinaryMatrixMagic, 8U) != 0) {
    throw std::runtime_error(std::string(label) +
                             " has an invalid .bmat header");
  }
  const std::uint64_t rows64 = native_common::load_u64_le(header + 8U);
  const std::uint64_t cols64 = native_common::load_u64_le(header + 16U);
  const std::uint64_t words64 = native_common::load_u64_le(header + 24U);
  if (rows64 > static_cast<std::uint64_t>(
                   std::numeric_limits<std::size_t>::max()) ||
      cols64 > static_cast<std::uint64_t>(
                   std::numeric_limits<std::size_t>::max())) {
    throw std::length_error(std::string(label) +
                            " dimensions exceed platform size limits");
  }
  const std::uint64_t expected_words =
      cols64 / 64ULL + (cols64 % 64ULL != 0ULL ? 1ULL : 0ULL);
  if (words64 != expected_words) {
    throw std::runtime_error(std::string(label) +
                             " has an invalid .bmat word count");
  }
  const std::uint64_t payload_bytes = saturating_mul_bytes(
      saturating_mul_bytes(rows64, words64), 8ULL);
  const std::uint64_t required_bytes =
      saturating_add_bytes(32ULL, payload_bytes);
  if (required_bytes == std::numeric_limits<std::uint64_t>::max() ||
      required_bytes != static_cast<std::uint64_t>(total_bytes)) {
    throw std::runtime_error(std::string(label) +
                             " has an invalid .bmat payload length");
  }
  return native_matrix_dimensions(
      static_cast<std::size_t>(rows64), static_cast<std::size_t>(cols64));
}

static NativeMatrixAdmission inspect_matrix_file_for_admission(
    const std::string &path,
    std::uint64_t budget_bytes,
    native_common::DenseBinaryMatrixDimensions *dimensions_out = nullptr,
    bool require_nonempty = true) {
  const native_common::DenseBinaryMatrixDimensions dimensions =
      native_common::read_dense_binary_matrix_file_dimensions(
          path, require_nonempty,
          native_common::matrix_text_line_limit_for_budget(budget_bytes));
  NativeMatrixAdmission plan =
      native_matrix_dimensions(dimensions.rows, dimensions.cols);
  if (!dimensions.binary_format) {
    // The shared text decoder retains one capped logical line and writes
    // directly into the final contiguous dense owner. It never retains the
    // complete file or a second row matrix.
    plan.decode_peak_bytes = std::max(
        native_common::matrix_text_scan_scratch_bytes(dimensions),
        saturating_add_bytes(
            plan.dense_bytes,
            native_common::matrix_text_second_pass_scratch_bytes(
                dimensions)));
  }
  if (dimensions_out != nullptr) {
    *dimensions_out = dimensions;
  }
  return plan;
}

Matrix matrix_from_view(MatrixView view, const char *label) {
  if ((view.rows != 0U && view.cols != 0U) && view.data == nullptr) {
    throw std::runtime_error(std::string(label) + " data is null");
  }
  Matrix out(view.rows, view.cols);
  const std::size_t bytes = out.size_bytes();
  if (bytes != 0U) {
    if (byte_pack::has_nonbinary_byte(view.data, bytes)) {
      throw std::invalid_argument(
          std::string(label) + " entries must be binary (0 or 1)");
    }
    std::memcpy(out.data(), view.data, bytes);
  }
  return out;
}

Matrix matrix_from_blob(ByteView view, const char *label) {
  if (view.size != 0U && view.data == nullptr) {
    throw std::runtime_error(std::string(label) + " data is null");
  }
  return native_common::read_dense_bmat_blob<Matrix, Row>(
      view.data, view.size, label);
}

// A low-weight run with no automorphism backend, no external vectors and no
// block rows reads the input only through the search, which works on packed
// rows: the blob is decoded straight into packed rows and never into bytes.
bool packed_low_weight_lane(const Config &cfg, bool have_vectors) {
  return !have_vectors && cfg.backend == "none" &&
         (cfg.lw_mode == "random-ge" || cfg.lw_mode == "exhaustive") &&
         !(cfg.tb > 1 && (cfg.add_b || cfg.add_b_to_checks));
}

}  // namespace

RunResponse run_dense(MatrixView matrix, const RunOptions &options) {
  Config cfg =
      parse_library_config(options.argv, "__native_matrix__", false, options);
  const NativeMatrixAdmission matrix_plan =
      native_matrix_dimensions(matrix.rows, matrix.cols);
  enforce_native_input_admission(
      matrix_plan.dense_bytes, native_budget_bytes(cfg), "dense input copy");
  const Matrix input = matrix_from_view(matrix, "matrix");
  return execute(std::move(cfg), input, nullptr);
}

RunResponse run_binary(ByteView matrix_blob,
                       std::optional<ByteView> vectors_blob,
                       const RunOptions &options) {
  Config cfg = parse_library_config(
      options.argv, "__native_matrix__", vectors_blob.has_value(), options);
  const NativeMatrixAdmission matrix_plan = inspect_bmat_header(
      matrix_blob.data, matrix_blob.size, "matrix native blob");
  std::uint64_t input_peak = matrix_plan.dense_bytes;
  if (vectors_blob.has_value()) {
    const NativeMatrixAdmission vectors_plan = inspect_bmat_header(
        vectors_blob->data, vectors_blob->size, "vectors native blob");
    if (vectors_plan.cols != matrix_plan.cols) {
      throw std::runtime_error(
          "vectors matrix column count does not match matrix");
    }
    input_peak = saturating_add_bytes(input_peak, vectors_plan.dense_bytes);
  }
  if (packed_low_weight_lane(cfg, vectors_blob.has_value())) {
    // inspect_bmat_header admitted the 32-byte header and the payload length.
    enforce_native_input_admission(
        static_cast<std::uint64_t>(matrix_blob.size - 32U), native_budget_bytes(cfg),
        "binary input decode");
    const PackedMatrix packed = native_common::read_packed_bmat_blob<PackedMatrix>(
        matrix_blob.data, matrix_blob.size, "matrix");
    return execute(std::move(cfg), Matrix(), nullptr, &packed);
  }
  enforce_native_input_admission(
      input_peak, native_budget_bytes(cfg), "binary input decode");
  const Matrix input = matrix_from_blob(matrix_blob, "matrix");
  Matrix vector_rows;
  const Matrix *vectors_ptr = nullptr;
  if (vectors_blob.has_value()) {
    vector_rows = matrix_from_blob(*vectors_blob, "vectors");
    vectors_ptr = &vector_rows;
  }
  return execute(std::move(cfg), input, vectors_ptr);
}

int cli_main(int argc, char **argv) {
  // Taken while this process has one thread (caller_lifeline.hpp); watched once the arguments are parsed.
  const int inherited_lifeline = autkit_take_inherited_lifeline();
  Config cfg;
  std::string parse_err;
  RunOptions prepared_options;
  try {
    prepare_run_options_from_environment(prepared_options);
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 2;
  }
  if (!parse_args(argc, argv, cfg, parse_err, &prepared_options)) {
    std::cerr << parse_err << "\n";
    return 2;
  }
  try {
    if (cfg.lifeline_fd >= 0) {
      if (cfg.tmp_dir.empty()) {
        throw std::invalid_argument("--lifeline-fd requires the caller's own --tmp-dir");
      }
      if (!is_safe_private_scratch_dir(fs::path(cfg.tmp_dir), true)) {
        throw std::invalid_argument("--lifeline-fd refuses a root, current or system temp --tmp-dir");
      }
      watch_caller_lifeline(cfg.lifeline_fd, fs::path(cfg.tmp_dir), true);
    } else if (inherited_lifeline >= 0) {
      // The runner's lifeline: the scratch directory goes too when the caller named a private autkit_* one.
      watch_caller_lifeline(inherited_lifeline, fs::path(cfg.tmp_dir), false);
    }
    cfg.desauto_path = native_common::resolve_helper_path_for_invocation(
        cfg.desauto_path,
        (argc > 0 && argv != nullptr && argv[0] != nullptr) ? std::string(argv[0]) : std::string(),
        {fs::path("third_party") / "leon" / "desauto"},
        cfg.desauto_path_explicit);
    native_common::DenseBinaryMatrixDimensions matrix_dimensions;
    const std::uint64_t budget_bytes = native_budget_bytes(cfg);
    const NativeMatrixAdmission matrix_plan =
        inspect_matrix_file_for_admission(
            cfg.matrix_path, budget_bytes, &matrix_dimensions);
    std::uint64_t file_decode_peak = matrix_plan.decode_peak_bytes;
    native_common::DenseBinaryMatrixDimensions vectors_dimensions;
    if (!cfg.vectors_path.empty()) {
      const NativeMatrixAdmission vectors_plan =
          inspect_matrix_file_for_admission(
              cfg.vectors_path, budget_bytes,
              &vectors_dimensions, false);
      if (vectors_plan.cols != 0U && matrix_plan.cols != 0U &&
          vectors_plan.cols != matrix_plan.cols) {
        throw std::runtime_error(
            "vectors matrix column count does not match matrix");
      }
      file_decode_peak = std::max(
          file_decode_peak,
          saturating_add_bytes(matrix_plan.dense_bytes,
                               vectors_plan.decode_peak_bytes));
    }
    enforce_native_input_admission(
        file_decode_peak, native_budget_bytes(cfg), "matrix file decode");
    Matrix G_raw = read_binary_matrix(cfg.matrix_path, &matrix_dimensions);
    Matrix vector_rows;
    const Matrix *vectors_ptr = nullptr;
    if (!cfg.vectors_path.empty()) {
      vector_rows = read_binary_matrix(
          cfg.vectors_path, &vectors_dimensions, false);
      vectors_ptr = &vector_rows;
    }
    // Pass the admitted external source into the core just like every library
    // transport. This lets the pre-basis live-set check account for the source
    // before allocating the independent-basis working/result slabs, and avoids
    // a second lazy file read after those slabs already exist.
    return run_cli_result(cfg, G_raw, vectors_ptr);
  } catch (const std::exception &ex) {
    std::cout << "{\"status\":\"error\",\"message\":\"" << json_escape(ex.what())
              << "\",\"requested_threads\":" << cfg.threads
              << ",\"effective_threads\":0}\n";
    return 1;
  }
}

}  // namespace automorphism_core
