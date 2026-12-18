// The Brouwer-Zimmermann core stays within its memory budget: every heap
// allocation made during run_bz is counted through the global operator new,
// and the peak of the bytes live at once must neither exceed the budget nor,
// beyond a small uncharged allowance, the peak the core reports.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "core/low_weight/bz_low_weight.hpp"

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

using low_weight_native::BzOptions;
using low_weight_native::PackedMatrixView;

struct Case {
  std::string name;
  std::size_t rows;
  std::size_t cols;
  std::vector<std::uint64_t> words;
  int threads;
  int class_count;
  double timeout_sec;
  int budget_mb = 1;
};

Case make_case(std::string name, std::size_t rows, std::size_t cols, int threads, int class_count, double timeout) {
  return Case{std::move(name), rows, cols, std::vector<std::uint64_t>(rows * ((cols + 63U) / 64U), 0U), threads,
              class_count, timeout};
}

void set_bit(Case &item, std::size_t row, std::size_t col) {
  const std::size_t words = (item.cols + 63U) / 64U;
  item.words[row * words + col / 64U] |= std::uint64_t{1} << (col % 64U);
}

std::vector<Case> cases() {
  std::vector<Case> out;
  Case repetition = make_case("repetition-10000", 1U, 10000U, 1, 0, 1.0);
  for (std::size_t col = 0U; col < repetition.cols; ++col) {
    set_bit(repetition, 0U, col);
  }
  out.push_back(std::move(repetition));
  Case identity = make_case("identity-100", 100U, 100U, 1, 100, 0.0);
  for (std::size_t row = 0U; row < 100U; ++row) {
    set_bit(identity, row, row);
  }
  out.push_back(std::move(identity));
  Case padded = make_case("identity-127-zero-rows", 383U, 127U, 2, 2, 0.0);
  for (std::size_t row = 0U; row < 127U; ++row) {
    set_bit(padded, row, row);
  }
  out.push_back(std::move(padded));
  Case dense = make_case("random-30x60", 30U, 60U, 2, 0, 5.0);
  std::uint64_t state = 7U;
  for (std::size_t row = 0U; row < dense.rows; ++row) {
    for (std::size_t col = 0U; col < dense.cols; ++col) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      if ((state >> 63U) != 0U) {
        set_bit(dense, row, col);
      }
    }
  }
  out.push_back(std::move(dense));
  Case roomy = make_case("identity-100-32mib", 100U, 100U, 2, 100, 0.0);
  roomy.budget_mb = 32;
  for (std::size_t row = 0U; row < 100U; ++row) {
    set_bit(roomy, row, row);
  }
  out.push_back(std::move(roomy));
  return out;
}

// The peak the core reports in its payload.
std::uint64_t reported_peak(const std::string &payload) {
  const std::string key = "\"bz_memory_peak_bytes\":";
  const std::size_t at = payload.find(key);
  return at == std::string::npos ? 0U : std::strtoull(payload.c_str() + at + key.size(), nullptr, 10);
}

// Allocations outside the charged working set: the worker pool's threads and
// queue, the payload text and the response itself.
constexpr std::uint64_t kUnchargedBytes = std::uint64_t{64} << 10U;

}  // namespace

int main() {
  int failures = 0;
  for (Case &item : cases()) {
    const std::uint64_t budget_bytes = static_cast<std::uint64_t>(item.budget_mb) << 20U;
    BzOptions options;
    options.threads = item.threads;
    options.memory_budget_mb = item.budget_mb;
    options.class_count = item.class_count;
    options.timeout_sec = item.timeout_sec;
    low_weight_native::prepare_bz_options_from_environment(options);
    const PackedMatrixView view{item.words.data(), item.rows, item.cols, (item.cols + 63U) / 64U};
    const std::uint64_t baseline = live_bytes.load();
    peak_bytes.store(baseline);
    std::uint64_t used = 0U;
    {
      const low_weight_native::LowWeightResponse response = low_weight_native::run_bz(view, options);
      // The payload text is outside the core's working set; the rows are within it.
      used = peak_bytes.load() - baseline;
      if (used > budget_bytes) {
        std::printf("%s: %llu bytes live at once exceed the %llu-byte budget (%s)\n", item.name.c_str(),
                    static_cast<unsigned long long>(used), static_cast<unsigned long long>(budget_bytes),
                    response.payload_json.substr(0U, 200U).c_str());
        ++failures;
      }
      const std::uint64_t reported = reported_peak(response.payload_json);
      if (used > reported + kUnchargedBytes) {
        std::printf("%s: %llu bytes live at once exceed the reported peak %llu\n", item.name.c_str(),
                    static_cast<unsigned long long>(used), static_cast<unsigned long long>(reported));
        ++failures;
      }
    }
  }
  if (failures != 0) {
    return 1;
  }
  std::printf("bz memory budget passed\n");
  return 0;
}
