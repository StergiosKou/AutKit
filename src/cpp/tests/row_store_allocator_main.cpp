// Row-store allocator under the sanitizers: a 4 KiB mapping threshold sends
// most buffers through mmap/munmap (in ASan builds too), and the heap/mapped
// boundary is crossed in both directions by growth, copies, swaps and shrinks.
#include <cstdint>
#include <cstdio>
#include <vector>

#define AUTKIT_ROW_STORE_MAPPED_BYTES (std::size_t{1} << 12U)
#include "low_weight/row_store_allocator.hpp"

using low_weight_native::RowStoreVector;

static int fail(const char *what) {
  std::fprintf(stderr, "row_store_allocator: %s\n", what);
  return 1;
}

int main() {
  for (int round = 0; round < 20; ++round) {
    RowStoreVector<std::uint64_t> grown;
    for (std::uint64_t value = 0; value < 200000U; ++value) {
      grown.push_back(value * 3U);
    }
    RowStoreVector<std::uint64_t> copy = grown;
    if (copy.size() != grown.size() || copy.back() != 3U * 199999U) {
      return fail("copy");
    }
    copy.resize(100U);
    copy.shrink_to_fit();  // mapped -> heap
    if (copy[99] != 297U) {
      return fail("shrink");
    }
    copy.swap(grown);
    if (grown.size() != 100U || copy.size() != 200000U) {
      return fail("swap");
    }
    grown = copy;  // heap -> mapped by assignment
    RowStoreVector<std::uint32_t> zeros(100000U, 7U);
    for (const std::uint32_t value : zeros) {
      if (value != 7U) {
        return fail("fill");
      }
    }
    std::vector<RowStoreVector<std::uint64_t>> many(8, RowStoreVector<std::uint64_t>(1024U, 1U));
    for (auto &buffer : many) {
      buffer.assign(buffer.size() * 4U, 2U);
    }
  }
  return 0;
}
