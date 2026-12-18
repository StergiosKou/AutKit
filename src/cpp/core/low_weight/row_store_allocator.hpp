// Allocator for large native row buffers: the low-weight row store and the
// packed rows a search returns.
#pragma once

#include <cstddef>
#include <limits>
#include <new>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#if !defined(MAP_ANON) && defined(MAP_ANONYMOUS)
#define MAP_ANON MAP_ANONYMOUS
#endif
#endif

// Buffers of AUTKIT_ROW_STORE_MAPPED_BYTES and more are mapped from the OS.
// The default heap-only cases are Windows and AddressSanitizer builds (ASan
// does not instrument mapped memory); a build that defines the threshold
// itself maps under ASan too, which is how the allocator test exercises it.
#if !defined(AUTKIT_ROW_STORE_MAPPED_BYTES)
#define AUTKIT_ROW_STORE_MAPPED_BYTES (std::size_t{1} << 20U)
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define AUTKIT_ROW_STORE_HEAP_ONLY 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define AUTKIT_ROW_STORE_HEAP_ONLY 1
#endif
#endif
#if defined(_WIN32) && !defined(AUTKIT_ROW_STORE_HEAP_ONLY)
#define AUTKIT_ROW_STORE_HEAP_ONLY 1
#endif

namespace low_weight_native {

// Every growth step of a std::vector frees the buffer it outgrew, and the
// system allocator may keep such freed large blocks resident (macOS does).
// Mapped buffers are unmapped when freed, which returns them at once.
// Smaller buffers use the heap.
template <typename T>
struct RowStoreAllocator {
  using value_type = T;
  static constexpr std::size_t kMappedBytes = AUTKIT_ROW_STORE_MAPPED_BYTES;

  RowStoreAllocator() noexcept = default;
  template <typename U>
  RowStoreAllocator(const RowStoreAllocator<U> &) noexcept {}

  T *allocate(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::bad_array_new_length();
    }
    const std::size_t bytes = count * sizeof(T);
#if !defined(AUTKIT_ROW_STORE_HEAP_ONLY)
    if (bytes >= kMappedBytes) {
      void *mapped = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (mapped == MAP_FAILED) {
        throw std::bad_alloc();
      }
      return static_cast<T *>(mapped);
    }
#endif
#if defined(__cpp_aligned_new)
    if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
      return static_cast<T *>(::operator new(bytes, std::align_val_t{alignof(T)}));
    }
#endif
    return static_cast<T *>(::operator new(bytes));
  }

  void deallocate(T *pointer, std::size_t count) noexcept {
    (void)count;
#if !defined(AUTKIT_ROW_STORE_HEAP_ONLY)
    if (count * sizeof(T) >= kMappedBytes) {
      ::munmap(pointer, count * sizeof(T));
      return;
    }
#endif
#if defined(__cpp_aligned_new)
    if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
      ::operator delete(pointer, std::align_val_t{alignof(T)});
      return;
    }
#endif
    ::operator delete(pointer);
  }

  template <typename U>
  bool operator==(const RowStoreAllocator<U> &) const noexcept { return true; }
  template <typename U>
  bool operator!=(const RowStoreAllocator<U> &) const noexcept { return false; }
};

template <typename T>
using RowStoreVector = std::vector<T, RowStoreAllocator<T>>;

}  // namespace low_weight_native
