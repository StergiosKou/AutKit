// nb_aligned_array.hpp
// Guard multi-byte NumPy ndarray pointers against unaligned byte-offset views.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <nanobind/nanobind.h>

namespace nb_aligned_array {

// Read-only view: zero-copy when aligned, owned aligned copy when unaligned.
template <typename T>
class AlignedConstPtr {
 public:
  AlignedConstPtr(const T *ptr, std::size_t count) : ptr_(ptr) {
    if (count != 0U && reinterpret_cast<std::uintptr_t>(ptr) % alignof(T) != 0U) {
      owned_.resize(count);
      std::memcpy(owned_.data(), ptr, count * sizeof(T));
      ptr_ = owned_.data();
    }
  }

  const T *data() const noexcept { return ptr_; }

 private:
  const T *ptr_;
  std::vector<std::remove_const_t<T>> owned_;
};

// Mutable output array: require natural alignment for multi-byte element writes.
template <typename T>
inline T *require_aligned_mutable(T *ptr, const char *name) {
  if (reinterpret_cast<std::uintptr_t>(ptr) % alignof(T) != 0U) {
    throw nanobind::type_error((std::string(name) + " must be an aligned array").c_str());
  }
  return ptr;
}

}  // namespace nb_aligned_array
