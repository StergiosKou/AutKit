// Exception-safe zero-copy handoff of C++ contiguous containers to NumPy via nanobind capsules.
#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb_owned_array {

template <class Array, class Container>
Array make_owned_ndarray_as(Container &&values, std::initializer_list<std::size_t> shape) {
  using Storage = std::decay_t<Container>;
  auto owned = std::make_unique<Storage>(std::forward<Container>(values));
  auto *ptr = owned->data();
  nanobind::capsule owner(owned.get(), [](void *p) noexcept { delete static_cast<Storage *>(p); });
  owned.release();
  return Array(ptr, shape, owner);
}

template <class T>
nanobind::ndarray<nanobind::numpy, T> make_owned_ndarray(
    std::vector<T> &&values,
    std::initializer_list<std::size_t> shape) {
  return make_owned_ndarray_as<nanobind::ndarray<nanobind::numpy, T>>(std::move(values), shape);
}

template <class T>
nanobind::ndarray<nanobind::numpy, T, nanobind::ndim<2>> make_owned_matrix(
    std::vector<T> &&values,
    std::size_t rows,
    std::size_t cols) {
  return make_owned_ndarray_as<nanobind::ndarray<nanobind::numpy, T, nanobind::ndim<2>>>(
      std::move(values), {rows, cols});
}

}  // namespace nb_owned_array
