// nb_lw_common.hpp
// Shared nanobind helpers for low-weight generator return payloads.

#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "../core/low_weight/low_weight_native_types.hpp"
#include "nb_owned_array.hpp"

namespace low_weight_nb {
namespace nb = nanobind;

inline nb::dict payload(const low_weight_native::LowWeightResponse &response,
                        const char *transport) {
  nb::dict out = nb::cast<nb::dict>(
      nb::module_::import_("json").attr("loads")(response.payload_json));
  out["binding_transport"] = transport;
  out["low_weight_result_transport"] = std::string("autkit-cpp-") + transport;
  return out;
}

using PackedRowsArray = nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<2>>;

// Hand the packed rows to NumPy as a read-only (rows, words) uint64 array
// without a copy; the capsule owns the slab.
inline PackedRowsArray rows_to_packed_array(std::size_t words,
                                            low_weight_native::PackedRows &&rows) {
  if (!rows.empty() && rows.words != words) {
    throw std::invalid_argument("packed rows do not have the declared word count");
  }
  const std::size_t count = words == 0U ? 0U : rows.slab.size() / words;
  return nb_owned_array::make_owned_ndarray_as<PackedRowsArray>(
      std::move(rows.slab), {count, words});
}

}  // namespace low_weight_nb
