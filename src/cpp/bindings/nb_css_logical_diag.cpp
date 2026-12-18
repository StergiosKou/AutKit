// Thin nanobind adapter for the separately compiled CSS-logical diagonal core.
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "css_logical_nanobind_helpers.hpp"
#include "nb_owned_array.hpp"
#include "../core/css_logical/parity_terms.hpp"
#include "../core/css_logical/css_logical_environment.hpp"
#include "../core/css_logical/css_logical_native_types.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace css_logical_nanobind;
using namespace css_logical_native;

static nb::dict run_diag_impl(const IntMatrixArray64 &lz,
                              const BinMatrixArray &lx,
                              int n,
                              bool emit_phase_vectors,
                              bool profile,
                              const std::string &action_storage,
                              int threads) {
  const DiagIntMatrix lz_native = to_int_matrix<DiagIntMatrix>(lz);
  const BinaryMatrix lx_native = to_bin_matrix(lx);
  const CssLogicalRunControls controls =
      css_logical_run_controls(action_storage, threads);
  DiagResult result;
  {
    nb::gil_scoped_release release;
    result = run_diag(
        lz_native, lx_native, n, emit_phase_vectors, profile, controls);
  }
  nb::dict out;
  out["status"] = "ok";
  out["backend_impl"] = "css_logical_diag";
  out["binding_transport"] = "nanobind";
  out["n"] = result.n;
  out["level"] = result.level;
  out["logical_action_representation"] = result.logical_action_representation;
  out["materialized_logical_orbit"] = result.materialized_logical_orbit;
  out["v_list"] = matrix_to_list(result.v_list);
  if (emit_phase_vectors) {
    out["phase_vectors"] = matrix_to_list(result.phase_vectors);
  }
  out["cp_vectors"] = matrix_to_list(result.cp_vectors);
  out["orbit_count"] = static_cast<long long>(result.logical_orbit);
  if (profile) {
    out["orbit_sec"] = result.orbit_sec;
    out["phase_sec"] = result.phase_sec;
    out["cp_sec"] = result.cp_sec;
    out["total_sec"] = result.total_sec;
    out["omp_threads"] = result.omp_threads;
  }
  return out;
}

using Int64Array = nb::ndarray<nb::numpy, std::int64_t, nb::ndim<1>>;

// Hand `values` to NumPy without a copy; the capsule owns the buffer.
static Int64Array owned_int64_array(std::vector<std::int64_t> &&values) {
  const std::size_t size = values.size();
  return nb_owned_array::make_owned_ndarray_as<Int64Array>(std::move(values), {size});
}

static nb::tuple parity_terms_impl(const IntMatrixArray64 &z, const BinMatrixArray &lx, std::int64_t modulus) {
  if (z.shape(1) != lx.shape(1)) {
    throw std::invalid_argument("z and LX must have the same physical width");
  }
  if (modulus < 1 || modulus > (std::int64_t{1} << 62) || (modulus & (modulus - 1)) != 0) {
    throw std::invalid_argument("the modulus must be a power of two in [1, 2**62]");
  }
  nb_binary_matrix::validate_binary_matrix(lx, "LX entries must be 0 or 1");
  const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_z(z.data(), z.shape(0) * z.shape(1));
  ParityTerms terms;
  {
    nb::gil_scoped_release release;
    terms = parity_terms(aligned_z.data(), z.shape(0), lx.data(), lx.shape(0), lx.shape(1), modulus);
  }
  return nb::make_tuple(owned_int64_array(std::move(terms.support_offsets)),
                        nb::bytes(terms.support_text.data(), terms.support_text.size()),
                        owned_int64_array(std::move(terms.row_offsets)),
                        owned_int64_array(std::move(terms.term_group)),
                        owned_int64_array(std::move(terms.term_coefficient)));
}

NB_MODULE(_css_logical_diag_native, m) {
  m.doc() = "In-process bindings for the separately compiled CSS-logical diagonal core.";
  m.def("run_diag", &run_diag_impl, "lz"_a.noconvert(),
        "lx"_a.noconvert(), "N"_a,
        "emit_phase_vectors"_a = true, "profile"_a = false,
        "action_storage"_a = "auto", "threads"_a = 0);
  m.def("_parity_terms", &parity_terms_impl, "z"_a.noconvert(), "lx"_a.noconvert(), "modulus"_a);
}
