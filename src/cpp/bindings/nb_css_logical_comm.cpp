// Thin nanobind adapter for the separately compiled CSS-logical commutator core.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "css_logical_nanobind_helpers.hpp"
#include "nb_owned_array.hpp"
#include "../core/css_logical/css_logical_environment.hpp"
#include "../core/css_logical/css_logical_native_types.hpp"
#include "../core/css_logical/css_logical_supports.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace css_logical_nanobind;
using namespace css_logical_native;
using css_logical_supports::SupportFamily;
using IntVectorArray64 = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<1>, nb::c_contig>;

// Hands `values` (rows x cols) to NumPy without a copy; the capsule owns the buffer.
template <typename T>
static nb::ndarray<nb::numpy, T, nb::ndim<2>> owned_rows(std::vector<T> &&values,
                                                         std::size_t rows,
                                                         std::size_t cols) {
  return nb_owned_array::make_owned_matrix(std::move(values), rows, cols);
}

static nb::ndarray<nb::numpy, std::int8_t, nb::ndim<2>> support_embed_impl(const BinMatrixArray &rows,
                                                                         long long t, double timeout_sec) {
  const css_logical_supports::SupportDeadline deadline(timeout_sec);
  const long long n_cols = static_cast<long long>(rows.shape(1));
  std::size_t n_rows = 0U;
  std::size_t n_supports = 0U;
  std::vector<std::int8_t> out;
  {
    nb::gil_scoped_release release;
    const BinaryMatrix native_rows = to_bin_matrix(rows);
    const SupportFamily family(n_cols, t, deadline);
    n_rows = native_rows.size();
    n_supports = static_cast<std::size_t>(family.count());
    out = css_logical_supports::embed_rows(family, native_rows, deadline);
  }
  return owned_rows(std::move(out), n_rows, n_supports);
}

static nb::ndarray<nb::numpy, std::int64_t, nb::ndim<2>> support_cp_rp_impl(const IntMatrixArray64 &q,
                                                                          long long n,
                                                                          long long t,
                                                                          bool from_cp, double timeout_sec) {
  const css_logical_supports::SupportDeadline deadline(timeout_sec);
  const std::size_t rows = q.shape(0);
  const std::size_t cols = q.shape(1);
  const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_q(
      q.data(), checked_math::checked_mul_size(rows, cols, "coefficient matrix size overflow"));
  const std::int64_t *q_data = aligned_q.data();
  std::size_t n_supports = 0U;
  std::vector<std::int64_t> out;
  {
    nb::gil_scoped_release release;
    const SupportFamily family(n, t, deadline);
    if (cols != family.count()) {
      throw std::invalid_argument("coefficient rows must have one entry per support");
    }
    n_supports = static_cast<std::size_t>(family.count());
    out = css_logical_supports::convert_cp_rp(family, q_data, rows, from_cp, deadline);
  }
  return owned_rows(std::move(out), rows, n_supports);
}

static nb::ndarray<nb::numpy, std::int8_t, nb::ndim<2>> support_rows_impl(const IntVectorArray64 &ids,
                                                                        long long n,
                                                                        long long t, double timeout_sec) {
  const css_logical_supports::SupportDeadline deadline(timeout_sec);
  const std::size_t count = ids.shape(0);
  const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_ids(ids.data(), count);
  const std::int64_t *id_data = aligned_ids.data();
  std::size_t width = 0U;
  std::vector<std::int8_t> out;
  {
    nb::gil_scoped_release release;
    const SupportFamily family(n, t, deadline);
    width = static_cast<std::size_t>(family.n());
    for (std::size_t i = 0; i < count; ++i) {
      if ((i & 1023U) == 0U) {
        deadline.check();
      }
      if (id_data[i] < 0 || static_cast<std::uint64_t>(id_data[i]) >= family.count()) {
        throw std::invalid_argument("support id out of range");
      }
    }
    deadline.check();
    const std::size_t total =
        checked_math::checked_mul_size(count, width, "support rows matrix size overflow");
    out.assign(total, 0);
    std::uint32_t c[css_logical_supports::kMaxLevel];
    for (std::size_t i = 0; i < count; ++i) {
      if ((i & 1023U) == 0U) {
        deadline.check();
      }
      const int k = family.unrank(static_cast<std::uint64_t>(id_data[i]), c);
      for (int j = 0; j < k; ++j) {
        out[i * width + c[j]] = 1;
      }
    }
    deadline.check();
  }
  return owned_rows(std::move(out), count, width);
}

static nb::list module_extension_indices_impl(const IntMatrixArray64 &rows,
                                              const IntMatrixArray64 &seed,
                                              long long modulus) {
  const CommIntMatrix native_rows = to_int_matrix<CommIntMatrix>(rows);
  const CommIntMatrix native_seed = to_int_matrix<CommIntMatrix>(seed);
  std::vector<std::size_t> indices;
  {
    nb::gil_scoped_release release;
    indices = module_extension_indices(native_rows, native_seed, modulus);
  }
  nb::list out;
  for (std::size_t index : indices) {
    out.append(nb::int_(static_cast<long long>(index)));
  }
  return out;
}

static nb::list howell_form_impl(const IntMatrixArray64 &rows,
                                 long long modulus,
                                 std::size_t pivot_cols,
                                 std::size_t r0) {
  const CommIntMatrix native_rows = to_int_matrix<CommIntMatrix>(rows);
  CommIntMatrix reduced;
  {
    nb::gil_scoped_release release;
    reduced = howell_form(native_rows, modulus, pivot_cols, r0);
  }
  return matrix_to_list(reduced);
}

static nb::dict result_to_dict(const CommResult &result, bool profile) {
  nb::dict out;
  out["status"] = "ok";
  out["backend_impl"] = "css_logical_comm";
  out["binding_transport"] = "nanobind";
  out["level"] = result.level;
  out["n"] = result.n;
  out["k_l"] = matrix_to_list(result.k_l);
  out["q_list"] = matrix_to_list(result.q_list);
  out["k_m"] = matrix_to_list(result.k_m);
  out["v_list"] = matrix_to_list(result.v_list);
  out["km_strategy"] = result.profile.km_strategy;
  out["logical_action_representation"] = result.profile.logical_action_representation;
  out["materialized_logical_orbit"] = result.profile.materialized_logical_orbit;
  if (profile) {
    out["km_sec"] = result.profile.km_sec;
    out["comm_z_sec"] = result.profile.comm_z_sec;
    out["diag_action_sec"] = result.profile.diag_action_sec;
    out["reduce_sec"] = result.profile.reduce_sec;
    out["total_sec"] = result.profile.total_sec;
    out["orbit_rows"] = static_cast<long long>(result.profile.orbit_rows);
    out["comm_spaces"] = static_cast<long long>(result.profile.comm_spaces);
    out["logical_orbit"] = static_cast<long long>(result.profile.logical_orbit);
    out["km_constraint_rows"] = static_cast<long long>(result.profile.km_constraint_rows);
    out["omp_threads"] = result.profile.omp_threads;
  }
  return out;
}

static nb::dict run_comm_impl(const BinMatrixArray &sx,
                              const BinMatrixArray &lx,
                              const BinMatrixArray &sz,
                              int level,
                              bool profile,
                              int threads,
                              const std::string &action_storage) {
  const BinaryMatrix sx_native = to_bin_matrix(sx);
  const BinaryMatrix lx_native = to_bin_matrix(lx);
  const BinaryMatrix sz_native = to_bin_matrix(sz);
  const std::size_t width =
      std::max({static_cast<std::size_t>(sx.shape(1)), static_cast<std::size_t>(lx.shape(1)),
                static_cast<std::size_t>(sz.shape(1))});
  const CssLogicalRunControls controls =
      css_logical_run_controls(action_storage, threads);
  CommResult result;
  {
    nb::gil_scoped_release release;
    result = run_comm(
        sx_native, lx_native, sz_native, width, level, profile, controls);
  }
  return result_to_dict(result, profile);
}

NB_MODULE(_css_logical_comm_native, m) {
  m.doc() = "In-process bindings for the separately compiled CSS-logical commutator core.";
  nb::exception<css_logical_supports::SupportTimeout> support_timeout(m, "_SupportTimeout", PyExc_TimeoutError);
  m.def("run_comm", &run_comm_impl, "sx"_a.noconvert(),
        "lx"_a.noconvert(), "sz"_a.noconvert(), "t"_a,
        "profile"_a = false, "threads"_a = 0,
        "action_storage"_a = "auto");
  m.def("_howell_form", &howell_form_impl, "rows"_a.noconvert(), "modulus"_a,
        "pivot_cols"_a, "r0"_a);
  m.def("_module_extension_indices", &module_extension_indices_impl,
        "rows"_a.noconvert(), "seed"_a.noconvert(), "modulus"_a);
  m.def("_support_embed", &support_embed_impl, "rows"_a.noconvert(), "t"_a, "timeout_sec"_a = 0.0);
  m.def("_support_cp_rp", &support_cp_rp_impl, "q"_a.noconvert(), "n"_a, "t"_a,
        "from_cp"_a, "timeout_sec"_a = 0.0);
  m.def("_support_rows", &support_rows_impl, "ids"_a.noconvert(), "n"_a, "t"_a, "timeout_sec"_a = 0.0);
}
