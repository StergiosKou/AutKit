// Thin nanobind adapter for the separately compiled Brouwer-Zimmermann core.
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "../core/low_weight/bz_low_weight.hpp"
#include "../core/low_weight/weight_count.hpp"
#include "nb_aligned_array.hpp"
#include "nb_lw_common.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace low_weight_native;
using PackedWordsArray = nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<2>, nb::c_contig>;

static nb::tuple run_bz_low_weight_impl(const PackedWordsArray &words, std::size_t cols, int threads,
                                        int memory_budget_mb, double timeout_sec, int class_count,
                                        std::uint64_t max_combinations, bool stop_when_infeasible,
                                        std::vector<std::vector<int>> image_generators, int min_target_weight,
                                        double infeasible_factor) {
  BzOptions options;
  options.infeasible_factor = infeasible_factor;
  options.min_target_weight = min_target_weight;
  options.image_generators = std::move(image_generators);
  options.threads = threads;
  options.memory_budget_mb = memory_budget_mb;
  options.timeout_sec = timeout_sec;
  options.class_count = class_count;
  options.max_combinations = max_combinations;
  options.stop_when_infeasible = stop_when_infeasible;
  prepare_bz_options_from_environment(options);
  const std::size_t row_count = static_cast<std::size_t>(words.shape(0));
  const std::size_t word_count = static_cast<std::size_t>(words.shape(1));
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_words(words.data(), row_count * word_count);
  const PackedMatrixView view{aligned_words.data(), row_count, cols, word_count};
  LowWeightResponse response;
  {
    nb::gil_scoped_release release;
    response = run_bz(view, options);
  }
  nb::dict out = low_weight_nb::payload(response, "nanobind-packed");
  const std::size_t row_words = response.words;
  return nb::make_tuple(std::move(out), low_weight_nb::rows_to_packed_array(row_words, std::move(response.rows)));
}

static nb::tuple count_codeword_weights_impl(const PackedWordsArray &words, std::size_t cols, int threads,
                                            int memory_budget_mb, double timeout_sec, bool stop_when_infeasible,
                                            bool pauli, int collect_weight, std::uint64_t max_collect_rows) {
  WeightCountOptions options;
  options.threads = threads;
  options.memory_budget_mb = memory_budget_mb;
  options.timeout_sec = timeout_sec;
  options.stop_when_infeasible = stop_when_infeasible;
  options.pauli = pauli;
  options.collect_weight = collect_weight;
  options.max_collect_rows = max_collect_rows;
  prepare_weight_count_options_from_environment(options);
  const std::size_t row_count = static_cast<std::size_t>(words.shape(0));
  const std::size_t word_count = static_cast<std::size_t>(words.shape(1));
  const nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned_words(words.data(), row_count * word_count);
  const PackedMatrixView view{aligned_words.data(), row_count, cols, word_count};
  LowWeightResponse response;
  {
    nb::gil_scoped_release release;
    response = count_weights(view, options);
  }
  nb::dict out = low_weight_nb::payload(response, "nanobind-packed");
  const std::size_t row_words = response.words;
  return nb::make_tuple(std::move(out), low_weight_nb::rows_to_packed_array(row_words, std::move(response.rows)));
}

NB_MODULE(_bz_lw_native, m) {
  m.doc() = "Thin bindings for the separately compiled Brouwer-Zimmermann core.";
  m.def("run_bz_low_weight", &run_bz_low_weight_impl, "words"_a.noconvert(), "cols"_a, nb::kw_only(),
        "threads"_a = 0, "memory_budget_mb"_a = 0, "timeout_sec"_a = 0.0, "class_count"_a = 0,
        "max_combinations"_a = 0U, "stop_when_infeasible"_a = false,
        "image_generators"_a = std::vector<std::vector<int>>{}, "min_target_weight"_a = 0,
        "infeasible_factor"_a = 2.0);
  m.def("count_codeword_weights", &count_codeword_weights_impl, "words"_a.noconvert(), "cols"_a, nb::kw_only(),
        "threads"_a = 0, "memory_budget_mb"_a = 0, "timeout_sec"_a = 0.0, "stop_when_infeasible"_a = false,
        "pauli"_a = false, "collect_weight"_a = -1, "max_collect_rows"_a = 0U);
}
