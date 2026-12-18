// Thin nanobind adapter for the separately compiled Stern core.
#include <cstdint>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "../core/low_weight/low_weight_native_types.hpp"
#include "../core/low_weight/stern_defaults.hpp"
#include "../core/low_weight/threading.hpp"
#include "nb_aligned_array.hpp"
#include "nb_lw_common.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace low_weight_native;
using BinMatrixArray = nb::ndarray<nb::numpy, const std::int8_t, nb::ndim<2>, nb::c_contig>;
using PackedWordsArray = nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<2>, nb::c_contig>;

static SternOptions make_options(
    std::uint64_t seed, int seed_count, int iter_count,
    int threads, int max_vectors, int memory_budget_mb,
    bool unsafe_unbounded_memory, std::size_t memory_guard_rows, int p1, int p2,
    int window, int windows_per_eval, bool adaptive_window, int window_target_matches,
    double pq_feasibility_bound, bool unsafe_unbounded_work,
    bool prune_by_best, int weight_floor, int weight_ceiling,
    int stab_trials, int stab_target, int unique_target, int unique_target_weight, double saturation_target,
    int saturation_min_hits, bool windowed_hits, int cc_confirmation_batches,
    int cc_restart_interval, bool stable_cw, int low_weight_class_count,
    int tb, bool rank_aware_exit, int input_rank, double timeout,
    bool include_basis_rows, bool cc_walk, bool progress, int rigorous_sampler, int rigorous_subset,
    int rigorous_window, int rigorous_deficiency_cap, double bound_target, bool bound_stop,
    double bound_data_slack) {
  SternOptions out;
  out.seed = seed; out.seed_count = seed_count; out.iter_count = iter_count;
  out.threads = threads; out.max_vectors = max_vectors;
  out.memory_budget_mb = memory_budget_mb;
  out.unsafe_unbounded_memory = unsafe_unbounded_memory;
  out.memory_guard_rows = memory_guard_rows;
  out.p1 = p1; out.p2 = p2; out.window = window; out.windows_per_eval = windows_per_eval;
  out.adaptive_window = adaptive_window; out.window_target_matches = window_target_matches;
  out.pq_feasibility_bound = pq_feasibility_bound;
  out.unsafe_unbounded_work = unsafe_unbounded_work;
  out.prune_by_best = prune_by_best;
  out.weight_floor = weight_floor; out.weight_ceiling = weight_ceiling;
  out.stab_trials = stab_trials; out.stab_target = stab_target;
  out.unique_target = unique_target; out.unique_target_weight = unique_target_weight;
  out.saturation_target = saturation_target;
  out.saturation_min_hits = saturation_min_hits;
  out.windowed_hits = windowed_hits;
  out.cc_confirmation_batches = cc_confirmation_batches;
  out.cc_restart_interval = cc_restart_interval;
  out.stable_cw = stable_cw;
  out.low_weight_class_count = low_weight_class_count; out.tb = tb;
  out.rank_aware_exit = rank_aware_exit; out.input_rank = input_rank;
  out.low_weight_timeout_sec = timeout; out.include_basis_rows = include_basis_rows;
  out.cc_walk = cc_walk; out.progress = progress;
  out.rigorous_sampler = rigorous_sampler; out.rigorous_subset = rigorous_subset;
  out.rigorous_window = rigorous_window; out.rigorous_deficiency_cap = rigorous_deficiency_cap;
  out.bound_target = bound_target; out.bound_stop = bound_stop; out.bound_data_slack = bound_data_slack;
  // Snapshot all environment-controlled search decisions while Python still
  // owns the GIL. run_stern()/plan_stern_memory() reject unprepared options.
  prepare_stern_options_from_environment(out);
  return out;
}

template <typename View>
static LowWeightResponse run_core_adapter(const View &view,
                                          const SternOptions &options,
                                          const std::string &store = {}) {
  LowWeightResponse response;
  {
    // Let nanobind translate exceptions natively so std::bad_alloc surfaces as
    // MemoryError rather than being flattened to a generic RuntimeError.
    nb::gil_scoped_release release;
    response = run_stern(view, options, store);
  }
  return response;
}

static DenseMatrixView dense_view(const BinMatrixArray &matrix) {
  return {matrix.data(), static_cast<std::size_t>(matrix.shape(0)),
          static_cast<std::size_t>(matrix.shape(1))};
}

static PackedMatrixView packed_view(const PackedWordsArray &words,
                                    std::size_t cols,
                                    nb_aligned_array::AlignedConstPtr<std::uint64_t> &holder) {
  const std::size_t rows = static_cast<std::size_t>(words.shape(0));
  const std::size_t word_cols = static_cast<std::size_t>(words.shape(1));
  holder = nb_aligned_array::AlignedConstPtr<std::uint64_t>(words.data(), rows * word_cols);
  return {holder.data(), rows, cols, word_cols};
}

#define STERN_PARAMS \
  std::uint64_t seed, int seed_count, int iter_count, \
  int threads, int max_vectors, int memory_budget_mb, bool unsafe_unbounded_memory, \
  std::size_t memory_guard_rows, int p1, int p2, int window, \
  int windows_per_eval, bool adaptive_window, int window_target_matches, \
  double pq_feasibility_bound, bool unsafe_unbounded_work, \
  bool prune_by_best, int weight_floor, int weight_ceiling, \
  int stab_trials, int stab_target, int unique_target, int unique_target_weight, double saturation_target, \
  int saturation_min_hits, bool windowed_hits, int cc_confirmation_batches, \
  int cc_restart_interval, bool stable_cw, int low_weight_class_count, int tb, \
  bool rank_aware_exit, int input_rank, double timeout, \
  bool include_basis_rows, bool cc_walk, bool progress, int rigorous_sampler, int rigorous_subset, \
  int rigorous_window, int rigorous_deficiency_cap, double bound_target, bool bound_stop, \
  double bound_data_slack

#define STERN_VALUES \
  seed, seed_count, iter_count, threads, max_vectors, memory_budget_mb, \
  unsafe_unbounded_memory, memory_guard_rows, \
  p1, p2, window, windows_per_eval, adaptive_window, window_target_matches, \
  pq_feasibility_bound, unsafe_unbounded_work, \
  prune_by_best, weight_floor, weight_ceiling, stab_trials, stab_target, \
  unique_target, unique_target_weight, saturation_target, saturation_min_hits, windowed_hits, \
  cc_confirmation_batches, cc_restart_interval, stable_cw, \
  low_weight_class_count, tb, rank_aware_exit, input_rank, timeout, \
  include_basis_rows, cc_walk, progress, rigorous_sampler, rigorous_subset, rigorous_window, \
  rigorous_deficiency_cap, bound_target, bound_stop, bound_data_slack

template <typename View>
static nb::tuple packed_result(const View &view, SternOptions options) {
  options.result_transport = 1;
  LowWeightResponse response = run_core_adapter(view, options);
  nb::dict out = low_weight_nb::payload(response, "nanobind-packed");
  out["packed_row_words"] = static_cast<long long>(response.words);
  std::string().swap(response.payload_json);
  return nb::make_tuple(std::move(out),
                        low_weight_nb::rows_to_packed_array(response.words, std::move(response.rows)));
}

template <typename View>
static nb::dict store_result(const View &view, const std::string &output_path, SternOptions options) {
  options.result_transport = 0;
  LowWeightResponse response = run_core_adapter(view, options, output_path);
  // Store transport has already persisted the rows; release the redundant
  // returned native vector before JSON parsing.
  low_weight_native::RowStoreVector<std::uint64_t>().swap(response.rows.slab);
  return low_weight_nb::payload(response, "nanobind-store");
}

static nb::tuple run_stern_ge_low_weight_packed_impl(const BinMatrixArray &matrix,
                                                     STERN_PARAMS) {
  return packed_result(dense_view(matrix), make_options(STERN_VALUES));
}

static nb::tuple run_stern_ge_low_weight_packed_input_impl(const PackedWordsArray &words,
                                                           std::size_t cols,
                                                           STERN_PARAMS) {
  nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned(nullptr, 0U);
  return packed_result(packed_view(words, cols, aligned), make_options(STERN_VALUES));
}

static nb::dict run_stern_ge_low_weight_store_impl(const BinMatrixArray &matrix,
                                                   const std::string &output_path,
                                                   STERN_PARAMS) {
  return store_result(dense_view(matrix), output_path, make_options(STERN_VALUES));
}

static nb::dict run_stern_ge_low_weight_store_packed_input_impl(const PackedWordsArray &words,
                                                                std::size_t cols,
                                                                const std::string &output_path,
                                                                STERN_PARAMS) {
  nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned(nullptr, 0U);
  return store_result(packed_view(words, cols, aligned), output_path, make_options(STERN_VALUES));
}

static nb::dict plan_stern_ge_memory_impl(std::size_t rows,
                                          std::size_t cols,
                                          std::size_t rank,
                                          int result_transport,
                                          STERN_PARAMS) {
  SternOptions options = make_options(STERN_VALUES);
  options.result_transport = result_transport;
  LowWeightResponse response;
  {
    nb::gil_scoped_release release;
    response.payload_json = plan_stern_memory(rows, cols, rank, options);
  }
  return low_weight_nb::payload(response, "nanobind-plan");
}

// Defaults come from the generated option table (stern_defaults.hpp).
#define STERN_DEFAULT_ARGS \
  "seed"_a = G::kSternSeed, "seed_count"_a = G::kSternSeedCount, \
  "iter_count"_a = G::kSternIterCount, "threads"_a = G::kSternThreads, \
  "max_vectors"_a = G::kSternMaxVectors, "memory_budget_mb"_a = G::kSternMemoryBudgetMb, \
  "unsafe_unbounded_memory"_a = G::kSternUnsafeUnboundedMemory, \
  "memory_guard_rows"_a = G::kSternMemoryGuardRows, \
  "p1"_a = G::kSternP1, "p2"_a = G::kSternP2, "window"_a = G::kSternWindow, \
  "windows_per_eval"_a = G::kSternWindowsPerEval, "adaptive_window"_a = G::kSternAdaptiveWindow, \
  "window_target_matches"_a = G::kSternWindowTargetMatches, \
  "pq_feasibility_bound"_a = G::kSternPqFeasibilityBound, \
  "unsafe_unbounded_work"_a = G::kSternUnsafeUnboundedWork, \
  "prune_by_best"_a = G::kSternPruneByBest, "weight_floor"_a = G::kSternWeightFloor, \
  "weight_ceiling"_a = G::kSternWeightCeiling, \
  "stab_trials"_a = G::kSternStabTrials, "stab_target"_a = G::kSternStabTarget, \
  "unique_target"_a = G::kSternUniqueTarget, "unique_target_weight"_a = G::kSternUniqueTargetWeight, \
  "saturation_target"_a = G::kSternSaturationTarget, \
  "saturation_min_hits"_a = G::kSternSaturationMinHits, \
  "windowed_hits"_a = G::kSternWindowedHits, \
  "cc_confirmation_batches"_a = G::kSternCcConfirmationBatches, \
  "cc_restart_interval"_a = G::kSternCcRestartInterval, \
  "stable_cw"_a = G::kSternStableCw, \
  "low_weight_class_count"_a = G::kSternLowWeightClassCount, "tb"_a = G::kSternTb, \
  "rank_aware_exit"_a = G::kSternRankAwareExit, "input_rank"_a = G::kSternInputRank, \
  "low_weight_timeout_sec"_a = G::kSternLowWeightTimeoutSec, \
  "include_basis_rows"_a = G::kSternIncludeBasisRows, \
  "cc_walk"_a = G::kSternCcWalk, "progress"_a = G::kSternProgress, \
  "rigorous_sampler"_a = 0, "rigorous_subset"_a = 0, "rigorous_window"_a = -1, \
  "rigorous_deficiency_cap"_a = 0, "bound_target"_a = 0.0, "bound_stop"_a = false, \
  "bound_data_slack"_a = 0.0

NB_MODULE(_stern_ge_lw_native, m) {
  namespace G = autkit_generated;
  m.doc() = "Thin bindings for the separately compiled Stern core.";
  m.def("run_stern_ge_low_weight_packed", &run_stern_ge_low_weight_packed_impl,
        "matrix"_a.noconvert(), nb::kw_only(), STERN_DEFAULT_ARGS);
  m.def("run_stern_ge_low_weight_packed_input", &run_stern_ge_low_weight_packed_input_impl,
        "words"_a.noconvert(), "cols"_a, nb::kw_only(), STERN_DEFAULT_ARGS);
  m.def("run_stern_ge_low_weight_store", &run_stern_ge_low_weight_store_impl,
        "matrix"_a.noconvert(), "output_path"_a, nb::kw_only(), STERN_DEFAULT_ARGS);
  m.def("run_stern_ge_low_weight_store_packed_input", &run_stern_ge_low_weight_store_packed_input_impl,
        "words"_a.noconvert(), "cols"_a, "output_path"_a, nb::kw_only(), STERN_DEFAULT_ARGS);
  m.def("default_memory_budget_bytes",
        []() { return low_weight::default_memory_budget_bytes(); });
  m.def(
      "rigorous_trial_probe",
      [](const PackedWordsArray &words, std::size_t cols, int tb, int sampler, int subset, int window, int p1, int p2,
         int deficiency_cap, int weight_cap, std::uint64_t seed, std::uint64_t index) {
        nb_aligned_array::AlignedConstPtr<std::uint64_t> aligned(nullptr, 0U);
        const PackedMatrixView view = packed_view(words, cols, aligned);
        RigorousProbe probe;
        {
          nb::gil_scoped_release release;
          probe = rigorous_trial_probe(view, tb, sampler, subset, window, p1, p2, deficiency_cap,
                                       weight_cap, seed, index);
        }
        nb::dict out;
        out["parts"] = probe.parts;
        out["deficiency"] = probe.deficiency;
        out["capped"] = probe.capped;
        out["s1"] = probe.s1;
        out["s2"] = probe.s2;
        out["window"] = probe.window;
        out["p1"] = probe.p1;
        out["p2"] = probe.p2;
        out["detections"] = probe.detections;
        const std::size_t row_words = probe.rows.words;
        out["rows"] = low_weight_nb::rows_to_packed_array(row_words, std::move(probe.rows));
        return out;
      },
      "words"_a.noconvert(), "cols"_a, nb::kw_only(), "tb"_a, "sampler"_a, "subset"_a = 0, "window"_a = -1,
      "p1"_a = 1, "p2"_a = 1, "deficiency_cap"_a = 0, "weight_cap"_a = 0, "seed"_a = 0, "index"_a = 0);
  m.def("rigorous_detection_probability", &rigorous_detection_probability, "n"_a, "s1"_a, "s2"_a, "l"_a, "p1"_a,
        "p2"_a, "w"_a);
  m.def("plan_stern_ge_memory", &plan_stern_ge_memory_impl,
        "rows"_a, "cols"_a, "rank"_a, nb::kw_only(), "result_transport"_a = 1,
        STERN_DEFAULT_ARGS);
}

#undef STERN_DEFAULT_ARGS
#undef STERN_VALUES
#undef STERN_PARAMS
