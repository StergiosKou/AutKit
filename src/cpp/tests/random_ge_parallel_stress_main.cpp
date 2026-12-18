// Sanitizer stress driver for the production random-GE low-weight path.
//
// Unlike worker_pool_stress_main.cpp, this executable does not test a pool in
// isolation.  It links the sanitizer-built automorphisms core and repeatedly calls
// automorphism_core::run_dense, so every case traverses the real
// randomized_low_weight_rows implementation in random_ge_low_weight.inc.hpp.
//
// The compact scenario set is pairwise-covering rather than a parity suite.
// Across the set it exercises the packed RREF with bitslicing on/off,
// tb=1/2/certified-3, retained class counts 0/1/3, adaptive batching on/off,
// generated and fixed permutations, timeout/row/memory guards, the opt-in CC
// walk, repeated random-GE construction/destruction, and 1/2/4/8 requested
// workers.  The dedicated parity and performance gates remain separate.

#include "../core/desauto/automorphism_core.hpp"
#include "../core/algebra/deadline_clock.hpp"
#include "../core/io/text.hpp"
#include "../core/low_weight/cc_walk.hpp"
#include "../core/low_weight/threading.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kRank = 12U;
constexpr std::size_t kBlockCols = 48U;
// Keep the finite-budget scenarios above the production planner's largest
// fixed live set for these fixtures (about 10 MiB).  A 1 MiB cap refuses
// before worker construction, which would turn this
// concurrency sanitizer into a memory-refusal test instead.
constexpr int kStressMemoryBudgetMb = 16;

std::uint64_t mix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

struct Fixture {
  int tb = 1;
  std::size_t cols = 0U;
  std::vector<std::uint8_t> data;
};

std::uint8_t deterministic_bit(std::size_t row, std::size_t col, std::uint64_t salt) {
  const std::uint64_t key =
      (static_cast<std::uint64_t>(row + 1U) * 0xD6E8FEB86659FD93ULL) ^
      (static_cast<std::uint64_t>(col + 1U) * 0xA5A3564E27F8862FULL) ^ salt;
  return static_cast<std::uint8_t>((mix64(key) >> 63U) & 1ULL);
}

Fixture make_fixture(int tb) {
  if (tb < 1 || tb > 3) {
    throw std::invalid_argument("fixture tb must be 1, 2, or 3");
  }

  Fixture fixture;
  fixture.tb = tb;
  fixture.cols = (tb == 1) ? 2U * kBlockCols
                           : static_cast<std::size_t>(tb) * kBlockCols;
  fixture.data.assign(kRank * fixture.cols, 0U);

  for (std::size_t row = 0U; row < kRank; ++row) {
    auto set = [&](std::size_t col, std::uint8_t value) {
      fixture.data[row * fixture.cols + col] = value;
    };

    if (tb == 1) {
      // Rank-certified systematic [I | R].
      set(row, 1U);
      for (std::size_t col = kRank; col < fixture.cols; ++col) {
        set(col, deterministic_bit(row, col, 0x1001ULL));
      }
      continue;
    }

    // Symplectic X/Z blocks, with an identity in X certifying rank.
    for (std::size_t col = 0U; col < kBlockCols; ++col) {
      const std::uint8_t x =
          (col == row) ? 1U : deterministic_bit(row, col, 0x2002ULL);
      const std::uint8_t z = deterministic_bit(row, col, 0x3003ULL);
      set(col, x);
      set(kBlockCols + col, z);
      if (tb == 3) {
        // Certified tripled layout [X | Z | X xor Z].
        set(2U * kBlockCols + col, static_cast<std::uint8_t>(x ^ z));
      }
    }
  }
  return fixture;
}

class TempSchedules {
 public:
  explicit TempSchedules(const std::array<Fixture, 3> &fixtures) {
    const auto stamp = static_cast<unsigned long long>(
        autkit_clock::Clock::now().time_since_epoch().count());
    for (std::size_t idx = 0U; idx < fixtures.size(); ++idx) {
      const Fixture &fixture = fixtures[idx];
      std::filesystem::path path =
          std::filesystem::temp_directory_path() /
          ("autkit_random_ge_stress_" + std::to_string(stamp) + "_tb" +
           std::to_string(fixture.tb) + ".txt");
      std::ofstream out(path);
      if (!out) {
        throw std::runtime_error("cannot create stress permutation schedule: " +
                                 path.string());
      }
      std::vector<int> permutation(fixture.cols, 0);
      for (std::size_t col = 0U; col < fixture.cols; ++col) {
        permutation[col] = static_cast<int>(col);
      }
      std::mt19937_64 rng(0xC0DEC0DEULL +
                          static_cast<std::uint64_t>(fixture.tb));
      for (int trial = 0; trial < 64; ++trial) {
        std::shuffle(permutation.begin(), permutation.end(), rng);
        for (std::size_t col = 0U; col < permutation.size(); ++col) {
          if (col != 0U) {
            out << ' ';
          }
          out << permutation[col];
        }
        out << '\n';
      }
      if (!out) {
        throw std::runtime_error("cannot write stress permutation schedule: " +
                                 path.string());
      }
      paths_[idx] = std::move(path);
    }
  }

  TempSchedules(const TempSchedules &) = delete;
  TempSchedules &operator=(const TempSchedules &) = delete;

  ~TempSchedules() {
    for (const auto &path : paths_) {
      if (path.empty()) {
        continue;
      }
      std::error_code ignored;
      std::filesystem::remove(path, ignored);
    }
  }

  const std::filesystem::path &for_tb(int tb) const {
    if (tb < 1 || tb > 3) {
      throw std::invalid_argument("schedule tb must be 1, 2, or 3");
    }
    return paths_[static_cast<std::size_t>(tb - 1)];
  }

 private:
  std::array<std::filesystem::path, 3> paths_;
};

enum class Guard {
  kNone,
  kMemoryBudget,
  kRowLimit,
  kTimeout,
};

struct Scenario {
  const char *name;
  int tb;
  bool bitslice;
  int class_count;
  bool adaptive;
  bool fixed_schedule;
  Guard guard;
  bool cc_mode;
  bool merge_reserve;
  bool rank_frontier;
};

constexpr std::array<Scenario, 13> kScenarios{{
    {"tb1-bitslice-class0", 1, true, 0, true, false,
     Guard::kNone, false, false, true},
    {"tb1-scalar-class1-schedule", 1, false, 1, false, true,
     Guard::kNone, false, true},
    {"tb1-bitslice-request-class3-row-guard", 1, true, 3, true,
     false, Guard::kRowLimit, false, false},
    {"tb1-scalar-class0-schedule-budget", 1, false, 0, false, true,
     Guard::kMemoryBudget, false, true},
    {"tb2-bitslice-class1-timeout", 2, true, 1, false, false,
     Guard::kTimeout, false, false},
    {"tb2-scalar-class3-schedule", 2, false, 3, true, true,
     Guard::kNone, false, true},
    {"tb2-bitslice-request-class0", 2, true, 0, false, false,
     Guard::kNone, false, false},
    {"tb2-scalar-class1-schedule-row-guard", 2, false, 1, true,
     true, Guard::kRowLimit, false, true},
    {"tb3-bitslice-class3", 3, true, 3, true, false,
     Guard::kNone, false, false},
    {"tb3-scalar-class0-schedule-budget", 3, false, 0, false,
     true, Guard::kMemoryBudget, false, true},
    {"tb3-bitslice-request-class1-timeout", 3, true, 1, true,
     false, Guard::kTimeout, false, false},
    {"tb3-scalar-class3-schedule", 3, false, 3, false, true,
     Guard::kNone, false, true},
    {"tb3-scalar-cc-walk", 3, false, 1, false, false,
     Guard::kNone, true, false},
}};

int parse_positive(const char *raw, const char *name) {
  const std::string text(raw == nullptr ? "" : raw);
  try {
    return native_common::parse_ascii_int(
        text, 1, std::numeric_limits<int>::max(), name);
  } catch (...) {
    throw std::invalid_argument(std::string(name) + " must be a positive integer");
  }
}

struct Arguments {
  int repetitions = 2;
  int ordinary_trials = 64;
};

Arguments parse_arguments(int argc, char **argv) {
  Arguments args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    auto value = [&](const char *name) -> const char * {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string(name) + " requires a value");
      }
      return argv[++i];
    };
    if (arg == "--repetitions") {
      args.repetitions = parse_positive(value("--repetitions"), "--repetitions");
    } else if (arg == "--trials") {
      args.ordinary_trials = parse_positive(value("--trials"), "--trials");
    } else if (arg == "--help") {
      std::fprintf(stdout,
                   "usage: random_ge_parallel_stress [--repetitions N] "
                   "[--trials N]\n");
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + arg);
    }
  }
  return args;
}

bool contains_json_field(const std::string &payload,
                         const std::string &key,
                         const std::string &value) {
  return payload.find("\"" + key + "\":" + value) != std::string::npos;
}

long long integer_json_field(const std::string &payload, const std::string &key) {
  const std::string needle = "\"" + key + "\":";
  const std::size_t begin = payload.find(needle);
  if (begin == std::string::npos) {
    return -1;
  }
  std::size_t pos = begin + needle.size();
  bool negative = false;
  if (pos < payload.size() && payload[pos] == '-') {
    negative = true;
    ++pos;
  }
  long long value = 0;
  bool found = false;
  while (pos < payload.size() && payload[pos] >= '0' && payload[pos] <= '9') {
    found = true;
    const int digit = payload[pos] - '0';
    if (value > (std::numeric_limits<long long>::max() - digit) / 10LL) {
      return -1;
    }
    value = value * 10LL + digit;
    ++pos;
  }
  return found ? (negative ? -value : value) : -1;
}

std::vector<std::string> scenario_options(
    const Scenario &scenario,
    int workers,
    int ordinary_trials,
    const TempSchedules &schedules) {
  int trials =
      scenario.guard == Guard::kTimeout ? std::max(4096, ordinary_trials)
                                        : ordinary_trials;
  std::vector<std::string> options{
      "--backend",
      "none",
      "--lw-mode",
      "random-ge",
      "--max-exhaustive-rows",
      "0",
      "--trials",
      std::to_string(trials),
      "--stab-trials",
      "8",
      "--stab-target",
      scenario.rank_frontier ? "4" : "0",
      "--seed",
      "20260725",
      "--threads",
      std::to_string(workers),
      "--tb",
      std::to_string(scenario.tb),
      "--low-weight-class-count",
      std::to_string(scenario.class_count),
      "--memory-guard-rows",
      "0",
      "--bitslice-min-cols",
      "1",
  };
  options.push_back(scenario.bitslice ? "--bitslice64" : "--no-bitslice64");
  options.push_back(scenario.adaptive ? "--adaptive-weight-trials"
                                      : "--no-adaptive-weight-trials");
  options.push_back(scenario.merge_reserve ? "--heuristic-merge-reserve"
                                           : "--no-heuristic-merge-reserve");
  if (scenario.cc_mode) {
    options.push_back("--cc-walk");
  }
  if (scenario.fixed_schedule) {
    options.push_back("--perm-schedule");
    options.push_back(schedules.for_tb(scenario.tb).string());
  }
  switch (scenario.guard) {
    case Guard::kNone:
      break;
    case Guard::kMemoryBudget:
      options.push_back("--memory-budget-mb");
      options.push_back(std::to_string(kStressMemoryBudgetMb));
      break;
    case Guard::kRowLimit:
      options.push_back("--memory-guard-rows");
      options.push_back("24");
      break;
    case Guard::kTimeout:
      options.push_back("--low-weight-timeout-sec");
      options.push_back("0.003");
      break;
  }
  return options;
}

bool run_one(const Scenario &scenario,
             const Fixture &fixture,
             int workers,
             int ordinary_trials,
             const TempSchedules &schedules,
             long long &batches_out,
             std::string &diagnostic_out) {
  automorphism_core::RunOptions options;
  options.argv =
      scenario_options(scenario, workers, ordinary_trials, schedules);
  options.capture_vectors = false;
  automorphism_core::prepare_run_options_from_environment(options);

  const automorphism_core::RunResponse response = automorphism_core::run_dense(
      {fixture.data.data(), kRank, fixture.cols}, options);
  if (response.return_code != 0 ||
      !contains_json_field(response.payload_json, "status", "\"ok\"")) {
    diagnostic_out = "nonzero/error response: " + response.payload_json;
    return false;
  }
  if (!contains_json_field(response.payload_json, "native_lw_mode", "\"random-ge\"")) {
    diagnostic_out = "response did not use random-ge: " + response.payload_json;
    return false;
  }
  const std::string expected_backend = "\"packed\"";
  if (!contains_json_field(response.payload_json, "heuristic_ge_backend",
                           expected_backend)) {
    diagnostic_out = "unexpected GE backend: " + response.payload_json;
    return false;
  }
  if (!contains_json_field(response.payload_json, "tb",
                           std::to_string(scenario.tb))) {
    diagnostic_out = "unexpected tb telemetry: " + response.payload_json;
    return false;
  }
  const long long requested_threads =
      integer_json_field(response.payload_json, "requested_threads");
  const long long effective_threads =
      integer_json_field(response.payload_json, "effective_threads");
  const long long trials_done =
      integer_json_field(response.payload_json, "low_weight_trials_done");
  batches_out =
      integer_json_field(response.payload_json, "low_weight_batches_done");
  if (trials_done < 0 || batches_out < 0) {
    diagnostic_out = "missing trial/batch telemetry: " +
                     response.payload_json;
    return false;
  }
  // Trials are claimed from dispatch units, so every requested worker runs
  // up to the trial budget; CC runs a fixed number of walks.
  const long long trials_requested = integer_json_field(response.payload_json, "trials");
  long long expected_effective = std::min<long long>(workers, trials_requested);
  if (scenario.cc_mode) {
    expected_effective = std::min<long long>(expected_effective, low_weight::kCcWalkCount);
  }
  // Under heavy sanitizer instrumentation the 3 ms timeout can expire before
  // the first batch is dispatched. In that exact state only the calling
  // thread ran. Do not widen this allowance to a run that did
  // any work, stopped for another reason, or used a dependent schedule:
  // those lanes must continue to prove their exact planned width.
  const bool pre_work_timeout =
      scenario.guard == Guard::kTimeout &&
      !scenario.cc_mode && effective_threads == 1 && trials_done == 0 &&
      batches_out == 0 &&
      contains_json_field(response.payload_json, "low_weight_stop_reason",
                          "\"timeout\"");
  if (requested_threads != workers ||
      (!pre_work_timeout && effective_threads != expected_effective)) {
    diagnostic_out = "inconsistent thread telemetry: " +
                     response.payload_json;
    return false;
  }
  if (scenario.guard != Guard::kTimeout && batches_out == 0) {
    diagnostic_out = "ordinary stress case completed no batches: " +
                     response.payload_json;
    return false;
  }
  if (scenario.rank_frontier) {
    if (!contains_json_field(response.payload_json,
                             "rank_frontier_retention_applied", "true") ||
        integer_json_field(response.payload_json,
                           "rank_frontier_pruned_rows") <= 0) {
      diagnostic_out =
          "rank-frontier stress did not prune worker rows: " +
          response.payload_json;
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const Arguments args = parse_arguments(argc, argv);
    const std::array<Fixture, 3> fixtures{
        make_fixture(1),
        make_fixture(2),
        make_fixture(3),
    };
    const TempSchedules schedules(fixtures);
    constexpr std::array<int, 4> workers{{1, 2, 4, 8}};

    long long total_batches = 0;
    int total_runs = 0;
    int failures = 0;
    for (int repetition = 0; repetition < args.repetitions; ++repetition) {
      for (const Scenario &scenario : kScenarios) {
        const Fixture &fixture =
            fixtures[static_cast<std::size_t>(scenario.tb - 1)];
        for (int requested_workers : workers) {
          ++total_runs;
          long long batches = 0;
          std::string diagnostic;
          try {
            if (!run_one(scenario, fixture, requested_workers,
                         args.ordinary_trials, schedules, batches,
                         diagnostic)) {
              ++failures;
              std::fprintf(
                  stderr,
                  "FAIL: repetition=%d scenario=%s requested_workers=%d: %s\n",
                  repetition, scenario.name, requested_workers,
                  diagnostic.c_str());
            } else {
              total_batches += batches;
            }
          } catch (const std::exception &ex) {
            ++failures;
            std::fprintf(
                stderr,
                "FAIL: repetition=%d scenario=%s requested_workers=%d: %s\n",
                repetition, scenario.name, requested_workers, ex.what());
          }
        }
      }
    }

    if (failures != 0) {
      std::fprintf(stderr,
                   "random-GE parallel stress FAILED: runs=%d failures=%d "
                   "completed_batches=%lld\n",
                   total_runs, failures, total_batches);
      return 1;
    }
    std::fprintf(stdout,
                 "all random-GE parallel stress cases PASSED: runs=%d "
                 "failures=0 completed_batches=%lld\n",
                 total_runs, total_batches);
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "random-GE parallel stress setup FAILED: %s\n",
                 ex.what());
    return 2;
  }
}
