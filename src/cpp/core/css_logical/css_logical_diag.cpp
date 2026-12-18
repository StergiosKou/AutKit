// css_logical_diag.cpp
// Native CSS diagonal-gate search helpers for the transversal diagonal gate
// family.
// Ported from CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster, who
// licenses this code to autkit under the MIT License.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../io/binary_io.hpp"
#include "../io/cli.hpp"
#include "css_logical_orbit.hpp"
#include "../io/json.hpp"
#include "../parallel/for_each_index.hpp"
#include "css_logical_environment.hpp"
#include "css_logical_native_types.hpp"
#include "css_logical_profile_timer.hpp"

using Row = std::vector<std::uint8_t>;
using Matrix = std::vector<Row>;
using IntRow = std::vector<int>;
using IntMatrix = std::vector<IntRow>;
using PackedRow = std::vector<std::uint64_t>;
using PackedMatrix = std::vector<PackedRow>;
using native_common::json_escape;
using native_common::parse_ascii_int;

struct Config {
  std::string lz_path;
  std::string lx_path;
  int N = 8;
  bool quiet = true;
  bool profile = false;
  bool emit_phase_vectors = true;
  std::string action_storage = "auto";
  int threads = 0;
};

static Matrix read_binary_matrix(const std::string &path) {
  return native_common::read_dense_binary_matrix_file<Matrix, Row>(path);
}

// Element policy for this tool: 32-bit int entries, rejecting any binary
// payload value outside the int range. Text tokens use the shared strict
// full-token decimal parser.
// The reader mechanics are shared in binary_io.hpp.
static IntMatrix read_int_matrix(const std::string &path) {
  const auto decode_word = [&path](std::uint64_t raw) -> int {
    const std::int64_t value = static_cast<std::int64_t>(raw);
    if (value < static_cast<std::int64_t>(std::numeric_limits<int>::min()) ||
        value > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("integer matrix value out of range: " + path);
    }
    return static_cast<int>(value);
  };
  const auto parse_token = [](const std::string &t) -> int {
    return parse_ascii_int(
        t,
        std::numeric_limits<int>::min(),
        std::numeric_limits<int>::max(),
        "integer matrix token");
  };
  return native_common::read_int_matrix_file<IntMatrix, IntRow>(path, decode_word, parse_token);
}

using css_logical::log2_pow2;

using OrbitData = css_logical::OrbitData<PackedMatrix, Matrix>;

static OrbitData build_orbit(const Matrix &logical, int level) {
  return css_logical::build_orbit<OrbitData, Matrix, Row, PackedMatrix, PackedRow>(logical, level);
}

using css_logical::dot_mod_int_row_packed;

static IntMatrix compute_phase_vectors(const IntMatrix &LZ, const OrbitData &orbit, int N) {
  const std::size_t rows = LZ.size();
  const std::size_t cols = orbit.physical_rows.size();
  IntMatrix out(rows, IntRow(cols, 0));
  native_parallel::for_each_index(static_cast<int>(rows), rows * cols > 4096, [&](int i) {
    for (int j = 0; j < static_cast<int>(cols); ++j) {
      out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          dot_mod_int_row_packed(LZ[static_cast<std::size_t>(i)], orbit.physical_rows[static_cast<std::size_t>(j)], N);
    }
  });
  return out;
}

using css_logical::action_to_cp;
using css_logical::action_to_cp_submask;
using css_logical::compute_logical_mask_index;
using css_logical::compute_subset_index_lists;
using css_logical::logical_orbit_fits_u64;

static IntMatrix compute_cp_vectors(const IntMatrix &phase_vectors, const OrbitData &orbit, int N) {
  const bool use_submask = logical_orbit_fits_u64(orbit);
  const auto mask_index = use_submask ? compute_logical_mask_index(orbit) : std::unordered_map<std::uint64_t, std::size_t>();
  const auto subset_ix = use_submask ? std::vector<std::vector<int>>() : compute_subset_index_lists(orbit);
  IntMatrix out(phase_vectors.size());
  native_parallel::for_each_index(static_cast<int>(phase_vectors.size()),
                                  phase_vectors.size() * orbit.logical_packed.size() > 4096, [&](int i) {
    out[static_cast<std::size_t>(i)] = use_submask ? action_to_cp_submask(mask_index, orbit, phase_vectors[static_cast<std::size_t>(i)], N)
                                                   : action_to_cp(subset_ix, phase_vectors[static_cast<std::size_t>(i)], N);
  });
  return out;
}

static IntMatrix compute_cp_vectors_direct(const IntMatrix &rows, const OrbitData &orbit, int modulus) {
  return css_logical::compute_cp_vectors_direct<int>(rows, orbit, modulus);
}


static void usage() {
  std::cerr
      << "Usage: css_logical_diag --lz <file> --lx <file> --n <power-of-two>\n"
      << "Options:\n"
      << "  --lz <file>       binary/text matrix of z-components\n"
      << "  --lx <file>       binary/text matrix of X-logicals\n"
      << "  --n <int>         XP precision (power of two)\n"
      << "  --skip-phase-vectors  do not emit phase_vectors in the JSON payload\n"
      << "  --action-storage <auto|dense|compact>  logical-action storage (default auto)\n"
      << "  --threads <int>   OpenMP threads (0 keeps the runtime default)\n"
      << "  --profile         emit timing fields in JSON output\n"
      << "  --quiet           suppress stderr diagnostics (default)\n"
      << "  --verbose         allow stderr diagnostics\n";
}

static Config parse_args(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--lz") {
      cfg.lz_path = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--lx") {
      cfg.lx_path = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--n") {
      cfg.N = parse_ascii_int(
          native_common::require_cli_value(i, argc, argv, arg),
          1, std::numeric_limits<int>::max(), arg);
    } else if (arg == "--skip-phase-vectors") {
      cfg.emit_phase_vectors = false;
    } else if (arg == "--action-storage") {
      cfg.action_storage = native_common::require_cli_value(i, argc, argv, arg);
    } else if (arg == "--threads") {
      cfg.threads = parse_ascii_int(
          native_common::require_cli_value(i, argc, argv, arg),
          0, std::numeric_limits<int>::max(), arg);
    } else {
      native_common::handle_common_tail_option(arg, cfg.profile, cfg.quiet, usage);
    }
  }
  if (cfg.lz_path.empty() || cfg.lx_path.empty()) {
    throw std::runtime_error("--lz and --lx are required");
  }
  return cfg;
}

namespace css_logical_native {

DiagResult run_diag(const DiagIntMatrix &LZ,
                    const BinaryMatrix &LX,
                    int N,
                    bool emit_phase_vectors,
                    bool collect_profile,
                    const CssLogicalRunControls &controls) {
  if (N <= 0) {
    throw std::runtime_error("N must be > 0");
  }
  if (!LZ.empty() && !LX.empty() && LZ.front().size() != LX.front().size()) {
    throw std::runtime_error("LZ and LX must have the same width");
  }
  const ScopedOmpThreads omp_scope(controls.thread_override);
  const OptionalProfileTimer total_timer(collect_profile);
  DiagResult result;
  result.n = N;
  result.level = log2_pow2(N);
  const std::size_t physical_width = LX.empty() ? (LZ.empty() ? 0U : LZ.front().size()) : LX.front().size();
  result.logical_orbit = css_logical::orbit_count_saturating(LX.size(), result.level);
  result.materialized_logical_orbit = css_logical::should_materialize_logical_orbit(
      LX.size(), physical_width, result.level, result.logical_orbit,
      controls.action_storage_mode);
  if (!result.materialized_logical_orbit) {
    result.logical_action_representation = "parity_phase_v1";
    if (collect_profile) {
      result.omp_threads = omp_scope.threads();
      result.total_sec = total_timer.elapsed_seconds();
    }
    return result;
  }
  const OptionalProfileTimer orbit_timer(collect_profile);
  const OrbitData orbit = build_orbit(LX, result.level);
  result.orbit_sec = orbit_timer.elapsed_seconds();
  const OptionalProfileTimer phase_timer(collect_profile);
  IntMatrix phase_vectors;
  if (emit_phase_vectors) {
    phase_vectors = compute_phase_vectors(LZ, orbit, N);
  }
  result.phase_sec = phase_timer.elapsed_seconds();
  const OptionalProfileTimer cp_timer(collect_profile);
  result.cp_vectors = emit_phase_vectors ? compute_cp_vectors(phase_vectors, orbit, N)
                                         : compute_cp_vectors_direct(LZ, orbit, N);
  result.v_list = orbit.logical_rows;
  result.phase_vectors = std::move(phase_vectors);
  if (collect_profile) {
    result.cp_sec = cp_timer.elapsed_seconds();
    result.total_sec = total_timer.elapsed_seconds();
    result.omp_threads = omp_scope.threads();
  }
  return result;
}

int diag_cli_main(int argc, char **argv) {
  // Errors are always reported in the JSON payload; --verbose also echoes
  // them to stderr.
  bool quiet = true;
  try {
    const Config cfg = parse_args(argc, argv);
    quiet = cfg.quiet;
    const IntMatrix LZ = read_int_matrix(cfg.lz_path);
    const Matrix LX = read_binary_matrix(cfg.lx_path);
    const CssLogicalRunControls controls =
        css_logical_run_controls(cfg.action_storage, cfg.threads);
    const DiagResult result = run_diag(
        LZ, LX, cfg.N, cfg.emit_phase_vectors, cfg.profile, controls);

    std::cout << "{";
    std::cout << "\"status\":\"ok\"";
    std::cout << ",\"backend_impl\":\"css_logical_diag\"";
    std::cout << ",\"n\":" << result.n;
    std::cout << ",\"level\":" << result.level;
    std::cout << ",\"logical_action_representation\":\""
              << result.logical_action_representation << "\"";
    std::cout << ",\"materialized_logical_orbit\":"
              << (result.materialized_logical_orbit ? "true" : "false");
    std::cout << ",\"v_list\":";
    native_common::print_json_int_matrix(std::cout, result.v_list);
    if (cfg.emit_phase_vectors) {
      std::cout << ",\"phase_vectors\":";
      native_common::print_json_int_matrix(std::cout, result.phase_vectors);
    }
    std::cout << ",\"cp_vectors\":";
    native_common::print_json_int_matrix(std::cout, result.cp_vectors);
    std::cout << ",\"orbit_count\":" << result.logical_orbit;
    if (cfg.profile) {
      std::cout << ",\"orbit_sec\":" << result.orbit_sec;
      std::cout << ",\"phase_sec\":" << result.phase_sec;
      std::cout << ",\"cp_sec\":" << result.cp_sec;
      std::cout << ",\"total_sec\":" << result.total_sec;
      std::cout << ",\"omp_threads\":" << result.omp_threads;
    }
    std::cout << "}\n";
    return 0;
  } catch (const std::exception &ex) {
    const std::string msg = ex.what();
    std::cout << "{\"status\":\"error\",\"message\":\"" << json_escape(msg) << "\"}\n";
    if (!quiet && !msg.empty()) {
      std::cerr << "[css_logical_diag] error: " << msg << "\n";
    }
    return 1;
  }
}

}  // namespace css_logical_native
