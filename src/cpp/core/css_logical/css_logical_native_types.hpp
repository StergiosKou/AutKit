// Neutral result contracts shared by compiled CSS-logical cores and adapters.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace css_logical_native {

using BinaryRow = std::vector<std::uint8_t>;
using BinaryMatrix = std::vector<BinaryRow>;
using CommIntRow = std::vector<long long>;
using CommIntMatrix = std::vector<CommIntRow>;
using DiagIntRow = std::vector<int>;
using DiagIntMatrix = std::vector<DiagIntRow>;

struct CommProfile {
  std::string km_strategy = "li_kernel";
  std::string logical_action_representation = "dense_cp_v1";
  bool materialized_logical_orbit = true;
  double km_sec = 0.0;
  double comm_z_sec = 0.0;
  double diag_action_sec = 0.0;
  double reduce_sec = 0.0;
  double total_sec = 0.0;
  std::size_t orbit_rows = 0U;
  std::size_t comm_spaces = 0U;
  std::size_t logical_orbit = 0U;
  std::size_t km_constraint_rows = 0U;
  int omp_threads = 1;
};

struct CommResult {
  int level = 0;
  long long n = 0;
  CommIntMatrix k_l;
  CommIntMatrix q_list;
  CommIntMatrix k_m;
  BinaryMatrix v_list;
  CommProfile profile;
};

struct DiagResult {
  int n = 0;
  int level = 0;
  std::string logical_action_representation = "dense_cp_v1";
  bool materialized_logical_orbit = true;
  std::size_t logical_orbit = 0U;
  BinaryMatrix v_list;
  DiagIntMatrix phase_vectors;
  DiagIntMatrix cp_vectors;
  double orbit_sec = 0.0;
  double phase_sec = 0.0;
  double cp_sec = 0.0;
  double total_sec = 0.0;
  int omp_threads = 1;
};

struct CssLogicalRunControls {
  // -1 forces compact storage, 0 selects automatically, and 1 forces dense.
  int action_storage_mode = 0;
  // Zero leaves the OpenMP runtime unchanged.
  int thread_override = 0;
};

CommResult run_comm(const BinaryMatrix &sx,
                    const BinaryMatrix &lx,
                    const BinaryMatrix &sz,
                    std::size_t physical_width,
                    int level,
                    bool collect_profile,
                    const CssLogicalRunControls &controls);

// Howell form of `rows` mod `modulus` (a power of two), pivoting only on the
// first `pivot_cols` columns; the first `r0` rows are a kept prefix that never
// pivots, and zero rows below it are dropped.
CommIntMatrix howell_form(const CommIntMatrix &rows,
                          long long modulus,
                          std::size_t pivot_cols,
                          std::size_t r0);

std::vector<std::size_t> module_extension_indices(const CommIntMatrix &rows,
                                                  const CommIntMatrix &seed,
                                                  long long modulus);

DiagResult run_diag(const DiagIntMatrix &lz,
                    const BinaryMatrix &lx,
                    int n,
                    bool emit_phase_vectors,
                    bool collect_profile,
                    const CssLogicalRunControls &controls);

int comm_cli_main(int argc, char **argv);
int diag_cli_main(int argc, char **argv);

}  // namespace css_logical_native
