// White-box coverage of the private packed-to-dense result boundary.
// Compile with the same include paths as automorphisms.cpp and OpenMP enabled.
#include <atomic>
#include <omp.h>

static std::atomic<int> observed_team{0};
static std::atomic<int> observed_active_levels{0};

static void record_max(std::atomic<int> &value, int candidate) {
  int previous = value.load(std::memory_order_relaxed);
  while (previous < candidate &&
         !value.compare_exchange_weak(previous, candidate, std::memory_order_relaxed)) {}
}

static void observe_unpack_row() {
  record_max(observed_team, omp_get_num_threads());
  record_max(observed_active_levels, omp_get_active_level());
}

#define AUTKIT_TEST_UNPACK_ROW observe_unpack_row
#include "../core/desauto/automorphisms.cpp"

static void reset_observation() {
  observed_team.store(0);
  observed_active_levels.store(0);
}

static bool matches_packed(const Matrix &rows,
                           const std::vector<std::uint64_t> &packed,
                           std::size_t count, std::size_t cols) {
  const std::size_t words = (cols + 63U) / 64U;
  if (rows.size() != count) return false;
  for (std::size_t r = 0; r < count; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      if (rows[r][c] != ((packed[r * words + c / 64U] >> (c % 64U)) & 1U)) return false;
    }
  }
  return true;
}

int main() {
  omp_set_dynamic(0);
  omp_set_num_threads(4);
  omp_set_max_active_levels(2);
  constexpr std::size_t count = 513U, cols = 130U, words = 3U;
  std::vector<std::uint64_t> packed(count * words);
  for (std::size_t r = 0; r < count; ++r) {
    for (std::size_t w = 0; w < words; ++w) packed[r * words + w] = (r + 1U) * (w + 7U);
    packed[r * words + words - 1U] &= 3U;
  }
  for (int budget : {1, 2}) {
    Matrix dense;
    reset_observation();
    unpack_packed_matrix_to_rows(packed, count, cols, words, dense, budget);
    if (observed_team.load() != budget || !matches_packed(dense, packed, count, cols)) return 1;
    if (omp_get_max_threads() != 4) return 2;
  }

  Matrix nested;
  reset_observation();
#pragma omp parallel num_threads(2)
  {
#pragma omp single
    unpack_packed_matrix_to_rows(packed, count, cols, words, nested, 4);
  }
  if (observed_team.load() != 1 || observed_active_levels.load() > 1 ||
      !matches_packed(nested, packed, count, cols)) return 3;

  WeightResult lazy;
  lazy.packed_rows = packed;
  lazy.packed_words = words;
  lazy.packed_ncols = cols;
  lazy.packed_lazy = true;
  lazy.requested_threads = 1;
  lazy.effective_threads = 1;
  reset_observation();
  materialize_weight_result_rows(lazy, 32);
  if (observed_team.load() != 1 || lazy.packed_rows.capacity() != 0U ||
      !matches_packed(lazy.rows, packed, count, cols)) return 4;

  Matrix basis(10U, cols);
  for (std::size_t r = 0; r < 10U; ++r) basis[r][r] = 1U;
  auto plan = preflight_exhaustive_enumeration(
      10U, cols, 0U, 2, 32, false, true, false);
  if (!plan.feasible) return 5;
  reset_observation();
  const auto enumerated = enumerate_exhaustive_codewords(
      basis, cols, 1, static_cast<int>(cols), 10U, false, 2, 32, plan);
  if (!enumerated) return 6;
  const WeightResult &exhaustive = *enumerated;
  // The team follows the planned workers (one per 2^16 states: one here).
  if (observed_team.load() != plan.worker_count || exhaustive.packed_rows.capacity() != 0U ||
      exhaustive.rows.size() != 1023U) return 6;
  // Retaining every class keeps Gray indices 1 .. 1023: every nonzero
  // codeword, never the zero vector.
  std::vector<std::size_t> expected_counts(cols + 1U, 0U);
  for (std::size_t r = 0; r < 1023U; ++r) {
    const std::size_t gray = (r + 1U) ^ ((r + 1U) >> 1U);
    std::size_t weight = 0U;
    for (std::size_t c = 0; c < cols; ++c) {
      const unsigned bit = c < 10U ? (gray >> c) & 1U : 0U;
      if (exhaustive.rows[r][c] != bit) return 7;
      weight += bit;
    }
    ++expected_counts[weight];
  }
  if (expected_counts != exhaustive.weight_counts) return 8;
  std::cout << "packed materialization budgets and ownership passed\n";
}
