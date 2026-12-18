// Per-qubit invariants of the column regrouping and the Canteaut-Chabaud walk on every column layout.
//
// For random bases at tb=1 (binary rows), tb=2 ([X|Z]), tripled tb=3 ([X|Z|X+Z]) and a tb=3 basis that is not tripled:
// - regroup_permutation_by_tb returns a permutation whose consecutive blocks of tb entries are one qubit's columns;
// - CcWalk::init on such an order makes qubit moves exactly at tb=2 and tripled tb=3;
// - after every step the systematic rows span the input's rowspace, sit in systematic form on their pivot columns,
//   and the pivot, free-column and per-qubit bookkeeping match the rows; a qubit holds at most two pivots;
// - a step offers each row it changed exactly once.
#include <cstdio>
#include <cstdlib>
#include <set>

#include "../core/low_weight/cc_walk.hpp"

namespace {

int failures = 0;

void expect(bool ok, const char *what, int tb, int seed, int step) {
  if (!ok) {
    std::fprintf(stderr, "FAIL tb=%d seed=%d step=%d: %s\n", tb, seed, step, what);
    ++failures;
  }
}

bool bit(const std::uint64_t *row, std::size_t c) { return ((row[c >> 6U] >> (c & 63U)) & 1ULL) != 0ULL; }

void set(std::uint64_t *row, std::size_t c) { row[c >> 6U] |= 1ULL << (c & 63U); }

// GF(2) rank of rows given as bit vectors over `cols` columns.
std::size_t rank_of(std::vector<std::vector<std::uint8_t>> rows, std::size_t cols) {
  std::size_t r = 0U;
  for (std::size_t c = 0U; c < cols && r < rows.size(); ++c) {
    std::size_t p = r;
    while (p < rows.size() && rows[p][c] == 0U) ++p;
    if (p == rows.size()) continue;
    std::swap(rows[p], rows[r]);
    for (std::size_t i = 0U; i < rows.size(); ++i) {
      if (i != r && rows[i][c] != 0U) {
        for (std::size_t k = 0U; k < cols; ++k) rows[i][k] ^= rows[r][k];
      }
    }
    ++r;
  }
  return r;
}

std::vector<std::vector<std::uint8_t>> unpack(const low_weight::Matrix &m) {
  std::vector<std::vector<std::uint8_t>> out(m.rows, std::vector<std::uint8_t>(m.cols, 0U));
  for (std::size_t i = 0U; i < m.rows; ++i) {
    for (std::size_t c = 0U; c < m.cols; ++c) out[i][c] = bit(m.data.data() + i * m.words, c) ? 1U : 0U;
  }
  return out;
}

// `rows` random rows over `qubits` coordinates in the tb layout; tripled adds X+Z as the third block.
low_weight::Matrix random_basis(std::size_t rows, std::size_t qubits, int tb, bool tripled, low_weight::Rng &rng) {
  const std::size_t cols = qubits * static_cast<std::size_t>(tb);
  low_weight::Matrix m(rows, cols);
  for (std::size_t i = 0U; i < rows; ++i) {
    std::uint64_t *row = m.row(i);
    const std::size_t random_blocks = tripled ? 2U : static_cast<std::size_t>(tb);
    for (std::size_t c = 0U; c < qubits * random_blocks; ++c) {
      if ((rng() & 3U) == 0U) set(row, c);  // sparse rows, so qubits share supports
    }
    if (tripled) {
      for (std::size_t q = 0U; q < qubits; ++q) {
        if (bit(row, q) != bit(row, qubits + q)) set(row, 2U * qubits + q);
      }
    }
  }
  return m;
}

void check_walk(const low_weight::CcWalk &walk, const std::vector<std::vector<std::uint8_t>> &input, std::size_t rank,
                bool qubit_layout, int tb, int seed, int step) {
  const low_weight::Matrix &B = walk.B;
  expect(B.rows == rank, "the walk keeps one row per rank", tb, seed, step);
  // Rows stay in the input's rowspace and span it.
  std::vector<std::vector<std::uint8_t>> rows = unpack(B);
  expect(rank_of(rows, B.cols) == rank, "the systematic rows have full rank", tb, seed, step);
  std::vector<std::vector<std::uint8_t>> joined = input;
  joined.insert(joined.end(), rows.begin(), rows.end());
  expect(rank_of(joined, B.cols) == rank, "every walk row is a codeword", tb, seed, step);
  // Systematic form on the pivot columns, and the pivot bookkeeping.
  std::set<int> pivots;
  for (std::size_t i = 0U; i < B.rows; ++i) {
    const int pc = walk.pivot_col[i];
    expect(pc >= 0, "every row has a pivot", tb, seed, step);
    if (pc < 0) continue;
    pivots.insert(pc);
    for (std::size_t j = 0U; j < B.rows; ++j) {
      expect(bit(B.data.data() + j * B.words, static_cast<std::size_t>(pc)) == (i == j),
             "rows are systematic on their pivots", tb, seed, step);
    }
  }
  expect(pivots.size() == B.rows, "pivot columns are distinct", tb, seed, step);
  for (std::size_t c = 0U; c < B.cols; ++c) {
    const bool pivot = pivots.count(static_cast<int>(c)) != 0U;
    expect((walk.is_pivot[c] != 0U) == pivot, "is_pivot matches the pivot columns", tb, seed, step);
    const bool free = walk.free_pos[c] >= 0;
    expect(free == (!pivot && walk.col_nonzero[c] != 0U), "free columns are the nonzero non-pivots", tb, seed, step);
    if (free) {
      expect(walk.free_cols[static_cast<std::size_t>(walk.free_pos[c])] == static_cast<int>(c),
             "free_pos indexes free_cols", tb, seed, step);
    }
  }
  expect(walk.qubit_moves == qubit_layout, "qubit moves exactly on [X|Z] and tripled layouts", tb, seed, step);
  if (!walk.qubit_moves) return;
  std::vector<int> per_qubit(walk.qubits, 0);
  for (int pc : pivots) per_qubit[static_cast<std::size_t>(pc) % walk.qubits] += 1;
  for (std::size_t q = 0U; q < walk.qubits; ++q) {
    expect(per_qubit[q] <= 2, "a qubit holds at most two pivots", tb, seed, step);
    expect(static_cast<int>(walk.qubit_pivots[q]) == per_qubit[q], "qubit_pivots counts the pivots", tb, seed, step);
    const int rows_on_q = (walk.q_row0[q] >= 0 ? 1 : 0) + (walk.q_row1[q] >= 0 ? 1 : 0);
    expect(rows_on_q == per_qubit[q], "q_row0/q_row1 list the qubit's pivot rows", tb, seed, step);
    for (int r : {walk.q_row0[q], walk.q_row1[q]}) {
      if (r >= 0) {
        expect(static_cast<std::size_t>(walk.pivot_col[static_cast<std::size_t>(r)]) % walk.qubits == q,
               "a listed pivot row has its pivot on the qubit", tb, seed, step);
      }
    }
  }
}

void run_layout(int tb, bool tripled, bool qubit_layout, int seed) {
  low_weight::Rng rng(static_cast<std::uint64_t>(seed) * 7919U + static_cast<std::uint64_t>(tb));
  const std::size_t qubits = 9U + static_cast<std::size_t>(seed % 5);
  const std::size_t rows = qubits - 2U;
  const low_weight::Matrix basis = random_basis(rows, qubits, tb, tripled, rng);
  const std::vector<std::vector<std::uint8_t>> input = unpack(basis);
  const std::size_t rank = rank_of(input, basis.cols);
  // The information set is drawn on a qubit-grouped column order.
  std::vector<int> perm(basis.cols);
  std::iota(perm.begin(), perm.end(), 0);
  low_weight::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int> out, counts, offsets;
  low_weight::regroup_permutation_by_tb_inplace_scratch(perm, tb, out, counts, offsets);
  std::vector<int> sorted = perm;
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t i = 0U; i < sorted.size(); ++i) {
    expect(sorted[i] == static_cast<int>(i), "the regrouped order is a permutation", tb, seed, -1);
  }
  for (std::size_t b = 0U; tb > 1 && b < perm.size(); b += static_cast<std::size_t>(tb)) {
    for (int k = 1; k < tb; ++k) {
      expect(perm[b + static_cast<std::size_t>(k)] % static_cast<int>(qubits) == perm[b] % static_cast<int>(qubits),
             "each block of tb entries is one qubit's columns", tb, seed, -1);
    }
  }
  low_weight::CcWalk walk;
  walk.init(basis, perm, tb);
  check_walk(walk, input, rank, qubit_layout, tb, seed, 0);
  // Without a nonzero free column (sparse random rows can leave none) the walk has nowhere to step.
  const bool can_move = !walk.free_cols.empty();
  int moved = 0;
  for (int step = 1; step <= 300; ++step) {
    std::size_t offered = 0U;
    const bool ok = walk.step(rng, [&](const std::uint64_t *row, std::size_t words) {
      expect(words == walk.B.words, "a step offers whole rows", tb, seed, step);
      expect(row >= walk.B.data.data() && row < walk.B.data.data() + walk.B.data.size(), "a step offers walk rows", tb,
             seed, step);
      ++offered;
    });
    if (ok) {
      ++moved;
      expect(offered == walk.changed_rows.size(), "a step offers each changed row once", tb, seed, step);
    }
    check_walk(walk, input, rank, qubit_layout, tb, seed, step);
  }
  expect(moved > 0 || !can_move, "the walk moves", tb, seed, 300);
}

}  // namespace

int main() {
  for (int seed = 1; seed <= 12; ++seed) {
    run_layout(1, false, false, seed);
    run_layout(2, false, true, seed);
    run_layout(3, true, true, seed);
    run_layout(3, false, false, seed);
  }
  if (failures != 0) {
    std::fprintf(stderr, "cc walk layout: %d failures\n", failures);
    return 1;
  }
  std::puts("cc walk layout passed");
  return 0;
}
