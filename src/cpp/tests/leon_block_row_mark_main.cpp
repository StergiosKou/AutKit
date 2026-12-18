// Expose the private block-row marking predicate: one line per case, "<columns> <zero_column 0|1>", answered with
// 1 when Leon gets the mark and 0 when it gets the doubled block rows (block flags for columns / 2 blocks, one
// all-ones check row, or one with its last column cleared).
#include "../core/desauto/automorphisms.cpp"

int main() {
  std::size_t columns = 0U;
  int zero_column = 0;
  while (std::cin >> columns >> zero_column) {
    if (columns < 2U) return 1;
    Row ones(columns, std::uint8_t{1});
    if (zero_column != 0) {
      ones[columns - 1U] = 0U;
    }
    const Matrix checks(1U, ones);
    WeightResult lw;
    lw.block_rows_in_vectors.assign(columns / 2U, std::uint8_t{0});
    std::cout << (leon_marks_block_rows(lw, checks, columns) ? 1 : 0) << '\n';
  }
}
