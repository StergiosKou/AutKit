// Expose the private retention helper to an independent small-span oracle.
#include "../core/desauto/automorphisms.cpp"

int main() {
  std::size_t columns, target, no_gain_bound, count;
  while (std::cin >> columns >> target >> no_gain_bound >> count) {
    if (columns == 0U || columns > 8U) return 1;
    std::vector<PackedRowSet> buckets(columns + 1U);
    std::set<int> weights;
    for (std::size_t i = 0; i < count; ++i) {
      std::uint64_t row;
      if (!(std::cin >> row) || row == 0U || row >= (1ULL << columns)) return 2;
      const int weight = low_weight::popcount_words(&row, 1U);
      auto &bucket = buckets[static_cast<std::size_t>(weight)];
      if (!bucket.initialized()) bucket.init(columns);
      // At most 8 columns: each row is the one word `row`.
      if (bucket.words != 1U) return 3;
      bucket.insert(&row);
      weights.insert(weight);
    }
    const auto out = rank_supporting_weight_subset(
        buckets, weights, columns, target, no_gain_bound);
    std::cout << out.span_rank << ' ' << out.lowest_class_span_rank;
    for (int weight : out.classes) std::cout << ' ' << weight;
    std::cout << '\n';
  }
}
