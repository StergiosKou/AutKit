// Sanitizer harness: threaded BZ (plain, with image generators, tiny budgets, timeouts) and the threaded weight-count
// walk (counting, collecting, collection overflow, timeouts), for TSan and ASan+UBSan. Two worker threads.
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "low_weight/bz_low_weight.hpp"
#include "low_weight/weight_count.hpp"

using namespace low_weight_native;
using Word = std::uint64_t;

struct Code {
  std::size_t rows = 0, cols = 0, words = 0;
  std::vector<Word> data;
  PackedMatrixView view() const { return PackedMatrixView{data.data(), rows, cols, words}; }
};

static void set_bit(std::vector<Word> &d, std::size_t row, std::size_t words, std::size_t col) {
  d[row * words + col / 64] ^= Word{1} << (col % 64);
}

// `copies` copies of one random [m, k] block code: block swaps are automorphisms.
static Code direct_sum(std::size_t m, std::size_t k, std::size_t copies, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Code c;
  c.rows = k * copies;
  c.cols = m * copies;
  c.words = (c.cols + 63) / 64;
  c.data.assign(c.rows * c.words, 0);
  std::vector<std::vector<int>> block(k, std::vector<int>(m, 0));
  for (std::size_t r = 0; r < k; ++r) {
    block[r][r] = 1;
    for (std::size_t j = k; j < m; ++j) block[r][j] = (rng() >> 7) & 1;
  }
  for (std::size_t b = 0; b < copies; ++b)
    for (std::size_t r = 0; r < k; ++r)
      for (std::size_t j = 0; j < m; ++j)
        if (block[r][j]) set_bit(c.data, b * k + r, c.words, b * m + j);
  return c;
}

static std::vector<int> block_swap(std::size_t m, std::size_t copies) {
  std::vector<int> p(m * copies);
  for (std::size_t b = 0; b < copies; ++b)
    for (std::size_t j = 0; j < m; ++j) p[b * m + j] = static_cast<int>(((b + 1) % copies) * m + j);
  return p;
}

static Code random_code(std::size_t k, std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Code c;
  c.rows = k;
  c.cols = n;
  c.words = (n + 63) / 64;
  c.data.assign(k * c.words, 0);
  for (std::size_t r = 0; r < k; ++r)
    for (std::size_t j = 0; j < n; ++j)
      if ((rng() >> 11) & 1) set_bit(c.data, r, c.words, j);
  return c;
}


// [I | A | A^2] with A^3 = I over GF(2) (A = M C M^-1, C block-diagonal of order-3 2x2 blocks): the block cycle
// (0 -> 1 -> 2) is an automorphism and maps information set block j onto block j+1.
using Mat = std::vector<std::vector<int>>;
static Mat mul(const Mat &a, const Mat &b) {
  const std::size_t m = a.size();
  Mat c(m, std::vector<int>(m, 0));
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t k = 0; k < m; ++k)
      if (a[i][k])
        for (std::size_t j = 0; j < m; ++j) c[i][j] ^= b[k][j];
  return c;
}
static bool invert(Mat a, Mat &inv) {
  const std::size_t m = a.size();
  inv.assign(m, std::vector<int>(m, 0));
  for (std::size_t i = 0; i < m; ++i) inv[i][i] = 1;
  for (std::size_t col = 0; col < m; ++col) {
    std::size_t piv = col;
    while (piv < m && !a[piv][col]) ++piv;
    if (piv == m) return false;
    std::swap(a[piv], a[col]);
    std::swap(inv[piv], inv[col]);
    for (std::size_t r = 0; r < m; ++r)
      if (r != col && a[r][col]) {
        for (std::size_t j = 0; j < m; ++j) { a[r][j] ^= a[col][j]; inv[r][j] ^= inv[col][j]; }
      }
  }
  return true;
}
static Code order3_code(std::size_t m, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Mat M, Mi;
  do {
    M.assign(m, std::vector<int>(m, 0));
    for (auto &row : M) for (auto &v : row) v = (rng() >> 9) & 1;
  } while (!invert(M, Mi));
  Mat C(m, std::vector<int>(m, 0));
  for (std::size_t b = 0; b + 1 < m; b += 2) { C[b][b + 1] = 1; C[b + 1][b] = 1; C[b + 1][b + 1] = 1; }
  const Mat A = mul(mul(M, C), Mi);
  const Mat A2 = mul(A, A);
  Code c;
  c.rows = m; c.cols = 3 * m; c.words = (c.cols + 63) / 64;
  c.data.assign(c.rows * c.words, 0);
  for (std::size_t r = 0; r < m; ++r) {
    set_bit(c.data, r, c.words, r);
    for (std::size_t j = 0; j < m; ++j) {
      if (A[r][j]) set_bit(c.data, r, c.words, m + j);
      if (A2[r][j]) set_bit(c.data, r, c.words, 2 * m + j);
    }
  }
  return c;
}

static std::string field(const std::string &json, const std::string &key) {
  const auto at = json.find("\"" + key + "\":");
  if (at == std::string::npos) return "?";
  const auto start = at + key.size() + 3;
  const auto end = json.find_first_of(",}", start);
  return json.substr(start, end - start);
}

int main() {
  int failures = 0;
  // 1. Plain threaded BZ, 1 vs 2 threads must agree on certified rows.
  for (std::uint64_t seed = 1; seed <= 3; ++seed) {
    const Code c = random_code(24, 72, seed);
    std::vector<std::size_t> sizes;
    std::vector<std::string> certified;
    std::vector<std::vector<std::uint64_t>> slabs;
    for (int threads : {1, 2}) {
      BzOptions o;
      o.threads = threads;
      prepare_bz_options_from_environment(o);
      const LowWeightResponse r = run_bz(c.view(), o);
      sizes.push_back(r.rows.size());
      certified.push_back(field(r.payload_json, "bz_certified"));
      slabs.emplace_back(r.rows.slab.begin(), r.rows.slab.end());
    }
    if (slabs[0] != slabs[1]) { std::printf("  slab contents differ between 1 and 2 threads\n"); ++failures; }
    std::printf("bz plain seed %llu: rows %zu/%zu certified %s/%s\n", (unsigned long long)seed, sizes[0], sizes[1],
                certified[0].c_str(), certified[1].c_str());
    if (sizes[0] != sizes[1] || certified[0] != certified[1]) ++failures;
  }
  // 2. BZ with image generators on a direct sum (block cycle is an automorphism), 2 threads.
  {
    const Code c = direct_sum(30, 10, 3, 7);
    for (int with_images : {0, 1}) {
      BzOptions o;
      o.threads = 2;
      if (with_images) o.image_generators = {block_swap(30, 3)};
      prepare_bz_options_from_environment(o);
      const LowWeightResponse r = run_bz(c.view(), o);
      std::printf("bz direct-sum images=%d: rows %zu certified %s target %s images %s\n", with_images, r.rows.size(),
                  field(r.payload_json, "bz_certified").c_str(), field(r.payload_json, "bz_target_weight").c_str(),
                  r.payload_json.find("\"bz_image_sets\":[]") == std::string::npos ? "used" : "none");
    }
  }
  // 2b. [I | A | A^2] with the block cycle as image generator, 1 and 2 threads.
  {
    const Code c = order3_code(30, 5);
    std::vector<std::size_t> rows;
    for (int with_images : {0, 1}) {
      for (int threads : {1, 2}) {
        BzOptions o;
        o.threads = threads;
        if (with_images) o.image_generators = {block_swap(30, 3)};
        prepare_bz_options_from_environment(o);
        const LowWeightResponse r = run_bz(c.view(), o);
        rows.push_back(r.rows.size());
        static std::vector<std::uint64_t> first_slab;
        if (first_slab.empty()) first_slab.assign(r.rows.slab.begin(), r.rows.slab.end());
        else if (std::vector<std::uint64_t>(r.rows.slab.begin(), r.rows.slab.end()) != first_slab) { std::printf("  order3 slab differs\n"); ++failures; }
        std::printf("bz order3 images=%d threads=%d: rows %zu certified %s target %s comb %s images %s\n", with_images,
                    threads, r.rows.size(), field(r.payload_json, "bz_certified").c_str(),
                    field(r.payload_json, "bz_target_weight").c_str(), field(r.payload_json, "bz_combinations").c_str(),
                    r.payload_json.find("\"bz_image_sets\":[]") == std::string::npos ? "used" : "none");
      }
    }
    for (std::size_t i = 1; i < rows.size(); ++i) failures += rows[i] != rows[0] ? 1 : 0;
  }
  // 3. Tiny memory budget and tiny timeout, 2 threads (Halted paths, hit-row limit inside workers).
  {
    const Code c = random_code(40, 120, 11);
    for (int mb : {1, 2}) {
      BzOptions o;
      o.threads = 2;
      o.memory_budget_mb = mb;
      prepare_bz_options_from_environment(o);
      const LowWeightResponse r = run_bz(c.view(), o);
      std::printf("bz budget %d MB: stop %s rows %zu\n", mb, field(r.payload_json, "low_weight_stop_reason").c_str(),
                  r.rows.size());
    }
    BzOptions o;
    o.threads = 2;
    o.timeout_sec = 0.05;
    prepare_bz_options_from_environment(o);
    const LowWeightResponse r = run_bz(random_code(60, 200, 12).view(), o);
    std::printf("bz timeout: stop %s\n", field(r.payload_json, "low_weight_stop_reason").c_str());
  }
  // 4. Weight count: 1 vs 2 threads agree; collection; collection overflow; Pauli metric; timeout.
  {
    const Code c = random_code(22, 60, 21);
    std::vector<std::string> counts;
    for (int threads : {1, 2}) {
      WeightCountOptions o;
      o.threads = threads;
      o.collect_weight = 20;
      o.max_collect_rows = 1u << 20;
      prepare_weight_count_options_from_environment(o);
      const LowWeightResponse r = count_weights(c.view(), o);
      const auto at = r.payload_json.find("\"counts\":[");
      counts.push_back(r.payload_json.substr(at, r.payload_json.find(']', at) - at));
      std::printf("count threads %d: status %s collected %s rows %zu\n", threads,
                  field(r.payload_json, "status").c_str(), field(r.payload_json, "collected").c_str(), r.rows.size());
    }
    if (counts[0] != counts[1]) ++failures;
    WeightCountOptions o;
    o.threads = 2;
    o.collect_weight = 30;
    o.max_collect_rows = 10;  // overflow
    prepare_weight_count_options_from_environment(o);
    LowWeightResponse r = count_weights(c.view(), o);
    std::printf("count overflow: status %s collected %s\n", field(r.payload_json, "status").c_str(),
                field(r.payload_json, "collected").c_str());
    const Code p = random_code(20, 2 * 40, 22);
    WeightCountOptions po;
    po.threads = 2;
    po.pauli = true;
    po.collect_weight = 8;
    po.max_collect_rows = 1u << 16;
    prepare_weight_count_options_from_environment(po);
    r = count_weights(p.view(), po);
    std::printf("count pauli: status %s rows %zu\n", field(r.payload_json, "status").c_str(), r.rows.size());
    WeightCountOptions to;
    to.threads = 2;
    to.timeout_sec = 0.02;
    to.stop_when_infeasible = true;
    prepare_weight_count_options_from_environment(to);
    r = count_weights(random_code(40, 100, 23).view(), to);
    std::printf("count timeout: status %s\n", field(r.payload_json, "status").c_str());
  }
  std::printf("failures %d\n", failures);
  return failures == 0 ? 0 : 1;
}
