// Diagnostic microbenchmark; one process per operation/backend/width sample.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include "../src/cpp/core/algebra/packed_block_support.hpp"
#include "../src/cpp/core/algebra/packed_popcount.hpp"
#include "../src/cpp/core/algebra/packed_words.hpp"

using Step = std::uint64_t (*)(std::uint64_t *, const std::uint64_t *, std::size_t);
// The block kernels take their layout at run time for every backend, as the library's calls do: a search builds
// its layout once (`g_layout`, the block2/block3 kernels) and a row's two metrics build it per call from its width
// and block count (`g_blocks`, the ham2/ham3 kernels). A layout the compiler could see as a constant would give the
// explicit backends kernels specialised on it, and the automatic dispatch, which it does not inline, none.
static const packed_block_support::Geometry *g_layout = nullptr;
static volatile int g_blocks = 0;
#define STEP(name, expression) \
  static __attribute__((noinline)) std::uint64_t name( \
      std::uint64_t *dst, const std::uint64_t *src, std::size_t words) { (void)dst; expression; }
#define WORD_STEPS(prefix, owner) \
  STEP(prefix##_xor, owner::xor_words(dst, src, words); return dst[0])
#define COUNT_STEPS(prefix, backend) \
  STEP(prefix##_count, return packed_popcount::popcount_words(src, words, backend)) \
  STEP(prefix##_or_count, return packed_popcount::or_popcount_words(dst, src, words, backend)) \
  STEP(prefix##_fused, return packed_popcount::xor_popcount_words(dst, src, words, backend)) \
  STEP(prefix##_pauli_fused, \
       return packed_popcount::pauli_xor_popcount_words(dst, dst + words, src, src + words, words, backend))
#define BLOCK_STEP(name, backend) \
  STEP(name, \
       (void)words; \
       return static_cast<std::uint64_t>(packed_block_support::support_weight_capped( \
           dst, src, *g_layout, std::numeric_limits<int>::max(), backend)))
#define HAM_STEP(name, backend) \
  STEP(name, \
       const int blocks = g_blocks; \
       const auto r = packed_block_support::hamming_and_support( \
           src, words * 64U * static_cast<std::size_t>(blocks), blocks, backend); \
       return (static_cast<std::uint64_t>(r.hamming) << 32U) ^ static_cast<std::uint64_t>(r.block_support))
#define BLOCK_STEPS(prefix, backend) \
  BLOCK_STEP(prefix##_block2, backend) \
  BLOCK_STEP(prefix##_block3, backend) \
  HAM_STEP(prefix##_ham2, backend) \
  HAM_STEP(prefix##_ham3, backend)

WORD_STEPS(scalar, packed_words::scalar)
WORD_STEPS(automatic, packed_words)
COUNT_STEPS(scalar, packed_popcount::Backend::Scalar)
COUNT_STEPS(automatic, packed_popcount::Backend::Auto)
BLOCK_STEPS(scalar, packed_block_support::Backend::Scalar)
BLOCK_STEPS(automatic, packed_block_support::Backend::Auto)
#if defined(AUTKIT_SIMD_NEON)
WORD_STEPS(neon, packed_words::neon)
COUNT_STEPS(neon, packed_popcount::Backend::Neon)
#if defined(__aarch64__)
BLOCK_STEPS(neon, packed_block_support::Backend::Neon)
#endif
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
WORD_STEPS(avx2, packed_words::avx2)
COUNT_STEPS(avx2, packed_popcount::Backend::Avx2)
BLOCK_STEPS(avx2, packed_block_support::Backend::Avx2)
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512) && defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
WORD_STEPS(avx512, packed_words::avx512)
COUNT_STEPS(avx512, packed_popcount::Backend::Avx512)
BLOCK_STEPS(avx512, packed_block_support::Backend::Avx512)
#endif

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--list-backends") {
    std::cout << "scalar,auto";
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
    if (autkit_simd::cpu_has_neon()) std::cout << ",neon";
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    if (autkit_simd::cpu_has_avx2()) std::cout << ",avx2";
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512) && defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
    if (autkit_simd::cpu_has_avx512_bwvl() && autkit_simd::cpu_has_avx512_popcnt()) {
      std::cout << ",avx512";
    }
#endif
    std::cout << "\n";
    return 0;
  }
  if (argc != 5) return 2;
  const std::string operation = argv[1], backend = argv[2];
  const auto words = std::stoull(argv[3]), iterations = std::stoull(argv[4]);
  if (!words || words > 65536 || !iterations) return 2;
  Step step = nullptr;
#define SELECT(prefix) \
  if (operation == "xor") step = prefix##_xor; \
  else if (operation == "count") step = prefix##_count; \
  else if (operation == "or_count") step = prefix##_or_count; \
  else if (operation == "fused") step = prefix##_fused; \
  else if (operation == "pauli_fused") step = prefix##_pauli_fused; \
  else if (operation == "block2") step = prefix##_block2; \
  else if (operation == "block3") step = prefix##_block3; \
  else if (operation == "ham2") step = prefix##_ham2; \
  else if (operation == "ham3") step = prefix##_ham3
  if (backend == "scalar") { SELECT(scalar); }
  else if (backend == "auto") { SELECT(automatic); }
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
  else if (backend == "neon" && autkit_simd::cpu_has_neon()) { SELECT(neon); }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  else if (backend == "avx2" && autkit_simd::cpu_has_avx2()) { SELECT(avx2); }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512) && defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
  else if (backend == "avx512" && autkit_simd::cpu_has_avx512_bwvl() &&
           autkit_simd::cpu_has_avx512_popcnt()) {
    SELECT(avx512);
  }
#endif
  if (!step) return 2;
  // block2 and ham2 rows hold two blocks of `words` words, block3 and ham3 rows three.
  const int blocks = operation == "block3" || operation == "ham3" ? 3 : 2;
  const packed_block_support::Geometry layout(words * 64U * static_cast<std::size_t>(blocks), blocks);
  g_layout = &layout;
  g_blocks = blocks;
  const std::size_t stride = words * 3U;
  std::mt19937_64 rng(19);
  std::vector<std::uint64_t> dst(stride), sources(stride * 16U);
  for (auto &word : dst) word = rng();
  for (auto &word : sources) word = rng();
  std::uint64_t digest = 0;
  const auto start = std::chrono::steady_clock::now();
  for (std::uint64_t i = 0; i < iterations; ++i) {
    digest += step(dst.data(), sources.data() + (i % 16U) * stride, words);
  }
  const double ns = std::chrono::duration<double, std::nano>(
      std::chrono::steady_clock::now() - start).count() / iterations;
  for (std::size_t w = 0; w < stride; ++w) {
    digest ^= dst[w] + 0x9e3779b97f4a7c15ULL + (digest << 6) + (digest >> 2);
  }
  std::cout << "{\"ns\":" << ns << ",\"digest\":" << digest << "}\n";
}
