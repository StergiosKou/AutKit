// Standalone differential/sanitizer checks for every compiled packed kernel:
// word operations, read-only/fused/capped population counts, block-support
// weights (including the low-weight search metric at every tb=2/3 width up to
// 385 coordinates) and the Four-Russians GF(2) elimination, each compared bit-exactly
// with a simple reference on aligned and offset rows, tails, aliases, canaries
// and all-one rows long enough to overflow an unbounded byte accumulator.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "../core/algebra/byte_row_packing.hpp"
#include "../core/algebra/gf2_matmul.hpp"
#include "../core/algebra/packed_block_support.hpp"
#include "../core/algebra/packed_popcount.hpp"
#include "../core/algebra/packed_rref.hpp"
#include "../core/algebra/packed_words.hpp"
#include "../core/low_weight/packed_matrix.hpp"
#include "../core/low_weight/packed_weight.hpp"

namespace {

// Separately allocated rows for gf2_rref::eliminate; swapping exchanges the row buffers.
template <class RowVector>
struct VectorRows {
  std::vector<RowVector> *rows;
  std::uint64_t *row(std::size_t i) const { return (*rows)[i].data(); }
  void swap(std::size_t i, std::size_t j) const { std::swap((*rows)[i], (*rows)[j]); }
};

int bit_count(const std::uint64_t *row, std::size_t words) {
  int count = 0;
  for (std::size_t i = 0; i < words; ++i) {
    for (unsigned bit = 0; bit < 64; ++bit) count += (row[i] >> bit) & 1U;
  }
  return count;
}

int fail(int code, const char *what, std::size_t words, int extra = 0) {
  std::cerr << "FAIL " << code << ": " << what << " words=" << words
            << " extra=" << extra << "\n";
  return code;
}

// Per-bit reference for the capped contract: running sum checked per word.
int capped_reference(const std::uint64_t *row, std::size_t words, int cap) {
  int out = 0;
  for (std::size_t i = 0; i < words; ++i) {
    out += bit_count(row + i, 1);
    if (out >= cap) return out;
  }
  return out;
}

bool get_bit(const std::uint64_t *row, std::size_t bit) {
  return (row[bit >> 6U] >> (bit & 63U)) & 1U;
}

// Per-coordinate reference for block support with the per-support-word cap.
int support_reference(const std::uint64_t *row, std::size_t nB, int tb, int cap) {
  int weight = 0;
  for (std::size_t start = 0; start < nB; start += 64U) {
    const std::size_t stop = std::min(nB, start + 64U);
    for (std::size_t j = start; j < stop; ++j) {
      bool any = false;
      for (int b = 0; b < tb; ++b) any = any || get_bit(row, j + static_cast<std::size_t>(b) * nB);
      weight += any ? 1 : 0;
    }
    if (weight >= cap) return weight;
  }
  return weight;
}

// Words outside [offset, offset + words) must be untouched.
bool canaries_intact(const std::vector<std::uint64_t> &got,
                     const std::vector<std::uint64_t> &original,
                     std::size_t offset, std::size_t words) {
  for (std::size_t i = 0; i < got.size(); ++i) {
    if ((i < offset || i >= offset + words) && got[i] != original[i]) return false;
  }
  return true;
}

const packed_popcount::Backend kCountBackends[] = {
    packed_popcount::Backend::Auto, packed_popcount::Backend::Scalar,
    packed_popcount::Backend::Neon, packed_popcount::Backend::Avx2,
    packed_popcount::Backend::Avx512};

int check_counts(std::mt19937_64 &rng, std::size_t words) {
  for (int pattern = 0; pattern < 3; ++pattern) {
    // offset 0 and 1 word: 8-byte alignment is deliberately insufficient for
    // aligned SIMD loads; the canary words around each row must survive.
    for (std::size_t offset : {std::size_t{0}, std::size_t{1}}) {
      std::vector<std::uint64_t> a(words + 2), b(words + 2), za(words + 2), zb(words + 2);
      for (auto &v : a) v = pattern == 0 ? ~0ULL : pattern == 1 ? 0ULL : rng();
      for (auto &v : b) v = rng();
      for (auto &v : za) v = pattern == 0 ? ~0ULL : pattern == 1 ? 0ULL : rng();
      for (auto &v : zb) v = rng();
      std::uint64_t *pa = a.data() + offset;
      const std::uint64_t *pb = b.data() + offset;
      const std::uint64_t *pza = za.data() + offset;
      const std::uint64_t *pzb = zb.data() + offset;
      std::vector<std::uint64_t> expected = a;
      std::vector<std::uint64_t> expected_and(words + 2, 0ULL);
      std::vector<std::uint64_t> expected_or = a;
      std::vector<std::uint64_t> expected_pauli(words + 2, 0ULL);
      for (std::size_t i = 0; i < words; ++i) {
        expected[offset + i] ^= pb[i];
        expected_and[offset + i] = pa[i] & pb[i];
        expected_or[offset + i] |= pb[i];
        expected_pauli[offset + i] = (pa[i] ^ pb[i]) | (pza[i] ^ pzb[i]);
      }
      const int count = bit_count(pa, words);
      const int fused_count = bit_count(expected.data() + offset, words);
      const int and_count = bit_count(expected_and.data() + offset, words);
      const int or_count = bit_count(expected_or.data() + offset, words);
      const int pauli_count = bit_count(expected_pauli.data() + offset, words);
      for (auto backend : kCountBackends) {
        if (!packed_popcount::backend_available(backend)) {
          // An explicit request for an unavailable backend never downgrades silently.
          bool threw = false;
          try {
            (void)packed_popcount::popcount_words(pa, words, backend);
          } catch (const std::runtime_error &) {
            threw = true;
          }
          if (!threw) return fail(6, "unavailable backend did not throw", words, static_cast<int>(backend));
          continue;
        }
        auto dst = a;
        std::uint64_t *pd = dst.data() + offset;
        if (packed_popcount::popcount_words(pd, words, backend) != count)
          return fail(1, "popcount", words, static_cast<int>(backend));
        if (packed_popcount::and_popcount_words(pa, pb, words, backend) != and_count)
          return fail(63, "and_popcount", words, static_cast<int>(backend));
        if (packed_popcount::or_popcount_words(pa, pb, words, backend) != or_count)
          return fail(7, "or_popcount", words, static_cast<int>(backend));
        if (packed_popcount::pauli_xor_popcount_words(pa, pza, pb, pzb, words, backend) != pauli_count)
          return fail(8, "pauli_xor_popcount", words, static_cast<int>(backend));
        if (packed_popcount::xor_popcount_words(pd, pb, words, backend) != fused_count ||
            dst != expected)
          return fail(2, "xor_popcount", words, static_cast<int>(backend));
        if (packed_popcount::xor_popcount_words(pd, pd, words, backend) != 0 ||
            !canaries_intact(dst, a, offset, words))
          return fail(3, "xor_popcount alias", words, static_cast<int>(backend));
        // Capped contract, including the fused form that writes nothing.
        std::vector<int> caps = {0, 1, 7, count / 2 + 1, count, count + 1,
                                 std::numeric_limits<int>::max()};
        if (words <= 64U) {
          int prefix = 0;
          int prefix_or = 0;
          int prefix_pauli = 0;
          for (std::size_t i = 0; i < words; ++i) {
            prefix += bit_count(expected.data() + offset + i, 1U);
            prefix_or += bit_count(expected_or.data() + offset + i, 1U);
            prefix_pauli += bit_count(expected_pauli.data() + offset + i, 1U);
            for (int p : {prefix, prefix_or, prefix_pauli}) {
              if (p > 0) caps.push_back(p);
              caps.push_back(p + 1);
            }
          }
        }
        for (int cap : caps) {
          if (packed_popcount::popcount_words_capped(pa, words, cap, backend) !=
              capped_reference(pa, words, cap))
            return fail(4, "popcount_capped", words, cap);
          // Snapshot proves the read-only kernel leaves its input untouched.
          const auto before = a;  // NOLINT(performance-unnecessary-copy-initialization)
          if (packed_popcount::xor_popcount_words_capped(pa, pb, words, cap, backend) !=
                  capped_reference(expected.data() + offset, words, cap) ||
              a != before)
            return fail(5, "xor_popcount_capped", words, cap);
          if (packed_popcount::or_popcount_words_capped(pa, pb, words, cap, backend) !=
              capped_reference(expected_or.data() + offset, words, cap))
            return fail(9, "or_popcount_capped", words, cap);
          if (packed_popcount::pauli_xor_popcount_words_capped(pa, pza, pb, pzb, words, cap, backend) !=
              capped_reference(expected_pauli.data() + offset, words, cap))
            return fail(16, "pauli_xor_popcount_capped", words, cap);
        }
      }
    }
  }
  return 0;
}

#define CHECK_WORDS(owner)                                                                   \
  {                                                                                          \
    auto dst = a;                                                                            \
    owner::xor_words(dst.data() + 1, b.data() + 1, words);                                   \
    if (dst != expected) return fail(10, #owner " xor", words);                              \
    dst = b;                                                                                 \
    owner::xor_words_into(dst.data() + 1, a.data() + 1, dst.data() + 1, words);              \
    expected.front() = b.front();                                                            \
    expected.back() = b.back();                                                              \
    if (dst != expected) return fail(11, #owner " into", words);                             \
    expected.front() = a.front();                                                            \
    expected.back() = a.back();                                                              \
    auto other = a;                                                                          \
    dst = b;                                                                                 \
    owner::swap_words(dst.data() + 1, other.data() + 1, words);                              \
    if (!owner::equal_words(dst.data() + 1, a.data() + 1, words) ||                          \
        !owner::equal_words(other.data() + 1, b.data() + 1, words))                          \
      return fail(12, #owner " swap", words);                                                \
    owner::swap_words(dst.data() + 1, dst.data() + 1, words);                                \
    if (!owner::equal_words(dst.data() + 1, a.data() + 1, words))                            \
      return fail(13, #owner " self swap", words);                                           \
    if (words) {                                                                             \
      dst[words] ^= 1;                                                                       \
      if (owner::equal_words(dst.data() + 1, a.data() + 1, words))                           \
        return fail(14, #owner " equal", words);                                             \
    }                                                                                        \
    owner::zero_words(dst.data() + 1, words);                                                \
    if (std::any_of(dst.begin() + 1, dst.end() - 1, [](auto v) { return v != 0; }) ||        \
        dst.front() != b.front() || dst.back() != b.back())                                  \
      return fail(15, #owner " zero", words);                                                \
    if (owner::dot_parity_words(a.data() + 1, b.data() + 1, words) != want_dot_parity)       \
      return fail(64, #owner " dot_parity", words);                                          \
  }

int check_words(std::mt19937_64 &rng, std::size_t words) {
  for (int pattern = 0; pattern < 3; ++pattern) {
    std::vector<std::uint64_t> a(words + 2), b(words + 2);
    for (auto &v : a) v = pattern == 0 ? ~0ULL : pattern == 1 ? 0ULL : rng();
    for (auto &v : b) v = rng();
    std::vector<std::uint64_t> expected = a;
    int want_dot_parity = 0;
    for (std::size_t i = 1; i <= words; ++i) {
      expected[i] ^= b[i];
      const std::uint64_t prod = a[i] & b[i];
      want_dot_parity ^= (bit_count(&prod, 1U) & 1);
    }
    CHECK_WORDS(packed_words::scalar)
    CHECK_WORDS(packed_words)
#if defined(AUTKIT_SIMD_NEON)
    CHECK_WORDS(packed_words::neon)
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    if (autkit_simd::cpu_has_avx2()) {
      CHECK_WORDS(packed_words::avx2)
    }
#endif
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
    if (autkit_simd::cpu_has_avx512_bwvl()) {
      CHECK_WORDS(packed_words::avx512)
    }
#endif
  }
  return 0;
}

int check_byte_packing(std::mt19937_64 &rng) {
  using byte_pack::Backend;
  using byte_pack::BinaryBytePolicy;
  const Backend backends[] = {Backend::Auto, Backend::Scalar, Backend::Neon,
                              Backend::Avx2, Backend::Avx512};
  for (Backend backend : backends) {
    if (!byte_pack::backend_available(backend)) {
      bool threw = false;
      std::uint8_t byte = 1U;
      std::uint64_t word = 0ULL;
      try {
        byte_pack::pack_byte_row(&byte, 1U, 1U, &word,
                                 BinaryBytePolicy::RequireZeroOrOne, backend);
      } catch (const std::runtime_error &) {
        threw = true;
      }
      if (!threw) {
        return fail(16, "unavailable byte_pack backend did not throw", 1U,
                    static_cast<int>(backend));
      }
      continue;
    }
    for (std::size_t cols = 0U; cols <= 260U; ++cols) {
      for (std::size_t byte_off : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
        std::vector<std::uint8_t> src(cols + byte_off + 8U, 0x5AU);
        for (std::size_t c = 0U; c < cols; ++c) {
          src[byte_off + c] = static_cast<std::uint8_t>(rng() & 1ULL);
        }
        if (byte_pack::has_nonbinary_byte(src.data() + byte_off, cols, backend)) {
          return fail(17, "false nonbinary byte", cols, static_cast<int>(backend));
        }
        const std::size_t words = byte_pack::packed_word_count(cols);
        std::vector<std::uint64_t> packed(words + 2U, ~0ULL);
        byte_pack::pack_byte_row(src.data() + byte_off, cols, cols,
                                 packed.data() + 1U,
                                 BinaryBytePolicy::RequireZeroOrOne, backend);
        if (packed.front() != ~0ULL || packed.back() != ~0ULL) {
          return fail(18, "pack_byte_row canary clobbered", cols,
                      static_cast<int>(backend));
        }
        std::vector<std::uint8_t> roundtrip(cols + byte_off + 8U, 0xA5U);
        byte_pack::unpack_row(packed.data() + 1U, cols,
                              roundtrip.data() + byte_off, backend);
        for (std::size_t i = 0U; i < roundtrip.size(); ++i) {
          const std::uint8_t want =
              (i >= byte_off && i < byte_off + cols) ? src[i] : 0xA5U;
          if (roundtrip[i] != want) {
            return fail(19, "unpack_row mismatch or canary clobbered", cols,
                        static_cast<int>(backend));
          }
        }
      }
    }
    for (std::size_t pos :
         {0U, 7U, 8U, 15U, 16U, 31U, 32U, 63U, 64U, 127U, 128U, 129U}) {
      std::vector<std::uint8_t> bad(135U, 1U);
      bad[pos] = static_cast<std::uint8_t>((pos & 1U) != 0U ? 2U : 0x80U);
      if (!byte_pack::has_nonbinary_byte(bad.data(), bad.size(), backend)) {
        return fail(23, "missed nonbinary byte", pos, static_cast<int>(backend));
      }
    }
  }
  return 0;
}

int check_block_support(std::mt19937_64 &rng) {
  using packed_block_support::Backend;
  for (int tb : {2, 3, 4, 5}) {
    for (std::size_t nB : {1, 2, 63, 64, 65, 127, 128, 129, 144, 191, 192, 193, 200,
                           255, 256, 257, 288, 320, 383, 384, 385, 448, 512, 520, 576, 1000,
                           1024, 1025, 2048, 2112}) {
      const std::size_t ncols = nB * static_cast<std::size_t>(tb);
      const std::size_t words = (ncols + 63U) / 64U;
      for (int pattern = 0; pattern < 4; ++pattern) {
        for (std::size_t offset : {std::size_t{0}, std::size_t{1}}) {
          std::vector<std::uint64_t> a(words + 2), b(words + 2), x(words + 2);
          for (auto &v : a) v = pattern == 0 ? ~0ULL : pattern == 1 ? 0ULL : rng();
          // pattern 3: sparse rows so uncapped sums cross several words.
          for (auto &v : b) v = pattern == 3 ? (rng() & rng() & rng()) : rng();
          if (pattern == 3) for (auto &v : a) v = rng() & rng() & rng();
          for (std::size_t i = 0; i < words + 2; ++i) x[i] = a[i] ^ b[i];
          const packed_block_support::Geometry g(ncols, tb);
          const int full = support_reference(x.data() + offset, nB, tb,
                                             std::numeric_limits<int>::max());
          const int caps[] = {0, 1, 7, full / 2 + 1, full, full + 1,
                              std::numeric_limits<int>::max()};
          for (int cap : caps) {
            const int want = support_reference(x.data() + offset, nB, tb, cap);
            const int want_row = support_reference(a.data() + offset, nB, tb, cap);
            for (Backend backend :
                 {Backend::Auto, Backend::Scalar, Backend::Neon, Backend::Avx2,
                  Backend::Avx512}) {
              if (!packed_block_support::backend_available(backend)) {
                bool threw = false;
                try {
                  (void)packed_block_support::support_weight_capped(
                      a.data() + offset, nullptr, g, cap, backend);
                } catch (const std::runtime_error &) {
                  threw = true;
                }
                if (!threw)
                  return fail(24, "unavailable block backend did not throw", nB,
                              static_cast<int>(backend));
                continue;
              }
              const auto before_a = a;
              const auto before_b = b;
              if (packed_block_support::support_weight_capped(
                      a.data() + offset, b.data() + offset, g, cap, backend) != want ||
                  a != before_a || b != before_b)
                return fail(20, "xor block support", nB, tb * 1000 + cap % 1000);
              if (packed_block_support::support_weight_capped(
                      a.data() + offset, nullptr, g, cap, backend) != want_row)
                return fail(21, "block support", nB, tb * 1000 + cap % 1000);
            }
          }
          int hamming = 0;
          for (std::size_t bit = 0; bit < ncols; ++bit)
            hamming += get_bit(a.data() + offset, bit) ? 1 : 0;
          const int want_sup = support_reference(a.data() + offset, nB, tb,
                                                 std::numeric_limits<int>::max());
          for (Backend backend :
               {Backend::Auto, Backend::Scalar, Backend::Neon, Backend::Avx2,
                Backend::Avx512}) {
            if (!packed_block_support::backend_available(backend)) {
              bool threw = false;
              try {
                (void)packed_block_support::hamming_and_support(
                    a.data() + offset, ncols, tb, backend);
              } catch (const std::runtime_error &) {
                threw = true;
              }
              if (!threw)
                return fail(25, "unavailable hamming_and_support backend", nB,
                            static_cast<int>(backend));
              continue;
            }
            const auto both = packed_block_support::hamming_and_support(
                a.data() + offset, ncols, tb, backend);
            if (both.hamming != hamming || both.block_support != want_sup)
              return fail(22, "hamming_and_support", nB,
                          tb * 100 + static_cast<int>(backend));
            // The overload for a layout built once runs the same kernel.
            const auto on_layout = packed_block_support::hamming_and_support(
                a.data() + offset, packed_block_support::Geometry(ncols, tb), backend);
            if (on_layout.hamming != hamming || on_layout.block_support != want_sup)
              return fail(35, "hamming_and_support on a layout", nB,
                          tb * 100 + static_cast<int>(backend));
          }
          // Auto takes a vector kernel once the layout has a whole vector step.
          const packed_block_support::Geometry layout(ncols, tb);
          const Backend chosen =
              packed_block_support::resolve_hamming_backend(layout, Backend::Auto);
#if defined(AUTKIT_SIMD_NEON) && defined(__aarch64__)
          const Backend expected =
              layout.vector_end >= packed_block_support::kNeonMinHammingVectorWords
                  ? Backend::Neon
                  : Backend::Scalar;
#else
          Backend expected = Backend::Scalar;
          if (layout.vector_end >= packed_block_support::kAvx2MinHammingVectorWords &&
              packed_block_support::backend_available(Backend::Avx2))
            expected = Backend::Avx2;
          if (layout.vector_end >= packed_block_support::kAvx512MinHammingVectorWords &&
              packed_block_support::backend_available(Backend::Avx512))
            expected = Backend::Avx512;
#endif
          if (chosen != expected)
            return fail(36, "hamming_and_support dispatch", nB,
                        tb * 100 + static_cast<int>(chosen));
        }
      }
    }
  }
  return 0;
}

// Exercise multi-thousand-word block-support accumulator chunk boundaries (1024 and 4096 support words)
// on both aligned (64-bit multiple) and shifted (non-multiple) block layouts, including all-ones rows.
int check_block_support_large_folds(std::mt19937_64 &rng) {
  using packed_block_support::Backend;
  for (int tb : {2, 3}) {
    for (std::size_t nB : {std::size_t{65472}, std::size_t{65536}, std::size_t{65537},
                           std::size_t{262080}, std::size_t{262144}, std::size_t{262145}}) {
      const std::size_t ncols = nB * static_cast<std::size_t>(tb);
      const std::size_t words = (ncols + 63U) / 64U;
      const packed_block_support::Geometry g(ncols, tb);
      for (int all_ones : {1, 0}) {
        std::vector<std::uint64_t> row(words);
        for (auto &w : row) w = all_ones ? ~0ULL : rng();
        const int want_sup = all_ones
                                 ? static_cast<int>(nB)
                                 : packed_block_support::support_weight_capped(
                                       row.data(), nullptr, g, std::numeric_limits<int>::max(), Backend::Scalar);
        const auto want_hs = packed_block_support::hamming_and_support(row.data(), g, Backend::Scalar);
        for (Backend backend : {Backend::Auto, Backend::Neon, Backend::Avx2, Backend::Avx512}) {
          if (!packed_block_support::backend_available(backend)) continue;
          if (packed_block_support::support_weight_capped(
                  row.data(), nullptr, g, std::numeric_limits<int>::max(), backend) != want_sup) {
            return fail(61, "large-fold block support", nB, tb * 10 + static_cast<int>(backend));
          }
          const auto got_hs = packed_block_support::hamming_and_support(row.data(), g, backend);
          if (got_hs.hamming != want_hs.hamming || got_hs.block_support != want_hs.block_support) {
            return fail(62, "large-fold hamming_and_support", nB, tb * 10 + static_cast<int>(backend));
          }
        }
      }
    }
  }
  return 0;
}

// Boundary checks for `ncols % 64 == 0` and shifted block starts:
// exact-size vectors (zero trailing padding under ASan) plus ~0ULL trailing
// canary words to detect any out-of-bounds read or high-bit shift pollution.
int check_block_support_exact_bounds(std::mt19937_64 &rng) {
  using packed_block_support::Backend;
  for (int tb : {2, 3, 4}) {
    for (std::size_t nB : {std::size_t{16}, std::size_t{32}, std::size_t{48},
                           std::size_t{64}, std::size_t{80}, std::size_t{96},
                           std::size_t{112}, std::size_t{128}, std::size_t{160},
                           std::size_t{192}, std::size_t{224}, std::size_t{256},
                           std::size_t{272}, std::size_t{288}, std::size_t{320},
                           std::size_t{352}, std::size_t{384}, std::size_t{512},
                           std::size_t{544}, std::size_t{576}}) {
      const std::size_t ncols = nB * static_cast<std::size_t>(tb);
      const std::size_t words = (ncols + 63U) / 64U;
      const packed_block_support::Geometry g(ncols, tb);
      for (int rep = 0; rep < 6; ++rep) {
        std::vector<std::uint64_t> exact_a(words), exact_b(words), exact_x(words);
        for (std::size_t w = 0; w < words; ++w) {
          exact_a[w] = rep == 0 ? 0ULL : (rep == 1 ? ~0ULL : rng());
          exact_b[w] = rng();
          exact_x[w] = exact_a[w] ^ exact_b[w];
        }
        std::vector<std::uint64_t> canary_a(words + 8U, ~0ULL);
        std::vector<std::uint64_t> canary_b(words + 8U, ~0ULL);
        std::copy(exact_a.begin(), exact_a.end(), canary_a.begin());
        std::copy(exact_b.begin(), exact_b.end(), canary_b.begin());
        // Make canary xor evaluate to ~0ULL too: ~0ULL ^ 0ULL == ~0ULL.
        for (std::size_t w = words; w < words + 8U; ++w) canary_b[w] = 0ULL;

        const int want_row = support_reference(exact_a.data(), nB, tb,
                                               std::numeric_limits<int>::max());
        const int want_xor = support_reference(exact_x.data(), nB, tb,
                                               std::numeric_limits<int>::max());
        int want_ham = 0;
        for (std::size_t bit = 0; bit < ncols; ++bit) {
          want_ham += get_bit(exact_a.data(), bit) ? 1 : 0;
        }
        for (Backend backend :
             {Backend::Auto, Backend::Scalar, Backend::Neon, Backend::Avx2,
              Backend::Avx512}) {
          if (!packed_block_support::backend_available(backend)) continue;
          if (packed_block_support::support_weight_capped(
                  exact_a.data(), nullptr, g, std::numeric_limits<int>::max(),
                  backend) != want_row)
            return fail(26, "exact-bounds block support", nB, tb);
          if (packed_block_support::support_weight_capped(
                  canary_a.data(), nullptr, g, std::numeric_limits<int>::max(),
                  backend) != want_row)
            return fail(27, "canary block support", nB, tb);
          if (packed_block_support::support_weight_capped(
                  exact_a.data(), exact_b.data(), g,
                  std::numeric_limits<int>::max(), backend) != want_xor)
            return fail(28, "exact-bounds xor block support", nB, tb);
          if (packed_block_support::support_weight_capped(
                  canary_a.data(), canary_b.data(), g,
                  std::numeric_limits<int>::max(), backend) != want_xor)
            return fail(29, "canary xor block support", nB, tb);
          const auto hs_exact = packed_block_support::hamming_and_support(
              exact_a.data(), ncols, tb, backend);
          const auto hs_canary = packed_block_support::hamming_and_support(
              canary_a.data(), ncols, tb, backend);
          if (hs_exact.hamming != want_ham || hs_exact.block_support != want_row ||
              hs_canary.hamming != want_ham || hs_canary.block_support != want_row)
            return fail(33, "exact/canary hamming_and_support", nB, tb);
        }
      }
    }
  }
  return 0;
}

template <std::size_t Width>
int check_bz_leaf_scan_width(std::mt19937_64 &rng) {
  for (std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{3},
                            std::size_t{4}, std::size_t{7}, std::size_t{8},
                            std::size_t{9}, std::size_t{15}, std::size_t{16},
                            std::size_t{17}, std::size_t{63}, std::size_t{64},
                            std::size_t{65}, std::size_t{131}}) {
    std::vector<std::uint64_t> acc(Width);
    for (auto &w : acc) w = rng();
    std::vector<std::uint64_t> rows(count * Width);
    for (auto &w : rows) w = rng();
    if (count >= 3U) {
      // Inject near-zero XOR rows so tight caps find hits in both vector and tail lanes.
      for (std::size_t idx : {std::size_t{0}, count / 2U, count - 1U}) {
        for (std::size_t w = 0U; w < Width; ++w) {
          rows[idx * Width + w] = acc[w] ^ (1ULL << ((idx + w) & 63U));
        }
      }
    }
    const int caps[] = {0, 1, 2, static_cast<int>(Width) + 1,
                        static_cast<int>(Width * 32U),
                        static_cast<int>(Width * 64U) + 1};
    for (int cap : caps) {
      std::vector<std::size_t> expected;
      if (cap > 0) {
        for (std::size_t i = 0; i < count; ++i) {
          int wsum = 0;
          for (std::size_t w = 0; w < Width; ++w) {
            std::uint64_t x = acc[w] ^ rows[i * Width + w];
            wsum += bit_count(&x, 1U);
          }
          if (wsum < cap) expected.push_back(i);
        }
      }
      for (auto backend : kCountBackends) {
        if (!packed_popcount::backend_available(backend)) continue;
        std::vector<std::size_t> got;
        packed_popcount::for_each_xor_popcount_below_cap<Width>(
            acc.data(), rows.data(), count, cap,
            [&](std::size_t hit) { got.push_back(hit); }, backend);
        if (got != expected) {
          return fail(34, "for_each_xor_popcount_below_cap", Width, cap);
        }
      }
    }
  }
  return 0;
}

template <std::size_t HalfWidth>
int check_pauli_leaf_scan_width(std::mt19937_64 &rng) {
  constexpr std::size_t kStride = 2U * HalfWidth;
  for (std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{3},
                            std::size_t{4}, std::size_t{7}, std::size_t{8},
                            std::size_t{9}, std::size_t{15}, std::size_t{16},
                            std::size_t{17}, std::size_t{65}}) {
    std::vector<std::uint64_t> acc(kStride);
    for (auto &w : acc) w = rng();
    std::vector<std::uint64_t> rows(count * kStride);
    for (auto &w : rows) w = rng();
    if (count >= 3U) {
      for (std::size_t idx : {std::size_t{0}, count / 2U, count - 1U}) {
        for (std::size_t w = 0U; w < HalfWidth; ++w) {
          rows[idx * kStride + w] = acc[w] ^ (1ULL << ((idx + w) & 63U));
          rows[idx * kStride + HalfWidth + w] = acc[HalfWidth + w];
        }
      }
    }
    const int caps[] = {0, 1, 2, static_cast<int>(HalfWidth) + 1,
                        static_cast<int>(HalfWidth * 48U),
                        static_cast<int>(HalfWidth * 64U) + 1};
    for (int cap : caps) {
      std::vector<std::size_t> expected;
      if (cap > 0) {
        for (std::size_t i = 0; i < count; ++i) {
          int wsum = 0;
          for (std::size_t w = 0; w < HalfWidth; ++w) {
            std::uint64_t x = (acc[w] ^ rows[i * kStride + w]) |
                              (acc[HalfWidth + w] ^ rows[i * kStride + HalfWidth + w]);
            wsum += bit_count(&x, 1U);
          }
          if (wsum < cap) expected.push_back(i);
        }
      }
      for (auto backend : kCountBackends) {
        if (!packed_popcount::backend_available(backend)) continue;
        std::vector<std::size_t> got;
        packed_popcount::for_each_pauli_xor_popcount_below_cap<HalfWidth>(
            acc.data(), rows.data(), count, cap,
            [&](std::size_t hit) { got.push_back(hit); }, backend);
        if (got != expected) {
          return fail(37, "for_each_pauli_xor_popcount_below_cap", HalfWidth, cap);
        }
      }
    }
  }
  return 0;
}

template <std::size_t Width, bool Pauli>
int check_weight_histogram_width(std::mt19937_64 &rng) {
  constexpr std::size_t kStride = Pauli ? 2U * Width : Width;
  constexpr std::size_t kHistStride = 64U * Width + 32U;
  for (std::size_t entries : {std::size_t{0}, std::size_t{3}, std::size_t{4},
                              std::size_t{7}, std::size_t{8}, std::size_t{9},
                              std::size_t{33}}) {
    std::vector<std::uint64_t> acc(kStride);
    for (auto &w : acc) w = rng();
    std::vector<std::uint64_t> table(entries * kStride);
    for (auto &w : table) w = rng();
    std::vector<std::uint8_t> message(entries);
    for (std::size_t i = 0; i < entries; ++i) {
      message[i] = static_cast<std::uint8_t>(i & 7U);
    }
    // Exercise both nonzero base and an exact weight-0 entry (counted in hist[0], excluded from on_collect).
    for (int base : {0, 3}) {
      if (base == 0 && entries > 0U) {
        std::copy(acc.begin(), acc.end(), table.begin());
        message[0] = 0U;
      }
      for (bool do_collect : {false, true}) {
        const int collect_weight = static_cast<int>(32U * Width) + 4;
        std::vector<std::uint64_t> exp_hist(4U * kHistStride, 0U);
        std::vector<std::pair<std::size_t, int>> exp_collect;
        for (std::size_t e = 0U; e < entries; ++e) {
          int w = Pauli ? 0 : base + static_cast<int>(message[e]);
          for (std::size_t word = 0U; word < Width; ++word) {
            const std::uint64_t x =
                Pauli ? ((acc[word] ^ table[e * kStride + word]) |
                         (acc[Width + word] ^ table[e * kStride + Width + word]))
                      : (acc[word] ^ table[e * kStride + word]);
            w += bit_count(&x, 1U);
          }
          ++exp_hist[(e & 3U) * kHistStride + static_cast<std::size_t>(w)];
          if (do_collect && w <= collect_weight && w > 0) {
            exp_collect.emplace_back(e, w);
          }
        }
        for (packed_popcount::Backend backend :
             {packed_popcount::Backend::Auto, packed_popcount::Backend::Scalar,
              packed_popcount::Backend::Avx2, packed_popcount::Backend::Avx512}) {
          if (backend != packed_popcount::Backend::Auto &&
              !packed_popcount::backend_available(backend)) {
            continue;
          }
          std::vector<std::uint64_t> got_hist(4U * kHistStride, 0U);
          std::vector<std::pair<std::size_t, int>> got_collect;
          const std::size_t done =
              packed_popcount::accumulate_weight_histogram_x86<Width, Pauli>(
                  acc.data(), table.data(), message.data(), entries, base,
                  got_hist.data(), kHistStride, collect_weight, do_collect,
                  [&](std::size_t at, int w) { got_collect.emplace_back(at, w); },
                  backend);
          for (std::size_t e = done; e < entries; ++e) {
            int w = Pauli ? 0 : base + static_cast<int>(message[e]);
            for (std::size_t word = 0U; word < Width; ++word) {
              const std::uint64_t x =
                  Pauli ? ((acc[word] ^ table[e * kStride + word]) |
                           (acc[Width + word] ^ table[e * kStride + Width + word]))
                        : (acc[word] ^ table[e * kStride + word]);
              w += bit_count(&x, 1U);
            }
            ++got_hist[(e & 3U) * kHistStride + static_cast<std::size_t>(w)];
            if (do_collect && w <= collect_weight && w > 0) {
              got_collect.emplace_back(e, w);
            }
          }
          if (got_hist != exp_hist || got_collect != exp_collect) {
            return fail(38, "accumulate_weight_histogram_x86", Width,
                        Pauli ? 1 : 0);
          }
        }
      }
    }
  }
  return 0;
}

int check_bz_leaf_scan(std::mt19937_64 &rng) {
  if (const int rc = check_bz_leaf_scan_width<1U>(rng)) return rc;
  if (const int rc = check_bz_leaf_scan_width<2U>(rng)) return rc;
  if (const int rc = check_bz_leaf_scan_width<3U>(rng)) return rc;
  if (const int rc = check_bz_leaf_scan_width<4U>(rng)) return rc;
  if (const int rc = check_bz_leaf_scan_width<5U>(rng)) return rc;
  if (const int rc = check_bz_leaf_scan_width<6U>(rng)) return rc;
  if (const int rc = check_bz_leaf_scan_width<7U>(rng)) return rc;
  if (const int rc = check_bz_leaf_scan_width<8U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<1U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<2U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<3U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<4U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<5U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<6U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<7U>(rng)) return rc;
  if (const int rc = check_pauli_leaf_scan_width<8U>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<1U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<2U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<3U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<4U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<5U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<6U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<7U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<8U, false>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<1U, true>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<2U, true>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<3U, true>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<4U, true>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<5U, true>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<6U, true>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<7U, true>(rng)) return rc;
  if (const int rc = check_weight_histogram_width<8U, true>(rng)) return rc;
  for (bool pauli : {false, true}) {
    for (std::size_t width : {std::size_t{9}, std::size_t{12}, std::size_t{16},
                              std::size_t{17}, std::size_t{25}}) {
      const std::size_t stride = pauli ? 2U * width : width;
      const std::size_t hist_stride = 64U * width + 32U;
      for (std::size_t entries : {std::size_t{0}, std::size_t{3}, std::size_t{4},
                                  std::size_t{7}, std::size_t{8}, std::size_t{19}}) {
        std::vector<std::uint64_t> acc(stride);
        for (auto &w : acc) w = rng();
        std::vector<std::uint64_t> table(entries * stride);
        for (auto &w : table) w = rng();
        std::vector<std::uint8_t> message(entries);
        for (std::size_t i = 0; i < entries; ++i) {
          message[i] = static_cast<std::uint8_t>(i & 7U);
        }
        if (entries > 0U) {
          std::copy(acc.begin(), acc.end(), table.begin());
          message[0] = 0U;
        }
        for (bool do_collect : {false, true}) {
          const int base = do_collect ? 0 : 3;
          const int collect_weight = static_cast<int>(32U * width) + 4;
          std::vector<std::uint64_t> exp_hist(4U * hist_stride, 0U);
          std::vector<std::pair<std::size_t, int>> exp_collect;
          for (std::size_t e = 0U; e < entries; ++e) {
            int w = pauli ? 0 : base + static_cast<int>(message[e]);
            for (std::size_t word = 0U; word < width; ++word) {
              const std::uint64_t x =
                  pauli ? ((acc[word] ^ table[e * stride + word]) |
                           (acc[width + word] ^ table[e * stride + width + word]))
                        : (acc[word] ^ table[e * stride + word]);
              w += bit_count(&x, 1U);
            }
            ++exp_hist[(e & 3U) * hist_stride + static_cast<std::size_t>(w)];
            if (do_collect && w <= collect_weight && w > 0) {
              exp_collect.emplace_back(e, w);
            }
          }
          for (packed_popcount::Backend backend :
               {packed_popcount::Backend::Auto, packed_popcount::Backend::Scalar,
                packed_popcount::Backend::Avx2, packed_popcount::Backend::Avx512}) {
            if (backend != packed_popcount::Backend::Auto &&
                !packed_popcount::backend_available(backend)) {
              continue;
            }
            std::vector<std::uint64_t> got_hist(4U * hist_stride, 0U);
            std::vector<std::pair<std::size_t, int>> got_collect;
            const std::size_t done =
                pauli ? packed_popcount::accumulate_weight_histogram_wide_x86<true>(
                            acc.data(), table.data(), message.data(), entries, width,
                            base, got_hist.data(), hist_stride, collect_weight, do_collect,
                            [&](std::size_t at, int w) { got_collect.emplace_back(at, w); },
                            backend)
                      : packed_popcount::accumulate_weight_histogram_wide_x86<false>(
                            acc.data(), table.data(), message.data(), entries, width,
                            base, got_hist.data(), hist_stride, collect_weight, do_collect,
                            [&](std::size_t at, int w) { got_collect.emplace_back(at, w); },
                            backend);
            for (std::size_t e = done; e < entries; ++e) {
              int w = pauli ? 0 : base + static_cast<int>(message[e]);
              for (std::size_t word = 0U; word < width; ++word) {
                const std::uint64_t x =
                    pauli ? ((acc[word] ^ table[e * stride + word]) |
                             (acc[width + word] ^ table[e * stride + width + word]))
                          : (acc[word] ^ table[e * stride + word]);
                w += bit_count(&x, 1U);
              }
              ++got_hist[(e & 3U) * hist_stride + static_cast<std::size_t>(w)];
              if (do_collect && w <= collect_weight && w > 0) {
                got_collect.emplace_back(e, w);
              }
            }
            if (got_hist != exp_hist || got_collect != exp_collect) {
              return fail(65, "accumulate_weight_histogram_wide_x86", width,
                          pauli ? 1 : 0);
            }
          }
        }
      }
    }
  }
  return 0;
}

int check_gf2_matmul(std::mt19937_64 &rng) {
  for (std::size_t inner : {std::size_t{1}, std::size_t{7}, std::size_t{8},
                            std::size_t{19}, std::size_t{63}, std::size_t{64},
                            std::size_t{65}, std::size_t{131}}) {
    for (std::size_t right_words : {std::size_t{1}, std::size_t{2}, std::size_t{5},
                                    std::size_t{8}, std::size_t{17}, std::size_t{67}}) {
      const std::size_t rows = 13U;
      const std::size_t left_words = (inner + 63U) / 64U;
      std::vector<std::uint64_t> left(rows * left_words);
      std::vector<std::uint64_t> right(inner * right_words);
      for (auto &w : left) w = rng();
      for (auto &w : right) w = rng();
      // Deliberately leave dirty high bits in `left` past `inner` to verify masking.
      std::vector<std::uint64_t> expected(rows * right_words, 0ULL);
      for (std::size_t i = 0U; i < rows; ++i) {
        for (std::size_t k = 0U; k < inner; ++k) {
          if (get_bit(left.data() + i * left_words, k)) {
            for (std::size_t w = 0U; w < right_words; ++w) {
              expected[i * right_words + w] ^= right[k * right_words + w];
            }
          }
        }
      }
      std::vector<std::uint64_t> got(rows * right_words, ~0ULL);
      gf2_matmul::matmul_packed(left.data(), rows, inner, left_words,
                                right.data(), right_words, got.data(), 1);
      if (got != expected) {
        return fail(66, "gf2_matmul::matmul_packed", right_words,
                    static_cast<int>(inner));
      }
    }
  }
  return 0;
}

// The low-weight search metric over every tb=2/3 coordinate count up to 385:
// block support, and Hamming weight at tb=1.
int check_metric_weight(std::mt19937_64 &rng) {
  for (int tb : {2, 3}) {
    for (std::size_t nB = 1U; nB <= 385U; ++nB) {
      const std::size_t ncols = nB * static_cast<std::size_t>(tb);
      const std::size_t words = (ncols + 63U) / 64U;
      for (int repeat = 0; repeat < 9; ++repeat) {
        std::vector<std::uint64_t> row(words);
        for (auto &word : row) word = rng();
        const int want = support_reference(row.data(), nB, tb, std::numeric_limits<int>::max());
        if (low_weight::block_support_weight(row.data(), ncols, tb) != want)
          return fail(30, "block_support_weight", nB, tb);
        if (low_weight::metric_weight(row.data(), words, ncols, tb) != want)
          return fail(31, "metric_weight", nB, tb);
        if (low_weight::metric_weight(row.data(), words, ncols, 1) != bit_count(row.data(), words))
          return fail(32, "metric_weight tb=1", nB, tb);
      }
    }
  }
  return 0;
}

// One-pivot-at-a-time reference elimination: per column, the first row at or
// below the pivot row (starting at `start_row`) holding the bit is swapped up
// and XORed into every other row holding it.
template <class Order>
std::size_t reference_eliminate(std::vector<std::uint64_t> &a, std::size_t nrows, std::size_t words,
                                std::size_t ncols, const Order &order, std::vector<long long> &pivots,
                                std::size_t start_row = 0U) {
  std::size_t r = start_row;
  for (std::size_t k = 0; k < order.size() && r < nrows; ++k) {
    const long long column = order[k];
    if (column < 0 || static_cast<std::size_t>(column) >= ncols) continue;
    const std::size_t word = static_cast<std::size_t>(column) >> 6U;
    const std::uint64_t mask = 1ULL << (static_cast<std::size_t>(column) & 63U);
    std::size_t pivot = r;
    while (pivot < nrows && (a[pivot * words + word] & mask) == 0ULL) ++pivot;
    if (pivot == nrows) continue;
    for (std::size_t w = 0; w < words; ++w) std::swap(a[pivot * words + w], a[r * words + w]);
    for (std::size_t i = 0; i < nrows; ++i) {
      if (i != r && (a[i * words + word] & mask) != 0ULL) {
        for (std::size_t w = 0; w < words; ++w) a[i * words + w] ^= a[r * words + w];
      }
    }
    pivots.push_back(column);
    ++r;
  }
  return r;
}

// Rank, pivot order and every row (pivot or not) must match the reference,
// in natural and permuted orders, with dependent rows, out-of-range column
// entries and both row containers.
int check_rref(std::mt19937_64 &rng) {
  for (int t = 0; t < 600; ++t) {
    const std::size_t nrows = 1 + rng() % 200;
    const std::size_t ncols = 1 + rng() % 700;
    const std::size_t words = (ncols + 63) / 64;
    const double density = (t % 3 == 0) ? 0.5 : (t % 3 == 1 ? 0.02 : 0.1);
    std::bernoulli_distribution bit(density);
    std::vector<std::uint64_t> a(nrows * words, 0ULL);
    for (std::size_t i = 0; i < nrows; ++i)
      for (std::size_t c = 0; c < ncols; ++c)
        if (bit(rng)) a[i * words + (c >> 6U)] |= 1ULL << (c & 63U);
    if (t % 5 == 0 && nrows > 2) {
      for (std::size_t w = 0; w < words; ++w) {
        a[words + w] = a[w];
        a[2 * words + w] = a[w] ^ a[words + w];
      }
    }
    std::vector<int> perm(ncols);
    std::iota(perm.begin(), perm.end(), 0);
    if (t % 2 == 1) std::shuffle(perm.begin(), perm.end(), rng);
    if (t % 7 == 0) {
      perm.push_back(-3);
      perm.push_back(static_cast<int>(ncols) + 5);
    }
    std::vector<std::uint64_t> expected = a;
    std::vector<long long> expected_pivots;
    const gf2_rref::PermutedOrder<std::vector<int>> permuted{perm};
    const gf2_rref::NaturalOrder natural{ncols};
    const bool use_perm = t % 2 == 1 || t % 7 == 0;
    const std::size_t expected_rank =
        use_perm ? reference_eliminate(expected, nrows, words, ncols, permuted, expected_pivots)
                 : reference_eliminate(expected, nrows, words, ncols, natural, expected_pivots);
    std::vector<std::uint64_t> slab = a;
    std::vector<long long> slab_pivots;
    const gf2_rref::SlabRows slab_rows{slab.data(), words};
    auto on_slab = [&](long long c) { slab_pivots.push_back(c); };
    const std::size_t slab_rank =
        use_perm ? gf2_rref::eliminate(slab_rows, nrows, words, ncols, permuted, on_slab)
                 : gf2_rref::eliminate(slab_rows, nrows, words, ncols, natural, on_slab);
    if (slab_rank != expected_rank || slab_pivots != expected_pivots || slab != expected) {
      return fail(40, "four-russians rref (slab)", words, t);
    }
    std::vector<std::vector<std::uint64_t>> separate(nrows);
    for (std::size_t i = 0; i < nrows; ++i) separate[i].assign(a.begin() + i * words, a.begin() + (i + 1) * words);
    const VectorRows<std::vector<std::uint64_t>> vector_rows{&separate};
    const std::size_t vector_rank = use_perm ? gf2_rref::eliminate(vector_rows, nrows, words, ncols, permuted)
                                             : gf2_rref::eliminate(vector_rows, nrows, words, ncols, natural);
    for (std::size_t i = 0; i < nrows; ++i) {
      if (!std::equal(separate[i].begin(), separate[i].end(), expected.begin() + i * words)) {
        return fail(41, "four-russians rref (vector rows)", words, t);
      }
    }
    if (vector_rank != expected_rank) return fail(42, "four-russians rref rank", words, t);

    // A later pivot start row: rows above it are cleared but never pivots.
    const std::size_t start_row = static_cast<std::size_t>(rng() % (nrows + 2U));
    std::vector<std::uint64_t> started_expected = a;
    std::vector<long long> started_expected_pivots;
    const std::size_t started_expected_rank =
        use_perm ? reference_eliminate(started_expected, nrows, words, ncols, permuted, started_expected_pivots,
                                       start_row)
                 : reference_eliminate(started_expected, nrows, words, ncols, natural, started_expected_pivots,
                                       start_row);
    std::vector<std::uint64_t> started = a;
    std::vector<long long> started_pivots;
    auto on_started = [&](long long c) { started_pivots.push_back(c); };
    const gf2_rref::SlabRows started_rows{started.data(), words};
    const std::size_t started_rank =
        use_perm ? gf2_rref::eliminate(started_rows, nrows, words, ncols, permuted, start_row, on_started,
                                       gf2_rref::NeverStop{})
                 : gf2_rref::eliminate(started_rows, nrows, words, ncols, natural, start_row, on_started,
                                       gf2_rref::NeverStop{});
    if (started_rank != started_expected_rank || started_pivots != started_expected_pivots ||
        started != started_expected) {
      return fail(43, "four-russians rref (start row)", words, t);
    }

    // A stop predicate that fires at once leaves the rows untouched.
    std::vector<std::uint64_t> stopped = a;
    const std::size_t stopped_rank = gf2_rref::eliminate(gf2_rref::SlabRows{stopped.data(), words}, nrows, words,
                                                         ncols, natural, 0U, [](long long) {}, [](std::size_t) { return true; });
    if (stopped_rank != 0U || stopped != a) {
      return fail(44, "four-russians rref (stop)", words, t);
    }
  }
  return 0;
}

}  // namespace

// Tripled [X|Z|X+Z] rows: half the bit count equals block support, uncapped and under the capped contract, and for
// the XOR of two rows through a tripled MetricLayout.
int check_tripled_weight(std::mt19937_64 &rng) {
  const auto tripled_row = [&](std::size_t nB) {
    std::vector<std::uint64_t> row((3U * nB + 63U) / 64U);
    for (std::size_t q = 0; q < nB; ++q) {
      const unsigned pauli = static_cast<unsigned>(rng() % 4U);  // 0 I, 1 X, 2 Z, 3 Y
      for (std::size_t block = 0; block < 3U; ++block) {
        const bool bit = block == 0U ? (pauli & 1U) : block == 1U ? (pauli & 2U) : (pauli == 1U || pauli == 2U);
        if (bit) row[(q + block * nB) >> 6U] |= 1ULL << ((q + block * nB) & 63U);
      }
    }
    return row;
  };
  for (std::size_t nB = 1U; nB <= 385U; ++nB) {
    const std::size_t ncols = 3U * nB;
    const std::size_t words = (ncols + 63U) / 64U;
    const low_weight::MetricLayout layout(words, ncols, 3, true);
    for (int repeat = 0; repeat < 9; ++repeat) {
      const std::vector<std::uint64_t> a = tripled_row(nB);
      const std::vector<std::uint64_t> b = tripled_row(nB);
      std::vector<std::uint64_t> sum(words);
      for (std::size_t w = 0; w < words; ++w) sum[w] = a[w] ^ b[w];
      const int want = support_reference(a.data(), nB, 3, std::numeric_limits<int>::max());
      const int want_sum = support_reference(sum.data(), nB, 3, std::numeric_limits<int>::max());
      if (low_weight::tripled_weight_capped(a.data(), words, std::numeric_limits<int>::max()) != want)
        return fail(50, "tripled_weight_capped", nB, 3);
      if (low_weight::metric_weight(a.data(), words, ncols, 3, true) != want)
        return fail(51, "metric_weight tripled", nB, 3);
      for (const int cap : {1, want / 2 + 1, want, want + 1}) {
        if (cap < 1) continue;
        const int got = low_weight::tripled_weight_capped(a.data(), words, cap);
        if (want < cap ? got != want : got < cap) return fail(52, "tripled_weight_capped cap", nB, 3);
        const int got_sum = low_weight::metric_weight_xor_capped(a.data(), b.data(), layout, cap);
        if (want_sum < cap ? got_sum != want_sum : got_sum < cap) return fail(53, "tripled xor capped", nB, 3);
      }
    }
  }
  return 0;
}

int check_tripled_lift_project(std::mt19937_64 &rng) {
  {
    low_weight::Matrix odd(2U, 1U);
    bool threw = false;
    try {
      (void)low_weight::tripled_lift_matrix(odd, 1U);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (!threw) return fail(54, "tripled_lift_matrix odd ncols", 1U, 0);
  }
  for (std::size_t q : {std::size_t{1}, std::size_t{7}, std::size_t{21}, std::size_t{22},
                        std::size_t{63}, std::size_t{64}, std::size_t{65},
                        std::size_t{128}, std::size_t{130}}) {
    const std::size_t ncols = 2U * q;
    const low_weight::Matrix empty_lift = low_weight::tripled_lift_matrix(low_weight::Matrix(0U, ncols), ncols);
    if (empty_lift.rows != 0U || empty_lift.cols != 3U * q) {
      return fail(55, "tripled_lift_matrix empty rows", q, 0);
    }
    low_weight::Matrix mat(11U, ncols);
    for (std::size_t r = 0U; r < mat.rows; ++r) {
      std::uint64_t *row = mat.row(r);
      for (std::size_t w = 0U; w < mat.words; ++w) row[w] = rng();
      const std::uint64_t tail_mask = ncols % 64U == 0U ? ~0ULL : ((1ULL << (ncols % 64U)) - 1ULL);
      // Leave dirty tail bits in the input row to ensure lift/project mask them cleanly.
      const low_weight::Matrix lifted = low_weight::tripled_lift_matrix(mat, ncols);
      if (lifted.rows != mat.rows || lifted.cols != 3U * q) {
        return fail(56, "tripled_lift_matrix shape", q, static_cast<int>(r));
      }
      for (std::size_t bit = 0U; bit < q; ++bit) {
        const bool xb = get_bit(mat.row(r), bit);
        const bool zb = get_bit(mat.row(r), q + bit);
        if (get_bit(lifted.row(r), bit) != xb ||
            get_bit(lifted.row(r), q + bit) != zb ||
            get_bit(lifted.row(r), 2U * q + bit) != (xb ^ zb)) {
          return fail(57, "tripled_lift_matrix bits", q, static_cast<int>(bit));
        }
      }
      for (std::size_t bit = 3U * q; bit < lifted.words * 64U; ++bit) {
        if (get_bit(lifted.row(r), bit)) {
          return fail(58, "tripled_lift_matrix tail bit", q, static_cast<int>(bit));
        }
      }
      row[mat.words - 1U] &= tail_mask;
    }
    const low_weight::Matrix lifted = low_weight::tripled_lift_matrix(mat, ncols);
    low_weight_native::PackedRows projected;
    projected.words = lifted.words;
    for (std::size_t r = 0U; r < lifted.rows; ++r) projected.append(lifted.row(r));
    low_weight::project_tripled_rows_inplace(projected, ncols);
    if (projected.words != mat.words || projected.size() != mat.rows) {
      return fail(59, "project_tripled_rows_inplace shape", q, 0);
    }
    for (std::size_t r = 0U; r < mat.rows; ++r) {
      if (!std::equal(mat.row(r), mat.row(r) + mat.words,
                      projected.slab.data() + r * projected.words)) {
        return fail(60, "project_tripled_rows_inplace roundtrip", q, static_cast<int>(r));
      }
    }
  }
  return 0;
}

// The explicit backends of one dispatcher that this host runs, and so the ones the checks above compared.
template <class Backend, class Available>
std::string backends_run(Available available) {
  std::string names = "scalar";
  for (const auto &[backend, name] : {std::pair{Backend::Neon, "neon"}, std::pair{Backend::Avx2, "avx2"},
                                      std::pair{Backend::Avx512, "avx512"}}) {
    if (available(backend)) names += std::string(" ") + name;
  }
  return names;
}

int main() {
  // A pass on the scalar path alone looks like any other: name what ran.
  std::cout << "backends run: popcount "
            << backends_run<packed_popcount::Backend>(packed_popcount::backend_available) << "; block support "
            << backends_run<packed_block_support::Backend>(packed_block_support::backend_available)
            << "; byte pack " << backends_run<byte_pack::Backend>(byte_pack::backend_available) << "\n";
  std::mt19937_64 rng(19);
  std::vector<std::size_t> widths;
  for (std::size_t n = 0; n <= 300; ++n) widths.push_back(n);
  for (std::size_t n : {511, 512, 513, 4095, 4096, 4097, 65537}) widths.push_back(n);
  for (auto words : widths) {
    if (const int rc = check_counts(rng, words)) return rc;
    if (const int rc = check_words(rng, words)) return rc;
  }
  if (const int rc = check_byte_packing(rng)) return rc;
  if (const int rc = check_block_support(rng)) return rc;
  if (const int rc = check_block_support_large_folds(rng)) return rc;
  if (const int rc = check_block_support_exact_bounds(rng)) return rc;
  if (const int rc = check_bz_leaf_scan(rng)) return rc;
  if (const int rc = check_gf2_matmul(rng)) return rc;
  if (const int rc = check_metric_weight(rng)) return rc;
  if (const int rc = check_tripled_weight(rng)) return rc;
  if (const int rc = check_tripled_lift_project(rng)) return rc;
  if (const int rc = check_rref(rng)) return rc;
  std::cout << "all packed SIMD checks passed\n";
  return 0;
}
