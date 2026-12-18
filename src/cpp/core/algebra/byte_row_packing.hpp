// Shared dense-byte <-> packed-word conversion and binary validation for GF(2).
#pragma once

#include "simd/cpu_features.hpp"
#include "simd/scalar_packing.hpp"
#include "simd/avx2_packing.hpp"
#include "simd/avx512_packing.hpp"
#include "simd/neon_packing.hpp"

namespace byte_pack {

// Explicit selectors are C++-only: they make every compiled
// implementation independently testable without adding a production debug
// environment variable or a Python hot-path option.
enum class Backend : std::uint8_t {
  Auto = 0,
  Scalar = 1,
  Avx2 = 2,
  Neon = 3,
  Avx512 = 4,
};

static inline bool avx2_available() { return autkit_simd::cpu_has_avx2(); }

static inline bool avx512_available() { return autkit_simd::cpu_has_avx512_bwvl(); }

static constexpr bool neon_available() { return autkit_simd::cpu_has_neon(); }

static inline bool backend_available(Backend backend) {
  switch (backend) {
    case Backend::Auto:
    case Backend::Scalar:
      return true;
    case Backend::Avx2:
      return avx2_available();
    case Backend::Neon:
      return neon_available();
    case Backend::Avx512:
      return avx512_available();
  }
  return false;
}

[[noreturn]] static inline void throw_unavailable_byte_backend() {
  throw std::runtime_error("requested byte-row packing backend is unavailable");
}

static inline Backend resolve_byte_backend(std::size_t columns,
                                           Backend backend) {
  if (backend != Backend::Auto) {
    if (!backend_available(backend)) throw_unavailable_byte_backend();
    return backend;
  }
#if defined(AUTKIT_SIMD_NEON)
  return columns >= 16U ? Backend::Neon : Backend::Scalar;
#else
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
  if (columns >= 64U && avx512_available()) return Backend::Avx512;
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
  if (columns >= 32U && avx2_available()) return Backend::Avx2;
#endif
  (void)columns;
  return Backend::Scalar;
#endif
}

// True if any byte in `source[0..count)` exceeds 1.
static inline bool has_nonbinary_byte(const std::uint8_t *source,
                                      std::size_t count,
                                      Backend backend = Backend::Auto) {
  const Backend selected = resolve_byte_backend(count, backend);
  if (count == 0U) {
    return false;
  }
  if (source == nullptr) {
    throw std::invalid_argument("source byte row is null");
  }
  switch (selected) {
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
    case Backend::Avx512:
      return has_nonbinary_avx512(source, count);
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      return has_nonbinary_avx2(source, count);
#endif
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      return has_nonbinary_neon(source, count);
#endif
    default:
      return has_nonbinary_scalar(source, count);
  }
}

// Pack source_columns bytes into the low bits of an output row sized for
// packed_columns. The suffix is zero-filled when the source is shorter. This
// preserves the low-weight engine's defensive short-row behavior without a
// second packing loop. Strict native/graph boundaries pass equal widths and
// request binary validation.
static inline void pack_byte_row(const std::uint8_t *source,
                                 std::size_t source_columns,
                                 std::size_t packed_columns,
                                 std::uint64_t *packed,
                                 BinaryBytePolicy policy,
                                 Backend backend = Backend::Auto) {
  if (source_columns > packed_columns) {
    throw std::invalid_argument(
        "source byte row is wider than the packed row");
  }
  if (source_columns != 0U && source == nullptr) {
    throw std::invalid_argument("source byte row is null");
  }
  const std::size_t words = packed_word_count(packed_columns);
  if (words != 0U && packed == nullptr) {
    throw std::invalid_argument("packed row is null");
  }
  const Backend selected = resolve_byte_backend(source_columns, backend);
  if (words == 0U) {
    return;
  }

  switch (selected) {
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
    case Backend::Avx512:
      pack_avx512(source, source_columns, packed, policy);
      break;
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      pack_avx2(source, source_columns, packed, policy);
      break;
#endif
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      pack_neon(source, source_columns, packed, policy);
      break;
#endif
    default:
      pack_scalar(source, source_columns, packed, policy);
      break;
  }

  const std::size_t source_words = packed_word_count(source_columns);
  std::fill(packed + source_words, packed + words, 0ULL);
}

// Inverse of pack_byte_row: writes one 0/1 byte per column.
static inline void unpack_row(const std::uint64_t *packed, std::size_t columns,
                              std::uint8_t *out,
                              Backend backend = Backend::Auto) {
  const Backend selected = resolve_byte_backend(columns, backend);
  if (columns == 0U) {
    return;
  }
  if (packed == nullptr || out == nullptr) {
    throw std::invalid_argument("unpack_row requires non-null buffers");
  }
  switch (selected) {
#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL)
    case Backend::Avx512:
      unpack_avx512(packed, columns, out);
      return;
#endif
#if defined(AUTKIT_SIMD_HAS_AVX2)
    case Backend::Avx2:
      unpack_avx2(packed, columns, out);
      return;
#endif
#if defined(AUTKIT_SIMD_NEON)
    case Backend::Neon:
      unpack_neon(packed, columns, out);
      return;
#endif
    default:
      unpack_scalar(packed, columns, out);
      return;
  }
}

}  // namespace byte_pack
