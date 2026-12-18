// One owner for SIMD feature gates, x86 target attributes and CPU probes.
//
// Every explicit-SIMD header includes this file and nothing else decides
// which instruction sets are compiled or executed.
//
// Disable switch: define AUTKIT_DISABLE_EXPLICIT_SIMD=1 to compile only the
// scalar-source owners (the compiler may still auto-vectorize them).
//
// Compile-time gates (set from the compiler's target macros):
//   AUTKIT_SIMD_NEON            Advanced SIMD (AArch64, or ARM32 built with NEON)
//   AUTKIT_SIMD_NEON_DOTPROD    NEON `udot` (Armv8.4 dotprod; every Apple M-series)
//   AUTKIT_SIMD_AVX2_BUILD      translation unit compiled for AVX2 (-mavx2,
//                               -march=x86-64-v3 or -march=native on AVX2 hosts)
//   AUTKIT_SIMD_AVX512_POPCNT_BUILD
//                               translation unit compiled for AVX-512F + VPOPCNTDQ
//   AUTKIT_SIMD_AVX512_BWVL_BUILD
//                               translation unit compiled for AVX-512F + BW + VL
//                               (x86-64-v4: Skylake-X / Ice Lake / Zen 4+)
//   AUTKIT_SIMD_FAST_BMI2_BUILD translation unit compiled with BMI2 on non-Zen1/2
//                               targets (fast single-cycle `pdep`)
//
// Runtime-probed gates (GCC/Clang when the translation unit was NOT already
// built for that ISA): the kernel is compiled as one isolated function with a
// target attribute and reached only after the runtime probe confirms CPU and OS
// register support (CPUID + XCR0 on x86, AT_HWCAP on Linux AArch64).
//   AUTKIT_SIMD_AVX2_RUNTIME
//   AUTKIT_SIMD_AVX512_POPCNT_RUNTIME
//   AUTKIT_SIMD_AVX512_BWVL_RUNTIME
//   AUTKIT_SIMD_FAST_BMI2_RUNTIME
//   AUTKIT_SIMD_NEON_DOTPROD_RUNTIME
//
// Summary gates: AUTKIT_SIMD_HAS_AVX2, AUTKIT_SIMD_HAS_AVX512_POPCNT,
// AUTKIT_SIMD_HAS_AVX512_BWVL (alias AUTKIT_SIMD_HAS_AVX512), AUTKIT_SIMD_HAS_FAST_BMI2.
#pragma once

#if !defined(AUTKIT_DISABLE_EXPLICIT_SIMD)

#if defined(__ARM_NEON__) || defined(__ARM_NEON)
#define AUTKIT_SIMD_NEON 1
#include <arm_neon.h>
#if defined(__aarch64__) && \
    (defined(__ARM_NEON_H) || defined(_GCC_ARM_NEON_H) || defined(_ARM64_NEON_))
#define AUTKIT_SIMD_AARCH64_NEON_FULL 1
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define AUTKIT_SIMD_NEON_DOTPROD 1
#elif defined(__aarch64__) && !defined(__x86_64__) && !defined(__i386__) && \
    defined(__linux__) &&                                                                \
    ((defined(__clang__) && __clang_major__ >= 16) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 12))
// The `+dotprod` target spelling needs Clang 16 or GCC 12 (GCC 11 drops the target attribute from function templates
// on AArch64); older compilers keep the plain NEON kernels.
#define AUTKIT_SIMD_NEON_DOTPROD_RUNTIME 1
#define AUTKIT_NEON_DOTPROD_TARGET __attribute__((target("+dotprod")))
#endif
#endif

#if defined(__x86_64__) || defined(__i386__)
#if defined(__AVX2__)
#define AUTKIT_SIMD_AVX2_BUILD 1
#define AUTKIT_AVX2_TARGET
#elif defined(__GNUC__) || defined(__clang__)
#define AUTKIT_SIMD_AVX2_RUNTIME 1
#define AUTKIT_AVX2_TARGET __attribute__((target("avx2")))
#endif
#if defined(__AVX512F__)
#define AUTKIT_AVX512F_TARGET
#elif defined(__GNUC__) || defined(__clang__)
#define AUTKIT_AVX512F_TARGET __attribute__((target("avx512f")))
#endif
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
#define AUTKIT_SIMD_AVX512_POPCNT_BUILD 1
#define AUTKIT_AVX512_POPCNT_TARGET
#elif defined(__GNUC__) || defined(__clang__)
#define AUTKIT_SIMD_AVX512_POPCNT_RUNTIME 1
#define AUTKIT_AVX512_POPCNT_TARGET \
  __attribute__((target("avx512f,avx512vpopcntdq")))
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define AUTKIT_SIMD_AVX512_BWVL_BUILD 1
#define AUTKIT_SIMD_AVX512_BUILD 1
#define AUTKIT_AVX512_BWVL_TARGET
#define AUTKIT_AVX512_TARGET
#elif defined(__GNUC__) || defined(__clang__)
#define AUTKIT_SIMD_AVX512_BWVL_RUNTIME 1
#define AUTKIT_SIMD_AVX512_RUNTIME 1
#define AUTKIT_AVX512_BWVL_TARGET \
  __attribute__((target("avx512f,avx512bw,avx512vl")))
#define AUTKIT_AVX512_TARGET AUTKIT_AVX512_BWVL_TARGET
#endif
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__BMI2__) && !defined(__znver1__) && !defined(__znver2__)
#define AUTKIT_SIMD_FAST_BMI2_BUILD 1
#define AUTKIT_BMI2_TARGET
#elif !defined(__BMI2__) && (defined(__GNUC__) || defined(__clang__))
#define AUTKIT_SIMD_FAST_BMI2_RUNTIME 1
#define AUTKIT_BMI2_TARGET __attribute__((target("bmi2")))
#endif
#endif
#if defined(AUTKIT_SIMD_AVX2_BUILD) || defined(AUTKIT_SIMD_AVX2_RUNTIME) || \
    defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD) ||                             \
    defined(AUTKIT_SIMD_AVX512_POPCNT_RUNTIME) ||                           \
    defined(AUTKIT_SIMD_AVX512_BWVL_BUILD) ||                               \
    defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME) ||                             \
    defined(AUTKIT_SIMD_FAST_BMI2_BUILD) ||                                 \
    defined(AUTKIT_SIMD_FAST_BMI2_RUNTIME)
#include <immintrin.h>
#endif
#endif  // x86

#endif  // !AUTKIT_DISABLE_EXPLICIT_SIMD

#if defined(AUTKIT_SIMD_AVX2_BUILD) || defined(AUTKIT_SIMD_AVX2_RUNTIME)
#define AUTKIT_SIMD_HAS_AVX2 1
#endif
#if defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD) || \
    defined(AUTKIT_SIMD_AVX512_POPCNT_RUNTIME)
#define AUTKIT_SIMD_HAS_AVX512_POPCNT 1
#endif
#if defined(AUTKIT_SIMD_AVX512_BWVL_BUILD) || \
    defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
#define AUTKIT_SIMD_HAS_AVX512_BWVL 1
#define AUTKIT_SIMD_HAS_AVX512 1
#endif
#if defined(AUTKIT_SIMD_FAST_BMI2_BUILD) || \
    defined(AUTKIT_SIMD_FAST_BMI2_RUNTIME)
#define AUTKIT_SIMD_HAS_FAST_BMI2 1
#endif
#if !defined(AUTKIT_AVX2_TARGET)
#define AUTKIT_AVX2_TARGET
#endif
#if !defined(AUTKIT_AVX512F_TARGET)
#define AUTKIT_AVX512F_TARGET
#endif
#if !defined(AUTKIT_AVX512_POPCNT_TARGET)
#define AUTKIT_AVX512_POPCNT_TARGET
#endif
#if !defined(AUTKIT_AVX512_BWVL_TARGET)
#define AUTKIT_AVX512_BWVL_TARGET
#endif
#if !defined(AUTKIT_AVX512_TARGET)
#define AUTKIT_AVX512_TARGET
#endif
#if !defined(AUTKIT_BMI2_TARGET)
#define AUTKIT_BMI2_TARGET
#endif
#if !defined(AUTKIT_NEON_DOTPROD_TARGET)
#define AUTKIT_NEON_DOTPROD_TARGET
#endif

#if defined(AUTKIT_SIMD_AVX2_RUNTIME) ||          \
    defined(AUTKIT_SIMD_AVX512_POPCNT_RUNTIME) || \
    defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME) ||   \
    defined(AUTKIT_SIMD_FAST_BMI2_RUNTIME)
#include <atomic>
#include <cpuid.h>
#endif
#if defined(AUTKIT_SIMD_NEON_DOTPROD_RUNTIME)
#include <atomic>
#include <sys/auxv.h>
#endif

namespace autkit_simd {

#if defined(AUTKIT_SIMD_AVX2_RUNTIME) ||          \
    defined(AUTKIT_SIMD_AVX512_POPCNT_RUNTIME) || \
    defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME) ||   \
    defined(AUTKIT_SIMD_FAST_BMI2_RUNTIME)
// A constant-initialized relaxed atomic needs no guard variable, so callers
// that never reach a vector kernel do not grow a guarded slow path. The probe
// is idempotent; a racing second probe stores the same answer.
enum class X86Feature : int {
  Avx2 = 0,
  Avx512Popcnt = 1,
  Avx512BwVl = 2,
  FastBmi2 = 3,
  Avx512 = Avx512BwVl,
};

// Exclude AMD family 0x17 (Zen 1 / Zen 2), where PDEP/PEXT are microcoded.
static inline bool cpu_has_slow_pdep() {
  unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0) {
    return false;
  }
  // "AuthenticAMD" in EBX, EDX, ECX.
  if (ebx != 0x68747541U || edx != 0x69746e65U || ecx != 0x444d4163U) {
    return false;
  }
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
    return false;
  }
  const unsigned base_family = (eax >> 8U) & 0xfU;
  const unsigned ext_family = (eax >> 20U) & 0xffU;
  const unsigned family = base_family == 0xfU ? base_family + ext_family : base_family;
  return family == 0x17U;
}

// Whether the operating system saves the register state of AVX (XCR0 bits 1
// and 2: SSE and AVX) or, with `avx512`, of AVX-512 as well (bits 5 to 7:
// opmask, ZMM_Hi256, Hi16_ZMM) across context switches. XCR0 is read only when
// CPUID.1:ECX.OSXSAVE says XGETBV is enabled. Darwin leaves bits 5 to 7 clear
// until a thread first uses AVX-512 and then enables them for it, so there the
// AVX-512 state needs only bits 1 and 2.
static inline bool os_saves_vector_state(bool avx512) {
  unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0 || (ecx & (1U << 27U)) == 0U) {
    return false;
  }
  unsigned xcr0 = 0, xcr0_high = 0;
  __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(xcr0_high) : "c"(0U));
  (void)xcr0_high;
#if defined(__APPLE__)
  const unsigned required = 0x6U;
  (void)avx512;
#else
  const unsigned required = avx512 ? 0xE6U : 0x6U;
#endif
  return (xcr0 & required) == required;
}

static inline bool probe_x86_feature(X86Feature feature) {
  static std::atomic<signed char> cached[4] = {{-1}, {-1}, {-1}, {-1}};
  std::atomic<signed char> &slot = cached[static_cast<int>(feature)];
  signed char state = slot.load(std::memory_order_relaxed);
  if (state < 0) {
    static const int cpu_init_once = (__builtin_cpu_init(), 0);
    (void)cpu_init_once;
    bool present = false;
    if (feature == X86Feature::Avx2) {
      present = os_saves_vector_state(false) && __builtin_cpu_supports("avx2") != 0;
    } else if (feature == X86Feature::Avx512Popcnt) {
      present = os_saves_vector_state(true) &&
                __builtin_cpu_supports("avx512f") != 0 &&
                __builtin_cpu_supports("avx512vpopcntdq") != 0;
    } else if (feature == X86Feature::Avx512BwVl) {
      present = os_saves_vector_state(true) &&
                __builtin_cpu_supports("avx512f") != 0 &&
                __builtin_cpu_supports("avx512bw") != 0 &&
                __builtin_cpu_supports("avx512vl") != 0;
    } else {
      present = __builtin_cpu_supports("bmi2") != 0 && !cpu_has_slow_pdep();
    }
    state = present ? 1 : 0;
    slot.store(state, std::memory_order_relaxed);
  }
  return state != 0;
}
#endif

static inline bool cpu_has_avx2() {
#if defined(AUTKIT_SIMD_AVX2_BUILD)
  return true;
#elif defined(AUTKIT_SIMD_AVX2_RUNTIME)
  return probe_x86_feature(X86Feature::Avx2);
#else
  return false;
#endif
}

static inline bool cpu_has_avx512_popcnt() {
#if defined(AUTKIT_SIMD_AVX512_POPCNT_BUILD)
  return true;
#elif defined(AUTKIT_SIMD_AVX512_POPCNT_RUNTIME)
  return probe_x86_feature(X86Feature::Avx512Popcnt);
#else
  return false;
#endif
}

static inline bool cpu_has_avx512_bwvl() {
#if defined(AUTKIT_SIMD_AVX512_BWVL_BUILD)
  return true;
#elif defined(AUTKIT_SIMD_AVX512_BWVL_RUNTIME)
  return probe_x86_feature(X86Feature::Avx512BwVl);
#else
  return false;
#endif
}

static inline bool cpu_has_fast_bmi2() {
#if defined(AUTKIT_SIMD_FAST_BMI2_BUILD)
  return true;
#elif defined(AUTKIT_SIMD_FAST_BMI2_RUNTIME)
  return probe_x86_feature(X86Feature::FastBmi2);
#else
  return false;
#endif
}

static constexpr bool cpu_has_neon() {
#if defined(AUTKIT_SIMD_NEON)
  return true;
#else
  return false;
#endif
}

static inline bool cpu_has_neon_dotprod() {
#if defined(AUTKIT_SIMD_NEON_DOTPROD)
  return true;
#elif defined(AUTKIT_SIMD_NEON_DOTPROD_RUNTIME)
  static std::atomic<signed char> cached{-1};
  signed char state = cached.load(std::memory_order_relaxed);
  if (state < 0) {
    // Linux arm64 ABI: HWCAP_ASIMDDP is bit 20 of AT_HWCAP.
    constexpr unsigned long kHwcapAsimddp = 1UL << 20U;
    state = (::getauxval(AT_HWCAP) & kHwcapAsimddp) != 0UL ? 1 : 0;
    cached.store(state, std::memory_order_relaxed);
  }
  return state != 0;
#else
  return false;
#endif
}

#if defined(AUTKIT_SIMD_HAS_AVX512_BWVL) || defined(AUTKIT_SIMD_HAS_AVX512_POPCNT)
// Zero-extend an 8-bit AVX-512 opmask to 32-bit unsigned without letting GCC 13
// spill `__mmask8` via 1-byte `kmovb` and reload it via 4-byte `movl` under
// `-mavx512dq` (GCC PR target/114189). `kmovw` / `_cvtmask16_u32` is baseline AVX-512F.
AUTKIT_AVX512F_TARGET static inline unsigned mask8_to_u32(
    __mmask8 m) noexcept {
#if defined(__GNUC__) && !defined(__clang__)
  unsigned out;
  __asm__("kmovw %k1, %0" : "=r"(out) : "Yk"(m));
  return out & 0xffU;
#else
  return _cvtmask16_u32(static_cast<__mmask16>(m)) & 0xffU;
#endif
}
#endif

}  // namespace autkit_simd
