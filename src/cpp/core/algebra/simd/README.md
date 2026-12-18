# Packed GF(2) SIMD kernels

Native code performs GF(2) row XOR, popcount, packing, RREF, and matrix
multiplication through the dispatchers in `core/algebra/`. `simd/` holds the
implementations (`scalar_*`, `neon_*`, `avx2_*`, `avx512_*`) and
`cpu_features.hpp`, which selects compiled and runtime-dispatched tiers:

- 64-bit scalar / SWAR (always built, reference implementation)
- ARM NEON (with `+dotprod` `udot` at compile time or via `AT_HWCAP` on Linux AArch64)
- x86-64 AVX2
- x86-64 AVX-512 BW+VL (`avx512f`, `avx512bw`, `avx512vl`)
- x86-64 AVX-512 VPOPCNTDQ (`avx512f`, `avx512vpopcntdq`)

| Dispatcher | Operations |
| --- | --- |
| `packed_words.hpp` | XOR, swap, zero, equality, inner-product parity (`dot_parity_words`) |
| `packed_popcount.hpp` | Popcount, fused XOR/AND/OR/Pauli counts, capped counts, batched leaf scans, weight histograms |
| `packed_block_support.hpp` | `tb`-block support weight (capped or uncapped) and `hamming_and_support` |
| `byte_row_packing.hpp` | Dense bytes to/from packed words and `has_nonbinary_byte` |
| `packed_rref.hpp` | GF(2) RREF (`eliminate`, `reduce_by_basis`, Four-Russians) |
| `byte_ops.hpp` | Dense-byte low-bit count and Hamming/support counts |
| `byte_scan.hpp` | `first_nonzero_byte` on dense byte rows |
| `gf2_matmul.hpp` | Packed (Four-Russians) and dense-byte GF(2) matrix products |

## Dispatch across host classes

Host builds (`-march=native` / `-mcpu=native`) select supported tiers at compile
time and still runtime-probe any higher x86-64 tier not enabled by compile flags.
Portable x86-64 builds (`PORTABLE=1`, `x86-64-v2` baseline) compile AVX2 and
AVX-512 kernels as isolated `target` functions and enter them only after checking
CPUID and OS vector-state support (`OSXSAVE` and `XCR0`, with lazy AVX-512 state
on Darwin). Matrix-level outer loops (`gf2_matmul.hpp`, `packed_rref.hpp`,
`random_ge_low_weight.inc.hpp`, `cc_walk.hpp`) dispatch once per call.

| Build | Kernels |
| --- | --- |
| x86-64 portable (`PORTABLE=1`, `-march=x86-64-v2`) | AVX2, AVX-512 BW+VL, and AVX-512 VPOPCNTDQ via runtime probe |
| `-mavx2` / `-march=x86-64-v3` | AVX2 at compile time; AVX-512 tiers via runtime probe |
| `-march=x86-64-v4` / `skylake-avx512` | AVX2 and AVX-512 BW+VL at compile time; VPOPCNTDQ via runtime probe |
| `-march=icelake-server` / `znver4` | All x86-64 tiers at compile time |
| AArch64 with `+dotprod` | NEON with `udot` at compile time |
| Linux AArch64 baseline | NEON at compile time; `udot` via runtime `AT_HWCAP` probe (Clang 16+, GCC 12+; older compilers keep plain NEON) |
| `-DAUTKIT_DISABLE_EXPLICIT_SIMD=1` | Scalar/SWAR only |

BMI2 `pdep` bit-select in `core/low_weight/cc_walk.hpp` (excluding AMD family
`0x17`, where `pdep` is slow) and Leon's intersection popcount in
`third_party/leon/src/cdesauto.c` also use OS-aware runtime dispatch in portable
x86-64 builds.

## Contracts

- Every backend returns bit-identical results. Capped counts return the partial
  sum as soon as it reaches the cap.
- Kernels do not require alignment and do not read past a row; exact aliasing is
  supported wherever the scalar path supports it.
- Byte-lane accumulators fold before overflow; totals must fit in `int`.
- C++ harnesses can force `Backend::{Scalar,Neon,Avx2,Avx512}`; unavailable
  backends throw `std::runtime_error`.

## Tests

- `src/cpp/tests/packed_simd_main.cpp`: compares every compiled backend against
  a per-bit reference across aligned/offset rows, canaries, aliases, matmul,
  histograms, byte packing, capped counts, and `tb` 2–5 block support.
- `src/cpp/tests/css_logical_word_howell_main.cpp`: tests `byte_scan` backends
  with guard bytes.
- `src/cpp/tests/bz_last_level_main.cpp` and
  `src/cpp/tests/random_ge_pair_scan_main.cpp`: test the caller-local SIMD
  filters in `bz_low_weight.cpp` and `pair_scan.hpp`.
- `tests/native/test_cpp_simd_word_kernels.py`: runs harnesses optimized, under
  ASan/UBSan, and with cross-ISA compile checks.

CI runs the portable-dispatch harnesses (`packed_simd_main`,
`css_logical_word_howell_main`, `bz_last_level_main`) under Intel SDE
(`sde64 -icx`) in `.github/workflows/ci.yml` (`x86-kernels-sde`) and verifies
`avx512` executes. On Apple Silicon, Rosetta 2 runs AVX2 when
`ROSETTA_ADVERTISE_AVX=1` is set; Rosetta 2 does not run AVX-512, so do not
execute `-march=icelake-server` binaries under it (compile-check locally instead).
