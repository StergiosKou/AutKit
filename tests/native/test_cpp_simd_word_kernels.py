"""Native parity checks for scalar, AVX2, and NEON packed-word kernels."""

from __future__ import annotations

import platform
import shlex
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest
from _native_harness import compile_cpp, run_native
from _native_harness import openmp_toolchain as _openmp_toolchain
from _test_paths import ROOT


@pytest.mark.parametrize("aarch64", (False, True), ids=("arm32-reduction", "aarch64-reduction"))
def test_arm_neon_branch_passes_compile_only_intrinsic_signature_check(
    tmp_path: Path,
    aarch64: bool,
) -> None:
    """Type-check every used NEON intrinsic when no ARM compiler is local."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    (tmp_path / "arm_neon.h").write_text(
        textwrap.dedent(
            """
            #pragma once
            #include <cstdint>

            struct uint8x8_t { std::uint8_t lanes[8]; };
            struct uint8x16_t { std::uint8_t lanes[16]; };
            struct uint16x8_t { std::uint16_t lanes[8]; };
            struct uint32x4_t { std::uint32_t lanes[4]; };
            struct uint64x1_t { std::uint64_t lanes[1]; };
            struct uint64x2_t { std::uint64_t lanes[2]; };
            struct int64x2_t { std::int64_t lanes[2]; };

            uint64x2_t vld1q_u64(const std::uint64_t *);
            void vst1q_u64(std::uint64_t *, uint64x2_t);
            uint64x2_t veorq_u64(uint64x2_t, uint64x2_t);
            uint64x2_t vdupq_n_u64(std::uint64_t);
            uint64x1_t vget_low_u64(uint64x2_t);
            uint64x1_t vget_high_u64(uint64x2_t);
            uint64x1_t vorr_u64(uint64x1_t, uint64x1_t);
            std::uint64_t vget_lane_u64(uint64x1_t, int);
            std::uint64_t vgetq_lane_u64(uint64x2_t, int);
            uint8x16_t vreinterpretq_u8_u64(uint64x2_t);
            uint8x16_t vcntq_u8(uint8x16_t);
            uint8x16_t vdupq_n_u8(std::uint8_t);
            uint8x16_t vaddq_u8(uint8x16_t, uint8x16_t);
            std::uint8_t vaddvq_u8(uint8x16_t);
            std::uint16_t vaddlvq_u8(uint8x16_t);
            uint16x8_t vpaddlq_u8(uint8x16_t);
            uint32x4_t vpaddlq_u16(uint16x8_t);
            uint64x2_t vpaddlq_u32(uint32x4_t);
            uint64x2_t vorrq_u64(uint64x2_t, uint64x2_t);
            uint64x2_t vshlq_u64(uint64x2_t, int64x2_t);
            int64x2_t vdupq_n_s64(std::int64_t);
            uint8x8_t vget_low_u8(uint8x16_t);
            uint8x8_t vget_high_u8(uint8x16_t);
            std::uint8_t vaddv_u8(uint8x8_t);
            uint16x8_t vdupq_n_u16(std::uint16_t);
            uint32x4_t vdupq_n_u32(std::uint32_t);
            uint16x8_t vpadalq_u8(uint16x8_t, uint8x16_t);
            uint32x4_t vaddq_u32(uint32x4_t, uint32x4_t);
            std::uint32_t vaddvq_u32(uint32x4_t);
            uint32x4_t vdotq_u32(uint32x4_t, uint8x16_t, uint8x16_t);
            """
        ),
        encoding="utf-8",
    )
    source = tmp_path / "neon_semantic_probe.cpp"
    source.write_text(
        '#include "src/cpp/core/low_weight/packed_weight.hpp"\n',
        encoding="utf-8",
    )
    command = [
        compiler,
        "-std=c++17",
        "-fsyntax-only",
        "-D__ARM_NEON__=1",
        "-I",
        str(tmp_path),
        "-I",
        str(ROOT),
    ]
    command.extend(
        ["-D__aarch64__=1", "-D__ARM_FEATURE_DOTPROD=1"] if aarch64 else ["-U__aarch64__", "-U__ARM_FEATURE_DOTPROD"]
    )
    command.append(str(source))
    proc = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "disable_explicit_simd",
    (False, True),
    ids=("runtime-dispatch", "forced-portable-scalar"),
)
def test_byte_row_packers_match_scalar_and_reject_nonbinary_input(
    tmp_path: Path,
    disable_explicit_simd: bool,
) -> None:
    """Force every available byte-packer path across vector/tail boundaries."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required for byte-row packing parity")

    source_path = tmp_path / "byte_row_packing_parity.cpp"
    binary_path = tmp_path / "byte_row_packing_parity"
    source_path.write_text(
        textwrap.dedent(
            r"""
            #include <algorithm>
            #include <cstddef>
            #include <cstdint>
            #include <iostream>
            #include <random>
            #include <stdexcept>
            #include <vector>

            #include "src/cpp/core/algebra/byte_row_packing.hpp"

            namespace packing = byte_pack;

            static std::vector<std::uint64_t> reference(
                const std::vector<std::uint8_t> &row,
                std::size_t packed_columns,
                packing::BinaryBytePolicy policy) {
              std::vector<std::uint64_t> out(
                  packing::packed_word_count(packed_columns), 0ULL);
              for (std::size_t column = 0; column < row.size(); ++column) {
                const bool selected =
                    policy == packing::BinaryBytePolicy::LowBitIsOne
                        ? (row[column] & 1U) != 0U
                        : row[column] != 0U;
                if (selected) {
                  out[column >> 6U] |= 1ULL << (column & 63U);
                }
              }
              return out;
            }

            static int check_backend(packing::Backend backend) {
              std::mt19937 rng(0xA17F1D3U);
              for (std::size_t columns = 0U; columns <= 257U; ++columns) {
                for (int repeat = 0; repeat < 9; ++repeat) {
                  std::vector<std::uint8_t> row(columns);
                  for (std::uint8_t &value : row) {
                    value = static_cast<std::uint8_t>(rng() & 0xffU);
                  }
                  const std::size_t padded_columns = columns + 67U;
                  std::vector<std::uint64_t> actual(
                      packing::packed_word_count(padded_columns), ~0ULL);
                  packing::pack_byte_row(
                      row.data(), columns, padded_columns, actual.data(),
                      packing::BinaryBytePolicy::NonzeroIsOne, backend);
                  if (actual != reference(
                                    row, padded_columns,
                                    packing::BinaryBytePolicy::NonzeroIsOne)) {
                    std::cerr << "nonzero parity mismatch at " << columns
                              << " backend " << static_cast<int>(backend)
                              << '\n';
                    return 1;
                  }

                  std::fill(actual.begin(), actual.end(), ~0ULL);
                  packing::pack_byte_row(
                      row.data(), columns, padded_columns, actual.data(),
                      packing::BinaryBytePolicy::LowBitIsOne, backend);
                  if (actual != reference(
                                    row, padded_columns,
                                    packing::BinaryBytePolicy::LowBitIsOne)) {
                    std::cerr << "low-bit parity mismatch at " << columns
                              << " backend " << static_cast<int>(backend)
                              << '\n';
                    return 2;
                  }

                  for (std::uint8_t &value : row) {
                    value &= 1U;
                  }
                  std::fill(actual.begin(), actual.end(), ~0ULL);
                  packing::pack_byte_row(
                      row.data(), columns, padded_columns, actual.data(),
                      packing::BinaryBytePolicy::RequireZeroOrOne, backend);
                  if (actual != reference(
                                    row, padded_columns,
                                    packing::BinaryBytePolicy::RequireZeroOrOne)) {
                    std::cerr << "binary parity mismatch at " << columns
                              << " backend " << static_cast<int>(backend)
                              << '\n';
                    return 3;
                  }
                }
              }

              std::vector<std::uint8_t> every_byte(256U);
              for (std::size_t value = 0U; value < every_byte.size(); ++value) {
                every_byte[value] = static_cast<std::uint8_t>(value);
              }
              std::vector<std::uint64_t> every_byte_actual(
                  packing::packed_word_count(every_byte.size() + 5U), ~0ULL);
              packing::pack_byte_row(
                  every_byte.data(), every_byte.size(), every_byte.size() + 5U,
                  every_byte_actual.data(),
                  packing::BinaryBytePolicy::LowBitIsOne, backend);
              if (every_byte_actual != reference(
                                           every_byte, every_byte.size() + 5U,
                                           packing::BinaryBytePolicy::LowBitIsOne)) {
                std::cerr << "low-bit 0..255 parity mismatch at backend "
                          << static_cast<int>(backend) << '\n';
                return 4;
              }

              const std::size_t invalid_positions[] = {
                  0U, 15U, 16U, 31U, 32U, 63U, 64U, 95U, 127U, 128U,
              };
              for (std::size_t invalid_position : invalid_positions) {
                std::vector<std::uint8_t> row(129U, 0U);
                row[invalid_position] =
                    static_cast<std::uint8_t>((invalid_position & 1U) == 0U
                                                  ? 2U
                                                  : 255U);
                std::vector<std::uint64_t> actual(
                    packing::packed_word_count(row.size()), 0ULL);
                try {
                  packing::pack_byte_row(
                      row.data(), row.size(), row.size(), actual.data(),
                      packing::BinaryBytePolicy::RequireZeroOrOne, backend);
                } catch (const std::invalid_argument &error) {
                  if (std::string(error.what()) !=
                      "binary matrix must contain only 0/1 values") {
                    std::cerr << "unexpected validation message\n";
                    return 5;
                  }
                  continue;
                }
                std::cerr << "nonbinary byte accepted at " << invalid_position
                          << " backend " << static_cast<int>(backend) << '\n';
                return 6;
              }
              return 0;
            }

            int main() {
              const packing::Backend backends[] = {
                  packing::Backend::Scalar,
                  packing::Backend::Avx2,
                  packing::Backend::Neon,
                  packing::Backend::Avx512,
                  packing::Backend::Auto,
              };
              for (packing::Backend backend : backends) {
                if (!packing::backend_available(backend)) {
                  continue;
                }
                const int result = check_backend(backend);
                if (result != 0) {
                  return result;
                }
              }
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-I",
        str(ROOT),
    ]
    if disable_explicit_simd:
        command.append("-DAUTKIT_DISABLE_EXPLICIT_SIMD=1")
    command.extend([str(source_path), "-o", str(binary_path)])
    compile_result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert compile_result.returncode == 0, compile_result.stderr

    run_result = subprocess.run(
        [str(binary_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run_result.returncode == 0, run_result.stderr


@pytest.mark.parametrize("neon_macro", ("__ARM_NEON__", "__ARM_NEON"))
def test_byte_row_neon_path_passes_compile_only_signature_check(
    tmp_path: Path,
    neon_macro: str,
) -> None:
    """Type-check the shared NEON packer when an ARM compiler is unavailable."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    (tmp_path / "arm_neon.h").write_text(
        textwrap.dedent(
            """
            #pragma once
            #include <cstdint>

            struct uint8x16_t { std::uint8_t lanes[16]; };
            struct uint16x8_t { std::uint16_t lanes[8]; };
            struct uint32x4_t { std::uint32_t lanes[4]; };
            struct uint64x2_t { std::uint64_t lanes[2]; };

            uint8x16_t vld1q_u8(const std::uint8_t *);
            void vst1q_u8(std::uint8_t *, uint8x16_t);
            uint64x2_t vld1q_u64(const std::uint64_t *);
            uint8x16_t vreinterpretq_u8_u64(uint64x2_t);
            uint8x16_t vceqq_u8(uint8x16_t, uint8x16_t);
            uint8x16_t vdupq_n_u8(std::uint8_t);
            uint8x16_t vorrq_u8(uint8x16_t, uint8x16_t);
            uint64x2_t vreinterpretq_u64_u8(uint8x16_t);
            std::uint64_t vgetq_lane_u64(uint64x2_t, int);
            uint8x16_t vmvnq_u8(uint8x16_t);
            uint8x16_t vandq_u8(uint8x16_t, uint8x16_t);
            uint16x8_t vpaddlq_u8(uint8x16_t);
            uint32x4_t vpaddlq_u16(uint16x8_t);
            uint64x2_t vpaddlq_u32(uint32x4_t);
            """
        ),
        encoding="utf-8",
    )
    source = tmp_path / "byte_row_neon_probe.cpp"
    source.write_text(
        '#include "src/cpp/core/algebra/byte_row_packing.hpp"\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-fsyntax-only",
            f"-D{neon_macro}=1",
            "-I",
            str(tmp_path),
            "-I",
            str(ROOT),
            str(source),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def test_stern_dense_matrix_packing_is_exact_and_rejects_nonbinary_bytes(
    tmp_path: Path,
) -> None:
    """Pin the direct native Stern boundary independently of Python validation."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    source = tmp_path / "stern_dense_matrix_packing.cpp"
    binary = tmp_path / "stern_dense_matrix_packing"
    source.write_text(
        textwrap.dedent(
            r"""
            #include <cstddef>
            #include <cstdint>
            #include <stdexcept>
            #include <string>
            #include <vector>

            #include "src/cpp/core/low_weight/low_weight_native_core.hpp"

            int main() {
              const low_weight::Matrix empty_columns =
                  low_weight_native::detail::dense_matrix(
                      {nullptr, 3U, 0U});
              if (empty_columns.rows != 3U || empty_columns.cols != 0U ||
                  empty_columns.words != 0U || !empty_columns.data.empty()) {
                return 4;
              }

              for (std::size_t columns = 0U; columns <= 193U; ++columns) {
                std::vector<std::int8_t> bytes(3U * columns, 0);
                for (std::size_t index = 0U; index < bytes.size(); ++index) {
                  bytes[index] = static_cast<std::int8_t>(
                      ((index * 17U + columns * 5U) % 11U) < 4U);
                }
                low_weight_native::DenseMatrixView view{
                    bytes.data(), 3U, columns};
                const low_weight::Matrix packed =
                    low_weight_native::detail::dense_matrix(view);
                for (std::size_t row = 0U; row < 3U; ++row) {
                  for (std::size_t column = 0U; column < columns; ++column) {
                    if (low_weight::get_bit(packed.row(row), column) !=
                        (bytes[row * columns + column] == 1)) {
                      return 1;
                    }
                  }
                }
              }

              for (const std::int8_t invalid : {std::int8_t{-1},
                                                std::int8_t{2}}) {
                const std::int8_t bytes[] = {1, invalid, 0};
                try {
                  (void)low_weight_native::detail::dense_matrix(
                      {bytes, 1U, 3U});
                } catch (const std::invalid_argument &error) {
                  if (std::string(error.what()) !=
                      "matrix entries must be binary (0 or 1)") {
                    return 2;
                  }
                  continue;
                }
                return 3;
              }
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    compile_result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-march=native",
            "-I",
            str(ROOT),
            str(source),
            "-o",
            str(binary),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert compile_result.returncode == 0, compile_result.stderr
    run_result = subprocess.run(
        [str(binary)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert run_result.returncode == 0, run_result.stderr


def _disassemble(objdump: str, path: Path) -> str:
    return subprocess.run(
        [objdump, "-d", "--no-show-raw-insn", str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout


def test_packed_popcount_wide_kernels_are_probe_gated_only_in_baseline_builds(tmp_path: Path) -> None:
    """Baseline builds reach AVX2/AVX-512 only through the CPU probe; a native build probes only for ISAs its host lacks."""
    compiler = shutil.which("c++") or shutil.which("g++")
    objdump = shutil.which("objdump")
    if compiler is None or objdump is None:
        pytest.skip("a C++17 compiler and objdump are required")
    if platform.machine() not in {"x86_64", "AMD64", "i686", "i386"}:
        pytest.skip("the AVX2 dispatch seam is x86-only")

    source = tmp_path / "packed_popcount_isa_probe.cpp"
    source.write_text(
        textwrap.dedent(
            r"""
            #include <cstddef>
            #include <cstdint>

            #include "src/cpp/core/algebra/packed_popcount.hpp"

            extern "C" int probe_weight(
                const std::uint64_t *row, std::size_t words) {
              return packed_popcount::popcount_words(row, words);
            }

            extern "C" int probe_fused(
                std::uint64_t *dst, const std::uint64_t *src,
                std::size_t words) {
              return packed_popcount::xor_popcount_words(
                  dst, src, words);
            }
            """
        ),
        encoding="utf-8",
    )

    def build(name: str, extra: tuple[str, ...]) -> Path:
        out = tmp_path / name
        result = subprocess.run(
            [compiler, "-std=c++17", "-O3", "-I", str(ROOT), *extra, "-c", str(source), "-o", str(out)],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        return out

    arch_flags = subprocess.run(
        ["bash", str(ROOT / "scripts" / "native_arch_flags.sh"), compiler],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    # Some distributions configure the compiler to emit AVX2 by default.
    baseline_arch = "-march=x86-64" if platform.machine() in {"x86_64", "AMD64"} else "-march=i686"
    baseline = _disassemble(objdump, build("baseline.o", (baseline_arch,)))
    native = _disassemble(objdump, build("native.o", tuple(shlex.split(arch_flags))))
    forced_scalar = _disassemble(objdump, build("scalar.o", (baseline_arch, "-DAUTKIT_DISABLE_EXPLICIT_SIMD=1")))

    # A baseline (portable) object carries the AVX2 and AVX-512 VPOPCNTDQ
    # kernels as isolated target functions behind the OS-aware CPU probe.
    assert "vpshufb" in baseline
    assert "vpsadbw" in baseline
    assert "vpopcntq" in baseline
    symbols = subprocess.run(
        [objdump, "-t", str(tmp_path / "baseline.o")],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    assert "__cpu_model" in symbols or "__cpu_indicator_init" in symbols

    # A host-tuned build compiles the ISAs its host has directly. It probes only for the AVX-512 VPOPCNTDQ kernel,
    # and only when the host lacks it (the probe then returns false); with it, no CPU probe remains.
    native_symbols = subprocess.run(
        [objdump, "-t", str(tmp_path / "native.o")],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    macros = subprocess.run(
        [compiler, "-dM", "-E", *shlex.split(arch_flags), "-x", "c++", "-"],
        input="",
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    native_isas = {name for name in ("__AVX2__", "__AVX512F__", "__AVX512VPOPCNTDQ__") if f"#define {name} " in macros}
    native_avx512_popcount = {"__AVX512F__", "__AVX512VPOPCNTDQ__"} <= native_isas
    probes = "__cpu_model" in native_symbols or "__cpu_indicator_init" in native_symbols
    assert probes is not native_avx512_popcount
    if native_avx512_popcount:
        assert "vpopcntq" in native
    elif "__AVX2__" in native_isas:
        assert "vpshufb" in native and "vpsadbw" in native
    assert native

    # The documented portable escape hatch removes the vector paths entirely.
    for mnemonic in ("vpshufb", "vpsadbw", "ymm", "zmm", "vpopcnt"):
        assert mnemonic not in forced_scalar


def test_packed_popcount_neon_kernels_emit_vector_instructions_on_arm64(tmp_path: Path) -> None:
    """ARM64 builds emit NEON byte-popcount and horizontal/dot-product instructions."""
    compiler = shutil.which("c++") or shutil.which("g++")
    objdump = shutil.which("objdump")
    if compiler is None or objdump is None:
        pytest.skip("a C++17 compiler and objdump are required")
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        pytest.skip("the NEON instruction check is ARM64-only")

    source = tmp_path / "packed_popcount_neon_probe.cpp"
    source.write_text(
        textwrap.dedent(
            r"""
            #include <cstddef>
            #include <cstdint>

            #include "src/cpp/core/algebra/packed_popcount.hpp"

            extern "C" int probe_weight(
                const std::uint64_t *row, std::size_t words) {
              return packed_popcount::popcount_words(row, words);
            }

            extern "C" int probe_fused(
                std::uint64_t *dst, const std::uint64_t *src,
                std::size_t words) {
              return packed_popcount::xor_popcount_words(
                  dst, src, words);
            }
            """
        ),
        encoding="utf-8",
    )

    arch_flags = _native_arch_flags(compiler)
    out = tmp_path / "neon_native.o"
    result = subprocess.run(
        [compiler, "-std=c++17", "-O3", "-I", str(ROOT), *arch_flags, "-c", str(source), "-o", str(out)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    disasm = _disassemble(objdump, out)
    assert any(tok in disasm for tok in ("cnt.16b", "cnt.8b", "\tcnt\t", "cnt\tv"))
    assert any(tok in disasm for tok in ("eor.16b", "eor.8b", "\teor\t", "eor\tv"))
    assert any(tok in disasm for tok in ("uaddlv", "udot", "uadalp"))


def test_avx512_and_avx2_kernels_compile_across_all_dispatchers(tmp_path: Path) -> None:
    """Type-check and compile-check every AVX2 and AVX-512 kernel across all four dispatchers."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")

    target_flags: list[str] = []
    machine = platform.machine().lower()
    if machine not in {"x86_64", "amd64"}:
        if platform.system() == "Darwin":
            target_flags = ["-target", "x86_64-apple-darwin"]
        else:
            pytest.skip("x86_64 compilation target is unavailable on this host")

    source = tmp_path / "x86_all_simd_probe.cpp"
    source.write_text(
        textwrap.dedent(
            r"""
            #include <cstddef>
            #include <cstdint>

            #include "src/cpp/core/algebra/byte_row_packing.hpp"
            #include "src/cpp/core/algebra/packed_block_support.hpp"
            #include "src/cpp/core/algebra/packed_popcount.hpp"
            #include "src/cpp/core/algebra/packed_words.hpp"

            extern "C" int probe_all(
                std::uint64_t *dst, const std::uint64_t *src,
                const std::uint8_t *bytes, std::uint8_t *out_bytes,
                std::uint64_t *hist, std::size_t words, int cap) {
              packed_words::xor_words(dst, src, words);
              int acc = packed_popcount::popcount_words(dst, words);
              acc += packed_popcount::or_popcount_words(dst, src, words);
              acc += packed_popcount::xor_popcount_words(dst, src, words);
              acc += packed_popcount::popcount_words_capped(dst, words, cap);
              acc += packed_popcount::xor_popcount_words_capped(dst, src, words, cap);
              packed_popcount::for_each_xor_popcount_below_cap<1U>(
                  dst, src, words, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_xor_popcount_below_cap<2U>(
                  dst, src, words / 2U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_xor_popcount_below_cap<3U>(
                  dst, src, words / 3U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_xor_popcount_below_cap<4U>(
                  dst, src, words / 4U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_xor_popcount_below_cap<8U>(
                  dst, src, words / 8U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_pauli_xor_popcount_below_cap<1U>(
                  dst, src, words / 2U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_pauli_xor_popcount_below_cap<2U>(
                  dst, src, words / 4U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_pauli_xor_popcount_below_cap<3U>(
                  dst, src, words / 6U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_pauli_xor_popcount_below_cap<4U>(
                  dst, src, words / 8U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              packed_popcount::for_each_pauli_xor_popcount_below_cap<8U>(
                  dst, src, words / 16U, cap, [&](std::size_t hit) { acc += static_cast<int>(hit); });
              acc += static_cast<int>(packed_popcount::accumulate_weight_histogram_x86<1U, false>(
                  dst, src, bytes, words, 0, hist, 128U, cap, true,
                  [&](std::size_t at, int w) { acc += static_cast<int>(at) + w; }));
              acc += static_cast<int>(packed_popcount::accumulate_weight_histogram_x86<2U, false>(
                  dst, src, bytes, words / 2U, 0, hist, 128U, cap, true,
                  [&](std::size_t at, int w) { acc += static_cast<int>(at) + w; }));
              acc += static_cast<int>(packed_popcount::accumulate_weight_histogram_x86<3U, false>(
                  dst, src, bytes, words / 3U, 0, hist, 192U, cap, true,
                  [&](std::size_t at, int w) { acc += static_cast<int>(at) + w; }));
              acc += static_cast<int>(packed_popcount::accumulate_weight_histogram_x86<4U, true>(
                  dst, src, bytes, words / 8U, 0, hist, 512U, cap, false,
                  [&](std::size_t at, int w) { acc += static_cast<int>(at) + w; }));
              acc += static_cast<int>(packed_popcount::accumulate_weight_histogram_x86<8U, true>(
                  dst, src, bytes, words / 16U, 0, hist, 512U, cap, false,
                  [&](std::size_t at, int w) { acc += static_cast<int>(at) + w; }));
              packed_block_support::Geometry g2(words * 64U, 2);
              acc += packed_block_support::support_weight_capped(dst, src, g2, cap);
              const auto hs2 = packed_block_support::hamming_and_support(dst, words * 64U, 2);
              acc += hs2.hamming + hs2.block_support;
              packed_block_support::Geometry g3(words * 192U, 3);
              acc += packed_block_support::support_weight_capped(dst, src, g3, cap);
              const auto hs3 = packed_block_support::hamming_and_support(dst, words * 192U, 3);
              acc += hs3.hamming + hs3.block_support;
              if (!byte_pack::has_nonbinary_byte(bytes, words * 64U)) {
                byte_pack::pack_byte_row(
                    bytes, words * 64U, words * 64U, dst,
                    byte_pack::BinaryBytePolicy::RequireZeroOrOne);
                byte_pack::unpack_row(dst, words * 64U, out_bytes);
              }
              return acc;
            }
            """
        ),
        encoding="utf-8",
    )

    for isa_name, march in (
        ("portable", "-march=x86-64-v2"),
        ("avx2", "-march=x86-64-v3"),
        ("avx512", "-march=icelake-server"),
    ):
        obj = tmp_path / f"{isa_name}.o"
        res = subprocess.run(
            [compiler, "-std=c++17", "-O3", *target_flags, march, "-I", str(ROOT), "-c", str(source), "-o", str(obj)],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, res.stderr
        objdump = shutil.which("objdump")
        if objdump is not None:
            disasm = _disassemble(objdump, obj)
            if isa_name == "avx512":
                assert "zmm" in disasm and "vpopcntq" in disasm and "vpternlogq" in disasm
            else:
                assert "ymm" in disasm


def _native_arch_flags(compiler: str) -> list[str]:
    flags = subprocess.run(
        ["bash", str(ROOT / "scripts" / "native_arch_flags.sh"), compiler],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return shlex.split(flags)


@pytest.mark.parametrize(
    ("native_tuning", "disable_explicit_simd", "sanitize"),
    [(True, False, False), (True, True, False), (False, False, False), (False, True, False), (False, False, True)],
    ids=["native-explicit", "native-autovectorized", "baseline-dispatch", "portable-scalar", "asan-ubsan"],
)
def test_packed_kernels_match_bit_references_in_every_build(
    tmp_path: Path, native_tuning: bool, disable_explicit_simd: bool, sanitize: bool
) -> None:
    """Run the differential harness over word, count, block-support and RREF kernels in each build."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    flags = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"] if sanitize else ["-O3"]
    flags += _native_arch_flags(compiler) if native_tuning else []
    flags += ["-DAUTKIT_DISABLE_EXPLICIT_SIMD=1"] if disable_explicit_simd else []
    binary = compile_cpp(
        ROOT / "src/cpp/tests/packed_simd_main.cpp", tmp_path / "packed_simd", flags=flags, timeout=120
    )
    run_native([binary], timeout=120)


@pytest.mark.parametrize("disable_explicit_simd", [False, True], ids=["auto", "scalar-source"])
def test_packed_kernels_execute_inside_openmp_workers(tmp_path: Path, disable_explicit_simd: bool) -> None:
    """Run the independent word/count oracle with production OpenMP enabled."""
    compiler, flags, libraries = _openmp_toolchain()
    source = tmp_path / "packed_openmp.cpp"
    source.write_text(
        "#define main packed_kernel_oracle\n"
        '#include "src/cpp/tests/packed_simd_main.cpp"\n'
        "#undef main\n#include <omp.h>\n"
        "int main() {\n"
        "  omp_set_dynamic(0);\n"
        "  int errors = 0, workers = 0;\n"
        "  #pragma omp parallel num_threads(2) reduction(+:errors)\n"
        "  {\n"
        "    #pragma omp single\n"
        "    workers = omp_get_num_threads();\n"
        "    errors += packed_kernel_oracle();\n"
        "  }\n"
        "  return workers == 2 ? errors : 99;\n"
        "}\n"
    )
    binary = tmp_path / "packed_openmp"
    macro = ["-DAUTKIT_DISABLE_EXPLICIT_SIMD=1"] if disable_explicit_simd else []
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            *flags,
            *macro,
            "-I",
            str(ROOT),
            "-I",
            str(ROOT / "src/cpp/core"),
            str(source),
            *libraries,
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=60)


@pytest.mark.medium
def test_random_ge_materialization_respects_worker_budget_and_releases_packed_rows(tmp_path: Path) -> None:
    """Exercise production dense materialization under ambient and nested OpenMP."""
    compiler, flags, libraries = _openmp_toolchain()
    binary = tmp_path / "random_ge_materialization"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O1",
            "-pthread",
            *flags,
            "-I",
            str(ROOT / "src/cpp/core"),
            "-I",
            str(ROOT / "src/cpp/cli"),
            "-I",
            str(ROOT / "src/cpp/bindings"),
            str(ROOT / "src/cpp/tests/random_ge_materialization_main.cpp"),
            *libraries,
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=60)
