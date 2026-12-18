#!/usr/bin/env bash
# Print compile flags that violate a redistributable PORTABLE build.
set -euo pipefail

joined="${1:-}"
read -r -a flags <<< "${joined}"
forwarded_assembler=0
forwarded_linker=0
for flag in "${flags[@]}"; do
  # This helper intentionally does not eval shell syntax.  Quoted/escaped
  # tokens would be normalized by the eventual recipe shell and could hide an
  # ISA selector from a whitespace-only scan, so a portable build rejects such
  # ambiguous flag text instead of guessing how another shell will parse it.
  if [[ "${flag}" == *"'"* || "${flag}" == *'"'* || "${flag}" == *\\* ]]; then
    printf '%s\n' "${flag}"
    continue
  fi
  if [[ "${forwarded_assembler}" == "1" ]]; then
    case "${flag}" in
      -march=*|march=*|-mcpu=*|mcpu=*|-mtune=*|mtune=*|\
      -mavx*|mavx*|-msse*|msse*|-mneon*|mneon*|-msimd*|msimd*|\
      -mfpu=*|mfpu=*|-mfloat-abi=*|mfloat-abi=*)
        printf '%s\n' "-Xassembler ${flag}"
        ;;
    esac
    forwarded_assembler=0
  fi
  if [[ "${forwarded_linker}" == "1" ]]; then
    case "${flag}" in
      -plugin-opt=-march=*|-plugin-opt=-mcpu=*|-plugin-opt=-mtune=*|\
      -plugin-opt=-mattr=*|-plugin-opt=-mavx*|-plugin-opt=-msse*|\
      -plugin-opt=-mneon*|-plugin-opt=-msimd*)
        printf '%s\n' "-Xlinker ${flag}"
        ;;
    esac
    forwarded_linker=0
  fi
  # The documented portable x86-64 baseline (scripts/native_arch_flags.sh
  # --portable) is a redistributable ISA level, not host tuning, whether it is
  # named or spelled out feature by feature.
  case "${flag}" in
    -march=x86-64-v2|-mcx16|-msahf|-mpopcnt|-msse3|-mssse3|-msse4.1|-msse4.2)
      continue
      ;;
  esac
  case "${flag}" in
    -march|-mcpu|-mtune|-mfpu|-mattr|\
    -march=*|-mcpu=*|-mtune=*|-mfpu=*|\
    -mavx*|-msse*|-mneon*|-msimd*|-maltivec*|-mvsx*|-mbmi*|-mpopcnt|\
    -mattr=*|\
    -maes|-mpclmul*|-mfma*|-msha*|-mrdrnd|-mrdseed|-madx|-mgfni|\
    -mvpclmulqdq|-mclflushopt|-mclwb|-mwaitpkg|\
    -mno-avx*|-mno-sse*|-mno-neon*|-mno-simd*|-mno-altivec*|-mno-vsx*|\
    /arch:*|-xHost|-xhost|-x[A-Z]*|-x[0-9]*|-ax*|-Xarch_*|@*|\
    -Wa,*march=*|-Wa,*mcpu=*|-Wa,*mtune=*|-Wa,*mavx*|-Wa,*msse*|\
    -Wa,*mneon*|-Wa,*msimd*|-Wa,*mfpu=*|-Wa,*mfloat-abi=*|\
    -Xassembler=*march=*|-Xassembler=*mcpu=*|-Xassembler=*mtune=*|\
    -Xassembler=*mavx*|-Xassembler=*msse*|-Xassembler=*mneon*|\
    -Wl,*-march=*|-Wl,*-mcpu=*|-Wl,*-mtune=*|-Wl,*-mattr=*|\
    -Wl,*-mavx*|-Wl,*-msse*|-Wl,*-mneon*|-Wl,*-msimd*|\
    -target-feature|-target-cpu)
      printf '%s\n' "${flag}"
      ;;
  esac
  if [[ "${flag}" == "-Xassembler" ]]; then
    forwarded_assembler=1
  fi
  if [[ "${flag}" == "-Xlinker" ]]; then
    forwarded_linker=1
  fi
done
