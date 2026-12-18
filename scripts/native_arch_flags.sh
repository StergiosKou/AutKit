#!/usr/bin/env bash
# Print safe host-tuning flags for the target selected by a C/C++ compiler.
#
# With --portable, print the redistributable baseline instead: x86-64 targets
# get x86-64-v2 (every x86-64 CPU since 2009; it provides POPCNT and SSE4.2),
# as -march=x86-64-v2 or, for a compiler without that name (GCC before 11,
# Clang before 12), as the same level spelled out flag by flag. A compiler that
# accepts neither builds plain x86-64, and the script says so on stderr. Every
# other target gets no flags.
set -euo pipefail

portable=0
if [[ "${1:-}" == "--portable" ]]; then
  portable=1
  shift
fi

if [[ "$#" -eq 0 ]]; then
  set -- "${CXX:-c++}"
fi

# CC/CXX commonly contains a launcher plus compiler (for example
# "ccache clang++"). Script callers pass that value as one shell argument so
# flags and paths are not reinterpreted by the caller; split the simple
# whitespace-delimited compiler command here before probing it.
compiler=("$@")
if [[ "$#" -eq 1 && "$1" == *[[:space:]]* ]]; then
  read -r -a compiler <<< "$1"
fi
if [[ "${#compiler[@]}" -eq 0 ]]; then
  compiler=(c++)
fi

# AUTKIT_COMPILER_TARGET overrides -dumpmachine without changing the compiler command.
target="${AUTKIT_COMPILER_TARGET:-}"
if [[ -z "${target}" ]]; then
  target="$("${compiler[@]}" -dumpmachine 2>/dev/null || true)"
fi
if [[ -z "${target}" ]]; then
  # A failed compiler probe provides no evidence about its code-generation
  # target. Host-native flags would be unsafe for a missing compiler or a
  # cross-compiler wrapper, so fail closed with an empty flag set.
  exit 0
fi
target="$(printf '%s' "${target}" | tr '[:upper:]' '[:lower:]')"
if [[ "${portable}" == "1" ]]; then
  case "${target}" in
    x86_64*|amd64*)
      accepts() {
        "${compiler[@]}" "$@" -fsyntax-only -x c++ - <<<'int x;' >/dev/null 2>&1
      }
      # x86-64-v2 named feature by feature: CMPXCHG16B, LAHF/SAHF, POPCNT, SSE3, SSSE3, SSE4.1, SSE4.2.
      v2_spelled=(-mcx16 -msahf -mpopcnt -msse3 -mssse3 -msse4.1 -msse4.2)
      if accepts -march=x86-64-v2; then
        printf '%s\n' '-march=x86-64-v2'
      elif accepts "${v2_spelled[@]}"; then
        printf '%s\n' "${v2_spelled[*]}"
      else
        echo "native_arch_flags: ${compiler[*]} accepts neither -march=x86-64-v2 nor ${v2_spelled[*]}; building for plain x86-64" >&2
      fi
      ;;
  esac
  exit 0
fi
host="${AUTKIT_HOST_ARCH:-$(uname -m 2>/dev/null || true)}"
host="$(printf '%s' "${host}" | tr '[:upper:]' '[:lower:]')"

target_arch=""
case "${target}" in
  aarch64*|arm64*) target_arch="arm64" ;;
  armv[4-9]*|arm-*) target_arch="arm32" ;;
  x86_64*|amd64*) target_arch="x86_64" ;;
  i?86*) target_arch="x86_32" ;;
  riscv64*) target_arch="riscv64" ;;
  powerpc64le*|ppc64le*) target_arch="ppc64le" ;;
  powerpc64*|ppc64*) target_arch="ppc64" ;;
  s390x*) target_arch="s390x" ;;
esac
host_arch=""
case "${host}" in
  aarch64*|arm64*) host_arch="arm64" ;;
  armv[4-9]*|arm-*) host_arch="arm32" ;;
  x86_64*|amd64*) host_arch="x86_64" ;;
  i?86*) host_arch="x86_32" ;;
  riscv64*) host_arch="riscv64" ;;
  powerpc64le*|ppc64le*) host_arch="ppc64le" ;;
  powerpc64*|ppc64*) host_arch="ppc64" ;;
  s390x*) host_arch="s390x" ;;
esac
if [[ -z "${target_arch}" || "${target_arch}" != "${host_arch}" ]]; then
  # Emit host-tuning flags only when target and host ISA widths match
  # (excluding x86-32/x86-64 and ARM32/AArch64 cross builds).
  exit 0
fi

# Architecture equality is insufficient: a same-family MinGW, Darwin, Android,
# or alternate-libc cross compiler still must not consume build-host `native`
# selection. Classify the target OS/ABI and compare it with the running host.
target_platform=""
case "${target}" in
  *android*) target_platform="android" ;;
  *linux*musl*) target_platform="linux-musl" ;;
  *linux*gnu*|*-gnu*) target_platform="linux-gnu" ;;
  *apple*ios*|*apple*tvos*|*apple*watchos*) target_platform="apple-mobile" ;;
  *apple*darwin*) target_platform="darwin" ;;
  *mingw*|*windows*|*msvc*) target_platform="windows" ;;
  *freebsd*) target_platform="freebsd" ;;
esac
host_platform="${AUTKIT_HOST_PLATFORM:-}"
if [[ -z "${host_platform}" ]]; then
  host_os="$(uname -s 2>/dev/null | tr '[:upper:]' '[:lower:]')"
  case "${host_os}" in
    linux)
      ldd_version="$(ldd --version 2>&1 || true)"
      if grep -qi musl <<< "${ldd_version}"; then
        host_platform="linux-musl"
      elif grep -Eqi 'glibc|gnu libc|gnu c library' <<< "${ldd_version}"; then
        host_platform="linux-gnu"
      elif compgen -G "/lib/ld-musl-*.so*" >/dev/null 2>&1; then
        host_platform="linux-musl"
      elif getconf GNU_LIBC_VERSION >/dev/null 2>&1; then
        host_platform="linux-gnu"
      fi
      ;;
    darwin) host_platform="darwin" ;;
    mingw*|msys*|cygwin*) host_platform="windows" ;;
    freebsd) host_platform="freebsd" ;;
  esac
fi
host_platform="$(printf '%s' "${host_platform}" | tr '[:upper:]' '[:lower:]')"
if [[ -z "${target_platform}" || "${target_platform}" != "${host_platform}" ]]; then
  exit 0
fi

accepts_native() {
  "${compiler[@]}" "$@" -fsyntax-only -x c++ - <<<'int x;' >/dev/null 2>&1
}

case "${target_arch}" in
  arm64|arm32|ppc64le|ppc64)
    # Apple clang, AArch64 GCC/clang, and PowerPC GCC/clang select the host CPU through -mcpu.
    printf '%s\n' '-mcpu=native'
    ;;
  x86_64|x86_32|s390x)
    printf '%s\n' '-march=native -mtune=native'
    ;;
  riscv64)
    if accepts_native -mcpu=native; then
      printf '%s\n' '-mcpu=native'
    elif accepts_native -march=native; then
      printf '%s\n' '-march=native'
    fi
    ;;
  *)
    # Unknown compiler targets stay correct and portable rather than receiving
    # an architecture-family flag whose spelling or semantics may differ.
    ;;
esac
