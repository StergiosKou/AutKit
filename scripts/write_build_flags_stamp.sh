#!/usr/bin/env bash
# Atomically update a build-input stamp only when its effective identity changes.
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "usage: write_build_flags_stamp.sh OUTPUT" >&2
  exit 2
fi

output="$1"
tmp="${output}.tmp.$$"
trap 'rm -f -- "${tmp}"' EXIT

coarse_make_timestamp_guard="${AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD:-0}"
case "${coarse_make_timestamp_guard}" in
  0|1) ;;
  *)
    echo "AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD must be 0 or 1" >&2
    exit 2
    ;;
esac

compiler_text="${CXX_VALUE:-c++}"
read -r -a compiler <<< "${compiler_text}"
if [[ "${#compiler[@]}" -eq 0 ]]; then
  compiler=(c++)
fi

{
  printf 'schema=autkit-native-build-input-v1\n'
  printf 'compiler_command=%s\n' "${compiler_text}"
  printf 'cppflags=%s\n' "${CPPFLAGS_VALUE:-}"
  printf 'base_cxxflags=%s\n' "${BASE_CXXFLAGS_VALUE:-}"
  printf 'arch_cxxflags=%s\n' "${ARCH_CXXFLAGS_VALUE:-}"
  printf 'cxxflags=%s\n' "${CXXFLAGS_VALUE:-}"
  printf 'production_cxxflags=%s\n' "${PRODUCTION_CXXFLAGS_VALUE:-}"
  printf 'ldflags=%s\n' "${LDFLAGS_VALUE:-}"
  printf 'ldlibs=%s\n' "${LDLIBS_VALUE:-}"
  printf 'portable=%s\n' "${PORTABLE_VALUE:-0}"
  printf 'openmp=%s\n' "${OPENMP_VALUE:-0}"
  printf 'extra_identity=%s\n' "${EXTRA_IDENTITY_VALUE:-}"
  printf 'compiler_target=%s\n' \
    "$("${compiler[@]}" -dumpmachine 2>/dev/null || true)"
  printf 'compiler_version=%s\n' \
    "$("${compiler[@]}" --version 2>/dev/null | sed -n '1p' || true)"
  if [[ -n "${ARCH_CXXFLAGS_VALUE:-}" && "${PORTABLE_VALUE:-0}" != "1" ]]; then
    printf 'host_kernel=%s\n' "$(uname -srm 2>/dev/null || true)"
    if [[ -r /proc/cpuinfo ]]; then
      awk '
        /^(model name|flags|Features|CPU implementer|CPU part)[[:space:]]*:/ {
          print "host_cpu=" $0
          seen[$1] = 1
          count += 1
          if (count >= 3) exit
        }
      ' /proc/cpuinfo
    elif command -v sysctl >/dev/null 2>&1; then
      printf 'host_cpu=%s\n' \
        "$(sysctl -n machdep.cpu.brand_string machdep.cpu.features hw.optional.arm64 2>/dev/null || true)"
    fi
  fi
} > "${tmp}"

if [[ -f "${output}" ]] && cmp -s -- "${tmp}" "${output}"; then
  exit 0
fi

# GNU make 3.81, still shipped by macOS, compares mtimes at one-second
# resolution. On a changed existing stamp, wait for the next second before
# replacing it so every dependent is invalidated in this same make run. The
# guard is disabled for newer make versions and unchanged stamps never wait.
if [[ "${coarse_make_timestamp_guard}" == "1" && -f "${output}" ]]; then
  change_second="$(date +%s)"
  while [[ "$(date +%s)" -le "${change_second}" ]]; do
    sleep 0.02
  done
  # The temporary file was written before the wait; refresh its own mtime so
  # the atomic rename carries the new second to the final stamp.
  touch -- "${tmp}"
fi
mv -f -- "${tmp}" "${output}"
trap - EXIT
