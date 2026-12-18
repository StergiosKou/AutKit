#!/usr/bin/env bash
# Build or stage the local nauty development artifacts used by native graph backends.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

first_portability_breaking_flag() {
  local joined="$*"
  bash "${ROOT_DIR}/scripts/find_machine_specific_flags.sh" "${joined}" |
    sed -n '1p'
}

# In portable source builds this script is also used as the configured C
# compiler.  Checking the real argv here makes GNU make variable expansion,
# continuation lines, target-specific flags, and `override CFLAGS` unable to
# hide an ISA option from the portability policy.
if [[ "${AUTKIT_NAUTY_CC_GUARD:-0}" == "1" ]]; then
  real_cc="${AUTKIT_NAUTY_REAL_CC:-}"
  guard_log="${AUTKIT_NAUTY_CC_GUARD_LOG:-}"
  [[ -n "${real_cc}" && -n "${guard_log}" ]] || {
    echo "nauty portable compiler guard is missing its real compiler or invocation log" >&2
    exit 86
  }
  forbidden_flag="$(first_portability_breaking_flag "${real_cc}" "$@" || true)"
  if [[ -n "${forbidden_flag}" ]]; then
    echo "nauty portable compiler guard rejected machine-specific flag ${forbidden_flag}" >&2
    exit 86
  fi
  printf 'invoked\n' >> "${guard_log}"
  read -r -a real_cc_argv <<< "${real_cc}"
  [[ "${#real_cc_argv[@]}" -gt 0 ]] || {
    echo "nauty portable compiler guard received an empty compiler command" >&2
    exit 86
  }
  exec "${real_cc_argv[@]}" "$@"
fi

NAUTY_NATIVE_ARCH_FLAGS="$(
  bash "${ROOT_DIR}/scripts/native_arch_flags.sh" "${CC:-cc}"
)"
# The redistributable baseline the rest of a portable build uses: x86-64-v2 on
# x86-64, no flags elsewhere.
NAUTY_PORTABLE_ARCH_FLAGS="$(
  bash "${ROOT_DIR}/scripts/native_arch_flags.sh" --portable "${CC:-cc}"
)"
PREFIX="${PREFIX:-${ROOT_DIR}/third_party/local}"
SRC_ROOT="${SRC_ROOT:-${ROOT_DIR}/third_party/src}"
JOBS="${JOBS:-}"
if [[ -z "${JOBS}" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
  else
    JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  fi
fi

NAUTY_VERSION="${NAUTY_VERSION:-2_9_3}"
NAUTY_DIRNAME="${NAUTY_DIRNAME:-nauty${NAUTY_VERSION}}"
NAUTY_SHA256="${NAUTY_SHA256:-}"
# The pinned release archive ships in the repository (Apache-2.0; COPYRIGHT and
# LICENSE-2.0.txt sit beside it), so a build needs no network.
NAUTY_BUNDLED_ARCHIVE="${NAUTY_BUNDLED_ARCHIVE:-${ROOT_DIR}/third_party/nauty/${NAUTY_DIRNAME}.tar.gz}"
if [[ -z "${NAUTY_SHA256}" && "${NAUTY_DIRNAME}" == "nauty2_9_3" ]]; then
  NAUTY_SHA256="9fc4edae04f88a0f5883985be3b39cf7f898fd6cc96e96b9ee25452743cc1b5b"
fi
NAUTY_SRC="${NAUTY_SRC:-}"
MODE="${MODE:-auto}"
NAUTY_PORTABLE="${NAUTY_PORTABLE:-0}"
PYTHON_BIN="${PYTHON:-python3}"
NAUTY_CFLAGS_EXPLICIT=0
if [[ "${NAUTY_CFLAGS+x}" == "x" ]]; then
  NAUTY_CFLAGS_EXPLICIT=1
fi
NAUTY_CFLAGS_EFFECTIVE=""
NAUTY_WORDSIZE_EFFECTIVE="${NAUTY_WORDSIZE:-16}"
NAUTY_BUILD_MODE_REQUESTED=""
NAUTY_BUILD_MODE_EFFECTIVE=""
NAUTY_BUILD_MODE_STAMP=""
NAUTY_CONFIGURE_MODE_ARGS=()
NAUTY_CONFIGURED_CFLAGS_EFFECTIVE=""
NAUTY_STAMP_SCHEMA="autkit-nauty-artifacts-v4"

usage() {
  cat <<EOF
Usage: ./scripts/build_nauty.sh [options]

Build or stage the nauty headers, library and Traces
headers used by bin/graph_aut and the Python native graph extensions.

Default behavior:
1. reuse explicit --nauty-src if provided
2. reuse the pinned release's sources under third_party/src when this script
   extracted them from the verified archive (any nauty* directory there with
   --mode source)
3. verify and extract the bundled third_party/nauty archive, replacing an
   unverified directory of the pinned name, then build it

Options:
  --mode <mode>         Resolution mode: auto, source, check.
  --check               Report whether required graph-aut artifacts exist.
  --check-link-compatible
                        Verify staged artifact integrity and link-mode/wordsize
                        compatibility without requiring identical build flags.
  --nauty-src <dir>     Use an existing nauty source directory.
  --prefix <dir>        Install/staging prefix (default: third_party/local).
  --src-root <dir>      Source cache directory (default: third_party/src).
  --jobs <n>            Parallel build jobs.
  --portable            Build source without host-specific native arch flags.
  --native              Build source with target-aware host tuning (default).
  --help                Show this message.

Environment overrides:
  PREFIX, SRC_ROOT, JOBS, MODE, NAUTY_PORTABLE
  NAUTY_VERSION, NAUTY_DIRNAME, NAUTY_SHA256, NAUTY_BUNDLED_ARCHIVE,
  NAUTY_SRC,
  NAUTY_CFLAGS (default includes -fPIC so Python native graph extensions can link),
  NAUTY_WORDSIZE (16, 32, 64, or 128; default 16)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --check)
      MODE="check"
      shift
      ;;
    --check-link-compatible)
      MODE="check-link-compatible"
      shift
      ;;
    --nauty-src)
      NAUTY_SRC="$2"
      shift 2
      ;;
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --src-root)
      SRC_ROOT="$2"
      shift 2
      ;;
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    --portable)
      NAUTY_PORTABLE=1
      shift
      ;;
    --native)
      NAUTY_PORTABLE=0
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${NAUTY_PORTABLE}" in
  0)
    NAUTY_BUILD_MODE_REQUESTED="native"
    ;;
  1)
    NAUTY_BUILD_MODE_REQUESTED="portable"
    ;;
  *)
    echo "Invalid NAUTY_PORTABLE=${NAUTY_PORTABLE}; expected 0 or 1" >&2
    exit 2
    ;;
esac

if [[ "${NAUTY_CFLAGS_EXPLICIT}" == "1" ]]; then
  NAUTY_CFLAGS_EFFECTIVE="${NAUTY_CFLAGS}"
  if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
    NAUTY_BUILD_MODE_EFFECTIVE="portable-custom"
  else
    NAUTY_BUILD_MODE_EFFECTIVE="custom"
  fi
elif [[ "${NAUTY_PORTABLE}" == "1" ]]; then
  NAUTY_CFLAGS_EFFECTIVE="-O3 -DNDEBUG -fPIC${NAUTY_PORTABLE_ARCH_FLAGS:+ ${NAUTY_PORTABLE_ARCH_FLAGS}}"
  NAUTY_BUILD_MODE_EFFECTIVE="portable"
else
  NAUTY_CFLAGS_EFFECTIVE="-O3 -DNDEBUG -fPIC${NAUTY_NATIVE_ARCH_FLAGS:+ ${NAUTY_NATIVE_ARCH_FLAGS}}"
  NAUTY_BUILD_MODE_EFFECTIVE="native"
fi

if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
  # Nauty's configure independently probes the build host and appends
  # -mpopcnt/-march=native through MORECFLAGS unless those probes are disabled.
  # Always pass --enable-generic so -march=native is never injected. Omit
  # --disable-popcnt where the baseline makes hardware popcount pay: portable
  # CFLAGS that guarantee POPCNT (the x86-64-v2 baseline or -mpopcnt), and
  # Apple arm64, whose default target is tuned for Apple cores and runs dense
  # nauty about three times faster with it. Generic arm64 keeps nauty's table
  # lookup, which measured faster than the armv8-a popcount sequence on
  # Neoverse cores. AUTKIT_COMPILER_TARGET overrides -dumpmachine, as in
  # native_arch_flags.sh.
  nauty_target="${AUTKIT_COMPILER_TARGET:-}"
  if [[ -z "${nauty_target}" ]]; then
    read -r -a nauty_cc_argv <<< "${CC:-cc}"
    nauty_target="$("${nauty_cc_argv[@]}" -dumpmachine 2>/dev/null || true)"
  fi
  nauty_target="$(printf '%s' "${nauty_target}" | tr '[:upper:]' '[:lower:]')"
  case " ${NAUTY_CFLAGS_EFFECTIVE} " in
    *" -march=x86-64-v2 "*|*" -mpopcnt "*)
      NAUTY_CONFIGURE_MODE_ARGS=(--enable-generic)
      ;;
    *)
      case "${nauty_target}" in
        arm64-apple-*|aarch64-apple-*) NAUTY_CONFIGURE_MODE_ARGS=(--enable-generic) ;;
        *) NAUTY_CONFIGURE_MODE_ARGS=(--enable-generic --disable-popcnt) ;;
      esac
      ;;
  esac
fi

if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
  forbidden_portable_flag="$(
    first_portability_breaking_flag "${CC:-cc}" "${NAUTY_CFLAGS_EFFECTIVE}" || true
  )"
  if [[ -n "${forbidden_portable_flag}" ]]; then
    echo "Portable nauty builds cannot use machine-specific compiler flag ${forbidden_portable_flag}" >&2
    exit 2
  fi
fi
NAUTY_BUILD_MODE_STAMP="${PREFIX}/.autkit-nauty-build-mode"

say() {
  printf '[build-nauty] %s\n' "$*"
}

die() {
  say "error: $*" >&2
  exit 1
}

artifact_build_mode() {
  if artifact_stamp_is_valid; then
    sed -n '2s/^mode=//p' "${NAUTY_BUILD_MODE_STAMP}"
  else
    printf '%s\n' "unknown"
  fi
}

sha256_file() {
  "${PYTHON_BIN}" -c \
    'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
    "$1"
}

sha256_text() {
  printf '%s' "$1" | "${PYTHON_BIN}" -c \
    'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
}

artifact_stamp_content() {
  local mode="$1"
  local requested_cflags_sha256="${2:-}"
  local library_sha256
  local nauty_header_sha256
  local sparse_header_sha256
  local traces_header_sha256
  library_sha256="$(sha256_file "${PREFIX}/lib/libnautyS.a")" || return 1
  nauty_header_sha256="$(sha256_file "${PREFIX}/include/nauty.h")" || return 1
  sparse_header_sha256="$(sha256_file "${PREFIX}/include/nausparse.h")" || return 1
  traces_header_sha256="$(sha256_file "${PREFIX}/include/traces.h")" || return 1
  if [[ -z "${requested_cflags_sha256}" ]]; then
    requested_cflags_sha256="$(sha256_text "${NAUTY_CFLAGS_EFFECTIVE}")" || return 1
  fi
  printf '%s\n' \
    "schema=${NAUTY_STAMP_SCHEMA}" \
    "mode=${mode}" \
    "wordsize=${NAUTY_WORDSIZE_EFFECTIVE}" \
    "requested_cflags_sha256=${requested_cflags_sha256}" \
    "libnautyS_sha256=${library_sha256}" \
    "nauty_h_sha256=${nauty_header_sha256}" \
    "nausparse_h_sha256=${sparse_header_sha256}" \
    "traces_h_sha256=${traces_header_sha256}"
}

artifact_stamp_is_valid() {
  artifact_stamp_is_self_consistent || return 1
  local recorded_cflags_sha256
  recorded_cflags_sha256="$(sed -n '4s/^requested_cflags_sha256=//p' "${NAUTY_BUILD_MODE_STAMP}")"
  [[ "${recorded_cflags_sha256}" == "$(sha256_text "${NAUTY_CFLAGS_EFFECTIVE}")" ]]
}

artifact_stamp_is_self_consistent() {
  [[ -f "${NAUTY_BUILD_MODE_STAMP}" ]] || return 1
  have_nauty_dev_artifacts || return 1
  local actual
  local expected
  local mode
  local recorded_cflags_sha256
  actual="$(< "${NAUTY_BUILD_MODE_STAMP}")"
  [[ "${actual}" == "schema=${NAUTY_STAMP_SCHEMA}"$'\n'* ]] || return 1
  mode="$(sed -n '2s/^mode=//p' "${NAUTY_BUILD_MODE_STAMP}")"
  case "${mode}" in
    native|custom|portable|portable-custom) ;;
    *) return 1 ;;
  esac
  recorded_cflags_sha256="$(sed -n '4s/^requested_cflags_sha256=//p' "${NAUTY_BUILD_MODE_STAMP}")"
  [[ "${recorded_cflags_sha256}" =~ ^[0-9a-f]{64}$ ]] || return 1
  expected="$(artifact_stamp_content "${mode}" "${recorded_cflags_sha256}")" || return 1
  [[ "${actual}" == "${expected}" ]]
}

record_artifact_build_mode() {
  local mode="$1"
  local temp_stamp="${NAUTY_BUILD_MODE_STAMP}.tmp.$$"
  artifact_stamp_content "${mode}" > "${temp_stamp}"
  mv -f "${temp_stamp}" "${NAUTY_BUILD_MODE_STAMP}"
}

requested_build_mode_is_compatible() {
  local artifact_mode
  artifact_mode="$(artifact_build_mode)"
  [[ "${artifact_mode}" == "${NAUTY_BUILD_MODE_EFFECTIVE}" ]]
}

artifact_is_link_compatible() {
  artifact_stamp_is_self_consistent || return 1
  local artifact_mode
  local artifact_wordsize
  artifact_mode="$(sed -n '2s/^mode=//p' "${NAUTY_BUILD_MODE_STAMP}")"
  artifact_wordsize="$(sed -n '3s/^wordsize=//p' "${NAUTY_BUILD_MODE_STAMP}")"
  [[ "${artifact_wordsize}" == "${NAUTY_WORDSIZE_EFFECTIVE}" ]] || return 1
  if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
    case "${artifact_mode}" in
      portable|portable-custom) ;;
      *) return 1 ;;
    esac
  fi
  return 0
}

nauty_library_basename() {
  case "$1" in
    16) printf '%s\n' "libnautyS.a" ;;
    32) printf '%s\n' "libnautyW.a" ;;
    64) printf '%s\n' "libnautyL.a" ;;
    128) printf '%s\n' "libnautyQ.a" ;;
    *) return 1 ;;
  esac
}

NAUTY_LIBRARY_BASENAME="$(
  nauty_library_basename "${NAUTY_WORDSIZE_EFFECTIVE}" ||
    die "unsupported NAUTY_WORDSIZE=${NAUTY_WORDSIZE_EFFECTIVE}; expected 16, 32, 64, or 128"
)"

first_existing() {
  for path in "$@"; do
    if [[ -e "${path}" ]]; then
      printf '%s\n' "${path}"
      return 0
    fi
  done
  return 1
}

copy_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -e "${src}" ]]; then
    mkdir -p "$(dirname "${dst}")"
    cp -f "${src}" "${dst}"
    return 0
  fi
  return 1
}

artifact_line() {
  local label="$1"
  local path="$2"
  if [[ -e "${path}" ]]; then
    say "ok: ${label}: ${path}"
    return 0
  fi
  say "missing: ${label}: ${path}"
  return 1
}

have_nauty_dev_artifacts() {
  [[ -f "${PREFIX}/include/nauty.h" &&
     -f "${PREFIX}/include/nausparse.h" &&
     -f "${PREFIX}/include/traces.h" &&
     -f "${PREFIX}/lib/libnautyS.a" ]]
}

check_artifacts() {
  local missing=0
  artifact_line "nauty header" "${PREFIX}/include/nauty.h" || missing=1
  artifact_line "nauty sparse header" "${PREFIX}/include/nausparse.h" || missing=1
  artifact_line "nauty Traces header" "${PREFIX}/include/traces.h" || missing=1
  artifact_line "nauty static library" "${PREFIX}/lib/libnautyS.a" || missing=1
  if [[ "${missing}" == "0" ]]; then
    if ! requested_build_mode_is_compatible; then
      say "requested ${NAUTY_BUILD_MODE_EFFECTIVE} nauty artifacts are not certified or their identity changed"
      say "rebuild them with ./scripts/build_nauty.sh --mode source --${NAUTY_BUILD_MODE_REQUESTED} --nauty-src <dir>"
      return 1
    fi
    verify_staged_wordsize || return 1
    say "graph-aut dev artifacts ready"
    return 0
  fi
  say "graph-aut dev artifacts incomplete"
  say "next steps:"
  say "  ./scripts/build_nauty.sh --mode auto"
  say "  make OPENMP=1 build-graph-aut build-python-native"
  return 1
}

check_link_compatible_artifacts() {
  if ! artifact_is_link_compatible; then
    say "requested ${NAUTY_BUILD_MODE_REQUESTED} graph build cannot use the staged nauty identity"
    say "require a valid ${NAUTY_BUILD_MODE_REQUESTED} compatible stamp and WORDSIZE=${NAUTY_WORDSIZE_EFFECTIVE}"
    return 1
  fi
  verify_staged_wordsize || return 1
  say "graph-aut dev artifacts are link-compatible"
}

# The Makefile links the canonical staged path libnautyS.a and compiles the
# wrappers with -DWORDSIZE=${NAUTY_WORDSIZE} (default 16). Source archives use
# S/W/L/Q suffixes for 16/32/64/128-bit setwords, respectively, so staging
# copies the requested variant to that canonical path. Verify the result:
# a mismatch makes nauty_check() abort at runtime with "Error: WORDSIZE
# mismatch".
verify_staged_wordsize() {
  local wordsize="${NAUTY_WORDSIZE_EFFECTIVE}"
  local cc_text="${CC:-cc}"
  local -a cc_argv=()
  read -r -a cc_argv <<< "${cc_text}"
  if [[ "${#cc_argv[@]}" -eq 0 ]] || ! command -v "${cc_argv[0]}" >/dev/null 2>&1; then
    say "wordsize probe skipped (no ${cc_text})"
    return 0
  fi
  local probe_dir
  probe_dir="$(mktemp -d)"
  cat > "${probe_dir}/probe.c" <<EOF
#include "nauty.h"
int main(void) {
  nauty_check(WORDSIZE, 1, 1, NAUTYVERSIONID);
  return 0;
}
EOF
  if ! "${cc_argv[@]}" "${probe_dir}/probe.c" -DWORDSIZE="${wordsize}" \
        -I"${PREFIX}/include" "${PREFIX}/lib/libnautyS.a" \
        -o "${probe_dir}/probe" 2>"${probe_dir}/cc.log"; then
    say "ERROR: staged libnautyS.a could not be compiled and linked for WORDSIZE=${wordsize}."
    sed -n '1,12p' "${probe_dir}/cc.log" >&2 || true
    rm -rf "${probe_dir}"
    return 1
  fi
  if "${probe_dir}/probe" >/dev/null 2>&1; then
    say "staged libnautyS.a matches WORDSIZE=${wordsize}"
    rm -rf "${probe_dir}"
    return 0
  fi
  say "ERROR: staged ${PREFIX}/lib/libnautyS.a does NOT match WORDSIZE=${wordsize}."
  say "The graph wrappers would abort at runtime with a nauty_check mismatch."
  say "Rebuild nauty from source (./scripts/build_nauty.sh --mode source --nauty-src <dir>)"
  say "or set NAUTY_WORDSIZE to the staged library's setword width."
  rm -rf "${probe_dir}"
  return 1
}

have_compatible_nauty_dev_artifacts() {
  have_nauty_dev_artifacts &&
    requested_build_mode_is_compatible &&
    verify_staged_wordsize
}

valid_nauty_source_dir() {
  local dir="$1"
  [[ -d "${dir}" ]] || return 1
  [[ -f "${dir}/configure" || -f "${dir}/nauty.h" ]]
}

find_source_dir() {
  local root="$1"
  local preferred="$2"
  local glob_pat="$3"
  if [[ -d "${root}/${preferred}" ]]; then
    printf '%s\n' "${root}/${preferred}"
    return 0
  fi
  find "${root}" -maxdepth 1 -type d -name "${glob_pat}" 2>/dev/null | sort | head -n 1
}

# The digest of the archive a source directory was extracted from, written
# only by the verified extraction below.
NAUTY_VERIFIED_STAMP=".autkit-verified-archive-sha256"

verified_nauty_source_dir() {
  local dir="$1"
  valid_nauty_source_dir "${dir}" || return 1
  [[ "${NAUTY_SHA256}" =~ ^[0-9a-f]{64}$ && -f "${dir}/${NAUTY_VERIFIED_STAMP}" ]] || return 1
  [[ "$(cat "${dir}/${NAUTY_VERIFIED_STAMP}")" == "${NAUTY_SHA256}" ]]
}

extract_bundled_nauty_source() (
  local extracted="${SRC_ROOT}/${NAUTY_DIRNAME}"
  [[ "${NAUTY_DIRNAME}" =~ ^nauty[A-Za-z0-9_.-]+$ ]] || die "invalid nauty source directory name"
  [[ -f "${NAUTY_BUNDLED_ARCHIVE}" ]] ||
    die "the bundled nauty archive is missing: ${NAUTY_BUNDLED_ARCHIVE}; restore it from the repository or pass --nauty-src <dir>"
  [[ "${NAUTY_SHA256}" =~ ^[0-9a-f]{64}$ ]] || die "set NAUTY_SHA256 to the expected archive digest for ${NAUTY_DIRNAME}"
  [[ "$(sha256_file "${NAUTY_BUNDLED_ARCHIVE}")" == "${NAUTY_SHA256}" ]] ||
    die "the bundled nauty archive does not match its SHA-256: ${NAUTY_BUNDLED_ARCHIVE}"
  mkdir -p "${SRC_ROOT}" || die "cannot create nauty source cache"
  # EXIT cleanup runs after function locals unwind; keep its state in this subshell.
  nauty_extract_staging="$(mktemp -d "${SRC_ROOT}/.${NAUTY_DIRNAME}.XXXXXX")" || die "cannot stage nauty source"
  trap 'rm -rf -- "${nauty_extract_staging}"' EXIT
  say "verified bundled nauty archive: ${NAUTY_BUNDLED_ARCHIVE}" >&2
  tar -xzf "${NAUTY_BUNDLED_ARCHIVE}" -C "${nauty_extract_staging}" || die "cannot extract the bundled nauty archive"
  valid_nauty_source_dir "${nauty_extract_staging}/${NAUTY_DIRNAME}" || die "nauty archive has no usable source directory"
  printf '%s\n' "${NAUTY_SHA256}" >"${nauty_extract_staging}/${NAUTY_DIRNAME}/${NAUTY_VERIFIED_STAMP}" ||
    die "cannot record the verified nauty archive digest"
  if [[ -e "${extracted}" ]]; then
    if verified_nauty_source_dir "${extracted}"; then
      # Another run published the same verified sources meanwhile.
      printf '%s\n' "${extracted}"
      return 0
    fi
    # An incomplete extraction, or sources no checksum vouches for.
    say "replacing unverified nauty sources: ${extracted}" >&2
    rm -rf "${extracted}" || die "cannot remove unverified nauty source directory"
  fi
  mv "${nauty_extract_staging}/${NAUTY_DIRNAME}" "${extracted}" || die "cannot publish verified nauty source"
  printf '%s\n' "${extracted}"
)

ensure_nauty_dev_artifacts() {
  local src_dir="$1"
  mkdir -p "${PREFIX}/include" "${PREFIX}/lib" "${PREFIX}/bin"
  if [[ -d "${src_dir}" ]]; then
    find "${src_dir}" -maxdepth 1 -name '*.h' -exec cp -f {} "${PREFIX}/include/" \; 2>/dev/null || true
  fi
  local lib_path
  lib_path="$(
    first_existing \
      "${src_dir}/${NAUTY_LIBRARY_BASENAME}" \
      "${src_dir}/.libs/${NAUTY_LIBRARY_BASENAME}" \
      "${src_dir}/${NAUTY_LIBRARY_BASENAME#lib}" \
      "${PREFIX}/lib/${NAUTY_LIBRARY_BASENAME}" \
      "${src_dir}/libnauty.a" \
      "${src_dir}/nauty.a" \
      "${src_dir}/.libs/libnauty.a" \
      "${PREFIX}/lib/libnautyS.a" || true
  )"
  if [[ -n "${lib_path}" && "${lib_path}" != "${PREFIX}/lib/libnautyS.a" ]]; then
    say "stage WORDSIZE=${NAUTY_WORDSIZE_EFFECTIVE} archive ${lib_path} as canonical libnautyS.a"
    copy_if_exists "${lib_path}" "${PREFIX}/lib/libnautyS.a"
  fi
  [[ -f "${PREFIX}/include/nauty.h" ]] || die "nauty.h not found after staging ${src_dir}"
  [[ -f "${PREFIX}/include/nausparse.h" ]] || die "nausparse.h not found after staging ${src_dir}"
  [[ -f "${PREFIX}/include/traces.h" ]] || die "traces.h not found after staging ${src_dir}"
  [[ -f "${PREFIX}/lib/libnautyS.a" ]] || die "libnautyS.a not found after staging ${src_dir}"
}

capture_configured_nauty_cflags() {
  local src_dir="$1"
  local makefile_path=""
  local candidate
  local line
  local value
  for candidate in "${src_dir}/makefile" "${src_dir}/Makefile"; do
    if [[ -f "${candidate}" ]]; then
      makefile_path="${candidate}"
      break
    fi
  done
  [[ -n "${makefile_path}" ]] || return 0
  while IFS= read -r line; do
    if [[ "${line}" =~ ^CFLAGS[[:space:]]*=(.*)$ ]]; then
      value="${BASH_REMATCH[1]}"
      while [[ "${value}" == " "* ]]; do
        value="${value# }"
      done
      # A configure-generated nauty makefile has a concrete CFLAGS value.
      # Do not mislabel a make expression as an observed compiler command.
      if [[ -n "${value}" && "${value}" != *'$'* && "${value}" != *'\' ]]; then
        NAUTY_CONFIGURED_CFLAGS_EFFECTIVE="${value}"
        say "configured nauty CFLAGS: ${NAUTY_CONFIGURED_CFLAGS_EFFECTIVE}"
      fi
      break
    fi
  done < "${makefile_path}"
  if [[ "${NAUTY_PORTABLE}" == "1" && -n "${NAUTY_CONFIGURED_CFLAGS_EFFECTIVE}" ]]; then
    local forbidden_flag
    forbidden_flag="$(
      first_portability_breaking_flag \
        "${CC:-cc}" "${NAUTY_CONFIGURED_CFLAGS_EFFECTIVE}" || true
    )"
    [[ -z "${forbidden_flag}" ]] ||
      die "portable nauty configure injected machine-specific compiler flag ${forbidden_flag}"
  fi
}

clean_nauty_source() {
  local src_dir="$1"
  shift
  local -a policy_args=("$@")
  if ! make -C "${src_dir}" clean "${policy_args[@]}"; then
    say "source makefile has no usable clean target; removing known nauty build products"
  fi
  # A successful clean recipe is not necessarily complete.  Remove only known
  # generated forms so a portable/native transition cannot reuse stale objects.
  (
    shopt -s nullglob
    rm -f -- \
      "${src_dir}"/*.o "${src_dir}"/*.lo "${src_dir}"/*.a "${src_dir}"/*.la \
      "${src_dir}"/dreadnaut "${src_dir}"/config.cache
    rm -rf -- "${src_dir}/.libs"
  )
}

audit_portable_make_plan() {
  local src_dir="$1"
  local plan_path="$2"
  local make_target="$3"
  shift 3
  local -a policy_args=("$@")
  local -a plan_tokens=()
  local plan_line
  local candidate
  local command_word
  local compiler_recipe
  local expecting_command
  local token
  local forbidden_flag

  # The compiler guard checks commands routed through CC.  Inspecting make's
  # fully expanded recipe as well prevents a second, hard-coded compiler from
  # supplying an ISA-specific object after one harmless guarded invocation.
  make -C "${src_dir}" -n "${make_target}" "${policy_args[@]}" > "${plan_path}"
  while IFS= read -r plan_line; do
    # Audit compiler recipes, not arbitrary shell payloads.  For example, a
    # harmless `printf '#!/bin/sh\n...'` recipe contains quotes/backslashes
    # that are not compiler argv.  Command-position tracking still catches a
    # hard-coded second compiler after `VAR=value;` or a launcher.
    plan_line="${plan_line//;/ ; }"
    plan_line="${plan_line//|/ | }"
    plan_line="${plan_line//&/ & }"
    read -r -a plan_tokens <<< "${plan_line}"
    compiler_recipe=0
    expecting_command=1
    for token in "${plan_tokens[@]}"; do
      command_word="${token#@}"
      command_word="${command_word#+}"
      command_word="${command_word#-}"
      command_word="${command_word//\"/}"
      command_word="${command_word//\'/}"
      case "${command_word}" in
        ';'|'|'|'&') expecting_command=1; continue ;;
      esac
      [[ "${expecting_command}" == "1" ]] || continue
      case "${command_word}" in
        *=*) continue ;;
        env|command|ccache|sccache|distcc|icecc|nohup|time) continue ;;
      esac
      case "${command_word##*/}" in
        build_nauty.sh|cc|cc-[0-9]*|*-cc|*-cc-[0-9]*|gcc|gcc-[0-9]*|*-gcc|*-gcc-[0-9]*|clang|clang-[0-9]*|*-clang|*-clang-[0-9]*|clang-cl|clang-cl-[0-9]*|*-clang-cl|*-clang-cl-[0-9]*|icc|icx|cl|xlc|xlclang)
          compiler_recipe=1
          break
          ;;
      esac
      expecting_command=0
    done
    [[ "${compiler_recipe}" == "1" ]] || continue
    for token in "${plan_tokens[@]}"; do
      token="${token//\"/}"
      token="${token//\'/}"
      token="${token//\(/}"
      token="${token//\)/}"
      for candidate in "${token}" "${token#*=}"; do
        case "${candidate}" in
          -m|-mode=*) continue ;;
        esac
        forbidden_flag="$(first_portability_breaking_flag "${candidate}" || true)"
        if [[ -n "${forbidden_flag}" ]]; then
          die "portable nauty make plan contains machine-specific compiler flag ${forbidden_flag}"
        fi
      done
    done
  done < "${plan_path}"
}

build_nauty() {
  local src_dir="$1"
  local real_cc="${CC:-cc}"
  local build_cc=""
  local guard_dir=""
  local guard_log=""
  local -a real_cc_argv=()
  local -a make_policy_args=()
  local -a configure_args=(
    "--prefix=${PREFIX}"
    "--enable-wordsize=${NAUTY_WORDSIZE_EFFECTIVE}"
  )
  say "nauty from: ${src_dir}"
  read -r -a real_cc_argv <<< "${real_cc}"
  [[ "${#real_cc_argv[@]}" -gt 0 ]] || die "CC is empty"
  command -v "${real_cc_argv[0]}" >/dev/null 2>&1 ||
    die "C compiler or launcher not found: ${real_cc_argv[0]}"
  build_cc="${real_cc}"
  if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
    guard_dir="$(mktemp -d "${TMPDIR:-/tmp}/autkit-nauty-cc-guard.XXXXXX")"
    guard_log="${guard_dir}/invocations.log"
    : > "${guard_log}"
    export AUTKIT_NAUTY_CC_GUARD=1
    export AUTKIT_NAUTY_REAL_CC="${real_cc}"
    export AUTKIT_NAUTY_CC_GUARD_LOG="${guard_log}"
    export AUTKIT_NAUTY_CC_GUARD_DIR="${guard_dir}"
    build_cc="${ROOT_DIR}/scripts/build_nauty.sh"
    make_policy_args=("CC=${build_cc}" "CFLAGS=${NAUTY_CFLAGS_EFFECTIVE}")
    trap 'if [[ -n "${AUTKIT_NAUTY_CC_GUARD_DIR:-}" ]]; then rm -rf -- "${AUTKIT_NAUTY_CC_GUARD_DIR}"; fi' EXIT
  else
    make_policy_args=("CC=${build_cc}")
  fi
  # Do not let a successful but incomplete source recipe certify artifacts
  # left in the staging prefix by an earlier mode or source tree.
  rm -f -- \
    "${NAUTY_BUILD_MODE_STAMP}" \
    "${PREFIX}/lib/libnautyS.a" \
    "${PREFIX}/lib/${NAUTY_LIBRARY_BASENAME}" \
    "${PREFIX}/include/nauty.h" \
    "${PREFIX}/include/nausparse.h" \
    "${PREFIX}/include/traces.h"
  # A mode change must rebuild every object.  GNU make does not otherwise
  # notice that only compiler flags or configure policy changed.
  if [[ -f "${src_dir}/makefile" || -f "${src_dir}/Makefile" ]]; then
    clean_nauty_source "${src_dir}" "${make_policy_args[@]}"
  fi
  if [[ -f "${src_dir}/configure" ]]; then
    local nauty_make_target="all"
    local run_nauty_install=1
    if [[ -f "${src_dir}/makefile.in" ]]; then
      configure_args+=("--disable-shared")
      nauty_make_target="${NAUTY_LIBRARY_BASENAME#lib}"
      run_nauty_install=0
    fi
    # macOS Bash 3.2 treats an empty-array `${array[@]}` expansion as unbound
    # under `set -u`. Append the optional policy only when it is non-empty,
    # then expand this always-populated configure argument vector once.
    if [[ "${#NAUTY_CONFIGURE_MODE_ARGS[@]}" -gt 0 ]]; then
      configure_args+=("${NAUTY_CONFIGURE_MODE_ARGS[@]}")
    fi
    configure_args+=("CFLAGS=${NAUTY_CFLAGS_EFFECTIVE}")
    (
      cd "${src_dir}" &&
        CC="${build_cc}" ./configure "${configure_args[@]}"
    )
    capture_configured_nauty_cflags "${src_dir}"
    clean_nauty_source "${src_dir}" "${make_policy_args[@]}"
    if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
      audit_portable_make_plan \
        "${src_dir}" "${guard_dir}/make-plan.txt" "${nauty_make_target}" "${make_policy_args[@]}"
      : > "${guard_log}"
    fi
    make -C "${src_dir}" -j"${JOBS}" "${nauty_make_target}" "${make_policy_args[@]}"
    if [[ "${NAUTY_PORTABLE}" == "1" && ! -s "${guard_log}" ]]; then
      die "portable nauty build bypassed the guarded C compiler"
    fi
    if [[ "${run_nauty_install}" == "1" ]]; then
      if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
        audit_portable_make_plan \
          "${src_dir}" "${guard_dir}/install-plan.txt" install "${make_policy_args[@]}"
        make -C "${src_dir}" install "${make_policy_args[@]}"
      else
        make -C "${src_dir}" install "${make_policy_args[@]}" || true
      fi
    fi
  elif [[ -f "${src_dir}/Makefile" ]]; then
    if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
      audit_portable_make_plan \
        "${src_dir}" "${guard_dir}/make-plan.txt" all "${make_policy_args[@]}"
      : > "${guard_log}"
    else
      # There is no configure-generated assignment in this layout, so the
      # command line must carry the native/custom flags recorded in metadata.
      make_policy_args+=("CFLAGS=${NAUTY_CFLAGS_EFFECTIVE}")
    fi
    make -C "${src_dir}" -j"${JOBS}" all "${make_policy_args[@]}"
    if [[ "${NAUTY_PORTABLE}" == "1" && ! -s "${guard_log}" ]]; then
      die "portable makefile-only nauty build bypassed the guarded C compiler"
    fi
  else
    die "unsupported nauty source layout: ${src_dir}"
  fi
  if [[ "${NAUTY_PORTABLE}" == "1" ]]; then
    unset AUTKIT_NAUTY_CC_GUARD AUTKIT_NAUTY_REAL_CC AUTKIT_NAUTY_CC_GUARD_LOG
    rm -rf "${guard_dir}"
    guard_dir=""
    unset AUTKIT_NAUTY_CC_GUARD_DIR
    trap - EXIT
  fi
  ensure_nauty_dev_artifacts "${src_dir}"
  record_artifact_build_mode "${NAUTY_BUILD_MODE_EFFECTIVE}"
}

mkdir -p "${PREFIX}"

if [[ "${MODE}" == "check" ]]; then
  check_artifacts
  exit $?
fi

if [[ "${MODE}" == "check-link-compatible" ]]; then
  check_link_compatible_artifacts
  exit $?
fi

if [[ "${MODE}" != "auto" && "${MODE}" != "source" ]]; then
  die "unsupported mode: ${MODE}"
fi

if [[ "${MODE}" == "auto" && -z "${NAUTY_SRC}" ]] && have_compatible_nauty_dev_artifacts; then
  say "nauty dev artifacts already present"
  check_artifacts
  exit $?
fi

NAUTY_SRC_GIVEN="${NAUTY_SRC}"
if [[ -z "${NAUTY_SRC}" ]]; then
  # Auto mode reuses only the pinned release's directory, and only when the
  # verified extraction published it (its stamp holds the archive digest); any
  # other directory has passed no checksum and needs --mode source or
  # --nauty-src.
  cand=""
  if [[ "${MODE}" == "auto" ]]; then
    verified_nauty_source_dir "${SRC_ROOT}/${NAUTY_DIRNAME}" && cand="${SRC_ROOT}/${NAUTY_DIRNAME}"
  else
    cand="$(find_source_dir "${SRC_ROOT}" "${NAUTY_DIRNAME}" 'nauty*' || true)"
  fi
  if [[ -n "${cand}" ]] && valid_nauty_source_dir "${cand}"; then
    NAUTY_SRC="${cand}"
    say "autodetected nauty source: ${NAUTY_SRC}"
  fi
fi

# The pinned bundled archive makes a default build reproducible and needs no network.
if [[ -z "${NAUTY_SRC}" && "${MODE}" == "auto" ]]; then
  NAUTY_SRC="$(extract_bundled_nauty_source)"
fi

if [[ "${MODE}" == "source" && -z "${NAUTY_SRC}" ]]; then
  die "--mode source requires --nauty-src or extracted sources under ${SRC_ROOT}"
fi

[[ -d "${NAUTY_SRC}" ]] || die "nauty source directory not found: ${NAUTY_SRC}"
build_nauty "${NAUTY_SRC}"

check_artifacts

# The staged headers and static library are all the build needs. Remove the
# sources extracted from the bundled archive (about 100 MB once built); a later
# build re-extracts them. NAUTY_KEEP_SOURCE=1 keeps them; --nauty-src trees are
# never removed.
if [[ "${NAUTY_KEEP_SOURCE:-0}" != "1" && -z "${NAUTY_SRC_GIVEN}" && "${MODE}" == "auto" &&
      "${NAUTY_SRC}" == "${SRC_ROOT}/${NAUTY_DIRNAME}" ]]; then
  rm -rf -- "${NAUTY_SRC}"
  rmdir -- "${SRC_ROOT}" 2>/dev/null || true
  say "removed extracted nauty sources (set NAUTY_KEEP_SOURCE=1 to keep them)"
fi
