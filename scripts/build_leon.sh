#!/usr/bin/env bash
# Build and smoke-test the bundled Leon desauto helper.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEON_SRC="${ROOT_DIR}/third_party/leon/src"
LEON_BIN_DIR="${ROOT_DIR}/third_party/leon"
BIN_DIR="${ROOT_DIR}/bin"
LEON_LOCALBIN="${LEON_BIN_DIR}/desauto.nativebin"
LEON_WRAPPER="${LEON_BIN_DIR}/desauto"
BIN_LOCALBIN="${BIN_DIR}/desauto.nativebin"
BIN_DESAUTO_WRAPPER="${BIN_DIR}/desauto"
# auto: clean only when the build key (profile, compiler and every effective
# flag) differs from the last successful build; 1 forces a clean build.
CLEAN_BUILD=auto
BUILD_KEY_PATH="${LEON_SRC}/.autkit-build-key"
PROFILE="${LEON_BUILD_PROFILE:-large}"
JOBS="${LEON_BUILD_JOBS:-}"
PYTHON_BIN="${PYTHON:-python3}"
# The C compiler: COMPILE, else CC (as for the rest of the build), else cc.
COMPILE="${COMPILE:-${CC:-cc}}"
LEON_NATIVE_ARCH_FLAGS="$(
  bash "${ROOT_DIR}/scripts/native_arch_flags.sh" "${COMPILE:-cc}"
)"

usage() {
  cat <<'EOF'
Usage: scripts/build_leon.sh [--clean|--no-clean] [--profile large|safe] [--jobs N]

Environment overrides:
  LEON_BUILD_JOBS (default: a parent make's -jN; one job beneath a make that
    names no number; else every CPU; serial for safe)
  PYTHON (runs the smoke check; default python3)
  COMPILE (default: CC, else cc)
  LEON_OPT_LEVEL LEON_ARCH_FLAGS LEON_TUNE_FLAGS LEON_LTO LEON_NDEBUG
  LEON_SAFE_CFLAGS LEON_EXTRA_CFLAGS LEON_EXTRA_LDFLAGS
  LEON_DEFAULT_MAX_BASE_SIZE LEON_MAX_NAME_LENGTH LEON_MAX_FILE_NAME_LENGTH
  LEON_KNOWN_IRREDUCIBLE_MAX LEON_EXTRA_DEFINES
  LEON_HARDEN=1
  LEON_SANITIZE=asan|ubsan|both
EOF
}

smoke_path() {
  local target_path="$1"
  ROOT_DIR="${ROOT_DIR}" TARGET_PATH="${target_path}" \
  PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" - <<'PY'
import os
import sys
import tempfile

root = os.environ.get("ROOT_DIR", "")
target = os.environ.get("TARGET_PATH", "")
if root:
    sys.path.insert(0, os.path.join(root, "src"))

try:
    # The smoke helper is owned by the automorphism finder module; the local
    # alias keeps the probe concise.
    from autkit.automorphism import native_runtime as cab
except Exception as exc:
    print(f"skip\tcannot import autkit.automorphism.native_runtime ({exc})")
    raise SystemExit(2)

try:
    ok, note = cab._desauto_smoke_path(target, tmp_dir=tempfile.gettempdir())
except ImportError as exc:
    # The probe needs an in-process extension that `make build` has not built yet.
    print(f"skip\tcannot run the Desauto probe ({exc})")
    raise SystemExit(2)
print(("ok" if ok else "fail") + "\t" + str(note))
raise SystemExit(0 if ok else 1)
PY
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean)
      CLEAN_BUILD=1
      shift
      ;;
    --no-clean)
      CLEAN_BUILD=0
      shift
      ;;
    --profile)
      if [[ $# -lt 2 ]]; then
        echo "missing value for --profile" >&2
        usage >&2
        exit 2
      fi
      PROFILE="$2"
      shift 2
      ;;
    --jobs)
      if [[ $# -lt 2 ]]; then
        echo "missing value for --jobs" >&2
        usage >&2
        exit 2
      fi
      JOBS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "${LEON_SRC}" ]]; then
  echo "missing leon source directory: ${LEON_SRC}" >&2
  exit 1
fi

case "${PROFILE}" in
  safe)
    DEFAULT_LEON_OPT_LEVEL="-O2"
    DEFAULT_LEON_ARCH_FLAGS=""
    DEFAULT_LEON_TUNE_FLAGS=""
    DEFAULT_LEON_LTO=""
    DEFAULT_LEON_NDEBUG=""
    ;;
  large)
    DEFAULT_LEON_OPT_LEVEL="-O3"
    DEFAULT_LEON_ARCH_FLAGS="${LEON_NATIVE_ARCH_FLAGS}"
    DEFAULT_LEON_TUNE_FLAGS=""
    DEFAULT_LEON_LTO=""
    DEFAULT_LEON_NDEBUG="-DNDEBUG"
    DEFAULT_LEON_DEFAULT_MAX_BASE_SIZE="128"
    DEFAULT_LEON_MAX_NAME_LENGTH="512"
    DEFAULT_LEON_MAX_FILE_NAME_LENGTH="1024"
    ;;
  *)
    echo "invalid profile '${PROFILE}' (expected: large or safe)" >&2
    exit 2
    ;;
esac

# A parent make's job limit (`make -jN build-leon`) bounds the Leon build too;
# GNU make >= 4.2 names it in MAKEFLAGS. Older makes (macOS ships 3.81) name
# no number, and none exports -j1, so beneath a make whose limit cannot be
# recovered the build runs one job instead of one per CPU. Bootstrap passes
# LEON_BUILD_JOBS.
if [[ -z "${JOBS}" ]]; then
  for flag in ${MAKEFLAGS:-}; do
    case "${flag}" in
      -j[0-9]*) JOBS="${flag#-j}" ;;
      --jobs=[0-9]*) JOBS="${flag#--jobs=}" ;;
    esac
  done
  if [[ -z "${JOBS}" && ( -n "${MAKELEVEL:-}" || -n "${MAKEFLAGS:-}" || -n "${MFLAGS:-}" ) ]]; then
    JOBS=1
  fi
fi
if [[ -n "${JOBS}" && ! "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "invalid job count '${JOBS}' (expected a positive integer)" >&2
  exit 2
fi
if [[ -z "${JOBS}" && "${PROFILE}" != "safe" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
  elif command -v sysctl >/dev/null 2>&1; then
    JOBS="$(sysctl -n hw.ncpu 2>/dev/null || true)"
  fi
fi

LEON_OPT_LEVEL="${LEON_OPT_LEVEL-${DEFAULT_LEON_OPT_LEVEL}}"
LEON_ARCH_FLAGS="${LEON_ARCH_FLAGS-${DEFAULT_LEON_ARCH_FLAGS}}"
LEON_TUNE_FLAGS="${LEON_TUNE_FLAGS-${DEFAULT_LEON_TUNE_FLAGS}}"
LEON_LTO="${LEON_LTO-${DEFAULT_LEON_LTO}}"
LEON_NDEBUG="${LEON_NDEBUG-${DEFAULT_LEON_NDEBUG}}"
LEON_SAFE_CFLAGS="${LEON_SAFE_CFLAGS--fno-strict-aliasing -fwrapv -fno-strict-overflow}"
LEON_DEFAULT_MAX_BASE_SIZE="${LEON_DEFAULT_MAX_BASE_SIZE-${DEFAULT_LEON_DEFAULT_MAX_BASE_SIZE:-}}"
LEON_MAX_NAME_LENGTH="${LEON_MAX_NAME_LENGTH-${DEFAULT_LEON_MAX_NAME_LENGTH:-}}"
LEON_MAX_FILE_NAME_LENGTH="${LEON_MAX_FILE_NAME_LENGTH-${DEFAULT_LEON_MAX_FILE_NAME_LENGTH:-}}"
LEON_KNOWN_IRREDUCIBLE_MAX="${LEON_KNOWN_IRREDUCIBLE_MAX:-}"
LEON_HARDEN="${LEON_HARDEN:-0}"
LEON_SANITIZE="${LEON_SANITIZE:-}"

COMPILER_ID="$(${COMPILE:-cc} --version 2>/dev/null | head -n 1 || true)"
if [[ "${COMPILER_ID}" == *clang* ]] && [[ "${LEON_SAFE_CFLAGS}" == *-fno-strict-overflow* ]]; then
  LEON_SAFE_CFLAGS="${LEON_SAFE_CFLAGS//-fno-strict-overflow/}"
  LEON_SAFE_CFLAGS="$(printf '%s' "${LEON_SAFE_CFLAGS}" | xargs)"
fi

LEON_HARDEN_CFLAGS=""
if [[ "${LEON_HARDEN}" == "1" || "${LEON_HARDEN}" == "true" || "${LEON_HARDEN}" == "yes" ]]; then
  LEON_HARDEN_CFLAGS="-fstack-protector-strong -D_FORTIFY_SOURCE=2"
  if [[ "$(uname -s 2>/dev/null || true)" == "Linux" ]]; then
    LEON_HARDEN_CFLAGS="${LEON_HARDEN_CFLAGS} -fstack-clash-protection"
  fi
fi

LEON_SANITIZE_CFLAGS=""
LEON_SANITIZE_LDFLAGS=""
case "${LEON_SANITIZE}" in
  "")
    ;;
  asan)
    LEON_SANITIZE_CFLAGS="-fsanitize=address -fno-omit-frame-pointer"
    LEON_SANITIZE_LDFLAGS="-fsanitize=address"
    ;;
  ubsan)
    LEON_SANITIZE_CFLAGS="-fsanitize=undefined -fno-omit-frame-pointer"
    LEON_SANITIZE_LDFLAGS="-fsanitize=undefined"
    ;;
  both)
    LEON_SANITIZE_CFLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
    LEON_SANITIZE_LDFLAGS="-fsanitize=address,undefined"
    ;;
  *)
    echo "invalid LEON_SANITIZE='${LEON_SANITIZE}' (expected: asan, ubsan, both, or empty)" >&2
    exit 2
    ;;
esac

LEON_EXTRA_CFLAGS_EFFECTIVE="$(printf '%s %s %s' "${LEON_HARDEN_CFLAGS}" "${LEON_SANITIZE_CFLAGS}" "${LEON_EXTRA_CFLAGS:-}" | xargs)"
LEON_EXTRA_LDFLAGS_EFFECTIVE="$(printf '%s %s' "${LEON_SANITIZE_LDFLAGS}" "${LEON_EXTRA_LDFLAGS:-}" | xargs)"

MAKE_ARGS=()
if [[ -n "${JOBS}" ]]; then
  MAKE_ARGS+=(-j "${JOBS}")
fi

echo "[build_leon] building desauto in ${LEON_SRC}"
echo "[build_leon] profile=${PROFILE} jobs=${JOBS:-1}"
echo "[build_leon] compiler=${COMPILE:-cc} opt=${LEON_OPT_LEVEL} arch='${LEON_ARCH_FLAGS}' tune='${LEON_TUNE_FLAGS}' lto='${LEON_LTO}' ndebug='${LEON_NDEBUG}'"
echo "[build_leon] safe_cflags='${LEON_SAFE_CFLAGS}' extra_cflags='${LEON_EXTRA_CFLAGS_EFFECTIVE}' extra_ldflags='${LEON_EXTRA_LDFLAGS_EFFECTIVE}'"
# Leon's Makefile tracks header dependencies, but its flag stamp needs GNU
# make 4.3 (.EXTRA_PREREQS) and macOS ships 3.81. The build key below makes
# rebuilds incremental anyway: objects are reused only when the profile,
# compiler and every effective flag match the last successful build. The key
# is removed before compiling, so an interrupted build forces a clean one.
BUILD_KEY="$(printf '%s\n' \
  "profile=${PROFILE}" "compiler=${COMPILE:-cc} ${COMPILER_ID}" \
  "opt=${LEON_OPT_LEVEL}" "arch=${LEON_ARCH_FLAGS}" "tune=${LEON_TUNE_FLAGS}" \
  "lto=${LEON_LTO}" "ndebug=${LEON_NDEBUG}" "safe=${LEON_SAFE_CFLAGS}" \
  "extra_cflags=${LEON_EXTRA_CFLAGS_EFFECTIVE}" "extra_ldflags=${LEON_EXTRA_LDFLAGS_EFFECTIVE}" \
  "base=${LEON_DEFAULT_MAX_BASE_SIZE:-}" "name=${LEON_MAX_NAME_LENGTH:-}" \
  "file=${LEON_MAX_FILE_NAME_LENGTH:-}" \
  "irreducible=${LEON_KNOWN_IRREDUCIBLE_MAX:-}" "defines=${LEON_EXTRA_DEFINES:-}")"
KEY_MATCHED=0
if [[ -f "${BUILD_KEY_PATH}" ]] && [[ "$(cat "${BUILD_KEY_PATH}")" == "${BUILD_KEY}" ]]; then
  KEY_MATCHED=1
fi
# --no-clean over objects built with other flags must not certify them.
WRITE_BUILD_KEY=1
if [[ "${CLEAN_BUILD}" == "auto" ]]; then
  if [[ "${KEY_MATCHED}" -eq 1 ]]; then
    CLEAN_BUILD=0
    echo "[build_leon] build key unchanged: incremental build"
  else
    CLEAN_BUILD=1
  fi
elif [[ "${CLEAN_BUILD}" -eq 0 && "${KEY_MATCHED}" -eq 0 ]]; then
  WRITE_BUILD_KEY=0
fi
if [[ "${CLEAN_BUILD}" -eq 1 ]]; then
  echo "[build_leon] cleaning stale objects first"
  rm -f "${LEON_SRC}"/*.o "${LEON_SRC}/desauto" "${LEON_SRC}/.flags.stamp"
fi
rm -f "${BUILD_KEY_PATH}"
# Desauto links the key of the native sources it is built from, as every helper does; autkit refuses a
# Desauto built from other sources (src/autkit/runtime/native_build.py). The object is replaced only
# when the key changes, so an unchanged tree relinks nothing; a new key removes the linked desauto,
# because a make that compares whole seconds (macOS ships 3.81) can miss an object replaced that fast.
NATIVE_KEY_TOOL="${ROOT_DIR}/src/autkit/_native_build_key.py"
NATIVE_KEY_OBJ="autkit_native_build_key.o"
if ! NATIVE_KEY_SOURCE="$("${PYTHON_BIN}" "${NATIVE_KEY_TOOL}" --marker-source "${ROOT_DIR}")"; then
  echo "[build_leon] cannot compute the native build key with '${PYTHON_BIN} ${NATIVE_KEY_TOOL}'; "\
    "set PYTHON to a Python 3 interpreter" >&2
  exit 1
fi
# shellcheck disable=SC2086  # the compiler command and its flags are word lists
printf '%s\n' "${NATIVE_KEY_SOURCE}" |
  ${COMPILE:-cc} ${LEON_ARCH_FLAGS} ${LEON_LTO} ${LEON_EXTRA_CFLAGS_EFFECTIVE} -x c -c - \
    -o "${LEON_SRC}/${NATIVE_KEY_OBJ}.new"
if cmp -s "${LEON_SRC}/${NATIVE_KEY_OBJ}.new" "${LEON_SRC}/${NATIVE_KEY_OBJ}"; then
  rm -f "${LEON_SRC}/${NATIVE_KEY_OBJ}.new"
else
  mv -f "${LEON_SRC}/${NATIVE_KEY_OBJ}.new" "${LEON_SRC}/${NATIVE_KEY_OBJ}"
  rm -f "${LEON_SRC}/desauto"
fi
# The Leon build sets its own job count; a parent make's jobserver flags are
# dropped so the inner make neither warns nor inherits the parent's variables.
env -u MAKEFLAGS -u MFLAGS make -C "${LEON_SRC}" ${MAKE_ARGS[@]+"${MAKE_ARGS[@]}"} \
  COMPILE="${COMPILE:-cc}" \
  LEON_OPT_LEVEL="${LEON_OPT_LEVEL}" \
  LEON_ARCH_FLAGS="${LEON_ARCH_FLAGS}" \
  LEON_TUNE_FLAGS="${LEON_TUNE_FLAGS}" \
  LEON_LTO="${LEON_LTO}" \
  LEON_NDEBUG="${LEON_NDEBUG}" \
  LEON_SAFE_CFLAGS="${LEON_SAFE_CFLAGS}" \
  LEON_EXTRA_CFLAGS="${LEON_EXTRA_CFLAGS_EFFECTIVE}" \
  LEON_EXTRA_LDFLAGS="${LEON_EXTRA_LDFLAGS_EFFECTIVE}" \
  LEON_DEFAULT_MAX_BASE_SIZE="${LEON_DEFAULT_MAX_BASE_SIZE:-}" \
  LEON_MAX_NAME_LENGTH="${LEON_MAX_NAME_LENGTH:-}" \
  LEON_MAX_FILE_NAME_LENGTH="${LEON_MAX_FILE_NAME_LENGTH:-}" \
  LEON_KNOWN_IRREDUCIBLE_MAX="${LEON_KNOWN_IRREDUCIBLE_MAX:-}" \
  LEON_EXTRA_DEFINES="${LEON_EXTRA_DEFINES:-}" \
  LEON_BUILD_KEY_OBJ="${NATIVE_KEY_OBJ}" \
  desauto
if [[ "${WRITE_BUILD_KEY}" -eq 1 ]]; then
  printf '%s\n' "${BUILD_KEY}" > "${BUILD_KEY_PATH}"
fi

mkdir -p "${LEON_BIN_DIR}" "${BIN_DIR}"

PROMOTED_LOCALBIN=0
CANDIDATE_NOTE="candidate smoke skipped"
CANDIDATE_LOCALBIN="$(mktemp "${LEON_BIN_DIR}/desauto.nativebin.candidate.XXXXXX")"
trap 'rm -f "${CANDIDATE_LOCALBIN}"' EXIT
cp -f "${LEON_SRC}/desauto" "${CANDIDATE_LOCALBIN}"
chmod 0755 "${CANDIDATE_LOCALBIN}"

# The compiled Leon desauto binary lives at `${LEON_LOCALBIN}`
# (third_party/leon/desauto.nativebin); `${BIN_LOCALBIN}` is a relative symlink
# to it so the bin/ fallback path works without storing the binary twice.
# The candidate is renamed over the old binary, never copied into it: rewriting
# an executable in place can leave macOS refusing to run the new contents.
promote_localbin() {
  mv -f "${CANDIDATE_LOCALBIN}" "${LEON_LOCALBIN}"
  chmod 0755 "${LEON_LOCALBIN}"
  rm -f "${BIN_LOCALBIN}"
  ln -sf "../third_party/leon/desauto.nativebin" "${BIN_LOCALBIN}"
}

# A smoke check that cannot run (no interpreter, or autkit or an extension its
# probe needs cannot be imported: exit 2) promotes the binary with a warning;
# one that runs and fails does not.
SMOKE_STATUS=2
CANDIDATE_OUT=$'skip\t'"no Python interpreter '${PYTHON_BIN}' (set PYTHON)"
if command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  SMOKE_STATUS=0
  CANDIDATE_OUT="$(smoke_path "${CANDIDATE_LOCALBIN}" 2>/dev/null)" || SMOKE_STATUS=$?
fi
CANDIDATE_NOTE="${CANDIDATE_OUT#*$'\t'}"
if [[ "${SMOKE_STATUS}" -eq 0 ]]; then
  promote_localbin
  PROMOTED_LOCALBIN=1
elif [[ "${SMOKE_STATUS}" -eq 2 ]]; then
  echo "[build_leon] warning: promoting desauto without a smoke check: ${CANDIDATE_NOTE}" >&2
  promote_localbin
  PROMOTED_LOCALBIN=1
fi

# Both entry points run the build-validated binary next to them: third_party/leon/desauto.nativebin,
# and bin/desauto.nativebin (a link to it in the checkout, the packaged binary in a wheel).
for wrapper in "${LEON_WRAPPER}" "${BIN_DESAUTO_WRAPPER}"; do
  cat > "${wrapper}" <<'SH'
#!/usr/bin/env bash
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/desauto.nativebin" "$@"
SH
done
if [[ -x "${LEON_LOCALBIN}" ]]; then
  chmod 0755 "${LEON_LOCALBIN}"
fi

chmod 0755 "${LEON_WRAPPER}" "${BIN_DESAUTO_WRAPPER}"
echo "[build_leon] wrapper ready: ${LEON_WRAPPER}"
echo "[build_leon] bin entrypoint ready: ${BIN_DESAUTO_WRAPPER}"
if [[ "${PROMOTED_LOCALBIN}" -eq 1 ]]; then
  echo "[build_leon] promoted native bin: ${LEON_LOCALBIN}"
else
  # The previous desauto.nativebin stays in place, but this build failed.
  echo "[build_leon] new desauto failed validation and was not promoted: ${CANDIDATE_NOTE}" >&2
  exit 1
fi
echo "[build_leon] ready: ${LEON_WRAPPER}"

if command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" \
  ROOT_DIR="${ROOT_DIR}" \
  "${PYTHON_BIN}" - <<'PY'
import os
import sys
import tempfile

root = os.environ["ROOT_DIR"]
src = os.path.join(root, "src")
if src not in sys.path:
    sys.path.insert(0, src)

try:
    # The smoke helper is owned by the automorphism finder module; the local
    # alias keeps the probe concise.
    from autkit.automorphism import native_runtime as cab
except Exception as exc:
    print(
        "[build_leon] smoke-check skipped: cannot import "
        f"autkit.automorphism.native_runtime ({exc})"
    )
    raise SystemExit(0)

tmp_dir = tempfile.gettempdir()
paths = [
    os.path.join(root, "bin", "desauto.nativebin"),
    os.path.join(root, "bin", "desauto"),
]
wrapper_ok = False
for path in paths:
    try:
        ok, note = cab._desauto_smoke_path(path, tmp_dir=tmp_dir)
    except ImportError as exc:
        print(f"[build_leon] smoke-check skipped: cannot run the Desauto probe ({exc})")
        raise SystemExit(0)
    label = "ok" if ok else "warning"
    print(f"[build_leon] smoke-{label}: {path} -> {note}")
    if path.endswith("/desauto"):
        wrapper_ok = bool(ok)
if not wrapper_ok:
    raise SystemExit("[build_leon] wrapper did not resolve to a healthy backend")
PY
fi
