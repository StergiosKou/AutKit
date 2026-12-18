#!/usr/bin/env bash
# Build a sanitized copy of the native extensions and CLIs under
# build/<asan|tsan>/root and exercise it. Release artifacts (src/autkit/*.so,
# bin/*) are never written: every make output path is redirected below and the
# script fails if a release artifact changes.
#
#   asan: ASan+UBSan extensions/CLIs (+ Leon desauto), a small Python test
#         subset with the ASan runtime preloaded, and Stern/random-GE/desauto
#         runs on a BB code.
#   tsan: ThreadSanitizer CLIs (OpenMP off: libomp is not TSan-instrumented)
#         running Stern and random-GE at 1/4/10 threads.
set -euo pipefail

SAN="${1:?usage: scripts/sanitize_native.sh asan|tsan}"
CALLER_PWD="$PWD"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
if [[ "$PYTHON" == */* && "$PYTHON" != /* ]]; then
  if [[ -e "$CALLER_PWD/$PYTHON" ]]; then
    PYTHON="$(cd "$CALLER_PWD/$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")"
  else
    PYTHON="$ROOT/$PYTHON"
  fi
fi
cd "$ROOT"
SAN_DIR="$ROOT/build/$SAN"
TREE="$SAN_DIR/root"
JOBS="${SANITIZE_JOBS:-4}"

case "$SAN" in
  asan)
    SAN_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined"
    OPENMP_SETTING=1
    ;;
  tsan)
    SAN_FLAGS="-fsanitize=thread"
    OPENMP_SETTING=0
    ;;
  *) echo "unknown sanitizer: $SAN" >&2; exit 2 ;;
esac
# ASan's fake stack (its stack-use-after-return check) does not keep the 64-byte
# stack alignment that AVX-512 code relies on.
export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:abort_on_error=0:detect_stack_use_after_return=0}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
export TSAN_OPTIONS="${TSAN_OPTIONS:-halt_on_error=1:abort_on_error=0:second_deadlock_stack=1}"

# A crashing process must not wait on the macOS crash reporter.
ulimit -c 0

release_hash() {
  find src/autkit bin -maxdepth 1 -type f \( -name '_*_native*' -o -path 'bin/*' \) -print0 |
    LC_ALL=C sort -z | xargs -0 shasum -a 256
}
before="$(release_hash)"

# 1. Sanitized extensions and CLIs, every output under $SAN_DIR.
EXT="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")')"
PKG="$TREE/src/autkit"
mkdir -p "$PKG" "$TREE/bin"
ext_overrides=()
for pair in AUTOMORPHISM_NB_EXT:_automorphism_native GRAPH_BUILD_NB_EXT:_graph_build_native \
  GRAPH_AUT_NB_EXT:_graph_aut_native GRAPH_PIPELINE_NB_EXT:_graph_pipeline_native \
  CSS_LOGICAL_COMM_NB_EXT:_css_logical_comm_native CSS_LOGICAL_DIAG_NB_EXT:_css_logical_diag_native \
  STERN_GE_LW_NB_EXT:_stern_ge_lw_native BZ_LW_NB_EXT:_bz_lw_native \
  LOGICAL_GROUP_NB_EXT:_logical_group_native; do
  ext_overrides+=("${pair%%:*}=$PKG/${pair##*:}$EXT")
done
CXX="${CXX:-g++}"
# The extension suffix above is this interpreter's: make must build for it, not choose one itself.
make -j"$JOBS" PYTHON="$PYTHON" CXX="$CXX" \
  BIN_DIR="$TREE/bin" NB_BUILD_DIR="$SAN_DIR/nb" CPP_CORE_BUILD_DIR="$SAN_DIR/cpp" \
  BASE_CXXFLAGS="-O1 -g -std=c++17 -pthread -fno-omit-frame-pointer $SAN_FLAGS" \
  PRODUCTION_CXXFLAGS= LDFLAGS="$SAN_FLAGS" OPENMP="$OPENMP_SETTING" \
  "${ext_overrides[@]}" \
  build-automorphisms build-graph-aut \
  build-css-logical-diag build-css-logical-depth1 build-css-logical-comm build-stern-ge-lw \
  $([[ "$SAN" == asan ]] && echo build-python-native)
# TSan-instrumented extensions cannot load into an uninstrumented interpreter,
# so the TSan tree ships no extensions and the smoke runs the sanitized CLIs.
[[ "$SAN" == tsan ]] && rm -f "$PKG"/_*_native*

# 2. A source-tree mirror whose bin/ and extensions are the sanitized ones.
#    The package resolves its helpers from the checkout it runs from: this tree.
for entry in Makefile scripts codes tests pyproject.toml; do
  ln -sfn "$ROOT/$entry" "$TREE/$entry"
done
mkdir -p "$TREE/src"
ln -sfn "$ROOT/src/cpp" "$TREE/src/cpp"
# Excluded names are also protected from --delete, so the sanitized
# extensions built above survive the sync.
rsync -a --delete --exclude '__pycache__' --exclude '_*_native*' "$ROOT/src/autkit/" "$PKG/"
# benchmarking/ pins autkit to its own checkout, so it must live in the tree.
rsync -a --delete --exclude '__pycache__' --exclude runs "$ROOT/benchmarking/" "$TREE/benchmarking/"
# The sanitized Leon is kept between runs while it carries the key of the native sources now in the
# checkout; one built from other sources would be refused by the package it is run from.
leon_is_current() {
  [[ -x "$TREE/bin/desauto.nativebin" ]] || return 1
  local carried sources
  carried="$("$PYTHON" src/autkit/_native_build_key.py --embedded "$TREE/bin/desauto.nativebin" 2>/dev/null)" || return 1
  sources="$("$PYTHON" src/autkit/_native_build_key.py .)" || return 1
  [[ "$carried" == "$sources" ]]
}
if [[ "$SAN" == asan ]] && ! leon_is_current; then
  # Leon desauto, built from a private copy so third_party/leon keeps its objects.
  rm -rf "$SAN_DIR/leon-src"
  mkdir -p "$SAN_DIR/leon-src/third_party" "$SAN_DIR/leon-src/scripts" "$SAN_DIR/leon-src/bin"
  rsync -a --exclude '*.o' --exclude '.autkit-build-key' "$ROOT/third_party/leon" "$SAN_DIR/leon-src/third_party/"
  rsync -a "$ROOT/scripts/" "$SAN_DIR/leon-src/scripts/"
  # desauto.c includes the caller lifeline from src/cpp, which the copy reaches as in the checkout.
  mkdir -p "$SAN_DIR/leon-src/src"
  ln -sfn "$ROOT/src/cpp" "$SAN_DIR/leon-src/src/cpp"
  # ... and the build key tool, alone: the copy holds no autkit package.
  mkdir -p "$SAN_DIR/leon-src/src/autkit"
  ln -sfn "$ROOT/src/autkit/_native_build_key.py" "$SAN_DIR/leon-src/src/autkit/_native_build_key.py"
  LEON_SANITIZE=both LEON_BUILD_PROFILE=large bash "$SAN_DIR/leon-src/scripts/build_leon.sh" \
    >"$SAN_DIR/leon-build.log" 2>&1 || { tail -40 "$SAN_DIR/leon-build.log"; exit 1; }
  cp -f "$SAN_DIR/leon-src/bin/desauto" "$SAN_DIR/leon-src/bin/desauto.nativebin" "$TREE/bin/" 2>/dev/null || true
fi
# The runtime tries bin/ first and third_party/leon after it, so link the tree's
# third_party/leon to the sanitized Leon build (asan) or the release one (tsan).
if [[ "$SAN" == asan ]]; then
  mkdir -p "$TREE/third_party"
  ln -sfn "$SAN_DIR/leon-src/third_party/leon" "$TREE/third_party/leon"
else
  mkdir -p "$TREE/third_party"
  ln -sfn "$ROOT/third_party/leon" "$TREE/third_party/leon"
fi

preload_var=""
preload_value=""
if [[ "$SAN" == asan && "$(uname -s)" == Darwin ]]; then
  # Python itself is not instrumented; preload the runtime the extensions use.
  # A framework Python's bin/ stub re-executes Python.app after the ASan
  # runtime has removed itself from DYLD_INSERT_LIBRARIES, and SIP-protected
  # launchers (/usr/bin/env, /bin/sh) strip DYLD_* outright. So build a shim
  # virtualenv whose bin/python re-exports the preload and execs Python.app;
  # sys.executable then names the shim and Python subprocesses stay sanitized.
  preload_var=DYLD_INSERT_LIBRARIES
  preload_value="$("${CXX:-c++}" -print-file-name=libclang_rt.asan_osx_dynamic.dylib)"
  read -r app_python site_packages < <("$PYTHON" -c '
import os, sys, sysconfig
app = os.path.join(sys.base_prefix, "Resources", "Python.app", "Contents", "MacOS", "Python")
print(app if os.path.exists(app) else os.path.realpath(sys._base_executable), sysconfig.get_paths()["purelib"])')
  shim="$SAN_DIR/venv"
  py_version="$(basename "$(dirname "$site_packages")")"
  rm -rf "$shim"
  mkdir -p "$shim/bin" "$shim/lib/$py_version"
  ln -s "$site_packages" "$shim/lib/$py_version/site-packages"
  venv_cfg="$("$PYTHON" -c 'import sys, os; print(os.path.join(sys.prefix, "pyvenv.cfg"))')"
  cp "$venv_cfg" "$shim/pyvenv.cfg"
  cat >"$shim/bin/python" <<SHIM
#!/bin/bash
export DYLD_INSERT_LIBRARIES="$preload_value"
export __PYVENV_LAUNCHER__="$shim/bin/python"
exec "$app_python" "\$@"
SHIM
  chmod +x "$shim/bin/python"
  PYTHON="$shim/bin/python"
  preload_var=""
elif [[ "$SAN" == asan ]]; then
  preload_var=LD_PRELOAD
  libasan="$("$CXX" -print-file-name=libasan.so)"
  if [[ -z "$libasan" || "$libasan" == "libasan.so" ]]; then
    # Clang on Linux installs its shared ASan runtime as libclang_rt.asan-*.so
    # or (with LLVM_ENABLE_PER_TARGET_RUNTIME_DIR=ON) libclang_rt.asan.so.
    arch="$(uname -m)"
    for cand in "libclang_rt.asan-${arch}.so" "libclang_rt.asan_${arch}.so" "libclang_rt.asan.so"; do
      probe="$("$CXX" -print-file-name="$cand")"
      if [[ -n "$probe" && "$probe" != "$cand" && -f "$probe" ]]; then
        libasan="$probe"
        break
      fi
    done
  fi
  libstdcxx="$("$CXX" -print-file-name=libstdc++.so)"
  if [[ -z "$libstdcxx" || "$libstdcxx" == "libstdc++.so" ]]; then
    libstdcxx="$("$CXX" -print-file-name=libstdc++.so.6)"
  fi
  # Python is a C binary without DT_NEEDED libstdc++.so; preload libstdc++
  # after libasan.so so libasan's __cxa_throw interceptor resolves real___cxa_throw
  # before any nanobind extension throws a C++ exception.
  if [[ -z "$libasan" || "$libasan" == "libasan.so" ]]; then
    echo "sanitize_native: failed to locate shared ASan runtime via ${CXX}" >&2
    exit 1
  elif [[ -n "$libstdcxx" && "$libstdcxx" != "libstdc++.so" && "$libstdcxx" != "libstdc++.so.6" ]]; then
    preload_value="${libasan}:${libstdcxx}"
  else
    preload_value="$libasan"
  fi
fi
if [[ "$SAN" == tsan ]]; then
  # Leon desauto is single-threaded C: reuse a copy of the release binary.
  for tool in desauto desauto.nativebin; do
    [[ -e "bin/$tool" ]] && cp -f "bin/$tool" "$TREE/bin/$tool"
  done
fi

run_sanitized() {
  (
    export SANITIZE_TREE="$TREE" PYTHONPATH="$TREE/src"
    [[ -n "$preload_var" ]] && export "$preload_var=$preload_value"
    cd "$TREE"
    if [[ "$SAN" == asan || "$SAN" == tsan ]] && command -v setarch >/dev/null 2>&1 && setarch "$(uname -m)" -R true >/dev/null 2>&1; then
      exec setarch "$(uname -m)" -R "$@"
    fi
    exec "$@"
  )
}

check_log() {
  if grep -E 'ERROR: AddressSanitizer|runtime error:|WARNING: ThreadSanitizer|ERROR: LeakSanitizer' "$1"; then
    echo "sanitize_native: sanitizer report in $1" >&2
    exit 1
  fi
}

LOG_DIR="$SAN_DIR/logs"
mkdir -p "$LOG_DIR"
WORK="$SAN_DIR/work"
mkdir -p "$WORK"

if [[ "$SAN" == asan ]]; then
  # 3a. Python subset against the sanitized extensions.
  run_sanitized "$PYTHON" - <<'PY'
import autkit, autkit._stern_ge_lw_native as m, os
root = os.environ["SANITIZE_TREE"]
assert autkit.__file__.startswith(root), autkit.__file__
assert m.__file__.startswith(root), m.__file__
print("sanitized package:", autkit.__file__)
PY
  # The RSS-growth tests (peak_rss, the many-qubit involution classes) measure the allocator, which ASan's
  # redzones and quarantine inflate.
  run_sanitized "$PYTHON" -m pytest -q -p no:cacheprovider \
    -m "" -x \
    tests/native \
    tests/low_weight/test_memory_limits.py \
    tests/low_weight/test_low_weight_class_retention.py \
    tests/low_weight/test_low_weight_payload.py \
    -k "not sanitizers and not compile_only and not peak_rss and not involution_classes_on_many_qubits" \
    tests/automorphism/test_no_search.py \
    tests/algebra/test_group_intersection_native.py \
    tests/quantum/test_logical_group.py::test_logical_generator_membership_decides_with_a_word \
    tests/quantum/test_logical_group.py::test_random_subgroup_membership_agrees_with_the_closure_oracle \
    2>&1 | tee "$LOG_DIR/pytest.log" | tail -5
  check_log "$LOG_DIR/pytest.log"
fi

# 3b. Stern, random-GE and desauto (asan) / threaded paths (tsan) on a BB code.
run_sanitized "$PYTHON" scripts/sanitize_smoke.py --san "$SAN" --work "$WORK" \
  2>&1 | tee "$LOG_DIR/smoke.log" | tail -12
check_log "$LOG_DIR/smoke.log"

after="$(release_hash)"
if [[ "$before" != "$after" ]]; then
  echo "sanitize_native: release artifacts changed" >&2
  exit 1
fi
echo "sanitize_native: $SAN clean (release artifacts unchanged)"
