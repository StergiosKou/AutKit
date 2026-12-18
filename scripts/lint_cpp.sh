#!/usr/bin/env bash
# Static analysis of the C++ tree (src/cpp) with a small curated
# check set: clang-tidy when available (PATH, then Homebrew llvm), otherwise
# cppcheck. The checks live in src/cpp/.clang-tidy. Exits non-zero on any
# finding and on any analyser run that fails. Without staged nauty headers the
# graph sources read the headers of the bundled nauty archive. Set
# LINT_CPP_OPTIONAL=1 to skip (with a notice) when neither tool is installed;
# `pip install clang-tidy` provides a self-contained binary.
set -euo pipefail
shopt -s nullglob

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -z "${PYTHON:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON="python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
  else
    PYTHON="python"
  fi
fi
JOBS="${LINT_JOBS:-4}"

find_clang_tidy() {
  if [[ -n "${CLANG_TIDY:-}" ]]; then echo "$CLANG_TIDY"; return; fi
  local candidate
  for candidate in "$(command -v clang-tidy || true)" \
    "$(dirname "$PYTHON")/clang-tidy" \
    /opt/homebrew/opt/llvm/bin/clang-tidy /usr/local/opt/llvm/bin/clang-tidy; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then echo "$candidate"; return; fi
  done
}

sources=()
while IFS= read -r path; do sources+=("$path"); done < <(find src/cpp -name '*.cpp' | LC_ALL=C sort)

flags=(-std=c++17 -Isrc/cpp -Isrc/cpp/core -Isrc/cpp/cli -Isrc/cpp/bindings -DWORDSIZE=16)
if [[ "$(uname -s)" == Darwin ]]; then
  flags+=(-isysroot "$(xcrun --show-sdk-path)")
fi
# Bindings need the Python and nanobind headers; graph sources need nauty.
read -r -a py_flags <<<"$("$PYTHON" - <<'PY'
import importlib.util, os, sysconfig
out = []
for key in ("INCLUDEPY", "CONFINCLUDEPY"):
    path = sysconfig.get_config_var(key)
    if path and "-I" + path not in out:
        out.append("-I" + path)
spec = importlib.util.find_spec("nanobind")
if spec:
    root = os.path.dirname(spec.origin)
    out += ["-I" + os.path.join(root, "include"), "-I" + os.path.join(root, "ext", "robin_map", "include")]
print(" ".join(out))
PY
)"
flags+=("${py_flags[@]}")
have_nanobind=0
"$PYTHON" -c 'import nanobind' >/dev/null 2>&1 && have_nanobind=1
# OpenMP headers: some harnesses include <omp.h> unconditionally.
omp_header="$(printf '#include <omp.h>\n' | "${CXX:-c++}" -fopenmp -x c++ -E -M - 2>/dev/null |
  tr ' \\' '\n\n' | grep -m1 '/omp\.h$' || true)"
if [[ -z "$omp_header" ]]; then
  for candidate in /opt/homebrew/opt/libomp/include/omp.h /usr/local/opt/libomp/include/omp.h; do
    [[ -f "$candidate" ]] && omp_header="$candidate" && break
  done
fi
if [[ -n "$omp_header" ]]; then
  # Prefer Clang's own intrinsic headers when omp.h lives in GCC's private include directory.
  flags+=(-fopenmp -idirafter "$(dirname "$omp_header")")
fi
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
if [[ -f third_party/local/include/nauty.h ]]; then
  flags+=(-Ithird_party/local/include)
else
  # A pure-Python install stages no nauty build: lint the graph sources against
  # the headers the bundled (checksum-verified) release ships.
  archive=third_party/nauty/nauty2_9_3.tar.gz
  expected=9fc4edae04f88a0f5883985be3b39cf7f898fd6cc96e96b9ee25452743cc1b5b
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$archive" | cut -d' ' -f1)"
  else
    actual="$(shasum -a 256 "$archive" | cut -d' ' -f1)"
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "lint_cpp: $archive does not match its SHA-256" >&2
    exit 2
  fi
  # Every header the release ships: graph_aut.cpp includes nausparse.h,
  # traces.h and naurng.h, and they include others (traces.h needs gtools.h).
  headers=()
  while IFS= read -r member; do headers+=("$member"); done < <(
    tar -tzf "$archive" | grep -E '^nauty2_9_3/[^/]+\.h$')
  if [[ ${#headers[@]} == 0 ]]; then
    echo "lint_cpp: $archive ships no headers" >&2
    exit 2
  fi
  tar -xzf "$archive" -C "$workdir" "${headers[@]}"
  flags+=("-I$workdir/nauty2_9_3")
fi

selected=()
for src in "${sources[@]}"; do
  if [[ $have_nanobind == 0 && "$src" == src/cpp/bindings/* ]]; then
    echo "lint_cpp: skipping $src (nanobind not installed)"; continue
  fi
  selected+=("$src")
done

tidy="$(find_clang_tidy)"
if [[ -n "$tidy" ]]; then
  echo "lint_cpp: $("$tidy" --version | grep -m1 -i version) on ${#selected[@]} files"
  logdir="$workdir/logs"
  mkdir -p "$logdir"
  # Each unit is analyzed independently; shared headers are reported once per
  # unit, so findings are deduplicated below. Include paths contain no spaces.
  # Every run records its exit status: a crash or a failure without the usual
  # diagnostic format still fails the lint.
  LINT_CPP_FLAGS="${flags[*]}"
  export tidy logdir LINT_CPP_FLAGS
  printf '%s\0' "${selected[@]}" | xargs -0 -P "$JOBS" -n 1 sh -c \
    'log="$logdir/$(echo "$1" | tr / _)"; status=0
     "$tidy" --quiet "$1" -- $LINT_CPP_FLAGS >"$log.log" 2>&1 || status=$?
     echo "$status $1" >"$log.status"' sh
  # Normalise "dir/../" and the checkout prefix so a header reported from
  # several translation units appears once.
  findings="$(cat "$logdir"/*.log 2>/dev/null | grep -E '^[^ ].*: (warning|error): ' |
    perl -pe '1 while s#[^/]+/\.\./##; s#^\Q'"$ROOT"'/\E##' | LC_ALL=C sort -u || true)"
  failed=0
  for status_file in "$logdir"/*.status; do
    read -r status unit <"$status_file"
    if [[ "$status" != 0 ]]; then
      failed=$((failed + 1))
      echo "lint_cpp: clang-tidy exited $status on $unit:"
      cat "${status_file%.status}.log"
    fi
  done
  if [[ "$(find "$logdir" -name '*.status' | wc -l | tr -d ' ')" != "${#selected[@]}" ]]; then
    echo "lint_cpp: clang-tidy did not run on every unit" >&2
    exit 1
  fi
  if [[ -n "$findings" ]]; then
    echo "$findings"
    echo "lint_cpp: $(echo "$findings" | wc -l | tr -d ' ') finding(s)"
  fi
  if [[ -n "$findings" || $failed != 0 ]]; then
    [[ $failed == 0 ]] || echo "lint_cpp: $failed failed clang-tidy run(s)"
    exit 1
  fi
  echo "lint_cpp: clean"
  exit 0
fi

if command -v cppcheck >/dev/null 2>&1; then
  echo "lint_cpp: clang-tidy not found; using cppcheck"
  status=0
  cppcheck --quiet --error-exitcode=1 --std=c++17 --language=c++ \
    --enable=warning,performance,portability --inline-suppr \
    --suppress=missingIncludeSystem -Isrc/cpp -Isrc/cpp/core "${selected[@]}" || status=$?
  exit "$status"
fi

if [[ "${LINT_CPP_OPTIONAL:-0}" == 1 ]]; then
  echo "lint_cpp: neither clang-tidy nor cppcheck found; skipping C++ lint (pip install clang-tidy)"
  exit 0
fi
echo "lint_cpp: neither clang-tidy nor cppcheck found (pip install clang-tidy, or set LINT_CPP_OPTIONAL=1)" >&2
exit 2
