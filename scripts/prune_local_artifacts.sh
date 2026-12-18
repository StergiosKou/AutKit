#!/usr/bin/env bash
# Remove generated build outputs, tool caches and, on request, benchmark runs.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRUNE_BENCHMARK_OUTPUTS=0

usage() {
  cat <<'EOF'
Usage: ./scripts/prune_local_artifacts.sh [options]

Remove disposable local artifacts without touching curated source files.
Symlinks and their parent directories are kept.

Default removals:
- packaging/build outputs such as build/, dist/, and *.egg-info/
- tool caches such as .pytest_cache, .mypy_cache, and .ruff_cache
- __pycache__, .pyc, and .DS_Store files outside Python virtual environments

Options:
  --prune-benchmark-outputs
                          Also remove generated benchmarking/runs/
  --help                  Show this message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prune-benchmark-outputs)
      PRUNE_BENCHMARK_OUTPUTS=1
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

cd "${ROOT_DIR}"

remove_path() {
  local path="$1"
  if [[ -L "${path}" ]]; then
    echo "[prune] keep symlink ${path}"
  elif [[ -d "${path}" ]]; then
    echo "[prune] remove local files under ${path}"
    # Symlinks are kept and never followed, even when their target is absent.
    find "${path}" -depth \( -type d -empty -o ! -type d ! -type l \) -delete
  elif [[ -e "${path}" ]]; then
    echo "[prune] remove ${path}"
    rm -f "${path}"
  fi
}

remove_file_list() {
  while IFS= read -r path; do
    [[ -n "${path}" ]] || continue
    remove_path "${path}"
  done
}

find . \( -path './.git' -o -path './.venv' -o -path './venv' \) -prune -o \
  \( -name '__pycache__' -o -name '.DS_Store' -o -name '.pytest_cache' -o -name '.mypy_cache' -o -name '.ruff_cache' \) -print | remove_file_list
find . \( -path './.git' -o -path './.venv' -o -path './venv' \) -prune -o \
  \( -name '*.pyc' -o -name '*.pyo' \) -print | remove_file_list
remove_path "build"
remove_path "dist"
remove_path "src/autkit.egg-info"

if [[ "${PRUNE_BENCHMARK_OUTPUTS}" == "1" ]]; then
  remove_path "benchmarking/runs"
fi

echo "[prune] done"
