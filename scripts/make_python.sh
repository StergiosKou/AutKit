#!/usr/bin/env bash
# Print the interpreter `make` builds for when no PYTHON= is given, and what chose it.
#
#   make_python.sh [ROOT]   ->   "<interpreter> <chosen-by>"
#
# The extensions are built for one interpreter and load in no other, so the
# choice follows the environment the package runs in, most specific first:
#
#   VIRTUAL_ENV     the active virtual environment
#   CONDA_PREFIX    the active conda environment, unless it is conda's `base`
#   checkout-.venv  ROOT/.venv, the environment the install instructions create
#   PATH            `python`, else `python3`
#
# A virtual environment without an interpreter that runs (an active one, or
# ROOT/.venv) is an error, not a reason to take the next rule; so is an
# interpreter path that make cannot pass on (one with white space).
set -euo pipefail

root="${1:-.}"

choose() {
  case "$1" in
    *[[:space:]]*)
      echo "make_python.sh: the interpreter path has white space, which make cannot pass on: $1" >&2
      echo "  pass PYTHON=<interpreter> with a path free of it" >&2
      exit 1
      ;;
  esac
  printf '%s %s\n' "$1" "$2"
  exit 0
}

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
    echo "make_python.sh: VIRTUAL_ENV is $VIRTUAL_ENV, which has no bin/python;" >&2
    echo "  activate an environment that exists, unset VIRTUAL_ENV, or pass PYTHON=<interpreter>" >&2
    exit 1
  fi
  choose "$VIRTUAL_ENV/bin/python" VIRTUAL_ENV
fi
if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-base}" != base && -x "$CONDA_PREFIX/bin/python" ]]; then
  choose "$CONDA_PREFIX/bin/python" CONDA_PREFIX
fi
if [[ -x "$root/.venv/bin/python" ]]; then
  choose "$(cd "$root" && pwd)/.venv/bin/python" checkout-.venv
elif [[ -e "$root/.venv/pyvenv.cfg" || -L "$root/.venv/bin/python" ]]; then
  echo "make_python.sh: $root/.venv is a virtual environment whose bin/python does not run (its base interpreter is gone?);" >&2
  echo "  recreate it, remove it, or pass PYTHON=<interpreter>" >&2
  exit 1
fi
for name in python python3; do
  if command -v "$name" > /dev/null 2>&1; then
    choose "$name" PATH
  fi
done
echo "make_python.sh: no python or python3 on PATH; pass PYTHON=<interpreter>" >&2
exit 1
