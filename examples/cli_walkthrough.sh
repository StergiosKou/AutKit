#!/usr/bin/env bash
# The autkit command line on corpus codes, checking each result. Run from the repository root:
#   bash examples/cli_walkthrough.sh
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH"
# Without an installed `autkit` entry point (a source checkout on PYTHONPATH),
# run the package with $PYTHON (default python3).
if ! command -v autkit >/dev/null 2>&1; then
  autkit() { "${PYTHON:-python3}" -m autkit "$@"; }
fi
out="$(mktemp -d "${TMPDIR:-/tmp}/autkit-cli-walkthrough.XXXXXX")"
trap 'rm -rf "$out"' EXIT

# check FILE KEY=VALUE...: assert JSON fields (dotted paths) of a result file.
check() {
  python3 - "$@" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
for spec in sys.argv[2:]:
    path, want = spec.split("=")
    value = data
    for key in path.split("."):
        value = value[key]
    assert str(value) == want, f"{sys.argv[1]}: {path} = {value!r}, expected {want}"
    print(f"ok  {path} = {value}")
PY
}

autkit doctor                                             # install health
autkit automorphisms --kind classical --code codes/eqr/n24_k12_d8 --out-json "$out/golay.json"
check "$out/golay.json" status=ok automorphisms.order=244823040
autkit automorphisms --kind classical --code codes/eqr/n24_k12_d8 --backend traces --out-json "$out/golay_traces.json"
check "$out/golay_traces.json" status=ok automorphisms.order=244823040
autkit automorphisms --kind css --code codes/qgpu/n24_k8_d3 --out-json "$out/qgpu.json"
check "$out/qgpu.json" status=ok automorphisms.order=384
autkit automorphisms --kind css --code codes/bivariate_bicycle/n144_k12 --low-weight-method none --backend traces --decompose --out-json "$out/bb144.json"
check "$out/bb144.json" status=ok automorphisms.order=288
autkit gates --hx 1111 --lx $'0101\n0011' --families fold,diagonal --out-dir "$out/gates" --out-json "$out/gates.json"
check "$out/gates.json" status=ok automorphisms.order=144 automorphisms.certified=True gates.diagonal.count=3
check "$out/gates/gates/fold.json" count=7
