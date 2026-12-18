#!/usr/bin/env bash
# Install autkit (non-editable, default native build) into a clean virtual
# environment and check it from outside the source tree: `autkit doctor
# --profile development --smoke-desauto` (imports every native extension), the
# wheel's architecture tag on macOS, a corpus code read with `autkit.load_code`,
# two tiny exact automorphism orders, and the deadline routes that launch helper processes
# (an exact stage wider than 128 columns under `timeout_sec`). With
# AUTKIT_PURE_PYTHON=1 only the minimal profile is checked.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_ROOT="${SOURCE_ROOT:-${ROOT_DIR}}"
SOURCE_ROOT="$(cd "${SOURCE_ROOT}" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
CONSTRAINTS="${CONSTRAINTS:-}"
INSTALL_EXTRAS="${INSTALL_EXTRAS:-}"
KEEP_VENV="${KEEP_VENV:-0}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/autkit-install-smoke.XXXXXX")"
VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"

cleanup() {
  if [[ "${KEEP_VENV}" != "1" ]]; then
    rm -rf "${WORK_DIR}"
  fi
}
trap cleanup EXIT

if [[ -n "${CONSTRAINTS}" && ! -f "${CONSTRAINTS}" ]]; then
  echo "constraints file not found: ${CONSTRAINTS}" >&2
  exit 2
fi

INSTALL_SPEC="${SOURCE_ROOT}"
if [[ -n "${INSTALL_EXTRAS}" ]]; then
  INSTALL_SPEC="${SOURCE_ROOT}[${INSTALL_EXTRAS}]"
fi

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/python" -m pip install -U pip
if [[ -n "${CONSTRAINTS}" ]]; then
  "${VENV_DIR}/bin/python" -m pip install "${INSTALL_SPEC}" -c "${CONSTRAINTS}"
else
  "${VENV_DIR}/bin/python" -m pip install "${INSTALL_SPEC}"
fi
"${VENV_DIR}/bin/python" -m pip check

# Run from outside the checkout so nothing resolves through the source tree.
cd "${WORK_DIR}"
if [[ "${AUTKIT_PURE_PYTHON:-0}" == "1" ]]; then
  "${VENV_DIR}/bin/autkit" doctor --profile minimal
  exit 0
fi
"${VENV_DIR}/bin/autkit" doctor --profile development --smoke-desauto --tmp-dir "${WORK_DIR}/doctor"
CODES="${ROOT_DIR}/codes" "${VENV_DIR}/bin/python" - <<'PY'
import os
import platform
import sys
from importlib import metadata

import numpy as np

import autkit

wheel = metadata.distribution("autkit").read_text("WHEEL") or ""
tags = [line.split(":", 1)[1].strip() for line in wheel.splitlines() if line.startswith("Tag:")]
if sys.platform == "darwin" and not all(tag.endswith(platform.machine()) for tag in tags):
    raise SystemExit(f"wheel tags {tags} do not name the compiled architecture {platform.machine()}")
print(f"wheel tags ok: {tags}")
codes = os.environ["CODES"]
print("qgpu/n24_k8_d3 order:", autkit.find_code_automorphisms(f"{codes}/qgpu/n24_k8_d3", kind="css")["automorphisms"]["order"])

cases = [
    ("single parity check", np.array([[1, 1, 1]], dtype=np.uint8), 6),
    ("two repeated parity blocks", np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8), 8),
]
for name, matrix, expected_order in cases:
    for backend in ("desauto", "traces"):
        payload = autkit.find_code_automorphisms(matrix, kind="classical", backend=backend)
        order = int(payload["automorphisms"]["order"])
        if order != expected_order:
            raise SystemExit(f"{name} ({backend}): expected order {expected_order}, got {order}")
        print(f"automorphisms smoke ok: {name}; backend={backend}; order={order}")

# Under a deadline an exact stage wider than 128 columns runs as a helper
# process (qgpu/n56_k8_d7: 168 tripled columns); the helpers must come from the package.
deadline_runs = [
    ("traces", dict(backend="traces", low_weight_timeout_sec=1, timeout_sec=30)),
    ("desauto + stern", dict(low_weight_method="stern", low_weight_timeout_sec=1, timeout_sec=30)),
]
for name, options in deadline_runs:
    result = autkit.find_code_automorphisms(autkit.load_code(f"{codes}/qgpu/n56_k8_d7"), kind="css", **options)
    order = result["automorphisms"]["order"]
    if order != "28":
        raise SystemExit(f"{name}: expected order 28, got {order}")
    print(f"deadline smoke ok: {name}; order={order}; transport={result['raw'].get('binding_transport')}")
PY
