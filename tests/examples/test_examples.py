"""Run the standalone Python examples, the CLI walkthrough and the notebook against their reference results."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from _test_paths import ROOT

EXAMPLES = ROOT / "examples"
SCRIPTS = [*sorted(EXAMPLES.glob("*.py")), EXAMPLES / "cli_walkthrough.sh"]
NEEDS = {
    "detector_error_models.py": "stim",
    "low_weight_detectors.py": "stim",
    "surface_code_stimflow.py": "stimflow",
}
# Smaller runs of the longer examples; --out also exercises the circuit export.
ARGS = {
    "apm_fold_gates.py": ["--max-n", "1300", "--out", "{tmp}"],
    "all_gates.py": ["--out", "{tmp}"],
}


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_example_runs(script, tmp_path) -> None:
    if script.name in NEEDS:
        pytest.importorskip(NEEDS[script.name])
    command = ["bash", str(script)] if script.suffix == ".sh" else [sys.executable, str(script)]
    command += [arg.format(tmp=tmp_path / "out") for arg in ARGS.get(script.name, [])]
    # A source checkout has no `autkit` entry point: the walkthrough then runs `$PYTHON -m autkit`.
    # Keep `ROOT / "src"` on PYTHONPATH (not `ROOT`) so examples cannot accidentally import `benchmarking`.
    env = {**os.environ, "TMPDIR": str(tmp_path), "PYTHON": sys.executable, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    if script.suffix == ".sh":
        assert "ok  automorphisms.order = 244823040" in done.stdout
        assert "ok  automorphisms.order = 384" in done.stdout
    if script.name in ARGS:
        assert any((tmp_path / "out").rglob("*_physical.qasm")) and any((tmp_path / "out").rglob("*_logical.qasm"))


def test_getting_started_notebook_runs(tmp_path) -> None:
    # Every code cell in order, in one interpreter, as Jupyter runs them; the cells assert their own results.
    notebook = json.loads((EXAMPLES / "getting_started.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    env = {**os.environ, "TMPDIR": str(tmp_path), "PYTHONPATH": str(ROOT / "src")}
    command = [sys.executable, "-c", "\n\n".join(cells)]
    done = subprocess.run(command, cwd=EXAMPLES, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
