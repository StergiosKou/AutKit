"""Automorphism groups of classical binary codes, and the three exact backends (four modes) on the same code.

python examples/classical_automorphisms.py
"""

import time
from pathlib import Path

import numpy as np

import autkit

ROOT = Path(__file__).resolve().parents[1]

# A code is a matrix (array, nested lists, matrix text) or a path to a matrix file or corpus case.
hamming = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
golay = ROOT / "codes/eqr/n24_k12_d8"  # extended Golay [24,12,8]
n48k42 = ROOT / "codes/codetables_gf2/n48k42"  # a case inside a packed code-table family

for name, code, known in (
    ("Hamming [7,4,3]", hamming, 168),
    ("Golay [24,12,8]", golay, 244823040),
    ("codetables [48,42]", n48k42, 30965760),
):
    group = autkit.find_code_automorphisms(code, kind="classical", threads=1)["automorphisms"]
    print(f"{name}: |Aut| = {group['order']} (certified: {group['certified']}, {group['generator_count']} generators)")
    assert group["certified"] and group["order_int"] == known

# Every exact backend returns the same group; their speed depends on the code.
for label, backend, engine_options in (
    ("desauto (code)", "desauto", None),
    ("desauto (matrix)", "desauto", {"desauto_mode": "matrix"}),
    ("traces", "traces", None),
    ("nauty", "nauty", None),
):
    start = time.perf_counter()
    result = autkit.find_code_automorphisms(
        golay, kind="classical", backend=backend, threads=1, engine_options=engine_options
    )
    group = result["automorphisms"]
    print(f"Golay with {label:16} |Aut| = {group['order']}  {time.perf_counter() - start:.2f} s")
    assert result["status"] == "ok" and group["certified"] and group["order_int"] == 244823040
