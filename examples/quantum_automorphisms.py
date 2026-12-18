"""Automorphisms of CSS and general stabilizer (QPCM) codes, direct sums, embeddings and large codes.

python examples/quantum_automorphisms.py
"""

from pathlib import Path

import numpy as np

import autkit

ROOT = Path(__file__).resolve().parents[1]

# --- CSS and general stabilizer (QPCM) codes ---
qgpu = ROOT / "codes/qgpu/n24_k8_d3"  # a corpus case holding hx and hz

# Default: search low-weight codewords, then compute the exact group that preserves them.
full = autkit.find_code_automorphisms(qgpu, kind="css", threads=1)
print("CSS [[24,8,3]] with search:", full["automorphisms"]["order"], "certified:", full["automorphisms"]["certified"])
assert full["automorphisms"]["order"] == "384" and full["automorphisms"]["certified"]

# low_weight_method="none": no search; the group preserving the given check rows (a subgroup, not certified).
rows_only = autkit.find_code_automorphisms(qgpu, kind="css", low_weight_method="none", threads=1)
group = rows_only["automorphisms"]
print("CSS [[24,8,3]] rows only:  ", group["order"], "certified:", group["certified"])
assert 384 % rows_only["automorphisms"]["order_int"] == 0

# A non-CSS code as an [X|Z] stabilizer matrix: the [[5,1,3]] code.
paulis = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")
five = np.array([[c in "XY" for c in p] + [c in "ZY" for c in p] for p in paulis], dtype=np.int8)
qpcm = autkit.find_code_automorphisms(five, kind="qpcm", threads=1)
print("QPCM [[5,1,3]]:", qpcm["automorphisms"]["order"])
assert qpcm["automorphisms"]["order"] == "360"

# --- Direct sums and embedded actions ---
# Direct-sum decomposition (decompose=True) on two copies of the [[4,2,2]] code: 2 * 144^2 = 41472.
h4 = np.ones((1, 4), dtype=np.int8)
z4 = np.zeros((1, 4), dtype=np.int8)
two_422 = {"hx": np.block([[h4, z4], [z4, h4]]), "hz": np.block([[h4, z4], [z4, h4]])}
decomp = autkit.find_code_automorphisms(two_422, kind="css", decompose=True, threads=1)
print("Two [[4,2,2]] copies (decompose=True):", decomp["automorphisms"]["order"])
assert decomp["automorphisms"]["order"] == "41472"

# Embedded code automorphisms (kind="embedded") on the [[4,2,2]] code with paired code halves.
code_422 = {"hx": h4, "hz": h4}
embedded = autkit.find_code_automorphisms(
    code_422, kind="embedded", embedding=autkit.EmbeddingSpec.two_code_blocks(4), threads=1
)
print("Embedded [[4,2,2]] (two_code_blocks):", embedded["automorphisms"]["order"])
assert int(embedded["automorphisms"]["order"]) >= 1

# --- Larger codes ---
# A high-rank code (stabilizer rank 48 > 28): Brouwer-Zimmermann (BZ) certifies its low-weight classes before any
# sampling. With certification off, the sampler finds the same group but cannot prove it complete.
qgpu_56 = autkit.find_code_automorphisms(ROOT / "codes/qgpu/n56_k8_d7", kind="css", threads=1)
group = qgpu_56["automorphisms"]
print("Large CSS [[56,8,7]] (BZ):", group["order"], "certified:", group["certified"])
assert qgpu_56["automorphisms"]["order"] == "28" and qgpu_56["automorphisms"]["certified"]
qgpu_56_sampled = autkit.find_code_automorphisms(
    ROOT / "codes/qgpu/n56_k8_d7",
    kind="css",
    low_weight_params={"geUpdate": "cc1"},
    engine_options={"certify": False},
    threads=1,
)
sampled = qgpu_56_sampled["automorphisms"]
print("Large CSS [[56,8,7]] (sampled):", sampled["order"], "certified:", sampled["certified"])
assert sampled["order"] == "28" and not sampled["certified"]

# Traces on the defining check rows of a 144-qubit bivariate-bicycle LDPC code.

bb_144 = autkit.find_code_automorphisms(
    ROOT / "codes/bivariate_bicycle/n144_k12",
    kind="css",
    low_weight_method="none",
    backend="traces",
    threads=1,
)
print("Large LDPC BB [[144,12,12]] (rows+traces):", bb_144["automorphisms"]["order"])
assert bb_144["automorphisms"]["order"] == "288"
