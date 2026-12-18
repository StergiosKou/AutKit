"""Quickstart: automorphisms, gates, membership and low-weight codewords of small codes.

python examples/quickstart.py
"""

import numpy as np

import autkit

# The [[4,2,2]] code: one all-ones X check and logical X operators X1X3, X2X3.
code_422 = {"hx": [[1, 1, 1, 1]], "lx": [[0, 1, 0, 1], [0, 0, 1, 1]]}
aut = autkit.find_code_automorphisms(code_422, kind="css")
print(autkit.format_search_report(aut))
print("order:", aut["automorphisms"]["order"], "certified:", aut["automorphisms"]["certified"])
assert aut["automorphisms"]["order"] == "144" and aut["automorphisms"]["certified"]

# Gate search and logical Clifford membership reuse the automorphism result.
gates = autkit.find_code_gates(code_422, families=("diagonal", "fold"), levels=(1, 2), automorphisms=aut)
print(autkit.format_search_report(gates))
cnot = autkit.logical_gate_membership(code_422, "CNOT_(0,1)", group="clifford", automorphisms=gates)
print("CNOT_(0,1) member:", cnot["member"], "word_verified:", cnot["word_verified"])
assert cnot["member"] and cnot["word_verified"]

# Low-weight codewords of the code spanned by the matrix rows: here the
# [7,3,4] simplex code (dual of Hamming), whose 7 nonzero words have weight 4.
simplex = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
payload, rows = autkit.find_low_weight_codewords(simplex, threads=1)
print("weight counts:", payload["weight_counts"])
assert rows is not None and rows.shape[0] == 7 and set(rows.sum(axis=1)) == {4}
