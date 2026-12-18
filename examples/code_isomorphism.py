"""Certified isomorphism of two classical codes and of two stabilizer codes.

python examples/code_isomorphism.py
"""

import numpy as np

import autkit

# Classical: a Hamming [7,4,3] generator matrix and a column-permuted copy.
left = np.array(
    [[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8
)
right = left[:, np.random.default_rng(7).permutation(7)]
found = autkit.find_code_isomorphism(left, right)
print("classical isomorphic:", found["isomorphic"], "map:", found["permutation_right_to_left"])
assert found["isomorphic"] and autkit.validate_code_isomorphism(left, right, found["permutation_right_to_left"])

# Quantum: stabilizers X0, Z1, Y2, and the same code after a Hadamard on qubit 0.
n = 3
stab = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]], dtype=np.int8)
hadamard_0 = stab[:, [n, 1, 2, 0, 4, 5]]  # swap the X and Z columns of qubit 0
local = autkit.find_code_isomorphism(stab, hadamard_0, kind="qpcm", action="local-clifford")
plain = autkit.find_code_isomorphism(stab, hadamard_0, kind="qpcm", action="qubit-permutation")
print("local-Clifford isomorphic:", local["isomorphic"], "| qubit permutation only:", plain["isomorphic"])
assert local["isomorphic"] and local["positive_result_certified"]
assert plain["isomorphic"] is False and plain["negative_result_certified"]
