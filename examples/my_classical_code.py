"""Paste a binary generator or parity-check matrix, then run python examples/my_classical_code.py."""

import autkit

# One row per generator or check, one column per coordinate. The code and
# its dual have the same permutation group. This Hamming example has order 168.
matrix = [
    [0, 0, 0, 1, 1, 1, 1],
    [0, 1, 1, 0, 0, 1, 1],
    [1, 0, 1, 0, 1, 0, 1],
]

result = autkit.find_code_automorphisms(matrix, kind="classical", threads=1, timeout_sec=30)
group = result["automorphisms"]
print("Status:", result["status"])
if group["order"] is not None:
    print("Group order:", group["order"], "Certified complete:", group["certified"])
    print("Generators (zero-based):", group["generators"])
else:
    print(result.get("error") or "No order available. Try increasing timeout_sec.")
