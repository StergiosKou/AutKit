"""Check an installed autkit without the repository.

Runs the README quickstart examples on inline codes and checks every exact result, and launches the
packaged helper executables:

    python scripts/wheel_smoke.py
"""

from importlib.metadata import version

import numpy as np

import autkit

hamming = [[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
for backend in ("desauto", "nauty", "traces"):
    aut = autkit.find_code_automorphisms(hamming, kind="classical", backend=backend)["automorphisms"]
    assert (aut["order"], aut["certified"]) == ("168", True), (backend, aut["order"], aut["certified"])

payload, rows = autkit.find_low_weight_codewords(hamming)
assert payload["weight_counts"] == {"3": 7} and rows is not None and rows.shape == (7, 7), payload["weight_counts"]

code = {"hx": [[1, 1, 1, 1]], "hz": [[1, 1, 1, 1]]}
aut = autkit.find_code_automorphisms(code)["automorphisms"]
assert (aut["order"], aut["certified"]) == ("144", True), aut["order"]

gates = autkit.find_code_gates(code)
counts = {name: block["count"] for name, block in gates["gates"].items()}
assert counts == {"swap-transversal": 5, "fold": 7, "transversal-clifford": 2, "diagonal": 3}, counts

member = autkit.logical_gate_membership(code, "SWAP_(0,1)", group="clifford", automorphisms=gates)
assert member["member"] and member["word_verified"], member

# The [[8,3,2]] cube code: X check on all eight corners, Z checks on four independent faces.
faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [0, 2, 4, 6]]
cube = {"hx": [[1] * 8], "hz": [[int(q in face) for q in range(8)] for face in faces]}
diagonal = autkit.find_code_gates(cube, families=("diagonal",), levels=(1, 2, 3))["gates"]["diagonal"]["gates"]
assert [g["logical_action"] for g in diagonal if g["level"] == 3] == ["CCZ[0,1,2]"], diagonal
aut = autkit.find_code_automorphisms(cube)["automorphisms"]
assert (aut["order"], aut["certified"]) == ("21504", True), aut["order"]

n = 10
generators = [f"CNOT_({q},{q + 1})" for q in range(n - 1)] + [f"CNOT_({q + 1},{q})" for q in range(n - 1)] + ["S_0"]
result = autkit.logical_gate_membership(None, gates=["SWAP_(0,9)", "CZ_(0,9)", "H_5"], group=generators, k=n)
assert [row["member"] for row in result["results"]] == [True, True, False], result["results"]
assert str(result["order"]) == "13202397326381118267146894324006590306949529600", result["order"]

# The 50-qubit toric code: with a deadline, the exact stage (150 tripled columns) runs in the packaged helpers.
H = (np.eye(5, dtype=np.int8) + np.roll(np.eye(5, dtype=np.int8), 1, axis=1)) % 2
I5 = np.eye(5, dtype=np.int8)
toric = {"hx": np.hstack([np.kron(H, I5), np.kron(I5, H.T)]), "hz": np.hstack([np.kron(I5, H), np.kron(H.T, I5)])}
for backend in ("desauto", "traces"):
    found = autkit.find_code_automorphisms(toric, backend=backend, low_weight_timeout_sec=1, timeout_sec=60)
    got = (found["automorphisms"]["order"], found["automorphisms"]["certified"], found["raw"].get("binding_transport"))
    assert got == ("400", True, "subprocess"), (backend, got)

print(f"autkit {version('autkit')}: smoke checks passed")
