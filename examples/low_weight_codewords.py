"""Low-weight codeword search, then automorphisms from the saved codeword store.

python examples/low_weight_codewords.py
"""

import tempfile
from pathlib import Path

import autkit

ROOT = Path(__file__).resolve().parents[1]

# The search runs on the code spanned by the matrix rows. The Golay code is
# self-dual, so its parity-check rows span the code itself (759 words of weight 8).
golay = ROOT / "codes/eqr/n24_k12_d8/h.npy"  # a matrix file; arrays work the same way

# Ranks up to 28 are enumerated exactly by default; completion_mode="off" makes this rank-12 code use the sampler.
payload, rows = autkit.find_low_weight_codewords(
    golay, low_weight_method="stern", trials=256, threads=1, seed=7, completion_mode="off", decompose=False
)
print("Stern weight counts:", payload["weight_counts"])
print("C++ search (s):", payload["native_search_sec"])
assert rows is not None and rows.sum(axis=1).min() == 8

with tempfile.TemporaryDirectory() as tmp:
    store = Path(tmp) / "golay.cw.npz"
    # The stored rows must hold the whole weight-8 class (all 759 words): the group
    # computed from them is the one preserving exactly these rows.
    # The sampler (here with the Canteaut-Chabaud walk) stops once its classes stop growing.
    payload, _ = autkit.find_low_weight_codewords(
        golay,
        low_weight_method="random-ge",
        completion_mode="off",
        decompose=False,
        seed=7,
        low_weight_params={"geUpdate": "cc1"},
        threads=1,
        store_out=store,
    )
    assert payload["weight_counts"] == {"8": 759}
    # Compute the group from the stored rows, with no second search.
    result = autkit.find_code_automorphisms(golay, kind="classical", store_in=store, threads=1)
    found = result["automorphisms"]
    print("order from the stored rows:", found["order"], "certified:", found["certified"])
    assert result["automorphisms"]["order"] == "244823040"
