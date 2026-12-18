"""Stabilizer-code and classical code-table automorphism orders against reference tables."""

from __future__ import annotations

import json

import numpy as np
import pytest
from _code_fixtures import (
    _assert_rows_reduce_to_zero,
    _tripled,
    corpus,
    repo_code,
    validate_qpcm_permutation,
)
from _test_paths import ROOT

from autkit import find_code_automorphisms

REFERENCE = ROOT / "benchmarking" / "reference" / "magma_codetables"
ORDERS = json.loads((REFERENCE / "magma_orders.json").read_text(encoding="utf-8"))
FIXTURES = json.loads((REFERENCE / "fixture_identity.json").read_text(encoding="utf-8"))["fixtures"]
GF2_REFERENCE = ROOT / "benchmarking" / "reference" / "magma_codetables_gf2" / "magma_orders.json"
GF2_ORDERS = json.loads(GF2_REFERENCE.read_text(encoding="utf-8"))
# Two codes per length 3..17 (k = 1 and k = n // 2): every size the table spans cheaply,
# plus n24k2, whose stabilizer rank 22 is certified by streamed rowspace enumeration.
KEYS = [*dict.fromkeys(key for n in range(3, 18) for key in (f"n{n}k1", f"n{n}k{n // 2}") if key in ORDERS), "n24k2"]

# Representative quantum codetables across 28 <= n <= 32 qubits, every one certified by BZ (per direct-sum component),
# including the indecomposable high-rank (r = n > 28) k = 0 cases.
CODETABLES_28_TO_32_QUANTUM: tuple[tuple[str, int, str], ...] = (
    ("n28k1", 28, "full-code-group"),
    ("n28k2", 168, "full-code-group"),
    ("n28k14", 21, "full-code-group"),
    ("n29k0", 812, "full-code-group"),
    ("n29k2", 336, "full-code-group"),
    ("n29k15", 5760, "full-code-group"),
    ("n30k2", 1344, "full-code-group"),
    ("n30k4", 9216, "full-code-group"),
    ("n31k0", 62, "full-code-group"),
    ("n31k2", 8064, "full-code-group"),
    ("n31k3", 6912, "full-code-group"),
    ("n31k11", 60, "full-code-group"),
    ("n32k0", 64, "full-code-group"),
    ("n32k2", 64512, "full-code-group"),
    ("n32k3", 69120, "full-code-group"),
    ("n32k4", 1105920, "full-code-group"),
    ("n32k5", 62, "full-code-group"),
    ("n32k12", 360, "full-code-group"),
)

# Representative classical binary linear codetables across 28 <= n <= 32 compared against Magma.
CODETABLES_28_TO_32_CLASSICAL: tuple[str, ...] = (
    "n28k14",
    "n29k6",
    "n30k6",
    "n31k3",
    "n31k16",
    "n32k6",
    "n32k17",
)


@pytest.mark.medium
@pytest.mark.parametrize("key", KEYS)
def test_code_table_order_matches_magma(key: str) -> None:
    matrix = corpus(FIXTURES[key]["local_case"])["s"].astype(np.int8)
    result = find_code_automorphisms(matrix, kind="qpcm", seed=1, threads=1, timeout_sec=60)
    assert result["status"] == "ok"
    assert result["automorphisms"]["order_int"] == int(ORDERS[key]["order"])
    assert result["automorphisms"]["group_scope"] == "full-code-group"


@pytest.mark.medium
@pytest.mark.parametrize(("key", "expected_order", "expected_scope"), CODETABLES_28_TO_32_QUANTUM)
def test_codetables_28_to_32_quantum_automorphisms(key: str, expected_order: int, expected_scope: str) -> None:
    matrix = repo_code(f"codetables/{key}")["s"].astype(np.int8)
    n_qubits = matrix.shape[1] // 2
    tripled = _tripled(matrix)
    # BZ certifies the classes with no wall-clock budget, so the scope does not depend on the machine's load.
    result = find_code_automorphisms(
        matrix, kind="qpcm", decompose=True, low_weight_method="bz", timeout_sec=None, low_weight_timeout_sec=0
    )
    assert result["status"] == "ok"
    aut = result["automorphisms"]
    assert aut["group_scope"] == expected_scope
    assert aut["order_int"] == expected_order
    for gen in aut["generators"]:
        perm = validate_qpcm_permutation(gen, n_qubits)
        _assert_rows_reduce_to_zero(tripled, tripled[:, perm])


@pytest.mark.medium
@pytest.mark.parametrize(("key", "expected_order"), [("n28k2", 168), ("n29k0", 812), ("n32k4", 1105920)])
def test_the_default_search_matches_the_reference_orders(key: str, expected_order: int) -> None:
    # No method, no budget: the defaults (enumeration, BZ-first, then the saturation stop) on a deadline far above the
    # one to two seconds these take, so they are checked against the references too.
    matrix = repo_code(f"codetables/{key}")["s"].astype(np.int8)
    result = find_code_automorphisms(matrix, kind="qpcm", decompose=True, timeout_sec=120)
    assert result["status"] == "ok"
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert result["automorphisms"]["order_int"] == expected_order


@pytest.mark.medium
@pytest.mark.parametrize("key", CODETABLES_28_TO_32_CLASSICAL)
def test_codetables_28_to_32_classical_matches_magma(key: str) -> None:
    matrix = repo_code(f"codetables_gf2/{key}")["g"].astype(np.int8)
    result = find_code_automorphisms(matrix, kind="classical", decompose=True, timeout_sec=20.0)
    assert result["status"] == "ok"
    aut = result["automorphisms"]
    assert aut["group_scope"] == "full-code-group"
    assert aut["order_int"] == int(GF2_ORDERS[key]["order"])
    for gen in aut["generators"]:
        perm = np.asarray(gen, dtype=np.int64)
        _assert_rows_reduce_to_zero(matrix, matrix[:, perm])
