"""`engine_options={"certify": False}` turns certification first off on every route that certifies by default."""

from __future__ import annotations

import numpy as np
import pytest
from _code_fixtures import repo_code

import autkit
from autkit.automorphism import certification_first


@pytest.fixture(scope="module")
def css_code() -> dict[str, np.ndarray]:
    # The [[48,6]] hyperbolic surface code: above the certification-first rank, and certified by default.
    code = repo_code("hyperbolic/surface_n48_k6")
    return {"hx": np.asarray(code["hx"], np.uint8), "hz": np.asarray(code["hz"], np.uint8)}


ROUTES = {
    "automorphisms": lambda code, e: autkit.find_code_automorphisms(code, kind="css", threads=2, engine_options=e),
    # The [X|Z] routes certify on the rows' tripled lift.
    "two-block": lambda code, e: autkit.find_code_automorphisms(
        code, kind="css", search_encoding="two_block", threads=2, engine_options=e
    ),
    "qubit-permutation": lambda code, e: autkit.find_code_automorphisms(
        code, kind="css", search_encoding="qubit_permutation", threads=2, engine_options=e
    ),
    "embedded": lambda code, e: autkit.find_code_automorphisms(
        code, kind="embedded", embedding=autkit.EmbeddingSpec.two_copy_blocks(48), threads=2, engine_options=e
    ),
    "gates": lambda code, e: autkit.find_code_gates(code, families=("fold",), threads=2, engine_options=e),
    "logical-group": lambda code, e: autkit.find_logical_group(code, threads=2, engine_options=e),
    "membership": lambda code, e: autkit.logical_gate_membership(
        code, "CNOT_(0,1)", group="automorphism", threads=2, engine_options=e
    ),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_certify_false_skips_every_certification_step(monkeypatch, css_code, route: str) -> None:
    attempts: list[str] = []
    real = certification_first.certification_attempt
    monkeypatch.setattr(
        certification_first, "certification_attempt", lambda *a, **k: attempts.append("attempt") or real(*a, **k)
    )
    ROUTES[route](css_code, None)
    assert attempts, "the default certifies first on this code"
    attempts.clear()
    result = ROUTES[route](css_code, {"certify": False})
    assert attempts == []
    assert result["status"] == "ok"
