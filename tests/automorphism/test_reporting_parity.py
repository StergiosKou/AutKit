"""The graph backends report a certified search where Desauto does, and a dump names the whole code."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import corpus, golay24, repo_code

import autkit


@pytest.mark.parametrize("backend", ["desauto", "traces", "nauty"])
def test_a_certified_search_reads_the_same_on_every_backend(backend: str) -> None:
    # Traces and nauty kept bz_first only under raw["low_weight"], named the requested sampler, and counted the
    # certified classes in tripled Hamming weight ({"16": 100}) where Desauto counts Pauli weight ({"8": 100}).
    code = corpus("qgpu/n40_k8_d5")
    result = autkit.find_code_automorphisms((code["hx"], code["hz"]), kind="css", backend=backend, threads=2)
    raw = result["raw"]
    assert result["automorphisms"]["group_scope"] == "full-code-group"
    assert raw["low_weight_method"] == "bz"
    assert raw["bz_first"]["certified"] is True
    assert "css_bz_certificate" in raw
    if backend != "desauto":
        assert raw["low_weight"]["weight_count_metric"] == "block-support"
        assert raw["low_weight"]["weight_counts"] == {"8": 100}


def test_a_vector_dump_searches_the_whole_code(tmp_path: Path) -> None:
    # The default decomposition split the code and wrote no file, without a warning.
    three = np.kron(np.eye(3, dtype=np.int8), golay24())
    dump = tmp_path / "dump.txt"
    result = autkit.find_code_automorphisms(
        three, kind="classical", threads=2, engine_options={"dump_vectors_path": str(dump)}
    )
    assert dump.is_file() and dump.stat().st_size > 0
    assert any("direct sum of 3 components, searched together" in warning for warning in result["warnings"])


@pytest.mark.parametrize("backend", ["desauto", "traces", "nauty"])
def test_rigorous_sampler_bound_and_two_block_lift_read_the_same_on_every_backend(backend: str) -> None:
    code = np.asarray(repo_code("codetables_qecc/n15k0")["s"], dtype=np.int8)
    result = autkit.find_code_automorphisms(
        code,
        kind="qpcm",
        search_encoding="two_block",
        backend=backend,
        low_weight_method="stern",
        low_weight_params={
            "rigorousSampler": "ge",
            "rigorousSubset": 6,
            "p1": 2,
            "boundStop": True,
            "boundTarget": 0.01,
            "saturationTarget": 0.0,
        },
        max_exhaustive_rows=0,
        engine_options={"certify": False},
        threads=1,
        seed=1,
    )
    raw = result["raw"]
    assert result["status"] == "ok"
    assert result["automorphisms"]["order_int"] == 60
    assert raw["low_weight_stop_reason"] == "bound-target"
    assert raw["lw_internal_search_representation"] == "tripled-isometry"
    assert raw["sampler_bound"]["valid"] is True
    assert raw["sampler_bound"]["target_reached"] is True
    assert raw["sampler_bound"]["coordinates"] == 15
    assert raw["sampler_bound"]["tripled"] is True
