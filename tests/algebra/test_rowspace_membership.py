"""Every public low-weight lane emits rows from the original rowspace."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import _assert_rows_reduce_to_zero, _bb, _split_symp, _tripled
from _low_weight_invariant_fixtures import (
    PUBLIC_METHODS,
    REPRESENTATIONS,
    fixture_for_representation,
    row_set,
    run_emission,
)

ALL_CELLS = [(method, representation) for method in PUBLIC_METHODS for representation in REPRESENTATIONS]


@pytest.mark.parametrize(("method", "representation"), ALL_CELLS)
def test_public_lane_rows_belong_to_original_rowspace(
    tmp_path: Path,
    method: str,
    representation: str,
) -> None:
    matrix = fixture_for_representation("c422", representation)
    tag = f"{method}-{representation}"
    payload, dumped, stored = run_emission(
        matrix,
        method=method,
        representation=representation,
        output_dir=tmp_path,
        tag=tag,
        save_store=True,
    )

    assert stored is not None
    assert row_set(dumped) == row_set(stored)
    _assert_rows_reduce_to_zero(matrix, dumped)
    _assert_rows_reduce_to_zero(matrix, stored)
    if representation in {"css-split", "lc-css-split"}:
        qubits = matrix.shape[1] // 3
        assert any(np.any(row[:qubits]) and np.any(row[qubits : 2 * qubits]) for row in dumped)
        assert int(payload["css_split"]["pair_completion"]["survivors"]) > 0
    if representation == "lc-css-split":
        disclosure = payload["lc_css_split"]
        assert disclosure["rows_inverse_mapped_to_original_frame"] is True
        assert any(char != "0" for char in str(disclosure["axis_maps"]))


@pytest.mark.parametrize("method", PUBLIC_METHODS)
@pytest.mark.parametrize("representation", ["tripled", "css-split"])
def test_threaded_multi_trial_rows_belong_to_original_rowspace(
    tmp_path: Path, method: str, representation: str
) -> None:
    """Kernel rows are not re-checked in production, so a threaded multi-trial run is checked here."""
    matrix = _tripled(_split_symp(*_bb(6, 6)))
    payload, dumped, stored = run_emission(
        matrix,
        method=method,
        representation=representation,
        output_dir=tmp_path,
        tag=f"{method}-{representation}",
        threads=4,
        trials=256,
        max_exhaustive_rows=0,
        save_store=True,
    )
    assert dumped.shape[0] > 0
    assert stored is not None and row_set(dumped) == row_set(stored)
    _assert_rows_reduce_to_zero(matrix, dumped)


@pytest.mark.parametrize("method", PUBLIC_METHODS)
@pytest.mark.parametrize("tb", [1, 2, 3])
@pytest.mark.parametrize("threads", [1, 4])
def test_rowspace_membership_across_all_block_layouts(method: str, tb: int, threads: int) -> None:
    """Every emitted row belongs to the original rowspace across tb in {1, 2, 3} and serial/threaded runs."""
    import autkit

    hx, hz = _bb(3, 3)
    if tb == 1:
        matrix = np.asarray(hx, dtype=np.int8)
    elif tb == 2:
        matrix = _split_symp(hx, hz)
    else:
        matrix = _tripled(_split_symp(hx, hz))
    _payload, rows = autkit.find_low_weight_codewords(
        matrix,
        low_weight_method=method,
        tb=tb,
        seed=7,
        threads=threads,
        trials=64,
        max_exhaustive_rows=0,
        timeout_sec=None,
        low_weight_timeout_sec=0.0,
    )
    assert rows.shape[0] > 0
    _assert_rows_reduce_to_zero(matrix, rows)
