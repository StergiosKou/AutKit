"""Transformed low-weight rows return to original coordinates before use."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _low_weight_invariant_fixtures import (
    LC_FIXTURES,
    row_set,
    rows_are_in_original_rowspace,
    run_emission,
)

from autkit.automorphism import native_stage
from autkit.automorphism.search_policy import SearchPolicy, search_policy


@pytest.mark.parametrize("representation", ["symplectic", "lc-css-split"])
def test_nonidentity_axis_rows_are_restored_before_store_dump_and_exact_feed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    representation: str,
) -> None:
    matrix = LC_FIXTURES["c422"]
    reference_payload, reference_rows, _ = run_emission(
        matrix,
        method="stern",
        representation="tripled",
        output_dir=tmp_path,
        tag=f"{representation}-reference",
    )
    assert reference_payload["completion_exact"] is True

    exact_feed_rows: list[np.ndarray] = []

    def capture_exact_feed(_plan, invariants):
        exact_feed_rows.append(np.asarray(invariants.rows, dtype=np.int8).copy())
        return {
            "status": "ok",
            "backend": "desauto",
            "exact_backend": True,
            "order": "1",
            "generators": [],
            "generator_count": 0,
        }

    monkeypatch.setattr(native_stage, "_run_native_stage", capture_exact_feed)
    # One exact feed: the orbit closure, whose group search would also reach the patched stage, is off.
    with search_policy(SearchPolicy(orbit_closure=False)):
        payload, dumped_rows, stored_rows = run_emission(
            matrix,
            method="stern",
            representation=representation,
            output_dir=tmp_path,
            tag=representation,
            backend="desauto",
            save_store=True,
            max_exhaustive_rows=0,  # search: a code this small is otherwise enumerated, not searched
        )

    assert len(exact_feed_rows) == 1
    assert stored_rows is not None
    expected = row_set(reference_rows)
    assert row_set(dumped_rows) == expected
    assert row_set(stored_rows) == expected
    assert row_set(exact_feed_rows[0]) == expected
    assert rows_are_in_original_rowspace(matrix, dumped_rows)
    assert rows_are_in_original_rowspace(matrix, stored_rows)
    assert rows_are_in_original_rowspace(matrix, exact_feed_rows[0])

    if representation == "symplectic":
        axis_maps = str(payload["lw_axis_canonicalization"])
    else:
        disclosure = payload["lc_css_split"]
        assert disclosure["rows_inverse_mapped_to_original_frame"] is True
        axis_maps = str(disclosure["axis_maps"])
    assert any(map_id != "0" for map_id in axis_maps)
