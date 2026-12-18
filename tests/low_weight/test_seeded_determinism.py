"""Seeded low-weight runs reproduce the full payload and emitted row stream."""

from __future__ import annotations

from pathlib import Path

import pytest
from _low_weight_invariant_fixtures import (
    SUPPORTED_CELLS,
    emitted_rows_sha256,
    fixture_for_representation,
    payload_digest_sha256,
    run_emission,
)

FIXTURE_NAMES = ("c422", "steane")


# The default budget is measured live on every call; hold it fixed.
pytestmark = pytest.mark.usefixtures("pinned_memory_budget")


def _case_id(case: tuple[str, str, str]) -> str:
    fixture, method, representation = case
    return f"{fixture}-{method}-{representation}"


BASE_CASES = tuple(
    (fixture, method, representation) for fixture in FIXTURE_NAMES for method, representation in sorted(SUPPORTED_CELLS)
)


@pytest.mark.parametrize(
    ("fixture", "method", "representation"),
    BASE_CASES,
    ids=map(_case_id, BASE_CASES),
)
def test_fixed_seed_reproduces_base_lane_emitted_rows(
    tmp_path: Path,
    fixture: str,
    method: str,
    representation: str,
) -> None:
    matrix = fixture_for_representation(fixture, representation)
    row_digests: list[str] = []
    payload_digests: list[str] = []
    for repeat in ("first", "second"):
        payload, rows, _stored = run_emission(
            matrix,
            method=method,
            representation=representation,
            output_dir=tmp_path / repeat,
            tag="emitted",
            seed=7,
            threads=1,
            max_exhaustive_rows=0,  # the seeded search runs, not the exact enumeration
        )
        assert rows.shape[0] > 0
        row_digests.append(emitted_rows_sha256(rows))
        payload_digests.append(payload_digest_sha256(payload))

    assert row_digests[0] == row_digests[1]
    assert payload_digests[0] == payload_digests[1]


@pytest.mark.parametrize("method", ["random-ge", "stern"])
@pytest.mark.parametrize("tb", [1, 2, 3])
@pytest.mark.parametrize("ge_update", ["uniform", "cc1"])
@pytest.mark.parametrize("threads", [1, 2])
def test_seeded_determinism_across_tb_updates_and_threads(method: str, tb: int, ge_update: str, threads: int) -> None:
    """Fixed-seed runs reproduce rows and payloads across tb in {1, 2, 3}, uniform/cc1, and threads in {1, 2}."""
    from _code_fixtures import _bb, _split_symp, _tripled

    import autkit

    hx, hz = _bb(4, 4)
    if tb == 1:
        matrix = hx
    elif tb == 2:
        matrix = _split_symp(hx, hz)
    else:
        matrix = _tripled(_split_symp(hx, hz))
    params: dict[str, object] = {"geUpdate": ge_update}

    def run_once(seed_val: int) -> tuple[str, str]:
        payload, rows = autkit.find_low_weight_codewords(
            matrix,
            low_weight_method=method,
            low_weight_params=dict(params),
            tb=tb,
            seed=seed_val,
            threads=threads,
            trials=32,
            completion_mode="off",
            max_exhaustive_rows=0,
            low_weight_timeout_sec=0.0,
            timeout_sec=None,
        )
        assert rows.shape[0] > 0
        return emitted_rows_sha256(rows), payload_digest_sha256(payload)

    first = run_once(11)
    second = run_once(11)
    assert first == second
    other_seed = run_once(19)
    assert other_seed != first
