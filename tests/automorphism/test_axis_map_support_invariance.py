"""Local-axis maps preserve Pauli support and invert exactly."""

from __future__ import annotations

import numpy as np

from autkit.low_weight.finalization import _block_support_row_weights
from autkit.low_weight.symplectic_representation import (
    _AXIS_MAP_COEFFS,
    apply_axis_maps,
)


def test_axis_maps_are_all_of_gl22_and_roundtrip() -> None:
    symbols = {(1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
    seen = set()
    for map_id, (a, b, c, d) in enumerate(_AXIS_MAP_COEFFS):
        assert ((a & d) ^ (b & c)) & 1 == 1
        image = tuple(
            symbols[
                (
                    (a * x ^ b * z) & 1,
                    (c * x ^ d * z) & 1,
                )
            ]
            for (x, z) in symbols
        )
        assert sorted(image) == ["X", "Y", "Z"], (map_id, image)
        seen.add(image)
    assert len(seen) == 6

    rng = np.random.default_rng(11)
    used_map_ids: set[int] = set()
    for _ in range(50):
        qubits = int(rng.integers(1, 33))
        rows = rng.integers(
            0,
            2,
            size=(int(rng.integers(0, 9)), 2 * qubits),
            dtype=np.int8,
        )
        map_ids = rng.integers(0, 6, size=qubits, dtype=np.uint8)
        used_map_ids.update(int(map_id) for map_id in map_ids)

        transformed = apply_axis_maps(rows, map_ids)
        restored = apply_axis_maps(transformed, map_ids, inverse=True)

        support_before = (rows[:, :qubits] | rows[:, qubits:]) & 1
        support_after = (transformed[:, :qubits] | transformed[:, qubits:]) & 1
        assert np.array_equal(support_after, support_before)
        assert np.array_equal(
            _block_support_row_weights(transformed, 2),
            _block_support_row_weights(rows, 2),
        )
        assert np.array_equal(restored, rows & 1)
    assert used_map_ids == set(range(6))
