"""Canonical QPCM constraint rows and permutation helpers."""

from __future__ import annotations

import numpy as np

from .._validation import positive_int as _positive_int
from ..automorphism.permutation_validation import block_projection, validate_image_permutation


def tripled_identity_rows(n: int) -> np.ndarray:
    """Return the `[I_n|I_n|I_n]` row-set for tripled QPCM constraints."""
    nn = _positive_int(n, "n")
    out = np.zeros((nn, 3 * nn), dtype=np.int8)
    idx = np.arange(nn, dtype=np.int64)
    out[idx, idx] = 1
    out[idx, nn + idx] = 1
    out[idx, 2 * nn + idx] = 1
    return out


def qubit_permutation_invariant_rows(n: int) -> np.ndarray:
    """Return a row set whose stabilizer is exactly `p ⊕ p ⊕ p`.

    For each qubit `i` the set contains the three nested supports
    `{X_i}`, `{X_i, Z_i}`, and `{X_i, Z_i, Y_i}`. Leon preserves the
    supplied rows setwise. Their
    distinct weights first fix the X coordinates, then the paired Z
    coordinates, and finally the paired Y coordinates.  Consequently every
    setwise coordinate stabilizer applies one common qubit permutation to all
    three QPCM blocks, and every such `p ⊕ p ⊕ p` stabilizes the set.
    """
    nn = _positive_int(n, "n")
    out = np.zeros((3 * nn, 3 * nn), dtype=np.int8)
    idx = np.arange(nn, dtype=np.int64)
    out[idx, idx] = 1
    out[nn + idx, idx] = 1
    out[nn + idx, nn + idx] = 1
    out[2 * nn + idx, idx] = 1
    out[2 * nn + idx, nn + idx] = 1
    out[2 * nn + idx, 2 * nn + idx] = 1
    return out


def coerce_permutation_rows(value: object, degree: int) -> np.ndarray:
    """Return validated zero-based permutation rows of the requested degree.

    Accepts a single 1D permutation or a 2D stack of permutation rows. An empty
    input yields a `(0, degree)` array. Every row must be a permutation of
    `range(degree)`; any other input raises `ValueError`.

    This raise-on-invalid contract is shared by the facade, Pauli-tableau,
    transversal-Clifford, and all-pairs producers.
    """
    degree = _positive_int(degree, "permutation degree")
    try:
        arr = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as ex:
        raise TypeError("permutation rows must form a rectangular integer array") from ex
    if arr.ndim == 1:
        if arr.size == 0:
            return np.zeros((0, degree), dtype=np.int64)
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or int(arr.shape[1]) != degree:
        raise ValueError(f"expected permutation rows of width {degree}, got {arr.shape}")
    if int(arr.shape[0]) == 0:
        return np.zeros((0, degree), dtype=np.int64)
    return np.vstack(
        [validate_image_permutation(row, degree, name=f"permutation row {index}") for index, row in enumerate(arr)]
    ).astype(np.int64, copy=False)


def _validate_and_project_qpcm_permutation(
    permutation: object,
    n_qubits: int | None = None,
    *,
    strict_zero_based: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate one tripled map once and return it with its qubit projection.

    Structural validation is owned by `validate_image_permutation`; this
    helper adds only the QPCM triple-preservation check and vectorized
    projection. The private strict mode additionally permits the unique empty
    degree-zero permutation used by internal code-isomorphism validation.
    """
    if strict_zero_based:
        if n_qubits is None:  # pragma: no cover - private caller contract
            raise ValueError("n_qubits is required for strict zero-based QPCM validation")
        nn = int(n_qubits)
        if nn < 0:  # pragma: no cover - private caller contract
            raise ValueError("n_qubits must be non-negative")
        row = validate_image_permutation(
            permutation,
            3 * nn,
            name="tripled-QPCM permutation",
        )
        if nn == 0:
            return row, np.zeros((0,), dtype=np.int64)
    else:
        try:
            raw = np.asarray(permutation, dtype=object)
        except (TypeError, ValueError) as ex:
            raise TypeError("permutation must be a one-dimensional integer sequence") from ex
        if raw.ndim != 1:
            raise ValueError(f"permutation must be one-dimensional, got shape {raw.shape}")
        if raw.size <= 0:
            raise ValueError("permutation must be non-empty")
        if n_qubits is None:
            if int(raw.size) % 3 != 0:
                raise ValueError("tripled-QPCM permutation length must be divisible by 3")
            nn = int(raw.size) // 3
        else:
            nn = _positive_int(n_qubits, "n_qubits")
            if int(raw.size) != 3 * nn:
                raise ValueError(f"expected permutation length {3 * nn}, got {int(raw.size)}")
        row = validate_image_permutation(raw, 3 * nn, name="tripled-QPCM permutation")

    qubits = block_projection(row, n=nn, tb=3)
    if qubits is None:
        raise ValueError("permutation does not preserve tripled-QPCM qubit triples")
    return row.astype(np.int64, copy=False), qubits


__all__ = [
    "coerce_permutation_rows",
    "qubit_permutation_invariant_rows",
    "tripled_identity_rows",
]
