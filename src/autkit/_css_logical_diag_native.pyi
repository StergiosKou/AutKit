"""Typed surface for the optional native CSS-logical diagonal-gate extension.

`autkit.quantum.css_logical` calls it, validating the inputs first and running
the helper subprocess when this extension is unavailable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

_MatrixLike = npt.NDArray[Any]

def run_diag(
    lz: _MatrixLike,
    lx: _MatrixLike,
    N: int,
    emit_phase_vectors: bool = ...,
    profile: bool = ...,
    action_storage: str = ...,
    threads: int = ...,
) -> dict[str, Any]:
    """Run the native diagonal-gate helper and return its JSON payload.

    Args:
        lz: Integer Z-component matrix, consumed modulo `N`. Passed without
            conversion, so it must already be `int64` and C-contiguous.
        lx: Binary X-logical matrix with the same column count as `lz`, with
            strict 0/1 values and passed without conversion.
        N: The phase modulus, the power of two `2**level`.
        emit_phase_vectors: Include the intermediate `phase_vectors` matrix in the payload.
            Default `True`; `False` yields a smaller result.
        profile: Add native timing fields (`orbit_sec`, `phase_sec`, `cp_sec`,
            `total_sec`, `omp_threads`). Default `False`.
        action_storage: Logical-action storage: `"auto"` (default) chooses by size,
            `"dense"` materializes the logical orbit, and `"compact"` forces
            the exact parity-phase quotient.
        threads: OpenMP threads for this run; `0` (default) keeps the runtime default.

    Returns:
        `status`, `backend_impl`, `binding_transport`, the resolved
        modulus `n` and its `level`, the logical-action representation
        metadata, `v_list`, `cp_vectors`, `orbit_count`, and the
        optional `phase_vectors` and timing fields.
    """
    ...

def _parity_terms(
    z: _MatrixLike,
    lx: _MatrixLike,
    modulus: int,
) -> tuple[npt.NDArray[np.int64], bytes, npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Combine diagonal rows into exact parity terms on their logical supports.

    Args:
        z: `int64` C-contiguous rows of physical phase coefficients, read
            modulo `modulus`.
        lx: `int8` C-contiguous 0/1 X-logical matrix with the width of `z`.
        modulus: The phase modulus, a power of two in `[1, 2**62]`.

    Returns:
        `(support_offsets, support_text, row_offsets, term_group,
        term_coefficient)`. The distinct nonempty column supports are ordered
        by weight, then by their ascending qubit lists; support `g` is the
        ASCII text `[q0,q1,...]` at
        `support_text[support_offsets[g]:support_offsets[g + 1]]`. Row `r`
        has the nonzero terms `row_offsets[r]:row_offsets[r + 1]`, each a
        support index and a coefficient in `[1, modulus)`.
    """
    ...
