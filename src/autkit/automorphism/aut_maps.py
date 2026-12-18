"""Column actions of code automorphisms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..matrix_io import _validated_dense_binary_view
from .permutation_validation import image_permutation_to_inverse_indices

if TYPE_CHECKING:
    from ..types import Permutation


def apply_automorphism(matrix: npt.ArrayLike, automorphism: Permutation) -> np.ndarray:
    """Permute matrix columns by a zero-based image permutation.

    Args:
        matrix: Two-dimensional binary array.
        automorphism: Image permutation where column `i` moves to `automorphism[i]`.

    Returns:
        Permuted copy satisfying `result[:, automorphism[i]] == matrix[:, i]`.

    Raises:
        ValueError: `matrix` is not 2-D binary or `automorphism` is not a valid bijection.
    """
    M = np.asarray(matrix)
    if M.ndim != 2:
        raise ValueError(f"matrix must be 2D, got shape {M.shape}")
    _validated_dense_binary_view(M, label="matrix")
    sigma_inv = image_permutation_to_inverse_indices(
        automorphism,
        degree=int(M.shape[1]),
        name="automorphism permutation",
    ).astype(np.intp, copy=False)
    # σ[i] = target position of original column i  ⇒  new_col_j = old_col_{σ⁻¹(j)}
    return M[:, sigma_inv]


__all__ = [
    "apply_automorphism",
]
