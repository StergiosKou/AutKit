"""Integer arrays and binary support sets for modular and CP-operator algebra.

Adapted from codeDistancePYPI (https://github.com/m-webster/codeDistancePYPI,
MIT) and CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster.
"""

import numpy as np


def ZMat(A, n=None):
    """Return an integer array; use shape `(0, n)` for zero-width input when `n` is supplied."""
    if isinstance(A, (set, range)):
        A = list(A)
    if not isinstance(A, np.ndarray) or A.dtype != int:
        A = np.array(A, dtype=int)
    if n is not None:
        s = list(A.shape)
        if s[-1] == 0:
            A = np.empty((0, n), dtype=int)
    return A


def bin2Set(v):
    """Return the nonzero indices of flattened `v`."""
    v = np.ravel(v)
    return list(map(int, np.nonzero(v)[0]))
