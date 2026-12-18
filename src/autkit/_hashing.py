"""SHA-256 helpers for arrays and packed bit matrices.

Bit matrices are hashed in one layout: entries in C order, packed
little-endian into bytes (bit `i` of byte `j` is entry `8 * j + i`).
"""

from __future__ import annotations

import hashlib

import numpy as np


def array_sha256(value: np.ndarray, *, with_dtype: bool = True, prefix: bytes = b"") -> str:
    """Hash `prefix`, then an array's shape, dtype (unless `with_dtype=False`), and contiguous bytes."""
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(prefix)
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if with_dtype:
        digest.update(str(array.dtype).encode("ascii"))
    if array.size:
        # Hash the contiguous buffer in place: `.tobytes()` would copy the whole array.
        digest.update(array.reshape(-1).data.cast("B"))
    return digest.hexdigest()


def packed_bits_sha256(bits: np.ndarray, *, prefix: bytes = b"") -> str:
    """Hash `prefix` followed by the 0/1 entries of `bits` packed little-endian."""
    packed = np.packbits(np.asarray(bits).reshape(-1), bitorder="little").tobytes()
    return hashlib.sha256(prefix + packed).hexdigest()
