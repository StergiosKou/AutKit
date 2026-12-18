"""Load external automorphism groups as tripled QPCM permutations.

Input dictionaries contain order and one-based cycles in auts.
Conversion relabels interleaved axes to AutKit's block layout.
A restricted unpickler admits the scalar reconstruction used by these files.
Consumers validate the converted generators against their code.
"""

from __future__ import annotations

import importlib
import os
import pickle
from collections.abc import Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

# Axis of each cycle-point residue (point - 1) % 3: Z, X and X+Z, as offsets of
# the axis blocks of autkit's [X | Z | X+Z] tripled columns.
_AXIS_BLOCK = (1, 0, 2)
# Limit the size of generator files before decoding.
_MAX_FILE_BYTES = 64 << 20
# The scalar reconstructor (`numpy._core` from NumPy 2, `numpy.core` before).
_SCALAR = importlib.import_module(
    "numpy._core.multiarray" if np.lib.NumpyVersion(np.__version__) >= "2.0.0" else "numpy.core.multiarray"
).scalar


def _numeric_dtype(*args: Any) -> np.dtype[Any]:
    """`numpy.dtype` for an integer or floating-point type only."""
    dtype: np.dtype[Any] = np.dtype(*args)
    if dtype.kind not in "iuf":
        raise pickle.UnpicklingError(f"an external automorphism file may not hold {dtype} values")
    return dtype


def _numeric_scalar(dtype: np.dtype[Any], *args: Any) -> Any:
    """A NumPy integer or floating-point scalar."""
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iuf":
        raise pickle.UnpicklingError("an external automorphism file may hold only integer and floating-point scalars")
    return _SCALAR(dtype, *args)


class _RestrictedUnpickler(pickle.Unpickler):
    """An unpickler that resolves only the NumPy integer and floating-point scalar reconstructors."""

    def find_class(self, module: str, name: str) -> Any:  # noqa: D102 - pickle.Unpickler hook
        allowed = {
            ("numpy.core.multiarray", "scalar"): _numeric_scalar,
            ("numpy._core.multiarray", "scalar"): _numeric_scalar,
            ("numpy", "dtype"): _numeric_dtype,
        }
        found = allowed.get((module, name))
        if found is None:
            raise pickle.UnpicklingError(f"an external automorphism file may not reference {module}.{name}")
        return found


def _integer(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (Integral, np.integer)):
        raise ValueError(f"{what} must be an integer, got {type(value).__name__}")
    return int(value)


def cycle_generators(data: Mapping[str, Any], n_qubits: int) -> tuple[np.ndarray, str]:
    """Tripled-QPCM permutations and the stated order of an external automorphism dictionary.

    Args:
        data: `{"order", "auts", ...}`: `auts` is a list of generators, each a
            list of cycles of 1-based points on `3 * n_qubits` points.
            Point p has qubit (p-1)//3 and axis (p-1)%3 in Z, X, X+Z order.
            Conversion puts X at q, Z at n+q and X+Z at 2n+q.
        n_qubits: The code length `n`.

    Returns:
        `(generators, order)`: a `[g, 3n]` `int64` array (row `i` maps column
        `j` to `generators[i, j]`) and the stated order as decimal text.

    Raises:
        ValueError: A malformed dictionary, a point outside `1..3n` or a point
            repeated within one generator.
    """
    if not isinstance(data, Mapping) or "auts" not in data or "order" not in data:
        raise ValueError("an external automorphism dictionary holds 'order' and 'auts'")
    n = int(n_qubits)
    degree = 3 * n
    order = _integer(data["order"], "order")
    if order < 1:
        raise ValueError("order must be positive")
    auts = data["auts"]
    if not isinstance(auts, Sequence) or isinstance(auts, (str, bytes)):
        raise ValueError("'auts' must be a list of generators")
    column = np.empty(degree + 1, dtype=np.int64)
    points = np.arange(1, degree + 1, dtype=np.int64)
    column[1:] = np.asarray(_AXIS_BLOCK, dtype=np.int64)[(points - 1) % 3] * n + (points - 1) // 3
    rows = np.tile(np.arange(degree, dtype=np.int64), (len(auts), 1))
    for index, generator in enumerate(auts):
        if not isinstance(generator, Sequence) or isinstance(generator, (str, bytes)):
            raise ValueError(f"generator {index} must be a list of cycles")
        moved: set[int] = set()
        for cycle in generator:
            if not isinstance(cycle, Sequence) or isinstance(cycle, (str, bytes)):
                raise ValueError(f"generator {index} has a cycle that is not a sequence of points")
            labels = [_integer(point, "a cycle point") for point in cycle]
            if any(point < 1 or point > degree for point in labels):
                raise ValueError(f"generator {index} has a point outside 1..{degree}")
            if moved.intersection(labels) or len(set(labels)) != len(labels):
                raise ValueError(f"generator {index} repeats a point")
            moved.update(labels)
            for position, point in enumerate(labels):
                rows[index, column[point]] = column[labels[(position + 1) % len(labels)]]
    return rows, str(order)


def load_cycle_automorphisms(path: str | os.PathLike[str], n_qubits: int) -> tuple[np.ndarray, str]:
    """Read an external automorphism `.pkl` file; see `cycle_generators`.

    Use trusted files only. The reader restricts global lookups to numeric
    NumPy scalar and dtype reconstruction.

    Raises:
        ValueError: A file that is too large, that references anything but the
            NumPy scalar reconstructors, or that does not hold an external
            dictionary.
    """
    file = Path(path)
    if file.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError(f"{file} exceeds the generator file size limit ({_MAX_FILE_BYTES} bytes)")
    try:
        with file.open("rb") as stream:
            data = _RestrictedUnpickler(stream).load()
    except Exception as exc:  # noqa: BLE001 - report decoding errors with their file name
        raise ValueError(f"{file} is not an external automorphism file: {exc}") from None
    if not isinstance(data, Mapping):
        raise ValueError(f"{file} does not hold an external automorphism dictionary")
    return cycle_generators(data, n_qubits)


__all__ = ["cycle_generators", "load_cycle_automorphisms"]
