"""Validate zero-based image permutations before semantic code checks."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

_NUMPY_INTEGER_SCALAR_TYPES = frozenset(
    {
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intp,
        np.uintp,
        np.longlong,
        np.ulonglong,
    }
)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _immutable_int64(values: np.ndarray) -> np.ndarray:
    """Copy integer values behind an immutable bytes owner."""
    contiguous = np.ascontiguousarray(values, dtype=np.int64)
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=np.int64).reshape(contiguous.shape)


def _strict_degree(value: object | None, inferred: int) -> int:
    if value is None:
        return int(inferred)
    if type(value) is not int and type(value) not in _NUMPY_INTEGER_SCALAR_TYPES:
        raise TypeError("permutation degree must be a non-negative integer")
    degree = int(cast(int | np.integer[Any], value))
    if degree < 0:
        raise ValueError("permutation degree must be non-negative")
    return int(degree)


def _validation_context(degree: object | None, name: object) -> tuple[str, int | None]:
    """Validate shared scalar options without invoking producer callbacks."""
    if type(name) is not str:
        raise TypeError("permutation name must be an exact built-in str")
    label = name.strip() or "permutation"
    declared_degree = None if degree is None else _strict_degree(degree, 0)
    return label, declared_degree


def _builtin_image_permutation_tuple(
    value: object,
    declared_degree: int | None,
    *,
    label: str,
) -> tuple[int, ...] | None:
    """Validate an exact built-in transport row without NumPy round trips."""
    if type(value) is not list and type(value) is not tuple:
        return None
    items = list.copy(value) if type(value) is list else value
    expected_degree = len(items) if declared_degree is None else declared_degree
    if len(items) != expected_degree:
        raise ValueError(f"{label} length {len(items)} does not match permutation degree {expected_degree}")
    if {int}.issuperset(map(type, items)) and (
        not items or (min(items) >= 0 and max(items) < expected_degree and len(set(items)) == expected_degree)
    ):
        return tuple(items)  # a valid zero-based row of built-in ints
    images: list[int] = []
    for index, item in enumerate(items):
        if type(item) is bool or type(item) is np.bool_:
            raise TypeError(f"{label} image {index} is boolean, not an integer permutation image")
        if type(item) is not int and type(item) not in _NUMPY_INTEGER_SCALAR_TYPES:
            raise TypeError(f"{label} image {index} is not an exact built-in or NumPy integer")
        image = int(item)
        if image < _INT64_MIN or image > _INT64_MAX:
            raise ValueError(f"{label} image {index} is outside the supported integer range")
        images.append(image)

    zero_seen = bytearray(expected_degree)
    zero_based = True
    for image in images:
        if image < 0 or image >= expected_degree or zero_seen[image]:
            zero_based = False
            break
        zero_seen[image] = 1
    if zero_based:
        return tuple(images)
    raise ValueError(f"{label} must be a bijection of the zero-based image range for degree {expected_degree}")


def validate_image_permutation(
    value: object,
    degree: int | None = None,
    *,
    name: str = "permutation",
) -> np.ndarray:
    """Return one strict, zero-based image permutation as `int64`.

    `value` must be a one-dimensional sequence of exact integer objects.
    Booleans, floats (including integral-valued floats), strings, duplicate
    images, out-of-range images, and wrong lengths are rejected.

    The convention is image form: `result[i]` is the image of source index
    `i`. The returned contiguous array is backed by immutable bytes, so its
    write flag cannot be re-enabled after the trust boundary.
    """
    label, declared_degree = _validation_context(degree, name)

    # Native bindings and the Python graph pipeline return exact built-in
    # list rows. Validate that common transport without first constructing an
    # object array and then converting it back to a Python list. Every scalar
    # check remains exact and callback-free; ndarray inputs retain the
    # vectorized path below.
    builtin = _builtin_image_permutation_tuple(value, declared_degree, label=label)
    if builtin is not None:
        return _immutable_int64(np.asarray(builtin, dtype=np.int64))

    try:
        # Preserve Python scalar identity for ordinary sequences: NumPy would
        # otherwise coerce `[False, 1]` to an integer array before the
        # mandatory Boolean rejection can observe it. Native integer ndarrays
        # retain a vectorized fast path.
        raw = np.asarray(value) if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    except (TypeError, ValueError) as ex:
        raise TypeError(f"{label} must be a one-dimensional integer sequence") from ex
    if raw.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional, got shape {raw.shape}")
    expected_degree = int(raw.size) if declared_degree is None else declared_degree
    if int(raw.size) != expected_degree:
        raise ValueError(f"{label} length {int(raw.size)} does not match permutation degree {expected_degree}")

    if expected_degree == 0:
        images = np.empty(0, dtype=np.int64)
    elif raw.dtype.kind == "b":
        raise TypeError(f"{label} images are boolean, not integer permutation images")
    elif raw.dtype.kind == "i":
        images = raw.astype(np.int64, order="C", copy=True)
    elif raw.dtype.kind == "u":
        if bool(np.any(raw > np.iinfo(np.int64).max)):
            raise ValueError(f"{label} contains an image outside the supported integer range")
        images = raw.astype(np.int64, order="C", copy=True)
    elif raw.dtype.kind == "O":
        images = np.empty(expected_degree, dtype=np.int64)
        for index, item in enumerate(raw.tolist()):
            if type(item) is bool or type(item) is np.bool_:
                raise TypeError(f"{label} image {index} is boolean, not an integer permutation image")
            if type(item) is not int and type(item) not in _NUMPY_INTEGER_SCALAR_TYPES:
                raise TypeError(f"{label} image {index} is not an exact built-in or NumPy integer")
            image = int(item)
            try:
                images[index] = image
            except (OverflowError, ValueError) as ex:
                raise ValueError(f"{label} image {index} is outside the supported integer range") from ex
    else:
        raise TypeError(f"{label} images must be exact integers")

    zero_based = expected_degree == 0
    if not zero_based and int(np.min(images)) >= 0 and int(np.max(images)) < expected_degree:
        images_seen = np.zeros(expected_degree, dtype=bool)
        images_seen[images] = True
        zero_based = bool(np.all(images_seen))
    if zero_based:
        return _immutable_int64(images)
    raise ValueError(f"{label} must be a bijection of the zero-based image range for degree {expected_degree}")


def image_permutation_to_inverse_indices(
    value: object,
    degree: int | None = None,
    *,
    name: str = "permutation",
) -> np.ndarray:
    """Return immutable NumPy gather indices for an image permutation.

    If `p[i]` is the image of source index `i`, this returns `p_inv`
    such that `p_inv[p[i]] == i`. Thus `matrix[:, p_inv]` is the
    column arrangement obtained by moving each original column `i` to image
    position `p[i]`.
    """
    permutation = validate_image_permutation(value, degree, name=name)
    inverse = np.empty(int(permutation.size), dtype=np.int64)
    inverse[permutation] = np.arange(int(permutation.size), dtype=np.int64)
    return _immutable_int64(inverse)


def block_projection(permutation: np.ndarray, *, n: int, tb: int) -> np.ndarray | None:
    """Block images of a validated permutation of `tb * n` points, or `None`.

    Point `b * n + j` lies in block `j`. A bijection whose `tb` images of
    one block share one residue modulo `n` maps that block onto exactly one
    target block, so one vectorized residue comparison decides whether the
    blocks are preserved; the common residues are the block images.
    """
    if int(n) == 0:
        return np.zeros((0,), dtype=np.int64)
    targets = np.asarray(permutation, dtype=np.int64).reshape(int(tb), int(n)) % int(n)
    if not bool(np.all(targets == targets[0])):
        return None
    return targets[0, :].copy()


def oriented_block_projection(permutation: np.ndarray, *, n: int, tb: int) -> np.ndarray | None:
    """The point permutation `p` of a validated permutation of `tb * n` points that is `p` on every block, or `None`.

    Point `b * n + j` is position `b` of block `j`; the permutation must send it to `b * n + p[j]`, keeping every
    position in its own layer (on `[X|Z]` columns: no X/Z exchange).
    """
    if int(n) == 0:
        return np.zeros((0,), dtype=np.int64)
    images = np.asarray(permutation, dtype=np.int64).reshape(int(tb), int(n))
    layers = int(n) * np.arange(int(tb), dtype=np.int64)[:, None]
    if not bool(np.all(images - layers == images[0])):
        return None
    return images[0, :].copy()


__all__ = [
    "block_projection",
    "image_permutation_to_inverse_indices",
    "oriented_block_projection",
    "validate_image_permutation",
]
