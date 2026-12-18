"""Exact-type checks for caller-supplied parameters and plain JSON conversion of results."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np


def _exact_bool(value: object, *, name: str) -> bool:
    """Require an exact built-in bool, so a truthy value is never coerced."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean (exact built-in bool required)")
    return value


def _exact_int(value: object, *, name: str, minimum: int, maximum: int | None = None) -> int:
    """Require an exact built-in int in `[minimum, maximum]`."""
    if type(value) is not int:
        raise ValueError(f"{name} must be a built-in int >= {minimum}")
    if value < minimum or (maximum is not None and value > maximum):
        suffix = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be >= {minimum}{suffix}")
    return value


def _exact_nonnegative_float(value: object, *, name: str) -> float:
    """Normalize one finite non-negative built-in int or float to float."""
    if type(value) is not int and type(value) is not float:
        raise ValueError(f"{name} must be a finite non-negative built-in int or float")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite non-negative built-in int or float") from exc
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be a finite non-negative built-in int or float")
    if type(value) is int and int(normalized) != value:
        raise ValueError(f"{name} cannot be represented exactly as a built-in float")
    return normalized


def normalize_json_value(value: object) -> object:
    """Return `value` as plain JSON data.

    Mappings become dicts with string keys, lists and tuples become lists,
    NumPy arrays and scalars become Python lists and scalars, and paths
    become strings.

    Raises:
        TypeError: A value has no JSON form (for example a set or an object array).
        ValueError: A float is not finite.
    """
    value_type = type(value)
    if value_type is str or value_type is int or value_type is bool or value is None:
        return value
    if value_type is list or value_type is tuple:
        # Strings and integers are their own JSON form: only other children recurse.
        return [
            child if type(child) is str or type(child) is int else normalize_json_value(child)
            for child in cast("list[object] | tuple[object, ...]", value)
        ]
    if value_type is dict:
        return {
            key if type(key) is str else str(key): (
                child if type(child) is str or type(child) is int else normalize_json_value(child)
            )
            for key, child in cast("dict[object, object]", value).items()
        }
    if value_type is float:
        if not math.isfinite(cast(float, value)):
            raise ValueError("result floats must be finite JSON numbers")
        return value
    if isinstance(value, np.ndarray):
        kind = value.dtype.kind
        if kind in "biuU":
            return value.tolist()
        if kind == "f":
            return normalize_json_value(value.tolist())
        raise TypeError(f"result arrays must have a JSON-compatible dtype, not {value.dtype}")
    if isinstance(value, Mapping):
        return {key if type(key) is str else str(key): normalize_json_value(child) for key, child in value.items()}
    if isinstance(value, np.generic):
        return normalize_json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"unsupported result value: {value_type.__name__}")


__all__ = ["normalize_json_value"]
