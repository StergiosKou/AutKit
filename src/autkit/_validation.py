"""Shared exact-integer and positive-float argument validators."""

from __future__ import annotations

import math
import operator
from typing import Any, cast

import numpy as np


def exact_int(
    value: object,
    *,
    type_message: str,
    bool_message: str | None = None,
) -> int:
    """Return `value` as a Python `int`, rejecting booleans and non-integers."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(bool_message if bool_message is not None else type_message)
    try:
        out = operator.index(cast(Any, value))
    except TypeError as exc:
        raise TypeError(type_message) from exc
    return int(out)


def bounded_int(value: object, name: str, low: int, high: int) -> int:
    """Return `value` as an `int` in `[low, high]`, rejecting booleans."""
    out = (
        value
        if type(value) is int
        else exact_int(
            value,
            type_message=f"{name} must be an integer",
            bool_message=f"{name} must be an integer, not a boolean",
        )
    )
    if not low <= out <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return out


def nonnegative_int(value: object, name: str, *, exact_wording: bool = False) -> int:
    """Return `value` as a non-negative `int`, rejecting booleans."""
    qualifier = "an exact " if exact_wording else "a "
    out = exact_int(value, type_message=f"{name} must be {qualifier}non-negative integer")
    if out < 0:
        raise ValueError(f"{name} must be non-negative")
    return out


def positive_int(value: object, name: str, *, exact_wording: bool = False) -> int:
    """Return `value` as a positive `int`, rejecting booleans."""
    qualifier = "an exact " if exact_wording else "a "
    out = exact_int(value, type_message=f"{name} must be {qualifier}positive integer")
    if out <= 0:
        raise ValueError(f"{name} must be positive")
    return out


def positive_finite_float(value: object, name: str = "seconds") -> float:
    """Return `value` as a finite positive `float`, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite positive number")
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return out
