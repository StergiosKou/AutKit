"""Small type-preserving helpers for decoded internal payloads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast


def object_mapping(value: object) -> Mapping[str, object]:
    """Return a decoded mapping unchanged, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def int_or_none(value: object) -> int | None:
    """Convert a decoded value to int; return None for invalid types or values."""
    try:
        return int(cast(Any, value))
    except (TypeError, ValueError):
        return None
