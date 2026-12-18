"""JSON-object command-line values shared by the CLIs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any


def json_object_type(flag: str) -> Callable[[str], dict[str, Any]]:
    """Return an argparse `type=` that parses a JSON-object value for `flag`."""

    def parse(text: str) -> dict[str, Any]:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(f"{flag} must be a JSON object: {exc}") from exc
        if not isinstance(parsed, dict):
            raise argparse.ArgumentTypeError(f"{flag} must be a JSON object")
        return dict(parsed)

    return parse
