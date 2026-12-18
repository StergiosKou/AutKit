"""Shared low-weight search options for the CLI."""

from __future__ import annotations

import argparse

from .._choices import LOW_WEIGHT_METHOD_CHOICES, LW_SEARCH_REPRESENTATION_CHOICES
from .json import json_object_type

_LOW_WEIGHT_PARAMS = json_object_type("--low-weight-params")


def add_low_weight_arguments(parser: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """Add the low-weight search options to `parser` and return their group."""
    group = parser.add_argument_group("low-weight codewords (left unset: engine defaults)")
    group.add_argument(
        "--low-weight-method",
        default=None,
        choices=(*LOW_WEIGHT_METHOD_CHOICES, "none"),
        help="codeword generator; 'none' uses only the supplied or defining rows",
    )
    group.add_argument(
        "--low-weight-representation",
        default=None,
        choices=LW_SEARCH_REPRESENTATION_CHOICES,
        help="quantum Desauto search representation",
    )
    group.add_argument(
        "--trials",
        type=int,
        default=None,
        help="evaluation budget (default: run until saturation or cutoff)",
    )
    group.add_argument("--max-vectors", type=int, default=None, help="cap on retained rows; 0 disables the cap")
    group.add_argument("--stab-trials", type=int, default=None, help="evaluations per stability batch")
    group.add_argument(
        "--stab-target",
        type=int,
        default=None,
        help="stop once the retained classes are unchanged for this many batches (e.g. 100); 0 disables",
    )
    group.add_argument(
        "--max-exhaustive-rows", type=int, default=None, help="largest rank eligible for exact enumeration"
    )
    group.add_argument(
        "--low-weight-timeout-sec",
        type=float,
        default=None,
        help=(
            "search cutoff in seconds (default: half of --timeout-sec, or none when unset); "
            "0 uses up to half of the remaining call deadline"
        ),
    )
    group.add_argument("--low-weight-class-count", type=int, default=None, help="retained classes; 0 = rank frontier")
    group.add_argument(
        "--low-weight-params",
        type=_LOW_WEIGHT_PARAMS,
        default=None,
        help=(
            'parameters of the selected method as a JSON object, e.g. \'{"geUpdate": "cc1"}\' (random-ge) '
            'or \'{"p1": 1, "p2": 1, "window": 12}\' (stern)'
        ),
    )
    return group
