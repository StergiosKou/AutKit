"""Shared code-input, supplied-row and run options for the public CLI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .._defaults import DEFAULT_SEED
from .json import json_object_type

# The CSS check and logical matrices one command line may name.
_CSS_FLAGS = ("hx", "hz", "lx", "lz")
_CSS_COMBINATIONS = ({"hx", "hz"}, {"hx", "hz", "lx", "lz"}, {"hx", "lx"}, {"hz", "lz"})


def add_code_arguments(
    parser: argparse.ArgumentParser, *, code_help: str, kinds: Sequence[str], kind_help: str
) -> argparse._ArgumentGroup:
    """Add `--code`, the CSS matrices `--hx/--hz/--lx/--lz` and `--kind`; return their group."""
    code = parser.add_argument_group("code input")
    code.add_argument("--code", default=None, help=code_help)
    code.add_argument("--hx", default=None, help="CSS X-check matrix file or text (with --hz or --lx)")
    code.add_argument("--hz", default=None, help="CSS Z-check matrix file or text (with --hx or --lz)")
    code.add_argument("--lx", default=None, help="CSS X-logical matrix file or text")
    code.add_argument("--lz", default=None, help="CSS Z-logical matrix file or text")
    code.add_argument("--kind", default="auto", choices=("auto", *kinds), help=kind_help)
    return code


def add_row_source_arguments(
    parser: argparse.ArgumentParser, *, vectors_help: str, store_in_help: str, store_out_help: str
) -> argparse._ArgumentGroup:
    """Add `--vectors`, `--store-in` and `--store-out`; return their group."""
    rows = parser.add_argument_group("supplied rows and codeword stores")
    rows.add_argument("--vectors", default=None, help=vectors_help)
    rows.add_argument("--store-in", default=None, help=store_in_help)
    rows.add_argument("--store-out", default=None, help=store_out_help)
    return rows


def add_run_arguments(parser: argparse.ArgumentParser, *, engine_options_help: str) -> argparse._ArgumentGroup:
    """Add the seed, threads, scratch, deadline, engine-options and `--out-json` controls; return their group."""
    run = parser.add_argument_group("run controls and output")
    run.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    run.add_argument("--threads", type=int, default=0, help="worker threads; 0 = available CPUs, -1 = all")
    run.add_argument("--tmp-dir", default=None, help="scratch root (default: system temp)")
    run.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="whole-call deadline in seconds (default: none); 0 disables",
    )
    run.add_argument(
        "--engine-options", type=json_object_type("--engine-options"), default=None, help=engine_options_help
    )
    run.add_argument("--out-json", default=None, help="also write the result JSON to this path")
    return run


def code_argument(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Any:
    """The facade code input of the parsed `--code` or CSS matrix flags."""
    css_paths = {key: str(getattr(args, key)) for key in _CSS_FLAGS if getattr(args, key)}
    if args.code and css_paths:
        parser.error("pass either --code or --hx/--hz[/--lx/--lz], not both")
    if css_paths:
        if set(css_paths) not in _CSS_COMBINATIONS:
            parser.error("CSS input takes --hx with --hz (optionally --lx and --lz), --hx with --lx, or --hz with --lz")
        return css_paths
    if not args.code:
        parser.error("--code or --hx/--hz is required")
    return str(args.code)


def set_options(args: argparse.Namespace, names: Iterable[str]) -> dict[str, Any]:
    """The named options the command line set, so unset ones keep the facade defaults."""
    return {name: getattr(args, name) for name in names if getattr(args, name) is not None}


def write_out_json(result: Mapping[str, Any], path: str | None) -> None:
    """Write `result` as indented JSON to `path` when one is given."""
    if path:
        out_path = Path(str(path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
