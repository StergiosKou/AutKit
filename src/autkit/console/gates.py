"""Find stabilizer-code gates and print a report or JSON.

--out-dir exports gates in the selected --formats.
A timeout exits 124. Other incomplete results exit 1.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser for one-code gate searches."""
    from .._choices import DEFAULT_EXPORT_FORMATS, EXPORT_FORMATS, GATE_FAMILIES
    from .._cli.code_options import add_code_arguments, add_row_source_arguments, add_run_arguments
    from .._cli.low_weight import add_low_weight_arguments

    p = argparse.ArgumentParser(prog="autkit gates", description="Find the logical gates of one stabilizer code")
    add_code_arguments(
        p,
        code_help=(
            "a code case (codes/<family>/<case>), or a stabilizer matrix file or text in [X|Z] form "
            "(with --kind qpcm; .npy, .mtx, .alist or one 0/1 row per line)"
        ),
        kinds=("css", "qpcm"),
        kind_help="code model: css, or qpcm for any stabilizer code; raw matrix files need an explicit kind",
    )

    gates = p.add_argument_group("gate families")
    gates.add_argument(
        "--families",
        default="auto",
        help=(
            f"comma-separated families: {', '.join(GATE_FAMILIES)}; "
            "auto (the default) is swap-transversal,fold,transversal-clifford and, on a CSS code, "
            "diagonal (--levels for higher hierarchy levels); all adds two-block-cx on a CSS code; "
            "depth-one runs only when named"
        ),
    )
    gates.add_argument(
        "--levels",
        default=None,
        help="comma-separated Clifford-hierarchy levels of the diagonal and depth-one families (default 1,2,3)",
    )
    gates.add_argument(
        "--no-derive-involutions",
        dest="derive_involutions",
        action="store_false",
        help="fold: check only involutive generator permutations",
    )
    gates.add_argument(
        "--automorphisms",
        default=None,
        help=(
            "reuse a result JSON for this code (action, fingerprint and digest checked), "
            "or validated generators from a .pkl file with order and auts"
        ),
    )
    gates.add_argument("--include-diagnostics", action="store_true", help="add the engine payload of every family")
    gates.add_argument("--strict", action="store_true", help="fail on the first family error")

    add_low_weight_arguments(p)
    add_row_source_arguments(
        p,
        vectors_help="rows that replace the shared search (matrix file or text)",
        store_in_help=".cw.npz store whose rows feed the shared search",
        store_out_help=".cw.npz store to write the shared search rows",
    )
    run = add_run_arguments(p, engine_options_help="engine keys of the shared automorphism stage as a JSON object")
    run.add_argument(
        "--decompose",
        action=argparse.BooleanOptionalAction,
        help="search a direct sum one component at a time (default: on)",
    )
    # A default set here, not on the flag: Python before 3.13 appends "(default: True)" to the flag's help.
    p.set_defaults(decompose=True)
    run.add_argument(
        "--out-dir",
        default=None,
        help="export gates under this directory's gates/ subdirectory",
    )
    run.add_argument(
        "--formats",
        default=None,
        help=(
            f"comma-separated export formats: {', '.join(EXPORT_FORMATS)} "
            f"(default {','.join(DEFAULT_EXPORT_FORMATS)}). "
            "JSON stores gate actions and circuits; txt draws circuits; qasm writes OpenQASM 2.0; "
            "stim writes physical Cliffords; pkl stores family data"
        ),
    )
    run.add_argument("--json", action="store_true", help="print the result as JSON")
    return p


def _automorphisms_argument(path: str | None) -> Any:
    """The `--automorphisms` value: a result JSON file read as a dict, or a `.pkl` path as given."""
    if not path:
        return None
    if path.lower().endswith(".pkl"):
        return path
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _int_list(text: str, flag: str, parser: argparse.ArgumentParser) -> list[int]:
    try:
        return [int(token) for token in text.split(",") if token.strip()]
    except ValueError:
        parser.error(f"{flag} takes comma-separated integers, got {text!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    from .._cli.code_options import code_argument, set_options, write_out_json
    from ..api import find_code_gates, format_search_report

    code = code_argument(args, parser)
    families = [token.strip() for token in str(args.families).split(",") if token.strip()]
    options: dict[str, Any] = {
        "kind": args.kind,
        "families": families[0] if families in (["auto"], ["all"]) else families,
        "levels": None if args.levels is None else _int_list(str(args.levels), "--levels", parser),
        "derive_involutions": bool(args.derive_involutions),
        "include_diagnostics": bool(args.include_diagnostics),
        "strict": bool(args.strict),
        "automorphisms": _automorphisms_argument(args.automorphisms),
        "export_formats": None
        if args.formats is None
        else [token.strip() for token in str(args.formats).split(",") if token.strip()],
        "decompose": bool(args.decompose),
        "seed": int(args.seed),
        "threads": int(args.threads),
    }
    options.update(
        set_options(
            args,
            (
                "timeout_sec",
                "low_weight_method",
                "low_weight_representation",
                "trials",
                "max_vectors",
                "stab_trials",
                "stab_target",
                "max_exhaustive_rows",
                "low_weight_timeout_sec",
                "low_weight_class_count",
                "low_weight_params",
                "store_in",
                "store_out",
                "tmp_dir",
                "out_dir",
                "engine_options",
            ),
        )
    )
    if args.vectors:
        options["vectors"] = str(args.vectors)
    result = find_code_gates(code, **options)
    write_out_json(result, args.out_json)
    print(json.dumps(result, default=str) if args.json else format_search_report(result))
    status = result.get("status")
    return 0 if status == "ok" else 124 if status == "timeout" else 1
