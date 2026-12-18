#!/usr/bin/env python3
"""Run an automorphism search and print its JSON result.

--out-json also saves the result. A timeout exits with code 124.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser for one-code automorphism searches."""
    from .._choices import AUTOMORPHISM_KINDS, LOW_WEIGHT_COMPLETION_MODES
    from .._cli.code_options import add_code_arguments, add_row_source_arguments, add_run_arguments
    from .._cli.low_weight import add_low_weight_arguments

    p = argparse.ArgumentParser(
        prog="autkit automorphisms",
        description="Find the automorphism group of one classical or quantum code",
    )
    add_code_arguments(
        p,
        code_help=(
            "a code case (codes/<family>/<case>), a binary matrix file (.npy, .mtx, .alist "
            "or text: one 0/1 row per line, optional '<rows> <cols>' first line) or matrix text"
        ),
        kinds=AUTOMORPHISM_KINDS,
        kind_help="code model; raw matrix files need an explicit kind",
    )

    search = p.add_argument_group("group search")
    search.add_argument(
        "--backend",
        default=None,
        choices=("desauto", "traces", "nauty"),
        help=(
            "exact group backend (default: desauto below 512 search columns / n < 256, "
            "traces on wider presentations and for --search-encoding qubit_permutation)"
        ),
    )
    search.add_argument(
        "--exact",
        action="store_true",
        help="return the group only when proved whole: a full-code-group certificate, or the complete two-block or "
        "qubit-permutation group of those encodings",
    )
    search.add_argument(
        "--search-encoding",
        default=None,
        choices=("qpcm", "two_block", "qubit_permutation"),
        help=(
            "css/qpcm layout: qpcm (default, local Cliffords), two_block (qubit permutations, X/Z exchanges) or "
            "qubit_permutation (qubit permutations only; traces and nauty)"
        ),
    )
    search.add_argument(
        "--decompose",
        action=argparse.BooleanOptionalAction,
        help="solve a direct sum one component at a time and assemble the group (default: on)",
    )
    # A default set here, not on the flag: Python before 3.13 appends "(default: True)" to the flag's help.
    p.set_defaults(decompose=True)
    search.add_argument(
        "--max-generators",
        type=int,
        default=None,
        help="cap on returned generators (classical backends; unset returns every generator)",
    )

    low = add_low_weight_arguments(p)
    low.add_argument(
        "--completion-mode",
        default=None,
        choices=LOW_WEIGHT_COMPLETION_MODES,
        help=(
            "classical Desauto class completion: auto-small (default) attempts enumeration up to "
            "--max-exhaustive-rows; off uses search rows; required needs exact class closure"
        ),
    )

    add_row_source_arguments(
        p,
        vectors_help=(
            "invariant rows (matrix file or text, as --code) that replace the search; implies --low-weight-method none"
        ),
        store_in_help=".cw.npz store whose rows replace the search",
        store_out_help=".cw.npz store to write the rows used",
    )
    run = add_run_arguments(p, engine_options_help="engine tuning keys as a JSON object")
    run.add_argument(
        "--diagnostics",
        default=None,
        choices=("minimal", "summary", "full"),
        help="classical Desauto low-weight payload detail (default: summary)",
    )
    run.add_argument(
        "--profile", action="store_true", default=None, help="add the engine profile block (peak RSS) to raw"
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    from .._cli.code_options import code_argument, set_options, write_out_json
    from ..api import find_code_automorphisms

    code = code_argument(args, parser)
    options: dict[str, Any] = {
        "kind": args.kind,
        "backend": args.backend,
        "exact": bool(args.exact),
        "decompose": bool(args.decompose),
        "seed": int(args.seed),
        "threads": int(args.threads),
    }
    options.update(
        set_options(
            args,
            (
                "timeout_sec",
                "max_generators",
                "profile",
                "low_weight_method",
                "low_weight_representation",
                "search_encoding",
                "trials",
                "max_vectors",
                "stab_trials",
                "stab_target",
                "max_exhaustive_rows",
                "completion_mode",
                "low_weight_timeout_sec",
                "low_weight_class_count",
                "low_weight_params",
                "store_in",
                "store_out",
                "tmp_dir",
                "diagnostics",
                "engine_options",
            ),
        )
    )
    if args.vectors:
        options["vectors"] = str(args.vectors)
    result = find_code_automorphisms(code, **options)
    write_out_json(result, args.out_json)
    print(json.dumps(result, default=str))
    # The gate command's status mapping: 0 for a result, 124 at the deadline, 1 for a failed search.
    status = result.get("status")
    return 0 if status == "ok" else 124 if status == "timeout" else 1


if __name__ == "__main__":
    raise SystemExit(main())
