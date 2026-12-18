"""Check rows, random-GE and Stern on Traces for the Tanner, lifted-product or QGPU codes.

Each code runs find_code_automorphisms with kind="css", backend="traces" and
decompose=True four ways: the check rows (low_weight_method="none"), random-GE
and Stern with max_exhaustive_rows=0 (the sampler runs at every rank, without
enumeration or certification first), and the shipped default call. Both
searches use the default saturation stop, or with --stop stable
stab_target=100 and saturationTarget=0. Tanner and lifted-product codes use
search_encoding="two_block" ([X|Z]); QGPU codes use "qpcm" ([X|Z|X+Z]).

A row fails on an error, inconsistent repeats, no group from any lane, an
order that contradicts meta.json or a search order that is not a multiple of
the check-row order.

    python -m benchmarking.bench_css_family --family qgpu --code n24_k8_d3
    python -m benchmarking.bench_css_family --family tanner --max-n 300
"""

from __future__ import annotations

import argparse

from benchmarking._css_family import search_comparison_main

# Each family's search encoding.
FAMILIES = {"tanner": "two_block", "lifted_product": "two_block", "qgpu": "qpcm"}


def main(argv: list[str] | None = None) -> int:
    family_option = argparse.ArgumentParser(add_help=False)
    family_option.add_argument("--family", choices=sorted(FAMILIES))
    known, rest = family_option.parse_known_args(argv)
    if known.family is None:
        parser = argparse.ArgumentParser(
            description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="Run with --family NAME --help for the options of the comparison.",
        )
        parser.add_argument("--family", choices=sorted(FAMILIES), required=True, help="code family under codes/")
        parser.parse_args(argv)  # prints the help or the missing-family error and exits
    return search_comparison_main(known.family, encoding=FAMILIES[known.family], argv=rest)


if __name__ == "__main__":
    raise SystemExit(main())
