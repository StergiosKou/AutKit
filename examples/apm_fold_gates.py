"""Fold-transversal gates of every Kasai affine-permutation (APM) code in codes/affine_permutation.

For each code: the check-row automorphism group (qubit permutations, with and without ZX dualities), the logical
action of that group, and the fold-transversal gates it yields. Codes whose group holds ZX dualities have fold gates;
the others have none. With --out, the physical and logical circuit of every gate is saved (QASM and text).

    python examples/apm_fold_gates.py                     # all 13 codes, under a minute
    python examples/apm_fold_gates.py --max-n 2400        # only the smaller codes
    python examples/apm_fold_gates.py --out apm_gates     # also save the circuits under apm_gates/<code>/gates/
"""

import argparse
from collections import Counter
from pathlib import Path

import autkit

ROOT = Path(__file__).resolve().parents[1]


def counts(ops: list) -> str:
    """A circuit as gate counts, e.g. "552 cz, 4 s"."""
    return ", ".join(f"{number} {name}" for name, number in Counter(op[0] for op in ops).most_common()) or "identity"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-n", type=int, default=None, help="skip codes with more qubits than this")
    parser.add_argument("--out", type=Path, default=None, help="save every gate's circuits under this directory")
    args = parser.parse_args()

    cases = sorted((ROOT / "codes/affine_permutation").glob("n*"), key=lambda p: int(p.name[1:].split("_")[0]))
    with_folds, without_folds = [], []
    for path in cases:
        n = int(path.name[1:].split("_")[0])
        if args.max_n is not None and n > args.max_n:
            continue
        code = autkit.load_code(path)  # read once, reused by every call below

        # The group preserving the check rows: qubit permutations alone, then with ZX dualities (H on every qubit).
        perm = autkit.find_code_automorphisms(
            code, kind="css", search_encoding="qubit_permutation", low_weight_method="none"
        )
        aut = autkit.find_code_automorphisms(code, kind="css", low_weight_method="none", seed=7)
        perm_order, aut_order = perm["automorphisms"]["order_int"], aut["automorphisms"]["order_int"]

        logical = autkit.find_logical_group(code, kind="css", automorphisms=aut, gates=None, seed=7)
        gates = autkit.find_code_gates(
            code,
            kind="css",
            families=("fold",),
            automorphisms=aut,
            family_orders=False,
            derive_involutions=True,
            seed=7,
            out_dir=None if args.out is None else args.out / path.name,
            export_formats=None if args.out is None else ("qasm", "txt"),
        )
        fold = gates["gates"]["fold"]
        assert gates["status"] == "ok" and fold["derived_search_complete"] is True

        print(
            f"{path.name:12} |Aut| = {aut_order:>3} ({perm_order} permutations, {aut_order - perm_order} ZX dualities)"
            f"  |L| = {logical['order']:>3}  fold gates: {fold['count']}"
        )
        for gate in fold["gates"]:
            print(
                f"    {gate['id']} ({gate['fold_plane'].upper()} plane): physical {counts(gate['physical_ops'])};"
                f" logical {counts(gate['logical_ops'])}"
            )
        (with_folds if fold["count"] else without_folds).append(path.name)
        # Fold gates come from ZX dualities: a code without them has none.
        assert fold["count"] == 0 or aut_order > perm_order

    print("\nwith fold gates:   ", ", ".join(with_folds) or "none")
    print("without fold gates:", ", ".join(without_folds) or "none")
    if args.out is not None:
        print(f"circuits saved under {args.out}/<code>/gates/fold/")


if __name__ == "__main__":
    main()
