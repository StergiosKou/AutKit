"""Every gate family of a CSS code: automorphisms, fold gates and diagonal gates up to the third level (T, CCZ).

The default code is the [[8,3,2]] cube code (qubits on the corners of a cube), whose level-3 diagonal gate is a logical
CCZ. Pass a code directory to run on your own code; --out saves each gate as a physical/logical circuit pair.

    python examples/all_gates.py
    python examples/all_gates.py --code codes/qgpu/n24_k8_d3
    python examples/all_gates.py --out cube_gates    # cube_gates/gates/<family>/gate_000_{physical,logical}.qasm ...
"""

import argparse
from collections import Counter
from pathlib import Path

import autkit


def circuit(ops: list, limit: int = 8) -> str:
    """Short circuits in full, longer ones as gate counts."""
    if not ops:
        return "identity"
    if len(ops) <= limit:
        return " ".join(f"{op[0]}({','.join(str(round(x, 3)) for x in op[1:])})" for op in ops)
    return ", ".join(f"{count} {name}" for name, count in Counter(op[0] for op in ops).most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code", type=Path, default=None, help="a CSS code directory (default: the [[8,3,2]] code)")
    parser.add_argument("--out", type=Path, default=None, help="save every gate's physical and logical circuits here")
    args = parser.parse_args()

    if args.code is None:
        corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        faces = [[int(corner[axis] == side) for corner in corners] for axis in range(3) for side in (0, 1)]
        code = {"hx": [[1] * 8], "hz": faces}
    else:
        code = autkit.load_code(args.code)

    # "all" runs every family; levels (1, 2, 3) are the default diagonal levels (Z, S/CZ, T/CCZ).
    result = autkit.find_code_gates(
        code, kind="css", families="all", levels=(1, 2, 3), out_dir=args.out, timeout_sec=600
    )
    aut = result["automorphisms"]
    print(f"[[n={result['code']['n']}, k={result['code']['k']}]]  status: {result['status']}")
    print(f"automorphism group: order {aut['order']}, {aut['generator_count']} generators,", end=" ")
    print(f"certified: {aut['certified']}")

    for family, block in result["gates"].items():
        print(f"\n{family}: {block['count']} gates ({block['outcome']})")
        for gate in block["gates"]:
            level = f" level {gate['level']}" if "level" in gate else ""
            print(f"  {gate['id']}{level}")
            if "qubit_permutation" in gate and "single_qubit_cliffords" in gate:
                moved = {q: p for q, p in enumerate(gate["qubit_permutation"]) if q != p}
                cliffords = "".join(gate["single_qubit_cliffords"])
                print(f"    qubits moved: {moved or 'none'}  single-qubit Cliffords: {cliffords}")
            print(f"    physical: {circuit(gate['physical_ops'])}")
            print(f"    logical:  {gate.get('logical_action') or circuit(gate['logical_ops'])}")

    diagonal_levels = Counter(gate["level"] for gate in result["gates"].get("diagonal", {}).get("gates", []))
    print("\ndiagonal gates by level:", dict(sorted(diagonal_levels.items())))
    if args.code is None:
        assert aut["certified"] and aut["order_int"] == 21504 and diagonal_levels[3] >= 1
    if args.out is not None:
        print(f"circuits saved under {args.out}/gates/ (json, txt, qasm, stim)")


if __name__ == "__main__":
    main()
