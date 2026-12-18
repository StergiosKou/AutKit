# Fold-gate benchmark reference generators

One JSON file per code, plus `levels.csv` summarizing orders, scopes, and group
structures. Regenerate with:

```sh
python -m benchmarking.bench_fold_gates --reference-dir benchmarking/reference/gates
```

Files contain no timings or host metadata. `benchmarking/tests/test_fold_gates.py`
compares selected outputs byte for byte. The two affine-permutation files store
matrices as zlib streams whose raw bytes can vary across zlib builds; compare
those after calling `benchmarking.bench_fold_gates.unpack_matrix`.

| Key | Content |
| --- | --- |
| `code`, `source`, `kind`, `n`, `k` | Code identifier, check source, and `find_code_automorphisms` kind |
| `stabilizer_rowspace_sha256` | AutKit fingerprint of the stabilizer rowspace |
| `stabilizers_sha256` | SHA-256 of the packed `[X\|Z]` stabilizer rows |
| `logical_basis` | `lx` and `lz` (`k` logical X and Z `[X\|Z]` rows) used by all logical matrices |
| `levels` | Physical and logical orders for levels (a), (b), (c), and fold gates and logical order for (d) |
| `scopes` | `certified` or `uncertified` per level |
| `generators` | Generators for `a`, `b`, `c`, plus the `fold` gates added in (d) |

## Generators

Each generator has `id`, `physical`, and `logical`.

- **`automorphism`**: applies `pauli_correction`, then `single_qubit_cliffords[q]`
  on each qubit `q` (operator-product order, so `HS` applies `S` first), then
  the permutation sending qubit `qubit_permutation[i]` to qubit `i`.
- **`fold`**: applies `pauli_correction`, then the fold layer of the involution
  `qubit_permutation`. `frames` assigns `z`, `x`, `y`, or `-` (no gate) per
  qubit: a fixed point with a letter applies the square root of that Pauli (`S`,
  `sqrt(X)`, `sqrt(Y)`), and a two-cycle `(a, b)` applies the controlled gate
  matching the two frames (`CZ` for `z`/`z`). `plane` names the frame rule.
- **`logical`**: signed logical action of the physical circuit. Row `i` of
  `symplectic` is the `[X|Z]` image of logical basis Pauli `i` (`X` then `Z`),
  and character `i` of `signs` is `1` for a negative sign (with `Y = iXZ`).
  `type` is `identity`, `cx`, `phase-z`, `phase-x`, `hadamard`, or `mixed`.

Matrices use either `{"shape", "encoding": "hex-rows", "rows"}` (lowest bit is
the last column) or `{"shape", "encoding": "zlib-base64", "data"}`
(MSB-first packed bits). `benchmarking.bench_fold_gates.unpack_matrix` reads both.

## Scopes and checks

`certified` means an AutKit certificate proves the whole group of that level
(or, for level (d), the logical group is all of `Sp(2k, 2)`). `uncertified`
means the generators are verified and the order is exact for the subgroup they
generate. Level (d) searches fold layers of involutions from level (c).

The benchmark rebuilds every generator as a Stim circuit, checks that each
stabilizer maps to a `+1` product of stabilizers, and recomputes `symplectic`
and `signs` independently of AutKit's tableau code. For `a`, `c`, and `fold`,
it checks agreement with the exported circuit and logical action; for `b`, it
checks `symplectic` against `find_logical_group`.
