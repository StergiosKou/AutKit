# Code corpus

Classical matrices, quantum stabilizer codes, and noisy Stim circuits used by
the examples, tests, and benchmarks. The corpus stays in the repository checkout
(it is not bundled into wheels or source distributions). Benchmark outputs are written under
`benchmarking/runs/`.

## Layout

```text
codes/<family>/meta.json        family provenance, licence, and per-case metadata
codes/<family>/<case>/<role>.<ext>
```

| Role | Contents |
| --- | --- |
| `h`, `g` | Classical parity-check and generator matrices |
| `hx`, `hz` | CSS X- and Z-check matrices |
| `lx`, `lz` | CSS logical X and Z bases (optional) |
| `s` | General stabilizer check matrix in `[X\|Z]` symplectic layout |
| `circuit` | Noisy Stim circuit (`.stim`) |
| `params` | Upstream compact construction parameters (`.txt`) |

Dense matrices use binary `uint8` NumPy arrays (`.npy`); sparse qLDPC families
(`bivariate_bicycle/`, `hyperbolic/`, `lifted_product/`, `tanner/`, and 11 of
the 13 `affine_permutation/` cases; `n1152_k580` and `n1440_k724` use `.npy`)
use Matrix Market (`.mtx`). The code-table
collections (`codetables/`, `codetables_gf2/`, `codetables_qecc/`) store
matrices in a single `.npz` archive keyed by `n{n}k{k}`.

Each case entry in `meta.json` records `kind` (`classical`, `css`, `qpcm`, or
`circuit`); code families record `n`, `k`, and distances (`d`, `dx`/`dz`,
`d_reported`), while `circuits/` records `qubits`, `rounds`, `noise`, and `p`. When
`aut_order` is recorded, `aut_order_scope="full"` marks a certified full group
or Magma reference; `"uncertified"` marks a verified subgroup order.

Pass a case path directly to AutKit functions (for example,
`autkit.find_code_automorphisms("codes/qgpu/n24_k8_d3")`) or to `load_code`.
Single-matrix functions pick `g`, then the kernel of `h`, then `s` (see
[code inputs](../docs/guide.md#code-inputs-and-kind)).

## Included families

| Directory | Cases | Kind | Description | License |
| --- | ---: | --- | --- | --- |
| `qgpu/` | 6 | css | Clustered-cyclic QGPU codes | MIT |
| `ditile/` | 20 | css | Directed-tile CSS codes | MIT |
| `eqr/` | 2 | classical | Extended Golay `[24,12,8]` and extended QR `[42,21,10]` | MIT |
| `affine_permutation/` | 13 | css | Kasai [affine-permutation (APM) codes](https://kasai.ict.eng.isct.ac.jp/en.html) (`1,104 <= n <= 9,216`) | Attribution; see [`NOTICE.md`](NOTICE.md) |
| `bivariate_bicycle/` | 20 | css | Bivariate bicycle qLDPC codes (`72 <= n <= 3,024`) | MIT; see [`NOTICE.md`](NOTICE.md) |
| `tanner/` | 21 | css | Quantum Tanner codes (`36 <= n <= 684`) | MIT; see [`NOTICE.md`](NOTICE.md) |
| `lifted_product/` | 19 | css | Quasi-cyclic lifted-product CSS codes (`34 <= n <= 3,230`) | MIT; see [`NOTICE.md`](NOTICE.md) |
| `hyperbolic/` | 46 | css | Hyperbolic colour and surface codes from `{3,8}` regular-graph complexes | MIT; see [`NOTICE.md`](NOTICE.md) |
| `codetables/` | 1,276 | qpcm | Small stabilizer codes from `codetables.de` | MIT |
| `codetables_gf2/` | 2,079 | classical | Binary linear codes from `codetables.de` (125-code `sample`, `aliases`) | MIT; see [`NOTICE.md`](NOTICE.md) |
| `codetables_qecc/` | 1,962 | qpcm | Stabilizer codes from `codetables.de` in `[X\|Z]` form (121-code `sample`, `aliases`) | MIT; see [`NOTICE.md`](NOTICE.md) |
| `circuits/` | 37 | circuit | Noisy surface-, colour-, and bivariate-bicycle-code Stim circuits | MIT; see [`NOTICE.md`](NOTICE.md) |
