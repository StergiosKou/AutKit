# Native code

`cli/` holds executable entry points; `bindings/` exposes native engines to
Python via nanobind; `core/` holds the shared C++17 algorithms; `tests/` holds
standalone C++ test harnesses.

| Folder under `core/` | Responsibility |
| --- | --- |
| `low_weight/` | GE, Stern, BZ, and weight-count searches, retention, CC walk, worker pool |
| `desauto/` | Leon Desauto integration and automorphism requests |
| `graph/` | Graph construction and nauty/Traces integration |
| `logical/` | Packed tableaux, resource bounds, constructive Schreier–Sims, batch queries |
| `css_logical/` | Modular CSS gate and commutator calculations |
| `algebra/` | Packed GF(2) arithmetic, RREF, matrix multiplication, permutation groups |
| `algebra/simd/` | Scalar, NEON, AVX2, and AVX-512 kernels with runtime dispatch |
| `io/` | Validated matrix input, arguments, JSON, and text helpers |
| `parallel/` | Exception-safe indexed OpenMP work |

Local includes are relative and each header includes its own dependencies. See
[core/low_weight/README.md](core/low_weight/README.md) and
[core/algebra/simd/README.md](core/algebra/simd/README.md).
`low_weight/random_ge_low_weight.inc.hpp` is a private implementation fragment
included once by `desauto/automorphisms.cpp`.

## Building and testing

- `make` (or `make PYTHON=/path/to/python`): builds staged nauty/Traces (under
  `third_party/local/`; extracted sources are deleted unless
  `NAUTY_KEEP_SOURCE=1`), C++ CLIs, nanobind extensions, and Leon's `desauto`.
- `make build`: rebuilds CLIs and extensions once nauty is staged.
- `PORTABLE=1` replaces host tuning with the portable baseline (`x86-64-v2` on
  x86-64); `OPENMP=0` builds without OpenMP.
- Run [tests](../../tests/README.md) for correctness and
  `python -m benchmarking.bench_simd` to measure packed SIMD kernels (see
  [benchmarking/README.md](../../benchmarking/README.md)).
