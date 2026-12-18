# Benchmark data

Reference results of the benchmark drivers, one CSV per driver. Times are
wall-clock seconds on one thread; orders compare directly across machines.

## codetable_gates.csv

Automorphism groups and logical Clifford gates of 348 distinct stabilizer codes
from `codetables.de` (`n <= 28`: 298 with `1 <= k <= n - 2`, plus 50 with
`k = 0` or `k = n - 1`), and 25 aliases (codes whose matrix repeats another
label's, named in `alias_of`; 373 rows total). `--corpus gate-panel` checks the
298 distinct codes with `1 <= k <= n - 2`:

```sh
python -m benchmarking.bench_quantum_codetables --corpus gate-panel --max-n 28 --logical --no-decompose
```

`gates_found` lists individual gates; `gates_all` lists parallel targets. Above
six logical qubits, the benchmark tests structured pairings and two uniform CX
orientations rather than every subset.

## bivariate_bicycle.csv

Two-block SWAP+H automorphisms of 20 bivariate bicycle codes
(`72 <= n <= 3,024`, `bench_bivariate_bicycle --threads 1`): `components`,
`order`, `q_order`, `zx_dualities`, `default_group_scope`, and wall times
(`traces_sec`, `nauty_dense_sec`, `desauto_matrix_sec`, `desauto_code_sec`,
`default_sec`).

## affine_permutation.csv

Two-block SWAP+H automorphisms, fold gates and logical groups of 13
affine-permutation codes (`1,104 <= n <= 9,216`,
`bench_affine_permutation --threads 1 --logical` and
`bench_affine_permutation_gates`): `P` (`n / 12`), `structure`,
`zx_dualities`, `order`, `logical_order`, `fold_count`, `fold_gates`,
`fold_group_order`, `default_certified`, `default_group_scope`, and wall times
(`traces_sec`, `gates_sec`, `logical_sec`).

## qldpc_search.csv

Tanner-graph check-row automorphisms against low-weight codeword search
(`bench_css_family --family <qgpu|tanner> --threads 1`) on 7 QGPU and quantum Tanner codes whose code
automorphism group exceeds the defining-row group: `tanner_graph_order`,
`code_order`, `stern_order`, `default_group_scope`, and wall times
(`tanner_graph_sec`, `heuristic_ge_sec`, `heuristic_stern_sec`).
