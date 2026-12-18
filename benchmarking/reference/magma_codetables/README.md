# Magma quantum code-table orders

`magma_orders.json` and `magma_orders.csv` store automorphism orders and Magma
CPU times for 740 distinct stabilizer-code labels `n{n}k{k}` (`1 <= n <= 38`,
`0 <= k < n`). See [`codes/NOTICE.md`](../../../codes/NOTICE.md) for provenance.

The reference group is the phase-free local-Clifford automorphism group,
matching AutKit's default `kind="qpcm"` action. `fixture_identity.json` maps
all 740 labels (plus 25 alias labels) to `codes/codetables/` cases with each
`uint8` matrix's `matrix_sha256`.

Compare orders for correctness; CPU times reflect the Magma run only. Reproduce
the AutKit comparison with:

```sh
python -m benchmarking.bench_quantum_codetables --max-n 0
```
