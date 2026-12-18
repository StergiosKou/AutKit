# Magma binary code-table orders

`magma_orders.json` and `magma_orders.csv` store distances, coordinate
automorphism orders, and Magma CPU times for 3,605 `BKLC(GF(2), n, k)` codes
(`1 <= n <= 83` with `0 <= k <= n`, plus `n = 84` with `0 <= k <= 40`), computed
with `AutomorphismGroup(BKLC(GF(2), n, k))`. Five entries in `1 <= n <= 83`
without Magma results are omitted: `n47k41`, `n48k42`, `n81k74`, `n82k75`, and
`n83k76`.

Local matrices live in `codes/codetables_gf2/codetables_gf2.npz`.
`bench_classical_codetables` compares entries with matching tabulated distances:
certified orders must equal the reference, and uncertified orders must divide it.

Compare orders for correctness; CPU times reflect the Magma run only. Run:

```sh
python -m benchmarking.bench_classical_codetables --max-n 0
```
