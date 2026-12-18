# Selected codetables benchmark inputs

Each dataset is a gzipped plain-text file of `codetables.de` matrices:

- [`gf2_clean.txt.gz`](./gf2_clean.txt.gz): 166 half-rate GF(2) generator
  matrices (`k` rows by `n` columns, no all-zero columns).
- [`qecc_k0.txt.gz`](./qecc_k0.txt.gz): 253 `[[n, 0]]` stabilizer codes for
  `3 <= n <= 255`, as `[X|Z]` matrices (`n` rows by `2n` columns); 59 are
  decomposable direct sums.

Each block starts with a `[[n,k,d]]` header line, followed by contiguous
`0`/`1` rows and a blank line. For interval entries on `codetables.de`, `d` is
the lower bound; [`manifest.tsv`](./manifest.tsv) preserves the original text
in `codetables_value`, along with `source_url` and `components` (number of
direct-sum components).

In `manifest.tsv`, `w1` and `u1` record the lightest weight found and the count
of distinct codewords at that weight (Pauli weight for QECC), taken from the
largest count reached across saturation runs. `u1_saturated` is `yes` when a
run reached `saturationTarget` and `no` when all runs hit their time cap (so
`u1` is a lower bound); empty cells mark codes without recorded runs.

Source tables:

- [GF(2) code table](https://codetables.de/BKLC/Tables_color.php?q=2&n0=1&n1=256&k0=1&k1=256)
- [QECC table](https://codetables.de/QECC/Tables_color.php?q=4&n0=1&n1=256&k0=0&k1=256)
