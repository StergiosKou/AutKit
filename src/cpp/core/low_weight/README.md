# Low-weight native headers

GE and Stern share these headers in the `low_weight` namespace
(`codeword_store.hpp` uses `codeword_store`). Include only the headers needed;
each includes its own dependencies and there is no umbrella header.

| Header | Responsibility |
| --- | --- |
| `packed_matrix.hpp` | Checked packed slabs, bit/word operations, RREF, matrix I/O |
| `packed_weight.hpp` | Hamming/block-support metrics, capped counts, rank/frontier queries |
| `search_control.hpp` | Budget arithmetic, deadlines, stop reasons, stability, seed batching, progress |
| `cc_walk.hpp` | GE update mode enum, CC1 walk, `tb`-grouped column regroup |
| `row_store.hpp` | Collision-safe exact keys, row indexes, class-atomic retention, weight summaries |
| `search_timeline.hpp` | Opt-in incremental rank and bounded discovery/store traces (capped at 128 samples) |
| `threading.hpp` | Process thread limits and reusable worker pool |
| `codeword_store.hpp` | `.cw.npz` wire format |

## Boundary contracts

- Packed operations inherit the unaligned, tail-safe, and exact-alias rules from
  [core/algebra/simd/README.md](../algebra/simd/README.md).
- A capped popcount returns the partial sum at the first point it reaches or
  exceeds the cap; do not assume it equals the cap.
- Block-support retention and weight summaries require explicit column width and
  block count.
- Hashes select candidates only; full keys or words establish equality.
- `../parallel/for_each_index.hpp` captures and rethrows exceptions after OpenMP
  regions; `threading.hpp` joins asynchronous workers and rethrows worker
  exceptions before releasing local state.
