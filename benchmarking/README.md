# Benchmarks

Measurement drivers for AutKit. Run each one from the repository root as
`python -m benchmarking.<name>`; its `--help` describes the options, the checks
that fail a run and the output fields.

```sh
pip install -e '.[bench]'
python -m benchmarking           # list the drivers
python -m benchmarking quick     # smoke pass through five drivers on one thread, under a minute
```

When the checkout's extensions are built in place, the drivers import AutKit
from this checkout's `src/`.

## Drivers

| Command | Measures |
| --- | --- |
| `python -m benchmarking.bench_backends --code hamming_7_4 --threads 1` | Desauto, Traces and dense nauty on the code panel, for each row feed, with orders checked against reference orders |
| `python -m benchmarking.bench_low_weight --code hamming_7_4 --seeds 1 --timeout-sec 0.2` | Time for random-GE and Stern, with and without CC1, to recover the two lightest codeword classes |
| `python -m benchmarking.bench_gates --code steane_7_1_3 --threads 1` | Gate, logical-group and embedded-code searches; `--membership` and `--clifford-k` add membership queries and Clifford controls |
| `python -m benchmarking.bench_membership --repeats 1` | Clifford membership batches without a code |
| `python -m benchmarking.bench_simd --widths 1,8 --iterations 1000 --repeats 1` | Packed GF(2) kernels on each SIMD backend (needs a C++ compiler) |
| `python -m benchmarking.bench_classical_codetables --max-n 8` | Classical code-table group orders against Magma's |
| `python -m benchmarking.bench_quantum_codetables --max-n 5 --verify` | Quantum code-table group orders against Magma's; `--logical` adds logical gates |
| `python -m benchmarking.bench_bivariate_bicycle --code n72_k12 --repeats 1` | Exact backends with and without decomposition, and search feeds, on bivariate bicycle codes |
| `python -m benchmarking.bench_affine_permutation --code n1104_k556 --repeats 1` | Exact backends on the check rows of affine-permutation codes |
| `python -m benchmarking.bench_affine_permutation_gates --code n1104_k556` | Automorphism and fold gates of affine-permutation codes, and the group they generate |
| `python -m benchmarking.bench_css_family --family qgpu --code n24_k8_d3` | Check rows, random-GE and Stern on Traces for Tanner, lifted-product and QGPU codes |
| `python -m benchmarking.bench_fold_gates --code css_4_2_2` | Four levels of transversal-type gates per code, each generator rebuilt and checked with Stim |
| `python -m benchmarking.bench_surface_detectors --distance 3` | Detector recovery from the raw syndromes of a rotated surface-code memory (needs Stim) |
| `python -m benchmarking.run_saturation --dataset gf2_clean --codes n24k12 --seconds 60 --output benchmarking/runs/sat` | Time to saturate the lightest codeword class of the selected code-table codes |
| `python -m benchmarking.summarize_saturation benchmarking/runs/sat` | Per-code table of a `run_saturation` directory |

`bench_backends`, `bench_low_weight` and `bench_gates` select codes from the
panel in `_common.PANEL` by name or `--tier`, or whole corpus families with
`--family`. The family drivers take case names from `codes/<family>/`, and the
code-table drivers take keys such as `n7k4`.

## Outputs

Each `bench_*` driver writes `results.json` (host, settings and rows),
`results.csv` and `summary.md` to `--out-dir`, by default
`benchmarking/runs/<name>_<timestamp>/`, which git ignores. `run_saturation`
writes one JSON file per job to `--output` and skips finished jobs when rerun.
A driver exits with status 1 when one of its checks fails.

Tracked inputs live under `reference/`: the Magma group orders the code-table
drivers compare with (`magma_codetables/`, `magma_codetables_gf2/`), the saved
fold-gate generators (`gates/`), and single-thread reference results
(`benchmarks/`). `datasets/` holds the code selection of `run_saturation`.

## Comparing timings

Compare times only between runs on the same host, build and thread count, one
benchmark at a time on an otherwise idle machine. Pass `--threads 1` where a
driver offers it: the code-table, low-weight and fold-gate drivers default to
one thread, the other drivers that take `--threads` to available CPUs
(`--threads 0`). Each `results.json` records the commit, whether the tree had
local changes, the CPU model, the core count and the load average; keep it with
any numbers you quote. The automorphism drivers make one untimed warm-up call
per option set on a small code before they time a call. Magma's reference times
are CPU times on Magma's own host, so compare group orders with them, not speed.

## Tests

```sh
python -m pytest -q -m "" benchmarking/tests tests/benchmarking
```
