# Tests

Run from the repository root after `make` (or `pip install -e '.[dev]'`). Native
tests skip when their helper is missing or the architecture is unsupported. The
root `conftest.py` stops the run before the first test if a compiled binary does
not match the checkout's native sources (printing the `make` command to rebuild
it), and reports when native tests skipped because the extensions belong to a
different Python interpreter.

## Tiers

| Tier | Selection | Command |
| --- | --- | --- |
| fast | unmarked | `pytest` or `make test` |
| medium | `@pytest.mark.medium` (5 s or more) | `make test-medium` (`make test-ci` runs fast + medium) |
| slow | `@pytest.mark.slow` (30 s or more, or full native build) | `make test-slow` |
| all | all tiers plus `benchmarking/tests` | `make test-all` |

Run a single file with `pytest -q tests/low_weight/test_seeded_determinism.py`;
add `-m ""` to include `medium` or `slow` tests.

## Layout

| Directory | Covers |
| --- | --- |
| `algebra/` | GF(2) linear algebra, row sets, permutations, group intersection |
| `automorphism/` | Search lanes, graph backends, group orders, certificates, no-search feeds |
| `low_weight/` | GE/Stern/BZ/count search, completion, weight metrics, memory limits, transport parity |
| `quantum/` | Stabilizers, logical groups, membership, decomposition, embedded codes, gates, exports, StimFlow, DEM |
| `native/` | Compiled helpers: parser bounds, SIMD bit-exactness, worker exceptions |
| `runtime/` | Matrix I/O, subprocess ownership, helper paths, thread budgets, thread-count parity |
| `repository/` | Public API, facade parity, CLI dispatch and exit codes, install/build checks, doc examples and links |
| `examples/` | `codes/` corpus and every script in `examples/` |
| `benchmarking/` | Benchmark drivers (emitter tests live in `benchmarking/tests`) |
| `data/` | Shared fixtures: reduced code-table subsets (`data/codes/`), Desauto inputs, and a Stern panel archive |

## Invariant owners

| Invariant | Owner |
| --- | --- |
| V1: every low-weight lane emits rows of the input rowspace | `algebra/test_rowspace_membership.py` |
| V2: local-axis maps preserve Pauli support and invert exactly | `automorphism/test_axis_map_support_invariance.py` |
| V3: transformed rows return to input coordinates before use | `low_weight/test_inversion_before_storage.py` |
| V4: seeded runs reproduce payload and rows | `low_weight/test_seeded_determinism.py` |
| V5: thread count leaves promised results unchanged | `runtime/test_thread_count_parity.py` |
| V6: exactness and completeness require a proof certificate | `automorphism/test_exactness_is_proof_only.py` |
| V7: performance claims compare matched runs | scripts in `benchmarking/` |
| V8: every row set keeps one copy per distinct row | `low_weight/test_low_weight_class_retention.py` |

## Conventions

- Mark new tests `medium` or `slow` when they cross the runtime thresholds above.
- Share helpers through leading-underscore modules (such as `_code_fixtures.py`),
  not by importing other test files.
- Read `codes/` cases with `_code_fixtures.corpus` or `_code_fixtures.repo_code`:
  each case is read from disk once per session, and tests skip outside a source
  checkout when a case is absent.
