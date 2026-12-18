# User guide

AutKit computes coordinate automorphisms, low-weight codewords, and code
isomorphisms for classical binary linear and quantum stabilizer codes. For
quantum codes it also builds physical gate circuits and compiles logical
Clifford groups. See also: [Install](install.md) · [API reference](api.md) ·
[CLI reference](cli.md) · [Low-weight parameters](low_weight_params.md).

## Getting started

Run examples from the repository root to use the `codes/` corpus. Functions with
a `code` parameter accept a corpus case path directly (no need to call
`load_code` first).

Find an automorphism group:

```python
import autkit

H = [[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 0, 1]]
result = autkit.find_code_automorphisms(H, kind="classical")
group = result["automorphisms"]
print(result["status"], group["order"], group["certified"])  # ok 168 True
print(group["generators"][0])  # [0, 1, 3, 2, 6, 5, 4]
```

Find low-weight codewords and reuse them from a `.cw.npz` store:

```python
import tempfile
from pathlib import Path

import autkit

H = [[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 0, 1]]
store = Path(tempfile.mkdtemp()) / "h.cw.npz"
payload, rows = autkit.find_low_weight_codewords(H, store_out=store)
assert rows is not None
print(payload["weight_counts"], rows.shape)  # {'4': 7} (7, 7)
result = autkit.find_code_automorphisms(H, kind="classical", store_in=store)
print(result["automorphisms"]["order"])  # 168
```

Find physical gates and test logical Clifford membership:

```python
import autkit

code = "codes/hyperbolic/colour_n4_k2"
gates = autkit.find_code_gates(code)
print({family: block["count"] for family, block in gates["gates"].items()})
# {'swap-transversal': 5, 'fold': 7, 'transversal-clifford': 2, 'diagonal': 3}
member = autkit.logical_gate_membership(code, "CZ_(0,1)", group="transversal", automorphisms=gates)
print(member["member"], member["word_verified"])  # True True
```

Main entry points (full list in the [API reference](api.md)):

| Task | Entry point |
| --- | --- |
| Load a corpus case | `load_code(path: str \| os.PathLike[str]) -> LoadedCode` |
| Find automorphisms | `find_code_automorphisms(code: CodeInput, *, kind: CodeKind = "auto", ...) -> dict[str, Any]` |
| Search low-weight codewords | `find_low_weight_codewords(matrix: BinaryCodeInput, ...) -> tuple[dict[str, Any], np.ndarray \| None]` |
| Find gate families | `find_code_gates(code: CodeInput, *, families: GateFamily \| Sequence[GateFamily] = "auto", ...) -> dict[str, Any]` |
| Compile logical Clifford group | `find_logical_group(code: CodeInput, *, group: LogicalGroupName \| Sequence[str] = "automorphism", ...) -> dict[str, Any]` |
| Test gate membership | `logical_gate_membership(code: CodeInput \| None, gate: CliffordGate \| None = None, ...) -> dict[str, Any]` |
| Test or validate isomorphism | `find_code_isomorphism`, `validate_code_isomorphism` |
| Build Qiskit circuits / symplectic matrices | `gate_circuits`, `clifford_matrix` |

Names in `autkit.__all__` follow semantic versioning. `autkit.advanced` and
`autkit.types` may change in minor releases.

## Code inputs and `kind`

Accepted inputs include binary arrays (SciPy sparse requires the `sparse` extra),
matrix files (`.npy`, `.mtx`, `.alist`, `.bmat`, or text), dictionaries, CSS tuples, and
corpus case paths. Text matrices use one binary row per line (`0101` or
`0 1 0 1`), with an optional `<rows> <cols>` header line.

| Input | Structure |
| --- | --- |
| Classical code | Matrix, or `{"g": G}` / `{"h": H}`. |
| CSS code | `{"hx", "hz"}`, `{"hx", "lx"}`, `{"hz", "lz"}`, or `(HX, HZ)`. Optional `lx` and `lz` must have `n - rank(S)` independent rows modulo stabilizers; if not canonically paired, `lz` is replaced by the dual of `lx` and `logical_basis.aligned_to_input` is `False`. |
| Stabilizer code | `{"stabilizers": S}` (optional canonical `lx`, `lz`), or `[X\|Z]` rows from a corpus `s` matrix. Stabilizers must commute. |
| Corpus case | Case path (such as `"codes/qgpu/n24_k8_d3"`) or dictionary from `load_code`. |

`kind="auto"` infers the model from structured input or corpus paths. Raw
matrices require an explicit `kind` for automorphism, gate, and logical calls:

| `kind` | Group |
| --- | --- |
| `classical` | Binary coordinate permutations. |
| `css` | Qubit permutations and single-qubit Cliffords (modulo Paulis). |
| `qpcm` | Same action for general stabilizer codes. |
| `embedded` | Group of a code built with `EmbeddingSpec`. |

Single-matrix functions (`find_low_weight_codewords`, `advanced.code_distance`,
`advanced.compute_weight_enumerator`, `advanced.code_components`, and classical
isomorphism) read one binary rowspace. From a corpus case they pick `g`, then
the kernel of `h`, then `s`. Pass a single matrix (such as `code["hx"]`) for CSS
codes; passing a CSS case or `(HX, HZ)` tuple raises `ValueError`.

### Embedded actions

`kind="embedded"` searches the code constructed by `EmbeddingSpec`:

- Complete all-pairs CSS specs run on the compact vertex action (`n + 1`
  vertices) and return an uncertified subgroup of the embedded CSS permutation
  group.
- Other dense CSS specs search permutations on all `N` embedded qubits and
  intersect with the parity-check automorphisms.
- Passing `engine_options={"local_clifford": True}` searches the full tripled
  `3N` local-Clifford group modulo Paulis (required for non-CSS input).

Descending generators map back to a subgroup of the source code.

## Automorphisms

`find_code_automorphisms` returns a JSON-compatible dictionary whose main
top-level keys are `status`, `kind`, `code`, `resolved`, `automorphisms`,
`warnings`, and `raw` (diagnostics and timings). `result["automorphisms"]`
contains:

| Field | Meaning |
| --- | --- |
| `order` | Exact decimal string of the returned group's order (or `None` if unset/withheld). |
| `order_int` | Integer value of `order`. |
| `generators` | List of image arrays: coordinate `c` maps to `g[c]`. On a NumPy matrix `M`, use `autkit.advanced.apply_automorphism(M, g)` (equal to `M[:, np.argsort(g)]`). |
| `generator_count` | Number of generators returned. |
| `certified` | `True` when the generators provably generate the whole automorphism group for the requested action (`order` is exact). `False` means they are verified automorphisms of a subgroup of order `order`. |
| `certificate` | Proof metadata, including `reason_not_complete` when not certified. |

For a detailed label, `automorphisms["group_scope"]` is one of `full-code-group`,
`complete-two-block-group`, `complete-qubit-permutation-group`, `uncertified`,
or `supplied-rows-stabilizer` (or `None` when unset or withheld). Pass
`exact=True` to withhold uncertified orders instead of returning a subgroup.
Check `resolved["action_degree"]` for generator length (`n` for classical;
`3n` or `2n` for quantum).

### Backends

| Backend | Method | When selected by default |
| --- | --- | --- |
| `desauto` | Partition backtrack (Leon), degree limit 65,536 | Default below `n = 512` classical / `n = 256` quantum, or when passing `vectors`, `store_in`, `low_weight_representation`, `completion_mode`, `diagnostics`, or Desauto-only `engine_options`. |
| `traces` | Sparse graph search (Traces) | Wide codes (`n >= 512` classical, `n >= 256` quantum) and `search_encoding="qubit_permutation"`. |
| `nauty` | Dense graph search (nauty) | Explicit only; adjacency storage is roughly `vertices**2 / 8` bytes. |

### Quantum encodings

| `search_encoding` | Layout and action | Backends |
| --- | --- | --- |
| `qpcm` (default) | `[X\|Z\|X+Z]`, degree `3n`. Qubit permutations and all six phase-free single-qubit Cliffords. | `desauto`, `traces`, `nauty` |
| `two_block` | `[X\|Z]`, degree `2n`. Qubit permutations and optional per-qubit `X`/`Z` swap. | `desauto`, `traces`, `nauty` |
| `qubit_permutation` | `[X\|Z]`, degree `2n`. Pure qubit permutations (`p` on both blocks). | `traces` (default), `nauty` |

```python
import autkit

res = autkit.find_code_automorphisms("codes/qgpu/n24_k8_d3", search_encoding="two_block")
print(res["automorphisms"]["order"], res["automorphisms"]["certified"])  # 384 True
```

For `search_encoding="qpcm"`, `low_weight_representation` defaults to
`"tripled"`; `"symplectic"`, `"css-split"`, and `"lc-css-split"` offer alternate
row generation (see [engine options](api.md#engine-options)).

### No-search mode and direct sums

Pass `low_weight_method="none"` to preserve the defining rows as a set (useful
for large sparse LDPC check matrices, typically with `backend="traces"`), or pass
`vectors` / `store_in` to supply your own rows:

```python
import autkit

H = [[1, 1, 0], [0, 1, 1]]
rows = autkit.find_code_automorphisms(H, kind="classical", low_weight_method="none")
full = autkit.find_code_automorphisms(H, kind="classical", vectors=[[1, 1, 0], [0, 1, 1], [1, 0, 1]])
print(rows["automorphisms"]["order"], full["automorphisms"]["order"])  # 2 6
```

With `decompose=True` (default), AutKit splits direct-sum codes into
indecomposable components, solves one representative per isomorphism class, and
combines them as wreath products (`decompose=False` searches the whole code):

```python
import numpy as np
import autkit

golay = np.load("codes/eqr/n24_k12_d8/h.npy")
code = np.kron(np.eye(3, dtype=np.int8), golay)
res = autkit.find_code_automorphisms(code, kind="classical")
print(res["automorphisms"]["certified"], res["automorphisms"]["order"] == str(244823040**3 * 6))  # True True
```

To skip the preliminary bounded certification attempt on high-rank codes, pass
`engine_options={"certify": False}`. All policy switches are listed in
[engine options](api.md#engine-options).

## Low-weight codewords

`find_low_weight_codewords(matrix, ...)` returns `(payload, rows)`. Classical
inputs use Hamming weight; quantum inputs (`tb=2` or `tb=3`) use Pauli weight
(number of qubits acted on).

| `low_weight_method` | Behavior |
| --- | --- |
| `random-ge` (default) | Rows from randomly permuted reduced echelon forms. Set `low_weight_params={"geUpdate": "cc1"}` for a Canteaut–Chabaud walk. |
| `stern` | Two-list collision search (`p1`, `p2`, `window`). Also supports opt-in rigorous sampling (`rigorousSampler="ge"` or `"stern"`, `boundStop=True`). |
| `bz` | Exact Brouwer–Zimmermann search proving the lightest spanning classes complete. |
| `count` | Exact weight-distribution count (up to dimension 48 on the smaller of the code and its dual), then collects matching classes. |
| `none` | Skip search and keep the defining or supplied rows (automorphism calls). |

Key sizing options:

- `low_weight_class_count`: `0` (default) keeps the lightest whole weight
  classes needed to span the code. A positive integer requests at least that
  many lightest classes.
- `max_vectors`: row cap (`None` or `0` disables it).
- `max_exhaustive_rows`: default `28`. Rowspaces at or below this rank can be
  enumerated exhaustively instead of sampled (`0` disables enumeration); in a
  default search, ranks above `20` try BZ certification first (plus `count` when
  `engine_options={"count_certificate": True}`) and fall back to enumeration for
  ranks `21`–`28` (or sampling above `28`).
- `completion_mode`: `"auto-small"` (default), `"off"`, or `"required"` (raises
  `autkit.advanced.CompletionNotEstablishedError` if completion is not proved).

Every method parameter for `low_weight_params` is listed in
[low-weight parameters](low_weight_params.md). For standalone calls,
`diagnostics` can be `"minimal"`, `"summary"` (default), or `"full"`.

### Stopping

Check `payload["low_weight_stop_reason"]` (or `result["raw"]["low_weight_stop_reason"]`
on automorphism calls). Common stops:

| Condition | Option | Reported reason |
| --- | --- | --- |
| Whole-call deadline | `timeout_sec` | Function timeout result (below) |
| Low-weight cutoff | `low_weight_timeout_sec` | `timeout` |
| Exact enumeration | `max_exhaustive_rows` | `exhaustive-rowspace` |
| Exact certification | `bz` / `count` | `certified` |
| Trial budget | `trials` | `trial-budget` |
| Saturation (default) | `saturationTarget` (0.005), `saturationMinHits` (6) | `saturated` |
| Stability batches | `stab_target`, `stab_trials` | `stability-target` |
| Rigorous bound | `rigorousSampler`, `boundStop`, `boundTarget` | `bound-target` |
| Row or memory cap | `max_vectors`, `memory_budget_mb` | `vector-cap`, `memory-guard`, or `memory-budget` |

Setting `trials`, `boundStop=True` (`stern`), or
`engine_options={"fixed_duration": True}` (`random-ge`) disables the default
saturation stop. Saturation is a heuristic and does not certify completeness on
its own.

Hitting `low_weight_timeout_sec` stops only the low-weight stage: collected rows
are passed to the exact backend and the automorphism call finishes with
`status="ok"` and an uncertified subgroup. Hitting `timeout_sec` ends the whole
call:

| Function | Result at `timeout_sec` |
| --- | --- |
| `find_code_automorphisms` | `status="timeout"`, with a verified uncertified subgroup if available, else unset. |
| `find_low_weight_codewords` | Timeout payload and `rows=None`. |
| `find_code_gates` | `status="timeout"`; already-completed families keep their gates. |
| `find_logical_group` / `logical_gate_membership` | Timeout result; undecided membership has `member=None`. |
| `find_code_isomorphism` | `outcome="inconclusive"`. |
| `code_distance`, `find_low_weight_detectors` | `None`. |
| `prepare_dem_code_matrix` | Raises `autkit.advanced.DemPreprocessLimitError` with reason `"timeout"`. |

### Codeword stores

Pass `store_out="rows.cw.npz"` to save retained rows in a compressed archive.
Pass `store_in="rows.cw.npz"` to supply those rows to `find_code_automorphisms`
or `find_code_gates`, or to seed a new `find_low_weight_codewords` search.
Stored rows are re-verified against the code's rowspace on load; above rank 28,
an automorphism search fed by `store_in` is uncertified. With `random-ge` or `stern`, `engine_options={"store_only": True}` streams the
store and returns `rows=None` (not supported with `bz` or `count`).

## Gates, logical group and membership

| Family | Contents |
| --- | --- |
| `swap-transversal` | Automorphism generators: qubit permutation plus one single-qubit Clifford per qubit. |
| `transversal-clifford` | Generators of qubit-fixing local-Clifford automorphisms. |
| `fold` | Phase layers from involutive qubit permutations. |
| `diagonal` | Single-qubit diagonal phase gates at `levels` (CSS only). |
| `depth-one` | Controlled-phase layers on disjoint qubit sets at `levels` (CSS only; runs only when named, as its exact search grows steeply with `n`). |
| `two-block-cx` | Transversal CX and coupled two-copy CSS gates on `2n` physical qubits (CSS only). |

`families="auto"` runs `swap-transversal`, `transversal-clifford`, and `fold`
from one shared automorphism search, plus `diagonal` on CSS codes.
`families="all"` adds `two-block-cx` on CSS codes. `levels`
defaults to `(1, 2, 3)` (level 3+ finds non-Clifford gates such as `T`, `CS`,
and `CCZ` in the Z basis; swap `hx` and `hz` for X-diagonal gates). Set
`family_orders=False` to skip computing fold and transversal-Clifford logical
orders and fold closure.

Every gate row, in every family, has `id`, `physical_ops` and `logical_ops`
(gate lists such as `[["cz", 0, 1]]`), `physical_gate_count`,
`logical_gate_count`, and the one-line `physical_ops_summary` and
`logical_ops_summary`; family-specific fields sit alongside (`qubit_permutation`
and `single_qubit_cliffords` for automorphism gates, `level`, `z_generator` and
`logical_action` for diagonal gates). Although the binary automorphism search
works modulo Pauli signs, `physical_ops` prepends the Pauli correction that
restores `+1` stabilizer eigenvalues, and `logical_ops` gives the exact signed
logical action.

Transversal Clifford gates are the automorphisms that move no qubit: one
single-qubit Clifford per qubit. `families=("transversal-clifford",)` returns
generators of that group with its order (`order`) and logical order
(`logical_order`); `group="transversal"` in `find_logical_group` and
`logical_gate_membership` combines them with the fold gates.

### Exporting gates

Pass `out_dir` to write files under `out_dir/gates/`. Default `export_formats`
are `json`, `txt`, `qasm`, and `stim`; add `pkl` for plain-data records with
reusable automorphism lists. With the `qiskit` extra,
`gate_circuits(result, family, index)` returns physical and logical
`QuantumCircuit` objects. [`examples/all_gates.py`](../examples/all_gates.py) prints and
saves every family of a code; [`examples/apm_fold_gates.py`](../examples/apm_fold_gates.py) does
the same for the fold gates of all affine-permutation codes.

```python
import json
import autkit

code = ([[1, 1, 1, 1]], [[1, 1, 1, 1]])
autkit.find_code_gates(code, families=("fold", "swap-transversal"), out_dir="gates_422", export_formats=["json", "pkl"])
with open("gates_422/gates/fold.json", encoding="utf-8") as handle:
    gate = json.load(handle)["gates"][0]
print(gate["id"], gate["physical_action"]["local_cliffords"])  # fold:0 ['S', 'S', 'S', 'S']
print(gate["logical_action"]["images"])  # ['X0 -> +XZ', 'X1 -> +ZX', 'Z0 -> +Z_', 'Z1 -> +_Z']
group = autkit.find_logical_group(code, automorphisms="gates_422/gates/swap-transversal.pkl")
print(group["order"])  # 36
```

Convention note: `automorphisms["generators"][m]` is an image array `g` (qubit
`j` moves to `g[j] % n`), while a gate's `qubit_permutation` is a source array
`p` (qubit `i` receives the state of `p[i]`). The two are inverses.

Pass a prior automorphism or gate result dict (or `.pkl` / degree-`3n` array) to
`automorphisms=` in `find_code_gates`, `find_logical_group`, or
`logical_gate_membership` to reuse it without searching again. Do not combine
`automorphisms=` with search options such as `low_weight_method` or
`engine_options`.

### Logical groups and membership

`group` selects which generators to compile modulo logical Paulis:
`"automorphism"`, `"transversal"` (fold and `transversal-clifford`),
`"clifford"` (all three), or a sequence of family names, fold planes (such as
`"fold:z"`), or gate IDs (such as `"fold:3"`).

```python
import autkit

code_422 = {"hx": [[1, 1, 1, 1]], "lx": [[0, 1, 0, 1], [0, 0, 1, 1]]}
group = autkit.find_logical_group(code_422, group="clifford", gates=None)
print(group["order"], group["full_clifford_group"])  # 720 True
print(group["family_counts"])  # {'swap-transversal': 5, 'transversal-clifford': 2, 'fold': 6}
```

`logical_gate_membership` accepts a single `gate` or a list/array `gates`
(standard names, circuits, or `(2k, 2k)` symplectic matrices; see
[`clifford_matrix`](api.md#autkitclifford_matrix)). With `group="transversal"`,
diagonal strings such as `"T[0]"`, `"CS[0,1]"`, and `"CCZ[0,1,2]"` query the
diagonal family at `level` (default `3`). Result `member` is `True` (in the
group), `False` (outside the tested group), or `None` (undecided under a limit).
Positive hits include `word` (a list of `(generator_id, power)` pairs in
application order), `word_verified`, `physical_ops`, `logical_ops`, and the
residual `pauli_frame`. To test your own targets on any code, run
`python examples/gates_and_membership.py --code <dir> H_0 "CNOT_(0,1)"` (see
[`examples/gates_and_membership.py`](../examples/gates_and_membership.py)).

You can also pass explicit physical generators as `(physical_ops, logical)`
pairs (or omit `code=None` and pass abstract logical generators with `k`):

```python
import autkit

H = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
generators = [([("h", q) for q in range(7)], "H_0"), ([("s", q) for q in range(7)], "S_0")]
res = autkit.logical_gate_membership({"hx": H, "hz": H}, "XZY_0", group=generators)
print(res["member"], res["word"], res["pauli_frame"])  # True [('0', 1), ('1', 1)] [['z', 0]]
```

Pass `limits=autkit.advanced.Limits(...)` to cap compilation resources. To test
signed Clifford membership (distinguishing Paulis), use
`autkit.logical.group.LogicalGroup(..., phase="signed")`. With the `stimflow`
extra, `autkit.advanced.stimflow_code_input` and `autkit.advanced.gate_chunk`
convert codes and found gates into verified StimFlow chunks (see
[`examples/surface_code_stimflow.py`](../examples/surface_code_stimflow.py)).

## Code isomorphism

`find_code_isomorphism(left, right)` returns `outcome` in `{"isomorphic",
"non-isomorphic", "inconclusive"}`. When isomorphic, `p = permutation_right_to_left`
satisfies `rowspace(right) == rowspace(left[:, p])`. `non-isomorphic` is
certified; `validate_code_isomorphism` checks a map independently.

For `kind="css"` or `"qpcm"`, pass `action="qubit-permutation"` or
`"local-clifford"`. Maps have degree `3n` and ignore stabilizer signs. Exceeding
the quantum comparison budget raises `autkit.QuantumCodeIsomorphismLimitError`.

```python
import numpy as np
import autkit

left = np.array([[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
right = left[:, [1, 0, 2, 3, 4, 5, 6]]
iso = autkit.find_code_isomorphism(left, right)
print(iso["outcome"], autkit.validate_code_isomorphism(left, right, iso["permutation_right_to_left"]))  # isomorphic True
```

## Detector error models

With the `stim` extra, `autkit.advanced.prepare_dem_code_matrix` converts a Stim
circuit or undecomposed DEM into a `PreparedDemMatrix` (`matrix`, column priors,
and report). Pass `prepared.matrix` to `find_code_automorphisms` for matrix-only
automorphisms (priors are ignored there).

To compare two prepared models including column priors, call
`find_code_isomorphism(left, right, kind="dem")`. Set
`preservation="prepared-rowspace"` or `"detector-and-observable-rowspaces"`.
Priors match within `probability_atol` (default `0`) and `probability_rtol`
(default `1e-12`). Use `autkit.advanced.DemPreprocessBudget` and
`autkit.advanced.DemIsomorphismBudget` to cap resources (exceeding the DEM
isomorphism budget raises `autkit.advanced.DemIsomorphismLimitError`), and
`autkit.apply_dem_column_permutation` to reindex a prepared model. See
[`examples/detector_error_models.py`](../examples/detector_error_models.py).

`autkit.advanced.find_low_weight_detectors` finds a lighter XOR basis for a
Stim circuit's detectors and returns the flattened, re-annotated circuit
(`minimal_certified=True` when exhaustive enumeration proves minimum total
weight):

```python
import stim  # type: ignore[import-untyped]
import autkit.advanced

syndrome_circuit = stim.Circuit("""
    R 0
    X_ERROR(0.01) 0
    M 0
    X_ERROR(0.01) 0
    M 0
    DETECTOR rec[-2]
    DETECTOR rec[-1]
""")
found = autkit.advanced.find_low_weight_detectors(syndrome_circuit, low_weight_method="stern")
assert found is not None
print(found.measurement_sets, found.minimal_certified)  # ((0,), (0, 1)) True
```

## Time, threads and determinism

| Option | Meaning |
| --- | --- |
| `timeout_sec` | Whole-call deadline in seconds. `None` (default) or `0` is unbounded. |
| `low_weight_timeout_sec` | Low-weight cutoff in seconds. Defaults to half of `timeout_sec`, or unbounded without one. |
| `memory_budget_mb` | Planning budget in MiB (direct argument on `find_low_weight_codewords`; passed via `engine_options` on `classical` and `css`/`qpcm` automorphism, gate, and logical calls). `0` derives a budget from free RAM (`AUTKIT_MEMORY_BUDGET_MB` overrides it). |
| `threads` | Worker limit. `0` uses available CPUs, `-1` requests all hardware threads, positive integer sets the cap. |
| `seed` | Random seed (default `7`). |

Helper subprocesses are checked against the memory budget (64 MiB floor),
raising `autkit.advanced.HelperMemoryLimitError` (a `MemoryError` subclass) if
they exceed it or would not fit, and terminate if the parent exits, times out,
or receives `Ctrl-C`. On Linux, Desauto runs under a supervisor forked from the
process that launches it, and pages that process rewrites during the run count
toward the helper: with a budget near the floor, a large launching process
(especially on a kernel with 64 KiB pages) can stop Desauto early.

### Determinism

Without a wall-clock timer, searches stop at deterministic work or saturation
thresholds. Fixing `seed`, `threads`, and `memory_budget_mb` produces the same
retained rows, stop reasons, and automorphism groups across runs and machines.
Fixed-trial `random-ge` also matches across thread counts; parallel `stern`
window scheduling, `cc1` walks, and wall-clock timeouts can vary with scheduling.

## Defaults

Summary of the search defaults (runtime options above default to unbounded
`timeout_sec`, `low_weight_timeout_sec` equal to half of `timeout_sec`,
`threads=0`, `seed=7`, and `memory_budget_mb=0`):

| Option | Default | Effect |
| --- | --- | --- |
| `backend` | `"desauto"` | `"traces"` for wide codes (`n >= 512` classical, `n >= 256` quantum) and `search_encoding="qubit_permutation"`, unless a Desauto-only option or `vectors`/`store_in` is set. |
| `low_weight_method` | `"random-ge"` | Ranks above `20` try BZ certification first (`count` is opt-in via `count_certificate=True`). |
| `max_exhaustive_rows` | `28` | Fallback exhaustive rowspace enumeration up to rank `28`; sampling above `28`. |
| `saturationTarget` | `0.005` | Stops an unbudgeted sampler once the one-more test drops below `0.005` (with `saturationMinHits=6`). |
