# CLI reference

`autkit <command>` runs one tool. This page is the verbatim `--help` output
of each command (written by `tools/generate_cli_reference.py`). Both search
commands exit 0 when the result status is `ok`, 124 when the `--timeout-sec`
deadline passes, 1 for any other status (such as `failed`, or a gate report
that is not `ok`) and when `--completion-mode required` cannot establish its
classes, and 2 with a one-line message when an input or option is rejected.

| Command | Purpose |
| --- | --- |
| `autkit automorphisms` | Automorphism group of one code; the options mirror `find_code_automorphisms`. |
| `autkit gates` | Logical gates of one CSS or non-CSS stabilizer code; the options mirror `find_code_gates`, and `--out-dir` writes the QASM and Stim circuits. |
| `autkit doctor` | Installation and capability check per build profile. |

Examples:

```bash
autkit automorphisms --code codes/qgpu/n24_k8_d3 --kind css
autkit automorphisms --code H.alist --kind classical --backend traces --threads 8
autkit automorphisms --hx HX.npy --hz HZ.npy --store-in rows.cw.npz
autkit gates --hx 1111 --lx $'0101\n0011' --families fold,transversal-clifford --out-dir gates_422
autkit gates --code stabilizers.txt --kind qpcm --families swap-transversal,fold --out-dir gates_513
autkit doctor --profile development
```

## `autkit automorphisms`

```text
usage: autkit automorphisms [-h] [--code CODE] [--hx HX] [--hz HZ] [--lx LX] [--lz LZ]
                            [--kind {auto,classical,css,qpcm,embedded}]
                            [--backend {desauto,traces,nauty}] [--exact]
                            [--search-encoding {qpcm,two_block,qubit_permutation}]
                            [--decompose | --no-decompose] [--max-generators MAX_GENERATORS]
                            [--low-weight-method {random-ge,stern,bz,count,none}]
                            [--low-weight-representation {tripled,symplectic,css-split,lc-css-split}]
                            [--trials TRIALS] [--max-vectors MAX_VECTORS]
                            [--stab-trials STAB_TRIALS] [--stab-target STAB_TARGET]
                            [--max-exhaustive-rows MAX_EXHAUSTIVE_ROWS]
                            [--low-weight-timeout-sec LOW_WEIGHT_TIMEOUT_SEC]
                            [--low-weight-class-count LOW_WEIGHT_CLASS_COUNT]
                            [--low-weight-params LOW_WEIGHT_PARAMS]
                            [--completion-mode {off,auto-small,required}] [--vectors VECTORS]
                            [--store-in STORE_IN] [--store-out STORE_OUT] [--seed SEED]
                            [--threads THREADS] [--tmp-dir TMP_DIR] [--timeout-sec TIMEOUT_SEC]
                            [--engine-options ENGINE_OPTIONS] [--out-json OUT_JSON]
                            [--diagnostics {minimal,summary,full}] [--profile]

Find the automorphism group of one classical or quantum code

options:
  -h, --help            show this help message and exit

code input:
  --code CODE           a code case (codes/<family>/<case>), a binary matrix file (.npy, .mtx,
                        .alist or text: one 0/1 row per line, optional '<rows> <cols>' first line)
                        or matrix text
  --hx HX               CSS X-check matrix file or text (with --hz or --lx)
  --hz HZ               CSS Z-check matrix file or text (with --hx or --lz)
  --lx LX               CSS X-logical matrix file or text
  --lz LZ               CSS Z-logical matrix file or text
  --kind {auto,classical,css,qpcm,embedded}
                        code model; raw matrix files need an explicit kind

group search:
  --backend {desauto,traces,nauty}
                        exact group backend (default: desauto below 512 search columns / n < 256,
                        traces on wider presentations and for --search-encoding qubit_permutation)
  --exact               return the group only when proved whole: a full-code-group certificate, or
                        the complete two-block or qubit-permutation group of those encodings
  --search-encoding {qpcm,two_block,qubit_permutation}
                        css/qpcm layout: qpcm (default, local Cliffords), two_block (qubit
                        permutations, X/Z exchanges) or qubit_permutation (qubit permutations
                        only; traces and nauty)
  --decompose, --no-decompose
                        solve a direct sum one component at a time and assemble the group
                        (default: on)
  --max-generators MAX_GENERATORS
                        cap on returned generators (classical backends; unset returns every
                        generator)

low-weight codewords (left unset: engine defaults):
  --low-weight-method {random-ge,stern,bz,count,none}
                        codeword generator; 'none' uses only the supplied or defining rows
  --low-weight-representation {tripled,symplectic,css-split,lc-css-split}
                        quantum Desauto search representation
  --trials TRIALS       evaluation budget (default: run until saturation or cutoff)
  --max-vectors MAX_VECTORS
                        cap on retained rows; 0 disables the cap
  --stab-trials STAB_TRIALS
                        evaluations per stability batch
  --stab-target STAB_TARGET
                        stop once the retained classes are unchanged for this many batches (e.g.
                        100); 0 disables
  --max-exhaustive-rows MAX_EXHAUSTIVE_ROWS
                        largest rank eligible for exact enumeration
  --low-weight-timeout-sec LOW_WEIGHT_TIMEOUT_SEC
                        search cutoff in seconds (default: half of --timeout-sec, or none when
                        unset); 0 uses up to half of the remaining call deadline
  --low-weight-class-count LOW_WEIGHT_CLASS_COUNT
                        retained classes; 0 = rank frontier
  --low-weight-params LOW_WEIGHT_PARAMS
                        parameters of the selected method as a JSON object, e.g. '{"geUpdate":
                        "cc1"}' (random-ge) or '{"p1": 1, "p2": 1, "window": 12}' (stern)
  --completion-mode {off,auto-small,required}
                        classical Desauto class completion: auto-small (default) attempts
                        enumeration up to --max-exhaustive-rows; off uses search rows; required
                        needs exact class closure

supplied rows and codeword stores:
  --vectors VECTORS     invariant rows (matrix file or text, as --code) that replace the search;
                        implies --low-weight-method none
  --store-in STORE_IN   .cw.npz store whose rows replace the search
  --store-out STORE_OUT
                        .cw.npz store to write the rows used

run controls and output:
  --seed SEED           random seed
  --threads THREADS     worker threads; 0 = available CPUs, -1 = all
  --tmp-dir TMP_DIR     scratch root (default: system temp)
  --timeout-sec TIMEOUT_SEC
                        whole-call deadline in seconds (default: none); 0 disables
  --engine-options ENGINE_OPTIONS
                        engine tuning keys as a JSON object
  --out-json OUT_JSON   also write the result JSON to this path
  --diagnostics {minimal,summary,full}
                        classical Desauto low-weight payload detail (default: summary)
  --profile             add the engine profile block (peak RSS) to raw
```

## `autkit gates`

```text
usage: autkit gates [-h] [--code CODE] [--hx HX] [--hz HZ] [--lx LX] [--lz LZ]
                    [--kind {auto,css,qpcm}] [--families FAMILIES] [--levels LEVELS]
                    [--no-derive-involutions] [--automorphisms AUTOMORPHISMS]
                    [--include-diagnostics] [--strict]
                    [--low-weight-method {random-ge,stern,bz,count,none}]
                    [--low-weight-representation {tripled,symplectic,css-split,lc-css-split}]
                    [--trials TRIALS] [--max-vectors MAX_VECTORS] [--stab-trials STAB_TRIALS]
                    [--stab-target STAB_TARGET] [--max-exhaustive-rows MAX_EXHAUSTIVE_ROWS]
                    [--low-weight-timeout-sec LOW_WEIGHT_TIMEOUT_SEC]
                    [--low-weight-class-count LOW_WEIGHT_CLASS_COUNT]
                    [--low-weight-params LOW_WEIGHT_PARAMS] [--vectors VECTORS]
                    [--store-in STORE_IN] [--store-out STORE_OUT] [--seed SEED]
                    [--threads THREADS] [--tmp-dir TMP_DIR] [--timeout-sec TIMEOUT_SEC]
                    [--engine-options ENGINE_OPTIONS] [--out-json OUT_JSON]
                    [--decompose | --no-decompose] [--out-dir OUT_DIR] [--formats FORMATS]
                    [--json]

Find the logical gates of one stabilizer code

options:
  -h, --help            show this help message and exit

code input:
  --code CODE           a code case (codes/<family>/<case>), or a stabilizer matrix file or text
                        in [X|Z] form (with --kind qpcm; .npy, .mtx, .alist or one 0/1 row per
                        line)
  --hx HX               CSS X-check matrix file or text (with --hz or --lx)
  --hz HZ               CSS Z-check matrix file or text (with --hx or --lz)
  --lx LX               CSS X-logical matrix file or text
  --lz LZ               CSS Z-logical matrix file or text
  --kind {auto,css,qpcm}
                        code model: css, or qpcm for any stabilizer code; raw matrix files need an
                        explicit kind

gate families:
  --families FAMILIES   comma-separated families: swap-transversal, fold, diagonal, transversal-
                        clifford, two-block-cx, depth-one; auto (the default) is swap-
                        transversal,fold,transversal-clifford and, on a CSS code, diagonal
                        (--levels for higher hierarchy levels); all adds two-block-cx on a CSS
                        code; depth-one runs only when named
  --levels LEVELS       comma-separated Clifford-hierarchy levels of the diagonal and depth-one
                        families (default 1,2,3)
  --no-derive-involutions
                        fold: check only involutive generator permutations
  --automorphisms AUTOMORPHISMS
                        reuse a result JSON for this code (action, fingerprint and digest
                        checked), or validated generators from a .pkl file with order and auts
  --include-diagnostics
                        add the engine payload of every family
  --strict              fail on the first family error

low-weight codewords (left unset: engine defaults):
  --low-weight-method {random-ge,stern,bz,count,none}
                        codeword generator; 'none' uses only the supplied or defining rows
  --low-weight-representation {tripled,symplectic,css-split,lc-css-split}
                        quantum Desauto search representation
  --trials TRIALS       evaluation budget (default: run until saturation or cutoff)
  --max-vectors MAX_VECTORS
                        cap on retained rows; 0 disables the cap
  --stab-trials STAB_TRIALS
                        evaluations per stability batch
  --stab-target STAB_TARGET
                        stop once the retained classes are unchanged for this many batches (e.g.
                        100); 0 disables
  --max-exhaustive-rows MAX_EXHAUSTIVE_ROWS
                        largest rank eligible for exact enumeration
  --low-weight-timeout-sec LOW_WEIGHT_TIMEOUT_SEC
                        search cutoff in seconds (default: half of --timeout-sec, or none when
                        unset); 0 uses up to half of the remaining call deadline
  --low-weight-class-count LOW_WEIGHT_CLASS_COUNT
                        retained classes; 0 = rank frontier
  --low-weight-params LOW_WEIGHT_PARAMS
                        parameters of the selected method as a JSON object, e.g. '{"geUpdate":
                        "cc1"}' (random-ge) or '{"p1": 1, "p2": 1, "window": 12}' (stern)

supplied rows and codeword stores:
  --vectors VECTORS     rows that replace the shared search (matrix file or text)
  --store-in STORE_IN   .cw.npz store whose rows feed the shared search
  --store-out STORE_OUT
                        .cw.npz store to write the shared search rows

run controls and output:
  --seed SEED           random seed
  --threads THREADS     worker threads; 0 = available CPUs, -1 = all
  --tmp-dir TMP_DIR     scratch root (default: system temp)
  --timeout-sec TIMEOUT_SEC
                        whole-call deadline in seconds (default: none); 0 disables
  --engine-options ENGINE_OPTIONS
                        engine keys of the shared automorphism stage as a JSON object
  --out-json OUT_JSON   also write the result JSON to this path
  --decompose, --no-decompose
                        search a direct sum one component at a time (default: on)
  --out-dir OUT_DIR     export gates under this directory's gates/ subdirectory
  --formats FORMATS     comma-separated export formats: json, txt, qasm, stim, pkl (default
                        json,txt,qasm,stim). JSON stores gate actions and circuits; txt draws
                        circuits; qasm writes OpenQASM 2.0; stim writes physical Cliffords; pkl
                        stores family data
  --json                print the result as JSON
```

## `autkit doctor`

```text
usage: autkit doctor [-h] [--profile {minimal,development}] [--json] [--smoke-desauto]
                     [--tmp-dir TMP_DIR]

Profile-aware install-health checks for autkit workflows.

options:
  -h, --help            show this help message and exit
  --profile {minimal,development}
                        capability profile to check (default: development when the installed
                        package carries its native helpers, minimal otherwise)
  --json                print the report as JSON
  --smoke-desauto       run the exact backend smoke test (default: presence check only)
  --tmp-dir TMP_DIR     scratch root for desauto smoke checks (default: system temp)
```
