# Examples

Run each script from the repository root after installing AutKit, for example
`python examples/quickstart.py`. They read small codes from [`codes/`](../codes/README.md)
and check their own results, so a script that finishes ran correctly.

| Example | Shows |
| --- | --- |
| [`quickstart.py`](quickstart.py) | Automorphisms, gates, gate membership and low-weight codewords on small codes. |
| [`my_classical_code.py`](my_classical_code.py) | Paste your own binary matrix and print its automorphism group. |
| [`classical_automorphisms.py`](classical_automorphisms.py) | Hamming, Golay and a code-table code; the three exact backends (four modes, including `desauto` code and matrix) on one code. |
| [`quantum_automorphisms.py`](quantum_automorphisms.py) | CSS and non-CSS codes, check-row symmetries, direct sums, embedded actions, larger codes. |
| [`low_weight_codewords.py`](low_weight_codewords.py) | Stern and random-GE searches, and reusing found rows through a `.cw.npz` store. |
| [`all_gates.py`](all_gates.py) | Every gate family of a CSS code: automorphisms, fold gates and diagonal gates up to T/CCZ; `--code` for your own code, `--out` saves physical/logical circuit pairs. |
| [`gates_and_membership.py`](gates_and_membership.py) | Test any target gates against the gates a code has: `python examples/gates_and_membership.py --code <dir> H_0 "CNOT_(0,1)"`. |
| [`apm_fold_gates.py`](apm_fold_gates.py) | Fold gates of all 13 affine-permutation codes: which have them and which do not; `--out` saves the circuits. |
| [`code_isomorphism.py`](code_isomorphism.py) | Permutation equivalence of classical codes; local-Clifford equivalence of stabilizer codes. |
| [`detector_error_models.py`](detector_error_models.py) | Automorphisms of a detector error model, and isomorphism of two (needs `stim`). |
| [`low_weight_detectors.py`](low_weight_detectors.py) | Recover low-weight surface-code detectors from raw measurements (needs `stim`). |
| [`surface_code_stimflow.py`](surface_code_stimflow.py) | Turn surface-code automorphism and fold gates into verified StimFlow chunks (needs `stimflow`). |
| [`cli_walkthrough.sh`](cli_walkthrough.sh) | The `autkit` command line on corpus codes. |
| [`getting_started.ipynb`](getting_started.ipynb) | The same ground as an interactive notebook. |

`tests/examples/test_examples.py` runs every script.
