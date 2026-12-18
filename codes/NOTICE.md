# Third-party code data

## codeDistancePYPI (`tanner/`, `circuits/`, `codetables_gf2/`, `codetables_qecc/`, `hyperbolic/`, `lifted_product/`, `bivariate_bicycle/`)

These families come from the `examples/` corpus of `m-webster/codeDistancePYPI`
at commit `a4afe9c09bbf5790da9ecc05b65c5b62343979ad` (2026-05-28):

<https://github.com/m-webster/codeDistancePYPI/tree/a4afe9c09bbf5790da9ecc05b65c5b62343979ad/examples>

- `tanner/`, `circuits/`: upstream matrices and Stim circuits under `codes/`
  layout names.
- `codetables_gf2/`, `codetables_qecc/`: the upstream `codeTables/GF2_*.txt` and
  `QECC_*.txt` tables, converted to one `.npz` container per family; each
  `meta.json` records the SHA-256 of the upstream text files.
- `hyperbolic/RG-3-*.txt.gz`: the upstream `hyperbolic_codes/` RG complex
  lists, gzip-compressed; `meta.json` records the SHA-256 of the uncompressed
  text.
- `hyperbolic/` (color and surface cases), `lifted_product/`,
  `bivariate_bicycle/`: CSS matrices built from the upstream RG complex lists
  (`examples/hyperbolic_codes/`) and parameter records
  (`examples/lifted_product.py`, `examples/bivariate_bicycle.py`) by the
  hyperbolic color and surface, quasi-cyclic lifted-product and bivariate
  bicycle (`H_X = [A|B]`, `H_Z = [B^T|A^T]`) constructions.

The upstream notice applies:

> MIT License
>
> Copyright (c) 2026 Mark Alan Webster, Abraham Jacob, Oscar Higgott
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Affine permutation (APM) codes (`affine_permutation/`)

Source: Kenta Kasai, "Breaking the Orthogonality Barrier in Quantum LDPC
Codes", *Quantum* 10, 2205 (2026), arXiv:2601.08824, and the parameter files
of its code catalogue
(<https://kasai.ict.eng.isct.ac.jp/kasai-code-catalog.html>, files under
`files/2601.08824_codes/`). Each case's `params.txt` is the upstream
parameter file named by its `upstream` field in `affine_permutation/meta.json` (in six
cases, one comment line that names a local decoder log keeps only the file
name); the `hx` and `hz` matrices are built from it by the
affine-permutation-matrix construction of the paper. The source states no license for these files;
they are redistributed here with this attribution, © Kenta Kasai.

## Stabilizer tables (`codetables/`)

The maintainers generated these matrices from M. Grassl's codetables.de tables.
The matrix hashes and Magma reference labels are in
`benchmarking/reference/magma_codetables/`.
