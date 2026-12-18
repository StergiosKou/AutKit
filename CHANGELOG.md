# Changelog

## 0.1.1

- Dense nauty (`backend="nauty"`) in the macOS ARM64 wheels uses hardware
  popcount and runs about three times faster on large codes.
- Clearer messages when a call reaches `timeout_sec` and when a native
  extension is out of date.
- The affine-permutation reference table records the default call certifying
  all 13 codes as the full two-block group, the largest (`n = 9,216`) included.
- Benchmark drivers compare orders only over repeats whose codeword search
  finished within its budget.

## 0.1.0

First release.

- Automorphism groups of binary linear codes and of quantum stabilizer codes
  (CSS and general), with certified exact orders, through Leon's `desauto`,
  nauty and Traces.
- Low-weight codeword search: random Gaussian elimination, Stern, and certified
  Brouwer–Zimmermann enumeration.
- Code isomorphism for classical and quantum codes and for detector error models.
- Logical gates of stabilizer codes: SWAP-transversal, fold, transversal-Clifford
  and diagonal gates at any Clifford-hierarchy level, with two-block CX and
  depth-one layers on request, saved as physical/logical circuit pairs (QASM,
  Stim, text, JSON) or returned as Qiskit circuits.
- Logical Clifford groups: exact orders and membership with verified words.
- C++17 kernels with run-time SIMD dispatch (AVX-512, AVX2, NEON) and OpenMP.
- Wheels for Linux (x86-64, ARM64) and macOS (ARM64, Intel) on CPython 3.10–3.15.
