#!/usr/bin/env python3

"""Shared code-matrix fixtures and independent algebra oracles for tests.

These helpers use independent algebra so expected results do not reuse the
production implementation under test.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from pathlib import Path

import numpy as np

from autkit.matrix_io import load_code
from autkit.quantum.css_code import css_code, css_symplectic_rows
from autkit.quantum.qpcm_constraints import _validate_and_project_qpcm_permutation

# ---------------------------------------------------------------------------
# Fixture codes, each built from its definition (corpus codes via `corpus`).
# ---------------------------------------------------------------------------

CODES = Path(__file__).resolve().parent / "data" / "codes"
"""Reduced code-table containers (subsets of the ``codes/`` families of the same name)."""
REPO_CODES = Path(__file__).resolve().parents[1] / "codes"
"""The ``codes/`` corpus of the source checkout, which the tests run from."""
REDUCED_FAMILIES = frozenset({"codetables", "codetables_gf2", "codetables_qecc"})
"""The families read from the reduced containers under ``CODES``."""


@functools.cache
def _read_case(path: Path) -> dict[str, object]:
    """Every case is read from disk once per test session."""
    return dict(load_code(path))


def _fresh(code: dict[str, object]) -> dict[str, object]:
    """A copy a test may modify without changing what later tests read."""
    return {role: value.copy() if isinstance(value, np.ndarray) else value for role, value in code.items()}


def corpus(name: str) -> dict[str, object]:
    """One case ``"<family>/<case>"``, read with :func:`autkit.load_code`.

    Code-table cases come from the reduced containers under ``CODES``; every
    other case is read from the checkout's ``codes/``.
    """
    root = CODES if name.split("/", 1)[0] in REDUCED_FAMILIES else REPO_CODES
    return _fresh(_read_case(root / name))


def repo_case(name: str) -> Path:
    """Path of a large case ``"<family>/<case>"`` of the checkout corpus; skips when it is absent."""
    import pytest

    path = REPO_CODES / name
    if not path.exists() and not (path.parent / "meta.json").is_file():
        pytest.skip(f"the {name} corpus case is only in a source checkout")
    return path


def repo_code(name: str) -> dict[str, object]:
    """The matrices of a checkout corpus case ``"<family>/<case>"`` by role (``g``, ``h``, ``hx``, ``hz``, ``s``...)."""
    return _fresh(_read_case(repo_case(name)))


def golay24() -> np.ndarray:
    """Generator rows of the extended Golay ``[24,12,8]`` code."""
    g = np.array([1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1], dtype=np.int8)
    rows = np.zeros((12, 23), dtype=np.int8)
    for shift in range(12):
        rows[shift, shift : shift + 12] = g
    return np.hstack([rows, rows.sum(axis=1, keepdims=True) % 2]).astype(np.int8)


def direct_sum(*blocks: np.ndarray) -> np.ndarray:
    """Block-diagonal matrix of ``blocks`` (the direct sum of their codes)."""
    rows = sum(int(block.shape[0]) for block in blocks)
    cols = sum(int(block.shape[1]) for block in blocks)
    out = np.zeros((rows, cols), dtype=np.int8)
    r = c = 0
    for block in blocks:
        out[r : r + block.shape[0], c : c + block.shape[1]] = block
        r, c = r + block.shape[0], c + block.shape[1]
    return out


def matrix_text(matrix: np.ndarray) -> str:
    """The 0/1 rows of ``matrix`` as matrix text, one row per line."""
    return "\n".join("".join(str(int(bit) & 1) for bit in row) for row in np.atleast_2d(np.asarray(matrix)))


def code_text(code: dict[str, np.ndarray]) -> dict[str, str]:
    """A code dict with every matrix as matrix text, for the report engines that take text or paths."""
    return {role: matrix_text(matrix) for role, matrix in code.items()}


def _bits(text: str) -> np.ndarray:
    """Parse whitespace-separated 0/1 rows."""
    return np.array([[int(bit) for bit in row] for row in text.split()], dtype=np.int8)


def css_rows(code: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``[X|Z]`` stabilizer and logical rows of a CSS code dict (missing ``hz``/``lz`` derived)."""
    return css_symplectic_rows(*css_code(code["hx"], code.get("lx"), code.get("hz"), code.get("lz")))


def _single_x_check(lx: np.ndarray) -> dict[str, np.ndarray]:
    """The code with the all-ones X check and logical X rows ``lx`` (Z checks and logical Z derived)."""
    lx = np.asarray(lx, dtype=np.int8)
    return {"hx": np.ones((1, lx.shape[1]), dtype=np.int8), "lx": lx}


def _even_plus_rm13(even: int) -> dict[str, np.ndarray]:
    """``[[even+8, even+2, 2]]`` with the all-ones X check."""
    lx = np.zeros((even + 2, even + 8), dtype=np.int8)
    for row, qubit in enumerate(range(1, even - 1)):
        lx[row, [qubit, even - 1]] = 1
    coordinates = (np.arange(8)[None, :] >> np.arange(3)[:, None]) & 1
    lx[even - 2, even:] = 1 ^ (coordinates.sum(axis=0) % 2)
    lx[even - 1 :, even:] = coordinates
    return _single_x_check(lx)


# [[4,2,2]]: logical X operators on qubits {1,3} and {2,3}.
CODE_422 = _single_x_check([[0, 1, 0, 1], [0, 0, 1, 1]])
CODE_422_TEXT = code_text(CODE_422)

# [[13,1,3]] planar surface code (rows of three and two qubits) with its weight-3 logical pair.
SURFACE_13 = {
    "hx": _bits("1101000000000 0110100000000 0001011010000 0000101101000 0000000010110 0000000001011"),
    "hz": _bits("1001010000000 0101101000000 0010100100000 0000010010100 0000001011010 0000000101001"),
    "lx": _bits("1000010000100"),
    "lz": _bits("0000000000111"),
}
SURFACE_13_TEXT = code_text(SURFACE_13)


def rotated_surface(d: int) -> dict[str, np.ndarray]:
    """The rotated surface code of distance `d` on a `d x d` grid, as in the StimFlow README example."""
    index = {complex(x, y): x * d + y for x in range(d) for y in range(d)}
    rows: dict[str, list[np.ndarray]] = {"X": [], "Z": []}
    for x in range(-1, d):
        for y in range(-1, d):
            basis = "XZ"[(x + y) % 2]
            if (basis == "X" and x in (-1, d - 1)) or (basis == "Z" and y in (-1, d - 1)):
                continue
            row = np.zeros(d * d, dtype=np.int8)
            row[[index[q] for q in (complex(x, y) + o for o in (0, 1, 1j, 1 + 1j)) if q in index]] = 1
            rows[basis].append(row)
    return {"hx": np.asarray(rows["X"]), "hz": np.asarray(rows["Z"])}


CODE_16_10_2 = _even_plus_rm13(8)
CODE_16_10_2_TEXT = code_text(CODE_16_10_2)
CODE_24_18_2 = _even_plus_rm13(16)


def validate_qpcm_permutation(permutation: object, n_qubits: int | None = None) -> np.ndarray:
    """Return a validated 0-based tripled-QPCM permutation (raises on a non-triple map)."""
    return _validate_and_project_qpcm_permutation(permutation, n_qubits)[0]


def _split_symp(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """Return split CSS checks in binary ``[X | Z]`` symplectic form."""
    n = int(hx.shape[1])
    symplectic = np.zeros((int(hx.shape[0]) + int(hz.shape[0]), 2 * n), dtype=np.int8)
    symplectic[: hx.shape[0], :n] = hx
    symplectic[hx.shape[0] :, n:] = hz
    return symplectic


def _tripled(symplectic: np.ndarray) -> np.ndarray:
    """Lift binary ``[X | Z]`` rows to ``[X | Z | X+Z]`` form."""
    n = int(symplectic.shape[1]) // 2
    return np.hstack([symplectic, symplectic[:, :n] ^ symplectic[:, n:]]).astype(np.int8)


def _gf2_rank(matrix: np.ndarray, *, cols: int | None = None) -> int:
    """Return GF(2) rank using the suite's independent dense oracle."""
    source = np.atleast_2d(np.asarray(matrix, dtype=np.int8))
    if cols is not None and int(source.shape[1]) != int(cols):
        raise AssertionError(f"GF(2) oracle expected {cols} columns, got {source.shape[1]}")
    return int(_gf2_basis(source).shape[0])


def _gf2_basis(matrix: np.ndarray) -> np.ndarray:
    """Return an independent dense RREF basis over GF(2)."""
    work = (np.atleast_2d(np.asarray(matrix, dtype=np.uint8)) & 1).copy()
    rank = 0
    for col in range(work.shape[1]):
        candidates = np.flatnonzero(work[rank:, col])
        if candidates.size == 0:
            continue
        pivot = rank + int(candidates[0])
        work[[rank, pivot]] = work[[pivot, rank]]
        elimination_rows = np.flatnonzero(work[:, col])
        elimination_rows = elimination_rows[elimination_rows != rank]
        work[elimination_rows] ^= work[rank]
        rank += 1
        if rank == work.shape[0]:
            break
    return work[:rank].astype(np.int8, copy=False)


def permutation_preserves_rowspace(rows: np.ndarray, permutation: object) -> bool:
    """Whether moving column ``j`` to ``permutation[j]`` maps the GF(2) rowspace of ``rows`` onto itself.

    Uses the independent basis: the permuted rows span the same space exactly
    when stacking them under ``rows`` leaves the rank unchanged.
    """
    source = np.asarray(rows, dtype=np.int8).reshape(-1, np.asarray(rows).shape[-1]) & 1
    permuted = np.zeros_like(source)
    permuted[:, np.asarray(permutation, dtype=np.int64)] = source
    return _gf2_rank(np.vstack([source, permuted])) == _gf2_rank(source)


def _assert_rows_reduce_to_zero(generator: np.ndarray, emitted: np.ndarray) -> None:
    """Check rowspace membership using the independent test RREF oracle."""
    basis = _gf2_basis(generator).astype(np.uint8, copy=False)
    remainder = (np.atleast_2d(np.asarray(emitted, dtype=np.uint8)) & 1).copy()
    remainder = remainder[np.any(remainder, axis=1)]
    for row in basis:
        pivot = int(np.flatnonzero(row)[0])
        hits = np.flatnonzero(remainder[:, pivot])
        remainder[hits] ^= row
    assert not np.any(remainder)


def _rowspace(matrix: np.ndarray) -> np.ndarray:
    """Enumerate a small matrix rowspace using the independent test basis."""
    source = np.atleast_2d(np.asarray(matrix, dtype=np.int8) & 1)
    basis = _gf2_basis(source)
    words = np.zeros((1 << int(basis.shape[0]), int(source.shape[1])), dtype=np.int8)
    for basis_index in range(int(basis.shape[0])):
        half = 1 << basis_index
        words[half : 2 * half] = words[:half] ^ basis[int(basis.shape[0]) - 1 - basis_index]
    return words


def completed_class_store(path: Path, matrix: np.ndarray, weights: list[int]) -> Path:
    """Write the complete weight classes `weights` of rowspace(matrix) as a store certified complete."""
    from autkit.quantum.codeword_store import save_low_weight_codewords

    words = _rowspace(matrix)
    rows = words[np.isin(words.sum(axis=1), weights)].astype(np.int8)
    spans = _gf2_rank(rows) == _gf2_rank(matrix) if rows.size else _gf2_rank(matrix) == 0
    payload = {
        "completion_exact": True,
        "desauto_invariant_metric": "hamming",
        "desauto_invariant_rows_complete": True,
        "desauto_invariant_rows_scope": "completed_hamming_weight_classes",
        "desauto_invariant_rows_span_input_rank": bool(spans),
    }
    save_low_weight_codewords(path, rows, storage="packed", payload=payload)
    return path


def _row_set(rows: np.ndarray) -> set[bytes]:
    """Return the order-independent set of unique binary row encodings."""
    matrix = np.atleast_2d(np.asarray(rows, dtype=np.int8) & 1)
    if matrix.size == 0:
        return set()
    return {row.tobytes() for row in np.unique(matrix, axis=0)}


def import_stim():
    """The `stim` module, skipping the test when it is not installed."""
    import pytest

    return pytest.importorskip("stim")


_AXIS_COEFFICIENTS = np.array(
    [
        (1, 0, 0, 1),
        (0, 1, 1, 0),
        (1, 0, 1, 1),
        (1, 1, 0, 1),
        (0, 1, 1, 1),
        (1, 1, 1, 0),
    ],
    dtype=np.int8,
)


def _axis_apply_oracle(rows: np.ndarray, map_ids: np.ndarray) -> np.ndarray:
    """Apply per-qubit GL(2,2) maps without using production helpers."""
    symplectic = np.asarray(rows, dtype=np.int8) & 1
    n = int(symplectic.shape[1]) // 2
    ids = np.asarray(map_ids, dtype=np.uint8).reshape(-1)
    if ids.shape != (n,):
        raise AssertionError(f"axis-map oracle expected {n} map IDs, got {ids.shape}")
    coefficients = _AXIS_COEFFICIENTS[ids]
    x, z = symplectic[:, :n], symplectic[:, n:]
    mapped_x = (x & coefficients[:, 0]) ^ (z & coefficients[:, 1])
    mapped_z = (x & coefficients[:, 2]) ^ (z & coefficients[:, 3])
    return np.hstack([mapped_x, mapped_z]).astype(np.int8)


def _global_pauli_classes(hx: np.ndarray, hz: np.ndarray) -> dict[int, set[bytes]]:
    """Enumerate ``S_X x S_Z`` and bucket nonzero rows by Pauli support."""
    classes: dict[int, set[bytes]] = {}
    for x in _rowspace(hx):
        for z in _rowspace(hz):
            weight = int(np.count_nonzero(x.astype(bool) | z.astype(bool)))
            if not weight:
                continue
            row = np.ascontiguousarray(np.hstack([x, z]), dtype=np.int8)
            classes.setdefault(weight, set()).add(row.tobytes())
    return classes


def _block_perm(n: int, order: list[int] | tuple[int, ...]) -> np.ndarray:
    """Return the image permutation induced by reordering equal-size blocks."""
    parts = [np.arange(index * n, (index + 1) * n, dtype=np.int64) for index in range(len(order))]
    return np.concatenate([parts[index] for index in order]).astype(np.int64, copy=False)


def permutation_group_elements(generators, degree: int) -> set[tuple[int, ...]]:
    """Return every element of the permutation group the image lists ``generators`` generate."""
    moves = [tuple(int(point) for point in generator) for generator in generators]
    seen = {tuple(range(degree))}
    frontier = list(seen)
    while frontier:
        element = frontier.pop()
        for move in moves:
            product = tuple(move[point] for point in element)
            if product not in seen:
                seen.add(product)
                frontier.append(product)
    return seen


def _random_binary_matrix(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Return a dense random binary matrix with stable int8 dtype."""
    return rng.integers(0, 2, size=(rows, cols)).astype(np.int8)


def _canonical_rows(M: np.ndarray) -> np.ndarray:
    A = (np.asarray(M, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if A.size == 0:
        return A
    keys = np.ascontiguousarray(A).view(np.dtype((np.void, A.dtype.itemsize * A.shape[1])))
    idx = np.argsort(keys.ravel())
    return A[idx]


def pauli_rows(*words: str) -> np.ndarray:
    """`[X|Z]` rows of Pauli words such as `"XZZXI"`."""
    n = len(words[0])
    rows = np.zeros((len(words), 2 * n), dtype=np.int8)
    for i, word in enumerate(words):
        for q, letter in enumerate(word):
            rows[i, q] = letter in "XY"
            rows[i, n + q] = letter in "ZY"
    return rows


FIVE_QUBIT_PAULIS = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")


def _five_qubit_code() -> np.ndarray:
    """Return the perfect [[5,1,3]] code in binary symplectic form."""
    return pauli_rows(*FIVE_QUBIT_PAULIS)


def configuration_values(
    function: Callable[..., object],
    matrix: np.ndarray,
    **kwargs: object,
) -> dict[str, object]:
    """Bind one call of ``function`` with its defaults applied, as the configuration stage receives them.

    A prepared code is handed to the stage separately, so it is not among the values.
    """
    bound = inspect.signature(function).bind(matrix, **kwargs)
    bound.apply_defaults()
    values = dict(bound.arguments)
    values.pop("prepared_code", None)
    return values


def _qgpu(label: str) -> tuple[np.ndarray, np.ndarray]:
    """One QGPU CSS check pair of the corpus by its ``"n_k_d"`` label, e.g. ``"24_8_3"``."""
    n, k, d = label.split("_")
    code = corpus(f"qgpu/n{n}_k{k}_d{d}")
    return code["hx"], code["hz"]


def _shift(l_size: int, m_size: int, dx: int = 0, dy: int = 0) -> np.ndarray:
    """Permutation matrix of the periodic shift ``(x, y) -> (x + dx, y + dy)`` on an ``l x m`` grid."""
    x, y = np.divmod(np.arange(l_size * m_size), m_size)
    out = np.zeros((l_size * m_size, l_size * m_size), dtype=np.int8)
    out[((x + dx) % l_size) * m_size + (y + dy) % m_size, np.arange(l_size * m_size)] = 1
    return out


def _bb(l_size: int, m_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Bivariate-bicycle checks with ``A = x^3 + y + y^2`` and ``B = y^3 + x + x^2``."""
    a = (_shift(l_size, m_size, dx=3) + _shift(l_size, m_size, dy=1) + _shift(l_size, m_size, dy=2)) % 2
    b = (_shift(l_size, m_size, dy=3) + _shift(l_size, m_size, dx=1) + _shift(l_size, m_size, dx=2)) % 2
    return np.hstack((a, b)).astype(np.int8), np.hstack((b.T, a.T)).astype(np.int8)


def polar(m: int) -> tuple[np.ndarray, np.ndarray]:
    """The exponent-two polar code ``[[2^m, 2^m - m - 1, 1]]``: one X check on qubit 0, the labels as Z checks."""
    hx = np.zeros((1, 1 << m), dtype=np.int8)
    hx[0, 0] = 1
    return hx, ((np.arange(1 << m)[None, :] >> np.arange(m)[:, None]) & 1).astype(np.int8)


def hamming_parity(r: int = 3) -> np.ndarray:
    """Return columns equal to the nonzero vectors of ``GF(2)^r``."""
    columns = [[(value >> bit) & 1 for bit in range(r)] for value in range(1, 1 << r)]
    return np.asarray(columns, dtype=np.int8).T


def hamming_generator(r: int = 3) -> np.ndarray:
    """Systematic generator ``[I | P]`` of the ``[2^r-1, 2^r-1-r, 3]`` Hamming code."""
    labels = [value for value in range(1, 1 << r) if value & (value - 1)]
    parity = [[(value >> bit) & 1 for bit in reversed(range(r))] for value in labels]
    return np.hstack([np.eye(len(labels), dtype=np.int8), np.asarray(parity, dtype=np.int8)])


def steane() -> tuple[np.ndarray, np.ndarray]:
    """Return the ``[[7,1,3]]`` CSS checks: the Hamming parity checks, most significant bit first, on both sides."""
    checks = hamming_parity(3)[::-1].copy()
    return checks, checks.copy()


# The transversal logical X (and Z) of the Steane code.
STEANE_LX = np.ones((1, 7), dtype=np.int8)


def shor() -> tuple[np.ndarray, np.ndarray]:
    """Return the ``[[9,1,3]]`` Shor CSS checks."""
    z_checks = np.zeros((6, 9), dtype=np.int8)
    for block in range(3):
        z_checks[2 * block, 3 * block : 3 * block + 2] = 1
        z_checks[2 * block + 1, 3 * block + 1 : 3 * block + 3] = 1
    x_checks = np.asarray(
        [
            [1, 1, 1, 1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 1, 1, 1],
        ],
        dtype=np.int8,
    )
    return x_checks, z_checks


def toric(length: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return periodic square-lattice toric-code checks."""
    size = int(length)
    n = 2 * size * size

    def edge(kind: int, x: int, y: int) -> int:
        return kind * size * size + (x % size) * size + (y % size)

    x_rows: list[np.ndarray] = []
    z_rows: list[np.ndarray] = []
    for x in range(size):
        for y in range(size):
            star = np.zeros(n, dtype=np.int8)
            star[[edge(0, x, y), edge(0, x - 1, y), edge(1, x, y), edge(1, x, y - 1)]] = 1
            x_rows.append(star)
            plaquette = np.zeros(n, dtype=np.int8)
            plaquette[[edge(0, x, y), edge(0, x, y + 1), edge(1, x, y), edge(1, x + 1, y)]] = 1
            z_rows.append(plaquette)
    return np.asarray(x_rows, dtype=np.int8), np.asarray(z_rows, dtype=np.int8)


# Stim helpers for signed Pauli checks (fold and logical-group tests).
_STIM_GATES = {g: g.upper() for g in ("s", "h", "x", "y", "z", "cz", "cx", "swap", "sqrt_x", "sqrt_y", "xcx", "ycy")}
_STIM_GATES.update(sdg="S_DAG", cnot="CX", sqrt_x_dag="SQRT_X_DAG", sqrt_y_dag="SQRT_Y_DAG")


def _circuit(stim, ops, n_qubits: int):
    circuit = stim.Circuit()
    for op in ops:
        gate = str(op[0]).lower()
        if gate not in _STIM_GATES:
            raise ValueError(f"unmapped gate {op!r}")
        circuit.append(_STIM_GATES[gate], [int(v) for v in op[1:]])
    circuit.append("I", [n_qubits - 1])  # pad to exactly n_qubits
    return circuit


def _pauli(stim, row, n_qubits: int):
    row = np.asarray(row, dtype=np.int64).reshape(-1)
    return stim.PauliString.from_numpy(xs=row[:n_qubits].astype(bool), zs=row[n_qubits:].astype(bool))


def _gf2_solve_coefficients(rows: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Return coefficients ``c`` with ``c @ rows == target`` over GF(2), or None."""
    a = np.asarray(rows, dtype=np.int64) % 2
    b = np.asarray(target, dtype=np.int64) % 2
    m, width = a.shape
    aug = np.concatenate([a.T, b.reshape(-1, 1)], axis=1) % 2
    pivots: list[int] = []
    r = 0
    for col in range(m):
        hits = [i for i in range(r, width) if aug[i, col]]
        if not hits:
            continue
        aug[[r, hits[0]]] = aug[[hits[0], r]]
        for i in range(width):
            if i != r and aug[i, col]:
                aug[i] ^= aug[r]
        pivots.append(col)
        r += 1
    if np.any(aug[r:, -1]):
        return None
    coeff = np.zeros(m, dtype=np.int64)
    for i, col in enumerate(pivots):
        coeff[col] = aug[i, -1]
    return coeff


def _signed_member(stim, pauli, generators) -> bool | None:
    """True/False when ``pauli`` is/isn't the signed product of ``generators``; None when not even unsigned."""
    n_qubits = len(pauli)
    xs, zs = pauli.to_numpy()
    target = np.concatenate([xs.astype(np.int64), zs.astype(np.int64)])
    rows = []
    for g in generators:
        gx, gz = g.to_numpy()
        rows.append(np.concatenate([gx.astype(np.int64), gz.astype(np.int64)]))
    coeff = _gf2_solve_coefficients(np.asarray(rows), target)
    if coeff is None:
        return None
    product = stim.PauliString(n_qubits)
    for j, cj in enumerate(coeff):
        if cj:
            product = product * generators[j]
    return bool(product == pauli)
