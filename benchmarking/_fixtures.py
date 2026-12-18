"""Standard textbook code matrices shared by benchmark scripts and benchmark tests."""

from __future__ import annotations

import numpy as np

from autkit.quantum.css_code import css_code, css_symplectic_rows


def _bits(text: str) -> np.ndarray:
    """Parse whitespace-separated 0/1 rows into an int8 matrix."""
    return np.array([[int(bit) for bit in row] for row in text.split()], dtype=np.int8)


def css_rows(code: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return `[X|Z]` stabilizer and logical rows of a CSS code dict."""
    return css_symplectic_rows(*css_code(code["hx"], code.get("lx"), code.get("hz"), code.get("lz")))


def _readonly(matrix: np.ndarray) -> np.ndarray:
    """Return a read-only view/array so module-level fixture constants cannot be mutated."""
    arr = np.asarray(matrix, dtype=np.int8)
    arr.flags.writeable = False
    return arr


CODE_422: dict[str, np.ndarray] = {
    "hx": _readonly(np.ones((1, 4), dtype=np.int8)),
    "lx": _readonly(np.asarray([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=np.int8)),
}

SURFACE_13: dict[str, np.ndarray] = {
    "hx": _readonly(_bits("1101000000000 0110100000000 0001011010000 0000101101000 0000000010110 0000000001011")),
    "hz": _readonly(_bits("1001010000000 0101101000000 0010100100000 0000010010100 0000001011010 0000000101001")),
    "lx": _readonly(_bits("1000010000100")),
    "lz": _readonly(_bits("0000000000111")),
}


def rotated_surface(d: int) -> dict[str, np.ndarray]:
    """Return the rotated surface code of distance `d` on a `d x d` grid."""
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
    return {
        "hx": np.asarray(rows["X"], dtype=np.int8).reshape(-1, d * d),
        "hz": np.asarray(rows["Z"], dtype=np.int8).reshape(-1, d * d),
    }


def _split_symp(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """Return split CSS checks in binary `[X | Z]` symplectic form."""
    n = int(hx.shape[1])
    symplectic = np.zeros((int(hx.shape[0]) + int(hz.shape[0]), 2 * n), dtype=np.int8)
    symplectic[: hx.shape[0], :n] = hx
    symplectic[hx.shape[0] :, n:] = hz
    return symplectic


def pauli_rows(*words: str) -> np.ndarray:
    """Return `[X|Z]` rows of Pauli strings such as `"XZZXI"`."""
    if not words:
        raise ValueError("pauli_rows requires at least one Pauli string")
    n = len(words[0])
    rows = np.zeros((len(words), 2 * n), dtype=np.int8)
    for i, word in enumerate(words):
        if len(word) != n:
            raise ValueError(f"Pauli word {i} has length {len(word)}, expected {n}")
        for q, letter in enumerate(word):
            if letter not in "IXYZ":
                raise ValueError(f"invalid Pauli character {letter!r}")
            rows[i, q] = letter in "XY"
            rows[i, n + q] = letter in "ZY"
    return rows


FIVE_QUBIT_PAULIS = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")


def _five_qubit_code() -> np.ndarray:
    """Return the perfect `[[5,1,3]]` code in binary symplectic form."""
    return pauli_rows(*FIVE_QUBIT_PAULIS)


def hamming_parity(r: int = 3) -> np.ndarray:
    """Return columns equal to the nonzero vectors of `GF(2)^r`."""
    columns = [[(value >> bit) & 1 for bit in range(r)] for value in range(1, 1 << r)]
    return np.asarray(columns, dtype=np.int8).T


def steane() -> tuple[np.ndarray, np.ndarray]:
    """Return the `[[7,1,3]]` Steane CSS check matrices."""
    checks = hamming_parity(3)[::-1].copy()
    return checks, checks.copy()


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


__all__ = [
    "CODE_422",
    "FIVE_QUBIT_PAULIS",
    "SURFACE_13",
    "_five_qubit_code",
    "_split_symp",
    "css_rows",
    "hamming_parity",
    "pauli_rows",
    "rotated_surface",
    "steane",
    "toric",
]
