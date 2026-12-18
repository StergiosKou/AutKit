"""Build parity embeddings of CSS and general stabilizer codes.

Dense constructions add one qubit per parity row.
Complete all-pairs searches can use a compact vertex representation.
"""

from __future__ import annotations

import hashlib
import itertools
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._hashing import packed_bits_sha256
from .._linalg.gf2_matmul import gf2_matmul
from ..matrix_io import _resolve_binary_matrix_input
from .all_pairs_embedding import AllPairsEmbedding
from .css_code import css_code

# Default byte budget for one embedded-code dense O(m^2) allocation (the `m x
# m` identity block). Override with the `max_embedded_bytes` keyword argument.
_DEFAULT_EMBEDDED_MAX_BYTES = 2_000_000_000
_BYTES_PER_GIB = 1024.0**3


def pair_embedding_matrix(n_qubits: int, pairs: Iterable[Sequence[int]]) -> np.ndarray:
    """Return a weight-two embedding matrix from explicit undirected pairs.

    Endpoints are zero-based. Self-pairs, out-of-range endpoints, and duplicate
    undirected pairs are rejected so the result is a faithful Sayginel
    two-qubit-connectivity matrix.
    """
    n = int(n_qubits)
    if n <= 0:
        raise ValueError("n_qubits must be positive")
    normalized: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for index, raw in enumerate(pairs):
        values = list(raw)
        if len(values) != 2:
            raise ValueError(f"pair {index} must contain exactly two endpoints")
        a, b = int(values[0]), int(values[1])
        if a == b:
            raise ValueError(f"pair {index} is a self-pair on qubit {a}")
        if min(a, b) < 0 or max(a, b) >= n:
            raise ValueError(f"pair {index} endpoint out of range for n_qubits={n}: {(a, b)}")
        key = (min(a, b), max(a, b))
        if key in seen:
            raise ValueError(f"duplicate undirected pair {key}")
        seen.add(key)
        normalized.append(key)
    rows = np.zeros((len(normalized), n), dtype=np.int8)
    for row, (a, b) in enumerate(normalized):
        rows[row, a] = 1
        rows[row, b] = 1
    return rows


def _binary_block_diag(mat: np.ndarray) -> np.ndarray:
    """Return a two-copy binary block diagonal matrix."""
    arr = (np.asarray(mat, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if arr.ndim != 2:
        raise ValueError("matrix must be 2D")
    zeros = np.zeros_like(arr)
    return np.block([[arr, zeros], [zeros, arr]]).astype(np.int8, copy=False)


def _read_embedding_matrix(value: object, *, label: str) -> np.ndarray:
    """Read an embedding matrix without silently reducing non-binary values."""
    raw: np.ndarray | None = None
    if isinstance(value, (np.ndarray, list, tuple)):
        raw = np.asarray(value)
    elif isinstance(value, (str, os.PathLike)):
        path = Path(value).expanduser()
        try:
            is_npy_file = "\n" not in str(value) and "\r" not in str(value) and path.is_file()
        except OSError:
            is_npy_file = False
        if is_npy_file and path.suffix.lower() == ".npy":
            raw = np.asarray(np.load(path, allow_pickle=False))
    if raw is None:
        raw = np.asarray(_resolve_binary_matrix_input(value))
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.ndim != 2:
        raise ValueError(f"{label} embedding must be a 2D binary matrix")
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError(f"{label} embedding must contain only binary 0/1 values")
    return raw.astype(np.int8, copy=False)


def build_embedding_matrix(
    n_qubits: int,
    *,
    embedding: str = "all_weight_2",
    custom_embedding: object | None = None,
    max_embedded_qubits: int | None = None,
) -> np.ndarray:
    """Build parity rows for an embedded-code construction.

    Args:
        n_qubits: Source qubit count.
        embedding: "all_weight_2", "pair_columns", "all_columns",
            "two_code_blocks", "two_copy_blocks" or "custom".
        custom_embedding: Binary parity matrix for custom or pair_columns.
        max_embedded_qubits: Keep the first K parity rows; all_weight_2 generates
            only those pairs lazily. Dense embedding later needs quadratic
            identity-block storage in the number of added rows.

    Returns:
        A binary matrix with one row per added parity qubit.
        two_code_blocks has n_qubits/2 rows pairing (i,i+n_qubits/2).
        two_copy_blocks has width 2*n_qubits and pairs (i,n_qubits+i);
        the spec's duplicate_source flag requests the two diagonal code copies.
    """
    n = int(n_qubits)
    if n <= 0:
        raise ValueError("n_qubits must be positive")
    cap = None if max_embedded_qubits is None else max(0, int(max_embedded_qubits))
    mode = str(embedding)
    if mode == "all_weight_2":
        if cap is not None and cap < (n * (n - 1)) // 2:
            # Generate only the first `cap` upper-triangular pairs lazily so the
            # full C(n,2) triangle stays unallocated.
            pairs = list(itertools.islice(itertools.combinations(range(n), 2), cap))
            rows = np.zeros((len(pairs), n), dtype=np.int8)
            for r, (a, b) in enumerate(pairs):
                rows[r, a] = 1
                rows[r, b] = 1
            return rows
        col_a, col_b = np.triu_indices(n, k=1)
        rows = np.zeros((len(col_a), n), dtype=np.int8)
        row_ix = np.arange(len(col_a), dtype=np.int64)
        rows[row_ix, col_a] = 1
        rows[row_ix, col_b] = 1
        return _cap_rows(rows, cap)
    if mode == "all_columns":
        return _cap_rows(np.eye(n, dtype=np.int8), cap)
    if mode == "pair_columns":
        if custom_embedding is None:
            raise ValueError("pair_columns embedding requires custom_embedding")
        rows = _read_embedding_matrix(custom_embedding, label="pair_columns")
        if rows.shape[1] != n:
            raise ValueError(f"pair_columns embedding width mismatch: expected {n} columns, got {rows.shape[1]}")
        rows = np.asarray(rows, dtype=np.int8)
        weights = np.asarray(np.sum(rows, axis=1, dtype=np.int64), dtype=np.int64)
        bad = np.flatnonzero(weights != 2)
        if bad.size:
            first_bad = int(bad[0])
            raise ValueError(
                "pair_columns embedding requires every row to have weight 2; "
                f"row {first_bad} has weight {int(weights[first_bad])}"
            )
        packed = np.packbits(rows, axis=1, bitorder="little")
        if len({bytes(row) for row in packed}) != int(rows.shape[0]):
            raise ValueError("pair_columns embedding contains duplicate pair rows")
        return _cap_rows(rows, cap)
    if mode == "two_code_blocks":
        if (n % 2) != 0:
            raise ValueError("two_code_blocks embedding requires an even number of supplied qubits")
        half = n // 2
        rows = np.zeros((half, n), dtype=np.int8)
        row_ix = np.arange(half, dtype=np.int64)
        rows[row_ix, row_ix] = 1
        rows[row_ix, row_ix + half] = 1
        return _cap_rows(rows, cap)
    if mode == "two_copy_blocks":
        rows = np.zeros((n, 2 * n), dtype=np.int8)
        row_ix = np.arange(n, dtype=np.int64)
        rows[row_ix, row_ix] = 1
        rows[row_ix, row_ix + n] = 1
        return _cap_rows(rows, cap)
    if mode == "custom":
        if custom_embedding is None:
            raise ValueError("custom embedding requires custom_embedding")
        rows = _read_embedding_matrix(custom_embedding, label="custom")
        if rows.shape[1] != n:
            raise ValueError(f"custom embedding width mismatch: expected {n} columns, got {rows.shape[1]}")
        return _cap_rows(np.asarray(rows, dtype=np.int8), cap)
    raise ValueError(
        f"unknown embedding {embedding!r}; choose one of: all_weight_2, all_columns, pair_columns, "
        "two_code_blocks, two_copy_blocks, custom"
    )


def _cap_rows(rows: np.ndarray, cap: int | None) -> np.ndarray:
    """Truncate `rows` to the first `cap` rows when a cap is set."""
    if cap is None or cap >= int(rows.shape[0]):
        return rows
    return np.ascontiguousarray(rows[:cap])


def stabilizer_support_embedding_matrix(
    stabilizers: np.ndarray,
    *,
    max_embedded_qubits: int | None = None,
) -> np.ndarray:
    """Return a bounded `all_weight_2`-style embedding matrix from stabilizer supports.

    Add one embedded qubit per *de-duplicated* weight-2 pair that co-occurs in
    some stabilizer-generator support (the full construction uses all
    `C(n,2)` qubit pairs). For a low-density code with row weight
    `w` and `r` rows this is at most `C(w,2) * r` embedded qubits -- a constant
    multiple of the code size -- which keeps the embedded
    construction (and its `O(m^2)` dense blocks) tractable.

    `max_embedded_qubits` further caps the number of embedded qubits (the first
    `K` distinct support pairs, in row-major support order).
    """
    S = (np.asarray(stabilizers, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if S.ndim != 2:
        raise ValueError("stabilizers must be a 2D binary matrix")
    n = int(S.shape[1])
    cap = None if max_embedded_qubits is None else max(0, int(max_embedded_qubits))
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    for row in S:
        support = np.flatnonzero(row).tolist()
        for a, b in itertools.combinations(support, 2):
            key = (int(a), int(b))
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)
            if cap is not None and len(pairs) >= cap:
                break
        if cap is not None and len(pairs) >= cap:
            break
    rows = np.zeros((len(pairs), n), dtype=np.int8)
    for r, (a, b) in enumerate(pairs):
        rows[r, a] = 1
        rows[r, b] = 1
    return rows


def embedding_row_supports(M: np.ndarray) -> list[list[int]]:
    """Return the support list for each embedded-qubit definition row."""
    A = (np.asarray(M, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if A.ndim != 2:
        raise ValueError("embedding matrix must be 2D")
    rows, cols = (int(x) for x in A.shape)
    flat = np.flatnonzero(A)
    columns = (flat % cols).tolist() if cols else []
    offsets = np.searchsorted(flat, np.arange(rows + 1, dtype=np.int64) * cols).tolist()
    return [columns[offsets[r] : offsets[r + 1]] for r in range(rows)]


def _embedding_rule_name(mode: str) -> str:
    """Return the metadata rule name for one embedded-code mode."""
    normalized = str(mode)
    if normalized == "two_code_blocks":
        return "paired_halves_embedding"
    if normalized == "two_copy_blocks":
        return "duplicated_two_copy_embedding"
    if normalized == "pair_columns":
        return "selected_weight_two_pair_embedding"
    if normalized == "all_columns":
        return "all_column_identity_embedding"
    return "parity_embedding"


def _embedded_size_budget_bytes(max_embedded_bytes: int | None) -> int:
    """Return the configured byte budget for one embedded-code dense allocation.

    `max_embedded_bytes` takes precedence when given; otherwise a conservative
    built-in default applies. A budget of zero or less disables the guard.
    """
    if max_embedded_bytes is not None:
        return int(max_embedded_bytes)
    return _DEFAULT_EMBEDDED_MAX_BYTES


def _check_embedded_size_budget(*, mode: str, n_public: int, m: int, max_embedded_bytes: int | None) -> None:
    """Raise `ValueError` before an O(m^2) embedded allocation exceeds the memory budget.

    `all_weight_2` adds `m = C(n_public, 2)` embedded qubits -- quadratic in
    `n_public` -- and the embedded Z-check construction then allocates a dense
    `m x m` int8 identity block. At LDPC scale (`n_public` in the thousands)
    that block alone can require hundreds of gigabytes. Rejecting the request
    before any O(m^2) allocation provides a bounded, actionable error.
    """
    budget = _embedded_size_budget_bytes(max_embedded_bytes)
    if budget <= 0:
        return
    projected_bytes = int(m) * int(m)
    if projected_bytes <= budget:
        return
    projected_gib = projected_bytes / _BYTES_PER_GIB
    budget_gib = budget / _BYTES_PER_GIB
    raise ValueError(
        f"embedded-code memory budget exceeded: embedding={mode!r} with n={n_public} original "
        f"qubits generates m={m} embedded qubits, and construction allocates a dense {m}x{m} "
        f"int8 identity block (~{projected_gib:.3f} GiB, {projected_bytes} bytes), which exceeds "
        f"the embedded-code memory budget of ~{budget_gib:.3f} GiB ({budget} bytes). Raise the "
        "budget with the max_embedded_bytes keyword (bytes), cap the "
        "embedding (e.g. stabilizer_support_embedding_matrix or max_embedded_qubits), or choose a "
        "smaller embedding mode (e.g. two_code_blocks or all_columns)."
    )


def build_embedded_stabilizer_code(
    H: np.ndarray,
    *,
    embedding: str = "all_weight_2",
    custom_embedding: object | None = None,
    max_embedded_bytes: int | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Construct a parity-embedded symplectic stabilizer matrix.

    For parity rows M, the checks use X_emb = [X, X M.T] and
    Z_emb = [[Z, 0], [M, I]], with zero padding to align their row counts.

    Args:
        H: Symplectic stabilizer rows [X|Z].
        embedding: Construction name.
        custom_embedding: Parity matrix for the custom construction.
        max_embedded_bytes: Byte cap on a materialized block.
            The identity block has one row per added parity qubit.
            None uses the shared embedded-block default; nonpositive values lift it.

    Returns:
        Embedded symplectic rows and construction metadata.

    Raises:
        ValueError: The shape or projected allocation is invalid; the byte guard
            runs before allocating the quadratic identity block.
    """
    H0 = (np.asarray(H, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if H0.ndim != 2:
        raise ValueError("H must be a 2D binary symplectic stabilizer matrix")
    if (H0.shape[1] % 2) != 0:
        raise ValueError(f"expected an even number of stabilizer columns, got {H0.shape[1]}")

    n = int(H0.shape[1] // 2)
    HX = H0[:, :n]
    HZ = H0[:, n:]
    mode = str(embedding)
    input_was_duplicated = mode == "two_copy_blocks"
    if input_was_duplicated:
        HX_base = _binary_block_diag(HX)
        HZ_base = _binary_block_diag(HZ)
        source_n = n
        n_public = 2 * source_n
        M = build_embedding_matrix(source_n, embedding=mode, custom_embedding=custom_embedding)
    else:
        HX_base = HX
        HZ_base = HZ
        source_n = n
        n_public = n
        M = build_embedding_matrix(n_public, embedding=mode, custom_embedding=custom_embedding)
    if M.shape[1] != n_public:
        raise ValueError(f"embedding matrix width mismatch: expected {n_public}, got {M.shape[1]}")
    MT = M.T
    m = int(M.shape[0])
    _check_embedded_size_budget(mode=mode, n_public=n_public, m=m, max_embedded_bytes=max_embedded_bytes)

    X_emb = np.hstack([HX_base, gf2_matmul(HX_base, MT)]).astype(np.int8, copy=False)
    Z_top = np.hstack([HZ_base, np.zeros((HZ_base.shape[0], m), dtype=np.int8)])
    Z_bottom = np.hstack([M, np.eye(m, dtype=np.int8)])
    Z_emb = np.vstack([Z_top, Z_bottom]).astype(np.int8, copy=False)

    if X_emb.shape[0] < Z_emb.shape[0]:
        pad = np.zeros((Z_emb.shape[0] - X_emb.shape[0], X_emb.shape[1]), dtype=np.int8)
        X_emb = np.vstack([X_emb, pad]).astype(np.int8, copy=False)
    elif Z_emb.shape[0] < X_emb.shape[0]:
        pad = np.zeros((X_emb.shape[0] - Z_emb.shape[0], Z_emb.shape[1]), dtype=np.int8)
        Z_emb = np.vstack([Z_emb, pad]).astype(np.int8, copy=False)

    H_emb = np.hstack([X_emb, Z_emb]).astype(np.int8, copy=False)
    meta = {
        "embedding": mode,
        "embedding_rule": _embedding_rule_name(mode),
        "source_n_original": int(source_n),
        "n_original": int(n_public),
        "n_embedded": int(n_public + m),
        "extra_qubits": int(m),
        "embedding_matrix": (np.asarray(M, dtype=np.int8) & 1).astype(np.int8, copy=False),
        "embedding_row_supports": embedding_row_supports(M),
        "input_was_duplicated": bool(input_was_duplicated),
        "base_layout": "duplicated_two_copy" if input_was_duplicated else "supplied_single_code",
        "base_x": HX_base,
        "base_z": HZ_base,
    }
    return H_emb, meta


def build_embedded_css_code(
    SX: np.ndarray,
    LX: np.ndarray,
    SZ: np.ndarray,
    *,
    embedding: str = "all_weight_2",
    custom_embedding: object | None = None,
    preserve_logical_basis: bool = True,
    max_embedded_bytes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Construct a parity-embedded CSS code.

    X rows lift as [x, x M.T]. Z checks lift as [[z, 0], [M, I]].

    Args:
        SX: Source X checks.
        LX: Source X logicals.
        SZ: Source Z checks.
        embedding: Construction name.
        custom_embedding: Parity matrix for the custom construction.
        preserve_logical_basis: Lift LX before canonical CSS completion.
        max_embedded_bytes: Byte cap on a materialized block.
            The identity block has one row per added parity qubit.
            None uses the shared embedded-block default; nonpositive values lift it.

    Returns:
        Embedded (SX, LX, SZ, LZ, metadata).

    Raises:
        ValueError: Shapes or the projected allocation are invalid; the byte guard
            runs before allocating the quadratic identity block.
    """
    SX0 = (np.asarray(SX, dtype=np.int8) & 1).astype(np.int8, copy=False)
    LX0 = (np.asarray(LX, dtype=np.int8) & 1).astype(np.int8, copy=False)
    SZ0 = (np.asarray(SZ, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if SX0.ndim != 2 or LX0.ndim != 2 or SZ0.ndim != 2:
        raise ValueError("SX, LX, and SZ must be 2D binary matrices")
    n = int(SX0.shape[1])
    if LX0.shape[1] != n or SZ0.shape[1] != n:
        raise ValueError("SX, LX, and SZ must have the same number of columns")
    mode = str(embedding)
    source_n = n
    source_k = int(LX0.shape[0])
    input_was_duplicated = mode == "two_copy_blocks"
    if input_was_duplicated:
        SX_base = _binary_block_diag(SX0)
        LX_base = _binary_block_diag(LX0)
        SZ_base = _binary_block_diag(SZ0)
        n_public = 2 * source_n
        M = build_embedding_matrix(source_n, embedding=mode, custom_embedding=custom_embedding)
    else:
        SX_base = SX0
        LX_base = LX0
        SZ_base = SZ0
        n_public = source_n
        M = build_embedding_matrix(n_public, embedding=mode, custom_embedding=custom_embedding)
    if M.shape[1] != n_public:
        raise ValueError(f"embedding matrix width mismatch: expected {n_public}, got {M.shape[1]}")
    MT = M.T
    m = int(M.shape[0])
    _check_embedded_size_budget(mode=mode, n_public=n_public, m=m, max_embedded_bytes=max_embedded_bytes)

    SX_emb = np.hstack([SX_base, gf2_matmul(SX_base, MT)]).astype(np.int8, copy=False)
    LX_seed = np.hstack([LX_base, gf2_matmul(LX_base, MT)]).astype(np.int8, copy=False)
    SZ_emb_top = np.hstack([SZ_base, np.zeros((SZ_base.shape[0], m), dtype=np.int8)])
    SZ_emb_bottom = np.hstack([M, np.eye(m, dtype=np.int8)])
    SZ_emb = np.vstack([SZ_emb_top, SZ_emb_bottom]).astype(np.int8, copy=False)

    SX_eff, LX_eff, SZ_eff, LZ_eff = css_code(
        SX_emb,
        LX=LX_seed if bool(preserve_logical_basis) else None,
        SZ=SZ_emb,
        LZ=None,
    )
    meta = {
        "embedding": mode,
        "embedding_rule": _embedding_rule_name(mode),
        "source_n_original": int(source_n),
        "source_k_original": int(source_k),
        "n_original": int(n_public),
        "n_embedded": int(SX_eff.shape[1]),
        "extra_qubits": int(m),
        "k_original": int(LX_base.shape[0]),
        "preserve_logical_basis": bool(preserve_logical_basis),
        "embedding_matrix": (np.asarray(M, dtype=np.int8) & 1).astype(np.int8, copy=False),
        "embedding_row_supports": embedding_row_supports(M),
        "input_was_duplicated": bool(input_was_duplicated),
        "base_layout": "duplicated_two_copy" if input_was_duplicated else "supplied_single_code",
        "seed_lx_shape": [int(x) for x in LX_seed.shape],
        "base_sx": SX_base,
        "base_lx": LX_base,
        "base_sz": SZ_base,
    }
    return SX_eff, LX_eff, SZ_eff, LZ_eff, meta


@dataclass(frozen=True, eq=False)
class EmbeddingSpec:
    """Describe a parity-qubit embedding of a source code.

    Attributes:
        matrix: Binary `(m, n_public)` parity matrix adding one qubit per row,
            or `None` for symbolic complete all-pairs embeddings.
        duplicate_source: Duplicate the source code to `2 * source_n` columns
            before adding parity qubits.
        name: Provenance label (ignored by equality and hashing).
        symbolic_all_pairs: Compact layout for a complete weight-2 all-pairs embedding.
    """

    matrix: np.ndarray | None = field(default=None)
    duplicate_source: bool = False
    name: str = "custom"
    symbolic_all_pairs: AllPairsEmbedding | None = None

    def __post_init__(self) -> None:
        """Validate and freeze the selected dense or symbolic representation."""
        if self.symbolic_all_pairs is not None:
            if self.matrix is not None:
                raise ValueError("EmbeddingSpec cannot contain both a dense matrix and symbolic all-pairs metadata")
            if self.duplicate_source:
                raise ValueError("symbolic all-pairs embedding cannot duplicate the source code")
            return
        if self.matrix is None:
            raise ValueError("EmbeddingSpec requires a dense matrix or symbolic all-pairs metadata")
        arr = np.ascontiguousarray(_read_embedding_matrix(self.matrix, label="EmbeddingSpec.matrix"))
        if isinstance(self.matrix, np.ndarray) and np.may_share_memory(arr, self.matrix):
            # The caller keeps a writable owner of the input; the spec's
            # identity must not follow later writes to it.
            arr = arr.copy()
        # Hashable value objects cannot safely expose mutable identity state.
        arr.setflags(write=False)
        object.__setattr__(self, "matrix", arr)

    def _semantic_identity(self) -> tuple[object, ...]:
        if self.symbolic_all_pairs is not None:
            return "all_pairs", False, int(self.symbolic_all_pairs.n_original)
        assert self.matrix is not None
        if not self.duplicate_source and _is_complete_graph_all_pairs(self.matrix):
            return "all_pairs", False, int(self.matrix.shape[1])
        return (
            "matrix",
            bool(self.duplicate_source),
            tuple(int(x) for x in self.matrix.shape),
            self.matrix.tobytes(),
        )

    def __eq__(self, other: object) -> bool:
        """Compare embedding semantics, ignoring provenance labels."""
        if not isinstance(other, EmbeddingSpec):
            return NotImplemented
        return self._semantic_identity() == other._semantic_identity()

    def __hash__(self) -> int:
        """Return a hash of the immutable embedding semantics."""
        return hash(self._semantic_identity())

    @property
    def n_public(self) -> int:
        """Number of public (pre-parity) qubit columns the matrix acts on."""
        if self.symbolic_all_pairs is not None:
            return int(self.symbolic_all_pairs.n_original)
        assert self.matrix is not None
        return int(self.matrix.shape[1])

    @property
    def n_embedded(self) -> int:
        """Total embedded-qubit count (public columns plus one row each)."""
        if self.symbolic_all_pairs is not None:
            return int(self.symbolic_all_pairs.n_embedded)
        assert self.matrix is not None
        return int(self.matrix.shape[1] + self.matrix.shape[0])

    @property
    def row_supports(self) -> list[list[int]]:
        """Return the public-column support of each embedding row."""
        if self.symbolic_all_pairs is not None:
            return self.symbolic_all_pairs.pair_endpoints(dtype=np.int64).tolist()
        assert self.matrix is not None
        return embedding_row_supports(self.matrix)

    def materialize_matrix(self, *, max_bytes: int | None = None) -> np.ndarray:
        """Return the read-only parity matrix, materializing symbolic all-pairs specs within `max_bytes`."""
        if self.symbolic_all_pairs is not None:
            return self.symbolic_all_pairs.materialize_matrix(max_bytes=max_bytes)
        assert self.matrix is not None
        return self.matrix

    @property
    def semantic_hash(self) -> str:
        """Return a stable SHA-256 digest of the embedding semantics."""
        if self.symbolic_all_pairs is not None:
            payload = f"autkit-embedding-v3:all-pairs:n={self.n_public}".encode()
            return hashlib.sha256(payload).hexdigest()
        assert self.matrix is not None
        if not self.duplicate_source and _is_complete_graph_all_pairs(self.matrix):
            payload = f"autkit-embedding-v3:all-pairs:n={self.n_public}".encode()
            return hashlib.sha256(payload).hexdigest()
        prefix = (
            f"autkit-embedding-v3:dup={int(self.duplicate_source)}:"
            f"shape={self.matrix.shape[0]}x{self.matrix.shape[1]}:".encode()
        )
        return packed_bits_sha256(self.matrix, prefix=prefix)

    def is_complete_graph_all_pairs(self) -> bool:
        """Return `True` when the spec represents all `C(n, 2)` weight-2 pairs without duplication."""
        if self.duplicate_source:
            return False
        if self.symbolic_all_pairs is not None:
            return True
        assert self.matrix is not None
        return _is_complete_graph_all_pairs(self.matrix)

    # -- named constructors (thin wrappers over build_embedding_matrix) --------

    @classmethod
    def all_weight_2(cls, n: int, *, max_embedded_qubits: int | None = None) -> EmbeddingSpec:
        """Build an embedding over all `C(n, 2)` qubit pairs (symbolic when uncapped) or a canonical prefix."""
        layout = AllPairsEmbedding(int(n))
        if max_embedded_qubits is None or int(max_embedded_qubits) >= int(layout.n_pairs):
            return cls(name="all_weight_2", symbolic_all_pairs=layout)
        matrix = build_embedding_matrix(int(n), embedding="all_weight_2", max_embedded_qubits=max_embedded_qubits)
        return cls(matrix, name="all_weight_2")

    @classmethod
    def all_columns(cls, n: int) -> EmbeddingSpec:
        """Build an embedding with one single-qubit parity row per source column."""
        return cls(build_embedding_matrix(int(n), embedding="all_columns"), name="all_columns")

    @classmethod
    def pair_columns(cls, n: int, pairs: Iterable[Sequence[int]]) -> EmbeddingSpec:
        """Build an embedding with one weight-2 parity row per `(i, j)` pair."""
        return cls(pair_embedding_matrix(int(n), pairs), name="pair_columns")

    @classmethod
    def two_code_blocks(cls, n: int) -> EmbeddingSpec:
        """Pair corresponding qubits `(i, n // 2 + i)` across an already-doubled `n`-qubit input."""
        return cls(build_embedding_matrix(int(n), embedding="two_code_blocks"), name="two_code_blocks")

    @classmethod
    def two_copy_blocks(cls, source_n: int) -> EmbeddingSpec:
        """Duplicate a `source_n`-qubit code and pair corresponding qubits across the two copies."""
        return cls(
            build_embedding_matrix(int(source_n), embedding="two_copy_blocks"),
            duplicate_source=True,
            name="two_copy_blocks",
        )

    @classmethod
    def stabilizer_support(cls, stabilizers: np.ndarray, *, max_embedded_qubits: int | None = None) -> EmbeddingSpec:
        """Build an embedding from distinct qubit pairs co-occurring in stabilizer supports."""
        return cls(
            stabilizer_support_embedding_matrix(stabilizers, max_embedded_qubits=max_embedded_qubits),
            name="stabilizer_support",
        )

    @classmethod
    def custom(cls, matrix: object, *, name: str = "custom", duplicate_source: bool = False) -> EmbeddingSpec:
        """Build an embedding from an explicit binary parity matrix or matrix path."""
        rows = _read_embedding_matrix(matrix, label="custom")
        return cls(rows, duplicate_source=bool(duplicate_source), name=str(name))

    @classmethod
    def fold_involution(cls, n: int, pairs: Iterable[Sequence[int]]) -> EmbeddingSpec:
        """Build a fold embedding from the `n // 2` disjoint swap pairs of a fixed-point-free involution."""
        matrix = pair_embedding_matrix(int(n), pairs)
        touched = np.asarray(np.sum(matrix, axis=0, dtype=np.int64), dtype=np.int64)
        if int(n) % 2 != 0 or int(matrix.shape[0]) != int(n) // 2 or not bool(np.all(touched == 1)):
            raise ValueError(
                "fold_involution requires a fixed-point-free involution: "
                f"n={int(n)} must be even, pairs must cover every qubit exactly once "
                f"(got {int(matrix.shape[0])} pairs, touch counts {sorted(set(touched.tolist()))})"
            )
        return cls(matrix, name="fold_involution")


def _is_complete_graph_all_pairs(matrix: object) -> bool:
    """Return whether a binary matrix is the complete-graph all-pairs matrix.

    `matrix` (rows = embedded-qubit supports) qualifies iff it has exactly
    `C(n, 2)` rows, each of weight 2, and all `C(n, 2)` distinct unordered
    pairs are present. This drives the compact-vs-dense engine dispatch on the
    embedded topology alone.
    """
    arr = (np.asarray(matrix, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if arr.ndim != 2:
        return False
    n = int(arr.shape[1])
    if n < 2:
        return False
    expected = n * (n - 1) // 2
    if int(arr.shape[0]) != expected:
        return False
    weights = np.asarray(np.sum(arr, axis=1, dtype=np.int64), dtype=np.int64)
    if not bool(np.all(weights == 2)):
        return False
    # Each row has weight 2, so row-major nonzero columns pair up as (low, high).
    ends = (np.flatnonzero(arr) % n).reshape(-1, 2)
    return int(np.unique(ends[:, 0] * n + ends[:, 1]).size) == expected
