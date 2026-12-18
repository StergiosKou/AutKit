"""Small explicit fixtures shared by the low-weight invariant tests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from _code_fixtures import CODE_422, hamming_parity

from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.automorphism.low_weight_feed import _rowspace_offending_row_count
from autkit.low_weight.symplectic_representation import (
    apply_axis_maps,
    lift_symplectic_rows_to_tripled,
    project_tripled_to_symplectic,
)
from autkit.quantum.codeword_store import load_low_weight_codewords
from autkit.runtime.matrix_runtime_io import read_native_matrix

PUBLIC_METHODS = (
    "random-ge",
    "stern",
)
REPRESENTATIONS = ("tripled", "symplectic", "css-split", "lc-css-split")

# Every public generation method is applicable in every representation, so the
# invariant battery covers the full two-method by four-representation matrix.
SUPPORTED_CELLS = frozenset((method, representation) for method in PUBLIC_METHODS for representation in REPRESENTATIONS)


def css_tripled(checks: np.ndarray) -> np.ndarray:
    """Return split CSS stabilizers in `[X|Z|X+Z]` form."""
    block = (np.asarray(checks, dtype=np.int8) & 1).astype(np.int8, copy=False)
    rows, qubits = block.shape
    symplectic = np.zeros((2 * rows, 2 * qubits), dtype=np.int8)
    symplectic[:rows, :qubits] = block
    symplectic[rows:, qubits:] = block
    return np.hstack(
        [
            symplectic,
            symplectic[:, :qubits] ^ symplectic[:, qubits:],
        ]
    ).astype(np.int8)


C422 = css_tripled(CODE_422["hx"])
STEANE = css_tripled(hamming_parity(3))
FIXTURES = {"c422": C422, "steane": STEANE}
LC_FIXTURES = {
    "c422": lift_symplectic_rows_to_tripled(
        apply_axis_maps(
            project_tripled_to_symplectic(C422),
            np.asarray([1, 2, 3, 4], dtype=np.uint8),
        )
    ),
    "steane": lift_symplectic_rows_to_tripled(
        apply_axis_maps(
            project_tripled_to_symplectic(STEANE),
            np.asarray([1, 2, 3, 4, 5, 1, 2], dtype=np.uint8),
        )
    ),
}


def fixture_for_representation(name: str, representation: str) -> np.ndarray:
    """Return a nonvacuous LC fixture for the LC-split representation."""
    source = LC_FIXTURES if representation == "lc-css-split" else FIXTURES
    return source[name].copy()


def backend_for_cell(method: str, representation: str) -> str:
    """Return the exact conditional backend required by one supported cell."""
    if method == "random-ge" and representation == "symplectic":
        return "desauto"
    return "none"


def row_set(rows: np.ndarray) -> set[bytes]:
    """Return order-independent binary row keys."""
    matrix = np.atleast_2d(np.asarray(rows, dtype=np.int8) & 1)
    return {np.ascontiguousarray(row).tobytes() for row in matrix}


# A seeded rerun must reproduce the entire payload byte-for-byte once exactly
# these wall-clock fields are removed. Each named field is a
# physical duration or timestamp read from the host clock (measured: the only
# leaves differing between two seeded repeats across every supported lane).
# Nothing else is excluded; any other difference fails the digest comparison
# instead of being canonicalized away.
WALL_CLOCK_PAYLOAD_FIELDS = frozenset(
    {
        "time_sec",
        "time_total_sec",
        "time_heuristic_sec",
        "time_desauto_sec",
        "time_desauto_total_sec",
        "time_backend_compute_sec",
        "time_backend_io_read_sec",
        "time_backend_io_write_sec",
        "time_backend_total_sec",
        "cpp_wall_time_sec",
        "native_drain_sec",
        "native_search_sec",
        # The search/completion attribution split. Both are derived from the
        # durations above, so they vary between seeded repeats for exactly the
        # same reason and are excluded on the same grounds.
        "search_seconds",
        "completion_seconds",
        "stern_cc_walk_seconds",
        "t_ns",
    }
)


def _canonical_payload_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_payload_value(nested)
            for key, nested in value.items()
            if str(key) not in WALL_CLOCK_PAYLOAD_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_payload_value(nested) for nested in value]
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
            }
        }
    if isinstance(value, np.generic):
        return value.item()
    return value


def payload_digest_sha256(payload: Mapping[str, object]) -> str:
    """Hash the full payload minus only the declared wall-clock fields."""
    canonical = json.dumps(
        _canonical_payload_value(payload),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def emitted_rows_sha256(rows: np.ndarray) -> str:
    """Hash emitted rows in their byte order, including shape and dtype."""
    matrix = np.ascontiguousarray(np.asarray(rows, dtype=np.int8) & 1)
    digest = hashlib.sha256()
    digest.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
    digest.update(str(matrix.dtype).encode("ascii"))
    digest.update(matrix.tobytes())
    return digest.hexdigest()


def rows_are_in_original_rowspace(generator: np.ndarray, rows: np.ndarray) -> bool:
    """Return whether every emitted row lies in the original rowspace."""
    return _rowspace_offending_row_count(generator, rows) == 0


def run_emission(
    matrix: np.ndarray,
    *,
    method: str,
    representation: str,
    output_dir: Path,
    tag: str,
    seed: int = 7,
    threads: int = 1,
    backend: str | None = None,
    save_store: bool = False,
    append_store: bool = False,
    class_count: int = 0,
    trials: int = 64,
    max_exhaustive_rows: int | None = None,
) -> tuple[dict[str, object], np.ndarray, np.ndarray | None]:
    """Run one bounded cell and return its dumped and optional stored rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_path = output_dir / f"{tag}.bmat"
    store_path = output_dir / f"{tag}.cw.npz"
    backend_value = backend_for_cell(method, representation) if backend is None else backend
    payload = find_automorphisms(
        matrix,
        backend=backend_value,
        tb=3,
        seed=int(seed),
        threads=int(threads),
        trials=int(trials),
        # The explicit trial/stability budget is the stop; a wall-clock cutoff
        # would make the applied (remaining) native timeout part of the digest.
        low_weight_timeout_sec=0.0,
        timeout_sec=None,
        max_exhaustive_rows=max_exhaustive_rows,
        stab_trials=8,
        stab_target=2,
        low_weight_method=method,
        low_weight_representation=representation,
        low_weight_class_count=int(class_count),
        store_out=str(store_path) if save_store else None,
        tmp_dir=str(output_dir / f"{tag}-tmp"),
        max_generators=0,
        engine_options={
            "stern_seed_count": 1 if method == "stern" else None,
            "dump_vectors_path": str(dump_path),
            "store_format": "packed" if save_store else "auto",
            "store_append": bool(append_store),
        },
    )
    dumped = np.atleast_2d(read_native_matrix(str(dump_path))).astype(np.int8, copy=False)
    stored: np.ndarray | None = None
    if save_store:
        _meta, stored = load_low_weight_codewords(store_path)
    return payload, dumped, stored
