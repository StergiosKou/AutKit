"""Signed actions of fold layers and automorphisms on a CSS code, from its sparse checks.

A CSS code whose stabilizer rows are each pure X or pure Z, with logical rows
`[LX; LZ]` paired by `LX @ LZ.T = I`, needs no stabilizer tableau: a Pauli is a
stabilizer exactly when its syndrome and its commutation with the logicals
vanish, and the ordered product of CSS rows carries no phase. `CssActions`
evaluates fold layers and monomial automorphisms natively on that data
(`src/cpp/core/logical/fold_css.hpp`) and returns what the dense tableau path
returns: the same residuals, logical actions and Pauli corrections.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from .._linalg.packing import unpack_rows
from .pauli_tableau import _CLIFFORD_PHASE_LOOKUP, _clifford_block_codes_validated


def _local_clifford_tables() -> tuple[np.ndarray, np.ndarray]:
    """The block `(b00, b01, b10, b11)` and phase triplet of each compact Clifford label."""
    from .fold_transversal import _COMPACT_CLIFFORD_BLOCKS

    blocks = np.asarray(_COMPACT_CLIFFORD_BLOCKS, dtype=np.int8)
    phases = _CLIFFORD_PHASE_LOOKUP[_clifford_block_codes_validated(blocks)]
    return blocks.reshape(-1, 4).astype(np.uint8), np.asarray(phases, dtype=np.uint8)


class CssActions:
    """The native sparse evaluator of one CSS code (see the module docstring).

    Attributes:
        n: Physical qubits.
        k: Logical qubits.
        stabilizers: The `[X|Z]` stabilizer rows it was built from.
        logicals: The `[LX; LZ]` rows; logical actions are in this basis.
    """

    def __init__(self, stabilizers: np.ndarray, logicals: np.ndarray, native: Any) -> None:
        self.stabilizers = stabilizers
        self.logicals = logicals
        self.n = int(stabilizers.shape[1] // 2)
        self.k = int(logicals.shape[0] // 2)
        self._native = native

    @property
    def monomial_exact(self) -> bool:
        """Whether `automorphism_actions` gives the dense automorphism tableau's Pauli corrections.

        It does for the canonical tableau and, for the aligned one, when the
        X and Z rows are not interleaved; otherwise the dense path converts.
        """
        return bool(self._native.monomial_exact)

    def layer(self, perm: np.ndarray, frames: np.ndarray, diag: np.ndarray) -> dict[str, Any]:
        """Evaluate one fold layer.

        Returns preserves_stabilizers, preserves_normalizer and
        stabilizer_phase (the mod-4 sign residual of every stabilizer row).
        For a layer that preserves the stabilizers, also uact (the `2k x 2k`
        logical action), logical_phase (the logical residuals against the
        canonical-positive images), up (the physical Pauli correction) and
        up_logical_comm (its commutation with each logical row).
        """
        out = dict(
            self._native.layer(
                np.ascontiguousarray(perm, dtype=np.int64),
                np.ascontiguousarray(frames, dtype=np.int8),
                np.ascontiguousarray(diag, dtype=np.uint8),
            )
        )
        if "uact_words" in out:
            out["uact"] = unpack_rows(out.pop("uact_words"), column_count=2 * self.k)
        return out

    def monomial(self, perm: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
        """Evaluate one monomial automorphism (`perm[target] = source`, compact labels by source).

        Returns stabilizer_phase, uact, logical_phase and up as `layer` does;
        up is the correction of the dense automorphism tableau.
        """
        out = dict(
            self._native.monomial(
                np.ascontiguousarray(perm, dtype=np.int64), np.ascontiguousarray(labels, dtype=np.uint8)
            )
        )
        out["uact"] = unpack_rows(out.pop("uact_words"), column_count=2 * self.k)
        return out

    def byproduct(self, residual: np.ndarray) -> np.ndarray:
        """The canonical Pauli that commutes with the stabilizers and cancels a logical residual."""
        return np.asarray(self._native.byproduct(np.ascontiguousarray(np.mod(residual, 4), dtype=np.int8)))

    def compress(self, qubits: np.ndarray, frames: np.ndarray, cell_ptr: np.ndarray) -> dict[str, Any]:
        """The compressed validity system of fold layer cells (`fold_css::compress`)."""
        return dict(self._native.compress(qubits, frames, cell_ptr))

    def automorphism_actions(self, permutations: object) -> dict[str, Any]:
        """`run_automorphism_actions_native` for tripled-QPCM permutations of this code.

        Each generator carries its qubit permutation and Clifford labels, uact
        and up as uint8 arrays and the sign receipts; the logical basis is the
        code's `[LX; LZ]`.
        """
        from .qpcm_constraints import coerce_permutation_rows
        from .fold_transversal import _COMPACT_CLIFFORD_LABELS, _compact_from_axis_points, _qpcm_to_axis_points

        n = self.n
        perms = coerce_permutation_rows(permutations, 3 * n)
        generators: list[dict[str, Any]] = []
        for index, points in enumerate(_qpcm_to_axis_points(perms, n)):
            perm, labels = _compact_from_axis_points(points, n)
            result = self.monomial(perm, labels)
            generators.append(
                {
                    "index": index,
                    "qubit_permutation": [int(x) for x in perm.tolist()],
                    "single_qubit_cliffords": [_COMPACT_CLIFFORD_LABELS[int(x)] for x in labels.tolist()],
                    "us_is_symplectic": True,
                    "uact": result["uact"],
                    "up": result["up"],
                    "mapped_stabilizers_sign_ok": not bool(np.any(result["stabilizer_phase"] & 1)),
                    "mapped_logicals_sign_ok": not bool(np.any(result["logical_phase"] & 1)),
                }
            )
        return {
            "status": "ok",
            "generator_count": len(generators),
            "physical_symplectic_included": False,
            "tb_mode": 3,
            "k": self.k,
            "generators": generators,
            "backend_impl": "automorphism_actions",
            "logical_basis": np.asarray(self.logicals, dtype=np.uint8),
        }


def css_actions(stabilizers: object, logicals: object, *, threads: int = 0) -> CssActions | None:
    """The sparse evaluator of a code that is CSS as given with paired logicals, else `None`.

    `threads` bounds its native workers (0 = the available CPUs, 1 = serial).
    """
    from ..logical.group import _native
    from ..runtime._thread_budget import _resolve_worker_threads

    s_rows = np.asarray(stabilizers, dtype=np.uint8) & 1
    l_rows = np.asarray(logicals, dtype=np.uint8) & 1
    if s_rows.ndim != 2 or l_rows.ndim != 2 or s_rows.shape[1] % 2 or l_rows.shape[0] % 2:
        return None
    if l_rows.shape[0] and l_rows.shape[1] != s_rows.shape[1]:
        return None
    n = int(s_rows.shape[1] // 2)
    k = int(l_rows.shape[0] // 2)
    has_x = np.asarray(s_rows[:, :n].any(axis=1), dtype=bool)
    has_z = np.asarray(s_rows[:, n:].any(axis=1), dtype=bool)
    if bool(np.any(has_x == has_z)) or bool(l_rows[:k, n:].any()) or bool(l_rows[k:, :n].any()):
        return None
    support = np.where(has_x[:, None], s_rows[:, :n], s_rows[:, n:])
    rows, cols = np.nonzero(support)
    ptr = np.zeros(int(s_rows.shape[0]) + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=int(s_rows.shape[0])), out=ptr[1:])
    blocks, phases = _local_clifford_tables()
    resolved_threads = _resolve_worker_threads(threads)
    if threads == 0 and max(n, int(s_rows.shape[0])) < 256:
        resolved_threads = 1
    try:
        native = _native().fold_css(
            n,
            k,
            np.ascontiguousarray((~has_x).astype(np.uint8)),
            ptr,
            np.ascontiguousarray(cols, dtype=np.int64),
            np.ascontiguousarray(l_rows[:k, :n]),
            np.ascontiguousarray(l_rows[k:, n:]),
            blocks,
            phases,
            resolved_threads,
        )
    except ValueError:
        return None
    if not bool(native.paired):
        return None
    return CssActions(cast(np.ndarray, stabilizers), cast(np.ndarray, logicals), native)
