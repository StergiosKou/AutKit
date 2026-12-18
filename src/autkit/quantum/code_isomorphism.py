"""Compare unsigned stabilizer rowspaces under selected physical actions.

Tripled QPCM constraints encode qubit permutations and local Cliffords.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast

import numpy as np

from .dem_matrices import _strict_enum_token
from .._linalg.gf2_factor import GF2RowSpace
from .._linalg.gf2_matmul import gf2_matmul
from .._linalg.gf2_rref import gf2_rref_basis, gf2_rref_key
from ..automorphism.binary_code_helpers import enumerate_binary_codewords
from ..automorphism.code_isomorphism_search import (
    _nonnegative_int_option,
    _nonnegative_timeout,
    validate_binary_code_isomorphism,
)
from ..automorphism.permutation_validation import image_permutation_to_inverse_indices
from ..matrix_io import coerce_binary_matrix
from ..runtime.deadline import run_bounded
from ..runtime.runtime_paths import scratch_dir
from .pauli_tableau import aut_encode_qpcm
from .qpcm_constraints import (
    _validate_and_project_qpcm_permutation,
    qubit_permutation_invariant_rows,
    tripled_identity_rows,
)

_QuantumCodeKind: TypeAlias = Literal["css", "qpcm"]
_QuantumIsomorphismAction: TypeAlias = Literal["qubit-permutation", "local-clifford"]
_KINDS = ("css", "qpcm")
_ACTIONS = ("qubit-permutation", "local-clifford")
_DEFAULT_MAX_INVARIANT_BYTES = 256 * 1024 * 1024
_INVARIANT_SIMULTANEOUS_DENSE_COPIES = 4


class QuantumCodeIsomorphismLimitError(RuntimeError):
    """Raised before allocation when quantum isomorphism constraints exceed `max_invariant_bytes`.

    Attributes:
        reason: Budget check identifier that refused the allocation.
        required_bytes: Estimated bytes needed for the canonical invariant set.
        maximum_bytes: Configured byte cap (`max_invariant_bytes`).
    """

    reason: str
    required_bytes: int
    maximum_bytes: int

    def __init__(self, reason: str, message: str, *, required_bytes: int, maximum_bytes: int) -> None:
        self.reason = str(reason)
        self.required_bytes = int(required_bytes)
        self.maximum_bytes = int(maximum_bytes)
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class _ResolvedQuantumCode:
    """One normalized, commuting stabilizer rowspace and its QPCM image."""

    stabilizers: np.ndarray
    qpcm: np.ndarray
    n_qubits: int
    rank: int


def _prepare_quantum_code_raw(code: object, *, kind: _QuantumCodeKind, name: str) -> tuple[np.ndarray, int, bool]:
    """Validate and coerce one quantum code input without running GF(2) reduction."""
    # `_resolve_code_input` handles CSS dicts/tuples and general symplectic
    # stabilizer inputs. Import lazily to avoid a package initialization cycle
    # through the quantum engine imports.
    from .._code_spec import _resolve_code_input

    spec = _resolve_code_input(code, kind=kind)
    if spec.s_symp is None:
        raise ValueError(f"{name} did not resolve to a symplectic stabilizer matrix")
    raw = coerce_binary_matrix(spec.s_symp)
    if int(raw.shape[1]) % 2 != 0:
        raise ValueError(f"{name} symplectic stabilizer matrix must have an even number of columns")
    return raw, int(raw.shape[1]) // 2, bool(spec.commuting)


def _finalize_quantum_code(raw: np.ndarray, *, n_qubits: int, commuting: bool, name: str) -> _ResolvedQuantumCode:
    """Remove redundant rows, prove commutation when needed, and build the QPCM image."""
    stabilizers = gf2_rref_basis(raw)[0].astype(np.int8, copy=False)
    # Resolution already checked symplectic and CSS-check input; others are checked on the reduced basis.
    if stabilizers.shape[0] and not commuting:
        x = stabilizers[:, :n_qubits]
        z = stabilizers[:, n_qubits:]
        commutators = gf2_matmul(x, z.T) ^ gf2_matmul(z, x.T)
        if np.any(commutators):
            raise ValueError(f"{name} stabilizer rowspace is not commuting")
    qpcm = aut_encode_qpcm(stabilizers)
    return _ResolvedQuantumCode(
        stabilizers=stabilizers,
        qpcm=qpcm,
        n_qubits=n_qubits,
        rank=int(stabilizers.shape[0]),
    )


def _resolve_quantum_code(code: object, *, kind: _QuantumCodeKind, name: str) -> _ResolvedQuantumCode:
    """Resolve one code input, remove redundant rows, and prove commutation."""
    raw, n_qubits, commuting = _prepare_quantum_code_raw(code, kind=kind, name=name)
    return _finalize_quantum_code(raw, n_qubits=n_qubits, commuting=commuting, name=name)


def _action_structure(
    permutation_right_to_left: Iterable[int],
    *,
    n_qubits: int,
    action: _QuantumIsomorphismAction,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate one tripled map and return it with its projected qubit map."""
    permutation, qubits = _validate_and_project_qpcm_permutation(
        permutation_right_to_left,
        int(n_qubits),
        strict_zero_based=True,
    )
    if action == "qubit-permutation":
        expected = np.concatenate(
            [
                qubits,
                qubits + int(n_qubits),
                qubits + 2 * int(n_qubits),
            ]
        )
        if not np.array_equal(permutation, expected):
            raise ValueError(
                "permutation_right_to_left contains local Pauli-axis changes; "
                "action='qubit-permutation' requires p ⊕ p ⊕ p"
            )
    return permutation, qubits


def _validate_resolved_mapping(
    left: _ResolvedQuantumCode,
    right: _ResolvedQuantumCode,
    permutation_right_to_left: Iterable[int],
    *,
    action: _QuantumIsomorphismAction,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Check action structure and exact tripled-QPCM rowspace equality."""
    if left.n_qubits != right.n_qubits:
        raise ValueError(
            f"left and right quantum codes must have the same qubit count ({left.n_qubits} != {right.n_qubits})"
        )
    permutation, qubits = _action_structure(
        permutation_right_to_left,
        n_qubits=left.n_qubits,
        action=action,
    )
    valid = validate_binary_code_isomorphism(left.qpcm, right.qpcm, permutation)
    return bool(valid), permutation, qubits


def validate_quantum_code_isomorphism(
    left: object,
    right: object,
    permutation_right_to_left: Iterable[int],
    *,
    kind: Literal["css", "qpcm"],
    action: Literal["qubit-permutation", "local-clifford"],
) -> bool:
    """Check a physical map between stabilizer rowspaces.

    Args:
        left: First code in the selected kind.
        right: Second code in the same kind.
        permutation_right_to_left: NumPy indices on tripled QPCM columns.
        kind: "css" or "qpcm" input model.
        action: "qubit-permutation" or "local-clifford" physical action.

    Returns:
        Whether the map has the requested physical form and preserves rowspaces.

    Raises:
        ValueError: A code or map is malformed.
    """
    kind_value = cast(_QuantumCodeKind, _strict_enum_token(kind, name="kind", allowed=_KINDS))
    action_value = cast(
        _QuantumIsomorphismAction,
        _strict_enum_token(action, name="action", allowed=_ACTIONS),
    )
    left_code = _resolve_quantum_code(left, kind=kind_value, name="left")
    right_code = _resolve_quantum_code(right, kind=kind_value, name="right")
    valid, _permutation, _qubits = _validate_resolved_mapping(
        left_code,
        right_code,
        permutation_right_to_left,
        action=action_value,
    )
    return valid


def _constraint_shape(n_qubits: int, action: _QuantumIsomorphismAction) -> tuple[int, int]:
    """Return the dense canonical invariant-set shape without allocating it."""
    n = int(n_qubits)
    return ((3 * n) if action == "qubit-permutation" else n, 3 * n)


def _constraint_report(n_qubits: int, action: _QuantumIsomorphismAction) -> dict[str, Any]:
    """Return conservative dense-allocation telemetry for one action."""
    rows, columns = _constraint_shape(n_qubits, action)
    dense_bytes = rows * columns * np.dtype(np.int8).itemsize
    peak_bytes = _INVARIANT_SIMULTANEOUS_DENSE_COPIES * dense_bytes
    return {
        "scope": (
            "oriented-qubit-axis-invariant-set" if action == "qubit-permutation" else "tripled-identity-invariant-set"
        ),
        "semantics": "setwise-invariant-rows-not-rowspan",
        "rows": rows,
        "columns": columns,
        "dense_bytes": dense_bytes,
        "simultaneous_dense_copies_estimate": _INVARIANT_SIMULTANEOUS_DENSE_COPIES,
        "peak_dense_bytes_estimate": peak_bytes,
        "materialized": False,
    }


def _quantum_isomorphism_result(
    *,
    kind: _QuantumCodeKind,
    action: _QuantumIsomorphismAction,
    left: _ResolvedQuantumCode | None,
    right: _ResolvedQuantumCode | None,
    outcome: Literal["isomorphic", "non-isomorphic", "inconclusive"],
    method: str,
    reason: str,
    constraint: dict[str, Any],
    n_qubits_left: int | None = None,
    n_qubits_right: int | None = None,
    permutation_right_to_left: Sequence[int] | None = None,
    qubit_permutation_right_to_left: Sequence[int] | None = None,
    mapping_verified: bool = False,
    negative_result_certified: bool = False,
    backend: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Build the stable tri-state result and its explicit scope certificate."""
    isomorphic: bool | None
    if outcome == "isomorphic":
        isomorphic = True
    elif outcome == "non-isomorphic":
        isomorphic = False
    else:
        isomorphic = None
    permutation_rl = None if permutation_right_to_left is None else [int(value) for value in permutation_right_to_left]
    permutation_lr = (
        None
        if permutation_rl is None
        else image_permutation_to_inverse_indices(permutation_rl, name="permutation_right_to_left").tolist()
    )
    qubit_rl = (
        None if qubit_permutation_right_to_left is None else [int(value) for value in qubit_permutation_right_to_left]
    )
    qubit_lr = (
        None
        if qubit_rl is None
        else image_permutation_to_inverse_indices(qubit_rl, name="permutation_right_to_left").tolist()
    )
    positive_certified = bool(isomorphic is True and mapping_verified)
    negative_certified = bool(isomorphic is False and negative_result_certified)
    search_complete = bool(positive_certified or negative_certified)
    left_n = n_qubits_left if left is None else left.n_qubits
    right_n = n_qubits_right if right is None else right.n_qubits
    scope = f"unsigned-stabilizer-rowspace-{action}-isomorphism"
    exclusions = (
        "stabilizer signs/phases, a chosen logical basis, an explicit Clifford circuit or Pauli correction, "
        "and arbitrary entangling-Clifford equivalence are outside this comparison"
    )
    certificate = {
        "scope": scope,
        "kind": kind,
        "action": action,
        "unsigned_phase_free_stabilizer_scope": True,
        "stabilizer_commutation_verified": bool(left is not None and right is not None),
        "mapping_verified": bool(mapping_verified),
        "permutation_structure_verified": bool(mapping_verified),
        "positive_result_certified": positive_certified,
        "negative_result_certified": negative_certified,
        "search_complete": search_complete,
        "constraint": dict(constraint),
        "full_signed_quantum_code_isomorphism_certified": False,
        "reason_not_full_signed_quantum_code": exclusions,
        "reason": str(reason),
    }
    result: dict[str, Any] = {
        "status": "inconclusive" if isomorphic is None else "ok",
        "method": str(method),
        "outcome": outcome,
        "isomorphic": isomorphic,
        "kind": kind,
        "action": action,
        "n_qubits_left": left_n,
        "n_qubits_right": right_n,
        "rank_left": None if left is None else left.rank,
        "rank_right": None if right is None else right.rank,
        "qpcm_cols_left": (None if left_n is None else (int(left.qpcm.shape[1]) if left is not None else 3 * left_n)),
        "qpcm_cols_right": (
            None if right_n is None else (int(right.qpcm.shape[1]) if right is not None else 3 * right_n)
        ),
        "permutation_right_to_left": permutation_rl,
        "permutation_left_to_right": permutation_lr,
        "qubit_permutation_right_to_left": qubit_rl,
        "qubit_permutation_left_to_right": qubit_lr,
        "mapping_convention": ("rowspace(qpcm(right)) == rowspace(qpcm(left)[:, permutation_right_to_left])"),
        "mapping_verified": bool(mapping_verified),
        "positive_result_certified": positive_certified,
        "negative_result_certified": negative_certified,
        "search_complete": search_complete,
        "constraint": dict(constraint),
        "unsigned_phase_free_stabilizer_scope": True,
        "full_signed_quantum_code_isomorphism_certified": False,
        "reason": str(reason),
        "certificate": certificate,
    }
    if backend is not None:
        result["backend"] = dict(backend)
    return result


def _backend_inconclusive_result(
    *,
    kind: _QuantumCodeKind,
    action: _QuantumIsomorphismAction,
    left: _ResolvedQuantumCode | None,
    right: _ResolvedQuantumCode | None,
    reason: str,
    constraint: dict[str, Any],
    n_qubits_left: int | None = None,
    n_qubits_right: int | None = None,
) -> dict[str, Any]:
    """Return the common backend-unavailable/timeout result shape."""
    return _quantum_isomorphism_result(
        kind=kind,
        action=action,
        left=left,
        right=right,
        outcome="inconclusive",
        method="leon-constrained-quantum-code-isomorphism",
        reason=reason,
        constraint=constraint,
        n_qubits_left=n_qubits_left,
        n_qubits_right=n_qubits_right,
    )


def find_quantum_code_isomorphism(
    left: object,
    right: object,
    *,
    kind: Literal["css", "qpcm"],
    action: Literal["qubit-permutation", "local-clifford"],
    max_invariant_bytes: int = _DEFAULT_MAX_INVARIANT_BYTES,
    max_enumeration_rank: int = 16,
    desauto_path: str | None = None,
    tmp_dir: str | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Test unsigned stabilizer equivalence under a physical action.

    Leon searches with a canonical action constraint.
    Every positive map is verified against both tripled QPCM rowspaces.

    Args:
        left: First code in the selected kind.
        right: Second code in the same kind.
        kind: "css" or "qpcm" input model.
        action: "qubit-permutation" or "local-clifford" physical action.
        max_invariant_bytes: Allocation budget for coexisting constraint copies.
        max_enumeration_rank: Largest stabilizer rank fed as a whole rowspace.
        desauto_path: Desauto executable; None uses the installed executable.
        tmp_dir: Scratch directory; None uses the system temporary directory.
        timeout_sec: Search deadline in seconds; None or 0 is unbounded.

    Returns:
        A dictionary with isomorphic, outcome, resolved action and constraint
        report. Positive results include verified column and qubit maps.
    """
    kind_value = cast(_QuantumCodeKind, _strict_enum_token(kind, name="kind", allowed=_KINDS))
    action_value = cast(
        _QuantumIsomorphismAction,
        _strict_enum_token(action, name="action", allowed=_ACTIONS),
    )
    invariant_byte_cap = _nonnegative_int_option(max_invariant_bytes, name="max_invariant_bytes")
    rank_cap = _nonnegative_int_option(max_enumeration_rank, name="max_enumeration_rank")
    timeout = _nonnegative_timeout(timeout_sec)
    left_raw, left_n_qubits, left_commuting = _prepare_quantum_code_raw(left, kind=kind_value, name="left")
    right_raw, right_n_qubits, right_commuting = _prepare_quantum_code_raw(right, kind=kind_value, name="right")
    resolved: dict[str, _ResolvedQuantumCode | None] = {"left": None, "right": None}
    constraint = _constraint_report(left_n_qubits, action_value)

    def expired(message: str) -> dict[str, Any]:
        return _backend_inconclusive_result(
            kind=kind_value,
            action=action_value,
            left=resolved["left"],
            right=resolved["right"],
            reason=message,
            constraint=constraint,
            n_qubits_left=left_n_qubits,
            n_qubits_right=right_n_qubits,
        )

    return run_bounded(
        timeout,
        lambda: _find_quantum_code_isomorphism(
            left_raw,
            right_raw,
            left_n_qubits=left_n_qubits,
            right_n_qubits=right_n_qubits,
            left_commuting=left_commuting,
            right_commuting=right_commuting,
            kind_value=kind_value,
            action_value=action_value,
            invariant_byte_cap=invariant_byte_cap,
            rank_cap=rank_cap,
            desauto_path=desauto_path,
            tmp_dir=tmp_dir,
            constraint=constraint,
            _resolved=resolved,
        ),
        expired,
    )


def _find_quantum_code_isomorphism(
    left_raw: np.ndarray,
    right_raw: np.ndarray,
    *,
    left_n_qubits: int,
    right_n_qubits: int,
    left_commuting: bool,
    right_commuting: bool,
    kind_value: _QuantumCodeKind,
    action_value: _QuantumIsomorphismAction,
    invariant_byte_cap: int,
    rank_cap: int,
    desauto_path: str | None,
    tmp_dir: str | None,
    constraint: dict[str, Any],
    _resolved: dict[str, _ResolvedQuantumCode | None] | None = None,
) -> dict[str, Any]:
    tmp_dir = scratch_dir(tmp_dir)
    left_code = _finalize_quantum_code(left_raw, n_qubits=left_n_qubits, commuting=left_commuting, name="left")
    if _resolved is not None:
        _resolved["left"] = left_code
    right_code = _finalize_quantum_code(right_raw, n_qubits=right_n_qubits, commuting=right_commuting, name="right")
    if _resolved is not None:
        _resolved["right"] = right_code

    if left_code.n_qubits != right_code.n_qubits:
        return _quantum_isomorphism_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            outcome="non-isomorphic",
            method="analytic-qubit-count-mismatch",
            reason="quantum codes on different numbers of qubits cannot be isomorphic under the requested action",
            constraint=constraint,
            negative_result_certified=True,
        )
    if left_code.rank != right_code.rank:
        return _quantum_isomorphism_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            outcome="non-isomorphic",
            method="analytic-stabilizer-rank-mismatch",
            reason="unsigned stabilizer rowspaces of different ranks cannot be isomorphic",
            constraint=constraint,
            negative_result_certified=True,
        )

    identity = list(range(int(left_code.qpcm.shape[1])))
    identity_qubits = list(range(int(left_code.n_qubits)))
    # Handle n=0 and all rank-zero cases before calling positive-n constraint
    # constructors, both of which reject n<=0.
    if left_code.n_qubits == 0 or left_code.rank == 0:
        return _quantum_isomorphism_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            outcome="isomorphic",
            method="analytic-zero-stabilizer-rowspace",
            reason="rank-zero stabilizer rowspaces on the same qubits are identical",
            constraint=constraint,
            permutation_right_to_left=identity,
            qubit_permutation_right_to_left=identity_qubits,
            mapping_verified=True,
        )
    if gf2_rref_key(left_code.qpcm) == gf2_rref_key(right_code.qpcm):
        return _quantum_isomorphism_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            outcome="isomorphic",
            method="analytic-identical-stabilizer-rowspace",
            reason="the two unsigned symplectic stabilizer rowspaces are identical",
            constraint=constraint,
            permutation_right_to_left=identity,
            qubit_permutation_right_to_left=identity_qubits,
            mapping_verified=True,
        )

    peak_estimate = int(constraint["peak_dense_bytes_estimate"])
    if peak_estimate > invariant_byte_cap:
        raise QuantumCodeIsomorphismLimitError(
            "max_invariant_bytes",
            "canonical quantum-isomorphism invariant-set allocation estimate "
            f"{peak_estimate} bytes exceeds max_invariant_bytes={invariant_byte_cap}",
            required_bytes=peak_estimate,
            maximum_bytes=invariant_byte_cap,
        )
    invariant_rows = (
        qubit_permutation_invariant_rows(left_code.n_qubits)
        if action_value == "qubit-permutation"
        else tripled_identity_rows(left_code.n_qubits)
    )
    constraint = dict(constraint)
    constraint["materialized"] = True
    invariant_left, invariant_right = invariant_rows, invariant_rows
    constraint["rowspace_feed"] = False
    # Small rowspaces are fed whole (each is mapped onto the other) when no
    # constraint row lies in them, so the two invariant sets stay apart.
    words = 1 << int(left_code.rank)
    feed_bytes = 2 * words * int(left_code.qpcm.shape[1])
    if left_code.rank <= rank_cap and peak_estimate + feed_bytes <= invariant_byte_cap:
        nonzero_invariants = invariant_rows[np.asarray(invariant_rows.any(axis=1), dtype=bool)]
        overlaps_rowspace = bool(
            nonzero_invariants.size
            and (
                GF2RowSpace(left_code.qpcm).contains_many(nonzero_invariants).any()
                or GF2RowSpace(right_code.qpcm).contains_many(nonzero_invariants).any()
            )
        )
        if not overlaps_rowspace:
            left_words, right_words = (enumerate_binary_codewords(code.qpcm)[1:] for code in (left_code, right_code))
            invariant_left = np.vstack([invariant_rows, left_words]).astype(np.int8, copy=False)
            invariant_right = np.vstack([invariant_rows, right_words]).astype(np.int8, copy=False)
            constraint["rowspace_feed"] = True

    from .._finder.leon import run_leon_code_isomorphism

    try:
        backend = run_leon_code_isomorphism(
            left_code.qpcm,
            right_code.qpcm,
            invariant_left,
            invariant_right,
            desauto_path=desauto_path,
            tmp_dir=tmp_dir,
        )
    except FileNotFoundError as exc:
        if desauto_path is not None:
            raise
        return _backend_inconclusive_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            reason=f"Leon/desauto backend unavailable: {exc}",
            constraint=constraint,
        )
    except RuntimeError as exc:
        message = str(exc)
        lowered = message.lower()
        default_unavailable = desauto_path is None and (
            "rc=127" in lowered
            or "no working backend" in lowered
            or "no executable desauto" in lowered
            or "not found" in lowered
        )
        if not default_unavailable:
            raise
        return _backend_inconclusive_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            reason=message,
            constraint=constraint,
        )

    if backend.get("isomorphic") is True:
        raw_permutation = backend.get("permutation_right_to_left")
        if not isinstance(raw_permutation, list):
            raise RuntimeError("Leon reported isomorphic but returned no tripled-QPCM mapping")
        try:
            valid, permutation, qubits = _validate_resolved_mapping(
                left_code,
                right_code,
                raw_permutation,
                action=action_value,
            )
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Leon reported isomorphic but returned a mapping outside the requested physical action"
            ) from exc
        if not valid:
            raise RuntimeError("Leon reported isomorphic but returned an invalid tripled-QPCM rowspace mapping")
        return _quantum_isomorphism_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            outcome="isomorphic",
            method="leon-constrained-quantum-code-isomorphism",
            reason="Leon returned a requested-action map independently verified against both tripled QPCM rowspaces",
            constraint=constraint,
            permutation_right_to_left=permutation.tolist(),
            qubit_permutation_right_to_left=qubits.tolist(),
            mapping_verified=True,
            backend=backend,
        )
    if backend.get("isomorphic") is False and backend.get("status") == "ok" and backend.get("return_code") == 1:
        return _quantum_isomorphism_result(
            kind=kind_value,
            action=action_value,
            left=left_code,
            right=right_code,
            outcome="non-isomorphic",
            method="leon-constrained-quantum-code-isomorphism",
            reason="Leon completed the exact search over the canonical requested-action invariant set",
            constraint=constraint,
            negative_result_certified=True,
            backend=backend,
        )
    return _quantum_isomorphism_result(
        kind=kind_value,
        action=action_value,
        left=left_code,
        right=right_code,
        outcome="inconclusive",
        method="leon-constrained-quantum-code-isomorphism",
        reason="Leon returned no definitive constrained quantum-isomorphism outcome",
        constraint=constraint,
        backend=backend,
    )


__all__ = [
    "QuantumCodeIsomorphismLimitError",
    "find_quantum_code_isomorphism",
    "validate_quantum_code_isomorphism",
]
