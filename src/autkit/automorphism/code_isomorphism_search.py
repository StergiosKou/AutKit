"""Binary rowspace isomorphism through analytic checks and Leon search."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np

from .._linalg.gf2_rref import gf2_rref_key, gf2_rref_rows
from ..low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK
from ..matrix_io import coerce_binary_matrix
from ..runtime.deadline import run_bounded
from ..runtime.runtime_paths import scratch_dir
from .binary_code_helpers import enumerate_binary_codewords
from .permutation_validation import image_permutation_to_inverse_indices, validate_image_permutation


def _strict_coordinate_permutation(permutation: Iterable[int], degree: int) -> np.ndarray:
    """Return a strict zero-based coordinate permutation of `range(degree)`."""
    return validate_image_permutation(
        permutation,
        degree,
        name="permutation_right_to_left",
    )


def _nonnegative_int_option(value: object, *, name: str) -> int:
    """Return a strict nonnegative integer option, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        parsed = operator.index(cast(Any, value))
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(parsed)


def _nonnegative_timeout(value: object) -> float:
    """Return a finite nonnegative timeout (`None` is `0.0`, no limit), rejecting booleans."""
    if value is None:
        return 0.0
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("timeout_sec must be a finite non-negative real number")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout < 0.0:
        raise ValueError("timeout_sec must be a finite non-negative real number")
    return timeout


def validate_binary_code_isomorphism(
    left: object,
    right: object,
    permutation_right_to_left: Iterable[int],
) -> bool:
    """Check rowspace(right) == rowspace(left[:, p]) over GF(2).

    Args:
        left: First binary rowspace presentation.
        right: Second presentation with the same width.
        permutation_right_to_left: NumPy column permutation p.

    Returns:
        Whether the mapped rowspaces agree.

    Raises:
        ValueError: A matrix, width or permutation is invalid.
    """
    left_bin = coerce_binary_matrix(left)
    right_bin = coerce_binary_matrix(right)
    if int(left_bin.shape[1]) != int(right_bin.shape[1]):
        raise ValueError(
            "left and right codes must have the same number of columns "
            f"({int(left_bin.shape[1])} != {int(right_bin.shape[1])})"
        )
    permutation = _strict_coordinate_permutation(permutation_right_to_left, int(left_bin.shape[1]))
    return gf2_rref_key(left_bin[:, permutation]) == gf2_rref_key(right_bin)


def _isomorphism_result(
    *,
    left_cols: int | None,
    right_cols: int | None,
    left_rank: int | None,
    right_rank: int | None,
    outcome: str,
    method: str,
    reason: str,
    permutation_right_to_left: Sequence[int] | None = None,
    mapping_verified: bool = False,
    invariant_rows_scope: str = "",
    invariant_rows_count: int = 0,
    weight_enumerator_checked: bool = False,
    weight_enumerator_skip_reason: str = "",
    backend: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Build the stable result schema for `find_binary_code_isomorphism`."""
    outcome_norm = str(outcome)
    isomorphic: bool | None
    if outcome_norm == "isomorphic":
        isomorphic = True
    elif outcome_norm == "non-isomorphic":
        isomorphic = False
    elif outcome_norm == "inconclusive":
        isomorphic = None
    else:  # pragma: no cover - private constructor contract
        raise ValueError(f"unsupported isomorphism outcome {outcome!r}")

    permutation_rl = None if permutation_right_to_left is None else [int(value) for value in permutation_right_to_left]
    permutation_lr = (
        None
        if permutation_rl is None
        else image_permutation_to_inverse_indices(permutation_rl, name="permutation_right_to_left").tolist()
    )
    positive_certified = bool(isomorphic is True and mapping_verified)
    negative_certified = bool(isomorphic is False)
    search_complete = bool(positive_certified or negative_certified)
    certificate = {
        "scope": "binary-linear-code-coordinate-isomorphism",
        "mapping_verified": bool(mapping_verified),
        "positive_result_certified": positive_certified,
        "negative_result_certified": negative_certified,
        "search_complete": search_complete,
        "invariant_rows_scope": str(invariant_rows_scope),
        "invariant_rows_count": int(invariant_rows_count),
        "weight_enumerator_checked": bool(weight_enumerator_checked),
        "weight_enumerator_skip_reason": str(weight_enumerator_skip_reason),
        "reason": str(reason),
    }
    result: dict[str, Any] = {
        "status": "inconclusive" if isomorphic is None else "ok",
        "method": str(method),
        "outcome": outcome_norm,
        "isomorphic": isomorphic,
        "cols_left": None if left_cols is None else int(left_cols),
        "cols_right": None if right_cols is None else int(right_cols),
        "rank_left": None if left_rank is None else int(left_rank),
        "rank_right": None if right_rank is None else int(right_rank),
        "permutation_right_to_left": permutation_rl,
        "permutation_left_to_right": permutation_lr,
        "mapping_verified": bool(mapping_verified),
        "positive_result_certified": positive_certified,
        "negative_result_certified": negative_certified,
        "search_complete": search_complete,
        "mapping_convention": "rowspace(right) == rowspace(left[:, permutation_right_to_left])",
        "reason": str(reason),
        "weight_enumerator_checked": bool(weight_enumerator_checked),
        "weight_enumerator_skip_reason": str(weight_enumerator_skip_reason),
        "certificate": certificate,
    }
    if backend is not None:
        result["backend"] = dict(backend)
    return result


def find_binary_code_isomorphism(
    left: object,
    right: object,
    *,
    max_enumeration_rank: int = 16,
    max_invariant_bytes: int = 256 * 1024 * 1024,
    desauto_path: str | None = None,
    tmp_dir: str | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Test binary rowspace equivalence under coordinate permutations.

    Equal rowspaces and dimension mismatches are handled analytically.
    Small feeds use the full rowspace within the allocation budget.
    Ranks up to 28 can also use complete lightest spanning classes.
    The fallback feed is the universal zero word.
    Every positive map is checked against both rowspaces.

    Args:
        left: First binary rowspace presentation.
        right: Second binary rowspace presentation.
        max_enumeration_rank: Rank ceiling for the full-rowspace feed.
        max_invariant_bytes: Allocation budget for that full-rowspace feed.
        desauto_path: Desauto executable; None uses the installed executable.
        tmp_dir: Scratch directory; None uses the system temporary directory.
        timeout_sec: Search deadline in seconds; None or 0 is unbounded.

    Returns:
        A dictionary with isomorphic, outcome, reason and certificate fields.
        A positive includes a verified permutation_right_to_left.
    """
    timeout_value = _nonnegative_timeout(timeout_sec)
    rank_cap = _nonnegative_int_option(max_enumeration_rank, name="max_enumeration_rank")
    byte_cap = _nonnegative_int_option(max_invariant_bytes, name="max_invariant_bytes")
    left_bin = coerce_binary_matrix(left)
    right_bin = coerce_binary_matrix(right)
    left_cols = int(left_bin.shape[1])
    right_cols = int(right_bin.shape[1])
    meta: dict[str, int | None] = {
        "left_rank": None,
        "right_rank": None,
    }

    def expired(message: str) -> dict[str, Any]:
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=meta["left_rank"],
            right_rank=meta["right_rank"],
            outcome="inconclusive",
            method="deadline",
            reason=message,
        )

    return run_bounded(
        timeout_value,
        lambda: _find_binary_code_isomorphism(
            left_bin,
            right_bin,
            rank_cap=rank_cap,
            byte_cap=byte_cap,
            desauto_path=desauto_path,
            tmp_dir=tmp_dir,
            _meta=meta,
        ),
        expired,
    )


def _find_binary_code_isomorphism(
    left_bin: np.ndarray,
    right_bin: np.ndarray,
    *,
    rank_cap: int,
    byte_cap: int,
    desauto_path: str | None,
    tmp_dir: str | None,
    _meta: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    tmp_dir = scratch_dir(tmp_dir)
    left_cols = int(left_bin.shape[1])
    right_cols = int(right_bin.shape[1])
    left_basis = gf2_rref_rows(left_bin)
    right_basis = gf2_rref_rows(right_bin)
    left_rank = int(left_basis.shape[0])
    right_rank = int(right_basis.shape[0])
    if _meta is not None:
        _meta["left_rank"] = left_rank
        _meta["right_rank"] = right_rank
    if left_cols != right_cols:
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="non-isomorphic",
            method="analytic-width-mismatch",
            reason="binary codes of different lengths cannot be coordinate-isomorphic",
        )
    if left_rank != right_rank:
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="non-isomorphic",
            method="analytic-rank-mismatch",
            reason="binary codes of different dimensions cannot be coordinate-isomorphic",
        )

    identity = list(range(left_cols))
    if left_rank == 0:
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="isomorphic",
            method="analytic-zero-code",
            reason="all rank-zero binary codes of the same length are identical",
            permutation_right_to_left=identity,
            mapping_verified=True,
        )
    if left_rank == left_cols:
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="isomorphic",
            method="analytic-full-space",
            reason="both rowspaces are the full ambient binary space",
            permutation_right_to_left=identity,
            mapping_verified=True,
        )
    if np.array_equal(left_basis, right_basis):
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="isomorphic",
            method="analytic-identical-rowspace",
            reason="the two GF(2) rowspaces are identical",
            permutation_right_to_left=identity,
            mapping_verified=True,
        )

    weight_enumerator_checked = False
    weight_enumerator_skip_reason = ""
    invariant_scope = "universal-zero-codeword"
    vectors_left: np.ndarray = np.zeros((1, left_cols), dtype=np.int8)
    vectors_right: np.ndarray = np.zeros((1, right_cols), dtype=np.int8)
    enumerate_rowspace = left_rank <= rank_cap
    if not enumerate_rowspace:
        weight_enumerator_skip_reason = (
            f"rank {left_rank} exceeds max_enumeration_rank={rank_cap}; using the universal zero-codeword invariant"
        )
    if enumerate_rowspace:
        # Budget coexisting rowspaces, weights, sorting workspace and streamed inputs
        # before materializing 2**rank words.
        bytes_per_word_pair = 6 * max(1, left_cols) + 12 * np.dtype(np.int64).itemsize
        if left_rank >= max(1, byte_cap).bit_length():
            enumerate_rowspace = False
        else:
            row_count = 1 << left_rank
            enumerate_rowspace = row_count * bytes_per_word_pair <= byte_cap
        if not enumerate_rowspace:
            weight_enumerator_skip_reason = (
                "complete weight-enumerator materialization exceeds "
                f"max_invariant_bytes={byte_cap}; using the universal zero-codeword invariant"
            )
    if enumerate_rowspace:
        codewords_left = enumerate_binary_codewords(left_basis)
        codewords_right = enumerate_binary_codewords(right_basis)
        weights_left = np.sum(codewords_left, axis=1, dtype=np.int64)
        weights_right = np.sum(codewords_right, axis=1, dtype=np.int64)
        weight_values_left, enumerator_left = np.unique(weights_left, return_counts=True)
        weight_values_right, enumerator_right = np.unique(weights_right, return_counts=True)
        weight_enumerator_checked = True
        if not (
            np.array_equal(weight_values_left, weight_values_right)
            and np.array_equal(enumerator_left, enumerator_right)
        ):
            return _isomorphism_result(
                left_cols=left_cols,
                right_cols=right_cols,
                left_rank=left_rank,
                right_rank=right_rank,
                outcome="non-isomorphic",
                method="analytic-weight-enumerator-mismatch",
                reason="complete binary weight enumerators differ",
                invariant_rows_scope="complete-binary-rowspace",
                invariant_rows_count=int(codewords_left.shape[0]),
                weight_enumerator_checked=True,
                weight_enumerator_skip_reason="",
            )
        # Leon benefits substantially from the complete rowspace here. The
        # buffers already exist for the enumerator, so retaining only the
        # minimum class would save no peak memory and can leave too little
        # structure for a practical exact search.
        vectors_left = codewords_left
        vectors_right = codewords_right
        invariant_scope = "complete-binary-rowspace"
        del weights_left, weights_right
        del weight_values_left, weight_values_right, enumerator_left, enumerator_right
    elif left_rank <= EXHAUSTIVE_MAX_RANK:
        # The streamed enumeration gives each side's lightest classes that span
        # it, complete: an isomorphism maps one onto the other, so they are an
        # invariant feed and a count mismatch decides the question.
        from .automorphism_finder import find_low_weight_codewords

        sides = [find_low_weight_codewords(basis, timeout_sec=None) for basis in (left_basis, right_basis)]
        if all(payload.get("completion_exact") is True and rows is not None for payload, rows in sides):
            (left_payload, left_rows), (right_payload, right_rows) = sides
            if left_payload.get("weight_counts") != right_payload.get("weight_counts"):
                return _isomorphism_result(
                    left_cols=left_cols,
                    right_cols=right_cols,
                    left_rank=left_rank,
                    right_rank=right_rank,
                    outcome="non-isomorphic",
                    method="analytic-lightest-class-mismatch",
                    reason="the complete lightest spanning weight classes differ",
                    invariant_rows_scope="complete-lightest-classes",
                    invariant_rows_count=int(left_rows.shape[0]),
                    weight_enumerator_checked=False,
                    weight_enumerator_skip_reason=weight_enumerator_skip_reason,
                )
            vectors_left, vectors_right = left_rows, right_rows
            invariant_scope = "complete-lightest-classes"

    # Imported here: the Leon runner validates its permutation with this
    # module's validate_binary_code_isomorphism.
    from .._finder.leon import run_leon_code_isomorphism

    try:
        backend = run_leon_code_isomorphism(
            left_basis,
            right_basis,
            vectors_left,
            vectors_right,
            desauto_path=desauto_path,
            tmp_dir=tmp_dir,
        )
    except FileNotFoundError as exc:
        if desauto_path is not None:
            raise
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="inconclusive",
            method="leon-code-isomorphism",
            reason=f"Leon/desauto backend unavailable: {exc}",
            invariant_rows_scope=invariant_scope,
            invariant_rows_count=int(vectors_left.shape[0]),
            weight_enumerator_checked=weight_enumerator_checked,
            weight_enumerator_skip_reason=weight_enumerator_skip_reason,
        )

    if backend.get("isomorphic") is True:
        raw_permutation = backend.get("permutation_right_to_left")
        if not isinstance(raw_permutation, list) or not validate_binary_code_isomorphism(
            left_basis,
            right_basis,
            raw_permutation,
        ):
            raise RuntimeError("Leon reported isomorphic but returned no valid GF(2) rowspace mapping")
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="isomorphic",
            method="leon-code-isomorphism",
            reason="Leon returned a coordinate map verified against both GF(2) rowspaces",
            permutation_right_to_left=raw_permutation,
            mapping_verified=True,
            invariant_rows_scope=invariant_scope,
            invariant_rows_count=int(vectors_left.shape[0]),
            weight_enumerator_checked=weight_enumerator_checked,
            weight_enumerator_skip_reason=weight_enumerator_skip_reason,
            backend=backend,
        )
    if backend.get("isomorphic") is False and backend.get("status") == "ok" and backend.get("return_code") == 1:
        return _isomorphism_result(
            left_cols=left_cols,
            right_cols=right_cols,
            left_rank=left_rank,
            right_rank=right_rank,
            outcome="non-isomorphic",
            method="leon-code-isomorphism",
            reason="Leon completed an exact search over an isomorphism-invariant vector set",
            invariant_rows_scope=invariant_scope,
            invariant_rows_count=int(vectors_left.shape[0]),
            weight_enumerator_checked=weight_enumerator_checked,
            weight_enumerator_skip_reason=weight_enumerator_skip_reason,
            backend=backend,
        )
    return _isomorphism_result(
        left_cols=left_cols,
        right_cols=right_cols,
        left_rank=left_rank,
        right_rank=right_rank,
        outcome="inconclusive",
        method="leon-code-isomorphism",
        reason="Leon returned no definitive isomorphism outcome",
        invariant_rows_scope=invariant_scope,
        invariant_rows_count=int(vectors_left.shape[0]),
        weight_enumerator_checked=weight_enumerator_checked,
        weight_enumerator_skip_reason=weight_enumerator_skip_reason,
        backend=backend,
    )


__all__ = ["find_binary_code_isomorphism", "validate_binary_code_isomorphism"]
