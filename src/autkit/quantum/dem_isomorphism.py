"""Prior-preserving isomorphisms of prepared detector error models."""

from __future__ import annotations

import math
import operator
import os
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import numpy as np

from .._linalg.packing import unpack_rows
from ..automorphism.binary_code_helpers import default_memory_budget_bytes, packed_rowspace
from ..automorphism.code_isomorphism_search import validate_binary_code_isomorphism
from ..automorphism.permutation_validation import image_permutation_to_inverse_indices, validate_image_permutation
from ..runtime.deadline import run_bounded
from . import dem_matrices as _preparation
from ._circuit_classes import CircuitClassScan
from .css_code import gf2_kernel_basis
from .dem_matrices import (
    DemIsomorphismBudget,
    DemIsomorphismLimitError,
    DemPreparationReport,
    PreparedDemMatrix,
    _strict_enum_token,
)

from ..types import DemPreservation

if TYPE_CHECKING:
    from ..types import Permutation

_basis = _preparation._basis
_frozen_copy = _preparation._frozen_copy
_prepared_digest = _preparation._prepared_digest
_prepared_output_bytes = _preparation._prepared_output_bytes


def _prepared_degree(prepared: PreparedDemMatrix, *, name: str) -> int:
    """Validate the array-shape invariants needed by column operations."""
    if not isinstance(prepared, PreparedDemMatrix):
        raise TypeError(f"{name} must be a PreparedDemMatrix")
    if not isinstance(prepared.report, DemPreparationReport):
        raise TypeError(f"{name}.report must be a DemPreparationReport produced by DEM preparation")

    def require_array(value: object, *, field: str, dtype: np.dtype[Any], ndim: int) -> np.ndarray:
        if not isinstance(value, np.ndarray):
            raise TypeError(f"{name}.{field} must be a NumPy array produced by DEM preparation")
        if value.dtype != dtype:
            raise TypeError(f"{name}.{field} must have dtype {dtype.name}, got {value.dtype}")
        if value.ndim != ndim:
            raise ValueError(f"{name}.{field} must be {ndim}-dimensional")
        if value.flags.writeable:
            raise ValueError(f"{name}.{field} must be read-only; use the DEM preparation/application APIs")
        return value

    def report_integer(field: str) -> int:
        value = getattr(prepared.report, field)
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name}.report.{field} must be an integer")
        try:
            return int(operator.index(value))
        except TypeError as exc:
            raise TypeError(f"{name}.report.{field} must be an integer") from exc

    matrix = require_array(prepared.matrix, field="matrix", dtype=np.dtype(np.uint8), ndim=2)
    detector = require_array(prepared.detector_matrix, field="detector_matrix", dtype=np.dtype(np.uint8), ndim=2)
    observable = (
        None
        if prepared.observable_matrix is None
        else require_array(
            prepared.observable_matrix,
            field="observable_matrix",
            dtype=np.dtype(np.uint8),
            ndim=2,
        )
    )
    probabilities = require_array(
        prepared.probabilities,
        field="probabilities",
        dtype=np.dtype(np.float64),
        ndim=1,
    )
    offsets = require_array(
        prepared.source_offsets,
        field="source_offsets",
        dtype=np.dtype(np.int64),
        ndim=1,
    )
    indices = require_array(
        prepared.source_indices,
        field="source_indices",
        dtype=np.dtype(np.int64),
        ndim=1,
    )
    for field, binary in (
        ("matrix", matrix),
        ("detector_matrix", detector),
        ("observable_matrix", observable),
    ):
        if binary is not None and binary.size and int(np.max(binary)) > 1:
            raise ValueError(f"{name}.{field} must contain only binary values")
    degree = int(matrix.shape[1])
    if int(detector.shape[1]) != degree or (observable is not None and int(observable.shape[1]) != degree):
        raise ValueError(f"{name} component matrices must have the same degree as matrix")
    if int(probabilities.size) != degree:
        raise ValueError(f"{name}.probabilities must contain one value per prepared column")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError(f"{name}.probabilities must be finite values in [0,1]")
    if int(offsets.size) != degree + 1:
        raise ValueError(f"{name}.source_offsets must contain degree + 1 entries")
    if int(offsets[0]) != 0 or int(offsets[-1]) != int(indices.size) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError(f"{name} source offsets are not a valid compressed grouping")
    source_detectors = report_integer("source_detectors")
    source_observables = report_integer("source_observables")
    source_errors = report_integer("source_errors")
    if min(source_detectors, source_observables, source_errors) < 0:
        raise ValueError(f"{name} source counts must be non-negative")
    if np.any(indices < 0) or np.any(indices >= source_errors):
        raise ValueError(f"{name}.source_indices must refer to declared source-error ordinals")
    if report_integer("output_columns") != degree or report_integer("output_rows") != int(matrix.shape[0]):
        raise ValueError(f"{name} preparation report dimensions do not match its matrices")
    if prepared.report.row_scope not in {"detectors", "detectors-and-observables"}:
        raise ValueError(f"{name}.report has an unsupported row_scope")
    if prepared.report.duplicate_semantics not in {"mechanisms", "effect-parity"}:
        raise ValueError(f"{name}.report has unsupported duplicate_semantics")
    if not isinstance(prepared.report.rows_reduced, (bool, np.bool_)):
        raise TypeError(f"{name}.report.rows_reduced must be bool")
    report_rank_raw = prepared.report.rank
    if report_rank_raw is None:
        if prepared.report.rows_reduced:
            raise ValueError(f"{name}.report.rank is required when rows_reduced=True")
    else:
        report_rank = report_integer("rank")
        if report_rank < 0 or report_rank > min(matrix.shape):
            raise ValueError(f"{name}.report.rank is outside the prepared matrix dimensions")
        if prepared.report.rows_reduced and report_rank != int(matrix.shape[0]):
            raise ValueError(f"{name}.report.rank must equal output_rows when rows_reduced=True")
    if prepared.report.row_scope == "detectors-and-observables":
        if observable is None:
            raise ValueError(f"{name} joint-scope preparation is missing observable_matrix")
    elif observable is not None:
        raise ValueError(f"{name} detector-only preparation must not expose observable_matrix")
    return degree


def _dem_scope_comparison(
    left: PreparedDemMatrix,
    right: PreparedDemMatrix,
    *,
    preservation: DemPreservation,
) -> dict[str, Any]:
    """Disclose which prepared fields constrain the isomorphism question."""
    same_row_scope = left.report.row_scope == right.report.row_scope
    same_duplicate_semantics = left.report.duplicate_semantics == right.report.duplicate_semantics
    separate_available = bool(
        preservation == "prepared-rowspace"
        or (
            left.report.row_scope == "detectors-and-observables"
            and right.report.row_scope == "detectors-and-observables"
            and left.observable_matrix is not None
            and right.observable_matrix is not None
        )
    )
    scope_compatible = bool(same_row_scope and same_duplicate_semantics and separate_available)
    declared = {
        "source_detectors": {
            "left": int(left.report.source_detectors),
            "right": int(right.report.source_detectors),
            "equal": int(left.report.source_detectors) == int(right.report.source_detectors),
        },
        "source_observables": {
            "left": int(left.report.source_observables),
            "right": int(right.report.source_observables),
            "equal": int(left.report.source_observables) == int(right.report.source_observables),
        },
        "source_errors": {
            "left": int(left.report.source_errors),
            "right": int(right.report.source_errors),
            "equal": int(left.report.source_errors) == int(right.report.source_errors),
        },
    }
    duplicate_semantics = left.report.duplicate_semantics if same_duplicate_semantics else None
    column_semantics = (
        "source-error-mechanism"
        if duplicate_semantics == "mechanisms"
        else "merged-selected-effect-parity"
        if duplicate_semantics == "effect-parity"
        else "incompatible"
    )
    return {
        "compatible": scope_compatible,
        "preservation": preservation,
        "same_row_scope": same_row_scope,
        "same_duplicate_semantics": same_duplicate_semantics,
        "separate_rowspaces_available": separate_available,
        "left_row_scope": left.report.row_scope,
        "right_row_scope": right.report.row_scope,
        "left_duplicate_semantics": left.report.duplicate_semantics,
        "right_duplicate_semantics": right.report.duplicate_semantics,
        "column_semantics": column_semantics,
        "declared_metadata": declared,
        "declared_metadata_constrains_isomorphism": False,
    }


def _preserved_matrix_families(
    prepared: PreparedDemMatrix,
    *,
    preservation: DemPreservation,
) -> tuple[tuple[str, np.ndarray], ...]:
    """Rows spanning each preserved rowspace: the unreduced prepared rows when present, which stay sparse."""
    if preservation == "prepared-rowspace":
        return (("prepared-rowspace", np.asarray(prepared.matrix, dtype=np.uint8)),)
    if prepared.observable_matrix is None:
        raise ValueError(
            "separate detector/observable preservation requires preparation with row_scope='detectors-and-observables'"
        )
    if prepared.report.rows_reduced:
        return (
            ("detector-rowspace", np.asarray(prepared.detector_matrix, dtype=np.uint8)),
            ("observable-rowspace", np.asarray(prepared.observable_matrix, dtype=np.uint8)),
        )
    detectors = int(prepared.selected_detector_indices.size)
    return (
        ("detector-rowspace", np.asarray(prepared.matrix[:detectors], dtype=np.uint8)),
        ("observable-rowspace", np.asarray(prepared.matrix[detectors:], dtype=np.uint8)),
    )


DEFAULT_PRIOR_RTOL = 1e-12
"""Default relative tolerance of every DEM prior comparison.

Stim and DEM preparation merge mechanisms with one effect by
`p <- p*(1-q) + q*(1-p)` in double precision. The two products are
nonnegative, so a merge adds at most about `4u` relative error
(`u = 2**-53`) and carries the earlier error with a factor `|1-2q| <= 1`;
one prior merged from `N` mechanisms in two different orders differs by at
most about `4*N*u`, which is below `1e-12` for `N` up to about 2000 (a
surface-code memory shows `1.5e-16`). Priors of distinct noise channels
differ by far more than `1e-12` relative.
"""

DEFAULT_PRIOR_ATOL = 0.0
"""Default absolute tolerance of every DEM prior comparison: a zero prior matches only zero."""


def _probability_tolerances(atol: object, rtol: object) -> tuple[float, float]:
    values: list[float] = []
    for name, value in (("probability_atol", atol), ("probability_rtol", rtol)):
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a finite non-negative number")
        try:
            parsed = float(cast(Any, value))
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a finite non-negative number") from exc
        if not math.isfinite(parsed) or parsed < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
        values.append(parsed)
    return values[0], values[1]


def _probability_match_mask(
    left_reordered: np.ndarray,
    right: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> np.ndarray:
    """Return the symmetric tolerance comparison of corresponding priors."""
    difference = np.abs(left_reordered - right)
    scale = np.maximum(np.abs(left_reordered), np.abs(right))
    return np.asarray(difference <= atol + rtol * scale, dtype=np.bool_)


def _prior_classes(
    priors: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Group priors into tolerance classes.

    The sorted values split wherever two consecutive values differ beyond
    the tolerance. When every class has its extremes within tolerance, two
    priors match exactly when they share a class (the rule
    `abs(a-b) <= atol + rtol*max(a, b)` only loosens with the larger value),
    so the classes are exact colors for the tolerance rule.

    Returns:
        The class of each prior (`int64`, numbered by increasing value) and
        `None`, or the labels and the extremes `(low, high)` of the first
        class whose extremes differ beyond tolerance: a chain of close
        values that does not group unambiguously.
    """
    values = np.asarray(priors, dtype=np.float64) + 0.0  # -0.0 becomes +0.0
    labels = np.zeros(values.size, dtype=np.int64)
    if values.size == 0:
        return labels, None
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    # A new class starts at every value beyond tolerance of the one before it.
    starts = np.concatenate(([True], ~_probability_match_mask(ordered[:-1], ordered[1:], atol=atol, rtol=rtol)))
    labels[order] = np.cumsum(starts) - 1
    first_index = np.flatnonzero(starts)
    last_index = np.append(first_index[1:], values.size) - 1
    spread = ~_probability_match_mask(ordered[first_index], ordered[last_index], atol=atol, rtol=rtol)
    if spread.any():
        first = int(np.argmax(spread))
        return labels, (float(ordered[first_index[first]]), float(ordered[last_index[first]]))
    return labels, None


def _paired_prior_classes(
    left: np.ndarray,
    right: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Tolerance classes of both sides' priors, numbered alike.

    Raises:
        ValueError: The priors form a chain of close values whose extremes
            differ beyond the tolerance, so no grouping is exact.
    """
    labels, ambiguous = _prior_classes(np.concatenate((left, right)), atol=atol, rtol=rtol)
    if ambiguous is not None:
        low, high = ambiguous
        raise ValueError(
            f"priors {low!r} .. {high!r} form a chain of values each within tolerance of the next "
            f"(probability_atol={atol!r}, probability_rtol={rtol!r}) whose ends differ beyond it; "
            "no grouping of the priors is exact, so choose a smaller or a larger tolerance"
        )
    return labels[: left.size], labels[left.size :]


def _class_counts_match(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.array_equal(np.sort(left), np.sort(right)))


def _probability_comparison(atol: float, rtol: float) -> dict[str, object]:
    return {
        "semantics": "exact-numeric" if atol == 0.0 and rtol == 0.0 else "symmetric-isclose",
        "atol": atol,
        "rtol": rtol,
        "formula": "abs(a-b) <= atol + rtol*max(abs(a),abs(b))",
    }


def validate_dem_isomorphism(
    left: PreparedDemMatrix,
    right: PreparedDemMatrix,
    permutation_right_to_left: Permutation,
    *,
    preservation: DemPreservation = "prepared-rowspace",
    probability_atol: float = DEFAULT_PRIOR_ATOL,
    probability_rtol: float = DEFAULT_PRIOR_RTOL,
) -> dict[str, Any]:
    """Check a prepared-DEM column map and its priors.

    Mapping direction, prior matching and preparation scope follow the guide's
    detector-error-model contract.

    Args:
        left: Canonical payload from DEM preparation or column permutation.
        right: Second prepared payload with the same column degree.
        permutation_right_to_left: Distinct zero-based column indices.
        preservation: "prepared-rowspace" or
            "detector-and-observable-rowspaces".
        probability_atol: Absolute prior tolerance.
        probability_rtol: Relative prior tolerance.

    Returns:
        A dictionary with valid, scope_compatible, structural_isomorphism,
        probabilities_match, probabilities_match_exact (float64 equality,
        including equality of signed zeros), and probability_multisets_match
        (whether priors can pair within tolerance; None for ambiguous chains).
        Incompatible scopes return valid=False with unset component verdicts.

    Raises:
        ValueError: A payload, option or permutation is invalid.
    """
    left_degree = _prepared_degree(left, name="left")
    right_degree = _prepared_degree(right, name="right")
    preservation_mode = cast(
        DemPreservation,
        _strict_enum_token(
            preservation,
            name="preservation",
            allowed=("prepared-rowspace", "detector-and-observable-rowspaces"),
        ),
    )
    atol, rtol = _probability_tolerances(probability_atol, probability_rtol)
    # The map is checked before any scope verdict, so a malformed map always raises.
    if left_degree != right_degree:
        raise ValueError(f"left and right prepared degrees differ ({left_degree} != {right_degree})")
    permutation = validate_image_permutation(
        permutation_right_to_left,
        left_degree,
        name="permutation_right_to_left",
    )
    scope = _dem_scope_comparison(left, right, preservation=preservation_mode)
    if not bool(scope["compatible"]):
        return {
            "valid": False,
            "scope_compatible": False,
            "structural_isomorphism": None,
            "probabilities_match": None,
            "probabilities_match_exact": None,
            "probability_multisets_match": None,
            "permutation_right_to_left": None,
            "permutation_left_to_right": None,
            "mapping_convention": "rowspace(right) == rowspace(left[:, permutation_right_to_left])",
            "preservation": preservation_mode,
            "scope_comparison": scope,
            "full_prepared_dem_prior_isomorphism_certified": False,
            "full_dem_isomorphism_certified": False,
            "reason_not_full_dem": (
                "detector coordinates, instruction tags, source provenance identities, and physical-error "
                "identity are outside the modeled comparison"
            ),
        }
    structural_by_family: dict[str, bool] = {}
    for (left_name, left_matrix), (_right_name, right_matrix) in zip(
        _preserved_matrix_families(left, preservation=preservation_mode),
        _preserved_matrix_families(right, preservation=preservation_mode),
        strict=True,
    ):
        structural_by_family[left_name] = validate_binary_code_isomorphism(
            left_matrix,
            right_matrix,
            permutation.tolist(),
        )
    structural = all(structural_by_family.values())
    left_probabilities = np.asarray(left.probabilities, dtype=np.float64)[permutation]
    right_probabilities = np.asarray(right.probabilities, dtype=np.float64)
    probability_mask = _probability_match_mask(
        left_probabilities,
        right_probabilities,
        atol=atol,
        rtol=rtol,
    )
    probabilities_match = bool(np.all(probability_mask))
    probabilities_match_exact = bool(np.array_equal(left_probabilities, right_probabilities))
    all_labels, ambiguous = _prior_classes(
        np.concatenate((np.asarray(left.probabilities), right_probabilities)), atol=atol, rtol=rtol
    )
    probability_multisets_match = (
        None if ambiguous is not None else _class_counts_match(all_labels[:left_degree], all_labels[left_degree:])
    )
    inverse = image_permutation_to_inverse_indices(permutation)
    valid = bool(structural and probabilities_match)
    return {
        "valid": valid,
        "scope_compatible": True,
        "structural_isomorphism": structural,
        "structural_by_family": structural_by_family,
        "probabilities_match": probabilities_match,
        "probabilities_match_exact": probabilities_match_exact,
        "probability_multisets_match": probability_multisets_match,
        "probability_mismatch_count": int(np.count_nonzero(~probability_mask)),
        "probability_max_abs_difference": (
            float(np.max(np.abs(left_probabilities - right_probabilities))) if left_degree else 0.0
        ),
        "probability_comparison": _probability_comparison(atol, rtol),
        "permutation_right_to_left": [int(value) for value in permutation.tolist()],
        "permutation_left_to_right": [int(value) for value in inverse.tolist()],
        "mapping_convention": "rowspace(right) == rowspace(left[:, permutation_right_to_left])",
        "preservation": preservation_mode,
        "scope_comparison": scope,
        "full_prepared_dem_prior_isomorphism_certified": valid,
        "full_dem_isomorphism_certified": False,
        "reason_not_full_dem": (
            "detector coordinates, instruction tags, source provenance identities, and physical-error "
            "identity are outside the modeled comparison"
        ),
    }


def apply_dem_column_permutation(
    prepared: PreparedDemMatrix,
    permutation_right_to_left: Permutation,
) -> PreparedDemMatrix:
    """Reindex a prepared DEM's columns and provenance together.

    Args:
        prepared: `PreparedDemMatrix` to permute.
        permutation_right_to_left: Column index array selecting the output column order.

    Returns:
        New `PreparedDemMatrix` with permuted read-only arrays, priors, source
        provenance and recomputed canonical bases.

    Raises:
        ValueError: `prepared` or `permutation_right_to_left` is invalid.
    """
    degree = _prepared_degree(prepared, name="prepared")
    permutation = validate_image_permutation(
        permutation_right_to_left,
        degree,
        name="permutation_right_to_left",
    )
    matrix_permuted = np.asarray(prepared.matrix, dtype=np.uint8)[:, permutation]
    matrix = _basis(matrix_permuted) if prepared.report.rows_reduced else matrix_permuted
    detector_matrix = _basis(np.asarray(prepared.detector_matrix, dtype=np.uint8)[:, permutation])
    observable_matrix = (
        None
        if prepared.observable_matrix is None
        else _basis(np.asarray(prepared.observable_matrix, dtype=np.uint8)[:, permutation])
    )
    probabilities = np.asarray(prepared.probabilities, dtype=np.float64)[permutation]
    offsets: np.ndarray = np.zeros(degree + 1, dtype=np.int64)
    reordered_sources: list[int] = []
    source_offsets = np.asarray(prepared.source_offsets, dtype=np.int64)
    source_indices = np.asarray(prepared.source_indices, dtype=np.int64)
    for output_column, input_column in enumerate(permutation.tolist()):
        start = int(source_offsets[input_column])
        stop = int(source_offsets[input_column + 1])
        reordered_sources.extend(int(value) for value in source_indices[start:stop])
        offsets[output_column + 1] = len(reordered_sources)
    indices = np.asarray(reordered_sources, dtype=np.int64)

    matrix = _frozen_copy(matrix, dtype=np.uint8)
    detector_matrix = _frozen_copy(detector_matrix, dtype=np.uint8)
    observable_matrix = None if observable_matrix is None else _frozen_copy(observable_matrix, dtype=np.uint8)
    probabilities = _frozen_copy(probabilities, dtype=np.float64)
    offsets = _frozen_copy(offsets, dtype=np.int64)
    indices = _frozen_copy(indices, dtype=np.int64)
    structural_sha256 = _prepared_digest(
        row_scope=prepared.report.row_scope,
        duplicate_semantics=prepared.report.duplicate_semantics,
        boundary_policy=prepared.report.boundary_policy,
        source_detectors=prepared.report.source_detectors,
        source_observables=prepared.report.source_observables,
        source_errors=prepared.report.source_errors,
        matrix=matrix,
        detector_matrix=detector_matrix,
        observable_matrix=observable_matrix,
        probabilities=probabilities,
        source_offsets=offsets,
        source_indices=indices,
        selected_detectors=prepared.selected_detector_indices,
    )
    report = replace(
        prepared.report,
        output_rows=int(matrix.shape[0]),
        rank=int(matrix.shape[0]) if prepared.report.rows_reduced else None,
        output_bytes=_prepared_output_bytes(
            matrix,
            detector_matrix,
            observable_matrix,
            probabilities,
            offsets,
            indices,
            prepared.selected_detector_indices,
        ),
        structural_sha256=structural_sha256,
    )
    return PreparedDemMatrix(
        matrix=matrix,
        detector_matrix=detector_matrix,
        observable_matrix=observable_matrix,
        probabilities=probabilities,
        source_offsets=offsets,
        source_indices=indices,
        selected_detector_indices=prepared.selected_detector_indices,
        selected_detector_coordinates=prepared.selected_detector_coordinates,
        report=report,
    )


def _canonical_family_bases(
    families: tuple[tuple[str, np.ndarray], ...],
) -> tuple[tuple[str, np.ndarray], ...]:
    """Canonicalize preserved rowspaces once for analytic and graph checks."""
    return tuple((name, _basis(np.asarray(matrix, dtype=np.uint8))) for name, matrix in families)


_GRAPH_METHOD = "prior-colored-invariant-incidence"
_Representation: TypeAlias = Literal["rowspace", "dual-rowspace", "circuit-classes"]
# One incidence group: word index of each incidence, its column, and the word count.
_Incidences: TypeAlias = tuple[np.ndarray, np.ndarray, int]


def _whole_space_rank(rank: int, degree: int) -> int | None:
    """The rank enumerated whole for one family, or `None` when its circuit classes are used.

    The lower-rank of the rowspace and its orthogonal rowspace is enumerated
    whole when it has at most `2 * degree` words, so its graph stays linear
    in the degree; a larger family uses its spanning circuit classes.
    """
    enumerated = min(rank, degree - rank)
    return enumerated if (1 << enumerated) <= 2 * degree else None


def _whole_space_incidences(basis: np.ndarray, *, degree: int) -> _Incidences:
    """Every nonzero word of the rowspace of `basis`, as incidences in binary-reflected Gray order."""
    gray = np.arange(1, 1 << int(basis.shape[0]), dtype=np.int64)
    words = unpack_rows(packed_rowspace(np.asarray(basis, dtype=np.uint8))[gray ^ (gray >> 1)], column_count=degree)
    word_index, columns = np.nonzero(words)
    return word_index.astype(np.int64), columns.astype(np.int64), int(gray.size)


def _circuit_incidences(circuits: np.ndarray, *, degree: int, hub_node: int) -> _Incidences:
    """The incidences of circuits over scan entities; entity `degree + k` is the vertex `hub_node + k`."""
    count, size = (int(value) for value in circuits.shape)
    vertices = circuits.reshape(-1)
    vertices = np.where(vertices >= degree, vertices - degree + hub_node, vertices)
    return np.repeat(np.arange(count, dtype=np.int64), size), vertices, count


# The parallel column classes of one family: class `k` is `members[offsets[k]:offsets[k + 1]]`.
_ParallelClasses: TypeAlias = tuple[np.ndarray, np.ndarray]


def _prior_colored_graph(
    labels: np.ndarray, groups: list[_Incidences], *, color_base: int, hubs: list[_ParallelClasses]
) -> dict[str, object]:
    """Column vertices colored by prior class, a hub per parallel class, then one vertex per word.

    Each family's hubs share one color, adjacent to their class's columns;
    each word group has its own color, adjacent to its columns and hubs.
    """
    degree = int(labels.size)
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    colors = labels.tolist()
    node = degree
    for family, (offsets, members) in enumerate(hubs):
        count = int(offsets.size) - 1
        if count <= 0:
            continue
        sources.append(np.repeat(np.arange(count, dtype=np.int64), np.diff(offsets)) + node)
        targets.append(members)
        colors.extend([color_base + len(groups) + family] * count)
        node += count
    for group, (word_index, columns, count) in enumerate(groups):
        sources.append(word_index + node)
        targets.append(columns)
        colors.extend([color_base + group] * count)
        node += count
    edges = list(
        zip(
            np.concatenate(sources).tolist() if sources else [],
            np.concatenate(targets).tolist() if targets else [],
            strict=True,
        )
    )
    return {
        "n_vertices": node,
        "edges": edges,
        "colors": colors,
        "variable_nodes": list(range(degree)),
        "check_nodes": list(range(degree, node)),
    }


def _dem_isomorphism_result(
    *,
    outcome: Literal["isomorphic", "non-isomorphic", "inconclusive", "incompatible-scope"],
    reason: str,
    method: str = _GRAPH_METHOD,
    preservation: DemPreservation,
    scope_comparison: dict[str, Any],
    probability_comparison: dict[str, object],
    structural_isomorphism: bool | None,
    probabilities_match: bool | None,
    probability_multisets_match: bool | None,
    permutation_right_to_left: list[int] | None = None,
    permutation_left_to_right: list[int] | None = None,
    validation: dict[str, Any] | None = None,
    negative_result_certified: bool = False,
    graph_metrics: dict[str, Any] | None = None,
    backend: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Build the stable scoped result for prepared-DEM comparison."""
    isomorphic: bool | None
    if outcome == "isomorphic":
        isomorphic = True
    elif outcome == "non-isomorphic":
        isomorphic = False
    else:
        isomorphic = None
    positive_certified = bool(
        isomorphic is True
        and validation is not None
        and validation.get("full_prepared_dem_prior_isomorphism_certified") is True
    )
    negative_certified = bool(isomorphic is False and negative_result_certified)
    search_complete = bool(positive_certified or negative_certified)
    modeled_scope = (
        "prepared-rowspace-and-column-priors"
        if preservation == "prepared-rowspace"
        else "separate-detector-observable-rowspaces-and-column-priors"
    )
    certificate = {
        "scope": modeled_scope,
        "scope_compatible": bool(scope_comparison.get("compatible", False)),
        "mapping_verified": positive_certified,
        "positive_result_certified": positive_certified,
        "negative_result_certified": negative_certified,
        "search_complete": search_complete,
        "probability_comparison": probability_comparison,
        "full_prepared_dem_prior_isomorphism_certified": positive_certified,
        "prepared_dem_prior_nonisomorphism_certified": negative_certified,
        "full_dem_isomorphism_certified": False,
        "reason_not_full_dem": (
            "detector coordinates, instruction tags, source provenance identities, and physical-error "
            "identity are outside the modeled comparison"
        ),
        "reason": reason,
    }
    result: dict[str, Any] = {
        "status": "ok"
        if isomorphic is not None
        else "incompatible"
        if outcome == "incompatible-scope"
        else "inconclusive",
        "method": method,
        "outcome": outcome,
        "reason": reason,
        "isomorphic": isomorphic,
        "structural_isomorphism": structural_isomorphism,
        "probabilities_match": probabilities_match,
        "probability_multisets_match": probability_multisets_match,
        "probability_comparison": probability_comparison,
        "preservation": preservation,
        "scope_comparison": scope_comparison,
        "permutation_right_to_left": permutation_right_to_left,
        "permutation_left_to_right": permutation_left_to_right,
        "mapping_convention": "rowspace(right) == rowspace(left[:, permutation_right_to_left])",
        "mapping_verified": positive_certified,
        "positive_result_certified": positive_certified,
        "negative_result_certified": negative_certified,
        "search_complete": search_complete,
        "certificate": certificate,
        "validation": validation,
        "full_prepared_dem_prior_isomorphism_certified": positive_certified,
        "full_dem_isomorphism_certified": False,
    }
    if graph_metrics is not None:
        result["graph"] = dict(graph_metrics)
        certificate["incidence_family_representations"] = graph_metrics.get("family_representations")
    if backend is not None:
        result["backend"] = dict(backend)
    return result


def find_dem_isomorphism(
    left: PreparedDemMatrix,
    right: PreparedDemMatrix,
    *,
    preservation: DemPreservation = "prepared-rowspace",
    probability_atol: float = DEFAULT_PRIOR_ATOL,
    probability_rtol: float = DEFAULT_PRIOR_RTOL,
    budget: DemIsomorphismBudget | None = None,
    graph_aut_bin: str | os.PathLike[str] | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Find a prior-preserving map between prepared detector error models.

    Complete word sets or spanning circuit classes constrain an incidence graph.
    Traces searches for a side swap, which is checked against both models.
    Small analytic cases are decided directly.

    Args:
        left: First prepared DEM.
        right: Second prepared DEM.
        preservation: "prepared-rowspace" or
            "detector-and-observable-rowspaces".
        probability_atol: Absolute prior tolerance.
        probability_rtol: Relative prior tolerance.
        budget: Memory and generator limits; None uses defaults.
        graph_aut_bin: Graph helper path; None resolves the installed helper
            and yields inconclusive if missing. An explicit missing path raises.
        timeout_sec: Search deadline in seconds; None or 0 is unbounded.

    Returns:
        A dictionary with isomorphic (True, False or None), outcome, method, reason,
        scope and prior comparisons. A positive includes a verified
        permutation_right_to_left. A deadline is inconclusive.

    Raises:
        ValueError: Prior tolerance classes are ambiguous or inputs are invalid.
        DemIsomorphismLimitError: A phase exceeds the memory budget.
    """
    atol, rtol = _probability_tolerances(probability_atol, probability_rtol)

    def expired(message: str) -> dict[str, Any]:
        return _dem_isomorphism_result(
            outcome="inconclusive",
            reason=message,
            method="deadline",
            preservation=preservation,
            scope_comparison=_dem_scope_comparison(left, right, preservation=preservation),
            probability_comparison=_probability_comparison(atol, rtol),
            structural_isomorphism=None,
            probabilities_match=None,
            probability_multisets_match=None,
        )

    return run_bounded(
        timeout_sec,
        lambda: _find_dem_isomorphism(
            left,
            right,
            preservation=preservation,
            atol=atol,
            rtol=rtol,
            budget=budget,
            graph_aut_bin=(None if graph_aut_bin is None else os.fspath(graph_aut_bin)),
        ),
        expired,
    )


def _find_dem_isomorphism(
    left: PreparedDemMatrix,
    right: PreparedDemMatrix,
    *,
    preservation: DemPreservation,
    atol: float,
    rtol: float,
    budget: DemIsomorphismBudget | None,
    graph_aut_bin: str | None,
) -> dict[str, Any]:
    left_degree = _prepared_degree(left, name="left")
    right_degree = _prepared_degree(right, name="right")
    preservation_mode = cast(
        DemPreservation,
        _strict_enum_token(
            preservation,
            name="preservation",
            allowed=("prepared-rowspace", "detector-and-observable-rowspaces"),
        ),
    )
    limits = DemIsomorphismBudget() if budget is None else budget
    if not isinstance(limits, DemIsomorphismBudget):
        raise TypeError("budget must be a DemIsomorphismBudget")
    comparison = _probability_comparison(atol, rtol)
    scope = _dem_scope_comparison(left, right, preservation=preservation_mode)

    def result(**fields: Any) -> dict[str, Any]:
        return _dem_isomorphism_result(
            preservation=preservation_mode, scope_comparison=scope, probability_comparison=comparison, **fields
        )

    if not bool(scope["compatible"]):
        return result(
            outcome="incompatible-scope",
            reason="row_scope and duplicate_semantics must match, and separate preservation requires joint scope",
            method="analytic-scope-check",
            structural_isomorphism=None,
            probabilities_match=None,
            probability_multisets_match=None,
        )
    if left_degree != right_degree:
        return result(
            outcome="non-isomorphic",
            reason=f"prepared column counts differ ({left_degree} != {right_degree})",
            method="analytic-degree-mismatch",
            structural_isomorphism=False,
            probabilities_match=False,
            probability_multisets_match=False,
            negative_result_certified=True,
        )
    left_labels, right_labels = _paired_prior_classes(
        np.asarray(left.probabilities, dtype=np.float64),
        np.asarray(right.probabilities, dtype=np.float64),
        atol=atol,
        rtol=rtol,
    )
    if not _class_counts_match(left_labels, right_labels):
        return result(
            outcome="non-isomorphic",
            reason="the column priors cannot be paired within tolerance: a prior class has more columns on one side",
            method="analytic-prior-multiset-mismatch",
            structural_isomorphism=None,
            probabilities_match=False,
            probability_multisets_match=False,
            negative_result_certified=True,
        )
    left_rows = _preserved_matrix_families(left, preservation=preservation_mode)
    right_rows = _preserved_matrix_families(right, preservation=preservation_mode)
    left_families = _canonical_family_bases(left_rows)
    right_families = _canonical_family_bases(right_rows)
    ranks = [int(basis.shape[0]) for _name, basis in left_families]
    right_ranks = [int(basis.shape[0]) for _name, basis in right_families]
    if ranks != right_ranks:
        return result(
            outcome="non-isomorphic",
            reason=f"preserved rowspace ranks differ ({ranks} != {right_ranks})",
            method="analytic-rank-mismatch",
            structural_isomorphism=False,
            probabilities_match=None,
            probability_multisets_match=True,
            negative_result_certified=True,
        )

    def validated(permutation_right_to_left: list[int], **fields: Any) -> dict[str, Any]:
        validation = validate_dem_isomorphism(
            left,
            right,
            permutation_right_to_left,
            preservation=preservation_mode,
            probability_atol=atol,
            probability_rtol=rtol,
        )
        if validation.get("valid") is not True:
            raise RuntimeError("the found column map failed prepared DEM validation")
        return result(
            outcome="isomorphic",
            structural_isomorphism=True,
            probabilities_match=True,
            probability_multisets_match=True,
            permutation_right_to_left=permutation_right_to_left,
            permutation_left_to_right=validation["permutation_left_to_right"],
            validation=validation,
            **fields,
        )

    if np.array_equal(left_labels, right_labels) and all(
        np.array_equal(left_basis, right_basis)
        for (_left_name, left_basis), (_right_name, right_basis) in zip(left_families, right_families, strict=True)
    ):
        return validated(
            list(range(left_degree)),
            reason="the identity column map preserves every selected rowspace and prior",
            method="analytic-identity-map",
        )
    if all(rank in {0, left_degree} for rank in ranks):
        buckets: dict[int, deque[int]] = {}
        for index, label in enumerate(left_labels.tolist()):
            buckets.setdefault(label, deque()).append(index)
        return validated(
            [buckets[label].popleft() for label in right_labels.tolist()],
            reason="every selected rowspace is zero or the full coordinate space; prior classes define a map",
            method="analytic-trivial-rowspaces",
        )

    max_bytes = default_memory_budget_bytes() if limits.max_bytes is None else int(limits.max_bytes)
    left_groups: list[_Incidences] = []
    right_groups: list[_Incidences] = []
    left_hubs: list[_ParallelClasses] = []
    right_hubs: list[_ParallelClasses] = []
    disclosure: list[dict[str, object]] = []
    for (name, left_family_rows), (_right_name, right_family_rows), (_n, left_basis), (_m, right_basis) in zip(
        left_rows, right_rows, left_families, right_families, strict=True
    ):
        rank = int(left_basis.shape[0])
        enumerated = _whole_space_rank(rank, left_degree)
        if enumerated is not None:
            representation: _Representation = "rowspace" if rank <= left_degree - rank else "dual-rowspace"
            if representation == "dual-rowspace":
                # gf2_kernel_basis keeps the reduced rows and the kernel rows.
                kernel_bytes = 2 * (32 * left_degree * left_degree + 8 * rank * left_degree)
                if kernel_bytes > max_bytes:
                    raise DemIsomorphismLimitError(
                        "max_bytes",
                        f"the orthogonal rowspace bases need about {kernel_bytes} bytes; max_bytes={max_bytes}",
                    )
                left_basis = _basis(gf2_kernel_basis(left_basis, width=left_degree))
                right_basis = _basis(gf2_kernel_basis(right_basis, width=left_degree))
            table_bytes = 2 * (1 << enumerated) * left_degree
            if table_bytes > max_bytes:
                raise DemIsomorphismLimitError(
                    "max_bytes",
                    f"the two {name} word tables need {table_bytes} bytes; max_bytes={max_bytes}",
                )
            left_words = _whole_space_incidences(left_basis, degree=left_degree)
            right_words = _whole_space_incidences(right_basis, degree=left_degree)
            if left_words[0].size != right_words[0].size:
                return result(
                    outcome="non-isomorphic",
                    reason=f"the {name} words have different total weights",
                    method="analytic-codeword-incidence-mismatch",
                    structural_isomorphism=False,
                    probabilities_match=None,
                    probability_multisets_match=True,
                    negative_result_certified=True,
                )
            left_groups.append(left_words)
            right_groups.append(right_words)
            disclosure.append(
                {
                    "name": name,
                    "preserved_rank": rank,
                    "representation": representation,
                    "enumerated_rank": enumerated,
                    "word_nodes": left_words[2],
                    "incidences": int(left_words[0].size),
                    "circuit_classes": [],
                }
            )
            continue
        # The two scans run side by side beside the word groups already kept.
        kept_bytes = sum(int(words.nbytes) + int(columns.nbytes) for words, columns, _ in left_groups + right_groups)
        kept_bytes += sum(int(offsets.nbytes) + int(members.nbytes) for offsets, members in left_hubs + right_hubs)
        scan_bytes = (max_bytes - kept_bytes) // 2
        if scan_bytes <= 0:
            raise DemIsomorphismLimitError(
                "max_bytes", f"the {name} circuit scans have no room beside {kept_bytes} bytes; max_bytes={max_bytes}"
            )
        left_scan = CircuitClassScan(left_family_rows, max_bytes=scan_bytes)
        right_scan = CircuitClassScan(right_family_rows, max_bytes=scan_bytes)
        left_sizes = np.sort(np.diff(left_scan.parallel_offsets))
        if not np.array_equal(left_sizes, np.sort(np.diff(right_scan.parallel_offsets))):
            return result(
                outcome="non-isomorphic",
                reason=f"the {name} parallel column classes (equal columns) have different sizes",
                method="analytic-circuit-class-mismatch",
                structural_isomorphism=False,
                probabilities_match=None,
                probability_multisets_match=True,
                negative_result_certified=True,
            )
        hub_node = left_degree + sum(int(offsets.size) - 1 for offsets, _members in left_hubs)
        left_hubs.append((left_scan.parallel_offsets, left_scan.parallel_members))
        right_hubs.append((right_scan.parallel_offsets, right_scan.parallel_members))
        classes: list[dict[str, int]] = []
        while not left_scan.complete:
            left_circuits = left_scan.next_class()
            right_circuits = right_scan.next_class()
            if left_circuits.shape[0] != right_circuits.shape[0] or left_scan.dimension != right_scan.dimension:
                return result(
                    outcome="non-isomorphic",
                    reason=(
                        f"the {name} circuit classes differ: size {left_scan.size} has "
                        f"{left_circuits.shape[0]} and {right_circuits.shape[0]} circuits outside the span "
                        "of the smaller ones"
                    ),
                    method="analytic-circuit-class-mismatch",
                    structural_isomorphism=False,
                    probabilities_match=None,
                    probability_multisets_match=True,
                    negative_result_certified=True,
                )
            if left_circuits.shape[0]:
                left_groups.append(_circuit_incidences(left_circuits, degree=left_degree, hub_node=hub_node))
                right_groups.append(_circuit_incidences(right_circuits, degree=left_degree, hub_node=hub_node))
                classes.append({"size": left_scan.size, "circuits": int(left_circuits.shape[0])})
        disclosure.append(
            {
                "name": name,
                "preserved_rank": rank,
                "representation": "circuit-classes",
                "enumerated_rank": None,
                "word_nodes": sum(entry["circuits"] for entry in classes),
                "incidences": sum(entry["size"] * entry["circuits"] for entry in classes),
                "circuit_classes": classes,
                "parallel_column_classes": int(left_sizes.size),
                "parallel_columns": int(left_sizes.sum()),
            }
        )

    side_vertices = left_degree + sum(count for _words, _columns, count in left_groups)
    side_incidences = sum(int(columns.size) for _words, columns, _count in left_groups)
    side_vertices += sum(int(offsets.size) - 1 for offsets, _members in left_hubs)
    side_incidences += sum(int(members.size) for _offsets, members in left_hubs)
    union_vertices = 2 * side_vertices + 2
    union_edges = 2 * side_incidences + 2 * side_vertices
    # The side graphs, the anchored union, the backend's normalized edge list
    # and a native or helper-process copy can coexist: 512 bytes per edge and
    # 128 per vertex cover their Python tuples and lists.
    graph_bytes = 512 * union_edges + 128 * union_vertices
    if graph_bytes > max_bytes:
        raise DemIsomorphismLimitError(
            "max_bytes",
            f"the anchored incidence graph ({union_vertices} vertices, {union_edges} edges) needs about "
            f"{graph_bytes} bytes; max_bytes={max_bytes}",
        )
    # Each captured generator is a permutation of the union vertices, held
    # natively, as Python lists and as int64 arrays.
    generator_entry_bytes = 128
    max_generators = min(limits.max_generators, max_bytes // (generator_entry_bytes * union_vertices))
    if max_generators < 1:
        raise DemIsomorphismLimitError(
            "max_bytes",
            f"one graph generator needs about {generator_entry_bytes * union_vertices} bytes; max_bytes={max_bytes}",
        )
    graph_metrics = {
        "family_representations": {"left": disclosure, "right": disclosure},
        "union_vertices": union_vertices,
        "union_edges": union_edges,
        "graph_bytes_estimate": graph_bytes,
        "max_bytes": max_bytes,
        "max_generators_requested": limits.max_generators,
        "max_generators_effective": max_generators,
        "generator_bytes_estimate": generator_entry_bytes * union_vertices * max_generators,
    }
    color_base = int(max(int(left_labels.max()), int(right_labels.max())) + 1) if left_degree else 0
    left_graph = _prior_colored_graph(left_labels, left_groups, color_base=color_base, hubs=left_hubs)
    right_graph = _prior_colored_graph(right_labels, right_groups, color_base=color_base, hubs=right_hubs)
    del left_groups, right_groups, left_hubs, right_hubs

    from .._finder.graph import (
        _build_anchored_union_graph,
        _extract_local_mapping_from_perm,
        _find_anchor_swap_perm_from_generators,
    )
    from ..automorphism.graph_automorphism_backends import run_nauty_automorphism

    union = _build_anchored_union_graph(left_graph, right_graph)
    del left_graph, right_graph
    try:
        backend = run_nauty_automorphism(
            cast(int, union["n_vertices"]),
            cast(Sequence[tuple[int, int]], union["edges"]),
            cast(Sequence[int], union["colors"]),
            graph_aut_bin=graph_aut_bin,
            capture_generators=True,
            max_generators=max_generators,
            validate_generators=True,
            recompute_exact_order=False,
        )
    except FileNotFoundError as exc:
        if graph_aut_bin is not None:
            raise
        return result(
            outcome="inconclusive",
            reason=f"native graph-automorphism backend unavailable: {exc}",
            structural_isomorphism=None,
            probabilities_match=None,
            probability_multisets_match=True,
            graph_metrics=graph_metrics,
        )
    generators = backend.get("generators", [])
    if not isinstance(generators, list):
        generators = []
    swap = _find_anchor_swap_perm_from_generators(
        generators,
        n_vertices=cast(int, union["n_vertices"]),
        left_anchor=cast(int, union["left_anchor"]),
        right_anchor=cast(int, union["right_anchor"]),
    )
    permutation_left_to_right: list[int] | None = None
    if swap is not None:
        permutation_left_to_right = _extract_local_mapping_from_perm(
            cast(Sequence[int], swap),
            left_nodes=cast(Sequence[int], union["left_variable_nodes"]),
            right_nodes=cast(Sequence[int], union["right_variable_nodes"]),
        )
        if permutation_left_to_right is None:
            inverse_swap = image_permutation_to_inverse_indices(swap)
            permutation_left_to_right = _extract_local_mapping_from_perm(
                cast(Sequence[int], inverse_swap),
                left_nodes=cast(Sequence[int], union["left_variable_nodes"]),
                right_nodes=cast(Sequence[int], union["right_variable_nodes"]),
            )
    if permutation_left_to_right is not None:
        permutation_rl_array = image_permutation_to_inverse_indices(
            np.asarray(permutation_left_to_right, dtype=np.int64)
        )
        return validated(
            [int(value) for value in permutation_rl_array.tolist()],
            reason="a prior-colored invariant incidence mapping was independently validated",
            graph_metrics=graph_metrics,
            backend=backend,
        )
    capture_complete = bool(
        str(backend.get("status", "")).lower() == "ok"
        and not bool(backend.get("generators_possibly_truncated", False))
        and int(cast(Any, backend.get("generators_rejected", 0)) or 0) == 0
        and bool(backend.get("generators_validated", False))
    )
    if capture_complete:
        return result(
            outcome="non-isomorphic",
            reason="complete anchored-union generator capture contains no side-swapping element",
            structural_isomorphism=None,
            probabilities_match=None,
            probability_multisets_match=True,
            negative_result_certified=True,
            graph_metrics=graph_metrics,
            backend=backend,
        )
    return result(
        outcome="inconclusive",
        reason="no side-swapping element was captured, but graph generators may be incomplete",
        structural_isomorphism=None,
        probabilities_match=None,
        probability_multisets_match=True,
        graph_metrics=graph_metrics,
        backend=backend,
    )


__all__ = [
    "DEFAULT_PRIOR_ATOL",
    "DEFAULT_PRIOR_RTOL",
    "apply_dem_column_permutation",
    "find_dem_isomorphism",
    "validate_dem_isomorphism",
]
