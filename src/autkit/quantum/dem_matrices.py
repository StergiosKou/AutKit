"""Prepare binary code matrices from Stim circuits and detector error models.

Row scope and duplicate semantics define the compared code.
"""

from __future__ import annotations

import hashlib
import math
import operator
import re
import time
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from itertools import chain
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, overload

import numpy as np

if TYPE_CHECKING:
    import stim

from .._linalg.gf2_factor import GF2RowSpace
from .._validation import nonnegative_int, positive_int
from ..runtime.deadline import DeadlinePoll, remaining_sec, run_bounded
from ._dem_errors import _DemLimitError

__all__ = [
    "DemIsomorphismBudget",
    "DemIsomorphismLimitError",
    "DemPreprocessBudget",
    "DemPreprocessLimitError",
    "DemPreparationReport",
    "DetectorCoordinateFilter",
    "PreparedDemMatrix",
    "chromobius_coordinate_filter",
    "prepare_dem_code_matrix",
]


_MAX_REPEAT_DEPTH = 256
_DEFAULT_MAX_ERRORS = 2_000_000
_DEFAULT_MAX_UNIQUE_EFFECTS = 2_000_000
_DEFAULT_MAX_ROWS = 2_000_000
_DEFAULT_MAX_EXPANDED_INSTRUCTIONS = 10_000_000
_DEFAULT_MAX_TARGET_VISITS = 20_000_000
_DEFAULT_MAX_OUTPUT_BYTES = 512 << 20
_DEFAULT_MAX_WORKING_BYTES = 1 << 30
_CHECK_INTERVAL = 1024
_BOUNDED_SPLIT_TARGET_LIMIT = 65_536
_PARSER_CACHE_LIMIT_BYTES = 32 << 20
_STIM_COORDINATE_QUERY_CHUNK = 4096
_MATERIALIZE_ENTRY_CHUNK = 1 << 16
_MATERIALIZE_VECTOR_MIN_COLUMNS = 4096
_ERROR_LINE = re.compile(
    r"^error(?:\[(?:\\.|[^\]\\])*\])?\(([^)\n]*)\)(?: ([^\n]*))?$",
    re.MULTILINE,
)
_TARGET_TOKEN = re.compile(r"[DL][0-9]+|\^")


class _DetectorErrorModel(Protocol):
    num_detectors: int
    num_observables: int
    num_errors: int

    def get_detector_coordinates(self, only: object = None) -> Any: ...

    def __iter__(self) -> Any: ...


class _CircuitWithDem(Protocol):
    def detector_error_model(self, *, decompose_errors: bool) -> object: ...


def _supports_stim_coordinate_chunks(value: object) -> bool:
    value_type = type(value)
    return value_type.__name__ == "DetectorErrorModel" and value_type.__module__.startswith("stim.")


class DemPreprocessLimitError(_DemLimitError):
    """Raised before partial output when DEM preparation exceeds a `DemPreprocessBudget` or deadline."""


def _exact_nonnegative_integer(value: object, *, name: str, positive: bool = False) -> int:
    if positive:
        return positive_int(value, name, exact_wording=True)
    return nonnegative_int(value, name, exact_wording=True)


def _finite_real(value: object, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _strict_enum_token(value: object, *, name: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    token = value
    if token not in allowed:
        raise ValueError(f"unknown {name} {value!r}; choose one of: {', '.join(allowed)}")
    return token


@dataclass(frozen=True, slots=True)
class DemPreprocessBudget:
    """Positive limits on DEM expansion, row counts, parser work and byte allocations."""

    max_errors: int = _DEFAULT_MAX_ERRORS
    max_unique_effects: int = _DEFAULT_MAX_UNIQUE_EFFECTS
    max_rows: int = _DEFAULT_MAX_ROWS
    max_expanded_instructions: int = _DEFAULT_MAX_EXPANDED_INSTRUCTIONS
    max_target_visits: int = _DEFAULT_MAX_TARGET_VISITS
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES
    max_working_bytes: int = _DEFAULT_MAX_WORKING_BYTES

    def __post_init__(self) -> None:
        for name in (
            "max_errors",
            "max_unique_effects",
            "max_rows",
            "max_expanded_instructions",
            "max_target_visits",
            "max_output_bytes",
            "max_working_bytes",
        ):
            object.__setattr__(
                self,
                name,
                _exact_nonnegative_integer(getattr(self, name), name=name, positive=True),
            )


class DemIsomorphismLimitError(_DemLimitError):
    """Raised before allocation when a DEM isomorphism phase exceeds `DemIsomorphismBudget`."""


@dataclass(frozen=True, slots=True)
class DemIsomorphismBudget:
    """Resource bounds for prepared-DEM isomorphism.

    Attributes:
        max_bytes: Per-phase working byte cap (`None` derives from available memory).
        max_generators: Maximum captured graph generators.
    """

    max_bytes: int | None = None
    max_generators: int = 4096

    def __post_init__(self) -> None:
        if self.max_bytes is not None:
            object.__setattr__(
                self, "max_bytes", _exact_nonnegative_integer(self.max_bytes, name="max_bytes", positive=True)
            )
        object.__setattr__(
            self,
            "max_generators",
            _exact_nonnegative_integer(self.max_generators, name="max_generators", positive=True),
        )


@dataclass(frozen=True, slots=True)
class DetectorCoordinateFilter:
    """Select detectors whose coordinate on `axis` matches `allowed_values` and `[minimum, maximum]`."""

    axis: int
    allowed_values: tuple[float, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    missing_coordinate: Literal["error", "exclude"] = "error"

    def __post_init__(self) -> None:
        axis = _exact_nonnegative_integer(self.axis, name="coordinate axis")
        allowed = tuple(_finite_real(value, name="coordinate allowed_values entries") for value in self.allowed_values)
        if len(set(allowed)) != len(allowed):
            raise ValueError("coordinate allowed_values must not contain duplicates")
        minimum = None if self.minimum is None else _finite_real(self.minimum, name="coordinate minimum")
        maximum = None if self.maximum is None else _finite_real(self.maximum, name="coordinate maximum")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("coordinate minimum must not exceed maximum")
        if not allowed and minimum is None and maximum is None:
            raise ValueError("coordinate filter must define allowed_values or a bound")
        missing = _strict_enum_token(
            self.missing_coordinate,
            name="missing_coordinate",
            allowed=("error", "exclude"),
        )
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "allowed_values", allowed)
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)
        object.__setattr__(self, "missing_coordinate", cast(Literal["error", "exclude"], missing))

    def matches(self, detector_index: int, coordinates: tuple[float, ...]) -> bool:
        """Return whether one detector satisfies this filter."""
        if self.axis >= len(coordinates):
            if self.missing_coordinate == "exclude":
                return False
            raise ValueError(
                f"detector D{detector_index} has {len(coordinates)} coordinates; axis {self.axis} is unavailable"
            )
        value = _finite_real(
            coordinates[self.axis],
            name=f"detector D{detector_index} coordinate axis {self.axis}",
        )
        if self.allowed_values and value not in self.allowed_values:
            return False
        if self.minimum is not None and value < self.minimum:
            return False
        return self.maximum is None or value <= self.maximum


def chromobius_coordinate_filter(
    basis: Literal["X", "Z"] | str,
    *,
    missing_coordinate: Literal["error", "exclude"] = "error",
) -> DetectorCoordinateFilter:
    """Select one Chromobius detector basis by its fourth coordinate (axis 3).

    Args:
        basis: `"X"` (fourth coordinate in `0..2`) or `"Z"` (fourth coordinate in `3..5`).
        missing_coordinate: `"error"` to raise on detectors without axis 3, or `"exclude"` to omit them.

    Returns:
        `DetectorCoordinateFilter` for `prepare_dem_code_matrix`.

    Raises:
        ValueError: `basis` is neither `"X"` nor `"Z"`.
    """
    if not isinstance(basis, str):
        raise TypeError("Chromobius basis must be a string")
    token = basis
    if token == "X":
        minimum, maximum = 0.0, 2.0
    elif token == "Z":
        minimum, maximum = 3.0, 5.0
    else:
        raise ValueError("Chromobius basis must be 'X' or 'Z'")
    return DetectorCoordinateFilter(
        axis=3,
        minimum=minimum,
        maximum=maximum,
        missing_coordinate=missing_coordinate,
    )


@dataclass(frozen=True, slots=True)
class DemPreparationReport:
    """Counts, resource estimates, timings and `structural_sha256` for one `prepare_dem_code_matrix` call."""

    row_scope: Literal["detectors", "detectors-and-observables"]
    duplicate_semantics: Literal["mechanisms", "effect-parity"]
    boundary_policy: Literal["project", "closed", "error"]
    selected_chromobius_basis: str | None
    source_detectors: int
    source_observables: int
    source_errors: int
    selected_detectors: int
    logical_rows_included: int
    crossing_mechanisms: int
    boundary_dropped: int
    zero_probability_dropped: int
    targetless_zero_dropped: int
    normalization_zero_dropped: int
    observable_only_zero_dropped: int
    projection_zero_dropped: int
    duplicate_columns_merged: int
    merged_zero_probability_dropped: int
    output_columns: int
    rows_before_reduction: int
    zero_rows_before_reduction: int
    output_rows: int
    rank: int | None
    redundant_rows_removed: int
    dependent_nonzero_rows_removed: int
    output_rows_are_algebraic_basis: bool
    output_bytes: int
    working_bytes_estimate: int
    expanded_raw_targets: int
    target_visits: int
    max_instruction_working_bytes: int
    parser_cache_working_bytes: int
    parse_seconds: float
    materialize_seconds: float
    reduce_seconds: float
    total_seconds: float
    structural_sha256: str

    @property
    def rows_reduced(self) -> bool:
        """Return whether `matrix` is a canonical basis."""
        return bool(self.output_rows_are_algebraic_basis)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible copy of the preparation disclosure."""
        return asdict(self)


class _CoordinateSequence(Sequence[tuple[float, ...]]):
    """Immutable, zero-copy coordinate selection for deadline-bound output.

    Freezing a large Python list into a real tuple is one uninterruptible C
    pointer-copy loop.  This view publishes the already-built coordinate
    tuples without that terminal materialization while retaining ordinary
    immutable-sequence behavior.
    """

    __slots__ = ("__coordinates", "__indices")

    def __init__(
        self,
        coordinates: Sequence[tuple[float, ...]],
        indices: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.__coordinates = coordinates
        self.__indices = indices

    def __len__(self) -> int:
        return len(self.__coordinates) if self.__indices is None else len(self.__indices)

    @overload
    def __getitem__(self, index: int) -> tuple[float, ...]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[float, ...], ...]: ...

    def __getitem__(self, index: int | slice) -> tuple[float, ...] | tuple[tuple[float, ...], ...]:
        if isinstance(index, slice):
            return tuple(self[position] for position in range(*index.indices(len(self))))
        position = operator.index(index)
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError("coordinate selection index out of range")
        source_index = position if self.__indices is None else int(self.__indices[position])
        return self.__coordinates[source_index]

    def __iter__(self) -> Iterator[tuple[float, ...]]:
        for index in range(len(self)):
            yield self[index]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or len(self) != len(other):
            return False
        return all(left == right for left, right in zip(self, other, strict=True))

    def __repr__(self) -> str:
        return repr(tuple(self))


@dataclass(frozen=True, slots=True, eq=False)
class PreparedDemMatrix:
    """Prepared DEM binary matrices, column priors and source-error provenance.

    Attributes:
        matrix: Read-only `(rows, columns)` binary matrix of the prepared rowspace.
        detector_matrix: Canonical GF(2) basis of the detector rowspace.
        observable_matrix: Canonical GF(2) basis of observables when included, else `None`.
        probabilities: Prior error probability for each column.
        source_offsets: CSR-style offsets into `source_indices` for each column.
        source_indices: Expanded source-error indices (`source_offsets[j]:source_offsets[j+1]` for column `j`).
        selected_detector_indices: Retained input detector indices before row reduction.
        selected_detector_coordinates: Input detector coordinates before row reduction.
        report: `DemPreparationReport` describing preprocessing counts and budgets.
    """

    matrix: np.ndarray
    detector_matrix: np.ndarray
    observable_matrix: np.ndarray | None
    probabilities: np.ndarray
    source_offsets: np.ndarray
    source_indices: np.ndarray
    selected_detector_indices: np.ndarray
    selected_detector_coordinates: Sequence[tuple[float, ...]]
    report: DemPreparationReport

    def source_group(self, column: int) -> np.ndarray:
        """Return the expanded source-error ordinals represented by a column."""
        index = _exact_nonnegative_integer(column, name="column")
        if index >= int(self.matrix.shape[1]):
            raise IndexError(f"column {index} is outside prepared degree {self.matrix.shape[1]}")
        start = int(self.source_offsets[index])
        stop = int(self.source_offsets[index + 1])
        return _frozen_copy(self.source_indices[start:stop])


@dataclass(slots=True)
class _Mechanism:
    source_index: int
    probability: float
    detectors: tuple[int, ...]
    observables: tuple[int, ...]
    raw_detector_targets: int
    raw_observable_targets: int


@dataclass(slots=True)
class _Counters:
    crossing: int = 0
    boundary_dropped: int = 0
    zero_probability: int = 0
    targetless_zero: int = 0
    normalization_zero: int = 0
    observable_only_zero: int = 0
    projection_zero: int = 0


@dataclass(slots=True)
class _ParserStats:
    target_visits: int = 0
    expanded_raw_targets: int = 0
    max_instruction_working_bytes: int = 0
    cache_working_bytes: int = 0


def _xor_insert(values: set[int], value: int) -> int:
    if value in values:
        values.remove(value)
        return -1
    values.add(value)
    return 1


def _target_excerpt(text: str, start: int, stop: int) -> str:
    excerpt_stop = min(stop, start + 40)
    suffix = "..." if excerpt_stop < stop else ""
    return f"{text[start:excerpt_stop]}{suffix}"


def _instruction_working_estimate(
    *,
    serialized_bytes: int,
    unique_targets: int,
    target_wrapper_count: int = 0,
) -> int:
    # Three bytes per serialized ASCII character covers the compact Python
    # string plus allocator/transcoding slack.  The per-target term covers
    # Python set slots, integer objects, and the final sorted tuple existing
    # together at conversion time.
    return int(512 + serialized_bytes * 3 + unique_targets * 160 + target_wrapper_count * 128)


def _record_instruction_working(
    *,
    serialized_bytes: int,
    unique_targets: int,
    target_wrapper_count: int = 0,
    persistent_parser_bytes: int,
    coordinate_working_estimate: int,
    budget: DemPreprocessBudget,
    stats: _ParserStats,
) -> None:
    estimate = _instruction_working_estimate(
        serialized_bytes=serialized_bytes,
        unique_targets=unique_targets,
        target_wrapper_count=target_wrapper_count,
    )
    stats.max_instruction_working_bytes = max(stats.max_instruction_working_bytes, estimate)
    total = coordinate_working_estimate + persistent_parser_bytes + estimate
    if total > budget.max_working_bytes:
        raise DemPreprocessLimitError(
            "max_working_bytes",
            f"DEM instruction working estimate {total} exceeds max_working_bytes={budget.max_working_bytes}",
        )


def _iter_serialized_target_values(
    text: str,
    *,
    start: int,
    stop: int,
    deadline: DeadlinePoll,
) -> Iterator[tuple[str, int]]:
    """Yield canonical Stim target kind/index pairs without token strings."""
    cursor = start
    for ordinal, match in enumerate(_TARGET_TOKEN.finditer(text, start, stop), start=1):
        token_start = match.start()
        if token_start != cursor and (token_start != cursor + 1 or text[cursor] != " "):
            raise ValueError(
                f"unsupported target {_target_excerpt(text, cursor, token_start)!r} in DEM error instruction"
            )
        prefix = text[token_start]
        if prefix == "^":
            raise ValueError(
                "DEM error contains a '^' decomposition separator; construct circuit DEMs with decompose_errors=False"
            )
        index = int(text[token_start + 1 : match.end()])
        cursor = match.end()
        if ordinal % _CHECK_INTERVAL == 0:
            deadline.check()
        yield prefix, index
    if cursor != stop:
        raise ValueError(f"unsupported target {_target_excerpt(text, cursor, stop)!r} in DEM error instruction")


def _parse_serialized_targets(
    text: str,
    *,
    start: int,
    stop: int,
    detector_offset: int,
    n_detectors: int,
    n_observables: int,
    serialized_bytes: int,
    persistent_parser_bytes: int,
    coordinate_working_estimate: int,
    budget: DemPreprocessBudget,
    stats: _ParserStats,
    scan_target_visits: list[int],
    deadline: DeadlinePoll,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    """Parse one canonical Stim target span without materializing token lists."""
    detectors: set[int] = set()
    observables: set[int] = set()
    unique_target_peak = 0
    unique_target_count = 0
    raw_detector_targets = 0
    raw_observable_targets = 0
    if text.find("^", start, stop) >= 0:
        raise ValueError(
            "DEM error contains a '^' decomposition separator; construct circuit DEMs with decompose_errors=False"
        )
    target_count = 0 if start == stop else text.count(" ", start, stop) + 1
    scan_target_visits[0] += target_count
    # The serialized route first counts/caps the span and then parses it. Keep
    # the safety counter single-pass, but report both visits as actual parser
    # work.
    stats.target_visits += target_count * 2
    stats.expanded_raw_targets = max(stats.expanded_raw_targets, scan_target_visits[0])
    if scan_target_visits[0] > budget.max_target_visits:
        raise DemPreprocessLimitError(
            "max_target_visits",
            f"DEM parsing exceeded max_target_visits={budget.max_target_visits}",
        )
    deadline.check()

    max_possible_unique = min(target_count, n_detectors + n_observables)
    split_working = _instruction_working_estimate(
        serialized_bytes=serialized_bytes + (stop - start),
        unique_targets=max_possible_unique,
        target_wrapper_count=target_count,
    )
    use_bounded_split = (
        target_count <= _BOUNDED_SPLIT_TARGET_LIMIT
        and coordinate_working_estimate + persistent_parser_bytes + split_working <= budget.max_working_bytes
    )

    if use_bounded_split:
        stats.max_instruction_working_bytes = max(
            stats.max_instruction_working_bytes,
            split_working,
        )
        tokens = [] if target_count == 0 else text[start:stop].split(" ")
        if len(tokens) != target_count:
            raise ValueError("serialized DEM targets are not canonically space-delimited")
        for ordinal, token in enumerate(tokens, start=1):
            if len(token) < 2 or token[0] not in {"D", "L"}:
                raise ValueError(f"unsupported target {token[:40]!r} in DEM error instruction")
            prefix = token[0]
            try:
                index = int(token[1:])
            except ValueError as exc:
                raise ValueError(f"unsupported target {token[:40]!r} in DEM error instruction") from exc
            if index < 0:
                raise ValueError(f"unsupported target {token[:40]!r} in DEM error instruction")
            if deadline.deadline and ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
            if prefix == "D":
                raw_detector_targets += 1
                absolute = detector_offset + index
                if absolute >= n_detectors:
                    raise ValueError(f"detector target D{absolute} is outside declared detector count {n_detectors}")
                unique_target_count += _xor_insert(detectors, absolute)
            else:
                raw_observable_targets += 1
                if index >= n_observables:
                    raise ValueError(f"observable target L{index} is outside declared observable count {n_observables}")
                unique_target_count += _xor_insert(observables, index)
            if unique_target_count > unique_target_peak:
                unique_target_peak = unique_target_count
        del tokens
    else:
        _record_instruction_working(
            serialized_bytes=serialized_bytes,
            unique_targets=0,
            persistent_parser_bytes=persistent_parser_bytes,
            coordinate_working_estimate=coordinate_working_estimate,
            budget=budget,
            stats=stats,
        )
        available_for_unique_targets = (
            budget.max_working_bytes
            - coordinate_working_estimate
            - persistent_parser_bytes
            - _instruction_working_estimate(serialized_bytes=serialized_bytes, unique_targets=0)
        )
        max_unique_targets = max(0, available_for_unique_targets // 160)
        for ordinal, (prefix, index) in enumerate(
            _iter_serialized_target_values(
                text,
                start=start,
                stop=stop,
                deadline=deadline,
            ),
            start=1,
        ):
            if prefix == "D":
                raw_detector_targets += 1
                absolute = detector_offset + index
                if absolute >= n_detectors:
                    raise ValueError(f"detector target D{absolute} is outside declared detector count {n_detectors}")
                unique_target_count += _xor_insert(detectors, absolute)
            else:
                raw_observable_targets += 1
                if index >= n_observables:
                    raise ValueError(f"observable target L{index} is outside declared observable count {n_observables}")
                unique_target_count += _xor_insert(observables, index)
            if unique_target_count > unique_target_peak:
                unique_target_peak = unique_target_count
                if unique_target_peak > max_unique_targets:
                    _record_instruction_working(
                        serialized_bytes=serialized_bytes,
                        unique_targets=unique_target_peak,
                        persistent_parser_bytes=persistent_parser_bytes,
                        coordinate_working_estimate=coordinate_working_estimate,
                        budget=budget,
                        stats=stats,
                    )
            if deadline.deadline and ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
        if unique_target_peak:
            _record_instruction_working(
                serialized_bytes=serialized_bytes,
                unique_targets=unique_target_peak,
                persistent_parser_bytes=persistent_parser_bytes,
                coordinate_working_estimate=coordinate_working_estimate,
                budget=budget,
                stats=stats,
            )
    if deadline.deadline:
        deadline.check()
    return (
        tuple(sorted(detectors)),
        tuple(sorted(observables)),
        raw_detector_targets,
        raw_observable_targets,
    )


def _validated_probability(value: object) -> float:
    # Stim exposes exact built-in doubles here. Keep that overwhelmingly common
    # path free of numeric-tower dispatch while retaining strict validation for
    # duck-typed inputs and numeric subclasses.
    probability = value if type(value) is float else _finite_real(value, name="DEM error probability")
    # The chained comparison also rejects NaN, whose ordered comparisons are
    # both false. Infinities fail at one endpoint.
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"DEM error probability {probability!r} is outside [0, 1]")
    return probability


def _stim_instruction_probability(instruction: object) -> float:
    args = cast(Any, instruction).args_copy()
    if len(args) != 1:
        raise ValueError(f"DEM error instruction must carry exactly one probability; got {len(args)}")
    return _validated_probability(args[0])


def _instruction_probability(instruction: object) -> float:
    try:
        iterator = iter(cast(Any, instruction).args_copy())
    except TypeError as exc:
        raise TypeError("DEM error instruction arguments must be iterable") from exc
    try:
        value = next(iterator)
    except StopIteration as exc:
        raise ValueError("DEM error instruction must carry exactly one probability; got 0") from exc
    try:
        next(iterator)
    except StopIteration:
        pass
    else:
        raise ValueError("DEM error instruction must carry exactly one probability; got more than 1")
    return _validated_probability(value)


def _parse_target_objects(
    targets: object,
    *,
    expected_targets: int | None,
    count_against_scan: bool,
    target_wrapper_count: int,
    detector_offset: int,
    n_detectors: int,
    n_observables: int,
    persistent_parser_bytes: int,
    coordinate_working_estimate: int,
    budget: DemPreprocessBudget,
    stats: _ParserStats,
    scan_target_visits: list[int],
    deadline: DeadlinePoll,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    """Normalize Stim-like target objects after any required pre-count."""
    try:
        iterator = iter(cast(Any, targets))
    except TypeError as exc:
        raise TypeError("DEM error targets must be iterable") from exc
    detectors: set[int] = set()
    observables: set[int] = set()
    raw_detector_targets = 0
    raw_observable_targets = 0
    unique_target_count = 0
    unique_target_peak = 0
    _record_instruction_working(
        serialized_bytes=0,
        unique_targets=0,
        target_wrapper_count=target_wrapper_count,
        persistent_parser_bytes=persistent_parser_bytes,
        coordinate_working_estimate=coordinate_working_estimate,
        budget=budget,
        stats=stats,
    )
    base_working = _instruction_working_estimate(
        serialized_bytes=0,
        unique_targets=0,
        target_wrapper_count=target_wrapper_count,
    )
    available_for_unique_targets = (
        budget.max_working_bytes - coordinate_working_estimate - persistent_parser_bytes - base_working
    )
    max_unique_targets = max(0, available_for_unique_targets // 160)

    actual_targets = 0
    for actual_targets, target in enumerate(iterator, start=1):
        if count_against_scan:
            scan_target_visits[0] += 1
            stats.expanded_raw_targets = max(stats.expanded_raw_targets, scan_target_visits[0])
            if scan_target_visits[0] > budget.max_target_visits:
                raise DemPreprocessLimitError(
                    "max_target_visits",
                    f"DEM parsing exceeded max_target_visits={budget.max_target_visits}",
                )
        stats.target_visits += 1
        if actual_targets % _CHECK_INTERVAL == 0:
            deadline.check()
        target_value = cast(Any, target)
        if bool(target_value.is_separator()):
            raise ValueError(
                "DEM error contains a '^' decomposition separator; construct circuit DEMs with decompose_errors=False"
            )
        if bool(target_value.is_relative_detector_id()):
            raw_detector_targets += 1
            relative = _exact_nonnegative_integer(target_value.val, name="detector target")
            absolute = detector_offset + relative
            if absolute >= n_detectors:
                raise ValueError(f"detector target D{absolute} is outside declared detector count {n_detectors}")
            unique_target_count += _xor_insert(detectors, absolute)
        elif bool(target_value.is_logical_observable_id()):
            raw_observable_targets += 1
            observable = _exact_nonnegative_integer(target_value.val, name="observable target")
            if observable >= n_observables:
                raise ValueError(
                    f"observable target L{observable} is outside declared observable count {n_observables}"
                )
            unique_target_count += _xor_insert(observables, observable)
        else:
            raise ValueError(f"unsupported target {target!r} in DEM error instruction")
        if unique_target_count > unique_target_peak:
            unique_target_peak = unique_target_count
            if unique_target_peak > max_unique_targets:
                _record_instruction_working(
                    serialized_bytes=0,
                    unique_targets=unique_target_peak,
                    target_wrapper_count=target_wrapper_count,
                    persistent_parser_bytes=persistent_parser_bytes,
                    coordinate_working_estimate=coordinate_working_estimate,
                    budget=budget,
                    stats=stats,
                )
    if expected_targets is not None and actual_targets != expected_targets:
        raise ValueError(
            f"DEM target count changed after preflight: counted {expected_targets}, copied {actual_targets}"
        )
    if unique_target_peak:
        _record_instruction_working(
            serialized_bytes=0,
            unique_targets=unique_target_peak,
            target_wrapper_count=target_wrapper_count,
            persistent_parser_bytes=persistent_parser_bytes,
            coordinate_working_estimate=coordinate_working_estimate,
            budget=budget,
            stats=stats,
        )
    return (
        tuple(sorted(detectors)),
        tuple(sorted(observables)),
        raw_detector_targets,
        raw_observable_targets,
    )


def _shift_amount(instruction: object) -> int:
    try:
        iterator = iter(cast(Any, instruction).targets_copy())
    except TypeError as exc:
        raise TypeError("shift_detectors targets must be iterable") from exc
    try:
        target = next(iterator)
    except StopIteration as exc:
        raise ValueError("shift_detectors instruction must have exactly one detector-offset target") from exc
    try:
        next(iterator)
    except StopIteration:
        return _exact_nonnegative_integer(target, name="shift_detectors offset")
    raise ValueError("shift_detectors instruction must have exactly one detector-offset target")


def _iter_undecomposed_errors(
    dem: _DetectorErrorModel,
    *,
    n_detectors: int,
    n_observables: int,
    coordinate_working_estimate: int,
    budget: DemPreprocessBudget,
    stats: _ParserStats,
    deadline: DeadlinePoll,
) -> Iterator[_Mechanism]:
    detector_offset = 0
    source_index = 0
    expanded_instructions = 0
    scan_target_visits = [0]
    stim_error_cache: dict[str, tuple[tuple[int, ...], tuple[int, ...], int, int]] = {}
    stim_error_cache_working_bytes = 0

    def tick() -> None:
        nonlocal expanded_instructions
        expanded_instructions += 1
        if expanded_instructions > budget.max_expanded_instructions:
            raise DemPreprocessLimitError(
                "max_expanded_instructions",
                f"DEM expansion exceeded max_expanded_instructions={budget.max_expanded_instructions}",
            )
        if expanded_instructions % _CHECK_INTERVAL == 0:
            deadline.check()

    def walk(model: object, *, depth: int) -> Iterator[_Mechanism]:
        nonlocal detector_offset, source_index, stim_error_cache_working_bytes
        if depth > _MAX_REPEAT_DEPTH:
            raise ValueError(f"DEM repeat nesting exceeds the supported depth of {_MAX_REPEAT_DEPTH}")
        for instruction in cast(Any, model):
            tick()
            kind = str(getattr(instruction, "type", ""))
            if kind == "repeat":
                repeat = cast(Any, instruction)
                repeat_count = _exact_nonnegative_integer(
                    repeat.repeat_count,
                    name="DEM repeat count",
                )
                if repeat_count:
                    body = repeat.body_copy()
                    for _ in range(repeat_count):
                        tick()
                        yield from walk(body, depth=depth + 1)
                continue
            if kind == "shift_detectors":
                detector_offset += _shift_amount(instruction)
                continue
            if kind != "error":
                continue
            if source_index % _CHECK_INTERVAL == 0:
                deadline.check()
            if source_index >= budget.max_errors:
                raise DemPreprocessLimitError(
                    "max_errors",
                    f"DEM expansion exceeded max_errors={budget.max_errors}",
                )
            if type(instruction).__module__.startswith("stim."):
                serialized = str(instruction)
                deadline.check()
                # Stim's standalone instruction string rounds its displayed
                # probability, so it is safe only as a target-normalization
                # cache key. Read the exact double from the instruction on
                # every mechanism; otherwise nearby priors with equal text
                # would silently collapse to the first cached value.
                probability = _stim_instruction_probability(instruction)
                cached = stim_error_cache.get(serialized)
                if cached is None:
                    match = _ERROR_LINE.fullmatch(serialized)
                    if match is None:
                        raise ValueError(f"unsupported serialized DEM error instruction {serialized[:80]!r}")
                    target_start, target_stop = match.span(2)
                    if target_start < 0:
                        target_start = target_stop = match.end()
                    (
                        relative_detectors,
                        observables_tuple,
                        raw_detector_targets,
                        raw_observable_targets,
                    ) = _parse_serialized_targets(
                        serialized,
                        start=target_start,
                        stop=target_stop,
                        detector_offset=0,
                        n_detectors=n_detectors,
                        n_observables=n_observables,
                        serialized_bytes=len(serialized),
                        persistent_parser_bytes=stim_error_cache_working_bytes,
                        coordinate_working_estimate=coordinate_working_estimate,
                        budget=budget,
                        stats=stats,
                        scan_target_visits=scan_target_visits,
                        deadline=deadline,
                    )
                    cache_entry_working = (
                        320 + len(serialized) * 3 + (len(relative_detectors) + len(observables_tuple)) * 64
                    )
                    next_cache_working = stim_error_cache_working_bytes + cache_entry_working
                    cache_peak = coordinate_working_estimate + stats.max_instruction_working_bytes + next_cache_working
                    if next_cache_working <= _PARSER_CACHE_LIMIT_BYTES and cache_peak <= budget.max_working_bytes:
                        stim_error_cache[serialized] = (
                            relative_detectors,
                            observables_tuple,
                            raw_detector_targets,
                            raw_observable_targets,
                        )
                        stim_error_cache_working_bytes = next_cache_working
                        stats.cache_working_bytes = max(
                            stats.cache_working_bytes,
                            stim_error_cache_working_bytes,
                        )
                else:
                    (
                        relative_detectors,
                        observables_tuple,
                        raw_detector_targets,
                        raw_observable_targets,
                    ) = cached
                    scan_target_visits[0] += raw_detector_targets + raw_observable_targets
                    stats.expanded_raw_targets = max(
                        stats.expanded_raw_targets,
                        scan_target_visits[0],
                    )
                    if scan_target_visits[0] > budget.max_target_visits:
                        raise DemPreprocessLimitError(
                            "max_target_visits",
                            f"DEM parsing exceeded max_target_visits={budget.max_target_visits}",
                        )
                if relative_detectors:
                    largest_detector = detector_offset + relative_detectors[-1]
                    if largest_detector >= n_detectors:
                        raise ValueError(
                            f"detector target D{largest_detector} is outside declared detector count {n_detectors}"
                        )
                    detectors_tuple = tuple(detector_offset + value for value in relative_detectors)
                else:
                    detectors_tuple = ()
                del serialized
            else:
                probability = _instruction_probability(instruction)
                (
                    detectors_tuple,
                    observables_tuple,
                    raw_detector_targets,
                    raw_observable_targets,
                ) = _parse_target_objects(
                    cast(Any, instruction).targets_copy(),
                    expected_targets=None,
                    count_against_scan=True,
                    target_wrapper_count=0,
                    detector_offset=detector_offset,
                    n_detectors=n_detectors,
                    n_observables=n_observables,
                    persistent_parser_bytes=0,
                    coordinate_working_estimate=coordinate_working_estimate,
                    budget=budget,
                    stats=stats,
                    scan_target_visits=scan_target_visits,
                    deadline=deadline,
                )
            item = _Mechanism(
                source_index=source_index,
                probability=probability,
                detectors=detectors_tuple,
                observables=observables_tuple,
                raw_detector_targets=raw_detector_targets,
                raw_observable_targets=raw_observable_targets,
            )
            source_index += 1
            yield item

    yield from walk(dem, depth=0)
    if source_index != int(dem.num_errors):
        raise ValueError(f"DEM expanded error count mismatch: iterated {source_index}, declared {int(dem.num_errors)}")


def _detector_coordinates(
    dem: _DetectorErrorModel,
    n_detectors: int,
    *,
    max_working_bytes: int,
    deadline: DeadlinePoll,
) -> tuple[Sequence[tuple[float, ...]], int, int]:
    out: list[tuple[float, ...]] = [()] * n_detectors
    coordinate_values = 0
    seen: set[int] = set()
    peak_estimate = n_detectors * 128
    if _supports_stim_coordinate_chunks(dem):

        def stim_coordinate_batches() -> Iterator[object]:
            start = 0
            while start < n_detectors:
                available = max_working_bytes - n_detectors * 128 - coordinate_values * 64
                entry_capacity = min(_STIM_COORDINATE_QUERY_CHUNK, max(0, available // 128))
                if entry_capacity == 0:
                    raise DemPreprocessLimitError(
                        "max_working_bytes",
                        f"DEM detector-coordinate query has no space under max_working_bytes={max_working_bytes}",
                    )
                stop = min(start + entry_capacity, n_detectors)
                yield range(start, stop)
                start = stop

        coordinate_batches = stim_coordinate_batches()
    else:
        coordinate_batches = iter((None,))
    for requested in coordinate_batches:
        if requested is None:
            raw = dem.get_detector_coordinates()
        else:
            raw = cast(Any, dem).get_detector_coordinates(only=requested)
        if not hasattr(raw, "items"):
            raise TypeError("DEM detector coordinates must be a mapping")
        batch_entries = 0
        batch_values = 0
        for entry_count, (key, values) in enumerate(raw.items(), start=1):
            if entry_count % _CHECK_INTERVAL == 0:
                deadline.check()
            index = _exact_nonnegative_integer(key, name="detector coordinate index")
            if index >= n_detectors:
                raise ValueError(f"coordinate entry D{index} is outside declared detector count {n_detectors}")
            if index in seen:
                raise ValueError(f"detector coordinate mapping contains duplicate entry D{index}")
            seen.add(index)
            batch_entries += 1
            coords: list[float] = []
            try:
                iterator = iter(values)
            except TypeError as exc:
                raise TypeError(f"detector D{index} coordinates must be iterable") from exc
            for raw_value in iterator:
                coordinate_values += 1
                batch_values += 1
                if coordinate_values % _CHECK_INTERVAL == 0:
                    deadline.check()
                estimate = n_detectors * 128 + coordinate_values * 64 + batch_entries * 128 + batch_values * 16
                if estimate > max_working_bytes:
                    raise DemPreprocessLimitError(
                        "max_working_bytes",
                        f"DEM detector-coordinate estimate {estimate} exceeds max_working_bytes={max_working_bytes}",
                    )
                peak_estimate = max(peak_estimate, estimate)
                value = _finite_real(raw_value, name=f"detector D{index} coordinate")
                coords.append(value)
            out[index] = tuple(coords)
        batch_estimate = n_detectors * 128 + coordinate_values * 64 + batch_entries * 128 + batch_values * 16
        if batch_estimate > max_working_bytes:
            raise DemPreprocessLimitError(
                "max_working_bytes",
                f"DEM detector-coordinate estimate {batch_estimate} exceeds max_working_bytes={max_working_bytes}",
            )
        peak_estimate = max(peak_estimate, batch_estimate)
        del raw
        deadline.check()
    deadline.check()
    persistent_estimate = n_detectors * 128 + coordinate_values * 64
    coordinates: Sequence[tuple[float, ...]] = tuple(out) if not deadline.deadline else _CoordinateSequence(out)
    deadline.check()
    return coordinates, persistent_estimate, peak_estimate


def _normalize_detector_selection(
    *,
    n_detectors: int,
    coordinates: Sequence[tuple[float, ...]],
    detector_indices: object | None,
    coordinate_filter: DetectorCoordinateFilter | None,
    deadline: DeadlinePoll,
) -> tuple[np.ndarray, np.ndarray]:
    if detector_indices is not None and coordinate_filter is not None:
        raise ValueError("choose detector_indices or coordinate_filter, not both")
    if detector_indices is None:
        if coordinate_filter is None:
            selected = np.arange(n_detectors, dtype=np.int64)
        else:
            matching: list[int] = []
            for index, coords in enumerate(coordinates):
                if index % _CHECK_INTERVAL == 0:
                    deadline.check()
                if coordinate_filter.matches(index, coords):
                    matching.append(index)
            selected = np.asarray(matching, dtype=np.int64)
    else:
        if isinstance(detector_indices, (str, bytes)):
            raise TypeError("detector_indices must be an iterable of exact integers")
        try:
            iterator = iter(cast(Any, detector_indices))
        except TypeError as exc:
            raise TypeError("detector_indices must be an iterable of exact integers") from exc
        normalized: list[int] = []
        seen: set[int] = set()
        for ordinal, raw_value in enumerate(iterator):
            if ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
            value = _exact_nonnegative_integer(raw_value, name="detector index")
            if value >= n_detectors:
                raise ValueError(f"detector index {value} is outside declared detector count {n_detectors}")
            if value in seen:
                raise ValueError("detector_indices must not contain duplicates")
            seen.add(value)
            normalized.append(value)
        selected = np.asarray(sorted(normalized), dtype=np.int64)
    row_map = np.full(n_detectors, -1, dtype=np.int64)
    if selected.size:
        row_map[selected] = np.arange(int(selected.size), dtype=np.int64)
    deadline.check()
    return selected, row_map


def _resolve_scope(value: object) -> Literal["detectors", "detectors-and-observables"]:
    token = _strict_enum_token(
        value,
        name="row_scope",
        allowed=("detectors", "detectors-and-observables"),
    )
    return cast(Literal["detectors", "detectors-and-observables"], token)


def _resolve_duplicate_semantics(value: object) -> Literal["mechanisms", "effect-parity"]:
    token = _strict_enum_token(
        value,
        name="duplicate_semantics",
        allowed=("mechanisms", "effect-parity"),
    )
    return cast(Literal["mechanisms", "effect-parity"], token)


def _resolve_boundary_policy(
    value: object | None,
    *,
    detector_filter_requested: bool,
) -> Literal["project", "closed", "error"]:
    if value is None:
        return "closed" if detector_filter_requested else "project"
    token = _strict_enum_token(
        value,
        name="boundary_policy",
        allowed=("project", "closed", "error"),
    )
    return cast(Literal["project", "closed", "error"], token)


def _chromobius_membership_masks(
    coordinates: Sequence[tuple[float, ...]],
    *,
    deadline: DeadlinePoll,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify normalized fourth coordinates once for auto-basis inference."""
    deadline.check()
    x_membership = np.zeros(len(coordinates), dtype=np.bool_)
    z_membership = np.zeros(len(coordinates), dtype=np.bool_)
    deadline.check()
    for detector_index, detector_coordinates in enumerate(coordinates):
        if detector_index % _CHECK_INTERVAL == 0:
            deadline.check()
        if len(detector_coordinates) <= 3:
            continue
        value = _finite_real(
            detector_coordinates[3],
            name=f"detector D{detector_index} coordinate axis 3",
        )
        x_membership[detector_index] = 0.0 <= value <= 2.0
        z_membership[detector_index] = 3.0 <= value <= 5.0
    deadline.check()
    return x_membership, z_membership


def _infer_chromobius_basis_from_mechanisms(
    mechanisms: object,
    *,
    x_membership: np.ndarray,
    z_membership: np.ndarray,
    deadline: DeadlinePoll,
) -> Literal["X", "Z"]:
    has_x_flip = False
    has_z_flip = False
    for mechanism_ordinal, mechanism in enumerate(cast(Any, mechanisms), start=1):
        if mechanism_ordinal % _CHECK_INTERVAL == 0:
            deadline.check()
        # Basis selection precedes zero-prior removal, just like boundary
        # admission. A p=0 logical flip still identifies its coordinate basis;
        # the resulting mechanism may be dropped during materialization.
        if not mechanism.observables:
            continue
        matches_x = True
        matches_z = True
        for target_ordinal, index in enumerate(mechanism.detectors, start=1):
            if target_ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
            matches_x = matches_x and bool(x_membership[index])
            matches_z = matches_z and bool(z_membership[index])
            if not matches_x and not matches_z:
                break
        has_x_flip = has_x_flip or matches_x
        has_z_flip = has_z_flip or matches_z
    deadline.check()
    if has_x_flip and not has_z_flip:
        return "X"
    if has_z_flip and not has_x_flip:
        return "Z"
    if has_x_flip and has_z_flip:
        raise ValueError("both Chromobius detector bases contain logical-observable flips")
    raise ValueError("neither Chromobius detector basis contains a logical-observable flip")


def _effect_signature(
    mechanism: _Mechanism,
    *,
    row_map: np.ndarray,
    all_detectors_selected: bool,
    selected_detector_count: int,
    row_scope: Literal["detectors", "detectors-and-observables"],
    boundary_policy: Literal["project", "closed", "error"],
    drop_zero_probability: bool,
    drop_zero_effects: bool,
    counters: _Counters | None,
    deadline: DeadlinePoll,
) -> tuple[tuple[int, ...], float] | None:
    if all_detectors_selected:
        selected_rows: tuple[int, ...] | list[int] = mechanism.detectors
        touches_omitted = False
        crossing = False
    else:
        selected_rows = []
        touches_omitted = False
        for ordinal, detector in enumerate(mechanism.detectors, start=1):
            if deadline.deadline and ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
            mapped = int(row_map[detector])
            if mapped < 0:
                touches_omitted = True
            else:
                selected_rows.append(mapped)
        crossing = bool(selected_rows) and touches_omitted
    if crossing:
        if counters is not None:
            counters.crossing += 1
        if boundary_policy == "error":
            raise ValueError(f"error mechanism {mechanism.source_index} crosses the selected detector boundary")
    # Closed coordinate filtering drops every mechanism touching an omitted
    # detector. An outside-only mechanism is not a crossing, but it still lies
    # outside that closed model.
    if touches_omitted and boundary_policy == "closed":
        if counters is not None:
            counters.boundary_dropped += 1
        return None
    if drop_zero_probability and mechanism.probability == 0.0:
        if counters is not None:
            counters.zero_probability += 1
        return None
    if row_scope == "detectors" or not mechanism.observables:
        signature = selected_rows if isinstance(selected_rows, tuple) else tuple(selected_rows)
    elif deadline.deadline:
        if isinstance(selected_rows, tuple):
            signature_rows: list[int] = []
            for ordinal, detector in enumerate(selected_rows, start=1):
                if ordinal % _CHECK_INTERVAL == 0:
                    deadline.check()
                signature_rows.append(detector)
        else:
            signature_rows = selected_rows
        for ordinal, observable in enumerate(mechanism.observables, start=1):
            if ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
            signature_rows.append(selected_detector_count + observable)
        signature = tuple(signature_rows)
    else:
        signature = (
            *selected_rows,
            *(selected_detector_count + observable for observable in mechanism.observables),
        )
    if signature or not drop_zero_effects:
        return signature, mechanism.probability
    if counters is not None:
        if not mechanism.detectors and not mechanism.observables:
            if mechanism.raw_detector_targets or mechanism.raw_observable_targets:
                counters.normalization_zero += 1
            else:
                counters.targetless_zero += 1
        elif row_scope == "detectors" and mechanism.observables and not mechanism.detectors:
            counters.observable_only_zero += 1
        else:
            counters.projection_zero += 1
    return None


def _merge_parity_probability(current: float, probability: float) -> float:
    merged = math.fsum((current * (1.0 - probability), (1.0 - current) * probability))
    tolerance = 16.0 * np.finfo(np.float64).eps
    if -tolerance <= merged < 0.0:
        return 0.0
    if 1.0 < merged <= 1.0 + tolerance:
        return 1.0
    if not math.isfinite(merged) or merged < 0.0 or merged > 1.0:
        raise ArithmeticError(f"merged DEM probability escaped [0, 1]: {merged!r}")
    return float(merged)


def _working_bytes_estimate(
    *,
    unique_effects: int,
    source_links: int,
    signature_entries: int,
    effect_parity: bool,
) -> int:
    # Effect-parity provenance has two compact collection arrays, NumPy
    # views/copies, a stable-sort index, the final source-index output, and
    # larger remapping scratch when zero-parity effects are removed. Charge the
    # worst materialization phase even when signatures are empty.
    source_link_bytes = 96 if effect_parity else 32
    return int(unique_effects * 192 + source_links * source_link_bytes + signature_entries * 32)


def _output_bytes_estimate(
    *,
    rows: int,
    columns: int,
    source_links: int,
    selected_detectors: int,
    component_rows: int = 0,
) -> int:
    return int(
        (rows + component_rows) * columns + columns * 8 + (columns + 1) * 8 + source_links * 8 + selected_detectors * 8
    )


def _check_output_budget(
    *,
    rows: int,
    columns: int,
    source_links: int,
    selected_detectors: int,
    component_rows: int = 0,
    budget: DemPreprocessBudget,
) -> int:
    output_bytes = _output_bytes_estimate(
        rows=rows,
        columns=columns,
        source_links=source_links,
        selected_detectors=selected_detectors,
        component_rows=component_rows,
    )
    if output_bytes > budget.max_output_bytes:
        raise DemPreprocessLimitError(
            "max_output_bytes",
            "prepared DEM matrix would require "
            f"{output_bytes} bytes, exceeding max_output_bytes={budget.max_output_bytes}",
        )
    return output_bytes


def _materialize_signatures(
    signatures: list[tuple[int, ...]],
    *,
    rows: int,
    columns: int,
    deadline: DeadlinePoll,
) -> np.ndarray:
    if not deadline.deadline:
        matrix = np.zeros((rows, columns), dtype=np.uint8)
        if not signatures:
            return matrix
        lengths = np.fromiter((len(signature) for signature in signatures), dtype=np.intp, count=columns)
        entry_count = int(lengths.sum())
        if entry_count == 0:
            return matrix
        row_indices = np.fromiter(
            chain.from_iterable(signatures),
            dtype=np.intp,
            count=entry_count,
        )
        column_indices = np.repeat(np.arange(columns, dtype=np.intp), lengths)
        matrix[row_indices, column_indices] = 1
        return matrix

    matrix = np.empty((rows, columns), dtype=np.uint8)
    flat = matrix.reshape(-1)
    for start in range(0, int(flat.size), _CHECK_INTERVAL * _CHECK_INTERVAL):
        deadline.check()
        stop = min(int(flat.size), start + _CHECK_INTERVAL * _CHECK_INTERVAL)
        flat[start:stop] = 0
    if not signatures:
        deadline.check()
        return matrix
    use_vector_batches = columns >= _MATERIALIZE_VECTOR_MIN_COLUMNS
    column = 0
    while column < columns:
        deadline.check()
        signature = signatures[column]
        if not use_vector_batches or len(signature) > _MATERIALIZE_ENTRY_CHUNK:
            entry_chunk = _MATERIALIZE_ENTRY_CHUNK if use_vector_batches else _CHECK_INTERVAL
            for start in range(0, len(signature), entry_chunk):
                deadline.check()
                stop = min(len(signature), start + entry_chunk)
                matrix[np.asarray(signature[start:stop], dtype=np.intp), column] = 1
            column += 1
            continue

        batch_stop = column
        entry_count = 0
        while batch_stop < columns and batch_stop - column < _CHECK_INTERVAL:
            length = len(signatures[batch_stop])
            if batch_stop > column and entry_count + length > _MATERIALIZE_ENTRY_CHUNK:
                break
            entry_count += length
            batch_stop += 1
        if entry_count:
            batch = signatures[column:batch_stop]
            lengths = np.fromiter((len(item) for item in batch), dtype=np.intp, count=len(batch))
            row_indices = np.fromiter(
                chain.from_iterable(batch),
                dtype=np.intp,
                count=entry_count,
            )
            column_indices = np.repeat(np.arange(column, batch_stop, dtype=np.intp), lengths)
            matrix[row_indices, column_indices] = 1
        column = batch_stop
        deadline.check()
    deadline.check()
    return matrix


def _hash_array(digest: Any, value: np.ndarray, *, deadline: DeadlinePoll) -> None:
    contiguous = np.ascontiguousarray(value)
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(str(contiguous.dtype).encode("ascii"))
    if contiguous.nbytes:
        byte_view = contiguous.data.cast("B")
        if not deadline.deadline:
            digest.update(byte_view)
        else:
            for start in range(0, int(contiguous.nbytes), 1 << 20):
                deadline.check()
                digest.update(byte_view[start : start + (1 << 20)])
    if deadline.deadline:
        deadline.check()


def _structural_digest(
    *,
    matrix: np.ndarray,
    detector_matrix: np.ndarray,
    observable_matrix: np.ndarray | None,
    probabilities: np.ndarray,
    source_offsets: np.ndarray,
    source_indices: np.ndarray,
    selected_detectors: np.ndarray,
    source_detectors: int,
    source_observables: int,
    source_errors: int,
    row_scope: Literal["detectors", "detectors-and-observables"],
    duplicate_semantics: Literal["mechanisms", "effect-parity"],
    boundary_policy: Literal["project", "closed", "error"],
    deadline: DeadlinePoll,
) -> str:
    digest = hashlib.sha256()
    for token in (row_scope, duplicate_semantics, boundary_policy):
        digest.update(token.encode("ascii"))
        digest.update(b"\0")
    digest.update(
        np.asarray(
            (source_detectors, source_observables, source_errors),
            dtype=np.int64,
        ).tobytes()
    )
    values = [matrix, detector_matrix]
    if observable_matrix is not None:
        values.append(observable_matrix)
    values.extend((probabilities, source_offsets, source_indices, selected_detectors))
    for value in values:
        _hash_array(digest, value, deadline=deadline)
    return digest.hexdigest()


def _zero_row_count(matrix: np.ndarray, *, deadline: DeadlinePoll) -> int:
    if not deadline.deadline:
        return int(np.count_nonzero(~np.any(matrix, axis=1)))
    nonzero = np.zeros(int(matrix.shape[0]), dtype=bool)
    row_chunk = max(1, min(4096, (1 << 20) // max(1, min(int(matrix.shape[1]), 8192))))
    for row_start in range(0, int(matrix.shape[0]), row_chunk):
        row_stop = min(int(matrix.shape[0]), row_start + row_chunk)
        for column_start in range(0, int(matrix.shape[1]), 8192):
            deadline.check()
            column_stop = min(int(matrix.shape[1]), column_start + 8192)
            nonzero[row_start:row_stop] |= np.any(
                matrix[row_start:row_stop, column_start:column_stop],
                axis=1,
            )
    deadline.check()
    return int(np.count_nonzero(~nonzero))


def _sequence_array(
    values: object,
    *,
    count: int,
    dtype: np.dtype[Any] | type,
    deadline: DeadlinePoll,
) -> np.ndarray:
    if not deadline.deadline:
        return np.asarray(values, dtype=dtype)
    out = np.empty(int(count), dtype=dtype)
    source = values if isinstance(values, (list, tuple, array)) else list(cast(Any, values))
    for start in range(0, int(count), _CHECK_INTERVAL):
        deadline.check()
        stop = min(int(count), start + _CHECK_INTERVAL)
        out[start:stop] = source[start:stop]
    deadline.check()
    return out


def _contiguous_frozen(
    value: np.ndarray,
    *,
    dtype: np.dtype[Any] | type,
    deadline: DeadlinePoll,
) -> np.ndarray:
    source = np.asarray(value)
    if not deadline.deadline:
        return _frozen_copy(source, dtype=dtype)
    target_dtype = np.dtype(dtype)
    if source.dtype == target_dtype and source.flags.c_contiguous:
        # Every prepared output already has its final dtype/layout. Copy once
        # into bytes-backed storage; the working estimate prices this bounded
        # terminal copy, and checks bracket the only uninterruptible C loop.
        deadline.check()
        frozen = _frozen_copy(source)
        deadline.check()
        return frozen
    out = np.empty(source.shape, dtype=dtype, order="C")
    for start in range(0, int(source.size), 1 << 20):
        deadline.check()
        stop = min(int(source.size), start + (1 << 20))
        out.flat[start:stop] = source.flat[start:stop]
    deadline.check()
    frozen = _frozen_copy(out)
    deadline.check()
    return frozen


def _frozen_copy(value: object, *, dtype: np.dtype[Any] | type | None = None) -> np.ndarray:
    """Return a read-only C-contiguous copy whose bytes no caller can reach."""
    source = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(source.tobytes(), dtype=source.dtype, count=source.size).reshape(source.shape)


def _basis(matrix: np.ndarray) -> np.ndarray:
    """Return the canonical dense basis through the shared GF(2) factorization."""
    return np.asarray(GF2RowSpace(np.asarray(matrix))._basis_for_internal_use(), dtype=np.uint8)


def _prepared_output_bytes(
    matrix: np.ndarray,
    detector_matrix: np.ndarray,
    observable_matrix: np.ndarray | None,
    probabilities: np.ndarray,
    source_offsets: np.ndarray,
    source_indices: np.ndarray,
    selected_detector_indices: np.ndarray | None = None,
) -> int:
    """Return bytes owned by a prepared result without double-counting aliases."""
    arrays = [matrix, probabilities, source_offsets, source_indices]
    if detector_matrix is not matrix:
        arrays.append(detector_matrix)
    if observable_matrix is not None:
        arrays.append(observable_matrix)
    if selected_detector_indices is not None:
        arrays.append(selected_detector_indices)
    return int(sum(int(value.nbytes) for value in arrays))


def _prepared_digest(
    *,
    row_scope: Literal["detectors", "detectors-and-observables"],
    duplicate_semantics: Literal["mechanisms", "effect-parity"],
    boundary_policy: Literal["project", "closed", "error"],
    source_detectors: int,
    source_observables: int,
    source_errors: int,
    matrix: np.ndarray,
    detector_matrix: np.ndarray,
    observable_matrix: np.ndarray | None,
    probabilities: np.ndarray,
    source_offsets: np.ndarray,
    source_indices: np.ndarray,
    selected_detectors: np.ndarray,
) -> str:
    """Hash the canonical prepared structure, including component rowspaces."""
    return _structural_digest(
        matrix=matrix,
        detector_matrix=detector_matrix,
        observable_matrix=observable_matrix,
        probabilities=probabilities,
        source_offsets=source_offsets,
        source_indices=source_indices,
        selected_detectors=selected_detectors,
        source_detectors=source_detectors,
        source_observables=source_observables,
        source_errors=source_errors,
        row_scope=row_scope,
        duplicate_semantics=duplicate_semantics,
        boundary_policy=boundary_policy,
        deadline=DeadlinePoll(),
    )


def _clear_list(values: list[Any], *, deadline: DeadlinePoll) -> None:
    if not deadline.deadline:
        values.clear()
        return
    while values:
        deadline.check()
        del values[-_CHECK_INTERVAL:]
    deadline.check()


@dataclass(frozen=True, slots=True)
class _ResolvedDemControls:
    row_scope: Literal["detectors", "detectors-and-observables"]
    duplicate_semantics: Literal["mechanisms", "effect-parity"]
    boundary_policy: Literal["project", "closed", "error"]
    drop_zero_probability: bool
    drop_zero_effects: bool
    reduce_rows: bool
    budget: DemPreprocessBudget
    coordinate_filter: DetectorCoordinateFilter | None
    selected_chromobius_basis: str | None
    auto_chromobius_basis: bool


def _resolve_dem_controls(
    *,
    row_scope: object,
    duplicate_semantics: object,
    detector_indices: object | None,
    coordinate_filter: object | None,
    chromobius_basis: object | None,
    boundary_policy: object,
    drop_zero_probability: object,
    drop_zero_effects: object,
    reduce_rows: object,
    budget: object | None,
) -> _ResolvedDemControls:
    row_scope_value = _resolve_scope(row_scope)
    duplicate_value = _resolve_duplicate_semantics(duplicate_semantics)
    boundary_value = _resolve_boundary_policy(
        boundary_policy,
        detector_filter_requested=bool(
            detector_indices is not None or coordinate_filter is not None or chromobius_basis is not None
        ),
    )
    for name, value in (
        ("drop_zero_probability", drop_zero_probability),
        ("drop_zero_effects", drop_zero_effects),
        ("reduce_rows", reduce_rows),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be bool")
    limits = budget if budget is not None else DemPreprocessBudget()
    if not isinstance(limits, DemPreprocessBudget):
        raise TypeError("budget must be a DemPreprocessBudget or None")
    if coordinate_filter is not None and not isinstance(coordinate_filter, DetectorCoordinateFilter):
        raise TypeError("coordinate_filter must be a DetectorCoordinateFilter or None")
    if detector_indices is not None:
        if isinstance(detector_indices, (str, bytes)):
            raise TypeError("detector_indices must be an iterable of exact integers")
        try:
            iter(cast(Any, detector_indices))
        except TypeError as exc:
            raise TypeError("detector_indices must be an iterable of exact integers") from exc
    if detector_indices is not None and coordinate_filter is not None:
        raise ValueError("choose detector_indices or coordinate_filter, not both")

    normalized_filter = coordinate_filter
    selected_basis: str | None = None
    auto_chromobius_basis = False
    if chromobius_basis is not None:
        if detector_indices is not None or normalized_filter is not None:
            raise ValueError("chromobius_basis cannot be combined with detector_indices or coordinate_filter")
        if not isinstance(chromobius_basis, str):
            raise TypeError("chromobius_basis must be a string or None")
        basis_token = chromobius_basis
        if basis_token == "auto":
            auto_chromobius_basis = True
        elif basis_token in {"X", "Z"}:
            selected_basis = basis_token
            normalized_filter = chromobius_coordinate_filter(basis_token, missing_coordinate="exclude")
        else:
            raise ValueError("chromobius_basis must be 'X', 'Z', 'auto', or None")

    return _ResolvedDemControls(
        row_scope=row_scope_value,
        duplicate_semantics=duplicate_value,
        boundary_policy=boundary_value,
        drop_zero_probability=bool(drop_zero_probability),
        drop_zero_effects=bool(drop_zero_effects),
        reduce_rows=bool(reduce_rows),
        budget=limits,
        coordinate_filter=normalized_filter,
        selected_chromobius_basis=selected_basis,
        auto_chromobius_basis=auto_chromobius_basis,
    )


def _deadline_refusal(message: str) -> PreparedDemMatrix:
    raise DemPreprocessLimitError("timeout", f"DEM preprocessing stopped at the call deadline: {message}")


def prepare_dem_code_matrix(
    dem: stim.Circuit | stim.DetectorErrorModel,
    *,
    row_scope: Literal["detectors", "detectors-and-observables"],
    duplicate_semantics: Literal["mechanisms", "effect-parity"],
    detector_indices: Sequence[int] | None = None,
    coordinate_filter: DetectorCoordinateFilter | None = None,
    chromobius_basis: Literal["X", "Z", "auto"] | str | None = None,
    boundary_policy: Literal["project", "closed", "error"] | None = None,
    drop_zero_probability: bool = True,
    drop_zero_effects: bool = True,
    reduce_rows: bool = True,
    budget: DemPreprocessBudget | None = None,
    timeout_sec: float | None = None,
) -> PreparedDemMatrix:
    """Prepare a binary matrix from a Stim circuit or undecomposed DEM.

    Args:
        dem: `stim.Circuit` (converted with `decompose_errors=False`) or undecomposed `stim.DetectorErrorModel`.
        row_scope: `"detectors"` or `"detectors-and-observables"`.
        duplicate_semantics: `"mechanisms"` to keep separate instructions or
            `"effect-parity"` to merge equal effects by odd-parity prior.
        detector_indices: Explicit detector indices to retain (`None` keeps all).
        coordinate_filter: `DetectorCoordinateFilter` to apply (`None` skips coordinate filtering).
        chromobius_basis: `"X"`, `"Z"` or `"auto"` Chromobius basis filter (`None` disables;
            mutually exclusive with `detector_indices` and `coordinate_filter`).
        boundary_policy: `"closed"`, `"project"` or `"error"` (`None` uses `"closed"`
            when filtering detectors and `"project"` otherwise).
        drop_zero_probability: When `True` (default), drop zero-prior mechanisms.
        drop_zero_effects: When `True` (default), drop columns with zero selected effect.
        reduce_rows: When `True` (default), reduce `matrix` to a canonical GF(2) basis.
        budget: `DemPreprocessBudget` caps (`None` uses default limits).
        timeout_sec: Preparation deadline in seconds (`None` or `0` is unbounded).

    Returns:
        `PreparedDemMatrix` containing read-only binary matrices, column priors and provenance.

    Raises:
        DemPreprocessLimitError: A size, work or time limit is exceeded.
        ValueError: The DEM or filter configuration is invalid.
    """
    options = {
        "row_scope": row_scope,
        "duplicate_semantics": duplicate_semantics,
        "detector_indices": detector_indices,
        "coordinate_filter": coordinate_filter,
        "chromobius_basis": chromobius_basis,
        "boundary_policy": boundary_policy,
        "drop_zero_probability": drop_zero_probability,
        "drop_zero_effects": drop_zero_effects,
        "reduce_rows": reduce_rows,
        "budget": budget,
    }
    circuit = callable(getattr(dem, "detector_error_model", None))
    if circuit:
        # Refuse bad options before the circuit builds its DEM.
        _resolve_dem_controls(**options)

    def run() -> PreparedDemMatrix:
        model = dem
        if circuit:
            model = cast(_CircuitWithDem, dem).detector_error_model(decompose_errors=False)
            remaining_sec()
        return _prepare_dem_code_matrix(model, **cast(Any, options))

    return run_bounded(timeout_sec, run, _deadline_refusal)


def _prepare_dem_code_matrix(
    dem: object,
    *,
    row_scope: Literal["detectors", "detectors-and-observables"],
    duplicate_semantics: Literal["mechanisms", "effect-parity"],
    detector_indices: object | None = None,
    coordinate_filter: DetectorCoordinateFilter | None = None,
    chromobius_basis: Literal["X", "Z", "auto"] | str | None = None,
    boundary_policy: Literal["project", "closed", "error"] | None = None,
    drop_zero_probability: bool = True,
    drop_zero_effects: bool = True,
    reduce_rows: bool = True,
    budget: DemPreprocessBudget | None = None,
) -> PreparedDemMatrix:
    started = time.perf_counter()
    controls = _resolve_dem_controls(
        row_scope=row_scope,
        duplicate_semantics=duplicate_semantics,
        detector_indices=detector_indices,
        coordinate_filter=coordinate_filter,
        chromobius_basis=chromobius_basis,
        boundary_policy=boundary_policy,
        drop_zero_probability=drop_zero_probability,
        drop_zero_effects=drop_zero_effects,
        reduce_rows=reduce_rows,
        budget=budget,
    )
    row_scope_value = controls.row_scope
    duplicate_value = controls.duplicate_semantics
    boundary_value = controls.boundary_policy
    drop_zero_probability = controls.drop_zero_probability
    drop_zero_effects = controls.drop_zero_effects
    reduce_rows = controls.reduce_rows
    limits = controls.budget
    coordinate_filter = controls.coordinate_filter
    selected_basis = controls.selected_chromobius_basis
    auto_chromobius_basis = controls.auto_chromobius_basis
    # The deadline covers the complete interaction with the DEM object. Its
    # metadata properties are protocol calls (and may enter Python or native
    # code), so poll the deadline before reading each of them.
    deadline = DeadlinePoll()
    deadline.check()
    model = cast(_DetectorErrorModel, dem)
    try:
        n_detectors = _exact_nonnegative_integer(model.num_detectors, name="DEM num_detectors")
        deadline.check()
        n_observables = _exact_nonnegative_integer(model.num_observables, name="DEM num_observables")
        deadline.check()
        n_errors = _exact_nonnegative_integer(model.num_errors, name="DEM num_errors")
        deadline.check()
    except AttributeError as exc:
        raise TypeError("dem must expose num_detectors, num_observables, and num_errors") from exc
    if n_errors > limits.max_errors:
        raise DemPreprocessLimitError(
            "max_errors",
            f"DEM declares {n_errors} expanded errors, exceeding max_errors={limits.max_errors}",
        )
    declared_rows = n_detectors + n_observables
    if declared_rows > limits.max_rows:
        raise DemPreprocessLimitError(
            "max_rows",
            f"DEM declares {declared_rows} rows, exceeding max_rows={limits.max_rows}",
        )
    coordinate_floor = n_detectors * 128
    if coordinate_floor > limits.max_working_bytes:
        raise DemPreprocessLimitError(
            "max_working_bytes",
            "DEM detector-coordinate index estimate "
            f"{coordinate_floor} exceeds max_working_bytes={limits.max_working_bytes}",
        )
    coordinates, coordinate_working_estimate, coordinate_query_peak = _detector_coordinates(
        model,
        n_detectors,
        max_working_bytes=limits.max_working_bytes,
        deadline=deadline,
    )
    if coordinate_working_estimate > limits.max_working_bytes:
        raise DemPreprocessLimitError(
            "max_working_bytes",
            "DEM detector-coordinate estimate "
            f"{coordinate_working_estimate} exceeds max_working_bytes={limits.max_working_bytes}",
        )
    deadline.check()
    selection_query_peak = coordinate_query_peak
    chromobius_x_membership: np.ndarray | None = None
    chromobius_z_membership: np.ndarray | None = None
    chromobius_mask_working = 0
    if auto_chromobius_basis:
        chromobius_mask_working = n_detectors * 2
        membership_peak = coordinate_working_estimate + chromobius_mask_working
        if membership_peak > limits.max_working_bytes:
            raise DemPreprocessLimitError(
                "max_working_bytes",
                f"DEM Chromobius membership estimate {membership_peak} exceeds "
                f"max_working_bytes={limits.max_working_bytes}",
            )
        chromobius_x_membership, chromobius_z_membership = _chromobius_membership_masks(
            coordinates,
            deadline=deadline,
        )
        selection_query_peak = max(selection_query_peak, membership_peak)
    parser_coordinate_working_estimate = coordinate_working_estimate + chromobius_mask_working

    def normalize_selection(*, additional_working: int) -> tuple[np.ndarray, np.ndarray, int]:
        nonlocal selection_query_peak
        if detector_indices is not None:
            transient_per_detector = 128
        elif coordinate_filter is not None:
            transient_per_detector = 96
        else:
            transient_per_detector = 24
        selection_peak = coordinate_working_estimate + n_detectors * transient_per_detector + additional_working
        if selection_peak > limits.max_working_bytes:
            raise DemPreprocessLimitError(
                "max_working_bytes",
                f"DEM coordinate-selection estimate {selection_peak} exceeds "
                f"max_working_bytes={limits.max_working_bytes}",
            )
        selection_query_peak = max(selection_query_peak, selection_peak)
        selected, mapping = _normalize_detector_selection(
            n_detectors=n_detectors,
            coordinates=coordinates,
            detector_indices=detector_indices,
            coordinate_filter=coordinate_filter,
            deadline=deadline,
        )
        estimate = coordinate_working_estimate + n_detectors * 8 + int(selected.size) * 8
        peak = estimate + additional_working
        if peak > limits.max_working_bytes:
            raise DemPreprocessLimitError(
                "max_working_bytes",
                f"DEM coordinate-selection estimate {peak} exceeds max_working_bytes={limits.max_working_bytes}",
            )
        return selected, mapping, estimate

    if not auto_chromobius_basis:
        selected_detectors, row_map, coordinate_working_estimate = normalize_selection(
            additional_working=0,
        )

    parse_started = time.perf_counter()
    parser_stats = _ParserStats()
    if auto_chromobius_basis:
        mechanism_scan = _iter_undecomposed_errors(
            model,
            n_detectors=n_detectors,
            n_observables=n_observables,
            coordinate_working_estimate=parser_coordinate_working_estimate,
            budget=limits,
            stats=parser_stats,
            deadline=deadline,
        )
        assert chromobius_x_membership is not None
        assert chromobius_z_membership is not None
        selected_basis = _infer_chromobius_basis_from_mechanisms(
            mechanism_scan,
            x_membership=chromobius_x_membership,
            z_membership=chromobius_z_membership,
            deadline=deadline,
        )
        del mechanism_scan
        del chromobius_x_membership, chromobius_z_membership
        coordinate_filter = chromobius_coordinate_filter(selected_basis, missing_coordinate="exclude")
        selection_live_working = parser_stats.max_instruction_working_bytes + parser_stats.cache_working_bytes
        selected_detectors, row_map, coordinate_working_estimate = normalize_selection(
            additional_working=selection_live_working,
        )
    selected_count = int(selected_detectors.size)
    all_detectors_selected = selected_count == n_detectors
    row_count = selected_count + (n_observables if row_scope_value == "detectors-and-observables" else 0)
    counters = _Counters()

    def mechanism_source() -> Iterator[_Mechanism]:
        return _iter_undecomposed_errors(
            model,
            n_detectors=n_detectors,
            n_observables=n_observables,
            coordinate_working_estimate=coordinate_working_estimate,
            budget=limits,
            stats=parser_stats,
            deadline=deadline,
        )

    signatures: list[tuple[int, ...]] = []
    probabilities_list: list[float] = []
    source_effect = array("q")
    source_ordinal = array("q")
    signature_entries = 0

    if duplicate_value == "effect-parity":
        effect_index: dict[tuple[int, ...], int] = {}
        # Every prior of an effect seen more than once; folded after parsing.
        duplicate_priors: dict[int, list[float]] = {}
        for mechanism_ordinal, mechanism in enumerate(mechanism_source(), start=1):
            if mechanism_ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
            prepared = _effect_signature(
                mechanism,
                row_map=row_map,
                all_detectors_selected=all_detectors_selected,
                selected_detector_count=selected_count,
                row_scope=row_scope_value,
                boundary_policy=boundary_value,
                drop_zero_probability=bool(drop_zero_probability),
                drop_zero_effects=bool(drop_zero_effects),
                counters=counters,
                deadline=deadline,
            )
            if prepared is None:
                continue
            signature, probability = prepared
            index = effect_index.get(signature)
            if index is None:
                index = len(signatures)
                if index >= limits.max_unique_effects:
                    raise DemPreprocessLimitError(
                        "max_unique_effects",
                        f"DEM exceeds max_unique_effects={limits.max_unique_effects}",
                    )
                effect_index[signature] = index
                signatures.append(signature)
                probabilities_list.append(probability)
                signature_entries += len(signature)
            else:
                duplicate_priors.setdefault(index, [probabilities_list[index]]).append(probability)
            source_effect.append(index)
            source_ordinal.append(mechanism.source_index)
            working = _working_bytes_estimate(
                unique_effects=len(signatures),
                source_links=len(source_ordinal),
                signature_entries=signature_entries,
                effect_parity=True,
            )
            working += (
                coordinate_working_estimate
                + parser_stats.max_instruction_working_bytes
                + parser_stats.cache_working_bytes
            )
            if working > limits.max_working_bytes:
                raise DemPreprocessLimitError(
                    "max_working_bytes",
                    f"DEM signature table estimate {working} exceeds max_working_bytes={limits.max_working_bytes}",
                )
        del effect_index
        # The priors of one effect fold in ascending order, so the merged
        # prior does not depend on the order of the DEM lines.
        for folded, (index, priors) in enumerate(duplicate_priors.items(), start=1):
            if folded % _CHECK_INTERVAL == 0:
                deadline.check()
            priors.sort()
            merged = priors[0]
            for prior in priors[1:]:
                merged = _merge_parity_probability(merged, prior)
            probabilities_list[index] = merged
        del duplicate_priors
    else:
        # Retain compact sparse signatures once, then materialize in bulk. This
        # avoids reparsing the DEM while the working-memory cap still bounds
        # the signature table.
        for mechanism_ordinal, mechanism in enumerate(mechanism_source(), start=1):
            if mechanism_ordinal % _CHECK_INTERVAL == 0:
                deadline.check()
            prepared = _effect_signature(
                mechanism,
                row_map=row_map,
                all_detectors_selected=all_detectors_selected,
                selected_detector_count=selected_count,
                row_scope=row_scope_value,
                boundary_policy=boundary_value,
                drop_zero_probability=bool(drop_zero_probability),
                drop_zero_effects=bool(drop_zero_effects),
                counters=counters,
                deadline=deadline,
            )
            if prepared is not None:
                signature, probability = prepared
                if len(signatures) >= limits.max_unique_effects:
                    raise DemPreprocessLimitError(
                        "max_unique_effects",
                        f"retained mechanism count exceeds max_unique_effects={limits.max_unique_effects}",
                    )
                signatures.append(signature)
                probabilities_list.append(probability)
                source_ordinal.append(mechanism.source_index)
                signature_entries += len(signature)
                working = _working_bytes_estimate(
                    unique_effects=len(signatures),
                    source_links=len(source_ordinal),
                    signature_entries=signature_entries,
                    effect_parity=False,
                )
                working += (
                    coordinate_working_estimate
                    + parser_stats.max_instruction_working_bytes
                    + parser_stats.cache_working_bytes
                )
                if working > limits.max_working_bytes:
                    raise DemPreprocessLimitError(
                        "max_working_bytes",
                        f"DEM mechanism table estimate {working} exceeds max_working_bytes={limits.max_working_bytes}",
                    )

    del row_map
    parse_seconds = time.perf_counter() - parse_started
    duplicate_columns_merged = (
        max(0, len(source_ordinal) - len(signatures)) if duplicate_value == "effect-parity" else 0
    )
    merged_zero_probability_dropped = 0
    if duplicate_value == "effect-parity":
        if not deadline.deadline:
            keep_old = [
                index
                for index, probability in enumerate(probabilities_list)
                if not (drop_zero_probability and probability == 0.0)
            ]
        else:
            keep_old = []
            for index, probability in enumerate(probabilities_list):
                if index % _CHECK_INTERVAL == 0:
                    deadline.check()
                if not (drop_zero_probability and probability == 0.0):
                    keep_old.append(index)
        merged_zero_probability_dropped = len(probabilities_list) - len(keep_old)
        if merged_zero_probability_dropped:
            old_to_new = np.empty(len(probabilities_list), dtype=np.int64)
            if not deadline.deadline:
                old_to_new.fill(-1)
                old_to_new[np.asarray(keep_old, dtype=np.int64)] = np.arange(len(keep_old), dtype=np.int64)
                signatures = [signatures[index] for index in keep_old]
                probabilities_list = [probabilities_list[index] for index in keep_old]
            else:
                for start in range(0, len(probabilities_list), _CHECK_INTERVAL):
                    deadline.check()
                    old_to_new[start : start + _CHECK_INTERVAL] = -1
                filtered_signatures: list[tuple[int, ...]] = []
                filtered_probabilities: list[float] = []
                for new_index, old_index in enumerate(keep_old):
                    if new_index % _CHECK_INTERVAL == 0:
                        deadline.check()
                    old_to_new[old_index] = new_index
                    filtered_signatures.append(signatures[old_index])
                    filtered_probabilities.append(probabilities_list[old_index])
                old_signatures = signatures
                old_probabilities = probabilities_list
                signatures = filtered_signatures
                probabilities_list = filtered_probabilities
                _clear_list(old_signatures, deadline=deadline)
                _clear_list(old_probabilities, deadline=deadline)
            effect_ids = np.frombuffer(source_effect, dtype=np.int64)
            source_ids = np.frombuffer(source_ordinal, dtype=np.int64)
            if not deadline.deadline:
                mapped = old_to_new[effect_ids]
                keep_links = mapped >= 0
                source_effect_array = mapped[keep_links]
                source_ordinal_array = source_ids[keep_links].copy()
            else:
                mapped = np.empty(int(effect_ids.size), dtype=np.int64)
                keep_links = np.empty(int(effect_ids.size), dtype=bool)
                kept_links = 0
                for start in range(0, int(effect_ids.size), _CHECK_INTERVAL):
                    deadline.check()
                    stop = min(int(effect_ids.size), start + _CHECK_INTERVAL)
                    mapped[start:stop] = old_to_new[effect_ids[start:stop]]
                    keep_links[start:stop] = mapped[start:stop] >= 0
                    kept_links += int(np.count_nonzero(keep_links[start:stop]))
                source_effect_array = np.empty(kept_links, dtype=np.int64)
                source_ordinal_array = np.empty(kept_links, dtype=np.int64)
                output_start = 0
                for start in range(0, int(effect_ids.size), _CHECK_INTERVAL):
                    deadline.check()
                    stop = min(int(effect_ids.size), start + _CHECK_INTERVAL)
                    chunk_keep = keep_links[start:stop]
                    count = int(np.count_nonzero(chunk_keep))
                    source_effect_array[output_start : output_start + count] = mapped[start:stop][chunk_keep]
                    source_ordinal_array[output_start : output_start + count] = source_ids[start:stop][chunk_keep]
                    output_start += count
        else:
            source_effect_array = _sequence_array(
                source_effect,
                count=len(source_effect),
                dtype=np.int64,
                deadline=deadline,
            )
            source_ordinal_array = _sequence_array(
                source_ordinal,
                count=len(source_ordinal),
                dtype=np.int64,
                deadline=deadline,
            )
        column_count = len(signatures)
        source_link_count = int(source_ordinal_array.size)
    else:
        column_count = len(signatures)
        source_link_count = len(source_ordinal)

    output_bytes = _check_output_budget(
        rows=row_count,
        columns=column_count,
        source_links=source_link_count,
        selected_detectors=selected_count,
        component_rows=row_count if row_scope_value == "detectors-and-observables" else 0,
        budget=limits,
    )
    signature_working_estimate = (
        _working_bytes_estimate(
            unique_effects=column_count,
            source_links=source_link_count,
            signature_entries=signature_entries,
            effect_parity=duplicate_value == "effect-parity",
        )
        if column_count
        else 0
    )
    dense_bytes = row_count * column_count
    packed_bytes = row_count * ((column_count + 63) // 64) * 8
    largest_immutable_copy = max(
        dense_bytes,
        column_count * 8,
        (column_count + 1) * 8,
        source_link_count * 8,
        selected_count * 8,
    )
    working_estimate = max(
        coordinate_query_peak,
        selection_query_peak,
        coordinate_working_estimate
        + parser_stats.max_instruction_working_bytes
        + parser_stats.cache_working_bytes
        + signature_working_estimate,
        coordinate_working_estimate + signature_working_estimate,
        coordinate_working_estimate + signature_working_estimate + output_bytes,
        # Publishing a NumPy array read-only requires one
        # bytes-backed copy while the mutable output set is still live.
        coordinate_working_estimate + output_bytes + largest_immutable_copy,
        coordinate_working_estimate + signature_working_estimate + output_bytes + signature_entries * 16,
        coordinate_working_estimate + signature_working_estimate + output_bytes + row_count * 2,
    )
    if reduce_rows or row_scope_value == "detectors-and-observables":
        working_estimate = max(
            working_estimate,
            coordinate_working_estimate + output_bytes + dense_bytes * 5 + packed_bytes * 4,
        )
    if working_estimate > limits.max_working_bytes:
        raise DemPreprocessLimitError(
            "max_working_bytes",
            f"DEM preprocessing peak estimate {working_estimate} exceeds max_working_bytes={limits.max_working_bytes}",
        )

    materialize_started = time.perf_counter()
    deadline.check()
    matrix = _materialize_signatures(
        signatures,
        rows=row_count,
        columns=column_count,
        deadline=deadline,
    )
    zero_rows_before_reduction = _zero_row_count(matrix, deadline=deadline)
    deadline.check()
    probabilities = _sequence_array(
        probabilities_list,
        count=column_count,
        dtype=np.float64,
        deadline=deadline,
    )
    if duplicate_value == "effect-parity":
        if source_link_count:
            if not deadline.deadline:
                order = np.argsort(source_effect_array, kind="stable")
                source_indices = source_ordinal_array[order]
                # Counts do not depend on the stable provenance ordering.  Use
                # the original effect ids directly so this bulk path does not
                # retain a second source-link-sized int64 array to feed
                # `bincount`.  `source_indices` remains stably grouped by
                # effect through `order` below.
                counts = np.bincount(source_effect_array, minlength=column_count).astype(np.int64, copy=False)
            else:
                counts = np.zeros(column_count, dtype=np.int64)
                for start in range(0, source_link_count, _CHECK_INTERVAL):
                    deadline.check()
                    stop = min(source_link_count, start + _CHECK_INTERVAL)
                    np.add.at(counts, source_effect_array[start:stop], 1)
        else:
            source_indices = np.zeros(0, dtype=np.int64)
            counts = np.zeros(column_count, dtype=np.int64)
        source_offsets = np.empty(column_count + 1, dtype=np.int64)
        source_offsets[0] = 0
        if not deadline.deadline:
            np.cumsum(counts, out=source_offsets[1:])
        else:
            running = 0
            for start in range(0, column_count, _CHECK_INTERVAL):
                deadline.check()
                stop = min(column_count, start + _CHECK_INTERVAL)
                chunk = np.cumsum(counts[start:stop], dtype=np.int64) + running
                source_offsets[start + 1 : stop + 1] = chunk
                if chunk.size:
                    running = int(chunk[-1])
            if source_link_count:
                source_indices = np.empty(source_link_count, dtype=np.int64)
                positions = np.empty(column_count, dtype=np.int64)
                for start in range(0, column_count, _CHECK_INTERVAL):
                    deadline.check()
                    stop = min(column_count, start + _CHECK_INTERVAL)
                    positions[start:stop] = source_offsets[start:stop]
                deadline.check()
                for start in range(0, source_link_count, _CHECK_INTERVAL):
                    deadline.check()
                    stop = min(source_link_count, start + _CHECK_INTERVAL)
                    for effect_value, ordinal_value in zip(
                        source_effect_array[start:stop],
                        source_ordinal_array[start:stop],
                        strict=True,
                    ):
                        effect_output_index = int(effect_value)
                        position = int(positions[effect_output_index])
                        source_indices[position] = int(ordinal_value)
                        positions[effect_output_index] += 1
                del positions
        if source_link_count and not deadline.deadline:
            del order
        del counts
    else:
        source_indices = _sequence_array(
            source_ordinal,
            count=source_link_count,
            dtype=np.int64,
            deadline=deadline,
        )
        if not deadline.deadline:
            source_offsets = np.arange(column_count + 1, dtype=np.int64)
        else:
            source_offsets = np.empty(column_count + 1, dtype=np.int64)
            for start in range(0, column_count + 1, _CHECK_INTERVAL):
                deadline.check()
                stop = min(column_count + 1, start + _CHECK_INTERVAL)
                source_offsets[start:stop] = np.arange(start, stop, dtype=np.int64)
    materialize_seconds = time.perf_counter() - materialize_started

    _clear_list(signatures, deadline=deadline)
    _clear_list(probabilities_list, deadline=deadline)
    del source_effect, source_ordinal
    if duplicate_value == "effect-parity":
        del source_effect_array, source_ordinal_array
        del keep_old
        if merged_zero_probability_dropped:
            del effect_ids, keep_links, mapped, old_to_new, source_ids

    reduce_started = time.perf_counter()
    observable_matrix: np.ndarray | None = None
    if row_scope_value == "detectors-and-observables":
        detector_space = GF2RowSpace(
            matrix[:selected_count],
            check=deadline.check if deadline.deadline else None,
        )
        detector_matrix = detector_space._basis_for_internal_use()
        del detector_space
        observable_space = GF2RowSpace(
            matrix[selected_count:],
            check=deadline.check if deadline.deadline else None,
        )
        observable_matrix = observable_space._basis_for_internal_use()
        del observable_space
    else:
        detector_matrix = matrix
    if reduce_rows:
        rowspace = GF2RowSpace(
            matrix,
            check=deadline.check if deadline.deadline else None,
        )
        deadline.check()
        rank: int | None = rowspace.rank
        basis = rowspace._basis_for_internal_use()
        del rowspace
        matrix = basis
    else:
        rank = None
    matrix = _contiguous_frozen(matrix, dtype=np.uint8, deadline=deadline)
    if row_scope_value == "detectors":
        # The detector matrix is the prepared matrix itself for detector-only
        # scope, avoiding a redundant immutable allocation.
        detector_matrix = matrix
    else:
        detector_matrix = _contiguous_frozen(detector_matrix, dtype=np.uint8, deadline=deadline)
        assert observable_matrix is not None
        observable_matrix = _contiguous_frozen(observable_matrix, dtype=np.uint8, deadline=deadline)
    reduce_seconds = time.perf_counter() - reduce_started

    probabilities = _contiguous_frozen(probabilities, dtype=np.float64, deadline=deadline)
    source_offsets = _contiguous_frozen(source_offsets, dtype=np.int64, deadline=deadline)
    source_indices = _contiguous_frozen(source_indices, dtype=np.int64, deadline=deadline)
    selected_detectors = _contiguous_frozen(selected_detectors, dtype=np.int64, deadline=deadline)
    selected_coordinates: Sequence[tuple[float, ...]]
    if not deadline.deadline:
        selected_coordinates = tuple(coordinates[int(index)] for index in selected_detectors)
    else:
        # Keep a read-only indexed view over the already-normalized coordinate
        # tuples.  Converting a large list to `tuple` would be one final
        # unpolled pointer-copy after every useful phase had completed.
        selected_coordinates = _CoordinateSequence(coordinates, selected_detectors)
        deadline.check()
    digest = _structural_digest(
        matrix=matrix,
        detector_matrix=detector_matrix,
        observable_matrix=observable_matrix,
        probabilities=probabilities,
        source_offsets=source_offsets,
        source_indices=source_indices,
        selected_detectors=selected_detectors,
        source_detectors=n_detectors,
        source_observables=n_observables,
        source_errors=n_errors,
        row_scope=row_scope_value,
        duplicate_semantics=duplicate_value,
        boundary_policy=boundary_value,
        deadline=deadline,
    )
    deadline.check()
    total_seconds = time.perf_counter() - started
    report = DemPreparationReport(
        row_scope=row_scope_value,
        duplicate_semantics=duplicate_value,
        boundary_policy=boundary_value,
        selected_chromobius_basis=selected_basis,
        source_detectors=n_detectors,
        source_observables=n_observables,
        source_errors=n_errors,
        selected_detectors=selected_count,
        logical_rows_included=n_observables if row_scope_value == "detectors-and-observables" else 0,
        crossing_mechanisms=counters.crossing,
        boundary_dropped=counters.boundary_dropped,
        zero_probability_dropped=counters.zero_probability,
        targetless_zero_dropped=counters.targetless_zero,
        normalization_zero_dropped=counters.normalization_zero,
        observable_only_zero_dropped=counters.observable_only_zero,
        projection_zero_dropped=counters.projection_zero,
        duplicate_columns_merged=duplicate_columns_merged,
        merged_zero_probability_dropped=merged_zero_probability_dropped,
        output_columns=int(matrix.shape[1]),
        rows_before_reduction=row_count,
        zero_rows_before_reduction=zero_rows_before_reduction,
        output_rows=int(matrix.shape[0]),
        rank=rank,
        redundant_rows_removed=row_count - rank if rank is not None else 0,
        dependent_nonzero_rows_removed=(row_count - rank - zero_rows_before_reduction if rank is not None else 0),
        output_rows_are_algebraic_basis=bool(reduce_rows),
        output_bytes=output_bytes,
        working_bytes_estimate=working_estimate,
        expanded_raw_targets=parser_stats.expanded_raw_targets,
        target_visits=parser_stats.target_visits,
        max_instruction_working_bytes=parser_stats.max_instruction_working_bytes,
        parser_cache_working_bytes=parser_stats.cache_working_bytes,
        parse_seconds=parse_seconds,
        materialize_seconds=materialize_seconds,
        reduce_seconds=reduce_seconds,
        total_seconds=total_seconds,
        structural_sha256=digest,
    )
    return PreparedDemMatrix(
        matrix=matrix,
        detector_matrix=detector_matrix,
        observable_matrix=observable_matrix,
        probabilities=probabilities,
        source_offsets=source_offsets,
        source_indices=source_indices,
        selected_detector_indices=selected_detectors,
        selected_detector_coordinates=selected_coordinates,
        report=report,
    )
