"""Search plans and the configuration records they are built from.

One automorphism or low-weight call becomes a single `SearchPlan` before any
transport is selected; every component reads its settings from it.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._linalg.packing import PackedRows

# Search controls that have no meaning without a low-weight search.
NO_SEARCH_REJECTED_OPTIONS = (
    "trials",
    "max_vectors",
    "stab_trials",
    "stab_target",
    "max_exhaustive_rows",
    "low_weight_timeout_sec",
    "completion_mode",
)


def reject_no_search_options(method: object, options: Mapping[str, Any]) -> None:
    """Raise when a search control is set for a no-search run.

    `low_weight_method="none"` (or supplied rows) uses the given rows as they
    are, so it rejects every low-weight search budget and every completion
    policy other than `"off"`.
    """
    if method != "none":
        return
    offending = [
        name
        for name in NO_SEARCH_REJECTED_OPTIONS
        if options.get(name) is not None and not (name == "completion_mode" and options.get(name) == "off")
    ]
    if offending:
        raise ValueError(
            f"{', '.join(offending)} set with low_weight_method='none' or supplied rows; "
            "these control a low-weight search that does not run"
        )


@dataclass(slots=True)
class InvariantRowSink:
    """In-process destination of a call's final invariant rows.

    It takes the place of a vector dump file for an in-process consumer: the
    call stores the finalizer-approved rows (dense `int8` or packed) in `rows`
    where it would otherwise write the dump.
    """

    rows: np.ndarray | PackedRows | None = None
    auxiliary_rows: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class FindAutomorphismsConfig:
    """Complete configuration of one automorphism search call."""

    matrix: np.ndarray
    vectors: np.ndarray | PackedRows | None
    desauto_path: str | None
    desauto_mode: str
    desauto_base_size: int
    desauto_strong_gens: int
    desauto_reduce_threshold: int
    desauto_max_word_length: int
    desauto_vector_retry: bool
    desauto_known_subgroup_cols: object | None
    supplied_rows_stabilizer: bool
    backend: str
    tmp_dir: str
    seed: int
    completion_mode: str | None
    max_exhaustive_rows: int | None
    max_vectors: int | None
    trials: int | None
    stab_trials: int | None
    stab_target: int | None
    low_weight_timeout_sec: float | None
    threads: int
    worker_thread_budget: int | None
    tb: int
    add_b: bool | None
    add_b_to_checks: bool
    low_weight_method: str
    low_weight_representation: str
    memory_budget_mb: int
    memory_guard_rows: int | None
    perm_schedule_path: str | None
    bitslice64: bool | None
    bitslice_min_cols: int
    adaptive_weight_trials: bool | None
    fixed_duration: bool
    ge_merge: str | None
    exhaustive_lazy_unpack: bool | None
    heuristic_merge_reserve: bool | None
    adaptive: bool
    profile: bool
    progress: bool | None
    diagnostics: str | None
    max_generators: int
    dump_vectors_path: str | None
    dump_vectors_sink: InvariantRowSink | None
    stern_params: Mapping[str, Any] | None
    stern_seed_count: int | None
    random_ge_params: Mapping[str, Any] | None
    low_weight_class_count: int
    store_in: str | Path | None
    store_validate: bool
    store_class_count: int
    store_out: str | Path | None
    store_format: str
    store_append: bool
    decompose: bool


@dataclass(frozen=True, slots=True)
class GenerateLowWeightCodewordsConfig:
    """Complete configuration of one low-weight row-generation call."""

    matrix: np.ndarray
    tmp_dir: str
    completion_mode: str | None
    max_exhaustive_rows: int | None
    max_vectors: int | None
    trials: int | None
    stab_trials: int | None
    stab_target: int | None
    low_weight_timeout_sec: float | None
    threads: int
    worker_thread_budget: int | None
    tb: int
    seed: int
    low_weight_method: str
    memory_budget_mb: int
    memory_guard_rows: int | None
    perm_schedule_path: str | None
    bitslice64: bool | None
    bitslice_min_cols: int
    adaptive_weight_trials: bool | None
    fixed_duration: bool
    ge_merge: str | None
    exhaustive_lazy_unpack: bool | None
    heuristic_merge_reserve: bool | None
    adaptive: bool
    profile: bool
    progress: bool | None
    diagnostics: str | None
    validation: str | None
    stern_params: Mapping[str, Any] | None
    stern_seed_count: int | None
    random_ge_params: Mapping[str, Any] | None
    low_weight_class_count: int
    store_in: str | Path | None
    store_validate: bool
    store_class_count: int
    store_out: str | Path | None
    store_format: str
    store_append: bool
    decompose: bool


@dataclass(frozen=True, slots=True)
class PreparedCode:
    """One original code and its canonical GF(2) basis."""

    # Dense numpy for automorphism searches; an optional SciPy sparse matrix
    # may be retained by the sparse random-GE route without importing
    # SciPy into the core package.
    matrix: Any
    basis: np.ndarray | None
    rank: int | None
    pivots: tuple[int, ...]
    rows: int
    cols: int
    tb: int
    # Label per position (block index modulo `n`): the smallest position of
    # its direct-sum component, from the canonical basis.
    component_labels: np.ndarray
    packed_basis: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class LowWeightConfig:
    """Resolved low-weight method and budget.

    `method` is the selector (`random-ge`, `stern`, `none` for a no-search
    run, or the internal `external` feed) and `native_method` the token the
    native engine dispatches on (`random-ge` or `external`), so verified
    caller-supplied rows keep the requested method's provenance while
    bypassing generation. `budget` holds the numeric search limits
    (`max_exhaustive_rows`, `max_vectors`, `trials`, `stab_trials`,
    `stab_target`, `low_weight_timeout_sec`, `adaptive_weight_trials`), and `explicit_budget_keys` names the subset
    the caller set explicitly. `class_count` is the number of lowest
    positive classes requested (`0` for the rank-supporting frontier).
    `completion_policy` (`"off"`, `"auto-small"` or `"required"`) is the
    policy over automatic exact completion; it decided `max_exhaustive_rows`
    and, for `required`, whether an unproven class may be returned at all.
    """

    method: str
    native_method: str
    budget: Mapping[str, Any]
    explicit_budget_keys: frozenset[str]
    class_count: int
    completion_policy: str = "auto-small"


@dataclass(frozen=True, slots=True)
class ExactBackendConfig:
    """Resolved exact-backend policy.

    `requested` is what the caller asked for and `effective` what will run
    (`desauto` or `none`). `block_constraint` says
    whether the `B` block-identity rows constrain the search.

    `base_size` is Leon's base size (`-mb:N`; `0` keeps Leon's default),
    and `vector_retry` retries an abort on explicit vectors with a larger
    row union.
    """

    requested: str
    effective: str
    block_constraint: bool
    base_size: int
    vector_retry: bool


@dataclass(frozen=True, slots=True)
class ThreadBudget:
    """One worker ceiling shared by all low-weight phases.

    `total` is the resolved worker ceiling. `seed_workers` drive
    independent seeds and `inner_workers` the per-seed windows; they may be
    nested only when their product stays within `total`.
    """

    total: int
    seed_workers: int
    inner_workers: int

    def as_dict(self) -> dict[str, int]:
        """Return the public payload representation."""
        return {
            "total": self.total,
            "seed_workers": self.seed_workers,
            "inner_workers": self.inner_workers,
        }


@dataclass(frozen=True, slots=True)
class ResourceBudget:
    """Thread, time, and memory limits shared across derived routes.

    `effective_threads` is the positive worker count used and
    `low_weight_timeout_sec` the low-weight stage ceiling in seconds (`0.0`
    is unbounded).

    `memory_budget_mb` and `memory_budget_bytes` are the same positive
    limit in MiB and bytes; `memory_budget_defaulted` says the limit is the
    default safety cap rather than a caller assertion. `memory_guard_rows`
    is an additional row-count admission guard inside that budget (`None`
    to leave it to the engine).
    """

    effective_threads: int
    low_weight_timeout_sec: float
    memory_budget_mb: int
    memory_budget_bytes: int
    memory_budget_defaulted: bool
    memory_guard_rows: int | None


@dataclass(frozen=True, slots=True)
class TransportPolicy:
    """Result policy without embedding executable behavior."""

    # Resolved result-diagnostics level: a disclosure policy that decides only
    # which views the finalized payload publishes.
    diagnostics: str = "summary"
    # Resolved validation level. Beside `diagnostics` for the same reason: it
    # decides only which independent check runs and how its work is arranged.
    validation: str = "certified"


@dataclass(frozen=True, slots=True)
class OutputStoragePolicy:
    """Codeword-store output and vector-dump persistence policy."""

    output_path: str | Path | None
    storage: str
    append: bool
    dump_vectors_path: str | None
    dump_vectors_sink: InvariantRowSink | None = None


@dataclass(frozen=True, slots=True)
class SearchPlan:
    """The prepared configuration passed between search components.

    Besides the resolved policies, a plan records what preparation found:
    the loaded codeword store (`codeword_input_*`), whether a low-weight
    search runs (`low_weight_used`), and the supplied vectors' duplicate
    count, completeness and evidence (`vectors_duplicate_rows_removed`,
    `direct_vectors_*`), with the codeword and auxiliary blocks of a split
    feed (`direct_codeword_rows`, `direct_auxiliary_rows`).
    `trials_for_external_helper` is the trial count an external helper
    receives, when the caller set one.
    """

    call: FindAutomorphismsConfig | GenerateLowWeightCodewordsConfig
    prepared_code: PreparedCode
    vectors: np.ndarray | PackedRows | None
    low_weight: LowWeightConfig
    exact_backend: ExactBackendConfig
    resources: ResourceBudget
    transport: TransportPolicy
    output: OutputStoragePolicy
    trials_for_external_helper: int | None = None
    codeword_input_meta: dict[str, object] | None = None
    codeword_input_vectors: np.ndarray | None = None
    codeword_input_duplicate_rows_removed: int = 0
    codeword_input_rows_loaded: int | None = None
    codeword_input_retained_classes: list[int] | None = None
    codeword_input_rows_after_class_filter: int = 0
    low_weight_used: bool = False
    vectors_duplicate_rows_removed: int = 0
    direct_vectors_complete: bool = False
    direct_vectors_evidence: Mapping[str, object] = field(default_factory=dict)
    direct_codeword_rows: np.ndarray | None = None
    direct_auxiliary_rows: np.ndarray | None = None
    precomputed_saturated: tuple[dict[str, object], PackedRows] | None = None


def function_defaults(function: Callable[..., Any], *, exclude: str = "") -> dict[str, Any]:
    """Return the signature defaults of `function` by parameter name, without `exclude`."""
    return {
        name: parameter.default for name, parameter in inspect.signature(function).parameters.items() if name != exclude
    }


__all__ = [
    "ExactBackendConfig",
    "FindAutomorphismsConfig",
    "GenerateLowWeightCodewordsConfig",
    "LowWeightConfig",
    "OutputStoragePolicy",
    "PreparedCode",
    "ResourceBudget",
    "SearchPlan",
    "ThreadBudget",
    "TransportPolicy",
    "function_defaults",
]
