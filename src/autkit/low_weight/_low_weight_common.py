"""Shared helpers for Python low-weight codeword adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from .._choices import (
    COMPLETION_MODE_AUTO_SMALL as COMPLETION_MODE_AUTO_SMALL,
    COMPLETION_MODE_OFF as COMPLETION_MODE_OFF,
    COMPLETION_MODE_REQUIRED as COMPLETION_MODE_REQUIRED,
    LOW_WEIGHT_COMPLETION_MODES as LOW_WEIGHT_COMPLETION_MODES,
    LOW_WEIGHT_METHOD_CHOICES as LOW_WEIGHT_METHOD_CHOICES,
)
from .._defaults import DEFAULT_SEED
from .._linalg.gf2_rref import gf2_packed_rowspace_membership_mask, gf2_rref_rows
from .._linalg.packing import LITTLE_U64, PackedRows, pack_rows
from ..automorphism._value_contract import normalize_json_value
from ..automorphism.binary_code_helpers import (
    DEFAULT_EXACT_ENUMERATION_MAX_STATES,
    _nonnegative_finite_real,
    _nonnegative_index,
    _positive_index,
    _strict_bool,
    exact_enumeration_memory_budget_bytes,
    sorted_unique_binary_rows,
    stream_binary_codeword_weight_histograms,
)
from ..matrix_io import _bin_sparse_csr, _resolve_code_matrix, as_bin_matrix, coerce_binary_matrix
from ..runtime.deadline import (
    default_low_weight_timeout,
    low_weight_share,
    run_bounded,
)
from ..runtime._decoded import int_or_none
from ..runtime._thread_budget import _thread_count_control
from .exceptions import CompletionNotEstablishedError, LowWeightValidationError
from .finalization import (
    DEFAULT_COMPLETION_COMBINATION_LIMIT,
    DIAGNOSTICS_FULL,
    DIAGNOSTICS_MINIMAL,
    WEIGHT_METRIC_BLOCK_SUPPORT,
    WEIGHT_METRIC_HAMMING,
    _fused_candidates_from_packed,
    _fused_row_views,
    _FusedCandidates,
    _packed_block_support_weights,
    _tb_block_count,
    _tb_weight_counts_dict,
    _weight_classes_list,
    _weight_counts_dict,
    low_weight_objective,
    qpcm_tripled_third_block_matches,
    resolve_diagnostics,
)

if TYPE_CHECKING:
    from ..types import BinaryCodeInput

EXHAUSTIVE_MAX_RANK = 28
"""Largest rank at which a search enumerates the whole rowspace instead of sampling it.

Enumeration answers with complete weight classes, the certified route to the
full automorphism group. It streams `2**rank` words twice and holds only the
retained classes, so its cost is time, not memory: at this rank the native
counting and retention passes, whose histogram proves the retained classes
complete, take a few seconds, below the default low-weight cutoff, while a heuristic search of the
same code certifies nothing. Each further rank doubles the cost.
"""
PYTHON_COMPLETION_MAX_RANK = 20
"""Largest rank at which the Python Hamming-class completion runs.

It materializes every completed row, where the native enumeration under
`EXHAUSTIVE_MAX_RANK` streams them, so its ceiling is eight ranks (a
factor 256 in rows) lower.
"""


DEFAULT_LOW_WEIGHT_STAB_TRIALS = 40
"""Evaluations per stability batch (with a positive `stab_target`)."""
DEFAULT_LOW_WEIGHT_STAB_TARGET = 0
"""Stability stopping is opt-in: zero disables it."""
DEFAULT_SATURATION_TARGET = 0.005
"""Default `saturationTarget` when no trial budget, `fixed_duration` or `boundStop` is set."""
DEFAULT_SATURATION_MIN_HITS = 6
"""Default `saturationMinHits`: for two rows of one orbit, the chance that one reaches M hits while the other is never
produced is at most 2^-M (2^-(M-1) for either of the two), a pairwise bound on orbit-mates.
It guards against orbits produced at different rates; 1 uses only the one-more test and is opt-in."""
DEFAULT_WINDOWED_HITS = True
"""Default `windowedHits`: on a CC walk the saturation stop counts a row at most once per walk window."""


def bound_stop_requested(params: Mapping[str, Any] | None) -> bool:
    """Whether the rigorous sampler stops at its miss-probability bound (`boundStop`).

    That stop is what carries the bound's guarantee, so it turns off the
    default saturation stop, which would otherwise end the search first.
    """
    return params is not None and params.get("rigorousSampler") is not None and params.get("boundStop") is True


def resolve_saturation_target(params: Mapping[str, Any] | None, *, trial_budget: bool, fixed_duration: bool) -> float:
    """The `saturationTarget` a search runs with.

    An explicit value wins (zero disables the stop). Otherwise a search stops
    at saturation by default, with or without a time cutoff (which only caps
    the search); a trial budget, `fixed_duration` or the rigorous sampler's
    `boundStop` keeps its own stop.
    """
    if params is not None and "saturationTarget" in params:
        return float(params["saturationTarget"])
    if trial_budget or fixed_duration or bound_stop_requested(params):
        return 0.0
    return DEFAULT_SATURATION_TARGET


def revoke_truncated_completion_claims(payload: dict[str, Any]) -> None:
    """Withdraw every completeness claim from a truncated low-weight result.

    A search stopped by a bound (time cutoff, capacity, memory) may have
    missed whole classes, so neither the class list nor a completion pass over
    the rows it did reach certifies anything about the code. The rows stay;
    only the claims go.
    """
    payload["low_weight_class_complete"] = False
    if payload.get("completion_exact") is True:
        payload["completion_exact"] = False
        payload.setdefault("completion_exact_downgrade_reason", "low-weight-search-truncated")
    if payload.get("desauto_invariant_rows_complete") is True:
        payload["desauto_invariant_rows_complete"] = False


def effective_low_weight_timeout(
    low_weight_timeout_sec: float | None,
    params: dict[str, Any] | None = None,
) -> float:
    """Resolve the wall-clock low-weight timeout shared by the lw adapters.

    An explicit `low_weight_timeout_sec` overrides `params["lowWeightTimeoutSec"]`
    (including `0.0`, which clears any cutoff in `params`). Only `None` defers
    to `params["lowWeightTimeoutSec"]` (default: half of the call's
    `timeout_sec`, `default_low_weight_timeout`). The result is nonnegative.
    Under a call deadline, `low_weight_share` caps the budget at half of the
    remaining call time (mapping `0.0` to half of the remaining time).
    """
    if low_weight_timeout_sec is not None:
        value: Any = low_weight_timeout_sec
    else:
        value = (params or {}).get("lowWeightTimeoutSec")
    if value is None:
        value = default_low_weight_timeout()
    return low_weight_share(_nonnegative_finite_real(value, name="low_weight_timeout_sec"))


LOW_WEIGHT_TRANSPORT_NOT_EXECUTED = "not-executed"
"""`low_weight_result_transport` value for a payload produced without dispatch.

The degenerate-rowspace return builds its payload from the shared retention
tail and returns before the native kernel is reached, so there is no
transport to name. Naming one would attribute the result to machinery that
never ran.
"""


def resolve_completion_mode(
    completion_mode: object,
    *,
    default: str,
    max_exhaustive_rows: object,
) -> tuple[str, int | None]:
    """Resolve the completion policy and the rank threshold it implies.

    Returns `(policy, threshold_override)`; a `None` override leaves the
    caller's own `max_exhaustive_rows` (or the shared default) in force.

    `max_exhaustive_rows` is the expert-level threshold override: an
    explicit positive value with no stated policy selects `auto-small` and
    an explicit zero selects `off`. A stated policy that contradicts a
    stated threshold raises `ValueError`.
    """
    requested = None if completion_mode is None else str(completion_mode)
    if requested is not None and requested not in LOW_WEIGHT_COMPLETION_MODES:
        choices = ", ".join(LOW_WEIGHT_COMPLETION_MODES)
        raise ValueError(f"unknown completion_mode {completion_mode!r}; choose one of: {choices}")
    threshold = (
        None if max_exhaustive_rows is None else _nonnegative_index(max_exhaustive_rows, name="max_exhaustive_rows")
    )
    if requested is None:
        if threshold is None:
            return str(default), (0 if str(default) == COMPLETION_MODE_OFF else None)
        return (COMPLETION_MODE_OFF if threshold == 0 else COMPLETION_MODE_AUTO_SMALL), None
    if requested == COMPLETION_MODE_OFF:
        if threshold is not None and threshold > 0:
            raise ValueError(
                "completion_mode='off' contradicts max_exhaustive_rows="
                f"{threshold}; drop one of them (a positive threshold means 'auto-small')"
            )
        return COMPLETION_MODE_OFF, 0
    if requested == COMPLETION_MODE_REQUIRED and threshold == 0:
        raise ValueError(
            "completion_mode='required' contradicts max_exhaustive_rows=0; "
            "a zero threshold refuses the completion the policy demands"
        )
    return requested, None


def _completion_evidence_is_exact(payload: Mapping[str, Any]) -> bool:
    """Return whether one payload certifies an exact completion of its classes."""
    return payload.get("completion_attempted") is True and payload.get("completion_exact") is True


def enforce_completion_policy(payload: Mapping[str, Any], *, policy: str) -> None:
    """Fail closed when `completion_mode='required'` did not close the classes.

    The check reads the same certificate fields a caller would have to read
    itself, so `required` is a policy over the published evidence. A bypassed low-weight stage (caller-supplied
    rows) has no completion to demand and is left alone.
    """
    if str(policy) != COMPLETION_MODE_REQUIRED:
        return
    if payload.get("low_weight_used") is False or _completion_evidence_is_exact(payload):
        return
    stop_reason = str(payload.get("low_weight_stop_reason", payload.get("stop_reason", "")) or "")
    completion_mode = str(payload.get("completion_mode", "none") or "none")
    completion_ran = "no completion ran" if completion_mode == "none" else f"completion {completion_mode!r} ran"
    raise CompletionNotEstablishedError(
        "completion_mode='required' did not establish an exact class closure "
        f"({completion_ran}, completion_exact="
        f"{payload.get('completion_exact')!r}, stop_reason={stop_reason!r}); "
        "raise max_exhaustive_rows or the search budget, or request "
        "completion_mode='auto-small'",
        stop_reason=stop_reason,
        completion_mode=completion_mode,
    )


def _payload_seconds(payload: Mapping[str, Any], key: str) -> float:
    value = payload.get(key)
    if type(value) not in {int, float} or value != value:  # NaN is not a measurement
        return 0.0
    return max(0.0, float(value))


def attach_completion_attribution(payload: dict[str, object]) -> None:
    """Attribute the low-weight stage's rows and wall time to search vs completion.

    `completion_seconds` counts exact enumeration only: the native exhaustive
    route, which replaces the selected heuristic at or below the completion
    threshold, plus any Python completion pass that runs after a heuristic
    search. `search_seconds` is the heuristic search time that remains.
    `low_weight_rows_from_completion` is the matching row count (the whole
    returned set on the exhaustive route, or the rows the completion pass added
    beyond the retained set otherwise), because on that route
    `low_weight_kept_rows_before_completion` equals the output and would
    otherwise read as a heuristic that found everything.

    A route that published no timing reports zero, and an already-attributed payload is left untouched so repeated
    normalization cannot double-count the native stage.
    """
    if "search_seconds" in payload:
        return
    completion_seconds = _payload_seconds(payload, "completion_seconds")
    native_seconds = _payload_seconds(payload, "time_heuristic_sec") or _payload_seconds(payload, "native_search_sec")
    exhaustive_route = str(payload.get("heuristic_ge_backend", "") or "").strip().lower() == "exhaustive"
    payload["completion_seconds"] = completion_seconds + (native_seconds if exhaustive_route else 0.0)
    payload["search_seconds"] = 0.0 if exhaustive_route else native_seconds
    payload["low_weight_rows_from_completion"] = (
        _payload_count(payload, "rows_v") if exhaustive_route else _payload_count(payload, "completion_rows_added")
    )


def _payload_count(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    return max(0, int(value)) if type(value) is int else 0


def attach_low_weight_objective(payload: dict[str, object]) -> None:
    """Disclose the objective a low-weight payload's own class count selects.

    Read back from the resolved `low_weight_class_count` the run published,
    so a payload agrees with the retention policy it reports. A payload
    disclosing no class count -- a bypassed low-weight stage, for instance --
    states no objective.
    """
    class_count = payload.get("low_weight_class_count")
    if type(class_count) is not int:
        return
    payload["objective"] = low_weight_objective(class_count)


LOW_WEIGHT_AUXILIARY_VIEW_KEYS: frozenset[str] = frozenset(
    {
        "hamming_min_weight",
        "hamming_max_weight",
        "hamming_weight_counts",
        "tb_weight_counts",
        "tb_weight_count_metric",
        "tb_weight_classes_found",
        "low_weight_output_weight_counts",
        "low_weight_output_weight_classes",
    }
)
"""Views of the returned rows under a metric other than the headline one.

Every key here re-expresses the same final block that `weight_counts` already
summarizes, so each one costs a further reduction or histogram over the whole
retained set while adding no row and no certificate. They are the payload's
auxiliary half, and `minimal` is defined as withholding exactly this set --
closed and level-determined, never data-dependent, so a reader can tell which
keys a level publishes without knowing the code that produced it.
"""


def _fill_auxiliary_view(payload: dict[str, object], key: str, source: str, expected: type) -> None:
    """Publish one absent auxiliary view from an equal view the payload owns."""
    if key in payload:
        return
    value = payload.get(source)
    if type(value) is not expected:
        return
    # Equal values, separate objects: a consumer that mutates one published
    # view must not change the view it was filled from.
    payload[key] = expected(value) if expected in {dict, list} else value


def _fill_extreme_views(payload: dict[str, object], counts_key: str) -> None:
    """Publish the Hamming extremes implied by an already-published histogram."""
    counts = payload.get(counts_key)
    if type(counts) is not dict:
        return
    weights = [weight for weight in (int_or_none(key) for key in counts) if weight is not None]
    payload.setdefault("hamming_min_weight", min(weights) if weights else 0)
    payload.setdefault("hamming_max_weight", max(weights) if weights else 0)


def attach_diagnostics_level(payload: dict[str, object], level: str) -> None:
    """Stamp the resolved level and hold the published views to it.

    Applied once, last, on the finalized payload. The finalizers already skip
    the withheld work at `minimal`, but a native echo or a shared annotator
    can still have deposited an auxiliary key on the way here; enforcing the
    closed set at the boundary makes the published contract depend on the level
    alone, whichever route produced the result.

    `full` completes that set, and only from exact
    identities the layout already guarantees: under a Hamming headline the
    Hamming and block-support views ARE the headline view, and under a
    block-support headline the block-support view is, and the Hamming extremes
    are the min and max of whichever Hamming distribution the payload holds. A
    view no identity can supply -- the Hamming distribution itself under a
    block-support headline -- is left to the finalizer that owns the rows,
    so this completion costs no further pass over the retained set.

    Certificate fields are not views and are never in either set, so the
    certified scope of a result is identical at all three levels.
    """
    resolved = resolve_diagnostics(level)
    payload["diagnostics_level"] = resolved
    if resolved == DIAGNOSTICS_MINIMAL:
        for key in LOW_WEIGHT_AUXILIARY_VIEW_KEYS:
            payload.pop(key, None)
        return
    if resolved != DIAGNOSTICS_FULL:
        return
    headline = str(payload.get("headline_weight_metric", payload.get("weight_count_metric", "")) or "")
    if headline not in {WEIGHT_METRIC_HAMMING, WEIGHT_METRIC_BLOCK_SUPPORT}:
        return
    _fill_auxiliary_view(payload, "tb_weight_counts", "weight_counts", dict)
    _fill_auxiliary_view(payload, "tb_weight_classes_found", "weight_classes_found", list)
    payload.setdefault("tb_weight_count_metric", headline)
    if headline == WEIGHT_METRIC_HAMMING:
        _fill_auxiliary_view(payload, "hamming_weight_counts", "weight_counts", dict)
    # Extremes come from the distribution, since some routes publish no
    # `min_weight`: over the same counts the two are the
    # same number, and this way one rule covers every route -- including a
    # block-support headline, where a finalizer owns the Hamming distribution
    # and the extremes over it are the only thing still absent.
    _fill_extreme_views(payload, "hamming_weight_counts")
    _fill_auxiliary_view(payload, "low_weight_output_weight_counts", "hamming_weight_counts", dict)
    counts = payload.get("low_weight_output_weight_counts")
    if type(counts) is dict:
        payload.setdefault("low_weight_output_weight_classes", _weight_classes_list(counts))


VALIDATION_CERTIFIED = "certified"
VALIDATION_TRUSTED_STORE = "trusted-store"
LOW_WEIGHT_VALIDATION_LEVELS: tuple[str, ...] = (
    VALIDATION_CERTIFIED,
    VALIDATION_TRUSTED_STORE,
)
"""Validation policies for low-weight rows.

`certified` independently checks each candidate that crossed a trust
boundary (a subprocess helper, a store, supplied rows) against the input GF(2)
basis in Python; rows from the in-process kernels are rowspace members by
construction and are not re-checked. `trusted-store` loads a saved store
after checking only its producer stamp, shape and weight distribution; its
rows are then checked for membership once, by the finalizer, before any
certificate is derived from them.
Certificate-producing searches require `certified`; store identity
mismatches are errors.
"""


def resolve_validation(value: object, *, default: str = VALIDATION_CERTIFIED) -> str:
    """Resolve the requested validation level.

    `None` selects `default` -- `certified` at every public entry point,
    which runs the independent rowspace check on rows from a trust boundary.
    """
    requested = str(default) if value is None else str(value)
    if requested not in LOW_WEIGHT_VALIDATION_LEVELS:
        choices = ", ".join(LOW_WEIGHT_VALIDATION_LEVELS)
        raise ValueError(f"unknown validation {value!r}; choose one of: {choices}")
    return requested


def require_certified_validation(value: object, *, context: str) -> str:
    """Refuse anything but `certified` where the rows become evidence.

    An exact-backend invariant feed and an unverified store load both turn the
    returned rows into the basis of a certificate. Those paths do not choose a
    level -- they assert one, so a caller cannot reach a weaker check through
    them even by asking.
    """
    level = resolve_validation(value)
    if level != VALIDATION_CERTIFIED:
        raise LowWeightValidationError(
            f"{context} requires validation={VALIDATION_CERTIFIED!r}, not {level!r}",
            level=level,
            context=str(context),
        )
    return level


def resolve_generation_validation(value: object, *, context: str) -> str:
    """Resolve a validation level for a path that generates rows.

    `trusted-store` describes evidence a store carries about itself, so it
    applies only where a store is read; requesting it here raises
    `ValueError` naming the mismatch.
    """
    level = resolve_validation(value)
    if level == VALIDATION_TRUSTED_STORE:
        raise LowWeightValidationError(
            f"{context} loads no codeword store, so validation={VALIDATION_TRUSTED_STORE!r} has nothing to trust",
            level=level,
            context=str(context),
        )
    return level


def attach_validation_level(payload: dict[str, object], level: str) -> None:
    """Stamp the resolved validation level on a finalized payload."""
    payload["validation_level"] = resolve_validation(level)


def _resolve_completion_memory_budget(
    *,
    memory_budget_mb: int,
) -> tuple[int, str]:
    """Resolve an adapter memory request against the shared completion policy."""
    resolved_bytes = exact_enumeration_memory_budget_bytes(memory_budget_mb)
    if int(memory_budget_mb) > 0:
        return int(resolved_bytes), "memory_budget_mb"
    return int(resolved_bytes), "default-safety-cap"


def validate_tb_layout(
    matrix: object,
    tb: int,
    *,
    enforce_tripled: bool = True,
    _canonical_readonly: bool = False,
) -> np.ndarray:
    """Validate that `matrix` has the requested block-major `tb` layout.

    `tb=2` groups columns as `[X | Z]`. By default, `tb=3` means the
    Pauli-tripled layout `[X | Z | X+Z]`; enforcing that invariant ensures
    Pauli semantics apply only to a matrix in that layout. Internal callers
    that handle generic three-block data may opt out with
    `enforce_tripled=False` and must not then assume tripled-Pauli identities.
    """
    tb_eff = _tb_block_count(tb, name="tb")
    # Configuration preparation has already performed strict 0/1 validation
    # and owns its C-contiguous int8 matrix, so that allocation is reused;
    # otherwise `as_bin_matrix` returns one owned normalized allocation.
    arr = np.asarray(matrix) if _canonical_readonly else as_bin_matrix(matrix, dtype=np.uint8)
    cols = int(arr.shape[1])
    if tb_eff > 1 and (cols % tb_eff) != 0:
        raise ValueError(f"matrix column count must be divisible by tb={tb_eff}; got {cols}")
    if tb_eff == 3 and enforce_tripled and not qpcm_tripled_third_block_matches(arr):
        raise ValueError(
            "tb=3 layout requires the third block equal to X+Z over GF(2); "
            "pass [X | Z | X+Z] rows, or [X | Z] rows with tb=2"
        )
    return arr


def validate_sparse_tb_layout(matrix: object, tb: int, *, enforce_tripled: bool = True) -> Any:
    """Validate a sparse block layout and return a canonical binary CSR copy."""
    tb_eff = _tb_block_count(tb, name="tb")
    arr = _bin_sparse_csr(matrix)
    cols = int(arr.shape[1])
    if tb_eff > 1 and (cols % tb_eff) != 0:
        raise ValueError(f"matrix column count must be divisible by tb={tb_eff}; got {cols}")
    if tb_eff == 3 and enforce_tripled:
        n = cols // 3
        mismatch = arr[:, :n] + arr[:, n : 2 * n] + arr[:, 2 * n : 3 * n]
        mismatch.sum_duplicates()
        mismatch.data = np.asarray(mismatch.data, dtype=np.uint8) & np.uint8(1)
        mismatch.eliminate_zeros()
        if int(mismatch.nnz):
            raise ValueError(
                "tb=3 layout requires the third block equal to X+Z over GF(2); "
                "pass [X | Z | X+Z] rows, or [X | Z] rows with tb=2"
            )
    return arr


def _canonical_param_map(
    params: Mapping[str, Any] | None,
    *,
    method: str,
    allowed_keys: Sequence[str],
) -> dict[str, Any]:
    """Validate advanced parameters: every key must be one of `allowed_keys`, spelled exactly."""
    allowed = tuple(allowed_keys)
    key_label = f"{method} key" if method.endswith("parameter") else f"{method} params key"
    unknown = [key for key in (params or {}) if key not in allowed]
    if unknown:
        raise ValueError(f"unknown {key_label} {unknown[0]!r}; choose one of: {', '.join(allowed)}")
    return dict(params or {})


def normalize_low_weight_mode(mode: object) -> str:
    """Return the low-weight mode label (spellings are exact)."""
    return str(mode)


def _as_bool(value: object, *, default: bool = False) -> bool:
    """A validated boolean parameter, or `default` when it is unset."""
    return bool(default) if value is None else bool(value)


def _param_value(params: dict[str, Any] | None, key: str, default: object) -> object:
    """The value of `key` in `params` (which may be `None`), else `default`."""
    return (params or {}).get(key, default)


def _completion_combination_limit(params: dict[str, Any] | None) -> int:
    """Return the candidate cap for exact pivot-subset completion."""
    raw = _param_value(
        params,
        "autkitCompleteCombinationLimit",
        DEFAULT_COMPLETION_COMBINATION_LIMIT,
    )
    return _nonnegative_index(raw, name="autkitCompleteCombinationLimit")


GE_UPDATE_MODES = ("uniform", "cc1")
"""Accepted `geUpdate` values: `uniform` (default) and the opt-in `cc1`
Canteaut-Chabaud walk, shared by the random-GE and Stern parameter channels."""


def canonical_ge_update(value: object) -> str:
    """Return one validated `geUpdate` method-parameter value."""
    if type(value) is not str or value not in GE_UPDATE_MODES:
        raise ValueError(f"unknown geUpdate {value!r}; choose one of: {', '.join(GE_UPDATE_MODES)}")
    return value


# The public knobs random-GE shares with Stern and that are not already
# `find_automorphisms` keywords. Every name here is the Stern spelling
# verbatim, and the completion knobs drive the same shared completion helper.
RANDOM_GE_PARAM_KEYS = frozenset(
    {
        "autkitCompleteCombinationLimit",
        "geUpdate",
        "autkitCompleteRank",
        "pairScan",
        "rankAwareExit",
        "saturationMinHits",
        "saturationTarget",
        "windowedHits",
        "uniqueTarget",
        "uniqueTargetWeight",
    }
)


def _default_iter_count_for_shape(*, rank: int, cols: int) -> int:
    """Return the default helper budget from rowspace shape."""
    rank_eff = max(1, int(rank))
    cols_eff = max(1, int(cols))
    return int(max(256, 4 * rank_eff * rank_eff, 2 * cols_eff))


def _seed_list(seed: int, seed_count: int) -> list[int]:
    base = int(seed)
    return [base + offset for offset in range(max(1, int(seed_count)))]


def native_seeds_run(payload: Mapping[str, Any] | None, planned: Sequence[int]) -> list[int]:
    """Seeds reported as executed by a native low-weight payload.

    Both kernels emit a `seeds` array, one entry per seed that ran at least
    one evaluation; a time cutoff can stop a run before every requested seed
    has started.

    `planned` is the fallback for a payload that omits the key or reports it
    malformed -- for example, a stub runner or a helper without the echo. Callers
    publish the request separately, so the returned list reflects only what
    the kernel disclosed or the plan.
    """
    raw = (payload or {}).get("seeds")
    if raw is None:
        return [int(x) for x in planned]
    try:
        return [int(x) for x in raw]
    except (TypeError, ValueError):
        return [int(x) for x in planned]


def _retained_low_weight_classes(weights: list[int], class_count: int) -> set[int]:
    """Return retained positive weight classes.

    `class_count=1` keeps only the minimum class. `0` keeps
    every positive class discovered by the helper.
    """
    classes = sorted({int(weight) for weight in weights if int(weight) > 0})
    if int(class_count) <= 0:
        return set(classes)
    return set(classes[: int(class_count)])


def _native_packed_rows(raw: object, *, row_count: int, words: int, cols: int) -> PackedRows:
    """Adopt the native `(rows, words)` uint64 row array without copying it."""
    rows_eff = max(0, int(row_count))
    cols_eff = max(0, int(cols))
    expected = (rows_eff, (cols_eff + 63) // 64)
    words_arr = np.asarray(raw)
    if words_arr.dtype != LITTLE_U64 or words_arr.shape != expected or int(words) != expected[1]:
        raise ValueError(
            f"packed native rows are {words_arr.dtype} {words_arr.shape} ({int(words)} words), "
            f"expected uint64 {expected}"
        )
    return PackedRows(words_arr, cols_eff)


def _packed_prefilter_refusal(*, stage: str, estimate: int, budget: int) -> RuntimeError:
    """Build one controlled post-processing memory-preflight failure."""
    return RuntimeError(
        "packed native post-processing refused by memory preflight: "
        f"stage={stage}, estimated_peak_bytes={int(estimate)}, "
        f"memory_budget_bytes={int(budget)}"
    )


@dataclass(frozen=True, slots=True)
class _PackedPrefilterResult:
    """Named packed-prefilter result including memory-limit telemetry."""

    rows: PackedRows
    rows_dropped: int
    memory_limited: bool


def _prefilter_packed_native_rows(
    rows: PackedRows,
    *,
    max_vectors: int,
    memory_budget_mb: int = 0,
    tb: int = 1,
) -> _PackedPrefilterResult | None:
    """Class-atomic cap on the distinct packed native rows.

    Native searches can return millions of rows, so the class-atomic
    `max_vectors` weight boundary is applied to the packed rows directly.
    The resolved low-weight memory budget (where zero means the finite shared
    RAM-derived default) covers the already-live native packed owner, NumPy
    index/popcount scratch and the retained packed copy. If all discovered
    classes do not fit, whole highest classes are dropped and
    `memory_limited` is returned true; if even the lowest complete class
    cannot fit, the function refuses before the corresponding allocation.
    Returns `None` when every row fits the budget and no cap is requested.
    """
    rows_eff = len(rows)
    cols_eff = rows.cols
    tb_eff = _tb_block_count(tb, name="tb")
    if cols_eff % tb_eff != 0:
        raise ValueError(f"matrix has {cols_eff} columns, not divisible by tb={tb_eff}")
    words_eff = int(rows.words.shape[1])
    if words_eff == 0:
        return None
    packed_row_bytes = words_eff * 8
    input_packed_bytes = rows_eff * packed_row_bytes
    budget_bytes = exact_enumeration_memory_budget_bytes(memory_budget_mb)
    # A native row store hands over distinct rows, so no dedup is needed here.
    unique_rows = rows_eff

    def filter_peak(retained_rows: int) -> int:
        # During the final class mask/copy, the packed rows, int64 weights,
        # boolean mask, and retained packed copy coexist.
        return (
            input_packed_bytes
            + 4 * unique_rows * np.dtype(np.int64).itemsize
            + unique_rows * np.dtype(np.bool_).itemsize
            + retained_rows * packed_row_bytes
        )

    cap_requests_prefilter = int(max_vectors) > 0 and rows_eff > int(max_vectors)
    if filter_peak(rows_eff) <= budget_bytes and not cap_requests_prefilter:
        return None
    # The portable popcount fallback holds an output and one temporary packed
    # slab; summation adds int64 weights.
    metric_cols = cols_eff // tb_eff
    support_words = metric_cols // 64 + (1 if metric_cols % 64 else 0)
    support_row_bytes = support_words * 8
    weight_peak = (
        input_packed_bytes + 3 * unique_rows * support_row_bytes + 2 * unique_rows * np.dtype(np.int64).itemsize
    )
    if weight_peak > budget_bytes:
        raise _packed_prefilter_refusal(
            stage="packed-popcount",
            estimate=weight_peak,
            budget=budget_bytes,
        )
    kept = rows
    weights = _packed_block_support_weights(rows.byte_rows(), cols=cols_eff, tb=tb_eff)
    # np.unique sorts/copies the weight vector and returns class/count arrays;
    # cumsum adds one more int64 class array. In the worst case every row is a
    # distinct class, so admit five row-sized int64 arrays before allocating.
    class_peak = input_packed_bytes + 5 * unique_rows * np.dtype(np.int64).itemsize
    if class_peak > budget_bytes:
        raise _packed_prefilter_refusal(
            stage="weight-class-counts",
            estimate=class_peak,
            budget=budget_bytes,
        )
    classes_all, class_counts = np.unique(weights, return_counts=True)
    cumulative = np.cumsum(class_counts, dtype=np.int64)
    requested_pos = int(classes_all.size) - 1
    if int(max_vectors) > 0 and unique_rows > int(max_vectors):
        requested_pos = int(np.searchsorted(cumulative, int(max_vectors), side="left"))
    retained_pos = requested_pos
    while retained_pos >= 0 and filter_peak(int(cumulative[retained_pos])) > budget_bytes:
        retained_pos -= 1
    if retained_pos < 0:
        raise _packed_prefilter_refusal(
            stage="lowest-complete-weight-class",
            estimate=filter_peak(int(cumulative[0]) if cumulative.size else 0),
            budget=budget_bytes,
        )
    retained = int(cumulative[retained_pos])
    memory_limited = retained_pos < requested_pos
    prefiltered_out = unique_rows - retained
    if prefiltered_out > 0:
        boundary = int(classes_all[retained_pos])
        keep_mask = weights <= boundary
        kept = kept[keep_mask]
    return _PackedPrefilterResult(
        kept,
        prefiltered_out,
        memory_limited,
    )


def _finish_native_low_weight_payload(
    payload_raw: object,
    rows_raw: object,
    *,
    params: dict[str, Any],
    cols: int,
    elapsed_sec: float,
    max_vectors: int = 0,
    memory_budget_mb: int = 0,
    tb: int = 1,
) -> tuple[dict[str, object], PackedRows]:
    """Attach shared nanobind transport metadata to the returned packed rows."""
    payload = dict(payload_raw)  # type: ignore[arg-type]
    row_count = int(payload.get("rows_v", 0) or 0)
    words = int(payload.get("packed_row_words", (int(cols) + 63) // 64) or 0)
    packed_budget_bytes = exact_enumeration_memory_budget_bytes(memory_budget_mb)
    payload["postprocess_memory_budget_bytes"] = int(packed_budget_bytes)
    payload["postprocess_memory_budget_source"] = (
        "memory_budget_mb" if int(memory_budget_mb) > 0 else "default-safety-cap"
    )
    vectors = _native_packed_rows(rows_raw, row_count=row_count, words=words, cols=int(cols))
    del rows_raw
    prefiltered = _prefilter_packed_native_rows(
        vectors,
        max_vectors=int(max_vectors),
        memory_budget_mb=memory_budget_mb,
        tb=tb,
    )
    if prefiltered is not None:
        payload["packed_prefilter_input_rows"] = row_count
        payload["packed_prefilter_rows_dropped"] = int(prefiltered.rows_dropped)
        payload["postprocess_memory_limited"] = bool(payload.get("postprocess_memory_limited", False)) or bool(
            prefiltered.memory_limited
        )
        if prefiltered.rows_dropped > 0:
            payload["result_truncated"] = True
            payload["low_weight_class_complete"] = False
        vectors = prefiltered.rows
        payload["rows_v"] = len(vectors)
        del prefiltered
    payload["cpp_wall_time_sec"] = float(elapsed_sec)
    payload["low_weight_result_transport"] = "autkit-cpp-nanobind-packed"
    payload["params"] = normalize_json_value(params)
    if "effective_threads" in payload and isinstance(payload["params"], dict):
        payload["params"]["effectiveThreads"] = int(payload["effective_threads"])
    return payload, vectors


# About 8 MiB of int8 values per verification chunk: bounded scratch beside
# the result owner, yet few enough chunks that the per-pivot membership
# reduction is amortized over thousands of rows.
_VERIFY_CHUNK_VALUES = 1 << 23


def _verify_rows(
    result_rows: object,
    *,
    basis: np.ndarray,
    rowspace_pivots: object | None,
    cols: int,
    weight_metric: str,
    tb: int,
    chunk: int = 65536,
) -> tuple[_FusedCandidates, int, int]:
    """Verify candidate rows in one streamed pass and return them packed with their weights.

    Each `chunk`-row block is validated, checked for rowspace membership
    against `basis` and reduced to its Hamming and metric weights once, so
    retention, completion and deduplication need no further full-width pass.
    Accepted rows keep their input order. Returns `(accepted, zero_rows,
    invalid_rows)`.

    `result_rows` is either `PackedRows` (native output, binary by
    construction) or a dense matrix. Packed input is adopted: the accepted
    rows are the caller's buffer, masked once at the end only when a row is
    rejected, so verification owns no second row buffer. Dense values are
    checked in their original dtype before any narrowing, so a malformed
    producer cannot map `-1` or `2` into a binary row, and each admitted
    chunk is packed once. `rowspace_pivots=None` skips membership for rows
    that are members by construction (in-process kernel output).
    """
    resolved_metric = str(weight_metric)
    zero_rows = 0
    invalid_rows = 0
    cols_eff = int(cols)
    if cols_eff <= 0:
        # A zero-column block has no packed key to fuse anything onto; the
        # degenerate rowspace is the certified tail's own documented case.
        raise ValueError("fused validation requires a positive column count")
    words = (cols_eff + 63) // 64
    empty = _fused_candidates_from_packed(PackedRows.empty(cols_eff), weight_metric=resolved_metric, tb=int(tb))
    packed_input = isinstance(result_rows, PackedRows)
    candidates: PackedRows | np.ndarray
    if packed_input:
        candidates = cast(PackedRows, result_rows)
        if candidates.cols != cols_eff:
            return empty, zero_rows, len(candidates)
    else:
        candidates = np.asarray(result_rows)
        if candidates.ndim == 1 and candidates.size:
            candidates = candidates.reshape(1, -1)
        if candidates.ndim != 2 or (candidates.size and candidates.shape[1] != cols_eff):
            invalid_rows += int(candidates.shape[0]) if candidates.ndim >= 1 else 0
            return empty, zero_rows, invalid_rows
    source_rows = int(candidates.shape[0])
    packed_basis = pack_rows(np.asarray(basis, dtype=np.uint8)) if rowspace_pivots is not None else None
    pivots = None if rowspace_pivots is None else np.asarray(rowspace_pivots, dtype=np.int64).reshape(-1)
    # One authoritative owner per view, filled in order and shrunk in place.
    # Packed input is adopted and, only when a row is rejected, masked once
    # at the end; dense input is packed chunk by chunk into a new owner.
    adopt = packed_input
    accepted = None if adopt else np.empty((source_rows, words), dtype=LITTLE_U64)
    accepted_hamming = np.empty((source_rows,), dtype=np.int64)
    block_support = resolved_metric == WEIGHT_METRIC_BLOCK_SUPPORT and int(tb) > 1
    accepted_metric = np.empty((source_rows,), dtype=np.int64) if block_support else accepted_hamming
    keep_all = np.ones(source_rows, dtype=bool) if adopt else None
    accepted_count = 0
    rows_per_chunk = max(1, min(int(chunk), _VERIFY_CHUNK_VALUES // max(1, cols_eff)))
    for start in range(0, source_rows, rows_per_chunk):
        if packed_input:
            packed = cast(PackedRows, candidates).words[start : start + rows_per_chunk]
            invalid_block_rows = 0
        else:
            raw_block = cast(np.ndarray, candidates)[start : start + rows_per_chunk]
            binary_rows: np.ndarray | None = None
            if raw_block.dtype == np.dtype(np.int8):
                # Two reductions decide the whole chunk without materializing a
                # per-entry slab; a mixed chunk falls back to the per-row verdict.
                if raw_block.size and (int(raw_block.min()) < 0 or int(raw_block.max()) > 1):
                    binary_rows = np.all(np.bitwise_and(raw_block, np.int8(-2)) == 0, axis=1)
            else:
                try:
                    binary_entries = np.equal(raw_block, 0) | np.equal(raw_block, 1)
                except (TypeError, ValueError):
                    invalid_rows += int(raw_block.shape[0])
                    continue
                if not isinstance(binary_entries, np.ndarray) or binary_entries.shape != raw_block.shape:
                    invalid_rows += int(raw_block.shape[0])
                    continue
                binary_rows = np.all(binary_entries, axis=1)
                del binary_entries
            if binary_rows is None:
                block = raw_block
                invalid_block_rows = 0
            else:
                invalid_block_rows = int(raw_block.shape[0] - int(np.count_nonzero(binary_rows)))
                if not np.any(binary_rows):
                    invalid_rows += invalid_block_rows
                    continue
                block = raw_block[binary_rows] if not np.all(binary_rows) else raw_block
            del binary_rows
            packed = pack_rows(np.asarray(block, dtype=np.uint8))
            del raw_block, block
        hamming, metric = _fused_row_views(
            packed.view(np.uint8), cols=cols_eff, weight_metric=resolved_metric, tb=int(tb)
        )
        nonzero = hamming > 0
        invalid_rows += invalid_block_rows
        zero_rows += int(packed.shape[0] - int(np.count_nonzero(nonzero)))
        keep = nonzero
        if pivots is not None and bool(np.any(nonzero)):
            keep = nonzero & gf2_packed_rowspace_membership_mask(packed_basis, pivots, packed)
        invalid_rows += int(np.count_nonzero(nonzero) - np.count_nonzero(keep))
        kept_count = int(np.count_nonzero(keep))
        stop = accepted_count + kept_count
        if keep_all is not None:
            keep_all[start : start + int(packed.shape[0])] = keep
        elif kept_count:
            accepted[accepted_count:stop] = packed if kept_count == int(packed.shape[0]) else packed[keep]
        if kept_count:
            if kept_count == int(packed.shape[0]):
                accepted_hamming[accepted_count:stop] = hamming
                if block_support:
                    accepted_metric[accepted_count:stop] = metric
            else:
                accepted_hamming[accepted_count:stop] = hamming[keep]
                if block_support:
                    accepted_metric[accepted_count:stop] = metric[keep]
        accepted_count = stop
        del packed, hamming, metric, nonzero, keep
    if keep_all is not None:
        rows_out = cast(PackedRows, candidates)
        if accepted_count != source_rows:
            rows_out = rows_out[keep_all]
    else:
        assert accepted is not None
        accepted.resize((accepted_count, words), refcheck=False)
        rows_out = PackedRows(accepted, cols_eff)
    hamming_out = accepted_hamming[:accepted_count]
    metric_out = accepted_metric[:accepted_count] if block_support else hamming_out
    del candidates
    return (
        _FusedCandidates(rows_out, hamming_out, metric_out, resolved_metric, int(tb)),
        zero_rows,
        invalid_rows,
    )


def _enumerator_polynomial(counts: dict[str, int], n: int, *, exact: bool) -> str:
    """Render `{w: A_w}` as a printable `W(x, y)` expansion."""
    terms = []
    for key in sorted(counts, key=int):
        w = int(key)
        a = int(counts[key])
        xs = f"x^{n - w}" if n - w > 1 else ("x" if n - w == 1 else "")
        ys = f"y^{w}" if w > 1 else ("y" if w == 1 else "")
        coeff = "" if a == 1 and (xs or ys) else str(a)
        terms.append("".join(part for part in (coeff, xs, ys) if part) or str(a))
    text = " + ".join(terms)
    return text if exact else (text + " + ..." if text else "...")


def compute_weight_enumerator(
    matrix: BinaryCodeInput,
    *,
    method: Literal["exact", "random-ge", "stern"] = "exact",
    max_rank: int = DEFAULT_EXACT_ENUMERATION_MAX_STATES.bit_length() - 1,
    tb: int = 1,
    low_weight_class_count: int = 0,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    threads: int = 0,
    seed: int = DEFAULT_SEED,
    low_weight_timeout_sec: float | None = None,
    max_vectors: int = 0,
    memory_budget_mb: int = 0,
    exact_max_states: int = DEFAULT_EXACT_ENUMERATION_MAX_STATES,
    progress: bool | None = None,
    params: dict[str, object] | None = None,
    supplement: bool = True,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Count codewords by Hamming weight (exact enumeration or sampled lower bounds).

    Args:
        matrix: Binary matrix or single-matrix corpus input.
        method: `"exact"` (full rowspace walk), `"random-ge"` or `"stern"`.
        max_rank: Maximum rank allowed in `"exact"` mode.
        tb: Column block count (`tb > 1` adds `block_weight_counts`).
        low_weight_class_count: Lightest classes retained in search modes (`0` keeps the rank frontier).
        trials: Search evaluation budget (`None` stops at saturation or cutoff).
        stab_trials: Evaluations per stability batch (`None` uses the method default).
        stab_target: Consecutive stable batches to stop (`None` or `0` disables stability stopping).
        threads: Worker thread limit (`0` uses available CPUs, `-1` all hardware threads).
        seed: Random seed for search modes.
        low_weight_timeout_sec: Search cutoff in seconds (`None` uses half of `timeout_sec`).
        max_vectors: Search retained-row cap (`0` is unbounded).
        memory_budget_mb: Memory budget in MiB (`0` derives from available memory).
        exact_max_states: Maximum states visited in `"exact"` mode.
        progress: When `True`, display search progress on stderr.
        params: Method tuning dictionary (`None` uses defaults).
        supplement: When `True` (default), supplement multi-class Stern searches with `"random-ge"` if needed.
        timeout_sec: Whole-call deadline in seconds (`None` or `0` is unbounded).

    Returns:
        Dictionary with `status` (`"ok"` or `"timeout"`), `rank`, `n`, `method`,
        `exact`, `codewords`, `weight_counts` (string Hamming weights to counts)
        and `polynomial` (plus `block_weight_counts` when `tb > 1`).

    Raises:
        ValueError: An input, method or enumeration budget is invalid.

    Example:
        >>> from autkit.advanced import compute_weight_enumerator
        >>> compute_weight_enumerator([[1, 1]])["weight_counts"]
        {'0': 1, '2': 1}
    """

    matrix = _resolve_code_matrix(matrix)

    def run() -> dict[str, object]:
        return {
            "status": "ok",
            **_compute_weight_enumerator(
                matrix,
                method=method,
                max_rank=max_rank,
                tb=tb,
                low_weight_class_count=low_weight_class_count,
                trials=trials,
                stab_trials=stab_trials,
                stab_target=stab_target,
                threads=threads,
                seed=seed,
                low_weight_timeout_sec=low_weight_timeout_sec,
                max_vectors=max_vectors,
                memory_budget_mb=memory_budget_mb,
                exact_max_states=exact_max_states,
                progress=progress,
                params=params,
                supplement=supplement,
            ),
        }

    def expired(message: str) -> dict[str, object]:
        empty = dict.fromkeys(("rank", "method", "exact", "codewords", "weight_counts", "polynomial"))
        # The input may be a list, an array, sparse rows or a path: its width when it has one.
        n = int(np.shape(matrix)[1]) if np.ndim(matrix) == 2 else None
        return {"status": "timeout", "message": message, "n": n, **empty}

    return run_bounded(timeout_sec, run, expired)


def _compute_weight_enumerator(
    matrix: object,
    *,
    method: str = "exact",
    max_rank: int = DEFAULT_EXACT_ENUMERATION_MAX_STATES.bit_length() - 1,
    tb: int = 1,
    low_weight_class_count: int = 0,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    threads: int = 0,
    seed: int = DEFAULT_SEED,
    low_weight_timeout_sec: float | None = None,
    max_vectors: int = 0,
    memory_budget_mb: int = 0,
    exact_max_states: int = DEFAULT_EXACT_ENUMERATION_MAX_STATES,
    progress: bool | None = None,
    params: dict[str, object] | None = None,
    supplement: bool = True,
) -> dict[str, object]:
    method_norm = normalize_low_weight_mode(method)
    enumerator_methods = ("exact", "random-ge", "stern")
    if method_norm not in enumerator_methods:
        raise ValueError(f"unknown method {method!r}; choose one of: {', '.join(enumerator_methods)}")
    tb_eff = _tb_block_count(tb, name="tb")
    max_rank_eff = _nonnegative_index(max_rank, name="max_rank")
    timeout_eff = (
        None
        if low_weight_timeout_sec is None
        else _nonnegative_finite_real(low_weight_timeout_sec, name="low_weight_timeout_sec")
    )
    enumeration_budget_bytes = exact_enumeration_memory_budget_bytes(memory_budget_mb)
    exact_state_limit = _positive_index(exact_max_states, name="exact_max_states")
    class_count_eff = _nonnegative_index(low_weight_class_count, name="low_weight_class_count")
    max_vectors_eff = _nonnegative_index(max_vectors, name="max_vectors")
    threads_eff = _thread_count_control(threads)
    seed_eff = _nonnegative_index(seed, name="seed")
    if seed_eff > (1 << 64) - 1:
        raise ValueError("seed must fit in an unsigned 64-bit integer")
    trials_eff = None if trials is None else _positive_index(trials, name="trials")
    stab_trials_eff = None if stab_trials is None else _nonnegative_index(stab_trials, name="stab_trials")
    stab_target_eff = None if stab_target is None else _nonnegative_index(stab_target, name="stab_target")
    progress_eff = None if progress is None else _strict_bool(progress, name="progress")
    supplement_eff = _strict_bool(supplement, name="supplement")
    canonical_params: dict[str, Any] = {}
    if method_norm != "exact":
        # Local import avoids a module-initialization cycle: method_params owns
        # the closed family schemas and imports this module's shared keysets.
        from .method_params import canonicalize_method_params

        canonical_params = canonicalize_method_params(method_norm, params)
        effective_stab_trials = DEFAULT_LOW_WEIGHT_STAB_TRIALS if stab_trials_eff is None else stab_trials_eff
        effective_stab_target = DEFAULT_LOW_WEIGHT_STAB_TARGET if stab_target_eff is None else stab_target_eff
        if effective_stab_target > 0 and effective_stab_trials == 0:
            raise ValueError("stab_trials must be positive when stab_target > 0")
    elif params is not None:
        if not isinstance(params, Mapping):
            raise ValueError(f"method parameters must be a mapping, got {type(params).__name__}")
        if params:
            raise ValueError("params are supported only for approximate weight-enumerator methods")
    arr = validate_tb_layout(coerce_binary_matrix(matrix), tb_eff)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("matrix must be a nonempty 2-D binary matrix")
    basis = gf2_rref_rows(arr)
    rank = int(basis.shape[0])
    n = int(arr.shape[1])

    if method_norm == "exact":
        if rank > max_rank_eff:
            raise ValueError(
                f"rank {rank} exceeds max_rank={max_rank_eff} (2^{rank} codewords); "
                "raise max_rank explicitly or pass an approximate method such as "
                'method="random-ge"'
            )
        histogram = stream_binary_codeword_weight_histograms(
            basis,
            tb=tb_eff,
            max_bytes=int(enumeration_budget_bytes),
            max_states=exact_state_limit,
            timeout_sec=0.0,  # the call deadline bounds the exact walk
        )
        counts = cast(dict[str, int], histogram["weight_counts"])
        out: dict[str, object] = {
            "n": n,
            "rank": rank,
            "method": "exact",
            "exact": True,
            "codewords": int(histogram["codewords"]),
            "weight_counts": counts,
            "polynomial": _enumerator_polynomial(counts, n, exact=True),
            "enumeration_mode": str(histogram["enumeration_mode"]),
            "enumeration_working_bytes": int(histogram["enumeration_working_bytes"]),
            "enumeration_block_rows": int(histogram["enumeration_block_rows"]),
            "enumeration_memory_budget_bytes": int(enumeration_budget_bytes),
            "enumeration_max_states": exact_state_limit,
        }
        if tb_eff > 1:
            out["block_weight_counts"] = cast(dict[str, int], histogram["block_weight_counts"])
        return out

    # Approximate enumerator through the shared low-weight machinery. Route
    # the free-form `params` dict to the matching method family so callers
    # can reuse the exact knobs they tune for automorphism searches.
    from ..automorphism.generation_pipeline import _generate_low_weight_codewords_impl

    kwargs: dict[str, object] = {
        "low_weight_method": method_norm,
        # An approximate enumerator publishes per-class lower bounds on A_w, so
        # include any rows supplied by exact small-rank completion.
        "completion_mode": COMPLETION_MODE_AUTO_SMALL,
        "tb": tb_eff,
        "threads": threads_eff,
        "seed": seed_eff,
        "low_weight_class_count": class_count_eff,
        "max_vectors": max_vectors_eff,
        "memory_budget_mb": _nonnegative_index(memory_budget_mb, name="memory_budget_mb"),
    }
    if trials_eff is not None:
        kwargs["trials"] = trials_eff
    if stab_trials_eff is not None:
        kwargs["stab_trials"] = stab_trials_eff
    if stab_target_eff is not None:
        kwargs["stab_target"] = stab_target_eff
    kwargs["low_weight_timeout_sec"] = timeout_eff
    if progress_eff is not None:
        kwargs["progress"] = progress_eff
    if canonical_params:
        if method_norm == "stern":
            kwargs["stern_params"] = canonical_params
        else:
            kwargs["random_ge_params"] = canonical_params
    payload, rows = _generate_low_weight_codewords_impl(arr, **kwargs)
    supplement_used = False
    requested_classes = class_count_eff
    if supplement_eff and requested_classes > 1 and method_norm != "random-ge":
        found = set(np.unique(np.sum(rows, axis=1, dtype=np.int64)).tolist()) - {0} if rows.size else set()
        if len(found) < requested_classes:
            sup_kwargs = dict(kwargs)
            sup_kwargs["low_weight_method"] = "random-ge"
            sup_kwargs.pop("stern_params", None)
            _, sup_rows = _generate_low_weight_codewords_impl(arr, **sup_kwargs)
            if sup_rows.size:
                merged = np.vstack([rows, sup_rows]) if rows.size else sup_rows
                rows = sorted_unique_binary_rows((merged & 1).astype(np.int8, copy=False))
                weights = np.sum(rows, axis=1, dtype=np.int64)
                classes = sorted({int(w) for w in weights.tolist() if w > 0})
                keep = set(classes[:requested_classes])
                rows = rows[np.isin(weights, sorted(keep))]
                supplement_used = True
    # The low-weight payload headline follows the search metric (block support
    # for tb > 1), while an enumerator's A_w is Hamming-weight by definition.
    # Derive it from the verified rows just as the exact and supplement paths
    # do.
    row_counts = _weight_counts_dict(np.sum(rows, axis=1, dtype=np.int64)) if rows.size else {}
    counts = {weight: count for weight, count in row_counts.items() if int(weight) > 0}
    out = {
        "n": n,
        "rank": rank,
        "method": method_norm,
        "exact": False,
        "codewords": int(rows.shape[0]),
        "weight_counts": counts,
        "polynomial": _enumerator_polynomial(counts, n, exact=False),
        "stop_reason": payload.get("low_weight_stop_reason", payload.get("stop_reason")),
        "retained_weight_classes": sorted(int(w) for w in counts),
        "low_weight_class_count": class_count_eff,
        "supplemented_by_random_ge": supplement_used,
    }
    if tb_eff > 1 and rows.size:
        out["block_weight_counts"] = _tb_weight_counts_dict(rows, tb_eff)
    return out
