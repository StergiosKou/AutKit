"""Option validation and search-plan construction for the automorphism engines.

Normalises the low-weight method and its budgets, validates option
combinations per method, builds the search plan, and maps the
public engine options onto the internal keyword arguments.
"""

from __future__ import annotations

import inspect
import operator
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from ..runtime.deadline import default_low_weight_timeout, low_weight_share
from .._linalg.gf2_rref import (
    gf2_rank,
    gf2_packed_rowspace_membership_mask,
    packed_rank_scan,
    gf2_rref_pivots,
    gf2_rref_rows,
)
from .._linalg.packing import PackedRows, pack_rows
from ..low_weight import stern_ge_low_weight as _stern_ge
from ..low_weight._low_weight_common import (
    EXHAUSTIVE_MAX_RANK,
    DEFAULT_LOW_WEIGHT_STAB_TARGET,
    DEFAULT_LOW_WEIGHT_STAB_TRIALS,
    LOW_WEIGHT_COMPLETION_MODES,
    LOW_WEIGHT_METHOD_CHOICES,
    VALIDATION_CERTIFIED,
    VALIDATION_TRUSTED_STORE,
    _param_value,
    attach_completion_attribution,
    attach_low_weight_objective,
    effective_low_weight_timeout,
    normalize_low_weight_mode,
    require_certified_validation,
    resolve_validation,
)
from ..low_weight.exceptions import LowWeightValidationError, RepresentationNotApplicableError
from ..low_weight.finalization import (
    DIAGNOSTICS_SUMMARY,
    _weight_classes_list,
    resolve_diagnostics,
)
from ..low_weight.method_params import _RANDOM_GE_LW_MODES, canonicalize_method_params
from ..low_weight.symplectic_representation import LW_SEARCH_REPRESENTATION_TRIPLED, resolve_lw_search_representation
from ..low_weight.bz_low_weight import BZ_LW_MODE
from ..low_weight.weight_count import COUNT_LW_MODE

from ..low_weight.stern_ge_low_weight import is_stern_ge_mode
from ..matrix_io import _is_scipy_sparse, _packable_binary_rows, as_bin_matrix
from .binary_code_helpers import (
    _nonnegative_finite_real,
    _nonnegative_index,
    _optional_nonnegative_index,
    _positive_index,
    _strict_bool,
    dedup_binary_rows,
    exact_enumeration_memory_budget_bytes,
)
from .plan import (
    NO_SEARCH_REJECTED_OPTIONS,
    ExactBackendConfig,
    FindAutomorphismsConfig,
    GenerateLowWeightCodewordsConfig,
    LowWeightConfig,
    OutputStoragePolicy,
    PreparedCode,
    ResourceBudget,
    SearchPlan,
    TransportPolicy,
    reject_no_search_options,
)
from .preparation import prepare_code

EXHAUSTIVE_LW_MODE = "exhaustive"
"""The `low_weight_method` a payload reports when the rowspace enumeration produced its rows."""


# The samplers search [X|Z] rows (tb=2) on their tripled lift, whose classes are Pauli-weight classes.
HAMMING_ON_LIFT_REFUSAL = (
    "[X|Z] searches run on the tripled lift in block-support (Pauli) weight; "
    "weightMetric='hamming' isn't supported at tb=2"
)


def reject_hamming_on_lift(stern_params: Mapping[str, Any] | None, *, tb: object) -> None:
    """Refuse `weightMetric="hamming"` on `[X|Z]` rows (`tb=2`), which are searched on their tripled lift."""
    if tb is not None and int(str(tb)) == 2 and (stern_params or {}).get("weightMetric") == "hamming":
        raise ValueError(HAMMING_ON_LIFT_REFUSAL)


def _validate_method_param_channels(
    method: object,
    *,
    stern_params: dict[str, Any] | None,
    random_ge_params: dict[str, Any] | None = None,
    external_vectors_supplied: bool = False,
    tb: object = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and canonicalize every typed channel before configuration work.

    At `tb=2` a `weightMetric="hamming"` request raises `ValueError`
    (`HAMMING_ON_LIFT_REFUSAL`) instead of being converted to block support.
    """
    normalized_method = normalize_low_weight_mode(method)
    if normalized_method == "external" and not external_vectors_supplied:
        raise ValueError("low-weight method 'external' requires precomputed vectors")
    # Callers may preconfigure both typed channels while selecting one
    # method. Validate each against its own schema; the transport consumes only
    # the selected channel. Recursive `external + vectors` calls
    # preserve those original dictionaries for provenance.
    canonical_stern = None if stern_params is None else canonicalize_method_params("stern", stern_params)
    canonical_random_ge = (
        None if random_ge_params is None else canonicalize_method_params("random-ge", random_ge_params)
    )
    reject_hamming_on_lift(canonical_stern, tb=tb)
    return canonical_stern, canonical_random_ge


def _resolve_native_search_memory_budget(memory_budget_mb: object) -> tuple[int, int, str, bool]:
    """Return one finite native budget and the provenance of the request.

    Public `0` requests the shared, finite safety default.  Validation
    delegates to the same strict resolver used by exact Python enumeration, so
    bools, fractional values, and negative integers fail before native
    dispatch.
    """

    budget_bytes = exact_enumeration_memory_budget_bytes(memory_budget_mb)
    budget_mb = int(budget_bytes) // (1 << 20)
    if budget_mb <= 0 or budget_mb * (1 << 20) != int(budget_bytes):
        raise RuntimeError("native memory budget must be a positive whole number of MiB")
    defaulted = int(memory_budget_mb) == 0
    return (
        budget_mb,
        int(budget_bytes),
        "default-safety-cap" if defaulted else "memory_budget_mb",
        defaulted,
    )


def _validated_tb(value: object) -> int:
    """Return `tb` as an int in {1, 2, 3}; booleans and other values raise `ValueError`."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("tb must be one of 1, 2, or 3")
    try:
        tb = operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("tb must be one of 1, 2, or 3") from exc
    if tb not in {1, 2, 3}:
        raise ValueError("tb must be one of 1, 2, or 3")
    return int(tb)


def _configuration_matrix_shape_metadata(
    value: object,
    *,
    label: str,
) -> tuple[int, int] | None:
    """Read strict two-dimensional shape metadata without materialization."""
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    try:
        dimensions = tuple(operator.index(part) for part in shape)
    except (TypeError, ValueError):
        return None
    if len(dimensions) != 2:
        raise ValueError(f"{label} must be 2D; got shape {dimensions}")
    if any(part < 0 for part in dimensions):
        raise ValueError(f"{label} dimensions must be nonnegative; got shape {dimensions}")
    rows, cols = (int(part) for part in dimensions)
    signed_index_max = (1 << 31) - 1
    if rows > signed_index_max or cols > signed_index_max:
        raise ValueError(f"{label} dimensions exceed the native signed-index limit")
    return rows, cols


def _admit_dense_configuration_matrix_before_copy(
    matrix: object,
    *,
    memory_budget_mb: object,
    tb: object,
    vectors: object | None = None,
    materialize_dense: bool = True,
) -> None:
    """Validate shape and refuse impossible preparation before materialization.

    The plan owns one byte matrix and its canonical basis.
    Dense RREF also owns packed work storage and bounded pivot-index scratch.
    Use a full-rank upper bound before strict validation constructs the first
    owned byte matrix; the caller's already-live source buffer is outside this
    function-owned budget.

    Sparse random-GE and Stern inputs are admitted by their sparse route and, where
    necessary, checked before the deliberate dense conversion later in
    configuration. Dense external vectors are included in the find-plan live
    floor so they cannot be copied before an already-impossible admission.
    Inputs without reliable two-dimensional shape metadata fall through to the
    strict matrix validator, which owns their materialization diagnostics.
    """

    matrix_shape = _configuration_matrix_shape_metadata(matrix, label="binary matrix")
    vector_shape = None if vectors is None else _configuration_matrix_shape_metadata(vectors, label="vectors matrix")
    tb_eff = _validated_tb(tb)
    if matrix_shape is not None:
        rows, cols = matrix_shape
        if tb_eff > 1 and cols % tb_eff != 0:
            raise ValueError(f"matrix column count must be divisible by tb={tb_eff}; got {cols}")
        if vector_shape is not None and vector_shape[1] != cols:
            raise ValueError("vectors matrix column count does not match matrix")
    if matrix_shape is None and vector_shape is None:
        return

    estimated_bytes = 0
    if materialize_dense and matrix_shape is not None:
        rows, cols = matrix_shape
        rank_upper = min(rows, cols)
        dense_bytes = rows * cols
        packed_stride_bytes = ((cols + 63) // 64) * 8
        packed_work_bytes = rows * packed_stride_bytes
        pivot_index_bytes = rows * 2 * np.dtype(np.intp).itemsize
        estimated_bytes += dense_bytes + rank_upper * cols + 2 * packed_work_bytes + pivot_index_bytes
    if vector_shape is not None:
        estimated_bytes += vector_shape[0] * vector_shape[1]
    _budget_mb, budget_bytes, _source, _defaulted = _resolve_native_search_memory_budget(memory_budget_mb)
    if estimated_bytes > budget_bytes:
        raise MemoryError(
            "dense matrix preparation refused by memory preflight before materialization "
            f"(shape={matrix_shape}, estimated_peak_bytes={estimated_bytes}, "
            f"memory_budget_bytes={budget_bytes})"
        )


# Automatic Desauto feed completion is additionally bounded by an estimated
# Python materialization budget.  Completion helpers return one ndarray object
# per row before the final dense merge, so count both row bytes and a
# conservative per-object/list allowance.  An explicit process memory budget
# can only lower this cap.
_DESAUTO_COMPLETION_ROW_OVERHEAD_BYTES = 96

# Random-GE merge lanes: `batch` replays trials in order and merges into one
# shared store after every batch; `end` (fixed-duration only) keeps each
# worker's lightest classes locally and merges them once when the search stops.
# Unset (`None`) selects `end` exactly under `fixed_duration`.
GE_MERGE_MODES = ("batch", "end")
DESAUTO_MODES = ("code", "matrix")


# The saturation stop is the default stopping criterion, capped by the time cutoff (half of the call's
# timeout_sec) when the call has one; `trials=0` and `stab_target=0` leave the trial cap and the stability exit off.
_LOW_WEIGHT_SEARCH_DEFAULTS: dict[str, Any] = {
    "max_exhaustive_rows": EXHAUSTIVE_MAX_RANK,
    "max_vectors": 0,
    "trials": 0,
    "stab_trials": DEFAULT_LOW_WEIGHT_STAB_TRIALS,
    "stab_target": DEFAULT_LOW_WEIGHT_STAB_TARGET,
    "low_weight_timeout_sec": None,  # resolved per call: deadline.default_low_weight_timeout()
    "adaptive_weight_trials": True,
}


_LOW_WEIGHT_OPTION_KEYS = tuple(_LOW_WEIGHT_SEARCH_DEFAULTS)


def _index_at_least(value: object, *, name: str, minimum: int) -> int:
    """Resolve an exact integer whose public domain starts below zero."""

    if minimum == 0:
        return _nonnegative_index(value, name=name)
    if minimum == 1:
        return _positive_index(value, name=name)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an exact integer >= {minimum}")
    try:
        resolved = operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be an exact integer >= {minimum}") from exc
    if resolved < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(resolved)


def _optional_strict_bool(value: object, *, name: str) -> bool | None:
    return None if value is None else _strict_bool(value, name=name)


def _validate_low_weight_public_scalars(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate low-weight controls before matrix normalization or filesystem IO."""

    out = dict(values)
    optional_nonnegative = (
        "max_exhaustive_rows",
        "max_vectors",
        "trials",
        "stab_trials",
        "stab_target",
        "memory_guard_rows",
    )
    optional_positive = ("worker_thread_budget",)
    for name in optional_nonnegative:
        if name in out:
            out[name] = _optional_nonnegative_index(out[name], name=name)
    if out.get("stern_seed_count") is not None:
        # Zero, like an omitted count, selects the one shared counter-seeded stream.
        out["stern_seed_count"] = _nonnegative_index(out["stern_seed_count"], name="stern_seed_count") or None
    for name in optional_positive:
        if name in out and out[name] is not None:
            out[name] = _positive_index(out[name], name=name)
    if "low_weight_timeout_sec" in out and out["low_weight_timeout_sec"] is not None:
        out["low_weight_timeout_sec"] = _nonnegative_finite_real(
            out["low_weight_timeout_sec"], name="low_weight_timeout_sec"
        )
    integer_controls = {
        "seed": 0,
        "low_weight_class_count": 0,
        "store_class_count": 0,
        "bitslice_min_cols": 0,
    }
    for name, minimum in integer_controls.items():
        if name in out:
            out[name] = _index_at_least(out[name], name=name, minimum=minimum)
    if "tb" in out:
        out["tb"] = _validated_tb(out["tb"])
    if "seed" in out and int(out["seed"]) > (1 << 64) - 1:
        raise ValueError("seed must fit in an unsigned 64-bit integer")
    if "threads" in out:
        out["threads"] = _index_at_least(out["threads"], name="threads", minimum=-1)
    if "max_generators" in out:
        out["max_generators"] = _index_at_least(out["max_generators"], name="max_generators", minimum=-1)
    required_bools = (
        "adaptive",
        "profile",
        "store_validate",
        "store_append",
        "add_b_to_checks",
        "decompose",
        "fixed_duration",
        "supplied_rows_stabilizer",
    )
    optional_bools = (
        "adaptive_weight_trials",
        "desauto_vector_retry",
        "bitslice64",
        "exhaustive_lazy_unpack",
        "heuristic_merge_reserve",
        "progress",
        "add_b",
    )
    for name in required_bools:
        if name in out:
            out[name] = _strict_bool(out[name], name=name)
    for name in optional_bools:
        if name in out:
            out[name] = _optional_strict_bool(out[name], name=name)
    if out.get("ge_merge") is not None and out["ge_merge"] not in GE_MERGE_MODES:
        raise ValueError(f"unknown ge_merge {out['ge_merge']!r}; choose one of: {', '.join(GE_MERGE_MODES)}")
    if out.get("ge_merge") == "end" and "fixed_duration" in out and not out["fixed_duration"]:
        raise ValueError("ge_merge='end' requires fixed_duration=True")
    if out.get("desauto_mode") is not None and (
        not isinstance(out["desauto_mode"], str) or out["desauto_mode"] not in DESAUTO_MODES
    ):
        raise ValueError(f"unknown desauto_mode {out['desauto_mode']!r}; choose one of: {', '.join(DESAUTO_MODES)}")
    if out.get("desauto_mode") == "matrix" and out.get("desauto_known_subgroup_cols") is not None:
        raise ValueError("desauto_known_subgroup_cols is only supported with desauto_mode='code'")
    if out.get("desauto_mode") == "matrix" and out.get("add_b_to_checks"):
        raise ValueError("add_b_to_checks is only supported with desauto_mode='code'")
    if (
        out.get("backend", "desauto") != "none"
        and out.get("supplied_rows_stabilizer")
        and out.get("desauto_mode", "code") != "matrix"
    ):
        raise ValueError("supplied_rows_stabilizer=True on backend='desauto' requires desauto_mode='matrix'")
    if "memory_budget_mb" in out:
        # Validate requested provenance here; zero remains the public spelling
        # for the RAM-derived default and is resolved in the plan.
        _resolve_native_search_memory_budget(out["memory_budget_mb"])
        out["memory_budget_mb"] = _nonnegative_index(out["memory_budget_mb"], name="memory_budget_mb")
    return out


def _resolve_low_weight_budget(
    *,
    max_exhaustive_rows: int | None,
    max_vectors: int | None,
    trials: int | None,
    stab_trials: int | None,
    stab_target: int | None,
    low_weight_timeout_sec: float | None,
    adaptive_weight_trials: bool | None,
    completion_threshold_override: int | None = None,
) -> tuple[dict[str, Any], frozenset[str]]:
    """Resolve the low-weight budget and the set of caller-explicit keys.

    Returns `(budget, explicit_keys)`. `explicit_keys` lists which budget
    options the caller passed (i.e. not `None`) so the report layer can
    distinguish "user asked for this" from "default got substituted". This is
    used by `_attach_low_weight_budget` to suppress misleading default values
    on bypass paths (e.g. when the caller supplied precomputed vectors and
    the low-weight stage was skipped).

    `completion_threshold_override` is the threshold the resolved
    `completion_mode` policy dictates. It is applied AFTER `explicit_keys` is
    taken so only a caller-supplied `max_exhaustive_rows` is reported as
    explicit.
    """
    budget = {**_LOW_WEIGHT_SEARCH_DEFAULTS, "low_weight_timeout_sec": default_low_weight_timeout()}
    explicit = {
        "max_exhaustive_rows": max_exhaustive_rows,
        "max_vectors": max_vectors,
        "trials": trials,
        "stab_trials": stab_trials,
        "stab_target": stab_target,
        "low_weight_timeout_sec": low_weight_timeout_sec,
        "adaptive_weight_trials": adaptive_weight_trials,
    }
    explicit_keys = frozenset(key for key, value in explicit.items() if value is not None)
    budget.update({key: value for key, value in explicit.items() if value is not None})
    if completion_threshold_override is not None:
        budget["max_exhaustive_rows"] = int(completion_threshold_override)
    budget["max_exhaustive_rows"] = _nonnegative_index(budget["max_exhaustive_rows"], name="max_exhaustive_rows")
    budget["max_vectors"] = _nonnegative_index(budget["max_vectors"], name="max_vectors")
    budget["trials"] = _nonnegative_index(budget["trials"], name="trials")
    budget["stab_trials"] = _nonnegative_index(budget["stab_trials"], name="stab_trials")
    budget["stab_target"] = _nonnegative_index(budget["stab_target"], name="stab_target")
    if budget["stab_target"] > 0 and budget["stab_trials"] == 0:
        raise ValueError("stab_trials must be positive when stab_target > 0")
    # The cutoff the search applies: under a call deadline at most half of the time left (also for 0,
    # which only removes the search's own cutoff), so the payload reports the budget used.
    budget["low_weight_timeout_sec"] = low_weight_share(
        _nonnegative_finite_real(budget["low_weight_timeout_sec"], name="low_weight_timeout_sec")
    )
    budget["adaptive_weight_trials"] = _strict_bool(budget["adaptive_weight_trials"], name="adaptive_weight_trials")
    return budget, explicit_keys


def _attach_low_weight_budget(
    payload: dict[str, object],
    *,
    budget: dict[str, object],
    low_weight_used: bool = True,
    explicit_keys: frozenset[str] = frozenset(),
    replace_reported: bool = False,
) -> dict[str, object]:
    """Stamp the low-weight budget onto a payload.

    `replace_reported` overwrites budget values a stage already wrote (the
    exact stage's own `max_vectors=0`, say) with the request's.

    When `low_weight_used` is True (the low-weight stage ran), the
    full budget is attached. When False (the caller supplied
    `vectors=...` and the low-weight stage was skipped), only the budget keys
    the caller explicitly set are reported; defaulted values are stripped
    even when the native kernel echoed them back through argv, so log
    readers do not mistake them for the search budget that was
    consumed. A `low_weight_used` boolean is always written so callers can
    interpret the budget fields without guessing from their shape.
    """
    payload["low_weight_used"] = bool(low_weight_used)
    if low_weight_used:
        # Public budget provenance follows find_low_weight_codewords' return schema.
        payload["low_weight_budget"] = {key: budget[key] for key in _LOW_WEIGHT_OPTION_KEYS}
        filled_from_request = [key for key in _LOW_WEIGHT_OPTION_KEYS if replace_reported or key not in payload]
        for key in _LOW_WEIGHT_OPTION_KEYS:
            if replace_reported:
                payload[key] = budget[key]
            else:
                payload.setdefault(key, budget[key])
        payload["low_weight_budget_keys_filled_from_request"] = sorted(filled_from_request)
        payload["low_weight_timeout_sec"] = float(budget["low_weight_timeout_sec"])
        return payload
    explicit_budget = {key: budget[key] for key in _LOW_WEIGHT_OPTION_KEYS if key in explicit_keys}
    # Strip top-level scalars the native kernel echoed from argv for keys the
    # caller did not explicitly set. The low-weight stage was bypassed, so
    # those values went unused and are dropped from the report.
    for key in _LOW_WEIGHT_OPTION_KEYS:
        if key not in explicit_keys:
            payload.pop(key, None)
    if explicit_budget:
        payload["low_weight_budget"] = explicit_budget
        # Direct assignment (not setdefault) so a caller's explicit value
        # always wins over whatever the kernel reflected back.
        payload.update(explicit_budget)
    else:
        payload.pop("low_weight_budget", None)
    return payload


def _native_low_weight_mode(mode: object) -> str:
    """Return the `automorphisms` transport token for a public low-weight mode."""
    norm = normalize_low_weight_mode(mode)
    return "external" if is_stern_ge_mode(norm) or norm in (BZ_LW_MODE, COUNT_LW_MODE) else norm


def _normalize_automorphism_low_weight_mode(mode: object) -> str:
    """Resolve `low_weight_method` for an automorphism search.

    Python `None` selects the engine default (random-GE); `"none"`
    requests no search: the supplied rows are used as given. Other spellings
    are refused by the caller's vocabulary check.
    """
    if mode is None:
        return "random-ge"
    if not isinstance(mode, str):
        raise TypeError(f"low_weight_method must be a string or None, got {type(mode).__name__}")
    return mode


def _validate_public_low_weight_mode(mode: object, *, automorphisms: bool = False) -> None:
    norm = normalize_low_weight_mode(mode)
    choices = LOW_WEIGHT_METHOD_CHOICES + (("none",) if automorphisms else ())
    if norm not in choices:
        raise ValueError(f"unknown low_weight_method {mode!r}; choose one of: {', '.join(choices)}")


def _low_weight_method_label(mode: object) -> str:
    norm = normalize_low_weight_mode(mode)
    if is_stern_ge_mode(norm):
        return "stern"
    return norm


def _low_weight_method_family(mode: object) -> str:
    label = _low_weight_method_label(mode)
    if label == "random-ge":
        return "random_basis_ge"
    return label.replace("-", "_")


def _require_css_split_capable_lane(lw_mode_norm: object, *, representation: str) -> None:
    """Enforce that split CSS representations use `"random-ge"` or `"stern"`."""
    if not (is_stern_ge_mode(lw_mode_norm) or str(lw_mode_norm) in _RANDOM_GE_LW_MODES):
        raise RepresentationNotApplicableError(
            f"low_weight_representation={representation!r} requires a low-weight method whose "
            "rows are generated Python-side per classical block: use low_weight_method "
            "'random-ge' or 'stern'"
        )


def _native_exhaustive_low_weight(
    matrix_bin: np.ndarray,
    *,
    tb: int,
    threads: int,
    memory_budget_mb: int,
    low_weight_class_count: int,
    max_exhaustive_rows: int,
    seed: int,
    tmp_dir: str | None,
    low_weight_timeout_sec: float,
    weight_floor: int = 0,
    weight_ceiling: int = 0,
) -> tuple[dict[str, object], PackedRows] | None:
    """Answer a low-weight request by the native streamed rowspace enumeration.

    At or below `max_exhaustive_rows` every method returns the same exact
    rank-frontier classes from one kernel (the random-GE native route takes it
    inside the native core). The inclusive metric-weight bounds
    (`weight_ceiling=0` is unbounded) restrict the classes before the
    `low_weight_class_count` prefix and the rank-support frontier are chosen.
    `None` means the enumeration did not finish: the
    retained classes outgrow the memory budget, `low_weight_timeout_sec`
    (`0` = none) passed first, or the native core is not built; the caller's
    own method then searches.
    """
    from ..runtime.matrix_runtime_io import matrix_binary_blob, read_matrix_binary_blob_packed
    from . import native_runtime

    if not native_runtime._automorphism_native_extension_available():
        return None
    native = cast(Any, native_runtime._automorphism_native)
    budget_mb = _resolve_native_search_memory_budget(memory_budget_mb)[0]
    argv = ["--backend", "none", "--lw-mode", "exhaustive"]
    argv += ["--max-exhaustive-rows", str(int(max_exhaustive_rows)), "--tb", str(int(tb))]
    argv += ["--low-weight-class-count", str(max(0, int(low_weight_class_count)))]
    argv += ["--threads", str(int(threads)), "--memory-budget-mb", str(budget_mb), "--seed", str(int(seed))]
    argv += ["--low-weight-timeout-sec", repr(float(low_weight_timeout_sec))]
    if weight_floor > 0:
        argv += ["--weight-floor", str(int(weight_floor))]
    if weight_ceiling > 0:
        argv += ["--weight-ceiling", str(int(weight_ceiling))]
    if tmp_dir is not None:
        argv += ["--tmp-dir", str(tmp_dir)]
    if _is_scipy_sparse(matrix_bin):
        # A sparse input crosses as packed `.bmat` rows, never as a dense copy.
        payload, blob = native.run_native_low_weight_binary(bytes(matrix_binary_blob(matrix_bin)), argv, None)
    else:
        payload, blob = native.run_native_low_weight(matrix_bin, argv)
    payload = dict(payload)
    if payload.get("status") != "ok":
        if payload.get("exhaustive_preflight_feasible") is False:
            return None
        raise RuntimeError(f"native exhaustive enumeration failed: {payload.get('message', '')}")
    payload["low_weight_result_transport"] = "direct_result"
    return payload, read_matrix_binary_blob_packed(blob)


def _stern_enumeration_rank_limit(stern_params: Mapping[str, Any] | None, max_exhaustive_rows: int) -> int:
    """Rank up to which a Stern request is answered by the shared rowspace enumeration.

    The shared `max_exhaustive_rows` threshold, unless the Stern channel sets
    `autkitCompleteRank` explicitly. A zero threshold is the resolved
    `completion_mode="off"` policy, which is authoritative: no enumeration
    answers, and `autkitCompleteRank` keeps only its meaning as the Stern
    search's own completion rank, as on random-GE.
    """
    if int(max_exhaustive_rows) <= 0:
        return 0
    if "autkitCompleteRank" in (stern_params or {}):
        return int(_param_value(stern_params, "autkitCompleteRank", 0) or 0)
    return int(max_exhaustive_rows)


def _run_stern_family_low_weight(
    matrix_bin: np.ndarray,
    *,
    lw_mode_norm: str,
    stern_params: dict[str, Any] | None,
    max_exhaustive_rows: int,
    stern_seed_count: int | None,
    seed: int,
    trials: int | None,
    stab_trials: int,
    stab_target: int,
    threads_requested: int,
    max_vectors: int,
    memory_budget_mb: int,
    low_weight_class_count: int,
    low_weight_timeout_sec: float,
    tb: int,
    memory_guard_rows: int | None = None,
    exact_feed: bool = False,
    diagnostics: str = DIAGNOSTICS_SUMMARY,
    validation: str = VALIDATION_CERTIFIED,
    prepared_code: PreparedCode | None = None,
    tmp_dir: str | None = None,
) -> tuple[dict[str, object], PackedRows]:
    """Run the Stern low-weight mode; the rows come back packed.

    The shared `max_exhaustive_rows` threshold owns automatic low-weight
    completion on both public methods. At or below it the shared native
    rowspace enumeration answers (`_native_exhaustive_low_weight`), as it
    does for random-GE. Otherwise the Stern adapter searches, and the
    threshold maps to its `autkitCompleteRank` unless the method-specific
    channel explicitly overrides it; a zero threshold (`completion_mode="off"`)
    routes no request to the enumeration. Exact-backend
    invariant closure is a separate correctness stage.

    `exact_feed=True` also pins `validation` to `certified`. These rows
    become the invariant set an automorphism certificate is derived from, so
    the level is asserted here, independent of what the caller asked a
    generation-only entry point for.
    """
    if exact_feed:
        require_certified_validation(validation, context="an exact-backend invariant feed")
    # `trusted-store` describes the evidence a LOADED store carries, so the
    # search that accompanies one runs the check that does describe a search.
    # The public payload still echoes the level the call was made under.
    validation_level = resolve_validation(validation)
    if validation_level == VALIDATION_TRUSTED_STORE:
        validation_level = VALIDATION_CERTIFIED
    enumeration_rank_limit = _stern_enumeration_rank_limit(stern_params, max_exhaustive_rows)
    time_spent_by_enumeration = False
    rank = (
        int(prepared_code.rank)
        if prepared_code is not None and prepared_code.rank is not None
        else gf2_rank(as_bin_matrix(matrix_bin))
    )
    if 0 < rank <= enumeration_rank_limit:
        # One low-weight time limit covers the enumeration and a Stern search after it.
        timeout_sec = effective_low_weight_timeout(low_weight_timeout_sec)
        started = time.monotonic()
        routed = _native_exhaustive_low_weight(
            matrix_bin,
            tb=int(tb),
            threads=int(threads_requested),
            memory_budget_mb=int(max(0, memory_budget_mb)),
            low_weight_class_count=int(low_weight_class_count),
            max_exhaustive_rows=enumeration_rank_limit,
            seed=int(seed),
            tmp_dir=tmp_dir,
            low_weight_timeout_sec=timeout_sec,
            weight_floor=int(_param_value(stern_params, "weightFloor", 0) or 0),
            weight_ceiling=int(_param_value(stern_params, "weightCeiling", 0) or 0),
        )
        if routed is None and timeout_sec > 0.0:
            low_weight_timeout_sec = max(timeout_sec - (time.monotonic() - started), sys.float_info.min)
            # The time left may be below Stern's table-build estimate; the
            # search then stops at its first poll and returns what it found.
            time_spent_by_enumeration = True
        if routed is not None:
            # low_weight_feed builds on this module; the row statistics come from its owner.
            from .low_weight_feed import _attach_resolved_headline_weight_metric, _dedup_low_weight_payload_rows

            payload, enumerated = routed
            _attach_resolved_headline_weight_metric(payload, tb=int(tb))
            payload, rows = _dedup_low_weight_payload_rows(payload, enumerated, tb=int(tb))
            _annotate_low_weight_payload(payload, requested_lw_mode=lw_mode_norm, native_lw_mode="exhaustive")
            return payload, rows
    stern_params = dict(stern_params or {}) or None
    completion_rank_from_shared_threshold = "autkitCompleteRank" not in (stern_params or {})
    if completion_rank_from_shared_threshold:
        stern_params = dict(stern_params or {})
        stern_params["autkitCompleteRank"] = min(
            max(0, int(max_exhaustive_rows)),
            EXHAUSTIVE_MAX_RANK,
        )
    stern_kwargs: dict[str, object] = {
        "params": stern_params,
        "seed": int(seed),
        "seed_count": stern_seed_count,
        "trials": trials,
        "stab_trials": stab_trials,
        "stab_target": stab_target,
        "threads": int(threads_requested),
        "max_vectors": int(max_vectors),
        "low_weight_class_count": low_weight_class_count,
        "low_weight_timeout_sec": max(0.0, float(low_weight_timeout_sec)),
        "memory_budget_mb": int(max(0, memory_budget_mb)),
        "tb": int(tb),
        "diagnostics": str(diagnostics),
        "validation": validation_level,
        "unsafe_override_stern_feasibility": time_spent_by_enumeration,
        "memory_guard_rows": memory_guard_rows,
    }
    payload, vectors = _stern_ge._run_stern_low_weight_prepared(matrix_bin, prepared_code=prepared_code, **stern_kwargs)
    if completion_rank_from_shared_threshold:
        payload["completion_rank_limit_source"] = "shared-max-exhaustive-rows"
    _annotate_low_weight_payload(payload, requested_lw_mode=lw_mode_norm, native_lw_mode="external")
    return payload, vectors


def _retained_rows_span_input_rank(payload: dict[str, object]) -> bool:
    """Return the measured rank-spanning status of retained low-weight rows.

    Native class retention reports the rank reached by its supporting weight
    frontier. Payloads on routes that did not apply class retention describe
    the full rowspace and are rank-spanning by construction. Once retention is
    declared, missing or malformed rank evidence fails closed.
    """
    if not bool(payload.get("native_class_retention_applied", False)):
        return True
    if "rows_basis" not in payload:
        return False
    try:
        input_rank = int(payload.get("rows_basis", 0) or 0)
    except (TypeError, ValueError):
        return False
    if input_rank < 0:
        return False
    if input_rank == 0:
        return True
    span = payload.get("rank_support_span_rank")
    if span is None:
        return False
    try:
        return int(span) >= input_rank
    except (TypeError, ValueError):
        return False


def _annotate_low_weight_payload(
    payload: dict[str, object],
    *,
    requested_lw_mode: object,
    native_lw_mode: object | None = None,
) -> dict[str, object]:
    requested = normalize_low_weight_mode(requested_lw_mode)
    native_public = str(native_lw_mode) if native_lw_mode is not None else ""
    payload["lw_mode_requested"] = requested
    payload["low_weight_method"] = _low_weight_method_label(requested)
    payload["method_family"] = _low_weight_method_family(requested)
    if native_lw_mode is not None:
        payload["native_lw_mode"] = native_public
    # Exactness defaults follow the mode that executed: supplied `vectors=` (or
    # any other fallback) records a non-exhaustive native mode and must not
    # inherit `completion_exact`.
    exhaustive_executed = bool(
        str(payload.get("heuristic_ge_backend", "")).strip().lower() == "exhaustive"
        or (native_public == "exhaustive" if native_lw_mode is not None else requested == "exhaustive")
    )
    if exhaustive_executed:
        payload.setdefault("completion_exact", True)
        payload.setdefault("completion_mode", "exhaustive-rowspace")
        payload.setdefault("completion_attempted", True)
        if "completion_spans_input_rank" not in payload:
            payload["completion_spans_input_rank"] = _retained_rows_span_input_rank(payload)
        # Enumeration replaced the search: it is what stopped the stage, and it produced the rows.
        payload["low_weight_stop_reason"] = "exhaustive-rowspace"
        payload["low_weight_method"] = EXHAUSTIVE_LW_MODE
    # A route that ran no completion pass proved nothing closed.
    payload.setdefault("completion_attempted", False)
    payload.setdefault("completion_exact", False)
    if payload.get("completion_exact") is True:
        payload["low_weight_class_complete"] = True
    attach_completion_attribution(payload)
    attach_low_weight_objective(payload)
    _attach_low_weight_report_from_payload_counts(payload)
    return payload


def _stamp_completion_policy(payload: dict[str, object], policy: str) -> None:
    """Disclose the resolved completion control beside its report label.

    `completion_mode` in a payload names what the completion pass DID
    ("exhaustive-rowspace", "skipped-timeout", ...); `completion_policy` names
    what the caller ASKED FOR. Both are needed to read an attribution: only the
    policy distinguishes "completion was refused by configuration" from
    "completion was attempted and could not finish".
    """
    if str(policy) not in LOW_WEIGHT_COMPLETION_MODES:
        raise RuntimeError(f"unresolved completion policy {policy!r}")
    payload["completion_policy"] = str(policy)


def _attach_low_weight_report_from_payload_counts(payload: dict[str, object]) -> None:
    """Populate normalized report fields when only native payload counts exist."""
    try:
        output_rows = int(payload.get("low_weight_output_rows", payload.get("rows_v", "")) or 0)
    except (TypeError, ValueError):
        return
    if output_rows < 0:
        return
    try:
        candidate_default = int(payload.get("candidate_rows", output_rows) or 0)
    except (TypeError, ValueError):
        candidate_default = output_rows
    try:
        verified_default = int(payload.get("accepted_rows_before_class_filter", output_rows) or 0)
    except (TypeError, ValueError):
        verified_default = output_rows
    try:
        kept_default = int(
            payload.get(
                "accepted_rows_before_completion",
                payload.get("accepted_rows_after_class_filter", output_rows),
            )
            or 0
        )
    except (TypeError, ValueError):
        kept_default = output_rows
    payload.setdefault("low_weight_candidate_rows", candidate_default)
    payload.setdefault("low_weight_verified_rows", verified_default)
    payload.setdefault("low_weight_kept_rows_before_completion", kept_default)
    payload.setdefault("low_weight_output_rows", output_rows)
    # Output weight counts always use Hamming weight.
    # The headline counts follow the search metric.
    weight_counts = payload.get("hamming_weight_counts")
    if not isinstance(weight_counts, dict) or not weight_counts:
        weight_counts = payload.get("weight_counts", {})
    if isinstance(weight_counts, dict):
        counts: dict[str, int] = {}
        for key, value in weight_counts.items():
            try:
                count = int(value)
            except (TypeError, ValueError):
                continue
            if count > 0:
                counts[str(key)] = count
        payload.setdefault("low_weight_output_weight_counts", counts)
        payload.setdefault("low_weight_output_weight_classes", _weight_classes_from_counts(counts))


def _union_low_weight_vectors(
    primary: np.ndarray,
    secondary: np.ndarray,
    *,
    cols: int,
) -> tuple[np.ndarray, int]:
    arrays = tuple(as_bin_matrix(source) for source in (primary, secondary))
    if any(int(array.shape[1]) != int(cols) for array in arrays):
        raise ValueError("low-weight vector column count mismatch")
    nonzero_input_rows = sum(int(np.count_nonzero(np.any(array, axis=1))) for array in arrays)
    merged = dedup_binary_rows(*arrays, drop_zero=True)
    duplicate_count = int(nonzero_input_rows - int(merged.shape[0]))
    return np.ascontiguousarray(merged, dtype=np.int8).reshape((-1, int(cols))), duplicate_count


def _mark_incomplete_external_low_weight_used(payload: dict[str, object], *, helper_name: str) -> None:
    payload["desauto_vector_fallback"] = "skipped-incomplete-external"
    payload["desauto_vector_fallback_reason"] = (
        f"{helper_name} row set was not exact-completed; using helper rows directly without native fallback"
    )


def _invariant_rows_span_input_rank(
    matrix: np.ndarray,
    vectors: np.ndarray | PackedRows | None,
    *,
    input_basis: np.ndarray | None = None,
    input_pivots: Sequence[int] | None = None,
) -> bool | None:
    if vectors is None:
        return None
    if int(vectors.shape[1]) != int(matrix.shape[1]):
        return False
    basis = gf2_rref_rows(matrix) if input_basis is None else np.asarray(input_basis, dtype=np.int8)
    pivots = gf2_rref_pivots(basis) if input_pivots is None else np.asarray(tuple(input_pivots), dtype=np.int64)
    input_rank = int(basis.shape[0])
    packed = vectors if isinstance(vectors, PackedRows) else PackedRows.from_dense(_packable_binary_rows(vectors))
    # Zero rows reduce to zero, so membership needs no nonzero filter (and no copy).
    packed_basis = pack_rows(np.asarray(basis, dtype=np.uint8))
    if len(packed) and not bool(gf2_packed_rowspace_membership_mask(packed_basis, pivots, packed.words).all()):
        return False
    # Every row lies in the rowspace, so the rows span it once their rank reaches the input rank.
    return input_rank == 0 or packed_rank_scan(packed, target_rank=input_rank).rank >= input_rank


def _reported_or_computed_invariant_span(
    payload: Mapping[str, object],
    prepared: PreparedCode,
    vectors: np.ndarray | PackedRows,
) -> bool:
    """The span a feed reported, or the span of `vectors` against the prepared code's basis."""
    if "desauto_invariant_rows_span_input_rank" in payload:
        return bool(payload["desauto_invariant_rows_span_input_rank"])
    return bool(
        _invariant_rows_span_input_rank(
            prepared.matrix, vectors, input_basis=prepared.basis, input_pivots=prepared.pivots
        )
    )


def resolve_block_constraint(add_b: bool | None, *, tb: int, backend: str | None = None) -> bool:
    """Resolve whether block-identity rows constrain the exact search.

    None enables them for tb > 1 when an exact backend runs.
    Row-generation-only calls derive False.
    An explicit Boolean selects the caller's policy.

    The [I|I|...|I] rows keep each coordinate's block positions together.
    Without them, tb only selects layout and weight metric: all tb*n columns
    may permute independently unless the caller supplies another constraint.
    These auxiliary rows are not codewords and stay out of generation-only stores.
    """
    if add_b is None:
        if backend is not None and str(backend) == "none":
            return False
        return int(tb) > 1
    return bool(add_b)


def _weight_classes_from_counts(
    counts: Mapping[str, object],
) -> list[int]:
    return _weight_classes_list(counts)


def _qpcm_shape_metrics(rows: int, cols: int) -> dict[str, int]:
    """Return the tripled-QPCM shape descriptors that size the Desauto backend."""
    n_qubits = max(0, int(cols) // 3)
    row_density = (float(rows) / float(cols)) if int(cols) > 0 else 0.0
    row_ratio = (float(rows) / float(n_qubits)) if int(n_qubits) > 0 else 0.0
    # On the tripled QPCM, `rows` is not a true CSS logical-dimension proxy.
    # Use a high-rate proxy derived from the check-row ratio.
    high_rate_proxy = max(0.0, 1.0 - min(1.0, row_ratio))
    return {
        "n_qubits": int(n_qubits),
        "k_estimate": max(0, round(float(n_qubits) * high_rate_proxy)),
        "logical_rate_milli": round(high_rate_proxy * 1000.0),
        "row_density_milli": round(row_density * 1000.0),
        "row_ratio_milli": round(row_ratio * 1000.0),
    }


def recommend_qpcm_low_weight_options(qpcm: np.ndarray) -> dict[str, object]:
    """Return the QPCM low-weight search defaults for a tripled `(rows, 3n)` QPCM.

    The search budget is the shared time-only default (no trial cap, no
    stability exit); `max_vectors=0` leaves class closure bounded only by the
    search cutoff and `memory_budget_mb`. The result holds `rows`,
    `cols`, `n_qubits`, `k_estimate`, `trials`, `stab_trials`,
    `stab_target`, `max_exhaustive_rows`, `max_vectors`, `lw_mode`,
    the shape metrics (`logical_rate_milli` is a tripled-QPCM high-rate
    proxy, not literal CSS `k/n`), `adaptive_weight_trials` and
    `memory_budget_mb` (`0`: the shared default budget).
    """
    rows, cols = as_bin_matrix(qpcm).shape
    shape = _qpcm_shape_metrics(int(rows), int(cols))
    n_qubits = int(shape["n_qubits"])
    logical_rate_milli = int(shape["logical_rate_milli"])
    row_density_milli = int(shape["row_density_milli"])
    return {
        "rows": int(rows),
        "cols": int(cols),
        "n_qubits": n_qubits,
        "k_estimate": int(shape["k_estimate"]),
        "trials": 0,
        "stab_trials": int(DEFAULT_LOW_WEIGHT_STAB_TRIALS),
        "stab_target": int(DEFAULT_LOW_WEIGHT_STAB_TARGET),
        "max_exhaustive_rows": EXHAUSTIVE_MAX_RANK,
        "max_vectors": 0,
        "low_weight_method": "random-ge",
        "logical_rate_milli": logical_rate_milli,
        "row_density_milli": row_density_milli,
        "row_ratio_milli": int(shape["row_ratio_milli"]),
        "adaptive_weight_trials": bool(n_qubits >= 48 or logical_rate_milli >= 750 or row_density_milli <= 100),
        "memory_budget_mb": 0,
    }


_EXACT_BACKEND_OPTIONS = frozenset(
    {
        "desauto_path",
        "desauto_mode",
        "desauto_base_size",
        "desauto_strong_gens",
        "desauto_reduce_threshold",
        "desauto_max_word_length",
        "desauto_vector_retry",
        "desauto_known_subgroup_cols",
        "supplied_rows_stabilizer",
    }
)


_RANDOM_GE_UNSUPPORTED_OPTIONS = frozenset(
    {
        "stern_params",
        "stern_seed_count",
    }
)


_STERN_UNSUPPORTED_OPTIONS = frozenset(
    {
        "random_ge_params",
        "perm_schedule_path",
        "bitslice64",
        "bitslice_min_cols",
        "adaptive_weight_trials",
        "fixed_duration",
        "ge_merge",
        "exhaustive_lazy_unpack",
        "heuristic_merge_reserve",
        "adaptive",
    }
)


# BZ enumerates until its bound certifies the classes, so the search budgets,
# method parameters and kernel tuning of the sampling methods have no meaning
# for it; it honours the time cutoff, the memory budget, the thread ceiling,
# the class count and the stores. The seed is accepted and changes nothing.
_BZ_UNSUPPORTED_OPTIONS = _STERN_UNSUPPORTED_OPTIONS | frozenset(
    {
        "low_weight_params",
        "stern_params",
        "stern_seed_count",
        "max_vectors",
        "trials",
        "stab_trials",
        "stab_target",
        "max_exhaustive_rows",
        "memory_guard_rows",
    }
)


def bz_unsupported_options(options: Mapping[str, object]) -> list[str]:
    """The options a caller set that `bz` does not honour.

    `options` maps option names to the caller's values, `None` for unset;
    `completion_mode="off"` counts as well, since `bz` certifies its classes.
    """
    rejected = sorted(name for name, value in options.items() if name in _BZ_UNSUPPORTED_OPTIONS and value is not None)
    if options.get("completion_mode") == "off":
        rejected.append("completion_mode='off'")
    return rejected


def reject_bz_unsupported_options(method: object, options: Mapping[str, object]) -> None:
    """Refuse, at a public entry point, the options a caller set that `bz` or `count` does not honour.

    Both certify their classes and honour the same budgets.
    """
    if method not in (BZ_LW_MODE, COUNT_LW_MODE):
        return
    rejected = bz_unsupported_options(options)
    if rejected:
        raise ValueError(f"option(s) {', '.join(rejected)} are not supported by low-weight method {method!r}")


def _same_as_default(value: Any, default: Any) -> bool:
    if default is inspect.Parameter.empty:
        return False
    if isinstance(value, np.ndarray) or isinstance(default, np.ndarray):
        return isinstance(value, np.ndarray) and isinstance(default, np.ndarray) and np.array_equal(value, default)
    try:
        equal = value == default
    except (TypeError, ValueError):
        return False
    return bool(equal) if isinstance(equal, (bool, np.bool_)) else False


def _non_default_option_names(
    values: Mapping[str, Any],
    defaults: Mapping[str, Any],
) -> set[str]:
    """Names of the options whose value differs from the signature default."""
    return {
        name
        for name, value in values.items()
        if not _same_as_default(value, defaults.get(name, inspect.Parameter.empty))
    }


def _reject_incompatible_method_options(
    method: str,
    non_default: set[str],
) -> None:
    """Reject options that the selected method does not use."""
    if method in _RANDOM_GE_LW_MODES:
        incompatible = _RANDOM_GE_UNSUPPORTED_OPTIONS.intersection(non_default)
    elif is_stern_ge_mode(method):
        incompatible = _STERN_UNSUPPORTED_OPTIONS.intersection(non_default)
    else:
        incompatible = {
            "stern_params",
            "stern_seed_count",
            "random_ge_params",
            "perm_schedule_path",
        }.intersection(non_default)
    if incompatible:
        rendered = ", ".join(sorted(incompatible))
        raise ValueError(f"option(s) {rendered} are not supported by low-weight method {method!r}")


def _reject_decompose_combinations(
    call: FindAutomorphismsConfig | GenerateLowWeightCodewordsConfig,
    method: str,
    backend_effective: str,
) -> None:
    """`decompose=True` runs one search per component (or, with `low_weight_method="none"`, one run on each
    component's defining rows) and keeps no store.
    """
    if method == "external" or getattr(call, "vectors", None) is not None or call.store_in is not None:
        raise ValueError("decompose=True splits the code itself; it takes no supplied rows (vectors or store_in)")
    if call.store_out is not None:
        raise ValueError("decompose=True writes no codeword store (store_out)")
    whole_code = [
        name for name in ("desauto_known_subgroup_cols", "perm_schedule_path") if getattr(call, name, None) is not None
    ]
    if whole_code:
        raise ValueError(f"decompose=True solves each component; {', '.join(whole_code)} apply to the whole code")
    # A codeword-only stage (backend "none", e.g. the Traces route's feed) searches no group.
    if backend_effective != "none" and getattr(call, "add_b", None) is False and int(call.tb) > 1:
        raise ValueError(
            "decompose=True splits along qubit blocks; add_b=False searches a group that need not keep them"
        )
    representation = getattr(call, "low_weight_representation", LW_SEARCH_REPRESENTATION_TRIPLED)
    if resolve_lw_search_representation(representation) != LW_SEARCH_REPRESENTATION_TRIPLED:
        raise ValueError("decompose=True searches the tripled representation; low_weight_representation must be unset")


def _validate_option_dependencies(
    call: FindAutomorphismsConfig | GenerateLowWeightCodewordsConfig,
    *,
    defaults: Mapping[str, Any],
    backend_effective: str,
) -> None:
    values = {item.name: getattr(call, item.name) for item in fields(call)}
    non_default = _non_default_option_names(values, defaults)
    method = normalize_low_weight_mode(call.low_weight_method)
    if not (method == "external" and isinstance(call, FindAutomorphismsConfig) and call.vectors is not None):
        # Reject an unsupported method before diagnosing options that only
        # become meaningful after a method has been selected.  Otherwise an
        # unrelated non-default knob can mask the primary configuration error.
        _validate_public_low_weight_mode(method, automorphisms=isinstance(call, FindAutomorphismsConfig))
    method_options = non_default
    if method == "external" and isinstance(call, FindAutomorphismsConfig) and call.vectors is not None:
        # A recursive external-vector call retains the originating method maps
        # as provenance.  They leave generation unchanged; keeping them makes
        # the recursive payload lossless.  Keep this
        # exception limited to the two typed dictionaries; seed/path controls
        # remain unsupported for an external route.
        method_options = non_default.difference({"stern_params", "random_ge_params"})
    _reject_incompatible_method_options(method, method_options)

    input_path = getattr(call, "store_in", None)
    if input_path is None and (
        not bool(getattr(call, "store_validate", True)) or int(getattr(call, "store_class_count", 0)) != 0
    ):
        raise ValueError("store_validate/store_class_count require store_in")
    validation_requested = resolve_validation(getattr(call, "validation", None))
    if validation_requested == VALIDATION_TRUSTED_STORE:
        # The level describes evidence a store carries about itself, so it is
        # refused where there is no store to carry it, and where the caller has
        # already opted out of store validation entirely.
        if input_path is None:
            raise LowWeightValidationError(
                f"validation={VALIDATION_TRUSTED_STORE!r} requires store_in",
                level=validation_requested,
                context="codeword store load",
            )
        if not bool(getattr(call, "store_validate", True)):
            raise LowWeightValidationError(
                f"validation={VALIDATION_TRUSTED_STORE!r} requires store_validate=True",
                level=validation_requested,
                context="codeword store load",
            )
    output_path = getattr(call, "store_out", None)
    if output_path is None and (
        str(getattr(call, "store_format", "auto")) != "auto" or bool(getattr(call, "store_append", False))
    ):
        raise ValueError("store_format/store_append require store_out")
    if call.decompose:
        _reject_decompose_combinations(call, method, backend_effective)
    if backend_effective == "none":
        unsupported = _EXACT_BACKEND_OPTIONS.intersection(non_default)
        if unsupported:
            raise ValueError(
                "backend='none' does not consume exact-backend option(s): " + ", ".join(sorted(unsupported))
            )


def _make_search_plan(
    *,
    call: FindAutomorphismsConfig | GenerateLowWeightCodewordsConfig,
    matrix: object,
    vectors: np.ndarray | None,
    tb: int,
    budget: Mapping[str, Any],
    explicit_keys: frozenset[str],
    low_weight_method: str,
    native_lw_mode: str,
    completion_policy: str,
    backend_requested: str,
    backend_effective: str,
    desauto_base_size: int,
    threads_resolved: int,
    resolved: Mapping[str, Any],
    prepared_code: PreparedCode | None = None,
) -> SearchPlan:
    (
        effective_memory_budget_mb,
        effective_memory_budget_bytes,
        _memory_budget_source,
        memory_budget_defaulted,
    ) = _resolve_native_search_memory_budget(call.memory_budget_mb)
    prepared_code = prepare_code(matrix, tb=int(tb)) if prepared_code is None else prepared_code
    vectors = None if vectors is None else np.ascontiguousarray(vectors, dtype=np.int8)
    if isinstance(call, FindAutomorphismsConfig):
        call = replace(call, matrix=prepared_code.matrix, vectors=vectors)
    else:
        call = replace(call, matrix=prepared_code.matrix)
    exact_call = call if isinstance(call, FindAutomorphismsConfig) else None
    block_constraint = (
        resolve_block_constraint(exact_call.add_b, tb=int(tb), backend=backend_effective)
        if exact_call is not None
        else False
    )
    exact = ExactBackendConfig(
        requested=backend_requested,
        effective=backend_effective,
        block_constraint=bool(block_constraint),
        base_size=int(desauto_base_size),
        vector_retry=bool(getattr(call, "desauto_vector_retry", False)),
    )
    reject_no_search_options(
        low_weight_method,
        {key: budget[key] for key in explicit_keys if key in NO_SEARCH_REJECTED_OPTIONS},
    )
    if vectors is None and getattr(call, "store_in", None) is None:
        from ..low_weight.stern_ge_low_weight import stern_search_cols
        from .search_policy import refuse_conflicting_settings

        stern_lane = is_stern_ge_mode(low_weight_method)
        # Sparse input read without a dense copy has no rank yet: the checks that need none still run.
        refuse_conflicting_settings(
            low_weight_method,
            call.stern_params if stern_lane else call.random_ge_params,
            explicit_keys=frozenset(explicit_keys),
            budget=budget,
            adaptive=bool(getattr(call, "adaptive", False)),
            fixed_duration=bool(getattr(call, "fixed_duration", False)),
            rank=None if prepared_code.rank is None else int(prepared_code.rank),
            search_cols=stern_search_cols(int(prepared_code.cols), int(tb)),
            tb=int(tb),
        )
    if vectors is None and getattr(call, "store_in", None) is None and prepared_code.rank is not None:
        from .search_policy import refuse_stopless_sampler, refuse_unrunnable_sampler

        stern_lane = is_stern_ge_mode(low_weight_method)
        sampler_params = call.stern_params if stern_lane else call.random_ge_params
        above_enumeration = int(prepared_code.rank) > int(budget["max_exhaustive_rows"])
        # A sampler request the sampler would refuse is refused before any stage runs, whether or not a
        # certification attempt or the enumeration would answer it first.
        refuse_unrunnable_sampler(
            low_weight_method,
            sampler_params,
            threads=call.threads,
            stab_trials=int(budget["stab_trials"]),
            stern_seed_count=getattr(call, "stern_seed_count", None),
            above_enumeration=above_enumeration,
            fixed_duration=bool(getattr(call, "fixed_duration", False)),
            # The Stern lane always sends the resolved stab_target, zero included.
            stab_target=int(budget["stab_target"]),
            low_weight_class_count=call.low_weight_class_count,
        )
        if above_enumeration:
            # A search above the enumeration that nothing would end is refused before any stage runs.
            refuse_stopless_sampler(
                low_weight_method,
                sampler_params,
                cutoff_sec=float(budget["low_weight_timeout_sec"]),
                trials=int(budget["trials"]),
                stab_trials=int(budget["stab_trials"]),
                stab_target=int(budget["stab_target"]),
                fixed_duration=bool(getattr(call, "fixed_duration", False)),
                stern_seed_count=getattr(call, "stern_seed_count", None),
                threads=int(threads_resolved),
                low_weight_class_count=int(call.low_weight_class_count),
            )
    low_weight = LowWeightConfig(
        method=str(low_weight_method),
        native_method=str(native_lw_mode),
        budget=dict(budget),
        explicit_budget_keys=frozenset(explicit_keys),
        class_count=int(call.low_weight_class_count),
        completion_policy=str(completion_policy),
    )
    resources = ResourceBudget(
        effective_threads=int(threads_resolved),
        low_weight_timeout_sec=float(budget["low_weight_timeout_sec"]),
        memory_budget_mb=int(effective_memory_budget_mb),
        memory_budget_bytes=int(effective_memory_budget_bytes),
        memory_budget_defaulted=bool(memory_budget_defaulted),
        memory_guard_rows=(None if call.memory_guard_rows is None else max(0, int(call.memory_guard_rows))),
    )
    transport = TransportPolicy(
        diagnostics=resolve_diagnostics(call.diagnostics),
        # `find_automorphisms` carries no `validation` field at all: its result
        # IS a certificate, so the level it runs under is asserted here rather
        # than offered as a choice.
        validation=resolve_validation(getattr(call, "validation", None)),
    )
    output = OutputStoragePolicy(
        output_path=call.store_out,
        storage=str(call.store_format),
        append=bool(call.store_append),
        dump_vectors_path=getattr(call, "dump_vectors_path", None),
        dump_vectors_sink=getattr(call, "dump_vectors_sink", None),
    )
    return SearchPlan(
        call=call,
        prepared_code=prepared_code,
        vectors=vectors,
        low_weight=low_weight,
        exact_backend=exact,
        resources=resources,
        transport=transport,
        output=output,
        **resolved,
    )


# Public `engine_options` keys: engine tuning keyword arguments forwarded
# as given to the internal engine. Anything else raises.
_LOW_WEIGHT_ENGINE_OPTION_KEYS = frozenset(
    {
        "worker_thread_budget",
        "memory_guard_rows",
        "bitslice64",
        "bitslice_min_cols",
        "adaptive_weight_trials",
        "exhaustive_lazy_unpack",
        "heuristic_merge_reserve",
        "adaptive",
        "stern_seed_count",
        "store_validate",
        "store_class_count",
        "store_format",
        "store_append",
    }
)


FIND_AUTOMORPHISMS_ENGINE_OPTIONS = _LOW_WEIGHT_ENGINE_OPTION_KEYS | frozenset(
    {
        "desauto_mode",
        "desauto_base_size",
        "desauto_strong_gens",
        "desauto_reduce_threshold",
        "desauto_max_word_length",
        "desauto_known_subgroup_cols",
        "supplied_rows_stabilizer",
        "add_b_to_checks",
        "dump_vectors_path",
    }
)


LOW_WEIGHT_ENGINE_OPTIONS = _LOW_WEIGHT_ENGINE_OPTION_KEYS | frozenset({"fixed_duration", "ge_merge", "store_only"})


GRAPH_ENGINE_OPTIONS = frozenset(
    {
        "worker_thread_budget",
        "stern_seed_count",
        "bitslice64",
        "bitslice_min_cols",
        "adaptive_weight_trials",
        "adaptive",
        "store_validate",
        "store_class_count",
        "store_format",
        "store_append",
        "include_check_nodes",
        "include_support_nodes",
        "max_support_nodes",
        "dedup_supports",
        "graph_aut_path",
        "capture_generators",
        "validate_generators",
        "supplied_rows_stabilizer",
    }
)


# Kernel tuning switches of the native search, with the value used when unset.
KERNEL_TUNING_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        "bitslice64": None,
        "bitslice_min_cols": 192,
        "adaptive_weight_trials": None,
        "fixed_duration": False,
        "ge_merge": None,
        "exhaustive_lazy_unpack": None,
        "heuristic_merge_reserve": None,
        "memory_guard_rows": None,
        "adaptive": False,
        "perm_schedule_path": None,
        "desauto_mode": "code",
        "desauto_strong_gens": 0,
        "desauto_reduce_threshold": 0,
        "desauto_max_word_length": 0,
        "desauto_known_subgroup_cols": None,
    }
)
LOW_WEIGHT_TUNING_KEYS = frozenset(KERNEL_TUNING_DEFAULTS) - {
    "desauto_mode",
    "desauto_strong_gens",
    "desauto_reduce_threshold",
    "desauto_max_word_length",
    "desauto_known_subgroup_cols",
}


def _kernel_tuning(
    engine_options: Mapping[str, Any] | None,
    *,
    keys: frozenset[str] = frozenset(KERNEL_TUNING_DEFAULTS),
    function: str,
) -> dict[str, Any]:
    """Return the kernel tuning for `keys`: supplied values over the defaults; other keys raise."""
    supplied = dict(engine_options or {})
    unknown = sorted(str(key) for key in supplied if key not in keys)
    if unknown:
        raise ValueError(
            f"{function}: unknown engine_options key(s) {unknown}; choose one of: {', '.join(sorted(keys))}"
        )
    return {key: supplied.get(key, KERNEL_TUNING_DEFAULTS[key]) for key in sorted(keys)}


def _expand_kernel_tuning(
    values: Mapping[str, Any],
    *,
    keys: frozenset[str] = frozenset(KERNEL_TUNING_DEFAULTS),
    function: str,
) -> dict[str, Any]:
    """Return `values` with its `engine_options` spread into flat tuning keys.

    Supplied `engine_options` win; a tuning key already present in `values`
    (a plan derived from another plan) is kept; the rest take their defaults.
    """
    expanded = dict(values)
    supplied = dict(expanded.pop("engine_options", None) or {})
    tuning = _kernel_tuning(supplied, keys=keys, function=function)
    expanded.update({key: value for key, value in tuning.items() if key in supplied or key not in expanded})
    return expanded


def _engine_option_kwargs(
    engine_options: Mapping[str, Any] | None,
    *,
    allowed: frozenset[str],
    function: str,
) -> dict[str, Any]:
    """Validate `engine_options` keys and return them as keyword arguments."""
    if engine_options is None:
        return {}
    if not isinstance(engine_options, Mapping):
        raise TypeError(f"{function}: engine_options must be a mapping or None")
    unknown = sorted(str(key) for key in engine_options if key not in allowed)
    if unknown:
        raise ValueError(
            f"{function}: unknown engine_options key(s) {unknown}; choose one of: {', '.join(sorted(allowed))}"
        )
    return nest_kernel_tuning(engine_options)


def nest_kernel_tuning(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Return `kwargs` with its kernel tuning keys moved under `engine_options`."""
    options = dict(kwargs)
    tuning = {key: options.pop(key) for key in list(options) if key in KERNEL_TUNING_DEFAULTS}
    if tuning:
        options["engine_options"] = {**(options.get("engine_options") or {}), **tuning}
    return options


def _method_params_kwargs(method: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Route `low_weight_params` to the parameter channel of the selected method."""
    if params is None:
        return {}
    if method == "stern":
        return {"stern_params": dict(params)}
    if method == "random-ge":
        return {"random_ge_params": dict(params)}
    raise ValueError(f"low_weight_params are not supported with low_weight_method={method!r} on this engine")


def _resolve_supplied_rows_method(
    low_weight_method: object,
    low_weight_representation: object,
    *,
    rows_supplied: bool,
) -> str:
    """Apply the one no-search rule shared by every automorphism entry point.

    Supplied rows (`vectors` or `store_in`) replace the search, so they
    imply `"none"`; naming a generator alongside them raises. A search
    representation has no meaning without a search.
    """
    method = _normalize_automorphism_low_weight_mode(low_weight_method)
    if rows_supplied:
        if low_weight_method is not None and method != "none":
            raise ValueError(
                f"low_weight_method={low_weight_method!r} cannot be combined with supplied rows "
                "(vectors/store_in), which replace the low-weight search; omit it or pass 'none'"
            )
        method = "none"
    elif method not in LOW_WEIGHT_METHOD_CHOICES + ("none",):
        raise ValueError(
            f"unknown low_weight_method {low_weight_method!r}; choose one of: "
            f"{', '.join(LOW_WEIGHT_METHOD_CHOICES + ('none',))}"
        )
    if method == "none" and low_weight_representation is not None:
        raise ValueError(
            "low_weight_representation has no effect without a low-weight search; "
            "omit it with low_weight_method='none' or supplied rows"
        )
    return method


__all__ = [
    "FIND_AUTOMORPHISMS_ENGINE_OPTIONS",
    "GRAPH_ENGINE_OPTIONS",
    "LOW_WEIGHT_ENGINE_OPTIONS",
    "recommend_qpcm_low_weight_options",
    "resolve_block_constraint",
]
