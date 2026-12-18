"""Binary-code automorphism and low-weight search entry points."""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .._defaults import DEFAULT_LOW_WEIGHT_CLASS_COUNT, DEFAULT_SEED
from ..low_weight._low_weight_common import LOW_WEIGHT_METHOD_CHOICES, normalize_low_weight_mode
from ..matrix_io import _resolve_code_matrix
from ..runtime.deadline import call_deadline, run_bounded, timeout_payload
from . import generation_pipeline, search_pipeline
from .certification import _cap_returned_generators
from .search_policy import POLICY_ENGINE_OPTIONS, enumeration_warnings, search_policy, split_policy_options
from .native_runtime import check_helpers_before_timer
from .seed_join import join_defining_rows_seed, timeout_seed_guard
from .low_weight_feed import _generate_low_weight_codeword_store_impl
from .search_options import (
    FIND_AUTOMORPHISMS_ENGINE_OPTIONS,
    LOW_WEIGHT_ENGINE_OPTIONS,
    _engine_option_kwargs,
    _method_params_kwargs,
    _resolve_supplied_rows_method,
    reject_bz_unsupported_options,
)

if TYPE_CHECKING:
    from ..types import BinaryCodeInput, CompletionMode, Diagnostics, SearchMethod, Validation


def find_automorphisms(
    matrix: np.ndarray,
    *,
    vectors: np.ndarray | None = None,
    low_weight_method: str | None = None,
    low_weight_representation: str | None = None,
    backend: str = "desauto",
    completion_mode: str | None = None,
    max_exhaustive_rows: int | None = None,
    max_vectors: int | None = None,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    low_weight_timeout_sec: float | None = None,
    low_weight_class_count: int = 0,
    low_weight_params: Mapping[str, Any] | None = None,
    tb: int = 1,
    add_b: bool | None = None,
    memory_budget_mb: int = 0,
    timeout_sec: float | None = None,
    store_in: str | Path | None = None,
    store_out: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    tmp_dir: str | None = None,
    max_generators: int = -1,
    profile: bool = False,
    progress: bool | None = None,
    diagnostics: str | None = None,
    desauto_path: str | None = None,
    decompose: bool = False,
    engine_options: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Find binary-code automorphisms with the Desauto engine.

    Args:
        matrix: Binary matrix defining the searched rowspace.
        vectors: Invariant rows used instead of a search (`None` runs a search).
        low_weight_method: `"random-ge"` (default), `"stern"`, `"bz"`, `"count"` or `"none"`.
        low_weight_representation: `"tripled"` (default), `"symplectic"`, `"css-split"` or `"lc-css-split"`.
        backend: `"desauto"` (default) or `"none"` for row generation only.
        completion_mode: `"auto-small"` (default), `"off"` or `"required"`.
        max_exhaustive_rows: Maximum rank for exact enumeration (`None` uses `28`).
        max_vectors: Soft retained-row cap (`None` or `0` is unbounded).
        trials: Sampler evaluation budget (`None` stops at saturation or cutoff).
        stab_trials: Evaluations per stability batch.
        stab_target: Consecutive stable batches to stop (`0` disables stability stopping).
        low_weight_timeout_sec: Low-weight search cutoff in seconds (`None` uses half of `timeout_sec`).
        low_weight_class_count: Lightest classes to retain (`0` keeps the rank frontier).
        low_weight_params: Method-specific tuning parameters.
        tb: Column block count (`1` binary, `2` `[X|Z]`, `3` `[X|Z|X+Z]`).
        add_b: Add block-identity constraint rows when `tb > 1`.
        memory_budget_mb: Allocation budget in MiB (`0` derives from available memory).
        timeout_sec: Whole-call deadline in seconds (`None` or `0` is unbounded).
        store_in: Codeword store (`.cw.npz`) used instead of a search.
        store_out: Destination `.cw.npz` path for retained rows.
        seed: Random seed.
        threads: Worker thread limit (`0` uses available CPUs, `-1` all hardware threads).
        tmp_dir: Scratch directory (`None` uses the system temporary directory).
        max_generators: Maximum returned generators (`-1` keeps all).
        profile: When `True`, include peak resident memory.
        progress: When `True`, display search progress on stderr.
        diagnostics: Payload detail (`"minimal"`, `"summary"` by default or `"full"`).
        desauto_path: Custom Leon `desauto` binary path (`None` uses the installed helper).
        decompose: When `True`, solve direct-sum components separately.
        engine_options: Backend and store options accepted by `FIND_AUTOMORPHISMS_ENGINE_OPTIONS`.

    Returns:
        Engine payload with `status`, `order`, `generators`, `validated_result`,
        `complete_code_automorphism_result`, low-weight class evidence and timings.

    Raises:
        ValueError: An input or option is invalid.
    """
    method = _resolve_supplied_rows_method(
        low_weight_method,
        low_weight_representation,
        rows_supplied=vectors is not None or store_in is not None,
    )
    # The seed join runs inside the same call deadline as the search and the exact stage.
    if timeout_sec is False or timeout_sec is True:
        raise TypeError("timeout_sec must be a non-negative real number or None")
    with call_deadline(timeout_sec or None):
        payload = _find_automorphisms_and_join_seed(
            matrix,
            vectors=vectors,
            low_weight_method=method,
            low_weight_representation="tripled" if low_weight_representation is None else low_weight_representation,
            backend=backend,
            completion_mode=completion_mode,
            max_exhaustive_rows=max_exhaustive_rows,
            max_vectors=max_vectors,
            trials=trials,
            stab_trials=stab_trials,
            stab_target=stab_target,
            low_weight_timeout_sec=low_weight_timeout_sec,
            low_weight_class_count=low_weight_class_count,
            **_method_params_kwargs(method, low_weight_params),
            tb=tb,
            add_b=add_b,
            memory_budget_mb=memory_budget_mb,
            timeout_sec=0.0 if timeout_sec is None else timeout_sec,
            store_in=store_in,
            store_out=store_out,
            seed=seed,
            threads=threads,
            tmp_dir=tmp_dir,
            max_generators=-1,
            profile=profile,
            progress=progress,
            diagnostics=diagnostics,
            desauto_path=desauto_path,
            decompose=decompose,
            **_engine_option_kwargs(
                engine_options,
                allowed=FIND_AUTOMORPHISMS_ENGINE_OPTIONS,
                function="find_automorphisms",
            ),
        )
    return _cap_returned_generators(payload, max_generators)


def _find_automorphisms_and_join_seed(matrix: np.ndarray, **kwargs: Any) -> dict[str, object]:
    """Run the Desauto pipeline, then join the defining-rows seed into a searched group.

    Under a call deadline the seed is computed first, within a small share of
    the time: a deadline that cuts the search leaves it in the evidence
    (`timeout_group`), and the call returns that verified group, scoped as a
    subgroup, instead of none.
    """
    seeded = kwargs.get("backend") != "none" and not bool(kwargs.get("supplied_rows_stabilizer"))
    with (
        timeout_seed_guard(
            matrix,
            tb=int(kwargs["tb"]),
            threads=int(kwargs["threads"]),
            tmp_dir=kwargs["tmp_dir"],
            rows_supplied=kwargs.get("vectors") is not None or kwargs.get("store_in") is not None,
        )
        if seeded
        else nullcontext()
    ):
        payload = search_pipeline._find_automorphisms_impl(matrix, **kwargs)
    if not seeded:
        return payload
    return join_defining_rows_seed(
        payload, matrix, tb=int(kwargs["tb"]), threads=int(kwargs["threads"]), tmp_dir=kwargs["tmp_dir"]
    )


# Store-only streaming has no Python row pass: these engine options and
# keywords have no meaning there.
_STORE_ONLY_REJECTED_KEYS = frozenset(
    {
        "worker_thread_budget",
        "store_validate",
        "store_class_count",
        "store_format",
        "store_append",
    }
)


def find_low_weight_codewords(
    matrix: BinaryCodeInput,
    *,
    low_weight_method: SearchMethod | None = None,
    trials: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_vectors: int | None = None,
    max_exhaustive_rows: int | None = None,
    completion_mode: CompletionMode | None = None,
    low_weight_timeout_sec: float | None = None,
    low_weight_class_count: int | None = None,
    low_weight_params: Mapping[str, object] | None = None,
    tb: int = 1,
    memory_budget_mb: int = 0,
    store_in: str | Path | None = None,
    store_out: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    tmp_dir: str | os.PathLike[str] | None = None,
    profile: bool | None = None,
    progress: bool | None = None,
    diagnostics: Diagnostics | None = None,
    validation: Validation | None = None,
    decompose: bool = True,
    timeout_sec: float | None = None,
    engine_options: Mapping[str, object] | None = None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Find low-weight rows in a binary matrix's rowspace.

    Returned rows can pass directly to `find_code_automorphisms` via `vectors`
    or `store_out`. Small rowspaces are enumerated exactly within budgets.

    Args:
        matrix: Binary matrix, matrix file or text, or corpus input (`g`, `ker(h)` or `s`).
        low_weight_method: `"random-ge"` (default when `None`), `"stern"`, or
            certified `"bz"` / `"count"`.
        trials: Sampler evaluation budget; `None` runs until saturation or cutoff.
        stab_trials: Evaluations per stability batch (`None` uses the method default).
        stab_target: Consecutive stable batches to stop (`None` or `0` disables stability stopping).
        max_vectors: Soft retained-row cap (`None` is unbounded; Stern keeps whole classes).
        max_exhaustive_rows: Maximum rank answered by exact rowspace enumeration
            (`None` defaults to `28`; `0` always samples).
        completion_mode: Class-completion policy: `"auto-small"` (default when
            `None`), `"off"` or `"required"`.
        low_weight_timeout_sec: Search cutoff in seconds; `None` uses half of
            `timeout_sec` (or no cutoff when `timeout_sec` is unset).
        low_weight_class_count: Lightest weight classes to retain; `None` or `0`
            retains the lightest classes spanning the rowspace.
        low_weight_params: Method-specific tuning keys (see `docs/low_weight_params.md`).
        tb: Column block count (`1` binary Hamming weight, `2` `[X|Z]` or `3`
            `[X|Z|X+Z]` block-support weight).
        memory_budget_mb: Native allocation budget in MiB (`0` derives from available memory).
        store_in: Existing `.cw.npz` store whose rows seed and merge with the search.
        store_out: Destination `.cw.npz` path for the retained rows.
        seed: Random seed.
        threads: Worker thread limit (`0` uses available CPUs, `-1` all hardware threads).
        tmp_dir: Scratch directory (`None` uses the system temporary directory).
        profile: When `True`, include peak resident memory in `payload`.
        progress: When `True`, display search progress on stderr.
        diagnostics: Auxiliary weight-view detail (`"summary"` by default, `"minimal"` or `"full"`).
        validation: Rowspace check policy: `"certified"` (default when `None`) or `"trusted-store"`.
        decompose: When `True` (default), search direct-sum components separately
            and combine component classes when within row and memory caps.
        timeout_sec: Search and finalization deadline in seconds (`None` or `0` is unbounded).
        engine_options: Store and kernel options (plus `bz_max_combinations` for
            `"bz"` or `count_max_states` and `orbit_closure` for `"count"`).

    Returns:
        `(payload, rows)`, where `rows` is a 2-D `int8` binary array (or `None`
        on timeout or `store_only=True`), and `payload` includes:
        - weight_counts: Distinct retained rows per weight class under
          `weight_count_metric` (`"hamming"` at `tb=1`, `"block-support"` at `tb>1`).
        - objective, completion_exact, completion_policy,
          low_weight_stop_reason and result_truncated.
        - low_weight_method: Method that produced the rows (`"exhaustive"` when
          rowspace enumeration answered).
        - occurrence_weight_counts: Produced row counts including repeats.
        - search_seconds, completion_seconds, warnings and store metadata.

    Raises:
        ValueError: An input or option is invalid.
        CompletionNotEstablishedError: `completion_mode="required"` could not prove completion.

    Example:
        >>> import autkit
        >>> H = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
        >>> payload, rows = autkit.find_low_weight_codewords(H)
        >>> print(payload["weight_counts"], rows.shape)
        {'4': 7} (7, 7)
    """
    # A Matrix Market path stays sparse: the search packs it without a dense copy.
    rows = _resolve_code_matrix(matrix, sparse_mtx=True)
    # The policy engine options set the whole call; the engines never see them.
    engine_options_given = dict(engine_options or {})
    policy, engine_options = split_policy_options(engine_options)

    def search() -> tuple[dict[str, Any], Any]:
        # The graph helper the certification attempt and the orbit closure can launch under the timer is checked once
        # per binary, charged to the timer.
        check_helpers_before_timer(
            timeout_sec, ("graph_aut",), engine_options=dict(engine_options or {}), tmp_dir=tmp_dir
        )
        return _find_low_weight_codewords(
            rows,
            low_weight_method=low_weight_method,
            trials=trials,
            stab_trials=stab_trials,
            stab_target=stab_target,
            max_vectors=max_vectors,
            max_exhaustive_rows=max_exhaustive_rows,
            completion_mode=completion_mode,
            low_weight_timeout_sec=low_weight_timeout_sec,
            low_weight_class_count=(
                DEFAULT_LOW_WEIGHT_CLASS_COUNT if low_weight_class_count is None else low_weight_class_count
            ),
            low_weight_params=low_weight_params,
            tb=tb,
            memory_budget_mb=memory_budget_mb,
            store_in=store_in,
            store_out=store_out,
            seed=seed,
            threads=threads,
            tmp_dir=(None if tmp_dir is None else os.fspath(tmp_dir)),
            profile=bool(profile),
            progress=progress,
            diagnostics=diagnostics,
            validation=validation,
            decompose=decompose,
            engine_options=engine_options,
        )

    unread = _standalone_unread_policy_options(low_weight_method, engine_options_given)
    if unread:
        raise ValueError(
            f"engine option(s) {', '.join(unread)} are not read by find_low_weight_codewords with "
            f"low_weight_method={low_weight_method or 'random-ge'!r}: it runs no certification attempt; "
            "bz_max_combinations applies to low_weight_method='bz', count_max_states and orbit_closure to 'count'"
        )
    with search_policy(policy):
        payload, found = run_bounded(
            timeout_sec, search, lambda message: (_low_weight_timeout_payload(message, timeout_sec), None)
        )
    # The sampler settings a search answered by the rowspace enumeration did not read are named in a warning.
    sampler_settings = {
        "low_weight_method": low_weight_method,
        "trials": trials,
        "max_vectors": max_vectors,
        "stab_trials": stab_trials,
        "stab_target": stab_target,
        "low_weight_params": low_weight_params,
        **dict(engine_options or {}),
    }
    payload["warnings"] = enumeration_warnings(payload, sampler_settings)
    return payload, found


# The call-wide engine options a standalone search reads, by the method that reads them.
_STANDALONE_POLICY_OPTIONS: Mapping[str, frozenset[str]] = {
    "bz": frozenset({"bz_max_combinations"}),
    "count": frozenset({"count_max_states", "orbit_closure"}),
}


def _standalone_unread_policy_options(method: str | None, engine_options: Mapping[str, object]) -> list[str]:
    """The call-wide engine options a `find_low_weight_codewords` call with `method` would accept and not read."""
    read = _STANDALONE_POLICY_OPTIONS.get(str(method), frozenset())
    return sorted(key for key in engine_options if key in POLICY_ENGINE_OPTIONS and key not in read)


def _low_weight_timeout_payload(message: str, timeout_sec: float | None) -> dict[str, Any]:
    """The documented fields of a `find_low_weight_codewords` payload whose deadline passed."""
    payload: dict[str, Any] = dict.fromkeys(
        (
            "weight_count_metric",
            "objective",
            "search_seconds",
            "completion_seconds",
            "diagnostics_level",
            "validation_level",
            "completion_policy",
        )
    )
    payload.update(
        timeout_payload(message, timeout_sec),
        weight_counts={},
        hamming_weight_counts={},
        completion_exact=False,
        low_weight_stop_reason="timeout",
        result_truncated=True,
    )
    return payload


def _find_low_weight_codewords(
    matrix: np.ndarray,
    *,
    low_weight_method: str | None,
    trials: int | None,
    stab_trials: int | None,
    stab_target: int | None,
    max_vectors: int | None,
    max_exhaustive_rows: int | None,
    completion_mode: str | None,
    low_weight_timeout_sec: float | None,
    low_weight_class_count: int,
    low_weight_params: Mapping[str, Any] | None,
    tb: int,
    memory_budget_mb: int,
    store_in: str | Path | None,
    store_out: str | Path | None,
    seed: int,
    threads: int,
    tmp_dir: str | None,
    profile: bool,
    progress: bool | None,
    diagnostics: str | None,
    validation: str | None,
    decompose: bool,
    engine_options: Mapping[str, Any] | None,
) -> tuple[dict[str, object], np.ndarray | None]:
    if low_weight_method is not None and (not isinstance(low_weight_method, str) or low_weight_method == "none"):
        raise ValueError(
            f"low_weight_method={low_weight_method!r} is not a codeword generator; "
            f"choose one of: {', '.join(LOW_WEIGHT_METHOD_CHOICES)}"
        )
    method = "random-ge" if low_weight_method is None else low_weight_method
    reject_bz_unsupported_options(
        method,
        {
            "trials": trials,
            "stab_trials": stab_trials,
            "stab_target": stab_target,
            "max_vectors": max_vectors,
            "max_exhaustive_rows": max_exhaustive_rows,
            "completion_mode": completion_mode,
            "low_weight_params": low_weight_params,
            **dict(engine_options or {}),
        },
    )
    options = _engine_option_kwargs(
        engine_options, allowed=LOW_WEIGHT_ENGINE_OPTIONS, function="find_low_weight_codewords"
    )
    if decompose and (
        store_in is not None
        or store_out is not None
        or options.get("store_only")
        or (isinstance(low_weight_params, Mapping) and "window" in low_weight_params)
    ):
        decompose = False  # stores and an explicit Stern window search the whole code
    if options.pop("store_only", False):
        if store_out is None:
            raise ValueError("engine_options['store_only'] requires store_out")
        rejected = sorted(key for key in options if key in _STORE_ONLY_REJECTED_KEYS)
        for name, value in (
            ("store_in", store_in),
            ("completion_mode", completion_mode),
            ("diagnostics", diagnostics),
            ("validation", validation),
        ):
            if value is not None:
                rejected.append(name)
        if rejected:
            raise ValueError(f"store_only streaming does not support: {', '.join(rejected)}")
        payload = _generate_low_weight_codeword_store_impl(
            matrix,
            store_out,
            tmp_dir=tmp_dir,
            max_exhaustive_rows=max_exhaustive_rows,
            max_vectors=max_vectors,
            trials=trials,
            stab_trials=stab_trials,
            stab_target=stab_target,
            low_weight_timeout_sec=low_weight_timeout_sec,
            threads=threads,
            tb=tb,
            seed=seed,
            low_weight_method=method,
            memory_budget_mb=memory_budget_mb,
            profile=profile,
            progress=progress,
            **_method_params_kwargs(normalize_low_weight_mode(method), low_weight_params),
            low_weight_class_count=low_weight_class_count,
            **options,
        )
        return payload, None
    return generation_pipeline._generate_low_weight_codewords_impl(
        matrix,
        low_weight_method=method,
        trials=trials,
        stab_trials=stab_trials,
        stab_target=stab_target,
        max_vectors=max_vectors,
        max_exhaustive_rows=max_exhaustive_rows,
        completion_mode=completion_mode,
        low_weight_timeout_sec=low_weight_timeout_sec,
        low_weight_class_count=low_weight_class_count,
        **_method_params_kwargs(normalize_low_weight_mode(method), low_weight_params),
        tb=tb,
        memory_budget_mb=memory_budget_mb,
        store_in=store_in,
        store_out=store_out,
        seed=seed,
        threads=threads,
        tmp_dir=tmp_dir,
        profile=profile,
        progress=progress,
        diagnostics=diagnostics,
        validation=validation,
        decompose=decompose,
        **options,
    )


__all__ = [
    "find_automorphisms",
    "find_low_weight_codewords",
]
