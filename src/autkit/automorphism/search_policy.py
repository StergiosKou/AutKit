"""Call-wide policies of the automorphism search: certification first and orbit closure.

Before sampling, a search tries to certify its classes via BZ (reduced by a
known group when available) or the weight-enumerator count unless a setting caps
the sampler's output or work. Caps that skip the default attempt are
`max_vectors`, `trials`, `stab_target`, `max_exhaustive_rows` (other than `0` or
its default `28`) and `memory_guard_rows`, the method parameters
`weightCeiling`, `weightFloor`, `inputRank`, `autkitCompleteRank` and
`autkitCompleteCombinationLimit`, `completion_mode="off"`, and `certify=False`.
An explicit `certify=True` runs the attempt despite `_CAPPING_OPTIONS`, raising
`ValueError` when combined with `completion_mode="off"`, `max_exhaustive_rows=0`
or a capping method parameter.

The policy engine options (`certify`, `bz_reuse`, `css_bz`, `count_certificate`,
`orbit_bz`, `orbit_closure`, `bz_max_combinations`, `count_max_states`) are
consumed at the public entry points and bound untimed certification by work
counts rather than wall-clock time.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import cast

from ..low_weight._low_weight_common import DEFAULT_LOW_WEIGHT_STAB_TRIALS, EXHAUSTIVE_MAX_RANK

BZ_MAX_COMBINATIONS = 20_000_000_000
"""Default `bz_max_combinations` for untimed calls: total combinations across one certification attempt's BZ steps."""

COUNT_MAX_STATES = 210_000_000_000
"""Default `count_max_states` for untimed calls: maximum states visited by a certification weight-enumerator walk."""

_POLICY_FLAGS = frozenset({"bz_reuse", "certify", "css_bz", "count_certificate", "orbit_bz", "orbit_closure"})
_POLICY_CAPS = frozenset({"bz_max_combinations", "count_max_states"})
POLICY_ENGINE_OPTIONS = _POLICY_FLAGS | _POLICY_CAPS
"""Engine options that set a call-wide policy instead of an engine argument."""

# Settings that cap the sampler's output or work, or skip completion: the
# caller asked for that sampler run as configured. Each maps to the value that
# caps nothing (no cap, or the default), so passing it is the same as leaving
# the setting unset; `max_exhaustive_rows` maps to its default rank.
_CAPPING_OPTIONS: Mapping[str, object] = MappingProxyType(
    {
        "max_vectors": 0,
        "trials": 0,
        "stab_target": 0,
        "max_exhaustive_rows": EXHAUSTIVE_MAX_RANK,
        "memory_guard_rows": 0,
    }
)
# Method parameters that cap the sampler's output or work, or select its
# completion: the same as above inside `low_weight_params`.
_CAPPING_METHOD_PARAMS = frozenset(
    {
        "weightCeiling",
        "weightFloor",
        "inputRank",
        "autkitCompleteRank",
        "autkitCompleteCombinationLimit",
    }
)
# The capping method parameters' values that cap nothing (documented as unbounded or as skipping their path): at
# these values a parameter is the same as leaving it unset.
_CAPPING_METHOD_PARAMS_NO_CAP: Mapping[str, object] = MappingProxyType(
    {"weightCeiling": 0, "weightFloor": 0, "autkitCompleteCombinationLimit": 0}
)
# Method parameters that tune the sampler or its stop (including saturation and
# the rigorous sampler) configure the fallback sampler without disabling
# certification first. Every random-GE and Stern parameter belongs to either
# `_CAPPING_METHOD_PARAMS` or `_TUNING_METHOD_PARAMS`.
_TUNING_METHOD_PARAMS = frozenset(
    {
        "adaptiveWindow",
        "boundDataSlack",
        "boundStop",
        "boundTarget",
        "ccConfirmationBatches",
        "ccRestartInterval",
        "geUpdate",
        "includeBasisRows",
        "p1",
        "p2",
        "pairScan",
        "pqFeasibilityBound",
        "pruneByBest",
        "rankAwareExit",
        "rigorousDeficiencyCap",
        "rigorousSampler",
        "rigorousSubset",
        "rigorousWindow",
        "saturationMinHits",
        "saturationTarget",
        "uniqueTarget",
        "uniqueTargetWeight",
        "weightMetric",
        "window",
        "windowTargetMatches",
        "windowedHits",
        "windowsPerEval",
    }
)
# Low-weight methods whose tuning configures the fallback sampler only.
_SAMPLERS = frozenset({"random-ge", "stern"})


@dataclass(frozen=True)
class SearchPolicy:
    """The call's switches; `certify` is unset, and every other one but `count_certificate` is on, by default.

    `certify` is `None` when the caller left it unset: the search certifies first unless a setting caps the
    sampler. `True` is the caller's own request, which no cap turns off, and `False` turns the attempt off.
    """

    certify: bool | None = None
    bz_reuse: bool = True
    css_bz: bool = True
    # Off by default: on the CSS, qecc, gf2 and code-table sets the walk was
    # never small enough to run within an attempt, so it decided nothing.
    count_certificate: bool = False
    orbit_bz: bool = True
    orbit_closure: bool = True
    # None: the default cap without a timer, none under one; an int: the caller's cap, with or without a timer.
    bz_max_combinations: int | None = None
    count_max_states: int | None = None

    def bz_cap(self, *, timed: bool) -> int:
        """The BZ combination cap of a certification attempt; 0 is none."""
        if self.bz_max_combinations is not None:
            return int(self.bz_max_combinations)
        return 0 if timed else BZ_MAX_COMBINATIONS

    def count_cap(self, *, timed: bool) -> int:
        """The state cap of a certification count; 0 is none."""
        if self.count_max_states is not None:
            return int(self.count_max_states)
        return 0 if timed else COUNT_MAX_STATES


_DEFAULT_POLICY = SearchPolicy()
_POLICY: ContextVar[SearchPolicy] = ContextVar("autkit_search_policy", default=_DEFAULT_POLICY)
# Results one call computes and later stages reuse (weight distributions, the
# defining-row group); `None` outside a public call, which then caches nothing.
_CALL_CACHE: ContextVar[dict[object, object] | None] = ContextVar("autkit_search_call_cache", default=None)


def call_cache() -> dict[object, object] | None:
    """The running public call's cache, or `None` outside one."""
    return _CALL_CACHE.get()


def current_policy() -> SearchPolicy:
    """The policy of the running call."""
    return _POLICY.get()


def split_policy_options(
    engine_options: Mapping[str, object] | None,
) -> tuple[SearchPolicy, dict[str, object] | None]:
    """The policy the engine options set, and the engine options without the policy keys.

    Raises:
        TypeError: A switch is not a bool, or a work cap not an int.
        ValueError: A work cap is not positive.
    """
    import operator

    import numpy as np

    if not engine_options:
        return current_policy(), None if engine_options is None else dict(engine_options)
    options = dict(engine_options)
    policy = current_policy()
    for key in sorted(POLICY_ENGINE_OPTIONS & options.keys()):
        value = options.pop(key)
        if key in _POLICY_CAPS:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"engine option {key!r} must be an int")
            try:
                value = operator.index(value)
            except TypeError:
                raise TypeError(f"engine option {key!r} must be an int") from None
            if value <= 0:
                raise ValueError(f"engine option {key!r} must be positive")
        elif type(value) is not bool:
            raise TypeError(f"engine option {key!r} must be a bool")
        policy = replace(policy, **{key: value})
    return policy, options


@contextmanager
def search_policy(policy: SearchPolicy) -> Iterator[None]:
    """Run the enclosed call under `policy`, with a cache of its own (a nested call shares it)."""
    token = _POLICY.set(policy)
    cache = _CALL_CACHE.set({} if _CALL_CACHE.get() is None else _CALL_CACHE.get())
    try:
        yield
    finally:
        _CALL_CACHE.reset(cache)
        _POLICY.reset(token)


def _caps_nothing(value: object, no_cap: object) -> bool:
    """Whether `value` is the setting's value that caps nothing: an exact integer equal to it, NumPy integers included.

    Anything else (another number, a bool, a float, a string) counts as a cap here and is left to the option's own
    validation, which rejects what is not a valid value.
    """
    return _exact_threads(value) == no_cap


def certification_blocking_options(options: Mapping[str, object]) -> list[str]:
    """The settings among `options` that skip the certification attempt (the sampler runs as configured).

    `options` maps option names to the caller's values, `None` for unset;
    `low_weight_params` is read key by key. A setting passed at the value
    that caps nothing (`trials`, `max_vectors`, `stab_target` or
    `memory_guard_rows` at 0, `max_exhaustive_rows` at its default 28, and
    `weightCeiling`, `weightFloor` or `autkitCompleteCombinationLimit` at 0)
    is the same as leaving it unset.
    """
    blocking = sorted(
        name
        for name, value in options.items()
        if name in _CAPPING_OPTIONS and value is not None and not _caps_nothing(value, _CAPPING_OPTIONS[name])
    )
    if options.get("completion_mode") == "off":
        blocking.append("completion_mode='off'")
    params = options.get("low_weight_params")
    if isinstance(params, Mapping):
        capping = sorted(
            key
            for key, value in ((str(k), v) for k, v in params.items())
            if key in _CAPPING_METHOD_PARAMS
            and not (key in _CAPPING_METHOD_PARAMS_NO_CAP and _caps_nothing(value, _CAPPING_METHOD_PARAMS_NO_CAP[key]))
        )
        blocking.extend(f"low_weight_params[{key!r}]" for key in capping)
    return blocking


def certification_first_applies(
    method: object,
    options: Mapping[str, object],
    *,
    rows_supplied: bool,
    policy: SearchPolicy | None = None,
) -> bool:
    """Whether a search with these settings tries to certify its classes before it samples.

    A cap skips the attempt only when the caller left `certify` unset; an explicit `certify=True` keeps it, and
    the budgets and stops of `_CAPPING_OPTIONS` configure the fallback sampler.

    Raises:
        ValueError: An explicit `certify=True` where no attempt can run or count: supplied rows (`vectors`,
            `store_in`), `low_weight_method="none"`, a `low_weight_representation` other than the tripled one
            (the attempt certifies the tripled lift, whose certificate those routes do not carry), or
            `completion_mode="off"` (also `max_exhaustive_rows=0`, which selects it) or a capping method
            parameter, which ask for the sampler's own classes and no certified ones.
    """
    from .._choices import LW_SEARCH_REPRESENTATION_TRIPLED

    resolved = current_policy() if policy is None else policy
    if resolved.certify is False:
        return False
    explicit = resolved.certify is True
    if rows_supplied or method == "none":
        if explicit:
            source = (
                "supplied rows (vectors or store_in) replace" if rows_supplied else "low_weight_method='none' skips"
            )
            raise ValueError(
                "engine_options={'certify': True} asks to certify the classes before sampling, but "
                f"{source} the search, so no certification runs: pass one or the other"
            )
        return False
    if not (method is None or method in _SAMPLERS):
        return False  # "bz" and "count" certify by themselves
    representation = options.get("low_weight_representation")
    if explicit and representation is not None and representation != LW_SEARCH_REPRESENTATION_TRIPLED:
        raise ValueError(
            "engine_options={'certify': True} asks to certify the classes before sampling, which certifies the "
            f"tripled lift; low_weight_representation={representation!r} searches another representation and "
            "carries no such certificate: pass one or the other"
        )
    blocking = certification_blocking_options(options)
    if resolved.certify is None:
        return not blocking
    conflicting = [name for name in blocking if name not in _CAPPING_OPTIONS]
    if _exact_threads(options.get("max_exhaustive_rows")) == 0:
        conflicting.append("max_exhaustive_rows=0 (completion off)")  # an explicit zero selects completion_mode='off'
    if conflicting:
        raise ValueError(
            "engine_options={'certify': True} asks to certify the classes before sampling, which "
            f"{', '.join(conflicting)} rules out: pass one or the other"
        )
    return True


def _exact_threads(value: object) -> int | None:
    """An exact integer thread count (NumPy integers included), else `None` (the sampler's checks decide)."""
    import operator

    import numpy as np

    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        return operator.index(cast(int, value))
    except TypeError:
        return None


# Method parameters the rowspace enumeration reads: the weight bounds restrict its classes, and Stern's
# `autkitCompleteRank` sets the rank it answers at.
_ENUMERATION_METHOD_PARAMS = frozenset({"weightFloor", "weightCeiling", "autkitCompleteRank"})
# Sampler settings the enumeration does not read, each with the value that requests nothing (the default, or no
# cap), as for `_CAPPING_OPTIONS`.
_SAMPLER_SETTINGS: Mapping[str, object] = MappingProxyType(
    {
        "trials": 0,
        "max_vectors": 0,
        "stab_trials": DEFAULT_LOW_WEIGHT_STAB_TRIALS,
        "stab_target": 0,
        "memory_guard_rows": 0,
    }
)


def enumeration_unread_settings(options: Mapping[str, object], *, default_method: str = "random-ge") -> list[str]:
    """The caller's sampler settings among `options` that a search answered by the rowspace enumeration did not read.

    `options` maps option names (`low_weight_method`, the budgets,
    `low_weight_params` and engine options) to the caller's values, `None` for
    unset. A setting at the value that requests nothing (`default_method`,
    the calling function's default sampler, no cap, the default batch) is left out, as is what the enumeration reads:
    the weight bounds, Stern's `autkitCompleteRank`, the class count, seed,
    threads and the cutoff.
    """
    unread: list[str] = []
    method = options.get("low_weight_method")
    if method is not None and method != default_method and method in _SAMPLERS:
        unread.append(f"low_weight_method={method!r}")
    for name, default in _SAMPLER_SETTINGS.items():
        value = options.get(name)
        if value is not None and not _caps_nothing(value, default):
            unread.append(name)
    if options.get("adaptive") is True:
        unread.append("engine_options['adaptive']")
    if options.get("stern_seed_count") is not None:
        unread.append("engine_options['stern_seed_count']")
    params = options.get("low_weight_params")
    if isinstance(params, Mapping):
        unread.extend(
            f"low_weight_params[{key!r}]" for key in sorted(map(str, params)) if key not in _ENUMERATION_METHOD_PARAMS
        )
    return unread


def enumeration_warnings(
    payload: Mapping[str, object], options: Mapping[str, object], *, default_method: str = "random-ge"
) -> list[str]:
    """A warning naming the sampler settings no search read, when the rowspace enumeration answered every search.

    The enumeration answered when the stop is `exhaustive-rowspace`; on a split
    code that is the merged stop, which every component then proved (by the
    enumeration, or by having rank zero). A search the enumeration could not
    finish falls through to the sampler, which reads them.
    """
    if payload.get("low_weight_stop_reason") != "exhaustive-rowspace":
        return []
    unread = enumeration_unread_settings(options, default_method=default_method)
    if not unread:
        return []
    return [
        "the rowspace enumeration answered the low-weight search (rank at most max_exhaustive_rows, default 28), so "
        f"the sampler did not run and these settings were not read: {', '.join(unread)}; pass max_exhaustive_rows=0 "
        "to run the sampler"
    ]


def certification_warnings(
    payload: Mapping[str, object], options: Mapping[str, object], *, default_method: str = "random-ge"
) -> list[str]:
    """A warning naming the sampler settings no search read, when the certification attempt answered the search.

    The attempt answered when the low-weight stop is `certified` (BZ or the
    weight-enumerator count proved the classes; on a split code, every
    component's). The sampler then never ran, so its method, budgets and
    tuning went unread, as under the rowspace enumeration.
    """
    low_weight = payload.get("low_weight")
    stop = payload.get("low_weight_stop_reason") or (
        low_weight.get("low_weight_stop_reason") if isinstance(low_weight, Mapping) else None
    )
    if stop != "certified":
        return []
    unread = enumeration_unread_settings(options, default_method=default_method)
    if not unread:
        return []
    return [
        "the certification attempt answered the low-weight search (raw['bz_first']), so the sampler did not run and "
        f"these settings were not read: {', '.join(unread)}; pass engine_options={{'certify': False}} to run the "
        "sampler"
    ]


def refuse_stopless_sampler(
    method: object,
    params: Mapping[str, object] | None,
    *,
    cutoff_sec: float,
    trials: int,
    stab_trials: int,
    stab_target: int,
    fixed_duration: bool,
    stern_seed_count: int | None = None,
    threads: int | None = None,
    low_weight_class_count: int = 1,
) -> None:
    """Raise `ValueError` at plan time for a random-GE or Stern search that nothing would end.

    A search needs some stop: a timer (`cutoff_sec`, the resolved low-weight
    cutoff, positive under a call deadline), a trial budget, saturation
    (default unless replaced or set to 0), stability batches, a unique count,
    or Stern's stable-codeword or bound stop. The memory guard and row cap
    bound retained rows rather than terminating the search. `fixed_duration`
    runs until its time cutoff, so it requires a timer.
    """
    from ..low_weight._low_weight_common import resolve_saturation_target
    from ..low_weight.stern_ge_low_weight import (
        _keeps_separate_stores,
        is_stern_ge_mode,
        separate_stern_stores,
        stable_cw_implied,
    )

    if cutoff_sec > 0.0:
        return
    values = dict(params or {})
    stern = isinstance(method, str) and is_stern_ge_mode(method)
    if not stern and method not in _SAMPLERS:
        return
    timer = "(timeout_sec or low_weight_timeout_sec)"
    trial_budget = trials > 0
    explicit_saturation = float(cast(float, values.get("saturationTarget", 0.0) or 0.0)) > 0.0
    unique = int(cast(int, values.get("uniqueTarget", 0) or 0)) > 0
    if fixed_duration and not stern and not (trial_budget or explicit_saturation or unique):
        raise ValueError(
            f"random-GE fixed_duration runs until its cutoff or trial budget and has no stopping criterion without "
            f"either {timer}; pass a timer or trials, or leave fixed_duration off so the search stops at saturation"
        )
    stern_separate_no_default_sat = False
    if stern:
        implied_cw = stable_cw_implied(
            values, stab_target=stab_target, low_weight_class_count=int(low_weight_class_count)
        )
        stern_separate_no_default_sat = separate_stern_stores(
            int(stern_seed_count or 0), values, threads=threads
        ) and _keeps_separate_stores(values, stable_cw=implied_cw)
    saturates = (
        resolve_saturation_target(
            values, trial_budget=trial_budget, fixed_duration=bool(fixed_duration or stern_separate_no_default_sat)
        )
        > 0.0
    )
    stability = stab_trials > 0 and (
        stab_target > 0
        or (not stern and values.get("rankAwareExit") is True)
        or (stern and int(low_weight_class_count) == 0 and values.get("rankAwareExit") is True)
    )
    bound = values.get("rigorousSampler") is not None and values.get("boundStop") is True
    counts = int(cast(int, values.get("uniqueTarget", 0) or 0)) > 0
    if trial_budget or saturates or stability or counts or (stern and bound):
        return
    raise ValueError(
        f"{'Stern' if stern else 'random-GE'} search has no stopping criterion: without a timer {timer} it needs a "
        "trial budget, stability, saturation or unique-count stop, and saturationTarget=0 turns the default "
        "saturation stop off"
    )


def refuse_unrunnable_sampler(
    method: object,
    params: Mapping[str, object] | None,
    *,
    threads: object,
    stab_trials: object,
    stern_seed_count: object,
    above_enumeration: bool,
    fixed_duration: bool = False,
    stab_target: object = None,
    low_weight_class_count: object = 1,
) -> None:
    """Raise `ValueError` at plan time for a sampler request the sampler would refuse, in public option names.

    Called on every route when the plan is made, so a request is refused
    whether or not a certification attempt or the rowspace enumeration would
    answer it first. The checks the samplers make only when they search apply
    `above_enumeration` (the rank is above the rowspace enumeration's): a
    request the enumeration answers is not refused. Random-GE's rank-aware
    exit without stability batches is refused at every rank, as the sampler
    does. A sampler with no stop at all is `refuse_stopless_sampler`'s.
    """
    from ..low_weight.stern_ge_low_weight import is_stern_ge_mode, stable_cw_implied, validate_stern_stops

    values = dict(params or {})
    stern = isinstance(method, str) and is_stern_ge_mode(method)
    if not stern and method not in _SAMPLERS:
        return
    if not stern and values.get("rankAwareExit") is True and stab_trials == 0:
        raise ValueError("low_weight_params['rankAwareExit'] needs stability batches: pass a positive stab_trials")
    if not above_enumeration:
        return
    if stern:
        target = _exact_threads(stab_target)
        validate_stern_stops(
            values,
            seed_count=_exact_threads(stern_seed_count),
            threads=_exact_threads(threads),
            stable_cw=stable_cw_implied(
                values,
                stab_target=None if target is None else max(0, target),
                low_weight_class_count=int(_exact_threads(low_weight_class_count) or 0),
            ),
        )
    elif int(cast(int, values.get("uniqueTarget", 0) or 0)) > 0 and not (
        fixed_duration and _exact_threads(threads) == 1 and int(cast(int, values.get("uniqueTargetWeight", 0) or 0)) > 0
    ):
        # Random-GE keeps a live unique count only on the fixed-duration lane with one worker, whose one store
        # holds every row; no automorphism search runs that lane.
        raise ValueError(
            "low_weight_params['uniqueTarget'] on random-GE needs find_low_weight_codewords with "
            "engine_options={'fixed_duration': True}, threads=1 and a positive "
            "low_weight_params['uniqueTargetWeight']"
        )


def refuse_conflicting_settings(
    method: object,
    params: Mapping[str, object] | None,
    *,
    explicit_keys: frozenset[str],
    budget: Mapping[str, object],
    adaptive: bool,
    fixed_duration: bool,
    rank: int | None,
    search_cols: int,
    tb: int = 1,
) -> None:
    """Raise `ValueError` at plan time for explicit settings that would run as other values.

    An explicit setting is never replaced: `stab_trials=0` while a stop checked
    once per stability batch (saturation) is active, `engine_options['adaptive']`
    with an explicit `trials`, `stab_trials` or positive `stab_target` (it sets
    them from the code size), random-GE's `fixed_duration` with an explicit
    positive `stab_target` (it ignores the stability stop), a Stern `window`
    wider than the code hosts, and
    Stern's `autkitCompleteRank` beside a different positive `max_exhaustive_rows`
    (both set the rank the enumeration answers at) each raise, at every rank,
    so the error never depends on what answers the search. `rank` and
    `search_cols` are the rank and searched width of the plan's code; without
    a rank (sparse input not yet reduced) the window is left to Stern's
    adapter, which checks it once the rank is known.
    """
    from ..low_weight._low_weight_common import resolve_saturation_target
    from ..low_weight.stern_ge_low_weight import is_stern_ge_mode, refuse_unhostable_stern_window

    values = dict(params or {})
    stern = isinstance(method, str) and is_stern_ge_mode(method)
    if not stern and method not in _SAMPLERS:
        return
    trials = int(cast(int, budget["trials"]))
    if "stab_trials" in explicit_keys and int(cast(int, budget["stab_trials"])) == 0:
        saturation = resolve_saturation_target(values, trial_budget=trials > 0, fixed_duration=fixed_duration)
        if saturation > 0.0:
            raise ValueError(
                "stab_trials=0 cannot run the saturation stop, which is checked once per stability batch: pass a "
                "positive stab_trials (default 40), or end the search another way (trials, or "
                "low_weight_params={'saturationTarget': 0} with another stop)"
            )
    if adaptive:
        overridden = sorted(key for key in ("trials", "stab_trials") if key in explicit_keys)
        if "stab_target" in explicit_keys and int(cast(int, budget["stab_target"])) > 0:
            overridden.append("stab_target")
        if overridden:
            raise ValueError(
                f"engine_options['adaptive'] sets trials, stab_trials and a positive stab_target from the code size, "
                f"so it cannot run with explicit {', '.join(sorted(overridden))}; pass one or the other"
            )
    if fixed_duration and not stern and "stab_target" in explicit_keys and int(cast(int, budget["stab_target"])) > 0:
        raise ValueError(
            "engine_options['fixed_duration'] runs random-GE to its cutoff or trial budget and ignores the stability "
            f"stop, so it cannot run with an explicit stab_target={int(cast(int, budget['stab_target']))}; pass one "
            "or the other"
        )
    if stern:
        if rank is not None:
            refuse_unhostable_stern_window(values, rank=int(rank), search_cols=int(search_cols), tb=int(tb))
        ceiling = int(cast(int, budget["max_exhaustive_rows"]))
        if "autkitCompleteRank" in values and "max_exhaustive_rows" in explicit_keys and ceiling > 0:
            stern_rank = int(cast(int, values["autkitCompleteRank"] or 0))
            if stern_rank != ceiling:
                raise ValueError(
                    f"max_exhaustive_rows={ceiling} and low_weight_params['autkitCompleteRank']={stern_rank} set "
                    "two different ranks for Stern's enumeration; pass one of them"
                )


__all__ = [
    "refuse_stopless_sampler",
    "BZ_MAX_COMBINATIONS",
    "COUNT_MAX_STATES",
    "POLICY_ENGINE_OPTIONS",
    "SearchPolicy",
    "call_cache",
    "certification_blocking_options",
    "certification_first_applies",
    "certification_warnings",
    "refuse_conflicting_settings",
    "refuse_unrunnable_sampler",
    "current_policy",
    "enumeration_unread_settings",
    "enumeration_warnings",
    "search_policy",
    "split_policy_options",
]
