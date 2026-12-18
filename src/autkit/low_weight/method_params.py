"""Closed parameter schemas for the low-weight methods."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..automorphism._value_contract import _exact_bool, _exact_int, _exact_nonnegative_float
from ._low_weight_common import (
    RANDOM_GE_PARAM_KEYS,
    _canonical_param_map,
    canonical_ge_update,
)
from .finalization import weight_metric_label
from .stern_ge_low_weight import (
    _STERN_BOOLEAN_PARAMS,
    _STERN_NONNEGATIVE_INTEGER_PARAMS,
    _STERN_NONNEGATIVE_REAL_PARAMS,
    _STERN_POSITIVE_INTEGER_PARAMS,
    RIGOROUS_SAMPLERS,
    STERN_LW_MODES,
    STERN_PARAM_KEYS,
)

_RANDOM_GE_LW_MODES = frozenset({"random-ge"})
SATURATION_MIN_HITS_MIN = 1
SATURATION_MIN_HITS_MAX = 255
SATURATION_MIN_HITS_DEFAULT = 6

_RANDOM_GE_NONNEGATIVE_INTEGER_PARAMS = frozenset(
    {
        "autkitCompleteCombinationLimit",
        "autkitCompleteRank",
        "uniqueTarget",
        "uniqueTargetWeight",
    }
)
_RANDOM_GE_BOOLEAN_PARAMS = frozenset({"rankAwareExit", "windowedHits"})


REJECTED_METHOD_PARAMS: dict[str, str] = {
    "iterCount": "iterCount is not a method parameter; pass trials= for the trial budget",
    "memoryGuardRows": "memoryGuardRows is not a method parameter; pass the memory_guard_rows engine option",
    "stabTargetCap": "stabTargetCap is not a method parameter; pass a smaller stab_target= or ccConfirmationBatches",
}
"""Rejected method-parameter names mapped to error messages naming the option to use."""


def _stable_cw_message(value: object) -> str:
    """Return the error message for `stableCw`, naming the option to use."""
    if value is True:
        return "stableCw is not a method parameter; pass stab_target=5 (stable batches) to turn the stability stop on"
    return (
        "stableCw is not a method parameter; to keep the stability stop off, pass stab_target=0 "
        "(rankAwareExit=True can still run it on a zero target)"
    )


def _refuse_rejected_params(params: Mapping[str, Any]) -> None:
    """Raise `ValueError` naming the option to use for any rejected key in `params`."""
    for key in params:
        if key == "stableCw":
            raise ValueError(_stable_cw_message(params[key]))
        if key in REJECTED_METHOD_PARAMS:
            raise ValueError(REJECTED_METHOD_PARAMS[key])


def _normalized_method(method: object) -> str:
    """Normalize an admitted method selector without invoking producer code."""
    if type(method) is not str:
        raise TypeError("low-weight method must be a built-in str")
    return method


def _snapshot_parameter_map(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Own one admitted parameter map before inspecting any key or value.

    Plain dictionaries are copied through the built-in descriptor, bypassing
    subclass overrides. All other mapping implementations are rejected without
    calling their iteration or conversion hooks.
    """
    if params is None:
        return {}
    if type(params) is dict:
        snapshot = dict.copy(params)
    else:
        raise TypeError("method parameters must be a built-in dict")
    for key in dict.keys(snapshot):
        if type(key) is not str:
            raise TypeError("method parameter keys must be built-in str objects")
    return snapshot


def _canonical_stern_channel(params: Mapping[str, Any] | None) -> dict[str, Any]:
    canonical = _canonical_param_map(
        _snapshot_parameter_map(params),
        method="stern",
        allowed_keys=sorted(STERN_PARAM_KEYS),
    )
    output: dict[str, Any] = {}
    for key, value in canonical.items():
        if key in _STERN_POSITIVE_INTEGER_PARAMS:
            output[key] = _exact_int(value, name=key, minimum=1)
        elif key in _STERN_NONNEGATIVE_INTEGER_PARAMS:
            output[key] = _exact_int(value, name=key, minimum=0)
        elif key in _STERN_BOOLEAN_PARAMS:
            output[key] = _exact_bool(value, name=key)
        elif key in _STERN_NONNEGATIVE_REAL_PARAMS:
            output[key] = _exact_nonnegative_float(value, name=key)
        elif key == "saturationMinHits":
            output[key] = _exact_int(value, name=key, minimum=SATURATION_MIN_HITS_MIN, maximum=SATURATION_MIN_HITS_MAX)
        elif key == "weightMetric":
            output[key] = weight_metric_label(value)
        elif key == "geUpdate":
            output[key] = canonical_ge_update(value)
        elif key == "rigorousSampler":
            if type(value) is not str or value not in RIGOROUS_SAMPLERS:
                raise ValueError(f"rigorousSampler must be one of {sorted(RIGOROUS_SAMPLERS)}")
            output[key] = value
        else:  # pragma: no cover - closed keyset makes this defensive only.
            raise RuntimeError(f"no Stern value schema exists for {key!r}")
    for key in ("boundTarget", "boundDataSlack"):
        if key in output and not output[key] < 1.0:
            raise ValueError(f"{key} must be below 1")
    rigorous_only = sorted(
        key
        for key in (
            "rigorousSubset",
            "rigorousWindow",
            "rigorousDeficiencyCap",
            "boundTarget",
            "boundStop",
            "boundDataSlack",
        )
        if key in output
    )
    if rigorous_only and "rigorousSampler" not in output:
        raise ValueError(f"{', '.join(rigorous_only)} need rigorousSampler")
    if output.get("boundStop") and output.get("boundTarget", 0.01) <= 0.0:
        raise ValueError("boundStop needs a positive boundTarget")
    floor = output.get("weightFloor")
    ceiling = output.get("weightCeiling")
    if floor is not None and ceiling is not None and 0 < ceiling < floor:
        raise ValueError("weightFloor must be less than or equal to weightCeiling")
    return output


def _canonical_random_ge_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Canonicalize and strictly type-check random-GE's closed parameter map."""
    canonical = _canonical_param_map(
        _snapshot_parameter_map(params),
        method="random-GE parameter",
        allowed_keys=sorted(RANDOM_GE_PARAM_KEYS),
    )
    output: dict[str, Any] = {}
    for key, value in canonical.items():
        if key in _RANDOM_GE_NONNEGATIVE_INTEGER_PARAMS:
            output[key] = _exact_int(value, name=key, minimum=0)
        elif key == "saturationTarget":
            output[key] = _exact_nonnegative_float(value, name=key)
        elif key == "saturationMinHits":
            output[key] = _exact_int(value, name=key, minimum=SATURATION_MIN_HITS_MIN, maximum=SATURATION_MIN_HITS_MAX)
        elif key in _RANDOM_GE_BOOLEAN_PARAMS:
            output[key] = _exact_bool(value, name=key)
        elif key == "pairScan":
            if value == "auto":
                output[key] = "auto"
            elif type(value) is bool:
                output[key] = value
            else:
                raise ValueError("pairScan must be 'auto', True, or False")
        elif key == "geUpdate":
            output[key] = canonical_ge_update(value)
        else:  # pragma: no cover - closed keyset makes this defensive only.
            raise ValueError(f"no random-GE value schema exists for {key!r}")
    return output


def validate_method_params(method: object, params: Mapping[str, Any] | None) -> None:
    """Validate camelCase keys and values against the method schema.

    Args:
        method: "stern" or "random-ge".
        params: Built-in dictionary of exactly spelled camelCase parameters, or
            None. Other mapping types are refused without iteration hooks.
            Cutoff and stability controls are separate keyword arguments.

    Raises:
        TypeError: A container or key has the wrong type.
        ValueError: A key or value is outside the schema.
    """
    canonicalize_method_params(method, params)


def canonicalize_method_params(method: object, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a validated, typed copy of method parameters.

    Args:
        method: "stern" or "random-ge".
        params: Built-in parameter dictionary, or None.

    Returns:
        A new dictionary, empty for None.

    Raises:
        ValueError: A key, value or method is outside the schema.
    """
    normalized_method = _normalized_method(method)
    if type(params) is dict:
        _refuse_rejected_params(params)
    if normalized_method in STERN_LW_MODES:
        if params is None:
            return {}
        return _canonical_stern_channel(params)
    if normalized_method in _RANDOM_GE_LW_MODES:
        if params is None:
            return {}
        return _canonical_random_ge_params(params)
    raise ValueError(f"no method-parameter schema exists for low-weight method {method!r}")


def select_method_params(
    method: object,
    *,
    stern_params: Mapping[str, Any] | None = None,
    random_ge_params: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None:
    """Select the validated parameter channel for a method.

    Args:
        method: Low-weight method selector.
        stern_params: Stern parameter channel.
        random_ge_params: Random-GE parameter channel.

    Returns:
        The selected mapping, unchanged and uncopied, or None for external or
        unknown methods. Callers validate every configured channel before this
        selection; only the chosen channel steers the run.
    """
    normalized_method = _normalized_method(method)
    if normalized_method in STERN_LW_MODES:
        return stern_params
    if normalized_method in _RANDOM_GE_LW_MODES:
        return random_ge_params
    return None


__all__ = [
    "canonicalize_method_params",
    "select_method_params",
    "validate_method_params",
]
