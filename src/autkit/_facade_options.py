"""Validate and forward facade options for each backend route.

Unset optional controls use engine defaults.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

# The parameters of `find_code_automorphisms` (an `engine_options` key may not repeat one).
FACADE_OPTIONS = frozenset(
    {
        "code",
        "kind",
        "backend",
        "exact",
        "low_weight_method",
        "low_weight_representation",
        "search_encoding",
        "trials",
        "max_vectors",
        "stab_trials",
        "stab_target",
        "max_exhaustive_rows",
        "completion_mode",
        "low_weight_timeout_sec",
        "low_weight_class_count",
        "low_weight_params",
        "vectors",
        "store_in",
        "store_out",
        "seed",
        "threads",
        "timeout_sec",
        "max_generators",
        "tmp_dir",
        "embedding",
        "profile",
        "diagnostics",
        "decompose",
        "engine_options",
    }
)


def _set_options(opts: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in opts.items() if value is not None}


def _lane_options(opts: dict[str, Any], supported: frozenset[str], lane: str) -> dict[str, Any]:
    """Select supported options for a backend route.

    The facade owns the deadline and forwards timeout_sec=None.
    Unsupported set options raise ValueError.
    """
    chosen = _set_options(opts)
    unsupported = sorted(name for name in chosen if name not in supported)
    if unsupported:
        raise ValueError(
            f"option(s) {', '.join(unsupported)} not supported for kind/backend {lane!r}; "
            f"supported options: {', '.join(sorted(supported))}"
        )
    if "timeout_sec" in supported:
        chosen["timeout_sec"] = None
    return chosen


def _add_engine_options(
    kwargs: dict[str, Any], engine_options: Mapping[str, object] | None, engine: Callable[..., Any]
) -> None:
    """Forward validated engine_options as keyword arguments.

    Facade-option collisions and unsupported keys raise ValueError.
    """
    if not engine_options:
        return
    facade = FACADE_OPTIONS - {"engine_options"}
    collisions = sorted(set(engine_options).intersection(set(kwargs) | facade))
    if collisions:
        raise ValueError(f"engine_options key(s) {collisions} name facade options; pass them as facade arguments")
    allowed = _engine_keyword_options(engine, kwargs)
    unknown = sorted(set(engine_options) - allowed)
    if unknown:
        raise ValueError(
            f"engine_options key(s) {unknown} are not supported by {engine.__name__}; "
            f"choose from: {', '.join(sorted(allowed))}"
        )
    kwargs.update(engine_options)


# Engine parameters that carry the code itself; the route passes them.
_ENGINE_CODE_PARAMETERS = frozenset({"matrix", "symplectic_rows", "stabilizers", "hx", "hz", "lx", "lz"})


def _engine_keyword_options(engine: Callable[..., Any], fixed: Iterable[str] = ()) -> frozenset[str]:
    """The `engine_options` keys a keyword-forwarding route accepts for `engine`.

    Every keyword parameter of `engine` that is neither a facade option, a
    code argument, a private parameter nor one of the `fixed` keys the route
    sets itself.
    """
    excluded = FACADE_OPTIONS | _ENGINE_CODE_PARAMETERS | set(fixed)
    return frozenset(
        name for name in inspect.signature(engine).parameters if not name.startswith("_") and name not in excluded
    )


def _low_weight_vocabulary_norm(name: str, value: str | None, choices: tuple[str, ...]) -> str | None:
    """Validate an optional policy token before backend selection.

    None retains the engine default.
    """
    if value is None:
        return None
    key = str(value)
    if key not in choices:
        raise ValueError(f"unknown {name} {value!r}; choose one of: {', '.join(choices)}")
    return key


def _reject_store(lane: str, store_in: str | Path | None, store_out: str | Path | None) -> None:
    """Validate store support for the selected backend route.

    Embedded searches raise ValueError for store options.
    """
    if store_in is not None or store_out is not None:
        raise ValueError(
            f"store_in/store_out are not supported on the {lane} lane; its engine has no "
            "codeword store. Remove them, or use a classical, css or qpcm lane."
        )


_BACKENDS: dict[str, tuple[str, ...]] = {
    "classical": ("desauto", "traces", "nauty"),
    "css": ("desauto", "traces", "nauty"),
    "qpcm": ("desauto", "traces", "nauty"),
    "embedded": ("desauto", "traces", "nauty"),
}


def _resolve_backend(kind: str, backend: object) -> str:
    """The backend name for `kind`, checked at a public entry point."""
    key = str(backend)
    choices = _BACKENDS[kind]
    if key not in choices:
        raise ValueError(f"backend={backend!r} is not available for kind={kind!r}; choose one of: {', '.join(choices)}")
    return key


# The graph backends: one support graph, searched by nauty Traces or by dense nauty.
_NAUTY_MODES: dict[str, str] = {"traces": "traces", "nauty": "dense"}


_SEARCH = frozenset(
    {
        "low_weight_method",
        "trials",
        "max_vectors",
        "stab_trials",
        "stab_target",
        "max_exhaustive_rows",
        "low_weight_timeout_sec",
        "low_weight_class_count",
        "low_weight_params",
    }
)


_CLASSICAL_DESAUTO = _SEARCH | {
    "completion_mode",
    "vectors",
    "timeout_sec",
    "max_generators",
    "profile",
    "diagnostics",
    "decompose",
}


_CLASSICAL_GRAPH = _SEARCH | {"vectors", "timeout_sec", "max_generators", "profile", "decompose"}


_QPCM_DESAUTO = _SEARCH | {
    "low_weight_representation",
    "search_encoding",
    "vectors",
    "timeout_sec",
    "profile",
    "decompose",
}


_QPCM_GRAPH = _SEARCH | {"search_encoding", "vectors", "timeout_sec", "profile", "decompose"}


# The embedded route forwards the search controls to every search it runs.
_EMBEDDED = _SEARCH | {"timeout_sec"}


def _path_text(path: str | os.PathLike[str] | None) -> str | None:
    """A path argument as text; `None` stays `None`."""
    return None if path is None else os.fspath(path)


def _seed_option(seed: object) -> int:
    """The facade's `seed`: an exact integer in the unsigned 64-bit range (no truncation of floats or bools)."""
    from .automorphism.binary_code_helpers import _nonnegative_index

    value = _nonnegative_index(seed, name="seed")
    if value > (1 << 64) - 1:
        raise ValueError("seed must fit in an unsigned 64-bit integer")
    return value


def _threads_option(threads: object) -> int:
    """The facade's `threads` in the shared spelling: an exact integer `>= -1` (`0` auto, `-1` every thread)."""
    from .runtime._thread_budget import _thread_count_control

    return _thread_count_control(threads)


def _decompose_option(decompose: object) -> bool | None:
    """The engines' `decompose` for the facade's option: `True` (split the code when it splits) or `None` (never)."""
    if type(decompose) is not bool:
        raise ValueError("decompose must be a boolean (exact built-in bool required)")
    return True if decompose else None


# The settings with which a `decompose=True` call searches the whole code: the split takes no supplied rows or
# stores, and the options below apply to the whole code.
# Engine options that name the whole code: a split search would ignore them.
_WHOLE_CODE_ENGINE_OPTIONS = ("desauto_known_subgroup_cols", "dump_vectors_path", "include_check_nodes")


def _default_decompose_applies(
    opts: dict[str, Any], *, store_in: object, store_out: object, engine_options: Mapping[str, object] | None
) -> bool:
    """Whether a `decompose=True` call may split: no supplied rows, stores or whole-code options.

    An explicit Stern `window` is one: it is sized to the code it searches, which a component may not host.
    """
    engine = engine_options or {}
    params = opts.get("low_weight_params")
    return not (
        opts.get("vectors") is not None
        or (isinstance(params, Mapping) and "window" in params)
        or store_in is not None
        or store_out is not None
        or any(engine.get(name) is not None for name in _WHOLE_CODE_ENGINE_OPTIONS)
        or opts.get("low_weight_representation") not in (None, "tripled")
    )


def _resolve_facade_low_weight_method(opts: dict[str, Any], *, rows_supplied: bool) -> str | None:
    """Apply the shared no-search rule once and store the resolved method.

    `None` stays `None` (engine default) unless rows are supplied, in which
    case the method resolves to `"none"`. Search controls set together with
    `"none"` raise.
    """
    from .automorphism.plan import reject_no_search_options
    from .automorphism.search_options import _resolve_supplied_rows_method

    requested = opts.get("low_weight_method")
    if requested is None and not rows_supplied:
        return None
    method = _resolve_supplied_rows_method(
        requested,
        opts.get("low_weight_representation"),
        rows_supplied=rows_supplied,
    )
    reject_no_search_options(method, opts)
    opts["low_weight_method"] = method
    return method


def _qpcm_kwargs(
    opts: dict[str, Any],
    backend: str,
    seed: int,
    threads: int,
    tmp_dir: str | None,
    store_in: str | None,
    store_out: str | None,
) -> dict[str, Any]:
    """Keyword arguments of the QPCM route engines (same names as the facade)."""
    chosen = _lane_options(opts, _QPCM_DESAUTO if backend == "desauto" else _QPCM_GRAPH, f"css/qpcm:{backend}")
    kwargs: dict[str, Any] = {"seed": seed, "threads": threads, "tmp_dir": tmp_dir, **chosen}
    if store_in is not None:
        kwargs["store_in"] = store_in
    if store_out is not None:
        kwargs["store_out"] = store_out
    return kwargs
