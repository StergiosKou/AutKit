"""Public functions for automorphism and gate searches.

Search results use the schema in docs/guide.md.
"""

from __future__ import annotations

import functools
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, cast

import numpy as np

if TYPE_CHECKING:
    from .quantum.dem_matrices import DemIsomorphismBudget, PreparedDemMatrix
    from .quantum.embedded_codes import EmbeddingSpec

from ._code_spec import (
    CodeSpec,
    _code_block,
    _required_matrix,
    _required_symplectic_rows,
    _resolve_code_input,
    _stabilizer_rowspace_sha256,
    _stabilizer_signs_sha256,
    _with_logical_basis,
)
from ._defaults import API_VERSION, DEFAULT_SEED, DEFAULT_TRACES_MIN_COLUMNS, DEFAULT_TRACES_MIN_N
from ._facade_options import (
    FACADE_OPTIONS,
    _engine_keyword_options,
    _resolve_backend,
    _CLASSICAL_DESAUTO,
    _CLASSICAL_GRAPH,
    _EMBEDDED,
    _NAUTY_MODES,
    _add_engine_options,
    _decompose_option,
    _default_decompose_applies,
    _lane_options,
    _low_weight_vocabulary_norm,
    _path_text,
    _qpcm_kwargs,
    _reject_store,
    _resolve_facade_low_weight_method,
    _seed_option,
    _threads_option,
)
from .automorphism._value_contract import _exact_bool, normalize_json_value
from .automorphism.result import SearchCertificate, SearchOutcome
from .automorphism.result_normalization import _normalized_automorphism_model, _set_group_scope
from .logical.automorphisms import (
    _GATE_ROW_FIELDS,
    _QPCM_ACTION,
    _accept_automorphisms,
    _add_digest,
    _search_qpcm_group,
)
from .logical.gates import (
    _GROUP_FAMILIES,
    _combined_gate_outcome,
    _gate_family_outcome,
    _GateOptions,
    _GateStage,
    _resolve_families,
    _reusable_family,
    _run_gate_families,
    _validate_gate_search_options,
)
from .matrix_io import _resolve_binary_matrix_input, _resolve_code_matrix
from .automorphism.storage import publication_boundary
from .runtime._thread_budget import _resolve_forwarded_threads
from .automorphism.sampler_side import sampler_side
from .automorphism.search_options import reject_bz_unsupported_options
from .automorphism.search_policy import (
    certification_blocking_options,
    certification_first_applies,
    certification_warnings,
    enumeration_warnings,
    search_policy,
    split_policy_options,
)
from .low_weight.bz_low_weight import bz_first
from .runtime.deadline import DeadlineExceeded, call_deadline, own_deadline, remaining_sec, timeout_payload
from .automorphism.native_runtime import check_helpers_before_timer
from .types import (
    CodeInput,
    CodeKind,
    CompletionMode,
    DemPreservation,
    Diagnostics,
    ExactBackend,
    ExportFormat,
    GateFamily,
    IsomorphismAction,
    IsomorphismKind,
    LowWeightMethod,
    LowWeightRepresentation,
    MatrixInput,
    Permutation,
    SearchEncoding,
)


def _public_result_envelope(
    *,
    outcome: SearchOutcome,
    kind: str,
    method: str,
    code: dict[str, Any],
    engine: dict[str, Any],
    resolved: dict[str, Any],
    automorphisms: dict[str, Any] | None,
    certificate: SearchCertificate | None,
    store: dict[str, Any],
    artifacts_dir: str | None,
    warnings: Sequence[Any],
    raw_payload: dict[str, Any],
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the single owned public result envelope in two bounded walks."""
    normalized_automorphisms = None if automorphisms is None else dict.copy(automorphisms)
    if normalized_automorphisms is not None:
        if "certificate" in normalized_automorphisms:
            raise ValueError(
                "result automorphisms must not embed a certificate; pass a typed SearchCertificate through certificate="
            )
        if certificate is not None:
            normalized_automorphisms["certificate"] = certificate.to_dict()

    interpreted = {
        "status": outcome.value,
        "api_version": API_VERSION,
        "kind": kind,
        "method": method,
        "code": code,
        "engine": engine,
        "resolved": resolved,
        "automorphisms": normalized_automorphisms,
        "store": store,
        "artifacts_dir": artifacts_dir,
        "warnings": list.copy(warnings) if type(warnings) is list else list(warnings),
        **(extras or {}),
    }
    public_json = cast("dict[str, Any]", normalize_json_value(interpreted))
    public_json["raw"] = normalize_json_value(raw_payload)
    return public_json


def _public_search_result(
    *,
    kind: str,
    method: str,
    code: dict[str, Any],
    engine: dict[str, Any],
    resolved: dict[str, Any],
    payload: dict[str, Any],
    raw_payload: dict[str, Any] | None = None,
    store: dict[str, Any],
    artifacts_dir: str | None,
    warnings: Sequence[Any],
) -> dict[str, Any]:
    normalized = _normalized_automorphism_model(payload)
    raw = payload if raw_payload is None else raw_payload
    return _public_result_envelope(
        outcome=normalized.outcome,
        kind=kind,
        method=method,
        code=code,
        engine=engine,
        resolved=resolved,
        automorphisms=normalized.values,
        certificate=normalized.certificate,
        store=store,
        artifacts_dir=artifacts_dir,
        warnings=warnings,
        # `automorphisms["generators"]` is the one generator list.
        raw_payload={key: value for key, value in raw.items() if key != "generators"},
    )


# Raw engine fields that state a group order, removed when `exact=True` withholds the group.
_RAW_ORDER_KEYS = (
    "order",
    "orders",
    "desauto_backend_reported_order",
    "order_from_returned_generators",
    "generated_subgroup_order",
    "graph_order_raw",
)
# Raw validation blocks of the graph lane, and the order fields removed from them.
_RAW_ORDER_BLOCKS = ("variable_order_validation", "qpcm_order_validation")
_RAW_BLOCK_ORDER_KEYS = ("order", "raw_order")
_JOIN_RECORDS = ("seed_join", "saturated_classes_join")
_JOIN_ORDER_KEYS = ("search_order", "seed_order", "rows_order", "stabilizer_order", "joined_order")


def _resolved_choices_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the engine's resolved metric/layout/transport, where present."""

    def pick(*keys: str) -> Any:
        for key in keys:
            value = payload.get(key)
            if value not in (None, ""):
                return value
        return None

    out = {
        "resolved_low_weight_method": pick("low_weight_method"),
        "weight_metric": pick("tb_weight_count_metric"),
        "layout": pick("tb"),
        "low_weight_transport": pick("low_weight_result_transport"),
        "completion_exact": payload.get("completion_exact"),
    }
    return {key: value for key, value in out.items() if value is not None}


def _automorphism_action(kind: str, n: int, payload: dict[str, Any]) -> dict[str, Any]:
    """Describe the coordinate action represented by one public result."""
    kind_key = str(kind)
    if kind_key == "embedded":
        from .automorphism.certification import EMBEDDED_ACTIONS

        generators = payload.get("generators") or []
        generator_action = payload.get("embedded", {}).get("generator_action", "embedded-qubits")
        name = EMBEDDED_ACTIONS.get(str(generator_action), EMBEDDED_ACTIONS["embedded-qubits"])[0]
        return {"action": name, "action_degree": len(generators[0]) if generators else None}
    if kind_key in {"css", "qpcm"}:
        from .automorphism.certification import quantum_search_action

        action, degree = quantum_search_action(payload, int(n))
        return {"action": action, "action_degree": degree}
    return {"action": "coordinate-permutation", "action_degree": int(n)}


def _callable_path(fn: object) -> str:
    module = getattr(fn, "__module__", "?")
    name = getattr(fn, "__name__", type(fn).__name__)
    return f"{module}:{name}"


# --------------------------------------------------------------------------
# find_code_automorphisms
# --------------------------------------------------------------------------


def _withhold_unproven_group(block: dict[str, Any], *, search_encoding: str | None) -> bool:
    """`exact=True`: withhold every order and generator field unless the requested group is proved whole.

    The requested group is the full code group, or for `search_encoding="two_block"` and `"qubit_permutation"` the
    restricted group their certificate proves whole (`complete-two-block-group`, `complete-qubit-permutation-group`):
    `certifies_whole_group` rechecks the scope's proof obligations directly.
    The withheld order and backend orders stay only in the diagnostic fields `exact_withheld_order` and
    `exact_withheld_orders`. Returns whether the group was withheld.
    """
    from .automorphism.result import certifies_whole_group

    certificate = block.get("certificate")
    if isinstance(certificate, dict) and certifies_whole_group(certificate, search_encoding=search_encoding):
        return False
    if block.get("order") is not None:
        block["exact_withheld_order"] = block["order"]
    if block.get("orders"):
        block["exact_withheld_orders"] = dict(block["orders"])
    block.update(order=None, order_int=None, orders={}, order_scopes={}, orders_consistent=None)
    block["generators"] = []
    block["generator_count"] = 0
    block["exact"] = False
    return True


def _withhold_unproven_result_group(result: dict[str, Any], *, search_encoding: str | None) -> None:
    """`exact=True` on a built result: withhold its group unless certified whole, raw order fields included.

    Every outcome of a call goes through this one rule: a finished search, a
    deadline during publication and a cut search alike.
    """
    block = result.get("automorphisms")
    if not isinstance(block, dict) or not _withhold_unproven_group(block, search_encoding=search_encoding):
        return
    raw = result.get("raw")
    if not isinstance(raw, dict):
        return
    for key in _RAW_ORDER_KEYS:
        raw.pop(key, None)
    raw.pop("timeout_group", None)
    for name in _RAW_ORDER_BLOCKS:
        if isinstance(raw.get(name), dict):
            raw[name] = {k: v for k, v in raw[name].items() if k not in _RAW_BLOCK_ORDER_KEYS}
    for name in _JOIN_RECORDS:
        if isinstance(raw.get(name), dict):
            for key in _JOIN_ORDER_KEYS:
                raw[name].pop(key, None)


def _resolved_vectors(vectors: MatrixInput | None) -> MatrixInput | None:
    """Supplied `vectors` given as inline text or a file path, read once so every lane gets the matrix."""
    if isinstance(vectors, (str, os.PathLike)):
        return _resolve_binary_matrix_input(vectors)
    return vectors


def _graph_route_supports_engine_options(resolved_kind: str, engine_options: Mapping[str, object]) -> bool:
    """Whether every key in `engine_options` is accepted by the graph route for `resolved_kind`."""
    if resolved_kind == "classical":
        from .automorphism.search_options import GRAPH_ENGINE_OPTIONS

        allowed = GRAPH_ENGINE_OPTIONS | {"memory_budget_mb"}
    elif resolved_kind in {"css", "qpcm"}:
        from .quantum.pauli_tableau import run_qpcm_automorphism_graph_native

        allowed = _engine_keyword_options(run_qpcm_automorphism_graph_native, fixed=("nauty_mode",))
    else:
        return False
    return set(engine_options).issubset(allowed)


def _select_default_backend(
    spec: CodeSpec,
    *,
    search_encoding: str | None,
    low_weight_representation: str | None,
    completion_mode: str | None,
    diagnostics: str | None,
    vectors: object | None,
    store_in: object | None,
    engine_options: Mapping[str, object] | None,
) -> str:
    """Select the exact backend when `backend` is omitted (`None`).

    - `search_encoding="qubit_permutation"` needs column colours -> `"traces"`.
    - Wide classical/CSS/QPCM presentations (`n >= DEFAULT_TRACES_MIN_N` and
      effective search columns `>= DEFAULT_TRACES_MIN_COLUMNS`) -> `"traces"`,
      unless a Desauto-specific option or explicit `vectors`/`store_in` feed is set.
    - Otherwise -> `"desauto"`.
    """
    if search_encoding == "qubit_permutation":
        return "traces"
    resolved_kind = spec.kind_resolved
    if resolved_kind not in {"classical", "css", "qpcm"}:
        return "desauto"
    if (
        low_weight_representation is not None
        or completion_mode is not None
        or diagnostics is not None
        or search_encoding == "classical_block_permutation"
        or vectors is not None
        or store_in is not None
    ):
        return "desauto"
    n = int(spec.n)
    cols = n if resolved_kind == "classical" else (2 * n if search_encoding == "two_block" else 3 * n)
    if n < DEFAULT_TRACES_MIN_N or cols < DEFAULT_TRACES_MIN_COLUMNS:
        return "desauto"
    if engine_options and not _graph_route_supports_engine_options(resolved_kind, engine_options):
        return "desauto"
    return "traces"


# Scopes in which the returned generators provably generate the whole group of the requested action.
_CERTIFIED_SCOPES = frozenset({"full-code-group", "complete-two-block-group", "complete-qubit-permutation-group"})
_P = ParamSpec("_P")


def _with_certified_flag(func: Callable[_P, dict[str, Any]]) -> Callable[_P, dict[str, Any]]:
    """Add `automorphisms["certified"]`: True when the returned group is proved to be the whole group."""

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> dict[str, Any]:
        result = func(*args, **kwargs)
        block = result.get("automorphisms")
        if isinstance(block, dict):
            block["certified"] = block.get("group_scope") in _CERTIFIED_SCOPES
        return result

    return wrapper


@_with_certified_flag
def find_code_automorphisms(
    code: CodeInput,
    *,
    kind: CodeKind = "auto",
    backend: ExactBackend | None = None,
    exact: bool = False,
    low_weight_method: LowWeightMethod | None = None,
    low_weight_representation: LowWeightRepresentation | None = None,
    search_encoding: SearchEncoding | None = None,
    trials: int | None = None,
    max_vectors: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_exhaustive_rows: int | None = None,
    completion_mode: CompletionMode | None = None,
    low_weight_timeout_sec: float | None = None,
    low_weight_class_count: int | None = None,
    low_weight_params: Mapping[str, object] | None = None,
    vectors: MatrixInput | None = None,
    store_in: str | Path | None = None,
    store_out: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    timeout_sec: float | None = None,
    max_generators: int | None = None,
    tmp_dir: str | os.PathLike[str] | None = None,
    embedding: EmbeddingSpec | None = None,
    profile: bool | None = None,
    diagnostics: Diagnostics | None = None,
    decompose: bool = True,
    engine_options: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Find the automorphism group of a classical or stabilizer code.

    Low-weight or certified codewords feed an exact permutation or graph solver.
    See `docs/guide.md` for search policies and the full result schema.

    Args:
        code: Binary matrix (requires explicit `kind`), CSS dict or `(HX, HZ)`
            tuple, stabilizer dict, `load_code` dict or corpus path.
        kind: Code model (`"classical"`, `"css"`, `"qpcm"`, `"embedded"`, or
            `"auto"` to infer from structured input).
        backend: Exact solver (`"desauto"`, `"traces"` or `"nauty"`). `None`
            selects `"traces"` for `search_encoding="qubit_permutation"` and wide
            codes, and `"desauto"` otherwise.
        exact: When `True`, withhold `order` and `generators` unless the group
            is certified complete for the requested action.
        low_weight_method: `"random-ge"`, `"stern"`, `"bz"`, `"count"` or
            `"none"`. `None` uses `"none"` when `vectors` or `store_in` is given
            and `"random-ge"` (with automatic certification first) otherwise.
        low_weight_representation: Quantum Desauto search representation:
            `"tripled"` (default when `None`), `"symplectic"`, `"css-split"` or `"lc-css-split"`.
        search_encoding: Quantum symmetry action: `"qpcm"` (default when `None`,
            phase-free local Cliffords and qubit permutations on `3n` columns),
            `"two_block"` (qubit permutations and X/Z swaps on `2n` columns), or
            `"qubit_permutation"` (`"traces"`/`"nauty"` only).
        trials: Sampler evaluation budget; `None` runs until saturation or cutoff.
        max_vectors: Soft retained-row cap (`None` is unbounded; Stern keeps whole classes).
        stab_trials: Evaluations per stability batch (`None` uses the method default).
        stab_target: Consecutive stable batches to stop (`None` or `0` disables stability stopping).
        max_exhaustive_rows: Maximum rank answered by exact rowspace enumeration
            instead of sampling (`None` defaults to `28`; `0` always samples).
        completion_mode: Classical Desauto class-completion policy:
            `"auto-small"` (default when `None`), `"off"` or `"required"`.
        low_weight_timeout_sec: Low-weight search cutoff in seconds; `None` uses
            half of `timeout_sec` (or no cutoff when `timeout_sec` is unset).
        low_weight_class_count: Lightest weight classes to retain; `None` or `0`
            retains the lightest classes spanning the code.
        low_weight_params: Method-specific tuning keys (see `docs/low_weight_params.md`).
        vectors: Invariant rows (`n`, `2n` or `3n` columns) used instead of a search.
        store_in: Codeword store (`.cw.npz`) used instead of a search.
        store_out: Destination `.cw.npz` path for the invariant rows fed to the solver.
        seed: Random seed for stochastic search stages.
        threads: Worker thread limit; `0` uses available CPUs and `-1` uses all hardware threads.
        timeout_sec: Whole-call deadline in seconds; `None` or `0` is unbounded.
        max_generators: Maximum generators returned on classical routes (`None` returns all).
        tmp_dir: Scratch directory; `None` uses the system temporary directory.
        embedding: `EmbeddingSpec` for `kind="embedded"`; `None` uses `EmbeddingSpec.all_weight_2(n)`.
        profile: When `True`, record peak RSS and detailed stage timings in `raw`.
        diagnostics: Classical Desauto payload detail (`"summary"` by default, `"minimal"` or `"full"`).
        decompose: When `True` (default), solve direct-sum components separately
            unless supplied rows, stores or whole-code options apply.
        engine_options: Route-specific backend options and certification policy
            keys (`certify`, `bz_max_combinations`, `count_max_states`, `bz_reuse`,
            `css_bz`, `count_certificate`, `orbit_bz`, `orbit_closure`).

    Returns:
        Result dictionary:
        - status: `"ok"`, `"partial"`, `"timeout"`, `"failed"` or `"not-applicable"`.
        - automorphisms: `order` (decimal string), `order_int`, `certified`
          (`True` when `generators` provably generate the full group, making
          `order` exact), `generators` (zero-based image arrays where coordinate
          `c` maps to `g[c]`), `generator_count` and `group_scope` (detailed scope label).
        - warnings: List of call warnings (such as a low-weight cutoff).
        - code: Code dimensions (`n`, `k`), `input_kind`, `source` and stabilizer hashes.
        - raw: Engine timings and backend diagnostics.

    Raises:
        ValueError: An input or option is invalid for the selected code model or backend.

    Example:
        >>> import autkit
        >>> result = autkit.find_code_automorphisms(([[1, 1, 1, 1]], [[1, 1, 1, 1]]), kind="css")
        >>> print(result["automorphisms"]["order"], result["automorphisms"]["certified"])
        144 True
    """
    from .low_weight._low_weight_common import LOW_WEIGHT_COMPLETION_MODES
    from .low_weight.finalization import LOW_WEIGHT_DIAGNOSTICS_LEVELS

    # `timeout_sec` is one deadline from input resolution to the built
    # result; stores are published only after its final check.
    # The policy engine options set the whole call; the engines never see them.
    policy, engine_options = split_policy_options(engine_options)
    if engine_options:
        collisions = sorted(set(engine_options) & (FACADE_OPTIONS - {"engine_options"}))
        if collisions:
            raise ValueError(f"engine_options key(s) {collisions} name facade options; pass them as facade arguments")
    # A search tries certification first unless the caller capped the sampler or opted out.
    controls = {
        "threads": threads,
        "trials": trials,
        "max_vectors": max_vectors,
        "stab_trials": stab_trials,
        "stab_target": stab_target,
        "max_exhaustive_rows": max_exhaustive_rows,
        "completion_mode": completion_mode,
        "low_weight_params": low_weight_params,
        **dict(engine_options or {}),
    }
    # The sampler settings a search answered by the rowspace enumeration did not read are named in a warning.
    sampler_settings = {**controls, "low_weight_method": low_weight_method}
    with (
        own_deadline(timeout_sec) as own,
        publication_boundary() as publications,
        search_policy(policy),
        bz_first(
            certification_first_applies(
                low_weight_method,
                {**controls, "low_weight_representation": low_weight_representation},
                rows_supplied=vectors is not None or store_in is not None,
                policy=policy,
            )
        ),
    ):
        resolved_backend_for_timeout = str(
            backend or ("traces" if search_encoding == "qubit_permutation" else "desauto")
        )
        try:
            # Validate seed, threads and exact consistently across routes.
            seed = _seed_option(seed)
            _threads_option(threads)
            exact = _exact_bool(exact, name="exact")
            spec = _resolve_code_input(code, kind=kind)
            resolved_kind = spec.kind_resolved
            if embedding is not None and resolved_kind != "embedded":
                raise ValueError("embedding is only used by kind='embedded'")
            if backend is None:
                backend = cast(
                    "ExactBackend",
                    _select_default_backend(
                        spec,
                        search_encoding=search_encoding,
                        low_weight_representation=low_weight_representation,
                        completion_mode=completion_mode,
                        diagnostics=diagnostics,
                        vectors=vectors,
                        store_in=store_in,
                        engine_options=engine_options,
                    ),
                )
            resolved_backend_for_timeout = str(backend)
            backend_resolved = _resolve_backend(resolved_kind, backend)
            # The helpers this call can launch under its timer are checked once per binary, charged to the timer:
            # graph_aut on every backend, since the defining-row group (orbit-reduced BZ, the seed join, the count's
            # closure) runs on it.
            check_helpers_before_timer(
                timeout_sec,
                ("graph_aut",)
                if backend_resolved in ("traces", "nauty")
                else ("automorphisms", "desauto", "graph_aut"),
                engine_options=dict(engine_options or {}),
                tmp_dir=tmp_dir,
            )
            if vectors is not None and store_in is not None:
                raise ValueError("vectors and store_in are alternative row sources; pass one of them")
            vectors = _resolved_vectors(vectors)

            opts = {
                "low_weight_method": low_weight_method,
                "low_weight_representation": low_weight_representation,
                "search_encoding": _low_weight_vocabulary_norm(
                    "search_encoding", search_encoding, ("qpcm", "two_block", "qubit_permutation")
                ),
                "trials": trials,
                "max_vectors": max_vectors,
                "stab_trials": stab_trials,
                "stab_target": stab_target,
                "max_exhaustive_rows": max_exhaustive_rows,
                "completion_mode": _low_weight_vocabulary_norm(
                    "completion_mode", completion_mode, LOW_WEIGHT_COMPLETION_MODES
                ),
                "low_weight_timeout_sec": low_weight_timeout_sec,
                "low_weight_class_count": low_weight_class_count,
                "low_weight_params": low_weight_params,
                "vectors": vectors,
                "timeout_sec": timeout_sec,
                "max_generators": max_generators,
                "profile": profile,
                "diagnostics": _low_weight_vocabulary_norm("diagnostics", diagnostics, LOW_WEIGHT_DIAGNOSTICS_LEVELS),
                "decompose": _decompose_option(decompose),
            }
            if opts["search_encoding"] == "qubit_permutation" and backend_resolved == "desauto":
                # The X and Z columns stay apart by colour in the support graph; Leon has no column colours.
                raise ValueError(
                    "search_encoding='qubit_permutation' needs column colours, so it runs on Traces (its default "
                    "backend) or nauty; backend='desauto' cannot keep a qubit's X and Z columns apart"
                )
            resolved_low_weight_method = _resolve_facade_low_weight_method(
                opts, rows_supplied=vectors is not None or store_in is not None
            )
            reject_bz_unsupported_options(opts["low_weight_method"], {**opts, **dict(engine_options or {})})
            if opts["decompose"] and (
                resolved_kind == "embedded"
                or not _default_decompose_applies(
                    opts, store_in=store_in, store_out=store_out, engine_options=engine_options
                )
            ):
                opts["decompose"] = None  # supplied rows, stores and whole-code options search the whole code
            store_in_str = None if store_in is None else str(store_in)
            store_out_str = None if store_out is None else str(store_out)
            dispatchers: dict[str, Any] = {
                "classical": _auto_classical,
                "css": _auto_quantum,
                "qpcm": _auto_quantum,
                "embedded": _auto_embedded,
            }
            zero_feed_note: dict[str, Any] | None = None
            dual_search_note: dict[str, Any] | None = None
            spec_for_engine = spec
            # Supplied rows and stores keep the code's own rows; so does an option that reads them.
            dual_free = (
                resolved_kind == "classical"
                and vectors is None
                and store_in is None
                and store_out is None
                and opts.get("low_weight_method") != "none"
                and _dual_side_free(opts, engine_options)
            )
            if (
                backend_resolved == "desauto"
                and vectors is not None
                and resolved_kind in {"classical", "css", "qpcm"}
                and not bool((engine_options or {}).get("supplied_rows_stabilizer"))
                and (engine_options or {}).get("desauto_mode", "code") == "code"
            ):
                spec_for_engine, zero_feed_note = _expand_zero_feed(spec, opts, persist=store_out is not None)
                if zero_feed_note is not None and zero_feed_note.get("route") == "exhaustive-enumeration":
                    resolved_low_weight_method = None
            elif dual_free:
                spec_for_engine, dual_search_note = _dual_search_feed(
                    spec, opts, threads=threads, engine_options=engine_options
                )
            # The default sampler, run as the call's defaults configure it, takes the side it projects cheaper.
            with sampler_side(
                dual_free and opts.get("low_weight_method") is None and not certification_blocking_options(controls)
            ):
                engine, payload, engine_name, engine_kwargs, extra = dispatchers[resolved_kind](
                    spec_for_engine,
                    backend=backend_resolved,
                    exact=bool(exact),
                    opts=opts,
                    seed=seed,
                    threads=threads,
                    tmp_dir=tmp_dir,
                    store_in=store_in_str,
                    store_out=store_out_str,
                    embedding=embedding,
                    engine_options=engine_options,
                )
            n_coordinates = spec.n
            payload = payload if isinstance(payload, dict) else {}
            if zero_feed_note is not None:
                payload["zero_feed_expansion"] = zero_feed_note
            given_dual = bool(dual_search_note and dual_search_note.get("applied"))
            dual_search_note = _with_sampler_side(dual_search_note, payload.pop("sampler_side", None), spec)
            if dual_search_note is not None:
                # Whichever policy chose it, `code` names the side searched.
                dual_search_note["code"] = "dual" if dual_search_note["applied"] else "code"
                payload["dual_code_search"] = dual_search_note
            _label_component_sides(payload, given_dual=given_dual)

            def publish(payload: dict[str, Any]) -> dict[str, Any]:
                if str(payload.get("status", "")).lower() == "timeout":
                    # A lane that reports its timer in its payload: the call returns the group it has.
                    _with_timeout_group(payload, _call_timeout_group(), max_generators=max_generators)
                    payload["message"] = _timeout_message(timeout_sec, payload.get("message"))
                warnings = [
                    *extra.get("warnings", []),
                    *_direct_sum_warnings(payload),
                    *enumeration_warnings(payload, sampler_settings),
                    *certification_warnings(payload, sampler_settings),
                    *_cut_search_warnings(payload),
                ]
                result = _public_search_result(
                    kind=resolved_kind,
                    method=backend_resolved,
                    code=_code_block(spec),
                    engine={
                        "name": engine_name,
                        "callable": _callable_path(engine),
                        # The engine runs under the call deadline, reported as its timeout.
                        "options": (
                            {**engine_kwargs, "timeout_sec": timeout_sec}
                            if "timeout_sec" in engine_kwargs
                            else engine_kwargs
                        ),
                    },
                    resolved={
                        "timeout_sec": timeout_sec,
                        "requested_backend": str(backend),
                        "resolved_kind": resolved_kind,
                        "resolved_backend": engine_name,
                        "exact": bool(exact),
                        **_automorphism_action(resolved_kind, n_coordinates, payload),
                        **_resolved_choices_from_payload(payload),
                    },
                    payload=payload,
                    raw_payload=extra.get("raw_payload"),
                    store={"path": store_out_str, "reused_existing": store_in_str is not None},
                    artifacts_dir=extra.get("artifacts_dir"),
                    warnings=warnings,
                )
                block = result.get("automorphisms")
                if isinstance(block, dict):
                    from .automorphism.certification import restrict_quantum_scope

                    restrict_quantum_scope(block, kind=resolved_kind, payload=payload, n=n_coordinates)
                    if resolved_kind == "embedded":
                        from .automorphism.certification import restrict_embedded_scope

                        restrict_embedded_scope(block, payload=payload)
                    if exact:
                        _withhold_unproven_result_group(result, search_encoding=search_encoding)
                    _set_group_scope(block, search_encoding=cast("str | None", opts["search_encoding"]))
                    if payload.get("graph_supplied_rows_stabilizer") is True and block.get("group_scope") is not None:
                        # Stabilizer of the supplied rows, which need not preserve the code.
                        block["group_scope"] = "supplied-rows-stabilizer"
                _certify_isomorphism_classes(result)
                if resolved_low_weight_method is not None:
                    result["resolved"]["resolved_low_weight_method"] = resolved_low_weight_method
                _add_digest(result)
                return result

            result = publish(payload)
            if result.get("status") == "ok":
                try:
                    remaining_sec()
                except DeadlineExceeded as exc:
                    if not own:
                        raise  # the enclosing caller owns the deadline
                    timed_out = _with_timeout_group(
                        timeout_payload(str(exc), timeout_sec),
                        _searched_group(payload) or _call_timeout_group(),
                        max_generators=max_generators,
                    )
                    if "direct_sum" in payload:
                        timed_out["direct_sum"] = payload["direct_sum"]
                    return publish(timed_out)  # held stores are aborted
            publications.commit()
            return result
        except DeadlineExceeded as exc:
            if not own:
                raise  # the enclosing caller owns the deadline
            result = _timeout_result(
                kind=str(kind),
                backend=resolved_backend_for_timeout,
                message=str(exc),
                timeout_sec=timeout_sec,
                group=exc.evidence.get("timeout_group") or _call_timeout_group(),
                max_generators=max_generators,
            )
            result["raw"].update(exc.evidence)
            if exact is True:
                # The same rule as a published result: a group not certified whole is withheld.
                _withhold_unproven_result_group(result, search_encoding=search_encoding)
                _set_group_scope(result["automorphisms"])
            return result


def _certify_isomorphism_classes(result: dict[str, Any]) -> None:
    """Mark the direct-sum orbits as isomorphism classes exactly when the full code group is certified.

    The orbits come from the returned generators; truncated generators or
    any other uncertified result leaves them classes of the group found.
    """
    raw = result.get("raw")
    report = raw.get("direct_sum") if isinstance(raw, dict) else None
    if not isinstance(report, dict) or "isomorphism_classes_certified" not in report:
        return
    block = result.get("automorphisms")
    certificate = block.get("certificate") if isinstance(block, dict) else None
    report["isomorphism_classes_certified"] = (
        isinstance(certificate, dict) and certificate.get("full_code_automorphism_certified") is True
    )


def _direct_sum_warnings(payload: dict[str, Any]) -> list[str]:
    """One warning when the code splits into several nontrivial components that were searched together.

    That happens with `decompose=False`, supplied rows, stores or whole-code options.
    """
    block = payload.get("direct_sum")
    if not isinstance(block, dict) or block.get("requested") is True:
        return []
    nontrivial = int(block.get("nontrivial_count") or 0)
    if nontrivial <= 1:
        return []
    return [
        f"code is a direct sum of {nontrivial} components, searched together; decompose=True (the default) "
        "searches them separately when no supplied rows, stores or whole-code options apply"
    ]


def _cut_search_warnings(payload: dict[str, Any]) -> list[str]:
    """One warning when the search cutoff ended the low-weight search of a call that then returned a group.

    The exact stage solved incomplete classes, so the returned group is a
    verified lower bound; certified groups and call-level timeouts emit none.
    """
    if payload.get("status") != "ok" or payload.get("complete_code_automorphism_result") is True:
        return []
    blocks = [block for block in (payload, payload.get("low_weight")) if isinstance(block, dict)]
    search = next((block for block in blocks if block.get("low_weight_stop_reason") is not None), None)
    if search is None or search.get("low_weight_stop_reason") != "timeout" or payload.get("order") is None:
        return []
    state = ""
    estimate, target = search.get("incomplete_estimate"), search.get("saturation_target")
    if isinstance(estimate, (int, float)) and isinstance(target, (int, float)) and estimate >= 0 and target > 0:
        short = search.get("low_weight_rows_below_min_hits")
        state = f" (one-more statistic {estimate:.3g} against a target of {target:g}"
        state += f", {int(short)} rows short of the minimum hits)" if isinstance(short, int) else ")"
    return [
        "the low-weight search ended at its cutoff (low_weight_timeout_sec, or half of the time timeout_sec left) "
        f"before its classes saturated{state}: the group returned is the largest one verified from the rows found, "
        "a lower bound that complete classes can enlarge; raise low_weight_timeout_sec or threads, or pass neither "
        "low_weight_timeout_sec nor timeout_sec, to let the search reach its stop"
    ]


def _call_timeout_group() -> dict[str, Any] | None:
    """The verified group a cut call returns (`seed_join.ensure_timeout_seed`), if it fits in the time left."""
    from .automorphism.seed_join import ensure_timeout_seed

    return ensure_timeout_seed()


def _searched_group(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The group a finished engine payload names, when its generators are validated and their order exact.

    A list cut to max_generators names the order of every generator the search found (`generators_found_order`).
    """
    cut = payload.get("generators_truncated") is True
    order = (
        payload.get("generators_found_order")
        if cut
        else payload.get("order")
        if payload.get("returned_generator_order_exact") is True
        else None
    )
    if payload.get("validated_result") is not True or order is None or not isinstance(payload.get("generators"), list):
        return None
    group: dict[str, Any] = {"generators": payload["generators"], "order": str(order), "source": "search"}
    if cut:
        group.update(generators_truncated=True, generators_found=payload.get("generators_found"))
    return group


def _timeout_message(timeout_sec: float | None, detail: object = None) -> str:
    """The message of a timed-out call: the timer it reached, what it returns, and the engine's own words."""
    text = (
        f"timeout_sec={float(timeout_sec or 0.0):g} was reached before the search finished; the result holds the "
        "verified group found so far (scope uncertified), if any; pass a longer timeout_sec, or timeout_sec=None, "
        "to finish"
    )
    return f"{text} ({detail})" if isinstance(detail, str) and detail else text


def _with_timeout_group(payload: dict[str, Any], group: Any, *, max_generators: int | None = None) -> dict[str, Any]:
    """A `status="timeout"` payload naming `group` (verified generators and their order), uncertified.

    The group is a lower bound: the call stopped before it could certify one,
    so it is never scoped `full-code-group`. Without a group the payload is
    returned unchanged (no group). Its generators are cut to `max_generators`
    as a search's are, and a list cut before (`generators_truncated`) stays
    marked so: the order is that of every generator found.
    """
    from .automorphism.certification import _cap_returned_generators, _mark_cut_generators

    if not isinstance(group, dict) or not group.get("generators") or payload.get("order") is not None:
        return payload  # no group, or only the identity: no verified symmetry is known
    generators = [list(map(int, g)) for g in group["generators"]]
    payload.update(
        order=str(group["order"]),
        generators=generators,
        generator_count=len(generators),
        validated_result=True,
        generators_preserve_original_code=True,
        returned_generator_order_exact=True,
        generator_capture_complete=True,
        generators_truncated=False,
        complete_code_automorphism_result=False,
        order_basis=f"timeout-{group.get('source', 'seed')}",
        order_lower_bound_only=True,
    )
    if group.get("generators_truncated") is True:
        found = group.get("generators_found")
        _mark_cut_generators(payload, found=None if found is None else int(found))
    payload.setdefault("low_weight_stop_reason", "timeout")
    return _cap_returned_generators(payload, -1 if max_generators is None else max_generators)


def _timeout_result(
    *,
    kind: str,
    backend: str,
    message: str,
    timeout_sec: float | None,
    group: Any = None,
    max_generators: int | None = None,
) -> dict[str, Any]:
    """The public result of a call whose deadline passed before it could build its own result.

    `group` is the verified group the call had when its deadline passed (the
    defining-row seed, `seed_join.timeout_seed`): it is returned
    uncertified, never as the full code group; without one the group is unset.
    """
    payload = _with_timeout_group(
        timeout_payload(_timeout_message(timeout_sec, message), timeout_sec), group, max_generators=max_generators
    )
    result = _public_search_result(
        kind=kind,
        method=backend,
        code={},
        engine={"name": backend, "callable": None, "options": {}},
        resolved={"requested_backend": backend, "resolved_kind": kind, "resolved_backend": backend},
        payload=payload,
        store={"path": None, "reused_existing": False},
        artifacts_dir=None,
        warnings=[],
    )
    _set_group_scope(result["automorphisms"])
    return result


# Largest rowspace dimension the zero-vector request enumerates in full: the
# whole rowspace becomes Desauto's invariant feed, so this is far below the
# completion kernel's ceiling.
_ZERO_FEED_MAX_RANK = 16
_ZERO_FEED_MAX_BITS = 1 << 26


def _expand_zero_feed(spec: CodeSpec, opts: dict[str, Any], *, persist: bool) -> tuple[CodeSpec, dict[str, Any] | None]:
    """Select the zero-feed route from the guide's no-search policy.

    Update opts in place and return (engine_spec, disclosure), or (spec, None)
    when the request needs no expansion. persist keeps rows in the source code.
    """
    from ._linalg.gf2_rref import gf2_rref_basis
    from .automorphism.binary_code_helpers import enumerate_binary_codewords
    from .quantum.css_code import gf2_kernel_basis
    from .low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK

    vectors = np.asarray(opts.get("vectors"))
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        return spec, None
    if spec.kind_resolved == "classical":
        matrix = _required_matrix(spec, lane="classical")
    else:
        matrix = _required_symplectic_rows(spec, lane="css/qpcm")
    if vectors.shape[1] != int(matrix.shape[1]) or np.any(vectors):
        return spec, None
    basis, _ = gf2_rref_basis(matrix)
    rank, width = int(basis.shape[0]), int(matrix.shape[1])
    if rank == 0:
        return spec, None
    choice, chosen = "code", basis
    if spec.kind_resolved == "classical" and not persist and width - rank < rank:
        dual = gf2_kernel_basis(matrix, width=width)
        if dual.shape[0] > 0:
            choice, chosen = "dual", dual
    dim = int(chosen.shape[0])
    engine_spec = spec if choice == "code" else replace(spec, matrix=chosen.astype(np.uint8))
    if dim <= _ZERO_FEED_MAX_RANK and (1 << dim) * width <= _ZERO_FEED_MAX_BITS:
        opts["vectors"] = enumerate_binary_codewords(chosen)[1:]
        return engine_spec, {"applied": True, "code": choice, "dimension": dim, "rows": int(opts["vectors"].shape[0])}
    if dim <= EXHAUSTIVE_MAX_RANK:
        opts["vectors"] = None
        opts["low_weight_method"] = None
        return engine_spec, {"applied": True, "code": choice, "dimension": dim, "route": "exhaustive-enumeration"}
    return spec, {"applied": False, "reason": f"dimension {dim} > {EXHAUSTIVE_MAX_RANK}", "rank": rank}


# Engine options that tune effort, resources or reporting of the code's own
# group. Any other option reads the defining rows (check or support nodes, a
# row dump) or depends on them, so the dual would answer a different question.
_DUAL_NEUTRAL_ENGINE_OPTIONS = frozenset(
    {
        "memory_budget_mb",
        "worker_thread_budget",
        "memory_guard_rows",
        "bitslice64",
        "bitslice_min_cols",
        "adaptive_weight_trials",
        "exhaustive_lazy_unpack",
        "heuristic_merge_reserve",
        "adaptive",
        "stern_seed_count",
        "fixed_duration",
        "ge_merge",
        "desauto_mode",
        "desauto_base_size",
        "desauto_strong_gens",
        "desauto_reduce_threshold",
        "desauto_max_word_length",
        "graph_aut_path",
        "capture_generators",
        "validate_generators",
    }
)


def _dual_side_free(opts: Mapping[str, Any], engine_options: Mapping[str, object] | None) -> bool:
    """Whether a classical search may run on the dual code: no option of the call reads the code's own rows.

    The code and its dual share their coordinate group but not their rows, so
    `completion_mode="off"` and an engine option outside
    `_DUAL_NEUTRAL_ENGINE_OPTIONS` keep the code.
    """
    return opts.get("completion_mode") != "off" and all(
        key in _DUAL_NEUTRAL_ENGINE_OPTIONS for key in engine_options or {}
    )


def _sampler_record(side: Mapping[str, Any], *, given_dual: bool) -> dict[str, Any]:
    """An engine's record of where its sampler ran, with its sides named `code` and `dual` of the call's code.

    The engine names what it was given and the dual of that; `given_dual`
    says the engine was given the dual.
    """
    labels = {"given": "dual" if given_dual else "code", "dual": "code" if given_dual else "dual"}
    return {
        "side": labels[str(side["side"])],
        "reason": side["reason"],
        "rounds": side["rounds"],
        "readings": {labels[name]: reading for name, reading in dict(side["readings"]).items()},
        "probe_sec": side["probe_sec"],
        **({"error": side["error"]} if "error" in side else {}),
    }


def _label_component_sides(payload: dict[str, Any], *, given_dual: bool) -> None:
    """Name the sides of each direct-sum component's sampler record as the call's (`_sampler_record`).

    A code searched by its components lets each component's sampler choose
    between that component and its dual; the report of each component class
    keeps the record as `sampler_side`.
    """
    report = payload.get("direct_sum")
    classes = report.get("isomorphism_classes") if isinstance(report, dict) else None
    for entry in classes if isinstance(classes, list) else []:
        if isinstance(entry, dict) and isinstance(entry.get("sampler_side"), dict):
            entry["sampler_side"] = _sampler_record(entry["sampler_side"], given_dual=given_dual)


def _with_sampler_side(note: dict[str, Any] | None, side: object, spec: CodeSpec) -> dict[str, Any] | None:
    """The `dual_code_search` record with the sampler's own choice of side (`sampler_side`).

    `note` is the record of the side the engine was given (`_dual_search_feed`),
    `None` for the code; `side` is the engine's record of where its sampler
    ran, on what it was given or on the dual of that. The result says
    whether the dual was searched (`applied`) and keeps the sampler's record
    under `sampler` (`_sampler_record`).
    """
    if not isinstance(side, dict):
        return note
    record = _sampler_record(side, given_dual=bool(note and note.get("applied")))
    if note is None:
        from ._linalg.gf2_rref import gf2_rank

        rank = gf2_rank(_required_matrix(spec, lane="classical"))
        note = {"code_dimension": rank, "dual_dimension": spec.n - rank}
    return {**note, "applied": record["side"] == "dual", "sampler": record}


def _dual_search_feed(
    spec: CodeSpec, opts: dict[str, Any], *, threads: int, engine_options: Mapping[str, object] | None
) -> tuple[CodeSpec, dict[str, Any] | None]:
    """Select the classical feed under the guide's smaller-dual policy.

    The caller checked that the call may search the dual (`_dual_side_free`).
    A BZ search, requested or tried first, takes the code or its dual by probe
    (`select_bz_code`) within the low-weight allowance, which the probes are
    charged to. Return the selected CodeSpec and disclosure, or (spec, None)
    when unchanged.
    """
    from ._linalg.gf2_rref import gf2_rank
    from .low_weight._low_weight_common import EXHAUSTIVE_MAX_RANK, effective_low_weight_timeout
    from .automorphism.binary_code_helpers import _nonnegative_finite_real
    from .low_weight.bz_low_weight import (
        BZ_FIRST_SHARE,
        BZ_LW_MODE,
        bz_first_enabled,
        bz_first_rank_applies,
        note_bz_probe_time,
        select_bz_code,
    )
    from .automorphism.native_runtime import _validate_worker_thread_budget
    from .runtime.deadline import default_low_weight_timeout
    from .quantum.css_code import gf2_kernel_basis
    from .low_weight.weight_count import COUNT_LW_MODE

    threshold = opts.get("max_exhaustive_rows")
    threshold = EXHAUSTIVE_MAX_RANK if threshold is None else int(threshold)
    matrix = _required_matrix(spec, lane="classical")
    method = opts.get("low_weight_method")
    if method == BZ_LW_MODE or (
        method in (None, "random-ge", "stern")
        and bz_first_enabled()
        and bz_first_rank_applies(gf2_rank(matrix), threshold)
    ):
        explicit = opts.get("low_weight_timeout_sec")
        allowance = (
            default_low_weight_timeout()
            if explicit is None
            else _nonnegative_finite_real(explicit, name="low_weight_timeout_sec")
        )
        # Automatic probes take half of the BZ-first share, which the attempt
        # shares with them; the search that follows keeps the rest.
        probe_sec = effective_low_weight_timeout(allowance if allowance > 0.0 else default_low_weight_timeout())
        if method != BZ_LW_MODE:
            probe_sec *= BZ_FIRST_SHARE / 2.0
        memory = (engine_options or {}).get("memory_budget_mb", 0)
        ceiling = _validate_worker_thread_budget(
            threads, cast("int | None", (engine_options or {}).get("worker_thread_budget"))
        )
        class_count = opts.get("low_weight_class_count")
        chosen, bz_note = select_bz_code(
            matrix,
            class_count=0 if class_count is None else int(class_count),
            threads=threads if ceiling is None else ceiling,
            memory_budget_mb=int(cast(int, memory) or 0),
            timeout_sec=probe_sec,
        )
        note_bz_probe_time(float(cast(float, bz_note["probe_sec"])))
        if allowance > 0.0:
            opts["low_weight_timeout_sec"] = max(allowance - float(cast(float, bz_note["probe_sec"])), 1e-3)
        return (replace(spec, matrix=chosen.astype(np.uint8)) if bz_note["applied"] else spec), bz_note
    if method == COUNT_LW_MODE:
        # The count walks the smaller side; on the dual itself it collects
        # complete classes instead of recovering counts by MacWilliams.
        from .automorphism.binary_code_helpers import memory_budget_bytes
        from .low_weight.bz_low_weight import dual_admission_bytes, reduction_admission_bytes

        # The dual is built here, before the count's own admission: admit it under the same budget first.
        memory_mb = int(cast(int, (engine_options or {}).get("memory_budget_mb", 0)) or 0)
        budget = memory_budget_bytes(memory_mb)
        width = int(matrix.shape[1])
        if reduction_admission_bytes(int(matrix.shape[0]), width) > budget or dual_admission_bytes(width) > budget:
            return spec, None
        rank = gf2_rank(matrix)
        dual_rank = width - rank
        if not 0 < dual_rank < rank:
            return spec, None
        dual = gf2_kernel_basis(matrix, width=width)
        note = {"applied": True, "code_dimension": rank, "dual_dimension": dual_rank, "method": COUNT_LW_MODE}
        return replace(spec, matrix=dual.astype(np.uint8)), note
    rows, width = int(matrix.shape[0]), int(matrix.shape[1])
    if width - rows > threshold or width >= 2 * rows:
        return spec, None
    rank = gf2_rank(matrix)
    dual_rank = width - rank
    if not 0 < dual_rank < rank or dual_rank > threshold:
        return spec, None
    dual = gf2_kernel_basis(matrix, width=width)
    note = {"applied": True, "code_dimension": rank, "dual_dimension": dual_rank}
    return replace(spec, matrix=dual.astype(np.uint8)), note


_DispatchResult = tuple[
    Callable[..., Any],
    dict[str, Any],
    str,
    dict[str, Any],
    dict[str, Any],
]


def _auto_classical(
    spec: CodeSpec,
    *,
    backend: str,
    opts: dict[str, Any],
    seed: int,
    threads: int,
    tmp_dir: str | None,
    store_in: str | None,
    store_out: str | None,
    engine_options: dict[str, Any] | None,
    **_: Any,
) -> _DispatchResult:
    from .automorphism.automorphism_finder import find_automorphisms

    graph = backend != "desauto"
    engine: Callable[..., Any]
    if graph:
        from ._finder.graph import find_graph_automorphisms

        engine = find_graph_automorphisms
    else:
        engine = find_automorphisms
    tuning = dict(engine_options or {})
    kwargs: dict[str, Any] = {
        "seed": seed,
        "threads": threads,
        "tmp_dir": tmp_dir,
        "store_in": store_in,
        "store_out": store_out,
        **_lane_options(opts, _CLASSICAL_GRAPH if graph else _CLASSICAL_DESAUTO, f"classical:{backend}"),
    }
    if graph:
        kwargs["nauty_mode"] = _NAUTY_MODES[backend]
    # `memory_budget_mb` is an engine parameter; the rest are engine tuning keys.
    if "memory_budget_mb" in tuning:
        kwargs["memory_budget_mb"] = tuning.pop("memory_budget_mb")
    kwargs["engine_options"] = tuning or None
    matrix = _required_matrix(spec, lane="classical")
    remaining_sec()  # no engine starts after the deadline
    payload = engine(matrix, **kwargs)
    reported = {key: value for key, value in kwargs.items() if key != "vectors"}
    return engine, payload, backend, reported, {}


def _auto_quantum(
    spec: CodeSpec,
    *,
    backend: str,
    opts: dict[str, Any],
    seed: int,
    threads: int,
    tmp_dir: str | None,
    store_in: str | None,
    store_out: str | None,
    engine_options: dict[str, Any] | None,
    **_: Any,
) -> _DispatchResult:
    from .quantum.pauli_tableau import run_qpcm_automorphism_graph_native, run_qpcm_automorphism_native

    kwargs = _qpcm_kwargs(opts, backend, seed, threads, tmp_dir, store_in, store_out)
    engine: Callable[..., Any]
    if backend == "desauto":
        engine = run_qpcm_automorphism_native
    else:
        engine = run_qpcm_automorphism_graph_native
        kwargs["nauty_mode"] = _NAUTY_MODES[backend]
        # The graph route reads the call deadline itself.
        kwargs.pop("timeout_sec", None)
    _add_engine_options(kwargs, engine_options, engine)
    remaining_sec()  # no engine starts after the deadline
    perms, order, payload = engine(spec.s_symp, **kwargs)
    payload = dict(payload)
    payload.setdefault("order", order)
    reported = {key: value for key, value in kwargs.items() if key != "vectors"}
    return engine, payload, backend, reported, {}


def _auto_embedded(
    spec: CodeSpec,
    *,
    backend: str,
    opts: dict[str, Any],
    seed: int,
    threads: int,
    tmp_dir: str | None,
    store_in: str | None,
    store_out: str | None,
    embedding: EmbeddingSpec | None,
    engine_options: dict[str, Any] | None,
    **_: Any,
) -> _DispatchResult:
    """The automorphism group of the embedded code (`find_embedded_automorphisms`)."""
    from .quantum.embedded_automorphisms import find_embedded_automorphisms
    from .quantum.embedded_codes import EmbeddingSpec

    if embedding is None:
        embedding = EmbeddingSpec.all_weight_2(int(spec.n))
    elif not isinstance(embedding, EmbeddingSpec):
        raise TypeError("embedding must be an EmbeddingSpec")
    _reject_store("embedded", store_in, store_out)
    search = _lane_options(opts, _EMBEDDED, "embedded")
    del search["timeout_sec"]  # the call deadline bounds every search
    kwargs: dict[str, Any] = {
        "embedding": embedding,
        "backend": backend,
        "seed": seed,
        "threads": threads,
        "tmp_dir": tmp_dir,
        **search,
    }
    _add_engine_options(kwargs, engine_options, find_embedded_automorphisms)
    code = (
        {"stabilizers": spec.s_symp}
        if spec.SX is None
        else {"hx": spec.SX, "hz": spec.SZ, "lx": spec.LX, "lz": spec.LZ}
    )
    remaining_sec()  # no engine starts after the deadline
    # The engine runs under the call deadline, which reports a passed deadline as the timeout result.
    result = find_embedded_automorphisms(cast(Any, code), timeout_sec=None, **kwargs)
    reported = {**kwargs, "embedding": {"name": embedding.name, "semantic_hash": embedding.semantic_hash}}
    return find_embedded_automorphisms, _embedded_payload(result), "embedded", reported, {}


def _embedded_payload(result: Any) -> dict[str, Any]:
    """The public payload of an `EmbeddedAutomorphismResult`: its group and the proof fields it earns.

    The guide defines the action and completeness policy; the structured result
    owns the separate embedded and source-descent evidence.
    """
    from .automorphism.result import EMBEDDED_CERTIFIED_SEARCHES_SCOPE

    certified = result.status == "ok" and result.group_scope == "full-code-group"
    local_clifford = result.method == "embedded_local_clifford_group"
    generators = result.embedded_generators or result.vertex_generators
    rows = [np.asarray(g, dtype=np.int64).tolist() for g in generators]
    # The local-Clifford group acts on the tripled QPCM, whose qubit blocks
    # the embedded-code search keeps; the permutation groups act on qubits.
    blocks: dict[str, Any] = (
        {"tb": 3, "block_constraint_applied": True, "block_constraint_verified": result.status == "ok"}
        if local_clifford
        else {"tb": 1, "block_constraint_applied": False}
    )
    return {
        "status": result.status,
        "order": result.embedded_order,
        "generators": rows,
        "generator_count": len(rows),
        "generators_truncated": False,
        "returned_generator_order_exact": result.status == "ok",
        "exact_backend": result.status == "ok",
        "validated_result": result.status == "ok",
        "complete_code_automorphism_result": certified,
        "invariant_rows_complete": certified,
        "invariant_rows_span_input_rank": certified,
        "invariant_metric": "block-support" if local_clifford else "hamming",
        "invariant_rows_scope": EMBEDDED_CERTIFIED_SEARCHES_SCOPE if certified else "embedded-feed-subgroup",
        **blocks,
        "message": result.lower_bound_reason,
        "embedded": {
            "method": result.method,
            "underlying_method": result.underlying_method,
            "degree": result.degree,
            "n_embedded": result.n_embedded,
            "extra_qubits": result.extra_qubits,
            "generator_action": (
                "embedded-local-clifford"
                if result.method == "embedded_local_clifford_group"
                else "embedded-qubits"
                if result.embedded_generators
                else "all-pairs-vertices"
            ),
            "embedding": result.embedding,
            "group_scope": result.group_scope,
            "is_exact_for_scope": result.is_exact_for_scope,
            "lower_bound_reason": result.lower_bound_reason,
            "original_order": result.original_order,
            "original_order_exact": result.original_order_exact,
            "original_scope": result.original_scope,
            "original_generators": [np.asarray(g, dtype=np.int64).tolist() for g in result.original_generators],
            "feed_completeness": result.feed_completeness,
            "search_configuration": result.search_configuration,
            "validation": result.validation,
        },
    }


# --------------------------------------------------------------------------
# find_code_gates
# --------------------------------------------------------------------------


@_with_certified_flag
def find_code_gates(
    code: CodeInput,
    *,
    families: GateFamily | Sequence[GateFamily] = "auto",
    levels: Sequence[int] | None = None,
    derive_involutions: bool = True,
    include_diagnostics: bool = False,
    family_orders: bool = True,
    automorphisms: Mapping[str, Any] | MatrixInput | str | os.PathLike[str] | None = None,
    kind: CodeKind = "auto",
    out_dir: str | Path | None = None,
    export_formats: Sequence[ExportFormat] | None = None,
    strict: bool = False,
    low_weight_method: LowWeightMethod | None = None,
    low_weight_representation: LowWeightRepresentation | None = None,
    trials: int | None = None,
    max_vectors: int | None = None,
    stab_trials: int | None = None,
    stab_target: int | None = None,
    max_exhaustive_rows: int | None = None,
    low_weight_timeout_sec: float | None = None,
    low_weight_class_count: int | None = None,
    low_weight_params: Mapping[str, object] | None = None,
    vectors: MatrixInput | None = None,
    store_in: str | Path | None = None,
    store_out: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    tmp_dir: str | os.PathLike[str] | None = None,
    timeout_sec: float | None = None,
    decompose: bool = True,
    engine_options: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Find the logical gates of a stabilizer code, family by family.

    `swap-transversal`, `transversal-clifford` and `fold` share one tripled-QPCM
    automorphism search; CSS codes also support `diagonal`, `two-block-cx` and
    `depth-one`. Each returned `physical_ops` begins with the Pauli correction
    preserving signed stabilizers so `logical_ops` is sign-exact.

    Args:
        code: CSS or symplectic code input accepted by `find_code_automorphisms`.
        families: Family name or sequence; `"auto"` runs `swap-transversal`,
            `fold`, `transversal-clifford` (plus `diagonal` on CSS), and `"all"`
            adds `two-block-cx` on CSS. The exact `depth-one` search runs only
            when named.
        levels: Clifford-hierarchy levels (`>= 1`) for `diagonal` and `depth-one`;
            `None` defaults to `(1, 2, 3)`.
        derive_involutions: Search fold layers over involution conjugacy classes;
            `False` checks only involutive generator permutations.
        include_diagnostics: When `True`, include per-family counters and `engine_payload`.
        family_orders: When `True` (default), compute logical group orders for
            `transversal-clifford` and `fold`.
        automorphisms: Prior `find_code_automorphisms`/`find_code_gates` result
            to reuse, or external `3n` permutations / `.pkl` cycles (validated as uncertified).
        kind: `"auto"`, `"css"` or `"qpcm"` (raw symplectic matrices require `"qpcm"`).
        out_dir: Directory under which `gates/` exports are written (`None` writes no files).
        export_formats: Formats written to `out_dir` (`"json"`, `"txt"`, `"qasm"`,
            `"stim"`, `"pkl"`); `None` writes `("json", "txt", "qasm", "stim")`.
        strict: When `True`, re-raise the first family failure instead of recording it in `errors`.
        low_weight_method: Shared automorphism-stage search method (`None` selects `"random-ge"`).
        low_weight_representation: Shared quantum search representation (`None` selects `"tripled"`).
        trials: Shared sampler evaluation budget (`None` stops at saturation or cutoff).
        max_vectors: Shared soft retained-row cap (`None` is unbounded).
        stab_trials: Evaluations per stability batch (`None` uses the method default).
        stab_target: Consecutive stable batches to stop (`None` or `0` disables stability stopping).
        max_exhaustive_rows: Maximum rank for exact rowspace enumeration (`None` defaults to `28`).
        low_weight_timeout_sec: Shared low-weight cutoff in seconds (`None` uses half of `timeout_sec`).
        low_weight_class_count: Lightest classes retained by the shared search (`None` or `0` keeps the rank frontier).
        low_weight_params: Method parameters for the shared low-weight search.
        vectors: Invariant `2n` or `3n` rows supplied instead of running the shared search.
        store_in: Codeword store (`.cw.npz`) used instead of running the shared search.
        store_out: Destination `.cw.npz` path for the shared search rows.
        seed: Random seed for the shared search.
        threads: Worker thread limit; `0` uses available CPUs and `-1` uses all hardware threads.
        tmp_dir: Scratch directory; `None` uses the system temporary directory.
        timeout_sec: Whole-call deadline in seconds; `None` or `0` is unbounded,
            and completed families are kept on timeout.
        decompose: When `True` (default), decompose direct-sum codes in the shared automorphism stage.
        engine_options: Backend and certification options for the shared automorphism stage.

    Returns:
        Result dictionary (see `docs/guide.md` for full schema):
        - status: `"ok"`, `"partial"`, `"timeout"`, `"failed"` or `"not-applicable"`.
        - families: List of selected family names.
        - gates: Per-family dict with `status`, `count`, family orders and
          `gates` rows (`id`, `physical_ops`, `logical_ops`; a row's
          `qubit_permutation` is a source array where qubit `i` receives `p[i]`).
        - automorphisms: Shared automorphism block when searched or reused.
        - errors and warnings: Per-family failure messages and call warnings.
        - code: Code metadata and stabilizer hashes.

    Raises:
        ValueError: An input or option is invalid for the selected families.

    Example:
        >>> import autkit
        >>> result = autkit.find_code_gates(([[1, 1, 1, 1]], [[1, 1, 1, 1]]), families=("diagonal", "fold"))
        >>> print(result["status"], sorted(result["gates"]))
        ok ['diagonal', 'fold']
    """
    # The call owns its deadline from input resolution on: a deadline that
    # passes in any stage returns the timeout result; an enclosing
    # caller's deadline propagates to that caller. The helpers its families
    # can launch under that deadline are checked once per binary, charged to it.
    fam_list: tuple[str, ...] | None = None
    with own_deadline(timeout_sec) as own:
        try:
            from .logical.gate_export import resolve_export_formats

            formats = resolve_export_formats(export_formats)
            if export_formats is not None and out_dir is None:
                raise ValueError("export_formats apply to the files written to out_dir; pass out_dir")
            spec = _resolve_code_input(code, kind=kind)
            kind = cast("CodeKind", spec.kind_resolved)
            if kind not in ("css", "qpcm"):
                raise ValueError("find_code_gates requires a CSS or symplectic code (kind in {'css','qpcm'})")
            spec = _with_logical_basis(spec)

            seed = _seed_option(seed)
            fam_list = _resolve_families(families, css=spec.SX is not None)
            needed_helpers: list[str] = []
            if "diagonal" in fam_list:
                needed_helpers.extend(("css_logical_diag", "css_logical_comm"))
            if "depth-one" in fam_list:
                for helper in ("css_logical_comm", "css_logical_depth1"):
                    if helper not in needed_helpers:
                        needed_helpers.append(helper)
            if (automorphisms is None and any(f in fam_list for f in _GROUP_FAMILIES)) or "two-block-cx" in fam_list:
                for helper in ("automorphisms", "desauto", "graph_aut"):
                    if helper not in needed_helpers:
                        needed_helpers.append(helper)
            if needed_helpers:
                check_helpers_before_timer(
                    timeout_sec,
                    tuple(needed_helpers),
                    engine_options=dict(engine_options or {}),
                    tmp_dir=tmp_dir,
                )
            if levels is None:
                levels = (1, 2, 3)
            elif not any(family in ("diagonal", "depth-one") for family in fam_list):
                raise ValueError(
                    "levels apply to the diagonal and depth-one families, which need a CSS code; select one of them"
                )
            # One thread policy for every family: -1 becomes the hardware thread count.
            threads = _resolve_forwarded_threads(threads)

            if vectors is not None and store_in is not None:
                raise ValueError("vectors and store_in are alternative row sources; pass one of them")
            vectors = _resolved_vectors(vectors)
            opts = {
                "low_weight_method": low_weight_method,
                "low_weight_representation": low_weight_representation,
                "trials": trials,
                "max_vectors": max_vectors,
                "stab_trials": stab_trials,
                "stab_target": stab_target,
                "max_exhaustive_rows": max_exhaustive_rows,
                "low_weight_timeout_sec": low_weight_timeout_sec,
                "low_weight_class_count": low_weight_class_count,
                "low_weight_params": low_weight_params,
                "vectors": vectors,
                "timeout_sec": timeout_sec,
                "decompose": None,  # set below only for the shared search
            }
            _resolve_facade_low_weight_method(opts, rows_supplied=vectors is not None or store_in is not None)
            reject_bz_unsupported_options(opts["low_weight_method"], {**opts, **dict(engine_options or {})})

            gates: dict[str, Any] = {}
            warnings: list[str] = []
            errors: dict[str, str] = {}

            # One QPCM group serves every family that needs its generators.
            fingerprint = _stabilizer_rowspace_sha256(spec)
            reused = None if automorphisms is None else _accept_automorphisms(spec, automorphisms, fingerprint)
            stage = _GateStage(spec, reused, threads=threads)
            shared_search = reused is None and any(f in fam_list for f in _GROUP_FAMILIES)
            if not _decompose_option(decompose) and not shared_search:
                raise ValueError(
                    "decompose=False applies to the shared QPCM automorphism search, which this call does not run "
                    "(precomputed automorphisms, or no swap-transversal, fold or transversal-clifford family)"
                )
            if (
                _decompose_option(decompose)
                and shared_search
                and _default_decompose_applies(
                    opts, store_in=store_in, store_out=store_out, engine_options=engine_options
                )
            ):
                opts["decompose"] = True  # the default splits the shared search whenever the code splits
            _validate_gate_search_options(
                opts,
                fam_list,
                shared_search=shared_search,
                engine_options=engine_options,
            )
            if low_weight_params is not None:
                # Fail fast before search instead of reporting a failed family.
                from .low_weight.method_params import validate_method_params

                validate_method_params(
                    str(opts["low_weight_method"] or "random-ge"),
                    dict(low_weight_params) if isinstance(low_weight_params, Mapping) else low_weight_params,
                )
            levels = tuple(levels)
            if not levels or any(isinstance(level, bool) or int(level) != level or level < 1 for level in levels):
                raise ValueError(f"levels must be positive integers, at least one, got {list(levels)}")
            if (store_in is not None or store_out is not None) and not shared_search:
                raise ValueError(
                    "store_in/store_out apply to the shared QPCM automorphism stage; select swap-transversal, "
                    "fold or transversal-clifford without precomputed automorphisms"
                )
            if store_in is not None and not os.path.exists(store_in):
                # A missing input store is the caller's error, raised before any family runs.
                raise FileNotFoundError(f"store_in {os.fspath(store_in)!r} does not exist")

            options = _GateOptions(
                levels=tuple(int(level) for level in levels),
                derive_involutions=bool(derive_involutions),
                include_diagnostics=bool(include_diagnostics),
                family_orders=bool(family_orders),
                opts=opts,
                seed=seed,
                threads=threads,
                tmp_dir=_path_text(tmp_dir),
                strict=bool(strict),
                fold_closure=bool(family_orders),
            )
            if reused is not None:
                for family in fam_list:
                    block = _reusable_family(spec, reused, family, options)
                    if block is not None:
                        gates[family] = block

            # The shared search, the intersection and each family run against
            # the call deadline; once it passes, the families that finished keep
            # their results and the others report timeout.
            deadline_passed = False
            try:
                if shared_search:
                    try:
                        group, search_outcome, _payload = _search_qpcm_group(
                            spec,
                            opts=opts,
                            seed=seed,
                            threads=threads,
                            tmp_dir=_path_text(tmp_dir),
                            store_in=None if store_in is None else str(store_in),
                            store_out=None if store_out is None else str(store_out),
                            engine_options=engine_options,
                            frame_rows="fold" in fam_list,
                        )
                        if search_outcome is SearchOutcome.TIMEOUT:
                            raise DeadlineExceeded("the shared automorphism search reached the call deadline")
                        if search_outcome is not SearchOutcome.OK:
                            raise RuntimeError(f"the shared automorphism search ended {search_outcome.value}")
                        stage.group = group
                    except ValueError:
                        # An invalid option or input raises, as it does before the families run; only a search
                        # that fails is reported per family.
                        raise
                    except (RuntimeError, OSError, ImportError) as ex:
                        if strict:
                            raise
                        stage.group_error = ex
                        warnings.append(f"shared automorphism stage failed: {ex}")
                pending = [family for family in fam_list if family not in gates]
                if families in ("auto", "all"):
                    # The group families first: a slow diagonal level cannot starve them.
                    pending.sort(key=lambda family: family not in _GROUP_FAMILIES)
                _run_gate_families(stage, pending, gates, errors, options)
                remaining_sec()  # the whole answer is inside the deadline
            except DeadlineExceeded as exc:
                if not own:
                    raise
                deadline_passed = True
                warnings.append(str(exc))
                for family in fam_list:
                    if family not in gates:
                        gates[family] = {
                            "status": SearchOutcome.TIMEOUT.value,
                            "error": str(exc),
                            "count": 0,
                            "gates": [],
                        }

            family_outcomes: list[SearchOutcome] = []
            for family in fam_list:
                outcome = _gate_family_outcome(gates[family])
                gates[family]["outcome"] = outcome.value
                family_outcomes.append(outcome)
                if not include_diagnostics:
                    gates[family].pop("engine_payload", None)

            if out_dir is not None:
                from .logical.gate_export import export_gate_families

                # The files hold the blocks the result returns.
                export_gate_families(Path(str(out_dir)), spec, fam_list, gates, formats)
            outcome = SearchOutcome.TIMEOUT if deadline_passed else _combined_gate_outcome(family_outcomes)

            gates = {family: gates[family] for family in fam_list}
            normalized_aut = None if stage.group is None else dict(stage.group.block)
            certificate = None
            if normalized_aut is not None:
                _set_group_scope(normalized_aut)
                certificate_payload = normalized_aut.pop("certificate", None)
                if type(certificate_payload) is dict:
                    try:
                        certificate = SearchCertificate.from_public_dict(certificate_payload)
                    except (TypeError, ValueError):
                        warnings.append("an invalid untyped automorphism certificate was rejected")
                elif certificate_payload is not None:
                    warnings.append("a non-mapping automorphism certificate was rejected")

            result = _public_result_envelope(
                outcome=outcome,
                kind=kind,
                method="gates",
                code=_code_block(spec, fingerprint=fingerprint),
                engine={
                    "name": "gate-facade",
                    "callable": _callable_path(find_code_gates),
                    "options": {
                        "families": list(fam_list),
                        "levels": list(levels),
                        "derive_involutions": bool(derive_involutions),
                        "include_diagnostics": bool(include_diagnostics),
                        "family_orders": bool(family_orders),
                        "strict": bool(strict),
                    },
                },
                resolved={
                    "timeout_sec": timeout_sec,
                    "resolved_kind": kind,
                    "resolved_families": list(fam_list),
                    "action": _QPCM_ACTION,
                    "action_degree": 3 * int(spec.n),
                    "family_outcomes": {
                        family: family_outcome.value
                        for family, family_outcome in zip(fam_list, family_outcomes, strict=True)
                    },
                },
                automorphisms=normalized_aut,
                certificate=certificate,
                store={"path": None, "reused_existing": False},
                artifacts_dir=None if out_dir is None else str(out_dir),
                warnings=warnings,
                # Each family's engine payload is its `engine_payload` (with include_diagnostics).
                raw_payload={},
                extras={
                    "families": list(fam_list),
                    "gates": gates,
                    "errors": dict(errors),
                },
            )
            if any(family in _GATE_ROW_FIELDS for family in gates):
                # Their physical circuits preserve this signed stabilizer group.
                result["code"]["stabilizer_signs_sha256"] = _stabilizer_signs_sha256(spec)
            _add_digest(result)
            return result
        except DeadlineExceeded as exc:
            if not own:
                raise
            return _gates_timeout_result(
                kind=str(kind),
                families=families if fam_list is None else fam_list,
                message=str(exc),
                timeout_sec=timeout_sec,
            )


def _gates_timeout_result(
    *, kind: str, families: str | Sequence[str], message: str, timeout_sec: float | None
) -> dict[str, Any]:
    """The public result of a gate search whose deadline passed.

    `families` is the resolved family list when the code was resolved in
    time; an unresolved `"auto"` follows `kind`.
    """
    result = _timeout_result(kind=kind, backend="gates", message=message, timeout_sec=timeout_sec)
    fam_list = _resolve_families(families, css=kind == "css")
    result["families"] = list(fam_list)
    result["gates"] = {
        family: {
            "status": SearchOutcome.TIMEOUT.value,
            "outcome": SearchOutcome.TIMEOUT.value,
            "error": message,
            "count": 0,
            "gates": [],
        }
        for family in fam_list
    }
    result["errors"] = {}
    return result


# --------------------------------------------------------------------------
# format_search_report
# --------------------------------------------------------------------------
def format_search_report(result: Mapping[str, Any]) -> str:
    """Format an automorphism or gate-search result as text.

    Args:
        result: Result dictionary from `find_code_automorphisms` or
            `find_code_gates` (including partial or failed results).

    Returns:
        Multi-line summary string covering code parameters, status, group or
        family summaries, optional diagnostic sections and warnings.

    Example:
        >>> import autkit
        >>> result = autkit.find_code_automorphisms(([[1, 1, 1, 1]], [[1, 1, 1, 1]]), kind="css")
        >>> print(autkit.format_search_report(result))
        === autkit search report ===
        code: n=4, k=2
        status: ok
        kind: css / backend: desauto
        engine: desauto
        automorphism order: 144
        group scope: full-code-group
        generators: 5
    """
    lines: list[str] = []
    code = result.get("code", {})
    lines.append("=== autkit search report ===")
    n = code.get("n")
    k = code.get("k")
    descriptor = f"n={n}" + (f", k={k}" if k is not None else "")
    lines.append(f"code: {descriptor}")
    lines.append(f"status: {result.get('status')}")

    if "families" in result:
        lines.append(f"families: {', '.join(result.get('families', []))}")
        aut = result.get("automorphisms") or {}
        if aut.get("order"):
            lines.append(f"automorphism order: {aut['order']}")
            lines.append(f"group scope: {aut.get('group_scope')}")
        gates = result.get("gates", {})
        lines.extend(f"  [{family}] {_family_report(family, block)}" for family, block in gates.items())
        _append_detail_sections(lines, gates)
    else:
        engine = result.get("engine", {})
        lines.append(f"kind: {result.get('kind')} / backend: {result.get('method')}")
        lines.append(f"engine: {engine.get('name')}")
        aut = result.get("automorphisms") or {}
        lines.append(f"automorphism order: {aut.get('order')}")
        lines.append(f"group scope: {aut.get('group_scope')}")
        lines.append(f"generators: {aut.get('generator_count')}")
    lines.extend(f"warning: {warning}" for warning in result.get("warnings") or [])
    return "\n".join(lines)


def _family_report(family: str, block: Mapping[str, Any]) -> str:
    """One report line for a gate family: what its rows are, its orders, and its status when not ok."""
    status = block.get("status")
    if block.get("error"):
        return f"{status}: {block['error']}"
    count = block.get("count", 0)
    if family == "swap-transversal":
        detail = f"{count} generator(s) of the automorphism group, order {block.get('order')}"
    elif family == "transversal-clifford":
        detail = f"{count} generator(s) of the automorphisms that move no qubit, order {block.get('order')}"
        if block.get("logical_order") is not None:
            detail += f", logical order {block['logical_order']}"
    else:
        detail = f"{count} gate(s)"
        if block.get("logical_group_order") is not None:
            detail += f", logical group order {block['logical_group_order']}"
        if "exact_valid_count" in block:
            detail += f", exact_valid={block['exact_valid_count']}"
    return detail if status == "ok" else f"{detail} ({status})"


def _append_detail_sections(lines: list[str], gates: dict[str, Any]) -> None:
    from .quantum.css_logical import format_transversal_diagonal_report
    from .quantum.fold_transversal import format_fold_transversal_report

    for family, block in gates.items():
        payload = block.get("engine_payload")
        if not isinstance(payload, dict):
            continue
        if family == "fold":
            if "generators" in payload:
                lines.append("")
                lines.append(f"--- {family} detail ---")
                lines.append(format_fold_transversal_report(payload))
        elif family == "diagonal":
            for lvl, level_payload in payload.items():
                if isinstance(level_payload, dict) and "z_generators" in level_payload:
                    lines.append("")
                    lines.append(f"--- diagonal level {lvl} ---")
                    lines.append(
                        format_transversal_diagonal_report(
                            level_payload.get("z_generators"),
                            level_payload.get("logical_actions"),
                        )
                    )


def find_code_isomorphism(
    left: CodeInput | PreparedDemMatrix,
    right: CodeInput | PreparedDemMatrix,
    *,
    kind: IsomorphismKind = "classical",
    action: IsomorphismAction | None = None,
    preservation: DemPreservation | None = None,
    probability_atol: float | None = None,
    probability_rtol: float | None = None,
    max_enumeration_rank: int | None = None,
    max_invariant_bytes: int | None = None,
    dem_budget: DemIsomorphismBudget | None = None,
    desauto_path: str | os.PathLike[str] | None = None,
    tmp_dir: str | os.PathLike[str] | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Test code equivalence and return a verified column map.

    Args:
        left: First code (classical matrices must match presentation; corpus inputs
            use generator rows), or `PreparedDemMatrix` when `kind="dem"`.
        right: Second code in the same representation as `left`.
        kind: Code model: `"classical"`, `"css"`, `"qpcm"` or `"dem"`.
        action: Quantum physical action (`"qubit-permutation"` or
            `"local-clifford"`); required for `"css"` and `"qpcm"`, `None` otherwise.
        preservation: DEM rowspaces to preserve (`"prepared-rowspace"` when `None`,
            or `"detector-and-observable-rowspaces"`).
        probability_atol: DEM prior absolute tolerance (`None` defaults to `0`).
        probability_rtol: DEM prior relative tolerance (`None` defaults to `1e-12`).
        max_enumeration_rank: Maximum classical or quantum rank enumerated in full
            (`None` defaults to `16`).
        max_invariant_bytes: Byte budget for classical rowspace enumeration or
            quantum action constraints (`None` defaults to 256 MiB).
        dem_budget: Resource limits for `kind="dem"` (`None` uses default limits).
        desauto_path: Custom Leon `desauto` binary path (`None` uses the installed helper).
        tmp_dir: Scratch directory (`None` uses the system temporary directory).
        timeout_sec: Search deadline in seconds (`None` or `0` is unbounded).

    Returns:
        Result dictionary with `isomorphic` (`True`, `False` or `None` on timeout),
        `outcome`, `permutation_right_to_left` (`right` has the rowspace of
        `left[:, permutation_right_to_left]`, on `3n` columns for quantum codes
        with `qubit_permutation_right_to_left`), `method`, `reason` and `certificate`.

    Raises:
        ValueError: Inputs, options or DEM prior tolerance classes are invalid.
        QuantumCodeIsomorphismLimitError: Quantum action constraints exceed `max_invariant_bytes`.
        DemIsomorphismLimitError: A DEM isomorphism phase exceeds `dem_budget`.
    """
    if not isinstance(kind, str):
        raise TypeError(f"kind must be a string, got {type(kind).__name__}")
    if kind != "dem" and (
        preservation is not None
        or dem_budget is not None
        or probability_atol is not None
        or probability_rtol is not None
    ):
        raise ValueError("preservation, the probability tolerances and dem_budget apply to kind='dem'")
    if kind == "dem" and (max_enumeration_rank is not None or max_invariant_bytes is not None):
        raise ValueError("max_enumeration_rank and max_invariant_bytes apply to kind='classical', 'css' or 'qpcm'")
    if max_enumeration_rank is None:
        max_enumeration_rank = 16
    if max_invariant_bytes is None:
        max_invariant_bytes = 256 << 20
    # The helper this search can launch under its timer (Leon's Desauto, or graph_aut for a DEM) is checked once per
    # binary, charged to the timer: the search gets what the check left of timeout_sec.
    # A timer the search would refuse (a string, say) reaches it unchanged and is refused there, in its terms.
    if isinstance(timeout_sec, (int, float)) and not isinstance(timeout_sec, bool) and 0.0 < timeout_sec < math.inf:
        started = time.monotonic()
        with call_deadline(timeout_sec):
            check_helpers_before_timer(
                timeout_sec,
                ("graph_aut",) if kind == "dem" else ("desauto",),
                desauto_path=desauto_path,
                tmp_dir=tmp_dir,
            )
        timeout_sec = max(float(timeout_sec) - (time.monotonic() - started), 1e-9)
    if kind == "classical":
        if action is not None:
            raise ValueError("action applies to kind='css' or 'qpcm'")
        from .automorphism.code_isomorphism_search import find_binary_code_isomorphism

        return find_binary_code_isomorphism(
            _resolve_code_matrix(left),
            _resolve_code_matrix(right),
            max_enumeration_rank=max_enumeration_rank,
            max_invariant_bytes=max_invariant_bytes,
            desauto_path=_path_text(desauto_path),
            tmp_dir=_path_text(tmp_dir),
            timeout_sec=timeout_sec,
        )
    if kind in ("css", "qpcm"):
        from .quantum.code_isomorphism import find_quantum_code_isomorphism

        return find_quantum_code_isomorphism(
            left,
            right,
            kind=cast(Any, kind),
            action=cast(Any, action),
            max_invariant_bytes=max_invariant_bytes,
            max_enumeration_rank=max_enumeration_rank,
            desauto_path=_path_text(desauto_path),
            tmp_dir=_path_text(tmp_dir),
            timeout_sec=timeout_sec,
        )
    if kind == "dem":
        if action is not None or desauto_path is not None or tmp_dir is not None:
            raise ValueError("kind='dem' takes no action, desauto_path or tmp_dir")
        from .quantum.dem_isomorphism import DEFAULT_PRIOR_ATOL, DEFAULT_PRIOR_RTOL, find_dem_isomorphism

        return find_dem_isomorphism(
            cast(Any, left),
            cast(Any, right),
            preservation="prepared-rowspace" if preservation is None else preservation,
            probability_atol=DEFAULT_PRIOR_ATOL if probability_atol is None else probability_atol,
            probability_rtol=DEFAULT_PRIOR_RTOL if probability_rtol is None else probability_rtol,
            budget=dem_budget,
            timeout_sec=timeout_sec,
        )
    raise ValueError(f"unknown kind {kind!r}; choose one of: classical, css, qpcm, dem")


def validate_code_isomorphism(
    left: CodeInput | PreparedDemMatrix,
    right: CodeInput | PreparedDemMatrix,
    permutation_right_to_left: Permutation,
    *,
    kind: IsomorphismKind = "classical",
    action: IsomorphismAction | None = None,
    preservation: DemPreservation | None = None,
    probability_atol: float | None = None,
    probability_rtol: float | None = None,
) -> bool:
    """Check a column map between two codes.

    Args:
        left: First code or `PreparedDemMatrix`, as accepted by `find_code_isomorphism`.
        right: Second code in the same representation as `left`.
        permutation_right_to_left: Column map `p` placing `left[:, p]` onto `right`
            (`3n` tripled columns for quantum codes).
        kind: Code model: `"classical"`, `"css"`, `"qpcm"` or `"dem"`.
        action: Quantum physical action (`"qubit-permutation"` or
            `"local-clifford"`); required for `"css"` and `"qpcm"`, `None` otherwise.
        preservation: DEM rowspaces to preserve (`"prepared-rowspace"` when `None`,
            or `"detector-and-observable-rowspaces"`).
        probability_atol: DEM prior absolute tolerance (`None` defaults to `0`).
        probability_rtol: DEM prior relative tolerance (`None` defaults to `1e-12`).

    Returns:
        `True` when `permutation_right_to_left` is a valid map preserving the
        selected rowspaces (and DEM column priors within tolerance), else `False`.

    Raises:
        ValueError: A code, permutation or option is malformed.
    """
    if not isinstance(kind, str):
        raise TypeError(f"kind must be a string, got {type(kind).__name__}")
    if kind != "dem" and (preservation is not None or probability_atol is not None or probability_rtol is not None):
        raise ValueError("preservation and the probability tolerances apply to kind='dem'")
    if kind == "classical":
        if action is not None:
            raise ValueError("action applies to kind='css' or 'qpcm'")
        from .automorphism.code_isomorphism_search import validate_binary_code_isomorphism

        return validate_binary_code_isomorphism(
            _resolve_code_matrix(left), _resolve_code_matrix(right), permutation_right_to_left
        )
    if kind in ("css", "qpcm"):
        from .quantum.code_isomorphism import validate_quantum_code_isomorphism

        return validate_quantum_code_isomorphism(
            left, right, permutation_right_to_left, kind=cast(Any, kind), action=cast(Any, action)
        )
    if kind == "dem":
        if action is not None:
            raise ValueError("kind='dem' takes no action")
        from .quantum.dem_isomorphism import DEFAULT_PRIOR_ATOL, DEFAULT_PRIOR_RTOL, validate_dem_isomorphism

        report = validate_dem_isomorphism(
            cast(Any, left),
            cast(Any, right),
            permutation_right_to_left,
            preservation="prepared-rowspace" if preservation is None else preservation,
            probability_atol=DEFAULT_PRIOR_ATOL if probability_atol is None else probability_atol,
            probability_rtol=DEFAULT_PRIOR_RTOL if probability_rtol is None else probability_rtol,
        )
        return report["valid"] is True
    raise ValueError(f"unknown kind {kind!r}; choose one of: classical, css, qpcm, dem")
