"""Resolve automorphism groups for gate and logical stages.

Reusable results pass action, fingerprint and digest checks.
External generators are checked against the code.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from .._code_spec import CodeSpec, _required_symplectic_rows, _stabilizer_signs_sha256
from .._defaults import API_VERSION, DEFAULT_TRACES_MIN_COLUMNS, DEFAULT_TRACES_MIN_N
from .._facade_options import _QPCM_DESAUTO, _QPCM_GRAPH, _add_engine_options, _engine_keyword_options, _qpcm_kwargs
from ..automorphism._value_contract import normalize_json_value
from ..automorphism.result import SearchOutcome
from ..automorphism.result_normalization import (
    _normalize_automorphisms,
    _normalized_automorphism_model,
    _set_group_scope,
)
from ..runtime._decoded import object_mapping as _mapping
from ..runtime.deadline import remaining_sec


# The group action an autkit result must carry to be reused by the gate and
# logical stages: the local-Clifford group on the tripled QPCM columns.
_QPCM_ACTION = "qpcm-local-clifford"


@dataclass
class _AutomorphismGroup:
    """An automorphism group the gate and logical stages consume.

    `generators` are tripled-QPCM permutations (degree `3n`), `order` the
    exact group order (decimal text; `None` when not computed), `block` the
    normalized automorphism block whose certificate and scope the result
    reports, and `gates` the finished gate families of a reused
    `find_code_gates` result (empty otherwise). `reference_order` is the order
    an external file claims, kept beside the order autkit computed.
    """

    generators: np.ndarray
    order: str | None
    block: dict[str, Any]
    gates: dict[str, dict[str, Any]] = field(default_factory=dict)
    gate_options: dict[str, Any] = field(default_factory=dict)
    reference_order: str | None = None
    frame_rows: np.ndarray | None = None

    @property
    def certified(self) -> bool:
        """Whether the certificate proves the full code automorphism group."""
        certificate = self.block.get("certificate")
        return isinstance(certificate, dict) and certificate.get("full_code_automorphism_certified") is True


# Per gate family, the fields of each exported gate the logical stage reads.
_GATE_ROW_FIELDS: dict[str, tuple[str, ...]] = {
    "swap-transversal": ("id", "physical_ops", "logical_ops"),
    "transversal-clifford": ("id", "physical_ops", "logical_ops"),
    "fold": ("id", "fold_plane", "candidate_source", "physical_ops", "logical_ops"),
}


# Family statuses that leave a family to be computed again.
_UNFINISHED = (SearchOutcome.FAILED.value, SearchOutcome.TIMEOUT.value)


# Per gate family, the family fields the logical stage reads.
_GATE_FAMILY_FIELDS = (
    "status",
    "count",
    "logical_basis",
    "skipped_generators",
    "derived_search_complete",
    "logical_closure_complete",
)


def _consumed_gate_view(gates: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a gate result's families the logical stage reads, for its digest."""
    view: dict[str, Any] = {}
    for family in sorted(gates):
        block = gates[family]
        if family not in _GATE_ROW_FIELDS or not isinstance(block, Mapping):
            continue
        fields = _GATE_ROW_FIELDS[family]
        view[family] = {
            **{key: block.get(key) for key in _GATE_FAMILY_FIELDS},
            "gates": [
                {key: gate.get(key) for key in fields} for gate in block.get("gates") or [] if isinstance(gate, Mapping)
            ],
        }
    return view


def _result_digest(result: Mapping[str, Any]) -> str:
    """SHA-256 of what a reused autkit result asserts about its code's automorphism group.

    It covers the API version, the code fingerprint (and the stabilizer
    signs digest when present), the group action and degree, the order, the
    full-group certificate flag, the generators (as `int32`) and, for a
    `find_code_gates` result, the gate rows the logical stage reads.
    """
    import hashlib

    block = _mapping(result.get("automorphisms"))
    certificate = _mapping(block.get("certificate"))
    resolved = _mapping(result.get("resolved"))
    code = _mapping(result.get("code"))
    generators = np.ascontiguousarray(np.asarray(block.get("generators") or [], dtype=np.int32))
    header = [
        result.get("api_version"),
        code.get("stabilizer_rowspace_sha256"),
        resolved.get("action"),
        resolved.get("action_degree"),
        block.get("order"),
        certificate.get("full_code_automorphism_certified") is True,
        list(generators.shape),
    ]
    if code.get("stabilizer_signs_sha256") is not None:
        header.append(code["stabilizer_signs_sha256"])
    digest = hashlib.sha256(json.dumps(header).encode("utf-8"))
    digest.update(generators.tobytes())
    gates = result.get("gates")
    if isinstance(gates, Mapping):
        consumed = {"options": _gate_result_options(result), "families": _consumed_gate_view(gates)}
        digest.update(json.dumps(normalize_json_value(consumed), sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


# The `find_code_gates` options that decide what a reused gate family holds.
_GATE_RESULT_OPTIONS = ("derive_involutions", "include_diagnostics", "family_orders")


def _gate_result_options(result: Mapping[str, Any]) -> dict[str, Any]:
    """The options a `find_code_gates` result was computed with that decide what its families hold."""
    options = _mapping(_mapping(result.get("engine")).get("options"))
    return {key: options.get(key) for key in _GATE_RESULT_OPTIONS}


def _add_digest(result: dict[str, Any]) -> None:
    """Stamp a css/qpcm result that holds a tripled-QPCM group with its `digest`."""
    resolved = result.get("resolved") or {}
    if (
        result.get("kind") in {"css", "qpcm"}
        and resolved.get("action") == _QPCM_ACTION
        and isinstance(result.get("automorphisms"), dict)
    ):
        result["digest"] = _result_digest(result)


def _accept_automorphisms(spec: CodeSpec, automorphisms: Any, fingerprint: str | None) -> _AutomorphismGroup:
    """The automorphism group a stage reuses, checked at its trust boundary.

    An autkit result (a dict with `api_version`, from `find_code_automorphisms`
    or `find_code_gates`) is accepted as is when its kind, its tripled-QPCM
    action of degree `3n`, its code fingerprint (`fingerprint`, the target
    code's) and its `digest` match, it holds a group, and its generators
    preserve the code; any mismatch raises. Its order and certificate are not
    recomputed, and the finished gate families of a gate result are reused
    when they refer to the code's logical basis and signed stabilizer group
    (the others are computed again from the generators). Anything else is
    external and fully validated (`_validate_external_automorphisms`): a
    `[g, 3n]` permutation array, an external automorphism dictionary
    (`{"order", "auts"}`) or the path of its `.pkl` file.

    Raises:
        ValueError: A result for another code, representation or version, an
            edited result, a result without a group, or generators that do not
            preserve the code.
    """
    if isinstance(automorphisms, (str, os.PathLike)):
        from ..quantum.cycle_input import load_cycle_automorphisms

        return _validate_external_automorphisms(spec, *load_cycle_automorphisms(automorphisms, spec.n))
    if isinstance(automorphisms, Mapping) and "api_version" not in automorphisms:
        if "auts" in automorphisms:
            from ..quantum.cycle_input import cycle_generators

            return _validate_external_automorphisms(spec, *cycle_generators(automorphisms, spec.n))
        raise ValueError(
            "automorphisms must be a find_code_automorphisms or find_code_gates result, a [g, 3n] array of "
            "tripled-QPCM permutations, an external automorphism dictionary or the path of its .pkl file"
        )
    if not isinstance(automorphisms, Mapping):
        return _validate_external_automorphisms(spec, automorphisms, None)

    result = automorphisms
    if result.get("api_version") != API_VERSION:
        raise ValueError(f"automorphisms result has api_version {result.get('api_version')!r}; expected {API_VERSION}")
    resolved = _mapping(result.get("resolved"))
    degree = 3 * int(spec.n)
    if (
        result.get("kind") not in {"css", "qpcm"}
        or resolved.get("action") != _QPCM_ACTION
        or resolved.get("action_degree") != degree
    ):
        raise ValueError(
            "automorphisms result is not a tripled-QPCM local-Clifford group of degree "
            f"{degree}; run find_code_automorphisms with kind='css' or 'qpcm'"
        )
    if _mapping(result.get("code")).get("stabilizer_rowspace_sha256") != fingerprint:
        raise ValueError("automorphisms result was found for a different code")
    block = result.get("automorphisms")
    is_gate_result = isinstance(result.get("gates"), Mapping)
    if (
        not isinstance(block, Mapping)
        or block.get("order") is None
        or (not is_gate_result and result.get("status") != "ok")
    ):
        raise ValueError(
            "automorphisms result holds no automorphism group (the search did not finish, or exact=True withheld "
            "an uncertified group)"
        )
    if result.get("digest") != _result_digest(result):
        raise ValueError("automorphisms result does not match its digest; it was edited after it was computed")
    generators = np.asarray(block.get("generators") or np.zeros((0, degree)), dtype=np.int64)
    if generators.ndim != 2 or int(generators.shape[1]) != degree:
        raise ValueError(f"automorphisms result generators must have shape [g, {degree}]")
    _check_generators_preserve_code(spec, generators)
    gates: dict[str, dict[str, Any]] = {}
    if is_gate_result:
        # Logical actions refer to a logical basis and physical circuits to the
        # signed stabilizer group: a family found for another basis or other
        # stabilizer signs is computed again from the generators.
        frame = _logical_frame(spec)
        cached_signs = _mapping(result.get("code")).get("stabilizer_signs_sha256")
        signs_match: bool | None = None
        for family, family_block in cast(Mapping[str, Any], result["gates"]).items():
            finished = isinstance(family_block, dict) and family_block.get("status") not in _UNFINISHED
            basis = _mapping(family_block.get("logical_basis")) if finished else {}
            if family in _GATE_ROW_FIELDS and frame is not None and frame == (basis.get("lx"), basis.get("lz")):
                if signs_match is None:
                    signs_match = cached_signs is not None and cached_signs == _stabilizer_signs_sha256(spec)
                if signs_match:
                    gates[str(family)] = family_block
    return _AutomorphismGroup(
        generators=generators,
        order=str(block["order"]),
        block=dict(block),
        gates=gates,
        gate_options=_gate_result_options(result) if is_gate_result else {},
    )


def _logical_frame(spec: CodeSpec) -> tuple[str, str] | None:
    """The `(lx, lz)` text of the logical basis the code's gate actions refer to, when it has one."""
    if spec.l_symp is None:
        return None
    from ..quantum.pauli_tableau import binary_block_text

    basis = np.asarray(spec.l_symp, dtype=np.uint8) & 1
    k = int(basis.shape[0] // 2)
    return binary_block_text(basis[:k]), binary_block_text(basis[k:])


def _check_generators_preserve_code(spec: CodeSpec, generators: np.ndarray) -> None:
    """Check that each tripled-QPCM generator maps the qubit triples and the code's rowspace onto themselves.

    One RREF of the tripled QPCM and one batched membership test; the group
    order is not recomputed. A digest detects accidental edits only, so this
    check keeps a hand-made result from passing non-automorphisms on.
    """
    from .._linalg.gf2_rref import gf2_rref_basis
    from ..automorphism.certification import _validated_permutations_preserving_binary_rowspace
    from ..automorphism.permutation_validation import block_projection, validate_image_permutation
    from ..quantum.pauli_tableau import aut_encode_qpcm

    degree = 3 * int(spec.n)
    rows = [validate_image_permutation(row, degree, name="tripled-QPCM permutation") for row in generators]
    tripled = aut_encode_qpcm(spec.s_symp)
    basis, pivot_list = gf2_rref_basis(tripled)
    preserved = _validated_permutations_preserving_binary_rowspace(
        basis, np.asarray(pivot_list, dtype=np.int64), list(enumerate(rows)), len(rows), rows=tripled
    )
    if not all(preserved) or any(block_projection(row, n=int(spec.n), tb=3) is None for row in rows):
        raise ValueError(
            "automorphisms result generators do not preserve the code's tripled-QPCM rowspace and local-qubit blocks"
        )


def _validate_external_automorphisms(
    spec: CodeSpec, permutations: Any, reference_order: str | None
) -> _AutomorphismGroup:
    """Validate an external tripled-QPCM generator set against the code.

    Each generator must preserve the code's tripled-QPCM rowspace and act on
    the local-qubit blocks; the order of the group they generate is computed.
    External claims are not certificates: the group is `"uncertified"`, and an
    order the source states is kept as `reference_order`.
    """
    from ..automorphism.certification import _finalize_desauto_generators_and_order
    from ..quantum.pauli_tableau import aut_encode_qpcm
    from ..quantum.qpcm_constraints import coerce_permutation_rows

    degree = 3 * spec.n
    rows = coerce_permutation_rows(permutations, degree)
    probe: dict[str, Any] = {
        "status": "ok",
        "order": None,
        "generators": rows.tolist(),
        "generator_count": int(rows.shape[0]),
        # Validate the supplied group's action and compute its order in C++.
        "generators_truncated": False,
        "exact_backend": False,
        "desauto_block_constraint_applied": True,
        "desauto_block_constraint_required": True,
    }
    _finalize_desauto_generators_and_order(
        aut_encode_qpcm(spec.s_symp),
        probe,
        tb=3,
        block_constraint_applied=True,
    )
    if (
        probe.get("code_generators_validated") is not True
        or probe.get("desauto_block_constraint_verified") is not True
        or int(probe.get("code_generators_rejected", 0) or 0) != 0
    ):
        raise ValueError(
            "supplied automorphism generators do not preserve the code's tripled-QPCM rowspace and local-qubit blocks"
        )
    validated = np.asarray(probe.get("generators", []), dtype=np.int64)
    validated = np.zeros((0, degree), dtype=np.int64) if validated.size == 0 else validated.reshape(-1, degree)
    order = probe.get("order")
    block = _normalize_automorphisms(probe)
    _set_group_scope(block)
    if reference_order is not None:
        block["reference_order"] = str(reference_order)
    return _AutomorphismGroup(
        generators=validated,
        order=None if order is None else str(order),
        block=block,
        reference_order=reference_order,
    )


def _search_qpcm_group(
    spec: CodeSpec,
    *,
    opts: dict[str, Any],
    seed: int,
    threads: int,
    tmp_dir: str | None,
    store_in: str | None = None,
    store_out: str | None = None,
    engine_options: Mapping[str, object] | None = None,
    frame_rows: bool = False,
) -> tuple[_AutomorphismGroup, SearchOutcome, dict[str, Any]]:
    """Search the code's tripled-QPCM automorphism group (the default QPCM route of `find_code_automorphisms`).

    Runs under the call deadline, selecting Traces on wide presentations
    (`n >= DEFAULT_TRACES_MIN_N` and `3n >= DEFAULT_TRACES_MIN_COLUMNS`) when
    no Desauto-only option or supplied row feed is set, and Desauto otherwise.
    With `frame_rows` the lowest-weight stabilizers the search fed its exact
    backend are kept for the fold family's code-frame detection. Returns the
    group, the search outcome and the engine payload.
    """
    from ..automorphism.certification import restrict_quantum_scope
    from ..automorphism.search_pipeline import capture_invariant_rows
    from ..automorphism.search_policy import certification_first_applies, search_policy, split_policy_options
    from ..low_weight.bz_low_weight import bz_first
    from ..quantum.pauli_tableau import run_qpcm_automorphism_graph_native, run_qpcm_automorphism_native

    if engine_options and "search_encoding" in engine_options:
        raise ValueError("search_encoding does not apply to the gate and logical stages: they search the tripled QPCM")
    if engine_options and "supplied_rows_stabilizer" in engine_options:
        raise ValueError("supplied_rows_stabilizer does not apply to the gate and logical stages")
    # The search certifies first, as find_code_automorphisms does, unless the caller capped the sampler.
    policy, engine_options = split_policy_options(engine_options)
    use_traces = (
        int(spec.n) >= DEFAULT_TRACES_MIN_N
        and 3 * int(spec.n) >= DEFAULT_TRACES_MIN_COLUMNS
        and opts.get("low_weight_representation") is None
        and opts.get("vectors") is None
        and store_in is None
        and (
            not engine_options
            or set(engine_options).issubset(
                _engine_keyword_options(run_qpcm_automorphism_graph_native, fixed=("nauty_mode",))
            )
        )
    )
    backend = "traces" if use_traces else "desauto"
    allowed_opts = _QPCM_GRAPH if use_traces else _QPCM_DESAUTO
    shared_opts = {key: value for key, value in opts.items() if key in allowed_opts}
    engine_kwargs = _qpcm_kwargs(shared_opts, backend, seed, threads, tmp_dir, store_in, store_out)
    engine: Callable[..., Any]
    if use_traces:
        engine = run_qpcm_automorphism_graph_native
        engine_kwargs["nauty_mode"] = "traces"
        engine_kwargs.pop("timeout_sec", None)
    else:
        engine = run_qpcm_automorphism_native
        left = remaining_sec()
        if left is not None:
            engine_kwargs["timeout_sec"] = left
    _add_engine_options(engine_kwargs, cast("dict[str, Any] | None", engine_options), engine)
    from ..automorphism.search_options import reject_bz_unsupported_options

    # The certified methods refuse the budgets they do not honour, as find_code_automorphisms does.
    reject_bz_unsupported_options(opts.get("low_weight_method"), {**opts, **dict(engine_options or {})})
    certify = certification_first_applies(
        opts.get("low_weight_method"),
        {**opts, **dict(engine_options or {}), "threads": threads},
        rows_supplied=opts.get("vectors") is not None or store_in is not None,
        policy=policy,
    )
    with capture_invariant_rows() as captured, search_policy(policy), bz_first(certify):
        perms, order, payload = engine(_required_symplectic_rows(spec, lane="qpcm"), **engine_kwargs)
    payload = {**dict(payload), "order": order}
    model = _normalized_automorphism_model(payload)
    block = model.to_public_dict()
    restrict_quantum_scope(block, kind="qpcm", payload=payload, n=spec.n)
    _set_group_scope(block)
    group = _AutomorphismGroup(
        generators=np.asarray(perms, dtype=np.int64).reshape(-1, 3 * int(spec.n)),
        order=None if order is None else str(order),
        block=block,
        frame_rows=_lowest_weight_symplectic_rows(captured, int(spec.n)) if frame_rows else None,
    )
    return group, model.outcome, payload


def _lowest_weight_symplectic_rows(captured: Sequence[Any], n_qubits: int) -> np.ndarray | None:
    """The lowest-weight `[X|Z]` rows among the tripled low-weight rows a search handed its exact backend."""
    from .._linalg.packing import PackedRows
    from ..low_weight.lc_css import LC_CSS_POOL_CAP

    for rows in reversed(list(captured)):
        if int(rows.shape[1]) != 3 * n_qubits or not int(rows.shape[0]):
            continue
        if isinstance(rows, PackedRows):
            weights = rows.hamming_weights()
            keep = np.flatnonzero(weights > 0)
            keep = keep[np.argsort(weights[keep], kind="stable")][:LC_CSS_POOL_CAP]
            return rows[keep].prefix(2 * n_qubits).dense()
        dense = np.asarray(rows, dtype=np.int8)
        weights = dense.sum(axis=1, dtype=np.int64)
        keep = np.flatnonzero(weights > 0)
        keep = keep[np.argsort(weights[keep], kind="stable")][:LC_CSS_POOL_CAP]
        return dense[keep, : 2 * n_qubits]
    return None
