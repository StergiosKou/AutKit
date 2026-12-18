"""Run gate families with shared automorphism actions and qubit-fixing groups."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from .._choices import GATE_FAMILIES as _GATE_FAMILIES
from .._code_spec import CodeSpec, _basis_text, _required_logical_rows, _required_symplectic_rows
from .._defaults import DEFAULT_SEED
from .._facade_options import _QPCM_DESAUTO, _lane_options
from ..automorphism._value_contract import normalize_json_value
from ..automorphism.result import SearchOutcome
from ..automorphism.result_normalization import _search_outcome
from ..runtime._thread_budget import _resolve_worker_threads
from ..runtime.deadline import remaining_sec
from .automorphisms import _AutomorphismGroup


# The families that need CSS matrices.
_CSS_FAMILIES = ("diagonal", "two-block-cx", "depth-one")


def _gate_family_outcome(block: dict[str, Any]) -> SearchOutcome:
    """Normalize a gate route while preserving its engine-specific status."""
    primary = _search_outcome(block)
    engine_payload = block.get("engine_payload")
    nested = _search_outcome(engine_payload) if isinstance(engine_payload, dict) else SearchOutcome.OK
    if SearchOutcome.TIMEOUT in {primary, nested}:
        return SearchOutcome.TIMEOUT
    if SearchOutcome.FAILED in {primary, nested}:
        return SearchOutcome.FAILED
    if SearchOutcome.PARTIAL in {primary, nested}:
        return SearchOutcome.PARTIAL
    if primary is SearchOutcome.NOT_APPLICABLE:
        return SearchOutcome.NOT_APPLICABLE
    return SearchOutcome.OK


def _combined_gate_outcome(outcomes: Sequence[SearchOutcome]) -> SearchOutcome:
    if not outcomes:
        return SearchOutcome.NOT_APPLICABLE
    if SearchOutcome.TIMEOUT in outcomes:
        return SearchOutcome.TIMEOUT
    if all(outcome is SearchOutcome.OK for outcome in outcomes):
        return SearchOutcome.OK
    if all(outcome is SearchOutcome.NOT_APPLICABLE for outcome in outcomes):
        return SearchOutcome.NOT_APPLICABLE
    if all(outcome in {SearchOutcome.FAILED, SearchOutcome.NOT_APPLICABLE} for outcome in outcomes):
        return SearchOutcome.FAILED
    return SearchOutcome.PARTIAL


# The gate families computed from the automorphism group.
_GROUP_FAMILIES = ("swap-transversal", "fold", "transversal-clifford")
# The default (`families="auto"`): the transversal families, i.e. the group
# families and then diagonal on a CSS code.
_DEFAULT_CSS_FAMILIES = (*_GROUP_FAMILIES, "diagonal")
# `families="all"`: the default, then two-block-cx (two copies of the code) on a CSS code. The exact depth-one search
# grows steeply with n and the level, so it runs only when named.
_ALL_CSS_FAMILIES = (*_DEFAULT_CSS_FAMILIES, "two-block-cx")


@dataclass(frozen=True)
class _GateOptions:
    """The options of one gate-family computation (`find_code_gates` arguments)."""

    levels: tuple[int, ...] = (1, 2, 3)
    derive_involutions: bool = True
    include_diagnostics: bool = False
    family_orders: bool = True
    opts: dict[str, Any] = field(default_factory=dict)
    seed: int = DEFAULT_SEED
    threads: int = 0
    tmp_dir: str | None = None
    strict: bool = False
    # Run the fold class-member closure; without it the fold family holds the
    # class representatives only (enough beside the automorphism gates).
    fold_closure: bool = True


@dataclass
class _GateStage:
    """The state the gate families of one code share.

    `group` is the automorphism group (searched or reused), `group_error` the
    failure of its search, `actions` its converted generators (computed once)
    `fold_chain` the stabilizer chain of the fold gates that the fold class
    closure compiled, when it compiled one, and `kernel` the qubit-fixing
    subgroup (computed once for the transversal-Clifford and fold families).
    `css` is the sparse evaluator of a code that is CSS as given (built once;
    `False` when the code has none) and `threads` the workers it may use.
    """

    spec: CodeSpec
    group: _AutomorphismGroup | None = None
    group_error: Exception | None = None
    actions: dict[str, Any] | None = None
    fold_chain: Any = None
    kernel: dict[str, Any] | None = None
    css: Any = None
    threads: int = 0

    def require_group(self) -> _AutomorphismGroup:
        """The automorphism group; raises the search failure when there is none."""
        if self.group is None:
            if self.group_error is not None:
                raise self.group_error
            raise RuntimeError("no automorphism group was found or supplied")
        return self.group

    def qubit_kernel(self) -> dict[str, Any]:
        """The subgroup of automorphisms that fix every qubit (`block_stabilizer`, computed once)."""
        if self.kernel is None:
            from .._finder.group_intersection import block_stabilizer

            n = int(self.spec.n)
            self.kernel = block_stabilizer(self.require_group().generators, 3 * n, n_blocks=n, fix_blocks=True)
        return self.kernel

    def css_actions(self) -> Any:
        """The code's sparse `CssActions`, or `False` when it is not CSS as given (decided once)."""
        if self.css is None:
            from ..quantum.css_actions import css_actions

            built = (
                None
                if self.spec.l_symp is None
                else css_actions(self.spec.s_symp, self.spec.l_symp, threads=self.threads)
            )
            self.css = False if built is None else built
        return self.css

    def converted_actions(self) -> dict[str, Any]:
        """The group's generators converted to their physical and logical actions (computed once)."""
        if self.actions is None:
            from ..quantum.pauli_tableau import run_automorphism_actions_native

            self.actions = run_automorphism_actions_native(
                self.spec.s_symp,
                self.spec.l_symp,
                self.require_group().generators,
                include_physical_symplectic=False,
                css=self.css_actions(),
            )
        return self.actions


def _reusable_family(
    spec: CodeSpec, group: _AutomorphismGroup, family: str, options: _GateOptions
) -> dict[str, Any] | None:
    """A finished family of a reused gate result that answers `options`, or `None`.

    Its scope and basis labels are restated for this call: `group_scope` from
    the accepted group, and `logical_basis.aligned_to_input` from this code's
    input, whose basis the reuse check matched but which may have been re-paired.
    """
    block = group.gates.get(family)
    if block is None:
        return None
    computed = group.gate_options
    if options.include_diagnostics and computed.get("include_diagnostics") is not True:
        return None
    if family == "fold" and computed.get("derive_involutions") is not options.derive_involutions:
        return None
    # The fold family holds its class members exactly when its closure ran.
    if family == "fold" and (computed.get("family_orders") is True) is not options.fold_closure:
        return None
    if family == "transversal-clifford" and options.family_orders and computed.get("family_orders") is not True:
        return None
    out = dict(block)
    if family in ("swap-transversal", "fold", "transversal-clifford"):
        out["group_scope"] = "full-code-group" if group.certified else "uncertified"
    basis = out.get("logical_basis")
    if isinstance(basis, Mapping):
        out["logical_basis"] = {
            **basis,
            "aligned_to_input": spec.l_symp is not None and not spec.logical_basis_repaired,
        }
    return out


def _run_gate_families(
    stage: _GateStage,
    families: Sequence[str],
    gates: dict[str, Any],
    errors: dict[str, str],
    options: _GateOptions,
) -> None:
    """Compute each family into `gates`, in order, under the call deadline.

    A family that fails is recorded in `gates` and `errors` (raised with
    `options.strict`). A passed deadline raises `DeadlineExceeded`; the
    families computed before it stay in `gates`.
    """
    spec = stage.spec
    for family in families:
        remaining_sec()
        try:
            if family in _CSS_FAMILIES and spec.SX is None:
                raise ValueError(f"{family} family requires CSS matrices (kind='css')")
            if family == "diagonal":
                # The commutator kernel takes the shared policy: 0 sizes it like the depth-one search.
                diagonal_threads = _resolve_worker_threads(options.threads)
                gates[family] = _gate_diagonal(spec, options.levels, threads=diagonal_threads, tmp_dir=options.tmp_dir)
            elif family == "depth-one":
                gates[family] = _gate_depth_one(spec, options.levels, threads=options.threads, tmp_dir=options.tmp_dir)
            elif family == "swap-transversal":
                group = stage.require_group()
                gates[family] = _gate_swap_transversal(
                    spec, stage.converted_actions(), group.order, options.include_diagnostics
                )
                # Relative to the shared automorphism group, as transversal-clifford states.
                gates[family]["group_scope"] = "full-code-group" if group.certified else "uncertified"
            elif family == "fold":
                gates[family] = _gate_fold(stage, options)
                # Its completeness flags are relative to the shared group, which may be a subgroup.
                gates[family]["group_scope"] = "full-code-group" if stage.require_group().certified else "uncertified"
            elif family == "transversal-clifford":
                gates[family] = _gate_transversal_clifford(stage, options)
            else:
                from ..quantum.two_block_gates import two_block_gates

                gates[family] = two_block_gates(
                    spec, seed=options.seed, threads=options.threads, tmp_dir=options.tmp_dir
                )
            _add_circuit_fields(gates[family])
        except (RuntimeError, ValueError, OSError, ImportError) as ex:
            if options.strict:
                raise
            errors[family] = str(ex)
            gates[family] = {"status": SearchOutcome.FAILED.value, "error": str(ex), "count": 0, "gates": []}


def _resolve_families(families: str | Sequence[str], *, css: bool = True) -> tuple[str, ...]:
    """The selected families.

    `"auto"` is the automorphism-group families, then `diagonal` on a CSS code.
    `"all"` adds `two-block-cx` on a CSS code. Without CSS matrices both are
    the automorphism-group families. `depth-one` runs only when named.
    """
    if families == "auto":
        return _DEFAULT_CSS_FAMILIES if css else _GROUP_FAMILIES
    if families == "all":
        return _ALL_CSS_FAMILIES if css else _GROUP_FAMILIES
    if isinstance(families, str):
        families = (families,)
    # "auto" and "all" also expand inside a selection, e.g. ("auto", "two-block-cx").
    groups = {
        "auto": _DEFAULT_CSS_FAMILIES if css else _GROUP_FAMILIES,
        "all": _ALL_CSS_FAMILIES if css else _GROUP_FAMILIES,
    }
    expanded = (name for f in families for name in groups.get(str(f), (str(f),)))
    resolved = tuple(dict.fromkeys(expanded))
    for family in resolved:
        if family not in _GATE_FAMILIES:
            raise ValueError(f"unknown families entry {family!r}; choose one of: {', '.join(_GATE_FAMILIES)}")
    return resolved


def _validate_gate_search_options(
    opts: dict[str, Any],
    families: Sequence[str],
    *,
    shared_search: bool,
    engine_options: Mapping[str, object] | None,
) -> None:
    """Reject gate-search controls that no selected engine will consume."""
    # `timeout_sec` is the one deadline shared by every stage the gate
    # search runs, so every family accepts it.
    supported: set[str] = {"timeout_sec"}
    if shared_search:
        supported.update(_QPCM_DESAUTO)
    _lane_options(opts, frozenset(supported), ",".join(families))

    if engine_options and not shared_search:
        raise ValueError(
            "engine_options for find_code_gates applies only to the shared QPCM automorphism stage; "
            "select swap-transversal, fold or transversal-clifford without precomputed automorphisms"
        )


def _add_circuit_fields(block: dict[str, Any]) -> None:
    """Give every gate row the same circuit fields, whatever its family.

    Each row with `physical_ops` / `logical_ops` also gets `physical_gate_count`,
    `physical_ops_summary`, `logical_gate_count` and `logical_ops_summary`.
    """
    from ..quantum.pauli_tableau import ops_summary_text

    for row in block.get("gates") or []:
        for side in ("physical", "logical"):
            ops = row.get(f"{side}_ops")
            if isinstance(ops, list):
                row.setdefault(f"{side}_gate_count", len(ops))
                row.setdefault(f"{side}_ops_summary", ops_summary_text(ops))


def _gate_diagonal(
    spec: CodeSpec, levels: Sequence[int], *, threads: int = 0, tmp_dir: str | None = None
) -> dict[str, Any]:
    """The transversal diagonal gates, level by level; a gate is kept when the lower levels do not generate it.

    The physical vectors `z` of level `t` form a module over `Z/2^t`, and a
    level-`t'` vector lifts to level `t` as `z * 2^(t - t')`. A vector is kept
    when it lies outside the module of the identity vectors of its level, the
    lifted vectors kept at lower levels and the vectors kept before it.
    """
    from ..quantum.css_logical import (
        _module_extension_indices,
        cp_action_to_ops,
        diagonal_action_to_gate_tuples,
        physical_z_generator_ops,
        transversal_diagonal_generators,
    )

    per_level: dict[int, Any] = {}
    level_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    kept: list[tuple[int, np.ndarray]] = []
    n = int(spec.n)
    for level in sorted({int(level) for level in levels}):
        remaining_sec()  # each level starts inside the call deadline
        payload = transversal_diagonal_generators(spec.SX, spec.LX, spec.SZ, t=level, threads=threads, tmp_dir=tmp_dir)
        per_level[level] = payload
        modulus = 1 << level
        vectors = np.asarray(payload["physical_vectors"], dtype=np.int64).reshape(-1, n)
        seed = [np.asarray(payload["identity_vectors"], dtype=np.int64).reshape(-1, n)]
        seed += [(vector * (1 << (level - lower))).reshape(1, n) for lower, vector in kept]
        new = sorted(_module_extension_indices(vectors, np.vstack(seed) % modulus, modulus)) if len(vectors) else []
        level_rows.append(
            {
                "level": level,
                "z_generator_count": len(vectors),
                "new_count": len(new),
                "logical_actions": [str(action) for action in payload["logical_actions"]],
            }
        )
        for index in new:
            z_generator = str(payload["z_generators"][index])
            action = str(payload["logical_actions"][index])
            physical_ops = physical_z_generator_ops(z_generator, n)
            logical_phase, logical_ops = cp_action_to_ops(action, n_qubits=int(spec.k or 0))
            kept.append((level, vectors[index]))
            gate_rows.append(
                {
                    "id": f"diagonal:{len(gate_rows)}",
                    "level": level,
                    "z_generator": z_generator,
                    "logical_action": action,
                    "logical_gate_tuples": normalize_json_value(diagonal_action_to_gate_tuples(action)),
                    "physical_vector": normalize_json_value(vectors[index]),
                    "physical_ops": normalize_json_value(physical_ops),
                    "physical_gate_count": len(physical_ops),
                    "logical_ops": normalize_json_value(logical_ops),
                    "logical_global_phase": logical_phase,
                }
            )
    return {
        "status": "ok",
        # `count` is the number of exported gates: the generators of each
        # level that the lower levels do not generate.
        "count": len(gate_rows),
        "level_count": len(level_rows),
        "levels": level_rows,
        "gates": gate_rows,
        "engine_payload": {str(lvl): normalize_json_value(p) for lvl, p in per_level.items()},
    }


def _gate_depth_one(
    spec: CodeSpec, levels: Sequence[int], *, threads: int = 0, tmp_dir: str | None = None
) -> dict[str, Any]:
    """One depth-one diagonal gate per level: controlled phases on disjoint qubit sets.

    Each level `t` runs the exact depth-one search for a logical operator of
    level `t` implemented by one layer of `Z`/`S`/`T`-type, `CZ`, `CCZ`, ...
    phase gates in which every qubit takes part in at most one gate (Webster
    et al., CSSLO). The search runs on `threads` workers (`0` sizes it
    automatically); every worker count returns the single-worker result.
    """
    from ..quantum.css_logical import cp_action_to_ops
    from ..quantum.depth_one import depth_one_t

    gate_rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []
    for level in sorted({int(level) for level in levels}):
        remaining_sec()
        payload = depth_one_t(spec.SX, spec.LX, t=level, search_threads=threads, tmp_dir=tmp_dir)
        level_rows.append({"level": level, "status": payload["status"], "found": bool(payload["found"])})
        if not payload["found"]:
            continue
        _phase, physical_ops = cp_action_to_ops(str(payload["physical_operator"]), n_qubits=int(spec.n))
        logical_phase, logical_ops = cp_action_to_ops(str(payload["logical_action"]), n_qubits=int(spec.k or 0))
        gate_rows.append(
            {
                "id": f"depth-one:{len(gate_rows)}",
                "level": level,
                "physical_operator": payload["physical_operator"],
                "logical_action": payload["logical_action"],
                "partition": payload["partition"],
                "physical_ops": normalize_json_value(physical_ops),
                "physical_gate_count": len(physical_ops),
                "logical_ops": normalize_json_value(logical_ops),
                "logical_global_phase": logical_phase,
            }
        )
    return {"status": "ok", "count": len(gate_rows), "levels": level_rows, "gates": gate_rows}


def _skipped_status(skipped: Sequence[Mapping[str, Any]]) -> str:
    """`"partial"` when a generator was dropped; a duplicate of an exported gate is not a drop."""
    dropped = [entry for entry in skipped if not str(entry.get("reason", "")).startswith("duplicate_")]
    return "partial" if dropped else "ok"


def _gate_swap_transversal(
    spec: CodeSpec,
    payload: dict[str, Any],
    order: int | str | None,
    include_diagnostics: bool,
) -> dict[str, Any]:
    from ..quantum.circuits import _automorphism_circuit_artifacts

    rows, skipped = _automorphism_circuit_artifacts(
        structured_payload=payload, n_qubits=spec.n, include_diagnostics=include_diagnostics
    )
    return {
        "status": _skipped_status(skipped),
        "count": len(rows),
        "generator_count": len(rows) + len(skipped),
        "skipped_count": len(skipped),
        "order": None if order is None else str(order),
        "order_scope": "discovered QPCM group modulo Paulis, before any skipped circuit generators",
        "logical_basis": _basis_text(np.asarray(payload["logical_basis"], dtype=np.uint8), spec),
        "gates": [_automorphism_gate_row("swap-transversal", row) for row in rows],
        "skipped_generators": skipped,
        "engine_payload": payload,
    }


def _fold_search_coverage(payload: Mapping[str, Any], exported: int) -> tuple[dict[str, Any], bool, str]:
    """The involution-class search record of a fold payload, whether it covered every class, and a note.

    Every exported gate is exact even when the class computation stopped at
    its budget; the note says which of the two claims holds.
    """
    raw = payload.get("involution_search", {})
    search = dict(raw) if isinstance(raw, Mapping) else {}
    complete = search.get("complete") is True
    if str(search.get("status", "")) == "not_requested":
        note = "involution classes were not computed; the generators with involutive qubit permutations were evaluated"
    elif complete:
        note = "every involution class of the searched group was evaluated" + (
            "" if exported else "; none gives a fold gate"
        )
    else:
        reason = str(search.get("stop_reason") or "the involution class computation stopped at its budget")
        note = (
            f"all exported gates are exactly validated; the fold search is partial: {reason}"
            if exported
            else f"the fold search is partial and found no valid fold gate: {reason}"
        )
    return search, complete, note


def _fold_family_summary(
    payload: dict[str, Any],
    *,
    family: str,
) -> dict[str, Any]:
    """Build the fold-family gate summary from one engine payload."""
    rows = _fold_rows(payload, family)
    involution_search, derived_search_complete, coverage_note = _fold_search_coverage(payload, len(rows))
    return {
        # A finished search with no fold gate is a complete answer: `ok` with `count=0`.
        "status": "ok" if derived_search_complete else "ok_partial_group_search",
        # `count` is the number of exported gates: valid fold gates counted
        # modulo logical Paulis (gates that differ by a logical Pauli are one
        # gate, whose circuit carries the correction), one class representative at a time.
        "count": len(rows),
        "input_generator_count": int(cast(Any, payload.get("input_generator_count", 0))),
        "logical_basis": dict(cast(Any, payload.get("logical_basis") or {})),
        "candidate_involution_count": int(cast(Any, payload.get("candidate_involution_count", 0))),
        "evaluated_variant_count": int(cast(Any, payload.get("evaluated_variant_count", 0))),
        "unique_logical_gate_count": int(cast(Any, payload.get("unique_logical_gate_count", 0))),
        "duplicate_logical_gate_count": int(cast(Any, payload.get("duplicate_logical_gate_count", 0))),
        "logical_group_order": payload.get("logical_group_order", "1"),
        "logical_group_order_capped": bool(payload.get("logical_group_order_capped", False)),
        "involution_search": involution_search,
        "code_frame": dict(cast(Any, payload.get("code_frame") or {})),
        "derived_search_complete": bool(derived_search_complete),
        # Whether the kept gates alone generate every fold gate of the group.
        "logical_closure_complete": dict(cast(Any, payload.get("logical_closure") or {})).get("complete") is True,
        "coverage_note": coverage_note,
        "exact_valid_count": int(cast(Any, payload.get("exact_valid_count", 0))),
        "gates": rows,
        "engine_payload": payload,
    }


def _gate_fold(stage: _GateStage, options: _GateOptions) -> dict[str, Any]:
    """The fold family of the stage's automorphism group; keeps the closure's chain in `stage.fold_chain`."""
    from ..quantum.fold_transversal import _fold_transversal_search

    spec = stage.spec
    group = stage.require_group()
    raw_generators = stage.converted_actions().get("generators", [])
    generators = raw_generators if isinstance(raw_generators, list) else []
    payload, stage.fold_chain = _fold_transversal_search(
        _required_symplectic_rows(spec, lane="fold"),
        _required_logical_rows(spec, lane="fold"),
        compact_generators=generators,
        derive_involutions=options.derive_involutions,
        include_diagnostics=options.include_diagnostics,
        low_weight_rows=group.frame_rows,
        closure=options.fold_closure,
        qubit_kernel=stage.qubit_kernel() if options.derive_involutions else None,
        css=stage.css_actions(),
    )
    summary = _fold_family_summary(payload, family="fold")
    basis = summary.get("logical_basis")
    if isinstance(basis, dict) and spec.logical_basis_repaired:
        basis["aligned_to_input"] = False  # the search ran in the re-paired basis
    if options.include_diagnostics:
        summary["class_verdicts"] = payload["class_verdicts"]
    return summary


def _fold_rows(payload: dict[str, Any], family: str) -> list[dict[str, Any]]:
    """The exact gates of a fold-type payload as `{"id": "<family>:<index>", ...}` rows.

    `logical_ops` is the exact logical circuit: the logical Pauli correction
    (`logical_pauli_ops`) followed by the symplectic part
    (`logical_symplectic_ops`).
    """
    rows: list[dict[str, Any]] = []
    for gen in payload.get("generators", []):
        if not isinstance(gen, dict):
            continue
        if gen.get("exact_for_code_gate_with_logical_pauli") is not True:
            continue
        rows.append(
            {
                "id": f"{family}:{gen.get('index')}",
                "fold_plane": gen.get("fold_plane"),
                "fold_rule": gen.get("fold_rule"),
                "fold_frames": gen.get("fold_frames"),
                "qubit_permutation": gen.get("qubit_permutation"),
                "candidate_source": gen.get("candidate_source"),
                "class_size": None if gen.get("class_size") is None else str(gen.get("class_size")),
                "physical_ops": gen.get("physical_ops"),
                "logical_ops": gen.get("exact_logical_ops", gen.get("logical_ops", [])),
                "logical_symplectic_ops": gen.get("logical_ops", []),
                "logical_pauli_ops": gen.get("logical_pauli_ops", []),
                "strict": gen.get("strict_pauli_correction_exact_for_code_gate") is True,
                "candidate_ops_summary": gen.get("candidate_ops_summary"),
            }
        )
    return rows


def _gate_transversal_clifford(stage: _GateStage, options: _GateOptions) -> dict[str, Any]:
    """The automorphisms fixing every qubit: the transversal Clifford gates (bounded by the call deadline)."""
    from ..quantum.transversal_clifford import find_transversal_clifford_generators

    spec = stage.spec
    group = stage.require_group()
    payload = find_transversal_clifford_generators(
        stabilizers=spec.s_symp,
        logicals=spec.l_symp if spec.l_symp is not None else "",
        qpcm_generators=group.generators,
        automorphism_order=group.order if group.order is not None else "1",
        compute_logical_order=options.family_orders,
        qubit_kernel=stage.qubit_kernel(),
        include_diagnostics=options.include_diagnostics,
    )
    full = group.certified
    valid_gates = list(cast(list[Any], payload.get("generators") or []))
    skipped = list(cast(list[Any], payload.get("skipped_generators") or []))
    return {
        "status": _skipped_status(skipped),
        # `count` is the number of exported valid gates; the other counts
        # name what the engine saw and dropped.
        "count": int(len(valid_gates)),
        "generator_count": len(valid_gates) + len(skipped),
        "skipped_count": int(len(skipped)),
        "order": str(payload.get("intersection_order")),
        "logical_order": payload.get("logical_order"),
        # The intersection is exact for the automorphism group it was given;
        # it is the code's whole transversal-Clifford group only when that
        # group is the certified full code group.
        "group_scope": "full-code-group" if full else "uncertified",
        "logical_basis": _basis_text(
            np.asarray(cast(dict[str, Any], payload["structured_payload"])["logical_basis"], dtype=np.uint8), spec
        ),
        "gates": [_automorphism_gate_row("transversal-clifford", gate) for gate in valid_gates],
        "skipped_generators": skipped,
        "engine_payload": payload,
    }


def _automorphism_gate_row(family: str, artifact: Mapping[str, Any]) -> dict[str, Any]:
    """A converted automorphism generator's artifact as a gate row: `id`, `physical_ops`, `logical_ops`, ..."""
    renamed = {"physical_gates": "physical_ops", "logical_action_gates": "logical_ops"}
    row: dict[str, Any] = {"id": f"{family}:{artifact['generator']}"}
    row.update((renamed.get(key, key), value) for key, value in artifact.items() if key != "generator")
    return row
