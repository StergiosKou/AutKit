"""Select code gate groups and answer logical membership queries."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import numpy.typing as npt

from .._code_spec import (
    CodeSpec,
    _basis_text,
    _required_symplectic_rows,
    _resolve_code_input,
    _stabilizer_rowspace_sha256,
    _with_logical_basis,
)
from .._defaults import DEFAULT_SEED
from ..automorphism.binary_code_helpers import _nonnegative_index, _positive_index
from .._facade_options import (
    _decompose_option,
    _path_text,
    _resolve_facade_low_weight_method,
    _seed_option,
    _threads_option,
)
from ..automorphism._value_contract import normalize_json_value
from ..automorphism.result import SearchOutcome
from ..automorphism.native_runtime import check_helpers_before_timer
from ..runtime.deadline import DeadlineExceeded, own_deadline, remaining_sec
from ..types import GateFamily

if TYPE_CHECKING:
    from ..types import CircuitPair, CliffordGate, CodeInput, CodeKind, LogicalGroupName, LowWeightMethod
    from .group import Limits
from .automorphisms import _AutomorphismGroup, _accept_automorphisms, _search_qpcm_group
from .gates import _GateOptions, _GateStage, _reusable_family, _run_gate_families

__all__ = ["GateFamily", "find_logical_group", "logical_gate_membership"]


def _deadline_passed(exc: Exception) -> bool:
    """Whether `exc` is, or was raised after, the passing of the call deadline."""
    if isinstance(exc, DeadlineExceeded):
        return True
    try:
        remaining_sec()
    except DeadlineExceeded:
        return True
    return False


def _stage_group(
    spec: CodeSpec,
    automorphisms: Any,
    fingerprint: str | None,
    *,
    seed: int,
    threads: int,
    tmp_dir: str | None,
    low_weight_method: str | None,
    stab_target: int | None,
    decompose: bool,
    frame_rows: bool,
    search_share: float | None,
    timing: dict[str, float],
    engine_options: Mapping[str, object] | None = None,
) -> tuple[_AutomorphismGroup | None, str]:
    """The automorphism group of a logical stage: `automorphisms` checked at its trust boundary, or searched.

    A search runs the default QPCM route of `find_code_automorphisms` under the
    call deadline; `search_share` caps its low-weight stage at that share of
    the time left. Returns `(None, status)` when the search did not finish.
    """
    started = time.perf_counter()
    if automorphisms is not None:
        group = _accept_automorphisms(spec, automorphisms, fingerprint)
        timing["automorphisms_sec"] = round(time.perf_counter() - started, 6)
        return group, SearchOutcome.OK.value
    left = remaining_sec()
    opts: dict[str, Any] = {
        "low_weight_method": low_weight_method,
        "stab_target": stab_target,
        "decompose": True if decompose else None,
    }
    _resolve_facade_low_weight_method(opts, rows_supplied=False)
    # The share caps the low-weight stage; low_weight_method="none" runs none, so there is nothing to cap.
    if search_share is not None and left is not None and opts["low_weight_method"] != "none":
        opts["low_weight_timeout_sec"] = max(1e-3, left * search_share)
    group, outcome, _payload = _search_qpcm_group(
        spec,
        opts=opts,
        seed=seed,
        threads=threads,
        tmp_dir=tmp_dir,
        engine_options=engine_options,
        frame_rows=frame_rows,
    )
    timing["automorphisms_sec"] = round(time.perf_counter() - started, 6)
    if outcome is not SearchOutcome.OK:
        return None, outcome.value
    return group, SearchOutcome.OK.value


def _automorphism_logical_group(
    spec: CodeSpec,
    group: _AutomorphismGroup,
    *,
    limits: Any | None,
    timing: dict[str, float],
    threads: int = 0,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    """Convert the automorphism generators to logical actions and compile their group.

    Returns `(info, compiled, records)`; `compiled` is `None` when a
    resource limit stopped the compilation (`info["status"]` and
    `info["error"]` say so), and `records` are the converted generator
    records, named `"swap-transversal:<generator>"` as the group's words name them.
    """
    from .group import MAX_LOGICAL_QUBITS, Limits, LogicalGroup, ResourceLimit, logical_actions_from_automorphisms

    stage = time.perf_counter()
    stabilizers = _required_symplectic_rows(spec, lane="logical group")
    logicals = spec.l_symp
    if logicals is not None and logicals.shape[0] // 2 > MAX_LOGICAL_QUBITS:
        # Above the compiled group's limit: the order of the generators' action on logical classes.
        info: dict[str, Any] = {
            "status": "ok",
            "kind": spec.kind_resolved,
            "n": int(stabilizers.shape[1] // 2),
            "k": int(logicals.shape[0] // 2),
            "automorphism_order": group.order,
            "generator_count": len(group.generators),
            "automorphism_certificate": dict(group.block.get("certificate") or {}),
            "group_scope": "full-code-group" if group.certified else "uncertified",
            **_kernel_logical_order(logicals, group.generators, 0 if limits is None else limits.memory_budget_mb),
        }
        timing["compile_sec"] = round(time.perf_counter() - stage, 6)
        return info, None, []
    payload = logical_actions_from_automorphisms(stabilizers, group.generators, logicals=spec.l_symp, threads=threads)
    records = [
        {**gen, "index": f"swap-transversal:{gen.get('index', pos)}"}
        for pos, gen in enumerate(payload.get("generators", []))
    ]
    payload = {**payload, "generators": records}
    timing["conversion_sec"] = round(time.perf_counter() - stage, 6)
    basis = np.asarray(payload["logical_basis"], dtype=np.uint8)
    complete = group.certified
    info = {
        "status": "ok",
        "kind": spec.kind_resolved,
        "n": int(stabilizers.shape[1] // 2),
        "k": int(basis.shape[0] // 2),
        "automorphism_order": group.order,
        "family_counts": {"swap-transversal": len(records)},
        "generator_count": len(records),
        "logical_basis": _basis_text(basis, spec),
        "logical_actions": [
            {
                "id": str(gen["index"]),
                "uact": np.asarray(gen.get("uact"), dtype=np.uint8).tolist(),
                **{
                    key: gen.get(key)
                    for key in ("us_is_symplectic", "mapped_stabilizers_sign_ok", "mapped_logicals_sign_ok")
                },
            }
            for gen in records
        ],
        "automorphism_certificate": dict(group.block.get("certificate") or {}),
        "group_scope": "full-code-group" if complete else "uncertified",
    }
    stage = time.perf_counter()
    compile_limits = Limits() if limits is None else limits
    try:
        compiled = LogicalGroup.from_logical_actions(payload, limits=compile_limits, discovery_complete=complete)
    except ResourceLimit as exc:
        try:
            remaining_sec()  # raise DeadlineExceeded if the call deadline expired
        except DeadlineExceeded as passed:
            passed.statistics = exc.statistics  # type: ignore[attr-defined]
            raise
        info.update(status="undecided", error=str(exc), statistics=exc.statistics)
        compiled = None
    timing["compile_sec"] = round(time.perf_counter() - stage, 6)
    return info, compiled, records


_KERNEL_CLASS_LIMIT = 1_000_000


def _kernel_logical_order(logicals: np.ndarray, generators: np.ndarray, memory_budget_mb: int = 0) -> dict[str, Any]:
    """The exact order of the logical action of the group the tripled-QPCM permutations generate.

    Native: the generators permute a set of logical classes (orbits of random
    logical combinations); a stabilizer chain with those classes first gives
    the order of the action on them, and each strong generator fixing them is
    checked to act as the logical identity, a failed check adding a moved
    class. `status="undecided"` past `_KERNEL_CLASS_LIMIT` classes or when the
    inputs, their copies, the classes and the chain outgrow `memory_budget_mb`
    (0: the call's budget); the input copies are admitted before they are made.
    """
    from ..automorphism.binary_code_helpers import exact_enumeration_memory_budget_bytes
    from .group import _native

    budget = exact_enumeration_memory_budget_bytes(memory_budget_mb)
    # The inputs and every copy made of them are admitted before any copy is made.
    source = np.asarray(logicals)
    gens = np.asarray(generators)
    # 0/1 bytes pass as they are: uint8 rows, or bool rows whose storage holds
    # only 0 and 1 (a bool view of other bytes is True wherever nonzero).
    as_is = (
        source.flags.c_contiguous
        and source.dtype in (np.uint8, np.bool_)
        and (source.size == 0 or int(source.view(np.uint8).max()) <= 1)
    )
    # A uint8 copy: masked or cast once for integers and bools, through a uint8 temporary otherwise.
    rows_copy = 0 if as_is else source.size * (1 if source.dtype.kind in "biu" else 2)
    perms_copy = 0 if gens.dtype == np.int64 and gens.flags.c_contiguous else 8 * gens.size
    held = source.size + 8 * gens.size + rows_copy + perms_copy
    if held >= budget:
        return {
            "status": "undecided",
            "error": f"the logical action order exceeded the memory budget: its inputs take {held} of {budget} bytes",
        }
    if as_is:
        rows = source.view(np.uint8)
    elif source.dtype == np.bool_:
        rows = np.ascontiguousarray(source, dtype=np.uint8)
    elif source.dtype.kind in "iu":
        rows = np.empty(source.shape, dtype=np.uint8)
        np.bitwise_and(source, 1, out=rows, casting="unsafe")
    else:
        rows = np.bitwise_and(source.astype(np.uint8), 1)
    perms = np.ascontiguousarray(gens, dtype=np.int64).reshape(-1, 3 * (rows.shape[1] // 2))
    native = _native()
    try:
        out = native.logical_action_order(
            rows,
            perms,
            _KERNEL_CLASS_LIMIT,
            DEFAULT_SEED,
            remaining_sec() or 0.0,
            max(1, budget - held),
        )
    except native.ResourceLimit as exc:
        return {"status": "undecided", "error": f"the logical action order exceeded the memory budget: {exc}"}
    if out["timed_out"]:
        raise DeadlineExceeded("logical action order timeout")
    if out["capped"]:
        return {"status": "undecided", "error": f"the logical action moves more than {_KERNEL_CLASS_LIMIT} classes"}
    return {"order": int(out["order"]), "logical_order_method": "logical-class-chain"}


def _automorphism_generator_rows(records: Sequence[Mapping[str, Any]], named: set[str]) -> list[dict[str, Any]]:
    """`{id, family, physical_ops, logical_ops}` for every automorphism generator in `named` (the ids words name).

    The physical circuit is the generator's Pauli correction, single-qubit
    Cliffords and qubit permutation as SWAPs; the logical circuit is the
    sign-fixed synthesis of its logical action, as in the exported
    swap-transversal gates.
    """
    from ..quantum.circuits import _local_clifford_ops
    from ..quantum.pauli_tableau import _sign_fixed_clifford_ops

    rows: list[dict[str, Any]] = []
    for pos, gen in enumerate(records):
        gid = str(gen.get("index", pos))
        if gid not in named:
            continue
        # Compiling the group certified every logical action as symplectic.
        uact = np.asarray(gen.get("uact", []), dtype=np.uint8)
        logical_ops = _sign_fixed_clifford_ops(uact, 0)[1] if uact.size else []
        rows.append(
            {
                "id": gid,
                "family": "swap-transversal",
                # Both circuits hold Python strings and ints only: JSON lists as they are.
                "physical_ops": [list(op) for op in _local_clifford_ops(gen)],
                "logical_ops": [list(op) for op in logical_ops],
            }
        )
    return rows


def _logical_stage(
    spec: CodeSpec,
    families: Sequence[GateFamily],
    selectors: Sequence[str] | None,
    *,
    automorphisms: Any,
    seed: int,
    threads: int,
    tmp_dir: str | None,
    low_weight_method: str | None,
    stab_target: int | None,
    decompose: bool,
    limits: Any | None,
    timing: dict[str, float],
    engine_options: Mapping[str, object] | None = None,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    """The logical group a stage tests against: the automorphism group or the group of gate families.

    `families == ("swap-transversal",)` without selectors is the automorphism
    group. Its generators are `automorphisms` (an autkit result, accepted on
    its digest, or external generators, validated) or searched once. Returns
    `(info, compiled, rows)`: `compiled` is `None` with `info["status"]` and
    `info["error"]` when the search did not finish or, for the automorphism
    group, a resource limit stopped the compilation; `rows` are the gate rows
    of a gate group, or the converted generator records of the automorphism
    group.
    """
    automorphism_group = selectors is None and tuple(families) == _LOGICAL_GROUP_FAMILIES["automorphism"]
    with_fold = "fold" in families and not automorphism_group
    group, status = _stage_group(
        spec,
        automorphisms,
        _stabilizer_rowspace_sha256(spec),
        seed=seed,
        threads=threads,
        tmp_dir=tmp_dir,
        low_weight_method=low_weight_method,
        stab_target=stab_target,
        decompose=decompose,
        frame_rows=with_fold,
        search_share=_GATE_GROUP_SEARCH_SHARE if with_fold else None,
        timing=timing,
        engine_options=engine_options,
    )
    if group is None:
        return {"status": status, "error": "the automorphism search did not finish"}, None, []
    if automorphism_group:
        info, compiled, rows = _automorphism_logical_group(spec, group, limits=limits, timing=timing, threads=threads)
    else:
        stage = time.perf_counter()
        info, compiled, rows = _family_logical_group(
            spec, group, families, selectors, seed=seed, threads=threads, limits=limits
        )
        timing["gates_and_compile_sec"] = round(time.perf_counter() - stage, 6)
        info = {"status": "ok", "kind": spec.kind_resolved, "n": int(spec.n or 0), **info}
    if group.reference_order is not None:
        info["reference_order"] = group.reference_order
    return info, compiled, rows


# Fewest logical qubits at which `threads=0` gives membership batches more
# than one worker: below it a sift is too short to repay the thread team.
_PARALLEL_QUERY_MIN_K = 24


def _query_threads(threads: int, k: int) -> int:
    """Worker threads of a membership batch on `k` logical qubits.

    An explicit count is used as given. `0` takes every available CPU from
    `_PARALLEL_QUERY_MIN_K` logical qubits on and one worker below it.
    """
    from ..runtime._thread_budget import _resolve_worker_threads

    resolved = _resolve_worker_threads(threads)
    if threads == 0 and int(k) < _PARALLEL_QUERY_MIN_K:
        return 1
    return max(1, min(1024, resolved))


def _batch_size(k: int) -> int:
    """Targets per membership batch, delegated to `group._membership_batch_size`."""
    from .group import _membership_batch_size

    return _membership_batch_size(k)


def _membership_batches(
    compiled: Any, targets: np.ndarray | Sequence[Any], *, threads: int, seconds: float | None = None
) -> list[Any]:
    """Every target's verdict from one compiled chain, in bounded batches sharing the call deadline.

    `targets` is a `[t, 2k, 2k]` stack or a sequence of gates in any form
    `clifford_matrix` accepts; a sequence is converted one batch at a time.
    """
    from .group import _matrix_stack

    k = int(compiled.k)
    answers: list[Any] = []
    if isinstance(targets, np.ndarray) and (targets.ndim != 3 or targets.shape[1:] != (2 * k, 2 * k)):
        raise ValueError("targets must have shape [q, 2k, 2k]")
    step = _batch_size(k)
    for start in range(0, len(targets), step):
        remaining_sec()
        batch = _matrix_stack(targets[start : start + step], k)
        answers.extend(compiled.membership_many(batch, threads=threads, seconds=seconds))
    return answers


def _gate_words(compiled: Any, gates: Sequence[Any], *, threads: int) -> tuple[dict[str, Any], list[str], list[str]]:
    """`(words, found, unexpanded)` of target gates in any form against one compiled group."""
    from .group import ResourceLimit

    labels = [gate if isinstance(gate, str) else f"gate[{i}]" for i, gate in enumerate(gates)]
    if len(set(labels)) != len(labels):
        raise ValueError("target gate names must be distinct")
    words: dict[str, Any] = {}
    unexpanded: list[str] = []
    for name, answer in zip(labels, _membership_batches(compiled, gates, threads=threads), strict=True):
        words[name] = None
        if answer.member and answer.word is not None:
            try:
                words[name] = answer.word.runs()
            except ResourceLimit:
                unexpanded.append(name)
    unexpanded_set = set(unexpanded)
    return words, [name for name in labels if words[name] is not None or name in unexpanded_set], unexpanded


def _undecided_logical_group(
    status: str, error: str, group: Any, spec: CodeSpec | None, timing: dict[str, float]
) -> dict[str, Any]:
    """The `timeout`/`undecided` result of `find_logical_group`: every documented key, no group."""
    out: dict[str, Any] = {
        "status": status,
        "error": error,
        "group": group,
        "kind": None if spec is None else spec.kind_resolved,
        "n": None if spec is None else int(spec.n or 0),
        "k": None if spec is None else int(spec.k or 0),
        "order": None,
        "generator_count": None,
        "generators": None,
        "group_scope": None,
        "full_clifford_group": None,
        "abelian": None,
        "element_orders": None,
        "exponent": None,
        "gates": {},
        "gates_found": [],
        "logical_basis": None,
        "statistics": None,
        "timing": timing,
    }
    out["family_counts"] = None
    if group == "automorphism":
        out.update(automorphism_order=None, logical_actions=None)
    return out


# The gate families whose exported gates generate each searchable logical group.
_LOGICAL_GROUP_FAMILIES: dict[str, tuple[GateFamily, ...]] = {
    "automorphism": ("swap-transversal",),
    "transversal": ("fold", "transversal-clifford"),
    "clifford": ("swap-transversal", "transversal-clifford", "fold"),
}


_SELECTABLE_FAMILIES: tuple[GateFamily, ...] = ("swap-transversal", "transversal-clifford", "fold")


_FOLD_PLANE_SELECTORS = ("z", "x", "y", "code-z", "code-x", "code-y", "mixed")


# Share of the time left that the low-weight stage of a gate group's
# automorphism search may take: the fold search and the compilation follow.
_GATE_GROUP_SEARCH_SHARE = 0.25


def _group_selection(group: object) -> tuple[tuple[GateFamily, ...], list[str] | None]:
    """The families a `group` argument needs, and its selectors (`None` for a named group)."""
    if isinstance(group, str):
        if group not in _LOGICAL_GROUP_FAMILIES:
            raise ValueError(f"unknown group {group!r}; choose one of: {', '.join(_LOGICAL_GROUP_FAMILIES)}")
        return _LOGICAL_GROUP_FAMILIES[group], None
    selectors = [str(item) for item in cast(Sequence[object], group)]
    if not selectors or not all(isinstance(item, str) for item in cast(Sequence[object], group)):
        raise ValueError("a group selection is a non-empty list of family names, fold planes or gate ids")
    used: set[str] = set()
    for item in selectors:
        family, _, rest = item.partition(":")
        if family not in _SELECTABLE_FAMILIES:
            raise ValueError(
                f"unknown group selector {item!r}; use a family ({', '.join(_SELECTABLE_FAMILIES)}), "
                "'fold:<plane>' or a gate id '<family>:<gate>'"
            )
        if rest and not rest.isdigit() and not (family == "fold" and rest in _FOLD_PLANE_SELECTORS):
            raise ValueError(
                f"unknown group selector {item!r}; fold planes are {', '.join(_FOLD_PLANE_SELECTORS)}, "
                "gate ids are '<family>:<index>'"
            )
        used.add(family)
    return tuple(family for family in _SELECTABLE_FAMILIES if family in used), selectors


def _select_rows(rows: list[dict[str, Any]], selectors: Sequence[str]) -> list[dict[str, Any]]:
    """The gate rows a selector list names; an unknown gate id raises."""
    ids = {row["id"] for row in rows}
    for item in selectors:
        if item.partition(":")[2].isdigit() and item not in ids:
            raise ValueError(f"no generator has the id {item!r}; the ids are listed in a result's 'generators'")

    def chosen(row: dict[str, Any]) -> bool:
        for item in selectors:
            family, _, rest = item.partition(":")
            if row["family"] != family:
                continue
            if not rest or row["id"] == item or (family == "fold" and row.get("fold_plane") == rest):
                return True
        return False

    return [row for row in rows if chosen(row)]


def _public_generator_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The gate rows without their logical matrices."""
    return [{key: value for key, value in row.items() if key != "uact"} for row in rows]


def _family_logical_group(
    spec: CodeSpec,
    group: _AutomorphismGroup,
    families: Sequence[GateFamily],
    selectors: Sequence[str] | None,
    *,
    seed: int,
    threads: int,
    limits: Any | None,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    """Compile the logical group generated by the exported gates of `families`.

    The finished families of a reused gate result are taken as they are; the
    others are computed from `group` (`_run_gate_families`). A group that
    holds the whole automorphism and fold families needs no fold class-member
    closure: the class representatives and the automorphism gates generate
    every fold gate, so the closure is skipped (and the class members of a
    reused fold family are left out) unless an automorphism generator was
    dropped. Every exported gate, or the gates `selectors` name, is converted
    to its logical symplectic matrix and one stabilizer chain is compiled;
    when the fold closure compiled the chain of the whole fold family, that
    chain is extended instead. Returns the `k`/`logical_basis`/`group_scope`/
    `family_counts` fields, the compiled `LogicalGroup` and the gate rows
    (`id`, `family`, `uact`, `physical_ops`, `logical_ops`) its generator ids
    refer to. The scope is `"full-code-group"` when the automorphism group is
    certified, no generator was dropped, the selectors (if any) name whole
    families and, with `fold`, the fold search was complete (and, without the
    automorphism gates, the class-member closure finished). Above
    `MAX_LOGICAL_QUBITS` logical qubits it raises `ResourceLimit`, which the
    callers report as an undecided group.
    """
    from . import group as group_module
    from .group import Limits, LogicalGroup, ResourceLimit

    k = int(spec.k or 0)
    if k > group_module.MAX_LOGICAL_QUBITS:
        raise ResourceLimit(
            f"the gate families' logical group is compiled as a stabilizer chain of at most "
            f"{group_module.MAX_LOGICAL_QUBITS} logical qubits; the code has k = {k}"
        )
    whole = set(families) if selectors is None else {item for item in selectors if ":" not in item}
    options = _GateOptions(family_orders=False, seed=seed, threads=threads, strict=True)
    gates: dict[str, Any] = {}
    for family in families:
        block = None if family == "fold" else _reusable_family(spec, group, family, options)
        if block is not None:
            gates[family] = block
    stage = _GateStage(spec, group, threads=threads)
    _run_gate_families(stage, [f for f in families if f not in gates and f != "fold"], gates, {}, options)
    # The automorphism gates and the fold class representatives generate every fold gate.
    skip_closure = {"swap-transversal", "fold"} <= whole and not _dropped_generators(gates["swap-transversal"])
    if "fold" in families:
        # A reused family with its closure serves either way: class members are left out when skipped.
        block = _reusable_family(spec, group, "fold", replace(options, fold_closure=True))
        if block is None and skip_closure:
            block = _reusable_family(spec, group, "fold", replace(options, fold_closure=False))
        if block is not None:
            gates["fold"] = block
        else:
            _run_gate_families(stage, ["fold"], gates, {}, replace(options, fold_closure=not skip_closure))
    rows, bases, dropped = _clifford_gate_rows(gates, families, k, class_members=not skip_closure)
    if len({(b["lx"], b["lz"]) for b in bases}) > 1:
        raise RuntimeError("gate families disagree on the logical basis")
    complete = group.certified and not dropped
    if "fold" in families:
        fold = gates["fold"]
        # With the automorphism gates in the group the class representatives
        # suffice; on their own the fold gates also need the class-member closure.
        covered = fold.get("derived_search_complete") is True and (
            "swap-transversal" in families or fold.get("logical_closure_complete") is True
        )
        complete = complete and covered
    if selectors is not None:
        rows = _select_rows(rows, selectors)
        complete = complete and all(":" not in item for item in selectors)
    compile_limits = Limits() if limits is None else limits
    compiled = None
    chain = stage.fold_chain
    fold_ids = [row["id"] for row in rows if row["family"] == "fold"]
    if chain is not None and "fold" in whole and chain.generator_count == len(fold_ids):
        # The closure's chain holds every fold gate, in row order: extend it by the other gates.
        others = [row for row in rows if row["family"] != "fold"]
        chain.generator_ids = tuple(fold_ids)
        try:
            if others:
                chain.extend(
                    np.array([row["uact"] for row in others], dtype=np.uint8),
                    generator_ids=[row["id"] for row in others],
                    limits=compile_limits,
                )
            chain._discovery_complete = complete
            compiled = chain
        except ResourceLimit:
            remaining_sec()  # a passed deadline is a timeout; otherwise compile afresh
    if compiled is None:
        stack = np.zeros((len(rows), 2 * k, 2 * k), dtype=np.uint8)
        for position, row in enumerate(rows):
            stack[position] = row["uact"]
        compiled = LogicalGroup(
            stack, k=k, generator_ids=[row["id"] for row in rows], limits=compile_limits, discovery_complete=complete
        )
    info = {
        "k": k,
        "logical_basis": bases[0] if bases else _basis_text(np.asarray(spec.l_symp, dtype=np.uint8), spec),
        "group_scope": "full-code-group" if complete else "uncertified",
        "family_counts": {family: _family_count(gates[family], family, skip_closure) for family in families},
        "generator_count": len(rows),
    }
    return info, compiled, rows


def _dropped_generators(block: Mapping[str, Any]) -> bool:
    """Whether a family skipped a generator for a reason other than being a duplicate."""
    return any(
        not str(item.get("reason", "")).startswith("duplicate") for item in block.get("skipped_generators") or []
    )


def _family_count(block: Mapping[str, Any], family: str, skip_closure: bool) -> int:
    """The number of gates a family contributes, class members left out when the closure is skipped."""
    if family == "fold" and skip_closure:
        return sum(1 for gate in block.get("gates") or [] if gate.get("candidate_source") != "class_member")
    return int(block.get("count", 0))


def _supplied_logical_group(
    spec: CodeSpec, generators: Sequence[Any], limits: Any | None
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    """Compile the logical group generated by circuit generators checked on the code.

    Returns the same `(info, compiled, rows)` as `_family_logical_group`;
    the generators' logical actions refer to the code's exact tableau basis,
    which `info["logical_basis"]` records.
    """
    from .group import Limits, LogicalGroup, _checked_generator_rows
    from ..quantum.pauli_tableau import _build_exact_tableau_context

    context = _build_exact_tableau_context(spec.s_symp, spec.l_symp)
    n, k = int(cast(int, context["n"])), int(cast(int, context["k"]))
    rows = _checked_generator_rows(generators, context)
    tableau = np.asarray(context["T"], dtype=np.uint8) & 1
    basis = np.vstack([tableau[n - k : n], tableau[2 * n - k :]])
    stack = np.zeros((len(rows), 2 * k, 2 * k), dtype=np.uint8)
    for position, row in enumerate(rows):
        stack[position] = row["uact"]
        row["physical_ops"] = normalize_json_value(row["physical_ops"])
        row["logical_ops"] = normalize_json_value(row["logical_ops"])
    compiled = LogicalGroup(
        stack, k=k, generator_ids=[row["id"] for row in rows], limits=Limits() if limits is None else limits
    )
    info = {
        "k": k,
        "logical_basis": _basis_text(basis, spec),
        "group_scope": "uncertified",
        "family_counts": {"supplied": len(rows)},
        "generator_count": len(rows),
    }
    return info, compiled, rows


def _verified_runs(verdict: Any) -> tuple[list[tuple[str, int]] | None, str | None]:
    """The runs of a verified member word.

    `(runs, None)` for a member with a verified word, `(None, error)` when its
    word is withheld, else `(None, None)`.
    """
    from .group import ResourceLimit

    if not (verdict.member and verdict.word_verified and verdict.word is not None):
        return None, None
    try:
        return verdict.word.runs(), None
    except ResourceLimit as exc:  # the decision stands; only the witness is withheld
        return None, str(exc)


def _clifford_verdict(
    target: Any,
    verdict: Any,
    word: tuple[list[tuple[str, int]] | None, str | None],
    physical_by_id: Mapping[str, Any],
    logical_by_id: Mapping[str, Any],
    k: int,
) -> dict[str, Any]:
    """One Clifford target's membership fields: verdict, verified word (`_verified_runs`) and the composed circuits."""
    from .group import _pauli_frame, _word_ops

    result: dict[str, Any] = {
        "gate": target,
        "member": bool(verdict.member),
        "word": None,
        "word_verified": bool(verdict.word_verified),
    }
    runs, error = word
    if error is not None:
        result["word_error"] = error
    if runs is None:
        return result
    physical = _word_ops(runs, physical_by_id)
    logical = _word_ops(runs, logical_by_id)
    result.update(
        word=runs,
        physical_ops=normalize_json_value(physical),
        logical_ops=normalize_json_value(logical),
        pauli_frame=normalize_json_value(_pauli_frame(logical, target, k)),
    )
    return result


def _membership_stopped(out: dict[str, Any], status: str, error: str) -> dict[str, Any]:
    """An undecided membership result: no verdict, no group."""
    stopped = {**out, **_NO_VERDICT, "status": status, "error": error}
    if "results" in stopped:
        stopped["results"] = [{**entry, "member": None, "word": None} for entry in stopped["results"]]
    return stopped


# The membership fields an undecided result resets.
_NO_VERDICT: dict[str, Any] = {"member": None, "word": None, "group_scope": None, "order": None}


def _undecided_membership(group: Any, targets: Sequence[Any], *, batch: bool, k: int | None) -> dict[str, Any]:
    """The `logical_gate_membership` fields before a verdict: every documented key, no group."""
    out: dict[str, Any] = {
        "status": None,
        "group": group,
        "group_scope": None,
        "order": None,
        "k": k,
        "logical_basis": None,
        "family_counts": None,
        "generators": None,
    }
    if batch:
        out["results"] = [{"gate": normalize_json_value(t), "member": None, "word": None} for t in targets]
    else:
        out.update(gate=normalize_json_value(targets[0]), member=None, word=None)
    return out


def _clifford_gate_rows(
    gates: dict[str, Any], families: Sequence[str], k: int, *, class_members: bool = True
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Exported Clifford-family gates as `{id, family, uact, physical_ops, logical_ops}` rows.

    Fold rows add `fold_plane`; without `class_members` the fold gates the
    class-member closure added are left out. Also returns the families'
    logical bases and whether any generator was dropped for a reason other
    than being a duplicate (the group is then only a subgroup of the family).
    """
    from .group import clifford_matrix

    rows: list[dict[str, Any]] = []
    bases: list[dict[str, Any]] = []
    dropped = False
    for family in families:
        block = gates[family]
        bases.append({key: block["logical_basis"][key] for key in ("lx", "lz", "aligned_to_input")})
        dropped = dropped or _dropped_generators(block)
        for g in block["gates"]:
            remaining_sec()
            if family == "fold" and not class_members and g.get("candidate_source") == "class_member":
                continue
            row = {
                "id": g["id"],
                "family": family,
                "uact": clifford_matrix(g["logical_ops"], k),
                "physical_ops": g["physical_ops"],
                "logical_ops": g["logical_ops"],
            }
            if family == "fold":
                row["fold_plane"] = g["fold_plane"]
            rows.append(row)
    return rows, bases, dropped


# One term of diagonal target text: controls, a phase symbol and qubit groups.
_DIAGONAL_TERM_RE = re.compile(
    r"(?P<controls>C*)(?P<symbol>W[0-9]+/[0-9]+|[ZSTU][0-9]*)(?P<groups>(?:\[[0-9]+(?:,[0-9]+)*\])+)"
)


def _diagonal_target_cp(gate: str, orbit: np.ndarray, level: int) -> np.ndarray:
    """CP vector of diagonal gate text on the logical `orbit` at Clifford-hierarchy `level`.

    The text is a sequence of terms `C...C<phase>[q,...][q,...]` (spaces
    are ignored): the phase is `Z`, `S`, `T` or `U` with an optional power
    or `W<num>/<exp>`, each `C` declares one control, and each qubit group
    lists the controls and the target, all distinct. Terms are summed
    exactly per qubit set as phases `num / 2**den` of a full turn, so
    `T4[0]` is `Z[0]`. A phase `1 / 2**d` on `m` qubits is a level
    `d + m - 1` gate; a target above `level` raises `ValueError`. Only the
    gate's own terms are expanded.

    Raises:
        ValueError: The text is malformed, or a group's arity differs from
            its declared controls, repeats a qubit or leaves the code.
    """
    from fractions import Fraction

    from .._linalg._integer_matrix import ZMat
    from ..quantum.css_logical import _phase_term_groups
    from ..quantum.depth_one import action2CP

    level = _positive_index(level, name="level")
    if level > 60:
        raise ValueError(f"Clifford-hierarchy level must be at most 60; got {level}")
    text = gate.upper().replace(" ", "")
    if "X" in text:
        raise ValueError(f"diagonal targets have no X part: {gate!r}")
    if "-" in text:
        raise ValueError(f"diagonal target {gate!r} has a negative qubit index")
    exponents = {"Z": 1, "S": 2, "T": 3, "U": 4}
    terms: dict[frozenset[int], Fraction] = {}
    position = 0
    for match in _DIAGONAL_TERM_RE.finditer(text):
        if match.start() != position:
            break
        position = match.end()
        symbol = match.group("symbol")
        controls = len(match.group("controls"))
        if symbol[0] == "W":
            num_text, sep, den_text = symbol[1:].partition("/")
            if not sep or not den_text:
                raise ValueError(f"malformed diagonal target {gate!r}")
            num_val = int(num_text)
            den_val = int(den_text)
            if den_val < 0:
                raise ValueError(f"malformed diagonal target {gate!r}")
            if num_val == 0:
                turn = Fraction(0)
            else:
                tz = (abs(num_val) & -abs(num_val)).bit_length() - 1
                eff_den = max(0, den_val - tz)
                # Non-negative numerators in `text` have at most ~4*len(text) bits, so an
                # exponent beyond `min(4096, level + 4 * len(text))` cannot cancel to `<= level`.
                if eff_den > min(4096, level + 4 * len(text)):
                    raise ValueError(
                        f"target {gate!r} needs Clifford-hierarchy level {eff_den + controls}, above {level}"
                    )
                turn = Fraction(num_val >> min(tz, den_val), 1 << eff_den)
        else:
            turn = Fraction(int(symbol[1:] or 1), 2 ** exponents[symbol[0]])
        turn %= 1
        for group in _phase_term_groups(match.group(0), match.group("groups"), controls):
            qubits = frozenset(group)
            terms[qubits] = (terms.get(qubits, Fraction(0)) + turn) % 1
    if not text or position != len(text):
        raise ValueError(f"malformed diagonal target {gate!r}")
    # A phase 1/2**d on m qubits is a level d + m - 1 gate.
    needed = max((phase.denominator.bit_length() - 1 + len(q) - 1 for q, phase in terms.items() if phase), default=1)
    if needed > level:
        raise ValueError(f"target {gate!r} needs Clifford-hierarchy level {needed}, above {level}")
    units = 1 << (level + 1)  # phases in units of a 2**(level + 1)-th turn
    scaled = {qubits: phase * units for qubits, phase in terms.items() if phase}
    k = int(orbit.shape[1]) if orbit.ndim == 2 else 0
    if any(max(qubits) >= k for qubits in terms):
        raise ValueError(f"target {gate!r} acts on a logical qubit outside 0..{k - 1}")
    orbit_bool = np.asarray(orbit, dtype=bool)
    phases_arr = np.zeros(int(orbit_bool.shape[0]), dtype=np.int64)
    for qubits, value in scaled.items():
        mask = np.all(orbit_bool[:, tuple(qubits)], axis=1)
        phases_arr[mask] = (phases_arr[mask] + int(value)) % units
    phases = (phases_arr // 2).tolist()
    return np.asarray(action2CP(orbit, ZMat(phases), units // 2), dtype=np.int64)  # type: ignore[no-untyped-call]


def _diagonal_logical_data(spec: CodeSpec, level: int, *, threads: int, tmp_dir: str | None = None) -> Any:
    """The transversal diagonal logical actions of a CSS code at one Clifford-hierarchy level (built once per call).

    `threads` follows the shared policy: 0 and -1 resolve to a count.
    """
    from ..quantum.css_logical import CommMethodData
    from ..runtime._thread_budget import _resolve_worker_threads

    if spec.SX is None or spec.LX is None:
        raise ValueError("diagonal targets need a CSS code (kind='css')")
    return CommMethodData(
        spec.SX, spec.LX, spec.SZ, int(level), compact=False, threads=_resolve_worker_threads(threads), tmp_dir=tmp_dir
    )


def _diagonal_membership(spec: CodeSpec, gate: str, level: int, data: Any) -> dict[str, Any]:
    """Transversal diagonal membership: the target's logical phase vector against the CSS-logical span.

    `data` holds the code's diagonal logical actions (`_diagonal_logical_data`).
    """
    from ..quantum.css_logical import _howell_residue, _z2str

    modulus = 1 << int(level)
    out: dict[str, Any] = {
        "member": None,
        "level": int(level),
        "k": int(np.asarray(spec.LX).shape[0]),
        "order": None,
        "logical_basis": _basis_text(np.asarray(spec.l_symp, dtype=np.uint8) & 1, spec),
        "group_scope": None,
    }
    if data.get("logical_action_representation") != "dense_cp_v1":
        out["error"] = "the logical actions are stored compactly at this size; diagonal membership is undecided"
        return out
    target = _diagonal_target_cp(gate, np.asarray(data["V"], dtype=np.int64), int(level))
    actions = np.asarray(data["q_list"], dtype=np.int64)
    if not actions.size and out["k"]:
        # Every CSS code with logical qubits has transversal logical Z, so an
        # empty action list means the backend did not cover this input.
        out["error"] = "the diagonal backend returned no logical actions for this code; membership is undecided"
        return out
    if actions.size:
        residual, coeff = _howell_residue(actions, target, modulus)
    else:
        residual, coeff = target, np.zeros(0, dtype=np.int64)
    member = not np.any(np.mod(np.asarray(residual).reshape(-1), modulus))
    out["member"] = bool(member)
    out["group_scope"] = "full-code-group"
    if member:
        physical = np.mod(np.asarray(coeff).reshape(-1) @ np.asarray(data["K_L"], dtype=np.int64), modulus)
        out["word"] = _z2str(physical, modulus).strip()
    return out


# The automorphism helpers a logical-group or membership search launches under a deadline.
_LOGICAL_AUT_HELPERS = ("automorphisms", "desauto", "graph_aut")


def find_logical_group(
    code: CodeInput,
    *,
    kind: CodeKind = "auto",
    group: LogicalGroupName | Sequence[str] = "automorphism",
    automorphisms: Mapping[str, Any] | npt.ArrayLike | str | os.PathLike[str] | None = None,
    gates: Literal["standard"] | Sequence[CliffordGate] | None = "standard",
    element_limit: int = 10_000,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    tmp_dir: str | os.PathLike[str] | None = None,
    timeout_sec: float | None = None,
    low_weight_method: LowWeightMethod | None = None,
    stab_target: int | None = None,
    limits: Limits | None = None,
    decompose: bool = True,
    engine_options: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Compile the logical Clifford group generated by a code's gates.

    Logical actions are evaluated in `logical_basis` modulo logical Paulis.

    Args:
        code: CSS or symplectic code input accepted by `find_code_automorphisms`.
        kind: `"auto"`, `"css"` or `"qpcm"` (raw symplectic matrices require `"qpcm"`).
        group: `"automorphism"`, `"transversal"` (fold plus transversal-clifford),
            `"clifford"` (all three), or a sequence of family, fold-plane or gate-ID selectors.
        automorphisms: Reusable automorphism result or external `3n` permutations
            validated as a subgroup (`None` runs a search).
        gates: `"standard"` to test single- and two-qubit standard Cliffords, a
            sequence of `CliffordGate` targets, or `None` to skip target queries.
        element_limit: Maximum group order for computing an element-order histogram.
        seed: Random seed for the automorphism search.
        threads: Worker thread limit (`0` uses available CPUs, `-1` all hardware threads).
        tmp_dir: Scratch directory (`None` uses the system temporary directory).
        timeout_sec: Whole-call deadline in seconds (`None` or `0` is unbounded).
        low_weight_method: Automorphism-search low-weight method (`None` selects `"random-ge"`).
        stab_target: Consecutive stable low-weight batches to stop (`None` or `0` disables stability stopping).
        limits: Stabilizer-chain compilation bounds (`None` derives from available memory).
        decompose: When `True` (default), decompose direct-sum codes in the automorphism search.
        engine_options: Backend and certification options for the automorphism search.

    Returns:
        Result dictionary with `status` (`"ok"`, `"undecided"` or `"timeout"`),
        `group`, `order`, `k`, `n`, `group_scope`, `logical_basis`,
        `full_clifford_group`, `abelian`, `generators`, `gates` (target name to
        verified `(generator_id, power)` word or `None`) and `gates_found`.

    Raises:
        ValueError: A code, selector or option is invalid.
    """
    # The call owns its deadline from input resolution on: a deadline that
    # passes in any stage returns the timeout result; an enclosing
    # caller's deadline propagates to that caller.
    # Option-only checks run before any input is resolved.
    _reject_reused_search_controls(automorphisms, low_weight_method, stab_target, decompose, engine_options)
    resolved: CodeSpec | None = None
    label: Any = group if isinstance(group, str) else list(group)
    with own_deadline(timeout_sec) as own:
        # Check the automorphism helpers only when running an automorphism search.
        if automorphisms is None:
            check_helpers_before_timer(timeout_sec, _LOGICAL_AUT_HELPERS, tmp_dir=tmp_dir)
        try:
            seed = _seed_option(seed)
            _threads_option(threads)
            element_limit = _nonnegative_index(element_limit, name="element_limit")
            spec = resolved = _resolve_code_input(code, kind=kind)
            if spec.kind_resolved not in ("css", "qpcm") or spec.s_symp is None:
                raise ValueError("find_logical_group needs a stabilizer code (kind='css' or kind='qpcm')")
            spec = _with_logical_basis(spec)
            families, selectors = _group_selection(group)
            if isinstance(gates, str) and gates != "standard":
                raise ValueError("gates must be 'standard', a sequence of target gates or None")
            from .group import ResourceLimit

            timing: dict[str, float] = {}
            started = time.perf_counter()
            try:
                info, compiled, rows = _logical_stage(
                    spec,
                    families,
                    selectors,
                    automorphisms=automorphisms,
                    seed=seed,
                    threads=threads,
                    tmp_dir=_path_text(tmp_dir),
                    low_weight_method=low_weight_method,
                    stab_target=stab_target,
                    decompose=decompose,
                    limits=limits,
                    timing=timing,
                    engine_options=engine_options,
                )
                if compiled is None and info.get("logical_order_method"):
                    # k above the compiled group's limit: the order only.
                    order_only = {**_undecided_logical_group("ok", "", label, spec, timing), **info}
                    del order_only["error"]
                    return order_only
                if compiled is None:
                    undecided = _undecided_logical_group(info["status"], info["error"], label, spec, timing)
                    # A finished search keeps its logical actions; the group stays unset.
                    undecided.update({key: value for key, value in info.items() if key != "group_scope"})
                    return undecided
                info = {"group": label, **info}
                if group != "automorphism":
                    info["generators"] = _public_generator_rows(rows)
                out: dict[str, Any] = {**info, "timing": timing}
                rem = remaining_sec()
                desc_sec = (
                    compiled._limits.seconds
                    if rem is None
                    else (rem if compiled._limits.seconds is None else min(float(compiled._limits.seconds), float(rem)))
                )
                out.update(compiled.describe(element_limit=int(element_limit), seconds=desc_sec))
                if not out["full_clifford_group"] and info["group_scope"] != "full-code-group":
                    out["full_clifford_group"] = None
                out["statistics"] = compiled.statistics()
                stage = time.perf_counter()
                words: dict[str, Any] = {}
                found: list[str] = []
                query_threads = _query_threads(threads, int(compiled.k))
                if gates == "standard":
                    report = compiled.standard_gates(None, threads=query_threads)
                    words, found = dict(report.gates), report.found
                    unexpanded = list(report.unexpanded)
                elif gates is not None:
                    words, found, unexpanded = _gate_words(compiled, list(gates), threads=query_threads)
                else:
                    unexpanded = []
                if unexpanded:
                    out["gates_unexpanded"] = unexpanded
                if group == "automorphism":
                    out["generators"] = _automorphism_generator_rows(
                        rows, {str(gid) for word in words.values() if word for gid, _ in word}
                    )
                timing["gates_sec"] = round(time.perf_counter() - stage, 6)
                remaining_sec()  # the whole answer is inside the deadline
            except (DeadlineExceeded, ResourceLimit) as exc:
                if isinstance(exc, DeadlineExceeded) and not own:
                    raise
                timing["total_sec"] = round(time.perf_counter() - started, 6)
                status = "timeout" if _deadline_passed(exc) else "undecided"
                undecided = _undecided_logical_group(status, str(exc), label, spec, timing)
                undecided["statistics"] = getattr(exc, "statistics", None)
                return undecided
            out["gates"] = words
            out["gates_found"] = found
            timing["total_sec"] = round(time.perf_counter() - started, 6)
            return out
        except DeadlineExceeded as exc:
            if not own:
                raise
            return _undecided_logical_group("timeout", str(exc), label, resolved, {})


def _reject_reused_search_controls(
    automorphisms: object,
    low_weight_method: object,
    stab_target: object,
    decompose: object,
    engine_options: Mapping[str, object] | None = None,
) -> None:
    """Validate `decompose` (a built-in bool) and reject search controls with reused automorphisms.

    Reused automorphisms run no search, so `low_weight_method`, `stab_target`,
    `engine_options` and `decompose=False` raise with them, as in
    find_code_gates; `decompose`, on by default, has nothing to split.
    """
    _decompose_option(decompose)
    if automorphisms is None:
        return
    controls = {
        "low_weight_method": low_weight_method,
        "stab_target": stab_target,
        "engine_options": engine_options or None,
        "decompose=False": None if decompose else False,
    }
    unused = [name for name, value in controls.items() if value is not None]
    if unused:
        verb = "applies" if len(unused) == 1 else "apply"
        raise ValueError(f"{', '.join(unused)} {verb} to the automorphism search; reused automorphisms run none")


def _reject_search_options(search_options: Mapping[str, bool], reason: str, *, applies: bool = False) -> None:
    """Raise `ValueError` naming the set automorphism-search options unless the search runs (`applies`)."""
    named = [name for name, given in search_options.items() if given]
    if named and not applies:
        raise ValueError(f"{', '.join(named)} configure the automorphism search; {reason}")


def _logical_generators_membership(
    gate: CliffordGate | None,
    *,
    gates: Sequence[CliffordGate] | np.ndarray | None,
    group: object,
    search_options: Mapping[str, bool],
    kind: str,
    k: int | None,
    limits: Limits | None,
    threads: int = 0,
    timeout_sec: float | None,
) -> dict[str, Any]:
    """`logical_gate_membership` without a code: the group of the logical generators in `group`."""
    from .group import _generated_group_contains

    if kind != "auto":
        raise ValueError("kind needs a code; code=None tests logical generators")
    _reject_search_options(search_options, "code=None tests logical generators")
    if isinstance(group, str):
        raise ValueError("code=None needs group= a sequence of logical generators")
    result = _generated_group_contains(
        cast(Any, group), gate, elements=gates, k=k, limits=limits, threads=threads, timeout_sec=timeout_sec
    )
    order = result.pop("group_order")
    return {"status": result.pop("status"), "group": "supplied", "order": order, **result}


def logical_gate_membership(
    code: CodeInput | None,
    gate: CliffordGate | None = None,
    *,
    gates: Sequence[CliffordGate] | np.ndarray | None = None,
    group: LogicalGroupName | Sequence[str] | Sequence[CircuitPair] | Sequence[CliffordGate] | npt.ArrayLike = (
        "automorphism"
    ),
    automorphisms: Mapping[str, Any] | npt.ArrayLike | str | os.PathLike[str] | None = None,
    kind: CodeKind = "auto",
    k: int | None = None,
    level: int = 3,
    seed: int = DEFAULT_SEED,
    threads: int = 0,
    tmp_dir: str | os.PathLike[str] | None = None,
    timeout_sec: float | None = None,
    low_weight_method: LowWeightMethod | None = None,
    stab_target: int | None = None,
    limits: Limits | None = None,
    decompose: bool = True,
    engine_options: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Test logical-gate membership and return a verified decomposition.

    Clifford targets are compared modulo logical Paulis; diagonal text targets
    (such as `"T[0]"`) are compared up to global phase.

    Args:
        code: CSS or symplectic code input, or `None` to test a group of supplied
            logical generators.
        gate: Single target gate (name, circuit, symplectic matrix, or diagonal
            text with `group="transversal"`); mutually exclusive with `gates`.
        gates: Batch of target gates sharing one compilation (`[q, 2k, 2k]`
            arrays accepted when `code=None`); mutually exclusive with `gate`.
        group: `"automorphism"`, `"transversal"`, `"clifford"`, family/gate-ID
            selectors, `CircuitPair` generators, or logical generators when `code=None`.
        automorphisms: Reusable automorphism result or external `3n` permutations
            (`None` runs a search when needed).
        kind: `"auto"`, `"css"` or `"qpcm"` (raw symplectic matrices require `"qpcm"`).
        k: Logical qubit count when `code=None` (`None` infers `k` from matrix shapes).
        level: Clifford-hierarchy level for diagonal text targets with `group="transversal"`.
        seed: Random seed for the automorphism search.
        threads: Worker thread limit (`0` uses available CPUs, `-1` all hardware threads).
        tmp_dir: Scratch directory (`None` uses the system temporary directory).
        timeout_sec: Whole-call deadline in seconds (`None` or `0` is unbounded).
        low_weight_method: Automorphism-search low-weight method (`None` selects `"random-ge"`).
        stab_target: Consecutive stable low-weight batches to stop (`None` or `0` disables stability stopping).
        limits: Stabilizer-chain compilation bounds (`None` derives from available memory).
        decompose: When `True` (default), decompose direct-sum codes in the automorphism search.
        engine_options: Backend and certification options for the automorphism search.

    Returns:
        Result dictionary with `status` (`"ok"`, `"undecided"` or `"timeout"`),
        `group`, `order`, `k`, and either `gate`, `member` (`True`, `False` or
        `None`) and `word` (plus `physical_ops`, `logical_ops`, `pauli_frame`
        for code circuits) or `results` for batch `gates` queries.

    Raises:
        ValueError: A target, generator or option is invalid for the selected group.

    Example:
        >>> import autkit
        >>> code = ([[1, 1, 1, 1]], [[1, 1, 1, 1]])
        >>> r = autkit.logical_gate_membership(code, "CNOT_(0,1)", group="transversal")
        >>> print(r["member"], r["order"])
        True 720
        >>> autkit.logical_gate_membership(None, "CNOT_(0,1)", group=["H_1", "CZ_(0,1)"], k=2)["word"]
        [(0, 1), (1, 1), (0, 1)]
    """
    batch = gates is not None
    if batch == (gate is not None):
        raise ValueError("pass exactly one of gate and gates")
    level = _positive_index(level, name="level")
    if level > 60:
        raise ValueError(f"Clifford-hierarchy level must be at most 60; got {level}")
    seed = _seed_option(seed)
    _threads_option(threads)
    _decompose_option(decompose)
    search_options = {
        "automorphisms": automorphisms is not None,
        "seed": seed != DEFAULT_SEED,
        "tmp_dir": tmp_dir is not None,
        "low_weight_method": low_weight_method is not None,
        "stab_target": stab_target is not None,
        "engine_options": bool(engine_options),
        "decompose=False": decompose is False,
    }
    if code is None:
        return _logical_generators_membership(
            gate, gates=gates, group=group, search_options=search_options, kind=kind, k=k, limits=limits,
            threads=threads, timeout_sec=timeout_sec,
        )  # fmt: skip
    if k is not None:
        raise ValueError("k applies to code=None; a code fixes its logical qubit count")
    targets: list[Any] = list(cast(Sequence[Any], gates)) if batch else [gate]
    from .group import _circuit_generators, _is_circuit_generator

    selection = group if isinstance(group, str) else list(cast(Sequence[Any], group))
    has_circuits = not isinstance(selection, str) and any(map(_is_circuit_generator, selection))
    _reject_search_options(search_options, "circuit generators run no automorphism search", applies=not has_circuits)
    _reject_reused_search_controls(automorphisms, low_weight_method, stab_target, decompose, engine_options)
    label = "supplied" if has_circuits else selection
    # The call owns its deadline from input resolution on: a deadline that
    # passes in any stage returns the timeout result; an enclosing
    # caller's deadline propagates to that caller.
    # A one-shot target has no serialisable label until read under the deadline.
    labels = [None if isinstance(t, Iterator) else t for t in targets]
    out = _undecided_membership(label, labels, batch=batch, k=None)
    with own_deadline(timeout_sec) as own:
        try:
            from .group import ResourceLimit, _gate_ops, clifford_matrix

            families, selectors = ((), None) if has_circuits else _group_selection(selection)
            spec = _resolve_code_input(code, kind=kind)
            if spec.kind_resolved not in ("css", "qpcm") or spec.s_symp is None:
                raise ValueError("logical_gate_membership needs a stabilizer code (kind='css' or kind='qpcm')")
            spec = _with_logical_basis(spec)
            supplied = _circuit_generators(selection, n_qubits=int(spec.n or 0)) if has_circuits else None
            k = int(spec.k or 0)
            out["k"] = k
            for i, target in enumerate(targets):
                if isinstance(target, Iterator):
                    # Save the circuit for both membership and signed Pauli replay.
                    targets[i] = _gate_ops(target, k)
                    entry = out["results"][i] if batch else out
                    entry["gate"] = normalize_json_value(targets[i])
            diagonal = [isinstance(target, str) and "[" in target for target in targets]
            if any(diagonal) and group != "transversal":
                raise ValueError("diagonal targets such as 'T[0]' are tested against group='transversal'")
            clifford = [t for t, diag in zip(targets, diagonal, strict=True) if not diag]
            if not clifford and targets:
                _reject_search_options(
                    {
                        "low_weight_method": low_weight_method is not None,
                        "stab_target": stab_target is not None,
                        "engine_options": bool(engine_options),
                        "decompose=False": decompose is False,
                    },
                    "diagonal targets run no automorphism search",
                )
            needed_helpers: list[str] = []
            if any(diagonal):
                needed_helpers.append("css_logical_comm")
            if clifford and supplied is None and automorphisms is None:
                needed_helpers.extend(_LOGICAL_AUT_HELPERS)
            if needed_helpers:
                check_helpers_before_timer(timeout_sec, tuple(needed_helpers), tmp_dir=tmp_dir)
            # Every target is checked before the search; one batch is kept so small calls do not rebuild it.
            first_batch: list[np.ndarray] = []
            step = _batch_size(k)
            for position, target in enumerate(clifford):
                if position % 1024 == 0:
                    remaining_sec()
                mat = clifford_matrix(target, k)
                if position < step:
                    first_batch.append(mat)

            try:
                verdicts: list[dict[str, Any]] = []
                if clifford or not targets:
                    if supplied is not None:
                        info, compiled, rows = _supplied_logical_group(spec, supplied, limits)
                    else:
                        info, compiled, rows = _logical_stage(
                            spec,
                            families,
                            selectors,
                            automorphisms=automorphisms,
                            seed=seed,
                            threads=threads,
                            tmp_dir=_path_text(tmp_dir),
                            low_weight_method=low_weight_method,
                            stab_target=stab_target,
                            decompose=decompose,
                            limits=limits,
                            timing={},
                            engine_options=engine_options,
                        )
                        if compiled is None:
                            stop_status = info["status"] if info.get("status") in ("timeout", "failed") else "undecided"
                            if info.get("order") is not None:
                                out["order"] = info["order"]
                            out.update(
                                k=info.get("k", out["k"]),
                                logical_basis=info.get("logical_basis", out["logical_basis"]),
                                group_scope=info.get("group_scope", out["group_scope"]),
                                family_counts=info.get("family_counts", out["family_counts"]),
                            )
                            return _membership_stopped(
                                out,
                                stop_status,
                                str(info.get("error") or f"stabilizer chain unsupported for k={k}"),
                            )
                    automorphism_group = "logical_actions" in info
                    out.update(
                        k=info["k"],
                        logical_basis=info["logical_basis"],
                        group_scope=info["group_scope"],
                        family_counts=info["family_counts"],
                        order=compiled.order,
                    )
                    if clifford:
                        q_threads = _query_threads(threads, k)
                        remaining_sec()
                        answers = compiled.membership_many(np.array(first_batch, dtype=np.uint8), threads=q_threads)
                        if len(clifford) > step:
                            answers.extend(_membership_batches(compiled, clifford[step:], threads=q_threads))
                        words = [_verified_runs(answer) for answer in answers]
                    else:
                        answers, words = [], []
                    if automorphism_group:
                        # The generator rows the members' words name.
                        rows = _automorphism_generator_rows(
                            rows, {gid for runs, _error in words if runs for gid, _ in runs}
                        )
                    out["generators"] = _public_generator_rows(rows)
                    physical_by_id = {row["id"]: row["physical_ops"] for row in rows}
                    logical_by_id = {row["id"]: row["logical_ops"] for row in rows}
                    verdicts = [
                        _clifford_verdict(target, answer, word, physical_by_id, logical_by_id, k)
                        for target, answer, word in zip(clifford, answers, words, strict=True)
                    ]
                next_verdict = iter(verdicts)
                results: list[dict[str, Any]] = []
                diagonal_data = (
                    _diagonal_logical_data(spec, int(level), threads=threads, tmp_dir=_path_text(tmp_dir))
                    if any(diagonal)
                    else None
                )
                for target, diag in zip(targets, diagonal, strict=True):
                    if diag:
                        remaining_sec()
                        result = {
                            "gate": target,
                            **_diagonal_membership(spec, str(target), int(level), cast(Any, diagonal_data)),
                        }
                    else:
                        result = next(next_verdict)
                    results.append(result)
                if not clifford and targets:
                    all_decided = all(r.get("member") is not None for r in results)
                    out.update(
                        logical_basis=_basis_text(np.asarray(spec.l_symp, dtype=np.uint8) & 1, spec)
                        if spec.l_symp is not None
                        else None,
                        group_scope="full-code-group" if all_decided else None,
                        level=int(level),
                    )
                remaining_sec()  # the whole answer, witnesses included, is inside the deadline
            except (DeadlineExceeded, ResourceLimit) as exc:
                if isinstance(exc, DeadlineExceeded) and not own:
                    raise
                status = "timeout" if _deadline_passed(exc) else "undecided"
                return _membership_stopped(out, status, str(exc))
            out["status"] = "ok" if all(r.get("member") is not None for r in results) else "undecided"
            if batch:
                for entry, result in zip(out["results"], results, strict=True):
                    result.pop("gate")
                    entry.update(result)
            else:
                single = results[0]
                single.pop("gate", None)
                out.update(single)
            return out
        except DeadlineExceeded as exc:
            if not own:
                raise
            return _membership_stopped(out, "timeout", str(exc))
