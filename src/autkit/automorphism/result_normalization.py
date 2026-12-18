"""Normalize engine orders, generators, outcomes and certificate evidence."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .leon_compat import order_from_text
from .result import (
    CODE_PREDICATE_GROUP_SCOPE,
    COMPLETE_RESTRICTED_GROUP_SCOPES,
    RESTRICTED_ACTION_SCOPES,
    SearchCertificate,
    SearchOutcome,
    _whole_group_errors,
    code_predicate_proves_group,
    complete_invariant_scope_matches_metric,
)

_MAX_CAPTURED_GENERATORS = 1_000_000
_MAX_ORDER_BACKENDS = 64
_MAX_EVIDENCE_BLOCKS = 4096


def _bounded_generator_list(value: object) -> list[Any]:
    """Own a bounded built-in generator sequence without iterable callbacks."""
    if type(value) is list:
        if len(value) > _MAX_CAPTURED_GENERATORS:
            raise ValueError(f"engine returned more than {_MAX_CAPTURED_GENERATORS} generators")
        return list.copy(value)
    if type(value) is tuple:
        if len(value) > _MAX_CAPTURED_GENERATORS:
            raise ValueError(f"engine returned more than {_MAX_CAPTURED_GENERATORS} generators")
        return list(value)
    raise TypeError("engine generators must be a built-in list or tuple")


def _orders_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the per-backend `{method: order}` map, or `{}`."""
    orders = payload.get("orders")
    if orders is not None:
        if type(orders) is not dict:
            raise TypeError("engine orders must be a built-in dict")
        if len(orders) > _MAX_ORDER_BACKENDS:
            raise ValueError(f"engine orders exceed the {_MAX_ORDER_BACKENDS}-backend bound")
        output: dict[str, Any] = {}
        for key, value in dict.items(orders):
            if type(key) is not str:
                raise TypeError("engine order backend names must be built-in strings")
            output[key] = value
        if output:
            return output
    # Engines without the common `orders` map report their final answer
    # under `constrained` (the tripled QPCM engine) or `intersection`.
    derived: dict[str, Any] = {}
    for key in ("constrained", "intersection"):
        sub = payload.get(key)
        if isinstance(sub, Mapping) and type(sub) is not dict:
            raise TypeError(f"engine {key} payload must be a built-in dict")
        if type(sub) is dict and sub.get("order") is not None:
            derived[key] = sub["order"]
    return derived


def _canonical_order_token(order: Any) -> str:
    parsed = _order_int(order)
    if parsed is not None:
        return str(parsed)
    return order.strip() if type(order) is str else f"invalid-order:{type(order).__name__}"


def _orders_consistent(payload: dict[str, Any]) -> bool | None:
    """Return whether every reported canonical/backend order agrees."""
    for key in ("orders_consistent", "orders_match"):
        if key in payload:
            explicit = _optional_bool(payload.get(key))
            if explicit is False:
                return False
    orders = _orders_dict(payload)
    if not orders:
        for key in ("orders_consistent", "orders_match"):
            if key in payload:
                return _optional_bool(payload.get(key))
        return None
    evidence = {_canonical_order_token(value) for value in orders.values()}
    if payload.get("order") is not None:
        evidence.add(_canonical_order_token(payload["order"]))
    return len(evidence) <= 1


def _extract_order(payload: dict[str, Any]) -> Any:
    """Return a canonical order only when all reported evidence agrees."""
    orders = _orders_dict(payload)
    if _orders_consistent(payload) is False:
        return None
    if payload.get("order") is not None:
        return payload["order"]
    if orders:
        return next(iter(orders.values()))
    return None


def _backend_order_scopes(payload: dict[str, Any]) -> dict[str, str | None]:
    orders = _orders_dict(payload)
    if not orders:
        return {}
    fallback_scopes = {
        "constrained": "constrained-tripled-structure",
        "intersection": "intersection-with-iii-subgroup",
    }
    out: dict[str, str | None] = {}
    for backend in orders:
        scope = None
        sub = payload.get(backend)
        if isinstance(sub, Mapping) and type(sub) is not dict:
            raise TypeError(f"engine {backend} payload must be a built-in dict")
        if type(sub) is dict:
            for key in ("desauto_result_scope", "automorphism_result_scope", "result_scope", "scope"):
                value = sub.get(key)
                if value is not None and type(value) is not str:
                    raise TypeError(f"engine {backend} scope must be a built-in string")
                if value:
                    scope = value
                    break
        out[backend] = scope or fallback_scopes.get(backend)
    return out


def _extract_generators(payload: dict[str, Any]) -> list[Any]:
    gens = payload.get("generators")
    return [] if gens is None else _bounded_generator_list(gens)


def _order_int(order: Any) -> int | None:
    if type(order) is int and not isinstance(order, bool):
        return order if order >= 0 else None
    if type(order) is not str or not order or not order.isascii() or not order.isdecimal():
        return None
    return order_from_text(order)


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"true", "yes", "1"}:
            return True
        if token in {"false", "no", "0"}:
            return False
    return None


def _proof_bool(value: Any) -> bool | None:
    """Admit only literal transport booleans as certificate evidence."""
    return value if type(value) is bool else None


def _first_proof_bool(payload: dict[str, Any], *keys: str) -> bool | None:
    for key in keys:
        if key in payload:
            return _proof_bool(payload.get(key))
    return None


_EVIDENCE_CHILD_KEYS = (
    "low_weight",
    "automorphism_search",
    "search",
    "low_weight_feed",
    "engine_payload",
    "base",
    "automorphisms",
    "constrained",
    "intersection",
)


def _iter_evidence_blocks(payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield bounded metadata dictionaries without visiting large row arrays."""
    if type(payload) is not dict:
        raise TypeError("engine payload must be a built-in dict")
    pending = [payload]
    seen: set[int] = set()
    while pending:
        if len(seen) >= _MAX_EVIDENCE_BLOCKS:
            raise ValueError(f"engine evidence exceeds the {_MAX_EVIDENCE_BLOCKS}-block bound")
        block = pending.pop()
        marker = id(block)
        if marker in seen:
            continue
        seen.add(marker)
        yield block
        for key in _EVIDENCE_CHILD_KEYS:
            child = block.get(key)
            if isinstance(child, Mapping) and type(child) is not dict:
                raise TypeError(f"engine evidence block {key!r} must be a built-in dict")
            if type(child) is dict:
                pending.append(child)


def _payload_timed_out(payload: dict[str, Any]) -> bool:
    """Detect an operation that timed out, without walking large row arrays.

    Only an engine that reports `status="timeout"` timed out. A low-weight
    search stopped by its time cutoff (`low_weight_stop_reason="timeout"`,
    `low_weight_timeout_status="search-cutoff"`) reports `status="ok"`:
    its rows are a truncated, usable result.
    """

    def timed_out(block: dict[str, Any]) -> bool:
        value = block.get("status", "")
        status = value.strip().lower().replace("_", "-") if type(value) is str else ""
        return status in {"timeout", "timed-out"}

    return any(timed_out(block) for block in _iter_evidence_blocks(payload))


def _search_outcome(payload: dict[str, Any], *, orders_consistent: bool | None = None) -> SearchOutcome:
    if _payload_timed_out(payload):
        return SearchOutcome.TIMEOUT
    raw_status = payload.get("status", "")
    status = raw_status.strip().lower().replace("_", "-") if type(raw_status) is str else ""
    if status in {"failed", "error", "killed"} or status.startswith(("failed-", "error-")):
        return SearchOutcome.FAILED
    if status in {"not-applicable", "not-requested", "skipped"} or status.startswith("skipped-"):
        return SearchOutcome.NOT_APPLICABLE
    if status and status not in {"ok", "success", "completed"}:
        return SearchOutcome.PARTIAL
    if orders_consistent is False:
        return SearchOutcome.PARTIAL
    errors = payload.get("errors")
    if isinstance(errors, Mapping) and type(errors) is not dict:
        raise TypeError("engine errors must be a built-in dict")
    if type(errors) is dict and len(errors) > 0:
        return SearchOutcome.PARTIAL
    return SearchOutcome.OK


def _generator_capture_truncation(payload: dict[str, Any], generators: list[Any]) -> bool | None:
    """Return tri-state evidence that generator/order capture was truncated.

    `False` is earned only from an explicit complete/not-truncated assertion.
    Absence or malformed evidence remains `None` and therefore cannot
    certify a full group. A count mismatch or capped order proves failure, but
    a matching emitted count does not prove that emission itself was complete.
    """
    complete_evidence = False
    malformed_evidence = False
    block = payload
    for key in ("generators_possibly_truncated", "generators_truncated"):
        if key not in block:
            continue
        evidence = _proof_bool(block.get(key))
        if evidence is True:
            return True
        if evidence is False:
            complete_evidence = True
        else:
            malformed_evidence = True
    if "generator_capture_complete" in block:
        capture_complete = _proof_bool(block.get("generator_capture_complete"))
        if capture_complete is False:
            return True
        if capture_complete is True:
            complete_evidence = True
        else:
            malformed_evidence = True
    for key in ("order_schreier_sims_capped", "aut_order_capped"):
        if key not in block:
            continue
        capped = _proof_bool(block.get(key))
        if capped is True:
            return True
        if capped is None:
            malformed_evidence = True
    for key in ("generator_count", "generator_count_parsed"):
        if key not in block:
            continue
        count = _order_int(block.get(key))
        if count is None:
            malformed_evidence = True
            continue
        if count != len(generators):
            return True
    return False if complete_evidence and not malformed_evidence else None


def _generator_order_evidence_incomplete(payload: dict[str, Any], generators: list[Any]) -> bool:
    """Return whether explicit evidence proves generator/order truncation."""
    return _generator_capture_truncation(payload, generators) is True


def _order_exact(payload: dict[str, Any], order: Any, generators: list[Any]) -> bool | None:
    if _generator_order_evidence_incomplete(payload, generators):
        return False
    parsed = _order_int(order)
    if parsed is not None and parsed > 1 and not generators:
        return False
    explicit = _first_proof_bool(
        payload,
        "returned_generator_order_exact",
    )
    if explicit is not None:
        return explicit
    order_basis = payload.get("order_basis", "")
    if type(order_basis) is str and order_basis.strip().lower() == "generators":
        return True if parsed is not None else None
    if parsed == 1 and not generators:
        return True
    return None


def _invariant_metric(payload: dict[str, Any]) -> str | None:
    # Desauto completion is a statement about the exact rows dispatched to a
    # binary column-permutation backend. Do not infer that metric from the
    # producer's headline metric: a block-support producer can still require
    # raw-Hamming closure at the backend boundary.
    if "desauto_invariant_rows_complete" in payload or "desauto_invariant_rows_scope" in payload:
        raw = payload.get("desauto_invariant_metric", "")
        value = raw.strip().lower().replace("_", "-") if type(raw) is str else ""
        return value if value in {"hamming", "block-support"} else None
    for key in (
        "invariant_metric",
        "resolved_weight_metric",
        "weight_count_metric",
        "tb_weight_count_metric",
    ):
        raw = payload.get(key, "")
        value = raw.strip().lower().replace("_", "-") if type(raw) is str else ""
        if value in {"hamming", "block-support"}:
            return value
    return None


def _invariant_scope(payload: dict[str, Any]) -> str | None:
    for key in ("desauto_invariant_rows_scope", "graph_invariant_rows_scope", "invariant_rows_scope"):
        raw = payload.get(key, "")
        value = raw.strip() if type(raw) is str else ""
        if value:
            return value
    if (
        _first_proof_bool(payload, "graph_invariant_rows_complete") is True
        and _first_proof_bool(payload, "graph_support_proves_full_code_automorphism_result") is True
    ):
        return "complete-graph-support-invariant"
    return None


def _complete_invariant_scope(scope: str | None) -> bool:
    scope_norm = scope.strip().lower() if type(scope) is str else ""
    return complete_invariant_scope_matches_metric(scope_norm, "hamming") or complete_invariant_scope_matches_metric(
        scope_norm,
        "block-support",
    )


def _metric_matches_invariant_scope(metric: str | None, scope: str | None) -> bool:
    scope_norm = scope.strip().lower() if type(scope) is str else ""
    return complete_invariant_scope_matches_metric(scope_norm, metric)


def _invariant_completeness_evidence(payload: dict[str, Any]) -> tuple[bool | None, bool]:
    """Return the public verdict and whether its representation is scoped."""
    for key in ("desauto_invariant_rows_complete", "graph_invariant_rows_complete"):
        if key in payload:
            value = _proof_bool(payload.get(key))
            return value, value is not None
    if "invariant_rows_complete" in payload:
        value = _proof_bool(payload.get("invariant_rows_complete"))
        return value, bool(value is not None and _invariant_scope(payload))
    # `completion_exact` alone is a low-weight search statement.  It does not
    # identify the invariant metric/backend scope used by the exact group
    # backend and therefore cannot become invariant-row completeness here.
    return None, False


def _invariant_completeness_proof(payload: dict[str, Any]) -> str | None:
    """The finalizer's name for the proof that the invariant classes are complete."""
    for prefix in ("desauto_", ""):
        if payload.get(f"{prefix}invariant_completeness_verified") is True:
            raw = payload.get(f"{prefix}invariant_completeness_verification")
            return raw if type(raw) is str and raw.strip() else None
    return None


def _certificate_from_payload(
    payload: dict[str, Any],
    *,
    order: Any,
    generators: list[Any],
    orders_consistent: bool | None,
    outcome: SearchOutcome,
) -> SearchCertificate:
    generator_truncation = _generator_capture_truncation(payload, generators)
    backend_exact = _first_proof_bool(payload, "exact_backend")
    generators_preserve = _first_proof_bool(
        payload,
        "generators_preserve_original_code",
        "code_generators_validated",
        "validated_result",
    )
    if generators_preserve is None and _order_int(order) == 1 and not generators and generator_truncation is False:
        generators_preserve = True
    invariant_complete, invariant_scoped = _invariant_completeness_evidence(payload)
    invariant_span = _first_proof_bool(
        payload,
        "desauto_invariant_rows_span_input_rank",
        "graph_supplied_rows_span_input_rank",
        "graph_support_generated_spans_input_rank",
        "invariant_rows_span_input_rank",
        "completion_spans_input_rank",
    )
    metric = _invariant_metric(payload)
    invariant_scope = _invariant_scope(payload)
    block_applied = _first_proof_bool(
        payload,
        "desauto_block_constraint_applied",
        "block_constraint_applied",
    )
    block_verified = _first_proof_bool(
        payload,
        "desauto_block_constraint_verified",
        "block_constraint_verified",
    )
    tb_value = payload.get("tb")
    tb = tb_value if type(tb_value) is int and not isinstance(tb_value, bool) and tb_value >= 1 else None
    tb_malformed = "tb" in payload and tb is None
    raw_block_scope = payload.get("desauto_block_semantics_scope", "")
    block_semantics_scope = raw_block_scope.strip().lower() if type(raw_block_scope) is str else ""
    if block_applied is None and tb is not None and tb <= 1:
        block_applied = False
    block_required: bool | None
    if tb_malformed:
        block_required = None
    elif tb is not None:
        block_required = tb > 1
    elif block_semantics_scope == "flat_no_blocks":
        block_required = False
    elif (
        block_semantics_scope in {"qubit_blocks_constrained", "unconstrained_column_permutation"}
        or block_applied is True
    ):
        block_required = True
    else:
        block_required = None
    order_exact = _order_exact(payload, order, generators)
    backend_full_claim = _first_proof_bool(
        payload,
        "complete_code_automorphism_result",
        "full_code_automorphism_certified",
    )
    evidence = {
        "backend_exact_for_supplied_structure": backend_exact,
        "generators_preserve_original_code": generators_preserve,
        "invariant_rows_complete": invariant_complete,
        "invariant_rows_span_input_rank": invariant_span,
        "invariant_metric": metric,
        "invariant_rows_scope": invariant_scope,
        "block_constraint_applied": block_applied,
        "block_constraint_required": block_required,
        "block_constraint_verified": block_verified,
        "returned_generator_order_exact": order_exact,
        "generators_truncated": generator_truncation,
    }
    # The one predicate behind every scope that names a whole group: the full code group, and each restricted
    # action's group (`certifies_whole_group`, which `exact=True` reads).
    finished = bool(
        invariant_scoped
        and (_order_int(order) or 0) >= 1
        and orders_consistent is not False
        and outcome is SearchOutcome.OK
    )
    proved_whole = bool(finished and not _whole_group_errors(evidence))
    full_certified = bool(backend_full_claim is True and proved_whole)

    # The scope names the group, whichever backend computed it: an engine's
    # restricted action (two-block, classical block) first, then the
    # stabilizer the evidence establishes. A whole stabilizer needs its
    # complete generator capture and exact order. A restricted action's
    # whole-group scope stands only on the evidence that proves the full
    # group, for the action its search encoding names.
    action_scope = payload.get("result_scope")
    whole_group = generator_truncation is False and order_exact is True and outcome is SearchOutcome.OK
    unconstrained = block_required is True and not (block_applied is True and block_verified is True)
    restricted_whole = COMPLETE_RESTRICTED_GROUP_SCOPES.get(action_scope) if type(action_scope) is str else None
    if full_certified:
        scope = "complete-code-automorphism-group"
    elif orders_consistent is False:
        scope = "conflicting-backend-results"
    elif restricted_whole is not None:
        encoding, subgroup_scope = restricted_whole
        scope = str(action_scope) if proved_whole and payload.get("search_encoding") == encoding else subgroup_scope
    elif action_scope in RESTRICTED_ACTION_SCOPES:
        scope = str(action_scope)
    elif finished and code_predicate_proves_group(evidence):
        scope = CODE_PREDICATE_GROUP_SCOPE
    elif not whole_group:
        scope = (
            "validated-subgroup-of-code-automorphisms" if generators_preserve is True else "unclassified-search-result"
        )
    elif unconstrained and backend_exact is True:
        scope = "stabilizer-of-unconstrained-column-permutations"
    elif generators_preserve is True and backend_exact is True:
        scope = (
            "stabilizer-of-completed-invariant-rows"
            if invariant_complete is True
            else "stabilizer-of-supplied-invariant-rows"
        )
    elif generators_preserve is True:
        scope = "validated-subgroup-of-code-automorphisms"
    elif backend_exact is True:
        scope = "exact-stabilizer-of-supplied-structure"
    else:
        scope = "unclassified-search-result"

    reasons: list[str] = []
    if not full_certified:
        if outcome is SearchOutcome.TIMEOUT:
            reasons.append("search timed out with partial evidence")
        elif outcome is SearchOutcome.FAILED:
            reasons.append("search failed")
        if orders_consistent is False:
            reasons.append("backend orders disagree")
        if backend_full_claim is not True:
            reasons.append("backend did not certify full-code completeness")
        if backend_exact is not True:
            reasons.append("exactness for the supplied structure is not established")
        if generators_preserve is not True:
            reasons.append("returned-generator preservation is not established")
        if invariant_complete is not True:
            reasons.append("invariant-row completeness is not established")
        if invariant_span is not True:
            reasons.append("invariant-row rank span is not established")
        if not invariant_scoped or not _complete_invariant_scope(invariant_scope):
            reasons.append("invariant-row completeness lacks a certified backend scope")
        if metric is None:
            reasons.append("invariant-row metric is not established")
        elif _complete_invariant_scope(invariant_scope) and not _metric_matches_invariant_scope(
            metric, invariant_scope
        ):
            reasons.append("invariant-row metric contradicts the certified backend scope")
        if block_required is None:
            reasons.append("block semantics are not established")
        elif block_required and block_applied is not True:
            reasons.append("required block constraint was not applied")
        elif block_required and block_verified is not True:
            reasons.append("required block constraint was not verified")
        elif block_required is False and block_applied is not False:
            reasons.append("an unrequired block constraint changed the searched group")
        if order_exact is not True:
            reasons.append("exact order of the returned group is not established")
        if generator_truncation is not False:
            reasons.append("complete generator capture is not established")
        if (_order_int(order) or 0) < 1:
            reasons.append("canonical group order is not established")

    return SearchCertificate(
        backend_exact_for_supplied_structure=backend_exact,
        generators_preserve_original_code=generators_preserve,
        invariant_rows_complete=invariant_complete,
        invariant_rows_span_input_rank=invariant_span,
        invariant_metric=metric,
        invariant_rows_scope=invariant_scope,
        block_constraint_applied=block_applied,
        block_constraint_required=block_required,
        block_constraint_verified=block_verified,
        returned_generator_order_exact=order_exact,
        full_code_automorphism_certified=full_certified,
        scope=scope,
        reason_not_complete=None if full_certified else "; ".join(dict.fromkeys(reasons)),
        generators_truncated=generator_truncation,
        invariant_completeness_proof=_invariant_completeness_proof(payload) if invariant_complete is True else None,
    )


@dataclass(frozen=True, slots=True)
class _NormalizedAutomorphismModel:
    values: dict[str, Any]
    certificate: SearchCertificate
    outcome: SearchOutcome

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize the already-computed normalization without recomputation."""
        return {**self.values, "certificate": self.certificate.to_dict()}


def _normalized_automorphism_model(payload: dict[str, Any]) -> _NormalizedAutomorphismModel:
    """Compute canonical order, outcome, and certificate exactly once."""
    order = _extract_order(payload)
    generators = _extract_generators(payload)
    exactness_keys = (
        "exact_backend",
        "validated_result",
        "complete_code_automorphism_result",
    )
    exactness = {key: _proof_bool(payload[key]) for key in exactness_keys if key in payload} or None
    declared_count = payload.get("generator_count")
    gen_count = (
        declared_count
        if type(declared_count) is int and not isinstance(declared_count, bool) and declared_count >= 0
        else len(generators)
    )
    orders = _orders_dict(payload)
    orders_out: dict[str, str | None] = {}
    for method, value in orders.items():
        parsed_order = _order_int(value)
        orders_out[method] = None if parsed_order is None else str(parsed_order)
    consistent = _orders_consistent(payload)
    if consistent is False and payload.get("generators") is None:
        gen_count = len(generators)
    outcome = _search_outcome(payload, orders_consistent=consistent)
    validated = _proof_bool(payload.get("validated_result"))
    # The opt-in supplied-rows stabilizer is the group of the rows alone, whose
    # generators need not preserve the code (`group_scope="supplied-rows-stabilizer"`).
    if validated is not True and payload.get("graph_supplied_rows_stabilizer") is not True:
        # Generators that fail validation define no group: no order, and a
        # search that otherwise finished has failed.
        order = None
        if outcome is SearchOutcome.OK:
            outcome = SearchOutcome.FAILED
    certificate = _certificate_from_payload(
        payload,
        order=order,
        generators=generators,
        orders_consistent=consistent,
        outcome=outcome,
    )
    order_int = _order_int(order)
    values = {
        "order": None if order_int is None else str(order_int),
        "order_int": order_int,
        "generator_count": int(gen_count),
        "generators": generators,
        "validated": validated,
        "exactness": exactness,
        # Per-backend orders and whether they agree, so a cross-backend
        # disagreement stays visible beside the resolved single order.
        "orders": orders_out or None,
        "order_scopes": _backend_order_scopes(payload) or None,
        "orders_consistent": consistent,
    }
    return _NormalizedAutomorphismModel(values=values, certificate=certificate, outcome=outcome)


def certificate_scope(payload: Mapping[str, Any]) -> str:
    """The public certificate scope of an engine payload, the same on every backend."""
    return _normalized_automorphism_model(dict(payload)).certificate.scope


def invariant_rows_scope(payload: Mapping[str, Any]) -> str | None:
    """The invariant-row scope the certificate of an engine payload states."""
    return _invariant_scope(dict(payload))


def _normalize_automorphisms(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the stable mutable automorphism block for internal consumers."""
    return _normalized_automorphism_model(payload).to_public_dict()


def _set_group_scope(block: dict[str, Any], *, search_encoding: str | None = None) -> None:
    """Label a normalized automorphism block by what its certificate proves.

    `full-code-group` when the certificate proves the code's whole group;
    under `search_encoding="two_block"` or `"qubit_permutation"` the scope of
    the certificate that proves that action's group whole
    (`complete-two-block-group`, `complete-qubit-permutation-group`);
    otherwise `uncertified`: verified code automorphisms that no certificate
    proves to be all of them. A block without an order names no group
    (unvalidated generators leave the order unset): its scope is `None`.
    """
    from .result import certifies_whole_group

    certificate = block.get("certificate")
    if block.get("order") is None:
        scope = None
    elif isinstance(certificate, dict) and certificate.get("full_code_automorphism_certified") is True:
        scope = "full-code-group"
    elif isinstance(certificate, dict) and certifies_whole_group(certificate, search_encoding=search_encoding):
        scope = str(certificate["scope"])
    else:
        scope = "uncertified"
    block["group_scope"] = scope
