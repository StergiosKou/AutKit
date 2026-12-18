"""Brouwer-Zimmermann low-weight classes with a completeness certificate.

The native core (`src/cpp/core/low_weight/bz_low_weight.hpp`) packs
information sets I_1, I_2, ... of the code, f_j of whose columns no earlier
set holds, and enumerates every message of weight at most p_j on the
systematic generator of each. A codeword it did not produce has more than
p_j ones on every I_j, so at least `LB = sum_j max(0, p_j + 1 - (k - f_j))`
ones on the pairwise disjoint fresh columns. The core raises the p_j until
`LB - 1` reaches the heaviest of the lightest classes spanning the code, and
returns those classes, then complete.

`verify_bz_certificate` is the invariant finalizer's independent check of
that claim: it recomputes the bound from the information sets and message
weights against the prepared code, checks every returned row is within it,
and checks the returned classes against codewords it can name itself.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

import numpy as np

from .._linalg.gf2_rref import gf2_permutations_preserve_rowspace, gf2_rank, gf2_rref_basis, rref_packed_inplace
from .._linalg.packing import LITTLE_U64, PackedRows, pack_rows, unpack_rows
from ..bindings._runtime import BZ_NATIVE_NOT_BUILT, call_native_extension, load_native
from ..matrix_io import _is_scipy_sparse, _validate_binary_matrix_input
from ._low_weight_common import effective_low_weight_timeout

BZ_LW_MODE = "bz"
"""Public `low_weight_method` value of the Brouwer-Zimmermann lane."""

BZ_TRANSPORT = "bz-generation-then-backend"
"""Transport of in-process BZ rows; only it may carry a BZ completeness claim."""

BZ_COMPLETENESS_PROOF = "brouwer-zimmermann-information-set-bound"
"""Finalizer label of a verified BZ completeness claim."""


BZ_FIRST_SHARE = 0.5
"""Share of the low-weight cutoff a default search spends on BZ certification before random-GE."""

BZ_FIRST_MIN_RANK = 20
"""Rank above which a default search tries BZ first even within `max_exhaustive_rows`."""

_BZ_FIRST: ContextVar[bool] = ContextVar("autkit_bz_first", default=False)
# Seconds the side probes of this call took from the BZ-first share.
_BZ_FIRST_SPENT: ContextVar[float] = ContextVar("autkit_bz_first_spent", default=0.0)
# Single-slot holder for a certified side probe within an active call scope;
# stays `None` outside any scope so direct `select_bz_code` calls never leak.
_BZ_CERTIFIED_PROBE: ContextVar[
    list[tuple[tuple[int, int], bytes, int, object, dict[str, object], PackedRows] | None] | None
] = ContextVar("autkit_bz_certified_probe", default=None)
_BZ_PROBE_CACHE_KEY = ("bz_certified_probe",)


@contextmanager
def bz_first(enabled: bool) -> Iterator[None]:
    """Let the default random-GE searches of this call try BZ certification first."""
    token = _BZ_FIRST.set(bool(enabled))
    spent = _BZ_FIRST_SPENT.set(0.0)
    probe_slot = _BZ_CERTIFIED_PROBE.set([None])
    try:
        yield
    finally:
        _BZ_CERTIFIED_PROBE.reset(probe_slot)
        _BZ_FIRST_SPENT.reset(spent)
        _BZ_FIRST.reset(token)


def _store_certified_probe(
    entry: tuple[tuple[int, int], bytes, int, object, dict[str, object], PackedRows] | None,
) -> None:
    slot = _BZ_CERTIFIED_PROBE.get()
    if slot is not None:
        slot[0] = entry
        return
    from ..automorphism.search_policy import call_cache

    cache = call_cache()
    if cache is not None:
        if entry is None:
            cache.pop(_BZ_PROBE_CACHE_KEY, None)
        else:
            cache[_BZ_PROBE_CACHE_KEY] = entry


def _take_certified_probe() -> tuple[tuple[int, int], bytes, int, object, dict[str, object], PackedRows] | None:
    slot = _BZ_CERTIFIED_PROBE.get()
    if slot is not None:
        entry = slot[0]
        slot[0] = None
        return entry
    from ..automorphism.search_policy import call_cache

    cache = call_cache()
    if cache is not None:
        return cast(
            "tuple[tuple[int, int], bytes, int, object, dict[str, object], PackedRows] | None",
            cache.pop(_BZ_PROBE_CACHE_KEY, None),
        )
    return None


def bz_first_enabled() -> bool:
    """Whether the running call lets default searches try BZ certification first."""
    return _BZ_FIRST.get()


def note_bz_probe_time(seconds: float) -> None:
    """Charge the side probes' time to this call's BZ-first share."""
    _BZ_FIRST_SPENT.set(_BZ_FIRST_SPENT.get() + max(0.0, float(seconds)))


def bz_first_attempt_seconds(low_weight_sec: float) -> float:
    """The BZ-first attempt's time: what the side probes left of `BZ_FIRST_SHARE`.

    `low_weight_sec` is the low-weight time after the probes; the share of the
    cutoff before them bounds probes and attempt together, so the search that
    follows keeps the rest. Zero or less leaves no attempt.
    """
    spent = _BZ_FIRST_SPENT.get()
    return (float(low_weight_sec) + spent) * BZ_FIRST_SHARE - spent


def bz_first_rank_applies(rank: int, max_exhaustive_rows: int) -> bool:
    """Whether a default search of this rank tries BZ first.

    Above `BZ_FIRST_MIN_RANK` the enumeration certifies faster than the whole
    rowspace is enumerated; at most `max_exhaustive_rows` the enumeration
    still follows when BZ stops uncertified.
    """
    return int(rank) > min(int(max_exhaustive_rows), BZ_FIRST_MIN_RANK)


def _bz_native_module() -> Any:
    module = load_native("_bz_lw_native")
    if module is None:
        raise ImportError(BZ_NATIVE_NOT_BUILT)
    return module


def _packed_input(source: Any, memory_budget_mb: int) -> np.ndarray:
    """The packed rows of a validated BZ input (`_validate_binary_matrix_input`), as `uint64` words.

    A SciPy sparse matrix is packed from its stored entries, never made
    dense. Its packed copy, 8 bytes per row for each 64 columns and possibly
    far more than the sparse input holds, counts against `memory_budget_mb`
    (`memory_budget_bytes`): one that alone passes it raises `MemoryError`
    before it is made.
    """
    if not _is_scipy_sparse(source):
        dense = np.asarray(source)
        bits = dense.view(np.uint8) if dense.dtype in (np.int8, np.uint8, np.bool_) else dense.astype(np.uint8)
        return np.ascontiguousarray(pack_rows(np.ascontiguousarray(bits)))
    from ..automorphism.binary_code_helpers import memory_budget_bytes

    rows, cols = (int(value) for value in source.shape)
    words = (cols + 63) // 64
    need, budget = 8 * rows * words, memory_budget_bytes(memory_budget_mb)
    if need > budget:
        raise MemoryError(
            f"the packed rows of a sparse {rows} x {cols} BZ input need {need} bytes, above the memory budget of "
            f"{budget} bytes"
        )
    entries = source.tocoo()
    stored = np.asarray(entries.data) != 0
    row = np.asarray(entries.row)[stored].astype(np.intp)
    col = np.asarray(entries.col)[stored].astype(np.uint64)
    packed = np.zeros((rows, words), dtype=LITTLE_U64)
    np.bitwise_or.at(packed, (row, (col >> np.uint64(6)).astype(np.intp)), np.uint64(1) << (col & np.uint64(63)))
    return packed


def run_bz_low_weight(
    matrix: object,
    *,
    threads: int = 0,
    memory_budget_mb: int = 0,
    timeout_sec: float = 0.0,
    class_count: int = 0,
    max_combinations: int = 0,
    stop_when_infeasible: bool = False,
    image_generators: Sequence[Sequence[int]] | None = None,
    min_target_weight: int = 0,
    infeasible_factor: float = 2.0,
) -> tuple[dict[str, object], PackedRows]:
    """Certified lightest weight classes of the rowspace of `matrix`.

    A SciPy sparse `matrix` is packed from its entries, never made dense; a
    packed copy that alone passes `memory_budget_mb` raises `MemoryError`.

    Returns `(payload, rows)`. When `payload["bz_certified"]` is true, `rows`
    holds every codeword of weight up to the rank frontier (extended to
    `class_count` classes when positive) and `payload["bz_certificate"]`
    carries the evidence `verify_bz_certificate` checks. Otherwise the
    search stopped (`low_weight_stop_reason` is `timeout`, `memory-budget`,
    `combination-limit` or `projected-over-budget`) and `rows` are the codewords found, with no claim.
    `timeout_sec` and `max_combinations` of zero are unbounded.
    `stop_when_infeasible` stops (`projected-over-budget`) once the
    enumeration left, at the rate measured so far, needs more than
    `infeasible_factor` times the time left: twice by default, which lets a
    run with a pessimistic projection go on, and once for a caller that has
    no use for a run that does not finish.

    `image_generators` are column permutations that must be automorphisms of
    the code (checked here; a permutation that is not raises `ValueError`).
    The core then also packs images of its information sets under the group
    they generate, which join the bound without being enumerated, when that
    is cheaper; see `verify_bz_certificate` for why the bound still holds.
    `min_target_weight` certifies every class up to at least that weight.
    """
    source = _validate_binary_matrix_input(matrix, materialize_dense=False)
    cols = int(source.shape[1])
    words = _packed_input(source, memory_budget_mb)
    from ..automorphism.permutation_validation import validate_image_permutation

    # Validated as given: an int() conversion first would accept 1.9 or True as an index.
    images = [
        list(map(int, validate_image_permutation(generator, cols, name="image generator")))
        for generator in (image_generators or [])
    ]
    if images and not _preserve_code(words, cols, images):
        raise ValueError("image_generators must be automorphisms of the code")
    payload, packed = cast(
        "tuple[dict[str, Any], np.ndarray]",
        call_native_extension(
            _bz_native_module().run_bz_low_weight,
            words,
            cols,
            threads=int(threads),
            memory_budget_mb=int(max(0, memory_budget_mb)),
            timeout_sec=float(max(0.0, timeout_sec)),
            class_count=int(max(0, class_count)),
            max_combinations=int(max(0, max_combinations)),
            stop_when_infeasible=bool(stop_when_infeasible),
            image_generators=images,
            min_target_weight=int(max(0, min_target_weight)),
            infeasible_factor=float(infeasible_factor),
            extension_name="autkit._bz_lw_native",
        ),
    )
    payload = dict(payload)
    payload["status"] = "ok"
    rows = PackedRows(np.asarray(packed), cols)
    certified = payload.get("bz_certified") is True
    payload["bz_certificate"] = {
        "rank": int(payload["rank"]),
        "information_sets": [list(map(int, columns)) for columns in payload.pop("bz_information_sets")],
        "fresh_counts": [int(value) for value in payload.pop("bz_fresh_counts")],
        "message_weights": [int(value) for value in payload.pop("bz_message_weights")],
        "lower_bound": int(payload.pop("bz_lower_bound")),
        "certified_weight": int(payload.pop("bz_certified_weight")),
        "class_counts": {str(key): int(value) for key, value in dict(payload["weight_counts"]).items()},
    }
    image_sets = [dict(item) for item in payload.pop("bz_image_sets", [])]
    image_elements = [list(map(int, element)) for element in payload.pop("bz_image_elements", [])]
    if image_sets:
        payload["bz_certificate"]["image_sets"] = [
            {"base": int(item["base"]), "after": int(item["after"]), "element": int(item["element"])}
            for item in image_sets
        ]
        payload["bz_certificate"]["image_elements"] = image_elements
        payload["bz_certificate"]["image_fresh_counts"] = [int(item["fresh"]) for item in image_sets]
    payload["low_weight_method"] = BZ_LW_MODE
    payload["low_weight_used"] = True
    # BZ is an exact completion of its classes: attempted whatever its outcome.
    payload["completion_attempted"] = True
    payload["completion_exact"] = certified
    payload["desauto_invariant_rows_complete"] = certified
    payload["desauto_invariant_metric"] = "hamming"
    payload["desauto_invariant_rows_scope"] = (
        "completed_hamming_weight_classes" if certified else "supplied_or_sampled_rows"
    )
    if not certified:
        bound = payload["bz_certificate"]["certified_weight"]
        payload["desauto_invariant_reason_not_complete"] = (
            f"BZ enumeration stopped ({payload.get('low_weight_stop_reason')}) before its bound {bound} "
            f"reached the target weight {payload.get('bz_target_weight')}"
        )
    return payload, rows


def _packed_matrix_key(matrix: object, memory_budget_mb: int) -> tuple[tuple[int, int], bytes]:
    """The shape and packed rows of a BZ input, identifying a certified probe for reuse; sparse input stays sparse."""
    source = _validate_binary_matrix_input(matrix, materialize_dense=False)
    words = np.ascontiguousarray(_packed_input(source, memory_budget_mb), dtype=LITTLE_U64)
    rows, cols = (int(value) for value in source.shape)
    return (rows, cols), words.tobytes()


def run_bz_feed(
    matrix: object,
    *,
    tb: int,
    threads: int,
    memory_budget_mb: int,
    low_weight_timeout_sec: float | None,
    class_count: int,
    stop_when_infeasible: bool = False,
    image_generators: Sequence[Sequence[int]] | None = None,
    max_combinations: int = 0,
) -> tuple[dict[str, object], PackedRows]:
    """`run_bz_low_weight` under the low-weight time share of a search plan, and `max_combinations` (0: none).

    The classes are Hamming classes, the invariant of the flat and tripled
    layouts; the two-block layout retains block-support classes, so `tb=2`
    raises `ValueError`, and a plan runs `[X|Z]` rows on their tripled lift
    instead (`certification_first.on_tripled_lift`).
    """
    if int(tb) == 2:
        raise ValueError(
            "run_bz_feed certifies Hamming weight classes; the two-block layout (tb=2) retains block-support "
            "classes: run [X|Z] rows on their tripled lift"
        )
    cached = _take_certified_probe()
    timeout_sec = effective_low_weight_timeout(low_weight_timeout_sec)
    if cached is not None and not image_generators:
        shape_key, bytes_key, cached_class_count, cached_runner, cached_payload, cached_rows = cached
        peak_bytes = int(cast(int, cached_payload.get("bz_memory_peak_bytes", 0)))
        combos_used = int(cast(int, cached_payload.get("bz_combinations", 0)))
        probe_time = float(cast(float, cached_payload.get("time_sec", 0.0)))
        mem_ok = int(memory_budget_mb) <= 0 or (int(memory_budget_mb) << 20) >= peak_bytes
        cap_ok = int(max_combinations) <= 0 or combos_used <= int(max_combinations)
        time_ok = timeout_sec <= 0.0 or probe_time <= timeout_sec
        if (
            cached_runner is run_bz_low_weight
            and cached_class_count == int(max(0, class_count))
            and mem_ok
            and cap_ok
            and time_ok
            and _packed_matrix_key(matrix, memory_budget_mb) == (shape_key, bytes_key)
        ):
            payload = dict(cached_payload)
            payload["low_weight_result_transport"] = BZ_TRANSPORT
            payload["tb"] = int(tb)
            return payload, cached_rows
    payload, rows = run_bz_low_weight(
        matrix,
        threads=threads,
        memory_budget_mb=memory_budget_mb,
        timeout_sec=timeout_sec,
        class_count=class_count,
        stop_when_infeasible=stop_when_infeasible,
        image_generators=image_generators,
        max_combinations=int(max_combinations),
    )
    payload["low_weight_result_transport"] = BZ_TRANSPORT
    payload["tb"] = int(tb)
    return payload, rows


BZ_SIDE_PROBE_COMBINATIONS = 1 << 22
"""Combinations each side's probe may enumerate before `select_bz_code` compares projections."""


def dual_admission_bytes(cols: int) -> int:
    """An upper bound on the bytes `gf2_kernel_basis` holds at once for a code of length `cols`.

    Its elimination, dense dual and Howell-form copies peak below 4.2 n^2
    bytes under tracemalloc across lengths 300-4096 and ranks 1 to n - 10;
    the bound adds a margin and a fixed allowance.
    """
    return (9 * int(cols) * int(cols)) // 2 + (1 << 16)


def reduction_admission_bytes(rows: int, cols: int) -> int:
    """An upper bound on the bytes `gf2_rref_basis` holds at once for a `rows` x `cols` input.

    Its packed elimination peaks below 1.3 bytes per entry under tracemalloc
    (2.6 for a single row, where the fixed cost dominates); the bound doubles
    the entries and adds a fixed allowance.
    """
    return 2 * int(rows) * int(cols) + (1 << 16)


def select_bz_code(
    matrix: object,
    *,
    class_count: int = 0,
    threads: int = 0,
    memory_budget_mb: int = 0,
    timeout_sec: float = 0.0,
) -> tuple[Any, dict[str, object]]:
    """The code or its dual, whichever a BZ search certifies more cheaply.

    A code and its dual have the same coordinate automorphism group. The input
    is first reduced to independent rows, from which the dual is built; each
    step runs only when its bound (`reduction_admission_bytes`,
    `dual_admission_bytes`) fits the memory budget and stops at the end of
    `timeout_sec` (zero is unbounded), recorded as `dual_skipped`. Each side
    then runs a probe for the requested `class_count`, the smaller side first,
    bounded by `BZ_SIDE_PROBE_COMBINATIONS`, the budget and an even share of
    the time left, none once the time is spent (`probe_skipped`); the side with
    fewer combinations enumerated plus projected to reach its target wins, the
    code on ties, and with a side unprobed only a certified probe displaces the
    code. The code's probe and the chosen code keep the input rows,
    whose light rows bound its target. Returns the chosen generator matrix
    (the input as given for the code, a SciPy sparse matrix too, which is
    never made dense) and a disclosure of the estimates and of the whole
    probe time.
    """
    from .._linalg.gf2_matmul import gf2_matmul_is_zero
    from ..automorphism.binary_code_helpers import memory_budget_bytes
    from ..quantum.css_code import gf2_kernel_basis
    from ..runtime.deadline import DeadlineExceeded, call_deadline, remaining_sec

    started = time.monotonic()

    def time_left() -> float:
        return float(timeout_sec) - (time.monotonic() - started) if timeout_sec > 0.0 else float("inf")

    code = _validate_binary_matrix_input(matrix, materialize_dense=False)
    rows, cols = (int(value) for value in code.shape)
    budget_bytes = memory_budget_bytes(memory_budget_mb)
    candidates: dict[str, Any] = {"code": code}
    skipped: str | None = None
    code_dimension: int | None = None
    try:
        with call_deadline(timeout_sec if timeout_sec > 0.0 else None):
            if reduction_admission_bytes(rows, cols) > budget_bytes:
                skipped = "memory"
            else:
                # Reduced from its packed rows, which a sparse input is packed into from its entries.
                work = _packed_input(code, memory_budget_mb)
                rank, _pivots = rref_packed_inplace(work, columns=cols)
                basis = unpack_rows(work[:rank], column_count=cols)
                del work
                code_dimension = rank
                if rank < cols:
                    if dual_admission_bytes(cols) + rank * cols > budget_bytes:
                        skipped = "memory"
                    else:
                        from .._linalg.gf2_matmul import GF2MatmulResourceError

                        try:
                            if 2 * rank == cols and gf2_matmul_is_zero(basis, basis.T):
                                skipped = "self-dual"
                            else:
                                candidates["dual"] = np.asarray(gf2_kernel_basis(basis, width=cols), dtype=np.int8)
                        except GF2MatmulResourceError:
                            skipped = "memory"
                del basis
    except DeadlineExceeded:
        remaining_sec()  # the caller's own deadline propagates
        skipped = "timeout"
    _store_certified_probe(None)
    estimates: dict[str, dict[str, object]] = {}
    costs: dict[str, int] = {}
    certified_probes: dict[str, tuple[dict[str, object], PackedRows]] = {}
    best_certified_cost: int | None = None
    probe_skipped: str | None = None
    # The smaller side is probed first: it is the likelier to certify within its share.
    order = list(candidates)
    if code_dimension is not None and "dual" in candidates and cols - code_dimension < code_dimension:
        order.reverse()
    for position, label in enumerate(order):
        candidate = candidates[label]
        left = time_left()
        if left <= 0.0:
            probe_skipped = "timeout"
            break
        # Each side still to probe gets an even share of the time left; once a
        # side has certified in `best_certified_cost` combinations, the other
        # side need not enumerate beyond that cost to decide the winner.
        share = left / (len(candidates) - position)
        probe_cap = (
            BZ_SIDE_PROBE_COMBINATIONS
            if best_certified_cost is None
            else min(BZ_SIDE_PROBE_COMBINATIONS, max(1, best_certified_cost))
        )
        payload, probe_rows = run_bz_low_weight(
            candidate,
            threads=threads,
            memory_budget_mb=memory_budget_mb,
            timeout_sec=share if timeout_sec > 0.0 else 0.0,
            class_count=class_count,
            max_combinations=probe_cap,
        )
        if label == "code" and code_dimension is None:
            code_dimension = int(cast(int, payload["rank"]))
        certified = payload.get("bz_certified") is True
        costs[label] = int(cast(int, payload["bz_combinations"])) + (
            0 if certified else int(cast(int, payload["bz_projected_combinations"]))
        )
        capped = not certified and best_certified_cost is not None and probe_cap < BZ_SIDE_PROBE_COMBINATIONS
        if capped:
            # Stopped at the certified side's cost, so it costs more whatever its projection says.
            costs[label] = max(costs[label], probe_cap + 1)
        if certified:
            certified_probes[label] = (payload, probe_rows)
            best_certified_cost = (
                costs[label] if best_certified_cost is None else min(best_certified_cost, costs[label])
            )
        estimates[label] = {
            "dimension": int(cast(int, payload["rank"])),
            "certified_in_probe": certified,
            "target_weight": int(cast(int, payload["bz_target_weight"])),
            "combinations": costs[label],
        }
        if capped:
            estimates[label]["probe_cap"] = probe_cap
    # With a side left unprobed, only a side its probe certified displaces the code.
    eligible = (
        costs
        if probe_skipped is None
        else {label: cost for label, cost in costs.items() if estimates[label]["certified_in_probe"] is True}
    )
    choice = min(eligible, key=lambda label: (eligible[label], label != "code")) if eligible else "code"
    if choice in certified_probes:
        chosen_shape, chosen_bytes = _packed_matrix_key(candidates[choice], memory_budget_mb)
        cert_payload, cert_rows = certified_probes[choice]
        _store_certified_probe(
            (
                chosen_shape,
                chosen_bytes,
                int(max(0, class_count)),
                run_bz_low_weight,
                cert_payload,
                cert_rows,
            )
        )
    note: dict[str, object] = {
        "applied": choice == "dual",
        "code_dimension": code_dimension,
        "dual_dimension": None if code_dimension is None else cols - code_dimension,
        "code": choice,
        "method": "bz",
        "estimates": estimates,
        "probe_sec": time.monotonic() - started,
    }
    if skipped is not None:
        note["dual_skipped"] = skipped
    if probe_skipped is not None:
        note["probe_skipped"] = probe_skipped
    return candidates[choice], note


def _parse_images(
    certificate: Mapping[str, object], basis: np.ndarray, set_count: int
) -> dict[int, list[tuple[int, np.ndarray]]] | str:
    """The certificate's images keyed by the number of sets before them, or the reason it is malformed.

    Each value lists `(base, element)` pairs in sequence order. Each element
    must be a column permutation that preserves the code, each image's base
    must precede it, and the images must be listed in sequence order.
    """
    raw_sets = certificate.get("image_sets")
    if raw_sets is None:
        return {}
    raw_elements = certificate.get("image_elements")
    if not isinstance(raw_sets, Sequence) or not isinstance(raw_elements, Sequence):
        return "BZ certificate has malformed image sets"
    cols = int(basis.shape[1])
    elements: list[np.ndarray] = []
    for raw in raw_elements:
        element = _int_list(raw)
        if element is None or sorted(element) != list(range(cols)):
            return "BZ certificate has an image element that is not a column permutation"
        elements.append(np.asarray(element, dtype=np.int64))
    if elements and not _preserve_code(pack_rows(np.asarray(basis, dtype=np.uint8)), cols, elements):
        return "BZ certificate has an image element that is not a code automorphism"
    out: dict[int, list[tuple[int, np.ndarray]]] = {}
    previous = 1
    for item in raw_sets:
        if not isinstance(item, Mapping):
            return "BZ certificate has malformed image sets"
        base, after, element = item.get("base"), item.get("after"), item.get("element")
        if any(type(value) is not int for value in (base, after, element)):
            return "BZ certificate has malformed image sets"
        assert isinstance(base, int) and isinstance(after, int) and isinstance(element, int)
        if not 0 <= element < len(elements) or not 0 <= base < after <= set_count or after < previous:
            return "BZ certificate lists its image sets out of order"
        previous = after
        out.setdefault(after, []).append((base, elements[element]))
    return out


def bz_supports_images() -> bool:
    """Whether the built core accepts image generators."""
    module = load_native("_bz_lw_native")
    doc = str(getattr(getattr(module, "run_bz_low_weight", None), "__doc__", "") or "")
    return "image_generators" in doc


def _preserve_code(words: np.ndarray, cols: int, permutations: Sequence[Sequence[int]]) -> bool:
    """Whether every column permutation maps the rowspace of the packed rows `words` onto itself."""
    from ..automorphism.permutation_validation import validate_image_permutation

    candidates = [validate_image_permutation(p, int(cols), name="image generator") for p in permutations]
    basis = np.array(words, dtype=LITTLE_U64, order="C", copy=True)
    rank, pivots = rref_packed_inplace(basis, columns=int(cols))
    if rank == 0 or not candidates:
        return True
    preserved = gf2_permutations_preserve_rowspace(
        words, basis[:rank], np.asarray(pivots, dtype=np.int64), np.stack(candidates).astype(np.int64)
    )
    return bool(np.all(preserved))


def _int_list(value: object) -> list[int] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    out: list[int] = []
    for item in value:
        if type(item) is not int:
            return None
        out.append(item)
    return out


def _systematic_rows(basis: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    """The systematic generator of the rowspace of `basis` on the information set `columns`."""
    cols = int(basis.shape[1])
    chosen = set(columns)
    order = [*columns, *(column for column in range(cols) if column not in chosen)]
    reduced, _pivots = gf2_rref_basis(np.asarray(basis, dtype=np.int8)[:, order])
    out = np.zeros_like(reduced)
    out[:, order] = reduced
    return out


def verify_bz_certificate(
    basis: np.ndarray,
    certificate: Mapping[str, object],
    rows: PackedRows,
    hamming: np.ndarray,
    *,
    defining_rows: np.ndarray | None = None,
    min_certified_weight: int = 0,
) -> tuple[bool, str | None]:
    """Independently check a BZ completeness claim for `rows`; returns `(ok, reason)`.

    `min_certified_weight` also requires the recomputed bound to cover every
    weight up to it.

    `basis` is the RREF basis of the code the rows belong to and `hamming`
    their weights. Each information set must be `k` distinct columns on which
    the basis has rank `k`; the fresh counts and the bound are recomputed
    from the sets alone, and every nonzero row must lie within it. The
    represented class sizes must match the producer's, and every codeword the
    check can name below the heaviest represented class -- the defining rows
    and the systematic rows of each enumerated information set -- must be
    present. The enumeration itself is trusted as in-process kernel output.
    """
    rank, cols = (int(value) for value in basis.shape)
    sets = certificate.get("information_sets")
    message_weights = _int_list(certificate.get("message_weights"))
    if not isinstance(sets, Sequence) or message_weights is None or len(sets) != len(message_weights):
        return False, "BZ certificate has malformed information sets or message weights"
    if certificate.get("rank") != rank:
        return False, "BZ certificate rank differs from the code rank"
    nonzero = hamming[hamming > 0]
    if rank == 0:
        return (not nonzero.size), (None if not nonzero.size else "BZ rows are nonzero in a rank-zero code")
    images = _parse_images(certificate, basis, len(sets))
    if isinstance(images, str):
        return False, images
    seen = np.zeros(cols, dtype=bool)
    bound = 0
    exhaustive = False
    parsed: list[list[int]] = []

    def take(index: np.ndarray, weight: int) -> None:
        # Fresh columns count in the sequence: each set, then its images.
        nonlocal bound, exhaustive
        fresh = int(np.count_nonzero(~seen[index]))
        seen[index] = True
        exhaustive = exhaustive or weight >= rank
        bound += max(0, weight + 1 - (rank - fresh))

    for position, (raw_columns, weight) in enumerate(zip(sets, message_weights, strict=True)):
        columns = _int_list(raw_columns)
        if columns is None or len(columns) != rank or len(set(columns)) != rank or weight < 0:
            return False, "BZ certificate has an information set of the wrong size"
        if min(columns) < 0 or max(columns) >= cols:
            return False, "BZ certificate names a column outside the code"
        index = np.asarray(columns, dtype=np.int64)
        if gf2_rank(np.asarray(basis, dtype=np.int8)[:, index]) != rank:
            return False, "BZ certificate names a column set that is not an information set"
        take(index, weight)
        parsed.append(columns)
        for base, element in images.get(position + 1, []):
            # An automorphism g maps the base set's systematic messages onto
            # those of g(I_base): the codewords of weight at most p on g(I_base)
            # are the g-images of those enumerated on I_base, with the same p.
            take(element[np.asarray(parsed[base], dtype=np.int64)], message_weights[base])
    certified_weight = cols if exhaustive else bound - 1
    if certified_weight < int(min_certified_weight):
        return False, f"BZ bound certifies weight {certified_weight}, below the required {int(min_certified_weight)}"
    if not nonzero.size:
        return False, "BZ certificate covers no nonzero row"
    heaviest = int(nonzero.max())
    if heaviest > certified_weight:
        return False, f"BZ rows reach weight {heaviest} above the certified weight {certified_weight}"
    counts = certificate.get("class_counts")
    observed = dict(zip(*(value.tolist() for value in np.unique(nonzero, return_counts=True)), strict=True))
    if not isinstance(counts, Mapping) or {str(key): int(value) for key, value in observed.items()} != dict(counts):
        return False, "BZ rows differ from the class sizes the enumeration counted"
    present = {row.tobytes() for row in rows.words}
    named: list[np.ndarray] = []
    if defining_rows is not None and int(defining_rows.shape[0]):
        named.append(np.asarray(defining_rows, dtype=np.int8))
    for columns, weight in zip(parsed, message_weights, strict=True):
        if weight >= 1:
            named.append(_systematic_rows(basis, columns))
    for candidates in named:
        weights = candidates.sum(axis=1)
        within = candidates[(weights > 0) & (weights <= heaviest)]
        if within.shape[0] and any(row.tobytes() not in present for row in pack_rows(within.view(np.uint8))):
            return False, "BZ rows miss a codeword of a represented weight"
    return True, None


__all__ = [
    "BZ_COMPLETENESS_PROOF",
    "BZ_FIRST_MIN_RANK",
    "BZ_FIRST_SHARE",
    "bz_first",
    "bz_first_attempt_seconds",
    "bz_first_enabled",
    "bz_first_rank_applies",
    "BZ_LW_MODE",
    "BZ_TRANSPORT",
    "dual_admission_bytes",
    "note_bz_probe_time",
    "reduction_admission_bytes",
    "run_bz_feed",
    "select_bz_code",
    "run_bz_low_weight",
    "verify_bz_certificate",
]
