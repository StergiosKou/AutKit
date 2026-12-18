"""Fold layers of every realizer without listing them, and the closure of large fold groups."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from _code_fixtures import CODE_422_TEXT, pauli_rows, polar

from autkit import find_code_gates, find_logical_group
from autkit._finder.group_intersection import block_stabilizer
from autkit.quantum import fold_transversal as ft

# Small codes whose automorphisms that fix every qubit form groups of every
# kind the coset form covers: several cosets of a diagonal S_3, coupled
# qubits, Cliffords acting on one qubit alone, and mixtures.
_REALIZER_CODES = {
    "cosets": pauli_rows("XZIZXI", "IXZIZX", "IZXIXZ", "ZIZXIX"),
    "coupled": pauli_rows("ZIIIIIIX", "IXIIIIXI", "IIZIIIXI", "IIIYIIIX", "IIIIYIIX", "IIIIIYXI", "XZYXXZYY"),
    "local-s3": pauli_rows("XIIIIYI", "IZYIIII", "YIIYIZI", "IYXYIII"),
    "free-qubit": pauli_rows("XIIIII", "IXIIII", "IIIXII", "IIIIIX", "IIZIII"),
    "mixed": pauli_rows("XIXI", "ZZZI"),
    "linear": pauli_rows("IIYIIIIZ", "IIIYIIIZ", "IIIIZIIZ", "IIIIIYIZ", "IIIIIIZI", "IXIIIIII"),
}


def _record_search(monkeypatch) -> dict[str, object]:
    """Capture the fold search inputs and the two-cycle frames of every valid layer it evaluates.

    The closure is skipped, so only the class representatives' layers are recorded.
    """
    seen: dict[str, object] = {"keys": set()}
    search = ft._fold_transversal_search
    analysis = ft._layer_analysis

    def recording_search(S_symp, L_symp, **kwargs):
        seen["args"] = (S_symp, L_symp, kwargs)
        return search(S_symp, L_symp, **kwargs)

    def recording_analysis(source, perm, frames, diag, **kwargs):
        out = analysis(source, perm, frames, diag, **kwargs)
        if out[0].get("exact_for_code_gate_with_logical_pauli") is True:
            cast_keys = seen["keys"]
            assert isinstance(cast_keys, set)
            cast_keys.add(ft._layer_key(perm, np.asarray(frames, dtype=np.int8), np.zeros(perm.size, dtype=bool)))
        return out

    monkeypatch.setattr(ft, "_fold_transversal_search", recording_search)
    monkeypatch.setattr(ft, "_layer_analysis", recording_analysis)
    monkeypatch.setattr(ft, "_fold_class_closure", lambda *args, **kwargs: (1, {"complete": True}, None))
    return seen


def _qubit_fixing_elements(generators, n: int) -> list:
    """Every automorphism of `<generators>` that fixes every qubit, listed."""
    gens = [g for g in generators if not ft._compact_fold_is_identity(g)]
    if not gens:
        return [(np.arange(n), np.zeros(n, dtype=np.uint8))]
    rows = np.asarray([ft._compact_to_axis_points(g) for g in gens])
    result = block_stabilizer(rows, 3 * n, n_blocks=n, fix_blocks=True)
    kernel = [ft._compact_from_axis_points(row, n) for row in result["generators"]]
    identity = (np.arange(n), np.zeros(n, dtype=np.uint8))
    elements = {identity[1].tobytes(): identity}
    queue = [identity]
    while queue:
        element = queue.pop()
        for g in kernel:
            product = ft._compact_fold_multiply(element, g)
            if product[1].tobytes() not in elements:
                elements[product[1].tobytes()] = product
                queue.append(product)
    assert len(elements) == int(result["order"])
    return list(elements.values())


def _layer_is_valid(residues, perm, frames, diag) -> bool:
    """Whether one layer preserves the stabilizer group: its cells, one option each, leave no residue."""
    index = np.arange(perm.size)
    cells = [((int(q),), [((int(frames[q]),), True)]) for q in np.flatnonzero((perm == index) & diag)]
    cells += [
        ((int(a), int(perm[a])), [((int(frames[a]), int(frames[perm[a]])), True)]) for a in np.flatnonzero(perm > index)
    ]
    return residues.system(cells)[1] == 0


def _listed_pair_keys(S_symp, L_symp, kwargs) -> set[bytes]:
    """The two-cycle frames of the valid layers of the fold family, from every realizer listed one by one."""
    ctx = ft._build_exact_tableau_context(S_symp, L_symp)
    n = int(ctx["n"])
    gens = [ft._coerce_compact_fold_generator(g) for g in kwargs["compact_generators"]]
    frame, _ = ft._code_frame(np.asarray(ctx["S_symp"]), low_weight_rows=kwargs.get("low_weight_rows"))
    twisted = bool(np.any(frame[1]))
    frame_inverse = ft._compact_fold_inverse(frame)
    css_gens = [ft._conjugate_compact(g, frame) for g in gens] if twisted else gens
    candidates, _, _, _ = ft._candidate_involutions(
        css_gens, n_qubits=n, derive_involutions=True, max_involution_nodes=0
    )
    kernel = _qubit_fixing_elements(css_gens, n)
    residues = ft._LayerResidues(ctx)
    identity = np.arange(n)
    relabelings = [
        (
            (identity, np.full(n, label, dtype=np.uint8)),
            (identity, np.full(n, ft._COMPACT_CLIFFORD_INVERSE[label], np.uint8)),
        )
        for label in range(6)
    ]
    keys: set[bytes] = set()
    no_diag = np.zeros(n, dtype=bool)
    for candidate in candidates:
        element = candidate["compact"]
        perm = np.asarray(element[0], dtype=np.int64)
        fixed = perm == identity
        pairs = [(a, int(perm[a])) for a in range(n) if perm[a] > a]

        def record(frames, diag, perm=perm, fixed=fixed):
            if (diag.any() or not fixed.all()) and _layer_is_valid(residues, perm, frames, diag):
                keys.add(ft._layer_key(perm, frames, no_diag))

        solved: dict[bytes, bool] = {}
        families: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

        def solvable(frames, perm=perm, fixed=fixed, solved=solved):
            if frames.tobytes() not in solved:
                solved[frames.tobytes()] = any(
                    residues.solve(perm, frames if plane is None else np.where(fixed, plane, frames).astype(np.int8))
                    is not None
                    for plane in (None, 0, 1, 2)
                )
            return solved[frames.tobytes()]

        uniform = ft._uniform_layers(perm)
        if twisted:
            uniform = [ft._transport_layer(frame_inverse, perm, f, d)[1:] for f, d in uniform] + uniform
        for frames, diag in uniform:
            record(frames, diag)
            if not fixed.all() and solvable(frames):
                keys.add(ft._layer_key(perm, frames, no_diag))
        for k in kernel:
            realizer = ft._compact_fold_multiply(element, k)
            sources = [(realizer, None)]
            if twisted:
                sources = [(realizer, frame_inverse), (ft._conjugate_compact(realizer, frame_inverse), None)]
            for source, back in sources:

                def carry(frames, back=back, perm=perm):
                    return frames if back is None else ft._transport_layer(back, perm, frames, no_diag)[1]

                lift = carry(ft._lift_orientations(source)[0])
                record(lift, fixed & ft._TRANSPOSITION_LABEL[np.asarray(source[1], dtype=np.int64)])
                record(lift, no_diag)
                if fixed.all():
                    continue
                for relabel, relabel_inverse in relabelings:
                    first, second = (
                        carry(ft._transport_layer(relabel_inverse, perm, f, no_diag)[1])
                        for f in ft._lift_orientations(ft._conjugate_compact(source, relabel))
                    )
                    families[first.tobytes() + second.tobytes()] = (first, second)
        for first, second in families.values():
            for pattern in itertools.product((False, True), repeat=len(pairs)):
                frames = first.copy()
                for (a, b), flip in zip(pairs, pattern, strict=True):
                    if flip:
                        frames[a], frames[b] = second[a], second[b]
                if solvable(frames):
                    keys.add(ft._layer_key(perm, frames, no_diag))
    return keys


@pytest.mark.parametrize("name", list(_REALIZER_CODES))
def test_realizer_search_equals_listing_every_realizer(name: str, monkeypatch) -> None:
    """The coset search finds exactly the valid layers that listing every qubit-fixing automorphism finds."""
    seen = _record_search(monkeypatch)
    fold = find_code_gates(_REALIZER_CODES[name], kind="qpcm", families="fold", seed=7, threads=1)["gates"]["fold"]
    assert fold["derived_search_complete"] is True
    assert seen["keys"] == _listed_pair_keys(*seen["args"])


@pytest.mark.parametrize("name", list(_REALIZER_CODES))
def test_realizer_cosets_give_exactly_the_qubit_fixing_automorphisms(name: str, monkeypatch) -> None:
    seen = _record_search(monkeypatch)
    find_code_gates(_REALIZER_CODES[name], kind="qpcm", families="fold", seed=7, threads=1)
    S_symp, _, kwargs = seen["args"]
    n = int(np.asarray(S_symp).shape[1] // 2)
    gens = [ft._coerce_compact_fold_generator(g) for g in kwargs["compact_generators"]]
    frame, _ = ft._code_frame(np.asarray(S_symp), low_weight_rows=kwargs.get("low_weight_rows"))
    css_gens = [ft._conjugate_compact(g, frame) for g in gens]
    listed = {element[1].tobytes() for element in _qubit_fixing_elements(css_gens, n)}
    cosets = ft._realizer_cosets(css_gens, n)
    assert cosets.record["order"] == str(len(listed)) and cosets.record["complete"] is True
    dimension = int(cosets.record["linear_dimension"])
    produced: set[bytes] = set()
    for _, domains in cosets.cosets:
        for weights in range(1 << dimension):
            free = [list(range(d.size)) if not cosets.coupled[q] else [None] for q, d in enumerate(domains)]
            for choice in itertools.product(*free):
                labels = []
                for q, d in enumerate(domains):
                    if cosets.coupled[q]:
                        labels.append(d[bin(weights & cosets.columns[q]).count("1") & 1])
                    else:
                        labels.append(d[choice[q]])
                produced.add(np.asarray(labels, dtype=np.uint8).tobytes())
    assert produced == listed


def test_polar_16_fold_search_is_complete_with_every_realizer() -> None:
    """2^16 automorphisms fix every qubit: one coset, 16 independent qubits; the orders are those of the listing."""
    code = polar(4)
    fold = find_code_gates(code, kind="css", families="fold", seed=7, threads=1)["gates"]["fold"]
    assert fold["status"] == "ok" and fold["derived_search_complete"] is True
    assert fold["involution_search"]["qubit_fixing_subgroup"] == {
        "order": "65536",
        "cosets": 1,
        "linear_dimension": 16,
        "complete": True,
    }
    assert (fold["count"], fold["logical_group_order"]) == (24, "16777216")
    for group, order in (("transversal", 34359738368), ("clifford", 692692325498880)):
        result = find_logical_group(code, kind="css", group=group, gates=None, seed=7, threads=1)
        assert (result["order"], result["group_scope"]) == (order, "full-code-group")


def test_polar_16_orders_do_not_depend_on_qubit_labels() -> None:
    hx, hz = polar(4)
    rng = np.random.default_rng(11)
    for _ in range(2):
        perm = rng.permutation(16)
        for group, order in (("transversal", 34359738368), ("clifford", 692692325498880)):
            result = find_logical_group((hx[:, perm], hz[:, perm]), kind="css", group=group, gates=None, seed=7)
            assert (result["order"], result["group_scope"]) == (order, "full-code-group")


@pytest.mark.medium
def test_polar_64_gates_finish_with_the_exact_fold_group() -> None:
    """The Z-plane fold group of [[64,57,1]] is elementary abelian of order 2^824, closed by linear algebra."""
    result = find_code_gates(polar(6), kind="css", seed=7, timeout_sec=None)
    assert result["status"] == "ok"
    diagonal, fold = result["gates"]["diagonal"], result["gates"]["fold"]
    assert diagonal["status"] == "ok" and diagonal["count"] == 183
    assert fold["status"] == "ok" and fold["derived_search_complete"] is True
    assert fold["logical_group_order"] == str(2**824) and fold["logical_closure_complete"] is True
    assert fold["involution_search"]["qubit_fixing_subgroup"]["order"] == str(2**64)


def test_square_zero_group_is_the_span_of_its_generators() -> None:
    rng = np.random.default_rng(3)
    k = 5
    group = ft._SquareZeroGroup(2 * k)
    blocks = []
    for _ in range(6):
        b = rng.integers(0, 2, (k, k))
        b = (b + b.T) % 2
        blocks.append(b)
        action = np.eye(2 * k, dtype=np.uint8)
        action[:k, k:] = b
        assert group.add(action)
    rank = np.linalg.matrix_rank(np.asarray([b.reshape(-1) for b in blocks], dtype=float))
    assert group.order == 2 ** int(rank)
    member = np.eye(2 * k, dtype=np.uint8)
    member[:k, k:] = (blocks[0] + blocks[1]) % 2
    assert group.contains(member)
    lower = np.eye(2 * k, dtype=np.uint8)
    lower[k, 0] = 1
    assert not group.add(lower) and group.order == 2 ** int(rank)


def test_closure_out_of_time_keeps_the_gates_and_reports_no_order(monkeypatch) -> None:
    monkeypatch.setattr(ft, "_FOLD_CLOSURE_SHARE", 0.0)
    fold = find_code_gates(
        CODE_422_TEXT, families="fold", seed=7, threads=1, timeout_sec=30.0, include_diagnostics=True
    )["gates"]["fold"]
    assert fold["count"] > 0 and fold["logical_group_order"] is None
    assert fold["logical_closure_complete"] is False
    assert "time" in fold["engine_payload"]["logical_closure"]["stop_reason"]


def test_finished_family_survives_a_later_timeout(monkeypatch, clock) -> None:
    import autkit.logical.gates as gates
    from autkit.runtime.deadline import remaining_sec

    def slow_fold(*args, **kwargs):
        clock.advance(3.0)
        remaining_sec()

    monkeypatch.setattr(gates, "_gate_fold", slow_fold)
    result = find_code_gates(CODE_422_TEXT, families=("diagonal", "fold"), seed=7, threads=1, timeout_sec=2.0)
    assert result["status"] == "timeout"
    assert result["gates"]["diagonal"]["status"] == "ok" and result["gates"]["diagonal"]["count"] > 0
    assert result["gates"]["fold"]["status"] == "timeout" and result["gates"]["fold"]["count"] == 0
