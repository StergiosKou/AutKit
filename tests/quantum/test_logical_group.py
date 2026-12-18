"""Logical group construction, CLI, membership words/decomposition and deadlines."""

from __future__ import annotations

import concurrent.futures
import random

import numpy as np
import pytest
from _code_fixtures import CODE_16_10_2_TEXT, CODE_24_18_2, CODE_422, corpus, hamming_parity

import autkit
from autkit import find_code_automorphisms
from autkit._code_spec import _resolve_code_input, _stabilizer_rowspace_sha256
from autkit.logical.group import (
    Limits,
    LogicalGroup,
    ResourceLimit,
    Word,
    clifford_matrix,
    full_clifford_order,
    logical_actions_from_automorphisms,
    standard_logical_gates,
)

pytest.importorskip("autkit._logical_group_native")


def _contains(generators, element=None, *, elements=None, **kwargs):
    """Membership in the group of logical generators (`logical_gate_membership` without a code)."""
    return autkit.logical_gate_membership(None, element, gates=elements, group=generators, **kwargs)


def _gf2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.int64) @ b.astype(np.int64)) & 1


def _clifford_generators(k: int) -> list[np.ndarray]:
    table = standard_logical_gates(k)
    gens = [table[f"H_{i}"] for i in range(k)] + [table[f"S_{i}"] for i in range(k)]
    gens += [table[f"CNOT_({i},{i + 1})"] for i in range(k - 1)]
    return gens


def _replay(word, generators: list[np.ndarray]) -> np.ndarray:
    d = generators[0].shape[0] if generators else 0
    values: list[np.ndarray] = []
    for op, a, b in word.nodes:
        if op == 0:
            values.append(np.eye(d, dtype=np.uint8))
        elif op == 1:
            values.append(generators[a])
        elif op == 2:
            values.append(_gf2(values[a], values[b]).astype(np.uint8))
        elif op == 3:
            m = values[a].astype(np.int64)
            k = d // 2
            j = np.zeros((d, d), dtype=np.int64)
            j[:k, k:] = np.eye(k, dtype=np.int64)
            j[k:, :k] = np.eye(k, dtype=np.int64)
            values.append(((j @ m.T @ j) & 1).astype(np.uint8))
        else:
            raise AssertionError("unknown node")
    return values[word.root]


def _tokens_replay(tokens: list[int], generators: list[np.ndarray]) -> np.ndarray:
    d = generators[0].shape[0]
    k = d // 2
    j = np.zeros((d, d), dtype=np.int64)
    j[:k, k:] = np.eye(k, dtype=np.int64)
    j[k:, :k] = np.eye(k, dtype=np.int64)
    out = np.eye(d, dtype=np.int64)
    for token in tokens:
        m = generators[abs(token) - 1].astype(np.int64)
        if token < 0:
            m = (j @ m.T @ j) & 1
        out = (out @ m) & 1
    return out.astype(np.uint8)


def _packed(tableau, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Stim tableau -> (symplectic rows [X|Z], sign bits) as the logical-group input."""
    rows, signs = [], []
    for p in [tableau.x_output(i) for i in range(k)] + [tableau.z_output(i) for i in range(k)]:
        x, z = p.to_numpy()
        rows.append(np.concatenate([x, z]))
        signs.append(p.sign == -1)
    return np.array(rows, dtype=np.uint8), np.array(signs, dtype=np.uint8)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_full_clifford_groups_have_the_symplectic_order(k):
    table = standard_logical_gates(k)
    for q in range(k):
        np.testing.assert_array_equal(table[f"XZY_{q}"], _gf2(table[f"H_{q}"], table[f"S_{q}"]))
        np.testing.assert_array_equal(table[f"XYZ_{q}"], _gf2(table[f"S_{q}"], table[f"H_{q}"]))
    gens = _clifford_generators(k)
    group = LogicalGroup(np.array(gens, dtype=np.uint8))
    assert group.order == full_clifford_order(k)
    assert group.is_full_clifford_group
    assert group.standard_gates().missing == []
    target = np.eye(2 * k, dtype=np.uint8)
    for g in gens:
        target = _gf2(target, g).astype(np.uint8)
    answer = group.membership(target)
    assert answer.member and answer.word_verified
    assert np.array_equal(_replay(answer.word, gens), target)
    assert np.array_equal(_tokens_replay(answer.word.tokens(), gens), target)


def _closure(generators: list[np.ndarray], cap: int) -> set[bytes] | None:
    """Every element of the generated group by breadth-first products, or None past ``cap``."""
    identity = np.eye(generators[0].shape[0], dtype=np.uint8)
    seen, frontier = {identity.tobytes()}, [identity]
    while frontier:
        grown = []
        for element in frontier:
            for generator in generators:
                product = _gf2(element, generator).astype(np.uint8)
                if product.tobytes() not in seen:
                    seen.add(product.tobytes())
                    grown.append(product)
        if len(seen) > cap:
            return None
        frontier = grown
    return seen


@pytest.mark.parametrize(("k", "seed"), [(k, seed) for k in (1, 2, 3) for seed in range(4)])
def test_random_subgroup_membership_agrees_with_the_closure_oracle(k, seed):
    rng = random.Random(seed)
    ambient = _clifford_generators(k)

    def random_element() -> np.ndarray:
        g = np.eye(2 * k, dtype=np.uint8)
        for _ in range(rng.randrange(1, 8)):
            g = _gf2(g, rng.choice(ambient)).astype(np.uint8)
        return g

    members = None
    while members is None:  # keep the brute-force closure small
        originals = [random_element() for _ in range(rng.randrange(1, 3))]
        members = _closure(originals, cap=5_000)
    assert LogicalGroup(np.array(originals, dtype=np.uint8)).order == len(members)
    targets = [random_element() for _ in range(25)]
    targets += [
        np.frombuffer(m, dtype=np.uint8).reshape(2 * k, 2 * k)
        for m in rng.sample(sorted(members), min(5, len(members)))
    ]
    for target in targets:
        answer = _contains(originals, target)
        assert answer["member"] == (target.tobytes() in members)
        if answer["member"]:
            assert answer["word_verified"]
            tokens = [
                (position + 1) * (1 if power > 0 else -1)
                for position, power in answer["word"]
                for _ in range(abs(power))
            ]
            assert np.array_equal(_tokens_replay(tokens, originals), target)


def test_signed_mode_separates_paulis_from_the_identity():
    stim = pytest.importorskip("stim")

    s_matrix, s_signs = _packed(stim.Tableau.from_named_gate("S"), 1)
    unsigned = LogicalGroup(s_matrix[None], phase="symplectic")
    assert unsigned.order == 2
    group = LogicalGroup(s_matrix[None], phase="signed", signs=s_signs[None])
    assert group.order == 4
    for name, expected in (("Z", True), ("X", False), ("Y", False), ("I", True)):
        matrix, signs = _packed(stim.Tableau.from_named_gate(name), 1)
        assert group.contains(matrix, signs=signs) is expected
    with pytest.raises(ValueError):
        LogicalGroup(s_matrix[None], phase="signed")
    with pytest.raises(ValueError):
        LogicalGroup(s_matrix[None], phase="symplectic", signs=s_signs[None])


@pytest.mark.parametrize("k", [32, 33, 65, 513, 1024])
def test_multiword_storage_boundaries(k):
    table = standard_logical_gates(k, names=[f"H_{k - 1}", f"S_{k - 1}", f"XYZ_{k - 1}"])
    gens = [table[f"H_{k - 1}"], table[f"S_{k - 1}"]]
    group = LogicalGroup(np.array(gens, dtype=np.uint8))
    assert group.order == 6
    target = table[f"XYZ_{k - 1}"]
    answer = group.membership(target)
    assert answer.member and answer.word_verified
    # All generators fix the idle coordinates: replay the one active qubit
    # independently, avoiding cubic dense multiplication at k=1024.
    active = [k - 1, 2 * k - 1]
    small = [g[np.ix_(active, active)] for g in gens]
    assert np.array_equal(_replay(answer.word, small), target[np.ix_(active, active)])


def test_large_signed_width_and_out_of_range_qubits():
    k = 513
    identity = np.eye(2 * k, dtype=np.uint8)
    signs = np.zeros((1, 2 * k), dtype=np.uint8)
    signs[0, -1] = 1
    group = LogicalGroup(identity[None], phase="signed", signs=signs)
    assert group.order == 2
    assert group.membership(identity, signs=signs[0]).word_verified
    with pytest.raises(ValueError):
        LogicalGroup([], k=1025)


def test_selected_large_standard_gate_report_constructs_only_requested_targets(monkeypatch):
    import autkit.logical.group as module

    construct = module._standard_gate
    names = []

    def track(k, name):
        names.append(name)
        return construct(k, name)

    monkeypatch.setattr(module, "_standard_gate", track)
    report = LogicalGroup([], k=724).standard_gates(["H_723", "S_723"])
    assert report.missing == ["H_723", "S_723"]
    assert names == ["H_723", "S_723"]


def test_deadline_applies_inside_one_large_target_and_generator_parse():
    identity = np.eye(2 * 724, dtype=np.uint8)
    group = LogicalGroup([], k=724)
    with pytest.raises(ResourceLimit):
        group.membership(identity, seconds=0.0001)
    with pytest.raises(ResourceLimit):
        LogicalGroup(identity[None], limits=Limits(seconds=0.0001))


def test_order_beyond_64_bits_from_signed_paulis():
    k = 33
    rows: list[np.ndarray] = []
    signs: list[np.ndarray] = []
    identity = np.eye(2 * k, dtype=np.uint8)
    for i in range(k):
        for axis in ("x", "z"):
            sign = np.zeros(2 * k, dtype=np.uint8)
            # X_i flips the sign of Z_i; Z_i flips the sign of X_i.
            sign[k + i if axis == "x" else i] = 1
            rows.append(identity)
            signs.append(sign)
    group = LogicalGroup(np.array(rows), phase="signed", signs=np.array(signs))
    assert group.order == 2**66


@pytest.mark.parametrize(
    "field, value",
    [("max_orbit", 1), ("max_total_orbit", 1), ("max_work", 1), ("max_slp", 1), ("max_strong", 1), ("seconds", 1e-15)],
)
def test_resource_limits_raise_undecided(field, value):
    with pytest.raises(ResourceLimit):
        LogicalGroup(np.array(_clifford_generators(2), dtype=np.uint8), limits=Limits(**{field: value}))


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        LogicalGroup([])
    for phase in ("symplectic", "signed"):
        group = LogicalGroup([], k=0, phase=phase)
        assert group.order == 1
    trivial = LogicalGroup([], k=1)
    assert trivial.contains(np.eye(2, dtype=np.uint8))
    assert not trivial.contains(standard_logical_gates(1)["H_0"])
    for bad in ([[[1.0, 0.0], [0.0, 1.0]]], [[[1, 2], [0, 1]]], [[[1, 0], [0, 0]]], [[[1]]]):
        with pytest.raises((ValueError, TypeError)):
            LogicalGroup(bad)
    with pytest.raises(ValueError):
        LogicalGroup([np.eye(2, dtype=np.uint8)], generator_ids=("a", "b"))
    with pytest.raises(TypeError):
        LogicalGroup([], k=True)
    with pytest.raises(ValueError):
        LogicalGroup(np.array(_clifford_generators(1)), limits=Limits(seconds=float("nan")))
    with pytest.raises(ValueError):
        trivial.membership(np.zeros((2, 2), np.uint8))
    with pytest.raises(ResourceLimit):
        LogicalGroup(np.array(_clifford_generators(2))).elements(limit=10)


def test_payload_ingestion_keeps_generator_ids_and_rejects_failed_checks():
    table = standard_logical_gates(1)
    matrices = [np.eye(2, dtype=np.uint8), table["H_0"], table["H_0"], table["S_0"]]
    payload = {
        "status": "ok",
        "generators": [
            {
                "index": 70 + i,
                "uact": m,
                "us_is_symplectic": True,
                "mapped_stabilizers_sign_ok": True,
                "mapped_logicals_sign_ok": True,
            }
            for i, m in enumerate(matrices)
        ],
    }
    group = LogicalGroup.from_logical_actions(payload)
    assert group.generator_ids == ("70", "71", "72", "73")
    target = _gf2(table["H_0"], table["S_0"]).astype(np.uint8)
    answer = group.membership(target)
    assert {gid for gid, _ in answer.word.runs()} <= set(group.generator_ids)
    assert np.array_equal(_replay(answer.word, matrices), target)
    for bad in ({}, {"generators": None}, {"generators": [{"uact": table["H_0"]}]}):
        with pytest.raises(ValueError):
            LogicalGroup.from_logical_actions(bad)
    broken = {"status": "ok", "generators": [dict(payload["generators"][0])]}
    broken["generators"][0]["mapped_logicals_sign_ok"] = False
    with pytest.raises(ValueError, match="logical_sign_check_failed"):
        LogicalGroup.from_logical_actions(broken)
    before = group.statistics()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(lambda _i: group.contains(target), range(64)))
    assert before == group.statistics()


@pytest.mark.parametrize(
    "name, order, gates",
    [
        ("n5k1", 6, {"H_0", "S_0", "XYZ_0", "XZY_0"}),
        ("n4k2", 36, {"SWAP_(0,1)", "CNOT_(0,1)", "CNOT_(1,0)", "CZ_(0,1)"}),
        ("n8k3", 168, {"CZ_(0,1)", "CZ_(0,2)", "CZ_(1,2)"}),
    ],
)
def test_codetables_logical_groups_match_the_published_orders(name, order, gates):
    """Orders and gate sets agree with the published Magma analysis of the same codes."""
    matrix = corpus(f"codetables/{name}")["s"].astype(np.int8)
    result = find_code_automorphisms(matrix, kind="qpcm", seed=1, threads=1)
    group = LogicalGroup.from_logical_actions(
        logical_actions_from_automorphisms(matrix, np.asarray(result["automorphisms"]["generators"]))
    )
    assert group.order == order
    report = group.standard_gates()
    assert set(report.found) == gates
    for gate_name in report.found:
        word = report.gates[gate_name]
        assert word is not None and word != ""
    profile = group.describe()
    assert profile["order"] == order and sum(profile["element_orders"].values()) == order


def test_logical_group_reports_and_reuses_automorphisms(monkeypatch):
    result = autkit.find_logical_group(CODE_422, seed=7, threads=1)
    assert result["status"] == "ok" and (result["n"], result["k"]) == (4, 2)
    assert result["order"] == 36 and result["automorphism_order"] == "144"
    assert set(result["gates_found"]) == {"SWAP_(0,1)", "CNOT_(0,1)", "CNOT_(1,0)", "CZ_(0,1)"}
    assert result["gates"]["H_0"] is None and result["full_clifford_group"] is False
    assert result["group_scope"] == "full-code-group"
    assert sum(result["element_orders"].values()) == 36 and result["exponent"] == 6
    assert (result["group_scope"] == "full-code-group") == (
        result["automorphism_certificate"].get("full_code_automorphism_certified") is True
    )

    automorphisms = find_code_automorphisms(CODE_422, kind="css", seed=7, threads=1)
    from autkit.logical import membership

    with monkeypatch.context() as patch:
        patch.setattr(membership, "_search_qpcm_group", lambda *a, **k: pytest.fail("reuse launched a new search"))
        reused = autkit.find_logical_group(CODE_422, automorphisms=automorphisms, gates=("CZ_(0,1)", "H_1"), threads=1)
    assert reused["order"] == 36 and reused["gates"]["CZ_(0,1)"] and reused["gates"]["H_1"] is None
    assert reused["group_scope"] == "full-code-group"
    stabilizers = {"stabilizers": np.asarray([[0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=np.int8)}
    presented = find_code_automorphisms(stabilizers, kind="qpcm", seed=7, threads=1)
    assert autkit.find_logical_group(CODE_422, automorphisms=presented, threads=1)["group_scope"] == "full-code-group"
    other_code = {**automorphisms, "code": {**automorphisms["code"], "stabilizer_rowspace_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="different code"):
        autkit.find_logical_group(CODE_422, automorphisms=other_code, threads=1)
    generators = np.asarray(automorphisms["automorphisms"]["generators"])
    assert autkit.find_logical_group(CODE_422, automorphisms=generators, threads=1)["group_scope"] == "uncertified"
    # Packed words hide the column count: the digest must still tell 4 qubits from 5.
    rows = stabilizers["stabilizers"]
    pad = np.zeros((2, 1), dtype=np.int8)
    widened = np.hstack([rows[:, :4], pad, rows[:, 4:], pad])
    digests = {_stabilizer_rowspace_sha256(_resolve_code_input(m, kind="qpcm")) for m in (rows, widened)}
    assert len(digests) == 2

    undecided = autkit.find_logical_group(CODE_422, automorphisms=automorphisms, threads=1, limits=Limits(max_work=1))
    assert undecided["status"] == "undecided" and undecided["order"] is None and "work budget" in undecided["error"]
    with pytest.raises(ValueError):
        autkit.find_logical_group(CODE_422, automorphisms=automorphisms, gates=("NOPE",))


@pytest.mark.parametrize("k, order", [(1, 24), (2, 11520)])
def test_signed_commutation_and_parallel_words_match_independent_stim_actions(k, order):
    stim = pytest.importorskip("stim")

    def gate(name, targets):
        tableau = stim.Tableau(k)
        tableau.append(stim.Tableau.from_named_gate(name), targets)
        return tableau

    h, s, x = (gate(name, [0]) for name in ("H", "S", "X"))
    mats, signs = zip(*(_packed(t, k) for t in (s, x)), strict=True)
    assert LogicalGroup(np.array(mats)).is_abelian
    assert not LogicalGroup(np.array(mats), phase="signed", signs=np.array(signs)).is_abelian
    originals = [h, s] + ([gate("H", [1]), gate("S", [1]), gate("CX", [0, 1])] if k == 2 else [])
    mats, signs = zip(*(_packed(t, k) for t in originals), strict=True)
    group = LogicalGroup(np.array(mats), phase="signed", signs=np.array(signs))
    if k == 1:
        oracles = list(stim.Tableau.iter_all(1))
    else:
        rng = random.Random(7)
        oracles = []
        for _ in range(32):
            target = stim.Tableau(k)
            for _ in range(20):
                target = target.then(rng.choice(originals))
            oracles.append(target)
    targets, target_signs = zip(*(_packed(t, k) for t in oracles), strict=True)
    assert group.order == order
    serial = group.membership_many(np.array(targets), signs=np.array(target_signs))
    assert group.membership_many(np.array(targets), signs=np.array(target_signs), threads=2) == serial
    for answer, target in zip(serial, oracles, strict=True):
        assert answer.member and answer.word_verified
        replay = stim.Tableau(k)
        for token in answer.word.tokens():
            generator = originals[abs(token) - 1]
            replay = replay.then(generator if token > 0 else generator.inverse())
        assert replay == target


def test_single_membership_validates_before_narrowing():
    h = np.array([[0, 1], [1, 0]], dtype=np.int64)
    group = LogicalGroup(h[None], phase="signed", signs=[[0, 0]])
    answer = group.membership(h.T, signs=[0, 0])
    assert answer.member and answer.word_verified
    for bad in (-1, 256):
        with pytest.raises(ValueError, match="strictly binary"):
            group.membership([[bad, 1], [1, 0]], signs=[0, 0])
        with pytest.raises(ValueError, match="strictly binary"):
            group.membership(h, signs=[0, bad])
    with pytest.raises(TypeError, match="integer or boolean"):
        group.membership(h.astype(float), signs=[0, 0])


def test_payload_metadata_is_consistent_and_basis_is_snapshotted():
    gate = standard_logical_gates(1)["S_0"]
    basis = np.eye(2, dtype=np.uint8)
    checks = dict(us_is_symplectic=True, mapped_stabilizers_sign_ok=True, mapped_logicals_sign_ok=True)
    payload = dict(
        status="ok", k=1, generator_count=1, logical_basis=basis, generators=[dict(index=5, uact=gate, **checks)]
    )
    group = LogicalGroup.from_logical_actions(payload, discovery_complete=True)
    assert group.discovery_complete and group.basis_fingerprint
    for bad in (
        dict(payload, k=2),
        dict(payload, generators=[]),
        dict(payload, logical_basis=np.zeros((2, 2), np.uint8)),
    ):
        with pytest.raises(ValueError):
            LogicalGroup.from_logical_actions(bad)
    signed = dict(payload, logical_basis_signs=[0, 0])
    exact = LogicalGroup.from_logical_actions(signed, phase="signed", signs=[[0, 0]])
    changed = LogicalGroup.from_logical_actions(
        dict(signed, logical_basis_signs=[1, 0]), phase="signed", signs=[[0, 0]]
    )
    assert exact.basis_fingerprint != changed.basis_fingerprint and not exact.discovery_complete
    with pytest.raises(ValueError, match="logical_basis_signs disagrees"):
        LogicalGroup.from_logical_actions(signed, phase="signed", signs=[[0, 0]], logical_basis_signs=[1, 0])
    with pytest.raises(ValueError):
        LogicalGroup.from_logical_actions(payload, phase="signed", signs=[[0, 0]])
    basis[:] = 0
    saved = group.logical_basis
    saved[:] = 0
    assert np.array_equal(group.logical_basis, np.eye(2, dtype=np.uint8))
    zero = dict(
        payload, k=0, logical_basis=np.zeros((0, 2), np.uint8), generators=[dict(payload["generators"][0], uact=[])]
    )
    assert LogicalGroup.from_logical_actions(zero).order == 1


def test_empty_conversion_basis_records_the_canonical_tableau_rows():
    from autkit.logical import group as module
    from autkit.quantum.pauli_tableau import omega_matrix

    stabilizers = np.array([[0, 0, 1, 1]], dtype=np.uint8)  # ZZ: n=2, k=1
    payload = module.logical_actions_from_automorphisms(stabilizers, np.zeros((0, 6), dtype=np.int64), logicals=[])
    basis = payload["logical_basis"]
    assert basis.shape == (2, 4)
    dual = np.concatenate([basis[:, 2:], basis[:, :2]], axis=1)
    assert np.array_equal(_gf2(dual, basis.T), omega_matrix(1))
    assert not _gf2(stabilizers[:, [2, 3, 0, 1]], basis.T).any()


def test_reports_do_not_invent_words_and_imported_words_reject_cycles():
    h = standard_logical_gates(1)["H_0"]
    group = LogicalGroup(h[None])
    with pytest.raises(ValueError, match="generator words"):
        group.standard_gates(["H_0"], with_word=False)
    for nodes in (((3, 0, 0),), ((4, 0, 0),), ((1, 1, 0),)):
        with pytest.raises(ValueError):
            Word(nodes, 0, ("a",))
    identities = Word(((0, 0, 0),) + tuple((2, i - 1, i - 1) for i in range(1, 60)), 59, ())
    with pytest.raises(ResourceLimit):
        identities.tokens(max_leaves=0)
    limited = LogicalGroup(h[None], limits=Limits(max_work=32))
    with pytest.raises(ResourceLimit):
        limited.membership_many(np.repeat(h[None], 64, axis=0))


def test_physical_permutation_replay_reverses_logical_composition_arguments():
    gates = standard_logical_gates(1)
    generators = [gates["H_0"], gates["S_0"]]
    target = _gf2(*generators)
    answer = LogicalGroup(np.array(generators)).membership(target)
    # Columns are the X,Y,Z axes. H exchanges X/Z, S exchanges X/Y.
    axes = np.array([[1, 0], [1, 1], [0, 1]], dtype=np.uint8)
    permutations = [np.array([2, 1, 0]), np.array([1, 0, 2])]
    physical = np.arange(3)
    for token in answer.word.tokens():
        permutation = permutations[abs(token) - 1]
        if token < 0:
            permutation = np.argsort(permutation)
        physical = permutation[physical]
    assert np.array_equal(axes[physical], _gf2(axes, target))
    assert not np.array_equal(target, _gf2(generators[1], generators[0]))


def test_element_orders_reject_a_late_finish():
    """The native element-order loop stops at its time budget."""
    group = LogicalGroup(np.array(_clifford_generators(2), dtype=np.uint8))
    assert sum(group.element_orders(seconds=30).values()) == 720
    with pytest.raises(ResourceLimit, match="element-order"):
        group.element_orders(seconds=1e-9)


HAMMING = hamming_parity(3)
STEANE = {"hx": HAMMING, "hz": HAMMING}
_COLS = range(1, 16)
_RM1 = np.array([[(c >> i) & 1 for c in _COLS] for i in range(4)], dtype=np.uint8)
_RM2 = np.array([[(c >> i) & (c >> j) & 1 for c in _COLS] for i in range(4) for j in range(i + 1, 4)], dtype=np.uint8)
RM15 = {"hx": _RM1, "hz": np.vstack([_RM1, _RM2])}  # [[15,1,3]] quantum Reed-Muller


def test_clifford_matrix_circuits_compose_left_to_right():
    gates = standard_logical_gates(2)
    h, s = gates["H_0"], gates["S_0"]
    assert np.array_equal(autkit.clifford_matrix([("h", 0), ("s", 0)], 2), (h @ s) % 2)
    assert np.array_equal(autkit.clifford_matrix([("s", 0), ("h", 0)], 2), gates["XYZ_0"])
    assert np.array_equal(autkit.clifford_matrix(("cx", 1, 0), 2), gates["CNOT_(1,0)"])
    assert np.array_equal(autkit.clifford_matrix([("x", 0), ("swap", 0, 1), ("z", 1)], 2), gates["SWAP_(0,1)"])
    assert np.array_equal(autkit.clifford_matrix(gates["CZ_(0,1)"], 2), gates["CZ_(0,1)"])
    for bad in ([("t", 0)], [("cx", 0, 0)], [("h", 2)], np.ones((4, 4), dtype=np.uint8)):
        with pytest.raises(ValueError):
            autkit.clifford_matrix(bad, 2)


def test_clifford_matrix_accepts_every_documented_container():
    """List matrices and tuple circuits give the same action as their NumPy and list forms."""
    gates = standard_logical_gates(2)
    for form in (gates["CZ_(0,1)"].tolist(), tuple(map(tuple, gates["CZ_(0,1)"].tolist()))):
        assert np.array_equal(autkit.clifford_matrix(form, 2), gates["CZ_(0,1)"])
    circuit = [("h", 0), ("s", 0)]
    for form in (tuple(circuit), [list(op) for op in circuit], (["h", 0], ("s", 0))):
        assert np.array_equal(autkit.clifford_matrix(form, 2), autkit.clifford_matrix(circuit, 2))
    assert np.array_equal(autkit.clifford_matrix(["cx", 1, 0], 2), gates["CNOT_(1,0)"])


def test_clifford_matrix_accepts_any_sequence_of_operations():
    """A circuit is any sequence of operations (or an iterable of them), as `CliffordGate` is typed."""
    from collections import UserList

    circuit = [("h", 0), ("s", 0)]
    expected = autkit.clifford_matrix(circuit, 1)
    for form in (UserList(circuit), UserList([UserList(op) for op in circuit]), iter(circuit)):
        assert np.array_equal(autkit.clifford_matrix(form, 1), expected)
    assert np.array_equal(autkit.clifford_matrix(UserList(expected.tolist()), 1), expected)


@pytest.mark.parametrize("k", [1, 3, 40])
def test_pauli_frame_recovers_the_pauli_that_follows_the_target(k):
    from autkit.logical.group import _pauli_frame

    rng = random.Random(k)
    target: list[tuple[object, ...]] = []
    for _ in range(6 * k):
        q = rng.randrange(k)
        kind = rng.choice(["h", "s", "sdg", "cx"] if k > 1 else ["h", "s", "sdg"])
        target.append((kind, q, (q + 1 + rng.randrange(k - 1)) % k) if kind == "cx" else (kind, q))
    frame = [(rng.choice("xyz"), q) for q in range(k) if rng.random() < 0.5]
    assert _pauli_frame(target + frame, target, k) == frame
    assert _pauli_frame(target, target, k) == []


def test_extending_a_compiled_group_equals_compiling_all_generators():
    names = ["H_0", "S_1", "CNOT_(0,1)", "CZ_(1,2)", "H_2"]
    mats = np.array([clifford_matrix(name, 3) for name in names], dtype=np.uint8)
    whole = LogicalGroup(mats)
    grown = LogicalGroup(mats[:1])
    for start in (1, 3):
        grown.extend(mats[start : start + 2])
    assert grown.order == whole.order == full_clifford_order(3)
    assert grown.generator_ids == ("0", "1", "2", "3", "4")
    answer = grown.membership(clifford_matrix("SWAP_(0,2)", 3))
    assert answer.member and answer.word_verified


@pytest.mark.parametrize("generator", ["H_0", ([("h", 0)], "H_0")], ids=["logical", "circuit-pair"])
def test_generator_parsing_obeys_deadline(monkeypatch, clock, generator):
    from autkit.logical import group

    convert = group.clifford_matrix
    calls = []

    def expire(*args, **kwargs):
        result = convert(*args, **kwargs)
        calls.append(1)
        clock.advance(2.0)
        return result

    monkeypatch.setattr(group, "clifford_matrix", expire)
    result = _contains([generator] * 257, "H_0", k=1, timeout_sec=1.0)
    assert result["status"] == "timeout"
    assert result["member"] is None and result["word"] is None
    assert result["error"] and result["k"] == 1
    assert result.get("physical_ops") is None
    assert 0 < len(calls) < 257, "parsing exhausted all generators without polling the expired deadline"


@pytest.mark.parametrize("as_target", [False, True], ids=["generator", "target"])
def test_deadline_interrupts_a_single_long_circuit(clock, as_target):
    consumed = 0

    def ops():
        nonlocal consumed
        clock.advance(1)
        for _ in range(4096):
            consumed += 1
            yield ("h", 0)

    if as_target:
        result = autkit.logical_gate_membership(STEANE, ops(), group=_STEANE_PAIRS, timeout_sec=1)
    else:
        result = _contains([ops()], "H_0", k=1, timeout_sec=1)
    assert result["status"] == "timeout" and result["member"] is None
    assert 0 < consumed < 4096


def test_packed_circuit_matches_composed_elementary_actions():
    ops = [("h", 40), ("s", 2), ("cx", 40, 2), ("cz", 2, 39), ("sdg", 40), ("swap", 40, 2), ("x", 2)]
    expected = np.eye(82, dtype=np.uint8)
    for op in ops * 3:
        expected = (expected @ clifford_matrix(op, 41)) % 2
    actual = clifford_matrix(ops * 3, 41)
    assert actual.dtype == np.uint8 and np.array_equal(actual, expected)


def test_the_memory_budget_counts_the_dense_generator_arrays():
    """The wrapper's own generator and sign arrays count against `memory_budget_mb`, at compilation and extension."""
    identity = np.eye(2048, dtype=np.uint8)[None]  # 4 MiB as one byte per entry
    with pytest.raises(ResourceLimit, match="dense generator arrays"):
        LogicalGroup(identity, limits=Limits(memory_budget_mb=1, seconds=60))
    group = LogicalGroup(np.zeros((0, 2048, 2048), dtype=np.uint8), limits=Limits(memory_budget_mb=6, seconds=60))
    with pytest.raises(ResourceLimit, match="dense generator arrays"):
        group.extend(np.repeat(identity, 2, axis=0))
    assert LogicalGroup(identity, limits=Limits(memory_budget_mb=64, seconds=60)).order == 1


def test_supplied_generator_iterator_is_not_consumed_by_pair_detection():
    answer = _contains(iter(["H_0"]), "H_0", k=1)
    assert answer["order"] == 2 and answer["member"] and answer["word_verified"]


def test_matrix_batch_checks_every_two_qubit_clifford_against_closure(monkeypatch):
    from autkit.logical import membership

    monkeypatch.setattr(membership, "_batch_size", lambda k: 31)
    generators = [clifford_matrix(g, 2) for g in ("H_1", "CZ_(0,1)")]
    subgroup = _closure(generators, cap=8)
    full = _closure(_clifford_generators(2), cap=720)
    assert subgroup is not None and len(subgroup) == 8 and full is not None and len(full) == 720
    targets = np.frombuffer(b"".join(sorted(full)), dtype=np.uint8).reshape(-1, 4, 4)[::-1]
    result = _contains(np.stack(generators), elements=targets)
    assert result["order"] == 8 and result["k"] == 2
    for target, row in zip(targets, result["results"], strict=True):
        assert row["member"] is (target.tobytes() in subgroup)
        assert row["word_verified"] is row["member"]


@pytest.mark.parametrize("bad", [np.zeros((2, 2), dtype=int), np.eye(2, dtype=int) * 257])
def test_supplied_stacks_reject_invalid_matrices(bad):
    identity = np.eye(2, dtype=int)
    with pytest.raises(ValueError, match="symplectic|binary"):
        _contains(bad[None], identity)
    with pytest.raises(ValueError, match="symplectic|binary"):
        _contains(identity, elements=np.stack([identity, bad]))


def test_supplied_batch_timeout_withholds_partial_verdicts(clock, monkeypatch):
    from autkit.logical import membership

    monkeypatch.setattr(membership, "_batch_size", lambda k: 1)
    query = LogicalGroup.membership_many
    calls = []

    def expire(self, targets, **kwargs):
        answers = query(self, targets, **kwargs)
        calls.append(len(answers))
        clock.advance(2)
        return answers

    monkeypatch.setattr(LogicalGroup, "membership_many", expire)
    result = _contains(["H_0"], elements=["H_0", "S_0"], k=1, timeout_sec=1)
    assert calls == [1] and result["status"] == "timeout" and result["order"] is None
    assert [row["member"] for row in result["results"]] == [None, None]


def test_logical_dimension_is_inferred_from_list_matrices():
    """A list-of-lists matrix gives `k` as an array does, whether it is a generator or the target."""
    identity = [[1, 0], [0, 1]]
    for target, group in ((identity, [identity]), (identity, [np.array(identity)]), (np.array(identity), [identity])):
        result = autkit.logical_gate_membership(None, target, group=group, threads=1)
        assert result["status"] == "ok" and result["k"] == 1 and result["member"] is True
    with pytest.raises(ValueError, match="k is required"):
        autkit.logical_gate_membership(None, "H_0", group=["S_0"], threads=1)


def test_extension_memory_is_admitted_before_the_generators_are_copied():
    """A broadcast int64 stack over the budget is refused before any copy of it is made."""
    import tracemalloc

    group = LogicalGroup(np.zeros((0, 512, 512), dtype=np.uint8), limits=Limits(memory_budget_mb=1, seconds=60))
    stack = np.broadcast_to(np.eye(512, dtype=np.int64), (32, 512, 512))  # 64 MiB if copied, 8 MiB as bytes
    tracemalloc.start()
    try:
        with pytest.raises(ResourceLimit, match="dense generator arrays"):
            group.extend(stack)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20
    assert group.generator_count == 0


def test_list_inputs_and_signs_are_admitted_before_they_are_materialized(monkeypatch):
    """Nested-list generators are measured without building them, and a signed group admits its signs too."""
    import tracemalloc

    group = LogicalGroup(np.zeros((0, 512, 512), dtype=np.uint8), limits=Limits(memory_budget_mb=1, seconds=60))
    rows = [np.eye(512, dtype=np.int64).tolist()] * 32  # about 64 MiB as an int64 array
    tracemalloc.start()
    try:
        with pytest.raises(ResourceLimit, match="dense generator arrays"):
            group.extend(rows)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20 and group.generator_count == 0

    def copied(*_args, **_kwargs):
        raise AssertionError("the signs were copied before the memory admission")

    monkeypatch.setattr(LogicalGroup, "_coerce_signs", copied)
    exact_fit = np.repeat(np.eye(512, dtype=np.uint8)[None], 4, axis=0)  # 1 MiB of generators, plus 2 KiB of signs
    with pytest.raises(ResourceLimit, match="dense generator arrays"):
        LogicalGroup(
            exact_fit, phase="signed", signs=np.zeros((4, 512), dtype=np.uint8), limits=Limits(memory_budget_mb=1)
        )


def test_the_memory_budget_counts_the_native_input_copies():
    """The native chain copies the generators it compiles or adds: both copies count against the budget."""
    identity = np.eye(2048, dtype=np.uint8)[None]  # 4 MiB, and 4 MiB more in the native copy
    with pytest.raises(ResourceLimit, match="dense generator arrays"):
        LogicalGroup(identity, limits=Limits(memory_budget_mb=5, seconds=60))
    group = LogicalGroup(np.zeros((0, 2048, 2048), dtype=np.uint8), limits=Limits(memory_budget_mb=9, seconds=60))
    with pytest.raises(ResourceLimit, match="dense generator arrays"):
        group.extend(identity)  # the copy, the published stack and the native copy: 12 MiB
    assert group.generator_count == 0


def test_signs_of_the_wrong_shape_are_refused_before_they_are_read():
    """A sign list longer than the generators is refused by its shape, not after converting it."""
    import tracemalloc

    h = clifford_matrix("H_0", 1)
    signs = [[0, 0]] * (1 << 20)  # about 48 MiB as an int64 array
    group = LogicalGroup(np.array([h]), phase="signed", signs=np.zeros((1, 2), dtype=np.uint8))
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=r"signs must have shape \(1, 2\)"):
            LogicalGroup(np.array([h]), phase="signed", signs=signs, limits=Limits(memory_budget_mb=1))
        with pytest.raises(ValueError, match=r"signs must have shape \(1, 2\)"):
            group.extend(np.array([h]), signs=signs)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20 and group.generator_count == 1


def test_signs_for_an_empty_generator_set_are_checked_before_they_are_read():
    """Zero generators, given as an empty stack or as [] with k, still refuse a sign list by its shape first."""
    import tracemalloc

    signs = [[0, 0]] * (1 << 18)  # about 12 MiB as an int64 array
    tracemalloc.start()
    try:
        for generators, extra in ((np.zeros((0, 2, 2), dtype=np.uint8), {}), ([], {"k": 1})):
            with pytest.raises(ValueError, match=r"signs must have shape \(0, 2\)"):
                LogicalGroup(generators, phase="signed", signs=signs, limits=Limits(memory_budget_mb=1), **extra)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20


def test_a_waiting_extension_is_admitted_again_against_the_published_stacks(monkeypatch):
    """An extension admitted against an empty group is refused, before building its stacks, once another publishes."""
    import threading

    identity = np.eye(2048, dtype=np.uint8)[None]  # 4 MiB
    group = LogicalGroup(np.zeros((0, 2048, 2048), dtype=np.uint8), limits=Limits(memory_budget_mb=13, seconds=600))
    engine = group._group = _HeldEngine(group._group)
    first = threading.Thread(target=group.extend, args=(identity,))
    first.start()
    outcome: list[BaseException] = []
    concatenated: list[int] = []
    try:
        assert engine.extended.wait(600)  # the first extension has built its stacks and holds the lock
        concatenate = np.concatenate
        monkeypatch.setattr(
            np, "concatenate", lambda arrays, *a, **k: concatenated.append(1) or concatenate(arrays, *a, **k)
        )

        def second():
            try:
                group.extend(identity)  # admitted against the empty group: 4 + 8 MiB of 13
            except BaseException as exc:  # recorded for the assertion
                outcome.append(exc)

        waiting = threading.Thread(target=second)
        waiting.start()
        waiting.join(timeout=0.5)  # let it reach the lock before the first publishes
    finally:
        engine.release.set()
        first.join(timeout=600)
    waiting.join(timeout=600)
    assert (
        not waiting.is_alive() and isinstance(outcome[0], ResourceLimit) and "dense generator arrays" in str(outcome[0])
    )
    assert concatenated == [] and group.generator_count == 1 and group.generator_ids == ("0",)


class _FailingIds(tuple):
    """Generator names whose unpacking fails, as an allocation of the published name tuple would."""

    def __iter__(self):
        raise MemoryError("injected at the generator-name tuple")


@pytest.mark.parametrize("point", ["names", "concatenate", "native", "statistics"])
def test_an_allocation_failure_while_extending_never_misnames_a_generator(monkeypatch, point):
    """Before the chain changes a failure leaves the group as it was; after it, the group is unusable."""
    h, s = clifford_matrix("H_0", 1), clifford_matrix("S_0", 1)
    group = LogicalGroup(np.zeros((0, 2, 2), dtype=np.uint8))
    engine = group._group

    class _Failing:
        def __getattr__(self, name):
            return getattr(engine, name)

        def extend(self, *args):
            engine.extend(*args)
            raise MemoryError("injected after the native extension")

        def statistics(self):
            raise MemoryError("injected at the published statistics")

    with monkeypatch.context() as patch:
        if point == "names":
            names = group._extension_ids
            patch.setattr(group, "_extension_ids", lambda count, ids: _FailingIds(names(count, ids)))
        elif point == "concatenate":
            patch.setattr(np, "concatenate", lambda *_a, **_k: (_ for _ in ()).throw(MemoryError("injected")))
        else:
            failing = _Failing()
            if point == "native":
                patch.setattr(group, "_group", failing)
            else:
                patch.setattr(group, "_group", type("_Stats", (), {
                    "__getattr__": lambda self, name: getattr(engine, name),
                    "statistics": failing.statistics,
                })())  # fmt: skip
        with pytest.raises(MemoryError):
            group.extend(np.array([h], dtype=np.uint8))
    if point in ("names", "concatenate"):
        group.extend(np.array([s], dtype=np.uint8))
        assert group.generator_ids == ("0",)
        assert group.membership(h).member is False
        assert group.membership(s).word.runs() == [("0", 1)]
    else:
        with pytest.raises(RuntimeError, match="unusable"):
            group.membership(h)


def test_binary_inputs_are_copied_once_as_bytes():
    """Wide integer generators are checked in place and copied once as `uint8`; non-binary values are refused."""
    import tracemalloc

    from autkit.logical.group import _binary

    wide = np.eye(4, dtype=np.int64)
    out = _binary(wide, "m")
    assert out.dtype == np.uint8 and out.flags.c_contiguous and np.array_equal(out, wide)
    wide[0, 0] = 0
    assert out[0, 0] == 1  # a snapshot
    stack = np.broadcast_to(np.eye(1024, dtype=np.int64), (2, 1024, 1024))  # 16 MiB if copied as int64
    tracemalloc.start()
    try:
        assert _binary(stack, "m").nbytes == 2 << 20
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 3 << 20  # the 2 MiB result, no int64 or boolean temporaries
    for bad in (np.array([[2]], dtype=np.int64), np.array([[-1]], dtype=np.int8), np.array([[256]], dtype=np.int16)):
        with pytest.raises(ValueError, match="strictly binary"):
            _binary(bad, "m")
    with pytest.raises(TypeError):
        _binary(np.eye(2), "m")


def test_extending_a_group_keeps_generator_ids_distinct():
    """A custom name that holds a later position is skipped, and colliding names are refused."""
    h, s = clifford_matrix("H_0", 1), clifford_matrix("S_0", 1)
    group = LogicalGroup(np.array([h], dtype=np.uint8), generator_ids=["1"])
    group.extend(np.array([s], dtype=np.uint8))
    assert group.generator_ids == ("1", "2")
    assert group.membership(h).word.runs() == [("1", 1)]
    assert group.membership(s).word.runs() == [("2", 1)]
    with pytest.raises(ValueError, match="generator_ids"):
        group.extend(np.array([s], dtype=np.uint8), generator_ids=["2"])
    assert group.generator_count == 2
    group.extend(np.array([s], dtype=np.uint8), generator_ids=["S"])
    assert group.generator_ids == ("1", "2", "S")


def test_a_word_too_long_to_flatten_keeps_the_decision(monkeypatch):
    def too_long(self, max_leaves=0):
        raise ResourceLimit("flat word too long; keep the compressed program")

    monkeypatch.setattr(Word, "runs", too_long)
    answer = _contains(["H_1", "CZ_(0,1)"], "CNOT_(0,1)", k=2)
    assert answer["member"] is True and answer["word"] is None and "too long" in answer["word_error"]
    result = autkit.find_logical_group(CODE_422, seed=7, threads=1)
    assert result["status"] == "ok" and result["order"] == 36
    assert set(result["gates_found"]) == set(result["gates_unexpanded"]) == {
        "SWAP_(0,1)", "CNOT_(0,1)", "CNOT_(1,0)", "CZ_(0,1)"
    }  # fmt: skip
    explicit = autkit.find_logical_group(CODE_422, gates=("SWAP_(0,1)", "CZ_(0,1)", "H_0"), seed=7, threads=1)
    assert explicit["gates_found"] == explicit["gates_unexpanded"] == ["SWAP_(0,1)", "CZ_(0,1)"]
    member = autkit.logical_gate_membership(CODE_422, "CZ_(0,1)", seed=7, threads=1)
    assert member["member"] is True and member["word"] is None and "word_error" in member


def test_logical_generator_membership_decides_with_a_word():
    contains = _contains
    yes = contains(["H_1", "CZ_(0,1)"], "CNOT_(0,1)", k=2)
    assert yes["member"] and yes["word_verified"] and yes["order"] == 8
    assert yes["word"] == [(0, 1), (1, 1), (0, 1)] and yes["word_verified"]
    assert contains(["H_1", "CZ_(0,1)"], "H_0", k=2)["member"] is False
    trivial = {
        "status": "ok",
        "group": "supplied",
        "order": 1,
        "member": True,
        "word": [],
        "word_verified": True,
        "k": 1,
    }
    assert contains([], np.eye(2, dtype=np.uint8), k=1) == trivial
    assert contains([], np.zeros((0, 0), dtype=np.uint8), k=0)["member"] is True
    undecided = contains(["H_0", "S_0"], "S_0", k=1, limits=Limits(max_work=1))
    assert undecided["member"] is None and undecided["error"] and undecided["status"] == "undecided"


@pytest.mark.parametrize(
    ("code", "gate", "group", "member"),
    [
        (STEANE, "H_0", "automorphism", True),
        (STEANE, [("s", 0), ("h", 0)], "automorphism", True),
        (STEANE, "S[0]", "transversal", True),
        (STEANE, "T[0]", "transversal", False),
        (RM15, "T[0]", "transversal", True),
        (RM15, "H_0", "automorphism", False),
        (CODE_422, "SWAP_(0,1)", "automorphism", True),
        (CODE_422, "CZ_(0,1)", "automorphism", True),
        (CODE_422, "H_0", "automorphism", False),
        (CODE_422, "H_0", "transversal", True),
        (CODE_422, "CNOT_(0,1)", "transversal", True),
        (CODE_422, "CZ[0,1]", "transversal", True),
        (STEANE, [("sdg", 0)], "automorphism", True),
        (CODE_422, [("cx", 0, 1)], "transversal", True),
        (CODE_422, "H_0", "clifford", True),
        (STEANE, "S_0", "clifford", True),
    ],
)
def test_known_code_gates(code, gate, group, member):
    result = autkit.logical_gate_membership(code, gate, group=group, seed=7, threads=1)
    assert result["member"] is member and result["group"] == group
    assert result["group_scope"] == "full-code-group"
    assert set(result["logical_basis"]) == {"lx", "lz", "aligned_to_input"}
    assert (result["word"] is not None) is member


def _recompose_on_stim(result, code):
    """Stim oracle: the composed physical circuit implements ``logical_ops`` on the code, signs included."""
    stim = pytest.importorskip("stim")
    from _code_fixtures import _circuit, _pauli, _signed_member

    from autkit._code_spec import _resolve_code_input
    from autkit.matrix_io import parse_binary_matrix_text

    spec = _resolve_code_input(code, kind="css")
    n, k = int(spec.n), int(result["k"])
    stabilizers = [_pauli(stim, row, n) for row in spec.s_symp]
    lx = [
        _pauli(stim, row, n) for row in parse_binary_matrix_text(result["logical_basis"]["lx"], strip_separators=True)
    ]
    lz = [
        _pauli(stim, row, n) for row in parse_binary_matrix_text(result["logical_basis"]["lz"], strip_separators=True)
    ]
    physical = stim.Tableau.from_circuit(_circuit(stim, result["physical_ops"], n))
    logical = stim.Tableau.from_circuit(_circuit(stim, result["logical_ops"], k))
    assert all(_signed_member(stim, physical(s), stabilizers) for s in stabilizers)
    for j in range(k):
        for axis, rep in (("X", lx[j]), ("Z", lz[j])):
            image = logical(stim.PauliString("_" * j + axis + "_" * (k - j - 1)))
            xs, zs = image.to_numpy()
            expected = stim.PauliString(n) * image.sign
            for q in range(k):
                if xs[q] and zs[q]:
                    expected = expected * (lx[q] * lz[q]) * 1j
                elif xs[q]:
                    expected = expected * lx[q]
                elif zs[q]:
                    expected = expected * lz[q]
            assert _signed_member(stim, expected * physical(rep), stabilizers) is True
    # The Pauli frame: logical_ops == target circuit followed by the frame Pauli.
    target = [tuple(op) for op in result["target_ops"]]
    frame = [tuple(op) for op in result["pauli_frame"]]
    assert stim.Tableau.from_circuit(_circuit(stim, target + frame, k)) == logical


@pytest.mark.parametrize(
    ("code", "gate", "group"),
    [
        (STEANE, [("h", 0), ("s", 0), ("h", 0)], "automorphism"),
        (CODE_422, "CNOT_(0,1)", "transversal"),
        (CODE_422, "CZ_(0,1)", "automorphism"),
        (CODE_422, [("h", 0), ("h", 1), ("swap", 0, 1)], "transversal"),
    ],
)
def test_decomposition_recomposes_to_the_target(code, gate, group):
    result = autkit.logical_gate_membership(code, gate, group=group, seed=7, threads=1)
    assert result["member"] and result["word"]
    k = result["k"]
    assert np.array_equal(autkit.clifford_matrix(result["logical_ops"], k), autkit.clifford_matrix(gate, k))
    ops = [gate] if isinstance(gate, str) else gate
    from autkit.logical.group import _gate_ops

    result["target_ops"] = _gate_ops(gate, k) if isinstance(gate, str) else ops
    _recompose_on_stim(result, code)


def test_clifford_group_decides_a_target_that_needs_an_automorphism_and_a_fold_gate():
    """[[16,10,2]]: an automorphism gate followed by a fold gate lies in neither family's group."""
    code = CODE_16_10_2_TEXT
    found = autkit.find_code_gates(code, families=("swap-transversal", "fold"), seed=7, threads=1)["gates"]
    k = 10
    aut = [autkit.clifford_matrix(g["logical_ops"], k) for g in found["swap-transversal"]["gates"]]
    fold = [autkit.clifford_matrix(g["logical_ops"], k) for g in found["fold"]["gates"]]
    aut_group, fold_group = LogicalGroup(np.array(aut)), LogicalGroup(np.array(fold))
    fold_gate = next(g for g, m in zip(found["fold"]["gates"], fold, strict=True) if not aut_group.contains(m))
    aut_gate = next(
        g for g, m in zip(found["swap-transversal"]["gates"], aut, strict=True) if not fold_group.contains(m)
    )
    target = [tuple(op) for op in aut_gate["logical_ops"]] + [tuple(op) for op in fold_gate["logical_ops"]]
    verdicts = {
        group: autkit.logical_gate_membership(code, target, group=group, seed=7, threads=1)
        for group in ("automorphism", "transversal", "clifford")
    }
    assert verdicts["automorphism"]["member"] is False and verdicts["transversal"]["member"] is False
    result = verdicts["clifford"]
    assert result["member"] is True and result["word_verified"] and result["group_scope"] == "full-code-group"
    assert {gid.split(":")[0] for gid, _ in result["word"]} == {"swap-transversal", "fold"}
    assert result["order"] > max(verdicts["automorphism"]["order"], verdicts["transversal"]["order"])
    assert set(result["family_counts"]) == {"swap-transversal", "transversal-clifford", "fold"}
    result["target_ops"] = target
    _recompose_on_stim(result, code)

    group = autkit.find_logical_group(code, group="clifford", gates=None, seed=7, threads=1)
    assert group["status"] == "ok" and group["order"] == result["order"]
    assert group["group"] == "clifford" and group["group_scope"] == "full-code-group"


@pytest.mark.medium
def test_eberhardt_steffan_162_phase_gates_and_clifford_group():
    """[[162,8,12]] (Eberhardt-Steffan, arXiv:2407.03973): orders checked against an independent enumeration."""
    from _code_fixtures import _bb, _gf2_rank

    side = 9
    hx, hz = _bb(side, side)
    n, cells = hx.shape[1], side * side
    zeros = np.zeros_like(hx)
    stabilizers = np.vstack((np.hstack((hx, zeros)), np.hstack((zeros, hz)))).astype(np.uint8)
    found = find_code_automorphisms({"hx": hx, "hz": hz}, kind="css", seed=7, threads=1)
    automorphisms = LogicalGroup.from_logical_actions(
        logical_actions_from_automorphisms(stabilizers, found["automorphisms"]["generators"])
    )
    assert automorphisms.order == 36
    basis = automorphisms.logical_basis.astype(np.int64)
    k = basis.shape[0] // 2

    def phase_gate(image) -> np.ndarray:
        """Logical action of CZ on every two-cycle and S on every fixed point of the involution ``image``."""
        tau = np.array([image(q // cells, *divmod(q % cells, side)) for q in range(n)])
        assert np.array_equal(tau[tau], np.arange(n))
        physical = np.eye(2 * n, dtype=np.int64)
        physical[np.arange(n), n + tau] = 1  # X_a -> X_a Z_tau(a)
        rank = _gf2_rank(stabilizers)
        assert _gf2_rank(np.vstack((stabilizers, _gf2(stabilizers, physical)))) == rank  # a logical gate
        images = _gf2(basis, physical)
        dual = np.hstack((basis[:, n:], basis[:, :n]))  # <v, L> = v . dual(L)
        return np.hstack((_gf2(images, dual[k:].T), _gf2(images, dual[:k].T))).astype(np.uint8)

    def qubit(block: int, x: int, y: int) -> int:
        return block * cells + (x % side) * side + y % side

    cz_tau0 = phase_gate(lambda b, x, y: qubit(1 - b, -x, -y))
    cz_tau0_omega = phase_gate(lambda b, x, y: qubit(b, -y, -x))
    stack = automorphisms.generators
    assert LogicalGroup(np.vstack((stack, cz_tau0[None]))).order == 7200
    assert LogicalGroup(np.vstack((stack, cz_tau0_omega[None]))).order == 2160

    clifford = autkit.find_logical_group(
        {"hx": hx, "hz": hz}, kind="css", group="clifford", automorphisms=found, gates=None, seed=7, threads=1
    )
    assert clifford["status"] == "ok" and clifford["order"] == 2764800


def test_reused_permutations_give_a_subgroup_and_no_proof_of_absence():
    found = autkit.find_code_automorphisms(CODE_422, kind="css", seed=7, threads=1)
    reused = autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", automorphisms=found["automorphisms"]["generators"])
    assert reused["member"] and reused["word_verified"] and reused["group_scope"] == "uncertified"
    negative = autkit.logical_gate_membership(CODE_422, "H_0", automorphisms=found["automorphisms"]["generators"])
    assert negative["member"] is False and negative["group_scope"] == "uncertified"


def test_dropped_generators_demote_the_scope(monkeypatch):
    """A generator dropped for a reason other than duplication makes a negative answer non-final."""
    from autkit.logical import membership

    real = membership._clifford_gate_rows

    def drop(gates, families, k, **kwargs):
        rows, bases, _dropped = real(gates, families, k, **kwargs)
        return rows, bases, True

    monkeypatch.setattr(membership, "_clifford_gate_rows", drop)
    result = autkit.logical_gate_membership(CODE_422, "H_0", group=["swap-transversal"], seed=7, threads=1)
    assert result["member"] is False and result["group_scope"] == "uncertified"


def test_raw_symplectic_input_derives_its_logical_qubits():
    from autkit._code_spec import _resolve_code_input

    raw = _resolve_code_input(STEANE, kind="css").s_symp
    result = autkit.logical_gate_membership(raw, "H_0", kind="qpcm", seed=7, threads=1)
    assert result["member"] and result["k"] == 1


@pytest.mark.medium
def test_24_18_2_diagonal_and_fold_counts():
    result = autkit.find_code_gates(CODE_24_18_2, families=("diagonal", "fold"), timeout_sec=None)
    assert result["status"] == "ok"
    assert {family: gates["count"] for family, gates in result["gates"].items()} == {"diagonal": 23, "fold": 114}


@pytest.mark.parametrize(("gate", "level"), [("T4[0]", 1), ("U4[0]", 2), ("T[0]T[0]", 2), ("W1/1[0]", 1)])
def test_diagonal_powers_normalise_exactly(gate, level):
    result = autkit.logical_gate_membership(STEANE, gate, group="transversal", level=level)
    assert result["member"] is True


def test_query_resource_limits_become_undecided(monkeypatch):
    def exhausted(self, *args, **kwargs):
        raise ResourceLimit("standard-gate query batch timeout")

    monkeypatch.setattr(LogicalGroup, "standard_gates", exhausted)
    result = autkit.find_logical_group(CODE_422, seed=7, threads=1)
    assert result["status"] == "undecided" and "batch timeout" in result["error"]


@pytest.mark.parametrize("queries", [None, "standard"])
def test_group_description_obeys_deadline(monkeypatch, clock, queries):
    describe = LogicalGroup.describe

    def expire(self, *args, **kwargs):
        result = describe(self, *args, **kwargs)
        clock.advance(2.0)
        return result

    monkeypatch.setattr(LogicalGroup, "describe", expire)
    result = autkit.find_logical_group(CODE_422, gates=queries, timeout_sec=1.0, threads=1)
    assert result["status"] == "timeout"
    assert result["order"] is None and result["gates"] == {}
    assert "deadline" in result["error"]


@pytest.mark.parametrize(
    ("code", "gate", "level", "match"),
    [
        (STEANE, "T[0]", 1, "level"),
        (STEANE, "T[0]", 2, "level"),
        (STEANE, "T[-1]", 3, "negative"),
        (CODE_422, "CZ[0,1]", 1, "level 2, above 1"),
        (STEANE, "T[0]S", 3, "malformed"),
        (STEANE, "T[0][", 3, "malformed"),
        (CODE_422, "CS[0]", 3, "declares 1 controls"),
        (STEANE, "T[0,0]", 3, "declares 0 controls"),
        (CODE_422, "CZ[0,0]", 3, "repeated qubits"),
    ],
)
def test_invalid_diagonal_targets_are_rejected(code, gate, level, match):
    with pytest.raises(ValueError, match=match):
        autkit.logical_gate_membership(code, gate, group="transversal", level=level)


def test_unstabilised_qubit_is_not_a_false_negative():
    """A qubit without checks carries every transversal gate: T from the diagonal family, H and S as folds."""
    empty = np.zeros((0, 1), dtype=np.uint8)
    for gate in ("T[0]", "H_0", "S_0"):
        result = autkit.logical_gate_membership({"hx": empty, "hz": empty}, gate, group="transversal", level=3)
        assert result["status"] == "ok" and result["member"] is True, gate


def test_batch_membership_answers_every_target_from_one_chain(monkeypatch):
    """A list of targets in any form, one search and one compilation, words replayed from `generators`."""
    from autkit.logical import membership

    calls = []
    real = membership._family_logical_group
    monkeypatch.setattr(membership, "_family_logical_group", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    targets = ["CNOT_(0,1)", [("h", 0), ("h", 1), ("swap", 0, 1)], autkit.clifford_matrix("SWAP_(0,1)", 2), "H_0"]
    batch = autkit.logical_gate_membership(CODE_422, gates=targets, group="transversal", seed=7, threads=0)
    assert len(calls) == 1 and batch["status"] == "ok" and batch["order"] == 720
    by_id = {row["id"]: row for row in batch["generators"]}
    for target, result in zip(targets, batch["results"], strict=True):
        single = autkit.logical_gate_membership(CODE_422, target, group="transversal", seed=7, threads=1)
        assert result["member"] is single["member"] is True and single["status"] == "ok"
        # The word replays from the generator rows alone.
        logical = []
        for gid, power in result["word"]:
            ops = [tuple(op) for op in by_id[gid]["logical_ops"]]
            logical += (ops if power > 0 else autkit_inverse(ops)) * abs(power)
        assert np.array_equal(autkit.clifford_matrix(logical, 2), autkit.clifford_matrix(target, 2))
    with pytest.raises(ValueError, match="exactly one of gate and gates"):
        autkit.logical_gate_membership(CODE_422, "H_0", gates=["H_0"])


def autkit_inverse(ops):
    from autkit.logical.group import _inverse_ops

    return _inverse_ops(ops)


def test_group_selectors_compile_a_chosen_subgroup():
    """Automorphisms plus the z-plane fold gates: a subgroup named by families and planes."""
    selected = autkit.find_logical_group(CODE_422, group=["swap-transversal", "fold:z"], gates=["H_0"], seed=7)
    assert selected["group"] == ["swap-transversal", "fold:z"] and selected["group_scope"] == "uncertified"
    families = {row["family"] for row in selected["generators"]}
    assert families == {"swap-transversal", "fold"}
    assert all(row.get("fold_plane", "z") == "z" for row in selected["generators"])
    whole = autkit.find_logical_group(CODE_422, group=["swap-transversal", "transversal-clifford", "fold"], seed=7)
    clifford = autkit.find_logical_group(CODE_422, group="clifford", seed=7)
    assert whole["order"] == clifford["order"] and whole["group_scope"] == clifford["group_scope"]
    one = autkit.logical_gate_membership(CODE_422, "CZ_(0,1)", group=["fold:0"], seed=7)
    assert [row["id"] for row in one["generators"]] == ["fold:0"]
    for bad in (["fold:zz"], ["swap"], []):
        with pytest.raises(ValueError):
            autkit.find_logical_group(CODE_422, group=bad, seed=7)
    with pytest.raises(ValueError, match="no generator has the id"):
        autkit.find_logical_group(CODE_422, group=["fold:999"], seed=7)


def test_find_logical_group_takes_targets_in_any_form():
    result = autkit.find_logical_group(
        CODE_422, group="clifford", gates=["H_0", [("cx", 0, 1)], autkit.clifford_matrix("CZ_(0,1)", 2)], seed=7
    )
    assert set(result["gates"]) == {"H_0", "gate[1]", "gate[2]"} and result["gates_found"] == list(result["gates"])
    ids = {row["id"] for row in result["generators"]}
    assert all(gid in ids for word in result["gates"].values() for gid, _ in word)
    automorphism = autkit.find_logical_group(CODE_422, seed=7)
    named = {gid for word in automorphism["gates"].values() if word for gid, _ in word}
    assert named and {row["id"] for row in automorphism["generators"]} == named
    assert autkit.find_logical_group(CODE_422, gates=None, seed=7)["generators"] == []


def test_membership_reports_status_and_accepts_limits():
    from autkit.advanced import Limits

    stopped = autkit.logical_gate_membership(CODE_422, "H_0", group="clifford", limits=Limits(max_orbit=2))
    assert stopped["status"] == "undecided" and stopped["member"] is None and stopped["error"]
    timeout = autkit.logical_gate_membership(CODE_422, gates=["H_0"], group="clifford", timeout_sec=1e-6)
    assert timeout["status"] == "timeout" and timeout["results"][0]["member"] is None


# Generators given by their circuits: (physical_ops, logical) pairs or rows.
_STEANE_PAIRS = [
    {"id": "H", "physical_ops": [("h", q) for q in range(7)], "logical_ops": "H_0"},
    # Transversal S is logical S^dagger = S Z: equal to S_0 modulo Paulis.
    {"id": "S", "physical_ops": [("s", q) for q in range(7)], "logical_ops": "S_0"},
]


@pytest.mark.parametrize(
    ("code", "generators", "gate"),
    [
        (STEANE, _STEANE_PAIRS, "XZY_0"),
        (STEANE, _STEANE_PAIRS, [("h", 0), ("sdg", 0), ("h", 0)]),
        # Logical labels omitted: derived from the physical circuits, X/Y-plane gates included.
        (
            CODE_422,
            [([("h", q) for q in range(4)], None), ([("sqrt_x", q) for q in range(4)], None)],
            [("swap", 0, 1), ("cz", 0, 1), ("h", 0), ("h", 1)],
        ),
    ],
)
def test_circuit_generators_answer_with_a_word_and_its_physical_circuit(code, generators, gate):
    result = autkit.logical_gate_membership(code, gate, group=generators)
    assert result["status"] == "ok" and result["member"] is True and result["word_verified"]
    assert result["group"] == "supplied" and result["group_scope"] == "uncertified"
    assert result["family_counts"] == {"supplied": len(generators)}
    rows = {row["id"]: row for row in result["generators"]}
    assert {gid for gid, _ in result["word"]} <= set(rows)
    k = result["k"]
    # Each row's logical_ops is the exact action of its physical circuit; the word's
    # physical circuit is the generators' circuits in word order.
    basis = result["logical_basis"]
    for row in rows.values():
        exact = {**row, "k": k, "logical_basis": basis, "pauli_frame": [], "target_ops": row["logical_ops"]}
        _recompose_on_stim(exact, code)
    from autkit.logical.group import _gate_ops, _word_ops

    assert result["physical_ops"] == [
        list(op) for op in _word_ops(result["word"], {i: r["physical_ops"] for i, r in rows.items()})
    ]
    result["target_ops"] = _gate_ops(gate, k)
    _recompose_on_stim(result, code)  # physical_ops == gate then pauli_frame, signs included


def test_circuit_generators_keep_the_stated_label_and_add_the_exact_pauli():
    result = autkit.logical_gate_membership(STEANE, "S_0", group=_STEANE_PAIRS)
    rows = {row["id"]: row for row in result["generators"]}
    assert rows["H"]["logical_ops"] == [["h", 0]]
    assert rows["S"]["logical_ops"] == [["s", 0], ["z", 0]]
    assert result["word"] == [("S", 1)] and result["pauli_frame"] == [["z", 0]]


def test_circuit_iterators_survive_validation_and_pauli_replay():
    generator = {
        "physical_ops": iter([("s", q) for q in range(7)]),
        "logical_ops": iter([("s", 0)]),
    }
    result = autkit.logical_gate_membership(STEANE, "S_0", group=iter([generator]))
    assert result["order"] == 2 and result["member"] and result["word_verified"]
    assert result["pauli_frame"] == [["z", 0]]


def test_target_iterators_preserve_pauli_signs():
    targets = [iter([("s", 0)]), iter([("s", 0), ("z", 0)])]
    result = autkit.logical_gate_membership(STEANE, gates=targets, group=_STEANE_PAIRS)
    first, second = result["results"]
    assert first["word_verified"] and second["word_verified"]
    assert first["word"] == second["word"] == [("S", 1)]
    assert first["pauli_frame"] == [["z", 0]] and second["pauli_frame"] == []
    assert second["gate"] == [["s", 0], ["z", 0]]


def test_circuit_generators_decide_a_non_member():
    result = autkit.logical_gate_membership(STEANE, gates=["S_0", "H_0"], group=_STEANE_PAIRS[:1])
    assert result["status"] == "ok" and result["order"] == 2
    assert [r["member"] for r in result["results"]] == [False, True]
    assert result["results"][0]["word"] is None


def test_circuit_generators_with_a_wrong_logical_label_raise():
    wrong = [{"id": "H", "physical_ops": [("h", q) for q in range(7)], "logical_ops": "S_0"}]
    with pytest.raises(ValueError, match="generator 'H'.*different logical gate"):
        autkit.logical_gate_membership(STEANE, "H_0", group=wrong)


@pytest.mark.parametrize(
    "physical",
    [
        [("h", 0)],  # maps a stabilizer outside the stabilizer group
        [("x", 0)],  # keeps the group unsigned but flips ZZZZ
    ],
)
def test_circuit_generators_that_break_the_code_raise(physical):
    with pytest.raises(ValueError, match="generator '0'.*does not preserve the stabilizer group"):
        autkit.logical_gate_membership(CODE_422, "H_0", group=[(physical, None)])


def test_circuit_generators_reject_unsupported_or_mixed_input():
    with pytest.raises(ValueError, match="not a Clifford gate"):
        autkit.logical_gate_membership(CODE_422, "H_0", group=[([("t", 0)], None)])
    with pytest.raises(ValueError, match="in range"):
        autkit.logical_gate_membership(CODE_422, "H_0", group=[([("h", 4)], None)])
    with pytest.raises(ValueError, match="or none of them"):
        _contains([([("h", 0)], "H_0"), "S_0"], "H_0", k=1)
    with pytest.raises(ValueError, match="need logical_ops"):
        _contains([([("h", 0)], None)], "H_0", k=1)


def test_logical_generator_membership_expands_the_word_of_circuit_pairs():
    pairs = [([("h", 0), ("h", 1)], "H_0"), ({"physical_ops": [("s", 0), ("cx", 0, 1)], "logical_ops": "S_0"})]
    answer = _contains(pairs, "XYZ_0", k=1)
    assert answer["member"] is True and answer["word_verified"]
    from autkit.logical.group import _word_ops

    expected = _word_ops(answer["word"], {0: [("h", 0), ("h", 1)], 1: [("s", 0), ("cx", 0, 1)]})
    assert answer["physical_ops"] == expected
    logical = [op for position, power in answer["word"] for op in ([("h", 0)], [("s", 0)])[position] * abs(power)]
    assert np.array_equal(clifford_matrix(logical, 1), clifford_matrix("XYZ_0", 1))
    assert _contains(pairs[:1], "S_0", k=1)["physical_ops"] is None
    assert "physical_ops" not in _contains(["H_0"], "H_0", k=1)


_CLIFFORD_OPS = [
    ("h", 0), ("s", 0), ("sdg", 0), ("x", 0), ("y", 0), ("z", 0), ("sqrt_x", 0), ("sqrt_x_dag", 0),
    ("sqrt_y", 0), ("sqrt_y_dag", 0), ("cx", 0, 1), ("cz", 0, 1), ("swap", 0, 1), ("xcx", 0, 1), ("ycy", 0, 1),
]  # fmt: skip


@pytest.mark.parametrize("op", _CLIFFORD_OPS)
def test_physical_gates_have_exact_inverses_and_signs(op):
    """Each supported physical gate: its inverse undoes it, and its tracked signs match Stim."""
    stim = pytest.importorskip("stim")
    from _code_fixtures import _circuit

    from autkit.logical.group import _word_ops
    from autkit.quantum.pauli_tableau import _clifford_circuit_signs

    circuit = [op, ("s", 1), ("h", 0)]
    inverse = _word_ops([(0, -1)], {0: circuit})
    assert stim.Tableau.from_circuit(_circuit(stim, circuit + inverse, 2)) == stim.Tableau(2)
    tableau = stim.Tableau.from_circuit(_circuit(stim, [op], 2))
    _rows, signs = _packed(tableau, 2)
    np.testing.assert_array_equal(_clifford_circuit_signs([op], 2), 2 * signs.astype(np.int64))


def test_batch_membership_converts_targets_one_batch_at_a_time(monkeypatch):
    """Each batch is converted when it is queried, and verdicts keep the target order around diagonal gates."""
    from autkit.logical import membership

    seen = []

    class Compiled:
        k = 1

        def membership_many(self, batch, threads=0, seconds=None):
            seen.append(batch.shape)
            return [type("Answer", (), {"member": False, "word": None, "word_verified": False})()] * len(batch)

    monkeypatch.setattr(membership, "_batch_size", lambda k: 2)
    answers = membership._membership_batches(Compiled(), ["H_0", "S_0", "XZY_0", "H_0", "S_0"], threads=1)
    assert len(answers) == 5 and seen == [(2, 2, 2), (2, 2, 2), (1, 2, 2)]

    targets = ["T[0]", "H_0", "S[0]", "CNOT_(0,1)", "Z[1]", "SWAP_(0,1)"]
    batch = autkit.logical_gate_membership(CODE_422, gates=targets, group="transversal", seed=7, threads=1)
    assert [row["gate"] for row in batch["results"]] == targets
    assert all(row["member"] is not None for row in batch["results"])


def _random_symplectic(k: int, rng: np.random.Generator, steps: int) -> np.ndarray:
    """A product of `steps` random symplectic transvections `v -> v + B(v, u) u`."""
    d = 2 * k
    j = np.zeros((d, d), dtype=np.int64)
    j[:k, k:] = np.eye(k, dtype=np.int64)
    j[k:, :k] = np.eye(k, dtype=np.int64)
    out = np.eye(d, dtype=np.int64)
    for _ in range(steps):
        u = rng.integers(0, 2, d)
        out = (out @ ((np.eye(d, dtype=np.int64) + np.outer(j @ u, u)) & 1)) & 1
    return out.astype(np.uint8)


@pytest.mark.medium
def test_ten_qubit_clifford_orbits_certify_order():
    """|Sp(20, 2)| from H, S and CNOT: every orbit reaches its Witt bound, words replay."""
    k = 10
    gens = _clifford_generators(k)
    group = LogicalGroup(np.array(gens, dtype=np.uint8))
    order = 2 ** (k * k)
    for i in range(1, k + 1):
        order *= 4**i - 1
    assert group.order == order == full_clifford_order(k)
    stats = group.statistics()
    assert stats["orbit_bound"] and stats["bound_levels"] == 2 * k
    rng = np.random.default_rng(3)
    for _ in range(3):
        target = _random_symplectic(k, rng, 3 * k)
        answer = group.membership(target)
        assert answer.member and answer.word_verified
        assert np.array_equal(_replay(answer.word, gens), target)
        assert np.array_equal(_tokens_replay(answer.word.tokens(), gens), target)
    assert group.standard_gates().missing == []


def test_chain_matches_enumeration_on_random_small_groups():
    """Order and membership of random subgroups of Sp(2k, 2), k <= 3, against breadth-first enumeration."""
    rng = np.random.default_rng(20261021)
    checked = 0
    while checked < 40:
        k = int(rng.integers(1, 4))
        gens = [_random_symplectic(k, rng, int(rng.integers(1, 2 * k + 2))) for _ in range(int(rng.integers(1, 4)))]
        elements = _closure(gens, 20000)
        if elements is None:
            continue
        group = LogicalGroup(np.array(gens, dtype=np.uint8))
        assert group.order == len(elements)
        targets = [_random_symplectic(k, rng, 2 * k + 2) for _ in range(6)]
        targets += [np.frombuffer(e, dtype=np.uint8).reshape(2 * k, 2 * k) for e in sorted(elements)[:6]]
        for target, answer in zip(targets, group.membership_many(np.array(targets)), strict=True):
            assert answer.member == (target.tobytes() in elements)
            if answer.member:
                assert answer.word_verified and np.array_equal(_replay(answer.word, gens), target)
        checked += 1


def test_reducible_groups_are_certified_by_invariant_subspaces():
    """Sp(16, 2) x Sp(4, 2) on qubits 0-7 and 8-9: the preserved subspaces bound every orbit."""
    k = 10
    table = standard_logical_gates(k)
    gens = [table[f"H_{i}"] for i in range(k)] + [table[f"S_{i}"] for i in range(k)]
    gens += [table[f"CNOT_({i},{i + 1})"] for i in range(7)] + [table["CNOT_(8,9)"]]
    group = LogicalGroup(np.array(gens, dtype=np.uint8))
    assert group.order == full_clifford_order(8) * full_clifford_order(2)
    assert group.statistics()["orbit_bound"]
    assert group.contains(table["CNOT_(8,9)"]) and not group.contains(table["CNOT_(7,8)"])


def test_a_stopped_compilation_reports_what_it_knew():
    """A limit stop keeps the orbits found and reports no order."""
    gens = _clifford_generators(10)
    with pytest.raises(ResourceLimit) as stop:
        LogicalGroup(np.array(gens, dtype=np.uint8), limits=Limits(max_total_orbit=20000))
    stats = stop.value.statistics
    assert stats is not None and stats["exact"] is False and stats["order_decimal"] is None
    assert len(stats["orbit_lengths"]) == 20 and max(stats["orbit_lengths"]) > 1
    assert {"probes", "bound_levels", "orbit_bound"} <= set(stats)


def test_signed_full_clifford_group_reaches_its_orbit_bounds():
    """H, S, CNOT and one Pauli generate the signed Clifford group: order |Sp(2k, 2)| 4^k."""
    k = 6
    d = 2 * k
    gens = _clifford_generators(k)
    rows = np.array([*gens, np.eye(d, dtype=np.uint8)], dtype=np.uint8)
    signs = np.zeros((len(rows), d), dtype=np.uint8)
    signs[-1, 0] = 1
    group = LogicalGroup(rows, phase="signed", signs=signs)
    assert group.order == full_clifford_order(k) * 4**k
    assert group.statistics()["orbit_bound"]


@pytest.mark.parametrize("code", [CODE_422, STEANE, RM15], ids=["4-2-2", "steane", "rm15"])
def test_kernel_order_above_the_compiled_limit_equals_the_compiled_order(code, monkeypatch):
    """Above `MAX_LOGICAL_QUBITS` the order comes from the generators' action on logical classes."""
    from autkit.logical import group as logical_group

    automorphisms = find_code_automorphisms(code, kind="css", seed=7, threads=1)
    compiled = autkit.find_logical_group(code, automorphisms=automorphisms, gates=None, threads=1)
    monkeypatch.setattr(logical_group, "MAX_LOGICAL_QUBITS", 0)
    kernel = autkit.find_logical_group(code, automorphisms=automorphisms, gates=None, threads=1)
    assert kernel["logical_order_method"] == "logical-class-chain"
    assert kernel["order"] == compiled["order"] < int(compiled["automorphism_order"])


def test_gate_family_groups_above_the_compiled_limit_are_undecided(monkeypatch):
    """Above `MAX_LOGICAL_QUBITS` the gate families' group has no stabilizer chain: an undecided result, not an error."""
    from autkit.logical import group as logical_group

    monkeypatch.setattr(logical_group, "MAX_LOGICAL_QUBITS", 0)
    result = autkit.find_logical_group(STEANE, kind="css", group="clifford", gates=None, seed=7, threads=1)
    assert result["status"] == "undecided" and result["order"] is None
    assert "at most 0 logical qubits" in result["error"]


def test_logical_group_extend_is_atomic_on_invalid_input_and_respects_max_slp() -> None:
    from autkit.logical.group import Limits, LogicalGroup, ResourceLimit, clifford_matrix

    h0 = clifford_matrix("H_0", 1)
    s0 = clifford_matrix("S_0", 1)
    group = LogicalGroup([h0])
    assert group.order == 2 and len(group.generator_ids) == 1
    with pytest.raises(ValueError, match="symplectic"):
        group.extend([s0, np.zeros((2, 2), dtype=np.uint8)])
    assert group.order == 2 and len(group.generator_ids) == 1

    small_slp = LogicalGroup([h0])
    with pytest.raises(ResourceLimit, match="SLP") as exc_info:
        small_slp.extend([s0], limits=Limits(max_slp=1))
    assert exc_info.value.statistics is not None
    assert exc_info.value.statistics["exact"] is False
    with pytest.raises(RuntimeError, match="unusable"):
        _ = small_slp.order
    with pytest.raises(RuntimeError, match="unusable"):
        small_slp.contains(h0)
    with pytest.raises(RuntimeError, match="unusable"):
        small_slp.extend([s0])


def test_logical_group_elements_budget_action_order_bijection_and_wide_symplectic_validation() -> None:
    import autkit._logical_group_native as native
    from autkit.logical.group import symplectic_group_order

    gens = [
        clifford_matrix("CNOT_(0,1)", 2),
        clifford_matrix("H_0", 2),
        clifford_matrix("H_1", 2),
        clifford_matrix("S_0", 2),
    ]
    compile_work = int(LogicalGroup(gens).statistics()["work"])
    tight = LogicalGroup(gens, limits=Limits(max_work=compile_work))
    assert tight.order == 720
    with pytest.raises(ResourceLimit, match="work budget exceeded"):
        tight.elements()

    # Non-bijective physical permutation row must be rejected by logical_action_order.
    stab = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
    bad_perms = np.array([[0, 0, 0, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="permutation of range"):
        native.logical_action_order(stab, bad_perms, 1024, 0, 5.0)

    # symplectic_group_order validates shape and symplecticness even beyond 2 * MAX_LOGICAL_QUBITS.
    with pytest.raises(ValueError, match="uniform"):
        symplectic_group_order([np.eye(2, dtype=np.uint8), np.eye(4, dtype=np.uint8)])
    wide_dim = 2050
    wide_bad = np.zeros((wide_dim, wide_dim), dtype=np.uint8)
    with pytest.raises(ValueError, match="symplectic"):
        symplectic_group_order([wide_bad])
    assert symplectic_group_order([np.eye(wide_dim, dtype=np.uint8)]) is None


def test_a_failed_extension_waits_for_running_queries():
    # membership() and extend() both release the GIL; a failing extend discards the engine, so it must wait for
    # queries that are still using it (this crashed with a use-after-free).
    from autkit import _logical_group_native as native

    h, s = clifford_matrix("H_0", 1), clifford_matrix("S_0", 1)
    wrapper = LogicalGroup(np.array([h, s], dtype=np.uint8))
    group, limits = wrapper._group, wrapper._limits.as_native(1)
    targets = np.ascontiguousarray(np.repeat(h[None], 100_000, axis=0), dtype=np.uint8)

    def query():
        try:
            return len(group.membership(targets, None, False, False, 1 << 20, 60.0, 1))
        except ValueError:
            return -1  # the extension ran first and left the group unusable

    def extend():
        with pytest.raises(native.ResourceLimit):
            group.extend(np.zeros((0, 2, 2), dtype=np.uint8), None, dict(limits, max_generators=1))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        answered = pool.submit(query)
        pool.submit(extend).result()
        assert answered.result() in (len(targets), -1)


def test_a_query_waiting_for_an_extension_honours_its_time_budget():
    # The wait for the engine counts against the query's budget: a 1 ms query
    # that finds a long extension holding the engine stops before it finishes.
    import threading

    from autkit import _logical_group_native as native

    h, s = clifford_matrix("H_0", 1), clifford_matrix("S_0", 1)
    many = np.ascontiguousarray(np.repeat(h[None], 400_000, axis=0), dtype=np.uint8)
    for _attempt in range(5):
        wrapper = LogicalGroup(np.array([h, s], dtype=np.uint8))
        group, limits = wrapper._group, wrapper._limits.as_native(1)
        finished = threading.Event()

        def extend(group=group, limits=limits, finished=finished):
            group.extend(many, None, dict(limits, max_generators=10**9))
            finished.set()

        worker = threading.Thread(target=extend)
        worker.start()
        stopped_before_finish = None
        while stopped_before_finish is None and not finished.is_set():
            try:
                group.membership(h[None].copy(), None, False, False, 1 << 20, 0.001, 1)
            except native.ResourceLimit as exc:
                assert "time limit" in str(exc)
                stopped_before_finish = not finished.is_set()
            else:
                finished.wait(0.001)  # leave the engine free for the extension to take
        worker.join(timeout=600)  # a watchdog for a hung extension only
        assert not worker.is_alive()
        if stopped_before_finish is not None:
            assert stopped_before_finish, "the query waited for the extension instead of stopping at its budget"
            return
    pytest.fail("no query found the extension holding the engine in five attempts")


class _HeldEngine:
    """A native group whose first `extend` waits, after its native work, until released."""

    def __init__(self, engine):
        import threading

        self._engine = engine
        self.extended = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def extend(self, *args):
        self.calls += 1
        held = self.calls == 1
        self._engine.extend(*args)
        if held:
            self.extended.set()
            assert self.release.wait(600)


class _FailingPublication(_HeldEngine):
    """A held engine whose statistics, read to publish the first extension, raise `MemoryError`."""

    def statistics(self):
        if self.calls == 1 and not getattr(self, "failed", False):
            self.failed = True
            raise MemoryError("injected at publication")
        return self._engine.statistics()


def _held_query(group, target, **kwargs):
    """Start `group.membership(target)` in a thread; its answer or exception lands in the returned list."""
    import threading

    answers: list[object] = []

    def query():
        try:
            answers.append(group.membership(target, **kwargs))
        except Exception as exc:  # recorded for the assertion
            answers.append(exc)

    thread = threading.Thread(target=query)
    thread.start()
    return thread, answers


def test_a_query_waiting_for_a_publication_keeps_its_deadline():
    """A word naming an unpublished generator waits at most the query's time limit, then stops undecided."""
    import threading

    h = clifford_matrix("H_0", 1)
    group = LogicalGroup(np.zeros((0, 2, 2), dtype=np.uint8))
    engine = group._group = _HeldEngine(group._group)
    writer = threading.Thread(target=group.extend, args=(np.array([h], dtype=np.uint8),))
    writer.start()
    try:
        assert engine.extended.wait(600)
        reader, answers = _held_query(group, h, seconds=0.02)
        reader.join(timeout=120)  # a watchdog: the reader must not wait for the publication
        assert not reader.is_alive()
    finally:
        engine.release.set()
        writer.join(timeout=600)
    assert isinstance(answers[0], ResourceLimit) and "time limit" in str(answers[0])
    assert group.membership(h).word.runs() == [("0", 1)]


def test_a_failed_publication_releases_its_readers_and_leaves_the_group_unusable():
    """An error while publishing an extension marks the group unusable and wakes every waiting query."""
    import threading

    h = clifford_matrix("H_0", 1)
    group = LogicalGroup(np.zeros((0, 2, 2), dtype=np.uint8))
    engine = group._group = _FailingPublication(group._group)
    raised: list[BaseException] = []

    def extend():
        try:
            group.extend(np.array([h], dtype=np.uint8))
        except BaseException as exc:  # recorded for the assertion
            raised.append(exc)

    writer = threading.Thread(target=extend)
    writer.start()
    assert engine.extended.wait(600)
    reader, answers = _held_query(group, h)
    engine.release.set()
    writer.join(timeout=600)
    reader.join(timeout=120)  # a watchdog for a reader left waiting
    assert not reader.is_alive() and not writer.is_alive()
    assert isinstance(raised[0], MemoryError)
    assert isinstance(answers[0], RuntimeError) and "unusable" in str(answers[0])
    with pytest.raises(RuntimeError, match="unusable"):
        group.membership(h)


def test_an_extension_waiting_for_another_honours_its_time_limit():
    """The wait for a running extension counts against the time limit, and stopping in it changes nothing."""
    import threading

    h, s = clifford_matrix("H_0", 1), clifford_matrix("S_0", 1)
    group = LogicalGroup(np.zeros((0, 2, 2), dtype=np.uint8))
    engine = group._group = _HeldEngine(group._group)
    first = threading.Thread(target=group.extend, args=(np.array([h], dtype=np.uint8),))
    first.start()
    try:
        assert engine.extended.wait(600)
        with pytest.raises(ResourceLimit, match="waiting for a concurrent extension"):
            group.extend(np.array([s], dtype=np.uint8), limits=Limits(seconds=0.05))
    finally:
        engine.release.set()
        first.join(timeout=600)
    assert not first.is_alive() and group.generator_ids == ("0",)
    group.extend(np.array([s], dtype=np.uint8))  # still usable
    assert group.generator_ids == ("0", "1") and group.order == 6


def test_concurrent_extensions_and_queries_see_consistent_generator_names():
    """Extensions run one at a time, and a query naming an unpublished generator waits for its name."""
    import threading

    h, s = clifford_matrix("H_0", 1), clifford_matrix("S_0", 1)
    group = LogicalGroup(np.zeros((0, 2, 2), dtype=np.uint8))
    engine = group._group = _HeldEngine(group._group)
    answers: list[object] = []

    def query():
        try:
            answers.append(group.membership(h).word.runs())
        except Exception as exc:  # recorded for the assertion below
            answers.append(exc)

    first = threading.Thread(target=group.extend, args=(np.array([h], dtype=np.uint8),))
    first.start()
    assert engine.extended.wait(600)  # H_0 is in the native chain; its name is not yet published
    second = threading.Thread(target=group.extend, args=(np.array([s], dtype=np.uint8),))
    reader = threading.Thread(target=query)
    second.start()
    reader.start()
    second.join(timeout=0.5)  # unserialized, the second extension would finish here under the first's name
    reader.join(timeout=0.5)
    engine.release.set()
    for thread in (first, second, reader):
        thread.join(timeout=600)
        assert not thread.is_alive()
    assert group.generator_ids == ("0", "1")
    assert answers == [[("0", 1)]]
    assert group.membership(h).word.runs() == [("0", 1)]
    assert group.membership(s).word.runs() == [("1", 1)]


def test_logical_class_chain_order_is_undecided_past_its_memory_budget() -> None:
    """The class chain counts its classes and stabilizer chain against the budget (it held 272 MiB at n=1500)."""
    from autkit.logical.membership import _kernel_logical_order

    n = 160  # every qubit logical; the cyclic qubit shift acts faithfully with order n
    logicals = np.eye(2 * n, dtype=np.uint8)
    shift = np.roll(np.arange(n), 1)
    tripled = np.concatenate([shift, n + shift, 2 * n + shift])[None, :]
    assert _kernel_logical_order(logicals, tripled) == {"order": n, "logical_order_method": "logical-class-chain"}
    capped = _kernel_logical_order(logicals, tripled, memory_budget_mb=1)
    assert capped["status"] == "undecided" and "memory budget" in capped["error"]


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.int64])
def test_logical_class_chain_order_admits_its_input_copies_before_making_them(dtype: type) -> None:
    """The wrapper masked the logicals (`& 1`) before resolving the budget: 9 MB of copies under a 1 MiB budget."""
    import tracemalloc

    from autkit.logical.membership import _kernel_logical_order

    n = 1500
    logicals = np.eye(2 * n, dtype=dtype)
    shift = np.roll(np.arange(n), 1)
    tripled = np.concatenate([shift, n + shift, 2 * n + shift])[None, :]
    tracemalloc.start()
    try:
        capped = _kernel_logical_order(logicals, tripled, memory_budget_mb=1)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert capped["status"] == "undecided" and "memory budget" in capped["error"]
    assert peak < (1 << 20), peak


def test_logical_class_chain_order_reads_noncanonical_bool_bytes_as_true() -> None:
    """A bool view of bytes other than 0/1 is True wherever nonzero; its raw bytes (2) masked to 0 gave order 1."""
    from autkit.logical.membership import _kernel_logical_order

    logicals = (2 * np.eye(2, dtype=np.uint8)).view(np.bool_)
    swap = np.array([[1, 0, 2]], dtype=np.int64)  # X <-> Z on the one qubit: a nontrivial logical action
    expected = _kernel_logical_order(np.asarray(logicals, dtype=np.uint8), swap)
    assert expected == {"order": 2, "logical_order_method": "logical-class-chain"}
    assert _kernel_logical_order(logicals, swap) == expected


@pytest.mark.parametrize("extra", [{"engine_options": {"certify": False}}, {"decompose": False}])
def test_calls_that_run_no_search_refuse_its_options(extra: dict[str, object]) -> None:
    # Reused automorphisms and circuit generators accepted engine_options and decompose=False and did nothing.
    automorphisms = find_code_automorphisms(CODE_422, kind="css")
    pairs = [([("h", q) for q in range(4)] + [("swap", 1, 2)], None)]
    calls = [
        lambda: autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", automorphisms=automorphisms, **extra),
        lambda: autkit.logical_gate_membership(CODE_422, "H_0", group=pairs, **extra),
        lambda: autkit.find_logical_group(CODE_422, kind="css", automorphisms=automorphisms, **extra),
        lambda: autkit.find_code_gates(CODE_422, kind="css", automorphisms=automorphisms, **extra),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="automorphism"):
            call()
