"""The logical stage consumes an automorphism or gate result without redoing upstream work."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from _code_fixtures import CODE_422, steane

import autkit
from autkit import _code_spec
from autkit.automorphism import certification
from autkit.logical import automorphisms as logical_automorphisms
from autkit.logical import gates as gates_module
from autkit.logical import group as lg
from autkit.logical import membership
from autkit.quantum import cycle_input, pauli_tableau
from autkit.quantum import fold_transversal as ft

pytest.importorskip("autkit._logical_group_native")

FAMILIES = ("swap-transversal", "fold", "transversal-clifford")


@pytest.fixture(scope="module")
def found_422():
    return autkit.find_code_automorphisms(CODE_422, kind="css", seed=7, threads=1)


@pytest.fixture(scope="module")
def gates_422(found_422):
    return autkit.find_code_gates(CODE_422, kind="css", families=FAMILIES, automorphisms=found_422, threads=1)


def _forbid(monkeypatch, owner, name):
    calls = []

    def fail(*args, **kwargs):
        calls.append(name)
        raise AssertionError(f"{name} ran")

    monkeypatch.setattr(owner, name, fail)
    return calls


def _count(monkeypatch, owner, name):
    calls = []
    real = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append(name)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, counted)
    return calls


@pytest.mark.parametrize("group", ["automorphism", "transversal", "clifford"])
def test_a_reused_result_is_trusted_on_its_digest(monkeypatch, found_422, group):
    """No search or order recomputation (only the generators are checked); the code fingerprint is computed once per call."""
    _forbid(monkeypatch, certification, "_finalize_desauto_generators_and_order")
    _forbid(monkeypatch, pauli_tableau, "run_qpcm_automorphism_native")
    fingerprints = _count(monkeypatch, membership, "_stabilizer_rowspace_sha256")
    result = autkit.find_logical_group(CODE_422, automorphisms=found_422, group=group, threads=1)
    assert result["status"] == "ok" and result["group_scope"] == "full-code-group"
    assert len(fingerprints) == 1
    fingerprints.clear()
    member = autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", automorphisms=found_422, group=group)
    assert member["member"] is True and len(fingerprints) == 1


def test_a_gate_result_is_consumed_without_recomputing_its_families(monkeypatch, found_422, gates_422):
    expected = {
        group: autkit.find_logical_group(CODE_422, automorphisms=found_422, group=group, threads=1)
        for group in ("automorphism", "transversal", "clifford")
    }
    _forbid(monkeypatch, pauli_tableau, "run_qpcm_automorphism_native")
    _forbid(monkeypatch, ft, "_fold_transversal_search")
    _forbid(monkeypatch, gates_module, "_gate_transversal_clifford")
    _forbid(monkeypatch, gates_module, "_gate_swap_transversal")
    for group, reference in expected.items():
        result = autkit.find_logical_group(CODE_422, automorphisms=gates_422, group=group, threads=1)
        assert result["order"] == reference["order"] and result["group_scope"] == reference["group_scope"]
        assert result.get("family_counts") == reference.get("family_counts")
        assert result["gates_found"] == reference["gates_found"]
    again = autkit.find_code_gates(CODE_422, families=FAMILIES, automorphisms=gates_422, threads=1)
    assert {f: again["gates"][f]["count"] for f in FAMILIES} == {f: gates_422["gates"][f]["count"] for f in FAMILIES}


def test_a_gate_result_family_computed_with_other_options_is_recomputed(monkeypatch, found_422):
    """A fold family found without the involution classes does not answer a call that derives them."""
    generator_folds = autkit.find_code_gates(
        CODE_422, families=("fold",), automorphisms=found_422, derive_involutions=False, threads=1
    )
    searches = _count(monkeypatch, ft, "_fold_transversal_search")
    autkit.find_logical_group(CODE_422, automorphisms=generator_folds, group="transversal", threads=1)
    assert len(searches) == 1
    searches.clear()
    autkit.find_code_gates(CODE_422, families=("fold",), automorphisms=generator_folds, derive_involutions=False)
    assert searches == []


def test_the_clifford_group_skips_the_fold_closure(monkeypatch, found_422, gates_422):
    closures = _count(monkeypatch, ft, "_fold_class_closure")
    clifford = autkit.find_logical_group(CODE_422, automorphisms=found_422, group="clifford", threads=1)
    assert closures == []
    transversal = autkit.find_logical_group(CODE_422, automorphisms=found_422, group="transversal", threads=1)
    assert len(closures) == 1
    # The class representatives with the automorphism gates give the same group.
    assert clifford["order"] == transversal["order"] == int(gates_422["gates"]["fold"]["logical_group_order"]) == 720
    assert clifford["family_counts"]["fold"] < gates_422["gates"]["fold"]["count"]
    assert transversal["family_counts"]["fold"] == gates_422["gates"]["fold"]["count"]
    # A selector naming fold planes keeps the closure.
    autkit.find_logical_group(CODE_422, automorphisms=found_422, group=["swap-transversal", "fold:z"], threads=1)
    assert len(closures) == 2


@pytest.mark.parametrize("code", [CODE_422, steane()], ids=["422", "steane"])
def test_the_transversal_group_extends_the_closure_chain(monkeypatch, code):
    found = autkit.find_code_automorphisms(code, kind="css", seed=7, threads=1)
    reference = autkit.find_logical_group(code, automorphisms=found, group="transversal", threads=1)
    compiles = _count(monkeypatch, lg.LogicalGroup, "__init__")
    closures = _count(monkeypatch, ft, "_fold_class_closure")
    result = autkit.find_logical_group(code, automorphisms=found, group="transversal", threads=1)
    assert len(closures) == 1 and len(compiles) == 1  # the closure's compile only
    assert result["order"] == reference["order"]
    # The chain's generators are the fold rows' logical actions, in row order.
    gates = autkit.find_code_gates(code, kind="css", families=("fold",), automorphisms=found, threads=1)
    k = int(found["code"]["k"])
    stage = gates_module._GateStage(_code_spec._with_logical_basis(_code_spec._resolve_code_input(code, kind="css")))
    stage.group = logical_automorphisms._accept_automorphisms(
        stage.spec, found, found["code"]["stabilizer_rowspace_sha256"]
    )
    gates_module._gate_fold(stage, gates_module._GateOptions())
    rows, _bases, _dropped = membership._clifford_gate_rows(gates["gates"], ("fold",), k)
    assert np.array_equal(stage.fold_chain.generators, np.array([row["uact"] for row in rows], dtype=np.uint8))


def test_an_edited_result_is_rejected(found_422):
    edited = copy.deepcopy(found_422)
    edited["automorphisms"]["order"] = "288"
    with pytest.raises(ValueError, match="digest"):
        autkit.find_logical_group(CODE_422, automorphisms=edited, threads=1)
    edited = copy.deepcopy(found_422)
    edited["automorphisms"]["generators"][0] = edited["automorphisms"]["generators"][1]
    with pytest.raises(ValueError, match="digest"):
        autkit.find_code_gates(CODE_422, families="fold", automorphisms=edited)
    # A recomputed digest does not pass a non-automorphism on.
    forged = copy.deepcopy(found_422)
    degree = len(forged["automorphisms"]["generators"][0])
    forged["automorphisms"]["generators"] = [[1, 0, *range(2, degree)]]
    forged["digest"] = logical_automorphisms._result_digest(forged)
    with pytest.raises(ValueError, match="do not preserve"):
        autkit.find_logical_group(CODE_422, automorphisms=forged, threads=1)
    unversioned = {**found_422, "api_version": 2}
    with pytest.raises(ValueError, match="api_version"):
        autkit.find_logical_group(CODE_422, automorphisms=unversioned, threads=1)
    other = autkit.find_code_automorphisms(([[1, 1, 0, 0]], [[0, 0, 1, 1]]), kind="css", threads=1)
    with pytest.raises(ValueError, match="different code"):
        autkit.logical_gate_membership(CODE_422, "H_0", automorphisms=other)
    classical = autkit.find_code_automorphisms(np.asarray([[1, 1, 1, 1]]), kind="classical", threads=1)
    with pytest.raises(ValueError, match="tripled-QPCM"):
        autkit.find_logical_group(CODE_422, automorphisms=classical, threads=1)


def test_a_withheld_or_missing_group_raises(found_422):
    """`exact=True` without a certificate leaves no group to reuse; nor does a gate result without a search."""
    withheld = autkit.find_code_automorphisms(
        CODE_422, kind="css", exact=True, vectors=np.asarray([[1, 1, 1, 1, 0, 0, 0, 0]]), threads=1
    )
    assert withheld["automorphisms"]["order"] is None
    with pytest.raises(ValueError, match="holds no automorphism group"):
        autkit.find_logical_group(CODE_422, automorphisms=withheld, threads=1)
    diagonal = autkit.find_code_gates(CODE_422, families=("diagonal",), threads=1)
    with pytest.raises(ValueError, match="holds no automorphism group"):
        autkit.find_logical_group(CODE_422, automorphisms=diagonal, threads=1)


def test_external_generators_are_validated(found_422):
    generators = np.asarray(found_422["automorphisms"]["generators"])
    result = autkit.find_logical_group(CODE_422, automorphisms=generators, threads=1)
    assert result["automorphism_order"] == "144" and result["group_scope"] == "uncertified"
    swap = np.arange(12)
    swap[[0, 1]] = swap[[1, 0]]  # X of qubits 0 and 1 only: not a qubit-block action
    with pytest.raises(ValueError, match="do not preserve"):
        autkit.find_logical_group(CODE_422, automorphisms=swap[None, :], threads=1)
    with pytest.raises(ValueError, match="external automorphism dictionary"):
        autkit.find_logical_group(CODE_422, automorphisms={"order": 1}, threads=1)


def _interleaved_cycles(generators: np.ndarray, n: int) -> list[list[tuple[np.int64, ...]]]:
    """Generators in interleaved 1-based cycle notation: point 3q+1, 3q+2, 3q+3 is Z, X, X+Z of qubit q."""
    point = np.empty(3 * n, dtype=np.int64)
    for q in range(n):
        point[q], point[n + q], point[2 * n + q] = 3 * q + 2, 3 * q + 1, 3 * q + 3
    out = []
    for row in generators:
        seen: set[int] = set()
        cycles = []
        for start in range(3 * n):
            if start in seen or row[start] == start:
                continue
            cycle, column = [], start
            while column not in seen:
                seen.add(column)
                cycle.append(np.int64(point[column]))
                column = int(row[column])
            cycles.append(tuple(cycle))
        out.append(cycles)
    return out


def test_cycle_automorphisms_are_read_as_external_input(tmp_path, found_422):
    generators = np.asarray(found_422["automorphisms"]["generators"])
    data = {"order": 144, "auts": _interleaved_cycles(generators, 4), "time": 0.01}
    path = tmp_path / "auts_n4k2d_.pkl"
    path.write_bytes(pickle.dumps(data))
    converted, order = cycle_input.load_cycle_automorphisms(path, 4)
    assert order == "144" and np.array_equal(converted, generators)
    for supplied in (path, str(path), data):
        result = autkit.find_logical_group(CODE_422, automorphisms=supplied, threads=1)
        assert result["automorphism_order"] == "144" and result["reference_order"] == "144"
        assert result["group_scope"] == "uncertified"
    gates = autkit.find_code_gates(CODE_422, families="fold", automorphisms=path)
    assert gates["automorphisms"]["reference_order"] == "144" and gates["automorphisms"]["group_scope"] == "uncertified"


def test_group_families_carry_the_scope_of_the_shared_search():
    """swap-transversal, fold and transversal-clifford state whether their shared group is certified."""
    families = ("swap-transversal", "fold", "transversal-clifford")
    subgroup = autkit.find_code_gates(CODE_422, families=families, low_weight_method="none", threads=1)
    assert subgroup["automorphisms"]["group_scope"] == "uncertified"
    full = autkit.find_code_gates(CODE_422, families=families, threads=1)
    assert full["automorphisms"]["group_scope"] == "full-code-group"
    for result in (subgroup, full):
        scope = result["automorphisms"]["group_scope"]
        assert {result["gates"][family]["group_scope"] for family in families} == {scope}


class _Payload:
    def __reduce__(self):
        import os

        return (os.getcwd, ())


def test_an_external_file_cannot_run_code(tmp_path):
    path = tmp_path / "hostile.pkl"
    path.write_bytes(pickle.dumps({"order": 1, "auts": [], "time": _Payload()}))
    with pytest.raises(ValueError, match="may not reference"):
        cycle_input.load_cycle_automorphisms(path, 4)
    # Arrays and object values are refused; cycle files hold integer and float scalars only.
    path.write_bytes(pickle.dumps({"order": 1, "auts": [], "time": np.zeros(3)}))
    with pytest.raises(ValueError, match="may not reference"):
        cycle_input.load_cycle_automorphisms(path, 4)
    path.write_bytes(pickle.dumps({"order": 1, "auts": [], "time": np.str_("x")}))
    with pytest.raises(ValueError, match="external automorphism file"):
        cycle_input.load_cycle_automorphisms(path, 4)
    bad = {"order": 2, "auts": [[(1, 13)]]}
    with pytest.raises(ValueError, match="outside"):
        cycle_input.cycle_generators(bad, 4)
    with pytest.raises(ValueError, match="repeats"):
        cycle_input.cycle_generators({"order": 2, "auts": [[(1, 2), (2, 3)]]}, 4)


def test_logical_generator_membership_compiles_once_for_many_elements(monkeypatch):
    generators = ["H_1", "CZ_(0,1)"]
    compiles = _count(monkeypatch, lg.LogicalGroup, "__init__")
    batch = autkit.logical_gate_membership(None, gates=["CNOT_(0,1)", "H_0", "SWAP_(0,1)"], group=generators, k=2)
    assert len(compiles) == 1 and batch["order"] == 8
    single = [autkit.logical_gate_membership(None, target, group=generators, k=2) for target in ("CNOT_(0,1)", "H_0")]
    assert [r["member"] for r in batch["results"]][:2] == [r["member"] for r in single]
    assert batch["results"][0]["word"] == single[0]["word"]
    with pytest.raises(ValueError, match="exactly one"):
        autkit.logical_gate_membership(None, "H_0", gates=["H_0"], group=["H_0"], k=1)
    with pytest.raises(ValueError, match="logical generators"):
        autkit.logical_gate_membership(None, "H_0", group="automorphism", k=1)
    with pytest.raises(ValueError, match="k applies to code=None"):
        autkit.logical_gate_membership(CODE_422, "H_0", k=2)


def test_diagonal_targets_share_one_logical_action_table(monkeypatch):
    from autkit.quantum import css_logical

    tables = _count(monkeypatch, css_logical, "CommMethodData")
    result = autkit.logical_gate_membership(
        CODE_422, gates=["Z[0]", "S[0]S[1]", "CZ[0,1]"], group="transversal", level=2, threads=1
    )
    assert len(tables) == 1 and result["status"] == "ok"


def test_results_round_trip_through_json(found_422, gates_422):
    """A result written as JSON (`autkit automorphisms --out-json`) is accepted on its digest."""
    import json

    for result in (found_422, gates_422):
        loaded = json.loads(json.dumps(result))
        reused = autkit.find_logical_group(CODE_422, automorphisms=loaded, group="clifford", threads=1)
        assert reused["order"] == 720 and reused["group_scope"] == "full-code-group"


def test_the_gates_cli_reuses_a_supplied_group(monkeypatch, tmp_path, capsys, found_422):
    import json

    from autkit.console.cli import main

    args = ["gates", "--hx", "1111", "--lx", "0101\n0011", "--families", "fold", "--json"]
    assert main(args) == 0
    searched = json.loads(capsys.readouterr().out)
    _forbid(monkeypatch, pauli_tableau, "run_qpcm_automorphism_native")
    supplied = tmp_path / "found.json"
    supplied.write_text(json.dumps(found_422))
    assert main([*args, "--automorphisms", str(supplied)]) == 0
    reused = json.loads(capsys.readouterr().out)
    assert reused["automorphisms"]["order"] == searched["automorphisms"]["order"] == "144"
    assert reused["gates"]["fold"]["count"] == searched["gates"]["fold"]["count"]
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps({**found_422, "automorphisms": {**found_422["automorphisms"], "order": "288"}}))
    assert main([*args, "--automorphisms", str(edited)]) == 2
    assert "digest" in capsys.readouterr().err


def test_results_hold_one_generator_list_and_consistent_ids(found_422, gates_422):
    assert "generators" not in found_422["raw"] and "perms" not in found_422["raw"]
    assert gates_422["raw"] == {}
    gate_ids = {row["id"] for block in gates_422["gates"].values() for row in block["gates"]}
    for family, block in gates_422["gates"].items():
        assert all(row["id"].startswith(f"{family}:") for row in block["gates"])
        assert all("physical_ops" in row and "logical_ops" in row for row in block["gates"])
    group = autkit.find_logical_group(CODE_422, automorphisms=gates_422, group="transversal", threads=1)
    assert {row["id"] for row in group["generators"]} <= gate_ids
    single = autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", automorphisms=found_422)
    # One swap-transversal gate per automorphism generator.
    counts = {"swap-transversal": len(found_422["automorphisms"]["generators"])}
    assert single["order"] == 36 and single["family_counts"] == counts
    automorphism = autkit.find_logical_group(CODE_422, automorphisms=found_422, threads=1)
    assert automorphism["family_counts"] == counts
    assert {action["id"] for action in automorphism["logical_actions"]} >= {gid for gid, _ in single["word"]}


def test_a_withheld_group_leaves_no_order_in_raw():
    withheld = autkit.find_code_automorphisms(
        CODE_422, kind="css", exact=True, vectors=np.asarray([[1, 1, 1, 1, 0, 0, 0, 0]]), threads=1
    )
    assert withheld["automorphisms"]["order"] is None and withheld["automorphisms"]["exact_withheld_order"]
    raw = withheld["raw"]
    assert not {"order", "orders", "generators", "desauto_backend_reported_order"} & set(raw)


_PAIRS = [([("h", q) for q in range(4)] + [("swap", 1, 2)], None)]


@pytest.mark.parametrize(
    "option",
    [{"seed": 3}, {"tmp_dir": "."}, {"low_weight_method": "stern"}, {"stab_target": 100}],
)
def test_search_options_raise_where_no_search_runs(option: dict) -> None:
    """Circuit generators and code=None run no automorphism search, so its options raise."""
    with pytest.raises(ValueError, match="configure the automorphism search"):
        autkit.logical_gate_membership(CODE_422, "H_0", group=_PAIRS, **option)
    with pytest.raises(ValueError, match="configure the automorphism search"):
        autkit.logical_gate_membership(None, "H_0", group=["H_0"], k=1, **option)


def test_membership_accepts_decompose_for_its_search() -> None:
    plain = autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", group="automorphism")
    split = autkit.logical_gate_membership(CODE_422, "CNOT_(0,1)", group="automorphism", decompose=True)
    assert (split["status"], split["member"], split["order"]) == (plain["status"], plain["member"], plain["order"])
    # decompose is on by default and has nothing to split with reused automorphisms: it is no search option there.
    reused = autkit.logical_gate_membership(
        CODE_422, "H_0", automorphisms=autkit.find_code_automorphisms(CODE_422), decompose=True
    )
    assert reused["status"] in ("ok", "undecided")


def test_reused_gate_families_follow_the_requested_logical_basis():
    """Gate families found in another logical basis are recomputed, not reused, so membership stays exact."""
    empty = np.zeros((0, 2), dtype=np.uint8)
    xz = {"stabilizers": empty, "lx": [[1, 0]], "lz": [[0, 1]]}
    yz = {"stabilizers": empty, "lx": [[1, 1]], "lz": [[0, 1]]}
    swap = [[1, 0, 2]]  # exchanges the X and Z columns: H on the one qubit
    cached = autkit.find_code_gates(xz, kind="qpcm", families="swap-transversal", automorphisms=swap)
    for automorphisms in (swap, cached):
        result = autkit.logical_gate_membership(
            yz, "H_0", kind="qpcm", group=["swap-transversal"], automorphisms=automorphisms
        )
        assert result["status"] == "ok" and result["member"] is False
    same_basis = autkit.logical_gate_membership(
        xz, "H_0", kind="qpcm", group=["swap-transversal"], automorphisms=cached
    )
    assert same_basis["member"] is True and same_basis["word_verified"] is True


@pytest.mark.parametrize(
    "control", [{"low_weight_method": "typo"}, {"stab_target": -3}, {"low_weight_method": "stern"}]
)
@pytest.mark.parametrize("target", ["H_0", "T[0]"])
def test_reused_automorphisms_reject_search_controls(control, target):
    """A search control with reused automorphisms raises, as in find_code_gates, for any target kind."""
    code = {"hx": steane()[0], "hz": steane()[1]}
    found = autkit.find_code_automorphisms(code, threads=1)
    with pytest.raises(ValueError, match="reused automorphisms run none"):
        autkit.find_logical_group(code, automorphisms=found, threads=1, **control)
    with pytest.raises(ValueError, match="reused automorphisms run none"):
        autkit.logical_gate_membership(code, target, group="transversal", automorphisms=found, threads=1, **control)


@pytest.mark.parametrize("decompose", ["false", 0, 1])
def test_decompose_must_be_a_bool_without_reused_automorphisms(decompose):
    with pytest.raises(ValueError, match="decompose must be a boolean"):
        autkit.find_logical_group(CODE_422, decompose=decompose, gates=None, threads=1)


def test_reused_search_controls_are_rejected_before_the_code_is_resolved(monkeypatch):
    """An option-only error is raised before input resolution, so no deadline can turn it into a timeout."""

    def resolve(*_args, **_kwargs):
        raise AssertionError("the code was resolved before the options were checked")

    found = autkit.find_code_automorphisms(CODE_422, threads=1)
    monkeypatch.setattr(membership, "_resolve_code_input", resolve)
    with pytest.raises(ValueError, match="reused automorphisms run none"):
        autkit.find_logical_group(CODE_422, automorphisms=found, low_weight_method="stern", threads=1)


def test_reused_gate_families_follow_the_signed_stabilizer_group(monkeypatch):
    """<XX, ZZ> and <YY, ZZ> share a binary rowspace but not their signs: cached circuits are recomputed for the other."""
    logicals = {"lx": [[0, 0, 1, 0, 0, 0]], "lz": [[0, 0, 0, 0, 0, 1]]}
    xx_zz = {"stabilizers": [[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0]], **logicals}
    yy_zz = {"stabilizers": [[1, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 0]], **logicals}
    zz_xx = {"stabilizers": [[0, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 0]], **logicals}  # <XX, ZZ> presented again
    swap = [[3, 4, 5, 0, 1, 2, 6, 7, 8]]
    cached = autkit.find_code_gates(xx_zz, kind="qpcm", families="swap-transversal", automorphisms=swap, threads=1)

    def member(code, automorphisms):
        return autkit.logical_gate_membership(
            code, "H_0", kind="qpcm", group=["swap-transversal"], automorphisms=automorphisms, threads=1
        )

    fresh = member(yy_zz, swap)
    reused = member(yy_zz, cached)
    assert reused["member"] is True and reused["word_verified"] is True
    assert reused["physical_ops"] == fresh["physical_ops"] != member(xx_zz, swap)["physical_ops"]
    calls = []
    real = gates_module._gate_swap_transversal
    monkeypatch.setattr(gates_module, "_gate_swap_transversal", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert member(zz_xx, cached)["member"] is True and calls == []  # the same signed group reuses the family


def test_stabilizer_signs_digest_works_on_the_rank(monkeypatch):
    """Duplicate stabilizer rows do not grow the sign digest's transform or crossing matrix, nor change the digest."""
    from autkit._linalg import gf2_rref

    logicals = {"lx": [[0, 0, 1, 0, 0, 0]], "lz": [[0, 0, 0, 0, 0, 1]]}
    single = {"stabilizers": [[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]], **logicals}  # X0, Z1
    repeated = {"stabilizers": [[1, 0, 0, 0, 0, 0]] * 2000 + [[0, 0, 0, 0, 1, 0]] * 2000, **logicals}
    shapes = []
    real_cross, real_reduce = pauli_tableau.tableau_cross_matrix, gf2_rref.gf2_reduce

    def cross(rows):
        shapes.append(("cross", np.shape(rows)))
        return real_cross(rows)

    def reduce(matrix, **kwargs):
        shapes.append(("reduce", np.shape(matrix), np.shape(kwargs.get("transform"))))
        return real_reduce(matrix, **kwargs)

    monkeypatch.setattr(pauli_tableau, "tableau_cross_matrix", cross)
    monkeypatch.setattr(gf2_rref, "gf2_reduce", reduce)
    digests = [
        _code_spec._stabilizer_signs_sha256(_code_spec._resolve_code_input(code, kind="qpcm"))
        for code in (single, repeated)
    ]
    assert digests[0] == digests[1]
    assert shapes and all(shape == ("cross", (2, 6)) or shape == ("reduce", (2, 6), (2, 2)) for shape in shapes)
