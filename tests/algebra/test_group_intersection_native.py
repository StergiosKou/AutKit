"""Permutation groups: the native intersector, group orders, Leon/JSON group artifacts,
and strict image-permutation validation at every public and transport boundary."""

from __future__ import annotations

import importlib
import itertools
import math
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import corpus, permutation_group_elements

from autkit import find_code_automorphisms
from autkit._finder.group_intersection import block_stabilizer, intersect_groups, involution_classes
from autkit.automorphism import (
    automorphism_finder,
    certification,
    graph_automorphism_backends,
    native_runtime,
    search_pipeline,
)
from autkit.automorphism import graph_automorphism_backends as graph
from autkit.automorphism.aut_maps import apply_automorphism
from autkit.automorphism.graph_automorphism_backends import _perm_group_order_from_generators
from autkit.automorphism.leon_compat import (
    parse_leon_permutation_text,
    parse_order_expr,
    parse_order_token_to_int,
)
from autkit.quantum import fold_transversal, pauli_tableau, qpcm_constraints
from autkit.runtime.deadline import DeadlineExceeded, call_deadline

_S4 = [[1, 0, 2, 3], [1, 2, 3, 0]]


# --- native group intersection ----------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_in_process_intersection_and_block_stabilizer_match_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 3 + seed % 4
    left = [rng.permutation(n).tolist() for _ in range(1 + seed % 2)]
    right = [rng.permutation(n).tolist(), left[0] if seed % 3 == 0 else rng.permutation(n).tolist()]
    expected = permutation_group_elements(left, n) & permutation_group_elements(right, n)
    result = intersect_groups(left, right, n)
    assert int(result["order"]) == len(expected)
    assert all(tuple(g) in expected for g in result["generators"])
    blocks, tb = 2, 3
    degree = blocks * tb
    gens = [rng.permutation(degree).tolist(), [(p + blocks) % degree for p in range(degree)]]
    group = permutation_group_elements(gens, degree)
    preserving = [
        g for g in group if all(g[b * blocks + j] % blocks == g[j] % blocks for b in range(tb) for j in range(blocks))
    ]
    fixing = [g for g in preserving if all(g[j] % blocks == j for j in range(blocks))]
    for fix, members in ((False, preserving), (True, fixing)):
        out = block_stabilizer(gens, degree, n_blocks=blocks, fix_blocks=fix)
        assert (int(out["order"]), int(out["group_order"])) == (len(members), len(group))


@pytest.mark.parametrize("seed", range(16))
def test_involution_classes_match_brute_force(seed: int) -> None:
    """Classes of involutive qubit permutations under the axis-uniform image, with sizes and lifts."""
    rng = np.random.default_rng(seed)
    n = 3 + seed % 2
    gens = []
    for index in range(2 + seed % 2):
        labels = rng.integers(0, 6, n) if (seed + index) % 2 else np.full(n, rng.integers(0, 6))
        gens.append(fold_transversal._compact_to_axis_points((rng.permutation(n), labels.astype(np.uint8))).tolist())
    group = permutation_group_elements(gens, 3 * n)
    identity, axes = tuple(range(n)), tuple(range(3 * n))

    def qubits(g: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(g[q] % n for q in range(n))

    def conj(d: tuple[int, ...], s: tuple[int, ...]) -> tuple[int, ...]:
        inverse = [0] * n
        for i, x in enumerate(d):
            inverse[x] = i
        return tuple(d[s[inverse[i]]] for i in range(n))

    images = {qubits(g) for g in group}
    uniform = {qubits(g) for g in group if all(g[a * n + q] // n == g[a * n] // n for a in range(3) for q in range(n))}
    left = {s for s in images if s != identity and tuple(s[x] for x in s) == identity}
    expected = []
    while left:
        cls = {conj(d, min(left)) for d in uniform}
        expected.append(cls)
        left -= cls
    if any(qubits(g) == identity and g != axes and tuple(g[x] for x in g) == axes for g in group):
        expected.append({identity})
    result = involution_classes(gens, n)
    assert result["complete"] is True and int(result["group_order"]) == len(group)
    found = [qubits(tuple(row)) for row in result["representatives"]]
    assert all(tuple(row) in group for row in result["representatives"])
    assert sorted(len(c) for c in expected) == sorted(result["class_sizes"])
    assert sorted(next(i for i, c in enumerate(expected) if s in c) for s in found) == list(range(len(expected)))


@pytest.mark.parametrize("seed", range(12))
def test_axis_uniform_subgroup_matches_brute_force(seed: int) -> None:
    """The conjugators generate exactly the axis-uniform elements, also of a twisted group where they are few."""
    rng = np.random.default_rng(1000 + seed)
    n = 3 + seed % 3
    identity = np.arange(n)
    # A symmetric group conjugated by random single-qubit Cliffords M: (M g M^-1) is uniform only for few g.
    twist = fold_transversal._compact_to_axis_points((identity, rng.integers(0, 6, n).astype(np.uint8)))
    untwist = np.argsort(twist)
    gens = []
    for perm in (np.roll(identity, 1), np.asarray([1, 0, *range(2, n)])):
        plain = fold_transversal._compact_to_axis_points((perm, np.zeros(n, dtype=np.uint8)))
        gens.append(twist[plain[untwist]])
    if n < 5 and seed % 2:
        # A single-qubit Clifford on qubit 0: the kernel of the qubit action grows.
        local = np.zeros(n, dtype=np.uint8)
        local[0] = rng.integers(1, 6)
        gens.append(fold_transversal._compact_to_axis_points((identity, local)))
    elif n < 5:
        # The same Clifford on every qubit, twisted.
        uniform_local = fold_transversal._compact_to_axis_points((identity, np.full(n, rng.integers(1, 6), np.uint8)))
        gens.append(twist[uniform_local[untwist]])
    degree = 3 * n
    group = permutation_group_elements([g.tolist() for g in gens], degree)

    def uniform(g: tuple[int, ...]) -> bool:
        return all(g[a * n + q] // n == g[a * n] // n for a in range(3) for q in range(n))

    def qubits(g: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(g[q] % n for q in range(n))

    expected = {g for g in group if uniform(g)}
    out = involution_classes(np.asarray(gens), n)
    conjugators = [tuple(row) for row in out["conjugators"].tolist()]
    assert out["complete"] is True and int(out["conjugating_order"]) == len(expected)
    assert set(conjugators) <= expected
    assert (permutation_group_elements(conjugators, degree) if conjugators else {tuple(range(degree))}) == expected
    # The classes partition the nonidentity involutions of Q (plus the identity class).
    involutions = {s for s in map(qubits, group) if s != tuple(identity) and tuple(s[x] for x in s) == tuple(identity)}
    kernel_involution = any(
        qubits(g) == tuple(identity) and g != tuple(range(degree)) and tuple(g[x] for x in g) == tuple(range(degree))
        for g in group
    )
    assert sum(out["class_sizes"]) == len(involutions) + int(kernel_involution)


def test_involution_classes_of_a_large_automorphism_group_finish_quickly() -> None:
    """[[15,12,2]]: |G| = 1046139494400 over the symmetric group on 14 qubits, with a proper uniform subgroup."""
    stabilizers = corpus("codetables_qecc/n15k12")["s"]
    found = find_code_automorphisms(stabilizers, kind="qpcm", threads=1)
    generators = np.asarray(found["automorphisms"]["generators"])
    with call_deadline(10.0):
        out = involution_classes(generators, 15)
    assert out["complete"] is True and out["conjugating_is_group"] is False
    assert (out["group_order"], out["qubit_group_order"], out["conjugating_order"]) == (
        "1046139494400",
        str(math.factorial(14)),
        str(2 * math.factorial(14)),
    )
    # The identity class (an involution fixing every qubit), then the classes of j transpositions of S_14.
    sizes = [math.factorial(14) // (2**j * math.factorial(j) * math.factorial(14 - 2 * j)) for j in range(1, 8)]
    assert sorted(out["class_sizes"]) == sorted([1, *sizes])


def test_involution_classes_of_a_hyperoctahedral_group() -> None:
    """Z2 wr S_10 on 20 points: its Sylow 2-subgroup has 2^18 elements; the classes are (fixed, flipped, paired)."""
    m = 10
    n = 2 * m

    def cycles(*cs: list[int]) -> list[int]:
        p = list(range(n))
        for c in cs:
            for i, x in enumerate(c):
                p[x] = c[(i + 1) % len(c)]
        return p

    perms = [cycles([0, 1]), cycles(list(range(0, n, 2)), list(range(1, n, 2))), cycles([0, 2], [1, 3])]
    gens = [[a * n + p[q] for a in range(3) for q in range(n)] for p in perms]
    result = involution_classes(gens, n)
    involutions = [1, 2]  # involutions of Z2 wr S_j, the identity included: I(j) = 2 I(j-1) + 2 (j-1) I(j-2)
    for j in range(2, m + 1):
        involutions.append(2 * involutions[-1] + 2 * (j - 1) * involutions[-2])
    expected = {(2 * a, b) for a in range(m + 1) for b in range(m + 1 - a) if (m - a - b) % 2 == 0} - {(n, 0)}
    found = []
    for row in result["representatives"]:
        s = [row[q] % n for q in range(n)]
        found.append((sum(s[q] == q for q in range(n)), sum(s[q] != q and s[q] // 2 == q // 2 for q in range(n)) // 2))
    assert result["complete"] is True and result["sylow_order"] == str(2**18)
    assert sorted(found) == sorted(expected) and sum(result["class_sizes"]) == involutions[m] - 1


def test_chain_entry_budget_follows_the_memory_budget() -> None:
    # Block stabilizer of S_100 for two blocks of 50: a chain of about a million entries.
    degree = 100
    gens = [[1, 0, *range(2, degree)], [*range(1, degree), 0]]
    out = block_stabilizer(gens, degree, n_blocks=2, fix_blocks=False)
    assert int(out["order"]) == 2 * math.factorial(50) ** 2
    with pytest.raises(RuntimeError, match="exceeded its budget"):
        block_stabilizer(gens, degree, n_blocks=2, fix_blocks=False, memory_budget_mb=1)
    with pytest.raises(RuntimeError, match="exceeded its budget"):
        block_stabilizer(gens, degree, n_blocks=2, fix_blocks=False, max_entries=10)


def test_involution_classes_stop_at_the_memory_budget() -> None:
    # Thirteen independent swaps: an abelian group whose 8191 involutions are 8191 classes.
    n = 26
    gens = [[a * n + (q ^ 1 if q // 2 == i else q) for a in range(3) for q in range(n)] for i in range(13)]
    full = involution_classes(gens, n)
    assert full["complete"] is True and len(full["representatives"]) == 8191
    tracemalloc.start()
    try:
        capped = involution_classes(gens, n, memory_budget_mb=1)
        python_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert capped["complete"] is False and capped["status"] == "capped"
    assert 0 < len(capped["representatives"]) < 8191 and capped["representatives"].shape[1] == 3 * n
    # Every native store, the returned rows included, is charged; Python adds the conversion.
    assert 4 * capped["peak_entries"] + python_peak <= 1 << 20


def test_an_involution_class_stop_keeps_the_classes_found() -> None:
    # S_12 with an H-twisted transposition (D < Q): stopping in the coset split keeps classes.
    n = 12
    swap = [1, 0, *range(2, n)]
    cycle = [*range(1, n), 0]
    twisted = [((1 - a) if a < 2 and q < 2 else a) * n + swap[q] for a in range(3) for q in range(n)]
    gens = [twisted, [a * n + cycle[q] for a in range(3) for q in range(n)]]
    full = involution_classes(gens, n)
    assert full["complete"] is True and len(full["representatives"]) == 30
    capped = involution_classes(gens, n, max_entries=full["peak_entries"] // 2)
    assert capped["status"] == "capped" and 0 < len(capped["representatives"]) < 30


def test_involution_classes_skip_cosets_without_an_involution() -> None:
    # Cycles of lengths 3, 5 and 7 twisted by local axis cycles: |Q| = 105 is odd and D is trivial.
    n = 15
    sigma = list(range(n))
    for cycle in ([0, 1, 2], [3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]):
        for i, q in enumerate(cycle):
            sigma[q] = cycle[(i + 1) % len(cycle)]
    generator = [((a + 1) % 3 if q in (0, 3, 8) else a) * n + sigma[q] for a in range(3) for q in range(n)]
    out = involution_classes([generator], n)
    assert (out["qubit_group_order"], out["conjugating_order"], out["sylow_order"]) == ("105", "1", "1")
    assert out["complete"] is True and out["sylow_classes"] == 0 and out["cosets"] == 0
    assert len(out["representatives"]) == 0


def test_a_chain_charges_its_base_and_identity_before_allocating() -> None:
    # The trivial group on 90000 points stores its base and identity only.
    degree = 90_000
    with pytest.raises(RuntimeError, match="exceeded its budget"):
        block_stabilizer(
            np.zeros((0, degree), dtype=np.int32), degree, n_blocks=3, fix_blocks=False, max_entries=2 * degree - 1
        )
    out = block_stabilizer(
        np.zeros((0, degree), dtype=np.int32), degree, n_blocks=3, fix_blocks=False, max_entries=2 * degree
    )
    assert out["order"] == "1"


def test_involution_classes_on_many_qubits_stay_within_the_memory_budget() -> None:
    # 30000 qubits: the native storage must not outgrow a 1 MiB budget before it stops.
    script = (
        "import resource, sys\n"
        "import numpy as np\n"
        "from autkit._finder.group_intersection import involution_classes\n"
        "n = 30000\n"
        "swap = np.arange(3 * n, dtype=np.int32)\n"
        "swap[0], swap[n] = n, 0\n"
        "before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "out = involution_classes(swap[None, :], n, memory_budget_mb=1)\n"
        "after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "scale = 1 if sys.platform == 'darwin' else 1024\n"
        "print(out['status'], (after - before) * scale)\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    status, grown = completed.stdout.split()
    assert status == "capped"
    assert int(grown) < 4 << 20


def test_in_process_inputs_are_validated_strictly() -> None:
    for bad in ([[0.9, 1.9]], [[0], [1]], [[1, 1]], np.zeros((1, 1, 2), dtype=np.int64)):
        with pytest.raises((TypeError, ValueError)):
            intersect_groups(bad, [[1, 0]], 2)
    assert intersect_groups([], [], 0)["order"] == "1"
    equal = intersect_groups([[1, 0]], [[1, 0]], 2)
    assert (equal["left_in_right"], equal["right_in_left"], equal["order"]) == (True, True, "2")


def test_chain_storage_ignores_fixed_points() -> None:
    # A transposition at the end of a degree-4000 domain needs one level, not 4000.
    degree = 4000
    late = list(range(degree))
    late[-2], late[-1] = late[-1], late[-2]
    native = graph._graph_pipeline_nb
    payload = native.run_permutation_group_order([late], degree, 0, 1_000_000)
    assert (payload["order"], payload["capped"]) == ("2", False)


def test_in_process_intersection_checks_declared_orders_and_deadline(monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="declared group order"):
        intersect_groups(_S4, [[1, 0, 2, 3]], 4, left_order=12)
    assert int(intersect_groups(_S4, [[1, 0, 2, 3]], 4, left_order="2^3*3")["order"]) == 2
    with call_deadline(1e-9), pytest.raises(DeadlineExceeded):
        intersect_groups(_S4, _S4, 4)


# --- permutation group orders -------------------------------------------------------------------------


def test_perm_group_order_known_orders_and_work_cap(monkeypatch) -> None:
    assert _perm_group_order_from_generators([[1, 0, 2, 3, 4], [1, 2, 3, 4, 0]], 5) == (120, False)
    assert _perm_group_order_from_generators([[1, 2, 3, 0]], 4) == (4, False)
    assert _perm_group_order_from_generators([[0, 1, 2, 3]], 4) == (1, False)
    order, capped = _perm_group_order_from_generators([[1, 0, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], 6, max_work=60)
    assert capped is True and 1 <= order < 720

    # An entry cap that stops a level as it opens keeps the partial chain's
    # positive lower bound; it neither reports order 0 nor raises.
    order96 = [[0, 2, 3, 1, 4, 5, 6, 7], [1, 0, 2, 3, 5, 4, 7, 6], [0, 1, 2, 3, 5, 6, 7, 4]]
    bounds = [_perm_group_order_from_generators(order96, 8, max_permutation_entries=cap) for cap in range(200, 600)]
    assert all(1 <= order <= 96 and (capped or order == 96) for order, capped in bounds)
    assert any(capped for _order, capped in bounds)

    class UnexpectedNative:
        def run_permutation_group_order(self, *_args):
            pytest.fail("over-budget input reached the native allocator")

    monkeypatch.setattr(graph, "_graph_pipeline_nb", UnexpectedNative())
    assert _perm_group_order_from_generators([[1, 0], [1, 0]], 2, max_work=100, max_permutation_entries=3) == (1, True)
    monkeypatch.setattr(graph, "_graph_pipeline_nb", None)
    assert _perm_group_order_from_generators([], 2) == (1, False)
    with pytest.raises(RuntimeError, match="requires the native graph binding"):
        _perm_group_order_from_generators([[1, 0]], 2)


# --- strict image-permutation validation ---------------------------------------------------------------


def _validate_image_permutation(*args, **kwargs) -> np.ndarray:
    module = importlib.import_module("autkit.automorphism.permutation_validation")
    return module.validate_image_permutation(*args, **kwargs)


@pytest.mark.parametrize(
    "bad",
    (
        [0, 0, 2],
        [-1, 1, 2],
        [0, 1, 3],
        [False, 1, 2],
        [0.1, 1.9, 2.0],
        [0.0, 1.0, 2.0],
        [np.nan, 1.0, 2.0],
        ["0", "1", "2"],
        [[0, 1, 2]],
    ),
)
def test_strict_image_validator_rejects_non_integral_or_non_bijective_rows(bad: object) -> None:
    with pytest.raises((TypeError, ValueError), match="permutation"):
        _validate_image_permutation(bad, degree=3)
    if not isinstance(bad[0], (list, str)):
        with pytest.raises((TypeError, ValueError), match="permutation"):
            apply_automorphism(np.asarray([[1, 0, 1]], dtype=np.int8), bad)


def test_strict_image_validator_base_policy_storage_and_scalar_types() -> None:
    with pytest.raises(ValueError, match="zero-based"):
        _validate_image_permutation([2, 1, 3], degree=3)
    assert _validate_image_permutation([np.int16(1), 0], degree=np.uint8(2)).tolist() == [1, 0]
    for degree in (True, 3.0, -1):
        with pytest.raises((TypeError, ValueError), match="permutation degree"):
            _validate_image_permutation([0, 1, 2], degree=degree)
    for value, degree in (([2, 0, 1], 3), ([], 0)):
        permutation = _validate_image_permutation(value, degree=degree)
        assert permutation.flags.c_contiguous and not permutation.flags.owndata and not permutation.flags.writeable
        with pytest.raises(ValueError):
            permutation.setflags(write=True)
    module = importlib.import_module("autkit.automorphism.permutation_validation")
    inverse = module.image_permutation_to_inverse_indices([2, 0, 1], degree=3)
    assert inverse.tolist() == [1, 2, 0]
    assert np.asarray([[10, 20, 30]])[:, inverse].tolist() == [[20, 30, 10]]
    assert not inverse.flags.writeable


def test_builtin_sequence_fast_path_matches_ndarray_path_exhaustively() -> None:
    for values in itertools.permutations(range(5)):
        expected = _validate_image_permutation(np.asarray(values, dtype=np.int64), degree=5)
        assert np.array_equal(_validate_image_permutation(list(values), degree=5), expected)
        assert np.array_equal(_validate_image_permutation(values, degree=5), expected)


def test_strict_image_validator_executes_no_scalar_or_label_conversion_callbacks() -> None:
    calls: list[str] = []

    class Indexed:
        def __index__(self) -> int:
            calls.append("index")
            return 0

    class Named(str):
        def __str__(self) -> str:
            calls.append("str")
            return "hostile"

    with pytest.raises(TypeError, match="exact built-in or NumPy integer"):
        _validate_image_permutation([Indexed()], degree=1)
    with pytest.raises(TypeError, match="permutation degree"):
        _validate_image_permutation([0], degree=Indexed())
    with pytest.raises(TypeError, match="permutation name"):
        _validate_image_permutation([0], degree=1, name=Named("hostile"))
    assert calls == []


_BLOCKS = np.repeat(np.eye(2, dtype=np.int8)[None, :, :], 2, axis=0)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: qpcm_constraints.coerce_permutation_rows([[0.1, 1.9, 2.0]], 3), "permutation"),
        (lambda: qpcm_constraints.coerce_permutation_rows([[0, 1, 2]], True), "degree"),
        (lambda: qpcm_constraints.coerce_permutation_rows([[0, 1, 2]], 3.9), "degree"),
        (lambda: qpcm_constraints.coerce_permutation_rows(np.empty((1, 0), dtype=np.int64), 3), "width|permutation"),
        (lambda: qpcm_constraints.coerce_permutation_rows([[0, 1, 2], [1, 2, 3]], 3), "permutation"),
        (lambda: qpcm_constraints.coerce_permutation_rows([[1, 2, 3]], 3), "permutation"),
        (lambda: qpcm_constraints._validate_and_project_qpcm_permutation([0, 1, 2], n_qubits=True), "n_qubits"),
        (lambda: qpcm_constraints._validate_and_project_qpcm_permutation([0, 1, 2], n_qubits=1.9), "n_qubits"),
        (lambda: pauli_tableau.swap_ops_from_permutation([0.1, 1.9]), "permutation"),
        (lambda: pauli_tableau.swaps2sym([0, 0], _BLOCKS), "permutation"),
        (lambda: fold_transversal._compact_fold_element([0.1, 1.9], [0, 0]), "permutation"),
        (lambda: parse_leon_permutation_text("/0,1,2/", degree=3), "permutation"),
        (lambda: search_pipeline._validated_known_subgroup_generators([False, 1, 2], degree=3), "known_subgroup"),
        (lambda: search_pipeline._validated_known_subgroup_generators([0.1, 1.9, 2.0], degree=3), "known_subgroup"),
        (lambda: search_pipeline._validated_known_subgroup_generators([0, 0, 2], degree=3), "known_subgroup"),
        (lambda: search_pipeline._validated_known_subgroup_generators([[0, 1, 2], [0, 1]], 3), "known_subgroup"),
        (lambda: search_pipeline._validated_known_subgroup_generators(np.zeros((1, 1, 3), int), 3), "known_subgroup"),
    ],
)
def test_every_permutation_boundary_rejects_lossy_or_invalid_images(call, match) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        call()


def test_desauto_known_subgroup_boundary_semantics_and_no_transport_io(monkeypatch, tmp_path: Path) -> None:
    one = search_pipeline._validated_known_subgroup_generators([1, 2, 0], degree=3)
    many = search_pipeline._validated_known_subgroup_generators([[1, 2, 0], [2, 0, 1]], degree=3)
    assert [row.tolist() for row in one] == [[1, 2, 0]]
    assert [row.tolist() for row in many] == [[1, 2, 0], [2, 0, 1]]
    assert all(not row.flags.writeable for row in (*one, *many))

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("invalid known subgroup entered helper/path/temp I/O")

    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", forbidden)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", forbidden)
    with pytest.raises((TypeError, ValueError), match="desauto_known_subgroup_cols"):
        automorphism_finder.find_automorphisms(
            np.eye(3, dtype=np.int8),
            vectors=np.eye(3, dtype=np.int8),
            backend="desauto",
            desauto_path=str(tmp_path / "missing-desauto-must-not-be-resolved"),
            tmp_dir=str(tmp_path),
            engine_options={"desauto_known_subgroup_cols": [False, 1, 2]},
        )


def test_graph_generator_validation_does_not_truncate_fractional_images() -> None:
    valid, rejected = graph_automorphism_backends._validate_generators(
        3, [(0, 1), (1, 2), (0, 2)], [0, 0, 0], [[0.1, 1.9, 2.0]]
    )
    assert (valid, rejected) == ([], 1)


# --- group orders and order expressions ----------------------------------------------


def test_identity_block_projection_recomputes_the_order_from_the_projected_group() -> None:
    # (0 1)(2 3) swaps the blocks {0, 2} and {1, 3}; (0 1) splits them.
    generators, order, validation = certification.validate_permutation_group_with_identity_blocks(
        [[1, 0, 3, 2]], raw_order="8", cols=4, tb=2
    )
    assert (generators.tolist(), order, validation["raw_order"]) == ([[1, 0, 3, 2]], "2", "8")
    assert (validation["method"], validation["exact"], validation["search"]) == ("block-stabilizer", True, "generators")
    generators, order, validation = certification.validate_permutation_group_with_identity_blocks(
        [[1, 0, 2, 3]], raw_order="2", cols=4, tb=2
    )
    assert (generators.tolist(), order, validation["search"], validation["corrected_order"]) == (
        [],
        "1",
        "search",
        True,
    )


def test_order_tokens_and_expressions_are_parsed_exactly_and_bounded() -> None:
    for token, expected in [("123", 123), ("2^3*3*5", 120), ("1.230e2", 123), ("7.878316561390e15", 7878316561390000)]:
        assert parse_order_token_to_int(token) == expected
    for token in ("", "abc", "1.5"):
        with pytest.raises(ValueError):
            parse_order_token_to_int(token)
    with pytest.raises(ValueError, match="resource|bits|large"):
        parse_order_expr("2^100000", max_bits=4_096)
    for expression in ("٢", "２^2"):
        with pytest.raises(ValueError, match="factor|order"):
            parse_order_expr(expression)
